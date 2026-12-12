//! Console di testo sul framebuffer lineare (impostato dal firmware via GOP).
//!
//! Si disegna in un buffer in RAM e si copiano sullo schermo solo le righe
//! modificate: leggere dalla memoria video è lentissimo su hardware reale.
//! Supporta un piccolo sottoinsieme delle sequenze ANSI per i colori
//! (`ESC [ n ; ... m`), così lo stesso testo va bene anche sulla seriale.

use super::font::Font;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy)]
pub struct PixelLayout {
    pub red_shift: u32,
    pub green_shift: u32,
    pub blue_shift: u32,
}

#[derive(Clone, Copy)]
pub struct FrameBufferInfo {
    pub base: u64,
    pub width: usize,
    pub height: usize,
    /// Pixel per riga in memoria (può essere maggiore della larghezza visibile).
    pub stride: usize,
    pub layout: PixelLayout,
}

const PALETTE: [(u8, u8, u8); 16] = [
    (0x10, 0x12, 0x16), // nero (sfondo)
    (0xcc, 0x33, 0x33), // rosso
    (0x4e, 0xb8, 0x5a), // verde
    (0xd7, 0xa6, 0x3a), // giallo
    (0x4a, 0x8a, 0xd8), // blu
    (0xb0, 0x5c, 0xc8), // magenta
    (0x3a, 0xb0, 0xb8), // ciano
    (0xc8, 0xcc, 0xd2), // bianco (testo)
    (0x5c, 0x62, 0x6c), // grigio
    (0xff, 0x6b, 0x6b), // rosso chiaro
    (0x7e, 0xe0, 0x8a), // verde chiaro
    (0xff, 0xd8, 0x6b), // giallo chiaro
    (0x7a, 0xb4, 0xff), // blu chiaro
    (0xe0, 0x8c, 0xf5), // magenta chiaro
    (0x6c, 0xe4, 0xec), // ciano chiaro
    (0xff, 0xff, 0xff), // bianco brillante
];

const STATUS_BG: (u8, u8, u8) = (0x1f, 0x3b, 0x5c);

enum Esc {
    None,
    Escape,
    Csi,
}

pub struct FbConsole {
    info: FrameBufferInfo,
    back: Vec<u32>,
    font: Font,
    cell_w: usize,
    cell_h: usize,
    cols: usize,
    rows: usize,
    cx: usize,
    cy: usize,
    fg: u32,
    bg: u32,
    bold: bool,
    fg_index: usize,
    dirty: Option<(usize, usize)>,
    esc: Esc,
    esc_params: [u16; 8],
    esc_n: usize,
}

impl FbConsole {
    pub fn new(info: FrameBufferInfo, font: Font) -> Self {
        let cell_w = font.width;
        let cell_h = font.height;
        let cols = info.width / cell_w;
        let rows = info.height / cell_h;
        let mut con = FbConsole {
            back: vec![0; info.width * info.height],
            info,
            font,
            cell_w,
            cell_h,
            cols,
            rows,
            cx: 0,
            cy: 1, // la riga 0 è la barra di stato
            fg: 0,
            bg: 0,
            bold: false,
            fg_index: 7,
            dirty: None,
            esc: Esc::None,
            esc_params: [0; 8],
            esc_n: 0,
        };
        con.fg = con.color(PALETTE[7]);
        con.bg = con.color(PALETTE[0]);
        let bg = con.bg;
        con.back.fill(bg);
        con.mark_dirty(0, con.info.height);
        con.flush();
        con
    }

    fn color(&self, (r, g, b): (u8, u8, u8)) -> u32 {
        let l = self.info.layout;
        ((r as u32) << l.red_shift) | ((g as u32) << l.green_shift) | ((b as u32) << l.blue_shift)
    }

    fn mark_dirty(&mut self, y0: usize, y1: usize) {
        self.dirty = Some(match self.dirty {
            None => (y0, y1),
            Some((a, b)) => (a.min(y0), b.max(y1)),
        });
    }

    fn draw_cell(&mut self, col: usize, row: usize, c: char, fg: u32, bg: u32) {
        let x0 = col * self.cell_w;
        let y0 = row * self.cell_h;
        if x0 + self.cell_w > self.info.width || y0 + self.cell_h > self.info.height {
            return;
        }
        let bpr = self.font.bytes_per_row();
        let glyph = self.font.glyph(c);
        for gy in 0..self.font.height {
            let line = &glyph[gy * bpr..gy * bpr + bpr];
            let off = (y0 + gy) * self.info.width + x0;
            let dst = &mut self.back[off..off + self.cell_w];
            for (gx, px) in dst.iter_mut().enumerate() {
                let on = line[gx / 8] & (0x80 >> (gx % 8)) != 0;
                *px = if on { fg } else { bg };
            }
        }
        self.mark_dirty(y0, y0 + self.cell_h);
    }

    fn scroll(&mut self) {
        // Le righe di testo vanno da 1 a rows-1: la riga 0 resta alla barra di stato.
        let top = self.cell_h * self.info.width;
        let line = self.cell_h * self.info.width;
        let end = self.rows * self.cell_h * self.info.width;
        self.back.copy_within(top + line..end, top);
        let bg = self.bg;
        self.back[end - line..end].fill(bg);
        self.mark_dirty(self.cell_h, self.rows * self.cell_h);
    }

    fn newline(&mut self) {
        self.cx = 0;
        if self.cy + 1 >= self.rows {
            self.scroll();
        } else {
            self.cy += 1;
        }
    }

    fn apply_sgr(&mut self) {
        let n = self.esc_n.max(1);
        for i in 0..n {
            let p = self.esc_params[i] as usize;
            match p {
                0 => {
                    self.bold = false;
                    self.fg_index = 7;
                }
                1 => self.bold = true,
                22 => self.bold = false,
                30..=37 => self.fg_index = p - 30,
                39 => self.fg_index = 7,
                90..=97 => self.fg_index = p - 90 + 8,
                _ => {}
            }
        }
        let mut idx = self.fg_index;
        if self.bold && idx < 8 {
            idx += 8;
        }
        self.fg = self.color(PALETTE[idx]);
    }

    pub fn write_char(&mut self, c: char) {
        match self.esc {
            Esc::Escape => {
                if c == '[' {
                    self.esc = Esc::Csi;
                    self.esc_params = [0; 8];
                    self.esc_n = 0;
                } else {
                    self.esc = Esc::None;
                }
                return;
            }
            Esc::Csi => {
                match c {
                    '0'..='9' => {
                        if self.esc_n == 0 {
                            self.esc_n = 1;
                        }
                        let i = self.esc_n - 1;
                        if i < 8 {
                            self.esc_params[i] = self.esc_params[i].saturating_mul(10) + (c as u16 - '0' as u16);
                        }
                    }
                    ';' => {
                        if self.esc_n == 0 {
                            self.esc_n = 1;
                        }
                        self.esc_n = (self.esc_n + 1).min(8);
                    }
                    'm' => {
                        self.apply_sgr();
                        self.esc = Esc::None;
                    }
                    _ => self.esc = Esc::None,
                }
                return;
            }
            Esc::None => {}
        }
        match c {
            '\x1b' => self.esc = Esc::Escape,
            '\n' => self.newline(),
            '\r' => self.cx = 0,
            '\t' => {
                let next = (self.cx / 8 + 1) * 8;
                while self.cx < next.min(self.cols) {
                    self.put(' ');
                }
            }
            c => self.put(c),
        }
    }

    fn put(&mut self, c: char) {
        if self.cx >= self.cols {
            self.newline();
        }
        let (fg, bg) = (self.fg, self.bg);
        self.draw_cell(self.cx, self.cy, c, fg, bg);
        self.cx += 1;
    }

    pub fn write_str(&mut self, s: &str) {
        for c in s.chars() {
            self.write_char(c);
        }
    }

    /// Scrive la barra di stato (riga 0): `left` a sinistra, `right` a destra.
    pub fn set_status(&mut self, left: &str, right: &str) {
        let bg = self.color(STATUS_BG);
        let fg = self.color(PALETTE[15]);
        let mut col = 0;
        for c in " ".chars().chain(left.chars()) {
            if col >= self.cols {
                break;
            }
            self.draw_cell(col, 0, c, fg, bg);
            col += 1;
        }
        let right_len = right.chars().count() + 1;
        let right_start = self.cols.saturating_sub(right_len).max(col);
        while col < right_start {
            self.draw_cell(col, 0, ' ', fg, bg);
            col += 1;
        }
        for c in right.chars().chain(" ".chars()) {
            if col >= self.cols {
                break;
            }
            self.draw_cell(col, 0, c, fg, bg);
            col += 1;
        }
        while col < self.cols {
            self.draw_cell(col, 0, ' ', fg, bg);
            col += 1;
        }
    }

    /// Copia sullo schermo le righe di pixel modificate.
    pub fn flush(&mut self) {
        let Some((y0, y1)) = self.dirty.take() else { return };
        let fb = self.info.base as *mut u32;
        let w = self.info.width;
        for y in y0..y1.min(self.info.height) {
            unsafe {
                core::ptr::copy_nonoverlapping(self.back.as_ptr().add(y * w), fb.add(y * self.info.stride), w);
            }
        }
    }
}
