//! Font bitmap PSF (versione 1 e 2), con tabella Unicode.
//!
//! I font incorporati sono "Terminus Font" (licenza SIL OFL 1.1, vedi
//! assets/fonts/LICENSE-Terminus-OFL.txt).

use alloc::vec;
use alloc::vec::Vec;

pub struct Font {
    data: &'static [u8],
    glyph_offset: usize,
    glyph_count: usize,
    bytes_per_glyph: usize,
    pub width: usize,
    pub height: usize,
    /// Code point del piano multilingue di base → indice del glifo (0xffff = assente).
    map: Vec<u16>,
    fallback: u16,
}

pub static TERMINUS_16: &[u8] = include_bytes!("../../assets/fonts/ter-16.psf");
pub static TERMINUS_32: &[u8] = include_bytes!("../../assets/fonts/ter-32.psf");

fn u32_at(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

impl Font {
    pub fn parse(data: &'static [u8]) -> Option<Font> {
        let mut map = vec![0xffffu16; 0x10000];
        let font = if data.len() >= 4 && data[0] == 0x36 && data[1] == 0x04 {
            // PSF1: larghezza fissa 8 pixel.
            let mode = data[2];
            let height = data[3] as usize;
            let count = if mode & 1 != 0 { 512 } else { 256 };
            let table = 4 + count * height;
            if mode & 0x06 != 0 && table <= data.len() {
                let mut glyph = 0usize;
                let mut i = table;
                let mut in_seq = false;
                while i + 1 < data.len() && glyph < count {
                    let v = u16::from_le_bytes([data[i], data[i + 1]]);
                    i += 2;
                    match v {
                        0xffff => {
                            glyph += 1;
                            in_seq = false;
                        }
                        0xfffe => in_seq = true,
                        cp if !in_seq => {
                            if map[cp as usize] == 0xffff {
                                map[cp as usize] = glyph as u16;
                            }
                        }
                        _ => {}
                    }
                }
            } else {
                for c in 0..count.min(256) {
                    map[c] = c as u16;
                }
            }
            Font { data, glyph_offset: 4, glyph_count: count, bytes_per_glyph: height, width: 8, height, map, fallback: 0 }
        } else if data.len() >= 32 && u32_at(data, 0) == 0x864a_b572 {
            let header = u32_at(data, 8) as usize;
            let flags = u32_at(data, 12);
            let count = u32_at(data, 16) as usize;
            let charsize = u32_at(data, 20) as usize;
            let height = u32_at(data, 24) as usize;
            let width = u32_at(data, 28) as usize;
            let table = header + count * charsize;
            if flags & 1 != 0 && table <= data.len() {
                let mut glyph = 0usize;
                let mut i = table;
                let mut in_seq = false;
                while i < data.len() && glyph < count {
                    let b = data[i];
                    match b {
                        0xff => {
                            glyph += 1;
                            in_seq = false;
                            i += 1;
                        }
                        0xfe => {
                            in_seq = true;
                            i += 1;
                        }
                        _ => {
                            // Decodifica UTF-8 di un code point.
                            let (cp, len) = if b < 0x80 {
                                (b as u32, 1)
                            } else if b >> 5 == 0b110 && i + 1 < data.len() {
                                (((b as u32 & 0x1f) << 6) | (data[i + 1] as u32 & 0x3f), 2)
                            } else if b >> 4 == 0b1110 && i + 2 < data.len() {
                                (
                                    ((b as u32 & 0x0f) << 12)
                                        | ((data[i + 1] as u32 & 0x3f) << 6)
                                        | (data[i + 2] as u32 & 0x3f),
                                    3,
                                )
                            } else {
                                (0x110000, if b >> 3 == 0b11110 { 4 } else { 1 })
                            };
                            if !in_seq && cp < 0x10000 && map[cp as usize] == 0xffff {
                                map[cp as usize] = glyph as u16;
                            }
                            i += len;
                        }
                    }
                }
            } else {
                for c in 0..count.min(256) {
                    map[c] = c as u16;
                }
            }
            Font { data, glyph_offset: header, glyph_count: count, bytes_per_glyph: charsize, width, height, map, fallback: 0 }
        } else {
            return None;
        };
        let mut font = font;
        font.fallback = if font.map['?' as usize] != 0xffff { font.map['?' as usize] } else { 0 };
        Some(font)
    }

    /// Bitmap del glifo per un carattere: righe da `(width + 7) / 8` byte.
    pub fn glyph(&self, c: char) -> &[u8] {
        let cp = c as u32;
        let mut idx = if cp < 0x10000 { self.map[cp as usize] } else { 0xffff };
        if idx == 0xffff || idx as usize >= self.glyph_count {
            idx = self.fallback;
        }
        let start = self.glyph_offset + idx as usize * self.bytes_per_glyph;
        &self.data[start..start + self.bytes_per_glyph]
    }

    pub fn bytes_per_row(&self) -> usize {
        self.width.div_ceil(8)
    }
}
