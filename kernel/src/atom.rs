//! Interprete delle tabelle di comando ATOM dei VBIOS AMD.
//!
//! Il VBIOS contiene piccoli programmi (bytecode) che il driver esegue per
//! calcolare o impostare parametri della scheda: divisori dei PLL, tensioni
//! specifiche del chip (EVV), tempi della memoria. Questo interprete segue
//! fedelmente quello del driver amdgpu di Linux (atom.c, licenza MIT).

#![allow(dead_code)] // indici e funzioni usati dalle prossime tappe dei clock

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const ROM_TABLE_PTR: usize = 0x48;
const ROM_CMD_PTR: usize = 0x1e;
const ROM_DATA_PTR: usize = 0x20;
const DATA_IIO_PTR: usize = 0x32;

const CT_SIZE_PTR: usize = 0;
const CT_WS_PTR: usize = 4;
const CT_PS_PTR: usize = 5;
const CT_CODE_PTR: usize = 6;

const OP_EOT: u8 = 91;
const OP_CNT: u8 = 127;
const CASE_MAGIC: u8 = 0x63;
const CASE_END: u16 = 0x5a5a;

const ARG_REG: u8 = 0;
const ARG_PS: u8 = 1;
const ARG_WS: u8 = 2;
const ARG_FB: u8 = 3;
const ARG_ID: u8 = 4;
const ARG_IMM: u8 = 5;
const ARG_PLL: u8 = 6;
const ARG_MC: u8 = 7;

const SRC_DWORD: u8 = 0;

const WS_QUOTIENT: u8 = 0x40;
const WS_REMAINDER: u8 = 0x41;
const WS_DATAPTR: u8 = 0x42;
const WS_SHIFT: u8 = 0x43;
const WS_OR_MASK: u8 = 0x44;
const WS_AND_MASK: u8 = 0x45;
const WS_FB_WINDOW: u8 = 0x46;
const WS_ATTRIBUTES: u8 = 0x47;
const WS_REGPTR: u8 = 0x48;

const IO_MM: u32 = 0;
const IO_PCI: u32 = 1;
const IO_SYSIO: u32 = 2;
const IO_IIO: u32 = 0x80;

const IIO_NOP: u8 = 0;
const IIO_START: u8 = 1;
const IIO_READ: u8 = 2;
const IIO_WRITE: u8 = 3;
const IIO_CLEAR: u8 = 4;
const IIO_SET: u8 = 5;
const IIO_MOVE_INDEX: u8 = 6;
const IIO_MOVE_ATTR: u8 = 7;
const IIO_MOVE_DATA: u8 = 8;
const IIO_END: u8 = 9;

const ARG_MASK: [u32; 8] = [0xffff_ffff, 0xffff, 0xff_ff00, 0xffff_0000, 0xff, 0xff00, 0xff_0000, 0xff00_0000];
const ARG_SHIFT: [u32; 8] = [0, 0, 8, 16, 0, 8, 16, 24];
const DST_TO_SRC: [[u8; 4]; 8] =
    [[0, 0, 0, 0], [1, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7], [4, 5, 6, 7]];
const DEF_DST: [u8; 8] = [0, 0, 1, 2, 0, 1, 2, 3];

/// Indici delle tabelle di comando (ATOM_MASTER_LIST_OF_COMMAND_TABLES).
pub mod cmd {
    pub const ASIC_INIT: usize = 0;
    pub const COMPUTE_MEMORY_ENGINE_PLL: usize = 60;
    pub const DYNAMIC_MEMORY_SETTINGS: usize = 63;
    pub const GET_VOLTAGE_INFO: usize = 80;
}

/// Indici delle tabelle di dati (ATOM_MASTER_LIST_OF_DATA_TABLES).
pub mod data {
    pub const FIRMWARE_INFO: usize = 4;
    pub const SMU_INFO: usize = 8;
    pub const POWERPLAY_INFO: usize = 15;
    pub const VRAM_INFO: usize = 28;
    pub const ASIC_PROFILING_INFO: usize = 31;
    pub const VOLTAGE_OBJECT_INFO: usize = 32;
}

/// Accesso ai registri della scheda (spazio MMIO, indice in dword).
pub trait Card {
    fn reg_read(&mut self, idx: u32) -> u32;
    fn reg_write(&mut self, idx: u32, v: u32);
}

pub struct Atom {
    bios: Vec<u8>,
    cmd_table: usize,
    data_table: usize,
    iio: Vec<u16>,
    io_mode: u32,
    data_block: u32,
    reg_block: u32,
    fb_base: u32,
    divmul: [u32; 2],
    shift: u32,
    io_attr: u32,
    cs_equal: bool,
    cs_above: bool,
    scratch: Vec<u32>,
    depth: u32,
    /// Scritture nei registri eseguite dall'ultima chiamata (indice, valore).
    pub writes: Vec<(u32, u32)>,
    /// Problemi incontrati (opcode sconosciuti, accessi fuori intervallo, ...).
    pub warnings: Vec<String>,
}

struct Exec<'p> {
    ps: &'p mut [u32],
    ps_shift: usize,
    ws: Vec<u32>,
    start: usize,
    abort: bool,
    ops: u64,
}

impl Atom {
    pub fn new(bios: Vec<u8>) -> Result<Atom, String> {
        if bios.len() < 0x100 || bios[0] != 0x55 || bios[1] != 0xaa {
            return Err(String::from("VBIOS non valido"));
        }
        let mut a = Atom {
            bios,
            cmd_table: 0,
            data_table: 0,
            iio: vec![0; 256],
            io_mode: IO_MM,
            data_block: 0,
            reg_block: 0,
            fb_base: 0,
            divmul: [0; 2],
            shift: 0,
            io_attr: 0,
            cs_equal: false,
            cs_above: false,
            scratch: vec![0; 16 * 1024],
            depth: 0,
            writes: Vec::new(),
            warnings: Vec::new(),
        };
        let base = a.u16(ROM_TABLE_PTR) as usize;
        if base + 0x24 > a.bios.len() || &a.bios[base + 4..base + 8] != b"ATOM" {
            return Err(String::from("VBIOS senza tabelle ATOM"));
        }
        a.cmd_table = a.u16(base + ROM_CMD_PTR) as usize;
        a.data_table = a.u16(base + ROM_DATA_PTR) as usize;
        let iio = a.u16(a.data_table + DATA_IIO_PTR) as usize;
        if iio != 0 {
            a.index_iio(iio + 4);
        }
        Ok(a)
    }

    pub fn bios(&self) -> &[u8] {
        &self.bios
    }

    fn u8(&self, o: usize) -> u8 {
        self.bios.get(o).copied().unwrap_or(0)
    }
    fn u16(&self, o: usize) -> u16 {
        u16::from_le_bytes([self.u8(o), self.u8(o + 1)])
    }
    fn u32(&self, o: usize) -> u32 {
        u32::from_le_bytes([self.u8(o), self.u8(o + 1), self.u8(o + 2), self.u8(o + 3)])
    }

    /// Offset nel VBIOS di una tabella di dati e sue revisioni (formato, contenuto).
    pub fn data_table(&self, index: usize) -> Option<(usize, u8, u8)> {
        let off = self.u16(self.data_table + 4 + 2 * index) as usize;
        if off == 0 || off + 4 > self.bios.len() {
            return None;
        }
        Some((off, self.u8(off + 2), self.u8(off + 3)))
    }

    pub fn has_command(&self, index: usize) -> bool {
        self.u16(self.cmd_table + 4 + 2 * index) != 0
    }

    fn index_iio(&mut self, mut base: usize) {
        const LEN: [usize; 10] = [1, 2, 3, 3, 3, 3, 4, 4, 4, 3];
        while base + 1 < self.bios.len() && self.u8(base) == IIO_START {
            let index = self.u8(base + 1) as usize;
            let start = base + 2;
            base += 2;
            while base < self.bios.len() && self.u8(base) != IIO_END {
                let op = self.u8(base) as usize;
                if op >= LEN.len() {
                    return;
                }
                base += LEN[op];
            }
            if base >= self.bios.len() {
                return;
            }
            self.iio[index] = start as u16;
            // Oltre l'istruzione END (3 byte, come atom_index_iio di Linux).
            base += LEN[IIO_END as usize];
        }
    }

    fn iio_execute(&mut self, card: &mut dyn Card, mut base: usize, index: u32, data: u32) -> u32 {
        let mut temp: u32 = 0xcdcd_cdcd;
        let mask = |bits: u8| if bits == 0 { 0 } else { 0xffff_ffffu32 >> (32 - bits as u32) };
        while base + 3 < self.bios.len() {
            match self.u8(base) {
                IIO_NOP => base += 1,
                IIO_READ => {
                    temp = card.reg_read(self.u16(base + 1) as u32);
                    base += 3;
                }
                IIO_WRITE => {
                    let r = self.u16(base + 1) as u32;
                    card.reg_write(r, temp);
                    self.writes.push((r, temp));
                    base += 3;
                }
                IIO_CLEAR => {
                    temp &= !(mask(self.u8(base + 1)) << self.u8(base + 2));
                    base += 3;
                }
                IIO_SET => {
                    temp |= mask(self.u8(base + 1)) << self.u8(base + 2);
                    base += 3;
                }
                op @ (IIO_MOVE_INDEX | IIO_MOVE_DATA | IIO_MOVE_ATTR) => {
                    let m = mask(self.u8(base + 1));
                    let src = match op {
                        IIO_MOVE_INDEX => index,
                        IIO_MOVE_DATA => data,
                        _ => self.io_attr,
                    };
                    temp &= !(m << self.u8(base + 3));
                    temp |= ((src >> self.u8(base + 2)) & m) << self.u8(base + 3);
                    base += 4;
                }
                IIO_END => return temp,
                _ => {
                    self.warnings.push(String::from("opcode IIO sconosciuto"));
                    return 0;
                }
            }
        }
        0
    }

    fn get_src_int(&mut self, card: &mut dyn Card, e: &mut Exec, attr: u8, ptr: &mut usize, saved: &mut u32) -> u32 {
        let arg = attr & 7;
        let align = ((attr >> 3) & 7) as usize;
        let mut val: u32 = 0xcdcd_cdcd;
        match arg {
            ARG_REG => {
                let idx = self.u16(*ptr) as u32 + self.reg_block;
                *ptr += 2;
                val = match self.io_mode {
                    IO_MM => card.reg_read(idx),
                    IO_PCI | IO_SYSIO => {
                        self.warnings.push(String::from("registri PCI/SYSIO non gestiti"));
                        return 0;
                    }
                    m if m & IO_IIO != 0 => {
                        let b = self.iio[(m & 0x7f) as usize] as usize;
                        if b == 0 {
                            self.warnings.push(format!("metodo IIO {} non definito", m & 0x7f));
                            return 0;
                        }
                        self.iio_execute(card, b, idx, 0)
                    }
                    _ => return 0,
                };
            }
            ARG_PS => {
                let idx = self.u8(*ptr) as usize;
                *ptr += 1;
                val = e.ps.get(idx).copied().unwrap_or_else(|| {
                    self.warnings.push(format!("PS[{}] fuori intervallo", idx));
                    0xcdcd_cdcd
                });
            }
            ARG_WS => {
                let idx = self.u8(*ptr);
                *ptr += 1;
                val = match idx {
                    WS_QUOTIENT => self.divmul[0],
                    WS_REMAINDER => self.divmul[1],
                    WS_DATAPTR => self.data_block,
                    WS_SHIFT => self.shift,
                    WS_OR_MASK => 1u32.wrapping_shl(self.shift),
                    WS_AND_MASK => !1u32.wrapping_shl(self.shift),
                    WS_FB_WINDOW => self.fb_base,
                    WS_ATTRIBUTES => self.io_attr,
                    WS_REGPTR => self.reg_block,
                    i => e.ws.get(i as usize).copied().unwrap_or(0xcdcd_cdcd),
                };
            }
            ARG_ID => {
                let idx = self.u16(*ptr) as u32;
                *ptr += 2;
                val = self.u32((idx + self.data_block) as usize);
            }
            ARG_FB => {
                let idx = self.u8(*ptr) as u32;
                *ptr += 1;
                let i = (self.fb_base / 4 + idx) as usize;
                val = self.scratch.get(i).copied().unwrap_or(0);
            }
            ARG_IMM => {
                match align {
                    0 => {
                        val = self.u32(*ptr);
                        *ptr += 4;
                    }
                    1..=3 => {
                        val = self.u16(*ptr) as u32;
                        *ptr += 2;
                    }
                    _ => {
                        val = self.u8(*ptr) as u32;
                        *ptr += 1;
                    }
                }
                return val;
            }
            ARG_PLL | ARG_MC => {
                *ptr += 1;
                self.warnings.push(String::from("accesso PLL/MC non gestito"));
                val = 0;
            }
            _ => {}
        }
        *saved = val;
        (val & ARG_MASK[align]) >> ARG_SHIFT[align]
    }

    fn get_src(&mut self, card: &mut dyn Card, e: &mut Exec, attr: u8, ptr: &mut usize) -> u32 {
        let mut s = 0;
        self.get_src_int(card, e, attr, ptr, &mut s)
    }

    fn skip_src(&self, attr: u8, ptr: &mut usize) {
        let align = (attr >> 3) & 7;
        match attr & 7 {
            ARG_REG | ARG_ID => *ptr += 2,
            ARG_PLL | ARG_MC | ARG_PS | ARG_WS | ARG_FB => *ptr += 1,
            ARG_IMM => {
                *ptr += match align {
                    0 => 4,
                    1..=3 => 2,
                    _ => 1,
                }
            }
            _ => {}
        }
    }

    fn get_src_direct(&self, align: u8, ptr: &mut usize) -> u32 {
        match align {
            0 => {
                let v = self.u32(*ptr);
                *ptr += 4;
                v
            }
            1..=3 => {
                let v = self.u16(*ptr) as u32;
                *ptr += 2;
                v
            }
            _ => {
                let v = self.u8(*ptr) as u32;
                *ptr += 1;
                v
            }
        }
    }

    fn dst_attr(arg: u8, attr: u8) -> u8 {
        arg | (DST_TO_SRC[((attr >> 3) & 7) as usize][((attr >> 6) & 3) as usize] << 3)
    }

    fn get_dst(&mut self, card: &mut dyn Card, e: &mut Exec, arg: u8, attr: u8, ptr: &mut usize, saved: &mut u32) -> u32 {
        self.get_src_int(card, e, Self::dst_attr(arg, attr), ptr, saved)
    }

    fn skip_dst(&self, arg: u8, attr: u8, ptr: &mut usize) {
        self.skip_src(Self::dst_attr(arg, attr), ptr)
    }

    fn put_dst(&mut self, card: &mut dyn Card, e: &mut Exec, arg: u8, attr: u8, ptr: &mut usize, val: u32, saved: u32) {
        let align = DST_TO_SRC[((attr >> 3) & 7) as usize][((attr >> 6) & 3) as usize] as usize;
        let mut v = val.wrapping_shl(ARG_SHIFT[align]) & ARG_MASK[align];
        v |= saved & !ARG_MASK[align];
        match arg {
            ARG_REG => {
                let idx = self.u16(*ptr) as u32 + self.reg_block;
                *ptr += 2;
                match self.io_mode {
                    IO_MM => {
                        let w = if idx == 0 { v << 2 } else { v };
                        card.reg_write(idx, w);
                        self.writes.push((idx, w));
                    }
                    IO_PCI | IO_SYSIO => self.warnings.push(String::from("registri PCI/SYSIO non gestiti")),
                    m if m & IO_IIO != 0 => {
                        let b = self.iio[(m & 0xff) as usize % 256] as usize;
                        if b == 0 {
                            self.warnings.push(format!("metodo IIO {} non definito", m & 0x7f));
                            return;
                        }
                        self.iio_execute(card, b, idx, v);
                    }
                    _ => {}
                }
            }
            ARG_PS => {
                let idx = self.u8(*ptr) as usize;
                *ptr += 1;
                match e.ps.get_mut(idx) {
                    Some(p) => *p = v,
                    None => self.warnings.push(format!("PS[{}] fuori intervallo", idx)),
                }
            }
            ARG_WS => {
                let idx = self.u8(*ptr);
                *ptr += 1;
                match idx {
                    WS_QUOTIENT => self.divmul[0] = v,
                    WS_REMAINDER => self.divmul[1] = v,
                    WS_DATAPTR => self.data_block = v,
                    WS_SHIFT => self.shift = v,
                    WS_OR_MASK | WS_AND_MASK => {}
                    WS_FB_WINDOW => self.fb_base = v,
                    WS_ATTRIBUTES => self.io_attr = v,
                    WS_REGPTR => self.reg_block = v,
                    i => {
                        if let Some(p) = e.ws.get_mut(i as usize) {
                            *p = v;
                        }
                    }
                }
            }
            ARG_FB => {
                let idx = self.u8(*ptr) as u32;
                *ptr += 1;
                let i = (self.fb_base / 4 + idx) as usize;
                if let Some(p) = self.scratch.get_mut(i) {
                    *p = v;
                }
            }
            ARG_PLL | ARG_MC => {
                *ptr += 1;
                self.warnings.push(String::from("scrittura PLL/MC non gestita"));
            }
            _ => {}
        }
    }

    /// Esegue un'istruzione; restituisce false a fine tabella.
    fn step(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize) -> bool {
        let op = self.u8(*ptr);
        *ptr += 1;
        if op == 0 || op >= OP_CNT {
            if op != 0 {
                self.warnings.push(format!("opcode {} sconosciuto", op));
            }
            return false;
        }
        // Gruppi di 6 opcode per tipo di destinazione (REG, PS, WS, FB, PLL, MC).
        const ARGS6: [u8; 6] = [ARG_REG, ARG_PS, ARG_WS, ARG_FB, ARG_PLL, ARG_MC];
        let dst6 = |base: u8| ARGS6[(op - base) as usize];
        match op {
            1..=6 => self.op_move(card, e, ptr, dst6(1)),
            7..=12 => self.op_alu(card, e, ptr, dst6(7), |d, s| d & s),
            13..=18 => self.op_alu(card, e, ptr, dst6(13), |d, s| d | s),
            19..=24 => self.op_shift(card, e, ptr, dst6(19), true),
            25..=30 => self.op_shift(card, e, ptr, dst6(25), false),
            31..=36 => {
                let (d, s) = self.op_ds(card, e, ptr, dst6(31));
                self.divmul[0] = d.wrapping_mul(s);
            }
            37..=42 => {
                let (d, s) = self.op_ds(card, e, ptr, dst6(37));
                self.divmul = if s != 0 { [d / s, d % s] } else { [0, 0] };
            }
            43..=48 => self.op_alu(card, e, ptr, dst6(43), |d, s| d.wrapping_add(s)),
            49..=54 => self.op_alu(card, e, ptr, dst6(49), |d, s| d.wrapping_sub(s)),
            55 => {
                let port = self.u16(*ptr) as u32;
                *ptr += 2;
                self.io_mode = if port == 0 { IO_MM } else { IO_IIO | port };
            }
            56 => {
                self.io_mode = IO_PCI;
                *ptr += 1;
            }
            57 => {
                self.io_mode = IO_SYSIO;
                *ptr += 1;
            }
            58 => {
                self.reg_block = self.u16(*ptr) as u32;
                *ptr += 2;
            }
            59 => {
                let attr = self.u8(*ptr);
                *ptr += 1;
                self.fb_base = self.get_src(card, e, attr, ptr);
            }
            60..=65 => {
                let (d, s) = self.op_ds(card, e, ptr, dst6(60));
                self.cs_equal = d == s;
                self.cs_above = d > s;
            }
            66 => self.op_switch(card, e, ptr),
            67..=73 => {
                // ALWAYS, EQUAL, BELOW, ABOVE, BELOWOREQUAL, ABOVEOREQUAL, NOTEQUAL
                let target = self.u16(*ptr) as usize;
                *ptr += 2;
                let go = match op {
                    67 => true,
                    68 => self.cs_equal,
                    69 => !(self.cs_above || self.cs_equal),
                    70 => self.cs_above,
                    71 => !self.cs_above,
                    72 => self.cs_above || self.cs_equal,
                    _ => !self.cs_equal,
                };
                if go {
                    *ptr = e.start + target;
                }
            }
            74..=79 => {
                let (d, s) = self.op_ds(card, e, ptr, dst6(74));
                self.cs_equal = d & s == 0;
            }
            80 | 81 => {
                let n = self.u8(*ptr) as u64;
                *ptr += 1;
                crate::arch::cpu::delay_us(if op == 80 { n * 1000 } else { n });
            }
            82 => {
                let idx = self.u8(*ptr) as usize;
                *ptr += 1;
                if self.u16(self.cmd_table + 4 + 2 * idx) != 0 {
                    let shift = e.ps_shift.min(e.ps.len());
                    let r = {
                        let sub = &mut e.ps[shift..];
                        self.execute_locked(card, idx, sub)
                    };
                    if r.is_err() {
                        e.abort = true;
                    }
                }
            }
            83 => self.warnings.push(String::from("opcode REPEAT non gestito")),
            84..=89 => {
                let mut attr = self.u8(*ptr);
                *ptr += 1;
                attr &= 0x38;
                attr |= DEF_DST[(attr >> 3) as usize] << 6;
                let mut dptr = *ptr;
                let mut saved = 0;
                self.get_dst(card, e, dst6(84), attr, ptr, &mut saved);
                self.put_dst(card, e, dst6(84), attr, &mut dptr, 0, saved);
            }
            90 => {}  // NOP
            91 => {}  // EOT
            92..=97 => {
                let attr = self.u8(*ptr);
                *ptr += 1;
                let arg = dst6(92);
                let mut dptr = *ptr;
                let mut saved = 0;
                let mut dst = self.get_dst(card, e, arg, attr, ptr, &mut saved);
                let mask = self.get_src_direct((attr >> 3) & 7, ptr);
                let src = self.get_src(card, e, attr, ptr);
                dst &= mask;
                dst |= src;
                self.put_dst(card, e, arg, attr, &mut dptr, dst, saved);
            }
            98 => *ptr += 1, // POSTCARD
            99 => {}         // BEEP
            100 | 101 => self.warnings.push(String::from("SAVEREG/RESTOREREG non gestiti")),
            102 => {
                let idx = self.u8(*ptr) as usize;
                *ptr += 1;
                self.data_block = match idx {
                    0 => 0,
                    255 => e.start as u32,
                    i => self.u16(self.data_table + 4 + 2 * i) as u32,
                };
            }
            103..=108 => self.op_alu(card, e, ptr, dst6(103), |d, s| d ^ s),
            109..=114 => self.op_shlr(card, e, ptr, dst6(109), true),
            115..=120 => self.op_shlr(card, e, ptr, dst6(115), false),
            121 => *ptr += 1, // DEBUG
            122 => {
                let n = self.u16(*ptr) as usize;
                *ptr += n + 2;
            }
            123 | 124 => {
                let (d, s) = self.op_ds(card, e, ptr, if op == 123 { ARG_PS } else { ARG_WS });
                let v = d as u64 * s as u64;
                self.divmul = [v as u32, (v >> 32) as u32];
            }
            125 | 126 => {
                let (d, s) = self.op_ds(card, e, ptr, if op == 125 { ARG_PS } else { ARG_WS });
                if s != 0 {
                    let v = (d as u64 | ((self.divmul[1] as u64) << 32)) / s as u64;
                    self.divmul = [v as u32, (v >> 32) as u32];
                } else {
                    self.divmul = [0, 0];
                }
            }
            _ => {}
        }
        op != OP_EOT
    }

    /// Operazione destinazione/sorgente senza scrittura (compare, mul, div, test).
    fn op_ds(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize, arg: u8) -> (u32, u32) {
        let attr = self.u8(*ptr);
        *ptr += 1;
        let mut saved = 0;
        let d = self.get_dst(card, e, arg, attr, ptr, &mut saved);
        let s = self.get_src(card, e, attr, ptr);
        (d, s)
    }

    fn op_alu(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize, arg: u8, f: impl Fn(u32, u32) -> u32) {
        let attr = self.u8(*ptr);
        *ptr += 1;
        let mut dptr = *ptr;
        let mut saved = 0;
        let d = self.get_dst(card, e, arg, attr, ptr, &mut saved);
        let s = self.get_src(card, e, attr, ptr);
        self.put_dst(card, e, arg, attr, &mut dptr, f(d, s), saved);
    }

    fn op_move(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize, arg: u8) {
        let attr = self.u8(*ptr);
        *ptr += 1;
        let mut dptr = *ptr;
        let mut saved = 0;
        if (attr >> 3) & 7 != SRC_DWORD {
            self.get_dst(card, e, arg, attr, ptr, &mut saved);
        } else {
            self.skip_dst(arg, attr, ptr);
            saved = 0xcdcd_cdcd;
        }
        let s = self.get_src(card, e, attr, ptr);
        self.put_dst(card, e, arg, attr, &mut dptr, s, saved);
    }

    /// SHIFT_LEFT / SHIFT_RIGHT: scorrimento di un campo con quantità immediata.
    fn op_shift(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize, arg: u8, left: bool) {
        let mut attr = self.u8(*ptr);
        *ptr += 1;
        attr &= 0x38;
        attr |= DEF_DST[(attr >> 3) as usize] << 6;
        let mut dptr = *ptr;
        let mut saved = 0;
        let d = self.get_dst(card, e, arg, attr, ptr, &mut saved);
        let sh = self.get_src_direct(4, ptr);
        let v = if left { d.wrapping_shl(sh) } else { d.wrapping_shr(sh) };
        self.put_dst(card, e, arg, attr, &mut dptr, v, saved);
    }

    /// SHL / SHR: scorrimento sul valore intero della destinazione.
    fn op_shlr(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize, arg: u8, left: bool) {
        let attr = self.u8(*ptr);
        *ptr += 1;
        let dst_align = DST_TO_SRC[((attr >> 3) & 7) as usize][((attr >> 6) & 3) as usize] as usize;
        let mut dptr = *ptr;
        let mut saved = 0;
        self.get_dst(card, e, arg, attr, ptr, &mut saved);
        let mut d = saved;
        let sh = self.get_src(card, e, attr, ptr);
        d = if left { d.wrapping_shl(sh) } else { d.wrapping_shr(sh) };
        d &= ARG_MASK[dst_align];
        d >>= ARG_SHIFT[dst_align];
        self.put_dst(card, e, arg, attr, &mut dptr, d, saved);
    }

    fn op_switch(&mut self, card: &mut dyn Card, e: &mut Exec, ptr: &mut usize) {
        let attr = self.u8(*ptr);
        *ptr += 1;
        let src = self.get_src(card, e, attr, ptr);
        while self.u16(*ptr) != CASE_END {
            if self.u8(*ptr) == CASE_MAGIC {
                *ptr += 1;
                let val = self.get_src(card, e, (attr & 0x38) | ARG_IMM, ptr);
                let target = self.u16(*ptr) as usize;
                if val == src {
                    *ptr = e.start + target;
                    return;
                }
                *ptr += 2;
            } else {
                self.warnings.push(String::from("switch con caso non valido"));
                return;
            }
        }
        *ptr += 2;
    }

    fn execute_locked(&mut self, card: &mut dyn Card, index: usize, ps: &mut [u32]) -> Result<(), String> {
        let base = self.u16(self.cmd_table + 4 + 2 * index) as usize;
        if base == 0 {
            return Err(format!("tabella di comando {} assente", index));
        }
        if self.depth >= 32 {
            return Err(String::from("troppe chiamate annidate"));
        }
        self.depth += 1;
        let ws = self.u8(base + CT_WS_PTR) as usize;
        let ps_off = (self.u8(base + CT_PS_PTR) & 0x7f) as usize;
        let _len = self.u16(base + CT_SIZE_PTR);
        let mut e = Exec { ps, ps_shift: ps_off / 4, ws: vec![0; ws], start: base, abort: false, ops: 0 };
        let mut ptr = base + CT_CODE_PTR;
        let t0 = crate::arch::cpu::rdtsc();
        let mut result = Ok(());
        loop {
            if e.abort {
                result = Err(format!("tabella {} interrotta a {:#x}", index, ptr));
                break;
            }
            e.ops += 1;
            // Il tempo si guarda a ogni operazione: con le attese (fino a 255 ms) e le chiamate
            // ad altre tabelle, ogni 4096 operazioni voleva dire minuti di ciclo principale fermo.
            if crate::arch::cpu::elapsed_us(t0) > 5_000_000 {
                result = Err(format!("tabella {} ferma in un ciclo a {:#x}", index, ptr));
                break;
            }
            if !self.step(card, &mut e, &mut ptr) {
                break;
            }
        }
        self.depth -= 1;
        result
    }

    /// Esegue una tabella di comando con i parametri `ps` (in/out, in dword).
    /// Lo spazio dei parametri è ampio: le tabelle chiamate da altre usano la parte successiva.
    pub fn execute(&mut self, card: &mut dyn Card, index: usize, ps: &mut [u32]) -> Result<(), String> {
        self.data_block = 0;
        self.reg_block = 0;
        self.fb_base = 0;
        self.io_mode = IO_MM;
        self.divmul = [0, 0];
        self.writes.clear();
        self.warnings.clear();
        let mut space = vec![0u32; 256];
        space[..ps.len()].copy_from_slice(ps);
        let r = self.execute_locked(card, index, &mut space);
        ps.copy_from_slice(&space[..ps.len()]);
        r
    }
}
