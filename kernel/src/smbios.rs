//! Tabelle SMBIOS del firmware: scheda madre, BIOS e moduli di memoria. Solo letture,
//! prima dell'uscita dal firmware (le tabelle stanno in memoria del firmware).
//!
//! Servono a controllare la configurazione del PC dal registro: quali slot di RAM sono
//! occupati, con che moduli e a che frequenza lavorano (la banda della memoria dipende da
//! canali e frequenza).

use crate::efi;
use alloc::{format, string::String, vec::Vec};

/// SMBIOS 3 (punto di ingresso a 64 bit) e SMBIOS 2.x.
const SMBIOS3_GUID: efi::Guid = efi::Guid::new(0xf2fd1544, 0x9794, 0x4a2c, [0x99, 0x2e, 0xe5, 0xbb, 0xcf, 0x20, 0xe3, 0x94]);
const SMBIOS_GUID: efi::Guid = efi::Guid::new(0xeb9d2d31, 0x2d88, 0x11d3, [0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d]);

/// Un posto per un modulo di memoria (struttura di tipo 17).
pub struct Dimm {
    /// Nome dello slot (per esempio "ChannelA-DIMM1") e del banco.
    pub locator: String,
    pub bank: String,
    /// MiB; 0 = slot vuoto.
    pub size_mb: u64,
    pub kind: &'static str,
    /// Frequenza massima dichiarata dal modulo e frequenza in uso (MT/s; 0 = non detta).
    pub speed: u16,
    pub configured: u16,
    pub maker: String,
    pub part: String,
}

pub struct Info {
    pub version: (u8, u8),
    /// Produttore e modello della scheda madre (tipo 2), BIOS (tipo 0).
    pub board: String,
    pub bios: String,
    pub dimms: Vec<Dimm>,
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]])
}

/// Stringa numero `idx` (da 1) dell'area delle stringhe di una struttura.
fn string(strings: &[u8], idx: u8) -> String {
    if idx == 0 {
        return String::new();
    }
    strings
        .split(|&c| c == 0)
        .nth(idx as usize - 1)
        .map(|s| String::from(core::str::from_utf8(s).unwrap_or("").trim()))
        .unwrap_or_default()
}

fn memory_kind(t: u8) -> &'static str {
    match t {
        0x12 => "DDR",
        0x13 => "DDR2",
        0x18 => "DDR3",
        0x1a => "DDR4",
        0x1b => "LPDDR",
        0x1c => "LPDDR2",
        0x1d => "LPDDR3",
        0x1e => "LPDDR4",
        0x22 => "DDR5",
        0x23 => "LPDDR5",
        _ => "",
    }
}

/// Legge le tabelle SMBIOS (solo prima dell'uscita dal firmware).
pub fn read() -> Option<Info> {
    let (version, addr, len) = if let Some(p) = efi::config_table(&SMBIOS3_GUID) {
        let e = unsafe { core::slice::from_raw_parts(p as *const u8, 24) };
        if &e[0..5] != b"_SM3_" {
            return None;
        }
        ((e[7], e[8]), u64_at(e, 0x10), u32_at(e, 0x0c) as usize)
    } else {
        let p = efi::config_table(&SMBIOS_GUID)?;
        let e = unsafe { core::slice::from_raw_parts(p as *const u8, 31) };
        if &e[0..4] != b"_SM_" {
            return None;
        }
        ((e[6], e[7]), u32_at(e, 0x18) as u64, u16_at(e, 0x16) as usize)
    };
    if addr == 0 || len == 0 {
        return None;
    }
    let t = unsafe { core::slice::from_raw_parts(addr as *const u8, len.min(1 << 20)) };
    let mut info = Info { version, board: String::new(), bios: String::new(), dimms: Vec::new() };
    let mut o = 0usize;
    while o + 4 <= t.len() {
        let (kind, slen) = (t[o], t[o + 1] as usize);
        if slen < 4 || o + slen > t.len() {
            break;
        }
        // Area delle stringhe: fino a due zeri di fila.
        let mut e = o + slen;
        while e + 1 < t.len() && !(t[e] == 0 && t[e + 1] == 0) {
            e += 1;
        }
        let s = &t[o..o + slen];
        let strings = &t[o + slen..e.min(t.len())];
        match kind {
            0 if slen >= 0x09 => {
                info.bios = format!("{} {} ({})", string(strings, s[4]), string(strings, s[5]), string(strings, s[8]));
            }
            2 if slen >= 0x07 => {
                info.board = format!("{} {}", string(strings, s[4]), string(strings, s[5]));
            }
            17 if slen >= 0x15 => {
                let size = u16_at(s, 0x0c);
                let size_mb = match size {
                    0 | 0xffff => 0,
                    0x7fff if slen >= 0x20 => (u32_at(s, 0x1c) & 0x7fff_ffff) as u64,
                    v if v & 0x8000 != 0 => ((v & 0x7fff) as u64) / 1024,
                    v => v as u64,
                };
                info.dimms.push(Dimm {
                    locator: string(strings, s[0x10]),
                    bank: string(strings, s[0x11]),
                    size_mb,
                    kind: memory_kind(s[0x12]),
                    speed: if slen >= 0x17 { u16_at(s, 0x15) } else { 0 },
                    configured: if slen >= 0x22 { u16_at(s, 0x20) } else { 0 },
                    maker: if slen >= 0x18 { string(strings, s[0x17]) } else { String::new() },
                    part: if slen >= 0x1b { string(strings, s[0x1a]) } else { String::new() },
                });
            }
            127 => break,
            _ => {}
        }
        o = e + 2;
    }
    Some(info)
}
