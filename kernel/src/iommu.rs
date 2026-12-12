//! IOMMU Intel VT-d (tabella ACPI DMAR).
//!
//! Alcuni firmware attivano la protezione DMA durante l'avvio. Se resta
//! attiva dopo ExitBootServices, i nostri driver non possono usare il DMA.
//! Per ora la disattiviamo, come fa un sistema operativo prima di
//! configurarla per conto proprio. In seguito la useremo per limitare il DMA
//! di ogni dispositivo alla sua memoria.

use alloc::vec::Vec;
use core::ptr::{read_unaligned, read_volatile, write_volatile};

const GCMD: u64 = 0x18;
const GSTS: u64 = 0x1c;
const PMEN: u64 = 0x64;
const GSTS_TES: u32 = 1 << 31;
const PMEN_EPM: u32 = 1 << 31;
const PMEN_PRS: u32 = 1 << 0;
/// Bit di GSTS da riportare in GCMD quando si cambia un solo comando
/// (si escludono quelli "una tantum", come da specifica VT-d).
const GSTS_PERSISTENT: u32 = 0x96ff_ffff;

#[derive(Clone, Copy)]
pub struct VtdUnit {
    pub base: u64,
    pub segment: u16,
}

pub struct VtdStatus {
    pub translation: bool,
    pub protected_memory: bool,
}

/// Unità di rimappatura DMA descritte nella tabella DMAR.
pub fn parse_dmar(addr: u64) -> Vec<VtdUnit> {
    let rd16 = |a: u64| unsafe { read_unaligned(a as *const u16) };
    let len = unsafe { read_unaligned((addr + 4) as *const u32) } as u64;
    let mut out = Vec::new();
    let mut p = addr + 48;
    while p + 4 <= addr + len {
        let ty = rd16(p);
        let l = rd16(p + 2) as u64;
        if l < 4 {
            break;
        }
        if ty == 0 && l >= 16 {
            out.push(VtdUnit { segment: rd16(p + 6), base: unsafe { read_unaligned((p + 8) as *const u64) } });
        }
        p += l;
    }
    out
}

fn r32(u: &VtdUnit, off: u64) -> u32 {
    unsafe { read_volatile((u.base + off) as *const u32) }
}

fn w32(u: &VtdUnit, off: u64, v: u32) {
    unsafe { write_volatile((u.base + off) as *mut u32, v) }
}

pub fn status(u: &VtdUnit) -> VtdStatus {
    let gsts = r32(u, GSTS);
    let pmen = r32(u, PMEN);
    VtdStatus {
        translation: gsts != 0xffff_ffff && gsts & GSTS_TES != 0,
        protected_memory: pmen != 0xffff_ffff && pmen & (PMEN_EPM | PMEN_PRS) != 0,
    }
}

/// Disattiva traslazione e regioni protette. Solo dopo ExitBootServices.
pub fn disable(u: &VtdUnit) -> bool {
    let s = status(u);
    let mut ok = true;
    if s.translation {
        let gsts = r32(u, GSTS);
        w32(u, GCMD, (gsts & GSTS_PERSISTENT) & !GSTS_TES);
        ok &= crate::drivers::mmio::wait_until(100_000, || r32(u, GSTS) & GSTS_TES == 0);
    }
    if s.protected_memory {
        w32(u, PMEN, 0);
        ok &= crate::drivers::mmio::wait_until(100_000, || r32(u, PMEN) & PMEN_PRS == 0);
    }
    ok
}
