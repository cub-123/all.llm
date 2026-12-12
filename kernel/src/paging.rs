//! Tabelle delle pagine di all.llm.
//!
//! Mappatura identità (indirizzo virtuale = fisico) di tutto lo spazio
//! fisico indirizzabile, con pagine da 1 GiB dove possibile e da 2 MiB dove
//! una zona mescola RAM e dispositivi:
//! - RAM: write-back (in cache);
//! - tutto il resto (registri dei dispositivi, aperture PCI): non in cache;
//! - framebuffer: write-combining, molto più veloce per la grafica.
//!
//! Sostituiscono quelle del firmware, che stanno in memoria "boot services"
//! che vogliamo riutilizzare.

use crate::arch::cpu;
use crate::efi::{self, MemoryDescriptor};
use crate::phys;
use alloc::vec::Vec;

const PRESENT: u64 = 1 << 0;
const WRITABLE: u64 = 1 << 1;
const PWT: u64 = 1 << 3;
const PCD: u64 = 1 << 4;
const HUGE: u64 = 1 << 7;

const GIB: u64 = 1 << 30;
const MIB2: u64 = 2 << 20;

/// PAT: come quella predefinita, ma con la voce 1 in write-combining (WC).
/// Voci: 0 WB, 1 WC, 2 UC-, 3 UC, 4 WB, 5 WT, 6 UC-, 7 UC.
const PAT_VALUE: u64 = 0x0007_0406_0007_0106;
const IA32_PAT: u32 = 0x277;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ram,
    Device,
    FrameBuffer,
}

fn flags(k: Kind) -> u64 {
    match k {
        Kind::Ram => PRESENT | WRITABLE,                     // PAT 0 = WB
        Kind::FrameBuffer => PRESENT | WRITABLE | PWT,       // PAT 1 = WC
        Kind::Device => PRESENT | WRITABLE | PWT | PCD,      // PAT 3 = UC
    }
}

fn is_ram(ty: u32) -> bool {
    matches!(
        ty,
        efi::LOADER_CODE
            | efi::LOADER_DATA
            | efi::BOOT_SERVICES_CODE
            | efi::BOOT_SERVICES_DATA
            | efi::RUNTIME_SERVICES_CODE
            | efi::RUNTIME_SERVICES_DATA
            | efi::CONVENTIONAL_MEMORY
            | efi::ACPI_RECLAIM_MEMORY
            | efi::ACPI_NVS_MEMORY
            | efi::PERSISTENT_MEMORY
    )
}

pub struct Report {
    pub mapped: u64,
    pub pages_1g: usize,
    pub pages_2m: usize,
    pub table_bytes: u64,
    pub five_level: bool,
}

/// Imposta la PAT con il write-combining. Va eseguita su ogni CPU.
pub fn set_pat() {
    cpu::wrmsr(IA32_PAT, PAT_VALUE);
}

fn table() -> Option<*mut u64> {
    // Sotto 4 GiB: i processori secondari caricano CR3 mentre sono a 32 bit.
    phys::alloc_zeroed(4096, 4096, Some(1 << 32)).map(|p| p as *mut u64)
}

/// Costruisce le tabelle e le attiva sulla CPU corrente.
pub fn init(
    descs: &[MemoryDescriptor],
    phys_bits: u32,
    page1g: bool,
    framebuffer: Option<(u64, u64)>,
) -> Result<Report, &'static str> {
    // Zone di RAM (inizio, fine), ordinate.
    let mut ram: Vec<(u64, u64)> =
        descs.iter().filter(|d| is_ram(d.ty)).map(|d| (d.phys_start, d.phys_start + d.num_pages * 4096)).collect();
    ram.sort_unstable();
    let ram_end = ram.iter().map(|r| r.1).max().unwrap_or(GIB);

    // Quanto mappare: tutto lo spazio fisico (fino a 64 TiB) se ci sono le
    // pagine da 1 GiB; altrimenti RAM + 64 GiB per le aperture dei dispositivi.
    let bits = phys_bits.clamp(32, 46);
    let limit = if page1g { 1u64 << bits } else { ((ram_end + 64 * GIB).min(1u64 << bits)).max(4 * GIB) };
    let limit = limit.div_ceil(GIB) * GIB;

    let kind_of = |start: u64, end: u64| -> Kind {
        if let Some((fs, fe)) = framebuffer {
            if start < fe && fs < end {
                return Kind::FrameBuffer;
            }
        }
        // Basta che una parte della zona sia RAM: i dispositivi sono allineati
        // ad almeno 2 MiB, mentre la RAM può avere bordi irregolari.
        let i = ram.partition_point(|r| r.1 <= start);
        if i < ram.len() && ram[i].0 < end { Kind::Ram } else { Kind::Device }
    };

    let mut report = Report { mapped: limit, pages_1g: 0, pages_2m: 0, table_bytes: 0, five_level: false };
    let pml4 = table().ok_or("memoria esaurita per le tabelle delle pagine")?;
    report.table_bytes += 4096;
    let mut pdpt: *mut u64 = core::ptr::null_mut();

    let mut gb = 0u64;
    while gb < limit {
        let l4 = ((gb >> 39) & 511) as usize;
        let l3 = ((gb >> 30) & 511) as usize;
        if l3 == 0 || pdpt.is_null() {
            pdpt = table().ok_or("memoria esaurita per le tabelle delle pagine")?;
            report.table_bytes += 4096;
            unsafe { *pml4.add(l4) = pdpt as u64 | PRESENT | WRITABLE };
        }
        // Una sola pagina da 1 GiB se tutta la zona è dello stesso tipo. Le zone
        // senza RAM né framebuffer (la gran parte) non vanno esaminate a pezzi.
        let kinds: Vec<Kind> = if kind_of(gb, gb + GIB) == Kind::Device {
            alloc::vec![Kind::Device; 512]
        } else {
            (0..512).map(|i| kind_of(gb + i * MIB2, gb + (i + 1) * MIB2)).collect()
        };
        let uniform = kinds.iter().all(|k| *k == kinds[0]);
        if page1g && uniform {
            unsafe { *pdpt.add(l3) = gb | HUGE | flags(kinds[0]) };
            report.pages_1g += 1;
        } else {
            let pd = table().ok_or("memoria esaurita per le tabelle delle pagine")?;
            report.table_bytes += 4096;
            for (i, k) in kinds.iter().enumerate() {
                unsafe { *pd.add(i) = (gb + i as u64 * MIB2) | HUGE | flags(*k) };
            }
            report.pages_2m += 512;
            unsafe { *pdpt.add(l3) = pd as u64 | PRESENT | WRITABLE };
        }
        gb += GIB;
    }

    // Se il firmware usa la paginazione a 5 livelli, serve un livello in più.
    let mut root = pml4 as u64;
    if cpu::read_cr4() & (1 << 12) != 0 {
        let pml5 = table().ok_or("memoria esaurita per le tabelle delle pagine")?;
        unsafe { *pml5 = pml4 as u64 | PRESENT | WRITABLE };
        root = pml5 as u64;
        report.five_level = true;
        report.table_bytes += 4096;
    }

    set_pat();
    unsafe {
        core::arch::asm!("wbinvd", options(nostack));
        core::arch::asm!("mov cr3, {}", in(reg) root, options(nostack));
    }
    Ok(report)
}
