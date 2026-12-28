//! IOMMU AMD-Vi (tabella ACPI IVRS).
//!
//! L'IOMMU sta fra i dispositivi PCI e la memoria: per ogni dispositivo (identificato da
//! bus:dispositivo.funzione) una voce della tabella dei dispositivi dice se può leggere e
//! scrivere la memoria e con quali tabelle delle pagine. all.llm la usa così:
//! - modo "protetto" (predefinito): i dispositivi che all.llm usa (schede video, schede di rete
//!   con driver, NVMe) vedono tutta la RAM attraverso tabelle delle pagine a identità, tranne
//!   codice e costanti del kernel (sola lettura: le GPU leggono i programmi incorporati),
//!   tabelle delle pagine della CPU e strutture dell'IOMMU (inaccessibili). Tutti gli altri
//!   (USB, audio, SATA, Wi-Fi, dispositivi collegati dopo l'avvio...) non possono fare DMA.
//!   Un accesso rifiutato finisce nel registro degli eventi.
//! - modo "passthrough": DMA libero per tutti, solo registro degli eventi.
//! - modo "spento": IOMMU lasciata com'è (spenta dal firmware).
//!
//! Il modo si sceglie con `POST /api/iommu` (file `impostazioni/iommu` dell'archivio) e vale
//! dal riavvio successivo. Riferimento: driver Linux `amd_iommu` (init.c, iommu.c,
//! amd_iommu_types.h) e specifica AMD I/O Virtualization Technology.

use alloc::{format, string::String, vec, vec::Vec};
use core::ptr::{read_unaligned, read_volatile, write_volatile};
use core::sync::atomic::{AtomicU8, Ordering};
use spin::Mutex;

// Registri (MMIO).
const DEV_TABLE: u64 = 0x00;
const CMD_BUF: u64 = 0x08;
const EVT_BUF: u64 = 0x10;
const CONTROL: u64 = 0x18;
const EXCL_BASE: u64 = 0x20;
const EXCL_LIMIT: u64 = 0x28;
const EFR: u64 = 0x30;
const CMD_HEAD: u64 = 0x2000;
const CMD_TAIL: u64 = 0x2008;
const EVT_HEAD: u64 = 0x2010;
const EVT_TAIL: u64 = 0x2018;
const STATUS: u64 = 0x2020;

// Bit del registro di controllo.
const C_IOMMU_EN: u64 = 1 << 0;
const C_HT_TUN: u64 = 1 << 1;
const C_EVT_LOG: u64 = 1 << 2;
const C_EVT_INT: u64 = 1 << 3;
const C_COMWAIT_INT: u64 = 1 << 4;
const C_INV_TIMEOUT: u64 = 7 << 5;
const C_INV_TIMEOUT_1S: u64 = 4 << 5;
const C_PASSPW: u64 = 1 << 8;
const C_RESPASSPW: u64 = 1 << 9;
const C_COHERENT: u64 = 1 << 10;
const C_ISOC: u64 = 1 << 11;
const C_CMDBUF: u64 = 1 << 12;
const C_PPR_ALL: u64 = 7 << 13;
const C_GA_LOG: u64 = 3 << 28;
const C_GAPPI: u64 = 1 << 55;

// Stato.
const S_EVT_OVERFLOW: u32 = 1 << 0;
const S_EVT_RUN: u32 = 1 << 3;

/// Comandi ed eventi da 16 byte: 512 voci = 8 KiB (lunghezza codificata 9 = 2^9).
const ENTRIES: u32 = 512;
const RING: u32 = ENTRIES * 16;
const LEN_512: u64 = 9 << 56;
/// Tabella dei dispositivi: 65536 voci da 32 byte (2 MiB).
const DEV_ENTRIES: usize = 65536;

// Voce della tabella dei dispositivi (prima parola a 64 bit).
const DTE_V: u64 = 1 << 0;
const DTE_TV: u64 = 1 << 1;
const DTE_IR: u64 = 1 << 61;
const DTE_IW: u64 = 1 << 62;
/// Tabelle delle pagine a 4 livelli (campo Mode, bit 11:9).
const DTE_MODE_4: u64 = 4 << 9;
// Voci delle tabelle delle pagine (formato v1 di AMD): presente, livello successivo (bit 11:9,
// 0 = pagina), permessi di lettura e scrittura.
const PTE_PR: u64 = 1 << 0;
const PTE_IR: u64 = 1 << 61;
const PTE_IW: u64 = 1 << 62;
const PTE_ADDR: u64 = 0x000f_ffff_ffff_f000;
/// Domini (etichette delle cache di traduzione): 0 è riservato.
const DOM_FREE: u64 = 1;
const DOM_BLOCKED: u64 = 2;

const EFR_IA: u64 = 1 << 6;

// Comandi.
const CMD_COMPLETION_WAIT: u32 = 1;
const CMD_INV_DEV_ENTRY: u32 = 2;
const CMD_INV_IOMMU_PAGES: u32 = 3;
const CMD_INV_ALL: u32 = 8;

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Off,
    Passthrough,
    Protected,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "spento",
            Mode::Passthrough => "passthrough",
            Mode::Protected => "protetto",
        }
    }
    fn from(s: &str) -> Option<Mode> {
        match s.trim() {
            "spento" => Some(Mode::Off),
            "passthrough" => Some(Mode::Passthrough),
            "protetto" => Some(Mode::Protected),
            _ => None,
        }
    }
}

/// Unità IOMMU dalla IVRS.
#[derive(Clone, Copy)]
pub struct Unit {
    /// Dispositivo PCI dell'IOMMU stessa (bus << 8 | dispositivo << 3 | funzione).
    pub devid: u16,
    pub base: u64,
    pub segment: u16,
    /// Flag del blocco IVHD (HtTunEn, PassPW, ResPassPW, Isoc, IotlbSup, Coherent, ...).
    pub flags: u8,
    /// Immagine dell'EFR nella IVRS (blocchi 0x11/0x40), 0 altrimenti.
    pub efr: u64,
    pub ivhd: u8,
}

/// Regione di memoria dichiarata dal firmware (IVMD): da lasciare accessibile ai dispositivi.
#[derive(Clone, Copy)]
pub struct Ivmd {
    pub ty: u8,
    pub flags: u8,
    pub first: u16,
    pub last: u16,
    pub start: u64,
    pub len: u64,
}

#[derive(Clone, Default)]
pub struct Ivrs {
    pub ivinfo: u32,
    pub units: Vec<Unit>,
    /// Intervalli di dispositivi coperti (primo, ultimo).
    pub ranges: Vec<(u16, u16)>,
    /// Alias: i dispositivi da primo a ultimo usano l'identificativo `sorgente` per il DMA.
    pub aliases: Vec<(u16, u16, u16)>,
    /// Dispositivi speciali: (varietà 1 = IOAPIC, 2 = HPET; numero; identificativo usato).
    pub special: Vec<(u8, u8, u16)>,
    pub ivmd: Vec<Ivmd>,
}

pub fn bdf(id: u16) -> String {
    format!("{:02x}:{:02x}.{}", id >> 8, (id >> 3) & 31, id & 7)
}

/// Legge la tabella IVRS. Come Linux, dei blocchi IVHD che descrivono la stessa IOMMU con
/// formati diversi (0x10, 0x11, 0x40) usa solo quelli del tipo più alto.
pub fn parse_ivrs(addr: u64) -> Ivrs {
    let len = unsafe { read_unaligned((addr + 4) as *const u32) } as usize;
    let len = len.clamp(48, 1 << 20);
    let d = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    let u16_at = |p: usize| u16::from_le_bytes([d[p], d[p + 1]]);
    let u32_at = |p: usize| u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]);
    let u64_at = |p: usize| u32_at(p) as u64 | (u32_at(p + 4) as u64) << 32;
    let mut out = Ivrs { ivinfo: u32_at(36), ..Default::default() };
    // Tipo di IVHD da usare.
    let mut target = 0u8;
    let mut p = 48;
    while p + 4 <= len {
        let (t, l) = (d[p], u16_at(p + 2) as usize);
        if l < 4 {
            break;
        }
        if matches!(t, 0x10 | 0x11 | 0x40) {
            target = target.max(t);
        }
        p += l;
    }
    let mut p = 48;
    while p + 4 <= len {
        let (t, flags, l) = (d[p], d[p + 1], u16_at(p + 2) as usize);
        if l < 4 || p + l > len {
            break;
        }
        if t == target && l >= 24 {
            let hl = if t == 0x10 { 24 } else { 40 };
            out.units.push(Unit {
                devid: u16_at(p + 4),
                base: u64_at(p + 8),
                segment: u16_at(p + 16),
                flags,
                efr: if t == 0x10 || l < 40 { 0 } else { u64_at(p + 24) },
                ivhd: t,
            });
            // Voci dei dispositivi.
            let mut q = p + hl;
            let mut range_start: Option<(u16, Option<u16>)> = None; // (primo, alias)
            while q + 4 <= p + l {
                let et = d[q];
                let n = match et {
                    0..=0x3f => 4,
                    0x40..=0x7f => 8,
                    0xf0 if q + 22 <= p + l => 22 + d[q + 21] as usize,
                    _ => break,
                };
                if q + n > p + l {
                    break;
                }
                let id = u16_at(q + 1);
                match et {
                    1 => out.ranges.push((0, 0xffff)),
                    2 | 0x46 => out.ranges.push((id, id)),
                    3 | 0x47 => range_start = Some((id, None)),
                    0x43 => range_start = Some((id, Some(u16_at(q + 5)))),
                    4 => {
                        if let Some((first, alias)) = range_start.take() {
                            out.ranges.push((first, id));
                            if let Some(src) = alias {
                                out.aliases.push((first, id, src));
                            }
                        }
                    }
                    0x42 => {
                        out.ranges.push((id, id));
                        out.aliases.push((id, id, u16_at(q + 5)));
                    }
                    0x48 => out.special.push((d[q + 7], d[q + 4], u16_at(q + 5))),
                    _ => {}
                }
                q += n;
            }
        } else if matches!(t, 0x20..=0x22) && l >= 32 {
            let id = u16_at(p + 4);
            let (first, last) = match t {
                0x20 => (0, 0xffff),
                0x21 => (id, id),
                _ => (id, u16_at(p + 6)),
            };
            out.ivmd.push(Ivmd { ty: t, flags, first, last, start: u64_at(p + 16), len: u64_at(p + 24) });
        }
        p += l;
    }
    out
}

fn r64(base: u64, off: u64) -> u64 {
    unsafe { read_volatile((base + off) as *const u64) }
}

fn w64(base: u64, off: u64, v: u64) {
    unsafe { write_volatile((base + off) as *mut u64, v) }
}

fn r32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

fn w32(base: u64, off: u64, v: u32) {
    unsafe { write_volatile((base + off) as *mut u32, v) }
}

/// Riga del registro di avvio per un'unità (prima di toccarla).
pub fn describe(u: &Unit) -> String {
    let ctl = r64(u.base, CONTROL);
    if ctl == u64::MAX {
        return format!("AMD-Vi {} a {:#x}: registri non accessibili", bdf(u.devid), u.base);
    }
    let efr = r64(u.base, EFR);
    format!(
        "AMD-Vi {} a {:#x} (IVHD {:#x}): {}, EFR {:#x}",
        bdf(u.devid),
        u.base,
        u.ivhd,
        if ctl & C_IOMMU_EN != 0 { "ATTIVA (lasciata dal firmware)" } else { "spenta" },
        if efr != 0 { efr } else { u.efr }
    )
}

/// Stato di un'unità attivata da all.llm.
struct Live {
    unit: Unit,
    cmd: u64,
    cmd_tail: u32,
    sem: u64,
    seq: u64,
    evt: u64,
    evt_head: u32,
    /// Ultimi eventi (testo), per `GET /api/iommu`.
    recent: Vec<String>,
    events: u64,
    overflows: u64,
    /// Ultimo accesso rifiutato: (dispositivo, indirizzo, scrittura).
    last_fault: Option<(u16, u64, bool)>,
    /// Eventi per dispositivo (identificativo, numero).
    per_dev: Vec<(u16, u64)>,
}

static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());
/// Dispositivi PCI e loro stato (identificativo, nome, libero).
static DEVICES: Mutex<Vec<(u16, String, bool)>> = Mutex::new(Vec::new());
static IVRS_INFO: Mutex<Option<Ivrs>> = Mutex::new(None);
static MODE: AtomicU8 = AtomicU8::new(0);
/// Modo scelto per il prossimo avvio (0 = come ora).
static NEXT_MODE: AtomicU8 = AtomicU8::new(0);
static RESULT: Mutex<String> = Mutex::new(String::new());
/// I dispositivi liberi usano le tabelle delle pagine (non il passthrough).
static TABLES_ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Esito dell'ultima prova della protezione.
static TEST: Mutex<String> = Mutex::new(String::new());
/// Riga per la pagina (italiano, inglese).
static SUMMARY: Mutex<Option<(String, String)>> = Mutex::new(None);

pub fn set_summary(it: String, en: String) {
    *SUMMARY.lock() = Some((it, en));
}

/// Stato dell'IOMMU per `/api/stato` (null se il PC non ne ha una).
pub fn summary_json() -> String {
    match SUMMARY.try_lock().as_deref() {
        Some(Some((it, en))) => format!(
            "{{\"testo\":\"{}\",\"testo_en\":\"{}\"}}",
            crate::net::http::json_escape(it),
            crate::net::http::json_escape(en)
        ),
        _ => String::from("null"),
    }
}

/// Pagina di prova nelle costanti del kernel: i dispositivi la possono leggere, non scrivere.
#[repr(C, align(4096))]
struct ProbePage([u8; 4096]);
static PROBE: ProbePage = ProbePage([0x5a; 4096]);

const SETTINGS: &str = "impostazioni/iommu";

fn mode_code(m: Mode) -> u8 {
    match m {
        Mode::Off => 1,
        Mode::Passthrough => 2,
        Mode::Protected => 3,
    }
}

fn mode_of(c: u8) -> Option<Mode> {
    match c {
        1 => Some(Mode::Off),
        2 => Some(Mode::Passthrough),
        3 => Some(Mode::Protected),
        _ => None,
    }
}

/// Il dispositivo fa DMA per all.llm: schede video (anche il framebuffer della console),
/// schede di rete con driver, controller NVMe.
fn used_by_allm(d: &crate::pci::PciDevice) -> bool {
    d.class == 0x03 || (d.class == 0x02 && crate::net::supported(d)) || (d.class == 0x01 && d.subclass == 0x08)
}

/// Permesso dei dispositivi su una zona di memoria.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Perm {
    None,
    Read,
    ReadWrite,
}

/// Costruttore delle tabelle delle pagine dell'IOMMU: identità sulla RAM, con eccezioni.
struct Pages<'a> {
    /// RAM (inizio, fine), ordinata e senza sovrapposizioni.
    ram: &'a [(u64, u64)],
    /// Eccezioni (inizio, fine, permesso), ordinate e senza sovrapposizioni.
    special: &'a [(u64, u64, Perm)],
    /// Blocco delle tabelle (indirizzo, pagine); con `count_only` si contano soltanto.
    pool: u64,
    cap: u64,
    used: u64,
    count_only: bool,
    /// Pagine da 2 MiB e 1 GiB ammesse.
    large: bool,
    leaves: [u64; 3],
}

enum Kind {
    Uniform(Perm),
    Mixed,
}

impl Pages<'_> {
    fn kind(&self, s: u64, e: u64) -> Kind {
        // Eccezioni nella zona.
        let i = self.special.partition_point(|r| r.1 <= s);
        if i < self.special.len() && self.special[i].0 < e {
            let r = self.special[i];
            return if r.0 <= s && r.1 >= e { Kind::Uniform(r.2) } else { Kind::Mixed };
        }
        // Quanta RAM c'è.
        let j = self.ram.partition_point(|r| r.1 <= s);
        if j >= self.ram.len() || self.ram[j].0 >= e {
            return Kind::Uniform(Perm::None);
        }
        if self.ram[j].0 <= s && self.ram[j].1 >= e { Kind::Uniform(Perm::ReadWrite) } else { Kind::Mixed }
    }

    fn table(&mut self) -> Option<u64> {
        if self.used >= self.cap {
            return None;
        }
        let t = self.pool + self.used * 4096;
        self.used += 1;
        Some(t)
    }

    /// Riempie la tabella di livello `level` (4 = radice: voci da 512 GiB; 1: voci da 4 KiB)
    /// che copre gli indirizzi da `base`.
    fn fill(&mut self, table: u64, level: u32, base: u64, limit: u64) -> Option<()> {
        let esz = 4096u64 << (9 * (level - 1));
        for i in 0..512u64 {
            let s = base + i * esz;
            if s >= limit {
                break;
            }
            let entry = match self.kind(s, s + esz) {
                Kind::Uniform(Perm::None) => continue,
                // Pagine da 4 KiB, 2 MiB e 1 GiB (le pagine da 512 GiB no, come in Linux).
                Kind::Uniform(p) if level == 1 || (self.large && level <= 3) => {
                    self.leaves[level as usize - 1] += 1;
                    s | PTE_PR | PTE_IR | if p == Perm::ReadWrite { PTE_IW } else { 0 }
                }
                _ => {
                    let sub = self.table()?;
                    self.fill(sub, level - 1, s, limit)?;
                    sub | PTE_PR | ((level as u64 - 1) << 9) | PTE_IR | PTE_IW
                }
            };
            if !self.count_only {
                unsafe { write_volatile((table + i * 8) as *mut u64, entry) };
            }
        }
        Some(())
    }
}

/// Sezioni dell'immagine PE di all.llm senza permesso di scrittura (codice e costanti).
fn read_only_sections(image: (u64, u64)) -> Vec<(u64, u64)> {
    let (base, size) = image;
    let rd16 = |o: u64| unsafe { read_unaligned((base + o) as *const u16) };
    let rd32 = |o: u64| unsafe { read_unaligned((base + o) as *const u32) };
    let mut out = Vec::new();
    if size < 0x400 || rd16(0) != 0x5a4d {
        return out;
    }
    let pe = rd32(0x3c) as u64;
    if pe + 24 > size || rd32(pe) != 0x4550 {
        return out;
    }
    let n = rd16(pe + 6) as u64;
    let opt = rd16(pe + 20) as u64;
    for k in 0..n {
        let h = pe + 24 + opt + k * 40;
        if h + 40 > size {
            break;
        }
        let (vsize, va, ch) = (rd32(h + 8) as u64, rd32(h + 12) as u64, rd32(h + 36));
        // Leggibile ma non scrivibile (IMAGE_SCN_MEM_WRITE = 0x80000000).
        if ch & 0x8000_0000 == 0 && vsize > 0 {
            // Solo le pagine intere: i bordi restano scrivibili (stessa pagina dei dati).
            let s = (base + va).div_ceil(4096) * 4096;
            let e = (base + va + vsize) & !4095;
            if e > s {
                out.push((s, e));
            }
        }
    }
    out
}

/// Pagine delle tabelle delle pagine della CPU (da CR3).
fn cpu_tables() -> Vec<u64> {
    fn walk(t: u64, level: u32, out: &mut Vec<u64>) {
        out.push(t);
        if level == 1 {
            return;
        }
        for i in 0..512 {
            let e = unsafe { read_volatile((t + i * 8) as *const u64) };
            // Presente e non una pagina grande (i livelli 2 e 3 possono avere pagine grandi).
            if e & 1 != 0 && !(level <= 3 && e & (1 << 7) != 0) {
                walk(e & PTE_ADDR, level - 1, out);
            }
        }
    }
    let mut out = Vec::new();
    let levels = if crate::arch::cpu::read_cr4() & (1 << 12) != 0 { 5 } else { 4 };
    walk(crate::arch::cpu::read_cr3() & PTE_ADDR, levels, &mut out);
    out
}

/// Tabelle delle pagine per i dispositivi liberi. Restituisce la radice e una descrizione.
fn build_tables(
    ram_in: &[(u64, u64)],
    image: Option<(u64, u64)>,
    fb: Option<(u64, u64)>,
    iommu_mem: &[(u64, u64)],
    large: bool,
) -> Result<(u64, String), String> {
    // RAM (e framebuffer) in pagine intere, ordinata e unita.
    let mut ram: Vec<(u64, u64)> = ram_in.iter().map(|&(s, e)| (s & !4095, e.div_ceil(4096) * 4096)).collect();
    let ram_bytes: u64 = ram.iter().map(|r| r.1 - r.0).sum();
    if let Some((s, e)) = fb {
        ram.push((s & !4095, e.div_ceil(4096) * 4096));
    }
    ram.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for r in ram {
        match merged.last_mut() {
            Some(l) if r.0 <= l.1 => l.1 = l.1.max(r.1),
            _ => merged.push(r),
        }
    }
    let limit = merged.last().map_or(0, |r| r.1).div_ceil(1 << 30) << 30;
    // Eccezioni: sola lettura per codice e costanti, niente accesso per le tabelle della CPU e
    // la memoria dell'IOMMU.
    let ro = image.map(read_only_sections).unwrap_or_default();
    let cpu = cpu_tables();
    let mut special: Vec<(u64, u64, Perm)> = ro.iter().map(|&(s, e)| (s, e, Perm::Read)).collect();
    special.extend(cpu.iter().map(|&t| (t, t + 4096, Perm::None)));
    special.extend(iommu_mem.iter().map(|&(s, e)| (s, e, Perm::None)));
    let normalize = |v: &mut Vec<(u64, u64, Perm)>| {
        v.sort_by_key(|r| r.0);
        // Sovrapposizioni (non dovrebbero esserci): vale il permesso più stretto.
        let mut out: Vec<(u64, u64, Perm)> = Vec::new();
        for r in v.drain(..) {
            match out.last_mut() {
                Some(l) if r.0 < l.1 => {
                    l.1 = l.1.max(r.1);
                    if r.2 == Perm::None {
                        l.2 = Perm::None;
                    }
                }
                Some(l) if r.0 == l.1 && r.2 == l.2 => l.1 = r.1,
                _ => out.push(r),
            }
        }
        *v = out;
    };
    normalize(&mut special);
    // Prima si contano le tabelle, poi si alloca il loro blocco (allineato a 2 MiB, così la
    // sua esclusione aggiunge poche tabelle) e lo si esclude.
    let mut count = Pages { ram: &merged, special: &special, pool: 0, cap: u64::MAX, used: 0, count_only: true, large, leaves: [0; 3] };
    count.fill(0, 4, 0, limit).ok_or("conteggio delle tabelle non riuscito")?;
    let pages = (count.used + 1 + 16).div_ceil(512) * 512;
    let pool = crate::phys::alloc_zeroed(pages * 4096, 2 << 20, None).ok_or("memoria per le tabelle delle pagine non disponibile")?;
    special.push((pool, pool + pages * 4096, Perm::None));
    normalize(&mut special);
    let mut b = Pages { ram: &merged, special: &special, pool, cap: pages, used: 0, count_only: false, large, leaves: [0; 3] };
    let root = b.table().ok_or("blocco delle tabelle vuoto")?;
    if b.fill(root, 4, 0, limit).is_none() {
        crate::phys::free(pool, pages * 4096);
        return Err(String::from("tabelle delle pagine più numerose del previsto"));
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    let ro_kib: u64 = ro.iter().map(|r| (r.1 - r.0) >> 10).sum();
    Ok((
        root,
        format!(
            "{} di RAM{} a identità ({} pagine da 1 GiB, {} da 2 MiB, {} da 4 KiB; {} tabelle), {} KiB di codice e costanti in sola lettura, {} tabelle della CPU escluse",
            crate::mem::human(ram_bytes),
            if fb.is_some() { " e framebuffer" } else { "" },
            b.leaves[2],
            b.leaves[1],
            b.leaves[0],
            b.used,
            ro_kib,
            cpu.len()
        ),
    ))
}

fn queue(l: &mut Live, cmd: [u32; 4]) -> bool {
    let base = l.unit.base;
    let next = (l.cmd_tail + 16) % RING;
    // Spazio libero: la testa (prossimo comando che l'IOMMU leggerà) non deve essere `next`.
    if !crate::drivers::mmio::wait_until(100_000, || r32(base, CMD_HEAD) != next) {
        return false;
    }
    unsafe {
        let p = (l.cmd + l.cmd_tail as u64) as *mut u32;
        for (i, v) in cmd.iter().enumerate() {
            write_volatile(p.add(i), *v);
        }
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    l.cmd_tail = next;
    w32(base, CMD_TAIL, next);
    true
}

/// Aspetta che l'IOMMU abbia eseguito tutti i comandi precedenti (COMPLETION_WAIT con
/// scrittura di un numero di sequenza in memoria).
fn sync(l: &mut Live) -> bool {
    l.seq += 1;
    let seq = l.seq;
    let cmd = [(l.sem as u32 & !7) | 1, (l.sem >> 32) as u32 | CMD_COMPLETION_WAIT << 28, seq as u32, (seq >> 32) as u32];
    if !queue(l, cmd) {
        return false;
    }
    let sem = l.sem;
    crate::drivers::mmio::wait_until(200_000, || unsafe { read_volatile(sem as *const u64) } == seq)
}

/// Svuota le cache dell'IOMMU (voci dei dispositivi, traduzioni, interrupt). Le voci dei
/// dispositivi presenti si invalidano anche una per una, come fa Linux quando assegna un
/// dispositivo a un dominio (la QEMU ricalcola la traduzione di un dispositivo solo così).
fn flush_all(l: &mut Live, efr: u64, present: &[u16]) -> bool {
    if efr & EFR_IA != 0 {
        if !queue(l, [0, CMD_INV_ALL << 28, 0, 0]) {
            return false;
        }
        for &id in present {
            if !queue(l, [id as u32, CMD_INV_DEV_ENTRY << 28, 0, 0]) {
                return false;
            }
        }
    } else {
        for id in 0..DEV_ENTRIES as u32 {
            if !queue(l, [id, CMD_INV_DEV_ENTRY << 28, 0, 0]) {
                return false;
            }
        }
        // Tutte le pagine (indirizzo 0x7ffffffffffff000 con S = 1, PDE = 1) dei due domini.
        for dom in [DOM_FREE, DOM_BLOCKED] {
            if !queue(l, [0, dom as u32 | CMD_INV_IOMMU_PAGES << 28, 0xffff_f000 | 3, 0x7fff_ffff]) {
                return false;
            }
        }
    }
    sync(l)
}

fn disable_unit(base: u64) {
    let ctl = r64(base, CONTROL);
    w64(base, CONTROL, ctl & !(C_CMDBUF | C_EVT_INT | C_EVT_LOG | C_GA_LOG | C_GAPPI | C_PPR_ALL | C_COMWAIT_INT));
    let ctl = r64(base, CONTROL);
    w64(base, CONTROL, ctl & !C_IOMMU_EN);
}

/// Modo scelto: dall'archivio dell'SSD (`impostazioni/iommu`), altrimenti protetto.
fn configured_mode() -> Mode {
    crate::disco::archive_get(SETTINGS)
        .and_then(|v| String::from_utf8(v).ok())
        .and_then(|s| Mode::from(&s))
        .unwrap_or(Mode::Protected)
}

/// Attiva le unità AMD-Vi (dopo ExitBootServices, con l'archivio già leggibile).
/// `ram`: zone di RAM di all.llm (dalla mappa della memoria); `image`: immagine del kernel;
/// `fb`: framebuffer (la scheda video lo legge); `vm`: macchina virtuale. Nelle macchine
/// virtuali le tabelle usano solo pagine da 4 KiB: la QEMU 10.2 calcola la dimensione delle
/// pagine grandi dell'IOMMU un livello troppo piccola (una pagina da 2 MiB tradotta con la
/// maschera da 4 KiB: la scheda di rete leggeva descrittori vuoti), mentre il formato è quello
/// di Linux (livello successivo 0 in una tabella di livello 2 o 3).
pub fn enable(ivrs: &Ivrs, devices: &[crate::pci::PciDevice], ram: &[(u64, u64)], image: Option<(u64, u64)>, fb: Option<(u64, u64)>, vm: bool) {
    *IVRS_INFO.lock() = Some(ivrs.clone());
    let mode = configured_mode();
    MODE.store(mode_code(mode), Ordering::Relaxed);
    // Dispositivi e loro stato nel modo scelto.
    let mut free = vec![false; DEV_ENTRIES];
    let mut list = Vec::new();
    for d in devices {
        if d.segment != 0 {
            continue;
        }
        let id = (d.bus as u16) << 8 | (d.dev as u16) << 3 | d.func as u16;
        let ok = mode == Mode::Passthrough || used_by_allm(d);
        if ok {
            free[id as usize] = true;
            // L'alias dichiarato dal firmware (il DMA arriva con quell'identificativo).
            for &(first, last, src) in &ivrs.aliases {
                if (first..=last).contains(&id) {
                    free[src as usize] = true;
                }
            }
        }
        let name = format!("{:02x}{:02x}{:02x} {:04x}:{:04x}", d.class, d.subclass, d.prog_if, d.vendor, d.device);
        list.push((id, name, ok));
    }
    // Sorgenti degli interrupt dei chipset (IOAPIC, HPET): libere per prudenza.
    for &(_, _, id) in &ivrs.special {
        free[id as usize] = true;
    }
    *DEVICES.lock() = list;
    if mode == Mode::Off {
        crate::info!("IOMMU AMD-Vi lasciata spenta (modo scelto: spento)");
        *RESULT.lock() = String::from("spenta per scelta");
        set_summary(String::from("AMD-Vi spenta (scelta nelle impostazioni)"), String::from("AMD-Vi off (chosen in the settings)"));
        return;
    }
    if !ivrs.ivmd.is_empty() && mode == Mode::Protected {
        // Le regioni IVMD vanno mappate per i dispositivi indicati: senza tabelle delle pagine
        // si possono solo lasciare liberi quei dispositivi.
        for m in &ivrs.ivmd {
            for id in m.first..=m.last {
                free[id as usize] = true;
            }
        }
    }
    let mut lives = Vec::new();
    let mut report = Vec::new();
    for u in &ivrs.units {
        if u.segment != 0 {
            report.push(format!("{}: segmento {} non gestito", bdf(u.devid), u.segment));
            continue;
        }
        let base = u.base;
        if r64(base, CONTROL) == u64::MAX {
            report.push(format!("{}: registri non accessibili", bdf(u.devid)));
            continue;
        }
        let efr = match r64(base, EFR) {
            0 => u.efr,
            e => e,
        };
        let t0 = crate::arch::cpu::rdtsc();
        disable_unit(base);
        // Memoria dell'IOMMU: tabella dei dispositivi, comandi, eventi, semaforo e una tabella
        // delle pagine vuota per i dispositivi bloccati.
        let (Some(dt), Some(cmd), Some(evt), Some(sem), Some(empty)) = (
            crate::phys::alloc_zeroed((DEV_ENTRIES * 32) as u64, 2 << 20, None),
            crate::phys::alloc_zeroed(RING as u64, 4096, None),
            crate::phys::alloc_zeroed(RING as u64, 4096, None),
            crate::phys::alloc_zeroed(4096, 4096, None),
            crate::phys::alloc_zeroed(4096, 4096, None),
        ) else {
            report.push(format!("{}: memoria per le tabelle non disponibile", bdf(u.devid)));
            continue;
        };
        // Dispositivi liberi: nel modo protetto tabelle delle pagine (se si riesce a costruirle),
        // altrimenti senza traduzione (passthrough).
        let mut free_dte = DTE_V | DTE_TV | DTE_IR | DTE_IW;
        let mut how = "senza traduzione";
        if mode == Mode::Protected {
            let mine = [(dt, dt + (DEV_ENTRIES * 32) as u64), (cmd, cmd + RING as u64), (evt, evt + RING as u64), (sem, sem + 4096), (empty, empty + 4096)];
            // Le regioni IVMD del firmware restano raggiungibili.
            let mut ram: Vec<(u64, u64)> = ram.to_vec();
            ram.extend(ivrs.ivmd.iter().filter(|m| m.len > 0).map(|m| (m.start, m.start + m.len)));
            match build_tables(&ram, image, fb, &mine, !vm) {
                Ok((root, text)) => {
                    free_dte |= DTE_MODE_4 | root;
                    TABLES_ON.store(true, Ordering::Relaxed);
                    how = "attraverso le tabelle delle pagine";
                    crate::info!("Tabelle delle pagine dei dispositivi: {}", text);
                    report.push(text);
                }
                Err(e) => {
                    crate::warn!("IOMMU: tabelle delle pagine non costruite ({}): DMA senza traduzione per i dispositivi usati", e);
                    report.push(format!("tabelle non costruite: {}", e));
                }
            }
        }
        let table = unsafe { core::slice::from_raw_parts_mut(dt as *mut u64, DEV_ENTRIES * 4) };
        let mut n_free = 0;
        for (id, f) in free.iter().enumerate() {
            if *f {
                table[id * 4] = free_dte;
                table[id * 4 + 1] = DOM_FREE;
                n_free += 1;
            } else {
                // Bloccato: senza permessi (IR = IW = 0, come il dominio bloccato di Linux) e
                // con una tabella delle pagine vuota, così ogni accesso è un errore di pagina
                // anche dove i permessi senza traduzione non bastano (QEMU li ignora).
                table[id * 4] = DTE_V | DTE_TV | DTE_MODE_4 | empty;
                table[id * 4 + 1] = DOM_BLOCKED;
            }
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        // Controllo come Linux (iommu_init_flags): flag della IVHD, accessi coerenti,
        // tempo massimo delle invalidazioni 1 s.
        let mut ctl = r64(base, CONTROL) & !(C_HT_TUN | C_PASSPW | C_RESPASSPW | C_ISOC | C_INV_TIMEOUT);
        if u.flags & 1 != 0 {
            ctl |= C_HT_TUN;
        }
        if u.flags & 2 != 0 {
            ctl |= C_PASSPW;
        }
        if u.flags & 4 != 0 {
            ctl |= C_RESPASSPW;
        }
        if u.flags & 8 != 0 {
            ctl |= C_ISOC;
        }
        ctl |= C_COHERENT | C_INV_TIMEOUT_1S;
        w64(base, CONTROL, ctl);
        w64(base, DEV_TABLE, dt | ((DEV_ENTRIES * 32 / 4096) as u64 - 1));
        w64(base, EXCL_BASE, 0);
        w64(base, EXCL_LIMIT, 0);
        w64(base, CMD_BUF, cmd | LEN_512);
        w32(base, CMD_HEAD, 0);
        w32(base, CMD_TAIL, 0);
        w64(base, EVT_BUF, evt | LEN_512);
        w32(base, EVT_HEAD, 0);
        w32(base, EVT_TAIL, 0);
        w32(base, STATUS, S_EVT_OVERFLOW);
        w64(base, CONTROL, r64(base, CONTROL) | C_CMDBUF | C_EVT_LOG);
        w64(base, CONTROL, r64(base, CONTROL) | C_IOMMU_EN);
        let mut l = Live {
            unit: *u,
            cmd,
            cmd_tail: 0,
            sem,
            seq: 0,
            evt,
            evt_head: 0,
            recent: Vec::new(),
            events: 0,
            overflows: 0,
            last_fault: None,
            per_dev: Vec::new(),
        };
        let present: Vec<u16> = DEVICES.lock().iter().map(|d| d.0).collect();
        let flushed = flush_all(&mut l, efr, &present);
        let us = crate::arch::cpu::elapsed_us(t0);
        if flushed {
            crate::ok!(
                "IOMMU AMD-Vi {} attiva in {} µs (modo {}): {} identificativi con accesso alla RAM {}, gli altri bloccati",
                bdf(u.devid),
                us,
                mode.name(),
                n_free,
                how
            );
            report.push(format!("{}: attiva", bdf(u.devid)));
        } else {
            // Comandi non eseguiti: meglio spegnerla che lasciare cache incoerenti.
            disable_unit(base);
            crate::warn!(
                "IOMMU AMD-Vi {}: i comandi non vengono eseguiti (testa {:#x}, stato {:#x}): spenta",
                bdf(u.devid),
                r32(base, CMD_HEAD),
                r32(base, STATUS)
            );
            report.push(format!("{}: comandi non eseguiti, spenta", bdf(u.devid)));
            continue;
        }
        lives.push(l);
    }
    if mode == Mode::Protected && !lives.is_empty() {
        // Una riga sola, senza i ponti PCI e l'IOMMU stessa (non fanno DMA per conto proprio).
        let blocked: Vec<String> = devices
            .iter()
            .filter(|d| {
                let id = (d.bus as usize) << 8 | (d.dev as usize) << 3 | d.func as usize;
                d.segment == 0 && d.class != 0x06 && !(d.class == 0x08 && d.subclass == 0x06) && !free[id]
            })
            .map(|d| format!("{:02x}:{:02x}.{} {}", d.bus, d.dev, d.func, crate::pci::class_name(d.class, d.subclass, d.prog_if)))
            .collect();
        if !blocked.is_empty() {
            crate::info!("DMA bloccato per {} dispositivi senza driver: {}", blocked.len(), blocked.join(", "));
        }
    }
    let n_blocked = devices
        .iter()
        .filter(|d| {
            let id = (d.bus as usize) << 8 | (d.dev as usize) << 3 | d.func as usize;
            d.segment == 0 && d.class != 0x06 && !(d.class == 0x08 && d.subclass == 0x06) && !free[id]
        })
        .count();
    let tables = TABLES_ON.load(Ordering::Relaxed);
    set_summary(
        match (lives.is_empty(), mode, tables) {
            (true, _, _) => String::from("AMD-Vi presente ma non attivata (vedi il registro)"),
            (false, Mode::Protected, true) => format!("AMD-Vi attiva, {} dispositivi bloccati", n_blocked),
            (false, Mode::Protected, false) => format!("AMD-Vi attiva senza tabelle, {} dispositivi bloccati", n_blocked),
            _ => String::from("AMD-Vi senza protezione (passthrough)"),
        },
        match (lives.is_empty(), mode, tables) {
            (true, _, _) => String::from("AMD-Vi present but not enabled (see the log)"),
            (false, Mode::Protected, true) => format!("AMD-Vi on, {} devices blocked", n_blocked),
            (false, Mode::Protected, false) => format!("AMD-Vi on without page tables, {} devices blocked", n_blocked),
            _ => String::from("AMD-Vi without protection (passthrough)"),
        },
    );
    *RESULT.lock() = report.join("; ");
    *LIVE.lock() = lives;
}

fn event_text(e: [u32; 4]) -> (u16, String) {
    let code = e[1] >> 28;
    let id = e[0] as u16;
    let flags = (e[1] >> 16) & 0xfff;
    let addr = e[2] as u64 | (e[3] as u64) << 32;
    let what = match code {
        1 => String::from("voce della tabella dei dispositivi non valida"),
        2 => format!(
            "accesso {} rifiutato a {:#x}{}",
            if flags & 0x20 != 0 { "in scrittura" } else { "in lettura" },
            addr,
            if flags & 0x08 != 0 { " (interrupt)" } else { "" }
        ),
        3 => format!("errore hardware leggendo la tabella dei dispositivi a {:#x}", addr),
        4 => format!("errore hardware leggendo le tabelle delle pagine a {:#x}", addr),
        5 => format!("comando non valido a {:#x}", addr),
        6 => format!("errore hardware leggendo un comando a {:#x}", addr),
        7 => String::from("invalidazione della cache del dispositivo scaduta"),
        8 => format!("richiesta non valida a {:#x}", addr),
        c => format!("evento {} ({:#x} {:#x} {:#x} {:#x})", c, e[0], e[1], e[2], e[3]),
    };
    (id, what)
}

/// Dal ciclo principale: legge gli eventi nuovi.
pub fn tick() {
    let Some(mut lives) = LIVE.try_lock() else { return };
    for l in lives.iter_mut() {
        let base = l.unit.base;
        let tail = r32(base, EVT_TAIL) % RING;
        let mut printed = 0;
        while l.evt_head != tail {
            let p = (l.evt + l.evt_head as u64) as *mut u32;
            let mut e = [0u32; 4];
            // La voce può arrivare in memoria dopo il puntatore: si aspetta un poco.
            for _ in 0..100 {
                for (i, v) in e.iter_mut().enumerate() {
                    *v = unsafe { read_volatile(p.add(i)) };
                }
                if e != [0; 4] {
                    break;
                }
                crate::arch::cpu::delay_us(1);
            }
            for i in 0..4 {
                unsafe { write_volatile(p.add(i), 0) };
            }
            l.evt_head = (l.evt_head + 16) % RING;
            let (id, text) = event_text(e);
            l.events += 1;
            if e[1] >> 28 == 2 {
                l.last_fault = Some((id, e[2] as u64 | (e[3] as u64) << 32, (e[1] >> 16) & 0x20 != 0));
            }
            let first = match l.per_dev.iter_mut().find(|(d, _)| *d == id) {
                Some(c) => {
                    c.1 += 1;
                    false
                }
                None => {
                    l.per_dev.push((id, 1));
                    true
                }
            };
            let line = format!("{} {}", bdf(id), text);
            // Sulla console solo il primo evento di ogni dispositivo (e pochi per giro).
            if first && printed < 4 {
                crate::warn!("IOMMU: {}", line);
                printed += 1;
            }
            if l.recent.len() >= 32 {
                l.recent.remove(0);
            }
            l.recent.push(line);
        }
        w32(base, EVT_HEAD, l.evt_head);
        let st = r32(base, STATUS);
        if st & S_EVT_OVERFLOW != 0 && st & S_EVT_RUN == 0 {
            // Registro pieno: l'IOMMU smette di scrivere finché non si riavvia la registrazione.
            l.overflows += 1;
            let ctl = r64(base, CONTROL);
            w64(base, CONTROL, ctl & !C_EVT_LOG);
            w32(base, STATUS, S_EVT_OVERFLOW);
            w64(base, CONTROL, ctl | C_EVT_LOG);
        }
    }
}

/// Prova della protezione (dal ciclo principale): un SSD legge il blocco 0 scrivendolo nella
/// pagina di prova, che per i dispositivi è in sola lettura. Le scritture DMA non hanno
/// risposta: il comando finisce bene, ma l'IOMMU deve scartare i dati e registrare l'evento.
pub fn self_test() {
    let res = run_self_test();
    crate::kprintln!("\n\x1b[90m[prova dell'IOMMU: {}]\x1b[0m", res);
    *TEST.lock() = res;
}

fn run_self_test() -> String {
    if !TABLES_ON.load(Ordering::Relaxed) {
        return String::from("non eseguita: servono il modo protetto e le tabelle delle pagine");
    }
    let phys = &PROBE as *const ProbePage as u64;
    for l in LIVE.lock().iter_mut() {
        l.last_fault = None;
    }
    let ssd = match crate::disco::probe_read(phys) {
        Ok(s) => s,
        Err(e) => return format!("non eseguita: {}", e),
    };
    // L'evento arriva subito: si legge il registro.
    crate::arch::cpu::delay_us(20_000);
    tick();
    let intact = (0..4096).all(|i| unsafe { read_volatile((phys + i) as *const u8) } == 0x5a);
    // Evento dello stesso SSD (il nome del controller contiene bus:dispositivo.funzione).
    let fault = LIVE.lock().iter().find_map(|l| l.last_fault).filter(|(d, _, _)| ssd.contains(&bdf(*d)));
    match (intact, fault) {
        (false, _) => format!("PROTEZIONE NON FUNZIONANTE: l'SSD {} ha scritto nella pagina di sola lettura {:#x}", ssd, phys),
        (true, None) => format!("pagina intatta ma nessun evento dell'SSD {} (atteso: scrittura rifiutata a {:#x})", ssd, phys),
        (true, Some((_, addr, write))) if addr & !4095 == phys && write => {
            format!("ok: la scrittura dell'SSD {} nella pagina di sola lettura {:#x} è stata rifiutata e registrata", ssd, phys)
        }
        // La QEMU 10.2 scrive gli eventi in un formato non standard (indirizzo e bit spostati).
        (true, Some((_, addr, write))) => format!(
            "ok: la scrittura dell'SSD {} nella pagina di sola lettura {:#x} è stata rifiutata (evento non standard: {} a {:#x})",
            ssd,
            phys,
            if write { "scrittura" } else { "lettura" },
            addr
        ),
    }
}

/// Lettura della IVRS e attivazione, per il registro dell'avvio e per la pagina.
pub fn json() -> String {
    use crate::net::http::json_escape;
    let mode = mode_of(MODE.load(Ordering::Relaxed));
    let next = mode_of(NEXT_MODE.load(Ordering::Relaxed));
    let units: Vec<String> = match (IVRS_INFO.try_lock(), LIVE.try_lock()) {
        (Some(info), Some(lives)) => info
            .as_ref()
            .map(|i| {
                i.units
                    .iter()
                    .map(|u| {
                        let l = lives.iter().find(|l| l.unit.base == u.base);
                        let per_dev: Vec<String> = l
                            .map(|l| l.per_dev.iter().map(|(d, n)| format!("{{\"dispositivo\":\"{}\",\"eventi\":{}}}", bdf(*d), n)).collect())
                            .unwrap_or_default();
                        let recent: Vec<String> =
                            l.map(|l| l.recent.iter().map(|r| format!("\"{}\"", json_escape(r))).collect()).unwrap_or_default();
                        format!(
                            "{{\"dispositivo\":\"{}\",\"indirizzo\":\"{:#x}\",\"ivhd\":{},\"attiva\":{},\"eventi\":{},\"traboccamenti\":{},\
                             \"per_dispositivo\":[{}],\"ultimi\":[{}]}}",
                            bdf(u.devid),
                            u.base,
                            u.ivhd,
                            l.is_some(),
                            l.map_or(0, |l| l.events),
                            l.map_or(0, |l| l.overflows),
                            per_dev.join(","),
                            recent.join(",")
                        )
                    })
                    .collect()
            })
            .unwrap_or_default(),
        _ => return String::from("{\"occupato\":true}"),
    };
    let devices: Vec<String> = DEVICES
        .try_lock()
        .map(|d| {
            d.iter()
                .map(|(id, name, ok)| format!("{{\"dispositivo\":\"{}\",\"classe_id\":\"{}\",\"dma\":{}}}", bdf(*id), name, ok))
                .collect()
        })
        .unwrap_or_default();
    format!(
        "{{\"tipo\":\"AMD-Vi\",\"modo\":{},\"prossimo_modo\":{},\"esito\":\"{}\",\"tabelle\":{},\"prova\":\"{}\",\"unita\":[{}],\"dispositivi\":[{}]}}",
        mode.map_or(String::from("null"), |m| format!("\"{}\"", m.name())),
        next.map_or(String::from("null"), |m| format!("\"{}\"", m.name())),
        json_escape(&RESULT.try_lock().map(|r| r.clone()).unwrap_or_default()),
        TABLES_ON.load(Ordering::Relaxed),
        json_escape(&TEST.try_lock().map(|r| r.clone()).unwrap_or_default()),
        units.join(","),
        devices.join(",")
    )
}

/// Sceglie il modo per il prossimo avvio (dal gestore HTTP: il salvataggio lo fa `save`).
pub fn set_next(s: &str) -> Result<(), String> {
    let m = Mode::from(s).ok_or_else(|| String::from("modo dell'IOMMU non valido (spento, passthrough, protetto)"))?;
    NEXT_MODE.store(mode_code(m), Ordering::Relaxed);
    Ok(())
}

/// Dal ciclo principale: salva il modo scelto nell'archivio.
pub fn save() {
    let Some(m) = mode_of(NEXT_MODE.load(Ordering::Relaxed)) else { return };
    static SAVED: AtomicU8 = AtomicU8::new(0);
    if SAVED.swap(mode_code(m), Ordering::Relaxed) == mode_code(m) {
        return;
    }
    if let Err(e) = crate::disco::archive_store(SETTINGS, m.name().as_bytes()) {
        crate::warn!("IOMMU: modo non salvato ({})", e);
        SAVED.store(0, Ordering::Relaxed);
    }
}
