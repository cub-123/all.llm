//! IOMMU: AMD-Vi (`amd.rs`, tabella ACPI IVRS) e Intel VT-d (`intel.rs`, tabella DMAR).
//!
//! L'IOMMU sta fra i dispositivi PCI e la memoria: per ogni dispositivo (identificato da
//! bus:dispositivo.funzione) dice se può leggere e scrivere la memoria e con quali tabelle
//! delle pagine. all.llm la usa così:
//! - modo "protetto" (predefinito): i dispositivi che all.llm usa (schede video, schede di rete
//!   con driver, NVMe) vedono tutta la RAM attraverso tabelle delle pagine a identità, tranne
//!   codice e costanti del kernel (sola lettura: le GPU leggono i programmi incorporati),
//!   tabelle delle pagine della CPU e strutture dell'IOMMU (inaccessibili). Tutti gli altri
//!   (USB, audio, SATA, Wi-Fi, dispositivi collegati dopo l'avvio...) non possono fare DMA.
//!   Un accesso rifiutato finisce nel registro degli eventi.
//! - modo "passthrough": DMA libero per i dispositivi presenti, solo registro degli eventi.
//! - modo "spento": IOMMU lasciata spenta.
//!
//! Il modo si sceglie con `POST /api/iommu` (file `impostazioni/iommu` dell'archivio) e vale
//! dal riavvio successivo. Qui la parte comune: modi, scelta dei dispositivi, tabelle delle
//! pagine a identità (formato AMD o Intel), registro degli eventi, prova della protezione,
//! stato per le API.

pub mod amd;
pub mod intel;

use alloc::{format, string::String, vec, vec::Vec};
use core::ptr::{read_unaligned, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use spin::Mutex;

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

pub fn bdf(id: u16) -> String {
    format!("{:02x}:{:02x}.{}", id >> 8, (id >> 3) & 31, id & 7)
}

fn dev_id(d: &crate::pci::PciDevice) -> u16 {
    (d.bus as u16) << 8 | (d.dev as u16) << 3 | d.func as u16
}

/// Registro degli eventi di un'unità IOMMU (comune ai due tipi).
struct UnitLog {
    /// Nome (dispositivo PCI dell'IOMMU AMD, indirizzo dell'unità Intel) e descrizione.
    name: String,
    base: u64,
    info: String,
    active: bool,
    /// Ultimi eventi (testo), per `GET /api/iommu`.
    recent: Vec<String>,
    events: u64,
    overflows: u64,
    /// Ultimo accesso rifiutato: (dispositivo, indirizzo, scrittura).
    last_fault: Option<(u16, u64, bool)>,
    /// Eventi per dispositivo (identificativo, numero).
    per_dev: Vec<(u16, u64)>,
}

impl UnitLog {
    fn new(name: String, base: u64, info: String, active: bool) -> Self {
        UnitLog { name, base, info, active, recent: Vec::new(), events: 0, overflows: 0, last_fault: None, per_dev: Vec::new() }
    }

    /// Un evento del dispositivo `id`; `fault` = (indirizzo, scrittura) se è un accesso
    /// rifiutato. Sulla console solo il primo evento di ogni dispositivo (e pochi per giro).
    fn record(&mut self, id: u16, text: &str, fault: Option<(u64, bool)>, printed: &mut usize) {
        self.events += 1;
        if let Some((a, w)) = fault {
            self.last_fault = Some((id, a, w));
        }
        let first = match self.per_dev.iter_mut().find(|(d, _)| *d == id) {
            Some(c) => {
                c.1 += 1;
                false
            }
            None => {
                self.per_dev.push((id, 1));
                true
            }
        };
        let line = format!("{} {}", bdf(id), text);
        if first && *printed < 4 {
            crate::warn!("IOMMU: {}", line);
            *printed += 1;
        }
        if self.recent.len() >= 32 {
            self.recent.remove(0);
        }
        self.recent.push(line);
    }
}

static UNITS: Mutex<Vec<UnitLog>> = Mutex::new(Vec::new());
/// Dispositivi PCI e loro stato (identificativo, nome, libero).
static DEVICES: Mutex<Vec<(u16, String, bool)>> = Mutex::new(Vec::new());
/// Tipo di IOMMU: 0 nessuna, 1 AMD-Vi, 2 Intel VT-d.
static KIND: AtomicU8 = AtomicU8::new(0);
static MODE: AtomicU8 = AtomicU8::new(0);
/// Modo scelto per il prossimo avvio (0 = come ora).
static NEXT_MODE: AtomicU8 = AtomicU8::new(0);
static RESULT: Mutex<String> = Mutex::new(String::new());
/// I dispositivi liberi usano le tabelle delle pagine (non il passthrough).
static TABLES_ON: AtomicBool = AtomicBool::new(false);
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

/// Modo scelto: dall'archivio dell'SSD (`impostazioni/iommu`), altrimenti protetto.
fn configured_mode() -> Mode {
    crate::disco::archive_get(SETTINGS)
        .and_then(|v| String::from_utf8(v).ok())
        .and_then(|s| Mode::from(&s))
        .unwrap_or(Mode::Protected)
}

/// Il dispositivo fa DMA per all.llm: schede video (anche il framebuffer della console),
/// schede di rete con driver, controller NVMe.
fn used_by_allm(d: &crate::pci::PciDevice) -> bool {
    d.class == 0x03 || (d.class == 0x02 && crate::net::supported(d)) || (d.class == 0x01 && d.subclass == 0x08)
}

/// Inizio comune dell'attivazione: modo scelto e dispositivi liberi (`free[id]`: quelli che
/// fanno DMA per all.llm, nel modo passthrough tutti i presenti), con l'elenco per le API.
fn select(kind: u8, devices: &[crate::pci::PciDevice]) -> (Mode, Vec<bool>) {
    KIND.store(kind, Ordering::Relaxed);
    let mode = configured_mode();
    MODE.store(mode_code(mode), Ordering::Relaxed);
    let mut free = vec![false; 65536];
    let mut list = Vec::new();
    for d in devices.iter().filter(|d| d.segment == 0) {
        let ok = mode == Mode::Passthrough || used_by_allm(d);
        free[dev_id(d) as usize] |= ok;
        let name = format!("{:02x}{:02x}{:02x} {:04x}:{:04x}", d.class, d.subclass, d.prog_if, d.vendor, d.device);
        list.push((dev_id(d), name, ok));
    }
    *DEVICES.lock() = list;
    (mode, free)
}

/// Fine comune dell'attivazione: riga dei dispositivi bloccati, esito e riga per la pagina.
/// `name` è il nome del tipo di IOMMU (uguale in italiano e in inglese).
fn finish(name: &str, mode: Mode, devices: &[crate::pci::PciDevice], free: &[bool], active: bool, report: Vec<String>) {
    // Senza i ponti PCI e l'IOMMU stessa (non fanno DMA per conto proprio).
    let blocked: Vec<String> = devices
        .iter()
        .filter(|d| d.segment == 0 && d.class != 0x06 && !(d.class == 0x08 && d.subclass == 0x06) && !free[dev_id(d) as usize])
        .map(|d| format!("{:02x}:{:02x}.{} {}", d.bus, d.dev, d.func, crate::pci::class_name(d.class, d.subclass, d.prog_if)))
        .collect();
    if mode == Mode::Protected && active && !blocked.is_empty() {
        crate::info!("DMA bloccato per {} dispositivi senza driver: {}", blocked.len(), blocked.join(", "));
    }
    let n = blocked.len();
    let tables = TABLES_ON.load(Ordering::Relaxed);
    let (it, en) = match (active, mode, tables) {
        (_, Mode::Off, _) => (format!("{} spenta (scelta nelle impostazioni)", name), format!("{} off (chosen in the settings)", name)),
        (false, _, _) => (format!("{} presente ma non attivata (vedi il registro)", name), format!("{} present but not enabled (see the log)", name)),
        (true, Mode::Protected, true) => (format!("{} attiva, {} dispositivi bloccati", name, n), format!("{} on, {} devices blocked", name, n)),
        (true, Mode::Protected, false) => {
            (format!("{} attiva senza tabelle, {} dispositivi bloccati", name, n), format!("{} on without page tables, {} devices blocked", name, n))
        }
        _ => (format!("{} senza protezione (passthrough)", name), format!("{} without protection (passthrough)", name)),
    };
    set_summary(it, en);
    *RESULT.lock() = report.join("; ");
}

// --- Tabelle delle pagine a identità ---

/// Permesso dei dispositivi su una zona di memoria.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Perm {
    None,
    Read,
    ReadWrite,
}

/// Formato delle voci delle tabelle delle pagine.
#[derive(Clone, Copy, PartialEq)]
enum Fmt {
    /// AMD v1: presente (bit 0), livello successivo (bit 11:9, 0 = pagina), lettura (61) e
    /// scrittura (62).
    Amd,
    /// Intel second-level: lettura (bit 0), scrittura (1), pagina grande (7).
    Intel,
}

const PTE_ADDR: u64 = 0x000f_ffff_ffff_f000;

impl Fmt {
    fn leaf(self, addr: u64, level: u32, p: Perm) -> u64 {
        let rw = p == Perm::ReadWrite;
        match self {
            Fmt::Amd => addr | 1 | (1 << 61) | if rw { 1 << 62 } else { 0 },
            Fmt::Intel => addr | 1 | if rw { 2 } else { 0 } | if level > 1 { 1 << 7 } else { 0 },
        }
    }
    fn table(self, addr: u64, level: u32) -> u64 {
        match self {
            Fmt::Amd => addr | 1 | ((level as u64 - 1) << 9) | (1 << 61) | (1 << 62),
            Fmt::Intel => addr | 3,
        }
    }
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
    fmt: Fmt,
    /// Pagine da 2 MiB e da 1 GiB ammesse.
    large: (bool, bool),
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

    /// Riempie la tabella di livello `level` (1: voci da 4 KiB, 2: da 2 MiB, 3: da 1 GiB, 4:
    /// da 512 GiB) che copre gli indirizzi da `base`.
    fn fill(&mut self, table: u64, level: u32, base: u64, limit: u64) -> Option<()> {
        let esz = 4096u64 << (9 * (level - 1));
        for i in 0..512u64 {
            let s = base + i * esz;
            if s >= limit {
                break;
            }
            let leaf_ok = level == 1 || (level == 2 && self.large.0) || (level == 3 && self.large.1);
            let entry = match self.kind(s, s + esz) {
                Kind::Uniform(Perm::None) => continue,
                // (Le pagine da 512 GiB no, come in Linux.)
                Kind::Uniform(p) if leaf_ok => {
                    self.leaves[level as usize - 1] += 1;
                    self.fmt.leaf(s, level, p)
                }
                _ => {
                    let sub = self.table()?;
                    self.fill(sub, level - 1, s, limit)?;
                    self.fmt.table(sub, level)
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

/// Tabelle delle pagine costruite: radice, descrizione, blocco delle tabelle (inizio, byte).
struct Built {
    root: u64,
    text: String,
    pool: (u64, u64),
}

/// Tabelle delle pagine per i dispositivi liberi: `ram` (e il framebuffer) a identità, con
/// codice e costanti di `image` in sola lettura e senza le tabelle della CPU, `iommu_mem` e
/// il blocco delle tabelle stesse. `levels`: 4 (48 bit) o 3 (39 bit). Si contano prima le
/// tabelle, poi si alloca il loro blocco (allineato a 2 MiB, così la sua esclusione aggiunge
/// poche tabelle) e lo si esclude.
#[allow(clippy::too_many_arguments)]
fn build_tables(
    ram_in: &[(u64, u64)],
    image: Option<(u64, u64)>,
    fb: Option<(u64, u64)>,
    iommu_mem: &[(u64, u64)],
    fmt: Fmt,
    levels: u32,
    large: (bool, bool),
) -> Result<Built, String> {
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
    if limit > 1u64 << (12 + 9 * levels) {
        return Err(format!("memoria oltre {} GiB con tabelle a {} livelli", 1u64 << (12 + 9 * levels - 30), levels));
    }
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
    let mut count = Pages { ram: &merged, special: &special, pool: 0, cap: u64::MAX, used: 0, count_only: true, fmt, large, leaves: [0; 3] };
    count.fill(0, levels, 0, limit).ok_or("conteggio delle tabelle non riuscito")?;
    let pages = (count.used + 1 + 16).div_ceil(512) * 512;
    let pool = crate::phys::alloc_zeroed(pages * 4096, 2 << 20, None).ok_or("memoria per le tabelle delle pagine non disponibile")?;
    special.push((pool, pool + pages * 4096, Perm::None));
    normalize(&mut special);
    let mut b = Pages { ram: &merged, special: &special, pool, cap: pages, used: 0, count_only: false, fmt, large, leaves: [0; 3] };
    let root = b.table().ok_or("blocco delle tabelle vuoto")?;
    if b.fill(root, levels, 0, limit).is_none() {
        crate::phys::free(pool, pages * 4096);
        return Err(String::from("tabelle delle pagine più numerose del previsto"));
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    let ro_kib: u64 = ro.iter().map(|r| (r.1 - r.0) >> 10).sum();
    Ok(Built {
        root,
        text: format!(
            "{} di RAM{} a identità ({} livelli; {} pagine da 1 GiB, {} da 2 MiB, {} da 4 KiB; {} tabelle), {} KiB di codice e costanti in sola lettura, {} tabelle della CPU escluse",
            crate::mem::human(ram_bytes),
            if fb.is_some() { " e framebuffer" } else { "" },
            levels,
            b.leaves[2],
            b.leaves[1],
            b.leaves[0],
            b.used,
            ro_kib,
            cpu.len()
        ),
        pool: (pool, b.used * 4096),
    })
}

// --- Stato, prova, API ---

/// Dal ciclo principale: legge gli eventi nuovi.
pub fn tick() {
    amd::tick();
    intel::tick();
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
    for u in UNITS.lock().iter_mut() {
        u.last_fault = None;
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
    let fault = UNITS.lock().iter().find_map(|u| u.last_fault).filter(|(d, _, _)| ssd.contains(&bdf(*d)));
    match (intact, fault) {
        (false, _) => format!("PROTEZIONE NON FUNZIONANTE: l'SSD {} ha scritto nella pagina di sola lettura {:#x}", ssd, phys),
        (true, None) => format!("pagina intatta ma nessun evento dell'SSD {} (atteso: scrittura rifiutata a {:#x})", ssd, phys),
        (true, Some((_, addr, write))) if addr & !4095 == phys && write => {
            format!("ok: la scrittura dell'SSD {} nella pagina di sola lettura {:#x} è stata rifiutata e registrata", ssd, phys)
        }
        // La QEMU 10.2 scrive gli eventi AMD-Vi in un formato non standard (indirizzo e bit spostati).
        (true, Some((_, addr, write))) => format!(
            "ok: la scrittura dell'SSD {} nella pagina di sola lettura {:#x} è stata rifiutata (evento non standard: {} a {:#x})",
            ssd,
            phys,
            if write { "scrittura" } else { "lettura" },
            addr
        ),
    }
}

/// Stato per `GET /api/iommu`.
pub fn json() -> String {
    use crate::net::http::json_escape;
    let mode = mode_of(MODE.load(Ordering::Relaxed));
    let next = mode_of(NEXT_MODE.load(Ordering::Relaxed));
    let Some(units) = UNITS.try_lock() else { return String::from("{\"occupato\":true}") };
    let units: Vec<String> = units
        .iter()
        .map(|u| {
            let per_dev: Vec<String> = u.per_dev.iter().map(|(d, n)| format!("{{\"dispositivo\":\"{}\",\"eventi\":{}}}", bdf(*d), n)).collect();
            let recent: Vec<String> = u.recent.iter().map(|r| format!("\"{}\"", json_escape(r))).collect();
            format!(
                "{{\"dispositivo\":\"{}\",\"indirizzo\":\"{:#x}\",\"descrizione\":\"{}\",\"attiva\":{},\"eventi\":{},\"traboccamenti\":{},\
                 \"per_dispositivo\":[{}],\"ultimi\":[{}]}}",
                json_escape(&u.name),
                u.base,
                json_escape(&u.info),
                u.active,
                u.events,
                u.overflows,
                per_dev.join(","),
                recent.join(",")
            )
        })
        .collect();
    let devices: Vec<String> = DEVICES
        .try_lock()
        .map(|d| {
            d.iter()
                .map(|(id, name, ok)| format!("{{\"dispositivo\":\"{}\",\"classe_id\":\"{}\",\"dma\":{}}}", bdf(*id), name, ok))
                .collect()
        })
        .unwrap_or_default();
    format!(
        "{{\"tipo\":{},\"modo\":{},\"prossimo_modo\":{},\"esito\":\"{}\",\"tabelle\":{},\"prova\":\"{}\",\"unita\":[{}],\"dispositivi\":[{}]}}",
        match KIND.load(Ordering::Relaxed) {
            1 => "\"AMD-Vi\"",
            2 => "\"Intel VT-d\"",
            _ => "null",
        },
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
