//! Sorveglianza del sistema: una CPU dedicata controlla che il ciclo principale vada avanti.
//!
//! Il ciclo principale (e ogni lavoro lungo che serve la rete) chiama `net::poll()`, che
//! segna un battito. Se per più di `LIMIT` secondi non arriva nessun battito, la CPU di
//! sorveglianza manda un NMI alla CPU principale, che annota dove si trovava (RIP, pila) e si
//! ferma; poi la CPU di sorveglianza scrive il rapporto sullo schermo e, se il disco è libero,
//! nell'archivio dell'SSD, e riavvia il PC dopo 30 s. All'avvio successivo il rapporto entra
//! nel registro (`Blocco precedente`) e in `GET /api/sistema` (`ultimo_blocco`): gli indirizzi
//! sono relativi all'immagine, con il GUID del file dei simboli (`tools/simboli.py`).

use crate::arch::cpu;
use alloc::string::String;
use core::arch::asm;
use core::arch::x86_64::__cpuid_count;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

/// Limite normale senza battiti: le pause più lunghe misurate (domande da 200 000 token
/// di OpenCode) sono di ~13 s.
const LIMIT_S: u64 = 120;
/// Pausa oltre la quale si scrive un avviso nel registro (senza riavvio).
const WARN_S: u64 = 20;
/// Nome del rapporto nell'archivio dell'SSD.
const SAVE_NAME: &str = "impostazioni/ultimo-blocco";

static BEAT: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);
static LIMIT_US: AtomicU64 = AtomicU64::new(LIMIT_S * 1_000_000);
static ACTIVITY: AtomicPtr<&'static str> = AtomicPtr::new(core::ptr::null_mut());
static SENTINEL: AtomicUsize = AtomicUsize::new(0);
static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
// Ora unix e TSC dello stesso istante (aggiornati ogni secondo dal ciclo principale): la
// CPU di sorveglianza calcola l'ora senza i lock di `sysinfo`.
static UNIX0: AtomicU64 = AtomicU64::new(0);
static TSC0: AtomicU64 = AtomicU64::new(0);
static IMAGE_SIZE: AtomicU64 = AtomicU64::new(0);

// Risposta della CPU principale all'NMI.
static NMI_WANTED: AtomicBool = AtomicBool::new(false);
static NMI_DONE: AtomicBool = AtomicBool::new(false);
static NMI_RIP: AtomicU64 = AtomicU64::new(0);
static NMI_RSP: AtomicU64 = AtomicU64::new(0);
const CANDIDATES: usize = 24;
static NMI_STACK: [AtomicU64; CANDIDATES] = [const { AtomicU64::new(0) }; CANDIDATES];

/// Rapporto del blocco precedente (letto dall'SSD all'avvio), per `/api/sistema`.
static PREVIOUS: spin::Mutex<String> = spin::Mutex::new(String::new());

/// Immagine di all.llm in memoria: gli indirizzi del rapporto sono relativi al suo inizio.
pub fn set_image(base: u64, size: u64) {
    IMAGE_BASE.store(base, Ordering::Relaxed);
    IMAGE_SIZE.store(size, Ordering::Relaxed);
}

/// Dal ciclo principale, una volta al secondo.
pub fn tick() {
    TSC0.store(cpu::rdtsc(), Ordering::Relaxed);
    UNIX0.store(crate::sysinfo::unix_now(), Ordering::Relaxed);
}

fn unix_now() -> u64 {
    UNIX0.load(Ordering::Relaxed) + since_us(TSC0.load(Ordering::Relaxed)) / 1_000_000
}

/// Microsecondi da un istante TSC letto su un'altra CPU: i TSC delle CPU possono differire di
/// poco (macchine virtuali), un istante "nel futuro" vale 0.
fn since_us(t: u64) -> u64 {
    let hz = cpu::tsc_hz().max(1);
    (cpu::rdtsc().saturating_sub(t) as u128 * 1_000_000 / hz as u128) as u64
}

/// Battito del ciclo principale (da `net::poll`).
#[inline]
pub fn beat() {
    let now = cpu::rdtsc();
    let prev = BEAT.swap(now, Ordering::Relaxed);
    if ARMED.load(Ordering::Relaxed) && prev != 0 {
        let hz = cpu::tsc_hz().max(1);
        let gap = now.saturating_sub(prev) / hz;
        if gap >= WARN_S {
            crate::warn!("Ciclo principale fermo per {} s (rete non servita) durante: {}", gap, activity());
        }
    }
}

fn activity() -> &'static str {
    let p = ACTIVITY.load(Ordering::Relaxed);
    if p.is_null() { "ciclo principale" } else { unsafe { *p } }
}

/// Lavoro in corso nel ciclo principale (testo; "ciclo principale" se nessuno).
pub fn activity_text() -> &'static str {
    activity()
}

/// Identità del lavoro in corso (0 = nessuno): cambia quando comincia o finisce un lavoro.
pub fn activity_id() -> usize {
    ACTIVITY.load(Ordering::Relaxed) as usize
}

/// Lavoro in corso nel ciclo principale e limite senza battiti più lungo (lavori che non
/// servono la rete per minuti: passi di prova delle GPU, caricamento dei modelli). Il limite
/// e l'attività di prima tornano quando la guardia esce di scena.
pub struct Guard {
    limit: u64,
    activity: *mut &'static str,
}

pub fn job(what: &'static &'static str, limit_s: u64) -> Guard {
    let g = Guard {
        limit: LIMIT_US.load(Ordering::Relaxed),
        activity: ACTIVITY.swap(what as *const &'static str as *mut &'static str, Ordering::Relaxed),
    };
    LIMIT_US.store((limit_s * 1_000_000).max(g.limit), Ordering::Relaxed);
    // Il tempo si conta dall'inizio del lavoro.
    BEAT.store(cpu::rdtsc(), Ordering::Relaxed);
    g
}

impl Drop for Guard {
    fn drop(&mut self) {
        LIMIT_US.store(self.limit, Ordering::Relaxed);
        ACTIVITY.store(self.activity, Ordering::Relaxed);
        BEAT.store(cpu::rdtsc(), Ordering::Relaxed);
    }
}

/// Avvio della sorveglianza (prima del ciclo principale): l'ultima CPU esce dal calcolo in
/// parallelo e controlla i battiti. Con meno di 4 CPU niente sorveglianza.
pub fn start() -> Option<usize> {
    BEAT.store(cpu::rdtsc(), Ordering::Relaxed);
    tick();
    let cpu = crate::arch::smp::dedicate_last(run)?;
    SENTINEL.store(cpu, Ordering::Relaxed);
    ARMED.store(true, Ordering::Release);
    Some(cpu)
}

/// Descrizione per il registro e `/api/sistema`.
pub fn summary() -> String {
    match SENTINEL.load(Ordering::Relaxed) {
        0 => String::from("spenta (servono almeno 4 CPU)"),
        c => alloc::format!(
            "CPU {} dedicata: riavvio dopo {} s senza battiti del ciclo principale ({})",
            c,
            LIMIT_S,
            wait_kind().1
        ),
    }
}

// --- Attesa della CPU di sorveglianza ---

fn wait_kind() -> (u8, &'static str) {
    let ext = __cpuid_count(0x8000_0001, 0);
    if ext.ecx & (1 << 29) != 0 {
        return (1, "attesa MWAITX");
    }
    let l7 = __cpuid_count(7, 0);
    if l7.ecx & (1 << 5) != 0 {
        return (2, "attesa TPAUSE");
    }
    // Senza MWAITX né TPAUSE (Intel fino a Comet Lake, macchine virtuali): hlt con il timer
    // dell'APIC locale di questa CPU.
    (3, "attesa hlt con il timer dell'APIC")
}

static WAIT_LINE: AtomicU64 = AtomicU64::new(0);

/// Circa `us` microsecondi a basso consumo (MWAITX di AMD, TPAUSE di Intel, altrimenti attesa).
fn nap(kind: u8, us: u64) {
    let hz = cpu::tsc_hz().max(1);
    let ticks = (us as u128 * hz as u128 / 1_000_000) as u64;
    match kind {
        1 => unsafe {
            let t = ticks.min(u32::MAX as u64);
            asm!("monitorx", in("rax") &WAIT_LINE as *const AtomicU64, in("ecx") 0u32, in("edx") 0u32, options(nostack));
            asm!(
                "xchg {t}, rbx",
                "mwaitx",
                "xchg {t}, rbx",
                t = inout(reg) t => _,
                in("eax") 0u32,
                in("ecx") 2u32,
                options(nostack)
            );
        },
        2 => unsafe {
            let deadline = cpu::rdtsc() + ticks;
            asm!("tpause {c:e}", c = in(reg) 0u32, in("eax") deadline as u32, in("edx") (deadline >> 32) as u32, options(nostack));
        },
        3 => crate::arch::apic::sleep_us(us),
        _ => cpu::delay_us(us),
    }
}

fn run(index: usize) -> ! {
    let (kind, _) = wait_kind();
    if kind == 2 {
        // Nessun limite al tempo di TPAUSE (IA32_UMWAIT_CONTROL), C0.2 permesso.
        cpu::wrmsr(0xe1, 0);
    }
    if kind == 3 {
        crate::arch::apic::timer_init();
    }
    loop {
        nap(kind, 500_000);
        if !ARMED.load(Ordering::Acquire) {
            continue;
        }
        let gap = since_us(BEAT.load(Ordering::Relaxed));
        if gap >= LIMIT_US.load(Ordering::Relaxed) {
            trigger(index, gap);
        }
    }
}

// --- Blocco: NMI alla CPU principale, rapporto, riavvio ---

/// Dal gestore delle eccezioni della CPU principale (vettore 2): se l'NMI l'ha chiesto la
/// sorveglianza, annota RIP e possibili indirizzi di ritorno dalla pila e restituisce true
/// (la CPU poi si ferma: il riavvio lo fa la CPU di sorveglianza). Niente lock né allocazioni.
pub fn on_nmi(rip: u64, rsp: u64) -> bool {
    if !NMI_WANTED.swap(false, Ordering::AcqRel) {
        return false;
    }
    NMI_RIP.store(rip, Ordering::Relaxed);
    NMI_RSP.store(rsp, Ordering::Relaxed);
    let (base, size) = (IMAGE_BASE.load(Ordering::Relaxed), IMAGE_SIZE.load(Ordering::Relaxed));
    let mut n = 0;
    // Pila della CPU principale: memoria mappata a identità (nessun fault leggendo oltre).
    let mut p = rsp & !7;
    while n < CANDIDATES && p < rsp + 64 * 1024 {
        let v = unsafe { core::ptr::read_volatile(p as *const u64) };
        if v > base + 0x1000 && v < base + size {
            NMI_STACK[n].store(v - base, Ordering::Relaxed);
            n += 1;
        }
        p += 8;
    }
    NMI_DONE.store(true, Ordering::Release);
    true
}

/// Testo in un buffer fisso: il rapporto si scrive senza l'heap (può averlo preso la CPU ferma).
struct Text {
    b: [u8; 2048],
    n: usize,
}

impl Write for Text {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let k = s.len().min(self.b.len() - self.n);
        self.b[self.n..self.n + k].copy_from_slice(&s.as_bytes()[..k]);
        self.n += k;
        Ok(())
    }
}

impl Text {
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.b[..self.n]).unwrap_or("")
    }
}

/// GUID ed età del file dei simboli (record CodeView "RSDS" della directory di debug del PE).
fn pdb_id(base: u64) -> Option<([u8; 16], u32)> {
    unsafe {
        let rd32 = |o: u64| core::ptr::read_unaligned((base + o) as *const u32);
        let pe = rd32(0x3c) as u64;
        if rd32(pe) != 0x4550 {
            return None;
        }
        let opt = pe + 24;
        let (dir, len) = (rd32(opt + 112 + 6 * 8) as u64, rd32(opt + 112 + 6 * 8 + 4) as u64);
        let mut e = dir;
        while e + 28 <= dir + len {
            if rd32(e + 12) == 2 {
                let data = rd32(e + 20) as u64;
                if rd32(data) == u32::from_le_bytes(*b"RSDS") {
                    let mut g = [0u8; 16];
                    core::ptr::copy_nonoverlapping((base + data + 4) as *const u8, g.as_mut_ptr(), 16);
                    return Some((g, rd32(data + 20)));
                }
            }
            e += 28;
        }
        None
    }
}

fn write_guid(t: &mut Text, g: &[u8; 16]) {
    let d1 = u32::from_le_bytes([g[0], g[1], g[2], g[3]]);
    let d2 = u16::from_le_bytes([g[4], g[5]]);
    let d3 = u16::from_le_bytes([g[6], g[7]]);
    let _ = write!(t, "{:08X}-{:04X}-{:04X}-{:02X}{:02X}-", d1, d2, d3, g[8], g[9]);
    for b in &g[10..16] {
        let _ = write!(t, "{:02X}", b);
    }
}

fn trigger(index: usize, gap_us: u64) -> ! {
    ARMED.store(false, Ordering::Release);
    NMI_DONE.store(false, Ordering::Relaxed);
    NMI_WANTED.store(true, Ordering::Release);
    crate::arch::apic::send_nmi(crate::arch::smp::apic_of(0));
    let t0 = cpu::rdtsc();
    while !NMI_DONE.load(Ordering::Acquire) && cpu::elapsed_us(t0) < 1_000_000 {
        core::hint::spin_loop();
    }
    let answered = NMI_DONE.load(Ordering::Acquire);
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let mut t = Text { b: [0; 2048], n: 0 };
    let _ = write!(
        t,
        "ciclo principale fermo da {} s (limite {} s) durante: {}; ora unix {}; CPU di sorveglianza {}\n",
        gap_us / 1_000_000,
        LIMIT_US.load(Ordering::Relaxed) / 1_000_000,
        activity(),
        unix_now(),
        index
    );
    let _ = write!(t, "simboli: ");
    match pdb_id(base) {
        Some((g, age)) => {
            write_guid(&mut t, &g);
            let _ = write!(t, " età {}\n", age);
        }
        None => {
            let _ = write!(t, "sconosciuti\n");
        }
    }
    if answered {
        let rip = NMI_RIP.load(Ordering::Relaxed);
        let in_image = rip >= base && rip < base + IMAGE_SIZE.load(Ordering::Relaxed);
        let _ = write!(t, "CPU principale: RIP {:#x}", rip);
        if in_image {
            let _ = write!(t, " (+{:#x})", rip - base);
        }
        let _ = write!(t, ", RSP {:#x}\npila (+indirizzi nell'immagine):", NMI_RSP.load(Ordering::Relaxed));
        for c in &NMI_STACK {
            let v = c.load(Ordering::Relaxed);
            if v != 0 {
                let _ = write!(t, " {:#x}", v);
            }
        }
        let _ = writeln!(t);
    } else {
        let _ = write!(t, "la CPU principale non ha risposto all'NMI\n");
    }
    crate::console::emergency_local(format_args!(
        "\n\x1b[1;91m*** BLOCCO DEL SISTEMA ***\x1b[0m\n{}",
        t.as_str()
    ));
    // Nell'archivio dell'SSD solo se nessuno tiene i lock che servono (la CPU principale è
    // ferma: un lock preso adesso resterebbe preso per sempre).
    let saved = if crate::mem::busy() || crate::phys::busy() || crate::disco::busy() {
        "non salvato sull'SSD: memoria o disco occupati dalla CPU ferma"
    } else {
        match crate::disco::archive_store(SAVE_NAME, &t.b[..t.n]) {
            Ok(()) => "salvato sull'SSD: lo trovi nel registro del prossimo avvio",
            Err(_) => "non salvato sull'SSD",
        }
    };
    crate::console::emergency_local(format_args!(
        "Rapporto {}.\n\x1b[93mRiavvio automatico tra {} s.\x1b[0m\n",
        saved,
        crate::disco::EXCEPTION_REBOOT_S
    ));
    crate::vivo::set_reason(format_args!("sorveglianza: ciclo principale fermo da {} s durante {}", gap_us / 1_000_000, activity()));
    cpu::delay_us(crate::disco::EXCEPTION_REBOOT_S * 1_000_000);
    crate::power::reboot()
}

/// Prova (`POST /api/prova/blocco`, dal ciclo principale): il ciclo si ferma per sempre senza
/// servire la rete; la sorveglianza deve accorgersene in 5 s, annotare il punto (questa
/// funzione) e riavviare il PC.
pub fn test_hang() {
    if SENTINEL.load(Ordering::Relaxed) == 0 {
        crate::warn!("Prova della sorveglianza non eseguita: {}", summary());
        return;
    }
    // Prima si consegna la risposta alla richiesta.
    let t0 = cpu::rdtsc();
    while cpu::elapsed_us(t0) < 500_000 {
        crate::net::poll();
    }
    crate::warn!("Prova della sorveglianza: ciclo principale fermo di proposito (limite 5 s)");
    static WHAT: &str = "prova della sorveglianza";
    ACTIVITY.store(&WHAT as *const &'static str as *mut &'static str, Ordering::Relaxed);
    LIMIT_US.store(5_000_000, Ordering::Relaxed);
    loop {
        core::hint::black_box(());
        core::hint::spin_loop();
    }
}

/// All'avvio, con l'archivio dell'SSD pronto: rapporto del blocco precedente nel registro.
pub fn report_previous() {
    let Some(data) = crate::disco::archive_get(SAVE_NAME) else { return };
    let text = String::from_utf8_lossy(&data).into_owned();
    // L'ora unix nel rapporto diventa una data leggibile.
    let when = text
        .split("ora unix ")
        .nth(1)
        .and_then(|s| s.split(';').next())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(crate::sysinfo::rfc3339)
        .unwrap_or_default();
    crate::warn!("Blocco precedente del sistema ({}): riavvio fatto dalla sorveglianza", when);
    for l in text.lines() {
        crate::kprintln!("         {}", l);
    }
    *PREVIOUS.lock() = text;
    let _ = crate::disco::archive_delete(SAVE_NAME);
}

/// Rapporto dell'ultimo blocco (vuoto se non c'è stato).
pub fn previous() -> String {
    PREVIOUS.try_lock().map(|p| p.clone()).unwrap_or_default()
}
