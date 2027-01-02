//! Riposo delle GPU: dopo `seconds()` secondi senza lavori le GPU lasciano le prestazioni
//! massime (AMD: motore e memoria al livello più basso della tabella PowerPlay; NVIDIA: tolto
//! il boost chiesto a GSP-RM, la GPU scende da sola in P8) e il primo lavoro le riporta su in
//! pochi millisecondi. Il modello resta nella VRAM. Lo applicano i driver (`amdgpu::tick`,
//! `nvidia::tick` una volta al secondo; il risveglio prima di ogni lavoro). Il tempo si sceglie
//! dalla pagina (`POST /api/riposo`) e si salva nell'archivio dell'SSD (`impostazioni/riposo`).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Secondi senza lavori prima del riposo (0 = mai).
static SECONDS: AtomicU64 = AtomicU64::new(DEFAULT_S);
pub const DEFAULT_S: u64 = 60;
/// Valore cambiato dalla pagina, da salvare dal ciclo principale.
static DIRTY: AtomicBool = AtomicBool::new(false);
const SETTINGS: &str = "impostazioni/riposo";

pub fn seconds() -> u64 {
    SECONDS.load(Relaxed)
}

pub fn set_seconds(s: u64) {
    SECONDS.store(s, Relaxed);
}

/// Dalla pagina: vale subito e si salva sull'SSD (dal ciclo principale, `save`).
pub fn choose(s: u64) {
    set_seconds(s);
    DIRTY.store(true, Relaxed);
}

/// All'avvio, dopo i dischi: il valore scelto, se salvato.
pub fn load() {
    if let Some(s) = crate::disco::archive_get(SETTINGS).and_then(|v| core::str::from_utf8(&v).ok().and_then(|t| t.trim().parse::<u64>().ok())) {
        set_seconds(s);
        crate::info!("Riposo delle GPU: {}", text(s));
    }
}

/// Dal ciclo principale: salva il valore cambiato dalla pagina.
pub fn save() {
    if !DIRTY.swap(false, Relaxed) || !crate::disco::has_system() {
        return;
    }
    let s = alloc::format!("{}", seconds());
    if let Err(e) = crate::disco::archive_store(SETTINGS, s.as_bytes()) {
        crate::warn!("Riposo delle GPU: impostazione non salvata ({})", e);
    }
}

fn text(s: u64) -> alloc::string::String {
    if s == 0 { alloc::string::String::from("spento") } else { alloc::format!("dopo {} s senza lavori", s) }
}

/// Testo del passo di prova "riposo-N" (uguale per i due driver; non si salva).
pub fn set_text(s: u64) -> alloc::string::String {
    set_seconds(s);
    if s == 0 {
        alloc::string::String::from("riposo delle GPU spento: frequenze di lavoro sempre (vale subito)")
    } else {
        alloc::format!("GPU a riposo dopo {} s senza lavori (vale subito)", s)
    }
}

// --- CPU principale ---
//
// Il ciclo principale interroga la rete di continuo (gli interrupt delle schede non si usano).
// Quando per `QUIET_US` non arriva nessuna trama e non ci sono lavori, la CPU principale si
// ferma per `NAP_US` alla volta (`apic::sleep_us`: hlt, sveglia dal timer dell'APIC locale):
// una richiesta nuova aspetta al più un millisecondo, un trasferimento in corso non si ferma
// mai (le trame arrivano di continuo). Le altre CPU aspettano già i lavori con MWAIT.

/// La CPU principale riposa fra un giro e l'altro quando non c'è niente da fare.
static CPU_REST: AtomicBool = AtomicBool::new(true);
/// Attesa tolta per troppi interrupt inattesi (un dispositivo lasciato acceso dal firmware).
static CPU_REST_BROKEN: AtomicBool = AtomicBool::new(false);
const QUIET_US: u64 = 50_000;
const NAP_US: u64 = 1_000;
/// Ultima trama vista (contatore e TSC) e tempo passato a riposo.
static LAST_RX: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_ACTIVE: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
/// Percentuale di tempo a riposo e interrupt inattesi nell'ultimo secondo (per la pagina).
static IDLE_PCT: AtomicU64 = AtomicU64::new(0);
static LAST_IRQS: AtomicU64 = AtomicU64::new(0);

/// Preferenza di prestazioni delle CPU abbassata (a riposo dopo `seconds()` senza lavori) e
/// istante dell'ultimo lavoro.
static PERF_RESTING: AtomicBool = AtomicBool::new(false);
static LAST_JOB: AtomicU64 = AtomicU64::new(0);
/// Preferenza abbassata a riposo (prove: `{"cpu_pref": false}`).
static PERF_REST: AtomicBool = AtomicBool::new(true);

pub fn set_perf_rest(on: bool) {
    PERF_REST.store(on, Relaxed);
}

fn set_pref(rest: bool) {
    crate::arch::smp::run_on_all(&|_| crate::arch::perf::set_rest(rest));
    PERF_RESTING.store(rest, Relaxed);
}

/// Riposo della CPU principale acceso o spento (misure e prove).
pub fn set_cpu_rest(on: bool) {
    CPU_REST.store(on, Relaxed);
}

pub fn cpu_rest() -> bool {
    CPU_REST.load(Relaxed) && !CPU_REST_BROKEN.load(Relaxed) && crate::arch::apic::timer_ready()
}

/// Dopo ogni giro del ciclo principale: riposo se non c'è niente da fare da un po'.
pub fn cpu_step(worked: bool) {
    use crate::arch::cpu;
    let rx = crate::net::RX_FRAMES.load(Relaxed);
    if worked {
        LAST_JOB.store(cpu::rdtsc(), Relaxed);
    }
    if worked || LAST_RX.swap(rx, Relaxed) != rx {
        LAST_ACTIVE.store(cpu::rdtsc(), Relaxed);
        return;
    }
    if !cpu_rest() || cpu::elapsed_us(LAST_ACTIVE.load(Relaxed)) < QUIET_US {
        return;
    }
    let t0 = cpu::rdtsc();
    crate::arch::apic::sleep_us(NAP_US);
    SLEPT_US.fetch_add(cpu::elapsed_us(t0), Relaxed);
}

/// Una volta al secondo dal ciclo principale: percentuale a riposo, energia del pacchetto,
/// controllo degli interrupt inattesi.
pub fn cpu_tick() {
    crate::arch::perf::power_tick();
    // Preferenza di prestazioni: bassa dopo `seconds()` senza lavori (come le GPU), di nuovo
    // massima prima del lavoro successivo (`job_starts`).
    let s = seconds();
    let idle = s > 0 && crate::arch::cpu::elapsed_us(LAST_JOB.load(Relaxed)) >= s * 1_000_000;
    if idle && PERF_REST.load(Relaxed) && !PERF_RESTING.load(Relaxed) {
        set_pref(true);
    } else if PERF_RESTING.load(Relaxed) && !PERF_REST.load(Relaxed) {
        set_pref(false);
    }
    IDLE_PCT.store(SLEPT_US.swap(0, Relaxed) / 10_000, Relaxed);
    let irqs = crate::arch::apic::unexpected_irqs();
    let new = irqs - LAST_IRQS.swap(irqs, Relaxed);
    // Qualche interrupt inatteso si ignora; tanti vuol dire una sorgente sempre accesa, che
    // sveglierebbe la CPU di continuo: meglio il ciclo attivo di prima.
    if new > 500 && !CPU_REST_BROKEN.swap(true, Relaxed) {
        crate::warn!("CPU principale: {} interrupt inattesi in un secondo durante le attese: riposo della CPU spento", new);
    }
}

/// Dal ciclo principale, prima di ogni lavoro: prestazioni massime se erano abbassate.
pub fn job_starts() {
    LAST_JOB.store(crate::arch::cpu::rdtsc(), Relaxed);
    if PERF_RESTING.load(Relaxed) {
        set_pref(false);
    }
}

/// Per `/api/stato`: potenza del pacchetto della CPU (W, null se non misurabile), percentuale
/// di tempo a riposo della CPU principale, riposo acceso.
pub fn cpu_json() -> alloc::string::String {
    alloc::format!(
        "{{\"consumo_w\":{},\"riposo_pct\":{},\"riposo\":{},\"preferenza_bassa\":{},\"interrupt_inattesi\":{}}}",
        crate::arch::perf::package_mw().map_or(alloc::string::String::from("null"), |mw| alloc::format!("{:.1}", mw as f32 / 1000.0)),
        IDLE_PCT.load(Relaxed).min(100),
        cpu_rest(),
        PERF_RESTING.load(Relaxed),
        crate::arch::apic::unexpected_irqs()
    )
}
