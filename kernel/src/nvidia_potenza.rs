//! Energia della GPU NVIDIA: sensori e limite di potenza variabile.
//!
//! Sensori: come il Kernel RM (gpu_user_shared_data.c), all.llm dà a GSP-RM l'indirizzo
//! fisico di una pagina della RAM di sistema (INTERNAL_INIT_USER_SHARED_DATA) e gli dice
//! quali dati aggiornarvi e ogni quanto (INTERNAL_USER_SHARED_DATA_SET_DATA_POLL). Da lì
//! GSP-RM scrive da solo consumo, temperatura, stato P, frequenze e utilizzo
//! (NV00DE_SHARED_DATA in cl00de.h), senza bisogno di altre RPC per leggerli.
//!
//! Limite di potenza: come il demone nvidia-powerd sotto Linux, il limite del Dynamic Boost
//! resta basso a riposo (80 W: la GPU del portatile resta in P4, memoria a 9001 MHz) e sale
//! quando la GPU lavora (150 W: P0, memoria a 14001 MHz). Ogni lavoro della GPU
//! (`Gpu::submit_raw`) chiama `busy`, che alza il limite se serve; `tick`, una volta al
//! secondo dal ciclo principale, lo riabbassa dopo `IDLE_AFTER_S` secondi senza lavori.
//! Le protezioni termiche restano al firmware della GPU.

use super::*;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

/// NV2080_CTRL_CMD_INTERNAL_INIT_USER_SHARED_DATA (indirizzo fisico della pagina, u64).
const CTRL_INTERNAL_INIT_USER_SHARED_DATA: u32 = 0x2080_0afe;
/// NV2080_CTRL_CMD_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL (maschera u64, intervallo u32).
const CTRL_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL: u32 = 0x2080_0aff;
/// NV00DE_RUSD_POLL_CLOCK | POLL_PERF | POLL_POWER | POLL_THERMAL.
const POLL_MASK: u64 = 0x1 | 0x2 | 0x8 | 0x10;
/// Intervallo di aggiornamento in ms (NV_REG_STR_RM_RUSD_POLLING_INTERVAL_DEFAULT).
const POLL_MS: u32 = 500;

/// Campi di NV00DE_SHARED_DATA (offset calcolati con cl00de.h): ognuno comincia con il
/// timestamp dell'ultima modifica (u64), poi i dati.
const RUSD_CLOCKS: usize = 72; // targetClkMHz[4]: grafica, memoria, video, SM
const RUSD_THROTTLE: usize = 96; // reasonMask
const RUSD_UTIL: usize = 112; // gpuPercentBusy, memoryPercentBusy, ...
const RUSD_PSTATE: usize = 264; // currentPstate (un bit per stato)
const RUSD_POWER_LIMIT: usize = 280; // requestedmW, enforcedmW
const RUSD_TEMP_GPU: usize = 296; // NvTemp (virgola fissa 24.8)
const RUSD_AVG_POWER: usize = 368; // averageGpuPower, averageModulePower, averageMemoryPower (mW)
const RUSD_INST_POWER: usize = 392; // instGpuPower, instModulePower, instCpuPower (mW)
const RUSD_SIZE: usize = 464;
/// Timestamp dei dati non aggiornati periodicamente (RUSD_SEQ_START).
const RUSD_SEQ_START: u64 = 0xff00_0000_0000_0000;

/// Limite di potenza del Dynamic Boost: controllo PMGR privilegiato (categoria 0xe6, indice
/// 0x34) assente dagli header aperti, registrato da nvidia-powerd con tools/rmtrace il
/// 19/12/2026. Parametri da 392 byte, parole (0, 1, 0, milliwatt, 0xf7). nvidia-powerd lo
/// manda a 80 W a riposo e a 150 W sotto carico; all'uscita manda 0x2080e633.
pub(super) const CTRL_PMGR_DYNAMIC_BOOST_LIMIT: u32 = 0x2080_e634;
pub(super) const IDLE_MW: u32 = 80_000;
pub(super) const BUSY_MW: u32 = 150_000;
/// Secondi senza lavori dopo i quali il limite torna a quello di riposo.
const IDLE_AFTER_S: u64 = 10;

/// Limiti di prestazione (controllo PERF privilegiato 0x2080e0af, non negli header aperti,
/// registrato da `nvidia-smi -lgc` e `-rgc` con tools/rmtrace il 19/12/2026): 8 byte
/// d'intestazione (numero di limiti, 0) e 256 voci da 316 byte (id del limite, tipo, 0,
/// valore, dominio). `-lgc F,F` manda i limiti 0x79 e 0x76 (minimo e massimo della
/// grafica) con tipo 2, F in kHz e dominio 1; `-rgc` gli stessi con tipo 0 (tolti).
const CTRL_PERF_LIMITS_SET: u32 = 0x2080_e0af;
const PERF_LIMIT_SIZE: usize = 316;
const PERF_LIMITS_PARAMS: usize = 8 + 256 * PERF_LIMIT_SIZE;
const PERF_LIMIT_GPC_MIN: u32 = 0x79;
const PERF_LIMIT_GPC_MAX: u32 = 0x76;

/// Frequenza della grafica bloccata in MHz (0 = libera).
static GFX_MHZ: AtomicU32 = AtomicU32::new(0);

/// Blocca la frequenza della grafica a `mhz` (minimo e massimo), o la libera con None.
pub(super) fn set_gfx_clock(rpc: &mut Rpc, mhz: Option<u32>) -> Result<(), String> {
    let mut p = alloc::vec![0u8; PERF_LIMITS_PARAMS];
    p[0..4].copy_from_slice(&2u32.to_le_bytes());
    for (k, id) in [PERF_LIMIT_GPC_MIN, PERF_LIMIT_GPC_MAX].into_iter().enumerate() {
        let o = 8 + k * PERF_LIMIT_SIZE;
        p[o..o + 4].copy_from_slice(&id.to_le_bytes());
        if let Some(m) = mhz {
            p[o + 4..o + 8].copy_from_slice(&2u32.to_le_bytes());
            p[o + 0xc..o + 0x10].copy_from_slice(&(m * 1000).to_le_bytes());
            p[o + 0x10..o + 0x14].copy_from_slice(&1u32.to_le_bytes());
        }
    }
    rpc.control(H_CLIENT, H_SUBDEVICE, CTRL_PERF_LIMITS_SET, &p)?;
    GFX_MHZ.store(mhz.unwrap_or(0), Relaxed);
    Ok(())
}

/// Indirizzo fisico della pagina dei sensori (0 = non disponibile).
static RUSD_PA: AtomicU64 = AtomicU64::new(0);
/// Limite impostato ora in mW (0 = mai impostato).
static LIMIT_MW: AtomicU32 = AtomicU32::new(0);
/// GSP-RM accetta il controllo del limite.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// Gestione automatica del limite (spenta durante le prove che lo impostano a mano).
static AUTO: AtomicBool = AtomicBool::new(true);
/// TSC dell'ultimo lavoro mandato alla GPU.
static LAST_BUSY: AtomicU64 = AtomicU64::new(0);
/// Cambi di limite fatti (per il rapporto).
static CHANGES: AtomicU32 = AtomicU32::new(0);

pub(super) fn boost_params(mw: u32) -> [u8; 392] {
    let mut p = [0u8; 392];
    p[4..8].copy_from_slice(&1u32.to_le_bytes());
    p[12..16].copy_from_slice(&mw.to_le_bytes());
    p[16..20].copy_from_slice(&0xf7u32.to_le_bytes());
    p
}

/// Imposta il limite di potenza del Dynamic Boost.
pub(super) fn set_limit(rpc: &mut Rpc, mw: u32) -> Result<(), String> {
    rpc.control(H_CLIENT, H_SUBDEVICE, CTRL_PMGR_DYNAMIC_BOOST_LIMIT, &boost_params(mw))?;
    LIMIT_MW.store(mw, Relaxed);
    CHANGES.fetch_add(1, Relaxed);
    Ok(())
}

/// All'apertura del canale di calcolo: sensori e limite di riposo.
pub(super) fn init(rpc: &mut Rpc, out: &mut Vec<String>) {
    out.push(match init_sensors(rpc) {
        Ok(()) => format!("sensori aggiornati da GSP-RM ogni {} ms", POLL_MS),
        Err(e) => format!("sensori non disponibili: {}", e),
    });
    // Il Dynamic Boost è dei portatili: su una scheda da tavolo (Ada) un limite di 80/150 W
    // la strozzerebbe, se GSP-RM lo accettasse.
    if super::ada() {
        out.push(String::from("limite di potenza Dynamic Boost: non usato (scheda da tavolo)"));
        return;
    }
    out.push(match set_limit(rpc, IDLE_MW) {
        Ok(()) => {
            SUPPORTED.store(true, Relaxed);
            format!("limite di potenza Dynamic Boost: {} W a riposo, {} W quando la GPU lavora", IDLE_MW / 1000, BUSY_MW / 1000)
        }
        Err(e) => format!("limite di potenza Dynamic Boost non accettato: {}", e),
    });
}

/// GSP-RM scaricato (riavvio senza riavviare il PC): la pagina dei sensori non la aggiorna più
/// nessuno; il GSP-RM nuovo ne riceverà un'altra (`init_sensors`).
pub(super) fn forget_sensors() {
    let pa = RUSD_PA.swap(0, Relaxed);
    if pa != 0 {
        crate::phys::free(pa, PAGE);
    }
}

fn init_sensors(rpc: &mut Rpc) -> Result<(), String> {
    if RUSD_PA.load(Relaxed) != 0 {
        return Ok(());
    }
    let (hic, his) = rpc.internal.ok_or("prima il passo info")?;
    // La pagina resta a GSP-RM finché la GPU è accesa.
    let page = Buf::new(PAGE)?;
    rpc.control(hic, his, CTRL_INTERNAL_INIT_USER_SHARED_DATA, &page.pa.to_le_bytes())?;
    let mut p = [0u8; 16];
    p[0..8].copy_from_slice(&POLL_MASK.to_le_bytes());
    p[8..12].copy_from_slice(&POLL_MS.to_le_bytes());
    rpc.control(hic, his, CTRL_INTERNAL_USER_SHARED_DATA_SET_DATA_POLL, &p)?;
    RUSD_PA.store(page.pa, Relaxed);
    Ok(())
}

/// Prima di ogni lavoro della GPU: alza il limite se è quello di riposo.
pub(super) fn busy(rpc: &mut Rpc) {
    LAST_BUSY.store(crate::arch::cpu::rdtsc(), Relaxed);
    if AUTO.load(Relaxed) && SUPPORTED.load(Relaxed) && LIMIT_MW.load(Relaxed) != BUSY_MW && set_limit(rpc, BUSY_MW).is_err() {
        SUPPORTED.store(false, Relaxed);
    }
}

/// Ogni secondo dal ciclo principale: limite di riposo dopo `IDLE_AFTER_S` s senza lavori.
pub(super) fn tick() {
    if !AUTO.load(Relaxed) || !SUPPORTED.load(Relaxed) || LIMIT_MW.load(Relaxed) == IDLE_MW {
        return;
    }
    if crate::arch::cpu::elapsed_us(LAST_BUSY.load(Relaxed)) < IDLE_AFTER_S * 1_000_000 {
        return;
    }
    // Chi tiene le RPC sta lavorando: si riprova al prossimo secondo.
    let Some(mut g) = RPC.try_lock() else { return };
    if let Some(rpc) = g.as_mut() {
        if set_limit(rpc, IDLE_MW).is_err() {
            SUPPORTED.store(false, Relaxed);
        }
    }
}

/// Gestione automatica del limite accesa o spenta (le prove lo impostano a mano).
pub(super) fn set_auto(on: bool) {
    AUTO.store(on, Relaxed);
    LAST_BUSY.store(crate::arch::cpu::rdtsc(), Relaxed);
}

/// Valori letti dalla pagina dei sensori (None = non ancora scritti da GSP-RM).
#[derive(Clone, Copy, Default)]
pub struct Sensors {
    pub gpu_mw: Option<u32>,
    pub avg_mw: Option<u32>,
    pub temp_c: Option<f32>,
    pub pstate: Option<u32>,
    pub gfx_mhz: Option<u32>,
    pub mem_mhz: Option<u32>,
    pub busy_pct: Option<u32>,
    pub limit_mw: Option<(u32, u32)>,
    pub throttle: Option<u32>,
}

/// Lettura della pagina dei sensori (con il controllo dei timestamp di cl00de.h).
pub(super) fn sensors() -> Option<Sensors> {
    let pa = RUSD_PA.load(Relaxed);
    if pa == 0 {
        return None;
    }
    // GSP-RM scrive la pagina senza avvisare le cache della CPU: si rilegge dalla memoria.
    let snap = || -> [u8; RUSD_SIZE] {
        crate::arch::cpu::clflush_range(pa, RUSD_SIZE as u64);
        let mut b = [0u8; RUSD_SIZE];
        for (i, v) in b.iter_mut().enumerate() {
            *v = unsafe { core::ptr::read_volatile((pa + i as u64) as *const u8) };
        }
        b
    };
    let a = snap();
    let b = snap();
    let u32_at = |d: &[u8], o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    // Un campo vale se il timestamp è valido e non è cambiato fra le due letture.
    let field = |off: usize| -> Option<usize> {
        let t = u64::from_le_bytes(a[off..off + 8].try_into().ok()?);
        let t2 = u64::from_le_bytes(b[off..off + 8].try_into().ok()?);
        let valid = t != 0 && t != u64::MAX && (t < RUSD_SEQ_START || t & 1 == 0);
        (valid && t == t2).then_some(off + 8)
    };
    let mut s = Sensors::default();
    if let Some(o) = field(RUSD_INST_POWER) {
        s.gpu_mw = Some(u32_at(&a, o));
    }
    if let Some(o) = field(RUSD_AVG_POWER) {
        s.avg_mw = Some(u32_at(&a, o));
    }
    if let Some(o) = field(RUSD_TEMP_GPU) {
        s.temp_c = Some(u32_at(&a, o) as i32 as f32 / 256.0);
    }
    if let Some(o) = field(RUSD_PSTATE) {
        let p = u32_at(&a, o);
        s.pstate = (p != 0).then(|| p.trailing_zeros());
    }
    if let Some(o) = field(RUSD_CLOCKS) {
        s.gfx_mhz = Some(u32_at(&a, o));
        s.mem_mhz = Some(u32_at(&a, o + 4));
    }
    if let Some(o) = field(RUSD_UTIL) {
        s.busy_pct = Some(u32_at(&a, o));
    }
    if let Some(o) = field(RUSD_POWER_LIMIT) {
        s.limit_mw = Some((u32_at(&a, o), u32_at(&a, o + 4)));
    }
    if let Some(o) = field(RUSD_THROTTLE) {
        s.throttle = Some(u32_at(&a, o));
    }
    Some(s)
}

/// I sensori in una riga, per i rapporti.
pub(super) fn sensors_text() -> String {
    let Some(s) = sensors() else {
        return String::from("sensori non disponibili");
    };
    let mut v: Vec<String> = Vec::new();
    let w = |mw: u32| format!("{:.1} W", mw as f32 / 1000.0);
    match (s.gpu_mw, s.avg_mw) {
        (Some(i), Some(a)) if a > 0 => v.push(format!("{} (media {})", w(i), w(a))),
        (Some(i), _) => v.push(w(i)),
        (None, Some(a)) => v.push(format!("media {}", w(a))),
        _ => {}
    }
    if let Some(t) = s.temp_c {
        v.push(format!("{:.0} °C", t));
    }
    if let Some(p) = s.pstate {
        v.push(format!("P{}", p));
    }
    if let (Some(g), Some(m)) = (s.gfx_mhz, s.mem_mhz) {
        v.push(format!("grafica {} MHz, memoria {} MHz", g, m));
    }
    if let Some(b) = s.busy_pct {
        v.push(format!("occupata {}%", b));
    }
    if let Some((r, e)) = s.limit_mw {
        v.push(format!("limite richiesto {} applicato {}", w(r), w(e)));
    }
    if let Some(t) = s.throttle.filter(|t| *t != 0) {
        v.push(format!("rallentamenti {:#x}", t));
    }
    if v.is_empty() {
        return String::from("sensori non ancora aggiornati");
    }
    v.join(", ")
}

/// Sensori per la pagina (JSON; null i valori non ancora scritti da GSP-RM).
pub(super) fn sensors_json() -> Option<String> {
    let s = sensors()?;
    let n = |v: Option<u32>| v.map(|x| format!("{}", x)).unwrap_or_else(|| String::from("null"));
    let w = |v: Option<u32>| v.map(|x| format!("{:.1}", x as f32 / 1000.0)).unwrap_or_else(|| String::from("null"));
    let limit = SUPPORTED.load(Relaxed).then(|| LIMIT_MW.load(Relaxed));
    Some(format!(
        "{{\"temperatura_c\":{},\"consumo_w\":{},\"stato_p\":{},\"grafica_mhz\":{},\"memoria_mhz\":{},\"utilizzo_pct\":{},\"limite_w\":{}}}",
        s.temp_c.map(|t| format!("{:.0}", t)).unwrap_or_else(|| String::from("null")),
        w(s.avg_mw.filter(|a| *a > 0).or(s.gpu_mw)),
        n(s.pstate),
        n(s.gfx_mhz),
        n(s.mem_mhz),
        n(s.busy_pct),
        w(limit)
    ))
}

/// Consumo, stato P, frequenze e temperatura in breve.
pub(super) fn sensors_short() -> String {
    let Some(s) = sensors() else { return String::from("?") };
    format!(
        "{:.0} W, P{}, {}/{} MHz, {:.0} °C",
        s.avg_mw.filter(|a| *a > 0).or(s.gpu_mw).unwrap_or(0) as f32 / 1000.0,
        s.pstate.map(|p| p as i32).unwrap_or(-1),
        s.gfx_mhz.unwrap_or(0),
        s.mem_mhz.unwrap_or(0),
        s.temp_c.unwrap_or(0.0)
    )
}

/// Sensori e limite in una riga (None prima dell'apertura del canale di calcolo). Senza
/// lock: si può chiamare anche mentre la GPU lavora.
pub(super) fn report() -> Option<String> {
    if RUSD_PA.load(Relaxed) == 0 && LIMIT_MW.load(Relaxed) == 0 {
        return None;
    }
    Some(format!("{}; {}", sensors_text(), limit_text()))
}

/// Stato della gestione del limite, per i rapporti.
pub(super) fn limit_text() -> String {
    if !SUPPORTED.load(Relaxed) {
        return String::from("limite di potenza: non gestito");
    }
    let gfx = match GFX_MHZ.load(Relaxed) {
        0 => String::new(),
        m => format!(", grafica bloccata a {} MHz", m),
    };
    format!(
        "limite di potenza Dynamic Boost {} W ({}, {} cambi){}",
        LIMIT_MW.load(Relaxed) / 1000,
        if AUTO.load(Relaxed) { "automatico" } else { "a mano" },
        CHANGES.load(Relaxed),
        gfx
    )
}
