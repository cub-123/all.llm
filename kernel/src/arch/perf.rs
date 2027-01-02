//! Prestazioni della CPU: frequenza effettiva (contatori APERF/MPERF) e
//! richiesta delle prestazioni massime.
//!
//! Il firmware lascia la CPU nello stato che preferisce: sul portatile HP di
//! prova a volte quasi al minimo (6 GFLOPS su un core invece di 40), e un
//! sistema operativo deve chiedere da sé le prestazioni. Sulle CPU Intel con
//! HWP (Speed Shift) si attiva HWP e si lascia scegliere la frequenza alla CPU
//! fra minimo e massimo con la preferenza per le prestazioni (EPP 0, come Linux
//! in modalità "performance"); senza HWP si chiede il rapporto massimo; sulle
//! AMD lo stato P0. Ogni registro si scrive solo se CPUID dice che esiste.

use super::cpu::{rdmsr, rdtsc, tsc_hz, wrmsr};
use core::arch::x86_64::__cpuid_count;

const IA32_MPERF: u32 = 0xe7;
const IA32_APERF: u32 = 0xe8;
const MSR_PLATFORM_INFO: u32 = 0xce;
const IA32_PERF_CTL: u32 = 0x199;
const IA32_PM_ENABLE: u32 = 0x770;
const IA32_HWP_CAPABILITIES: u32 = 0x771;
const IA32_HWP_REQUEST: u32 = 0x774;
const AMD_PSTATE_CTL: u32 = 0xc001_0062;
const MSR_TEMPERATURE_TARGET: u32 = 0x1a2;
const IA32_PACKAGE_THERM_STATUS: u32 = 0x1b1;

fn vendor_intel() -> bool {
    let r = __cpuid_count(0, 0);
    (r.ebx, r.edx, r.ecx) == (0x756e_6547, 0x4965_6e69, 0x6c65_746e)
}

fn vendor_amd() -> bool {
    let r = __cpuid_count(0, 0);
    (r.ebx, r.edx, r.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163)
}

fn leaf6() -> (u32, u32) {
    if __cpuid_count(0, 0).eax < 6 {
        return (0, 0);
    }
    let r = __cpuid_count(6, 0);
    (r.eax, r.ecx)
}

/// Frequenza effettiva media (MHz) su `us` microsecondi di lavoro, se la CPU ha APERF/MPERF.
pub fn effective_mhz(us: u64) -> Option<u32> {
    let (_, ecx) = leaf6();
    if ecx & 1 == 0 || tsc_hz() == 0 {
        return None;
    }
    let (a0, m0, t0) = (rdmsr(IA32_APERF), rdmsr(IA32_MPERF), rdtsc());
    let cycles = tsc_hz() as u128 * us as u128 / 1_000_000;
    while ((rdtsc() - t0) as u128) < cycles {
        core::hint::spin_loop();
    }
    let (da, dm) = (rdmsr(IA32_APERF).wrapping_sub(a0), rdmsr(IA32_MPERF).wrapping_sub(m0));
    if dm == 0 {
        return None;
    }
    Some((tsc_hz() as u128 * da as u128 / dm as u128 / 1_000_000) as u32)
}

/// Temperatura del pacchetto della CPU in °C (sensore digitale delle CPU Intel, PTM):
/// TjMax di MSR_TEMPERATURE_TARGET meno la distanza letta in IA32_PACKAGE_THERM_STATUS.
pub fn package_temp() -> Option<u32> {
    let r = __cpuid_count(1, 0);
    if r.ecx & (1 << 31) != 0 || !vendor_intel() || (r.eax >> 8) & 0xf != 6 || leaf6().0 & (1 << 6) == 0 {
        return None;
    }
    let tjmax = ((rdmsr(MSR_TEMPERATURE_TARGET) >> 16) & 0xff) as u32;
    let below = ((rdmsr(IA32_PACKAGE_THERM_STATUS) >> 16) & 0x7f) as u32;
    (tjmax > below).then(|| tjmax - below)
}

/// Chiede le prestazioni massime alla CPU su cui gira. Restituisce una descrizione.
pub fn request_max() -> &'static str {
    // In una macchina virtuale la frequenza la decide l'host (e gli MSR spesso mancano).
    if __cpuid_count(1, 0).ecx & (1 << 31) != 0 {
        return "macchina virtuale: frequenza gestita dall'host";
    }
    let (eax, _) = leaf6();
    if vendor_intel() {
        if eax & (1 << 7) != 0 {
            if rdmsr(IA32_PM_ENABLE) & 1 == 0 {
                wrmsr(IA32_PM_ENABLE, 1);
            }
            let caps = rdmsr(IA32_HWP_CAPABILITIES);
            let (highest, lowest) = (caps & 0xff, (caps >> 24) & 0xff);
            // Minimo, massimo, desiderato 0 (autonomo), EPP 0 (prestazioni), finestra 0.
            wrmsr(IA32_HWP_REQUEST, lowest | (highest << 8));
            return "HWP attivo, preferenza per le prestazioni";
        }
        let r = __cpuid_count(1, 0);
        let family = (r.eax >> 8) & 0xf;
        // Modello completo: MSR_PLATFORM_INFO c'è da Nehalem (modello 0x1A) in poi; leggerlo
        // prima darebbe un'eccezione.
        let model = ((r.eax >> 4) & 0xf) | (((r.eax >> 16) & 0xf) << 4);
        let speedstep = r.ecx & (1 << 7) != 0;
        if family == 6 && model >= 0x1a && speedstep {
            let max_ratio = (rdmsr(MSR_PLATFORM_INFO) >> 8) & 0xff;
            if max_ratio != 0 {
                wrmsr(IA32_PERF_CTL, max_ratio << 8);
                return "rapporto massimo richiesto (senza HWP)";
            }
        }
        return "nessun controllo delle prestazioni disponibile";
    }
    if vendor_amd() {
        let r = __cpuid_count(1, 0);
        let family = ((r.eax >> 8) & 0xf) + ((r.eax >> 20) & 0xff);
        // Zen (famiglia 17h e successive): stato P0 = prestazioni massime.
        if family >= 0x17 {
            wrmsr(AMD_PSTATE_CTL, 0);
            return "stato P0 richiesto";
        }
    }
    "nessun controllo delle prestazioni disponibile"
}

// --- Energia del pacchetto (RAPL) ---
//
// Contatore dell'energia consumata dal pacchetto della CPU (core, cache, controller della
// memoria): Intel MSR_PKG_ENERGY_STATUS (0x611, unità in MSR_RAPL_POWER_UNIT 0x606), AMD Zen
// 0xc001029b (unità in 0xc0010299). Il contatore è a 32 bit e torna a zero: si legge ogni
// secondo dal ciclo principale (`power_tick`) e si tiene la potenza media dell'ultimo
// intervallo. Intel non ha un bit di CPUID per RAPL: solo i modelli Core da Sandy Bridge in poi
// noti (leggere l'MSR su un modello che non lo ha darebbe un'eccezione); niente nelle VM.

const MSR_RAPL_POWER_UNIT: u32 = 0x606;
const MSR_PKG_ENERGY_STATUS: u32 = 0x611;
const AMD_RAPL_PWR_UNIT: u32 = 0xc001_0299;
const AMD_PKG_ENERGY_STAT: u32 = 0xc001_029b;

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// MSR dell'energia (0 = non disponibile) ed esponente dell'unità (1/2^esu joule).
static ENERGY_MSR: AtomicU32 = AtomicU32::new(0);
static ENERGY_ESU: AtomicU32 = AtomicU32::new(0);
/// Ultima lettura: contatore e TSC.
static LAST_RAW: AtomicU64 = AtomicU64::new(0);
static LAST_TSC: AtomicU64 = AtomicU64::new(0);
/// Potenza media dell'ultimo intervallo in mW (u32::MAX = non ancora misurata).
static PKG_MW: AtomicU32 = AtomicU32::new(u32::MAX);

/// Modelli Intel (famiglia 6) con RAPL del pacchetto: Core e Xeon da Sandy Bridge.
const INTEL_RAPL_MODELS: &[u32] = &[
    0x2a, 0x2d, 0x3a, 0x3c, 0x3e, 0x3f, 0x45, 0x46, 0x47, 0x4e, 0x4f, 0x55, 0x56, 0x5e, 0x66, 0x6a, 0x6c, 0x7d, 0x7e, 0x8c,
    0x8d, 0x8e, 0x8f, 0x97, 0x9a, 0x9e, 0xa5, 0xa6, 0xa7, 0xaa, 0xac, 0xad, 0xae, 0xb7, 0xba, 0xbd, 0xbf, 0xc5, 0xc6, 0xcf,
];

/// All'avvio (sulla CPU principale): contatore dell'energia del pacchetto, se c'è.
pub fn rapl_init() -> Option<&'static str> {
    let r = __cpuid_count(1, 0);
    if r.ecx & (1 << 31) != 0 {
        return None;
    }
    let (unit, energy, what) = if vendor_intel() {
        let family = (r.eax >> 8) & 0xf;
        let model = ((r.eax >> 4) & 0xf) | (((r.eax >> 16) & 0xf) << 4);
        if family != 6 || !INTEL_RAPL_MODELS.contains(&model) {
            return None;
        }
        (MSR_RAPL_POWER_UNIT, MSR_PKG_ENERGY_STATUS, "RAPL Intel")
    } else if vendor_amd() {
        if __cpuid_count(0x8000_0000, 0).eax < 0x8000_0007 || __cpuid_count(0x8000_0007, 0).edx & (1 << 14) == 0 {
            return None;
        }
        (AMD_RAPL_PWR_UNIT, AMD_PKG_ENERGY_STAT, "RAPL AMD")
    } else {
        return None;
    };
    ENERGY_ESU.store(((rdmsr(unit) >> 8) & 0x1f) as u32, Relaxed);
    LAST_RAW.store(rdmsr(energy) & 0xffff_ffff, Relaxed);
    LAST_TSC.store(rdtsc(), Relaxed);
    ENERGY_MSR.store(energy, Relaxed);
    Some(what)
}

/// Dal ciclo principale, una volta al secondo: potenza media dall'ultima lettura.
pub fn power_tick() {
    let msr = ENERGY_MSR.load(Relaxed);
    if msr == 0 {
        return;
    }
    let raw = rdmsr(msr) & 0xffff_ffff;
    let now = rdtsc();
    let (prev, t0) = (LAST_RAW.swap(raw, Relaxed), LAST_TSC.swap(now, Relaxed));
    let delta = raw.wrapping_sub(prev) & 0xffff_ffff;
    let secs = (now - t0) as f64 / tsc_hz().max(1) as f64;
    if secs > 0.0 {
        let joules = delta as f64 / (1u64 << ENERGY_ESU.load(Relaxed)) as f64;
        PKG_MW.store((joules / secs * 1000.0) as u32, Relaxed);
    }
}

/// Potenza del pacchetto della CPU in mW nell'ultimo secondo (None se non misurata).
pub fn package_mw() -> Option<u32> {
    Some(PKG_MW.load(Relaxed)).filter(|v| *v != u32::MAX)
}

// --- Preferenza di prestazioni a riposo ---

const AMD_PSTATE_LIMIT: u32 = 0xc001_0061;

/// Sulla CPU su cui gira: a riposo (`rest`) preferenza equilibrata (Intel HWP: EPP 0x80; AMD
/// Zen: lo stato P più basso), altrimenti le prestazioni massime come `request_max`. Niente
/// nelle VM e sulle CPU dove `request_max` non ha toccato niente.
pub fn set_rest(rest: bool) {
    if __cpuid_count(1, 0).ecx & (1 << 31) != 0 {
        return;
    }
    if vendor_intel() {
        if leaf6().0 & (1 << 7) == 0 || rdmsr(IA32_PM_ENABLE) & 1 == 0 {
            return;
        }
        let req = rdmsr(IA32_HWP_REQUEST) & !(0xff << 24);
        wrmsr(IA32_HWP_REQUEST, req | if rest { 0x80 << 24 } else { 0 });
    } else if vendor_amd() {
        let r = __cpuid_count(1, 0);
        if ((r.eax >> 8) & 0xf) + ((r.eax >> 20) & 0xff) < 0x17 {
            return;
        }
        let max = (rdmsr(AMD_PSTATE_LIMIT) >> 4) & 7;
        wrmsr(AMD_PSTATE_CTL, if rest { max } else { 0 });
    }
}
