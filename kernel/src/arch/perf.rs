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
