//! APIC locale: invio degli IPI di avvio ai processori secondari e timer per le attese a basso
//! consumo (`sleep_us`: la CPU si ferma con `hlt` e il timer la sveglia).
//!
//! Supporta sia la modalità xAPIC (registri in memoria) sia x2APIC (MSR),
//! usando quella lasciata attiva dal firmware.

use super::cpu::{delay_us, rdmsr, wrmsr};
use core::ptr::{read_volatile, write_volatile};

const IA32_APIC_BASE: u32 = 0x1b;
const APIC_BASE_X2APIC: u64 = 1 << 10;
const APIC_BASE_ENABLE: u64 = 1 << 11;
const X2APIC_ICR: u32 = 0x830;
const XAPIC_ICR_LOW: u64 = 0x300;
const XAPIC_ICR_HIGH: u64 = 0x310;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    XApic(u64),
    X2Apic,
}

pub fn mode() -> Mode {
    let base = rdmsr(IA32_APIC_BASE);
    if base & APIC_BASE_X2APIC != 0 { Mode::X2Apic } else { Mode::XApic(base & 0x000f_ffff_ffff_f000) }
}

/// Passa a x2APIC (serve per ID APIC oltre 254). Restituisce la nuova modalità.
pub fn enable_x2apic() -> Mode {
    let base = rdmsr(IA32_APIC_BASE);
    wrmsr(IA32_APIC_BASE, base | APIC_BASE_ENABLE | APIC_BASE_X2APIC);
    mode()
}

fn send_ipi(m: Mode, dest: u32, low: u32) -> bool {
    match m {
        Mode::X2Apic => {
            wrmsr(X2APIC_ICR, ((dest as u64) << 32) | low as u64);
            true
        }
        Mode::XApic(base) => unsafe {
            let hi = (base + XAPIC_ICR_HIGH) as *mut u32;
            let lo = (base + XAPIC_ICR_LOW) as *mut u32;
            write_volatile(hi, (dest & 0xff) << 24);
            write_volatile(lo, low);
            // Attende la consegna (bit 12 "delivery status").
            crate::drivers::mmio::wait_until(10_000, || read_volatile(lo) & (1 << 12) == 0)
        },
    }
}

/// NMI a un'altra CPU (sorveglianza: la CPU ferma annota dove si trova).
pub fn send_nmi(apic_id: u32) -> bool {
    // Modalità di consegna NMI (100), livello asserito.
    send_ipi(mode(), apic_id, 0x0000_4400)
}

/// Sequenza INIT-SIPI-SIPI (manuale Intel, vol. 3, cap. 9). `vector` è il
/// numero di pagina (indirizzo / 4096) del codice di avvio, sotto 1 MiB.
pub fn start_cpu(m: Mode, apic_id: u32, vector: u8, started: impl Fn() -> bool) -> bool {
    // INIT (asserito), poi attesa di 10 ms.
    send_ipi(m, apic_id, 0x0000_4500);
    delay_us(10_000);
    for _ in 0..2 {
        send_ipi(m, apic_id, 0x0000_4600 | vector as u32);
        if crate::drivers::mmio::wait_until(200, &started) {
            return true;
        }
    }
    crate::drivers::mmio::wait_until(100_000, started)
}

// --- Timer: attese a basso consumo ---
//
// Gli interrupt restano spenti (IF = 0) in tutto il kernel: si accendono solo fra `sti` e `hlt`
// in `sleep_us`, e l'unico che deve arrivare è il timer dell'APIC locale di quella CPU
// (TSC-deadline se c'è, altrimenti a un colpo con la frequenza misurata sul TSC).

const REG_SVR: u32 = 0xf0;
const REG_LVT_TIMER: u32 = 0x320;
const REG_LVT_THERMAL: u32 = 0x330;
const REG_LVT_PERF: u32 = 0x340;
const REG_LVT_ERROR: u32 = 0x370;
const REG_TIMER_INIT: u32 = 0x380;
const REG_TIMER_CUR: u32 = 0x390;
const REG_TIMER_DIV: u32 = 0x3e0;
const IA32_TSC_DEADLINE: u32 = 0x6e0;
const LVT_MASKED: u32 = 1 << 16;
const LVT_TSC_DEADLINE: u32 = 2 << 17;

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Tick del timer a un colpo (divisore 16) per millisecondo (0 = non misurato).
static TICKS_PER_MS: AtomicU64 = AtomicU64::new(0);
static TSC_DEADLINE: AtomicBool = AtomicBool::new(false);
/// Timer pronto sulla CPU principale (le attese funzionano).
static READY: AtomicBool = AtomicBool::new(false);

fn reg_read(m: Mode, off: u32) -> u32 {
    match m {
        Mode::X2Apic => rdmsr(0x800 + (off >> 4)) as u32,
        Mode::XApic(base) => unsafe { read_volatile((base + off as u64) as *const u32) },
    }
}

fn reg_write(m: Mode, off: u32, v: u32) {
    match m {
        Mode::X2Apic => wrmsr(0x800 + (off >> 4), v as u64),
        Mode::XApic(base) => unsafe { write_volatile((base + off as u64) as *mut u32, v) },
    }
}

/// Prepara il timer della CPU su cui gira (una volta per CPU, con gli interrupt spenti):
/// APIC abilitato con il vettore degli spuri, le altre sorgenti locali (temperatura, contatori,
/// errori) mascherate, il timer sul suo vettore. Sulla prima CPU misura la frequenza del timer.
/// Restituisce la descrizione del modo.
pub fn timer_init() -> alloc::string::String {
    let m = mode();
    unsafe {
        super::idt::allm_eoi_addr = match m {
            Mode::XApic(base) => base + 0xb0,
            Mode::X2Apic => 0,
        };
    }
    reg_write(m, REG_SVR, (reg_read(m, REG_SVR) & !0xff) | (1 << 8) | super::idt::SPURIOUS_VECTOR as u32);
    for r in [REG_LVT_THERMAL, REG_LVT_PERF, REG_LVT_ERROR] {
        reg_write(m, r, reg_read(m, r) | LVT_MASKED);
    }
    let deadline = core::arch::x86_64::__cpuid_count(1, 0).ecx & (1 << 24) != 0;
    TSC_DEADLINE.store(deadline, Relaxed);
    let v = super::idt::TIMER_VECTOR as u32;
    if deadline {
        reg_write(m, REG_LVT_TIMER, v | LVT_TSC_DEADLINE);
        unsafe { core::arch::asm!("mfence", options(nostack, preserves_flags)) };
        wrmsr(IA32_TSC_DEADLINE, 0);
    } else {
        // A un colpo, divisore 16; frequenza misurata una volta (uguale per tutte le CPU).
        reg_write(m, REG_LVT_TIMER, v | LVT_MASKED);
        reg_write(m, REG_TIMER_DIV, 0b0011);
        if TICKS_PER_MS.load(Relaxed) == 0 {
            reg_write(m, REG_TIMER_INIT, u32::MAX);
            delay_us(10_000);
            let gone = u32::MAX - reg_read(m, REG_TIMER_CUR);
            reg_write(m, REG_TIMER_INIT, 0);
            TICKS_PER_MS.store((gone as u64 / 10).max(1), Relaxed);
        }
        reg_write(m, REG_LVT_TIMER, v);
    }
    READY.store(true, Relaxed);
    if deadline {
        alloc::string::String::from("timer TSC-deadline")
    } else {
        alloc::format!("timer a un colpo a {} kHz", TICKS_PER_MS.load(Relaxed) * 16)
    }
}

/// Timer pronto (altrimenti le attese vanno fatte attive).
pub fn timer_ready() -> bool {
    READY.load(Relaxed)
}

/// Ferma la CPU (stato C1 o più profondo, se il firmware lo permette) per circa `us`
/// microsecondi, o fino a un interrupt. Solo dopo `timer_init` su questa CPU.
pub fn sleep_us(us: u64) {
    let m = mode();
    if TSC_DEADLINE.load(Relaxed) {
        let ticks = (us as u128 * super::cpu::tsc_hz() as u128 / 1_000_000) as u64;
        wrmsr(IA32_TSC_DEADLINE, super::cpu::rdtsc() + ticks.max(1));
    } else {
        let t = (us * TICKS_PER_MS.load(Relaxed) / 1000).clamp(1, u32::MAX as u64);
        reg_write(m, REG_TIMER_INIT, t as u32);
    }
    // `sti` accende gli interrupt dopo l'istruzione seguente: un timer già scaduto sveglia
    // subito `hlt`, senza attese perse.
    unsafe { core::arch::asm!("sti", "hlt", "cli", options(nomem, nostack)) };
    if TSC_DEADLINE.load(Relaxed) {
        wrmsr(IA32_TSC_DEADLINE, 0);
    } else {
        reg_write(m, REG_TIMER_INIT, 0);
    }
}

/// Interrupt esterni inattesi ricevuti durante le attese.
pub fn unexpected_irqs() -> u64 {
    super::idt::allm_irq_unexpected.load(Relaxed)
}
