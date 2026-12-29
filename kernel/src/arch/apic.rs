//! APIC locale: invio degli IPI di avvio ai processori secondari.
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
