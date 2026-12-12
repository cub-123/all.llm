//! Codice specifico dell'architettura x86-64.

pub mod cpu;
pub mod idt;
pub mod port;

/// Ferma la CPU per sempre (interrupt disabilitati).
pub fn halt_forever() -> ! {
    loop {
        unsafe { core::arch::asm!("cli; hlt", options(nomem, nostack)) };
    }
}
