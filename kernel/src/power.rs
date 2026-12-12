//! Riavvio della macchina.
//!
//! Si provano in ordine più metodi, perché non tutti funzionano su ogni PC:
//! servizio UEFI ResetSystem (solo prima di ExitBootServices: sul firmware AMI
//! del vecchio PC di prova, dopo, va in #GP perché usa memoria del firmware già
//! riutilizzata), registro di reset ACPI (FADT), porta 0xCF9 del chipset,
//! controller tastiera 8042 e, come ultima risorsa, un triple fault.

use crate::arch::cpu;
use crate::arch::port::{inb, outb};
use crate::efi;
use core::ptr::null;
use spin::Once;

#[derive(Clone, Copy)]
pub struct AcpiReset {
    /// 0 = memoria, 1 = porta di I/O (spazio indirizzi GAS ACPI).
    pub space: u8,
    pub address: u64,
    pub value: u8,
}

static ACPI_RESET: Once<AcpiReset> = Once::new();

pub fn set_acpi_reset(r: AcpiReset) {
    ACPI_RESET.call_once(|| r);
}

pub fn reboot() -> ! {
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));

        if efi::boot_services_active() {
            (efi::runtime_services().reset_system)(efi::RESET_COLD, efi::SUCCESS, 0, null());
            cpu::delay_us(500_000);
        }

        if let Some(r) = ACPI_RESET.get() {
            match r.space {
                0 => core::ptr::write_volatile(r.address as *mut u8, r.value),
                1 if r.address <= 0xffff => outb(r.address as u16, r.value),
                _ => {}
            }
            cpu::delay_us(500_000);
        }

        outb(0xcf9, 0x02);
        cpu::delay_us(10);
        outb(0xcf9, 0x06);
        cpu::delay_us(500_000);

        for _ in 0..100_000 {
            if inb(0x64) & 0x02 == 0 {
                break;
            }
        }
        outb(0x64, 0xfe);
        cpu::delay_us(500_000);

        // IDT vuota + eccezione = triple fault = reset della CPU.
        let idtr: [u16; 5] = [0; 5];
        core::arch::asm!("lidt [{}]", "int3", in(reg) &idtr, options(noreturn));
    }
}
