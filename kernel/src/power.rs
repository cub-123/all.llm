//! Riavvio e spegnimento della macchina.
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

/// Spegnimento ACPI (stato S5).
#[derive(Clone, Copy)]
pub struct AcpiSleep {
    pub pm1a: u16,
    pub pm1b: u16,
    pub smi_cmd: u16,
    pub acpi_enable: u8,
    pub slp_typ_a: u8,
    pub slp_typ_b: u8,
}

static ACPI_SLEEP: Once<AcpiSleep> = Once::new();

pub fn set_acpi_sleep(s: AcpiSleep) {
    ACPI_SLEEP.call_once(|| s);
}

pub fn can_shutdown() -> bool {
    ACPI_SLEEP.get().is_some()
}

/// Spegne il PC (ACPI S5). Se non riesce si ferma con un messaggio.
pub fn shutdown() -> ! {
    use crate::arch::port::{inw, outw};
    crate::vivo::end("spegnimento");
    unsafe {
        core::arch::asm!("cli", options(nomem, nostack));
        if let Some(s) = ACPI_SLEEP.get() {
            // Modalità ACPI: se il firmware non l'ha attivata (SCI_EN = 0) la si chiede allo SMI.
            if inw(s.pm1a) & 1 == 0 && s.smi_cmd != 0 && s.acpi_enable != 0 {
                outb(s.smi_cmd, s.acpi_enable);
                for _ in 0..300 {
                    if inw(s.pm1a) & 1 != 0 {
                        break;
                    }
                    cpu::delay_us(10_000);
                }
            }
            // SLP_TYP (bit 10-12) e SLP_EN (bit 13).
            let v = (inw(s.pm1a) & !(7 << 10)) | ((s.slp_typ_a as u16) << 10) | (1 << 13);
            outw(s.pm1a, v);
            if s.pm1b != 0 {
                let v = (inw(s.pm1b) & !(7 << 10)) | ((s.slp_typ_b as u16) << 10) | (1 << 13);
                outw(s.pm1b, v);
            }
            cpu::delay_us(3_000_000);
        }
    }
    crate::console::emergency(format_args!("\nSpegnimento non riuscito: spegni il PC con il pulsante di accensione.\n"));
    crate::arch::halt_forever()
}

pub fn reboot() -> ! {
    crate::vivo::end("riavvio");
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
