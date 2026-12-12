//! UART 16550 su COM1 (0x3F8): console di diagnostica.
//!
//! Molti PC moderni non hanno una porta seriale: la presenza viene verificata
//! all'avvio e tutte le attese sono limitate, così il sistema non si blocca.

use crate::arch::port::{inb, outb};

const COM1: u16 = 0x3f8;

pub struct Serial {
    base: u16,
}

impl Serial {
    pub fn probe() -> Option<Self> {
        let base = COM1;
        unsafe {
            // Registro "scratch": se non torna indietro quello che scriviamo, la UART non c'è.
            outb(base + 7, 0x5a);
            if inb(base + 7) != 0x5a {
                return None;
            }
            outb(base + 7, 0xa5);
            if inb(base + 7) != 0xa5 {
                return None;
            }
            outb(base + 1, 0x00); // niente interrupt
            outb(base + 3, 0x80); // DLAB
            outb(base, 0x01); // 115200 baud
            outb(base + 1, 0x00);
            outb(base + 3, 0x03); // 8N1
            outb(base + 2, 0xc7); // FIFO
            outb(base + 4, 0x0b); // DTR, RTS, OUT2
        }
        Some(Self { base })
    }

    fn write_byte(&mut self, b: u8) {
        unsafe {
            for _ in 0..100_000 {
                if inb(self.base + 5) & 0x20 != 0 {
                    break;
                }
                core::hint::spin_loop();
            }
            outb(self.base, b);
        }
    }

    pub fn write_str(&mut self, s: &str) {
        for b in s.bytes() {
            if b == b'\n' {
                self.write_byte(b'\r');
            }
            self.write_byte(b);
        }
    }
}
