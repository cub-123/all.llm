//! Accesso ai registri dei dispositivi mappati in memoria (MMIO).

use core::ptr::{read_volatile, write_volatile};

#[derive(Clone, Copy)]
pub struct Mmio(pub u64);

impl Mmio {
    #[inline]
    pub fn r8(&self, off: u32) -> u8 {
        unsafe { read_volatile((self.0 + off as u64) as *const u8) }
    }
    #[inline]
    pub fn r16(&self, off: u32) -> u16 {
        unsafe { read_volatile((self.0 + off as u64) as *const u16) }
    }
    #[inline]
    pub fn r32(&self, off: u32) -> u32 {
        unsafe { read_volatile((self.0 + off as u64) as *const u32) }
    }
    #[inline]
    pub fn w8(&self, off: u32, v: u8) {
        unsafe { write_volatile((self.0 + off as u64) as *mut u8, v) }
    }
    #[inline]
    pub fn w16(&self, off: u32, v: u16) {
        unsafe { write_volatile((self.0 + off as u64) as *mut u16, v) }
    }
    #[inline]
    pub fn w32(&self, off: u32, v: u32) {
        unsafe { write_volatile((self.0 + off as u64) as *mut u32, v) }
    }
}

/// Attende che `cond` diventi vera, al massimo `timeout_us` microsecondi.
pub fn wait_until(timeout_us: u64, mut cond: impl FnMut() -> bool) -> bool {
    let start = crate::arch::cpu::rdtsc();
    loop {
        if cond() {
            return true;
        }
        if crate::arch::cpu::elapsed_us(start) >= timeout_us {
            return cond();
        }
        crate::arch::cpu::watchdog();
        core::hint::spin_loop();
    }
}
