//! Driver Intel e1000 (82540EM) ed e1000e (82574L), solo trasmissione.
//!
//! Sono le schede emulate da QEMU: servono a provare la console di rete in
//! macchina virtuale e nella CI. Descrittori TX "legacy", a polling.

use super::mmio::{Mmio, wait_until};
use crate::arch::cpu;
use crate::net::{LinkState, NetDevice};
use crate::pci::{Pci, PciDevice};
use alloc::format;
use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

const CTRL: u32 = 0x0000;
const STATUS: u32 = 0x0008;
const EERD: u32 = 0x0014;
const IMC: u32 = 0x00d8;
const RCTL: u32 = 0x0100;
const TCTL: u32 = 0x0400;
const TIPG: u32 = 0x0410;
const TDBAL: u32 = 0x3800;
const TDBAH: u32 = 0x3804;
const TDLEN: u32 = 0x3808;
const TDH: u32 = 0x3810;
const TDT: u32 = 0x3818;
const RDBAL: u32 = 0x2800;
const RDBAH: u32 = 0x2804;
const RDLEN: u32 = 0x2808;
const RDH: u32 = 0x2810;
const RDT: u32 = 0x2818;
const MTA: u32 = 0x5200;
const RAL0: u32 = 0x5400;
const RAH0: u32 = 0x5404;

const CTRL_RST: u32 = 1 << 26;
const CTRL_SLU: u32 = 1 << 6;
const CTRL_ASDE: u32 = 1 << 5;
const CTRL_LRST: u32 = 1 << 3;
const CTRL_PHY_RST: u32 = 1 << 31;
const STATUS_LU: u32 = 1 << 1;
const TCTL_EN: u32 = 1 << 1;
const TCTL_PSP: u32 = 1 << 3;
const CMD_EOP: u8 = 0x01;
const CMD_IFCS: u8 = 0x02;
const CMD_RS: u8 = 0x08;
const STA_DD: u8 = 0x01;
const STA_EOP: u8 = 0x02;
const RCTL_EN: u32 = 1 << 1;
const RCTL_MPE: u32 = 1 << 4;
const RCTL_BAM: u32 = 1 << 15;
const RCTL_SECRC: u32 = 1 << 26;

const NTX: usize = 64; // TDLEN deve essere multiplo di 128 byte: 64 * 16 = 1024
const NRX: usize = 1024;
const BUF_SIZE: usize = 2048;

#[repr(C)]
struct TxDesc {
    addr: u64,
    length: u16,
    cso: u8,
    cmd: u8,
    status: u8,
    css: u8,
    special: u16,
}

#[repr(C)]
struct RxDesc {
    addr: u64,
    length: u16,
    checksum: u16,
    status: u8,
    errors: u8,
    special: u16,
}

pub struct E1000 {
    pci: Pci,
    dev: PciDevice,
    regs: Mmio,
    mac: [u8; 6],
    ring: *mut TxDesc,
    bufs: *mut u8,
    tail: usize,
    sent: u64,
    model: &'static str,
    rx_ring: *mut RxDesc,
    rx_bufs: *mut u8,
    rx_cur: usize,
    rx_enabled: bool,
}

unsafe impl Send for E1000 {}

pub fn supports(d: &PciDevice) -> bool {
    d.vendor == 0x8086 && matches!(d.device, 0x100e | 0x100f | 0x10d3)
}

impl E1000 {
    pub fn new(pci: &Pci, dev: &PciDevice) -> Result<Self, String> {
        let base = dev.first_mem_bar().ok_or("nessun BAR di memoria")?;
        let ring = crate::efi::alloc_dma(NTX * core::mem::size_of::<TxDesc>()).ok_or("memoria DMA esaurita")?;
        let bufs = crate::efi::alloc_dma(NTX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let rx_ring = crate::efi::alloc_dma(NRX * core::mem::size_of::<RxDesc>()).ok_or("memoria DMA esaurita")?;
        let rx_bufs = crate::efi::alloc_dma(NRX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let mut nic = E1000 {
            pci: Pci::new(pci.ecam_regions()),
            dev: *dev,
            regs: Mmio(base),
            mac: [0; 6],
            ring: ring as *mut TxDesc,
            bufs,
            tail: 0,
            sent: 0,
            model: if dev.device == 0x10d3 { "Intel 82574L (e1000e)" } else { "Intel 8254x (e1000)" },
            rx_ring: rx_ring as *mut RxDesc,
            rx_bufs,
            rx_cur: 0,
            rx_enabled: false,
        };
        nic.init()?;
        Ok(nic)
    }

    fn eeprom_word(&self, addr: u32) -> Option<u16> {
        self.regs.w32(EERD, 1 | (addr << 8));
        if wait_until(10_000, || self.regs.r32(EERD) & (1 << 4) != 0) {
            Some((self.regs.r32(EERD) >> 16) as u16)
        } else {
            None
        }
    }

    fn init(&mut self) -> Result<(), String> {
        let r = self.regs;
        self.pci.enable_dma(&self.dev);
        if r.r32(STATUS) == 0xffff_ffff {
            return Err(String::from("la scheda non risponde"));
        }
        r.w32(IMC, 0xffff_ffff);
        r.w32(CTRL, r.r32(CTRL) | CTRL_RST);
        cpu::delay_us(10_000);
        wait_until(50_000, || r.r32(CTRL) & CTRL_RST == 0);
        r.w32(IMC, 0xffff_ffff);
        r.w32(CTRL, (r.r32(CTRL) | CTRL_SLU | CTRL_ASDE) & !(CTRL_LRST | CTRL_PHY_RST));

        let ral = r.r32(RAL0);
        let rah = r.r32(RAH0);
        if rah & (1 << 31) != 0 {
            let b = ral.to_le_bytes();
            let h = rah.to_le_bytes();
            self.mac = [b[0], b[1], b[2], b[3], h[0], h[1]];
        } else {
            for i in 0..3 {
                let w = self.eeprom_word(i).ok_or("EEPROM illeggibile")?.to_le_bytes();
                self.mac[i as usize * 2] = w[0];
                self.mac[i as usize * 2 + 1] = w[1];
            }
        }

        for i in 0..NTX {
            unsafe {
                let d = self.ring.add(i);
                write_volatile(&raw mut (*d).addr, self.bufs.add(i * BUF_SIZE) as u64);
                write_volatile(&raw mut (*d).status, STA_DD); // libero
                write_volatile(&raw mut (*d).cmd, 0);
            }
        }
        let pa = self.ring as u64;
        r.w32(TDBAL, pa as u32);
        r.w32(TDBAH, (pa >> 32) as u32);
        r.w32(TDLEN, (NTX * 16) as u32);
        r.w32(TDH, 0);
        r.w32(TDT, 0);
        self.tail = 0;
        r.w32(RCTL, 0); // ricezione spenta finché non serve
        r.w32(TCTL, TCTL_EN | TCTL_PSP | (0x0f << 4) | (0x40 << 12));
        r.w32(TIPG, 0x0060_200a);
        if self.rx_enabled {
            self.setup_rx();
        }
        Ok(())
    }

    fn setup_rx(&mut self) {
        let r = self.regs;
        for i in 0..NRX {
            unsafe {
                let d = self.rx_ring.add(i);
                write_volatile(&raw mut (*d).addr, self.rx_bufs.add(i * BUF_SIZE) as u64);
                write_volatile(&raw mut (*d).status, 0);
            }
        }
        for i in 0..128 {
            r.w32(MTA + i * 4, 0);
        }
        let pa = self.rx_ring as u64;
        r.w32(RDBAL, pa as u32);
        r.w32(RDBAH, (pa >> 32) as u32);
        r.w32(RDLEN, (NRX * 16) as u32);
        r.w32(RDH, 0);
        r.w32(RDT, (NRX - 1) as u32);
        self.rx_cur = 0;
        // Buffer da 2048 byte (BSIZE = 0), broadcast e multicast, CRC rimosso.
        r.w32(RCTL, RCTL_EN | RCTL_BAM | RCTL_MPE | RCTL_SECRC);
    }
}

impl NetDevice for E1000 {
    fn name(&self) -> String {
        String::from(self.model)
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link(&mut self) -> LinkState {
        let s = self.regs.r32(STATUS);
        let speed = match (s >> 6) & 3 {
            0 => "10 Mbit/s",
            1 => "100 Mbit/s",
            _ => "1 Gbit/s",
        };
        LinkState { up: s & STATUS_LU != 0, speed }
    }

    fn send(&mut self, frame: &[u8]) -> bool {
        let i = self.tail;
        let d = unsafe { self.ring.add(i) };
        if !wait_until(50_000, || unsafe { read_volatile(&raw const (*d).status) } & STA_DD != 0) {
            return false;
        }
        let len = frame.len().min(BUF_SIZE).max(60);
        unsafe {
            let buf = self.bufs.add(i * BUF_SIZE);
            core::ptr::write_bytes(buf, 0, len);
            core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len().min(len));
            write_volatile(&raw mut (*d).length, len as u16);
            write_volatile(&raw mut (*d).status, 0);
            write_volatile(&raw mut (*d).cmd, CMD_EOP | CMD_IFCS | CMD_RS);
        }
        fence(Ordering::SeqCst);
        self.tail = (i + 1) % NTX;
        self.regs.w32(TDT, self.tail as u32);
        self.sent += 1;
        true
    }

    fn wait_tx_idle(&mut self, timeout_us: u64) -> bool {
        let r = self.regs;
        let tail = self.tail as u32;
        wait_until(timeout_us, || r.r32(TDH) == tail)
    }

    fn diagnostics(&self) -> String {
        format!("{}, MMIO {:#x}, STATUS {:#010x}", self.model, self.regs.0, self.regs.r32(STATUS))
    }

    fn enable_rx(&mut self) {
        self.rx_enabled = true;
        self.setup_rx();
    }

    fn rx_ring(&self) -> usize {
        NRX
    }

    fn recv(&mut self, f: &mut dyn FnMut(&[u8])) -> bool {
        if !self.rx_enabled {
            return false;
        }
        let i = self.rx_cur;
        let d = unsafe { self.rx_ring.add(i) };
        let status = unsafe { read_volatile(&raw const (*d).status) };
        if status & STA_DD == 0 {
            return false;
        }
        fence(Ordering::Acquire);
        let len = unsafe { read_volatile(&raw const (*d).length) } as usize;
        let errors = unsafe { read_volatile(&raw const (*d).errors) };
        if status & STA_EOP != 0 && errors == 0 && len > 0 && len <= BUF_SIZE {
            f(unsafe { core::slice::from_raw_parts(self.rx_bufs.add(i * BUF_SIZE), len) });
        }
        unsafe { write_volatile(&raw mut (*d).status, 0) };
        fence(Ordering::Release);
        self.regs.w32(RDT, i as u32);
        self.rx_cur = (i + 1) % NRX;
        true
    }

    fn stop_rx(&mut self) {
        let r = self.regs;
        r.w32(RCTL, r.r32(RCTL) & !RCTL_EN);
    }

    fn restart(&mut self) -> String {
        let r = self.regs;
        let before = format!(
            "STATUS {:#010x}, RCTL {:#010x}, RDH {} RDT {} (prossimo {}), TDH {} TDT {}",
            r.r32(STATUS),
            r.r32(RCTL),
            r.r32(RDH),
            r.r32(RDT),
            self.rx_cur,
            r.r32(TDH),
            r.r32(TDT)
        );
        match self.init() {
            Ok(()) => format!("prima: {}; scheda reinizializzata", before),
            Err(e) => format!("prima: {}; reinizializzazione fallita: {}", before, e),
        }
    }

    fn resume(&mut self) -> String {
        let cmd = self.pci.enable_dma(&self.dev);
        let idle = self.regs.r32(TDH) == self.tail as u32;
        if self.regs.r32(TCTL) & TCTL_EN != 0 && self.regs.r32(TDBAL) == self.ring as u32 && idle {
            format!("scheda pronta (comando PCI {:#06x})", cmd)
        } else {
            match self.init() {
                Ok(()) => String::from("scheda reinizializzata dopo l'uscita dal firmware"),
                Err(e) => format!("reinizializzazione fallita: {}", e),
            }
        }
    }
}
