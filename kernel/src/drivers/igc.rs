//! Driver Intel I225/I226 (famiglia "igc", Ethernet fino a 2,5 Gbit/s).
//!
//! Registri e sequenze ricavati dal driver Linux `igc` (riferimento, non copiato): reset
//! globale del MAC con il bus master fermato, indirizzo MAC caricato dalla NVM in RAL0/RAH0,
//! code 0 di ricezione e trasmissione con i descrittori "avanzati" da 16 byte, a polling
//! (niente interrupt), PHY interno che negozia da solo dopo il reset (si controlla solo che
//! non sia spento). Una trama per descrittore: buffer da 2 KiB, niente trame lunghe.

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
const EECD: u32 = 0x0010;
const MDIC: u32 = 0x0020;
const PHPM: u32 = 0x0e14;
const RCTL: u32 = 0x0100;
const TCTL: u32 = 0x0400;
const ICR: u32 = 0x1500;
const IMC: u32 = 0x150c;
const MTA: u32 = 0x5200;
const RAL0: u32 = 0x5400;
const RAH0: u32 = 0x5404;
const SWSM: u32 = 0x5b50;
const SW_FW_SYNC: u32 = 0x5b5c;
const RDBAL: u32 = 0xc000;
const RDBAH: u32 = 0xc004;
const RDLEN: u32 = 0xc008;
const SRRCTL: u32 = 0xc00c;
const RDH: u32 = 0xc010;
const RDT: u32 = 0xc018;
const RXDCTL: u32 = 0xc028;
const TDBAL: u32 = 0xe000;
const TDBAH: u32 = 0xe004;
const TDLEN: u32 = 0xe008;
const TDH: u32 = 0xe010;
const TDT: u32 = 0xe018;
const TXDCTL: u32 = 0xe028;
// Contatori (si azzerano alla lettura).
const CRCERRS: u32 = 0x4000;
const MPC: u32 = 0x4010;
const GPRC: u32 = 0x4074;
const GPTC: u32 = 0x4080;
const RNBC: u32 = 0x40a0;

const CTRL_GIO_MASTER_DISABLE: u32 = 1 << 2;
const CTRL_SLU: u32 = 1 << 6;
const CTRL_FRCSPD: u32 = 1 << 11;
const CTRL_FRCDPX: u32 = 1 << 12;
const CTRL_RST: u32 = 1 << 26;
const CTRL_PHY_RST: u32 = 1 << 31;
const PHPM_RST_COMP: u32 = 1 << 8;
const STATUS_LU: u32 = 1 << 1;
const STATUS_GIO_MASTER_ENABLE: u32 = 1 << 19;
const STATUS_SPEED_2500: u32 = 1 << 22;
const EECD_AUTO_RD: u32 = 1 << 9;
const RAH_AV: u32 = 1 << 31;
const RCTL_EN: u32 = 1 << 1;
const RCTL_MPE: u32 = 1 << 4;
const RCTL_BAM: u32 = 1 << 15;
const RCTL_SECRC: u32 = 1 << 26;
const TCTL_EN: u32 = 1 << 1;
const TCTL_PSP: u32 = 1 << 3;
const TCTL_RTLC: u32 = 1 << 24;
const QUEUE_ENABLE: u32 = 1 << 25;
const SRRCTL_ONEBUF: u32 = 1 << 25;
const SWSM_SMBI: u32 = 1 << 0;
const SWSM_SWESMBI: u32 = 1 << 1;
const SWFW_PHY0: u32 = 1 << 1;
const MDIC_READ: u32 = 1 << 27;
const MDIC_WRITE: u32 = 1 << 26;
const MDIC_READY: u32 = 1 << 28;
const MDIC_ERROR: u32 = 1 << 30;
const PHY_ADDR: u32 = 1;
const BMCR_POWER_DOWN: u16 = 1 << 11;
const BMCR_AN_ENABLE: u16 = 1 << 12;
const BMCR_AN_RESTART: u16 = 1 << 9;

// Descrittore di trasmissione avanzato: tipo "dati", fine trama, CRC, stato.
const TXD_DTYP_DATA: u32 = 0x0030_0000;
const TXD_EOP: u32 = 1 << 24;
const TXD_IFCS: u32 = 1 << 25;
const TXD_RS: u32 = 1 << 27;
const TXD_DEXT: u32 = 1 << 29;
const TXD_PAYLEN_SHIFT: u32 = 14;
const TXD_STAT_DD: u32 = 1;
const RXD_STAT_DD: u32 = 1;
const RXD_STAT_EOP: u32 = 1 << 1;
const RXD_ERR_RXE: u32 = 1 << 31;

const NTX: usize = 256;
const NRX: usize = 4096;
const BUF_SIZE: usize = 2048;

/// Descrittore da 16 byte: in lettura (alla scheda) indirizzo + secondo campo; in
/// scrittura (dalla scheda) stato e lunghezza nella seconda metà.
#[repr(C)]
struct Desc {
    lo: u64,
    hi: u64,
}

pub struct Igc {
    pci: Pci,
    dev: PciDevice,
    regs: Mmio,
    mac: [u8; 6],
    tx: *mut Desc,
    tx_bufs: *mut u8,
    tail: usize,
    rx: *mut Desc,
    rx_bufs: *mut u8,
    rx_cur: usize,
    rx_enabled: bool,
    model: &'static str,
    /// Note dell'ultima inizializzazione (per il registro).
    note: String,
}

unsafe impl Send for Igc {}

pub fn supports(d: &PciDevice) -> bool {
    d.vendor == 0x8086
        && matches!(
            d.device,
            0x15f2 | 0x15f3 | 0x15f8 | 0x15f7 | 0x3100 | 0x3101 | 0x3102 | 0x5502 | 0x5503 | 0x0d9f | 0x125b | 0x125c | 0x125d | 0x125e
        )
}

fn model_of(device: u16) -> &'static str {
    match device {
        0x15f2 => "Intel I225-LM",
        0x15f3 => "Intel I225-V",
        0x15f8 => "Intel I225-I",
        0x15f7 => "Intel I220-V",
        0x3100 | 0x3101 => "Intel I225-K",
        0x0d9f => "Intel I225-IT",
        0x125b => "Intel I226-LM",
        0x125c => "Intel I226-V",
        0x125d => "Intel I226-IT",
        0x125e => "Intel I221-V",
        0x3102 => "Intel I226-K",
        _ => "Intel I225/I226",
    }
}

impl Igc {
    pub fn new(pci: &Pci, dev: &PciDevice) -> Result<Self, String> {
        let base = dev.first_mem_bar().ok_or("nessun BAR di memoria")?;
        let tx = crate::efi::alloc_dma(NTX * 16).ok_or("memoria DMA esaurita")?;
        let tx_bufs = crate::efi::alloc_dma(NTX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let rx = crate::efi::alloc_dma(NRX * 16).ok_or("memoria DMA esaurita")?;
        let rx_bufs = crate::efi::alloc_dma(NRX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let mut nic = Igc {
            pci: Pci::new(pci.ecam_regions()),
            dev: *dev,
            regs: Mmio(base),
            mac: [0; 6],
            tx: tx as *mut Desc,
            tx_bufs,
            tail: 0,
            rx: rx as *mut Desc,
            rx_bufs,
            rx_cur: 0,
            rx_enabled: false,
            model: model_of(dev.device),
            note: String::new(),
        };
        nic.init()?;
        Ok(nic)
    }

    /// Semaforo software/firmware per il PHY (SWSM + SW_FW_SYNC), come il driver Linux.
    fn acquire_phy(&self) -> bool {
        let r = self.regs;
        // 1) bit del driver (SMBI), 2) bit del firmware (SWESMBI), 3) risorsa PHY0.
        if !wait_until(10_000, || r.r32(SWSM) & SWSM_SMBI == 0) {
            return false;
        }
        r.w32(SWSM, r.r32(SWSM) | SWSM_SWESMBI);
        if !wait_until(10_000, || r.r32(SWSM) & SWSM_SWESMBI != 0) {
            return false;
        }
        let ok = wait_until(20_000, || {
            let s = r.r32(SW_FW_SYNC);
            if s & (SWFW_PHY0 | (SWFW_PHY0 << 16)) == 0 {
                r.w32(SW_FW_SYNC, s | SWFW_PHY0);
                true
            } else {
                false
            }
        });
        r.w32(SWSM, r.r32(SWSM) & !(SWSM_SMBI | SWSM_SWESMBI));
        ok
    }

    fn release_phy(&self) {
        let r = self.regs;
        if wait_until(10_000, || r.r32(SWSM) & SWSM_SMBI == 0) {
            r.w32(SWSM, r.r32(SWSM) | SWSM_SWESMBI);
            wait_until(10_000, || r.r32(SWSM) & SWSM_SWESMBI != 0);
        }
        r.w32(SW_FW_SYNC, r.r32(SW_FW_SYNC) & !SWFW_PHY0);
        r.w32(SWSM, r.r32(SWSM) & !(SWSM_SMBI | SWSM_SWESMBI));
    }

    fn mdic(&self, cmd: u32) -> Option<u16> {
        let r = self.regs;
        r.w32(MDIC, cmd);
        if !wait_until(10_000, || r.r32(MDIC) & MDIC_READY != 0) {
            return None;
        }
        let v = r.r32(MDIC);
        if v & MDIC_ERROR != 0 { None } else { Some(v as u16) }
    }

    fn phy_read(&self, reg: u32) -> Option<u16> {
        if !self.acquire_phy() {
            return None;
        }
        let v = self.mdic((reg << 16) | (PHY_ADDR << 21) | MDIC_READ);
        self.release_phy();
        v
    }

    fn phy_write(&self, reg: u32, val: u16) -> bool {
        if !self.acquire_phy() {
            return false;
        }
        let ok = self.mdic(val as u32 | (reg << 16) | (PHY_ADDR << 21) | MDIC_WRITE).is_some();
        self.release_phy();
        ok
    }

    /// Reset del PHY interno (come `igc_phy_hw_reset` di Linux): impulso di CTRL.PHY_RST e
    /// attesa del bit "reset completato" in PHPM. Toglie anche le impostazioni lasciate dal
    /// driver del firmware (pagina dei registri, spegnimento).
    fn phy_reset(&self) -> bool {
        if !self.acquire_phy() {
            return false;
        }
        let r = self.regs;
        let ctrl = r.r32(CTRL);
        r.w32(CTRL, ctrl | CTRL_PHY_RST);
        let _ = r.r32(STATUS);
        cpu::delay_us(100);
        r.w32(CTRL, ctrl);
        let _ = r.r32(STATUS);
        cpu::delay_us(150);
        let ok = wait_until(10_000, || r.r32(PHPM) & PHPM_RST_COMP != 0);
        cpu::delay_us(150);
        self.release_phy();
        ok
    }

    fn init(&mut self) -> Result<(), String> {
        let r = self.regs;
        self.pci.enable_dma(&self.dev);
        let status_before = r.r32(STATUS);
        if status_before == 0xffff_ffff {
            return Err(String::from("la scheda non risponde"));
        }
        let mut notes: alloc::vec::Vec<String> = alloc::vec::Vec::new();
        notes.push(format!("STATUS prima del reset {:#010x}, PHPM {:#010x}", status_before, r.r32(PHPM)));
        // Reset del MAC: prima si ferma il bus master (una transazione PCIe a metà bloccherebbe
        // il bus), poi interrupt, ricezione e trasmissione spenti.
        r.w32(CTRL, r.r32(CTRL) | CTRL_GIO_MASTER_DISABLE);
        if !wait_until(80_000, || r.r32(STATUS) & STATUS_GIO_MASTER_ENABLE == 0) {
            notes.push(String::from("bus master non fermato entro 80 ms"));
        }
        r.w32(IMC, 0xffff_ffff);
        r.w32(RCTL, 0);
        r.w32(TCTL, TCTL_PSP);
        let _ = r.r32(STATUS);
        cpu::delay_us(10_000);
        r.w32(CTRL, r.r32(CTRL) | CTRL_RST);
        cpu::delay_us(1_000);
        if !wait_until(100_000, || r.r32(EECD) & EECD_AUTO_RD != 0) {
            notes.push(String::from("lettura automatica della NVM non finita"));
        }
        r.w32(IMC, 0xffff_ffff);
        let _ = r.r32(ICR);

        // Indirizzo MAC: lo carica la NVM in RAL0/RAH0 durante il reset.
        let (ral, rah) = (r.r32(RAL0), r.r32(RAH0));
        if rah & RAH_AV == 0 {
            return Err(format!("indirizzo MAC non caricato dalla NVM (RAH0 {:#x})", rah));
        }
        let (a, b) = (ral.to_le_bytes(), rah.to_le_bytes());
        self.mac = [a[0], a[1], a[2], a[3], b[0], b[1]];

        // PHY: reset, acceso (il driver del firmware può averlo spento fermandosi) e
        // negoziazione ripartita con gli annunci predefiniti (fino a 2,5 Gbit/s).
        // Il bit "reset completato" di PHPM sulla I225-V provata non compare, ma il PHY
        // riparte lo stesso (anche Linux lo segnala solo nei messaggi di debug).
        let _ = self.phy_reset();
        match self.phy_read(0) {
            Some(bmcr) => {
                let want = (bmcr & !BMCR_POWER_DOWN) | BMCR_AN_ENABLE | BMCR_AN_RESTART;
                if !self.phy_write(0, want) {
                    notes.push(format!("BMCR {:#06x} non scritto", bmcr));
                } else if bmcr & BMCR_POWER_DOWN != 0 {
                    notes.push(String::from("PHY riacceso"));
                }
            }
            None => notes.push(String::from("PHY non leggibile")),
        }
        // Collegamento: velocità e duplex dalla negoziazione del PHY.
        r.w32(CTRL, (r.r32(CTRL) | CTRL_SLU) & !(CTRL_FRCSPD | CTRL_FRCDPX | CTRL_GIO_MASTER_DISABLE));

        // Trasmissione: coda 0.
        for i in 0..NTX {
            unsafe {
                let d = self.tx.add(i);
                write_volatile(&raw mut (*d).lo, self.tx_bufs.add(i * BUF_SIZE) as u64);
                // Libero: stato "fatto" nella seconda parola.
                write_volatile(&raw mut (*d).hi, (TXD_STAT_DD as u64) << 32);
            }
        }
        r.w32(TXDCTL, 0);
        let pa = self.tx as u64;
        r.w32(TDLEN, (NTX * 16) as u32);
        r.w32(TDBAL, pa as u32);
        r.w32(TDBAH, (pa >> 32) as u32);
        r.w32(TDH, 0);
        r.w32(TDT, 0);
        self.tail = 0;
        // Prefetch 8 e host 1 come Linux, ma write-back 0: lo stato di ogni descrittore si
        // scrive subito (Linux usa 16 e conta sugli interrupt per svuotare i gruppi).
        r.w32(TXDCTL, 8 | (1 << 8) | QUEUE_ENABLE);
        r.w32(TCTL, TCTL_EN | TCTL_PSP | TCTL_RTLC | (15 << 4));
        if self.rx_enabled {
            self.setup_rx();
        }
        self.note = notes.join("; ");
        Ok(())
    }

    fn setup_rx(&mut self) {
        let r = self.regs;
        r.w32(RCTL, 0);
        r.w32(RXDCTL, 0);
        for i in 0..NRX {
            self.give_rx(i);
        }
        for i in 0..128 {
            r.w32(MTA + i * 4, 0);
        }
        let pa = self.rx as u64;
        r.w32(RDBAL, pa as u32);
        r.w32(RDBAH, (pa >> 32) as u32);
        r.w32(RDLEN, (NRX * 16) as u32);
        r.w32(RDH, 0);
        r.w32(RDT, 0);
        // Buffer da 2 KiB, un buffer per trama (descrittori avanzati).
        r.w32(SRRCTL, (BUF_SIZE / 1024) as u32 | SRRCTL_ONEBUF);
        // Write-back 0 anche qui: senza interrupt una trama da sola non deve aspettare le altre.
        r.w32(RXDCTL, 8 | (8 << 8) | QUEUE_ENABLE);
        wait_until(10_000, || r.r32(RXDCTL) & QUEUE_ENABLE != 0);
        r.w32(RDT, (NRX - 1) as u32);
        self.rx_cur = 0;
        // Broadcast, CRC tolto; il filtro tiene il proprio MAC (RAL0) e i broadcast.
        // Anche tutto il multicast (mDNS: 224.0.0.251).
        r.w32(RCTL, RCTL_EN | RCTL_BAM | RCTL_MPE | RCTL_SECRC);
    }

    /// Restituisce il descrittore `i` alla scheda (indirizzo del buffer, stato azzerato).
    fn give_rx(&mut self, i: usize) {
        unsafe {
            let d = self.rx.add(i);
            write_volatile(&raw mut (*d).lo, self.rx_bufs.add(i * BUF_SIZE) as u64);
            write_volatile(&raw mut (*d).hi, 0);
        }
    }

    /// Contatori della scheda (si azzerano alla lettura): ricevute, trasmesse, perse, errori CRC.
    pub fn counters(&self) -> (u32, u32, u32, u32, u32) {
        let r = self.regs;
        (r.r32(GPRC), r.r32(GPTC), r.r32(MPC), r.r32(RNBC), r.r32(CRCERRS))
    }
}

impl NetDevice for Igc {
    fn name(&self) -> String {
        String::from(self.model)
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link(&mut self) -> LinkState {
        let s = self.regs.r32(STATUS);
        let speed = if s & STATUS_SPEED_2500 != 0 {
            "2,5 Gbit/s"
        } else {
            match (s >> 6) & 3 {
                0 => "10 Mbit/s",
                1 => "100 Mbit/s",
                _ => "1 Gbit/s",
            }
        };
        LinkState { up: s & STATUS_LU != 0, speed }
    }

    fn send(&mut self, frame: &[u8]) -> bool {
        let i = self.tail;
        let d = unsafe { self.tx.add(i) };
        // Il descrittore è libero quando la scheda ha scritto "fatto".
        if !wait_until(50_000, || (unsafe { read_volatile(&raw const (*d).hi) } >> 32) as u32 & TXD_STAT_DD != 0) {
            return false;
        }
        let len = frame.len().min(BUF_SIZE).max(60);
        unsafe {
            let buf = self.tx_bufs.add(i * BUF_SIZE);
            core::ptr::write_bytes(buf, 0, len);
            core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len().min(len));
            write_volatile(&raw mut (*d).lo, buf as u64);
            let cmd = TXD_DTYP_DATA | TXD_DEXT | TXD_EOP | TXD_IFCS | TXD_RS | len as u32;
            let olinfo = (len as u32) << TXD_PAYLEN_SHIFT;
            write_volatile(&raw mut (*d).hi, cmd as u64 | ((olinfo as u64) << 32));
        }
        fence(Ordering::SeqCst);
        self.tail = (i + 1) % NTX;
        self.regs.w32(TDT, self.tail as u32);
        true
    }

    fn wait_tx_idle(&mut self, timeout_us: u64) -> bool {
        let r = self.regs;
        let tail = self.tail as u32;
        wait_until(timeout_us, || r.r32(TDH) == tail)
    }

    fn diagnostics(&self) -> String {
        let r = self.regs;
        let reg = |n: u32| self.phy_read(n).map(|v| format!("{:#06x}", v)).unwrap_or_else(|| String::from("?"));
        let bmcr = format!("{}, BMSR {} (stato del collegamento del PHY), PHPM {:#010x}", reg(0), reg(1), r.r32(PHPM));
        let (rx, tx, missed, nobuf, crc) = self.counters();
        format!(
            "{} (ID {:04x}), MMIO {:#x}, STATUS {:#010x}, CTRL {:#010x}, BMCR del PHY {}; dalla lettura precedente: \
             ricevute {}, trasmesse {}, perse {}, senza descrittori {}, errori CRC {}{}",
            self.model,
            self.dev.device,
            r.0,
            r.r32(STATUS),
            r.r32(CTRL),
            bmcr,
            rx,
            tx,
            missed,
            nobuf,
            crc,
            if self.note.is_empty() { String::new() } else { format!("; {}", self.note) }
        )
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
        let d = unsafe { self.rx.add(i) };
        let hi = unsafe { read_volatile(&raw const (*d).hi) };
        let status = hi as u32;
        if status & RXD_STAT_DD == 0 {
            return false;
        }
        fence(Ordering::Acquire);
        let len = ((hi >> 32) & 0xffff) as usize;
        if status & RXD_STAT_EOP != 0 && status & RXD_ERR_RXE == 0 && len > 0 && len <= BUF_SIZE {
            f(unsafe { core::slice::from_raw_parts(self.rx_bufs.add(i * BUF_SIZE), len) });
        }
        self.give_rx(i);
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
        let r = self.regs;
        let idle = r.r32(TDH) == self.tail as u32;
        if r.r32(TCTL) & TCTL_EN != 0 && r.r32(TDBAL) == self.tx as u32 && r.r32(TXDCTL) & QUEUE_ENABLE != 0 && idle {
            format!("scheda pronta (comando PCI {:#06x})", cmd)
        } else {
            match self.init() {
                Ok(()) => format!("scheda reinizializzata dopo l'uscita dal firmware (comando PCI {:#06x})", cmd),
                Err(e) => format!("reinizializzazione fallita: {}", e),
            }
        }
    }
}
