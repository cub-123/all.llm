//! Driver Realtek RTL8125 (2,5 GbE) e famiglia (8125A/B/D, 8126, 8127).
//!
//! Per ora solo trasmissione, a polling: basta per la console di rete.
//! Registri e sequenza di avvio ricavati dalla documentazione del driver
//! Linux r8169 (usato solo come riferimento, il codice è scritto da zero).
//! La ricezione resta spenta: abilitarla senza un anello RX pronto farebbe
//! scrivere alla scheda in memoria a caso.

use super::mmio::{Mmio, wait_until};
use crate::arch::cpu;
use crate::net::{LinkState, NetDevice};
use crate::pci::{Pci, PciDevice};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

// Registri.
const MAC0: u32 = 0x00;
const MAR0: u32 = 0x08;
const RX_CONFIG: u32 = 0x44;
const RX_MAX_SIZE: u32 = 0xda;
const RX_DESC_LO: u32 = 0xe4;
const RX_DESC_HI: u32 = 0xe8;
const TX_DESC_LO: u32 = 0x20;
const TX_DESC_HI: u32 = 0x24;
const INT_CFG0_8125: u32 = 0x34;
const CHIP_CMD: u32 = 0x37;
const INTR_MASK_8125: u32 = 0x38;
const INTR_STATUS_8125: u32 = 0x3c;
const TX_CONFIG: u32 = 0x40;
const CFG9346: u32 = 0x50;
const PHY_STATUS: u32 = 0x6c;
const TX_POLL_8125: u32 = 0x90;
const OCPDR: u32 = 0xb0; // accesso ai registri interni del MAC (OCP)
const GPHY_OCP: u32 = 0xb8; // accesso ai registri del PHY (OCP)
const MCU: u32 = 0xd3;
const INTR_MITIGATE: u32 = 0xe2;
const MISC: u32 = 0xf0;
const MAC0_BKP: u32 = 0x19e0;
const RSS_CTRL_8125: u32 = 0x4500;
const Q_NUM_CTRL_8125: u32 = 0x4800;

// Bit.
const CMD_RESET: u8 = 0x10;
const CMD_TX_ENB: u8 = 0x04;
const CMD_RX_ENB: u8 = 0x08;
const CMD_STOP_REQ: u8 = 0x80;
const MCU_NOW_IS_OOB: u8 = 1 << 7;
const MCU_RXTX_EMPTY: u8 = (1 << 5) | (1 << 4);
const MCU_LINK_LIST_RDY: u8 = 1 << 1;
const MISC_RXDV_GATED: u32 = 1 << 19;
const OCP_FLAG: u32 = 0x8000_0000;
const LINK_STATUS: u16 = 0x02;

const DESC_OWN: u32 = 1 << 31;
const RING_END: u32 = 1 << 30;
const FIRST_FRAG: u32 = 1 << 29;
const LAST_FRAG: u32 = 1 << 28;

// Registri standard del PHY (MII) visti tramite OCP.
const PHY_OCP_BASE: u32 = 0xa400;
const MII_BMCR: u32 = 0;
const BMCR_ANENABLE: u16 = 1 << 12;
const BMCR_PDOWN: u16 = 1 << 11;
const BMCR_ANRESTART: u16 = 1 << 9;
const MII_ADVERTISE: u32 = 4;
const MII_CTRL1000: u32 = 9;
const ADV_10_100: u16 = 0x01e0; // 10 e 100 Mbit/s, half e full duplex
const ADV_PAUSE: u16 = 0x0c00;
const ADV_1000FULL: u16 = 0x0200;
/// Annuncio 2,5 Gbit/s (registro MDIO_AN_10GBT_CTRL, pagina 0xa5d).
const PHY_ADV_2500: u32 = 0xa5d4;
const ADV_2500FULL: u16 = 0x0080;

const NTX: usize = 64;
// Anello RX ampio: a 2,5 Gbit/s 256 pacchetti si riempiono in poco più di 1 ms.
const NRX: usize = 4096;
const BUF_SIZE: usize = 2048;
const RX_RES: u32 = 1 << 21; // errore in ricezione
// RxConfig: accetta broadcast, multicast e il proprio MAC; burst DMA massimo.
const RX_ACCEPT: u32 = 0x08 | 0x04 | 0x02;
const RX_DMA_BURST: u32 = 7 << 8;
const RX_FETCH_DFLT_8125: u32 = 8 << 27;
const RX_PAUSE_SLOT_ON: u32 = 1 << 11;

#[repr(C)]
struct TxDesc {
    opts1: u32,
    opts2: u32,
    addr: u64,
}

/// I descrittori RX hanno lo stesso formato di quelli TX.
type RxDesc = TxDesc;

pub struct Rtl8125 {
    pci: Pci,
    dev: PciDevice,
    regs: Mmio,
    xid: u16,
    chip: &'static str,
    mac: [u8; 6],
    ring: *mut TxDesc,
    bufs: *mut u8,
    cur: usize,
    sent: u64,
    rx_ring: *mut RxDesc,
    rx_bufs: *mut u8,
    rx_cur: usize,
    rx_enabled: bool,
    pub diag: String,
}

unsafe impl Send for Rtl8125 {}

pub fn supports(d: &PciDevice) -> bool {
    d.vendor == 0x10ec && matches!(d.device, 0x8125 | 0x8126 | 0x8127 | 0x3000 | 0x5000)
}

fn chip_name(xid: u16) -> &'static str {
    match xid {
        0x609 => "RTL8125A",
        0x641 => "RTL8125B",
        0x688 | 0x689 => "RTL8125D",
        0x68a => "RTL8125K",
        0x681 => "RTL8125BP",
        0x708 => "RTL8125CP",
        0x649 | 0x64a => "RTL8126A",
        0x6c9 => "RTL8127A",
        _ => "famiglia RTL8125 (versione non riconosciuta)",
    }
}

impl Rtl8125 {
    pub fn new(pci: &Pci, dev: &PciDevice) -> Result<Self, String> {
        let base = dev.first_mem_bar().ok_or("nessun BAR di memoria")?;
        let ring = crate::efi::alloc_dma(NTX * core::mem::size_of::<TxDesc>()).ok_or("memoria DMA esaurita")?;
        let bufs = crate::efi::alloc_dma(NTX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let rx_ring = crate::efi::alloc_dma(NRX * core::mem::size_of::<RxDesc>()).ok_or("memoria DMA esaurita")?;
        let rx_bufs = crate::efi::alloc_dma(NRX * BUF_SIZE).ok_or("memoria DMA esaurita")?;
        let mut nic = Rtl8125 {
            pci: Pci::new(pci.ecam_regions()),
            dev: *dev,
            regs: Mmio(base),
            xid: 0,
            chip: "",
            mac: [0; 6],
            ring: ring as *mut TxDesc,
            bufs,
            cur: 0,
            sent: 0,
            rx_ring: rx_ring as *mut RxDesc,
            rx_bufs,
            rx_cur: 0,
            rx_enabled: false,
            diag: String::new(),
        };
        nic.init()?;
        Ok(nic)
    }

    fn mac_ocp_read(&self, reg: u32) -> u16 {
        self.regs.w32(OCPDR, reg << 15);
        self.regs.r32(OCPDR) as u16
    }

    fn mac_ocp_write(&self, reg: u32, data: u16) {
        self.regs.w32(OCPDR, OCP_FLAG | (reg << 15) | data as u32);
    }

    fn mac_ocp_modify(&self, reg: u32, clear: u16, set: u16) {
        let v = self.mac_ocp_read(reg);
        self.mac_ocp_write(reg, (v & !clear) | set);
    }

    fn phy_read(&self, reg: u32) -> Option<u16> {
        self.phy_ocp_read(PHY_OCP_BASE + reg * 2)
    }

    fn phy_write(&self, reg: u32, data: u16) -> bool {
        self.phy_ocp_write(PHY_OCP_BASE + reg * 2, data)
    }

    fn phy_ocp_read(&self, ocp: u32) -> Option<u16> {
        self.regs.w32(GPHY_OCP, ocp << 15);
        if wait_until(2_000, || self.regs.r32(GPHY_OCP) & OCP_FLAG != 0) {
            Some(self.regs.r32(GPHY_OCP) as u16)
        } else {
            None
        }
    }

    fn phy_ocp_write(&self, ocp: u32, data: u16) -> bool {
        self.regs.w32(GPHY_OCP, OCP_FLAG | (ocp << 15) | data as u32);
        wait_until(2_000, || self.regs.r32(GPHY_OCP) & OCP_FLAG == 0)
    }

    fn is_8125a(&self) -> bool {
        self.xid == 0x609
    }

    fn init(&mut self) -> Result<(), String> {
        let r = self.regs;
        let cmd = self.pci.enable_dma(&self.dev);
        let txcfg = r.r32(TX_CONFIG);
        if txcfg == 0xffff_ffff {
            return Err(format!("la scheda non risponde (comando PCI {:#06x})", cmd));
        }
        self.xid = ((txcfg >> 20) & 0x7cf) as u16;
        self.chip = chip_name(self.xid);

        let mut mac = [0u8; 6];
        for (i, b) in mac.iter_mut().enumerate() {
            *b = r.r8(MAC0 + i as u32);
        }
        if !valid_mac(&mac) {
            for (i, b) in mac.iter_mut().enumerate() {
                *b = r.r8(MAC0_BKP + i as u32);
            }
        }
        // Indirizzo perso (succede sul portatile di prova dopo uno spegnimento forzato: anche
        // Linux allora ne inventa uno): indirizzo locale stabile, ricavato dall'identità della
        // scheda e della CPU, scritto nel chip dopo il reset (serve al filtro di ricezione).
        let local = !valid_mac(&mac);
        if local {
            mac = local_mac(&self.dev);
            crate::warn!(
                "Realtek {:02x}:{:02x}.{}: indirizzo MAC illeggibile, uso l'indirizzo locale {}",
                self.dev.bus,
                self.dev.dev,
                self.dev.func,
                crate::net::mac_str(&mac)
            );
        }
        self.mac = mac;

        // 1) Ferma ricezione e trasmissione in modo ordinato.
        r.w32(MISC, r.r32(MISC) | MISC_RXDV_GATED);
        cpu::delay_us(2_000);
        if !self.is_8125a() {
            r.w8(CHIP_CMD, r.r8(CHIP_CMD) | CMD_STOP_REQ);
        }
        let fifo_empty = wait_until(5_000, || r.r8(MCU) & MCU_RXTX_EMPTY == MCU_RXTX_EMPTY)
            && (self.is_8125a() || wait_until(5_000, || r.r16(INTR_MITIGATE) & 0x0103 == 0x0103));
        r.w8(CHIP_CMD, r.r8(CHIP_CMD) & !(CMD_TX_ENB | CMD_RX_ENB));
        cpu::delay_us(1_000);
        // 2) Esce dalla modalità "out of band" (gestione remota) e prepara le FIFO.
        r.w8(MCU, r.r8(MCU) & !MCU_NOW_IS_OOB);
        self.mac_ocp_modify(0xe8de, 1 << 14, 0);
        let ll1 = wait_until(5_000, || r.r8(MCU) & MCU_LINK_LIST_RDY != 0);
        self.mac_ocp_write(0xc0aa, 0x07d0);
        self.mac_ocp_write(0xc0a6, 0x0150);
        self.mac_ocp_write(0xc01e, 0x5555);
        let ll2 = wait_until(5_000, || r.r8(MCU) & MCU_LINK_LIST_RDY != 0);

        // 3) Reset del MAC.
        r.w8(CHIP_CMD, CMD_RESET);
        if !wait_until(20_000, || r.r8(CHIP_CMD) & CMD_RESET == 0) {
            return Err(String::from("il reset del chip non si completa"));
        }

        // 4) Configurazione: niente interrupt, una sola coda, descrittori classici.
        r.w32(INTR_MASK_8125, 0);
        r.w32(INTR_STATUS_8125, 0xffff_ffff);
        r.w8(INT_CFG0_8125, 0);
        r.w8(CFG9346, 0xc0); // sblocca i registri di configurazione
        if local {
            // Come rtl_rar_set di Linux: prima i due byte alti, poi i quattro bassi.
            r.w32(MAC0 + 4, mac[4] as u32 | (mac[5] as u32) << 8);
            let _ = r.r32(MAC0 + 4);
            r.w32(MAC0, u32::from_le_bytes([mac[0], mac[1], mac[2], mac[3]]));
            let _ = r.r32(MAC0);
        }
        r.w32(RSS_CTRL_8125, 0);
        r.w16(Q_NUM_CTRL_8125, 0);
        self.mac_ocp_modify(0xeb58, 0x0001, 0); // disattiva il nuovo formato dei descrittori TX
        self.setup_tx_ring();
        r.w8(CFG9346, 0x00);
        let _ = r.r8(CHIP_CMD);
        r.w8(CHIP_CMD, CMD_TX_ENB); // per ora solo trasmissione
        r.w32(TX_CONFIG, (7 << 8) | (3 << 24) | (1 << 7)); // burst DMA massimo, IFG minimo, FIFO automatica
        r.w32(MISC, r.r32(MISC) & !MISC_RXDV_GATED);
        if self.rx_enabled {
            self.setup_rx();
        }

        // 5) PHY. Velocità annunciate allo switch: sui PC il cui firmware non ha
        //    un driver per la scheda (vecchie schede madri) il PHY può non
        //    annunciare 1 e 2,5 Gbit/s e il collegamento resta a 100 Mbit/s.
        let mut phy_note = String::new();
        let mut renegotiate = false;
        let adv = [
            (PHY_OCP_BASE + MII_ADVERTISE * 2, ADV_10_100 | ADV_PAUSE),
            (PHY_OCP_BASE + MII_CTRL1000 * 2, ADV_1000FULL),
            (PHY_ADV_2500, ADV_2500FULL),
        ];
        let mut adv_note: Vec<String> = Vec::new();
        for (ocp, bits) in adv {
            if let Some(v) = self.phy_ocp_read(ocp) {
                adv_note.push(format!("{:#06x}", v));
                if v & bits != bits && self.phy_ocp_write(ocp, v | bits) {
                    renegotiate = true;
                }
            }
        }
        // Se è spento (Linux lo spegne allo shutdown) lo riaccende e rinegozia.
        let bmcr = self.phy_read(MII_BMCR);
        if let Some(b) = bmcr {
            if renegotiate || b & BMCR_PDOWN != 0 || r.r16(PHY_STATUS) & LINK_STATUS == 0 {
                let ok = self.phy_write(MII_BMCR, (b & !BMCR_PDOWN) | BMCR_ANENABLE | BMCR_ANRESTART);
                // Il collegamento vecchio cade subito dopo: si evita di leggerlo come ancora attivo.
                cpu::delay_us(300_000);
                phy_note = format!(
                    ", PHY {} ({})",
                    if renegotiate { "con velocità annunciate corrette, rinegoziazione" } else { "riacceso/rinegoziato" },
                    if ok { "ok" } else { "timeout" }
                );
            }
        }
        if !adv_note.is_empty() {
            phy_note.push_str(&format!(", annunci PHY {}", adv_note.join("/")));
        }

        self.diag = format!(
            "{} (XID {:#05x}), MMIO {:#x}, comando PCI {:#06x}, FIFO vuote {}, link-list {}/{}, BMCR {}{}",
            self.chip,
            self.xid,
            r.0,
            cmd,
            if fifo_empty { "sì" } else { "no" },
            if ll1 { "ok" } else { "timeout" },
            if ll2 { "ok" } else { "timeout" },
            bmcr.map(|b| format!("{:#06x}", b)).unwrap_or_else(|| String::from("illeggibile")),
            phy_note
        );
        Ok(())
    }

    fn setup_tx_ring(&mut self) {
        for i in 0..NTX {
            unsafe {
                let d = self.ring.add(i);
                write_volatile(&raw mut (*d).opts1, if i == NTX - 1 { RING_END } else { 0 });
                write_volatile(&raw mut (*d).opts2, 0);
                write_volatile(&raw mut (*d).addr, self.bufs.add(i * BUF_SIZE) as u64);
            }
        }
        self.cur = 0;
        let pa = self.ring as u64;
        self.regs.w32(TX_DESC_HI, (pa >> 32) as u32);
        self.regs.w32(TX_DESC_LO, pa as u32);
    }
}

impl Rtl8125 {
    /// Anello RX pronto e ricezione attivata. La ricezione si accende solo con
    /// un anello valido: altrimenti la scheda scriverebbe in memoria a caso.
    fn setup_rx(&mut self) {
        let r = self.regs;
        for i in 0..NRX {
            unsafe {
                let d = self.rx_ring.add(i);
                write_volatile(&raw mut (*d).addr, self.rx_bufs.add(i * BUF_SIZE) as u64);
                write_volatile(&raw mut (*d).opts2, 0);
                let end = if i == NRX - 1 { RING_END } else { 0 };
                write_volatile(&raw mut (*d).opts1, DESC_OWN | end | BUF_SIZE as u32);
            }
        }
        self.rx_cur = 0;
        fence(Ordering::SeqCst);
        let pa = self.rx_ring as u64;
        r.w8(CFG9346, 0xc0);
        r.w32(RX_DESC_HI, (pa >> 32) as u32);
        r.w32(RX_DESC_LO, pa as u32);
        r.w16(RX_MAX_SIZE, BUF_SIZE as u16);
        r.w32(MAR0, 0xffff_ffff); // tutti i gruppi multicast (mDNS, IPv6)
        r.w32(MAR0 + 4, 0xffff_ffff);
        r.w8(CFG9346, 0x00);
        let mut cfg = RX_FETCH_DFLT_8125 | RX_DMA_BURST | RX_ACCEPT;
        if !self.is_8125a() {
            cfg |= RX_PAUSE_SLOT_ON;
        }
        r.w32(RX_CONFIG, cfg);
        r.w8(CHIP_CMD, CMD_TX_ENB | CMD_RX_ENB);
    }
}

/// Indirizzo MAC "amministrato localmente" (bit 1 del primo byte), sempre uguale per la
/// stessa scheda nello stesso PC: hash FNV-1a di identità PCI, posizione e nome della CPU.
fn local_mac(d: &PciDevice) -> [u8; 6] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    for b in [d.vendor, d.device, d.subsys_vendor, d.subsys_id].iter().flat_map(|v| v.to_le_bytes()) {
        eat(b);
    }
    for b in [d.bus, d.dev, d.func] {
        eat(b);
    }
    for b in crate::arch::cpu::detect().brand.bytes() {
        eat(b);
    }
    let v = h.to_le_bytes();
    [(v[0] & 0xfc) | 0x02, v[1], v[2], v[3], v[4], v[5]]
}

fn valid_mac(m: &[u8; 6]) -> bool {
    m.iter().any(|&b| b != 0) && m.iter().any(|&b| b != 0xff) && m[0] & 1 == 0
}

impl NetDevice for Rtl8125 {
    fn name(&self) -> String {
        format!("Realtek {}", self.chip)
    }

    fn mac(&self) -> [u8; 6] {
        self.mac
    }

    fn link(&mut self) -> LinkState {
        let s = self.regs.r16(PHY_STATUS);
        let speed = if s & 0x0400 != 0 {
            "2,5 Gbit/s"
        } else if s & 0x10 != 0 {
            "1 Gbit/s"
        } else if s & 0x08 != 0 {
            "100 Mbit/s"
        } else if s & 0x04 != 0 {
            "10 Mbit/s"
        } else {
            "?"
        };
        LinkState { up: s & LINK_STATUS != 0, speed }
    }

    fn send(&mut self, frame: &[u8]) -> bool {
        let i = self.cur % NTX;
        let d = unsafe { self.ring.add(i) };
        // Il descrittore deve essere stato restituito dalla scheda.
        if !wait_until(50_000, || unsafe { read_volatile(&raw const (*d).opts1) } & DESC_OWN == 0) {
            return false;
        }
        let len = frame.len().min(BUF_SIZE).max(60);
        unsafe {
            let buf = self.bufs.add(i * BUF_SIZE);
            core::ptr::write_bytes(buf, 0, len);
            core::ptr::copy_nonoverlapping(frame.as_ptr(), buf, frame.len().min(len));
            write_volatile(&raw mut (*d).addr, buf as u64);
            write_volatile(&raw mut (*d).opts2, 0);
            fence(Ordering::SeqCst);
            let mut o = DESC_OWN | FIRST_FRAG | LAST_FRAG | len as u32;
            if i == NTX - 1 {
                o |= RING_END;
            }
            write_volatile(&raw mut (*d).opts1, o);
        }
        fence(Ordering::SeqCst);
        self.regs.w16(TX_POLL_8125, 1);
        self.cur += 1;
        self.sent += 1;
        true
    }

    fn wait_tx_idle(&mut self, timeout_us: u64) -> bool {
        let ring = self.ring;
        wait_until(timeout_us, || {
            (0..NTX).all(|i| unsafe { read_volatile(&raw const (*ring.add(i)).opts1) } & DESC_OWN == 0)
        })
    }

    fn diagnostics(&self) -> String {
        self.diag.clone()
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
        let status = unsafe { read_volatile(&raw const (*d).opts1) };
        if status & DESC_OWN != 0 {
            return false;
        }
        fence(Ordering::Acquire);
        let len = (status & 0x3fff) as usize;
        let whole = status & (FIRST_FRAG | LAST_FRAG) == FIRST_FRAG | LAST_FRAG;
        if status & RX_RES == 0 && whole && len > 4 && len <= BUF_SIZE {
            let data = unsafe { core::slice::from_raw_parts(self.rx_bufs.add(i * BUF_SIZE), len - 4) };
            f(data);
        }
        // Restituisce il descrittore alla scheda.
        unsafe {
            write_volatile(&raw mut (*d).opts2, 0);
            fence(Ordering::Release);
            let end = if i == NRX - 1 { RING_END } else { 0 };
            write_volatile(&raw mut (*d).opts1, DESC_OWN | end | BUF_SIZE as u32);
        }
        self.rx_cur = (i + 1) % NRX;
        true
    }

    fn stop_rx(&mut self) {
        self.regs.w8(CHIP_CMD, CMD_TX_ENB);
    }

    fn restart(&mut self) -> String {
        let r = self.regs;
        let ring = self.rx_ring;
        let own = (0..NRX).filter(|&i| unsafe { read_volatile(&raw const (*ring.add(i)).opts1) } & DESC_OWN != 0).count();
        let cur = unsafe { read_volatile(&raw const (*ring.add(self.rx_cur)).opts1) };
        let before = format!(
            "TX_CONFIG {:#010x}, interrupt {:#010x}, comando {:#04x}, RX_CONFIG {:#010x}, MCU {:#04x}, PHY {:#04x}, descrittori RX alla scheda {}/{} (prossimo {}: {:#010x})",
            r.r32(TX_CONFIG),
            r.r32(INTR_STATUS_8125),
            r.r8(CHIP_CMD),
            r.r32(RX_CONFIG),
            r.r8(MCU),
            r.r8(PHY_STATUS),
            own,
            NRX,
            self.rx_cur,
            cur
        );
        match self.init() {
            Ok(()) => format!("prima: {}; scheda reinizializzata", before),
            Err(e) => format!("prima: {}; reinizializzazione fallita: {}", before, e),
        }
    }

    fn resume(&mut self) -> String {
        // Dopo ExitBootServices il firmware può aver tolto il bus mastering
        // o resettato la scheda: si controlla e, se serve, si riparte da capo.
        let cmd = self.pci.enable_dma(&self.dev);
        let ring_ok = self.regs.r32(TX_DESC_LO) == self.ring as u32;
        let tx_on = self.regs.r8(CHIP_CMD) & CMD_TX_ENB != 0;
        // Descrittori rimasti alla scheda = trasmissioni mai completate (DMA bloccato).
        let ring = self.ring;
        let idle = (0..NTX).all(|i| unsafe { read_volatile(&raw const (*ring.add(i)).opts1) } & DESC_OWN == 0);
        if ring_ok && tx_on && idle {
            format!("scheda pronta (comando PCI {:#06x})", cmd)
        } else {
            match self.init() {
                Ok(()) => format!("scheda reinizializzata dopo l'uscita dal firmware (comando PCI {:#06x})", cmd),
                Err(e) => format!("reinizializzazione fallita: {}", e),
            }
        }
    }
}
