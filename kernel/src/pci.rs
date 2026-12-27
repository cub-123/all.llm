//! Enumerazione PCI / PCI Express.
//!
//! Si usa lo spazio di configurazione ECAM (indicato dalla tabella ACPI MCFG);
//! se manca si ripiega sulle porte legacy 0xCF8/0xCFC. In questa fase la
//! scansione è in sola lettura: nessuna scrittura nello spazio di configurazione.

use crate::acpi::EcamRegion;
use crate::arch::port::{inl, outl};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // campi usati dai driver delle fasi successive
pub struct PciDevice {
    pub segment: u16,
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub class: u8,
    pub subclass: u8,
    pub prog_if: u8,
    pub revision: u8,
    pub subsys_vendor: u16,
    pub subsys_id: u16,
    /// BAR decodificati (indirizzo base, senza dimensione: misurarla richiede scritture).
    pub bars: [u64; 6],
    /// Bit i = 1 se il BAR i è uno spazio di porte di I/O.
    pub bar_io: u8,
}

enum Access {
    Ecam(Vec<EcamRegion>),
    Legacy,
}

pub struct Pci {
    access: Access,
}

impl Pci {
    pub fn new(ecam: &[EcamRegion]) -> Self {
        if ecam.is_empty() { Pci { access: Access::Legacy } } else { Pci { access: Access::Ecam(ecam.to_vec()) } }
    }

    pub fn ecam_regions(&self) -> &[EcamRegion] {
        match &self.access {
            Access::Ecam(r) => r,
            Access::Legacy => &[],
        }
    }

    pub fn uses_ecam(&self) -> bool {
        matches!(self.access, Access::Ecam(_))
    }

    pub fn read32(&self, seg: u16, bus: u8, dev: u8, func: u8, off: u16) -> u32 {
        match &self.access {
            Access::Ecam(regions) => {
                for r in regions {
                    if r.segment == seg && bus >= r.bus_start && bus <= r.bus_end {
                        let addr = r.base
                            + ((bus as u64) << 20)
                            + ((dev as u64) << 15)
                            + ((func as u64) << 12)
                            + (off as u64 & 0xffc);
                        return unsafe { core::ptr::read_volatile(addr as *const u32) };
                    }
                }
                0xffff_ffff
            }
            Access::Legacy => {
                if seg != 0 || off >= 256 {
                    return 0xffff_ffff;
                }
                let addr = 0x8000_0000u32
                    | ((bus as u32) << 16)
                    | ((dev as u32) << 11)
                    | ((func as u32) << 8)
                    | (off as u32 & 0xfc);
                unsafe {
                    outl(0xcf8, addr);
                    inl(0xcfc)
                }
            }
        }
    }

    pub fn write32(&self, seg: u16, bus: u8, dev: u8, func: u8, off: u16, value: u32) {
        match &self.access {
            Access::Ecam(regions) => {
                for r in regions {
                    if r.segment == seg && bus >= r.bus_start && bus <= r.bus_end {
                        let addr = r.base
                            + ((bus as u64) << 20)
                            + ((dev as u64) << 15)
                            + ((func as u64) << 12)
                            + (off as u64 & 0xffc);
                        unsafe { core::ptr::write_volatile(addr as *mut u32, value) };
                        return;
                    }
                }
            }
            Access::Legacy => {
                if seg != 0 || off >= 256 {
                    return;
                }
                let addr = 0x8000_0000u32
                    | ((bus as u32) << 16)
                    | ((dev as u32) << 11)
                    | ((func as u32) << 8)
                    | (off as u32 & 0xfc);
                unsafe {
                    outl(0xcf8, addr);
                    outl(0xcfc, value);
                }
            }
        }
    }

    /// Abilita la decodifica della memoria e il bus mastering (DMA) di un
    /// dispositivo, e ne disabilita gli interrupt INTx (lavoriamo a polling).
    pub fn enable_dma(&self, d: &PciDevice) -> u16 {
        let cmd_status = self.read32(d.segment, d.bus, d.dev, d.func, 0x04);
        let cmd = (cmd_status as u16) | (1 << 1) | (1 << 2) | (1 << 10);
        // Lo stato (16 bit alti) ha bit "scrivi 1 per azzerare": scriviamo 0 lì.
        self.write32(d.segment, d.bus, d.dev, d.func, 0x04, cmd as u32);
        self.read32(d.segment, d.bus, d.dev, d.func, 0x04) as u16
    }

    fn bus_ranges(&self) -> Vec<(u16, u8, u8)> {
        match &self.access {
            Access::Ecam(r) => r.iter().map(|r| (r.segment, r.bus_start, r.bus_end)).collect(),
            Access::Legacy => alloc::vec![(0, 0, 255)],
        }
    }

    pub fn enumerate(&self) -> Vec<PciDevice> {
        let mut out = Vec::new();
        for (seg, b0, b1) in self.bus_ranges() {
            for bus in b0..=b1 {
                for dev in 0..32u8 {
                    let id = self.read32(seg, bus, dev, 0, 0);
                    if id & 0xffff == 0xffff {
                        continue;
                    }
                    let header = (self.read32(seg, bus, dev, 0, 0x0c) >> 16) as u8;
                    let nfunc = if header & 0x80 != 0 { 8 } else { 1 };
                    for func in 0..nfunc {
                        let id = self.read32(seg, bus, dev, func, 0);
                        if id & 0xffff == 0xffff {
                            continue;
                        }
                        out.push(self.read_device(seg, bus, dev, func, id));
                    }
                }
            }
        }
        out
    }

    fn read_device(&self, seg: u16, bus: u8, dev: u8, func: u8, id: u32) -> PciDevice {
        let class_rev = self.read32(seg, bus, dev, func, 0x08);
        let header = (self.read32(seg, bus, dev, func, 0x0c) >> 16) as u8 & 0x7f;
        let mut d = PciDevice {
            segment: seg,
            bus,
            dev,
            func,
            vendor: id as u16,
            device: (id >> 16) as u16,
            class: (class_rev >> 24) as u8,
            subclass: (class_rev >> 16) as u8,
            prog_if: (class_rev >> 8) as u8,
            revision: class_rev as u8,
            subsys_vendor: 0,
            subsys_id: 0,
            bars: [0; 6],
            bar_io: 0,
        };
        if header == 0 {
            let ss = self.read32(seg, bus, dev, func, 0x2c);
            d.subsys_vendor = ss as u16;
            d.subsys_id = (ss >> 16) as u16;
            let mut i = 0;
            while i < 6 {
                let lo = self.read32(seg, bus, dev, func, 0x10 + i as u16 * 4);
                if lo & 1 == 1 {
                    d.bars[i] = (lo & !0x3) as u64; // porta di I/O
                    d.bar_io |= 1 << i;
                    i += 1;
                } else if (lo >> 1) & 3 == 2 && i < 5 {
                    let hi = self.read32(seg, bus, dev, func, 0x14 + i as u16 * 4);
                    d.bars[i] = ((hi as u64) << 32) | (lo & !0xf) as u64;
                    i += 2;
                } else {
                    d.bars[i] = (lo & !0xf) as u64;
                    i += 1;
                }
            }
        }
        d
    }
}

impl PciDevice {
    /// Indirizzo del primo BAR di memoria (non I/O).
    pub fn first_mem_bar(&self) -> Option<u64> {
        // Per i BAR a 64 bit la parte alta occupa lo slot successivo, che resta a zero.
        (0..6).find(|&i| self.bar_io & (1 << i) == 0 && self.bars[i] != 0).map(|i| self.bars[i])
    }
}

pub fn vendor_name(v: u16) -> &'static str {
    match v {
        0x10de => "NVIDIA",
        0x1002 => "AMD/ATI",
        0x1022 => "AMD",
        0x8086 => "Intel",
        0x10ec => "Realtek",
        0x144d => "Samsung",
        0x1af4 | 0x1b36 => "Red Hat (virtio/QEMU)",
        0x1234 => "QEMU",
        0x14e4 => "Broadcom",
        0x15b3 => "Mellanox/NVIDIA",
        0x1d0f => "Amazon",
        0x1b21 => "ASMedia",
        0x1c5c => "SK hynix",
        0x15b7 => "Sandisk/WD",
        0x1987 => "Phison",
        0x126f => "Silicon Motion",
        0x1cc1 => "ADATA",
        0x8087 => "Intel",
        0x1912 => "Renesas",
        0x1106 => "VIA",
        0x1d6a => "Aquantia/Marvell",
        0x1969 => "Qualcomm Atheros",
        0x168c => "Qualcomm Atheros",
        0x14c3 => "MediaTek",
        _ => "",
    }
}

pub fn class_name(c: u8, s: u8, p: u8) -> &'static str {
    match (c, s, p) {
        (0x01, 0x08, 0x02) => "controller NVMe",
        (0x01, 0x06, _) => "controller SATA",
        (0x01, 0x00, _) => "controller SCSI",
        (0x01, _, _) => "controller dischi",
        (0x02, 0x00, _) => "scheda di rete Ethernet",
        (0x02, 0x80, _) => "scheda di rete (Wi-Fi o altro)",
        (0x02, _, _) => "scheda di rete",
        (0x03, 0x00, _) => "scheda video (VGA)",
        (0x03, 0x02, _) => "acceleratore 3D / calcolo",
        (0x03, _, _) => "scheda video",
        (0x04, 0x03, _) => "audio HD",
        (0x04, _, _) => "multimedia",
        (0x05, _, _) => "memoria",
        (0x06, 0x00, _) => "host bridge",
        (0x06, 0x01, _) => "bridge ISA",
        (0x06, 0x04, _) => "bridge PCI",
        (0x06, _, _) => "bridge",
        (0x07, _, _) => "comunicazione",
        (0x08, _, _) => "periferica di sistema",
        (0x0c, 0x03, 0x30) => "USB xHCI",
        (0x0c, 0x03, 0x20) => "USB EHCI",
        (0x0c, 0x03, _) => "USB",
        (0x0c, 0x05, _) => "SMBus",
        (0x0c, _, _) => "bus seriale",
        (0x10, _, _) => "crittografia",
        (0x11, _, _) => "acquisizione segnali",
        (0x12, _, _) => "acceleratore di elaborazione",
        (0x13, _, _) => "strumentazione non essenziale",
        _ => "altro",
    }
}

/// Famiglia probabile di una GPU NVIDIA, dall'ID dispositivo.
pub fn nvidia_arch(device: u16) -> &'static str {
    match device {
        0x1e00..=0x1fff | 0x2180..=0x21ff => "Turing (RTX 20xx / GTX 16xx)",
        0x20b0..=0x20ff => "Ampere GA100",
        0x2320..=0x234f => "Hopper",
        0x2200..=0x25ff => "Ampere (RTX 30xx)",
        0x2680..=0x28ff => "Ada Lovelace (RTX 40xx)",
        0x2900..=0x2aff => "Blackwell datacenter",
        0x2b00..=0x2fff => "Blackwell (RTX 50xx)",
        0x1b00..=0x1dff | 0x15f0..=0x15ff => "Pascal/Volta",
        0x1340..=0x13ff | 0x1400..=0x143f | 0x17c0..=0x17ff => "Maxwell (GTX 900)",
        _ => "famiglia non riconosciuta",
    }
}

/// GPU NVIDIA di una famiglia governata dal driver di all.llm (con GSP-RM: da Turing in
/// poi), dall'ID dispositivo.
pub fn nvidia_supported(device: u16) -> bool {
    device >= 0x1e00
}

/// Famiglia probabile di una GPU AMD, dall'ID dispositivo.
pub fn amd_arch(device: u16) -> &'static str {
    match device {
        0x7310..=0x731f => "RDNA1 (Navi 10)",
        0x7340..=0x734f => "RDNA1 (Navi 14)",
        0x73a0..=0x73ff => "RDNA2 (Navi 21/22/23)",
        0x7420..=0x743f => "RDNA2 (Navi 24)",
        0x7440..=0x749f => "RDNA3 (Navi 31/32/33)",
        0x74a0..=0x74bf => "CDNA3 (Instinct MI300)",
        0x7500..=0x75ff => "RDNA4 (Navi 44/48)",
        0x738c | 0x7388 | 0x738e => "CDNA1 (Instinct MI100)",
        0x7408..=0x740f => "CDNA2 (Instinct MI200)",
        0x6860..=0x687f | 0x69a0..=0x69af | 0x66a0..=0x66af => "GCN5 (Vega)",
        0x67c0..=0x67ff | 0x6fdf | 0x6980..=0x699f => "GCN4 (Polaris)",
        _ => "famiglia non riconosciuta",
    }
}

/// Stato del supporto previsto in all.llm per un dispositivo.
pub fn support_note(d: &PciDevice) -> Option<&'static str> {
    match (d.vendor, d.device, d.class, d.subclass) {
        (0x10de, dev, 0x03, _) if nvidia_supported(dev) => Some("GPU NVIDIA: driver di all.llm (GSP-RM)"),
        (0x10de, _, 0x03, _) => Some("GPU NVIDIA: famiglia non supportata dal driver di all.llm (serve una RTX 20xx o più recente)"),
        (0x1002, _, 0x03, _) => Some("GPU AMD: driver previsto nella fase GPU"),
        (0x1af4, 0x1000 | 0x1041, _, _) => Some("rete virtio: driver previsto (fase 3)"),
        (0x8086, 0x100e | 0x100f | 0x10d3, _, _) => Some("rete Intel e1000/e1000e: driver attivo (console di rete)"),
        (0x8086, 0x153a | 0x15b8 | 0x15bc | 0x15f9 | 0x0d4f, _, _) => Some("rete Intel e1000e: driver previsto (fase 3)"),
        (0x8086, 0x1533 | 0x1539 | 0x157b | 0x15f2 | 0x15f3 | 0x125b | 0x125c | 0x125d, _, _) => {
            Some("rete Intel igb/igc: driver previsto (fase 3)")
        }
        (0x10ec, 0x8125 | 0x8126 | 0x8127 | 0x3000 | 0x5000, _, _) => Some("rete Realtek RTL8125: driver attivo (console di rete)"),
        (0x10ec, 0x8168 | 0x8161 | 0x8136, _, _) => Some("rete Realtek r8169: driver previsto (fase 3)"),
        (_, _, 0x01, 0x08) => Some("NVMe: driver previsto (archivio modelli)"),
        (_, _, 0x0c, 0x03) if d.prog_if == 0x30 => Some("xHCI: tastiera USB e chiavette previste"),
        _ => None,
    }
}
