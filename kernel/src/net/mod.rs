//! Rete: interfaccia comune dei driver, pacchetti e console di rete.

pub mod console;
pub mod frame;

use crate::drivers::{e1000, rtl8125};
use crate::pci::{Pci, PciDevice};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub struct LinkState {
    pub up: bool,
    pub speed: &'static str,
}

/// Una scheda di rete (per ora solo trasmissione, a polling).
pub trait NetDevice: Send {
    fn name(&self) -> String;
    fn mac(&self) -> [u8; 6];
    fn link(&mut self) -> LinkState;
    /// Accoda una trama Ethernet completa. `false` se la scheda è bloccata.
    fn send(&mut self, frame: &[u8]) -> bool;
    /// Attende che tutte le trame accodate siano state trasmesse.
    fn wait_tx_idle(&mut self, timeout_us: u64) -> bool;
    fn diagnostics(&self) -> String;
    /// Da chiamare dopo ExitBootServices.
    fn resume(&mut self) -> String;
}

pub fn mac_str(m: &[u8; 6]) -> String {
    format!("{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}", m[0], m[1], m[2], m[3], m[4], m[5])
}

pub fn supported(d: &PciDevice) -> bool {
    rtl8125::supports(d) || e1000::supports(d)
}

/// Esito dell'avvio di una scheda.
pub struct Probe {
    pub dev: PciDevice,
    pub result: Result<Box<dyn NetDevice>, String>,
    pub detached_from_firmware: bool,
}

/// Avvia le schede supportate, nell'ordine in cui compaiono sul bus.
/// Va chiamata prima di ExitBootServices (serve la memoria DMA del firmware).
pub fn probe_all(pci: &Pci, devices: &[PciDevice]) -> Vec<Probe> {
    let mut out = Vec::new();
    for d in devices.iter().filter(|d| supported(d)) {
        // Il driver di rete del firmware, se attivo, va staccato prima.
        let detached = crate::efi::disconnect_pci_device(d.segment, d.bus, d.dev, d.func);
        let result: Result<Box<dyn NetDevice>, String> = if rtl8125::supports(d) {
            rtl8125::Rtl8125::new(pci, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
        } else {
            e1000::E1000::new(pci, d).map(|n| Box::new(n) as Box<dyn NetDevice>)
        };
        out.push(Probe { dev: *d, result, detached_from_firmware: detached });
    }
    out
}
