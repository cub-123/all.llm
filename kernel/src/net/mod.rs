//! Rete: interfaccia comune dei driver, pacchetti e console di rete.

pub mod console;
pub mod frame;
pub mod http;
pub mod ntp;
pub mod catalogo;
pub mod certificati;
pub mod fetch;
pub mod stack;
pub mod tls;

use crate::drivers::{e1000, rtl8125};
use crate::pci::{Pci, PciDevice};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};
use spin::Mutex;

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
    /// Prepara e attiva la ricezione (anelli RX già allocati in `new`).
    fn enable_rx(&mut self);
    /// Se è arrivata una trama valida la passa a `f` (senza CRC) e restituisce true.
    fn recv(&mut self, f: &mut dyn FnMut(&[u8])) -> bool;
    /// Numero di descrittori dell'anello di ricezione.
    fn rx_ring(&self) -> usize;
}

/// Finestra TCP massima per i download: deve stare nell'anello di ricezione
/// della scheda (una trama per descrittore), altrimenti i pacchetti in
/// eccesso si perdono. Con Internet (20 ms di latenza) la velocità massima è
/// finestra / latenza: 4 MiB bastano per circa 200 MB/s.
pub fn rx_window(ring: usize) -> usize {
    (ring * 1460 * 3 / 4).clamp(64 * 1024, 4 << 20)
}

/// Finestra per i download con la scheda in uso (impostata all'avvio dello stack).
pub static RX_WINDOW: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(256 * 1024);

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

// ---------------------------------------------------------------------------
// Scheda di rete attiva e stack TCP/IP
// ---------------------------------------------------------------------------

pub struct Net {
    pub dev: Box<dyn NetDevice>,
    pub stack: Option<stack::Stack>,
}

/// La scheda in uso. Regola: chi tiene questo lock non stampa nulla (la
/// console di rete userebbe lo stesso lock); i messaggi si stampano dopo.
pub static NET: Mutex<Option<Net>> = Mutex::new(None);

/// Indirizzo IPv4 attuale (0 = nessuno), per la console di rete.
pub static IPV4: AtomicU32 = AtomicU32::new(0);

pub fn ipv4() -> Option<[u8; 4]> {
    let v = IPV4.load(Ordering::Relaxed);
    if v == 0 { None } else { Some(v.to_be_bytes()) }
}

pub fn install(dev: Box<dyn NetDevice>) {
    *NET.lock() = Some(Net { dev, stack: None });
}

/// Invia una trama già pronta. `None` se la scheda è occupata o assente.
pub fn send_raw(frame: &[u8]) -> Option<bool> {
    let mut g = NET.try_lock()?;
    Some(g.as_mut()?.dev.send(frame))
}

pub fn with_dev<R>(f: impl FnOnce(&mut dyn NetDevice) -> R) -> Option<R> {
    NET.lock().as_mut().map(|n| f(n.dev.as_mut()))
}

/// Avvia ricezione e stack TCP/IP (DHCP, server web). Dopo ExitBootServices.
pub fn start_stack() -> bool {
    let mut g = NET.lock();
    let Some(n) = g.as_mut() else { return false };
    n.dev.enable_rx();
    n.stack = Some(stack::Stack::new(n.dev.as_mut()));
    true
}

/// Fa avanzare la rete: da chiamare spesso. Stampa gli eventi dopo aver
/// rilasciato il lock.
pub fn poll() {
    let mut events: Vec<String> = Vec::new();
    {
        let Some(mut g) = NET.try_lock() else { return };
        let Some(Net { dev, stack: Some(st) }) = g.as_mut() else { return };
        st.poll(dev.as_mut(), &mut events);
    }
    for e in events {
        crate::kprintln!("{}", e);
    }
}

/// Mette in coda un lavoro del ciclo principale (per esempio il caricamento all'avvio).
pub fn push_job(a: http::Action) -> bool {
    let mut g = NET.lock();
    match g.as_mut().and_then(|n| n.stack.as_mut()) {
        Some(st) => {
            st.jobs.push(a);
            true
        }
        None => false,
    }
}

/// Prossimo lavoro pesante chiesto via rete (caricamento modello, chat).
pub fn take_job() -> Option<http::Action> {
    let mut g = NET.lock();
    let st = g.as_mut()?.stack.as_mut()?;
    if st.jobs.is_empty() { None } else { Some(st.jobs.remove(0)) }
}

/// Consegna la risposta di una richiesta rimandata.
pub fn respond(conn: usize, epoch: u64, resp: Vec<u8>) {
    if let Some(st) = NET.lock().as_mut().and_then(|n| n.stack.as_mut()) {
        st.respond(conn, epoch, resp);
    }
}

fn with_stack<R>(f: impl FnOnce(&mut stack::Stack) -> R) -> Option<R> {
    NET.lock().as_mut().and_then(|n| n.stack.as_mut()).map(f)
}

/// Risposta a flusso: inizio, dati, fine. `false` se il client se n'è andato.
pub fn stream_begin(conn: usize, epoch: u64, header: Vec<u8>) -> bool {
    with_stack(|s| s.stream_begin(conn, epoch, header)).unwrap_or(false)
}

pub fn stream_push(conn: usize, epoch: u64, data: &[u8]) -> bool {
    with_stack(|s| s.stream_push(conn, epoch, data)).unwrap_or(false)
}

pub fn stream_end(conn: usize, epoch: u64) {
    with_stack(|s| s.stream_end(conn, epoch));
}
