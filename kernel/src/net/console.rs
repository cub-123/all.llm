//! Console di rete: copia ogni riga del registro in pacchetti UDP broadcast
//! (porta 6666), così il PC di sviluppo vede anche cosa succede dopo
//! l'uscita dal firmware. Per riceverla: `tools/console-rete.py`.

use super::frame::{self, UdpEndpoint};
use alloc::vec::Vec;

pub const PORT: u16 = 6666;
const MAX_PAYLOAD: usize = 1400;

pub struct NetConsole {
    src: UdpEndpoint,
    dst: UdpEndpoint,
    buf: Vec<u8>,
    ip_id: u16,
    failures: u32,
    pub enabled: bool,
}

impl NetConsole {
    pub fn new(mac: [u8; 6]) -> Self {
        NetConsole {
            src: UdpEndpoint { mac, ip: frame::link_local_ip(&mac), port: PORT },
            dst: UdpEndpoint { mac: frame::BROADCAST_MAC, ip: frame::BROADCAST_IP, port: PORT },
            buf: Vec::with_capacity(4096),
            ip_id: 0,
            failures: 0,
            enabled: true,
        }
    }

    pub fn source_ip(&self) -> [u8; 4] {
        super::ipv4().unwrap_or(self.src.ip)
    }

    /// Aggiunge testo; i pacchetti partono con `flush`. Con l'accesso configurato la console
    /// di rete tace: il broadcast UDP arriva a chiunque sulla rete locale (il registro resta
    /// all'amministratore in `/api/registro`).
    pub fn push(&mut self, s: &str) {
        if self.enabled && crate::accessi::configured() {
            self.enabled = false;
            self.buf.clear();
        }
        if self.enabled {
            self.buf.extend_from_slice(s.as_bytes());
            if self.buf.len() >= 16 * 1024 {
                self.flush();
            }
        }
    }

    pub fn flush(&mut self) {
        if !self.enabled || self.buf.is_empty() {
            if !self.enabled {
                self.buf.clear();
            }
            return;
        }
        // Con DHCP usiamo l'indirizzo vero come mittente.
        if let Some(ip) = super::ipv4() {
            self.src.ip = ip;
        }
        let data = core::mem::take(&mut self.buf);
        let mut start = 0;
        while start < data.len() {
            // Taglia su un confine di carattere UTF-8.
            let mut end = (start + MAX_PAYLOAD).min(data.len());
            while end < data.len() && end > start && data[end] & 0xc0 == 0x80 {
                end -= 1;
            }
            let pkt = frame::udp(&self.src, &self.dst, self.ip_id, &data[start..end]);
            match super::send_raw(&pkt) {
                Some(true) => {
                    self.failures = 0;
                    self.ip_id = self.ip_id.wrapping_add(1);
                }
                Some(false) => {
                    self.failures += 1;
                    if self.failures >= 3 {
                        // Scheda bloccata: meglio smettere che rallentare tutto il sistema.
                        self.enabled = false;
                        break;
                    }
                }
                None => {
                    // Scheda occupata dallo stack TCP/IP: si riprova alla prossima stampa.
                    if data.len() - start <= 256 * 1024 {
                        self.buf = data[start..].to_vec();
                    }
                    return;
                }
            }
            start = end;
        }
        self.buf = data;
        self.buf.clear();
    }

    /// Dopo ExitBootServices: rimette in funzione la scheda e la console.
    /// Restituisce il messaggio del driver e `true` se la console era ferma
    /// (in quel caso conviene ritrasmettere il registro).
    pub fn resume(&mut self) -> (alloc::string::String, bool) {
        let msg = super::with_dev(|d| d.resume()).unwrap_or_default();
        let was_disabled = !self.enabled;
        self.enabled = true;
        self.failures = 0;
        (msg, was_disabled)
    }

    /// Attende che i pacchetti in coda siano usciti (prima di un riavvio).
    pub fn drain(&mut self, timeout_us: u64) {
        self.flush();
        if self.enabled {
            super::with_dev(|d| d.wait_tx_idle(timeout_us));
        }
    }
}
