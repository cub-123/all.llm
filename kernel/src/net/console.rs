//! Console di rete: copia ogni riga del registro in pacchetti UDP broadcast
//! (porta 6666), così il PC di sviluppo vede anche cosa succede dopo
//! l'uscita dal firmware. Per riceverla: `tools/console-rete.py`.

use super::NetDevice;
use super::frame::{self, UdpEndpoint};
use alloc::boxed::Box;
use alloc::vec::Vec;

pub const PORT: u16 = 6666;
const MAX_PAYLOAD: usize = 1400;

pub struct NetConsole {
    dev: Box<dyn NetDevice>,
    src: UdpEndpoint,
    dst: UdpEndpoint,
    buf: Vec<u8>,
    ip_id: u16,
    failures: u32,
    pub enabled: bool,
}

impl NetConsole {
    pub fn new(dev: Box<dyn NetDevice>) -> Self {
        let mac = dev.mac();
        NetConsole {
            src: UdpEndpoint { mac, ip: frame::link_local_ip(&mac), port: PORT },
            dst: UdpEndpoint { mac: frame::BROADCAST_MAC, ip: frame::BROADCAST_IP, port: PORT },
            dev,
            buf: Vec::with_capacity(4096),
            ip_id: 0,
            failures: 0,
            enabled: true,
        }
    }

    pub fn source_ip(&self) -> [u8; 4] {
        self.src.ip
    }

    pub fn device(&mut self) -> &mut dyn NetDevice {
        self.dev.as_mut()
    }

    /// Aggiunge testo; i pacchetti partono con `flush`.
    pub fn push(&mut self, s: &str) {
        if self.enabled {
            self.buf.extend_from_slice(s.as_bytes());
            if self.buf.len() >= 16 * 1024 {
                self.flush();
            }
        }
    }

    pub fn flush(&mut self) {
        if !self.enabled || self.buf.is_empty() {
            self.buf.clear();
            return;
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
            self.ip_id = self.ip_id.wrapping_add(1);
            if self.dev.send(&pkt) {
                self.failures = 0;
            } else {
                self.failures += 1;
                if self.failures >= 3 {
                    // Scheda bloccata: meglio smettere che rallentare tutto il sistema.
                    self.enabled = false;
                    break;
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
        let msg = self.dev.resume();
        let was_disabled = !self.enabled;
        self.enabled = true;
        self.failures = 0;
        (msg, was_disabled)
    }

    /// Attende che i pacchetti in coda siano usciti (prima di un riavvio).
    pub fn drain(&mut self, timeout_us: u64) {
        self.flush();
        if self.enabled {
            self.dev.wait_tx_idle(timeout_us);
        }
    }
}
