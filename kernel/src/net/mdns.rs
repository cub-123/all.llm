//! Nome nella rete locale con mDNS (RFC 6762): all.llm risponde alle domande per `allm.local`
//! con il suo indirizzo IPv4, così i client (OpenCode, la pagina, ollama) non dipendono
//! dall'indirizzo dato dal router. Il certificato HTTPS contiene già `allm.local`.
//!
//! Prima di usare il nome si controlla che nessun altro lo usi (tre domande a 250 ms, RFC 6762
//! §8.1); se un altro PC risponde (per esempio un secondo all.llm acceso nella stessa rete) si
//! usa `allm-xxxx.local`, con le ultime cifre del MAC. Poi due annunci a un secondo di distanza;
//! gli stessi passi a ogni cambio di indirizzo.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use smoltcp::iface::{Interface, SocketHandle, SocketSet};
use smoltcp::socket::udp;
use smoltcp::time::{Duration, Instant};
use smoltcp::wire::{IpAddress, IpEndpoint, Ipv4Address};

const PORT: u16 = 5353;
const GROUP: Ipv4Address = Ipv4Address::new(224, 0, 0, 251);
/// Durata dei record nelle cache dei client (RFC 6762 §10: 120 s per i nomi dei PC).
const TTL: u32 = 120;
const T_A: u16 = 1;
const T_ANY: u16 = 255;
const PROBES: u8 = 3;
const ANNOUNCES: u8 = 2;

/// Nome in uso (con ".local"; vuoto finché non c'è), per `/api/stato` e la pagina.
pub static NAME: spin::Mutex<String> = spin::Mutex::new(String::new());

#[derive(Clone, Copy)]
enum Phase {
    /// Senza indirizzo.
    Idle,
    /// Domande già mandate e momento della prossima azione (un'altra domanda o, dopo la
    /// terza, il primo annuncio).
    Probing { sent: u8, next: Instant },
    /// Annunci già mandati e momento del prossimo.
    Announcing { sent: u8, next: Instant },
    Ready,
}

pub struct Mdns {
    udp: SocketHandle,
    /// Nome senza ".local": `allm`, o quello di riserva se `allm` era già usato.
    name: String,
    fallback: String,
    phase: Phase,
    ip: u32,
}

impl Mdns {
    pub fn new(sockets: &mut SocketSet<'static>, mac: [u8; 6]) -> Mdns {
        let mut s = udp::Socket::new(
            udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 8192]),
            udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0u8; 4096]),
        );
        let _ = s.bind(PORT);
        // RFC 6762 §11: i pacchetti mDNS escono con TTL 255.
        s.set_hop_limit(Some(255));
        Mdns {
            udp: sockets.add(s),
            name: String::from("allm"),
            fallback: format!("allm-{:02x}{:02x}", mac[4], mac[5]),
            phase: Phase::Idle,
            ip: 0,
        }
    }

    fn fqdn(&self) -> String {
        format!("{}.local", self.name)
    }

    /// Da ogni giro della rete: indirizzo attuale (0 = nessuno).
    pub fn poll(&mut self, iface: &mut Interface, sockets: &mut SocketSet<'static>, ip: u32, now: Instant, events: &mut Vec<String>) {
        if ip != self.ip {
            self.ip = ip;
            NAME.lock().clear();
            if ip == 0 {
                self.phase = Phase::Idle;
            } else {
                let _ = iface.join_multicast_group(GROUP);
                // Si riparte dal nome preferito (il PC che lo usava può essersi spento).
                self.name = String::from("allm");
                self.phase = Phase::Probing { sent: 0, next: now };
            }
        }
        if ip == 0 {
            return;
        }
        // Domande e risposte degli altri.
        let mut buf = [0u8; 1500];
        loop {
            let (n, from) = match sockets.get_mut::<udp::Socket>(self.udp).recv_slice(&mut buf) {
                Ok((n, meta)) => (n, meta.endpoint),
                Err(_) => break,
            };
            self.handle(&buf[..n], from, sockets, now, events);
        }
        match self.phase {
            Phase::Probing { sent, next } if now >= next => {
                if sent < PROBES {
                    self.send(sockets, self.probe(), None);
                    self.phase = Phase::Probing { sent: sent + 1, next: now + Duration::from_millis(250) };
                } else {
                    self.send(sockets, self.response(0, None, true), None);
                    self.phase = Phase::Announcing { sent: 1, next: now + Duration::from_millis(1000) };
                    *NAME.lock() = self.fqdn();
                    // Il certificato del server vale per allm.local, non per il nome di riserva
                    // (le autorità lo permettono solo dentro allm.local): lì HTTPS con l'IP.
                    let web = if self.name == "allm" {
                        format!("interfaccia web: https://{}/", self.fqdn())
                    } else {
                        String::from("in HTTPS usare l'indirizzo IP: il certificato vale per allm.local")
                    };
                    events.push(format!("  \x1b[92m[ ok ]\x1b[0m Nome nella rete (mDNS): {} - {}", self.fqdn(), web));
                }
            }
            Phase::Announcing { sent, next } if now >= next => {
                self.send(sockets, self.response(0, None, true), None);
                self.phase = if sent + 1 < ANNOUNCES { Phase::Announcing { sent: sent + 1, next: now + Duration::from_millis(1000) } } else { Phase::Ready };
            }
            _ => {}
        }
    }

    /// Un pacchetto ricevuto: risposte di altri (conflitto sul nome) o domande per il nostro.
    fn handle(&mut self, msg: &[u8], from: IpEndpoint, sockets: &mut SocketSet<'static>, now: Instant, events: &mut Vec<String>) {
        let Some(m) = parse(msg) else { return };
        let ours = self.fqdn();
        let me = Ipv4Address::from_bits(self.ip);
        if m.response {
            // Un altro PC dice di avere il nostro nome con un altro indirizzo.
            let other = m.answers.iter().find(|a| a.kind == T_A && same_name(&a.name, &ours) && a.addr.is_some_and(|x| x != me));
            if let Some(a) = other {
                let by = a.addr.unwrap();
                if self.name != self.fallback {
                    events.push(format!(
                        "  \x1b[93m[ !! ]\x1b[0m Nome nella rete: {} è già usato da {}: uso {}.local",
                        ours, by, self.fallback
                    ));
                    self.name = self.fallback.clone();
                    NAME.lock().clear();
                    self.phase = Phase::Probing { sent: 0, next: now };
                } else if !matches!(self.phase, Phase::Ready) {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Nome nella rete: anche {} è già usato da {}", ours, by));
                    self.phase = Phase::Idle;
                }
            }
            return;
        }
        // Durante le domande di prova non si risponde (il nome non è ancora nostro).
        if matches!(self.phase, Phase::Idle | Phase::Probing { .. }) {
            return;
        }
        let asked = m.questions.iter().any(|q| same_name(&q.name, &ours) && (q.kind == T_A || q.kind == T_ANY));
        if !asked {
            return;
        }
        // Domanda da un client che non è un risponditore mDNS (porta diversa da 5353): risposta
        // diretta con lo stesso numero e la domanda ripetuta (RFC 6762 §6.7).
        if from.port != PORT {
            let r = self.response(m.id, Some(&ours), false);
            self.send(sockets, r, Some(from));
        } else {
            self.send(sockets, self.response(0, None, true), None);
        }
    }

    /// Domanda di prova: "qualcuno ha già questo nome?" (tipo ANY, risposta diretta chiesta),
    /// con il nostro record nella sezione autorità (RFC 6762 §8.1).
    fn probe(&self) -> Vec<u8> {
        let mut b = header(0, 0x0000, 1, 0, 1);
        put_name(&mut b, &self.fqdn());
        b.extend_from_slice(&T_ANY.to_be_bytes());
        b.extend_from_slice(&0x8001u16.to_be_bytes());
        self.put_a(&mut b, false);
        b
    }

    /// Risposta con il record A (con `question` anche la domanda, per i client semplici).
    fn response(&self, id: u16, question: Option<&str>, flush: bool) -> Vec<u8> {
        let mut b = header(id, 0x8400, question.is_some() as u16, 1, 0);
        if let Some(q) = question {
            put_name(&mut b, q);
            b.extend_from_slice(&T_A.to_be_bytes());
            b.extend_from_slice(&1u16.to_be_bytes());
        }
        self.put_a(&mut b, flush);
        b
    }

    fn put_a(&self, b: &mut Vec<u8>, flush: bool) {
        put_name(b, &self.fqdn());
        b.extend_from_slice(&T_A.to_be_bytes());
        b.extend_from_slice(&(if flush { 0x8001u16 } else { 1 }).to_be_bytes());
        b.extend_from_slice(&TTL.to_be_bytes());
        b.extend_from_slice(&4u16.to_be_bytes());
        b.extend_from_slice(&self.ip.to_be_bytes());
    }

    fn send(&self, sockets: &mut SocketSet<'static>, data: Vec<u8>, to: Option<IpEndpoint>) {
        let to = to.unwrap_or(IpEndpoint::new(IpAddress::Ipv4(GROUP), PORT));
        let _ = sockets.get_mut::<udp::Socket>(self.udp).send_slice(&data, to);
    }
}

fn header(id: u16, flags: u16, qd: u16, an: u16, ns: u16) -> Vec<u8> {
    let mut b = Vec::with_capacity(64);
    for v in [id, flags, qd, an, ns, 0] {
        b.extend_from_slice(&v.to_be_bytes());
    }
    b
}

fn put_name(b: &mut Vec<u8>, name: &str) {
    for l in name.split('.').filter(|l| !l.is_empty()) {
        b.push(l.len().min(63) as u8);
        b.extend_from_slice(&l.as_bytes()[..l.len().min(63)]);
    }
    b.push(0);
}

fn same_name(a: &str, b: &str) -> bool {
    a.trim_end_matches('.').eq_ignore_ascii_case(b.trim_end_matches('.'))
}

struct Question {
    name: String,
    kind: u16,
}

struct Record {
    name: String,
    kind: u16,
    addr: Option<Ipv4Address>,
}

struct Message {
    id: u16,
    response: bool,
    questions: Vec<Question>,
    answers: Vec<Record>,
}

/// Nome a `off` (etichette, anche con i puntatori della compressione): nome e posizione dopo.
fn read_name(m: &[u8], mut off: usize) -> Option<(String, usize)> {
    let mut name = String::new();
    let mut end = None;
    for _ in 0..64 {
        let len = *m.get(off)? as usize;
        if len == 0 {
            return Some((name, end.unwrap_or(off + 1)));
        }
        if len & 0xc0 == 0xc0 {
            let p = ((len & 0x3f) << 8) | *m.get(off + 1)? as usize;
            end.get_or_insert(off + 2);
            off = p;
            continue;
        }
        let label = m.get(off + 1..off + 1 + len)?;
        if !name.is_empty() {
            name.push('.');
        }
        name.push_str(core::str::from_utf8(label).ok()?);
        off += 1 + len;
    }
    None
}

fn be16(m: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*m.get(off)?, *m.get(off + 1)?]))
}

fn parse(m: &[u8]) -> Option<Message> {
    let id = be16(m, 0)?;
    let flags = be16(m, 2)?;
    let (qd, an, ns, ar) = (be16(m, 4)?, be16(m, 6)?, be16(m, 8)?, be16(m, 10)?);
    let mut off = 12;
    let mut questions = Vec::new();
    for _ in 0..qd.min(32) {
        let (name, o) = read_name(m, off)?;
        questions.push(Question { name, kind: be16(m, o)? });
        off = o + 4;
    }
    let mut answers = Vec::new();
    for _ in 0..(an as usize + ns as usize + ar as usize).min(64) {
        let (name, o) = read_name(m, off)?;
        let kind = be16(m, o)?;
        let len = be16(m, o + 8)? as usize;
        let data = m.get(o + 10..o + 10 + len)?;
        let addr = (kind == T_A && len == 4).then(|| Ipv4Address::new(data[0], data[1], data[2], data[3]));
        answers.push(Record { name, kind, addr });
        off = o + 10 + len;
    }
    Some(Message { id, response: flags & 0x8000 != 0, questions, answers })
}
