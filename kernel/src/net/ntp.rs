//! Ora dalla rete (SNTP, RFC 4330).
//!
//! L'orologio del firmware può essere molto sbagliato (batteria della CMOS
//! scarica, PC mai configurato): senza l'ora giusta i certificati HTTPS
//! risultano scaduti o "non ancora validi". Dopo il DHCP all.llm chiede l'ora
//! a un server NTP e corregge l'orologio di sistema. Poi ogni 24 ore (il TSC deriva un po'),
//! e ogni 10 minuti se non ha ancora risposto: senza Internet all'avvio l'ora giusta arriva
//! appena la rete esce, e con lei il certificato HTTPS giusto (`certificati::tick`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};
use smoltcp::iface::{Interface, SocketHandle, SocketSet};
use smoltcp::socket::{dns, udp};
use smoltcp::time::Instant;
use smoltcp::wire::{DnsQueryType, IpAddress, Ipv4Address};

const SERVERS: [&str; 3] = ["time.cloudflare.com", "time.google.com", "pool.ntp.org"];
/// Tempo fra due sincronizzazioni riuscite, e dopo un giro senza risposta.
const RESYNC_MS: u64 = 24 * 3600 * 1000;
const RETRY_MS: u64 = 10 * 60 * 1000;
const LOCAL_PORT: u16 = 12300;
/// Secondi fra il 1/1/1900 (epoca NTP) e il 1/1/1970 (epoca Unix).
const NTP_UNIX: u64 = 2_208_988_800;

/// 0 = in corso, 1 = ora ottenuta, 2 = non riuscito (si resta con l'ora del firmware).
static STATE: AtomicU8 = AtomicU8::new(0);

/// L'ora è ancora in fase di sincronizzazione: le connessioni HTTPS aspettano.
pub fn pending() -> bool {
    STATE.load(Ordering::Relaxed) == 0
}

pub struct Ntp {
    udp: SocketHandle,
    server: usize,
    query: Option<dns::QueryHandle>,
    ip: Option<Ipv4Address>,
    sent: Option<(Instant, [u8; 8])>,
    tries: u32,
    started: Option<Instant>,
    /// Giro in corso; altrimenti momento del prossimo.
    active: bool,
    next: Option<Instant>,
    /// L'ultimo giro non ha avuto risposta.
    failed: bool,
}

impl Ntp {
    pub fn new(sockets: &mut SocketSet<'static>) -> Ntp {
        let mut s = udp::Socket::new(
            udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 4], vec![0u8; 1024]),
            udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 4], vec![0u8; 1024]),
        );
        let _ = s.bind(LOCAL_PORT);
        Ntp {
            udp: sockets.add(s),
            server: 0,
            query: None,
            ip: None,
            sent: None,
            tries: 0,
            started: None,
            active: true,
            next: None,
            failed: false,
        }
    }

    /// Fine di un giro: il prossimo fra `ms` millisecondi.
    fn finish(&mut self, now: Instant, ms: u64) {
        self.active = false;
        self.next = Some(now + smoltcp::time::Duration::from_millis(ms));
    }

    fn next_server(&mut self) {
        self.server += 1;
        self.query = None;
        self.ip = None;
        self.sent = None;
    }

    fn give_up(&mut self, now: Instant, events: &mut Vec<String>, why: &str) {
        // Solo il primo giro senza risposta va nel registro (poi si riprova ogni 10 minuti).
        if pending() {
            STATE.store(2, Ordering::Relaxed);
            events.push(format!(
                "  \x1b[93m[ !! ]\x1b[0m Ora dalla rete (NTP) non ottenuta ({}): resta quella del firmware, {} (riprovo ogni 10 minuti)",
                why,
                crate::sysinfo::rfc3339(crate::sysinfo::unix_now())
            ));
        }
        self.failed = true;
        self.finish(now, RETRY_MS);
    }

    /// Da chiamare a rete configurata, a ogni giro.
    pub fn poll(
        &mut self,
        iface: &mut Interface,
        sockets: &mut SocketSet<'static>,
        dns_socket: SocketHandle,
        now: Instant,
        events: &mut Vec<String>,
    ) {
        if !self.active {
            if self.next.is_none_or(|t| now < t) {
                return;
            }
            // Giro nuovo, dal primo server (una domanda DNS rimasta in sospeso si annulla: il suo
            // posto nel socket DNS altrimenti resterebbe occupato per sempre).
            self.active = true;
            self.server = 0;
            if let Some(q) = self.query.take() {
                sockets.get_mut::<dns::Socket>(dns_socket).cancel_query(q);
            }
            self.ip = None;
            self.sent = None;
            self.tries = 0;
            self.started = None;
        }
        let started = *self.started.get_or_insert(now);
        if (now - started).total_millis() > 15_000 {
            return self.give_up(now, events, "nessuna risposta in 15 s");
        }
        if self.server >= SERVERS.len() {
            return self.give_up(now, events, "nessun server raggiungibile");
        }
        // 1) indirizzo del server
        if self.ip.is_none() {
            let d = sockets.get_mut::<dns::Socket>(dns_socket);
            match self.query {
                None => match d.start_query(iface.context(), SERVERS[self.server], DnsQueryType::A) {
                    Ok(q) => self.query = Some(q),
                    Err(_) => self.next_server(),
                },
                Some(q) => match d.get_query_result(q) {
                    Ok(addrs) => {
                        self.query = None;
                        self.ip = addrs.iter().find_map(|a| match a {
                            IpAddress::Ipv4(v4) => Some(*v4),
                            #[allow(unreachable_patterns)]
                            _ => None,
                        });
                        if self.ip.is_none() {
                            self.next_server();
                        }
                    }
                    Err(dns::GetQueryResultError::Pending) => {}
                    Err(_) => self.next_server(),
                },
            }
            return;
        }
        let ip = self.ip.unwrap();
        let s = sockets.get_mut::<udp::Socket>(self.udp);
        // 2) risposta
        while let Ok((data, meta)) = s.recv() {
            let Some((t0, token)) = self.sent else { break };
            if meta.endpoint.addr != IpAddress::Ipv4(ip) || data.len() < 48 {
                continue;
            }
            let mode = data[0] & 7;
            let stratum = data[1];
            // La risposta deve riportare il nostro "transmit timestamp" come "originate".
            if mode != 4 || stratum == 0 || stratum > 15 || data[24..32] != token {
                continue;
            }
            let secs = u32::from_be_bytes([data[40], data[41], data[42], data[43]]) as u64;
            if secs < NTP_UNIX {
                continue;
            }
            // Mezzo tempo di andata e ritorno, arrotondato al secondo.
            let half_rtt = ((now - t0).total_millis() / 2000) as u64;
            let unix = secs - NTP_UNIX + half_rtt;
            let before = crate::sysinfo::unix_now();
            crate::sysinfo::set_unix_now(unix);
            let first = pending();
            let was_failed = self.failed;
            STATE.store(1, Ordering::Relaxed);
            self.failed = false;
            self.finish(now, RESYNC_MS);
            let diff = unix as i64 - before as i64;
            if !first {
                // Sincronizzazioni successive: nel registro solo dopo un giro senza risposta o
                // se l'orologio si era spostato di almeno due secondi.
                if was_failed || diff.unsigned_abs() >= 2 {
                    events.push(format!(
                        "         Ora dalla rete (NTP, {}): {} - orologio spostato di {} s",
                        SERVERS[self.server],
                        crate::sysinfo::rfc3339(unix),
                        diff
                    ));
                }
                return;
            }
            let note = if diff.unsigned_abs() < 120 {
                String::from("orologio del firmware corretto")
            } else {
                let d = diff.unsigned_abs();
                let what = if d >= 2 * 86_400 {
                    format!("{} giorni", d / 86_400)
                } else if d >= 2 * 3600 {
                    format!("{} ore", d / 3600)
                } else {
                    format!("{} minuti", d / 60)
                };
                format!("orologio del firmware {} di {}", if diff > 0 { "indietro" } else { "avanti" }, what)
            };
            events.push(format!(
                "  \x1b[92m[ ok ]\x1b[0m Ora dalla rete (NTP, {}): {} - {}",
                SERVERS[self.server],
                crate::sysinfo::rfc3339(unix),
                note
            ));
            return;
        }
        // 3) richiesta (di nuovo dopo 2 s senza risposta)
        let due = self.sent.is_none_or(|(t, _)| (now - t).total_millis() > 2000);
        if due {
            if self.sent.is_some() {
                self.tries += 1;
                if self.tries % 2 == 0 {
                    // Due tentativi per server, poi il successivo.
                    self.next_server();
                    return;
                }
            }
            let mut token = [0u8; 8];
            let r = crate::arch::cpu::rdtsc() ^ (crate::sysinfo::uptime_s() << 32);
            token.copy_from_slice(&r.to_be_bytes());
            let mut pkt = [0u8; 48];
            pkt[0] = (4 << 3) | 3; // versione 4, modalità client
            pkt[40..48].copy_from_slice(&token);
            if s.send_slice(&pkt, (ip, 123)).is_ok() {
                self.sent = Some((now, token));
            }
        }
    }
}
