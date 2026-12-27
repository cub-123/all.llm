//! Client HTTP/HTTPS: DNS, TLS, redirect, codifica "chunked".
//!
//! Una richiesta (`Fetch`) è una macchina a stati che il ciclo di rete fa
//! avanzare. Il risultato va in memoria (risposte delle API, piccole) oppure
//! nella memoria per i modelli (file grandi, verificati con SHA-256).

use super::http::{FILES, MemFile};
use super::tls::Tls;
use crate::sha256::{self, Sha256};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use smoltcp::iface::{Interface, SocketHandle, SocketSet};
use smoltcp::socket::{dns, tcp};
use smoltcp::time::Instant;
use smoltcp::wire::{DnsQueryType, IpAddress, Ipv4Address};

#[derive(Clone, Debug)]
pub struct Url {
    pub https: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
}

pub fn parse_url(url: &str) -> Result<Url, String> {
    let (https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(String::from("l'indirizzo deve iniziare con http:// o https://"));
    };
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| String::from("porta non valida"))?),
        None => (hostport, if https { 443 } else { 80 }),
    };
    if host.is_empty() {
        return Err(String::from("nome del server mancante"));
    }
    Ok(Url { https, host: String::from(host), port, path: String::from(path) })
}

/// Codifica per i parametri di una URL.
pub fn url_encode(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{:02X}", b));
        }
    }
    o
}

pub enum Target {
    /// Risposta tenuta in memoria (al massimo `max` byte).
    Memory { max: usize },
    /// File registrato con `name` a fine download: i modelli (`.gguf`) vanno nell'archivio
    /// dell'SSD se c'è, gli altri file (e i modelli senza SSD) nella memoria per i modelli.
    File { name: String, expected_sha256: Option<String> },
}

/// Scaricamento verso l'archivio dell'SSD: posizione del file nella partizione dati,
/// buffer DMA, byte nel buffer, byte già scritti.
struct DiskOut {
    off: u64,
    buf: u64,
    fill: usize,
    written: u64,
}

/// Buffer di scrittura sull'SSD (si scrive a pezzi da 4 MiB).
const DISK_BUF: usize = 4 << 20;

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum State {
    Resolving,
    Connecting,
    Headers,
    Body,
    Done,
    Failed,
}

pub struct Fetch {
    /// Indirizzo chiesto (quello mostrato), e quello attuale dopo i redirect.
    pub origin: String,
    pub url: String,
    u: Url,
    extra_headers: String,
    target: Target,
    pub state: State,
    dns_query: Option<dns::QueryHandle>,
    ip: Option<Ipv4Address>,
    tcp: Option<SocketHandle>,
    tls: Option<Tls>,
    pending_out: Vec<u8>,
    redirects: u8,
    header: Vec<u8>,
    pub status: u16,
    pub total: Option<u64>,
    chunked: bool,
    /// Decodifica chunked: byte ancora da leggere nel pezzo corrente (None = serve la riga di lunghezza).
    chunk_left: Option<u64>,
    chunk_line: Vec<u8>,
    pub body: Vec<u8>,
    dest: u64,
    disk: Option<DiskOut>,
    pub received: u64,
    sha: Sha256,
    pub sha_hex: String,
    pub started: Instant,
    last_activity: Instant,
    pub finished: Option<Instant>,
    pub error: String,
    /// Velocità: byte e istante dell'ultimo campione, byte al secondo nell'ultimo secondo.
    rate_at: Instant,
    rate_bytes: u64,
    rate: f64,
    /// Primo byte del corpo ricevuto (per la velocità media).
    body_at: Option<Instant>,
}

fn find(h: &[u8], needle: &[u8]) -> Option<usize> {
    h.windows(needle.len()).position(|w| w == needle)
}

impl Fetch {
    pub fn new(url: &str, extra_headers: &str, target: Target, now: Instant) -> Result<Fetch, String> {
        let u = parse_url(url)?;
        Ok(Fetch {
            origin: String::from(url),
            url: String::from(url),
            u,
            extra_headers: String::from(extra_headers),
            target,
            state: State::Resolving,
            dns_query: None,
            ip: None,
            tcp: None,
            tls: None,
            pending_out: Vec::new(),
            redirects: 0,
            header: Vec::new(),
            status: 0,
            total: None,
            chunked: false,
            chunk_left: None,
            chunk_line: Vec::new(),
            body: Vec::new(),
            dest: 0,
            disk: None,
            received: 0,
            sha: Sha256::new(),
            sha_hex: String::new(),
            started: now,
            last_activity: now,
            finished: None,
            error: String::new(),
            rate_at: now,
            rate_bytes: 0,
            rate: 0.0,
            body_at: None,
        })
    }

    pub fn active(&self) -> bool {
        !matches!(self.state, State::Done | State::Failed)
    }

    pub fn is_file(&self) -> bool {
        matches!(self.target, Target::File { .. })
    }

    fn close_socket(&mut self, sockets: &mut SocketSet<'static>) {
        if let Some(h) = self.tcp.take() {
            sockets.get_mut::<tcp::Socket>(h).abort();
            sockets.remove(h);
        }
        self.tls = None;
        self.pending_out.clear();
    }

    fn fail(&mut self, sockets: &mut SocketSet<'static>, why: String) {
        self.close_socket(sockets);
        if self.dest != 0 {
            crate::phys::free(self.dest, self.total.unwrap_or(0));
            self.dest = 0;
        }
        self.drop_disk();
        self.state = State::Failed;
        self.error = why;
    }

    /// Scaricamento sull'SSD non riuscito: lo spazio prenotato torna libero.
    fn drop_disk(&mut self) {
        if let Some(d) = self.disk.take() {
            crate::disco::archive_cancel(d.off);
            crate::phys::free(d.buf, DISK_BUF as u64);
        }
    }

    /// Nuova richiesta verso `location` (redirect).
    fn redirect(&mut self, sockets: &mut SocketSet<'static>, location: &str) -> Result<(), String> {
        self.redirects += 1;
        if self.redirects > 8 {
            return Err(String::from("troppi redirect"));
        }
        let next = if location.starts_with("http://") || location.starts_with("https://") {
            String::from(location)
        } else if location.starts_with('/') {
            format!("{}://{}:{}{}", if self.u.https { "https" } else { "http" }, self.u.host, self.u.port, location)
        } else {
            return Err(format!("redirect non gestito: {}", location));
        };
        self.close_socket(sockets);
        self.u = parse_url(&next)?;
        self.url = next;
        self.state = State::Resolving;
        self.dns_query = None;
        self.ip = None;
        self.header.clear();
        self.status = 0;
        self.chunked = false;
        self.chunk_left = None;
        self.chunk_line.clear();
        Ok(())
    }

    /// Byte del corpo della risposta.
    fn body_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        match &self.target {
            Target::Memory { max } => {
                if self.body.len() + data.len() > *max {
                    return Err(String::from("risposta troppo grande"));
                }
                self.body.extend_from_slice(data);
                self.received += data.len() as u64;
            }
            Target::File { .. } => {
                let total = self.total.unwrap_or(0);
                let n = data.len().min((total - self.received) as usize);
                match self.disk.as_mut() {
                    Some(d) => {
                        let mut src = &data[..n];
                        while !src.is_empty() {
                            let k = src.len().min(DISK_BUF - d.fill);
                            unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), (d.buf + d.fill as u64) as *mut u8, k) };
                            d.fill += k;
                            src = &src[k..];
                            if d.fill == DISK_BUF {
                                crate::disco::archive_write(d.off + d.written, d.buf, DISK_BUF)?;
                                d.written += DISK_BUF as u64;
                                d.fill = 0;
                            }
                        }
                    }
                    None => unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), (self.dest + self.received) as *mut u8, n) },
                }
                self.sha.update(&data[..n]);
                self.received += n as u64;
            }
        }
        Ok(())
    }

    /// Decodifica "chunked": passa al corpo i soli dati.
    fn chunked_bytes(&mut self, mut data: &[u8]) -> Result<bool, String> {
        while !data.is_empty() {
            match self.chunk_left {
                Some(0) => {
                    // CRLF dopo il pezzo.
                    let take = data.len().min(2usize.saturating_sub(self.chunk_line.len()));
                    self.chunk_line.extend_from_slice(&data[..take]);
                    data = &data[take..];
                    if self.chunk_line.len() == 2 {
                        self.chunk_line.clear();
                        self.chunk_left = None;
                    }
                }
                Some(n) => {
                    let take = data.len().min(n as usize);
                    self.body_bytes(&data[..take])?;
                    data = &data[take..];
                    self.chunk_left = Some(n - take as u64);
                }
                None => {
                    let pos = data.iter().position(|&b| b == b'\n');
                    let take = pos.map(|p| p + 1).unwrap_or(data.len());
                    self.chunk_line.extend_from_slice(&data[..take]);
                    data = &data[take..];
                    if pos.is_none() && self.chunk_line.len() > 1024 {
                        return Err(String::from("codifica chunked non valida (riga troppo lunga)"));
                    }
                    if pos.is_some() {
                        let line = String::from_utf8_lossy(&self.chunk_line).into_owned();
                        self.chunk_line.clear();
                        let hex = line.trim().split(';').next().unwrap_or("");
                        let size = u64::from_str_radix(hex, 16).map_err(|_| String::from("codifica chunked non valida"))?;
                        if size == 0 {
                            return Ok(true); // fine del corpo
                        }
                        self.chunk_left = Some(size);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Dati in chiaro dalla connessione. Restituisce Ok(true) a risposta completa.
    fn plain(&mut self, sockets: &mut SocketSet<'static>, data: &[u8]) -> Result<bool, String> {
        if self.state == State::Headers {
            self.header.extend_from_slice(data);
            let Some(end) = find(&self.header, b"\r\n\r\n") else {
                if self.header.len() > 64 * 1024 {
                    return Err(String::from("intestazione della risposta troppo grande"));
                }
                return Ok(false);
            };
            let head = String::from_utf8_lossy(&self.header[..end]).into_owned();
            let rest = self.header[end + 4..].to_vec();
            self.header.clear();
            let mut lines = head.split("\r\n");
            let first = lines.next().unwrap_or("");
            self.status = first.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
            let mut location = None;
            let mut length = None;
            for l in lines {
                let Some((k, v)) = l.split_once(':') else { continue };
                let (k, v) = (k.trim(), v.trim());
                if k.eq_ignore_ascii_case("content-length") {
                    length = v.parse::<u64>().ok();
                } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                    self.chunked = true;
                } else if k.eq_ignore_ascii_case("location") {
                    location = Some(String::from(v));
                }
            }
            if matches!(self.status, 301 | 302 | 303 | 307 | 308) {
                let loc = location.ok_or_else(|| String::from("redirect senza destinazione"))?;
                self.redirect(sockets, &loc)?;
                return Ok(false);
            }
            if self.status != 200 {
                return Err(format!("risposta del server: {}", first));
            }
            self.total = length;
            if let Target::File { name, .. } = &self.target {
                let len = length.ok_or_else(|| String::from("il server non indica la dimensione del file"))?;
                let gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64).replace('.', ",");
                // I modelli vanno nell'archivio dell'SSD, se c'è (restano dopo un riavvio).
                if name.to_ascii_lowercase().ends_with(".gguf") && crate::disco::archive_ready() {
                    let off = crate::disco::archive_reserve(len)?;
                    let Some(buf) = crate::phys::alloc(DISK_BUF as u64, 4096, None) else {
                        crate::disco::archive_cancel(off);
                        return Err(String::from("memoria insufficiente per il buffer dell'SSD"));
                    };
                    self.disk = Some(DiskOut { off, buf, fill: 0, written: 0 });
                    self.state = State::Body;
                    return self.plain(sockets, &rest);
                }
                let dest = crate::phys::alloc(len, 2 << 20, None).ok_or_else(|| {
                    format!(
                        "memoria insufficiente: il file è di {}, il blocco libero più grande è di {}",
                        gib(len),
                        gib(crate::phys::stats().1)
                    )
                })?;
                self.dest = dest;
            }
            self.state = State::Body;
            return self.plain(sockets, &rest);
        }
        if self.state != State::Body || data.is_empty() {
            return Ok(false);
        }
        if self.chunked {
            return self.chunked_bytes(data);
        }
        self.body_bytes(data)?;
        Ok(self.total.is_some_and(|t| self.received >= t))
    }

    fn complete(&mut self, sockets: &mut SocketSet<'static>, now: Instant, events: &mut Vec<String>) {
        self.close_socket(sockets);
        self.finished = Some(now);
        if let Target::File { name, expected_sha256 } = &self.target {
            let name = name.clone();
            let sha = core::mem::take(&mut self.sha).finish();
            self.sha_hex = sha256::hex(&sha);
            let mut why = None;
            if let Some(exp) = expected_sha256 {
                if !exp.is_empty() && !exp.eq_ignore_ascii_case(&self.sha_hex) {
                    why = Some(format!("SHA-256 diverso da quello atteso ({} invece di {})", self.sha_hex, exp));
                }
            }
            // Sull'SSD: l'ultimo pezzo (completato a un multiplo del blocco), poi la tabella.
            let total = self.total.unwrap_or(self.received);
            if let (None, Some(d)) = (&why, self.disk.as_mut()) {
                let bs = crate::disco::archive_block() as usize;
                let padded = d.fill.div_ceil(bs) * bs;
                unsafe { core::ptr::write_bytes((d.buf + d.fill as u64) as *mut u8, 0, padded - d.fill) };
                let r = if padded > 0 { crate::disco::archive_write(d.off + d.written, d.buf, padded) } else { Ok(()) };
                why = r.and_then(|_| crate::disco::archive_commit(&name, d.off, total, sha)).err().map(|e| format!("SSD: {}", e));
            }
            if let Some(why) = why {
                if self.dest != 0 {
                    crate::phys::free(self.dest, self.total.unwrap_or(0));
                    self.dest = 0;
                }
                self.drop_disk();
                self.state = State::Failed;
                self.error = why;
                return;
            }
            let disk = self.disk.take().map(|d| {
                crate::phys::free(d.buf, DISK_BUF as u64);
                d.off
            });
            let secs = ((now - self.started).total_micros() as f64 / 1e6).max(1e-6);
            let verified = if expected_sha256.as_ref().is_some_and(|e| !e.is_empty()) { ", verificato" } else { "" };
            events.push(format!(
                "  \x1b[92m[ ok ]\x1b[0m Scaricato {} ({} MiB in {:.1} s, {:.0} MB/s{}) - SHA-256 {}{}",
                name,
                total >> 20,
                secs,
                total as f64 / secs / 1e6,
                if disk.is_some() { ", salvato sull'SSD" } else { "" },
                self.sha_hex,
                verified
            ));
            let mut files = FILES.lock();
            files.retain(|f| f.name != name);
            files.push(MemFile { name, addr: self.dest, len: total, sha256: self.sha_hex.clone(), disk });
        }
        self.state = State::Done;
    }

    pub fn poll(
        &mut self,
        iface: &mut Interface,
        sockets: &mut SocketSet<'static>,
        dns_socket: SocketHandle,
        local_port: &mut u16,
        now: Instant,
        events: &mut Vec<String>,
    ) {
        if !self.active() {
            return;
        }
        // Velocità del download: un campione al secondo.
        if self.state == State::Body {
            if self.body_at.is_none() {
                self.body_at = Some(now);
                self.rate_at = now;
                self.rate_bytes = self.received;
            }
            let dt = (now - self.rate_at).total_millis();
            if dt >= 1000 {
                self.rate = (self.received - self.rate_bytes) as f64 * 1000.0 / dt as f64;
                self.rate_at = now;
                self.rate_bytes = self.received;
            }
        }
        if (now - self.last_activity).total_millis() > 30_000 {
            self.fail(sockets, String::from("nessuna risposta dal server per 30 secondi"));
            return;
        }
        if self.state == State::Resolving {
            if let Ok(ip) = self.u.host.parse::<Ipv4Address>() {
                self.ip = Some(ip);
            } else {
                let d = sockets.get_mut::<dns::Socket>(dns_socket);
                match self.dns_query {
                    None => match d.start_query(iface.context(), &self.u.host, DnsQueryType::A) {
                        Ok(q) => self.dns_query = Some(q),
                        Err(e) => return self.fail(sockets, format!("DNS non disponibile: {:?}", e)),
                    },
                    Some(q) => match d.get_query_result(q) {
                        Ok(addrs) => {
                            self.dns_query = None;
                            self.ip = addrs.iter().find_map(|a| match a {
                                IpAddress::Ipv4(v4) => Some(*v4),
                                #[allow(unreachable_patterns)]
                                _ => None,
                            });
                            if self.ip.is_none() {
                                return self.fail(sockets, format!("nessun indirizzo IPv4 per {}", self.u.host));
                            }
                        }
                        Err(dns::GetQueryResultError::Pending) => {}
                        Err(_) => {
                            self.dns_query = None;
                            return self.fail(sockets, format!("nome non trovato: {}", self.u.host));
                        }
                    },
                }
            }
            if let Some(ip) = self.ip {
                // La finestra per i file dipende dall'anello RX della scheda (vedi net::rx_window).
                let max = super::RX_WINDOW.load(core::sync::atomic::Ordering::Relaxed);
                let rx = if self.is_file() { max } else { max.min(128 * 1024) };
                let mut s = tcp::Socket::new(tcp::SocketBuffer::new(vec![0u8; rx]), tcp::SocketBuffer::new(vec![0u8; 32 * 1024]));
                *local_port = if *local_port >= 65000 { 49152 } else { *local_port + 1 };
                if let Err(e) = s.connect(iface.context(), (ip, self.u.port), *local_port) {
                    return self.fail(sockets, format!("connessione non avviata: {:?}", e));
                }
                self.tcp = Some(sockets.add(s));
                self.state = State::Connecting;
                self.last_activity = now;
            }
            return;
        }
        let Some(h) = self.tcp else { return };

        if self.state == State::Connecting {
            // HTTPS: i certificati si verificano con l'ora giusta, che può arrivare dalla rete.
            if self.u.https && super::ntp::pending() {
                self.last_activity = now;
                return;
            }
            let s = sockets.get_mut::<tcp::Socket>(h);
            if !s.is_open() {
                return self.fail(sockets, format!("connessione a {}:{} non riuscita", self.u.host, self.u.port));
            }
            if !s.may_send() {
                return;
            }
            let req = format!(
                "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: all.llm/{}\r\nAccept: */*\r\nConnection: close\r\n{}\r\n",
                self.u.path,
                self.u.host,
                crate::VERSION,
                self.extra_headers
            );
            if self.u.https {
                match Tls::new(&self.u.host) {
                    Ok(mut t) => {
                        t.write(req.as_bytes());
                        t.process();
                        self.tls = Some(t);
                    }
                    Err(e) => return self.fail(sockets, e),
                }
            } else {
                self.pending_out.extend_from_slice(req.as_bytes());
            }
            self.state = State::Headers;
            self.last_activity = now;
        }

        // Ricezione.
        let mut incoming: Vec<u8> = Vec::new();
        {
            let s = sockets.get_mut::<tcp::Socket>(h);
            while s.can_recv() && incoming.len() < 1 << 20 {
                let _ = s.recv(|b| {
                    incoming.extend_from_slice(b);
                    (b.len(), ())
                });
            }
        }
        if !incoming.is_empty() {
            self.last_activity = now;
        }
        let plain = match self.tls.as_mut() {
            Some(t) => {
                t.feed(&incoming);
                t.process();
                if let Some(e) = t.error.clone() {
                    return self.fail(sockets, e);
                }
                let out = t.take_outgoing();
                self.pending_out.extend_from_slice(&out);
                core::mem::take(&mut t.plain_in)
            }
            None => incoming,
        };
        let mut done = false;
        if !plain.is_empty() {
            match self.plain(sockets, &plain) {
                Ok(d) => done = d,
                Err(e) => return self.fail(sockets, e),
            }
            if self.state == State::Resolving {
                return; // redirect: si riparte
            }
        }
        if done {
            return self.complete(sockets, now, events);
        }

        // Trasmissione.
        let Some(h) = self.tcp else { return };
        let s = sockets.get_mut::<tcp::Socket>(h);
        if !self.pending_out.is_empty() && s.can_send() {
            if let Ok(n) = s.send_slice(&self.pending_out) {
                self.pending_out.drain(..n);
            }
        }
        // Chiusura da parte del server.
        let peer_closed = !s.may_recv() || self.tls.as_ref().is_some_and(|t| t.closed);
        if peer_closed && self.state == State::Body {
            let complete_by_close = matches!(self.target, Target::Memory { .. }) && self.total.is_none() && !self.chunked;
            if complete_by_close {
                return self.complete(sockets, now, events);
            }
            let why = format!("connessione chiusa dopo {} byte su {}", self.received, self.total.unwrap_or(0));
            return self.fail(sockets, why);
        }
        if peer_closed && self.state == State::Headers && !s.is_open() {
            self.fail(sockets, String::from("connessione chiusa prima della risposta"));
        }
    }

    /// Stato per la pagina web.
    pub fn json(&self) -> String {
        let stato = match self.state {
            State::Resolving => "ricerca del server",
            State::Connecting => "connessione",
            State::Headers => "intestazione",
            State::Body => "in corso",
            State::Done => "completato",
            State::Failed => "fallito",
        };
        // Velocità media dal primo byte del corpo alla fine (o all'ultimo campione).
        let end = self.finished.unwrap_or(self.rate_at);
        let avg = match self.body_at {
            Some(b) if (end - b).total_millis() > 0 => self.received as f64 * 1000.0 / (end - b).total_millis() as f64,
            _ => 0.0,
        };
        let secs = self.body_at.map(|b| (end - b).total_millis() as f64 / 1000.0).unwrap_or(0.0);
        format!(
            "{{\"url\":\"{}\",\"stato\":\"{}\",\"byte\":{},\"totale\":{},\"sha256\":\"{}\",\"errore\":\"{}\",\"errore_en\":\"{}\",\
             \"velocita_bps\":{:.0},\"media_bps\":{:.0},\"secondi\":{:.1}}}",
            super::http::json_escape(&self.origin),
            stato,
            self.received,
            self.total.unwrap_or(0),
            self.sha_hex,
            super::http::json_escape(&self.error),
            super::http::json_escape(&crate::lingua::en(&self.error).unwrap_or_else(|| self.error.clone())),
            if self.active() { self.rate } else { avg },
            avg,
            secs
        )
    }
}
