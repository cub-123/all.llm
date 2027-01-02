//! Client HTTP/HTTPS: DNS, TLS, redirect, codifica "chunked".
//!
//! Una richiesta (`Fetch`) è una macchina a stati che il ciclo di rete fa
//! avanzare. Il risultato va in memoria (risposte delle API, piccole) oppure
//! nella memoria per i modelli (file grandi, verificati con SHA-256).
//!
//! Un file interrotto dalla rete (connessione caduta, server muto, errore 5xx) si riprende
//! da dove era arrivato: nuova richiesta all'indirizzo di partenza (i redirect firmati di
//! Hugging Face scadono) con `Range: bytes=N-`; se il server risponde 200 invece di 206 si
//! scartano i primi N byte. Fino a `RETRY_S.len()` tentativi di fila senza progressi, con
//! attese crescenti. Dopo un riavvio la ripresa parte dal punto salvato sull'SSD
//! (`net::ripresa`).

use super::http::{FILES, MemFile};
use super::ripresa::{self, Part, Point, Saver};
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
    /// Inoltro a un altro all.llm del cluster: i byte della risposta (intestazioni comprese)
    /// vanno così come arrivano in `relay`, che `Stack` passa alla connessione del client;
    /// finisce quando l'altro PC chiude (il server di all.llm chiude dopo ogni risposta).
    Relay,
}

/// Scaricamento verso l'archivio dell'SSD: posizione del file nella partizione dati,
/// buffer DMA, byte nel buffer, byte già scritti, segnaposto con il punto di ripresa e byte
/// scritti all'ultimo punto.
struct DiskOut {
    off: u64,
    buf: u64,
    fill: usize,
    written: u64,
    saver: Saver,
    saved: u64,
}

/// Attese prima dei tentativi successivi (secondi) dopo un'interruzione della rete; si
/// ricomincia dal primo se intanto lo scaricamento è andato avanti.
const RETRY_S: [u64; 10] = [5, 10, 20, 40, 60, 60, 60, 60, 60, 60];

/// Socket chiusi con `abort`, da togliere dopo il giro della rete che spedisce il reset.
pub static CLOSED: spin::Mutex<Vec<SocketHandle>> = spin::Mutex::new(Vec::new());

/// Buffer di scrittura sull'SSD (si scrive a pezzi da 4 MiB).
const DISK_BUF: usize = 4 << 20;

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum State {
    Resolving,
    Connecting,
    Headers,
    Body,
    /// Interrotto dalla rete: nuovo tentativo a `retry_at`.
    Waiting,
    Done,
    Failed,
}

pub struct Fetch {
    /// Indirizzo chiesto (quello mostrato), e quello attuale dopo i redirect.
    pub origin: String,
    pub url: String,
    u: Url,
    extra_headers: String,
    /// Metodo e corpo della richiesta (GET senza corpo, salvo `request`).
    method: &'static str,
    req_body: Vec<u8>,
    /// TLS con una configurazione propria (cluster) e nome da controllare nel certificato.
    tls_cfg: Option<(alloc::sync::Arc<rustls::ClientConfig>, String)>,
    /// `Target::Relay`: byte ricevuti e non ancora passati al client.
    pub relay: Vec<u8>,
    /// Silenzio massimo del server prima di rinunciare (ms; 0 = 30 s, un inoltro 4 ore).
    pub quiet_ms: i64,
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
    /// Byte già scaricati alla creazione (ripresa dopo un riavvio: la velocità conta il resto).
    start_bytes: u64,
    /// Ripresa: tentativi di fila senza progressi, byte a cui era arrivato l'ultimo, prossimo
    /// tentativo, byte da scartare (server che riparte da capo), errore del server passeggero
    /// (5xx, 429, 408), messaggi per il registro.
    tries: usize,
    mark: u64,
    retry_at: Option<Instant>,
    /// Istante dell'ultimo giro (per i secondi al prossimo tentativo nella pagina).
    last_poll: Instant,
    skip: u64,
    transient: bool,
    log: Vec<String>,
    /// Pezzi successivi di un modello diviso (vanno nel punto di ripresa).
    pub parts: Vec<Part>,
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
            method: "GET",
            req_body: Vec::new(),
            tls_cfg: None,
            relay: Vec::new(),
            quiet_ms: 0,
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
            start_bytes: 0,
            tries: 0,
            mark: 0,
            retry_at: None,
            last_poll: now,
            skip: 0,
            transient: false,
            log: Vec::new(),
            parts: Vec::new(),
        })
    }

    /// Richiesta con metodo, corpo e TLS scelti (cluster): `tls` = configurazione del client e
    /// nome da controllare nel certificato.
    pub fn request(
        method: &'static str,
        url: &str,
        extra_headers: &str,
        body: Vec<u8>,
        target: Target,
        tls: Option<(alloc::sync::Arc<rustls::ClientConfig>, String)>,
        now: Instant,
    ) -> Result<Fetch, String> {
        let mut f = Fetch::new(url, extra_headers, target, now)?;
        f.method = method;
        f.req_body = body;
        f.tls_cfg = tls;
        Ok(f)
    }

    pub fn is_relay(&self) -> bool {
        matches!(self.target, Target::Relay)
    }

    /// Scaricamento interrotto da un riavvio, dal punto di ripresa salvato sull'SSD: parte al
    /// primo giro della rete con una richiesta `Range`.
    pub fn from_point(p: Point, saver: Saver, now: Instant) -> Result<Fetch, (String, Saver)> {
        let mut f = match Fetch::new(&p.url, "", Target::File { name: p.name.clone(), expected_sha256: p.sha.clone() }, now) {
            Ok(f) => f,
            Err(e) => return Err((e, saver)),
        };
        if p.written % DISK_BUF as u64 != 0 {
            return Err((String::from("punto di ripresa non valido"), saver));
        }
        let Some(buf) = crate::phys::alloc(DISK_BUF as u64, 4096, None) else {
            return Err((String::from("memoria insufficiente per il buffer dell'SSD"), saver));
        };
        f.disk = Some(DiskOut { off: saver.off, buf, fill: 0, written: p.written, saver, saved: p.written });
        f.sha = Sha256::resume(p.h, p.written);
        f.received = p.written;
        f.start_bytes = p.written;
        f.mark = p.written;
        f.total = Some(p.total);
        f.parts = p.parts;
        f.state = State::Waiting;
        f.retry_at = Some(now);
        Ok(f)
    }

    /// Annulla uno scaricamento (anche in attesa di un nuovo tentativo).
    pub fn cancel(&mut self, sockets: &mut SocketSet<'static>) {
        if self.active() {
            self.fail(sockets, String::from("download annullato"));
        }
    }

    pub fn active(&self) -> bool {
        !matches!(self.state, State::Done | State::Failed)
    }

    pub fn is_file(&self) -> bool {
        matches!(self.target, Target::File { .. })
    }

    fn close_socket(&mut self, sockets: &mut SocketSet<'static>) {
        if let Some(h) = self.tcp.take() {
            // Il reset parte al prossimo giro della rete: il socket si toglie solo dopo
            // (`Stack::poll`). Togliendolo subito, l'altra parte non sapeva mai che la
            // connessione era finita e, se è un all.llm, teneva occupato per sempre uno dei
            // suoi posti (02/01/2027: la porta 443 di un PC del cluster piena dopo 8
            // richieste di stato).
            sockets.get_mut::<tcp::Socket>(h).abort();
            CLOSED.lock().push(h);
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
            d.saver.discard();
            crate::phys::free(d.buf, DISK_BUF as u64);
        }
    }

    /// Errore della rete (o del server, passeggero): un file già cominciato aspetta e
    /// riprova da dove era arrivato; il resto fallisce.
    fn net_error(&mut self, sockets: &mut SocketSet<'static>, now: Instant, why: String) {
        if !self.is_file() || self.total.is_none() {
            return self.fail(sockets, why);
        }
        self.close_socket(sockets);
        if self.received > self.mark {
            self.tries = 0;
            self.mark = self.received;
        }
        if self.tries >= RETRY_S.len() {
            let why = format!("{} ({} tentativi senza progressi)", why, RETRY_S.len());
            return self.fail(sockets, why);
        }
        let wait = RETRY_S[self.tries];
        self.tries += 1;
        self.retry_at = Some(now + smoltcp::time::Duration::from_secs(wait));
        self.state = State::Waiting;
        self.log.push(format!(
            "  \x1b[93m[ !! ]\x1b[0m Download interrotto ({}) a {} MiB su {}: nuovo tentativo fra {} s ({} di {})",
            why,
            self.received >> 20,
            self.total.unwrap_or(0) >> 20,
            wait,
            self.tries,
            RETRY_S.len()
        ));
        self.error = why;
    }

    /// Nuovo tentativo: di nuovo dall'indirizzo di partenza, con `Range` dal punto raggiunto.
    fn restart(&mut self, sockets: &mut SocketSet<'static>, dns_socket: SocketHandle, now: Instant) {
        if let Some(q) = self.dns_query.take() {
            sockets.get_mut::<dns::Socket>(dns_socket).cancel_query(q);
        }
        match parse_url(&self.origin) {
            Ok(u) => self.u = u,
            Err(e) => return self.fail(sockets, e),
        }
        self.url = self.origin.clone();
        self.state = State::Resolving;
        self.ip = None;
        self.redirects = 0;
        self.header.clear();
        self.status = 0;
        self.chunked = false;
        self.chunk_left = None;
        self.chunk_line.clear();
        self.skip = 0;
        self.transient = false;
        self.retry_at = None;
        self.last_activity = now;
        self.rate_at = now;
        self.rate_bytes = self.received;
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
            Target::Relay => {
                self.relay.extend_from_slice(data);
                self.received += data.len() as u64;
            }
            Target::File { name, expected_sha256 } => {
                // Server che ha ricominciato da capo invece di riprendere: i byte già avuti.
                let mut data = data;
                if self.skip > 0 {
                    let s = (self.skip as usize).min(data.len());
                    data = &data[s..];
                    self.skip -= s as u64;
                }
                let total = self.total.unwrap_or(0);
                let n = data.len().min((total - self.received) as usize);
                match self.disk.as_mut() {
                    Some(d) => {
                        // Lo SHA-256 avanza con il buffer: dopo ogni scrittura il suo stato è
                        // quello dei byte sull'SSD (serve al punto di ripresa).
                        let mut src = &data[..n];
                        while !src.is_empty() {
                            let k = src.len().min(DISK_BUF - d.fill);
                            unsafe { core::ptr::copy_nonoverlapping(src.as_ptr(), (d.buf + d.fill as u64) as *mut u8, k) };
                            self.sha.update(&src[..k]);
                            d.fill += k;
                            src = &src[k..];
                            if d.fill == DISK_BUF {
                                crate::disco::archive_write(d.off + d.written, d.buf, DISK_BUF)?;
                                d.written += DISK_BUF as u64;
                                d.fill = 0;
                                if d.written - d.saved >= ripresa::EVERY {
                                    if let Some((h, _)) = self.sha.export() {
                                        let p = Point {
                                            url: self.origin.clone(),
                                            name: name.clone(),
                                            sha: expected_sha256.clone(),
                                            total,
                                            written: d.written,
                                            h,
                                            parts: self.parts.clone(),
                                        };
                                        // I dati vanno sulla memoria permanente prima del punto.
                                        if let Err(e) = crate::disco::archive_flush().and_then(|_| d.saver.save(&p)) {
                                            self.log.push(format!("  \x1b[93m[ !! ]\x1b[0m Punto di ripresa del download non salvato: {}", e));
                                        }
                                    }
                                    d.saved = d.written;
                                }
                            }
                        }
                    }
                    None => {
                        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), (self.dest + self.received) as *mut u8, n) };
                        self.sha.update(&data[..n]);
                    }
                }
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
        // Inoltro: niente da interpretare, i byte vanno al client così come sono.
        if self.is_relay() {
            if !data.is_empty() {
                self.state = State::Body;
                self.body_bytes(data)?;
            }
            return Ok(false);
        }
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
            let mut range = None;
            for l in lines {
                let Some((k, v)) = l.split_once(':') else { continue };
                let (k, v) = (k.trim(), v.trim());
                if k.eq_ignore_ascii_case("content-length") {
                    length = v.parse::<u64>().ok();
                } else if k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") {
                    self.chunked = true;
                } else if k.eq_ignore_ascii_case("location") {
                    location = Some(String::from(v));
                } else if k.eq_ignore_ascii_case("content-range") {
                    range = Some(String::from(v));
                }
            }
            if matches!(self.status, 301 | 302 | 303 | 307 | 308) {
                let loc = location.ok_or_else(|| String::from("redirect senza destinazione"))?;
                self.redirect(sockets, &loc)?;
                return Ok(false);
            }
            // Ripresa di un file già cominciato (dimensione nota dalla prima risposta).
            if let (Some(total), true) = (self.total, self.is_file()) {
                match self.status {
                    206 => {
                        // Content-Range: bytes primo-ultimo/totale
                        let want = format!("bytes {}-{}/{}", self.received, total - 1, total);
                        if range.as_deref().map(str::trim) != Some(want.as_str()) {
                            return Err(format!("il server ha ripreso da un punto diverso ({})", range.as_deref().unwrap_or("-")));
                        }
                        self.log.push(format!("         Download ripreso da {} MiB su {} (richiesta Range)", self.received >> 20, total >> 20));
                    }
                    200 => {
                        if length != Some(total) {
                            return Err(format!("il file sul server è cambiato ({} byte invece di {})", length.unwrap_or(0), total));
                        }
                        self.skip = self.received;
                        self.log.push(format!(
                            "         Download ripreso: il server riparte da capo, scarto i primi {} MiB",
                            self.received >> 20
                        ));
                    }
                    s => {
                        self.transient = matches!(s, 408 | 429 | 500..=599);
                        return Err(format!("risposta del server: {}", first));
                    }
                }
                self.state = State::Body;
                return self.plain(sockets, &rest);
            }
            if self.status != 200 {
                self.transient = self.is_file() && matches!(self.status, 408 | 429 | 500..=599);
                return Err(format!("risposta del server: {}", first));
            }
            self.total = length;
            if let Target::File { name, .. } = &self.target {
                let len = length.ok_or_else(|| String::from("il server non indica la dimensione del file"))?;
                let gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64).replace('.', ",");
                // I modelli vanno nell'archivio dell'SSD, se c'è (restano dopo un riavvio).
                // Lo spazio entra subito nella tabella con un segnaposto e il punto di ripresa
                // (`net::ripresa`): un riavvio a metà non fa ricominciare da capo.
                if name.to_ascii_lowercase().ends_with(".gguf") && crate::disco::archive_ready() {
                    let mut saver = Saver::create(len)?;
                    let Some(buf) = crate::phys::alloc(DISK_BUF as u64, 4096, None) else {
                        saver.discard();
                        return Err(String::from("memoria insufficiente per il buffer dell'SSD"));
                    };
                    let p = Point {
                        url: self.origin.clone(),
                        name: name.clone(),
                        sha: match &self.target {
                            Target::File { expected_sha256, .. } => expected_sha256.clone(),
                            _ => None,
                        },
                        total: len,
                        written: 0,
                        h: Sha256::new().export().map(|(h, _)| h).unwrap_or([0; 8]),
                        parts: self.parts.clone(),
                    };
                    if let Err(e) = saver.save(&p) {
                        self.log.push(format!("  \x1b[93m[ !! ]\x1b[0m Punto di ripresa del download non salvato: {}", e));
                    }
                    self.disk = Some(DiskOut { off: saver.off, buf, fill: 0, written: 0, saver, saved: 0 });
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
            // Risposta senza corpo (Content-Length: 0): già finita. Prima si aspettava un byte
            // che non arrivava mai e la chiusura dell'altra parte diventava un errore.
            if self.total == Some(0) && !self.chunked {
                return Ok(true);
            }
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
                d.saver.finish();
                d.off
            });
            let secs = ((now - self.started).total_micros() as f64 / 1e6).max(1e-6);
            let verified = if expected_sha256.as_ref().is_some_and(|e| !e.is_empty()) { ", verificato" } else { "" };
            let from = if self.start_bytes > 0 { format!(", ripreso da {} MiB", self.start_bytes >> 20) } else { String::new() };
            events.push(format!(
                "  \x1b[92m[ ok ]\x1b[0m Scaricato {} ({} MiB{}: {} MiB in {:.1} s, {:.0} MB/s{}) - SHA-256 {}{}",
                name,
                total >> 20,
                from,
                (total - self.start_bytes) >> 20,
                secs,
                (total - self.start_bytes) as f64 / secs / 1e6,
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
        self.last_poll = now;
        self.step(iface, sockets, dns_socket, local_port, now, events);
        events.append(&mut self.log);
    }

    fn step(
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
        if self.state == State::Waiting {
            if self.retry_at.is_some_and(|t| now < t) {
                return;
            }
            self.restart(sockets, dns_socket, now);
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
        // Un inoltro aspetta anche a lungo: l'altro PC risponde solo a domanda elaborata (una
        // domanda da centinaia di migliaia di token richiede minuti).
        let quiet_ms = if self.quiet_ms > 0 {
            self.quiet_ms
        } else if self.is_relay() {
            4 * 3600 * 1000
        } else {
            30_000
        };
        if (now - self.last_activity).total_millis() as i64 > quiet_ms {
            self.net_error(sockets, now, String::from("nessuna risposta dal server per 30 secondi"));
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
                        Err(e) => return self.net_error(sockets, now, format!("DNS non disponibile: {:?}", e)),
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
                                return self.net_error(sockets, now, format!("nessun indirizzo IPv4 per {}", self.u.host));
                            }
                        }
                        Err(dns::GetQueryResultError::Pending) => {}
                        Err(_) => {
                            self.dns_query = None;
                            return self.net_error(sockets, now, format!("nome non trovato: {}", self.u.host));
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
                    return self.net_error(sockets, now, format!("connessione non avviata: {:?}", e));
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
                return self.net_error(sockets, now, format!("connessione a {}:{} non riuscita", self.u.host, self.u.port));
            }
            if !s.may_send() {
                return;
            }
            // Ripresa di un file: dal byte a cui era arrivato.
            let range = if self.is_file() && self.received > 0 { format!("Range: bytes={}-\r\n", self.received) } else { String::new() };
            let length = if self.method != "GET" { format!("Content-Length: {}\r\n", self.req_body.len()) } else { String::new() };
            let req = format!(
                "{} {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: all.llm/{}\r\nAccept: */*\r\nConnection: close\r\n{}{}{}\r\n",
                self.method,
                self.u.path,
                self.u.host,
                crate::VERSION,
                range,
                length,
                self.extra_headers
            );
            let mut out = req.into_bytes();
            out.extend_from_slice(&self.req_body);
            if self.u.https {
                let t = match &self.tls_cfg {
                    Some((cfg, name)) => Tls::with_config(cfg.clone(), name),
                    None => Tls::new(&self.u.host),
                };
                match t {
                    Ok(mut t) => {
                        t.write(&out);
                        t.process();
                        self.tls = Some(t);
                    }
                    Err(e) => return self.fail(sockets, e),
                }
            } else {
                self.pending_out.extend_from_slice(&out);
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
                    return self.net_error(sockets, now, e);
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
                Err(e) if self.transient => return self.net_error(sockets, now, e),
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
            let complete_by_close =
                (matches!(self.target, Target::Memory { .. }) && self.total.is_none() && !self.chunked) || self.is_relay();
            if complete_by_close {
                return self.complete(sockets, now, events);
            }
            let why = format!("connessione chiusa dopo {} byte su {}", self.received, self.total.unwrap_or(0));
            return self.net_error(sockets, now, why);
        }
        if peer_closed && self.state == State::Headers && !s.is_open() {
            self.net_error(sockets, now, String::from("connessione chiusa prima della risposta"));
        }
    }

    /// Stato per la pagina web.
    pub fn json(&self) -> String {
        let stato = match self.state {
            State::Resolving => "ricerca del server",
            State::Connecting => "connessione",
            State::Headers => "intestazione",
            State::Body => "in corso",
            State::Waiting => "in attesa",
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
             \"velocita_bps\":{:.0},\"media_bps\":{:.0},\"secondi\":{:.1},\"riprova_s\":{}}}",
            super::http::json_escape(&self.origin),
            stato,
            self.received,
            self.total.unwrap_or(0),
            self.sha_hex,
            super::http::json_escape(&self.error),
            super::http::json_escape(&crate::lingua::en(&self.error).unwrap_or_else(|| self.error.clone())),
            if self.active() { self.rate } else { avg },
            avg,
            secs,
            match (self.state, self.retry_at) {
                (State::Waiting, Some(t)) => format!("{}", (t - self.last_poll).total_millis() / 1000),
                _ => String::from("null"),
            }
        )
    }
}
