//! HTTP/1.1 minimo: server per l'interfaccia web e l'API, client per
//! scaricare file (modelli) direttamente nella memoria per i modelli.

use crate::sha256::{self, Sha256};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use smoltcp::iface::{Interface, SocketHandle, SocketSet};
use smoltcp::socket::tcp;
use smoltcp::time::Instant;
use smoltcp::wire::Ipv4Address;
use spin::Mutex;

pub fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

// ---------------------------------------------------------------------------
// File in memoria (scaricati)
// ---------------------------------------------------------------------------

#[derive(Clone)]
#[allow(dead_code)] // `addr` servirà al caricamento dei modelli (fase 2)
pub struct MemFile {
    pub name: String,
    pub addr: u64,
    pub len: u64,
    pub sha256: String,
}

pub static FILES: Mutex<Vec<MemFile>> = Mutex::new(Vec::new());

pub fn files_json() -> String {
    let files = FILES.lock();
    let items: Vec<String> = files
        .iter()
        .map(|f| format!("{{\"nome\":\"{}\",\"byte\":{},\"sha256\":\"{}\"}}", json_escape(&f.name), f.len, f.sha256))
        .collect();
    format!("[{}]", items.join(","))
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

pub enum Action {
    Download(String),
    /// Carica un modello già scaricato (nome del file).
    Load(String),
    /// Richiesta di chat (OpenAI): la risposta arriva più tardi su `conn`.
    Chat { conn: usize, epoch: u64, body: Vec<u8> },
}

struct Conn {
    handle: SocketHandle,
    req: Vec<u8>,
    resp: Vec<u8>,
    sent: usize,
    /// Cambia a ogni nuova connessione: una risposta ritardata non deve finire
    /// a un altro client.
    epoch: u64,
    waiting: bool,
}

/// Risposta immediata o rimandata (la produrrà il ciclo principale).
enum Reply {
    Now(Vec<u8>),
    Later,
}

/// Informazioni sul modello caricato, aggiornate dal modulo AI (senza lock
/// sul motore: la pagina di stato deve rispondere anche durante la generazione).
pub static MODEL_INFO: Mutex<Option<String>> = Mutex::new(None);
pub static MODEL_NAME: Mutex<Option<String>> = Mutex::new(None);

pub struct Server {
    conns: Vec<Conn>,
    port: u16,
}

const PAGE: &str = include_str!("pagina.html");

fn response(code: &str, ctype: &str, body: &[u8]) -> Vec<u8> {
    let mut r = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        code,
        ctype,
        body.len()
    )
    .into_bytes();
    r.extend_from_slice(body);
    r
}

fn find(h: &[u8], needle: &[u8]) -> Option<usize> {
    h.windows(needle.len()).position(|w| w == needle)
}

/// Richiesta completa? Restituisce (metodo, percorso, corpo).
fn parse(req: &[u8]) -> Option<(String, String, Vec<u8>)> {
    let end = find(req, b"\r\n\r\n")?;
    let head = core::str::from_utf8(&req[..end]).ok()?;
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split(' ');
    let method = String::from(first.next()?);
    let path = String::from(first.next()?);
    let mut len = 0usize;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let body_start = end + 4;
    if req.len() < body_start + len {
        return None; // corpo non ancora arrivato tutto
    }
    Some((method, path, req[body_start..body_start + len].to_vec()))
}

fn body_text_or_field(body: &[u8], field: &str) -> String {
    let text = core::str::from_utf8(body).unwrap_or("").trim();
    if text.starts_with('{') {
        crate::json::parse(text)
            .ok()
            .and_then(|j| j.get(field).and_then(|v| v.as_str()).map(String::from))
            .unwrap_or_default()
    } else {
        String::from(text)
    }
}

pub fn raw_response(code: &str, ctype: &str, body: &[u8]) -> Vec<u8> {
    response(code, ctype, body)
}

pub fn json_response(code: &str, body: &str) -> Vec<u8> {
    response(code, "application/json", body.as_bytes())
}

fn handle(method: &str, path: &str, body: &[u8], status: &str, conn: (usize, u64), actions: &mut Vec<Action>) -> Reply {
    Reply::Now(match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => response("200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
        ("GET", "/api/stato") => response("200 OK", "application/json", status.as_bytes()),
        ("POST", "/api/carica") => {
            let name = body_text_or_field(body, "file");
            if FILES.lock().iter().any(|f| f.name == name) {
                actions.push(Action::Load(name));
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("404 Not Found", "{\"ok\":false,\"errore\":\"file non trovato: scaricalo prima\"}")
            }
        }
        ("GET", "/v1/models") => {
            let data = match MODEL_NAME.lock().as_ref() {
                Some(n) => format!("[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"all.llm\"}}]", json_escape(n)),
                None => String::from("[]"),
            };
            json_response("200 OK", &format!("{{\"object\":\"list\",\"data\":{}}}", data))
        }
        ("POST", "/v1/chat/completions") => {
            if MODEL_NAME.lock().is_none() {
                json_response("503 Service Unavailable", "{\"error\":{\"message\":\"nessun modello caricato\"}}")
            } else {
                actions.push(Action::Chat { conn: conn.0, epoch: conn.1, body: body.to_vec() });
                return Reply::Later;
            }
        }
        ("POST", "/api/scarica") => {
            // Corpo: l'URL, come testo semplice oppure JSON {"url": "..."}.
            let text = core::str::from_utf8(body).unwrap_or("").trim();
            let url = if text.starts_with('{') {
                text.split("\"url\"")
                    .nth(1)
                    .and_then(|r| r.split('"').nth(1))
                    .map(String::from)
                    .unwrap_or_default()
            } else {
                String::from(text)
            };
            if url.starts_with("http://") {
                actions.push(Action::Download(url));
                response("202 Accepted", "application/json", b"{\"ok\":true}")
            } else {
                response("400 Bad Request", "application/json", b"{\"ok\":false,\"errore\":\"serve un URL http://\"}")
            }
        }
        _ => response("404 Not Found", "text/plain; charset=utf-8", "Pagina non trovata".as_bytes()),
    })
}

impl Server {
    pub fn new(sockets: &mut SocketSet<'static>, port: u16, n: usize) -> Self {
        let conns = (0..n)
            .map(|_| {
                let s = tcp::Socket::new(
                    tcp::SocketBuffer::new(vec![0u8; 16 * 1024]),
                    tcp::SocketBuffer::new(vec![0u8; 64 * 1024]),
                );
                Conn { handle: sockets.add(s), req: Vec::new(), resp: Vec::new(), sent: 0, epoch: 0, waiting: false }
            })
            .collect();
        Server { conns, port }
    }

    /// Consegna una risposta rimandata (se il client è ancora quello).
    pub fn respond(&mut self, conn: usize, epoch: u64, resp: Vec<u8>) {
        if let Some(c) = self.conns.get_mut(conn) {
            if c.epoch == epoch && c.waiting {
                c.resp = resp;
                c.sent = 0;
                c.waiting = false;
            }
        }
    }

    pub fn poll(&mut self, sockets: &mut SocketSet<'static>, status: &str, actions: &mut Vec<Action>) {
        for (idx, c) in self.conns.iter_mut().enumerate() {
            let s = sockets.get_mut::<tcp::Socket>(c.handle);
            if !s.is_open() {
                if !c.req.is_empty() || c.waiting || !c.resp.is_empty() {
                    c.epoch += 1;
                }
                c.req.clear();
                c.resp.clear();
                c.sent = 0;
                c.waiting = false;
                let _ = s.listen(self.port);
                continue;
            }
            if c.waiting {
                continue;
            }
            if c.resp.is_empty() {
                if s.can_recv() {
                    let _ = s.recv(|b| {
                        c.req.extend_from_slice(b);
                        (b.len(), ())
                    });
                }
                if let Some((m, p, body)) = parse(&c.req) {
                    match handle(&m, &p, &body, status, (idx, c.epoch), actions) {
                        Reply::Now(r) => c.resp = r,
                        Reply::Later => c.waiting = true,
                    }
                    c.sent = 0;
                } else if c.req.len() > 64 * 1024 {
                    c.resp = response("413 Payload Too Large", "text/plain", b"Richiesta troppo grande");
                    c.sent = 0;
                } else if !s.may_recv() && !c.req.is_empty() {
                    s.abort();
                    continue;
                }
            }
            if !c.resp.is_empty() && c.sent < c.resp.len() && s.can_send() {
                if let Ok(n) = s.send_slice(&c.resp[c.sent..]) {
                    c.sent += n;
                }
                if c.sent == c.resp.len() {
                    s.close();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Client: download nella memoria per i modelli
// ---------------------------------------------------------------------------

#[derive(PartialEq, Eq, Clone, Copy)]
enum DlState {
    Connecting,
    Headers,
    Body,
    Done,
    Failed,
}

pub struct Download {
    url: String,
    host: String,
    path: String,
    handle: SocketHandle,
    state: DlState,
    header: Vec<u8>,
    total: u64,
    received: u64,
    dest: u64,
    sha: Sha256,
    sha_hex: String,
    started: Instant,
    finished: Option<Instant>,
    error: String,
}

fn parse_url(url: &str) -> Result<(Ipv4Address, u16, String, String), String> {
    let rest = url.strip_prefix("http://").ok_or("solo URL http:// per ora")?;
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = match hostport.split_once(':') {
        Some((h, p)) => (h, p.parse::<u16>().map_err(|_| "porta non valida")?),
        None => (hostport, 80),
    };
    let ip: Ipv4Address = host.parse().map_err(|_| "per ora serve un indirizzo IP (DNS non ancora attivo)")?;
    Ok((ip, port, String::from(path), String::from(hostport)))
}

impl Download {
    pub fn start(
        url: &str,
        iface: &mut Interface,
        sockets: &mut SocketSet<'static>,
        local_port: u16,
        now: Instant,
    ) -> Result<Download, String> {
        let (ip, port, path, host) = parse_url(url)?;
        // Finestra TCP contenuta (512 KiB): deve stare nell'anello di ricezione
        // della scheda, altrimenti a 2,5 Gbit/s i pacchetti in eccesso vengono
        // scartati e il recupero (senza SACK) diventa lentissimo.
        let mut s = tcp::Socket::new(
            tcp::SocketBuffer::new(vec![0u8; 512 * 1024]),
            tcp::SocketBuffer::new(vec![0u8; 4096]),
        );
        s.connect(iface.context(), (ip, port), local_port).map_err(|e| format!("{:?}", e))?;
        Ok(Download {
            url: String::from(url),
            host,
            path,
            handle: sockets.add(s),
            state: DlState::Connecting,
            header: Vec::new(),
            total: 0,
            received: 0,
            dest: 0,
            sha: Sha256::new(),
            sha_hex: String::new(),
            started: now,
            finished: None,
            error: String::new(),
        })
    }

    pub fn active(&self) -> bool {
        matches!(self.state, DlState::Connecting | DlState::Headers | DlState::Body)
    }

    fn fail(&mut self, sockets: &mut SocketSet<'static>, why: String, events: &mut Vec<String>) {
        self.state = DlState::Failed;
        sockets.get_mut::<tcp::Socket>(self.handle).abort();
        if self.dest != 0 {
            crate::phys::free(self.dest, self.total);
            self.dest = 0;
        }
        events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download fallito ({}): {}", self.url, why));
        self.error = why;
    }

    fn body(&mut self, data: &[u8]) -> usize {
        let n = data.len().min((self.total - self.received) as usize);
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), (self.dest + self.received) as *mut u8, n);
        }
        self.sha.update(&data[..n]);
        self.received += n as u64;
        n
    }

    pub fn poll(&mut self, sockets: &mut SocketSet<'static>, now: Instant, events: &mut Vec<String>) {
        let s = sockets.get_mut::<tcp::Socket>(self.handle);
        match self.state {
            DlState::Connecting => {
                if s.may_send() {
                    let req = format!(
                        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: all.llm/{}\r\nConnection: close\r\n\r\n",
                        self.path,
                        self.host,
                        crate::VERSION
                    );
                    let _ = s.send_slice(req.as_bytes());
                    self.state = DlState::Headers;
                } else if !s.is_open() || (now - self.started).total_millis() > 10_000 {
                    self.fail(sockets, String::from("connessione non riuscita"), events);
                }
            }
            DlState::Headers => {
                if s.can_recv() {
                    let _ = s.recv(|b| {
                        self.header.extend_from_slice(b);
                        (b.len(), ())
                    });
                }
                if let Some(end) = find(&self.header, b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&self.header[..end]).into_owned();
                    let code = head.split(' ').nth(1).unwrap_or("");
                    if code != "200" {
                        let line = String::from(head.lines().next().unwrap_or(""));
                        self.fail(sockets, format!("risposta del server: {}", line), events);
                        return;
                    }
                    let len = head
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim().eq_ignore_ascii_case("content-length").then(|| v.trim().parse::<u64>().ok())?
                        })
                        .unwrap_or(0);
                    if len == 0 {
                        self.fail(sockets, String::from("il server non indica la dimensione del file"), events);
                        return;
                    }
                    let Some(dest) = crate::phys::alloc(len, 2 << 20, None) else {
                        self.fail(sockets, format!("memoria insufficiente per {} byte", len), events);
                        return;
                    };
                    self.total = len;
                    self.dest = dest;
                    self.state = DlState::Body;
                    let rest = self.header[end + 4..].to_vec();
                    self.body(&rest);
                    events.push(format!(
                        "         Download in corso: {} ({} MiB) nella memoria a {:#x}",
                        self.path,
                        len >> 20,
                        dest
                    ));
                } else if !s.may_recv() {
                    self.fail(sockets, String::from("connessione chiusa durante l'intestazione"), events);
                }
            }
            DlState::Body => {
                let s = sockets.get_mut::<tcp::Socket>(self.handle);
                while s.can_recv() && self.received < self.total {
                    let r = s.recv(|b| {
                        let n = self.body(b);
                        (n, n)
                    });
                    if !matches!(r, Ok(n) if n > 0) {
                        break;
                    }
                }
                if self.received >= self.total {
                    s.close();
                    self.state = DlState::Done;
                    self.finished = Some(now);
                    self.sha_hex = sha256::hex(&core::mem::take(&mut self.sha).finish());
                    let secs = ((now - self.started).total_micros() as f64 / 1e6).max(1e-6);
                    let name = String::from(self.path.rsplit('/').next().unwrap_or(&self.path));
                    FILES.lock().push(MemFile { name, addr: self.dest, len: self.total, sha256: self.sha_hex.clone() });
                    events.push(format!(
                        "  \x1b[92m[ ok ]\x1b[0m Scaricato {} ({} MiB in {:.1} s, {:.0} MB/s) - SHA-256 {}",
                        self.path,
                        self.total >> 20,
                        secs,
                        self.total as f64 / secs / 1e6,
                        self.sha_hex
                    ));
                } else if !s.may_recv() {
                    let why = format!("connessione chiusa dopo {} byte su {}", self.received, self.total);
                    self.fail(sockets, why, events);
                }
            }
            DlState::Done | DlState::Failed => {}
        }
    }

    pub fn json(&self) -> String {
        let stato = match self.state {
            DlState::Connecting => "connessione",
            DlState::Headers => "intestazione",
            DlState::Body => "in corso",
            DlState::Done => "completato",
            DlState::Failed => "fallito",
        };
        format!(
            "{{\"url\":\"{}\",\"stato\":\"{}\",\"byte\":{},\"totale\":{},\"sha256\":\"{}\",\"errore\":\"{}\"}}",
            json_escape(&self.url),
            stato,
            self.received,
            self.total,
            self.sha_hex,
            json_escape(&self.error)
        )
    }
}
