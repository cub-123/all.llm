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

/// Formato di API di una richiesta di generazione.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Api {
    /// POST /v1/chat/completions
    OpenAiChat,
    /// POST /api/chat (Ollama)
    OllamaChat,
    /// POST /api/generate (Ollama)
    OllamaGenerate,
}

pub enum Action {
    Download(String),
    /// Carica un modello già scaricato (nome del file).
    Load(String),
    /// Richiesta di generazione: la risposta arriva più tardi su `conn`.
    Chat { conn: usize, epoch: u64, body: Vec<u8>, api: Api },
}

struct Conn {
    handle: SocketHandle,
    port: u16,
    req: Vec<u8>,
    resp: Vec<u8>,
    sent: usize,
    /// Cambia a ogni nuova connessione: una risposta ritardata non deve finire
    /// a un altro client.
    epoch: u64,
    waiting: bool,
    /// Risposta a flusso (SSE o NDJSON): la connessione resta aperta finché
    /// il generatore non chiama `stream_end`.
    streaming: bool,
    stream_done: bool,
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
}

const PAGE: &str = include_str!("pagina.html");

/// Intestazioni comuni: CORS aperto (le API sono pensate per la rete locale).
const COMMON: &str = "Connection: close\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n";

fn response(code: &str, ctype: &str, body: &[u8]) -> Vec<u8> {
    let mut r = format!("HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}\r\n", code, ctype, body.len(), COMMON)
        .into_bytes();
    r.extend_from_slice(body);
    r
}

/// Intestazione di una risposta a flusso (senza Content-Length: finisce con la chiusura).
pub fn stream_header(ctype: &str) -> Vec<u8> {
    format!("HTTP/1.1 200 OK\r\nContent-Type: {}\r\n{}\r\n", ctype, COMMON).into_bytes()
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
    let path = String::from(first.next()?.split('?').next().unwrap_or("/"));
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

pub fn json_response(code: &str, body: &str) -> Vec<u8> {
    response(code, "application/json", body.as_bytes())
}

/// Nome di modello per le API (nome del file senza `.gguf`).
pub fn model_id(file: &str) -> &str {
    file.strip_suffix(".gguf").unwrap_or(file)
}

/// Elenco dei modelli scaricati nel formato di Ollama (/api/tags).
fn ollama_tags() -> String {
    let files = FILES.lock();
    let now = crate::sysinfo::rfc3339(crate::sysinfo::unix_now());
    let items: Vec<String> = files
        .iter()
        .filter(|f| f.name.ends_with(".gguf"))
        .map(|f| {
            let id = json_escape(model_id(&f.name));
            format!(
                "{{\"name\":\"{id}\",\"model\":\"{id}\",\"modified_at\":\"{now}\",\"size\":{},\"digest\":\"{}\",\
                 \"details\":{{\"format\":\"gguf\",\"family\":\"\",\"parameter_size\":\"\",\"quantization_level\":\"\"}}}}",
                f.len,
                f.sha256
            )
        })
        .collect();
    format!("{{\"models\":[{}]}}", items.join(","))
}

fn handle(method: &str, path: &str, body: &[u8], status: &str, conn: (usize, u64), actions: &mut Vec<Action>) -> Reply {
    let later = |actions: &mut Vec<Action>, api: Api| {
        actions.push(Action::Chat { conn: conn.0, epoch: conn.1, body: body.to_vec(), api });
        Reply::Later
    };
    Reply::Now(match (method, path) {
        // Richieste preliminari CORS dei browser.
        ("OPTIONS", _) => {
            format!(
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                 Access-Control-Allow-Headers: *\r\nAccess-Control-Max-Age: 86400\r\n{}\r\n",
                COMMON
            )
            .into_bytes()
        }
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
        ("POST", "/api/scarica") => {
            // Corpo: l'URL, come testo semplice oppure JSON {"url": "..."}.
            let url = body_text_or_field(body, "url");
            if url.starts_with("http://") {
                actions.push(Action::Download(url));
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("400 Bad Request", "{\"ok\":false,\"errore\":\"serve un URL http://\"}")
            }
        }
        // --- OpenAI ---
        ("GET", "/v1/models") => {
            let data: Vec<String> = FILES
                .lock()
                .iter()
                .filter(|f| f.name.ends_with(".gguf"))
                .map(|f| format!("{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"all.llm\"}}", json_escape(model_id(&f.name))))
                .collect();
            json_response("200 OK", &format!("{{\"object\":\"list\",\"data\":[{}]}}", data.join(",")))
        }
        ("POST", "/v1/chat/completions") => return later(actions, Api::OpenAiChat),
        // --- Ollama ---
        ("GET", "/api/version") => json_response("200 OK", "{\"version\":\"0.9.0\"}"),
        ("GET", "/api/tags") => json_response("200 OK", &ollama_tags()),
        ("GET", "/api/ps") => {
            let items = match MODEL_NAME.lock().as_ref() {
                Some(n) => format!("{{\"name\":\"{n}\",\"model\":\"{n}\",\"size\":0,\"digest\":\"\",\"expires_at\":\"\"}}", n = json_escape(n)),
                None => String::new(),
            };
            json_response("200 OK", &format!("{{\"models\":[{}]}}", items))
        }
        ("POST", "/api/show") => json_response(
            "200 OK",
            "{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\",\"details\":{\"format\":\"gguf\"},\"model_info\":{},\"capabilities\":[\"completion\"]}",
        ),
        ("POST", "/api/chat") => return later(actions, Api::OllamaChat),
        ("POST", "/api/generate") => return later(actions, Api::OllamaGenerate),
        _ => response("404 Not Found", "text/plain; charset=utf-8", "Pagina non trovata".as_bytes()),
    })
}

impl Server {
    /// `ports`: (porta, connessioni contemporanee).
    pub fn new(sockets: &mut SocketSet<'static>, ports: &[(u16, usize)]) -> Self {
        let mut conns = Vec::new();
        for &(port, n) in ports {
            for _ in 0..n {
                let s = tcp::Socket::new(
                    tcp::SocketBuffer::new(vec![0u8; 32 * 1024]),
                    tcp::SocketBuffer::new(vec![0u8; 64 * 1024]),
                );
                conns.push(Conn {
                    handle: sockets.add(s),
                    port,
                    req: Vec::new(),
                    resp: Vec::new(),
                    sent: 0,
                    epoch: 0,
                    waiting: false,
                    streaming: false,
                    stream_done: false,
                });
            }
        }
        Server { conns }
    }

    fn conn(&mut self, conn: usize, epoch: u64) -> Option<&mut Conn> {
        self.conns.get_mut(conn).filter(|c| c.epoch == epoch)
    }

    /// Consegna una risposta rimandata (se il client è ancora quello).
    pub fn respond(&mut self, conn: usize, epoch: u64, resp: Vec<u8>) {
        if let Some(c) = self.conn(conn, epoch).filter(|c| c.waiting) {
            c.resp = resp;
            c.sent = 0;
            c.waiting = false;
        }
    }

    /// Inizia una risposta a flusso. `false` se il client se n'è andato.
    pub fn stream_begin(&mut self, conn: usize, epoch: u64, header: Vec<u8>) -> bool {
        match self.conn(conn, epoch).filter(|c| c.waiting) {
            Some(c) => {
                c.resp = header;
                c.sent = 0;
                c.waiting = false;
                c.streaming = true;
                c.stream_done = false;
                true
            }
            None => false,
        }
    }

    /// Aggiunge dati alla risposta a flusso. `false` se il client se n'è andato.
    pub fn stream_push(&mut self, conn: usize, epoch: u64, data: &[u8]) -> bool {
        match self.conn(conn, epoch).filter(|c| c.streaming && !c.stream_done) {
            Some(c) => {
                // I byte già spediti non servono più.
                if c.sent > 64 * 1024 {
                    c.resp.drain(..c.sent);
                    c.sent = 0;
                }
                c.resp.extend_from_slice(data);
                true
            }
            None => false,
        }
    }

    pub fn stream_end(&mut self, conn: usize, epoch: u64) {
        if let Some(c) = self.conn(conn, epoch) {
            c.stream_done = true;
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
                c.streaming = false;
                c.stream_done = false;
                let _ = s.listen(c.port);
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
                    // Sulla porta di Ollama "/" risponde come Ollama.
                    let p = if c.port == 11434 && p == "/" { String::from("/ollama") } else { p };
                    let r = if p == "/ollama" {
                        Reply::Now(response("200 OK", "text/plain; charset=utf-8", b"Ollama is running"))
                    } else {
                        handle(&m, &p, &body, status, (idx, c.epoch), actions)
                    };
                    match r {
                        Reply::Now(r) => c.resp = r,
                        Reply::Later => c.waiting = true,
                    }
                    c.sent = 0;
                } else if c.req.len() > 1024 * 1024 {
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
            }
            if !c.resp.is_empty() && c.sent == c.resp.len() && (!c.streaming || c.stream_done) && s.may_send() {
                s.close();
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
