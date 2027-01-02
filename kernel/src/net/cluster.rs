//! Più PC con all.llm insieme (cluster), primo passo: smistamento delle richieste.
//!
//! Ogni PC tiene i suoi modelli; qualsiasi PC fa da ingresso: elenca anche i modelli degli
//! altri (`/v1/models`, `/api/tags`) e manda ogni richiesta di un modello al PC che lo ha
//! (`route`), ripassando al client la risposta così come arriva, anche a flusso
//! (`fetch::Target::Relay`). Una conversazione resta sempre sullo stesso PC, quello scelto per
//! il suo modello: lì c'è la sua cache.
//!
//! Abbinamento (una volta per coppia di PC): sul PC A l'amministratore indica l'indirizzo di
//! B; A legge l'autorità di B e gli chiede un codice, che B mostra solo sul suo schermo con
//! l'impronta della sua autorità. L'amministratore controlla che l'impronta mostrata dalla
//! pagina di A sia quella sullo schermo di B e inserisce il codice: A lo manda a B in HTTPS
//! fidandosi solo di quell'autorità, insieme alla propria autorità e alla chiave con cui B lo
//! chiamerà; B risponde con la chiave con cui A chiamerà lui. Da lì ogni PC si fida solo
//! dell'autorità dell'altro (`tls::pinned_config`) e si presenta con la sua chiave
//! (`allmn-…`, salvata dall'altro solo come SHA-256): `accessi::identify` la riconosce come
//! un nodo del cluster, che può usare solo le API dei modelli e quelle del cluster.

use super::http::{self, json_escape};
use crate::json::{self, Json};
use crate::sha256::Sha256;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

pub const TOKEN_PREFIX: &str = "allmn-";
/// Intestazione delle richieste inoltrate da un altro PC: non si inoltrano di nuovo.
pub const HOP_HEADER: &str = "X-Allm-Inoltro";
/// Nome da controllare nel certificato dell'altro PC (c'è in quello di ogni all.llm).
pub const TLS_NAME: &str = "allm";
const ARCHIVE_NAME: &str = "impostazioni/cluster";
/// Ogni quanto si chiede lo stato agli altri PC (ms).
pub const POLL_MS: i64 = 5000;
/// Tentativi sbagliati prima di un codice nuovo.
const CODE_TRIES: u32 = 5;
/// Durata del codice di abbinamento (s).
const CODE_TTL_S: u64 = 600;

/// Un altro PC del cluster.
pub struct Peer {
    pub name: String,
    /// Indirizzo HTTPS ("ip" o "ip:porta").
    pub addr: String,
    /// Autorità dell'altro PC (DER), fissata all'abbinamento.
    ca: Vec<u8>,
    /// Chiave con cui ci presentiamo all'altro PC.
    pub token: String,
    /// SHA-256 della chiave con cui l'altro PC si presenta a noi.
    their: [u8; 32],
    // Stato (non salvato).
    pub reachable: bool,
    /// Secondi di funzionamento all'ultima risposta (0 = mai).
    pub seen_s: u64,
    pub error: String,
    /// File del modello caricato sull'altro PC.
    pub loaded: Option<String>,
    /// Modelli nel suo archivio: nome, byte, SHA-256.
    pub models: Vec<(String, u64, String)>,
    /// Pezzi dopo il primo dei modelli divisi in più file: nome e SHA-256 (per controllare che
    /// un altro PC abbia lo stesso modello prima di dividerlo con lui; non sono modelli da
    /// elencare).
    pub pieces: Vec<(String, String)>,
    /// Sta calcolando una parte di un modello di un PC del cluster: file e PC (lo smistamento
    /// lo salta).
    pub part: Option<(String, String)>,
    pub cfg: Option<Arc<rustls::ClientConfig>>,
    pub polling: bool,
}

pub static PEERS: Mutex<Vec<Peer>> = Mutex::new(Vec::new());
static DIRTY: AtomicBool = AtomicBool::new(false);
static SAVING: AtomicBool = AtomicBool::new(false);

/// Codice di abbinamento mostrato sullo schermo (codice, tentativi sbagliati, scadenza).
static CODE: Mutex<Option<(String, u32, u64)>> = Mutex::new(None);

/// Abbinamento avviato da questo PC: indirizzo dell'altro, indirizzo con cui l'altro ci
/// chiama, autorità letta dall'altro.
pub struct Pending {
    pub addr: String,
    pub mine: String,
    pub ca: Vec<u8>,
}

pub static PENDING: Mutex<Option<Pending>> = Mutex::new(None);

// --- Utilità ---

fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("generatore casuale hardware");
    b
}

fn sha(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

pub fn hex(b: &[u8]) -> String {
    crate::sha256::hex(b)
}

pub fn unhex(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return None;
    }
    (0..b.len() / 2).map(|i| u8::from_str_radix(core::str::from_utf8(&b[2 * i..2 * i + 2]).ok()?, 16).ok()).collect()
}

fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Impronta SHA-256 di un certificato (AA:BB:…), come quella della pagina e del registro.
pub fn fingerprint(der: &[u8]) -> String {
    sha(der).iter().map(|x| format!("{:02X}", x)).collect::<Vec<_>>().join(":")
}

fn new_token() -> String {
    format!("{}{}", TOKEN_PREFIX, hex(&random::<24>()))
}

/// Nome di questo PC nel cluster: `allm-xxxx` con le ultime cifre del MAC della scheda
/// principale, unico anche quando due PC si chiamano tutti e due `allm.local` (non si vedono
/// in mDNS); 0 = scheda non ancora pronta.
pub static MAC_TAIL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

pub fn my_name() -> String {
    format!("allm-{:04x}", MAC_TAIL.load(Ordering::Relaxed) & 0xffff)
}

/// Indirizzo valido per un altro PC: "ip" o "ip:porta" (IPv4).
pub fn valid_addr(a: &str) -> bool {
    let (host, port) = a.rsplit_once(':').unwrap_or((a, "443"));
    host.parse::<smoltcp::wire::Ipv4Address>().is_ok() && port.parse::<u16>().is_ok_and(|p| p > 0)
}

// --- Salvataggio ---

fn to_json(peers: &[Peer]) -> String {
    let items: Vec<String> = peers
        .iter()
        .map(|p| {
            format!(
                "{{\"nome\":\"{}\",\"indirizzo\":\"{}\",\"ca\":\"{}\",\"chiave\":\"{}\",\"loro\":\"{}\"}}",
                json_escape(&p.name),
                json_escape(&p.addr),
                hex(&p.ca),
                json_escape(&p.token),
                hex(&p.their)
            )
        })
        .collect();
    format!("{{\"versione\":1,\"nodi\":[{}]}}", items.join(","))
}

fn peer(name: String, addr: String, ca: Vec<u8>, token: String, their: [u8; 32]) -> Peer {
    let cfg = super::tls::pinned_config(&ca).ok();
    Peer {
        name,
        addr,
        ca,
        token,
        their,
        reachable: false,
        seen_s: 0,
        error: String::new(),
        loaded: None,
        models: Vec::new(),
        pieces: Vec::new(),
        part: None,
        cfg,
        polling: false,
    }
}

fn from_json(text: &str) -> Result<Vec<Peer>, String> {
    let j = json::parse(text)?;
    let mut out = Vec::new();
    for n in j.get("nodi").and_then(Json::as_arr).unwrap_or(&[]) {
        let s = |k: &str| String::from(n.get(k).and_then(Json::as_str).unwrap_or(""));
        let ca = unhex(&s("ca")).ok_or("autorità non valida")?;
        let their: [u8; 32] = unhex(&s("loro")).and_then(|v| v.try_into().ok()).ok_or("chiave non valida")?;
        out.push(peer(s("nome"), s("indirizzo"), ca, s("chiave"), their));
    }
    Ok(out)
}

/// All'avvio, dopo i dischi: i PC abbinati dall'SSD.
pub fn init() {
    let Some(b) = crate::disco::archive_get(ARCHIVE_NAME) else { return };
    match core::str::from_utf8(&b).map_err(|_| String::from("testo non valido")).and_then(from_json) {
        Ok(p) => {
            if !p.is_empty() {
                crate::ok!(
                    "Cluster: {} PC abbinati ({})",
                    p.len(),
                    p.iter().map(|x| format!("{} {}", x.name, x.addr)).collect::<Vec<_>>().join(", ")
                );
            }
            *PEERS.lock() = p;
        }
        Err(e) => crate::warn!("Cluster: elenco dei PC abbinati sull'SSD non leggibile ({})", e),
    }
}

/// Salva i PC abbinati cambiati (dal ciclo principale e da `net::poll`, come gli account).
pub fn save_pending() {
    let notes: Vec<String> = NOTES.try_lock().map(|mut n| core::mem::take(&mut *n)).unwrap_or_default();
    for n in notes {
        crate::info!("{}", n);
    }
    if !DIRTY.load(Ordering::Acquire) || SAVING.swap(true, Ordering::AcqRel) {
        return;
    }
    let text = match PEERS.try_lock() {
        Some(p) if DIRTY.swap(false, Ordering::AcqRel) => Some(to_json(&p)),
        _ => None,
    };
    if let Some(text) = text {
        if crate::disco::has_system() && crate::disco::archive_store(ARCHIVE_NAME, text.as_bytes()).is_err() {
            DIRTY.store(true, Ordering::Release);
        }
    }
    SAVING.store(false, Ordering::Release);
}

// --- Identificazione dei nodi ---

/// Nome del PC che si presenta con la chiave `key` (`None` se sconosciuta; `Err` se occupato).
pub fn node_of(key: &str) -> Result<Option<String>, ()> {
    let h = sha(key.as_bytes());
    let peers = PEERS.try_lock().ok_or(())?;
    Ok(peers.iter().find(|p| same(&p.their, &h)).map(|p| p.name.clone()))
}

// --- Stato ---

/// Stato di questo PC per gli altri (`GET /api/cluster/nodo`).
pub fn node_json() -> String {
    // Mentre calcola una parte di un modello di un altro PC, questo PC non serve altri modelli
    // (lo smistamento lo salta); l'elenco dei modelli serve comunque (stesso file per dividere).
    let part = crate::ai::part_info();
    let loaded = if part.is_some() { None } else { http::MODEL_FILE.try_lock().and_then(|m| m.clone()) };
    let models: Vec<String> = http::FILES
        .lock()
        .iter()
        .filter(|f| http::is_model_file(&f.name))
        .map(|f| format!("{{\"nome\":\"{}\",\"byte\":{},\"sha256\":\"{}\"}}", json_escape(&f.name), f.len, f.sha256))
        .collect();
    let pieces: Vec<String> = http::FILES
        .lock()
        .iter()
        .filter(|f| http::split_part(&f.name).is_some_and(|(k, _)| k > 1))
        .map(|f| format!("{{\"nome\":\"{}\",\"sha256\":\"{}\"}}", json_escape(&f.name), f.sha256))
        .collect();
    format!(
        "{{\"nome\":\"{}\",\"modello\":{},\"modelli\":[{}],\"pezzi\":[{}],\"parte\":{}}}",
        json_escape(&my_name()),
        loaded.map_or(String::from("null"), |m| format!("\"{}\"", json_escape(&m))),
        models.join(","),
        pieces.join(","),
        part.map_or(String::from("null"), |(f, pc)| format!("{{\"file\":\"{}\",\"per\":\"{}\"}}", json_escape(&f), json_escape(&pc)))
    )
}

/// Risposta di un altro PC a `GET /api/cluster/nodo`.
pub fn update(name: &str, body: Result<&[u8], String>) {
    let Some(mut peers) = PEERS.try_lock() else { return };
    let Some(p) = peers.iter_mut().find(|p| p.name == name) else { return };
    p.polling = false;
    let parsed = body.and_then(|b| json::parse(core::str::from_utf8(b).map_err(|_| String::from("risposta non valida"))?));
    match parsed {
        Ok(j) => {
            p.reachable = true;
            p.seen_s = crate::sysinfo::uptime_s().max(1);
            p.error.clear();
            p.loaded = j.get("modello").and_then(Json::as_str).map(String::from);
            p.part = j.get("parte").filter(|v| !matches!(v, Json::Null)).map(|v| {
                let s = |k: &str| String::from(v.get(k).and_then(Json::as_str).unwrap_or(""));
                (s("file"), s("per"))
            });
            p.models = j
                .get("modelli")
                .and_then(Json::as_arr)
                .unwrap_or(&[])
                .iter()
                .filter_map(|m| {
                    let n = m.get("nome").and_then(Json::as_str)?;
                    Some((String::from(n), m.get("byte").and_then(Json::as_f64).unwrap_or(0.0) as u64, String::from(m.get("sha256").and_then(Json::as_str).unwrap_or(""))))
                })
                .collect();
            p.pieces = j
                .get("pezzi")
                .and_then(Json::as_arr)
                .unwrap_or(&[])
                .iter()
                .filter_map(|m| Some((String::from(m.get("nome").and_then(Json::as_str)?), String::from(m.get("sha256").and_then(Json::as_str).unwrap_or("")))))
                .collect();
        }
        Err(e) => {
            p.reachable = false;
            p.error = e;
        }
    }
}

/// Stato del cluster per la pagina (`GET /api/cluster`).
pub fn status_json() -> String {
    let now = crate::sysinfo::uptime_s();
    let peers = PEERS.try_lock();
    let nodes: Vec<String> = peers
        .as_ref()
        .map(|ps| {
            ps.iter()
                .map(|p| {
                    format!(
                        "{{\"nome\":\"{}\",\"indirizzo\":\"{}\",\"raggiungibile\":{},\"visto_s\":{},\"errore\":\"{}\",\"errore_en\":\"{}\",\"modello\":{},\"modelli\":{},\"pezzi\":{},\"impronta\":\"{}\",\"parte\":{}}}",
                        json_escape(&p.name),
                        json_escape(&p.addr),
                        p.reachable,
                        if p.seen_s == 0 { -1 } else { now.saturating_sub(p.seen_s) as i64 },
                        json_escape(&p.error),
                        json_escape(&crate::lingua::en(&p.error).unwrap_or_else(|| p.error.clone())),
                        p.loaded.as_ref().map_or(String::from("null"), |m| format!("\"{}\"", json_escape(m))),
                        p.models.len(),
                        p.pieces.len(),
                        fingerprint(&p.ca),
                        p.part.as_ref().map_or(String::from("null"), |(f, pc)| format!("{{\"file\":\"{}\",\"per\":\"{}\"}}", json_escape(f), json_escape(pc)))
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let pending = PENDING.try_lock().and_then(|p| p.as_ref().map(|p| (p.addr.clone(), fingerprint(&p.ca))));
    format!(
        "{{\"nome\":\"{}\",\"nodi\":[{}],\"in_corso\":{}}}",
        json_escape(&my_name()),
        nodes.join(","),
        pending.map_or(String::from("null"), |(a, f)| format!("{{\"indirizzo\":\"{}\",\"impronta\":\"{}\"}}", json_escape(&a), f))
    )
}

/// Modelli degli altri PC raggiungibili che questo PC non ha (per gli elenchi delle API):
/// nome, byte, SHA-256, PC.
pub fn remote_models() -> Vec<(String, u64, String, String)> {
    let local: Vec<String> = http::FILES.lock().iter().map(|f| f.name.to_ascii_lowercase()).collect();
    let mut out: Vec<(String, u64, String, String)> = Vec::new();
    if let Some(peers) = PEERS.try_lock() {
        for p in peers.iter().filter(|p| p.reachable && p.part.is_none()) {
            for (n, b, s) in &p.models {
                let l = n.to_ascii_lowercase();
                if !local.contains(&l) && !out.iter().any(|o| o.0.eq_ignore_ascii_case(n)) {
                    out.push((n.clone(), *b, s.clone(), p.name.clone()));
                }
            }
        }
    }
    out
}

// --- Smistamento ---

/// Il modello chiesto corrisponde al file? (nome del file o senza ".gguf", senza il tag
/// ":latest" dei client di Ollama, senza distinzione fra maiuscole e minuscole; come
/// `ai::ensure_model`).
fn matches(file: &str, req: &str) -> bool {
    let req = req.strip_suffix(":latest").unwrap_or(req);
    !req.is_empty() && (file.eq_ignore_ascii_case(req) || http::model_id(file).eq_ignore_ascii_case(req))
}

/// PC a cui mandare una richiesta per `model` (`None` = questo PC). Prima chi l'ha già
/// caricato (questo PC, poi gli altri), poi chi l'ha nell'archivio (questo PC, poi gli altri:
/// lì si caricherà); altrimenti questo PC, come senza cluster.
pub fn route(model: &str) -> Option<String> {
    if model.is_empty() {
        return None;
    }
    if http::MODEL_FILE.try_lock().and_then(|m| m.clone()).is_some_and(|f| matches(&f, model)) {
        return None;
    }
    let peers = PEERS.try_lock()?;
    if let Some(p) = peers.iter().find(|p| p.reachable && p.part.is_none() && p.loaded.as_deref().is_some_and(|f| matches(f, model))) {
        return Some(p.name.clone());
    }
    if http::FILES.lock().iter().any(|f| http::is_model_file(&f.name) && matches(&f.name, model)) {
        return None;
    }
    peers.iter().find(|p| p.reachable && p.part.is_none() && p.models.iter().any(|m| matches(&m.0, model))).map(|p| p.name.clone())
}

/// Dati per inoltrare a `name`: indirizzo, chiave, configurazione TLS.
pub fn target(name: &str) -> Option<(String, String, Arc<rustls::ClientConfig>)> {
    let peers = PEERS.try_lock()?;
    let p = peers.iter().find(|p| p.name == name)?;
    Some((p.addr.clone(), p.token.clone(), p.cfg.clone()?))
}

/// Un inoltro a `name` è fallito prima della risposta: il PC non si usa fino al prossimo stato.
pub fn mark_down(name: &str, why: &str) {
    if let Some(mut peers) = PEERS.try_lock() {
        if let Some(p) = peers.iter_mut().find(|p| p.name == name) {
            p.reachable = false;
            p.error = String::from(why);
        }
    }
}

// --- Abbinamento, lato di chi riceve ---

/// Codice di abbinamento nuovo, mostrato solo sullo schermo e sulla seriale di questo PC con
/// l'impronta della sua autorità (`POST /api/cluster/codice`).
pub fn new_code() -> Result<(), &'static str> {
    let r = u64::from_le_bytes(random::<8>()) % 100_000_000;
    let code = format!("{:04}-{:04}", r / 10_000, r % 10_000);
    let fp = super::certificati::fingerprint().ok_or("autorità di questo PC non ancora pronta")?;
    let text = format!(
        "\n  \x1b[1;93mAbbinamento al cluster chiesto da un altro PC.\x1b[0m Codice \x1b[1;97m{}\x1b[0m (vale 10 minuti);\n  \
         nella pagina dell'altro PC l'impronta di questo PC deve essere {}\n\n",
        code, fp
    );
    // Con l'accesso configurato il codice si vede solo sullo schermo di questo PC (lo legge
    // chi lo amministra). Con l'accesso aperto chiunque nella rete può già fare tutto: va
    // anche nel registro e nella console di rete (PC senza schermo a portata, come un PC di
    // prova avviato dalla rete).
    if crate::accessi::configured() {
        crate::console::local_only(&text);
    } else {
        // Dal gestore HTTP niente stampe (ha la rete in mano): lo stampa `save_pending`.
        note(String::from(text.trim()));
    }
    *CODE.lock() = Some((code, 0, crate::sysinfo::uptime_s() + CODE_TTL_S));
    Ok(())
}

/// Abbinamento chiesto da un altro PC (`POST /api/cluster/abbina`): codice giusto, poi il
/// PC entra nell'elenco; risposta con il nome di questo PC e la chiave per chiamarlo.
pub fn accept(body: &[u8]) -> Result<String, &'static str> {
    let j = core::str::from_utf8(body).ok().and_then(|s| json::parse(s).ok()).ok_or("richiesta non valida")?;
    let s = |k: &str| String::from(j.get(k).and_then(Json::as_str).unwrap_or(""));
    let mut guard = CODE.try_lock().ok_or("occupato, riprova")?;
    let Some((code, tries, until)) = guard.as_mut() else { return Err("nessun abbinamento in corso su questo PC") };
    if crate::sysinfo::uptime_s() > *until {
        *guard = None;
        return Err("codice di abbinamento scaduto: chiedine uno nuovo");
    }
    if !same(s("codice").trim().as_bytes(), code.as_bytes()) {
        *tries += 1;
        if *tries >= CODE_TRIES {
            *guard = None;
            return Err("codice sbagliato per 5 volte: ricomincia l'abbinamento");
        }
        return Err("codice di abbinamento sbagliato: è quello sullo schermo dell'altro PC");
    }
    *guard = None;
    drop(guard);
    let (name, addr, key) = (s("nome"), s("indirizzo"), s("chiave"));
    let ca = unhex(&s("ca")).filter(|c| !c.is_empty()).ok_or("autorità dell'altro PC mancante")?;
    if name.is_empty() || name.len() > 64 || !valid_addr(&addr) || !key.starts_with(TOKEN_PREFIX) {
        return Err("richiesta non valida");
    }
    // `key`: la chiave con cui questo PC chiamerà l'altro; `mine`: quella con cui l'altro
    // chiamerà questo (qui se ne tiene solo lo SHA-256).
    let mine = new_token();
    let mut peers = PEERS.try_lock().ok_or("occupato, riprova")?;
    // Un PC già abbinato con lo stesso nome o indirizzo si sostituisce (nuovo abbinamento).
    peers.retain(|p| p.name != name && p.addr != addr);
    peers.push(peer(name, addr, ca, key, sha(mine.as_bytes())));
    DIRTY.store(true, Ordering::Release);
    Ok(format!("{{\"ok\":true,\"nome\":\"{}\",\"chiave\":\"{}\"}}", json_escape(&my_name()), mine))
}

// --- Abbinamento, lato di chi lo chiede ---

/// Corpo della richiesta di abbinamento da mandare all'altro PC con il suo codice, e la
/// chiave con cui l'altro ci chiamerà (da tenere solo come SHA-256).
pub fn pair_body(code: &str, mine_addr: &str) -> Result<(String, String), String> {
    let ca = super::certificati::ca_der().ok_or("autorità di questo PC non ancora pronta")?;
    let key = new_token();
    Ok((
        format!(
            "{{\"codice\":\"{}\",\"nome\":\"{}\",\"indirizzo\":\"{}\",\"ca\":\"{}\",\"chiave\":\"{}\"}}",
            json_escape(code.trim()),
            json_escape(&my_name()),
            json_escape(mine_addr),
            hex(&ca),
            key
        ),
        key,
    ))
}

/// Risposta dell'altro PC all'abbinamento: entra nell'elenco.
pub fn paired(p: Pending, their_key: &str, body: &[u8]) -> Result<String, String> {
    let j = core::str::from_utf8(body).ok().and_then(|s| json::parse(s).ok()).ok_or("risposta non valida")?;
    if j.get("ok").and_then(Json::as_bool) != Some(true) {
        let e = j.get("errore").and_then(Json::as_str).unwrap_or("abbinamento rifiutato");
        return Err(String::from(e));
    }
    let name = String::from(j.get("nome").and_then(Json::as_str).unwrap_or(""));
    let token = String::from(j.get("chiave").and_then(Json::as_str).unwrap_or(""));
    if name.is_empty() || !token.starts_with(TOKEN_PREFIX) {
        return Err(String::from("risposta non valida"));
    }
    let mut peers = PEERS.lock();
    peers.retain(|x| x.name != name && x.addr != p.addr);
    peers.push(peer(name.clone(), p.addr, p.ca, token, sha(their_key.as_bytes())));
    DIRTY.store(true, Ordering::Release);
    Ok(name)
}

/// Toglie un PC dall'elenco (`POST /api/cluster/togli` o la richiesta dell'altro PC): i dati
/// per avvisarlo (indirizzo, chiave, configurazione TLS), se c'era.
pub fn remove(name: &str) -> Option<(String, String, Option<Arc<rustls::ClientConfig>>)> {
    let mut peers = PEERS.lock();
    let i = peers.iter().position(|p| p.name == name)?;
    let p = peers.remove(i);
    DIRTY.store(true, Ordering::Release);
    Some((p.addr, p.token, p.cfg))
}

// --- Chiamate dal ciclo principale (modello diviso fra i PC) ---

/// Richiesta a un altro PC del cluster dal ciclo principale: la fa partire `Stack`
/// (`take_calls`), il risultato torna in `CALLS_DONE`.
pub struct CallReq {
    pub id: u64,
    pub peer: String,
    pub path: String,
    pub body: Vec<u8>,
    pub quiet_ms: i64,
}

static CALLS_NEW: Mutex<Vec<CallReq>> = Mutex::new(Vec::new());
static CALLS_DONE: Mutex<Vec<(u64, Result<Vec<u8>, String>)>> = Mutex::new(Vec::new());
static NEXT_CALL: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

pub fn take_calls() -> Vec<CallReq> {
    CALLS_NEW.try_lock().map(|mut c| core::mem::take(&mut *c)).unwrap_or_default()
}

pub fn call_done(id: u64, r: Result<Vec<u8>, String>) {
    CALLS_DONE.lock().push((id, r));
}

/// Dal ciclo principale (mai da `net::poll`): `POST` a un altro PC del cluster con la sua
/// chiave, facendo girare la rete finché arriva la risposta (al massimo `wait_s` secondi
/// di silenzio). Gli altri PC rispondono sempre 200: gli errori sono nel corpo.
pub fn call(peer: &str, path: &str, body: Vec<u8>, wait_s: u64) -> Result<Vec<u8>, String> {
    let id = NEXT_CALL.fetch_add(1, Ordering::Relaxed);
    CALLS_NEW.lock().push(CallReq { id, peer: String::from(peer), path: String::from(path), body, quiet_ms: (wait_s * 1000) as i64 });
    loop {
        super::poll();
        let mut done = CALLS_DONE.lock();
        if let Some(i) = done.iter().position(|(d, _)| *d == id) {
            return done.remove(i).1;
        }
    }
}

/// Messaggi per il registro dal gestore HTTP (che non può stampare: ha la rete in mano);
/// li stampa `save_pending`, chiamato dopo aver lasciato la rete.
static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn note(s: String) {
    if let Some(mut n) = NOTES.try_lock() {
        n.push(s);
    }
}

/// Errore nel formato della API chiamata (OpenAI o Ollama), per un inoltro non riuscito.
pub fn api_error(path: &str, code: &str, msg: &str) -> Vec<u8> {
    let en = crate::lingua::en(msg).unwrap_or_else(|| String::from(msg));
    let body = if path.starts_with("/v1/") {
        format!(
            "{{\"error\":{{\"message\":\"{}\",\"message_en\":\"{}\",\"type\":\"server_error\"}}}}",
            json_escape(msg),
            json_escape(&en)
        )
    } else {
        format!("{{\"error\":\"{}\",\"error_en\":\"{}\"}}", json_escape(msg), json_escape(&en))
    };
    http::response(code, "application/json", body.as_bytes())
}
