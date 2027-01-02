//! HTTP/1.1 minimo: server per l'interfaccia web e l'API, client per
//! scaricare file (modelli) direttamente nella memoria per i modelli.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use smoltcp::iface::{SocketHandle, SocketSet};
use smoltcp::socket::tcp;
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

/// File scaricato: in memoria (`addr`) oppure nell'archivio dell'SSD (`disk`, posizione
/// nella partizione dati; `addr` = 0). I modelli caricati dall'SSD hanno la loro memoria
/// nel motore, non qui.
#[derive(Clone)]
pub struct MemFile {
    pub name: String,
    pub addr: u64,
    pub len: u64,
    pub sha256: String,
    pub disk: Option<u64>,
}

/// Un download (o la richiesta del manifest Ollama) è in corso.
pub static DOWNLOAD_BUSY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub static FILES: Mutex<Vec<MemFile>> = Mutex::new(Vec::new());

/// Modello diviso in più file (convenzione di llama.cpp: `nome-00001-of-00003.gguf`):
/// (numero del pezzo, numero di pezzi).
pub fn split_part(name: &str) -> Option<(usize, usize)> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, n) = stem.rsplit_once("-of-")?;
    let (_, k) = head.rsplit_once('-')?;
    let ok = |s: &str| s.len() == 5 && s.bytes().all(|c| c.is_ascii_digit());
    if !ok(k) || !ok(n) {
        return None;
    }
    let (k, n) = (k.parse().ok()?, n.parse().ok()?);
    (k >= 1 && k <= n && n > 1).then_some((k, n))
}

/// Nome del pezzo `k` dello stesso modello diviso.
pub fn split_name(name: &str, k: usize) -> String {
    let (n_at, _) = name.rsplit_once("-of-").unwrap_or((name, ""));
    let k_at = n_at.rsplit_once('-').map_or(0, |(h, _)| h.len());
    format!("{}-{:05}{}", &name[..k_at], k, &name[n_at.len()..])
}

/// File che si possono caricare come modello: i GGUF, dei modelli divisi solo il primo pezzo.
/// File di un modello di testo da elencare (primo pezzo; niente moduli visivi mmproj).
pub fn is_model_file(name: &str) -> bool {
    name.ends_with(".gguf") && split_part(name).is_none_or(|(k, _)| k == 1) && !name.to_ascii_lowercase().starts_with("mmproj")
}

pub fn files_json() -> String {
    let files = FILES.lock();
    let items: Vec<String> = files
        .iter()
        .map(|f| {
            format!(
                "{{\"nome\":\"{}\",\"byte\":{},\"sha256\":\"{}\",\"ssd\":{}}}",
                json_escape(&f.name),
                f.len,
                f.sha256,
                f.disk.is_some()
            )
        })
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
    /// POST /v1/responses (API Responses di OpenAI: Codex CLI)
    OpenAiResponses,
    /// POST /api/chat (Ollama)
    OllamaChat,
    /// POST /api/generate (Ollama)
    OllamaGenerate,
}

/// Richieste al catalogo (risposta più tardi su `conn`).
pub enum CatalogKind {
    HfSearch(String),
    HfFiles { repo: String, arch: String },
    /// Modello del registro Ollama: manifest, config e versioni (prima di scaricare).
    OllamaSearch { name: String, tag: String },
}

/// Lavoro della parte di un modello diviso fra i PC del cluster (`ai::parte`).
pub enum PartKind {
    /// Quanti strati entrano nelle GPU di questo PC (JSON: file, contesto, da); toglie il
    /// modello di questo PC.
    Prepare(Vec<u8>),
    /// Carica la parte: JSON {file, contesto, primo, fine (assente = fino all'uscita), da}.
    Load(Vec<u8>),
    /// Strati della parte per `n` token dalla posizione `pos` (stati residui in binario).
    Step { pos: usize, n: usize, logits: bool, body: Vec<u8> },
    Unload,
}

pub enum Action {
    /// Scarica un file nella memoria per i modelli.
    Download { url: String, name: String, sha256: Option<String> },
    /// Scarica uno dopo l'altro i pezzi di un modello diviso: (URL, nome, SHA-256).
    DownloadParts(Vec<(String, String, Option<String>)>),
    /// Scarica un modello dal registro Ollama (manifest, poi il GGUF).
    OllamaPull { name: String, tag: String },
    /// Annulla lo scaricamento in corso (anche in attesa di un nuovo tentativo) e i pezzi
    /// successivi; lo spazio sull'SSD torna libero.
    CancelDownload,
    /// Cluster: lavoro della parte di un modello diviso chiesto dal PC del modello.
    Part { conn: usize, epoch: u64, kind: PartKind },
    /// Cluster: richiesta di un modello da inoltrare al PC `peer`; se non risponde la fa
    /// questo PC (`api`, per /api/show un errore).
    Forward { conn: usize, epoch: u64, peer: String, path: String, body: Vec<u8>, api: Option<Api> },
    /// Cluster: inizio dell'abbinamento a `addr` (autorità e codice sul suo schermo).
    ClusterAdd { conn: usize, epoch: u64, addr: String, mine: String },
    /// Cluster: codice dell'abbinamento in corso.
    ClusterConfirm { conn: usize, epoch: u64, code: String },
    /// Cluster: avvisa un PC tolto dall'elenco (se risponde, toglie anche lui questo PC).
    ClusterNotify { addr: String, token: String, cfg: Option<alloc::sync::Arc<rustls::ClientConfig>> },
    Catalog { conn: usize, epoch: u64, kind: CatalogKind },
    /// Toglie un file dalla memoria (scaricando il modello se è in uso).
    Delete(String),
    /// Aggiornamento del kernel installato: scarica, verifica, scrive in un posto.
    SystemUpdate { url: String, sha256: String, slot: usize, prova: Option<u32>, version: String },
    /// Scrittura del kernel scaricato (nel ciclo principale).
    WriteSlot { data: Vec<u8>, slot: usize, prova: Option<u32>, version: String },
    Reboot,
    /// Spegnimento chiesto dalla pagina.
    Shutdown,
    /// Firmware per il driver GPU AMD: (URL di base, [(nome, sha256)]).
    GpuFirmware { url: String, files: Vec<(String, String)> },
    /// Passo del driver GPU AMD (nel ciclo principale).
    GpuStep(String),
    /// Passo del driver NVIDIA (avvio del GSP con i firmware scaricati).
    NvidiaStep(String),
    /// Carica un modello già scaricato (nome del file).
    /// Carica un modello: file e contesto chiesto (0 = automatico).
    Load(String, usize),
    /// Richiesta di generazione: la risposta arriva più tardi su `conn`.
    Chat { conn: usize, epoch: u64, body: Vec<u8>, api: Api },
    /// Prova della RAM per `secs` secondi; con `all` toglie prima il modello caricato
    /// (più memoria da provare) e lo ricarica alla fine.
    MemTest { secs: u64, all: bool },
    /// App create dall'AI: il modello scrive o modifica un'app (`app::run`).
    App(crate::app::AppJob),
    /// Prova delle schede di rete in più (`net::test_extra`).
    NetTest,
    /// Prova della protezione dell'IOMMU (`iommu::self_test`).
    IommuTest,
    /// Prova della sorveglianza: il ciclo principale si ferma di proposito (`sorveglianza::test_hang`).
    HangTest,
    /// Prova della sorveglianza della rete: la scheda principale smette di ricevere (`net::make_deaf`).
    DeafTest,
    /// Programmi che girano nel sistema: scrittura dal modello o esecuzione (`programmi::run_job`).
    Programma(crate::programmi::Job),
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
    /// Connessione cifrata (riconosciuta dal primo byte: 0x16 = inizio dell'handshake TLS).
    tls: Option<alloc::boxed::Box<super::tls::TlsServer>>,
    /// Primo byte già visto (in chiaro o TLS deciso).
    started: bool,
    /// Byte TLS da spedire e quanti già spediti.
    raw_out: Vec<u8>,
    raw_sent: usize,
    /// TSC dell'ultima attività del client (0 = connessione non ancora aperta).
    seen: u64,
    /// TSC della fine della risposta (0 = non ancora finita): se il client non chiude entro
    /// 10 s la connessione si chiude di forza, così nessuno tiene occupato un posto per sempre.
    done_at: u64,
}

/// Ultimo errore TLS di un client (per `/api/stato`; solo `try_lock`).
pub static TLS_LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Risposta immediata o rimandata (la produrrà il ciclo principale).
enum Reply {
    Now(Vec<u8>),
    Later,
}

/// Informazioni sul modello caricato, aggiornate dal modulo AI (senza lock
/// sul motore: la pagina di stato deve rispondere anche durante la generazione).
pub static MODEL_INFO: Mutex<Option<String>> = Mutex::new(None);
pub static MODEL_NAME: Mutex<Option<String>> = Mutex::new(None);
/// File del modello caricato (per /api/ps; il gestore HTTP non può prendere i lock del motore).
pub static MODEL_FILE: Mutex<Option<String>> = Mutex::new(None);
/// Percentuale degli strati del modello caricato sulla GPU (per /api/ps).
pub static MODEL_GPU_PCT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// Contesto del modello caricato (per /api/show e /api/ps di Ollama).
pub static MODEL_CTX: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub struct Server {
    conns: Vec<Conn>,
}

const PAGE: &str = include_str!("pagina.html");
/// Manuale per configurare un altro PC (certificato, client ollama, OpenCode).
const MANUAL: &str = include_str!("manuale.html");
const MANUAL_EN: &str = include_str!("manuale.en.html");

/// Manuale con l'impronta dell'autorità e i modelli scaricati (contesto di quello caricato).
fn manual_page(english: bool) -> Vec<u8> {
    let loaded = MODEL_FILE.try_lock().and_then(|f| f.clone());
    let ctx = MODEL_CTX.load(core::sync::atomic::Ordering::Relaxed);
    let models: Vec<String> = FILES
        .try_lock()
        .map(|files| {
            files
                .iter()
                .filter(|f| is_model_file(&f.name) && !f.name.to_ascii_lowercase().starts_with("mmproj"))
                .filter(|f| split_part(&f.name).is_none_or(|(k, _)| k == 1))
                .map(|f| {
                    let c = if loaded.as_deref() == Some(f.name.as_str()) { ctx } else { 0 };
                    format!("{{\"id\":\"{}\",\"contesto\":{}}}", json_escape(model_id(&f.name)), c)
                })
                .collect()
        })
        .unwrap_or_default();
    let fp = super::certificati::fingerprint().unwrap_or_else(|| String::from(if english { "not ready yet" } else { "non ancora pronta" }));
    // Dentro uno <script>: anche "<" in forma \u003c (un nome non deve poter chiudere il tag).
    let list = format!("[{}]", models.join(",")).replace('<', "\\u003c");
    let page = if english { MANUAL_EN } else { MANUAL }.replace("__IMPRONTA__", &fp).replace("__MODELLI__", &list);
    response("200 OK", "text/html; charset=utf-8", page.as_bytes())
}

/// Intestazioni comuni: CORS aperto (le API sono pensate per la rete locale).
const COMMON: &str = "Connection: close\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n";

pub fn response(code: &str, ctype: &str, body: &[u8]) -> Vec<u8> {
    response_h(code, ctype, "", body)
}

/// Risposta con intestazioni in più (ognuna terminata da \r\n).
fn response_h(code: &str, ctype: &str, extra: &str, body: &[u8]) -> Vec<u8> {
    let mut r = format!("HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{}{}\r\n", code, ctype, body.len(), extra, COMMON)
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

/// Valore di un parametro della query (`a=1&b=2`), decodificato.
pub fn query_param(query: &str, key: &str) -> String {
    for kv in query.split('&') {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        if k == key {
            let b = v.as_bytes();
            let mut out = Vec::new();
            let mut i = 0;
            while i < b.len() {
                match b[i] {
                    b'+' => out.push(b' '),
                    b'%' if i + 2 < b.len() => {
                        let h = core::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
                        match h {
                            Some(c) => {
                                out.push(c);
                                i += 2;
                            }
                            None => out.push(b'%'),
                        }
                    }
                    c => out.push(c),
                }
                i += 1;
            }
            return String::from_utf8_lossy(&out).into_owned();
        }
    }
    String::new()
}

/// Nome del file dall'ultima parte di un indirizzo, con solo caratteri sicuri (lettere,
/// cifre, `._+-`; gli altri diventano `_`) e al massimo 128: i nomi finiscono nella pagina,
/// nel manuale e nell'archivio.
fn file_name(path: &str) -> String {
    let last = path.rsplit('/').next().unwrap_or(path).split('?').next().unwrap_or("");
    let n: String = last
        .chars()
        .take(128)
        .map(|c| if c.is_ascii_alphanumeric() || "._+-".contains(c) { c } else { '_' })
        .collect();
    String::from(n.trim_start_matches('.'))
}

/// Corpo di POST /api/scarica: URL, file di Hugging Face o modello Ollama.
fn download_action(body: &[u8]) -> Result<Action, String> {
    let text = core::str::from_utf8(body).unwrap_or("").trim();
    if !text.starts_with('{') {
        if text.starts_with("http://") || text.starts_with("https://") {
            return Ok(Action::Download { url: String::from(text), name: file_name(text), sha256: None });
        }
        return Err(String::from("serve un indirizzo http:// o https://"));
    }
    let j = crate::json::parse(text)?;
    let field = |k: &str| j.get(k).and_then(|v| v.as_str()).map(String::from).unwrap_or_default();
    match field("fonte").as_str() {
        "hf" => {
            let (repo, file) = (field("repo"), field("file"));
            if repo.is_empty() || file.is_empty() {
                return Err(String::from("servono repo e file"));
            }
            let sha = field("sha256");
            // Modello diviso: "parti" = [{"file": ..., "sha256": ...}, ...] (anche il primo).
            if let Some(parts) = j.get("parti").and_then(|v| v.as_arr()).filter(|p| p.len() > 1) {
                let mut out = Vec::new();
                for p in parts {
                    let f = p.get("file").and_then(|v| v.as_str()).unwrap_or("");
                    let h = p.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
                    if f.is_empty() || f.contains("..") {
                        return Err(String::from("pezzo del modello non valido"));
                    }
                    out.push((
                        format!("https://huggingface.co/{}/resolve/main/{}", repo, f),
                        file_name(f),
                        if h.is_empty() { None } else { Some(String::from(h)) },
                    ));
                }
                return Ok(Action::DownloadParts(out));
            }
            Ok(Action::Download {
                url: format!("https://huggingface.co/{}/resolve/main/{}", repo, file),
                name: file_name(&file),
                sha256: if sha.is_empty() { None } else { Some(sha) },
            })
        }
        "ollama" => {
            let (name, tag) = (field("modello"), field("tag"));
            if name.is_empty() {
                return Err(String::from("serve il nome del modello"));
            }
            // Come la ricerca: nome con `/` (utente/modello), tag senza.
            let ok = |s: &str, slash: bool| {
                s.len() <= 96 && s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c) || (slash && c == b'/')) && !s.contains("..")
            };
            if !ok(&name, true) || !ok(&tag, false) {
                return Err(String::from("nome o tag del modello non validi"));
            }
            Ok(Action::OllamaPull { name, tag: if tag.is_empty() { String::from("latest") } else { tag } })
        }
        _ => {
            let url = field("url");
            if url.starts_with("http://") || url.starts_with("https://") {
                let sha = field("sha256");
                Ok(Action::Download { name: file_name(&url), url, sha256: if sha.is_empty() { None } else { Some(sha) } })
            } else {
                Err(String::from("serve un indirizzo http:// o https://"))
            }
        }
    }
}

/// Toglie le sequenze di colore ANSI.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\x1b' {
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// POST /api/gpu/firmware: {"url": base, "file": [...], "sha256": [...], "firma"}.
/// Firma di "gpu-firmware|url|nome:sha,nome:sha,...|nonce".
fn gpu_firmware(body: &[u8]) -> Result<Action, String> {
    let j = crate::json::parse(core::str::from_utf8(body).map_err(|_| "corpo non UTF-8")?)?;
    let url = String::from(j.get("url").and_then(|v| v.as_str()).unwrap_or(""));
    let names: Vec<String> =
        j.get("file").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().filter_map(|v| v.as_str().map(String::from)).collect();
    let shas: Vec<String> =
        j.get("sha256").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().filter_map(|v| v.as_str().map(String::from)).collect();
    if !url.starts_with("http") || names.is_empty() || names.len() != shas.len() {
        return Err(String::from("servono url, file e sha256"));
    }
    if names.iter().any(|n| n.contains('/') || n.contains("..")) {
        return Err(String::from("nome di file non valido"));
    }
    let list: Vec<String> = names.iter().zip(&shas).map(|(n, s)| format!("{}:{}", n, s)).collect();
    let firma = j.get("firma").and_then(|v| v.as_str()).unwrap_or("");
    crate::disco::verify(&format!("gpu-firmware|{}|{}", url, list.join(",")), firma)?;
    Ok(Action::GpuFirmware { url, files: names.into_iter().zip(shas).collect() })
}

/// POST /api/sistema/aggiorna: {"url","sha256","posto":"prova"|"definitivo"|"base","secondi","versione","firma"}
/// ("base": kernel di base nella partizione EFI).
/// Firma: HMAC-SHA256(chiave, "aggiorna|posto|secondi|versione|sha256|nonce").
fn system_update(body: &[u8]) -> Result<Action, String> {
    let j = crate::json::parse(core::str::from_utf8(body).map_err(|_| "corpo non UTF-8")?)?;
    let field = |k: &str| j.get(k).and_then(|v| v.as_str()).map(String::from).unwrap_or_default();
    let (url, sha, posto, version, firma) = (field("url"), field("sha256").to_ascii_lowercase(), field("posto"), field("versione"), field("firma"));
    let secs = j.get("secondi").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
    if !(url.starts_with("http://") || url.starts_with("https://")) || sha.len() != 64 {
        return Err(String::from("servono url e sha256"));
    }
    let (slot, prova) = match posto.as_str() {
        "prova" => (1, Some(secs.clamp(30, 3600))),
        "definitivo" => (0, None),
        "base" => (2, None),
        _ => return Err(String::from("posto: prova, definitivo o base")),
    };
    crate::disco::verify(&format!("aggiorna|{}|{}|{}|{}", posto, secs, version, sha), &firma)?;
    Ok(Action::SystemUpdate { url, sha256: sha, slot, prova, version })
}

/// Richiesta HTTP completa.
struct Req {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
    auth: String,
    cookie: String,
    host: String,
    /// Intestazione Origin (la mandano i browser): vuota se assente.
    origin: String,
    /// Intestazione Accept-Language (lingua del manuale se non scelta nella pagina).
    accept_lang: String,
    /// Richiesta inoltrata da un altro PC del cluster (`cluster::HOP_HEADER`): non si
    /// inoltra di nuovo.
    forwarded: bool,
}

/// Intestazioni al massimo (oltre: 431) e corpo al massimo (oltre: 413; anche immagini in
/// base64 nelle richieste delle API).
const MAX_HEAD: usize = 64 << 10;
const MAX_BODY: usize = 32 << 20;

/// Esito dell'analisi di quanto è arrivato di una richiesta.
enum Parsed {
    /// Manca ancora qualcosa.
    Incomplete,
    /// Da rifiutare con questa risposta (stato, testo).
    Bad(&'static str, &'static str),
    Done(Req),
}

/// Richiesta completa? (metodo, percorso, query, corpo e le intestazioni che servono).
/// La fine delle intestazioni si cerca solo nei primi `MAX_HEAD` byte e la lunghezza del
/// corpo dichiarata si controlla prima di qualsiasi conto: i dati vengono dalla rete.
fn parse(req: &[u8]) -> Parsed {
    let Some(end) = find(&req[..req.len().min(MAX_HEAD)], b"\r\n\r\n") else {
        return if req.len() >= MAX_HEAD { Parsed::Bad("431 Request Header Fields Too Large", "Intestazioni troppo grandi") } else { Parsed::Incomplete };
    };
    let bad = Parsed::Bad("400 Bad Request", "Richiesta non valida");
    let Ok(head) = core::str::from_utf8(&req[..end]) else { return bad };
    let mut lines = head.split("\r\n");
    let Some(line) = lines.next() else { return bad };
    let mut first = line.split(' ');
    let (Some(method), Some(target)) = (first.next(), first.next()) else { return bad };
    let method = String::from(method);
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let (path, query) = (String::from(path), String::from(query));
    let mut len = 0usize;
    let (mut auth, mut cookie, mut host, mut origin, mut accept_lang) = (String::new(), String::new(), String::new(), String::new(), String::new());
    let mut forwarded = false;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            let k = k.trim();
            if k.eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(n) if n <= MAX_BODY => len = n,
                    Ok(_) => return Parsed::Bad("413 Payload Too Large", "Richiesta troppo grande"),
                    Err(_) => return bad,
                }
            } else if k.eq_ignore_ascii_case("authorization") {
                auth = String::from(v.trim());
            } else if k.eq_ignore_ascii_case("cookie") {
                cookie = String::from(v.trim());
            } else if k.eq_ignore_ascii_case("host") {
                host = String::from(v.trim());
            } else if k.eq_ignore_ascii_case("origin") {
                origin = String::from(v.trim());
            } else if k.eq_ignore_ascii_case("accept-language") {
                accept_lang = String::from(v.trim());
            } else if k.eq_ignore_ascii_case(super::cluster::HOP_HEADER) {
                forwarded = true;
            }
        }
    }
    let body_start = end + 4;
    if req.len() < body_start + len {
        return Parsed::Incomplete; // corpo non ancora arrivato tutto
    }
    Parsed::Done(Req { method, path, query, body: req[body_start..body_start + len].to_vec(), auth, cookie, host, origin, accept_lang, forwarded })
}

/// Chi può fare una richiesta.
#[derive(PartialEq, Clone, Copy)]
enum Need {
    /// Senza accesso, anche in chiaro: certificato, richieste firmate con la chiave degli
    /// aggiornamenti (che restano possibili anche se l'HTTPS non andasse).
    Plain,
    /// Senza accesso, ma (con l'accesso configurato) solo in HTTPS: pagina, login.
    Public,
    /// Un utente qualsiasi: chat, modelli, il proprio account.
    User,
    /// L'amministratore: scaricamenti, sistema, GPU, account degli altri.
    Admin,
}

fn need(method: &str, path: &str) -> Need {
    match (method, path) {
        ("OPTIONS", _)
        | ("GET", "/ca.crt")
        | ("GET", "/ca.pem")
        // Il manuale serve anche a chi deve ancora installare il certificato.
        | ("GET", "/manuale")
        | ("GET", "/api/version")
        | ("GET", "/api/sistema")
        | ("POST", "/api/sistema/aggiorna")
        | ("POST", "/api/sistema/riavvia")
        | ("POST", "/api/gpu/firmware")
        | ("POST", "/api/gpu/passo")
        | ("POST", "/api/accesso/chiave-firmata") => Need::Plain,
        ("GET", "/") | ("GET", "/index.html") | ("GET", "/api/accesso") | ("POST", "/api/accesso") | ("POST", "/api/accesso/configura") | ("POST", "/api/esci") => {
            Need::Public
        }
        // Abbinamento al cluster chiesto da un altro PC: il codice sullo schermo fa da credenziale.
        ("POST", "/api/cluster/codice") | ("POST", "/api/cluster/abbina") => Need::Public,
        // Richieste degli altri PC del cluster (con la loro chiave).
        ("GET", "/api/cluster/nodo") | ("POST", "/api/cluster/dimentica") => Need::User,
        (_, p) if p.starts_with("/api/cluster/parte/") => Need::User,
        ("GET", "/api/stato")
        | ("GET", "/api/tags")
        | ("GET", "/api/ps")
        | ("POST", "/api/show")
        | ("POST", "/api/chat")
        | ("POST", "/api/generate")
        | ("GET", "/v1/models")
        | ("POST", "/v1/chat/completions")
        | ("POST", "/v1/responses")
        | ("POST", "/api/carica") => Need::User,
        (_, p) if p == "/api/utente" || p.starts_with("/api/utente/") => Need::User,
        (_, p) if p == "/api/app" || p.starts_with("/api/app/") => Need::User,
        (_, p) if p == "/api/programmi" || p.starts_with("/api/programmi/") => Need::User,
        _ => Need::Admin,
    }
}

/// Errore di accesso nel formato che il client si aspetta (OpenAI per /v1, Ollama altrimenti).
fn auth_error(code: &str, path: &str, msg: &str) -> Vec<u8> {
    let m = json_escape(msg);
    let body = if path.starts_with("/v1/") {
        format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}}}", m)
    } else {
        // Il client ollama per i 401 legge "status" (altrimenti scrive un messaggio generico).
        format!("{{\"error\":\"{}\",\"status\":\"{}\",\"ok\":false,\"errore\":\"{}\"}}", m, m, m)
    };
    let extra = if code.starts_with("401") { "WWW-Authenticate: Bearer realm=\"all.llm\"\r\n" } else { "" };
    response_h(code, "application/json", extra, body.as_bytes())
}

/// Controllo dell'accesso, poi la richiesta.
/// API dei modelli (OpenAI e Ollama): restano aperte anche alle pagine di altri siti (CORS),
/// come i servizi che imitano; con l'accesso configurato vogliono comunque una chiave.
fn model_api(path: &str) -> bool {
    path.starts_with("/v1/") || matches!(path, "/api/chat" | "/api/generate" | "/api/tags" | "/api/show" | "/api/ps" | "/api/version")
}

/// Richiesta di un browser da una pagina di un altro sito (Origin diverso dall'indirizzo
/// chiesto): per tutto quello che non è un'API dei modelli si rifiuta, altrimenti un sito
/// qualsiasi aperto da un PC della rete potrebbe comandare all.llm (scaricare, eliminare,
/// spegnere) o leggerne lo stato. curl e gli strumenti non mandano Origin.
fn foreign_origin(r: &Req) -> bool {
    if r.origin.is_empty() {
        return false;
    }
    let o = r.origin.split_once("://").map_or("", |(_, h)| h).trim_end_matches('/');
    !o.eq_ignore_ascii_case(r.host.as_str())
}

fn serve(r: &Req, path: &str, secure: bool, status: &str, conn: (usize, u64), actions: &mut Vec<Action>) -> Reply {
    use crate::accessi::{self, Ident};
    let m = r.method.as_str();
    if !model_api(path) && foreign_origin(r) {
        return Reply::Now(response("403 Forbidden", "text/plain; charset=utf-8", "richiesta da un altro sito rifiutata".as_bytes()));
    }
    let n = need(m, path);
    let configured = accessi::configured();
    if n != Need::Plain && !secure && (configured || path == "/api/accesso/configura") {
        // In chiaro: la pagina rimanda all'HTTPS, il resto si rifiuta (le credenziali non
        // devono passare in chiaro nella rete).
        if m == "GET" && (path == "/" || path == "/index.html") {
            let host = r.host.split(':').next().filter(|h| !h.is_empty()).map(String::from).unwrap_or_else(|| {
                super::ipv4().map(|ip| format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])).unwrap_or_default()
            });
            return Reply::Now(
                format!("HTTP/1.1 301 Moved Permanently\r\nLocation: https://{}/\r\nContent-Length: 0\r\n{}\r\n", host, COMMON).into_bytes(),
            );
        }
        return Reply::Now(auth_error(
            "403 Forbidden",
            path,
            "all.llm accetta solo connessioni HTTPS: usa https:// (il certificato dell'autorità è in http://<indirizzo>/ca.crt)",
        ));
    }
    let who = match accessi::identify(m, path, &r.query, &r.auth, &r.cookie) {
        Ident::Who(w) => Some(w),
        Ident::Busy => return Reply::Now(auth_error("503 Service Unavailable", path, "occupato, riprova")),
        Ident::Bad(e) if matches!(n, Need::User | Need::Admin) => return Reply::Now(auth_error("401 Unauthorized", path, e)),
        _ => None,
    };
    match (n, &who) {
        (Need::User | Need::Admin, None) => {
            return Reply::Now(auth_error(
                "401 Unauthorized",
                path,
                if path.starts_with("/v1/") {
                    "accesso richiesto: usa una chiave API di all.llm (Authorization: Bearer allm-...), creata nel tuo account sulla pagina"
                } else {
                    "accesso richiesto: con il client ollama imposta OLLAMA_AUTH=1 e registra ~/.ollama/id_ed25519.pub nel tuo account \
                     sulla pagina di all.llm; gli altri programmi usano una chiave API (Authorization: Bearer allm-...)"
                },
            ));
        }
        (Need::Admin, Some(w)) if !w.admin => {
            return Reply::Now(auth_error("403 Forbidden", path, "serve un account da amministratore"));
        }
        // Un altro PC del cluster usa solo le API dei modelli e quelle del cluster.
        (_, Some(w)) if w.how == accessi::How::Node && !model_api(path) && !path.starts_with("/api/cluster/") => {
            return Reply::Now(auth_error("403 Forbidden", path, "richiesta non permessa a un altro PC del cluster"));
        }
        _ => {}
    }
    let ctx = Ctx { who, secure, cookie: &r.cookie, accept_lang: &r.accept_lang, forwarded: r.forwarded, auth: &r.auth };
    handle(m, path, &r.query, &r.body, status, conn, actions, &ctx)
}

/// Contesto della richiesta per il gestore.
struct Ctx<'a> {
    who: Option<crate::accessi::Who>,
    secure: bool,
    cookie: &'a str,
    accept_lang: &'a str,
    forwarded: bool,
    /// Intestazione Authorization (la chiave di un altro PC del cluster, anche con l'accesso
    /// non configurato).
    auth: &'a str,
}

/// Manuale in inglese? `?lang=en|it`, poi la scelta fatta nella pagina (cookie allm_lingua),
/// poi la lingua del browser (inglese se non è l'italiano).
fn manual_english(query: &str, cookie: &str, accept_lang: &str) -> bool {
    if let Some(l) = query.split('&').find_map(|p| p.strip_prefix("lang=")) {
        return l != "it";
    }
    if let Some(l) = cookie.split(';').map(str::trim).find_map(|c| c.strip_prefix("allm_lingua=")) {
        return l != "it";
    }
    !accept_lang.trim_start().to_ascii_lowercase().starts_with("it")
}

fn out(o: crate::accessi::Out) -> Vec<u8> {
    response_h(o.code, "application/json", &o.headers, o.body.as_bytes())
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
    // Errori per la pagina: anche in inglese, se il messaggio è noto (lingua.rs).
    match crate::lingua::add_error_en(body) {
        Some(b) => response(code, "application/json", b.as_bytes()),
        None => response(code, "application/json", body.as_bytes()),
    }
}

/// Nome di modello per le API (nome del file senza `.gguf`).
pub fn model_id(file: &str) -> &str {
    file.strip_suffix(".gguf").unwrap_or(file)
}

/// Elenco dei modelli scaricati nel formato di Ollama (/api/tags).
fn ollama_tags() -> String {
    let now = crate::sysinfo::rfc3339(crate::sysinfo::unix_now());
    let item = |name: &str, len: u64, sha: &str| {
        let id = json_escape(model_id(name));
        format!(
            "{{\"name\":\"{id}\",\"model\":\"{id}\",\"modified_at\":\"{now}\",\"size\":{},\"digest\":\"{}\",\
             \"details\":{{\"format\":\"gguf\",\"family\":\"\",\"parameter_size\":\"\",\"quantization_level\":\"\"}}}}",
            len, sha
        )
    };
    let mut items: Vec<String> = FILES.lock().iter().filter(|f| is_model_file(&f.name)).map(|f| item(&f.name, f.len, &f.sha256)).collect();
    // Anche i modelli degli altri PC del cluster (che questo PC non ha).
    for (n, len, sha, _) in super::cluster::remote_models().iter().filter(|m| is_model_file(&m.0)) {
        items.push(item(n, *len, sha));
    }
    format!("{{\"models\":[{}]}}", items.join(","))
}

#[allow(clippy::too_many_arguments)]
fn handle(
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    status: &str,
    conn: (usize, u64),
    actions: &mut Vec<Action>,
    ctx: &Ctx,
) -> Reply {
    // Cluster: una richiesta per un modello che ha un altro PC va a lui (mai di nuovo una
    // richiesta già inoltrata).
    let forward_to = |body: &[u8]| -> Option<String> {
        if ctx.forwarded || super::cluster::PEERS.try_lock().is_none_or(|p| p.is_empty()) {
            return None;
        }
        let j = crate::json::parse(core::str::from_utf8(body).ok()?).ok()?;
        let m = j.get("model").and_then(crate::json::Json::as_str).filter(|s| !s.is_empty());
        let m = m.or_else(|| j.get("name").and_then(crate::json::Json::as_str))?;
        super::cluster::route(m)
    };
    let later = |actions: &mut Vec<Action>, api: Api| {
        if let Some(peer) = forward_to(body) {
            actions.push(Action::Forward { conn: conn.0, epoch: conn.1, peer, path: String::from(path), body: body.to_vec(), api: Some(api) });
            return Reply::Later;
        }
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
        ("GET", "/manuale") => manual_page(manual_english(query, ctx.cookie, ctx.accept_lang)),
        // Schede di rete oltre alla principale e loro prova (amministratore: `need` di base).
        ("GET", "/api/rete") => json_response("200 OK", &super::extra_json()),
        ("POST", "/api/rete/prova") => {
            actions.push(Action::NetTest);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        // Prove della sorveglianza (amministratore): scheda principale sorda, che la
        // sorveglianza della rete deve riavviare in ~20 s; ciclo principale fermo per sempre,
        // che la sorveglianza del sistema deve annotare prima di riavviare il PC.
        ("POST", "/api/rete/prova-sorda") => {
            actions.push(Action::DeafTest);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        ("POST", "/api/prova/blocco") => {
            actions.push(Action::HangTest);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        // Prova del rinnovo del certificato HTTPS (amministratore): sposta l'orologio di
        // {"secondi": N} (anche negativi); l'NTP lo rimette a posto entro 24 ore.
        ("POST", "/api/prova/orologio") => {
            let j = core::str::from_utf8(body).ok().and_then(|s| crate::json::parse(s).ok());
            let d = j.as_ref().and_then(|j| j.get("secondi")).and_then(|v| v.as_f64()).unwrap_or(0.0) as i64;
            let now = crate::sysinfo::unix_now() as i64;
            let t = (now + d).max(0) as u64;
            crate::sysinfo::set_unix_now(t);
            json_response("200 OK", &alloc::format!("{{\"ok\":true,\"ora\":\"{}\"}}", crate::sysinfo::rfc3339(t)))
        }
        // Accesso e account.
        ("GET", "/api/accesso") => out(crate::accessi::status(ctx.who.as_ref(), ctx.secure)),
        ("POST", "/api/accesso") => out(crate::accessi::login(body)),
        ("POST", "/api/accesso/configura") => out(crate::accessi::setup(body)),
        ("POST", "/api/esci") => out(crate::accessi::logout(ctx.cookie)),
        ("POST", "/api/accesso/chiave-firmata") => out(crate::accessi::signed_key(body)),
        // Nuova autorità di certificazione (solo amministratore: `need` di base).
        ("POST", "/api/accesso/autorita") => {
            super::certificati::request_renew();
            response(
                "202 Accepted",
                "application/json",
                "{\"ok\":true,\"nota\":\"nuova autorità entro qualche secondo: scarica /ca.crt e installalo di nuovo su tutti i client\"}".as_bytes(),
            )
        }
        (m, p) if p == "/api/utente" || p.starts_with("/api/utente/") => match &ctx.who {
            Some(w) => out(crate::accessi::account(w, m, p, body)),
            None => auth_error("401 Unauthorized", p, "accesso richiesto"),
        },
        (m, p) if p == "/api/utenti" || p.starts_with("/api/utenti/") => out(crate::accessi::admin(m, p, body)),
        // IOMMU: stato, eventi e modo per il prossimo avvio.
        ("GET", "/api/iommu") => json_response("200 OK", &crate::iommu::json()),
        ("POST", "/api/iommu/prova") => {
            actions.push(Action::IommuTest);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        // Riposo delle GPU: {"secondi": N} (0 = mai), vale subito e resta dopo un riavvio.
        ("POST", "/api/riposo") => {
            let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
            // "cpu": false/true = riposo della CPU principale spento/acceso (per le misure; non
            // si salva).
            let cpu = j.as_ref().and_then(|j| j.get("cpu")).and_then(crate::json::Json::as_bool);
            if let Some(on) = cpu {
                crate::riposo::set_cpu_rest(on);
            }
            let pref = j.as_ref().and_then(|j| j.get("cpu_pref")).and_then(crate::json::Json::as_bool);
            if let Some(on) = pref {
                crate::riposo::set_perf_rest(on);
            }
            let cpu = cpu.or(pref);
            match j.as_ref().and_then(|j| j.get("secondi")).and_then(crate::json::Json::as_f64) {
                Some(s) if (0.0..=86_400.0).contains(&s) => {
                    crate::riposo::choose(s as u64);
                    json_response("200 OK", "{\"ok\":true}")
                }
                None if cpu.is_some() => json_response("200 OK", "{\"ok\":true}"),
                _ => json_response("400 Bad Request", &crate::lingua::error_json("secondi non validi (da 0 a 86400)")),
            }
        }
        ("POST", "/api/iommu") => {
            let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
            match crate::iommu::set_next(j.as_ref().and_then(|j| j.get("modo")).and_then(crate::json::Json::as_str).unwrap_or("")) {
                Ok(()) => json_response("200 OK", "{\"ok\":true,\"nota\":\"vale dal prossimo riavvio\",\"nota_en\":\"applies from the next reboot\"}"),
                Err(e) => json_response("400 Bad Request", &crate::lingua::error_json(&e)),
            }
        }
        // Programmi che girano nel sistema (WebAssembly).
        (m, p) if p == "/api/programmi" || p.starts_with("/api/programmi/") => match &ctx.who {
            Some(w) => out(crate::programmi::api(w, m, p, body, actions)),
            None => auth_error("401 Unauthorized", p, "accesso richiesto"),
        },
        // App create dall'AI.
        (m, p) if p == "/api/app" || p.starts_with("/api/app/") => match &ctx.who {
            Some(w) => out(crate::app::api(w, m, p, query, body, actions)),
            None => auth_error("401 Unauthorized", p, "accesso richiesto"),
        },
        // Certificato dell'autorità di all.llm, da installare sui PC che usano l'HTTPS.
        ("GET", "/ca.crt") | ("GET", "/ca.pem") => {
            // Tutti e due in PEM: update-ca-certificates (Ubuntu) ignora in silenzio i file DER,
            // mentre Windows, macOS e i browser accettano anche il PEM.
            let (ctype, name) = if path == "/ca.crt" { ("application/x-x509-ca-cert", "allm-ca.crt") } else { ("application/x-pem-file", "allm-ca.pem") };
            let body = super::certificati::ca_pem().map(String::into_bytes);
            match body {
                Some(b) => {
                    let mut r = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Disposition: attachment; filename=\"{}\"\r\nContent-Length: {}\r\n{}\r\n",
                        ctype,
                        name,
                        b.len(),
                        COMMON
                    )
                    .into_bytes();
                    r.extend_from_slice(&b);
                    r
                }
                None => response("503 Service Unavailable", "text/plain; charset=utf-8", "Certificato non ancora pronto".as_bytes()),
            }
        }
        ("GET", "/api/stato") => response("200 OK", "application/json", status.as_bytes()),
        ("POST", "/api/carica") => {
            let name = body_text_or_field(body, "file");
            // Contesto facoltativo: {"file": ..., "contesto": 32768} (0 o assente = automatico).
            let j = core::str::from_utf8(body).ok().and_then(|t| crate::json::parse(t.trim()).ok());
            let ctx = j.as_ref().and_then(|j| j.get("contesto").and_then(|v| v.as_f64())).filter(|v| *v > 0.0).unwrap_or(0.0) as usize;
            // "immagini": false = senza il modulo visivo (più VRAM per il contesto); assente =
            // la scelta di prima. Vale per questo caricamento e per i successivi.
            if let Some(v) = j.as_ref().and_then(|j| j.get("immagini")).and_then(|v| v.as_bool()) {
                crate::ai::set_vision(v);
            }
            // "gpu": false = solo sulla CPU (per le misure e i confronti), solo questo caricamento.
            crate::ai::set_cpu_only(j.as_ref().and_then(|j| j.get("gpu")).and_then(|v| v.as_bool()) == Some(false));
            // "cluster": nome di un altro PC, o elenco di PC nell'ordine del calcolo = modello
            // diviso con loro (questo PC i primi strati, l'ultimo PC l'uscita); "confini": primo
            // strato di ciascuno di quei PC ("primo" con un PC solo), altrimenti li sceglie questo
            // PC secondo le GPU di tutti.
            let cl = j.as_ref().and_then(|j| j.get("cluster"));
            let peers: Vec<String> = match cl {
                Some(v) if v.as_str().is_some() => v.as_str().filter(|s| !s.is_empty()).map(String::from).into_iter().collect(),
                Some(v) => v.as_arr().map_or(Vec::new(), |a| a.iter().filter_map(|x| x.as_str()).filter(|s| !s.is_empty()).map(String::from).collect()),
                None => Vec::new(),
            };
            let num = |v: &crate::json::Json| v.as_f64().filter(|v| *v > 0.0).map(|v| v as usize);
            let borders: Option<Vec<usize>> = match (j.as_ref().and_then(|j| j.get("confini")).and_then(|v| v.as_arr()), j.as_ref().and_then(|j| j.get("primo")).and_then(num)) {
                (Some(a), _) => a.iter().map(num).collect(),
                (None, Some(p)) => Some(alloc::vec![p]),
                (None, None) => None,
            };
            crate::ai::set_cluster_split(if peers.is_empty() { None } else { Some(crate::ai::SplitReq { peers, borders }) });
            if FILES.lock().iter().any(|f| f.name == name) {
                actions.push(Action::Load(name, ctx));
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("404 Not Found", "{\"ok\":false,\"errore\":\"file non trovato: scaricalo prima\"}")
            }
        }
        // --- Cluster ---
        ("GET", "/api/cluster") => json_response("200 OK", &super::cluster::status_json()),
        ("GET", "/api/cluster/nodo") => json_response("200 OK", &super::cluster::node_json()),
        // Le risposte agli altri PC sono sempre 200: l'errore è nel corpo (`ok`, `errore`).
        ("POST", "/api/cluster/codice") => match super::cluster::new_code() {
            Ok(()) => json_response("200 OK", "{\"ok\":true}"),
            Err(e) => json_response("200 OK", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", e)),
        },
        ("POST", "/api/cluster/abbina") => match super::cluster::accept(body) {
            Ok(j) => json_response("200 OK", &j),
            Err(e) => json_response("200 OK", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(e))),
        },
        ("POST", "/api/cluster/aggiungi") => {
            // {"indirizzo":"ip[:porta]","mio":"ip[:porta]"}: il secondo è l'indirizzo con cui
            // l'altro PC raggiunge questo (di solito il suo IP; diverso nelle prove in QEMU).
            let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
            let s = |k: &str| String::from(j.as_ref().and_then(|j| j.get(k)).and_then(crate::json::Json::as_str).unwrap_or("").trim());
            let (addr, mine) = (s("indirizzo"), s("mio"));
            let mine = if mine.is_empty() {
                super::ipv4().map(|ip| format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])).unwrap_or_default()
            } else {
                mine
            };
            if !super::cluster::valid_addr(&addr) || !super::cluster::valid_addr(&mine) {
                json_response("400 Bad Request", "{\"ok\":false,\"errore\":\"indirizzo non valido: serve un indirizzo IPv4, anche con la porta (10.0.0.5 o 10.0.0.5:443)\"}")
            } else {
                actions.push(Action::ClusterAdd { conn: conn.0, epoch: conn.1, addr, mine });
                return Reply::Later;
            }
        }
        ("POST", "/api/cluster/conferma") => {
            let code = body_text_or_field(body, "codice");
            if super::cluster::PENDING.try_lock().is_none_or(|p| p.is_none()) {
                json_response("409 Conflict", "{\"ok\":false,\"errore\":\"nessun abbinamento in corso: aggiungi prima il PC\"}")
            } else {
                actions.push(Action::ClusterConfirm { conn: conn.0, epoch: conn.1, code });
                return Reply::Later;
            }
        }
        ("POST", "/api/cluster/togli") => {
            let name = body_text_or_field(body, "nome");
            match super::cluster::remove(&name) {
                Some(n) => {
                    actions.push(Action::ClusterNotify { addr: n.0, token: n.1, cfg: n.2 });
                    json_response("200 OK", "{\"ok\":true}")
                }
                None => json_response("404 Not Found", "{\"ok\":false,\"errore\":\"PC non abbinato\"}"),
            }
        }
        // Parte di un modello diviso fra i PC: solo da un altro PC del cluster (o ad accesso aperto).
        ("POST", p) if p.starts_with("/api/cluster/parte/") => {
            let node = ctx.who.as_ref().is_some_and(|w| matches!(w.how, crate::accessi::How::Node | crate::accessi::How::Open));
            let kind = match p {
                "/api/cluster/parte/prepara" => Some(PartKind::Prepare(body.to_vec())),
                "/api/cluster/parte/carica" => Some(PartKind::Load(body.to_vec())),
                "/api/cluster/parte/togli" => Some(PartKind::Unload),
                "/api/cluster/parte/passo" => {
                    let q = |k: &str| query_param(query, k).parse::<usize>().ok();
                    match (q("pos"), q("n")) {
                        (Some(pos), Some(n)) => Some(PartKind::Step { pos, n, logits: q("logits") == Some(1), body: body.to_vec() }),
                        _ => None,
                    }
                }
                _ => None,
            };
            match (node, kind) {
                (false, _) => json_response("403 Forbidden", "{\"ok\":false,\"errore\":\"richiesta riservata agli altri PC del cluster\"}"),
                (true, None) => json_response("400 Bad Request", "{\"ok\":false,\"errore\":\"richiesta non valida\"}"),
                (true, Some(kind)) => {
                    actions.push(Action::Part { conn: conn.0, epoch: conn.1, kind });
                    return Reply::Later;
                }
            }
        }
        ("POST", "/api/cluster/dimentica") => {
            // L'altro PC ci ha tolto dal suo elenco: lo togliamo dal nostro. Si riconosce dalla
            // sua chiave (con l'accesso non configurato chiunque passa: serve comunque lei).
            let key = ctx.auth.strip_prefix("Bearer ").unwrap_or("").trim();
            match super::cluster::node_of(key) {
                Ok(Some(name)) => {
                    let _ = super::cluster::remove(&name);
                    super::cluster::note(format!("Cluster: {} ha tolto questo PC dal suo elenco: tolto anche qui", name));
                    json_response("200 OK", "{\"ok\":true}")
                }
                _ => json_response("403 Forbidden", "{\"ok\":false,\"errore\":\"chiave del cluster sconosciuta: abbina di nuovo i PC\"}"),
            }
        }
        // Annulla lo scaricamento in corso (amministratore, come gli scaricamenti).
        ("POST", "/api/scarica/annulla") => {
            actions.push(Action::CancelDownload);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        ("POST", "/api/scarica") => match download_action(body) {
            Ok(a) => {
                let names: Vec<String> = match &a {
                    Action::Download { name, .. } => alloc::vec![name.clone()],
                    Action::DownloadParts(parts) => parts.iter().map(|p| p.1.clone()).collect(),
                    Action::OllamaPull { name, tag } => alloc::vec![super::catalogo::ollama_file_name(name, tag)],
                    _ => Vec::new(),
                };
                if DOWNLOAD_BUSY.load(core::sync::atomic::Ordering::Relaxed) {
                    return Reply::Now(json_response("409 Conflict", "{\"ok\":false,\"errore\":\"c'è già un download in corso\"}"));
                }
                if let Some(name) = names.iter().find(|n| FILES.lock().iter().any(|f| &f.name == *n)) {
                    let e = format!("{} è già stato scaricato: eliminalo prima di scaricarlo di nuovo", name);
                    return Reply::Now(json_response("409 Conflict", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))));
                }
                DOWNLOAD_BUSY.store(true, core::sync::atomic::Ordering::Relaxed);
                actions.push(a);
                json_response("202 Accepted", "{\"ok\":true}")
            }
            Err(e) => json_response("400 Bad Request", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))),
        },
        ("POST", "/api/elimina") => {
            let name = body_text_or_field(body, "file");
            if FILES.lock().iter().any(|f| f.name == name) {
                actions.push(Action::Delete(name));
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("404 Not Found", "{\"ok\":false,\"errore\":\"file non trovato\"}")
            }
        }
        // Registro dell'avvio in corso (senza chiavetta non c'è altro modo di leggerlo).
        ("GET", "/api/registro") => {
            let log = crate::console::history().unwrap_or_default();
            response("200 OK", "text/plain; charset=utf-8", strip_ansi(&log).as_bytes())
        }
        ("POST", "/api/gpu/firmware") => match gpu_firmware(body) {
            Ok(a) => {
                actions.push(a);
                json_response("202 Accepted", "{\"ok\":true}")
            }
            Err(e) => json_response("403 Forbidden", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))),
        },
        ("POST", "/api/gpu/passo") => {
            let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
            let field = |k: &str| j.as_ref().and_then(|j| j.get(k)).and_then(|v| v.as_str()).map(String::from).unwrap_or_default();
            let passo = field("passo");
            match crate::disco::verify(&format!("gpu-passo|{}", passo), &field("firma")) {
                Ok(()) => {
                    actions.push(Action::GpuStep(passo));
                    json_response("202 Accepted", "{\"ok\":true}")
                }
                Err(e) => json_response("403 Forbidden", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))),
            }
        }
        // VBIOS della GPU AMD (per analizzarne le tabelle ATOM sul PC di sviluppo).
        // Passi del driver NVIDIA: usano solo firmware già scaricati e firmati da NVIDIA
        // (li verifica la GPU), come il caricamento di un modello non chiedono la firma.
        ("POST", "/api/nvidia/passo") => {
            let passo = String::from(core::str::from_utf8(body).unwrap_or("").trim());
            if crate::nvidia::is_step(&passo) {
                actions.push(Action::NvidiaStep(passo));
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("400 Bad Request", "{\"ok\":false,\"errore\":\"passo sconosciuto\"}")
            }
        }
        ("GET", "/api/nvidia") => response("200 OK", "text/plain; charset=utf-8", crate::nvidia::report().as_bytes()),
        ("GET", "/api/nvidia/vbios") => response("200 OK", "application/octet-stream", &crate::nvidia::vbios()),
        ("GET", "/api/nvidia/prom") => response("200 OK", "application/octet-stream", &crate::nvidia::prom_dump()),
        // Tabelle ACPI: elenco ("indice firma indirizzo lunghezza" per riga) e contenuto.
        ("GET", "/api/acpi") => {
            let list: String = crate::acpi::tables()
                .iter()
                .enumerate()
                .map(|(i, (s, a, l))| format!("{} {} {:#x} {}\n", i, crate::acpi::sig_str(s), a, l))
                .collect();
            response("200 OK", "text/plain; charset=utf-8", list.as_bytes())
        }
        ("GET", "/api/acpi/tabella") => match query_param(query, "i").parse::<usize>().ok().and_then(crate::acpi::table_bytes) {
            Some(b) => response("200 OK", "application/octet-stream", &b),
            None => json_response("404 Not Found", "{\"ok\":false,\"errore\":\"tabella inesistente\"}"),
        },
        ("GET", "/api/gpu/registri") => response("200 OK", "text/plain; charset=utf-8", crate::amdgpu::registers_text().as_bytes()),
        ("GET", "/api/gpu/vbios") => response("200 OK", "application/octet-stream", &crate::amdgpu::vbios()),
        // Rapporto del driver GPU AMD (tappe di avvio della GPU).
        ("GET", "/api/pci/config") => response("200 OK", "text/plain; charset=utf-8", crate::amdgpu::pci_config_dump().as_bytes()),
        ("GET", "/api/gpu") => response("200 OK", "text/plain; charset=utf-8", crate::amdgpu::report().as_bytes()),
        // --- Sistema installato: stato e aggiornamenti firmati ---
        ("GET", "/api/sistema") => json_response("200 OK", &crate::disco::status_json()),
        ("POST", "/api/sistema/aggiorna") => match system_update(body) {
            Ok(a) => {
                crate::disco::set_update_status("richiesta accettata");
                actions.push(a);
                json_response("202 Accepted", "{\"ok\":true}")
            }
            Err(e) => json_response("403 Forbidden", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))),
        },
        // Riavvio dalla pagina (amministratore: `need` di base); all.llm riparte con l'ultimo
        // modello. Quello firmato degli strumenti è `/api/sistema/riavvia`.
        ("POST", "/api/riavvia") => {
            actions.push(Action::Reboot);
            json_response("202 Accepted", "{\"ok\":true}")
        }
        ("POST", "/api/spegni") => {
            if crate::power::can_shutdown() {
                actions.push(Action::Shutdown);
                json_response("200 OK", "{\"ok\":true}")
            } else {
                json_response("501 Not Implemented", "{\"ok\":false,\"errore\":\"spegnimento ACPI non disponibile su questo PC\"}")
            }
        }
        // Prova della RAM: {"secondi":N,"tutta":true|false} (tutta = toglie prima il modello).
        ("POST", "/api/prova/memoria") => {
            use core::sync::atomic::Ordering;
            let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
            let secs = j.as_ref().and_then(|j| j.get("secondi")).and_then(|v| v.as_f64()).unwrap_or(600.0) as u64;
            let all = j.as_ref().and_then(|j| j.get("tutta")).and_then(|v| v.as_bool()).unwrap_or(false);
            if !(5..=4 * 3600).contains(&secs) {
                json_response("400 Bad Request", "{\"ok\":false,\"errore\":\"secondi: da 5 a 14400\"}")
            } else if crate::prova_memoria::ATTIVA.swap(true, Ordering::AcqRel) {
                json_response("409 Conflict", "{\"ok\":false,\"errore\":\"prova della memoria già in corso\"}")
            } else {
                if let Some(mut st) = crate::prova_memoria::STATO.try_lock() {
                    *st = String::from("in coda");
                }
                actions.push(Action::MemTest { secs, all });
                json_response("202 Accepted", "{\"ok\":true}")
            }
        }
        ("GET", "/api/prova/memoria") => {
            let st = crate::prova_memoria::STATO.try_lock().map(|s| s.clone()).unwrap_or_else(|| String::from("occupato"));
            let st = if st.is_empty() { String::from("mai eseguita") } else { st };
            response("200 OK", "text/plain; charset=utf-8", format!("{}\n", st).as_bytes())
        }
        ("POST", "/api/prova/fine") => {
            // Solo in modalità prova (il PC si riavvierebbe comunque da solo): riavvio subito.
            if crate::PROVA_ATTIVA.load(core::sync::atomic::Ordering::Relaxed) {
                crate::PROVA_FINITA.store(true, core::sync::atomic::Ordering::Relaxed);
                json_response("202 Accepted", "{\"ok\":true}")
            } else {
                json_response("403 Forbidden", "{\"ok\":false,\"errore\":\"non in modalità prova\"}")
            }
        }
        ("POST", "/api/sistema/riavvia") => {
            let firma = crate::json::parse(core::str::from_utf8(body).unwrap_or(""))
                .ok()
                .and_then(|j| j.get("firma").and_then(|v| v.as_str()).map(String::from))
                .unwrap_or_default();
            match crate::disco::verify("riavvia", &firma) {
                Ok(()) => {
                    actions.push(Action::Reboot);
                    json_response("202 Accepted", "{\"ok\":true}")
                }
                Err(e) => json_response("403 Forbidden", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", json_escape(&e))),
            }
        }
        // --- Catalogo dei modelli ---
        ("GET", "/api/catalogo/ollama") => json_response("200 OK", &super::catalogo::ollama_list_json()),
        ("GET", "/api/catalogo/hf") => {
            actions.push(Action::Catalog { conn: conn.0, epoch: conn.1, kind: CatalogKind::HfSearch(query_param(query, "q")) });
            return Reply::Later;
        }
        ("GET", "/api/catalogo/ollama/cerca") => {
            // I nomi del registro sono in minuscolo ("Qwen4" -> "qwen4").
            let name = query_param(query, "modello").trim().to_ascii_lowercase();
            let tag = query_param(query, "tag").trim().to_ascii_lowercase();
            let ok = |s: &str| s.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-/".contains(&c)) && !s.contains("..");
            if name.is_empty() || !ok(&name) || !ok(&tag) {
                json_response("400 Bad Request", "{\"errore\":\"nome del modello non valido\"}")
            } else {
                let tag = if tag.is_empty() { String::from("latest") } else { tag };
                actions.push(Action::Catalog { conn: conn.0, epoch: conn.1, kind: CatalogKind::OllamaSearch { name, tag } });
                return Reply::Later;
            }
        }
        ("GET", "/api/catalogo/hf/file") => {
            let repo = query_param(query, "repo");
            if repo.is_empty() || repo.contains("..") {
                json_response("400 Bad Request", "{\"errore\":\"repo mancante\"}")
            } else {
                let arch = query_param(query, "arch");
                actions.push(Action::Catalog { conn: conn.0, epoch: conn.1, kind: CatalogKind::HfFiles { repo, arch } });
                return Reply::Later;
            }
        }
        // --- OpenAI ---
        ("GET", "/v1/models") => {
            let mut data: Vec<String> = FILES
                .lock()
                .iter()
                .filter(|f| is_model_file(&f.name))
                .map(|f| format!("{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"all.llm\"}}", json_escape(model_id(&f.name))))
                .collect();
            // Anche i modelli degli altri PC del cluster (che questo PC non ha).
            for (n, _, _, pc) in super::cluster::remote_models().iter().filter(|m| is_model_file(&m.0)) {
                data.push(format!(
                    "{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"all.llm ({})\"}}",
                    json_escape(model_id(n)),
                    json_escape(pc)
                ));
            }
            json_response("200 OK", &format!("{{\"object\":\"list\",\"data\":[{}]}}", data.join(",")))
        }
        ("POST", "/v1/chat/completions") => return later(actions, Api::OpenAiChat),
        ("POST", "/v1/responses") => return later(actions, Api::OpenAiResponses),
        // --- Ollama ---
        ("GET", "/api/version") => json_response("200 OK", "{\"version\":\"0.9.0\"}"),
        ("GET", "/api/tags") => json_response("200 OK", &ollama_tags()),
        ("GET", "/api/ps") => {
            // Nome con cui il client può richiamare il modello (file senza .gguf) e hash.
            let file = MODEL_FILE.try_lock().and_then(|g| g.clone());
            let (digest, size) = match file.as_ref() {
                Some(f) => FILES.lock().iter().find(|x| &x.name == f).map(|x| (x.sha256.clone(), x.len)).unwrap_or_default(),
                None => (String::new(), 0),
            };
            let pct = MODEL_GPU_PCT.load(core::sync::atomic::Ordering::Relaxed) as u64;
            let id = file.as_deref().map(model_id).map(String::from);
            let items = match id.as_ref() {
                Some(n) => format!(
                    "{{\"name\":\"{n}\",\"model\":\"{n}\",\"size\":{sz},\"size_vram\":{sv},\"digest\":\"{dg}\",\"details\":{{\"format\":\"gguf\"}},\"expires_at\":\"{e}\",\"context_length\":{c}}}",
                    n = json_escape(n),
                    // Il modello resta caricato: scadenza lontana (il client vuole una data).
                    e = "2099-12-31T23:59:59Z",
                    dg = digest,
                    sz = size,
                    sv = size * pct / 100,
                    c = MODEL_CTX.load(core::sync::atomic::Ordering::Relaxed)
                ),
                None => String::new(),
            };
            json_response("200 OK", &format!("{{\"models\":[{}]}}", items))
        }
        ("POST", "/api/show") if forward_to(body).is_some() => {
            let peer = forward_to(body).unwrap_or_default();
            actions.push(Action::Forward { conn: conn.0, epoch: conn.1, peer, path: String::from(path), body: body.to_vec(), api: None });
            return Reply::Later;
        }
        ("POST", "/api/show") => {
            // Capacità del modello chiesto (strumenti, ragionamento, immagini), per i client
            // come `ollama run`.
            let name = core::str::from_utf8(body)
                .ok()
                .and_then(|t| crate::json::parse(t).ok())
                .and_then(|j| {
                    // Il client di Ollama manda "model" vuoto e il nome in "name".
                    let m = j.get("model").and_then(crate::json::Json::as_str).filter(|s| !s.is_empty());
                    m.or_else(|| j.get("name").and_then(crate::json::Json::as_str)).map(String::from)
                })
                .unwrap_or_default();
            json_response("200 OK", &crate::ai::show_json(&name))
        }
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
                    tls: None,
                    started: false,
                    raw_out: Vec::new(),
                    raw_sent: 0,
                    seen: 0,
                    done_at: 0,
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
                if !c.req.is_empty() || c.waiting || !c.resp.is_empty() || c.started {
                    c.epoch += 1;
                }
                c.req.clear();
                c.resp.clear();
                c.sent = 0;
                c.waiting = false;
                c.streaming = false;
                c.stream_done = false;
                c.tls = None;
                c.started = false;
                c.raw_out.clear();
                c.raw_sent = 0;
                let _ = s.listen(c.port);
                c.seen = 0;
                c.done_at = 0;
                continue;
            }
            if !s.is_active() {
                continue; // in ascolto
            }
            if c.seen == 0 {
                c.seen = crate::arch::cpu::rdtsc();
            }
            // Byte in arrivo: con il TLS sempre (handshake, avvisi), in chiaro fino alla risposta.
            let idle = !c.waiting && c.resp.is_empty();
            if (c.tls.is_some() || idle) && s.can_recv() {
                let mut fresh = Vec::new();
                let _ = s.recv(|b| {
                    fresh.extend_from_slice(b);
                    (b.len(), ())
                });
                if !fresh.is_empty() {
                    c.seen = crate::arch::cpu::rdtsc();
                }
                if !fresh.is_empty() && !c.started {
                    c.started = true;
                    if fresh[0] == 0x16 && c.port != 80 {
                        match super::certificati::server_config().map(super::tls::TlsServer::server) {
                            Some(Ok(t)) => c.tls = Some(alloc::boxed::Box::new(t)),
                            _ => {
                                s.abort();
                                continue;
                            }
                        }
                    }
                }
                match c.tls.as_mut() {
                    Some(t) => t.feed(&fresh),
                    None => c.req.extend_from_slice(&fresh),
                }
            }
            if let Some(t) = c.tls.as_mut() {
                t.process();
                if let Some(e) = &t.error {
                    if let Some(mut l) = TLS_LAST_ERROR.try_lock() {
                        *l = e.clone();
                    }
                    s.abort();
                    continue;
                }
                let plain = core::mem::take(&mut t.plain_in);
                if idle {
                    c.req.extend_from_slice(&plain);
                }
            }
            if idle {
                match parse(&c.req) {
                    Parsed::Done(req) => {
                        // Sulla porta di Ollama "/" risponde come Ollama.
                        let p = if c.port == 11434 && req.path == "/" { "/ollama" } else { req.path.as_str() };
                        let r = if p == "/ollama" {
                            Reply::Now(response("200 OK", "text/plain; charset=utf-8", b"Ollama is running"))
                        } else {
                            serve(&req, p, c.tls.is_some(), status, (idx, c.epoch), actions)
                        };
                        match r {
                            Reply::Now(r) => c.resp = r,
                            Reply::Later => c.waiting = true,
                        }
                        c.sent = 0;
                    }
                    Parsed::Bad(code, text) => {
                        c.resp = response(code, "text/plain; charset=utf-8", text.as_bytes());
                        c.sent = 0;
                    }
                    Parsed::Incomplete if c.req.len() > MAX_HEAD + MAX_BODY => {
                        c.resp = response("413 Payload Too Large", "text/plain; charset=utf-8", b"Richiesta troppo grande");
                        c.sent = 0;
                    }
                    Parsed::Incomplete => {
                        // Connessione ferma a metà richiesta (o mai iniziata): dopo 30 s si
                        // chiude, così poche connessioni non tengono occupati tutti i posti.
                        if s.is_active() && crate::arch::cpu::elapsed_us(c.seen) > 30_000_000 {
                            s.abort();
                            continue;
                        }
                        if !s.may_recv() && (!c.req.is_empty() || c.tls.as_ref().is_some_and(|t| t.closed)) {
                            s.abort();
                            continue;
                        }
                    }
                }
            }
            let done = !c.resp.is_empty() && c.sent == c.resp.len() && (!c.streaming || c.stream_done);
            if done {
                if c.done_at == 0 {
                    c.done_at = crate::arch::cpu::rdtsc();
                } else if crate::arch::cpu::elapsed_us(c.done_at) > 10_000_000 {
                    s.abort();
                    continue;
                }
            }
            match c.tls.as_mut() {
                None => {
                    if !c.resp.is_empty() && c.sent < c.resp.len() && s.can_send() {
                        if let Ok(n) = s.send_slice(&c.resp[c.sent..]) {
                            c.sent += n;
                        }
                    }
                    if done && s.may_send() {
                        s.close();
                    }
                }
                Some(t) => {
                    // La risposta si cifra a pezzi, con al più 256 KiB in attesa di spedizione.
                    if c.sent < c.resp.len() && c.raw_out.len() - c.raw_sent < 256 << 10 {
                        let end = (c.sent + (64 << 10)).min(c.resp.len());
                        t.write(&c.resp[c.sent..end]);
                        c.sent = end;
                    }
                    let done = !c.resp.is_empty() && c.sent == c.resp.len() && (!c.streaming || c.stream_done);
                    if done && t.pending() == 0 {
                        t.shutdown();
                    }
                    t.process();
                    c.raw_out.extend_from_slice(&t.take_outgoing());
                    if c.raw_sent < c.raw_out.len() && s.can_send() {
                        if let Ok(n) = s.send_slice(&c.raw_out[c.raw_sent..]) {
                            c.raw_sent += n;
                        }
                    }
                    if c.raw_sent == c.raw_out.len() {
                        c.raw_out.clear();
                        c.raw_sent = 0;
                    } else if c.raw_sent > 256 << 10 {
                        c.raw_out.drain(..c.raw_sent);
                        c.raw_sent = 0;
                    }
                    if done && t.close_sent && c.raw_out.is_empty() && s.may_send() {
                        s.close();
                    }
                }
            }
        }
    }
}
