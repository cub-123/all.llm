//! Accesso sicuro: account (amministratore e utenti), sessioni della pagina, chiavi API
//! per utente e chiavi Ollama.
//!
//! - Finché non c'è un amministratore all.llm resta aperto come prima; sullo schermo del PC
//!   (e sulla seriale, mai sulla console di rete né nel registro) compare un codice
//!   monouso che serve per crearlo dalla pagina.
//! - Password con PBKDF2-HMAC-SHA256 (sale casuale, 200 000 iterazioni); chiavi API
//!   ("allm-" + 48 cifre esadecimali) conservate solo come SHA-256; sessioni della pagina
//!   in un cookie `Secure; HttpOnly; SameSite=Strict`, in memoria (dopo un riavvio si
//!   rientra).
//! - Chiavi Ollama: il client `ollama` con `OLLAMA_AUTH=1` firma ogni richiesta con la sua
//!   chiave ed25519 (`Authorization: <chiave pubblica>:<firma>` di `METODO,PERCORSO?ts=N`);
//!   l'utente registra la sua `~/.ollama/id_ed25519.pub`.
//! - Account e chiavi nell'archivio dell'SSD (`impostazioni/utenti`); senza SSD restano
//!   in memoria fino al riavvio.
//!
//! Le funzioni chiamate dal gestore HTTP (dentro `net::poll`, con il lock della rete preso)
//! usano solo `try_lock` e non stampano nulla.

use crate::json::Json;
use crate::net::http::json_escape;
use crate::sha256::{self, Sha256};
use alloc::{format, string::String, vec::Vec};
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

const ARCHIVE_NAME: &str = "impostazioni/utenti";
const ITERATIONS: u32 = 200_000;
const SESSION_S: u64 = 7 * 86_400;
const MAX_SESSIONS: usize = 128;
pub const COOKIE: &str = "allm_sessione";

pub struct ApiKey {
    id: String,
    name: String,
    hash: [u8; 32],
    prefix: String,
    created: u64,
    /// Ultimo uso (solo in memoria: niente scritture sull'SSD a ogni richiesta).
    used: u64,
}

pub struct OllamaKey {
    id: String,
    name: String,
    /// Chiave pubblica in base64 come nel file .pub (formato SSH), e i suoi 32 byte.
    blob: String,
    pk: [u8; 32],
    created: u64,
    used: u64,
}

pub struct User {
    /// Nome utente (per l'accesso).
    name: String,
    /// Nome e cognome della persona.
    first: String,
    last: String,
    admin: bool,
    active: bool,
    salt: [u8; 16],
    hash: [u8; 32],
    iter: u32,
    keys: Vec<ApiKey>,
    ollama: Vec<OllamaKey>,
}

struct Session {
    hash: [u8; 32],
    user: String,
    expires: u64,
}

static USERS: Mutex<Vec<User>> = Mutex::new(Vec::new());
static SESSIONS: Mutex<Vec<Session>> = Mutex::new(Vec::new());
/// Codice per creare il primo amministratore e tentativi sbagliati.
static SETUP: Mutex<Option<(String, u32)>> = Mutex::new(None);
/// Accessi falliti recenti: (nome, secondo).
static FAILS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
/// C'è almeno un amministratore: da qui serve l'accesso.
static CONFIGURED: AtomicBool = AtomicBool::new(false);
/// Il file degli account c'era ma non si è potuto leggere: l'accesso resta chiuso (nessuno
/// entra) finché non si crea un nuovo amministratore con il codice dello schermo.
static LOCKED: AtomicBool = AtomicBool::new(false);
/// Account cambiati: il ciclo principale li salva sull'SSD.
static DIRTY: AtomicBool = AtomicBool::new(false);

/// Chi fa la richiesta.
#[derive(Clone)]
pub struct Who {
    pub name: String,
    pub admin: bool,
    pub how: How,
}

#[derive(Clone, Copy, PartialEq)]
pub enum How {
    /// Accesso non ancora configurato: tutto aperto.
    Open,
    Session,
    ApiKey,
    Ollama,
    /// Un altro PC del cluster (solo le API dei modelli e del cluster).
    Node,
}

pub fn configured() -> bool {
    CONFIGURED.load(Ordering::Relaxed) || LOCKED.load(Ordering::Relaxed)
}

// --- Utilità ---

fn now() -> u64 {
    crate::sysinfo::unix_now()
}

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

fn unhex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = u8::from_str_radix(core::str::from_utf8(&b[2 * i..2 * i + 2]).ok()?, 16).ok()?;
    }
    Some(out)
}

/// Confronto a tempo costante.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Nome o cognome di una persona: lettere (anche accentate), spazi, apostrofi, trattini, punti.
fn valid_person(n: &str) -> bool {
    let n = n.trim();
    !n.is_empty() && n.chars().count() <= 64 && n.chars().any(char::is_alphabetic) && n.chars().all(|c| c.is_alphabetic() || " '’-.".contains(c))
}

/// Dati di un account nuovo o modificato: nome, cognome, nome utente.
fn check_person(first: &str, last: &str, user: &str) -> Result<(), &'static str> {
    if !valid_person(first) {
        Err("serve il nome: lettere, spazi, apostrofi e trattini, al massimo 64")
    } else if !valid_person(last) {
        Err("serve il cognome: lettere, spazi, apostrofi e trattini, al massimo 64")
    } else if !valid_name(user) {
        Err("nome utente non valido: lettere senza accenti, cifre, punto, trattino e trattino basso, al massimo 32")
    } else {
        Ok(())
    }
}

fn valid_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 32 && n.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn label_ok(n: &str) -> bool {
    !n.trim().is_empty() && n.chars().count() <= 64
}

/// Chiave pubblica ed25519 dal testo di un file .pub ("ssh-ed25519 AAAA... commento") o dal
/// solo base64: (base64, 32 byte).
fn parse_ollama_key(text: &str) -> Result<(String, [u8; 32]), String> {
    let mut it = text.split_whitespace();
    let first = it.next().unwrap_or("");
    let b64 = if first == "ssh-ed25519" { it.next().unwrap_or("") } else { first };
    // 51 byte = esattamente 68 caratteri base64 senza "=": niente altro (il testo finisce
    // nel file degli account).
    if b64.len() != 68 || !b64.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'+' || c == b'/') {
        return Err(String::from("chiave non valida: serve il contenuto di ~/.ollama/id_ed25519.pub"));
    }
    let blob = allm_llm::immagine::base64(b64).map_err(|_| String::from("chiave non valida: base64 sbagliato"))?;
    // Formato SSH: stringa "ssh-ed25519" e stringa di 32 byte, ognuna con la lunghezza su 4 byte.
    if blob.len() != 51 || blob[..4] != [0, 0, 0, 11] || &blob[4..15] != b"ssh-ed25519" || blob[15..19] != [0, 0, 0, 32] {
        return Err(String::from("serve una chiave ed25519 (il file ~/.ollama/id_ed25519.pub)"));
    }
    let mut pk = [0u8; 32];
    pk.copy_from_slice(&blob[19..51]);
    Ok((String::from(b64), pk))
}

// --- Archivio ---

fn to_json(users: &[User]) -> String {
    let items: Vec<String> = users
        .iter()
        .map(|u| {
            let keys: Vec<String> = u
                .keys
                .iter()
                .map(|k| {
                    format!(
                        "{{\"id\":\"{}\",\"nome\":\"{}\",\"hash\":\"{}\",\"prefisso\":\"{}\",\"creata\":{}}}",
                        k.id,
                        json_escape(&k.name),
                        sha256::hex(&k.hash),
                        k.prefix,
                        k.created
                    )
                })
                .collect();
            let ol: Vec<String> = u
                .ollama
                .iter()
                .map(|k| format!("{{\"id\":\"{}\",\"nome\":\"{}\",\"chiave\":\"{}\",\"creata\":{}}}", k.id, json_escape(&k.name), json_escape(&k.blob), k.created))
                .collect();
            format!(
                "{{\"utente\":\"{}\",\"nome\":\"{}\",\"cognome\":\"{}\",\"admin\":{},\"attivo\":{},\"sale\":\"{}\",\"hash\":\"{}\",\"iter\":{},\"chiavi\":[{}],\"ollama\":[{}]}}",
                u.name,
                json_escape(&u.first),
                json_escape(&u.last),
                u.admin,
                u.active,
                sha256::hex(&u.salt),
                sha256::hex(&u.hash),
                u.iter,
                keys.join(","),
                ol.join(",")
            )
        })
        .collect();
    format!("{{\"versione\":2,\"utenti\":[{}]}}", items.join(","))
}

fn from_json(text: &str) -> Result<Vec<User>, String> {
    let j = crate::json::parse(text)?;
    let s = |o: &Json, k: &str| o.get(k).and_then(|v| v.as_str()).map(String::from).unwrap_or_default();
    let n = |o: &Json, k: &str| o.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
    let mut out = Vec::new();
    for u in j.get("utenti").and_then(|v| v.as_arr()).ok_or("manca \"utenti\"")? {
        let mut keys = Vec::new();
        for k in u.get("chiavi").and_then(|v| v.as_arr()).unwrap_or(&[]) {
            keys.push(ApiKey {
                id: s(k, "id"),
                name: s(k, "nome"),
                hash: unhex(&s(k, "hash")).ok_or("hash di una chiave non valido")?,
                prefix: s(k, "prefisso"),
                created: n(k, "creata"),
                used: 0,
            });
        }
        let mut ollama = Vec::new();
        for k in u.get("ollama").and_then(|v| v.as_arr()).unwrap_or(&[]) {
            let (blob, pk) = parse_ollama_key(&s(k, "chiave"))?;
            ollama.push(OllamaKey { id: s(k, "id"), name: s(k, "nome"), blob, pk, created: n(k, "creata"), used: 0 });
        }
        // Versione 1 (fino al 25/12/2026): "nome" era il nome utente, senza nome e cognome.
        let v1 = u.get("utente").is_none();
        out.push(User {
            name: if v1 { s(u, "nome") } else { s(u, "utente") },
            first: if v1 { String::new() } else { s(u, "nome") },
            last: if v1 { String::new() } else { s(u, "cognome") },
            admin: u.get("admin").and_then(|v| v.as_bool()).unwrap_or(false),
            active: u.get("attivo").and_then(|v| v.as_bool()).unwrap_or(true),
            salt: unhex(&s(u, "sale")).ok_or("sale non valido")?,
            hash: unhex(&s(u, "hash")).ok_or("hash della password non valido")?,
            iter: n(u, "iter").max(1) as u32,
            keys,
            ollama,
        });
    }
    Ok(out)
}

fn update_configured(users: &[User]) {
    let c = users.iter().any(|u| u.admin && u.active);
    CONFIGURED.store(c, Ordering::Relaxed);
    if c {
        *SETUP.lock() = None;
    }
}

/// Codice di configurazione: 8 cifre in due gruppi.
fn new_code() -> String {
    let r = u64::from_le_bytes(random::<8>()) % 100_000_000;
    format!("{:04}-{:04}", r / 10_000, r % 10_000)
}

/// Mostra il codice solo sullo schermo e sulla seriale del PC.
fn show_code(code: &str) {
    crate::console::local_only(&format!(
        "\n  \x1b[1;93mAccesso non configurato.\x1b[0m Per creare l'amministratore apri la pagina di all.llm\n  \
         (https://<indirizzo>/#configura) e inserisci il codice \x1b[1;97m{}\x1b[0m (è anche nella barra di stato).\n\n",
        code
    ));
}

/// All'avvio, dopo i dischi: account dall'SSD; senza amministratore, codice di configurazione.
pub fn init() {
    if let Some(b) = crate::disco::archive_get(ARCHIVE_NAME) {
        match core::str::from_utf8(&b).map_err(|_| String::from("testo non valido")).and_then(from_json) {
            Ok(users) => {
                crate::ok!(
                    "Accesso: {} account ({} amministratori) letti dall'SSD",
                    users.len(),
                    users.iter().filter(|u| u.admin && u.active).count()
                );
                update_configured(&users);
                *USERS.lock() = users;
            }
            Err(e) => {
                // Mai aperto per un file rovinato: chiuso finché non si crea un amministratore.
                LOCKED.store(true, Ordering::Relaxed);
                crate::warn!("Accesso: account sull'SSD non leggibili ({}): accesso chiuso, si crea un nuovo amministratore con il codice sullo schermo", e);
            }
        }
    } else if crate::disco::archive_files(ARCHIVE_NAME).iter().any(|f| f.name == ARCHIVE_NAME) {
        // Il file c'è ma non si è potuto leggere (troppo grande o errore del disco).
        LOCKED.store(true, Ordering::Relaxed);
        crate::warn!("Accesso: account sull'SSD non leggibili: accesso chiuso, si crea un nuovo amministratore con il codice sullo schermo");
    }
    if !CONFIGURED.load(Ordering::Relaxed) {
        let code = new_code();
        crate::info!("Accesso non configurato: all.llm è aperto a tutta la rete finché non si crea l'amministratore (codice sullo schermo del PC)");
        show_code(&code);
        *SETUP.lock() = Some((code, 0));
    }
}

/// Testo per la barra di stato (il codice finché serve).
pub fn status_text() -> Option<String> {
    SETUP.try_lock()?.as_ref().map(|(c, _)| format!("codice di accesso {}", c))
}

/// Dal ciclo principale: salva gli account cambiati (e registra quelli già salvati da
/// `net::poll` durante un lavoro).
pub fn tick() {
    save_pending(false);
    let n = SAVED_IN_POLL.swap(0, Ordering::Relaxed);
    if n > 0 {
        crate::info!("Accesso: account salvati sull'SSD durante un lavoro del ciclo principale ({} volte)", n);
    }
}

/// Salvataggio in corso (niente rientri: `net::poll` può essere chiamato mentre si salva).
static SAVING: AtomicBool = AtomicBool::new(false);
/// Salvataggi fatti da `net::poll` durante un lavoro del ciclo principale (per le prove).
pub static SAVED_IN_POLL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Salva gli account cambiati. Lo chiama anche `net::poll` (dopo aver lasciato la rete,
/// `in_poll`): durante una chat lunga il ciclo principale resta occupato per minuti e un
/// riavvio in quel momento perdeva account e chiavi appena cambiati (successo il 29/12/2026
/// con la chiave degli strumenti). Solo `try_lock`: chi chiama `net::poll` può avere gli
/// account in mano.
pub fn save_pending(in_poll: bool) {
    if !DIRTY.load(Ordering::Acquire) || SAVING.swap(true, Ordering::AcqRel) {
        return;
    }
    let text = match USERS.try_lock() {
        Some(u) if DIRTY.swap(false, Ordering::AcqRel) => Some(to_json(&u)),
        _ => None,
    };
    if let Some(text) = text {
        if crate::disco::has_system() {
            match crate::disco::archive_store(ARCHIVE_NAME, text.as_bytes()) {
                Ok(()) if in_poll => {
                    SAVED_IN_POLL.fetch_add(1, Ordering::Relaxed);
                }
                Ok(()) => {}
                Err(e) => {
                    crate::warn!("Accesso: account non salvati sull'SSD: {}", e);
                    DIRTY.store(true, Ordering::Release);
                }
            }
        }
    }
    SAVING.store(false, Ordering::Release);
}

// --- Identificazione ---

/// Valore di un cookie dall'intestazione Cookie.
fn cookie_value<'a>(cookies: &'a str, name: &str) -> Option<&'a str> {
    cookies.split(';').map(str::trim).find_map(|c| c.strip_prefix(name).and_then(|r| r.strip_prefix('=')))
}

pub enum Ident {
    Who(Who),
    /// Nessuna credenziale.
    None,
    /// Credenziale presentata ma non valida (con il motivo).
    Bad(&'static str),
    /// Dati occupati (lock): riprovare.
    Busy,
}

/// Chi fa la richiesta, dalle intestazioni Authorization e Cookie (solo `try_lock`).
pub fn identify(method: &str, path: &str, query: &str, auth: &str, cookies: &str) -> Ident {
    if !configured() {
        return Ident::Who(Who { name: String::from("aperto"), admin: true, how: How::Open });
    }
    let Some(mut users) = USERS.try_lock() else { return Ident::Busy };
    let t = now();
    let auth = auth.trim();
    if let Some(key) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")).map(str::trim) {
        if key.starts_with(crate::net::cluster::TOKEN_PREFIX) {
            drop(users);
            return match crate::net::cluster::node_of(key) {
                Ok(Some(name)) => Ident::Who(Who { name: format!("nodo {}", name), admin: false, how: How::Node }),
                Ok(None) => Ident::Bad("chiave del cluster sconosciuta: abbina di nuovo i PC"),
                Err(()) => Ident::Busy,
            };
        }
        if !key.starts_with("allm-") {
            return Ident::Bad("chiave API non valida (le chiavi di all.llm cominciano con allm-)");
        }
        let h = sha(key.as_bytes());
        for u in users.iter_mut() {
            let (name, admin, active) = (u.name.clone(), u.admin, u.active);
            if let Some(k) = u.keys.iter_mut().find(|k| same(&k.hash, &h)) {
                if !active {
                    return Ident::Bad("account disattivato");
                }
                k.used = t;
                return Ident::Who(Who { name, admin, how: How::ApiKey });
            }
        }
        return Ident::Bad("chiave API sconosciuta o revocata");
    }
    if let Some((blob, sig)) = auth.split_once(':').filter(|(b, _)| b.starts_with("AAAAC3NzaC1lZDI1NTE5")) {
        let ts = crate::net::http::query_param(query, "ts");
        let Ok(tsn) = ts.parse::<u64>() else { return Ident::Bad("firma Ollama senza ts") };
        // Con l'ora della rete la firma vale 10 minuti (contro la ripetizione delle richieste).
        if crate::sysinfo::TIME_FROM_NET.load(Ordering::Relaxed) && tsn.abs_diff(t) > 600 {
            return Ident::Bad("firma Ollama scaduta: controlla l'orologio del PC");
        }
        let Ok(sig) = allm_llm::immagine::base64(sig) else { return Ident::Bad("firma Ollama non valida") };
        let Ok(sig) = <[u8; 64]>::try_from(sig.as_slice()) else { return Ident::Bad("firma Ollama non valida") };
        let msg = format!("{},{}?ts={}", method, path, ts);
        for u in users.iter_mut() {
            let (name, admin, active) = (u.name.clone(), u.admin, u.active);
            if let Some(k) = u.ollama.iter_mut().find(|k| k.blob == blob) {
                let ok = ed25519_dalek::VerifyingKey::from_bytes(&k.pk)
                    .map(|vk| vk.verify_strict(msg.as_bytes(), &ed25519_dalek::Signature::from_bytes(&sig)).is_ok())
                    .unwrap_or(false);
                if !ok {
                    return Ident::Bad("firma Ollama non valida");
                }
                if !active {
                    return Ident::Bad("account disattivato");
                }
                k.used = t;
                return Ident::Who(Who { name, admin, how: How::Ollama });
            }
        }
        return Ident::Bad("chiave Ollama non registrata: aggiungila nel tuo account sulla pagina di all.llm");
    }
    drop(users);
    if let Some(tok) = cookie_value(cookies, COOKIE) {
        let h = sha(tok.as_bytes());
        let Some(mut ss) = SESSIONS.try_lock() else { return Ident::Busy };
        ss.retain(|s| s.expires > t);
        let Some(s) = ss.iter().find(|s| same(&s.hash, &h)) else { return Ident::Bad("sessione scaduta: accedi di nuovo") };
        let user = s.user.clone();
        drop(ss);
        let Some(users) = USERS.try_lock() else { return Ident::Busy };
        return match users.iter().find(|u| u.name == user && u.active) {
            Some(u) => Ident::Who(Who { name: u.name.clone(), admin: u.admin, how: How::Session }),
            None => Ident::Bad("account disattivato o eliminato"),
        };
    }
    Ident::None
}

// --- Richieste dell'accesso e degli account (risposte JSON) ---

/// Risposta: (codice HTTP, corpo JSON, intestazioni in più).
pub struct Out {
    pub code: &'static str,
    pub body: String,
    pub headers: String,
}

fn ok(body: String) -> Out {
    Out { code: "200 OK", body, headers: String::new() }
}

fn err(code: &'static str, msg: &str) -> Out {
    Out { code, body: crate::lingua::error_json(msg), headers: String::new() }
}

fn busy() -> Out {
    err("503 Service Unavailable", "occupato, riprova")
}

fn field(j: &Option<Json>, k: &str) -> String {
    j.as_ref().and_then(|j| j.get(k)).and_then(|v| v.as_str()).map(String::from).unwrap_or_default()
}

fn new_session(user: &str) -> Option<String> {
    let tok = sha256::hex(&random::<32>());
    let mut ss = SESSIONS.try_lock()?;
    let t = now();
    ss.retain(|s| s.expires > t);
    if ss.len() >= MAX_SESSIONS {
        ss.remove(0);
    }
    ss.push(Session { hash: sha(tok.as_bytes()), user: String::from(user), expires: t + SESSION_S });
    Some(tok)
}

fn set_cookie(tok: &str, max_age: u64) -> String {
    format!("Set-Cookie: {}={}; Path=/; Max-Age={}; Secure; HttpOnly; SameSite=Strict\r\n", COOKIE, tok, max_age)
}

fn user_json(u: &User) -> String {
    format!(
        "{{\"utente\":\"{}\",\"nome\":\"{}\",\"cognome\":\"{}\",\"admin\":{},\"attivo\":{}}}",
        u.name,
        json_escape(&u.first),
        json_escape(&u.last),
        u.admin,
        u.active
    )
}

fn new_user(name: &str, first: &str, last: &str, password: &str, admin: bool) -> User {
    let salt = random::<16>();
    User {
        name: String::from(name),
        first: String::from(first.trim()),
        last: String::from(last.trim()),
        admin,
        active: true,
        salt,
        hash: sha256::pbkdf2(password.as_bytes(), &salt, ITERATIONS),
        iter: ITERATIONS,
        keys: Vec::new(),
        ollama: Vec::new(),
    }
}

fn check_password(password: &str) -> Result<(), &'static str> {
    if password.chars().count() < 8 {
        Err("la password deve avere almeno 8 caratteri")
    } else if password.len() > 256 {
        Err("password troppo lunga")
    } else {
        Ok(())
    }
}

/// Troppi tentativi sbagliati di recente (per quel nome o in tutto)?
fn throttled(name: &str) -> Option<bool> {
    let mut f = FAILS.try_lock()?;
    let t = now();
    f.retain(|(_, s)| s + 300 > t);
    Some(f.iter().filter(|(n, _)| n == name).count() >= 5 || f.iter().filter(|(_, s)| s + 60 > t).count() >= 20)
}

fn note_fail(name: &str) {
    if let Some(mut f) = FAILS.try_lock() {
        if f.len() < 1000 {
            f.push((String::from(name), now()));
        }
    }
}

/// Stato dell'accesso per la pagina (`GET /api/accesso`).
pub fn status(who: Option<&Who>, secure: bool) -> Out {
    let user = match who {
        Some(w) if w.how != How::Open => match USERS.try_lock() {
            Some(users) => users.iter().find(|u| u.name == w.name).map(user_json).unwrap_or_else(|| String::from("null")),
            None => return busy(),
        },
        _ => String::from("null"),
    };
    ok(format!(
        "{{\"configurato\":{},\"utente\":{},\"https\":{},\"impronta\":\"{}\"}}",
        configured(),
        user,
        secure,
        crate::net::certificati::fingerprint().unwrap_or_default()
    ))
}

/// `POST /api/accesso`: nome e password → cookie di sessione.
pub fn login(body: &[u8]) -> Out {
    let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    // "nome" per compatibilità con i client della prima versione.
    let name = Some(field(&j, "utente")).filter(|u| !u.is_empty()).unwrap_or_else(|| field(&j, "nome"));
    let password = field(&j, "password");
    match throttled(&name) {
        None => return busy(),
        Some(true) => return err("429 Too Many Requests", "troppi tentativi sbagliati: riprova fra qualche minuto"),
        Some(false) => {}
    }
    let found = {
        let Some(users) = USERS.try_lock() else { return busy() };
        users.iter().find(|u| u.name == name && u.active).map(|u| (u.salt, u.hash, u.iter))
    };
    // Anche per un nome sconosciuto si calcola un hash: stesso tempo di risposta.
    let (salt, hash, iter) = found.unwrap_or(([0; 16], [0; 32], ITERATIONS));
    let h = sha256::pbkdf2(password.as_bytes(), &salt, iter);
    if found.is_none() || !same(&h, &hash) {
        note_fail(&name);
        return err("401 Unauthorized", "nome utente o password sbagliati");
    }
    let Some(tok) = new_session(&name) else { return busy() };
    let user = USERS.try_lock().and_then(|u| u.iter().find(|u| u.name == name).map(user_json)).unwrap_or_else(|| String::from("null"));
    Out { code: "200 OK", body: format!("{{\"ok\":true,\"utente\":{}}}", user), headers: set_cookie(&tok, SESSION_S) }
}

/// `POST /api/esci`: chiude la sessione.
pub fn logout(cookies: &str) -> Out {
    if let Some(tok) = cookie_value(cookies, COOKIE) {
        let h = sha(tok.as_bytes());
        if let Some(mut ss) = SESSIONS.try_lock() {
            ss.retain(|s| !same(&s.hash, &h));
        }
    }
    Out { code: "200 OK", body: String::from("{\"ok\":true}"), headers: set_cookie("", 0) }
}

/// `POST /api/accesso/configura`: codice dello schermo, nome e password del primo amministratore.
pub fn setup(body: &[u8]) -> Out {
    if CONFIGURED.load(Ordering::Relaxed) {
        return err("409 Conflict", "l'accesso è già configurato");
    }
    let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    let (code, name, password) = (field(&j, "codice"), field(&j, "utente"), field(&j, "password"));
    let (first, last) = (field(&j, "nome"), field(&j, "cognome"));
    {
        let Some(mut st) = SETUP.try_lock() else { return busy() };
        let Some((want, fails)) = st.as_mut() else { return err("409 Conflict", "nessun codice attivo") };
        let given: String = code.chars().filter(|c| c.is_ascii_digit()).collect();
        let expected: String = want.chars().filter(|c| c.is_ascii_digit()).collect();
        if !same(given.as_bytes(), expected.as_bytes()) {
            *fails += 1;
            if *fails >= 5 {
                // Dopo 5 tentativi sbagliati il codice cambia (lo mostra il ciclo principale).
                *st = Some((new_code(), 0));
                NEW_CODE_SHOWN.store(false, Ordering::Release);
                return err("403 Forbidden", "codice sbagliato per 5 volte: sullo schermo del PC ce n'è uno nuovo");
            }
            return err("403 Forbidden", "codice sbagliato: è quello sullo schermo del PC");
        }
    }
    if let Err(e) = check_person(&first, &last, &name).and_then(|()| check_password(&password)) {
        return err("400 Bad Request", e);
    }
    let u = new_user(&name, &first, &last, &password, true);
    {
        let Some(mut users) = USERS.try_lock() else { return busy() };
        users.retain(|x| x.name != name);
        users.push(u);
        update_configured(&users);
    }
    DIRTY.store(true, Ordering::Release);
    let Some(tok) = new_session(&name) else { return busy() };
    let user = USERS.try_lock().and_then(|u| u.iter().find(|u| u.name == name).map(user_json)).unwrap_or_else(|| String::from("null"));
    Out { code: "200 OK", body: format!("{{\"ok\":true,\"utente\":{}}}", user), headers: set_cookie(&tok, SESSION_S) }
}

/// Codice nuovo (dopo i tentativi sbagliati) da mostrare sullo schermo.
static NEW_CODE_SHOWN: AtomicBool = AtomicBool::new(true);

/// Dal ciclo principale: mostra il codice nuovo, se è cambiato.
pub fn show_pending_code() {
    if NEW_CODE_SHOWN.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Some((c, _)) = SETUP.lock().clone() {
        show_code(&c);
    }
}

fn new_api_key(user: &mut User, name: &str) -> String {
    let key = format!("allm-{}", sha256::hex(&random::<24>()));
    user.keys.push(ApiKey {
        id: sha256::hex(&random::<4>()),
        name: String::from(name),
        hash: sha(key.as_bytes()),
        prefix: String::from(&key[..13]),
        created: now(),
        used: 0,
    });
    key
}

fn keys_json(u: &User) -> String {
    let k: Vec<String> = u
        .keys
        .iter()
        .map(|k| {
            format!(
                "{{\"id\":\"{}\",\"nome\":\"{}\",\"prefisso\":\"{}\",\"creata\":{},\"usata\":{}}}",
                k.id,
                json_escape(&k.name),
                k.prefix,
                k.created,
                k.used
            )
        })
        .collect();
    let o: Vec<String> = u
        .ollama
        .iter()
        .map(|k| {
            format!(
                "{{\"id\":\"{}\",\"nome\":\"{}\",\"chiave\":\"{}…\",\"creata\":{},\"usata\":{}}}",
                k.id,
                json_escape(&k.name),
                json_escape(&k.blob.chars().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<String>()),
                k.created,
                k.used
            )
        })
        .collect();
    format!("{{\"utente\":{},\"chiavi\":[{}],\"ollama\":[{}]}}", user_json(u), k.join(","), o.join(","))
}

/// Richieste dell'utente sul proprio account (`/api/utente...`).
pub fn account(who: &Who, method: &str, path: &str, body: &[u8]) -> Out {
    if who.how == How::Open {
        return err("409 Conflict", "accesso non ancora configurato: crea prima l'amministratore");
    }
    let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    // La password si calcola fuori dal lock (PBKDF2 richiede un decimo di secondo).
    if (method, path) == ("POST", "/api/utente/password") {
        let (old, new) = (field(&j, "attuale"), field(&j, "nuova"));
        if let Err(e) = check_password(&new) {
            return err("400 Bad Request", e);
        }
        let cur = USERS.try_lock().and_then(|u| u.iter().find(|u| u.name == who.name).map(|u| (u.salt, u.hash, u.iter)));
        let Some((salt, hash, iter)) = cur else { return busy() };
        if !same(&sha256::pbkdf2(old.as_bytes(), &salt, iter), &hash) {
            note_fail(&who.name);
            return err("403 Forbidden", "password attuale sbagliata");
        }
        let nu = new_user(&who.name, "", "", &new, false);
        let Some(mut users) = USERS.try_lock() else { return busy() };
        if let Some(u) = users.iter_mut().find(|u| u.name == who.name) {
            (u.salt, u.hash, u.iter) = (nu.salt, nu.hash, nu.iter);
        }
        DIRTY.store(true, Ordering::Release);
        return ok(String::from("{\"ok\":true}"));
    }
    let Some(mut users) = USERS.try_lock() else { return busy() };
    let Some(u) = users.iter_mut().find(|u| u.name == who.name) else { return err("404 Not Found", "account non trovato") };
    let r = match (method, path) {
        ("GET", "/api/utente") => ok(keys_json(u)),
        ("POST", "/api/utente/profilo") => {
            let (first, last) = (field(&j, "nome"), field(&j, "cognome"));
            if let Err(e) = check_person(&first, &last, &u.name.clone()) {
                return err("400 Bad Request", e);
            }
            u.first = String::from(first.trim());
            u.last = String::from(last.trim());
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", "/api/utente/chiavi") => {
            let name = field(&j, "nome");
            if !label_ok(&name) {
                return err("400 Bad Request", "dai un nome alla chiave (per esempio il PC su cui la usi)");
            }
            if u.keys.len() >= 32 {
                return err("409 Conflict", "troppe chiavi: eliminane qualcuna");
            }
            let key = new_api_key(u, name.trim());
            DIRTY.store(true, Ordering::Release);
            ok(format!("{{\"ok\":true,\"chiave\":\"{}\"}}", key))
        }
        ("POST", "/api/utente/chiavi/elimina") => {
            let id = field(&j, "id");
            let n = u.keys.len();
            u.keys.retain(|k| k.id != id);
            if u.keys.len() == n {
                return err("404 Not Found", "chiave non trovata");
            }
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", "/api/utente/ollama") => {
            let (name, text) = (field(&j, "nome"), field(&j, "chiave"));
            let (blob, pk) = match parse_ollama_key(&text) {
                Ok(x) => x,
                Err(e) => return err("400 Bad Request", &e),
            };
            // Nome scelto, o il commento della chiave (al massimo 64 caratteri).
            let comment: String = text.split_whitespace().nth(2).unwrap_or("ollama").chars().take(64).collect();
            let name = if label_ok(&name) { String::from(name.trim()) } else { comment };
            if u.ollama.iter().any(|k| k.blob == blob) {
                return err("409 Conflict", "chiave già registrata");
            }
            if u.ollama.len() >= 32 {
                return err("409 Conflict", "troppe chiavi: eliminane qualcuna");
            }
            u.ollama.push(OllamaKey { id: sha256::hex(&random::<4>()), name, blob, pk, created: now(), used: 0 });
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", "/api/utente/ollama/elimina") => {
            let id = field(&j, "id");
            let n = u.ollama.len();
            u.ollama.retain(|k| k.id != id);
            if u.ollama.len() == n {
                return err("404 Not Found", "chiave non trovata");
            }
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        _ => err("404 Not Found", "richiesta sconosciuta"),
    };
    r
}

/// Richieste dell'amministratore sugli account (`/api/utenti...`).
pub fn admin(method: &str, path: &str, body: &[u8]) -> Out {
    let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    let name = field(&j, "utente");
    let (first, last) = (field(&j, "nome"), field(&j, "cognome"));
    let flag = |k: &str| j.as_ref().and_then(|j| j.get(k)).and_then(|v| v.as_bool());
    match (method, path) {
        ("GET", "/api/utenti") => {
            let Some(users) = USERS.try_lock() else { return busy() };
            let v: Vec<String> = users
                .iter()
                .map(|u| {
                    let mut j = user_json(u);
                    j.pop();
                    format!("{},\"chiavi\":{},\"ollama\":{}}}", j, u.keys.len(), u.ollama.len())
                })
                .collect();
            ok(format!("{{\"utenti\":[{}]}}", v.join(",")))
        }
        ("POST", "/api/utenti") => {
            let password = field(&j, "password");
            if let Err(e) = check_person(&first, &last, &name).and_then(|()| check_password(&password)) {
                return err("400 Bad Request", e);
            }
            if USERS.try_lock().is_some_and(|u| u.iter().any(|u| u.name == name)) {
                return err("409 Conflict", "esiste già un account con questo nome utente");
            }
            let u = new_user(&name, &first, &last, &password, flag("admin").unwrap_or(false));
            let Some(mut users) = USERS.try_lock() else { return busy() };
            users.push(u);
            update_configured(&users);
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", "/api/utenti/modifica") => {
            let password = field(&j, "password");
            if !password.is_empty() {
                if let Err(e) = check_password(&password) {
                    return err("400 Bad Request", e);
                }
            }
            // Nome e cognome si cambiano insieme (tutti e due presenti).
            let person = !first.is_empty() || !last.is_empty();
            if person {
                if let Err(e) = check_person(&first, &last, &name) {
                    return err("400 Bad Request", e);
                }
            }
            let nu = (!password.is_empty()).then(|| new_user(&name, "", "", &password, false));
            let Some(mut users) = USERS.try_lock() else { return busy() };
            let admins_after = |users: &[User], admin: bool, active: bool| {
                users.iter().filter(|u| if u.name == name { admin && active } else { u.admin && u.active }).count()
            };
            let Some(cur) = users.iter().find(|u| u.name == name).map(|u| (u.admin, u.active)) else {
                return err("404 Not Found", "account non trovato");
            };
            let (admin, active) = (flag("admin").unwrap_or(cur.0), flag("attivo").unwrap_or(cur.1));
            if admins_after(&users, admin, active) == 0 {
                return err("409 Conflict", "deve restare almeno un amministratore attivo");
            }
            if let Some(u) = users.iter_mut().find(|u| u.name == name) {
                u.admin = admin;
                u.active = active;
                if let Some(nu) = nu {
                    (u.salt, u.hash, u.iter) = (nu.salt, nu.hash, nu.iter);
                }
                if person {
                    u.first = String::from(first.trim());
                    u.last = String::from(last.trim());
                }
            }
            update_configured(&users);
            drop(users);
            // Le sessioni di un account disattivato o con la password cambiata finiscono.
            if !active || !password.is_empty() {
                if let Some(mut ss) = SESSIONS.try_lock() {
                    ss.retain(|s| s.user != name);
                }
            }
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", "/api/utenti/elimina") => {
            let Some(mut users) = USERS.try_lock() else { return busy() };
            if !users.iter().any(|u| u.name == name) {
                return err("404 Not Found", "account non trovato");
            }
            if users.iter().filter(|u| u.name != name && u.admin && u.active).count() == 0 {
                return err("409 Conflict", "deve restare almeno un amministratore attivo");
            }
            users.retain(|u| u.name != name);
            drop(users);
            if let Some(mut ss) = SESSIONS.try_lock() {
                ss.retain(|s| s.user != name);
            }
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        _ => err("404 Not Found", "richiesta sconosciuta"),
    }
}

/// `POST /api/accesso/chiave-firmata`: chiave API del primo amministratore per gli strumenti
/// del PC di sviluppo, firmata con la chiave degli aggiornamenti
/// (`chiave-api|nome|impronta|nonce`). L'impronta SHA-256 (esadecimale minuscolo) è quella del
/// certificato dell'autorità di cui si fida lo strumento: se una macchina in mezzo gli ha dato
/// la sua, la firma non corrisponde a quella di all.llm e la richiesta inoltrata si rifiuta.
pub fn signed_key(body: &[u8]) -> Out {
    let j = crate::json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    let (name, firma) = (field(&j, "nome"), field(&j, "firma"));
    if !label_ok(&name) {
        return err("400 Bad Request", "serve un nome per la chiave");
    }
    let Some(ca) = crate::net::certificati::fingerprint() else { return busy() };
    let ca: String = ca.chars().filter(|c| *c != ':').collect::<String>().to_ascii_lowercase();
    if let Err(e) = crate::disco::verify(&format!("chiave-api|{}|{}", name, ca), &firma) {
        return err("403 Forbidden", &e);
    }
    if !configured() {
        return err("409 Conflict", "accesso non ancora configurato: non serve una chiave");
    }
    let Some(mut users) = USERS.try_lock() else { return busy() };
    let Some(u) = users.iter_mut().find(|u| u.admin && u.active) else { return err("409 Conflict", "nessun amministratore") };
    let label = format!("strumenti: {}", name.trim());
    u.keys.retain(|k| k.name != label);
    let key = new_api_key(u, &label);
    let user = u.name.clone();
    DIRTY.store(true, Ordering::Release);
    ok(format!("{{\"ok\":true,\"chiave\":\"{}\",\"utente\":\"{}\"}}", key, user))
}
