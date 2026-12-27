//! App create dall'AI (fase 8). Un'app è una pagina HTML (con CSS e JavaScript nel file)
//! scritta dal modello caricato a partire da una descrizione, e modificabile chiedendolo al
//! modello. Le app si aprono nella pagina di all.llm dentro un riquadro isolato (iframe con
//! `sandbox` senza `allow-same-origin` e una regola CSP che vieta ogni connessione): niente
//! internet, cookie o sessione. Con all.llm parlano solo attraverso la pagina, con l'oggetto
//! `allm` (modello: `allm.chat`; dati propri sull'SSD: `allm.storage`).
//!
//! Tutte le app stanno in un solo file dell'archivio dell'SSD (`impostazioni/app`, nascosto
//! fra i file; l'archivio ha al massimo 255 voci); senza SSD restano in memoria fino al
//! riavvio. Il gestore HTTP usa solo `try_lock` (mai l'SSD); creazione e modifica (il modello
//! scrive l'app) sono lavori del ciclo principale (`run`); il salvataggio lo fa `tick`.

use crate::accessi::{Out, Who};
use crate::json::{self, Json};
use crate::net::http::{self, json_escape};
use alloc::{format, string::String, vec::Vec};
use allm_llm::strumenti::{Effort, Msg};
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

const ARCHIVE_NAME: &str = "impostazioni/app";
const MAX_APPS: usize = 100;
const MAX_CODE: usize = 512 << 10;
const MAX_DATA: usize = 1 << 20;
const MAX_KEY: usize = 200;
/// Testi brevi delle app (nome, descrizione, richiesta di modifica), in caratteri.
const MAX_NAME: usize = 100;
const MAX_TEXT: usize = 4000;
/// Token al massimo per un'app scritta dal modello (circa 40 KB di codice).
const MAX_TOKENS: usize = 12_000;

pub struct App {
    pub id: String,
    pub nome: String,
    pub descrizione: String,
    pub autore: String,
    pub creata: u64,
    pub aggiornata: u64,
    pub versione: u32,
    pub codice: String,
    /// Versione precedente (per annullare l'ultima modifica).
    pub precedente: Option<String>,
    /// Descrizione e richieste di modifica, nell'ordine.
    pub richieste: Vec<String>,
    /// Dati dell'app: chiave → valore JSON (testo compatto).
    pub dati: Vec<(String, String)>,
}

static APPS: Mutex<Vec<App>> = Mutex::new(Vec::new());
static DIRTY: AtomicBool = AtomicBool::new(false);

/// Lavoro del modello (creazione o modifica di un'app), dal gestore HTTP al ciclo principale.
pub enum AppJob {
    Create { descrizione: String, nome: String, autore: String },
    Modify { id: String, richiesta: String },
}

/// Stato dell'ultimo lavoro, per la pagina.
struct JobState {
    id: String,
    cosa: &'static str,
    in_corso: bool,
    token: usize,
    esito: String,
    esito_en: String,
    ok: bool,
}

static JOB: Mutex<Option<JobState>> = Mutex::new(None);

/// Istruzioni per il modello (messaggio di sistema).
const PROMPT: &str = "Sei lo sviluppatore delle app di all.llm, un sistema di intelligenza artificiale. \
Scrivi un'app web completa in UN SOLO file HTML, con CSS e JavaScript dentro il file, con i testi \
nella stessa lingua della richiesta dell'utente (in inglese se la richiesta è in inglese), semplice da usare \
anche su un telefono, con un aspetto curato.

Regole:
- Niente risorse esterne: niente CDN, librerie, font o immagini da internet (l'app non ha accesso alla rete). \
Disegni e icone con CSS, SVG o emoji.
- Non usare localStorage, sessionStorage, cookie, IndexedDB, fetch, XMLHttpRequest, WebSocket o window.open: \
non funzionano. Per salvare dati e per usare il modello AI c'è l'oggetto globale `allm`, già presente nella \
pagina (non definirlo e non controllare se esiste):
  - `await allm.storage.get(chiave)` restituisce il valore salvato o null; `await allm.storage.set(chiave, valore)` \
salva un valore JSON (oggetto, lista, numero, testo); `await allm.storage.remove(chiave)`; \
`await allm.storage.keys()` restituisce la lista delle chiavi. I dati restano sul server di all.llm.
  - `await allm.chat(messaggi, opzioni)` restituisce il testo della risposta del modello AI. `messaggi` è una \
lista di {role: \"system\" | \"user\" | \"assistant\", content: \"testo\"}; `opzioni` (facoltative): \
{temperature: 0.7, maxTokens: 1024, onToken: (pezzo) => {...}} (con onToken il testo arriva un pezzo alla volta). \
Una risposta può richiedere vari secondi: mostra che l'app sta aspettando.
  - `await allm.info()` restituisce {modello, utente}.
- All'avvio carica i dati salvati; salvali a ogni modifica. Racchiudi le chiamate ad allm in try/catch e mostra \
gli errori all'utente.
- Metti nel <title> un nome breve per l'app.

Rispondi solo con il file completo in un blocco ```html ... ```.";

// --- Salvataggio ---

fn obj(fields: Vec<(&str, Json)>) -> Json {
    Json::Obj(fields.into_iter().map(|(k, v)| (String::from(k), v)).collect())
}

fn s(v: &str) -> Json {
    Json::Str(String::from(v))
}

fn to_json(apps: &[App]) -> String {
    let list: Vec<Json> = apps
        .iter()
        .map(|a| {
            let mut f = alloc::vec![
                ("id", s(&a.id)),
                ("nome", s(&a.nome)),
                ("descrizione", s(&a.descrizione)),
                ("autore", s(&a.autore)),
                ("creata", Json::Num(a.creata as f64)),
                ("aggiornata", Json::Num(a.aggiornata as f64)),
                ("versione", Json::Num(a.versione as f64)),
                ("codice", s(&a.codice)),
                ("richieste", Json::Arr(a.richieste.iter().map(|r| s(r)).collect())),
                ("dati", Json::Obj(a.dati.iter().map(|(k, v)| (k.clone(), s(v))).collect())),
            ];
            if let Some(p) = &a.precedente {
                f.push(("precedente", s(p)));
            }
            obj(f)
        })
        .collect();
    obj(alloc::vec![("versione", Json::Num(1.0)), ("app", Json::Arr(list))]).compact()
}

fn from_json(text: &str) -> Result<Vec<App>, String> {
    let j = json::parse(text)?;
    let st = |a: &Json, k: &str| String::from(a.get(k).and_then(Json::as_str).unwrap_or(""));
    let num = |a: &Json, k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0) as u64;
    Ok(j.get("app")
        .and_then(Json::as_arr)
        .unwrap_or(&[])
        .iter()
        .map(|a| App {
            id: st(a, "id"),
            nome: st(a, "nome"),
            descrizione: st(a, "descrizione"),
            autore: st(a, "autore"),
            creata: num(a, "creata"),
            aggiornata: num(a, "aggiornata"),
            versione: num(a, "versione") as u32,
            codice: st(a, "codice"),
            precedente: a.get("precedente").and_then(Json::as_str).map(String::from),
            richieste: a.get("richieste").and_then(Json::as_arr).unwrap_or(&[]).iter().filter_map(|r| r.as_str().map(String::from)).collect(),
            dati: a
                .get("dati")
                .and_then(Json::as_obj)
                .unwrap_or(&[])
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|t| (k.clone(), String::from(t))))
                .collect(),
        })
        .filter(|a| !a.id.is_empty())
        .collect())
}

/// All'avvio: le app dall'archivio dell'SSD.
pub fn init() {
    let Some(f) = crate::disco::archive_files(ARCHIVE_NAME).into_iter().find(|f| f.name == ARCHIVE_NAME) else { return };
    let text = match crate::disco::archive_load(&f) {
        Ok((p, l)) => {
            let t = String::from_utf8_lossy(unsafe { core::slice::from_raw_parts(p as *const u8, f.len as usize) }).into_owned();
            crate::phys::free(p, l);
            t
        }
        Err(e) => {
            crate::warn!("App: archivio non leggibile ({})", e);
            return;
        }
    };
    match from_json(&text) {
        Ok(apps) => {
            if !apps.is_empty() {
                crate::info!("App create dall'AI: {} ({} KiB)", apps.len(), text.len() >> 10);
            }
            *APPS.lock() = apps;
        }
        Err(e) => crate::warn!("App: archivio non valido ({})", e),
    }
}

/// Dal ciclo principale: salva le app cambiate sull'SSD.
pub fn tick() {
    if !DIRTY.swap(false, Ordering::AcqRel) || !crate::disco::has_system() {
        return;
    }
    let text = to_json(&APPS.lock());
    if let Err(e) = crate::disco::archive_store(ARCHIVE_NAME, text.as_bytes()) {
        crate::warn!("App: non salvate sull'SSD: {}", e);
        DIRTY.store(true, Ordering::Release);
    }
}

// --- Risposte ---

fn ok(body: String) -> Out {
    Out { code: "200 OK", body, headers: String::new() }
}

fn err(code: &'static str, msg: &str) -> Out {
    Out { code, body: crate::lingua::error_json(msg), headers: String::new() }
}

fn busy() -> Out {
    err("503 Service Unavailable", "occupato, riprova")
}

fn meta_json(a: &App) -> String {
    let dati: usize = a.dati.iter().map(|(k, v)| k.len() + v.len()).sum();
    format!(
        "{{\"id\":\"{}\",\"nome\":\"{}\",\"descrizione\":\"{}\",\"autore\":\"{}\",\"creata\":{},\"aggiornata\":{},\"versione\":{},\"byte\":{},\"dati\":{},\"annullabile\":{}}}",
        json_escape(&a.id),
        json_escape(&a.nome),
        json_escape(&a.descrizione),
        json_escape(&a.autore),
        a.creata,
        a.aggiornata,
        a.versione,
        a.codice.len(),
        dati,
        a.precedente.is_some()
    )
}

fn job_json() -> String {
    match JOB.try_lock().as_deref() {
        Some(Some(j)) => format!(
            "{{\"id\":\"{}\",\"cosa\":\"{}\",\"in_corso\":{},\"token\":{},\"ok\":{},\"esito\":\"{}\",\"esito_en\":\"{}\"}}",
            json_escape(&j.id),
            j.cosa,
            j.in_corso,
            j.token,
            j.ok,
            json_escape(&j.esito),
            json_escape(&j.esito_en)
        ),
        _ => String::from("null"),
    }
}

fn job_running() -> bool {
    JOB.try_lock().is_none_or(|g| g.as_ref().is_some_and(|j| j.in_corso))
}

/// Nome breve per un identificatore: lettere e cifre minuscole, trattini.
fn slug(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars().flat_map(char::to_lowercase) {
        let c = match c {
            'à' | 'á' => 'a',
            'è' | 'é' => 'e',
            'ì' | 'í' => 'i',
            'ò' | 'ó' => 'o',
            'ù' | 'ú' => 'u',
            c => c,
        };
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
        if out.len() >= 40 {
            break;
        }
    }
    let out = String::from(out.trim_end_matches('-'));
    if out.is_empty() { String::from("app") } else { out }
}

fn unique_id(apps: &[App], base: &str) -> String {
    let mut id = String::from(base);
    let mut k = 2;
    while apps.iter().any(|a| a.id == id) {
        id = format!("{}-{}", base, k);
        k += 1;
    }
    id
}

fn field(j: &Option<Json>, k: &str) -> String {
    String::from(j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_str).unwrap_or("").trim())
}

/// Titolo della pagina (contenuto di <title>), se c'è.
fn title_of(code: &str) -> Option<String> {
    let lower = code.to_ascii_lowercase();
    let a = lower.find("<title>")? + 7;
    let b = a + lower[a..].find("</title>")?;
    let t = code.get(a..b)?.trim();
    (!t.is_empty()).then(|| String::from(t))
}

/// Il file HTML nella risposta del modello: il blocco ```html, altrimenti da <!DOCTYPE o
/// <html fino a </html>.
fn extract_html(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    if let Some(p) = lower.find("```html") {
        let start = p + text[p..].find('\n')? + 1;
        let end = text[start..].find("```").map_or(text.len(), |e| start + e);
        let code = text[start..end].trim();
        if code.to_ascii_lowercase().contains("</html>") || code.to_ascii_lowercase().contains("<body") {
            return Some(String::from(code));
        }
    }
    let start = lower.find("<!doctype").or_else(|| lower.find("<html"))?;
    let end = lower.rfind("</html>")? + 7;
    (end > start).then(|| String::from(text[start..end].trim()))
}

// --- Richieste HTTP ---

/// /api/app...: elenco, app, dati, creazione e modifica (lavori del ciclo principale).
pub fn api(who: &Who, method: &str, path: &str, query: &str, body: &[u8], actions: &mut Vec<http::Action>) -> Out {
    let j = json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    let rest = path.strip_prefix("/api/app").unwrap_or("");
    let parts: Vec<&str> = rest.split('/').filter(|p| !p.is_empty()).collect();
    match (method, parts.as_slice()) {
        ("GET", []) => {
            let Some(apps) = APPS.try_lock() else { return busy() };
            let list: Vec<String> = apps.iter().map(meta_json).collect();
            ok(format!(
                "{{\"app\":[{}],\"lavoro\":{},\"modello\":{},\"ssd\":{}}}",
                list.join(","),
                job_json(),
                http::MODEL_NAME.try_lock().is_some_and(|m| m.is_some()),
                crate::disco::has_system()
            ))
        }
        // Nuova app: dal modello (descrizione) o con il codice già scritto (agenti esterni).
        ("POST", []) => {
            let (descrizione, nome, codice) = (field(&j, "descrizione"), field(&j, "nome"), field(&j, "codice"));
            if !codice.is_empty() {
                return set_code(None, &nome, &descrizione, &codice, &who.name);
            }
            if descrizione.len() < 5 || descrizione.chars().count() > MAX_TEXT || nome.chars().count() > MAX_NAME {
                return err("400 Bad Request", "descrivi l'app da creare (al massimo 4000 caratteri, nome al massimo 100)");
            }
            if let Some(o) = can_start() {
                return o;
            }
            start(AppJob::Create { descrizione, nome, autore: who.name.clone() }, "", "creazione", actions)
        }
        ("GET", [id]) => {
            let Some(apps) = APPS.try_lock() else { return busy() };
            match apps.iter().find(|a| a.id == *id) {
                Some(a) => ok(format!(
                    "{{\"app\":{},\"codice\":\"{}\",\"richieste\":[{}]}}",
                    meta_json(a),
                    json_escape(&a.codice),
                    a.richieste.iter().map(|r| format!("\"{}\"", json_escape(r))).collect::<Vec<_>>().join(",")
                )),
                None => err("404 Not Found", "app non trovata"),
            }
        }
        ("POST", [id, "modifica"]) => {
            let richiesta = field(&j, "richiesta");
            if richiesta.len() < 3 || richiesta.chars().count() > MAX_TEXT {
                return err("400 Bad Request", "scrivi la modifica da fare (al massimo 4000 caratteri)");
            }
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            if let Some(o) = can_start() {
                return o;
            }
            start(AppJob::Modify { id: String::from(*id), richiesta }, id, "modifica", actions)
        }
        ("POST", [id, "codice"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            set_code(Some(id), &field(&j, "nome"), &field(&j, "descrizione"), &field(&j, "codice"), &who.name)
        }
        ("POST", [id, "annulla"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            let Some(mut apps) = APPS.try_lock() else { return busy() };
            let Some(a) = apps.iter_mut().find(|a| a.id == *id) else { return err("404 Not Found", "app non trovata") };
            let Some(p) = a.precedente.take() else { return err("409 Conflict", "niente da annullare") };
            a.codice = p;
            a.versione = a.versione.saturating_sub(1).max(1);
            a.aggiornata = crate::sysinfo::unix_now();
            a.richieste.pop();
            DIRTY.store(true, Ordering::Release);
            ok(format!("{{\"ok\":true,\"app\":{}}}", meta_json(a)))
        }
        ("POST", [id, "elimina"]) => {
            let Some(mut apps) = APPS.try_lock() else { return busy() };
            let Some(i) = apps.iter().position(|a| a.id == *id) else { return err("404 Not Found", "app non trovata") };
            if !who.admin && apps[i].autore != who.name && !apps[i].autore.is_empty() {
                return err("403 Forbidden", "l'app la può eliminare chi l'ha creata o un amministratore");
            }
            apps.remove(i);
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        // Dati dell'app (allm.storage nella pagina).
        ("GET", [id, "dati"]) => {
            let Some(apps) = APPS.try_lock() else { return busy() };
            let Some(a) = apps.iter().find(|a| a.id == *id) else { return err("404 Not Found", "app non trovata") };
            let key = query.split('&').any(|p| p.starts_with("chiave=")).then(|| http::query_param(query, "chiave"));
            match key {
                Some(k) => ok(format!("{{\"valore\":{}}}", a.dati.iter().find(|(kk, _)| *kk == k).map_or("null", |(_, v)| v.as_str()))),
                None => ok(format!(
                    "{{\"chiavi\":[{}]}}",
                    a.dati.iter().map(|(k, _)| format!("\"{}\"", json_escape(k))).collect::<Vec<_>>().join(",")
                )),
            }
        }
        ("POST", [id, "dati"]) => {
            let key = field(&j, "chiave");
            if key.is_empty() || key.len() > MAX_KEY {
                return err("400 Bad Request", "chiave vuota o troppo lunga (al massimo 200 caratteri)");
            }
            let value = j.as_ref().and_then(|j| j.get("valore")).filter(|v| !matches!(v, Json::Null)).map(Json::compact);
            let Some(mut apps) = APPS.try_lock() else { return busy() };
            let Some(a) = apps.iter_mut().find(|a| a.id == *id) else { return err("404 Not Found", "app non trovata") };
            a.dati.retain(|(k, _)| *k != key);
            if let Some(v) = value {
                let used: usize = a.dati.iter().map(|(k, v)| k.len() + v.len()).sum();
                if used + key.len() + v.len() > MAX_DATA {
                    return err("413 Payload Too Large", "dati dell'app oltre 1 MiB");
                }
                a.dati.push((key, v));
            }
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        _ => err("404 Not Found", "richiesta delle app non riconosciuta"),
    }
}

/// Il codice di un'app lo cambiano solo chi l'ha creata e gli amministratori (gli altri
/// utenti la usano e ne condividono i dati): `Some` con l'errore se `who` non può.
fn owner_only(id: &str, who: &Who) -> Option<Out> {
    let Some(apps) = APPS.try_lock() else { return Some(busy()) };
    let Some(a) = apps.iter().find(|a| a.id == id) else { return Some(err("404 Not Found", "app non trovata")) };
    if !who.admin && !a.autore.is_empty() && a.autore != who.name {
        return Some(err("403 Forbidden", "l'app la può cambiare chi l'ha creata o un amministratore"));
    }
    None
}

/// Un lavoro del modello si può cominciare?
fn can_start() -> Option<Out> {
    if job_running() {
        return Some(err("409 Conflict", "il modello sta già scrivendo un'app: aspetta che finisca"));
    }
    if !http::MODEL_NAME.try_lock().is_some_and(|m| m.is_some()) {
        return Some(err("409 Conflict", "nessun modello caricato: caricane uno per creare o modificare le app"));
    }
    None
}

fn start(job: AppJob, id: &str, cosa: &'static str, actions: &mut Vec<http::Action>) -> Out {
    let Some(mut g) = JOB.try_lock() else { return busy() };
    *g = Some(JobState { id: String::from(id), cosa, in_corso: true, token: 0, esito: String::new(), esito_en: String::new(), ok: false });
    actions.push(http::Action::App(job));
    Out { code: "202 Accepted", body: String::from("{\"ok\":true}"), headers: String::new() }
}

/// Codice scritto da fuori (nuova app o nuova versione).
fn set_code(id: Option<&str>, nome: &str, descrizione: &str, codice: &str, autore: &str) -> Out {
    if codice.len() > MAX_CODE || !codice.to_ascii_lowercase().contains("<") {
        return err("400 Bad Request", "codice HTML mancante o oltre 512 KiB");
    }
    if nome.chars().count() > MAX_NAME || descrizione.chars().count() > MAX_TEXT {
        return err("400 Bad Request", "nome (al massimo 100 caratteri) o descrizione (4000) troppo lunghi");
    }
    let Some(mut apps) = APPS.try_lock() else { return busy() };
    let now = crate::sysinfo::unix_now();
    match id {
        Some(id) => {
            let Some(a) = apps.iter_mut().find(|a| a.id == id) else { return err("404 Not Found", "app non trovata") };
            a.precedente = Some(core::mem::replace(&mut a.codice, String::from(codice)));
            a.versione += 1;
            a.aggiornata = now;
            a.richieste.push(String::from("(codice scritto a mano)"));
            if !nome.is_empty() {
                a.nome = String::from(nome);
            }
            DIRTY.store(true, Ordering::Release);
            ok(format!("{{\"ok\":true,\"app\":{}}}", meta_json(a)))
        }
        None => {
            if apps.len() >= MAX_APPS {
                return err("409 Conflict", "troppe app (al massimo 100): eliminane qualcuna");
            }
            let nome = if nome.is_empty() { title_of(codice).unwrap_or_else(|| String::from("App")) } else { String::from(nome) };
            let id = unique_id(&apps, &slug(&nome));
            let a = App {
                id,
                nome,
                descrizione: String::from(descrizione),
                autore: String::from(autore),
                creata: now,
                aggiornata: now,
                versione: 1,
                codice: String::from(codice),
                precedente: None,
                richieste: alloc::vec![String::from(descrizione)],
                dati: Vec::new(),
            };
            let out = ok(format!("{{\"ok\":true,\"app\":{}}}", meta_json(&a)));
            apps.push(a);
            DIRTY.store(true, Ordering::Release);
            out
        }
    }
}

// --- Lavori del ciclo principale ---

fn finish(ok: bool, id: &str, esito: String) {
    let mut g = JOB.lock();
    if let Some(j) = g.as_mut() {
        j.in_corso = false;
        j.ok = ok;
        // Gli esiti fissi sono nella tabella di lingua.rs; quello riuscito si compone qui.
        j.esito_en = crate::lingua::en(&esito).unwrap_or_else(|| esito.clone());
        j.esito = esito;
        if !id.is_empty() {
            j.id = String::from(id);
        }
    }
}

/// Creazione o modifica di un'app: il modello scrive tutto il file HTML.
pub fn run(job: AppJob) {
    let (messages, target, cosa) = match &job {
        AppJob::Create { descrizione, .. } => (alloc::vec![Msg::new("system", PROMPT), Msg::new("user", descrizione)], None, "creata"),
        AppJob::Modify { id, richiesta } => {
            let (nome, codice) = match APPS.lock().iter().find(|a| a.id == *id) {
                Some(a) => (a.nome.clone(), a.codice.clone()),
                None => return finish(false, id, String::from("app non trovata")),
            };
            let text = format!(
                "Ecco il codice attuale dell'app «{}»:\n\n```html\n{}\n```\n\nModifica richiesta: {}\n\nRiscrivi tutto il file con la modifica, mantenendo il resto com'è.",
                nome, codice, richiesta
            );
            (alloc::vec![Msg::new("system", PROMPT), Msg::new("user", &text)], Some(id.clone()), "modificata")
        }
    };
    crate::kprintln!("\n\x1b[96m[app: il modello scrive l'app ({})]\x1b[0m", if target.is_some() { "modifica" } else { "creazione" });
    let t0 = crate::arch::cpu::rdtsc();
    let mut tokens = 0usize;
    let res = crate::ai::chat(&messages, &[], &[], Effort::Off, MAX_TOKENS, 0.3, 0.95, |_, _| {
        tokens += 1;
        if let Some(mut g) = JOB.try_lock() {
            if let Some(j) = g.as_mut() {
                j.token = tokens;
            }
        }
        true
    });
    let secs = crate::arch::cpu::elapsed_us(t0) / 1_000_000;
    let r = match res {
        Ok(r) => r,
        Err(e) => return finish(false, "", format!("il modello non ha risposto: {}", e)),
    };
    let Some(code) = extract_html(&r.text) else {
        let why = if r.finish == "length" { "risposta troppo lunga, interrotta: chiedi un'app più semplice" } else { "il modello non ha scritto una pagina HTML" };
        return finish(false, "", String::from(why));
    };
    if code.len() > MAX_CODE {
        return finish(false, "", String::from("app oltre 512 KiB"));
    }
    let now = crate::sysinfo::unix_now();
    let mut apps = APPS.lock();
    let (id, nome) = match job {
        AppJob::Create { descrizione, nome, autore } => {
            if apps.len() >= MAX_APPS {
                drop(apps);
                return finish(false, "", String::from("troppe app (al massimo 100): eliminane qualcuna"));
            }
            let nome = if nome.is_empty() { title_of(&code).unwrap_or_else(|| descrizione.chars().take(40).collect()) } else { nome };
            let id = unique_id(&apps, &slug(&nome));
            apps.push(App {
                id: id.clone(),
                nome: nome.clone(),
                descrizione: descrizione.clone(),
                autore,
                creata: now,
                aggiornata: now,
                versione: 1,
                codice: code,
                precedente: None,
                richieste: alloc::vec![descrizione],
                dati: Vec::new(),
            });
            (id, nome)
        }
        AppJob::Modify { id, richiesta } => match apps.iter_mut().find(|a| a.id == id) {
            Some(a) => {
                a.precedente = Some(core::mem::replace(&mut a.codice, code));
                a.versione += 1;
                a.aggiornata = now;
                a.richieste.push(richiesta);
                (id, a.nome.clone())
            }
            None => {
                drop(apps);
                return finish(false, &id, String::from("app eliminata nel frattempo"));
            }
        },
    };
    drop(apps);
    DIRTY.store(true, Ordering::Release);
    crate::kprintln!("\n\x1b[90m[app «{}» {}: {} token in {} s]\x1b[0m", nome, cosa, tokens, secs);
    finish(true, &id, format!("app «{}» {} ({} token in {} s)", nome, cosa, tokens, secs));
    if let Some(j) = JOB.lock().as_mut() {
        j.esito_en = format!("app “{}” {} ({} tokens in {} s)", nome, if cosa == "creata" { "created" } else { "changed" }, tokens, secs);
    }
}

