//! Programmi che girano nel sistema (fase 8): attività scritte dal modello in WebAssembly
//! (formato testuale WAT, tradotto da `allm_llm::wat`) ed eseguite da `wasmi` senza browser,
//! a mano, ogni N minuti o ogni giorno a un'ora (UTC). Vedono solo il modulo `allm`
//! (`allm_llm::programma`): domande al modello caricato, dati propri, registro, risultato.
//!
//! Tutti i programmi stanno in un file dell'archivio dell'SSD (`impostazioni/programmi`);
//! senza SSD restano in memoria fino al riavvio. Il gestore HTTP usa solo `try_lock`;
//! scrittura (il modello) ed esecuzione sono lavori del ciclo principale (`run_job`, `tick`).

use crate::accessi::{Out, Who};
use crate::json::{self, Json};
use crate::net::http::{self, json_escape};
use alloc::boxed::Box;
use alloc::{format, string::String, vec, vec::Vec};
use allm_llm::programma::{self, Host};
use allm_llm::strumenti::{Effort, Msg};
use core::sync::atomic::{AtomicBool, Ordering};
use spin::Mutex;

const ARCHIVE_NAME: &str = "impostazioni/programmi";
const MAX_PROGRAMS: usize = 100;
const MAX_SOURCE: usize = 128 << 10;
const MAX_DATA: usize = 1 << 20;
const MAX_NAME: usize = 100;
const MAX_TEXT: usize = 4000;
/// Unità di calcolo per un'esecuzione (circa un'istruzione ciascuna: ~1 s di interprete).
const FUEL: u64 = 300_000_000;
/// Token al massimo per un programma scritto dal modello e per una risposta di `chat`.
const MAX_TOKENS: usize = 6000;
const CHAT_TOKENS: usize = 2048;
/// Tentativi del modello quando il codice non si assembla (con l'errore).
const ATTEMPTS: usize = 3;
/// Registro e risultato tenuti per la pagina.
const MAX_SHOWN: usize = 16 << 10;

#[derive(Clone, Copy, PartialEq)]
pub enum Piano {
    Manuale,
    /// Ogni N minuti.
    Ogni(u32),
    /// Ogni giorno, a questi minuti dalla mezzanotte UTC.
    Giorno(u32),
}

#[derive(Clone)]
pub struct Esecuzione {
    quando: u64,
    ms: u64,
    ok: bool,
    risultato: String,
    registro: String,
    errore: String,
    domande: u32,
    carburante: u64,
}

pub struct Programma {
    id: String,
    nome: String,
    descrizione: String,
    autore: String,
    creato: u64,
    aggiornato: u64,
    versione: u32,
    sorgente: String,
    piano: Piano,
    attivo: bool,
    dati: Vec<(String, Vec<u8>)>,
    ultimo: Option<Esecuzione>,
    /// Prossima esecuzione (secondi Unix; 0 = solo a mano).
    prossimo: u64,
}

static PROGRAMS: Mutex<Vec<Programma>> = Mutex::new(Vec::new());
static DIRTY: AtomicBool = AtomicBool::new(false);

/// Lavori del ciclo principale.
pub enum Job {
    Create { descrizione: String, nome: String, autore: String, piano: Piano },
    Modify { id: String, richiesta: String },
    Run { id: String },
}

struct JobState {
    id: String,
    cosa: &'static str,
    in_corso: bool,
    token: usize,
    tentativo: usize,
    esito: String,
    esito_en: String,
    ok: bool,
}

static JOB: Mutex<Option<JobState>> = Mutex::new(None);

// --- Pianificazione ---

fn next_run(p: Piano, after: u64) -> u64 {
    match p {
        Piano::Manuale => 0,
        Piano::Ogni(m) => after + m.max(1) as u64 * 60,
        Piano::Giorno(min) => {
            let t = after - after % 86_400 + (min % 1440) as u64 * 60;
            if t > after { t } else { t + 86_400 }
        }
    }
}

fn piano_json(p: Piano) -> String {
    match p {
        Piano::Manuale => String::from("{\"tipo\":\"manuale\"}"),
        Piano::Ogni(m) => format!("{{\"tipo\":\"ogni\",\"minuti\":{}}}", m),
        Piano::Giorno(m) => format!("{{\"tipo\":\"giorno\",\"minuti\":{}}}", m),
    }
}

fn piano_from(j: Option<&Json>) -> Result<Piano, String> {
    let Some(j) = j else { return Ok(Piano::Manuale) };
    let m = j.get("minuti").and_then(Json::as_f64).unwrap_or(-1.0);
    match j.get("tipo").and_then(Json::as_str).unwrap_or("manuale") {
        "manuale" => Ok(Piano::Manuale),
        "ogni" if (1.0..=10_080.0).contains(&m) => Ok(Piano::Ogni(m as u32)),
        "giorno" if (0.0..1440.0).contains(&m) => Ok(Piano::Giorno(m as u32)),
        _ => Err(String::from("pianificazione non valida")),
    }
}

// --- Archivio ---

fn obj(fields: Vec<(&str, Json)>) -> Json {
    Json::Obj(fields.into_iter().map(|(k, v)| (String::from(k), v)).collect())
}

fn s(v: &str) -> Json {
    Json::Str(String::from(v))
}

fn num(v: u64) -> Json {
    Json::Num(v as f64)
}

fn to_json(list: &[Programma]) -> String {
    let items: Vec<Json> = list
        .iter()
        .map(|p| {
            let mut f = vec![
                ("id", s(&p.id)),
                ("nome", s(&p.nome)),
                ("descrizione", s(&p.descrizione)),
                ("autore", s(&p.autore)),
                ("creato", num(p.creato)),
                ("aggiornato", num(p.aggiornato)),
                ("versione", num(p.versione as u64)),
                ("sorgente", s(&p.sorgente)),
                ("piano", json::parse(&piano_json(p.piano)).unwrap_or(Json::Null)),
                ("attivo", Json::Bool(p.attivo)),
                ("dati", Json::Obj(p.dati.iter().map(|(k, v)| (k.clone(), s(&crate::net::certificati::base64(v)))).collect())),
            ];
            if let Some(e) = &p.ultimo {
                f.push((
                    "ultimo",
                    obj(vec![
                        ("quando", num(e.quando)),
                        ("ms", num(e.ms)),
                        ("ok", Json::Bool(e.ok)),
                        ("risultato", s(&e.risultato)),
                        ("registro", s(&e.registro)),
                        ("errore", s(&e.errore)),
                        ("domande", num(e.domande as u64)),
                        ("carburante", num(e.carburante)),
                    ]),
                ));
            }
            obj(f)
        })
        .collect();
    obj(vec![("versione", Json::Num(1.0)), ("programmi", Json::Arr(items))]).compact()
}

fn from_json(text: &str) -> Result<Vec<Programma>, String> {
    let j = json::parse(text)?;
    let st = |a: &Json, k: &str| String::from(a.get(k).and_then(Json::as_str).unwrap_or(""));
    let n = |a: &Json, k: &str| a.get(k).and_then(Json::as_f64).unwrap_or(0.0) as u64;
    let now = crate::sysinfo::unix_now();
    Ok(j.get("programmi")
        .and_then(Json::as_arr)
        .unwrap_or(&[])
        .iter()
        .map(|a| {
            let piano = piano_from(a.get("piano")).unwrap_or(Piano::Manuale);
            let attivo = a.get("attivo").and_then(Json::as_bool).unwrap_or(true);
            Programma {
                id: st(a, "id"),
                nome: st(a, "nome"),
                descrizione: st(a, "descrizione"),
                autore: st(a, "autore"),
                creato: n(a, "creato"),
                aggiornato: n(a, "aggiornato"),
                versione: n(a, "versione") as u32,
                sorgente: st(a, "sorgente"),
                piano,
                attivo,
                dati: a
                    .get("dati")
                    .and_then(Json::as_obj)
                    .unwrap_or(&[])
                    .iter()
                    .filter_map(|(k, v)| Some((k.clone(), allm_llm::immagine::base64(v.as_str()?).ok()?)))
                    .collect(),
                ultimo: a.get("ultimo").map(|e| Esecuzione {
                    quando: n(e, "quando"),
                    ms: n(e, "ms"),
                    ok: e.get("ok").and_then(Json::as_bool).unwrap_or(false),
                    risultato: st(e, "risultato"),
                    registro: st(e, "registro"),
                    errore: st(e, "errore"),
                    domande: n(e, "domande") as u32,
                    carburante: n(e, "carburante"),
                }),
                // Dopo un riavvio si riparte dalla prossima scadenza futura.
                prossimo: if attivo { next_run(piano, now) } else { 0 },
            }
        })
        .filter(|p| !p.id.is_empty())
        .collect())
}

/// All'avvio: i programmi dall'archivio dell'SSD.
pub fn init() {
    let Some(f) = crate::disco::archive_files(ARCHIVE_NAME).into_iter().find(|f| f.name == ARCHIVE_NAME) else { return };
    let text = match crate::disco::archive_load(&f) {
        Ok((p, l)) => {
            let t = String::from_utf8_lossy(unsafe { core::slice::from_raw_parts(p as *const u8, f.len as usize) }).into_owned();
            crate::phys::free(p, l);
            t
        }
        Err(e) => {
            crate::warn!("Programmi: archivio non leggibile ({})", e);
            return;
        }
    };
    match from_json(&text) {
        Ok(list) => {
            if !list.is_empty() {
                crate::info!("Programmi che girano nel sistema: {} ({} KiB)", list.len(), text.len() >> 10);
            }
            *PROGRAMS.lock() = list;
        }
        Err(e) => crate::warn!("Programmi: archivio non valido ({})", e),
    }
}

/// Dal ciclo principale, una volta al secondo: salva i cambiamenti ed esegue i programmi in
/// scadenza (uno per giro).
pub fn tick() {
    if DIRTY.swap(false, Ordering::AcqRel) && crate::disco::has_system() {
        let text = to_json(&PROGRAMS.lock());
        if let Err(e) = crate::disco::archive_store(ARCHIVE_NAME, text.as_bytes()) {
            crate::warn!("Programmi: non salvati sull'SSD: {}", e);
            DIRTY.store(true, Ordering::Release);
        }
    }
    let now = crate::sysinfo::unix_now();
    let due = PROGRAMS.lock().iter().find(|p| p.attivo && p.prossimo != 0 && p.prossimo <= now).map(|p| p.id.clone());
    if let Some(id) = due {
        execute(&id);
    }
}

// --- Esecuzione ---

/// Servizi del sistema per un programma: modello vero, dati del programma, ora.
struct KHost {
    dati: Vec<(String, Vec<u8>)>,
}

impl Host for KHost {
    fn as_any(&mut self) -> &mut dyn core::any::Any {
        self
    }
    fn now(&mut self) -> i64 {
        crate::sysinfo::unix_now() as i64
    }
    fn chat(&mut self, prompt: &str) -> Result<String, String> {
        let msgs = [Msg::new("user", prompt)];
        crate::ai::chat(&msgs, &[], &[], Effort::Off, CHAT_TOKENS, 0.7, 0.95, |_, _| true).map(|r| r.text)
    }
    fn get(&mut self, key: &str) -> Option<Vec<u8>> {
        self.dati.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }
    fn set(&mut self, key: &str, value: &[u8]) -> Result<(), String> {
        let used: usize = self.dati.iter().filter(|(k, _)| k != key).map(|(k, v)| k.len() + v.len()).sum();
        if used + key.len() + value.len() > MAX_DATA {
            return Err(String::from("dati del programma oltre 1 MiB"));
        }
        match self.dati.iter_mut().find(|(k, _)| k == key) {
            Some(e) => e.1 = value.to_vec(),
            None => self.dati.push((String::from(key), value.to_vec())),
        }
        Ok(())
    }
}

/// Testo tagliato per la pagina (senza spezzare un carattere).
fn trimmed(t: &str) -> String {
    if t.len() <= MAX_SHOWN {
        return String::from(t);
    }
    let mut n = MAX_SHOWN;
    while !t.is_char_boundary(n) {
        n -= 1;
    }
    format!("{}…", &t[..n])
}

/// Esegue subito il programma `id` (dal ciclo principale).
fn execute(id: &str) {
    let (src, dati, nome, piano) = {
        let list = PROGRAMS.lock();
        let Some(p) = list.iter().find(|p| p.id == id) else { return };
        (p.sorgente.clone(), p.dati.clone(), p.nome.clone(), p.piano)
    };
    let t0 = crate::arch::cpu::rdtsc();
    let now = crate::sysinfo::unix_now();
    let (e, dati) = match programma::build(&src) {
        Err(err) => (
            Esecuzione { quando: now, ms: 0, ok: false, risultato: String::new(), registro: String::new(), errore: err, domande: 0, carburante: 0 },
            dati,
        ),
        Ok(wasm) => {
            let (out, mut host) = programma::run(&wasm, Box::new(KHost { dati }), FUEL);
            // I dati (forse cambiati dal programma) tornano al programma.
            let dati = host.as_any().downcast_mut::<KHost>().map(|h| core::mem::take(&mut h.dati)).unwrap_or_default();
            (
                Esecuzione {
                    quando: now,
                    ms: crate::arch::cpu::elapsed_us(t0) / 1000,
                    ok: out.error.is_none(),
                    risultato: trimmed(out.result.as_deref().unwrap_or("")),
                    registro: trimmed(&out.log),
                    errore: out.error.unwrap_or_default(),
                    domande: out.chats,
                    carburante: out.fuel_used,
                },
                dati,
            )
        }
    };
    crate::kprintln!(
        "\n\x1b[90m[programma «{}»: {} in {} ms, {} domande al modello{}]\x1b[0m",
        nome,
        if e.ok { "eseguito" } else { "errore" },
        e.ms,
        e.domande,
        if e.ok { String::new() } else { format!(": {}", e.errore) }
    );
    let mut list = PROGRAMS.lock();
    if let Some(p) = list.iter_mut().find(|p| p.id == id) {
        p.dati = dati;
        p.ultimo = Some(e);
        p.prossimo = if p.attivo { next_run(piano, now) } else { 0 };
        DIRTY.store(true, Ordering::Release);
    }
}

// --- Il modello scrive i programmi ---

fn finish(ok: bool, id: &str, esito: String) {
    let mut g = JOB.lock();
    if let Some(j) = g.as_mut() {
        j.in_corso = false;
        j.ok = ok;
        j.esito_en = crate::lingua::en(&esito).unwrap_or_else(|| esito.clone());
        j.esito = esito;
        if !id.is_empty() {
            j.id = String::from(id);
        }
    }
}

/// Lavoro del ciclo principale (`Action::Programma`).
pub fn run_job(job: Job) {
    if let Job::Run { id } = &job {
        execute(id);
        return;
    }
    let (mut messages, target) = match &job {
        Job::Create { descrizione, .. } => (vec![Msg::new("system", programma::PROMPT), Msg::new("user", descrizione)], None),
        Job::Modify { id, richiesta } => {
            let Some((nome, src)) = PROGRAMS.lock().iter().find(|p| p.id == *id).map(|p| (p.nome.clone(), p.sorgente.clone())) else {
                return finish(false, id, String::from("programma non trovato"));
            };
            let text = format!(
                "This is the current program \"{}\":\n```wat\n{}\n```\nChange requested: {}\nWrite the whole program again with the change, keeping the rest as it is.",
                nome, src, richiesta
            );
            (vec![Msg::new("system", programma::PROMPT), Msg::new("user", &text)], Some(id.clone()))
        }
        Job::Run { .. } => unreachable!(),
    };
    crate::kprintln!("\n\x1b[96m[programmi: il modello scrive un programma ({})]\x1b[0m", if target.is_some() { "modifica" } else { "creazione" });
    let t0 = crate::arch::cpu::rdtsc();
    let mut tokens = 0usize;
    let mut last_err = String::new();
    for attempt in 1..=ATTEMPTS {
        if let Some(mut g) = JOB.try_lock() {
            if let Some(j) = g.as_mut() {
                j.tentativo = attempt;
            }
        }
        let res = crate::ai::chat(&messages, &[], &[], Effort::Off, MAX_TOKENS, 0.2, 0.95, |_, _| {
            tokens += 1;
            if let Some(mut g) = JOB.try_lock() {
                if let Some(j) = g.as_mut() {
                    j.token = tokens;
                }
            }
            true
        });
        let r = match res {
            Ok(r) => r,
            Err(e) => return finish(false, "", format!("il modello non ha risposto: {}", e)),
        };
        let Some(code) = programma::extract_code(&r.text) else {
            last_err = String::from("il modello non ha scritto codice WAT");
            messages.push(Msg::new("assistant", &r.text));
            messages.push(Msg::new("user", "Answer with the program code in a ```wat block."));
            continue;
        };
        if code.len() > MAX_SOURCE {
            return finish(false, "", String::from("programma oltre 128 KiB"));
        }
        match programma::build(&code) {
            Ok(_) => {
                let secs = crate::arch::cpu::elapsed_us(t0) / 1_000_000;
                let id = save_generated(&job, code);
                let Some(id) = id else { return };
                let cosa = if target.is_some() { "modificato" } else { "creato" };
                let nome = PROGRAMS.lock().iter().find(|p| p.id == id).map(|p| p.nome.clone()).unwrap_or_default();
                crate::kprintln!("\n\x1b[90m[programma «{}» {}: {} token in {} s, tentativo {}]\x1b[0m", nome, cosa, tokens, secs, attempt);
                finish(true, &id, format!("programma «{}» {} ({} token in {} s, tentativo {})", nome, cosa, tokens, secs, attempt));
                if let Some(j) = JOB.lock().as_mut() {
                    j.esito_en = format!(
                        "program “{}” {} ({} tokens in {} s, attempt {})",
                        nome,
                        if target.is_some() { "changed" } else { "created" },
                        tokens,
                        secs,
                        attempt
                    );
                }
                // Prima esecuzione subito: il risultato si vede nella pagina.
                execute(&id);
                return;
            }
            Err(e) => {
                crate::kprintln!("\n\x1b[90m[programmi: tentativo {}: {}]\x1b[0m", attempt, e);
                last_err = e.clone();
                messages.push(Msg::new("assistant", &r.text));
                messages.push(Msg::new(
                    "user",
                    &format!("The WAT assembler reported an error: {}\nFix it and write the whole program again in a ```wat block.", e),
                ));
            }
        }
    }
    finish(false, "", format!("il codice del modello non si assembla dopo {} tentativi: {}", ATTEMPTS, last_err));
}

/// Salva il programma scritto dal modello: nuovo o nuova versione. Restituisce l'id.
fn save_generated(job: &Job, code: String) -> Option<String> {
    let now = crate::sysinfo::unix_now();
    let mut list = PROGRAMS.lock();
    let id = match job {
        Job::Create { descrizione, nome, autore, piano } => {
            if list.len() >= MAX_PROGRAMS {
                drop(list);
                finish(false, "", String::from("troppi programmi (al massimo 100): eliminane qualcuno"));
                return None;
            }
            let nome = if nome.is_empty() { programma::name_of(&code).unwrap_or_else(|| descrizione.chars().take(40).collect()) } else { nome.clone() };
            let id = unique_id(&list, &slug(&nome));
            list.push(Programma {
                id: id.clone(),
                nome,
                descrizione: descrizione.clone(),
                autore: autore.clone(),
                creato: now,
                aggiornato: now,
                versione: 1,
                sorgente: code,
                piano: *piano,
                attivo: true,
                dati: Vec::new(),
                ultimo: None,
                prossimo: next_run(*piano, now),
            });
            id
        }
        Job::Modify { id, .. } => {
            let Some(p) = list.iter_mut().find(|p| p.id == *id) else {
                drop(list);
                finish(false, id, String::from("programma eliminato nel frattempo"));
                return None;
            };
            p.sorgente = code;
            p.versione += 1;
            p.aggiornato = now;
            id.clone()
        }
        Job::Run { .. } => return None,
    };
    DIRTY.store(true, Ordering::Release);
    Some(id)
}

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
    if out.is_empty() { String::from("programma") } else { out }
}

fn unique_id(list: &[Programma], base: &str) -> String {
    let mut id = String::from(base);
    let mut k = 2;
    while list.iter().any(|p| p.id == id) {
        id = format!("{}-{}", base, k);
        k += 1;
    }
    id
}

// --- Richieste HTTP ---

fn ok(body: String) -> Out {
    Out { code: "200 OK", body, headers: String::new() }
}

fn err(code: &'static str, msg: &str) -> Out {
    Out { code, body: crate::lingua::error_json(msg), headers: String::new() }
}

fn busy() -> Out {
    err("503 Service Unavailable", "occupato, riprova")
}

fn accepted() -> Out {
    Out { code: "202 Accepted", body: String::from("{\"ok\":true}"), headers: String::new() }
}

fn meta_json(p: &Programma) -> String {
    let dati: usize = p.dati.iter().map(|(k, v)| k.len() + v.len()).sum();
    let ultimo = match &p.ultimo {
        Some(e) => format!(
            "{{\"quando\":{},\"ms\":{},\"ok\":{},\"risultato\":\"{}\",\"errore\":\"{}\",\"errore_en\":\"{}\",\"domande\":{},\"carburante\":{}}}",
            e.quando,
            e.ms,
            e.ok,
            json_escape(&e.risultato),
            json_escape(&e.errore),
            json_escape(&crate::lingua::en(&e.errore).unwrap_or_else(|| e.errore.clone())),
            e.domande,
            e.carburante
        ),
        None => String::from("null"),
    };
    format!(
        "{{\"id\":\"{}\",\"nome\":\"{}\",\"descrizione\":\"{}\",\"autore\":\"{}\",\"creato\":{},\"aggiornato\":{},\"versione\":{},\
         \"attivo\":{},\"piano\":{},\"prossimo\":{},\"dati_byte\":{},\"ultimo\":{}}}",
        json_escape(&p.id),
        json_escape(&p.nome),
        json_escape(&p.descrizione),
        json_escape(&p.autore),
        p.creato,
        p.aggiornato,
        p.versione,
        p.attivo,
        piano_json(p.piano),
        p.prossimo,
        dati,
        ultimo
    )
}

fn job_json() -> String {
    match JOB.try_lock().as_deref() {
        Some(Some(j)) => format!(
            "{{\"id\":\"{}\",\"cosa\":\"{}\",\"in_corso\":{},\"token\":{},\"tentativo\":{},\"ok\":{},\"esito\":\"{}\",\"esito_en\":\"{}\"}}",
            json_escape(&j.id),
            j.cosa,
            j.in_corso,
            j.token,
            j.tentativo,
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

fn field(j: &Option<Json>, k: &str) -> String {
    String::from(j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_str).unwrap_or("").trim())
}

fn owner_only(id: &str, who: &Who) -> Option<Out> {
    let Some(list) = PROGRAMS.try_lock() else { return Some(busy()) };
    let Some(p) = list.iter().find(|p| p.id == id) else { return Some(err("404 Not Found", "programma non trovato")) };
    if !who.admin && !p.autore.is_empty() && p.autore != who.name {
        return Some(err("403 Forbidden", "il programma lo può cambiare chi l'ha creato o un amministratore"));
    }
    None
}

fn can_write() -> Option<Out> {
    if job_running() {
        return Some(err("409 Conflict", "il modello sta già scrivendo un programma: aspetta che finisca"));
    }
    if !http::MODEL_NAME.try_lock().is_some_and(|m| m.is_some()) {
        return Some(err("409 Conflict", "nessun modello caricato: caricane uno per creare o modificare i programmi"));
    }
    None
}

fn start(job: Job, id: &str, cosa: &'static str, actions: &mut Vec<http::Action>) -> Out {
    let Some(mut g) = JOB.try_lock() else { return busy() };
    *g = Some(JobState { id: String::from(id), cosa, in_corso: true, token: 0, tentativo: 0, esito: String::new(), esito_en: String::new(), ok: false });
    actions.push(http::Action::Programma(job));
    accepted()
}

/// /api/programmi...: elenco, dettaglio, creazione (dal modello o dal codice), modifica,
/// impostazioni, esecuzione, eliminazione.
pub fn api(who: &Who, method: &str, path: &str, body: &[u8], actions: &mut Vec<http::Action>) -> Out {
    let j = json::parse(core::str::from_utf8(body).unwrap_or("")).ok();
    let rest = path.strip_prefix("/api/programmi").unwrap_or("");
    let parts: Vec<&str> = rest.split('/').filter(|p| !p.is_empty()).collect();
    match (method, parts.as_slice()) {
        ("GET", []) => {
            let Some(list) = PROGRAMS.try_lock() else { return busy() };
            let items: Vec<String> = list.iter().map(meta_json).collect();
            ok(format!(
                "{{\"programmi\":[{}],\"lavoro\":{},\"modello\":{},\"ssd\":{},\"ora\":{}}}",
                items.join(","),
                job_json(),
                http::MODEL_NAME.try_lock().is_some_and(|m| m.is_some()),
                crate::disco::has_system(),
                crate::sysinfo::unix_now()
            ))
        }
        ("GET", [id]) => {
            let Some(list) = PROGRAMS.try_lock() else { return busy() };
            let Some(p) = list.iter().find(|p| p.id == *id) else { return err("404 Not Found", "programma non trovato") };
            ok(format!(
                "{{\"programma\":{},\"sorgente\":\"{}\",\"registro\":\"{}\"}}",
                meta_json(p),
                json_escape(&p.sorgente),
                json_escape(p.ultimo.as_ref().map(|e| e.registro.as_str()).unwrap_or(""))
            ))
        }
        // Il modello scrive un programma nuovo dalla descrizione.
        ("POST", []) => {
            let descrizione = field(&j, "descrizione");
            let nome = field(&j, "nome");
            if descrizione.is_empty() || descrizione.chars().count() > MAX_TEXT || nome.chars().count() > MAX_NAME {
                return err("400 Bad Request", "descrivi il programma da creare (al massimo 4000 caratteri, nome al massimo 100)");
            }
            let piano = match piano_from(j.as_ref().and_then(|j| j.get("piano"))) {
                Ok(p) => p,
                Err(e) => return err("400 Bad Request", &e),
            };
            if let Some(o) = can_write() {
                return o;
            }
            start(Job::Create { descrizione, nome, autore: who.name.clone(), piano }, "", "creazione", actions)
        }
        // Programma scritto da fuori (per esempio da un agente sul PC): nome, sorgente, piano.
        ("POST", ["codice"]) => {
            let sorgente = field(&j, "sorgente");
            if sorgente.is_empty() || sorgente.len() > MAX_SOURCE {
                return err("400 Bad Request", "sorgente mancante o oltre 128 KiB");
            }
            if let Err(e) = programma::build(&sorgente) {
                return err("400 Bad Request", &e);
            }
            let piano = match piano_from(j.as_ref().and_then(|j| j.get("piano"))) {
                Ok(p) => p,
                Err(e) => return err("400 Bad Request", &e),
            };
            let nome = Some(field(&j, "nome")).filter(|n| !n.is_empty()).or_else(|| programma::name_of(&sorgente)).unwrap_or_else(|| String::from("programma"));
            let descrizione = field(&j, "descrizione");
            if nome.chars().count() > MAX_NAME || descrizione.chars().count() > MAX_TEXT {
                return err("400 Bad Request", "descrivi il programma da creare (al massimo 4000 caratteri, nome al massimo 100)");
            }
            let Some(mut list) = PROGRAMS.try_lock() else { return busy() };
            if list.len() >= MAX_PROGRAMS {
                return err("409 Conflict", "troppi programmi (al massimo 100): eliminane qualcuno");
            }
            let now = crate::sysinfo::unix_now();
            let id = unique_id(&list, &slug(&nome));
            list.push(Programma {
                id: id.clone(),
                nome,
                descrizione,
                autore: who.name.clone(),
                creato: now,
                aggiornato: now,
                versione: 1,
                sorgente,
                piano,
                attivo: true,
                dati: Vec::new(),
                ultimo: None,
                prossimo: next_run(piano, now),
            });
            DIRTY.store(true, Ordering::Release);
            ok(format!("{{\"ok\":true,\"id\":\"{}\"}}", json_escape(&id)))
        }
        ("POST", [id, "esegui"]) => {
            if PROGRAMS.try_lock().is_some_and(|l| !l.iter().any(|p| p.id == *id)) {
                return err("404 Not Found", "programma non trovato");
            }
            actions.push(http::Action::Programma(Job::Run { id: String::from(*id) }));
            accepted()
        }
        ("POST", [id, "modifica"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            let richiesta = field(&j, "richiesta");
            if richiesta.is_empty() || richiesta.chars().count() > MAX_TEXT {
                return err("400 Bad Request", "scrivi la modifica da fare (al massimo 4000 caratteri)");
            }
            if let Some(o) = can_write() {
                return o;
            }
            start(Job::Modify { id: String::from(*id), richiesta }, id, "modifica", actions)
        }
        ("POST", [id, "codice"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            let sorgente = field(&j, "sorgente");
            if sorgente.is_empty() || sorgente.len() > MAX_SOURCE {
                return err("400 Bad Request", "sorgente mancante o oltre 128 KiB");
            }
            if let Err(e) = programma::build(&sorgente) {
                return err("400 Bad Request", &e);
            }
            let Some(mut list) = PROGRAMS.try_lock() else { return busy() };
            let Some(p) = list.iter_mut().find(|p| p.id == *id) else { return err("404 Not Found", "programma non trovato") };
            p.sorgente = sorgente;
            p.versione += 1;
            p.aggiornato = crate::sysinfo::unix_now();
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", [id, "impostazioni"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            let piano = match j.as_ref().and_then(|j| j.get("piano")) {
                Some(pj) => match piano_from(Some(pj)) {
                    Ok(p) => Some(p),
                    Err(e) => return err("400 Bad Request", &e),
                },
                None => None,
            };
            let attivo = j.as_ref().and_then(|j| j.get("attivo")).and_then(Json::as_bool);
            let nome = field(&j, "nome");
            if nome.chars().count() > MAX_NAME {
                return err("400 Bad Request", "nome troppo lungo (al massimo 100 caratteri)");
            }
            let Some(mut list) = PROGRAMS.try_lock() else { return busy() };
            let Some(p) = list.iter_mut().find(|p| p.id == *id) else { return err("404 Not Found", "programma non trovato") };
            if let Some(pi) = piano {
                p.piano = pi;
            }
            if let Some(a) = attivo {
                p.attivo = a;
            }
            if !nome.is_empty() {
                p.nome = nome;
            }
            p.prossimo = if p.attivo { next_run(p.piano, crate::sysinfo::unix_now()) } else { 0 };
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        ("POST", [id, "elimina"]) => {
            if let Some(o) = owner_only(id, who) {
                return o;
            }
            let Some(mut list) = PROGRAMS.try_lock() else { return busy() };
            list.retain(|p| p.id != *id);
            DIRTY.store(true, Ordering::Release);
            ok(String::from("{\"ok\":true}"))
        }
        _ => err("404 Not Found", "richiesta dei programmi non riconosciuta"),
    }
}
