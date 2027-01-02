//! Testi del kernel anche in inglese, per la pagina web in inglese.
//!
//! I campi JSON restano in italiano (i client che li leggono non cambiano); quando un
//! messaggio è in questa tabella le risposte hanno anche lo stesso campo con il suffisso
//! `_en` ("errore_en", "message_en"), che la pagina usa se è in inglese. Un messaggio nuovo
//! che la pagina mostra va aggiunto qui (altrimenti resta in italiano anche nella pagina
//! inglese).

use alloc::{format, string::String};

/// Il messaggio `it` in inglese, se noto.
pub fn en(it: &str) -> Option<String> {
    let s = match it {
        // Accesso e account.
        "occupato, riprova" => "busy, try again",
        "secondi non validi (da 0 a 86400)" => "invalid seconds (from 0 to 86400)",
        "troppi tentativi sbagliati: riprova fra qualche minuto" => "too many wrong attempts: try again in a few minutes",
        "nome utente o password sbagliati" => "wrong username or password",
        "l'accesso è già configurato" => "access is already configured",
        "nessun codice attivo" => "no active code",
        "codice sbagliato per 5 volte: sullo schermo del PC ce n'è uno nuovo" => "wrong code 5 times: there is a new one on the PC's screen",
        "codice sbagliato: è quello sullo schermo del PC" => "wrong code: use the one on the PC's screen",
        "accesso non ancora configurato: crea prima l'amministratore" => "access not configured yet: create the administrator first",
        "password attuale sbagliata" => "wrong current password",
        "account non trovato" => "account not found",
        "dai un nome alla chiave (per esempio il PC su cui la usi)" => "give the key a name (for example the PC you use it on)",
        "troppe chiavi: eliminane qualcuna" => "too many keys: delete some",
        "chiave non trovata" => "key not found",
        "chiave già registrata" => "key already registered",
        "richiesta sconosciuta" => "unknown request",
        "esiste già un account con questo nome utente" => "an account with this username already exists",
        "deve restare almeno un amministratore attivo" => "at least one active administrator must remain",
        "serve un nome per la chiave" => "the key needs a name",
        "accesso non ancora configurato: non serve una chiave" => "access not configured yet: no key is needed",
        "nessun amministratore" => "no administrator",
        "serve il nome: lettere, spazi, apostrofi e trattini, al massimo 64" => "first name required: letters, spaces, apostrophes and hyphens, at most 64",
        "serve il cognome: lettere, spazi, apostrofi e trattini, al massimo 64" => "last name required: letters, spaces, apostrophes and hyphens, at most 64",
        "nome utente non valido: lettere senza accenti, cifre, punto, trattino e trattino basso, al massimo 32" => {
            "invalid username: unaccented letters, digits, dot, hyphen and underscore, at most 32"
        }
        "chiave non valida: serve il contenuto di ~/.ollama/id_ed25519.pub" => "invalid key: paste the contents of ~/.ollama/id_ed25519.pub",
        "chiave non valida: base64 sbagliato" => "invalid key: bad base64",
        "serve una chiave ed25519 (il file ~/.ollama/id_ed25519.pub)" => "an ed25519 key is needed (the file ~/.ollama/id_ed25519.pub)",
        "la password deve avere almeno 8 caratteri" => "the password must have at least 8 characters",
        "password troppo lunga" => "password too long",
        "accesso richiesto" => "sign-in required",
        // App.
        "descrivi l'app da creare (al massimo 4000 caratteri, nome al massimo 100)" => "describe the app to create (at most 4000 characters, name at most 100)",
        "app non trovata" => "app not found",
        "scrivi la modifica da fare (al massimo 4000 caratteri)" => "write the change to make (at most 4000 characters)",
        "niente da annullare" => "nothing to undo",
        "l'app la può eliminare chi l'ha creata o un amministratore" => "only the app's creator or an administrator can delete it",
        "chiave vuota o troppo lunga (al massimo 200 caratteri)" => "empty or too long key (at most 200 characters)",
        "dati dell'app oltre 1 MiB" => "app data over 1 MiB",
        "richiesta delle app non riconosciuta" => "unrecognized app request",
        "l'app la può cambiare chi l'ha creata o un amministratore" => "only the app's creator or an administrator can change it",
        "il modello sta già scrivendo un'app: aspetta che finisca" => "the model is already writing an app: wait until it finishes",
        "nessun modello caricato: caricane uno per creare o modificare le app" => "no model loaded: load one to create or change apps",
        "codice HTML mancante o oltre 512 KiB" => "HTML code missing or over 512 KiB",
        "nome (al massimo 100 caratteri) o descrizione (4000) troppo lunghi" => "name (at most 100 characters) or description (4000) too long",
        "troppe app (al massimo 100): eliminane qualcuna" => "too many apps (at most 100): delete some",
        "risposta troppo lunga, interrotta: chiedi un'app più semplice" => "response too long, cut off: ask for a simpler app",
        "il modello non ha scritto una pagina HTML" => "the model did not write an HTML page",
        "app oltre 512 KiB" => "app over 512 KiB",
        "app eliminata nel frattempo" => "app deleted in the meantime",
        // Secure Boot e aggiornamenti.
        "posto: prova, definitivo o base" => "slot: prova (test), definitivo (permanent) or base",
        "kernel senza firma Secure Boot: con Secure Boot attivo il firmware non lo avvierebbe" => "kernel without a Secure Boot signature: with Secure Boot on the firmware would not start it",
        "il kernel di base non ha una firma Secure Boot da confrontare" => "the base kernel has no Secure Boot signature to compare with",
        "partizione EFI non trovata sull'SSD" => "EFI partition not found on the SSD",
        "la partizione EFI non è un FAT32 valido" => "the EFI partition is not a valid FAT32",
        "la rilettura del kernel di base non corrisponde" => "reading the base kernel back does not match",
        // IOMMU.
        "modo dell'IOMMU non valido (spento, passthrough, protetto)" => "invalid IOMMU mode (spento = off, passthrough, protetto = protected)",
        // Programmi.
        "programma non trovato" => "program not found",
        "programma eliminato nel frattempo" => "program deleted in the meantime",
        "il programma lo può cambiare chi l'ha creato o un amministratore" => "only the program's creator or an administrator can change it",
        "il modello sta già scrivendo un programma: aspetta che finisca" => "the model is already writing a program: wait until it finishes",
        "nessun modello caricato: caricane uno per creare o modificare i programmi" => "no model loaded: load one to create or change programs",
        "descrivi il programma da creare (al massimo 4000 caratteri, nome al massimo 100)" => "describe the program to create (at most 4000 characters, name at most 100)",
        "troppi programmi (al massimo 100): eliminane qualcuno" => "too many programs (at most 100): delete some",
        "pianificazione non valida" => "invalid schedule",
        "sorgente mancante o oltre 128 KiB" => "source missing or over 128 KiB",
        "programma oltre 128 KiB" => "program over 128 KiB",
        "nome troppo lungo (al massimo 100 caratteri)" => "name too long (at most 100 characters)",
        "il modello non ha scritto codice WAT" => "the model did not write WAT code",
        "richiesta dei programmi non riconosciuta" => "unrecognized programs request",
        "il programma ha superato il limite di calcolo per un'esecuzione (ciclo infinito?)" => "the program exceeded the compute limit for one run (infinite loop?)",
        "il programma ha eseguito unreachable" => "the program executed unreachable",
        "il programma deve esportare una funzione \"run\" senza parametri né risultati" => "the program must export a \"run\" function without parameters or results",
        // Modelli, scaricamenti e sistema.
        "file non trovato: scaricalo prima" => "file not found: download it first",
        "c'è già un download in corso" => "a download is already in progress",
        "file non trovato" => "file not found",
        "spegnimento ACPI non disponibile su questo PC" => "ACPI shutdown not available on this PC",
        "nome del modello non valido" => "invalid model name",
        "serve un indirizzo http:// o https://" => "an http:// or https:// address is needed",
        "servono repo e file" => "repo and file are needed",
        "pezzo del modello non valido" => "invalid model part",
        "serve il nome del modello" => "the model name is needed",
        "nome o tag del modello non validi" => "invalid model name or tag",
        "nome di file non valido" => "invalid file name",
        // Scaricamenti.
        "nessuna risposta dal server per 30 secondi" => "no response from the server for 30 seconds",
        "connessione chiusa prima della risposta" => "connection closed before the response",
        "troppi redirect" => "too many redirects",
        "risposta troppo grande" => "response too large",
        "intestazione della risposta troppo grande" => "response header too large",
        "memoria insufficiente per il buffer dell'SSD" => "not enough memory for the SSD buffer",
        "l'indirizzo deve iniziare con http:// o https://" => "the address must start with http:// or https://",
        "nome del server mancante" => "missing server name",
        "codifica chunked non valida (riga troppo lunga)" => "invalid chunked encoding (line too long)",
        "download annullato" => "download cancelled",
        // Cluster.
        "richiesta non permessa a un altro PC del cluster" => "request not allowed to another PC of the cluster",
        "chiave del cluster sconosciuta: abbina di nuovo i PC" => "unknown cluster key: pair the PCs again",
        "nessun abbinamento in corso su questo PC" => "no pairing in progress on this PC",
        "codice di abbinamento scaduto: chiedine uno nuovo" => "pairing code expired: ask for a new one",
        "codice sbagliato per 5 volte: ricomincia l'abbinamento" => "wrong code 5 times: start the pairing again",
        "codice di abbinamento sbagliato: è quello sullo schermo dell'altro PC" => "wrong pairing code: use the one on the other PC's screen",
        "autorità dell'altro PC mancante" => "the other PC's authority is missing",
        "nessun abbinamento in corso: aggiungi prima il PC" => "no pairing in progress: add the PC first",
        "PC non abbinato" => "PC not paired",
        "indirizzo non valido: serve un indirizzo IPv4, anche con la porta (10.0.0.5 o 10.0.0.5:443)" => {
            "invalid address: an IPv4 address is needed, optionally with the port (10.0.0.5 or 10.0.0.5:443)"
        }
        "autorità di questo PC non ancora pronta" => "this PC's authority is not ready yet",
        "abbinamento rifiutato" => "pairing refused",
        "certificato non valido" => "invalid certificate",
        "risposta non valida" => "invalid response",
        "richiesta non valida" => "invalid request",
        "punto di ripresa non valido" => "invalid resume point",
        // Chat.
        "nessun modello caricato" => "no model loaded",
        "nessun modello caricato: scaricalo e caricalo prima" => "no model loaded: download and load one first",
        "nessun messaggio" => "no messages",
        "immagine vuota" => "empty image",
        "immagini solo incorporate nella richiesta (data URI in base64), non da un indirizzo" => {
            "images only embedded in the request (base64 data URI), not from an address"
        }
        "immagini non ancora supportate con il modello sulla GPU AMD" => "images not supported yet with the model on the AMD GPU",
        "modulo visivo con una larghezza diversa da quella del modello" => "vision module with a width different from the model's",
        _ => return dynamic(it),
    };
    Some(String::from(s))
}

/// Messaggi con parti variabili.
fn dynamic(it: &str) -> Option<String> {
    if let Some(rest) = it.strip_prefix("conversazione troppo lunga: ") {
        // "N token, contesto M"
        return Some(format!("conversation too long: {}", rest.replace(" token, contesto ", " tokens, context ")));
    }
    let prefixes = [
        ("risposta del server: ", "server response: "),
        ("nome non trovato: ", "name not found: "),
        ("DNS non disponibile: ", "DNS not available: "),
        ("nessun indirizzo IPv4 per ", "no IPv4 address for "),
        ("redirect non gestito: ", "unhandled redirect: "),
        ("connessione non avviata: ", "connection not started: "),
        ("SSD: ", "SSD: "),
    ];
    for (a, b) in prefixes {
        if let Some(rest) = it.strip_prefix(a) {
            return Some(format!("{}{}", b, rest));
        }
    }
    if let Some(rest) = it.strip_prefix("connessione a ").and_then(|r| r.strip_suffix(" non riuscita")) {
        return Some(format!("connection to {} failed", rest));
    }
    if let Some(rest) = it.strip_prefix("connessione chiusa dopo ") {
        // Anche "… (10 tentativi senza progressi)".
        let rest = rest.replace(" byte su ", " bytes of ").replace(" tentativi senza progressi)", " attempts without progress)");
        return Some(format!("connection closed after {}", rest));
    }
    if let Some(pc) = it.strip_prefix("il PC ").and_then(|r| r.strip_suffix(" del cluster non risponde")) {
        return Some(format!("the cluster PC {} does not answer", pc));
    }
    if let Some(rest) = it.strip_prefix("il server ha ripreso da un punto diverso (") {
        return Some(format!("the server resumed from a different point ({}", rest));
    }
    if let Some(rest) = it.strip_prefix("il file sul server è cambiato (") {
        return Some(format!("the file on the server has changed ({}", rest.replace(" byte invece di ", " bytes instead of ")));
    }
    if let Some(rest) = it.strip_suffix(" tentativi senza progressi)") {
        // Errore della rete dopo l'ultimo tentativo: "errore (N tentativi senza progressi)".
        if let Some((e, n)) = rest.rsplit_once(" (") {
            let e = en(e).unwrap_or_else(|| String::from(e));
            return Some(format!("{} ({} attempts without progress)", e, n));
        }
    }
    if let Some(rest) = it.strip_prefix("SHA-256 diverso da quello atteso (") {
        return Some(format!("SHA-256 different from the expected one ({}", rest.replace(" invece di ", " instead of ")));
    }
    if let Some(rest) = it.strip_prefix("il codice del modello non si assembla dopo ") {
        // "N tentativi: errore"
        return Some(format!("the model's code does not assemble after {}", rest.replacen(" tentativi: ", " attempts: ", 1)));
    }
    if let Some(rest) = it.strip_prefix("modulo non valido: ") {
        return Some(format!("invalid module: {}", rest));
    }
    if let Some(rest) = it.strip_prefix("accesso fuori dalla memoria del programma (") {
        return Some(format!("access outside the program's memory ({}", rest));
    }
    if let Some(rest) = it.strip_prefix("il modello non ha risposto: ") {
        return Some(format!("the model did not answer: {}", rest));
    }
    if let Some(name) = it.strip_suffix(" è già stato scaricato: eliminalo prima di scaricarlo di nuovo") {
        return Some(format!("{} has already been downloaded: delete it before downloading it again", name));
    }
    None
}

/// Corpo JSON di un errore per la pagina: `{"ok":false,"errore":"…"}` con "errore_en" se noto.
pub fn error_json(msg: &str) -> String {
    let esc = crate::net::http::json_escape;
    match en(msg) {
        Some(e) => format!("{{\"ok\":false,\"errore\":\"{}\",\"errore_en\":\"{}\"}}", esc(msg), esc(&e)),
        None => format!("{{\"ok\":false,\"errore\":\"{}\"}}", esc(msg)),
    }
}

/// Aggiunge "errore_en" a un corpo JSON con "errore" (le risposte già scritte a mano).
pub fn add_error_en(body: &str) -> Option<String> {
    if !body.contains("\"errore\":") || body.contains("\"errore_en\":") || !body.ends_with('}') {
        return None;
    }
    let j = crate::json::parse(body).ok()?;
    let e = en(j.get("errore")?.as_str()?)?;
    Some(format!("{},\"errore_en\":\"{}\"}}", &body[..body.len() - 1], crate::net::http::json_escape(&e)))
}
