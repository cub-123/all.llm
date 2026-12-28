//! Esecuzione dei programmi WebAssembly che girano nel sistema (attività pianificate scritte
//! dal modello o caricate), con l'interprete `wasmi`.
//!
//! Il programma esporta la sua memoria come `"memory"` e una funzione `"run"` senza
//! parametri né risultati, chiamata a ogni esecuzione. Vede solo il modulo `"allm"`:
//!
//! | funzione | firma | cosa fa |
//! |---|---|---|
//! | `log` | `(ptr, len)` | aggiunge una riga al registro del programma |
//! | `now` | `() -> i64` | ora attuale in secondi Unix (UTC) |
//! | `chat` | `(ptr, len, out, cap) -> i32` | domanda al modello caricato; scrive la risposta (al più `cap` byte) in `out` e ne dà la lunghezza, -1 se non riesce |
//! | `get` | `(kptr, klen, out, cap) -> i32` | legge il valore salvato con quella chiave (al più `cap` byte), ne dà la lunghezza intera, -1 se non c'è |
//! | `set` | `(kptr, klen, vptr, vlen) -> i32` | salva un valore (0 se riesce, -1 se no) |
//! | `result` | `(ptr, len)` | testo del risultato mostrato nella pagina (sostituisce il precedente) |
//!
//! Testi in UTF-8. Limiti: carburante (circa un'istruzione per unità), memoria `MAX_MEMORY`,
//! al più `MAX_CHATS` domande al modello e `MAX_LOG` byte di registro per esecuzione.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use wasmi::{Caller, Config, Engine, Extern, Linker, Module, Store, StoreLimits, StoreLimitsBuilder};

/// Servizi del sistema per i programmi: nel kernel modello, archivio e ora; nelle prove finti.
pub trait Host {
    /// Per riprendere il tipo concreto dopo l'esecuzione (per esempio i dati cambiati).
    fn as_any(&mut self) -> &mut dyn core::any::Any;
    fn now(&mut self) -> i64;
    fn chat(&mut self, prompt: &str) -> Result<String, String>;
    fn get(&mut self, key: &str) -> Option<Vec<u8>>;
    fn set(&mut self, key: &str, value: &[u8]) -> Result<(), String>;
}

pub const MAX_MEMORY: usize = 16 << 20;
pub const MAX_LOG: usize = 64 << 10;
pub const MAX_CHATS: u32 = 8;
pub const MAX_KEY: usize = 200;
pub const MAX_VALUE: usize = 1 << 20;

/// Esito di un'esecuzione.
pub struct Outcome {
    pub log: String,
    pub result: Option<String>,
    pub fuel_used: u64,
    pub chats: u32,
    pub error: Option<String>,
}

struct State {
    host: Box<dyn Host>,
    limits: StoreLimits,
    log: String,
    result: Option<String>,
    chats: u32,
}

type C<'a> = Caller<'a, State>;

fn fail(msg: &str) -> wasmi::Error {
    wasmi::Error::new(String::from(msg))
}

fn memory(c: &C) -> Result<wasmi::Memory, wasmi::Error> {
    c.get_export("memory")
        .and_then(Extern::into_memory)
        .ok_or_else(|| fail("il programma deve esportare la sua memoria con il nome \"memory\""))
}

fn read(c: &C, ptr: i32, len: i32) -> Result<Vec<u8>, wasmi::Error> {
    let m = memory(c)?;
    let data = m.data(c);
    let (p, l) = (ptr as u32 as usize, len as u32 as usize);
    data.get(p..p.saturating_add(l)).map(|s| s.to_vec()).ok_or_else(|| fail("puntatore o lunghezza fuori dalla memoria"))
}

fn read_str(c: &C, ptr: i32, len: i32) -> Result<String, wasmi::Error> {
    Ok(String::from_utf8_lossy(&read(c, ptr, len)?).into_owned())
}

fn write(c: &mut C, ptr: i32, bytes: &[u8]) -> Result<(), wasmi::Error> {
    let m = memory(c)?;
    let data = m.data_mut(&mut *c);
    let p = ptr as u32 as usize;
    data.get_mut(p..p.saturating_add(bytes.len()))
        .ok_or_else(|| fail("puntatore o lunghezza fuori dalla memoria"))?
        .copy_from_slice(bytes);
    Ok(())
}

/// I primi `cap` byte di `s` senza tagliare un carattere a metà.
fn cut(s: &[u8], cap: usize) -> &[u8] {
    if s.len() <= cap {
        return s;
    }
    let mut n = cap;
    while n > 0 && (s[n] & 0xc0) == 0x80 {
        n -= 1;
    }
    &s[..n]
}

fn add_log(st: &mut State, line: &str) {
    if st.log.len() + line.len() + 1 <= MAX_LOG {
        st.log.push_str(line);
        st.log.push('\n');
    }
}

fn linker(engine: &Engine) -> Result<Linker<State>, String> {
    let mut l = Linker::<State>::new(engine);
    let e = |r: Result<&mut Linker<State>, wasmi::errors::LinkerError>| r.map(|_| ()).map_err(|e| format!("{}", e));
    e(l.func_wrap("allm", "log", |mut c: C, ptr: i32, len: i32| -> Result<(), wasmi::Error> {
        let s = read_str(&c, ptr, len)?;
        add_log(c.data_mut(), &s);
        Ok(())
    }))?;
    e(l.func_wrap("allm", "now", |mut c: C| -> i64 { c.data_mut().host.now() }))?;
    e(l.func_wrap("allm", "chat", |mut c: C, ptr: i32, len: i32, out: i32, cap: i32| -> Result<i32, wasmi::Error> {
        let prompt = read_str(&c, ptr, len)?;
        let st = c.data_mut();
        if st.chats >= MAX_CHATS {
            add_log(st, &format!("chat: già {} domande al modello in questa esecuzione", MAX_CHATS));
            return Ok(-1);
        }
        st.chats += 1;
        match st.host.chat(&prompt) {
            Ok(r) => {
                let b = cut(r.as_bytes(), cap.max(0) as usize).to_vec();
                write(&mut c, out, &b)?;
                Ok(b.len() as i32)
            }
            Err(e) => {
                add_log(c.data_mut(), &format!("chat: {}", e));
                Ok(-1)
            }
        }
    }))?;
    e(l.func_wrap("allm", "get", |mut c: C, kptr: i32, klen: i32, out: i32, cap: i32| -> Result<i32, wasmi::Error> {
        let key = read_str(&c, kptr, klen)?;
        match c.data_mut().host.get(&key) {
            Some(v) => {
                let n = v.len().min(cap.max(0) as usize);
                write(&mut c, out, &v[..n])?;
                Ok(v.len() as i32)
            }
            None => Ok(-1),
        }
    }))?;
    e(l.func_wrap("allm", "set", |mut c: C, kptr: i32, klen: i32, vptr: i32, vlen: i32| -> Result<i32, wasmi::Error> {
        let key = read_str(&c, kptr, klen)?;
        let value = read(&c, vptr, vlen)?;
        if key.is_empty() || key.len() > MAX_KEY || value.len() > MAX_VALUE {
            add_log(c.data_mut(), "set: chiave vuota o troppo lunga, o valore oltre 1 MiB");
            return Ok(-1);
        }
        match c.data_mut().host.set(&key, &value) {
            Ok(()) => Ok(0),
            Err(e) => {
                add_log(c.data_mut(), &format!("set: {}", e));
                Ok(-1)
            }
        }
    }))?;
    e(l.func_wrap("allm", "result", |mut c: C, ptr: i32, len: i32| -> Result<(), wasmi::Error> {
        let s = read_str(&c, ptr, len)?;
        c.data_mut().result = Some(s);
        Ok(())
    }))?;
    Ok(l)
}

/// Controlla che il binario sia un programma valido per il sistema: si traduce, importa solo
/// funzioni di `allm` ed esporta `run` e `memory`.
pub fn check(wasm: &[u8]) -> Result<(), String> {
    let engine = Engine::default();
    let module = Module::new(&engine, wasm).map_err(|e| format!("modulo non valido: {}", e))?;
    for imp in module.imports() {
        if imp.module() != "allm" || !matches!(imp.name(), "log" | "now" | "chat" | "get" | "set" | "result") {
            return Err(format!(
                "import \"{}\" \"{}\" sconosciuto: il sistema offre solo allm.log, now, chat, get, set, result",
                imp.module(),
                imp.name()
            ));
        }
    }
    let names: Vec<String> = module.exports().map(|e| String::from(e.name())).collect();
    for need in ["run", "memory"] {
        if !names.iter().any(|n| n == need) {
            return Err(format!("il programma deve esportare \"{}\"", need));
        }
    }
    Ok(())
}

/// Esegue la funzione `run` del programma con al più `fuel` unità di calcolo. Restituisce
/// l'esito e i servizi del sistema (ripresi dallo stato dell'interprete).
pub fn run(wasm: &[u8], host: Box<dyn Host>, fuel: u64) -> (Outcome, Box<dyn Host>) {
    let mut config = Config::default();
    config.consume_fuel(true);
    let engine = Engine::new(&config);
    let state = State { host, limits: StoreLimitsBuilder::new().memory_size(MAX_MEMORY).build(), log: String::new(), result: None, chats: 0 };
    let mut store = Store::new(&engine, state);
    store.limiter(|s| &mut s.limits);
    let _ = store.set_fuel(fuel);
    let res: Result<(), String> = (|| {
        let module = Module::new(&engine, wasm).map_err(|e| format!("modulo non valido: {}", e))?;
        let l = linker(&engine)?;
        let instance = l.instantiate_and_start(&mut store, &module).map_err(|e| explain(&format!("{}", e)))?;
        let f = instance
            .get_typed_func::<(), ()>(&store, "run")
            .map_err(|_| String::from("il programma deve esportare una funzione \"run\" senza parametri né risultati"))?;
        f.call(&mut store, ()).map_err(|e| explain(&format!("{}", e)))
    })();
    let left = store.get_fuel().unwrap_or(0);
    let st = store.into_data();
    (
        Outcome { log: st.log, result: st.result, fuel_used: fuel.saturating_sub(left), chats: st.chats, error: res.err() },
        st.host,
    )
}

/// Errori dell'interprete spiegati (quelli frequenti).
fn explain(e: &str) -> String {
    let l = e.to_ascii_lowercase();
    if l.contains("fuel") {
        String::from("il programma ha superato il limite di calcolo per un'esecuzione (ciclo infinito?)")
    } else if l.contains("out of bounds") {
        format!("accesso fuori dalla memoria del programma ({})", e)
    } else if l.contains("unreachable") {
        String::from("il programma ha eseguito unreachable")
    } else {
        String::from(e)
    }
}

/// Chiama una funzione esportata `(i32...) -> i32` (solo per le prove).
#[cfg(test)]
pub fn call_i32(wasm: &[u8], name: &str, args: &[i32]) -> Result<i32, String> {
    use wasmi::Val;
    let engine = Engine::default();
    let module = Module::new(&engine, wasm).map_err(|e| format!("{}", e))?;
    let mut store = Store::new(&engine, ());
    let linker = Linker::<()>::new(&engine);
    let instance = linker.instantiate_and_start(&mut store, &module).map_err(|e| format!("{}", e))?;
    let f = instance.get_func(&store, name).ok_or("funzione assente")?;
    let params: Vec<Val> = args.iter().map(|a| Val::I32(*a)).collect();
    let mut out = [Val::I32(0)];
    f.call(&mut store, &params, &mut out).map_err(|e| format!("{}", e))?;
    match out[0] {
        Val::I32(v) => Ok(v),
        _ => Err(String::from("risultato non i32")),
    }
}

// ---------------------------------------------------------------------------
// Programmi scritti dal modello: preludio, istruzioni, estrazione del codice
// ---------------------------------------------------------------------------

/// Quello che il sistema aggiunge al corpo scritto dal modello: import di `allm`, memoria da
/// 1 MiB esportata e funzioni di aiuto (stringhe terminate da zero, copia, numeri in testo).
pub const PRELUDE: &str = r#"
(import "allm" "log" (func $log (param i32 i32)))
(import "allm" "now" (func $now (result i64)))
(import "allm" "chat" (func $chat (param i32 i32 i32 i32) (result i32)))
(import "allm" "get" (func $get (param i32 i32 i32 i32) (result i32)))
(import "allm" "set" (func $set (param i32 i32 i32 i32) (result i32)))
(import "allm" "result" (func $result (param i32 i32)))
(memory (export "memory") 16)
(func $strlen (param $p i32) (result i32) (local $n i32)
  (block $fine
    (loop $giro
      (br_if $fine (i32.eqz (i32.load8_u (i32.add (local.get $p) (local.get $n)))))
      (local.set $n (i32.add (local.get $n) (i32.const 1)))
      (br $giro)))
  (local.get $n))
(func $copy (param $dst i32) (param $src i32) (param $n i32) (result i32)
  (memory.copy (local.get $dst) (local.get $src) (local.get $n))
  (i32.add (local.get $dst) (local.get $n)))
(func $itoa (param $v i64) (param $dst i32) (result i32) (local $t i64) (local $n i32) (local $i i32)
  (if (i64.lt_s (local.get $v) (i64.const 0))
    (then
      (i32.store8 (local.get $dst) (i32.const 45))
      (local.set $dst (i32.add (local.get $dst) (i32.const 1)))
      (local.set $v (i64.sub (i64.const 0) (local.get $v)))))
  (local.set $t (local.get $v))
  (local.set $n (i32.const 1))
  (block $fine
    (loop $conta
      (br_if $fine (i64.lt_u (local.get $t) (i64.const 10)))
      (local.set $t (i64.div_u (local.get $t) (i64.const 10)))
      (local.set $n (i32.add (local.get $n) (i32.const 1)))
      (br $conta)))
  (local.set $i (local.get $n))
  (loop $cifra
    (local.set $i (i32.sub (local.get $i) (i32.const 1)))
    (i32.store8 (i32.add (local.get $dst) (local.get $i))
      (i32.add (i32.const 48) (i32.wrap_i64 (i64.rem_u (local.get $v) (i64.const 10)))))
    (local.set $v (i64.div_u (local.get $v) (i64.const 10)))
    (br_if $cifra (i32.gt_s (local.get $i) (i32.const 0))))
  (i32.add (local.get $dst) (local.get $n)))
(func $logz (param $p i32) (call $log (local.get $p) (call $strlen (local.get $p))))
(func $resultz (param $p i32) (call $result (local.get $p) (call $strlen (local.get $p))))
"#;

/// Istruzioni per il modello che scrive un programma (in inglese: rende meglio sul codice).
pub const PROMPT: &str = r#"You write programs for all.llm, an AI system. A program is WebAssembly text (WAT) that runs inside all.llm, on a schedule or on request, without a browser.

Write ONLY the definitions that go inside the module: data segments and functions, including (func (export "run") ...), which is called at every run. Do NOT write (module ...), imports or memory: the system adds them. Available functions:
- (func $log (param i32 i32)) adds a line to the program log: pointer, length
- (func $now (result i64)) current Unix time in seconds (UTC)
- (func $chat (param i32 i32 i32 i32) (result i32)) asks the AI model: prompt pointer and length, output buffer and capacity; returns the answer length, or -1
- (func $get (param i32 i32 i32 i32) (result i32)) reads a saved value: key pointer and length, output buffer and capacity; returns the full length, or -1 if there is none
- (func $set (param i32 i32 i32 i32) (result i32)) saves a value: key pointer and length, value pointer and length; returns 0, or -1
- (func $result (param i32 i32)) sets the text shown to the user (replaces the previous one)
- helpers: (func $strlen (param i32) (result i32)) length of a zero-terminated string; (func $copy (param $dst i32) (param $src i32) (param $n i32) (result i32)) copies n bytes and returns dst+n; (func $itoa (param i64) (param $dst i32) (result i32)) writes a number in decimal and returns the end pointer; (func $logz (param i32)) and (func $resultz (param i32)) log or show a zero-terminated string.

Memory: 1 MiB (16 pages). Put your strings at addresses from 1024 and your buffers from 65536 (for example the answer of $chat). Write texts as (data (i32.const ADDRESS) "text\00") ending with \00 and measure them with $strlen: never count lengths by hand, and leave enough room between strings. Texts are UTF-8. Write the texts the user will read in the language of the request.

Rules: only i32/i64/f32/f64 instructions, no tables, no call_indirect, blocks with at most one result. Use named locals ($x) and named labels for blocks and loops. Keep the program short and simple. The first line is a comment with a short name: ;; name: <name>. Answer only with the code in a ```wat block.

Example 1, a program that asks the model for a motivational phrase and shows it:
```wat
;; name: Daily motto
(data (i32.const 1024) "Write a short motivational phrase.\00")
(data (i32.const 1100) "the model did not answer\00")
(func (export "run") (local $n i32)
  (local.set $n (call $chat (i32.const 1024) (call $strlen (i32.const 1024)) (i32.const 65536) (i32.const 4000)))
  (if (i32.ge_s (local.get $n) (i32.const 0))
    (then (call $result (i32.const 65536) (local.get $n)))
    (else (call $logz (i32.const 1100)))))
```

Example 2, a program that counts its runs and shows the count:
```wat
;; name: Run counter
(data (i32.const 1024) "count\00")
(data (i32.const 1040) "Runs so far: \00")
(func (export "run") (local $c i32) (local $p i32)
  (if (i32.lt_s (call $get (i32.const 1024) (call $strlen (i32.const 1024)) (i32.const 2048) (i32.const 4)) (i32.const 0))
    (then (i32.store (i32.const 2048) (i32.const 0))))
  (local.set $c (i32.add (i32.load (i32.const 2048)) (i32.const 1)))
  (i32.store (i32.const 2048) (local.get $c))
  (drop (call $set (i32.const 1024) (call $strlen (i32.const 1024)) (i32.const 2048) (i32.const 4)))
  (local.set $p (call $copy (i32.const 4096) (i32.const 1040) (call $strlen (i32.const 1040))))
  (local.set $p (call $itoa (i64.extend_i32_u (local.get $c)) (local.get $p)))
  (call $result (i32.const 4096) (i32.sub (local.get $p) (i32.const 4096))))
```"#;

/// Il codice WAT nella risposta del modello: il blocco ```wat (o il primo blocco ```),
/// altrimenti dalla prima parentesi all'ultima.
pub fn extract_code(reply: &str) -> Option<String> {
    if let Some(p) = reply.find("```") {
        let start = p + reply[p..].find('\n')? + 1;
        let end = reply[start..].find("```").map_or(reply.len(), |e| start + e);
        let code = reply[start..end].trim();
        if code.contains('(') {
            return Some(String::from(code));
        }
    }
    let a = reply.find(|c| c == '(' || c == ';')?;
    let b = reply.rfind(')')? + 1;
    (b > a).then(|| String::from(reply[a..b].trim()))
}

/// Nome dal commento `;; name: ...` (o `;; nome: ...`) all'inizio del codice.
pub fn name_of(src: &str) -> Option<String> {
    for line in src.lines().take(5) {
        let t = line.trim().trim_start_matches(';').trim();
        for k in ["name:", "nome:", "Name:", "Nome:"] {
            if let Some(n) = t.strip_prefix(k) {
                let n = n.trim();
                if !n.is_empty() {
                    return Some(n.chars().take(100).collect());
                }
            }
        }
    }
    None
}

/// Sorgente → binario controllato: un modulo completo (con `(module`) così com'è, altrimenti il
/// corpo dentro il preludio del sistema.
pub fn build(src: &str) -> Result<Vec<u8>, String> {
    let full = src.trim_start().starts_with("(module") || src.contains("\n(module");
    let wasm = if full {
        crate::wat::assemble(src)?
    } else {
        // Le righe del corpo restano le stesse per gli errori: il preludio va dopo.
        let text = format!("(module {}\n{})", src, PRELUDE);
        crate::wat::assemble(&text)?
    };
    check(&wasm)?;
    Ok(wasm)
}
