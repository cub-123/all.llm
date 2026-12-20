//! Qwen4-35B-A3B (`qwen4exp`) in all.llm: caricamento e chat, per ora sulla CPU.
//!
//! Il modello (residuo a 4 flussi, Gated DeltaNet, attenzione QSA con l'indicizzatore,
//! MoE 256/8, tabella a n-grammi) sta in `allm_llm::qwen4`; qui c'è la parte del sistema:
//! file in memoria, contesto, modello di conversazione, campionamento e risposte a flusso,
//! come per i modelli densi in `ai.rs`.

use super::*;
use allm_llm::qwen4::{Model4, State4};

pub(super) struct Engine4 {
    pub name: String,
    pub file: String,
    model: Model4<'static>,
    tok: Tokenizer,
    state: State4,
    /// Contesto chiesto al caricamento (0 = automatico).
    pub ctx_req: usize,
    /// Memoria del file letto dall'SSD (ultimo campo: si libera dopo il modello).
    _mem: Option<super::file::Resident>,
}

pub(super) static ENGINE4: Mutex<Option<Engine4>> = Mutex::new(None);

/// Un modello Qwen4 è caricato.
pub(super) fn loaded() -> bool {
    ENGINE4.lock().is_some()
}

/// Blocchi di RAM del modello letto dall'SSD (vuoto se non c'è).
pub(super) fn resident_blocks() -> Vec<(u64, u64)> {
    ENGINE4.try_lock().and_then(|e| e.as_ref().and_then(|e| e._mem.as_ref().map(|m| m.blocks().to_vec()))).unwrap_or_default()
}

/// Toglie il modello Qwen4 dalla memoria (prima di caricarne un altro).
pub(super) fn unload() {
    *ENGINE4.lock() = None;
}

fn publish_info(e: &Engine4, tps: f64) {
    let c = &e.model.cfg;
    *http::MODEL_INFO.lock() = Some(format!(
        "{{\"nome\":\"{}\",\"file\":\"{}\",\"architettura\":\"qwen4exp\",\"strati\":{},\"dimensione\":{},\"vocabolario\":{},\
         \"contesto\":{},\"pesi_byte\":{},\"cache_kv_byte\":{},\"token_al_secondo\":{:.1},\"dispositivo\":\"CPU\"}}",
        http::json_escape(&e.name),
        http::json_escape(&e.file),
        c.n_layer,
        c.d,
        c.n_vocab,
        e.state.ctx,
        e.model.weight_bytes(),
        e.state.state_bytes(),
        tps
    ));
    *http::MODEL_NAME.lock() = Some(e.name.clone());
    http::MODEL_CTX.store(e.state.ctx, Ordering::Relaxed);
}

/// Carica Qwen4 dal file letto (in memoria tutto o senza la tabella a n-grammi, che allora
/// si legge per righe dall'SSD). Contesto: quello chiesto (al massimo quello del modello)
/// oppure, in automatico, al massimo 8192 posizioni (sulla CPU la domanda si elabora un
/// token alla volta). Lo stato occupa poco: ~20 KiB per posizione più 60 MiB.
pub(super) fn load(files: &[http::MemFile], g: Gguf<'static>, mem: Option<super::file::Resident>, ctx_req: usize) -> Result<String, String> {
    let file_name = files[0].name.as_str();
    let mut model = Model4::load(&g)?;
    let table_note = if model.table_in_memory() {
        String::new()
    } else {
        // Posizione nell'archivio di ogni pezzo del modello (la tabella può stare in uno qualsiasi).
        let offs: Vec<Option<u64>> = files.iter().map(|f| f.disk).collect();
        model.set_reader(alloc::boxed::Box::new(move |shard, at, rb, out| {
            let off = offs.get(shard).copied().flatten().ok_or("pezzo del modello non sull'SSD")?;
            crate::disco::archive_read_rows(off, at, rb, out)
        }));
        format!(", tabella a n-grammi ({} MiB) letta dall'SSD", model.table_bytes() >> 20)
    };
    let tok = Tokenizer::load(&g)?;
    let c = &model.cfg;
    let native = c.ctx_train.clamp(512, 131_072);
    let ctx = if ctx_req > 0 { ctx_req.clamp(512, native) } else { native.min(8192) } / 256 * 256;
    let state = State4::new(&model, ctx, smp::online());
    let name = if c.name.is_empty() { String::from(file_name) } else { c.name.clone() };
    let summary = format!(
        "{} (qwen4exp): {} strati ({} con attenzione piena), dimensione {}, {} esperti ({} attivi), vocabolario {}, pesi per token circa {} MiB, contesto {} (nativo {}{}), stato {} MiB{}; calcolo: CPU",
        name,
        c.n_layer,
        (0..c.n_layer).filter(|&l| c.is_qsa(l)).count(),
        c.d,
        c.n_exp,
        c.n_used,
        c.n_vocab,
        model.weight_bytes() >> 20,
        ctx,
        native,
        if ctx_req > 0 { format!(", chiesto {}", ctx_req) } else { String::new() },
        state.state_bytes() >> 20,
        table_note
    );
    let e = Engine4 { name, file: String::from(file_name), model, tok, state, ctx_req, _mem: mem };
    publish_info(&e, 0.0);
    *ENGINE4.lock() = Some(e);
    Ok(summary)
}

/// Risposta a una conversazione con Qwen4 (stessi parametri di `ai::chat`).
pub(super) fn chat(
    messages: &[(String, String)],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<ChatResult, String> {
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let msgs: Vec<(&str, &str)> = messages.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
    let prompt = tokenizer::chat_prompt_messages("qwen4exp", &msgs);
    let ids = e.tok.encode(&prompt, false);
    let ctx = e.state.ctx;
    if ids.len() + 1 >= ctx {
        return Err(format!("conversazione troppo lunga: {} token, contesto {}", ids.len(), ctx));
    }
    let max_tokens = max_tokens.min(ctx - ids.len() - 1);
    let par = SmpPar;
    let simd = simd();
    e.state.reset();
    let t_prompt = cpu::rdtsc();
    for (i, &t) in ids.iter().enumerate() {
        e.model.forward(&mut e.state, t, &par, simd)?;
        if i % 8 == 0 {
            net::poll();
        }
    }
    let prompt_ns = cpu::elapsed_us(t_prompt) * 1000;
    // Campionamento consigliato senza ragionamento: top_k 20.
    let mut sampler = if temperature <= 0.0 { Sampler::greedy() } else { Sampler::new(temperature, 20, top_p, cpu::rdtsc()) };
    let mut out_bytes: Vec<u8> = Vec::new();
    let mut emitted = 0usize;
    let mut n = 0usize;
    let mut finish = "length";
    let t0 = cpu::rdtsc();
    while n < max_tokens {
        let next = sampler.sample(&e.state.logits);
        if e.tok.is_end(next) {
            finish = "stop";
            break;
        }
        n += 1;
        out_bytes.extend_from_slice(&e.tok.token_bytes(next));
        let valid = match core::str::from_utf8(&out_bytes[emitted..]) {
            Ok(s) => s.len(),
            Err(err) => err.valid_up_to(),
        };
        if valid > 0 {
            let go_on = on_text(core::str::from_utf8(&out_bytes[emitted..emitted + valid]).unwrap_or(""));
            emitted += valid;
            if !go_on {
                finish = "cancelled";
                break;
            }
        }
        if n < max_tokens {
            e.model.forward(&mut e.state, next, &par, simd)?;
        }
        net::poll();
    }
    let gen_us = cpu::elapsed_us(t0);
    let tps = n as f64 / (gen_us as f64 / 1e6).max(1e-6);
    publish_info(e, tps);
    Ok(ChatResult {
        text: String::from_utf8_lossy(&out_bytes).into_owned(),
        prompt_tokens: ids.len(),
        completion_tokens: n,
        tokens_per_s: tps,
        finish,
        prompt_ns,
        gen_ns: gen_us * 1000,
    })
}
