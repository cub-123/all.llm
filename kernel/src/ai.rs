//! Inferenza nel kernel: modelli GGUF già in memoria, generazione su tutte le
//! CPU, risposte in formato OpenAI.

use crate::arch::{cpu, smp};
use crate::json::{self, Json};
use crate::net::{self, http};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use allm_llm::gguf::Gguf;
use allm_llm::model::{Model, State};
use allm_llm::sampler::Sampler;
use allm_llm::tokenizer::{self, Tokenizer};
use allm_llm::{Parallel, Simd};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

/// Le CPU del sistema come esecutore parallelo per il motore.
struct SmpPar;

impl Parallel for SmpPar {
    fn threads(&self) -> usize {
        smp::online()
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        smp::run_on_all(&|i| f(i));
    }
}

struct Engine {
    name: String,
    file: String,
    model: Model<'static>,
    tok: Tokenizer,
    state: State,
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
static AVX2: AtomicBool = AtomicBool::new(false);
static REQUESTS: AtomicU64 = AtomicU64::new(0);

pub fn set_simd(avx2: bool) {
    AVX2.store(avx2, Ordering::Relaxed);
}

fn simd() -> Simd {
    if AVX2.load(Ordering::Relaxed) { Simd::Avx2 } else { Simd::Scalar }
}

fn publish_info(e: &Engine, tps: f64) {
    let c = &e.model.cfg;
    *http::MODEL_INFO.lock() = Some(format!(
        "{{\"nome\":\"{}\",\"file\":\"{}\",\"architettura\":\"{}\",\"strati\":{},\"dimensione\":{},\"vocabolario\":{},\
         \"contesto\":{},\"pesi_byte\":{},\"cache_kv_byte\":{},\"token_al_secondo\":{:.1}}}",
        http::json_escape(&e.name),
        http::json_escape(&e.file),
        c.arch,
        c.n_layer,
        c.n_embd,
        c.n_vocab,
        e.state.ctx,
        e.model.weight_bytes(),
        e.state.kv_bytes(),
        tps
    ));
    *http::MODEL_NAME.lock() = Some(e.name.clone());
}

/// Carica un file GGUF già scaricato in memoria.
pub fn load(file_name: &str) -> Result<String, String> {
    let f = http::FILES.lock().iter().find(|f| f.name == file_name).cloned().ok_or("file non trovato")?;
    // Il file resta in memoria finché il modello è caricato.
    let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len as usize) };
    let g = Gguf::parse(bytes).map_err(|e| e.0)?;
    let model = Model::load(&g)?;
    let tok = Tokenizer::load(&g)?;
    let ctx = model.cfg.ctx_train.clamp(512, 8192);
    let state = State::new(&model.cfg, ctx, smp::online());
    let c = &model.cfg;
    let name = if c.name.is_empty() { String::from(file_name) } else { c.name.clone() };
    let summary = format!(
        "{} ({}): {} strati, dimensione {}, {} teste ({} KV), vocabolario {}, pesi {} MiB, contesto {} (cache KV {} MiB)",
        name,
        c.arch,
        c.n_layer,
        c.n_embd,
        c.n_head,
        c.n_head_kv,
        c.n_vocab,
        model.weight_bytes() >> 20,
        ctx,
        state.kv_bytes() >> 20
    );
    let e = Engine { name, file: String::from(file_name), model, tok, state };
    publish_info(&e, 0.0);
    *ENGINE.lock() = Some(e);
    Ok(summary)
}

pub struct ChatResult {
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tokens_per_s: f64,
    pub finish: &'static str,
}

/// Genera la risposta a una conversazione. `on_text` riceve il testo man mano.
pub fn chat(
    messages: &[(String, String)],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    mut on_text: impl FnMut(&str),
) -> Result<ChatResult, String> {
    let mut guard = ENGINE.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let msgs: Vec<(&str, &str)> = messages.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
    let prompt = tokenizer::chat_prompt_messages(&e.model.cfg.arch, &msgs);
    let ids = e.tok.encode(&prompt, e.tok.add_bos);
    if ids.len() + 1 >= e.state.ctx {
        return Err(format!("conversazione troppo lunga: {} token, contesto {}", ids.len(), e.state.ctx));
    }
    let max_tokens = max_tokens.min(e.state.ctx - ids.len() - 1);
    let par = SmpPar;
    let simd = simd();
    e.state.pos = 0;
    for (i, &t) in ids.iter().enumerate() {
        e.model.forward(&mut e.state, t, &par, simd)?;
        if i % 16 == 0 {
            net::poll();
        }
    }
    let mut sampler = if temperature <= 0.0 {
        Sampler::greedy()
    } else {
        Sampler::new(temperature, 40, top_p, cpu::rdtsc())
    };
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
        // Si consegna solo testo UTF-8 completo (un carattere può stare su più token).
        let valid = match core::str::from_utf8(&out_bytes[emitted..]) {
            Ok(s) => s.len(),
            Err(err) => err.valid_up_to(),
        };
        if valid > 0 {
            on_text(core::str::from_utf8(&out_bytes[emitted..emitted + valid]).unwrap_or(""));
            emitted += valid;
        }
        e.model.forward(&mut e.state, next, &par, simd)?;
        net::poll();
    }
    let secs = (cpu::elapsed_us(t0) as f64 / 1e6).max(1e-6);
    let tps = n as f64 / secs;
    publish_info(e, tps);
    Ok(ChatResult {
        text: String::from_utf8_lossy(&out_bytes).into_owned(),
        prompt_tokens: ids.len(),
        completion_tokens: n,
        tokens_per_s: tps,
        finish,
    })
}

/// Esegue un lavoro chiesto via rete (dal ciclo principale).
pub fn run_job(job: http::Action) {
    match job {
        http::Action::Load(name) => {
            crate::section!("Modello");
            crate::info!("Caricamento di {} ...", name);
            match load(&name) {
                Ok(s) => {
                    crate::ok!("Modello pronto: {}", s);
                    // Prova: una domanda breve, con la risposta mostrata a schermo.
                    let q = "Qual è la capitale d'Italia? Rispondi in una frase.";
                    crate::kprint!("         Domanda di prova: {}\n         Risposta: ", q);
                    match chat(&[(String::from("user"), String::from(q))], 64, 0.0, 1.0, |t| crate::kprint!("{}", t)) {
                        Ok(r) => crate::kprintln!(
                            "\n  \x1b[92m[ ok ]\x1b[0m Prova di generazione: {} token in risposta, {:.1} token/s su {} CPU",
                            r.completion_tokens,
                            r.tokens_per_s,
                            smp::online()
                        ),
                        Err(e) => crate::warn!("Prova di generazione fallita: {}", e),
                    }
                }
                Err(e) => crate::warn!("Modello non caricato: {}", e),
            }
        }
        http::Action::Chat { conn, epoch, body } => {
            let resp = openai_chat(&body);
            net::respond(conn, epoch, resp);
        }
        http::Action::Download(_) => {}
    }
}

/// POST /v1/chat/completions (senza streaming, per ora).
fn openai_chat(body: &[u8]) -> Vec<u8> {
    let err = |code: &str, msg: &str| {
        http::json_response(code, &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}", http::json_escape(msg)))
    };
    let Ok(text) = core::str::from_utf8(body) else { return err("400 Bad Request", "corpo non UTF-8") };
    let req = match json::parse(text) {
        Ok(j) => j,
        Err(e) => return err("400 Bad Request", &e),
    };
    let mut messages: Vec<(String, String)> = Vec::new();
    for m in req.get("messages").and_then(Json::as_arr).unwrap_or(&[]) {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        let content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            // Formato a parti: [{"type":"text","text":"..."}]
            Some(Json::Arr(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join(""),
            _ => String::new(),
        };
        messages.push((String::from(role), content));
    }
    if messages.is_empty() {
        return err("400 Bad Request", "nessun messaggio");
    }
    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(Json::as_f64)
        .map(|v| v as usize)
        .unwrap_or(512);
    let temperature = req.get("temperature").and_then(Json::as_f64).unwrap_or(0.7) as f32;
    let top_p = req.get("top_p").and_then(Json::as_f64).unwrap_or(0.95) as f32;
    let stream = req.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let id = REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
    crate::kprint!("\n\x1b[96m[chat {}]\x1b[0m ", id);
    let r = match chat(&messages, max_tokens, temperature, top_p, |t| crate::kprint!("{}", t)) {
        Ok(r) => r,
        Err(e) => return err("500 Internal Server Error", &e),
    };
    crate::kprintln!("\n\x1b[90m[chat {}: {} token, {:.1} token/s]\x1b[0m", id, r.completion_tokens, r.tokens_per_s);
    let model = http::MODEL_NAME.lock().clone().unwrap_or_default();
    if stream {
        // Formato SSE dei client OpenAI. Per ora tutto il testo in un solo
        // pezzo, alla fine: lo streaming token per token arriverà dopo.
        let created = crate::sysinfo::uptime_s();
        let chunk = |delta: &str, finish: &str| {
            format!(
                "data: {{\"id\":\"chatcmpl-allm-{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",                 \"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":{}}}]}}\n\n",
                id,
                created,
                http::json_escape(&model),
                delta,
                finish
            )
        };
        let mut body = chunk(
            &format!("{{\"role\":\"assistant\",\"content\":\"{}\"}}", http::json_escape(&r.text)),
            "null",
        );
        body.push_str(&chunk("{}", &format!("\"{}\"", r.finish)));
        body.push_str("data: [DONE]\n\n");
        return http::raw_response("200 OK", "text/event-stream", body.as_bytes());
    }
    http::json_response(
        "200 OK",
        &format!(
            "{{\"id\":\"chatcmpl-allm-{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\
             \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\
             \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"token_al_secondo\":{:.1}}}",
            id,
            crate::sysinfo::uptime_s(),
            http::json_escape(&model),
            http::json_escape(&r.text),
            r.finish,
            r.prompt_tokens,
            r.completion_tokens,
            r.prompt_tokens + r.completion_tokens,
            r.tokens_per_s
        ),
    )
}
