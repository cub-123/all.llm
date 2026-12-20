//! Qwen4-35B-A3B (`qwen4exp`) in all.llm: caricamento e chat, sulla GPU NVIDIA se è pronta
//! (`nvidia_qwen4.rs`: la CPU prepara embedding e righe della tabella a n-grammi, la GPU fa
//! il resto), altrimenti sulla CPU.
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
    /// Copia sulla GPU NVIDIA (None: tutto sulla CPU).
    gpu: Option<crate::nvidia::NvQwen4>,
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

/// Dove gira il modello, per la pagina e i messaggi.
pub(super) fn device(e: &Engine4) -> String {
    match &e.gpu {
        Some(_) => String::from("GPU NVIDIA"),
        None => format!("{} CPU", smp::online()),
    }
}

/// Contesto del modello caricato (quello della GPU, se c'è).
fn ctx_of(e: &Engine4) -> usize {
    e.gpu.as_ref().map_or(e.state.ctx, |g| g.ctx)
}

/// Un token alla posizione `pos`: logit in `e.state.logits`. `prev` = ultimi due token
/// (per la tabella a n-grammi, sulla GPU; la CPU li tiene nel suo stato).
fn step(e: &mut Engine4, t: u32, pos: usize, prev: &mut [i64; 2], emb: &mut [f32]) -> Result<(), String> {
    step_in(e, t, None, pos, prev, emb)
}

/// Come `step`; con `img` il vettore dell'immagine prende il posto della riga di embedding
/// (il PLE vede ancora il token). Le posizioni RoPE vengono dalla tabella M-RoPE dello
/// stato della CPU (`State4::set_positions`).
fn step_in(e: &mut Engine4, t: u32, img: Option<&[f32]>, pos: usize, prev: &mut [i64; 2], emb: &mut [f32]) -> Result<(), String> {
    match &e.gpu {
        Some(g) => {
            match img {
                Some(v) => emb[..v.len()].copy_from_slice(v),
                None => e.model.embed_row(t, emb),
            }
            let ple = e.model.ple_input(t, *prev)?;
            let blk = e.model.cfg.idx_block;
            let (p3, pb3) = (e.state.pos_of(pos), e.state.pos_of(pos / blk * blk));
            let u = |p: [usize; 3]| [p[0] as u32, p[1] as u32, p[2] as u32];
            let l = g.forward(emb, &ple, pos, u(p3), u(pb3))?;
            e.state.logits.copy_from_slice(l);
        }
        None => e.model.forward_in(&mut e.state, t, img, &SmpPar, simd())?,
    }
    *prev = [t as i64, prev[0]];
    Ok(())
}

fn publish_info(e: &Engine4, tps: f64) {
    let c = &e.model.cfg;
    *http::MODEL_INFO.lock() = Some(format!(
        "{{\"nome\":\"{}\",\"file\":\"{}\",\"architettura\":\"qwen4exp\",\"strati\":{},\"dimensione\":{},\"vocabolario\":{},\
         \"contesto\":{},\"pesi_byte\":{},\"cache_kv_byte\":{},\"token_al_secondo\":{:.1},\"dispositivo\":\"{}\"}}",
        http::json_escape(&e.name),
        http::json_escape(&e.file),
        c.n_layer,
        c.d,
        c.n_vocab,
        ctx_of(e),
        e.model.weight_bytes(),
        e.state.state_bytes(),
        tps,
        device(e)
    ));
    *http::MODEL_NAME.lock() = Some(e.name.clone());
    http::MODEL_CTX.store(ctx_of(e), Ordering::Relaxed);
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
    // Prima la GPU (decide il contesto secondo la VRAM), poi lo stato della CPU: con la GPU
    // serve solo per le prove di confronto (1024 posizioni).
    let want = if ctx_req > 0 { ctx_req.clamp(512, native) } else { native } / 256 * 256;
    let (gpu, gpu_note) = if crate::nvidia::llm_ready() {
        // VRAM lasciata al modulo visivo, se nell'archivio c'è.
        crate::nvidia::set_vram_reserve(super::vision::reserve_for("qwen4exp"));
        let r = crate::nvidia::qwen4_load(&model, want, ctx_req > 0);
        crate::nvidia::set_vram_reserve(0);
        match r {
            Ok(g) => {
                let note = format!(
                    "; sulla GPU NVIDIA: {} MiB nella VRAM in {} ms, {} lanci per token",
                    g.vram_bytes >> 20,
                    g.upload_ms,
                    g.dispatches
                );
                (Some(g), note)
            }
            Err(e) => (None, format!("; GPU non usata: {}", e)),
        }
    } else {
        (None, String::new())
    };
    let ctx = match &gpu {
        Some(g) => g.ctx,
        None => if ctx_req > 0 { want } else { want.min(8192) },
    };
    let state = State4::new(&model, if gpu.is_some() { ctx.min(1024) } else { ctx }, smp::online());
    let name = if c.name.is_empty() { String::from(file_name) } else { c.name.clone() };
    let summary = format!(
        "{} (qwen4exp): {} strati ({} con attenzione piena), dimensione {}, {} esperti ({} attivi), vocabolario {}, pesi per token circa {} MiB, contesto {} (nativo {}{}), stato {} MiB{}{}; calcolo: {}",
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
        table_note,
        gpu_note,
        if gpu.is_some() { String::from("GPU NVIDIA") } else { String::from("CPU") }
    );
    let e = Engine4 { name, file: String::from(file_name), model, tok, state, ctx_req, gpu, _mem: mem };
    publish_info(&e, 0.0);
    *ENGINE4.lock() = Some(e);
    let mut summary = summary;
    summary.push_str(&super::vision::load_for("qwen4exp"));
    Ok(summary)
}

/// Risposta a una conversazione con Qwen4 (stessi parametri di `ai::chat`).
pub(super) fn chat(
    messages: &[(String, String)],
    images: &[Vec<u8>],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    on_text: &mut dyn FnMut(&str) -> bool,
) -> Result<ChatResult, String> {
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let msgs: Vec<(&str, &str)> = messages.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
    let prompt = tokenizer::chat_prompt_messages("qwen4exp", &msgs);
    // Con immagini: vettori del modulo visivo al posto dei token <|image_pad|> e posizioni
    // M-RoPE (si impostano dopo `reset`).
    let (ids, img_pos, img_vec, pos3) = if images.is_empty() {
        (e.tok.encode(&prompt, false), Vec::new(), Vec::new(), None)
    } else {
        let (p, v) = super::vision::prompt(&e.tok, &prompt, false, "qwen4exp", images)?;
        let next = p.next_pos();
        (p.tokens, p.embd, v, p.pos3.map(|t| (t, next)))
    };
    let d = e.model.cfg.d;
    let img_of = |i: usize| -> Option<&[f32]> { img_pos.get(i).copied().flatten().map(|(k, row)| &img_vec[k][row * d..(row + 1) * d]) };
    let ctx = ctx_of(e);
    if ids.len() + 1 >= ctx {
        return Err(format!("conversazione troppo lunga: {} token, contesto {}", ids.len(), ctx));
    }
    let max_tokens = max_tokens.min(ctx - ids.len() - 1);
    e.state.reset();
    if let Some((t, next)) = pos3 {
        e.state.set_positions(t, next);
    }
    if let Some(g) = &e.gpu {
        g.reset()?;
    }
    let mut prev = [-1i64, -1];
    let mut emb = alloc::vec![0.0f32; e.model.cfg.d];
    let t_prompt = cpu::rdtsc();
    for (i, &t) in ids.iter().enumerate() {
        step_in(e, t, img_of(i), i, &mut prev, &mut emb)?;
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
            step(e, next, ids.len() + n - 1, &mut prev, &mut emb)?;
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

/// Prova di Qwen4 sulla GPU (passo "modello"): gli stessi token sulla CPU e sulla GPU (la
/// domanda di prova, poi la continuazione greedy della CPU), confronto dei logit e del token
/// più probabile; poi la velocità della GPU su 64 token.
pub(super) fn gpu_test() -> Result<String, String> {
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let g = e.gpu.take().ok_or("Qwen4 non è sulla GPU (passi gsp, info, calcolo prima del caricamento)")?;
    let r = gpu_test_inner(e, &g);
    e.gpu = Some(g);
    r
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn gpu_test_inner(e: &mut Engine4, g: &crate::nvidia::NvQwen4) -> Result<String, String> {
    let mut ple_us = 0u64;
    let msgs = [("user", "Qual è la capitale d'Italia? Rispondi in una frase.")];
    let prompt = tokenizer::chat_prompt_messages("qwen4exp", &msgs);
    let mut ids = e.tok.encode(&prompt, false);
    let prompt_len = ids.len();
    let total = (prompt_len + 16).min(e.state.ctx);
    e.state.reset();
    g.reset()?;
    let d = e.model.cfg.d;
    let mut emb = alloc::vec![0.0f32; d];
    let mut prev = [-1i64, -1];
    let (mut maxdiff, mut maxlog, mut same) = (0.0f32, 0.0f32, 0usize);
    let mut gpu_text: Vec<u8> = Vec::new();
    let mut cpu_text: Vec<u8> = Vec::new();
    let (mut cpu_us, mut gpu_us) = (0u64, 0u64);
    let mut i = 0;
    while i < total {
        let t = ids[i];
        let t0 = cpu::rdtsc();
        e.model.forward(&mut e.state, t, &SmpPar, simd())?;
        let t1 = cpu::rdtsc();
        e.model.embed_row(t, &mut emb);
        let ple = e.model.ple_input(t, prev)?;
        let gl = g.forward(&emb, &ple, i, [i as u32; 3], [(i / 4 * 4) as u32; 3])?;
        gpu_us += cpu::elapsed_us(t1);
        cpu_us += cpu::elapsed_us(t0) - cpu::elapsed_us(t1);
        prev = [t as i64, prev[0]];
        let cl = &e.state.logits;
        for (a, b) in cl.iter().zip(gl.iter()) {
            maxdiff = maxdiff.max((a - b).abs());
            maxlog = maxlog.max(a.abs());
        }
        let (ca, ga) = (argmax(cl), argmax(gl));
        if ca == ga {
            same += 1;
        }
        if i + 1 >= prompt_len {
            cpu_text.extend_from_slice(&e.tok.token_bytes(ca as u32));
            gpu_text.extend_from_slice(&e.tok.token_bytes(ga as u32));
            if ids.len() == i + 1 {
                ids.push(ca as u32);
            }
        }
        i += 1;
        net::poll();
    }
    // Velocità della sola GPU: 64 token greedy dopo quelli del confronto.
    let n_speed = 64.min(g.ctx.saturating_sub(i + 1));
    let mut t = *ids.last().unwrap_or(&0);
    let t0 = cpu::rdtsc();
    for k in 0..n_speed {
        e.model.embed_row(t, &mut emb);
        let tp = cpu::rdtsc();
        let ple = e.model.ple_input(t, prev)?;
        ple_us += cpu::elapsed_us(tp);
        let gl = g.forward(&emb, &ple, i + k, [(i + k) as u32; 3], [((i + k) / 4 * 4) as u32; 3])?;
        prev = [t as i64, prev[0]];
        t = argmax(gl) as u32;
    }
    let us = cpu::elapsed_us(t0).max(1);
    let txt = |b: &[u8]| String::from_utf8_lossy(b).replace('\n', " ");
    Ok(format!(
        "{} posizioni: stesso token più probabile in {}/{}, differenza massima dei logit {:.3} (logit fino a {:.1}); CPU \"{}\", GPU \"{}\"; GPU {:.1} token/s su {} token, di cui {} µs per token per le righe della tabella a n-grammi ({}) (nel confronto: GPU {:.1} ms/token, CPU {:.1})",
        total,
        same,
        total,
        maxdiff,
        maxlog,
        txt(&cpu_text),
        txt(&gpu_text),
        n_speed as f64 * 1e6 / us as f64,
        n_speed,
        ple_us / n_speed.max(1) as u64,
        if e.model.table_in_memory() { "dalla RAM" } else { "dall'SSD" },
        gpu_us as f64 / 1000.0 / total.max(1) as f64,
        cpu_us as f64 / 1000.0 / total.max(1) as f64
    ))
}
