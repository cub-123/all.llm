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
    /// Riuso fra le richieste: posizioni elaborate (chiavi di `prompt_keys`, generazione
    /// compresa) e chiavi della domanda precedente, alla cui fine c'è la copia degli stati
    /// (nella VRAM, o `snap_cpu` sulla CPU).
    cached: Mutex<Vec<u64>>,
    snap_keys: Vec<u64>,
    snap_cpu: Option<allm_llm::qwen4::Snap4>,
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

/// Domanda sulla GPU a blocchi di NB4 token dalla cella `start`: ingressi (righe di
/// embedding o vettori d'immagine, PLE) e posizioni RoPE preparati dalla CPU; logit
/// dell'ultimo token in `e.state.logits`.
fn prompt_block<'a>(e: &mut Engine4, ids: &[u32], start: usize, img_of: &dyn Fn(usize) -> Option<&'a [f32]>, prev: &mut [i64; 2]) -> Result<(), String> {
    let g = e.gpu.as_ref().ok_or("Qwen4 non è sulla GPU")?;
    prompt_block_with(&e.model, &mut e.state, g, ids, start, img_of, prev)
}

#[allow(clippy::too_many_arguments)]
fn prompt_block_with<'a>(
    model: &Model4,
    state: &mut State4,
    g: &crate::nvidia::NvQwen4,
    ids: &[u32],
    start: usize,
    img_of: &dyn Fn(usize) -> Option<&'a [f32]>,
    prev: &mut [i64; 2],
) -> Result<(), String> {
    use crate::nvidia::NB4;
    let d = model.cfg.d;
    let blk = model.cfg.idx_block;
    let u = |p: [usize; 3]| [p[0] as u32, p[1] as u32, p[2] as u32];
    // Ingressi di un blocco (embedding, righe della tabella a n-grammi lette insieme,
    // posizioni) per i token da `i`.
    type Prep = (usize, Vec<f32>, Vec<f32>, Vec<[u32; 3]>, Vec<[u32; 3]>);
    let prep = |i: usize, prev: &mut [i64; 2], state: &State4| -> Result<Prep, String> {
        let end = (i + NB4).min(ids.len());
        let n = end - i;
        let mut embs = alloc::vec![0.0f32; n * d];
        let mut toks = Vec::with_capacity(n);
        let (mut p3, mut pb3) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for (k, p) in (i..end).enumerate() {
            let t = ids[p];
            match img_of(p) {
                Some(v) => embs[k * d..(k + 1) * d].copy_from_slice(v),
                None => model.embed_row(t, &mut embs[k * d..(k + 1) * d]),
            }
            toks.push((t, *prev));
            p3.push(u(state.pos_of(p)));
            pb3.push(u(state.pos_of(p / blk * blk)));
            *prev = [t as i64, prev[0]];
        }
        let ples = model.ple_inputs(&toks)?;
        Ok((end, embs, ples, p3, pb3))
    };
    // Mentre la GPU calcola un blocco la CPU prepara il successivo.
    let mut next = if start < ids.len() { Some(prep(start, prev, state)?) } else { None };
    let mut i = start;
    while let Some((end, embs, ples, p3, pb3)) = next.take() {
        let last = end == ids.len();
        let seq = g.block_submit(&embs, &ples, i, &p3, &pb3, last)?;
        let ahead = if last { None } else { Some(prep(end, prev, state)) };
        let res = g.block_finish(seq, last)?;
        if let Some(l) = res {
            state.logits.copy_from_slice(l);
        }
        next = match ahead {
            Some(r) => Some(r?),
            None => None,
        };
        i = end;
        net::poll();
    }
    Ok(())
}

fn publish_info(e: &Engine4, tps: f64) {
    let c = &e.model.cfg;
    *http::MODEL_INFO.lock() = Some(format!(
        "{{\"nome\":\"{}\",\"file\":\"{}\",\"architettura\":\"qwen4exp\",\"strati\":{},\"dimensione\":{},\"vocabolario\":{},\
         \"contesto\":{},\"pesi_byte\":{},\"cache_kv_byte\":{},\"token_al_secondo\":{:.1},\"dispositivo\":\"{}\",\"dispositivo_en\":\"{}\"}}",
        http::json_escape(&e.name),
        http::json_escape(&e.file),
        c.n_layer,
        c.d,
        c.n_vocab,
        ctx_of(e),
        e.model.weight_bytes(),
        e.state.state_bytes(),
        tps,
        device(e),
        super::device_en(&device(e))
    ));
    *http::MODEL_NAME.lock() = Some(e.name.clone());
    *http::MODEL_FILE.lock() = Some(e.file.clone());
    http::MODEL_GPU_PCT.store(if e.gpu.is_some() { 100 } else { 0 }, Ordering::Relaxed);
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
    let e = Engine4 {
        name,
        file: String::from(file_name),
        model,
        tok,
        state,
        ctx_req,
        gpu,
        cached: Mutex::new(Vec::new()),
        snap_keys: Vec::new(),
        snap_cpu: None,
        _mem: mem,
    };
    publish_info(&e, 0.0);
    *ENGINE4.lock() = Some(e);
    let mut summary = summary;
    summary.push_str(&super::vision::load_for("qwen4exp"));
    Ok(summary)
}

/// Risposta a una conversazione con Qwen4 (stessi parametri di `ai::chat`).
#[allow(clippy::too_many_arguments)]
pub(super) fn chat(
    messages: &[Msg],
    images: &[Vec<u8>],
    tools: &[Json],
    effort: Effort,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    on_text: &mut super::OnText,
) -> Result<ChatResult, String> {
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let prompt = strumenti::chat_prompt("qwen4exp", messages, tools, effort);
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
    // I vettori del modulo visivo devono avere la larghezza del modello.
    if img_vec.iter().any(|v| v.len() % d != 0) {
        return Err(String::from("modulo visivo con una larghezza diversa da quella del modello"));
    }
    let img_of = |i: usize| -> Option<&[f32]> { img_pos.get(i).copied().flatten().map(|(k, row)| &img_vec[k][row * d..(row + 1) * d]) };
    let ctx = ctx_of(e);
    if ids.len() + 1 >= ctx {
        return Err(format!("conversazione troppo lunga: {} token, contesto {}", ids.len(), ctx));
    }
    let max_tokens = max_tokens.min(ctx - ids.len() - 1);
    // Riuso: gli stati ricorrenti non si possono riportare indietro. Si continua dallo stato
    // attuale se la domanda prosegue la sequenza già elaborata (generazione compresa),
    // altrimenti dalla copia fatta alla fine della domanda precedente se la contiene tutta,
    // altrimenti da capo.
    let keys = super::prompt_keys(&ids, &img_pos, &super::image_hashes(images));
    let prev_keys = core::mem::take(&mut *e.cached.lock());
    let snap_keys = core::mem::take(&mut e.snap_keys);
    let start = if !prev_keys.is_empty() && super::common_prefix(&prev_keys, &keys) == prev_keys.len() && prev_keys.len() < keys.len() {
        prev_keys.len()
    } else if !snap_keys.is_empty() && super::common_prefix(&snap_keys, &keys) == snap_keys.len() && snap_keys.len() < keys.len() {
        match (&e.gpu, &e.snap_cpu) {
            (Some(g), _) => g.state_copy(false)?,
            (None, Some(s)) => e.state.restore(s),
            (None, None) => return Err(String::from("copia degli stati mancante")),
        }
        snap_keys.len()
    } else {
        e.state.reset();
        if let Some(g) = &e.gpu {
            g.reset()?;
        }
        0
    };
    match pos3 {
        Some((t, next)) => e.state.set_positions(t, next),
        None => e.state.set_positions(Vec::new(), 0),
    }
    let tok_at = |i: usize| if i < start && i < ids.len() { ids[i] as i64 } else { -1 };
    let mut prev = [if start >= 1 { tok_at(start - 1) } else { -1 }, if start >= 2 { tok_at(start - 2) } else { -1 }];
    let mut emb = alloc::vec![0.0f32; e.model.cfg.d];
    let t_prompt = cpu::rdtsc();
    // Sulla GPU la domanda va a blocchi di NB4 token.
    if e.gpu.is_some() && ids.len() > start + 1 {
        prompt_block(e, &ids, start, &img_of, &mut prev)?;
    }
    let rest = if e.gpu.is_some() && ids.len() > start + 1 { ids.len() } else { start };
    for (i, &t) in ids.iter().enumerate().skip(rest) {
        step_in(e, t, img_of(i), i, &mut prev, &mut emb)?;
        if i % 8 == 0 {
            net::poll();
        }
    }
    // Copia degli stati alla fine della domanda (per la prossima richiesta).
    match &e.gpu {
        Some(g) => g.state_copy(true)?,
        None => e.snap_cpu = Some(e.state.snapshot()),
    }
    e.snap_keys = keys.clone();
    let mut done_keys = keys;
    let prompt_ns = cpu::elapsed_us(t_prompt) * 1000;
    // Campionamento consigliato senza ragionamento: top_k 20.
    let mut sampler = if temperature <= 0.0 { Sampler::greedy() } else { Sampler::new(temperature, 20, top_p, cpu::rdtsc()) };
    let mut out = super::Out::new("qwen4exp", tools, effort);
    let mut n = 0usize;
    let mut finish = "length";
    let t0 = cpu::rdtsc();
    while n < max_tokens {
        let next = sampler.sample(&e.state.logits);
        if out.is_end(&e.tok, next) {
            finish = "stop";
            break;
        }
        n += 1;
        if !out.push(&e.tok, next, on_text) {
            finish = "cancelled";
            break;
        }
        if n < max_tokens {
            step(e, next, ids.len() + n - 1, &mut prev, &mut emb)?;
            done_keys.push(next as u64);
        }
        net::poll();
    }
    *e.cached.lock() = done_keys;
    let calls = out.finish(on_text);
    if !calls.is_empty() {
        finish = "tool_calls";
    }
    let gen_us = cpu::elapsed_us(t0);
    let tps = n as f64 / (gen_us as f64 / 1e6).max(1e-6);
    publish_info(e, tps);
    Ok(ChatResult {
        text: out.text,
        reasoning: out.reasoning,
        calls,
        reused: start,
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
/// Profilo di un blocco di 16 token sulla GPU (passo modello-profilo con Qwen4).
pub(super) fn gpu_profile() -> Result<String, String> {
    use crate::nvidia::NB4;
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello Qwen4 caricato")?;
    e.cached.lock().clear();
    let g = e.gpu.as_ref().ok_or("Qwen4 non è sulla GPU")?;
    let d = e.model.cfg.d;
    let ids = e.tok.encode("Il fiume scorreva lento tra le colline coperte di vigne, mentre nel mercato del paese si vendevano formaggi, pane e olive.", false);
    g.reset()?;
    e.state.reset();
    let mut prev = [-1i64; 2];
    let (mut embs, mut ples, mut p3, mut pb3) = (alloc::vec![0.0f32; NB4 * d], Vec::new(), Vec::new(), Vec::new());
    for k in 0..NB4 {
        let t = ids[k % ids.len()];
        e.model.embed_row(t, &mut embs[k * d..(k + 1) * d]);
        ples.extend_from_slice(&e.model.ple_input(t, prev)?);
        p3.push([k as u32; 3]);
        pb3.push([(k / e.model.cfg.idx_block * e.model.cfg.idx_block) as u32; 3]);
        prev = [t as i64, prev[0]];
    }
    let r = g.profile_block(&embs, &ples, 0, &p3, &pb3);
    g.reset()?;
    r
}

pub(super) fn gpu_test() -> Result<String, String> {
    let mut guard = ENGINE4.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    // La prova riscrive cache e stati: niente riuso dopo.
    e.cached.lock().clear();
    e.snap_keys.clear();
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
    let (mut cpu_last, mut gpu_last): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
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
        if i + 1 == prompt_len {
            cpu_last = cl.clone();
            gpu_last = gl.to_vec();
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
    // Domanda a blocchi: la stessa domanda, logit dell'ultimo token contro la CPU e contro la
    // GPU un token alla volta; poi la velocità su 512 token (domanda ripetuta).
    let none = |_: usize| -> Option<&[f32]> { None };
    g.reset()?;
    let mut prevb = [-1i64, -1];
    let mut st_b = core::mem::replace(&mut e.state.logits, Vec::new());
    e.state.logits = alloc::vec![0.0; st_b.len()];
    prompt_block_with(&e.model, &mut e.state, g, &ids[..prompt_len], 0, &none, &mut prevb)?;
    let bl = e.state.logits.clone();
    core::mem::swap(&mut e.state.logits, &mut st_b);
    let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let (d_cpu, d_one) = (md(&bl, &cpu_last), md(&bl, &gpu_last));
    let same_b = !cpu_last.is_empty() && argmax(&bl) == argmax(&cpu_last);
    let long: Vec<u32> = ids[..prompt_len].iter().cycle().take(512.min(g.ctx - 1)).copied().collect();
    g.reset()?;
    let mut pv = [-1i64, -1];
    let tb0 = cpu::rdtsc();
    for (k, &t) in long.iter().enumerate() {
        e.model.embed_row(t, &mut emb);
        let ple = e.model.ple_input(t, pv)?;
        g.forward(&emb, &ple, k, [k as u32; 3], [(k / 4 * 4) as u32; 3])?;
        pv = [t as i64, pv[0]];
    }
    let one_us = cpu::elapsed_us(tb0).max(1);
    g.reset()?;
    let mut pv = [-1i64, -1];
    let tb1 = cpu::rdtsc();
    prompt_block_with(&e.model, &mut e.state, g, &long, 0, &none, &mut pv)?;
    let blk_us = cpu::elapsed_us(tb1).max(1);
    let block_note = format!(
        "; domanda a blocchi di {} token ({} per blocco): differenza massima dei logit dell'ultimo token rispetto alla CPU {:.3}, alla GPU un token alla volta {:.3}, stesso token più probabile: {}; {} token: uno alla volta {:.0} token/s, a blocchi {:.0} token/s",
        prompt_len,
        crate::nvidia::NB4,
        d_cpu,
        d_one,
        if same_b { "sì" } else { "no" },
        long.len(),
        long.len() as f64 * 1e6 / one_us as f64,
        long.len() as f64 * 1e6 / blk_us as f64
    );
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
    ) + &block_note)
}
