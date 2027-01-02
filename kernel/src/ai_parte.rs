//! Parte di un modello diviso fra i PC del cluster: questo PC calcola gli strati da `first` a
//! `end` escluso a partire dagli stati residui che manda il PC che ha il modello (`Gpu::Remote`
//! là): se è l'ultimo PC anche l'uscita (restituisce i logit), altrimenti restituisce gli
//! stati residui dopo il suo ultimo strato. Dall'SSD legge solo i suoi strati. Le GPU prendono
//! gli ultimi strati dell'intervallo che entrano (schede AMD prima della NVIDIA, come nel
//! modello misto), mai prima di `first` (`MIN_FIRST` dei pianificatori); la CPU gli strati fra
//! `first` e le GPU, con la cache KV solo per quelli (`State::with_range`). Mentre la parte è
//! preparata o caricata questo PC non serve altri modelli; tolta la parte (o dopo 30 minuti
//! senza richieste) torna il suo ultimo modello.

use super::*;
use allm_llm::model::Input;

/// GPU della parte: con l'uscita (ultimo PC) o tappa in mezzo.
enum Stage {
    Tail(Option<Gpu>),
    Mid(Option<Mid>),
}

pub(super) struct Part {
    file: String,
    coord: String,
    model: Model<'static>,
    state: State,
    stage: Stage,
    first: usize,
    /// Primo strato delle GPU (`end` senza GPU): la CPU fa gli strati da `first` a qui.
    gpu_first: usize,
    end: usize,
    ctx: usize,
    /// Istante dell'ultima richiesta (TSC), per liberare il PC se il PC del modello sparisce.
    last: u64,
    _mem: Option<file::Resident>,
}

pub(super) static PART: Mutex<Option<Part>> = Mutex::new(None);

/// Parte chiesta ma non ancora caricata (`prepara`: questo PC ha tolto il suo modello e ha
/// detto quanti strati entrano nelle sue GPU): file, PC del modello, istante (TSC).
static PREPARED: Mutex<Option<(String, String, u64)>> = Mutex::new(None);

/// Parte preparata o caricata: file e PC del modello.
pub fn active() -> Option<(String, String)> {
    if let Some((f, c, _)) = PREPARED.try_lock()?.as_ref() {
        return Some((f.clone(), c.clone()));
    }
    PART.try_lock()?.as_ref().map(|p| (p.file.clone(), p.coord.clone()))
}

/// Lavoro del ciclo principale chiesto dal PC del modello.
pub fn run(conn: usize, epoch: u64, kind: http::PartKind) {
    let fail = |e: &str| http::json_response("200 OK", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", http::json_escape(e)));
    let resp = match kind {
        http::PartKind::Prepare(body) => {
            let j = core::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok());
            let s = |k: &str| String::from(j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_str).unwrap_or(""));
            let n = |k: &str| j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_f64).filter(|v| *v > 0.0).map(|v| v as usize);
            crate::section!("Parte di un modello del cluster");
            match prepare(&s("file"), n("contesto").unwrap_or(0), &s("da")) {
                Ok((json, text)) => {
                    crate::info!("{}", text);
                    http::json_response("200 OK", &json)
                }
                Err(e) => {
                    crate::warn!("Parte del modello non preparata: {}", e);
                    fail(&e)
                }
            }
        }
        http::PartKind::Load(body) => {
            let j = core::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok());
            let s = |k: &str| String::from(j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_str).unwrap_or(""));
            let n = |k: &str| j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_f64).filter(|v| *v > 0.0).map(|v| v as usize);
            match load(&s("file"), n("contesto").unwrap_or(0), n("primo"), n("fine"), &s("da")) {
                Ok((json, text)) => {
                    crate::ok!("{}", text);
                    http::json_response("200 OK", &json)
                }
                Err(e) => {
                    crate::warn!("Parte del modello non caricata: {}", e);
                    // Il PC torna al suo modello (il PC del modello non userà questa parte).
                    *PREPARED.lock() = None;
                    *PART.lock() = None;
                    autoload();
                    fail(&e)
                }
            }
        }
        http::PartKind::Step { pos, n, logits, body } => match step(pos, n, logits, &body) {
            Ok(b) => http::response("200 OK", "application/octet-stream", &b),
            Err(e) => fail(&e),
        },
        http::PartKind::Unload => {
            release("richiesta dal PC del modello");
            http::json_response("200 OK", "{\"ok\":true}")
        }
    };
    net::respond(conn, epoch, resp);
}

/// Contesto della parte: quello chiesto dal PC del modello (tutti i PC lo stesso), altrimenti
/// quello nativo fino a 8192.
fn context(c: &allm_llm::model::Config, ctx_req: usize) -> usize {
    let native = c.ctx_train.clamp(512, CTX_MAX);
    (if ctx_req > 0 { ctx_req.clamp(512, native) } else { native.min(8192) }) / 256 * 256
}

/// I file del modello: uno, o tutti i pezzi di un modello diviso in più file (dal primo).
fn model_files(file_name: &str) -> Result<Vec<http::MemFile>, String> {
    let fl = http::FILES.lock();
    let get = |n: &str| fl.iter().find(|f| f.name == n).cloned().ok_or_else(|| format!("{} non è in questo PC", n));
    match http::split_part(file_name) {
        Some((1, n)) => (1..=n).map(|k| get(&http::split_name(file_name, k))).collect(),
        Some(_) => Err(String::from("serve il primo pezzo del modello")),
        None => Ok(alloc::vec![get(file_name)?]),
    }
}

/// Prima del caricamento: toglie il modello di questo PC e dice quanti strati entrano nelle
/// sue GPU con il contesto chiesto, come tappa in mezzo e come ultimo PC (solo l'intestazione
/// del file: conti dei pianificatori, senza leggere i pesi).
fn prepare(file_name: &str, ctx_req: usize, coord: &str) -> Result<(String, String), String> {
    let files = model_files(file_name)?;
    *PART.lock() = None;
    unload_all();
    let (g, _mem) = file::read_headers(&files)?;
    if g.get_str("general.architecture") == Some("qwen4exp") {
        return Err(String::from("Qwen4 non si divide ancora fra i PC"));
    }
    let model = Model::load_range(&g, Some((0, 0)))?;
    let c = &model.cfg;
    let n = c.n_layer;
    if n < 2 {
        return Err(String::from("modello con un solo strato"));
    }
    let ctx = context(c, ctx_req);
    let (mut nv_mid, mut nv_tail, mut amd_mid, mut amd_tail) = (0, 0, 0, 0);
    if crate::nvidia::llm_ready() {
        crate::nvidia::NV_MIN_FIRST.store(1, Ordering::Relaxed);
        nv_tail = crate::nvidia::llm_capacity(&model, ctx, n);
        nv_mid = crate::nvidia::llm_capacity(&model, ctx, n - 1);
        crate::nvidia::NV_MIN_FIRST.store(0, Ordering::Relaxed);
    }
    if crate::amdgpu::ready() {
        amd_tail = crate::amdgpu::llm::capacity(&model, ctx, n, 1);
        amd_mid = crate::amdgpu::llm::capacity(&model, ctx, n - 1, 1);
    }
    *PREPARED.lock() = Some((String::from(file_name), String::from(coord), cpu::rdtsc()));
    let text = format!(
        "Parte di {} per {}: in attesa dei confini (strati che entrano: NVIDIA {} in mezzo, {} con l'uscita; AMD {} e {}; contesto {})",
        file_name, coord, nv_mid, nv_tail, amd_mid, amd_tail, ctx
    );
    let json = format!(
        "{{\"ok\":true,\"strati\":{},\"contesto\":{},\"nvidia_mezzo\":{},\"nvidia_coda\":{},\"amd_mezzo\":{},\"amd_coda\":{}}}",
        n, ctx, nv_mid, nv_tail, amd_mid, amd_tail
    );
    Ok((json, text))
}

/// Carica la parte `first..end` (senza `end`: fino all'ultimo strato, con l'uscita). Risposta
/// JSON con confini e contesto, e il testo per il registro.
fn load(file_name: &str, ctx_req: usize, first_req: Option<usize>, end_req: Option<usize>, coord: &str) -> Result<(String, String), String> {
    let files = model_files(file_name)?;
    let first = first_req.ok_or("confine mancante")?;
    *PART.lock() = None;
    unload_all();
    let keep = (first, end_req.unwrap_or(usize::MAX));
    let (g, mem) = file::read_model_range(&files, Some(keep))?;
    if g.get_str("general.architecture") == Some("qwen4exp") {
        return Err(String::from("Qwen4 non si divide ancora fra i PC"));
    }
    let model = Model::load_range(&g, Some(keep))?;
    let c = &model.cfg;
    let n = c.n_layer;
    let end = end_req.unwrap_or(n).min(n);
    if first < 1 || first >= end {
        return Err(format!("intervallo di strati non valido: {}-{} su {}", first, end, n));
    }
    let want = context(c, ctx_req);
    let cpu_only = CPU_ONLY.swap(false, Ordering::Relaxed);
    crate::nvidia::NV_MIN_FIRST.store(first, Ordering::Relaxed);
    crate::amdgpu::llm::MIN_FIRST.store(first, Ordering::Relaxed);
    let mut note = String::new();
    let stage = if end == n {
        // Ultimo PC: la GPU con l'uscita (NVIDIA con le schede AMD prima, se ci sono).
        let r = if cpu_only { None } else { load_gpu(&model, want, true) };
        match r {
            Some(Ok(g)) if g.cpu_embed() && g.first_layer() >= first => Stage::Tail(Some(g)),
            Some(Ok(_)) => {
                note = String::from("; GPU non usata: strati prima del confine");
                Stage::Tail(None)
            }
            Some(Err(e)) => {
                note = format!("; GPU non usata: {}", e);
                Stage::Tail(None)
            }
            None => Stage::Tail(None),
        }
    } else {
        // In mezzo: la NVIDIA gli ultimi strati dell'intervallo, le schede AMD quelli prima.
        let mut nv = None;
        if !cpu_only && crate::nvidia::llm_ready() {
            match crate::nvidia::llm_load_range(&model, want, end) {
                Ok(g) if g.first_layer >= first => nv = Some(g),
                Ok(_) => note.push_str("; NVIDIA non usata: strati prima del confine"),
                Err(e) => note.push_str(&format!("; NVIDIA non usata: {}", e)),
            }
        }
        let mut amd = None;
        let amd_end = nv.as_ref().map_or(end, |g| g.first_layer);
        if !cpu_only && crate::amdgpu::ready() && amd_end > first {
            match crate::amdgpu::llm::load_layers(&model, want, amd_end, true, first) {
                Ok(a) => amd = Some(a),
                Err(e) => note.push_str(&format!("; AMD non usate: {}", e)),
            }
        }
        Stage::Mid(if amd.is_some() || nv.is_some() { Some(Mid { amd, nv }) } else { None })
    };
    crate::nvidia::NV_MIN_FIRST.store(0, Ordering::Relaxed);
    crate::amdgpu::llm::MIN_FIRST.store(0, Ordering::Relaxed);
    let (gpu_first, ctx, gpu_name) = match &stage {
        Stage::Tail(Some(g)) => (g.first_layer(), g.ctx(), g.name()),
        Stage::Mid(Some(m)) => (m.first_layer(), want, m.name()),
        _ => (end, want, String::new()),
    };
    if ctx != want {
        return Err(format!("contesto {} invece di {}", ctx, want));
    }
    let cpu_layers = gpu_first - first;
    if cpu_ctx(c, ctx, cpu_layers) < ctx {
        return Err(format!("RAM insufficiente per la cache KV di {} strati sulla CPU (contesto {})", cpu_layers, ctx));
    }
    let state = State::with_range(c, ctx, smp::online(), first, gpu_first);
    let out = if end == n { " e l'uscita" } else { "" };
    let dev = match (cpu_layers > 0, gpu_first < end) {
        (true, true) => format!("CPU strati {}-{}, GPU {} strati {}-{}{}", first, gpu_first - 1, gpu_name, gpu_first, end - 1, out),
        (false, _) => format!("GPU {} strati {}-{}{}", gpu_name, first, end - 1, out),
        (true, false) => format!("CPU strati {}-{}{}", first, end - 1, out),
    };
    let text = format!("Parte di {} per {}: {}, contesto {}{}", file_name, coord, dev, ctx, note);
    let json = format!(
        "{{\"ok\":true,\"primo\":{},\"fine\":{},\"contesto\":{},\"strati\":{},\"calcolo\":\"{}\"}}",
        first,
        end,
        ctx,
        n,
        http::json_escape(&dev)
    );
    *PREPARED.lock() = None;
    *PART.lock() = Some(Part {
        file: String::from(file_name),
        coord: String::from(coord),
        model,
        state,
        stage,
        first,
        gpu_first,
        end,
        ctx,
        last: cpu::rdtsc(),
        _mem: mem,
    });
    Ok((json, text))
}

/// Strati della parte per `n` token dalla posizione `pos` (stati residui in `body`, f32 in
/// little endian un token dopo l'altro). Ultimo PC: con `logits` i logit dell'ultimo token
/// (altrimenti niente); in mezzo: gli stati residui dopo l'ultimo strato della parte.
fn step(pos: usize, n: usize, logits: bool, body: &[u8]) -> Result<Vec<u8>, String> {
    let mut g = PART.lock();
    let p = g.as_mut().ok_or("nessuna parte di modello caricata su questo PC")?;
    p.last = cpu::rdtsc();
    let e = p.model.cfg.n_embd;
    if n == 0 || n > CPU_BATCH || body.len() != n * e * 4 {
        return Err(String::from("richiesta non valida"));
    }
    if pos + n > p.ctx {
        return Err(String::from("contesto pieno"));
    }
    let states: Vec<f32> = body.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (par, simd) = (SmpPar, simd());
    let (first, cpu_end) = (p.first, p.gpu_first);
    let tail_cpu = matches!(p.stage, Stage::Tail(None));
    // Strati della CPU.
    let mut cur = states;
    if cpu_end > first {
        p.state.pos = pos;
        if n == 1 {
            p.model.forward_layers_in(&mut p.state, Input::Embd(&cur), first, cpu_end, &par, simd)?;
            if tail_cpu {
                p.model.output_logits(&mut p.state, &par, simd);
            }
            cur = p.state.hidden().to_vec();
        } else {
            let ins: Vec<Input> = cur.chunks(e).map(Input::Embd).collect();
            p.model.forward_batch_range(&mut p.state, &ins, first, cpu_end, logits && tail_cpu, &par, simd)?;
            cur = p.state.batch_hidden_all(0, n, e).to_vec();
        }
    }
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    match &p.stage {
        Stage::Tail(None) => Ok(if logits { bytes(&p.state.logits) } else { Vec::new() }),
        Stage::Tail(Some(g)) => {
            let out: Option<Vec<f32>> = if n == 1 {
                let lg = g.forward_x(&cur, pos)?;
                logits.then(|| lg.to_vec())
            } else if g.batch() >= n {
                g.forward_batch_x(&cur, pos, logits)?.map(|l| l.to_vec())
            } else {
                let mut last = None;
                for t in 0..n {
                    let lg = g.forward_x(&cur[t * e..(t + 1) * e], pos + t)?;
                    if t == n - 1 && logits {
                        last = Some(lg.to_vec());
                    }
                }
                last
            };
            Ok(out.map(|l| bytes(&l)).unwrap_or_default())
        }
        Stage::Mid(None) => Ok(bytes(&cur)),
        Stage::Mid(Some(m)) => {
            let s = if n == 1 {
                m.forward_state(0, Some(&cur), pos)?
            } else if m.batch_size() >= n {
                m.batch_states(&[], Some(&cur), pos, e)?
            } else {
                let mut v = Vec::with_capacity(n * e);
                for t in 0..n {
                    v.extend(m.forward_state(0, Some(&cur[t * e..(t + 1) * e]), pos + t)?);
                }
                v
            };
            Ok(bytes(&s))
        }
    }
}

/// Toglie la parte (o la preparazione) e ricarica l'ultimo modello di questo PC.
fn release(why: &str) {
    let prepared = PREPARED.lock().take();
    let had = PART.lock().take();
    let what = match (&had, &prepared) {
        (Some(p), _) => Some(format!("Parte di {} per {} (strati {}-{})", p.file, p.coord, p.first, p.end - 1)),
        (None, Some((f, c, _))) => Some(format!("Preparazione di {} per {}", f, c)),
        (None, None) => None,
    };
    if let Some(w) = what {
        crate::info!("{} tolta ({}): torna l'ultimo modello di questo PC", w, why);
        drop(had);
        autoload();
    }
}

/// Dal ciclo principale: una parte senza richieste da 30 minuti (il PC del modello si è
/// spento o ha cambiato modello senza avvisare), o preparata e non caricata da 5 minuti, si
/// toglie.
pub fn tick() {
    let idle = PART.try_lock().and_then(|g| g.as_ref().map(|p| cpu::elapsed_us(p.last) > 30 * 60 * 1_000_000));
    if idle == Some(true) {
        release("30 minuti senza richieste");
    }
    let stale = PREPARED.try_lock().and_then(|g| g.as_ref().map(|p| cpu::elapsed_us(p.2) > 5 * 60 * 1_000_000));
    if stale == Some(true) {
        release("preparata e mai caricata");
    }
}
