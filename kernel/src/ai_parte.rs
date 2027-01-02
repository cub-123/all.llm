//! Parte di un modello diviso fra i PC del cluster: questo PC calcola gli strati dal confine
//! `first` fino ai logit, a partire dagli stati residui che manda il PC che ha il modello
//! (`Gpu::Remote` là). La GPU prende gli ultimi strati che entrano, mai prima del confine
//! (`MIN_FIRST` dei pianificatori); la CPU gli strati fra il confine e la GPU, con la cache KV
//! solo per quelli (`State::with_range`). Mentre la parte è caricata questo PC non serve altri
//! modelli; tolta la parte (o dopo 30 minuti senza richieste) torna il suo ultimo modello.

use super::*;
use allm_llm::model::Input;

pub(super) struct Part {
    file: String,
    coord: String,
    model: Model<'static>,
    state: State,
    gpu: Option<Gpu>,
    first: usize,
    /// Primo strato della GPU (`n_layer` senza GPU): la CPU fa gli strati da `first` a qui.
    gpu_first: usize,
    ctx: usize,
    /// Istante dell'ultima richiesta (TSC), per liberare il PC se il PC del modello sparisce.
    last: u64,
    _mem: Option<file::Resident>,
}

pub(super) static PART: Mutex<Option<Part>> = Mutex::new(None);

/// Parte caricata: file e PC del modello.
pub fn active() -> Option<(String, String)> {
    PART.try_lock()?.as_ref().map(|p| (p.file.clone(), p.coord.clone()))
}

/// Lavoro del ciclo principale chiesto dal PC del modello.
pub fn run(conn: usize, epoch: u64, kind: http::PartKind) {
    let resp = match kind {
        http::PartKind::Load(body) => {
            let j = core::str::from_utf8(&body).ok().and_then(|t| json::parse(t).ok());
            let s = |k: &str| String::from(j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_str).unwrap_or(""));
            let n = |k: &str| j.as_ref().and_then(|j| j.get(k)).and_then(Json::as_f64).filter(|v| *v > 0.0).map(|v| v as usize);
            crate::section!("Parte di un modello del cluster");
            match load(&s("file"), n("contesto").unwrap_or(0), n("primo"), &s("da")) {
                Ok((json, text)) => {
                    crate::ok!("{}", text);
                    http::json_response("200 OK", &json)
                }
                Err(e) => {
                    crate::warn!("Parte del modello non caricata: {}", e);
                    http::json_response("200 OK", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", http::json_escape(&e)))
                }
            }
        }
        http::PartKind::Step { pos, n, logits, body } => match step(pos, n, logits, &body) {
            Ok(b) => http::response("200 OK", "application/octet-stream", &b),
            Err(e) => http::json_response("200 OK", &format!("{{\"ok\":false,\"errore\":\"{}\"}}", http::json_escape(&e))),
        },
        http::PartKind::Unload => {
            release("richiesta dal PC del modello");
            http::json_response("200 OK", "{\"ok\":true}")
        }
    };
    net::respond(conn, epoch, resp);
}

/// Carica la parte: `first_req` = confine chiesto (altrimenti dove comincia la GPU; senza GPU
/// a metà). Risposta JSON con il confine e il contesto scelti, e il testo per il registro.
fn load(file_name: &str, ctx_req: usize, first_req: Option<usize>, coord: &str) -> Result<(String, String), String> {
    let f = http::FILES.lock().iter().find(|f| f.name == file_name).cloned().ok_or_else(|| format!("{} non è in questo PC", file_name))?;
    if http::split_part(file_name).is_some() {
        return Err(String::from("i modelli divisi in più file non si dividono ancora fra i PC"));
    }
    *PART.lock() = None;
    unload_all();
    let (g, mem) = file::read_model(core::slice::from_ref(&f))?;
    if g.get_str("general.architecture") == Some("qwen4exp") {
        return Err(String::from("Qwen4 non si divide ancora fra i PC"));
    }
    let model = Model::load(&g)?;
    let c = &model.cfg;
    let n = c.n_layer;
    if n < 2 {
        return Err(String::from("modello con un solo strato"));
    }
    let native = c.ctx_train.clamp(512, CTX_MAX);
    let want = if ctx_req > 0 { ctx_req.clamp(512, native) } else { native.min(8192) } / 256 * 256;
    // GPU dal confine in poi (niente schede AMD prima della NVIDIA: comincerebbero prima).
    let min_first = first_req.unwrap_or(1).clamp(1, n - 1);
    crate::nvidia::NV_MIN_FIRST.store(min_first, Ordering::Relaxed);
    crate::amdgpu::llm::MIN_FIRST.store(min_first, Ordering::Relaxed);
    let mix = NO_MIX.swap(true, Ordering::Relaxed);
    let gpu_res = if CPU_ONLY.swap(false, Ordering::Relaxed) { None } else { load_gpu(&model, want, true) };
    NO_MIX.store(mix, Ordering::Relaxed);
    crate::nvidia::NV_MIN_FIRST.store(0, Ordering::Relaxed);
    crate::amdgpu::llm::MIN_FIRST.store(0, Ordering::Relaxed);
    let (gpu, note) = match gpu_res {
        Some(Ok(g)) if g.cpu_embed() && g.first_layer() >= min_first => (Some(g), String::new()),
        Some(Ok(_)) => (None, String::from("; GPU non usata: strati prima del confine")),
        Some(Err(e)) => (None, format!("; GPU non usata: {}", e)),
        None => (None, String::new()),
    };
    let (gpu_first, ctx) = match &gpu {
        Some(g) => (g.first_layer(), g.ctx()),
        None => (n, want),
    };
    let first = first_req.map_or(if gpu.is_some() { gpu_first } else { (n / 2).max(1) }, |f| f.clamp(1, gpu_first));
    let cpu_layers = gpu_first - first;
    if cpu_ctx(c, ctx, cpu_layers) < ctx {
        return Err(format!("RAM insufficiente per la cache KV di {} strati sulla CPU (contesto {})", cpu_layers, ctx));
    }
    let state = State::with_range(c, ctx, smp::online(), first, gpu_first);
    let dev = match &gpu {
        Some(g) if cpu_layers > 0 => format!("CPU strati {}-{}, GPU {} strati {}-{}", first, gpu_first - 1, g.name(), gpu_first, n - 1),
        Some(g) => format!("GPU {} strati {}-{}", g.name(), first, n - 1),
        None => format!("CPU strati {}-{}", first, n - 1),
    };
    let text = format!("Parte di {} per {}: {} (e l'uscita), contesto {}{}", file_name, coord, dev, ctx, note);
    let json = format!(
        "{{\"ok\":true,\"primo\":{},\"contesto\":{},\"strati\":{},\"calcolo\":\"{}\"}}",
        first,
        ctx,
        n,
        http::json_escape(&dev)
    );
    *PART.lock() = Some(Part {
        file: String::from(file_name),
        coord: String::from(coord),
        model,
        state,
        gpu,
        first,
        gpu_first,
        ctx,
        last: cpu::rdtsc(),
        _mem: mem,
    });
    Ok((json, text))
}

/// Strati della parte per `n` token dalla posizione `pos` (stati residui in `body`, f32 in
/// little endian un token dopo l'altro); con `logits` i logit dell'ultimo token.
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
    let out: Option<Vec<f32>> = if n == 1 {
        let mut cur = states;
        if cpu_end > first {
            p.state.pos = pos;
            p.model.forward_layers_in(&mut p.state, Input::Embd(&cur), first, cpu_end, &par, simd)?;
            cur = p.state.hidden().to_vec();
        }
        match &p.gpu {
            Some(g) => {
                let lg = g.forward_x(&cur, pos)?;
                logits.then(|| lg.to_vec())
            }
            None => {
                p.model.output_logits(&mut p.state, &par, simd);
                logits.then(|| p.state.logits.clone())
            }
        }
    } else {
        let mut cur = states;
        if cpu_end > first {
            p.state.pos = pos;
            let ins: Vec<Input> = cur.chunks(e).map(Input::Embd).collect();
            p.model.forward_batch_range(&mut p.state, &ins, first, cpu_end, logits && p.gpu.is_none(), &par, simd)?;
            if p.gpu.is_some() {
                cur = p.state.batch_hidden_all(0, n, e).to_vec();
            }
        }
        match &p.gpu {
            Some(g) if g.batch() >= n => g.forward_batch_x(&cur, pos, logits)?.map(|l| l.to_vec()),
            Some(g) => {
                let mut last = None;
                for t in 0..n {
                    let lg = g.forward_x(&cur[t * e..(t + 1) * e], pos + t)?;
                    if t == n - 1 && logits {
                        last = Some(lg.to_vec());
                    }
                }
                last
            }
            None => logits.then(|| p.state.logits.clone()),
        }
    };
    Ok(out.map(|l| l.iter().flat_map(|v| v.to_le_bytes()).collect()).unwrap_or_default())
}

/// Toglie la parte e ricarica l'ultimo modello di questo PC.
fn release(why: &str) {
    let had = PART.lock().take();
    if let Some(p) = had {
        crate::info!("Parte di {} per {} tolta ({}): torna l'ultimo modello di questo PC", p.file, p.coord, why);
        drop(p);
        autoload();
    }
}

/// Dal ciclo principale: una parte senza richieste da 30 minuti (il PC del modello si è
/// spento o ha cambiato modello senza avvisare) si toglie.
pub fn tick() {
    let idle = PART.try_lock().and_then(|g| g.as_ref().map(|p| cpu::elapsed_us(p.last) > 30 * 60 * 1_000_000));
    if idle == Some(true) {
        release("30 minuti senza richieste");
    }
}
