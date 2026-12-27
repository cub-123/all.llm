//! Motore di inferenza sulla GPU AMD (Polaris, gfx803).
//!
//! I pesi Q8_0 vengono riordinati dalla CPU (valori int8 allineati, scale in
//! f32) e copiati nella VRAM dalla GPU stessa attraverso l'apertura AGP. Il
//! passo del transformer per un token è una sequenza di programmi OpenCL
//! (`gpu/inferenza.cl`) scritta una volta sola in un "indirect buffer" nella
//! VRAM, con una barriera fra un programma e l'altro: per ogni token la CPU
//! scrive solo posizione e numero del token, poi lancia l'indirect buffer. I
//! logit arrivano direttamente nella RAM di sistema.

use super::*;
use allm_llm::gguf::GgmlType;
use allm_llm::model::{Model, Rope};
use allm_llm::quant::Tensor;

// Zona di controllo nella finestra BAR0 (la CPU la scrive direttamente).
const CTL_PROG: u64 = 240 << 20;
const CTL_IB: u64 = 241 << 20;
const CTL_IB_MAX: u64 = 2 << 20;
const CTL_ARGS: u64 = 243 << 20;
const CTL_ARGS_MAX: u64 = 2 << 20;
const CTL_PARAMS: u64 = 245 << 20;
/// Pesi, cache KV e buffer: dalla fine delle zone di misura del driver.
pub const VRAM_BASE: u64 = 768 << 20;
/// Buffer di appoggio nella RAM di sistema per le copie verso la VRAM.
const STAGING: u64 = 64 << 20;
const ARG_SLOT: usize = 128;
static LAST_TICK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Matrice nella VRAM (offset nella VRAM).
#[derive(Clone, Copy)]
struct Q8 {
    kind: Kind,
    qs: u64,
    sc: u64,
    rows: u32,
    cols: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Q8_0 riordinata: int8 riga dopo riga (qs), scale in f32 (sc).
    Q8,
    /// Q4_K nel formato GGUF (blocchi da 144 byte).
    Q4K,
    /// Q6_K con blocchi allargati a 224 byte.
    Q6K,
    /// F16 nel formato GGUF (righe di half).
    F16,
}

/// Byte nella VRAM di una matrice del modello (per decidere il contesto).
fn vram_size(t: &Tensor) -> u64 {
    let n = (t.rows * t.cols) as u64;
    match t.ty {
        GgmlType::Q8_0 => n + n / 8,
        GgmlType::Q4K => n / 256 * 144,
        GgmlType::Q6K => n / 256 * 224,
        GgmlType::F16 if t.cols % 8 == 0 => n * 2,
        _ => 0,
    }
}

pub struct GpuModel {
    /// Strati di ogni scheda, nell'ordine del calcolo.
    parts: Vec<Part>,
    logits: u64,
    /// Stato residuo nella RAM di sistema: scritto dalla CPU quando calcola i primi
    /// strati, o da una scheda per la successiva.
    sys_x: u64,
    n_embd: usize,
    n_vocab: usize,
    pub ctx: usize,
    /// Strati da `first_layer` in poi sulla GPU; prima (e l'embedding, se `cpu_embed`) sulla CPU.
    pub first_layer: usize,
    pub n_layer: usize,
    pub cpu_embed: bool,
    pub vram_bytes: u64,
    pub upload_ms: u64,
    pub dispatches: usize,
}

/// VRAM occupata dal modello caricato su ogni scheda (pesi, cache KV, buffer).
pub static MODEL_VRAM: [core::sync::atomic::AtomicU64; MAX_CARDS] = [const { core::sync::atomic::AtomicU64::new(0) }; MAX_CARDS];

impl Drop for GpuModel {
    fn drop(&mut self) {
        for v in &MODEL_VRAM {
            v.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        crate::phys::free(self.logits, (self.n_vocab as u64 * 4).div_ceil(4096) * 4096);
        crate::phys::free(self.sys_x, (self.n_embd as u64 * 4).div_ceil(4096) * 4096);
    }
}

/// Argomenti di un programma con l'allineamento di OpenCL (puntatori a 8 byte).
struct Args(Vec<u8>);

impl Args {
    fn new() -> Args {
        Args(Vec::new())
    }
    fn ptr(mut self, v: u64) -> Args {
        while self.0.len() % 8 != 0 {
            self.0.push(0);
        }
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u(mut self, v: u32) -> Args {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f(mut self, v: f32) -> Args {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// Costruzione dell'indirect buffer: un lancio per programma, poi la barriera.
struct Builder {
    fb: u64,
    ib: Vec<u32>,
    args: Vec<u8>,
    calls: usize,
}

impl Builder {
    fn call(&mut self, name: &str, args: Args, groups: u32) -> Result<(), String> {
        let k = cl_kernel(name)?;
        if args.0.len() as u32 != k.kernarg_size {
            return Err(format!("{}: {} byte di argomenti invece di {}", name, args.0.len(), k.kernarg_size));
        }
        let karg = self.fb + CTL_ARGS + self.args.len() as u64;
        let mut a = args.0;
        a.resize(ARG_SLOT, 0);
        self.args.extend_from_slice(&a);
        let user = user_sgprs(&k, karg, name)?;
        let pgm = self.fb + CTL_PROG + k.entry;
        let rsrc2 = (k.rsrc2 & !(0x1ff << 15)) | (k.lds.div_ceil(512) << 15);
        let ib = &mut self.ib;
        let mut set_sh = |reg: u32, vals: &[u32]| {
            ib.push(pkt3(PKT3_SET_SH_REG, vals.len() as u32));
            ib.push(reg - SH_REG_START);
            ib.extend_from_slice(vals);
        };
        set_sh(COMPUTE_PGM_LO, &[(pgm >> 8) as u32, (pgm >> 40) as u32]);
        set_sh(COMPUTE_PGM_RSRC1, &[k.rsrc1, rsrc2]);
        set_sh(COMPUTE_USER_DATA_0, &user);
        self.ib.extend_from_slice(&[pkt3(PKT3_DISPATCH_DIRECT, 3), groups.max(1), 1, 1, 1]);
        // Barriera: il CP aspetta la fine del lancio (CS_PARTIAL_FLUSH), poi vengono
        // invalidate la cache L1 dei CU e la cache scalare (K$): i dati nuovi sono
        // nella L2, comune a tutti. Senza la K$ un programma che legge con istruzioni
        // scalari (indirizzo uguale per tutto il gruppo) vede i dati del lancio precedente.
        self.ib.extend_from_slice(&[pkt3(PKT3_EVENT_WRITE, 0), 7 | (4 << 8)]);
        self.ib.extend_from_slice(&[pkt3(PKT3_ACQUIRE_MEM, 5), (1 << 22) | (1 << 27), 0xffff_ffff, 0xff, 0, 0, 0x0a]);
        self.calls += 1;
        Ok(())
    }
}

const PKT3_EVENT_WRITE: u32 = 0x46;
const PKT3_INDIRECT_BUFFER: u32 = 0x3f;

/// Registri utente secondo il descrittore (ABI HSA): segmento privato, argomenti.
fn user_sgprs(k: &ClKernel, kernarg: u64, name: &str) -> Result<Vec<u32>, String> {
    let mut user = Vec::new();
    for (bit, n) in [(0, 4), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 1)] {
        if k.props & (1 << bit) != 0 {
            if bit == 3 {
                user.extend_from_slice(&[kernarg as u32, (kernarg >> 32) as u32]);
            } else if bit == 1 || bit == 6 {
                return Err(format!("{}: registri utente non gestiti ({:#x})", name, k.props));
            } else {
                user.extend(core::iter::repeat_n(0, n));
            }
        }
    }
    if user.len() as u32 != (k.rsrc2 >> 1) & 0x1f {
        return Err(format!("{}: {} registri utente invece di {}", name, user.len(), (k.rsrc2 >> 1) & 0x1f));
    }
    Ok(user)
}

/// Copie dalla RAM di sistema alla VRAM fatte dalla GPU (programma "copia").
struct Uploader<'a> {
    t: &'a Target,
    staging: u64,
    bytes: u64,
}

impl Uploader<'_> {
    fn stage(&self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.staging as *mut u8, STAGING as usize) }
    }
    /// Copia i primi `len` byte del buffer di appoggio all'offset `dst` della VRAM.
    fn flush(&mut self, dst: u64, len: usize) -> Result<(), String> {
        let len16 = len.div_ceil(16);
        crate::arch::cpu::wbinvd();
        let args = Args::new().ptr(self.staging).ptr(self.t.fb_base + dst).u(len16 as u32);
        cl_dispatch(self.t, "copia", &args.0, (len16 as u32).div_ceil(256))?;
        self.bytes += len as u64;
        Ok(())
    }
    fn bytes(&mut self, dst: u64, data: &[u8]) -> Result<(), String> {
        for (i, ch) in data.chunks(STAGING as usize).enumerate() {
            self.stage()[..ch.len()].copy_from_slice(ch);
            self.flush(dst + (i as u64) * STAGING, ch.len())?;
        }
        Ok(())
    }
    fn floats(&mut self, dst: u64, v: &[f32]) -> Result<(), String> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(dst, &b)
    }
    /// Una matrice del modello nella VRAM, nel formato adatto alla GPU.
    fn matrix(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        match t.ty {
            GgmlType::Q8_0 => self.q8(alloc, t),
            GgmlType::Q4K => self.raw(alloc, t, Kind::Q4K),
            GgmlType::F16 if t.cols % 8 == 0 => self.raw(alloc, t, Kind::F16),
            GgmlType::Q6K => self.q6k(alloc, t),
            other => Err(format!("formato {:?} non ancora supportato sulla GPU (Q8_0, Q4_K, Q6_K, F16)", other)),
        }
    }

    /// Q4_K (blocchi da 144 byte) e F16: già allineati a 16, la GPU li copia
    /// direttamente dal file nella RAM, senza appoggio.
    fn raw(&mut self, alloc: &mut Alloc, t: &Tensor, kind: Kind) -> Result<Q8, String> {
        let len = t.data.len() as u64;
        let at = alloc.take(len + 256)?;
        let src = t.data.as_ptr() as u64;
        if src % 16 != 0 || src + len > AGP_END {
            self.bytes(at, t.data)?;
        } else {
            crate::arch::cpu::wbinvd();
            let len16 = len / 16;
            let mut done = 0u64;
            // Lanci da al massimo 256 MiB (numero di gruppi contenuto).
            while done < len16 {
                let n = (len16 - done).min(16 << 20);
                let args = Args::new().ptr(src + done * 16).ptr(self.t.fb_base + at + done * 16).u(n as u32);
                cl_dispatch(self.t, "copia", &args.0, (n as u32).div_ceil(256))?;
                done += n;
            }
            self.bytes += len;
        }
        Ok(Q8 { kind, qs: at, sc: 0, rows: t.rows as u32, cols: t.cols as u32 })
    }

    /// Q6_K: blocchi da 210 byte allargati a 224 (letture allineate a 16).
    fn q6k(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        let blocks = t.data.len() / 210;
        let at = alloc.take(blocks as u64 * 224 + 256)?;
        let per = STAGING as usize / 224;
        let mut b0 = 0;
        while b0 < blocks {
            let n = per.min(blocks - b0);
            {
                let st = self.stage();
                for i in 0..n {
                    st[i * 224..i * 224 + 210].copy_from_slice(&t.data[(b0 + i) * 210..(b0 + i + 1) * 210]);
                    st[i * 224 + 210..i * 224 + 224].fill(0);
                }
            }
            self.flush(at + (b0 * 224) as u64, n * 224)?;
            b0 += n;
        }
        Ok(Q8 { kind: Kind::Q6K, qs: at, sc: 0, rows: t.rows as u32, cols: t.cols as u32 })
    }

    /// Q8_0 dal formato GGUF (blocchi da 34 byte) al formato riordinato.
    fn q8(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        let (rows, cols) = (t.rows, t.cols);
        let nb = cols / 32;
        let qs = alloc.take((rows * cols) as u64 + 256)?;
        let sc = alloc.take((rows * nb * 4) as u64 + 256)?;
        let row_bytes = nb * 34;
        let chunk = (STAGING as usize / cols).max(1);
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            let src = &t.data[r0 * row_bytes..(r0 + n) * row_bytes];
            {
                let st = self.stage();
                for (i, blk) in src.chunks(34).enumerate() {
                    st[i * 32..i * 32 + 32].copy_from_slice(&blk[2..34]);
                }
            }
            self.flush(qs + (r0 * cols) as u64, n * cols)?;
            {
                let st = self.stage();
                for (i, blk) in src.chunks(34).enumerate() {
                    let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    st[i * 4..i * 4 + 4].copy_from_slice(&d.to_le_bytes());
                }
            }
            self.flush(sc + (r0 * nb * 4) as u64, n * nb * 4)?;
            r0 += n;
        }
        Ok(Q8 { kind: Kind::Q8, qs, sc, rows: rows as u32, cols: cols as u32 })
    }
}

struct Alloc {
    next: u64,
    end: u64,
}

impl Alloc {
    fn take(&mut self, len: u64) -> Result<u64, String> {
        let at = self.next.div_ceil(256) * 256;
        if at + len > self.end {
            return Err(format!("VRAM insufficiente: servono altri {} MiB", (at + len - self.end) >> 20));
        }
        self.next = at + len;
        Ok(at)
    }
}

/// Limite di strati sulla GPU per le prove (0 = automatico), dal passo "strati-N".
pub static MAX_LAYERS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Byte nella VRAM di uno strato (matrici e vettori), `None` se un formato non è supportato.
fn layer_size(l: &allm_llm::model::Layer) -> Option<u64> {
    let mut n = 0;
    for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
        let s = vram_size(w);
        if s == 0 {
            return None;
        }
        n += s + 512;
    }
    let bias: usize = [&l.q_bias, &l.k_bias, &l.v_bias].iter().map(|b| b.as_ref().map_or(0, |v| v.len() + 16)).sum();
    Some(n + ((l.attn_norm.len() + l.ffn_norm.len() + bias) as u64 + 512) * 4 + 1024)
}

/// Limite di schede per l'inferenza nelle prove (0 = tutte quelle pronte), dal passo "schede-N".
pub static MAX_GPUS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Strati di una scheda: da `first` a `last` escluso.
struct Part {
    card: usize,
    ib_dwords: u32,
    first: usize,
    last: usize,
}

/// Dove va lo stato alla fine della parte di una scheda.
#[derive(Clone, Copy)]
enum Out {
    /// Ultima scheda: norma finale e logit nella RAM di sistema.
    Logits(u64),
    /// Stato residuo nella RAM di sistema, per la scheda successiva.
    State(u64),
}

/// Divisione del modello: posizioni della cache KV, embedding sulla CPU e strati per scheda.
struct Plan {
    ctx: usize,
    cpu_embed: bool,
    /// (scheda, primo strato, ultimo strato escluso), nell'ordine del calcolo.
    parts: Vec<(usize, usize, usize)>,
}

/// Strati assegnati a ritroso: l'ultima scheda prende l'uscita e gli ultimi strati,
/// le precedenti gli strati prima. Con `embed` la prima scheda tiene anche
/// l'embedding e la divisione riesce solo se tutti gli strati entrano.
#[allow(clippy::too_many_arguments)]
fn assign(
    cards: &[(usize, u64)],
    layers: &[Option<u64>],
    ctx: u64,
    kv_dim: u64,
    head_dim: u64,
    out_w: u64,
    embed: Option<u64>,
    max_layers: usize,
) -> Option<(usize, Vec<(usize, usize, usize)>)> {
    let n = layers.len();
    let mut idx = n;
    let mut parts = Vec::new();
    for (ci, &(card, avail)) in cards.iter().enumerate().rev() {
        let mut budget = avail.saturating_sub(ctx * head_dim * 4 + (1 << 20));
        if ci + 1 == cards.len() {
            budget = budget.checked_sub(out_w + 4096)?;
        }
        if ci == 0 {
            if let Some(e) = embed {
                budget = budget.checked_sub(e)?;
            }
        }
        let hi = idx;
        while idx > 0 && n - idx < max_layers {
            let Some(w) = layers[idx - 1] else { break };
            let need = w + ctx * kv_dim * 4;
            if need > budget {
                break;
            }
            budget -= need;
            idx -= 1;
        }
        // Una scheda senza strati serve solo se ha l'uscita (o l'embedding all'inizio).
        if idx < hi || ci + 1 == cards.len() || (ci == 0 && embed.is_some()) {
            parts.push((card, idx, hi));
        }
        if layers.get(idx.wrapping_sub(1)).is_some_and(|l| l.is_none()) {
            break;
        }
    }
    parts.reverse();
    if embed.is_some() && idx > 0 {
        return None;
    }
    Some((idx, parts))
}

fn plan(m: &Model, ctx: usize, exact: bool, cards: &[(usize, u64)]) -> Result<Plan, String> {
    let c = &m.cfg;
    let n = c.n_layer;
    let tied = m.output.data.as_ptr() == m.tok_embd.data.as_ptr();
    let out_w = vram_size(&m.output);
    if out_w == 0 {
        return Err(format!("formato {:?} dell'uscita non ancora supportato sulla GPU (Q8_0, Q4_K, Q6_K)", m.output.ty));
    }
    let layers: Vec<Option<u64>> = m.layers.iter().map(layer_size).collect();
    let kv_dim = (c.n_head_kv * c.head_dim) as u64;
    let hd = c.head_dim as u64;
    let max_layers = match MAX_LAYERS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => n,
        k => k.min(n),
    };
    let want_ctx = (ctx / 256 * 256).max(256);
    // 1) Tutto sulla GPU, con il minor numero di schede: prima con il contesto chiesto,
    //    poi con meno posizioni (fino a 4096).
    if max_layers == n && layers.iter().all(|l| l.is_some()) {
        let embd = vram_size(&m.tok_embd);
        let mut tries = Vec::new();
        let mut cx = want_ctx;
        while cx >= want_ctx.min(4096) {
            tries.push(cx);
            cx -= 256;
        }
        for pass in [&tries[..1], &tries[1..]] {
            for &cx in pass {
                for k in 1..=cards.len() {
                    // Con una scheda sola e i pesi condivisi l'embedding è la matrice dell'uscita.
                    let e = if k == 1 && tied { 0 } else { embd };
                    if embd == 0 {
                        continue;
                    }
                    if let Some((0, parts)) = assign(&cards[..k], &layers, cx as u64, kv_dim, hd, out_w, Some(e), n) {
                        return Ok(Plan { ctx: cx, cpu_embed: false, parts });
                    }
                }
            }
        }
    }
    // 2) Altrimenti la CPU fa l'embedding e i primi strati, le schede gli ultimi, con al
    //    massimo 8192 posizioni (più strati sulle schede) salvo un contesto chiesto.
    let want_ctx = if exact { want_ctx } else { want_ctx.min(8192) };
    match assign(cards, &layers, want_ctx as u64, kv_dim, hd, out_w, None, max_layers) {
        Some((first, parts)) if first < n => Ok(Plan { ctx: want_ctx, cpu_embed: true, parts }),
        _ => Err(String::from("il modello non entra nella VRAM nemmeno in parte")),
    }
}

/// Carica i pesi nella VRAM delle GPU pronte e prepara il passo per token. Il modello
/// è diviso a strati: ogni scheda calcola i suoi e passa lo stato residuo alla
/// successiva attraverso la RAM di sistema. Se non ci sta tutto, le schede prendono
/// gli ultimi strati e l'uscita; embedding e primi strati restano alla CPU.
pub fn load(m: &Model, ctx: usize, exact: bool) -> Result<GpuModel, String> {
    let t0 = crate::arch::cpu::rdtsc();
    check_dims(m)?;
    let cards = cards_ready()?;
    let p = plan(m, ctx, exact, &cards)?;
    load_plan(m, p, true, t0)
}

/// Solo strati, senza uscita, per una GPU di un'altra marca che fa gli strati successivi e
/// l'uscita (la NVIDIA, che parte dallo stato residuo): gli strati prima di `end` che entrano
/// nelle schede AMD pronte, gli ultimi possibili. Alla fine lo stato residuo resta nella RAM
/// di sistema (`forward_state`). Embedding sulla prima scheda se entrano tutti gli strati da
/// 0, altrimenti la CPU fa embedding e primi strati.
pub fn load_layers(m: &Model, ctx: usize, end: usize) -> Result<GpuModel, String> {
    let t0 = crate::arch::cpu::rdtsc();
    check_dims(m)?;
    let cards = cards_ready()?;
    let c = &m.cfg;
    let layers: Vec<Option<u64>> = m.layers[..end].iter().map(layer_size).collect();
    let (kv_dim, hd) = ((c.n_head_kv * c.head_dim) as u64, c.head_dim as u64);
    let ctx = ctx / 256 * 256;
    let embd = vram_size(&m.tok_embd);
    let with_embed = if embd > 0 { assign(&cards, &layers, ctx as u64, kv_dim, hd, 0, Some(embd), end) } else { None };
    let mut p = match with_embed {
        Some((0, parts)) => Plan { ctx, cpu_embed: false, parts },
        _ => match assign(&cards, &layers, ctx as u64, kv_dim, hd, 0, None, end) {
            Some((first, parts)) if first < end => Plan { ctx, cpu_embed: true, parts },
            _ => return Err(String::from("nessuno strato entra nelle schede AMD")),
        },
    };
    // Schede senza strati: senza uscita non servono (tranne la prima con l'embedding).
    let embed_card = if p.cpu_embed { None } else { p.parts.first().map(|x| x.0) };
    p.parts.retain(|x| x.1 < x.2 || Some(x.0) == embed_card);
    if p.parts.is_empty() {
        return Err(String::from("nessuno strato entra nelle schede AMD"));
    }
    load_plan(m, p, false, t0)
}

fn check_dims(m: &Model) -> Result<(), String> {
    let c = &m.cfg;
    // Finestra, strati senza RoPE, gate, norme dopo i blocchi, softcap (Muse-Glimmer): non
    // ancora nei programmi della GPU AMD.
    if c.embd_norm || c.swa > 0 || c.rope_swa_only || c.logit_scale != 1.0 || c.softcap > 0.0
        || m.layers.iter().any(|l| l.attn_gate.is_some() || l.attn_post_norm.is_some() || l.ffn_post_norm.is_some())
    {
        return Err(format!("architettura {} non ancora supportata sulla GPU AMD", c.arch));
    }
    if c.head_dim > 128 || c.head_dim % 8 != 0 || c.n_embd % 256 != 0 || c.n_ff % 256 != 0 {
        return Err(String::from("dimensioni del modello non gestite sulla GPU"));
    }
    Ok(())
}

/// Schede pronte per l'inferenza e VRAM a disposizione di ciascuna.
fn cards_ready() -> Result<Vec<(usize, u64)>, String> {
    let mut cards = Vec::new();
    for i in ready_cards() {
        let t = target_of(i)?;
        if t.regs.r(CP_MEC_CNTL) & (1 << 30) != 0 {
            continue;
        }
        if !agp_on(i) {
            enable_system_memory(&t)?;
        }
        let vram_end = ((t.regs.r(CONFIG_MEMSIZE) as u64) << 20).saturating_sub(16 << 20);
        cards.push((i, vram_end.saturating_sub(VRAM_BASE).saturating_sub(64 << 20)));
    }
    if cards.is_empty() {
        return Err(String::from("GPU non pronta (motore di calcolo fermo)"));
    }
    Ok(cards)
}

/// Carica i pesi secondo la divisione `p`; con `logits` l'ultima scheda fa l'uscita,
/// altrimenti lascia lo stato residuo nella RAM di sistema.
fn load_plan(m: &Model, p: Plan, logits_out: bool, t0: u64) -> Result<GpuModel, String> {
    let c = &m.cfg;
    let n = c.n_layer;
    let staging = crate::phys::alloc(STAGING, 2 << 20, Some(AGP_END)).ok_or("RAM per il buffer di appoggio non disponibile")?;
    let n_vocab = m.output.rows;
    let logits_len = (n_vocab as u64 * 4).div_ceil(4096) * 4096;
    let x_len = (c.n_embd as u64 * 4).div_ceil(4096) * 4096;
    let (logits, sys_x) = match (crate::phys::alloc(logits_len, 4096, Some(AGP_END)), crate::phys::alloc(x_len, 4096, Some(AGP_END))) {
        (Some(l), Some(x)) => (l, x),
        (l, x) => {
            l.map(|p| crate::phys::free(p, logits_len));
            x.map(|p| crate::phys::free(p, x_len));
            crate::phys::free(staging, STAGING);
            return Err(String::from("RAM per i logit non disponibile"));
        }
    };
    // Le schede scrivono e leggono lo stato senza avvisare le cache della CPU.
    crate::arch::cpu::clflush_range(sys_x, x_len);
    let mut g = GpuModel {
        parts: Vec::new(),
        logits,
        sys_x,
        n_embd: c.n_embd,
        n_vocab,
        ctx: p.ctx,
        first_layer: p.parts.first().map_or(n, |x| x.1),
        n_layer: n,
        cpu_embed: p.cpu_embed,
        vram_bytes: 0,
        upload_ms: 0,
        dispatches: 0,
    };
    let last = p.parts.len() - 1;
    for (pi, &(card, first, end)) in p.parts.iter().enumerate() {
        let res = target_of(card).and_then(|t| {
            let vram_end = ((t.regs.r(CONFIG_MEMSIZE) as u64) << 20).saturating_sub(16 << 20);
            let mut alloc = Alloc { next: VRAM_BASE, end: vram_end };
            let input = if pi == 0 && !p.cpu_embed { None } else { Some(sys_x) };
            let out = if pi == last && logits_out { Out::Logits(logits) } else { Out::State(sys_x) };
            let r = build(m, p.ctx, &t, &mut alloc, staging, first, end, input, out);
            MODEL_VRAM[card].store(alloc.next - VRAM_BASE, core::sync::atomic::Ordering::Relaxed);
            g.vram_bytes += alloc.next - VRAM_BASE;
            r
        });
        match res {
            Ok((ib_dwords, calls)) => {
                g.dispatches += calls;
                g.parts.push(Part { card, ib_dwords, first, last: end });
            }
            Err(e) => {
                crate::phys::free(staging, STAGING);
                // `g` libera logit, stato e VRAM contata.
                return Err(if p.parts.len() > 1 { format!("scheda {}: {}", card, e) } else { e });
            }
        }
    }
    crate::phys::free(staging, STAGING);
    g.upload_ms = crate::arch::cpu::elapsed_us(t0) / 1000;
    Ok(g)
}

#[allow(clippy::too_many_arguments)]
fn build(
    m: &Model,
    ctx: usize,
    t: &Target,
    alloc: &mut Alloc,
    staging: u64,
    first: usize,
    last: usize,
    sys_x: Option<u64>,
    out: Out,
) -> Result<(u32, usize), String> {
    let c = &m.cfg;
    let mut up = Uploader { t, staging, bytes: 0 };
    let fb = t.fb_base;
    let q_dim = c.n_head * c.head_dim;
    let kv_dim = c.n_head_kv * c.head_dim;
    // Buffer di lavoro.
    let mut buf = |n: usize| alloc.take((n as u64 * 4).max(16) + 64);
    let x = buf(c.n_embd)?;
    let xb = buf(c.n_embd.max(q_dim))?;
    let xb2 = buf(c.n_embd)?;
    let q = buf(q_dim)?;
    let k = buf(kv_dim)?;
    let v = buf(kv_dim)?;
    let att_out = buf(q_dim)?;
    // Attenzione in blocchi da 256 posizioni: risultati parziali per testa e blocco.
    let nch = ctx / 256;
    let part_o = buf(c.n_head * nch * c.head_dim)?;
    let part_ms = buf(c.n_head * nch * 2)?;
    let hb = buf(c.n_ff)?;
    let hb2 = buf(c.n_ff)?;
    let rope = alloc.take((ctx * c.head_dim * 4) as u64)?;
    let kv_layer = (ctx * kv_dim * 2) as u64;
    let gpu_layers = (last - first) as u64;
    let kc = alloc.take(kv_layer * gpu_layers)?;
    let vc = alloc.take(kv_layer * gpu_layers)?;
    // Tabella RoPE: (cos, sin) per posizione e coppia, come la CPU.
    let mut table = Vec::with_capacity(ctx * c.head_dim);
    for pos in 0..ctx {
        for i in 0..c.head_dim / 2 {
            let (co, si) = allm_llm::model::rope_cos_sin_f(c.rope_theta, c.head_dim, pos, i, &c.rope_factors);
            table.push(co);
            table.push(si);
        }
    }
    up.floats(rope, &table)?;
    drop(table);
    // Pesi.
    let vec_f32 = |alloc: &mut Alloc, up: &mut Uploader, v: &[f32]| -> Result<u64, String> {
        let at = alloc.take(v.len() as u64 * 4 + 64)?;
        up.floats(at, v)?;
        Ok(at)
    };
    // Embedding sulla GPU solo se lo fa lei; altrimenti lo stato arriva dalla CPU.
    let tok = if sys_x.is_none() { Some(up.matrix(alloc, &m.tok_embd)?) } else { None };
    // Uscita solo sull'ultima scheda.
    let output = match (out, tok) {
        (Out::State(_), _) => None,
        (Out::Logits(_), Some(tk)) if m.output.data.as_ptr() == m.tok_embd.data.as_ptr() => Some(tk),
        (Out::Logits(_), _) => Some(up.matrix(alloc, &m.output)?),
    };
    let out_norm = if output.is_some() { vec_f32(alloc, &mut up, &m.out_norm)? } else { 0 };

    let mut b = Builder { fb, ib: Vec::new(), args: Vec::new(), calls: 0 };
    let set_sh = |ib: &mut Vec<u32>, reg: u32, vals: &[u32]| {
        ib.push(pkt3(PKT3_SET_SH_REG, vals.len() as u32));
        ib.push(reg - SH_REG_START);
        ib.extend_from_slice(vals);
    };
    set_sh(&mut b.ib, COMPUTE_START_X, &[0, 0, 0]);
    set_sh(&mut b.ib, COMPUTE_NUM_THREAD_X, &[256, 1, 1]);
    set_sh(&mut b.ib, COMPUTE_RESOURCE_LIMITS, &[0]);
    set_sh(&mut b.ib, COMPUTE_STATIC_THREAD_MGMT_SE0, &[0xffff_ffff, 0xffff_ffff]);
    set_sh(&mut b.ib, COMPUTE_TMPRING_SIZE, &[0]);
    set_sh(&mut b.ib, COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xffff_ffff, 0xffff_ffff]);
    let a = |off: u64| fb + off;
    let params = a(CTL_PARAMS);
    let matvec = |b: &mut Builder, w: &Q8, src: u64, dst_addr: u64| -> Result<(), String> {
        match w.kind {
            Kind::Q8 => b.call(
                "matvec_q8_0r",
                Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(a(src)).ptr(dst_addr).u(w.rows).u(w.cols),
                w.rows.div_ceil(4),
            ),
            Kind::Q4K | Kind::Q6K | Kind::F16 => {
                // Thread per riga (potenza di 2, al massimo una wave): 4 per blocco
                // nei formati K, uno ogni 8 valori in F16.
                let per_row = if w.kind == Kind::F16 { w.cols / 8 } else { w.cols / 256 * 4 };
                let lpr = per_row.next_power_of_two().clamp(4, 64);
                // 4 wave per gruppo, 64/lpr gruppi di thread per wave, 4 righe ciascuno.
                let rows_per_group = 4 * (64 / lpr) * 4;
                b.call(
                    match w.kind {
                        Kind::Q4K => "matvec_q4_k",
                        Kind::Q6K => "matvec_q6_k",
                        _ => "matvec_f16",
                    },
                    Args::new().ptr(a(w.qs)).ptr(a(src)).ptr(dst_addr).u(w.rows).u(w.cols).u(lpr),
                    w.rows.div_ceil(rows_per_group),
                )
            }
        }
    };
    let g256 = |n: usize| (n as u32).div_ceil(256);
    match (tok, sys_x) {
        (Some(tok), _) => match tok.kind {
            Kind::Q8 => b.call("embed_q8_0r", Args::new().ptr(a(tok.qs)).ptr(a(tok.sc)).ptr(a(x)).ptr(params).u(c.n_embd as u32), g256(c.n_embd))?,
            Kind::Q4K => b.call("embed_q4_k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(params).u(c.n_embd as u32), g256(c.n_embd))?,
            Kind::Q6K => b.call("embed_q6_k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(params).u(c.n_embd as u32), g256(c.n_embd))?,
            Kind::F16 => return Err(String::from("embedding F16 sulla GPU non ancora supportato")),
        },
        // Stato residuo calcolato dalla CPU (embedding e primi strati), dalla RAM di sistema.
        (None, Some(sx)) => b.call("copia", Args::new().ptr(sx).ptr(a(x)).u((c.n_embd / 4) as u32), g256(c.n_embd / 4))?,
        (None, None) => return Err(String::from("né embedding né stato dalla CPU")),
    }
    for (l, layer) in m.layers.iter().enumerate().take(last).skip(first) {
        let wq = up.matrix(alloc, &layer.wq)?;
        let wk = up.matrix(alloc, &layer.wk)?;
        let wv = up.matrix(alloc, &layer.wv)?;
        let wo = up.matrix(alloc, &layer.wo)?;
        let wg = up.matrix(alloc, &layer.w_gate)?;
        let wu = up.matrix(alloc, &layer.w_up)?;
        let wd = up.matrix(alloc, &layer.w_down)?;
        let attn_norm = vec_f32(alloc, &mut up, &layer.attn_norm)?;
        let ffn_norm = vec_f32(alloc, &mut up, &layer.ffn_norm)?;
        let qn = match &layer.q_norm {
            Some(v) => a(vec_f32(alloc, &mut up, v)?),
            None => 0,
        };
        let kn = match &layer.k_norm {
            Some(v) => a(vec_f32(alloc, &mut up, v)?),
            None => 0,
        };
        let gl = (l - first) as u64;
        let (kcl, vcl) = (a(kc + gl * kv_layer), a(vc + gl * kv_layer));
        b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(attn_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matvec(&mut b, &wq, xb, a(q))?;
        matvec(&mut b, &wk, xb, a(k))?;
        matvec(&mut b, &wv, xb, a(v))?;
        // Bias di Q, K, V (Qwen2/Qwen2.5).
        for (dst, bias) in [(q, &layer.q_bias), (k, &layer.k_bias), (v, &layer.v_bias)] {
            if let Some(bv) = bias {
                let at = vec_f32(alloc, &mut up, bv)?;
                b.call("add", Args::new().ptr(a(dst)).ptr(a(at)).u(bv.len() as u32), g256(bv.len()))?;
            }
        }
        b.call(
            "qk_rope",
            Args::new()
                .ptr(a(q))
                .ptr(a(k))
                .ptr(a(v))
                .ptr(qn)
                .ptr(kn)
                .ptr(a(rope))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(params)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .u(c.head_dim as u32)
                .u((c.rope == Rope::Neox) as u32)
                .f(c.rms_eps),
            (c.n_head + c.n_head_kv) as u32,
        )?;
        b.call(
            "attn_part",
            Args::new()
                .ptr(a(q))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(a(part_o))
                .ptr(a(part_ms))
                .ptr(params)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .u(c.head_dim as u32)
                .u(nch as u32)
                .f(1.0 / libm_sqrt(c.head_dim as f32)),
            (c.n_head * nch) as u32,
        )?;
        b.call(
            "attn_combine",
            Args::new().ptr(a(part_o)).ptr(a(part_ms)).ptr(a(att_out)).ptr(params).u(c.head_dim as u32).u(nch as u32),
            c.n_head as u32,
        )?;
        matvec(&mut b, &wo, att_out, a(xb2))?;
        b.call("add", Args::new().ptr(a(x)).ptr(a(xb2)).u(c.n_embd as u32), g256(c.n_embd))?;
        b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(ffn_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matvec(&mut b, &wg, xb, a(hb))?;
        matvec(&mut b, &wu, xb, a(hb2))?;
        b.call("swiglu", Args::new().ptr(a(hb)).ptr(a(hb2)).u(c.n_ff as u32), g256(c.n_ff))?;
        matvec(&mut b, &wd, hb, a(xb2))?;
        b.call("add", Args::new().ptr(a(x)).ptr(a(xb2)).u(c.n_embd as u32), g256(c.n_embd))?;
    }
    match (out, output) {
        (Out::Logits(logits), Some(output)) => {
            b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(out_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
            // I logit vanno direttamente nella RAM di sistema (indirizzo fisico = indirizzo GPU).
            matvec(&mut b, &output, xb, logits)?;
        }
        // Stato residuo nella RAM di sistema per la scheda successiva.
        (Out::State(sx), _) => b.call("copia", Args::new().ptr(a(x)).ptr(sx).u((c.n_embd / 4) as u32), g256(c.n_embd / 4))?,
        (Out::Logits(_), None) => return Err(String::from("uscita mancante")),
    }
    if b.ib.len() as u64 * 4 > CTL_IB_MAX || b.args.len() as u64 > CTL_ARGS_MAX {
        return Err(String::from("troppi lanci per la zona di controllo"));
    }
    vram_write(t, CTL_PROG, cl_code());
    vram_write(t, CTL_ARGS, &b.args);
    let ib_bytes: Vec<u8> = b.ib.iter().flat_map(|w| w.to_le_bytes()).collect();
    vram_write(t, CTL_IB, &ib_bytes);
    Ok((b.ib.len() as u32, b.calls))
}

fn libm_sqrt(x: f32) -> f32 {
    // Newton su f32: basta per la scala dell'attenzione.
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = x;
    for _ in 0..30 {
        g = 0.5 * (g + x / g);
    }
    g
}

impl GpuModel {
    /// Strati successivi e uscita a partire dallo stato residuo `x` calcolato dalla
    /// CPU (modello diviso): restituisce i logit.
    pub fn forward_x(&self, x: &[f32], pos: usize) -> Result<&[f32], String> {
        if x.len() < self.n_embd {
            return Err(String::from("stato residuo troppo corto"));
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(self.sys_x as *mut f32, self.n_embd) };
        dst.copy_from_slice(&x[..self.n_embd]);
        // La GPU non avvisa le cache della CPU: lo stato va in RAM prima del lancio.
        crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        self.forward(0, pos)
    }

    /// Schede usate.
    pub fn cards(&self) -> usize {
        self.parts.len()
    }

    /// Divisione fra le schede, per il registro e la pagina.
    pub fn split_text(&self) -> String {
        self.parts
            .iter()
            .map(|p| {
                let mb = MODEL_VRAM[p.card].load(core::sync::atomic::Ordering::Relaxed) >> 20;
                if p.first == p.last {
                    format!("scheda {}: uscita ({} MiB)", p.card, mb)
                } else {
                    format!("scheda {}: strati {}-{} ({} MiB)", p.card, p.first, p.last - 1, mb)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Un token alla posizione `pos`: restituisce i logit (nella RAM di sistema).
    pub fn forward(&self, token: u32, pos: usize) -> Result<&[f32], String> {
        self.run(token, pos)?;
        crate::arch::cpu::clflush_range(self.logits, self.n_vocab as u64 * 4);
        Ok(unsafe { core::slice::from_raw_parts(self.logits as *const f32, self.n_vocab) })
    }

    /// Modello caricato con `load_layers`: i suoi strati per il token (o a partire dallo stato
    /// residuo `x` della CPU, se c'è); restituisce lo stato residuo alla fine.
    pub fn forward_state(&self, token: u32, x: Option<&[f32]>, pos: usize) -> Result<&[f32], String> {
        if let Some(x) = x {
            if x.len() < self.n_embd {
                return Err(String::from("stato residuo troppo corto"));
            }
            let dst = unsafe { core::slice::from_raw_parts_mut(self.sys_x as *mut f32, self.n_embd) };
            dst.copy_from_slice(&x[..self.n_embd]);
            crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        }
        self.run(token, pos)?;
        crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        Ok(unsafe { core::slice::from_raw_parts(self.sys_x as *const f32, self.n_embd) })
    }

    /// Le parti di tutte le schede, una dopo l'altra.
    fn run(&self, token: u32, pos: usize) -> Result<(), String> {
        if pos >= self.ctx {
            return Err(String::from("contesto pieno"));
        }
        // Durante una generazione lunga il ciclo principale è fermo: ventola e
        // protezione termica da qui, una volta al secondo.
        let now = crate::arch::cpu::rdtsc();
        let last = LAST_TICK.load(core::sync::atomic::Ordering::Relaxed);
        if crate::arch::cpu::elapsed_us(last) >= 1_000_000 || last == 0 {
            LAST_TICK.store(now, core::sync::atomic::Ordering::Relaxed);
            tick();
        }
        // Cache NC della GPU per tutto il passo (UC rallenta i prodotti del 30%).
        let saved = *SH_MEM.lock();
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        // Una scheda dopo l'altra: ognuna trova lo stato della precedente nella RAM.
        let res = self.parts.iter().try_for_each(|p| {
            let t = target_of(p.card)?;
            vram_w32(&t, CTL_PARAMS, pos as u32);
            vram_w32(&t, CTL_PARAMS + 4, token);
            let ib = t.fb_base + CTL_IB;
            let body = [pkt3(PKT3_INDIRECT_BUFFER, 2), ib as u32 & !3, (ib >> 32) as u32 & 0xffff, (1 << 23) | p.ib_dwords];
            run_ring(&t, &body, t.fb_base + CTL_PROG).map(|_| ())
        });
        *SH_MEM.lock() = saved;
        res
    }
}
