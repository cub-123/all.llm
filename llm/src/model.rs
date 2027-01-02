//! Transformer stile Llama / Qwen (decoder, RMSNorm, RoPE, attenzione a
//! gruppi GQA, MLP SwiGLU). Qwen3 aggiunge la normalizzazione per testa di
//! Q e K prima della RoPE. Muse-Glimmer (Meta, `muse-glimmer`) aggiunge: embedding
//! normalizzato, attenzione a finestra (2048 posizioni) con RoPE in 3 strati su 4 e
//! attenzione piena senza RoPE negli altri, gate sigmoide sull'uscita dell'attenzione,
//! norme dopo attenzione e FFN, scala e softcap dei logit (riferimento:
//! src/models/muse-glimmer.cpp di llama.cpp).

use crate::gguf::Gguf;
use crate::quant::{self, BatchScratch, Scratch, Tensor};
use crate::{Parallel, Simd, SyncPtr};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rope {
    /// Coppie adiacenti (Llama, Mistral).
    Normal,
    /// Prima metà con seconda metà (Qwen2, Qwen3, ...).
    Neox,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub ctx_train: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub rope: Rope,
    /// Attenzione a finestra: posizioni guardate (0 = nessuna finestra) e strati che la
    /// usano; con `rope_swa_only` la RoPE solo in quegli strati (gli altri senza posizione).
    pub swa: usize,
    pub swa_layers: Vec<bool>,
    pub rope_swa_only: bool,
    /// Embedding normalizzato (RMS senza pesi).
    pub embd_norm: bool,
    /// Epsilon delle norme dopo attenzione e FFN.
    pub post_norm_eps: f32,
    /// Logit moltiplicati per `logit_scale`, poi `cap · tanh(x / cap)` se `softcap` > 0.
    pub logit_scale: f32,
    pub softcap: f32,
    /// Fattori delle frequenze della RoPE (`rope_freqs.weight` di Llama 3.1/3.2/3.3, uno per
    /// coppia: la frequenza si divide per il fattore, come llama.cpp); vuoto se non ci sono.
    pub rope_factors: Vec<f32>,
}

impl Config {
    /// Lo strato guarda solo le ultime `swa` posizioni.
    pub fn is_swa(&self, l: usize) -> bool {
        self.swa > 0 && self.swa_layers.get(l).copied().unwrap_or(false)
    }
    /// Lo strato applica la RoPE a Q e K.
    pub fn has_rope(&self, l: usize) -> bool {
        !self.rope_swa_only || self.is_swa(l)
    }
    /// Prima posizione guardata dallo strato `l` alla posizione `pos`.
    pub fn first_pos(&self, l: usize, pos: usize) -> usize {
        if self.is_swa(l) { (pos + 1).saturating_sub(self.swa) } else { 0 }
    }
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    pub wq: Tensor<'a>,
    pub wk: Tensor<'a>,
    pub wv: Tensor<'a>,
    pub wo: Tensor<'a>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Bias delle proiezioni Q, K, V (Qwen2/Qwen2.5).
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Tensor<'a>,
    pub w_up: Tensor<'a>,
    pub w_down: Tensor<'a>,
    /// Muse-Glimmer: gate sigmoide sull'uscita dell'attenzione (dall'ingresso normalizzato)
    /// e norme dopo attenzione e FFN.
    pub attn_gate: Option<Tensor<'a>>,
    pub attn_post_norm: Option<Vec<f32>>,
    pub ffn_post_norm: Option<Vec<f32>>,
}

/// I campi sono pubblici per i motori su GPU, che copiano i pesi nella loro memoria.
pub struct Model<'a> {
    pub cfg: Config,
    pub tok_embd: Tensor<'a>,
    pub layers: Vec<Layer<'a>>,
    pub out_norm: Vec<f32>,
    pub output: Tensor<'a>,
    /// L'uscita è la matrice di embedding (niente `output.weight` nel file). Da qui, non dai
    /// puntatori: con gli strati lasciati sul disco due tensori assenti hanno dati vuoti.
    pub tied: bool,
}

pub(crate) fn tensor<'a>(g: &Gguf<'a>, name: &str) -> Result<Tensor<'a>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("tensore mancante: {}", name))?;
    if !quant::supported(t.ty) {
        return Err(format!("formato {:?} del tensore {} non ancora supportato", t.ty, name));
    }
    if !g.in_memory(t) {
        return Err(format!("tensore {} non in memoria", name));
    }
    let cols = t.dims[0] as usize;
    let rows = t.dims.iter().skip(1).product::<u64>() as usize;
    Ok(Tensor { ty: t.ty, rows, cols, data: g.tensor_data(t) })
}

pub(crate) fn vector(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = tensor(g, name)?;
    let mut v = vec![0.0; t.cols * t.rows];
    quant::dequant(t.ty, t.data, &mut v);
    Ok(v)
}

/// Tensore facoltativo: None se manca, errore se c'è ma non si può usare (un formato non
/// supportato non deve far girare il modello senza quel tensore).
pub(crate) fn opt_tensor<'a>(g: &Gguf<'a>, name: &str) -> Result<Option<Tensor<'a>>, String> {
    if g.tensor(name).is_none() { Ok(None) } else { tensor(g, name).map(Some) }
}

pub(crate) fn opt_vector(g: &Gguf, name: &str) -> Result<Option<Vec<f32>>, String> {
    if g.tensor(name).is_none() { Ok(None) } else { vector(g, name).map(Some) }
}

/// Strati che un PC del cluster calcola (`first..end`; con `end` = n_layer anche l'uscita), con
/// quello che serve per decidere cosa leggere di un pezzo di un modello diviso in più file: i
/// pezzi dopo il primo non hanno i metadati (numero di strati) e `output.weight` può stare in un
/// altro pezzo (uscita legata all'embedding solo se non c'è in nessuno).
#[derive(Clone, Copy, Debug)]
pub struct Keep {
    pub first: usize,
    pub end: usize,
    pub n_layer: usize,
    pub tied: bool,
}

/// Parti del file da lasciare sul disco per un PC del cluster che calcola solo gli strati
/// `first..end` (con l'uscita se `end` arriva a block_count): i tensori degli altri strati,
/// l'embedding se non serve (serve al primo strato e all'uscita legata all'embedding) e
/// l'uscita se non è l'ultimo. Ogni intervallo va dal tensore al successivo (riempimento
/// compreso), gli intervalli vicini sono uniti: restano poche parti da leggere.
pub fn skip_ranges_for(g: &Gguf, file_len: u64, first: usize, end: usize) -> Vec<(u64, u64)> {
    let arch = g.get_str("general.architecture").unwrap_or("");
    let n = g.get_u64(&format!("{}.block_count", arch)).unwrap_or(0) as usize;
    if n == 0 || g.tensors.iter().any(|t| t.shard != 0) {
        return Vec::new();
    }
    skip_ranges_keep(g, file_len, &Keep { first, end, n_layer: n, tied: g.tensor("output.weight").is_none() })
}

/// Come `skip_ranges_for` per un solo file (o un pezzo di un modello diviso, letto da solo),
/// con numero di strati e uscita legata dati da `k`.
pub fn skip_ranges_keep(g: &Gguf, file_len: u64, k: &Keep) -> Vec<(u64, u64)> {
    let (first, end, n) = (k.first, k.end, k.n_layer);
    if n == 0 {
        return Vec::new();
    }
    let (need_embd, need_out) = (first == 0 || (end >= n && k.tied), end >= n);
    let needed = |name: &str| -> bool {
        if let Some(r) = name.strip_prefix("blk.") {
            return r.split('.').next().and_then(|x| x.parse::<usize>().ok()).is_none_or(|l| l >= first && l < end);
        }
        match name {
            "token_embd.weight" => need_embd,
            "output.weight" => need_out,
            _ => true,
        }
    };
    let mut ts: Vec<(u64, u64, bool)> = g
        .tensors
        .iter()
        .filter(|t| t.shard == 0)
        .map(|t| (g.file_offset(t), g.file_offset(t) + t.bytes().unwrap_or(0), needed(&t.name)))
        .collect();
    ts.sort_unstable_by_key(|x| x.0);
    let mut out: Vec<(u64, u64)> = Vec::new();
    for i in 0..ts.len() {
        if ts[i].2 {
            continue;
        }
        let a = ts[i].0;
        let b = ts.get(i + 1).map_or(file_len, |x| x.0).max(ts[i].1);
        match out.last_mut() {
            Some((_, e)) if *e == a => *e = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// Tensore lasciato sull'SSD (strato di un altro PC del cluster): forma e formato senza i
/// dati (`data` vuoto). Serve ai pianificatori delle GPU, che contano i byte degli strati.
pub(crate) fn absent_tensor<'a>(g: &Gguf<'a>, name: &str) -> Result<Tensor<'a>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("tensore mancante: {}", name))?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.iter().skip(1).product::<u64>() as usize;
    Ok(Tensor { ty: t.ty, rows, cols, data: &[] })
}

/// Forma attesa di una matrice (righe × colonne) e di un vettore: i file vengono dalla rete
/// e i prodotti scrivono `rows` risultati nei buffer dimensionati dai metadati.
pub(crate) fn check_shape(t: &Tensor, rows: usize, cols: usize, name: &str) -> Result<(), String> {
    if t.rows != rows || t.cols != cols {
        return Err(format!("tensore {}: {} × {} invece di {} × {}", name, t.rows, t.cols, rows, cols));
    }
    Ok(())
}

pub(crate) fn check_len(v: &[f32], n: usize, name: &str) -> Result<(), String> {
    if v.len() != n {
        return Err(format!("tensore {}: {} valori invece di {}", name, v.len(), n));
    }
    Ok(())
}

impl<'a> Model<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Self, String> {
        Self::load_range(g, None)
    }

    /// Come `load`, con in memoria solo gli strati `keep` (da, a escluso): gli altri, e
    /// l'embedding o l'uscita se non sono stati letti, hanno forma e formato ma niente dati
    /// (parte di un modello diviso fra i PC del cluster; il motore calcola solo i suoi
    /// strati). I loro vettori (norme, bias) sono vuoti; quelli facoltativi restano `Some` se
    /// il tensore c'è, così i controlli dell'architettura vedono il modello intero.
    pub fn load_range(g: &Gguf<'a>, keep: Option<(usize, usize)>) -> Result<Self, String> {
        let arch = String::from(g.get_str("general.architecture").ok_or("architettura non indicata")?);
        let rope = match arch.as_str() {
            "llama" | "mistral" | "muse-glimmer" => Rope::Normal,
            "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "phi3" | "gemma" | "gemma2" | "gemma3" | "stablelm" => {
                Rope::Neox
            }
            other => return Err(format!("architettura '{}' non ancora supportata", other)),
        };
        if arch.ends_with("moe") || arch.starts_with("gemma") || arch == "phi3" || arch == "stablelm" {
            return Err(format!("architettura '{}' non ancora supportata", arch));
        }
        let k = |s: &str| format!("{}.{}", arch, s);
        let u = |s: &str| g.get_u64(&k(s)).map(|v| v as usize).ok_or_else(|| format!("metadato mancante: {}", k(s)));
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let n_head_kv = g.get_u64(&k("attention.head_count_kv")).map(|v| v as usize).unwrap_or(n_head);
        if n_embd == 0 || n_embd > 1 << 16 || n_head == 0 || n_head > 1024 || n_head_kv == 0 || n_head_kv > n_head {
            return Err(String::from("dimensioni del modello non valide"));
        }
        let head_dim = g.get_u64(&k("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        // Con `keep` l'embedding e l'uscita possono essere rimasti sul disco.
        let maybe = |name: &str| -> Result<Tensor<'a>, String> {
            match g.tensor(name) {
                Some(t) if keep.is_some() && !g.in_memory(t) => absent_tensor(g, name),
                _ => tensor(g, name),
            }
        };
        let tok_embd = maybe("token_embd.weight")?;
        // Intervallo vuoto: solo l'intestazione (per pianificare la divisione fra i PC); i
        // vettori globali (norma finale, fattori della RoPE) possono mancare.
        let header_only = keep.is_some_and(|(a, z)| a >= z);
        let small = |name: &str| -> Result<Option<Vec<f32>>, String> {
            match g.tensor(name) {
                Some(t) if header_only && !g.in_memory(t) => Ok(None),
                _ => opt_vector(g, name),
            }
        };
        let cfg = Config {
            name: String::from(g.get_str("general.name").unwrap_or("")),
            n_layer: u("block_count")?,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff: u("feed_forward_length")?,
            n_vocab: tok_embd.rows,
            ctx_train: u("context_length").unwrap_or(4096),
            rope_theta: g.get_f32(&k("rope.freq_base")).unwrap_or(10000.0),
            rms_eps: g.get_f32(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            rope,
            swa: g.get_u64(&k("attention.sliding_window")).unwrap_or(0) as usize,
            swa_layers: g
                .get(&k("attention.sliding_window_pattern"))
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().map(|v| matches!(v, crate::gguf::Value::Bool(true))).collect())
                .unwrap_or_default(),
            rope_swa_only: arch == "muse-glimmer",
            embd_norm: arch == "muse-glimmer",
            post_norm_eps: 1e-8,
            logit_scale: g.get_f32(&k("logit_scale")).unwrap_or(1.0),
            softcap: g.get_f32(&k("final_logit_softcapping")).unwrap_or(0.0),
            rope_factors: small("rope_freqs.weight")?.unwrap_or_default(),
            arch,
        };
        if !cfg.rope_factors.is_empty() && (cfg.rope_factors.len() != cfg.head_dim / 2 || cfg.rope_factors.iter().any(|&f| !(f > 0.0))) {
            return Err(String::from("rope_freqs.weight con dimensioni o valori non validi"));
        }
        if cfg.swa > 0 && cfg.swa_layers.len() < cfg.n_layer {
            return Err(String::from("schema degli strati a finestra mancante o incompleto"));
        }
        if cfg.n_head % cfg.n_head_kv != 0 || cfg.head_dim == 0 || cfg.head_dim % 2 != 0 || cfg.head_dim > 512 {
            return Err(String::from("dimensioni delle teste di attenzione non valide"));
        }
        if cfg.n_layer == 0 || cfg.n_layer > 1024 || cfg.n_ff == 0 || cfg.n_ff > 1 << 20 || tok_embd.cols != n_embd {
            return Err(String::from("dimensioni del modello non valide"));
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{}.{}", i, s);
            if keep.is_some_and(|(a, z)| i < a || i >= z) {
                let opt = |s: &str| g.tensor(&b(s)).map(|_| Vec::new());
                let l = Layer {
                    attn_norm: Vec::new(),
                    wq: absent_tensor(g, &b("attn_q.weight"))?,
                    wk: absent_tensor(g, &b("attn_k.weight"))?,
                    wv: absent_tensor(g, &b("attn_v.weight"))?,
                    wo: absent_tensor(g, &b("attn_output.weight"))?,
                    q_norm: opt("attn_q_norm.weight"),
                    k_norm: opt("attn_k_norm.weight"),
                    q_bias: opt("attn_q.bias"),
                    k_bias: opt("attn_k.bias"),
                    v_bias: opt("attn_v.bias"),
                    ffn_norm: Vec::new(),
                    w_gate: absent_tensor(g, &b("ffn_gate.weight"))?,
                    w_up: absent_tensor(g, &b("ffn_up.weight"))?,
                    w_down: absent_tensor(g, &b("ffn_down.weight"))?,
                    attn_gate: g.tensor(&b("attn_gate.weight")).map(|_| absent_tensor(g, &b("attn_gate.weight"))).transpose()?,
                    attn_post_norm: opt("post_attention_norm.weight"),
                    ffn_post_norm: opt("post_ffw_norm.weight"),
                };
                let (d, qd, kvd, ff) = (n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim, cfg.n_ff);
                check_shape(&l.wq, qd, d, &b("attn_q"))?;
                check_shape(&l.wk, kvd, d, &b("attn_k"))?;
                check_shape(&l.wv, kvd, d, &b("attn_v"))?;
                check_shape(&l.wo, d, qd, &b("attn_output"))?;
                check_shape(&l.w_gate, ff, d, &b("ffn_gate"))?;
                check_shape(&l.w_up, ff, d, &b("ffn_up"))?;
                check_shape(&l.w_down, d, ff, &b("ffn_down"))?;
                layers.push(l);
                continue;
            }
            layers.push(Layer {
                attn_norm: vector(g, &b("attn_norm.weight"))?,
                wq: tensor(g, &b("attn_q.weight"))?,
                wk: tensor(g, &b("attn_k.weight"))?,
                wv: tensor(g, &b("attn_v.weight"))?,
                wo: tensor(g, &b("attn_output.weight"))?,
                q_norm: opt_vector(g, &b("attn_q_norm.weight"))?,
                k_norm: opt_vector(g, &b("attn_k_norm.weight"))?,
                q_bias: opt_vector(g, &b("attn_q.bias"))?,
                k_bias: opt_vector(g, &b("attn_k.bias"))?,
                v_bias: opt_vector(g, &b("attn_v.bias"))?,
                ffn_norm: vector(g, &b("ffn_norm.weight"))?,
                w_gate: tensor(g, &b("ffn_gate.weight"))?,
                w_up: tensor(g, &b("ffn_up.weight"))?,
                w_down: tensor(g, &b("ffn_down.weight"))?,
                attn_gate: opt_tensor(g, &b("attn_gate.weight"))?,
                attn_post_norm: opt_vector(g, &b("post_attention_norm.weight"))?,
                ffn_post_norm: opt_vector(g, &b("post_ffw_norm.weight"))?,
            });
            // Forme contro i metadati.
            let l = &layers[i];
            let (d, qd, kvd, ff, hd) = (n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim, cfg.n_ff, cfg.head_dim);
            check_len(&l.attn_norm, d, &b("attn_norm"))?;
            check_shape(&l.wq, qd, d, &b("attn_q"))?;
            check_shape(&l.wk, kvd, d, &b("attn_k"))?;
            check_shape(&l.wv, kvd, d, &b("attn_v"))?;
            check_shape(&l.wo, d, qd, &b("attn_output"))?;
            for (v, n, name) in [(&l.q_norm, hd, "attn_q_norm"), (&l.k_norm, hd, "attn_k_norm"), (&l.q_bias, qd, "attn_q.bias"), (&l.k_bias, kvd, "attn_k.bias"), (&l.v_bias, kvd, "attn_v.bias"), (&l.attn_post_norm, d, "post_attention_norm"), (&l.ffn_post_norm, d, "post_ffw_norm")] {
                if let Some(v) = v {
                    check_len(v, n, &b(name))?;
                }
            }
            check_len(&l.ffn_norm, d, &b("ffn_norm"))?;
            check_shape(&l.w_gate, ff, d, &b("ffn_gate"))?;
            check_shape(&l.w_up, ff, d, &b("ffn_up"))?;
            check_shape(&l.w_down, d, ff, &b("ffn_down"))?;
            if let Some(gw) = &l.attn_gate {
                check_shape(gw, qd, d, &b("attn_gate"))?;
            }
        }
        let out_norm = if header_only { small("output_norm.weight")?.unwrap_or_default() } else { vector(g, "output_norm.weight")? };
        if !header_only {
            check_len(&out_norm, n_embd, "output_norm")?;
        }
        // Molti modelli piccoli riusano la matrice di embedding come uscita.
        let tied = g.tensor("output.weight").is_none();
        let output = if tied { tok_embd } else { maybe("output.weight")? };
        check_shape(&output, cfg.n_vocab, n_embd, "output")?;
        Ok(Model { cfg, tok_embd, layers, out_norm, output, tied })
    }

    /// Byte occupati dai pesi.
    pub fn weight_bytes(&self) -> usize {
        let t = |x: &Tensor| x.data.len();
        let mut s = t(&self.tok_embd) + if !self.tied { t(&self.output) } else { 0 };
        for l in &self.layers {
            s += t(&l.wq) + t(&l.wk) + t(&l.wv) + t(&l.wo) + t(&l.w_gate) + t(&l.w_up) + t(&l.w_down);
            s += l.attn_gate.as_ref().map_or(0, t);
        }
        s
    }
}

/// Stato di una conversazione: cache KV e buffer di lavoro.
pub struct State {
    pub ctx: usize,
    pub pos: usize,
    /// Strati con la cache KV sulla CPU (i primi): tutti, o quelli che la CPU calcola
    /// quando il resto del modello sta sulla GPU (0 se ci sta tutto).
    pub kv_layers: usize,
    /// Primo strato con la cache KV (0, salvo lo stato di un PC del cluster che calcola gli
    /// strati da `kv_first` in poi: `with_range`).
    pub kv_first: usize,
    /// Cache KV in f16, come llama.cpp: metà memoria, stessi arrotondamenti.
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    pub logits: Vec<f32>,
    scratch: Scratch,
    threads: usize,
    /// Buffer della domanda a blocchi (`Model::forward_batch`), allocati al primo blocco.
    batch: Option<alloc::boxed::Box<BatchBufs>>,
}

/// Token per blocco della domanda sulla CPU: ogni riga di pesi letta dalla memoria si usa per
/// tutti i token del blocco.
pub const CPU_BATCH: usize = 32;

/// Buffer di un blocco di `CPU_BATCH` token (un vettore dopo l'altro).
struct BatchBufs {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    /// Punteggi dell'attenzione: una riga da (teste per testa KV) × `ctx` per thread.
    att: Vec<f32>,
    scratch: BatchScratch,
}

impl State {
    pub fn new(cfg: &Config, ctx: usize, threads: usize) -> Self {
        Self::with_layers(cfg, ctx, threads, cfg.n_layer)
    }

    /// Byte della cache KV (f16) per `layers` strati e `ctx` posizioni.
    pub fn kv_bytes_for(cfg: &Config, ctx: usize, layers: usize) -> usize {
        2 * layers * ctx * cfg.n_head_kv * cfg.head_dim * 2
    }

    /// Stato con la cache KV solo per i primi `kv_layers` strati.
    pub fn with_layers(cfg: &Config, ctx: usize, threads: usize, kv_layers: usize) -> Self {
        Self::with_range(cfg, ctx, threads, 0, kv_layers)
    }

    /// Stato con la cache KV per gli strati da `first` a `end` escluso (un PC del cluster che
    /// calcola solo una parte del modello, `Model::forward_layers_in`).
    pub fn with_range(cfg: &Config, ctx: usize, threads: usize, first: usize, end: usize) -> Self {
        let kv_layers = end.min(cfg.n_layer);
        let first = first.min(kv_layers);
        let n_kv = kv_layers - first;
        let kv = cfg.n_head_kv * cfg.head_dim;
        let qd = cfg.n_head * cfg.head_dim;
        let max_cols = cfg.n_embd.max(cfg.n_ff).max(qd);
        quant::init_f16_table();
        State {
            ctx,
            pos: 0,
            kv_layers,
            kv_first: first,
            k_cache: vec![0; n_kv * ctx * kv],
            v_cache: vec![0; n_kv * ctx * kv],
            x: vec![0.0; cfg.n_embd],
            xb: vec![0.0; cfg.n_embd.max(qd)],
            q: vec![0.0; qd],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            att_out: vec![0.0; qd],
            // Punteggi dell'attenzione: solo se la CPU ha strati (con tutto sulla GPU e
            // contesti lunghi sarebbero centinaia di MiB inutili).
            att: vec![0.0; if n_kv > 0 { cfg.n_head * ctx } else { 0 }],
            hb: vec![0.0; cfg.n_ff],
            hb2: vec![0.0; cfg.n_ff],
            logits: vec![0.0; cfg.n_vocab],
            scratch: Scratch::new(max_cols, threads.max(1)),
            threads: threads.max(1),
            batch: None,
        }
    }

    fn batch_bufs(&mut self, cfg: &Config) -> &mut BatchBufs {
        let nb = CPU_BATCH;
        let qd = cfg.n_head * cfg.head_dim;
        let kv = cfg.n_head_kv * cfg.head_dim;
        let (ctx, threads) = (self.ctx, self.threads);
        self.batch.get_or_insert_with(|| {
            alloc::boxed::Box::new(BatchBufs {
                x: vec![0.0; nb * cfg.n_embd],
                xb: vec![0.0; nb * cfg.n_embd.max(qd)],
                q: vec![0.0; nb * qd],
                k: vec![0.0; nb * kv],
                v: vec![0.0; nb * kv],
                att_out: vec![0.0; nb * qd],
                hb: vec![0.0; nb * cfg.n_ff],
                hb2: vec![0.0; nb * cfg.n_ff],
                att: vec![0.0; threads * (cfg.n_head / cfg.n_head_kv) * ctx],
                scratch: BatchScratch::new(cfg.n_embd.max(cfg.n_ff).max(qd), nb, threads),
            })
        })
    }

    /// Stati residui dei token `a..b` dell'ultimo blocco, uno dopo l'altro.
    pub fn batch_hidden_all(&self, a: usize, b: usize, n_embd: usize) -> &[f32] {
        self.batch.as_ref().map_or(&[][..], |bb| &bb.x[a * n_embd..b * n_embd])
    }

    /// Stato residuo del token `t` dell'ultimo blocco (`Model::forward_batch`), per i motori
    /// misti che continuano sulla GPU.
    pub fn batch_hidden(&self, t: usize, n_embd: usize) -> &[f32] {
        self.batch.as_ref().map_or(&[][..], |b| &b.x[t * n_embd..(t + 1) * n_embd])
    }

    /// Stato residuo dopo `Model::forward_head` (ingresso degli strati successivi).
    pub fn hidden(&self) -> &[f32] {
        &self.x
    }

    /// Byte usati dalla cache KV.
    pub fn kv_bytes(&self) -> usize {
        (self.k_cache.len() + self.v_cache.len()) * 2
    }

    /// Cache KV in byte (K, poi V): strato dopo strato, in ogni strato `ctx` posizioni da
    /// `n_head_kv · head_dim` valori f16. Per salvarla e rileggerla (cache sull'SSD).
    pub fn kv_raw(&mut self) -> (&mut [u8], &mut [u8]) {
        let as_bytes = |v: &mut Vec<u16>| -> &mut [u8] {
            // u16 → u8: stessa memoria, allineamento minore.
            unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 2) }
        };
        let k = as_bytes(&mut self.k_cache);
        let v = as_bytes(&mut self.v_cache);
        (k, v)
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / libm_sqrt(ss + eps);
    for i in 0..x.len() {
        out[i] = x[i] * s * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / libm_sqrt(ss + eps);
    for i in 0..x.len() {
        x[i] = x[i] * s * w[i];
    }
}

// Funzioni matematiche senza libm (no_std).
pub(crate) fn libm_sqrt(x: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut r = x;
        for _ in 0..20 {
            r = 0.5 * (r + x / r);
        }
        r
    }
}

/// e^x con precisione adeguata per softmax e SiLU.
pub fn exp(x: f32) -> f32 {
    if x < -87.0 {
        return 0.0;
    }
    if x > 88.0 {
        return f32::INFINITY;
    }
    // e^x = 2^(x*log2 e) = 2^n * 2^f
    let t = x * core::f32::consts::LOG2_E;
    let n = if t >= 0.0 { t as i32 } else { t as i32 - 1 };
    let f = (t - n as f32) * core::f32::consts::LN_2; // in [0, ln 2)
    // Serie di Taylor fino al grado 7 (errore relativo < 1e-7 sull'intervallo).
    let p = 1.0
        + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f * (1.0 / 120.0 + f * (1.0 / 720.0 + f / 5040.0))))));
    p * f32::from_bits(((n + 127) as u32) << 23)
}

pub(crate) fn powf(base: f32, e: f32) -> f32 {
    // base > 0: exp(e * ln(base)), con ln in doppia precisione per la RoPE.
    let x = e as f64 * ln_f64(base as f64);
    exp_f64(x) as f32
}

pub(crate) fn ln_f64(x: f64) -> f64 {
    // ln x = k ln2 + ln m, con m in [1, 2): serie di atanh.
    let bits = x.to_bits();
    let k = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    let mut i = 1.0;
    for _ in 0..30 {
        sum += term / i;
        term *= y2;
        i += 2.0;
    }
    2.0 * sum + k as f64 * core::f64::consts::LN_2
}

pub(crate) fn floor_f64(x: f64) -> f64 {
    let t = x as i64 as f64;
    if t > x { t - 1.0 } else { t }
}

pub(crate) fn exp_f64(x: f64) -> f64 {
    // Fuori dall'intervallo degli esponenti di f64 (prima l'esponente si avvolgeva).
    if x < -708.0 {
        return 0.0;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    let t = x * core::f64::consts::LOG2_E;
    let n = floor_f64(t);
    let f = (t - n) * core::f64::consts::LN_2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..25 {
        term *= f / i as f64;
        sum += term;
    }
    sum * f64::from_bits(((n as i64 + 1023) as u64) << 52)
}

pub(crate) fn sin_cos_f64(x: f64) -> (f64, f64) {
    // Riduzione a [-pi, pi], poi serie di Taylor.
    let two_pi = 2.0 * core::f64::consts::PI;
    let k = floor_f64(x / two_pi + 0.5);
    let r = x - k * two_pi;
    let r2 = r * r;
    let (mut s, mut c) = (0.0, 0.0);
    let (mut ts, mut tc) = (r, 1.0);
    for i in 0..20 {
        s += ts;
        c += tc;
        let n = 2 * i + 2;
        ts *= -r2 / ((n * (n + 1)) as f64);
        tc *= -r2 / (((n - 1) * n) as f64);
    }
    (s, c)
}

/// Tabella della RoPE per i motori su GPU: (cos, sin) di ogni posizione `0..ctx` e coppia
/// `0..head_dim/2`, in f32, una posizione dopo l'altra; gli stessi valori di `rope_cos_sin`
/// (frequenze calcolate una volta: con contesti da un milione di posizioni conta).
pub fn rope_table(theta: f32, head_dim: usize, ctx: usize, factors: &[f32]) -> Vec<u8> {
    let half = head_dim / 2;
    let freqs: Vec<f64> = (0..half).map(|i| rope_freq(theta, head_dim, i, factors)).collect();
    let mut t = Vec::with_capacity(ctx * half * 8);
    for pos in 0..ctx {
        for f in &freqs {
            let (s, c) = sin_cos_f64(pos as f64 * f);
            t.extend_from_slice(&(c as f32).to_le_bytes());
            t.extend_from_slice(&(s as f32).to_le_bytes());
        }
    }
    t
}

/// Coseno e seno della RoPE per la coppia `i` alla posizione `pos` (gli stessi
/// valori della CPU, per le tabelle dei motori su GPU).
pub fn rope_cos_sin(theta: f32, head_dim: usize, pos: usize, i: usize) -> (f32, f32) {
    rope_cos_sin_f(theta, head_dim, pos, i, &[])
}

/// Frequenza della coppia `i`, divisa per il suo fattore se ci sono (`rope_factors`).
fn rope_freq(theta: f32, head_dim: usize, i: usize, factors: &[f32]) -> f64 {
    let f = powf(theta, -2.0 * i as f32 / head_dim as f32) as f64;
    match factors.get(i) {
        Some(&k) => f / k as f64,
        None => f,
    }
}

/// Come `rope_cos_sin`, con i fattori delle frequenze.
pub fn rope_cos_sin_f(theta: f32, head_dim: usize, pos: usize, i: usize, factors: &[f32]) -> (f32, f32) {
    let (s, c) = sin_cos_f64(pos as f64 * rope_freq(theta, head_dim, i, factors));
    (c as f32, s as f32)
}

fn rope(v: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32, kind: Rope, factors: &[f32]) {
    let half = head_dim / 2;
    for i in 0..half {
        let (c, s) = rope_cos_sin_f(theta, head_dim, pos, i, factors);
        for h in 0..n_heads {
            let base = h * head_dim;
            let (a, b) = match kind {
                Rope::Neox => (base + i, base + i + half),
                Rope::Normal => (base + 2 * i, base + 2 * i + 1),
            };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

/// Ingresso di una posizione: un token del vocabolario o un vettore già nello spazio
/// del modello (per esempio un pezzo d'immagine dal modulo visivo).
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Token(u32),
    Embd(&'a [f32]),
}

/// Attenzione di un token per `g` teste di Q che condividono la stessa testa KV: punteggi
/// sulle posizioni `p0..=pos` (chiave della posizione `ti` in `kc[off + ti·kv_dim..]`, f16),
/// softmax e somma pesata dei V. `q` e `out` sono g × hd, `att` una riga di lavoro (g × posizioni).
/// Ogni testa fa la stessa sequenza di operazioni qualunque sia `g`: raggruppare le teste
/// (la riga di K e V si converte una volta per il gruppo) non cambia i risultati.
#[allow(clippy::too_many_arguments)]
fn attend(simd: Simd, q: &[f32], g: usize, hd: usize, kc: &[u16], vc: &[u16], off: usize, kv_dim: usize, p0: usize, pos: usize, scale: f32, att: &mut [f32], out: &mut [f32]) {
    let n = pos + 1 - p0;
    #[cfg(target_arch = "x86_64")]
    if simd != Simd::Scalar && hd % 8 == 0 {
        unsafe { attend_avx2(q, g, hd, kc, vc, off, kv_dim, p0, n, scale, att, out) };
        return;
    }
    for h in 0..g {
        let qh = &q[h * hd..(h + 1) * hd];
        let a = &mut att[h * n..(h + 1) * n];
        let mut max = f32::NEG_INFINITY;
        for (i, at) in a.iter_mut().enumerate() {
            let ko = off + (p0 + i) * kv_dim;
            let mut s = 0.0;
            for d in 0..hd {
                s += qh[d] * quant::f16_fast(kc[ko + d]);
            }
            *at = s * scale;
            max = max.max(*at);
        }
        let mut sum = 0.0;
        for at in a.iter_mut() {
            *at = exp(*at - max);
            sum += *at;
        }
        let o = &mut out[h * hd..(h + 1) * hd];
        o.fill(0.0);
        for (i, at) in a.iter().enumerate() {
            let w = at / sum;
            let vo = off + (p0 + i) * kv_dim;
            for d in 0..hd {
                o[d] += w * quant::f16_fast(vc[vo + d]);
            }
        }
    }
}

/// `attend` con F16C e FMA: righe di K e V convertite 8 valori alla volta, una volta per gruppo
/// di al massimo 4 teste.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_avx2(q: &[f32], g: usize, hd: usize, kc: &[u16], vc: &[u16], off: usize, kv_dim: usize, p0: usize, n: usize, scale: f32, att: &mut [f32], out: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        assert!(q.len() >= g * hd && out.len() >= g * hd && att.len() >= g * n && kc.len() >= off + (p0 + n - 1) * kv_dim + hd && vc.len() >= off + (p0 + n - 1) * kv_dim + hd);
        let hsum = |v: __m256| {
            let s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
        };
        let (qp, kp, vp, ap, op) = (q.as_ptr(), kc.as_ptr(), vc.as_ptr(), att.as_mut_ptr(), out.as_mut_ptr());
        let mut h0 = 0;
        while h0 < g {
            let gh = (g - h0).min(4);
            // Punteggi.
            for i in 0..n {
                let kr = kp.add(off + (p0 + i) * kv_dim);
                let mut acc = [_mm256_setzero_ps(); 4];
                for c in (0..hd).step_by(8) {
                    let kf = _mm256_cvtph_ps(_mm_loadu_si128(kr.add(c) as *const __m128i));
                    for j in 0..gh {
                        acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add((h0 + j) * hd + c)), kf, acc[j]);
                    }
                }
                for j in 0..gh {
                    *ap.add((h0 + j) * n + i) = hsum(acc[j]) * scale;
                }
            }
            // Softmax, come nel codice scalare.
            for j in 0..gh {
                let a = core::slice::from_raw_parts_mut(ap.add((h0 + j) * n), n);
                let max = a.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
                let mut sum = 0.0;
                for at in a.iter_mut() {
                    *at = exp(*at - max);
                    sum += *at;
                }
                for at in a.iter_mut() {
                    *at /= sum;
                }
            }
            // Somma pesata dei V, 8 valori alla volta.
            for c in (0..hd).step_by(8) {
                let mut acc = [_mm256_setzero_ps(); 4];
                for i in 0..n {
                    let vf = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(off + (p0 + i) * kv_dim + c) as *const __m128i));
                    for j in 0..gh {
                        acc[j] = _mm256_fmadd_ps(_mm256_set1_ps(*ap.add((h0 + j) * n + i)), vf, acc[j]);
                    }
                }
                for j in 0..gh {
                    _mm256_storeu_ps(op.add((h0 + j) * hd + c), acc[j]);
                }
            }
            h0 += gh;
        }
    }
}

impl Model<'_> {
    /// Elabora un token alla posizione `st.pos` e lascia i logit in `st.logits`.
    pub fn forward(&self, st: &mut State, token: u32, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_in(st, Input::Token(token), par, simd)
    }

    /// Come `forward`, con un ingresso qualunque (token o vettore).
    pub fn forward_in(&self, st: &mut State, input: Input, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_head_in(st, input, self.layers.len(), par, simd)?;
        self.output_logits(st, par, simd);
        Ok(())
    }

    /// Embedding e primi `n` strati per il token alla posizione `st.pos` (che
    /// avanza): lo stato residuo resta in `st.x`. Per i motori misti, dove gli
    /// strati successivi e l'uscita li calcola la GPU.
    pub fn forward_head(&self, st: &mut State, token: u32, n: usize, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_head_in(st, Input::Token(token), n, par, simd)
    }

    /// Come `forward_head`, con un ingresso qualunque (token o vettore).
    pub fn forward_head_in(&self, st: &mut State, input: Input, n: usize, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_layers_in(st, input, 0, n, par, simd)
    }

    /// Norma finale e logit dallo stato residuo in `st.x` (dopo tutti gli strati).
    pub fn output_logits(&self, st: &mut State, par: &dyn Parallel, simd: Simd) {
        let c = &self.cfg;
        rmsnorm_inplace(&mut st.x, &self.out_norm, c.rms_eps);
        quant::matvec(par, simd, &self.output, &st.x, &mut st.logits, &mut st.scratch);
        finish_logits(c, &mut st.logits);
    }

    /// Strati da `from` a `to` escluso per il token alla posizione `st.pos` (che avanza): con
    /// `from` = 0 l'ingresso è il token (o il vettore d'ingresso), altrimenti lo stato residuo
    /// dopo lo strato `from - 1`, calcolato da un altro PC del cluster (`Input::Embd`). Lo
    /// stato residuo resta in `st.x`; stessi conti di un passo intero.
    pub fn forward_layers_in(&self, st: &mut State, input: Input, from: usize, n: usize, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        let c = &self.cfg;
        if st.pos >= st.ctx {
            return Err(String::from("contesto pieno"));
        }
        if n > st.kv_layers || (from < n && from < st.kv_first) {
            return Err(format!("cache KV della CPU solo per gli strati {}-{}, non {}-{}", st.kv_first, st.kv_layers, from, n));
        }
        if from > 0 && !matches!(input, Input::Embd(_)) {
            return Err(String::from("dopo il primo strato l'ingresso è lo stato residuo"));
        }
        let pos = st.pos;
        let kv_dim = c.n_head_kv * c.head_dim;
        let q_dim = c.n_head * c.head_dim;
        match input {
            Input::Token(token) => {
                if token as usize >= c.n_vocab {
                    return Err(String::from("token fuori dal vocabolario"));
                }
                self.tok_embd.dequant_row(token as usize, &mut st.x);
            }
            Input::Embd(e) => {
                if e.len() != c.n_embd {
                    return Err(format!("vettore d'ingresso di {} valori invece di {}", e.len(), c.n_embd));
                }
                st.x.copy_from_slice(e);
            }
        }
        if c.embd_norm && from == 0 {
            let ss = st.x.iter().map(|v| v * v).sum::<f32>() / c.n_embd as f32;
            let s = 1.0 / libm_sqrt(ss + c.rms_eps);
            for v in st.x.iter_mut() {
                *v *= s;
            }
        }

        for (l, layer) in self.layers.iter().enumerate().take(n).skip(from) {
            rmsnorm(&mut st.xb[..c.n_embd], &st.x, &layer.attn_norm, c.rms_eps);
            quant::matvec(par, simd, &layer.wq, &st.xb[..c.n_embd], &mut st.q, &mut st.scratch);
            quant::matvec(par, simd, &layer.wk, &st.xb[..c.n_embd], &mut st.k, &mut st.scratch);
            quant::matvec(par, simd, &layer.wv, &st.xb[..c.n_embd], &mut st.v, &mut st.scratch);
            for (out, bias) in [(&mut st.q, &layer.q_bias), (&mut st.k, &layer.k_bias), (&mut st.v, &layer.v_bias)] {
                if let Some(b) = bias {
                    for (o, b) in out.iter_mut().zip(b) {
                        *o += b;
                    }
                }
            }
            if let Some(qn) = &layer.q_norm {
                for h in st.q.chunks_mut(c.head_dim) {
                    rmsnorm_inplace(h, qn, c.rms_eps);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for h in st.k.chunks_mut(c.head_dim) {
                    rmsnorm_inplace(h, kn, c.rms_eps);
                }
            }
            if c.has_rope(l) {
                rope(&mut st.q, c.n_head, c.head_dim, pos, c.rope_theta, c.rope, &c.rope_factors);
                rope(&mut st.k, c.n_head_kv, c.head_dim, pos, c.rope_theta, c.rope, &c.rope_factors);
            }

            let base = (l - st.kv_first) * st.ctx * kv_dim;
            for i in 0..kv_dim {
                st.k_cache[base + pos * kv_dim + i] = quant::f32_to_f16(st.k[i]);
                st.v_cache[base + pos * kv_dim + i] = quant::f32_to_f16(st.v[i]);
            }

            // Attenzione: una testa per volta, teste divise fra i thread.
            let group = c.n_head / c.n_head_kv;
            let scale = 1.0 / libm_sqrt(c.head_dim as f32);
            let n = par.threads().max(1);
            let per = c.n_head.div_ceil(n);
            let (q, kc, vc) = (&st.q, &st.k_cache, &st.v_cache);
            let att = SyncPtr(st.att.as_mut_ptr());
            let out = SyncPtr(st.att_out.as_mut_ptr());
            let ctx = st.ctx;
            // Strati a finestra: solo le ultime `swa` posizioni.
            let p0 = c.first_pos(l, pos);
            par.run(&|t| {
                let (att, out) = (att, out);
                for h in t * per..((t + 1) * per).min(c.n_head) {
                    let hd = c.head_dim;
                    let a = unsafe { core::slice::from_raw_parts_mut(att.0.add(h * ctx), pos + 1 - p0) };
                    let o = unsafe { core::slice::from_raw_parts_mut(out.0.add(h * hd), hd) };
                    attend(simd, &q[h * hd..(h + 1) * hd], 1, hd, kc, vc, base + (h / group) * hd, kv_dim, p0, pos, scale, a, o);
                }
            });
            // Gate sigmoide dall'ingresso normalizzato dell'attenzione (ancora in xb).
            if let Some(gw) = &layer.attn_gate {
                quant::matvec(par, simd, gw, &st.xb[..c.n_embd], &mut st.q, &mut st.scratch);
                for i in 0..q_dim {
                    st.att_out[i] *= 1.0 / (1.0 + exp(-st.q[i]));
                }
            }
            quant::matvec(par, simd, &layer.wo, &st.att_out[..q_dim], &mut st.xb[..c.n_embd], &mut st.scratch);
            if let Some(pn) = &layer.attn_post_norm {
                rmsnorm_inplace(&mut st.xb[..c.n_embd], pn, c.post_norm_eps);
            }
            for i in 0..c.n_embd {
                st.x[i] += st.xb[i];
            }

            // MLP SwiGLU
            rmsnorm(&mut st.xb[..c.n_embd], &st.x, &layer.ffn_norm, c.rms_eps);
            quant::matvec(par, simd, &layer.w_gate, &st.xb[..c.n_embd], &mut st.hb, &mut st.scratch);
            quant::matvec(par, simd, &layer.w_up, &st.xb[..c.n_embd], &mut st.hb2, &mut st.scratch);
            for i in 0..c.n_ff {
                let g = st.hb[i];
                st.hb[i] = g / (1.0 + exp(-g)) * st.hb2[i];
            }
            quant::matvec(par, simd, &layer.w_down, &st.hb, &mut st.xb[..c.n_embd], &mut st.scratch);
            if let Some(pn) = &layer.ffn_post_norm {
                rmsnorm_inplace(&mut st.xb[..c.n_embd], pn, c.post_norm_eps);
            }
            for i in 0..c.n_embd {
                st.x[i] += st.xb[i];
            }
        }
        st.pos += 1;
        Ok(())
    }
}

impl Model<'_> {
    /// Domanda a blocchi sulla CPU: embedding e primi `n` strati per i token `inputs` (al
    /// massimo `CPU_BATCH`) dalla posizione `st.pos`, che avanza. Ogni prodotto legge i pesi una
    /// volta per tutto il blocco (`quant::matmul_tokens`); stessi conti di `forward_head_in`
    /// token per token, quindi stessi risultati. Lo stato residuo dell'ultimo token resta in
    /// `st.x` (quelli di tutti in `State::batch_hidden`); con `logits` (e tutti gli strati)
    /// anche i logit dell'ultimo token, gli unici che servono alla fine della domanda.
    pub fn forward_batch(&self, st: &mut State, inputs: &[Input], n: usize, logits: bool, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_batch_range(st, inputs, 0, n, logits, par, simd)
    }

    /// Come `forward_batch` per gli strati da `from` a `n` escluso: con `from` > 0 gli ingressi
    /// sono gli stati residui dopo lo strato `from - 1` (`Input::Embd`, un PC del cluster).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_range(&self, st: &mut State, inputs: &[Input], from: usize, n: usize, logits: bool, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        let c = &self.cfg;
        let nb = inputs.len();
        if nb == 0 {
            return Ok(());
        }
        if nb > CPU_BATCH {
            return Err(format!("blocco di {} token (al massimo {})", nb, CPU_BATCH));
        }
        if st.pos + nb > st.ctx {
            return Err(String::from("contesto pieno"));
        }
        if n > st.kv_layers || (from < n && from < st.kv_first) {
            return Err(format!("cache KV della CPU solo per gli strati {}-{}, non {}-{}", st.kv_first, st.kv_layers, from, n));
        }
        if from > 0 && inputs.iter().any(|i| !matches!(i, Input::Embd(_))) {
            return Err(String::from("dopo il primo strato gli ingressi sono gli stati residui"));
        }
        let (e, pos0) = (c.n_embd, st.pos);
        let kv_first = st.kv_first;
        let kv_dim = c.n_head_kv * c.head_dim;
        let q_dim = c.n_head * c.head_dim;
        let ctx = st.ctx;
        let threads = par.threads().max(1);
        if threads > st.threads {
            return Err(format!("{} thread, lo stato ne prevede {}", threads, st.threads));
        }
        // I buffer del blocco escono da `st` per poter usare insieme la cache KV.
        st.batch_bufs(c);
        let mut b = st.batch.take().expect("buffer del blocco");
        let res = (|| -> Result<(), String> {
            for (t, input) in inputs.iter().enumerate() {
                let x = &mut b.x[t * e..(t + 1) * e];
                match *input {
                    Input::Token(token) => {
                        if token as usize >= c.n_vocab {
                            return Err(String::from("token fuori dal vocabolario"));
                        }
                        self.tok_embd.dequant_row(token as usize, x);
                    }
                    Input::Embd(v) => {
                        if v.len() != e {
                            return Err(format!("vettore d'ingresso di {} valori invece di {}", v.len(), e));
                        }
                        x.copy_from_slice(v);
                    }
                }
                if c.embd_norm && from == 0 {
                    let ss = x.iter().map(|v| v * v).sum::<f32>() / e as f32;
                    let s = 1.0 / libm_sqrt(ss + c.rms_eps);
                    for v in x.iter_mut() {
                        *v *= s;
                    }
                }
            }
            let mm = |w: &Tensor, x: &[f32], y: &mut [f32], s: &mut BatchScratch| quant::matmul_tokens(par, simd, w, x, nb, y, s);
            for (l, layer) in self.layers.iter().enumerate().take(n).skip(from) {
                for t in 0..nb {
                    rmsnorm(&mut b.xb[t * e..(t + 1) * e], &b.x[t * e..(t + 1) * e], &layer.attn_norm, c.rms_eps);
                }
                mm(&layer.wq, &b.xb[..nb * e], &mut b.q[..nb * q_dim], &mut b.scratch);
                mm(&layer.wk, &b.xb[..nb * e], &mut b.k[..nb * kv_dim], &mut b.scratch);
                mm(&layer.wv, &b.xb[..nb * e], &mut b.v[..nb * kv_dim], &mut b.scratch);
                for t in 0..nb {
                    let pos = pos0 + t;
                    let (q, k, v) = (&mut b.q[t * q_dim..(t + 1) * q_dim], &mut b.k[t * kv_dim..(t + 1) * kv_dim], &mut b.v[t * kv_dim..(t + 1) * kv_dim]);
                    for (out, bias) in [(&mut *q, &layer.q_bias), (&mut *k, &layer.k_bias), (&mut *v, &layer.v_bias)] {
                        if let Some(bv) = bias {
                            for (o, bv) in out.iter_mut().zip(bv) {
                                *o += bv;
                            }
                        }
                    }
                    if let Some(qn) = &layer.q_norm {
                        for h in q.chunks_mut(c.head_dim) {
                            rmsnorm_inplace(h, qn, c.rms_eps);
                        }
                    }
                    if let Some(kn) = &layer.k_norm {
                        for h in k.chunks_mut(c.head_dim) {
                            rmsnorm_inplace(h, kn, c.rms_eps);
                        }
                    }
                    if c.has_rope(l) {
                        rope(q, c.n_head, c.head_dim, pos, c.rope_theta, c.rope, &c.rope_factors);
                        rope(k, c.n_head_kv, c.head_dim, pos, c.rope_theta, c.rope, &c.rope_factors);
                    }
                    let base = (l - kv_first) * ctx * kv_dim + pos * kv_dim;
                    for i in 0..kv_dim {
                        st.k_cache[base + i] = quant::f32_to_f16(k[i]);
                        st.v_cache[base + i] = quant::f32_to_f16(v[i]);
                    }
                }

                // Attenzione: coppie (token, testa KV) divise fra i thread, ognuno con la sua riga
                // di punteggi; le teste di Q del gruppo insieme. Ogni token guarda la cache fino
                // alla sua posizione.
                let group = c.n_head / c.n_head_kv;
                let scale = 1.0 / libm_sqrt(c.head_dim as f32);
                let pairs = nb * c.n_head_kv;
                let per = pairs.div_ceil(threads);
                let base = (l - kv_first) * ctx * kv_dim;
                let (q, kc, vc) = (&b.q, &st.k_cache, &st.v_cache);
                let att = SyncPtr(b.att.as_mut_ptr());
                let att_row = group * ctx;
                let out = SyncPtr(b.att_out.as_mut_ptr());
                par.run(&|th| {
                    let (att, out) = (att, out);
                    for pi in th * per..((th + 1) * per).min(pairs) {
                        let (t, kvh) = (pi / c.n_head_kv, pi % c.n_head_kv);
                        let pos = pos0 + t;
                        let p0 = c.first_pos(l, pos);
                        let hd = c.head_dim;
                        let h0 = kvh * group;
                        let a = unsafe { core::slice::from_raw_parts_mut(att.0.add(th * att_row), group * (pos + 1 - p0)) };
                        let o = unsafe { core::slice::from_raw_parts_mut(out.0.add(t * q_dim + h0 * hd), group * hd) };
                        attend(simd, &q[t * q_dim + h0 * hd..t * q_dim + (h0 + group) * hd], group, hd, kc, vc, base + kvh * hd, kv_dim, p0, pos, scale, a, o);
                    }
                });
                if let Some(gw) = &layer.attn_gate {
                    mm(gw, &b.xb[..nb * e], &mut b.q[..nb * q_dim], &mut b.scratch);
                    for i in 0..nb * q_dim {
                        b.att_out[i] *= 1.0 / (1.0 + exp(-b.q[i]));
                    }
                }
                mm(&layer.wo, &b.att_out[..nb * q_dim], &mut b.xb[..nb * e], &mut b.scratch);
                for t in 0..nb {
                    if let Some(pn) = &layer.attn_post_norm {
                        rmsnorm_inplace(&mut b.xb[t * e..(t + 1) * e], pn, c.post_norm_eps);
                    }
                }
                for i in 0..nb * e {
                    b.x[i] += b.xb[i];
                }

                // MLP SwiGLU
                for t in 0..nb {
                    rmsnorm(&mut b.xb[t * e..(t + 1) * e], &b.x[t * e..(t + 1) * e], &layer.ffn_norm, c.rms_eps);
                }
                mm(&layer.w_gate, &b.xb[..nb * e], &mut b.hb[..nb * c.n_ff], &mut b.scratch);
                mm(&layer.w_up, &b.xb[..nb * e], &mut b.hb2[..nb * c.n_ff], &mut b.scratch);
                for i in 0..nb * c.n_ff {
                    let g = b.hb[i];
                    b.hb[i] = g / (1.0 + exp(-g)) * b.hb2[i];
                }
                mm(&layer.w_down, &b.hb[..nb * c.n_ff], &mut b.xb[..nb * e], &mut b.scratch);
                for t in 0..nb {
                    if let Some(pn) = &layer.ffn_post_norm {
                        rmsnorm_inplace(&mut b.xb[t * e..(t + 1) * e], pn, c.post_norm_eps);
                    }
                }
                for i in 0..nb * e {
                    b.x[i] += b.xb[i];
                }
            }
            Ok(())
        })();
        if res.is_ok() {
            st.x.copy_from_slice(&b.x[(nb - 1) * e..nb * e]);
            st.pos += nb;
        }
        st.batch = Some(b);
        res?;
        if logits && n == self.layers.len() {
            self.output_logits(st, par, simd);
        }
        Ok(())
    }
}

/// Logit finali: scala e softcap (`cap · tanh(x / cap)`), se il modello li ha.
pub fn finish_logits(c: &Config, logits: &mut [f32]) {
    if c.logit_scale != 1.0 {
        for v in logits.iter_mut() {
            *v *= c.logit_scale;
        }
    }
    if c.softcap > 0.0 {
        for v in logits.iter_mut() {
            *v = c.softcap * tanh(*v / c.softcap);
        }
    }
}

pub(crate) fn tanh(x: f32) -> f32 {
    if x > 15.0 {
        return 1.0;
    }
    if x < -15.0 {
        return -1.0;
    }
    let e = exp(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

/// Verifica delle funzioni matematiche interne.
pub fn math_self_test() -> bool {
    let close = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * b.abs().max(1.0);
    close(exp(1.0) as f64, core::f64::consts::E, 1e-6)
        && close(exp(-3.5) as f64, 0.030197383422318501, 1e-6)
        && close(ln_f64(10.0), core::f64::consts::LN_10, 1e-12)
        && close(powf(1_000_000.0, -0.5) as f64, 0.001, 1e-6)
        && close(sin_cos_f64(1000.0).0, 0.8268795405320025, 1e-9)
        && close(sin_cos_f64(1000.0).1, 0.5623790762907029, 1e-9)
}
