//! Qwen4-35B-A3B (architettura GGUF `qwen4exp`) sulla CPU.
//!
//! Riferimento: il motore Strata (licenza MIT), riassunto in `riferimenti/qwen4-spec.md`
//! (file locale). In breve, per ogni token:
//! - residuo a 4 flussi da `d` valori ("hyper-connection"): ogni sotto-strato lo legge con
//!   una media pesata (`hc_read`) e ci riscrive la sua uscita (`hc_write`); niente norme
//!   del tipo attn_norm/ffn_norm/output_norm;
//! - miscelatore: Gated DeltaNet (attenzione lineare con stato 128×128 per testa) in 3
//!   strati su 4, attenzione piena "QSA" (GQA 16:2, teste da 256, RoPE sulle prime 64
//!   dimensioni, gate sigmoide) nell'ultimo di ogni gruppo di 4;
//! - MoE in ogni strato: 256 esperti, 8 scelti con softmax, più un esperto condiviso;
//! - allo strato 1 il blocco PLE: righe di una tabella enorme scelte con un hash dei
//!   bigrammi e trigrammi dei token, con una conv causale dilatata.
//!
//! Attenzione QSA con l'indicizzatore: fino a `top_k + blocco − 1` = 2051 celle densa,
//! oltre sulle celle dei blocchi da 4 con il punteggio più alto (regola del motore
//! principale di Strata e di llama.cpp). Niente MTP. I pesi delle norme nel GGUF hanno già
//! il +1.
//!
//! La tabella a n-grammi (14 GB nel file Q4_K_S) si legge solo per righe (16 per token):
//! può restare sul disco. In quel caso il sistema passa un `RowReader` (`set_reader`).

use crate::gguf::Gguf;
use crate::model::{exp, libm_sqrt, ln_f64, rope_cos_sin, tensor, vector};
use crate::quant::{self, f16_fast, f32_to_f16, Scratch, Tensor};
use crate::{Parallel, Simd, SyncPtr};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;


#[derive(Clone, Debug)]
pub struct Config4 {
    pub name: String,
    pub n_layer: usize,
    pub d: usize,
    pub n_vocab: usize,
    pub ctx_train: usize,
    pub eps: f32,
    // Attenzione piena (QSA).
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_theta: f32,
    pub full_interval: usize,
    // Indicizzatore della QSA.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_topk: usize,
    pub idx_block: usize,
    // Gated DeltaNet.
    pub gdn_hk: usize,
    pub gdn_hv: usize,
    pub gdn_s: usize,
    pub gdn_conv: usize,
    // Hyper-connection.
    pub hc: usize,
    pub hc_rank: usize,
    // MoE.
    pub n_exp: usize,
    pub n_used: usize,
    pub exp_ff: usize,
    // PLE.
    pub ple_layer: usize,
    pub ple_dim: usize,
    pub ple_heads: usize,
    pub ple_mult: Vec<u64>,
    pub ple_voc: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_eos: u32,
}

impl Config4 {
    /// Strato con attenzione piena (gli altri sono Gated DeltaNet).
    pub fn is_qsa(&self, l: usize) -> bool {
        l % self.full_interval == self.full_interval - 1
    }
    /// Celle fino alle quali l'attenzione QSA è densa (poi sceglie l'indicizzatore).
    pub fn dense_limit(&self) -> usize {
        self.idx_topk + self.idx_block - 1
    }
}

// I campi sono pubblici per i motori su GPU, che copiano i pesi nella loro memoria.

/// Lettura/scrittura di una hyper-connection: γ per flusso, proiezione giù (rango 256),
/// iniezione (un valore per flusso; assente nella lettura finale), proiezione su.
pub struct Hc<'a> {
    pub norm: Vec<f32>,
    pub down: Tensor<'a>,
    pub inject: Option<Tensor<'a>>,
    pub up: Tensor<'a>,
    /// Proiezione giù e iniezione unite come nel file (righe: rango, poi una per flusso).
    pub fused: Tensor<'a>,
}

pub enum Mixer<'a> {
    Gdn {
        qkv: Tensor<'a>,
        z: Tensor<'a>,
        beta: Tensor<'a>,
        alpha: Tensor<'a>,
        conv: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        norm: Vec<f32>,
        out: Tensor<'a>,
        /// q|k|v e z uniti come nel file; β e α uniti come nel file.
        qkvz: Tensor<'a>,
        ba: Tensor<'a>,
    },
    Qsa {
        q: Tensor<'a>,
        k: Tensor<'a>,
        v: Tensor<'a>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        out: Tensor<'a>,
        idx_q: Tensor<'a>,
        idx_k: Tensor<'a>,
        idx_qn: Vec<f32>,
        idx_kn: Vec<f32>,
    },
}

pub struct Moe<'a> {
    pub router: Tensor<'a>,
    pub gate: Tensor<'a>,
    pub up: Tensor<'a>,
    pub down: Tensor<'a>,
    pub sh_gate: Tensor<'a>,
    pub sh_up: Tensor<'a>,
    pub sh_down: Tensor<'a>,
    pub sh_gate_inp: Vec<f32>,
}

pub struct Layer4<'a> {
    pub hc_attn: Hc<'a>,
    pub mixer: Mixer<'a>,
    pub hc_ffn: Hc<'a>,
    pub moe: Moe<'a>,
}

/// Lettore delle righe della tabella a n-grammi quando non è in memoria: riceve il pezzo
/// del modello (file), la posizione nel file di ogni riga e la lunghezza di una riga, e
/// riempie `out` con le righe una dopo l'altra.
pub type RowReader = alloc::boxed::Box<dyn Fn(usize, &[u64], usize, &mut [u8]) -> Result<(), String> + Send + Sync>;

pub struct Ple<'a> {
    pub key: Tensor<'a>,
    pub value: Tensor<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv: Vec<f32>,
    /// Tabella: in memoria (`data` pieno) oppure sul disco, nel pezzo e alla posizione indicati.
    table: Tensor<'a>,
    table_at: (usize, u64),
}

pub struct Model4<'a> {
    pub cfg: Config4,
    pub tok_embd: Tensor<'a>,
    pub output: Tensor<'a>,
    pub out_hc: Hc<'a>,
    pub layers: Vec<Layer4<'a>>,
    pub ple: Ple<'a>,
    reader: Option<RowReader>,
}

/// Righe `r0..r0+n` di un tensore (le righe quantizzate sono indipendenti).
fn rows<'a>(t: &Tensor<'a>, r0: usize, n: usize) -> Tensor<'a> {
    let rb = t.row_bytes();
    Tensor { ty: t.ty, rows: n, cols: t.cols, data: &t.data[r0 * rb..(r0 + n) * rb] }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// softplus con la soglia 20 di Strata/PyTorch.
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln_f64(1.0 + exp(x) as f64) as f32 }
}

/// RMS di ogni blocco da `n` valori di `x`, moltiplicato per `w` (stessa lunghezza di `x`).
fn rms_blocks(x: &[f32], w: &[f32], n: usize, eps: f32, out: &mut [f32]) {
    for (b, chunk) in x.chunks(n).enumerate() {
        let ss = chunk.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let s = 1.0 / libm_sqrt(ss + eps);
        for (i, v) in chunk.iter().enumerate() {
            out[b * n + i] = v * s * w[b * n + i];
        }
    }
}

/// RoPE NEOX sulle prime `dims` dimensioni di `x` (coppie i, i + dims/2). M-RoPE
/// interlacciata delle immagini: la coppia i prende la posizione dell'asse i % 3 (t, h, w;
/// per il testo i tre valori coincidono).
fn rope_partial(x: &mut [f32], dims: usize, pos: [usize; 3], theta: f32) {
    let half = dims / 2;
    for i in 0..half {
        let (c, s) = rope_cos_sin(theta, dims, pos[i % 3], i);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

impl<'a> Model4<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Self, String> {
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "qwen4exp" {
            return Err(format!("architettura {} invece di qwen4exp", arch));
        }
        let k = |s: &str| format!("qwen4exp.{}", s);
        let u = |s: &str| g.get_u64(&k(s)).map(|v| v as usize).ok_or_else(|| format!("metadato mancante: {}", k(s)));
        let arr = |s: &str| -> Result<Vec<u64>, String> {
            g.get(&k(s))
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
                .ok_or_else(|| format!("metadato mancante: {}", k(s)))
        };
        let tok_embd = tensor(g, "token_embd.weight")?;
        let nextn = g.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        let ple_layers = arr("ple.layers")?;
        let cfg = Config4 {
            name: String::from(g.get_str("general.name").unwrap_or("")),
            n_layer: u("block_count")?.checked_sub(nextn).filter(|&n| n > 0 && n <= 1024).ok_or("numero di strati non valido")?,
            d: u("embedding_length")?,
            n_vocab: tok_embd.rows,
            ctx_train: u("context_length").unwrap_or(32768),
            eps: g.get_f32(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            rope_dims: u("rope.dimension_count")?,
            rope_theta: g.get_f32(&k("rope.freq_base")).unwrap_or(1e7),
            full_interval: u("full_attention_interval")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_topk: u("attention.indexer.top_k")?,
            // Blocco dell'indicizzatore: il valore non nullo di attention.compress_ratios.
            idx_block: g
                .get(&k("attention.compress_ratios"))
                .and_then(|v| v.as_arr())
                .and_then(|a| a.iter().filter_map(|v| v.as_u64()).find(|&x| x > 0))
                .unwrap_or(4) as usize,
            gdn_hk: u("ssm.group_count")?,
            gdn_hv: u("ssm.time_step_rank")?,
            gdn_s: u("ssm.state_size")?,
            gdn_conv: u("ssm.conv_kernel")?,
            hc: u("hyper_connection.count")?,
            hc_rank: u("hyper_connection.low_rank")?,
            n_exp: u("expert_count")?,
            n_used: u("expert_used_count")?,
            exp_ff: u("expert_feed_forward_length")?,
            ple_layer: *ple_layers.first().ok_or("strati PLE assenti")? as usize,
            ple_dim: u("embedding_length_per_layer_input")?,
            ple_heads: u("ple.heads_per_ngram")? * (u("ple.ngram_size")? - 1),
            ple_mult: arr("ple.layer_multipliers")?,
            ple_voc: arr("ple.head_vocab_sizes")?,
            ple_off: arr("ple.head_offsets")?,
            ple_eos: u("ple.eos_token_id")? as u32,
        };
        let c = &cfg;
        if c.hc != 4 || c.gdn_conv != 4 || c.ple_heads * c.ple_dim != c.d || c.ple_voc.len() != c.ple_heads || c.ple_mult.len() < 3 {
            return Err(String::from("dimensioni di Qwen4 inattese"));
        }
        // Valori usati come divisori o indici (il file viene dalla rete).
        let nz = [c.d, c.n_head, c.n_head_kv, c.head_dim, c.full_interval, c.idx_heads, c.idx_dim, c.idx_block, c.gdn_hk, c.gdn_hv, c.gdn_s, c.n_exp, c.n_used, c.exp_ff, c.ple_dim];
        if nz.contains(&0)
            || c.n_head_kv > c.n_head
            || c.n_head % c.n_head_kv != 0
            || c.gdn_hv % c.gdn_hk != 0
            || c.n_used > c.n_exp
            || c.rope_dims > c.head_dim
            || c.ple_off.len() != c.ple_heads
            || c.ple_voc.contains(&0)
            || c.ple_layer >= c.n_layer
        {
            return Err(String::from("dimensioni di Qwen4 non valide"));
        }
        let hc = |pfx: &str, inject: bool| -> Result<Hc<'a>, String> {
            let norm = vector(g, &format!("{}_norm.weight", pfx))?;
            let (down, inj, fused) = if inject {
                let di = tensor(g, &format!("{}_down_inject.weight", pfx))?;
                (rows(&di, 0, c.hc_rank), Some(rows(&di, c.hc_rank, c.hc)), di)
            } else {
                let d = tensor(g, &format!("{}_down.weight", pfx))?;
                (d, None, d)
            };
            Ok(Hc { norm, down, inject: inj, up: tensor(g, &format!("{}_up.weight", pfx))?, fused })
        };
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in 0..c.n_layer {
            let b = |s: &str| format!("blk.{}.{}", l, s);
            let mixer = if c.is_qsa(l) {
                Mixer::Qsa {
                    q: tensor(g, &b("attn_q.weight"))?,
                    k: tensor(g, &b("attn_k.weight"))?,
                    v: tensor(g, &b("attn_v.weight"))?,
                    q_norm: vector(g, &b("attn_q_norm.weight"))?,
                    k_norm: vector(g, &b("attn_k_norm.weight"))?,
                    out: tensor(g, &b("attn_output.weight"))?,
                    idx_q: tensor(g, &b("indexer.q_proj.weight"))?,
                    idx_k: tensor(g, &b("indexer.k_proj.weight"))?,
                    idx_qn: vector(g, &b("indexer.q_norm.weight"))?,
                    idx_kn: vector(g, &b("indexer.k_norm.weight"))?,
                }
            } else {
                let qkvg = tensor(g, &b("attn_qkv_gate.weight"))?;
                let conv_ch = 2 * c.gdn_hk * c.gdn_s + c.gdn_hv * c.gdn_s;
                let ba = tensor(g, &b("ssm_beta_alpha.weight"))?;
                Mixer::Gdn {
                    qkv: rows(&qkvg, 0, conv_ch),
                    z: rows(&qkvg, conv_ch, c.gdn_hv * c.gdn_s),
                    beta: rows(&ba, 0, c.gdn_hv),
                    alpha: rows(&ba, c.gdn_hv, c.gdn_hv),
                    qkvz: qkvg,
                    ba,
                    conv: vector(g, &b("ssm_conv1d.weight"))?,
                    dt_bias: vector(g, &b("ssm_dt.bias"))?,
                    a: vector(g, &b("ssm_a"))?,
                    norm: vector(g, &b("ssm_norm.weight"))?,
                    out: tensor(g, &b("ssm_out.weight"))?,
                }
            };
            let moe = Moe {
                router: tensor(g, &b("ffn_gate_inp.weight"))?,
                gate: tensor(g, &b("ffn_gate_exps.weight"))?,
                up: tensor(g, &b("ffn_up_exps.weight"))?,
                down: tensor(g, &b("ffn_down_exps.weight"))?,
                sh_gate: tensor(g, &b("ffn_gate_shexp.weight"))?,
                sh_up: tensor(g, &b("ffn_up_shexp.weight"))?,
                sh_down: tensor(g, &b("ffn_down_shexp.weight"))?,
                sh_gate_inp: vector(g, &b("ffn_gate_inp_shexp.weight"))?,
            };
            if moe.gate.rows != c.n_exp * c.exp_ff || moe.down.rows != c.n_exp * c.d {
                return Err(format!("strato {}: forme degli esperti inattese", l));
            }
            layers.push(Layer4 { hc_attn: hc(&b("hc_attn"), true)?, mixer, hc_ffn: hc(&b("hc_ffn"), true)?, moe });
        }
        let pb = |s: &str| format!("blk.{}.{}", c.ple_layer, s);
        // La tabella può mancare dalla memoria: si leggerà per righe dal disco.
        let ti = g.tensor("per_layer_token_embd.weight").ok_or("tensore mancante: per_layer_token_embd.weight")?;
        // Righe: tutte le dimensioni dopo la prima (alcuni file aggiungono dimensioni da 1).
        if !quant::supported(ti.ty) || ti.dims.len() < 2 || ti.dims[0] as usize != c.ple_dim {
            return Err(format!("tabella a n-grammi in formato {:?} non supportata", ti.ty));
        }
        let table_rows = ti.dims[1..].iter().product::<u64>() as usize;
        let table = Tensor { ty: ti.ty, rows: table_rows, cols: ti.dims[0] as usize, data: g.tensor_data(ti) };
        // Ogni testa dell'hash usa le righe da off a off + voc - 1.
        if c.ple_off.iter().zip(&c.ple_voc).any(|(&o, &v)| o.checked_add(v).is_none_or(|e| e > table.rows as u64)) {
            return Err(String::from("tabella a n-grammi più corta degli indici dell'hash"));
        }
        let ple = Ple {
            key: tensor(g, &pb("ple_key.weight"))?,
            value: tensor(g, &pb("ple_value.weight"))?,
            norm_key: vector(g, &pb("ple_norm_key.weight"))?,
            norm_query: vector(g, &pb("ple_norm_query.weight"))?,
            norm_conv: vector(g, &pb("ple_norm_conv.weight"))?,
            conv: vector(g, &pb("ple_conv1d.weight"))?,
            table,
            table_at: (ti.shard, g.file_offset(ti)),
        };
        let out_hc = hc("output_hc", false)?;
        let output = tensor(g, "output.weight")?;
        Ok(Model4 { cfg, tok_embd, output, out_hc, layers, ple, reader: None })
    }

    /// La tabella a n-grammi è in memoria (altrimenti serve `set_reader`).
    pub fn table_in_memory(&self) -> bool {
        !self.ple.table.data.is_empty()
    }

    /// Byte della tabella a n-grammi.
    pub fn table_bytes(&self) -> u64 {
        (self.ple.table.rows * self.ple.table.row_bytes()) as u64
    }

    /// Lettore delle righe della tabella quando non è in memoria.
    pub fn set_reader(&mut self, r: RowReader) {
        self.reader = Some(r);
    }

    /// Byte dei pesi usati per un token (senza la tabella PLE e gli esperti non scelti).
    pub fn weight_bytes(&self) -> usize {
        let c = &self.cfg;
        let t = |x: &Tensor| x.data.len();
        // Embedding: una riga per token; esperti: solo quelli scelti.
        let mut s = self.tok_embd.row_bytes() + t(&self.output) + t(&self.ple.key) + t(&self.ple.value);
        s += t(&self.out_hc.fused) + t(&self.out_hc.up);
        for l in &self.layers {
            let m = &l.moe;
            s += (t(&m.gate) + t(&m.up) + t(&m.down)) / c.n_exp * c.n_used;
            s += t(&m.router) + t(&m.sh_gate) + t(&m.sh_up) + t(&m.sh_down);
            s += t(&l.hc_attn.fused) + t(&l.hc_attn.up) + t(&l.hc_ffn.fused) + t(&l.hc_ffn.up);
            s += match &l.mixer {
                Mixer::Gdn { qkvz, ba, out, .. } => t(qkvz) + t(ba) + t(out),
                Mixer::Qsa { q, k, v, out, idx_q, idx_k, .. } => t(q) + t(k) + t(v) + t(out) + t(idx_q) + t(idx_k),
            };
        }
        s
    }
}

/// Copia degli stati di `State4` legati alla sequenza (`State4::snapshot`).
pub struct Snap4 {
    pos: usize,
    gdn_state: Vec<Vec<f32>>,
    gdn_hist: Vec<Vec<f32>>,
    idx_tail: Vec<Vec<f32>>,
    ple_hist: Vec<f32>,
    prev: [i64; 2],
}

/// Stato di una conversazione.
pub struct State4 {
    pub ctx: usize,
    pub pos: usize,
    /// Residuo a 4 flussi del token corrente.
    r: Vec<f32>,
    /// Stato del Gated DeltaNet per strato GDN: [testa v][k][v].
    gdn_state: Vec<Vec<f32>>,
    /// Ultimi 3 ingressi grezzi della conv del GDN, per strato GDN.
    gdn_hist: Vec<Vec<f32>>,
    /// Cache K e V in f16 per strato QSA: [posizione][testa kv][dim].
    kc: Vec<Vec<u16>>,
    vc: Vec<Vec<u16>>,
    /// Indicizzatore, per strato QSA: chiavi dei blocchi completi (f32) e chiavi grezze
    /// del blocco in corso (arrotondate a f16, come llama.cpp).
    idx_pooled: Vec<Vec<f32>>,
    idx_tail: Vec<Vec<f32>>,
    /// Ultime 9 righe della norma della conv del PLE (la più vecchia prima).
    ple_hist: Vec<f32>,
    /// Ultimi due token (per l'hash del PLE), il più recente prima; -1 = nessuno.
    prev: [i64; 2],
    /// Posizioni M-RoPE (t, h, w) delle celle di un prompt con immagini; oltre la tabella
    /// la cella c ha posizione c + `pos_delta` su tutti e tre gli assi.
    pos3: Vec<[u32; 3]>,
    pos_delta: i64,
    pub logits: Vec<f32>,
    scratch: Scratch,
}

impl State4 {
    /// Posizioni M-RoPE del prompt (dalla cella 0) e posizione della cella che lo segue.
    pub fn set_positions(&mut self, table: Vec<[u32; 3]>, next: u32) {
        self.pos_delta = next as i64 - table.len() as i64;
        self.pos3 = table;
    }

    /// Posizione (t, h, w) della cella `cell`.
    pub fn pos_of(&self, cell: usize) -> [usize; 3] {
        match self.pos3.get(cell) {
            Some(p) => [p[0] as usize, p[1] as usize, p[2] as usize],
            None => {
                let p = (cell as i64 + self.pos_delta).max(0) as usize;
                [p; 3]
            }
        }
    }

    pub fn new(m: &Model4, ctx: usize, threads: usize) -> Self {
        let c = &m.cfg;
        let n_gdn = (0..c.n_layer).filter(|&l| !c.is_qsa(l)).count();
        let n_qsa = c.n_layer - n_gdn;
        let conv_ch = 2 * c.gdn_hk * c.gdn_s + c.gdn_hv * c.gdn_s;
        quant::init_f16_table();
        State4 {
            ctx,
            pos: 0,
            r: vec![0.0; c.hc * c.d],
            gdn_state: (0..n_gdn).map(|_| vec![0.0; c.gdn_hv * c.gdn_s * c.gdn_s]).collect(),
            gdn_hist: (0..n_gdn).map(|_| vec![0.0; 3 * conv_ch]).collect(),
            kc: (0..n_qsa).map(|_| vec![0; ctx * c.n_head_kv * c.head_dim]).collect(),
            vc: (0..n_qsa).map(|_| vec![0; ctx * c.n_head_kv * c.head_dim]).collect(),
            idx_pooled: (0..n_qsa).map(|_| vec![0.0; ctx.div_ceil(c.idx_block) * c.idx_dim]).collect(),
            idx_tail: (0..n_qsa).map(|_| vec![0.0; c.idx_block * c.idx_dim]).collect(),
            ple_hist: vec![0.0; 9 * c.hc * c.d],
            prev: [-1, -1],
            pos3: Vec::new(),
            pos_delta: 0,
            logits: vec![0.0; c.n_vocab],
            scratch: Scratch::new((c.hc * c.d).max(conv_ch), threads.max(1)),
        }
    }

    /// Copia degli stati che dipendono da tutta la sequenza (DeltaNet, conv, PLE, coda
    /// dell'indicizzatore, ultimi token), per riprendere da questo punto più tardi.
    pub fn snapshot(&self) -> Snap4 {
        Snap4 {
            pos: self.pos,
            gdn_state: self.gdn_state.clone(),
            gdn_hist: self.gdn_hist.clone(),
            idx_tail: self.idx_tail.clone(),
            ple_hist: self.ple_hist.clone(),
            prev: self.prev,
        }
    }

    /// Torna al punto di `snapshot` (la cache KV delle posizioni prima vale ancora).
    pub fn restore(&mut self, s: &Snap4) {
        self.pos = s.pos;
        self.gdn_state.clone_from(&s.gdn_state);
        self.gdn_hist.clone_from(&s.gdn_hist);
        self.idx_tail.clone_from(&s.idx_tail);
        self.ple_hist.clone_from(&s.ple_hist);
        self.prev = s.prev;
    }

    /// Ricomincia da capo (stato ricorrente e storie a zero).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.pos3.clear();
        self.pos_delta = 0;
        for s in self.gdn_state.iter_mut().chain(self.gdn_hist.iter_mut()) {
            s.fill(0.0);
        }
        self.ple_hist.fill(0.0);
        self.prev = [-1, -1];
    }

    /// Byte della cache e degli stati.
    pub fn state_bytes(&self) -> usize {
        let f = |v: &Vec<Vec<f32>>| v.iter().map(|x| x.len() * 4).sum::<usize>();
        let h = |v: &Vec<Vec<u16>>| v.iter().map(|x| x.len() * 2).sum::<usize>();
        f(&self.gdn_state) + f(&self.gdn_hist) + h(&self.kc) + h(&self.vc) + f(&self.idx_pooled) + self.ple_hist.len() * 4
    }
}

impl Model4<'_> {
    /// Lettura HC: (ingresso del sotto-strato, iniezione per flusso).
    fn hc_read(&self, h: &Hc, r: &[f32], par: &dyn Parallel, simd: Simd, sc: &mut Scratch) -> (Vec<f32>, [f32; 4]) {
        let c = &self.cfg;
        let mut xn = vec![0.0; c.hc * c.d];
        rms_blocks(r, &h.norm, c.d, c.eps, &mut xn);
        let mut lo = vec![0.0; c.hc_rank];
        quant::matvec(par, simd, &h.down, &xn, &mut lo, sc);
        for v in lo.iter_mut() {
            *v = silu(*v / c.hc as f32);
        }
        let mut u = vec![0.0; c.hc * c.d];
        quant::matvec(par, simd, &h.up, &lo, &mut u, sc);
        let mut x = vec![0.0; c.d];
        for s in 0..c.hc {
            for i in 0..c.d {
                x[i] += xn[s * c.d + i] * sigmoid(u[s * c.d + i]);
            }
        }
        for v in x.iter_mut() {
            *v /= c.hc as f32;
        }
        let mut inj = [0.0; 4];
        if let Some(t) = &h.inject {
            quant::matvec(par, simd, t, &xn, &mut inj, sc);
        }
        (x, inj)
    }

    fn hc_write(&self, r: &mut [f32], y: &[f32], inj: &[f32; 4]) {
        let d = self.cfg.d;
        for s in 0..self.cfg.hc {
            let w = 2.0 * sigmoid(inj[s] / self.cfg.hc as f32);
            for i in 0..d {
                r[s * d + i] += y[i] * w;
            }
        }
    }

    /// Righe della tabella PLE per il token `t0` con i predecessori `prev` (§3.3).
    pub fn ple_rows(&self, t0: u32, prev: [i64; 2]) -> Vec<u64> {
        let c = &self.cfg;
        let eos = c.ple_eos as i64;
        let mut ctx = [t0 as i64, eos, eos];
        let mut cut = false;
        for s in 1..=2 {
            let t = if cut { -1 } else { prev[s - 1] };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        let per = c.ple_heads / 2;
        let mut rows = vec![0u64; c.ple_heads];
        for n in 2..=3usize {
            let mut mixed = (ctx[0] as u64).wrapping_mul(c.ple_mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(c.ple_mult[j]);
            }
            for g in 0..per {
                let h = (n - 2) * per + g;
                rows[h] = mixed % c.ple_voc[h] + c.ple_off[h];
            }
        }
        rows
    }

    /// Ingresso del blocco PLE per il token `token` con i predecessori `prev`: le 16 righe
    /// della tabella (dalla memoria o dal lettore), in f32, una dopo l'altra (`d` valori).
    pub fn ple_input(&self, token: u32, prev: [i64; 2]) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let p = &self.ple;
        let mut emb = vec![0.0; c.d];
        let rows = self.ple_rows(token, prev);
        if self.table_in_memory() {
            for (h, &row) in rows.iter().enumerate() {
                p.table.dequant_row(row as usize, &mut emb[h * c.ple_dim..(h + 1) * c.ple_dim]);
            }
        } else {
            let read = self.reader.as_ref().ok_or("tabella a n-grammi non in memoria e senza lettore")?;
            let rb = p.table.row_bytes();
            let at: Vec<u64> = rows.iter().map(|&r| p.table_at.1 + r * rb as u64).collect();
            let mut raw = vec![0u8; rows.len() * rb];
            read(p.table_at.0, &at, rb, &mut raw).map_err(|e| format!("lettura della tabella a n-grammi: {}", e))?;
            for h in 0..rows.len() {
                quant::dequant(p.table.ty, &raw[h * rb..(h + 1) * rb], &mut emb[h * c.ple_dim..(h + 1) * c.ple_dim]);
            }
        }
        Ok(emb)
    }

    /// `ple_input` per più token (token, predecessori) in una volta: con la tabella sul
    /// disco tutte le righe in una sola lettura (le letture restano in volo insieme). Uscita:
    /// n × d.
    pub fn ple_inputs(&self, toks: &[(u32, [i64; 2])]) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        let p = &self.ple;
        if self.table_in_memory() {
            let mut out = Vec::with_capacity(toks.len() * c.d);
            for &(t, prev) in toks {
                out.extend_from_slice(&self.ple_input(t, prev)?);
            }
            return Ok(out);
        }
        let read = self.reader.as_ref().ok_or("tabella a n-grammi non in memoria e senza lettore")?;
        let rb = p.table.row_bytes();
        let mut at: Vec<u64> = Vec::with_capacity(toks.len() * c.ple_heads);
        for &(t, prev) in toks {
            at.extend(self.ple_rows(t, prev).iter().map(|&r| p.table_at.1 + r * rb as u64));
        }
        let mut raw = vec![0u8; at.len() * rb];
        read(p.table_at.0, &at, rb, &mut raw).map_err(|e| format!("lettura della tabella a n-grammi: {}", e))?;
        let mut out = vec![0.0; toks.len() * c.d];
        for (i, chunk) in raw.chunks_exact(rb).enumerate() {
            let (k, h) = (i / c.ple_heads, i % c.ple_heads);
            let o = k * c.d + h * c.ple_dim;
            quant::dequant(p.table.ty, chunk, &mut out[o..o + c.ple_dim]);
        }
        Ok(out)
    }

    /// Riga di embedding del token (per i motori su GPU, che la ricevono dalla CPU).
    pub fn embed_row(&self, token: u32, out: &mut [f32]) {
        self.tok_embd.dequant_row(token as usize, out);
    }

    /// Blocco PLE sullo stack (prima della lettura HC dello strato `ple_layer`).
    fn ple(&self, st: &mut State4, token: u32, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        let c = &self.cfg;
        let p = &self.ple;
        let n = c.hc * c.d;
        let emb = self.ple_input(token, st.prev)?;
        let mut key = vec![0.0; n];
        quant::matvec(par, simd, &p.key, &emb, &mut key, &mut st.scratch);
        let mut keyn = vec![0.0; n];
        rms_blocks(&key, &p.norm_key, c.d, c.eps, &mut keyn);
        let mut query = vec![0.0; n];
        rms_blocks(&st.r, &p.norm_query, c.d, c.eps, &mut query);
        let mut value = vec![0.0; c.d];
        quant::matvec(par, simd, &p.value, &emb, &mut value, &mut st.scratch);
        let mut gated = vec![0.0; n];
        for s in 0..c.hc {
            let dot: f32 = (0..c.d).map(|i| keyn[s * c.d + i] * query[s * c.d + i]).sum();
            let sc = dot / libm_sqrt(c.d as f32);
            let root = libm_sqrt(sc.abs().max(1e-6));
            let gate = sigmoid(if sc < 0.0 { -root } else { root });
            for i in 0..c.d {
                gated[s * c.d + i] = value[i] * gate;
            }
        }
        let mut normd = vec![0.0; n];
        rms_blocks(&gated, &p.norm_conv, c.d, c.eps, &mut normd);
        // Conv causale a 4 tap con dilatazione 3: righe t-9, t-6, t-3 della storia e t.
        let h = &st.ple_hist;
        for ch in 0..n {
            let w = &p.conv[ch * 4..ch * 4 + 4];
            let conv = w[0] * h[ch] + w[1] * h[3 * n + ch] + w[2] * h[6 * n + ch] + w[3] * normd[ch];
            st.r[ch] += gated[ch] + silu(conv);
        }
        st.ple_hist.copy_within(n.., 0);
        let last = 8 * n;
        st.ple_hist[last..].copy_from_slice(&normd);
        Ok(())
    }

    /// Gated DeltaNet (§3.6): `gi` è l'indice dello strato fra quelli GDN.
    #[allow(clippy::too_many_arguments)]
    fn gdn(&self, mx: &Mixer, st: &mut State4, gi: usize, x: &[f32], par: &dyn Parallel, simd: Simd) -> Vec<f32> {
        let Mixer::Gdn { qkv, z, beta, alpha, conv, dt_bias, a, norm, out, .. } = mx else { unreachable!() };
        let c = &self.cfg;
        let (hk, hv, s) = (c.gdn_hk, c.gdn_hv, c.gdn_s);
        let ch = 2 * hk * s + hv * s;
        let mut raw = vec![0.0; ch];
        quant::matvec(par, simd, qkv, x, &mut raw, &mut st.scratch);
        let mut zz = vec![0.0; hv * s];
        quant::matvec(par, simd, z, x, &mut zz, &mut st.scratch);
        let mut b = vec![0.0; hv];
        quant::matvec(par, simd, beta, x, &mut b, &mut st.scratch);
        let mut al = vec![0.0; hv];
        quant::matvec(par, simd, alpha, x, &mut al, &mut st.scratch);
        // Conv causale a 4 tap (tap 3 = token corrente) e SiLU su tutti i canali.
        let hist = &mut st.gdn_hist[gi];
        let mut hcv = vec![0.0; ch];
        for i in 0..ch {
            let w = &conv[i * 4..i * 4 + 4];
            let v = w[0] * hist[i] + w[1] * hist[ch + i] + w[2] * hist[2 * ch + i] + w[3] * raw[i];
            hcv[i] = silu(v);
        }
        hist.copy_within(ch.., 0);
        hist[2 * ch..].copy_from_slice(&raw);
        // L2 di q e k per testa, poi q / sqrt(S).
        let l2 = |v: &mut [f32]| {
            let n = libm_sqrt(v.iter().map(|x| x * x).sum::<f32>() + 1e-6);
            for x in v.iter_mut() {
                *x /= n;
            }
        };
        let qs = 1.0 / libm_sqrt(s as f32);
        for h in 0..hk {
            l2(&mut hcv[h * s..(h + 1) * s]);
            for x in hcv[h * s..(h + 1) * s].iter_mut() {
                *x *= qs;
            }
            l2(&mut hcv[hk * s + h * s..hk * s + (h + 1) * s]);
        }
        let mut y = vec![0.0; hv * s];
        let state = SyncPtr(st.gdn_state[gi].as_mut_ptr());
        let yp = SyncPtr(y.as_mut_ptr());
        let hcv = &hcv;
        let per = hv.div_ceil(par.threads().max(1));
        par.run(&|t| {
            let (state, yp) = (state, yp);
            for j in t * per..((t + 1) * per).min(hv) {
                let i = j % hk;
                let q = &hcv[i * s..(i + 1) * s];
                let k = &hcv[hk * s + i * s..hk * s + (i + 1) * s];
                let v = &hcv[2 * hk * s + j * s..2 * hk * s + (j + 1) * s];
                let st = unsafe { core::slice::from_raw_parts_mut(state.0.add(j * s * s), s * s) };
                let beta = sigmoid(b[j]);
                let g = softplus(al[j] + dt_bias[j]) * a[j];
                let decay = exp(g);
                for e in st.iter_mut() {
                    *e *= decay;
                }
                // kv = Sᵀ k, delta = (v − kv) β, S += k ⊗ delta, o = Sᵀ q.
                let mut kv = vec![0.0f32; s];
                for kk in 0..s {
                    let row = &st[kk * s..(kk + 1) * s];
                    for vv in 0..s {
                        kv[vv] += row[vv] * k[kk];
                    }
                }
                let delta: Vec<f32> = (0..s).map(|vv| (v[vv] - kv[vv]) * beta).collect();
                let mut o = vec![0.0f32; s];
                for kk in 0..s {
                    let row = &mut st[kk * s..(kk + 1) * s];
                    for vv in 0..s {
                        row[vv] += k[kk] * delta[vv];
                        o[vv] += row[vv] * q[kk];
                    }
                }
                let ms = o.iter().map(|x| x * x).sum::<f32>() / s as f32;
                let r = 1.0 / libm_sqrt(ms + c.eps);
                let out = unsafe { core::slice::from_raw_parts_mut(yp.0.add(j * s), s) };
                for vv in 0..s {
                    out[vv] = o[vv] * r * norm[vv] * sigmoid(zz[j * s + vv]);
                }
            }
        });
        let mut o = vec![0.0; c.d];
        quant::matvec(par, simd, out, &y, &mut o, &mut st.scratch);
        o
    }

    /// Attenzione piena QSA con l'indicizzatore (§3.5).
    #[allow(clippy::too_many_arguments)]
    fn qsa(&self, mx: &Mixer, st: &mut State4, qi: usize, x: &[f32], par: &dyn Parallel, simd: Simd) -> Result<Vec<f32>, String> {
        let Mixer::Qsa { q, k, v, q_norm, k_norm, out, idx_q, idx_k, idx_qn, idx_kn } = mx else { unreachable!() };
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let pos = st.pos;
        let p3 = st.pos_of(pos);
        let mut qg = vec![0.0; nh * 2 * hd];
        quant::matvec(par, simd, q, x, &mut qg, &mut st.scratch);
        let mut kk = vec![0.0; nkv * hd];
        quant::matvec(par, simd, k, x, &mut kk, &mut st.scratch);
        let mut vv = vec![0.0; nkv * hd];
        quant::matvec(par, simd, v, x, &mut vv, &mut st.scratch);
        let mut qh = vec![0.0; nh * hd];
        for h in 0..nh {
            let src = &qg[h * 2 * hd..h * 2 * hd + hd];
            rms_blocks(src, q_norm, hd, c.eps, &mut qh[h * hd..(h + 1) * hd]);
            rope_partial(&mut qh[h * hd..(h + 1) * hd], c.rope_dims, p3, c.rope_theta);
        }
        let mut kn = vec![0.0; nkv * hd];
        for g in 0..nkv {
            rms_blocks(&kk[g * hd..(g + 1) * hd], k_norm, hd, c.eps, &mut kn[g * hd..(g + 1) * hd]);
            rope_partial(&mut kn[g * hd..(g + 1) * hd], c.rope_dims, p3, c.rope_theta);
        }
        let base = pos * nkv * hd;
        for i in 0..nkv * hd {
            st.kc[qi][base + i] = f32_to_f16(kn[i]);
            st.vc[qi][base + i] = f32_to_f16(vv[i]);
        }
        // Indicizzatore: query del token (norma e RoPE per testa), chiave grezza nella coda
        // del blocco; a blocco completo la media, normalizzata e ruotata alla prima cella.
        let (ih, id, blk) = (c.idx_heads, c.idx_dim, c.idx_block);
        let mut iq = vec![0.0; ih * id];
        quant::matvec(par, simd, idx_q, x, &mut iq, &mut st.scratch);
        let mut iqn = vec![0.0; ih * id];
        for h in 0..ih {
            rms_blocks(&iq[h * id..(h + 1) * id], idx_qn, id, c.eps, &mut iqn[h * id..(h + 1) * id]);
            rope_partial(&mut iqn[h * id..(h + 1) * id], c.rope_dims, p3, c.rope_theta);
        }
        let mut raw = vec![0.0; id];
        quant::matvec(par, simd, idx_k, x, &mut raw, &mut st.scratch);
        let slot = pos % blk;
        for i in 0..id {
            st.idx_tail[qi][slot * id + i] = quant::f16_to_f32(f32_to_f16(raw[i]));
        }
        if slot == blk - 1 {
            let b = pos / blk;
            let mut mean = vec![0.0; id];
            for s in 0..blk {
                for i in 0..id {
                    mean[i] += st.idx_tail[qi][s * id + i];
                }
            }
            for m in mean.iter_mut() {
                *m /= blk as f32;
            }
            let pk = &mut st.idx_pooled[qi][b * id..(b + 1) * id];
            rms_blocks(&mean, idx_kn, id, c.eps, pk);
            let pb = st.pos_of(b * blk);
            let pk = &mut st.idx_pooled[qi][b * id..(b + 1) * id];
            rope_partial(pk, c.rope_dims, pb, c.rope_theta);
        }
        let n_kv = pos + 1;
        let cells = self.select_cells(&st.idx_pooled[qi], &iqn, n_kv);
        let scale = 1.0 / libm_sqrt(hd as f32);
        let mut att = vec![0.0; nh * hd];
        let ap = SyncPtr(att.as_mut_ptr());
        let (kc, vc) = (&st.kc[qi], &st.vc[qi]);
        let (qh, qg, cells) = (&qh, &qg, &cells);
        let per = nh.div_ceil(par.threads().max(1));
        par.run(&|t| {
            let ap = ap;
            for h in t * per..((t + 1) * per).min(nh) {
                let g = h / (nh / nkv);
                let qv = &qh[h * hd..(h + 1) * hd];
                let mut sc = vec![0.0f32; cells.len()];
                let mut mx = f32::NEG_INFINITY;
                for (s, &j) in sc.iter_mut().zip(cells.iter()) {
                    let kr = &kc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                    let d: f32 = (0..hd).map(|i| qv[i] * f16_fast(kr[i])).sum();
                    *s = d * scale;
                    mx = mx.max(*s);
                }
                let mut sum = 0.0;
                for s in sc.iter_mut() {
                    *s = exp(*s - mx);
                    sum += *s;
                }
                let o = unsafe { core::slice::from_raw_parts_mut(ap.0.add(h * hd), hd) };
                for (w, &j) in sc.iter().zip(cells.iter()) {
                    let vr = &vc[(j * nkv + g) * hd..(j * nkv + g + 1) * hd];
                    let w = w / sum;
                    for i in 0..hd {
                        o[i] += w * f16_fast(vr[i]);
                    }
                }
                for i in 0..hd {
                    o[i] *= sigmoid(qg[h * 2 * hd + hd + i]);
                }
            }
        });
        let mut o = vec![0.0; c.d];
        quant::matvec(par, simd, out, &att, &mut o, &mut st.scratch);
        Ok(o)
    }

    /// Celle su cui fare l'attenzione, in ordine crescente. Fino a `dense_limit` celle tutte;
    /// oltre, la coda del blocco incompleto più le celle dei blocchi con il punteggio
    /// Σ_teste relu(chiave del blocco · query) più alto (parità: indice più basso), fino a
    /// `dense_limit` celle; dell'ultimo blocco preso, se non entra tutto, le prime celle.
    fn select_cells(&self, pooled: &[f32], iq: &[f32], n_kv: usize) -> Vec<usize> {
        let c = &self.cfg;
        let width = n_kv.min(c.dense_limit());
        if n_kv <= width {
            return (0..n_kv).collect();
        }
        let (blk, id) = (c.idx_block, c.idx_dim);
        let n_bid = n_kv / blk;
        let mut score: Vec<(f32, usize)> = (0..n_bid)
            .map(|b| {
                let pk = &pooled[b * id..(b + 1) * id];
                let s: f32 = (0..c.idx_heads)
                    .map(|h| {
                        let d: f32 = (0..id).map(|i| pk[i] * iq[h * id + i]).sum();
                        d.max(0.0)
                    })
                    .sum();
                (s, b)
            })
            .collect();
        score.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        let mut cells: Vec<usize> = (n_bid * blk..n_kv).collect();
        let mut budget = width - cells.len();
        for &(_, b) in &score {
            if budget == 0 {
                break;
            }
            let take = budget.min(blk);
            cells.extend(b * blk..b * blk + take);
            budget -= take;
        }
        cells.sort_unstable();
        cells
    }

    /// MoE (§3.7): router softmax su tutti, top-8 rinormalizzati, esperto condiviso.
    fn moe(&self, m: &Moe, st: &mut State4, x: &[f32], par: &dyn Parallel, simd: Simd) -> Vec<f32> {
        let c = &self.cfg;
        let mut logit = vec![0.0; c.n_exp];
        quant::matvec(par, simd, &m.router, x, &mut logit, &mut st.scratch);
        let mx = logit.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p: Vec<f64> = logit.iter().map(|&l| crate::model::exp(l - mx) as f64).collect();
        let sum: f64 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= sum;
        }
        let mut ids: Vec<usize> = (0..c.n_exp).collect();
        ids.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap_or(core::cmp::Ordering::Equal).then(a.cmp(&b)));
        ids.truncate(c.n_used);
        let tot: f64 = ids.iter().map(|&e| p[e]).sum::<f64>().max(1.0 / 16384.0);
        let mut out = vec![0.0; c.d];
        let mut g = vec![0.0; c.exp_ff];
        let mut u = vec![0.0; c.exp_ff];
        let mut y = vec![0.0; c.d];
        for &e in &ids {
            let w = (p[e] / tot) as f32;
            quant::matvec(par, simd, &rows(&m.gate, e * c.exp_ff, c.exp_ff), x, &mut g, &mut st.scratch);
            quant::matvec(par, simd, &rows(&m.up, e * c.exp_ff, c.exp_ff), x, &mut u, &mut st.scratch);
            for i in 0..c.exp_ff {
                g[i] = silu(g[i]) * u[i];
            }
            quant::matvec(par, simd, &rows(&m.down, e * c.d, c.d), &g, &mut y, &mut st.scratch);
            for i in 0..c.d {
                out[i] += w * y[i];
            }
        }
        let sh_ff = m.sh_gate.rows;
        let mut sg = vec![0.0; sh_ff];
        let mut su = vec![0.0; sh_ff];
        quant::matvec(par, simd, &m.sh_gate, x, &mut sg, &mut st.scratch);
        quant::matvec(par, simd, &m.sh_up, x, &mut su, &mut st.scratch);
        for i in 0..sh_ff {
            sg[i] = silu(sg[i]) * su[i];
        }
        quant::matvec(par, simd, &m.sh_down, &sg, &mut y, &mut st.scratch);
        let s = sigmoid((0..c.d).map(|i| m.sh_gate_inp[i] * x[i]).sum());
        for i in 0..c.d {
            out[i] += s * y[i];
        }
        out
    }

    /// Un token alla posizione `st.pos` (che avanza); i logit restano in `st.logits`.
    pub fn forward(&self, st: &mut State4, token: u32, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        self.forward_in(st, token, None, par, simd)
    }

    /// Come `forward`; con `embd` il vettore (per esempio un pezzo d'immagine) prende il
    /// posto della riga dell'embedding, mentre il PLE vede ancora `token`.
    pub fn forward_in(&self, st: &mut State4, token: u32, embd: Option<&[f32]>, par: &dyn Parallel, simd: Simd) -> Result<(), String> {
        let c = &self.cfg;
        if st.pos >= st.ctx {
            return Err(String::from("contesto pieno"));
        }
        if token as usize >= c.n_vocab {
            return Err(String::from("token fuori dal vocabolario"));
        }
        let mut e = vec![0.0; c.d];
        match embd {
            Some(v) if v.len() == c.d => e.copy_from_slice(v),
            Some(v) => return Err(format!("vettore d'ingresso di {} valori invece di {}", v.len(), c.d)),
            None => self.tok_embd.dequant_row(token as usize, &mut e),
        }
        for s in 0..c.hc {
            st.r[s * c.d..(s + 1) * c.d].copy_from_slice(&e);
        }
        let (mut gi, mut qi) = (0, 0);
        for (l, layer) in self.layers.iter().enumerate() {
            if l == c.ple_layer {
                self.ple(st, token, par, simd)?;
            }
            let r = core::mem::take(&mut st.r);
            let (x, inj) = self.hc_read(&layer.hc_attn, &r, par, simd, &mut st.scratch);
            st.r = r;
            let y = if c.is_qsa(l) {
                let y = self.qsa(&layer.mixer, st, qi, &x, par, simd)?;
                qi += 1;
                y
            } else {
                let y = self.gdn(&layer.mixer, st, gi, &x, par, simd);
                gi += 1;
                y
            };
            let mut r = core::mem::take(&mut st.r);
            self.hc_write(&mut r, &y, &inj);
            let (x, inj) = self.hc_read(&layer.hc_ffn, &r, par, simd, &mut st.scratch);
            st.r = r;
            let y = self.moe(&layer.moe, st, &x, par, simd);
            let mut r = core::mem::take(&mut st.r);
            self.hc_write(&mut r, &y, &inj);
            st.r = r;
        }
        let r = core::mem::take(&mut st.r);
        let (x, _) = self.hc_read(&self.out_hc, &r, par, simd, &mut st.scratch);
        st.r = r;
        quant::matvec(par, simd, &self.output, &x, &mut st.logits, &mut st.scratch);
        st.prev = [token as i64, st.prev[0]];
        st.pos += 1;
        Ok(())
    }
}
