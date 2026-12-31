//! Qwen4-35B-A3B (`qwen4exp`) sulla GPU NVIDIA: pesi nella VRAM e lista dei lanci di un
//! token, preparata una volta sola (come `NvModel`). Programmi in `gpu/nvidia/qwen4.comp`
//! più il prodotto Q8_0, la quantizzazione Q8_K e lo SwiGLU dei modelli densi.
//!
//! Per ogni token la CPU scrive nella RAM di sistema la riga di embedding e l'ingresso del
//! blocco PLE (le 16 righe della tabella a n-grammi, lette dall'SSD o dalla RAM) e la
//! posizione; la GPU fa tutto il resto: letture e scritture HC dei 4 flussi, Gated DeltaNet
//! (stato 128 × 128 per testa nella VRAM), attenzione QSA con l'indicizzatore, MoE con la
//! scelta degli esperti, uscita. Gli stati ricorrenti (DeltaNet, anelli delle conv) stanno
//! in un blocco della VRAM azzerato all'inizio di ogni conversazione (`reset`).
//!
//! Dimensioni fisse nei programmi (d 2048, 4 flussi, rango 256, teste 16:2 da 256,
//! indicizzatore 4 × 128, DeltaNet 16/32 teste da 128, 256 esperti da 512): `load` le
//! controlla. Pesi nei formati del file Q4_K_S di bartowski (esperti Q4_K, resto Q8_0,
//! router e β/α in f32, indicizzatore e lettura finale in BF16, convertiti in f32).

use super::*;
use allm_llm::qwen4::{Mixer, Model4};

/// Programmi del motore di Qwen4 (tools/gpu-programmi-nvidia.sh).
static PROG4: [(&str, Bins); 50] = [
    // Esperti in Q2_K, Q3_K, IQ4_XS, Q5_K (kformati.glsl).
    programma!("matvec_q5k_sel"),
    programma!("moe_down_q5k"),
    programma!("matvec_q2k_sel"),
    programma!("matvec_q3k_sel"),
    programma!("matvec_iq4xs_sel"),
    programma!("moe_down_q2k"),
    programma!("moe_down_q3k"),
    programma!("moe_down_iq4xs"),
    programma!("q4_embed"),
    programma!("hc_down"),
    programma!("hc_down_f32"),
    programma!("hc_up"),
    programma!("hc_up_f32"),
    programma!("matvec_f32"),
    programma!("gdn_step"),
    programma!("gdn_ring_b"),
    programma!("hc_prep_b"),
    programma!("qsa_prep"),
    programma!("qsa_score"),
    programma!("qsa_select"),
    programma!("qsa_attn"),
    programma!("qsa_combine"),
    programma!("moe_route"),
    programma!("matvec_q4k_sel"),
    programma!("moe_down"),
    programma!("ple_mix"),
    programma!("matvec_q8_u2"),
    programma!("quant_q8k"),
    programma!("matmul_q8_tc"),
    programma!("swiglu_q8k"),
    // Domanda a blocchi, esperti raggruppati (gate/up e down per formato degli esperti).
    programma!("moe_route_b"),
    programma!("moe_group_b"),
    programma!("moe_fin_b"),
    programma!("swiglu_q8k_b"),
    programma!("moe_sel_b_q4k"),
    programma!("moe_down_b_q4k"),
    programma!("moe_sel_b_q2k"),
    programma!("moe_down_b_q2k"),
    programma!("moe_sel_b_q3k"),
    programma!("moe_down_b_q3k"),
    programma!("moe_sel_b_iq4xs"),
    programma!("moe_down_b_iq4xs"),
    programma!("moe_sel_b_q5k"),
    programma!("moe_down_b_q5k"),
    // Domanda a blocchi: lettura HC, DeltaNet e preparazione QSA di tutti i token insieme.
    programma!("hc_up_b"),
    programma!("gdn_prep_b"),
    programma!("gdn_scan_b"),
    programma!("gdn_out_b"),
    programma!("qsa_prep_b"),
    programma!("qsa_tail_b"),
];

/// Parti dell'attenzione per testa nei programmi (NCH di qwen4.comp).
const NCH: usize = 16;

/// Token per blocco della domanda a blocchi di Qwen4.
pub const NB4: usize = 128;
/// Token per lancio dei prodotti tensoriali (due gruppi da 16 in gl_WorkGroupID.x: i
/// programmi ne gestiscono al massimo 32); il blocco ne fa NB4 / 32 lanci.
const TC_TOK: usize = 32;
const TC_GX: u32 = (TC_TOK / 16) as u32;
/// Colonne massime dei prodotti tensoriali del blocco (x in Q8_K di tutti i token).
const BX_COLS: usize = 8192;
/// Prodotti tensoriali contemporanei con le colonne divise in una tappa, e loro aree.
const SITES: usize = 8;
const SITE_PART: u64 = 4 << 20;
const SITE_CNT: u64 = 4096;
/// Esperti raggruppati del blocco (moe_group_b, GRP_* di qwen4.comp): intestazione e voci
/// (token · 16 + posto), in parole.
const GRP_LIST: usize = 514;

/// Un lancio della lista di un token, da replicare per i token del blocco.
struct Proto {
    prog: &'static str,
    params: Vec<u8>,
    /// Posizioni degli indirizzi in `params`.
    ptrs: Vec<usize>,
    grid: [u32; 3],
    wait: bool,
    /// Lancio unico per tutti i token del blocco (programmi _b, prodotti tensoriali): niente
    /// copie per token.
    batched: bool,
    /// Lancio unico che serve solo con più di `from` token (metà dei prodotti tensoriali dal
    /// token `from`): con blocchi più corti non si invia.
    from: usize,
}

/// Tappa della lista del blocco: i lanci di ogni token, barriera alla fine (`wait`) e, per
/// le tappe che leggono lo stato lasciato dal token precedente (DeltaNet, conv del PLE,
/// chiavi dell'indicizzatore), anche fra un token e l'altro (`seq`); `last_only`: solo per
/// l'ultimo token (lettura finale e logit).
struct Stage {
    /// Lanci unici per tutto il blocco (prima di quelli per token: sono indipendenti), con
    /// il numero di token oltre il quale servono (`Proto::from`).
    once: Vec<([u32; 4], usize)>,
    /// Lanci per token (vuoto se la tappa ha solo lanci unici).
    launches: Vec<Vec<u32>>,
    wait: bool,
    seq: bool,
    last_only: bool,
    /// Programmi della tappa (per il profilo).
    names: String,
}

impl Stage {
    /// Comandi della tappa per n token (la barriera `b` alla fine e, nelle tappe
    /// sequenziali, fra un token e l'altro).
    fn emit(&self, n: usize, b: &[u32], cmds: &mut Vec<u32>) {
        for (w, from) in &self.once {
            if n > *from {
                cmds.extend_from_slice(w);
            }
        }
        if !self.launches.is_empty() {
            let toks = if self.last_only { n - 1..n } else { 0..n };
            for t in toks {
                cmds.extend_from_slice(&self.launches[t]);
                if self.seq && self.wait {
                    cmds.extend_from_slice(b);
                }
            }
        }
        if self.wait && !(self.seq && !self.launches.is_empty()) {
            cmds.extend_from_slice(b);
        }
    }
}

/// Lista della domanda a blocchi: tappe, lanci nella loro arena, posti dei QMD di qsa_attn
/// per token (griglia secondo le celle di quel token).
struct Block {
    stages: Vec<Stage>,
    arena: Arena,
    attn_slots: Vec<Vec<usize>>,
}

/// Costruisce la lista del blocco dai prototipi: per ogni token gli indirizzi che cadono in
/// una delle zone per token (`regions`: inizio della copia del token 0, lunghezza) si
/// spostano alla copia del token. `attn`: indici dei prototipi di qsa_attn.
fn build_block(gpu: &mut Gpu, bufs: &mut Vec<Buf>, codes: &[Code], protos: &[Proto], out_from: usize, regions: &[(u64, u64)], attn: &[usize]) -> Result<Block, String> {
    // Posti: uno per lancio unico, NB4 per lancio per token.
    let slots: usize = protos.iter().map(|p| if p.batched { 1 } else { NB4 }).sum();
    let (params, params_va) = sys_buf(gpu, (slots * PARAMS_SLOT) as u64)?;
    bufs.push(Buf { pa: params.pa, len: params.len });
    let (qmds, qmds_va) = sys_buf(gpu, (slots * QMD_SLOT) as u64)?;
    bufs.push(Buf { pa: qmds.pa, len: qmds.len });
    let mut arena = Arena { params, params_va, qmds, qmds_va, slots, used: 0 };
    let code = |name: &str| &codes[PROG4.iter().position(|p| p.0 == name).unwrap()];
    let mut stages: Vec<Stage> = Vec::new();
    let mut attn_slots: Vec<Vec<usize>> = alloc::vec![Vec::new(); NB4];
    let mut i = 0;
    while i < protos.len() {
        // Tappa: fino al primo lancio con la barriera.
        let mut j = i;
        while j < protos.len() && !protos[j].wait {
            j += 1;
        }
        let end = (j + 1).min(protos.len());
        let group = &protos[i..end];
        let seq = group.iter().any(|p| !p.batched && matches!(p.prog, "gdn_step" | "ple_mix" | "qsa_prep"));
        let last_only = i >= out_from;
        let mut once = Vec::new();
        for pr in group.iter().filter(|p| p.batched) {
            once.push((arena.launch(code(pr.prog), &pr.params, pr.grid)?, pr.from));
        }
        let per_token = group.iter().any(|p| !p.batched);
        let mut launches = Vec::with_capacity(NB4);
        for t in 0..if per_token { NB4 } else { 0 } {
            let mut words = Vec::new();
            for (k, pr) in group.iter().enumerate() {
                if pr.batched {
                    continue;
                }
                let mut params = pr.params.clone();
                for &o in &pr.ptrs {
                    let v = u64::from_le_bytes(params[o..o + 8].try_into().unwrap());
                    if let Some(&(b, l)) = regions.iter().find(|(b, l)| v >= *b && v < b + l) {
                        let _ = b;
                        params[o..o + 8].copy_from_slice(&(v + t as u64 * l).to_le_bytes());
                    }
                }
                if attn.contains(&(i + k)) {
                    attn_slots[t].push(arena.used);
                }
                words.extend_from_slice(&arena.launch(code(pr.prog), &params, pr.grid)?);
            }
            launches.push(words);
        }
        let mut names: Vec<String> = group
            .iter()
            .map(|p| if p.batched { format!("{}[{}x{}x{}]", p.prog, p.grid[0], p.grid[1], p.grid[2]) } else { String::from(p.prog) })
            .collect();
        names.dedup();
        stages.push(Stage { once, launches, wait: protos[end - 1].wait, seq, last_only, names: names.join("+") });
        i = end;
    }
    Ok(Block { stages, arena, attn_slots })
}

/// Copia di Qwen4 sulla GPU NVIDIA, pronta per i token.
pub struct NvQwen4 {
    cmds: Vec<Launch>,
    /// Controllo (posizione, celle dell'attenzione, scelta dell'indicizzatore).
    ctl: Buf,
    /// Ingresso del token: riga di embedding e ingresso PLE (f32, d valori ciascuno).
    inp: Buf,
    logits: Buf,
    logits_vram: u64,
    /// Posti dei QMD di qsa_attn (griglia = teste × parti, secondo le celle).
    attn_slots: Vec<usize>,
    arena: Arena,
    codes: Vec<Code>,
    vram: VramSet,
    /// Stati ricorrenti da azzerare a ogni conversazione (indirizzo virtuale, byte) e loro
    /// copia (riuso della domanda precedente).
    recur: (u64, u64),
    snap: u64,
    /// Domanda a blocchi di NB4 token (lanci rilocati nelle copie per token).
    block: Block,
    /// Byte dell'ingresso di un token (passo fra le copie).
    inp_len: u64,
    n_vocab: usize,
    d: usize,
    dense_limit: usize,
    blk: usize,
    pub ctx: usize,
    pub vram_bytes: u64,
    pub upload_ms: u64,
    pub dispatches: usize,
}

impl Drop for NvQwen4 {
    fn drop(&mut self) {
        MODEL_VRAM.store(0, core::sync::atomic::Ordering::Relaxed);
        self.vram.free();
        for c in &self.codes {
            mem::vram_free(c.pa, c.len);
        }
        let sys: [&Buf; 7] = [&self.ctl, &self.inp, &self.logits, &self.arena.params, &self.arena.qmds, &self.block.arena.params, &self.block.arena.qmds];
        if let Some(gpu) = GPU.lock().as_mut() {
            for b in &sys {
                gpu.vmm.unmap_4k(VA_SYS + b.pa, b.len);
            }
        }
        for b in &sys {
            crate::phys::free(b.pa, b.len);
        }
    }
}

/// Byte nella VRAM di un tensore nel formato della GPU (f32 per F32/BF16/F16).
fn bytes_of(t: &Tensor) -> u64 {
    match t.ty {
        GgmlType::F32 | GgmlType::BF16 | GgmlType::F16 => (t.rows * t.cols * 4) as u64,
        _ => mat_bytes(t),
    }
}

/// Byte della VRAM per posizione di contesto: cache K e V in f16 degli strati QSA, chiavi
/// dei blocchi dell'indicizzatore, tabella RoPE (64 dimensioni).
fn per_pos(m: &Model4) -> u64 {
    let c = &m.cfg;
    let n_qsa = (0..c.n_layer).filter(|&l| c.is_qsa(l)).count() as u64;
    // Più i punteggi dell'indicizzatore (un float ogni idx_block posizioni) per token del blocco.
    n_qsa * (2 * (c.n_head_kv * c.head_dim * 2) as u64 + (c.idx_dim * 4 / c.idx_block) as u64) + 256 + 4 + (NB4 * 4 / c.idx_block) as u64
}

/// Carica Qwen4 nella VRAM. Contesto: `ctx` (se `exact`) o il più grande che entra fino a
/// `ctx`, multiplo di 256.
pub fn load(m: &Model4, ctx: usize, exact: bool) -> Result<NvQwen4, String> {
    let t0 = crate::arch::cpu::rdtsc();
    let c = &m.cfg;
    let ok = c.d == 2048
        && c.hc == 4
        && c.hc_rank == 256
        && c.n_head == 16
        && c.n_head_kv == 2
        && c.head_dim == 256
        && c.rope_dims == 64
        && c.idx_heads == 4
        && c.idx_dim == 128
        && c.idx_block == 4
        && c.gdn_hk == 16
        && c.gdn_hv == 32
        && c.gdn_s == 128
        && c.n_exp == 256
        && c.n_used <= 16
        && c.exp_ff % 256 == 0
        && c.dense_limit() <= NCH * 256;
    if !ok {
        return Err(String::from("dimensioni di Qwen4 diverse da quelle dei programmi della GPU"));
    }
    // Byte dei pesi (stima per scegliere il contesto prima di caricare).
    let mut weights = bytes_of(&m.output) + bytes_of(&m.out_hc.fused) + bytes_of(&m.out_hc.up);
    weights += bytes_of(&m.ple.key) + bytes_of(&m.ple.value);
    for l in &m.layers {
        weights += bytes_of(&l.hc_attn.fused) + bytes_of(&l.hc_attn.up) + bytes_of(&l.hc_ffn.fused) + bytes_of(&l.hc_ffn.up);
        weights += bytes_of(&l.moe.router) + bytes_of(&l.moe.gate) + bytes_of(&l.moe.up) + bytes_of(&l.moe.down);
        weights += bytes_of(&l.moe.sh_gate) + bytes_of(&l.moe.sh_up) + bytes_of(&l.moe.sh_down);
        weights += match &l.mixer {
            Mixer::Gdn { qkvz, ba, out, .. } => bytes_of(qkvz) + bytes_of(ba) + bytes_of(out),
            Mixer::Qsa { q, k, v, out, idx_q, idx_k, .. } => {
                bytes_of(q) + bytes_of(k) + bytes_of(v) + bytes_of(out) + bytes_of(idx_q) + bytes_of(idx_k)
            }
        };
    }
    let n_gdn = (0..c.n_layer).filter(|&l| !c.is_qsa(l)).count() as u64;
    // Stati ricorrenti e loro copia per il riuso fra le richieste.
    let recur = 2 * (n_gdn * ((4 * 8192 + 32 * 128 * 128) * 4) as u64 + 9 * 8192 * 4);
    // Buffer di lavoro dei token del blocco (~700 KiB ciascuno), x del blocco, parziali.
    let work = NB4 as u64 * (768 << 10) + SITES as u64 * (SITE_PART + SITE_CNT);
    let fixed = weights + recur + (m.output.rows as u64 * 4) + work + (64 << 20);
    let free = mem::VRAM.lock().as_ref().map_or(0, |v| v.free_total()).saturating_sub(VRAM_RESERVE.load(core::sync::atomic::Ordering::Relaxed));
    let room = free.saturating_sub(fixed + (256 << 20));
    let fit = (room / per_pos(m)) as usize / 256 * 256;
    let ctx = if exact { ctx } else { ctx.min(fit) } / 256 * 256;
    if ctx < 512 || (ctx as u64) * per_pos(m) > room {
        return Err(format!(
            "VRAM insufficiente: pesi {} MiB, libera {} MiB, contesto {} ({} MiB)",
            weights >> 20,
            free >> 20,
            ctx.max(512),
            (ctx.max(512) as u64 * per_pos(m)) >> 20
        ));
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (passo calcolo)")?;
    let mut vram = VramSet(Vec::new());
    let mut codes: Vec<Code> = Vec::new();
    let mut bufs: Vec<Buf> = Vec::new();
    let res = (|| {
        for (_, b) in PROG4.iter() {
            let (code, template) = b.get();
            let len = (code.len() as u64 + 1024).next_multiple_of(256);
            let mut padded = alloc::vec![0u8; len as usize];
            padded[..code.len()].copy_from_slice(code);
            let pa = upload(gpu, rpc, &padded)?;
            codes.push(Code { pa, len, va: VA_VRAM + pa, template });
        }
        let (stage_buf, stage_va) = sys_buf(gpu, STAGE)?;
        let mut st = Stager { buf: stage_buf, va: stage_va, bytes: 0 };
        let r = build(m, ctx, gpu, rpc, &mut vram, &codes, &mut bufs, &mut st);
        gpu.vmm.unmap_4k(st.va, st.buf.len);
        crate::phys::free(st.buf.pa, st.buf.len);
        r
    })();
    match res {
        Ok(mut q) => {
            q.codes = codes;
            q.vram_bytes = vram.total();
            q.vram = vram;
            q.upload_ms = crate::arch::cpu::elapsed_us(t0) / 1000;
            MODEL_VRAM.store(q.vram_bytes, core::sync::atomic::Ordering::Relaxed);
            Ok(q)
        }
        Err(e) => {
            vram.free();
            for c in &codes {
                mem::vram_free(c.pa, c.len);
            }
            for b in &bufs {
                gpu.vmm.unmap_4k(VA_SYS + b.pa, b.len);
                crate::phys::free(b.pa, b.len);
            }
            Err(e)
        }
    }
}

/// Matrice in f32 nella VRAM (dai pesi F32, F16 o BF16): indirizzo fisico.
fn upload_f32(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, t: &Tensor) -> Result<u64, String> {
    let n = t.rows * t.cols;
    let at = vram.take(n as u64 * 4)?;
    let rb = t.row_bytes();
    let cols = t.cols;
    st.put_with(gpu, rpc, at, n * 4, cols * 4, |off, out| {
        let r0 = off / (cols * 4);
        let mut row = alloc::vec![0.0f32; cols];
        for (i, o) in out.chunks_mut(cols * 4).enumerate() {
            allm_llm::quant::dequant(t.ty, &t.data[(r0 + i) * rb..(r0 + i + 1) * rb], &mut row);
            for (k, v) in row.iter().enumerate() {
                o[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    })?;
    Ok(at)
}

fn floats(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, v: &[f32]) -> Result<u64, String> {
    let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    let at = vram.take(b.len() as u64)?;
    st.put(gpu, rpc, at, &b)?;
    Ok(at)
}

/// Programmi di una matrice degli esperti: righe scelte e uscita del MoE di un token, poi
/// gli stessi con gli esperti raggruppati della domanda a blocchi (con le righe per gruppo;
/// None se le dimensioni non vanno bene per quel programma).
struct ExpertProgs {
    sel: &'static str,
    down: &'static str,
    sel_b: Option<(&'static str, usize)>,
    down_b: Option<(&'static str, usize)>,
}

/// Matrice degli esperti (Q4_K, Q2_K, Q3_K, IQ4_XS o Q5_K) nella VRAM, con i suoi programmi
/// (`ff` righe per esperto in gate e up, colonne del down).
fn expert_mat(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, t: &Tensor, ff: usize) -> Result<(Mat, ExpertProgs), String> {
    let m = upload_mat(gpu, rpc, st, vram, t)?;
    // Programmi generici (kformati.glsl): un warp per due righe di gate/up, ff / 64 lane per
    // riga del down (potenza di 2 fino a 32). Q4_K: 32 righe di gate/up e 128 del down per
    // gruppo (pesi nei registri), down solo con ff = 512.
    let per = ff / 64;
    let kx_down = per.is_power_of_two() && (4..=32).contains(&per);
    let kx = |sel_b: &'static str, down_b: &'static str| (Some((sel_b, 16)), if kx_down { Some((down_b, 8 * (32 / per))) } else { None });
    let (sel, down, (sel_b, down_b)) = match m.kind {
        Kind::Q4K => (
            "matvec_q4k_sel",
            "moe_down",
            (if ff % 32 == 0 { Some(("moe_sel_b_q4k", 32)) } else { None }, if ff == 512 { Some(("moe_down_b_q4k", 128)) } else { None }),
        ),
        Kind::Q2K => ("matvec_q2k_sel", "moe_down_q2k", kx("moe_sel_b_q2k", "moe_down_b_q2k")),
        Kind::Q3K => ("matvec_q3k_sel", "moe_down_q3k", kx("moe_sel_b_q3k", "moe_down_b_q3k")),
        Kind::IQ4XS => ("matvec_iq4xs_sel", "moe_down_iq4xs", kx("moe_sel_b_iq4xs", "moe_down_b_iq4xs")),
        Kind::Q5K => ("matvec_q5k_sel", "moe_down_q5k", kx("moe_sel_b_q5k", "moe_down_b_q5k")),
        _ => return Err(format!("esperti in formato {:?} non ancora supportati sulla GPU NVIDIA", t.ty)),
    };
    Ok((m, ExpertProgs { sel, down, sel_b, down_b }))
}

/// Matrice Q8_0 (riordinata) o Q4_K nella VRAM; errore per gli altri formati.
fn quant_mat(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, t: &Tensor, want: Kind) -> Result<Mat, String> {
    let m = upload_mat(gpu, rpc, st, vram, t)?;
    if m.kind != want {
        return Err(format!("tensore in formato {:?} invece di {:?}", t.ty, want));
    }
    Ok(m)
}

#[allow(clippy::too_many_arguments)]
fn build(
    m: &Model4,
    ctx: usize,
    gpu: &mut Gpu,
    rpc: &mut Rpc,
    vram: &mut VramSet,
    codes: &[Code],
    bufs: &mut Vec<Buf>,
    st: &mut Stager,
) -> Result<NvQwen4, String> {
    let c = &m.cfg;
    let prog = |name: &str| &codes[PROG4.iter().position(|p| p.0 == name).unwrap()];
    let a = |pa: u64| VA_VRAM + pa;
    let mut sys = |gpu: &mut Gpu, len: u64| -> Result<(Buf, u64), String> {
        let (b, va) = sys_buf(gpu, len)?;
        bufs.push(Buf { pa: b.pa, len: b.len });
        Ok((b, va))
    };
    let d = c.d;
    // Controllo e ingresso del token, una pagina (o più) per token del blocco.
    let mut regions: Vec<(u64, u64)> = Vec::new();
    let (ctl, ctl_va) = sys(gpu, PAGE * NB4 as u64)?;
    regions.push((ctl_va, PAGE));
    let inp_len = (2 * d as u64 * 4).next_multiple_of(PAGE);
    let (inp, inp_va) = sys(gpu, inp_len * NB4 as u64)?;
    regions.push((inp_va, inp_len));
    let (logits, _) = sys(gpu, (m.output.rows as u64 * 4).next_multiple_of(PAGE))?;
    let logits_vram = vram.take(m.output.rows as u64 * 4)?;
    let slots = 40 * c.n_layer + 64;
    let (params, params_va) = sys(gpu, (slots * PARAMS_SLOT) as u64)?;
    let (qmds, qmds_va) = sys(gpu, (slots * QMD_SLOT) as u64)?;
    let mut arena = Arena { params, params_va, qmds, qmds_va, slots, used: 0 };

    // Buffer di lavoro (byte), uno per token del blocco (NB4 copie consecutive): le copie
    // del token t stanno a t · lunghezza (arrotondata) dalla prima.
    let f = |n: usize| (n * 4) as u64;
    let mut vram_w: (&mut VramSet, &mut Vec<(u64, u64)>) = (&mut *vram, &mut regions);
    fn wt(w: &mut (&mut VramSet, &mut Vec<(u64, u64)>), len: u64) -> Result<u64, String> {
        let l = len.max(256).next_multiple_of(256);
        let pa = w.0.take(l * NB4 as u64)?;
        w.1.push((VA_VRAM + pa, l));
        Ok(pa)
    }
    let nr = c.hc * d;
    let ra = wt(&mut vram_w, f(nr))?;
    let rb = wt(&mut vram_w, f(nr))?;
    // Proiezioni giù della lettura HC: copie per token consecutive senza spazi (passo =
    // righe), come le scrive il prodotto tensoriale del blocco.
    fn wt_exact(w: &mut (&mut VramSet, &mut Vec<(u64, u64)>), len: u64) -> Result<u64, String> {
        let l = len.next_multiple_of(16);
        let pa = w.0.take((l * NB4 as u64).next_multiple_of(256))?;
        w.1.push((VA_VRAM + pa, l));
        Ok(pa)
    }
    let lo = [wt_exact(&mut vram_w, f(c.hc_rank + c.hc))?, wt_exact(&mut vram_w, f(c.hc_rank + c.hc))?];
    let scale = wt(&mut vram_w, f(c.hc))?;
    let x = wt(&mut vram_w, f(d))?;
    let pe = wt(&mut vram_w, f(d))?;
    let y = wt(&mut vram_w, f(d))?;
    let ff_all = c.n_used * c.exp_ff;
    let qn_max = ff_all.max(d);
    let xq = wt(&mut vram_w, qn_max as u64)?;
    let xd = wt(&mut vram_w, f(qn_max / 256))?;
    let xs = wt(&mut vram_w, f(qn_max / 16))?;
    let conv_ch = 2 * c.gdn_hk * c.gdn_s + c.gdn_hv * c.gdn_s;
    let raw = wt(&mut vram_w, f(conv_ch + c.gdn_hv * c.gdn_s))?;
    let ba = wt(&mut vram_w, f(2 * c.gdn_hv))?;
    let gy = wt(&mut vram_w, f(c.gdn_hv * c.gdn_s))?;
    // DeltaNet a blocchi: q, k, v, β e decadimento di ogni token (gdn_prep_b → gdn_scan_b).
    let gp = wt(&mut vram_w, f(2 * c.gdn_hk * c.gdn_s + c.gdn_hv * c.gdn_s + 2 * c.gdn_hv))?;
    let qg = wt(&mut vram_w, f(c.n_head * 2 * c.head_dim))?;
    let kk = wt(&mut vram_w, f(c.n_head_kv * c.head_dim))?;
    let vv = wt(&mut vram_w, f(c.n_head_kv * c.head_dim))?;
    let iq = wt(&mut vram_w, f(c.idx_heads * c.idx_dim))?;
    let ik = wt(&mut vram_w, f(c.idx_dim))?;
    let qh = wt(&mut vram_w, f(c.n_head * c.head_dim))?;
    let iqh = wt(&mut vram_w, f(c.idx_heads * c.idx_dim))?;
    let att = wt(&mut vram_w, f(c.n_head * c.head_dim))?;
    let part_o = wt(&mut vram_w, f(c.n_head * NCH * c.head_dim))?;
    let part_ms = wt(&mut vram_w, f(c.n_head * NCH * 2))?;
    let score = wt(&mut vram_w, f(ctx / c.idx_block))?;
    let cells = wt(&mut vram_w, f(NCH * 256))?;
    let logit = wt(&mut vram_w, f(c.n_exp + 1))?;
    let ids = wt(&mut vram_w, f(16))?;
    let ew = wt(&mut vram_w, f(16))?;
    let shg = wt(&mut vram_w, f(1))?;
    let gbuf = wt(&mut vram_w, f(ff_all))?;
    let ubuf = wt(&mut vram_w, f(ff_all))?;
    let sh_ff = m.layers[0].moe.sh_gate.rows;
    let sg = wt(&mut vram_w, f(sh_ff))?;
    let su = wt(&mut vram_w, f(sh_ff))?;
    // Uscite dei down degli esperti raggruppati, per posto fra gli scelti (solo blocco).
    let part = wt(&mut vram_w, f(c.n_used * d))?;
    // Uscita dell'esperto condiviso (solo blocco: prodotto di tutti i token insieme).
    let ysh = wt(&mut vram_w, f(d))?;
    let key = wt(&mut vram_w, f(nr))?;
    let value = wt(&mut vram_w, f(d))?;
    drop(vram_w);
    // Passo (in float) fra le copie per token di un buffer di lavoro.
    let stride = |pa: u64| -> u32 { regions.iter().find(|r| r.0 == VA_VRAM + pa).map_or(0, |r| (r.1 / 4) as u32) };
    // Solo per il blocco: x in Q8_K di tutti i token (consecutivi) e, per i prodotti con le
    // colonne divise, parziali e contatori (azzerati qui; ogni prodotto li rimette a zero).
    let bx = (
        vram.take((NB4 * BX_COLS) as u64)?,
        vram.take((NB4 * BX_COLS / 256 * 4) as u64)?,
        vram.take((NB4 * BX_COLS / 16 * 4) as u64)?,
    );
    // Esperti raggruppati (moe_group_b): intestazione e fino a 16 voci per token.
    let grp = vram.take(((GRP_LIST + NB4 * 16) * 4) as u64)?;
    let mut sites = [(0u64, 0u64); SITES];
    for s in sites.iter_mut() {
        *s = (vram.take(SITE_PART)?, vram.take(SITE_CNT)?);
        gpu.fill(rpc, a(s.1), SITE_CNT, 0)?;
    }
    // Tabella RoPE (64 dimensioni): (cos, sin) per posizione e coppia, come la CPU.
    let half = c.rope_dims / 2;
    let mut table: Vec<u8> = Vec::with_capacity(ctx * half * 8);
    for pos in 0..ctx {
        for i in 0..half {
            let (co, si) = allm_llm::model::rope_cos_sin(c.rope_theta, c.rope_dims, pos, i);
            table.extend_from_slice(&co.to_le_bytes());
            table.extend_from_slice(&si.to_le_bytes());
        }
    }
    let rope = vram.take(table.len() as u64)?;
    st.put(gpu, rpc, rope, &table)?;
    drop(table);
    // Stati ricorrenti: per ogni strato DeltaNet l'anello della conv (4 × 8192) e lo stato
    // (32 × 128 × 128), poi l'anello della conv del PLE (9 × 8192); tutti in un blocco.
    let n_gdn = (0..c.n_layer).filter(|&l| !c.is_qsa(l)).count();
    let gdn_hist = f(4 * conv_ch);
    let gdn_state = f(c.gdn_hv * c.gdn_s * c.gdn_s);
    // Dopo gli anelli, le code del blocco in corso dell'indicizzatore (una per strato QSA):
    // anche loro cambiano con la generazione e fanno parte della copia per il riuso.
    let n_qsa = c.n_layer - n_gdn;
    let tail_len = f(c.idx_block * c.idx_dim);
    let recur_len = n_gdn as u64 * (gdn_hist + gdn_state) + f(9 * nr) + n_qsa as u64 * tail_len;
    let recur = vram.take(recur_len)?;
    gpu.fill(rpc, a(recur), recur_len.next_multiple_of(4), 0)?;
    // Copia degli stati alla fine della domanda (riuso fra le richieste).
    let snap = vram.take(recur_len)?;
    let mut tail_next = recur + n_gdn as u64 * (gdn_hist + gdn_state) + f(9 * nr);

    let mut cmds: Vec<Launch> = Vec::new();
    let mut attn_slots: Vec<usize> = Vec::new();
    // Indici dei prototipi di qsa_attn (non coincidono con i posti dell'arena: ci sono lanci
    // solo della lista di un token e solo del blocco).
    let mut attn_protos: Vec<usize> = Vec::new();
    // Prototipi dei lanci (programma, parametri, indirizzi da rilocare, gruppi, barriera):
    // da qui la lista del blocco di NB4 token.
    let protos: core::cell::RefCell<Vec<Proto>> = core::cell::RefCell::new(Vec::new());
    let call_w = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, groups: u32, wait: bool| -> Result<(), String> {
        let label = PROG4.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        cmds.push((arena.launch(prog(name), &args.0, [groups.max(1), 1, 1])?, wait, label, groups));
        protos.borrow_mut().push(Proto { prog: label, params: args.0, ptrs: args.1, grid: [groups.max(1), 1, 1], wait, batched: false, from: 0 });
        Ok(())
    };
    // Lancio solo della lista di un token (per il blocco ci sono lanci _b a parte).
    let call_single = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, groups: u32, wait: bool| -> Result<(), String> {
        let label = PROG4.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        cmds.push((arena.launch(prog(name), &args.0, [groups.max(1), 1, 1])?, wait, label, groups));
        Ok(())
    };
    // Lancio solo del blocco, unico per tutti i token (`from`: serve solo con più token).
    let call_block_from = |name: &str, args: Args, grid: [u32; 3], wait: bool, from: usize| {
        let label = PROG4.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        protos.borrow_mut().push(Proto { prog: label, params: args.0, ptrs: args.1, grid, wait, batched: true, from });
    };
    let call_block = |name: &str, args: Args, grid: [u32; 3], wait: bool| call_block_from(name, args, grid, wait, 0);
    // Lancio solo del blocco, ripetuto per ogni token.
    let call_tokens = |name: &str, args: Args, groups: u32, wait: bool| {
        let label = PROG4.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        protos.borrow_mut().push(Proto { prog: label, params: args.0, ptrs: args.1, grid: [groups.max(1), 1, 1], wait, batched: false, from: 0 });
    };
    // Prodotti Q8_0 densi: nella lista di un token matvec_q8_u2; nel blocco, se le copie per
    // token di ingresso e uscita sono consecutive (passo = colonne / righe), x in Q8_K per
    // tutti i token (`quant`: solo il primo prodotto di un gruppo con lo stesso ingresso) e un
    // prodotto con le unità tensoriali, pesi letti una volta; altrimenti matvec per token.
    // Colonne divise in ks pezzi se i gruppi sarebbero pochi (come nei modelli densi), con
    // un'area di parziali e contatori per prodotto contemporaneo della tappa (`site`).
    let q8 = |w: &Mat, src: u64, dst: u64| -> (Args, u32) {
        (Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(src).ptr(dst).u(w.rows).u(w.cols), w.rows.div_ceil(MATVEC_ROWS_PER_GROUP))
    };
    let tc_mm = super::TC_MM.load(core::sync::atomic::Ordering::Relaxed);
    let site_n = core::cell::Cell::new(0usize);
    // Solo il blocco: prodotto con le unità tensoriali se possibile, altrimenti `per_token`
    // (matvec_q8_u2 per token). `src` 0: x in Q8_K già pronta (hc_prep_b).
    let tc_or_tokens = |w: &Mat, src: u64, dst: u64, wait: bool, quant: bool, per_token: Option<(Args, u32)>| -> Result<(), String> {
        // Tappa nuova (l'ultimo lancio ha la barriera): aree dei parziali di nuovo libere.
        // x in Q8_K si riscrive solo fuori dalle tappe con un prodotto che la legge.
        {
            let pr = protos.borrow();
            let from = pr.iter().rposition(|p| p.wait).map_or(0, |i| i + 1);
            if from == pr.len() {
                site_n.set(0);
            } else if quant && pr[from..].iter().any(|p| p.prog == "matmul_q8_tc") {
                return Err(String::from("Qwen4: x in Q8_K riscritta mentre un prodotto la legge"));
            }
        }
        let ok = tc_mm && w.kind == Kind::Q8 && w.cols % 256 == 0 && w.cols as usize <= BX_COLS && (src == 0 || stride(src) == w.cols) && stride(dst) == w.rows && site_n.get() < SITES;
        if !ok {
            let (ar, g) = per_token.ok_or("Qwen4: prodotto del blocco senza alternativa per token")?;
            call_tokens("matvec_q8_u2", ar, g, wait);
            if wait {
                site_n.set(0);
            }
            return Ok(());
        }
        if quant && src != 0 {
            call_block("quant_q8k", Args::new().ptr(a(src)).ptr(a(bx.0)).ptr(a(bx.1)).ptr(a(bx.2)), [NB4 as u32 * w.cols / 256, 1, 1], true);
            site_n.set(0);
        }
        let groups = w.rows.div_ceil(64);
        let all = TC_GX * groups;
        let mut ks = if all >= 256 { 1 } else { 256u32.div_ceil(all).min(w.cols / 256 / 2).clamp(1, 16) };
        while ks > 1 && ks as u64 * 32 * w.rows as u64 * 4 > SITE_PART {
            ks -= 1;
        }
        let halves = NB4 / TC_TOK;
        if ks > 1 && site_n.get() + halves > SITES {
            return Err(String::from("Qwen4: troppi prodotti tensoriali con le colonne divise in una tappa"));
        }
        for h in 0..halves as u64 {
            let (part, cnt) = if ks > 1 {
                let s = sites[site_n.get()];
                site_n.set(site_n.get() + 1);
                (a(s.0), a(s.1))
            } else {
                (0, 0)
            };
            // Metà h: token h · TC_TOK.. (x in Q8_K e uscite consecutive per token).
            let t0 = h * TC_TOK as u64;
            let (cols, rows) = (w.cols as u64, w.rows as u64);
            let args = Args::new()
                .ptr(a(w.qs))
                .ptr(a(bx.0) + t0 * cols)
                .ptr(a(bx.1) + t0 * (cols / 256) * 4)
                .ptr(a(bx.2) + t0 * (cols / 16) * 4)
                .ptr(a(dst) + t0 * rows * 4)
                .u(w.rows)
                .u(w.cols)
                .u(ks)
                .u(TC_GX)
                .ptr(part)
                .ptr(cnt)
                .ptr(a(w.sc));
            call_block_from("matmul_q8_tc", args, [TC_GX, groups, ks], wait && h + 1 == halves as u64, t0 as usize);
        }
        if wait {
            site_n.set(0);
        }
        Ok(())
    };
    let dense = |cmds: &mut Vec<Launch>, arena: &mut Arena, w: &Mat, src: u64, dst: u64, wait: bool, quant: bool| -> Result<(), String> {
        let (ar, g) = q8(w, a(src), a(dst));
        call_single(cmds, arena, "matvec_q8_u2", ar.clone(), g, wait)?;
        tc_or_tokens(w, src, dst, wait, quant, Some((ar, g)))
    };
    let f32mv = |w: u64, rows: usize, cols: usize, src: u64, dst: u64| -> (Args, u32) {
        (Args::new().ptr(a(w)).ptr(src).ptr(dst).u(rows as u32).u(cols as u32), (rows as u32).div_ceil(8))
    };

    // Ingresso: 4 flussi = embedding, ingresso PLE nella VRAM.
    call_w(
        &mut cmds,
        &mut arena,
        "q4_embed",
        Args::new().ptr(inp_va).ptr(a(ra)).ptr(inp_va + f(d)).ptr(a(pe)),
        (nr as u32).div_ceil(256),
        true,
    )?;
    // Residuo a turno fra ra e rb; proiezioni giù a turno fra lo[0] e lo[1] (la scrittura in
    // sospeso usa l'iniezione della lettura precedente).
    let mut cur = ra;
    let mut li = 0usize;
    let mut pending = false;
    // Lettura HC: (pesi, f32?) → x; aggiorna cur, li.
    let hc_read = |cmds: &mut Vec<Launch>,
                       arena: &mut Arena,
                       gpu: &mut Gpu,
                       rpc: &mut Rpc,
                       st: &mut Stager,
                       vram: &mut VramSet,
                       h: &allm_llm::qwen4::Hc,
                       pending: bool,
                       cur: &mut u64,
                       li: &mut usize,
                       block: bool|
     -> Result<(), String> {
        let gamma = floats(gpu, rpc, st, vram, &h.norm)?;
        let other = if *cur == ra { rb } else { ra };
        let prev_inj = a(lo[1 - *li]) + f(c.hc_rank);
        let rows = h.fused.rows as u32;
        // Nel blocco (se il prodotto tensoriale è possibile): hc_prep_b per (flusso, token),
        // poi la proiezione giù di tutti i token con i pesi letti una volta.
        let tc = block && tc_mm && h.fused.ty == GgmlType::Q8_0 && h.up.ty == GgmlType::Q8_0 && h.fused.cols == nr && stride(lo[*li]) == rows;
        if tc {
            let wd = quant_mat(gpu, rpc, st, vram, &h.fused, Kind::Q8)?;
            let wu = quant_mat(gpu, rpc, st, vram, &h.up, Kind::Q8)?;
            let args = Args::new()
                .ptr(a(*cur))
                .ptr(a(y))
                .ptr(prev_inj)
                .ptr(a(gamma))
                .ptr(a(wd.qs))
                .ptr(a(wd.sc))
                .ptr(a(other))
                .ptr(a(lo[*li]))
                .ptr(a(scale))
                .u(rows)
                .u(pending as u32)
                .f(c.eps);
            call_single(cmds, arena, "hc_down", args, rows.div_ceil(8), true)?;
            let pargs = Args::new()
                .ptr(a(*cur))
                .ptr(a(y))
                .ptr(prev_inj)
                .ptr(a(gamma))
                .ptr(a(other))
                .ptr(a(scale))
                .ptr(a(bx.0))
                .ptr(a(bx.1))
                .ptr(a(bx.2))
                .ptr(ctl_va)
                .u(pending as u32)
                .f(c.eps)
                .u(stride(*cur))
                .u(stride(y))
                .u(stride(lo[1 - *li]))
                .u(stride(scale));
            call_block("hc_prep_b", pargs, [c.hc as u32, NB4 as u32, 1], true);
            tc_or_tokens(&wd, 0, lo[*li], true, false, None)?;
            let args = Args::new().ptr(a(lo[*li])).ptr(a(wu.qs)).ptr(a(wu.sc)).ptr(a(other)).ptr(a(gamma)).ptr(a(scale)).ptr(a(x));
            call_single(cmds, arena, "hc_up", args, (d / 8) as u32, true)?;
            // Nel blocco: un lancio per tutti i token (gruppi da 32 valori × 32 token).
            let args = Args::new()
                .ptr(a(lo[*li]))
                .ptr(a(wu.qs))
                .ptr(a(wu.sc))
                .ptr(a(other))
                .ptr(a(gamma))
                .ptr(a(scale))
                .ptr(a(x))
                .ptr(ctl_va)
                .u(stride(lo[*li]))
                .u(stride(other))
                .u(stride(scale))
                .u(stride(x));
            call_block("hc_up_b", args, [(d / 32) as u32, (NB4 / 32) as u32, 1], true);
        } else if h.fused.ty == GgmlType::Q8_0 && h.up.ty == GgmlType::Q8_0 {
            let wd = quant_mat(gpu, rpc, st, vram, &h.fused, Kind::Q8)?;
            let wu = quant_mat(gpu, rpc, st, vram, &h.up, Kind::Q8)?;
            let args = Args::new()
                .ptr(a(*cur))
                .ptr(a(y))
                .ptr(prev_inj)
                .ptr(a(gamma))
                .ptr(a(wd.qs))
                .ptr(a(wd.sc))
                .ptr(a(other))
                .ptr(a(lo[*li]))
                .ptr(a(scale))
                .u(rows)
                .u(pending as u32)
                .f(c.eps);
            call_w(cmds, arena, "hc_down", args, rows.div_ceil(8), true)?;
            let args = Args::new().ptr(a(lo[*li])).ptr(a(wu.qs)).ptr(a(wu.sc)).ptr(a(other)).ptr(a(gamma)).ptr(a(scale)).ptr(a(x));
            call_w(cmds, arena, "hc_up", args, (d / 8) as u32, true)?;
        } else {
            let wd = upload_f32(gpu, rpc, st, vram, &h.fused)?;
            let wu = upload_f32(gpu, rpc, st, vram, &h.up)?;
            let args = Args::new()
                .ptr(a(*cur))
                .ptr(a(y))
                .ptr(prev_inj)
                .ptr(a(gamma))
                .ptr(a(wd))
                .ptr(a(other))
                .ptr(a(lo[*li]))
                .ptr(a(scale))
                .u(rows)
                .u(pending as u32)
                .f(c.eps);
            call_w(cmds, arena, "hc_down_f32", args, rows.div_ceil(8), true)?;
            let args = Args::new().ptr(a(lo[*li])).ptr(a(wu)).ptr(a(other)).ptr(a(gamma)).ptr(a(scale)).ptr(a(x));
            call_w(cmds, arena, "hc_up_f32", args, (d / 8) as u32, true)?;
        }
        *cur = other;
        *li = 1 - *li;
        Ok(())
    };

    let mut gi = 0usize;
    let mut qi = 0usize;
    for (l, layer) in m.layers.iter().enumerate() {
        if l == c.ple_layer {
            let p = &m.ple;
            let wk = quant_mat(gpu, rpc, st, vram, &p.key, Kind::Q8)?;
            let wv = quant_mat(gpu, rpc, st, vram, &p.value, Kind::Q8)?;
            dense(&mut cmds, &mut arena, &wk, pe, key, false, true)?;
            dense(&mut cmds, &mut arena, &wv, pe, value, true, false)?;
            let nk = floats(gpu, rpc, st, vram, &p.norm_key)?;
            let nq = floats(gpu, rpc, st, vram, &p.norm_query)?;
            let nc = floats(gpu, rpc, st, vram, &p.norm_conv)?;
            let cw = floats(gpu, rpc, st, vram, &p.conv)?;
            let other = if cur == ra { rb } else { ra };
            let hist = recur + n_gdn as u64 * (gdn_hist + gdn_state);
            let args = Args::new()
                .ptr(a(cur))
                .ptr(a(y))
                .ptr(a(lo[1 - li]) + f(c.hc_rank))
                .ptr(a(key))
                .ptr(a(value))
                .ptr(a(nk))
                .ptr(a(nq))
                .ptr(a(nc))
                .ptr(a(cw))
                .ptr(a(hist))
                .ptr(a(other))
                .ptr(ctl_va)
                .u(pending as u32)
                .f(c.eps);
            call_w(&mut cmds, &mut arena, "ple_mix", args, c.hc as u32, true)?;
            cur = other;
            pending = false;
        }
        hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &layer.hc_attn, pending, &mut cur, &mut li, true)?;
        match &layer.mixer {
            Mixer::Gdn { qkvz, ba: wba, conv, dt_bias, a: aa, norm, out, .. } => {
                let w = quant_mat(gpu, rpc, st, vram, qkvz, Kind::Q8)?;
                dense(&mut cmds, &mut arena, &w, x, raw, false, true)?;
                let wb = upload_f32(gpu, rpc, st, vram, wba)?;
                let (ar, g) = f32mv(wb, wba.rows, wba.cols, a(x), a(ba));
                call_w(&mut cmds, &mut arena, "matvec_f32", ar, g, true)?;
                let cw = floats(gpu, rpc, st, vram, conv)?;
                let dtb = floats(gpu, rpc, st, vram, dt_bias)?;
                let av = floats(gpu, rpc, st, vram, aa)?;
                let nw = floats(gpu, rpc, st, vram, norm)?;
                let base = recur + gi as u64 * (gdn_hist + gdn_state);
                let args = Args::new()
                    .ptr(a(raw))
                    .ptr(a(ba))
                    .ptr(a(cw))
                    .ptr(a(base))
                    .ptr(a(dtb))
                    .ptr(a(av))
                    .ptr(a(nw))
                    .ptr(a(base + gdn_hist))
                    .ptr(a(gy))
                    .ptr(ctl_va)
                    .f(c.eps);
                call_single(&mut cmds, &mut arena, "gdn_step", args, c.gdn_hv as u32, true)?;
                // Nel blocco: conv, norme, β e decadimento di tutti i token in parallelo; poi la
                // ricorrenza (4 gruppi per testa, stato nei registri) insieme all'anello della
                // conv; poi norma e gate di tutti i token, già in Q8_K per il prodotto d'uscita.
                let pargs = Args::new()
                    .ptr(a(raw))
                    .ptr(a(ba))
                    .ptr(a(cw))
                    .ptr(a(base))
                    .ptr(a(dtb))
                    .ptr(a(av))
                    .ptr(a(gp))
                    .ptr(ctl_va)
                    .u(stride(raw))
                    .u(stride(ba))
                    .u(stride(gp));
                call_block("gdn_prep_b", pargs, [(2 * c.gdn_hk + c.gdn_hv) as u32, NB4 as u32, 1], true);
                let sargs = Args::new().ptr(a(gp)).ptr(a(gp)).ptr(a(base + gdn_hist)).ptr(a(gy)).ptr(ctl_va).u(stride(gp)).u(stride(gy));
                call_block("gdn_scan_b", sargs, [(c.gdn_hv * 4) as u32, 1, 1], false);
                let rargs = Args::new().ptr(a(raw)).ptr(a(base)).ptr(ctl_va).u(stride(raw));
                call_block("gdn_ring_b", rargs, [(conv_ch / 256) as u32, 1, 1], true);
                let oargs = Args::new()
                    .ptr(a(raw))
                    .ptr(a(nw))
                    .ptr(a(gy))
                    .ptr(a(bx.0))
                    .ptr(a(bx.1))
                    .ptr(a(bx.2))
                    .ptr(ctl_va)
                    .f(c.eps)
                    .u(stride(raw))
                    .u(stride(gy));
                call_block("gdn_out_b", oargs, [(c.gdn_hv / 2) as u32, NB4 as u32, 1], true);
                let wo = quant_mat(gpu, rpc, st, vram, out, Kind::Q8)?;
                let (ar, g) = q8(&wo, a(gy), a(y));
                call_single(&mut cmds, &mut arena, "matvec_q8_u2", ar.clone(), g, true)?;
                tc_or_tokens(&wo, 0, y, true, false, Some((ar, g)))?;
                gi += 1;
            }
            Mixer::Qsa { q, k, v, q_norm, k_norm, out, idx_q, idx_k, idx_qn, idx_kn } => {
                for (ti, (t, dst)) in [(q, qg), (k, kk), (v, vv)].into_iter().enumerate() {
                    let w = quant_mat(gpu, rpc, st, vram, t, Kind::Q8)?;
                    dense(&mut cmds, &mut arena, &w, x, dst, false, ti == 0)?;
                }
                let wiq = upload_f32(gpu, rpc, st, vram, idx_q)?;
                let (ar, g) = f32mv(wiq, idx_q.rows, idx_q.cols, a(x), a(iq));
                call_w(&mut cmds, &mut arena, "matvec_f32", ar, g, false)?;
                let wik = upload_f32(gpu, rpc, st, vram, idx_k)?;
                let (ar, g) = f32mv(wik, idx_k.rows, idx_k.cols, a(x), a(ik));
                call_w(&mut cmds, &mut arena, "matvec_f32", ar, g, true)?;
                let qn = floats(gpu, rpc, st, vram, q_norm)?;
                let kn = floats(gpu, rpc, st, vram, k_norm)?;
                let iqn = floats(gpu, rpc, st, vram, idx_qn)?;
                let ikn = floats(gpu, rpc, st, vram, idx_kn)?;
                let kv_bytes = (ctx * c.n_head_kv * c.head_dim * 2) as u64;
                let kc = vram.take(kv_bytes)?;
                let vc = vram.take(kv_bytes)?;
                let tail = tail_next;
                tail_next += tail_len;
                let pooled = vram.take(f(ctx / c.idx_block * c.idx_dim))?;
                let args = Args::new()
                    .ptr(a(qg))
                    .ptr(a(kk))
                    .ptr(a(vv))
                    .ptr(a(iq))
                    .ptr(a(ik))
                    .ptr(a(qn))
                    .ptr(a(kn))
                    .ptr(a(iqn))
                    .ptr(a(ikn))
                    .ptr(a(rope))
                    .ptr(a(qh))
                    .ptr(a(kc))
                    .ptr(a(vc))
                    .ptr(a(iqh))
                    .ptr(a(tail))
                    .ptr(a(pooled))
                    .ptr(ctl_va)
                    .f(c.eps);
                let groups = (c.n_head + c.n_head_kv + c.idx_heads + 1) as u32;
                call_single(&mut cmds, &mut arena, "qsa_prep", args.clone(), groups, true)?;
                // Nel blocco: tutti i token e i blocchi da 4 celle completati in un lancio; la
                // coda dell'indicizzatore dopo la barriera, insieme a qsa_score.
                let bargs = args
                    .u((PAGE / 4) as u32)
                    .u(stride(qg))
                    .u(stride(kk))
                    .u(stride(vv))
                    .u(stride(iq))
                    .u(stride(ik))
                    .u(stride(qh))
                    .u(stride(iqh));
                call_block("qsa_prep_b", bargs, [groups, NB4 as u32, 1], true);
                call_block("qsa_tail_b", Args::new().ptr(a(ik)).ptr(a(tail)).ptr(ctl_va).u(stride(ik)), [1, 1, 1], false);
                let args = Args::new().ptr(a(pooled)).ptr(a(iqh)).ptr(a(score)).ptr(ctl_va);
                call_w(&mut cmds, &mut arena, "qsa_score", args, (ctx / c.idx_block).div_ceil(256) as u32, true)?;
                let args = Args::new().ptr(a(score)).ptr(a(cells)).ptr(ctl_va);
                call_w(&mut cmds, &mut arena, "qsa_select", args, 1, true)?;
                let args = Args::new()
                    .ptr(a(qh))
                    .ptr(a(kc))
                    .ptr(a(vc))
                    .ptr(a(cells))
                    .ptr(a(part_o))
                    .ptr(a(part_ms))
                    .ptr(ctl_va)
                    .f(1.0 / sqrt(c.head_dim as f32));
                call_w(&mut cmds, &mut arena, "qsa_attn", args, c.n_head as u32, true)?;
                attn_slots.push(arena.used - 1);
                attn_protos.push(protos.borrow().len() - 1);
                let args = Args::new().ptr(a(part_o)).ptr(a(part_ms)).ptr(a(qg)).ptr(a(att)).ptr(ctl_va);
                call_w(&mut cmds, &mut arena, "qsa_combine", args, c.n_head as u32, true)?;
                let wo = quant_mat(gpu, rpc, st, vram, out, Kind::Q8)?;
                dense(&mut cmds, &mut arena, &wo, att, y, true, true)?;
                qi += 1;
            }
        }
        pending = true;
        hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &layer.hc_ffn, pending, &mut cur, &mut li, true)?;
        // MoE: x in Q8_K per gli esperti, router (con il gate dell'esperto condiviso come
        // riga in più), gate e up dell'esperto condiviso; poi scelta, esperti, uscita.
        let e = &layer.moe;
        call_w(&mut cmds, &mut arena, "quant_q8k", Args::new().ptr(a(x)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)), (d / 256) as u32, false)?;
        let mut rw = alloc::vec![0.0f32; (c.n_exp + 1) * d];
        for r in 0..c.n_exp {
            e.router.dequant_row(r, &mut rw[r * d..(r + 1) * d]);
        }
        rw[c.n_exp * d..].copy_from_slice(&e.sh_gate_inp);
        let wr = floats(gpu, rpc, st, vram, &rw)?;
        drop(rw);
        let (ar, g) = f32mv(wr, c.n_exp + 1, d, a(x), a(logit));
        call_w(&mut cmds, &mut arena, "matvec_f32", ar, g, false)?;
        let wsg = quant_mat(gpu, rpc, st, vram, &e.sh_gate, Kind::Q8)?;
        let wsu = quant_mat(gpu, rpc, st, vram, &e.sh_up, Kind::Q8)?;
        let wsd = quant_mat(gpu, rpc, st, vram, &e.sh_down, Kind::Q8)?;
        dense(&mut cmds, &mut arena, &wsg, x, sg, false, true)?;
        dense(&mut cmds, &mut arena, &wsu, x, su, true, false)?;
        let (wg, pg) = expert_mat(gpu, rpc, st, vram, &e.gate, c.exp_ff)?;
        let (wu, pu) = expert_mat(gpu, rpc, st, vram, &e.up, c.exp_ff)?;
        let (wd, pd) = expert_mat(gpu, rpc, st, vram, &e.down, c.exp_ff)?;
        // Blocco con gli esperti raggruppati: ogni esperto usato dai token del blocco si legge
        // una volta; l'esperto condiviso con un prodotto per tutti i token (h in Q8_K nella x
        // del blocco).
        let grouped = pg.sel_b.is_some()
            && pu.sel_b.is_some()
            && pd.down_b.is_some()
            && d == 2048
            && c.n_used <= 16
            && sh_ff % 256 == 0
            && sh_ff <= BX_COLS
            && stride(sg) as usize == sh_ff
            && stride(su) as usize == sh_ff;
        let args = Args::new().ptr(a(logit)).ptr(a(ids)).ptr(a(ew)).ptr(a(shg)).u(c.n_used as u32);
        if grouped {
            call_single(&mut cmds, &mut arena, "moe_route", args, 1, true)?;
            let args = Args::new()
                .ptr(a(logit))
                .ptr(a(ids))
                .ptr(a(ew))
                .ptr(a(shg))
                .u(c.n_used as u32)
                .ptr(ctl_va)
                .u(stride(logit))
                .u(stride(ids))
                .u(stride(ew))
                .u(stride(shg));
            call_block("moe_route_b", args, [1, NB4 as u32, 1], false);
            // Esperto condiviso: h = silu(g) · u (anche in f32 in sg, per il prodotto per token
            // se mancano le unità tensoriali), poi il down di tutti i token mentre si
            // raggruppano i token per esperto.
            let args = Args::new().ptr(a(sg)).ptr(a(su)).ptr(a(bx.0)).ptr(a(bx.1)).ptr(a(bx.2)).u(sh_ff as u32);
            call_block("swiglu_q8k_b", args, [(sh_ff / 256) as u32, NB4 as u32, 1], true);
            let args = Args::new().ptr(a(ids)).ptr(ctl_va).ptr(a(grp)).u(c.n_used as u32).u(stride(ids));
            call_block("moe_group_b", args, [1, 1, 1], false);
            tc_or_tokens(&wsd, 0, ysh, true, false, Some(q8(&wsd, a(sg), a(ysh))))?;
        } else {
            call_w(&mut cmds, &mut arena, "moe_route", args, 1, true)?;
        }
        let slots = (NB4 * c.n_used).min(c.n_exp) as u32;
        for (w, dst, wait, p) in [(&wg, gbuf, false, &pg), (&wu, ubuf, true, &pu)] {
            let args = Args::new()
                .ptr(a(w.qs))
                .ptr(a(xq))
                .ptr(a(xd))
                .ptr(a(xs))
                .ptr(a(dst))
                .ptr(a(ids))
                .u(ff_all as u32)
                .u(d as u32)
                .u(c.exp_ff as u32);
            if grouped {
                call_single(&mut cmds, &mut arena, p.sel, args, (ff_all / 8) as u32, wait)?;
                let args = Args::new()
                    .ptr(a(w.qs))
                    .ptr(a(xq))
                    .ptr(a(xd))
                    .ptr(a(xs))
                    .ptr(a(dst))
                    .ptr(a(grp))
                    .u(c.exp_ff as u32)
                    .u(d as u32)
                    .u(stride(xq) / 4)
                    .u(stride(xd))
                    .u(stride(xs))
                    .u(stride(dst));
                let (name, rows) = p.sel_b.unwrap();
                call_block(name, args, [(c.exp_ff / rows) as u32, slots, 1], wait);
            } else {
                call_w(&mut cmds, &mut arena, p.sel, args, (ff_all / 8) as u32, wait)?;
            }
        }
        let args = Args::new().ptr(a(gbuf)).ptr(a(ubuf)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs));
        // Nel blocco h di tutti i token in Q8_K nella x del blocco (bx: token t dal byte
        // t · ff_all), in un lancio.
        let h_bx = grouped && ff_all <= BX_COLS && stride(gbuf) as usize == ff_all && stride(ubuf) as usize == ff_all;
        if h_bx {
            call_single(&mut cmds, &mut arena, "swiglu_q8k", args, (ff_all / 256) as u32, true)?;
            let args = Args::new().ptr(a(gbuf)).ptr(a(ubuf)).ptr(a(bx.0)).ptr(a(bx.1)).ptr(a(bx.2)).u(ff_all as u32);
            call_block("swiglu_q8k_b", args, [(ff_all / 256) as u32, NB4 as u32, 1], true);
        } else {
            call_w(&mut cmds, &mut arena, "swiglu_q8k", args, (ff_all / 256) as u32, true)?;
        }
        // Passi (uvec4, float, int) fra le h dei token letti da moe_down_b.
        let hs = if h_bx { [ff_all as u32 / 16, ff_all as u32 / 256, ff_all as u32 / 16] } else { [stride(xq) / 4, stride(xd), stride(xs)] };
        let hb = if h_bx { [a(bx.0), a(bx.1), a(bx.2)] } else { [a(xq), a(xd), a(xs)] };
        let args = Args::new()
            .ptr(a(wd.qs))
            .ptr(a(xq))
            .ptr(a(xd))
            .ptr(a(xs))
            .ptr(a(ids))
            .ptr(a(ew))
            .ptr(a(wsd.qs))
            .ptr(a(wsd.sc))
            .ptr(a(sg))
            .ptr(a(su))
            .ptr(a(shg))
            .ptr(a(y))
            .u(c.n_used as u32)
            .u(c.exp_ff as u32)
            .u(sh_ff as u32);
        if grouped {
            call_single(&mut cmds, &mut arena, pd.down, args, (d / 8) as u32, true)?;
            let args = Args::new()
                .ptr(a(wd.qs))
                .ptr(hb[0])
                .ptr(hb[1])
                .ptr(hb[2])
                .ptr(a(part))
                .ptr(a(grp))
                .u(c.exp_ff as u32)
                .u(hs[0])
                .u(hs[1])
                .u(hs[2])
                .u(stride(part));
            let (name, rows) = pd.down_b.unwrap();
            call_block(name, args, [(d / rows) as u32, slots, 1], true);
            let args = Args::new()
                .ptr(a(part))
                .ptr(a(ew))
                .ptr(a(ysh))
                .ptr(a(shg))
                .ptr(a(y))
                .ptr(ctl_va)
                .u(c.n_used as u32)
                .u(stride(part))
                .u(stride(ew))
                .u(stride(ysh))
                .u(stride(shg))
                .u(stride(y));
            call_block("moe_fin_b", args, [(d / 256) as u32, NB4 as u32, 1], true);
        } else {
            call_w(&mut cmds, &mut arena, pd.down, args, (d / 8) as u32, true)?;
        }
        pending = true;
    }
    let _ = qi;
    // Uscita: lettura HC finale (con la scrittura in sospeso dell'ultimo MoE), logit (nella
    // domanda a blocchi solo per l'ultimo token).
    let out_from = protos.borrow().len();
    hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &m.out_hc, pending, &mut cur, &mut li, false)?;
    let wout = quant_mat(gpu, rpc, st, vram, &m.output, Kind::Q8)?;
    let (ar, g) = q8(&wout, a(x), a(logits_vram));
    call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
    let dispatches = cmds.len();
    let block = build_block(gpu, bufs, codes, &protos.into_inner(), out_from, &regions, &attn_protos)?;
    Ok(NvQwen4 {
        block,
        inp_len,
        cmds,
        ctl,
        inp,
        logits,
        logits_vram: a(logits_vram),
        attn_slots,
        arena,
        codes: Vec::new(),
        vram: VramSet(Vec::new()),
        recur: (a(recur), recur_len.next_multiple_of(4)),
        snap: a(snap),
        n_vocab: m.output.rows,
        d,
        dense_limit: c.dense_limit(),
        blk: c.idx_block,
        ctx,
        vram_bytes: 0,
        upload_ms: 0,
        dispatches,
    })
}

impl NvQwen4 {
    /// Nuova conversazione: stati ricorrenti a zero.
    pub fn reset(&self) -> Result<(), String> {
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        gpu.fill(rpc, self.recur.0, self.recur.1, 0)?;
        Ok(())
    }

    /// Copia degli stati ricorrenti (`save` = true) o loro ripristino dalla copia.
    pub fn state_copy(&self, save: bool) -> Result<(), String> {
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let (src, dst) = if save { (self.recur.0, self.snap) } else { (self.snap, self.recur.0) };
        gpu.copy(rpc, src, dst, self.recur.1)?;
        Ok(())
    }

    /// Un token alla posizione `pos`: `emb` = riga di embedding, `ple` = ingresso del blocco
    /// PLE (d valori ciascuno). Restituisce i logit.
    /// Ingresso e controllo del token `t` del blocco (0 = un token alla volta): restituisce i
    /// gruppi di qsa_attn (teste × parti secondo le celle).
    fn set_token(&self, t: usize, emb: &[f32], ple: &[f32], pos: usize, p3: [u32; 3], pb3: [u32; 3]) -> u32 {
        let d = self.d;
        let ipa = self.inp.pa + t as u64 * self.inp_len;
        let inp = unsafe { core::slice::from_raw_parts_mut(ipa as *mut f32, 2 * d) };
        inp[..d].copy_from_slice(&emb[..d]);
        inp[d..].copy_from_slice(&ple[..d]);
        crate::arch::cpu::clflush_range(ipa, 2 * d as u64 * 4);
        // Celle dell'attenzione: fino al limite denso tutte, poi quelle dell'indicizzatore.
        let n_kv = pos + 1;
        let cells = n_kv.min(self.dense_limit);
        let n_bid = n_kv / self.blk;
        let tail = n_kv - n_bid * self.blk;
        let budget = self.dense_limit.saturating_sub(tail);
        let vals = [
            pos as u32,
            0,
            cells as u32,
            (n_kv > self.dense_limit) as u32,
            n_bid as u32,
            tail as u32,
            (budget / self.blk) as u32,
            (budget % self.blk) as u32,
        ];
        let co = t * PAGE as usize;
        for (i, v) in vals.iter().chain(p3.iter()).chain(pb3.iter()).enumerate() {
            self.ctl.w32(co + i * 4, *v);
        }
        crate::arch::cpu::clflush_range(self.ctl.pa + co as u64, 64);
        (16 * cells.div_ceil(256)) as u32
    }

    /// Domanda a blocchi: `n` token (1..=NB4) alle celle pos0.. con i loro ingressi
    /// (`embs` e `ples`: n × d) e posizioni RoPE; i logit solo dell'ultimo, se `logits`.
    /// Prima metà: ingressi del blocco e invio dei lavori, senza
    /// aspettare (la CPU intanto può preparare il blocco successivo: gli ingressi del
    /// blocco in corso non si toccano fino a `block_finish`). Restituisce l'ultimo lavoro.
    #[allow(clippy::too_many_arguments)]
    pub fn block_submit(&self, embs: &[f32], ples: &[f32], pos0: usize, p3: &[[u32; 3]], pb3: &[[u32; 3]], logits: bool) -> Result<Option<u32>, String> {
        let d = self.d;
        let n = p3.len();
        if n == 0 || n > NB4 || embs.len() < n * d || ples.len() < n * d || pb3.len() < n {
            return Err(String::from("blocco di Qwen4 non valido"));
        }
        if pos0 + n > self.ctx {
            return Err(String::from("contesto pieno"));
        }
        for t in 0..n {
            let groups = self.set_token(t, &embs[t * d..(t + 1) * d], &ples[t * d..(t + 1) * d], pos0 + t, p3[t], pb3[t]);
            for &slot in &self.block.attn_slots[t] {
                let off = slot * QMD_SLOT + canale::QMD_GRID_X[ada() as usize] * 4;
                self.block.arena.qmds.w32(off, groups);
                crate::arch::cpu::clflush_range(self.block.arena.qmds.pa + off as u64, 4);
            }
        }
        // Numero dei token per i lanci unici del blocco (ctl[14] del token 0).
        self.ctl.w32(14 * 4, n as u32);
        crate::arch::cpu::clflush_range(self.ctl.pa + 14 * 4, 4);
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
        // Le tappe in ordine; i token di una tappa senza barriera fra loro (salvo le tappe
        // sequenziali); la lettura finale e i logit solo per l'ultimo token. Invio a pezzi
        // (l'anello dei comandi è da 256 KiB).
        let mut cmds: Vec<u32> = Vec::with_capacity(32 << 10);
        let mut seqs = Vec::new();
        for st in &self.block.stages {
            if st.last_only && !logits {
                break;
            }
            st.emit(n, &b, &mut cmds);
            if cmds.len() > 24 << 10 {
                seqs.push(gpu.submit(rpc, &cmds)?);
                cmds.clear();
            }
        }
        if !cmds.is_empty() {
            seqs.push(gpu.submit(rpc, &cmds)?);
        }
        Ok(seqs.last().copied())
    }

    /// Seconda metà: attesa dell'ultimo lavoro e logit.
    pub fn block_finish(&self, seq: Option<u32>, logits: bool) -> Result<Option<&[f32]>, String> {
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        if let Some(last) = seq {
            gpu.wait(rpc, last, 10_000_000)?;
        }
        if !logits {
            return Ok(None);
        }
        gpu.copy(rpc, self.logits_vram, VA_SYS + self.logits.pa, (self.n_vocab as u64 * 4).next_multiple_of(4))?;
        Ok(Some(unsafe { core::slice::from_raw_parts(self.logits.pa as *const f32, self.n_vocab) }))
    }

    /// Profilo di un blocco (passo modello-profilo con Qwen4): come `forward_block` con il
    /// tempo della GPU dopo ogni tappa (barriera compresa); somme per gruppo di programmi.
    #[allow(clippy::too_many_arguments)]
    pub fn profile_block(&self, embs: &[f32], ples: &[f32], pos0: usize, p3: &[[u32; 3]], pb3: &[[u32; 3]]) -> Result<String, String> {
        let d = self.d;
        let n = p3.len();
        if n == 0 || n > NB4 || embs.len() < n * d || ples.len() < n * d || pb3.len() < n || pos0 + n > self.ctx {
            return Err(String::from("blocco di Qwen4 non valido"));
        }
        for t in 0..n {
            let groups = self.set_token(t, &embs[t * d..(t + 1) * d], &ples[t * d..(t + 1) * d], pos0 + t, p3[t], pb3[t]);
            for &slot in &self.block.attn_slots[t] {
                let off = slot * QMD_SLOT + canale::QMD_GRID_X[ada() as usize] * 4;
                self.block.arena.qmds.w32(off, groups);
                crate::arch::cpu::clflush_range(self.block.arena.qmds.pa + off as u64, 4);
            }
        }
        // Numero dei token per i lanci unici del blocco (ctl[14] del token 0).
        self.ctl.w32(14 * 4, n as u32);
        crate::arch::cpu::clflush_range(self.ctl.pa + 14 * 4, 4);
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let stages: Vec<&Stage> = self.block.stages.iter().filter(|s| !s.last_only).collect();
        let (ts, ts_va) = sys_buf(gpu, (stages.len() as u64 + 1) * 16)?;
        let sem = |slot: usize| -> [u32; 7] {
            let va = ts_va + slot as u64 * 16;
            [canale::mhdr(0x5c, 4), va as u32, (va >> 32) as u32, slot as u32, 0, canale::mhdr(0x6c, 1), 1 | (1 << 20) | (1 << 25)]
        };
        let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
        let mut cmds: Vec<u32> = Vec::with_capacity(32 << 10);
        cmds.extend_from_slice(&sem(0));
        let mut seqs = Vec::new();
        let mut res = Ok(());
        for (i, st) in stages.iter().enumerate() {
            st.emit(n, &b, &mut cmds);
            cmds.extend_from_slice(&sem(i + 1));
            if cmds.len() > 24 << 10 {
                match gpu.submit(rpc, &cmds) {
                    Ok(s) => seqs.push(s),
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
                cmds.clear();
            }
        }
        if res.is_ok() && !cmds.is_empty() {
            match gpu.submit(rpc, &cmds) {
                Ok(s) => seqs.push(s),
                Err(e) => res = Err(e),
            }
        }
        if res.is_ok() {
            if let Some(&last) = seqs.last() {
                res = gpu.wait(rpc, last, 30_000_000).map(|_| ());
            }
        }
        crate::arch::cpu::clflush_range(ts.pa, ts.len);
        let t: Vec<u64> = (0..=stages.len()).map(|i| ts.r64(i * 16 + 8)).collect();
        gpu.vmm.unmap_4k(ts_va, ts.len);
        crate::phys::free(ts.pa, ts.len);
        res?;
        let mut by: Vec<(String, u64, usize)> = Vec::new();
        for (i, st) in stages.iter().enumerate() {
            let dt = t[i + 1].wrapping_sub(t[i]);
            let key = format!("{}{}", st.names, if st.seq { " (in sequenza)" } else { "" });
            match by.iter_mut().find(|e| e.0 == key) {
                Some(e) => {
                    e.1 += dt;
                    e.2 += 1;
                }
                None => by.push((key, dt, 1)),
            }
        }
        by.sort_by(|a, b| b.1.cmp(&a.1));
        let total = t[stages.len()].wrapping_sub(t[0]).max(1);
        // Ripetizioni: la prima tappa di ogni tipo di prodotto tensoriale 8 volte di fila
        // (tempi dal secondo in poi), per distinguere i costi a freddo da quelli del lavoro.
        let mut reps = String::new();
        let mut seen: Vec<&str> = Vec::new();
        for st in stages.iter() {
            if st.once.is_empty() || !st.launches.is_empty() || seen.contains(&st.names.as_str()) {
                continue;
            }
            seen.push(&st.names);
            let (ts2, ts2_va) = sys_buf(gpu, 9 * 16)?;
            let sem2 = |slot: usize| -> [u32; 7] {
                let va = ts2_va + slot as u64 * 16;
                [canale::mhdr(0x5c, 4), va as u32, (va >> 32) as u32, slot as u32, 0, canale::mhdr(0x6c, 1), 1 | (1 << 20) | (1 << 25)]
            };
            let mut c2: Vec<u32> = Vec::new();
            c2.extend_from_slice(&sem2(0));
            for k in 0..8 {
                for (w, _) in &st.once {
                    c2.extend_from_slice(w);
                }
                c2.extend_from_slice(&b);
                c2.extend_from_slice(&sem2(k + 1));
            }
            let r2 = gpu.run(rpc, &c2);
            crate::arch::cpu::clflush_range(ts2.pa, ts2.len);
            let tt: Vec<u64> = (0..9).map(|i| ts2.r64(i * 16 + 8)).collect();
            gpu.vmm.unmap_4k(ts2_va, ts2.len);
            crate::phys::free(ts2.pa, ts2.len);
            r2?;
            let d: Vec<u64> = (0..8).map(|i| tt[i + 1].wrapping_sub(tt[i]) / 1000).collect();
            reps.push_str(&format!("; ripetuto {}: {:?} us", st.names, d));
        }
        Ok(format!(
            "blocco di {} token dalla posizione {}: {} tappe, {} us di GPU ({:.0} token/s); per tappa: {}",
            n,
            pos0,
            stages.len(),
            total / 1000,
            n as f64 * 1e9 / total as f64,
            by.iter()
                .take(24)
                .map(|(k, dt, c)| format!("{} {}x {} us ({:.0}%)", k, c, dt / 1000, *dt as f64 * 100.0 / total as f64))
                .collect::<Vec<_>>()
                .join("; ")
        ) + &reps)
    }

    /// Un token: `emb` riga di embedding (o vettore dell'immagine), `ple` ingresso del PLE,
    /// `pos` cella; `p3` posizioni RoPE (t, h, w) della cella e `pb3` della prima cella
    /// del blocco dell'indicizzatore (per il testo puro tutte uguali all'indice di cella).
    pub fn forward(&self, emb: &[f32], ple: &[f32], pos: usize, p3: [u32; 3], pb3: [u32; 3]) -> Result<&[f32], String> {
        if pos >= self.ctx {
            return Err(String::from("contesto pieno"));
        }
        let d = self.d;
        if emb.len() < d || ple.len() < d {
            return Err(String::from("ingresso del token troppo corto"));
        }
        let groups = self.set_token(0, emb, ple, pos, p3, pb3);
        for &slot in &self.attn_slots {
            let off = slot * QMD_SLOT + canale::QMD_GRID_X[ada() as usize] * 4;
            self.arena.qmds.w32(off, groups);
            crate::arch::cpu::clflush_range(self.arena.qmds.pa + off as u64, 4);
        }
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
        let mut cmds: Vec<u32> = Vec::with_capacity(self.cmds.len() * 6);
        for (l, wait, _, _) in &self.cmds {
            cmds.extend_from_slice(l);
            if *wait {
                cmds.extend_from_slice(&b);
            }
        }
        let seq = gpu.submit(rpc, &cmds)?;
        gpu.wait(rpc, seq, 3_000_000)?;
        gpu.copy(rpc, self.logits_vram, VA_SYS + self.logits.pa, (self.n_vocab as u64 * 4).next_multiple_of(4))?;
        Ok(unsafe { core::slice::from_raw_parts(self.logits.pa as *const f32, self.n_vocab) })
    }
}
