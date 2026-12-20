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
static PROG4: [(&str, Bins); 27] = [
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
    programma!("swiglu_q8k"),
];

/// Parti dell'attenzione per testa nei programmi (NCH di qwen4.comp).
const NCH: usize = 16;

/// Token per blocco della domanda a blocchi di Qwen4.
pub const NB4: usize = 16;

/// Un lancio della lista di un token, da replicare per i token del blocco.
struct Proto {
    prog: &'static str,
    params: Vec<u8>,
    /// Posizioni degli indirizzi in `params`.
    ptrs: Vec<usize>,
    groups: u32,
    wait: bool,
}

/// Tappa della lista del blocco: i lanci di ogni token, barriera alla fine (`wait`) e, per
/// le tappe che leggono lo stato lasciato dal token precedente (DeltaNet, conv del PLE,
/// chiavi dell'indicizzatore), anche fra un token e l'altro (`seq`); `last_only`: solo per
/// l'ultimo token (lettura finale e logit).
struct Stage {
    launches: Vec<Vec<u32>>,
    wait: bool,
    seq: bool,
    last_only: bool,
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
/// spostano alla copia del token.
fn build_block(gpu: &mut Gpu, bufs: &mut Vec<Buf>, codes: &[Code], protos: &[Proto], out_from: usize, regions: &[(u64, u64)], attn: &[usize]) -> Result<Block, String> {
    let slots = protos.len() * NB4;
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
        let seq = group.iter().any(|p| matches!(p.prog, "gdn_step" | "ple_mix" | "qsa_prep"));
        let last_only = i >= out_from;
        let mut launches = Vec::with_capacity(NB4);
        for t in 0..NB4 {
            let mut words = Vec::new();
            for (k, pr) in group.iter().enumerate() {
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
                words.extend_from_slice(&arena.launch(code(pr.prog), &params, [pr.groups, 1, 1])?);
            }
            launches.push(words);
        }
        stages.push(Stage { launches, wait: protos[end - 1].wait, seq, last_only });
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
    n_qsa * (2 * (c.n_head_kv * c.head_dim * 2) as u64 + (c.idx_dim * 4 / c.idx_block) as u64) + 256 + 4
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
    let fixed = weights + recur + (m.output.rows as u64 * 4) + (64 << 20);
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

/// Matrice degli esperti (Q4_K, Q2_K, Q3_K o IQ4_XS) nella VRAM, con i programmi per le righe
/// scelte e per l'uscita del MoE.
fn expert_mat(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, t: &Tensor) -> Result<(Mat, &'static str, &'static str), String> {
    let m = upload_mat(gpu, rpc, st, vram, t)?;
    let progs = match m.kind {
        Kind::Q4K => ("matvec_q4k_sel", "moe_down"),
        Kind::Q2K => ("matvec_q2k_sel", "moe_down_q2k"),
        Kind::Q3K => ("matvec_q3k_sel", "moe_down_q3k"),
        Kind::IQ4XS => ("matvec_iq4xs_sel", "moe_down_iq4xs"),
        Kind::Q5K => ("matvec_q5k_sel", "moe_down_q5k"),
        _ => return Err(format!("esperti in formato {:?} non ancora supportati sulla GPU NVIDIA", t.ty)),
    };
    Ok((m, progs.0, progs.1))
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
    let lo = [wt(&mut vram_w, f(c.hc_rank + c.hc))?, wt(&mut vram_w, f(c.hc_rank + c.hc))?];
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
    let key = wt(&mut vram_w, f(nr))?;
    let value = wt(&mut vram_w, f(d))?;
    drop(vram_w);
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
    // Prototipi dei lanci (programma, parametri, indirizzi da rilocare, gruppi, barriera):
    // da qui la lista del blocco di NB4 token.
    let protos: core::cell::RefCell<Vec<Proto>> = core::cell::RefCell::new(Vec::new());
    let call_w = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, groups: u32, wait: bool| -> Result<(), String> {
        let label = PROG4.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        cmds.push((arena.launch(prog(name), &args.0, [groups.max(1), 1, 1])?, wait, label, groups));
        protos.borrow_mut().push(Proto { prog: label, params: args.0, ptrs: args.1, groups: groups.max(1), wait });
        Ok(())
    };
    let q8 = |w: &Mat, src: u64, dst: u64| -> (Args, u32) {
        (Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(src).ptr(dst).u(w.rows).u(w.cols), w.rows.div_ceil(MATVEC_ROWS_PER_GROUP))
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
                       li: &mut usize|
     -> Result<(), String> {
        let gamma = floats(gpu, rpc, st, vram, &h.norm)?;
        let other = if *cur == ra { rb } else { ra };
        let prev_inj = a(lo[1 - *li]) + f(c.hc_rank);
        let rows = h.fused.rows as u32;
        if h.fused.ty == GgmlType::Q8_0 && h.up.ty == GgmlType::Q8_0 {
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
            let (ar, g) = q8(&wk, a(pe), a(key));
            call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, false)?;
            let (ar, g) = q8(&wv, a(pe), a(value));
            call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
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
        hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &layer.hc_attn, pending, &mut cur, &mut li)?;
        match &layer.mixer {
            Mixer::Gdn { qkvz, ba: wba, conv, dt_bias, a: aa, norm, out, .. } => {
                let w = quant_mat(gpu, rpc, st, vram, qkvz, Kind::Q8)?;
                let (ar, g) = q8(&w, a(x), a(raw));
                call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, false)?;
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
                call_w(&mut cmds, &mut arena, "gdn_step", args, c.gdn_hv as u32, true)?;
                let wo = quant_mat(gpu, rpc, st, vram, out, Kind::Q8)?;
                let (ar, g) = q8(&wo, a(gy), a(y));
                call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
                gi += 1;
            }
            Mixer::Qsa { q, k, v, q_norm, k_norm, out, idx_q, idx_k, idx_qn, idx_kn } => {
                for (t, dst) in [(q, qg), (k, kk), (v, vv)] {
                    let w = quant_mat(gpu, rpc, st, vram, t, Kind::Q8)?;
                    let (ar, g) = q8(&w, a(x), a(dst));
                    call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, false)?;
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
                call_w(&mut cmds, &mut arena, "qsa_prep", args, (c.n_head + c.n_head_kv + c.idx_heads + 1) as u32, true)?;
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
                let args = Args::new().ptr(a(part_o)).ptr(a(part_ms)).ptr(a(qg)).ptr(a(att)).ptr(ctl_va);
                call_w(&mut cmds, &mut arena, "qsa_combine", args, c.n_head as u32, true)?;
                let wo = quant_mat(gpu, rpc, st, vram, out, Kind::Q8)?;
                let (ar, g) = q8(&wo, a(att), a(y));
                call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
                qi += 1;
            }
        }
        pending = true;
        hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &layer.hc_ffn, pending, &mut cur, &mut li)?;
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
        let (ar, g) = q8(&wsg, a(x), a(sg));
        call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, false)?;
        let (ar, g) = q8(&wsu, a(x), a(su));
        call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
        let args = Args::new().ptr(a(logit)).ptr(a(ids)).ptr(a(ew)).ptr(a(shg)).u(c.n_used as u32);
        call_w(&mut cmds, &mut arena, "moe_route", args, 1, true)?;
        let (wg, pg, _) = expert_mat(gpu, rpc, st, vram, &e.gate)?;
        let (wu, pu, _) = expert_mat(gpu, rpc, st, vram, &e.up)?;
        let (wd, _, pd) = expert_mat(gpu, rpc, st, vram, &e.down)?;
        for (w, dst, wait, prog_sel) in [(&wg, gbuf, false, pg), (&wu, ubuf, true, pu)] {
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
            call_w(&mut cmds, &mut arena, prog_sel, args, (ff_all / 8) as u32, wait)?;
        }
        let args = Args::new().ptr(a(gbuf)).ptr(a(ubuf)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs));
        call_w(&mut cmds, &mut arena, "swiglu_q8k", args, (ff_all / 256) as u32, true)?;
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
        call_w(&mut cmds, &mut arena, pd, args, (d / 8) as u32, true)?;
        pending = true;
    }
    let _ = qi;
    // Uscita: lettura HC finale (con la scrittura in sospeso dell'ultimo MoE), logit (nella
    // domanda a blocchi solo per l'ultimo token).
    let out_from = protos.borrow().len();
    hc_read(&mut cmds, &mut arena, gpu, rpc, st, vram, &m.out_hc, pending, &mut cur, &mut li)?;
    let wout = quant_mat(gpu, rpc, st, vram, &m.output, Kind::Q8)?;
    let (ar, g) = q8(&wout, a(x), a(logits_vram));
    call_w(&mut cmds, &mut arena, "matvec_q8_u2", ar, g, true)?;
    let dispatches = cmds.len();
    let block = build_block(gpu, bufs, codes, &protos.into_inner(), out_from, &regions, &attn_slots)?;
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
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(&self, embs: &[f32], ples: &[f32], pos0: usize, p3: &[[u32; 3]], pb3: &[[u32; 3]], logits: bool) -> Result<Option<&[f32]>, String> {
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
            let toks = if st.last_only { n - 1..n } else { 0..n };
            for t in toks {
                cmds.extend_from_slice(&st.launches[t]);
                if st.seq && st.wait {
                    cmds.extend_from_slice(&b);
                }
            }
            if st.wait && !st.seq {
                cmds.extend_from_slice(&b);
            }
            if cmds.len() > 24 << 10 {
                seqs.push(gpu.submit(rpc, &cmds)?);
                cmds.clear();
            }
        }
        if !cmds.is_empty() {
            seqs.push(gpu.submit(rpc, &cmds)?);
        }
        if let Some(&last) = seqs.last() {
            gpu.wait(rpc, last, 10_000_000)?;
        }
        if !logits {
            return Ok(None);
        }
        gpu.copy(rpc, self.logits_vram, VA_SYS + self.logits.pa, (self.n_vocab as u64 * 4).next_multiple_of(4))?;
        Ok(Some(unsafe { core::slice::from_raw_parts(self.logits.pa as *const f32, self.n_vocab) }))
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
