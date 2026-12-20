//! Moduli visivi (mmproj) sulla GPU NVIDIA: pesi nella VRAM (caricati con il modello di
//! testo) e un lavoro per immagine. Programmi in `gpu/nvidia/visione.comp`.
//!
//! La CPU prepara patch, posizioni apprese interpolate, tabella della RoPE 2D e, per
//! Muse-Glimmer, l'ordine delle finestre (ogni finestra diventa un intervallo contiguo di
//! patch) e gli indici del pixel shuffle; la GPU fa embedding delle patch, gli strati
//! (LayerNorm, prodotti a piastrelle con bias, GELU e somma residua nell'epilogo, RoPE 2D,
//! attenzione come Q·Kᵀ → softmax → P·V per testa e finestra) e il proiettore. Stessi conti
//! di `allm_llm::visione::Vision::encode` (riferimento della CPU).

use super::*;
use allm_llm::visione::{Lin, Picture, Proj, Vision};

static PROGV: [(&str, Bins); 9] = [
    programma!("v_gemm_f32"),
    programma!("v_gemm_bf16"),
    programma!("v_gemm_f16"),
    programma!("v_gemm_q41"),
    programma!("v_gemm_q80"),
    programma!("v_ln"),
    programma!("v_rope"),
    programma!("v_softmax"),
    programma!("v_gather"),
];

/// Patch al massimo per immagine (1024 vettori d'uscita da 4 patch).
pub const MAX_PATCHES: usize = 4096;

#[derive(Clone, Copy, PartialEq, Debug)]
enum WFmt {
    F32,
    Bf16,
    F16,
    Q41,
    Q80,
}

impl WFmt {
    fn prog(self) -> &'static str {
        match self {
            WFmt::F32 => "v_gemm_f32",
            WFmt::Bf16 => "v_gemm_bf16",
            WFmt::F16 => "v_gemm_f16",
            WFmt::Q41 => "v_gemm_q41",
            WFmt::Q80 => "v_gemm_q80",
        }
    }
}

/// Matrice nella VRAM: righe = uscite, colonne = ingressi.
struct GLin {
    pa: u64,
    fmt: WFmt,
    rows: u32,
    cols: u32,
    ldw: u32,
    bias: Option<u64>,
}

struct GLayer {
    ln1: (u64, u64),
    ln2: (u64, u64),
    qkv: Option<GLin>,
    q: Option<GLin>,
    k: Option<GLin>,
    v: Option<GLin>,
    out: GLin,
    up: GLin,
    down: GLin,
}

/// Modulo visivo nella VRAM.
pub struct NvVision {
    codes: Vec<Code>,
    vram: VramSet,
    patch: GLin,
    pre_ln: Option<(u64, u64)>,
    post_ln: (u64, u64),
    layers: Vec<GLayer>,
    mm: Vec<GLin>,
    pub vram_bytes: u64,
    pub upload_ms: u64,
}

impl Drop for NvVision {
    fn drop(&mut self) {
        self.vram.free();
        for c in &self.codes {
            mem::vram_free(c.pa, c.len);
        }
    }
}

/// Byte di una matrice nella VRAM (Q8_0 in blocchi da 36 byte), 0 se il formato non c'è.
fn lin_bytes(t: &Tensor) -> u64 {
    let n = (t.rows * t.cols) as u64;
    match t.ty {
        GgmlType::F32 => n * 4,
        GgmlType::BF16 | GgmlType::F16 => n * 2,
        GgmlType::Q4_1 => n / 32 * 20,
        GgmlType::Q8_0 => n / 32 * 36,
        _ => 0,
    }
}

/// Byte del lavoro di un'immagine con `s` patch (attivazioni, punteggi, proiettore).
fn work_bytes(v: &Vision, s: usize) -> u64 {
    let d = v.n_embd;
    let t = s / 4;
    let mm_max = v.mm.iter().map(|m| m.w.rows).max().unwrap_or(0).max(4 * d);
    let f = (s * v.patch_len() + 7 * s * d + s * v.n_ff + s * s + s * d / v.n_head * 2 + t * 4 + 3 * t * mm_max) as u64 * 4;
    f + (16 << 20)
}

/// VRAM da tenere libera per il modulo visivo (pesi e lavoro di un'immagine grande).
pub fn vram_need(v: &Vision) -> Option<u64> {
    let mut w = (v.patch_w.len() * 4) as u64 + (8 << 20);
    for l in &v.layers {
        for lin in [&l.qkv, &l.q, &l.k, &l.v].into_iter().flatten().chain([&l.out, &l.up, &l.down]) {
            let b = lin_bytes(&lin.w);
            if b == 0 {
                return None;
            }
            w += b + lin.b.as_ref().map_or(0, |b| b.len() as u64 * 4);
        }
    }
    for m in &v.mm {
        let b = lin_bytes(&m.w);
        if b == 0 {
            return None;
        }
        w += b;
    }
    Some(w + work_bytes(v, MAX_PATCHES))
}

fn put_f32(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, v: &[f32]) -> Result<u64, String> {
    let pa = vram.take(v.len() as u64 * 4)?;
    let b = unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    st.put(gpu, rpc, pa, b)?;
    Ok(pa)
}

fn upload_lin(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, l: &Lin) -> Result<GLin, String> {
    let t = &l.w;
    let (rows, cols) = (t.rows, t.cols);
    let (fmt, ldw) = match t.ty {
        GgmlType::F32 => (WFmt::F32, cols),
        GgmlType::BF16 if cols % 2 == 0 => (WFmt::Bf16, cols),
        GgmlType::F16 if cols % 2 == 0 => (WFmt::F16, cols),
        GgmlType::Q4_1 => (WFmt::Q41, cols / 32),
        GgmlType::Q8_0 => (WFmt::Q80, cols / 32),
        ty => return Err(format!("modulo visivo: formato {:?} non ancora supportato sulla GPU", ty)),
    };
    let pa = vram.take(lin_bytes(t))?;
    if fmt == WFmt::Q80 {
        // Blocchi da 34 byte → 36 (scala f16, 2 byte vuoti, 32 int8): letture a parole.
        let nb = rows * cols / 32;
        st.put_with(gpu, rpc, pa, nb * 36, 36, |off, out| {
            let b0 = off / 36;
            for (i, o) in out.chunks_mut(36).enumerate() {
                let src = &t.data[(b0 + i) * 34..(b0 + i) * 34 + 34];
                o[..2].copy_from_slice(&src[..2]);
                o[2..4].fill(0);
                o[4..].copy_from_slice(&src[2..]);
            }
        })?;
    } else {
        st.put(gpu, rpc, pa, t.data)?;
    }
    let bias = match &l.b {
        Some(b) => Some(put_f32(gpu, rpc, st, vram, b)?),
        None => None,
    };
    Ok(GLin { pa, fmt, rows: rows as u32, cols: cols as u32, ldw: ldw as u32, bias })
}

/// Carica i pesi del modulo visivo nella VRAM.
pub fn load(v: &Vision) -> Result<NvVision, String> {
    let t0 = crate::arch::cpu::rdtsc();
    let d = v.n_embd;
    if d % 4 != 0 || d > 2048 || (d / v.n_head) % 2 != 0 {
        return Err(String::from("modulo visivo con dimensioni non gestite dai programmi della GPU"));
    }
    let need = vram_need(v).ok_or("modulo visivo con formati non gestiti dalla GPU")?;
    let free = mem::VRAM.lock().as_ref().map_or(0, |m| m.free_total());
    if need + (64 << 20) > free {
        return Err(format!("VRAM insufficiente per il modulo visivo: servono {} MiB, liberi {} MiB", need >> 20, free >> 20));
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (passo calcolo)")?;
    let mut vram = VramSet(Vec::new());
    let mut codes: Vec<Code> = Vec::new();
    let res = (|| {
        for (_, b) in PROGV.iter() {
            let (code, template) = b.get();
            let len = (code.len() as u64 + 1024).next_multiple_of(256);
            let mut padded = alloc::vec![0u8; len as usize];
            padded[..code.len()].copy_from_slice(code);
            let pa = upload(gpu, rpc, &padded)?;
            codes.push(Code { pa, len, va: VA_VRAM + pa, template });
        }
        let (stage_buf, stage_va) = sys_buf(gpu, STAGE)?;
        let mut st = Stager { buf: stage_buf, va: stage_va, bytes: 0 };
        let r = (|| {
            let pl = v.patch_len();
            let patch_w = put_f32(gpu, rpc, &mut st, &mut vram, &v.patch_w)?;
            let patch_b = match &v.patch_b {
                Some(b) => Some(put_f32(gpu, rpc, &mut st, &mut vram, b)?),
                None => None,
            };
            let patch = GLin { pa: patch_w, fmt: WFmt::F32, rows: d as u32, cols: pl as u32, ldw: pl as u32, bias: patch_b };
            let mut ln = |st: &mut Stager, vram: &mut VramSet, p: &(Vec<f32>, Vec<f32>)| -> Result<(u64, u64), String> {
                Ok((put_f32(gpu, rpc, st, vram, &p.0)?, put_f32(gpu, rpc, st, vram, &p.1)?))
            };
            let pre_ln = match &v.pre_ln {
                Some(p) => Some(ln(&mut st, &mut vram, p)?),
                None => None,
            };
            let post_ln = ln(&mut st, &mut vram, &v.post_ln)?;
            let mut layers = Vec::with_capacity(v.layers.len());
            for l in &v.layers {
                let ln1 = (put_f32(gpu, rpc, &mut st, &mut vram, &l.ln1.0)?, put_f32(gpu, rpc, &mut st, &mut vram, &l.ln1.1)?);
                let ln2 = (put_f32(gpu, rpc, &mut st, &mut vram, &l.ln2.0)?, put_f32(gpu, rpc, &mut st, &mut vram, &l.ln2.1)?);
                let mut up = |x: &Option<Lin>| -> Result<Option<GLin>, String> {
                    match x {
                        Some(x) => Ok(Some(upload_lin(gpu, rpc, &mut st, &mut vram, x)?)),
                        None => Ok(None),
                    }
                };
                let (qkv, q, k, vv) = (up(&l.qkv)?, up(&l.q)?, up(&l.k)?, up(&l.v)?);
                layers.push(GLayer {
                    ln1,
                    ln2,
                    qkv,
                    q,
                    k,
                    v: vv,
                    out: upload_lin(gpu, rpc, &mut st, &mut vram, &l.out)?,
                    up: upload_lin(gpu, rpc, &mut st, &mut vram, &l.up)?,
                    down: upload_lin(gpu, rpc, &mut st, &mut vram, &l.down)?,
                });
            }
            let mut mm = Vec::with_capacity(v.mm.len());
            for m in &v.mm {
                mm.push(upload_lin(gpu, rpc, &mut st, &mut vram, m)?);
            }
            Ok((patch, pre_ln, post_ln, layers, mm))
        })();
        gpu.vmm.unmap_4k(st.va, st.buf.len);
        crate::phys::free(st.buf.pa, st.buf.len);
        r
    })();
    match res {
        Ok((patch, pre_ln, post_ln, layers, mm)) => {
            let vram_bytes = vram.total();
            Ok(NvVision { codes, vram, patch, pre_ln, post_ln, layers, mm, vram_bytes, upload_ms: crate::arch::cpu::elapsed_us(t0) / 1000 })
        }
        Err(e) => {
            vram.free();
            for c in &codes {
                mem::vram_free(c.pa, c.len);
            }
            Err(e)
        }
    }
}

/// Un prodotto: Y = alpha · X Wᵀ (+ bias) (GELU) (+= Y), `z` lotti.
struct Gemm {
    x: u64,
    ldx: u32,
    sx: u32,
    w: u64,
    fmt: WFmt,
    ldw: u32,
    sw: u32,
    trans: bool,
    bias: Option<u64>,
    y: u64,
    ldy: u32,
    sy: u32,
    m: u32,
    n: u32,
    k: u32,
    z: u32,
    alpha: f32,
    acc: bool,
    act: u32,
}

impl NvVision {
    fn code(&self, name: &str) -> &Code {
        &self.codes[PROGV.iter().position(|p| p.0 == name).unwrap()]
    }

    /// Vettori d'uscita di un'immagine (token × larghezza del testo), come `Vision::encode`.
    pub fn encode(&self, v: &Vision, pic: &Picture) -> Result<Vec<f32>, String> {
        let s = pic.gw * pic.gh;
        if s > MAX_PATCHES || s % 4 != 0 {
            return Err(format!("immagine con {} patch (al massimo {})", s, MAX_PATCHES));
        }
        let d = v.n_embd;
        let nh = v.n_head;
        let hd = d / nh;
        let ff = v.n_ff;
        let t = pic.tokens();
        let pl = v.patch_len();
        let half = hd / 2;
        // Preparazione sulla CPU, nell'ordine delle finestre se ci sono.
        let (perm, ranges) = match v.window_order(pic) {
            Some((p, r)) => (Some(p), r),
            None => (None, alloc::vec![(0, s)]),
        };
        let at = |i: usize| perm.as_ref().map_or(i, |p| p[i] as usize);
        let mut inv = alloc::vec![0u32; s];
        for i in 0..s {
            inv[at(i)] = i as u32;
        }
        let pos = v.pos_grid(pic);
        let rope = v.rope_tables(pic, hd);
        let mut px = alloc::vec![0.0f32; s * pl];
        let mut px_pos = alloc::vec![0.0f32; s * d];
        let mut rtab = alloc::vec![0.0f32; s * half * 2];
        for i in 0..s {
            let o = at(i);
            px[i * pl..(i + 1) * pl].copy_from_slice(&pic.px[o * pl..(o + 1) * pl]);
            px_pos[i * d..(i + 1) * d].copy_from_slice(&pos[o * d..(o + 1) * d]);
            for j in 0..half {
                let (c, sn) = rope[o * half + j];
                rtab[(i * half + j) * 2] = c;
                rtab[(i * half + j) * 2 + 1] = sn;
            }
        }
        let gather: Vec<u32> = (0..t * 4).map(|e| inv[v.merge_source(pic, e / 4, e % 4)]).collect();
        let fused = v.layers.first().is_some_and(|l| l.qkv.is_some());

        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let mut work = VramSet(Vec::new());
        let mut sysb: Vec<Buf> = Vec::new();
        let res = (|| {
            let f = |n: usize| (n * 4) as u64;
            let a = |pa: u64| VA_VRAM + pa;
            let pb = work.take(f(s * pl))?;
            let x = work.take(f(s * d))?;
            let h = work.take(f(s * d))?;
            let o = work.take(f(s * d))?;
            let (qkv, ldq) = if fused { (work.take(f(s * 3 * d))?, 3 * d) } else { (work.take(f(s * 3 * d))?, d) };
            // Separati: q, k, v uno dopo l'altro nello stesso blocco.
            let (q, k, vv) = if fused { (qkv, qkv + f(d), qkv + f(2 * d)) } else { (qkv, qkv + f(s * d), qkv + f(2 * s * d)) };
            let fb = work.take(f(s * ff))?;
            let sc = work.take(f(s * s))?;
            let rt = work.take(f(s * half * 2))?;
            let gi = work.take(f(t * 4))?;
            let mm_max = v.mm.iter().map(|m| m.w.rows).max().unwrap_or(0).max(4 * d);
            let z = work.take(f(t * 4 * d))?;
            let m1 = work.take(f(t * mm_max))?;
            let m2 = work.take(f(t * mm_max))?;
            // Ingressi: appoggio nella RAM di sistema e copia nella VRAM.
            let (stage, stage_va) = sys_buf(gpu, STAGE)?;
            sysb.push(Buf { pa: stage.pa, len: stage.len });
            let mut st = Stager { buf: stage, va: stage_va, bytes: 0 };
            let bytes = |v: &[f32]| unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            st.put(gpu, rpc, pb, bytes(&px))?;
            st.put(gpu, rpc, x, bytes(&px_pos))?;
            st.put(gpu, rpc, rt, bytes(&rtab))?;
            st.put(gpu, rpc, gi, unsafe { core::slice::from_raw_parts(gather.as_ptr() as *const u8, gather.len() * 4) })?;
            // Lanci.
            let launches_max = 64 + v.layers.len() * (16 + 3 * (ranges.len() + nh));
            let (params, params_va) = sys_buf(gpu, (launches_max * PARAMS_SLOT) as u64)?;
            sysb.push(Buf { pa: params.pa, len: params.len });
            let (qmds, qmds_va) = sys_buf(gpu, (launches_max * QMD_SLOT) as u64)?;
            sysb.push(Buf { pa: qmds.pa, len: qmds.len });
            let mut arena = Arena { params, params_va, qmds, qmds_va, slots: launches_max, used: 0 };
            let mut list: Vec<([u32; 4], bool)> = Vec::new();
            let gemm = |arena: &mut Arena, list: &mut Vec<([u32; 4], bool)>, gm: Gemm, wait: bool| -> Result<(), String> {
                let flags = gm.acc as u32 | (gm.act << 1) | ((gm.trans as u32) << 3) | ((gm.bias.is_some() as u32) << 4);
                let args = Args::new()
                    .ptr(a(gm.x))
                    .ptr(a(gm.w))
                    .ptr(gm.bias.map_or(0, a))
                    .ptr(a(gm.y))
                    .u(gm.m)
                    .u(gm.n)
                    .u(gm.k)
                    .u(gm.ldx)
                    .u(gm.ldw)
                    .u(gm.ldy)
                    .u(gm.sx)
                    .u(gm.sw)
                    .u(gm.sy)
                    .f(gm.alpha)
                    .u(flags);
                let l = arena.launch(self.code(gm.fmt.prog()), &args.0, [gm.n.div_ceil(64), gm.m.div_ceil(64), gm.z])?;
                list.push((l, wait));
                Ok(())
            };
            let lin = |x: u64, ldx: usize, w: &GLin, y: u64, ldy: usize, m: usize, acc: bool, act: u32| Gemm {
                x,
                ldx: ldx as u32,
                sx: 0,
                w: w.pa,
                fmt: w.fmt,
                ldw: w.ldw,
                sw: 0,
                trans: false,
                bias: w.bias,
                y,
                ldy: ldy as u32,
                sy: 0,
                m: m as u32,
                n: w.rows,
                k: w.cols,
                z: 1,
                alpha: 1.0,
                acc,
                act,
            };
            let ln = |arena: &mut Arena, list: &mut Vec<([u32; 4], bool)>, src: u64, wb: (u64, u64), dst: u64, rows: usize| -> Result<(), String> {
                let args = Args::new().ptr(a(src)).ptr(a(wb.0)).ptr(a(wb.1)).ptr(a(dst)).u(d as u32).f(v.eps);
                list.push((arena.launch(self.code("v_ln"), &args.0, [rows as u32, 1, 1])?, true));
                Ok(())
            };
            // Embedding delle patch, sommato alle posizioni già in x.
            gemm(&mut arena, &mut list, lin(pb, pl, &self.patch, x, d, s, true, 0), true)?;
            if let Some(p) = self.pre_ln {
                ln(&mut arena, &mut list, x, p, x, s)?;
            }
            let ffn_act = if v.proj == Proj::Muse { 2 } else { 1 };
            let scale = 1.0 / libm_sqrtf(hd as f32);
            for (il, l) in self.layers.iter().enumerate() {
                ln(&mut arena, &mut list, x, l.ln1, h, s)?;
                if let Some(w) = &l.qkv {
                    gemm(&mut arena, &mut list, lin(h, d, w, qkv, 3 * d, s, false, 0), true)?;
                } else {
                    gemm(&mut arena, &mut list, lin(h, d, l.q.as_ref().unwrap(), q, d, s, false, 0), false)?;
                    gemm(&mut arena, &mut list, lin(h, d, l.k.as_ref().unwrap(), k, d, s, false, 0), false)?;
                    gemm(&mut arena, &mut list, lin(h, d, l.v.as_ref().unwrap(), vv, d, s, false, 0), true)?;
                }
                for (buf, last) in [(q, false), (k, true)] {
                    let args = Args::new().ptr(a(buf)).ptr(a(rt)).u(ldq as u32).u(nh as u32).u(hd as u32).u(v.rope_adjacent() as u32);
                    list.push((arena.launch(self.code("v_rope"), &args.0, [s as u32, 1, 1])?, last));
                }
                // Attenzione: per finestra (o tutte le patch), più teste per lancio se i
                // punteggi entrano nel blocco da s² valori.
                let win: Vec<(usize, usize)> = if v.is_global(il) { alloc::vec![(0, s)] } else { ranges.clone() };
                for &(w0, w1) in &win {
                    let len = w1 - w0;
                    let hz = (s * s / (len * len)).clamp(1, nh);
                    let mut h0 = 0;
                    while h0 < nh {
                        let zc = hz.min(nh - h0);
                        let qa = q + f(w0 * ldq + h0 * hd);
                        let ka = k + f(w0 * ldq + h0 * hd);
                        let va = vv + f(w0 * ldq + h0 * hd);
                        let gm = Gemm {
                            x: qa,
                            ldx: ldq as u32,
                            sx: hd as u32,
                            w: ka,
                            fmt: WFmt::F32,
                            ldw: ldq as u32,
                            sw: hd as u32,
                            trans: false,
                            bias: None,
                            y: sc,
                            ldy: len as u32,
                            sy: (len * len) as u32,
                            m: len as u32,
                            n: len as u32,
                            k: hd as u32,
                            z: zc as u32,
                            alpha: scale,
                            acc: false,
                            act: 0,
                        };
                        gemm(&mut arena, &mut list, gm, true)?;
                        let args = Args::new().ptr(a(sc)).u(len as u32).u((len * len) as u32);
                        list.push((arena.launch(self.code("v_softmax"), &args.0, [len as u32, zc as u32, 1])?, true));
                        let gm = Gemm {
                            x: sc,
                            ldx: len as u32,
                            sx: (len * len) as u32,
                            w: va,
                            fmt: WFmt::F32,
                            ldw: ldq as u32,
                            sw: hd as u32,
                            trans: true,
                            bias: None,
                            y: o + f(w0 * d + h0 * hd),
                            ldy: d as u32,
                            sy: hd as u32,
                            m: len as u32,
                            n: hd as u32,
                            k: len as u32,
                            z: zc as u32,
                            alpha: 1.0,
                            acc: false,
                            act: 0,
                        };
                        gemm(&mut arena, &mut list, gm, true)?;
                        h0 += zc;
                    }
                }
                gemm(&mut arena, &mut list, lin(o, d, &l.out, x, d, s, true, 0), true)?;
                ln(&mut arena, &mut list, x, l.ln2, h, s)?;
                gemm(&mut arena, &mut list, lin(h, d, &l.up, fb, ff, s, false, ffn_act), true)?;
                gemm(&mut arena, &mut list, lin(fb, ff, &l.down, x, d, s, true, 0), true)?;
            }
            ln(&mut arena, &mut list, x, self.post_ln, x, s)?;
            // Ingresso del proiettore: 4 patch per vettore. Qwen: le 4 patch del vettore sono
            // già consecutive (ordine "merge"), concatenate; Muse: pixel shuffle con il canale
            // esterno, indici preparati dalla CPU.
            let mut cur = (x, 4 * d);
            if v.proj == Proj::Muse {
                let args = Args::new().ptr(a(x)).ptr(a(gi)).ptr(a(z)).u(d as u32);
                list.push((arena.launch(self.code("v_gather"), &args.0, [t as u32, 1, 1])?, true));
                cur = (z, 4 * d);
            }
            let merger_act = if v.merger_erf { 2 } else { 1 };
            for (i, m) in self.mm.iter().enumerate() {
                let dst = if i % 2 == 0 { m1 } else { m2 };
                let act = if i + 1 < self.mm.len() { merger_act } else { 0 };
                gemm(&mut arena, &mut list, lin(cur.0, cur.1, m, dst, m.rows as usize, t, false, act), true)?;
                cur = (dst, m.rows as usize);
            }
            // Invio a pezzi (l'anello dei comandi è da 256 KiB).
            let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
            for chunk in list.chunks(400) {
                let mut cmds: Vec<u32> = Vec::with_capacity(chunk.len() * (4 + b.len()));
                for (l, wait) in chunk {
                    cmds.extend_from_slice(l);
                    if *wait {
                        cmds.extend_from_slice(&b);
                    }
                }
                let seq = gpu.submit(rpc, &cmds)?;
                gpu.wait(rpc, seq, 60_000_000)?;
            }
            // Uscita nella RAM di sistema.
            let out_dim = cur.1;
            let n_out = t * out_dim;
            let (ob, ob_va) = sys_buf(gpu, f(n_out).next_multiple_of(PAGE))?;
            sysb.push(Buf { pa: ob.pa, len: ob.len });
            gpu.copy(rpc, VA_VRAM + cur.0, ob_va, f(n_out))?;
            crate::arch::cpu::clflush_range(ob.pa, f(n_out));
            let out = unsafe { core::slice::from_raw_parts(ob.pa as *const f32, n_out) }.to_vec();
            if out.iter().any(|v| !v.is_finite()) {
                return Err(String::from("valori non finiti nell'uscita del modulo visivo"));
            }
            Ok(out)
        })();
        for b in &sysb {
            gpu.vmm.unmap_4k(VA_SYS + b.pa, b.len);
            crate::phys::free(b.pa, b.len);
        }
        work.free();
        res
    }
}

fn libm_sqrtf(x: f32) -> f32 {
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
}
