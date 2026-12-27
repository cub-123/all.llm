//! Moduli visivi (file mmproj GGUF): da un'immagine ai vettori che entrano nel modello di
//! testo al posto dei token segnaposto.
//!
//! - `qwen3vl_merger` (Qwen4-35B-A3B, specifica in `riferimenti/qwen4-vision-spec.md`):
//!   ViT con posizioni apprese interpolate e RoPE 2D, merger 2×2 → 2048.
//! - `muse-glimmer-1.5` (Muse-Glimmer, `riferimenti/muse-vision-spec.md`).
//!
//! Prima versione sulla CPU in f32 (riferimento per la GPU).

use crate::gguf::{GgmlType, Gguf};
use crate::immagine::Rgb;
use crate::model::{exp_f64, floor_f64, libm_sqrt, sin_cos_f64, tensor, vector};
use crate::quant::{self, Tensor};
use crate::{Parallel, Simd, SyncPtr};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Proj {
    /// Qwen3-VL / Qwen4.
    Qwen3VL,
    /// Muse-Glimmer 1.5.
    Muse,
}

/// Prodotto lineare con bias facoltativo.
pub struct Lin<'a> {
    pub w: Tensor<'a>,
    pub b: Option<Vec<f32>>,
}

pub struct VLayer<'a> {
    pub ln1: (Vec<f32>, Vec<f32>),
    pub ln2: (Vec<f32>, Vec<f32>),
    /// q, k, v fusi (Qwen3-VL) o separati (Muse).
    pub qkv: Option<Lin<'a>>,
    pub q: Option<Lin<'a>>,
    pub k: Option<Lin<'a>>,
    pub v: Option<Lin<'a>>,
    pub out: Lin<'a>,
    pub up: Lin<'a>,
    pub down: Lin<'a>,
}

pub struct Vision<'a> {
    pub proj: Proj,
    pub name: String,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub patch: usize,
    pub merge: usize,
    pub eps: f32,
    /// Larghezza dei vettori d'uscita (= larghezza del modello di testo).
    pub out_dim: usize,
    /// Pesi dell'embedding delle patch (n_embd × 3·p·p, i due tap temporali sommati).
    pub patch_w: Vec<f32>,
    pub patch_b: Option<Vec<f32>>,
    /// Posizioni apprese (lato × lato righe da n_embd).
    pos: Vec<f32>,
    pos_side: usize,
    pub pre_ln: Option<(Vec<f32>, Vec<f32>)>,
    pub post_ln: (Vec<f32>, Vec<f32>),
    pub layers: Vec<VLayer<'a>>,
    pub mm: Vec<Lin<'a>>,
    /// GELU del merger con erf (fedele all'addestramento) o tanh (come llama.cpp).
    pub merger_erf: bool,
    pub rope_theta: f32,
}

/// Immagine pronta per l'encoder: patch in ordine di elaborazione e loro coordinate.
pub struct Picture {
    /// Griglia delle patch (colonne, righe) e dei token d'uscita.
    pub gw: usize,
    pub gh: usize,
    pub nx: usize,
    pub ny: usize,
    /// Patch (S × 3·p·p, canale, riga, colonna).
    pub px: Vec<f32>,
    /// Riga e colonna di ogni patch (nell'ordine di `px`).
    pub py: Vec<u32>,
    pub pxc: Vec<u32>,
}

impl Picture {
    pub fn tokens(&self) -> usize {
        self.nx * self.ny
    }
}

fn lin<'a>(g: &Gguf<'a>, name: &str) -> Result<Lin<'a>, String> {
    let w = tensor(g, &format!("{}.weight", name))?;
    let bn = format!("{}.bias", name);
    let b = if g.tensor(&bn).is_some() { Some(vector(g, &bn)?) } else { None };
    Ok(Lin { w, b })
}

fn opt_lin<'a>(g: &Gguf<'a>, name: &str) -> Result<Option<Lin<'a>>, String> {
    if g.tensor(&format!("{}.weight", name)).is_some() { Ok(Some(lin(g, name)?)) } else { Ok(None) }
}

fn ln(g: &Gguf, name: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
    Ok((vector(g, &format!("{}.weight", name))?, vector(g, &format!("{}.bias", name))?))
}

/// Il file è un modulo visivo (mmproj) e, se sì, per quale modello: architettura del
/// modello di testo compatibile.
pub fn projector_arch(g: &Gguf) -> Option<&'static str> {
    if g.get_str("general.architecture") != Some("clip") {
        return None;
    }
    let p = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type"))?;
    match p {
        "qwen3vl_merger" => Some("qwen4exp"),
        "muse-glimmer-1.5" => Some("muse-glimmer"),
        _ => None,
    }
}

impl<'a> Vision<'a> {
    pub fn load(g: &Gguf<'a>) -> Result<Vision<'a>, String> {
        if g.get_str("general.architecture") != Some("clip") {
            return Err(String::from("non è un modulo visivo (mmproj)"));
        }
        let ptype = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")).unwrap_or("");
        let proj = match ptype {
            "qwen3vl_merger" => Proj::Qwen3VL,
            "muse-glimmer-1.5" => Proj::Muse,
            p => return Err(format!("modulo visivo '{}' non supportato", p)),
        };
        let u = |k: &str| g.get_u64(&format!("clip.vision.{}", k)).map(|v| v as usize).ok_or_else(|| format!("metadato mancante: clip.vision.{}", k));
        let n_embd = u("embedding_length")?;
        let n_head = u("attention.head_count")?;
        let n_ff = u("feed_forward_length")?;
        let n_layer = u("block_count")?;
        let patch = u("patch_size")?;
        let merge = g.get_u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        let eps = g.get_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6);
        let out_dim = u("projection_dim")?;
        if n_embd == 0 || n_head == 0 || patch == 0 || n_layer > 1024 || n_embd % n_head != 0 || (n_embd / n_head) % 4 != 0 || merge != 2 {
            return Err(String::from("modulo visivo con dimensioni non supportate"));
        }
        if g.get_u64("clip.vision.n_wa_pattern").is_some_and(|v| v != 0) || g.tensor("v.deepstack.0.fc1.weight").is_some() {
            return Err(String::from("modulo visivo con finestre o deepstack non supportato"));
        }
        // Patch: due tap temporali (immagine ripetuta) sommati.
        let p0 = vector(g, "v.patch_embd.weight")?;
        let mut patch_w = p0;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let p1 = vector(g, "v.patch_embd.weight.1")?;
            for (a, b) in patch_w.iter_mut().zip(&p1) {
                *a += *b;
            }
        }
        if patch_w.len() != n_embd * 3 * patch * patch {
            return Err(String::from("v.patch_embd.weight con forma inattesa"));
        }
        let patch_b = if g.tensor("v.patch_embd.bias").is_some() { Some(vector(g, "v.patch_embd.bias")?) } else { None };
        let pos = vector(g, "v.position_embd.weight")?;
        let n_pos = pos.len() / n_embd;
        let pos_side = (libm_sqrt(n_pos as f32) + 0.5) as usize;
        if pos_side == 0 || pos_side * pos_side != n_pos || pos.len() != n_pos * n_embd {
            return Err(String::from("posizioni apprese non quadrate"));
        }
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let b = |s: &str| format!("v.blk.{}.{}", l, s);
            let layer = VLayer {
                ln1: ln(g, &b("ln1"))?,
                ln2: ln(g, &b("ln2"))?,
                qkv: opt_lin(g, &b("attn_qkv"))?,
                q: opt_lin(g, &b("attn_q"))?,
                k: opt_lin(g, &b("attn_k"))?,
                v: opt_lin(g, &b("attn_v"))?,
                out: lin(g, &b("attn_out"))?,
                up: lin(g, &b("ffn_up"))?,
                down: lin(g, &b("ffn_down"))?,
            };
            if layer.qkv.is_none() && (layer.q.is_none() || layer.k.is_none() || layer.v.is_none()) {
                return Err(format!("strato {} del modulo visivo senza q/k/v", l));
            }
            if g.tensor(&b("ffn_gate.weight")).is_some() {
                return Err(String::from("modulo visivo con MLP a gate non supportato"));
            }
            layers.push(layer);
        }
        let pre_ln = if g.tensor("v.pre_ln.weight").is_some() { Some(ln(g, "v.pre_ln")?) } else { None };
        let post_ln = ln(g, "v.post_ln")?;
        let mut mm = Vec::new();
        for i in 0..4 {
            if let Some(l) = opt_lin(g, &format!("mm.{}", i))? {
                mm.push(l);
            }
        }
        if mm.is_empty() || mm.last().unwrap().w.rows != out_dim {
            return Err(String::from("proiettore del modulo visivo mancante o con larghezza inattesa"));
        }
        Ok(Vision {
            proj,
            name: String::from(g.get_str("general.name").unwrap_or("")),
            n_embd,
            n_head,
            n_ff,
            patch,
            merge,
            eps,
            out_dim,
            patch_w,
            patch_b,
            pos,
            pos_side,
            pre_ln,
            post_ln,
            layers,
            mm,
            merger_erf: true,
            rope_theta: 10000.0,
        })
    }

    /// Prepara l'immagine: dimensione di arrivo, ridimensionamento, normalizzazione, patch.
    /// `max_tokens`: limite dei vettori d'uscita (0 = predefinito del modulo).
    pub fn prepare(&self, img: &Rgb, max_tokens: usize) -> Result<Picture, String> {
        match self.proj {
            Proj::Qwen3VL => self.prepare_qwen(img, if max_tokens == 0 { 1024 } else { max_tokens }),
            Proj::Muse => self.prepare_muse(img, if max_tokens == 0 { 1024 } else { max_tokens }),
        }
    }

    /// Muse-Glimmer (llama.cpp `mtmd_image_preprocessor_muse_glimmer`): griglia a multipli
    /// di 28 che conserva le proporzioni (`muse_glimmer_grid_size`), Lanczos di Pillow
    /// (stirando alla griglia), (v/255 − 0,5)/0,5 arrotondato a f16 come l'im2col di
    /// ggml, patch in ordine raster.
    fn prepare_muse(&self, img: &Rgb, max_tokens: usize) -> Result<Picture, String> {
        let a = self.patch * self.merge;
        let (w2, h2) = muse_grid(img.w, img.h, a, max_tokens);
        let small = resize_pillow(img, w2, h2, Filter::Lanczos);
        let mut lut = [0.0f32; 256];
        for (v, l) in lut.iter_mut().enumerate() {
            *l = crate::quant::f16_to_f32(crate::quant::f32_to_f16((v as f32 / 255.0 - 0.5) / 0.5));
        }
        let p = self.patch;
        let (gw, gh) = (w2 / p, h2 / p);
        let s = gw * gh;
        let pl = 3 * p * p;
        let mut px = vec![0.0f32; s * pl];
        let (mut py, mut pxc) = (Vec::with_capacity(s), Vec::with_capacity(s));
        for y in 0..gh {
            for x in 0..gw {
                let t = y * gw + x;
                py.push(y as u32);
                pxc.push(x as u32);
                let o = &mut px[t * pl..(t + 1) * pl];
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            o[c * p * p + ky * p + kx] = lut[small.data[((y * p + ky) * w2 + x * p + kx) * 3 + c] as usize];
                        }
                    }
                }
            }
        }
        Ok(Picture { gw, gh, nx: gw / 2, ny: gh / 2, px, py, pxc })
    }

    /// Qwen3-VL come il processore HF e llama.cpp (`mtmd_image_preprocessor_qwen3vl`):
    /// smart resize in f64 con l'arrotondamento al pari a multipli di 32, bicubico di
    /// Pillow alla dimensione di arrivo (stirando: Strata invece mantiene le proporzioni
    /// con bordi neri, `pad`), (v/255 − 0,5)/0,5, patch in ordine "merge" (blocchi 2×2
    /// consecutivi).
    fn prepare_qwen(&self, img: &Rgb, max_tokens: usize) -> Result<Picture, String> {
        let a = self.patch * self.merge;
        let unit = (a * a) as i64;
        let pad = false;
        let (w2, h2) = if pad {
            smart_resize(img.w, img.h, a, 8 * unit, max_tokens as i64 * unit)
        } else {
            smart_resize_hf(img.w, img.h, a, 8 * unit, max_tokens as i64 * unit)
        };
        let r = (w2 as f64 / img.w as f64).min(h2 as f64 / img.h as f64);
        let (nw, nh) = if pad {
            (w2.min(ceil_f64(img.w as f64 * r) as usize).max(1), h2.min(ceil_f64(img.h as f64 * r) as usize).max(1))
        } else {
            (w2, h2)
        };
        let small = resize_pillow(img, nw, nh, Filter::Bicubic);
        let (left, top) = ((w2 - nw) / 2, (h2 - nh) / 2);
        let mut lut = [0.0f32; 256];
        for (v, l) in lut.iter_mut().enumerate() {
            *l = (v as f32 / 255.0 - 0.5) / 0.5;
        }
        let black = lut[0];
        let pix = |x: usize, y: usize, c: usize| -> f32 {
            if x < left || y < top || x >= left + nw || y >= top + nh {
                black
            } else {
                lut[small.data[((y - top) * nw + (x - left)) * 3 + c] as usize]
            }
        };
        let p = self.patch;
        let (gw, gh) = (w2 / p, h2 / p);
        let (nx, ny) = (gw / 2, gh / 2);
        let s = gw * gh;
        let pl = 3 * p * p;
        let mut px = vec![0.0f32; s * pl];
        let (mut py, mut pxc) = (Vec::with_capacity(s), Vec::with_capacity(s));
        let mut t = 0;
        for by in 0..ny {
            for bx in 0..nx {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (y, x) = (2 * by + dy, 2 * bx + dx);
                        py.push(y as u32);
                        pxc.push(x as u32);
                        let o = &mut px[t * pl..(t + 1) * pl];
                        for c in 0..3 {
                            for ky in 0..p {
                                for kx in 0..p {
                                    o[c * p * p + ky * p + kx] = pix(x * p + kx, y * p + ky, c);
                                }
                            }
                        }
                        t += 1;
                    }
                }
            }
        }
        Ok(Picture { gw, gh, nx, ny, px, py, pxc })
    }

    /// Posizioni apprese interpolate da sommare alle patch (S × n_embd, ordine di `pic`).
    pub fn pos_grid(&self, pic: &Picture) -> Vec<f32> {
        let mut x = vec![0.0f32; pic.gw * pic.gh * self.n_embd];
        match self.proj {
            Proj::Qwen3VL => self.add_pos_qwen(&mut x, pic),
            Proj::Muse => self.add_pos_muse(&mut x, pic),
        }
        x
    }

    /// Strato con l'attenzione su tutte le patch (Muse: gli altri a finestre).
    pub fn is_global(&self, il: usize) -> bool {
        self.proj != Proj::Muse || il == self.layers.len() - 1 || (il + 1) % 4 == 0
    }

    /// RoPE 2D a coppie adiacenti (Muse) o a metà testa (Qwen).
    pub fn rope_adjacent(&self) -> bool {
        self.proj == Proj::Muse
    }

    /// Muse: patch in ordine di finestra (raster delle finestre, raster dentro la finestra)
    /// e intervalli delle finestre in quell'ordine. None senza finestre.
    pub fn window_order(&self, pic: &Picture) -> Option<(Vec<u32>, Vec<(usize, usize)>)> {
        if self.proj != Proj::Muse {
            return None;
        }
        let w = self.pos_side;
        let (nww, nwh) = (pic.gw.div_ceil(w), pic.gh.div_ceil(w));
        let mut perm = Vec::with_capacity(pic.gw * pic.gh);
        let mut ranges = Vec::new();
        for wy in 0..nwh {
            for wx in 0..nww {
                let a = perm.len();
                for hh in 0..w {
                    for ww in 0..w {
                        let (gy, gx) = (wy * w + hh, wx * w + ww);
                        if gy < pic.gh && gx < pic.gw {
                            perm.push((gy * pic.gw + gx) as u32);
                        }
                    }
                }
                if perm.len() > a {
                    ranges.push((a, perm.len()));
                }
            }
        }
        Some((perm, ranges))
    }

    /// Patch (indice in `pic`) che va nel posto `s` (0..4) del vettore d'uscita `o`.
    pub fn merge_source(&self, pic: &Picture, o: usize, s: usize) -> usize {
        match self.proj {
            Proj::Qwen3VL => 4 * o + s,
            Proj::Muse => (2 * (o / pic.nx) + s / 2) * pic.gw + 2 * (o % pic.nx) + s % 2,
        }
    }

    /// Larghezza delle patch (3·p·p valori).
    pub fn patch_len(&self) -> usize {
        3 * self.patch * self.patch
    }

    /// Vettori d'uscita (tokens × out_dim, in ordine di riga sulla griglia dei token).
    pub fn encode(&self, pic: &Picture, par: &dyn Parallel, simd: Simd) -> Result<Vec<f32>, String> {
        let d = self.n_embd;
        let s = pic.gw * pic.gh;
        let pl = 3 * self.patch * self.patch;
        // Embedding delle patch.
        let pw = f32_tensor(&self.patch_w, d, pl);
        let mut x = vec![0.0f32; s * d];
        quant::matmul(par, simd, &pw, &pic.px, s, &mut x);
        if let Some(b) = &self.patch_b {
            add_bias(&mut x, b);
        }
        // Posizioni apprese interpolate.
        match self.proj {
            Proj::Qwen3VL => self.add_pos_qwen(&mut x, pic),
            Proj::Muse => self.add_pos_muse(&mut x, pic),
        }
        // Muse: finestre di lato `pos_side` patch (strati non globali), in ordine raster.
        let windows = if self.proj == Proj::Muse {
            let w = self.pos_side;
            let nww = pic.gw.div_ceil(w);
            let ids: Vec<u32> = (0..s).map(|t| ((pic.py[t] as usize / w) * nww + pic.pxc[t] as usize / w) as u32).collect();
            let mut members: Vec<Vec<u32>> = vec![Vec::new(); nww * pic.gh.div_ceil(w)];
            for (t, &id) in ids.iter().enumerate() {
                members[id as usize].push(t as u32);
            }
            Some((ids, members))
        } else {
            None
        };
        let n_layer = self.layers.len();
        if let Some((w, b)) = &self.pre_ln {
            layer_norm_rows(par, &mut x, d, w, b, self.eps);
        }
        let hd = d / self.n_head;
        let mut h = vec![0.0f32; s * d];
        let mut q = vec![0.0f32; s * d];
        let mut k = vec![0.0f32; s * d];
        let mut v = vec![0.0f32; s * d];
        let mut o = vec![0.0f32; s * d];
        let mut f = vec![0.0f32; s * self.n_ff];
        let rope = self.rope_tables(pic, hd);
        for (il, layer) in self.layers.iter().enumerate() {
            h.copy_from_slice(&x);
            layer_norm_rows(par, &mut h, d, &layer.ln1.0, &layer.ln1.1, self.eps);
            if let Some(qkv) = &layer.qkv {
                let mut t = vec![0.0f32; s * 3 * d];
                linear(par, simd, qkv, &h, s, &mut t);
                for i in 0..s {
                    q[i * d..(i + 1) * d].copy_from_slice(&t[i * 3 * d..i * 3 * d + d]);
                    k[i * d..(i + 1) * d].copy_from_slice(&t[i * 3 * d + d..i * 3 * d + 2 * d]);
                    v[i * d..(i + 1) * d].copy_from_slice(&t[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
                }
            } else {
                linear(par, simd, layer.q.as_ref().unwrap(), &h, s, &mut q);
                linear(par, simd, layer.k.as_ref().unwrap(), &h, s, &mut k);
                linear(par, simd, layer.v.as_ref().unwrap(), &h, s, &mut v);
            }
            self.apply_rope(&mut q, s, hd, &rope);
            self.apply_rope(&mut k, s, hd, &rope);
            let global = il == n_layer - 1 || (il + 1) % 4 == 0;
            let win = match &windows {
                Some((ids, members)) if !global => Some((&ids[..], &members[..])),
                _ => None,
            };
            attention(par, &q, &k, &v, s, self.n_head, hd, &mut o, win);
            linear(par, simd, &layer.out, &o, s, &mut h);
            for (xv, hv) in x.iter_mut().zip(&h) {
                *xv += *hv;
            }
            h.copy_from_slice(&x);
            layer_norm_rows(par, &mut h, d, &layer.ln2.0, &layer.ln2.1, self.eps);
            linear(par, simd, &layer.up, &h, s, &mut f);
            par_map(par, &mut f, if self.proj == Proj::Muse { gelu_erf } else { gelu_tanh });
            linear(par, simd, &layer.down, &f, s, &mut h);
            for (xv, hv) in x.iter_mut().zip(&h) {
                *xv += *hv;
            }
        }
        // Merger: norma per patch, 2×2 patch consecutive concatenate, MLP.
        layer_norm_rows(par, &mut x, d, &self.post_ln.0, &self.post_ln.1, self.eps);
        let t = pic.tokens();
        let mut cur = if self.proj == Proj::Muse {
            // Pixel shuffle 2×2: canale esterno, sottoposizione (2·ry + rx) interna.
            let mut z = vec![0.0f32; t * 4 * d];
            for oy in 0..pic.ny {
                for ox in 0..pic.nx {
                    let o = oy * pic.nx + ox;
                    for sp in 0..4 {
                        let src = (2 * oy + sp / 2) * pic.gw + 2 * ox + sp % 2;
                        for c in 0..d {
                            z[o * 4 * d + c * 4 + sp] = x[src * d + c];
                        }
                    }
                }
            }
            z
        } else {
            x
        };
        let mut n_in = 4 * d;
        for (i, m) in self.mm.iter().enumerate() {
            if m.w.cols != n_in {
                return Err(format!("proiettore {}: {} colonne invece di {}", i, m.w.cols, n_in));
            }
            let mut y = vec![0.0f32; t * m.w.rows];
            linear(par, simd, m, &cur, t, &mut y);
            if i + 1 < self.mm.len() {
                par_map(par, &mut y, if self.merger_erf { gelu_erf } else { gelu_tanh });
            }
            n_in = m.w.rows;
            cur = y;
        }
        Ok(cur)
    }

    /// Qwen3-VL: tabella 48×48 interpolata bilinearmente con "align corners" sulle
    /// coordinate delle patch (pesi in f64 come ling32, `l32v.cpp:602-627`).
    fn add_pos_qwen(&self, x: &mut [f32], pic: &Picture) {
        let (d, g) = (self.n_embd, self.pos_side);
        for t in 0..pic.gw * pic.gh {
            let (y, xc) = (pic.py[t] as f64, pic.pxc[t] as f64);
            let fy = if pic.gh > 1 { y * (g - 1) as f64 / (pic.gh - 1) as f64 } else { 0.0 };
            let fx = if pic.gw > 1 { xc * (g - 1) as f64 / (pic.gw - 1) as f64 } else { 0.0 };
            let (y0, x0) = (floor_f64(fy) as usize, floor_f64(fx) as usize);
            let (y1, x1) = ((y0 + 1).min(g - 1), (x0 + 1).min(g - 1));
            let (dh, dw) = (fy - y0 as f64, fx - x0 as f64);
            let w11 = dh * dw;
            let w10 = dh - w11;
            let w01 = dw - w11;
            let w00 = 1.0 - dh - w01;
            let (w00, w01, w10, w11) = (w00 as f32, w01 as f32, w10 as f32, w11 as f32);
            let e = |r: usize, c: usize| &self.pos[(r * g + c) * d..(r * g + c + 1) * d];
            let (e00, e01, e10, e11) = (e(y0, x0), e(y0, x1), e(y1, x0), e(y1, x1));
            let row = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                row[i] += e00[i] * w00 + e01[i] * w01 + e10[i] * w10 + e11[i] * w11;
            }
        }
    }

    /// Muse: tabella 32×32 ridimensionata con il bilineare di ggml (mezzo pixel, bordo
    /// replicato, f32: `ggml_interpolate` senza ALIGN_CORNERS), sommata in ordine raster.
    fn add_pos_muse(&self, x: &mut [f32], pic: &Picture) {
        let (d, g) = (self.n_embd, self.pos_side);
        let (sf0, sf1) = (pic.gw as f32 / g as f32, pic.gh as f32 / g as f32);
        let axis = |o: usize, sf: f32| {
            let v = (o as f32 + 0.5) / sf - 0.5;
            let i0 = floor_f64(v as f64) as i64;
            let (a, b) = (i0.clamp(0, g as i64 - 1) as usize, (i0 + 1).clamp(0, g as i64 - 1) as usize);
            let dd = (v - a as f32).clamp(0.0, 1.0);
            (a, b, dd)
        };
        for t in 0..pic.gw * pic.gh {
            let (y0, y1, dy) = axis(pic.py[t] as usize, sf1);
            let (x0, x1, dx) = axis(pic.pxc[t] as usize, sf0);
            let e = |r: usize, c: usize| &self.pos[(r * g + c) * d..(r * g + c + 1) * d];
            let (e00, e01, e10, e11) = (e(y0, x0), e(y0, x1), e(y1, x0), e(y1, x1));
            let row = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                row[i] += e00[i] * (1.0 - dx) * (1.0 - dy) + e01[i] * dx * (1.0 - dy) + e10[i] * (1.0 - dx) * dy + e11[i] * dx * dy;
            }
        }
    }

    /// Coseni e seni della RoPE 2D per ogni patch: (S × hd/2) coppie. Qwen: la prima metà
    /// delle coppie con la riga, la seconda con la colonna; Muse: la prima con la colonna
    /// + 1, la seconda con la riga + 1.
    pub fn rope_tables(&self, pic: &Picture, hd: usize) -> Vec<(f32, f32)> {
        let half = hd / 2;
        let nf = half / 2;
        let s = pic.gw * pic.gh;
        let inv: Vec<f64> = (0..nf).map(|f| exp_f64(-(2.0 * f as f64 / half as f64) * crate::model::ln_f64(self.rope_theta as f64))).collect();
        let mut t = Vec::with_capacity(s * half);
        let muse = self.proj == Proj::Muse;
        for p in 0..s {
            for j in 0..half {
                let pos = match (muse, j < nf) {
                    (false, true) => pic.py[p],
                    (false, false) => pic.pxc[p],
                    (true, true) => pic.pxc[p] + 1,
                    (true, false) => pic.py[p] + 1,
                } as f64;
                let (sn, cs) = sin_cos_f64(pos * inv[j % nf]);
                t.push((cs as f32, sn as f32));
            }
        }
        t
    }

    /// Qwen3-VL: coppie (j, j + hd/2); Muse: coppie adiacenti (2j, 2j + 1).
    fn apply_rope(&self, m: &mut [f32], s: usize, hd: usize, tab: &[(f32, f32)]) {
        let half = hd / 2;
        let muse = self.proj == Proj::Muse;
        for p in 0..s {
            let tp = &tab[p * half..(p + 1) * half];
            for h in 0..self.n_head {
                let v = &mut m[p * self.n_embd + h * hd..p * self.n_embd + (h + 1) * hd];
                for j in 0..half {
                    let (c, sn) = tp[j];
                    let (ia, ib) = if muse { (2 * j, 2 * j + 1) } else { (j, j + half) };
                    let (a, b) = (v[ia], v[ib]);
                    v[ia] = a * c - b * sn;
                    v[ib] = b * c + a * sn;
                }
            }
        }
    }
}

/// Vista f32 di un vettore come tensore (righe × colonne).
fn f32_tensor(v: &[f32], rows: usize, cols: usize) -> Tensor<'_> {
    let data = unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    Tensor { ty: GgmlType::F32, rows, cols, data }
}

fn add_bias(y: &mut [f32], b: &[f32]) {
    for row in y.chunks_mut(b.len()) {
        for (v, bb) in row.iter_mut().zip(b) {
            *v += *bb;
        }
    }
}

fn linear(par: &dyn Parallel, simd: Simd, l: &Lin, x: &[f32], n: usize, y: &mut [f32]) {
    quant::matmul(par, simd, &l.w, x, n, y);
    if let Some(b) = &l.b {
        add_bias(&mut y[..n * l.w.rows], b);
    }
}

fn par_map(par: &dyn Parallel, v: &mut [f32], f: fn(f32) -> f32) {
    let n = par.threads().max(1);
    let per = v.len().div_ceil(n);
    let len = v.len();
    let p = SyncPtr(v.as_mut_ptr());
    par.run(&|t| {
        let p = p;
        for i in t * per..((t + 1) * per).min(len) {
            unsafe { *p.0.add(i) = f(*p.0.add(i)) };
        }
    });
}

/// LayerNorm con bias su ogni riga, somme in f64.
fn layer_norm_rows(par: &dyn Parallel, x: &mut [f32], d: usize, w: &[f32], b: &[f32], eps: f32) {
    let rows = x.len() / d;
    let n = par.threads().max(1);
    let per = rows.div_ceil(n);
    let p = SyncPtr(x.as_mut_ptr());
    par.run(&|t| {
        let p = p;
        for r in t * per..((t + 1) * per).min(rows) {
            let row = unsafe { core::slice::from_raw_parts_mut(p.0.add(r * d), d) };
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / d as f64;
            let inv = 1.0 / libm_sqrt((var + eps as f64) as f32);
            let mean = mean as f32;
            for i in 0..d {
                row[i] = (row[i] - mean) * inv * w[i] + b[i];
            }
        }
    });
}

/// Attenzione bidirezionale per testa: o = softmax(q kᵀ/√hd) v, su tutte le patch o, con
/// `win` = (finestra di ogni patch, patch di ogni finestra), solo nella propria finestra.
#[allow(clippy::too_many_arguments)]
fn attention(par: &dyn Parallel, q: &[f32], k: &[f32], v: &[f32], s: usize, nh: usize, hd: usize, o: &mut [f32], win: Option<(&[u32], &[Vec<u32>])>) {
    let d = nh * hd;
    // K e V per testa, contigui.
    let mut kh = vec![0.0f32; s * d];
    let mut vh = vec![0.0f32; s * d];
    for p in 0..s {
        for h in 0..nh {
            kh[(h * s + p) * hd..(h * s + p + 1) * hd].copy_from_slice(&k[p * d + h * hd..p * d + (h + 1) * hd]);
            vh[(h * s + p) * hd..(h * s + p + 1) * hd].copy_from_slice(&v[p * d + h * hd..p * d + (h + 1) * hd]);
        }
    }
    let scale = 1.0 / libm_sqrt(hd as f32);
    let jobs = nh * s;
    let next = core::sync::atomic::AtomicUsize::new(0);
    let op = SyncPtr(o.as_mut_ptr());
    let (kh, vh) = (&kh, &vh);
    par.run(&|_t| {
        let op = op;
        let mut sc = vec![0.0f32; s];
        let mut acc = vec![0.0f32; hd];
        loop {
            let j0 = next.fetch_add(16, core::sync::atomic::Ordering::Relaxed);
            if j0 >= jobs {
                break;
            }
            for j in j0..(j0 + 16).min(jobs) {
                let (h, p) = (j / s, j % s);
                let qv = &q[p * d + h * hd..p * d + (h + 1) * hd];
                let keys: Option<&[u32]> = win.map(|(ids, m)| &m[ids[p] as usize][..]);
                let nk = keys.map_or(s, |k| k.len());
                let key = |i: usize| keys.map_or(i, |k| k[i] as usize);
                let sc = &mut sc[..nk];
                let mut mx = f32::NEG_INFINITY;
                for (i, scv) in sc.iter_mut().enumerate() {
                    let t = key(i);
                    let kv = &kh[(h * s + t) * hd..(h * s + t + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += qv[i] * kv[i];
                    }
                    *scv = dot * scale;
                    mx = mx.max(*scv);
                }
                let mut sum = 0.0f64;
                for scv in sc.iter_mut() {
                    *scv = crate::model::exp(*scv - mx);
                    sum += *scv as f64;
                }
                let inv = (1.0 / sum) as f32;
                acc.fill(0.0);
                for (i, &w) in sc.iter().enumerate() {
                    let t = key(i);
                    let vv = &vh[(h * s + t) * hd..(h * s + t + 1) * hd];
                    for i in 0..hd {
                        acc[i] += w * vv[i];
                    }
                }
                let out = unsafe { core::slice::from_raw_parts_mut(op.0.add(p * d + h * hd), hd) };
                for i in 0..hd {
                    out[i] = acc[i] * inv;
                }
            }
        }
    });
}

pub fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + crate::model::tanh(0.797_884_6 * (x + 0.044715 * x * x * x)))
}

pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x as f64 * core::f64::consts::FRAC_1_SQRT_2) as f32)
}

/// erf con la formula 7.1.26 di Abramowitz e Stegun (errore assoluto < 1,5e-7).
pub fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    if x > 6.0 {
        return s;
    }
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp_f64(-x * x);
    s * y
}

fn ceil_f64(x: f64) -> f64 {
    let f = floor_f64(x);
    if f < x { f + 1.0 } else { f }
}

/// roundf di C: metà lontano da zero.
fn roundf(x: f32) -> f32 {
    let t = (x.abs() + 0.5) as i64 as f32;
    if x < 0.0 { -t } else { t }
}

fn floorf(x: f32) -> f32 {
    floor_f64(x as f64) as f32
}

fn ceilf(x: f32) -> f32 {
    ceil_f64(x as f64) as f32
}

/// Arrotondamento al pari (`round` di Python, `nearbyint`).
fn round_even(x: f64) -> f64 {
    let f = floor_f64(x);
    let d = x - f;
    if d > 0.5 || (d == 0.5 && (f as i64) % 2 != 0) { f + 1.0 } else { f }
}

/// Dimensione di arrivo come il processore HF di Qwen-VL (llama.cpp,
/// `mtmd_image_preprocessor_qwen3vl::smart_resize`, immagine ferma: n_frames 1), in f64.
pub fn smart_resize_hf(w: usize, h: usize, a: usize, min_px: i64, max_px: i64) -> (usize, usize) {
    let (wf, hf, af) = (w as f64, h as f64, a as f64);
    let ai = a as i64;
    let mut h2 = round_even(hf / af) as i64 * ai;
    let mut w2 = round_even(wf / af) as i64 * ai;
    if h2 * w2 > max_px {
        let beta = libm_sqrt_f64(hf * wf / max_px as f64);
        h2 = floor_f64(hf / beta / af) as i64 * ai;
        w2 = floor_f64(wf / beta / af) as i64 * ai;
    } else if h2 * w2 < min_px {
        let beta = libm_sqrt_f64(min_px as f64 / (hf * wf));
        h2 = ceil_f64(hf * beta / af) as i64 * ai;
        w2 = ceil_f64(wf * beta / af) as i64 * ai;
    }
    (w2.max(ai) as usize, h2.max(ai) as usize)
}

fn libm_sqrt_f64(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut r = x.max(1e-300);
        for _ in 0..60 {
            r = 0.5 * (r + x / r);
        }
        r
    }
}

/// Dimensione di arrivo (regola del lettore di Strata, `image_resize.cpp:143-159`), in f32.
pub fn smart_resize(w: usize, h: usize, a: usize, min_px: i64, max_px: i64) -> (usize, usize) {
    let (wf, hf, af) = (w as f32, h as f32, a as f32);
    let ai = a as i64;
    let mut w2 = (roundf(wf / af) as i64 * ai).max(ai);
    let mut h2 = (roundf(hf / af) as i64 * ai).max(ai);
    if max_px > 0 && h2 * w2 > max_px {
        let beta = libm_sqrt((hf * wf) / max_px as f32);
        h2 = (floorf((hf / beta) / af) as i64 * ai).max(ai);
        w2 = (floorf((wf / beta) / af) as i64 * ai).max(ai);
    } else if min_px > 0 && h2 * w2 < min_px {
        let beta = libm_sqrt(min_px as f32 / (hf * wf));
        h2 = ceilf((hf * beta) / af) as i64 * ai;
        w2 = ceilf((wf * beta) / af) as i64 * ai;
    }
    (w2 as usize, h2 as usize)
}

/// Filtri di ricampionamento di Pillow.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Bicubic,
    Lanczos,
}

/// Griglia di Muse-Glimmer (llama.cpp `muse_glimmer_grid_size`, f64): il numero di patch
/// unite per lato (`a` pixel) più vicino alle proporzioni, al massimo `max_tokens`.
pub fn muse_grid(w: usize, h: usize, a: usize, max_tokens: usize) -> (usize, usize) {
    let af = a as f64;
    let mut nph = h as f64 / af;
    let mut npw = w as f64 / af;
    let ratio = if nph > 0.0 { npw / nph } else { 1.0 };
    if nph * npw > max_tokens as f64 {
        nph = libm_sqrt_f64(max_tokens as f64 / ratio);
        npw = nph * ratio;
    }
    let hs = [floor_f64(nph) as i64, ceil_f64(nph) as i64];
    let ws = [floor_f64(npw) as i64, ceil_f64(npw) as i64];
    let target = h as f64 / w as f64;
    let mut best: Option<(i64, i64, f64)> = None;
    for &ph in &hs {
        for &pw in &ws {
            if ph < 1 || pw < 1 || ph * pw > max_tokens as i64 {
                continue;
            }
            let d = (ph as f64 / pw as f64 - target).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && ph * pw > bh * bw),
            };
            if better {
                best = Some((ph, pw, d));
            }
        }
    }
    let (ph, pw) = match best {
        Some((ph, pw, _)) => (ph, pw),
        None => (lround(nph).max(1), lround(npw).max(1)),
    };
    (pw as usize * a, ph as usize * a)
}

fn lround(x: f64) -> i64 {
    let t = floor_f64(x.abs() + 0.5) as i64;
    if x < 0.0 { -t } else { t }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let x = x * core::f64::consts::PI;
    sin_cos_f64(x).0 / x
}

/// Coefficienti di Pillow per un lato: per ogni uscita primo indice d'ingresso e pesi
/// interi a 22 bit (`Resample.c`, `precompute_coeffs`).
fn pillow_taps(inp: usize, out: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let kernel = |x: f64| match filter {
        Filter::Bicubic => {
            let a = -0.5;
            let x = x.abs();
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }
        Filter::Lanczos => {
            if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
        }
    };
    let scale = inp as f64 / out as f64;
    let fs = scale.max(1.0);
    let support = if filter == Filter::Lanczos { 3.0 } else { 2.0 } * fs;
    let ss = 1.0 / fs;
    let mut res = Vec::with_capacity(out);
    for o in 0..out {
        let center = (o as f64 + 0.5) * scale;
        let lo = ((center - support + 0.5) as i64).max(0) as usize;
        let hi = ((center + support + 0.5) as i64).min(inp as i64) as usize;
        let n = hi.saturating_sub(lo);
        let mut w: Vec<f64> = (0..n).map(|i| kernel((i as f64 + lo as f64 - center + 0.5) * ss)).collect();
        let sum: f64 = w.iter().sum();
        if sum != 0.0 {
            for v in w.iter_mut() {
                *v /= sum;
            }
        }
        let k: Vec<i32> = w.iter().map(|&v| if v < 0.0 { (v * 4194304.0 - 0.5) as i32 } else { (v * 4194304.0 + 0.5) as i32 }).collect();
        res.push((lo, k));
    }
    res
}

/// Bicubico di Pillow (`Image.resize(..., BICUBIC)`).
pub fn resize_bicubic(img: &Rgb, w2: usize, h2: usize) -> Rgb {
    resize_pillow(img, w2, h2, Filter::Bicubic)
}

/// Ridimensionamento identico a `Image.resize` di Pillow: prima le righe poi le colonne,
/// ogni passo saltato se quel lato non cambia, intermedio in u8.
pub fn resize_pillow(img: &Rgb, w2: usize, h2: usize, filter: Filter) -> Rgb {
    let clamp = |acc: i64| (acc >> 22).clamp(0, 255) as u8;
    let mut cur = Rgb { w: img.w, h: img.h, data: img.data.clone() };
    if w2 != cur.w {
        let taps = pillow_taps(cur.w, w2, filter);
        let mut out = vec![0u8; w2 * cur.h * 3];
        for y in 0..cur.h {
            for (x, (lo, k)) in taps.iter().enumerate() {
                for c in 0..3 {
                    let mut acc: i64 = 1 << 21;
                    for (i, &kk) in k.iter().enumerate() {
                        acc += cur.data[(y * cur.w + lo + i) * 3 + c] as i64 * kk as i64;
                    }
                    out[(y * w2 + x) * 3 + c] = clamp(acc);
                }
            }
        }
        cur = Rgb { w: w2, h: cur.h, data: out };
    }
    if h2 != cur.h {
        let taps = pillow_taps(cur.h, h2, filter);
        let mut out = vec![0u8; cur.w * h2 * 3];
        for (y, (lo, k)) in taps.iter().enumerate() {
            for x in 0..cur.w {
                for c in 0..3 {
                    let mut acc: i64 = 1 << 21;
                    for (i, &kk) in k.iter().enumerate() {
                        acc += cur.data[((lo + i) * cur.w + x) * 3 + c] as i64 * kk as i64;
                    }
                    out[(y * cur.w + x) * 3 + c] = clamp(acc);
                }
            }
        }
        cur = Rgb { w: cur.w, h: h2, data: out };
    }
    cur
}

/// Segnaposto di un'immagine nel testo dei messaggi (U+FFFC, "oggetto sostituito"): il
/// prompt si tokenizza a pezzi e al suo posto vanno i vettori dell'immagine.
pub const MARK: char = '\u{FFFC}';

/// Prompt con immagini: per ogni posizione il token e, per i posti dell'immagine,
/// (indice dell'immagine, riga dei suoi vettori). `pos3`: posizioni M-RoPE (t, h, w) di
/// Qwen4 (None = posizioni consecutive).
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub embd: Vec<Option<(usize, usize)>>,
    pub pos3: Option<Vec<[u32; 3]>>,
}

impl Prompt {
    /// Posizione M-RoPE dopo il prompt (le celle successive avanzano di uno).
    pub fn next_pos(&self) -> u32 {
        match &self.pos3 {
            Some(p) => p.last().map_or(0, |l| l[0].max(l[1]).max(l[2]) + 1),
            None => self.tokens.len() as u32,
        }
    }
}

/// Tokenizza `text` con i segnaposto `MARK`: `grids[k]` = (colonne, righe) di token
/// dell'immagine k. `arch` sceglie i token attorno all'immagine.
pub fn build_prompt(tok: &crate::tokenizer::Tokenizer, text: &str, add_bos: bool, arch: &str, grids: &[(usize, usize)]) -> Result<Prompt, String> {
    let pieces: Vec<&str> = text.split(MARK).collect();
    if pieces.len() != grids.len() + 1 {
        return Err(format!("{} immagini per {} segnaposto", grids.len(), pieces.len() - 1));
    }
    let (start, pad, end, mrope) = match arch {
        "qwen4exp" => ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>", true),
        "muse-glimmer" => ("<|image_start|>", "<|image|>", "<|image_end|>", false),
        a => return Err(format!("immagini non supportate per l'architettura {}", a)),
    };
    let id = |s: &str| tok.special_id(s).ok_or_else(|| format!("token {} assente dal vocabolario", s));
    let (start, pad, end) = (id(start)?, id(pad)?, id(end)?);
    let mut p = Prompt { tokens: Vec::new(), embd: Vec::new(), pos3: if mrope { Some(Vec::new()) } else { None } };
    let mut pos = 0u32;
    for (i, piece) in pieces.iter().enumerate() {
        for t in tok.encode(piece, add_bos && i == 0) {
            p.tokens.push(t);
            p.embd.push(None);
            if let Some(v) = &mut p.pos3 {
                v.push([pos; 3]);
            }
            pos += 1;
        }
        if let Some(&(nx, ny)) = grids.get(i) {
            p.tokens.push(start);
            p.embd.push(None);
            if let Some(v) = &mut p.pos3 {
                v.push([pos; 3]);
            }
            pos += 1;
            for r in 0..ny {
                for c in 0..nx {
                    p.tokens.push(pad);
                    p.embd.push(Some((i, r * nx + c)));
                    if let Some(v) = &mut p.pos3 {
                        v.push([pos, pos + r as u32, pos + c as u32]);
                    }
                }
            }
            pos += if mrope { nx.max(ny) as u32 } else { (nx * ny) as u32 };
            p.tokens.push(end);
            p.embd.push(None);
            if let Some(v) = &mut p.pos3 {
                v.push([pos; 3]);
            }
            pos += 1;
        }
    }
    Ok(p)
}
