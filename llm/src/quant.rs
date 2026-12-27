//! Formati dei pesi e prodotti matrice-vettore.
//!
//! Per i pesi Q8_0 si segue lo schema di llama.cpp: anche il vettore di
//! ingresso viene quantizzato in blocchi Q8_0 (scala arrotondata a f16) e il
//! prodotto si fa su interi a 8 bit, con AVX2 se disponibile.

use crate::gguf::GgmlType;
use crate::kquant::{self, Q8K, QK_K};
use crate::{Parallel, Simd, SyncPtr};
use alloc::vec;
use alloc::vec::Vec;

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormale: si normalizza.
            let mut e: i32 = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> f16 con arrotondamento al pari più vicino.
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rem > half || (rem == half && r & 1 != 0) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && r & 1 != 0) {
        r += 1;
    }
    sign | r as u16
}

/// Tabella di conversione f16 -> f32 (256 KiB), costruita una volta.
static mut F16_TABLE: [f32; 65536] = [0.0; 65536];
static F16_READY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Prepara la tabella. Va chiamata da un solo thread prima dell'uso parallelo.
pub fn init_f16_table() {
    if !F16_READY.load(core::sync::atomic::Ordering::Acquire) {
        for i in 0..65536usize {
            unsafe { F16_TABLE[i] = f16_to_f32(i as u16) };
        }
        F16_READY.store(true, core::sync::atomic::Ordering::Release);
    }
}

#[inline(always)]
pub fn f16_fast(h: u16) -> f32 {
    unsafe { *(&raw const F16_TABLE as *const f32).add(h as usize) }
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Matrice di pesi: `rows` righe da `cols` valori, nel formato `ty`.
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize {
        let (bs, bb) = self.ty.block().unwrap_or((1, 4));
        self.cols / bs * bb
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        let rb = self.row_bytes();
        &self.data[r * rb..(r + 1) * rb]
    }

    /// Riga `r` convertita in f32.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        dequant(self.ty, self.row(r), out);
    }
}

pub fn supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::IQ4XS
            | GgmlType::IQ4NL
    )
}

fn is_kquant(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS)
}

pub fn dequant(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    match ty {
        GgmlType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
            }
        }
        GgmlType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
            }
        }
        GgmlType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (b, chunk) in out.chunks_mut(32).enumerate() {
                let blk = &src[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        // Formati "legacy" di ggml, blocchi da 32 valori: llama.cpp li usa anche nei
        // modelli K quando la dimensione non è multipla di 256 (Qwen2.5-0.5B: 896).
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let (bb, has_m, has_h) = match ty {
                GgmlType::Q4_0 => (18, false, false),
                GgmlType::Q4_1 => (20, true, false),
                GgmlType::Q5_0 => (22, false, true),
                _ => (24, true, true),
            };
            for (b, chunk) in out.chunks_mut(32).enumerate() {
                let blk = &src[b * bb..b * bb + bb];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = if has_m { f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) } else { 0.0 };
                let mut p = if has_m { 4 } else { 2 };
                let qh = if has_h {
                    p += 4;
                    u32::from_le_bytes([blk[p - 4], blk[p - 3], blk[p - 2], blk[p - 1]])
                } else {
                    0
                };
                let qs = &blk[p..p + 16];
                for j in 0..16 {
                    let (mut x0, mut x1) = ((qs[j] & 0x0f) as i32, (qs[j] >> 4) as i32);
                    if has_h {
                        x0 |= (((qh >> j) << 4) & 0x10) as i32;
                        x1 |= ((qh >> (j + 12)) & 0x10) as i32;
                    }
                    if has_m {
                        chunk[j] = x0 as f32 * d + m;
                        chunk[j + 16] = x1 as f32 * d + m;
                    } else {
                        let off = if has_h { 16 } else { 8 };
                        chunk[j] = (x0 - off) as f32 * d;
                        chunk[j + 16] = (x1 - off) as f32 * d;
                    }
                }
            }
        }
        GgmlType::Q4K => kquant::dequant_q4k(src, out),
        GgmlType::Q5K => kquant::dequant_q5k(src, out),
        GgmlType::Q6K => kquant::dequant_q6k(src, out),
        GgmlType::Q2K => kquant::dequant_q2k(src, out),
        GgmlType::Q3K => kquant::dequant_q3k(src, out),
        GgmlType::IQ4XS => kquant::dequant_iq4xs(src, out),
        GgmlType::IQ4NL => kquant::dequant_iq4nl(src, out),
        _ => out.fill(0.0),
    }
}

/// Vettore quantizzato Q8_0 (scale già arrotondate a f16 e riconvertite).
pub struct Q8Vec {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

impl Q8Vec {
    pub fn new(n: usize) -> Self {
        Q8Vec { d: vec![0.0; n / 32], q: vec![0; n] }
    }

    pub fn quantize(&mut self, x: &[f32]) {
        for (b, blk) in x.chunks(32).enumerate() {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            self.d[b] = f16_to_f32(f32_to_f16(d));
            for (j, v) in blk.iter().enumerate() {
                self.q[b * 32 + j] = round_half_away(v * id) as i8;
            }
        }
    }
}

/// Arrotondamento come `roundf` del C (metà lontano da zero).
fn round_half_away(v: f32) -> f32 {
    let t = v as i32 as f32; // troncamento verso zero
    let diff = v - t;
    if diff >= 0.5 {
        t + 1.0
    } else if diff <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

fn dot_q8_0_scalar(w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..xd.len() {
        let blk = &w[b * 34..b * 34 + 34];
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut s: i32 = 0;
        for j in 0..32 {
            s += (blk[2 + j] as i8) as i32 * xq[b * 32 + j] as i32;
        }
        sum += dw * xd[b] * s as f32;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_avx2(w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let wp = w.as_ptr();
        let xp = xq.as_ptr();
        for b in 0..xd.len() {
            let blk = wp.add(b * 34);
            let h = core::ptr::read_unaligned(blk as *const u16);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            let d = _mm256_set1_ps(dw * *xd.get_unchecked(b));
            let wq = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let xv = _mm256_loadu_si256(xp.add(b * 32) as *const __m256i);
            // Prodotto di interi con segno: |w| (senza segno) per x con il segno di w.
            let aw = _mm256_sign_epi8(wq, wq);
            let sx = _mm256_sign_epi8(xv, wq);
            let p16 = _mm256_maddubs_epi16(aw, sx);
            let p32 = _mm256_madd_epi16(p16, ones);
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s = _mm_add_ps(hi, lo);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}

/// Prodotto di una riga Q8_0 per un vettore Q8_0 (`xd` scale, `xq` valori).
pub fn dot_q8_0(simd: Simd, w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { dot_q8_0_avx2(w, xd, xq) },
        _ => dot_q8_0_scalar(w, xd, xq),
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // Quattro somme parziali: il compilatore le vettorizza.
    let mut s = [0.0f32; 4];
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        for k in 0..4 {
            s[k] += a[i + k] * b[i + k];
        }
        i += 4;
    }
    let mut r = s[0] + s[1] + s[2] + s[3];
    while i < n {
        r += a[i] * b[i];
        i += 1;
    }
    r
}

/// Spazio di lavoro riutilizzabile per i prodotti matrice-vettore.
pub struct Scratch {
    q8: Q8Vec,
    q8k: Q8K,
    rows: Vec<Vec<f32>>,
}

impl Scratch {
    pub fn new(max_cols: usize, threads: usize) -> Self {
        Scratch {
            q8: Q8Vec::new(max_cols.div_ceil(32) * 32),
            q8k: Q8K::new(max_cols.div_ceil(QK_K) * QK_K),
            rows: (0..threads).map(|_| vec![0.0; max_cols]).collect(),
        }
    }
}

/// y = W x, con le righe di W divise fra i thread.
pub fn matvec(par: &dyn Parallel, simd: Simd, w: &Tensor, x: &[f32], y: &mut [f32], scratch: &mut Scratch) {
    let rows = w.rows;
    let n = par.threads().max(1);
    // Le scritture sotto sono con puntatori: un tensore più grande del buffer (forme non
    // controllate) corromperebbe la memoria.
    assert!(y.len() >= rows && x.len() >= w.cols && scratch.rows.len() >= n, "matvec: dimensioni non valide");
    let per = rows.div_ceil(n);
    let yp = SyncPtr(y.as_mut_ptr());
    if w.ty == GgmlType::Q8_0 || w.ty == GgmlType::IQ4NL {
        // Attivazioni in Q8_0 (IQ4_NL come in ggml).
        let nb = w.cols / 32;
        scratch.q8.quantize(&x[..w.cols]);
        let (xd, xq) = (&scratch.q8.d[..nb], &scratch.q8.q[..nb * 32]);
        let iq = w.ty == GgmlType::IQ4NL;
        par.run(&|t| {
            let yp = yp;
            let (a, b) = (t * per, ((t + 1) * per).min(rows));
            for r in a..b {
                let v = if iq { kquant::dot_iq4nl(w.row(r), xd, xq) } else { dot_q8_0(simd, w.row(r), xd, xq) };
                unsafe { *yp.0.add(r) = v };
            }
        });
    } else if is_kquant(w.ty) && w.cols % QK_K == 0 {
        // Attivazioni in Q8_K, come llama.cpp per i formati K.
        let nb = w.cols / QK_K;
        scratch.q8k.quantize(&x[..w.cols]);
        let y8 = &scratch.q8k;
        let ty = w.ty;
        par.run(&|t| {
            let yp = yp;
            let (a, b) = (t * per, ((t + 1) * per).min(rows));
            for r in a..b {
                let v = match ty {
                    GgmlType::Q4K => kquant::dot_q4k(simd, w.row(r), y8, nb),
                    GgmlType::Q5K => kquant::dot_q5k(simd, w.row(r), y8, nb),
                    GgmlType::Q2K => kquant::dot_q2k(simd, w.row(r), y8, nb),
                    GgmlType::Q3K => kquant::dot_q3k(simd, w.row(r), y8, nb),
                    GgmlType::IQ4XS => kquant::dot_iq4xs(simd, w.row(r), y8, nb),
                    _ => kquant::dot_q6k(simd, w.row(r), y8, nb),
                };
                unsafe { *yp.0.add(r) = v };
            }
        });
    } else {
        let bufs = SyncPtr(scratch.rows.as_mut_ptr());
        par.run(&|t| {
            let (yp, bufs) = (yp, bufs);
            let (a, b) = (t * per, ((t + 1) * per).min(rows));
            let row = unsafe { &mut *bufs.0.add(t) };
            for r in a..b {
                w.dequant_row(r, &mut row[..w.cols]);
                unsafe { *yp.0.add(r) = dot_f32(&row[..w.cols], x) };
            }
        });
    }
}

/// Y = X Wᵀ per `n` vettori: `x` è n × cols (un vettore dopo l'altro), `y` n × rows. Per
/// i moduli visivi (migliaia di patch per immagine): ogni thread decodifica in f32 un
/// gruppo di righe di W (al massimo `MM_ROWS`) e lo moltiplica per tutti i vettori a
/// blocchi di `MM_TOK`, con un nucleo AVX2 da 4 righe × 4 vettori.
pub fn matmul(par: &dyn Parallel, simd: Simd, w: &Tensor, x: &[f32], n: usize, y: &mut [f32]) {
    const MM_ROWS: usize = 128;
    const MM_TOK: usize = 32;
    let (rows, cols) = (w.rows, w.cols);
    assert!(x.len() >= n * cols && y.len() >= n * rows);
    let chunks = rows.div_ceil(MM_ROWS);
    let yp = SyncPtr(y.as_mut_ptr());
    let next = core::sync::atomic::AtomicUsize::new(0);
    par.run(&|_t| {
        let yp = yp;
        let mut wf = vec![0.0f32; MM_ROWS.min(rows) * cols];
        loop {
            let ch = next.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if ch >= chunks {
                break;
            }
            let (r0, r1) = (ch * MM_ROWS, ((ch + 1) * MM_ROWS).min(rows));
            for r in r0..r1 {
                w.dequant_row(r, &mut wf[(r - r0) * cols..(r - r0 + 1) * cols]);
            }
            let mut t0 = 0;
            while t0 < n {
                let t1 = (t0 + MM_TOK).min(n);
                let mut r = r0;
                while r < r1 {
                    let rb = (r1 - r).min(4);
                    let mut t = t0;
                    while t < t1 {
                        let tb = (t1 - t).min(4);
                        let mut acc = [[0.0f32; 4]; 4];
                        let wr = |i: usize| &wf[(r - r0 + i) * cols..(r - r0 + i + 1) * cols];
                        let xr = |j: usize| &x[(t + j) * cols..(t + j + 1) * cols];
                        if rb == 4 && tb == 4 && cols % 8 == 0 && simd == Simd::Avx2 {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                mm_4x4_avx2([wr(0), wr(1), wr(2), wr(3)], [xr(0), xr(1), xr(2), xr(3)], &mut acc)
                            };
                        } else {
                            for i in 0..rb {
                                for j in 0..tb {
                                    acc[i][j] = dot_f32(wr(i), xr(j));
                                }
                            }
                        }
                        for i in 0..rb {
                            for j in 0..tb {
                                unsafe { *yp.0.add((t + j) * rows + r + i) = acc[i][j] };
                            }
                        }
                        t += tb;
                    }
                    r += rb;
                }
                t0 = t1;
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mm_4x4_avx2(w: [&[f32]; 4], x: [&[f32]; 4], out: &mut [[f32; 4]; 4]) {
    use core::arch::x86_64::*;
    unsafe {
        let cols = w[0].len();
        let mut acc = [[_mm256_setzero_ps(); 4]; 4];
        let mut k = 0;
        while k < cols {
            let wv = [
                _mm256_loadu_ps(w[0].as_ptr().add(k)),
                _mm256_loadu_ps(w[1].as_ptr().add(k)),
                _mm256_loadu_ps(w[2].as_ptr().add(k)),
                _mm256_loadu_ps(w[3].as_ptr().add(k)),
            ];
            for j in 0..4 {
                let xv = _mm256_loadu_ps(x[j].as_ptr().add(k));
                for i in 0..4 {
                    acc[i][j] = _mm256_fmadd_ps(wv[i], xv, acc[i][j]);
                }
            }
            k += 8;
        }
        for i in 0..4 {
            for j in 0..4 {
                let a = acc[i][j];
                let s = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                out[i][j] = _mm_cvtss_f32(s);
            }
        }
    }
}
