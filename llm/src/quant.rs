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

    /// La matrice in Q8_0 (blocchi GGUF da 34 byte: scala f16 = massimo / 127, valori
    /// arrotondati lontano da zero): per le GPU che non hanno programmi per il suo formato
    /// (per esempio Q5_K sulle schede AMD). Gli stessi conti della copia della GPU NVIDIA.
    pub fn to_q8_0(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rows * self.cols / 32 * 34);
        let mut row = vec![0.0f32; self.cols];
        for r in 0..self.rows {
            self.dequant_row(r, &mut row);
            for blk in row.chunks(32) {
                let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for v in blk {
                    let q = v * id;
                    out.push((if q >= 0.0 { q + 0.5 } else { q - 0.5 }) as i32 as i8 as u8);
                }
            }
        }
        out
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
        quantize_q8_0(x, &mut self.d, &mut self.q);
    }
}

/// Quantizza `x` in Q8_0 (scale in `d`, una ogni 32 valori; valori in `q`).
pub fn quantize_q8_0(x: &[f32], d: &mut [f32], q: &mut [i8]) {
    for (b, blk) in x.chunks(32).enumerate() {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let s = amax / 127.0;
        let id = if s != 0.0 { 1.0 / s } else { 0.0 };
        d[b] = f16_to_f32(f32_to_f16(s));
        for (j, v) in blk.iter().enumerate() {
            q[b * 32 + j] = round_half_away(v * id) as i8;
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

/// Una riga Q8_0 per T vettori Q8_0 (scale, valori): valore assoluto dei pesi calcolato una
/// volta per blocco. Con AVX-512 VNNI `vpdpbusd` fa in un'istruzione le due di AVX2, con le
/// stesse somme intere: risultati identici.
#[cfg(target_arch = "x86_64")]
macro_rules! dot_q8_0_body {
    ($w:expr, $xs:expr, $T:expr, $aw:ident, $sx:ident, $dot:expr) => {{
        use core::arch::x86_64::*;
        let mut acc = [_mm256_setzero_ps(); $T];
        let wp = $w.as_ptr();
        let nb = $xs[0].0.len();
        for b in 0..nb {
            let blk = wp.add(b * 34);
            let h = core::ptr::read_unaligned(blk as *const u16);
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
            let wq = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            // Prodotto di interi con segno: |w| (senza segno) per x con il segno di w.
            let $aw = _mm256_sign_epi8(wq, wq);
            for t in 0..$T {
                let (xd, xq) = $xs[t];
                let xv = _mm256_loadu_si256(xq.as_ptr().add(b * 32) as *const __m256i);
                let $sx = _mm256_sign_epi8(xv, wq);
                let p32 = $dot;
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * *xd.get_unchecked(b)), _mm256_cvtepi32_ps(p32), acc[t]);
            }
        }
        core::array::from_fn(|t| {
            let a = acc[t];
            let s = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        })
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_avx2<const T: usize>(w: &[u8], xs: &[(&[f32], &[i8]); T]) -> [f32; T] {
    unsafe {
        use core::arch::x86_64::*;
        let ones = _mm256_set1_epi16(1);
        dot_q8_0_body!(w, xs, T, aw, sx, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
unsafe fn dot_q8_0_avx512<const T: usize>(w: &[u8], xs: &[(&[f32], &[i8]); T]) -> [f32; T] {
    unsafe { dot_q8_0_body!(w, xs, T, aw, sx, _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sx)) }
}

fn dot_q8_0_n<const T: usize>(simd: Simd, w: &[u8], xs: &[(&[f32], &[i8]); T]) -> [f32; T] {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { dot_q8_0_avx2(w, xs) },
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => unsafe { dot_q8_0_avx512(w, xs) },
        _ => core::array::from_fn(|t| dot_q8_0_scalar(w, xs[t].0, xs[t].1)),
    }
}

/// Prodotto di una riga Q8_0 per un vettore Q8_0 (`xd` scale, `xq` valori).
pub fn dot_q8_0(simd: Simd, w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    dot_q8_0_n::<1>(simd, w, &[(xd, xq)])[0]
}

/// Una riga Q8_0 per più vettori (a gruppi di 4), stessi conti di `dot_q8_0`.
fn dot_q8_0_tokens(simd: Simd, w: &[u8], xs: &[(&[f32], &[i8])], out: &mut [f32]) {
    let mut t = 0;
    while t + 4 <= xs.len() {
        out[t..t + 4].copy_from_slice(&dot_q8_0_n::<4>(simd, w, &[xs[t], xs[t + 1], xs[t + 2], xs[t + 3]]));
        t += 4;
    }
    while t < xs.len() {
        out[t] = dot_q8_0(simd, w, xs[t].0, xs[t].1);
        t += 1;
    }
}

/// Autoverifica dei prodotti con le istruzioni `simd`: formati K (`kquant::self_test`) e Q8_0,
/// contro i prodotti scalari e fra un token e più token.
pub fn self_test(simd: Simd) -> Result<(), alloc::string::String> {
    kquant::self_test(simd)?;
    let (nb, n) = (16usize, 512usize);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut w = vec![0u8; nb * 34];
    for b in 0..nb {
        w[b * 34..b * 34 + 2].copy_from_slice(&f32_to_f16(0.001 + (rnd() % 1000) as f32 / 20000.0).to_le_bytes());
        for j in 0..32 {
            w[b * 34 + 2 + j] = rnd() as u8;
        }
    }
    let x: Vec<f32> = (0..5 * n).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
    let mut q = Q8Vec::new(5 * n);
    q.quantize(&x);
    let xs: Vec<(&[f32], &[i8])> = (0..5).map(|t| (&q.d[t * nb..(t + 1) * nb], &q.q[t * n..(t + 1) * n])).collect();
    let mut multi = [0.0f32; 5];
    dot_q8_0_tokens(simd, &w, &xs, &mut multi);
    for t in 0..5 {
        let r = dot_q8_0_scalar(&w, xs[t].0, xs[t].1);
        let one = dot_q8_0(simd, &w, xs[t].0, xs[t].1);
        let mag: f32 = (0..n).map(|i| (f16_to_f32(u16::from_le_bytes([w[i / 32 * 34], w[i / 32 * 34 + 1]])) * w[i / 32 * 34 + 2 + i % 32] as i8 as f32 * xs[t].0[i / 32] * xs[t].1[i] as f32).abs()).sum();
        if (one - r).abs() > 1e-5 * mag + 1e-6 {
            return Err(alloc::format!("Q8_0, token {}: {} invece di {} (scala {})", t, one, r, mag));
        }
        if multi[t].to_bits() != one.to_bits() {
            return Err(alloc::format!("Q8_0, token {}: a gruppi {} invece di {}", t, multi[t], one));
        }
    }
    Ok(())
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

/// Spazio di lavoro dei prodotti a blocchi di token (`matmul_tokens`).
pub struct BatchScratch {
    q8: Q8Vec,
    q8k: Q8K,
    rows: Vec<Vec<f32>>,
}

impl BatchScratch {
    pub fn new(max_cols: usize, tokens: usize, threads: usize) -> Self {
        BatchScratch {
            q8: Q8Vec::new(max_cols.div_ceil(32) * 32 * tokens),
            q8k: Q8K::new(max_cols.div_ceil(QK_K) * QK_K * tokens),
            rows: (0..threads).map(|_| vec![0.0; max_cols]).collect(),
        }
    }
}

/// Righe di W per gruppo nei prodotti a blocchi (i thread prendono un gruppo alla volta).
const MT_ROWS: usize = 16;

/// Y = X Wᵀ per `n` token (`x` n × cols, `y` n × rows), per la domanda sulla CPU: ogni riga
/// di W si legge dalla memoria una volta e si moltiplica per tutti i token (con un token
/// alla volta la si rileggerebbe n volte). Attivazioni quantizzate e prodotti come in
/// `matvec`: i risultati sono identici a n chiamate di `matvec`.
pub fn matmul_tokens(par: &dyn Parallel, simd: Simd, w: &Tensor, x: &[f32], n: usize, y: &mut [f32], s: &mut BatchScratch) {
    let (rows, cols) = (w.rows, w.cols);
    let nt = par.threads().max(1);
    assert!(x.len() >= n * cols && y.len() >= n * rows && s.rows.len() >= nt, "matmul_tokens: dimensioni non valide");
    let yp = SyncPtr(y.as_mut_ptr());
    let next = core::sync::atomic::AtomicUsize::new(0);
    let chunks = rows.div_ceil(MT_ROWS);
    let claim = || {
        let c = next.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        (c < chunks).then(|| (c * MT_ROWS, ((c + 1) * MT_ROWS).min(rows)))
    };
    if w.ty == GgmlType::Q8_0 || w.ty == GgmlType::IQ4NL {
        let nb = cols / 32;
        assert!(s.q8.d.len() >= n * nb, "matmul_tokens: blocco troppo grande");
        let (dp, qp) = (SyncPtr(s.q8.d.as_mut_ptr()), SyncPtr(s.q8.q.as_mut_ptr()));
        par.run(&|t| {
            let (dp, qp) = (dp, qp);
            for k in (t..n).step_by(nt) {
                let (d, q) = unsafe { (core::slice::from_raw_parts_mut(dp.0.add(k * nb), nb), core::slice::from_raw_parts_mut(qp.0.add(k * cols), cols)) };
                quantize_q8_0(&x[k * cols..(k + 1) * cols], d, q);
            }
        });
        let (xd, xq) = (&s.q8.d, &s.q8.q);
        let iq = w.ty == GgmlType::IQ4NL;
        par.run(&|_| {
            let yp = yp;
            let xs: Vec<(&[f32], &[i8])> = (0..n).map(|k| (&xd[k * nb..(k + 1) * nb], &xq[k * cols..(k + 1) * cols])).collect();
            let mut out = vec![0.0f32; n];
            while let Some((a, b)) = claim() {
                for r in a..b {
                    let row = w.row(r);
                    if iq {
                        for (k, (d, q)) in xs.iter().enumerate() {
                            out[k] = kquant::dot_iq4nl(row, d, q);
                        }
                    } else {
                        dot_q8_0_tokens(simd, row, &xs, &mut out);
                    }
                    for (k, v) in out.iter().enumerate() {
                        unsafe { *yp.0.add(k * rows + r) = *v };
                    }
                }
            }
        });
    } else if is_kquant(w.ty) && cols % QK_K == 0 {
        let nb = cols / QK_K;
        assert!(s.q8k.d.len() >= n * nb, "matmul_tokens: blocco troppo grande");
        let (dp, qp, bp) = (SyncPtr(s.q8k.d.as_mut_ptr()), SyncPtr(s.q8k.q.as_mut_ptr()), SyncPtr(s.q8k.bsums.as_mut_ptr()));
        par.run(&|t| {
            let (dp, qp, bp) = (dp, qp, bp);
            for k in (t..n).step_by(nt) {
                let (d, q, bs) = unsafe {
                    (
                        core::slice::from_raw_parts_mut(dp.0.add(k * nb), nb),
                        core::slice::from_raw_parts_mut(qp.0.add(k * cols), cols),
                        core::slice::from_raw_parts_mut(bp.0.add(k * nb * 16), nb * 16),
                    )
                };
                kquant::quantize_q8k(&x[k * cols..(k + 1) * cols], d, q, bs);
            }
        });
        let y8 = &s.q8k;
        let ty = w.ty;
        par.run(&|_| {
            let yp = yp;
            let ys: Vec<kquant::Q8KRef> = (0..n).map(|k| y8.view(k, nb)).collect();
            let mut out = vec![0.0f32; n];
            while let Some((a, b)) = claim() {
                for r in a..b {
                    kquant::dot_tokens(simd, ty, w.row(r), &ys, nb, &mut out);
                    for (k, v) in out.iter().enumerate() {
                        unsafe { *yp.0.add(k * rows + r) = *v };
                    }
                }
            }
        });
    } else {
        let bufs = SyncPtr(s.rows.as_mut_ptr());
        par.run(&|t| {
            let (yp, bufs) = (yp, bufs);
            let buf = unsafe { &mut *bufs.0.add(t) };
            while let Some((a, b)) = claim() {
                for r in a..b {
                    w.dequant_row(r, &mut buf[..cols]);
                    for k in 0..n {
                        unsafe { *yp.0.add(k * rows + r) = dot_f32(&buf[..cols], &x[k * cols..(k + 1) * cols]) };
                    }
                }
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
                        if rb == 4 && tb == 4 && cols % 8 == 0 && simd != Simd::Scalar {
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
