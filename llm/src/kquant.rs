//! Quantizzazioni "K" di llama.cpp: Q4_K, Q5_K, Q6_K (super-blocchi da 256).
//!
//! Formati e calcoli seguono ggml (`ggml-common.h`, `ggml-quants.c`): i pesi
//! si moltiplicano per le attivazioni quantizzate in Q8_K (scala f32, valori
//! a 8 bit e somme parziali ogni 16 valori, che servono per i "minimi" e per
//! l'offset di Q6_K).

use crate::gguf::GgmlType;
use crate::quant::{f16_to_f32, f32_to_f16};
use crate::Simd;
use alloc::vec;
use alloc::vec::Vec;

pub const QK_K: usize = 256;
pub const Q4K_BYTES: usize = 144;
pub const Q5K_BYTES: usize = 176;
pub const Q6K_BYTES: usize = 210;

/// Attivazioni quantizzate Q8_K.
pub struct Q8K {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
    pub bsums: Vec<i16>,
}

/// Vista sulle attivazioni Q8_K di un vettore: un `Q8K` può contenere più vettori uno dopo
/// l'altro (i token di un blocco), `Q8K::view` ne dà uno.
#[derive(Clone, Copy)]
pub struct Q8KRef<'a> {
    pub d: &'a [f32],
    pub q: &'a [i8],
    pub bsums: &'a [i16],
}

impl<'a> From<&'a Q8K> for Q8KRef<'a> {
    fn from(y: &'a Q8K) -> Self {
        Q8KRef { d: &y.d, q: &y.q, bsums: &y.bsums }
    }
}

/// Arrotondamento al pari più vicino, identico a `nearest_int` di ggml.
fn nearest_int(f: f32) -> i32 {
    let v = f + 12_582_912.0;
    (v.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

impl Q8K {
    pub fn new(n: usize) -> Self {
        let nb = n.div_ceil(QK_K);
        Q8K { d: vec![0.0; nb], q: vec![0; nb * QK_K], bsums: vec![0; nb * 16] }
    }

    /// Il vettore `t` di quelli da `nb` blocchi messi uno dopo l'altro.
    pub fn view(&self, t: usize, nb: usize) -> Q8KRef<'_> {
        Q8KRef { d: &self.d[t * nb..(t + 1) * nb], q: &self.q[t * nb * QK_K..(t + 1) * nb * QK_K], bsums: &self.bsums[t * nb * 16..(t + 1) * nb * 16] }
    }

    pub fn quantize(&mut self, x: &[f32]) {
        quantize_q8k(x, &mut self.d, &mut self.q, &mut self.bsums);
    }
}

/// Quantizza `x` (multiplo di 256 valori) in Q8_K: scale in `d`, valori in `q`, somme ogni
/// 16 valori in `bsums`.
pub fn quantize_q8k(x: &[f32], d: &mut [f32], qv: &mut [i8], bsums: &mut [i16]) {
    for (b, blk) in x.chunks(QK_K).enumerate() {
        let (mut max, mut amax) = (0.0f32, 0.0f32);
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        let q = &mut qv[b * QK_K..(b + 1) * QK_K];
        if amax == 0.0 {
            d[b] = 0.0;
            q.fill(0);
            bsums[b * 16..(b + 1) * 16].fill(0);
            continue;
        }
        let iscale = -127.0 / max;
        for (j, &v) in blk.iter().enumerate() {
            q[j] = nearest_int(iscale * v).min(127) as i8;
        }
        for g in 0..16 {
            bsums[b * 16 + g] = q[g * 16..g * 16 + 16].iter().map(|&v| v as i16).sum();
        }
        d[b] = 1.0 / iscale;
    }
}

/// Scala e minimo (6 bit) del sotto-blocco `j` (0..8) di Q4_K/Q5_K.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn half(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

// --- Decodifica in f32 ---

pub fn dequant_q4k(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * Q4K_BYTES..(i + 1) * Q4K_BYTES];
        let (d, dmin) = (half(b, 0), half(b, 2));
        let (scales, qs) = (&b[4..16], &b[16..144]);
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let (d1, m1) = (d * sc as f32, dmin * m as f32);
            let q = &qs[(s / 2) * 32..(s / 2) * 32 + 32];
            for l in 0..32 {
                let v = if s % 2 == 0 { q[l] & 0xf } else { q[l] >> 4 };
                y[s * 32 + l] = d1 * v as f32 - m1;
            }
        }
    }
}

pub fn dequant_q5k(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * Q5K_BYTES..(i + 1) * Q5K_BYTES];
        let (d, dmin) = (half(b, 0), half(b, 2));
        let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let (d1, m1) = (d * sc as f32, dmin * m as f32);
            let q = &qs[(s / 2) * 32..(s / 2) * 32 + 32];
            for l in 0..32 {
                let lo = if s % 2 == 0 { q[l] & 0xf } else { q[l] >> 4 };
                let hi = if qh[l] & (1 << s) != 0 { 16 } else { 0 };
                y[s * 32 + l] = d1 * (lo + hi) as f32 - m1;
            }
        }
    }
}

/// Valore (0..63, senza l'offset di 32) in posizione `p` di un blocco Q6_K.
fn q6_at(ql: &[u8], qh: &[u8], p: usize) -> u8 {
    let (n, r) = (p / 128, p % 128);
    let (g, l) = (r / 32, r % 32);
    let (ql, qh) = (&ql[n * 64..], &qh[n * 32..]);
    match g {
        0 => (ql[l] & 0xf) | ((qh[l] & 3) << 4),
        1 => (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4),
        2 => (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4),
        _ => (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4),
    }
}

pub fn dequant_q6k(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * Q6K_BYTES..(i + 1) * Q6K_BYTES];
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        let d = half(b, 208);
        for (p, v) in y.iter_mut().enumerate() {
            *v = d * (sc[p / 16] as i8) as f32 * (q6_at(ql, qh, p) as i32 - 32) as f32;
        }
    }
}

// --- Prodotti scalari di riferimento ---

fn dot_q4k_scalar(w: &[u8], y: Q8KRef, nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..nb {
        let b = &w[i * Q4K_BYTES..(i + 1) * Q4K_BYTES];
        let (d, dmin) = (half(b, 0) * y.d[i], half(b, 2) * y.d[i]);
        let (scales, qs) = (&b[4..16], &b[16..144]);
        let (mut sumi, mut summ) = (0i32, 0i32);
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let q = &qs[(s / 2) * 32..(s / 2) * 32 + 32];
            let q8 = &y.q[i * QK_K + s * 32..i * QK_K + s * 32 + 32];
            let mut acc = 0i32;
            for l in 0..32 {
                let v = if s % 2 == 0 { q[l] & 0xf } else { q[l] >> 4 };
                acc += v as i32 * q8[l] as i32;
            }
            sumi += sc as i32 * acc;
            summ += m as i32 * (y.bsums[i * 16 + 2 * s] as i32 + y.bsums[i * 16 + 2 * s + 1] as i32);
        }
        sum += d * sumi as f32 - dmin * summ as f32;
    }
    sum
}

fn dot_q5k_scalar(w: &[u8], y: Q8KRef, nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..nb {
        let b = &w[i * Q5K_BYTES..(i + 1) * Q5K_BYTES];
        let (d, dmin) = (half(b, 0) * y.d[i], half(b, 2) * y.d[i]);
        let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
        let (mut sumi, mut summ) = (0i32, 0i32);
        for s in 0..8 {
            let (sc, m) = scale_min_k4(s, scales);
            let q = &qs[(s / 2) * 32..(s / 2) * 32 + 32];
            let q8 = &y.q[i * QK_K + s * 32..i * QK_K + s * 32 + 32];
            let mut acc = 0i32;
            for l in 0..32 {
                let lo = if s % 2 == 0 { q[l] & 0xf } else { q[l] >> 4 };
                let hi = if qh[l] & (1 << s) != 0 { 16 } else { 0 };
                acc += (lo + hi) as i32 * q8[l] as i32;
            }
            sumi += sc as i32 * acc;
            summ += m as i32 * (y.bsums[i * 16 + 2 * s] as i32 + y.bsums[i * 16 + 2 * s + 1] as i32);
        }
        sum += d * sumi as f32 - dmin * summ as f32;
    }
    sum
}

fn dot_q6k_scalar(w: &[u8], y: Q8KRef, nb: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..nb {
        let b = &w[i * Q6K_BYTES..(i + 1) * Q6K_BYTES];
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        let d = half(b, 208) * y.d[i];
        let mut sumi = 0i32;
        for g in 0..16 {
            let mut acc = 0i32;
            for p in g * 16..g * 16 + 16 {
                acc += (q6_at(ql, qh, p) as i32 - 32) * y.q[i * QK_K + p] as i32;
            }
            sumi += (sc[g] as i8) as i32 * acc;
        }
        sum += d * sumi as f32;
    }
    sum
}

// --- AVX2 e AVX-512 ---
//
// Ogni prodotto lavora su T token insieme: i pesi di un blocco si decodificano una volta e si
// moltiplicano per tutti (domanda a blocchi). Con T = 1 è il prodotto della generazione, con
// gli stessi conti per ogni token: a blocchi e un token alla volta i risultati coincidono.

/// Scale e minimi a 6 bit di Q4_K/Q5_K spacchettati tutti insieme (come ggml): i byte 0..8
/// sono le scale dei sotto-blocchi, 8..16 i minimi.
#[inline(always)]
fn scales_mins_k4(q: &[u8]) -> [u32; 4] {
    const KM1: u32 = 0x3f3f_3f3f;
    const KM2: u32 = 0x0f0f_0f0f;
    const KM3: u32 = 0x0303_0303;
    let r = |k: usize| u32::from_le_bytes([q[4 * k], q[4 * k + 1], q[4 * k + 2], q[4 * k + 3]]);
    let (u0, u1, u2) = (r(0), r(1), r(2));
    [u0 & KM1, (u2 & KM2) | (((u0 >> 6) & KM3) << 4), u1 & KM1, ((u2 >> 4) & KM2) | (((u1 >> 6) & KM3) << 4)]
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline(always)]
    pub unsafe fn hsum(v: __m256) -> f32 {
        unsafe {
            let s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        }
    }

    /// f16 → f32 con F16C (conversione esatta, come `f16_to_f32`).
    #[inline(always)]
    pub unsafe fn h2f(b: &[u8], off: usize) -> f32 {
        unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([b[off], b[off + 1]]) as i32))) }
    }

    /// Scale (corsie 0..8) e minimi (8..16) a 8 bit, e i minimi raddoppiati a 16 bit
    /// [m0, m0, m1, m1, ...] da moltiplicare per le somme dei q8 ogni 16 valori.
    #[inline(always)]
    pub unsafe fn sm_vectors(u: [u32; 4]) -> (__m128i, __m256i) {
        unsafe {
            let v = _mm_set_epi32(u[3] as i32, u[2] as i32, u[1] as i32, u[0] as i32);
            let idx = _mm_set_epi8(15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8);
            (v, _mm256_cvtepu8_epi16(_mm_shuffle_epi8(v, idx)))
        }
    }

    /// Q4_K e Q5_K: `five` aggiunge il quinto bit da `qh`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q45k<const T: usize>(w: &[u8], ys: &[Q8KRef; T], nb: usize, five: bool) -> [f32; T] {
        unsafe {
            let bytes = if five { Q5K_BYTES } else { Q4K_BYTES };
            let m4 = _mm256_set1_epi8(0x0f);
            let sixteen = _mm256_set1_epi8(16);
            let mut acc = [_mm256_setzero_ps(); T];
            let mut accm = [_mm256_setzero_ps(); T];
            for i in 0..nb {
                let b = &w[i * bytes..(i + 1) * bytes];
                let (d, dmin) = (h2f(b, 0), h2f(b, 2));
                let u = scales_mins_k4(&b[4..16]);
                let sc: [u8; 16] = core::mem::transmute(u);
                let (_, mexp) = sm_vectors(u);
                let (qh, qs) = if five { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
                for t in 0..T {
                    let bs = _mm256_loadu_si256(ys[t].bsums.as_ptr().add(i * 16) as *const __m256i);
                    accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * ys[t].d[i]), _mm256_cvtepi32_ps(_mm256_madd_epi16(bs, mexp)), accm[t]);
                }
                let qhv = if five { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) } else { _mm256_setzero_si256() };
                let mut acc_i = [_mm256_setzero_si256(); T];
                for k in 0..4 {
                    let q4 = _mm256_loadu_si256(qs.as_ptr().add(32 * k) as *const __m256i);
                    let mut lo = _mm256_and_si256(q4, m4);
                    let mut hi = _mm256_and_si256(_mm256_srli_epi16(q4, 4), m4);
                    if five {
                        let bl = _mm256_set1_epi8((1u8 << (2 * k)) as i8);
                        let bh = _mm256_set1_epi8((1u8 << (2 * k + 1)) as i8);
                        let sl = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, bl), bl);
                        let sh = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, bh), bh);
                        lo = _mm256_or_si256(lo, _mm256_and_si256(sl, sixteen));
                        hi = _mm256_or_si256(hi, _mm256_and_si256(sh, sixteen));
                    }
                    let (sl, sh) = (_mm256_set1_epi16(sc[2 * k] as i16), _mm256_set1_epi16(sc[2 * k + 1] as i16));
                    for t in 0..T {
                        let q8p = ys[t].q.as_ptr().add(i * QK_K);
                        let q8l = _mm256_loadu_si256(q8p.add(64 * k) as *const __m256i);
                        let q8h = _mm256_loadu_si256(q8p.add(64 * k + 32) as *const __m256i);
                        let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, q8l), sl);
                        let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, q8h), sh);
                        acc_i[t] = _mm256_add_epi32(acc_i[t], _mm256_add_epi32(pl, ph));
                    }
                }
                for t in 0..T {
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * ys[t].d[i]), _mm256_cvtepi32_ps(acc_i[t]), acc[t]);
                }
            }
            core::array::from_fn(|t| hsum(acc[t]) - hsum(accm[t]))
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q6k<const T: usize>(w: &[u8], ys: &[Q8KRef; T], nb: usize) -> [f32; T] {
        unsafe {
            let m4 = _mm256_set1_epi8(0x0f);
            let m3 = _mm256_set1_epi8(0x03);
            let mut acc = [_mm256_setzero_ps(); T];
            let mut acco = [_mm256_setzero_ps(); T];
            for i in 0..nb {
                let b = &w[i * Q6K_BYTES..(i + 1) * Q6K_BYTES];
                let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = h2f(b, 208);
                // Offset -32: 32 * somma(scala * somma dei q8 del gruppo).
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i));
                for t in 0..T {
                    let bs = _mm256_loadu_si256(ys[t].bsums.as_ptr().add(i * 16) as *const __m256i);
                    acco[t] = _mm256_fmadd_ps(_mm256_set1_ps(32.0 * d * ys[t].d[i]), _mm256_cvtepi32_ps(_mm256_madd_epi16(bs, sc16)), acco[t]);
                }
                let mut acc_i = [_mm256_setzero_si256(); T];
                for n in 0..2 {
                    let ql0 = _mm256_loadu_si256(ql.as_ptr().add(64 * n) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(ql.as_ptr().add(64 * n + 32) as *const __m256i);
                    let qhv = _mm256_loadu_si256(qh.as_ptr().add(32 * n) as *const __m256i);
                    let q = [
                        _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m3), 4)),
                        _mm256_or_si256(
                            _mm256_and_si256(ql1, m4),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m3), 4),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m3), 4),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m3), 4),
                        ),
                    ];
                    for (g, qg) in q.iter().enumerate() {
                        let si = n * 8 + g * 2;
                        let s = _mm256_set_m128i(_mm_set1_epi16((sc[si + 1] as i8) as i16), _mm_set1_epi16((sc[si] as i8) as i16));
                        for t in 0..T {
                            let q8 = _mm256_loadu_si256(ys[t].q.as_ptr().add(i * QK_K + n * 128 + g * 32) as *const __m256i);
                            acc_i[t] = _mm256_add_epi32(acc_i[t], _mm256_madd_epi16(_mm256_maddubs_epi16(*qg, q8), s));
                        }
                    }
                }
                for t in 0..T {
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * ys[t].d[i]), _mm256_cvtepi32_ps(acc_i[t]), acc[t]);
                }
            }
            core::array::from_fn(|t| hsum(acc[t]) - hsum(acco[t]))
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::avx2::{h2f, hsum, sm_vectors};
    use super::*;
    use core::arch::x86_64::*;

    /// Due metà da 256 bit in un registro da 512.
    #[inline(always)]
    unsafe fn pair(lo: __m256i, hi: __m256i) -> __m512i {
        unsafe { _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1) }
    }

    /// Indici per `vpermw`: corsie 0..16 dalla corsia `a`, 16..32 dalla corsia `b`.
    #[inline(always)]
    unsafe fn idx2(a: i16, b: i16) -> __m512i {
        unsafe { pair(_mm256_set1_epi16(a), _mm256_set1_epi16(b)) }
    }

    /// Q4_K e Q5_K: un registro tiene i due sotto-blocchi da 32 di 32 byte di pesi (nibble
    /// bassi nella metà bassa, alti nella metà alta), che vanno con 64 byte consecutivi di Q8_K;
    /// `vpdpwssd` applica le due scale e somma in un colpo.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
    pub unsafe fn dot_q45k<const T: usize>(w: &[u8], ys: &[Q8KRef; T], nb: usize, five: bool) -> [f32; T] {
        unsafe {
            let bytes = if five { Q5K_BYTES } else { Q4K_BYTES };
            let m4 = _mm512_set1_epi8(0x0f);
            let sixteen = _mm512_set1_epi8(16);
            // Spostamento a destra di 0 bit nella metà bassa, di 4 in quella alta.
            let sh = pair(_mm256_setzero_si256(), _mm256_set1_epi16(4));
            let sidx = [idx2(0, 1), idx2(2, 3), idx2(4, 5), idx2(6, 7)];
            let bits: [__m512i; 4] =
                core::array::from_fn(|k| pair(_mm256_set1_epi8((1u8 << (2 * k)) as i8), _mm256_set1_epi8((1u8 << (2 * k + 1)) as i8)));
            let mut acc = [_mm512_setzero_ps(); T];
            let mut accm = [_mm256_setzero_ps(); T];
            for i in 0..nb {
                let b = &w[i * bytes..(i + 1) * bytes];
                let (d, dmin) = (h2f(b, 0), h2f(b, 2));
                let (v, mexp) = sm_vectors(scales_mins_k4(&b[4..16]));
                let scz = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(v));
                let (qh, qs) = if five { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
                for t in 0..T {
                    let bs = _mm256_loadu_si256(ys[t].bsums.as_ptr().add(i * 16) as *const __m256i);
                    accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * ys[t].d[i]), _mm256_cvtepi32_ps(_mm256_madd_epi16(bs, mexp)), accm[t]);
                }
                let qhb = if five { _mm512_broadcast_i64x4(_mm256_loadu_si256(qh.as_ptr() as *const __m256i)) } else { _mm512_setzero_si512() };
                let mut acc_i = [_mm512_setzero_si512(); T];
                for k in 0..4 {
                    let q4 = _mm512_broadcast_i64x4(_mm256_loadu_si256(qs.as_ptr().add(32 * k) as *const __m256i));
                    let mut wv = _mm512_and_si512(_mm512_srlv_epi16(q4, sh), m4);
                    if five {
                        wv = _mm512_mask_add_epi8(wv, _mm512_test_epi8_mask(qhb, bits[k]), wv, sixteen);
                    }
                    let s = _mm512_permutexvar_epi16(sidx[k], scz);
                    for t in 0..T {
                        let q8 = _mm512_loadu_si512(ys[t].q.as_ptr().add(i * QK_K + 64 * k) as *const __m512i);
                        acc_i[t] = _mm512_dpwssd_epi32(acc_i[t], _mm512_maddubs_epi16(wv, q8), s);
                    }
                }
                for t in 0..T {
                    acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(d * ys[t].d[i]), _mm512_cvtepi32_ps(acc_i[t]), acc[t]);
                }
            }
            core::array::from_fn(|t| _mm512_reduce_add_ps(acc[t]) - hsum(accm[t]))
        }
    }

    /// Q6_K: due gruppi da 32 valori per registro (64 byte consecutivi di Q8_K), quattro scale
    /// da 16 valori per registro.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")]
    pub unsafe fn dot_q6k<const T: usize>(w: &[u8], ys: &[Q8KRef; T], nb: usize) -> [f32; T] {
        unsafe {
            let m4 = _mm512_set1_epi8(0x0f);
            let m3 = _mm512_set1_epi8(0x03);
            let sh01 = pair(_mm256_setzero_si256(), _mm256_set1_epi16(2));
            let sh23 = pair(_mm256_set1_epi16(4), _mm256_set1_epi16(6));
            // Corsie a 16 bit: 8 per scala (16 byte di pesi).
            let idx: [__m512i; 4] = core::array::from_fn(|j| {
                let mut v = [0i16; 32];
                for (l, x) in v.iter_mut().enumerate() {
                    *x = (4 * j + l / 8) as i16;
                }
                _mm512_loadu_si512(v.as_ptr() as *const __m512i)
            });
            let mut acc = [_mm512_setzero_ps(); T];
            let mut acco = [_mm256_setzero_ps(); T];
            for i in 0..nb {
                let b = &w[i * Q6K_BYTES..(i + 1) * Q6K_BYTES];
                let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = h2f(b, 208);
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i));
                for t in 0..T {
                    let bs = _mm256_loadu_si256(ys[t].bsums.as_ptr().add(i * 16) as *const __m256i);
                    acco[t] = _mm256_fmadd_ps(_mm256_set1_ps(32.0 * d * ys[t].d[i]), _mm256_cvtepi32_ps(_mm256_madd_epi16(bs, sc16)), acco[t]);
                }
                let scz = _mm512_castsi256_si512(sc16);
                let mut acc_i = [_mm512_setzero_si512(); T];
                for n in 0..2 {
                    let l = pair(
                        _mm256_loadu_si256(ql.as_ptr().add(64 * n) as *const __m256i),
                        _mm256_loadu_si256(ql.as_ptr().add(64 * n + 32) as *const __m256i),
                    );
                    let h = _mm512_broadcast_i64x4(_mm256_loadu_si256(qh.as_ptr().add(32 * n) as *const __m256i));
                    let w01 = _mm512_or_si512(_mm512_and_si512(l, m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(h, sh01), m3), 4));
                    let w23 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16(l, 4), m4),
                        _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(h, sh23), m3), 4),
                    );
                    for (j, wv) in [w01, w23].iter().enumerate() {
                        let s = _mm512_permutexvar_epi16(idx[2 * n + j], scz);
                        for t in 0..T {
                            let q8 = _mm512_loadu_si512(ys[t].q.as_ptr().add(i * QK_K + n * 128 + j * 64) as *const __m512i);
                            acc_i[t] = _mm512_dpwssd_epi32(acc_i[t], _mm512_maddubs_epi16(*wv, q8), s);
                        }
                    }
                }
                for t in 0..T {
                    acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(d * ys[t].d[i]), _mm512_cvtepi32_ps(acc_i[t]), acc[t]);
                }
            }
            core::array::from_fn(|t| _mm512_reduce_add_ps(acc[t]) - hsum(acco[t]))
        }
    }
}

/// Prodotti di una riga Q4_K/Q5_K/Q6_K per T token, con le istruzioni scelte.
fn dot_k<const T: usize>(simd: Simd, ty: GgmlType, w: &[u8], ys: &[Q8KRef; T], nb: usize) -> [f32; T] {
    match (simd, ty) {
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx512, GgmlType::Q4K) => unsafe { avx512::dot_q45k(w, ys, nb, false) },
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx512, GgmlType::Q5K) => unsafe { avx512::dot_q45k(w, ys, nb, true) },
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx512, GgmlType::Q6K) => unsafe { avx512::dot_q6k(w, ys, nb) },
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx2, GgmlType::Q4K) => unsafe { avx2::dot_q45k(w, ys, nb, false) },
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx2, GgmlType::Q5K) => unsafe { avx2::dot_q45k(w, ys, nb, true) },
        #[cfg(target_arch = "x86_64")]
        (Simd::Avx2, GgmlType::Q6K) => unsafe { avx2::dot_q6k(w, ys, nb) },
        (_, GgmlType::Q4K) => core::array::from_fn(|t| dot_q4k_scalar(w, ys[t], nb)),
        (_, GgmlType::Q5K) => core::array::from_fn(|t| dot_q5k_scalar(w, ys[t], nb)),
        (_, GgmlType::Q6K) => core::array::from_fn(|t| dot_q6k_scalar(w, ys[t], nb)),
        (_, GgmlType::Q2K) => core::array::from_fn(|t| dot_q2k(simd, w, ys[t], nb)),
        (_, GgmlType::Q3K) => core::array::from_fn(|t| dot_q3k(simd, w, ys[t], nb)),
        _ => core::array::from_fn(|t| dot_iq4xs(simd, w, ys[t], nb)),
    }
}

/// Prodotti di una riga (formato K `ty`) per più token: `out[t]` = riga · `ys[t]`. A gruppi di
/// 4 token (pesi decodificati una volta per gruppo); ogni token ha gli stessi conti di
/// `dot_q4k` & co., quindi gli stessi risultati.
pub fn dot_tokens(simd: Simd, ty: GgmlType, w: &[u8], ys: &[Q8KRef], nb: usize, out: &mut [f32]) {
    let mut t = 0;
    while t + 4 <= ys.len() {
        out[t..t + 4].copy_from_slice(&dot_k::<4>(simd, ty, w, &[ys[t], ys[t + 1], ys[t + 2], ys[t + 3]], nb));
        t += 4;
    }
    while t < ys.len() {
        out[t] = dot_k::<1>(simd, ty, w, &[ys[t]], nb)[0];
        t += 1;
    }
}

pub fn dot_q4k<'a>(simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    dot_k::<1>(simd, GgmlType::Q4K, w, &[y.into()], nb)[0]
}

pub fn dot_q5k<'a>(simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    dot_k::<1>(simd, GgmlType::Q5K, w, &[y.into()], nb)[0]
}

pub fn dot_q6k<'a>(simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    dot_k::<1>(simd, GgmlType::Q6K, w, &[y.into()], nb)[0]
}

// --- Q2_K, Q3_K, IQ4_XS, IQ4_NL (riferimento: ggml-quants.c e ggml-cpu/quants.c) ---

pub const Q2K_BYTES: usize = 84;
pub const Q3K_BYTES: usize = 110;
pub const IQ4XS_BYTES: usize = 136;
pub const IQ4NL_BYTES: usize = 18;

/// I 16 valori non lineari di IQ4_NL e IQ4_XS (`kvalues_iq4nl` di ggml).
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Q2_K (84 byte): scale e minimi a 4 bit per 16 valori (16 byte), valori a 2 bit (64 byte),
/// d e dmin in f16.
pub fn dequant_q2k(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * Q2K_BYTES..(i + 1) * Q2K_BYTES];
        let (sc, qs, d, dmin) = (&b[0..16], &b[16..80], half(b, 80), half(b, 82));
        let mut o = 0;
        let mut is = 0;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for half_ in 0..2 {
                    let s = sc[is];
                    is += 1;
                    let (dl, ml) = (d * (s & 0xf) as f32, dmin * (s >> 4) as f32);
                    for l in 0..16 {
                        y[o] = dl * ((q[l + 16 * half_] >> shift) & 3) as f32 - ml;
                        o += 1;
                    }
                }
            }
        }
    }
}

/// Scale a 6 bit di Q3_K (12 byte -> 16 valori con segno, già meno 32).
fn q3k_scales(sc: &[u8]) -> [i8; 16] {
    let w = |k: usize| u32::from_le_bytes([sc[4 * k], sc[4 * k + 1], sc[4 * k + 2], sc[4 * k + 3]]);
    let (a0, a1, tmp) = (w(0), w(1), w(2));
    let (m1, m2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let aux = [
        (a0 & m2) | ((tmp & m1) << 4),
        (a1 & m2) | (((tmp >> 2) & m1) << 4),
        ((a0 >> 4) & m2) | (((tmp >> 4) & m1) << 4),
        ((a1 >> 4) & m2) | (((tmp >> 6) & m1) << 4),
    ];
    let mut out = [0i8; 16];
    for (k, v) in aux.iter().enumerate() {
        for (j, byte) in v.to_le_bytes().iter().enumerate() {
            out[4 * k + j] = (*byte as i8) - 32;
        }
    }
    out
}

/// Valori di Q3_K (2 bit bassi + bit alto in hmask, meno 4 se il bit alto manca), nell'ordine.
fn q3k_values(b: &[u8]) -> [i8; QK_K] {
    let (hm, qs) = (&b[0..32], &b[32..96]);
    let mut a = [0i8; QK_K];
    let mut m = 1u8;
    let mut o = 0;
    for n in 0..2 {
        let q = &qs[n * 32..n * 32 + 32];
        for j in 0..4 {
            for l in 0..32 {
                a[o + l] = ((q[l] >> (2 * j)) & 3) as i8 - if hm[l] & m != 0 { 0 } else { 4 };
            }
            o += 32;
            m <<= 1;
        }
    }
    a
}

/// Q3_K (110 byte): bit alti (32 byte), 2 bit bassi (64 byte), scale a 6 bit (12 byte), d.
pub fn dequant_q3k(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * Q3K_BYTES..(i + 1) * Q3K_BYTES];
        let (sc, a, d) = (q3k_scales(&b[96..108]), q3k_values(b), half(b, 108));
        for (k, v) in y.iter_mut().enumerate() {
            *v = d * sc[k / 16] as f32 * a[k] as f32;
        }
    }
}

/// IQ4_XS (136 byte): d, scale a 6 bit per 32 valori (2 bit alti in un u16, 4 bassi in 4
/// byte), 256 indici a 4 bit nella tabella KVALUES_IQ4NL.
fn iq4xs_scale(b: &[u8], ib: usize) -> i32 {
    let h = u16::from_le_bytes([b[2], b[3]]) as i32;
    (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i32 | (((h >> (2 * ib)) & 3) << 4)) - 32
}

pub fn dequant_iq4xs(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(QK_K).enumerate() {
        let b = &src[i * IQ4XS_BYTES..(i + 1) * IQ4XS_BYTES];
        let d = half(b, 0);
        for ib in 0..8 {
            let dl = d * iq4xs_scale(b, ib) as f32;
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            for j in 0..16 {
                y[32 * ib + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as f32;
                y[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
    }
}

/// IQ4_NL (18 byte per 32 valori): d, 32 indici a 4 bit.
pub fn dequant_iq4nl(src: &[u8], out: &mut [f32]) {
    for (i, y) in out.chunks_mut(32).enumerate() {
        let b = &src[i * IQ4NL_BYTES..(i + 1) * IQ4NL_BYTES];
        let d = half(b, 0);
        for j in 0..16 {
            y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
            y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}

/// Prodotto Q2_K · Q8_K (come ggml_vec_dot_q2_K_q8_K).
pub fn dot_q2k<'a>(_simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    let y = y.into();
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let b = &w[i * Q2K_BYTES..(i + 1) * Q2K_BYTES];
        let (sc, qs) = (&b[0..16], &b[16..80]);
        let summs: i32 = (0..16).map(|j| y.bsums[i * 16 + j] as i32 * (sc[j] >> 4) as i32).sum();
        let (dall, dmin) = (y.d[i] * half(b, 80), y.d[i] * half(b, 82));
        let q8 = &y.q[i * QK_K..(i + 1) * QK_K];
        let (mut isum, mut is, mut o) = (0i32, 0usize, 0usize);
        for n in 0..2 {
            let q2 = &qs[n * 32..n * 32 + 32];
            for j in 0..4 {
                let shift = 2 * j;
                for half_ in 0..2 {
                    let d = (sc[is] & 0xf) as i32;
                    is += 1;
                    let mut s = 0i32;
                    for l in 0..16 {
                        s += q8[o + 16 * half_ + l] as i32 * ((q2[16 * half_ + l] >> shift) & 3) as i32;
                    }
                    isum += d * s;
                }
                o += 32;
            }
        }
        sumf += dall * isum as f32 - dmin * summs as f32;
    }
    sumf
}

/// Prodotto Q3_K · Q8_K (come ggml_vec_dot_q3_K_q8_K).
pub fn dot_q3k<'a>(_simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    let y = y.into();
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let b = &w[i * Q3K_BYTES..(i + 1) * Q3K_BYTES];
        let (sc, a) = (q3k_scales(&b[96..108]), q3k_values(b));
        let q8 = &y.q[i * QK_K..(i + 1) * QK_K];
        let mut isum = 0i32;
        for j in 0..16 {
            let s: i32 = (0..16).map(|l| q8[16 * j + l] as i32 * a[16 * j + l] as i32).sum();
            isum += sc[j] as i32 * s;
        }
        sumf += half(b, 108) * y.d[i] * isum as f32;
    }
    sumf
}

/// Prodotto IQ4_XS · Q8_K (come ggml_vec_dot_iq4_xs_q8_K).
pub fn dot_iq4xs<'a>(_simd: Simd, w: &[u8], y: impl Into<Q8KRef<'a>>, nb: usize) -> f32 {
    let y = y.into();
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let b = &w[i * IQ4XS_BYTES..(i + 1) * IQ4XS_BYTES];
        let d4d8 = half(b, 0) * y.d[i];
        let q8 = &y.q[i * QK_K..(i + 1) * QK_K];
        for ib in 0..8 {
            let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
            let mut s = 0i32;
            for j in 0..16 {
                s += q8[32 * ib + j] as i32 * KVALUES_IQ4NL[(qs[j] & 0xf) as usize] as i32;
                s += q8[32 * ib + j + 16] as i32 * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
            }
            sumf += d4d8 * iq4xs_scale(b, ib) as f32 * s as f32;
        }
    }
    sumf
}

/// Prodotto IQ4_NL · Q8_0 (come ggml_vec_dot_iq4_nl_q8_0): `xd` scale per 32 valori.
pub fn dot_iq4nl(w: &[u8], xd: &[f32], xq: &[i8]) -> f32 {
    let mut sumf = 0.0f32;
    for (ib, &dx) in xd.iter().enumerate() {
        let b = &w[ib * IQ4NL_BYTES..(ib + 1) * IQ4NL_BYTES];
        let q8 = &xq[32 * ib..32 * ib + 32];
        let mut s = 0i32;
        for j in 0..16 {
            s += q8[j] as i32 * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as i32;
            s += q8[j + 16] as i32 * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as i32;
        }
        sumf += dx * half(b, 0) * s as f32;
    }
    sumf
}

/// Autoverifica dei prodotti con le istruzioni `simd` (Q4_K, Q5_K, Q6_K): dati pseudocasuali,
/// 13 token (tre gruppi da 4 e uno da solo). Ogni prodotto deve valere quello scalare a meno
/// degli arrotondamenti (somme in ordine diverso) e i prodotti a più token devono dare gli
/// stessi bit di quelli a un token. All'avvio, prima di usare istruzioni nuove.
pub fn self_test(simd: Simd) -> Result<(), alloc::string::String> {
    use alloc::format;
    let nb = 4;
    let n = nb * QK_K;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    const NT: usize = 13;
    let x: Vec<f32> = (0..NT * n).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
    let mut y = Q8K::new(NT * n);
    y.quantize(&x);
    let ys: Vec<Q8KRef> = (0..NT).map(|t| y.view(t, nb)).collect();
    for (ty, bytes, halfs) in [(GgmlType::Q4K, Q4K_BYTES, &[0usize, 2][..]), (GgmlType::Q5K, Q5K_BYTES, &[0, 2][..]), (GgmlType::Q6K, Q6K_BYTES, &[208][..])] {
        let mut w: Vec<u8> = (0..nb * bytes).map(|_| rnd() as u8).collect();
        for b in 0..nb {
            for &o in halfs {
                let h = f32_to_f16(0.001 + (rnd() % 1000) as f32 / 20000.0).to_le_bytes();
                w[b * bytes + o..b * bytes + o + 2].copy_from_slice(&h);
            }
        }
        let mut wf = vec![0.0f32; n];
        match ty {
            GgmlType::Q4K => dequant_q4k(&w, &mut wf),
            GgmlType::Q5K => dequant_q5k(&w, &mut wf),
            _ => dequant_q6k(&w, &mut wf),
        }
        let mut multi = [0.0f32; NT];
        dot_tokens(simd, ty, &w, &ys, nb, &mut multi);
        for t in 0..NT {
            let r = dot_k::<1>(Simd::Scalar, ty, &w, &[ys[t]], nb)[0];
            let one = dot_k::<1>(simd, ty, &w, &[ys[t]], nb)[0];
            // Somma dei valori assoluti dei termini: misura dell'arrotondamento atteso.
            let mag: f32 = (0..n).map(|i| (wf[i] * y.d[t * nb + i / QK_K] * y.q[t * n + i] as f32).abs()).sum();
            if (one - r).abs() > 1e-5 * mag + 1e-6 {
                return Err(format!("{:?}, token {}: {} invece di {} (scala {})", ty, t, one, r, mag));
            }
            if multi[t].to_bits() != one.to_bits() {
                return Err(format!("{:?}, token {}: a gruppi {} invece di {}", ty, t, multi[t], one));
            }
        }
    }
    Ok(())
}
