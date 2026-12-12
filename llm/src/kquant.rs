//! Quantizzazioni "K" di llama.cpp: Q4_K, Q5_K, Q6_K (super-blocchi da 256).
//!
//! Formati e calcoli seguono ggml (`ggml-common.h`, `ggml-quants.c`): i pesi
//! si moltiplicano per le attivazioni quantizzate in Q8_K (scala f32, valori
//! a 8 bit e somme parziali ogni 16 valori, che servono per i "minimi" e per
//! l'offset di Q6_K).

use crate::quant::f16_to_f32;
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

    pub fn quantize(&mut self, x: &[f32]) {
        for (b, blk) in x.chunks(QK_K).enumerate() {
            let (mut max, mut amax) = (0.0f32, 0.0f32);
            for &v in blk {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            let q = &mut self.q[b * QK_K..(b + 1) * QK_K];
            if amax == 0.0 {
                self.d[b] = 0.0;
                q.fill(0);
                self.bsums[b * 16..(b + 1) * 16].fill(0);
                continue;
            }
            let iscale = -127.0 / max;
            for (j, &v) in blk.iter().enumerate() {
                q[j] = nearest_int(iscale * v).min(127) as i8;
            }
            for g in 0..16 {
                self.bsums[b * 16 + g] = q[g * 16..g * 16 + 16].iter().map(|&v| v as i16).sum();
            }
            self.d[b] = 1.0 / iscale;
        }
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

fn dot_q4k_scalar(w: &[u8], y: &Q8K, nb: usize) -> f32 {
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

fn dot_q5k_scalar(w: &[u8], y: &Q8K, nb: usize) -> f32 {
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

fn dot_q6k_scalar(w: &[u8], y: &Q8K, nb: usize) -> f32 {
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

// --- AVX2 ---

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        unsafe {
            let s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            _mm_cvtss_f32(s)
        }
    }

    /// Q4_K e Q5_K: `five` aggiunge il quinto bit da `qh`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q45k(w: &[u8], y: &Q8K, nb: usize, five: bool) -> f32 {
        unsafe {
            let bytes = if five { Q5K_BYTES } else { Q4K_BYTES };
            let m4 = _mm256_set1_epi8(0x0f);
            let sixteen = _mm256_set1_epi8(16);
            let mut acc = _mm256_setzero_ps();
            let mut mins_total = 0.0f32;
            for i in 0..nb {
                let b = &w[i * bytes..(i + 1) * bytes];
                let (d, dmin) = (half(b, 0) * y.d[i], half(b, 2) * y.d[i]);
                let scales = &b[4..16];
                let (qh, qs) = if five { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
                let mut sc = [0i16; 8];
                let mut summ = 0i32;
                for s in 0..8 {
                    let (a, m) = scale_min_k4(s, scales);
                    sc[s] = a as i16;
                    summ += m as i32 * (y.bsums[i * 16 + 2 * s] as i32 + y.bsums[i * 16 + 2 * s + 1] as i32);
                }
                mins_total += dmin * summ as f32;
                let qhv = if five { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) } else { _mm256_setzero_si256() };
                let q8p = y.q.as_ptr().add(i * QK_K);
                let mut acc_i = _mm256_setzero_si256();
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
                    let q8l = _mm256_loadu_si256(q8p.add(64 * k) as *const __m256i);
                    let q8h = _mm256_loadu_si256(q8p.add(64 * k + 32) as *const __m256i);
                    let pl = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, q8l), _mm256_set1_epi16(sc[2 * k]));
                    let ph = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, q8h), _mm256_set1_epi16(sc[2 * k + 1]));
                    acc_i = _mm256_add_epi32(acc_i, _mm256_add_epi32(pl, ph));
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc);
            }
            hsum(acc) - mins_total
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q6k(w: &[u8], y: &Q8K, nb: usize) -> f32 {
        unsafe {
            let m4 = _mm256_set1_epi8(0x0f);
            let m3 = _mm256_set1_epi8(0x03);
            let mut acc = _mm256_setzero_ps();
            let mut offs_total = 0.0f32;
            for i in 0..nb {
                let b = &w[i * Q6K_BYTES..(i + 1) * Q6K_BYTES];
                let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = half(b, 208) * y.d[i];
                // Offset -32: 32 * somma(scala * somma dei q8 del gruppo).
                let mut offs = 0i32;
                for g in 0..16 {
                    offs += (sc[g] as i8) as i32 * y.bsums[i * 16 + g] as i32;
                }
                offs_total += d * (32 * offs) as f32;
                let q8p = y.q.as_ptr().add(i * QK_K);
                let mut acc_i = _mm256_setzero_si256();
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
                        let q8 = _mm256_loadu_si256(q8p.add(n * 128 + g * 32) as *const __m256i);
                        let p = _mm256_maddubs_epi16(*qg, q8);
                        let si = n * 8 + g * 2;
                        let s = _mm256_set_m128i(
                            _mm_set1_epi16((sc[si + 1] as i8) as i16),
                            _mm_set1_epi16((sc[si] as i8) as i16),
                        );
                        acc_i = _mm256_add_epi32(acc_i, _mm256_madd_epi16(p, s));
                    }
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(acc_i), acc);
            }
            hsum(acc) - offs_total
        }
    }
}

pub fn dot_q4k(simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { avx2::dot_q45k(w, y, nb, false) },
        _ => dot_q4k_scalar(w, y, nb),
    }
}

pub fn dot_q5k(simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { avx2::dot_q45k(w, y, nb, true) },
        _ => dot_q5k_scalar(w, y, nb),
    }
}

pub fn dot_q6k(simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => unsafe { avx2::dot_q6k(w, y, nb) },
        _ => dot_q6k_scalar(w, y, nb),
    }
}
