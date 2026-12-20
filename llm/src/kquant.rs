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
pub fn dot_q2k(_simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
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
pub fn dot_q3k(_simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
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
pub fn dot_iq4xs(_simd: Simd, w: &[u8], y: &Q8K, nb: usize) -> f32 {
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
