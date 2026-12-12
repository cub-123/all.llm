//! Primitive di calcolo vettoriale con scelta a runtime del livello SIMD.
//!
//! Il kernel è compilato per x86-64 di base (SSE2), così parte su qualsiasi
//! PC a 64 bit; le versioni AVX2 e AVX-512 si usano solo se la CPU le ha.
//! Questo è il seme dei kernel di inferenza su CPU della fase 1.

use crate::arch::cpu::{self, CpuInfo};
use core::arch::x86_64::*;
use core::hint::black_box;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Sse2,
    Avx2,
    Avx512,
}

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Sse2 => "SSE2",
            Level::Avx2 => "AVX2+FMA",
            Level::Avx512 => "AVX-512",
        }
    }
}

pub fn best_level(cpu: &CpuInfo) -> Level {
    if cpu.avx512_enabled && cpu.features.avx512f {
        Level::Avx512
    } else if cpu.avx_enabled && cpu.features.avx2 && cpu.features.fma {
        Level::Avx2
    } else {
        Level::Sse2
    }
}

pub fn dot(level: Level, a: &[f32], b: &[f32]) -> f32 {
    match level {
        Level::Sse2 => dot_sse2(a, b),
        Level::Avx2 => unsafe { dot_avx2(a, b) },
        Level::Avx512 => unsafe { dot_avx512(a, b) },
    }
}

fn dot_sse2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0;
    unsafe {
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut acc2 = _mm_setzero_ps();
        let mut acc3 = _mm_setzero_ps();
        while i + 16 <= n {
            let pa = a.as_ptr().add(i);
            let pb = b.as_ptr().add(i);
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(pa), _mm_loadu_ps(pb)));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(pa.add(4)), _mm_loadu_ps(pb.add(4))));
            acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_loadu_ps(pa.add(8)), _mm_loadu_ps(pb.add(8))));
            acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_loadu_ps(pa.add(12)), _mm_loadu_ps(pb.add(12))));
            i += 16;
        }
        let s = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
        let mut t = [0f32; 4];
        _mm_storeu_ps(t.as_mut_ptr(), s);
        let mut r = t[0] + t[1] + t[2] + t[3];
        while i < n {
            r += a[i] * b[i];
            i += 1;
        }
        r
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0;
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        while i + 32 <= n {
            let pa = a.as_ptr().add(i);
            let pb = b.as_ptr().add(i);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(8)), _mm256_loadu_ps(pb.add(8)), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(16)), _mm256_loadu_ps(pb.add(16)), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(24)), _mm256_loadu_ps(pb.add(24)), acc3);
            i += 32;
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), s);
        let mut r = t.iter().sum::<f32>();
        while i < n {
            r += a[i] * b[i];
            i += 1;
        }
        r
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0;
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        while i + 32 <= n {
            let pa = a.as_ptr().add(i);
            let pb = b.as_ptr().add(i);
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(pa), _mm512_loadu_ps(pb), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(pa.add(16)), _mm512_loadu_ps(pb.add(16)), acc1);
            i += 32;
        }
        let mut r = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            r += a[i] * b[i];
            i += 1;
        }
        r
    }
}

pub struct BenchResult {
    pub level: Level,
    pub gflops: f64,
    pub value: f32,
}

/// Misura i GFLOPS di un prodotto scalare su un core (dati in cache L1).
pub fn bench(level: Level) -> BenchResult {
    const N: usize = 2048;
    let mut a = [0f32; N];
    let mut b = [0f32; N];
    for i in 0..N {
        a[i] = ((i % 17) as f32 - 8.0) * 0.125;
        b[i] = ((i % 13) as f32 - 6.0) * 0.25;
    }
    // Riscaldamento, poi stima delle ripetizioni per circa 50 ms.
    let mut value = 0.0;
    for _ in 0..100 {
        value = dot(level, black_box(&a), black_box(&b));
    }
    let t0 = cpu::rdtsc();
    for _ in 0..1000 {
        black_box(dot(level, black_box(&a), black_box(&b)));
    }
    let per_1000 = (cpu::rdtsc() - t0).max(1);
    let iters = ((cpu::tsc_hz() / 20) / per_1000).clamp(1, 10_000) * 1000;
    let t0 = cpu::rdtsc();
    for _ in 0..iters {
        black_box(dot(level, black_box(&a), black_box(&b)));
    }
    let secs = (cpu::rdtsc() - t0) as f64 / cpu::tsc_hz().max(1) as f64;
    let gflops = (2.0 * N as f64 * iters as f64) / secs / 1e9;
    BenchResult { level, gflops, value }
}

/// Valore atteso del prodotto scalare di prova, calcolato in modo semplice.
pub fn reference_value() -> f32 {
    const N: usize = 2048;
    let mut r = 0f64;
    for i in 0..N {
        let a = ((i % 17) as f64 - 8.0) * 0.125;
        let b = ((i % 13) as f64 - 6.0) * 0.25;
        r += a * b;
    }
    r as f32
}

// --- Lettura della memoria (misura della banda) ---

/// Legge `len` byte da `p` (allineato a 32) il più velocemente possibile.
/// Restituisce una somma per impedire al compilatore di eliminare le letture.
pub fn read_memory(level: Level, p: *const u8, len: usize) -> u64 {
    match level {
        Level::Sse2 => unsafe { read_sse2(p, len) },
        Level::Avx2 | Level::Avx512 => unsafe { read_avx2(p, len) },
    }
}

unsafe fn read_sse2(p: *const u8, len: usize) -> u64 {
    unsafe {
        let mut a = _mm_setzero_si128();
        let mut b = _mm_setzero_si128();
        let mut i = 0;
        while i + 32 <= len {
            a = _mm_add_epi64(a, _mm_load_si128(p.add(i) as *const __m128i));
            b = _mm_add_epi64(b, _mm_load_si128(p.add(i + 16) as *const __m128i));
            i += 32;
        }
        let mut t = [0u64; 2];
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, _mm_add_epi64(a, b));
        t[0].wrapping_add(t[1])
    }
}

#[target_feature(enable = "avx2")]
unsafe fn read_avx2(p: *const u8, len: usize) -> u64 {
    unsafe {
        let mut a = _mm256_setzero_si256();
        let mut b = _mm256_setzero_si256();
        let mut c = _mm256_setzero_si256();
        let mut d = _mm256_setzero_si256();
        let mut i = 0;
        while i + 128 <= len {
            a = _mm256_add_epi64(a, _mm256_load_si256(p.add(i) as *const __m256i));
            b = _mm256_add_epi64(b, _mm256_load_si256(p.add(i + 32) as *const __m256i));
            c = _mm256_add_epi64(c, _mm256_load_si256(p.add(i + 64) as *const __m256i));
            d = _mm256_add_epi64(d, _mm256_load_si256(p.add(i + 96) as *const __m256i));
            i += 128;
        }
        let s = _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d));
        let mut t = [0u64; 4];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, s);
        t.iter().fold(0u64, |x, y| x.wrapping_add(*y))
    }
}
