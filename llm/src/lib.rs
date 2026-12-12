//! Motore di inferenza di all.llm.
//!
//! Libreria `no_std` (serve solo `alloc`): la usa il kernel senza sistema
//! operativo, ma si compila e si prova anche su Linux con la feature `std`,
//! così i risultati si possono confrontare con altri motori (llama.cpp).
//!
//! - [`gguf`]: lettura dei file GGUF (metadati e tensori);
//! - [`quant`]: formati quantizzati e prodotti scalari SIMD;
//! - [`kquant`]: quantizzazioni "K" (Q4_K, Q5_K, Q6_K) di llama.cpp;
//! - [`tokenizer`]: BPE a livello di byte (GPT-2/Qwen/Llama 3);
//! - [`model`]: transformer stile Llama/Qwen3 e cache KV;
//! - [`sampler`]: scelta del token successivo.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

extern crate alloc;

pub mod gguf;
pub mod kquant;
pub mod model;
pub mod quant;
pub mod sampler;
pub mod tokenizer;

#[cfg(test)]
mod tests;

/// Livello SIMD scelto dal chiamante (il kernel lo ricava da CPUID).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Simd {
    Scalar,
    Avx2,
}

/// Esecuzione in parallelo fornita dal chiamante: `run(f)` deve chiamare
/// `f(i)` per ogni `i` in `0..threads()`, in parallelo, e tornare quando
/// tutte le chiamate sono finite.
pub trait Parallel: Sync {
    fn threads(&self) -> usize;
    fn run(&self, f: &(dyn Fn(usize) + Sync));
}

/// Esecuzione su un solo thread.
pub struct Serial;

impl Parallel for Serial {
    fn threads(&self) -> usize {
        1
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        f(0)
    }
}

/// Su Linux: thread del sistema (per le prove).
#[cfg(any(feature = "std", test))]
pub struct StdThreads(pub usize);

#[cfg(any(feature = "std", test))]
impl Parallel for StdThreads {
    fn threads(&self) -> usize {
        self.0
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        std::thread::scope(|s| {
            for i in 1..self.0 {
                s.spawn(move || f(i));
            }
            f(0);
        });
    }
}

/// Puntatore condivisibile fra thread per scritture su zone disgiunte.
pub(crate) struct SyncPtr<T>(pub *mut T);
impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
