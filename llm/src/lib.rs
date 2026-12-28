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
//! - [`qwen4`]: Qwen4-35B-A3B (`qwen4exp`: DeltaNet, attenzione QSA, MoE, PLE);
//! - [`sampler`]: scelta del token successivo.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

extern crate alloc;

pub mod gguf;
pub mod json;
pub mod immagine;
pub mod kquant;
pub mod model;
pub mod programma;
pub mod quant;
pub mod qwen4;
pub mod sampler;
pub mod strumenti;
pub mod tokenizer;
pub mod visione;
pub mod wat;

#[cfg(test)]
mod tests;

/// Livello SIMD scelto dal chiamante (il kernel lo ricava da CPUID).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Simd {
    Scalar,
    Avx2,
    /// AVX-512 F, BW, VL e VNNI (Zen 4, Ice Lake e successivi): comprende AVX2.
    Avx512,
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

/// Su Linux: gruppo di thread sempre pronti (per le prove). I thread
/// aspettano a una barriera; `run` pubblica il lavoro e aspetta la fine.
#[cfg(any(feature = "std", test))]
pub struct StdThreads {
    n: usize,
    shared: std::sync::Arc<PoolShared>,
}

#[cfg(any(feature = "std", test))]
struct PoolShared {
    job: std::sync::Mutex<Option<(usize, usize)>>,
    start: std::sync::Barrier,
    end: std::sync::Barrier,
}

#[cfg(any(feature = "std", test))]
impl StdThreads {
    #[allow(non_snake_case)]
    pub fn new(n: usize) -> Self {
        let n = n.max(1);
        let shared = std::sync::Arc::new(PoolShared {
            job: std::sync::Mutex::new(None),
            start: std::sync::Barrier::new(n),
            end: std::sync::Barrier::new(n),
        });
        for i in 1..n {
            let sh = shared.clone();
            std::thread::spawn(move || loop {
                sh.start.wait();
                let job = *sh.job.lock().unwrap();
                match job {
                    Some((data, vtable)) => {
                        // Ricostruisce il riferimento a `dyn Fn` pubblicato da `run`.
                        let f: &(dyn Fn(usize) + Sync) = unsafe { core::mem::transmute((data, vtable)) };
                        f(i);
                    }
                    None => return,
                }
                sh.end.wait();
            });
        }
        StdThreads { n, shared }
    }
}

#[cfg(any(feature = "std", test))]
#[allow(non_snake_case)]
pub fn StdThreads(n: usize) -> StdThreads {
    StdThreads::new(n)
}

#[cfg(any(feature = "std", test))]
impl Parallel for StdThreads {
    fn threads(&self) -> usize {
        self.n
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.n == 1 {
            return f(0);
        }
        let raw: (usize, usize) = unsafe { core::mem::transmute(f) };
        *self.shared.job.lock().unwrap() = Some(raw);
        self.shared.start.wait();
        f(0);
        self.shared.end.wait();
    }
}

#[cfg(any(feature = "std", test))]
impl Drop for StdThreads {
    fn drop(&mut self) {
        if self.n > 1 {
            *self.shared.job.lock().unwrap() = None;
            self.shared.start.wait();
        }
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
