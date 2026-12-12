//! Scelta del token successivo: greedy (argmax) o campionamento con
//! temperatura, top-k e top-p.

use alloc::vec::Vec;

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    rng: u64,
}

impl Sampler {
    pub fn greedy() -> Self {
        Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, rng: 1 }
    }

    pub fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        Sampler { temperature, top_k, top_p, rng: seed | 1 }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        ((self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let argmax = || {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            best as u32
        };
        if self.temperature <= 0.0 || self.top_k == 1 {
            return argmax();
        }
        // I top_k candidati migliori.
        let k = self.top_k.clamp(1, logits.len()).min(256);
        let mut cand: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        for (i, &l) in logits.iter().enumerate() {
            if cand.len() < k || l > cand[cand.len() - 1].0 {
                let pos = cand.partition_point(|c| c.0 >= l);
                cand.insert(pos, (l, i as u32));
                cand.truncate(k);
            }
        }
        let max = cand[0].0;
        let mut probs: Vec<f32> = cand.iter().map(|c| crate::model::exp((c.0 - max) / self.temperature)).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        // top-p: il più piccolo insieme con probabilità cumulativa >= top_p.
        let mut cum = 0.0;
        let mut n = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += p;
            if cum >= self.top_p {
                n = i + 1;
                break;
            }
        }
        let total: f32 = probs[..n].iter().sum();
        let mut r = self.next_f32() * total;
        for i in 0..n {
            r -= probs[i];
            if r <= 0.0 {
                return cand[i].1;
            }
        }
        cand[n - 1].1
    }
}
