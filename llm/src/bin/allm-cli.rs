//! Prova del motore di inferenza su Linux, con un modello GGUF vero.
//!
//! Uso: cargo run --release --features std --bin allm-cli -- modello.gguf "domanda" [token_max] [thread]
//!
//! Stampa i token del prompt e quelli generati (scelta greedy), così si
//! possono confrontare con llama.cpp sullo stesso file.

use allm_llm::gguf::Gguf;
use allm_llm::model::{Model, State};
use allm_llm::sampler::Sampler;
use allm_llm::tokenizer::{Tokenizer, chat_prompt};
use allm_llm::{Simd, StdThreads};
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("uso: {} modello.gguf \"domanda\" [token_max] [thread]", args[0]);
        std::process::exit(2);
    }
    if args[2] == "--perplessita" {
        perplexity(&args);
        return;
    }
    let max_new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
    let file = std::fs::read(&args[1]).expect("lettura del modello");
    let g = Gguf::parse(&file).expect("GGUF non valido");
    let model = Model::load(&g).expect("modello non supportato");
    let tk = Tokenizer::load(&g).expect("tokenizer non supportato");
    let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        Simd::Avx2
    } else {
        Simd::Scalar
    };
    let c = &model.cfg;
    eprintln!(
        "{} ({}): {} strati, {} dim, {} teste ({} KV), vocabolario {}, pesi {} MiB, {:?}",
        c.name, c.arch, c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.n_vocab, model.weight_bytes() >> 20, simd
    );
    let prompt = chat_prompt(&c.arch, None, &args[2]);
    let ids = tk.encode(&prompt, tk.add_bos);
    println!("prompt_tokens {:?}", ids);
    let par = StdThreads(threads);
    let mut st = State::new(c, 2048, threads);
    let t0 = Instant::now();
    for &t in &ids {
        model.forward(&mut st, t, &par, simd).unwrap();
    }
    let t_prompt = t0.elapsed();
    let mut sampler = Sampler::greedy();
    let mut out = Vec::new();
    let t1 = Instant::now();
    for _ in 0..max_new {
        let next = sampler.sample(&st.logits);
        if tk.is_end(next) {
            break;
        }
        out.push(next);
        print!("{}", String::from_utf8_lossy(&tk.token_bytes(next)));
        std::io::stdout().flush().ok();
        model.forward(&mut st, next, &par, simd).unwrap();
    }
    let t_gen = t1.elapsed();
    println!("\ngenerated_tokens {:?}", out);
    eprintln!(
        "prompt: {} token in {:.2} s ({:.1} token/s) - generazione: {} token in {:.2} s ({:.1} token/s)",
        ids.len(),
        t_prompt.as_secs_f64(),
        ids.len() as f64 / t_prompt.as_secs_f64(),
        out.len(),
        t_gen.as_secs_f64(),
        out.len() as f64 / t_gen.as_secs_f64().max(1e-9)
    );
}

/// Perplessità su un file di testo, con lo stesso metodo di llama-perplexity:
/// blocchi da `ctx` token, si valutano le previsioni della seconda metà.
/// Uso: allm-cli modello.gguf --perplessita testo.txt [ctx] [thread]
fn perplexity(args: &[String]) {
    let ctx: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
    let threads: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(16);
    let file = std::fs::read(&args[1]).expect("lettura del modello");
    let g = Gguf::parse(&file).expect("GGUF non valido");
    let model = Model::load(&g).expect("modello non supportato");
    let tk = Tokenizer::load(&g).expect("tokenizer non supportato");
    let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        Simd::Avx2
    } else {
        Simd::Scalar
    };
    let text = std::fs::read_to_string(args.get(3).expect("manca il file di testo")).expect("lettura del testo");
    let toks = tk.encode(&text, tk.add_bos);
    let chunks = toks.len() / ctx;
    let par = StdThreads(threads);
    let (mut nll, mut count) = (0.0f64, 0usize);
    for c in 0..chunks {
        let chunk = &toks[c * ctx..(c + 1) * ctx];
        let mut st = State::new(&model.cfg, ctx, threads);
        for i in 0..ctx - 1 {
            model.forward(&mut st, chunk[i], &par, simd).unwrap();
            if i >= ctx / 2 {
                let max = st.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum: f64 = st.logits.iter().map(|&l| (l as f64 - max).exp()).sum();
                let lp = st.logits[chunk[i + 1] as usize] as f64 - max - sum.ln();
                nll -= lp;
                count += 1;
            }
        }
        println!("[{}] {:.4}", c + 1, (nll / count as f64).exp());
    }
    println!("perplessita {:.4} su {} token ({} blocchi da {})", (nll / count.max(1) as f64).exp(), count, chunks, ctx);
}
