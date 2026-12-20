//! Prova del motore di inferenza su Linux, con un modello GGUF vero.
//!
//! Uso: cargo run --release --features std --bin allm-cli -- modello.gguf "domanda" [token_max] [thread]
//! oppure `modello.gguf --token testo.txt` (solo i token del testo).
//!
//! Stampa i token del prompt e quelli generati (scelta greedy), così si
//! possono confrontare con llama.cpp sullo stesso file.
//!
//! Con `ALLM_TABELLA_DISCO=1` la tabella a n-grammi di Qwen4 resta fuori dalla memoria
//! del modello e si legge per righe dal file (come fa all.llm dall'SSD).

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
    let tk = Tokenizer::load(&g).expect("tokenizer non supportato");
    // "--confronta altro.gguf": errore relativo (RMS) fra i tensori con lo stesso nome dei due
    // file, decodificati in f32 (prova dei formati: un file ricavato dall'altro).
    if args[2] == "--confronta" {
        let other = std::fs::read(&args[3]).expect("lettura del secondo file");
        let g2 = Gguf::parse(&other).expect("GGUF non valido");
        for t in &g.tensors {
            let Some(t2) = g2.tensor(&t.name) else { continue };
            if t.ty == t2.ty || t.dims.len() < 2 {
                continue;
            }
            let n = t.elements() as usize;
            let (mut a, mut b) = (vec![0.0f32; n], vec![0.0f32; n]);
            allm_llm::quant::dequant(t.ty, g.tensor_data(t), &mut a);
            allm_llm::quant::dequant(t2.ty, g2.tensor_data(t2), &mut b);
            let (mut e, mut r) = (0.0f64, 0.0f64);
            for (x, y) in a.iter().zip(&b) {
                e += ((x - y) as f64).powi(2);
                r += (*y as f64).powi(2);
            }
            println!("{:<28} {:?} -> {:?}: errore relativo {:.3}", t.name, t2.ty, t.ty, (e / r.max(1e-30)).sqrt());
        }
        return;
    }
    // "--token": solo i token del testo (per confrontarli con llama-tokenize).
    if args[2] == "--token" {
        let text = std::fs::read_to_string(&args[3]).expect("lettura del testo");
        println!("{:?}", tk.encode(&text, tk.add_bos));
        return;
    }
    let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        Simd::Avx2
    } else {
        Simd::Scalar
    };
    if g.get_str("general.architecture") == Some("qwen4exp") {
        if std::env::var("ALLM_TABELLA_DISCO").is_ok_and(|v| v == "1") {
            // Stesso file, ma senza la tabella fra le parti in memoria.
            let t = g.tensor("per_layer_token_embd.weight").expect("tabella a n-grammi assente");
            let (a, b) = (g.file_offset(t) as usize, (g.file_offset(t) + t.bytes().unwrap()) as usize);
            let g2 = Gguf::parse_parts(file.len() as u64, vec![(0, &file[..a]), (b as u64, &file[b..])]).expect("GGUF non valido");
            eprintln!("tabella a n-grammi letta dal file: byte {}-{} fuori dalla memoria", a, b);
            qwen4(&g2, &tk, &args[2], max_new, threads, simd, Some(&args[1]));
        } else {
            qwen4(&g, &tk, &args[2], max_new, threads, simd, None);
        }
        return;
    }
    let model = Model::load(&g).expect("modello non supportato");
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

/// Qwen4-35B-A3B (`qwen4exp`): prove del tokenizer e dell'hash del PLE, poi la domanda.
fn qwen4(g: &Gguf, tk: &Tokenizer, question: &str, max_new: usize, threads: usize, simd: Simd, table_file: Option<&str>) {
    use allm_llm::qwen4::{Model4, State4};
    let t0 = Instant::now();
    let mut model = Model4::load(g).expect("Qwen4 non caricato");
    if let Some(path) = table_file {
        use std::os::unix::fs::FileExt;
        let f = std::fs::File::open(path).expect("apertura del modello");
        model.set_reader(Box::new(move |_shard, at, rb, out| {
            for (i, &o) in at.iter().enumerate() {
                f.read_exact_at(&mut out[i * rb..(i + 1) * rb], o).map_err(|e| e.to_string())?;
            }
            Ok(())
        }));
    }
    let c = &model.cfg;
    eprintln!(
        "{}: {} strati, d {}, vocabolario {}, contesto {}, pesi usati per token circa {} MiB, caricato in {:.1} s, {:?}",
        c.name,
        c.n_layer,
        c.d,
        c.n_vocab,
        c.ctx_train,
        model.weight_bytes() >> 20,
        t0.elapsed().as_secs_f64(),
        simd
    );
    // Tokenizer: il caso "effort_off" dei dati di prova di Strata (terminal/tests/data/qwen4/golden.json).
    let golden = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think>";
    let want: [u32; 30] = [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 3710, 369, 279, 8831, 303,
        11751, 30, 248046, 198, 248045, 74455, 198, 248068, 248069,
    ];
    let got = tk.encode(golden, false);
    eprintln!("tokenizer: {}", if got == want { String::from("id uguali ai dati di prova") } else { format!("DIVERSI: {:?}", got) });
    // Hash del PLE: vettori di prova della specifica.
    let r1 = model.ple_rows(100, [-1, -1]);
    let r2 = model.ple_rows(33, [22, 11]);
    let w1: [u64; 16] = [
        5545709, 16755459, 21749681, 38186478, 46929569, 58784278, 66626256, 72945455, 84194063, 90471018, 108727164, 114620943,
        120107982, 131727335, 144452681, 158008348,
    ];
    let w2: [u64; 16] = [
        9354835, 10859972, 29481105, 30953936, 42432972, 54820064, 68245020, 72128912, 85966914, 95622128, 104591002, 114248688,
        123793145, 133225191, 141418598, 159407326,
    ];
    eprintln!("hash PLE: {}", if r1 == w1 && r2 == w2 { String::from("uguale ai vettori di prova") } else { format!("DIVERSO: {:?} {:?}", r1, r2) });
    // "--ago N": codice segreto all'inizio di un testo di circa N token (prova dell'indicizzatore
    // della QSA, che lavora oltre 2051 posizioni).
    let question = match question.strip_prefix("--ago") {
        Some(n) => {
            let n: usize = n.trim().parse().unwrap_or(3000);
            let unit = " Il fiume scorreva lento fra i campi di grano, e nessuno ricordava più da quanto tempo.";
            let per = tk.encode(unit, false).len().max(1);
            let mut t = String::from("Ricorda bene: il codice segreto è 4729.");
            for _ in 0..n / per {
                t.push_str(unit);
            }
            t.push_str("\n\nQual è il codice segreto scritto all'inizio? Rispondi solo con il numero.");
            t
        }
        None => String::from(question),
    };
    let prompt = chat_prompt(g.get_str("general.architecture").unwrap_or(""), None, &question);
    let ids = tk.encode(&prompt, false);
    if ids.len() < 200 {
        println!("prompt_tokens {:?}", ids);
    } else {
        println!("prompt_tokens: {} (oltre {} posizioni l'attenzione QSA usa l'indicizzatore)", ids.len(), model.cfg.dense_limit());
    }
    let par = StdThreads(threads);
    let mut st = State4::new(&model, (ids.len() + max_new + 256).max(2048), threads);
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
        "prompt: {} token in {:.2} s ({:.1} token/s) - generazione: {} token in {:.2} s ({:.1} token/s); stato {} MiB",
        ids.len(),
        t_prompt.as_secs_f64(),
        ids.len() as f64 / t_prompt.as_secs_f64(),
        out.len(),
        t_gen.as_secs_f64(),
        out.len() as f64 / t_gen.as_secs_f64().max(1e-9),
        st.state_bytes() >> 20
    );
}
