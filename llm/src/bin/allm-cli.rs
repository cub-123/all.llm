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
    // allm-cli --immagine file.{png,jpg} uscita.rgb: decodifica (prova del decodificatore).
    {
        let a: Vec<String> = std::env::args().collect();
        // allm-cli --smart file: righe "w h a min max -> w' h'" (vettori di prova di Strata).
        if a.len() == 3 && a[1] == "--smart" {
            let (mut ok, mut no) = (0, 0);
            for line in std::fs::read_to_string(&a[2]).expect("lettura").lines() {
                let v: Vec<i64> = line.split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
                if v.len() != 7 {
                    continue;
                }
                let r = allm_llm::visione::smart_resize(v[0] as usize, v[1] as usize, v[2] as usize, v[3], v[4]);
                if r == (v[5] as usize, v[6] as usize) { ok += 1 } else { no += 1; println!("diverso: {} -> {:?}", line, r) }
            }
            println!("smart resize: {} uguali, {} diversi", ok, no);
            return;
        }
        // allm-cli --ridimensiona img.png L A uscita.rgb: bicubico di Pillow (prova).
        if a.len() == 6 && a[1] == "--ridimensiona" {
            let img = allm_llm::immagine::decode(&std::fs::read(&a[2]).expect("lettura")).expect("immagine");
            let f = if std::env::var("ALLM_LANCZOS").is_ok_and(|x| x == "1") { allm_llm::visione::Filter::Lanczos } else { allm_llm::visione::Filter::Bicubic };
            let r = allm_llm::visione::resize_pillow(&img, a[3].parse().unwrap(), a[4].parse().unwrap(), f);
            std::fs::write(&a[5], &r.data).expect("scrittura");
            return;
        }
        // allm-cli --visione mmproj.gguf img [token_massimi] [uscita.f32]: codifica un'immagine.
        if a.len() >= 4 && a[1] == "--visione" {
            let file = std::fs::read(&a[2]).expect("lettura del modulo visivo");
            let g = Gguf::parse(&file).expect("GGUF non valido");
            let mut v = allm_llm::visione::Vision::load(&g).expect("modulo visivo");
            if std::env::var("ALLM_GELU_TANH").is_ok_and(|x| x == "1") {
                v.merger_erf = false;
            }
            let img = allm_llm::immagine::decode(&std::fs::read(&a[3]).expect("lettura")).expect("immagine");
            let maxt = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(0);
            let pic = v.prepare(&img, maxt).expect("preparazione");
            println!("{:?} {}: immagine {}x{}, patch {}x{}, token {}x{} = {}", v.proj, v.name, img.w, img.h, pic.gw, pic.gh, pic.nx, pic.ny, pic.tokens());
            let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { Simd::Avx2 } else { Simd::Scalar };
            let par = StdThreads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4));
            let t0 = std::time::Instant::now();
            let out = v.encode(&pic, &par, simd).expect("codifica");
            let n = out.len() as f64;
            let mean = out.iter().map(|&x| x as f64).sum::<f64>() / n;
            let rms = (out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / n).sqrt();
            println!("codifica in {:.1} s: {} vettori da {}, media {:.5}, rms {:.5}, primi {:?}", t0.elapsed().as_secs_f64(), pic.tokens(), v.out_dim, mean, rms, &out[..4]);
            if let Some(o) = a.get(5) {
                let b: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(o, b).expect("scrittura");
            }
            return;
        }
        if a.len() == 4 && a[1] == "--immagine" {
            let b = std::fs::read(&a[2]).expect("lettura");
            match allm_llm::immagine::decode(&b) {
                Ok(img) => {
                    std::fs::write(&a[3], &img.data).expect("scrittura");
                    println!("{} {}", img.w, img.h);
                }
                Err(e) => {
                    println!("errore: {}", e);
                    std::process::exit(1);
                }
            }
            return;
        }
    }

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
        let t0 = std::time::Instant::now();
        let ids = tk.encode(&text, tk.add_bos);
        eprintln!("{} token da {} byte in {:.3} s", ids.len(), text.len(), t0.elapsed().as_secs_f64());
        println!("{:?}", ids);
        return;
    }
    let simd = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
        Simd::Avx2
    } else {
        Simd::Scalar
    };
    // "--blocchi testo.txt [token] [thread]": domanda a blocchi (`forward_batch`) contro un
    // token alla volta: logit identici al bit, e i tempi delle due strade.
    if args[2] == "--blocchi" {
        use allm_llm::model::{Input, Model, State, CPU_BATCH};
        let text = std::fs::read_to_string(&args[3]).expect("lettura del testo");
        let n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(100);
        let th: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
        let mut ids = tk.encode(&text, tk.add_bos);
        ids.truncate(n);
        let m = Model::load(&g).expect("modello non supportato");
        let par = allm_llm::StdThreads(th);
        let mut a = State::new(&m.cfg, ids.len() + 8, th);
        let t0 = std::time::Instant::now();
        for &t in &ids {
            m.forward(&mut a, t, &par, simd).expect("passo");
        }
        let ta = t0.elapsed().as_secs_f64();
        let mut b = State::new(&m.cfg, ids.len() + 8, th);
        let t0 = std::time::Instant::now();
        for chunk in ids.chunks(CPU_BATCH) {
            let inputs: Vec<Input> = chunk.iter().map(|&t| Input::Token(t)).collect();
            m.forward_batch(&mut b, &inputs, m.cfg.n_layer, true, &par, simd).expect("blocco");
        }
        let tb = t0.elapsed().as_secs_f64();
        let diff = a.logits.iter().zip(&b.logits).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!(
            "{} token, {} thread: un token alla volta {:.2} s ({:.1} token/s), a blocchi da {} {:.2} s ({:.1} token/s); logit {}",
            ids.len(),
            th,
            ta,
            ids.len() as f64 / ta,
            CPU_BATCH,
            tb,
            ids.len() as f64 / tb,
            if a.logits == b.logits { String::from("identici") } else { format!("DIVERSI (differenza massima {})", diff) }
        );
        if a.logits != b.logits {
            std::process::exit(1);
        }
        return;
    }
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
    let par = StdThreads(threads);
    // Con ALLM_MMPROJ e ALLM_IMMAGINE: l'immagine prima della domanda.
    let (img_embd, prompt) = match (std::env::var("ALLM_MMPROJ"), std::env::var("ALLM_IMMAGINE")) {
        (Ok(mp), Ok(im)) => {
            let pf = std::fs::read(&mp).expect("lettura del modulo visivo");
            let pg = Gguf::parse(&pf).expect("GGUF non valido");
            let v = allm_llm::visione::Vision::load(&pg).expect("modulo visivo");
            let img = allm_llm::immagine::decode(&std::fs::read(&im).expect("lettura")).expect("immagine");
            let pic = v.prepare(&img, 0).expect("preparazione");
            let t = Instant::now();
            let e = v.encode(&pic, &par, simd).expect("codifica");
            eprintln!("immagine {}x{} -> {} token ({}x{}) in {:.1} s", img.w, img.h, pic.tokens(), pic.nx, pic.ny, t.elapsed().as_secs_f64());
            let q = format!("{}{}", allm_llm::visione::MARK, args[2]);
            (Some((e, pic.nx, pic.ny, v.out_dim)), chat_prompt(&c.arch, None, &q))
        }
        _ => (None, chat_prompt(&c.arch, None, &args[2])),
    };
    let built = match &img_embd {
        Some((_, nx, ny, _)) => allm_llm::visione::build_prompt(&tk, &prompt, tk.add_bos, &c.arch, &[(*nx, *ny)]).expect("prompt con immagine"),
        None => allm_llm::visione::Prompt { tokens: tk.encode(&prompt, tk.add_bos), embd: Vec::new(), pos3: None },
    };
    let ids = built.tokens.clone();
    println!("prompt_tokens {:?}", ids.iter().enumerate().filter(|(i, _)| built.embd.get(*i).is_none_or(|e| e.is_none())).map(|(_, t)| *t).collect::<Vec<_>>());
    let mut st = State::new(c, 4096, threads);
    let t0 = Instant::now();
    for (i, &t) in ids.iter().enumerate() {
        match (built.embd.get(i).copied().flatten(), &img_embd) {
            (Some((_, row)), Some((e, _, _, d))) => {
                model.forward_in(&mut st, allm_llm::model::Input::Embd(&e[row * d..(row + 1) * d]), &par, simd).unwrap()
            }
            _ => model.forward(&mut st, t, &par, simd).unwrap(),
        }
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
    let par = StdThreads(threads);
    // Con ALLM_MMPROJ e ALLM_IMMAGINE: l'immagine prima della domanda (M-RoPE).
    let img = match (std::env::var("ALLM_MMPROJ"), std::env::var("ALLM_IMMAGINE")) {
        (Ok(mp), Ok(im)) => {
            let pf = std::fs::read(&mp).expect("lettura del modulo visivo");
            let pg = Gguf::parse(&pf).expect("GGUF non valido");
            let v = allm_llm::visione::Vision::load(&pg).expect("modulo visivo");
            let image = allm_llm::immagine::decode(&std::fs::read(&im).expect("lettura")).expect("immagine");
            let pic = v.prepare(&image, 0).expect("preparazione");
            let t = Instant::now();
            let e = v.encode(&pic, &par, simd).expect("codifica");
            eprintln!("immagine {}x{} -> {} token ({}x{}) in {:.1} s", image.w, image.h, pic.tokens(), pic.nx, pic.ny, t.elapsed().as_secs_f64());
            Some((e, pic.nx, pic.ny, v.out_dim))
        }
        _ => None,
    };
    let question = if img.is_some() { format!("{}{}", allm_llm::visione::MARK, question) } else { question };
    let prompt = chat_prompt(g.get_str("general.architecture").unwrap_or(""), None, &question);
    let built = match &img {
        Some((_, nx, ny, _)) => allm_llm::visione::build_prompt(tk, &prompt, false, "qwen4exp", &[(*nx, *ny)]).expect("prompt con immagine"),
        None => allm_llm::visione::Prompt { tokens: tk.encode(&prompt, false), embd: Vec::new(), pos3: None },
    };
    let ids = built.tokens.clone();
    if ids.len() < 200 {
        println!("prompt_tokens {:?}", ids);
    } else {
        println!("prompt_tokens: {} (oltre {} posizioni l'attenzione QSA usa l'indicizzatore)", ids.len(), model.cfg.dense_limit());
    }
    let mut st = State4::new(&model, (ids.len() + max_new + 256).max(2048), threads);
    if let Some(p3) = &built.pos3 {
        st.set_positions(p3.clone(), built.next_pos());
    }
    let t0 = Instant::now();
    for (i, &t) in ids.iter().enumerate() {
        let e = match (built.embd.get(i).copied().flatten(), &img) {
            (Some((_, row)), Some((e, _, _, d))) => Some(&e[row * d..(row + 1) * d]),
            _ => None,
        };
        model.forward_in(&mut st, t, e, &par, simd).unwrap();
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
