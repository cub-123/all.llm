//! Prove su dati sintetici (il confronto con un modello vero si fa a parte).

use crate::gguf::writer::{self, Meta};
use crate::gguf::{GgmlType, Gguf};
use crate::model::{self, Model, State};
use crate::quant::{self, f16_to_f32, f32_to_f16};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use crate::{Serial, Simd, StdThreads};

/// Generatore pseudo-casuale riproducibile.
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn simd() -> Simd {
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c") {
        Simd::Avx2
    } else {
        Simd::Scalar
    }
}

fn q8_0(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in vals.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for v in blk {
            out.push((v * id).round() as i8 as u8);
        }
    }
    out
}

fn f32s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn f16_round_trip() {
    for &v in &[0.0f32, 1.0, -2.5, 0.000123, 65504.0, 1e-7, -0.333333] {
        let back = f16_to_f32(f32_to_f16(v));
        assert!((back - v).abs() <= v.abs() * 1e-3 + 6e-8, "{} -> {}", v, back);
    }
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(-2.0), 0xc000);
}

#[test]
fn q8_dot_matches_reference() {
    let mut r = Rng(42);
    let n = 256;
    let w: Vec<f32> = (0..n).map(|_| r.f()).collect();
    let x: Vec<f32> = (0..n).map(|_| r.f() * 3.0).collect();
    let wq = q8_0(&w);
    let mut wd = vec![0.0; n];
    quant::dequant(GgmlType::Q8_0, &wq, &mut wd);
    let exact: f64 = wd.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
    let mut xq = quant::Q8Vec::new(n);
    xq.quantize(&x);
    let s = quant::dot_q8_0(Simd::Scalar, &wq, &xq.d, &xq.q);
    let v = quant::dot_q8_0(simd(), &wq, &xq.d, &xq.q);
    assert!((s - v).abs() < 1e-3, "scalare {} vs simd {}", s, v);
    assert!((s as f64 - exact).abs() < 0.02 * exact.abs().max(1.0), "{} vs {}", s, exact);
}

#[test]
fn math() {
    assert!(model::math_self_test());
}

/// Modello minuscolo in formato GGUF, con pesi casuali.
fn tiny_model() -> Vec<u8> {
    tiny_model_n(2, true)
}

/// Modello di prova con `n_layer` strati; con `tied` l'uscita è la matrice di embedding.
fn tiny_model_n(n_layer: usize, tied: bool) -> Vec<u8> {
    tiny_model_parts(n_layer, tied, 1).remove(0)
}

/// Lo stesso modello di prova diviso in `parts` file (1 = un file solo).
fn tiny_model_parts(n_layer: usize, tied: bool, parts: usize) -> Vec<Vec<u8>> {
    let (n_embd, n_head, n_kv, hd, n_ff, n_vocab) = (64usize, 4usize, 2usize, 16usize, 96usize, 50usize);
    let mut r = Rng(7);
    let mut t: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mat = |name: &str, rows: usize, cols: usize, r: &mut Rng| {
        let v: Vec<f32> = (0..rows * cols).map(|_| r.f() * 0.2).collect();
        (String::from(name), vec![cols as u64, rows as u64], 8u32, q8_0(&v))
    };
    t.push(mat("token_embd.weight", n_vocab, n_embd, &mut r));
    for l in 0..n_layer {
        let b = |s: &str| format!("blk.{}.{}", l, s);
        t.push(mat(&b("attn_q.weight"), n_head * hd, n_embd, &mut r));
        t.push(mat(&b("attn_k.weight"), n_kv * hd, n_embd, &mut r));
        t.push(mat(&b("attn_v.weight"), n_kv * hd, n_embd, &mut r));
        t.push(mat(&b("attn_output.weight"), n_embd, n_head * hd, &mut r));
        t.push(mat(&b("ffn_gate.weight"), n_ff, n_embd, &mut r));
        t.push(mat(&b("ffn_up.weight"), n_ff, n_embd, &mut r));
        t.push(mat(&b("ffn_down.weight"), n_embd, n_ff, &mut r));
        for (name, len) in [("attn_norm.weight", n_embd), ("ffn_norm.weight", n_embd), ("attn_q_norm.weight", hd), ("attn_k_norm.weight", hd)] {
            let v: Vec<f32> = (0..len).map(|_| 1.0 + r.f() * 0.1).collect();
            t.push((b(name), vec![len as u64], 0, f32s(&v)));
        }
    }
    let v: Vec<f32> = (0..n_embd).map(|_| 1.0 + r.f() * 0.1).collect();
    t.push((String::from("output_norm.weight"), vec![n_embd as u64], 0, f32s(&v)));
    if !tied {
        t.push(mat("output.weight", n_vocab, n_embd, &mut r));
    }
    let meta = vec![
        ("general.architecture", Meta::Str("qwen3".into())),
        ("qwen3.embedding_length", Meta::U32(n_embd as u32)),
        ("qwen3.block_count", Meta::U32(n_layer as u32)),
        ("qwen3.attention.head_count", Meta::U32(n_head as u32)),
        ("qwen3.attention.head_count_kv", Meta::U32(n_kv as u32)),
        ("qwen3.attention.key_length", Meta::U32(hd as u32)),
        ("qwen3.feed_forward_length", Meta::U32(n_ff as u32)),
        ("qwen3.context_length", Meta::U32(128)),
        ("qwen3.rope.freq_base", Meta::F32(10000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon", Meta::F32(1e-6)),
    ];
    let refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = t.iter().map(|(n, d, ty, b)| (n.as_str(), d.clone(), *ty, b.clone())).collect();
    if parts <= 1 {
        return alloc::vec![writer::write(&meta, &refs)];
    }
    // Come gguf-split di llama.cpp: i tensori in ordine divisi in `parts` file, i metadati solo
    // nel primo.
    let per = refs.len().div_ceil(parts);
    refs.chunks(per).enumerate().map(|(i, c)| writer::write(if i == 0 { &meta } else { &[] }, c)).collect()
}

/// Implementazione di riferimento, semplice e in doppia precisione, con i pesi dequantizzati.
fn reference_logits(g: &Gguf, tokens: &[u32]) -> Vec<f64> {
    let deq = |name: &str| {
        let t = g.tensor(name).unwrap();
        let mut v = vec![0.0f32; t.elements() as usize];
        quant::dequant(t.ty, g.tensor_data(t), &mut v);
        (v.iter().map(|x| *x as f64).collect::<Vec<f64>>(), t.dims[0] as usize)
    };
    let cfg = Model::load(g).unwrap().cfg;
    let (hd, nh, nkv, ne) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv, cfg.n_embd);
    let mv = |w: &(Vec<f64>, usize), x: &[f64]| -> Vec<f64> {
        let cols = w.1;
        (0..w.0.len() / cols).map(|r| (0..cols).map(|c| w.0[r * cols + c] * x[c]).sum()).collect()
    };
    let rms = |x: &[f64], w: &[f64]| -> Vec<f64> {
        let s = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
        x.iter().zip(w).map(|(a, b)| a * s * b).collect()
    };
    let rope = |v: &mut [f64], heads: usize, pos: usize| {
        for h in 0..heads {
            for i in 0..hd / 2 {
                let f = 10000f64.powf(-2.0 * i as f64 / hd as f64);
                let (s, c) = (pos as f64 * f).sin_cos();
                let (a, b) = (h * hd + i, h * hd + i + hd / 2);
                let (x0, x1) = (v[a], v[b]);
                v[a] = x0 * c - x1 * s;
                v[b] = x0 * s + x1 * c;
            }
        }
    };
    let emb = deq("token_embd.weight");
    let mut kc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); cfg.n_layer];
    let mut vc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); cfg.n_layer];
    let mut logits = Vec::new();
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = emb.0[tok as usize * ne..(tok as usize + 1) * ne].to_vec();
        for l in 0..cfg.n_layer {
            let b = |s: &str| format!("blk.{}.{}", l, s);
            let xb = rms(&x, &deq(&b("attn_norm.weight")).0);
            let mut q = mv(&deq(&b("attn_q.weight")), &xb);
            let mut k = mv(&deq(&b("attn_k.weight")), &xb);
            let v = mv(&deq(&b("attn_v.weight")), &xb);
            let qn = deq(&b("attn_q_norm.weight")).0;
            let kn = deq(&b("attn_k_norm.weight")).0;
            for h in 0..nh {
                let r = rms(&q[h * hd..(h + 1) * hd], &qn);
                q[h * hd..(h + 1) * hd].copy_from_slice(&r);
            }
            for h in 0..nkv {
                let r = rms(&k[h * hd..(h + 1) * hd], &kn);
                k[h * hd..(h + 1) * hd].copy_from_slice(&r);
            }
            rope(&mut q, nh, pos);
            rope(&mut k, nkv, pos);
            kc[l].push(k);
            vc[l].push(v);
            let mut out = vec![0.0; nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let sc: Vec<f64> = (0..=pos)
                    .map(|t| (0..hd).map(|d| q[h * hd + d] * kc[l][t][kvh * hd + d]).sum::<f64>() / (hd as f64).sqrt())
                    .collect();
                let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                let sum: f64 = e.iter().sum();
                for t in 0..=pos {
                    for d in 0..hd {
                        out[h * hd + d] += e[t] / sum * vc[l][t][kvh * hd + d];
                    }
                }
            }
            let o = mv(&deq(&b("attn_output.weight")), &out);
            for i in 0..ne {
                x[i] += o[i];
            }
            let xb = rms(&x, &deq(&b("ffn_norm.weight")).0);
            let g1 = mv(&deq(&b("ffn_gate.weight")), &xb);
            let u = mv(&deq(&b("ffn_up.weight")), &xb);
            let h: Vec<f64> = g1.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = mv(&deq(&b("ffn_down.weight")), &h);
            for i in 0..ne {
                x[i] += d[i];
            }
        }
        let xn = rms(&x, &deq("output_norm.weight").0);
        logits = mv(&emb, &xn);
    }
    logits
}

#[test]
fn tiny_model_matches_reference() {
    let file = tiny_model();
    let g = Gguf::parse(&file).unwrap();
    let m = Model::load(&g).unwrap();
    assert_eq!(m.cfg.n_vocab, 50);
    let tokens = [3u32, 17, 42, 5, 9];
    let expected = reference_logits(&g, &tokens);
    for (par, name) in [(&Serial as &dyn crate::Parallel, "1 thread"), (&StdThreads(4), "4 thread")] {
        let mut st = State::new(&m.cfg, 64, par.threads());
        for &t in &tokens {
            m.forward(&mut st, t, par, simd()).unwrap();
        }
        let max_err = st.logits.iter().zip(&expected).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        let scale = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
        // Il nostro motore quantizza anche le attivazioni (come llama.cpp): piccolo scarto atteso.
        assert!(max_err < 0.05 * scale.max(1.0), "{}: errore massimo {} (scala {})", name, max_err, scale);
        let mut s = Sampler::greedy();
        let best = s.sample(&st.logits);
        let exp_best = (0..expected.len()).max_by(|a, b| expected[*a].partial_cmp(&expected[*b]).unwrap()).unwrap();
        assert_eq!(best as usize, exp_best, "{}: token scelto diverso", name);
    }
}

#[test]
fn tokenizer_round_trip() {
    // Vocabolario: i 256 caratteri di byte + qualche fusione.
    let enc: Vec<char> = {
        let mut t = Vec::new();
        let mut n = 0u32;
        for b in 0..256u32 {
            let p = (33..=126).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
            t.push(if p { char::from_u32(b).unwrap() } else { n += 1; char::from_u32(255 + n).unwrap() });
        }
        t
    };
    let mut tokens: Vec<String> = enc.iter().map(|c| c.to_string()).collect();
    let sp = enc[b' ' as usize];
    let merges = vec![format!("{} c", sp), format!("{}c i", sp), format!("{}ci a", sp), String::from("o ,")];
    for m in &merges {
        tokens.push(m.replace(' ', ""));
    }
    tokens.push(String::from("<|im_start|>"));
    let mut kinds = vec![1i32; tokens.len()];
    *kinds.last_mut().unwrap() = 3;
    let file = writer::write(
        &[
            ("tokenizer.ggml.model", Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Meta::Str("qwen2".into())),
            ("tokenizer.ggml.tokens", Meta::StrArr(tokens.clone())),
            ("tokenizer.ggml.token_type", Meta::I32Arr(kinds)),
            ("tokenizer.ggml.merges", Meta::StrArr(merges)),
            ("tokenizer.ggml.bos_token_id", Meta::U32(260)),
        ],
        &[],
    );
    let g = Gguf::parse(&file).unwrap();
    let tk = Tokenizer::load(&g).unwrap();
    let text = "<|im_start|>o, ciao città 42!";
    let ids = tk.encode(text, false);
    assert_eq!(ids[0], 260, "token speciale riconosciuto");
    assert!(ids.contains(&258), "fusione ' cia' applicata");
    assert_eq!(tk.decode(&ids), text);
    // Il testo comincia già con il BOS (come i prompt di Llama 3): niente BOS doppio.
    assert_eq!(tk.encode(text, true), ids, "BOS doppio");
    assert_eq!(tk.encode("o, ciao", true)[0], 260, "BOS aggiunto");
}

/// Blocchi K casuali con scale ragionevoli; verifica decodifica + prodotto:
/// scalare == decodifica in f64 (a meno degli arrotondamenti) e AVX2 == scalare.
#[test]
fn kquant_dots_match() {
    use crate::kquant::{self, Q8K, QK_K};
    let mut r = Rng(99);
    let nb = 4;
    let mut byte = || ((r.f() + 1.0) * 127.9) as u8;
    let x: Vec<f32> = {
        let mut r2 = Rng(5);
        (0..nb * QK_K).map(|_| r2.f() * 2.0).collect()
    };
    let mut y = Q8K::new(nb * QK_K);
    y.quantize(&x);
    let y_deq: Vec<f64> = (0..nb * QK_K).map(|i| y.d[i / QK_K] as f64 * y.q[i] as f64).collect();
    for (ty, bytes) in [
        (GgmlType::Q4K, 144usize),
        (GgmlType::Q5K, 176),
        (GgmlType::Q6K, 210),
        (GgmlType::Q2K, 84),
        (GgmlType::Q3K, 110),
        (GgmlType::IQ4XS, 136),
    ] {
        let mut w: Vec<u8> = (0..nb * bytes).map(|_| byte()).collect();
        for b in 0..nb {
            // d (e dmin) in f16 ragionevoli, dove stanno in ogni formato.
            let d_off = match ty {
                GgmlType::Q6K => b * bytes + 208,
                GgmlType::Q2K => b * bytes + 80,
                GgmlType::Q3K => b * bytes + 108,
                _ => b * bytes,
            };
            w[d_off..d_off + 2].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
            if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q2K) {
                w[d_off + 2..d_off + 4].copy_from_slice(&f32_to_f16(0.003).to_le_bytes());
            }
        }
        let mut wd = vec![0.0f32; nb * QK_K];
        quant::dequant(ty, &w, &mut wd);
        let exact: f64 = wd.iter().zip(&y_deq).map(|(a, b)| *a as f64 * b).sum();
        let dot = |s| match ty {
            GgmlType::Q4K => kquant::dot_q4k(s, &w, &y, nb),
            GgmlType::Q5K => kquant::dot_q5k(s, &w, &y, nb),
            GgmlType::Q2K => kquant::dot_q2k(s, &w, &y, nb),
            GgmlType::Q3K => kquant::dot_q3k(s, &w, &y, nb),
            GgmlType::IQ4XS => kquant::dot_iq4xs(s, &w, &y, nb),
            _ => kquant::dot_q6k(s, &w, &y, nb),
        };
        let sc = dot(Simd::Scalar);
        let sv = dot(simd());
        let tol = 1e-4 * wd.iter().zip(&y_deq).map(|(a, b)| (*a as f64 * b).abs()).sum::<f64>() + 1e-4;
        assert!((sc as f64 - exact).abs() < tol, "{:?}: scalare {} vs decodifica {}", ty, sc, exact);
        assert!((sv - sc).abs() as f64 <= tol, "{:?}: simd {} vs scalare {}", ty, sv, sc);
    }
    // IQ4_NL: blocchi da 32 con le attivazioni in Q8_0.
    let mut w: Vec<u8> = (0..nb * 8 * 18).map(|_| byte()).collect();
    for b in 0..nb * 8 {
        w[b * 18..b * 18 + 2].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
    }
    let mut wd = vec![0.0f32; nb * QK_K];
    quant::dequant(GgmlType::IQ4NL, &w, &mut wd);
    let mut q8 = quant::Q8Vec::new(nb * QK_K);
    q8.quantize(&x);
    let x8: Vec<f64> = (0..nb * QK_K).map(|i| q8.d[i / 32] as f64 * q8.q[i] as f64).collect();
    let exact: f64 = wd.iter().zip(&x8).map(|(a, b)| *a as f64 * b).sum();
    let got = kquant::dot_iq4nl(&w, &q8.d, &q8.q);
    let tol = 1e-4 * wd.iter().zip(&x8).map(|(a, b)| (*a as f64 * b).abs()).sum::<f64>() + 1e-4;
    assert!((got as f64 - exact).abs() < tol, "IQ4_NL: {} vs decodifica {}", got, exact);
}

/// File in parte in memoria e modelli divisi: stessi byte dei tensori del file intero.
#[test]
fn gguf_parts_and_shards() {
    let file = tiny_model();
    let g = Gguf::parse(&file).unwrap();
    // Si toglie dalla memoria un tensore in mezzo al file.
    let t = g.tensors.iter().find(|t| t.name == "blk.0.ffn_up.weight").unwrap().clone();
    let (a, b) = (g.file_offset(&t) as usize, (g.file_offset(&t) + t.bytes().unwrap()) as usize);
    let gp = Gguf::parse_parts(file.len() as u64, vec![(0, &file[..a]), (b as u64, &file[b..])]).unwrap();
    for x in &g.tensors {
        let ti = gp.tensor(&x.name).unwrap();
        if x.name == t.name {
            assert!(!gp.in_memory(ti) && gp.tensor_data(ti).is_empty());
        } else {
            assert_eq!(gp.tensor_data(ti), g.tensor_data(x), "{}", x.name);
        }
    }
    // Senza quel tensore il modello denso non si carica (errore, niente panico).
    assert!(Model::load(&gp).is_err());
    // Due pezzi: il secondo ha i suoi tensori nel pezzo 1.
    let mut g2 = Gguf::parse(&file).unwrap();
    let other = Gguf::parse(&file).unwrap();
    let n = g2.tensors.len();
    g2.add_shard(other);
    assert_eq!(g2.tensors.len(), 2 * n);
    assert!(g2.tensors[n..].iter().all(|t| t.shard == 1));
    assert_eq!(g2.tensor_data(&g2.tensors[n]), g.tensor_data(&g.tensors[0]));
}

#[test]
fn immagini_png_jpeg() {
    // Hash FNV-1a dei pixel RGB decodificati da PIL (libjpeg-turbo, zlib): stessi byte.
    fn fnv(b: &[u8]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
    for (file, w, h, hash) in [
        (&include_bytes!("prove/prova-prog.jpg")[..], 47, 31, 0x9caa581775c402adu64),
        (&include_bytes!("prove/prova-adam7.png")[..], 45, 29, 0xafc45389e3237cf2),
    ] {
        let img = crate::immagine::decode(file).unwrap();
        assert_eq!((img.w, img.h), (w, h));
        assert_eq!(fnv(&img.data), hash);
    }
    let b = crate::immagine::base64("data:image/png;base64,aGVsbG8gbW9uZG8=").unwrap();
    assert_eq!(b, b"hello mondo");
}

#[test]
fn visione_dimensioni() {
    use crate::visione::{muse_grid, smart_resize, smart_resize_hf};
    // Muse-Glimmer (llama.cpp muse_glimmer_grid_size, 28 pixel, 1024 token).
    for (w, h, ew, eh) in [(1024, 768, 1008, 756), (4000, 3000, 1008, 756), (768, 1024, 756, 1008), (1920, 1080, 1176, 672), (896, 896, 896, 896), (3000, 500, 2184, 364), (100, 100, 112, 112), (640, 488, 616, 476)] {
        assert_eq!(muse_grid(w, h, 28, 1024), (ew, eh), "{}x{}", w, h);
    }
    // Strata (f32, vettori di prova di image-vectors/smart_resize.expected.txt).
    for (w, h, min, max, ew, eh) in [(1920, 1080, 262144, 1048576, 1344, 768), (4000, 3000, 262144, 1048576, 1152, 864), (64, 48, 0, 0, 64, 64), (517, 389, 8192, 4194304, 512, 384)] {
        assert_eq!(smart_resize(w, h, 32, min, max), (ew, eh));
    }
    // Processore HF di Qwen-VL / llama.cpp (f64, arrotondamento al pari).
    assert_eq!(smart_resize_hf(640, 488, 32, 8192, 2116 * 1024), (640, 480));
    assert_eq!(smart_resize_hf(1024, 768, 32, 8192, 1024 * 1024), (1024, 768));
}

#[test]
fn strumenti_conversazioni() {
    use crate::json::{parse, Json};
    use crate::strumenti::{chat_prompt, Msg, ToolCall};
    // Stessa conversazione resa con i modelli di conversazione originali (jinja2).
    let tools = match parse(
        r#"[{"type": "function", "function": {"name": "get_weather", "description": "Meteo di una città", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Città"}, "days": {"type": "integer"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "list_files", "description": "Elenca i file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]"#,
    )
    .unwrap()
    {
        Json::Arr(a) => a,
        _ => unreachable!(),
    };
    let call = ToolCall { id: "call_1".into(), name: "get_weather".into(), args: parse(r#"{"city": "Roma", "days": 2}"#).unwrap() };
    let msgs = alloc::vec![
        Msg::new("system", "Sei un assistente."),
        Msg::new("user", "Che tempo fa a Roma?"),
        Msg { role: "assistant".into(), calls: alloc::vec![call], ..Default::default() },
        Msg { role: "tool".into(), content: "Sole, 25 gradi".into(), tool_call_id: Some("call_1".into()), ..Default::default() },
        Msg::new("assistant", "A Roma c'è il sole."),
        Msg::new("user", "Grazie"),
    ];
    use crate::strumenti::Effort;
    assert_eq!(chat_prompt("qwen3", &msgs, &tools, Effort::Off), include_str!("prove/strumenti-qwen3.txt"));
    assert_eq!(chat_prompt("qwen4exp", &msgs, &tools, Effort::Off), include_str!("prove/strumenti-qwen4.txt"));
    assert_eq!(chat_prompt("muse-glimmer", &msgs, &tools, Effort::Off), include_str!("prove/strumenti-muse.txt"));
    assert_eq!(chat_prompt("llama", &msgs, &tools, Effort::Off), include_str!("prove/strumenti-llama-tools.txt"));
    // Ragionamento: livello e ragionamento dei turni precedenti.
    let msgs_r = alloc::vec![
        Msg::new("user", "Quanto fa 2+2?"),
        Msg { role: "assistant".into(), content: "4".into(), reasoning: "Somma semplice: 2+2=4.".into(), ..Default::default() },
        Msg::new("user", "E 3+3?"),
    ];
    assert_eq!(chat_prompt("qwen4exp", &msgs_r, &[], Effort::High), include_str!("prove/strumenti-qwen4-think.txt"));
    assert_eq!(chat_prompt("muse-glimmer", &msgs_r, &[], Effort::Medium), include_str!("prove/strumenti-muse-think.txt"));
    assert_eq!(chat_prompt("qwen3", &msgs_r, &[], Effort::Medium), include_str!("prove/strumenti-qwen3-think.txt"));
}

#[test]
fn strumenti_uscita() {
    use crate::json::{parse, Json};
    use crate::strumenti::OutParser;
    let tools = match parse(r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "array"}}}}}]"#).unwrap() {
        Json::Arr(a) => a,
        _ => unreachable!(),
    };
    // Il testo arriva a pezzi qualunque: si spezza a ogni carattere.
    use crate::strumenti::Effort;
    let run_e = |arch: &str, out: &str, tools: &[Json], effort: Effort| {
        let mut p = OutParser::new(arch, tools, effort, 7);
        let (mut shown, mut reason) = (alloc::string::String::new(), alloc::string::String::new());
        for c in out.chars() {
            let (a, b) = p.push(&alloc::string::String::from(c));
            shown.push_str(&a);
            reason.push_str(&b);
        }
        let (a, b) = p.finish();
        shown.push_str(&a);
        reason.push_str(&b);
        (shown, reason, p.calls)
    };
    let run = |arch: &str, out: &str| {
        let (s, _, c) = run_e(arch, out, &tools, Effort::Off);
        (s, c)
    };
    let (s, calls) = run("qwen3", "Controllo.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Roma\", \"days\": 2}}\n</tool_call>");
    assert_eq!(s, "Controllo.\n");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].args.compact(), r#"{"city":"Roma","days":2}"#);
    let (s, calls) = run(
        "qwen4exp",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=units>\n[\"C\", \"F\"]\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=get_weather>\n<parameter=city>\nRoma\n</parameter>\n</function>\n</tool_call>",
    );
    assert_eq!(s, "");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].args.compact(), r#"{"city":"New York","days":3,"units":["C","F"]}"#);
    assert_eq!(calls[1].args.compact(), r#"{"city":"Roma"}"#);
    assert_ne!(calls[0].id, calls[1].id);
    // Muse: ragionamento nascosto, commento visibile, due chiamate in messaggi separati.
    let (s, calls) = run(
        "muse-glimmer",
        " to=self<|message|>Serve il meteo.<|eom|><|start|>assistant to=commentary<|message|>Guardo il meteo.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Roma</atem:parameter>\n<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Milano</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    );
    assert_eq!(s, "Guardo il meteo.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].args.compact(), r#"{"city":"Roma","days":2}"#);
    assert_eq!(calls[1].args.compact(), r#"{"city":"Milano"}"#);
    // Muse: risposta all'utente, nessuna chiamata.
    let (s, calls) = run("muse-glimmer", " to=user<|message|>Ciao!<|eot|>");
    assert_eq!((s.as_str(), calls.len()), ("Ciao!", 0));
    // Ragionamento: Qwen4 (il <think> sta nella domanda), Qwen3 (lo scrive il modello),
    // Muse (messaggi to=self), anche con una chiamata dopo.
    let (s, r, c) = run_e("qwen4exp", "Devo sommare.\n</think>\n\nFa 6.", &[], Effort::High);
    assert_eq!((s.as_str(), r.as_str(), c.len()), ("Fa 6.", "Devo sommare.", 0));
    let (s, r, _) = run_e("qwen3", "<think>\nSomma.\n</think>\n\n6", &[], Effort::Medium);
    assert_eq!((s.as_str(), r.as_str()), ("6", "Somma."));
    let (s, r, c) = run_e("qwen4exp", "Uso lo strumento.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nRoma\n</parameter>\n</function>\n</tool_call>", &tools, Effort::High);
    assert_eq!((s.as_str(), r.as_str(), c.len()), ("", "Uso lo strumento.", 1));
    let (s, r, _) = run_e("muse-glimmer", " to=self<|message|>Penso.<|eom|><|start|>assistant to=user<|message|>Fatto.<|eot|>", &[], Effort::Medium);
    assert_eq!((s.as_str(), r.as_str()), ("Fatto.", "Penso."));
    // Llama 3.1: chiamata in JSON; testo normale invariato.
    let (s, c) = run("llama", "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Roma\"}}");
    assert_eq!((s.as_str(), c.len(), c[0].args.compact().as_str()), ("", 1, r#"{"city":"Roma"}"#));
    let (s, c) = run("llama", "Ciao, come posso aiutarti?");
    assert_eq!((s.as_str(), c.len()), ("Ciao, come posso aiutarti?", 0));
}

#[test]
fn gguf_prima_stringa() {
    // L'architettura si legge anche da un'intestazione troncata.
    use crate::gguf::writer::{write, Meta};
    let b = write(&[("general.architecture", Meta::Str("qwen3".into())), ("general.name", Meta::Str("prova".into()))], &[]);
    assert_eq!(crate::gguf::first_string(&b, "general.architecture").as_deref(), Some("qwen3"));
    assert_eq!(crate::gguf::first_string(&b[..40], "general.name"), None);
}

#[test]
fn file_malformati_senza_panico() {
    // Immagini e GGUF arrivano dalla rete: i casi trovati dalla revisione danno un errore.
    let soi = [0xffu8, 0xd8];
    // DRI di lunghezza 2 (senza dati).
    let dri = [&soi[..], &[0xff, 0xdd, 0x00, 0x02][..]].concat();
    assert!(crate::immagine::decode(&dri).is_err());
    // SOS di lunghezza 2 dopo un SOF.
    let sof = [0xff, 0xc0, 0x00, 0x0b, 8, 0, 8, 0, 8, 1, 1, 0x11, 0];
    let sos = [&soi[..], &sof[..], &[0xff, 0xda, 0x00, 0x02][..]].concat();
    assert!(crate::immagine::decode(&sos).is_err());
    // Tre codici da 1 bit: tabella di Huffman non valida.
    let mut dht = alloc::vec![0xff, 0xc4, 0x00, 3 + 17 + 3, 0x00, 3];
    dht.extend_from_slice(&[0u8; 15]);
    dht.extend_from_slice(&[1, 2, 3]);
    assert!(crate::immagine::decode(&[&soi[..], &dht[..]].concat()).is_err());
    // Due SOF.
    assert!(crate::immagine::decode(&[&soi[..], &sof[..], &sof[..]].concat()).is_err());
    // GGUF: stringa lunga quasi 2^64 e tensore senza dimensioni.
    let mut g = b"GGUF".to_vec();
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&0u64.to_le_bytes());
    g.extend_from_slice(&1u64.to_le_bytes());
    g.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(Gguf::parse(&g).is_err());
    assert_eq!(crate::gguf::first_string(&g, "x"), None);
    let mut g = b"GGUF".to_vec();
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&1u64.to_le_bytes());
    g.extend_from_slice(&0u64.to_le_bytes());
    g.extend_from_slice(&1u64.to_le_bytes());
    g.push(b't');
    g.extend_from_slice(&0u32.to_le_bytes());
    assert!(Gguf::parse(&g).is_err());
}

#[test]
fn bpe_uguale_a_prima() {
    // Il BPE con la coda a priorità dà gli stessi token della versione quadratica di prima,
    // con i vocabolari veri (se i modelli ci sono in build/modelli: si legge solo l'inizio).
    use std::io::Read;
    let mut text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../README.it.md")).unwrap_or_default();
    text.push_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/tokenizer.rs")).unwrap_or_default());
    text.push_str(" 你好世界，这是一个测试。 Ελληνικά русский текст ");
    let mut pieces: Vec<String> = text.split_whitespace().map(|w| format!(" {}", w)).collect();
    for r in ["a", "=", " ", "ab", "\u{4e00}"] {
        pieces.push(r.repeat(3000));
    }
    let mut provati = 0;
    for f in ["Qwen3-0.6B-Q8_0", "qwen2.5-0.5b", "Muse-Glimmer-1.5-30B-INT4-Q4_K", "Qwen4-35B-A3B-Q4_K_S"] {
        let path = format!("{}/../build/modelli/{}.gguf", env!("CARGO_MANIFEST_DIR"), f);
        let Ok(mut file) = std::fs::File::open(&path) else { continue };
        let len = file.metadata().unwrap().len();
        let mut head = vec![0u8; 96 << 20];
        let n = file.read(&mut head).unwrap();
        let mut got = n;
        while got < head.len() {
            match file.read(&mut head[got..]) {
                Ok(0) | Err(_) => break,
                Ok(k) => got += k,
            }
        }
        head.truncate(got);
        let g = Gguf::parse_parts(len, vec![(0, &head[..])]).unwrap();
        let tok = Tokenizer::load(&g).unwrap();
        for p in &pieces {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            tok.bpe_ref(p, &mut a);
            tok.bpe_new(p, &mut b);
            assert_eq!(a, b, "{}: pezzo {:?}", f, &p[..p.len().min(40)]);
        }
        provati += 1;
    }
    eprintln!("BPE confrontato con {} vocabolari", provati);
}

#[test]
fn token_speciali_uguali_a_prima() {
    // La ricerca dei token speciali in una passata trova lo stesso token (posizione, lunghezza,
    // id) della ricerca di prima, con i vocabolari veri se ci sono in build/modelli: testo con
    // token speciali interi, spezzati, prefissi l'uno dell'altro, caratteri non ASCII.
    use std::io::Read;
    let mut base = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/strumenti.rs")).unwrap_or_default();
    base.truncate(base.floor_char_boundary(60_000));
    let mut provati = 0;
    for f in ["Qwen3-0.6B-Q8_0", "qwen2.5-0.5b", "Muse-Glimmer-1.5-30B-INT4-Q4_K", "Qwen4-35B-A3B-Q4_K_S"] {
        let path = format!("{}/../build/modelli/{}.gguf", env!("CARGO_MANIFEST_DIR"), f);
        let Ok(mut file) = std::fs::File::open(&path) else { continue };
        let len = file.metadata().unwrap().len();
        let mut head = vec![0u8; 96 << 20];
        let mut got = 0;
        while got < head.len() {
            match file.read(&mut head[got..]) {
                Ok(0) | Err(_) => break,
                Ok(k) => got += k,
            }
        }
        head.truncate(got);
        let g = Gguf::parse_parts(len, vec![(0, &head[..])]).unwrap();
        let tok = Tokenizer::load(&g).unwrap();
        let specials = tok.special_texts();
        // Testo: pezzi del sorgente alternati a token speciali (uno ogni tanto spezzato a metà
        // o attaccato a un altro), più accenti e ideogrammi.
        let mut text = String::new();
        let mut seed = 12345u64;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n.max(1)
        };
        let mut pos = 0;
        while pos < base.len() {
            let mut end = (pos + 50 + rnd(400)).min(base.len());
            while !base.is_char_boundary(end) {
                end += 1;
            }
            text.push_str(&base[pos..end]);
            pos = end;
            let s = &specials[rnd(specials.len())];
            match rnd(4) {
                0 => text.push_str(&s[..s.floor_char_boundary(s.len() / 2)]),
                1 => {
                    text.push_str(s);
                    text.push_str(&specials[rnd(specials.len())]);
                }
                _ => text.push_str(s),
            }
            text.push_str(" è così 你好 ");
        }
        // Tutti i punti del testo come inizio della ricerca.
        let mut n = 0;
        let mut start = 0;
        while start < text.len() {
            let rest = &text[start..];
            assert_eq!(tok.next_special_new(rest), tok.next_special_ref(rest), "{}: dal byte {}", f, start);
            n += 1;
            start += 1 + rnd(200);
            while !text.is_char_boundary(start.min(text.len())) {
                start += 1;
            }
        }
        eprintln!("{}: {} token speciali, {} ricerche uguali", f, specials.len(), n);
        provati += 1;
    }
    eprintln!("token speciali confrontati con {} vocabolari", provati);
}

#[test]
fn richiesta_grande_in_tempo_lineare() {
    // Richiesta come quella di una sessione lunga di OpenCode (~1 MB, 300 chiamate agli
    // strumenti con i risultati): lettura del JSON e testo della conversazione nei tre formati
    // devono restare in tempo lineare (un passo quadratico qui ferma il ciclo principale di
    // all.llm per minuti, e la rete con lui).
    use crate::json::{self, Json};
    use crate::strumenti::{chat_prompt, Effort, Msg, ToolCall};
    let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/strumenti.rs")).unwrap();
    let mut msgs = alloc::vec![
        Msg { role: "system".into(), content: src[..src.floor_char_boundary(20_000)].into(), ..Default::default() },
        Msg { role: "user".into(), content: "Leggi i file e spiega il codice.".into(), ..Default::default() },
    ];
    let mut body = String::from("{\"model\":\"x\",\"messages\":[");
    for i in 0..300 {
        let piece = &src[src.floor_char_boundary((i * 997) % (src.len() - 4000))..][..3000];
        let piece = &piece[..piece.floor_char_boundary(3000)];
        let id = alloc::format!("call_{}", i);
        let args = json::parse(&alloc::format!("{{\"filePath\":\"/lavoro/file{}.rs\",\"limit\":200}}", i)).unwrap();
        msgs.push(Msg { role: "assistant".into(), calls: alloc::vec![ToolCall { id: id.clone(), name: "read".into(), args }], ..Default::default() });
        msgs.push(Msg { role: "tool".into(), content: piece.into(), tool_call_id: Some(id), name: Some("read".into()), ..Default::default() });
        body.push_str(&alloc::format!("{{\"role\":\"tool\",\"content\":{}}},", Json::Str(piece.into()).dump()));
    }
    body.push_str("{\"role\":\"user\",\"content\":\"ok\"}]}");
    let tools: Vec<Json> = (0..12)
        .map(|i| json::parse(&alloc::format!("{{\"type\":\"function\",\"function\":{{\"name\":\"t{}\",\"description\":{},\"parameters\":{{\"type\":\"object\",\"properties\":{{\"path\":{{\"type\":\"string\"}}}}}}}}}}", i, Json::Str(src[..2000].into()).dump())).unwrap())
        .collect();
    let t0 = std::time::Instant::now();
    let j = json::parse(&body).unwrap();
    let t_json = t0.elapsed().as_secs_f64();
    assert_eq!(j.get("messages").and_then(|m| m.as_arr()).map(|a| a.len()), Some(301));
    for arch in ["muse-glimmer", "qwen3", "qwen4exp"] {
        let t0 = std::time::Instant::now();
        let p = chat_prompt(arch, &msgs, &tools, Effort::default());
        let t = t0.elapsed().as_secs_f64();
        eprintln!("{}: testo della conversazione {} byte in {:.3} s", arch, p.len(), t);
        assert!(t < 5.0, "{}: {:.1} s", arch, t);
    }
    eprintln!("JSON della richiesta: {} byte in {:.3} s", body.len(), t_json);
    assert!(t_json < 5.0, "JSON: {:.1} s", t_json);
}

// --- Programmi WebAssembly: assemblatore WAT ed esecuzione ---

#[test]
fn wat_aritmetica_cicli_e_blocchi() {
    use crate::{programma, wat};
    // Somma 1..n con un ciclo (forma piatta), fattoriale ricorsivo (forma annidata), if/else,
    // br_table, select, memoria con offset, i64 e f64.
    let src = r#"
    (module
      ;; somma di 1..n
      (func $somma (export "somma") (param $n i32) (result i32) (local $i i32) (local $s i32)
        i32.const 1
        local.set $i
        block $fuori
          loop $giro
            local.get $i
            local.get $n
            i32.gt_s
            br_if $fuori
            local.get $s
            local.get $i
            i32.add
            local.set $s
            local.get $i
            i32.const 1
            i32.add
            local.set $i
            br $giro
          end
        end
        local.get $s)
      (func $fatt (param $n i64) (result i64)
        (if (result i64) (i64.le_s (local.get $n) (i64.const 1))
          (then (i64.const 1))
          (else (i64.mul (local.get $n) (call $fatt (i64.sub (local.get $n) (i64.const 1)))))))
      (func (export "fatt10") (result i32) (i32.wrap_i64 (call $fatt (i64.const 10))))
      (func (export "scegli") (param i32) (result i32)
        (block $c (block $b (block $a (br_table $a $b $c (local.get 0))) (return (i32.const 100)))
          (return (i32.const 200)))
        (i32.const 300))
      (func (export "sel") (param i32) (result i32) (select (i32.const 7) (i32.const 9) (local.get 0)))
      (memory 1)
      (data (i32.const 16) "\01\00\00\00\2a\00\00\00")
      (func (export "mem") (result i32)
        (i32.store offset=8 (i32.const 16) (i32.add (i32.load (i32.const 16)) (i32.load offset=4 (i32.const 16))))
        (i32.load offset=8 (i32.const 16)))
      (func (export "radice") (result i32) (i32.trunc_f64_s (f64.sqrt (f64.const 1764))))
      (global $g (mut i32) (i32.const 5))
      (func (export "glob") (result i32) (global.set $g (i32.mul (global.get $g) (i32.const 3))) (global.get $g)))
    "#;
    let wasm = wat::assemble(src).unwrap();
    assert_eq!(programma::call_i32(&wasm, "somma", &[100]).unwrap(), 5050);
    assert_eq!(programma::call_i32(&wasm, "fatt10", &[]).unwrap(), 3628800);
    assert_eq!(programma::call_i32(&wasm, "scegli", &[0]).unwrap(), 100);
    assert_eq!(programma::call_i32(&wasm, "scegli", &[1]).unwrap(), 200);
    assert_eq!(programma::call_i32(&wasm, "scegli", &[7]).unwrap(), 300);
    assert_eq!(programma::call_i32(&wasm, "sel", &[1]).unwrap(), 7);
    assert_eq!(programma::call_i32(&wasm, "sel", &[0]).unwrap(), 9);
    assert_eq!(programma::call_i32(&wasm, "mem", &[]).unwrap(), 43);
    assert_eq!(programma::call_i32(&wasm, "radice", &[]).unwrap(), 42);
    assert_eq!(programma::call_i32(&wasm, "glob", &[]).unwrap(), 15);
}

#[test]
fn wat_errori_con_riga() {
    use crate::wat;
    let e = wat::assemble("(module\n  (func (export \"run\")\n    i32.addd))").unwrap_err();
    assert!(e.starts_with("riga 3,") && e.contains("i32.addd"), "{}", e);
    let e = wat::assemble("(module (func (local.get $x)))").unwrap_err();
    assert!(e.contains("$x non definita"), "{}", e);
    let e = wat::assemble("(module (func (br $nessuno)))").unwrap_err();
    assert!(e.contains("$nessuno"), "{}", e);
    assert!(wat::assemble("(module (func)").unwrap_err().contains("non chiusa"));
    assert!(wat::assemble("(module (data (i32.const 0) \"x))").unwrap_err().contains("stringa non chiusa"));
}

/// Servizi finti per le prove dei programmi.
struct FakeHost {
    data: std::collections::BTreeMap<String, Vec<u8>>,
    prompts: Vec<String>,
}

impl crate::programma::Host for FakeHost {
    fn as_any(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn now(&mut self) -> i64 {
        1_800_000_000
    }
    fn chat(&mut self, prompt: &str) -> Result<String, String> {
        self.prompts.push(String::from(prompt));
        Ok(format!("Risposta a: {}", prompt))
    }
    fn get(&mut self, key: &str) -> Option<Vec<u8>> {
        self.data.get(key).cloned()
    }
    fn set(&mut self, key: &str, value: &[u8]) -> Result<(), String> {
        self.data.insert(String::from(key), value.to_vec());
        Ok(())
    }
}

#[test]
fn programma_con_le_funzioni_di_sistema() {
    use crate::{programma, wat};
    // Contatore delle esecuzioni salvato con set/get, una domanda al modello, registro e risultato.
    let src = r#"
    (module
      (import "allm" "log" (func $log (param i32 i32)))
      (import "allm" "chat" (func $chat (param i32 i32 i32 i32) (result i32)))
      (import "allm" "get" (func $get (param i32 i32 i32 i32) (result i32)))
      (import "allm" "set" (func $set (param i32 i32 i32 i32) (result i32)))
      (import "allm" "result" (func $result (param i32 i32)))
      (import "allm" "now" (func $now (result i64)))
      (memory (export "memory") 1)
      (data (i32.const 0) "conto")
      (data (i32.const 16) "Ciao, come stai?")
      (data (i32.const 48) "inizio")
      (func (export "run") (local $n i32) (local $len i32)
        (call $log (i32.const 48) (i32.const 6))
        ;; contatore: 4 byte alla chiave "conto" (assente la prima volta)
        (if (i32.lt_s (call $get (i32.const 0) (i32.const 5) (i32.const 64) (i32.const 4)) (i32.const 0))
          (then (i32.store (i32.const 64) (i32.const 0))))
        (i32.store (i32.const 64) (i32.add (i32.load (i32.const 64)) (i32.const 1)))
        (drop (call $set (i32.const 0) (i32.const 5) (i32.const 64) (i32.const 4)))
        ;; domanda al modello, risposta in 1024..
        (local.set $len (call $chat (i32.const 16) (i32.const 16) (i32.const 1024) (i32.const 512)))
        (if (i32.ge_s (local.get $len) (i32.const 0))
          (then (call $result (i32.const 1024) (local.get $len))))
        (if (i64.eqz (call $now)) (then unreachable))))
    "#;
    let wasm = wat::assemble(src).unwrap();
    programma::check(&wasm).unwrap();
    let mut host: Box<dyn programma::Host> = Box::new(FakeHost { data: Default::default(), prompts: Vec::new() });
    for volta in 1..=3u32 {
        let (out, h) = programma::run(&wasm, host, 10_000_000);
        host = h;
        assert!(out.error.is_none(), "{:?}", out.error);
        assert_eq!(out.log, "inizio\n");
        assert_eq!(out.result.as_deref(), Some("Risposta a: Ciao, come stai?"));
        assert_eq!(out.chats, 1);
        assert!(out.fuel_used > 0);
        let _ = volta;
    }
    // Il contatore è a 3 dopo tre esecuzioni: lo si legge con un programma che lo restituisce.
    let lettore = r#"(module
      (import "allm" "get" (func $get (param i32 i32 i32 i32) (result i32)))
      (import "allm" "result" (func $result (param i32 i32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "conto")
      (func (export "run")
        (drop (call $get (i32.const 0) (i32.const 5) (i32.const 64) (i32.const 4)))
        ;; una cifra ASCII: '0' + conto
        (i32.store8 (i32.const 100) (i32.add (i32.const 48) (i32.load (i32.const 64))))
        (call $result (i32.const 100) (i32.const 1))))"#;
    let (out, _) = programma::run(&wat::assemble(lettore).unwrap(), host, 1_000_000);
    assert_eq!(out.result.as_deref(), Some("3"));
}

#[test]
fn programma_limiti() {
    use crate::{programma, wat};
    let host = || -> Box<dyn programma::Host> { Box::new(FakeHost { data: Default::default(), prompts: Vec::new() }) };
    // Ciclo infinito: si ferma per il carburante.
    let ciclo = wat::assemble("(module (memory (export \"memory\") 1) (func (export \"run\") (loop $l (br $l))))").unwrap();
    let (out, _) = programma::run(&ciclo, host(), 1_000_000);
    assert!(out.error.as_deref().unwrap_or("").contains("limite di calcolo"), "{:?}", out.error);
    // Accesso fuori dalla memoria.
    let fuori = wat::assemble("(module (memory (export \"memory\") 1) (func (export \"run\") (drop (i32.load (i32.const 70000)))))").unwrap();
    let (out, _) = programma::run(&fuori, host(), 1_000_000);
    assert!(out.error.is_some());
    // Memoria oltre il limite: memory.grow restituisce -1.
    let cresci = wat::assemble(
        "(module (import \"allm\" \"result\" (func $r (param i32 i32))) (memory (export \"memory\") 1)
          (func (export \"run\") (if (i32.lt_s (memory.grow (i32.const 1000)) (i32.const 0)) (then (call $r (i32.const 0) (i32.const 1))))))",
    )
    .unwrap();
    let (out, _) = programma::run(&cresci, host(), 1_000_000);
    assert!(out.error.is_none(), "{:?}", out.error);
    assert!(out.result.is_some(), "memory.grow oltre 16 MiB doveva fallire");
    // Import sconosciuti ed export mancanti.
    let altro = wat::assemble("(module (import \"env\" \"x\" (func)) (memory (export \"memory\") 1) (func (export \"run\")))").unwrap();
    assert!(programma::check(&altro).unwrap_err().contains("sconosciuto"));
    let senza_run = wat::assemble("(module (memory (export \"memory\") 1))").unwrap();
    assert!(programma::check(&senza_run).unwrap_err().contains("run"));
}

#[test]
fn programma_esempi_delle_istruzioni() {
    use crate::programma;
    // Gli esempi dati al modello devono assemblarsi e girare.
    let mut esempi = Vec::new();
    let mut rest = programma::PROMPT;
    while let Some(p) = rest.find("```wat\n") {
        let after = &rest[p + 7..];
        let e = after.find("```").unwrap();
        esempi.push(after[..e].to_string());
        rest = &after[e + 3..];
    }
    assert_eq!(esempi.len(), 2);
    let mut host: Box<dyn programma::Host> = Box::new(FakeHost { data: Default::default(), prompts: Vec::new() });
    let wasm = programma::build(&esempi[0]).unwrap();
    let (out, h) = programma::run(&wasm, host, 10_000_000);
    host = h;
    assert!(out.error.is_none(), "{:?}", out.error);
    assert_eq!(out.result.as_deref(), Some("Risposta a: Write a short motivational phrase."));
    assert_eq!(programma::name_of(&esempi[0]).as_deref(), Some("Daily motto"));
    let wasm = programma::build(&esempi[1]).unwrap();
    for n in 1..=12 {
        let (out, h) = programma::run(&wasm, host, 10_000_000);
        host = h;
        assert!(out.error.is_none(), "{:?}", out.error);
        assert_eq!(out.result.unwrap(), format!("Runs so far: {}", n));
    }
    // $itoa con numeri negativi e grandi, nel preludio.
    let body = r#"(func (export "run") (local $p i32)
      (local.set $p (call $itoa (i64.const -9876543210) (i32.const 4096)))
      (local.set $p (call $copy (local.get $p) (i32.const 1024) (call $strlen (i32.const 1024))))
      (local.set $p (call $itoa (i64.const 0) (local.get $p)))
      (call $result (i32.const 4096) (i32.sub (local.get $p) (i32.const 4096))))
      (data (i32.const 1024) " e \00")"#;
    let (out, _) = programma::run(&programma::build(body).unwrap(), host, 10_000_000);
    assert_eq!(out.result.as_deref(), Some("-9876543210 e 0"));
    // Estrazione dalla risposta del modello e righe degli errori riferite al corpo.
    let reply = "Ecco il programma:\n```wat\n;; name: Prova\n(func (export \"run\"))\n```\nFatto.";
    assert_eq!(programma::extract_code(reply).as_deref(), Some(";; name: Prova\n(func (export \"run\"))"));
    let e = programma::build("(func (export \"run\")\n  i32.const 1\n  i32.ad)").unwrap_err();
    assert!(e.starts_with("riga 3,"), "{}", e);
}

#[test]
fn domanda_a_blocchi_uguale_a_un_token_alla_volta() {
    use crate::model::Input;
    let file = tiny_model();
    let g = Gguf::parse(&file).unwrap();
    let m = Model::load(&g).unwrap();
    let tokens: Vec<u32> = (0..45u32).map(|i| (i * 7 + 3) % 50).collect();
    for par in [&Serial as &dyn crate::Parallel, &StdThreads(4)] {
        let n = par.threads();
        let mut a = State::new(&m.cfg, 64, n);
        for &t in &tokens {
            m.forward(&mut a, t, par, simd()).unwrap();
        }
        // Blocchi di lunghezze diverse (uno, pieno, resto): stessi conti, stessi logit al bit.
        let mut b = State::new(&m.cfg, 64, n);
        for chunk in [&tokens[..1], &tokens[1..33], &tokens[33..]] {
            let inputs: Vec<Input> = chunk.iter().map(|&t| Input::Token(t)).collect();
            m.forward_batch(&mut b, &inputs, m.cfg.n_layer, true, par, simd()).unwrap();
        }
        assert_eq!(a.pos, b.pos);
        assert!(a.logits == b.logits, "{} thread: logit diversi", n);
        // Solo il primo strato (motori misti): stato residuo di ogni token uguale.
        let mut c = State::new(&m.cfg, 64, n);
        let mut d = State::new(&m.cfg, 64, n);
        let inputs: Vec<Input> = tokens[..20].iter().map(|&t| Input::Token(t)).collect();
        m.forward_batch(&mut d, &inputs, 1, false, par, simd()).unwrap();
        for (i, &t) in tokens[..20].iter().enumerate() {
            m.forward_head(&mut c, t, 1, par, simd()).unwrap();
            assert!(c.hidden() == d.batch_hidden(i, m.cfg.n_embd), "{} thread: stato residuo del token {} diverso", n, i);
        }
        // Blocco troppo lungo: errore, nessun panico.
        let long: Vec<Input> = (0..40).map(|i| Input::Token(i % 50)).collect();
        assert!(m.forward_batch(&mut State::new(&m.cfg, 64, n), &long, m.cfg.n_layer, true, par, simd()).is_err());
    }
}

#[test]
fn modello_diviso_fra_due_stati_uguale_al_modello_intero() {
    // Come due PC del cluster: i primi strati in uno stato, gli altri in un secondo stato con
    // la cache KV solo per i suoi strati, lo stato residuo passato dall'uno all'altro. Stessi
    // logit al bit del modello intero, un token alla volta e a blocchi, per ogni punto di taglio.
    use crate::model::Input;
    let file = tiny_model();
    let g = Gguf::parse(&file).unwrap();
    let m = Model::load(&g).unwrap();
    let (n, e) = (m.cfg.n_layer, m.cfg.n_embd);
    assert!(n >= 2, "il modello di prova deve avere almeno due strati");
    let tokens: Vec<u32> = (0..45u32).map(|i| (i * 7 + 3) % 50).collect();
    for par in [&Serial as &dyn crate::Parallel, &StdThreads(4)] {
        let th = par.threads();
        let mut a = State::new(&m.cfg, 64, th);
        for &t in &tokens {
            m.forward(&mut a, t, par, simd()).unwrap();
        }
        for cut in 1..n {
            let mut head = State::with_range(&m.cfg, 64, th, 0, cut);
            let mut tail = State::with_range(&m.cfg, 64, th, cut, n);
            assert!(tail.kv_bytes() < a.kv_bytes(), "la seconda parte non deve avere la cache di tutti gli strati");
            for &t in &tokens {
                m.forward_layers_in(&mut head, Input::Token(t), 0, cut, par, simd()).unwrap();
                let x = head.hidden().to_vec();
                m.forward_layers_in(&mut tail, Input::Embd(&x), cut, n, par, simd()).unwrap();
                m.output_logits(&mut tail, par, simd());
            }
            assert!(a.logits == tail.logits, "{} thread, taglio allo strato {}: logit diversi un token alla volta", th, cut);
            let mut hb = State::with_range(&m.cfg, 64, th, 0, cut);
            let mut tb = State::with_range(&m.cfg, 64, th, cut, n);
            for chunk in [&tokens[..1], &tokens[1..33], &tokens[33..]] {
                let inputs: Vec<Input> = chunk.iter().map(|&t| Input::Token(t)).collect();
                m.forward_batch_range(&mut hb, &inputs, 0, cut, false, par, simd()).unwrap();
                let states: Vec<Vec<f32>> = (0..chunk.len()).map(|i| hb.batch_hidden(i, e).to_vec()).collect();
                let ins: Vec<Input> = states.iter().map(|s| Input::Embd(s)).collect();
                m.forward_batch_range(&mut tb, &ins, cut, n, true, par, simd()).unwrap();
            }
            assert!(a.logits == tb.logits, "{} thread, taglio allo strato {}: logit diversi a blocchi", th, cut);
            // Dopo il primo strato servono gli stati residui, non i token.
            assert!(m.forward_layers_in(&mut State::with_range(&m.cfg, 64, th, cut, n), Input::Token(1), cut, n, par, simd()).is_err());
        }
    }
}

#[test]
fn modello_diviso_fra_tre_pc_con_letture_parziali() {
    // Come tre PC del cluster, ognuno con in memoria solo le parti del file che gli servono
    // (`skip_ranges_for`, poi `Gguf::parse_parts` e `Model::load_range`): il primo con
    // l'embedding e gli strati 0-1, il secondo con gli strati 2-3, l'ultimo con lo strato 4 e
    // l'uscita. Stessi logit al bit del modello intero, un token alla volta e a blocchi.
    use crate::model::{skip_ranges_for, Input};
    for tied in [false, true] {
        let file = tiny_model_n(5, tied);
        let len = file.len() as u64;
        let g = Gguf::parse(&file).unwrap();
        let m = Model::load(&g).unwrap();
        let (n, e) = (m.cfg.n_layer, m.cfg.n_embd);
        let cuts = [(0usize, 2usize), (2, 4), (4, n)];
        let mut parts: Vec<Vec<(u64, &[u8])>> = Vec::new();
        for &(a, z) in &cuts {
            let skip = skip_ranges_for(&g, len, a, z);
            assert!(!skip.is_empty(), "parte {}-{}: niente da lasciare sul disco", a, z);
            let mut keep = Vec::new();
            let mut at = 0u64;
            for (x, y) in skip {
                if x > at {
                    keep.push((at, &file[at as usize..x as usize]));
                }
                at = at.max(y);
            }
            if at < len {
                keep.push((at, &file[at as usize..]));
            }
            parts.push(keep);
        }
        let gs: Vec<Gguf> = parts.into_iter().map(|p| Gguf::parse_parts(len, p).unwrap()).collect();
        let ms: Vec<Model> = gs.iter().zip(cuts).map(|(g, (a, z))| Model::load_range(g, Some((a, z))).unwrap()).collect();
        // Nel PC di mezzo niente embedding né uscita, e niente strati degli altri.
        let mid = &gs[1];
        assert!(!mid.in_memory(mid.tensor("token_embd.weight").unwrap()), "embedding letto nel PC di mezzo");
        assert!(!mid.in_memory(mid.tensor("blk.0.attn_q.weight").unwrap()), "strato 0 letto nel PC di mezzo");
        assert!(mid.in_memory(mid.tensor("blk.3.ffn_down.weight").unwrap()));
        if !tied {
            assert!(!mid.in_memory(mid.tensor("output.weight").unwrap()));
            assert!(!gs[0].in_memory(gs[0].tensor("output.weight").unwrap()));
            assert!(!gs[2].in_memory(gs[2].tensor("token_embd.weight").unwrap()), "embedding letto nell'ultimo PC senza uscita legata");
        }
        // Un modello con strati assenti non deve poter calcolare quegli strati per sbaglio.
        assert!(ms[1].layers[0].wq.data.is_empty() && !ms[1].layers[2].wq.data.is_empty());
        let tokens: Vec<u32> = (0..40u32).map(|i| (i * 11 + 5) % 50).collect();
        let par = &StdThreads(3) as &dyn crate::Parallel;
        let th = par.threads();
        let mut full = State::new(&m.cfg, 64, th);
        for &t in &tokens {
            m.forward(&mut full, t, par, simd()).unwrap();
        }
        let mut st: Vec<State> = cuts.iter().map(|&(a, z)| State::with_range(&m.cfg, 64, th, a, z)).collect();
        for &t in &tokens {
            ms[0].forward_layers_in(&mut st[0], Input::Token(t), 0, 2, par, simd()).unwrap();
            let x = st[0].hidden().to_vec();
            ms[1].forward_layers_in(&mut st[1], Input::Embd(&x), 2, 4, par, simd()).unwrap();
            let x = st[1].hidden().to_vec();
            ms[2].forward_layers_in(&mut st[2], Input::Embd(&x), 4, n, par, simd()).unwrap();
            ms[2].output_logits(&mut st[2], par, simd());
        }
        assert!(full.logits == st[2].logits, "uscita legata {}: logit diversi un token alla volta", tied);
        let mut sb: Vec<State> = cuts.iter().map(|&(a, z)| State::with_range(&m.cfg, 64, th, a, z)).collect();
        for chunk in [&tokens[..7], &tokens[7..39], &tokens[39..]] {
            let ins: Vec<Input> = chunk.iter().map(|&t| Input::Token(t)).collect();
            ms[0].forward_batch_range(&mut sb[0], &ins, 0, 2, false, par, simd()).unwrap();
            let s0: Vec<f32> = sb[0].batch_hidden_all(0, chunk.len(), e).to_vec();
            let ins: Vec<Input> = s0.chunks(e).map(Input::Embd).collect();
            ms[1].forward_batch_range(&mut sb[1], &ins, 2, 4, false, par, simd()).unwrap();
            let s1: Vec<f32> = sb[1].batch_hidden_all(0, chunk.len(), e).to_vec();
            let ins: Vec<Input> = s1.chunks(e).map(Input::Embd).collect();
            ms[2].forward_batch_range(&mut sb[2], &ins, 4, n, true, par, simd()).unwrap();
        }
        assert!(full.logits == sb[2].logits, "uscita legata {}: logit diversi a blocchi", tied);
    }
}

#[test]
fn modello_in_tre_file_diviso_fra_tre_pc() {
    // Modello in tre pezzi (solo il primo con i metadati, `output.weight` nell'ultimo), diviso
    // fra tre PC che da ogni pezzo leggono solo le loro parti (`skip_ranges_keep` con il numero
    // di strati del primo pezzo e l'uscita legata vista su tutti i pezzi): stessi logit al bit
    // del modello intero letto da un file solo.
    use crate::model::{skip_ranges_keep, Input, Keep};
    for tied in [false, true] {
        let whole = tiny_model_n(5, tied);
        let gw = Gguf::parse(&whole).unwrap();
        let m = Model::load(&gw).unwrap();
        let n = m.cfg.n_layer;
        let files = tiny_model_parts(5, tied, 3);
        assert_eq!(files.len(), 3);
        let heads: Vec<Gguf> = files.iter().map(|f| Gguf::parse(f).unwrap()).collect();
        assert!(heads[1].get_str("general.architecture").is_none(), "metadati nei pezzi dopo il primo");
        let has_out = heads.iter().any(|h| h.tensor("output.weight").is_some());
        assert_eq!(has_out, !tied);
        let cuts = [(0usize, 2usize), (2, 4), (4, n)];
        let mut models: Vec<Model> = Vec::new();
        let mut kept = [0u64; 3];
        let ggufs: Vec<Gguf> = cuts
            .iter()
            .enumerate()
            .map(|(pc, &(a, z))| {
                let k = Keep { first: a, end: z, n_layer: n, tied: !has_out };
                let mut merged: Option<Gguf> = None;
                for (f, h) in files.iter().zip(&heads) {
                    let len = f.len() as u64;
                    let mut keep = Vec::new();
                    let mut at = 0u64;
                    for (x, y) in skip_ranges_keep(h, len, &k) {
                        if x > at {
                            keep.push((at, &f[at as usize..x as usize]));
                        }
                        at = at.max(y);
                    }
                    if at < len {
                        keep.push((at, &f[at as usize..]));
                    }
                    kept[pc] += keep.iter().map(|p| p.1.len() as u64).sum::<u64>();
                    let g = Gguf::parse_parts(len, keep).unwrap();
                    match merged.as_mut() {
                        None => merged = Some(g),
                        Some(m0) => m0.add_shard(g),
                    }
                }
                merged.unwrap()
            })
            .collect();
        let total: u64 = files.iter().map(|f| f.len() as u64).sum();
        for (pc, b) in kept.iter().enumerate() {
            assert!(*b < total * 3 / 4, "PC {}: letti {} byte su {}", pc, b, total);
        }
        for (g, &(a, z)) in ggufs.iter().zip(&cuts) {
            models.push(Model::load_range(g, Some((a, z))).unwrap());
        }
        let tokens: Vec<u32> = (0..30u32).map(|i| (i * 13 + 2) % 50).collect();
        let par = &StdThreads(3) as &dyn crate::Parallel;
        let th = par.threads();
        let mut full = State::new(&m.cfg, 64, th);
        for &t in &tokens {
            m.forward(&mut full, t, par, simd()).unwrap();
        }
        let mut st: Vec<State> = cuts.iter().map(|&(a, z)| State::with_range(&m.cfg, 64, th, a, z)).collect();
        for &t in &tokens {
            models[0].forward_layers_in(&mut st[0], Input::Token(t), 0, 2, par, simd()).unwrap();
            let x = st[0].hidden().to_vec();
            models[1].forward_layers_in(&mut st[1], Input::Embd(&x), 2, 4, par, simd()).unwrap();
            let x = st[1].hidden().to_vec();
            models[2].forward_layers_in(&mut st[2], Input::Embd(&x), 4, n, par, simd()).unwrap();
            models[2].output_logits(&mut st[2], par, simd());
        }
        assert!(full.logits == st[2].logits, "uscita legata {}: logit diversi", tied);
    }
}

#[test]
fn autoverifica_dei_prodotti_simd() {
    // Sul PC delle prove c'è almeno AVX2; AVX-512 solo se la CPU lo ha.
    assert_eq!(quant::self_test(Simd::Scalar), Ok(()));
    assert_eq!(quant::self_test(simd()), Ok(()));
    if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni")
    {
        assert_eq!(quant::self_test(Simd::Avx512), Ok(()));
    }
}
