//! Catalogo dei modelli: Hugging Face (ricerca e file GGUF), registro Ollama
//! (elenco curato) e valutazione della compatibilità con l'hardware.

use super::http::json_escape;
use crate::json::{self, Json};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Architetture che il motore sa eseguire (con tokenizer BPE come Qwen e Llama 3).
pub fn arch_supported(arch: &str) -> bool {
    matches!(arch, "llama" | "qwen2" | "qwen3" | "qwen4exp" | "muse-glimmer")
}

/// Formato di quantizzazione dal nome del file (convenzione di llama.cpp).
pub fn quant_from_name(name: &str) -> Option<&'static str> {
    let up = name.to_ascii_uppercase();
    // Dal più specifico al più generico (BF16 prima di F16, Q4_K_M prima di Q4_K).
    const ALL: [&str; 47] = [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
        "Q2_K_XL", "Q2_K_L", "Q2_K_S", "Q2_K", "Q3_K_XL", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_XL", "Q4_K_S", "Q4_K_M",
        "Q4_K_L", "Q5_K_XL", "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q6_K_XL", "Q6_K_L", "Q6_K_S", "Q6_K", "Q8_K_XL", "Q8_0", "Q4_0",
        "Q4_1", "Q5_0", "Q5_1", "MXFP4", "NVFP4", "BF16", "F16", "F32", "Q4_K", "Q5_K", "Q3_K", "Q2_0",
    ];
    ALL.iter().find(|q| up.contains(*q)).copied()
}

pub fn quant_supported(q: &str) -> bool {
    matches!(
        q,
        "Q4_K_S" | "Q4_K_M" | "Q4_K_L" | "Q4_K" | "Q5_K_S" | "Q5_K_M" | "Q5_K_L" | "Q5_K_XL" | "Q5_K" | "Q6_K" | "Q6_K_S"
            | "Q6_K_L" | "Q6_K_XL" | "Q8_0" | "Q8_K_XL" | "Q4_0" | "Q4_1" | "Q5_0" | "Q5_1" | "BF16" | "F16" | "F32"
            | "Q2_K" | "Q2_K_S" | "Q3_K" | "Q3_K_S" | "Q3_K_M" | "Q3_K_L" | "IQ4_XS" | "IQ4_NL" | "Q4_K_XL"
    )
}

/// Byte della tabella a n-grammi di Qwen4 (`per_layer_token_embd`, 128 × 160 003 584) nei tipi
/// usati dalle build pubblicate: Q4_0/IQ4_NL, Q4_1, Q5_0, Q5_1, Q8_0, BF16.
const QWEN4_TABLES: [u64; 6] = [11_520_258_048, 12_800_286_720, 14_080_315_392, 15_360_344_064, 21_760_487_424, 40_960_917_504];

/// Stima della tabella di Qwen4: un pezzo che contiene solo la tabella (unsloth, ISTA) dà il
/// valore esatto; altrimenti dal formato del nome (scelte di bartowski e lmstudio: Q5_0 per
/// le Q4_K, Q5_1 per le Q5_K, Q8_0 per Q6_K e Q8_0); nel dubbio la più piccola.
fn qwen4_table(quant: Option<&str>, parts: &[u64]) -> u64 {
    if let Some(&t) = parts.iter().find_map(|&p| QWEN4_TABLES.iter().find(|&&t| p >= t && p - t < (64 << 20))) {
        return t;
    }
    match quant.unwrap_or("") {
        "Q4_1" => QWEN4_TABLES[1],
        q if q.starts_with("Q4_K") => QWEN4_TABLES[2],
        q if q.starts_with("Q5_K") => QWEN4_TABLES[3],
        q if q.starts_with("Q6_K") || q == "Q8_0" => QWEN4_TABLES[4],
        "BF16" | "F16" => QWEN4_TABLES[5],
        _ => QWEN4_TABLES[0],
    }
}

pub struct Compat {
    pub ok: bool,
    pub reason: String,
    /// Lo stesso motivo in inglese (campo "motivo_en" per la pagina in inglese).
    pub reason_en: String,
}

impl Compat {
    fn set(&mut self, it: &str, en: &str) {
        self.reason = String::from(it);
        self.reason_en = String::from(en);
    }
}

/// Il modello (file di `size` byte) può girare su questa macchina?
pub fn compat(arch: Option<&str>, quant: Option<&str>, size: u64) -> Compat {
    compat_parts(arch, quant, &[size])
}

/// Come `compat`, per un modello in uno o più file (le dimensioni dei pezzi).
pub fn compat_parts(arch: Option<&str>, quant: Option<&str>, parts: &[u64]) -> Compat {
    let size: u64 = parts.iter().sum();
    let info = crate::sysinfo::get();
    // Con l'archivio sull'SSD il modello in uso si toglie prima di leggere il nuovo: torna
    // libera anche la sua memoria.
    let ssd_free = crate::disco::archive_free();
    let largest = if ssd_free.is_some() { crate::ai::largest_after_unload() } else { crate::phys::stats().1 };
    // Qwen4 con l'archivio sull'SSD: la tabella a n-grammi resta sul disco (si legge per righe).
    let table = if arch == Some("qwen4exp") && ssd_free.is_some() { qwen4_table(quant, parts) } else { 0 };
    // In RAM: il file (senza la tabella che resta sull'SSD) + cache KV (contesto 8192) + margine;
    // lo stato di Qwen4 è piccolo.
    let need = if arch == Some("qwen4exp") { size - table.min(size) + (1u64 << 30) } else { size + size / 10 + (1u64 << 30) };
    // GiB con la virgola decimale in italiano, il punto in inglese.
    let gib_en = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64);
    let gib = |b: u64| gib_en(b).replace('.', ",");
    // Byte letti per token: tutto il file per i modelli densi; Qwen4-35B-A3B (a esperti, con la
    // tabella a n-grammi) ne legge circa l'8% (3,3 miliardi di parametri attivi su ~55).
    let per_token = if arch == Some("qwen4exp") { size as f64 * 0.08 } else { size as f64 };
    let tps = if size > 0 { info.mem_bw_gbs * 0.8 / (per_token / 1e9) } else { 0.0 };
    // (italiano, inglese)
    let mut reasons: Vec<(String, String)> = Vec::new();
    match arch {
        Some(a) if !arch_supported(a) => reasons.push((format!("architettura {} non ancora supportata", a), format!("architecture {} not supported yet", a))),
        _ => {}
    }
    match quant {
        Some(q) if !quant_supported(q) => reasons.push((format!("formato {} non ancora supportato", q), format!("format {} not supported yet", q))),
        None => reasons.push((String::from("formato non riconosciuto dal nome"), String::from("format not recognized from the name"))),
        _ => {}
    }
    if need > largest {
        reasons.push((
            format!("servono circa {} di RAM, disponibili {} in un blocco unico", gib(need), gib(largest)),
            format!("needs about {} of RAM, {} available in one block", gib_en(need), gib_en(largest)),
        ));
    }
    if let Some(free) = ssd_free {
        if size > free {
            reasons.push((
                format!("spazio insufficiente sull'SSD: servono {}, liberi {}", gib(size), gib(free)),
                format!("not enough space on the SSD: needs {}, {} free", gib_en(size), gib_en(free)),
            ));
        }
    }
    let ok = reasons.is_empty();
    // Sulla GPU AMD: formati Q8_0, Q4_K (con Q6_K) e almeno 512 posizioni di cache KV.
    // Qwen4 (qwen4exp) per ora gira solo sulla CPU.
    let gpu_quant = matches!(quant, Some("Q8_0" | "Q4_K_M" | "Q4_K_S" | "Q4_K" | "Q6_K")) && arch != Some("qwen4exp");
    // Stima: tutto nella VRAM, oppure gli ultimi strati sulla GPU e gli altri sulla CPU
    // (il tempo per token è la somma delle due parti).
    let gpu = match crate::amdgpu::model_vram() {
        Some(v) if gpu_quant && size + size / 20 + (256 << 20) <= v => Some((true, (130e9 / size.max(1) as f64).min(150.0))),
        Some(v) if gpu_quant && size > 0 => {
            let on_gpu = (v as f64 * 0.85).min(size as f64);
            let secs = on_gpu / 130e9 + (size as f64 - on_gpu) / (info.mem_bw_gbs.max(1.0) * 0.8e9);
            Some((false, 1.0 / secs)).filter(|_| on_gpu > size as f64 * 0.3)
        }
        _ => None,
    };
    // GPU NVIDIA pronta: VRAM per i modelli (libera + quella del modello caricato, che si
    // toglie) e banda misurata; nei programmi ~85 % della banda. Qwen4 legge per token circa
    // il 15 % dei pesi senza la tabella; i modelli densi tutti. Stime rispetto ai valori
    // misurati sulla 4090: qwen3:8b 136 (145), qwen3:32b 39 (39,5), Qwen4 Q4_K_S 108 (107).
    let nv = match (crate::nvidia::llm_ready(), crate::nvidia::page_info(), crate::nvidia::vram_gbs()) {
        (true, Some(pi), bw) if bw > 0.0 => {
            let room = pi.vram_free.unwrap_or(0) + pi.vram_model;
            let weights = size - table.min(size);
            let fits = weights + weights / 14 + (512u64 << 20) <= room;
            let per = if arch == Some("qwen4exp") { weights as f64 * 0.15 } else { weights as f64 };
            // Più un tempo fisso per token (lanci e barriere): ~1 ms nei modelli densi, ~5 ms
            // per i 757 lanci di Qwen4.
            let fixed = if arch == Some("qwen4exp") { 5e-3 } else { 1e-3 };
            fits.then(|| 1.0 / (per.max(1.0) / (bw * 0.85e9) + fixed))
        }
        _ => None,
    };
    // Formati dei programmi NVIDIA: Q8_0, Q4_K (con Q6_K nelle build Q4_K_M), Q6_K, F16; per
    // Qwen4 solo Q4_K e Q8_0.
    let k_ok = |q: &str| q.starts_with("Q4_K") || q.starts_with("Q5_K") || q.starts_with("Q2_K") || q.starts_with("Q3_K") || q == "IQ4_XS";
    let nv_ok = match quant {
        Some(q) if arch == Some("qwen4exp") => k_ok(q) || q == "Q8_0",
        Some(q) => k_ok(q) || q.starts_with("Q6_K") || q == "Q8_0" || q == "F16",
        None => false,
    };
    let (reason, reason_en) = if ok {
        if arch.is_none() {
            (String::from("probabilmente compatibile (architettura da verificare)"), String::from("probably compatible (architecture to be checked)"))
        } else if let (Some(g), true) = (nv, nv_ok) {
            (
                format!(
                    "compatibile, circa {:.0} token/s sulla GPU NVIDIA ({:.0} su CPU){}",
                    g,
                    tps,
                    if table > 0 { format!("; la tabella a n-grammi ({}) resta sull'SSD", gib(table)) } else { String::new() }
                ),
                format!(
                    "compatible, about {:.0} tokens/s on the NVIDIA GPU ({:.0} on the CPU){}",
                    g,
                    tps,
                    if table > 0 { format!("; the n-gram table ({}) stays on the SSD", gib_en(table)) } else { String::new() }
                ),
            )
        } else if let Some((true, g)) = gpu {
            (
                format!("compatibile, circa {:.0} token/s sulla GPU AMD ({:.0} su CPU)", g, tps),
                format!("compatible, about {:.0} tokens/s on the AMD GPU ({:.0} on the CPU)", g, tps),
            )
        } else if let Some((false, g)) = gpu {
            (
                format!("compatibile, circa {:.0} token/s con GPU AMD e CPU insieme ({:.0} su sola CPU)", g, tps),
                format!("compatible, about {:.0} tokens/s with the AMD GPU and the CPU together ({:.0} on the CPU alone)", g, tps),
            )
        } else if table > 0 {
            (
                format!("compatibile, circa {:.0} token/s su CPU; la tabella a n-grammi ({}) resta sull'SSD", tps, gib(table)),
                format!("compatible, about {:.0} tokens/s on the CPU; the n-gram table ({}) stays on the SSD", tps, gib_en(table)),
            )
        } else {
            (format!("compatibile, circa {:.0} token/s su CPU", tps), format!("compatible, about {:.0} tokens/s on the CPU", tps))
        }
    } else {
        (
            reasons.iter().map(|r| r.0.as_str()).collect::<Vec<_>>().join("; "),
            reasons.iter().map(|r| r.1.as_str()).collect::<Vec<_>>().join("; "),
        )
    };
    Compat { ok, reason, reason_en }
}

/// Ricerca su Hugging Face: elenco dei repository GGUF con architettura.
pub fn hf_search_url(q: &str) -> String {
    format!(
        "https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=60&expand[]=gguf&expand[]=downloads",
        super::fetch::url_encode(q)
    )
}

pub fn hf_search_json(body: &[u8]) -> Result<String, String> {
    let j = json::parse(core::str::from_utf8(body).map_err(|_| "risposta non UTF-8")?)?;
    let mut items: Vec<(u8, u64, String)> = Vec::new();
    for m in j.as_arr().unwrap_or(&[]) {
        let id = m.get("id").and_then(Json::as_str).unwrap_or("");
        let g = m.get("gguf");
        let arch = g.and_then(|g| g.get("architecture")).and_then(Json::as_str).unwrap_or("");
        let params = g.and_then(|g| g.get("total")).and_then(Json::as_f64).unwrap_or(0.0);
        let downloads = m.get("downloads").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        // 2 = supportata, 1 = da verificare, 0 = non supportata.
        let rank = if arch.is_empty() { 1u8 } else if arch_supported(arch) { 2 } else { 0 };
        let supported = ["false", "null", "true"][rank as usize];
        items.push((
            rank,
            downloads,
            format!(
                "{{\"repo\":\"{}\",\"architettura\":\"{}\",\"parametri\":{},\"download\":{},\"supportata\":{}}}",
                json_escape(id),
                json_escape(arch),
                params as u64,
                downloads,
                supported
            ),
        ));
    }
    // Prima i supportati, poi i più scaricati.
    items.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let list: Vec<String> = items.into_iter().map(|i| i.2).collect();
    Ok(format!("[{}]", list.join(",")))
}

pub fn hf_files_url(repo: &str) -> String {
    // Anche le sottocartelle (unsloth tiene ogni build in una cartella).
    format!("https://huggingface.co/api/models/{}/tree/main?recursive=true", repo)
}

pub fn hf_files_json(body: &[u8], arch: &str) -> Result<String, String> {
    let j = json::parse(core::str::from_utf8(body).map_err(|_| "risposta non UTF-8")?)?;
    let arch = if arch.is_empty() { None } else { Some(arch) };
    // (percorso, byte, sha256) dei file GGUF.
    let mut files: Vec<(String, u64, String)> = Vec::new();
    for f in j.as_arr().unwrap_or(&[]) {
        let path = f.get("path").and_then(Json::as_str).unwrap_or("");
        if !path.to_ascii_lowercase().ends_with(".gguf") || f.get("type").and_then(Json::as_str) != Some("file") {
            continue;
        }
        let size = f.get("size").and_then(Json::as_f64).unwrap_or(0.0) as u64;
        let sha = f.get("lfs").and_then(|l| l.get("oid")).and_then(Json::as_str).unwrap_or("");
        files.push((String::from(path), size, String::from(sha)));
    }
    let base = |p: &str| String::from(p.rsplit('/').next().unwrap_or(p));
    let mut items: Vec<(bool, u64, String)> = Vec::new();
    for (path, size, sha) in &files {
        let name = base(path);
        // Modello diviso: una voce sola (dal primo pezzo) con tutti i pezzi.
        let mut parts: Vec<(String, u64, String)> = Vec::new();
        let mut missing = false;
        if let Some((k, n)) = super::http::split_part(&name) {
            if k != 1 {
                continue;
            }
            let dir = &path[..path.len() - name.len()];
            for i in 1..=n {
                let want = format!("{}{}", dir, super::http::split_name(&name, i));
                match files.iter().find(|f| f.0 == want) {
                    Some(f) => parts.push(f.clone()),
                    None => missing = true,
                }
            }
        }
        let sizes: Vec<u64> = if parts.is_empty() { alloc::vec![*size] } else { parts.iter().map(|p| p.1).collect() };
        let total: u64 = sizes.iter().sum();
        let q = quant_from_name(&name);
        let mut c = compat_parts(arch, q, &sizes);
        let lower = name.to_ascii_lowercase();
        // Unsloth Dynamic Q2/Q3: anche tensori IQ2/IQ3 (formati non ancora scritti).
        let ud_low = (lower.contains("ud-q") || lower.contains("ud-iq")) && q.is_some_and(|q| q.starts_with("Q2") || q.starts_with("Q3"));
        if missing {
            c.ok = false;
            c.set("modello diviso con pezzi mancanti nel repository", "split model with parts missing from the repository");
        } else if lower.contains("mmproj") {
            // Modulo visivo: con Muse-Glimmer e Qwen4 si carica da solo insieme al modello.
            c.ok = matches!(arch, Some("muse-glimmer" | "qwen4exp"));
            if c.ok {
                c.set(
                    "modulo visivo (immagini): scaricalo insieme al modello, si carica da solo con lui",
                    "vision module (images): download it together with the model, it loads automatically with it",
                );
            } else {
                c.set("modulo visivo per immagini: non ancora supportato per questa architettura", "vision module for images: not supported yet for this architecture");
            }
        } else if lower.contains("imatrix") {
            c.ok = false;
            c.set("dati per la quantizzazione (imatrix), non un modello", "quantization data (imatrix), not a model");
        } else if lower.starts_with("mtp-") || path.to_ascii_lowercase().contains("mtp/") {
            c.ok = false;
            c.set("solo lo strato MTP (decodifica speculativa), non un modello completo", "only the MTP layer (speculative decoding), not a complete model");
        } else if lower.starts_with("dflash") {
            c.ok = false;
            c.set("modello di bozza per la decodifica speculativa (DFlash), non da usare da solo", "draft model for speculative decoding (DFlash), not meant to be used alone");
        } else if ud_low && c.ok {
            c.ok = false;
            c.set("build Unsloth Dynamic con alcuni tensori IQ2/IQ3, formati non ancora supportati", "Unsloth Dynamic build with some IQ2/IQ3 tensors, formats not supported yet");
        }
        let parti = if parts.len() > 1 {
            let list: Vec<String> = parts
                .iter()
                .map(|p| format!("{{\"file\":\"{}\",\"byte\":{},\"sha256\":\"{}\"}}", json_escape(&p.0), p.1, json_escape(&p.2)))
                .collect();
            format!(",\"parti\":[{}]", list.join(","))
        } else {
            String::new()
        };
        items.push((
            c.ok,
            total,
            format!(
                "{{\"file\":\"{}\",\"byte\":{},\"sha256\":\"{}\",\"quant\":\"{}\",\"compatibile\":{},\"motivo\":\"{}\",\"motivo_en\":\"{}\"{}}}",
                json_escape(path),
                total,
                json_escape(sha),
                q.unwrap_or("?"),
                c.ok,
                json_escape(&c.reason),
                json_escape(&c.reason_en),
                parti
            ),
        ));
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let list: Vec<String> = items.into_iter().map(|i| i.2).collect();
    Ok(format!("[{}]", list.join(",")))
}

/// Modelli Ollama più usati (il registro non ha un'API di ricerca).
/// (nome, tag, architettura, dimensione approssimativa in MB, descrizione)
const OLLAMA: &[(&str, &str, &str, u64, &str)] = &[
    ("qwen3", "0.6b", "qwen3", 523, "Qwen3 0,6B: piccolissimo, per prove"),
    ("qwen3", "1.7b", "qwen3", 1400, "Qwen3 1,7B"),
    ("qwen3", "4b", "qwen3", 2500, "Qwen3 4B"),
    ("qwen3", "8b", "qwen3", 5200, "Qwen3 8B: buon equilibrio"),
    ("qwen3", "14b", "qwen3", 9300, "Qwen3 14B"),
    ("qwen3", "32b", "qwen3", 20000, "Qwen3 32B"),
    ("qwen2.5", "0.5b", "qwen2", 398, "Qwen2.5 0,5B"),
    ("qwen2.5", "1.5b", "qwen2", 986, "Qwen2.5 1,5B"),
    ("qwen2.5", "3b", "qwen2", 1900, "Qwen2.5 3B"),
    ("qwen2.5", "7b", "qwen2", 4700, "Qwen2.5 7B"),
    ("qwen2.5", "14b", "qwen2", 9000, "Qwen2.5 14B"),
    ("qwen2.5-coder", "1.5b", "qwen2", 986, "Qwen2.5 Coder 1,5B: per il codice"),
    ("qwen2.5-coder", "7b", "qwen2", 4700, "Qwen2.5 Coder 7B: per il codice"),
    ("llama3.2", "1b", "llama", 1300, "Llama 3.2 1B"),
    ("llama3.2", "3b", "llama", 2000, "Llama 3.2 3B"),
    ("llama3.1", "8b", "llama", 4900, "Llama 3.1 8B"),
    ("llama3.3", "70b", "llama", 43000, "Llama 3.3 70B"),
];

pub fn ollama_list_json() -> String {
    let items: Vec<String> = OLLAMA
        .iter()
        .map(|(name, tag, arch, mb, desc)| {
            let size = mb * 1_000_000;
            let c = compat(Some(arch), Some("Q4_K_M"), size);
            format!(
                "{{\"modello\":\"{}\",\"tag\":\"{}\",\"architettura\":\"{}\",\"byte\":{},\"descrizione\":\"{}\",\"descrizione_en\":\"{}\",\"compatibile\":{},\"motivo\":\"{}\",\"motivo_en\":\"{}\"}}",
                name,
                tag,
                arch,
                size,
                desc,
                // Le descrizioni sono nomi con poche parole: virgola decimale e tre aggiunte.
                desc.replace("piccolissimo, per prove", "tiny, for tests")
                    .replace("buon equilibrio", "good balance")
                    .replace("per il codice", "for code")
                    .replace(",5B", ".5B")
                    .replace(",6B", ".6B")
                    .replace(",7B", ".7B"),
                c.ok,
                json_escape(&c.reason),
                json_escape(&c.reason_en)
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

pub fn ollama_repo(name: &str) -> String {
    if name.contains('/') { String::from(name) } else { format!("library/{}", name) }
}

/// Nome del file in memoria per un modello Ollama.
pub fn ollama_file_name(name: &str, tag: &str) -> String {
    format!("{}-{}.gguf", name.replace('/', "_"), tag)
}

pub fn ollama_manifest_url(name: &str, tag: &str) -> String {
    format!("https://registry.ollama.ai/v2/{}/manifests/{}", ollama_repo(name), tag)
}

/// Dal manifest Ollama: (URL del blob GGUF, digest SHA-256, dimensione).
pub fn ollama_model_blob(body: &[u8], name: &str) -> Result<(String, String, u64), String> {
    let j = json::parse(core::str::from_utf8(body).map_err(|_| "manifest non UTF-8")?)?;
    for l in j.get("layers").and_then(Json::as_arr).unwrap_or(&[]) {
        if l.get("mediaType").and_then(Json::as_str) == Some("application/vnd.ollama.image.model") {
            let digest = l.get("digest").and_then(Json::as_str).unwrap_or("");
            let size = l.get("size").and_then(Json::as_f64).unwrap_or(0.0) as u64;
            let url = format!("https://registry.ollama.ai/v2/{}/blobs/{}", ollama_repo(name), digest);
            return Ok((url, String::from(digest.trim_start_matches("sha256:")), size));
        }
    }
    Err(String::from("il manifest non contiene un modello GGUF"))
}

/// Dal manifest Ollama: modello GGUF (dimensione, file d'origine) e config.
pub struct OllamaManifest {
    pub size: u64,
    pub from: String,
    pub config: Option<String>,
    pub multimodal: bool,
}

pub fn ollama_manifest(body: &[u8]) -> Result<OllamaManifest, String> {
    let j = json::parse(core::str::from_utf8(body).map_err(|_| "manifest non UTF-8")?)?;
    let config = j.get("config").and_then(|c| c.get("digest")).and_then(Json::as_str).map(String::from);
    let mut out = OllamaManifest { size: 0, from: String::new(), config, multimodal: false };
    let mut found = false;
    for l in j.get("layers").and_then(Json::as_arr).unwrap_or(&[]) {
        match l.get("mediaType").and_then(Json::as_str) {
            Some("application/vnd.ollama.image.model") => {
                found = true;
                out.size = l.get("size").and_then(Json::as_f64).unwrap_or(0.0) as u64;
                out.from = String::from(l.get("from").and_then(Json::as_str).unwrap_or(""));
            }
            Some("application/vnd.ollama.image.projector") => out.multimodal = true,
            _ => {}
        }
    }
    if found { Ok(out) } else { Err(String::from("il manifest non contiene un modello GGUF")) }
}

pub fn ollama_blob_url(name: &str, digest: &str) -> String {
    format!("https://registry.ollama.ai/v2/{}/blobs/{}", ollama_repo(name), digest)
}

/// Pagina delle versioni (tag) di un modello su ollama.com.
pub fn ollama_tags_url(name: &str) -> String {
    if name.contains('/') {
        format!("https://ollama.com/{}/tags", name)
    } else {
        format!("https://ollama.com/library/{}/tags", name)
    }
}

/// Versioni e dimensioni dalla pagina dei tag (HTML: "nome:tag ... • 5.2GB •").
pub fn ollama_tags(html: &[u8], name: &str) -> Vec<(String, u64)> {
    let h = String::from_utf8_lossy(html);
    let prefix = format!("/{}:", if name.contains('/') { String::from(name) } else { format!("library/{}", name) });
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut rest: &str = &h;
    while let Some(i) = rest.find(&prefix) {
        let after = &rest[i + prefix.len()..];
        let end = after.find('"').unwrap_or(0);
        let tag = &after[..end];
        rest = &after[end..];
        if tag.is_empty() || tag.len() > 64 || out.iter().any(|(t, _)| t == tag) {
            continue;
        }
        let lower = tag.to_ascii_lowercase();
        if lower.contains("cloud") || lower.contains("mlx") {
            continue;
        }
        // Dimensione: il primo "<numero>GB" o "<numero>MB" prima della versione successiva.
        // (al massimo 3000 byte, tagliati su un confine di carattere: la pagina è UTF-8)
        let mut cut = rest.find(&prefix).unwrap_or(rest.len()).min(3000);
        while !rest.is_char_boundary(cut) {
            cut -= 1;
        }
        let block = &rest[..cut];
        let size = size_in(block);
        if size > 0 {
            out.push((String::from(tag), size));
        }
        if out.len() >= 60 {
            break;
        }
    }
    out
}

fn size_in(s: &str) -> u64 {
    let b = s.as_bytes();
    for i in 0..b.len().saturating_sub(2) {
        let unit = match &b[i..i + 2] {
            b"GB" => 1e9,
            b"MB" => 1e6,
            _ => continue,
        };
        let mut j = i;
        while j > 0 && (b[j - 1].is_ascii_digit() || b[j - 1] == b'.') {
            j -= 1;
        }
        if j < i && (j == 0 || !b[j - 1].is_ascii_alphanumeric()) {
            if let Ok(v) = s[j..i].parse::<f64>() {
                return (v * unit) as u64;
            }
        }
    }
    0
}

/// Risposta della ricerca nel registro Ollama: il modello chiesto e le altre versioni.
pub fn ollama_search_json(name: &str, tag: &str, m: &OllamaManifest, config: Option<&[u8]>, tags: &[(String, u64)]) -> String {
    let cfg = config.and_then(|c| core::str::from_utf8(c).ok()).and_then(|c| json::parse(c).ok());
    let get = |k: &str| cfg.as_ref().and_then(|c| c.get(k)).and_then(Json::as_str).map(String::from);
    let family = get("model_family");
    let quant = get("file_type").map(|q| q.to_ascii_uppercase()).or_else(|| quant_from_name(&m.from).map(String::from));
    let params = get("model_type").unwrap_or_default();
    let c = compat(family.as_deref(), quant.as_deref(), m.size);
    let versions: Vec<String> = tags
        .iter()
        .map(|(t, size)| {
            // Per i tag senza formato nel nome (per esempio "8b") vale quello della versione chiesta.
            let q = quant_from_name(&t.replace("fp16", "F16")).map(String::from).or_else(|| quant.clone());
            let vc = compat(family.as_deref(), q.as_deref(), *size);
            format!(
                "{{\"tag\":\"{}\",\"byte\":{},\"formato\":\"{}\",\"compatibile\":{},\"motivo\":\"{}\",\"motivo_en\":\"{}\"}}",
                json_escape(t),
                size,
                json_escape(q.as_deref().unwrap_or("")),
                vc.ok,
                json_escape(&vc.reason),
                json_escape(&vc.reason_en)
            )
        })
        .collect();
    format!(
        "{{\"modello\":\"{}\",\"tag\":\"{}\",\"byte\":{},\"famiglia\":\"{}\",\"parametri\":\"{}\",\"formato\":\"{}\",\"multimodale\":{},\
         \"compatibile\":{},\"motivo\":\"{}\",\"motivo_en\":\"{}\",\"versioni\":[{}]}}",
        json_escape(name),
        json_escape(tag),
        m.size,
        json_escape(family.as_deref().unwrap_or("")),
        json_escape(&params),
        json_escape(quant.as_deref().unwrap_or("")),
        m.multimodal,
        c.ok,
        json_escape(&c.reason),
        json_escape(&c.reason_en),
        versions.join(",")
    )
}
