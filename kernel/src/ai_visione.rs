//! Modulo visivo (file mmproj) del modello caricato: si carica dall'archivio insieme al
//! modello di testo, se c'è un `mmproj*` con il proiettore della stessa architettura, e
//! codifica le immagini delle richieste (per ora sulla CPU).

use super::*;
use allm_llm::immagine;
use allm_llm::visione::{self, Vision};

pub(super) struct VisionEngine {
    pub v: Vision<'static>,
    pub file: String,
    /// Copia nella VRAM della GPU NVIDIA, se c'è posto (altrimenti si codifica sulla CPU).
    gpu: Option<crate::nvidia::NvVision>,
    /// Immagini già codificate (SHA-256 dei byte del file, vettori, colonne, righe): la chat
    /// rielabora tutta la conversazione a ogni messaggio.
    cache: Vec<([u8; 32], Vec<f32>, usize, usize)>,
    /// Memoria del file letto dall'SSD (ultimo campo: si libera dopo il modulo).
    _mem: Option<file::Resident>,
}

pub(super) static VISION: Mutex<Option<VisionEngine>> = Mutex::new(None);

/// Immagini codificate tenute in memoria.
const CACHE_MAX: usize = 8;

/// Architettura del modello di testo per cui è fatto un file mmproj (solo l'intestazione:
/// dall'SSD si legge il primo MiB).
fn projector_of(f: &http::MemFile) -> Option<&'static str> {
    if f.addr != 0 {
        let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len as usize) };
        let g = Gguf::parse(bytes).ok()?;
        return visione::projector_arch(&g);
    }
    let off = f.disk?;
    let bs = crate::disco::archive_block();
    let hlen = f.len.min(1 << 20).div_ceil(4096) * 4096;
    let hp = crate::phys::alloc(hlen, 4096, None)?;
    let r = crate::disco::archive_read(off, 0, hp, hlen.min(f.len.div_ceil(bs) * bs)).ok().and_then(|_| {
        let head: &[u8] = unsafe { core::slice::from_raw_parts(hp as *const u8, f.len.min(1 << 20) as usize) };
        Gguf::parse_parts(f.len, alloc::vec![(0, head)]).ok().and_then(|g| visione::projector_arch(&g))
    });
    crate::phys::free(hp, hlen);
    r
}

/// File mmproj dell'archivio per `arch`.
fn find_for(arch: &str) -> Option<http::MemFile> {
    let candidates: Vec<http::MemFile> =
        http::FILES.lock().iter().filter(|f| f.name.to_ascii_lowercase().starts_with("mmproj") && f.name.ends_with(".gguf")).cloned().collect();
    candidates.into_iter().find(|f| projector_of(f) == Some(arch))
}

/// Scelta dell'utente: caricare il modulo visivo con il modello (`POST /api/carica` con
/// "immagini", casella della pagina; ricordata con l'ultimo modello). Senza, la sua VRAM
/// resta al contesto (Muse-Glimmer sulla RTX 4090: 1 048 576 token, con il modulo visivo 817 408).
pub static ENABLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

pub fn enabled() -> bool {
    ENABLED.load(core::sync::atomic::Ordering::Relaxed)
}

/// VRAM da lasciare al modulo visivo quando si carica il modello di testo `arch` sulla GPU
/// NVIDIA: pesi (Q8_0 riallineato: + 8 %) e lavoro di un'immagine grande.
pub(super) fn reserve_for(arch: &str) -> u64 {
    if !enabled() || !matches!(arch, "muse-glimmer" | "qwen4exp") || !crate::nvidia::llm_ready() {
        return 0;
    }
    find_for(arch).map_or(0, |f| f.len * 108 / 100 + (512 << 20))
}

/// Dati dall'intestazione di un file GGUF (per /api/show).
#[derive(Default)]
pub(super) struct Header {
    pub arch: String,
    pub ctx: u64,
    pub embd: u64,
    pub ftype: Option<u32>,
    pub size_label: Option<String>,
}

/// Dati dall'intestazione di un file GGUF dell'archivio: architettura, contesto di
/// addestramento, larghezza (0 se mancano), tipo dei pesi ed etichetta della dimensione.
/// Solo il primo MiB (il vocabolario può non entrarci: le chiavi del modello vengono
/// prima; general.file_type a volte viene dopo e allora manca).
pub(super) fn header_of(f: &http::MemFile) -> Option<Header> {
    let get = |head: &[u8]| {
        let arch = allm_llm::gguf::first_string(head, "general.architecture")?;
        let num = |k: &str| allm_llm::gguf::first_value(head, &format!("{}.{}", arch, k)).and_then(|v| v.as_u64()).unwrap_or(0);
        Some(Header {
            ctx: num("context_length"),
            embd: num("embedding_length"),
            ftype: allm_llm::gguf::first_value(head, "general.file_type").and_then(|v| v.as_u64()).map(|v| v as u32),
            size_label: allm_llm::gguf::first_string(head, "general.size_label"),
            arch,
        })
    };
    if f.addr != 0 {
        let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len.min(1 << 20) as usize) };
        return get(bytes);
    }
    let off = f.disk?;
    let bs = crate::disco::archive_block();
    let hlen = f.len.min(1 << 20).div_ceil(4096) * 4096;
    let hp = crate::phys::alloc(hlen, 4096, None)?;
    let r = crate::disco::archive_read(off, 0, hp, hlen.min(f.len.div_ceil(bs) * bs)).ok().and_then(|_| {
        let head: &[u8] = unsafe { core::slice::from_raw_parts(hp as *const u8, f.len.min(1 << 20) as usize) };
        get(head)
    });
    crate::phys::free(hp, hlen);
    r
}

/// Nell'archivio c'è un modulo visivo per l'architettura `arch` (e l'utente lo vuole).
pub(super) fn has_projector(arch: &str) -> bool {
    enabled() && matches!(arch, "muse-glimmer" | "qwen4exp") && find_for(arch).is_some()
}

/// Toglie il modulo visivo (con il modello).
pub(super) fn unload() {
    *VISION.lock() = None;
}

/// Carica il modulo visivo per `arch`, se nell'archivio c'è: testo per il riassunto del
/// caricamento (vuoto se il modello non ha immagini).
pub(super) fn load_for(arch: &str) -> String {
    unload();
    if !matches!(arch, "muse-glimmer" | "qwen4exp") {
        return String::new();
    }
    let Some(f) = find_for(arch) else {
        return String::from("; immagini: manca il modulo visivo (file mmproj del modello)");
    };
    if !enabled() {
        return format!("; immagini: modulo visivo {} non caricato per scelta (più VRAM per il contesto)", f.name);
    }
    let t0 = cpu::rdtsc();
    let res = file::read_model(core::slice::from_ref(&f)).and_then(|(g, mem)| {
        let v = Vision::load(&g)?;
        Ok((v, mem))
    });
    match res {
        Ok((v, mem)) => {
            // Pesi nella VRAM, se la GPU NVIDIA è pronta e c'è posto.
            let (gpu, where_) = if crate::nvidia::llm_ready() {
                match crate::nvidia::vision_load(&v) {
                    Ok(g) => {
                        let w = format!("sulla GPU NVIDIA, {} MiB nella VRAM in {} ms", g.vram_bytes >> 20, g.upload_ms);
                        (Some(g), w)
                    }
                    Err(e) => (None, format!("sulla CPU (GPU: {})", e)),
                }
            } else {
                (None, String::from("sulla CPU"))
            };
            let note = format!(
                "; immagini: {} ({} strati, {} MiB, {}, in {} ms)",
                f.name,
                v.layers.len(),
                f.len >> 20,
                where_,
                cpu::elapsed_us(t0) / 1000
            );
            *VISION.lock() = Some(VisionEngine { v, file: f.name.clone(), gpu, cache: Vec::new(), _mem: mem });
            note
        }
        Err(e) => format!("; immagini: modulo visivo {} non caricato: {}", f.name, e),
    }
}

/// Nome del file del modulo visivo caricato.
pub fn loaded_file() -> Option<String> {
    VISION.try_lock().and_then(|g| g.as_ref().map(|v| v.file.clone()))
}

/// Codifica un'immagine (byte di un PNG o JPEG): vettori (token × larghezza del testo),
/// colonne e righe di token.
pub(super) fn encode(bytes: &[u8]) -> Result<(Vec<f32>, usize, usize), String> {
    let mut g = VISION.lock();
    let ve = g.as_mut().ok_or(if enabled() {
        "il modello caricato non ha il modulo visivo (file mmproj): le immagini non si possono leggere"
    } else {
        "il modello è caricato senza il modulo visivo (scelta \"leggi le immagini\" disattivata): le immagini non si possono leggere"
    })?;
    let mut h = crate::sha256::Sha256::new();
    h.update(bytes);
    let key = h.finish();
    if let Some((_, e, nx, ny)) = ve.cache.iter().find(|c| c.0 == key) {
        return Ok((e.clone(), *nx, *ny));
    }
    let t0 = cpu::rdtsc();
    let img = immagine::decode(bytes)?;
    let pic = ve.v.prepare(&img, 0)?;
    let gpu_res = ve.gpu.as_ref().map(|g| g.encode(&ve.v, &pic));
    let (e, dev) = match gpu_res {
        Some(Ok(e)) => (e, "sulla GPU NVIDIA"),
        Some(Err(err)) => {
            crate::warn!("Modulo visivo sulla GPU: {}; si codifica sulla CPU", err);
            (ve.v.encode(&pic, &SmpPar, simd())?, "sulla CPU")
        }
        None => (ve.v.encode(&pic, &SmpPar, simd())?, "sulla CPU"),
    };
    crate::info!(
        "Immagine {}x{}: {} token ({}x{}) codificati {} in {} ms",
        img.w,
        img.h,
        pic.tokens(),
        pic.nx,
        pic.ny,
        dev,
        cpu::elapsed_us(t0) / 1000
    );
    if ve.cache.len() >= CACHE_MAX {
        ve.cache.remove(0);
    }
    ve.cache.push((key, e.clone(), pic.nx, pic.ny));
    Ok((e, pic.nx, pic.ny))
}

/// Passo "visione": la stessa immagine (sintetica, 640×488) sulla GPU e sulla CPU, coseno
/// fra le uscite (globale, medio e minimo per vettore) e tempi.
pub fn gpu_test() -> Result<String, String> {
    let g = VISION.lock();
    let ve = g.as_ref().ok_or("nessun modulo visivo caricato (serve un modello con il suo mmproj)")?;
    let gpu = ve.gpu.as_ref().ok_or("il modulo visivo non è sulla GPU")?;
    let (w, h) = (640usize, 488usize);
    let mut data = alloc::vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 3;
            data[o] = (x * 255 / w) as u8;
            data[o + 1] = (y * 255 / h) as u8;
            data[o + 2] = (((x / 40) ^ (y / 40)) * 37 % 256) as u8;
        }
    }
    let img = immagine::Rgb { w, h, data };
    let pic = ve.v.prepare(&img, 0)?;
    let t0 = cpu::rdtsc();
    let eg = gpu.encode(&ve.v, &pic)?;
    let tg = cpu::elapsed_us(t0);
    let t1 = cpu::rdtsc();
    let ec = ve.v.encode(&pic, &SmpPar, simd())?;
    let tc = cpu::elapsed_us(t1);
    let n = ve.v.out_dim;
    let cos = |a: &[f32], b: &[f32]| {
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            ab += (*x as f64) * (*y as f64);
            aa += (*x as f64) * (*x as f64);
            bb += (*y as f64) * (*y as f64);
        }
        ab / libm_sqrt64(aa * bb).max(1e-30)
    };
    let tot = cos(&eg, &ec);
    let per: Vec<f64> = (0..pic.tokens()).map(|i| cos(&eg[i * n..(i + 1) * n], &ec[i * n..(i + 1) * n])).collect();
    let mean = per.iter().sum::<f64>() / per.len().max(1) as f64;
    let min = per.iter().cloned().fold(1.0, f64::min);
    Ok(format!(
        "{} token ({}x{}): GPU {} ms, CPU {} ms; coseno globale {:.6}, medio per vettore {:.6}, minimo {:.6}",
        pic.tokens(),
        pic.nx,
        pic.ny,
        tg / 1000,
        tc / 1000,
        tot,
        mean,
        min
    ))
}

fn libm_sqrt64(x: f64) -> f64 {
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
}

/// Prompt con le immagini: codifica ogni immagine (in ordine) e tokenizza il testo con i
/// segnaposto. Restituisce il prompt e i vettori di ogni immagine.
pub(super) fn prompt(tok: &Tokenizer, text: &str, add_bos: bool, arch: &str, images: &[Vec<u8>]) -> Result<(visione::Prompt, Vec<Vec<f32>>), String> {
    let mut embd = Vec::with_capacity(images.len());
    let mut grids = Vec::with_capacity(images.len());
    for b in images {
        let (e, nx, ny) = encode(b)?;
        embd.push(e);
        grids.push((nx, ny));
    }
    Ok((visione::build_prompt(tok, text, add_bos, arch, &grids)?, embd))
}
