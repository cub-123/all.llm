//! Modulo visivo (file mmproj) del modello caricato: si carica dall'archivio insieme al
//! modello di testo, se c'è un `mmproj*` con il proiettore della stessa architettura, e
//! codifica le immagini delle richieste (per ora sulla CPU).

use super::*;
use allm_llm::immagine;
use allm_llm::visione::{self, Vision};

pub(super) struct VisionEngine {
    pub v: Vision<'static>,
    pub file: String,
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
    let candidates: Vec<http::MemFile> =
        http::FILES.lock().iter().filter(|f| f.name.to_ascii_lowercase().starts_with("mmproj") && f.name.ends_with(".gguf")).cloned().collect();
    let Some(f) = candidates.into_iter().find(|f| projector_of(f) == Some(arch)) else {
        return String::from("; immagini: manca il modulo visivo (file mmproj del modello)");
    };
    let t0 = cpu::rdtsc();
    let res = file::read_model(core::slice::from_ref(&f)).and_then(|(g, mem)| {
        let v = Vision::load(&g)?;
        Ok((v, mem))
    });
    match res {
        Ok((v, mem)) => {
            let note = format!(
                "; immagini: {} ({} strati, {} MiB, in {} ms)",
                f.name,
                v.layers.len(),
                f.len >> 20,
                cpu::elapsed_us(t0) / 1000
            );
            *VISION.lock() = Some(VisionEngine { v, file: f.name.clone(), cache: Vec::new(), _mem: mem });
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
    let ve = g.as_mut().ok_or("il modello caricato non ha il modulo visivo (file mmproj): le immagini non si possono leggere")?;
    let mut h = crate::sha256::Sha256::new();
    h.update(bytes);
    let key = h.finish();
    if let Some((_, e, nx, ny)) = ve.cache.iter().find(|c| c.0 == key) {
        return Ok((e.clone(), *nx, *ny));
    }
    let t0 = cpu::rdtsc();
    let img = immagine::decode(bytes)?;
    let pic = ve.v.prepare(&img, 0)?;
    let e = ve.v.encode(&pic, &SmpPar, simd())?;
    crate::info!(
        "Immagine {}x{}: {} token ({}x{}) codificati sulla CPU in {} ms",
        img.w,
        img.h,
        pic.tokens(),
        pic.nx,
        pic.ny,
        cpu::elapsed_us(t0) / 1000
    );
    if ve.cache.len() >= CACHE_MAX {
        ve.cache.remove(0);
    }
    ve.cache.push((key, e.clone(), pic.nx, pic.ny));
    Ok((e, pic.nx, pic.ny))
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
