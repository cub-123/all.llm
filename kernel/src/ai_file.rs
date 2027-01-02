//! Modelli nell'archivio dell'SSD: all'inizio del caricamento il file si legge nella RAM,
//! tutto oppure senza le parti che restano sul disco (la tabella a n-grammi di Qwen4, che
//! si legge per righe, e lo strato MTP, che il motore non usa).

use super::*;

/// Memoria fisica di un modello letto dall'SSD: si libera quando il motore viene tolto.
pub(super) struct Resident {
    blocks: Vec<(u64, u64)>,
}

impl Resident {
    /// I blocchi di memoria (tornano liberi quando si toglie il modello).
    pub(super) fn blocks(&self) -> &[(u64, u64)] {
        &self.blocks
    }
}

impl Drop for Resident {
    fn drop(&mut self) {
        for &(a, l) in &self.blocks {
            crate::phys::free(a, l);
        }
    }
}

/// Avanzamento del caricamento per la pagina: (file, byte letti, byte da leggere).
pub static PROGRESS: Mutex<Option<(String, u64, u64)>> = Mutex::new(None);

/// Byte letti dall'inizio del file per trovare l'intestazione (vocabolario compreso).
const HEAD_MAX: u64 = 64 << 20;
/// Lettura a pezzi: fra un pezzo e l'altro la rete continua a rispondere.
const STEP: u64 = 64 << 20;

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64).replace('.', ",")
}

/// Dal primo pezzo del modello: architettura e strati (i pezzi successivi non hanno i metadati).
pub(super) struct Arch {
    name: String,
    blocks: u64,
    nextn: u64,
}

impl Arch {
    fn of(g: &Gguf) -> Arch {
        let name = String::from(g.get_str("general.architecture").unwrap_or(""));
        let blocks = g.get_u64(&format!("{}.block_count", name)).unwrap_or(0);
        let nextn = g.get_u64(&format!("{}.nextn_predict_layers", name)).unwrap_or(0);
        Arch { name, blocks, nextn }
    }
}

/// Intervalli del file da lasciare sul disco: per Qwen4 la tabella a n-grammi e lo strato
/// MTP (gli strati oltre `block_count - nextn_predict_layers`), se non si mescolano ad altri
/// tensori.
fn skip_ranges(g: &Gguf, a: &Arch) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if a.name != "qwen4exp" {
        return out;
    }
    let range = |t: &allm_llm::gguf::TensorInfo| (g.file_offset(t), g.file_offset(t) + t.bytes().unwrap_or(0));
    if let Some(t) = g.tensor("per_layer_token_embd.weight").filter(|t| t.shard == 0) {
        out.push(range(t));
    }
    let (blocks, nextn) = (a.blocks, a.nextn);
    let is_mtp = |name: &str| {
        name.strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse::<u64>().ok())
            .is_some_and(|n| nextn > 0 && n >= blocks - nextn)
    };
    let mtp: Vec<(u64, u64)> = g.tensors.iter().filter(|t| t.shard == 0 && is_mtp(&t.name)).map(range).collect();
    if let (Some(a), Some(b)) = (mtp.iter().map(|r| r.0).min(), mtp.iter().map(|r| r.1).max()) {
        let mixed = g.tensors.iter().any(|t| t.shard == 0 && !is_mtp(&t.name) && {
            let (x, y) = range(t);
            x < b && y > a
        });
        if !mixed {
            out.push((a, b));
        }
    }
    out
}

/// Legge un file del modello dall'archivio dell'SSD (`arch`: quella del primo pezzo, per i
/// pezzi successivi di un modello diviso). Il modello in uso va tolto prima (serve la RAM).
fn read_ssd(f: &http::MemFile, arch: Option<&Arch>, res: &mut Resident, range: Option<(usize, usize)>, tied: Option<bool>) -> Result<(Gguf<'static>, Arch), String> {
    let off = f.disk.ok_or("il file non è sull'SSD")?;
    let bs = crate::disco::archive_block();
    // 1) Intestazione: metadati e tensori, per sapere cosa lasciare sul disco.
    let hlen = f.len.min(HEAD_MAX).div_ceil(4096) * 4096;
    let hp = crate::phys::alloc(hlen, 4096, None).ok_or("memoria insufficiente per l'intestazione")?;
    let parsed = crate::disco::archive_read(off, 0, hp, hlen.min(f.len.div_ceil(bs) * bs)).and_then(|_| {
        let head: &[u8] = unsafe { core::slice::from_raw_parts(hp as *const u8, f.len.min(HEAD_MAX) as usize) };
        Gguf::parse_parts(f.len, alloc::vec![(0, head)])
            .map(|g| {
                let own = Arch::of(&g);
                let a = arch.unwrap_or(&own);
                let mut skip = skip_ranges(&g, a);
                // Parte di un modello diviso fra i PC: solo gli strati dell'intervallo (numero di
                // strati dal primo pezzo, uscita legata da tutti i pezzi se il modello è diviso
                // in più file).
                if let Some((first, end)) = range {
                    let k = allm_llm::model::Keep {
                        first,
                        end,
                        n_layer: a.blocks as usize,
                        tied: tied.unwrap_or_else(|| g.tensor("output.weight").is_none()),
                    };
                    skip.extend(allm_llm::model::skip_ranges_keep(&g, f.len, &k));
                }
                (skip, own)
            })
            .map_err(|e| e.0)
    });
    crate::phys::free(hp, hlen);
    let (mut skip, own) = parsed?;
    skip.sort_unstable();
    // 2) Parti da tenere in memoria: il complemento, ognuna in un blocco contiguo.
    let mut keep = Vec::new();
    let mut at = 0;
    for (a, b) in skip {
        if a > at {
            keep.push((at, a));
        }
        at = at.max(b);
    }
    if at < f.len {
        keep.push((at, f.len));
    }
    let total: u64 = keep.iter().map(|(a, b)| b - a).sum();
    let (_, largest) = crate::phys::stats();
    let mut parts: Vec<(u64, &'static [u8])> = Vec::new();
    *PROGRESS.lock() = Some((f.name.clone(), 0, total));
    let t0 = cpu::rdtsc();
    let mut done = 0u64;
    let result = (|| {
        for &(a, b) in &keep {
            // Dal blocco dell'SSD (e dalla pagina) che contiene `a`.
            let a0 = a & !4095;
            let end = b.div_ceil(bs) * bs;
            let bytes = (end - a0).div_ceil(4096) * 4096;
            let p = crate::phys::alloc(bytes, 2 << 20, None).ok_or_else(|| {
                format!("RAM insufficiente: servono {} in un blocco unico, il più grande è di {}", gib(bytes), gib(largest))
            })?;
            res.blocks.push((p, bytes));
            let mut pos = 0;
            while a0 + pos < end {
                let n = STEP.min(end - a0 - pos);
                crate::disco::archive_read(off, a0 + pos, p + pos, n)?;
                pos += n;
                done += n.min(b - a);
                *PROGRESS.lock() = Some((f.name.clone(), done.min(total), total));
                net::poll();
            }
            parts.push((a, unsafe { core::slice::from_raw_parts((p + (a - a0)) as *const u8, (b - a) as usize) }));
        }
        Ok::<(), String>(())
    })();
    *PROGRESS.lock() = None;
    result?;
    let secs = (cpu::elapsed_us(t0) as f64 / 1e6).max(1e-6);
    crate::info!(
        "Letto dall'SSD: {} di {} in {:.1} s ({:.0} MB/s){}",
        gib(total),
        f.name,
        secs,
        total as f64 / secs / 1e6,
        if total < f.len { format!("; {} restano sull'SSD", gib(f.len - total)) } else { String::new() }
    );
    let g = Gguf::parse_parts(f.len, parts).map_err(|e| e.0)?;
    Ok((g, own))
}

/// Legge un modello (tutti i pezzi, se diviso): dalla RAM i file già in memoria, dall'SSD gli
/// altri. Restituisce il GGUF unito e la memoria letta dall'SSD (None se tutto era in RAM).
pub(super) fn read_model(files: &[http::MemFile]) -> Result<(Gguf<'static>, Option<Resident>), String> {
    read_model_range(files, None)
}

/// Come `read_model`, con i soli strati `range` (da, a escluso) per un PC che ne calcola una
/// parte (gli altri restano sull'SSD; `Model::load_range` li vede senza dati). Un file già
/// nella RAM resta tutto com'è.
pub(super) fn read_model_range(files: &[http::MemFile], range: Option<(usize, usize)>) -> Result<(Gguf<'static>, Option<Resident>), String> {
    // Modello in più file letto in parte: l'uscita è legata all'embedding solo se nessun pezzo
    // ha `output.weight` (si guardano prima le intestazioni di tutti).
    let tied = if range.is_some() && files.len() > 1 {
        let mut has_out = false;
        for f in files {
            let (g, _mem) = read_header(f)?;
            has_out |= g.tensor("output.weight").is_some();
        }
        Some(!has_out)
    } else {
        None
    };
    let mut res = Resident { blocks: Vec::new() };
    let mut first: Option<(Gguf<'static>, Arch)> = None;
    for f in files {
        let (g, a) = if f.addr != 0 {
            let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len as usize) };
            let g = Gguf::parse(bytes).map_err(|e| format!("{}: {}", f.name, e.0))?;
            let a = Arch::of(&g);
            (g, a)
        } else {
            read_ssd(f, first.as_ref().map(|x| &x.1), &mut res, range, tied).map_err(|e| format!("{}: {}", f.name, e))?
        };
        match first.as_mut() {
            None => first = Some((g, a)),
            Some((g0, _)) => g0.add_shard(g),
        }
    }
    let (g, _) = first.ok_or("nessun file")?;
    Ok((g, if res.blocks.is_empty() { None } else { Some(res) }))
}

/// Solo l'intestazione di un modello dell'archivio (metadati e tensori, senza i pesi): per
/// calcolare quanti strati entrano nelle GPU prima di leggere qualcosa (`Model::load_range`
/// con un intervallo vuoto). La memoria si libera con il `Resident`.
pub(super) fn read_header(f: &http::MemFile) -> Result<(Gguf<'static>, Option<Resident>), String> {
    if f.addr != 0 {
        let bytes: &'static [u8] = unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len as usize) };
        return Gguf::parse(bytes).map(|g| (g, None)).map_err(|e| format!("{}: {}", f.name, e.0));
    }
    let off = f.disk.ok_or("il file non è sull'SSD")?;
    let bs = crate::disco::archive_block();
    let hlen = f.len.min(HEAD_MAX).div_ceil(4096) * 4096;
    let hp = crate::phys::alloc(hlen, 4096, None).ok_or("memoria insufficiente per l'intestazione")?;
    let res = Resident { blocks: alloc::vec![(hp, hlen)] };
    crate::disco::archive_read(off, 0, hp, hlen.min(f.len.div_ceil(bs) * bs))?;
    let head: &'static [u8] = unsafe { core::slice::from_raw_parts(hp as *const u8, f.len.min(HEAD_MAX) as usize) };
    let g = Gguf::parse_parts(f.len, alloc::vec![(0, head)]).map_err(|e| e.0)?;
    Ok((g, Some(res)))
}

/// Le intestazioni di tutti i pezzi di un modello, unite (metadati dal primo, tensori da tutti):
/// per pianificare la divisione fra i PC senza leggere i pesi.
pub(super) fn read_headers(files: &[http::MemFile]) -> Result<(Gguf<'static>, Option<Resident>), String> {
    let mut res = Resident { blocks: Vec::new() };
    let mut out: Option<Gguf<'static>> = None;
    for f in files {
        let (g, mem) = read_header(f)?;
        if let Some(mut m) = mem {
            res.blocks.append(&mut m.blocks);
        }
        match out.as_mut() {
            None => out = Some(g),
            Some(g0) => g0.add_shard(g),
        }
    }
    let g = out.ok_or("nessun file")?;
    Ok((g, if res.blocks.is_empty() { None } else { Some(res) }))
}

/// Stato del caricamento per la pagina (null se non c'è un caricamento in corso).
pub fn progress_json() -> String {
    match PROGRESS.try_lock().and_then(|g| g.clone()) {
        Some((name, done, total)) => {
            format!("{{\"file\":\"{}\",\"letti\":{},\"totale\":{}}}", http::json_escape(&name), done, total)
        }
        None => String::from("null"),
    }
}
