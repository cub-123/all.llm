//! Inferenza nel kernel: modelli GGUF già in memoria, generazione su tutte le
//! CPU, risposte in formato OpenAI.

use crate::arch::{cpu, smp};
use crate::json::{self, Json};
use crate::net::{self, http};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use allm_llm::gguf::Gguf;
use allm_llm::model::{Model, State, CPU_BATCH};
use allm_llm::sampler::Sampler;
use allm_llm::strumenti::{self, Effort, Msg, OutParser, ToolCall};
use allm_llm::tokenizer::{self, Tokenizer};
use allm_llm::{Parallel, Simd};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

#[path = "ai_qwen4.rs"]
mod qwen4;
#[path = "ai_file.rs"]
mod file;
#[path = "ai_visione.rs"]
mod vision;
#[path = "ai_cache.rs"]
mod cache;
#[path = "ai_parte.rs"]
mod parte;
pub use vision::{enabled as vision_enabled, gpu_test as vision_gpu_test, loaded_file as vision_file};

/// Scelta del modulo visivo per i prossimi caricamenti (dal gestore HTTP: solo un atomico).
pub fn set_vision(on: bool) {
    vision::ENABLED.store(on, Ordering::Relaxed);
}

/// Il prossimo caricamento resta sulla CPU anche se c'è una GPU (`"gpu": false`).
static CPU_ONLY: AtomicBool = AtomicBool::new(false);

pub fn set_cpu_only(on: bool) {
    CPU_ONLY.store(on, Ordering::Relaxed);
}

/// Prossimo caricamento diviso con altri PC del cluster: PC nell'ordine del calcolo e
/// confini chiesti (altrimenti li sceglie questo PC secondo le GPU di tutti).
static CLUSTER_SPLIT: Mutex<Option<SplitReq>> = Mutex::new(None);

pub fn set_cluster_split(s: Option<SplitReq>) {
    *CLUSTER_SPLIT.lock() = s;
}

/// Parte di un modello del cluster calcolata da questo PC: file e PC del modello.
pub fn part_info() -> Option<(String, String)> {
    parte::active()
}

/// Dal ciclo principale, una volta al secondo.
pub fn part_tick() {
    parte::tick();
}

/// Modello diviso con altri PC: li avvisa che la loro parte non serve più (prima di
/// togliere o cambiare il modello).
fn release_remote() {
    let peers: Vec<String> = ENGINE.lock().as_ref().map_or(Vec::new(), |e| match &e.gpu {
        Some(Gpu::Remote(r)) => r.hops.iter().map(|h| h.peer.clone()).collect(),
        _ => Vec::new(),
    });
    for p in peers {
        peer_release(&p);
    }
}
pub use file::progress_json as load_progress_json;

/// Le CPU del sistema come esecutore parallelo per il motore.
struct SmpPar;

impl Parallel for SmpPar {
    fn threads(&self) -> usize {
        smp::online()
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        smp::run_on_all(&|i| f(i));
    }
}

struct Engine {
    name: String,
    file: String,
    model: Model<'static>,
    tok: Tokenizer,
    state: State,
    /// Copia dei pesi su una GPU, se caricata.
    gpu: Option<Gpu>,
    /// Contesto chiesto al caricamento (0 = il più grande che entra, fino a quello nativo).
    ctx_req: usize,
    /// Posizioni la cui cache KV è valida (chiavi di `prompt_keys`, dalla posizione 0): la
    /// conversazione successiva riparte dal primo punto diverso. Vuoto dopo ogni uso della
    /// cache fuori dalla chat (prove).
    cached: Mutex<Vec<u64>>,
    /// Chiavi della domanda alla fine della quale sono stati copiati gli anelli degli strati
    /// a finestra (`Gpu::ring_copy`); vale solo se è un prefisso di `cached`.
    ring_keys: Vec<u64>,
    /// Gli anelli sulla GPU contengono la coda di `cached` (no dopo una domanda di
    /// passaggio: allora si riparte dalla loro copia).
    ring_live: bool,
    /// Domanda dell'ultima domanda di passaggio (per capire se il client è passato a
    /// un'altra conversazione).
    side_keys: Vec<u64>,
    /// Conversazioni messe da parte nella RAM di sistema (più conversazioni insieme).
    saved: Vec<SavedConv>,
    /// Contatore per scegliere la conversazione usata meno di recente.
    conv_clock: u64,
    /// Cache della conversazione salvata sull'SSD (None: non ancora aperta o non salvabile).
    disk: Option<cache::DiskCache>,
    disk_open: bool,
    /// Memoria del file letto dall'SSD (ultimo campo: si libera dopo il modello).
    _mem: Option<file::Resident>,
}

/// Chiavi delle posizioni di una domanda per il riuso della cache KV: il token, o per i
/// posti di un'immagine (hash dell'immagine, riga) con il bit alto.
pub(super) fn prompt_keys(ids: &[u32], img_pos: &[Option<(usize, usize)>], hashes: &[u64]) -> Vec<u64> {
    ids.iter()
        .enumerate()
        .map(|(i, &t)| match img_pos.get(i).copied().flatten() {
            Some((k, row)) => (1u64 << 63) | (hashes[k].wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(row as u64) >> 1),
            None => t as u64,
        })
        .collect()
}

/// Conversazione in cache abbastanza lunga da proteggerla da una domanda di passaggio.
const SIDE_MIN_PREV: usize = 2048;

/// Conversazione messa da parte nella RAM di sistema: chiavi delle posizioni (come `cached`)
/// e la sua cache KV (strati senza anello fino alla lunghezza, anelli interi) in un buffer
/// visibile alla GPU.
struct SavedConv {
    keys: Vec<u64>,
    pa: u64,
    len: u64,
    va: u64,
    last: u64,
}

impl Drop for SavedConv {
    fn drop(&mut self) {
        crate::nvidia::conv_buf_free(self.pa, self.len);
    }
}

/// Più conversazioni insieme: una conversazione si mette da parte solo da tante posizioni.
const CONV_MIN: usize = 256;
/// RAM al massimo per le conversazioni messe da parte (e al massimo un terzo di quella libera).
const CONV_BUDGET: u64 = 16 << 30;

/// Mette da parte nella RAM la conversazione in cache (`prev`): con gli anelli vivi, o dopo
/// una domanda di passaggio con quelli copiati alla fine della domanda (fino a `ring_keys`).
/// Le conversazioni usate meno di recente lasciano il posto; quelle che la nuova contiene
/// già si tolgono.
/// Restituisce se l'ha messa da parte.
fn save_live(e: &mut Engine, prev: &[u64], notes: &mut Vec<String>) -> Result<bool, String> {
    if prev.len() < CONV_MIN {
        return Ok(false);
    }
    let Some(g) = e.gpu.as_ref() else { return Ok(false) };
    let ring = g.ring();
    let (keys, from_snap): (Vec<u64>, bool) = if ring == 0 || e.ring_live {
        (prev.to_vec(), false)
    } else if !e.ring_keys.is_empty() && common_prefix(&e.ring_keys, prev) == e.ring_keys.len() {
        (e.ring_keys.clone(), true)
    } else {
        return Ok(false);
    };
    let Some(bytes) = g.conv_bytes(keys.len()) else { return Ok(false) };
    let budget = CONV_BUDGET.min(crate::phys::stats().0 / 3);
    if bytes > budget {
        notes.push(format!("conversazioni: quella di {} token ({} MiB) non entra nella RAM per le conversazioni", keys.len(), bytes >> 20));
        return Ok(false);
    }
    // Copie superate (la nuova le contiene) e, se serve spazio, le meno recenti.
    e.saved.retain(|s| common_prefix(&s.keys, &keys) < s.keys.len());
    while !e.saved.is_empty() && e.saved.iter().map(|s| s.len).sum::<u64>() + bytes > budget {
        let i = e.saved.iter().enumerate().min_by_key(|(_, s)| s.last).map(|(i, _)| i).unwrap();
        e.saved.remove(i);
    }
    let (pa, len, va) = crate::nvidia::conv_buf(bytes.next_multiple_of(4096))?;
    let t0 = cpu::rdtsc();
    if let Err(err) = g.conv_copy(true, keys.len(), va, from_snap) {
        crate::nvidia::conv_buf_free(pa, len);
        return Err(err);
    }
    e.conv_clock += 1;
    notes.push(format!(
        "conversazioni: messa da parte quella di {} token ({} MiB in {} ms; nella RAM {})",
        keys.len(),
        len >> 20,
        cpu::elapsed_us(t0) / 1000,
        e.saved.len() + 1
    ));
    e.saved.push(SavedConv { keys, pa, len, va, last: e.conv_clock });
    Ok(true)
}

/// Errore della GPU durante una richiesta: la GPU si toglie e il modello si ricarica (lo
/// stato della CPU ha la cache KV solo per gli strati che faceva la CPU: continuare lì darebbe
/// errori a ogni richiesta). Il caricamento è un lavoro del ciclo principale: riprova la GPU e,
/// se non va, carica il modello sulla CPU.
fn gpu_fail(e: &mut Engine, err: String) -> String {
    crate::warn!("GPU: {}; il modello si ricarica", err);
    e.gpu = None;
    let name = http::MODEL_FILE.lock().clone();
    if let Some(name) = name {
        net::push_job(http::Action::Load(name, http::MODEL_CTX.load(Ordering::Relaxed)));
    }
    format!("errore della GPU ({}): il modello si ricarica, riprova tra poco", err)
}

/// Lunghezza del prefisso comune.
pub(super) fn common_prefix(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Hash (64 bit) dei byte di ogni immagine, per le chiavi del riuso.
pub(super) fn image_hashes(images: &[Vec<u8>]) -> Vec<u64> {
    images
        .iter()
        .map(|b| {
            let mut h = crate::sha256::Sha256::new();
            h.update(b);
            let d = h.finish();
            u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])
        })
        .collect()
}

/// Copia del modello su una GPU (AMD o NVIDIA), o divisa fra GPU di marche diverse.
enum Gpu {
    Amd(crate::amdgpu::llm::GpuModel),
    Nvidia(crate::nvidia::NvModel),
    /// Modello diviso a strati: le schede AMD fanno gli strati prima di quelli della NVIDIA
    /// (dall'embedding o dallo stato della CPU) e passano lo stato residuo alla NVIDIA
    /// attraverso la RAM di sistema; la NVIDIA fa gli ultimi strati e l'uscita.
    Mixed { amd: crate::amdgpu::llm::GpuModel, nv: crate::nvidia::NvModel },
    /// Modello diviso fra i PC del cluster: gli strati dal confine in poi e l'uscita li
    /// calcola un altro PC (`ai::parte` là); prima, la GPU di questo PC, se c'è.
    Remote(alloc::boxed::Box<Remote>),
}

/// GPU di questo PC per gli strati subito prima del confine di un modello diviso fra i PC
/// (tappa in mezzo: niente uscita, restituisce lo stato residuo): schede AMD, poi la NVIDIA
/// (come `Gpu::Mixed`), una delle due o tutte e due.
pub(crate) struct Mid {
    amd: Option<crate::amdgpu::llm::GpuModel>,
    nv: Option<crate::nvidia::NvModel>,
}

impl Mid {
    fn first_layer(&self) -> usize {
        match (&self.amd, &self.nv) {
            (Some(a), _) => a.first_layer,
            (None, Some(n)) => n.first_layer,
            (None, None) => 0,
        }
    }
    fn cpu_embed(&self) -> bool {
        match (&self.amd, &self.nv) {
            (Some(a), _) => a.cpu_embed,
            (None, Some(n)) => n.cpu_embed,
            (None, None) => true,
        }
    }
    fn vram_bytes(&self) -> u64 {
        self.amd.as_ref().map_or(0, |a| a.vram_bytes) + self.nv.as_ref().map_or(0, |n| n.vram_bytes)
    }
    fn upload_ms(&self) -> u64 {
        self.amd.as_ref().map_or(0, |a| a.upload_ms) + self.nv.as_ref().map_or(0, |n| n.upload_ms)
    }
    fn dispatches(&self) -> usize {
        self.amd.as_ref().map_or(0, |a| a.dispatches) + self.nv.as_ref().map_or(0, |n| n.dispatches)
    }
    fn batch_note(&self) -> String {
        let a = self.amd.as_ref().map_or(String::new(), |a| a.batch_note.clone());
        if a.is_empty() { self.nv.as_ref().map_or(String::new(), |n| n.batch_note.clone()) } else { a }
    }
    /// Token per blocco (0 se una delle GPU non ha la domanda a blocchi).
    fn batch_size(&self) -> usize {
        let a = self.amd.as_ref().map_or(usize::MAX, |a| a.batch_size());
        let n = self.nv.as_ref().map_or(usize::MAX, |n| n.batch_size());
        let b = a.min(n);
        if b == usize::MAX { 0 } else { b }
    }
    /// Nome per il registro e la pagina.
    fn name(&self) -> String {
        let amd = self.amd.as_ref().map(|a| if a.cards() > 1 { format!("AMD ({} schede)", a.cards()) } else { String::from("AMD") });
        match (amd, &self.nv) {
            (Some(a), Some(_)) => format!("{} e NVIDIA", a),
            (Some(a), None) => a,
            (None, Some(_)) => String::from("NVIDIA"),
            (None, None) => String::from("CPU"),
        }
    }
    /// Strati sulle GPU (per il registro).
    fn split_text(&self) -> String {
        let mut v = Vec::new();
        if let Some(a) = &self.amd {
            v.push(format!("AMD dallo strato {} ({})", a.first_layer, a.split_text()));
        }
        if let Some(n) = &self.nv {
            v.push(format!("NVIDIA strati {}-{} ({} MiB)", n.first_layer, n.end_layer - 1, n.vram_bytes >> 20));
        }
        v.join(", ")
    }
    /// Stato residuo dopo l'ultimo strato per un token (dal token se la prima GPU parte
    /// dall'embedding, altrimenti dallo stato `x` della CPU).
    fn forward_state(&self, t: u32, x: Option<&[f32]>, pos: usize) -> Result<Vec<f32>, String> {
        let mut cur: Option<Vec<f32>> = x.map(|x| x.to_vec());
        if let Some(a) = &self.amd {
            cur = Some(a.forward_state(t, cur.as_deref(), pos)?.to_vec());
        }
        if let Some(n) = &self.nv {
            cur = Some(n.forward_state(t, cur.as_deref(), pos)?.to_vec());
        }
        cur.ok_or_else(|| String::from("stato residuo mancante"))
    }
    /// Stati residui dopo l'ultimo strato per un blocco (dai vettori della CPU, o dai token se
    /// la prima GPU parte dall'embedding), un token dopo l'altro.
    fn batch_states(&self, tokens: &[u32], vecs: Option<&[f32]>, pos: usize, n_embd: usize) -> Result<Vec<f32>, String> {
        let n = vecs.map_or(tokens.len(), |v| v.len() / n_embd);
        let mut cur: Option<Vec<f32>> = vecs.map(|v| v.to_vec());
        if let Some(a) = &self.amd {
            match &cur {
                Some(v) => a.forward_batch_x(v, pos, false)?,
                None => a.forward_batch(tokens, pos, false)?,
            };
            cur = Some(a.batch_states(n));
        }
        if let Some(nv) = &self.nv {
            cur = Some(nv.batch_states(tokens, cur.as_deref(), pos)?);
        }
        cur.ok_or_else(|| String::from("stati residui mancanti"))
    }
}

/// Un altro PC del cluster con la sua parte del modello: strati `first..end` (l'ultimo PC
/// anche l'uscita).
pub(crate) struct Hop {
    peer: String,
    first: usize,
    end: usize,
}

/// Resto del modello su altri PC del cluster, uno dopo l'altro: questo PC manda gli stati
/// residui al primo, riceve i suoi e li manda al secondo, e così via; l'ultimo restituisce i
/// logit.
pub(crate) struct Remote {
    /// GPU di questo PC per gli strati subito prima del primo confine, se c'è.
    mid: Option<Mid>,
    hops: Vec<Hop>,
    n_layer: usize,
    n_embd: usize,
    n_vocab: usize,
    ctx: usize,
    /// Logit dell'ultima risposta (il motore li legge finché non chiede il passo dopo: un
    /// solo utente, il ciclo principale).
    out: core::cell::UnsafeCell<Vec<f32>>,
    /// Calcolo a rete ferma (solo per il registro): richieste e microsecondi.
    calls: core::cell::Cell<(u64, u64)>,
}

impl Remote {
    /// Primo strato dei PC del cluster (prima: questo PC).
    fn border(&self) -> usize {
        self.hops.first().map_or(self.n_layer, |h| h.first)
    }

    /// Nomi dei PC, nell'ordine del calcolo.
    fn peers(&self) -> String {
        self.hops.iter().map(|h| h.peer.as_str()).collect::<Vec<_>>().join(", ")
    }

    /// Manda ai PC del cluster, uno dopo l'altro, gli stati residui di `n` token dalla
    /// posizione `pos` (dopo lo strato `border() - 1`) e, con `logits`, riceve dall'ultimo i
    /// logit dell'ultimo token.
    fn step(&self, pos: usize, n: usize, states: &[f32], logits: bool) -> Result<Option<&[f32]>, String> {
        let mut body: Vec<u8> = states.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t0 = cpu::rdtsc();
        let last = self.hops.len() - 1;
        for (i, h) in self.hops.iter().enumerate() {
            let path = format!("/api/cluster/parte/passo?pos={}&n={}&logits={}", pos, n, (logits && i == last) as u8);
            let r = net::cluster::call(&h.peer, &path, core::mem::take(&mut body), 600)?;
            if i < last {
                // PC in mezzo: restituisce gli stati residui dopo il suo ultimo strato.
                if r.len() != n * self.n_embd * 4 {
                    return Err(Self::error(h, &r));
                }
                body = r;
                continue;
            }
            let (k, us) = self.calls.get();
            self.calls.set((k + 1, us + cpu::elapsed_us(t0)));
            if logits && r.len() == self.n_vocab * 4 {
                // Un solo utente alla volta (vedi `out`).
                let out = unsafe { &mut *self.out.get() };
                for (o, b) in out.iter_mut().zip(r.chunks_exact(4)) {
                    *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                return Ok(Some(unsafe { &*self.out.get() }));
            }
            if !logits && r.is_empty() {
                return Ok(None);
            }
            return Err(Self::error(h, &r));
        }
        Err(String::from("nessun PC del cluster"))
    }

    fn error(h: &Hop, r: &[u8]) -> String {
        let why = core::str::from_utf8(r)
            .ok()
            .and_then(|t| json::parse(t).ok())
            .and_then(|j| j.get("errore").and_then(Json::as_str).map(String::from))
            .unwrap_or_else(|| String::from("risposta non valida"));
        format!("{}: {}", h.peer, why)
    }

    /// Stato residuo al confine per un token: dalla GPU di questo PC, se c'è.
    fn to_border(&self, t: u32, x: Option<&[f32]>, pos: usize) -> Result<Vec<f32>, String> {
        match &self.mid {
            Some(m) => m.forward_state(t, x, pos),
            None => x.map(|x| x.to_vec()).ok_or_else(|| String::from("stato residuo mancante")),
        }
    }

    /// Stati residui al confine per un blocco (dai vettori della CPU, o dai token se la GPU
    /// di questo PC parte dall'embedding).
    fn block_to_border(&self, tokens: &[u32], vecs: Option<&[f32]>, pos: usize) -> Result<Vec<f32>, String> {
        match (&self.mid, vecs) {
            (Some(m), v) => m.batch_states(tokens, v, pos, self.n_embd),
            (None, Some(v)) => Ok(v.to_vec()),
            (None, None) => Err(String::from("stati residui mancanti")),
        }
    }
}

impl Gpu {
    fn name(&self) -> String {
        match self {
            Gpu::Amd(g) if g.cards() > 1 => format!("AMD ({} schede)", g.cards()),
            Gpu::Amd(_) => String::from("AMD"),
            Gpu::Nvidia(_) => String::from("NVIDIA"),
            Gpu::Mixed { amd, .. } if amd.cards() > 1 => format!("AMD ({} schede) e NVIDIA", amd.cards()),
            Gpu::Mixed { .. } => String::from("AMD e NVIDIA"),
            Gpu::Remote(r) => {
                let pcs = if r.hops.len() > 1 { format!("i PC {}", r.peers()) } else { format!("il PC {}", r.peers()) };
                match &r.mid {
                    Some(m) => format!("{} e {}", m.name(), pcs),
                    None => pcs,
                }
            }
        }
    }
    /// Divisione fra più schede (vuoto con una scheda sola).
    fn split(&self) -> String {
        match self {
            Gpu::Amd(g) if g.cards() > 1 => format!(" ({})", g.split_text()),
            Gpu::Mixed { amd, nv } => format!(
                " (AMD {}; NVIDIA: strati {}-{} e uscita, {} MiB)",
                amd.split_text(),
                nv.first_layer,
                nv.n_layer - 1,
                nv.vram_bytes >> 20
            ),
            Gpu::Remote(r) => format!(
                " (questo PC strati 0-{}{}; {})",
                r.border() - 1,
                r.mid.as_ref().map_or(String::new(), |m| format!(", {}", m.split_text())),
                r.hops
                    .iter()
                    .map(|h| format!("il PC {}: strati {}-{}{}", h.peer, h.first, h.end - 1, if h.end == r.n_layer { " e uscita" } else { "" }))
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
            _ => String::new(),
        }
    }
    /// Posizioni dell'anello degli strati a finestra sulla GPU (0 = nessun anello).
    fn ring(&self) -> usize {
        match self {
            Gpu::Nvidia(g) | Gpu::Mixed { nv: g, .. } => g.ring(),
            Gpu::Amd(_) | Gpu::Remote(_) => 0,
        }
    }
    /// Copia (`save`) o ripristino degli anelli degli strati a finestra.
    fn ring_copy(&self, save: bool) -> Result<u64, String> {
        match self {
            Gpu::Nvidia(g) | Gpu::Mixed { nv: g, .. } => g.ring_copy(save),
            Gpu::Amd(_) | Gpu::Remote(_) => Ok(0),
        }
    }
    /// Posizioni salvabili per una domanda di passaggio (0 = no: solo con il modello tutto
    /// sulla GPU NVIDIA).
    fn side_cap(&self) -> usize {
        match self {
            Gpu::Nvidia(g) => g.side_cap(),
            _ => 0,
        }
    }
    /// Byte di una conversazione di `n` posizioni da mettere da parte (None: non si può).
    fn conv_bytes(&self, n: usize) -> Option<u64> {
        match self {
            Gpu::Nvidia(g) => g.conv_bytes(n),
            _ => None,
        }
    }
    fn conv_copy(&self, save: bool, n: usize, va: u64, ring_from_snapshot: bool) -> Result<u64, String> {
        match self {
            Gpu::Nvidia(g) => g.conv_copy(save, n, va, ring_from_snapshot),
            _ => Err(String::from("conversazioni da mettere da parte solo sulla GPU NVIDIA")),
        }
    }
    fn side_copy(&self, save: bool, base: usize, from: usize, to: usize) -> Result<u64, String> {
        match self {
            Gpu::Nvidia(g) => g.side_copy(save, base, from, to),
            _ => Err(String::from("niente appoggio per le domande di passaggio")),
        }
    }
    fn ctx(&self) -> usize {
        match self {
            Gpu::Amd(g) => g.ctx,
            Gpu::Nvidia(g) => g.ctx,
            Gpu::Mixed { nv, .. } => nv.ctx,
            Gpu::Remote(r) => r.ctx,
        }
    }
    /// Primo strato calcolato dalla GPU (prima: CPU).
    fn first_layer(&self) -> usize {
        match self {
            Gpu::Amd(g) => g.first_layer,
            Gpu::Nvidia(g) => g.first_layer,
            Gpu::Mixed { amd, .. } => amd.first_layer,
            Gpu::Remote(r) => r.mid.as_ref().map_or(r.border(), |m| m.first_layer()),
        }
    }
    fn n_layer(&self) -> usize {
        match self {
            Gpu::Amd(g) => g.n_layer,
            Gpu::Nvidia(g) => g.n_layer,
            Gpu::Mixed { nv, .. } => nv.n_layer,
            Gpu::Remote(r) => r.n_layer,
        }
    }
    fn cpu_embed(&self) -> bool {
        match self {
            Gpu::Amd(g) => g.cpu_embed,
            Gpu::Nvidia(g) => g.cpu_embed,
            Gpu::Mixed { amd, .. } => amd.cpu_embed,
            Gpu::Remote(r) => r.mid.as_ref().is_none_or(|m| m.cpu_embed()),
        }
    }
    fn vram_bytes(&self) -> u64 {
        match self {
            Gpu::Amd(g) => g.vram_bytes,
            Gpu::Nvidia(g) => g.vram_bytes,
            Gpu::Mixed { amd, nv } => amd.vram_bytes + nv.vram_bytes,
            Gpu::Remote(r) => r.mid.as_ref().map_or(0, |m| m.vram_bytes()),
        }
    }
    fn upload_ms(&self) -> u64 {
        match self {
            Gpu::Amd(g) => g.upload_ms,
            Gpu::Nvidia(g) => g.upload_ms,
            Gpu::Mixed { amd, nv } => amd.upload_ms + nv.upload_ms,
            Gpu::Remote(r) => r.mid.as_ref().map_or(0, |m| m.upload_ms()),
        }
    }
    fn dispatches(&self) -> usize {
        match self {
            Gpu::Amd(g) => g.dispatches,
            Gpu::Nvidia(g) => g.dispatches,
            Gpu::Mixed { amd, nv } => amd.dispatches + nv.dispatches,
            Gpu::Remote(r) => r.mid.as_ref().map_or(0, |m| m.dispatches()),
        }
    }
    fn forward(&self, t: u32, pos: usize) -> Result<&[f32], String> {
        match self {
            Gpu::Amd(g) => g.forward(t, pos),
            Gpu::Nvidia(g) => g.forward(t, pos),
            Gpu::Mixed { amd, nv } => nv.forward_x(amd.forward_state(t, None, pos)?, pos),
            Gpu::Remote(r) => {
                let s = r.to_border(t, None, pos)?;
                r.step(pos, 1, &s, true)?.ok_or_else(|| String::from("logit mancanti"))
            }
        }
    }
    fn forward_x(&self, x: &[f32], pos: usize) -> Result<&[f32], String> {
        match self {
            Gpu::Amd(g) => g.forward_x(x, pos),
            Gpu::Nvidia(g) => g.forward_x(x, pos),
            Gpu::Mixed { amd, nv } => nv.forward_x(amd.forward_state(0, Some(x), pos)?, pos),
            Gpu::Remote(r) => {
                let s = r.to_border(0, Some(x), pos)?;
                r.step(pos, 1, &s, true)?.ok_or_else(|| String::from("logit mancanti"))
            }
        }
    }
    /// Perché la domanda a blocchi non c'è.
    fn batch_note(&self) -> String {
        match self {
            Gpu::Amd(g) => g.batch_note.clone(),
            Gpu::Nvidia(g) => g.batch_note.clone(),
            Gpu::Mixed { amd, nv } => {
                if amd.batch_size() == 0 {
                    amd.batch_note.clone()
                } else {
                    nv.batch_note.clone()
                }
            }
            Gpu::Remote(r) => r.mid.as_ref().map_or(String::new(), |m| m.batch_note()),
        }
    }
    /// Token per blocco della domanda a blocchi (0: un token alla volta).
    fn batch(&self) -> usize {
        match self {
            Gpu::Nvidia(g) => g.batch_size(),
            Gpu::Amd(g) => g.batch_size(),
            Gpu::Mixed { amd, nv } => amd.batch_size().min(nv.batch_size()),
            // L'altro PC accetta blocchi fino a CPU_BATCH token.
            Gpu::Remote(r) => r.mid.as_ref().map_or(CPU_BATCH, |m| m.batch_size().min(CPU_BATCH)),
        }
    }
    fn forward_batch(&self, t: &[u32], pos: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        match self {
            Gpu::Nvidia(g) => g.forward_batch(t, pos, logits),
            Gpu::Amd(g) => g.forward_batch(t, pos, logits),
            // Le schede AMD dall'embedding, poi la NVIDIA dagli stati del blocco.
            Gpu::Mixed { amd, nv } => {
                if amd.cpu_embed {
                    return Err(String::from("modello diviso: servono gli stati residui della CPU"));
                }
                amd.forward_batch(t, pos, false)?;
                nv.forward_batch_x(&amd.batch_states(t.len()), pos, logits)
            }
            Gpu::Remote(r) => {
                let s = r.block_to_border(t, None, pos)?;
                r.step(pos, t.len(), &s, logits)
            }
        }
    }
    /// Come `forward_batch_x` senza aspettare la fine (va chiuso con `batch_x_finish`).
    fn batch_x_start(&self, v: &[f32], pos: usize, logits: bool) -> Result<(), String> {
        match self {
            Gpu::Nvidia(g) => g.batch_x_start(v, pos, logits),
            Gpu::Amd(g) => g.batch_x_start(v, pos, logits),
            // Le schede AMD subito, la NVIDIA senza aspettare (intanto la CPU va avanti).
            Gpu::Mixed { amd, nv } => {
                amd.forward_batch_x(v, pos, false)?;
                nv.batch_x_start(&amd.batch_states(v.len() / amd.n_embd()), pos, logits)
            }
            // Tutto subito (l'altro PC lavora mentre questa CPU aspetta); i logit restano in
            // `out` per `batch_x_finish`.
            Gpu::Remote(r) => {
                let s = r.block_to_border(&[], Some(v), pos)?;
                r.step(pos, v.len() / r.n_embd, &s, logits).map(|_| ())
            }
        }
    }
    fn batch_x_finish(&self, logits: bool) -> Result<Option<&[f32]>, String> {
        match self {
            Gpu::Nvidia(g) => g.batch_x_finish(logits),
            Gpu::Amd(g) => g.batch_x_finish(logits),
            Gpu::Mixed { nv, .. } => nv.batch_x_finish(logits),
            Gpu::Remote(r) => Ok(logits.then(|| unsafe { &*r.out.get() }.as_slice())),
        }
    }
    /// Blocco con i vettori d'ingresso già pronti (n × n_embd).
    fn forward_batch_x(&self, v: &[f32], pos: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        match self {
            Gpu::Nvidia(g) => g.forward_batch_x(v, pos, logits),
            Gpu::Amd(g) => g.forward_batch_x(v, pos, logits),
            Gpu::Mixed { amd, nv } => {
                amd.forward_batch_x(v, pos, false)?;
                nv.forward_batch_x(&amd.batch_states(v.len() / amd.n_embd()), pos, logits)
            }
            Gpu::Remote(r) => {
                let s = r.block_to_border(&[], Some(v), pos)?;
                r.step(pos, v.len() / r.n_embd, &s, logits)
            }
        }
    }
}

/// Domanda elaborata a blocchi sulla GPU: logit dell'ultimo token in `logits`.
/// Domanda a blocchi con immagini: i blocchi che contengono posizioni d'immagine passano i
/// vettori (righe di embedding della CPU per i token, vettori dell'immagine per il resto).
/// `img(i)` dà il vettore della posizione i, se è un posto d'immagine.
fn gpu_prompt_img<'a>(g: &Gpu, m: &Model, ids: &[u32], pos0: usize, img: &dyn Fn(usize) -> Option<&'a [f32]>, logits: &mut [f32]) -> Result<(), String> {
    let nb = g.batch();
    let d = m.cfg.n_embd;
    let mut i = pos0;
    let end_all = pos0 + ids.len();
    while i < end_all {
        let end = (i + nb).min(end_all);
        let last = end == end_all;
        let res = if (i..end).any(|p| img(p).is_some()) {
            let mut v = alloc::vec![0.0f32; (end - i) * d];
            for p in i..end {
                let dst = &mut v[(p - i) * d..(p - i + 1) * d];
                match img(p) {
                    Some(e) => dst.copy_from_slice(e),
                    None => m.tok_embd.dequant_row(ids[p - pos0] as usize, dst),
                }
            }
            g.forward_batch_x(&v, i, last)?
        } else {
            g.forward_batch(&ids[i - pos0..end - pos0], i, last)?
        };
        if let Some(lg) = res {
            logits.copy_from_slice(lg);
        }
        i = end;
        net::poll();
    }
    Ok(())
}

/// `ids` sono i token dalla posizione `pos0` (quelli prima sono già nella cache KV).
fn gpu_prompt(g: &Gpu, ids: &[u32], pos0: usize, logits: &mut [f32]) -> Result<(), String> {
    let nb = g.batch();
    let mut i = 0;
    while i < ids.len() {
        let end = (i + nb).min(ids.len());
        if let Some(lg) = g.forward_batch(&ids[i..end], pos0 + i, end == ids.len())? {
            logits.copy_from_slice(lg);
        }
        i = end;
        net::poll();
    }
    Ok(())
}

/// CPU e GPU insieme nella domanda dei modelli divisi (`split_prompt`); spento per i confronti
/// (passi "sovrapponi-0/1" delle GPU).
pub static OVERLAP: AtomicBool = AtomicBool::new(true);

/// Domanda di un modello diviso con la domanda a blocchi sulla GPU: la CPU fa embedding e
/// primi strati a blocchi di `CPU_BATCH` token, la GPU il resto dagli stati residui. Con
/// `overlap` la GPU lavora sul blocco b mentre la CPU calcola il blocco b + 1 (prima si
/// aspettava la GPU a ogni blocco). Logit dell'ultimo token in `e.state.logits`. Errore:
/// (della GPU?, testo).
fn split_prompt<'a>(e: &mut Engine, ids: &[u32], start: usize, img_of: &dyn Fn(usize) -> Option<&'a [f32]>, overlap: bool) -> Result<(), (bool, String)> {
    let par = SmpPar;
    let simd = simd();
    let n_layers = e.gpu.as_ref().map_or(e.model.layers.len(), |g| g.first_layer());
    let nb = e.gpu.as_ref().map_or(0, |g| g.batch());
    if nb == 0 {
        return Err((false, String::from("domanda a blocchi non disponibile")));
    }
    let n_embd = e.model.cfg.n_embd;
    // Blocco mandato alla GPU e non ancora aspettato (con i logit?).
    let mut pending: Option<bool> = None;
    let finish = |e: &mut Engine, p: &mut Option<bool>| -> Result<(), (bool, String)> {
        if let Some(lg) = p.take() {
            let Some(g) = e.gpu.as_ref() else { return Ok(()) };
            match g.batch_x_finish(lg) {
                Ok(Some(l)) => e.state.logits.copy_from_slice(l),
                Ok(None) => {}
                Err(x) => return Err((true, x)),
            }
        }
        Ok(())
    };
    let mut i = start;
    while i < ids.len() {
        let j = (i + CPU_BATCH).min(ids.len());
        let inputs: Vec<allm_llm::model::Input> =
            (i..j).map(|k| img_of(k).map_or(allm_llm::model::Input::Token(ids[k]), allm_llm::model::Input::Embd)).collect();
        e.state.pos = i;
        // Intanto la GPU finisce il blocco prima.
        if let Err(x) = e.model.forward_batch(&mut e.state, &inputs, n_layers, j == ids.len(), &par, simd) {
            let _ = finish(e, &mut pending);
            return Err((false, x));
        }
        finish(e, &mut pending)?;
        let mut k = i;
        while k < j {
            let kend = (k + nb).min(j);
            let last = kend == ids.len();
            let vecs = e.state.batch_hidden_all(k - i, kend - i, n_embd);
            let Some(g) = e.gpu.as_ref() else { return Err((true, String::from("GPU non più disponibile"))) };
            if overlap && kend == j {
                g.batch_x_start(vecs, k, last).map_err(|x| (true, x))?;
                pending = Some(last);
            } else {
                match g.forward_batch_x(vecs, k, last) {
                    Ok(Some(l)) => e.state.logits.copy_from_slice(l),
                    Ok(None) => {}
                    Err(x) => return Err((true, x)),
                }
            }
            k = kend;
        }
        e.state.pos = j;
        net::poll();
        i = j;
    }
    finish(e, &mut pending)
}

/// Carica il modello sulla GPU pronta, se c'è: prima la NVIDIA (RTX 40/50, molto più veloce
/// delle RX 580), poi le AMD. `ctx` è il contesto voluto: con `exact` (chiesto
/// dall'utente) anche quando il modello va diviso con la CPU; altrimenti, se non entra
/// tutto, la divisione usa al massimo 8192 posizioni (più strati sulla GPU).
fn load_gpu(m: &Model, ctx: usize, exact: bool) -> Option<Result<Gpu, String>> {
    if crate::nvidia::llm_ready() {
        // Se il modello non entra tutto nella NVIDIA, le schede AMD pronte prendono gli
        // strati subito prima dei suoi (più veloci della CPU anche se più lente della NVIDIA),
        // anche a blocchi (gli stati del blocco passano dalla RAM di sistema).
        Some(crate::nvidia::llm_load(m, ctx, exact).map(|nv| {
            if nv.cpu_embed && crate::amdgpu::ready() && !NO_MIX.load(Ordering::Relaxed) {
                let min_first = crate::amdgpu::llm::MIN_FIRST.load(Ordering::Relaxed);
                match crate::amdgpu::llm::load_layers(m, nv.ctx, nv.first_layer, true, min_first) {
                    Ok(amd) => return Gpu::Mixed { amd, nv },
                    Err(e) => crate::warn!("Schede AMD non usate insieme alla NVIDIA: {}", e),
                }
            }
            Gpu::Nvidia(nv)
        }))
    } else if crate::amdgpu::ready() {
        Some(crate::amdgpu::llm::load(m, ctx, exact).map(Gpu::Amd))
    } else {
        None
    }
}

/// Divisione chiesta con /api/carica: altri PC del cluster nell'ordine del calcolo e,
/// facoltativi, i confini (primo strato di ciascuno di quei PC).
#[derive(Clone)]
pub struct SplitReq {
    pub peers: Vec<String>,
    pub borders: Option<Vec<usize>>,
}

/// Strati che entrano nelle GPU di un PC, come tappa in mezzo (senza uscita) e come ultimo
/// PC (con l'uscita), per la NVIDIA e per le schede AMD.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Cap {
    pub nv_mid: usize,
    pub nv_tail: usize,
    pub amd_mid: usize,
    pub amd_tail: usize,
}

/// Strati per PC (NVIDIA, AMD, CPU): prima le GPU NVIDIA, poi le AMD, nell'ordine dei PC; il
/// resto alla CPU di questo PC (`caps[0]`, che ha tutto il file). L'ultimo PC ha l'uscita.
/// Questo PC e l'ultimo hanno almeno uno strato (preso dal PC che ne ha di più); gli altri
/// possono restare a 0 (non servono).
fn assign_layers(n: usize, caps: &[Cap]) -> Vec<(usize, usize, usize)> {
    let k = caps.len();
    let last = k - 1;
    let mut a: Vec<(usize, usize, usize)> = alloc::vec![(0, 0, 0); k];
    let mut rem = n;
    for (i, c) in caps.iter().enumerate() {
        let cap = if i == last && i > 0 { c.nv_tail } else { c.nv_mid };
        a[i].0 = cap.min(rem);
        rem -= a[i].0;
    }
    for (i, c) in caps.iter().enumerate() {
        // Nell'ultimo PC l'uscita va sulla NVIDIA se ha strati, altrimenti sulle AMD.
        let cap = if i == last && i > 0 && a[i].0 == 0 { c.amd_tail } else { c.amd_mid };
        a[i].1 = cap.min(rem);
        rem -= a[i].1;
    }
    a[0].2 = rem;
    let total = |x: &(usize, usize, usize)| x.0 + x.1 + x.2;
    for need in [last, 0] {
        if total(&a[need]) > 0 {
            continue;
        }
        let Some(j) = (0..k).filter(|&j| j != need).max_by_key(|&j| total(&a[j])) else { break };
        let x = &mut a[j];
        if x.2 > 0 {
            x.2 -= 1;
        } else if x.1 > 0 {
            x.1 -= 1;
        } else if x.0 > 0 {
            x.0 -= 1;
        } else {
            continue;
        }
        a[need].2 = 1;
    }
    a
}

/// Chiede a un PC del cluster quanti strati entrano nelle sue GPU con il contesto `ctx`
/// (lui legge solo l'intestazione del file e toglie il suo modello).
fn peer_capacity(peer: &str, file_name: &str, ctx: usize) -> Result<Cap, String> {
    let body = format!(
        "{{\"file\":\"{}\",\"contesto\":{},\"da\":\"{}\"}}",
        http::json_escape(file_name),
        ctx,
        http::json_escape(&net::cluster::my_name())
    );
    let r = net::cluster::call(peer, "/api/cluster/parte/prepara", body.into_bytes(), 120)?;
    let j = core::str::from_utf8(&r).ok().and_then(|t| json::parse(t).ok()).ok_or("risposta non valida")?;
    if j.get("ok").and_then(Json::as_bool) != Some(true) {
        return Err(String::from(j.get("errore").and_then(Json::as_str).unwrap_or("rifiutato")));
    }
    let u = |k: &str| j.get(k).and_then(Json::as_f64).map_or(0, |v| v as usize);
    Ok(Cap { nv_mid: u("nvidia_mezzo"), nv_tail: u("nvidia_coda"), amd_mid: u("amd_mezzo"), amd_tail: u("amd_coda") })
}

/// Contesto che entra nella RAM di questo PC per la cache KV di `layers` strati sulla CPU
/// (al massimo `ctx`).
fn lower_ctx(m: &Model, ctx: usize, layers: usize) -> Result<usize, String> {
    let c = cpu_ctx(&m.cfg, ctx, layers);
    if c < 512 {
        return Err(format!("RAM insufficiente per la cache KV di {} strati sulla CPU", layers));
    }
    Ok(c)
}

/// Toglie la parte di un PC del cluster (caricata o solo preparata).
fn peer_release(peer: &str) {
    if let Err(e) = net::cluster::call(peer, "/api/cluster/parte/togli", Vec::new(), 20) {
        crate::warn!("Cluster: il PC {} non ha tolto la sua parte del modello: {}", peer, e);
    }
}

/// Modello diviso a strati con altri PC del cluster (`req.peers`, nell'ordine del calcolo):
/// questo PC fa i primi strati (CPU, poi schede AMD, poi NVIDIA), ogni altro PC i suoi,
/// l'ultimo anche l'uscita. Senza confini chiesti li sceglie questo PC secondo quanti strati
/// entrano nelle GPU di ciascuno (`assign_layers`). Serve lo stesso file (nome e SHA-256) su
/// tutti. `ctx` = contesto di tutti.
fn load_split(m: &Model, file_name: &str, sha: &str, req: &SplitReq, ctx: usize, cpu_only: bool) -> Result<Gpu, String> {
    let n = m.cfg.n_layer;
    let mut ctx = ctx;
    if req.peers.is_empty() || req.peers.len() >= n {
        return Err(String::from("numero di PC non valido per questo modello"));
    }
    // Tutti i file del modello (i pezzi, se è diviso in più file) con il loro SHA-256: ogni altro
    // PC deve averli uguali.
    let parts: Vec<(String, String)> = {
        let fl = http::FILES.lock();
        let sha_of = |n: &str| fl.iter().find(|f| f.name == n).map(|f| f.sha256.clone());
        match http::split_part(file_name) {
            Some((_, n)) => (1..=n).map(|k| http::split_name(file_name, k)).map(|nm| (nm.clone(), sha_of(&nm).unwrap_or_default())).collect(),
            None => alloc::vec![(String::from(file_name), String::from(sha))],
        }
    };
    for (i, p) in req.peers.iter().enumerate() {
        if req.peers[..i].contains(p) || *p == net::cluster::my_name() {
            return Err(format!("il PC {} compare due volte", p));
        }
        let missing = net::cluster::PEERS.lock().iter().find(|x| x.name == *p).map(|x| {
            let has = |nm: &str, s: &str| {
                !s.is_empty()
                    && (x.models.iter().any(|(m, _, ms)| m == nm && ms.eq_ignore_ascii_case(s)) || x.pieces.iter().any(|(m, ms)| m == nm && ms.eq_ignore_ascii_case(s)))
            };
            parts.iter().find(|(nm, s)| !has(nm, s)).map(|(nm, _)| nm.clone())
        });
        match missing {
            None => return Err(format!("il PC {} non è abbinato", p)),
            Some(Some(nm)) => return Err(format!("il PC {} non ha lo stesso file {} (stesso nome e SHA-256)", p, nm)),
            Some(None) => {}
        }
    }
    let nv_ok = !cpu_only && crate::nvidia::llm_ready();
    let amd_ok = !cpu_only && crate::amdgpu::ready();
    // Confini: chiesti, oppure dalle capacità delle GPU di tutti i PC.
    let (borders, plan): (Vec<usize>, Option<Vec<(usize, usize, usize)>>) = match &req.borders {
        Some(b) => {
            if b.len() != req.peers.len() || b.windows(2).any(|w| w[0] >= w[1]) || b[0] < 1 || *b.last().unwrap() >= n {
                return Err(String::from("confini non validi: uno per PC, crescenti, fra 1 e il numero di strati"));
            }
            // Senza GPU qui tutti gli strati prima del primo confine vanno alla CPU: il contesto
            // (lo stesso per tutti i PC) deve entrare nella sua RAM.
            if !nv_ok && !amd_ok {
                ctx = lower_ctx(m, ctx, b[0])?;
            }
            (b.clone(), None)
        }
        None => {
            let mut caps = alloc::vec![Cap {
                nv_mid: if nv_ok { crate::nvidia::llm_mid_layers(m, ctx) } else { 0 },
                amd_mid: if amd_ok { crate::amdgpu::llm::capacity(m, ctx, n - 1, 0) } else { 0 },
                ..Cap::default()
            }];
            for p in &req.peers {
                match peer_capacity(p, file_name, ctx) {
                    Ok(c) => caps.push(c),
                    Err(e) => {
                        for q in &req.peers {
                            peer_release(q);
                        }
                        return Err(format!("il PC {} non ha detto quanti strati può prendere: {}", p, e));
                    }
                }
            }
            let a = assign_layers(n, &caps);
            // Strati della CPU di questo PC: il contesto di tutti deve entrare nella sua RAM.
            let c2 = lower_ctx(m, ctx, a[0].2)?;
            if c2 < ctx {
                for p in &req.peers {
                    peer_release(p);
                }
                crate::info!("Cluster: contesto {} invece di {} (RAM di questo PC per {} strati sulla CPU): si ricomincia", c2, ctx, a[0].2);
                return load_split(m, file_name, sha, req, c2, cpu_only);
            }
            crate::info!(
                "Cluster: strati che entrano nelle GPU (NVIDIA/AMD, in mezzo e come ultimo): {}",
                caps.iter()
                    .enumerate()
                    .map(|(i, c)| format!("{} {}/{} {}/{}", if i == 0 { net::cluster::my_name() } else { req.peers[i - 1].clone() }, c.nv_mid, c.amd_mid, c.nv_tail, c.amd_tail))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            let mut b = Vec::new();
            let mut at = a[0].0 + a[0].1 + a[0].2;
            for x in &a[1..] {
                b.push(at);
                at += x.0 + x.1 + x.2;
            }
            (b, Some(a))
        }
    };
    // PC senza strati (le GPU degli altri bastano): non servono.
    let mut hops: Vec<Hop> = Vec::new();
    for (i, p) in req.peers.iter().enumerate() {
        let first = borders[i];
        let end = borders.get(i + 1).copied().unwrap_or(n);
        if first >= end {
            peer_release(p);
            continue;
        }
        hops.push(Hop { peer: p.clone(), first, end });
    }
    // Strati di questo PC e delle sue GPU.
    let border = hops.first().map_or(n, |h| h.first);
    let (want_nv, want_amd) = plan.as_ref().map_or((border, border), |a| (a[0].0, a[0].1));
    // Ogni altro PC carica la sua parte, uno dopo l'altro.
    let mut loaded: Vec<String> = Vec::new();
    let fail = |loaded: &[String], e: String| -> Result<Gpu, String> {
        for q in &req.peers {
            if !loaded.contains(q) {
                peer_release(q);
            }
        }
        for q in loaded {
            peer_release(q);
        }
        Err(e)
    };
    for h in &hops {
        let body = format!(
            "{{\"file\":\"{}\",\"contesto\":{},\"primo\":{},\"fine\":{},\"da\":\"{}\"}}",
            http::json_escape(file_name),
            ctx,
            h.first,
            h.end,
            http::json_escape(&net::cluster::my_name())
        );
        crate::info!("Cluster: il PC {} carica gli strati {}-{}{} di {} ...", h.peer, h.first, h.end - 1, if h.end == n { " e l'uscita" } else { "" }, file_name);
        let r = match net::cluster::call(&h.peer, "/api/cluster/parte/carica", body.into_bytes(), 900) {
            Ok(r) => r,
            Err(e) => return fail(&loaded, e),
        };
        let j = core::str::from_utf8(&r).ok().and_then(|t| json::parse(t).ok());
        let Some(j) = j.filter(|j| j.get("ok").and_then(Json::as_bool) == Some(true)) else {
            let why = core::str::from_utf8(&r).ok().and_then(|t| json::parse(t).ok()).and_then(|j| j.get("errore").and_then(Json::as_str).map(String::from));
            return fail(&loaded, format!("il PC {}: {}", h.peer, why.unwrap_or_else(|| String::from("rifiutato"))));
        };
        let u = |k: &str| j.get(k).and_then(Json::as_f64).map(|v| v as usize);
        if u("primo") != Some(h.first) || u("fine") != Some(h.end) || u("contesto") != Some(ctx) {
            loaded.push(h.peer.clone());
            return fail(&loaded, format!("il PC {} ha caricato una parte diversa da quella chiesta", h.peer));
        }
        crate::info!("Cluster: il PC {}: {}", h.peer, j.get("calcolo").and_then(Json::as_str).unwrap_or(""));
        loaded.push(h.peer.clone());
    }
    // GPU di questo PC: la NVIDIA gli ultimi strati prima del confine, le schede AMD quelli
    // subito prima, la CPU il resto.
    let mut nv = None;
    if nv_ok && want_nv > 0 {
        crate::nvidia::NV_MIN_FIRST.store(border - want_nv.min(border), Ordering::Relaxed);
        let r = crate::nvidia::llm_load_range(m, ctx, border);
        crate::nvidia::NV_MIN_FIRST.store(0, Ordering::Relaxed);
        match r {
            Ok(g) => {
                match mid_check(m, &g, border) {
                    Ok(s) => crate::info!("Cluster: tappa NVIDIA di questo PC (strati {}-{}) {}", g.first_layer, border - 1, s),
                    Err(e) => crate::warn!("Cluster: controllo della tappa NVIDIA non riuscito: {}", e),
                }
                nv = Some(g);
            }
            Err(e) => crate::warn!("Cluster: GPU NVIDIA di questo PC non usata: {}", e),
        }
    }
    let mut amd = None;
    let amd_end = nv.as_ref().map_or(border, |g| g.first_layer);
    if amd_ok && want_amd > 0 && amd_end > 0 {
        let min_first = amd_end - want_amd.min(amd_end);
        match crate::amdgpu::llm::load_layers(m, ctx, amd_end, true, min_first) {
            Ok(a) => amd = Some(a),
            Err(e) => crate::warn!("Cluster: schede AMD di questo PC non usate: {}", e),
        }
    }
    let mid = if amd.is_some() || nv.is_some() { Some(Mid { amd, nv }) } else { None };
    Ok(Gpu::Remote(alloc::boxed::Box::new(Remote {
        mid,
        hops,
        n_layer: n,
        n_embd: m.cfg.n_embd,
        n_vocab: m.cfg.n_vocab,
        ctx,
        out: core::cell::UnsafeCell::new(alloc::vec![0.0; m.cfg.n_vocab]),
        calls: core::cell::Cell::new((0, 0)),
    })))
}

/// Controllo della tappa NVIDIA al caricamento: stato residuo al confine di un token alla
/// posizione 0, calcolato dalla GPU e dalla CPU (cache della CPU di una posizione per gli
/// strati fino al confine). La posizione 0 della cache della GPU si riscrive alla prima
/// domanda (la conversazione in cache è vuota dopo un caricamento).
fn mid_check(m: &Model, nv: &crate::nvidia::NvModel, end: usize) -> Result<String, String> {
    let (par, simd) = (SmpPar, simd());
    // Un token qualunque del vocabolario.
    let token = (1000.min(m.cfg.n_vocab - 1)) as u32;
    let mut st = State::with_range(&m.cfg, 1, smp::online(), 0, end);
    let g0 = nv.first_layer;
    let t0 = cpu::rdtsc();
    let gpu = if g0 == 0 {
        m.forward_layers_in(&mut st, allm_llm::model::Input::Token(token), 0, end, &par, simd)?;
        nv.forward_state(token, None, 0)?.to_vec()
    } else {
        m.forward_layers_in(&mut st, allm_llm::model::Input::Token(token), 0, g0, &par, simd)?;
        let x = st.hidden().to_vec();
        st.pos = 0;
        let g = nv.forward_state(0, Some(&x), 0)?.to_vec();
        m.forward_layers_in(&mut st, allm_llm::model::Input::Embd(&x), g0, end, &par, simd)?;
        g
    };
    let (mut d2, mut n2) = (0f64, 0f64);
    for (a, b) in gpu.iter().zip(st.hidden()) {
        d2 += ((a - b) as f64) * ((a - b) as f64);
        n2 += (*b as f64) * (*b as f64);
    }
    let q = if n2 > 0.0 { d2 / n2 } else { 0.0 };
    // Radice senza libm (no_std).
    let rel = unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(q)))
    };
    if !rel.is_finite() || rel > 0.05 {
        return Err(format!("stato al confine diverso dalla CPU (differenza relativa {:.4})", rel));
    }
    Ok(format!("come la CPU al confine (differenza relativa {:.5}, {} ms)", rel, cpu::elapsed_us(t0) / 1000))
}

/// Prove: niente divisione fra marche diverse (passo NVIDIA "misto-0"; "misto-1" la riattiva).
pub static NO_MIX: AtomicBool = AtomicBool::new(false);

/// Contesto massimo accettato in ogni caso.
const CTX_MAX: usize = 1 << 20;

/// Posizioni che la RAM consente per la cache KV della CPU di `layers` strati, al massimo
/// `want` (multiplo di 256). Le allocazioni grandi vanno in un blocco fisico contiguo: conta
/// il blocco libero più grande (K e V insieme, con un margine).
fn cpu_ctx(cfg: &allm_llm::model::Config, want: usize, layers: usize) -> usize {
    if layers == 0 {
        return want;
    }
    let (total, largest) = crate::phys::stats();
    let per_pos = State::kv_bytes_for(cfg, 1, layers).max(1) as u64;
    let fit = (total.saturating_sub(1 << 30) / per_pos).min(largest.saturating_sub(256 << 20) / per_pos);
    (want as u64).min(fit) as usize / 256 * 256
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
static AVX2: AtomicBool = AtomicBool::new(false);
static AVX512: AtomicBool = AtomicBool::new(false);
static REQUESTS: AtomicU64 = AtomicU64::new(0);

/// Blocco di RAM contiguo più grande dopo aver tolto il modello letto dall'SSD (che si toglie
/// prima di caricarne un altro): per la compatibilità nel catalogo.
pub fn largest_after_unload() -> u64 {
    let mut blocks: Vec<(u64, u64)> =
        ENGINE.try_lock().and_then(|e| e.as_ref().and_then(|e| e._mem.as_ref().map(|m| m.blocks().to_vec()))).unwrap_or_default();
    blocks.extend(qwen4::resident_blocks());
    crate::phys::largest_if_freed(&blocks)
}

/// Impostazione nell'archivio dell'SSD: ultimo modello caricato e contesto chiesto.
const LAST_MODEL: &str = "impostazioni/ultimo-modello";
static LAST_SAVED: Mutex<String> = Mutex::new(String::new());

/// Ricorda il modello caricato, per ricaricarlo all'avvio (solo con l'archivio sull'SSD):
/// nome, contesto chiesto e scelta del modulo visivo.
fn remember_model(name: &str, ctx: usize) {
    if !crate::disco::archive_ready() || !http::FILES.lock().iter().any(|f| f.name == name && f.disk.is_some()) {
        return;
    }
    let text = format!("{}\n{}\n{}\n", name, ctx, if vision::enabled() { "immagini" } else { "senza-immagini" });
    if *LAST_SAVED.lock() == text {
        return;
    }
    match crate::disco::archive_store(LAST_MODEL, text.as_bytes()) {
        Ok(()) => *LAST_SAVED.lock() = text,
        Err(e) => crate::warn!("Ultimo modello non ricordato sull'SSD: {}", e),
    }
}

/// All'avvio: ricarica l'ultimo modello usato, se è ancora nell'archivio dell'SSD (dopo la
/// preparazione delle GPU, come lavoro del ciclo principale).
pub fn autoload() {
    let Some(text) = crate::disco::archive_get(LAST_MODEL) else { return };
    let text = String::from_utf8_lossy(&text).into_owned();
    let mut it = text.lines();
    let name = String::from(it.next().unwrap_or("").trim());
    let ctx = it.next().and_then(|c| c.trim().parse().ok()).unwrap_or(0);
    vision::ENABLED.store(it.next().map(str::trim) != Some("senza-immagini"), Ordering::Relaxed);
    *LAST_SAVED.lock() = text.clone();
    if name.is_empty() || !http::FILES.lock().iter().any(|f| f.name == name) {
        return;
    }
    crate::info!("Ultimo modello usato: {} (si ricarica)", name);
    net::push_job(http::Action::Load(name, ctx));
}

/// C'è una risposta nuova da salvare nella cache sull'SSD.
static CACHE_DIRTY: AtomicBool = AtomicBool::new(false);

/// Dopo ogni lavoro del ciclo principale: salva sull'SSD la conversazione dell'ultima risposta
/// (prima del lavoro successivo, anche un riavvio chiesto subito dopo).
pub fn save_cache() {
    if !CACHE_DIRTY.load(Ordering::Relaxed) {
        return;
    }
    let Some(mut g) = ENGINE.try_lock() else { return };
    CACHE_DIRTY.store(false, Ordering::Relaxed);
    if let Some(e) = g.as_mut() {
        cache::open(e);
        cache::save(e);
    }
}

/// Dopo il caricamento: legge l'intestazione della cache salvata sull'SSD per il modello.
fn open_cache() {
    if let Some(e) = ENGINE.lock().as_mut() {
        cache::open(e);
    }
}

/// Dove gira il modello caricato (per i messaggi).
fn loaded_device() -> String {
    if let Some(e) = ENGINE.lock().as_ref() {
        return device(e);
    }
    qwen4::ENGINE4.lock().as_ref().map(qwen4::device).unwrap_or_default()
}

/// Prima di riavviare GSP-RM (passo riavvia-gsp): niente modelli sulla GPU (si ricaricano
/// dopo con `autoload`).
pub fn unload_for_gpu_reset() {
    unload_all();
}

/// Toglie il modello caricato (di qualunque motore) e la sua memoria.
fn unload_all() {
    vision::unload();
    release_remote();
    *ENGINE.lock() = None;
    qwen4::unload();
    *http::MODEL_INFO.lock() = None;
    *http::MODEL_NAME.lock() = None;
    *http::MODEL_FILE.lock() = None;
    http::MODEL_GPU_PCT.store(0, Ordering::Relaxed);
}

/// File del modello caricato (per scegliere il modello chiesto da un client).
pub fn loaded_file() -> Option<String> {
    ENGINE.lock().as_ref().map(|e| e.file.clone()).or_else(|| qwen4::ENGINE4.lock().as_ref().map(|e| e.file.clone()))
}

/// Istruzioni del motore sulla CPU: le più veloci che la CPU ha e che superano l'autoverifica
/// dei prodotti (contro quelli scalari).
pub fn set_simd(avx2: bool, avx512: bool) {
    let check = |s: Simd| allm_llm::quant::self_test(s);
    if avx512 {
        match check(Simd::Avx512) {
            Ok(()) => {
                AVX512.store(true, Ordering::Relaxed);
                AVX2.store(true, Ordering::Relaxed);
                crate::ok!("Motore sulla CPU: prodotti AVX-512 VNNI (autoverifica superata)");
                return;
            }
            Err(e) => crate::warn!("Motore sulla CPU: autoverifica AVX-512 fallita ({}): uso AVX2", e),
        }
    }
    if avx2 {
        match check(Simd::Avx2) {
            Ok(()) => AVX2.store(true, Ordering::Relaxed),
            Err(e) => crate::warn!("Motore sulla CPU: autoverifica AVX2 fallita ({}): uso il codice scalare", e),
        }
    }
}

fn simd() -> Simd {
    if AVX512.load(Ordering::Relaxed) {
        Simd::Avx512
    } else if AVX2.load(Ordering::Relaxed) {
        Simd::Avx2
    } else {
        Simd::Scalar
    }
}

fn publish_info(e: &Engine, tps: f64) {
    let c = &e.model.cfg;
    *http::MODEL_INFO.lock() = Some(format!(
        "{{\"nome\":\"{}\",\"file\":\"{}\",\"architettura\":\"{}\",\"strati\":{},\"dimensione\":{},\"vocabolario\":{},\
         \"contesto\":{},\"pesi_byte\":{},\"cache_kv_byte\":{},\"token_al_secondo\":{:.1},\"dispositivo\":\"{}\",\"dispositivo_en\":\"{}\"}}",
        http::json_escape(&e.name),
        http::json_escape(&e.file),
        c.arch,
        c.n_layer,
        c.n_embd,
        c.n_vocab,
        e.gpu.as_ref().map_or(e.state.ctx, |g| g.ctx().min(e.state.ctx)),
        e.model.weight_bytes(),
        e.state.kv_bytes(),
        tps,
        device(e),
        device_en(&device(e))
    ));
    *http::MODEL_NAME.lock() = Some(e.name.clone());
    *http::MODEL_FILE.lock() = Some(e.file.clone());
    let pct = match &e.gpu {
        Some(g) if g.first_layer() > 0 => ((g.n_layer() - g.first_layer()) * 100 / g.n_layer().max(1)) as u32,
        Some(g) if g.cpu_embed() => 99,
        Some(_) => 100,
        None => 0,
    };
    http::MODEL_GPU_PCT.store(pct, Ordering::Relaxed);
    http::MODEL_CTX.store(e.state.ctx, Ordering::Relaxed);
}

/// Carica un file GGUF già scaricato in memoria. `ctx_req`: contesto chiesto (0 = il
/// più grande che entra nella memoria, fino a quello nativo del modello).
pub fn load(file_name: &str, ctx_req: usize) -> Result<String, String> {
    let r = load_inner(file_name, ctx_req);
    // Caricamento fallito dopo aver già tolto il modello di prima: la pagina e /api/ps non
    // devono più mostrarlo.
    if r.is_err() && ENGINE.lock().is_none() && qwen4::ENGINE4.lock().is_none() {
        unload_all();
    }
    r
}

fn load_inner(file_name: &str, ctx_req: usize) -> Result<String, String> {
    // (Qwen4 ha un motore suo e la scelta non lo riguarda: vale solo per questo caricamento.)
    let cpu_only = CPU_ONLY.swap(false, Ordering::Relaxed);
    let split = CLUSTER_SPLIT.lock().take();
    // Un modello diviso con un altro PC: prima si avvisa che la sua parte non serve più.
    release_remote();
    // Modello diviso in più file: si parte dal primo pezzo e servono tutti.
    let files: Vec<http::MemFile> = {
        let fl = http::FILES.lock();
        let get = |n: &str| fl.iter().find(|f| f.name == n).cloned();
        match http::split_part(file_name) {
            Some((_, n)) => (1..=n)
                .map(|k| {
                    let name = http::split_name(file_name, k);
                    get(&name).ok_or_else(|| format!("manca il pezzo {} di {} ({}): scaricalo prima", k, n, name))
                })
                .collect::<Result<_, _>>()?,
            None => alloc::vec![get(file_name).ok_or("file non trovato")?],
        }
    };
    let f = files[0].clone();
    let file_name = f.name.as_str();
    // Il modulo visivo del modello precedente si toglie subito (si ricarica quello giusto).
    vision::unload();
    // File sull'SSD: il modello in uso va tolto prima, la RAM serve a quello nuovo. I file
    // già in memoria ci restano finché non li si elimina.
    if files.iter().any(|f| f.addr == 0) {
        unload_all();
    }
    let (g, mem) = file::read_model(&files)?;
    // Qwen4 (qwen4exp) ha un motore suo (ai_qwen4.rs); un modello alla volta.
    if g.get_str("general.architecture") == Some("qwen4exp") {
        *ENGINE.lock() = None;
        qwen4::unload();
        return qwen4::load(&files, g, mem, ctx_req);
    }
    qwen4::unload();
    let model = Model::load(&g)?;
    let tok = Tokenizer::load(&g)?;
    let native = model.cfg.ctx_train.clamp(512, CTX_MAX);
    let want = if ctx_req > 0 { ctx_req.clamp(512, native) } else { native } / 256 * 256;
    // Il modello precedente (e la sua copia nella VRAM) va liberato prima.
    *ENGINE.lock() = None;
    // Prima la GPU (decide contesto e strati), poi la cache KV della CPU solo per gli strati
    // che restano alla CPU.
    crate::nvidia::set_vram_reserve(vision::reserve_for(&model.cfg.arch));
    let gpu_res = match &split {
        Some(req) => Some(load_split(&model, file_name, &f.sha256, req, if ctx_req > 0 { want } else { want.min(8192) }, cpu_only)),
        None if cpu_only => None,
        None => load_gpu(&model, want, ctx_req > 0),
    };
    crate::nvidia::set_vram_reserve(0);
    if let (Some(req), Some(Err(e))) = (&split, &gpu_res) {
        return Err(format!("modello non diviso con {}: {}", req.peers.join(", "), e));
    }
    let (gpu, gpu_note) = match gpu_res {
        Some(Ok(g)) => (Some(g), String::new()),
        Some(Err(err)) => (None, format!("; GPU non usata: {}", err)),
        None => (None, String::new()),
    };
    let c = &model.cfg;
    let (ctx, kv_layers) = match &gpu {
        Some(g) => (g.ctx(), if g.cpu_embed() { g.first_layer() } else { 0 }),
        // Sulla sola CPU, in automatico, al massimo 8192 posizioni: oltre la generazione è
        // comunque lentissima e la cache KV occuperebbe gigabyte di RAM.
        None => (cpu_ctx(c, if ctx_req > 0 { want } else { want.min(8192) }, c.n_layer), c.n_layer),
    };
    if ctx < 512 || cpu_ctx(c, ctx, kv_layers) < ctx {
        return Err(format!(
            "RAM insufficiente per la cache KV di {} strati sulla CPU (contesto {}, {} MiB){}",
            kv_layers,
            ctx.max(512),
            State::kv_bytes_for(c, ctx.max(512), kv_layers) >> 20,
            gpu_note
        ));
    }
    let state = State::with_layers(c, ctx, smp::online(), kv_layers);
    let name = if c.name.is_empty() { String::from(file_name) } else { c.name.clone() };
    let mut summary = format!(
        "{} ({}): {} strati, dimensione {}, {} teste ({} KV), vocabolario {}, pesi {} MiB, contesto {} (nativo {}{}), cache KV sulla CPU {} MiB{}",
        name,
        c.arch,
        c.n_layer,
        c.n_embd,
        c.n_head,
        c.n_head_kv,
        c.n_vocab,
        model.weight_bytes() >> 20,
        ctx,
        native,
        if ctx_req > 0 { format!(", chiesto {}", ctx_req) } else { String::new() },
        state.kv_bytes() >> 20,
        gpu_note
    );
    let mut e = Engine { name, file: String::from(file_name), model, tok, state, gpu: None, ctx_req, cached: Mutex::new(Vec::new()), ring_keys: Vec::new(), ring_live: true, side_keys: Vec::new(), saved: Vec::new(), conv_clock: 0, disk: None, disk_open: false, _mem: mem };
    if let Some(g) = gpu {
        let kv8 = match &g {
            Gpu::Nvidia(n) | Gpu::Mixed { nv: n, .. } => n.kv8,
            _ => false,
        };
        summary = format!(
            "{}; sulla GPU {}: {} MiB nella VRAM{}{} in {} ms",
            summary,
            g.name(),
            g.vram_bytes() >> 20,
            g.split(),
            if kv8 { ", cache KV a 8 bit" } else { "" },
            g.upload_ms()
        );
        e.gpu = Some(g);
        summary = format!("{}; calcolo: {}", summary, device(&e));
    }
    let arch = e.model.cfg.arch.clone();
    publish_info(&e, 0.0);
    *ENGINE.lock() = Some(e);
    summary.push_str(&vision::load_for(&arch));
    Ok(summary)
}

/// Un passo del modello con la GPU: se il modello è diviso, embedding e primi
/// strati sulla CPU (la sua cache KV), poi gli altri strati e l'uscita sulla GPU.
#[allow(clippy::too_many_arguments)]
fn gpu_forward<'g>(
    model: &Model,
    st: &mut State,
    g: &'g Gpu,
    t: u32,
    img: Option<&[f32]>,
    pos: usize,
    par: &dyn Parallel,
    simd: Simd,
) -> Result<&'g [f32], String> {
    let input = img.map_or(allm_llm::model::Input::Token(t), allm_llm::model::Input::Embd);
    if g.cpu_embed() {
        st.pos = pos;
        model.forward_head_in(st, input, g.first_layer(), par, simd)?;
        g.forward_x(st.hidden(), pos)
    } else {
        st.pos = pos + 1;
        match (img, g) {
            (None, _) => g.forward(t, pos),
            // Vettore d'immagine al posto della riga di embedding.
            (Some(v), Gpu::Nvidia(n)) => n.forward_x(v, pos),
            (Some(_), _) => Err(String::from("immagini non ancora supportate sulla GPU AMD")),
        }
    }
}

/// `device` in inglese (campo "dispositivo_en" per la pagina in inglese): poche parole fisse.
pub(crate) fn device_en(it: &str) -> String {
    it.replace(" schede)", " cards)")
        .replace(" e NVIDIA", " and NVIDIA")
        .replace(" strati su ", " layers of ")
        .replace(" strato su ", " layer of ")
        .replace(") e CPU", ") and CPU")
        .replace("(embedding sulla CPU)", "(embedding on the CPU)")
}

/// Dove gira il modello, per la pagina e i messaggi.
fn device(e: &Engine) -> String {
    match &e.gpu {
        Some(g) if g.first_layer() > 0 => {
            let k = g.n_layer() - g.first_layer();
            format!("GPU {} ({} {} su {}) e CPU", g.name(), k, if k == 1 { "strato" } else { "strati" }, g.n_layer())
        }
        Some(g) if g.cpu_embed() => format!("GPU {} (embedding sulla CPU)", g.name()),
        Some(g) => format!("GPU {}", g.name()),
        None => String::from("CPU"),
    }
}

/// Passo "modello-lungo": il contesto lungo sulla GPU, con il modello tutto sulla GPU e la
/// domanda a blocchi. (1) A 4096 posizioni i due percorsi indipendenti, un token alla volta
/// (attn_rope) e a blocchi (attn_part_b), devono dare gli stessi logit (la CPU sarebbe
/// troppo lenta su tante posizioni). (2) "Ago nel pagliaio": un codice all'inizio di un
/// testo che riempie quasi tutto il contesto, chiesto alla fine; velocità della domanda e
/// della generazione a quella profondità.
pub fn gpu_long_test() -> Result<String, String> {
    let mut notes = Vec::new();
    let (ctx, filler_ids) = {
        let guard = ENGINE.lock();
        let e = guard.as_ref().ok_or("nessun modello caricato (POST /api/carica)")?;
        e.cached.lock().clear(); // le prove riscrivono la cache KV
        let g = e.gpu.as_ref().ok_or("modello non sulla GPU")?;
        if g.batch() == 0 || g.cpu_embed() {
            return Err(String::from("serve il modello tutto sulla GPU con la domanda a blocchi"));
        }
        let unit = e.tok.encode(" Il fiume scorreva lento fra i campi di grano, e nessuno ricordava più da quanto tempo.", false);
        // (1) Coerenza dei due percorsi a 4096 posizioni (o meno, se il contesto è piccolo).
        let n = 4096usize.min(g.ctx().saturating_sub(1));
        let toks: Vec<u32> = (0..n).map(|i| unit[i % unit.len()]).collect();
        let t0 = cpu::rdtsc();
        let mut one = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            one = g.forward(t, i)?.to_vec();
            if i % 64 == 0 {
                net::poll();
            }
        }
        let one_us = cpu::elapsed_us(t0);
        let mut lb = alloc::vec![0f32; one.len()];
        let t0 = cpu::rdtsc();
        gpu_prompt(g, &toks, 0, &mut lb)?;
        let b_us = cpu::elapsed_us(t0);
        let d = lb.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        let am = |v: &[f32]| v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        notes.push(format!(
            "{} posizioni: uno alla volta {:.0} token/s, a blocchi {:.0} token/s; differenza massima dei logit finali {:.4}, stesso token più probabile: {}",
            n,
            n as f64 * 1e6 / one_us.max(1) as f64,
            n as f64 * 1e6 / b_us.max(1) as f64,
            d,
            if am(&lb) == am(&one) { "sì" } else { "no" }
        ));
        (g.ctx(), unit)
    };
    // (2) Ago nel pagliaio, con la chat vera (modello di conversazione, generazione greedy).
    let unit_text = " Il fiume scorreva lento fra i campi di grano, e nessuno ricordava più da quanto tempo.";
    let reps = (ctx.saturating_sub(400) / filler_ids.len().max(1)).max(1);
    let mut text = String::from("Ricorda bene: il codice segreto è 4729.");
    for _ in 0..reps {
        text.push_str(unit_text);
    }
    text.push_str("\n\nQual è il codice segreto scritto all'inizio? Rispondi solo con il numero.");
    let mut answer = String::new();
    let r = chat(&[Msg::new("user", &text)], &[], &[], Effort::Off, 64, 0.0, 1.0, |t, _| {
        answer.push_str(t);
        true
    })?;
    let found = answer.contains("4729");
    notes.push(format!(
        "ago nel pagliaio a {} token (contesto {}): domanda {:.1} s ({:.0} token/s), generazione {:.1} token/s, risposta {:?}: codice {}",
        r.prompt_tokens,
        ctx,
        r.prompt_ns as f64 / 1e9,
        r.prompt_tokens as f64 / (r.prompt_ns as f64 / 1e9).max(1e-9),
        r.tokens_per_s,
        answer.trim(),
        if found { "trovato" } else { "NON trovato" }
    ));
    let msg = notes.join("; ");
    if found { Ok(msg) } else { Err(msg) }
}

/// Profilo di un token sulla GPU NVIDIA (tempo per programma, dai timestamp della GPU).
pub fn gpu_profile() -> Result<String, String> {
    if qwen4::loaded() {
        return qwen4::gpu_profile();
    }
    let guard = ENGINE.lock();
    let e = guard.as_ref().ok_or("nessun modello caricato (POST /api/carica)")?;
    e.cached.lock().clear(); // le prove riscrivono la cache KV
    match &e.gpu {
        Some(Gpu::Nvidia(g)) => {
            let tok = e.tok.encode("Ciao", false).first().copied().unwrap_or(0);
            let t = g.time_tokens(tok, 100)?;
            let mut r = format!("{}; {}", t, g.profile(tok, 100)?);
            // Un token alla volta più in profondità, dove pesa l'attenzione (solo tempi: la
            // cache in quelle posizioni ha valori qualsiasi), e il profilo a metà contesto.
            for at in [4096usize, 65536, 262144, 524288, g.ctx.saturating_sub(64) & !255] {
                if at > 100 && at + 32 < g.ctx {
                    r.push_str(&format!("; a {} posizioni: {}", at, g.time_tokens(tok, at)?));
                    net::poll();
                }
            }
            if g.ctx > 8192 {
                r.push_str(&format!("; a metà contesto: {}", g.profile(tok, (g.ctx / 2) & !255)?));
            }
            if g.batch_size() > 0 && g.ctx > 512 {
                r.push_str(&format!("; {}", g.profile_batch(tok, 480)?));
            }
            // Anche a metà del contesto, dove pesa l'attenzione (solo tempi: la cache oltre le
            // posizioni scritte ha valori qualsiasi).
            if g.batch_size() > 0 && g.ctx > 8192 {
                r.push_str(&format!("; {}", g.profile_batch(tok, (g.ctx / 2) & !255)?));
            }
            Ok(r)
        }
        _ => Err(String::from("profilo disponibile solo con il modello sulla GPU NVIDIA")),
    }
}

/// Energia dell'inferenza sulla GPU NVIDIA con vari limiti di potenza (passo
/// "modello-energia").
pub fn gpu_energy() -> Result<String, String> {
    let guard = ENGINE.lock();
    let e = guard.as_ref().ok_or("nessun modello caricato (POST /api/carica)")?;
    e.cached.lock().clear(); // le prove riscrivono la cache KV
    match &e.gpu {
        Some(Gpu::Nvidia(g)) => g.energy(e.tok.encode("Ciao", false).first().copied().unwrap_or(0)),
        _ => Err(String::from("misura disponibile solo con il modello sulla GPU NVIDIA")),
    }
}

/// Prova del motore sulla GPU: gli stessi token sulla CPU e sulla GPU, confronto
/// dei logit; poi 32 token greedy su entrambe e velocità.
pub fn gpu_test() -> Result<String, String> {
    if qwen4::loaded() {
        return qwen4::gpu_test();
    }
    let mut guard = ENGINE.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato (POST /api/carica)")?;
    e.cached.lock().clear(); // le prove riscrivono la cache KV
    gpu_test_inner(e)
}

/// Come `gpu_test`, ma con bias Q/K/V artificiali in tutti gli strati (prova del
/// percorso dei bias di Qwen2.5 sulla GPU senza un modello Qwen2.5); poi li toglie.
pub fn gpu_test_bias() -> Result<String, String> {
    let mut guard = ENGINE.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato (POST /api/carica)")?;
    e.cached.lock().clear(); // le prove riscrivono la cache KV
    let c = &e.model.cfg;
    let (q_dim, kv_dim) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    // Valori pseudo-casuali in [-0.05, 0.05]: il modello resta utilizzabile.
    let fake = |n: usize, k: f32| -> Option<Vec<f32>> {
        Some((0..n).map(|i| ((((i as u32).wrapping_mul(2_654_435_761) ^ (k as u32 * 97)) % 1000) as f32 / 1000.0 - 0.5) * 0.1).collect())
    };
    for (l, layer) in e.model.layers.iter_mut().enumerate() {
        layer.q_bias = fake(q_dim, l as f32);
        layer.k_bias = fake(kv_dim, l as f32 + 1.0);
        layer.v_bias = fake(kv_dim, l as f32 + 2.0);
    }
    e.gpu = None;
    let res = load_gpu(&e.model, e.state.ctx, true).unwrap_or_else(|| Err(String::from("nessuna GPU pronta"))).and_then(|g| {
        e.gpu = Some(g);
        gpu_test_inner(e)
    });
    for layer in e.model.layers.iter_mut() {
        layer.q_bias = None;
        layer.k_bias = None;
        layer.v_bias = None;
    }
    e.gpu = None;
    e.gpu = load_gpu(&e.model, e.state.ctx, true).and_then(|r| r.ok());
    res.map(|r| format!("con bias Q/K/V artificiali: {}", r))
}

fn gpu_test_inner(e: &mut Engine) -> Result<String, String> {
    let mut notes = Vec::new();
    // Avanzamento sulla console con le temperature: se il PC si ferma (il 26/12/2026 il
    // portatile si è spento durante la prova) si sa in quale fase.
    let t_start = cpu::rdtsc();
    let fase = |nome: &str| {
        let cpu_t = crate::arch::perf::package_temp().map(|t| format!("{} °C", t)).unwrap_or_else(|| String::from("?"));
        crate::kprintln!(
            "         prova del modello, {:.1} s: {} (CPU {}; GPU NVIDIA {})",
            cpu::elapsed_us(t_start) as f64 / 1e6,
            nome,
            cpu_t,
            crate::nvidia::sensors_short()
        );
    };
    fase("inizio, domanda un token alla volta su CPU e GPU");
    if e.gpu.is_none() {
        let g = load_gpu(&e.model, e.state.ctx, true).unwrap_or_else(|| Err(String::from("nessuna GPU pronta")))?;
        notes.push(format!(
            "pesi e cache nella VRAM della GPU {}: {} MiB{} in {} ms, {} lanci per token",
            g.name(),
            g.vram_bytes() >> 20,
            g.split(),
            g.upload_ms(),
            g.dispatches()
        ));
        e.gpu = Some(g);
    }
    let g = e.gpu.as_ref().unwrap();
    let ids = e.tok.encode(&tokenizer::chat_prompt_messages(&e.model.cfg.arch, &[("user", "Qual è la capitale dell'Italia?")]), e.tok.add_bos);
    let par = SmpPar;
    let simd = simd();
    e.state.pos = 0;
    // Riferimento sulla CPU in uno stato a parte, con la cache KV di tutti gli strati: quello
    // del motore ce l'ha solo per gli strati che la CPU calcola (nessuno se il modello sta
    // tutto sulla GPU).
    let mut cs = State::new(&e.model.cfg, e.state.ctx.min(1024), smp::online());
    let argmax = |v: &[f32]| v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
    let (mut max_diff, mut max_logit, mut same) = (0f32, 0f32, 0usize);
    let (mut cpu_us, mut gpu_us) = (0u64, 0u64);
    let mut gpu_last: Vec<f32> = Vec::new();
    for (i, &tk) in ids.iter().enumerate() {
        let t0 = cpu::rdtsc();
        e.model.forward(&mut cs, tk, &par, simd)?;
        cpu_us += cpu::elapsed_us(t0);
        let t0 = cpu::rdtsc();
        let lg = gpu_forward(&e.model, &mut e.state, g, tk, None, i, &par, simd)?;
        gpu_us += cpu::elapsed_us(t0);
        if i + 1 == ids.len() {
            gpu_last = lg.to_vec();
        }
        for (a, b) in lg.iter().zip(cs.logits.iter()) {
            let d = (a - b).abs();
            if !(d <= max_diff) {
                max_diff = if d.is_nan() { f32::INFINITY } else { d };
            }
            max_logit = max_logit.max(b.abs());
        }
        if argmax(lg) == argmax(&cs.logits) {
            same += 1;
        }
        net::poll();
    }
    notes.push(format!(
        "domanda di {} token: stesso token più probabile {}/{}, differenza massima dei logit {:.4} (logit fino a {:.1}); CPU {:.1} ms/token, GPU {:.1} ms/token",
        ids.len(),
        same,
        ids.len(),
        max_diff,
        max_logit,
        cpu_us as f64 / 1e3 / ids.len() as f64,
        gpu_us as f64 / 1e3 / ids.len() as f64
    ));
    // Domanda a blocchi: stessi logit dell'ultimo token dei token uno alla volta (riscrive
    // K e V della domanda nella cache: la generazione che segue parte da lì).
    fase("domanda a blocchi");
    if g.batch() > 0 && !g.cpu_embed() {
        let mut lb = alloc::vec![0f32; e.state.logits.len()];
        let t0 = cpu::rdtsc();
        gpu_prompt(g, &ids, 0, &mut lb)?;
        let us = cpu::elapsed_us(t0);
        let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        notes.push(format!(
            "domanda a blocchi di {} ({} token per blocco): {:.1} ms (uno alla volta {:.1} ms); differenza massima dei logit dell'ultimo token rispetto ai token uno alla volta {:.4}, rispetto alla CPU {:.4} (uno alla volta {:.4}); stesso token più probabile: {}",
            ids.len(),
            g.batch(),
            us as f64 / 1e3,
            gpu_us as f64 / 1e3,
            diff(&lb, &gpu_last),
            diff(&lb, &cs.logits),
            diff(&gpu_last, &cs.logits),
            if argmax(&lb) == argmax(&gpu_last) { "sì" } else { "no" }
        ));
    } else if g.batch() > 0 {
        // Modello diviso: primi strati sulla CPU a blocchi, poi gli strati della GPU a blocchi
        // dagli stati residui (come nella chat), prima aspettando la GPU a ogni blocco, poi con
        // CPU e GPU sovrapposte: stessi conti, logit uguali.
        let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        let first = g.first_layer();
        let nb = g.batch();
        let mut runs = Vec::new();
        for overlap in [false, true] {
            let t0 = cpu::rdtsc();
            e.state.pos = 0;
            split_prompt(e, &ids, 0, &|_| None, overlap).map_err(|(_, x)| x)?;
            runs.push((cpu::elapsed_us(t0), e.state.logits.clone()));
        }
        let lb = &runs[0].1;
        notes.push(format!(
            "domanda a blocchi del modello diviso ({} strati sulla CPU, {} token per blocco): {:.1} ms (uno alla volta {:.1} ms), con CPU e GPU sovrapposte {:.1} ms (differenza dei logit {:.4}); differenza massima dei logit dell'ultimo token rispetto ai token uno alla volta {:.4}, rispetto alla CPU {:.4} (uno alla volta {:.4}); stesso token più probabile: {}",
            first,
            nb,
            runs[0].0 as f64 / 1e3,
            gpu_us as f64 / 1e3,
            runs[1].0 as f64 / 1e3,
            diff(&runs[1].1, lb),
            diff(lb, &gpu_last),
            diff(lb, &cs.logits),
            diff(&gpu_last, &cs.logits),
            if argmax(lb) == argmax(&gpu_last) { "sì" } else { "no" }
        ));
    } else {
        notes.push(format!("domanda un token alla volta: {}", g.batch_note()));
    }
    let g = e.gpu.as_ref().ok_or("GPU non più disponibile")?;
    // Generazione greedy: prima la CPU, poi la GPU (dalla stessa cache della domanda).
    fase("generazione greedy");
    let n = 32;
    let start = ids.len();
    let mut cpu_ids = Vec::new();
    let mut next = argmax(&cs.logits) as u32;
    let t0 = cpu::rdtsc();
    for _ in 0..n {
        cpu_ids.push(next);
        e.model.forward(&mut cs, next, &par, simd)?;
        next = argmax(&cs.logits) as u32;
    }
    let cpu_tps = n as f64 / (cpu::elapsed_us(t0) as f64 / 1e6);
    let mut gpu_ids = Vec::new();
    let mut next = cpu_ids[0];
    let t0 = cpu::rdtsc();
    for i in 0..n {
        gpu_ids.push(next);
        next = argmax(gpu_forward(&e.model, &mut e.state, g, next, None, start + i, &par, simd)?) as u32;
    }
    let gpu_tps = n as f64 / (cpu::elapsed_us(t0) as f64 / 1e6);
    let text = |v: &[u32]| String::from_utf8_lossy(&v.iter().flat_map(|&t| e.tok.token_bytes(t)).collect::<Vec<u8>>()).into_owned();
    let equal = cpu_ids.iter().zip(&gpu_ids).take_while(|(a, b)| a == b).count();
    notes.push(format!(
        "generazione greedy di {} token: CPU {:.1} token/s, GPU {:.1} token/s, uguali i primi {}; GPU: {:?}",
        n,
        cpu_tps,
        gpu_tps,
        equal,
        text(&gpu_ids)
    ));
    if equal < n {
        notes.push(format!("CPU: {:?}", text(&cpu_ids)));
    }
    // Domanda lunga (i token della domanda ripetuti): uno alla volta e a blocchi.
    let long = 512usize.min(g.ctx().saturating_sub(1));
    if g.batch() > 0 && long > g.batch() && !g.cpu_embed() {
        fase("domanda lunga un token alla volta");
        let toks: Vec<u32> = (0..long).map(|i| ids[i % ids.len()]).collect();
        let t0 = cpu::rdtsc();
        let mut one = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            one = g.forward(t, i)?.to_vec();
            if i % 32 == 0 {
                net::poll();
            }
        }
        let one_us = cpu::elapsed_us(t0);
        let mut lb = alloc::vec![0f32; e.state.logits.len()];
        fase("domanda lunga a blocchi");
        let t0 = cpu::rdtsc();
        gpu_prompt(g, &toks, 0, &mut lb)?;
        let b_us = cpu::elapsed_us(t0);
        let max_d = lb.iter().zip(&one).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
        // Percorsi diversi: confronto con la CPU ogni 64 posizioni (uno alla volta) e alla
        // fine (anche a blocchi), per sapere quale sbaglia e da dove.
        if max_d > 5.0 {
            let dmax = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
            cs.pos = 0;
            let mut checks = Vec::new();
            let mut cpu_at: Vec<(usize, Vec<f32>)> = Vec::new();
            let marks = [32usize, 64, 96, 128, 224, 256, 288, 320, 448];
            for (i, &t) in toks.iter().enumerate() {
                e.model.forward(&mut cs, t, &par, simd)?;
                let gl = g.forward(t, i)?.to_vec();
                if (i + 1) % 64 == 0 || i + 1 == toks.len() {
                    checks.push(format!("{}: {:.2}", i + 1, dmax(&gl, &cs.logits)));
                }
                if marks.contains(&(i + 1)) {
                    cpu_at.push((i + 1, cs.logits.clone()));
                }
                net::poll();
            }
            let end = dmax(&lb, &cs.logits);
            // A blocchi su prefissi: ultimo token contro la CPU.
            let mut pre = Vec::new();
            for (len, cl) in &cpu_at {
                gpu_prompt(g, &toks[..*len], 0, &mut lb)?;
                pre.push(format!("{}: {:.2}", len, dmax(&lb, cl)));
            }
            fase("fine del confronto per posizione");
            notes.push(format!(
                "confronto con la CPU, differenza massima dei logit uno alla volta per posizione [{}]; a blocchi alla fine {:.2}, sui prefissi [{}]",
                checks.join(", "),
                end,
                pre.join(", ")
            ));
        }
        notes.push(format!(
            "domanda di {} token: uno alla volta {:.0} ms ({:.0} token/s), a blocchi {:.0} ms ({:.0} token/s, {:.1} volte più veloce); differenza massima dei logit finali {:.4}, stesso token più probabile: {}",
            long,
            one_us as f64 / 1e3,
            long as f64 * 1e6 / one_us.max(1) as f64,
            b_us as f64 / 1e3,
            long as f64 * 1e6 / b_us.max(1) as f64,
            one_us as f64 / b_us.max(1) as f64,
            max_d,
            if argmax(&lb) == argmax(&one) { "sì" } else { "no" }
        ));
    }
    Ok(notes.join("; "))
}

pub struct ChatResult {
    pub text: String,
    /// Ragionamento del modello (vuoto se non chiesto).
    pub reasoning: String,
    /// Chiamate agli strumenti (finish = "tool_calls").
    pub calls: Vec<ToolCall>,
    /// Token della domanda già nella cache KV (riusati dalla conversazione precedente).
    pub reused: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tokens_per_s: f64,
    pub finish: &'static str,
    /// Durate in nanosecondi: elaborazione della domanda e generazione.
    pub prompt_ns: u64,
    pub gen_ns: u64,
}

/// Testo generato: UTF-8 completo (un carattere può stare su più token), chiamate agli
/// strumenti lette dall'analizzatore del formato del modello, testo da mostrare.
pub(super) struct Out {
    parser: OutParser,
    bytes: Vec<u8>,
    emitted: usize,
    pub text: String,
    pub reasoning: String,
}

/// Testo dato al client: (pezzo, true se è ragionamento); false: il client non vuole altro.
pub(super) type OnText<'a> = dyn FnMut(&str, bool) -> bool + 'a;

impl Out {
    pub fn new(arch: &str, tools: &[Json], effort: Effort) -> Out {
        Out { parser: OutParser::new(arch, tools, effort, cpu::rdtsc()), bytes: Vec::new(), emitted: 0, text: String::new(), reasoning: String::new() }
    }
    /// Fine della generazione con il token `t`.
    pub fn is_end(&self, tok: &Tokenizer, t: u32) -> bool {
        self.parser.is_end(tok, t)
    }
    /// Risposta finita senza token di fine (Muse con gli strumenti).
    pub fn done(&self) -> bool {
        self.parser.done()
    }
    /// Aggiunge un token; false se il client non vuole altro testo.
    pub fn push(&mut self, tok: &Tokenizer, t: u32, on_text: &mut OnText) -> bool {
        self.bytes.extend_from_slice(&tok.token_bytes(t));
        // Testo valido fino a dove si può; una sequenza non valida (non solo incompleta alla
        // fine) diventa U+FFFD e si salta, altrimenti fermerebbe tutto il resto dell'uscita.
        let mut s = String::new();
        loop {
            match core::str::from_utf8(&self.bytes[self.emitted..]) {
                Ok(v) => {
                    s.push_str(v);
                    self.emitted = self.bytes.len();
                    break;
                }
                Err(err) => {
                    let ok = err.valid_up_to();
                    s.push_str(core::str::from_utf8(&self.bytes[self.emitted..self.emitted + ok]).unwrap_or(""));
                    self.emitted += ok;
                    match err.error_len() {
                        Some(bad) => {
                            s.push('\u{fffd}');
                            self.emitted += bad;
                        }
                        None => break, // carattere incompleto: aspetta il token dopo
                    }
                }
            }
        }
        if s.is_empty() {
            return true;
        }
        let (vis, reason) = self.parser.push(&s);
        self.give(&vis, &reason, on_text)
    }
    fn give(&mut self, vis: &str, reason: &str, on_text: &mut OnText) -> bool {
        let mut go = true;
        if !reason.is_empty() {
            self.reasoning.push_str(reason);
            go &= on_text(reason, true);
        }
        if !vis.is_empty() {
            self.text.push_str(vis);
            go &= on_text(vis, false);
        }
        go
    }
    /// Fine: testo rimasto e chiamate.
    pub fn finish(&mut self, on_text: &mut OnText) -> Vec<ToolCall> {
        let (vis, reason) = self.parser.finish();
        self.give(&vis, &reason, on_text);
        core::mem::take(&mut self.parser.calls)
    }
}

/// Genera la risposta a una conversazione. `on_text` riceve il testo man mano.
/// `images`: byte (PNG o JPEG) delle immagini, nell'ordine dei segnaposto
/// `visione::MARK` nei messaggi.
/// `tools`: strumenti nel formato di OpenAI (vuoto = nessuno).
#[allow(clippy::too_many_arguments)]
/// `effort`: ragionamento prima della risposta (Off = risposta diretta).
pub fn chat(
    messages: &[Msg],
    images: &[Vec<u8>],
    tools: &[Json],
    effort: Effort,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    mut on_text: impl FnMut(&str, bool) -> bool,
) -> Result<ChatResult, String> {
    if qwen4::loaded() {
        return qwen4::chat(messages, images, tools, effort, max_tokens, temperature, top_p, &mut on_text);
    }
    let mut guard = ENGINE.lock();
    let e = guard.as_mut().ok_or("nessun modello caricato")?;
    let prompt = strumenti::chat_prompt(&e.model.cfg.arch, messages, tools, effort);
    // Con immagini: vettori del modulo visivo al posto dei segnaposto.
    let (ids, img_pos, img_vec) = if images.is_empty() {
        (e.tok.encode(&prompt, e.tok.add_bos), Vec::new(), Vec::new())
    } else {
        // Le immagini sulla GPU vanno solo con la NVIDIA: un errore della richiesta, non della
        // GPU (che resta).
        if e.gpu.as_ref().is_some_and(|g| !matches!(g, Gpu::Nvidia(_))) {
            return Err(String::from("immagini non ancora supportate con il modello sulla GPU AMD"));
        }
        let (p, v) = vision::prompt(&e.tok, &prompt, e.tok.add_bos, &e.model.cfg.arch, images)?;
        (p.tokens, p.embd, v)
    };
    let n_embd = e.model.cfg.n_embd;
    // I vettori del modulo visivo devono avere la larghezza del modello.
    if img_vec.iter().any(|v| v.len() % n_embd != 0) {
        return Err(String::from("modulo visivo con una larghezza diversa da quella del modello"));
    }
    let img_of = |i: usize| -> Option<&[f32]> { img_pos.get(i).copied().flatten().map(|(k, row)| &img_vec[k][row * n_embd..(row + 1) * n_embd]) };
    // Riuso della cache KV: si riparte dal primo punto diverso dalla conversazione
    // precedente (almeno l'ultimo token si rielabora, servono i suoi logit). Con l'anello
    // degli strati a finestra sulla GPU (Muse-Glimmer) le posizioni più vecchie sono state
    // sovrascritte: il punto va bene solo se la sua finestra è ancora nell'anello;
    // altrimenti si riparte dalla fine della domanda precedente con gli anelli copiati lì
    // (il client può rendere la risposta precedente in modo diverso da come il modello
    // l'ha generata: OpenCode con le chiamate agli strumenti), altrimenti da capo.
    let keys = prompt_keys(&ids, &img_pos, &image_hashes(images));
    // Sulla GPU il contesto può essere più corto (cache KV nella VRAM). Controllo prima di
    // toccare le conversazioni in cache: una domanda troppo lunga non deve perderle.
    let ctx = e.gpu.as_ref().map_or(e.state.ctx, |g| g.ctx().min(e.state.ctx));
    if ids.len() + 1 >= ctx {
        return Err(format!("conversazione troppo lunga: {} token, contesto {}", ids.len(), ctx));
    }
    let mut prev = core::mem::take(&mut *e.cached.lock());
    let side_prev = core::mem::take(&mut e.side_keys);
    // Più conversazioni insieme: se la domanda continua meglio una conversazione messa da
    // parte, quella in cache va nella RAM e l'altra torna nella cache; se la domanda lascia
    // una conversazione (un altro client, anche una domanda breve come il titolo di
    // OpenCode), quella si mette da parte prima di sovrascriverla. Se non si può (oltre la
    // RAM per le conversazioni), le domande brevi le gestisce l'appoggio (più sotto).
    let mut conv_notes: Vec<String> = Vec::new();
    let mut conv_saved = false;
    if e.gpu.as_ref().is_some_and(|g| g.conv_bytes(1).is_some()) {
        let live_cp = common_prefix(&prev, &keys);
        let best = e.saved.iter().enumerate().map(|(i, s)| (i, common_prefix(&s.keys, &keys))).max_by_key(|x| x.1);
        let swap_in = best.filter(|&(_, cp)| cp >= CONV_MIN && cp > live_cp + 32).map(|(i, _)| i);
        let leaving = prev.len() >= CONV_MIN && live_cp * 4 < prev.len() * 3;
        if swap_in.is_some() || leaving {
            let back = swap_in.map(|i| e.saved.remove(i));
            match save_live(e, &prev, &mut conv_notes) {
                Ok(saved) => conv_saved = saved,
                // Di solito manca un blocco contiguo di RAM: la conversazione lasciata non si
                // tiene (si rielaborerà se torna), la GPU resta.
                Err(err) => conv_notes.push(format!("conversazione lasciata non messa da parte: {}", err)),
            }
            if let Some(s) = back {
                let t0 = cpu::rdtsc();
                if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.conv_copy(false, s.keys.len(), s.va, false)) {
                    return Err(gpu_fail(e, err));
                }
                conv_notes.push(format!(
                    "conversazioni: ripresa quella di {} token dalla RAM ({} MiB in {} ms)",
                    s.keys.len(),
                    s.len >> 20,
                    cpu::elapsed_us(t0) / 1000
                ));
                prev = s.keys.clone();
                e.ring_live = true;
                e.ring_keys.clear();
            }
        }
    }
    let mut start = common_prefix(&prev, &keys).min(keys.len().saturating_sub(1));
    let ring = e.gpu.as_ref().map_or(0, |g| g.ring());
    let win = e.model.cfg.swa;
    // L'anello sulla GPU contiene la coda di `prev` (no dopo una domanda di passaggio).
    let ring_live = e.ring_live;
    let in_ring = |s: usize| ring == 0 || (ring_live && (prev.len() <= ring || (s + 1).saturating_sub(win) >= prev.len() - ring));
    let mut restore = false;
    if !in_ring(start) {
        // Dagli anelli copiati alla fine della domanda precedente (lunga `ps`): si riparte dal
        // primo punto diverso da quella domanda (anche un po' prima della fine: il modello di
        // conversazione può rendere diversamente l'inizio della risposta), se la sua
        // finestra è nella copia.
        let ps = e.ring_keys.len();
        let s = common_prefix(&e.ring_keys, &keys).min(keys.len().saturating_sub(1));
        let snap_ok = ps > 0 && common_prefix(&e.ring_keys, &prev) == ps && (ps <= ring || (s + 1).saturating_sub(win) >= ps - ring);
        if snap_ok && s > 0 && s <= start {
            start = s;
            restore = true;
        } else {
            if start >= 2048 {
                // Molto in comune ma fuori dall'anello: da capo (si vede nel registro).
                conv_notes.push(format!(
                    "riuso impossibile: primo punto diverso a {} token, {} prima della fine della conversazione in cache ({}), oltre l'anello degli strati a finestra ({} posizioni, finestra {})",
                    start,
                    prev.len() - start,
                    prev.len(),
                    ring,
                    win
                ));
            }
            start = 0;
        }
    }
    // Modello diviso fra i PC con strati a finestra: l'altro PC tiene nella GPU solo le ultime
    // posizioni di quegli strati (anello con almeno 2048 posizioni oltre la finestra): si
    // riparte solo da un punto diverso vicino alla fine della conversazione in cache.
    if matches!(e.gpu, Some(Gpu::Remote(_))) && win > 0 && start + 2048 < prev.len() {
        start = 0;
    }
    // Conversazione salvata sull'SSD (dopo un riavvio la cache è vuota): si rilegge se fa
    // ripartire molto più avanti.
    if let Some((s, k)) = cache::resume(e, &keys, start, &prev, conv_saved, &mut conv_notes) {
        start = s;
        prev = k;
        restore = false;
    }
    // Domanda di passaggio: breve e diversa da una conversazione lunga già nella cache (con
    // OpenCode il titolo della sessione, chiesto fra un passo e l'altro). Le posizioni degli
    // strati senza anello che sovrascrive si salvano prima e si rimettono a posto dopo: la
    // conversazione lunga resta riusabile (gli anelli dalla loro copia). Non se la domanda
    // continua la domanda di passaggio precedente (il client è passato a un'altra
    // conversazione).
    let side_cap = e.gpu.as_ref().filter(|g| !g.cpu_embed()).map_or(0, |g| g.side_cap());
    // (Continuazione: più lunga della domanda di passaggio e con quasi tutta quella dentro;
    // la stessa domanda ripetuta resta di passaggio.)
    let switched = !side_prev.is_empty()
        && keys.len() > side_prev.len()
        && common_prefix(&side_prev, &keys) * 10 >= side_prev.len() * 9
        && common_prefix(&side_prev, &keys) > start;
    // (prima posizione salvata, fine del salvataggio)
    let mut side: Option<(usize, usize)> = None;
    if side_cap > 0 && !conv_saved && !switched && prev.len() >= SIDE_MIN_PREV && keys.len() * 2 <= prev.len() && keys.len() - start + 256 <= side_cap {
        let end = keys.len().min(prev.len());
        if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.side_copy(true, start, start, end)) {
            return Err(gpu_fail(e, err));
        }
        side = Some((start, end));
    }
    let max_tokens = max_tokens.min(ctx - ids.len() - 1);
    let par = SmpPar;
    let simd = simd();
    e.state.pos = start;
    let t_prompt = cpu::rdtsc();
    // Un passo del modello: sulla GPU se c'è (i logit restano nella RAM di sistema),
    // altrimenti sulla CPU. Un errore della GPU la toglie: si riprova sulla CPU.
    let step = |e: &mut Engine, t: u32, img: Option<&[f32]>, pos: usize| -> Result<(), String> {
        let res = match &e.gpu {
            Some(g) => match gpu_forward(&e.model, &mut e.state, g, t, img, pos, &par, simd) {
                Ok(lg) => {
                    e.state.logits.copy_from_slice(lg);
                    Ok(true)
                }
                Err(err) => Err(err),
            },
            None => Ok(false),
        };
        match res {
            Ok(true) => Ok(()),
            Ok(false) => e.model.forward_in(&mut e.state, img.map_or(allm_llm::model::Input::Token(t), allm_llm::model::Input::Embd), &par, simd),
            Err(err) => Err(gpu_fail(e, err)),
        }
    };
    let mut notes: Vec<String> = Vec::new();
    if restore {
        if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.ring_copy(false)) {
            return Err(gpu_fail(e, err));
        }
        notes.push(format!("riuso: anelli degli strati a finestra dalla copia della domanda precedente, da {} token", start));
    }
    match &e.gpu {
        // Sulla GPU NVIDIA la domanda va a blocchi di token (pesi letti una volta per blocco),
        // anche con le immagini (vettori al posto dell'embedding).
        Some(g) if g.batch() > 0 && !g.cpu_embed() => {
            e.state.pos = ids.len();
            let r = if img_vec.is_empty() {
                gpu_prompt(g, &ids[start..], start, &mut e.state.logits)
            } else {
                gpu_prompt_img(g, &e.model, &ids[start..], start, &img_of, &mut e.state.logits)
            };
            if let Err(err) = r {
                return Err(gpu_fail(e, err));
            }
        }
        // Sulla CPU (modello tutto sulla CPU, o i suoi primi strati se il resto sta sulla GPU) a
        // blocchi di `CPU_BATCH` token: pesi letti una volta per blocco, logit solo alla fine.
        // Gli strati sulla GPU continuano un token alla volta dallo stato residuo di ognuno.
        // Modello diviso con la domanda a blocchi sulla GPU: CPU e GPU insieme.
        Some(g) if g.cpu_embed() && g.batch() > 0 => match split_prompt(e, &ids, start, &img_of, OVERLAP.load(Ordering::Relaxed)) {
            Ok(()) => e.state.pos = ids.len(),
            Err((true, x)) => return Err(gpu_fail(e, x)),
            Err((false, x)) => return Err(x),
        },
        None | Some(_) if e.gpu.as_ref().is_none_or(|g| g.cpu_embed()) => {
            let n_layers = e.gpu.as_ref().map_or(e.model.layers.len(), |g| g.first_layer());
            let n_embd = e.model.cfg.n_embd;
            let mut i = start;
            while i < ids.len() {
                let j = (i + CPU_BATCH).min(ids.len());
                let inputs: Vec<allm_llm::model::Input> =
                    (i..j).map(|k| img_of(k).map_or(allm_llm::model::Input::Token(ids[k]), allm_llm::model::Input::Embd)).collect();
                e.state.pos = i;
                e.model.forward_batch(&mut e.state, &inputs, n_layers, j == ids.len(), &par, simd)?;
                // (Con la domanda a blocchi sulla GPU: `split_prompt`, più sopra.)
                if let Some(g) = &e.gpu {
                    let mut err = None;
                    for k in i..j {
                        match g.forward_x(e.state.batch_hidden(k - i, n_embd), k) {
                            Ok(lg) if k + 1 == ids.len() => e.state.logits.copy_from_slice(lg),
                            Ok(_) => {}
                            Err(x) => {
                                err = Some(x);
                                break;
                            }
                        }
                    }
                    if let Some(x) = err {
                        return Err(gpu_fail(e, x));
                    }
                    e.state.pos = j;
                }
                net::poll();
                i = j;
            }
        }
        _ => {
            for (i, &t) in ids.iter().enumerate().skip(start) {
                step(e, t, img_of(i), i)?;
                if i % 16 == 0 {
                    net::poll();
                }
            }
        }
    }
    let mut sampler = if temperature <= 0.0 {
        Sampler::greedy()
    } else {
        Sampler::new(temperature, 40, top_p, cpu::rdtsc())
    };
    // Copia degli anelli alla fine della domanda, per la richiesta successiva (non per una
    // domanda di passaggio: resta quella della conversazione lunga).
    if side.is_none() && e.gpu.as_ref().is_some_and(|g| g.ring() > 0) {
        if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.ring_copy(true)) {
            return Err(gpu_fail(e, err));
        }
        e.ring_keys = keys.clone();
    }
    let prompt_ns = cpu::elapsed_us(t_prompt) * 1000;
    let mut out = Out::new(&e.model.cfg.arch, tools, effort);
    // Posizioni nella cache KV: la domanda, poi i token generati passati al modello.
    let mut done_keys = keys;
    let mut n = 0usize;
    let mut finish = "length";
    let t0 = cpu::rdtsc();
    while n < max_tokens {
        let next = sampler.sample(&e.state.logits);
        if out.is_end(&e.tok, next) {
            finish = "stop";
            break;
        }
        n += 1;
        if !out.push(&e.tok, next, &mut on_text) {
            finish = "cancelled";
            break;
        }
        if out.done() {
            finish = "stop";
            break;
        }
        let pos = e.state.pos;
        // Domanda di passaggio: si salvano altre posizioni prima di scriverle (256 alla
        // volta); se non entrano più, la conversazione lunga si perde.
        if let Some((base, end)) = side {
            if pos >= end && end < prev.len() {
                let ne = (end + 256).min(prev.len());
                if ne - base > side_cap {
                    side = None;
                    notes.push(format!("domanda di passaggio troppo lunga: la conversazione precedente ({} token) non resta nella cache", prev.len()));
                } else {
                    if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.side_copy(true, base, end, ne)) {
                        return Err(gpu_fail(e, err));
                    }
                    side = Some((base, ne));
                }
            }
        }
        step(e, next, None, pos)?;
        done_keys.push(next as u64);
        net::poll();
    }
    match side {
        // La conversazione lunga torna nella cache: le posizioni salvate al loro posto, gli
        // anelli dalla loro copia alla prossima richiesta.
        Some((base, end)) => {
            if let Some(Err(err)) = e.gpu.as_ref().map(|g| g.side_copy(false, base, base, end)) {
                return Err(gpu_fail(e, err));
            }
            notes.push(format!(
                "domanda di passaggio: la conversazione precedente ({} token) resta nella cache ({} posizioni salvate e rimesse a posto)",
                prev.len(),
                end - base
            ));
            e.side_keys = done_keys[..ids.len()].to_vec();
            e.ring_live = false;
            *e.cached.lock() = prev;
        }
        None => {
            e.ring_live = true;
            *e.cached.lock() = done_keys;
        }
    }
    // La conversazione si salva sull'SSD dopo la risposta (`save_cache`, dal ciclo principale).
    CACHE_DIRTY.store(true, Ordering::Relaxed);
    for n in conv_notes.iter().chain(&notes) {
        crate::kprintln!("\n\x1b[90m[{}]\x1b[0m", n);
    }
    let calls = out.finish(&mut on_text);
    if !calls.is_empty() {
        finish = "tool_calls";
    }
    let gen_us = cpu::elapsed_us(t0);
    let tps = n as f64 / (gen_us as f64 / 1e6).max(1e-6);
    publish_info(e, tps);
    Ok(ChatResult {
        text: out.text,
        reasoning: out.reasoning,
        calls,
        reused: start,
        prompt_tokens: ids.len(),
        completion_tokens: n,
        tokens_per_s: tps,
        finish,
        prompt_ns,
        gen_ns: gen_us * 1000,
    })
}

/// Esegue un lavoro chiesto via rete (dal ciclo principale).
pub fn run_job(job: http::Action) {
    match job {
        http::Action::Load(name, ctx) => {
            crate::section!("Modello");
            crate::info!("Caricamento di {} ...", name);
            match load(&name, ctx) {
                Ok(s) => {
                    crate::ok!("Modello pronto: {}", s);
                    // Un modello diviso con un altro PC non si ricarica da solo all'avvio (l'altro
                    // PC potrebbe non esserci): resta l'ultimo modello di questo PC.
                    let split = ENGINE.lock().as_ref().is_some_and(|e| matches!(e.gpu, Some(Gpu::Remote(_))));
                    if !split {
                        remember_model(&name, ctx);
                    }
                    open_cache();
                    // Prova: una domanda breve, con la risposta mostrata a schermo.
                    let q = "Qual è la capitale d'Italia? Rispondi in una frase.";
                    crate::kprint!("         Domanda di prova: {}\n         Risposta: ", q);
                    match chat(&[Msg::new("user", q)], &[], &[], Effort::Off, 64, 0.0, 1.0, |t, _| {
                        crate::kprint!("{}", t);
                        true
                    }) {
                        Ok(r) => crate::kprintln!(
                            "\n  \x1b[92m[ ok ]\x1b[0m Prova di generazione: {} token in risposta, {:.1} token/s su {}",
                            r.completion_tokens,
                            r.tokens_per_s,
                            loaded_device()
                        ),
                        Err(e) => crate::warn!("Prova di generazione fallita: {}", e),
                    }
                }
                Err(e) => crate::warn!("Modello non caricato: {}", e),
            }
        }
        http::Action::Chat { conn, epoch, body, api } => serve_chat(conn, epoch, &body, api),
        http::Action::Part { conn, epoch, kind } => parte::run(conn, epoch, kind),
        http::Action::App(job) => crate::app::run(job),
        http::Action::Programma(job) => crate::programmi::run_job(job),
        http::Action::Delete(name) => {
            // Un file in uso (il modello, uno dei suoi pezzi, il modulo visivo) prima si toglie
            // dalla memoria: il motore ne legge ancora i pesi.
            let in_use = |n: &str| -> bool {
                if vision::loaded_file().as_deref() == Some(n) {
                    return true;
                }
                let Some(l) = loaded_file() else { return false };
                l == n || http::split_part(&l).is_some_and(|(_, cnt)| (2..=cnt).any(|k| http::split_name(&l, k) == n))
            };
            if in_use(&name) {
                unload_all();
                crate::kprintln!("         Modello scaricato dalla memoria per eliminare {}", name);
            }
            // Del primo pezzo di un modello diviso si eliminano tutti i pezzi.
            let names: Vec<String> = match http::split_part(&name) {
                Some((1, n)) => (1..=n).map(|k| http::split_name(&name, k)).collect(),
                _ => alloc::vec![name.clone()],
            };
            for name in names {
            let f = http::FILES.lock().iter().find(|f| f.name == name).cloned();
            if let Some(f) = f {
                let r = if f.disk.is_some() { crate::disco::archive_delete(&name) } else { Ok(()) };
                match r {
                    Ok(()) => {
                        if f.disk.is_some() {
                            cache::forget(&name);
                        }
                        http::FILES.lock().retain(|x| x.name != name);
                        if f.addr != 0 {
                            crate::phys::free(f.addr, f.len);
                        }
                        let where_ = if f.disk.is_some() { "dall'SSD" } else { "dalla memoria" };
                        crate::kprintln!("         File {} eliminato {}: {} MiB liberati", name, where_, f.len >> 20);
                    }
                    Err(e) => crate::warn!("File {} non eliminato: {}", name, e),
                }
            }
            }
        }
        http::Action::MemTest { secs, all } => {
            // Con "tutta" si toglie il modello (la sua memoria entra nella prova) e alla fine
            // lo si ricarica: l'ultimo usato dall'archivio dell'SSD, altrimenti dalla memoria.
            let file = if all { loaded_file() } else { None };
            if let Some(f) = &file {
                // Prima si consegna la risposta alla richiesta (poi la rete si serve solo
                // fra un blocco e l'altro della prova).
                net::poll();
                let t0 = crate::arch::cpu::rdtsc();
                unload_all();
                crate::kprintln!(
                    "         Modello {} tolto dalla memoria per la prova in {} ms",
                    f,
                    crate::arch::cpu::elapsed_us(t0) / 1000
                );
            }
            crate::prova_memoria::run(secs);
            if let Some(f) = file {
                if crate::disco::archive_get(LAST_MODEL).is_some() {
                    autoload();
                } else {
                    net::push_job(http::Action::Load(f, 0));
                }
            }
        }
        other => crate::disco::run_job(other), // aggiornamenti del sistema installato
    }
}

/// Richiesta di generazione già interpretata, comune alle API.
struct Request {
    model: String,
    /// Contesto chiesto (options.num_ctx di Ollama; 0 = quello del modello caricato).
    num_ctx: usize,
    messages: Vec<Msg>,
    /// Immagini (byte PNG o JPEG) nell'ordine dei segnaposto `visione::MARK` nei messaggi.
    images: Vec<Vec<u8>>,
    /// Strumenti (formato di OpenAI, anche per Ollama); vuoto con tool_choice "none".
    tools: Vec<Json>,
    /// Ragionamento chiesto (reasoning_effort di OpenAI, think di Ollama).
    effort: Effort,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    stream: bool,
    /// OpenAI `stream_options.include_usage`: pezzo finale con i token (choices vuoto).
    include_usage: bool,
    /// Sequenze di arresto (OpenAI `stop`, Ollama `options.stop`).
    stop: Vec<String>,
}

/// Stato HTTP di un errore della chat: la domanda oltre il contesto è un errore del client
/// (400, come OpenAI), il resto del server.
fn chat_status(err: &str) -> &'static str {
    if err.starts_with("conversazione troppo lunga") { "400 Bad Request" } else { "500 Internal Server Error" }
}

/// Sequenze di arresto: il testo visibile si ferma prima della prima che compare; la parte
/// finale che potrebbe esserne l'inizio si trattiene finché non si sa.
struct StopFilter<'s> {
    stops: &'s [String],
    held: String,
    hit: bool,
}

impl<'s> StopFilter<'s> {
    fn new(stops: &'s [String]) -> Self {
        StopFilter { stops, held: String::new(), hit: false }
    }
    /// Testo da dare al client per il pezzo `t` (vuoto se trattenuto o dopo l'arresto).
    fn feed(&mut self, t: &str) -> String {
        if self.hit {
            return String::new();
        }
        if self.stops.is_empty() {
            return String::from(t);
        }
        self.held.push_str(t);
        if let Some(i) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.hit = true;
            let out = String::from(&self.held[..i]);
            self.held.clear();
            return out;
        }
        let mut keep = 0;
        for s in self.stops {
            for k in (1..s.len().min(self.held.len() + 1)).rev() {
                if s.is_char_boundary(k) && self.held.ends_with(&s[..k]) {
                    keep = keep.max(k);
                    break;
                }
            }
        }
        let cut = self.held.len() - keep;
        let out = String::from(&self.held[..cut]);
        self.held.drain(..cut);
        out
    }
    /// Fine della generazione senza arresto: la parte trattenuta.
    fn flush(&mut self) -> String {
        core::mem::take(&mut self.held)
    }
    /// Testo intero troncato alla prima sequenza.
    fn cut(stops: &[String], text: &mut String) {
        if let Some(i) = stops.iter().filter_map(|s| text.find(s.as_str())).min() {
            text.truncate(i);
        }
    }
}

/// Immagine di una richiesta: data URI (`data:image/png;base64,...`) o base64 semplice.
fn image_bytes(src: &str) -> Result<Vec<u8>, String> {
    if src.starts_with("http://") || src.starts_with("https://") {
        return Err(String::from("immagini solo incorporate nella richiesta (data URI in base64), non da un indirizzo"));
    }
    let b = allm_llm::immagine::base64(src)?;
    if b.is_empty() {
        return Err(String::from("immagine vuota"));
    }
    Ok(b)
}

/// Testo di un messaggio. Formato a parti di OpenAI: [{"type":"text","text":"..."},
/// {"type":"image_url","image_url":{"url":"data:..."}}]; ogni immagine diventa un
/// segnaposto nel testo e i suoi byte vanno in `images`.
fn content_text(v: Option<&Json>, images: &mut Vec<Vec<u8>>) -> Result<String, String> {
    Ok(match v {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Json::as_str) {
                    out.push_str(t);
                } else if let Some(iu) = p.get("image_url") {
                    let url = iu.as_str().or_else(|| iu.get("url").and_then(Json::as_str)).unwrap_or("");
                    images.push(image_bytes(url)?);
                    out.push(allm_llm::visione::MARK);
                }
            }
            out
        }
        _ => String::new(),
    })
}

/// Immagini di Ollama (`images`: base64), messe prima del testo.
fn ollama_images(v: Option<&Json>, text: String, images: &mut Vec<Vec<u8>>) -> Result<String, String> {
    let mut out = String::new();
    for im in v.and_then(Json::as_arr).unwrap_or(&[]) {
        images.push(image_bytes(im.as_str().unwrap_or(""))?);
        out.push(allm_llm::visione::MARK);
    }
    out.push_str(&text);
    Ok(out)
}

/// Testo di un messaggio dell'API Responses: stringa o parti (input_text, output_text,
/// input_image con data URI).
fn responses_content(v: Option<&Json>, images: &mut Vec<Vec<u8>>) -> Result<String, String> {
    Ok(match v {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Json::as_str).unwrap_or("") {
                    "input_image" => {
                        let url = p.get("image_url").and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Json::as_str))).unwrap_or("");
                        images.push(image_bytes(url)?);
                        out.push(allm_llm::visione::MARK);
                    }
                    _ => {
                        if let Some(t) = p.get("text").and_then(Json::as_str) {
                            out.push_str(t);
                        }
                    }
                }
            }
            out
        }
        _ => String::new(),
    })
}

/// Richiesta dell'API Responses (Codex CLI): `instructions` e messaggi "developer" come
/// messaggio di sistema, `input` (testo o elementi: messaggi, function_call,
/// function_call_output; il ragionamento dei turni precedenti non si rimanda al modello),
/// strumenti "function" in forma piatta convertiti nel formato di Chat Completions.
fn parse_responses(req: &Json) -> Result<Request, String> {
    if req.get("previous_response_id").and_then(Json::as_str).is_some_and(|s| !s.is_empty()) {
        return Err(String::from("previous_response_id non supportato: mandare tutta la conversazione (store: false)"));
    }
    let num = |k: &str| req.get(k).and_then(Json::as_f64);
    let mut messages: Vec<Msg> = Vec::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    // Messaggi di sistema di seguito uniti in uno (i modelli di conversazione ne vogliono uno).
    let push_text = |messages: &mut Vec<Msg>, role: &str, text: &str| match messages.last_mut() {
        Some(m) if role == "system" && m.role == "system" && m.calls.is_empty() => {
            m.content.push_str("\n\n");
            m.content.push_str(text);
        }
        _ => messages.push(Msg::new(role, text)),
    };
    if let Some(ins) = req.get("instructions").and_then(Json::as_str).filter(|s| !s.is_empty()) {
        push_text(&mut messages, "system", ins);
    }
    match req.get("input") {
        Some(Json::Str(s)) => push_text(&mut messages, "user", s),
        Some(Json::Arr(items)) => {
            for it in items {
                match it.get("type").and_then(Json::as_str).unwrap_or("message") {
                    "message" => {
                        let role = match it.get("role").and_then(Json::as_str).unwrap_or("user") {
                            "developer" => "system",
                            r => r,
                        };
                        let text = responses_content(it.get("content"), &mut images)?;
                        push_text(&mut messages, role, &text);
                    }
                    "function_call" => {
                        let args = match it.get("arguments") {
                            Some(Json::Str(a)) => json::parse(a).unwrap_or(Json::Str(a.clone())),
                            Some(a) => a.clone(),
                            None => Json::Obj(Vec::new()),
                        };
                        let call = ToolCall {
                            id: String::from(it.get("call_id").or_else(|| it.get("id")).and_then(Json::as_str).unwrap_or("call_0")),
                            name: String::from(it.get("name").and_then(Json::as_str).unwrap_or("")),
                            args,
                        };
                        // Con il testo dell'assistente appena prima, nello stesso messaggio.
                        match messages.last_mut() {
                            Some(m) if m.role == "assistant" => m.calls.push(call),
                            _ => {
                                let mut m = Msg::new("assistant", "");
                                m.calls.push(call);
                                messages.push(m);
                            }
                        }
                    }
                    "function_call_output" => {
                        let out = match it.get("output") {
                            Some(Json::Str(o)) => o.clone(),
                            Some(Json::Arr(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join(""),
                            Some(o) => o.compact(),
                            None => String::new(),
                        };
                        let mut m = Msg::new("tool", &out);
                        m.tool_call_id = it.get("call_id").and_then(Json::as_str).map(String::from);
                        messages.push(m);
                    }
                    _ => {} // ragionamento dei turni precedenti e altri elementi
                }
            }
        }
        _ => {}
    }
    if messages.iter().all(|m| m.content.is_empty() && m.calls.is_empty()) {
        return Err(String::from("nessun messaggio"));
    }
    let effort = match req.get("reasoning").and_then(|r| r.get("effort")).and_then(Json::as_str) {
        Some(e) => Effort::parse(e),
        None => Effort::Off,
    };
    let tools: Vec<Json> = if req.get("tool_choice").and_then(Json::as_str) == Some("none") {
        Vec::new()
    } else {
        req.get("tools")
            .and_then(Json::as_arr)
            .unwrap_or(&[])
            .iter()
            .filter(|t| t.get("type").and_then(Json::as_str) == Some("function"))
            .map(|t| {
                if t.get("function").is_some() {
                    return t.clone();
                }
                let mut f: Vec<(String, Json)> = Vec::new();
                for k in ["name", "description", "parameters"] {
                    if let Some(v) = t.get(k) {
                        f.push((String::from(k), v.clone()));
                    }
                }
                Json::Obj(alloc::vec![(String::from("type"), Json::Str(String::from("function"))), (String::from("function"), Json::Obj(f))])
            })
            .collect()
    };
    Ok(Request {
        model: String::from(req.get("model").and_then(Json::as_str).unwrap_or("")),
        num_ctx: 0,
        messages,
        images,
        tools,
        effort,
        // Senza limite indicato: fino al contesto (come OpenAI), al massimo 32768.
        max_tokens: num("max_output_tokens").unwrap_or(32768.0) as usize,
        temperature: num("temperature").unwrap_or(0.7) as f32,
        top_p: num("top_p").unwrap_or(0.95) as f32,
        stream: req.get("stream").and_then(Json::as_bool).unwrap_or(false),
        include_usage: false,
        stop: Vec::new(),
    })
}

fn parse_request(body: &[u8], api: http::Api) -> Result<Request, String> {
    let text = core::str::from_utf8(body).map_err(|_| String::from("corpo non UTF-8"))?;
    let req = json::parse(text)?;
    if api == http::Api::OpenAiResponses {
        return parse_responses(&req);
    }
    let num = |j: &Json, k: &str| j.get(k).and_then(Json::as_f64);
    let opts = req.get("options");
    let opt = |k: &str| opts.and_then(|o| num(o, k));
    let mut messages: Vec<Msg> = Vec::new();
    let mut images: Vec<Vec<u8>> = Vec::new();
    if api == http::Api::OllamaGenerate {
        if let Some(sys) = req.get("system").and_then(Json::as_str) {
            messages.push(Msg::new("system", sys));
        }
        let prompt = String::from(req.get("prompt").and_then(Json::as_str).unwrap_or(""));
        messages.push(Msg::new("user", &ollama_images(req.get("images"), prompt, &mut images)?));
    } else {
        for m in req.get("messages").and_then(Json::as_arr).unwrap_or(&[]) {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
            let text = content_text(m.get("content"), &mut images)?;
            let text = if api == http::Api::OpenAiChat { text } else { ollama_images(m.get("images"), text, &mut images)? };
            let mut msg = Msg::new(role, &text);
            // Chiamate già fatte dall'assistente: argomenti come stringa JSON (OpenAI) o
            // come oggetto (Ollama).
            for (k, tc) in m.get("tool_calls").and_then(Json::as_arr).unwrap_or(&[]).iter().enumerate() {
                let f = tc.get("function").unwrap_or(tc);
                let args = match f.get("arguments") {
                    Some(Json::Str(s)) => json::parse(s).unwrap_or(Json::Str(s.clone())),
                    Some(a) => a.clone(),
                    None => Json::Obj(Vec::new()),
                };
                msg.calls.push(ToolCall {
                    id: String::from(tc.get("id").and_then(Json::as_str).unwrap_or(&format!("call_{}", k))),
                    name: String::from(f.get("name").and_then(Json::as_str).unwrap_or("")),
                    args,
                });
            }
            msg.tool_call_id = m.get("tool_call_id").and_then(Json::as_str).map(String::from);
            // Ragionamento dei turni precedenti (OpenAI: reasoning_content; Ollama: thinking).
            msg.reasoning = String::from(m.get("reasoning_content").or_else(|| m.get("reasoning")).or_else(|| m.get("thinking")).and_then(Json::as_str).unwrap_or(""));
            msg.name = m.get("name").or_else(|| m.get("tool_name")).and_then(Json::as_str).map(String::from);
            messages.push(msg);
        }
    }
    if messages.iter().all(|m| m.content.is_empty() && m.calls.is_empty()) {
        return Err(String::from("nessun messaggio"));
    }
    // Ragionamento: reasoning_effort (OpenAI), reasoning.effort, think (Ollama: sì/no o
    // livello), chat_template_kwargs.enable_thinking.
    let effort = match (
        req.get("reasoning_effort").or_else(|| req.get("reasoning").and_then(|r| r.get("effort"))),
        req.get("think"),
        req.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")),
    ) {
        (Some(Json::Str(s)), _, _) | (_, Some(Json::Str(s)), _) => Effort::parse(s),
        (_, Some(Json::Bool(b)), _) | (_, _, Some(Json::Bool(b))) => {
            if *b {
                Effort::Medium
            } else {
                Effort::Off
            }
        }
        _ => Effort::Off,
    };
    let tools: Vec<Json> = match (req.get("tools"), req.get("tool_choice").and_then(Json::as_str)) {
        (_, Some("none")) => Vec::new(),
        (Some(Json::Arr(a)), _) => a.clone(),
        _ => Vec::new(),
    };
    let ollama = api != http::Api::OpenAiChat;
    Ok(Request {
        model: String::from(req.get("model").and_then(Json::as_str).unwrap_or("")),
        num_ctx: if ollama { opt("num_ctx").filter(|v| *v > 0.0).unwrap_or(0.0) as usize } else { 0 },
        messages,
        images,
        tools,
        effort,
        // Senza limite (o con num_predict -1/-2 di Ollama): fino al contesto, al massimo 32768
        // (come l'API Responses; prima 1024, poco per i modelli che ragionano).
        max_tokens: if ollama {
            opt("num_predict").filter(|v| *v > 0.0).unwrap_or(32768.0) as usize
        } else {
            num(&req, "max_tokens").or_else(|| num(&req, "max_completion_tokens")).unwrap_or(32768.0) as usize
        },
        temperature: if ollama { opt("temperature") } else { num(&req, "temperature") }.unwrap_or(0.7) as f32,
        top_p: if ollama { opt("top_p") } else { num(&req, "top_p") }.unwrap_or(0.95) as f32,
        // Ollama manda a flusso se non indicato diversamente, OpenAI no.
        stream: req.get("stream").and_then(Json::as_bool).unwrap_or(ollama),
        include_usage: req.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::as_bool).unwrap_or(false),
        stop: {
            // Stringa o elenco di stringhe (OpenAI ne accetta al massimo 4).
            let v = if ollama { opts.and_then(|o| o.get("stop")) } else { req.get("stop") };
            let list: Vec<String> = match v {
                Some(Json::Str(s)) => alloc::vec![s.clone()],
                Some(Json::Arr(a)) => a.iter().filter_map(Json::as_str).map(String::from).collect(),
                _ => Vec::new(),
            };
            list.into_iter().filter(|s| !s.is_empty()).take(16).collect()
        },
    })
}

/// Se il client chiede un modello scaricato ma non caricato, lo si carica; come Ollama, un
/// contesto diverso (options.num_ctx) ricarica il modello con quel contesto.
fn ensure_model(requested: &str, num_ctx: usize) -> Result<(), String> {
    if let Some((f, pc)) = parte::active() {
        return Err(format!("questo PC sta calcolando una parte di {} per il PC {} del cluster: usa quel PC", f, pc));
    }
    let loaded = loaded_file();
    let loaded_req = ENGINE.lock().as_ref().map(|e| e.ctx_req).or_else(|| qwen4::ENGINE4.lock().as_ref().map(|e| e.ctx_req)).unwrap_or(0);
    // Nome del file, o senza ".gguf"; senza distinzione fra maiuscole e minuscole e senza
    // il tag ":latest" che aggiungono i client di Ollama.
    let req_n = requested.strip_suffix(":latest").unwrap_or(requested);
    let wanted = http::FILES
        .lock()
        .iter()
        .find(|f| !req_n.is_empty() && http::is_model_file(&f.name) && (f.name.eq_ignore_ascii_case(req_n) || http::model_id(&f.name).eq_ignore_ascii_case(req_n)))
        .map(|f| f.name.clone());
    // Come un caricamento dalla pagina, anche quello chiesto da un client diventa l'ultimo
    // modello usato, che si ricarica al prossimo avvio (prima all'avvio tornava il modello
    // caricato dalla pagina, non quello che il client stava usando).
    let load_client = |name: &str| -> Result<(), String> {
        crate::info!("Caricamento di {} chiesto da un client ...", name);
        let s = load(name, num_ctx)?;
        crate::ok!("Modello pronto: {}", s);
        remember_model(name, num_ctx);
        open_cache();
        Ok(())
    };
    match (loaded, wanted) {
        (Some(l), Some(w)) if l != w => load_client(&w),
        (None, Some(w)) => load_client(&w),
        (Some(l), _) if num_ctx > 0 && num_ctx != loaded_req => load_client(&l),
        (Some(_), _) => Ok(()),
        (None, None) => Err(String::from("nessun modello caricato: scaricalo e caricalo prima")),
    }
}

/// Risposta di /api/show di Ollama per il modello `name` (o quello caricato): capacità
/// (strumenti, ragionamento, immagini) secondo l'architettura letta dall'intestazione.
pub fn show_json(name: &str) -> String {
    let req_n = name.strip_suffix(":latest").unwrap_or(name);
    // Attenzione: siamo nel gestore HTTP, dentro net::poll(), che la chat chiama tenendo i
    // lock del motore: qui solo try_lock per il motore, e mai due lock di FILES nella stessa
    // istruzione (il primo resterebbe preso fino alla fine: il kernel si bloccava).
    let found = {
        let fl = http::FILES.lock();
        fl.iter().find(|f| http::is_model_file(&f.name) && (f.name.eq_ignore_ascii_case(req_n) || http::model_id(&f.name).eq_ignore_ascii_case(req_n))).cloned()
    };
    let file = match found {
        Some(f) => Some(f),
        None => {
            let loaded = ENGINE
                .try_lock()
                .and_then(|g| g.as_ref().map(|e| e.file.clone()))
                .or_else(|| qwen4::ENGINE4.try_lock().and_then(|g| g.as_ref().map(|e| e.file.clone())));
            match loaded {
                Some(l) => {
                    let fl = http::FILES.lock();
                    fl.iter().find(|f| f.name == l).cloned()
                }
                None => None,
            }
        }
    };
    let h = file.as_ref().and_then(vision::header_of).unwrap_or_default();
    let (arch, ctx_train, embd) = (h.arch, h.ctx, h.embd);
    // Formato: general.file_type del GGUF (tipi di llama.cpp), altrimenti dal nome del file.
    let fname = file.as_ref().map(|f| f.name.to_ascii_uppercase()).unwrap_or_default();
    const FTYPES: [(u32, &str, f64); 22] = [
        (0, "F32", 32.0), (1, "F16", 16.0), (2, "Q4_0", 4.5), (3, "Q4_1", 5.0), (7, "Q8_0", 8.5), (8, "Q5_0", 5.5),
        (9, "Q5_1", 6.0), (10, "Q2_K", 2.6), (11, "Q3_K_S", 3.5), (12, "Q3_K_M", 3.9), (13, "Q3_K_L", 4.3),
        (14, "Q4_K_S", 4.6), (15, "Q4_K_M", 4.85), (16, "Q5_K_S", 5.5), (17, "Q5_K_M", 5.7), (18, "Q6_K", 6.56),
        (21, "Q2_K_S", 2.6), (25, "IQ4_NL", 4.5), (30, "IQ4_XS", 4.25), (32, "BF16", 16.0), (26, "IQ3_S", 3.4), (27, "IQ3_M", 3.7),
    ];
    let by_name = FTYPES.iter().filter(|t| fname.contains(t.1)).max_by_key(|t| t.1.len());
    let mut ft = h.ftype.and_then(|n| FTYPES.iter().find(|t| t.0 == n)).or(by_name);
    // Parametri: dall'etichetta del GGUF ("32B", "35B-A3B", "600M") o dal nome del file (il
    // primo pezzo fra trattini come "30B"), altrimenti stimati dai byte del file e dai bit
    // per peso del formato.
    let size_of = |l: &str| -> Option<f64> {
        let (num, mul) = match l.as_bytes().last()? {
            b'B' | b'b' => (&l[..l.len() - 1], 1e9),
            b'M' | b'm' => (&l[..l.len() - 1], 1e6),
            b'T' | b't' => (&l[..l.len() - 1], 1e12),
            _ => return None,
        };
        let v: f64 = num.parse().ok()?;
        Some(v * mul)
    };
    let from_label = h.size_label.as_deref().and_then(|l| size_of(l.split('-').next()?));
    let from_name = file.as_ref().and_then(|f| http::model_id(&f.name).split(['-', '_', ':']).find_map(size_of));
    let known = from_label.or(from_name);
    // Formato sconosciuto ma parametri noti: il formato con i bit per peso più vicini.
    if ft.is_none() {
        if let (Some(p), Some(f)) = (known, file.as_ref()) {
            let b = f.len as f64 * 8.0 / p;
            // Solo i formati K e IQ (i vecchi Q4_1/Q5_0 hanno bit per peso simili ai K misti).
            ft = FTYPES.iter().filter(|t| t.1.contains("_K") || t.1.starts_with("IQ")).min_by(|x, y| (x.2 - b).abs().total_cmp(&(y.2 - b).abs()));
        }
    }
    let quant = ft.map_or("", |t| t.1);
    let bpw = ft.map_or(4.5, |t| t.2);
    let params = known.unwrap_or_else(|| file.as_ref().map_or(0.0, |f| ((f.len as f64 * 8.0 / bpw / 1e8 + 0.5) as u64) as f64 * 1e8));
    let digest = file.as_ref().map(|f| f.sha256.clone()).unwrap_or_default();
    let mut caps = alloc::vec!["\"completion\"", "\"tools\""];
    if matches!(arch.as_str(), "qwen4exp" | "qwen3" | "muse-glimmer") {
        caps.push("\"thinking\"");
    }
    if vision::has_projector(&arch) {
        caps.push("\"vision\"");
    }
    // Contesto: quello scelto al caricamento se è il modello caricato, altrimenti quello di
    // addestramento.
    let loaded = http::MODEL_FILE.try_lock().and_then(|g| g.clone());
    let is_loaded = loaded.is_some() && loaded.as_deref() == file.as_ref().map(|f| f.name.as_str());
    let ctx = match http::MODEL_CTX.load(Ordering::Relaxed) {
        c if is_loaded && c > 0 => c,
        _ => ctx_train as usize,
    };
    format!(
        "{{\"modelfile\":\"\",\"parameters\":\"num_ctx {c}\",\"template\":\"\",\"digest\":\"{d}\",\
         \"details\":{{\"format\":\"gguf\",\"family\":\"{a}\",\"parameter_size\":\"{ps:.1}B\",\"quantization_level\":\"{q}\"}},\
         \"model_info\":{{\"general.architecture\":\"{a}\",\"general.parameter_count\":{p},\"{a}.context_length\":{c},\"{a}.embedding_length\":{e}}},\"capabilities\":[{caps}]}}",
        c = ctx,
        d = digest,
        a = http::json_escape(&arch),
        ps = params / 1e9,
        q = http::json_escape(quant),
        p = params as u64,
        e = embd,
        caps = caps.join(",")
    )
}

fn api_error(api: http::Api, code: &str, msg: &str) -> Vec<u8> {
    let m = http::json_escape(msg);
    let body = if matches!(api, http::Api::OpenAiChat | http::Api::OpenAiResponses) {
        // "message_en": per la pagina in inglese (i client OpenAI ignorano i campi in più).
        let en = crate::lingua::en(msg).map(|e| format!(",\"message_en\":\"{}\"", http::json_escape(&e))).unwrap_or_default();
        format!("{{\"error\":{{\"message\":\"{}\"{},\"type\":\"invalid_request_error\"}}}}", m, en)
    } else {
        format!("{{\"error\":\"{}\"}}", m)
    };
    http::json_response(code, &body)
}

/// Chiamate nel formato di OpenAI (argomenti come stringa JSON); `index` per i pezzi a flusso.
fn openai_calls(calls: &[ToolCall], index: bool) -> String {
    let list: Vec<String> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            format!(
                "{{{}\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                if index { format!("\"index\":{},", i) } else { String::new() },
                http::json_escape(&c.id),
                http::json_escape(&c.name),
                http::json_escape(&c.args.compact())
            )
        })
        .collect();
    format!("[{}]", list.join(","))
}

/// Chiamate nel formato di Ollama (argomenti come oggetto).
fn ollama_calls(calls: &[ToolCall]) -> String {
    let list: Vec<String> = calls
        .iter()
        .map(|c| format!("{{\"function\":{{\"name\":\"{}\",\"arguments\":{}}}}}", http::json_escape(&c.name), c.args.compact()))
        .collect();
    format!("[{}]", list.join(","))
}

/// Elementi d'uscita dell'API Responses già finiti (per output_item.done e la risposta).
fn resp_message(iid: &str, text: &str) -> String {
    format!(
        "{{\"type\":\"message\",\"id\":\"{}\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\",\"annotations\":[]}}]}}",
        iid,
        http::json_escape(text)
    )
}
fn resp_reasoning(iid: &str, text: &str) -> String {
    format!(
        "{{\"type\":\"reasoning\",\"id\":\"{}\",\"summary\":[],\"content\":[{{\"type\":\"reasoning_text\",\"text\":\"{}\"}}]}}",
        iid,
        http::json_escape(text)
    )
}
fn resp_call(iid: &str, c: &ToolCall, args: &str, status: &str) -> String {
    format!(
        "{{\"type\":\"function_call\",\"id\":\"{}\",\"call_id\":\"{}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"{}\"}}",
        iid,
        http::json_escape(&c.id),
        http::json_escape(&c.name),
        http::json_escape(args),
        status
    )
}

/// Risposta nel formato dell'API Responses (Codex CLI). A flusso: eventi `response.*`
/// (created, in_progress, poi per ogni elemento d'uscita output_item.added, i pezzi
/// output_text.delta / reasoning_text.delta / function_call_arguments.delta e
/// output_item.done, infine completed con la risposta intera e i token). Ragionamento ed
/// elementi di testo nell'ordine in cui arrivano, le chiamate alla fine.
fn serve_responses(conn: usize, epoch: u64, req: Request, id: u64, model_j: &str) {
    let created = crate::sysinfo::unix_now();
    let rid = format!("resp_allm_{}", id);
    let response = |status: &str, output: &str, usage: &str, extra: &str| {
        format!(
            "{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"status\":\"{}\",\"model\":\"{}\",\"output\":[{}],\
             \"usage\":{},\"parallel_tool_calls\":true,\"tool_choice\":\"auto\",\"tools\":[]{}}}",
            rid, created, status, model_j, output, usage, extra
        )
    };
    let usage = |r: &ChatResult| {
        format!(
            "{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":0}},\"total_tokens\":{}}}",
            r.prompt_tokens,
            r.reused,
            r.completion_tokens,
            r.prompt_tokens + r.completion_tokens
        )
    };
    let finished = |r: &ChatResult| -> (&'static str, &'static str) {
        if r.finish == "length" {
            ("incomplete", ",\"error\":null,\"incomplete_details\":{\"reason\":\"max_output_tokens\"}")
        } else {
            ("completed", ",\"error\":null,\"incomplete_details\":null")
        }
    };
    let log = |r: &ChatResult| {
        crate::kprintln!(
            "\n\x1b[90m[chat {}: {} token, {:.1} token/s, {}, domanda {} token di cui {} riusati]\x1b[0m",
            id,
            r.completion_tokens,
            r.tokens_per_s,
            r.finish,
            r.prompt_tokens,
            r.reused
        );
    };
    if !req.stream {
        let r = match chat(&req.messages, &req.images, &req.tools, req.effort, req.max_tokens, req.temperature, req.top_p, |_, _| true) {
            Ok(r) => r,
            Err(e) => return net::respond(conn, epoch, api_error(http::Api::OpenAiResponses, chat_status(&e), &e)),
        };
        log(&r);
        let mut out: Vec<String> = Vec::new();
        if !r.reasoning.is_empty() {
            out.push(resp_reasoning(&format!("rs_allm_{}_0", id), &r.reasoning));
        }
        if !r.text.trim().is_empty() || r.calls.is_empty() {
            out.push(resp_message(&format!("msg_allm_{}_0", id), &r.text));
        }
        for (k, c) in r.calls.iter().enumerate() {
            out.push(resp_call(&format!("fc_allm_{}_{}", id, k), c, &c.args.compact(), "completed"));
        }
        let (status, extra) = finished(&r);
        return net::respond(conn, epoch, http::json_response("200 OK", &response(status, &out.join(","), &usage(&r), extra)));
    }
    if !net::stream_begin(conn, epoch, http::stream_header("text/event-stream")) {
        return;
    }
    // Eventi: tipo, numero progressivo e campi.
    let mut seq = 0u64;
    let mut ev = |name: &str, fields: &str| -> String {
        seq += 1;
        format!("event: {}\ndata: {{\"type\":\"{}\",\"sequence_number\":{},{}}}\n\n", name, name, seq - 1, fields)
    };
    let start = response("in_progress", "", "null", ",\"error\":null,\"incomplete_details\":null");
    let mut head = ev("response.created", &format!("\"response\":{}", start));
    head.push_str(&ev("response.in_progress", &format!("\"response\":{}", start)));
    net::stream_push(conn, epoch, head.as_bytes());
    // Elementi d'uscita: (ragionamento?, id, testo); l'ultimo è aperto finché arriva testo
    // dello stesso tipo.
    let mut items: Vec<(bool, String, String)> = Vec::new();
    let mut open = false;
    let close = |ev: &mut dyn FnMut(&str, &str) -> String, idx: usize, it: &(bool, String, String)| -> String {
        let (reasoning, iid, text) = it;
        let t = http::json_escape(text);
        if *reasoning {
            let mut s = ev("response.reasoning_text.done", &format!("\"item_id\":\"{}\",\"output_index\":{},\"content_index\":0,\"text\":\"{}\"", iid, idx, t));
            s.push_str(&ev("response.output_item.done", &format!("\"output_index\":{},\"item\":{}", idx, resp_reasoning(iid, text))));
            s
        } else {
            let mut s = ev("response.output_text.done", &format!("\"item_id\":\"{}\",\"output_index\":{},\"content_index\":0,\"text\":\"{}\"", iid, idx, t));
            s.push_str(&ev(
                "response.content_part.done",
                &format!(
                    "\"item_id\":\"{}\",\"output_index\":{},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"{}\",\"annotations\":[]}}",
                    iid, idx, t
                ),
            ));
            s.push_str(&ev("response.output_item.done", &format!("\"output_index\":{},\"item\":{}", idx, resp_message(iid, text))));
            s
        }
    };
    let result = chat(&req.messages, &req.images, &req.tools, req.effort, req.max_tokens, req.temperature, req.top_p, |t, reasoning| {
        let mut s = String::new();
        if !open || items.last().is_some_and(|it| it.0 != reasoning) {
            if open {
                let idx = items.len() - 1;
                s.push_str(&close(&mut ev, idx, &items[idx]));
            }
            let idx = items.len();
            let iid = format!("{}_allm_{}_{}", if reasoning { "rs" } else { "msg" }, id, idx);
            if reasoning {
                s.push_str(&ev(
                    "response.output_item.added",
                    &format!("\"output_index\":{},\"item\":{{\"type\":\"reasoning\",\"id\":\"{}\",\"summary\":[],\"content\":[]}}", idx, iid),
                ));
            } else {
                s.push_str(&ev(
                    "response.output_item.added",
                    &format!(
                        "\"output_index\":{},\"item\":{{\"type\":\"message\",\"id\":\"{}\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}",
                        idx, iid
                    ),
                ));
                s.push_str(&ev(
                    "response.content_part.added",
                    &format!(
                        "\"item_id\":\"{}\",\"output_index\":{},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}",
                        iid, idx
                    ),
                ));
            }
            items.push((reasoning, iid, String::new()));
            open = true;
        }
        let idx = items.len() - 1;
        items[idx].2.push_str(t);
        let delta = if reasoning { "response.reasoning_text.delta" } else { "response.output_text.delta" };
        s.push_str(&ev(delta, &format!("\"item_id\":\"{}\",\"output_index\":{},\"content_index\":0,\"delta\":\"{}\"", items[idx].1, idx, http::json_escape(t))));
        net::stream_push(conn, epoch, s.as_bytes())
    });
    let mut s = String::new();
    if open {
        let idx = items.len() - 1;
        s.push_str(&close(&mut ev, idx, &items[idx]));
    }
    match &result {
        Ok(r) => {
            let mut out: Vec<String> = items.iter().map(|(rs, iid, text)| if *rs { resp_reasoning(iid, text) } else { resp_message(iid, text) }).collect();
            for (k, c) in r.calls.iter().enumerate() {
                let idx = items.len() + k;
                let iid = format!("fc_allm_{}_{}", id, idx);
                let args = c.args.compact();
                s.push_str(&ev("response.output_item.added", &format!("\"output_index\":{},\"item\":{}", idx, resp_call(&iid, c, "", "in_progress"))));
                s.push_str(&ev(
                    "response.function_call_arguments.delta",
                    &format!("\"item_id\":\"{}\",\"output_index\":{},\"delta\":\"{}\"", iid, idx, http::json_escape(&args)),
                ));
                s.push_str(&ev(
                    "response.function_call_arguments.done",
                    &format!("\"item_id\":\"{}\",\"output_index\":{},\"arguments\":\"{}\"", iid, idx, http::json_escape(&args)),
                ));
                let item = resp_call(&iid, c, &args, "completed");
                s.push_str(&ev("response.output_item.done", &format!("\"output_index\":{},\"item\":{}", idx, item)));
                out.push(item);
            }
            let (status, extra) = finished(r);
            let name = if status == "completed" { "response.completed" } else { "response.incomplete" };
            s.push_str(&ev(name, &format!("\"response\":{}", response(status, &out.join(","), &usage(r), extra))));
        }
        Err(e) => {
            let extra = format!(",\"error\":{{\"code\":\"server_error\",\"message\":\"{}\"}},\"incomplete_details\":null", http::json_escape(e));
            s.push_str(&ev("response.failed", &format!("\"response\":{}", response("failed", "", "null", &extra))));
        }
    }
    net::stream_push(conn, epoch, s.as_bytes());
    net::stream_end(conn, epoch);
    if let Ok(r) = result {
        log(&r);
    }
}

/// Esegue una richiesta di generazione e risponde nel formato dell'API.
fn serve_chat(conn: usize, epoch: u64, body: &[u8], api: http::Api) {
    let req = match parse_request(body, api) {
        Ok(r) => r,
        Err(e) => return net::respond(conn, epoch, api_error(api, "400 Bad Request", &e)),
    };
    if let Err(e) = ensure_model(&req.model, req.num_ctx) {
        return net::respond(conn, epoch, api_error(api, "404 Not Found", &e));
    }
    let model = http::MODEL_NAME.lock().clone().unwrap_or_default();
    let model_j = http::json_escape(&model);
    let id = REQUESTS.fetch_add(1, Ordering::Relaxed) + 1;
    let created = crate::sysinfo::unix_now();
    let now_iso = || crate::sysinfo::rfc3339(crate::sysinfo::unix_now());
    crate::kprint!("\n\x1b[96m[chat {} {:?}]\x1b[0m ", id, api);
    if api == http::Api::OpenAiResponses {
        return serve_responses(conn, epoch, req, id, &model_j);
    }

    if req.stream {
        let ctype = if api == http::Api::OpenAiChat { "text/event-stream" } else { "application/x-ndjson" };
        if !net::stream_begin(conn, epoch, http::stream_header(ctype)) {
            return;
        }
        let openai_chunk = |delta: &str, finish: &str| {
            format!(
                "data: {{\"id\":\"chatcmpl-allm-{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\
                 \"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":{}}}]}}\n\n",
                id, created, model_j, delta, finish
            )
        };
        if api == http::Api::OpenAiChat {
            net::stream_push(conn, epoch, openai_chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null").as_bytes());
        }
        let emit = |t: &str, reasoning: bool| -> bool {
            let piece = http::json_escape(t);
            // Ragionamento: reasoning_content (OpenAI), thinking (Ollama).
            let (ok, ol) = if reasoning { ("reasoning_content", "thinking") } else { ("content", "content") };
            let line = match api {
                http::Api::OpenAiChat | http::Api::OpenAiResponses => openai_chunk(&format!("{{\"{}\":\"{}\"}}", ok, piece), "null"),
                http::Api::OllamaChat => format!(
                    "{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\",\"{}\":\"{}\"}},\"done\":false}}\n",
                    model_j,
                    now_iso(),
                    ol,
                    piece
                )
                .replace(",\"content\":\"\",\"content\"", ",\"content\""),
                http::Api::OllamaGenerate => format!(
                    "{{\"model\":\"{}\",\"created_at\":\"{}\",\"{}\":\"{}\",\"done\":false}}\n",
                    model_j,
                    now_iso(),
                    if reasoning { "thinking" } else { "response" },
                    piece
                ),
            };
            // Il client se n'è andato: si smette di generare.
            net::stream_push(conn, epoch, line.as_bytes())
        };
        let mut stop = StopFilter::new(&req.stop);
        let result = chat(&req.messages, &req.images, &req.tools, req.effort, req.max_tokens, req.temperature, req.top_p, |t, reasoning| {
            if reasoning {
                return emit(t, true);
            }
            let s = stop.feed(t);
            (s.is_empty() || emit(&s, false)) && !stop.hit
        });
        if !stop.hit {
            let rest = stop.flush();
            if !rest.is_empty() {
                emit(&rest, false);
            }
        }
        let end = match (&result, api) {
            (Ok(r), http::Api::OpenAiChat) => {
                let mut s = String::new();
                if !r.calls.is_empty() {
                    s.push_str(&openai_chunk(&format!("{{\"tool_calls\":{}}}", openai_calls(&r.calls, true)), "null"));
                }
                let fin = match r.finish {
                    "length" => "length",
                    "tool_calls" => "tool_calls",
                    _ => "stop",
                };
                // I token vanno sempre nell'ultimo pezzo (come altri server compatibili: i client
                // come OpenCode li usano per sapere quanto contesto resta) e, se chiesto con
                // stream_options.include_usage, anche nel pezzo finale separato di OpenAI.
                let usage = format!(
                    "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
                    r.prompt_tokens,
                    r.completion_tokens,
                    r.prompt_tokens + r.completion_tokens,
                    r.reused
                );
                let last = openai_chunk("{}", &format!("\"{}\"", fin));
                s.push_str(&format!("{},\"usage\":{}}}\n\n", last.trim_end().trim_end_matches('}'), usage));
                if req.include_usage {
                    s.push_str(&format!(
                        "data: {{\"id\":\"chatcmpl-allm-{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{}}}\n\n",
                        id, created, model_j, usage
                    ));
                }
                s.push_str("data: [DONE]\n\n");
                s
            }
            (Ok(r), _) => {
                let tail = format!(
                    "\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{},\
                     \"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}}}\n",
                    if r.finish == "length" { "length" } else { "stop" },
                    r.prompt_ns + r.gen_ns,
                    r.prompt_tokens,
                    r.prompt_ns,
                    r.completion_tokens,
                    r.gen_ns
                );
                if api == http::Api::OllamaChat {
                    let calls = if r.calls.is_empty() { String::new() } else { format!(",\"tool_calls\":{}", ollama_calls(&r.calls)) };
                    format!(
                        "{{\"model\":\"{}\",\"created_at\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"\"{}}},{}",
                        model_j,
                        now_iso(),
                        calls,
                        tail
                    )
                } else {
                    format!("{{\"model\":\"{}\",\"created_at\":\"{}\",\"response\":\"\",{}", model_j, now_iso(), tail)
                }
            }
            (Err(e), http::Api::OpenAiChat) => format!("data: {{\"error\":{{\"message\":\"{}\"}}}}\n\n", http::json_escape(e)),
            (Err(e), _) => format!("{{\"error\":\"{}\"}}\n", http::json_escape(e)),
        };
        net::stream_push(conn, epoch, end.as_bytes());
        net::stream_end(conn, epoch);
        if let Ok(r) = result {
            crate::kprintln!(
                "\n\x1b[90m[chat {}: {} token, {:.1} token/s, {}, domanda {} token di cui {} riusati]\x1b[0m",
                id,
                r.completion_tokens,
                r.tokens_per_s,
                r.finish,
                r.prompt_tokens,
                r.reused
            );
        }
        return;
    }

    // Risposta unica (con le sequenze di arresto la generazione si ferma alla prima).
    let mut stop = StopFilter::new(&req.stop);
    let mut r = match chat(&req.messages, &req.images, &req.tools, req.effort, req.max_tokens, req.temperature, req.top_p, |t, reasoning| {
        reasoning || {
            stop.feed(t);
            !stop.hit
        }
    }) {
        Ok(r) => r,
        Err(e) => return net::respond(conn, epoch, api_error(api, chat_status(&e), &e)),
    };
    StopFilter::cut(&req.stop, &mut r.text);
    crate::kprintln!("\n\x1b[90m[chat {}: {} token, {:.1} token/s, domanda {} token di cui {} riusati]\x1b[0m", id, r.completion_tokens, r.tokens_per_s, r.prompt_tokens, r.reused);
    let text = http::json_escape(&r.text);
    let finish = if r.finish == "length" { "length" } else { "stop" };
    // Con le chiamate: content null se non c'è testo, tool_calls e finish_reason "tool_calls".
    let reason_oa = if r.reasoning.is_empty() { String::new() } else { format!(",\"reasoning_content\":\"{}\"", http::json_escape(&r.reasoning)) };
    let reason_ol = if r.reasoning.is_empty() { String::new() } else { format!(",\"thinking\":\"{}\"", http::json_escape(&r.reasoning)) };
    let (content_j, calls_j, finish_oa) = if r.calls.is_empty() {
        (format!("\"{}\"", text), String::new(), finish)
    } else {
        (
            if r.text.trim().is_empty() { String::from("null") } else { format!("\"{}\"", text) },
            format!(",\"tool_calls\":{}", openai_calls(&r.calls, false)),
            "tool_calls",
        )
    };
    let body = match api {
        http::Api::OpenAiChat => format!(
            "{{\"id\":\"chatcmpl-allm-{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\
             \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}{}}},\"finish_reason\":\"{}\"}}],\
             \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\"token_al_secondo\":{:.1}}}",
            id,
            created,
            model_j,
            content_j,
            reason_oa,
            calls_j,
            finish_oa,
            r.prompt_tokens,
            r.completion_tokens,
            r.prompt_tokens + r.completion_tokens,
            r.reused,
            r.tokens_per_s
        ),
        _ => {
            let content = if api == http::Api::OllamaChat {
                let calls = if r.calls.is_empty() { String::new() } else { format!(",\"tool_calls\":{}", ollama_calls(&r.calls)) };
                format!("\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{}{}}}", text, reason_ol, calls)
            } else {
                format!("\"response\":\"{}\"{}", text, reason_ol)
            };
            format!(
                "{{\"model\":\"{}\",\"created_at\":\"{}\",{},\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\
                 \"load_duration\":0,\"prompt_eval_count\":{},\"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}}}",
                model_j,
                now_iso(),
                content,
                finish,
                r.prompt_ns + r.gen_ns,
                r.prompt_tokens,
                r.prompt_ns,
                r.completion_tokens,
                r.gen_ns
            )
        }
    };
    net::respond(conn, epoch, http::json_response("200 OK", &body));
}
