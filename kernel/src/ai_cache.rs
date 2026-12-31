//! Cache KV della conversazione salvata sull'SSD: dopo un riavvio (o quando la conversazione
//! è uscita dalla cache della GPU e dalla RAM) la richiesta che la continua la rilegge invece
//! di rielaborare centinaia di migliaia di token.
//!
//! Un file nascosto dell'archivio per modello (`cache/<file del modello>.kv`), grande quanto la
//! cache KV del contesto intero e scritto a pezzi:
//!
//! - 0: intestazione, copia A (4 KiB); 4 KiB: copia B. Vale quella integra con la sequenza
//!   più alta: ogni salvataggio scrive l'altra, per ultima;
//! - 8 KiB: chiavi delle posizioni (u64, come `Engine::cached`);
//! - per ogni parte della cache KV (strato e K, V, scale) le `cap` posizioni, come in memoria;
//! - due posti per la copia degli anelli degli strati a finestra (l'intestazione dice quale
//!   vale).
//!
//! Dopo ogni risposta si scrive solo la parte nuova (la conversazione cresce in coda) e gli
//! anelli; se la conversazione cambia prima della fine di quella salvata, prima si invalida
//! l'intestazione. Un riavvio a metà lascia valido il salvataggio precedente (o nessuno),
//! mai uno a metà.

use super::{common_prefix, save_live, Engine, Gpu, CONV_MIN};
use crate::arch::cpu;
use crate::disco;
use crate::net::{self, http};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const MAGIC: &[u8; 8] = b"ALLMKV01";
/// Da aumentare se cambia il calcolo di K e V fuori dai programmi della GPU (tabella della
/// RoPE, norme, formato della cache): le cache salvate con il calcolo vecchio non valgono più.
/// I programmi della GPU entrano da soli nell'impronta (`nvidia::programs_hash`).
const KV_FORMAT: u32 = 1;
const HDR: u64 = 4096;
/// Buffer di appoggio fra la memoria della cache KV e l'SSD.
const STAGE: u64 = 64 << 20;
/// Conversazioni più corte non si salvano: si rielaborano in pochi secondi (e così il titolo
/// di OpenCode o la prova all'avvio non toccano quella salvata).
const DISK_MIN: usize = 2048;
/// La conversazione salvata si rilegge solo se fa ripartire almeno tante posizioni più
/// avanti della cache della GPU.
const RESUME_GAIN: usize = 1024;
/// Una conversazione più corta e diversa da quella salvata la sostituisce solo se quella
/// salvata non si usa da 10 minuti (un sotto-agente di OpenCode non la cancella; una
/// conversazione ricominciata dopo il riassunto del contesto sì).
const KEEP_US: u64 = 10 * 60 * 1_000_000;

fn align(x: u64) -> u64 {
    x.next_multiple_of(4096)
}

/// Buffer di appoggio: con la GPU nella RAM visibile alla GPU (la CPU non lo tocca mai), con
/// la CPU memoria normale.
struct Stage {
    pa: u64,
    len: u64,
    va: u64,
    gpu: bool,
}

impl Stage {
    fn new(gpu: bool) -> Result<Stage, String> {
        if gpu {
            let (pa, len, va) = crate::nvidia::conv_buf(STAGE)?;
            // Niente righe della CPU in sospeso nelle cache, che potrebbero coprire quello che
            // scrive la GPU.
            cpu::clflush_range(pa, len);
            Ok(Stage { pa, len, va, gpu })
        } else {
            let pa = crate::phys::alloc(STAGE, 4096, None).ok_or("memoria insufficiente per il buffer della cache sull'SSD")?;
            Ok(Stage { pa, len: STAGE, va: 0, gpu })
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        if self.gpu {
            crate::nvidia::conv_buf_free(self.pa, self.len);
        } else {
            crate::phys::free(self.pa, self.len);
        }
    }
}

/// Pagine di memoria fisica per i trasferimenti con l'SSD, liberate alla fine.
struct Pages {
    pa: u64,
    len: u64,
}

impl Pages {
    fn new(len: u64) -> Result<Pages, String> {
        let len = align(len.max(1));
        let pa = crate::phys::alloc_zeroed(len, 4096, None).ok_or("memoria insufficiente per la cache sull'SSD")?;
        Ok(Pages { pa, len })
    }
    fn bytes(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pa as *mut u8, self.len as usize) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        crate::phys::free(self.pa, self.len);
    }
}

/// Cache sull'SSD del modello caricato.
pub(super) struct DiskCache {
    name: String,
    fp: [u8; 32],
    /// Byte per posizione di ogni parte, posizioni per parte, byte della copia degli anelli.
    bpp: Vec<u64>,
    cap: usize,
    ring_len: u64,
    /// Posizione del file nella partizione dati (None: non ancora creato).
    off: Option<u64>,
    /// Sequenza dell'ultima intestazione scritta o letta.
    seq: u64,
    /// Posizioni salvate (0 = niente) e posto degli anelli che vale; chiavi salvate.
    m: usize,
    slot: usize,
    keys: Vec<u64>,
    /// Ultimo uso della conversazione salvata (TSC).
    touch: u64,
    stage: Option<Stage>,
    /// Un errore di scrittura o di lettura: niente più salvataggi fino al prossimo caricamento.
    broken: bool,
}

impl DiskCache {
    fn keys_off(&self) -> u64 {
        2 * HDR
    }
    fn part_off(&self, i: usize) -> u64 {
        let cap = self.cap as u64;
        self.keys_off() + align(cap * 8) + self.bpp[..i].iter().map(|b| align(cap * b)).sum::<u64>()
    }
    fn ring_off(&self, slot: usize) -> u64 {
        self.part_off(self.bpp.len()) + slot as u64 * align(self.ring_len)
    }
    fn total(&self) -> u64 {
        self.ring_off(2)
    }
    fn per_pos(&self) -> u64 {
        self.bpp.iter().sum::<u64>() + 8
    }

    /// Scrive un'intestazione (sequenza successiva, nella copia che non è l'ultima).
    fn put_header(&mut self, off: u64, m: usize, slot: usize) -> Result<(), String> {
        let seq = self.seq + 1;
        let mut p = Pages::new(HDR)?;
        let b = p.bytes();
        b[0..8].copy_from_slice(MAGIC);
        b[12..20].copy_from_slice(&seq.to_le_bytes());
        b[20..52].copy_from_slice(&self.fp);
        b[52..60].copy_from_slice(&(self.cap as u64).to_le_bytes());
        b[60..68].copy_from_slice(&(m as u64).to_le_bytes());
        b[68..72].copy_from_slice(&(slot as u32).to_le_bytes());
        b[72..80].copy_from_slice(&crate::sysinfo::unix_now().to_le_bytes());
        let name = self.name.as_bytes();
        let n = name.len().min(160);
        b[80..80 + n].copy_from_slice(&name[..n]);
        let crc = disco::crc32(&b[12..]);
        b[8..12].copy_from_slice(&crc.to_le_bytes());
        disco::archive_write(off + (seq % 2) * HDR, p.pa, HDR as usize)?;
        disco::archive_flush()?;
        self.seq = seq;
        Ok(())
    }
}

/// Intestazione letta: sequenza, impronta, posizioni per parte, posizioni salvate, posto
/// degli anelli, ora del salvataggio.
fn parse_header(b: &[u8]) -> Option<(u64, [u8; 32], usize, usize, usize, u64)> {
    if &b[0..8] != MAGIC || disco::crc32(&b[12..HDR as usize]) != u32::from_le_bytes(b[8..12].try_into().unwrap()) {
        return None;
    }
    let u = |a: usize| u64::from_le_bytes(b[a..a + 8].try_into().unwrap());
    Some((
        u(12),
        b[20..52].try_into().unwrap(),
        u(52) as usize,
        u(60) as usize,
        u32::from_le_bytes(b[68..72].try_into().unwrap()) as usize,
        u(72),
    ))
}

/// Disposizione della cache KV del modello caricato: byte per posizione di ogni parte,
/// posizioni per parte, byte della copia degli anelli. None: niente salvataggio (modello
/// diviso fra CPU e GPU, GPU AMD).
fn layout(e: &Engine) -> Option<(Vec<u64>, usize, u64)> {
    match &e.gpu {
        Some(Gpu::Nvidia(g)) => g.disk_layout().map(|(bpp, ring)| (bpp, g.ctx, ring)),
        None if e.state.kv_layers == e.model.cfg.n_layer && e.state.kv_layers > 0 => {
            let kv = (e.model.cfg.n_head_kv * e.model.cfg.head_dim * 2) as u64;
            Some((vec![kv; 2 * e.state.kv_layers], e.state.ctx, 0))
        }
        _ => None,
    }
}

/// Impronta di quello da cui dipendono i valori della cache: file del modello, disposizione,
/// programmi della GPU. None se il modello non viene dall'archivio dell'SSD.
fn fingerprint(e: &Engine, bpp: &[u64], cap: usize, ring_len: u64) -> Option<[u8; 32]> {
    let f = http::FILES.lock().iter().find(|f| f.name == e.file).cloned()?;
    f.disk?;
    let ring = e.gpu.as_ref().map_or(0, |g| g.ring());
    let mut h = crate::sha256::Sha256::new();
    h.update(
        format!(
            "all.llm cache KV {} | {} {} {} | {} | {:?} {} {} {} {}",
            KV_FORMAT,
            e.file,
            f.len,
            f.sha256,
            if e.gpu.is_some() { "nvidia" } else { "cpu" },
            bpp,
            cap,
            ring_len,
            ring,
            e.model.cfg.swa
        )
        .as_bytes(),
    );
    if e.gpu.is_some() {
        h.update(&crate::nvidia::programs_hash());
    }
    Some(h.finish())
}

/// Nome del file della cache nell'archivio (non finisce in ".gguf": un kernel che non lo
/// conosce non lo prende per un modello).
fn file_name(model: &str) -> String {
    let m = &model[..model.floor_char_boundary(150)];
    format!("cache/{}.kv", m)
}

/// Al primo uso del modello caricato: legge la conversazione salvata, se c'è e se vale per
/// questo modello caricato così (stesso file, contesto, formato della cache, programmi).
pub(super) fn open(e: &mut Engine) {
    if e.disk_open {
        return;
    }
    e.disk_open = true;
    if !disco::archive_ready() {
        return;
    }
    let Some((bpp, cap, ring_len)) = layout(e) else { return };
    let Some(fp) = fingerprint(e, &bpp, cap, ring_len) else { return };
    let mut dc = DiskCache {
        name: file_name(&e.file),
        fp,
        bpp,
        cap,
        ring_len,
        off: None,
        seq: 0,
        m: 0,
        slot: 0,
        keys: Vec::new(),
        touch: cpu::rdtsc(),
        stage: None,
        broken: false,
    };
    if let Some(f) = disco::archive_files(&dc.name).into_iter().find(|f| f.name == dc.name) {
        if f.len != dc.total() {
            // Contesto o formato della cache cambiati: il file si rifà della misura nuova.
            if let Err(err) = disco::archive_delete(&dc.name) {
                crate::warn!("Cache sull'SSD: file vecchio non tolto: {}", err);
                return;
            }
        } else {
            dc.off = Some(f.off);
            if let Err(err) = read_saved(&mut dc, f.off) {
                crate::warn!("Cache sull'SSD non letta: {}", err);
                dc.broken = true;
            }
        }
    }
    if dc.m > 0 {
        crate::info!(
            "Cache sull'SSD: conversazione di {} token salvata ({} MiB): si rilegge se una richiesta la continua",
            dc.m,
            (dc.m as u64 * dc.per_pos()) >> 20
        );
    }
    e.disk = Some(dc);
}

/// Intestazioni e chiavi della conversazione salvata.
fn read_saved(dc: &mut DiskCache, off: u64) -> Result<(), String> {
    let mut p = Pages::new(2 * HDR)?;
    disco::archive_read(off, 0, p.pa, 2 * HDR)?;
    let b = p.bytes();
    let best = (0..2).filter_map(|c| parse_header(&b[c * HDR as usize..(c + 1) * HDR as usize])).max_by_key(|h| h.0);
    let Some((seq, fp, cap, m, slot, _)) = best else { return Ok(()) };
    dc.seq = seq;
    if fp != dc.fp || cap != dc.cap || m > dc.cap || slot > 1 || m == 0 {
        return Ok(());
    }
    let mut kp = Pages::new(m as u64 * 8)?;
    disco::archive_read(off, dc.keys_off(), kp.pa, kp.len)?;
    dc.keys = kp.bytes()[..m * 8].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    dc.m = m;
    dc.slot = slot;
    Ok(())
}

/// Copia fra la cache KV in memoria e il buffer di appoggio: byte `off..off + len` della
/// parte `i` (`save`: dalla cache al buffer).
fn part_copy(e: &mut Engine, st: &Stage, save: bool, i: usize, off: u64, len: u64, bpp: u64) -> Result<(), String> {
    match &e.gpu {
        Some(Gpu::Nvidia(g)) => g.disk_copy(save, i, off, len, st.va).map(|_| ()),
        None => {
            let ctx = e.state.ctx as u64;
            let (k, v) = e.state.kv_raw();
            let src = if i % 2 == 0 { k } else { v };
            let base = ((i / 2) as u64 * ctx * bpp + off) as usize;
            let mem = src.get_mut(base..base + len as usize).ok_or("posizioni fuori dalla cache KV della CPU")?;
            let buf = unsafe { core::slice::from_raw_parts_mut(st.pa as *mut u8, len as usize) };
            if save {
                buf.copy_from_slice(mem);
            } else {
                mem.copy_from_slice(buf);
            }
            Ok(())
        }
        _ => Err(String::from("cache KV non salvabile con questo motore")),
    }
}

/// Copia degli anelli fatta alla fine della domanda (indirizzo fisico, byte).
fn ring_phys(e: &Engine) -> Option<(u64, u64)> {
    match &e.gpu {
        Some(Gpu::Nvidia(g)) => g.ring_snap_phys(),
        _ => None,
    }
}

/// Crea il file nell'archivio (intestazione senza conversazione).
fn create(dc: &mut DiskCache) -> Result<u64, String> {
    let total = dc.total();
    let off = disco::archive_reserve(total)?;
    let res = (|| {
        // Lo spazio può contenere un vecchio file con la stessa disposizione: tutte e due le
        // intestazioni si riscrivono.
        let z = Pages::new(2 * HDR)?;
        disco::archive_write(off, z.pa, 2 * HDR as usize)?;
        dc.seq = 0;
        dc.put_header(off, 0, 0)?;
        disco::archive_commit(&dc.name, off, total, [0; 32])
    })();
    if let Err(err) = res {
        disco::archive_cancel(off);
        return Err(err);
    }
    dc.off = Some(off);
    Ok(off)
}

/// Dopo una risposta (dal ciclo principale): salva la conversazione in cache se continua
/// quella salvata, o se la deve sostituire.
pub(super) fn save(e: &mut Engine) {
    let Some(dc) = e.disk.as_ref() else { return };
    if dc.broken {
        return;
    }
    // Conversazione da salvare: con gli anelli quella della fine dell'ultima domanda (gli
    // anelli salvati sono la loro copia di quel momento), se no tutta quella in cache.
    let cand: Vec<u64> = {
        let cached = e.cached.lock();
        if dc.ring_len > 0 {
            if e.ring_keys.is_empty() || common_prefix(&e.ring_keys, &cached) < e.ring_keys.len() {
                return;
            }
            e.ring_keys.clone()
        } else {
            cached.clone()
        }
    };
    let p = cand.len().min(dc.cap);
    if p < DISK_MIN {
        return;
    }
    let d = common_prefix(&dc.keys, &cand[..p]);
    let from = if d >= dc.m {
        if p == dc.m {
            // Già salvata.
            e.disk.as_mut().unwrap().touch = cpu::rdtsc();
            return;
        }
        dc.m
    } else if p >= dc.m || cpu::elapsed_us(dc.touch) >= KEEP_US {
        d
    } else {
        return;
    };
    let mut dc = e.disk.take().unwrap();
    let t0 = cpu::rdtsc();
    let replaced = from < dc.m;
    match write(e, &mut dc, from, &cand[..p]) {
        Ok(bytes) => crate::kprintln!(
            "\n\x1b[90m[cache sull'SSD: conversazione di {} token{}, {} MiB scritti in {} ms]\x1b[0m",
            p,
            if replaced { " al posto di quella salvata" } else { "" },
            bytes >> 20,
            cpu::elapsed_us(t0) / 1000
        ),
        Err(err) => {
            crate::warn!("Cache sull'SSD non salvata: {}", err);
            dc.broken = true;
        }
    }
    e.disk = Some(dc);
}

/// Scrive le posizioni `from..` di `cand` (e gli anelli), poi l'intestazione. Restituisce i
/// byte scritti.
fn write(e: &mut Engine, dc: &mut DiskCache, from: usize, cand: &[u64]) -> Result<u64, String> {
    let off = match dc.off {
        Some(o) => o,
        None => create(dc)?,
    };
    if dc.stage.is_none() {
        dc.stage = Some(Stage::new(e.gpu.is_some())?);
    }
    let to = cand.len();
    // Le posizioni da `from` cambiano rispetto a quelle salvate: prima l'intestazione non
    // vale più (un riavvio a metà non deve lasciare dati misti).
    // (Le chiavi prima di `from` restano: sono uguali in tutte e due le conversazioni.)
    if from < dc.m {
        dc.put_header(off, 0, dc.slot)?;
        dc.m = 0;
    }
    let mut bytes = 0u64;
    // Chiavi (dal blocco che contiene `from`: quelle prima sono uguali).
    let k0 = (from as u64 * 8) & !4095;
    let k1 = align(to as u64 * 8);
    let mut kp = Pages::new(k1 - k0)?;
    for (j, c) in kp.bytes().chunks_exact_mut(8).enumerate() {
        if let Some(k) = cand.get(k0 as usize / 8 + j) {
            c.copy_from_slice(&k.to_le_bytes());
        }
    }
    disco::archive_write(off + dc.keys_off() + k0, kp.pa, (k1 - k0) as usize)?;
    bytes += k1 - k0;
    drop(kp);
    // Parti della cache KV, a pezzi attraverso il buffer di appoggio.
    let st = dc.stage.take().unwrap();
    let res = (|| {
        for i in 0..dc.bpp.len() {
            let bpp = dc.bpp[i];
            let plen = dc.cap as u64 * bpp;
            let b0 = (from as u64 * bpp) & !4095;
            let b1 = align(to as u64 * bpp);
            let mut x = b0;
            while x < b1 {
                let n = (b1 - x).min(STAGE);
                part_copy(e, &st, true, i, x, n.min(plen - x), bpp)?;
                disco::archive_write(off + dc.part_off(i) + x, st.pa, n as usize)?;
                bytes += n;
                x += n;
                net::poll();
            }
        }
        Ok::<(), String>(())
    })();
    dc.stage = Some(st);
    res?;
    // Anelli nel posto che non vale adesso.
    let mut slot = dc.slot;
    if dc.ring_len > 0 {
        let (pa, len) = ring_phys(e).ok_or("copia degli anelli mancante")?;
        if len != dc.ring_len {
            return Err(String::from("copia degli anelli di misura diversa"));
        }
        slot = 1 - dc.slot;
        disco::archive_write(off + dc.ring_off(slot), pa, len as usize)?;
        bytes += len;
    }
    disco::archive_flush()?;
    dc.put_header(off, to, slot)?;
    dc.keys.truncate(from);
    dc.keys.extend_from_slice(&cand[from..]);
    dc.m = to;
    dc.slot = slot;
    dc.touch = cpu::rdtsc();
    Ok(bytes)
}

/// Prima di elaborare la domanda: se la conversazione salvata sull'SSD fa ripartire molto più
/// avanti della cache in memoria (dopo un riavvio è vuota), la rilegge. `start`: punto da cui
/// si ripartirebbe senza; `prev`: conversazione in cache (messa da parte nella RAM, se si
/// può, prima di sovrascriverla). Restituisce il nuovo punto di partenza e la conversazione
/// ora in cache; (0, vuota) se la lettura non è riuscita a metà.
pub(super) fn resume(e: &mut Engine, keys: &[u64], start: usize, prev: &[u64], conv_saved: bool, notes: &mut Vec<String>) -> Option<(usize, Vec<u64>)> {
    open(e);
    let dc = e.disk.as_ref()?;
    if dc.broken || dc.m == 0 || keys.is_empty() {
        return None;
    }
    let s = common_prefix(&dc.keys, keys).min(keys.len() - 1);
    // Con gli anelli il punto di ripartenza deve avere la sua finestra nella copia salvata.
    let ring = e.gpu.as_ref().map_or(0, |g| g.ring());
    let win = e.model.cfg.swa;
    if ring > 0 && dc.m > ring && (s + 1).saturating_sub(win) < dc.m - ring {
        return None;
    }
    if s < DISK_MIN || s < start + RESUME_GAIN {
        return None;
    }
    // La conversazione in cache (se diversa) si mette da parte nella RAM prima di
    // sovrascriverla.
    let dk_prefix = common_prefix(prev, &dc.keys);
    if !conv_saved && prev.len() >= CONV_MIN && dk_prefix < prev.len() {
        if let Err(err) = save_live(e, prev, notes) {
            notes.push(format!("conversazione in cache non messa da parte: {}", err));
        }
    }
    let mut dc = e.disk.take().unwrap();
    let t0 = cpu::rdtsc();
    let res = read_back(e, &mut dc);
    let out = match res {
        Ok(bytes) => {
            notes.push(format!(
                "cache sull'SSD: riletta la conversazione di {} token ({} MiB in {} ms), si riparte da {}",
                dc.m,
                bytes >> 20,
                cpu::elapsed_us(t0) / 1000,
                s
            ));
            dc.touch = cpu::rdtsc();
            e.ring_keys = if dc.ring_len > 0 { dc.keys.clone() } else { Vec::new() };
            e.ring_live = true;
            Some((s, dc.keys.clone()))
        }
        Err(err) => {
            // La cache in memoria è in parte sovrascritta: si rielabora da capo.
            crate::warn!("Cache sull'SSD non riletta: {}", err);
            dc.broken = true;
            e.ring_keys.clear();
            e.ring_live = true;
            Some((0, Vec::new()))
        }
    };
    e.disk = Some(dc);
    out
}

/// Rilegge le posizioni salvate nella cache KV e gli anelli. Restituisce i byte letti.
fn read_back(e: &mut Engine, dc: &mut DiskCache) -> Result<u64, String> {
    let off = dc.off.ok_or("file della cache mancante")?;
    if dc.stage.is_none() {
        dc.stage = Some(Stage::new(e.gpu.is_some())?);
    }
    let st = dc.stage.take().unwrap();
    let mut bytes = 0u64;
    let res = (|| {
        for i in 0..dc.bpp.len() {
            let bpp = dc.bpp[i];
            let plen = dc.cap as u64 * bpp;
            let b1 = align(dc.m as u64 * bpp);
            let mut x = 0;
            while x < b1 {
                let n = (b1 - x).min(STAGE);
                disco::archive_read(off, dc.part_off(i) + x, st.pa, n)?;
                part_copy(e, &st, false, i, x, n.min(plen - x), bpp)?;
                bytes += n;
                x += n;
                net::poll();
            }
        }
        Ok::<(), String>(())
    })();
    dc.stage = Some(st);
    res?;
    if dc.ring_len > 0 {
        let (pa, len) = ring_phys(e).ok_or("copia degli anelli mancante")?;
        if len != dc.ring_len {
            return Err(String::from("copia degli anelli di misura diversa"));
        }
        disco::archive_read(off, dc.ring_off(dc.slot), pa, len)?;
        bytes += len;
        if let Some(g) = &e.gpu {
            g.ring_copy(false)?;
        }
    }
    Ok(bytes)
}

/// Il modello `name` è stato eliminato dall'archivio: anche la sua cache.
pub(super) fn forget(name: &str) {
    let n = file_name(name);
    if disco::archive_files(&n).iter().any(|f| f.name == n) {
        if let Err(err) = disco::archive_delete(&n) {
            crate::warn!("Cache sull'SSD di {} non tolta: {}", name, err);
        }
    }
}
