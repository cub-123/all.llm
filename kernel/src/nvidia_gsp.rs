//! Avvio di GSP-RM sulle GPU NVIDIA Blackwell GB20x tramite l'FSP.
//!
//! Segue il driver aperto 570.144 in modalità "client GSP" (kgspInitRm →
//! _kgspBootGspRm → kgspBootstrap_GH100): la CPU prepara nella RAM di sistema
//! le immagini firmate (bootloader, ELF di GSP-RM in tabelle radix3, firma),
//! i registri di LibOS, le code dei messaggi e i parametri di avvio, accoda i
//! primi due RPC (SET_SYSTEM_INFO e SET_REGISTRY) e manda all'FSP il messaggio
//! COT. L'FSP verifica e avvia GSP-FMC, che con l'ACR crea la zona protetta
//! WPR2 nella VRAM, ci copia GSP-RM e lo avvia; GSP-RM risponde nella coda di
//! stato con l'evento INIT_DONE.
//!
//! Tutti i buffer restano allocati per sempre: GSP-RM li usa finché la GPU è accesa.

use super::*;

#[path = "nvidia_canale.rs"]
mod canale;
pub(super) use canale::PREFETCH;
#[path = "nvidia_mem.rs"]
mod mem;
#[path = "nvidia_llm.rs"]
pub(super) mod llm;
#[path = "nvidia_potenza.rs"]
mod potenza;
#[path = "nvidia_fwsec.rs"]
mod fwsec;

/// BAR0 della prima GPU NVIDIA, con la decodifica della memoria e il bus master attivi.
fn ada_bar0() -> Result<u64, String> {
    let d = CAPTURE.lock().first().map(|c| c.dev).ok_or("nessuna GPU NVIDIA")?;
    if let Some(pci) = PCI.lock().as_ref() {
        pci.enable_dma(&d);
    }
    let arch = (rd(d.bars[0], NV_PMC_BOOT_42) >> 24) & 0x3f;
    if !(0x16..=0x19).contains(&arch) {
        return Err(format!("architettura {:#x}: questi passi sono per Turing, Ampere e Ada", arch));
    }
    Ok(d.bars[0])
}

/// Dimensioni dell'ELF di GSP-RM e del bootloader (dai firmware ricevuti, se ci sono).
fn ada_sizes() -> (u64, u64, &'static str) {
    let elf = mem_file(FW_GSP).ok().and_then(|g| elf_sections(g).ok().and_then(|s| elf_section(&s, ".fwimage").ok().map(|f| f.len() as u64)));
    let bl = mem_file(FW_BOOTLOADER).ok().map(|b| le32(b, 20));
    match (elf, bl) {
        (Some(e), Some(b)) => (e, b, "dai firmware"),
        _ => (0x3c9_9000, 0x9000, "valori di 570.144: firmware non ricevuti"),
    }
}

/// Passo "avvio-stato": registri dell'avvio da Turing ad Ada (solo letture).
pub(super) fn ada_state() -> Result<String, String> {
    Ok(fwsec::boot_state(ada_bar0()?))
}

/// Passo "fwsec": FWSEC dalla flash e layout della VRAM, senza eseguire nulla.
pub(super) fn ada_fwsec() -> Result<String, String> {
    let bar0 = ada_bar0()?;
    let f = fwsec::fwsec_from_prom(bar0)?;
    let (elf, bl, src) = ada_sizes();
    let l = fwsec::fb_layout(bar0, elf, bl);
    Ok(format!("{}; layout ({}): {}", f.note, src, l.text()))
}

static FRTS_DONE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Passo "frts": FWSEC con il comando FRTS sul falcon GSP (una volta per accensione).
pub(super) fn ada_frts() -> Result<String, String> {
    let bar0 = ada_bar0()?;
    if FRTS_DONE.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("FWSEC-FRTS già eseguito: serve un riavvio del PC"));
    }
    let f = fwsec::fwsec_from_prom(bar0)?;
    let (elf, bl, _) = ada_sizes();
    let l = fwsec::fb_layout(bar0, elf, bl);
    fwsec::run_frts(bar0, &f, l.frts_offset)
}

/// Consumo, stato P, frequenze e temperatura in breve.
pub(super) fn power_short() -> String {
    potenza::sensors_short()
}

/// Ogni secondo dal ciclo principale: riposo e limite di potenza di riposo dopo un po' senza
/// lavori.
pub(super) fn power_tick() {
    potenza::tick()
}

/// Passi "riposo" (subito) e "sveglia".
pub(super) fn rest_now(on: bool) -> Result<String, String> {
    potenza::rest_now(on)
}


/// Sensori della GPU (consumo, temperatura, stato P, frequenze) e limite di potenza.
pub(super) fn power_text() -> Option<String> {
    potenza::report()
}

/// Stato per la pagina (senza aspettare i lock: la pagina si serve anche mentre la GPU
/// lavora).
pub(super) fn page_info() -> Option<PageInfo> {
    let gsp = match RPC.try_lock() {
        Some(g) => g.is_some(),
        None => true,
    };
    if !gsp {
        return None;
    }
    let ready = match canale::GPU.try_lock() {
        Some(g) => g.is_some(),
        None => true,
    };
    let free = mem::VRAM.try_lock().and_then(|v| v.as_ref().map(|v| v.free_total()));
    let model = llm::MODEL_VRAM.load(core::sync::atomic::Ordering::Relaxed);
    let (state, state_en) = if model > 0 {
        ("driver all.llm: modello sulla GPU", "all.llm driver: model on the GPU")
    } else if ready {
        ("driver all.llm: pronta per l'inferenza", "all.llm driver: ready for inference")
    } else {
        ("driver all.llm: GSP-RM avviato", "all.llm driver: GSP-RM started")
    };
    Some(PageInfo {
        state: String::from(state),
        state_en: String::from(state_en),
        vram_total: mem::VRAM_TOTAL.load(core::sync::atomic::Ordering::Relaxed),
        vram_free: free,
        vram_model: model,
        sensors: potenza::sensors_json(),
    })
}

/// Passo "potenza" (sensori e stato con i due limiti, tempo per arrivare alla banda piena).
pub(super) fn power_test() -> Result<String, String> {
    llm::power_test()
}

/// Passo "copia" (primo canale con il copy engine).
pub(super) fn copy_test(vram: bool) -> Result<String, String> {
    canale::copy_test(vram)
}

/// Passo "calcolo" (canale sul motore GR con l'oggetto di calcolo).
pub(super) fn compute_test() -> Result<String, String> {
    let r = canale::compute_test()?;
    // Banda della VRAM (una volta): serve alle stime di velocità del catalogo.
    if llm::VRAM_GBS.load(core::sync::atomic::Ordering::Relaxed) != 0 {
        return Ok(r);
    }
    let mut g = RPC.lock();
    let mut gl = canale::GPU.lock();
    let bw = match (g.as_mut(), gl.as_mut()) {
        (Some(rpc), Some(gpu)) => llm::measure_bandwidth(gpu, rpc),
        _ => Err(String::from("canale non pronto")),
    };
    Ok(match bw {
        Ok(b) => format!("{}; banda della VRAM {:.0} GB/s", r, b),
        Err(e) => format!("{}; banda della VRAM non misurata: {}", r, e),
    })
}

/// Banda della VRAM misurata (GB/s, 0 se non ancora misurata).
pub(super) fn vram_gbs() -> f64 {
    f64::from_bits(llm::VRAM_GBS.load(core::sync::atomic::Ordering::Relaxed))
}

/// Passo "memoria" (allocatore della VRAM, rimappature e invalidazione del TLB).
pub(super) fn memory_test() -> Result<String, String> {
    canale::memory_test()
}

/// Passo "pstato" (controlli per lo stato P e banda della VRAM dopo ciascuno).
pub(super) fn pstate_test() -> Result<String, String> {
    llm::pstate_test()
}

/// Passo "barriere" (costo e correttezza delle varianti di barriera).
pub(super) fn barrier_test() -> Result<String, String> {
    llm::barrier_test()
}

/// Passo "strati-N": al massimo N strati sulla GPU dal prossimo caricamento (0 = in base
/// alla VRAM), per provare il modello diviso fra GPU e CPU.
pub(super) fn set_max_layers(n: usize) -> Result<String, String> {
    llm::MAX_LAYERS.store(n, core::sync::atomic::Ordering::Relaxed);
    Ok(if n == 0 {
        String::from("strati sulla GPU scelti in base alla VRAM (dal prossimo caricamento)")
    } else {
        format!("al massimo {} {} sulla GPU (dal prossimo caricamento)", n, if n == 1 { "strato" } else { "strati" })
    })
}

/// Passo "posti-N": posti dei parziali dell'attenzione della domanda a blocchi (per le prove).
pub(super) fn set_batch_slots(n: usize) -> Result<String, String> {
    llm::SLOTS_TEST.store(n, core::sync::atomic::Ordering::Relaxed);
    Ok(if n == 0 {
        String::from("posti dei parziali della domanda a blocchi come di base (dal prossimo caricamento)")
    } else {
        format!(
            "al massimo {} {} per i parziali della domanda a blocchi: più pezzi per gruppo (dal prossimo caricamento)",
            n,
            if n == 1 { "posto" } else { "posti" }
        )
    })
}

/// Passo "barriera-N": barriera usata dal motore (per le prove).
pub(super) fn set_barrier(n: usize) -> Result<String, String> {
    if n >= llm::BARRIER_NAMES.len() {
        return Err(format!("barriera {} inesistente (0-{})", n, llm::BARRIER_NAMES.len() - 1));
    }
    llm::BARRIER.store(n, core::sync::atomic::Ordering::Relaxed);
    Ok(format!("barriera del motore: {}", llm::BARRIER_NAMES[n]))
}

/// Passo "matvec" (prodotto matrice-vettore Q8_0 sulla GPU contro la CPU).
pub(super) fn matvec_test() -> Result<String, String> {
    llm::matvec_test()
}

/// Passo "formati" (prodotti Q2_K, Q3_K, IQ4_XS contro la CPU).
pub(super) fn formats_test() -> Result<String, String> {
    llm::formats_test()
}

const PAGE: u64 = 4096;

/// Buffer contiguo nella RAM di sistema (indirizzo fisico = indirizzo virtuale).
struct Buf {
    pa: u64,
    len: u64,
}

impl Buf {
    fn new(len: u64) -> Result<Buf, String> {
        let len = (len + PAGE - 1) & !(PAGE - 1);
        // La GPU raggiunge 47 bit di indirizzo fisico.
        let pa = crate::phys::alloc_zeroed(len, PAGE, Some(1 << 47))
            .ok_or_else(|| format!("memoria insufficiente per un buffer di {} KiB", len >> 10))?;
        Ok(Buf { pa, len })
    }
    fn bytes(&self) -> &'static mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pa as *mut u8, self.len as usize) }
    }
    fn put(&self, off: usize, data: &[u8]) {
        self.bytes()[off..off + data.len()].copy_from_slice(data);
    }
    fn w8(&self, off: usize, v: u8) {
        self.bytes()[off] = v;
    }
    // Scritture a parole solo dentro il buffer (le posizioni possono venire da dati della
    // scheda, come il VBIOS).
    fn w32(&self, off: usize, v: u32) {
        if off + 4 <= self.len as usize {
            unsafe { core::ptr::write_volatile((self.pa + off as u64) as *mut u32, v) }
        }
    }
    fn w64(&self, off: usize, v: u64) {
        if off + 8 <= self.len as usize {
            unsafe { core::ptr::write_volatile((self.pa + off as u64) as *mut u64, v) }
        }
    }
    fn r32(&self, off: usize) -> u32 {
        unsafe { core::ptr::read_volatile((self.pa + off as u64) as *const u32) }
    }
    fn r64(&self, off: usize) -> u64 {
        unsafe { core::ptr::read_volatile((self.pa + off as u64) as *const u64) }
    }
}

// Registri (offset nel BAR0) del percorso di avvio.
const NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS: u64 = 0x82074c;
const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u64 = 0x1fa824;
const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u64 = 0x1fa828;
const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO: u64 = 0x8a1d58;
const NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI: u64 = 0x8a1d5c;
const GSP_MAILBOX0: u64 = 0x110040;
const GSP_MAILBOX1: u64 = 0x110044;
const GSP_FALCON_OS: u64 = 0x110080;
const GSP_HWCFG2: u64 = 0x1100f4;
const GSP_RISCV_CPUCTL: u64 = 0x111388;
/// Campanello della coda dei comandi (NV_PGSP_QUEUE_HEAD(0)): si scrive 0 dopo ogni messaggio.
const GSP_QUEUE_HEAD0: u64 = 0x110c00;

// Tipi NVDM dell'FSP.
const NVDM_TYPE_COT: u8 = 0x14;

// Code dei messaggi (message_queue_cpu.c, msgq_priv.h).
const QUEUE_SIZE: u64 = 0x40000;
const QUEUE_PTES: u64 = 129;
const CMDQ: usize = 0x1000;
const STATQ: usize = 0x41000;
const MSG_SIZE: usize = 0x1000;
const MSG_COUNT: u32 = 63;
const ELEM_HDR: usize = 0x30;

// RPC (rpc_global_enums.h).
const FN_GSP_SET_SYSTEM_INFO: u32 = 72;
const FN_SET_REGISTRY: u32 = 73;
const FN_SET_GUEST_SYSTEM_INFO: u32 = 1;
const FN_GET_GSP_STATIC_INFO: u32 = 65;
const FN_GSP_RM_CONTROL: u32 = 76;
const FN_GSP_RM_ALLOC: u32 = 103;
/// Seguito di un RPC più grande di un elemento della coda (rpc.c, _issueRpcAndWaitLarge).
const FN_CONTINUATION_RECORD: u32 = 71;
/// Byte di un RPC (intestazione da 0x20 compresa) in un elemento della coda:
/// GSP_MSG_QUEUE_RPC_SIZE_MAX = 16 pagine meno l'intestazione dell'elemento.
const RPC_MAX: usize = 16 * MSG_SIZE - ELEM_HDR;
const EV_GSP_INIT_DONE: u32 = 0x1001;
const EV_RC_TRIGGERED: u32 = 0x1004;
const EV_MMU_FAULT_QUEUED: u32 = 0x1005;
const FN_ECC_NOTIFIER_WRITE_ACK: u32 = 202;
const EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
const EV_OS_ERROR_LOG: u32 = 0x1006;
const EV_UCODE_LIBOS_PRINT: u32 = 0x100c;
const EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101c;
const EV_GSP_POST_NOCAT_RECORD: u32 = 0x1020;

static STARTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// GPU Ada (AD10x): GSP avviato con FWSEC e booter, MMU ver2, classi di Ampere/Ada.
static ADA: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub(super) fn ada() -> bool {
    ADA.load(core::sync::atomic::Ordering::Relaxed)
}
/// Per l'operazione di ripresa del sequencer: indirizzo degli argomenti di LibOS e
/// appVersion del bootloader.
static SEQ_BOOT: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// Identificatore a 8 caratteri di LibOS ("LOGINIT" → 0x004C4F47494E4954).
fn id8(s: &str) -> u64 {
    s.bytes().fold(0u64, |a, c| (a << 8) | c as u64)
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

/// Checksum degli elementi di coda: XOR delle parole da 64 bit, poi metà alta XOR metà bassa.
fn checksum(d: &[u8]) -> u32 {
    let mut cs = 0u64;
    for c in d.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        cs ^= u64::from_le_bytes(w);
    }
    (cs >> 32) as u32 ^ cs as u32
}

/// Messaggio verso l'FSP con risposta "comando eseguito" (codice di errore 0).
fn fsp_command(bar0: u64, nvdm_type: u8, payload: &[u8], timeout_us: u64) -> Result<(), String> {
    fsp_send(bar0, nvdm_type, payload)?;
    let p = fsp_recv(bar0, timeout_us)?;
    let w = |o: usize| le32(&p, o) as u32;
    if (w(4) >> 24) as u8 != NVDM_TYPE_FSP_RESPONSE {
        return Err(format!("risposta dell'FSP di tipo {:#x}", w(4) >> 24));
    }
    // Dopo le intestazioni: task, comando, codice di errore.
    let (cmd, err) = (w(12), w(16));
    if cmd != nvdm_type as u32 || err != 0 {
        return Err(format!("l'FSP rifiuta il comando {:#x} (risposta al comando {:#x}, codice {:#x})", nvdm_type, cmd, err));
    }
    Ok(())
}

/// Un messaggio ricevuto da GSP-RM (elementi di coda concatenati).
struct Msg {
    function: u32,
    result: u32,
    data: Vec<u8>,
    len: usize,
}

impl Msg {
    /// Parametri dell'RPC (dopo l'intestazione, all'offset 0x50 dell'elemento).
    fn params(&self) -> &[u8] {
        &self.data[0x50..self.len.max(0x50)]
    }
}

/// Code dei messaggi con GSP-RM e loro stato (message_queue_cpu.c).
struct Rpc {
    bar0: u64,
    queues: Buf,
    /// Coda dei comandi: prossima voce libera e numero di sequenza del prossimo messaggio.
    wp: u32,
    tx_seq: u32,
    /// Coda di stato: prossima voce da leggere, sequenza attesa, voci e inizio delle voci.
    rp: u32,
    rx_seq: u32,
    stat_count: u32,
    stat_entry_off: usize,
    /// Messaggi ricevuti fuori sequenza (diagnosi).
    bad_seq: u32,
    lockdown: u8,
    notes: Vec<String>,
    /// Handle interni di GSP-RM (client, subdevice), dopo il passo "info".
    internal: Option<(u32, u32)>,
}

static RPC: Mutex<Option<Rpc>> = Mutex::new(None);

/// Buffer nella RAM di sistema dell'avvio riuscito di GSP-RM (immagine, argomenti, log):
/// la GSP li usa finché è in funzione, si liberano dopo lo scaricamento (`unload`).
static BOOT_BUFS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

impl Rpc {
    fn new(bar0: u64, queues: Buf) -> Rpc {
        // Intestazione TX della coda dei comandi (msgqTxCreate con MSGQ_FLAGS_SWAP_RX).
        let hdr = [0u32, QUEUE_SIZE as u32, MSG_SIZE as u32, MSG_COUNT, 0, 1, 0x20, 0x1000];
        for (k, v) in hdr.iter().enumerate() {
            queues.w32(CMDQ + k * 4, *v);
        }
        Rpc { bar0, queues, wp: 0, tx_seq: 0, rp: 0, rx_seq: 0, stat_count: 0, stat_entry_off: 0, bad_seq: 0, lockdown: 0, notes: Vec::new(), internal: None }
    }

    /// Manda un RPC. `counted` = byte di parametri compresi nella lunghezza dell'RPC
    /// (GSP_RM_ALLOC non conta i parametri dell'oggetto, che seguono la struttura).
    fn send(&mut self, function: u32, params: &[u8], counted: usize, doorbell: bool) -> Result<(), String> {
        let rpc_len = 0x20 + counted;
        let msg_len = ELEM_HDR + rpc_len;
        let total = (ELEM_HDR + 0x20 + params.len()).max(msg_len);
        let mut m = alloc::vec![0u8; align_up(total as u64, 8) as usize];
        let elems = total.div_ceil(MSG_SIZE);
        if elems > 16 {
            return Err(String::from("RPC troppo grande"));
        }
        // Spazio libero: la GSP scrive il proprio puntatore di lettura dopo l'intestazione della coda di stato.
        let their_rp = if self.stat_count != 0 {
            crate::arch::cpu::clflush_range(self.queues.pa + STATQ as u64 + 0x20, 64);
            self.queues.r32(STATQ + 0x20)
        } else {
            0
        };
        let free = (their_rp + MSG_COUNT - self.wp - 1) % MSG_COUNT;
        if (free as usize) < elems {
            return Err(String::from("coda dei comandi piena"));
        }
        m[0x24..0x28].copy_from_slice(&self.tx_seq.to_le_bytes());
        m[0x28..0x2c].copy_from_slice(&(elems as u32).to_le_bytes());
        let hdr = [0x0300_0000u32, 0x4350_5256, rpc_len as u32, function, 0xffff_ffff, 0xffff_ffff, 0, 0];
        for (i, v) in hdr.iter().enumerate() {
            m[0x30 + i * 4..0x34 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        m[0x50..0x50 + params.len()].copy_from_slice(params);
        let cs = checksum(&m[..msg_len]);
        m[0x20..0x24].copy_from_slice(&cs.to_le_bytes());
        for i in 0..elems {
            let off = CMDQ + 0x1000 + ((self.wp as usize + i) % MSG_COUNT as usize) * MSG_SIZE;
            let chunk = &m[i * MSG_SIZE..((i + 1) * MSG_SIZE).min(m.len())];
            self.queues.put(off, chunk);
            crate::arch::cpu::clflush_range(self.queues.pa + off as u64, MSG_SIZE as u64);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.wp = (self.wp + elems as u32) % MSG_COUNT;
        self.queues.w32(CMDQ + 0x10, self.wp);
        crate::arch::cpu::clflush_range(self.queues.pa + CMDQ as u64, 64);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        self.tx_seq += 1;
        if doorbell {
            wr(self.bar0, GSP_QUEUE_HEAD0, 0);
        }
        Ok(())
    }

    /// Legge il prossimo messaggio della coda di stato, se c'è.
    fn recv(&mut self) -> Option<Result<Msg, String>> {
        let q = &self.queues;
        crate::arch::cpu::clflush_range(q.pa + STATQ as u64, 64);
        if q.r32(STATQ + 0x10) == self.rp {
            return None;
        }
        let (count, entry_off, rp) = (self.stat_count, self.stat_entry_off, self.rp);
        let slot = |k: u32| q.pa + (STATQ + entry_off) as u64 + ((rp + k) % count) as u64 * MSG_SIZE as u64;
        crate::arch::cpu::clflush_range(slot(0), MSG_SIZE as u64);
        let first = unsafe { core::slice::from_raw_parts(slot(0) as *const u8, MSG_SIZE) };
        let n = (le32(first, 0x28) as u32).clamp(1, 16);
        let mut data = Vec::with_capacity(n as usize * MSG_SIZE);
        for k in 0..n {
            crate::arch::cpu::clflush_range(slot(k), MSG_SIZE as u64);
            data.extend_from_slice(unsafe { core::slice::from_raw_parts(slot(k) as *const u8, MSG_SIZE) });
        }
        self.rp = (rp + n) % count;
        self.queues.w32(CMDQ + 0x20, self.rp);
        crate::arch::cpu::clflush_range(self.queues.pa + CMDQ as u64 + 0x20, 64);
        let len = ELEM_HDR + le32(&data, 0x38) as usize;
        if len < 0x50 || len > data.len() || checksum(&data[..len]) != 0 {
            return Some(Err(String::from("messaggio con checksum errato")));
        }
        let seq = le32(&data, 0x24) as u32;
        if seq != self.rx_seq {
            self.bad_seq += 1;
        }
        self.rx_seq = seq.wrapping_add(1);
        Some(Ok(Msg { function: le32(&data, 0x3c) as u32, result: le32(&data, 0x40) as u32, data, len }))
    }

    /// Eventi asincroni di GSP-RM: restituisce una breve descrizione (o niente).
    fn event(&mut self, m: &Msg) -> Result<Option<String>, String> {
        let params = m.params();
        Ok(match m.function {
            EV_GSP_RUN_CPU_SEQUENCER => Some(format!("sequencer({} operazioni)", run_sequencer(self.bar0, params)?)),
            EV_OS_ERROR_LOG => {
                let txt = params.get(12..12 + 256).unwrap_or(&[]);
                let end = txt.iter().position(|&c| c == 0).unwrap_or(txt.len());
                let e = format!("errore di GSP: {}", String::from_utf8_lossy(&txt[..end]));
                self.notes.push(e.clone());
                Some(e)
            }
            EV_UCODE_LIBOS_PRINT | EV_GSP_POST_NOCAT_RECORD => None,
            EV_RC_TRIGGERED => {
                let w = |o: usize| le32(params, o) as u32;
                // XID 141 (RC fast path): GSP-RM aspetta la conferma ECC_NOTIFIER_WRITE_ACK.
                if w(0x10) == 141 {
                    self.send(FN_ECC_NOTIFIER_WRITE_ACK, &[], 0, true)?;
                }
                Some(format!(
                    "RC: motore {} canale {} XID {} (fault {:#x}:{:#x} tipo {})",
                    w(0),
                    w(4),
                    w(0x10),
                    w(0x20),
                    w(0x1c),
                    w(0x24)
                ))
            }
            EV_MMU_FAULT_QUEUED => Some(String::from("MMU fault")),
            EV_GSP_LOCKDOWN_NOTICE => {
                self.lockdown = params.first().copied().unwrap_or(0);
                Some(format!("lockdown={}", self.lockdown))
            }
            f => Some(format!("evento {:#x}", f)),
        })
    }

    /// RPC sincrono: manda e aspetta la risposta con la stessa funzione.
    fn call(&mut self, function: u32, params: &[u8], counted: usize) -> Result<Msg, String> {
        self.call_if(function, params, counted, &|_| true)
    }

    /// Come `call`, ma la risposta deve soddisfare anche `ours` (le risposte della stessa
    /// funzione arrivate in ritardo a una richiesta precedente si scartano).
    fn call_if(&mut self, function: u32, params: &[u8], counted: usize, ours: &dyn Fn(&Msg) -> bool) -> Result<Msg, String> {
        // Un RPC più grande di un elemento della coda si manda a pezzi: il primo con la
        // funzione vera, gli altri come record di continuazione; la risposta torna con lo
        // stesso numero di record (come il Kernel RM per i controlli).
        let chunk = RPC_MAX - 0x20;
        let mut records = 0usize;
        if params.len() > chunk {
            if counted != params.len() {
                return Err(format!("RPC {} troppo grande con parametri non contati", function));
            }
            self.send(function, &params[..chunk], chunk, true)?;
            let mut off = chunk;
            while off < params.len() {
                let n = (params.len() - off).min(chunk);
                self.send_waiting(FN_CONTINUATION_RECORD, &params[off..off + n])?;
                off += n;
                records += 1;
            }
        } else {
            self.send(function, params, counted, true)?;
        }
        let m = self.wait_reply(function, ours)?;
        if records == 0 {
            return Ok(m);
        }
        self.recv_continuations(m, records)
    }

    /// Manda un record di continuazione, aspettando (al massimo 1 s) che GSP-RM liberi
    /// spazio nella coda dei comandi.
    fn send_waiting(&mut self, function: u32, params: &[u8]) -> Result<(), String> {
        let t0 = crate::arch::cpu::rdtsc();
        loop {
            match self.send(function, params, params.len(), true) {
                Err(e) if e == "coda dei comandi piena" && crate::arch::cpu::elapsed_us(t0) < 1_000_000 => crate::arch::cpu::delay_us(50),
                r => return r,
            }
        }
    }

    /// I record di continuazione di una risposta, attaccati ai suoi parametri.
    fn recv_continuations(&mut self, mut m: Msg, records: usize) -> Result<Msg, String> {
        let mut data = m.data[..m.len].to_vec();
        let mut got = 0;
        let t0 = crate::arch::cpu::rdtsc();
        while got < records {
            // Il tempo si controlla a ogni giro: anche un flusso continuo di eventi non deve
            // tenere fermo il ciclo principale.
            if crate::arch::cpu::elapsed_us(t0) > 10_000_000 {
                return Err(format!("RPC {}: {} record di continuazione su {} entro 10 s", m.function, got, records));
            }
            match self.recv() {
                None => crate::arch::cpu::delay_us(50),
                Some(Err(e)) => {
                    if self.notes.len() < 32 {
                        self.notes.push(e);
                    }
                }
                Some(Ok(c)) if c.function == FN_CONTINUATION_RECORD => {
                    data.extend_from_slice(c.params());
                    got += 1;
                }
                Some(Ok(c)) => {
                    if let Some(e) = self.event(&c)? {
                        if self.notes.len() < 32 {
                            self.notes.push(e);
                        }
                    }
                }
            }
        }
        m.len = data.len();
        m.data = data;
        Ok(m)
    }

    /// Aspetta la risposta all'RPC `function` che soddisfa `ours` (gli eventi che arrivano
    /// nel frattempo finiscono nelle note; le risposte della stessa funzione che non sono
    /// nostre, arrivate dopo il tempo massimo di una richiesta precedente, si scartano).
    fn wait_reply(&mut self, function: u32, ours: &dyn Fn(&Msg) -> bool) -> Result<Msg, String> {
        let t0 = crate::arch::cpu::rdtsc();
        loop {
            // Il tempo si controlla a ogni giro: anche un flusso continuo di eventi non deve
            // tenere fermo il ciclo principale.
            if crate::arch::cpu::elapsed_us(t0) > 10_000_000 {
                return Err(format!(
                    "nessuna risposta all'RPC {} entro 10 s (MAILBOX0 {:#x}, lockdown {})",
                    function,
                    rd(self.bar0, GSP_MAILBOX0),
                    self.lockdown
                ));
            }
            match self.recv() {
                None => crate::arch::cpu::delay_us(50),
                Some(Err(e)) => {
                    if self.notes.len() < 32 {
                        self.notes.push(e);
                    }
                }
                Some(Ok(m)) if m.function == function && !ours(&m) => {
                    if self.notes.len() < 32 {
                        self.notes.push(format!("risposta all'RPC {} di una richiesta precedente scartata", function));
                    }
                }
                Some(Ok(m)) if m.function == function => {
                    if m.result != 0 {
                        return Err(format!("RPC {} rifiutato da GSP-RM (rpc_result {:#x})", function, m.result));
                    }
                    return Ok(m);
                }
                Some(Ok(m)) => {
                    if let Some(e) = self.event(&m)? {
                        if self.notes.len() < 32 {
                            self.notes.push(e);
                        }
                    }
                }
            }
        }
    }

    /// GSP_RM_CONTROL: restituisce i parametri aggiornati.
    fn control(&mut self, h_client: u32, h_object: u32, cmd: u32, params: &[u8]) -> Result<Vec<u8>, String> {
        let mut p = Vec::with_capacity(0x18 + params.len());
        for v in [h_client, h_object, cmd, 0, params.len() as u32, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(params);
        // La risposta riporta client, oggetto e comando della richiesta.
        let ours = |m: &Msg| {
            let r = m.params();
            le32(r, 0) as u32 == h_client && le32(r, 4) as u32 == h_object && le32(r, 8) as u32 == cmd
        };
        let m = self.call_if(FN_GSP_RM_CONTROL, &p, p.len(), &ours)?;
        let r = m.params();
        let status = le32(r, 0x0c) as u32;
        if status != 0 {
            return Err(format!("controllo {:#x}: stato {:#x}", cmd, status));
        }
        Ok(r.get(0x18..0x18 + params.len()).ok_or("risposta del controllo troppo corta")?.to_vec())
    }

    /// GSP_RM_ALLOC di un oggetto RM con i suoi parametri.
    fn alloc(&mut self, h_client: u32, h_parent: u32, h_object: u32, class: u32, params: &[u8]) -> Result<(), String> {
        if 0x70 + params.len() > MSG_SIZE {
            return Err(String::from("parametri di allocazione troppo grandi"));
        }
        let mut p = Vec::with_capacity(0x20 + params.len());
        for v in [h_client, h_parent, h_object, class, 0, params.len() as u32, 0, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(params);
        // Come Kernel RM: la lunghezza dell'RPC comprende solo la struttura (0x20 byte).
        let m = self.call(FN_GSP_RM_ALLOC, &p, 0x20)?;
        let status = le32(m.params(), 0x10) as u32;
        if status != 0 {
            return Err(format!("allocazione della classe {:#x}: stato {:#x}", class, status));
        }
        Ok(())
    }
}

/// Tabella del registro di RM (PACKED_REGISTRY_TABLE) con valori DWORD.
fn registry_table(entries: &[(&str, u32)]) -> Vec<u8> {
    let head = 8 + 16 * entries.len();
    let mut names: Vec<u8> = Vec::new();
    let mut t = alloc::vec![0u8; head];
    for (i, (name, val)) in entries.iter().enumerate() {
        let off = (head + names.len()) as u32;
        let e = 8 + i * 16;
        t[e..e + 4].copy_from_slice(&off.to_le_bytes());
        t[e + 4] = 1; // DWORD
        t[e + 8..e + 12].copy_from_slice(&val.to_le_bytes());
        t[e + 12..e + 16].copy_from_slice(&4u32.to_le_bytes());
        names.extend_from_slice(name.as_bytes());
        names.push(0);
    }
    t.extend_from_slice(&names);
    let size = t.len() as u32;
    t[0..4].copy_from_slice(&size.to_le_bytes());
    t[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    t
}

/// Configurazione PCI della GPU che va in GspSystemInfo.
struct PciInfo {
    id: u32,
    subsys: u32,
    rev: u32,
    bar0_64: bool,
    link_cap: u32,
    flr: bool,
}

fn pci_info(pci: &Pci, d: &PciDevice) -> PciInfo {
    let cfg = |off: u16| pci.read32(d.segment, d.bus, d.dev, d.func, off);
    let pe = find_cap(pci, d, 0x10);
    PciInfo {
        id: cfg(0),
        subsys: cfg(0x2c),
        rev: cfg(0x08) & 0xff,
        bar0_64: (cfg(0x10) >> 1) & 3 == 2,
        link_cap: pe.map(|p| cfg(p + 0x0c)).unwrap_or(0),
        flr: pe.map(|p| cfg(p + 4) & (1 << 28) != 0).unwrap_or(false),
    }
}

/// GspSystemInfo (gsp_static_config.h), 0x3a0 byte.
fn system_info(d: &PciDevice, p: &PciInfo, notify_pa: u64, boost: bool, pci_mirror: u32) -> Vec<u8> {
    let mut s = alloc::vec![0u8; 0x3a0];
    let w32 = |s: &mut Vec<u8>, o: usize, v: u32| s[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |s: &mut Vec<u8>, o: usize, v: u64| s[o..o + 8].copy_from_slice(&v.to_le_bytes());
    w64(&mut s, 0x000, d.bars[0]);
    w64(&mut s, 0x008, d.bars[1]);
    w64(&mut s, 0x010, d.bars[3]);
    w64(&mut s, 0x020, ((d.segment as u64) << 32) | ((d.bus as u64) << 8) | d.dev as u64);
    w64(&mut s, 0x030, notify_pa);
    w64(&mut s, 0x048, 0x0000_7fff_ffff_f000);
    w32(&mut s, 0x050, pci_mirror);
    w32(&mut s, 0x054, 0x1000);
    w32(&mut s, 0x058, p.id);
    w32(&mut s, 0x05c, p.subsys);
    w32(&mut s, 0x060, p.rev);
    // PCIE_CONFIG_ACCESSIBLE e IS_CHIPSET_IO_COHERENT.
    w64(&mut s, 0x070, 1 | (1 << 32));
    w32(&mut s, 0x078, 0x1000); // CS_UNKNOWN_PCIE
    s[0x07d] = p.flr as u8;
    s[0x07e] = p.bar0_64 as u8;
    w32(&mut s, 0x344, 4); // OS_HYPERVISOR_UNKNOWN (0 sarebbe Xen)
    w32(&mut s, 0x384, p.link_cap);
    s[0x390] = boost as u8;
    w64(&mut s, 0x398, PAGE);
    s
}

/// Esegue un buffer del sequencer di GSP (GSP_RUN_CPU_SEQUENCER).
fn run_sequencer(bar0: u64, params: &[u8]) -> Result<usize, String> {
    let w = |i: usize| le32(params, i * 4) as u32;
    let (size, end) = (w(0) as usize, w(1) as usize);
    // I comandi devono stare nel messaggio ricevuto (le parole oltre la fine varrebbero 0).
    if size == 0 || end >= size || 10 + end > params.len() / 4 {
        return Err(String::from("sequencer: buffer non valido"));
    }
    let mut save = [0u32; 8];
    let cmd = |i: usize| w(10 + i);
    let mut i = 0;
    let mut n = 0;
    while i < end {
        let op = cmd(i);
        i += 1;
        match op {
            0 => {
                wr(bar0, cmd(i) as u64, cmd(i + 1));
                i += 2;
            }
            1 => {
                let a = cmd(i) as u64;
                wr(bar0, a, (rd(bar0, a) & !cmd(i + 1)) | cmd(i + 2));
                i += 3;
            }
            2 => {
                let (a, mask, val, t) = (cmd(i) as u64, cmd(i + 1), cmd(i + 2), cmd(i + 3));
                // Tempo 0 = 4 s (come nouveau).
                let t = if t == 0 { 4_000_000 } else { t as u64 };
                if !crate::drivers::mmio::wait_until(t, || rd(bar0, a) & mask == val) {
                    return Err(format!("sequencer: attesa su {:#x} scaduta (errore {:#x})", a, cmd(i + 4)));
                }
                i += 5;
            }
            3 => {
                crate::arch::cpu::delay_us(cmd(i) as u64);
                i += 1;
            }
            4 => {
                let idx = cmd(i + 1) as usize;
                if idx < 8 {
                    save[idx] = rd(bar0, cmd(i) as u64);
                }
                i += 2;
            }
            // Operazioni sul core del GSP (reset a metà dell'inizializzazione su Turing-Ada),
            // come r535_gsp_msg_run_cpu_sequencer di nouveau.
            5 => {
                let g = fwsec::Falcon::gsp(bar0);
                g.reset_falcon()?;
                wr(bar0, 0x110624, rd(bar0, 0x110624) | 0x80);
                wr(bar0, 0x11010c, 0);
            }
            6 => {
                if rd(bar0, 0x110100) & (1 << 6) != 0 {
                    wr(bar0, 0x110130, 2);
                } else {
                    wr(bar0, 0x110100, 2);
                }
            }
            7 => {
                if !crate::drivers::mmio::wait_until(2_000_000, || rd(bar0, 0x110100) & (1 << 4) != 0) {
                    return Err(String::from("sequencer: il core del GSP non si ferma"));
                }
            }
            8 => {
                let (libos, app_version) = *SEQ_BOOT.lock();
                let g = fwsec::Falcon::gsp(bar0);
                g.reset_riscv()?;
                wr(bar0, GSP_MAILBOX0, libos as u32);
                wr(bar0, GSP_MAILBOX1, (libos >> 32) as u32);
                // Il SEC2 ha ancora il booter: si riavvia e si aspetta il passaggio di consegne.
                if rd(bar0, 0x840100) & (1 << 6) != 0 {
                    wr(bar0, 0x840130, 2);
                } else {
                    wr(bar0, 0x840100, 2);
                }
                if !crate::drivers::mmio::wait_until(2_000_000, || rd(bar0, 0x1180f8) & (1 << 26) != 0) {
                    return Err(String::from("sequencer: ripresa del GSP senza passaggio dal SEC2"));
                }
                let m0 = rd(bar0, 0x840040);
                if m0 != 0 {
                    return Err(format!("sequencer: ripresa, errore del SEC2 {:#x}", m0));
                }
                wr(bar0, GSP_FALCON_OS, app_version);
                if rd(bar0, GSP_RISCV_CPUCTL) & (1 << 7) == 0 {
                    return Err(String::from("sequencer: dopo la ripresa il RISC-V del GSP non è attivo"));
                }
            }
            _ => return Err(format!("sequencer: operazione {} non supportata", op)),
        }
        n += 1;
    }
    Ok(n)
}

/// GSP-RM avviato (passo "gsp" riuscito).
pub(super) fn booted() -> bool {
    RPC.lock().is_some()
}

/// La GPU è un'Ada (dopo il primo tentativo del passo gsp).
pub(super) fn is_ada() -> bool {
    ADA.load(core::sync::atomic::Ordering::Relaxed)
}

/// Funzione RPC UNLOADING_GUEST_DRIVER (rpc_global_enums.h).
const RPC_UNLOADING_GUEST_DRIVER: u32 = 47;

/// Scaricamento ordinato di GSP-RM su Ada, come nouveau (tu102_gsp_fini) e il Kernel RM prima
/// di un reset: UNLOADING_GUEST_DRIVER (se GSP-RM è in funzione), attesa della GSP ferma
/// (MAILBOX0 = 0x80000000), reset del falcon GSP, FWSEC-SB, booter_unload sul SEC2 (toglie
/// WPR2). Dopo, i passi gsp, info e calcolo rifanno l'avvio senza riavviare il PC. Il canale
/// di calcolo e i modelli sulla GPU vanno tolti prima (`nvidia::reset_gpu`).
pub(super) fn unload() -> Result<String, String> {
    let caps = CAPTURE.lock().clone();
    let c = caps.first().ok_or("nessuna GPU NVIDIA")?;
    let bar0 = c.dev.bars[0];
    if (rd(bar0, NV_PMC_BOOT_42) >> 24) & 0x3f != 0x19 {
        return Err(String::from("scaricamento di GSP-RM solo su Ada (su Blackwell la GSP la avvia l'FSP)"));
    }
    let mut notes: Vec<String> = Vec::new();
    let t0 = crate::arch::cpu::rdtsc();
    let mut queues = None;
    let taken = RPC.lock().take();
    if let Some(mut rpc) = taken {
        // bInPMTransition = 0, bGc6Entering = 0, newLevel = GPU_STATE_FLAGS_FAST_UNLOAD
        // (bit 6): come il Kernel RM prima di un reset (gpu.c, "skips rmDestruct in GSP").
        // Con newLevel 0 GSP-RM distrugge tutti gli oggetti e non risponde entro 10 s.
        let mut p = [0u8; 8];
        p[4..8].copy_from_slice(&(1u32 << 6).to_le_bytes());
        match rpc.call(RPC_UNLOADING_GUEST_DRIVER, &p, 8) {
            Ok(m) => notes.push(format!("UNLOADING_GUEST_DRIVER: risposta {:#x}", m.result)),
            Err(e) => notes.push(format!("UNLOADING_GUEST_DRIVER: {}", e)),
        }
        let halted = crate::drivers::mmio::wait_until(2_000_000, || rd(bar0, GSP_MAILBOX0) == 0x8000_0000);
        notes.push(format!("GSP {} (MAILBOX0 {:#x})", if halted { "ferma" } else { "non ferma entro 2 s" }, rd(bar0, GSP_MAILBOX0)));
        // Le code si liberano solo dopo il reset del falcon (FWSEC-SB): una GSP ancora in
        // funzione ci scriverebbe dentro. Se qualcosa va storto restano (memoria persa).
        queues = Some((rpc.queues.pa, rpc.queues.len));
    }
    notes.push(fwsec::run_sb(bar0, &fwsec::fwsec_from_prom(bar0)?)?);
    if let Some((pa, len)) = queues {
        crate::phys::free(pa, len);
    }
    // La pagina dei sensori la scriveva il GSP-RM di prima: quello nuovo ne avrà una sua.
    potenza::forget_sensors();
    // La GSP è ferma (falcon reimpostato da FWSEC-SB): i buffer del suo avvio si liberano.
    let bufs = core::mem::take(&mut *BOOT_BUFS.lock());
    let freed: u64 = bufs.iter().map(|b| b.1).sum();
    for (pa, len) in bufs {
        crate::phys::free(pa, len);
    }
    if freed > 0 {
        notes.push(format!("{} MiB di buffer dell'avvio liberati", freed >> 20));
    }
    if rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) & 0xffff_fff0 != 0 {
        let (u, _) = fwsec::booter_from_file(bar0, mem_file(FW_BOOTER_UNLOAD)?)?;
        let r = fwsec::run_booter_unload(bar0, &u);
        crate::phys::free(u.buf.pa, u.buf.len);
        notes.push(r?);
    } else {
        notes.push(String::from("WPR2 già spenta"));
    }
    STARTED.store(false, core::sync::atomic::Ordering::SeqCst);
    FRTS_DONE.store(false, core::sync::atomic::Ordering::SeqCst);
    canale::forget();
    Ok(format!("GSP-RM scaricato in {} ms: {}", crate::arch::cpu::elapsed_us(t0) / 1000, notes.join("; ")))
}

/// Passo "gsp": avvio di GSP-RM fino a INIT_DONE.
pub(super) fn boot() -> Result<String, String> {
    // Già fatto (per esempio dall'avvio automatico): i passi si possono richiedere di nuovo.
    if RPC.lock().is_some() {
        return Ok(String::from("GSP-RM già avviato"));
    }
    if STARTED.load(core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("avvio del GSP già tentato: dopo un tentativo serve un riavvio del PC"));
    }
    let caps = CAPTURE.lock().clone();
    let c = caps.first().ok_or("nessuna GPU NVIDIA")?;
    let d = c.dev;
    let bar0 = d.bars[0];
    let arch = (rd(bar0, NV_PMC_BOOT_42) >> 24) & 0x3f;
    // Blackwell GB20x: il GSP lo avvia l'FSP (messaggio COT). Ada AD10x: FWSEC-FRTS dal
    // VBIOS sul falcon GSP, poi il booter sul falcon SEC2 (nvidia_fwsec.rs).
    let fsp = arch == 0x1b;
    ADA.store(arch == 0x19, core::sync::atomic::Ordering::Relaxed);
    if !fsp && arch != 0x19 {
        return Err(format!("architettura {:#x}: per ora Blackwell GB20x e Ada AD10x", arch));
    }
    if fsp && rd(bar0, NV_THERM_I2CS_SCRATCH) != 0xff {
        return Err(String::from("l'FSP non ha completato l'avvio"));
    }
    if rd(bar0, NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS) & 1 == 0 {
        return Err(String::from("GPU con fusibile di debug: servono firmware di debug"));
    }
    // WPR2 deve essere giù; su Ada può averla già creata il passo "frts" (controllata dopo).
    let wpr2_up = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) & 0xffff_fff0 != 0;
    if wpr2_up && (fsp || !FRTS_DONE.load(core::sync::atomic::Ordering::SeqCst)) {
        return Err(String::from("zona WPR2 già attiva: serve un riavvio (reset della GPU)"));
    }
    let pinfo = {
        let g = PCI.lock();
        let pci = g.as_ref().ok_or("accesso PCI non disponibile")?;
        pci.enable_dma(&d);
        pci_info(pci, &d)
    };

    // Firmware: FMC (Blackwell) o booter (Ada).
    let fmc_parts = if fsp {
        let fmc = mem_file(FW_FMC)?;
        let fsecs = elf_sections(fmc)?;
        let parts = (
            elf_section(&fsecs, "hash")?,
            elf_section(&fsecs, "signature")?,
            elf_section(&fsecs, "publickey")?,
            elf_section(&fsecs, "image")?,
        );
        if parts.0.len() != 48 || parts.1.len() != 96 || parts.2.len() != 97 {
            return Err(String::from("FMC: hash, firma o chiave di dimensione inattesa"));
        }
        Some(parts)
    } else {
        None
    };
    let booter = if fsp { None } else { Some(fwsec::booter_from_file(bar0, mem_file(FW_BOOTER_LOAD)?)?) };
    let gsp = mem_file(FW_GSP)?;
    let gsecs = elf_sections(gsp)?;
    let fwimage = elf_section(&gsecs, ".fwimage")?;
    // Controlli finiti (chip, FSP, firmware): da qui si tocca la GPU, e un secondo tentativo
    // richiede un riavvio del PC.
    if STARTED.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("avvio del GSP già tentato: dopo un tentativo serve un riavvio del PC"));
    }
    let gsig = elf_section(&gsecs, if fsp { ".fwsignature_gb20x" } else { ".fwsignature_ad10x" })?;
    let bl = mem_file(FW_BOOTLOADER)?;
    let (desc, data_off, data_size) = (le32(bl, 12) as usize, le32(bl, 16) as usize, le32(bl, 20) as usize);
    let bl_image = bl.get(data_off..data_off + data_size).ok_or("bootloader troncato")?;
    let app_version = le32(bl, desc + 0x1c) as u32;
    let (manifest_off, mon_data_off, mon_code_off) = (le32(bl, desc + 0x20), le32(bl, desc + 0x28), le32(bl, desc + 0x30));

    // Buffer di flush della memoria di sistema per l'hub della GPU.
    let flush = Buf::new(PAGE)?;
    if fsp {
        wr(bar0, NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI, ((flush.pa >> 32) as u32) & 0xfffff);
        wr(bar0, NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO, flush.pa as u32);
    } else {
        // NV_PFB_NISO_FLUSH_SYSMEM_ADDR_HI (bit 40 in su), poi NV_PFB_NISO_FLUSH_SYSMEM_ADDR (>> 8).
        wr(bar0, 0x100c40, ((flush.pa >> 40) & 0x7f) as u32);
        wr(bar0, 0x100c10, (flush.pa >> 8) as u32);
    }

    // Bootloader (solo l'immagine, senza intestazioni).
    let boot_bin = Buf::new(data_size as u64)?;
    boot_bin.put(0, bl_image);

    // ELF di GSP-RM con le tabelle radix3: L0 → L1 → L2 → pagine dei dati.
    let n3 = (fwimage.len() as u64).div_ceil(PAGE);
    let n2 = (n3 - 1) / 512 + 1;
    let n1 = (n2 - 1) / 512 + 1;
    if n1 != 1 {
        return Err(String::from("ELF di GSP-RM troppo grande per radix3"));
    }
    let radix = Buf::new((1 + n1 + n2 + n3) * PAGE)?;
    let page_pa = |i: u64| radix.pa + i * PAGE;
    for i in 0..n1 {
        radix.w64((i * 8) as usize, page_pa(1 + i));
    }
    for i in 0..n2 {
        radix.w64((PAGE + i * 8) as usize, page_pa(1 + n1 + i));
    }
    for i in 0..n3 {
        radix.w64(((1 + n1) * PAGE + i * 8) as usize, page_pa(1 + n1 + n2 + i));
    }
    radix.put(((1 + n1 + n2) * PAGE) as usize, fwimage);

    let sig = Buf::new(PAGE)?;
    sig.put(0, gsig);
    let crash = Buf::new(PAGE)?;

    // Dimensioni della VRAM e dell'heap di GSP-RM (_kgspCalculateFwHeapSize).
    let fb_mb = rd(bar0, NV_USABLE_FB_SIZE_IN_MB) as u64;
    let fb_gb = (fb_mb << 20).div_ceil(1 << 30);
    let layout = fwsec::fb_layout(bar0, fwimage.len() as u64, data_size as u64);
    let heap = if fsp {
        ((22u64 << 20) + (14 << 20) + align_up((96 << 10) * fb_gb, 1 << 20) + align_up((48 << 10) * 2048, 1 << 20)).clamp(88 << 20, 280 << 20)
    } else {
        layout.heap_size
    };
    if !fsp {
        if layout.fb_size - layout.non_wpr_heap_offset > 256 << 20 {
            return Err(String::from("lo scrubber servirebbe (zona GSP oltre 256 MiB): non ancora fatto"));
        }
        if wpr2_up && (rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO) >> 4) as u64 != layout.frts_offset >> 12 {
            return Err(String::from("WPR2 attiva ma non dove la vuole il layout: serve un riavvio"));
        }
    }

    // GspFwWprMeta: la CPU dà le dimensioni, gli offset li decide l'ACR.
    let meta = Buf::new(PAGE)?;
    meta.w64(0x00, 0xdc3a_ae21_371a_60b3);
    meta.w64(0x08, 1);
    meta.w64(0x10, radix.pa);
    meta.w64(0x18, fwimage.len() as u64);
    meta.w64(0x20, boot_bin.pa);
    meta.w64(0x28, data_size as u64);
    meta.w64(0x30, mon_code_off);
    meta.w64(0x38, mon_data_off);
    meta.w64(0x40, manifest_off);
    meta.w64(0x48, sig.pa);
    meta.w64(0x50, PAGE);
    if fsp {
        meta.w64(0x68, 0x22_0000);
        meta.w64(0x80, heap);
        meta.w64(0xa0, 0x10_0000);
        meta.w64(0xc0, 0x2_0000);
        meta.w64(0xe0, crash.pa);
        meta.w32(0xe8, PAGE as u32);
        meta.w32(0xf4, 0x182_0000);
    } else {
        // Ada: gli offset li calcola la CPU (kgspCalculateFbLayout_TU102).
        let l = &layout;
        for (o, v) in [
            (0x58, l.non_wpr_heap_offset),
            (0x60, l.non_wpr_heap_offset),
            (0x68, 0x10_0000),
            (0x70, l.wpr_start),
            (0x78, l.heap_offset),
            (0x80, l.heap_size),
            (0x88, l.gsp_fw_offset),
            (0x90, l.boot_bin_offset),
            (0x98, l.frts_offset),
            (0xa0, 0x10_0000),
            (0xa8, l.wpr_end),
            (0xb0, l.fb_size),
            (0xb8, l.vga_ws_offset),
            (0xc0, l.fb_size - l.vga_ws_offset),
        ] {
            meta.w64(o, v);
        }
        meta.w8(0xf1, 1); // GSP_FW_FLAGS_CLOCK_BOOST
    }

    // Registri di LibOS (log e argomenti di RM).
    let logs_names = ["LOGINIT", "LOGINTR", "LOGRM", "LOGMNOC", "LOGKRNL"];
    let mut logs = Vec::new();
    for _ in 0..logs_names.len() {
        let b = Buf::new(0x10000)?;
        for p in 0..16u64 {
            b.w64(8 + p as usize * 8, b.pa + p * PAGE);
        }
        logs.push(b);
    }
    let rmargs = Buf::new(PAGE)?;
    let queues = Buf::new((QUEUE_PTES) * PAGE)?;
    for i in 0..QUEUE_PTES {
        queues.w64(i as usize * 8, queues.pa + i * PAGE);
    }
    rmargs.w64(0x00, queues.pa);
    rmargs.w32(0x08, QUEUE_PTES as u32);
    rmargs.w64(0x10, CMDQ as u64);
    rmargs.w64(0x18, STATQ as u64);
    rmargs.w8(0x30, 1); // bDmemStack
    let libos = Buf::new(PAGE)?;
    for (i, (name, b)) in logs_names.iter().zip(&logs).enumerate() {
        libos.w64(i * 32, id8(name));
        libos.w64(i * 32 + 8, b.pa);
        libos.w64(i * 32 + 16, 0x10000);
        libos.w8(i * 32 + 24, 1); // contiguo
        libos.w8(i * 32 + 25, 1); // memoria di sistema
    }
    let i = logs_names.len() * 32;
    libos.w64(i, id8("RMARGS"));
    libos.w64(i + 8, rmargs.pa);
    libos.w64(i + 16, PAGE);
    libos.w8(i + 24, 1);
    libos.w8(i + 25, 1);

    // Coda dei comandi: intestazione e i due RPC iniziali (letti dalla GSP all'avvio).
    let notify = Buf::new(PAGE)?;
    let mut rpc = Rpc::new(bar0, queues);

    // FSP: capacità (clock boost) come il driver; poi parametri di GSP-FMC.
    let boost = fsp && fsp_command(bar0, NVDM_TYPE_CAPS_QUERY, &[NVDM_TYPE_CLOCK_BOOST], 2_000_000).is_ok();
    // Specchio dello spazio PCI nel BAR0: 0x92000 su Blackwell, 0x88000 (NV_PCFG) su Ada.
    let sysinfo = system_info(&d, &pinfo, notify.pa, boost, if fsp { 0x92000 } else { 0x88000 });
    rpc.send(FN_GSP_SET_SYSTEM_INFO, &sysinfo, sysinfo.len(), false)?;
    let reg = registry_table(&[("RMSecBusResetEnable", 1), ("RMForcePcieConfigSave", 1)]);
    rpc.send(FN_SET_REGISTRY, &reg, reg.len(), false)?;

    let diag = |rpc: &Rpc, what: &str| -> String {
        let puts: Vec<String> = logs.iter().map(|b| format!("{:#x}", b.r64(0))).collect();
        let s2: Vec<String> = (0..4).map(|i| format!("{:#x}", rd(bar0, NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2 + i * 4))).collect();
        format!(
            "{}: MAILBOX0 {:#x} MAILBOX1 {:#x} HWCFG2 {:#x} CPUCTL {:#x} WPR2 {:#x}-{:#x}, FSP scratch {}, log (put) {}, CrashCat {:#x} {:#x}, coda di stato {:#x}/{:#x}/{:#x}",
            what,
            rd(bar0, GSP_MAILBOX0),
            rd(bar0, GSP_MAILBOX1),
            rd(bar0, GSP_HWCFG2),
            rd(bar0, GSP_RISCV_CPUCTL),
            rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
            s2.join(" "),
            puts.join(" "),
            crash.r32(0),
            crash.r32(4),
            rpc.queues.r32(STATQ),
            rpc.queues.r32(STATQ + 4),
            rpc.queues.r32(STATQ + 0x10)
        )
    };

    *SEQ_BOOT.lock() = (libos.pa, app_version);
    let t0 = crate::arch::cpu::rdtsc();
    let t_cot;
    let mut boot_note = String::new();
    if let Some((f_hash, f_sig, f_pkey, f_image)) = fmc_parts {
        let fmc_args = Buf::new(PAGE)?;
        fmc_args.w32(0x08, 1); // WprMeta in memoria coerente
        fmc_args.w32(0x0c, 0x100);
        fmc_args.w64(0x10, meta.pa);
        fmc_args.w8(0x24, 1); // bIsGspRmBoot
        fmc_args.w32(0x28, 2); // argomenti di LibOS: memoria non coerente
        fmc_args.w64(0x30, libos.pa);
        let fmc_img = Buf::new(f_image.len() as u64)?;
        fmc_img.put(0, f_image);

        // Payload COT (NVDM_PAYLOAD_COT, 860 byte, versione 2).
        let mut cot = alloc::vec![0u8; 860];
        cot[0..2].copy_from_slice(&2u16.to_le_bytes());
        cot[2..4].copy_from_slice(&860u16.to_le_bytes());
        cot[0x04..0x0c].copy_from_slice(&fmc_img.pa.to_le_bytes());
        cot[0x18..0x20].copy_from_slice(&0x1c0_0000u64.to_le_bytes());
        cot[0x20..0x24].copy_from_slice(&0x10_0000u32.to_le_bytes());
        cot[0x24..0x54].copy_from_slice(f_hash);
        cot[0x54..0x54 + 97].copy_from_slice(f_pkey);
        cot[0x1d4..0x1d4 + 96].copy_from_slice(f_sig);
        cot[0x354..0x35c].copy_from_slice(&fmc_args.pa.to_le_bytes());

        if boost {
            fsp_command(bar0, NVDM_TYPE_CLOCK_BOOST, &[1], 2_000_000).map_err(|e| format!("clock boost: {}", e))?;
        }
        // Tutto in RAM prima che l'FSP e la GSP leggano (anche senza snoop).
        crate::arch::cpu::wbinvd();
        fsp_command(bar0, NVDM_TYPE_COT, &cot, 10_000_000).map_err(|e| format!("COT: {}", e))?;
        t_cot = crate::arch::cpu::elapsed_us(t0) / 1000;

        // La GSP diventa raggiungibile (target mask), poi esce dal lockdown o segnala un errore.
        let unlocked = || {
            let v = rd(bar0, GSP_HWCFG2);
            v != 0 && (v & 0xffff_ff00) != 0xbadf_4100
        };
        if !crate::drivers::mmio::wait_until(15_000_000, unlocked) {
            return Err(diag(&rpc, "COT accettato ma la GSP resta bloccata (target mask)"));
        }
        let released = || rd(bar0, GSP_HWCFG2) & (1 << 13) == 0 || rd(bar0, GSP_MAILBOX0) != 0;
        if !crate::drivers::mmio::wait_until(15_000_000, released) {
            return Err(diag(&rpc, "GSP-FMC non esce dal lockdown"));
        }
        if rd(bar0, GSP_MAILBOX0) != 0 {
            return Err(diag(&rpc, "GSP-FMC segnala un errore"));
        }
    } else {
        let (booter, bnote) = booter.as_ref().ok_or("booter non preparato")?;
        let res = fwsec::boot_falcons(bar0, layout.frts_offset, !wpr2_up, booter, meta.pa, libos.pa);
        FRTS_DONE.store(true, core::sync::atomic::Ordering::SeqCst);
        boot_note = format!("{}; {}", bnote, res.map_err(|e| diag(&rpc, &e))?);
        t_cot = crate::arch::cpu::elapsed_us(t0) / 1000;
    }
    wr(bar0, GSP_FALCON_OS, app_version);
    if rd(bar0, GSP_RISCV_CPUCTL) & (1 << 7) == 0 {
        return Err(diag(&rpc, "RISC-V della GSP non attivo"));
    }

    // Aggancio della coda di stato: la GSP ne scrive l'intestazione.
    let linked = || {
        crate::arch::cpu::clflush_range(rpc.queues.pa + STATQ as u64, 64);
        let h = |k: usize| rpc.queues.r32(STATQ + k * 4);
        h(0) == 0 && h(1) == QUEUE_SIZE as u32 && h(2) == MSG_SIZE as u32 && h(6) >= 0x20 && h(7) >= 0x20 && h(7) < h(1)
            && h(3) == (h(1) - h(7)) / h(2)
            && h(3) > 0
    };
    if !crate::drivers::mmio::wait_until(15_000_000, linked) {
        return Err(diag(&rpc, "la GSP non prepara la coda di stato"));
    }
    rpc.stat_count = rpc.queues.r32(STATQ + 0x0c);
    rpc.stat_entry_off = rpc.queues.r32(STATQ + 0x1c) as usize;
    rpc.rp = 0;
    rpc.queues.w32(CMDQ + 0x20, 0);

    // Messaggi fino a INIT_DONE.
    let mut seen: Vec<String> = Vec::new();
    let t1 = crate::arch::cpu::rdtsc();
    loop {
        if crate::arch::cpu::elapsed_us(t1) > 30_000_000 {
            let what = format!("INIT_DONE non arrivato entro 30 s (messaggi: {}; {})", seen.join(" "), rpc.notes.join("; "));
            return Err(diag(&rpc, &what));
        }
        let m = match rpc.recv() {
            None => {
                crate::arch::cpu::delay_us(1000);
                continue;
            }
            Some(Err(e)) => {
                rpc.notes.push(e);
                continue;
            }
            Some(Ok(m)) => m,
        };
        if m.function != EV_GSP_INIT_DONE {
            match rpc.event(&m) {
                Ok(Some(e)) => seen.push(e),
                Ok(None) => {}
                Err(e) => return Err(diag(&rpc, &e)),
            }
            continue;
        }
        if m.result != 0 {
            return Err(diag(&rpc, &format!("INIT_DONE con errore {:#x}", m.result)));
        }
        let lo = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO) as u64;
        let hi = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) as u64;
        let msg = format!(
            "GSP-RM avviato (INIT_DONE) in {} ms ({} ms per {}); WPR2 {:#x}-{:#x}; heap {} MiB; messaggi prima: {}{}{}",
            crate::arch::cpu::elapsed_us(t0) / 1000,
            t_cot,
            if fsp { "il COT" } else { "FWSEC e booter" },
            (lo >> 4) << 12,
            ((hi >> 4) << 12) + 0xfff,
            heap >> 20,
            if seen.is_empty() { String::from("nessuno") } else { seen.join(" ") },
            if rpc.notes.is_empty() { String::new() } else { format!("; {}", rpc.notes.join("; ")) },
            if boot_note.is_empty() { String::new() } else { format!("; {}", boot_note) }
        );
        rpc.notes.clear();
        *RPC.lock() = Some(rpc);
        // (Non la pagina di flush: il registro dell'hub la indica anche dopo lo scaricamento.)
        let mut keep = alloc::vec![boot_bin.pa, radix.pa, sig.pa, crash.pa, meta.pa, rmargs.pa, libos.pa, notify.pa];
        let mut lens = alloc::vec![boot_bin.len, radix.len, sig.len, crash.len, meta.len, rmargs.len, libos.len, notify.len];
        for b in &logs {
            keep.push(b.pa);
            lens.push(b.len);
        }
        BOOT_BUFS.lock().extend(keep.into_iter().zip(lens));
        return Ok(msg);
    }
}

fn cstr(d: &[u8]) -> String {
    let end = d.iter().position(|&c| c == 0).unwrap_or(d.len());
    String::from_utf8_lossy(&d[..end]).into_owned()
}

// Handle dei nostri oggetti RM (client nella forma dei client utente, oggetti
// nell'intervallo del generatore di Kernel RM).
const H_CLIENT: u32 = 0xc1d0_0001;
const H_DEVICE: u32 = 0xcaf0_0001;
const H_SUBDEVICE: u32 = 0xcaf0_0002;

/// Passo "info": dialogo con GSP-RM dopo INIT_DONE, come Kernel RM (kgspInitRm e
/// gpuStatePreInit): versione del client, informazioni statiche, oggetti RM
/// nostri (client, device, subdevice) e alcuni controlli.
pub(super) fn info() -> Result<String, String> {
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima il passo gsp)")?;
    if rpc.internal.is_some() {
        return Ok(String::from("informazioni e oggetti RM già pronti"));
    }
    let mut out: Vec<String> = Vec::new();

    // SET_GUEST_SYSTEM_INFO: versione VGX 0x29.0x0C e nome del driver.
    let mut gi = alloc::vec![0u8; 0x318];
    for (o, v) in [(0usize, 0x29u32), (4, 0x0c), (8, 0x100), (0xc, 0x100), (0x10, 0x100)] {
        gi[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (o, t) in [(0x18usize, "570.144"), (0x118, "rel/gpu_drv/r570/r570_00-407"), (0x218, "all.llm")] {
        gi[o..o + t.len()].copy_from_slice(t.as_bytes());
    }
    rpc.call(FN_SET_GUEST_SYSTEM_INFO, &gi, gi.len()).map_err(|e| format!("SET_GUEST_SYSTEM_INFO: {}", e))?;

    // Informazioni statiche (GspStaticConfigInfo, 0x678 byte).
    let zero = alloc::vec![0u8; 0x678];
    let m = rpc.call(FN_GET_GSP_STATIC_INFO, &zero, zero.len()).map_err(|e| format!("GET_GSP_STATIC_INFO: {}", e))?;
    let si = m.params().to_vec();
    if si.len() < 0x678 {
        return Err(format!("informazioni statiche troppo corte ({} byte)", si.len()));
    }
    let name = cstr(&si[0x4ec..0x52c]);
    let fb = le64(&si, 0x4c8);
    mem::VRAM_TOTAL.store(fb, core::sync::atomic::Ordering::Relaxed);
    let (hic, hid, his) = (le32(&si, 0x640) as u32, le32(&si, 0x644) as u32, le32(&si, 0x648) as u32);
    let uuid: String = si[0x24..0x34].iter().map(|b| format!("{:02x}", b)).collect();
    let nreg = (le32(&si, 0x158) as usize).min(16);
    let regions: Vec<String> = (0..nreg)
        .map(|i| {
            let r = 0x160 + i * 0x30;
            let (base, limit, reserved) = (le64(&si, r), le64(&si, r + 8), le64(&si, r + 0x10));
            format!("{:#x}-{:#x}{}", base, limit, if reserved != 0 { " (riservata)" } else { "" })
        })
        .collect();
    // Allocatore della VRAM sulla regione utilizzabile più grande.
    if let Some((base, end)) = (0..nreg)
        .map(|i| 0x160 + i * 0x30)
        .filter(|&r| le64(&si, r + 0x10) == 0 && le64(&si, r + 8) > le64(&si, r))
        .map(|r| (le64(&si, r), le64(&si, r + 8) + 1))
        .max_by_key(|(b, e)| e - b)
    {
        mem::init_vram(base, end);
    }
    out.push(format!(
        "{}{}; VRAM {} MiB; regioni: {}; UUID GPU-{}-{}-{}-{}-{}; handle interni {:#x}/{:#x}/{:#x}; WPR: heap non-WPR {:#x}, FRTS {:#x}",
        name,
        if si[0x5f4] != 0 { " (portatile)" } else { "" },
        fb >> 20,
        regions.join(", "),
        &uuid[0..8],
        &uuid[8..12],
        &uuid[12..16],
        &uuid[16..20],
        &uuid[20..32],
        hic,
        hid,
        his,
        le64(&si, 0x668),
        le64(&si, 0x670)
    ));

    // Primo controllo di Kernel RM: informazioni sul chip, con gli handle interni.
    match rpc.control(hic, his, 0x2080_0a36, &[0u8; 0x58]) {
        Ok(c) => out.push(format!("chip: PCI {:#x}, regione usermode {:#x}", le32(&c, 0x0c), le32(&c, 0x18 + 4 * 4))),
        Err(e) => out.push(format!("CHIP_INFO: {}", e)),
    }

    // Oggetti nostri: client, device, subdevice.
    let mut root = alloc::vec![0u8; 0x78];
    root[0..4].copy_from_slice(&H_CLIENT.to_le_bytes());
    root[4..8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    rpc.alloc(H_CLIENT, 0, 0, 0x0, &root).map_err(|e| format!("client: {}", e))?;
    let mut dev = alloc::vec![0u8; 0x38];
    dev[4..8].copy_from_slice(&H_CLIENT.to_le_bytes());
    rpc.alloc(H_CLIENT, H_CLIENT, H_DEVICE, 0x80, &dev).map_err(|e| format!("device: {}", e))?;
    rpc.alloc(H_CLIENT, H_DEVICE, H_SUBDEVICE, 0x2080, &[0u8; 4]).map_err(|e| format!("subdevice: {}", e))?;
    out.push(String::from("oggetti RM: client, device e subdevice creati"));
    // Da qui il passo è fatto (una seconda chiamata risponde "già pronti").
    rpc.internal = Some((hic, his));

    match rpc.control(H_CLIENT, H_SUBDEVICE, 0x2080_3601, &[0u8; 0x48]) {
        Ok(c) => out.push(format!("firmware GSP-RM {}", cstr(&c[6..0x46]))),
        Err(e) => out.push(format!("GSP_GET_FEATURES: {}", e)),
    }
    let mut bios = alloc::vec![0u8; 0x7c];
    bios[0..4].copy_from_slice(&2u32.to_le_bytes());
    bios[4..8].copy_from_slice(&0u32.to_le_bytes());
    bios[12..16].copy_from_slice(&1u32.to_le_bytes());
    match rpc.control(H_CLIENT, H_SUBDEVICE, 0x2080_0810, &bios) {
        Ok(c) => {
            let (rev, oem) = (le32(&c, 8) as u32, le32(&c, 16) as u32);
            out.push(format!(
                "VBIOS {:02X}.{:02X}.{:02X}.{:02X}.{:02X}",
                rev >> 24,
                (rev >> 16) & 0xff,
                (rev >> 8) & 0xff,
                rev & 0xff,
                oem & 0xff
            ));
        }
        Err(e) => out.push(format!("BIOS_GET_INFO: {}", e)),
    }
    match rpc.control(H_CLIENT, H_SUBDEVICE, 0x2080_2068, &[0u8; 4]) {
        Ok(c) => {
            let p = le32(&c, 0) as u32;
            out.push(if p == 0 { String::from("P-state non definito") } else { format!("P-state P{}", p.trailing_zeros()) });
        }
        Err(e) => out.push(format!("PSTATE: {}", e)),
    }

    // Unità di calcolo: informazioni statiche di GR e maschere dei GPC/TPC.
    let gr = rpc.control(hic, his, 0x2080_0a2a, &alloc::vec![0u8; 0xe80]);
    let fs = rpc.control(hic, his, 0x2080_0a26, &alloc::vec![0u8; 0x940]);
    match (&gr, &fs) {
        (Ok(gr), Ok(fs)) => {
            let gi = |i: usize| le32(gr, 8 * i + 4) as u32;
            let gpc_mask = le32(fs, 0) as u32;
            // tpcCount (dopo gpcMask e tpcMask[12]) è indicizzato per GPC logico: i primi
            // `GPC attivi` valori (con la maschera fisica si perdeva un GPC: 116 SM sulla 4090).
            let tpcs: u32 = (0..gpc_mask.count_ones() as usize).map(|g| le32(fs, 0x34 + 4 * g) as u32).sum();
            let sm_per_tpc = gi(0x20).max(1);
            out.push(format!(
                "GR: SM versione {:#x}, {} GPC attivi (di {}), {} TPC, {} SM, {} core, {} tensor core, {} warp per SM",
                gi(0x0c),
                gpc_mask.count_ones(),
                gi(0x14),
                tpcs,
                tpcs * sm_per_tpc,
                gi(0x1d),
                gi(0x23),
                gi(0x0d)
            ));
        }
        _ => out.push(format!(
            "GR: {} / {}",
            gr.as_ref().err().cloned().unwrap_or_default(),
            fs.as_ref().err().cloned().unwrap_or_default()
        )),
    }
    // Memoria: cache L2 e partizioni (MEMSYS_GET_STATIC_CONFIG).
    if let Ok(c) = rpc.control(hic, his, 0x2080_0a1c, &[0u8; 0x28]) {
        out.push(format!("L2 {} MiB, {} LTC da {} slice", le64(&c, 8) >> 20, le32(&c, 0x20), le32(&c, 0x24)));
    }
    if let Ok(c) = rpc.control(hic, his, 0x2080_0aeb, &[0u8; 8]) {
        out.push(format!("heap libero di GSP-RM {} MiB", le64(&c, 0) >> 20));
    }
    if rpc.bad_seq != 0 {
        out.push(format!("{} messaggi fuori sequenza", rpc.bad_seq));
    }
    if !rpc.notes.is_empty() {
        out.push(format!("eventi: {}", rpc.notes.join(" ")));
        rpc.notes.clear();
    }
    Ok(out.join("; "))
}
