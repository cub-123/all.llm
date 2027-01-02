//! Driver per le GPU NVIDIA (da Turing in poi), a tappe.
//!
//! Dalle GPU Turing il controllo della scheda passa dal processore GSP (un
//! RISC-V nella GPU) che esegue il firmware "GSP-RM" di NVIDIA: il driver lo
//! avvia (con i microcodici FWSEC del VBIOS e i firmware di linux-firmware) e
//! poi gli parla con messaggi. Le tappe seguono quelle del driver AMD.
//!
//! Tappa 1: esplorazione. Prima di ExitBootServices si prendono dal
//! firmware il VBIOS e le dimensioni dei BAR; dopo si porta la scheda in D0,
//! si attiva la decodifica della memoria, si leggono i registri di
//! identificazione, la VRAM e lo stato dell'avvio fatto dalla scheda stessa
//! (GFW), e si analizza il VBIOS (immagini e tabella BIT).
//!
//! Tappa 2 (in corso): canale dei messaggi con l'FSP (Hopper e Blackwell), poi
//! il messaggio "COT" che gli fa avviare il GSP.

use crate::pci::{Pci, PciDevice};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::read_volatile;
use spin::Mutex;

/// Dati presi dal firmware prima di ExitBootServices.
#[derive(Clone)]
pub struct Capture {
    pub dev: PciDevice,
    pub rom: Vec<u8>,
    pub bar_len: [u64; 6],
}

#[path = "nvidia_gsp.rs"]
mod gsp;

pub use gsp::llm::NvModel;
pub use gsp::llm::MIN_FIRST as NV_MIN_FIRST;
pub use gsp::llm::{conv_buf, conv_buf_free, programs_hash};

/// Stato della GPU NVIDIA per la pagina.
pub struct PageInfo {
    /// Riassunto per l'utente.
    pub state: String,
    /// Lo stato in inglese (pagina in inglese).
    pub state_en: String,
    /// VRAM della scheda (0 = non nota).
    pub vram_total: u64,
    /// VRAM ancora libera per l'allocatore di all.llm.
    pub vram_free: Option<u64>,
    /// VRAM del modello caricato.
    pub vram_model: u64,
    /// Sensori (JSON).
    pub sensors: Option<String>,
}

/// Stato per la pagina; None se GSP-RM non è avviato.
pub fn page_info() -> Option<PageInfo> {
    gsp::page_info()
}

/// Ogni secondo dal ciclo principale: gestione del limite di potenza della GPU.
/// Banda della VRAM della GPU NVIDIA pronta (GB/s, 0 se non misurata).
pub fn vram_gbs() -> f64 {
    gsp::vram_gbs()
}

pub fn tick() {
    gsp::power_tick()
}

/// Il canale di calcolo è pronto: si possono caricare modelli sulla GPU NVIDIA.
pub fn llm_ready() -> bool {
    gsp::llm::ready()
}

/// Copia un modello nella VRAM e prepara i lanci di un token.
pub fn llm_load(m: &allm_llm::model::Model, ctx: usize, exact: bool) -> Result<NvModel, String> {
    gsp::llm::load(m, ctx, exact)
}

/// Solo gli strati prima di `end`, senza uscita: tappa in mezzo di un modello diviso fra i PC
/// del cluster (contesto già scelto con l'altro PC).
pub fn llm_load_range(m: &allm_llm::model::Model, ctx: usize, end: usize) -> Result<NvModel, String> {
    gsp::llm::load_range(m, ctx, true, end)
}

/// Strati che la GPU prenderebbe finendo a `end` (con l'uscita se `end` = n_layer), non prima
/// di `NV_MIN_FIRST`: conti del piano, senza caricare niente.
pub fn llm_capacity(m: &allm_llm::model::Model, ctx: usize, end: usize) -> usize {
    gsp::llm::capacity(m, ctx, end)
}

/// Strati dal primo che entrano nella VRAM libera senza l'uscita (confine di un modello diviso
/// fra i PC quando questa GPU fa la tappa in mezzo).
pub fn llm_mid_layers(m: &allm_llm::model::Model, ctx: usize) -> usize {
    gsp::llm::mid_layers(m, ctx)
}

pub use gsp::llm::qwen4::{NvQwen4, NB4};
pub use gsp::llm::visione::NvVision;

/// Carica un modulo visivo (mmproj) nella VRAM.
pub fn vision_load(v: &allm_llm::visione::Vision) -> Result<NvVision, String> {
    gsp::llm::visione::load(v)
}

/// VRAM da lasciare libera al prossimo caricamento di un modello di testo (byte).
pub fn set_vram_reserve(bytes: u64) {
    gsp::llm::VRAM_RESERVE.store(bytes, core::sync::atomic::Ordering::Relaxed);
}

/// Qwen4 sulla GPU NVIDIA (contesto: quello chiesto se `exact`, altrimenti il più grande
/// che entra fino a `ctx`).
pub fn qwen4_load(m: &allm_llm::qwen4::Model4, ctx: usize, exact: bool) -> Result<NvQwen4, String> {
    gsp::llm::qwen4::load(m, ctx, exact)
}

static CAPTURE: Mutex<Vec<Capture>> = Mutex::new(Vec::new());
/// Indirizzo PCI della scheda governata dal driver (bus << 8 | dispositivo << 3 | funzione,
/// più 1 << 16 se c'è): la prima scheda di una famiglia supportata. Atomico: lo legge la
/// pagina dal gestore HTTP.
static DRIVER_PCI: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static PCI: Mutex<Option<Pci>> = Mutex::new(None);
/// Esiti dei passi del driver (per il rapporto).
static STEPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn set_pci(pci: Pci) {
    *PCI.lock() = Some(pci);
}

/// Passi del driver che si possono chiedere dalla rete (POST /api/nvidia/passo).
pub const STEP_NAMES: &[&str] = &["firmware", "avvio-stato", "fwsec", "frts", "gsp", "info", "copia", "copia-vram", "calcolo", "memoria", "matvec", "formati", "visione", "barriere", "pstato", "potenza", "modello", "modello-profilo", "modello-energia", "modello-lungo", "misto-0", "misto-1", "sovrapponi-0", "sovrapponi-1", "flash-0", "flash-1", "salva", "dimentica", "prova-riavvio-gpu", "riavvia-gsp", "barriera-0", "barriera-1", "barriera-2", "barriera-3", "barriera-4", "riposo", "sveglia"];

/// Passo che si può chiedere dalla rete: quelli di `STEP_NAMES`, "strati-N" e "flash-N".
/// Consumo, stato P, frequenze e temperatura della GPU NVIDIA in breve (per le prove).
pub fn sensors_short() -> String {
    gsp::power_short()
}

pub fn is_step(name: &str) -> bool {
    STEP_NAMES.contains(&name)
        || name.strip_prefix("strati-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name.strip_prefix("flash-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name.strip_prefix("tc-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name == "tcmm-0"
        || name == "tcmm-1"
        || name.strip_prefix("gqa-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name.strip_prefix("gqa-posti-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name == "gqa-tc-0"
        || name == "gqa-tc-1"
        || name.strip_prefix("posti-").is_some_and(|n| n.parse::<usize>().is_ok())
        || name == "prefetch-0"
        || name == "prefetch-1"
        || name.strip_prefix("riposo-").is_some_and(|n| n.parse::<u64>().is_ok())
}

/// Esegue un passo del driver e ne registra l'esito (true se riuscito).
pub fn step(name: &str) -> bool {
    let res = match name {
        "firmware" => step_firmware(),
        "avvio-stato" => gsp::ada_state(),
        "fwsec" => gsp::ada_fwsec(),
        "frts" => gsp::ada_frts(),
        "gsp" => gsp::boot(),
        "info" => gsp::info(),
        "copia" => gsp::copy_test(false),
        "copia-vram" => gsp::copy_test(true),
        "calcolo" => gsp::compute_test(),
        "memoria" => gsp::memory_test(),
        "matvec" => gsp::matvec_test(),
        "formati" => gsp::formats_test(),
        "visione" => crate::ai::vision_gpu_test(),
        "barriere" => gsp::barrier_test(),
        "pstato" => gsp::pstate_test(),
        "potenza" => gsp::power_test(),
        // Riposo: subito, risveglio, secondi senza lavori prima del riposo (0 = mai).
        "riposo" => gsp::rest_now(true),
        "sveglia" => gsp::rest_now(false),
        n if n.starts_with("riposo-") => Ok(crate::riposo::set_text(n[7..].parse().unwrap_or(60))),
        n if n.starts_with("strati-") => gsp::set_max_layers(n[7..].parse().unwrap_or(0)),
        n if n.starts_with("posti-") => gsp::set_batch_slots(n[6..].parse().unwrap_or(0)),
        "prefetch-0" | "prefetch-1" => {
            let on = name == "prefetch-1";
            gsp::PREFETCH.store(on, core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if on {
                "al prossimo caricamento lettura anticipata del codice dei programmi all'avvio dei lanci"
            } else {
                "al prossimo caricamento niente lettura anticipata del codice dei programmi"
            }))
        }
        "salva" => save_firmware(),
        "riavvia-gsp" => reset_gpu(),
        // Al prossimo avvio: GSP-RM avviato, poi il recupero come dopo un avvio non riuscito.
        "prova-riavvio-gpu" => crate::disco::archive_store(RECOVERY_TEST, b"1")
            .map(|()| String::from("al prossimo avvio la GPU farà la prova del recupero (GSP-RM scaricato e riavviato; se non basta, riavvio del PC)")),
        "dimentica" => forget_firmware(),
        "sovrapponi-0" | "sovrapponi-1" => {
            crate::ai::OVERLAP.store(name == "sovrapponi-1", core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if name == "sovrapponi-1" {
                "modelli divisi: CPU e GPU sovrapposte nella domanda a blocchi (vale subito)"
            } else {
                "modelli divisi: la CPU aspetta la GPU a ogni blocco della domanda (vale subito)"
            }))
        }
        "misto-0" | "misto-1" => {
            crate::ai::NO_MIX.store(name == "misto-0", core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if name == "misto-0" {
                "al prossimo caricamento niente divisione con le schede AMD"
            } else {
                "al prossimo caricamento le schede AMD prendono gli strati che la NVIDIA non tiene"
            }))
        }
        // flash-0: solo attn_part_b (al prossimo caricamento); flash-1: attn_flash_b sempre;
        // flash-N: attn_flash_b dai blocchi che arrivano alla posizione N (subito).
        n if n.starts_with("flash-") => {
            use core::sync::atomic::Ordering::Relaxed;
            let v: usize = n[6..].parse().unwrap_or(1);
            gsp::llm::FLASH.store(v != 0, Relaxed);
            gsp::llm::FLASH_MIN.store(if v == 1 { 0 } else { v }, Relaxed);
            Ok(match v {
                0 => String::from("al prossimo caricamento attenzione un token per gruppo nella domanda a blocchi (attn_part_b)"),
                1 => String::from("attenzione a piastrelle (attn_flash_b) in tutti i blocchi della domanda (al prossimo caricamento)"),
                _ => format!("attenzione a piastrelle (attn_flash_b) nei blocchi da {} posizioni in su", v),
            })
        }
        // tc-0: attn_flash_b; tc-1/tc-2: attenzione con le unità tensoriali a gruppi da 128/256
        // thread (al prossimo caricamento).
        n if n.starts_with("tc-") => {
            let v: usize = n[3..].parse().unwrap_or(1);
            gsp::llm::TC.store(v, core::sync::atomic::Ordering::Relaxed);
            Ok(match v {
                0 => String::from("al prossimo caricamento attenzione a piastrelle senza unità tensoriali (attn_flash_b)"),
                1 => String::from("al prossimo caricamento attenzione con le unità tensoriali (attn_tc_b, gruppi da 128 thread)"),
                _ => String::from("al prossimo caricamento attenzione con le unità tensoriali (attn_tc_b, gruppi da 256 thread)"),
            })
        }
        "tcmm-0" | "tcmm-1" => {
            let on = name == "tcmm-1";
            gsp::llm::TC_MM.store(on, core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if on {
                "al prossimo caricamento prodotti Q4_K e Q6_K della domanda a blocchi con le unità tensoriali (matmul_q4k_tc, matmul_q6k_tc)"
            } else {
                "al prossimo caricamento prodotti Q4_K e Q6_K della domanda a blocchi con dp4a (matmul_q4k_q8, matmul_q6k_q8)"
            }))
        }
        "gqa-tc-0" | "gqa-tc-1" => {
            let on = name == "gqa-tc-1";
            gsp::llm::GQA_TC.store(on, core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if on {
                "al prossimo caricamento attn_gqa16 con le unità tensoriali"
            } else {
                "al prossimo caricamento attn_gqa16 senza unità tensoriali"
            }))
        }
        n if n.starts_with("gqa-posti-") => {
            let k: usize = n[10..].parse().unwrap_or(0);
            gsp::llm::GQA_SLOTS.store(k, core::sync::atomic::Ordering::Relaxed);
            Ok(if k == 0 {
                String::from("al prossimo caricamento attn_gqa16 con i posti automatici")
            } else {
                format!("al prossimo caricamento attn_gqa16 con al massimo {} posti per testa KV", k)
            })
        }
        n if n.starts_with("gqa-") => {
            let from: usize = n[4..].parse().unwrap_or(0);
            gsp::llm::GQA_FROM.store(from, core::sync::atomic::Ordering::Relaxed);
            Ok(if from == 0 {
                String::from("attenzione di un token sempre con un gruppo per testa di Q (attn_rope)")
            } else {
                format!("attenzione di un token negli strati senza finestra con un gruppo per testa KV (attn_gqa16) dalla posizione {}", from)
            })
        }
        b if b.starts_with("barriera-") => gsp::set_barrier(b[9..].parse().unwrap_or(99)),
        // Modello caricato: gli stessi token sulla CPU e sulla GPU (come per la GPU AMD).
        "modello" => crate::ai::gpu_test(),
        "modello-profilo" => crate::ai::gpu_profile(),
        "modello-energia" => crate::ai::gpu_energy(),
        "modello-lungo" => crate::ai::gpu_long_test(),
        _ => Err(format!("passo {} sconosciuto", name)),
    };
    let ok = res.is_ok();
    let line = match &res {
        Ok(s) => {
            crate::ok!("GPU NVIDIA, passo {}: {}", name, s);
            format!("passo {}: ok - {}", name, s)
        }
        Err(e) => {
            crate::warn!("GPU NVIDIA, passo {}: {}", name, e);
            format!("passo {}: ERRORE - {}", name, e)
        }
    };
    STEPS.lock().push(line);
    ok
}

// ---------------------------------------------------------------------------
// Firmware (scaricati in memoria con POST /api/scarica, come i modelli)
// ---------------------------------------------------------------------------

/// Nomi dei firmware della versione 570.144 (linux-firmware: nvidia/gb203/gsp/).
const FW_FMC: &str = "fmc-570.144.bin";
const FW_BOOTLOADER: &str = "bootloader-570.144.bin";
const FW_GSP: &str = "gsp-570.144.bin";

/// Un file scaricato in memoria. Resta valido finché non lo si elimina.
fn mem_file(name: &str) -> Result<&'static [u8], String> {
    let files = crate::net::http::FILES.lock();
    let f = files
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| format!("firmware {} non scaricato (POST /api/scarica)", name))?;
    if f.addr == 0 {
        return Err(format!("{} è sull'SSD, non in memoria", name));
    }
    Ok(unsafe { core::slice::from_raw_parts(f.addr as *const u8, f.len as usize) })
}

fn le16(d: &[u8], o: usize) -> u64 {
    d.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u64).unwrap_or(0)
}
fn le32(d: &[u8], o: usize) -> u64 {
    d.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64).unwrap_or(0)
}
fn le64(d: &[u8], o: usize) -> u64 {
    d.get(o..o + 8).map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])).unwrap_or(0)
}

/// Sezioni di un file ELF (32 o 64 bit): (nome, contenuto).
fn elf_sections(d: &[u8]) -> Result<Vec<(String, &[u8])>, String> {
    if d.len() < 0x40 || &d[0..4] != b"\x7fELF" {
        return Err(String::from("non è un file ELF"));
    }
    let is64 = d[4] == 2;
    let (shoff, shentsize, shnum, shstrndx) = if is64 {
        (le64(d, 0x28), le16(d, 0x3a), le16(d, 0x3c), le16(d, 0x3e))
    } else {
        (le32(d, 0x20), le16(d, 0x2e), le16(d, 0x30), le16(d, 0x32))
    };
    let sect = |i: u64| -> Result<(u64, &[u8]), String> {
        let s = (shoff + i * shentsize) as usize;
        let (name, off, size) =
            if is64 { (le32(d, s), le64(d, s + 0x18), le64(d, s + 0x20)) } else { (le32(d, s), le32(d, s + 0x10), le32(d, s + 0x14)) };
        let data = d.get(off as usize..(off + size) as usize).ok_or("sezione ELF fuori dal file")?;
        Ok((name, data))
    };
    let (_, strtab) = sect(shstrndx)?;
    let mut out = Vec::new();
    for i in 1..shnum {
        let (name, data) = sect(i)?;
        let n = strtab.get(name as usize..).unwrap_or(&[]);
        let end = n.iter().position(|&c| c == 0).unwrap_or(n.len());
        out.push((String::from_utf8_lossy(&n[..end]).into_owned(), data));
    }
    Ok(out)
}

fn elf_section<'a>(secs: &[(String, &'a [u8])], name: &str) -> Result<&'a [u8], String> {
    secs.iter().find(|(n, _)| n == name).map(|(_, d)| *d).ok_or_else(|| format!("sezione {} assente", name))
}

/// Passo "firmware": controlla i tre firmware e ne descrive il contenuto.
/// Firmware dell'avvio da Turing ad Ada: booter sul SEC2 (al posto dell'FMC dell'FSP).
const FW_BOOTER_LOAD: &str = "booter_load-570.144.bin";
const FW_BOOTER_UNLOAD: &str = "booter_unload-570.144.bin";
const FW_SCRUBBER: &str = "scrubber-570.144.bin";

/// Il GSP lo avvia l'FSP (Hopper, Blackwell) e non il booter sul SEC2.
fn fsp_boot() -> bool {
    let c = CHIP.lock();
    c.starts_with("GB") || c.starts_with("GH")
}

fn step_firmware() -> Result<String, String> {
    if !fsp_boot() {
        return step_firmware_booter();
    }
    let fmc = mem_file(FW_FMC)?;
    let secs = elf_sections(fmc)?;
    let (hash, sig, pkey, image) = (
        elf_section(&secs, "hash")?,
        elf_section(&secs, "signature")?,
        elf_section(&secs, "publickey")?,
        elf_section(&secs, "image")?,
    );
    let gsp = mem_file(FW_GSP)?;
    let gsecs = elf_sections(gsp)?;
    let fwimage = elf_section(&gsecs, ".fwimage")?;
    let gsig = elf_section(&gsecs, ".fwsignature_gb20x")?;
    let ver = elf_section(&gsecs, ".fwversion")?;
    let bl = mem_file(FW_BOOTLOADER)?;
    // Intestazione nvfw_bin_hdr: firma 0x10de, versione, dimensione, offset dell'intestazione e dei dati.
    if le32(bl, 0) != 0x10de {
        return Err(String::from("bootloader: intestazione nvfw_bin_hdr assente"));
    }
    Ok(format!(
        "FMC: immagine {} KiB, hash {} byte, firma {} byte, chiave pubblica {} byte; GSP-RM: immagine {} KiB, firma GB20x {} byte, versione {}; bootloader {} KiB (intestazione a {:#x}, dati a {:#x}, {} byte)",
        image.len() >> 10,
        hash.len(),
        sig.len(),
        pkey.len(),
        fwimage.len() >> 10,
        gsig.len(),
        String::from_utf8_lossy(ver).trim_end_matches('\0'),
        bl.len() >> 10,
        le32(bl, 12),
        le32(bl, 16),
        le32(bl, 20)
    ))
}
static REPORT: Mutex<String> = Mutex::new(String::new());
static VBIOS: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// Prima di ExitBootServices: VBIOS e BAR delle GPU NVIDIA, e i firmware GSP dal volume
/// di avvio se ci sono.
pub fn capture(devices: &[PciDevice]) {
    let mut out = Vec::new();
    for d in devices.iter().filter(|d| d.vendor == 0x10de && d.class == 0x03) {
        let (rom, bar_len) = crate::efi::pci_rom_and_bars(d.segment, d.bus, d.dev, d.func).unwrap_or((Vec::new(), [0; 6]));
        out.push(Capture { dev: *d, rom, bar_len });
    }
    // Il driver lavora sulla prima scheda dell'elenco: prima quelle delle famiglie
    // supportate (una GTX 900 in uno slot precedente non deve prendere il posto della RTX).
    out.sort_by_key(|c| !crate::pci::nvidia_supported(c.dev.device));
    if let Some(c) = out.first().filter(|c| crate::pci::nvidia_supported(c.dev.device)) {
        let d = c.dev;
        DRIVER_PCI.store(1 << 16 | (d.bus as u32) << 8 | (d.dev as u32) << 3 | d.func as u32, core::sync::atomic::Ordering::Relaxed);
    }
    if !out.is_empty() {
        read_boot_firmware();
    }
    *CAPTURE.lock() = out;
}

/// Indirizzo PCI ("bb:dd.f") della scheda NVIDIA governata dal driver, se c'è.
pub fn driver_pci() -> Option<String> {
    let v = DRIVER_PCI.load(core::sync::atomic::Ordering::Relaxed);
    (v & 1 << 16 != 0).then(|| format!("{:02x}:{:02x}.{}", (v >> 8) & 0xff, (v >> 3) & 0x1f, v & 7))
}

/// Cartella dei firmware GSP sul volume di avvio (ESP o chiavetta), con `chip.txt` che
/// dice per quale chip sono (`allm-prova firmware CHIP` sul PC di prova).
const BOOT_FW_DIR: &str = "allm/firmware/nvidia";

/// Passo "firmware" da Turing ad Ada: intestazioni dei file nel formato di nouveau
/// (nvfw_bin_hdr: firma 0x10de, versione, dimensione, intestazione, dati) e sezioni
/// dell'immagine di GSP-RM (le firme sono per famiglia: `.fwsignature_ad10x` ...).
fn step_firmware_booter() -> Result<String, String> {
    let mut out = Vec::new();
    for name in [FW_BOOTER_LOAD, FW_BOOTER_UNLOAD, FW_BOOTLOADER, FW_SCRUBBER] {
        match mem_file(name) {
            Ok(d) if d.len() >= 24 && le32(d, 0) == 0x10de => out.push(format!(
                "{}: {} KiB, intestazione a {:#x}, dati a {:#x} ({} byte)",
                name,
                d.len() >> 10,
                le32(d, 12),
                le32(d, 16),
                le32(d, 20)
            )),
            Ok(_) => return Err(format!("{}: intestazione nvfw_bin_hdr assente", name)),
            Err(e) if name == FW_SCRUBBER => out.push(format!("{}: {}", name, e)),
            Err(e) => return Err(e),
        }
    }
    let gsp = mem_file(FW_GSP)?;
    let secs = elf_sections(gsp)?;
    let image = elf_section(&secs, ".fwimage")?;
    let ver = elf_section(&secs, ".fwversion")?;
    let sigs: Vec<String> = secs
        .iter()
        .filter(|(n, _)| n.starts_with(".fwsignature"))
        .map(|(n, d)| format!("{} {} byte", n, d.len()))
        .collect();
    out.push(format!(
        "GSP-RM: immagine {} KiB, versione {}, firme: {}",
        image.len() >> 10,
        String::from_utf8_lossy(ver).trim_end_matches('\0'),
        sigs.join(", ")
    ));
    Ok(format!("chip {}: {}", CHIP.lock(), out.join("; ")))
}

/// Firmware che servono al chip trovato (l'ultimo dei chip Ada, lo scrubber, è facoltativo).
fn needed_firmware() -> &'static [&'static str] {
    if fsp_boot() { &[FW_FMC, FW_BOOTLOADER, FW_GSP] } else { &[FW_BOOTER_LOAD, FW_BOOTER_UNLOAD, FW_BOOTLOADER, FW_GSP, FW_SCRUBBER] }
}

/// Passo "salva": i firmware scaricati (già usati con successo dal passo gsp) nell'archivio
/// dell'SSD, come `nvidia/<chip>/<nome>`: dal prossimo avvio la GPU si prepara da sola.
fn save_firmware() -> Result<String, String> {
    if !crate::disco::archive_ready() {
        return Err(String::from("nessun archivio sull'SSD (all.llm installato con la chiavetta)"));
    }
    if !gsp::booted() {
        return Err(String::from("prima il passo gsp: si salvano solo firmware che hanno funzionato"));
    }
    let chip = CHIP.lock().clone();
    let mut saved = Vec::new();
    for name in needed_firmware() {
        let Ok(data) = mem_file(name) else { continue };
        crate::disco::archive_store(&format!("nvidia/{}/{}", chip, name), data)?;
        saved.push(format!("{} ({} KiB)", name, data.len() >> 10));
    }
    if saved.is_empty() {
        return Err(String::from("nessun firmware in memoria"));
    }
    Ok(format!("firmware di {} salvati sull'SSD: {}", chip, saved.join(", ")))
}

/// Passo "dimentica": toglie dall'archivio i firmware del chip (niente più avvio automatico).
fn forget_firmware() -> Result<String, String> {
    let chip = CHIP.lock().clone();
    let files = crate::disco::archive_files(&format!("nvidia/{}/", chip));
    for f in &files {
        crate::disco::archive_delete(&f.name)?;
    }
    Ok(format!("{} firmware di {} tolti dall'SSD", files.len(), chip))
}

/// Firmware salvati nell'archivio dell'SSD per il chip trovato: letti nella RAM (SHA-256
/// verificato) e registrati fra i file in memoria. Restituisce i MiB letti.
fn load_archive_firmware(chip: &str) -> Result<usize, String> {
    let files = crate::disco::archive_files(&format!("nvidia/{}/", chip));
    if files.is_empty() {
        return Ok(0);
    }
    let mut total = 0;
    for f in &files {
        let name = f.name.rsplit('/').next().unwrap_or(&f.name);
        if crate::net::http::FILES.lock().iter().any(|x| x.name == name) {
            continue;
        }
        let (addr, _) = crate::disco::archive_load(f)?;
        crate::net::http::FILES.lock().push(crate::net::http::MemFile {
            name: String::from(name),
            addr,
            len: f.len,
            sha256: crate::sha256::hex(&f.sha256),
            disk: None,
        });
        total += f.len as usize;
    }
    Ok(total >> 20)
}

/// Firmware letti dal volume di avvio (nome, indirizzo, lunghezza) e chip dichiarato.
static BOOT_FW: Mutex<(Vec<(&'static str, u64, usize)>, String)> = Mutex::new((Vec::new(), String::new()));
/// Chip trovato dall'esplorazione (per esempio "GB203").
static CHIP: Mutex<String> = Mutex::new(String::new());

/// Prima di ExitBootServices: legge i tre firmware (tutti o nessuno).
fn read_boot_firmware() {
    let mut files: Vec<(&'static str, u64, usize)> = Vec::new();
    for name in [FW_FMC, FW_BOOTLOADER, FW_GSP] {
        match crate::efi::read_boot_file_pages(&format!("{}/{}", BOOT_FW_DIR, name), 256 << 20) {
            Some((a, l)) => files.push((name, a, l)),
            None => {
                for (_, a, l) in files {
                    crate::efi::free_boot_file(a, l);
                }
                return;
            }
        }
    }
    let chip = crate::efi::read_boot_file(&format!("{}/chip.txt", BOOT_FW_DIR))
        .map(|d| String::from_utf8_lossy(&d[..d.len().min(64)]).trim().to_ascii_uppercase())
        .unwrap_or_default();
    *BOOT_FW.lock() = (files, chip);
}

/// Dopo l'esplorazione: con i firmware GSP sul volume di avvio (per questo chip) prepara
/// da sola la GPU per l'inferenza, come i passi firmware, gsp, info e calcolo della prova
/// remota. I firmware compaiono fra i file in memoria come quelli scaricati.
pub fn auto_start() {
    let (files, chip) = {
        let g = BOOT_FW.lock();
        (g.0.clone(), g.1.clone())
    };
    let found = CHIP.lock().clone();
    if files.is_empty() {
        // Firmware salvati nell'archivio dell'SSD (passo "salva").
        match load_archive_firmware(&found) {
            Ok(0) => {
                crate::info!("Firmware GSP non presenti sul volume di avvio ({}) né sull'SSD: GPU NVIDIA non preparata", BOOT_FW_DIR);
                return;
            }
            Ok(mib) => crate::info!("Firmware GSP di {} dall'SSD: {} MiB", found, mib),
            Err(e) => {
                crate::warn!("Firmware GSP sull'SSD non letti: {}", e);
                return;
            }
        }
        start_gpu();
        return;
    }
    if !chip.is_empty() && chip != found {
        crate::warn!("Firmware GSP sul volume di avvio per {}, ma la GPU è {}: GPU NVIDIA non preparata", chip, found);
        return;
    }
    {
        let mut fl = crate::net::http::FILES.lock();
        for (name, addr, len) in &files {
            if fl.iter().any(|f| f.name == *name) {
                continue;
            }
            let data = unsafe { core::slice::from_raw_parts(*addr as *const u8, *len) };
            let mut h = crate::sha256::Sha256::new();
            h.update(data);
            fl.push(crate::net::http::MemFile {
                name: String::from(*name),
                addr: *addr,
                len: *len as u64,
                sha256: crate::sha256::hex(&h.finish()),
                disk: None,
            });
        }
    }
    crate::info!(
        "Firmware GSP dal volume di avvio: {} MiB",
        files.iter().map(|(_, _, l)| *l).sum::<usize>() >> 20
    );
    start_gpu();
}

/// Riavvio del PC già fatto per la GPU (nell'archivio dell'SSD: niente cicli di riavvii).
const GUARD_REBOOT: &str = "impostazioni/riavvio-gpu";
/// Prova del recupero al prossimo avvio (passo "prova-riavvio-gpu").
const RECOVERY_TEST: &str = "impostazioni/prova-recupero-gpu";

/// Passi dell'avvio automatico della GPU. Dopo certi riavvii a caldo la scheda conserva stato
/// del sistema precedente e GSP-RM non si avvia (25/12/2026: INIT_DONE con errore 0xffff, e un
/// altro riavvio andava bene). Su Ada prima GSP-RM si scarica in modo ordinato (FWSEC-SB e
/// booter_unload, `gsp::unload`) e si riprova; se non basta, un riavvio del PC, una volta sola
/// (segno nell'archivio dell'SSD, tolto al primo avvio riuscito). Il Secondary Bus Reset della
/// sola scheda (25/12) faceva ripartire GSP-RM, ma poi PROMOTE_CTX non rispondeva.
fn start_gpu() {
    let t0 = crate::arch::cpu::rdtsc();
    if !step("firmware") {
        crate::warn!("GPU NVIDIA non pronta: passo firmware non riuscito, l'inferenza usa la CPU");
        return;
    }
    let test = crate::disco::archive_get(RECOVERY_TEST).is_some();
    if test {
        let _ = crate::disco::archive_delete(RECOVERY_TEST);
    }
    let mut ok = step("gsp");
    if ok && test {
        crate::info!("Prova del recupero: GSP-RM avviato, ora si fa come dopo un avvio non riuscito");
        ok = false;
    }
    // Ada: prima del riavvio del PC, GSP-RM scaricato in modo ordinato (booter_unload) e un
    // nuovo tentativo.
    if !ok && gsp::is_ada() {
        match gsp::unload() {
            Ok(m) => {
                crate::info!("GPU NVIDIA: {}; nuovo tentativo di avvio", m);
                ok = step("gsp");
            }
            Err(e) => crate::warn!("GPU NVIDIA: scaricamento di GSP-RM non riuscito: {}", e),
        }
    }
    if !ok {
        reboot_once(); // torna solo se il riavvio è già stato fatto o non si può fare (senza SSD)
        crate::warn!("GPU NVIDIA non pronta: avvio di GSP-RM non riuscito, l'inferenza usa la CPU (spegni e riaccendi il PC)");
        return;
    }
    for s in ["info", "calcolo"] {
        if !step(s) {
            crate::warn!("GPU NVIDIA non pronta: passo {} non riuscito, l'inferenza usa la CPU", s);
            return;
        }
    }
    let rebooted = crate::disco::archive_get(GUARD_REBOOT).is_some();
    if rebooted {
        let _ = crate::disco::archive_delete(GUARD_REBOOT);
    }
    crate::ok!(
        "GPU NVIDIA pronta in {:.1} s{}",
        crate::arch::cpu::elapsed_us(t0) as f64 / 1e6,
        if rebooted { " (dopo il riavvio automatico per la GPU)" } else { "" }
    );
}

/// Passo "riavvia-gsp" (Ada): modelli tolti dalla GPU, GSP-RM scaricato in modo ordinato
/// (`gsp::unload`) e riavviato con i passi gsp, info e calcolo, senza riavviare il PC; poi
/// l'ultimo modello si ricarica (archivio dell'SSD).
fn reset_gpu() -> Result<String, String> {
    let t0 = crate::arch::cpu::rdtsc();
    // Solo Ada: altrove il modello non va tolto (non si potrebbe ricaricare sulla GPU).
    if !gsp::is_ada() {
        return Err(String::from("riavvio di GSP-RM senza riavviare il PC solo sulle Ada (RTX 40)"));
    }
    crate::ai::unload_for_gpu_reset();
    let mut out = alloc::vec![gsp::unload()?];
    for (name, f) in [("gsp", gsp::boot as fn() -> Result<String, String>), ("info", gsp::info), ("calcolo", gsp::compute_test)] {
        match f() {
            Ok(m) => out.push(format!("{}: {}", name, m.chars().take(160).collect::<String>())),
            Err(e) => return Err(format!("{}; passo {} non riuscito: {}", out.join("; "), name, e)),
        }
    }
    crate::ai::autoload();
    Ok(format!("GPU riavviata in {:.1} s senza riavviare il PC: {}", crate::arch::cpu::elapsed_us(t0) as f64 / 1e6, out.join("; ")))
}

/// Ultimo tentativo: un riavvio del PC, se non è già stato fatto (segno nell'archivio dell'SSD).
fn reboot_once() {
    if !crate::disco::has_system() || crate::disco::archive_get(GUARD_REBOOT).is_some() {
        return;
    }
    if let Err(e) = crate::disco::archive_store(GUARD_REBOOT, b"1") {
        crate::warn!("GPU NVIDIA: segno del riavvio non salvato ({}): niente riavvio automatico", e);
        return;
    }
    crate::warn!("GPU NVIDIA non pronta: riavvio del PC per riprovare (una volta sola)");
    crate::vivo::set_reason(format_args!("GPU NVIDIA non pronta: riavvio per riprovare"));
    crate::console::with_net(|n| n.drain(300_000));
    crate::power::reboot();
}

pub fn has_gpu() -> bool {
    !CAPTURE.lock().is_empty()
}

/// VBIOS della prima GPU NVIDIA (vuoto se non letto).
pub fn vbios() -> Vec<u8> {
    VBIOS.lock().clone()
}

/// Rapporto dell'esplorazione (per `GET /api/nvidia`).
pub fn report() -> String {
    let mut r = REPORT.lock().clone();
    if !r.is_empty() && !r.ends_with('\n') {
        r.push('\n');
    }
    if let Some(p) = gsp::power_text() {
        r.push_str(&format!("energia: {}\n", p));
    }
    for s in STEPS.lock().iter() {
        r.push_str(s);
        r.push('\n');
    }
    r
}

// Registri (offset nel BAR0).
const NV_PMC_BOOT_0: u64 = 0x0;
const NV_PMC_BOOT_42: u64 = 0xa00;
const NV_PMC_ENABLE: u64 = 0x200;
const NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE: u64 = 0x100ce0;
const NV_USABLE_FB_SIZE_IN_MB: u64 = 0x1183a4;
const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT: u64 = 0x118234;
const NV_PGSP_FALCON_BASE: u64 = 0x110000;
const NV_PROM: u64 = 0x300000;
// FSP (processore di sicurezza, Hopper e Blackwell): fine del suo avvio e versione.
const NV_THERM_I2CS_SCRATCH: u64 = 0xad00bc;
const NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2: u64 = 0x8f0320;
const NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_3: u64 = 0x8f0330;
// Canale 0 ("RM") dei messaggi con l'FSP: EMEM da 1024 byte, coda dei comandi e
// dei messaggi (dev_fsp_pri.h di GH100, gli stessi registri sulle GB20x).
const FSP_EMEMC: u64 = 0x8f2ac0;
const FSP_EMEMD: u64 = 0x8f2ac4;
const FSP_QUEUE_HEAD: u64 = 0x8f2c00;
const FSP_QUEUE_TAIL: u64 = 0x8f2c04;
const FSP_MSGQ_HEAD: u64 = 0x8f2c80;
const FSP_MSGQ_TAIL: u64 = 0x8f2c84;
const FSP_EMEM_SIZE: usize = 1024;
const EMEMC_AINCW: u32 = 1 << 24;
const EMEMC_AINCR: u32 = 1 << 25;
/// Tipi di messaggio NVDM (fsp_nvdm_format.h).
const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;
const NVDM_TYPE_CAPS_QUERY: u8 = 0x16;
const NVDM_TYPE_CLOCK_BOOST: u8 = 0x20;

fn wr(bar0: u64, off: u64, v: u32) {
    // I registri stanno nei 16 MiB del BAR0 (gli indirizzi dei comandi del sequencer vengono
    // dal firmware: niente scritture fuori).
    if off < BAR0_LEN {
        unsafe { core::ptr::write_volatile((bar0 + off) as *mut u32, v) }
    }
}

/// Dimensione del BAR0 (registri) delle GPU NVIDIA supportate.
const BAR0_LEN: u64 = 16 << 20;

/// Manda un messaggio all'FSP in un solo pacchetto: intestazione MCTP (inizio e
/// fine del messaggio, sequenza 0), intestazione NVDM (tipo PCI del fornitore,
/// NVIDIA, tipo del messaggio) e contenuto, scritti nella EMEM dall'indirizzo 0.
fn fsp_send(bar0: u64, nvdm_type: u8, payload: &[u8]) -> Result<(), String> {
    if payload.len() + 8 > FSP_EMEM_SIZE {
        return Err(String::from("messaggio troppo lungo per un pacchetto"));
    }
    // La coda dei comandi è libera quando testa e coda coincidono.
    if !crate::drivers::mmio::wait_until(1_000_000, || rd(bar0, FSP_QUEUE_HEAD) == rd(bar0, FSP_QUEUE_TAIL)) {
        return Err(String::from("coda dei comandi dell'FSP occupata"));
    }
    let mut pkt: Vec<u8> = Vec::new();
    pkt.extend_from_slice(&((1u32 << 31) | (1 << 30)).to_le_bytes());
    pkt.extend_from_slice(&(0x7e | (0x10de << 8) | ((nvdm_type as u32) << 24)).to_le_bytes());
    pkt.extend_from_slice(payload);
    while pkt.len() % 4 != 0 {
        pkt.push(0);
    }
    wr(bar0, FSP_EMEMC, EMEMC_AINCW);
    for w in pkt.chunks(4) {
        wr(bar0, FSP_EMEMD, u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
    }
    wr(bar0, FSP_QUEUE_TAIL, (pkt.len() - 4) as u32);
    wr(bar0, FSP_QUEUE_HEAD, 0);
    Ok(())
}

/// Aspetta e legge la risposta dell'FSP (pacchetto intero, intestazioni comprese).
fn fsp_recv(bar0: u64, timeout_us: u64) -> Result<Vec<u8>, String> {
    if !crate::drivers::mmio::wait_until(timeout_us, || rd(bar0, FSP_MSGQ_HEAD) != rd(bar0, FSP_MSGQ_TAIL)) {
        return Err(String::from("nessuna risposta dall'FSP"));
    }
    let (head, tail) = (rd(bar0, FSP_MSGQ_HEAD), rd(bar0, FSP_MSGQ_TAIL));
    let size = (tail.wrapping_sub(head) + 4) as usize;
    if size < 8 || size > FSP_EMEM_SIZE || size % 4 != 0 {
        return Err(format!("risposta dell'FSP di lunghezza non valida ({} byte)", size));
    }
    wr(bar0, FSP_EMEMC, EMEMC_AINCR);
    let mut out = Vec::with_capacity(size);
    for _ in 0..size / 4 {
        out.extend_from_slice(&rd(bar0, FSP_EMEMD).to_le_bytes());
    }
    // Risposta letta: la coda dei messaggi torna vuota.
    wr(bar0, FSP_MSGQ_TAIL, head);
    wr(bar0, FSP_MSGQ_HEAD, head);
    Ok(out)
}

/// Prova del canale: richiesta delle capacità (clock boost), come
/// kfspCheckForClockBoostCapability_GB100. Non cambia nulla nella scheda.
fn fsp_caps_query(bar0: u64) -> String {
    if let Err(e) = fsp_send(bar0, NVDM_TYPE_CAPS_QUERY, &[NVDM_TYPE_CLOCK_BOOST]) {
        return e;
    }
    match fsp_recv(bar0, 2_000_000) {
        Ok(p) => {
            let w = |i: usize| p.get(i * 4..i * 4 + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0);
            let nvdm = (w(1) >> 24) as u8;
            // Il tipo NVDM è l'ultimo byte della seconda dword; seguono task, comando
            // e codice di errore (NVDM_PAYLOAD_COMMAND_RESPONSE) e la risposta vera e propria.
            let body = &p[8..];
            let u = |o: usize| body.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).unwrap_or(0);
            let words: Vec<String> = (0..p.len() / 4).map(|i| format!("{:08x}", w(i))).collect();
            if nvdm == NVDM_TYPE_FSP_RESPONSE {
                format!(
                    "risposta dell'FSP al comando {:#x} (task {}): codice {:#x}, {}; pacchetto {}",
                    u(4),
                    u(0),
                    u(8),
                    if u(8) == 0 { "clock boost supportato" } else { "clock boost non supportato" },
                    words.join(" ")
                )
            } else {
                format!("FSP risponde con il tipo {:#x}: {}", nvdm, words.join(" "))
            }
        }
        Err(e) => e,
    }
}

/// Lettura di un registro della GPU (per le diagnosi dei moduli figli).
pub(crate) fn rd_bar0(bar0: u64, off: u64) -> u32 {
    rd(bar0, off)
}

fn rd(bar0: u64, off: u64) -> u32 {
    if off >= BAR0_LEN {
        return 0xffff_ffff;
    }
    unsafe { read_volatile((bar0 + off) as *const u32) }
}

/// Nome della famiglia dall'architettura di NV_PMC_BOOT_42.
fn arch_name(arch: u32) -> &'static str {
    match arch {
        0x16 => "Turing (TU1xx)",
        0x17 => "Ampere (GA1xx)",
        0x18 => "Hopper (GH1xx)",
        0x19 => "Ada (AD10x)",
        0x1a => "Blackwell (GB10x)",
        0x1b => "Blackwell (GB20x)",
        _ => "sconosciuta",
    }
}

fn chip_name(arch: u32, imp: u32) -> String {
    let prefix = match arch {
        0x16 => "TU1",
        0x17 => "GA1",
        0x18 => "GH1",
        0x19 => "AD1",
        0x1a => "GB1",
        0x1b => "GB2",
        _ => return format!("{:#x}/{:#x}", arch, imp),
    };
    format!("{}{:02x}", prefix, imp)
}

/// Capability PCI con l'identificativo dato (offset nello spazio di configurazione).
fn find_cap(pci: &Pci, d: &PciDevice, id: u8) -> Option<u16> {
    let status = (pci.read32(d.segment, d.bus, d.dev, d.func, 0x04) >> 16) as u16;
    if status & (1 << 4) == 0 {
        return None;
    }
    let mut p = (pci.read32(d.segment, d.bus, d.dev, d.func, 0x34) & 0xfc) as u16;
    for _ in 0..48 {
        if p < 0x40 {
            return None;
        }
        let v = pci.read32(d.segment, d.bus, d.dev, d.func, p);
        if v & 0xff == id as u32 {
            return Some(p);
        }
        p = ((v >> 8) & 0xfc) as u16;
    }
    None
}

/// Flash della scheda letta dalla finestra PROM dei registri (BAR0 + 0x300000, 1 MiB),
/// come nouveau: oltre alle immagini PCI (x86, EFI) che dà il firmware del PC contiene
/// le parti che servono da Turing in poi (FWSEC per l'avvio del GSP). Solo letture, e
/// solo con la decodifica della memoria attiva.
pub fn prom_dump() -> Vec<u8> {
    let Some(c) = CAPTURE.lock().first().cloned() else { return Vec::new() };
    let d = c.dev;
    let cmd = PCI.lock().as_ref().map_or(0, |p| p.read32(d.segment, d.bus, d.dev, d.func, 0x04));
    if cmd & 2 == 0 || d.bars[0] == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(1 << 20);
    for off in (0..(1u64 << 20)).step_by(4) {
        out.extend_from_slice(&rd(d.bars[0], 0x30_0000 + off).to_le_bytes());
    }
    out
}

/// Legge il VBIOS dalla ROM di espansione PCI (BAR della ROM attivato per il tempo della copia).
fn rom_from_bar(pci: &Pci, d: &PciDevice) -> Vec<u8> {
    let cfg = pci.read32(d.segment, d.bus, d.dev, d.func, 0x30);
    let base = (cfg & 0xffff_f800) as u64;
    if base == 0 {
        return Vec::new();
    }
    pci.write32(d.segment, d.bus, d.dev, d.func, 0x30, cfg | 1);
    let out = read_images(|off| unsafe { read_volatile((base + off as u64) as *const u32) }, 1 << 20);
    pci.write32(d.segment, d.bus, d.dev, d.func, 0x30, cfg);
    out
}

/// Copia le immagini di una ROM PCI (0x55AA + struttura "PCIR", ultima immagine
/// segnata dall'indicatore), leggendo a parole da 32 bit; `max` byte al massimo.
fn read_images(rd32: impl Fn(usize) -> u32, max: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut off = 0usize;
    let byte_at = |out: &Vec<u8>, i: usize| out.get(i).copied().unwrap_or(0);
    while off + 0x1a <= max {
        let w0 = rd32(off);
        if w0 & 0xffff != 0xaa55 {
            break;
        }
        // Intestazione e struttura PCIR (al massimo i primi 64 KiB dell'immagine).
        let start = out.len();
        for i in (0..0x200).step_by(4) {
            out.extend_from_slice(&rd32(off + i).to_le_bytes());
        }
        let pcir = byte_at(&out, start + 0x18) as usize | (byte_at(&out, start + 0x19) as usize) << 8;
        if pcir + 0x18 > 0x200 || &out[start + pcir..start + pcir + 4] != b"PCIR" {
            out.truncate(start);
            break;
        }
        let blocks = byte_at(&out, start + pcir + 0x10) as usize | (byte_at(&out, start + pcir + 0x11) as usize) << 8;
        let last = byte_at(&out, start + pcir + 0x15) & 0x80 != 0;
        let len = (blocks * 512).max(0x200);
        if off + len > max {
            break;
        }
        for i in (0x200..len).step_by(4) {
            out.extend_from_slice(&rd32(off + i).to_le_bytes());
        }
        off += len;
        if last {
            break;
        }
    }
    out
}

/// Immagini del VBIOS: (posizione, lunghezza, tipo di codice, dispositivo).
fn vbios_images(rom: &[u8]) -> Vec<(usize, usize, u8, u16)> {
    let mut out = Vec::new();
    let mut off = 0;
    while off + 0x1a < rom.len() && rom[off] == 0x55 && rom[off + 1] == 0xaa {
        let pcir = off + u16::from_le_bytes([rom[off + 0x18], rom[off + 0x19]]) as usize;
        if pcir + 0x18 > rom.len() || &rom[pcir..pcir + 4] != b"PCIR" {
            break;
        }
        let dev = u16::from_le_bytes([rom[pcir + 6], rom[pcir + 7]]);
        let len = (u16::from_le_bytes([rom[pcir + 0x10], rom[pcir + 0x11]]) as usize * 512).max(512);
        out.push((off, len, rom[pcir + 0x14], dev));
        let last = rom[pcir + 0x15] & 0x80 != 0;
        off += len;
        if last {
            break;
        }
    }
    out
}

/// Tabella BIT del VBIOS (firma FF B8 'B' 'I' 'T' 00): versione e token (id, versione, lunghezza, posizione).
fn bit_tokens(rom: &[u8]) -> Option<(u16, Vec<(u8, u8, u16, u16)>)> {
    let pos = rom.windows(6).position(|w| w == [0xff, 0xb8, b'B', b'I', b'T', 0])?;
    let h = &rom[pos..];
    if h.len() < 12 {
        return None;
    }
    let version = u16::from_le_bytes([h[6], h[7]]);
    let header_size = h[8] as usize;
    let token_size = h[9] as usize;
    let count = h[10] as usize;
    let mut tokens = Vec::new();
    for i in 0..count {
        let t = pos + header_size + i * token_size;
        if t + 6 > rom.len() || token_size < 6 {
            break;
        }
        tokens.push((rom[t], rom[t + 1], u16::from_le_bytes([rom[t + 2], rom[t + 3]]), u16::from_le_bytes([rom[t + 4], rom[t + 5]])));
    }
    Some((version, tokens))
}

/// Tappa 1: esplorazione. Scrive nel registro e prepara il rapporto.
pub fn explore(pci: &Pci) {
    let caps = CAPTURE.lock().clone();
    let mut report = Vec::new();
    // La prima scheda dell'elenco è quella del driver (`capture`): chip e VBIOS sono i suoi.
    for (ci, c) in caps.into_iter().enumerate() {
        let d = c.dev;
        let line = |report: &mut Vec<String>, s: String| {
            crate::info!("{}", s);
            report.push(s);
        };
        crate::ok!(
            "GPU NVIDIA {:02x}:{:02x}.{} ({:04x}:{:04x} rev {:#04x}, sottosistema {:04x}:{:04x})",
            d.bus,
            d.dev,
            d.func,
            d.vendor,
            d.device,
            d.revision,
            d.subsys_vendor,
            d.subsys_id
        );
        report.push(format!("pci={:02x}:{:02x}.{} id={:04x}:{:04x} rev={:#04x}", d.bus, d.dev, d.func, d.vendor, d.device, d.revision));
        line(
            &mut report,
            format!(
                "BAR: registri {:#x} ({} MiB), VRAM {:#x} ({} MiB), {:#x} ({} MiB); VBIOS dal firmware: {} KiB",
                d.bars[0],
                c.bar_len[0] >> 20,
                d.bars[1],
                c.bar_len[1] >> 20,
                d.bars[3],
                c.bar_len[3] >> 20,
                c.rom.len() >> 10
            ),
        );
        // Stato di alimentazione (D0..D3) e collegamento PCIe.
        let cmd = pci.read32(d.segment, d.bus, d.dev, d.func, 0x04);
        let mut power = String::from("capability PM assente");
        if let Some(pm) = find_cap(pci, &d, 0x01) {
            let pmcsr = pci.read32(d.segment, d.bus, d.dev, d.func, pm + 4);
            let state = pmcsr & 3;
            power = format!("stato D{}", state);
            if state != 0 {
                // D3hot → D0 (scrivendo 0 nello stato; i bit "scrivi 1 per azzerare" restano a 0).
                pci.write32(d.segment, d.bus, d.dev, d.func, pm + 4, pmcsr & !3 & !(1 << 15));
                crate::arch::cpu::delay_us(20_000);
                let now = pci.read32(d.segment, d.bus, d.dev, d.func, pm + 4) & 3;
                power = format!("stato D{} -> D{}", state, now);
            }
        }
        let mut link = String::from("?");
        if let Some(pe) = find_cap(pci, &d, 0x10) {
            let ls = (pci.read32(d.segment, d.bus, d.dev, d.func, pe + 0x10) >> 16) as u16;
            let lc = pci.read32(d.segment, d.bus, d.dev, d.func, pe + 0x0c);
            link = format!(
                "PCIe Gen{} x{} (massimo Gen{} x{})",
                ls & 0xf,
                (ls >> 4) & 0x3f,
                lc & 0xf,
                (lc >> 4) & 0x3f
            );
        }
        line(&mut report, format!("Comando PCI {:#06x}, {}, collegamento {}", cmd & 0xffff, power, link));
        if !crate::pci::nvidia_supported(d.device) {
            // Prima di Turing (niente GSP): i registri dell'esplorazione non esistono.
            line(&mut report, format!("{}: famiglia non supportata dal driver, registri non letti", crate::pci::nvidia_arch(d.device)));
            continue;
        }
        if pci.read32(d.segment, d.bus, d.dev, d.func, 0) & 0xffff == 0xffff {
            crate::warn!("La GPU non risponde nello spazio di configurazione (spenta, D3cold): serve l'accensione via ACPI");
            report.push(String::from("GPU spenta (D3cold)"));
            continue;
        }
        // Decodifica della memoria (niente bus mastering per ora).
        pci.write32(d.segment, d.bus, d.dev, d.func, 0x04, (cmd & 0xffff) | (1 << 1));
        let bar0 = d.bars[0];
        if bar0 == 0 {
            crate::warn!("BAR0 non assegnato: registri non raggiungibili");
            continue;
        }
        let boot0 = rd(bar0, NV_PMC_BOOT_0);
        if boot0 == 0xffff_ffff {
            crate::warn!("Registri a 0xffffffff: la GPU non risponde");
            report.push(String::from("registri a 0xffffffff"));
            continue;
        }
        let boot42 = rd(bar0, NV_PMC_BOOT_42);
        let (arch, imp) = ((boot42 >> 24) & 0x3f, (boot42 >> 20) & 0xf);
        let fb = rd(bar0, NV_USABLE_FB_SIZE_IN_MB);
        let range = rd(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE);
        let range_mib = ((range >> 4) & 0x3f) << (range & 0xf);
        let gfw = rd(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT);
        if ci == 0 {
            let mut c = CHIP.lock();
            if c.is_empty() {
                *c = chip_name(arch, imp);
            }
        }
        crate::ok!(
            "Chip {} ({}), revisione {:x}.{:x}; VRAM {} MiB (registro Ampere+) / {} MiB (registro Turing)",
            chip_name(arch, imp),
            arch_name(arch),
            (boot42 >> 16) & 0xf,
            (boot42 >> 12) & 0xf,
            fb,
            range_mib
        );
        report.push(format!(
            "chip {} ({}), BOOT_0 {:#010x} BOOT_42 {:#010x}, VRAM {} MiB / {} MiB",
            chip_name(arch, imp),
            arch_name(arch),
            boot0,
            boot42,
            fb,
            range_mib
        ));
        let gsp = |off: u64| rd(bar0, NV_PGSP_FALCON_BASE + off);
        line(
            &mut report,
            format!(
                "Avvio fatto dalla scheda (GFW): {:#x}{}; PMC_ENABLE {:#010x}; GSP: HWCFG2 {:#010x}, CPUCTL {:#010x}, MAILBOX0 {:#010x}, MAILBOX1 {:#010x}",
                gfw,
                if gfw & 0xff == 0xff { " (completato)" } else { " (non completato)" },
                rd(bar0, NV_PMC_ENABLE),
                gsp(0xf4),
                gsp(0x100),
                gsp(0x40),
                gsp(0x44)
            ),
        );
        if arch >= 0x18 {
            // Hopper e Blackwell: il GSP lo avvia l'FSP, partito da solo all'accensione.
            let fsp_done = rd(bar0, NV_THERM_I2CS_SCRATCH);
            let ver = rd(bar0, NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_3 + 4) & 0xfff;
            let s2: Vec<String> = (0..4).map(|i| format!("{:#x}", rd(bar0, NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2 + i * 4))).collect();
            line(
                &mut report,
                format!(
                    "FSP: avvio {} ({:#x}), microcodice versione {}.{}, scratch {}",
                    if fsp_done == 0xff { "completato" } else { "NON completato" },
                    fsp_done,
                    ver >> 8,
                    ver & 0xff,
                    s2.join(" ")
                ),
            );
            if fsp_done == 0xff {
                let caps = fsp_caps_query(bar0);
                line(&mut report, format!("Canale dei messaggi con l'FSP: {}", caps));
            }
        }
        // VBIOS: dal firmware, altrimenti dalla ROM di espansione, altrimenti dalla finestra PROM del BAR0.
        let mut rom = c.rom.clone();
        let mut source = "firmware UEFI";
        if vbios_images(&rom).is_empty() {
            rom = rom_from_bar(pci, &d);
            source = "ROM di espansione PCI";
        }
        if vbios_images(&rom).is_empty() {
            rom = read_images(|off| rd(bar0, NV_PROM + off as u64), 1 << 20);
            source = "finestra PROM del BAR0";
        }
        let images = vbios_images(&rom);
        if images.is_empty() {
            crate::warn!("VBIOS non trovato (firmware, ROM di espansione, PROM)");
            report.push(String::from("VBIOS non trovato"));
            continue;
        }
        let list: Vec<String> = images
            .iter()
            .map(|(o, l, t, dev)| {
                let kind = match t {
                    0x00 => "x86",
                    0x03 => "EFI",
                    0x70 => "NVIDIA",
                    0xe0 => "FWSEC/NVIDIA",
                    _ => "altro",
                };
                format!("{:#x}+{} KiB tipo {:#04x} ({}) dispositivo {:04x}", o, l >> 10, t, kind, dev)
            })
            .collect();
        line(&mut report, format!("VBIOS ({}): {} KiB, immagini: {}", source, rom.len() >> 10, list.join("; ")));
        match bit_tokens(&rom) {
            Some((ver, tokens)) => {
                let t: Vec<String> = tokens.iter().map(|(id, v, len, off)| format!("{:#04x}/v{} {}@{:#x}", id, v, len, off)).collect();
                line(&mut report, format!("Tabella BIT versione {:#x}, {} token: {}", ver, tokens.len(), t.join(" ")));
            }
            None => line(&mut report, String::from("Tabella BIT non trovata")),
        }
        if ci == 0 {
            *VBIOS.lock() = rom;
        }
    }
    *REPORT.lock() = report.join("\n");
}
