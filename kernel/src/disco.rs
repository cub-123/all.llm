//! Installazione di all.llm su un disco interno (SSD) e avvio dai "posti" del kernel.
//!
//! Disposizione del disco (GPT):
//! 1. partizione EFI (FAT32): copia di quella della chiavetta, con il kernel di base;
//! 2. "all.llm sistema" (128 MiB, grezza): intestazione + due posti per il kernel,
//!    A (definitivo) e B (prova), scritti dalla rete con gli aggiornamenti;
//! 3. "all.llm dati": il resto del disco, archivio dei modelli scaricati (vedi
//!    "Archivio dei modelli" più sotto).
//!
//! All'avvio il kernel di base (dalla partizione EFI) controlla la partizione
//! sistema: se c'è un kernel di prova da avviare una volta sola lo avvia,
//! altrimenti avvia quello del posto A, altrimenti prosegue da solo. Se un
//! kernel di prova si blocca, al riavvio successivo riparte quello buono.

use crate::efi::{self, Block, Guid};
use crate::sha256::{self, Sha256};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const ESP_TYPE: Guid = Guid::new(0xc12a7328, 0xf81f, 0x11d2, [0xba, 0x4b, 0x00, 0xa0, 0xc9, 0x3e, 0xc9, 0x3b]);
/// Tipi di partizione di all.llm (GUID propri).
pub const SYS_TYPE: Guid = Guid::new(0x8f1b2c3d, 0x4a5e, 0x4f60, [0x9a, 0x1b, 0x61, 0x6c, 0x6c, 0x6d, 0x73, 0x31]);
pub const DATA_TYPE: Guid = Guid::new(0x8f1b2c3d, 0x4a5e, 0x4f60, [0x9a, 0x1b, 0x61, 0x6c, 0x6c, 0x6d, 0x64, 0x31]);

pub const SYS_MAGIC: &[u8; 8] = b"ALLMSYS1";
pub const SYS_SIZE: u64 = 128 << 20;
pub const HEADER_SIZE: usize = 4096;
/// Copia di riserva dell'intestazione, nello spazio libero prima del posto A: si scrive prima
/// della principale, così un'interruzione a metà scrittura lascia sempre una copia valida
/// (le installazioni di prima non ce l'hanno: vale la principale).
const HEADER_BACKUP: u64 = 512 << 10;
/// Inizio dei posti A e B nella partizione sistema e dimensione massima di un kernel.
pub const SLOT_OFFSET: [u64; 2] = [1 << 20, 33 << 20];
pub const SLOT_MAX: u64 = 32 << 20;
/// Flag dell'intestazione: avviare una volta il posto B.
pub const FLAG_PROVA: u32 = 1;
const MIN_DISK: u64 = 1 << 30;

// ---------------------------------------------------------------------------
// Strumenti: CRC32, GUID casuali
// ---------------------------------------------------------------------------

pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
        }
    }
    !c
}

pub fn random_u64() -> u64 {
    // RDRAND solo se la CPU ce l'ha (prima di Ivy Bridge e dei primi Zen non c'è: l'istruzione
    // darebbe un'eccezione, già all'avvio dei PC installati).
    let has = core::arch::x86_64::__cpuid_count(1, 0).ecx & (1 << 30) != 0;
    for _ in 0..if has { 32 } else { 0 } {
        let (v, ok): (u64, u8);
        unsafe { core::arch::asm!("rdrand {}", "setc {}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
        if ok != 0 {
            return v;
        }
    }
    // Senza RDRAND: contatore del processore mescolato.
    let t = crate::arch::cpu::rdtsc();
    t.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (t >> 29)
}

fn random_guid() -> Guid {
    let a = random_u64();
    let b = random_u64().to_le_bytes();
    let mut d = b;
    d[0] = (d[0] & 0x3f) | 0x80; // variante RFC 4122
    Guid::new(a as u32, (a >> 32) as u16, (((a >> 48) as u16) & 0x0fff) | 0x4000, d)
}

pub fn guid_bytes(g: &Guid) -> [u8; 16] {
    let mut o = [0u8; 16];
    o[0..4].copy_from_slice(&g.a.to_le_bytes());
    o[4..6].copy_from_slice(&g.b.to_le_bytes());
    o[6..8].copy_from_slice(&g.c.to_le_bytes());
    o[8..16].copy_from_slice(&g.d);
    o
}

pub fn guid_from(b: &[u8]) -> Guid {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[8..16]);
    Guid::new(
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u16::from_le_bytes([b[4], b[5]]),
        u16::from_le_bytes([b[6], b[7]]),
        d,
    )
}

fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

/// Buffer allineato alla pagina (alcuni controller richiedono l'allineamento).
fn page_buffer(bytes: usize) -> &'static mut [u8] {
    let pages = bytes.div_ceil(4096);
    let p = efi::allocate_pages(pages).expect("memoria per il disco");
    unsafe { core::slice::from_raw_parts_mut(p, pages * 4096) }
}

fn free_buffer(buf: &mut [u8]) {
    efi::free_pages(buf.as_mut_ptr(), buf.len() / 4096);
}

// ---------------------------------------------------------------------------
// GPT
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct GptPart {
    pub type_guid: Guid,
    pub unique: Guid,
    pub first: u64,
    pub last: u64,
    pub name: String,
}

/// Partizioni GPT di un disco (blocchi del disco). `None` se non c'è una GPT valida.
pub fn read_gpt(disk: &Block) -> Option<Vec<GptPart>> {
    parse_gpt(disk.block_size() as usize, |lba, buf| disk.read(lba, buf).is_ok())
}

/// Come `read_gpt`, con una funzione di lettura qualsiasi (firmware o driver NVMe).
pub fn parse_gpt(bs: usize, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<Vec<GptPart>> {
    let mut hdr = vec![0u8; bs];
    if !read(1, &mut hdr) {
        return None;
    }
    if &hdr[0..8] != b"EFI PART" {
        return None;
    }
    let entries_lba = le64(&hdr[72..]);
    let n = le32(&hdr[80..]).min(256) as usize;
    let size = le32(&hdr[84..]) as usize;
    if size < 128 || size > 1024 {
        return None;
    }
    let bytes = (n * size).div_ceil(bs) * bs;
    let mut ents = vec![0u8; bytes];
    if !read(entries_lba, &mut ents) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..n {
        let e = &ents[i * size..(i + 1) * size];
        let t = guid_from(&e[0..16]);
        if t == Guid::new(0, 0, 0, [0; 8]) {
            continue;
        }
        let name: Vec<u16> = e[56..128].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|&c| c != 0).collect();
        out.push(GptPart {
            type_guid: t,
            unique: guid_from(&e[16..32]),
            first: le64(&e[32..]),
            last: le64(&e[40..]),
            name: String::from_utf16_lossy(&name),
        });
    }
    Some(out)
}

/// Scrive MBR protettivo, GPT primaria e di riserva.
fn write_gpt(disk: &Block, parts: &[GptPart]) -> Result<(), String> {
    let bs = disk.block_size() as usize;
    let blocks = disk.blocks();
    let entry_blocks = (128 * 128usize).div_ceil(bs) as u64;
    let first_usable = 2 + entry_blocks;
    let last_usable = blocks - 2 - entry_blocks;
    let mut ents = vec![0u8; (entry_blocks as usize) * bs];
    for (i, p) in parts.iter().enumerate() {
        let e = &mut ents[i * 128..(i + 1) * 128];
        e[0..16].copy_from_slice(&guid_bytes(&p.type_guid));
        e[16..32].copy_from_slice(&guid_bytes(&p.unique));
        e[32..40].copy_from_slice(&p.first.to_le_bytes());
        e[40..48].copy_from_slice(&p.last.to_le_bytes());
        for (k, c) in p.name.encode_utf16().take(36).enumerate() {
            e[56 + k * 2..58 + k * 2].copy_from_slice(&c.to_le_bytes());
        }
    }
    let ents_crc = crc32(&ents[..128 * 128]);
    let disk_guid = random_guid();
    let header = |my: u64, alt: u64, ents_lba: u64| {
        let mut h = vec![0u8; bs];
        h[0..8].copy_from_slice(b"EFI PART");
        h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        h[12..16].copy_from_slice(&92u32.to_le_bytes());
        h[24..32].copy_from_slice(&my.to_le_bytes());
        h[32..40].copy_from_slice(&alt.to_le_bytes());
        h[40..48].copy_from_slice(&first_usable.to_le_bytes());
        h[48..56].copy_from_slice(&last_usable.to_le_bytes());
        h[56..72].copy_from_slice(&guid_bytes(&disk_guid));
        h[72..80].copy_from_slice(&ents_lba.to_le_bytes());
        h[80..84].copy_from_slice(&128u32.to_le_bytes());
        h[84..88].copy_from_slice(&128u32.to_le_bytes());
        h[88..92].copy_from_slice(&ents_crc.to_le_bytes());
        let c = crc32(&h[0..92]);
        h[16..20].copy_from_slice(&c.to_le_bytes());
        h
    };
    // MBR protettivo.
    let mut mbr = vec![0u8; bs];
    let p = &mut mbr[446..462];
    p[1..4].copy_from_slice(&[0x00, 0x02, 0x00]);
    p[4] = 0xee;
    p[5..8].copy_from_slice(&[0xff, 0xff, 0xff]);
    p[8..12].copy_from_slice(&1u32.to_le_bytes());
    p[12..16].copy_from_slice(&((blocks - 1).min(0xffff_ffff) as u32).to_le_bytes());
    mbr[510] = 0x55;
    mbr[511] = 0xaa;
    let e = |st: efi::Status| format!("scrittura della tabella delle partizioni non riuscita (errore UEFI {:#x})", st);
    disk.write(0, &mbr).map_err(e)?;
    disk.write(2, &ents).map_err(e)?;
    disk.write(1, &header(1, blocks - 1, 2)).map_err(e)?;
    disk.write(blocks - 1 - entry_blocks, &ents).map_err(e)?;
    disk.write(blocks - 1, &header(blocks - 1, 1, blocks - 1 - entry_blocks)).map_err(e)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Intestazione della partizione sistema
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
pub struct Slot {
    pub len: u64,
    pub sha256: [u8; 32],
    pub version: String,
    pub unix: u64,
}

#[derive(Clone, Default)]
pub struct SysHeader {
    pub flags: u32,
    pub prova_secondi: u32,
    /// Avvii del posto A iniziati e non ancora confermati come riusciti.
    pub tentativi: u32,
    pub slots: [Slot; 2],
}

impl SysHeader {
    pub fn parse(b: &[u8]) -> Option<SysHeader> {
        if b.len() < HEADER_SIZE || &b[0..8] != SYS_MAGIC || crc32(&b[0..HEADER_SIZE - 4]) != le32(&b[HEADER_SIZE - 4..]) {
            return None;
        }
        let mut h = SysHeader { flags: le32(&b[12..]), prova_secondi: le32(&b[16..]), tentativi: le32(&b[20..]), ..Default::default() };
        for (i, s) in h.slots.iter_mut().enumerate() {
            let o = 64 + i * 128;
            s.len = le64(&b[o..]);
            s.sha256.copy_from_slice(&b[o + 8..o + 40]);
            let v = &b[o + 40..o + 72];
            s.version = String::from_utf8_lossy(&v[..v.iter().position(|&c| c == 0).unwrap_or(32)]).into_owned();
            s.unix = le64(&b[o + 72..]);
        }
        Some(h)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; HEADER_SIZE];
        b[0..8].copy_from_slice(SYS_MAGIC);
        b[8..12].copy_from_slice(&1u32.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b[16..20].copy_from_slice(&self.prova_secondi.to_le_bytes());
        b[20..24].copy_from_slice(&self.tentativi.to_le_bytes());
        for (i, s) in self.slots.iter().enumerate() {
            let o = 64 + i * 128;
            b[o..o + 8].copy_from_slice(&s.len.to_le_bytes());
            b[o + 8..o + 40].copy_from_slice(&s.sha256);
            let v = s.version.as_bytes();
            let n = v.len().min(31);
            b[o + 40..o + 40 + n].copy_from_slice(&v[..n]);
            b[o + 72..o + 80].copy_from_slice(&s.unix.to_le_bytes());
        }
        let c = crc32(&b[0..HEADER_SIZE - 4]);
        b[HEADER_SIZE - 4..].copy_from_slice(&c.to_le_bytes());
        b
    }
}

// ---------------------------------------------------------------------------
// Dischi visti dal firmware
// ---------------------------------------------------------------------------

/// Percorso del disco che contiene la partizione `part_path` (senza l'ultimo nodo).
fn parent_path(part_path: &[u8]) -> Vec<u8> {
    let nodes = efi::path_nodes(part_path);
    let mut len = 0;
    for (i, n) in nodes.iter().enumerate() {
        if i + 1 == nodes.len() {
            break;
        }
        len += n.2.len() + 4;
    }
    part_path[..len].to_vec()
}

/// Numero di partizione dal nodo "hard drive" finale del percorso.
fn partition_number(path: &[u8]) -> Option<u32> {
    let nodes = efi::path_nodes(path);
    let (ty, sub, data) = *nodes.last()?;
    if ty == 4 && sub == 1 && data.len() >= 4 { Some(le32(data)) } else { None }
}

fn disk_kind(path: &[u8]) -> &'static str {
    for (ty, sub, _) in efi::path_nodes(path) {
        if ty == 3 {
            match sub {
                0x17 => return "NVMe",
                0x12 => return "SATA",
                0x05 => return "USB",
                0x01 => return "ATA",
                0x02 => return "SCSI",
                _ => {}
            }
        }
    }
    "disco"
}

fn human(b: u64) -> String {
    if b >= 1_000_000_000_000 {
        format!("{:.1} TB", b as f64 / 1e12)
    } else {
        format!("{:.1} GB", b as f64 / 1e9)
    }
}

/// Disco da cui si è avviato all.llm e la partizione di avvio.
fn boot_disk() -> Option<(Block, Vec<u8>)> {
    let boot = efi::boot_device_handle();
    let all = efi::block_devices();
    let part = all.iter().find(|b| b.handle == boot)?;
    Some((*part, parent_path(&part.device_path())))
}

/// Il disco con questo percorso è un disco all.llm installato (ha la partizione sistema)?
fn is_installed_disk(disk_path: &[u8]) -> bool {
    efi::block_devices()
        .iter()
        .find(|b| !b.is_partition() && b.device_path() == disk_path)
        .and_then(read_gpt)
        .is_some_and(|parts| parts.iter().any(|p| p.type_guid == SYS_TYPE))
}

// ---------------------------------------------------------------------------
// Avvio dai posti del kernel
// ---------------------------------------------------------------------------

/// Come è stato avviato questo kernel.
#[derive(Clone, Default)]
pub struct BootInfo {
    /// Posto da cui viene il kernel (0 = A, 1 = B), se avviato a catena.
    pub slot: Option<usize>,
    /// Kernel di prova: riavvio automatico dopo questi secondi.
    pub prova_secondi: Option<u64>,
    /// Avviato da un disco interno installato (partizione sistema presente).
    pub installed: bool,
}

static BOOT_INFO: spin::Mutex<Option<BootInfo>> = spin::Mutex::new(None);
static INSTALLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Dopo un'eccezione un PC installato si riavvia da solo dopo questi secondi.
pub const EXCEPTION_REBOOT_S: u64 = 30;
/// Avvii del posto A non completati dopo i quali si usa il kernel di base.
const MAX_TRIES: u32 = 3;

pub fn set_boot_info(i: BootInfo) {
    INSTALLED.store(i.installed, core::sync::atomic::Ordering::Relaxed);
    *BOOT_INFO.lock() = Some(i);
}

/// Avviato da un disco interno installato (usabile anche nel gestore delle eccezioni).
pub fn installed() -> bool {
    INSTALLED.load(core::sync::atomic::Ordering::Relaxed)
}

pub fn boot_info() -> BootInfo {
    BOOT_INFO.lock().clone().unwrap_or_default()
}

/// Da chiamare all'inizio dell'avvio: se c'è un kernel nei posti della
/// partizione sistema lo avvia (e non ritorna); altrimenti prosegue.
pub fn chain_boot() -> BootInfo {
    let opts = efi::load_options();
    if let Some(rest) = opts.strip_prefix("allm-catena") {
        let mut info = BootInfo { installed: true, ..Default::default() };
        for w in rest.split_whitespace() {
            if let Some(p) = w.strip_prefix("posto=") {
                info.slot = Some(if p == "B" { 1 } else { 0 });
            } else if let Some(s) = w.strip_prefix("prova=") {
                info.prova_secondi = s.parse().ok();
            }
        }
        return info;
    }
    let Some((boot, disk_path)) = boot_disk() else { return BootInfo::default() };
    // Partizione 2 dello stesso disco.
    let all = efi::block_devices();
    let Some(sys) = all.iter().find(|b| {
        let p = b.device_path();
        b.is_partition() && parent_path(&p) == disk_path && partition_number(&p) == Some(2)
    }) else {
        return BootInfo::default();
    };
    let bs = sys.block_size() as usize;
    let mut hb = vec![0u8; HEADER_SIZE.max(bs)];
    let mut h = None;
    for at in [0, HEADER_BACKUP / bs as u64] {
        if h.is_none() && sys.read(at, &mut hb).is_ok() {
            h = SysHeader::parse(&hb);
        }
    }
    let Some(mut h) = h else {
        return BootInfo::default();
    };
    let put = |h: &SysHeader| {
        let b = h.to_bytes();
        let _ = sys.write(HEADER_BACKUP / bs as u64, &b);
        let _ = sys.flush();
        let _ = sys.write(0, &b);
        let _ = sys.flush();
    };
    let mut info = BootInfo { installed: true, ..Default::default() };
    let (slot, secs) = if h.flags & FLAG_PROVA != 0 {
        // Una volta sola: si toglie il flag prima di avviare.
        h.flags &= !FLAG_PROVA;
        put(&h);
        (1, Some(h.prova_secondi.clamp(30, 3600) as u64))
    } else if h.slots[0].len > 0 {
        if h.tentativi >= MAX_TRIES {
            crate::warn!(
                "Il kernel del posto A non ha completato l'avvio {} volte di fila: uso il kernel di base",
                h.tentativi
            );
            return info;
        }
        // Il kernel del posto A azzera il contatore quando l'avvio è riuscito.
        h.tentativi += 1;
        put(&h);
        (0, None)
    } else {
        return info;
    };
    let s = &h.slots[slot];
    if s.len == 0 || s.len > SLOT_MAX {
        return info;
    }
    let name = ["A", "B"][slot];
    crate::info!(
        "Kernel nel posto {} dell'SSD: versione {}{} - premi Esc entro 2 s per usare il kernel di base",
        name,
        s.version,
        if secs.is_some() { " (prova, una volta sola)" } else { "" }
    );
    efi::flush_keys();
    for _ in 0..40 {
        if efi::read_key() == Some('\x1b') {
            crate::warn!("Avvio del kernel di base (Esc premuto)");
            return info;
        }
        efi::stall_us(50_000);
    }
    let len = s.len as usize;
    let buf = page_buffer(len.div_ceil(bs) * bs);
    if sys.read(SLOT_OFFSET[slot] / bs as u64, buf).is_err() {
        crate::warn!("Posto {}: lettura non riuscita, avvio il kernel di base", name);
        return info;
    }
    let mut sha = Sha256::new();
    sha.update(&buf[..len]);
    if sha.finish() != s.sha256 {
        crate::warn!("Posto {}: SHA-256 diverso, avvio il kernel di base", name);
        return info;
    }
    let opts = match secs {
        Some(t) => format!("allm-catena posto={} prova={}", name, t),
        None => format!("allm-catena posto={}", name),
    };
    let st = efi::start_image_from_memory(&buf[..len], &opts, boot.handle, &format!("\\allm\\posto-{}.efi", name));
    crate::warn!("Posto {}: avvio non riuscito (errore UEFI {:#x}), avvio il kernel di base", name, st);
    free_buffer(buf);
    info.slot = None;
    info
}

// ---------------------------------------------------------------------------
// Installazione
// ---------------------------------------------------------------------------

/// Installazione sull'SSD: parte se sulla chiavetta c'è `\allm\installa`.
/// Chiede conferma con la tastiera; ritorna solo se annullata o non possibile.
pub fn install() {
    let Some((boot, boot_disk_path)) = boot_disk() else {
        crate::warn!("Dispositivo di avvio non trovato: installazione impossibile");
        return;
    };
    // Sul disco installato c'è una copia di \allm\installa: lì non si fa nulla.
    if is_installed_disk(&boot_disk_path) {
        return;
    }
    crate::section!("Installazione sull'SSD");
    efi::connect_all();
    for b in efi::block_devices().iter().filter(|b| !b.is_partition()) {
        crate::info!(
            "Disco: {} da {}{}{}{}",
            disk_kind(&b.device_path()),
            human(b.bytes()),
            if b.removable() { ", rimovibile" } else { "" },
            if b.read_only() { ", sola lettura" } else { "" },
            if b.device_path() == boot_disk_path { ", disco di avvio" } else { "" }
        );
    }
    let targets: Vec<Block> = efi::block_devices()
        .into_iter()
        .filter(|b| {
            !b.is_partition()
                && b.present()
                && !b.removable()
                && !b.read_only()
                && b.bytes() >= MIN_DISK
                && matches!(b.block_size(), 512 | 4096)
                && b.device_path() != boot_disk_path
        })
        .collect();
    if targets.is_empty() {
        crate::warn!("Nessun disco interno visto dal firmware. Se c'è un SSD NVMe, il firmware");
        crate::warn!("potrebbe non supportarlo: serve un aggiornamento del BIOS con il supporto NVMe.");
        wait_key_or(20);
        return;
    }
    for (i, d) in targets.iter().enumerate() {
        let p = d.device_path();
        let content = match read_gpt(d) {
            Some(parts) if !parts.is_empty() => {
                let names: Vec<String> =
                    parts.iter().map(|p| if p.name.is_empty() { String::from("senza nome") } else { p.name.clone() }).collect();
                format!("{} partizioni GPT: {}", parts.len(), names.join(", "))
            }
            Some(_) => String::from("GPT vuota"),
            None => {
                let mut b = vec![0u8; d.block_size() as usize];
                let mbr = d.read(0, &mut b).is_ok() && b[510] == 0x55 && b[511] == 0xaa;
                String::from(if mbr { "partizioni MBR (o dati) presenti" } else { "vuoto" })
            }
        };
        crate::kprintln!(
            "  \x1b[1m{}\x1b[0m) {} da {} (blocchi da {} byte) - {}",
            i + 1,
            disk_kind(&p),
            human(d.bytes()),
            d.block_size(),
            content
        );
    }
    let target = if targets.len() == 1 {
        targets[0]
    } else {
        crate::kprintln!("\nScegli il disco (1-{}), Esc per annullare:", targets.len());
        let Some(k) = wait_choice(|c| c.to_digit(10).is_some_and(|d| d >= 1 && (d as usize) <= targets.len())) else {
            crate::warn!("Installazione annullata");
            return;
        };
        targets[k.to_digit(10).unwrap() as usize - 1]
    };
    crate::kprintln!(
        "\n\x1b[1;93mInstallare all.llm sul disco {} da {}? TUTTI I DATI DEL DISCO VERRANNO CANCELLATI.\x1b[0m",
        disk_kind(&target.device_path()),
        human(target.bytes())
    );
    crate::kprintln!("Premi \x1b[1mS\x1b[0m per confermare, \x1b[1mN\x1b[0m o Esc per annullare (5 minuti).");
    match wait_choice(|c| matches!(c, 's' | 'S' | 'n' | 'N')) {
        Some('s') | Some('S') => {}
        _ => {
            crate::warn!("Installazione annullata: il disco non è stato toccato");
            return;
        }
    }
    match do_install(&boot, &target) {
        Ok(msg) => {
            crate::ok!("{}", msg);
            crate::kprintln!("\n\x1b[1;92mInstallazione completata.\x1b[0m Togli la chiavetta: riavvio tra 15 secondi (o premi un tasto).");
            wait_key_or(15);
            crate::vivo::set_reason(format_args!("installazione completata"));
            crate::power::reboot();
        }
        Err(e) => {
            crate::warn!("Installazione non riuscita: {}", e);
            wait_key_or(30);
        }
    }
}

/// Attende un tasto che soddisfa `ok` (al massimo 5 minuti). `None` con Esc o allo scadere.
fn wait_choice(ok: impl Fn(char) -> bool) -> Option<char> {
    efi::flush_keys();
    for _ in 0..(300 * 20) {
        if let Some(c) = efi::read_key() {
            if c == '\x1b' {
                return None;
            }
            if ok(c) {
                return Some(c);
            }
        }
        efi::stall_us(50_000);
    }
    None
}

fn wait_key_or(secs: u64) {
    efi::flush_keys();
    for _ in 0..secs * 20 {
        if efi::read_key().is_some() {
            return;
        }
        efi::stall_us(50_000);
    }
}

fn do_install(src: &Block, dst: &Block) -> Result<String, String> {
    let sbs = src.block_size();
    let dbs = dst.block_size();
    let esp_bytes = src.bytes();
    if esp_bytes % sbs != 0 || esp_bytes > (1 << 30) {
        return Err(format!("partizione della chiavetta di dimensione inattesa ({} byte)", esp_bytes));
    }
    let mib = 1u64 << 20;
    let align = |x: u64| x.div_ceil(mib / dbs) * (mib / dbs);
    let esp_first = mib / dbs;
    let esp_last = esp_first + esp_bytes.div_ceil(dbs) - 1;
    let sys_first = align(esp_last + 1);
    let sys_last = sys_first + SYS_SIZE / dbs - 1;
    let data_first = align(sys_last + 1);
    let entry_blocks = (128 * 128) / dbs;
    let last_usable = dst.blocks() - 2 - entry_blocks;
    let data_last = (last_usable + 1) / (mib / dbs) * (mib / dbs) - 1;
    if data_last <= data_first {
        return Err(String::from("disco troppo piccolo"));
    }

    // 1) Copia della partizione EFI, con verifica.
    crate::info!("Copia della partizione di avvio ({} MiB) ...", esp_bytes >> 20);
    let chunk = mib as usize;
    let buf = page_buffer(chunk);
    let mut sha_src = Sha256::new();
    let serial = random_u64() as u32;
    let mut done = 0u64;
    let mut last_pct = 0;
    while done < esp_bytes {
        let n = ((esp_bytes - done) as usize).min(chunk);
        let part = &mut buf[..n];
        src.read(done / sbs, part).map_err(|e| format!("lettura dalla chiavetta (errore UEFI {:#x})", e))?;
        if done == 0 {
            // Numero di serie del volume nuovo (FAT32: settore di avvio e copia di riserva).
            for off in [0x43usize, 6 * 512 + 0x43] {
                if part.len() > off + 4 && part[off - 0x43 + 510] == 0x55 {
                    part[off..off + 4].copy_from_slice(&serial.to_le_bytes());
                }
            }
        }
        sha_src.update(part);
        // L'ultimo pezzo si completa con zeri fino al blocco del disco di destinazione.
        let padded = n.div_ceil(dbs as usize) * dbs as usize;
        buf[n..padded].fill(0);
        dst.write(esp_first + done / dbs, &buf[..padded]).map_err(|e| format!("scrittura sull'SSD (errore UEFI {:#x})", e))?;
        done += n as u64;
        let pct = done * 100 / esp_bytes;
        if pct >= last_pct + 25 {
            last_pct = pct;
            crate::info!("  {}%", pct);
        }
    }
    let _ = dst.flush();
    let mut sha_dst = Sha256::new();
    done = 0;
    while done < esp_bytes {
        let n = ((esp_bytes - done) as usize).min(chunk);
        let padded = n.div_ceil(dbs as usize) * dbs as usize;
        dst.read(esp_first + done / dbs, &mut buf[..padded]).map_err(|e| format!("rilettura dall'SSD (errore UEFI {:#x})", e))?;
        sha_dst.update(&buf[..n]);
        done += n as u64;
    }
    let (a, b) = (sha_src.finish(), sha_dst.finish());
    if a != b {
        return Err(String::from("la copia sull'SSD non corrisponde all'originale (SHA-256 diverso)"));
    }
    crate::ok!("Partizione di avvio copiata e verificata (SHA-256 {})", &sha256::hex(&a)[..16]);

    // 2) Partizione sistema: intestazione con i posti vuoti. 3) Inizio della partizione dati azzerato.
    buf.fill(0);
    let hdr = SysHeader::default().to_bytes();
    buf[..HEADER_SIZE].copy_from_slice(&hdr);
    dst.write(sys_first, &buf[..chunk]).map_err(|e| format!("scrittura della partizione sistema (errore UEFI {:#x})", e))?;
    buf.fill(0);
    dst.write(data_first, &buf[..chunk]).map_err(|e| format!("scrittura della partizione dati (errore UEFI {:#x})", e))?;
    free_buffer(buf);

    // 4) Tabella delle partizioni.
    let esp_guid = random_guid();
    let parts = [
        GptPart { type_guid: ESP_TYPE, unique: esp_guid, first: esp_first, last: esp_last, name: String::from("EFI all.llm") },
        GptPart { type_guid: SYS_TYPE, unique: random_guid(), first: sys_first, last: sys_last, name: String::from("all.llm sistema") },
        GptPart { type_guid: DATA_TYPE, unique: random_guid(), first: data_first, last: data_last, name: String::from("all.llm dati") },
    ];
    write_gpt(dst, &parts)?;
    dst.flush().map_err(|e| format!("svuotamento della cache del disco (errore UEFI {:#x})", e))?;
    crate::ok!(
        "Partizioni: avvio {} MiB, sistema {} MiB, dati {}",
        esp_bytes >> 20,
        SYS_SIZE >> 20,
        human((data_last - data_first + 1) * dbs)
    );

    // 5) Voce di avvio del firmware, in cima all'ordine di avvio.
    let entry = boot_entry(&parts[0], esp_guid);
    Ok(match entry {
        Ok(n) => format!("Voce di avvio Boot{:04X} \"all.llm\" creata e messa per prima", n),
        Err(e) => format!("Voce di avvio non creata ({}): il firmware dovrebbe trovare comunque \\EFI\\BOOT\\BOOTX64.EFI", e),
    })
}

/// Crea (o aggiorna) la voce di avvio "all.llm" e la mette in cima a BootOrder.
fn boot_entry(esp: &GptPart, esp_guid: Guid) -> Result<u16, String> {
    // Percorso "corto": partizione (HD) + file. Il firmware trova il disco dal GUID.
    let mut path = Vec::new();
    path.extend_from_slice(&[4, 1, 42, 0]);
    path.extend_from_slice(&1u32.to_le_bytes());
    path.extend_from_slice(&esp.first.to_le_bytes());
    path.extend_from_slice(&(esp.last - esp.first + 1).to_le_bytes());
    path.extend_from_slice(&guid_bytes(&esp_guid));
    path.extend_from_slice(&[2, 2]);
    let file: Vec<u16> = "\\EFI\\BOOT\\BOOTX64.EFI".encode_utf16().chain(core::iter::once(0)).collect();
    let flen = 4 + file.len() * 2;
    path.extend_from_slice(&[4, 4]);
    path.extend_from_slice(&(flen as u16).to_le_bytes());
    for c in &file {
        path.extend_from_slice(&c.to_le_bytes());
    }
    path.extend_from_slice(&[0x7f, 0xff, 4, 0]);
    let mut opt = Vec::new();
    opt.extend_from_slice(&1u32.to_le_bytes()); // LOAD_OPTION_ACTIVE
    opt.extend_from_slice(&(path.len() as u16).to_le_bytes());
    for c in "all.llm".encode_utf16().chain(core::iter::once(0)) {
        opt.extend_from_slice(&c.to_le_bytes());
    }
    opt.extend_from_slice(&path);

    // Numero: quello di una voce "all.llm" esistente, altrimenti il primo libero.
    let mut num = None;
    let mut free = None;
    for n in 0u16..0x100 {
        match efi::get_variable(&format!("Boot{:04X}", n), &efi::GLOBAL_VARIABLE_GUID) {
            Some(v) if v.len() > 6 => {
                let desc: Vec<u16> =
                    v[6..].chunks(2).map(|c| u16::from_le_bytes([c[0], c.get(1).copied().unwrap_or(0)])).take_while(|&c| c != 0).collect();
                if String::from_utf16_lossy(&desc) == "all.llm" {
                    num = Some(n);
                    break;
                }
            }
            Some(_) => {}
            None => {
                if free.is_none() {
                    free = Some(n);
                }
            }
        }
    }
    let n = num.or(free).ok_or_else(|| String::from("nessun numero libero"))?;
    let attrs = efi::VAR_NON_VOLATILE | efi::VAR_BOOTSERVICE_ACCESS | efi::VAR_RUNTIME_ACCESS;
    efi::set_variable(&format!("Boot{:04X}", n), &efi::GLOBAL_VARIABLE_GUID, attrs, &opt)
        .map_err(|e| format!("errore UEFI {:#x}", e))?;
    let mut order: Vec<u16> = efi::get_variable("BootOrder", &efi::GLOBAL_VARIABLE_GUID)
        .map(|v| v.chunks(2).filter(|c| c.len() == 2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        .unwrap_or_default();
    order.retain(|&x| x != n);
    order.insert(0, n);
    let bytes: Vec<u8> = order.iter().flat_map(|x| x.to_le_bytes()).collect();
    efi::set_variable("BootOrder", &efi::GLOBAL_VARIABLE_GUID, attrs, &bytes).map_err(|e| format!("BootOrder: errore UEFI {:#x}", e))?;
    Ok(n)
}

// ---------------------------------------------------------------------------
// Dopo l'uscita dal firmware: aggiornamenti dalla rete (driver NVMe proprio)
// ---------------------------------------------------------------------------

use crate::drivers::nvme::Nvme;
use spin::Mutex;

struct SysDisk {
    nvme: Nvme,
    /// Primo blocco della partizione sistema e numero di blocchi.
    first: u64,
    blocks: u64,
    header: SysHeader,
    /// Partizione dati con l'archivio dei modelli.
    data: Option<DataPart>,
    /// Partizione EFI (primo e ultimo blocco), con il kernel di base.
    esp: Option<(u64, u64)>,
}

static SYSTEM: Mutex<Option<SysDisk>> = Mutex::new(None);
/// Firme Secure Boot dei kernel installati (JSON per /api/sistema), calcolato all'avvio e
/// dopo ogni aggiornamento.
static SIGNATURES: Mutex<String> = Mutex::new(String::new());

/// La partizione EFI vista a byte (per `fat32`): letture e scritture allineate ai blocchi
/// dell'SSD (quelle parziali rileggono e riscrivono il blocco).
struct EspIo<'a> {
    n: &'a mut Nvme,
    first: u64,
    blocks: u64,
}

impl crate::fat32::Disk for EspIo<'_> {
    fn read(&mut self, off: u64, buf: &mut [u8]) -> Result<(), String> {
        let bs = self.n.lba_size;
        let (a, b) = (off / bs, (off + buf.len() as u64).div_ceil(bs));
        if b > self.blocks {
            return Err(String::from("lettura oltre la partizione EFI"));
        }
        if off % bs == 0 && buf.len() as u64 % bs == 0 {
            return self.n.read(self.first + a, buf);
        }
        let mut tmp = vec![0u8; ((b - a) * bs) as usize];
        self.n.read(self.first + a, &mut tmp)?;
        let o = (off - a * bs) as usize;
        buf.copy_from_slice(&tmp[o..o + buf.len()]);
        Ok(())
    }
    fn write(&mut self, off: u64, data: &[u8]) -> Result<(), String> {
        let bs = self.n.lba_size;
        let (a, b) = (off / bs, (off + data.len() as u64).div_ceil(bs));
        if b > self.blocks {
            return Err(String::from("scrittura oltre la partizione EFI"));
        }
        if off % bs == 0 && data.len() as u64 % bs == 0 {
            return self.n.write(self.first + a, data);
        }
        let mut tmp = vec![0u8; ((b - a) * bs) as usize];
        self.n.read(self.first + a, &mut tmp)?;
        let o = (off - a * bs) as usize;
        tmp[o..o + data.len()].copy_from_slice(data);
        self.n.write(self.first + a, &tmp)
    }
    fn flush(&mut self) -> Result<(), String> {
        self.n.flush()
    }
}

const BASE_PATH: [&str; 3] = ["EFI", "BOOT", "BOOTX64.EFI"];

fn esp_io(sd: &mut SysDisk) -> Result<EspIo<'_>, String> {
    let (first, last) = sd.esp.ok_or("partizione EFI non trovata sull'SSD")?;
    Ok(EspIo { n: &mut sd.nvme, first, blocks: last - first + 1 })
}

/// Il kernel di base (`\EFI\BOOT\BOOTX64.EFI` della partizione EFI dell'SSD).
pub fn base_read() -> Result<Vec<u8>, String> {
    with_system(|sd| {
        let mut io = esp_io(sd)?;
        let fs = crate::fat32::Fat32::open(&mut io)?;
        let e = fs.find(&mut io, &BASE_PATH)?;
        fs.read_file(&mut io, &e)
    })
}

/// Kernel di un posto (0 = A, 1 = B), se c'è.
fn slot_read(slot: usize) -> Option<Vec<u8>> {
    with_system(|sd| {
        let s = &sd.header.slots[slot];
        if s.len == 0 {
            return Ok(None);
        }
        let bs = sd.nvme.lba_size;
        let mut buf = vec![0u8; s.len.div_ceil(bs) as usize * bs as usize];
        sd.nvme.read(sd.first + SLOT_OFFSET[slot] / bs, &mut buf)?;
        buf.truncate(s.len as usize);
        Ok(Some(buf))
    })
    .ok()
    .flatten()
}

/// Con Secure Boot attivo un kernel nuovo deve essere firmato con lo stesso certificato del
/// kernel di base, che il firmware ha accettato: altrimenti non partirebbe.
fn check_signature(new: &[u8]) -> Result<(), String> {
    if !crate::secureboot::active() {
        return Ok(());
    }
    let base = base_read()?;
    let Some(have) = crate::secureboot::signer_cert(&base) else {
        return Err(String::from("il kernel di base non ha una firma Secure Boot da confrontare"));
    };
    match crate::secureboot::signer_cert(new) {
        None => Err(String::from("kernel senza firma Secure Boot: con Secure Boot attivo il firmware non lo avvierebbe")),
        Some(c) if c != have => Err(format!(
            "kernel firmato da «{}», il kernel di base da «{}»: con Secure Boot attivo il firmware potrebbe rifiutarlo",
            crate::secureboot::cert_name(c),
            crate::secureboot::cert_name(have)
        )),
        Some(_) => Ok(()),
    }
}

/// Firme dei kernel installati: certificato del kernel di base e dei posti A e B, e se il
/// kernel di base e il posto A (se c'è) hanno lo stesso: pronti per Secure Boot. Il posto B
/// conta solo per una prova, e con Secure Boot attivo una prova non firmata non si scrive.
fn update_signatures() {
    let base = base_read().ok();
    let slots = [slot_read(0), slot_read(1)];
    let cert = |k: &Option<Vec<u8>>| k.as_ref().and_then(|d| crate::secureboot::signer_cert(d).map(<[u8]>::to_vec));
    let bc = cert(&base);
    let sc = [cert(&slots[0]), cert(&slots[1])];
    let name = |c: &Option<Vec<u8>>| c.as_ref().map_or(String::from("null"), |c| format!("\"{}\"", crate::net::http::json_escape(&crate::secureboot::cert_name(c))));
    let ready = bc.is_some() && (slots[0].is_none() || sc[0] == bc);
    // Il certificato del kernel di base è nella lista db del firmware: Secure Boot si può
    // accendere (con Secure Boot attivo è vero per forza).
    let in_db = bc.as_ref().is_some_and(|c| crate::secureboot::in_db(c));
    *SIGNATURES.lock() = format!(
        "{{\"base\":{},\"a\":{},\"b\":{},\"pronti\":{},\"nella_db\":{}}}",
        if base.is_some() { name(&bc) } else { String::from("null") },
        if slots[0].is_some() { name(&sc[0]) } else { String::from("null") },
        if slots[1].is_some() { name(&sc[1]) } else { String::from("null") },
        ready,
        in_db
    );
}

/// Scrive un kernel nuovo come kernel di base nella partizione EFI (sostituzione sicura del
/// file), poi lo rilegge e ne verifica lo SHA-256.
pub fn write_base(data: &[u8]) -> Result<(), String> {
    if data.len() as u64 > SLOT_MAX || data.len() < 4096 || &data[0..2] != b"MZ" {
        return Err(String::from("non sembra un kernel UEFI valido"));
    }
    check_signature(data)?;
    with_system(|sd| {
        let mut io = esp_io(sd)?;
        let fs = crate::fat32::Fat32::open(&mut io)?;
        let e = fs.find(&mut io, &BASE_PATH)?;
        fs.replace(&mut io, &e, data)?;
        let e = fs.find(&mut io, &BASE_PATH)?;
        let back = fs.read_file(&mut io, &e)?;
        let (mut a, mut b) = (Sha256::new(), Sha256::new());
        a.update(&back);
        b.update(data);
        if back.len() != data.len() || a.finish() != b.finish() {
            return Err(String::from("la rilettura del kernel di base non corrisponde"));
        }
        Ok(())
    })?;
    update_signatures();
    Ok(())
}
/// Primo SSD vuoto (senza tabella delle partizioni), tenuto solo se non c'è il disco di
/// sistema: per la prova dell'IOMMU nelle macchine virtuali (si legge soltanto il blocco 0).
/// I dischi con delle partizioni (Windows, dati dell'utente) non si usano mai.
static SPARE: Mutex<Option<Nvme>> = Mutex::new(None);
static KEY: Mutex<Option<Vec<u8>>> = Mutex::new(None);
static NONCE: Mutex<String> = Mutex::new(String::new());
static UPDATE: Mutex<String> = Mutex::new(String::new());

/// Chiave degli aggiornamenti (file `\allm\chiave`, esadecimale).
pub fn set_key(hex: &[u8]) {
    let t: Vec<u8> = hex.iter().copied().filter(|c| c.is_ascii_hexdigit()).collect();
    if t.len() < 32 || t.len() % 2 != 0 {
        return;
    }
    let key: Vec<u8> = t.chunks(2).map(|c| u8::from_str_radix(core::str::from_utf8(c).unwrap(), 16).unwrap()).collect();
    *KEY.lock() = Some(key);
    new_nonce();
}

fn new_nonce() {
    *NONCE.lock() = format!("{:016x}{:016x}", random_u64(), random_u64());
}

pub fn set_update_status(s: &str) {
    *UPDATE.lock() = String::from(s);
}

/// Verifica la firma HMAC-SHA256 di `msg|nonce`; il numero monouso poi cambia.
pub fn verify(msg: &str, firma: &str) -> Result<(), String> {
    let key = KEY.lock().clone().ok_or_else(|| String::from("aggiornamenti dalla rete non abilitati (manca \\allm\\chiave)"))?;
    let nonce = NONCE.lock().clone();
    let want = sha256::hex(&sha256::hmac(&key, format!("{}|{}", msg, nonce).as_bytes()));
    let got = firma.trim().to_ascii_lowercase();
    // Confronto a tempo costante.
    let diff = want.bytes().zip(got.bytes()).fold(want.len() ^ got.len(), |acc, (a, b)| acc | (a ^ b) as usize);
    if diff != 0 {
        return Err(String::from("firma non valida"));
    }
    new_nonce();
    Ok(())
}

/// C'è un SSD con la partizione sistema di all.llm (anche se si è partiti dalla chiavetta).
pub fn has_system() -> bool {
    SYSTEM.lock().is_some()
}

fn with_system<R>(f: impl FnOnce(&mut SysDisk) -> Result<R, String>) -> Result<R, String> {
    let mut g = SYSTEM.lock();
    let sd = g.as_mut().ok_or_else(|| String::from("nessun SSD con all.llm installato"))?;
    f(sd)
}

/// Cerca i dischi NVMe e la partizione sistema di all.llm.
pub fn init_disks(pci: &crate::pci::Pci, devs: &[crate::pci::PciDevice]) {
    for d in devs {
        let mut n = match Nvme::new(pci, d) {
            Ok(n) => n,
            Err(e) => {
                crate::warn!("NVMe {:02x}:{:02x}.{}: {}", d.bus, d.dev, d.func, e);
                continue;
            }
        };
        let bs = n.lba_size;
        crate::ok!("NVMe {}: {} da {} (blocchi da {} byte)", n.pci, n.model, human(n.blocks * bs), bs);
        let parts = parse_gpt(bs as usize, |lba, buf| n.read(lba, buf).is_ok());
        let Some(sys) = parts.as_ref().and_then(|p| p.iter().find(|p| p.type_guid == SYS_TYPE)).cloned() else {
            crate::info!("Nessuna partizione sistema di all.llm su questo disco");
            let mut spare = SPARE.lock();
            if spare.is_none() && parts.as_ref().is_none_or(|p| p.is_empty()) {
                *spare = Some(n);
            }
            continue;
        };
        let mut hb = vec![0u8; HEADER_SIZE.max(bs as usize)];
        let mut header = None;
        for at in [0, HEADER_BACKUP / bs] {
            if header.is_none() && n.read(sys.first + at, &mut hb).is_ok() {
                header = SysHeader::parse(&hb);
            }
        }
        let Some(header) = header else {
            crate::warn!("Partizione sistema senza intestazione valida");
            continue;
        };
        for (i, sl) in header.slots.iter().enumerate() {
            crate::info!(
                "Posto {}: {}",
                ["A (definitivo)", "B (prova)"][i],
                if sl.len == 0 { String::from("vuoto") } else { format!("{} ({} KiB)", sl.version, sl.len >> 10) }
            );
        }
        if KEY.lock().is_some() {
            crate::ok!("Aggiornamenti dalla rete abilitati (firma con la chiave installata)");
        }
        let data = parts.as_ref().and_then(|p| p.iter().find(|p| p.type_guid == DATA_TYPE)).cloned().and_then(|d| {
            let dp = DataPart::open(&mut n, d.first, (d.last - d.first + 1) * bs)?;
            dp.publish();
            Some(dp)
        });
        *SPARE.lock() = None;
        let esp = parts.as_ref().and_then(|p| p.iter().find(|p| p.type_guid == ESP_TYPE)).map(|p| (p.first, p.last));
        *SYSTEM.lock() = Some(SysDisk { nvme: n, first: sys.first, blocks: sys.last - sys.first + 1, header, data, esp });
        update_signatures();
        if crate::secureboot::active() {
            crate::ok!("Secure Boot attivo: gli aggiornamenti si accettano solo firmati con il certificato del kernel di base");
        }
        match load_firmware() {
            Ok(f) if !f.is_empty() => crate::ok!(
                "Firmware salvati sull'SSD: {} ({} KiB, SHA-256 verificati)",
                f.len(),
                f.iter().map(|(_, d)| d.len()).sum::<usize>() >> 10
            ),
            Ok(_) => {}
            Err(e) => crate::warn!("Firmware sull'SSD: {}", e),
        }
        return;
    }
}

/// Prova dell'IOMMU: legge il blocco 0 di un SSD direttamente all'indirizzo fisico `phys`
/// (il disco di sistema, altrimenti un SSD vuoto). Restituisce il controller usato.
pub fn probe_read(phys: u64) -> Result<String, String> {
    let read = |n: &mut Nvme| {
        let bytes = n.lba_size as usize;
        n.read_phys(&[crate::drivers::nvme::Io { lba: 0, phys, bytes }]).map(|_| n.pci.clone())
    };
    if let Some(sd) = SYSTEM.lock().as_mut() {
        return read(&mut sd.nvme);
    }
    match SPARE.lock().as_mut() {
        Some(n) => read(n),
        None => Err(String::from("nessun SSD di all.llm o vuoto (i dischi con dati non si usano)")),
    }
}

/// Scrive un kernel nel posto `slot` (0 = A, 1 = B). Con `prova` il posto B
/// verrà avviato una volta sola al prossimo riavvio.
pub fn write_slot(slot: usize, data: &[u8], version: &str, prova: Option<u32>) -> Result<(), String> {
    if data.len() as u64 > SLOT_MAX || data.len() < 4096 || &data[0..2] != b"MZ" {
        return Err(String::from("non sembra un kernel UEFI valido"));
    }
    check_signature(data)?;
    with_system(|sd| {
        let bs = sd.nvme.lba_size;
        if (SLOT_OFFSET[1] + SLOT_MAX) / bs > sd.blocks {
            return Err(String::from("partizione sistema troppo piccola"));
        }
        let mut buf = data.to_vec();
        buf.resize(data.len().div_ceil(bs as usize) * bs as usize, 0);
        sd.nvme.write(sd.first + SLOT_OFFSET[slot] / bs, &buf)?;
        sd.nvme.flush()?;
        // Rilettura e verifica prima di aggiornare l'intestazione.
        let mut back = vec![0u8; buf.len()];
        sd.nvme.read(sd.first + SLOT_OFFSET[slot] / bs, &mut back)?;
        let mut h = Sha256::new();
        h.update(&back[..data.len()]);
        let got = h.finish();
        let mut h = Sha256::new();
        h.update(data);
        if got != h.finish() {
            return Err(String::from("la rilettura dall'SSD non corrisponde"));
        }
        let mut hdr = sd.header.clone();
        hdr.slots[slot] = Slot {
            len: data.len() as u64,
            sha256: got,
            version: version.chars().take(31).filter(|c| c.is_ascii()).collect(),
            unix: crate::sysinfo::unix_now(),
        };
        match prova {
            Some(t) => {
                hdr.flags |= FLAG_PROVA;
                hdr.prova_secondi = t;
            }
            None => {
                hdr.flags &= !FLAG_PROVA;
                hdr.tentativi = 0;
            }
        }
        put_header(sd, &hdr)?;
        sd.header = hdr;
        Ok(())
    })
}

/// Scrive l'intestazione della partizione sistema: prima la copia di riserva, poi la principale.
fn put_header(sd: &mut SysDisk, hdr: &SysHeader) -> Result<(), String> {
    let bs = sd.nvme.lba_size as usize;
    let mut hb = hdr.to_bytes();
    hb.resize(HEADER_SIZE.max(bs), 0);
    sd.nvme.write(sd.first + HEADER_BACKUP / bs as u64, &hb)?;
    sd.nvme.flush()?;
    sd.nvme.write(sd.first, &hb)?;
    sd.nvme.flush()
}

// Archivio dei firmware (per ora quelli della GPU AMD) nella partizione
// sistema, dopo i due posti del kernel: intestazione di 4 KiB ("ALLMFW01",
// numero, CRC32, voci da 80 byte: nome, posizione, lunghezza, SHA-256), poi i dati.
pub const FW_OFFSET: u64 = 65 << 20;
pub const FW_MAX: u64 = 16 << 20;
const FW_MAGIC: &[u8; 8] = b"ALLMFW01";
const FW_ENTRY: usize = 80;

fn fw_check(sd: &SysDisk) -> Result<u64, String> {
    let bs = sd.nvme.lba_size;
    if (FW_OFFSET + FW_MAX) / bs > sd.blocks {
        return Err(String::from("partizione sistema troppo piccola per i firmware"));
    }
    Ok(bs)
}

/// Salva i firmware sull'SSD (sostituisce quelli presenti). Restituisce i byte scritti.
pub fn save_firmware(files: &[(String, Vec<u8>)]) -> Result<usize, String> {
    if files.is_empty() || files.len() > (HEADER_SIZE - 16) / FW_ENTRY {
        return Err(String::from("numero di firmware non valido"));
    }
    with_system(|sd| {
        let bs = fw_check(sd)? as usize;
        let mut img = vec![0u8; HEADER_SIZE];
        img[0..8].copy_from_slice(FW_MAGIC);
        img[8..12].copy_from_slice(&(files.len() as u32).to_le_bytes());
        for (i, (name, data)) in files.iter().enumerate() {
            if name.len() > 40 {
                return Err(format!("nome troppo lungo: {}", name));
            }
            let off = img.len();
            img.extend_from_slice(data);
            img.resize(img.len().div_ceil(bs) * bs, 0);
            let mut h = Sha256::new();
            h.update(data);
            let e = 16 + i * FW_ENTRY;
            img[e..e + name.len()].copy_from_slice(name.as_bytes());
            img[e + 40..e + 44].copy_from_slice(&(off as u32).to_le_bytes());
            img[e + 44..e + 48].copy_from_slice(&(data.len() as u32).to_le_bytes());
            img[e + 48..e + 80].copy_from_slice(&h.finish());
        }
        if img.len() as u64 > FW_MAX {
            return Err(format!("firmware troppo grandi: {} KiB", img.len() >> 10));
        }
        let crc = crc32(&img[16..HEADER_SIZE]);
        img[12..16].copy_from_slice(&crc.to_le_bytes());
        // Prima i dati, l'intestazione per ultima.
        let lba = sd.first + FW_OFFSET / bs as u64;
        sd.nvme.write(lba + (HEADER_SIZE / bs) as u64, &img[HEADER_SIZE..])?;
        sd.nvme.flush()?;
        sd.nvme.write(lba, &img[..HEADER_SIZE])?;
        sd.nvme.flush()?;
        Ok(img.len())
    })?;
    // Rilettura: ogni file deve tornare identico.
    let back = load_firmware()?;
    if back.len() != files.len() || back.iter().zip(files).any(|(a, b)| a.0 != b.0 || a.1 != b.1) {
        return Err(String::from("la rilettura dei firmware dall'SSD non corrisponde"));
    }
    Ok(back.iter().map(|(_, d)| d.len()).sum())
}

/// Firmware salvati sull'SSD (vuoto se non ce ne sono), con SHA-256 verificato.
pub fn load_firmware() -> Result<Vec<(String, Vec<u8>)>, String> {
    with_system(|sd| {
        let bs = fw_check(sd)? as usize;
        let lba = sd.first + FW_OFFSET / bs as u64;
        let mut hdr = vec![0u8; HEADER_SIZE.max(bs)];
        sd.nvme.read(lba, &mut hdr)?;
        if &hdr[0..8] != FW_MAGIC {
            return Ok(Vec::new());
        }
        if crc32(&hdr[16..HEADER_SIZE]) != le32(&hdr[12..16]) {
            return Err(String::from("intestazione dei firmware danneggiata"));
        }
        let n = le32(&hdr[8..12]) as usize;
        if n > (HEADER_SIZE - 16) / FW_ENTRY {
            return Err(String::from("intestazione dei firmware non valida"));
        }
        let mut out = Vec::new();
        for i in 0..n {
            let e = &hdr[16 + i * FW_ENTRY..16 + (i + 1) * FW_ENTRY];
            let name_len = e[..40].iter().position(|&c| c == 0).unwrap_or(40);
            let name = String::from_utf8_lossy(&e[..name_len]).into_owned();
            let off = le32(&e[40..44]) as u64;
            let len = le32(&e[44..48]) as usize;
            if off % bs as u64 != 0 || off + len as u64 > FW_MAX || off < HEADER_SIZE as u64 {
                return Err(format!("{}: posizione non valida", name));
            }
            let mut buf = vec![0u8; len.div_ceil(bs) * bs];
            sd.nvme.read(lba + off / bs as u64, &mut buf)?;
            buf.truncate(len);
            let mut h = Sha256::new();
            h.update(&buf);
            if h.finish()[..] != e[48..80] {
                return Err(format!("{}: SHA-256 diverso", name));
            }
            out.push((name, buf));
        }
        Ok(out)
    })
}

/// Toglie i firmware dall'SSD (l'avvio automatico della GPU si ferma).
pub fn forget_firmware() -> Result<(), String> {
    with_system(|sd| {
        let bs = fw_check(sd)? as usize;
        let zero = vec![0u8; HEADER_SIZE.max(bs)];
        sd.nvme.write(sd.first + FW_OFFSET / bs as u64, &zero)?;
        sd.nvme.flush()
    })
}

// ---------------------------------------------------------------------------
// Archivio dei modelli nella partizione dati
// ---------------------------------------------------------------------------
// All'inizio della partizione due copie della tabella dei file (64 KiB l'una): vale la
// copia integra (CRC32) con il numero di sequenza più alto e ogni modifica scrive l'altra,
// così un'interruzione durante la scrittura lascia valida la tabella precedente. I file
// stanno da 1 MiB in poi, ognuno contiguo e allineato a 1 MiB; un file entra nella tabella
// solo a scaricamento finito e verificato.
//
// Tabella: "ALLMDAT1", CRC32 dei byte 12.., sequenza (u64), numero di file (u32), poi da
// 64 voci da 256 byte: nome (160 byte), posizione e lunghezza in byte (u64), SHA-256,
// ora dello scaricamento (u64).

const ARC_MAGIC: &[u8; 8] = b"ALLMDAT1";
const ARC_TABLE: usize = 64 << 10;
const ARC_HEAD: usize = 64;
const ARC_ENTRY: usize = 256;
const ARC_NAME: usize = 160;
const ARC_MAX: usize = (ARC_TABLE - ARC_HEAD) / ARC_ENTRY;
const ARC_START: u64 = 1 << 20;
const ARC_ALIGN: u64 = 1 << 20;
/// Pagine DMA per le letture di righe (tabella a n-grammi di Qwen4): una per riga.
const ROW_PAGES: usize = 64;

#[derive(Clone)]
pub struct ArcFile {
    pub name: String,
    /// Posizione del file nella partizione dati e lunghezza (byte).
    pub off: u64,
    pub len: u64,
    pub sha256: [u8; 32],
    pub unix: u64,
}

struct DataPart {
    /// Primo blocco e dimensione della partizione (byte).
    first: u64,
    bytes: u64,
    seq: u64,
    files: Vec<ArcFile>,
    /// Spazio prenotato da uno scaricamento in corso.
    /// Spazi prenotati per i file in scrittura (posizione, byte): più d'uno insieme (un modello
    /// che si scarica mentre si salvano gli account o le app).
    reserved: Vec<(u64, u64)>,
    /// Pagine DMA per le letture di righe.
    rows: u64,
}

/// File di sistema dell'archivio (firmware NVIDIA, impostazioni, cache KV delle
/// conversazioni): non compaiono fra i file.
pub fn arc_hidden(name: &str) -> bool {
    name.starts_with("nvidia/") || name.starts_with("impostazioni/") || name.starts_with("cache/")
}

fn arc_parse(b: &[u8]) -> Option<(u64, Vec<ArcFile>)> {
    if b.len() < ARC_TABLE || &b[0..8] != ARC_MAGIC || crc32(&b[12..ARC_TABLE]) != le32(&b[8..12]) {
        return None;
    }
    let seq = le64(&b[12..20]);
    let n = le32(&b[20..24]) as usize;
    if n > ARC_MAX {
        return None;
    }
    let mut files = Vec::with_capacity(n);
    for i in 0..n {
        let e = &b[ARC_HEAD + i * ARC_ENTRY..ARC_HEAD + (i + 1) * ARC_ENTRY];
        let nl = e[..ARC_NAME].iter().position(|&c| c == 0).unwrap_or(ARC_NAME);
        files.push(ArcFile {
            name: String::from_utf8_lossy(&e[..nl]).into_owned(),
            off: le64(&e[160..168]),
            len: le64(&e[168..176]),
            sha256: e[176..208].try_into().unwrap(),
            unix: le64(&e[208..216]),
        });
    }
    Some((seq, files))
}

fn arc_bytes(seq: u64, files: &[ArcFile]) -> Vec<u8> {
    let mut b = vec![0u8; ARC_TABLE];
    b[0..8].copy_from_slice(ARC_MAGIC);
    b[12..20].copy_from_slice(&seq.to_le_bytes());
    b[20..24].copy_from_slice(&(files.len() as u32).to_le_bytes());
    for (i, f) in files.iter().enumerate() {
        let e = &mut b[ARC_HEAD + i * ARC_ENTRY..ARC_HEAD + (i + 1) * ARC_ENTRY];
        let name = f.name.as_bytes();
        e[..name.len().min(ARC_NAME)].copy_from_slice(&name[..name.len().min(ARC_NAME)]);
        e[160..168].copy_from_slice(&f.off.to_le_bytes());
        e[168..176].copy_from_slice(&f.len.to_le_bytes());
        e[176..208].copy_from_slice(&f.sha256);
        e[208..216].copy_from_slice(&f.unix.to_le_bytes());
    }
    let crc = crc32(&b[12..]);
    b[8..12].copy_from_slice(&crc.to_le_bytes());
    b
}

impl DataPart {
    /// Legge la tabella (vuota se la partizione non è ancora mai stata usata).
    fn open(n: &mut Nvme, first: u64, bytes: u64) -> Option<DataPart> {
        let bs = n.lba_size as usize;
        if bytes < ARC_START * 2 {
            return None;
        }
        let mut best: Option<(u64, Vec<ArcFile>)> = None;
        for copy in 0..2 {
            let mut b = vec![0u8; ARC_TABLE];
            if n.read(first + (copy * ARC_TABLE / bs) as u64, &mut b).is_err() {
                continue;
            }
            if let Some((seq, files)) = arc_parse(&b) {
                if best.as_ref().is_none_or(|(s, _)| seq > *s) {
                    best = Some((seq, files));
                }
            }
        }
        let rows = crate::phys::alloc_zeroed((ROW_PAGES * 4096) as u64, 4096, None)?;
        let (seq, files) = best.unwrap_or((0, Vec::new()));
        let dp = DataPart { first, bytes, seq, files, reserved: Vec::new(), rows };
        let hidden = dp.files.iter().filter(|f| arc_hidden(&f.name)).count();
        crate::ok!(
            "Archivio dei modelli sull'SSD: {} file, {} usati su {}{}",
            dp.files.len() - hidden,
            human(dp.used()),
            human(dp.bytes - ARC_START),
            if hidden > 0 { format!(" (più {} file di sistema: firmware, impostazioni, cache delle conversazioni)", hidden) } else { String::new() }
        );
        for f in dp.files.iter().filter(|f| !arc_hidden(&f.name)) {
            crate::info!("  {} ({})", f.name, human(f.len));
        }
        Some(dp)
    }

    fn used(&self) -> u64 {
        self.files.iter().map(|f| f.len.div_ceil(ARC_ALIGN) * ARC_ALIGN).sum()
    }

    /// Elenco dei file in `http::FILES` (sull'SSD, non in memoria; non quelli di sistema).
    fn publish(&self) {
        let mut fl = crate::net::http::FILES.lock();
        for f in self.files.iter().filter(|f| !arc_hidden(&f.name)) {
            fl.retain(|x| x.name != f.name);
            fl.push(crate::net::http::MemFile {
                name: f.name.clone(),
                addr: 0,
                len: f.len,
                sha256: sha256::hex(&f.sha256),
                disk: Some(f.off),
            });
        }
    }

    /// Primo spazio libero da `len` byte (allineato a 1 MiB).
    fn find_space(&self, len: u64) -> Option<u64> {
        let mut used: Vec<(u64, u64)> = self.files.iter().map(|f| (f.off, f.len)).collect();
        used.extend(self.reserved.iter().copied());
        used.sort_unstable();
        let mut at = ARC_START;
        for (o, l) in used {
            if o >= at && o - at >= len {
                return Some(at);
            }
            at = at.max((o + l).div_ceil(ARC_ALIGN) * ARC_ALIGN);
        }
        (self.bytes >= at && self.bytes - at >= len).then_some(at)
    }

    /// Scrive la tabella nella copia non in uso.
    fn save(&mut self, n: &mut Nvme) -> Result<(), String> {
        let bs = n.lba_size as usize;
        let seq = self.seq + 1;
        let b = arc_bytes(seq, &self.files);
        n.write(self.first + ((seq % 2) as usize * ARC_TABLE / bs) as u64, &b)?;
        n.flush()?;
        self.seq = seq;
        Ok(())
    }
}

fn with_data<R>(f: impl FnOnce(&mut Nvme, &mut DataPart) -> Result<R, String>) -> Result<R, String> {
    with_system(|sd| {
        let dp = sd.data.as_mut().ok_or_else(|| String::from("nessuna partizione dati sull'SSD"))?;
        f(&mut sd.nvme, dp)
    })
}

/// Disco di sistema preso da qualcuno (vedi `mem::busy`).
pub fn busy() -> bool {
    SYSTEM.is_locked()
}

/// C'è l'archivio dei modelli sull'SSD.
pub fn archive_ready() -> bool {
    SYSTEM.lock().as_ref().is_some_and(|sd| sd.data.is_some())
}

/// Blocco dell'SSD (byte): le scritture vanno fatte a multipli.
pub fn archive_block() -> u64 {
    SYSTEM.lock().as_ref().map_or(512, |sd| sd.nvme.lba_size)
}

/// Spazio per un file da `len` byte: restituisce la sua posizione nella partizione.
pub fn archive_reserve(len: u64) -> Result<u64, String> {
    with_data(|_, dp| {
        // Ogni prenotazione diventerà una voce della tabella.
        if dp.files.len() + dp.reserved.len() >= ARC_MAX {
            return Err(format!("l'archivio dell'SSD contiene già {} file", ARC_MAX));
        }
        let at = dp.find_space(len).ok_or_else(|| {
            format!("spazio insufficiente sull'SSD: il file è di {}, liberi {}", human(len), human(dp.bytes - ARC_START - dp.used()))
        })?;
        dp.reserved.push((at, len));
        Ok(at)
    })
}

/// Rinuncia allo spazio prenotato in `off` (scrittura fallita).
pub fn archive_cancel(off: u64) {
    let _ = with_data(|_, dp| {
        dp.reserved.retain(|r| r.0 != off);
        Ok(())
    });
}

/// Scrive `bytes` byte (multiplo del blocco) dalla memoria fisica `phys` alla posizione
/// `at` della partizione dati.
pub fn archive_write(at: u64, phys: u64, bytes: usize) -> Result<(), String> {
    with_data(|n, dp| {
        let bs = n.lba_size;
        if at % bs != 0 || at + bytes as u64 > dp.bytes {
            return Err(String::from("scrittura fuori dalla partizione dati"));
        }
        n.write_phys(&[crate::drivers::nvme::Io { lba: dp.first + at / bs, phys, bytes }])
    })
}

/// Aspetta che le scritture già fatte siano sulla memoria permanente dell'SSD.
pub fn archive_flush() -> Result<(), String> {
    with_data(|n, _| n.flush())
}

/// File scritto e verificato: entra nella tabella (al posto di uno con lo stesso nome, e del
/// segnaposto di uno scaricamento che cominciava nello stesso punto, vedi `net::ripresa`).
pub fn archive_commit(name: &str, off: u64, len: u64, sha: [u8; 32]) -> Result<(), String> {
    with_data(|n, dp| {
        n.flush()?;
        dp.reserved.retain(|r| r.0 != off);
        dp.files.retain(|f| f.name != name && f.off != off);
        let name = String::from(&name[..name.floor_char_boundary(ARC_NAME)]);
        dp.files.push(ArcFile { name, off, len, sha256: sha, unix: crate::sysinfo::unix_now() });
        dp.save(n)
    })
}

/// Toglie un file dall'archivio (lo spazio torna libero).
pub fn archive_delete(name: &str) -> Result<(), String> {
    with_data(|n, dp| {
        let before = dp.files.len();
        dp.files.retain(|f| f.name != name);
        if dp.files.len() == before {
            return Err(format!("{} non è nell'archivio dell'SSD", name));
        }
        dp.save(n)
    })
}

/// Legge `bytes` byte del file che comincia alla posizione `off` della partizione, dal suo
/// byte `pos` (multiplo del blocco), nella memoria fisica `phys`. `bytes` viene arrotondato
/// al blocco: la memoria deve avere spazio.
pub fn archive_read(off: u64, pos: u64, phys: u64, bytes: u64) -> Result<(), String> {
    with_data(|n, dp| {
        let bs = n.lba_size;
        let len = bytes.div_ceil(bs) * bs;
        if pos % bs != 0 || off + pos + len > dp.bytes {
            return Err(String::from("lettura fuori dalla partizione dati"));
        }
        n.read_phys(&[crate::drivers::nvme::Io { lba: dp.first + (off + pos) / bs, phys, bytes: len as usize }])
    })
}

/// Righe sparse di un file: `rb` byte da ognuna delle posizioni `at` (nel file che comincia
/// a `off`), una dopo l'altra in `out`. Tutte le letture in volo insieme.
pub fn archive_read_rows(off: u64, at: &[u64], rb: usize, out: &mut [u8]) -> Result<(), String> {
    with_data(|n, dp| {
        let bs = n.lba_size;
        if rb + bs as usize > 4096 {
            return Err(String::from("righe troppo lunghe"));
        }
        for (ci, chunk) in at.chunks(ROW_PAGES).enumerate() {
            let mut ios = Vec::with_capacity(chunk.len());
            for (i, &a) in chunk.iter().enumerate() {
                let abs = off + a;
                let skip = abs % bs;
                let blocks = (skip + rb as u64).div_ceil(bs);
                if abs + rb as u64 > dp.bytes {
                    return Err(String::from("riga fuori dalla partizione dati"));
                }
                ios.push(crate::drivers::nvme::Io { lba: dp.first + abs / bs, phys: dp.rows + (i as u64) * 4096, bytes: (blocks * bs) as usize });
            }
            n.read_phys(&ios)?;
            for (i, &a) in chunk.iter().enumerate() {
                let skip = ((off + a) % bs) as usize;
                let src = unsafe { core::slice::from_raw_parts((dp.rows + (i as u64) * 4096) as *const u8, skip + rb) };
                let k = ci * ROW_PAGES + i;
                out[k * rb..(k + 1) * rb].copy_from_slice(&src[skip..]);
            }
        }
        Ok(())
    })
}

/// File dell'archivio il cui nome comincia con `prefix`.
pub fn archive_files(prefix: &str) -> Vec<ArcFile> {
    SYSTEM.lock().as_ref().and_then(|sd| sd.data.as_ref()).map_or(Vec::new(), |dp| {
        dp.files.iter().filter(|f| f.name.starts_with(prefix)).cloned().collect()
    })
}

/// Salva `data` nell'archivio con il nome `name` (al posto di un file con lo stesso nome),
/// passando da un buffer DMA; SHA-256 nella tabella.
pub fn archive_store(name: &str, data: &[u8]) -> Result<(), String> {
    let bs = archive_block() as usize;
    let off = archive_reserve(data.len() as u64)?;
    const BUF: usize = 4 << 20;
    let Some(buf) = crate::phys::alloc(BUF as u64, 4096, None) else {
        archive_cancel(off);
        return Err(String::from("memoria insufficiente per il buffer dell'SSD"));
    };
    let res = (|| {
        let mut pos = 0;
        while pos < data.len() {
            let n = (data.len() - pos).min(BUF);
            let padded = n.div_ceil(bs) * bs;
            unsafe {
                core::ptr::copy_nonoverlapping(data[pos..].as_ptr(), buf as *mut u8, n);
                core::ptr::write_bytes((buf + n as u64) as *mut u8, 0, padded - n);
            }
            archive_write(off + pos as u64, buf, padded)?;
            pos += n;
        }
        let mut h = Sha256::new();
        h.update(data);
        archive_commit(name, off, data.len() as u64, h.finish())
    })();
    crate::phys::free(buf, BUF as u64);
    if res.is_err() {
        archive_cancel(off);
    }
    res
}

/// Legge un file dell'archivio in un blocco di memoria fisica nuovo (indirizzo, lunghezza),
/// con lo SHA-256 verificato.
pub fn archive_load(f: &ArcFile) -> Result<(u64, u64), String> {
    let bs = archive_block();
    let len = f.len.div_ceil(bs) * bs;
    let p = crate::phys::alloc(len.max(4096), 4096, None).ok_or_else(|| format!("memoria insufficiente per {}", f.name))?;
    let mut pos = 0;
    while pos < len {
        let n = (64u64 << 20).min(len - pos);
        if let Err(e) = archive_read(f.off, pos, p + pos, n) {
            crate::phys::free(p, len.max(4096));
            return Err(e);
        }
        pos += n;
    }
    let mut h = Sha256::new();
    h.update(unsafe { core::slice::from_raw_parts(p as *const u8, f.len as usize) });
    if h.finish() != f.sha256 {
        crate::phys::free(p, len.max(4096));
        return Err(format!("{}: SHA-256 diverso", f.name));
    }
    Ok((p, len.max(4096)))
}

/// Contenuto di un file piccolo dell'archivio (impostazioni), se c'è.
pub fn archive_get(name: &str) -> Option<Vec<u8>> {
    let f = archive_files(name).into_iter().find(|f| f.name == name)?;
    if f.len > 1 << 20 {
        return None;
    }
    let (p, l) = archive_load(&f).ok()?;
    let v = unsafe { core::slice::from_raw_parts(p as *const u8, f.len as usize) }.to_vec();
    crate::phys::free(p, l);
    Some(v)
}

/// Byte liberi nell'archivio dell'SSD (None se non c'è).
pub fn archive_free() -> Option<u64> {
    let g = SYSTEM.try_lock()?;
    let dp = g.as_ref()?.data.as_ref()?;
    Some(dp.bytes - ARC_START - dp.used())
}

/// Stato dell'archivio per la pagina: byte totali, usati e numero di file (null se non c'è).
pub fn archive_json() -> String {
    let Some(g) = SYSTEM.try_lock() else { return String::from("null") };
    match g.as_ref().and_then(|sd| sd.data.as_ref()) {
        Some(dp) => format!(
            "{{\"byte\":{},\"usati\":{},\"file\":{},\"disco\":\"{}\"}}",
            dp.bytes - ARC_START,
            dp.used(),
            dp.files.len(),
            crate::net::http::json_escape(&g.as_ref().unwrap().nvme.model)
        ),
        None => String::from("null"),
    }
}

/// Avvio riuscito (rete attiva da un po'): azzera il contatore dei tentativi.
pub fn confirm_boot() {
    // Solo il kernel del posto A conferma i suoi avvii: il kernel di base (partito perché A
    // non arrivava in fondo) o quello di prova non devono rimettere in gioco un A rotto.
    if boot_info().slot != Some(0) {
        return;
    }
    let _ = with_system(|sd| {
        if sd.header.tentativi == 0 {
            return Ok(());
        }
        let mut hdr = sd.header.clone();
        hdr.tentativi = 0;
        put_header(sd, &hdr)?;
        sd.header = hdr;
        crate::ok!("Avvio confermato: contatore dei tentativi del posto A azzerato");
        Ok(())
    });
}

/// Stato per `GET /api/sistema`.
pub fn status_json() -> String {
    let bi = boot_info();
    let g = SYSTEM.lock();
    let slots = match g.as_ref() {
        Some(sd) => {
            let v: Vec<String> = sd
                .header
                .slots
                .iter()
                .map(|s| {
                    format!(
                        "{{\"versione\":\"{}\",\"byte\":{},\"sha256\":\"{}\"}}",
                        crate::net::http::json_escape(&s.version),
                        s.len,
                        if s.len > 0 { sha256::hex(&s.sha256) } else { String::new() }
                    )
                })
                .collect();
            format!("[{}]", v.join(","))
        }
        None => String::from("[]"),
    };
    format!(
        "{{\"installato\":{},\"disco\":\"{}\",\"avviato_da\":\"{}\",\"posti\":{},\"aggiornamenti\":{},\"nonce\":\"{}\",\"stato\":\"{}\",\"secure_boot\":\"{}\",\"firme\":{},\"sorveglianza\":\"{}\",\"ultimo_blocco\":\"{}\",\"avvio_precedente\":{}}}",
        g.is_some(),
        g.as_ref().map(|sd| crate::net::http::json_escape(&sd.nvme.model)).unwrap_or_default(),
        match bi.slot {
            Some(0) => "A",
            Some(_) => "B",
            None if bi.installed => "base",
            None => "chiavetta",
        },
        slots,
        KEY.lock().is_some(),
        NONCE.lock(),
        crate::net::http::json_escape(&UPDATE.lock()),
        crate::secureboot::state().0,
        Some(SIGNATURES.lock().clone()).filter(|s| !s.is_empty()).unwrap_or_else(|| String::from("null")),
        crate::net::http::json_escape(&crate::sorveglianza::summary()),
        crate::net::http::json_escape(&crate::sorveglianza::previous()),
        crate::vivo::previous_json()
    )
}

/// Kernel avviato (posto e versione), per il segno "vivo".
pub fn booted_text() -> String {
    let bi = boot_info();
    let g = SYSTEM.lock();
    match (bi.slot, g.as_ref()) {
        (Some(s), Some(sd)) => format!("{} {}", ["A", "B"][s.min(1)], sd.header.slots.get(s).map_or("", |x| x.version.as_str())),
        _ => String::from("base"),
    }
}

/// Lavori del ciclo principale: scrittura di un kernel, riavvio.
pub fn run_job(job: crate::net::http::Action) {
    use crate::net::http::Action;
    match job {
        Action::WriteSlot { data, slot: 2, version, .. } => {
            set_update_status("scrittura del kernel di base nella partizione EFI");
            match write_base(&data) {
                Ok(()) => {
                    crate::ok!("Aggiornamento: kernel {} scritto e verificato come kernel di base: riavvio", version);
                    set_update_status("scritto nel kernel di base: riavvio");
                    crate::vivo::set_reason(format_args!("kernel {} scritto come kernel di base", version));
                    reboot_soon();
                }
                Err(e) => {
                    crate::warn!("Aggiornamento del kernel di base non riuscito: {}", e);
                    set_update_status(&format!("errore: {}", e));
                }
            }
        }
        Action::WriteSlot { data, slot, prova, version } => {
            let name = ["A (definitivo)", "B (prova)"][slot];
            set_update_status(&format!("scrittura nel posto {}", name));
            match write_slot(slot, &data, &version, prova) {
                Ok(()) => {
                    update_signatures();
                    crate::ok!("Aggiornamento: kernel {} scritto e verificato nel posto {}: riavvio", version, name);
                    set_update_status(&format!("scritto nel posto {}: riavvio", name));
                    crate::vivo::set_reason(format_args!("kernel {} scritto nel posto {}", version, name));
                    reboot_soon();
                }
                Err(e) => {
                    crate::warn!("Aggiornamento non riuscito: {}", e);
                    set_update_status(&format!("errore: {}", e));
                }
            }
        }
        Action::GpuStep(passo) => {
            crate::amdgpu::step(&passo);
        }
        Action::NvidiaStep(passo) => {
            crate::nvidia::step(&passo);
        }
        Action::NetTest => crate::net::test_extra(),
        Action::IommuTest => crate::iommu::self_test(),
        Action::HangTest => crate::sorveglianza::test_hang(),
        Action::DeafTest => crate::net::make_deaf(),
        Action::Shutdown => {
            crate::section!("Spegnimento");
            crate::ok!("Spegnimento richiesto dalla pagina web");
            crate::vivo::set_reason(format_args!("spegnimento chiesto dalla rete"));
            let t0 = crate::arch::cpu::rdtsc();
            while crate::arch::cpu::elapsed_us(t0) < 1_000_000 {
                crate::net::poll();
                core::hint::spin_loop();
            }
            crate::console::with_net(|n| n.drain(300_000));
            crate::power::shutdown()
        }
        Action::Reboot => {
            crate::ok!("Riavvio richiesto dalla rete");
            crate::vivo::set_reason(format_args!("riavvio chiesto dalla rete"));
            reboot_soon();
        }
        _ => {}
    }
}

/// Riavvia dopo aver lasciato alla rete il tempo di consegnare le ultime risposte.
fn reboot_soon() -> ! {
    let t0 = crate::arch::cpu::rdtsc();
    while crate::arch::cpu::elapsed_us(t0) < 1_000_000 {
        crate::net::poll();
        core::hint::spin_loop();
    }
    crate::power::reboot()
}
