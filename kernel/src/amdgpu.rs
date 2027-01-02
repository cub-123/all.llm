//! Driver per le GPU AMD GCN 4 (Polaris: RX 470/480/570/580), a tappe.
//!
//! Tappa 1 (questa): esplorazione. Prima di ExitBootServices si prendono dal
//! firmware il VBIOS e le dimensioni dei BAR; dopo si leggono i registri
//! (stato del controller di memoria, dei motori GFX/MEC/RLC e dello SMC) e si
//! prova la VRAM in una zona libera (oltre il framebuffer dello schermo).
//!
//! Gli indirizzi dei registri vengono dai file di intestazione del driver
//! amdgpu di Linux (licenza MIT): gfx_8_0_d.h, gmc_8_1_d.h, oss_3_0_d.h,
//! bif_5_0_d.h, smu_7_1_3_d.h.

#[path = "amdgpu_llm.rs"]
pub mod llm;
#[path = "amdgpu_ix.rs"]
mod ix;
#[path = "amdgpu_clearstate.rs"]
mod clearstate;

use crate::pci::PciDevice;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use spin::Mutex;

// --- Registri (indice in dword: offset MMIO = indice * 4) ---
const MM_INDEX: u32 = 0x0;
const MM_DATA: u32 = 0x1;
const MM_INDEX_HI: u32 = 0x6;
const SMC_IND_INDEX_11: u32 = 0x1ac;
const SMC_IND_DATA_11: u32 = 0x1ad;
const SRBM_STATUS2: u32 = 0x393;
const SRBM_STATUS: u32 = 0x394;
const VM_CONTEXT0_CNTL: u32 = 0x504;
const MC_SHARED_CHMAP: u32 = 0x801;
const MC_VM_FB_LOCATION: u32 = 0x809;
const MC_VM_AGP_TOP: u32 = 0x80a;
const MC_VM_AGP_BOT: u32 = 0x80b;
const MC_VM_AGP_BASE: u32 = 0x80c;
const MC_VM_SYSTEM_APERTURE_LOW_ADDR: u32 = 0x80d;
const MC_VM_SYSTEM_APERTURE_HIGH_ADDR: u32 = 0x80e;
const MC_VM_FB_OFFSET: u32 = 0x81a;
const MC_SEQ_MISC0: u32 = 0xa80;
const CONFIG_MEMSIZE: u32 = 0x150a;
const BIF_FB_EN: u32 = 0x1524;
const GRBM_STATUS2: u32 = 0x2002;
const GRBM_STATUS: u32 = 0x2004;
const CP_MEC_CNTL: u32 = 0x208d;
const CP_STAT: u32 = 0x21a0;
const CP_ME_CNTL: u32 = 0x21b6;
const CC_GC_SHADER_ARRAY_CONFIG: u32 = 0x226f;
const GB_ADDR_CONFIG: u32 = 0x263e;
const RLC_CNTL: u32 = 0xec00;
const RLC_GPM_STAT: u32 = 0xec40;
// Registri dello SMC (spazio indiretto).
const IX_SMC_SYSCON_RESET_CNTL: u32 = 0x8000_0000;
const IX_SMC_SYSCON_CLOCK_CNTL_0: u32 = 0x8000_0004;
const IX_SMC_PC_C: u32 = 0x8000_0370;
const IX_FIRMWARE_FLAGS: u32 = 0x3f000;
const SMU7_FIRMWARE_HEADER: u32 = 0x20000;

/// Dati presi dal firmware prima di ExitBootServices.
#[derive(Clone)]
pub struct Capture {
    pub dev: PciDevice,
    pub rom: Vec<u8>,
    pub bar_len: [u64; 6],
}

static CAPTURE: Mutex<Vec<Capture>> = Mutex::new(Vec::new());
/// Scheda su cui lavorano i passi (indice in CAPTURE, 0 = la prima). L'avvio automatico e
/// il motore di inferenza usano la scheda scelta; si cambia con il passo "scheda-N".
static SEL: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

fn sel() -> usize {
    SEL.load(core::sync::atomic::Ordering::Relaxed)
}
static REPORT: Mutex<Option<String>> = Mutex::new(None);

/// Prima di ExitBootServices: VBIOS e BAR delle GPU AMD supportate.
pub fn capture(devices: &[PciDevice]) {
    let mut out = Vec::new();
    for d in devices.iter().filter(|d| d.vendor == 0x1002 && d.class == 0x03 && is_polaris(d.device)) {
        if let Some((rom, bar_len)) = crate::efi::pci_rom_and_bars(d.segment, d.bus, d.dev, d.func) {
            out.push(Capture { dev: *d, rom, bar_len });
        }
    }
    *CAPTURE.lock() = out;
}

/// VBIOS della prima GPU AMD (vuoto se assente).
pub fn vbios() -> Vec<u8> {
    CAPTURE.lock().get(sel()).map(|c| c.rom.clone()).unwrap_or_default()
}

pub fn has_gpu() -> bool {
    !CAPTURE.lock().is_empty()
}

pub fn is_polaris(device: u16) -> bool {
    matches!(device, 0x67c0..=0x67ff | 0x6fdf | 0x6980..=0x699f | 0x694c..=0x694f)
}

/// Firmware SMC adatto a questa revisione (come amdgpu_cgs.c).
pub fn smc_firmware_name(device: u16, rev: u8) -> &'static str {
    let p20 = (device == 0x67df && matches!(rev, 0xe3 | 0xe4 | 0xe5 | 0xe7 | 0xef))
        || (device == 0x6fdf && matches!(rev, 0xef | 0xff));
    let p30 = device == 0x67df && matches!(rev, 0xe1 | 0xf7);
    if p20 {
        "polaris10_k_smc.bin"
    } else if p30 {
        "polaris10_k2_smc.bin"
    } else {
        "polaris10_smc.bin"
    }
}

struct Regs(u64);

impl Regs {
    fn r(&self, idx: u32) -> u32 {
        unsafe { read_volatile((self.0 + idx as u64 * 4) as *const u32) }
    }
    fn w(&self, idx: u32, v: u32) {
        unsafe { write_volatile((self.0 + idx as u64 * 4) as *mut u32, v) }
    }
    fn smc(&self, ix: u32) -> u32 {
        self.w(SMC_IND_INDEX_11, ix);
        self.r(SMC_IND_DATA_11)
    }
    /// Lettura della VRAM tramite MM_INDEX/MM_DATA (indipendente dalla finestra BAR0).
    fn vram_dword(&self, off: u64) -> u32 {
        self.w(MM_INDEX, 0x8000_0000 | (off as u32 & 0x7fff_ffff));
        self.w(MM_INDEX_HI, (off >> 31) as u32);
        self.r(MM_DATA)
    }
}

/// Informazioni dal VBIOS (tabelle ATOM).
fn vbios_info(rom: &[u8]) -> String {
    if rom.len() < 0x100 || rom[0] != 0x55 || rom[1] != 0xaa {
        return String::from("VBIOS non disponibile dal firmware");
    }
    let u16at = |o: usize| -> usize { if o + 2 <= rom.len() { u16::from_le_bytes([rom[o], rom[o + 1]]) as usize } else { 0 } };
    let u32at = |o: usize| -> u32 { if o + 4 <= rom.len() { u32::from_le_bytes(rom[o..o + 4].try_into().unwrap()) } else { 0 } };
    let hdr = u16at(0x48);
    if hdr + 0x24 > rom.len() || &rom[hdr + 4..hdr + 8] != b"ATOM" {
        return format!("VBIOS di {} KiB senza tabelle ATOM", rom.len() >> 10);
    }
    let text = |o: usize| -> String {
        let s = rom.get(o..).unwrap_or(&[]);
        let end = s.iter().position(|&c| c == 0 || c == b'\r' || c == b'\n').unwrap_or(0).min(80);
        String::from_utf8_lossy(&s[..end]).trim().into()
    };
    let boot_msg = text(u16at(hdr + 0x10));
    let data_tables = u16at(hdr + 0x20);
    let fw_info = u16at(data_tables + 4 + 4 * 2);
    let clocks = if fw_info != 0 && fw_info + 16 <= rom.len() {
        format!(
            ", clock di avvio motore {} MHz, memoria {} MHz",
            u32at(fw_info + 8) / 100,
            u32at(fw_info + 12) / 100
        )
    } else {
        String::new()
    };
    format!("VBIOS {} KiB: {}{}", rom.len() >> 10, boot_msg, clocks)
}

/// Tappa 1: esplorazione in sola lettura e prova della VRAM. Restituisce le righe del rapporto.
pub fn explore(fb_range: Option<(u64, u64)>) {
    let caps = CAPTURE.lock().clone();
    let mut report = Vec::new();
    for c in caps {
        let d = &c.dev;
        let mmio = d.bars[5];
        let vram_bar = d.bars[0];
        crate::ok!(
            "GPU AMD {:02x}:{:02x}.{} ({:04x} rev {:#04x}): firmware SMC adatto {}",
            d.bus,
            d.dev,
            d.func,
            d.device,
            d.revision,
            smc_firmware_name(d.device, d.revision)
        );
        report.push(format!("pci={:02x}:{:02x}.{} device={:04x} rev={:#04x}", d.bus, d.dev, d.func, d.device, d.revision));
        let info = vbios_info(&c.rom);
        crate::info!("{}", info);
        report.push(info);
        crate::info!(
            "BAR: VRAM {:#x} ({} MiB), doorbell {:#x} ({} KiB), registri {:#x} ({} KiB)",
            vram_bar,
            c.bar_len[0] >> 20,
            d.bars[2],
            c.bar_len[2] >> 10,
            mmio,
            c.bar_len[5] >> 10
        );
        report.push(format!("bar0={:#x}/{:#x} bar2={:#x}/{:#x} bar5={:#x}/{:#x}", vram_bar, c.bar_len[0], d.bars[2], c.bar_len[2], mmio, c.bar_len[5]));
        if mmio == 0 || vram_bar == 0 {
            crate::warn!("BAR della GPU non assegnati: esplorazione impossibile");
            continue;
        }
        let r = Regs(mmio);
        if r.r(CONFIG_MEMSIZE) == 0xffff_ffff {
            crate::warn!("La GPU non risponde (registri a 0xffffffff)");
            continue;
        }
        // Controller di memoria e spazi di indirizzi della GPU.
        let fb = r.r(MC_VM_FB_LOCATION);
        let fb_base = ((fb & 0xffff) as u64) << 24;
        let fb_top = (((fb >> 16) as u64) << 24) | 0xff_ffff;
        let mem_type = match r.r(MC_SEQ_MISC0) >> 28 {
            1 => "DDR2",
            2 => "DDR3",
            3 => "GDDR3",
            4 => "GDDR4",
            5 => "GDDR5",
            6 => "HBM",
            _ => "?",
        };
        crate::info!(
            "Memoria: {} MiB {}, VRAM nello spazio della GPU {:#x}-{:#x}, apertura di sistema {:#x}-{:#x}, AGP {:#x}-{:#x} (base {:#x})",
            r.r(CONFIG_MEMSIZE),
            mem_type,
            fb_base,
            fb_top,
            (r.r(MC_VM_SYSTEM_APERTURE_LOW_ADDR) as u64) << 12,
            (r.r(MC_VM_SYSTEM_APERTURE_HIGH_ADDR) as u64) << 12,
            ((r.r(MC_VM_AGP_BOT) & 0xffff) as u64) << 22,
            ((r.r(MC_VM_AGP_TOP) & 0xffff) as u64) << 22,
            ((r.r(MC_VM_AGP_BASE) & 0x3ffff) as u64) << 22
        );
        let regs: [(&str, u32); 17] = [
            ("CONFIG_MEMSIZE", CONFIG_MEMSIZE),
            ("MC_VM_FB_LOCATION", MC_VM_FB_LOCATION),
            ("MC_VM_FB_OFFSET", MC_VM_FB_OFFSET),
            ("MC_SHARED_CHMAP", MC_SHARED_CHMAP),
            ("VM_CONTEXT0_CNTL", VM_CONTEXT0_CNTL),
            ("BIF_FB_EN", BIF_FB_EN),
            ("GRBM_STATUS", GRBM_STATUS),
            ("GRBM_STATUS2", GRBM_STATUS2),
            ("SRBM_STATUS", SRBM_STATUS),
            ("SRBM_STATUS2", SRBM_STATUS2),
            ("CP_STAT", CP_STAT),
            ("CP_ME_CNTL", CP_ME_CNTL),
            ("CP_MEC_CNTL", CP_MEC_CNTL),
            ("RLC_CNTL", RLC_CNTL),
            ("RLC_GPM_STAT", RLC_GPM_STAT),
            ("GB_ADDR_CONFIG", GB_ADDR_CONFIG),
            ("CC_GC_SHADER_ARRAY_CONFIG", CC_GC_SHADER_ARRAY_CONFIG),
        ];
        let dump: Vec<String> = regs.iter().map(|(n, i)| format!("{}={:#010x}", n, r.r(*i))).collect();
        crate::info!("Registri: {}", dump.join(" "));
        report.push(dump.join(" "));
        // Motori: CP_ME_CNTL e CP_MEC_CNTL hanno i bit "halt" (ME 28, PFP 26, CE 24; MEC ME1 30, ME2 28).
        let me = r.r(CP_ME_CNTL);
        let mec = r.r(CP_MEC_CNTL);
        crate::info!(
            "Motori: GFX {}, calcolo (MEC1) {}, RLC {}",
            if me & (1 << 28) != 0 { "fermo" } else { "attivo" },
            if mec & (1 << 30) != 0 { "fermo" } else { "attivo" },
            if r.r(RLC_CNTL) & 1 != 0 { "attivo" } else { "fermo" }
        );
        // SMC: è in esecuzione un firmware? (come smu7_is_smc_ram_running)
        let ck_disable = r.smc(IX_SMC_SYSCON_CLOCK_CNTL_0) & 1;
        let pc = r.smc(IX_SMC_PC_C);
        let running = ck_disable == 0 && pc >= 0x20100;
        let ver = r.smc(SMU7_FIRMWARE_HEADER + 20);
        let flags = r.smc(IX_FIRMWARE_FLAGS);
        let smc = format!(
            "SMC: {} (PC {:#x}, reset {:#x}, clock {}, versione firmware {:#x}, flag {:#x})",
            if running { "firmware in esecuzione" } else { "fermo" },
            pc,
            r.smc(IX_SMC_SYSCON_RESET_CNTL),
            if ck_disable == 0 { "attivo" } else { "spento" },
            ver,
            flags
        );
        crate::info!("{}", smc);
        report.push(smc);

        // Prova della VRAM: zona libera a 192 MiB (oltre il framebuffer dello schermo).
        let test_off: u64 = 192 << 20;
        let test_len: usize = 4 << 20;
        if c.bar_len[0] < test_off + test_len as u64 {
            crate::warn!("Finestra VRAM troppo piccola per la prova");
            continue;
        }
        if let Some((fa, fe)) = fb_range {
            if fa < vram_bar + test_off + test_len as u64 && fe > vram_bar + test_off {
                crate::warn!("La zona di prova coincide con il framebuffer: prova saltata");
                continue;
            }
        }
        let base = (vram_bar + test_off) as *mut u64;
        let n = test_len / 8;
        let pat = |i: usize| (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa11d_11a0;
        let t0 = crate::arch::cpu::rdtsc();
        for i in 0..n {
            unsafe { write_volatile(base.add(i), pat(i)) };
        }
        let w_us = crate::arch::cpu::elapsed_us(t0).max(1);
        let t0 = crate::arch::cpu::rdtsc();
        let mut bad = 0usize;
        for i in 0..n {
            if unsafe { read_volatile(base.add(i)) } != pat(i) {
                bad += 1;
            }
        }
        let r_us = crate::arch::cpu::elapsed_us(t0).max(1);
        // Stessa zona letta dal lato GPU (MM_INDEX/MM_DATA): conferma la corrispondenza BAR0 = VRAM da 0.
        let via_index = (0..4).all(|k| r.vram_dword(test_off + k * 8) == pat(k as usize) as u32);
        let vram = format!(
            "VRAM: {} MiB scritti a {:.0} MB/s e riletti a {:.0} MB/s dalla CPU, {} errori; lettura dal lato GPU {}",
            test_len >> 20,
            test_len as f64 / w_us as f64,
            test_len as f64 / r_us as f64,
            bad,
            if via_index { "corrispondente" } else { "diversa" }
        );
        if bad == 0 && via_index {
            crate::ok!("{}", vram);
        } else {
            crate::warn!("{}", vram);
        }
        report.push(vram);
    }
    if !report.is_empty() {
        *REPORT.lock() = Some(report.join("\n"));
    }
}

/// Rapporto dell'esplorazione e dei passi (per `GET /api/gpu`).
pub fn report() -> String {
    format!(
        "{}\nfirmware: {}\nraffreddamento: {}\nriposo: {}\n{}",
        REPORT.lock().clone().unwrap_or_default(),
        firmware_list(),
        cooling_report(),
        rest_text(),
        steps_report()
    )
}

// ---------------------------------------------------------------------------
// Tappe 2 e 3: firmware dello SMC e caricamento dei motori (RLC, CP, MEC, SDMA)
// ---------------------------------------------------------------------------

const SMC_IND_ACCESS_CNTL: u32 = 0x92;
const SMC_MESSAGE_0: u32 = 0x94;
const SMC_RESP_0: u32 = 0x95;
const SMC_MSG_ARG_0: u32 = 0xa4;
const AUTO_INCREMENT_IND_11: u32 = 0x800;
const IX_SMU_FIRMWARE: u32 = 0xe000_30a4;
const IX_SMU_STATUS: u32 = 0xe000_3088;
const IX_RCU_UC_EVENTS: u32 = 0xc000_0004;
const MSG_TEST: u32 = 0x100;
const MSG_DRV_DRAM_ADDR_HI: u32 = 0x250;
const MSG_DRV_DRAM_ADDR_LO: u32 = 0x251;
const MSG_SMU_DRAM_ADDR_HI: u32 = 0x252;
const MSG_SMU_DRAM_ADDR_LO: u32 = 0x253;
const MSG_LOAD_UCODES: u32 = 0x254;
/// Offset di SoftRegisters in SMU74_Firmware_Header e di UcodeLoadStatus in SMU74_SoftRegisters.
const FW_HEADER_SOFT_REGS: u32 = 48;
const SOFT_REG_UCODE_LOAD_STATUS: u32 = 108;

// Zone di VRAM usate dal driver (offset nella VRAM, raggiungibili dalla finestra BAR0).
const VRAM_SMU_BUFFER: u64 = 196 << 20;
const VRAM_TOC: u64 = 199 << 20;
const VRAM_UCODES: u64 = 200 << 20;

static FIRMWARE: Mutex<Vec<(String, Vec<u8>)>> = Mutex::new(Vec::new());
static STEPS: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn set_firmware(name: &str, data: Vec<u8>) {
    let mut f = FIRMWARE.lock();
    f.retain(|(n, _)| n != name);
    f.push((String::from(name), data));
}

fn firmware(name: &str) -> Result<Vec<u8>, String> {
    FIRMWARE
        .lock()
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, d)| d.clone())
        .ok_or_else(|| format!("firmware {} non caricato (POST /api/gpu/firmware)", name))
}

/// Firmware con intestazione amdgpu: (versione, dati del microcodice, intestazione intera).
struct Ucode {
    version: u32,
    data: Vec<u8>,
    raw: Vec<u8>,
}

fn ucode(name: &str) -> Result<Ucode, String> {
    let raw = firmware(name)?;
    let u32at = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    if raw.len() < 36 {
        return Err(format!("{}: file troppo corto", name));
    }
    let size = u32at(20) as usize;
    let off = u32at(24) as usize;
    if off + size > raw.len() || size == 0 {
        return Err(format!("{}: intestazione non valida", name));
    }
    Ok(Ucode { version: u32at(12), data: raw[off..off + size].to_vec(), raw })
}

impl Regs {
    fn smc_w(&self, ix: u32, v: u32) {
        self.w(SMC_IND_INDEX_11, ix);
        self.w(SMC_IND_DATA_11, v);
    }
    fn smc_field(&self, ix: u32, mask: u32, set: bool) {
        let v = self.smc(ix);
        self.smc_w(ix, if set { v | mask } else { v & !mask });
    }
    fn wait_smc(&self, ix: u32, mask: u32, want_set: bool, ms: u64) -> bool {
        crate::drivers::mmio::wait_until(ms * 1000, || (self.smc(ix) & mask != 0) == want_set)
    }
    /// Messaggio allo SMC; restituisce la risposta (1 = ok).
    fn smc_msg(&self, msg: u32, arg: Option<u32>) -> u32 {
        crate::drivers::mmio::wait_until(500_000, || self.r(SMC_RESP_0) & 0xffff != 0);
        if let Some(a) = arg {
            self.w(SMC_MSG_ARG_0, a);
        }
        self.w(SMC_RESP_0, 0);
        self.w(SMC_MESSAGE_0, msg);
        crate::drivers::mmio::wait_until(2_000_000, || self.r(SMC_RESP_0) & 0xffff != 0);
        self.r(SMC_RESP_0) & 0xffff
    }
    fn smc_running(&self) -> bool {
        self.smc(IX_SMC_SYSCON_CLOCK_CNTL_0) & 1 == 0 && self.smc(IX_SMC_PC_C) >= 0x20100
    }
}

struct Target {
    /// Indice della scheda in CAPTURE.
    card: usize,
    regs: Regs,
    vram_bar: u64,
    fb_base: u64,
    device: u16,
    revision: u8,
}

fn target() -> Result<Target, String> {
    target_of(sel())
}

/// Scheda `i` (indice in CAPTURE).
fn target_of(i: usize) -> Result<Target, String> {
    let caps = CAPTURE.lock();
    let c = caps.get(i).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let regs = Regs(c.dev.bars[5]);
    // Decodifica della memoria spenta (scheda non attivata): i registri leggono tutti 1.
    if regs.r(CONFIG_MEMSIZE) == 0xffff_ffff {
        return Err(String::from("la scheda non risponde (registri a 0xffffffff): prima il passo attiva"));
    }
    let fb = regs.r(MC_VM_FB_LOCATION);
    Ok(Target { card: i, fb_base: ((fb & 0xffff) as u64) << 24, regs, vram_bar: c.dev.bars[0], device: c.dev.device, revision: c.dev.revision })
}

fn vram_write(t: &Target, off: u64, data: &[u8]) {
    let dst = (t.vram_bar + off) as *mut u32;
    for (i, ch) in data.chunks(4).enumerate() {
        let mut w = [0u8; 4];
        w[..ch.len()].copy_from_slice(ch);
        unsafe { write_volatile(dst.add(i), u32::from_le_bytes(w)) };
    }
}

/// BIOS_SCRATCH_7: il bit 9 (ATOM_S7_ASIC_INIT_COMPLETE) dice che il POST è stato fatto.
const BIOS_SCRATCH_7: u32 = 0x5d0;
const ATOM_S7_ASIC_INIT_COMPLETE: u32 = 1 << 9;

/// Passo "scheda-N": i passi successivi lavorano sulla scheda N (0 = la prima).
fn step_select(n: &str) -> Result<String, String> {
    let i: usize = n.parse().map_err(|_| String::from("uso: scheda-N (0 = la prima)"))?;
    let caps = CAPTURE.lock();
    let c = caps.get(i).ok_or_else(|| format!("ci sono {} GPU AMD (da 0 a {})", caps.len(), caps.len().saturating_sub(1)))?;
    SEL.store(i, core::sync::atomic::Ordering::Relaxed);
    Ok(format!("scheda {}: {:02x}:{:02x}.{} ({:04x} rev {:#04x})", i, c.dev.bus, c.dev.dev, c.dev.func, c.dev.device, c.dev.revision))
}

/// Stato della scheda con soli registri diretti (niente registri indiretti dello SMC:
/// su una scheda mai inizializzata non sono sicuri).
fn post_state(r: &Regs) -> String {
    let s7 = r.r(BIOS_SCRATCH_7);
    format!(
        "CONFIG_MEMSIZE {:#x}, BIOS_SCRATCH_7 {:#x} ({}), MC_VM_FB_LOCATION {:#x}, MC_SEQ_MISC0 {:#x}, MC_SHARED_CHMAP {:#x}, GRBM_STATUS {:#x}",
        r.r(CONFIG_MEMSIZE),
        s7,
        if s7 & ATOM_S7_ASIC_INIT_COMPLETE != 0 { "POST fatto" } else { "POST da fare" },
        r.r(MC_VM_FB_LOCATION),
        r.r(MC_SEQ_MISC0),
        r.r(MC_SHARED_CHMAP),
        r.r(GRBM_STATUS)
    )
}

/// Passo "attiva": decodifica della memoria e bus mastering nel comando PCI della scheda
/// scelta (il firmware del PC attiva solo la scheda principale), poi il suo stato.
fn step_activate() -> Result<String, String> {
    let dev = CAPTURE.lock().get(sel()).map(|c| c.dev).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let (before, after) = {
        let pci = PCI.lock();
        let pci = pci.as_ref().ok_or("accesso PCI non disponibile")?;
        let before = pci.read32(dev.segment, dev.bus, dev.dev, dev.func, 0x04) as u16;
        (before, pci.enable_dma(&dev))
    };
    if dev.bars[5] == 0 || dev.bars[0] == 0 {
        return Err(String::from("BAR della scheda non assegnati dal firmware"));
    }
    let r = Regs(dev.bars[5]);
    if r.r(CONFIG_MEMSIZE) == 0xffff_ffff {
        return Err(format!("comando PCI {:#06x} -> {:#06x}, ma i registri rispondono 0xffffffff", before, after));
    }
    Ok(format!("comando PCI {:#06x} -> {:#06x}; {}", before, after, post_state(&r)))
}

/// Passo "post": inizializzazione della scheda con la tabella ATOM ASIC_Init del suo VBIOS,
/// come amdgpu_atom_asic_init di Linux (frequenze predefinite della tabella FirmwareInfo):
/// controller e addestramento della memoria, tensioni, frequenze. Serve alle schede che il
/// firmware del PC non ha inizializzato.
fn step_post() -> Result<String, String> {
    let (rom, mmio) = CAPTURE.lock().get(sel()).map(|c| (c.rom.clone(), c.dev.bars[5])).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let r = Regs(mmio);
    if r.r(CONFIG_MEMSIZE) == 0xffff_ffff {
        return Err(String::from("registri a 0xffffffff: prima il passo attiva"));
    }
    let mut a = crate::atom::Atom::new(rom)?;
    // FirmwareInfo (tabella dati 4): clock predefiniti del motore e della memoria (10 kHz).
    let (fwi, _, _) = a.data_table(4).ok_or("tabella FirmwareInfo assente nel VBIOS")?;
    let b = a.bios();
    let rd32 = |o: usize| if o + 4 <= b.len() { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) } else { 0 };
    let (sclk, mclk) = (rd32(fwi + 8), rd32(fwi + 12));
    if sclk == 0 || mclk == 0 || !a.has_command(crate::atom::cmd::ASIC_INIT) {
        return Err(format!("VBIOS senza ASIC_Init o senza clock predefiniti ({} / {})", sclk, mclk));
    }
    let before = post_state(&r);
    let mut ps = [0u32; 16];
    ps[0] = sclk;
    ps[1] = mclk;
    let mut card = MmioCard(mmio);
    let t0 = crate::arch::cpu::rdtsc();
    let res = a.execute(&mut card, crate::atom::cmd::ASIC_INIT, &mut ps);
    let ms = crate::arch::cpu::elapsed_us(t0) / 1000;
    // Avvisi dell'interprete, ognuno una volta con il numero di ripetizioni.
    let mut counted: Vec<(String, usize)> = Vec::new();
    for w in &a.warnings {
        match counted.iter_mut().find(|(m, _)| m == w) {
            Some(e) => e.1 += 1,
            None => counted.push((w.clone(), 1)),
        }
    }
    let warns = if counted.is_empty() {
        String::from("nessun avviso")
    } else {
        format!("avvisi: {}", counted.iter().map(|(m, n)| format!("{} ({}x)", m, n)).collect::<Vec<_>>().join(" | "))
    };
    let msg = format!(
        "ASIC_Init (motore {} MHz, memoria {} MHz) in {} ms, {} scritture nei registri, {}; prima: {}; dopo: {}",
        sclk / 100,
        mclk / 100,
        ms,
        a.writes.len(),
        warns,
        before,
        post_state(&r)
    );
    match res {
        Ok(()) => Ok(msg),
        Err(e) => Err(format!("{}: {}", e, msg)),
    }
}

/// Registri indiretti dello SMC (gestione dell'energia e clock) che Linux scrive
/// abilitando il DPM, con il valore che lascia (traccia mmiotrace della scheda 0).
const CG_LINUX: [(u32, &str, u32); 23] = [
    (0xc020_0000, "GENERAL_PWRMGT", 0x0080_4603),
    (0xc020_0044, "CG_STATIC_SCREEN_PARAMETER", 0x0000_00c8),
    (0xc020_0060, "CG_DISPLAY_GAP_CNTL", 0x0100_0000),
    (0xc020_0008, "SCLK_PWRMGT_CNTL", 0x002f_0000),
    (0xc020_01a8, "CG_FREQ_TRAN_VOTING_0", 0x3fff_c102),
    (0xc020_01ac, "CG_FREQ_TRAN_VOTING_1", 0x0000_0400),
    (0xc020_01b0, "CG_FREQ_TRAN_VOTING_2", 0x00c0_0080),
    (0xc020_01b4, "CG_FREQ_TRAN_VOTING_3", 0x00c0_0200),
    (0xc020_01b8, "CG_FREQ_TRAN_VOTING_4", 0x00c0_1680),
    (0xc020_01bc, "CG_FREQ_TRAN_VOTING_5", 0x00c0_0033),
    (0xc020_01c0, "CG_FREQ_TRAN_VOTING_6", 0x00c0_0033),
    (0xc020_01c4, "CG_FREQ_TRAN_VOTING_7", 0x3fff_c000),
    (0xc020_015c, "CG_ULV_PARAMETER", 0x0004_0035),
    (0xc020_0350, "PWR_CKS_CNTL", 0x7f9d_5218),
    (0xc020_0280, "0xc0200280", 0x0000_000e),
    (0xc040_0130, "LCAC_MC0_CNTL", 0x0040_0005),
    (0xc040_013c, "LCAC_MC1_CNTL", 0x0040_0005),
    (0xc040_0160, "LCAC_CPL_CNTL", 0x0050_0005),
    (0xc050_00a4, "CG_VCLK_CNTL", 0x0000_0064),
    (0xc050_009c, "CG_DCLK_CNTL", 0x0000_0064),
    (0xc050_00ac, "CG_ECLK_CNTL", 0x0000_0064),
    (0xc020_0230, "CG_DISPLAY_GAP_CNTL2", 0x0006_06f8),
    (0xc050_00dc, "CG_ACLK_CNTL", 0x0000_0018),
];

/// Passo "cg-leggi": legge i registri di CG_LINUX (solo con lo SMC avviato: prima questi
/// registri indiretti non si possono leggere) e li confronta con i valori di Linux.
fn step_cg_read() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if !r.smc_running() {
        return Err(String::from("prima il passo smc (registri indiretti dello SMC)"));
    }
    let mut same = Vec::new();
    let mut diff = Vec::new();
    for (ix, name, linux) in CG_LINUX {
        let v = r.smc(ix);
        if v == linux {
            same.push(String::from(name));
        } else {
            diff.push(format!("{} {:#x} (Linux {:#x})", name, v, linux));
        }
    }
    Ok(format!("diversi da Linux: {}; uguali: {}", if diff.is_empty() { String::from("nessuno") } else { diff.join(", ") }, same.join(", ")))
}

/// Passi "cg-voto" e "cg": scrivono i valori di Linux nelle votazioni dei cambi di
/// frequenza (CG_FREQ_TRAN_VOTING_0-7) o in tutti i registri di CG_LINUX. Dopo il passo smc.
fn step_cg_write(only_voting: bool) -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if !r.smc_running() {
        return Err(String::from("prima il passo smc (registri indiretti dello SMC)"));
    }
    let mut done = Vec::new();
    for (ix, name, linux) in CG_LINUX {
        if only_voting && !name.starts_with("CG_FREQ_TRAN_VOTING") {
            continue;
        }
        let old = r.smc(ix);
        r.smc_w(ix, linux);
        done.push(format!("{} {:#x} -> {:#x}", name, old, r.smc(ix)));
    }
    Ok(done.join(", "))
}

const VM_L2_CNTL: u32 = 0x500;
const VM_L2_CNTL2: u32 = 0x501;
const VM_L2_CNTL3: u32 = 0x502;
const VM_L2_CNTL4: u32 = 0x578;

/// Passo "vm": cache L2 della memoria virtuale come gmc_v8_0_gart_enable di Linux (valori
/// letti nella sua traccia su questa scheda: cache accesa, invalidazione, banchi e
/// frammenti). Dopo un'accensione a freddo il VBIOS la lascia spenta (VM_L2_CNTL bit 0).
/// Il resto (contesto 0 e GART) resta com'è: all.llm usa l'apertura AGP.
fn step_vm() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    let before = [r.r(VM_L2_CNTL), r.r(VM_L2_CNTL2), r.r(VM_L2_CNTL3), r.r(VM_L2_CNTL4)];
    r.w(VM_L2_CNTL, 0x0c0b_8e03);
    r.w(VM_L2_CNTL2, 0x3);
    r.w(VM_L2_CNTL3, 0x8014_8009);
    r.w(VM_L2_CNTL4, 0x1);
    Ok(format!(
        "VM_L2_CNTL {:#x} -> {:#x}, CNTL2 {:#x} -> {:#x}, CNTL3 {:#x} -> {:#x}, CNTL4 {:#x} -> {:#x}",
        before[0],
        r.r(VM_L2_CNTL),
        before[1],
        r.r(VM_L2_CNTL2),
        before[2],
        r.r(VM_L2_CNTL3),
        before[3],
        r.r(VM_L2_CNTL4)
    ))
}

const MC_SEQ_SUP_CNTL: u32 = 0xa32;
const MC_SEQ_SUP_PGM: u32 = 0xa33;
const MC_SEQ_IO_DEBUG_INDEX: u32 = 0xa91;
const MC_SEQ_IO_DEBUG_DATA: u32 = 0xa92;
const MC_FIRMWARE: &str = "polaris10_mc.bin";

/// Passo "mc": microcodice del sequencer della memoria da polaris10_mc.bin, come
/// gmc_v8_0_polaris_mc_load_microcode di Linux (che lo carica a ogni avvio, al posto di
/// quello messo dal VBIOS): registri IO del file, poi il microcodice, poi l'attesa della
/// fine dell'addestramento (MC_SEQ_MISC0 bit 7). Senza il file il passo non fa nulla.
fn step_mc() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    let u = match ucode(MC_FIRMWARE) {
        Ok(u) => u,
        Err(_) => return Ok(format!("{} assente: resta il microcodice del VBIOS", MC_FIRMWARE)),
    };
    let rd32 = |o: usize| if o + 4 <= u.raw.len() { u32::from_le_bytes(u.raw[o..o + 4].try_into().unwrap()) } else { 0 };
    let (io_size, io_off) = (rd32(32) as usize, rd32(36) as usize);
    if io_off + io_size > u.raw.len() {
        return Err(format!("{}: tabella dei registri IO fuori dal file", MC_FIRMWARE));
    }
    let before = r.r(MC_SEQ_MISC0);
    r.w(MC_SEQ_MISC0, before & !0x40);
    for pair in u.raw[io_off..io_off + io_size].chunks_exact(8) {
        r.w(MC_SEQ_IO_DEBUG_INDEX, u32::from_le_bytes(pair[0..4].try_into().unwrap()));
        r.w(MC_SEQ_IO_DEBUG_DATA, u32::from_le_bytes(pair[4..8].try_into().unwrap()));
    }
    r.w(MC_SEQ_SUP_CNTL, 0x8);
    r.w(MC_SEQ_SUP_CNTL, 0x10);
    for w in u.data.chunks_exact(4) {
        r.w(MC_SEQ_SUP_PGM, u32::from_le_bytes(w.try_into().unwrap()));
    }
    r.w(MC_SEQ_SUP_CNTL, 0x8);
    r.w(MC_SEQ_SUP_CNTL, 0x4);
    r.w(MC_SEQ_SUP_CNTL, 0x1);
    let t0 = crate::arch::cpu::rdtsc();
    let trained = crate::drivers::mmio::wait_until(100_000, || r.r(MC_SEQ_MISC0) & 0x80 != 0);
    Ok(format!(
        "{} (versione {:#x}): {} registri IO, {} parole di microcodice; MC_SEQ_MISC0 {:#x} -> {:#x}, addestramento {} ({} us)",
        MC_FIRMWARE,
        rd32(16),
        io_size / 8,
        u.data.len() / 4,
        before,
        r.r(MC_SEQ_MISC0),
        if trained { "finito" } else { "NON finito" },
        crate::arch::cpu::elapsed_us(t0)
    ))
}

/// Registri "surface" dell'HDP (il percorso con cui la CPU legge e scrive la VRAM
/// attraverso il BAR): 32 gruppi da 5 registri da 0xb05, a passi di 6.
const HDP_SURFACE_BASE: u32 = 0xb05;
const HDP_REG_COHERENCY_FLUSH_CNTL: u32 = 0x1528;

/// Passo "hdp": azzera i registri surface dell'HDP come gmc_v8_0_mc_program di Linux
/// ("Initialize HDP"). Non hanno reset hardware: dopo un'accensione a freddo valgono a
/// caso e possono trasformare in certe zone della VRAM le scritture della CPU attraverso
/// il BAR (firmware dei motori, anelli, MQD), mentre la rilettura per la stessa strada
/// sembra giusta. Da fare prima di ogni scrittura del driver nella VRAM.
fn step_hdp() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    let mut dirty = 0;
    let mut first: Option<(u32, u32)> = None;
    for i in 0..32u32 {
        for k in 0..5u32 {
            let reg = HDP_SURFACE_BASE + 6 * i + k;
            let v = r.r(reg);
            if v != 0 {
                dirty += 1;
                first.get_or_insert((reg, v));
            }
            r.w(reg, 0);
        }
    }
    r.w(HDP_REG_COHERENCY_FLUSH_CNTL, 0);
    Ok(match first {
        Some((reg, v)) => format!("registri surface dell'HDP azzerati: {} su 160 erano diversi da zero (il primo {:#x} = {:#x})", dirty, reg, v),
        None => String::from("registri surface dell'HDP già tutti a zero (160)"),
    })
}

/// Registri "golden" di Polaris 10 (registro, maschera, valore), come
/// amdgpu_device_program_register_sequence di Linux (famiglia VI: con maschera piena si
/// scrive il valore, altrimenti (vecchio & !maschera) | valore). Grafica
/// (gfx_v8_0.c: golden_settings_polaris10_a11 e polaris10_golden_common_all) e
/// controller di memoria (gmc_v8_0.c: golden_settings_polaris10_a11). Sono in gran parte
/// registri senza reset hardware: dopo un'accensione a freddo hanno valori qualsiasi.
const GOLDEN_POLARIS10: [(u32, u32, u32); 28] = [
    (0xcd4, 0x000c0fc0, 0x000c0200),  // ATC_MISC_CG
    (0x2684, 0x0001f3cf, 0x00007208), // CB_HW_CONTROL
    (0x2686, 0x0f000000, 0x0f000000), // CB_HW_CONTROL_2
    (0x2683, 0x000001ff, 0x00000040), // CB_HW_CONTROL_3
    (0x260d, 0xf00fffff, 0x00000400), // DB_DEBUG2
    (0x22fc, 0xffffffff, 0x20000001), // PA_SC_ENHANCE
    (0xc281, 0x0000ff0f, 0x00000000), // PA_SC_LINE_STIPPLE_STATE
    (0xa0d4, 0x3f3fffff, 0x16000012), // PA_SC_RASTER_CONFIG
    (0xa0d5, 0x0000003f, 0x0000002a), // PA_SC_RASTER_CONFIG_1
    (0xec49, 0x00000003, 0x0001003c), // RLC_CGCG_CGLS_CTRL
    (0xec9d, 0xffffffff, 0x0001003c), // RLC_CGCG_CGLS_CTRL_3D
    (0x2300, 0x07f80000, 0x07180000), // SQ_CONFIG
    (0x2542, 0x000f000f, 0x000b0000), // TA_CNTL_AUX
    (0x2b80, 0x00100000, 0xf31fff7f), // TCC_CTRL
    (0x2b05, 0x000003ff, 0x000000f7), // TCP_ADDR_CONFIG
    (0x2b04, 0xffffffff, 0x00000000), // TCP_CHAN_STEER_HI
    (0x2232, 0x00000004, 0x00000004), // VGT_RESET_DEBUG
    (0xc200, 0xffffffff, 0xe0000000), // GRBM_GFX_INDEX
    (0xa0d4, 0xffffffff, 0x16000012), // PA_SC_RASTER_CONFIG
    (0xa0d5, 0xffffffff, 0x0000002a), // PA_SC_RASTER_CONFIG_1
    (0x263e, 0xffffffff, 0x22011003), // GB_ADDR_CONFIG
    (0x31dc, 0xffffffff, 0x00000800), // SPI_RESOURCE_RESERVE_CU_0
    (0x31dd, 0xffffffff, 0x00000800), // SPI_RESOURCE_RESERVE_CU_1
    (0x31e6, 0xffffffff, 0x00ff7fbf), // SPI_RESOURCE_RESERVE_EN_CU_0
    (0x31e7, 0xffffffff, 0x00ff7faf), // SPI_RESOURCE_RESERVE_EN_CU_1
    (0x9e1, 0x00000003, 0x00000000),  // MC_ARB_WTM_GRPWT_RD
    (0x52c, 0x0fffffff, 0x0fffffff),  // VM_PRT_APERTURE0_LOW_ADDR
    (0x52d, 0x0fffffff, 0x0fffffff),  // VM_PRT_APERTURE1_LOW_ADDR (2 e 3 sotto)
];
const GOLDEN_POLARIS10_VM: [u32; 2] = [0x52e, 0x52f]; // VM_PRT_APERTURE2/3_LOW_ADDR
/// CG_ACLK_CNTL (registro dello SMC): divisore di ACLK 0x18, come Linux per Polaris 10.
const IX_CG_ACLK_CNTL: u32 = 0xc050_00dc;

/// Passo "golden": i registri che Linux imposta prima di avviare l'RLC (vedi
/// GOLDEN_POLARIS10) e il divisore di ACLK. Dopo il passo smc (CG_ACLK_CNTL è un registro
/// dello SMC, da non toccare prima che lo SMC sia avviato), prima di carica.
fn step_golden() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if !r.smc_running() {
        return Err(String::from("prima il passo smc"));
    }
    let mut changed = 0;
    let seq = GOLDEN_POLARIS10.iter().copied().chain(GOLDEN_POLARIS10_VM.iter().map(|&reg| (reg, 0x0fff_ffff, 0x0fff_ffff)));
    for (reg, and, or) in seq {
        let old = r.r(reg);
        let v = if and == 0xffff_ffff { or } else { (old & !and) | or };
        if v != old {
            changed += 1;
        }
        r.w(reg, v);
    }
    let aclk = r.smc(IX_CG_ACLK_CNTL);
    r.smc_w(IX_CG_ACLK_CNTL, (aclk & !0x7f) | 0x18);
    Ok(format!(
        "{} registri golden ({} cambiati); CG_ACLK_CNTL {:#x} -> {:#x}",
        GOLDEN_POLARIS10.len() + GOLDEN_POLARIS10_VM.len(),
        changed,
        aclk,
        r.smc(IX_CG_ACLK_CNTL)
    ))
}

/// Tappa 2: avvio del firmware dello SMC (come polaris10_start_smu).
fn step_smc() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if r.smc_running() {
        return Ok(format!("SMC già in esecuzione (versione firmware {:#x})", r.smc(SMU7_FIRMWARE_HEADER + 20)));
    }
    let fw_reg = r.smc(IX_SMU_FIRMWARE);
    let protected = fw_reg & 0x10000 != 0;
    let hard_key = fw_reg & 0x20000 != 0;
    let name = if hard_key { smc_firmware_name(t.device, t.revision) } else { "polaris10_smc_sk.bin" };
    let u = ucode(name)?;
    if u.data.len() % 4 != 0 || u.data.len() > 0x20000 {
        return Err(format!("{}: dimensione {} non valida", name, u.data.len()));
    }
    let upload = |r: &Regs| {
        r.w(SMC_IND_INDEX_11, 0x20000);
        r.w(SMC_IND_ACCESS_CNTL, r.r(SMC_IND_ACCESS_CNTL) | AUTO_INCREMENT_IND_11);
        for w in u.data.chunks(4) {
            r.w(SMC_IND_DATA_11, u32::from_le_bytes(w.try_into().unwrap()));
        }
        r.w(SMC_IND_ACCESS_CNTL, r.r(SMC_IND_ACCESS_CNTL) & !AUTO_INCREMENT_IND_11);
    };
    let mut notes = Vec::new();
    if protected {
        // Modalità protetta: il firmware firmato viene verificato dallo SMC.
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, true);
        upload(r);
        r.smc_w(IX_SMU_STATUS, 0);
        r.smc_field(IX_SMC_SYSCON_CLOCK_CNTL_0, 1, false);
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, false);
        if !r.wait_smc(IX_RCU_UC_EVENTS, 0x10000, true, 2000) {
            return Err(String::from("SMC: interrupt non abilitati dopo il reset"));
        }
        let resp = r.smc_msg(MSG_TEST, Some(0x20000));
        notes.push(format!("messaggio Test {:#x}", resp));
        if !r.wait_smc(IX_SMU_STATUS, 1, true, 2000) {
            return Err(String::from("SMC: verifica del firmware non completata"));
        }
        if r.smc(IX_SMU_STATUS) & 2 == 0 {
            return Err(String::from("SMC: firmware rifiutato (SMU_PASS = 0)"));
        }
        r.smc_w(IX_FIRMWARE_FLAGS, 0);
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, true);
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, false);
    } else {
        if !r.wait_smc(IX_RCU_UC_EVENTS, 0x80, true, 2000) {
            return Err(String::from("SMC: sequenza di avvio non completata"));
        }
        r.smc_w(IX_FIRMWARE_FLAGS, 0);
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, true);
        upload(r);
        // Salto all'inizio del firmware (istruzione all'indirizzo 0).
        r.smc_w(0, 0xe000_8040);
        r.smc_field(IX_SMC_SYSCON_CLOCK_CNTL_0, 1, false);
        r.smc_field(IX_SMC_SYSCON_RESET_CNTL, 1, false);
    }
    if !r.wait_smc(IX_FIRMWARE_FLAGS, 1, true, 3000) {
        return Err(format!("SMC: firmware {} caricato ma non partito (PC {:#x})", name, r.smc(IX_SMC_PC_C)));
    }
    Ok(format!(
        "SMC avviato con {} (modalità {}, versione {:#x}, PC {:#x}{}{})",
        name,
        if protected { "protetta" } else { "non protetta" },
        r.smc(SMU7_FIRMWARE_HEADER + 20),
        r.smc(IX_SMC_PC_C),
        if notes.is_empty() { "" } else { ", " },
        notes.join(", ")
    ))
}

/// Tappa 3: i firmware dei motori in VRAM, elenco (TOC) e caricamento da parte dello SMC.
/// Tiling di Polaris 10 come lo scrive Linux (gfx_v8_0_tiling_mode_table_init), letto
/// dai registri sotto Linux: GB_TILE_MODE0..31 e GB_MACROTILE_MODE0..15.
const GB_TILE_MODE0: u32 = 0x2644;
const POLARIS10_TILE_MODES: [u32; 32] = [
    0x800310, 0x800b10, 0x801310, 0x801b10, 0x802b10, 0x802b08, 0x802b14, 0x802954, 0x304, 0x2000308, 0x2000310,
    0x6000314, 0x6000154, 0x2400308, 0x2400310, 0x2400330, 0x6400314, 0x6400154, 0x40030c, 0x100030c, 0x100031c,
    0x1000334, 0x1000324, 0x1000164, 0x40031c, 0x1000320, 0x1000338, 0x2c00308, 0x2c00310, 0x6c00314, 0x6c00154, 0,
];
const GB_MACROTILE_MODE0: u32 = 0x2664;
const POLARIS10_MACROTILE_MODES: [u32; 16] =
    [0xe8, 0xe8, 0xe8, 0xe8, 0xd4, 0xc0, 0xc0, 0xe4, 0xec, 0xe8, 0xd4, 0xd0, 0x80, 0x40, 0x40, 0];
const COMPUTE_RESTART_Z: u32 = 0x2e1d;
const COMPUTE_STATIC_THREAD_MGMT_SE: [u32; 4] = [0x2e16, 0x2e17, 0x2e19, 0x2e1a];

/// Registri senza reset che Linux scrive in gfx_v8_0_constants_init e che dopo
/// un'accensione a freddo contengono valori casuali. Il 13/12/2026 sul vecchio PC:
/// con questi registri casuali il firmware dell'RLC non finisce la sua
/// inizializzazione (RLC_GPM_INT_DISABLE_TH0 resta 0, sotto Linux 0xffff3b80) e il
/// MEC resta in attesa (MESSAGE_BUSY) senza leggere la coda; dopo un avvio di
/// Linux e un riavvio a caldo tutto funzionava (valori lasciati da Linux).
fn init_gfx_constants(r: &Regs) {
    for (i, v) in POLARIS10_TILE_MODES.iter().enumerate() {
        r.w(GB_TILE_MODE0 + i as u32, *v);
    }
    for (i, v) in POLARIS10_MACROTILE_MODES.iter().enumerate() {
        r.w(GB_MACROTILE_MODE0 + i as u32, *v);
    }
    // Registri del dispatch: tutte le CU abilitate, il resto a zero (come dopo un reset).
    for reg in COMPUTE_PGM_LO..=COMPUTE_RESTART_Z {
        let v = if COMPUTE_STATIC_THREAD_MGMT_SE.contains(&reg) { 0xffff_ffff } else { 0 };
        r.w(reg, v);
    }
}

const CP_PQ_STATUS: u32 = 0x30b8;
const RLC_GPM_SCRATCH_ADDR: u32 = 0xec6c;
const RLC_GPM_SCRATCH_DATA: u32 = 0xec6d;
const RLC_GPM_INT_DISABLE_TH0: u32 = 0xec7c;
const RLC_SRM_CNTL: u32 = 0xec80;
const RLC_SRM_ARAM_ADDR: u32 = 0xec83;
const RLC_SRM_ARAM_DATA: u32 = 0xec84;
const RLC_SRM_INDEX_CNTL_ADDR_0: u32 = 0xec8b;
const RLC_SRM_INDEX_CNTL_DATA_0: u32 = 0xec93;
const GRBM_SOFT_RESET: u32 = 0x2008;
/// Zona della memoria dello SMC fotografata dal passo "registri" (firmware e tabelle).
const SMC_SRAM_DUMP: (u32, u32) = (0x2_0000, 0x4_0000);
/// Parole della memoria scratch del GPM dell'RLC (indirizzi 0..0xff).
const RLC_SCRATCH_WORDS: u32 = 0x100;

/// Liste di salvataggio/ripristino dei registri dell'RLC, come
/// gfx_v8_0_init_save_restore_list di Linux: dall'intestazione v2.0 di
/// polaris10_rlc.bin nella memoria scratch del GPM e nell'ARAM della SRM. Queste
/// memorie non si azzerano all'accensione: dopo un avvio a freddo contengono valori
/// casuali e il firmware dell'RLC si blocca leggendole (13/12/2026, vecchio PC).
fn init_rlc_lists(r: &Regs) -> Result<String, String> {
    let raw = firmware("polaris10_rlc.bin")?;
    let u = |o: usize| -> Result<u32, String> {
        raw.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or(String::from("intestazione RLC corta"))
    };
    if u(8)? & 0xffff != 2 {
        return Err(format!("intestazione RLC versione {} (serve la 2)", u(8)? & 0xffff));
    }
    let (restore_size_loc, fmt_start, offsets_start) = (u(56)?, u(60)?, u(68)?);
    let (fmt_bytes, fmt_off, list_bytes, list_off) = (u(72)? as usize, u(76)? as usize, u(80)? as usize, u(84)? as usize);
    let words = |o: usize, n: usize| -> Result<Vec<u32>, String> {
        let b = raw.get(o..o + n).ok_or(String::from("liste RLC fuori dal file"))?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    };
    let mut fmt = words(fmt_off, fmt_bytes)?;
    let restore = words(list_off, list_bytes)?;
    // gfx_v8_0_parse_ind_reg_list: voci da 3 parole dopo le 14 della lista diretta,
    // 0xffffffff chiude un gruppo; il terzo elemento diventa l'indice del registro "unico".
    let (mut unique, mut n_unique) = ([0u32; 8], 0usize);
    let (mut starts, mut n_starts) = ([0u32; 10], 0usize);
    let mut i = 14;
    let mut new_entry = true;
    while i < fmt.len() {
        if new_entry {
            new_entry = false;
            if n_starts >= starts.len() - 1 {
                return Err(String::from("troppi gruppi nella lista RLC"));
            }
            starts[n_starts] = i as u32;
            n_starts += 1;
        }
        if fmt[i] == 0xffff_ffff {
            new_entry = true;
            i += 1;
            continue;
        }
        i += 2;
        if i >= fmt.len() {
            break;
        }
        let k = match unique[..n_unique].iter().position(|&x| x == fmt[i]) {
            Some(k) => k,
            None => {
                if n_unique >= unique.len() - 1 {
                    return Err(String::from("troppi indici nella lista RLC"));
                }
                unique[n_unique] = fmt[i];
                n_unique += 1;
                n_unique - 1
            }
        };
        fmt[i] = k as u32;
        i += 1;
    }
    // Tutta la scratch del GPM a zero (dopo un avvio a freddo è casuale; il firmware ne
    // usa altre zone, per esempio il descrittore dello stato iniziale a 0x3d).
    r.w(RLC_GPM_SCRATCH_ADDR, 0);
    for _ in 0..RLC_SCRATCH_WORDS {
        r.w(RLC_GPM_SCRATCH_DATA, 0);
    }
    r.w(RLC_SRM_CNTL, r.r(RLC_SRM_CNTL) | 2); // AUTO_INCR_ADDR
    r.w(RLC_SRM_ARAM_ADDR, 0);
    for w in &restore {
        r.w(RLC_SRM_ARAM_DATA, *w);
    }
    r.w(RLC_GPM_SCRATCH_ADDR, fmt_start);
    for w in &fmt {
        r.w(RLC_GPM_SCRATCH_DATA, *w);
    }
    r.w(RLC_GPM_SCRATCH_ADDR, restore_size_loc);
    r.w(RLC_GPM_SCRATCH_DATA, (restore.len() / 2) as u32);
    r.w(RLC_GPM_SCRATCH_ADDR, offsets_start);
    for w in starts {
        r.w(RLC_GPM_SCRATCH_DATA, w);
    }
    for (k, v) in unique.iter().enumerate() {
        if *v != 0 {
            r.w(RLC_SRM_INDEX_CNTL_ADDR_0 + k as u32, v & 0x3ffff);
            r.w(RLC_SRM_INDEX_CNTL_DATA_0 + k as u32, v >> 20);
        }
    }
    // SRM non attivata: nello stato che funziona (dopo Linux) RLC_SRM_CNTL è 0x2.
    Ok(format!(
        "liste RLC: formato {} parole, ripristino {} parole, {} gruppi, {} indici",
        fmt.len(),
        restore.len(),
        n_starts,
        n_unique
    ))
}

// Anello grafico 0 (CP_RB0), come gfx_v8_0_cp_gfx_resume / gfx_v8_0_cp_gfx_start.
const CP_RB0_BASE: u32 = 0x3040;
const CP_RB0_BASE_HI: u32 = 0x30b1;
const CP_RB0_CNTL: u32 = 0x3041;
const CP_RB0_RPTR_ADDR: u32 = 0x3043;
const CP_RB0_RPTR_ADDR_HI: u32 = 0x3044;
const CP_RB0_WPTR: u32 = 0x3045;
const CP_RB_WPTR_POLL_ADDR_LO: u32 = 0x3046;
const CP_RB_WPTR_POLL_ADDR_HI: u32 = 0x3047;
const CP_DEVICE_ID: u32 = 0x304b;
const CP_ENDIAN_SWAP: u32 = 0x3050;
const CP_RB_VMID: u32 = 0x3051;
const CP_RB_DOORBELL_CONTROL: u32 = 0x3059;
const CP_MAX_CONTEXT: u32 = 0x30ae;
const CP_RB0_RPTR: u32 = 0x21c0;
const CP_RB_WPTR_DELAY: u32 = 0x21c1;
/// Anello grafico nella VRAM (16 KiB) con i puntatori di lettura/scrittura subito dopo.
const VRAM_GFX_RING: u64 = 248 << 20;
const GFX_RING_BYTES: u64 = 16 << 10;

/// Passo "grafica": avvia il processore grafico (ME, PFP, CE) con l'anello 0 e gli fa
/// eseguire lo stato iniziale del contesto (clear state), come Linux prima di usare la GPU.
/// Dopo un avvio a freddo il contesto grafico ha valori casuali: è il candidato per il
/// blocco dell'RLC (che resta su "contesto inattivo in elaborazione").
fn step_gfx() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if r.r(RLC_CNTL) & 1 == 0 {
        return Err(String::from("RLC fermo: prima i passi smc e carica"));
    }
    let before = (r.r(RLC_GPM_INT_DISABLE_TH0), r.r(RLC_GPM_STAT), r.r(0xec21));
    let ring_mc = t.fb_base + VRAM_GFX_RING;
    let rptr_mc = ring_mc + GFX_RING_BYTES;
    let wptr_mc = rptr_mc + 0x40;
    for off in (0..GFX_RING_BYTES + 0x100).step_by(4) {
        vram_w32(&t, VRAM_GFX_RING + off, 0);
    }
    r.w(CP_MAX_CONTEXT, 7);
    r.w(CP_ENDIAN_SWAP, 0);
    r.w(CP_DEVICE_ID, 1);
    r.w(CP_RB_WPTR_DELAY, 0);
    r.w(CP_RB_VMID, 0);
    // 16 KiB = 2^11 parole doppie; blocchi da 2^9; MTYPE UC (3); MIN_IB_AVAILSZ 1.
    let bufsz = 11u32;
    let cntl = bufsz | ((bufsz - 2) << 8) | (3 << 15) | (1 << 22);
    r.w(CP_RB0_CNTL, cntl | (1 << 31)); // RB_RPTR_WR_ENA per azzerare i puntatori
    r.w(CP_RB0_WPTR, 0);
    r.w(CP_RB0_RPTR_ADDR, rptr_mc as u32 & !3);
    r.w(CP_RB0_RPTR_ADDR_HI, (rptr_mc >> 32) as u32 & 0xff);
    r.w(CP_RB_WPTR_POLL_ADDR_LO, wptr_mc as u32 & !3);
    r.w(CP_RB_WPTR_POLL_ADDR_HI, (wptr_mc >> 32) as u32);
    crate::arch::cpu::delay_us(1000);
    r.w(CP_RB0_CNTL, cntl);
    r.w(CP_RB0_BASE, (ring_mc >> 8) as u32);
    r.w(CP_RB0_BASE_HI, (ring_mc >> 40) as u32);
    r.w(CP_RB_DOORBELL_CONTROL, 0);
    // ME, PFP e CE in esecuzione (gfx_v8_0_cp_gfx_enable).
    r.w(CP_ME_CNTL, 0);
    crate::arch::cpu::delay_us(50);
    let pm4 = &clearstate::CLEAR_STATE_PM4;
    for (i, w) in pm4.iter().enumerate() {
        vram_w32(&t, VRAM_GFX_RING + i as u64 * 4, *w);
    }
    r.w(HDP_MEM_COHERENCY_FLUSH_CNTL, 1);
    let _ = r.r(HDP_MEM_COHERENCY_FLUSH_CNTL);
    let n = pm4.len() as u32;
    r.w(CP_RB0_WPTR, n);
    let done = crate::drivers::mmio::wait_until(1_000_000, || r.r(CP_RB0_RPTR) == n);
    crate::arch::cpu::delay_us(10_000);
    let msg = format!(
        "anello grafico: {} parole di stato iniziale, rptr {}/{}; CP_ME_CNTL {:#x} GRBM_STATUS {:#x}; RLC INT_DISABLE_TH0 {:#x} -> {:#x}, GPM_STAT {:#x} -> {:#x}, GPM_DEBUG {:#x} -> {:#x}",
        n,
        r.r(CP_RB0_RPTR),
        n,
        r.r(CP_ME_CNTL),
        r.r(GRBM_STATUS),
        before.0,
        r.r(RLC_GPM_INT_DISABLE_TH0),
        before.1,
        r.r(RLC_GPM_STAT),
        before.2,
        r.r(0xec21)
    );
    if done { Ok(msg) } else { Err(msg) }
}

fn step_load() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if !r.smc_running() {
        return Err(String::from("SMC non in esecuzione: prima il passo smc"));
    }
    init_gfx_constants(r);
    let lists = init_rlc_lists(r)?;
    // Doorbell del MEC abilitati (CP_PQ_STATUS.DOORBELL_ENABLE), come
    // gfx_v8_0_set_mec_doorbell_range di Linux. Le nostre code non usano doorbell, ma
    // senza questo bit il firmware del MEC non mette mai in esecuzione la coda
    // (CP_HQD_HQ_SCHEDULER0 0x80 invece di 0xc0, CPC MESSAGE_BUSY): dopo un avvio di
    // Linux il bit restava acceso e tutto funzionava, dopo un avvio a freddo è 0.
    let pq_before = r.r(CP_PQ_STATUS);
    r.w(CP_PQ_STATUS, pq_before | 2);
    let lists = format!("{}; CP_PQ_STATUS {:#x} -> {:#x}", lists, pq_before, r.r(CP_PQ_STATUS));
    // (id, file, flag "avvia dopo il caricamento")
    let list: [(u16, &str, u16); 7] = [
        (10, "polaris10_rlc.bin", 1),
        (3, "polaris10_ce_2.bin", 0),
        (4, "polaris10_pfp_2.bin", 0),
        (5, "polaris10_me_2.bin", 0),
        (6, "polaris10_mec_2.bin", 1),
        (1, "polaris10_sdma.bin", 0),
        (2, "polaris10_sdma1.bin", 0),
    ];
    let mut entries: Vec<[u8; 28]> = Vec::new();
    let mut off = VRAM_UCODES;
    let entry = |id: u16, version: u32, mc: u64, size: u32, flags: u16| {
        let mut e = [0u8; 28];
        e[0..2].copy_from_slice(&id.to_le_bytes());
        e[2..4].copy_from_slice(&(version as u16).to_le_bytes());
        e[4..8].copy_from_slice(&((mc >> 32) as u32).to_le_bytes());
        e[8..12].copy_from_slice(&(mc as u32).to_le_bytes());
        e[20..24].copy_from_slice(&size.to_le_bytes());
        e[24..26].copy_from_slice(&flags.to_le_bytes());
        e
    };
    let mut loaded = Vec::new();
    for (id, name, flags) in list {
        let u = ucode(name)?;
        let mc = t.fb_base + off;
        vram_write(&t, off, &u.data);
        let aligned = (u.data.len() as u64).div_ceil(4096) * 4096;
        if id == 6 {
            // MEC: il microcodice fino alla tabella di salto, poi la tabella (JT1, JT2) copiata a parte.
            // gfx_firmware_header_v1_0: intestazione comune (32 byte), ucode_feature_version,
            // jt_offset (byte 36), jt_size (byte 40), in parole. Fino al 19/12/2026 erano letti
            // a 40 e 44: lo SMC caricava solo le prime 101 parole del microcodice e il resto era
            // quello rimasto nella memoria del MEC (che non ha reset): funzionava dopo un avvio
            // di Linux, non dopo un'accensione.
            let jt_offset = u32::from_le_bytes(u.raw[36..40].try_into().unwrap()) as usize * 4;
            let jt_size = u32::from_le_bytes(u.raw[40..44].try_into().unwrap()) as usize * 4;
            if jt_offset + jt_size > u.data.len() {
                return Err(format!("{}: tabella di salto fuori dal file", name));
            }
            vram_write(&t, off + aligned, &u.data[jt_offset..jt_offset + jt_size]);
            entries.push(entry(6, u.version, mc, jt_offset as u32, flags));
            entries.push(entry(7, u.version, mc + aligned, jt_size as u32, 0));
            entries.push(entry(8, u.version, mc + aligned, jt_size as u32, 0));
            off += aligned + (jt_size as u64).div_ceil(4096) * 4096;
        } else {
            entries.push(entry(id, u.version, mc, u.data.len() as u32, flags));
            off += aligned;
        }
        loaded.push(format!("{} {} KiB", name, u.data.len() >> 10));
    }
    // TOC: versione 1, numero di voci, voci da 28 byte.
    let mut toc = Vec::new();
    toc.extend_from_slice(&1u32.to_le_bytes());
    toc.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in &entries {
        toc.extend_from_slice(e);
    }
    toc.resize(4096, 0);
    vram_write(&t, VRAM_TOC, &toc);
    let soft = r.smc(SMU7_FIRMWARE_HEADER + FW_HEADER_SOFT_REGS);
    let status_ix = soft + SOFT_REG_UCODE_LOAD_STATUS;
    if soft != 0 {
        r.smc_w(status_ix, 0);
    }
    let smu_buf = t.fb_base + VRAM_SMU_BUFFER;
    let toc_mc = t.fb_base + VRAM_TOC;
    let mut resp = Vec::new();
    resp.push(r.smc_msg(MSG_SMU_DRAM_ADDR_HI, Some((smu_buf >> 32) as u32)));
    resp.push(r.smc_msg(MSG_SMU_DRAM_ADDR_LO, Some(smu_buf as u32)));
    resp.push(r.smc_msg(MSG_DRV_DRAM_ADDR_HI, Some((toc_mc >> 32) as u32)));
    resp.push(r.smc_msg(MSG_DRV_DRAM_ADDR_LO, Some(toc_mc as u32)));
    // RLC_G + SDMA0 + SDMA1 + CE + ME + PFP + MEC
    let mask: u32 = 0x400 | 0x2 | 0x4 | 0x8 | 0x20 | 0x10 | 0x40;
    resp.push(r.smc_msg(MSG_LOAD_UCODES, Some(mask)));
    let done = soft != 0 && crate::drivers::mmio::wait_until(3_000_000, || r.smc(status_ix) & mask == mask);
    let status = if soft != 0 { r.smc(status_ix) } else { 0 };
    // Il firmware dell'RLC, finita la sua inizializzazione, disabilita parte dei suoi
    // interrupt (sotto Linux 0xffff3b80). Se resta 0, riavvio come gfx_v8_0_rlc_resume:
    // stop, reset, liste, avvio.
    let rlc_ok = |r: &Regs| crate::drivers::mmio::wait_until(200_000, || r.r(RLC_GPM_INT_DISABLE_TH0) != 0);
    let mut rlc_note = format!("{}; RLC pronto: {}", lists, if done && rlc_ok(r) { "sì" } else { "no" });
    if done && r.r(RLC_GPM_INT_DISABLE_TH0) == 0 {
        r.w(RLC_CNTL, 0);
        crate::arch::cpu::delay_us(50);
        r.w(GRBM_SOFT_RESET, r.r(GRBM_SOFT_RESET) | (1 << 2));
        crate::arch::cpu::delay_us(50);
        r.w(GRBM_SOFT_RESET, r.r(GRBM_SOFT_RESET) & !(1 << 2));
        crate::arch::cpu::delay_us(50);
        let again = init_rlc_lists(r)?;
        r.w(RLC_CNTL, 1);
        let ok = rlc_ok(r);
        rlc_note = format!("{}; RLC riavviato come Linux ({}): pronto {}", rlc_note, again, if ok { "sì" } else { "no" });
    }
    let after = format!(
        "CP_ME_CNTL={:#010x} CP_MEC_CNTL={:#010x} RLC_CNTL={:#010x} RLC_GPM_STAT={:#010x} GRBM_STATUS={:#010x}",
        r.r(CP_ME_CNTL),
        r.r(CP_MEC_CNTL),
        r.r(RLC_CNTL),
        r.r(RLC_GPM_STAT),
        r.r(GRBM_STATUS)
    );
    let msg = format!(
        "{}: stato {:#x} su {:#x} (risposte SMC {:?}); firmware: {}; dopo: {}; {}",
        if done { "Motori caricati dallo SMC" } else { "Caricamento non completato" },
        status,
        mask,
        resp,
        loaded.join(", "),
        after,
        rlc_note
    );
    if done { Ok(msg) } else { Err(msg) }
}

/// Passo comandato dalla rete o dall'avvio automatico (nel ciclo principale).
pub fn step(name: &str) -> bool {
    capture_initial_registers();
    let res = match name {
        n if n.starts_with("strati-") => match n[7..].parse::<usize>() {
            Ok(k) => {
                llm::MAX_LAYERS.store(k, core::sync::atomic::Ordering::Relaxed);
                Ok(if k == 0 {
                    String::from("strati sulla GPU scelti in base alla VRAM (dal prossimo caricamento)")
                } else {
                    format!("al massimo {} {} sulla GPU (dal prossimo caricamento)", k, if k == 1 { "strato" } else { "strati" })
                })
            }
            Err(_) => Err(String::from("uso: strati-N")),
        },
        n if n.starts_with("schede-") => match n[7..].parse::<usize>() {
            Ok(k) => {
                llm::MAX_GPUS.store(k, core::sync::atomic::Ordering::Relaxed);
                Ok(if k == 0 {
                    String::from("tutte le schede pronte per l'inferenza (dal prossimo caricamento)")
                } else {
                    format!("al massimo {} {} per l'inferenza (dal prossimo caricamento)", k, if k == 1 { "scheda" } else { "schede" })
                })
            }
            Err(_) => Err(String::from("uso: schede-N")),
        },
        n if n.starts_with("gqa-posti-") => match n[10..].parse::<u32>() {
            Ok(k) => {
                llm::GQA_SLOTS.store(if k == 0 { llm::GQA_SLOTS_DEFAULT } else { k }, core::sync::atomic::Ordering::Relaxed);
                Ok(format!("attenzione di un token con {} posti per testa KV (dal prossimo caricamento)", llm::GQA_SLOTS.load(core::sync::atomic::Ordering::Relaxed)))
            }
            Err(_) => Err(String::from("uso: gqa-posti-N (0 = predefinito)")),
        },
        "riposo" => step_rest(true),
        "sveglia" => step_rest(false),
        "consumo" => step_power(),
        n if n.starts_with("riposo-") => match n[7..].parse::<u64>() {
            Ok(s) => Ok(crate::riposo::set_text(s)),
            Err(_) => Err(String::from("uso: riposo-N (secondi, 0 = mai)")),
        },
        "staffetta-0" | "staffetta-1" => {
            llm::RELAY_ON.store(name == "staffetta-1", core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if name == "staffetta-1" {
                "modelli divisi con la CPU: la CPU avvia ogni scheda AMD appena la precedente ha finito, fra un passo e l'altro dei suoi calcoli (predefinito)"
            } else {
                "modelli divisi con la CPU: solo la prima scheda AMD lavora insieme alla CPU, le altre dopo"
            }))
        }
        "sovrapponi-0" | "sovrapponi-1" => {
            crate::ai::OVERLAP.store(name == "sovrapponi-1", core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if name == "sovrapponi-1" {
                "modelli divisi: CPU e GPU sovrapposte nella domanda a blocchi (vale subito)"
            } else {
                "modelli divisi: la CPU aspetta la GPU a ogni blocco della domanda (vale subito)"
            }))
        }
        "gqa-0" | "gqa-1" => {
            llm::GQA.store(name == "gqa-1", core::sync::atomic::Ordering::Relaxed);
            Ok(String::from(if name == "gqa-1" {
                "attenzione di un token per testa KV, attn_gqa (dal prossimo caricamento)"
            } else {
                "attenzione di un token per testa di Q, attn_part (dal prossimo caricamento)"
            }))
        }
        n if n.starts_with("scheda-") => step_select(&n[7..]),
        "attiva" => step_activate(),
        "post" => step_post(),
        "golden" => step_golden(),
        "hdp" => step_hdp(),
        "mc" => step_mc(),
        "vm" => step_vm(),
        "cg-leggi" => step_cg_read(),
        "cg-voto" => step_cg_write(true),
        "cg" => step_cg_write(false),
        "smc" => step_smc(),
        "carica" => step_load(),
        "calcolo" => step_compute(),
        "tabelle" => step_tables(),
        "misura" => step_measure(),
        "clock" => step_clock(false),
        "clock-memoria" => step_clock(true),
        "ventola" => step_fan(),
        "carico" => step_stress(60),
        "sistema" => step_system(),
        "flat" => step_flat(),
        "matvec" => step_matvec(),
        "matvec-k" => step_matvec_k(),
        "matmul-b" => step_matmul_b(),
        "attn-b" => step_attn_b(),
        "attenzione" => step_attention(),
        "riduci" => step_reduce(),
        "modello" => crate::ai::gpu_test(),
        "modello-bias" => crate::ai::gpu_test_bias(),
        "salva" => step_save(),
        // Le prove che riscrivono la VRAM non vanno con un modello caricato sulla scheda (il
        // token successivo eseguirebbe lo schema di prova come comandi).
        "vram" | "sporca" if llm::MODEL_VRAM[SEL.load(core::sync::atomic::Ordering::Relaxed)].load(core::sync::atomic::Ordering::Relaxed) != 0 => {
            Err(String::from("c'è un modello caricato su questa scheda: prima scaricalo (eliminalo dalla memoria o carica un altro modello sulla CPU)"))
        }
        "vram" => step_vram_test(),
        "sporca" => step_dirty(),
        "vram-campioni" => step_vram_samples(),
        "orologi" => step_clock_meter(),
        "scratch-cp" => step_cp_scratch_read(),
        "registri" => step_registers(),
        "grafica" => step_gfx(),
        "kiq" => step_kiq(),
        "dimentica" => crate::disco::forget_firmware().map(|_| String::from("firmware tolti dall'SSD: al prossimo avvio la GPU resta spenta")),
        _ => Err(format!("passo sconosciuto: {}", name)),
    };
    let line = match &res {
        Ok(m) => {
            crate::ok!("GPU AMD, passo {}: {}", name, m);
            format!("passo {}: ok - {}", name, m)
        }
        Err(e) => {
            crate::warn!("GPU AMD, passo {}: {}", name, e);
            format!("passo {}: ERRORE - {}", name, e)
        }
    };
    let ok = res.is_ok();
    STEPS.lock().push(line);
    ok
}

pub fn firmware_list() -> String {
    FIRMWARE.lock().iter().map(|(n, d)| format!("{} ({} byte)", n, d.len())).collect::<Vec<_>>().join(", ")
}

pub fn steps_report() -> String {
    STEPS.lock().join("\n")
}

// ---------------------------------------------------------------------------
// Tappa 4: coda di calcolo (HQD) programmata direttamente e primo programma
// ---------------------------------------------------------------------------

const SRBM_GFX_CNTL: u32 = 0x391;
const SH_MEM_BASES: u32 = 0x230a;
const SH_MEM_APE1_BASE: u32 = 0x230b;
const SH_MEM_APE1_LIMIT: u32 = 0x230c;
const SH_MEM_CONFIG: u32 = 0x230d;
const CP_PQ_WPTR_POLL_CNTL: u32 = 0x3083;
const CP_MQD_BASE_ADDR: u32 = 0x3245;
const CP_MQD_BASE_ADDR_HI: u32 = 0x3246;
const CP_HQD_ACTIVE: u32 = 0x3247;
const CP_HQD_VMID: u32 = 0x3248;
const CP_HQD_PERSISTENT_STATE: u32 = 0x3249;
const CP_HQD_QUANTUM: u32 = 0x324c;
const CP_HQD_PQ_BASE: u32 = 0x324d;
const CP_HQD_PQ_BASE_HI: u32 = 0x324e;
const CP_HQD_PQ_RPTR: u32 = 0x324f;
const CP_HQD_PQ_RPTR_REPORT_ADDR: u32 = 0x3250;
const CP_HQD_PQ_RPTR_REPORT_ADDR_HI: u32 = 0x3251;
const CP_HQD_PQ_WPTR_POLL_ADDR: u32 = 0x3252;
const CP_HQD_PQ_WPTR_POLL_ADDR_HI: u32 = 0x3253;
const CP_HQD_PQ_DOORBELL_CONTROL: u32 = 0x3254;
const CP_HQD_PQ_WPTR: u32 = 0x3255;
const CP_HQD_PQ_CONTROL: u32 = 0x3256;
const CP_HQD_IB_CONTROL: u32 = 0x325a;
const CP_HQD_DEQUEUE_REQUEST: u32 = 0x325d;
const CP_MQD_CONTROL: u32 = 0x3267;
const CP_HQD_EOP_BASE_ADDR: u32 = 0x326a;
const CP_HQD_EOP_BASE_ADDR_HI: u32 = 0x326b;
const CP_HQD_EOP_CONTROL: u32 = 0x326c;
const CP_HQD_ERROR: u32 = 0x3278;
// Registri SH (programmati con il pacchetto SET_SH_REG, base 0x2c00).
const SH_REG_START: u32 = 0x2c00;
const COMPUTE_START_X: u32 = 0x2e04;
const COMPUTE_NUM_THREAD_X: u32 = 0x2e07;
const COMPUTE_PGM_LO: u32 = 0x2e0c;
const COMPUTE_PGM_RSRC1: u32 = 0x2e12;
const COMPUTE_RESOURCE_LIMITS: u32 = 0x2e15;
const COMPUTE_STATIC_THREAD_MGMT_SE0: u32 = 0x2e16;
const COMPUTE_TMPRING_SIZE: u32 = 0x2e18;
const COMPUTE_STATIC_THREAD_MGMT_SE2: u32 = 0x2e19;
const COMPUTE_USER_DATA_0: u32 = 0x2e40;
// Pacchetti PM4 (vid.h).
const PKT3_WRITE_DATA: u32 = 0x37;
const PKT3_DISPATCH_DIRECT: u32 = 0x15;
const PKT3_RELEASE_MEM: u32 = 0x49;
const PKT3_SET_SH_REG: u32 = 0x76;
const PKT3_ACQUIRE_MEM: u32 = 0x58;
const HDP_MEM_COHERENCY_FLUSH_CNTL: u32 = 0x1520;

fn pkt3(op: u32, n: u32) -> u32 {
    (3 << 30) | ((n & 0x3fff) << 16) | ((op & 0xff) << 8)
}

/// Programma di prova (kernel/src/gpu/prova.s, assemblato con LLVM per gfx803).
static PROGRAM_PROVA: &[u8] = include_bytes!("gpu/prova.bin");

// Zone di VRAM per la coda di calcolo.
const VRAM_QUEUE: u64 = 208 << 20;
const Q_RING: u64 = 0;
const Q_RPTR: u64 = 0x1000;
const Q_WPTR: u64 = 0x1040;
const Q_EOP: u64 = 0x2000;
const Q_MQD: u64 = 0x3000;
const Q_FENCE: u64 = 0x4000;
const Q_PROGRAM: u64 = 0x10000;
const Q_OUTPUT: u64 = 0x100000;

/// Prova della VRAM raggiungibile dalla CPU (finestra BAR, da 16 a 256 MiB: i primi
/// 16 MiB sono dello schermo): scrittura e rilettura di due motivi che contengono
/// l'indirizzo (trovano anche gli indirizzi che si sovrappongono). Gli errori sono
/// contati per MiB; le zone del driver sono a 192–246 MiB.
/// Passo "sporca": la GPU riempie la VRAM della scheda scelta con valori diversi da zero
/// (0xC0DE0000 + indice), tranne la zona della coda in uso (programma e argomenti) e gli
/// ultimi 16 MiB (riservati al firmware). Indagine sull'avvio a freddo: un riavvio a caldo
/// conserva la VRAM, che all'accensione invece è casuale; se lo stato buono dipende da
/// dati lasciati da Linux nella VRAM, dopo questo passo e un riavvio la scheda non parte più.
fn step_dirty() -> Result<String, String> {
    let t = target()?;
    let total = (t.regs.r(CONFIG_MEMSIZE) as u64) << 20;
    if total == 0 {
        return Err(String::from("CONFIG_MEMSIZE 0: scheda senza POST"));
    }
    let end = total - (16 << 20);
    // Fuori i microcodici (forse letti ancora dai motori) e la coda.
    let ranges = [(0, VRAM_UCODES), (VRAM_QUEUE + (2 << 20), end)];
    let (mut bytes, mut calls) = (0u64, 0u32);
    let t0 = crate::arch::cpu::rdtsc();
    for (a, b) in ranges {
        let mut off = a;
        while off < b {
            let len = (b - off).min(256 << 20);
            let dst = t.fb_base + off;
            let n = (len / 4) as u32;
            let mut args = Vec::new();
            args.extend_from_slice(&dst.to_le_bytes());
            args.extend_from_slice(&n.to_le_bytes());
            cl_dispatch(&t, "segna", &args, n.div_ceil(256)).map_err(|e| format!("a {} MiB: {}", off >> 20, e))?;
            bytes += len;
            calls += 1;
            off += len;
        }
    }
    // Controllo a campione con la CPU nella finestra BAR0.
    let probe = 16u64 << 20;
    let seen = vram_r32(&t, probe);
    Ok(format!(
        "VRAM riempita: {} MiB su {} in {} lanci ({} ms), esclusi {}-{} MiB (microcodici e coda) e gli ultimi 16 MiB; parola a {} MiB: {:#x}",
        bytes >> 20,
        total >> 20,
        calls,
        crate::arch::cpu::elapsed_us(t0) / 1000,
        VRAM_UCODES >> 20,
        (VRAM_QUEUE >> 20) + 2,
        probe >> 20,
        seen
    ))
}

/// Passo "vram-campioni": alcune parole della VRAM (finestra BAR0) con il valore che vi
/// avrebbe scritto il passo "sporca", per vedere se la VRAM sopravvive ai riavvii.
fn step_vram_samples() -> Result<String, String> {
    let t = target()?;
    let mut out = Vec::new();
    let mut same = 0;
    let offs: [u64; 8] = [1 << 20, 16 << 20, 64 << 20, 128 << 20, 190 << 20, 196 << 20, 220 << 20, 255 << 20];
    for off in offs {
        let start = if off < VRAM_UCODES { 0 } else { VRAM_QUEUE + (2 << 20) };
        let want = 0xC0DE_0000u32.wrapping_add(((off - start) / 4) as u32);
        let got = vram_r32(&t, off);
        if got == want {
            same += 1;
        }
        out.push(format!("{} MiB {:#x}{}", off >> 20, got, if got == want { " (come sporca)" } else { "" }));
    }
    Ok(format!("{} parole su {} come dopo sporca: {}", same, offs.len(), out.join(", ")))
}

const CP_CPC_SCRATCH_INDEX: u32 = 0x2090;
const CP_CPC_SCRATCH_DATA: u32 = 0x2091;
const CP_SCRATCH_INDEX: u32 = 0xc08f;
const CP_SCRATCH_DATA: u32 = 0xc090;
/// Memorie di lavoro del CP con indice e dati: (nome, indice, dati, parole).
const CP_SCRATCHES: [(&str, u32, u32, u32); 2] =
    [("CPC", CP_CPC_SCRATCH_INDEX, CP_CPC_SCRATCH_DATA, 512), ("CP", CP_SCRATCH_INDEX, CP_SCRATCH_DATA, 256)];

/// Passo "scratch-cp": contenuto delle memorie di lavoro del CP (calcolo e grafica).
/// Indagine sull'avvio a freddo: come la scratch dell'RLC potrebbero non avere reset.
fn step_cp_scratch_read() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    let mut out = Vec::new();
    for (name, idx, data, n) in CP_SCRATCHES {
        let saved = r.r(idx);
        let mut words = Vec::new();
        for i in 0..n {
            r.w(idx, i);
            words.push(r.r(data));
        }
        r.w(idx, saved);
        let nz: Vec<String> = words.iter().enumerate().filter(|(_, w)| **w != 0).map(|(i, w)| format!("{}:{:x}", i, w)).collect();
        out.push(format!("{} ({} parole, {} diverse da zero): {}", name, n, nz.len(), nz.iter().take(80).cloned().collect::<Vec<_>>().join(" ")));
    }
    Ok(out.join("; "))
}

const IX_GCK_PLL_TEST_CNTL: u32 = 0xc050_01c0;
const IX_GCK_PLL_TEST_CNTL_2: u32 = 0xc050_01c4;

/// Passo "orologi": misuratore di frequenza dei clock (GCK_PLL_TEST_CNTL: sorgente,
/// riferimento, finestra; GCK_PLL_TEST_CNTL_2: conteggio). Indagine sull'avvio a freddo:
/// il conteggio lasciato dall'accensione vale 3 nello stato cattivo e 6 in quello buono.
/// Solo con lo SMC avviato (registri indiretti dello SMC).
fn step_clock_meter() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if !r.smc_running() {
        return Err(String::from("SMC non in esecuzione: prima il passo smc"));
    }
    let cntl0 = r.smc(IX_GCK_PLL_TEST_CNTL);
    let samples: Vec<String> = (0..4)
        .map(|_| {
            crate::arch::cpu::delay_us(100);
            format!("{:#x}", r.smc(IX_GCK_PLL_TEST_CNTL_2))
        })
        .collect();
    let mut out = Vec::new();
    for src in 0..32u32 {
        let mut vals = Vec::new();
        for window in [0x10u32, 0x7f] {
            let base = src | (window << 10);
            r.smc_w(IX_GCK_PLL_TEST_CNTL, base | (1 << 17));
            crate::arch::cpu::delay_us(20);
            r.smc_w(IX_GCK_PLL_TEST_CNTL, base);
            crate::arch::cpu::delay_us(500);
            vals.push(r.smc(IX_GCK_PLL_TEST_CNTL_2) >> 17);
        }
        out.push(format!("{}:{}/{}", src, vals[0], vals[1]));
    }
    r.smc_w(IX_GCK_PLL_TEST_CNTL, cntl0);
    Ok(format!(
        "prima: CNTL {:#x}, CNTL_2 {}; sorgente:conteggio con finestra 16/127 (riferimento 0): {}",
        cntl0,
        samples.join(" "),
        out.join(" ")
    ))
}

fn step_vram_test() -> Result<String, String> {
    let t = target()?;
    let (start, end): (u64, u64) = (16 << 20, 256 << 20);
    let mut per_mib: Vec<(u64, u32)> = Vec::new();
    let mut samples: Vec<String> = Vec::new();
    let mut total = 0u64;
    let t0 = crate::arch::cpu::rdtsc();
    for pass in 0..2u32 {
        let pat = |off: u64| {
            let v = (off as u32).wrapping_mul(0x9e37_79b1) ^ 0x5a5a_5a5a;
            if pass == 1 { !v } else { v }
        };
        for off in (start..end).step_by(4) {
            vram_w32(&t, off, pat(off));
        }
        for mib in (start >> 20)..(end >> 20) {
            let mut errs = 0u32;
            for off in ((mib << 20)..((mib + 1) << 20)).step_by(4) {
                let (got, want) = (vram_r32(&t, off), pat(off));
                if got != want {
                    errs += 1;
                    if samples.len() < 8 {
                        samples.push(format!("{:#x}: {:#010x} invece di {:#010x}", off, got, want));
                    }
                }
            }
            if errs > 0 {
                total += errs as u64;
                match per_mib.iter_mut().find(|(m, _)| *m == mib) {
                    Some(e) => e.1 += errs,
                    None => per_mib.push((mib, errs)),
                }
            }
        }
    }
    let secs = crate::arch::cpu::elapsed_us(t0) / 1_000_000;
    if total == 0 {
        return Ok(format!("VRAM {}–{} MiB: nessun errore in 2 passate ({} s)", start >> 20, end >> 20, secs));
    }
    let list: Vec<String> = per_mib.iter().take(40).map(|(m, e)| format!("{} MiB: {}", m, e)).collect();
    Err(format!(
        "VRAM {}–{} MiB: {} errori in 2 passate ({} s); per MiB: {}; esempi: {}",
        start >> 20,
        end >> 20,
        total,
        secs,
        list.join(", "),
        samples.join("; ")
    ))
}

/// Registri letti dal passo "registri": gli stessi che legge, in sola lettura, lo
/// script di confronto sotto Linux (debugfs di amdgpu): CP, RLC, GRBM, SH_MEM,
/// COMPUTE, VM/MC_VM/ATC, SRBM, HDP, IH, BIF. Esclusi i registri con effetti alla
/// lettura (porte DATA/UCODE/FIFO, contatori).
const REG_DUMP: &[(u32, u32)] = &[
    (0x390, 0x395), (0x398, 0x399), (0x39b, 0x39e), (0x3a4, 0x3a6), (0x3a8, 0x3ba), (0x500, 0x507),
    (0x50c, 0x515), (0x51e, 0x51f), (0x52c, 0x539), (0x53e, 0x53f), (0x546, 0x547), (0x54e, 0x558),
    (0x55f, 0x560), (0x56f, 0x570), (0x572, 0x573), (0x575, 0x57a), (0x801, 0x802), (0x809, 0x81f),
    (0x82b, 0x82b), (0x891, 0x893), (0x895, 0x897), (0x8a1, 0x8a1), (0x8a5, 0x8a6), (0x998, 0x99d),
    (0x9a4, 0x9a4), (0x9a7, 0x9a8), (0x9d8, 0x9d8), (0xa80, 0xa80), (0xb00, 0xb03), (0xbc9, 0xbd5),
    (0xbf6, 0xbf8), (0xbfb, 0xbfb), (0xc00, 0xc41), (0xc43, 0xc44), (0xcc0, 0xcc7), (0xcc9, 0xcd2),
    (0xcd4, 0xcd8), (0xcdc, 0xce3), (0xce6, 0xcf6), (0xd07, 0xd0b), (0xe00, 0xe0f), (0xe30, 0xe39),
    (0xe3c, 0xe40), (0xe42, 0xe4b), (0x1502, 0x1502), (0x1508, 0x150d), (0x1520, 0x1520),
    (0x1524, 0x1524), (0x1528, 0x1528), (0x1537, 0x1538), (0x2000, 0x2006), (0x2008, 0x2009),
    (0x200c, 0x200f), (0x2014, 0x201f), (0x203f, 0x2047), (0x2084, 0x2089), (0x208b, 0x208b),
    (0x208d, 0x208d), (0x20a7, 0x20a7), (0x20ad, 0x20af), (0x20c0, 0x20c4), (0x219c, 0x21a0),
    (0x21a3, 0x21a3), (0x21b4, 0x21b6), (0x21b8, 0x21b9), (0x21bc, 0x21c2), (0x21d5, 0x21dd),
    (0x21e0, 0x21ea), (0x21f7, 0x21f7), (0x2240, 0x2241), (0x226f, 0x2270), (0x2300, 0x2301),
    (0x2307, 0x2307), (0x230a, 0x230d), (0x2312, 0x2313), (0x2440, 0x2440), (0x244f, 0x244f),
    (0x2451, 0x2451), (0x2541, 0x2542), (0x2580, 0x2581), (0x263c, 0x2641), (0x2644, 0x2673),
    (0x26de, 0x26df), (0x2b03, 0x2b05), (0x2b80, 0x2b80), (0x2e00, 0x2e25), (0x2e7f, 0x2e7f),
    (0x3020, 0x3023), (0x3034, 0x3034), (0x3036, 0x3036), (0x3038, 0x3038), (0x3040, 0x3047),
    (0x3049, 0x3053), (0x3059, 0x305d), (0x3060, 0x306f), (0x3078, 0x307d), (0x3080, 0x3080),
    (0x3083, 0x3096), (0x3099, 0x30bf), (0x31c0, 0x31c2), (0x3240, 0x3241), (0x3245, 0x327a),
    (0x7c00, 0x7c00), (0xc000, 0xc001), (0xc004, 0xc031), (0xc03d, 0xc047), (0xc050, 0xc059),
    (0xc05b, 0xc062), (0xc069, 0xc06a), (0xc06d, 0xc071), (0xc074, 0xc079), (0xc07b, 0xc08e),
    (0xc091, 0xc09b), (0xc0c3, 0xc0d5), (0xc0d7, 0xc0d7), (0xc0ec, 0xc0ee), (0xc0f4, 0xc0f7),
    (0xc0fb, 0xc0fd), (0xec00, 0xec06), (0xec08, 0xec0a), (0xec12, 0xec12), (0xec19, 0xec21),
    (0xec24, 0xec26), (0xec28, 0xec28), (0xec40, 0xec58), (0xec5d, 0xec5f), (0xec61, 0xec6c),
    (0xec6e, 0xec83), (0xec85, 0xec85), (0xec87, 0xec8a), (0xec9b, 0xec9e), (0xeca2, 0xecaa),
    (0xf980, 0xf9cd), (0xfa00, 0xfa06), (0xfa08, 0xfa0e), (0xfa10, 0xfa16), (0xfa18, 0xfa1a),
    (0xfa1c, 0xfa1e), (0xfa20, 0xfa22), (0xfa24, 0xfa24), (0xfa2e, 0xfa2e), (0xfa30, 0xfa32),
];

/// Tutti i registri della parte grafica (GC, uconfig, RLC, CGTT) per il confronto fra
/// avvio a freddo e avvio dopo Linux: trovano i registri senza reset.
const REG_DUMP_GC: &[(u32, u32)] = &[(0x2000, 0x33ff), (0xc000, 0xc3ff), (0xec00, 0xedff), (0xf000, 0xf1ff)];
/// Registri GC con effetti alla lettura (porte DATA/UCODE/FIFO, indici, contatori): esclusi.
const REG_DUMP_GC_SKIP: &[u32] = &[
    0x200a, 0x203c, 0x203d, 0x208e, 0x208f, 0x2090, 0x2091, 0x21a1, 0x21a2, 0x21a4, 0x21de, 0x21df,
    0x222d, 0x222e, 0x222f, 0x2234, 0x2239, 0x223b, 0x223e, 0x2281, 0x2295, 0x22f3, 0x22f5, 0x22f7,
    0x2305, 0x2378, 0x2379, 0x2399, 0x239a, 0x239b, 0x239c, 0x23a0, 0x23a1, 0x23a2, 0x23b0, 0x23b1,
    0x2444, 0x24d6, 0x2528, 0x2529, 0x252e, 0x254c, 0x254d, 0x25c5, 0x25c9, 0x2618, 0x2619, 0x2b17,
    0x2b82, 0x2c0c, 0x2c0d, 0x2c0e, 0x2c0f, 0x2c10, 0x2c11, 0x2c12, 0x2c13, 0x2c14, 0x2c15, 0x2c16,
    0x2c17, 0x2c18, 0x2c19, 0x2c1a, 0x2c1b, 0x2c4c, 0x2c4d, 0x2c4e, 0x2c4f, 0x2c50, 0x2c51, 0x2c52,
    0x2c53, 0x2c54, 0x2c55, 0x2c56, 0x2c57, 0x2c58, 0x2c59, 0x2c5a, 0x2c5b, 0x2c8c, 0x2c8d, 0x2c8e,
    0x2c8f, 0x2c90, 0x2c91, 0x2c92, 0x2c93, 0x2c94, 0x2c95, 0x2c96, 0x2c97, 0x2c98, 0x2c99, 0x2c9a,
    0x2c9b, 0x2ccc, 0x2ccd, 0x2cce, 0x2ccf, 0x2cd0, 0x2cd1, 0x2cd2, 0x2cd3, 0x2cd4, 0x2cd5, 0x2cd6,
    0x2cd7, 0x2cd8, 0x2cd9, 0x2cda, 0x2cdb, 0x2d0c, 0x2d0d, 0x2d0e, 0x2d0f, 0x2d10, 0x2d11, 0x2d12,
    0x2d13, 0x2d14, 0x2d15, 0x2d16, 0x2d17, 0x2d18, 0x2d19, 0x2d1a, 0x2d1b, 0x2d4c, 0x2d4d, 0x2d4e,
    0x2d4f, 0x2d50, 0x2d51, 0x2d52, 0x2d53, 0x2d54, 0x2d55, 0x2d56, 0x2d57, 0x2d58, 0x2d59, 0x2d5a,
    0x2d5b, 0x2e40, 0x2e41, 0x2e42, 0x2e43, 0x2e44, 0x2e45, 0x2e46, 0x2e47, 0x2e48, 0x2e49, 0x2e4a,
    0x2e4b, 0x2e4c, 0x2e4d, 0x2e4e, 0x2e4f, 0x3024, 0x3025, 0x3026, 0x3027, 0x3028, 0x3029, 0x302a,
    0x302b, 0x302c, 0x302d, 0x302e, 0x302f, 0x3030, 0x3031, 0x3032, 0x3033, 0x318f, 0x31d8, 0x31d9,
    0x3280, 0x3281, 0xc002, 0xc003, 0xc05a, 0xc06b, 0xc06c, 0xc08f, 0xc090, 0xc0d6, 0xc0f0, 0xc0f1,
    0xc0f2, 0xc0f3, 0xc0f8, 0xc0f9, 0xc0fa, 0xc200, 0xc243, 0xc340, 0xc341, 0xc342, 0xc343, 0xec27,
    0xec59, 0xec5a, 0xec5b, 0xec5c, 0xec60, 0xec6d, 0xec84, 0xec86, 0xec8b, 0xec8c, 0xec8d, 0xec8e,
    0xec8f, 0xec90, 0xec91, 0xec92, 0xec93, 0xec94, 0xec95, 0xec96, 0xec97, 0xec98, 0xec99, 0xec9a,
];

/// Registri in più (senza confronto con Linux): scratch del VBIOS e di BIF, MC_SEQ_MISC0/1.
const REG_DUMP_EXTRA: &[(u32, u32)] = &[(0x5c9, 0x5d8), (0x150e, 0x150f), (0xa80, 0xa81)];

/// Prima lettura (all'avvio, prima di qualsiasi passo) e ultima lettura del passo "registri"
/// (`GET /api/gpu/registri`).
static REG_DUMP_INITIAL: Mutex<String> = Mutex::new(String::new());
static REG_DUMP_TEXT: Mutex<String> = Mutex::new(String::new());

pub fn registers_text() -> String {
    format!("{}{}", REG_DUMP_INITIAL.lock(), REG_DUMP_TEXT.lock())
}

/// Fotografia dei registri: globali, code HQD 1.0.0 e 1.1.0, SH_MEM per VMID, SMC.
/// Indice e dati dello spazio indiretto PCIE (BIF).
const PCIE_INDEX: u32 = 0xe;
const PCIE_DATA: u32 = 0xf;

/// Fotografia dei registri; con `full` anche i registri indiretti documentati dei PCIE e,
/// se lo SMC è avviato, dello SMC (solo nel passo "registri", mai all'avvio).
fn dump_registers(r: &Regs, tag: &str, full: bool) -> (String, usize) {
    let mut out = format!("# globali{}\n", tag);
    let mut n = 0;
    for &(a, b) in REG_DUMP.iter().chain(REG_DUMP_EXTRA) {
        for i in a..=b {
            out.push_str(&format!("{:#x} {:#x}\n", i, r.r(i)));
            n += 1;
        }
    }
    for (me, pipe, queue) in [(1, 0, 0), (1, 1, 0)] {
        srbm_select(r, me, pipe, queue, 0);
        out.push_str(&format!("# hqd {}.{}.{}{}\n", me, pipe, queue, tag));
        for i in CP_MQD_BASE_ADDR..0x3280 {
            out.push_str(&format!("{:#x} {:#x}\n", i, r.r(i)));
        }
    }
    for vmid in 0..16 {
        srbm_select(r, 0, 0, 0, vmid);
        out.push_str(&format!("# sh_mem vmid {}{}\n", vmid, tag));
        for i in SH_MEM_BASES..=SH_MEM_CONFIG {
            out.push_str(&format!("{:#x} {:#x}\n", i, r.r(i)));
        }
    }
    srbm_select(r, 0, 0, 0, 0);
    out.push_str(&format!("# gc{}\n", tag));
    for &(a, b) in REG_DUMP_GC {
        for i in a..=b {
            if !REG_DUMP_GC_SKIP.contains(&i) {
                out.push_str(&format!("{:#x} {:#x}\n", i, r.r(i)));
            }
        }
    }
    // Memoria scratch del GPM dell'RLC (indirizzo come "registro").
    out.push_str(&format!("# rlc scratch{}\n", tag));
    let old = r.r(RLC_GPM_SCRATCH_ADDR);
    r.w(RLC_GPM_SCRATCH_ADDR, 0);
    for i in 0..RLC_SCRATCH_WORDS {
        out.push_str(&format!("{:#x} {:#x}\n", i, r.r(RLC_GPM_SCRATCH_DATA)));
    }
    r.w(RLC_GPM_SCRATCH_ADDR, old);
    // Memoria dello SMC dopo il firmware (intestazione a 0x20000, tabelle DPM ecc.): 8 parole per riga.
    out.push_str(&format!("# smc sram{}\n", tag));
    for base in (SMC_SRAM_DUMP.0..SMC_SRAM_DUMP.1).step_by(32) {
        out.push_str(&format!("{:#x}", base));
        for k in 0..8 {
            out.push_str(&format!(" {:x}", r.smc(base + k * 4)));
        }
        out.push('\n');
    }
    out.push_str(&format!("# smc{}\n", tag));
    for ix in [IX_SMC_SYSCON_RESET_CNTL, IX_SMC_SYSCON_CLOCK_CNTL_0, IX_SMC_PC_C, IX_FIRMWARE_FLAGS] {
        out.push_str(&format!("{:#x} {:#x}\n", ix, r.smc(ix)));
    }
    let mut n = n;
    // Prima di ogni lettura indiretta una riga sulla console di rete, spedita subito: se la
    // lettura blocca il PC (19/12/2026), l'ultima riga ricevuta dice quale registro.
    let progress = |space: &str, a: u32, name: &str| {
        crate::kprintln!("fotografia {} {:#x} {}", space, a, name);
        crate::console::with_net(|c| c.drain(20_000));
    };
    if full {
        out.push_str(&format!("# pcie ix{}\n", tag));
        for (a, name) in ix::PCIE_IX {
            progress("pcie", a, name);
            r.w(PCIE_INDEX, a);
            let _ = r.r(PCIE_INDEX);
            out.push_str(&format!("{:#x} {:#x} {}\n", a, r.r(PCIE_DATA), name));
            n += 1;
        }
        if r.smc_running() {
            out.push_str(&format!("# smc ix{}\n", tag));
            for (a, name) in ix::SMC_IX {
                progress("smc", a, name);
                out.push_str(&format!("{:#x} {:#x} {}\n", a, r.smc(a), name));
                n += 1;
            }
        }
    }
    (out, n)
}

/// All'avvio della GPU (primo passo o avvio automatico): stato lasciato dal VBIOS.
fn capture_initial_registers() {
    if !REG_DUMP_INITIAL.lock().is_empty() {
        return;
    }
    if let Ok(t) = target() {
        *REG_DUMP_INITIAL.lock() = dump_registers(&t.regs, " iniziali", false).0;
    }
}

/// Passo "registri": fotografia dei registri per il confronto con Linux.
fn step_registers() -> Result<String, String> {
    let t = target()?;
    let (out, n) = dump_registers(&t.regs, "", true);
    *REG_DUMP_TEXT.lock() = out;
    Ok(format!("{} registri globali, code 1.0.0 e 1.1.0, SH_MEM di 16 VMID, SMC (più la lettura iniziale): GET /api/gpu/registri", n))
}

fn vram_r32(t: &Target, off: u64) -> u32 {
    unsafe { read_volatile((t.vram_bar + off) as *const u32) }
}

fn vram_w32(t: &Target, off: u64, v: u32) {
    unsafe { write_volatile((t.vram_bar + off) as *mut u32, v) }
}

/// Seleziona coda (ME, pipe, coda) e VMID per i registri per-coda.
fn srbm_select(r: &Regs, me: u32, pipe: u32, queue: u32, vmid: u32) {
    r.w(SRBM_GFX_CNTL, (pipe & 3) | ((me & 3) << 2) | ((vmid & 15) << 4) | ((queue & 7) << 8));
}

fn deactivate_hqd(r: &Regs) -> bool {
    let mut ok = true;
    if r.r(CP_HQD_ACTIVE) & 1 != 0 {
        r.w(CP_HQD_DEQUEUE_REQUEST, 1);
        ok = crate::drivers::mmio::wait_until(100_000, || r.r(CP_HQD_ACTIVE) & 1 == 0);
    }
    r.w(CP_HQD_DEQUEUE_REQUEST, 0);
    r.w(CP_HQD_PQ_RPTR, 0);
    r.w(CP_HQD_PQ_WPTR, 0);
    ok
}

/// SH_MEM_CONFIG e SH_MEM_BASES del contesto 0 (modificabili per le prove).
/// Modalità GPUVM64: con HSA64 le istruzioni flat nel contesto 0 non scrivono (prova "flat").
static SH_MEM: Mutex<(u32, u32)> = Mutex::new(((3 << 5) | (3 << 8) | (3 << 3), 0x2000_2000));
static PROGRAM_FLAT: &[u8] = include_bytes!("gpu/flat.bin");

/// Passo "flat": scritture flat (assembly e OpenCL) con varie configurazioni della memoria.
fn step_flat() -> Result<String, String> {
    let t = target()?;
    let area = VRAM_QUEUE + Q_OUTPUT;
    let mc = t.fb_base + area;
    let mut out = Vec::new();
    let saved = *SH_MEM.lock();
    let modes: [(&str, u32, u32); 4] = [
        ("HSA64 basi 0x2000", 2 | (3 << 5) | (3 << 8) | (3 << 3), 0x2000_2000),
        ("GPUVM64 basi 0", (3 << 5) | (3 << 8) | (3 << 3), 0),
        ("HSA64 basi 0", 2 | (3 << 5) | (3 << 8) | (3 << 3), 0),
        ("GPUVM64 basi 0x2000", (3 << 5) | (3 << 8) | (3 << 3), 0x2000_2000),
    ];
    for (name, cfg, bases) in modes {
        *SH_MEM.lock() = (cfg, bases);
        let clear = |t: &Target| {
            for i in 0..512u64 {
                vram_w32(t, area + i * 4, 0);
            }
        };
        clear(&t);
        let asm = dispatch(&t, &Dispatch::asm(PROGRAM_FLAT, &[mc as u32, (mc >> 32) as u32], 4, 8, 16));
        let good_asm = (0..256u64).filter(|&i| vram_r32(&t, area + i * 4) == 0x2000 + i as u32).count();
        let first = vram_r32(&t, area);
        clear(&t);
        let mut args = Vec::new();
        args.extend_from_slice(&mc.to_le_bytes());
        args.extend_from_slice(&256u32.to_le_bytes());
        let cl = cl_dispatch(&t, "segna", &args, 1);
        let good_cl = (0..256u64).filter(|&i| vram_r32(&t, area + i * 4) == 0xC0DE_0000 + i as u32).count();
        out.push(format!(
            "{}: assembly {}/256 (prima parola {:#x}{}), OpenCL {}/256 (prima parola {:#x}{})",
            name,
            good_asm,
            first,
            asm.err().map(|e| format!(", {}", e)).unwrap_or_default(),
            good_cl,
            vram_r32(&t, area),
            cl.err().map(|e| format!(", {}", e)).unwrap_or_default()
        ));
    }
    *SH_MEM.lock() = saved;
    Ok(out.join("; "))
}

/// Programmi in OpenCL C compilati con clang (kernel/src/gpu/inferenza.cl, tools/gpu-cl.py).
static PROGRAMS_CL: &[u8] = include_bytes!("gpu/inferenza.bin");
const Q_KERNARG: u64 = 0x5000;

/// Un programma del pacchetto: posizione nel codice e descrittore (formato HSA).
struct ClKernel {
    entry: u64,
    kernarg_size: u32,
    lds: u32,
    rsrc1: u32,
    rsrc2: u32,
    props: u32,
}

fn cl_code() -> &'static [u8] {
    let n = le32(PROGRAMS_CL, 8) as usize;
    &PROGRAMS_CL[16 + n * 128..]
}

fn cl_kernel(name: &str) -> Result<ClKernel, String> {
    let b = PROGRAMS_CL;
    if &b[0..8] != b"ALLMGPU1" {
        return Err(String::from("pacchetto dei programmi GPU non valido"));
    }
    for i in 0..le32(b, 8) as usize {
        let e = &b[16 + i * 128..16 + (i + 1) * 128];
        let len = e[..56].iter().position(|&c| c == 0).unwrap_or(56);
        if &e[..len] == name.as_bytes() {
            let d = &e[64..128];
            return Ok(ClKernel {
                entry: le32(e, 56) as u64,
                lds: le32(d, 0),
                kernarg_size: le32(d, 8),
                rsrc1: le32(d, 0x30),
                rsrc2: le32(d, 0x34),
                props: le16(d, 0x38) as u32,
            });
        }
    }
    Err(format!("programma GPU {} non trovato", name))
}

/// Lancia un programma compilato con clang: argomenti nella VRAM della coda,
/// registri utente come vuole il descrittore (ABI HSA), `groups` gruppi da 256 thread.
fn cl_dispatch(t: &Target, name: &str, args: &[u8], groups: u32) -> Result<(u64, String), String> {
    cl_dispatch_t(t, name, args, groups, 256)
}

/// Come `cl_dispatch` con `threads` thread per gruppo (quelli di reqd_work_group_size).
fn cl_dispatch_t(t: &Target, name: &str, args: &[u8], groups: u32, threads: u32) -> Result<(u64, String), String> {
    let k = cl_kernel(name)?;
    if args.len() as u32 != k.kernarg_size {
        return Err(format!("{}: {} byte di argomenti invece di {}", name, args.len(), k.kernarg_size));
    }
    vram_write(t, VRAM_QUEUE + Q_KERNARG + 0x1000, args);
    let kernarg = t.fb_base + VRAM_QUEUE + Q_KERNARG + 0x1000;
    let mut user = Vec::new();
    for (bit, n) in [(0, 4), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 1)] {
        if k.props & (1 << bit) != 0 {
            if bit == 3 {
                user.extend_from_slice(&[kernarg as u32, (kernarg >> 32) as u32]);
            } else if bit == 1 || bit == 6 {
                return Err(format!("{}: il programma chiede registri utente non gestiti ({:#x})", name, k.props));
            } else {
                user.extend(core::iter::repeat_n(0, n));
            }
        }
    }
    if user.len() as u32 != (k.rsrc2 >> 1) & 0x1f {
        return Err(format!("{}: {} registri utente invece di {}", name, user.len(), (k.rsrc2 >> 1) & 0x1f));
    }
    // LDS_SIZE (unità da 512 byte) va nel registro: con i comandi PM4 non c'è il pacchetto AQL.
    let rsrc2 = (k.rsrc2 & !(0x1ff << 15)) | (k.lds.div_ceil(512) << 15);
    dispatch(
        t,
        &Dispatch {
            program: cl_code(),
            user: &user,
            groups,
            vgprs: 0,
            sgprs: 0,
            prefix: &[],
            entry: k.entry,
            rsrc: Some((k.rsrc1, rsrc2)),
            threads,
        },
    )
}

/// Programmi per la GPU (kernel/src/gpu/*.s, assemblati con LLVM per gfx803).
static PROGRAM_BANDA: &[u8] = include_bytes!("gpu/banda.bin");
static PROGRAM_CALCOLO: &[u8] = include_bytes!("gpu/calcolo.bin");

/// Un lancio di programma sulla coda di calcolo.
struct Dispatch<'a> {
    program: &'a [u8],
    user: &'a [u32],
    groups: u32,
    vgprs: u32,
    sgprs: u32,
    /// Comandi in testa (per esempio una scrittura di prova).
    prefix: &'a [u32],
    /// Programmi compilati con clang: posizione nel codice, registri RSRC1/RSRC2 e
    /// thread per gruppo dal descrittore (per gli altri: 0, None, 64).
    entry: u64,
    rsrc: Option<(u32, u32)>,
    threads: u32,
}

impl<'a> Dispatch<'a> {
    fn asm(program: &'a [u8], user: &'a [u32], groups: u32, vgprs: u32, sgprs: u32) -> Dispatch<'a> {
        Dispatch { program, user, groups, vgprs, sgprs, prefix: &[], entry: 0, rsrc: None, threads: 64 }
    }
}

/// Esegue un programma: coda ME1/pipe 0/coda 0 programmata direttamente (come
/// kgd_hqd_load), comandi PM4, attesa del fence. Restituisce i microsecondi
/// dall'attivazione della coda al fence e una descrizione dello stato.
fn dispatch(t: &Target, d: &Dispatch) -> Result<(u64, String), String> {
    vram_write(t, VRAM_QUEUE + Q_PROGRAM, d.program);
    let pgm_base = t.fb_base + VRAM_QUEUE + Q_PROGRAM;
    let pgm = pgm_base + d.entry;
    let mut ring: Vec<u32> = Vec::new();
    ring.extend_from_slice(d.prefix);
    let set_sh = |ring: &mut Vec<u32>, reg: u32, vals: &[u32]| {
        ring.push(pkt3(PKT3_SET_SH_REG, vals.len() as u32));
        ring.push(reg - SH_REG_START);
        ring.extend_from_slice(vals);
    };
    set_sh(&mut ring, COMPUTE_START_X, &[0, 0, 0]);
    set_sh(&mut ring, COMPUTE_NUM_THREAD_X, &[d.threads, 1, 1]);
    set_sh(&mut ring, COMPUTE_PGM_LO, &[(pgm >> 8) as u32, (pgm >> 40) as u32]);
    // RSRC1: VGPR e SGPR (granularità 4 e 8), denormali, DX10_CLAMP. RSRC2: SGPR utente, id del gruppo in X.
    let (rsrc1, rsrc2) = d.rsrc.unwrap_or((
        ((d.vgprs.max(1) - 1) / 4) | (((d.sgprs.max(1) - 1) / 8) << 6) | (0xc0 << 12) | (1 << 21),
        ((d.user.len() as u32) << 1) | (1 << 7),
    ));
    set_sh(&mut ring, COMPUTE_PGM_RSRC1, &[rsrc1, rsrc2]);
    set_sh(&mut ring, COMPUTE_RESOURCE_LIMITS, &[0]);
    set_sh(&mut ring, COMPUTE_STATIC_THREAD_MGMT_SE0, &[0xffff_ffff, 0xffff_ffff]);
    set_sh(&mut ring, COMPUTE_TMPRING_SIZE, &[0]);
    set_sh(&mut ring, COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xffff_ffff, 0xffff_ffff]);
    set_sh(&mut ring, COMPUTE_USER_DATA_0, d.user);
    ring.extend_from_slice(&[pkt3(PKT3_DISPATCH_DIRECT, 3), d.groups, 1, 1, 1]);
    run_ring(t, &ring, pgm_base)
}

/// Esegue un anello di comandi PM4 (preceduto dall'invalidazione delle cache e
/// seguito dal fence) sulla coda ME1/pipe 0/coda 0 programmata direttamente.
fn run_ring(t: &Target, body: &[u32], pgm_base: u64) -> Result<(u64, String), String> {
    let s = ring_start(t, body)?;
    ring_wait(t, &s, pgm_base)
}

/// Coda avviata da `ring_start` (per `ring_wait`).
struct RingStarted {
    t0: u64,
    wptr: u32,
    was_clean: bool,
    rlc_before: (u32, u32),
}

/// Prima metà di `run_ring`: programma la coda e la avvia senza aspettare (la CPU intanto
/// può fare altro, purché non usi questa scheda fino a `ring_wait`).
fn ring_start(t: &Target, body: &[u32]) -> Result<RingStarted, String> {
    // Schede a riposo: prima di ogni lavoro tornano alle frequenze di lavoro.
    wake();
    let r = &t.regs;
    if r.r(CP_MEC_CNTL) & (1 << 30) != 0 {
        return Err(String::from("motore di calcolo (MEC1) fermo: prima i passi smc e carica"));
    }
    let mc = |off: u64| t.fb_base + VRAM_QUEUE + off;
    let at = |off: u64| VRAM_QUEUE + off;
    // Memoria per i programmi del contesto 0 (come gfx_v8_0_constants_init).
    srbm_select(r, 0, 0, 0, 0);
    // Indirizzi "flat" a 64 bit (GPUVM64), accessi non allineati, memoria non in cache (UC)
    // salvo prove; aperture LDS e privata a 0x2000_0000_0000_0000 (come KFD sulle GPU VI),
    // lontane dalla VRAM (0xF4_0000_0000) e dalla RAM di sistema.
    let (cfg, bases) = *SH_MEM.lock();
    r.w(SH_MEM_CONFIG, cfg);
    r.w(SH_MEM_BASES, bases);
    r.w(SH_MEM_APE1_BASE, 1);
    r.w(SH_MEM_APE1_LIMIT, 0);
    for off in (0..0x5000u64).step_by(4) {
        vram_w32(t, at(off), 0);
    }
    let fence1 = mc(Q_FENCE + 8);
    let mut ring: Vec<u32> = Vec::new();
    // Cache invalidate (istruzioni, costanti, L1, L2) e L2 riscritta: il programma e i
    // dati appena scritti dalla CPU devono essere quelli visti dalla GPU
    // (come gfx_v8_0_emit_mem_sync_compute).
    ring.extend_from_slice(&[
        pkt3(PKT3_ACQUIRE_MEM, 5),
        (1 << 22) | (1 << 23) | (1 << 27) | (1 << 29) | (1 << 18),
        0xffff_ffff,
        0xff,
        0,
        0,
        0x0a,
    ]);
    ring.extend_from_slice(body);
    // Fine: svuotamento delle cache e scrittura del fence (come gfx_v8_0_ring_emit_fence_compute).
    ring.extend_from_slice(&[
        pkt3(PKT3_RELEASE_MEM, 5),
        (1 << 16) | (1 << 17) | (1 << 15) | 0x14 | (5 << 8),
        1 << 29,
        fence1 as u32 & !3,
        (fence1 >> 32) as u32,
        0x5678,
        0,
    ]);
    if ring.len() > 1000 {
        return Err(String::from("troppi comandi per l'anello"));
    }
    for (i, w) in ring.iter().enumerate() {
        vram_w32(t, at(Q_RING + i as u64 * 4), *w);
    }
    let wptr = ring.len() as u32;
    vram_w32(t, at(Q_WPTR), wptr);

    srbm_select(r, 1, 0, 0, 0);
    r.w(CP_PQ_WPTR_POLL_CNTL, r.r(CP_PQ_WPTR_POLL_CNTL) & !(1 << 31));
    let was_clean = deactivate_hqd(r);
    let eop = mc(Q_EOP) >> 8;
    r.w(CP_HQD_VMID, 0);
    r.w(CP_HQD_PERSISTENT_STATE, (r.r(CP_HQD_PERSISTENT_STATE) & !(0x3ff << 8)) | (0x53 << 8));
    r.w(CP_HQD_QUANTUM, 1 | (1 << 4) | (10 << 8));
    let ring_mc = mc(Q_RING) >> 8;
    r.w(CP_HQD_PQ_BASE, ring_mc as u32);
    r.w(CP_HQD_PQ_BASE_HI, (ring_mc >> 32) as u32);
    let rp = mc(Q_RPTR);
    r.w(CP_HQD_PQ_RPTR_REPORT_ADDR, rp as u32 & !3);
    r.w(CP_HQD_PQ_RPTR_REPORT_ADDR_HI, (rp >> 32) as u32 & 0xffff);
    let wp = mc(Q_WPTR);
    r.w(CP_HQD_PQ_WPTR_POLL_ADDR, wp as u32 & !3);
    r.w(CP_HQD_PQ_WPTR_POLL_ADDR_HI, (wp >> 32) as u32 & 0xffff);
    r.w(CP_HQD_PQ_DOORBELL_CONTROL, 0);
    let pq = (r.r(CP_HQD_PQ_CONTROL) & !(0x3f | (0x3f << 8) | (1 << 28) | (1 << 29))) | 9 | (9 << 8) | (1 << 30) | (1 << 31);
    r.w(CP_HQD_PQ_CONTROL, pq);
    r.w(CP_HQD_IB_CONTROL, (r.r(CP_HQD_IB_CONTROL) & !((0x3 << 20) | (0x3 << 27))) | (3 << 20) | (3 << 27));
    r.w(CP_HQD_EOP_BASE_ADDR, eop as u32);
    r.w(CP_HQD_EOP_BASE_ADDR_HI, (eop >> 32) as u32);
    r.w(CP_HQD_EOP_CONTROL, (r.r(CP_HQD_EOP_CONTROL) & !0x3f) | 9);
    let mqd = mc(Q_MQD);
    r.w(CP_MQD_BASE_ADDR, mqd as u32 & !3);
    r.w(CP_MQD_BASE_ADDR_HI, (mqd >> 32) as u32);
    r.w(CP_MQD_CONTROL, r.r(CP_MQD_CONTROL) & !0xf);
    // Le scritture della CPU attraverso la finestra BAR0 passano dall'HDP: svuotarlo.
    r.w(HDP_MEM_COHERENCY_FLUSH_CNTL, 1);
    let _ = r.r(HDP_MEM_COHERENCY_FLUSH_CNTL);
    // Il puntatore di scrittura indica già tutti i comandi: la coda parte all'attivazione.
    r.w(CP_HQD_PQ_WPTR, wptr);
    let rlc_before = (r.r(RLC_GPM_INT_DISABLE_TH0), r.r(0xec21));
    let t0 = crate::arch::cpu::rdtsc();
    r.w(CP_HQD_ACTIVE, 1);
    srbm_select(r, 0, 0, 0, 0);
    Ok(RingStarted { t0, wptr, was_clean, rlc_before })
}

/// Come `ring_wait` senza aspettare: se il fence della coda avviata è arrivato la toglie e
/// dice vero (poi non va più aspettata).
fn ring_poll(t: &Target) -> bool {
    if vram_r32(t, VRAM_QUEUE + Q_FENCE + 8) != 0x5678 {
        return false;
    }
    let r = &t.regs;
    srbm_select(r, 1, 0, 0, 0);
    deactivate_hqd(r);
    srbm_select(r, 0, 0, 0, 0);
    true
}

/// Seconda metà di `run_ring`: aspetta il fence della coda avviata e la toglie.
fn ring_wait(t: &Target, s: &RingStarted, pgm_base: u64) -> Result<(u64, String), String> {
    let r = &t.regs;
    let at = |off: u64| VRAM_QUEUE + off;
    let (t0, wptr, was_clean, rlc_before) = (s.t0, s.wptr, s.was_clean, s.rlc_before);
    let done = crate::drivers::mmio::wait_until(5_000_000, || vram_r32(t, at(Q_FENCE + 8)) == 0x5678);
    let us = crate::arch::cpu::elapsed_us(t0);
    srbm_select(r, 1, 0, 0, 0);
    let state = format!(
        "coda {}, {} comandi, rptr {}/{}, errore {:#x}, GRBM_STATUS {:#010x}",
        if was_clean { "pulita" } else { "non disattivata" },
        wptr,
        r.r(CP_HQD_PQ_RPTR),
        wptr,
        r.r(CP_HQD_ERROR),
        r.r(GRBM_STATUS)
    );
    if done {
        deactivate_hqd(r);
        srbm_select(r, 0, 0, 0, 0);
        return Ok((us, state));
    }
    // Lavoro bloccato: stato delle wave ancora vive (come il debugfs di amdgpu), poi
    // rimozione della coda azzerando le wave, perché le prove successive possano girare.
    srbm_select(r, 0, 0, 0, 0);
    let waves = dump_waves(r, pgm_base);
    srbm_select(r, 1, 0, 0, 0);
    r.w(CP_HQD_DEQUEUE_REQUEST, 2);
    let freed = crate::drivers::mmio::wait_until(500_000, || r.r(CP_HQD_ACTIVE) & 1 == 0);
    r.w(CP_HQD_DEQUEUE_REQUEST, 0);
    srbm_select(r, 0, 0, 0, 0);
    let after = format!(
        "coda {}, GRBM_STATUS dopo {:#010x}; RLC_GPM_INT_DISABLE_TH0 {:#x} RLC_GPM_DEBUG {:#x} RLC_GPM_STAT {:#x}",
        if freed { "tolta azzerando le wave" } else { "NON tolta" },
        r.r(GRBM_STATUS),
        r.r(RLC_GPM_INT_DISABLE_TH0),
        r.r(0xec21),
        r.r(RLC_GPM_STAT)
    );
    Err(format!(
        "fence non arrivato entro 5 s: {}; wave: {}; {}; RLC prima dell'attivazione: INT_DISABLE_TH0 {:#x} DEBUG {:#x}; SMC: PC {:#x}, risposta al messaggio Test {:#x}",
        state,
        waves,
        after,
        rlc_before.0,
        rlc_before.1,
        r.smc(IX_SMC_PC_C),
        r.smc_msg(MSG_TEST, Some(0x20000))
    ))
}

const GRBM_GFX_INDEX: u32 = 0xc200;
const SQ_IND_INDEX: u32 = 0x2378;
const SQ_IND_DATA: u32 = 0x2379;

// ---------------------------------------------------------------------------
// KIQ (Kernel Interface Queue): coda di calcolo mappata dal firmware del MEC
// ---------------------------------------------------------------------------
//
// Linux non programma direttamente le code di calcolo: programma solo la KIQ (ME2,
// pipe 1, coda 0) e le registra con i pacchetti SET_RESOURCES e MAP_QUEUES, così il
// firmware del MEC prepara il suo stato interno per la coda (CP_HQD_HQ_SCHEDULER0).
// Quello stato sopravvive ai riavvii a caldo: dopo Linux la nostra programmazione diretta
// funzionava, dopo un avvio a freddo il MEC non metteva mai in esecuzione la coda.

const CP_HQD_IQ_TIMER: u32 = 0x325b;
const CP_HQD_EOP_RPTR: u32 = 0x326d;
const CP_HQD_EOP_WPTR: u32 = 0x326e;
const CP_HQD_EOP_EVENTS: u32 = 0x326f;
const CP_HQD_CTX_SAVE_CONTROL: u32 = 0x3272;
const CP_HQD_EOP_WPTR_MEM: u32 = 0x3279;
/// Ultimo registro dell'immagine HQD (CP_HQD_EOP_DONES).
const HQD_LAST: u32 = 0x327a;
const CP_HQD_HQ_SCHEDULER0: u32 = 0x3265;
const RLC_CP_SCHEDULERS: u32 = 0xecaa;
const PKT3_SET_RESOURCES: u32 = 0xa0;
const PKT3_MAP_QUEUES: u32 = 0xa2;
/// Zona della KIQ nella VRAM: anello 4 KiB, puntatori, EOP, MQD.
const VRAM_KIQ: u64 = 250 << 20;
const KIQ: (u32, u32, u32) = (2, 1, 0);

type HqdImage = [u32; (HQD_LAST - CP_MQD_BASE_ADDR + 1) as usize];

/// Immagine dei registri HQD come gfx_v8_0_mqd_init (coda selezionata con srbm_select):
/// anello di 2^ring_log2 parole doppie, EOP da 4 KiB, MTYPE UC, senza doorbell.
fn hqd_image(r: &Regs, ring_mc: u64, ring_log2: u32, rptr_mc: u64, wptr_mc: u64, eop_mc: u64, mqd_mc: u64, wptr: u32, kiq: bool) -> HqdImage {
    let mut img: HqdImage = [0; (HQD_LAST - CP_MQD_BASE_ADDR + 1) as usize];
    for (i, v) in img.iter_mut().enumerate() {
        *v = r.r(CP_MQD_BASE_ADDR + i as u32);
    }
    let mut set = |reg: u32, v: u32| img[(reg - CP_MQD_BASE_ADDR) as usize] = v;
    set(CP_MQD_BASE_ADDR, mqd_mc as u32 & !3);
    set(CP_MQD_BASE_ADDR_HI, (mqd_mc >> 32) as u32);
    set(CP_HQD_ACTIVE, kiq as u32);
    set(CP_HQD_VMID, 0);
    set(CP_HQD_PQ_BASE, (ring_mc >> 8) as u32);
    set(CP_HQD_PQ_BASE_HI, (ring_mc >> 40) as u32);
    set(CP_HQD_PQ_RPTR, 0);
    set(CP_HQD_PQ_RPTR_REPORT_ADDR, rptr_mc as u32 & !3);
    set(CP_HQD_PQ_RPTR_REPORT_ADDR_HI, (rptr_mc >> 32) as u32 & 0xffff);
    set(CP_HQD_PQ_WPTR_POLL_ADDR, wptr_mc as u32 & !3);
    set(CP_HQD_PQ_WPTR_POLL_ADDR_HI, (wptr_mc >> 32) as u32 & 0xffff);
    set(CP_HQD_PQ_DOORBELL_CONTROL, 0);
    set(CP_HQD_PQ_WPTR, wptr);
    set(CP_HQD_DEQUEUE_REQUEST, 0);
    set(CP_HQD_EOP_BASE_ADDR, (eop_mc >> 8) as u32);
    set(CP_HQD_EOP_BASE_ADDR_HI, (eop_mc >> 40) as u32);
    let cur = |reg: u32| r.r(reg);
    let pq = (cur(CP_HQD_PQ_CONTROL) & !(0x3f | (0x3f << 8) | (1 << 28) | (1 << 29)))
        | (ring_log2 - 1)
        | ((ring_log2 - 1) << 8)
        | (1 << 30)
        | (1 << 31);
    set(CP_HQD_PQ_CONTROL, pq);
    set(CP_HQD_PERSISTENT_STATE, (cur(CP_HQD_PERSISTENT_STATE) & !(0x3ff << 8)) | (0x53 << 8));
    set(CP_HQD_IB_CONTROL, (cur(CP_HQD_IB_CONTROL) & !(0x30_0000 | 0x1800_0000)) | (3 << 20) | (3 << 27));
    set(CP_HQD_IQ_TIMER, (cur(CP_HQD_IQ_TIMER) & !0x1800_0000) | (3 << 27));
    set(CP_HQD_CTX_SAVE_CONTROL, (cur(CP_HQD_CTX_SAVE_CONTROL) & !0x6) | (3 << 1));
    set(CP_MQD_CONTROL, cur(CP_MQD_CONTROL) & !0xf);
    set(CP_HQD_EOP_CONTROL, (cur(CP_HQD_EOP_CONTROL) & !0x3f) | 9);
    if !kiq {
        set(CP_HQD_QUANTUM, 1 | (1 << 4) | (10 << 8));
    }
    img
}

/// MQD in memoria (struttura vi_mqd_allocation): intestazione, registri del dispatch,
/// immagine HQD dalla parola 128, maschere dinamiche di CU e RB subito dopo (0x808, 0x80c).
fn write_mqd(t: &Target, off: u64, mqd_mc: u64, img: &HqdImage) {
    let mut m = [0u32; 516];
    m[0] = 0xC031_0800;
    m[11] = 1;
    for i in [23, 24, 26, 27] {
        m[i] = 0xffff_ffff;
    }
    m[32] = 3;
    let cu = mqd_mc + 0x808;
    m[126] = cu as u32;
    m[127] = (cu >> 32) as u32;
    m[128..128 + img.len()].copy_from_slice(img);
    m[514] = 0xffff_ffff;
    m[515] = 0xffff_ffff;
    let b: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
    vram_write(t, off, &b);
}

/// Scrittura dei registri HQD nell'ordine di gfx_v8_0_mqd_commit (ACTIVE per ultimo).
fn commit_hqd(r: &Regs, img: &HqdImage) {
    let v = |reg: u32| img[(reg - CP_MQD_BASE_ADDR) as usize];
    r.w(CP_PQ_WPTR_POLL_CNTL, r.r(CP_PQ_WPTR_POLL_CNTL) & !(1 << 31));
    for reg in CP_HQD_VMID..=CP_HQD_EOP_CONTROL {
        r.w(reg, v(reg));
    }
    for reg in [CP_HQD_EOP_RPTR, CP_HQD_EOP_WPTR, CP_HQD_EOP_WPTR_MEM] {
        r.w(reg, v(reg));
    }
    for reg in CP_HQD_EOP_EVENTS..=CP_HQD_ERROR {
        r.w(reg, v(reg));
    }
    for reg in CP_MQD_BASE_ADDR..=CP_HQD_ACTIVE {
        r.w(reg, v(reg));
    }
}

/// Passo "kiq": KIQ programmata come Linux e coda di calcolo ME1/pipe 0/coda 0 mappata dal
/// firmware del MEC con SET_RESOURCES + MAP_QUEUES.
fn step_kiq() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    if r.r(CP_MEC_CNTL) & ((1 << 28) | (1 << 30)) != 0 {
        return Err(String::from("MEC fermo: prima i passi smc e carica"));
    }
    // Coda di calcolo: anello vuoto, MQD in VRAM (stesse zone di run_ring).
    let q = |off: u64| t.fb_base + VRAM_QUEUE + off;
    for off in (0..0x5000u64).step_by(4) {
        vram_w32(&t, VRAM_QUEUE + off, 0);
    }
    srbm_select(r, 1, 0, 0, 0);
    let was_active = r.r(CP_HQD_ACTIVE) & 1;
    deactivate_hqd(r);
    let cimg = hqd_image(r, q(Q_RING), 10, q(Q_RPTR), q(Q_WPTR), q(Q_EOP), q(Q_MQD), 0, false);
    write_mqd(&t, VRAM_QUEUE + Q_MQD, q(Q_MQD), &cimg);
    // KIQ: anello con i pacchetti, poi programmazione diretta e attivazione.
    let k = |off: u64| t.fb_base + VRAM_KIQ + off;
    for off in (0..0x4000u64).step_by(4) {
        vram_w32(&t, VRAM_KIQ + off, 0);
    }
    let cmq = q(Q_MQD);
    let wp = q(Q_WPTR);
    let pk = [
        pkt3(PKT3_SET_RESOURCES, 6),
        0,
        1, // maschera delle code: ME1 pipe 0 coda 0
        0,
        0,
        0,
        0,
        0,
        pkt3(PKT3_MAP_QUEUES, 5),
        1 << 29, // una coda, motore di calcolo, VMID 0
        0,       // doorbell 0, coda 0, pipe 0, ME1
        cmq as u32,
        (cmq >> 32) as u32,
        wp as u32,
        (wp >> 32) as u32,
    ];
    for (i, w) in pk.iter().enumerate() {
        vram_w32(&t, VRAM_KIQ + i as u64 * 4, *w);
    }
    r.w(HDP_MEM_COHERENCY_FLUSH_CNTL, 1);
    let _ = r.r(HDP_MEM_COHERENCY_FLUSH_CNTL);
    let sched_before = r.r(RLC_CP_SCHEDULERS);
    r.w(RLC_CP_SCHEDULERS, (sched_before & !0xff) | 0x80 | (KIQ.0 << 5) | (KIQ.1 << 3) | KIQ.2);
    srbm_select(r, KIQ.0, KIQ.1, KIQ.2, 0);
    deactivate_hqd(r);
    let kimg = hqd_image(r, k(0), 10, k(0x1000), k(0x1040), k(0x2000), k(0x3000), pk.len() as u32, true);
    write_mqd(&t, VRAM_KIQ + 0x3000, k(0x3000), &kimg);
    commit_hqd(r, &kimg);
    let n = pk.len() as u32;
    let done = crate::drivers::mmio::wait_until(1_000_000, || r.r(CP_HQD_PQ_RPTR) == n);
    let kiq_state = (r.r(CP_HQD_ACTIVE), r.r(CP_HQD_PQ_RPTR), r.r(CP_HQD_ERROR));
    srbm_select(r, 1, 0, 0, 0);
    let mapped = crate::drivers::mmio::wait_until(200_000, || r.r(CP_HQD_ACTIVE) & 1 != 0);
    let cq = (r.r(CP_HQD_ACTIVE), r.r(CP_HQD_PQ_BASE), r.r(CP_HQD_HQ_SCHEDULER0), r.r(CP_MQD_BASE_ADDR));
    srbm_select(r, 0, 0, 0, 0);
    let msg = format!(
        "KIQ ME{}/pipe {}/coda {} (RLC_CP_SCHEDULERS {:#x} -> {:#x}): attiva {}, rptr {}/{}, errore {:#x}; coda di calcolo prima attiva {}, dopo MAP_QUEUES attiva {} (PQ_BASE {:#x}, HQ_SCHEDULER0 {:#x}, MQD {:#x})",
        KIQ.0,
        KIQ.1,
        KIQ.2,
        sched_before,
        r.r(RLC_CP_SCHEDULERS),
        kiq_state.0,
        kiq_state.1,
        n,
        kiq_state.2,
        was_active,
        cq.0,
        cq.1,
        cq.2,
        cq.3
    );
    if done && mapped { Ok(msg) } else { Err(msg) }
}

/// Wave vive sulla GPU: posizione nel programma, stato, eccezioni (TRAPSTS), istruzione.
fn dump_waves(r: &Regs, pgm_base: u64) -> String {
    let rd = |simd: u32, wave: u32, ix: u32| {
        r.w(SQ_IND_INDEX, wave | (simd << 4) | (ix << 16) | (1 << 13));
        r.r(SQ_IND_DATA)
    };
    let mut out = Vec::new();
    let mut count = 0;
    for se in 0..4u32 {
        for cu in 0..16u32 {
            r.w(GRBM_GFX_INDEX, (se << 16) | cu);
            for simd in 0..4u32 {
                for wave in 0..10u32 {
                    let st = rd(simd, wave, 0x12);
                    if st & 0x1_0000 == 0 || st == 0xffff_ffff {
                        continue;
                    }
                    count += 1;
                    if out.len() < 4 {
                        let pc = ((rd(simd, wave, 0x19) as u64) << 32) | rd(simd, wave, 0x18) as u64;
                        out.push(format!(
                            "SE{} CU{} SIMD{} W{}: pc +{:#x} status {:#x} trapsts {:#x} istruzione {:08x} {:08x} exec {:#x} m0 {:#x}",
                            se,
                            cu,
                            simd,
                            wave,
                            pc.wrapping_sub(pgm_base),
                            st,
                            rd(simd, wave, 0x13),
                            rd(simd, wave, 0x1a),
                            rd(simd, wave, 0x1b),
                            rd(simd, wave, 0x27e),
                            rd(simd, wave, 0x27c)
                        ));
                    }
                }
            }
        }
    }
    r.w(GRBM_GFX_INDEX, 0xe000_0000);
    format!("{} vive; {}", count, out.join(" | "))
}

fn step_compute() -> Result<String, String> {
    let t = target()?;
    let at = |off: u64| VRAM_QUEUE + off;
    for i in 0..256u64 {
        vram_w32(&t, at(Q_OUTPUT + i * 4), 0xdead_beef);
    }
    let out_mc = t.fb_base + VRAM_QUEUE + Q_OUTPUT;
    let fence0 = t.fb_base + VRAM_QUEUE + Q_FENCE;
    let prefix = [pkt3(PKT3_WRITE_DATA, 3), (5 << 8) | (1 << 20), fence0 as u32, (fence0 >> 32) as u32, 0x1234];
    let (us, state) = dispatch(
        &t,
        &Dispatch { prefix: &prefix, ..Dispatch::asm(PROGRAM_PROVA, &[out_mc as u32, (out_mc >> 32) as u32], 4, 4, 16) },
    )?;
    let good = (0..256u64).filter(|&i| vram_r32(&t, at(Q_OUTPUT + i * 4)) == 0x1000 + i as u32).count();
    let msg = format!(
        "{} us, fence di prova {:#x}, {}; risultati corretti {}/256",
        us,
        vram_r32(&t, at(Q_FENCE)),
        state,
        good
    );
    if good == 256 { Ok(format!("PROGRAMMA ESEGUITO SULLA GPU: {}", msg)) } else { Err(msg) }
}

/// Temperatura (°C) e ventola (% del massimo) dal controllo termico.
fn thermal(r: &Regs) -> (u32, u32) {
    let t = (r.smc(IX_CG_MULT_THERMAL_STATUS) >> 9) & 0x3ff;
    // Bit 9: lettura non valida (come smu7_thermal_get_temperature: si considera il massimo).
    let temp = if t & 0x200 != 0 { 255 } else { t & 0x1ff };
    let duty = (r.smc(IX_CG_THERMAL_STATUS) >> 9) & 0xff;
    let max = r.smc(IX_CG_FDO_CTRL1) & 0xff;
    (temp, if max != 0 { duty * 100 / max } else { 0 })
}

// Zone di VRAM per le misure (oltre la finestra BAR0: le raggiunge solo la GPU).
const VRAM_BENCH_SRC: u64 = 256 << 20;
const VRAM_BENCH_LEN: u64 = 256 << 20;
const VRAM_BENCH_OUT: u64 = 512 << 20;

/// Passo "misura": banda della VRAM e potenza di calcolo, con la temperatura.
fn step_measure() -> Result<String, String> {
    let t = target()?;
    let (t0, fan) = thermal(&t.regs);
    let src = t.fb_base + VRAM_BENCH_SRC;
    let out = t.fb_base + VRAM_BENCH_OUT;
    let groups = (VRAM_BENCH_LEN / 4096) as u32;
    let user = [src as u32, (src >> 32) as u32, out as u32, (out >> 32) as u32];
    let (us_mem, _) =
        dispatch(&t, &Dispatch::asm(PROGRAM_BANDA, &user, groups, 20, 24))?;
    let gbs = VRAM_BENCH_LEN as f64 / us_mem as f64 / 1e3;
    let groups_alu: u32 = 16384;
    let (us_alu, state) = dispatch(
        &t,
        &Dispatch::asm(PROGRAM_CALCOLO, &[out as u32, (out >> 32) as u32], groups_alu, 24, 16),
    )?;
    let flop = groups_alu as f64 * 64.0 * 256.0 * 16.0 * 2.0;
    let gflops = flop / us_alu as f64 / 1e3;
    let (t1, _) = thermal(&t.regs);
    Ok(format!(
        "banda VRAM {:.1} GB/s ({} MiB in {} us), calcolo {:.0} GFLOPS ({} us); temperatura {} -> {} °C, ventola {}%; {}",
        gbs,
        VRAM_BENCH_LEN >> 20,
        us_mem,
        gflops,
        us_alu,
        t0,
        t1,
        fan,
        state
    ))
}

/// Passo "carico": calcolo continuo per `secs` secondi, con ventola e
/// protezione termica attive; temperatura e ventola ogni 10 s.
fn step_stress(secs: u64) -> Result<String, String> {
    let t = target()?;
    if !COOLING.lock().get(t.card).is_some_and(|c| c.on) {
        return Err(String::from("prima il passo ventola (o clock)"));
    }
    let out = t.fb_base + VRAM_BENCH_OUT;
    let groups: u32 = 65536;
    let flop_per = groups as f64 * 64.0 * 256.0 * 16.0 * 2.0;
    let start = crate::arch::cpu::rdtsc();
    let (t_start, _) = thermal(&t.regs);
    let mut samples = Vec::new();
    let (mut n, mut gpu_us, mut last_s) = (0u64, 0u64, 0u64);
    loop {
        let (us, _) = dispatch(
            &t,
            &Dispatch::asm(PROGRAM_CALCOLO, &[out as u32, (out >> 32) as u32], groups, 24, 16),
        )?;
        n += 1;
        gpu_us += us;
        crate::net::poll();
        let s = crate::arch::cpu::elapsed_us(start) / 1_000_000;
        if s != last_s {
            last_s = s;
            tick();
            if s % 10 == 0 {
                let (temp, fan) = thermal(&t.regs);
                samples.push(format!("{} s: {} °C, ventola {}% ({} giri/min)", s, temp, fan, fan_rpm(&t.regs)));
            }
            if s >= secs {
                break;
            }
        }
    }
    let all = COOLING.lock();
    let c = &all[t.card];
    Ok(format!(
        "{} lanci in {} s, {:.0} GFLOPS medi; partenza {} °C, massima {} °C{}; {}",
        n,
        secs,
        flop_per * n as f64 / gpu_us.max(1) as f64 / 1e3,
        t_start,
        c.peak,
        if c.throttled { ", clock ridotto per la temperatura" } else { "" },
        samples.join(", ")
    ))
}

/// Passo "clock" / "clock-memoria": livello massimo della tabella PowerPlay
/// con le tabelle di comando del VBIOS (SetVoltage, SetEngineClock, SetMemoryClock).
fn step_clock(memory: bool) -> Result<String, String> {
    let t = target()?;
    let (temp, _) = thermal(&t.regs);
    if temp > 75 {
        return Err(format!("temperatura troppo alta per aumentare i clock: {} °C", temp));
    }
    // Mai clock alti senza la ventola governata dalla temperatura.
    if !COOLING.lock().get(t.card).is_some_and(|c| c.on) {
        step_fan()?;
    }
    let fan = thermal(&t.regs).1;
    let caps = CAPTURE.lock();
    let c = caps.get(sel()).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let mut a = crate::atom::Atom::new(c.rom.clone())?;
    let mut card = MmioCard(c.dev.bars[5]);
    drop(caps);
    let pps = POWERPLAY.lock();
    let pp = pps[t.card].as_ref().ok_or("prima il passo tabelle")?;
    let mut notes = Vec::new();
    let set_voltage = |a: &mut crate::atom::Atom, card: &mut MmioCard, kind: u32, mv: u16| -> Result<String, String> {
        // SET_VOLTAGE_PARAMETERS: tipo, modo 0 (imposta), livello in mV.
        let mut ps = [kind | ((mv as u32) << 16), 0, 0, 0];
        a.execute(card, 67, &mut ps)?;
        Ok(format!("tensione tipo {} a {} mV ({} scritture{})", kind, mv, a.writes.len(), warn_list(a)))
    };
    if !memory {
        let top = pp.sclk.iter().filter(|l| l.vddc != 0).max_by_key(|l| l.clock).ok_or("nessun livello SCLK")?.clone();
        notes.push(set_voltage(&mut a, &mut card, 1, top.vddc)?);
        let mut ps = [top.clock & 0xff_ffff, 0, 0, 0, 0, 0, 0, 0];
        a.execute(&mut card, 10, &mut ps)?;
        notes.push(format!("SCLK {} MHz ({} scritture{})", top.clock / 100, a.writes.len(), warn_list(&a)));
        CLOCKS.lock()[t.card].0 = top.clock;
    } else {
        let top = pp.mclk.iter().max_by_key(|l| l.clock).ok_or("nessun livello MCLK")?.clone();
        if top.vddci != 0 {
            notes.push(set_voltage(&mut a, &mut card, 4, top.vddci)?);
        }
        let mut ps = [top.clock & 0xff_ffff, 0, 0, 0, 0, 0, 0, 0];
        a.execute(&mut card, 11, &mut ps)?;
        notes.push(format!("MCLK {} MHz ({} scritture{})", top.clock / 100, a.writes.len(), warn_list(&a)));
        CLOCKS.lock()[t.card].1 = top.clock;
    }
    let (t1, _) = thermal(&t.regs);
    Ok(format!("{}; temperatura {} -> {} °C, ventola {}%", notes.join(", "), temp, t1, fan))
}

fn warn_list(a: &crate::atom::Atom) -> String {
    if a.warnings.is_empty() { String::new() } else { format!(", avvisi: {}", a.warnings.join(" | ")) }
}

// ---------------------------------------------------------------------------
// Clock: tabelle PowerPlay del VBIOS e tensioni EVV (interprete ATOM)
// ---------------------------------------------------------------------------

/// Registri per l'interprete ATOM: diretti nel BAR dei registri, oltre con MM_INDEX/MM_DATA.
struct MmioCard(u64);

impl crate::atom::Card for MmioCard {
    fn reg_read(&mut self, idx: u32) -> u32 {
        let r = Regs(self.0);
        if (idx as u64) * 4 < 256 * 1024 {
            r.r(idx)
        } else {
            r.w(MM_INDEX, idx * 4);
            r.r(MM_DATA)
        }
    }
    fn reg_write(&mut self, idx: u32, v: u32) {
        let r = Regs(self.0);
        if (idx as u64) * 4 < 256 * 1024 {
            r.w(idx, v)
        } else {
            r.w(MM_INDEX, idx * 4);
            r.w(MM_DATA, v)
        }
    }
}

/// Livello DPM del VBIOS: clock in unità da 10 kHz, tensione in mV.
#[derive(Clone, Default)]
pub struct Level {
    pub clock: u32,
    pub vddc: u16,
    pub vddc_id: u16,
    pub vddci: u16,
    pub mvdd: u16,
}

/// Curva della ventola del produttore (ATOM_Polaris_Fan_Table): temperature in °C, PWM in %.
#[derive(Clone, Copy)]
pub struct FanTable {
    pub t_min: u32,
    pub t_med: u32,
    pub t_high: u32,
    pub pwm_min: u32,
    pub pwm_med: u32,
    pub pwm_high: u32,
    pub t_max: u32,
    pub min_pwm_limit: u32,
}

/// Valori prudenti se il VBIOS non ha la tabella.
const FAN_DEFAULT: FanTable =
    FanTable { t_min: 40, t_med: 65, t_high: 85, pwm_min: 30, pwm_med: 40, pwm_high: 60, t_max: 105, min_pwm_limit: 30 };

pub struct PowerPlay {
    pub fan: Option<FanTable>,
    pub sclk: Vec<Level>,
    pub mclk: Vec<Level>,
    pub vddc_lookup: Vec<u16>,
    pub revision: u8,
    pub caps: u32,
    pub voltage_time: u16,
}

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// Tabella PowerPlay v1 (Tonga/Polaris, pptable_v1_0.h).
fn read_powerplay(a: &crate::atom::Atom) -> Result<PowerPlay, String> {
    let (pp, frev, _crev) = a.data_table(crate::atom::data::POWERPLAY_INFO).ok_or("tabella PowerPlay assente")?;
    // Gli spostamenti vengono dal VBIOS (dati della scheda): una copia con 128 KiB di zeri in
    // fondo fa leggere 0 invece di andare oltre la fine (gli indici arrivano al massimo a
    // pp + 64 KiB + 255 voci).
    let mut padded = a.bios().to_vec();
    padded.resize(padded.len() + (128 << 10), 0);
    let b = &padded[..];
    if pp >= a.bios().len() {
        return Err(String::from("tabella PowerPlay fuori dal VBIOS"));
    }
    if frev < 7 {
        return Err(format!("tabella PowerPlay di formato {} non gestito", frev));
    }
    let off = |o: usize| pp + le16(b, pp + o) as usize;
    let vddc_tab = off(47);
    let n = b[vddc_tab + 1] as usize;
    let vddc_lookup: Vec<u16> = (0..n).map(|i| le16(b, vddc_tab + 2 + i * 8)).collect();
    let sclk_tab = off(45);
    let polaris = b[sclk_tab] >= 1;
    let rec = if polaris { 15 } else { 11 };
    let n = b[sclk_tab + 1] as usize;
    let sclk = (0..n)
        .map(|i| {
            let r = sclk_tab + 2 + i * rec;
            let id = b[r] as usize;
            let v = vddc_lookup.get(id).copied().unwrap_or(0);
            Level { clock: le32(b, r + 3), vddc_id: v, vddc: if v >= 0xff00 { 0 } else { v }, ..Default::default() }
        })
        .collect();
    let mclk_tab = off(43);
    let n = b[mclk_tab + 1] as usize;
    let mclk = (0..n)
        .map(|i| {
            let r = mclk_tab + 2 + i * 13;
            let id = b[r] as usize;
            let v = vddc_lookup.get(id).copied().unwrap_or(0);
            Level {
                clock: le32(b, r + 7),
                vddc_id: v,
                vddc: if v >= 0xff00 { 0 } else { v },
                vddci: le16(b, r + 1),
                mvdd: le16(b, r + 5),
            }
        })
        .collect();
    let fan = if le16(b, pp + 37) != 0 {
        let f = off(37);
        Some(FanTable {
            t_min: le16(b, f + 2) as u32 / 100,
            t_med: le16(b, f + 4) as u32 / 100,
            t_high: le16(b, f + 6) as u32 / 100,
            pwm_min: le16(b, f + 8) as u32 / 100,
            pwm_med: le16(b, f + 10) as u32 / 100,
            pwm_high: le16(b, f + 12) as u32 / 100,
            t_max: le16(b, f + 14) as u32 / 100,
            min_pwm_limit: b[f + 28] as u32,
        })
        .filter(|t| t.t_min < t.t_med && t.t_med < t.t_high && t.t_high < t.t_max && t.pwm_med <= 100)
    } else {
        None
    };
    Ok(PowerPlay { fan, sclk, mclk, vddc_lookup, revision: b[pp + 4], caps: le32(b, pp + 19), voltage_time: le16(b, pp + 17) })
}

/// Tensione EVV (specifica del chip) per un identificativo virtuale, alla frequenza data.
fn evv_voltage(a: &mut crate::atom::Atom, card: &mut MmioCard, sclk: u32, vv_id: u16) -> Result<u16, String> {
    // GET_VOLTAGE_INFO_INPUT_PARAMETER_V1_3: tipo VDDC (1), modo EVV (9), livello = id, SCLK.
    let mut ps = [1 | (9 << 8) | ((vv_id as u32) << 16), sclk, 0, 0, 0];
    a.execute(card, crate::atom::cmd::GET_VOLTAGE_INFO, &mut ps)?;
    let mv = ps[0] / 100;
    if mv == 0 || mv >= 2000 || mv == vv_id as u32 {
        return Err(format!("tensione EVV non valida ({})", ps[0]));
    }
    Ok(mv as u16)
}

/// Passo "tabelle": livelli DPM del VBIOS con le tensioni reali (sola lettura).
fn step_tables() -> Result<String, String> {
    let caps = CAPTURE.lock();
    let c = caps.get(sel()).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let mut a = crate::atom::Atom::new(c.rom.clone())?;
    let mut card = MmioCard(c.dev.bars[5]);
    drop(caps);
    let mut pp = read_powerplay(&a)?;
    let mut evv_note = Vec::new();
    let mut writes = 0usize;
    for l in pp.sclk.iter_mut() {
        if l.vddc_id >= 0xff01 && l.vddc_id <= 0xff08 {
            match evv_voltage(&mut a, &mut card, l.clock, l.vddc_id) {
                Ok(v) => l.vddc = v,
                Err(e) => evv_note.push(format!("{} MHz: {}", l.clock / 100, e)),
            }
            writes += a.writes.len();
            evv_note.extend(a.warnings.iter().cloned());
        }
    }
    let fmt = |ls: &[Level], mem: bool| -> String {
        ls.iter()
            .map(|l| {
                let v = if l.vddc != 0 { format!("{} mV", l.vddc) } else { format!("id {:#x}", l.vddc_id) };
                if mem {
                    format!("{} MHz ({}, VDDCI {} mV, MVDD {} mV)", l.clock / 100, v, l.vddci, l.mvdd)
                } else {
                    format!("{} MHz ({})", l.clock / 100, v)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let fan = match &pp.fan {
        Some(f) => format!(
            "ventola del produttore {}% fino a {} °C, {}% a {} °C, {}% a {} °C, massimo {} °C (PWM minimo {}%)",
            f.pwm_min, f.t_min, f.pwm_med, f.t_med, f.pwm_high, f.t_high, f.t_max, f.min_pwm_limit
        ),
        None => String::from("tabella della ventola assente"),
    };
    let msg = format!(
        "PowerPlay rev {} (caps {:#x}, tempo di tensione {} us); SCLK: {}; MCLK: {}; {}; tensioni VDDC del VBIOS: {:x?}; scritture nei registri delle tabelle ATOM: {}{}",
        pp.revision,
        pp.caps,
        pp.voltage_time,
        fmt(&pp.sclk, false),
        fmt(&pp.mclk, true),
        fan,
        pp.vddc_lookup,
        writes,
        if evv_note.is_empty() { String::new() } else { format!("; note: {}", evv_note.join(" | ")) }
    );
    *POWERPLAY.lock().get_mut(sel()).ok_or("scheda oltre il massimo gestito")? = Some(pp);
    Ok(msg)
}

/// Tabelle PowerPlay del VBIOS di ogni scheda (passo tabelle).
static POWERPLAY: Mutex<[Option<PowerPlay>; MAX_CARDS]> = Mutex::new([const { None }; MAX_CARDS]);

// ---------------------------------------------------------------------------
// Ventola e protezione termica
// ---------------------------------------------------------------------------
//
// Senza la gestione dell'energia dello SMC la ventola resta al valore lasciato
// dal VBIOS. Qui la governa il driver, una volta al secondo dal ciclo
// principale: curva del produttore (tabella PowerPlay) con un margine, e sopra
// 90 °C il clock del motore scende al livello più basso finché non si torna
// sotto 75 °C. Registri come smu7_thermal.c (FDO in modalità statica).

const IX_CG_THERMAL_STATUS: u32 = 0xc030_0008;
const IX_CG_MULT_THERMAL_STATUS: u32 = 0xc030_0014;
const IX_CG_FDO_CTRL0: u32 = 0xc030_0064;
const IX_CG_FDO_CTRL1: u32 = 0xc030_0068;
const IX_CG_FDO_CTRL2: u32 = 0xc030_006c;
const IX_CG_TACH_STATUS: u32 = 0xc030_0074;
const IX_CG_CLKPIN_CNTL: u32 = 0xc050_01a0;
const FDO_PWM_MODE_STATIC: u32 = 1;
const THROTTLE_AT: u32 = 90;
const THROTTLE_END: u32 = 75;

struct Cooling {
    on: bool,
    curve: FanTable,
    /// Ventola impostata (%).
    duty: u32,
    throttled: bool,
    peak: u32,
    /// Registri FDO lasciati dal VBIOS.
    vbios_ctrl: (u32, u32, u32),
}

/// Schede governate al massimo (stato per scheda del driver).
pub const MAX_CARDS: usize = 4;

const COOLING_OFF: Cooling = Cooling { on: false, curve: FAN_DEFAULT, duty: 0, throttled: false, peak: 0, vbios_ctrl: (0, 0, 0) };
/// Ventola e protezione termica, per scheda (indice in CAPTURE).
static COOLING: Mutex<[Cooling; MAX_CARDS]> = Mutex::new([COOLING_OFF; MAX_CARDS]);
/// Clock impostati dal driver per scheda (unità da 10 kHz; 0 = quelli del VBIOS).
static CLOCKS: Mutex<[(u32, u32); MAX_CARDS]> = Mutex::new([(0, 0); MAX_CARDS]);
/// Riassunto per la pagina web, per scheda (aggiornato dal ciclo principale).
static SUMMARY: Mutex<[String; MAX_CARDS]> = Mutex::new([const { String::new() }; MAX_CARDS]);
/// Lo stesso riassunto in inglese (pagina in inglese).
static SUMMARY_EN: Mutex<[String; MAX_CARDS]> = Mutex::new([const { String::new() }; MAX_CARDS]);

/// Ventola (%) per una temperatura: curva del produttore con un margine
/// (+10 punti a metà, 100% al punto alto), mai sotto il minimo utile.
fn fan_curve(c: &FanTable, temp: u32) -> u32 {
    let lo = c.pwm_min.max(c.min_pwm_limit).clamp(20, 60);
    let med = (c.pwm_med + 10).clamp(lo, 100);
    let lerp = |t0: u32, p0: u32, t1: u32, p1: u32| p0 + (temp - t0) * (p1 - p0) / (t1 - t0).max(1);
    if temp >= 200 {
        100 // lettura non valida
    } else if temp <= c.t_min {
        lo
    } else if temp <= c.t_med {
        lerp(c.t_min, lo, c.t_med, med)
    } else if temp < c.t_high {
        lerp(c.t_med, med, c.t_high, 100)
    } else {
        100
    }
}

fn fan_set(r: &Regs, percent: u32) -> Result<(), String> {
    let duty100 = r.smc(IX_CG_FDO_CTRL1) & 0xff;
    if duty100 == 0 {
        return Err(String::from("FMAX_DUTY100 = 0: ventola non governabile"));
    }
    let duty = percent.min(100) * duty100 / 100;
    r.smc_w(IX_CG_FDO_CTRL0, (r.smc(IX_CG_FDO_CTRL0) & !0xff) | duty);
    // Modalità statica, TMIN 0 (come smu7_fan_ctrl_set_static_mode).
    r.smc_w(IX_CG_FDO_CTRL2, (r.smc(IX_CG_FDO_CTRL2) & !(0xff | (7 << 11))) | (FDO_PWM_MODE_STATIC << 11));
    Ok(())
}

/// Giri al minuto dal tachimetro (0 se non disponibile).
fn fan_rpm(r: &Regs) -> u32 {
    let period = r.smc(IX_CG_TACH_STATUS);
    if period == 0 || period == u32::MAX {
        return 0;
    }
    // Clock di riferimento 100 MHz (FirmwareInfo), diviso 4 con XTALIN_DIVIDE (come vi_get_xclk).
    let xclk: u64 = if r.smc(IX_CG_CLKPIN_CNTL) & 2 != 0 { 25_000_000 } else { 100_000_000 };
    (60 * xclk / period as u64) as u32
}

/// Passo "ventola": la ventola segue la temperatura (lo fa anche il passo clock).
fn step_fan() -> Result<String, String> {
    let t = target()?;
    let r = &t.regs;
    let card = sel();
    if card >= MAX_CARDS {
        return Err(String::from("scheda oltre il massimo gestito"));
    }
    let curve = POWERPLAY.lock()[card].as_ref().and_then(|p| p.fan).unwrap_or(FAN_DEFAULT);
    let (temp, before) = thermal(r);
    let duty = fan_curve(&curve, temp);
    let mut all = COOLING.lock();
    let c = &mut all[card];
    if !c.on {
        c.vbios_ctrl = (r.smc(IX_CG_FDO_CTRL0), r.smc(IX_CG_FDO_CTRL1), r.smc(IX_CG_FDO_CTRL2));
    }
    fan_set(r, duty)?;
    c.on = true;
    c.curve = curve;
    c.duty = duty;
    c.peak = c.peak.max(temp);
    let vb = c.vbios_ctrl;
    drop(all);
    let rpm0 = fan_rpm(r);
    crate::drivers::mmio::wait_until(1_000_000, || false);
    Ok(format!(
        "ventola governata dal driver: {} °C, {}% ({} giri/min) -> {}% ({} giri/min dopo 1 s); curva {}% fino a {} °C, {}% a {} °C, 100% da {} °C; \
         clock ridotto sopra {} °C; registri del VBIOS FDO_CTRL0 {:#x} FDO_CTRL1 {:#x} FDO_CTRL2 {:#x}",
        temp,
        before,
        rpm0,
        duty,
        fan_rpm(r),
        fan_curve(&curve, 0),
        curve.t_min,
        fan_curve(&curve, curve.t_med),
        curve.t_med,
        curve.t_high,
        THROTTLE_AT,
        vb.0,
        vb.1,
        vb.2
    ))
}

/// Clock del motore a un livello della tabella: per salire prima la tensione,
/// per scendere prima la frequenza.
fn set_engine_level(card_i: usize, level: &Level, up: bool) -> Result<(), String> {
    let (mut a, mut card) = atom_of(card_i)?;
    let volt = |a: &mut crate::atom::Atom, card: &mut MmioCard| -> Result<(), String> {
        if level.vddc != 0 {
            let mut ps = [1 | ((level.vddc as u32) << 16), 0, 0, 0];
            a.execute(card, 67, &mut ps)?;
        }
        Ok(())
    };
    if up {
        volt(&mut a, &mut card)?;
    }
    let mut ps = [level.clock & 0xff_ffff, 0, 0, 0, 0, 0, 0, 0];
    a.execute(&mut card, 10, &mut ps)?;
    if !up {
        volt(&mut a, &mut card)?;
    }
    CLOCKS.lock()[card_i].0 = level.clock;
    Ok(())
}

/// Registri della scheda `card` se il driver ne governa la ventola (None altrimenti):
/// solo lì lo SMC è avviato e i registri termici si possono leggere.
fn cooling_regs(card: usize) -> Option<Regs> {
    if !COOLING.try_lock()?.get(card)?.on {
        return None;
    }
    CAPTURE.try_lock()?.get(card).map(|c| Regs(c.dev.bars[5]))
}

/// Ogni secondo dal ciclo principale: ventola e protezione termica di ogni scheda governata.
pub fn tick() {
    for card in 0..MAX_CARDS {
        tick_card(card);
    }
    rest_tick();
}

fn tick_card(card: usize) {
    let Some(regs) = cooling_regs(card) else { return };
    let r = &regs;
    let (temp, _) = thermal(r);
    let mut all = COOLING.lock();
    let c = &mut all[card];
    c.peak = c.peak.max(temp.min(199));
    let want = fan_curve(&c.curve, temp);
    // Sale subito, scende con 3 punti di isteresi.
    if want > c.duty || want + 3 < c.duty {
        if fan_set(r, want).is_ok() {
            c.duty = want;
        }
    }
    let mut throttle = !c.throttled && temp >= THROTTLE_AT && temp < 200;
    let mut restore = c.throttled && temp <= THROTTLE_END;
    // A riposo la scheda è già al minimo: cambia solo lo stato (il risveglio ne tiene conto).
    if RESTING[card].load(core::sync::atomic::Ordering::Acquire) && (throttle || restore) {
        c.throttled = throttle;
        throttle = false;
        restore = false;
    }
    let duty = c.duty;
    drop(all);
    if throttle || restore {
        let (sl, ml) = POWERPLAY.lock()[card].as_ref().map(|p| (p.sclk.clone(), p.mclk.clone())).unwrap_or_default();
        // Con la scheda calda il livello più basso che dà ancora la tensione chiesta dalla
        // memoria alla sua frequenza di lavoro.
        let pick = work_engine_level(&sl, &ml, throttle);
        if let Some(l) = pick {
            match set_engine_level(card, &l, restore) {
                Ok(()) => {
                    COOLING.lock()[card].throttled = throttle;
                    if throttle {
                        crate::warn!("GPU AMD {} a {} °C: clock del motore ridotto a {} MHz finché non scende sotto {} °C", card, temp, l.clock / 100, THROTTLE_END);
                    } else {
                        crate::ok!("GPU AMD {} a {} °C: clock del motore di nuovo a {} MHz", card, temp, l.clock / 100);
                    }
                }
                Err(e) => crate::warn!("GPU AMD {}: cambio di clock per la temperatura non riuscito: {}", card, e),
            }
        }
    }
    let (sclk, mclk) = CLOCKS.lock()[card];
    let clk = |v: u32| if v == 0 { String::from("avvio") } else { format!("{} MHz", v / 100) };
    let clk_en = |v: u32| if v == 0 { String::from("boot") } else { format!("{} MHz", v / 100) };
    let throttled = COOLING.lock()[card].throttled;
    let resting = RESTING[card].load(core::sync::atomic::Ordering::Relaxed);
    SUMMARY.lock()[card] = format!(
        "{} °C, ventola {}%{}, motore {}, memoria {}{}",
        temp,
        duty,
        if throttled { " (clock ridotto per la temperatura)" } else { "" },
        clk(sclk),
        clk(mclk),
        if resting { " (a riposo)" } else { "" }
    );
    SUMMARY_EN.lock()[card] = format!(
        "{} °C, fan {}%{}, engine {}, memory {}{}",
        temp,
        duty,
        if throttled { " (clock reduced because of the temperature)" } else { "" },
        clk_en(sclk),
        clk_en(mclk),
        if resting { " (resting)" } else { "" }
    );
}

// ---------------------------------------------------------------------------
// Riposo (`crate::riposo`): dopo tanti secondi senza lavori motore e memoria di ogni scheda
// pronta scendono al livello più basso della tabella PowerPlay (300 MHz, 750 mV sulle RX 580);
// `wake`, all'inizio di ogni lavoro (`ring_start`), le riporta al livello di lavoro. Il
// modello resta nella VRAM.
// ---------------------------------------------------------------------------

/// TSC dell'ultimo lavoro mandato a una scheda AMD.
static LAST_JOB: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// Schede a riposo.
static RESTING: [core::sync::atomic::AtomicBool; MAX_CARDS] = [const { core::sync::atomic::AtomicBool::new(false) }; MAX_CARDS];
static ANY_RESTING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Entrate nel riposo, risvegli e microsecondi dell'ultimo risveglio (per il registro).
static RESTS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static WAKES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static WAKE_US: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Interprete ATOM sul VBIOS della scheda `card_i` (senza aspettare i lock: se la scheda è
/// occupata si riprova dopo).
fn atom_of(card_i: usize) -> Result<(crate::atom::Atom, MmioCard), String> {
    let caps = CAPTURE.try_lock().ok_or("elenco delle schede occupato")?;
    let c = caps.get(card_i).ok_or("nessuna GPU AMD Polaris")?;
    let a = crate::atom::Atom::new(c.rom.clone())?;
    Ok((a, MmioCard(c.dev.bars[5])))
}

/// Memoria a un livello della tabella: per salire prima la tensione VDDCI, per scendere dopo.
fn set_memory_level(card_i: usize, level: &Level, up: bool) -> Result<(), String> {
    let (mut a, mut card) = atom_of(card_i)?;
    let volt = |a: &mut crate::atom::Atom, card: &mut MmioCard| -> Result<(), String> {
        if level.vddci != 0 {
            let mut ps = [4 | ((level.vddci as u32) << 16), 0, 0, 0];
            a.execute(card, 67, &mut ps)?;
        }
        Ok(())
    };
    if up {
        volt(&mut a, &mut card)?;
    }
    let mut ps = [level.clock & 0xff_ffff, 0, 0, 0, 0, 0, 0, 0];
    a.execute(&mut card, 11, &mut ps)?;
    if !up {
        volt(&mut a, &mut card)?;
    }
    CLOCKS.lock()[card_i].1 = level.clock;
    Ok(())
}

/// Livello del motore per il lavoro: il più alto, o con la scheda troppo calda il più basso
/// che dà ancora la tensione VDDC chiesta dalla memoria al livello più alto (a 2000 MHz le RX
/// 580 vogliono 950 mV).
fn work_engine_level(sclk: &[Level], mclk: &[Level], hot: bool) -> Option<Level> {
    let top = sclk.iter().filter(|l| l.vddc != 0).max_by_key(|l| l.clock)?;
    if !hot {
        return Some(top.clone());
    }
    let need = mclk.iter().max_by_key(|l| l.clock).map_or(0, |m| m.vddc);
    sclk.iter().filter(|l| l.vddc != 0 && l.vddc >= need).min_by_key(|l| l.clock).or(Some(top)).cloned()
}

/// Scheda a riposo (`rest`) o al lavoro.
fn rest_card(card: usize, rest: bool) -> Result<(), String> {
    let (sclk, mclk) = {
        let pps = POWERPLAY.try_lock().ok_or("tabelle occupate")?;
        let pp = pps[card].as_ref().ok_or("tabelle PowerPlay non lette")?;
        (pp.sclk.clone(), pp.mclk.clone())
    };
    let hot = COOLING.try_lock().is_some_and(|c| c[card].throttled);
    let (mmin, mmax) = (
        mclk.iter().min_by_key(|l| l.clock).ok_or("nessun livello MCLK")?.clone(),
        mclk.iter().max_by_key(|l| l.clock).ok_or("nessun livello MCLK")?.clone(),
    );
    if rest {
        // Prima la memoria: al livello alto vuole una tensione VDDC più alta di quella del
        // motore al minimo.
        let smin = sclk.iter().min_by_key(|l| l.clock).ok_or("nessun livello SCLK")?.clone();
        set_memory_level(card, &mmin, false)?;
        set_engine_level(card, &smin, false)?;
    } else {
        let s = work_engine_level(&sclk, &mclk, hot).ok_or("nessun livello SCLK")?;
        set_engine_level(card, &s, true)?;
        set_memory_level(card, &mmax, true)?;
    }
    Ok(())
}

/// All'inizio di ogni lavoro: schede a riposo di nuovo al livello di lavoro (tutte insieme: un
/// modello diviso fra le schede le usa una dopo l'altra).
fn wake() {
    LAST_JOB.store(crate::arch::cpu::rdtsc(), core::sync::atomic::Ordering::Relaxed);
    if !ANY_RESTING.load(core::sync::atomic::Ordering::Acquire) {
        return;
    }
    let t0 = crate::arch::cpu::rdtsc();
    let mut all = true;
    for card in 0..MAX_CARDS {
        if RESTING[card].load(core::sync::atomic::Ordering::Acquire) {
            match rest_card(card, false) {
                Ok(()) => RESTING[card].store(false, core::sync::atomic::Ordering::Release),
                Err(_) => all = false,
            }
        }
    }
    if all {
        ANY_RESTING.store(false, core::sync::atomic::Ordering::Release);
        WAKES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        WAKE_US.store(crate::arch::cpu::elapsed_us(t0), core::sync::atomic::Ordering::Relaxed);
    }
}

/// Risvegli già scritti nel registro.
static WAKES_LOGGED: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// Dal ciclo principale: schede a riposo dopo `riposo::seconds()` senza lavori.
fn rest_tick() {
    let w = WAKES.load(core::sync::atomic::Ordering::Relaxed);
    if WAKES_LOGGED.swap(w, core::sync::atomic::Ordering::Relaxed) != w {
        crate::info!("GPU AMD di nuovo alle frequenze di lavoro (risveglio in {} µs)", WAKE_US.load(core::sync::atomic::Ordering::Relaxed));
    }
    let s = crate::riposo::seconds();
    if s == 0 || crate::arch::cpu::elapsed_us(LAST_JOB.load(core::sync::atomic::Ordering::Relaxed)) < s * 1_000_000 {
        return;
    }
    let mut done = Vec::new();
    for card in ready_cards() {
        if RESTING[card].load(core::sync::atomic::Ordering::Acquire) {
            continue;
        }
        match rest_card(card, true) {
            Ok(()) => {
                RESTING[card].store(true, core::sync::atomic::Ordering::Release);
                ANY_RESTING.store(true, core::sync::atomic::Ordering::Release);
                done.push(card);
            }
            Err(e) => {
                // Si riprova dopo un altro periodo senza lavori, non a ogni secondo.
                LAST_JOB.store(crate::arch::cpu::rdtsc(), core::sync::atomic::Ordering::Relaxed);
                crate::warn!("GPU AMD {}: riposo non riuscito: {}", card, e);
            }
        }
    }
    if !done.is_empty() {
        RESTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let (sclk, mclk) = CLOCKS.lock()[done[0]];
        crate::info!(
            "GPU AMD a riposo dopo {} s senza lavori ({} {}): motore {} MHz, memoria {} MHz",
            s,
            if done.len() > 1 { "schede" } else { "scheda" },
            done.iter().map(|c| format!("{}", c)).collect::<Vec<_>>().join(", "),
            sclk / 100,
            mclk / 100
        );
    }
}

/// Riposo per il registro: stato, entrate, risvegli, durata dell'ultimo risveglio.
pub fn rest_text() -> String {
    format!(
        "{}{}, {} volte a riposo, {} risvegli (l'ultimo in {} µs)",
        if ANY_RESTING.load(core::sync::atomic::Ordering::Relaxed) { "a riposo" } else { "al lavoro" },
        match crate::riposo::seconds() {
            0 => String::from(" (riposo spento)"),
            s => format!(" (riposo dopo {} s)", s),
        },
        RESTS.load(core::sync::atomic::Ordering::Relaxed),
        WAKES.load(core::sync::atomic::Ordering::Relaxed),
        WAKE_US.load(core::sync::atomic::Ordering::Relaxed)
    )
}

/// Passi "riposo" (subito) e "sveglia": tutte le schede pronte, temperatura e frequenze dopo.
fn step_rest(on: bool) -> Result<String, String> {
    if on {
        let mut v = Vec::new();
        for card in ready_cards() {
            rest_card(card, true).map_err(|e| format!("scheda {}: {}", card, e))?;
            RESTING[card].store(true, core::sync::atomic::Ordering::Release);
            ANY_RESTING.store(true, core::sync::atomic::Ordering::Release);
            v.push(card);
        }
        RESTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let clocks = CLOCKS.lock();
        Ok(format!(
            "a riposo: {}",
            v.iter().map(|&c| format!("scheda {} motore {} MHz, memoria {} MHz", c, clocks[c].0 / 100, clocks[c].1 / 100)).collect::<Vec<_>>().join("; ")
        ))
    } else {
        wake();
        if ANY_RESTING.load(core::sync::atomic::Ordering::Relaxed) {
            return Err(String::from("risveglio non riuscito per tutte le schede"));
        }
        let clocks = CLOCKS.lock();
        Ok(format!(
            "al lavoro in {} µs: {}",
            WAKE_US.load(core::sync::atomic::Ordering::Relaxed),
            ready_cards().iter().map(|&c| format!("scheda {} motore {} MHz, memoria {} MHz", c, clocks[c].0 / 100, clocks[c].1 / 100)).collect::<Vec<_>>().join("; ")
        ))
    }
}

/// Passo "consumo": potenza della scheda scelta secondo lo SMC (PPSMC_MSG_GetCurrPkgPwr come
/// smu7_get_gpu_power del driver Linux: watt in virgola fissa 24.8 nell'argomento del
/// messaggio; 0 se lo SMC non la calcola).
fn step_power() -> Result<String, String> {
    let t = target()?;
    if !COOLING.lock().get(t.card).is_some_and(|c| c.on) {
        return Err(String::from("SMC non avviato su questa scheda"));
    }
    let resp = t.regs.smc_msg(0x282, Some(0));
    let v = t.regs.r(SMC_MSG_ARG_0);
    let (sclk, mclk) = CLOCKS.lock()[t.card];
    Ok(format!(
        "scheda {}: GetCurrPkgPwr risposta {:#x}, valore {:#x} = {:.1} W (motore {} MHz, memoria {} MHz, {} °C)",
        t.card,
        resp,
        v,
        v as f32 / 256.0,
        sclk / 100,
        mclk / 100,
        thermal(&t.regs).0
    ))
}

/// Scheda `card` pronta per l'inferenza: motore di calcolo attivo e ventola governata dal driver.
fn card_ready(card: usize) -> bool {
    card < MAX_CARDS && COOLING.lock()[card].on && target_of(card).is_ok_and(|t| t.regs.r(CP_MEC_CNTL) & (1 << 30) == 0)
}

/// Schede pronte per l'inferenza (indici in CAPTURE), al massimo `llm::MAX_GPUS` se impostato.
pub fn ready_cards() -> Vec<usize> {
    let n = CAPTURE.lock().len().min(MAX_CARDS);
    let mut v: Vec<usize> = (0..n).filter(|&i| card_ready(i)).collect();
    match llm::MAX_GPUS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => {}
        k => v.truncate(k),
    }
    v
}

/// Almeno una GPU AMD pronta per l'inferenza.
pub fn ready() -> bool {
    !ready_cards().is_empty()
}

/// Indice della scheda con indirizzo PCI `pci` ("bb:dd.f", come in gpu.rs).
fn card_of_pci(pci: &str) -> Option<usize> {
    CAPTURE.try_lock()?.iter().position(|c| format!("{:02x}:{:02x}.{}", c.dev.bus, c.dev.dev, c.dev.func) == pci)
}

/// La scheda `pci` è governata dal driver di all.llm (ventola, clock).
pub fn is_driver_pci(pci: &str) -> bool {
    card_of_pci(pci).is_some_and(|i| i < MAX_CARDS && COOLING.try_lock().is_some_and(|c| c[i].on))
}

/// VRAM usata dalla scheda `pci` (byte totali, byte del modello): la zona riservata
/// dal driver (framebuffer dello schermo, code, firmware, prove: i primi 768 MiB) più
/// la parte del modello. `None` se il driver non governa la scheda.
pub fn vram_used(pci: &str) -> Option<(u64, u64)> {
    let i = card_of_pci(pci)?;
    if !is_driver_pci(pci) {
        return None;
    }
    let model = llm::MODEL_VRAM[i].load(core::sync::atomic::Ordering::Relaxed);
    Some((llm::VRAM_BASE + model, model))
}

/// VRAM della scheda `pci` governata dal driver (CONFIG_MEMSIZE, in byte).
pub fn vram_total(pci: &str) -> Option<u64> {
    let i = card_of_pci(pci)?;
    let regs = cooling_regs(i)?;
    Some((regs.r(CONFIG_MEMSIZE) as u64) << 20)
}

/// VRAM a disposizione dei modelli (pesi e cache KV) su tutte le GPU pronte, se ce n'è una.
pub fn model_vram() -> Option<u64> {
    let cards = ready_cards();
    if cards.is_empty() {
        return None;
    }
    let mut total = 0;
    for i in cards {
        let t = target_of(i).ok()?;
        total += ((t.regs.r(CONFIG_MEMSIZE) as u64) << 20).saturating_sub((768 + 16 + 64) << 20);
    }
    Some(total)
}

/// Temperatura e ventola per la pagina (JSON), solo con lo SMC avviato e la ventola
/// governata dal driver (prima i registri dello SMC non vanno letti).
pub fn sensors_json(pci: &str) -> Option<String> {
    let regs = cooling_regs(card_of_pci(pci)?)?;
    let (temp, fan) = thermal(&regs);
    Some(format!("{{\"temperatura_c\":{},\"ventola_pct\":{}}}", temp, fan))
}

/// Stato per la pagina web della scheda `pci` (None se il driver non la governa).
pub fn summary(pci: &str) -> Option<String> {
    let i = card_of_pci(pci)?;
    let s = SUMMARY.lock();
    let s = s.get(i)?;
    if s.is_empty() { None } else { Some(format!("driver all.llm: {}", s)) }
}

/// Come `summary`, in inglese.
pub fn summary_en(pci: &str) -> Option<String> {
    let i = card_of_pci(pci)?;
    let s = SUMMARY_EN.lock();
    let s = s.get(i)?;
    if s.is_empty() { None } else { Some(format!("all.llm driver: {}", s)) }
}

fn cooling_report() -> String {
    let card = sel();
    let Some(regs) = cooling_regs(card) else { return String::from("ventola non governata dal driver") };
    let r = &regs;
    let (temp, fan) = thermal(r);
    let all = COOLING.lock();
    let c = &all[card];
    format!(
        "{} °C (massima {} °C), ventola {}% ({} giri/min), {}{}; FDO_CTRL0 {:#x} FDO_CTRL1 {:#x} FDO_CTRL2 {:#x}",
        temp,
        c.peak.max(temp.min(199)),
        fan,
        fan_rpm(r),
        if c.on { "governata dal driver" } else { "valore del VBIOS" },
        if c.throttled { ", clock ridotto per la temperatura" } else { "" },
        r.smc(IX_CG_FDO_CTRL0),
        r.smc(IX_CG_FDO_CTRL1),
        r.smc(IX_CG_FDO_CTRL2)
    )
}

// ---------------------------------------------------------------------------
// Avvio automatico con i firmware salvati sull'SSD
// ---------------------------------------------------------------------------

/// Passo "salva": firmware ricevuti dalla rete nella partizione sistema dell'SSD.
fn step_save() -> Result<String, String> {
    let files = FIRMWARE.lock().clone();
    if files.is_empty() {
        return Err(String::from("nessun firmware da salvare"));
    }
    let n = crate::disco::save_firmware(&files)?;
    Ok(format!("{} firmware salvati sull'SSD ({} KiB): al prossimo avvio la GPU si prepara da sola", files.len(), n >> 10))
}

/// All'avvio: se l'SSD ha i firmware, SMC, motori, ventola e clock massimi.
pub fn auto_start() {
    let files = match crate::disco::load_firmware() {
        Ok(f) if !f.is_empty() => f,
        Ok(_) => {
            crate::info!("Firmware GPU non salvati sull'SSD: GPU non preparata (tools/gpu-amd.sh http://IP firmware)");
            return;
        }
        Err(e) => {
            crate::warn!("Firmware GPU sull'SSD non leggibili: {}", e);
            return;
        }
    };
    crate::info!("Firmware GPU dall'SSD: {}", files.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", "));
    for (n, d) in files {
        set_firmware(&n, d);
    }
    // Ogni scheda con la stessa sequenza; quelle che il firmware del PC non ha
    // attivato (comando PCI 0, niente POST) prima "attiva" e "post".
    let n = CAPTURE.lock().len().min(MAX_CARDS);
    for card in 0..n {
        let t0 = crate::arch::cpu::rdtsc();
        SEL.store(card, core::sync::atomic::Ordering::Relaxed);
        let mut steps: Vec<&str> = Vec::new();
        // Anche la prima scheda può non essere preparata dal firmware: per esempio quando lo
        // schermo è collegato a una GPU di un'altra marca.
        let dev = CAPTURE.lock()[card].dev;
        let cmd = PCI.lock().as_ref().map_or(0, |p| p.read32(dev.segment, dev.bus, dev.dev, dev.func, 0x04) & 0xffff);
        if cmd & 2 == 0 {
            steps.push("attiva");
        }
        // Registri letti solo con la decodifica della memoria attiva (o dopo "attiva"); niente
        // secondo POST su una scheda che ha già la memoria configurata (quella dello schermo).
        if cmd & 2 == 0 || {
            let r = Regs(dev.bars[5]);
            r.r(BIOS_SCRATCH_7) & ATOM_S7_ASIC_INIT_COMPLETE == 0 && r.r(CONFIG_MEMSIZE) == 0
        } {
            steps.push("post");
        }
        // "mc" e "vm" (microcodice della memoria e cache L2 come Linux) restano passi a mano:
        // provati solo a freddo, dove non bastano.
        steps.extend(["hdp", "tabelle", "smc", "golden", "carica", "calcolo", "ventola", "clock", "clock-memoria", "misura"]);
        match steps.iter().find(|s| !step(s)) {
            Some(s) => crate::warn!("GPU AMD {} non pronta: passo {} non riuscito", card, s),
            None => {
                tick_card(card);
                crate::ok!("GPU AMD {} pronta in {:.1} s", card, crate::arch::cpu::elapsed_us(t0) as f64 / 1e6);
                // Il riposo conta da qui (non subito dopo l'avvio).
                LAST_JOB.store(crate::arch::cpu::rdtsc(), core::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    SEL.store(0, core::sync::atomic::Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// RAM di sistema vista dalla GPU (apertura AGP del controller di memoria)
// ---------------------------------------------------------------------------
//
// Gli indirizzi della GPU in [AGP_BOT, AGP_TOP] vanno alla RAM di sistema
// (indirizzo - AGP_BOT + AGP_BASE). Con BOT = BASE = 0 un indirizzo fisico
// della RAM è anche l'indirizzo per la GPU, come fa amdgpu sulle GPU più recenti.

const MC_VM_SYSTEM_APERTURE_DEFAULT_ADDR: u32 = 0x80f;
const MC_VM_MX_L1_TLB_CNTL: u32 = 0x819;
/// RAM di sistema raggiungibile dalla GPU: i primi 256 GiB di indirizzi fisici
/// (il massimo dell'apertura AGP; la VRAM è a 976 GiB).
const AGP_END: u64 = 256 << 30;

static PCI: Mutex<Option<crate::pci::Pci>> = Mutex::new(None);
/// Schede con l'apertura AGP attiva (un bit per scheda).
static AGP_ON: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn agp_on(card: usize) -> bool {
    AGP_ON.load(core::sync::atomic::Ordering::Relaxed) & (1 << card) != 0
}

pub fn set_pci(pci: crate::pci::Pci) {
    *PCI.lock() = Some(pci);
}

/// Spazio di configurazione PCI (4 KiB, con la parte estesa) di tutti i dispositivi, in
/// esadecimale: per confrontare lo stato delle porte PCIe e delle GPU fra un avvio e
/// l'altro (GET /api/pci/config, tools/pci-confronta.py). Solo letture.
pub fn pci_config_dump() -> String {
    let pci = PCI.lock();
    let Some(pci) = pci.as_ref() else { return String::from("accesso PCI non disponibile\n") };
    let len: u16 = if pci.uses_ecam() { 4096 } else { 256 };
    let mut out = String::new();
    for d in pci.enumerate() {
        out.push_str(&format!(
            "# {:02x}:{:02x}.{} {:04x}:{:04x} classe {:02x}{:02x}\n",
            d.bus, d.dev, d.func, d.vendor, d.device, d.class, d.subclass
        ));
        for row in (0..len).step_by(16) {
            out.push_str(&format!("{:03x}:", row));
            for k in 0..4 {
                out.push_str(&format!(" {:08x}", pci.read32(d.segment, d.bus, d.dev, d.func, row + 4 * k)));
            }
            out.push('\n');
        }
    }
    out
}

/// Bus mastering della GPU (il firmware può toglierlo) e apertura AGP.
fn enable_system_memory(t: &Target) -> Result<String, String> {
    let caps = CAPTURE.lock();
    let c = caps.get(t.card).ok_or("nessuna GPU AMD Polaris (scheda scelta)")?;
    let dev = c.dev;
    drop(caps);
    let pci = PCI.lock();
    let pci = pci.as_ref().ok_or("accesso PCI non disponibile")?;
    let before = pci.read32(dev.segment, dev.bus, dev.dev, dev.func, 0x04) as u16;
    let cmd = pci.enable_dma(&dev);
    let r = &t.regs;
    let old = format!(
        "prima: AGP {:#x}-{:#x} base {:#x}, apertura di sistema {:#x}-{:#x}, MC_VM_MX_L1_TLB_CNTL {:#x}, comando PCI {:#06x}",
        r.r(MC_VM_AGP_BOT),
        r.r(MC_VM_AGP_TOP),
        r.r(MC_VM_AGP_BASE),
        r.r(MC_VM_SYSTEM_APERTURE_LOW_ADDR),
        r.r(MC_VM_SYSTEM_APERTURE_HIGH_ADDR),
        r.r(MC_VM_MX_L1_TLB_CNTL),
        before
    );
    let fb = r.r(MC_VM_FB_LOCATION);
    let fb_end = ((((fb >> 16) & 0xffff) as u64) << 24) | 0xff_ffff;
    r.w(MC_VM_AGP_BASE, 0);
    r.w(MC_VM_AGP_BOT, 0);
    r.w(MC_VM_AGP_TOP, ((AGP_END - 1) >> 22) as u32);
    // Apertura di sistema: dalla RAM (AGP) alla fine della VRAM (come gmc_v9 con l'AGP).
    r.w(MC_VM_SYSTEM_APERTURE_LOW_ADDR, 0);
    r.w(MC_VM_SYSTEM_APERTURE_HIGH_ADDR, (fb_end >> 12) as u32);
    r.w(MC_VM_SYSTEM_APERTURE_DEFAULT_ADDR, ((t.fb_base + VRAM_QUEUE + 0xf000) >> 12) as u32);
    AGP_ON.fetch_or(1 << t.card, core::sync::atomic::Ordering::Relaxed);
    Ok(format!("{}; dopo: AGP 0-{} GiB, comando PCI {:#06x}", old, AGP_END >> 30, cmd))
}

/// Passo "sistema": la GPU copia dalla RAM alla VRAM e ritorno; confronto e banda PCIe.
fn step_system() -> Result<String, String> {
    let t = target()?;
    // Prima il programma OpenCL da solo, in VRAM (zona raggiungibile dalla finestra BAR0).
    let (src, dst) = (VRAM_QUEUE + Q_OUTPUT, VRAM_QUEUE + Q_OUTPUT + 0x10000);
    for i in 0..1024u64 {
        vram_w32(&t, src + i * 4, 0x1234_0000 + i as u32);
        vram_w32(&t, dst + i * 4, 0);
    }
    let mut args = Vec::new();
    args.extend_from_slice(&(t.fb_base + src).to_le_bytes());
    args.extend_from_slice(&(t.fb_base + dst).to_le_bytes());
    args.extend_from_slice(&256u32.to_le_bytes());
    let (us, state) = cl_dispatch(&t, "copia", &args, 1)?;
    let good = (0..1024u64).filter(|&i| vram_r32(&t, dst + i * 4) == 0x1234_0000 + i as u32).count();
    if good != 1024 {
        return Err(format!("programma OpenCL copia in VRAM: {}/1024 parole corrette ({} us, {})", good, us, state));
    }
    let setup = enable_system_memory(&t)?;
    const LEN: u64 = 64 << 20;
    let a = crate::phys::alloc(LEN, 2 << 20, Some(AGP_END)).ok_or("RAM per la prova non disponibile")?;
    let b = match crate::phys::alloc(LEN, 2 << 20, Some(AGP_END)) {
        Some(b) => b,
        None => {
            crate::phys::free(a, LEN);
            return Err(String::from("RAM per la prova non disponibile"));
        }
    };
    let res = (|| -> Result<String, String> {
        let n = (LEN / 4) as usize;
        let pa = unsafe { core::slice::from_raw_parts_mut(a as *mut u32, n) };
        let pb = unsafe { core::slice::from_raw_parts_mut(b as *mut u32, n) };
        for (i, w) in pa.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_a5a5;
        }
        pb.fill(0xdead_beef);
        // La GPU non avvisa le cache della CPU: tutto in RAM prima, righe di B invalidate dopo.
        crate::arch::cpu::wbinvd();
        let vram = t.fb_base + VRAM_BENCH_SRC;
        let blocks = (LEN / 16) as u32;
        let args = |src: u64, dst: u64| {
            let mut v = Vec::new();
            v.extend_from_slice(&src.to_le_bytes());
            v.extend_from_slice(&dst.to_le_bytes());
            v.extend_from_slice(&blocks.to_le_bytes());
            v
        };
        let groups = blocks.div_ceil(256);
        let (us_in, _) = cl_dispatch(&t, "copia", &args(a, vram), groups)?;
        let (us_out, state) = cl_dispatch(&t, "copia", &args(vram, b), groups)?;
        let (us_vv, _) = cl_dispatch(&t, "copia", &args(vram, t.fb_base + VRAM_BENCH_OUT), groups)?;
        crate::arch::cpu::clflush_range(b, LEN);
        let bad = pa.iter().zip(pb.iter()).filter(|(x, y)| x != y).count();
        let first_bad = pa.iter().zip(pb.iter()).position(|(x, y)| x != y);
        let gbs = |us: u64| LEN as f64 / us.max(1) as f64 / 1e3;
        let msg = format!(
            "{}; RAM -> VRAM {:.1} GB/s, VRAM -> RAM {:.1} GB/s, VRAM -> VRAM {:.1} GB/s ({} MiB, programma OpenCL copia); \
             parole diverse {}{}; {}",
            setup,
            gbs(us_in),
            gbs(us_out),
            gbs(us_vv) * 2.0,
            LEN >> 20,
            bad,
            first_bad.map(|i| format!(" (la prima: {} = {:#x} invece di {:#x})", i, pb[i], pa[i])).unwrap_or_default(),
            state
        );
        if bad == 0 { Ok(format!("programma OpenCL corretto in VRAM; RAM DI SISTEMA RAGGIUNTA DALLA GPU: {}", msg)) } else { Err(msg) }
    })();
    crate::phys::free(a, LEN);
    crate::phys::free(b, LEN);
    res
}

/// Passo "matvec": y = W x con W 4096 x 4096 in Q8_0 sulla GPU, confronto con la CPU;
/// memoria della GPU non in cache (UC) e in cache (NC).
fn step_matvec() -> Result<String, String> {
    use allm_llm::gguf::GgmlType;
    let t = target()?;
    const ROWS: usize = 4096;
    const COLS: usize = 4096;
    let row_bytes = COLS / 32 * 34;
    let (w_off, x_off, y_off) = (212u64 << 20, 232u64 << 20, 236u64 << 20);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut w = vec![0u8; ROWS * row_bytes];
    for blk in w.chunks_mut(34) {
        let d = allm_llm::quant::f32_to_f16(((rnd() % 1000) as f32 + 1.0) * 1e-5);
        blk[0..2].copy_from_slice(&d.to_le_bytes());
        for q in blk[2..].iter_mut() {
            *q = rnd() as u8;
        }
    }
    let x: Vec<f32> = (0..COLS).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
    // Riferimento sulla CPU.
    let mut want = vec![0f32; ROWS];
    let mut row = vec![0f32; COLS];
    for (r, y) in want.iter_mut().enumerate() {
        allm_llm::quant::dequant(GgmlType::Q8_0, &w[r * row_bytes..(r + 1) * row_bytes], &mut row);
        *y = row.iter().zip(&x).map(|(a, b)| a * b).sum();
    }
    // Riordino per la GPU: valori int8 riga dopo riga, poi le scale in f32.
    let nb = COLS / 32;
    let mut qs = vec![0u8; ROWS * COLS];
    let mut sc = Vec::with_capacity(ROWS * nb * 4);
    for (i, blk) in w.chunks(34).enumerate() {
        qs[i * 32..(i + 1) * 32].copy_from_slice(&blk[2..34]);
        let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        sc.extend_from_slice(&d.to_le_bytes());
    }
    let sc_off = w_off + qs.len() as u64;
    vram_write(&t, w_off, &qs);
    vram_write(&t, sc_off, &sc);
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    vram_write(&t, x_off, &xb);
    let mut args = Vec::new();
    for off in [w_off, sc_off, x_off, y_off] {
        args.extend_from_slice(&(t.fb_base + off).to_le_bytes());
    }
    args.extend_from_slice(&(ROWS as u32).to_le_bytes());
    args.extend_from_slice(&(COLS as u32).to_le_bytes());
    // Passi delle righe (valori in blocchi da 16 byte, scale in float): righe contigue.
    args.extend_from_slice(&((COLS / 16) as u32).to_le_bytes());
    args.extend_from_slice(&((COLS / 32) as u32).to_le_bytes());
    let saved = *SH_MEM.lock();
    let mut out = Vec::new();
    // MTYPE CC (2) blocca le scritture: le wave restano ferme su s_endpgm.
    for (name, mtype) in [("UC", 3u32), ("NC", 1u32)] {
        for i in 0..ROWS as u64 {
            vram_w32(&t, y_off + i * 4, 0x7fc0_0000);
        }
        *SH_MEM.lock() = ((mtype << 5) | (mtype << 8) | (3 << 3), saved.1);
        let res = cl_dispatch(&t, "matvec_q8_0r", &args, (ROWS / 4) as u32);
        *SH_MEM.lock() = saved;
        let us = match res {
            Ok((us, _)) => us,
            Err(e) => {
                out.push(format!("{}: {}", name, e));
                continue;
            }
        };
        let mut max_err = 0f32;
        let mut bad = 0;
        for (i, want) in want.iter().enumerate() {
            let got = f32::from_bits(vram_r32(&t, y_off + i as u64 * 4));
            let err = (got - want).abs() / want.abs().max(1e-3);
            if !(err < 1e-3) {
                bad += 1;
            }
            if err > max_err || err.is_nan() {
                max_err = if err.is_nan() { f32::INFINITY } else { err };
            }
        }
        out.push(format!(
            "{}: {} us, {:.1} GB/s di pesi, errore relativo massimo {:.1e}, righe fuori tolleranza {}",
            name,
            us,
            w.len() as f64 / us.max(1) as f64 / 1e3,
            max_err,
            bad
        ));
    }
    Ok(format!("Q8_0 riordinata {}x{} ({} MiB): {}", ROWS, COLS, (qs.len() + sc.len()) >> 20, out.join("; ")))
}

/// Passo "riduci": somma di 256 valori sulla GPU con la LDS e con ds_bpermute.
fn step_reduce() -> Result<String, String> {
    let t = target()?;
    let (x_off, o_off) = (VRAM_QUEUE + Q_OUTPUT, VRAM_QUEUE + Q_OUTPUT + 0x2000);
    let mut want = 0f32;
    for i in 0..256u64 {
        let v = i as f32 * 0.5 - 20.0;
        want += v;
        vram_w32(&t, x_off + i * 4, v.to_bits());
    }
    for i in 0..8u64 {
        vram_w32(&t, o_off + i * 4, 0x7fc0_0000);
    }
    let mut args = Vec::new();
    args.extend_from_slice(&(t.fb_base + x_off).to_le_bytes());
    args.extend_from_slice(&(t.fb_base + o_off).to_le_bytes());
    let (us1, _) = cl_dispatch(&t, "riduci_lds", &args, 1)?;
    let lds = f32::from_bits(vram_r32(&t, o_off));
    let (us2, _) = cl_dispatch(&t, "riduci_perm", &args, 1)?;
    let perm: f32 = (1..5u64).map(|i| f32::from_bits(vram_r32(&t, o_off + i * 4))).sum();
    let ok = (lds - want).abs() < 1e-3 && (perm - want).abs() < 1e-3;
    let msg = format!("atteso {}, LDS {} ({} us), ds_bpermute {} ({} us)", want, lds, us1, perm, us2);
    if ok { Ok(msg) } else { Err(msg) }
}

/// Passo "matmul-b": prodotti a blocchi di 32 token (`matmul_*_b`, X e Y disposti per
/// dimensione) su matrici casuali: confronto di 64 righe con la CPU, tempo e TFLOPS (il tempo
/// di un lancio vuoto, con 0 token, è il costo fisso della coda).
fn step_matmul_b() -> Result<String, String> {
    use allm_llm::gguf::GgmlType;
    const NB: usize = 32;
    let t = target()?;
    let (w_off, x_off, y_off, p_off) = (212u64 << 20, 234u64 << 20, 236u64 << 20, 239u64 << 20);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let saved = *SH_MEM.lock();
    let mut out = Vec::new();
    for (ty, rows, cols) in [
        (GgmlType::Q4K, 4096usize, 4096usize),
        (GgmlType::Q4K, 1024, 4096),
        (GgmlType::Q6K, 4096, 4096),
        (GgmlType::Q8_0, 4096, 4096),
        (GgmlType::F16, 2048, 4096),
    ] {
        let nb = cols / 256;
        // Pesi nel formato della GPU e righe dequantizzate (solo le prime 64) per la CPU.
        let mut ref_rows = vec![0f32; 64 * cols];
        let (gpu_w, sc): (Vec<u8>, Vec<u8>) = match ty {
            GgmlType::Q4K | GgmlType::Q6K => {
                let (bb, gb) = if ty == GgmlType::Q4K { (144, 144) } else { (210, 224) };
                let mut w = vec![0u8; rows * nb * bb];
                for blk in w.chunks_mut(bb) {
                    for v in blk.iter_mut() {
                        *v = rnd() as u8;
                    }
                    let d = allm_llm::quant::f32_to_f16(((rnd() % 1000) as f32 + 1.0) * 1e-5);
                    if ty == GgmlType::Q4K {
                        blk[0..2].copy_from_slice(&d.to_le_bytes());
                        let dm = allm_llm::quant::f32_to_f16(((rnd() % 1000) as f32 + 1.0) * 1e-5);
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                    } else {
                        blk[208..210].copy_from_slice(&d.to_le_bytes());
                    }
                }
                for r in 0..64 {
                    allm_llm::quant::dequant(ty, &w[r * nb * bb..(r + 1) * nb * bb], &mut ref_rows[r * cols..(r + 1) * cols]);
                }
                let g = if gb == bb { w } else { w.chunks(bb).flat_map(|c| c.iter().copied().chain(core::iter::repeat_n(0u8, gb - bb))).collect() };
                (g, Vec::new())
            }
            GgmlType::Q8_0 => {
                let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
                let s: Vec<f32> = (0..rows * cols / 32).map(|_| ((rnd() % 1000) as f32 + 1.0) * 1e-5).collect();
                for r in 0..64 {
                    for k in 0..cols {
                        ref_rows[r * cols + k] = qs[r * cols + k] as i8 as f32 * s[(r * cols + k) / 32];
                    }
                }
                (qs, s.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
            _ => {
                let h: Vec<u16> = (0..rows * cols).map(|_| allm_llm::quant::f32_to_f16(((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.05)).collect();
                for r in 0..64 {
                    for k in 0..cols {
                        ref_rows[r * cols + k] = allm_llm::quant::f16_to_f32(h[r * cols + k]);
                    }
                }
                (h.iter().flat_map(|v| v.to_le_bytes()).collect(), Vec::new())
            }
        };
        let x: Vec<f32> = (0..cols * NB).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        vram_write(&t, x_off, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let base = match ty {
            GgmlType::Q4K => "matmul_q4_k_b",
            GgmlType::Q6K => "matmul_q6_k_b",
            GgmlType::Q8_0 => "matmul_q8_0r_b",
            _ => "matmul_f16_b",
        };
        // Variante scelta dal motore (8 wave per Q8_0, F16 e meno di 4096 righe) e righe
        // allungate di 0, 16, 64 o 256 byte (scale di Q8_0 di 16 byte se le righe lo sono).
        let wide = matches!(ty, GgmlType::Q8_0 | GgmlType::F16) || rows < 4096;
        let row_bytes = gpu_w.len() / rows;
        let sc_row = sc.len() / rows;
        let mut variants = Vec::new();
        for pad in [0usize, 16, 64, 256] {
            variants.push((if wide { format!("{}8", base) } else { String::from(base) }, if wide { 512u32 } else { 256 }, pad));
        }
        for (name, threads, pad) in variants {
            let spad = if pad > 0 && !sc.is_empty() { 16 } else { 0 };
            let (rb, sb) = (row_bytes + pad, sc_row + spad);
            let mut wp = vec![0u8; rows * rb];
            let mut sp = vec![0u8; rows * sb];
            for r in 0..rows {
                wp[r * rb..r * rb + row_bytes].copy_from_slice(&gpu_w[r * row_bytes..(r + 1) * row_bytes]);
                if sc_row > 0 {
                    sp[r * sb..r * sb + sc_row].copy_from_slice(&sc[r * sc_row..(r + 1) * sc_row]);
                }
            }
            let sc_off = w_off + (wp.len() as u64).div_ceil(1 << 20) * (1 << 20);
            if sc_off + sp.len() as u64 > x_off {
                return Err(String::from("matrice troppo grande per la zona di prova"));
            }
            vram_write(&t, w_off, &wp);
            vram_write(&t, sc_off, &sp);
            let mut args = Vec::new();
            args.extend_from_slice(&(t.fb_base + w_off).to_le_bytes());
            if ty == GgmlType::Q8_0 {
                args.extend_from_slice(&(t.fb_base + sc_off).to_le_bytes());
            }
            for off in [x_off, y_off] {
                args.extend_from_slice(&(t.fb_base + off).to_le_bytes());
            }
            let ngr = (rows as u32).div_ceil(64);
            for v in [rows as u32, cols as u32, ngr, (rb / 16) as u32, (sb / 4) as u32, 0] {
                args.extend_from_slice(&v.to_le_bytes());
            }
            args.extend_from_slice(&(t.fb_base + p_off).to_le_bytes());
            for i in 0..(64 * NB) as u64 {
                vram_w32(&t, y_off + i * 4, 0x7fc0_0000);
            }
            *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
            let mut times = Vec::new();
            for n in [0u32, NB as u32, NB as u32, NB as u32] {
                vram_w32(&t, p_off + 4, n);
                match cl_dispatch_t(&t, &name, &args, ngr, threads) {
                    Ok((us, _)) => times.push(us),
                    Err(e) => {
                        *SH_MEM.lock() = saved;
                        return Err(format!("{}: {}", name, e));
                    }
                }
            }
            *SH_MEM.lock() = saved;
            let mut max_err = 0f32;
            for r in 0..64 {
                for tk in 0..NB {
                    let want: f32 = (0..cols).map(|k| ref_rows[r * cols + k] * x[k * NB + tk]).sum();
                    let got = f32::from_bits(vram_r32(&t, y_off + ((r * NB + tk) * 4) as u64));
                    let err = (got - want).abs() / want.abs().max(1e-2);
                    if !(err <= max_err) {
                        max_err = if err.is_nan() { f32::INFINITY } else { err };
                    }
                }
            }
            let best = times[1..].iter().copied().min().unwrap_or(0);
            let us = best.saturating_sub(times[0]).max(1);
            out.push(format!(
                "{} {}x{} righe +{} byte: {} us (lancio vuoto {} us), {:.2} TFLOPS, pesi {:.0} GB/s, errore {:.1e}",
                name,
                rows,
                cols,
                pad,
                best,
                times[0],
                2.0 * (rows * cols * NB) as f64 / us as f64 / 1e6,
                gpu_w.len() as f64 / us as f64 / 1e3,
                max_err
            ));
            crate::net::poll();
        }
    }
    Ok(out.join("; "))
}

/// Passo "attn-b": attenzione a blocchi (`attn_b_gN`, 32 token, teste da 128) su una cache K/V
/// casuale di 4096 posizioni con 8 teste KV, confronto di qualche uscita con la CPU e tempo.
fn step_attn_b() -> Result<String, String> {
    const NB: usize = 32;
    let t = target()?;
    let (hd, nkv, ctx) = (128usize, 8usize, 4096usize);
    let kv_dim = nkv * hd;
    let (k_off, v_off, q_off, o_off, p_off) = (212u64 << 20, 220u64 << 20, 228u64 << 20, 232u64 << 20, 239u64 << 20);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let kh: Vec<u16> = (0..ctx * kv_dim).map(|_| allm_llm::quant::f32_to_f16(rnd())).collect();
    let vh: Vec<u16> = (0..ctx * kv_dim).map(|_| allm_llm::quant::f32_to_f16(rnd())).collect();
    vram_write(&t, k_off, &kh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    vram_write(&t, v_off, &vh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let saved = *SH_MEM.lock();
    let mut out = Vec::new();
    for g in [4usize, 8] {
        let nh = nkv * g;
        let q: Vec<f32> = (0..NB * nh * hd).map(|_| rnd()).collect();
        vram_write(&t, q_off, &q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let scale = 1.0 / 11.313_708f32;
        for depth in [256usize, 1024, 4096] {
            let pos0 = depth - NB;
            vram_w32(&t, p_off, pos0 as u32);
            vram_w32(&t, p_off + 4, NB as u32);
            vram_w32(&t, p_off + 8, NB as u32 - 1);
            let mut args = Vec::new();
            for off in [q_off, k_off, v_off, o_off, p_off] {
                args.extend_from_slice(&(t.fb_base + off).to_le_bytes());
            }
            args.extend_from_slice(&(nh as u32).to_le_bytes());
            args.extend_from_slice(&(nkv as u32).to_le_bytes());
            args.extend_from_slice(&scale.to_le_bytes());
            args.extend_from_slice(&(ctx as u32).to_le_bytes());
            *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
            let mut best = u64::MAX;
            for _ in 0..3 {
                match cl_dispatch(&t, &format!("attn_b_g{}", g), &args, (nkv * NB) as u32) {
                    Ok((us, _)) => best = best.min(us),
                    Err(e) => {
                        *SH_MEM.lock() = saved;
                        return Err(e);
                    }
                }
            }
            *SH_MEM.lock() = saved;
            // CPU: token 0 e ultimo, testa 0 e ultima.
            let mut max_err = 0f32;
            for (tk, h) in [(0usize, 0usize), (NB - 1, nh - 1), (NB / 2, g)] {
                let pos = pos0 + tk;
                let kvh = h / g;
                let qv = &q[(tk * nh + h) * hd..(tk * nh + h + 1) * hd];
                let sc: Vec<f32> = (0..=pos)
                    .map(|p| (0..hd).map(|d| qv[d] * allm_llm::quant::f16_to_f32(kh[(kvh * ctx + p) * hd + d])).sum::<f32>() * scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let w: Vec<f32> = sc.iter().map(|s| allm_llm::model::exp(s - m)).collect();
                let tot: f32 = w.iter().sum();
                for d in 0..hd {
                    let want: f32 = (0..=pos).map(|p| w[p] * allm_llm::quant::f16_to_f32(vh[(kvh * ctx + p) * hd + d])).sum::<f32>() / tot;
                    let got = f32::from_bits(vram_r32(&t, o_off + (((h * hd + d) * NB + tk) * 4) as u64));
                    let err = (got - want).abs();
                    if !(err <= max_err) {
                        max_err = if err.is_nan() { f32::INFINITY } else { err };
                    }
                }
            }
            let flops = 4.0 * (NB * nh * hd) as f64 * (depth - NB / 2) as f64;
            out.push(format!("G {} a {} posizioni: {} us ({:.2} TFLOPS), errore {:.1e}", g, depth, best, flops / best as f64 / 1e6, max_err));
            crate::net::poll();
        }
        // Un token (generazione) all'ultima posizione: attn_part + attn_combine (per testa di Q)
        // contro attn_gqa + attn_combine_s (per testa KV) con 32 e 3 posti; Q = riga del token 0.
        let pos = ctx - 1;
        vram_w32(&t, p_off, pos as u32);
        let (po_off, pm_off, d_off) = (234u64 << 20, 236u64 << 20, 237u64 << 20);
        let nch = ctx / 256;
        let mut want = vec![0f32; nh * hd];
        for h in 0..nh {
            let kvh = h / g;
            let qv = &q[h * hd..(h + 1) * hd];
            let sc: Vec<f32> = (0..=pos)
                .map(|p| (0..hd).map(|d| qv[d] * allm_llm::quant::f16_to_f32(kh[(kvh * ctx + p) * hd + d])).sum::<f32>() * scale)
                .collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = sc.iter().map(|s| allm_llm::model::exp(s - m)).collect();
            let tot: f32 = w.iter().sum();
            for d in 0..hd {
                want[h * hd + d] = (0..=pos).map(|p| w[p] * allm_llm::quant::f16_to_f32(vh[(kvh * ctx + p) * hd + d])).sum::<f32>() / tot;
            }
        }
        let ptr = |off: u64| (t.fb_base + off).to_le_bytes();
        for (name, slots) in [("attn_part", 0u32), (&*format!("attn_gqa_g{}", g), 32), (&*format!("attn_gqa_g{}", g), 3)] {
            let mut a1 = Vec::new();
            for off in [q_off, k_off, v_off, po_off, pm_off, p_off] {
                a1.extend_from_slice(&ptr(off));
            }
            let (groups, combine, a2) = if slots == 0 {
                for v in [nh as u32, nkv as u32, hd as u32, nch as u32] {
                    a1.extend_from_slice(&v.to_le_bytes());
                }
                a1.extend_from_slice(&scale.to_le_bytes());
                let mut a2 = Vec::new();
                for off in [po_off, pm_off, d_off, p_off] {
                    a2.extend_from_slice(&ptr(off));
                }
                a2.extend_from_slice(&(hd as u32).to_le_bytes());
                a2.extend_from_slice(&(nch as u32).to_le_bytes());
                ((nh * nch) as u32, "attn_combine", a2)
            } else {
                a1.extend_from_slice(&(nh as u32).to_le_bytes());
                a1.extend_from_slice(&(nkv as u32).to_le_bytes());
                a1.extend_from_slice(&scale.to_le_bytes());
                a1.extend_from_slice(&(ctx as u32).to_le_bytes());
                a1.extend_from_slice(&slots.to_le_bytes());
                let mut a2 = Vec::new();
                for off in [po_off, pm_off, d_off, p_off] {
                    a2.extend_from_slice(&ptr(off));
                }
                a2.extend_from_slice(&(hd as u32).to_le_bytes());
                a2.extend_from_slice(&slots.to_le_bytes());
                (nkv as u32 * slots, "attn_combine_s", a2)
            };
            *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
            let mut best = (u64::MAX, u64::MAX);
            for _ in 0..3 {
                let r = cl_dispatch(&t, name, &a1, groups).and_then(|(u1, _)| cl_dispatch(&t, combine, &a2, nh as u32).map(|(u2, _)| (u1, u2)));
                match r {
                    Ok((u1, u2)) => best = best.min((u1, u2)),
                    Err(e) => {
                        *SH_MEM.lock() = saved;
                        return Err(e);
                    }
                }
            }
            *SH_MEM.lock() = saved;
            let mut max_err = 0f32;
            for (i, w) in want.iter().enumerate() {
                let got = f32::from_bits(vram_r32(&t, d_off + (i * 4) as u64));
                let err = (got - w).abs();
                if !(err <= max_err) {
                    max_err = if err.is_nan() { f32::INFINITY } else { err };
                }
            }
            let label = if slots == 0 { String::from("attn_part") } else { format!("{} con {} posti", name, slots) };
            out.push(format!("G {} un token a {} posizioni, {}: {} + {} us, errore {:.1e}", g, ctx, label, best.0, best.1, max_err));
            crate::net::poll();
        }
    }
    Ok(out.join("; "))
}

/// Passo "matvec-k": prodotti Q4_K e Q6_K sulla GPU (quattro righe per thread)
/// su matrici casuali, confronto con la dequantizzazione della CPU e banda.
fn step_matvec_k() -> Result<String, String> {
    use allm_llm::gguf::GgmlType;
    let t = target()?;
    let (w_off, x_off, y_off) = (212u64 << 20, 232u64 << 20, 236u64 << 20);
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let saved = *SH_MEM.lock();
    let mut out = Vec::new();
    for (ty, rows, cols) in [
        (GgmlType::Q4K, 4096usize, 4096usize),
        (GgmlType::Q6K, 4096, 4096),
        (GgmlType::Q4K, 3072, 1024),
        (GgmlType::Q6K, 1024, 3072),
        (GgmlType::F16, 1024, 5120),
    ] {
        let (bb, gpu_bb) = match ty {
            GgmlType::Q4K => (144, 144),
            GgmlType::F16 => (512, 512),
            _ => (210, 224),
        };
        let nb = cols / 256;
        let mut w = vec![0u8; rows * nb * bb];
        if ty == GgmlType::F16 {
            for v in w.chunks_mut(2) {
                v.copy_from_slice(&allm_llm::quant::f32_to_f16(((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.05).to_le_bytes());
            }
        }
        for blk in w.chunks_mut(bb).filter(|_| ty != GgmlType::F16) {
            for v in blk.iter_mut() {
                *v = rnd() as u8;
            }
            let d = allm_llm::quant::f32_to_f16(((rnd() % 1000) as f32 + 1.0) * 1e-5);
            if ty == GgmlType::Q4K {
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                let dm = allm_llm::quant::f32_to_f16(((rnd() % 1000) as f32 + 1.0) * 1e-5);
                blk[2..4].copy_from_slice(&dm.to_le_bytes());
            } else {
                blk[208..210].copy_from_slice(&d.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mut want = vec![0f32; rows];
        let mut row = vec![0f32; cols];
        for (r, y) in want.iter_mut().enumerate() {
            allm_llm::quant::dequant(ty, &w[r * nb * bb..(r + 1) * nb * bb], &mut row);
            *y = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        let gpu_w: Vec<u8> = if gpu_bb == bb {
            w.clone()
        } else {
            w.chunks(bb).flat_map(|c| c.iter().copied().chain(core::iter::repeat_n(0u8, gpu_bb - bb))).collect()
        };
        vram_write(&t, w_off, &gpu_w);
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        vram_write(&t, x_off, &xb);
        let per_row = if ty == GgmlType::F16 { cols / 8 } else { nb * 4 };
        let lpr = (per_row as u32).next_power_of_two().clamp(4, 64);
        let mut args = Vec::new();
        for off in [w_off, x_off, y_off] {
            args.extend_from_slice(&(t.fb_base + off).to_le_bytes());
        }
        for v in [rows as u32, cols as u32, lpr] {
            args.extend_from_slice(&v.to_le_bytes());
        }
        // Q6_K e F16 hanno il passo delle righe (qui contigue, in blocchi da 16 byte).
        if ty != GgmlType::Q4K {
            args.extend_from_slice(&((gpu_bb * nb / 16) as u32).to_le_bytes());
        }
        let name = match ty {
            GgmlType::Q4K => "q4_k",
            GgmlType::F16 => "f16",
            _ => "q6_k",
        };
        for (variant, rows_per_slot) in [("", 4u32)] {
            for i in 0..rows as u64 {
                vram_w32(&t, y_off + i * 4, 0x7fc0_0000);
            }
            *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
            let groups = (rows as u32).div_ceil(4 * (64 / lpr) * rows_per_slot);
            let res = cl_dispatch(&t, &format!("matvec_{}{}", name, variant), &args, groups);
            *SH_MEM.lock() = saved;
            let us = match res {
                Ok((us, _)) => us,
                Err(e) => {
                    out.push(format!("{}{} {}x{}: {}", name, variant, rows, cols, e));
                    continue;
                }
            };
            let mut bad = 0;
            let mut max_err = 0f32;
            for (i, want) in want.iter().enumerate() {
                let got = f32::from_bits(vram_r32(&t, y_off + i as u64 * 4));
                let err = (got - want).abs() / want.abs().max(1e-2);
                if !(err < 1e-2) {
                    bad += 1;
                }
                if !(err <= max_err) {
                    max_err = if err.is_nan() { f32::INFINITY } else { err };
                }
            }
            out.push(format!(
                "{}{} {}x{}: {} us, {:.1} GB/s, errore {:.1e}, righe sbagliate {}",
                name,
                variant,
                rows,
                cols,
                us,
                w.len() as f64 / us.max(1) as f64 / 1e3,
                max_err,
                bad
            ));
        }
    }
    Ok(out.join("; "))
}

/// Passo "attenzione": attn_part + attn_combine su q e cache K/V casuali
/// (16 teste, 8 KV, head_dim 128, contesto 1024) confrontati con la CPU.
fn step_attention() -> Result<String, String> {
    let t = target()?;
    let (nh, nkv, hd, ctx) = (16usize, 8usize, 128usize, 1024usize);
    let kv_dim = nkv * hd;
    let nch = ctx / 256;
    let base = 212u64 << 20;
    let (q_off, k_off, v_off) = (base, base + (1 << 20), base + (4 << 20));
    let (po_off, pm_off, out_off, p_off) = (base + (8 << 20), base + (9 << 20), base + (10 << 20), base + (11 << 20));
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let q: Vec<f32> = (0..nh * hd).map(|_| rnd() * 2.0).collect();
    let kh: Vec<u16> = (0..ctx * kv_dim).map(|_| allm_llm::quant::f32_to_f16(rnd())).collect();
    let vh: Vec<u16> = (0..ctx * kv_dim).map(|_| allm_llm::quant::f32_to_f16(rnd())).collect();
    vram_write(&t, q_off, &q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    vram_write(&t, k_off, &kh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    vram_write(&t, v_off, &vh.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let scale: f32 = 1.0 / 11.313_708;
    let saved = *SH_MEM.lock();
    let mut out = Vec::new();
    for pos in [0usize, 300, 1000] {
        vram_w32(&t, p_off, pos as u32);
        for i in 0..(nh * hd) as u64 {
            vram_w32(&t, out_off + i * 4, 0x7fc0_0000);
        }
        let mut a1 = Vec::new();
        for off in [q_off, k_off, v_off, po_off, pm_off, p_off] {
            a1.extend_from_slice(&(t.fb_base + off).to_le_bytes());
        }
        for v in [nh as u32, nkv as u32, hd as u32, nch as u32] {
            a1.extend_from_slice(&v.to_le_bytes());
        }
        a1.extend_from_slice(&scale.to_le_bytes());
        let mut a2 = Vec::new();
        for off in [po_off, pm_off, out_off, p_off] {
            a2.extend_from_slice(&(t.fb_base + off).to_le_bytes());
        }
        for v in [hd as u32, nch as u32] {
            a2.extend_from_slice(&v.to_le_bytes());
        }
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        let r1 = cl_dispatch(&t, "attn_part", &a1, (nh * nch) as u32);
        let r2 = r1.and_then(|_| cl_dispatch(&t, "attn_combine", &a2, nh as u32));
        *SH_MEM.lock() = saved;
        if let Err(e) = r2 {
            out.push(format!("posizione {}: {}", pos, e));
            continue;
        }
        // Riferimento sulla CPU.
        let mut max_err = 0f32;
        for h in 0..nh {
            let kvh = h / (nh / nkv);
            let sc: Vec<f32> = (0..=pos)
                .map(|ti| {
                    (0..hd).map(|d| q[h * hd + d] * allm_llm::quant::f16_to_f32(kh[(kvh * ctx + ti) * hd + d])).sum::<f32>() * scale
                })
                .collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| allm_llm::model::exp(s - m)).collect();
            let sum: f32 = e.iter().sum();
            for d in 0..hd {
                let want: f32 = (0..=pos).map(|ti| e[ti] * allm_llm::quant::f16_to_f32(vh[(kvh * ctx + ti) * hd + d])).sum::<f32>() / sum;
                let got = f32::from_bits(vram_r32(&t, out_off + ((h * hd + d) * 4) as u64));
                let err = (got - want).abs();
                if !(err <= max_err) {
                    max_err = if err.is_nan() { f32::INFINITY } else { err };
                }
            }
        }
        out.push(format!("posizione {}: errore massimo {:.2e} (primo valore {:.4})", pos, max_err, f32::from_bits(vram_r32(&t, out_off))));
    }
    Ok(out.join("; "))
}
