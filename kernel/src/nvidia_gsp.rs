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
    fn w32(&self, off: usize, v: u32) {
        unsafe { core::ptr::write_volatile((self.pa + off as u64) as *mut u32, v) }
    }
    fn w64(&self, off: usize, v: u64) {
        unsafe { core::ptr::write_volatile((self.pa + off as u64) as *mut u64, v) }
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
const EV_GSP_INIT_DONE: u32 = 0x1001;
const EV_GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
const EV_OS_ERROR_LOG: u32 = 0x1006;
const EV_UCODE_LIBOS_PRINT: u32 = 0x100c;
const EV_GSP_LOCKDOWN_NOTICE: u32 = 0x101c;
const EV_GSP_POST_NOCAT_RECORD: u32 = 0x1020;

static STARTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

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

/// Accoda un RPC nella coda dei comandi (prima dell'avvio: la GSP lo leggerà dopo).
fn queue_rpc(q: &Buf, wp: &mut u32, seq: u32, function: u32, params: &[u8]) -> Result<(), String> {
    let rpc_len = 0x20 + params.len();
    let msg_len = ELEM_HDR + rpc_len;
    let mut m = alloc::vec![0u8; align_up(msg_len as u64, 8) as usize];
    let elems = msg_len.div_ceil(MSG_SIZE);
    if elems > 16 || elems as u32 >= MSG_COUNT {
        return Err(String::from("RPC troppo grande"));
    }
    m[0x24..0x28].copy_from_slice(&seq.to_le_bytes());
    m[0x28..0x2c].copy_from_slice(&(elems as u32).to_le_bytes());
    let hdr = [0x0300_0000u32, 0x4350_5256, rpc_len as u32, function, 0xffff_ffff, 0xffff_ffff, 0, 0];
    for (i, v) in hdr.iter().enumerate() {
        m[0x30 + i * 4..0x34 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    m[0x50..0x50 + params.len()].copy_from_slice(params);
    let cs = checksum(&m[..msg_len]);
    m[0x20..0x24].copy_from_slice(&cs.to_le_bytes());
    for i in 0..elems {
        let slot = ((*wp as usize + i) % MSG_COUNT as usize) * MSG_SIZE;
        let chunk = &m[i * MSG_SIZE..((i + 1) * MSG_SIZE).min(m.len())];
        q.put(CMDQ + 0x1000 + slot, chunk);
    }
    *wp = (*wp + elems as u32) % MSG_COUNT;
    q.w32(CMDQ + 0x10, *wp);
    Ok(())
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
fn system_info(d: &PciDevice, p: &PciInfo, notify_pa: u64, boost: bool) -> Vec<u8> {
    let mut s = alloc::vec![0u8; 0x3a0];
    let w32 = |s: &mut Vec<u8>, o: usize, v: u32| s[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |s: &mut Vec<u8>, o: usize, v: u64| s[o..o + 8].copy_from_slice(&v.to_le_bytes());
    w64(&mut s, 0x000, d.bars[0]);
    w64(&mut s, 0x008, d.bars[1]);
    w64(&mut s, 0x010, d.bars[3]);
    w64(&mut s, 0x020, ((d.segment as u64) << 32) | ((d.bus as u64) << 8) | d.dev as u64);
    w64(&mut s, 0x030, notify_pa);
    w64(&mut s, 0x048, 0x0000_7fff_ffff_f000);
    w32(&mut s, 0x050, 0x92000);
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
    if size == 0 || end >= size {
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
                if !crate::drivers::mmio::wait_until((t as u64).max(1000), || rd(bar0, a) & mask == val) {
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
            _ => return Err(format!("sequencer: operazione {} non supportata", op)),
        }
        n += 1;
    }
    Ok(n)
}

/// Passo "gsp": avvio di GSP-RM fino a INIT_DONE.
pub(super) fn boot() -> Result<String, String> {
    if STARTED.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("avvio del GSP già tentato: dopo un tentativo serve un riavvio del PC"));
    }
    let caps = CAPTURE.lock().clone();
    let c = caps.first().ok_or("nessuna GPU NVIDIA")?;
    let d = c.dev;
    let bar0 = d.bars[0];
    let arch = (rd(bar0, NV_PMC_BOOT_42) >> 24) & 0x3f;
    if arch != 0x1b {
        return Err(format!("architettura {:#x}: per ora solo Blackwell GB20x", arch));
    }
    if rd(bar0, NV_THERM_I2CS_SCRATCH) != 0xff {
        return Err(String::from("l'FSP non ha completato l'avvio"));
    }
    if rd(bar0, NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS) & 1 == 0 {
        return Err(String::from("GPU con fusibile di debug: servono firmware di debug"));
    }
    if rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) & 0xffff_fff0 != 0 {
        return Err(String::from("zona WPR2 già attiva: serve un riavvio (reset della GPU)"));
    }
    let pinfo = {
        let g = PCI.lock();
        let pci = g.as_ref().ok_or("accesso PCI non disponibile")?;
        pci.enable_dma(&d);
        pci_info(pci, &d)
    };

    // Firmware.
    let fmc = mem_file(FW_FMC)?;
    let fsecs = elf_sections(fmc)?;
    let (f_hash, f_sig, f_pkey, f_image) = (
        elf_section(&fsecs, "hash")?,
        elf_section(&fsecs, "signature")?,
        elf_section(&fsecs, "publickey")?,
        elf_section(&fsecs, "image")?,
    );
    if f_hash.len() != 48 || f_sig.len() != 96 || f_pkey.len() != 97 {
        return Err(String::from("FMC: hash, firma o chiave di dimensione inattesa"));
    }
    let gsp = mem_file(FW_GSP)?;
    let gsecs = elf_sections(gsp)?;
    let fwimage = elf_section(&gsecs, ".fwimage")?;
    let gsig = elf_section(&gsecs, ".fwsignature_gb20x")?;
    let bl = mem_file(FW_BOOTLOADER)?;
    let (desc, data_off, data_size) = (le32(bl, 12) as usize, le32(bl, 16) as usize, le32(bl, 20) as usize);
    let bl_image = bl.get(data_off..data_off + data_size).ok_or("bootloader troncato")?;
    let app_version = le32(bl, desc + 0x1c) as u32;
    let (manifest_off, mon_data_off, mon_code_off) = (le32(bl, desc + 0x20), le32(bl, desc + 0x28), le32(bl, desc + 0x30));

    // Buffer di flush della memoria di sistema per l'hub della GPU.
    let flush = Buf::new(PAGE)?;
    wr(bar0, NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI, ((flush.pa >> 32) as u32) & 0xfffff);
    wr(bar0, NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO, flush.pa as u32);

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
    let heap = ((22u64 << 20) + (14 << 20) + align_up((96 << 10) * fb_gb, 1 << 20) + align_up((48 << 10) * 2048, 1 << 20))
        .clamp(88 << 20, 280 << 20);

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
    meta.w64(0x68, 0x22_0000);
    meta.w64(0x80, heap);
    meta.w64(0xa0, 0x10_0000);
    meta.w64(0xc0, 0x2_0000);
    meta.w64(0xe0, crash.pa);
    meta.w32(0xe8, PAGE as u32);
    meta.w32(0xf4, 0x182_0000);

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

    // Coda dei comandi: intestazione e i due RPC iniziali.
    let hdr = [0u32, QUEUE_SIZE as u32, MSG_SIZE as u32, MSG_COUNT, 0, 1, 0x20, 0x1000];
    for (k, v) in hdr.iter().enumerate() {
        queues.w32(CMDQ + k * 4, *v);
    }
    let notify = Buf::new(PAGE)?;

    // FSP: capacità (clock boost) come il driver; poi parametri di GSP-FMC.
    let boost = fsp_command(bar0, NVDM_TYPE_CAPS_QUERY, &[NVDM_TYPE_CLOCK_BOOST], 2_000_000).is_ok();
    let mut wp = 0u32;
    queue_rpc(&queues, &mut wp, 0, FN_GSP_SET_SYSTEM_INFO, &system_info(&d, &pinfo, notify.pa, boost))?;
    queue_rpc(
        &queues,
        &mut wp,
        1,
        FN_SET_REGISTRY,
        &registry_table(&[("RMSecBusResetEnable", 1), ("RMForcePcieConfigSave", 1)]),
    )?;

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
    let t0 = crate::arch::cpu::rdtsc();
    fsp_command(bar0, NVDM_TYPE_COT, &cot, 10_000_000).map_err(|e| format!("COT: {}", e))?;
    let t_cot = crate::arch::cpu::elapsed_us(t0) / 1000;

    let diag = |what: &str| -> String {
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
            queues.r32(STATQ),
            queues.r32(STATQ + 4),
            queues.r32(STATQ + 0x10)
        )
    };

    // La GSP diventa raggiungibile (target mask), poi esce dal lockdown o segnala un errore.
    let unlocked = || {
        let v = rd(bar0, GSP_HWCFG2);
        v != 0 && (v & 0xffff_ff00) != 0xbadf_4100
    };
    if !crate::drivers::mmio::wait_until(15_000_000, unlocked) {
        return Err(diag("COT accettato ma la GSP resta bloccata (target mask)"));
    }
    let released = || rd(bar0, GSP_HWCFG2) & (1 << 13) == 0 || rd(bar0, GSP_MAILBOX0) != 0;
    if !crate::drivers::mmio::wait_until(15_000_000, released) {
        return Err(diag("GSP-FMC non esce dal lockdown"));
    }
    if rd(bar0, GSP_MAILBOX0) != 0 {
        return Err(diag("GSP-FMC segnala un errore"));
    }
    wr(bar0, GSP_FALCON_OS, app_version);
    if rd(bar0, GSP_RISCV_CPUCTL) & (1 << 7) == 0 {
        return Err(diag("RISC-V della GSP non attivo"));
    }

    // Aggancio della coda di stato: la GSP ne scrive l'intestazione.
    let linked = || {
        crate::arch::cpu::clflush_range(queues.pa + STATQ as u64, 64);
        let h = |k: usize| queues.r32(STATQ + k * 4);
        h(0) == 0 && h(1) == QUEUE_SIZE as u32 && h(2) == MSG_SIZE as u32 && h(6) >= 0x20 && h(7) >= 0x20 && h(7) < h(1)
            && h(3) == (h(1) - h(7)) / h(2)
    };
    if !crate::drivers::mmio::wait_until(15_000_000, linked) {
        return Err(diag("la GSP non prepara la coda di stato"));
    }
    let count = queues.r32(STATQ + 0x0c);
    let entry_off = queues.r32(STATQ + 0x1c) as usize;
    let mut rp = 0u32;
    queues.w32(CMDQ + 0x20, rp);

    // Messaggi fino a INIT_DONE.
    let mut seen: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let t1 = crate::arch::cpu::rdtsc();
    loop {
        if crate::arch::cpu::elapsed_us(t1) > 30_000_000 {
            return Err(diag(&format!("INIT_DONE non arrivato entro 30 s (messaggi: {}; {})", seen.join(" "), errors.join("; "))));
        }
        crate::arch::cpu::clflush_range(queues.pa + STATQ as u64, 64);
        let their_wp = queues.r32(STATQ + 0x10);
        if their_wp == rp {
            crate::arch::cpu::delay_us(1000);
            continue;
        }
        let slot = |k: u32| queues.pa + (STATQ + entry_off) as u64 + ((rp + k) % count) as u64 * MSG_SIZE as u64;
        crate::arch::cpu::clflush_range(slot(0), MSG_SIZE as u64);
        let first = unsafe { core::slice::from_raw_parts(slot(0) as *const u8, MSG_SIZE) };
        let n = (le32(first, 0x28) as u32).clamp(1, 16);
        let mut m = Vec::with_capacity(n as usize * MSG_SIZE);
        for k in 0..n {
            crate::arch::cpu::clflush_range(slot(k), MSG_SIZE as u64);
            m.extend_from_slice(unsafe { core::slice::from_raw_parts(slot(k) as *const u8, MSG_SIZE) });
        }
        rp = (rp + n) % count;
        queues.w32(CMDQ + 0x20, rp);
        let len = ELEM_HDR + le32(&m, 0x38) as usize;
        if len > m.len() || checksum(&m[..len]) != 0 {
            errors.push(String::from("messaggio con checksum errato"));
            continue;
        }
        let function = le32(&m, 0x3c) as u32;
        let result = le32(&m, 0x40) as u32;
        let params = &m[0x50..len];
        match function {
            EV_GSP_INIT_DONE => {
                if result != 0 {
                    return Err(diag(&format!("INIT_DONE con errore {:#x}", result)));
                }
                let lo = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO) as u64;
                let hi = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) as u64;
                return Ok(format!(
                    "GSP-RM avviato (INIT_DONE) in {} ms dal COT ({} ms per il COT); WPR2 {:#x}-{:#x}; heap {} MiB; messaggi prima: {}{}",
                    crate::arch::cpu::elapsed_us(t0) / 1000,
                    t_cot,
                    (lo >> 4) << 12,
                    ((hi >> 4) << 12) + 0xfff,
                    heap >> 20,
                    if seen.is_empty() { String::from("nessuno") } else { seen.join(" ") },
                    if errors.is_empty() { String::new() } else { format!("; {}", errors.join("; ")) }
                ));
            }
            EV_GSP_RUN_CPU_SEQUENCER => match run_sequencer(bar0, params) {
                Ok(k) => seen.push(format!("sequencer({} operazioni)", k)),
                Err(e) => return Err(diag(&e)),
            },
            EV_OS_ERROR_LOG => {
                let txt = params.get(12..12 + 256).unwrap_or(&[]);
                let end = txt.iter().position(|&c| c == 0).unwrap_or(txt.len());
                errors.push(format!("errore di GSP: {}", String::from_utf8_lossy(&txt[..end])));
            }
            EV_UCODE_LIBOS_PRINT | EV_GSP_POST_NOCAT_RECORD => {}
            EV_GSP_LOCKDOWN_NOTICE => seen.push(format!("lockdown={}", params.first().copied().unwrap_or(0))),
            f => seen.push(format!("{:#x}", f)),
        }
    }
}
