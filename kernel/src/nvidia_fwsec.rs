//! Avvio del GSP da Turing ad Ada, prima parte: FWSEC-FRTS dal VBIOS.
//!
//! Sulle GPU senza FSP (Turing, Ampere, Ada) il driver esegue sul falcon GSP il
//! microcodice firmato "FWSEC" che sta nella flash della scheda (non nella ROM PCI
//! che dà il firmware del PC): con il comando FRTS crea la zona protetta WPR2 in
//! cima alla VRAM, all'offset scelto dalla CPU. Poi il booter (sul falcon SEC2)
//! carica GSP-RM. Specifica: riferimenti/gsp-boot-ada-spec.md (§3, §4, §6), dal
//! driver aperto 570.144 (kernel_gsp_fwsec.c, kernel_gsp_frts_tu102.c,
//! kernel_gsp_falcon_ga102.c) e da nouveau (subdev/gsp/fwsec.c, falcon/ga102.c).

use super::*;

const NV_PDISP_VGA_WORKSPACE_BASE: u64 = 0x625f04;
const NV_USABLE_FB: u64 = 0x1183a4;
const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PLM: u64 = 0x118128;
const NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT: u64 = 0x118234;
const NV_PGC6_BSI_SECURE_SCRATCH_14: u64 = 0x1180f8;
const NV_PGC6_BSI_SECURE_SCRATCH_15: u64 = 0x1180fc;
const NV_PBUS_VBIOS_SCRATCH_E: u64 = 0x1438;
const NV_PBUS_VBIOS_SCRATCH_15: u64 = 0x1454;
const NV_FUSE_FPF_SEC2_UCODE1_VERSION: u64 = 0x824140;
const NV_FUSE_FPF_GSP_UCODE1_VERSION: u64 = 0x8241c0;

/// Microcodice HS per un falcon (immagine nella RAM di sistema, allineata a 256).
pub(super) struct HsUcode {
    pub buf: Buf,
    pub imem_off: u64,
    pub imem_size: u64,
    /// Indirizzo virtuale dell'IMEM (BOOTVEC).
    pub imem_va: u64,
    pub dmem_off: u64,
    pub dmem_size: u64,
    pub sig_dmem: u32,
    pub ucode_id: u32,
    pub engine_mask: u32,
}

/// Un falcon della GPU (GSP o SEC2) con il suo core RISC-V e l'interfaccia verso la memoria.
#[derive(Clone, Copy)]
pub(super) struct Falcon {
    pub bar0: u64,
    pub base: u64,
    pub riscv: u64,
    pub name: &'static str,
}

impl Falcon {
    pub fn gsp(bar0: u64) -> Falcon {
        Falcon { bar0, base: 0x11_0000, riscv: 0x11_1000, name: "GSP" }
    }
    pub fn sec2(bar0: u64) -> Falcon {
        Falcon { bar0, base: 0x84_0000, riscv: 0x84_1000, name: "SEC2" }
    }
    fn r(&self, off: u64) -> u32 {
        rd(self.bar0, self.base + off)
    }
    fn w(&self, off: u64, v: u32) {
        wr(self.bar0, self.base + off, v)
    }
    fn rr(&self, off: u64) -> u32 {
        rd(self.bar0, self.riscv + off)
    }
    fn rw(&self, off: u64, v: u32) {
        wr(self.bar0, self.riscv + off, v)
    }

    /// Stato per la diagnostica.
    pub fn state(&self) -> String {
        format!(
            "{}: HWCFG2 {:#x} CPUCTL {:#x} BCR_CTRL {:#x} RISC-V CPUCTL {:#x} MAILBOX {:#x}/{:#x} OS {:#x} DMACTL {:#x}",
            self.name,
            self.r(0xf4),
            self.r(0x100),
            self.rr(0x668),
            self.rr(0x388),
            self.r(0x40),
            self.r(0x44),
            self.r(0x80),
            self.r(0x10c)
        )
    }

    /// Reset dell'engine e attesa della pulizia delle memorie (passi 1-3 di
    /// kflcnReset_TU102 / kflcnResetIntoRiscv_GA102).
    fn reset_engine(&self) -> Result<(), String> {
        // Al massimo 150 µs per RESET_READY, poi si prosegue comunque (bug 3419321).
        crate::drivers::mmio::wait_until(150, || self.r(0xf4) & (1 << 31) != 0);
        self.w(0x3c0, self.r(0x3c0) | 1);
        for _ in 0..10 {
            let _ = self.r(0x3c0);
        }
        crate::arch::cpu::delay_us(10);
        self.w(0x3c0, self.r(0x3c0) & !1);
        for _ in 0..10 {
            let _ = self.r(0x3c0);
        }
        if !crate::drivers::mmio::wait_until(100_000, || self.r(0xf4) & (1 << 12) == 0) {
            return Err(format!("{}: pulizia delle memorie non finita dopo il reset ({})", self.name, self.state()));
        }
        Ok(())
    }

    /// Reset in modo falcon (per i microcodici HS: FWSEC, booter).
    pub fn reset_falcon(&self) -> Result<(), String> {
        self.reset_engine()?;
        if self.r(0xf4) & (1 << 10) != 0 && self.rr(0x668) & (1 << 4) != 0 {
            self.rw(0x668, 0);
            if !crate::drivers::mmio::wait_until(10_000, || self.rr(0x668) & 1 != 0) {
                return Err(format!("{}: passaggio al core falcon non confermato ({})", self.name, self.state()));
            }
        }
        // FALCON_RM = NV_PMC_BOOT_0; interrupt mascherati (come nouveau).
        self.w(0x84, rd(self.bar0, 0));
        self.w(0x14, 0xffff_ffff);
        Ok(())
    }

    /// Reset con il core RISC-V scelto (GSP prima del booter).
    pub fn reset_riscv(&self) -> Result<(), String> {
        self.reset_engine()?;
        self.rw(0x668, 0x111);
        Ok(())
    }

    /// Trasferimento DMA dalla RAM di sistema verso IMEM o DMEM, a blocchi da 256 byte
    /// (s_dmaTransfer_GA102). `src` allineato a 256.
    fn dma(&self, src: u64, dest: u64, mem_off: u64, size: u64, cmd: u32) -> Result<(), String> {
        let full = |f: &Falcon| f.r(0x118) & 1 != 0;
        if !crate::drivers::mmio::wait_until(100_000, || !full(self)) {
            return Err(format!("{}: coda DMA piena", self.name));
        }
        self.w(0x110, (src >> 8) as u32);
        self.w(0x128, ((src >> 40) & 0x1ff) as u32);
        let mut done = 0;
        while done < size {
            if !crate::drivers::mmio::wait_until(100_000, || !full(self)) {
                return Err(format!("{}: DMA bloccato a {:#x} di {:#x}", self.name, done, size));
            }
            self.w(0x114, (dest + done) as u32);
            self.w(0x11c, (mem_off + done) as u32);
            self.w(0x118, cmd);
            done += 256;
        }
        if !crate::drivers::mmio::wait_until(1_000_000, || self.r(0x118) & 2 != 0) {
            return Err(format!("{}: DMA non finito (DMATRFCMD {:#x})", self.name, self.r(0x118)));
        }
        Ok(())
    }

    /// Carica ed esegue un microcodice HS (kgspExecuteHsFalcon_GA102); il falcon va
    /// prima resettato in modo falcon. Restituisce le mailbox dopo l'halt e i µs.
    pub fn run_hs(&self, u: &HsUcode, mailbox: Option<(u32, u32)>, timeout_us: u64) -> Result<(u32, u32, u64), String> {
        // Niente richieste di contesto: accessi fisici diretti.
        let fbif = 0x600;
        self.w(fbif + 0x24, self.r(fbif + 0x24) | 0x80);
        self.w(0x10c, 0);
        // TRANSCFG(0): TARGET = memoria di sistema coerente, MEM_TYPE = fisica.
        self.w(fbif, (self.r(fbif) & !0x1_0007) | 0x5);
        crate::arch::cpu::wbinvd();
        let pa = u.buf.pa;
        self.dma(pa + u.imem_off - u.imem_va, 0, u.imem_va, u.imem_size, 0x614)?;
        self.dma(pa + u.dmem_off, 0, 0, u.dmem_size, 0x600)?;
        // Parametri della boot ROM: firma in DMEM, engine, microcodice, RSA3K.
        self.rw(0x210, u.sig_dmem);
        self.rw(0x19c, u.engine_mask);
        self.rw(0x198, u.ucode_id & 0xff);
        self.rw(0x180, 1);
        self.w(0x104, u.imem_va as u32);
        let (m0, m1) = mailbox.unwrap_or((0, 0));
        self.w(0x40, m0);
        self.w(0x44, m1);
        let t0 = crate::arch::cpu::rdtsc();
        if self.r(0x100) & (1 << 6) != 0 {
            self.w(0x130, 2);
        } else {
            self.w(0x100, 2);
        }
        let halted = crate::drivers::mmio::wait_until(timeout_us, || self.r(0x100) & (1 << 4) != 0);
        let us = crate::arch::cpu::elapsed_us(t0);
        if !halted {
            return Err(format!("{}: il microcodice non si è fermato entro {} ms ({})", self.name, timeout_us / 1000, self.state()));
        }
        Ok((self.r(0x40), self.r(0x44), us))
    }
}

fn u8at(d: &[u8], o: usize) -> u32 {
    d.get(o).copied().unwrap_or(0) as u32
}
fn u16at(d: &[u8], o: usize) -> u32 {
    u8at(d, o) | u8at(d, o + 1) << 8
}
fn u32at(d: &[u8], o: usize) -> u32 {
    u16at(d, o) | u16at(d, o + 2) << 16
}

/// FWSEC trovato nella flash, pronto per il comando FRTS.
pub(super) struct Fwsec {
    pub ucode: HsUcode,
    pub note: String,
    /// Offset della struttura DMEM mapper e del buffer dei comandi (in DMEM).
    dmapper: usize,
    cmd_in: usize,
}

/// FWSEC dalla flash letta nella finestra PROM (§3 della specifica).
pub(super) fn fwsec_from_prom(bar0: u64) -> Result<Fwsec, String> {
    let rom = prom_dump();
    if rom.len() < 0x1000 {
        return Err(String::from("flash della scheda non leggibile (finestra PROM)"));
    }
    // Immagini: firma ROM, PCIR, estensione NVIDIA NPDE.
    let (mut base, mut first_x86_len, mut ext_off) = (0usize, None, None);
    let mut images = Vec::new();
    loop {
        let sig = u16at(&rom, base);
        if !matches!(sig, 0xaa55 | 0xbb77 | 0x4e56) {
            break;
        }
        let pcir = base + u16at(&rom, base + 0x18) as usize;
        let tag = rom.get(pcir..pcir + 4).unwrap_or(&[]);
        if !matches!(tag, b"PCIR" | b"NPDS" | b"RGIS") {
            break;
        }
        let ty = u8at(&rom, pcir + 0x14);
        let mut len = u16at(&rom, pcir + 0x10) as usize * 512;
        let mut last = u8at(&rom, pcir + 0x15) & 0x80 != 0;
        let npde = (pcir + u16at(&rom, pcir + 0xa) as usize + 15) & !15;
        if rom.get(npde..npde + 4) == Some(b"NPDE") && matches!(u16at(&rom, npde + 4), 0x100 | 0x101) {
            len = u16at(&rom, npde + 8) as usize * 512;
            if u16at(&rom, npde + 6) >= 0xb {
                last = u8at(&rom, npde + 0xa) & 0x80 != 0;
            }
        }
        images.push(format!("{:#x} tipo {:#x}", base, ty));
        if ty == 0 && first_x86_len.is_none() {
            first_x86_len = Some(len);
        }
        if ty == 0xe0 && ext_off.is_none() {
            ext_off = Some(base);
        }
        if len == 0 || last {
            break;
        }
        base += len;
    }
    let (Some(x86), Some(ext)) = (first_x86_len, ext_off) else {
        return Err(format!("immagini della flash senza x86 o senza estensione NVIDIA (0xE0): {}", images.join(", ")));
    };
    let exp = ext - x86;
    // Tabella BIT, token 'p' (dati dei falcon) versione 2.
    let (_, tokens) = bit_tokens(&rom).ok_or("tabella BIT assente")?;
    let &(_, pver, psize, pptr) = tokens.iter().find(|t| t.0 == 0x70).ok_or("token BIT 'p' assente")?;
    if pver != 2 || psize < 4 {
        return Err(format!("token BIT 'p' versione {} lunghezza {}", pver, psize));
    }
    let table = exp + u32at(&rom, pptr as usize) as usize;
    let (tver, thdr, tent, tcount) = (u8at(&rom, table), u8at(&rom, table + 1), u8at(&rom, table + 2), u8at(&rom, table + 3));
    if tver != 1 || thdr < 6 || tent < 6 {
        return Err(format!("tabella dei microcodici falcon a {:#x}: versione {} intestazione {} voce {}", table, tver, thdr, tent));
    }
    // FWSEC di produzione (0x85) o licenza (0x05); di debug (0x45) solo con il fusibile di debug.
    let debug = rd(bar0, NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS) & 1 == 0;
    let mut desc = None;
    for i in 0..tcount as usize {
        let e = table + thdr as usize + i * tent as usize;
        let app = u8at(&rom, e);
        if app == 0x05 || app == 0x85 || (debug && app == 0x45) {
            desc = Some((i, app, exp + u32at(&rom, e + 2) as usize));
            break;
        }
    }
    let (entry, app, d) = desc.ok_or("FWSEC non trovato nella tabella dei microcodici falcon")?;
    let vdesc = u32at(&rom, d);
    if vdesc & 1 == 0 || (vdesc >> 8) & 0xff != 3 {
        return Err(format!("descrittore FWSEC {:#x} a {:#x}: serve la versione 3", vdesc, d));
    }
    let desc_size = (vdesc >> 16) as usize;
    let stored = u32at(&rom, d + 4) as usize;
    let pkc_off = u32at(&rom, d + 8);
    let iface_off = u32at(&rom, d + 0xc) as usize;
    let imem_size = u32at(&rom, d + 0x14) as u64;
    let imem_va = u32at(&rom, d + 0x18) as u64;
    let dmem_size = u32at(&rom, d + 0x20) as u64;
    let engine_mask = u16at(&rom, d + 0x24);
    let ucode_id = u8at(&rom, d + 0x26);
    let nsig = u8at(&rom, d + 0x27) as usize;
    let sig_versions = u16at(&rom, d + 0x28);
    if desc_size != 44 + nsig * 384 {
        return Err(format!("descrittore FWSEC lungo {} con {} firme", desc_size, nsig));
    }
    let img = d + desc_size;
    let size = (stored + 255) & !255;
    if img + stored > rom.len() || imem_size + dmem_size > size as u64 || imem_size + pkc_off as u64 + 384 > size as u64 {
        return Err(String::from("immagine FWSEC fuori dalla flash o incoerente"));
    }
    let buf = Buf::new(size as u64)?;
    buf.put(0, &rom[img..img + stored]);
    let dmem = imem_size as usize;
    // Interfaccia delle applicazioni in DMEM: cerca il DMEM mapper (id 4).
    let ih = dmem + iface_off;
    let b = buf.bytes();
    let (iver, ihdr, ient, icount) = (u8at(b, ih), u8at(b, ih + 1), u8at(b, ih + 2), u8at(b, ih + 3));
    if iver != 1 || ient < 8 {
        return Err(format!("interfaccia DMEM di FWSEC: versione {} voce {}", iver, ient));
    }
    let mut dmapper = None;
    for i in 0..icount as usize {
        let e = ih + ihdr as usize + i * ient as usize;
        if u32at(b, e) == 4 {
            dmapper = Some(u32at(b, e + 4) as usize);
        }
    }
    let dmapper = dmapper.ok_or("DMEM mapper di FWSEC assente")?;
    if b.get(dmem + dmapper..dmem + dmapper + 4) != Some(b"DMAP") {
        return Err(format!("DMEM mapper a {:#x} senza la firma DMAP", dmapper));
    }
    let cmd_in = u32at(b, dmem + dmapper + 8) as usize;
    let cmd_in_size = u32at(b, dmem + dmapper + 0xc);
    if cmd_in_size < 48 || cmd_in + 48 > dmem_size as usize {
        return Err(format!("buffer dei comandi di FWSEC a {:#x} lungo {}", cmd_in, cmd_in_size));
    }
    // Firma scelta con il fusibile della versione del microcodice (fls), §3.9.
    let fuse_reg = NV_FUSE_FPF_GSP_UCODE1_VERSION + 4 * (ucode_id as u64).saturating_sub(1);
    let fuse_raw = rd(bar0, fuse_reg);
    let fuse = 32 - fuse_raw.leading_zeros();
    let v = 1u32.checked_shl(fuse).unwrap_or(0);
    if v & sig_versions == 0 {
        return Err(format!("nessuna firma FWSEC per il fusibile {:#x} (versioni {:#x})", fuse_raw, sig_versions));
    }
    let idx = (sig_versions & (v - 1)).count_ones() as usize;
    // Dentro le firme del descrittore e dentro la ROM (il VBIOS è un dato della scheda).
    let sig = rom
        .get(d + 44 + idx * 384..d + 44 + (idx + 1) * 384)
        .filter(|_| idx < nsig)
        .ok_or_else(|| format!("firma FWSEC {} fuori dal descrittore ({} firme)", idx, nsig))?;
    buf.put(dmem + pkc_off as usize, sig);
    let note = format!(
        "immagini {}; espansione {:#x}; tabella falcon a {:#x} ({} voci), voce {} (app {:#x}), descrittore v3 a {:#x}: IMEM {:#x}, DMEM {:#x}, firma in DMEM a {:#x}, microcodice {}, engine {:#x}; fusibile {:#x} = {:#x} -> firma {} di {}; DMEM mapper a {:#x}, comandi a {:#x}",
        images.join(", "),
        exp,
        table,
        tcount,
        entry,
        app,
        d,
        imem_size,
        dmem_size,
        pkc_off,
        ucode_id,
        engine_mask,
        fuse_reg,
        fuse_raw,
        idx,
        nsig,
        dmapper,
        cmd_in
    );
    Ok(Fwsec {
        ucode: HsUcode {
            buf,
            imem_off: 0,
            imem_size,
            imem_va,
            dmem_off: imem_size,
            dmem_size,
            sig_dmem: pkc_off,
            ucode_id,
            engine_mask,
        },
        note,
        dmapper,
        cmd_in,
    })
}

/// Layout della VRAM per GSP-RM (kgspCalculateFbLayout_TU102, §6).
#[derive(Clone, Copy, Default)]
pub(super) struct FbLayout {
    pub fb_size: u64,
    pub vga_ws_offset: u64,
    pub vga_ws_reg: u32,
    pub wpr_end: u64,
    pub frts_offset: u64,
    pub boot_bin_offset: u64,
    pub gsp_fw_offset: u64,
    pub heap_offset: u64,
    pub heap_size: u64,
    pub wpr_start: u64,
    pub non_wpr_heap_offset: u64,
}

fn align_down(v: u64, a: u64) -> u64 {
    v & !(a - 1)
}

pub(super) fn fb_layout(bar0: u64, radix3_elf_size: u64, bootloader_size: u64) -> FbLayout {
    let fb_size = (rd(bar0, NV_USABLE_FB) as u64) << 20;
    let reg = rd(bar0, NV_PDISP_VGA_WORKSPACE_BASE);
    let mut ws = fb_size - (1 << 20);
    if reg & (1 << 3) != 0 {
        ws = ((reg >> 8) as u64) << 16;
        if ws < fb_size - (1 << 20) {
            ws = fb_size - 0x2_0000;
        }
    }
    let wpr_end = align_down(ws, 0x2_0000);
    let frts_offset = wpr_end - 0x10_0000;
    let boot_bin_offset = align_down(frts_offset - bootloader_size, 0x1000);
    let gsp_fw_offset = align_down(boot_bin_offset - radix3_elf_size, 0x1_0000);
    let fb_gb = fb_size.div_ceil(1 << 30);
    let heap = ((22u64 << 20) + (8 << 20) + align_up((96 << 10) * fb_gb, 1 << 20) + (96 << 20)).max(88 << 20);
    let heap_offset = align_down(gsp_fw_offset - heap, 1 << 20);
    let heap_size = align_down(gsp_fw_offset - heap_offset, 1 << 20);
    let wpr_start = heap_offset - (1 << 20);
    FbLayout {
        fb_size,
        vga_ws_offset: ws,
        vga_ws_reg: reg,
        wpr_end,
        frts_offset,
        boot_bin_offset,
        gsp_fw_offset,
        heap_offset,
        heap_size,
        wpr_start,
        non_wpr_heap_offset: wpr_start - (1 << 20),
    }
}

impl FbLayout {
    pub fn text(&self) -> String {
        format!(
            "VRAM {:#x}, area VGA {:#x} (registro {:#x}), fine WPR {:#x}, FRTS {:#x}, bootloader {:#x}, GSP-RM {:#x}, heap {:#x} ({} MiB), inizio WPR {:#x}, heap fuori WPR {:#x}",
            self.fb_size,
            self.vga_ws_offset,
            self.vga_ws_reg,
            self.wpr_end,
            self.frts_offset,
            self.boot_bin_offset,
            self.gsp_fw_offset,
            self.heap_offset,
            self.heap_size >> 20,
            self.wpr_start,
            self.non_wpr_heap_offset
        )
    }
}

/// Registri dello stato di avvio (sola lettura, §8.2).
pub(super) fn boot_state(bar0: u64) -> String {
    let r = |o: u64| rd(bar0, o);
    format!(
        "GFW: PLM {:#x}, stato {:#x}; WPR2 {:#x}-{:#x}; scratch BSI 14 {:#x}, 15 {:#x}; VBIOS scratch E {:#x}, 15 {:#x}; fusibili: debug {:#x}, FWSEC (GSP 9) {:#x}, booter (SEC2 3) {:#x}, scrubber (SEC2 13) {:#x}; VRAM {} MiB; area VGA {:#x}; {}; {}",
        r(NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PLM),
        r(NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT),
        r(NV_PFB_PRI_MMU_WPR2_ADDR_LO),
        r(NV_PFB_PRI_MMU_WPR2_ADDR_HI),
        r(NV_PGC6_BSI_SECURE_SCRATCH_14),
        r(NV_PGC6_BSI_SECURE_SCRATCH_15),
        r(NV_PBUS_VBIOS_SCRATCH_E),
        r(NV_PBUS_VBIOS_SCRATCH_15),
        r(NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS),
        r(NV_FUSE_FPF_GSP_UCODE1_VERSION + 4 * 8),
        r(NV_FUSE_FPF_SEC2_UCODE1_VERSION + 4 * 2),
        r(NV_FUSE_FPF_SEC2_UCODE1_VERSION + 4 * 12),
        r(NV_USABLE_FB),
        r(NV_PDISP_VGA_WORKSPACE_BASE),
        Falcon::gsp(bar0).state(),
        Falcon::sec2(bar0).state()
    )
}

/// FWSEC con il comando FRTS: crea WPR2 a `frts_offset` (1 MiB) e controlla l'esito (§3.11).
pub(super) fn run_frts(bar0: u64, f: &Fwsec, frts_offset: u64) -> Result<String, String> {
    if rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) & 0xffff_fff0 != 0 {
        return Err(format!("WPR2 già attiva ({:#x}): serve un riavvio della GPU", rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI)));
    }
    if rd(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT) & 0xff != 0xff {
        return Err(String::from("avvio della scheda (GFW) non completato"));
    }
    // Comando FRTS nel buffer dei comandi di FWSEC e init_cmd = 0x15 nel DMEM mapper.
    let dmem = f.ucode.dmem_off as usize;
    let b = &f.ucode.buf;
    let c = dmem + f.cmd_in;
    for (o, v) in [(0x00, 1u32), (0x04, 24), (0x08, 0), (0x0c, 0), (0x10, 0), (0x14, 2), (0x18, 1), (0x1c, 20)] {
        b.w32(c + o, v);
    }
    b.w32(c + 0x20, (frts_offset >> 12) as u32);
    b.w32(c + 0x24, 0x100);
    b.w32(c + 0x28, 2);
    b.w32(c + 0x2c, 0);
    b.w32(dmem + f.dmapper + 0x2c, 0x15);
    let gsp = Falcon::gsp(bar0);
    gsp.reset_falcon()?;
    let before = gsp.state();
    let (m0, m1, us) = gsp.run_hs(&f.ucode, Some((0, 0)), 4_000_000)?;
    let err = rd(bar0, NV_PBUS_VBIOS_SCRATCH_E) >> 16;
    let (lo, hi) = (rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO), rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI));
    let msg = format!(
        "FWSEC-FRTS in {} µs: mailbox {:#x}/{:#x}, errore FRTS {:#x}, WPR2 {:#x}-{:#x} (atteso inizio {:#x}); prima: {}; dopo: {}",
        us,
        m0,
        m1,
        err,
        lo,
        hi,
        frts_offset >> 12,
        before,
        gsp.state()
    );
    if err != 0 || hi & 0xffff_fff0 == 0 || (lo >> 4) as u64 != frts_offset >> 12 {
        return Err(msg);
    }
    Ok(msg)
}

/// FWSEC con il comando SB (prima di booter_unload, come nouveau nvkm_gsp_fwsec_sb e il
/// Kernel RM kgspExecuteFwsecSb): stesso buffer dei comandi di FRTS senza la regione, esito
/// nei 16 bit bassi di NV_PBUS_VBIOS_SCRATCH(0x15).
pub(super) fn run_sb(bar0: u64, f: &Fwsec) -> Result<String, String> {
    let dmem = f.ucode.dmem_off as usize;
    let b = &f.ucode.buf;
    let c = dmem + f.cmd_in;
    for (o, v) in [(0x00, 1u32), (0x04, 24), (0x08, 0), (0x0c, 0), (0x10, 0), (0x14, 2), (0x18, 0), (0x1c, 0), (0x20, 0), (0x24, 0), (0x28, 0), (0x2c, 0)] {
        b.w32(c + o, v);
    }
    b.w32(dmem + f.dmapper + 0x2c, 0x19);
    let gsp = Falcon::gsp(bar0);
    gsp.reset_falcon()?;
    let (m0, m1, us) = gsp.run_hs(&f.ucode, Some((0, 0)), 4_000_000)?;
    let err = rd(bar0, 0x1400 + 0x15 * 4) & 0xffff;
    let msg = format!("FWSEC-SB in {} µs: mailbox {:#x}/{:#x}, esito {:#x}", us, m0, m1, err);
    if err != 0 {
        return Err(msg);
    }
    Ok(msg)
}

/// booter_unload sul SEC2 (mailbox 0xff/0xff come nouveau tu102_gsp_booter_unload): toglie
/// WPR2 dopo lo scaricamento di GSP-RM.
pub(super) fn run_booter_unload(bar0: u64, u: &HsUcode) -> Result<String, String> {
    let sec2 = Falcon::sec2(bar0);
    sec2.reset_falcon()?;
    let (m0, m1, us) = sec2.run_hs(u, Some((0xff, 0xff)), 4_000_000)?;
    let hi = rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    let msg = format!("booter_unload in {} µs: mailbox {:#x}/{:#x}, WPR2 alta {:#x}", us, m0, m1, hi);
    if hi & 0xffff_fff0 != 0 {
        return Err(msg);
    }
    Ok(msg)
}

/// Booter (formato nouveau: nvfw_bin_hdr, nvfw_hs_header_v2, firme, nvfw_hs_load_header_v2,
/// immagine) pronto per il falcon SEC2, con la firma scelta dal fusibile (§5.1-5.3).
pub(super) fn booter_from_file(bar0: u64, file: &[u8]) -> Result<(HsUcode, String), String> {
    let w = |o: usize| -> Result<usize, String> {
        file.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize).ok_or(String::from("booter troncato"))
    };
    if w(0)? != 0x10de {
        return Err(String::from("booter: intestazione nvfw_bin_hdr assente"));
    }
    let (hdr, data_off, data_size) = (w(12)?, w(16)?, w(20)?);
    let (sig_off, sig_size, patch_loc_at, meta_at, num_sig_at, load_at) = (w(hdr)?, w(hdr + 4)?, w(hdr + 8)?, w(hdr + 16)?, w(hdr + 24)?, w(hdr + 28)?);
    let (patch_loc, num_sigs) = (w(patch_loc_at)?, w(num_sig_at)?);
    let (engine_id, ucode_id) = (w(meta_at + 4)?, w(meta_at + 8)?);
    let (os_data_off, os_data_size) = (w(load_at + 8)?, w(load_at + 12)?);
    let (app_code_off, app_code_size) = (w(load_at + 20)?, w(load_at + 24)?);
    let image = file.get(data_off..data_off + data_size).ok_or("booter: immagine troncata")?;
    if num_sigs == 0 || patch_loc < os_data_off || patch_loc + sig_size / num_sigs > data_size || app_code_off % 256 != 0 || os_data_off % 256 != 0 {
        return Err(String::from("booter: intestazioni incoerenti"));
    }
    // Ordine inverso rispetto a FWSEC: indice = firme − 1 − fls(fusibile).
    let fuse_reg = NV_FUSE_FPF_SEC2_UCODE1_VERSION + 4 * (ucode_id as u64).saturating_sub(1);
    let fuse_raw = rd(bar0, fuse_reg);
    let fuse = (32 - fuse_raw.leading_zeros()) as usize;
    if fuse > num_sigs - 1 {
        return Err(format!("booter: fusibile {:#x} oltre le {} firme", fuse_raw, num_sigs));
    }
    let idx = num_sigs - 1 - fuse;
    let one = sig_size / num_sigs;
    let sig = file.get(sig_off + idx * one..sig_off + (idx + 1) * one).ok_or("booter: firme troncate")?;
    let buf = Buf::new(data_size as u64)?;
    buf.put(0, image);
    buf.put(patch_loc, sig);
    let note = format!(
        "booter: immagine {:#x} byte, codice {:#x}+{:#x}, dati {:#x}+{:#x}, firma {} di {} (fusibile {:#x}) a {:#x}, microcodice {}, engine {:#x}",
        data_size, app_code_off, app_code_size, os_data_off, os_data_size, idx, num_sigs, fuse_raw, patch_loc, ucode_id, engine_id
    );
    Ok((
        HsUcode {
            buf,
            imem_off: app_code_off as u64,
            imem_size: app_code_size as u64,
            imem_va: app_code_off as u64,
            dmem_off: os_data_off as u64,
            dmem_size: os_data_size as u64,
            sig_dmem: (patch_loc - os_data_off) as u32,
            ucode_id: ucode_id as u32,
            engine_mask: engine_id as u32,
        },
        note,
    ))
}

/// Avvio di GSP-RM da Turing ad Ada (kgspBootstrap_TU102): FWSEC-FRTS se WPR2 non c'è
/// ancora, GSP in RISC-V con gli argomenti di LibOS nelle mailbox, booter_load sul SEC2
/// con l'indirizzo di GspFwWprMeta. Tutti i buffer devono essere già pronti.
pub(super) fn boot_falcons(bar0: u64, frts_offset: u64, run_frts_now: bool, booter: &HsUcode, meta_pa: u64, libos_pa: u64) -> Result<String, String> {
    let mut notes = Vec::new();
    if run_frts_now {
        let f = fwsec_from_prom(bar0)?;
        notes.push(run_frts(bar0, &f, frts_offset)?);
    }
    let gsp = Falcon::gsp(bar0);
    gsp.reset_riscv()?;
    gsp.w(0x40, libos_pa as u32);
    gsp.w(0x44, (libos_pa >> 32) as u32);
    let sec2 = Falcon::sec2(bar0);
    sec2.reset_falcon()?;
    let (m0, m1, us) = sec2.run_hs(booter, Some((meta_pa as u32, (meta_pa >> 32) as u32)), 4_000_000)?;
    let msg = format!(
        "booter in {} µs: mailbox {:#x}/{:#x}, WPR2 {:#x}-{:#x}; {}; {}",
        us,
        m0,
        m1,
        rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
        rd(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
        gsp.state(),
        sec2.state()
    );
    if m0 != 0 {
        return Err(format!("il booter segnala un errore: {}", msg));
    }
    notes.push(msg);
    Ok(notes.join("; "))
}
