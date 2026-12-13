//! Primo canale della GPU NVIDIA con GSP-RM: copy engine (passo "copia").
//!
//! all.llm fa la parte di Kernel RM (driver Linux in modalità client GSP): tiene
//! le tabelle delle pagine della GPU (formato MMU ver3, in RAM di sistema),
//! l'instance block del canale (in VRAM, scritto con la finestra PRAMIN), USERD,
//! GPFIFO e pushbuffer; GSP-RM riceve gli indirizzi con le allocazioni RM
//! (VA space "esterno" + SET_PAGE_DIRECTORY, canale GPFIFO, oggetto copy engine)
//! e programma l'hardware privilegiato. Il lavoro parte con il campanello
//! (doorbell) della regione usermode.

use super::*;

// Classi e controlli RM.
const FERMI_VASPACE_A: u32 = 0x90f1;
const BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xca6f;
const BLACKWELL_DMA_COPY_B: u32 = 0xcab5;
const CTRL_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
const CTRL_FIFO_GET_DEVICE_INFO_TABLE: u32 = 0x2080_1112;
const CTRL_CE_GET_ALL_PHYSICAL_CAPS: u32 = 0x2080_2a0b;
const CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE: u32 = 0x2080_2a08;
const CTRL_GPFIFO_SCHEDULE: u32 = 0xa06f_0103;
const CTRL_GPFIFO_BIND: u32 = 0xa06f_0104;
const CTRL_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;

const H_VASPACE: u32 = 0xcaf0_0003;
const H_CHANNEL: u32 = 0xcaf0_0004;
const H_COPY: u32 = 0xcaf0_0005;
const CHID: u32 = 1;

// Registri.
const NV_XAL_EP_BAR0_WINDOW: u64 = 0x10_fd40;
const NV_PRAMIN: u64 = 0x70_0000;
const NV_VF_DOORBELL: u64 = 0xbb_0090;
/// Maschera dei GRCE (dev_ce.h di GB202).
const NV_CE_GRCE_MASK: u64 = 0x10_40d8;

/// Blocchi di registri MMU fotografati prima e dopo il lavoro (diagnosi dei fault).
const MMU_SNAP: &[(u64, u64)] = &[(0x1f_a000, 0x1f_b000), (0x10_0c00, 0x10_1000)];

/// Instance block del canale nella VRAM (regione libera per il client, 8 GiB).
const VRAM_INSTANCE: u64 = 0x1000_0000;

// Finestra di indirizzi virtuali della GPU usata dalla prova (una sola tabella da 4 KiB).
const VA_BASE: u64 = 0x2000_0000;
const VA_PB: u64 = VA_BASE;
const VA_GPFIFO: u64 = VA_BASE + 0x1000;
const VA_SEM: u64 = VA_BASE + 0x2000;
const VA_SRC: u64 = VA_BASE + 0x1_0000;
const VA_DST: u64 = VA_BASE + 0x2_0000;
const COPY_LEN: u32 = 0x1_0000;

// Voci delle tabelle (ver3): directory e pagine in memoria di sistema coerente.
const PDE_SYS: u64 = 0x1c;
const PTE_SYS: u64 = 0x60d;
// In VRAM: apertura VIDEO_MEMORY (PDE 1, PTE 0), stessi PCF e KIND.
const PDE_VID: u64 = 0x1a;
const PTE_VID: u64 = 0x609;

static STARTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Intestazione di metodo "incrementing", sottocanale 0.
fn mhdr(addr: u32, n: u32) -> u32 {
    0x2000_0000 | (n << 16) | (addr >> 2)
}

/// Scrive nella VRAM con la finestra PRAMIN (1 MiB a BAR0 + 0x700000).
fn pramin_write(bar0: u64, vram: u64, words: &[u32]) -> Result<(), String> {
    let old = rd(bar0, NV_XAL_EP_BAR0_WINDOW);
    wr(bar0, NV_XAL_EP_BAR0_WINDOW, (old & !0x7f_ffff) | (vram >> 16) as u32);
    let base = NV_PRAMIN + (vram & 0xffff);
    for (i, w) in words.iter().enumerate() {
        wr(bar0, base + i as u64 * 4, *w);
    }
    let check = if words.is_empty() { 0 } else { rd(bar0, base) };
    wr(bar0, NV_XAL_EP_BAR0_WINDOW, old);
    if !words.is_empty() && check != words[0] {
        return Err(format!("PRAMIN: scritto {:#x}, riletto {:#x}", words[0], check));
    }
    Ok(())
}

/// Legge dalla VRAM con la finestra PRAMIN.
fn pramin_read(bar0: u64, vram: u64, n: usize) -> Vec<u32> {
    let old = rd(bar0, NV_XAL_EP_BAR0_WINDOW);
    wr(bar0, NV_XAL_EP_BAR0_WINDOW, (old & !0x7f_ffff) | (vram >> 16) as u32);
    let base = NV_PRAMIN + (vram & 0xffff);
    let v = (0..n).map(|i| rd(bar0, base + i as u64 * 4)).collect();
    wr(bar0, NV_XAL_EP_BAR0_WINDOW, old);
    v
}

/// Parole diverse da zero di un blocco ("indice:valore"), per la diagnosi.
fn nonzero(words: &[u32]) -> String {
    let v: Vec<String> =
        words.iter().enumerate().filter(|(_, w)| **w != 0).map(|(i, w)| format!("{}:{:#x}", i, w)).collect();
    v.join(" ")
}

/// VRAM per la variante "copia-vram": tabelle, GPFIFO, pushbuffer, USERD e dati.
const VRAM_DATA: u64 = 0x2_0010_0000;

/// Memoria della prova: RAM di sistema oppure VRAM (scritta e letta con la finestra PRAMIN).
enum Mem {
    Sys(Buf),
    Vid { bar0: u64, pa: u64, len: u64 },
}

impl Mem {
    fn pa(&self) -> u64 {
        match self {
            Mem::Sys(b) => b.pa,
            Mem::Vid { pa, .. } => *pa,
        }
    }
    fn len(&self) -> u64 {
        match self {
            Mem::Sys(b) => b.len,
            Mem::Vid { len, .. } => *len,
        }
    }
    fn vid(&self) -> bool {
        matches!(self, Mem::Vid { .. })
    }
    fn w32(&self, off: usize, v: u32) {
        match self {
            Mem::Sys(b) => b.w32(off, v),
            Mem::Vid { bar0, pa, .. } => {
                let _ = pramin_write(*bar0, pa + off as u64, &[v]);
            }
        }
    }
    fn w64(&self, off: usize, v: u64) {
        self.w32(off, v as u32);
        self.w32(off + 4, (v >> 32) as u32);
    }
    fn write_words(&self, off: usize, words: &[u32]) {
        match self {
            Mem::Sys(_) => {
                for (i, w) in words.iter().enumerate() {
                    self.w32(off + i * 4, *w);
                }
            }
            Mem::Vid { bar0, pa, .. } => {
                // A blocchi dentro la stessa finestra da 64 KiB.
                let mut done = 0;
                while done < words.len() {
                    let addr = pa + (off + done * 4) as u64;
                    let room = ((0x1_0000 - (addr & 0xffff)) / 4) as usize;
                    let n = room.min(words.len() - done);
                    let _ = pramin_write(*bar0, addr, &words[done..done + n]);
                    done += n;
                }
            }
        }
    }
    fn r32(&self, off: usize) -> u32 {
        match self {
            Mem::Sys(b) => b.r32(off),
            Mem::Vid { bar0, pa, .. } => pramin_read(*bar0, pa + off as u64, 1)[0],
        }
    }
    fn read_words(&self, off: usize, n: usize) -> Vec<u32> {
        match self {
            Mem::Sys(b) => {
                crate::arch::cpu::clflush_range(b.pa + off as u64, (n * 4) as u64);
                (0..n).map(|i| b.r32(off + i * 4)).collect()
            }
            Mem::Vid { bar0, pa, .. } => {
                let mut v = Vec::with_capacity(n);
                while v.len() < n {
                    let addr = pa + (off + v.len() * 4) as u64;
                    let room = ((0x1_0000 - (addr & 0xffff)) / 4) as usize;
                    let k = room.min(n - v.len());
                    v.extend(pramin_read(*bar0, addr, k));
                }
                v
            }
        }
    }
    /// Voce PDE/PTE (ver3) verso questa memoria: apertura di sistema coerente o VRAM.
    fn pde(&self) -> u64 {
        self.pa() | if self.vid() { PDE_VID } else { PDE_SYS }
    }
    fn pte(&self, page: u64) -> u64 {
        (self.pa() + page * PAGE) | if self.vid() { PTE_VID } else { PTE_SYS }
    }
}

/// Motore della tabella dei dispositivi (FIFO_GET_DEVICE_INFO_TABLE).
struct Engine {
    rm_type: u32,
    runlist: u32,
    chram: u32,
    name: String,
}

fn device_info(rpc: &mut Rpc, hic: u32, his: u32) -> Result<Vec<Engine>, String> {
    let mut out = Vec::new();
    let mut base = 0u32;
    // Al massimo 4 richieste da 32 motori (GSP-RM potrebbe dire sempre "ce ne sono altri").
    for _ in 0..4 {
        let mut p = alloc::vec![0u8; 0xc8c];
        p[0..4].copy_from_slice(&base.to_le_bytes());
        let r = rpc.control(hic, his, CTRL_FIFO_GET_DEVICE_INFO_TABLE, &p)?;
        let n = (le32(&r, 4) as usize).min(32);
        for i in 0..n {
            let e = 0xc + i * 0x64;
            let d = |k: usize| le32(&r, e + 4 * k) as u32;
            out.push(Engine { rm_type: d(2), runlist: d(3), chram: d(14), name: cstr(&r[e + 0x54..e + 0x64]) });
        }
        if r[8] == 0 || n < 32 {
            break;
        }
        base += 32;
    }
    Ok(out)
}

/// Passo "copia": canale con il copy engine e copia di 64 KiB nella RAM di sistema.
pub(super) fn copy_test(vram: bool) -> Result<String, String> {
    if STARTED.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("prova del canale già fatta: serve un riavvio"));
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let bar0 = rpc.bar0;
    let (hic, his) = rpc.internal.ok_or("prima il passo info (handle interni e oggetti RM)")?;
    let mut out: Vec<String> = Vec::new();

    // 1. Motori: un copy engine asincrono (non GRCE), che legge e scrive la RAM di sistema.
    let engines = device_info(rpc, hic, his)?;
    let gr_runlist = engines.iter().find(|e| e.rm_type == 1).map(|e| e.runlist);
    let caps = rpc.control(hic, his, CTRL_CE_GET_ALL_PHYSICAL_CAPS, &[0u8; 0x88])?;
    let present = le64(&caps, 0x80);
    let mut chosen: Option<(u32, &Engine)> = None;
    let mut ces: Vec<String> = Vec::new();
    // Copy engine dalla tabella dei motori (tipi RM COPY0..COPY19 = 9..28). I GRCE (copy
    // engine della grafica, maschera NV_CE_GRCE_MASK di GB202, di solito CE0-CE3) non
    // funzionano da soli come copy engine asincroni (nouveau li scarta): con CE1 il PBDMA
    // andava in fault UNBOUND_INST_BLOCK. Le capacità di GSP-RM, se le dà (sul portatile
    // "present" arriva a 0), dicono anche chi legge la RAM di sistema.
    let grce = rd(bar0, NV_CE_GRCE_MASK) & 0x3ff;
    for n in 0..20u32 {
        let eng = engines.iter().find(|e| e.rm_type == 9 + n);
        if eng.is_none() && present & (1 << n) == 0 {
            continue;
        }
        let mut c0 = if present & (1 << n) != 0 { caps[n as usize * 2] } else { 0x0c };
        if grce & (1 << n) != 0 {
            c0 |= 1;
        }
        ces.push(format!(
            "CE{}{}{}",
            n,
            if c0 & 1 != 0 { "(GRCE)" } else { "" },
            eng.map(|e| format!("@rl{}", e.runlist)).unwrap_or_default()
        ));
        if chosen.is_none() && c0 & 1 == 0 && c0 & 0x0c == 0x0c {
            if let Some(e) = eng {
                if Some(e.runlist) != gr_runlist {
                    chosen = Some((n, e));
                }
            }
        }
    }
    let (ce, eng) = chosen.ok_or_else(|| {
        let list: Vec<String> =
            engines.iter().map(|e| format!("{}:tipo{}@rl{}", e.name, e.rm_type, e.runlist)).collect();
        format!(
            "nessun copy engine adatto (CE: {}; present {:#x}; runlist GR {:?}; motori: {})",
            ces.join(" "),
            present,
            gr_runlist,
            list.join(" ")
        )
    })?;
    let (runlist, chram) = (eng.runlist, eng.chram);
    out.push(format!(
        "motori: {}; GRCE {:#x}; copy engine: {}; scelto CE{} ({}) sulla runlist {}",
        engines.len(),
        grce,
        ces.join(" "),
        ce,
        eng.name,
        runlist
    ));
    let mb_size = le32(&rpc.control(hic, his, CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE, &[0u8; 4])?, 0).max(0x1000);

    // 2. Memoria: tabelle, pushbuffer, GPFIFO, semafori, USERD e dati nella RAM di sistema
    // (passo "copia") o nella VRAM (passo "copia-vram"); il method buffer sempre in RAM.
    let mut next_vid = VRAM_DATA;
    let mut new_mem = |len: u64| -> Result<Mem, String> {
        if vram {
            let pa = next_vid;
            next_vid += (len + PAGE - 1) & !(PAGE - 1);
            let m = Mem::Vid { bar0, pa, len };
            m.write_words(0, &alloc::vec![0u32; (len / 4) as usize]);
            Ok(m)
        } else {
            Ok(Mem::Sys(Buf::new(len)?))
        }
    };
    let pd4 = new_mem(PAGE)?;
    let pd3 = new_mem(PAGE)?;
    let pd2 = new_mem(PAGE)?;
    let pd1 = new_mem(PAGE)?;
    let pd0 = new_mem(PAGE)?;
    let pt = new_mem(PAGE)?;
    let pb = new_mem(PAGE)?;
    let gpfifo = new_mem(PAGE)?;
    let sem = new_mem(PAGE)?;
    let userd = new_mem(PAGE)?;
    let src = new_mem(COPY_LEN as u64)?;
    let dst = new_mem(COPY_LEN as u64)?;
    let mthd = Buf::new(mb_size)?;
    pd4.w64(0, pd3.pde());
    pd3.w64(0, pd2.pde());
    pd2.w64(0, pd1.pde());
    pd1.w64(((VA_BASE >> 29) & 0x1ff) as usize * 8, pd0.pde());
    let i0 = ((VA_BASE >> 21) & 0xff) as usize * 16;
    pd0.w64(i0, 0);
    pd0.w64(i0 + 8, pt.pde());
    let map = |va: u64, b: &Mem| {
        for p in 0..b.len() / PAGE {
            pt.w64((((va - VA_BASE) >> 12) + p) as usize * 8, b.pte(p));
        }
    };
    map(VA_PB, &pb);
    map(VA_GPFIFO, &gpfifo);
    map(VA_SEM, &sem);
    map(VA_SRC, &src);
    map(VA_DST, &dst);
    let pattern: Vec<u32> = (0..COPY_LEN / 4).map(|i| i.wrapping_mul(0x9e37_79b1) ^ 0xa11_1a11).collect();
    src.write_words(0, &pattern);

    // 3. Instance block nella VRAM: prova di scrittura, poi 4 KiB di zeri.
    pramin_write(bar0, VRAM_INSTANCE, &[0x1234_5678])?;
    pramin_write(bar0, VRAM_INSTANCE, &[0u32; 1024])?;

    // 4. VA space esterno e radice delle nostre tabelle.
    let (hc, hd) = (H_CLIENT, H_DEVICE);
    let mut vas = alloc::vec![0u8; 0x30];
    vas[4..8].copy_from_slice(&8u32.to_le_bytes()); // IS_EXTERNALLY_OWNED
    rpc.alloc(hc, hd, H_VASPACE, FERMI_VASPACE_A, &vas).map_err(|e| format!("VA space: {}", e))?;
    // Radice delle nostre tabelle con il controllo RM NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY sul
    // device, come nouveau (r535_mmu_vaspace_new) e UVM; l'RPC 54 (percorso vGPU) lasciava il
    // PBDMA senza instance block collegato (fault UNBOUND_INST_BLOCK).
    // flags: APERTURE (1:0) 0 VIDMEM / 1 SYSMEM_COH, ALL_CHANNELS (bit 3).
    let pd_flags: u32 = if vram { 0x8 } else { 0x9 };
    let mut spd = [0u8; 0x20];
    spd[0..8].copy_from_slice(&pd4.pa().to_le_bytes());
    spd[8..12].copy_from_slice(&2u32.to_le_bytes()); // numEntries: PD4 ha 2 voci (bit 56)
    spd[12..16].copy_from_slice(&pd_flags.to_le_bytes());
    spd[16..20].copy_from_slice(&H_VASPACE.to_le_bytes());
    rpc.control(hc, hd, CTRL_DMA_SET_PAGE_DIRECTORY, &spd).map_err(|e| format!("SET_PAGE_DIRECTORY: {}", e))?;

    // 5. Canale GPFIFO (TSG implicito, sottocontesto 0) e oggetto copy engine.
    let mut ch = alloc::vec![0u8; 0x170];
    let w32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |b: &mut Vec<u8>, o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    w64(&mut ch, 0x08, VA_GPFIFO);
    w32(&mut ch, 0x10, 512);
    w32(&mut ch, 0x14, 0x20 | ((CHID & 7) << 8) | ((CHID >> 3) << 12) | (1 << 21));
    w32(&mut ch, 0x1c, H_VASPACE);
    w32(&mut ch, 0x80, 9 + ce);
    let mem = |b: &mut Vec<u8>, o: usize, base: u64, size: u64, space: u32, cache: u32| {
        b[o..o + 8].copy_from_slice(&base.to_le_bytes());
        b[o + 8..o + 16].copy_from_slice(&size.to_le_bytes());
        b[o + 16..o + 20].copy_from_slice(&space.to_le_bytes());
        b[o + 20..o + 24].copy_from_slice(&cache.to_le_bytes());
    };
    mem(&mut ch, 0x90, VRAM_INSTANCE, 0x1000, 2, 1);
    if vram {
        mem(&mut ch, 0xa8, userd.pa(), 0x200, 2, 1);
    } else {
        mem(&mut ch, 0xa8, userd.pa(), 0x200, 1, 0);
    }
    mem(&mut ch, 0xc0, VRAM_INSTANCE, 0x200, 2, 1);
    mem(&mut ch, 0xd8, mthd.pa, mthd.len, 1, 0);
    w32(&mut ch, 0xf4, 0x15); // privilegio ADMIN (come nouveau), niente notificatori
    w32(&mut ch, 0x128, 0xffff_ffff);
    crate::arch::cpu::wbinvd();
    rpc.alloc(hc, hd, H_CHANNEL, BLACKWELL_CHANNEL_GPFIFO_B, &ch).map_err(|e| format!("canale: {}", e))?;
    // Canale legato al copy engine, come kchannelBindToRunlist di Kernel RM in modalità client
    // GSP (e come nvidia-push e lo scrubber): senza, il PBDMA va in fault al primo lavoro.
    rpc.control(hc, H_CHANNEL, CTRL_GPFIFO_BIND, &(9 + ce).to_le_bytes()).map_err(|e| format!("BIND: {}", e))?;
    let mut cep = [0u8; 8];
    cep[0..4].copy_from_slice(&1u32.to_le_bytes());
    cep[4..8].copy_from_slice(&(9 + ce).to_le_bytes());
    rpc.alloc(hc, H_CHANNEL, H_COPY, BLACKWELL_DMA_COPY_B, &cep).map_err(|e| format!("oggetto copy engine: {}", e))?;
    rpc.control(hc, H_CHANNEL, CTRL_GPFIFO_SCHEDULE, &[1, 0]).map_err(|e| format!("SCHEDULE: {}", e))?;
    let chram_before = if chram != 0 { rd(bar0, chram as u64 + 4 * CHID as u64) } else { 0 };

    // 6. Pushbuffer: prima un semaforo dell'host (lo scrive il PBDMA da solo: dice se GPFIFO e
    // pushbuffer sono stati letti), poi la copia virtuale SRC → DST e il semaforo del CE.
    let cmds = [
        mhdr(0x05c, 4),
        (VA_SEM + 0x10) as u32,
        ((VA_SEM + 0x10) >> 32) as u32,
        0x5678,
        0,
        mhdr(0x06c, 1),
        1,
        mhdr(0x000, 1),
        BLACKWELL_DMA_COPY_B,
        mhdr(0x400, 4),
        (VA_SRC >> 32) as u32,
        VA_SRC as u32,
        (VA_DST >> 32) as u32,
        VA_DST as u32,
        mhdr(0x418, 1),
        COPY_LEN,
        mhdr(0x240, 3),
        (VA_SEM >> 32) as u32,
        VA_SEM as u32,
        0x1234,
        mhdr(0x300, 1),
        0x0400_018e,
    ];
    pb.write_words(0, &cmds);
    gpfifo.w32(0, VA_PB as u32 & !3);
    gpfifo.w32(4, ((VA_PB >> 32) as u32 & 0xff) | ((cmds.len() as u32) << 10));
    // Token del campanello calcolato da GSP-RM (NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN).
    let ours = (runlist << 16) | (1 << 30) | CHID;
    let token = match rpc.control(hc, H_CHANNEL, CTRL_GET_WORK_SUBMIT_TOKEN, &[0u8; 4]) {
        Ok(r) => le32(&r, 0) as u32,
        Err(e) => {
            out.push(format!("token del campanello non dato: {}", e));
            ours
        }
    };
    out.push(format!("token del campanello {:#x} (nostro {:#x})", token, ours));
    crate::arch::cpu::wbinvd();
    userd.w32(0x8c, 1);
    if !vram {
        crate::arch::cpu::clflush_range(userd.pa(), 0x200);
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    // Fotografia dei blocchi MMU prima del campanello (per vedere quali registri cambiano).
    let snap = |bar0: u64| -> Vec<u32> {
        MMU_SNAP.iter().flat_map(|&(a, b)| (a..b).step_by(4).map(move |o| rd(bar0, o))).collect()
    };
    let before = snap(bar0);
    let t0 = crate::arch::cpu::rdtsc();
    // Il token di GSP-RM (solo il numero del canale) non fa partire il canale: CHRAM resta
    // 0x2. Serve la forma di dev_vm.h di GB202: RUNLIST_ID 22:16 + RUNLIST_DOORBELL (bit 30).
    wr(bar0, NV_VF_DOORBELL, ours);

    // 7. Attesa dei semafori, con gli eventi di GSP-RM.
    let mut events: Vec<String> = Vec::new();
    let done = loop {
        let sw = sem.read_words(0, 5);
        if sw[0] == 0x1234 && sw[4] == 0x5678 {
            break true;
        }
        if crate::arch::cpu::elapsed_us(t0) > 3_000_000 {
            break false;
        }
        match rpc.recv() {
            Some(Ok(m)) => {
                if let Some(e) = rpc.event(&m)? {
                    events.push(e);
                }
            }
            Some(Err(e)) => events.push(e),
            None => crate::arch::cpu::delay_us(20),
        }
    };
    let us = crate::arch::cpu::elapsed_us(t0);
    let chram_after = if chram != 0 { rd(bar0, chram as u64 + 4 * CHID as u64) } else { 0 };
    let dw = dst.read_words(0, COPY_LEN as usize / 4);
    let diff = dw.iter().zip(pattern.iter()).filter(|(a, b)| a != b).count();
    let ud = userd.read_words(0, 0x200 / 4);
    let state = format!(
        "semafori CE {:#x} / host {:#x}, parole copiate diverse {}, USERD [{}], GP_GET {}, CHRAM {:#x} -> {:#x}{}",
        sem.r32(0),
        sem.r32(0x10),
        diff,
        nonzero(&ud),
        ud[0x88 / 4],
        chram_before,
        chram_after,
        if events.is_empty() { String::new() } else { format!(", eventi: {}", events.join(" ")) }
    );
    if !done {
        // Altri 7 s per l'evento RC di GSP-RM (indirizzo e tipo del fault), poi l'instance
        // block scritto da GSP-RM (RAMFC nelle parole 0-127, PDB dalla 128).
        let t1 = crate::arch::cpu::rdtsc();
        while crate::arch::cpu::elapsed_us(t1) < 7_000_000 {
            match rpc.recv() {
                Some(Ok(m)) => {
                    if let Some(e) = rpc.event(&m)? {
                        events.push(e);
                    }
                }
                Some(Err(e)) => events.push(e),
                None => crate::arch::cpu::delay_us(100),
            }
        }
        let inst = pramin_read(bar0, VRAM_INSTANCE, 1024);
        let after = snap(bar0);
        let offs: Vec<u64> = MMU_SNAP.iter().flat_map(|&(a, b)| (a..b).step_by(4)).collect();
        let changed: Vec<String> = offs
            .iter()
            .zip(before.iter().zip(after.iter()))
            .filter(|(_, (x, y))| x != y)
            .take(60)
            .map(|(o, (x, y))| format!("{:#x}:{:#x}->{:#x}", o, x, y))
            .collect();
        out.push(format!("registri MMU cambiati: [{}]", changed.join(" ")));
        return Err(format!(
            "{}; il lavoro non finisce entro 3 s: {}; dopo 10 s: CHRAM {:#x}, eventi: [{}]; indirizzi: PD4 {:#x} USERD {:#x} GPFIFO {:#x} PB {:#x} mthd {:#x}; instance block: {}",
            out.join("; "),
            state,
            if chram != 0 { rd(bar0, chram as u64 + 4 * CHID as u64) } else { 0 },
            events.join(" | "),
            pd4.pa(),
            userd.pa(),
            gpfifo.pa(),
            pb.pa(),
            mthd.pa,
            nonzero(&inst)
        ));
    }
    if diff != 0 {
        return Err(format!("{}; copia finita ma {} parole su {} diverse: {}", out.join("; "), diff, COPY_LEN / 4, state));
    }
    out.push(format!(
        "canale {} con VA space esterno e instance block in VRAM; copia di {} KiB dalla GPU in {} us, dati identici; {}",
        CHID,
        COPY_LEN >> 10,
        us,
        state
    ));
    Ok(out.join("; "))
}

// ---------------------------------------------------------------------------
// Canale di calcolo (motore GR, classe BLACKWELL_COMPUTE_B): passo "calcolo"
// ---------------------------------------------------------------------------
//
// Come nouveau (r535_gr_oneinit, r535_gr_promote_ctx): GSP-RM dice dimensioni e
// allineamenti dei buffer di contesto di GR; all.llm li alloca in VRAM, li mappa (come
// privilegiati) nelle sue tabelle e li "promuove" a GSP-RM con NV2080_CTRL_CMD_GPU_PROMOTE_CTX;
// la prima allocazione di un oggetto di GR fa creare a GSP-RM il contesto "golden".

const BLACKWELL_COMPUTE_B: u32 = 0xcec0;
/// Sottocanale della classe di calcolo sui canali di GR.
const SUBCH_COMPUTE: u32 = 1;
const CTRL_GR_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0a32;
const CTRL_GPU_PROMOTE_CTX: u32 = 0x2080_012b;
const H_VASPACE_GR: u32 = 0xcaf0_0013;
const H_CHANNEL_GR: u32 = 0xcaf0_0014;
const H_COMPUTE: u32 = 0xcaf0_0015;
const CHID_GR: u32 = 2;
/// Instance block del canale di calcolo e buffer di contesto nella VRAM.
const VRAM_INSTANCE_GR: u64 = 0x1001_0000;
const VRAM_CTXBUF: u64 = 0x1_0000_0000;
// PTE ver3 verso la VRAM, privilegiate (PCF PRIVILEGE_RW / _RO, ATOMIC, CACHED, ACE).
const PTE_VID_PRIV_RW: u64 = 0x611;
const PTE_VID_PRIV_RO: u64 = 0x631;

static STARTED_GR: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Tabelle delle pagine ver3 nella RAM di sistema per la finestra VA_BASE..VA_BASE+512 MiB
/// (PD4..PD1 fissi, PD0 con una tabella da 4 KiB per ogni 2 MiB, creata quando serve).
struct Vmm {
    pd4: Buf,
    pd0: Buf,
    pts: Vec<(usize, Buf)>,
    _keep: [Buf; 3],
}

impl Vmm {
    fn new() -> Result<Vmm, String> {
        let (pd4, pd3, pd2, pd1, pd0) = (Buf::new(PAGE)?, Buf::new(PAGE)?, Buf::new(PAGE)?, Buf::new(PAGE)?, Buf::new(PAGE)?);
        pd4.w64(0, pd3.pa | PDE_SYS);
        pd3.w64(0, pd2.pa | PDE_SYS);
        pd2.w64(0, pd1.pa | PDE_SYS);
        pd1.w64(((VA_BASE >> 29) & 0x1ff) as usize * 8, pd0.pa | PDE_SYS);
        Ok(Vmm { pd4, pd0, pts: Vec::new(), _keep: [pd3, pd2, pd1] })
    }
    fn map(&mut self, va: u64, pa: u64, len: u64, flags: u64) -> Result<(), String> {
        if va < VA_BASE || va + len > VA_BASE + (512 << 20) || va & (PAGE - 1) != 0 {
            return Err(format!("mappatura fuori dalla finestra: {:#x}+{:#x}", va, len));
        }
        for p in 0..len.div_ceil(PAGE) {
            let v = va + p * PAGE;
            let i0 = ((v >> 21) & 0xff) as usize;
            if !self.pts.iter().any(|(i, _)| *i == i0) {
                let pt = Buf::new(PAGE)?;
                self.pd0.w64(i0 * 16, 0);
                self.pd0.w64(i0 * 16 + 8, pt.pa | PDE_SYS);
                self.pts.push((i0, pt));
            }
            let pt = &self.pts.iter().find(|(i, _)| *i == i0).unwrap().1;
            pt.w64(((v >> 12) & 0x1ff) as usize * 8, (pa + p * PAGE) | flags);
        }
        Ok(())
    }
}

/// Buffer di contesto di GR (come la tabella di r535_gr_get_ctxbuf_info).
struct CtxBuf {
    id: u16,
    size: u64,
    align: u64,
    init: bool,
    ro: bool,
    va: u64,
    pa: u64,
}

pub(super) fn compute_test() -> Result<String, String> {
    if STARTED_GR.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("prova del canale di calcolo già fatta: serve un riavvio"));
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let bar0 = rpc.bar0;
    let (hic, his) = rpc.internal.ok_or("prima il passo info (handle interni e oggetti RM)")?;
    let (hc, hd) = (H_CLIENT, H_DEVICE);
    let mut out: Vec<String> = Vec::new();

    // 1. Motore GR: runlist e CHRAM.
    let engines = device_info(rpc, hic, his)?;
    let gr = engines.iter().find(|e| e.rm_type == 1).ok_or("motore GR non trovato")?;
    let (runlist, chram) = (gr.runlist, gr.chram);

    // 2. Buffer di contesto: (id GSP-RM, id della promozione, globale, da inizializzare, sola lettura).
    let info = rpc.control(hic, his, CTRL_GR_CONTEXT_BUFFERS_INFO, &[0u8; 8 * 0x1a * 8])?;
    let map: [(usize, u16, bool, bool); 8] = [
        (0x00, 0, true, false),  // GRAPHICS -> MAIN
        (0x10, 2, true, false),  // PATCH
        (0x11, 3, false, false), // BUNDLE_CB
        (0x0d, 4, false, false), // PAGEPOOL
        (0x13, 5, false, false), // ATTRIBUTE_CB
        (0x14, 6, false, false), // RTV_CB_GLOBAL
        (0x17, 9, true, false),  // FECS_EVENT
        (0x18, 10, true, true),  // PRIV_ACCESS_MAP
    ];
    let mut bufs: Vec<CtxBuf> = Vec::new();
    let mut sizes: Vec<String> = Vec::new();
    for (id0, id, init, ro) in map {
        let mut size = le32(&info, id0 * 8) as u64;
        sizes.push(format!("{}:{:#x}", id, size));
        if size == 0 {
            continue;
        }
        if id == 0 {
            size = size.div_ceil(PAGE) * PAGE + 64 * PAGE; // intestazioni dei sottocontesti
        }
        let page: u64 = if size >= 1 << 21 { 1 << 21 } else if size >= 1 << 16 { 1 << 16 } else { 1 << 12 };
        let align = if id == 5 { size.next_power_of_two() } else { page };
        bufs.push(CtxBuf { id, size, align, init, ro, va: 0, pa: 0 });
        if id == 10 {
            bufs.push(CtxBuf { id: 11, size, align, init, ro, va: 0, pa: 0 }); // UNRESTRICTED_PRIV_ACCESS_MAP
        }
    }
    out.push(format!("buffer di contesto (id:dimensione) {}", sizes.join(" ")));

    // 3. VRAM e indirizzi virtuali; azzeramento dei buffer da inizializzare.
    let mut vmm = Vmm::new()?;
    let pb = Buf::new(PAGE)?;
    let gpfifo = Buf::new(PAGE)?;
    let sem = Buf::new(PAGE)?;
    let userd = Buf::new(PAGE)?;
    let mb_size = le32(&rpc.control(hic, his, CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE, &[0u8; 4])?, 0).max(0x1000);
    let mthd = Buf::new(mb_size)?;
    vmm.map(VA_PB, pb.pa, PAGE, PTE_SYS)?;
    vmm.map(VA_GPFIFO, gpfifo.pa, PAGE, PTE_SYS)?;
    vmm.map(VA_SEM, sem.pa, PAGE, PTE_SYS)?;
    // Anche i buffer del programma, prima di qualsiasi lavoro: l'MMU tiene in cache le righe
    // delle tabelle già lette, e una voce aggiunta dopo dà un fault PTE (XID 31) finché non
    // si invalida il TLB.
    let code = Buf::new(PAGE)?;
    let params = Buf::new(PAGE)?;
    let qmd = Buf::new(PAGE)?;
    let outb = Buf::new(PROVA_GROUPS as u64 * 64 * 4)?;
    vmm.map(VA_CODE, code.pa, PAGE, PTE_SYS)?;
    vmm.map(VA_PARAMS, params.pa, PAGE, PTE_SYS)?;
    vmm.map(VA_QMD, qmd.pa, PAGE, PTE_SYS)?;
    vmm.map(VA_OUT, outb.pa, outb.len, PTE_SYS)?;
    let mut next_pa = VRAM_CTXBUF;
    let mut next_va = VA_BASE + (16 << 20);
    let t_zero = crate::arch::cpu::rdtsc();
    for b in bufs.iter_mut() {
        next_pa = next_pa.next_multiple_of(b.align.max(PAGE));
        b.pa = next_pa;
        next_pa += b.size.div_ceil(PAGE) * PAGE;
        if b.init {
            let words = alloc::vec![0u32; (b.size.div_ceil(PAGE) * PAGE / 4) as usize];
            Mem::Vid { bar0, pa: b.pa, len: b.size }.write_words(0, &words);
        }
        if b.id != 10 {
            next_va = next_va.next_multiple_of(b.align.max(PAGE));
            b.va = next_va;
            next_va += b.size.div_ceil(PAGE) * PAGE;
            vmm.map(b.va, b.pa, b.size, if b.ro { PTE_VID_PRIV_RO } else { PTE_VID_PRIV_RW })?;
        }
    }
    out.push(format!(
        "VRAM per i contesti {} MiB, VA fino a {:#x}, azzeramento {} ms",
        (next_pa - VRAM_CTXBUF) >> 20,
        next_va,
        crate::arch::cpu::elapsed_us(t_zero) / 1000
    ));
    pramin_write(bar0, VRAM_INSTANCE_GR, &[0u32; 1024])?;
    crate::arch::cpu::wbinvd();

    // 4. VA space esterno, canale sulla runlist di GR, BIND.
    let mut vas = alloc::vec![0u8; 0x30];
    vas[4..8].copy_from_slice(&8u32.to_le_bytes());
    rpc.alloc(hc, hd, H_VASPACE_GR, FERMI_VASPACE_A, &vas).map_err(|e| format!("VA space: {}", e))?;
    let mut spd = [0u8; 0x20];
    spd[0..8].copy_from_slice(&vmm.pd4.pa.to_le_bytes());
    spd[8..12].copy_from_slice(&2u32.to_le_bytes());
    spd[12..16].copy_from_slice(&0x9u32.to_le_bytes());
    spd[16..20].copy_from_slice(&H_VASPACE_GR.to_le_bytes());
    rpc.control(hc, hd, CTRL_DMA_SET_PAGE_DIRECTORY, &spd).map_err(|e| format!("SET_PAGE_DIRECTORY: {}", e))?;
    let mut ch = alloc::vec![0u8; 0x170];
    let w32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |b: &mut Vec<u8>, o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    w64(&mut ch, 0x08, VA_GPFIFO);
    w32(&mut ch, 0x10, 512);
    w32(&mut ch, 0x14, 0x20 | ((CHID_GR & 7) << 8) | ((CHID_GR >> 3) << 12) | (1 << 21));
    w32(&mut ch, 0x1c, H_VASPACE_GR);
    w32(&mut ch, 0x80, 1); // NV2080_ENGINE_TYPE_GR0
    let mem = |b: &mut Vec<u8>, o: usize, base: u64, size: u64, space: u32, cache: u32| {
        b[o..o + 8].copy_from_slice(&base.to_le_bytes());
        b[o + 8..o + 16].copy_from_slice(&size.to_le_bytes());
        b[o + 16..o + 20].copy_from_slice(&space.to_le_bytes());
        b[o + 20..o + 24].copy_from_slice(&cache.to_le_bytes());
    };
    mem(&mut ch, 0x90, VRAM_INSTANCE_GR, 0x1000, 2, 1);
    mem(&mut ch, 0xa8, userd.pa, 0x200, 1, 0);
    mem(&mut ch, 0xc0, VRAM_INSTANCE_GR, 0x200, 2, 1);
    mem(&mut ch, 0xd8, mthd.pa, mthd.len, 1, 0);
    w32(&mut ch, 0xf4, 0x15);
    w32(&mut ch, 0x128, 0xffff_ffff);
    rpc.alloc(hc, hd, H_CHANNEL_GR, BLACKWELL_CHANNEL_GPFIFO_B, &ch).map_err(|e| format!("canale: {}", e))?;
    rpc.control(hc, H_CHANNEL_GR, CTRL_GPFIFO_BIND, &1u32.to_le_bytes()).map_err(|e| format!("BIND: {}", e))?;

    // 5. Promozione dei buffer di contesto (tutti allocati, come per il contesto "golden").
    let mut pc = alloc::vec![0u8; 0x30 + 16 * 0x20];
    w32(&mut pc, 0x00, 1); // GR0
    w32(&mut pc, 0x0c, hc);
    w32(&mut pc, 0x10, H_CHANNEL_GR);
    w32(&mut pc, 0x28, bufs.len() as u32);
    for (i, b) in bufs.iter().enumerate() {
        let e = 0x30 + i * 0x20;
        if b.init {
            w64(&mut pc, e, b.pa);
            w64(&mut pc, e + 0x10, b.size);
            w32(&mut pc, e + 0x18, 4); // VRAM, non in cache
        }
        w64(&mut pc, e + 8, b.va);
        pc[e + 0x1c..e + 0x1e].copy_from_slice(&b.id.to_le_bytes());
        pc[e + 0x1e] = b.init as u8;
        pc[e + 0x1f] = (b.id == 10) as u8; // PRIV_ACCESS_MAP non mappata
    }
    rpc.control(hc, H_SUBDEVICE, CTRL_GPU_PROMOTE_CTX, &pc).map_err(|e| format!("PROMOTE_CTX: {}", e))?;

    // 6. Oggetto di calcolo: GSP-RM crea il contesto golden alla prima allocazione.
    let t_obj = crate::arch::cpu::rdtsc();
    rpc.alloc(hc, H_CHANNEL_GR, H_COMPUTE, BLACKWELL_COMPUTE_B, &[]).map_err(|e| format!("oggetto di calcolo: {}", e))?;
    out.push(format!(
        "canale {} su GR (runlist {}), {} buffer promossi, oggetto BLACKWELL_COMPUTE_B creato in {} ms",
        CHID_GR,
        runlist,
        bufs.len(),
        crate::arch::cpu::elapsed_us(t_obj) / 1000
    ));
    rpc.control(hc, H_CHANNEL_GR, CTRL_GPFIFO_SCHEDULE, &[1, 0]).map_err(|e| format!("SCHEDULE: {}", e))?;
    let chram_before = if chram != 0 { rd(bar0, chram as u64 + 4 * CHID_GR as u64) } else { 0 };

    // 7. Pushbuffer: oggetto di calcolo sul sottocanale 1 (fisso per il calcolo sui canali di
    // GR: 3D 0, calcolo 1, I2M 2, 2D 3, copia 4; sul sottocanale 0 GR dà "Class Mismatch",
    // XID 13), poi semaforo dell'host con attesa del motore inattivo (RELEASE_WFI): lo
    // scrive solo se GR ha eseguito tutto.
    let cmds = [
        mhdr(0x000, 1) | (SUBCH_COMPUTE << 13),
        BLACKWELL_COMPUTE_B,
        mhdr(0x05c, 4),
        VA_SEM as u32,
        (VA_SEM >> 32) as u32,
        0xc0de,
        0,
        mhdr(0x06c, 1),
        1 | (1 << 20),
    ];
    for (i, c) in cmds.iter().enumerate() {
        pb.w32(i * 4, *c);
    }
    gpfifo.w32(0, VA_PB as u32 & !3);
    gpfifo.w32(4, ((VA_PB >> 32) as u32 & 0xff) | ((cmds.len() as u32) << 10));
    crate::arch::cpu::wbinvd();
    userd.w32(0x8c, 1);
    crate::arch::cpu::clflush_range(userd.pa, 0x200);
    let snap = |bar0: u64| -> Vec<u32> {
        MMU_SNAP.iter().flat_map(|&(a, b)| (a..b).step_by(4).map(move |o| rd(bar0, o))).collect()
    };
    let before = snap(bar0);
    let t0 = crate::arch::cpu::rdtsc();
    wr(bar0, NV_VF_DOORBELL, (runlist << 16) | (1 << 30) | CHID_GR);
    let mut events: Vec<String> = Vec::new();
    let done = loop {
        crate::arch::cpu::clflush_range(sem.pa, 64);
        if sem.r32(0) == 0xc0de {
            break true;
        }
        if crate::arch::cpu::elapsed_us(t0) > 3_000_000 {
            break false;
        }
        match rpc.recv() {
            Some(Ok(m)) => {
                if let Some(e) = rpc.event(&m)? {
                    events.push(e);
                }
            }
            Some(Err(e)) => events.push(e),
            None => crate::arch::cpu::delay_us(20),
        }
    };
    let us = crate::arch::cpu::elapsed_us(t0);
    let chram_after = if chram != 0 { rd(bar0, chram as u64 + 4 * CHID_GR as u64) } else { 0 };
    if !done {
        let after = snap(bar0);
        let offs: Vec<u64> = MMU_SNAP.iter().flat_map(|&(a, b)| (a..b).step_by(4)).collect();
        let changed: Vec<String> = offs
            .iter()
            .zip(before.iter().zip(after.iter()))
            .filter(|(_, (x, y))| x != y)
            .take(40)
            .map(|(o, (x, y))| format!("{:#x}:{:#x}->{:#x}", o, x, y))
            .collect();
        return Err(format!(
            "{}; il semaforo non arriva entro 3 s: CHRAM {:#x} -> {:#x}, eventi [{}], registri MMU cambiati [{}]",
            out.join("; "),
            chram_before,
            chram_after,
            events.join(" | "),
            changed.join(" ")
        ));
    }
    out.push(format!(
        "SET_OBJECT eseguito dal motore di calcolo e semaforo dopo l'attesa di GR inattivo in {} us (CHRAM {:#x} -> {:#x}){}",
        us,
        chram_before,
        chram_after,
        if events.is_empty() { String::new() } else { format!(", eventi: {}", events.join(" ")) }
    ));

    // 8. Primo programma: kernel/src/gpu/nvidia/prova.comp compilato con NAK (SM 12.0).
    code.put(0, PROVA_CODE);
    let k = 0x1000u32;
    params.w64(0, VA_OUT);
    params.w32(8, k);
    let mut q = [0u32; 96];
    for (i, w) in q.iter_mut().enumerate() {
        *w = u32::from_le_bytes(PROVA_QMD[i * 4..i * 4 + 4].try_into().unwrap());
    }
    // Campi del QMD (posizioni date da nak_compila, kernel/src/gpu/nvidia/prova.txt):
    // indirizzo del programma >> 4 dal bit 1024, cbuf 0 >> 6 dal bit 1344, griglia X dal bit 1248.
    let pa4 = VA_CODE >> 4;
    q[32] = pa4 as u32;
    q[33] = (q[33] & !0xff) | ((pa4 >> 32) as u32 & 0xff);
    let cb6 = VA_PARAMS >> 6;
    q[42] = cb6 as u32;
    q[43] = (q[43] & !0x7ffff) | ((cb6 >> 32) as u32 & 0x7ffff);
    q[39] = PROVA_GROUPS;
    for (i, w) in q.iter().enumerate() {
        qmd.w32(i * 4, *w);
    }
    let cmds2 = [
        mhdr(0x000, 1) | (SUBCH_COMPUTE << 13),
        BLACKWELL_COMPUTE_B,
        // Finestre della memoria condivisa (a 4 GiB da Hopper) e locale, come NVK.
        mhdr(0x2a0, 2) | (SUBCH_COMPUTE << 13),
        1,
        0,
        mhdr(0x7b0, 2) | (SUBCH_COMPUTE << 13),
        0,
        0xff00_0000,
        // Lancio: indirizzo del QMD >> 8, poi INVALIDATE_COPY_SCHEDULE.
        mhdr(0x2b4, 1) | (SUBCH_COMPUTE << 13),
        (VA_QMD >> 8) as u32,
        mhdr(0x2c0, 1) | (SUBCH_COMPUTE << 13),
        3,
        mhdr(0x05c, 4),
        (VA_SEM + 0x40) as u32,
        ((VA_SEM + 0x40) >> 32) as u32,
        0xbeef,
        0,
        mhdr(0x06c, 1),
        1 | (1 << 20),
    ];
    for (i, c) in cmds2.iter().enumerate() {
        pb.w32(0x400 + i * 4, *c);
    }
    gpfifo.w32(8, (VA_PB + 0x400) as u32 & !3);
    gpfifo.w32(12, (((VA_PB + 0x400) >> 32) as u32 & 0xff) | ((cmds2.len() as u32) << 10));
    crate::arch::cpu::wbinvd();
    userd.w32(0x8c, 2);
    crate::arch::cpu::clflush_range(userd.pa, 0x200);
    let t1 = crate::arch::cpu::rdtsc();
    wr(bar0, NV_VF_DOORBELL, (runlist << 16) | (1 << 30) | CHID_GR);
    let done2 = loop {
        crate::arch::cpu::clflush_range(sem.pa, 0x80);
        if sem.r32(0x40) == 0xbeef {
            break true;
        }
        if crate::arch::cpu::elapsed_us(t1) > 3_000_000 {
            break false;
        }
        match rpc.recv() {
            Some(Ok(m)) => {
                if let Some(e) = rpc.event(&m)? {
                    events.push(e);
                }
            }
            Some(Err(e)) => events.push(e),
            None => crate::arch::cpu::delay_us(20),
        }
    };
    let us2 = crate::arch::cpu::elapsed_us(t1);
    crate::arch::cpu::clflush_range(outb.pa, outb.len);
    let n = PROVA_GROUPS as usize * 64;
    let wrong = (0..n).filter(|&i| outb.r32(i * 4) != (i as u32) * 3 + k).count();
    let sample: Vec<String> = (0..4).map(|i| format!("{:#x}", outb.r32(i * 4))).collect();
    let msg = format!(
        "programma prova ({} byte di SASS, {} blocchi da 64 thread): {}, {} valori su {} giusti in {} us (primi: {}){}",
        PROVA_CODE.len(),
        PROVA_GROUPS,
        if done2 { "semaforo arrivato" } else { "semaforo NON arrivato" },
        n - wrong,
        n,
        us2,
        sample.join(" "),
        if events.is_empty() { String::new() } else { format!(", eventi: {}", events.join(" | ")) }
    );
    if !done2 || wrong != 0 {
        return Err(format!("{}; {}", out.join("; "), msg));
    }
    out.push(msg);
    Ok(out.join("; "))
}

/// Primo programma per la GPU NVIDIA (compilato con tools/nak-compila.sh).
static PROVA_CODE: &[u8] = include_bytes!("gpu/nvidia/prova.bin");
static PROVA_QMD: &[u8; 384] = include_bytes!("gpu/nvidia/prova.qmd");
const PROVA_GROUPS: u32 = 64;
const VA_CODE: u64 = VA_BASE + 0x4000;
const VA_PARAMS: u64 = VA_BASE + 0x5000;
const VA_QMD: u64 = VA_BASE + 0x6000;
const VA_OUT: u64 = VA_BASE + 0x10_0000;
