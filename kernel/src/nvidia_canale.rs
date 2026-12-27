//! Primo canale della GPU NVIDIA con GSP-RM: copy engine (passo "copia").
//!
//! all.llm fa la parte di Kernel RM (driver Linux in modalità client GSP): tiene
//! le tabelle delle pagine della GPU (formato MMU ver3, ver2 su Ada, in RAM di sistema),
//! l'instance block del canale (in VRAM, scritto con la finestra PRAMIN), USERD,
//! GPFIFO e pushbuffer; GSP-RM riceve gli indirizzi con le allocazioni RM
//! (VA space "esterno" + SET_PAGE_DIRECTORY, canale GPFIFO, oggetto copy engine)
//! e programma l'hardware privilegiato. Il lavoro parte con il campanello
//! (doorbell) della regione usermode.

use super::mem::{
    entry, root_entries, Vmm, PDE_SYS, PDE_VID, PTE_SYS, PTE_VID, PTE_VID_CACHED, PTE_VID_PRIV_RO, PTE_VID_PRIV_RW, VA_PRIV, VA_SYS,
    VA_TEST, VA_VRAM, WINDOW,
};
use super::*;

// Classi e controlli RM.
const FERMI_VASPACE_A: u32 = 0x90f1;
// Classi del canale, del copy engine e del calcolo: Blackwell (clca6f, clcab5, clcec0) o
// Ada (AMPERE_CHANNEL_GPFIFO_A clc56f, AMPERE_DMA_COPY_B clc7b5, ADA_COMPUTE_A clc9c0).
fn class_channel() -> u32 {
    if ada() { 0xc56f } else { 0xca6f }
}
fn class_copy() -> u32 {
    if ada() { 0xc7b5 } else { 0xcab5 }
}
pub(super) fn class_compute() -> u32 {
    if ada() { 0xc9c0 } else { 0xcec0 }
}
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
/// Finestra PRAMIN: NV_XAL_EP_BAR0_WINDOW da Hopper (indirizzo >> 16 nei bit 22:0),
/// NV_PBUS_BAR0_WINDOW fino ad Ada (bit 23:0, destinazione VRAM nei bit 25:24 = 0).
fn bar0_window() -> (u64, u32) {
    if ada() { (0x1700, 0xff_ffff) } else { (0x10_fd40, 0x7f_ffff) }
}
const NV_PRAMIN: u64 = 0x70_0000;
const NV_VF_DOORBELL: u64 = 0xbb_0090;
/// Maschera dei GRCE (dev_ce.h di GB202).
const NV_CE_GRCE_MASK: u64 = 0x10_40d8;

/// Blocchi di registri MMU fotografati prima e dopo il lavoro (diagnosi dei fault).
const MMU_SNAP: &[(u64, u64)] = &[(0x1f_a000, 0x1f_b000), (0x10_0c00, 0x10_1000)];


// Finestra di indirizzi virtuali della GPU usata dalla prova (una sola tabella da 4 KiB).
const VA_BASE: u64 = 0x2000_0000;
const VA_PB: u64 = VA_BASE;
const VA_GPFIFO: u64 = VA_BASE + 0x1000;
const VA_SEM: u64 = VA_BASE + 0x2000;
const VA_SRC: u64 = VA_BASE + 0x1_0000;
const VA_DST: u64 = VA_BASE + 0x2_0000;
const COPY_LEN: u32 = 0x1_0000;


static STARTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Intestazione di metodo "incrementing", sottocanale 0.
pub(super) fn mhdr(addr: u32, n: u32) -> u32 {
    0x2000_0000 | (n << 16) | (addr >> 2)
}

/// Scrive nella VRAM con la finestra PRAMIN (1 MiB a BAR0 + 0x700000).
fn pramin_write(bar0: u64, vram: u64, words: &[u32]) -> Result<(), String> {
    let (reg, mask) = bar0_window();
    let old = rd(bar0, reg);
    wr(bar0, reg, (old & !mask) | (vram >> 16) as u32);
    let base = NV_PRAMIN + (vram & 0xffff);
    for (i, w) in words.iter().enumerate() {
        wr(bar0, base + i as u64 * 4, *w);
    }
    let check = if words.is_empty() { 0 } else { rd(bar0, base) };
    wr(bar0, reg, old);
    if !words.is_empty() && check != words[0] {
        return Err(format!("PRAMIN: scritto {:#x}, riletto {:#x}", words[0], check));
    }
    Ok(())
}

/// Legge dalla VRAM con la finestra PRAMIN.
fn pramin_read(bar0: u64, vram: u64, n: usize) -> Vec<u32> {
    let (reg, mask) = bar0_window();
    let old = rd(bar0, reg);
    wr(bar0, reg, (old & !mask) | (vram >> 16) as u32);
    let base = NV_PRAMIN + (vram & 0xffff);
    let v = (0..n).map(|i| rd(bar0, base + i as u64 * 4)).collect();
    wr(bar0, reg, old);
    v
}

/// Parole diverse da zero di un blocco ("indice:valore"), per la diagnosi.
fn nonzero(words: &[u32]) -> String {
    let v: Vec<String> =
        words.iter().enumerate().filter(|(_, w)| **w != 0).map(|(i, w)| format!("{}:{:#x}", i, w)).collect();
    v.join(" ")
}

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
    /// Voce PDE/PTE verso questa memoria: apertura di sistema coerente o VRAM.
    fn pde(&self) -> u64 {
        entry(self.pa(), if self.vid() { PDE_VID } else { PDE_SYS })
    }
    fn pte(&self, page: u64) -> u64 {
        entry(self.pa() + page * PAGE, if self.vid() { PTE_VID } else { PTE_SYS })
    }
}

/// Descrittore di memoria nei parametri del canale (NV_MEMORY_DESC_PARAMS): indirizzo,
/// dimensione, spazio (1 RAM di sistema, 2 VRAM) e cache.
fn memdesc(b: &mut [u8], o: usize, base: u64, size: u64, space: u32, cache: u32) {
    b[o..o + 8].copy_from_slice(&base.to_le_bytes());
    b[o + 8..o + 16].copy_from_slice(&size.to_le_bytes());
    b[o + 16..o + 20].copy_from_slice(&space.to_le_bytes());
    b[o + 20..o + 24].copy_from_slice(&cache.to_le_bytes());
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
    // Su Ada il registro non c'è: bastano le capacità di GSP-RM.
    let grce = if ada() { 0 } else { rd(bar0, NV_CE_GRCE_MASK) & 0x3ff };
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
    let new_mem = |len: u64| -> Result<Mem, String> {
        if vram {
            let pa = mem::vram_alloc(len, PAGE)?;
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
    // ver2 (Ada): la radice è la PD3 (niente PD4).
    let root = if ada() { &pd3 } else { pd4.w64(0, pd3.pde()); &pd4 };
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
    let inst = mem::vram_alloc(PAGE, PAGE)?;
    pramin_write(bar0, inst, &[0x1234_5678])?;
    pramin_write(bar0, inst, &[0u32; 1024])?;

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
    spd[0..8].copy_from_slice(&root.pa().to_le_bytes());
    spd[8..12].copy_from_slice(&root_entries().to_le_bytes()); // voci della radice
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
    memdesc(&mut ch, 0x90, inst, 0x1000, 2, 1);
    if vram {
        memdesc(&mut ch, 0xa8, userd.pa(), 0x200, 2, 1);
    } else {
        memdesc(&mut ch, 0xa8, userd.pa(), 0x200, 1, 0);
    }
    memdesc(&mut ch, 0xc0, inst, 0x200, 2, 1);
    memdesc(&mut ch, 0xd8, mthd.pa, mthd.len, 1, 0);
    w32(&mut ch, 0xf4, 0x15); // privilegio ADMIN (come nouveau), niente notificatori
    w32(&mut ch, 0x128, 0xffff_ffff);
    crate::arch::cpu::wbinvd();
    rpc.alloc(hc, hd, H_CHANNEL, class_channel(), &ch).map_err(|e| format!("canale: {}", e))?;
    // Canale legato al copy engine, come kchannelBindToRunlist di Kernel RM in modalità client
    // GSP (e come nvidia-push e lo scrubber): senza, il PBDMA va in fault al primo lavoro.
    rpc.control(hc, H_CHANNEL, CTRL_GPFIFO_BIND, &(9 + ce).to_le_bytes()).map_err(|e| format!("BIND: {}", e))?;
    let mut cep = [0u8; 8];
    cep[0..4].copy_from_slice(&1u32.to_le_bytes());
    cep[4..8].copy_from_slice(&(9 + ce).to_le_bytes());
    rpc.alloc(hc, H_CHANNEL, H_COPY, class_copy(), &cep).map_err(|e| format!("oggetto copy engine: {}", e))?;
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
        class_copy(),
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
    let mut ours = (runlist << 16) | (1 << 30) | CHID;
    let token = match rpc.control(hc, H_CHANNEL, CTRL_GET_WORK_SUBMIT_TOKEN, &[0u8; 4]) {
        Ok(r) => le32(&r, 0) as u32,
        Err(e) => {
            out.push(format!("token del campanello non dato: {}", e));
            ours & !(1 << 30)
        }
    };
    out.push(format!("token del campanello {:#x} (nostro {:#x})", token, ours));
    // Su Ada (con GSP-RM) la forma di Turing senza il bit 30 (nouveau rm/ad10x.c,
    // tu102_chan_doorbell_handle); su Blackwell serve il bit 30. Il token di GSP-RM ha solo
    // il numero del canale.
    if ada() {
        ours &= !(1 << 30);
    }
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
        let inst = pramin_read(bar0, inst, 1024);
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
            "{}; il lavoro non finisce entro 3 s: {}; dopo 10 s: CHRAM {:#x}, eventi: [{}]; {}; indirizzi: radice {:#x} USERD {:#x} GPFIFO {:#x} PB {:#x} mthd {:#x}; instance block: {}",
            out.join("; "),
            state,
            if chram != 0 { rd(bar0, chram as u64 + 4 * CHID as u64) } else { 0 },
            events.join(" | "),
            mmu_fault(bar0),
            root.pa(),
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
// Canale di calcolo (motore GR, classe di calcolo del chip): passi "calcolo" e "memoria"
// ---------------------------------------------------------------------------
//
// Come nouveau (r535_gr_oneinit, r535_gr_promote_ctx): GSP-RM dice dimensioni e
// allineamenti dei buffer di contesto di GR; all.llm li alloca in VRAM, li mappa (come
// privilegiati) nelle sue tabelle e li "promuove" a GSP-RM con NV2080_CTRL_CMD_GPU_PROMOTE_CTX;
// la prima allocazione di un oggetto di GR fa creare a GSP-RM il contesto "golden".
//
// Il canale resta pronto dopo il passo "calcolo" (`GPU`): i lavori sono pezzi di pushbuffer
// in un anello nella RAM di sistema, ciascuno chiuso da un semaforo con un numero di
// sequenza che la GPU scrive dopo aver finito tutto (attesa di GR inattivo).

/// Sottocanale della classe di calcolo sui canali di GR.
const SUBCH_COMPUTE: u32 = 1;
const CTRL_GR_CONTEXT_BUFFERS_INFO: u32 = 0x2080_0a32;
const CTRL_GPU_PROMOTE_CTX: u32 = 0x2080_012b;
const H_VASPACE_GR: u32 = 0xcaf0_0013;
const H_CHANNEL_GR: u32 = 0xcaf0_0014;
const H_COMPUTE: u32 = 0xcaf0_0015;
const H_COPY_GR: u32 = 0xcaf0_0016;
const CHID_GR: u32 = 2;
/// NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X (quello che Kernel RM manda a GSP-RM per
/// NV2080_CTRL_CMD_PERF_BOOST) e NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE.
const CTRL_PERF_BOOST_SET_2X: u32 = 0x2080_0a9a;
const CTRL_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
const CTRL_PERF_GET_POWERSTATE: u32 = 0x2080_205a;
const CTRL_PERF_SET_POWERSTATE: u32 = 0x2080_205b;
/// Livello ausiliario di prestazioni (D-notifier del BIOS: D1 = P0 ... D5 = P4):
/// NV2080_CTRL_CMD_INTERNAL_PERF_GET_AUX_POWER_STATE e NV2080_CTRL_CMD_PERF_SET_AUX_POWER_STATE.
const CTRL_INTERNAL_GET_AUX_POWER_STATE: u32 = 0x2080_0a81;
const CTRL_PERF_SET_AUX_POWER_STATE: u32 = 0x2080_2092;
/// Sottocanale del copy engine sui canali di GR (come NVK, SUBC_NV90B5).
const SUBCH_COPY: u32 = 4;
/// Anello del pushbuffer e voci del GPFIFO del canale di calcolo.
const PB_SIZE: u64 = 256 << 10;
const GPFIFO_ENTRIES: u32 = 512;

// Metodi dell'host (clc86f.h) e della classe di calcolo (clcec0.h).
const M_SET_OBJECT: u32 = 0x000;
/// SEM_ADDR_LO, SEM_ADDR_HI, SEM_PAYLOAD_LO, SEM_PAYLOAD_HI.
const M_SEM_ADDR: u32 = 0x05c;
const M_SEM_EXECUTE: u32 = 0x06c;
/// SEM_EXECUTE: RELEASE dopo l'attesa del motore inattivo (RELEASE_WFI).
const SEM_RELEASE_WFI: u32 = 1 | (1 << 20);
const M_INVALIDATE_SHADER_CACHES: u32 = 0x21c;
/// INVALIDATE_SHADER_CACHES: istruzioni (bit 0), dati (4), costanti (12); FLUSH_DATA (2).
const INV_INSTR_DATA_CONST: u32 = 0x1011;
const INV_FLUSH_DATA: u32 = 0x14;
const M_INVALIDATE_SKED_CACHES: u32 = 0x298;
const M_SHARED_WINDOW: u32 = 0x2a0;
const M_SEND_PCAS_A: u32 = 0x2b4;
const M_SEND_SIGNALING_PCAS2_B: u32 = 0x2c0;
const M_LOCAL_WINDOW: u32 = 0x7b0;
// Metodi del copy engine (clcab5.h).
const CE_SEMAPHORE_A: u32 = 0x240;
const CE_LAUNCH_DMA: u32 = 0x300;
const CE_OFFSET_IN_UPPER: u32 = 0x400;
const CE_LINE_LENGTH_IN: u32 = 0x418;
const CE_SET_REMAP_CONST_A: u32 = 0x700;
const CE_SET_REMAP_COMPONENTS: u32 = 0x708;
// LAUNCH_DMA: trasferimento (1:0, 1 = in coda al precedente, 2 = dopo la sua fine),
// FLUSH_ENABLE (2), semaforo da una parola (4:3 = 1), sorgente e destinazione lineari
// (7, 8), REMAP (10), DISABLE_PLC (26).
const DMA_PIPELINED: u32 = 1;
const DMA_NON_PIPELINED: u32 = 2;
const DMA_FLUSH: u32 = 1 << 2;
const DMA_SEMAPHORE: u32 = 1 << 3;
const DMA_PITCH: u32 = (1 << 7) | (1 << 8);
const DMA_REMAP: u32 = 1 << 10;
const DMA_DISABLE_PLC: u32 = 1 << 26;
/// Pezzo massimo di una copia (LINE_LENGTH_IN ha 32 bit).
const COPY_CHUNK: u64 = 1 << 30;

static STARTED_GR: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Intestazione di metodo sul sottocanale di calcolo.
pub(super) fn cmhdr(addr: u32, n: u32) -> u32 {
    mhdr(addr, n) | (SUBCH_COMPUTE << 13)
}

/// Barriera fra lanci dipendenti nello stesso lavoro: INVALIDATE_SHADER_CACHES (che
/// aspetta la fine dei lanci precedenti, come in NVK) con i dati riscritti in memoria e la
/// cache dei dati invalidata, così il lancio successivo legge i risultati nuovi.
pub(super) fn barrier() -> [u32; 2] {
    [cmhdr(M_INVALIDATE_SHADER_CACHES, 1), INV_FLUSH_DATA]
}

/// Comandi che lanciano il programma descritto dal QMD a `qmd_va` (allineato a 256 byte).
pub(super) fn launch(qmd_va: u64) -> [u32; 4] {
    // SEND_PCAS_A = indirizzo del QMD >> 8, poi SEND_SIGNALING_PCAS2_B = INVALIDATE_COPY_SCHEDULE.
    [cmhdr(M_SEND_PCAS_A, 1), (qmd_va >> 8) as u32, cmhdr(M_SEND_SIGNALING_PCAS2_B, 1), 3]
}

/// Parola del QMD con la larghezza della griglia: [QMD V05 di Blackwell, QMD V03 di Ada]
/// (per chi la cambia direttamente in un QMD già scritto).
pub(super) const QMD_GRID_X: [usize; 2] = [39, 12];

/// QMD di un programma compilato con NAK, completato con l'indirizzo del codice, quello del
/// cbuf 0 (parametri) e la griglia. Posizioni dei campi date da nak_compila (file .txt dei
/// programmi). QMD V05 (Blackwell, 384 byte): indirizzo del programma >> 4 dal bit 1024,
/// griglia dai bit 1248/1280/1312, indirizzo del cbuf 0 >> 6 dal bit 1344. QMD V03 (Ada,
/// 256 byte, clc6c0qmd.h): griglia dai bit 384/416/448, cbuf 0 dal bit 1024 (17 bit alti),
/// programma dal bit 1536 (17 bit alti), indirizzi interi.
/// Lettura anticipata del codice all'avvio del lancio (campi PROGRAM_PREFETCH del QMD):
/// senza, ogni SM legge le istruzioni dalla L2 solo quando arriva a eseguirle. Passo
/// `prefetch-0`/`prefetch-1` per i confronti.
pub static PREFETCH: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// QMD di un lancio dal modello di NAK: griglia, cbuf 0, indirizzo del codice e, se
/// `code_len` > 0, lettura anticipata del codice (blocchi da 256 byte, al massimo 511).
pub(super) fn qmd(template: &[u8], code_va: u64, code_len: u64, cbuf_va: u64, grid: [u32; 3]) -> [u32; 96] {
    let mut q = [0u32; 96];
    for (i, w) in q.iter_mut().enumerate().take(template.len() / 4) {
        *w = u32::from_le_bytes(template[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let pf = if PREFETCH.load(core::sync::atomic::Ordering::Relaxed) { code_len.div_ceil(256).min(511) as u32 } else { 0 };
    let pf_addr = code_va >> 8;
    if template.len() == 256 {
        q[12] = grid[0];
        q[13] = (q[13] & !0xffff) | (grid[1] & 0xffff);
        q[14] = (q[14] & !0xffff) | (grid[2] & 0xffff);
        q[32] = cbuf_va as u32;
        q[33] = (q[33] & !0x1_ffff) | ((cbuf_va >> 32) as u32 & 0x1_ffff);
        q[48] = code_va as u32;
        q[49] = (q[49] & !0x1_ffff) | ((code_va >> 32) as u32 & 0x1_ffff);
        if pf > 0 {
            // QMD V03: PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED (bit 287:256), _UPPER_SHIFTED
            // (1640:1632), _SIZE (1649:1641), _TYPE (1651:1650) = PREFETCH_LAUNCH.
            q[8] = pf_addr as u32;
            q[51] = (q[51] & !0xf_ffff) | ((pf_addr >> 32) as u32 & 0x1ff) | (pf << 9);
        }
        return q;
    }
    let pa4 = code_va >> 4;
    q[32] = pa4 as u32;
    q[33] = (q[33] & !0xff) | ((pa4 >> 32) as u32 & 0xff);
    q[39] = grid[0];
    q[40] = (q[40] & !0xffff) | (grid[1] & 0xffff);
    q[41] = (q[41] & !0xffff) | (grid[2] & 0xffff);
    let cb6 = cbuf_va >> 6;
    q[42] = cb6 as u32;
    q[43] = (q[43] & !0x7ffff) | ((cb6 >> 32) as u32 & 0x7ffff);
    if pf > 0 {
        // QMD V05: PROGRAM_PREFETCH_SIZE (bit 1085:1077), _TYPE (1087:1086) =
        // PREFETCH_LAUNCH, _ADDR_LOWER_SHIFTED (1919:1888), _UPPER_SHIFTED (1936:1920).
        q[33] = (q[33] & !(0x7ff << 21)) | (pf << 21);
        q[59] = pf_addr as u32;
        q[60] = (q[60] & !0x1_ffff) | ((pf_addr >> 32) as u32 & 0x1_ffff);
    }
    q
}

/// Stato P attuale della GPU ("P0" = prestazioni massime).
pub(super) fn pstate(rpc: &mut Rpc) -> String {
    match rpc.control(H_CLIENT, H_SUBDEVICE, CTRL_PERF_GET_CURRENT_PSTATE, &[0u8; 4]) {
        Ok(c) => {
            let p = le32(&c, 0) as u32;
            if p == 0 { String::from("P?") } else { format!("P{}", p.trailing_zeros()) }
        }
        Err(e) => format!("P? ({})", e),
    }
}

/// Ultimo fault MMU registrato (registri leggibili dalla CPU: GB20x a 0x1fa54c, Ada nella
/// copia della funzione virtuale a 0xb83080, nouveau fault/tu102.c).
fn mmu_fault(bar0: u64) -> String {
    let (a_lo, a_hi, i_lo, i_hi, inf) = if ada() {
        (0xb8_3080, 0xb8_3084, 0xb8_3088, 0xb8_308c, 0xb8_3090)
    } else {
        (0x1f_a54c, 0x1f_a550, 0x1f_a554, 0x1f_a558, 0x1f_a55c)
    };
    let info = rd(bar0, inf);
    let addr = ((rd(bar0, a_hi) as u64) << 32) | rd(bar0, a_lo) as u64;
    let inst = ((rd(bar0, i_hi) as u64) << 32) | rd(bar0, i_lo) as u64;
    format!(
        "ultimo fault MMU: indirizzo {:#x}, instance {:#x}, tipo {}, client {:#x}, accesso {} (info {:#x})",
        addr,
        inst,
        info & 0x1f,
        (info >> 8) & 0x7f,
        (info >> 16) & 0xf,
        info
    )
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

/// Canale di calcolo pronto per i lavori.
pub(super) struct Gpu {
    bar0: u64,
    /// Valore da scrivere nel campanello per questo canale.
    doorbell: u32,
    chram: u32,
    pub vmm: Vmm,
    pb: Buf,
    gpfifo: Buf,
    sem: Buf,
    userd: Buf,
    _mthd: Buf,
    /// Prossima posizione libera nell'anello del pushbuffer.
    pb_pos: usize,
    /// Prossima voce del GPFIFO (GP_PUT).
    gp_put: u32,
    /// Ultimo lavoro mandato e ultimo visto finito.
    seq: u32,
    done: u32,
    /// VRAM dei buffer di contesto (resta occupata finché la GPU è accesa).
    pub ctx_vram: u64,
    /// Copy engine collegato al canale (sottocanale 4), o perché manca.
    pub ce: Result<u32, String>,
    /// Eventi di GSP-RM arrivati durante le attese.
    pub events: Vec<String>,
}

pub(super) static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

impl Gpu {
    /// Canale sulla runlist di GR, buffer di contesto, oggetto di calcolo e primo lavoro.
    fn new(rpc: &mut Rpc, out: &mut Vec<String>) -> Result<Gpu, String> {
        let bar0 = rpc.bar0;
        let (hic, his) = rpc.internal.ok_or("prima il passo info (handle interni e oggetti RM)")?;
        let (hc, hd) = (H_CLIENT, H_DEVICE);
        let (vstart, vend) = mem::vram_range().ok_or("VRAM non ancora nota (prima il passo info)")?;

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

        // 3. Memoria. Anello del pushbuffer, GPFIFO e semafori nella RAM di sistema (VA_SYS +
        // indirizzo fisico); buffer di contesto e instance block nella VRAM dall'allocatore;
        // tutta la VRAM utilizzabile a VA_VRAM + indirizzo fisico con pagine da 2 MiB.
        let mut vmm = Vmm::new()?;
        let pb = Buf::new(PB_SIZE)?;
        let gpfifo = Buf::new(GPFIFO_ENTRIES as u64 * 8)?;
        let sem = Buf::new(PAGE)?;
        let userd = Buf::new(PAGE)?;
        let mb_size = le32(&rpc.control(hic, his, CTRL_CE_GET_FAULT_METHOD_BUFFER_SIZE, &[0u8; 4])?, 0).max(0x1000);
        let mthd = Buf::new(mb_size)?;
        for b in [&pb, &gpfifo, &sem] {
            if b.pa + b.len > WINDOW {
                return Err(format!("buffer a {:#x} fuori dalla finestra della RAM di sistema", b.pa));
            }
            vmm.map_4k(VA_SYS + b.pa, b.pa, b.len, PTE_SYS)?;
        }
        let t_zero = crate::arch::cpu::rdtsc();
        let mut ctx_vram = 0;
        let mut next_va = VA_PRIV;
        for b in bufs.iter_mut() {
            let len = b.size.div_ceil(PAGE) * PAGE;
            b.pa = mem::vram_alloc(len, b.align.max(PAGE))?;
            ctx_vram += len;
            if b.init {
                let words = alloc::vec![0u32; (len / 4) as usize];
                Mem::Vid { bar0, pa: b.pa, len }.write_words(0, &words);
            }
            if b.id != 10 {
                next_va = next_va.next_multiple_of(b.align.max(PAGE));
                b.va = next_va;
                next_va += len;
                vmm.map_4k(b.va, b.pa, len, if b.ro { PTE_VID_PRIV_RO } else { PTE_VID_PRIV_RW })?;
            }
        }
        let zero_ms = crate::arch::cpu::elapsed_us(t_zero) / 1000;
        let inst = mem::vram_alloc(PAGE, PAGE)?;
        pramin_write(bar0, inst, &[0u32; 1024])?;
        vmm.map_2m(VA_VRAM + vstart, vstart, vend - vstart, PTE_VID_CACHED)?;
        out.push(format!(
            "VRAM per i contesti {} MiB (azzeramento {} ms); VRAM {:#x}-{:#x} ({} MiB) mappata a {:#x} con pagine da 2 MiB; tabelle delle pagine {} KiB",
            ctx_vram >> 20,
            zero_ms,
            vstart,
            vend,
            (vend - vstart) >> 20,
            VA_VRAM + vstart,
            vmm.table_bytes() >> 10
        ));
        crate::arch::cpu::wbinvd();

        // 4. VA space esterno, canale sulla runlist di GR, BIND.
        let mut vas = alloc::vec![0u8; 0x30];
        vas[4..8].copy_from_slice(&8u32.to_le_bytes());
        rpc.alloc(hc, hd, H_VASPACE_GR, FERMI_VASPACE_A, &vas).map_err(|e| format!("VA space: {}", e))?;
        let mut spd = [0u8; 0x20];
        spd[0..8].copy_from_slice(&vmm.root.pa.to_le_bytes());
        spd[8..12].copy_from_slice(&root_entries().to_le_bytes());
        spd[12..16].copy_from_slice(&0x9u32.to_le_bytes());
        spd[16..20].copy_from_slice(&H_VASPACE_GR.to_le_bytes());
        rpc.control(hc, hd, CTRL_DMA_SET_PAGE_DIRECTORY, &spd).map_err(|e| format!("SET_PAGE_DIRECTORY: {}", e))?;
        let mut ch = alloc::vec![0u8; 0x170];
        let w32 = |b: &mut Vec<u8>, o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let w64 = |b: &mut Vec<u8>, o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        w64(&mut ch, 0x08, VA_SYS + gpfifo.pa);
        w32(&mut ch, 0x10, GPFIFO_ENTRIES);
        w32(&mut ch, 0x14, 0x20 | ((CHID_GR & 7) << 8) | ((CHID_GR >> 3) << 12) | (1 << 21));
        w32(&mut ch, 0x1c, H_VASPACE_GR);
        w32(&mut ch, 0x80, 1); // NV2080_ENGINE_TYPE_GR0
        memdesc(&mut ch, 0x90, inst, 0x1000, 2, 1);
        memdesc(&mut ch, 0xa8, userd.pa, 0x200, 1, 0);
        memdesc(&mut ch, 0xc0, inst, 0x200, 2, 1);
        memdesc(&mut ch, 0xd8, mthd.pa, mthd.len, 1, 0);
        w32(&mut ch, 0xf4, 0x15);
        w32(&mut ch, 0x128, 0xffff_ffff);
        rpc.alloc(hc, hd, H_CHANNEL_GR, class_channel(), &ch).map_err(|e| format!("canale: {}", e))?;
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
        rpc.alloc(hc, H_CHANNEL_GR, H_COMPUTE, class_compute(), &[]).map_err(|e| format!("oggetto di calcolo: {}", e))?;
        out.push(format!(
            "canale {} su GR (runlist {}), {} buffer promossi, oggetto di calcolo {:#x} creato in {} ms",
            CHID_GR,
            runlist,
            bufs.len(),
            class_compute(),
            crate::arch::cpu::elapsed_us(t_obj) / 1000
        ));
        // Copy engine della grafica sulla stessa runlist di GR (GRCE): le copie stanno nello
        // stesso canale, sul sottocanale 4, senza bisogno di sincronizzare due canali.
        let ce = match engines.iter().find(|e| (9..29).contains(&e.rm_type) && e.runlist == runlist) {
            None => Err(format!(
                "nessun copy engine sulla runlist {} ({})",
                runlist,
                engines
                    .iter()
                    .filter(|e| (9..29).contains(&e.rm_type))
                    .map(|e| format!("CE{}@rl{}", e.rm_type - 9, e.runlist))
                    .collect::<Vec<_>>()
                    .join(" ")
            )),
            Some(e) => {
                let mut cep = [0u8; 8];
                cep[0..4].copy_from_slice(&1u32.to_le_bytes());
                cep[4..8].copy_from_slice(&e.rm_type.to_le_bytes());
                match rpc.alloc(hc, H_CHANNEL_GR, H_COPY_GR, class_copy(), &cep) {
                    Ok(()) => Ok(e.rm_type - 9),
                    Err(err) => Err(format!("oggetto copy engine CE{}: {}", e.rm_type - 9, err)),
                }
            }
        };
        out.push(match &ce {
            Ok(n) => format!("copy engine CE{} (GRCE) nel canale, sottocanale {}", n, SUBCH_COPY),
            Err(e) => format!("copy engine non disponibile: {}", e),
        });
        rpc.control(hc, H_CHANNEL_GR, CTRL_GPFIFO_SCHEDULE, &[1, 0]).map_err(|e| format!("SCHEDULE: {}", e))?;
        // Campanello: runlist e canale; su Blackwell anche il bit 30 (dev_vm.h di GB202), su
        // Ada no (nouveau rm/ad10x.c, tu102_chan_doorbell_handle).
        let doorbell = (runlist << 16) | if ada() { 0 } else { 1 << 30 } | CHID_GR;
        out.push(format!("campanello {:#x}", doorbell));

        let mut gpu = Gpu {
            bar0,
            doorbell,
            chram,
            vmm,
            pb,
            gpfifo,
            sem,
            userd,
            _mthd: mthd,
            pb_pos: 0,
            gp_put: 0,
            seq: 0,
            done: 0,
            ctx_vram,
            ce,
            events: Vec::new(),
        };

        // 7. Primo lavoro: oggetto di calcolo sul sottocanale 1 (fisso per il calcolo sui canali
        // di GR: 3D 0, calcolo 1, I2M 2, 2D 3, copia 4; sul sottocanale 0 GR dà "Class
        // Mismatch", XID 13) e finestre della memoria condivisa (a 4 GiB da Hopper) e locale,
        // come NVK. Prima del campanello si invalida il TLB (tabelle appena scritte).
        let chram_before = gpu.chram_state();
        // Memoria condivisa: a 4 GiB da Hopper, a 0xfe000000 prima (NVK).
        let shared = if ada() { [0, 0xfe00_0000] } else { [1, 0] };
        let mut first = alloc::vec![
            mhdr(M_SET_OBJECT, 1) | (SUBCH_COMPUTE << 13),
            class_compute(),
            cmhdr(M_SHARED_WINDOW, 2),
            shared[0],
            shared[1],
            cmhdr(M_LOCAL_WINDOW, 2),
            0,
            0xff00_0000,
        ];
        if gpu.ce.is_ok() {
            first.extend_from_slice(&[mhdr(M_SET_OBJECT, 1) | (SUBCH_COPY << 13), class_copy()]);
        }
        let seq = gpu.submit_raw(rpc, &first)?;
        let us = gpu.wait(rpc, seq, 3_000_000)?;
        out.push(format!(
            "SET_OBJECT e finestre di memoria eseguiti dal motore di calcolo in {} us (TLB invalidato prima in {} us; CHRAM {:#x} -> {:#x})",
            us,
            gpu.vmm.last_invalidate_us,
            chram_before,
            gpu.chram_state()
        ));
        // Prestazioni massime, come quando si apre un contesto CUDA: BOOST_TO_MAX (1:0 = 2) e
        // CUDA (bit 4), durata infinita. Senza, la GPU resta in P4.
        let before = pstate(rpc);
        // Alimentazione secondo GSP-RM (PERF_GET_POWERSTATE: 0 AC, 1 batteria): il driver
        // Linux gliela comunica dagli eventi ACPI; a batteria le prestazioni sono limitate.
        let power = match rpc.control(hc, H_SUBDEVICE, CTRL_PERF_GET_POWERSTATE, &[0u8; 4]) {
            Ok(c) => match le32(&c, 0) {
                0 => String::from("AC"),
                1 => String::from("batteria"),
                v => format!("{}", v),
            },
            Err(e) => format!("? ({})", e),
        };
        let set_ac = match rpc.control(hc, H_SUBDEVICE, CTRL_PERF_SET_POWERSTATE, &0u32.to_le_bytes()) {
            Ok(_) => String::from("impostata AC"),
            Err(e) => format!("SET_POWERSTATE: {}", e),
        };
        out.push(format!("alimentazione secondo GSP-RM: {} ({})", power, set_ac));
        // Livello ausiliario: sui portatili lo decide il BIOS con i D-notifier (ACPI), che
        // il driver Linux traduce in SET_AUX_POWER_STATE (D1 = P0 quando è alimentato).
        // Senza driver nessuno lo manda: si imposta P0 come per D1. Le protezioni termiche
        // restano al firmware della GPU.
        let aux = match rpc.control(hic, his, CTRL_INTERNAL_GET_AUX_POWER_STATE, &[0u8; 4]) {
            Ok(c) => format!("P{}", le32(&c, 0)),
            Err(e) => format!("? ({})", e),
        };
        let set_aux = match rpc.control(hc, H_SUBDEVICE, CTRL_PERF_SET_AUX_POWER_STATE, &0u32.to_le_bytes()) {
            Ok(_) => String::from("impostato P0"),
            Err(e) => format!("SET_AUX_POWER_STATE: {}", e),
        };
        let aux_after = match rpc.control(hic, his, CTRL_INTERNAL_GET_AUX_POWER_STATE, &[0u8; 4]) {
            Ok(c) => format!("P{}", le32(&c, 0)),
            Err(e) => format!("? ({})", e),
        };
        out.push(format!("livello ausiliario di prestazioni: {} ({}, ora {})", aux, set_aux, aux_after));
        let mut boost = [0u8; 8];
        boost[0] = 0x12;
        boost[4..8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        let res = rpc.control(hc, H_SUBDEVICE, CTRL_PERF_BOOST_SET_2X, &boost);
        crate::arch::cpu::delay_us(20_000);
        out.push(match res {
            Ok(_) => format!("prestazioni massime chieste a GSP-RM: {} -> {}", before, pstate(rpc)),
            Err(e) => format!("PERF_BOOST non riuscito ({}), stato {}", e, before),
        });
        // Sensori e limite di potenza del Dynamic Boost: alto solo quando la GPU lavora
        // (senza, la GPU del portatile resta in P4).
        super::potenza::init(rpc, out);
        Ok(gpu)
    }

    /// Indirizzo del BAR0 (registri della GPU).
    pub fn bar0(&self) -> u64 {
        self.bar0
    }

    fn chram_state(&self) -> u32 {
        if self.chram != 0 {
            rd(self.bar0, self.chram as u64 + 4 * CHID_GR as u64)
        } else {
            0
        }
    }

    /// Mappa un buffer della RAM di sistema a VA_SYS + indirizzo fisico.
    pub fn map_sys(&mut self, b: &Buf) -> Result<u64, String> {
        if b.pa + b.len > WINDOW {
            return Err(format!("buffer a {:#x} fuori dalla finestra della RAM di sistema", b.pa));
        }
        self.vmm.map_4k(VA_SYS + b.pa, b.pa, b.len, PTE_SYS)?;
        Ok(VA_SYS + b.pa)
    }

    /// Indirizzo virtuale di un blocco della VRAM avuto dall'allocatore.
    pub fn va_vram(&self, pa: u64) -> u64 {
        VA_VRAM + pa
    }

    /// Manda un lavoro: comandi con le cache degli shader invalidate prima (la CPU può aver
    /// cambiato codice, QMD e parametri) e i dati riscritti in memoria alla fine.
    pub fn submit(&mut self, rpc: &mut Rpc, cmds: &[u32]) -> Result<u32, String> {
        let mut w: Vec<u32> = Vec::with_capacity(cmds.len() + 6);
        w.extend_from_slice(&[cmhdr(M_INVALIDATE_SHADER_CACHES, 1), INV_INSTR_DATA_CONST, cmhdr(M_INVALIDATE_SKED_CACHES, 1), 0]);
        w.extend_from_slice(cmds);
        w.extend_from_slice(&[cmhdr(M_INVALIDATE_SHADER_CACHES, 1), INV_FLUSH_DATA]);
        self.submit_raw(rpc, &w)
    }

    /// Manda un lavoro così com'è, chiuso dal semaforo con il suo numero di sequenza.
    fn submit_raw(&mut self, rpc: &mut Rpc, cmds: &[u32]) -> Result<u32, String> {
        super::potenza::busy(rpc);
        let seq = self.seq.wrapping_add(1);
        let sva = VA_SYS + self.sem.pa;
        let tail = [mhdr(M_SEM_ADDR, 4), sva as u32, (sva >> 32) as u32, seq, 0, mhdr(M_SEM_EXECUTE, 1), SEM_RELEASE_WFI];
        let n = cmds.len() + tail.len();
        let bytes = n * 4;
        if bytes as u64 > PB_SIZE {
            return Err(format!("lavoro troppo grande: {} KiB di comandi (al massimo {})", bytes >> 10, PB_SIZE >> 10));
        }
        // Si riparte dall'inizio dell'anello solo con la GPU ferma; il GPFIFO non si riempie
        // mai perché i lavori in volo restano sotto il numero delle sue voci.
        if self.pb_pos + bytes > PB_SIZE as usize || self.seq.wrapping_sub(self.done) >= GPFIFO_ENTRIES - 8 {
            if self.seq != self.done {
                self.wait(rpc, self.seq, 3_000_000)?;
            }
            if self.pb_pos + bytes > PB_SIZE as usize {
                self.pb_pos = 0;
            }
        }
        if self.vmm.dirty {
            self.vmm.invalidate(self.bar0)?;
        }
        let base = self.pb_pos;
        for (i, w) in cmds.iter().chain(tail.iter()).enumerate() {
            self.pb.w32(base + i * 4, *w);
        }
        crate::arch::cpu::clflush_range(self.pb.pa + base as u64, bytes as u64);
        let va = VA_SYS + self.pb.pa + base as u64;
        let slot = self.gp_put as usize;
        self.gpfifo.w32(slot * 8, va as u32 & !3);
        self.gpfifo.w32(slot * 8 + 4, ((va >> 32) as u32 & 0xff) | ((n as u32) << 10));
        crate::arch::cpu::clflush_range(self.gpfifo.pa + slot as u64 * 8, 8);
        self.pb_pos = base + bytes;
        self.gp_put = (self.gp_put + 1) % GPFIFO_ENTRIES;
        self.userd.w32(0x8c, self.gp_put);
        crate::arch::cpu::clflush_range(self.userd.pa + 0x8c, 4);
        // Campanello: forma di dev_vm.h di GB202 (RUNLIST_ID 22:16 + RUNLIST_DOORBELL, bit 30).
        wr(self.bar0, NV_VF_DOORBELL, self.doorbell);
        self.seq = seq;
        Ok(seq)
    }

    /// Aspetta che il lavoro `seq` sia finito; restituisce i microsecondi di attesa.
    pub fn wait(&mut self, rpc: &mut Rpc, seq: u32, timeout_us: u64) -> Result<u64, String> {
        let t0 = crate::arch::cpu::rdtsc();
        loop {
            crate::arch::cpu::clflush_range(self.sem.pa, 64);
            let v = self.sem.r32(0);
            if v.wrapping_sub(seq) as i32 >= 0 {
                self.done = v;
                return Ok(crate::arch::cpu::elapsed_us(t0));
            }
            if crate::arch::cpu::elapsed_us(t0) > timeout_us {
                crate::arch::cpu::clflush_range(self.userd.pa, 0x100);
                return Err(format!(
                    "lavoro {} non finito entro {} ms: semaforo {}, GP_GET {} GP_PUT {}, CHRAM {:#x}, {}{}",
                    seq,
                    timeout_us / 1000,
                    v,
                    self.userd.r32(0x88),
                    self.gp_put,
                    self.chram_state(),
                    mmu_fault(self.bar0),
                    if self.events.is_empty() { String::new() } else { format!(", eventi: {}", self.events.join(" | ")) }
                ));
            }
            match rpc.recv() {
                Some(Ok(m)) => {
                    if let Some(e) = rpc.event(&m)? {
                        self.events.push(e);
                    }
                }
                Some(Err(e)) => self.events.push(e),
                None => crate::arch::cpu::delay_us(5),
            }
        }
    }

    /// Comandi del copy engine: copia di `len` byte da `src` a `dst` (indirizzi virtuali),
    /// a pezzi da 1 GiB; l'ultimo pezzo riscrive le cache e poi scrive `seq` nel semaforo
    /// del copy engine (`sem` + 0x40), da aspettare con `wait_copy`.
    /// Comandi del copy engine per più copie (sorgente, destinazione, byte) di seguito: il
    /// semaforo si scrive solo alla fine dell'ultima.
    fn copy_cmds(&self, regions: &[(u64, u64, u64)], seq: u32) -> Vec<u32> {
        let ce = |addr: u32, n: u32| mhdr(addr, n) | (SUBCH_COPY << 13);
        let sva = VA_SYS + self.sem.pa + 0x40;
        let mut c: Vec<u32> = alloc::vec![ce(CE_SEMAPHORE_A, 3), (sva >> 32) as u32, sva as u32, seq];
        let mut first = true;
        let last_r = regions.iter().rposition(|r| r.2 > 0);
        for (i, &(src, dst, len)) in regions.iter().enumerate() {
            let mut done = 0;
            while done < len {
                let n = (len - done).min(COPY_CHUNK);
                let (s, d) = (src + done, dst + done);
                let last = done + n == len && Some(i) == last_r;
                let flags = DMA_PITCH
                    | DMA_DISABLE_PLC
                    | if first { DMA_NON_PIPELINED } else { DMA_PIPELINED }
                    | if last { DMA_FLUSH | DMA_SEMAPHORE } else { 0 };
                c.extend_from_slice(&[ce(CE_OFFSET_IN_UPPER, 4), (s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32]);
                c.extend_from_slice(&[ce(CE_LINE_LENGTH_IN, 1), n as u32, ce(CE_LAUNCH_DMA, 1), flags]);
                done += n;
                first = false;
            }
        }
        c
    }

    /// Comandi del copy engine: riempie `len` byte (multiplo di 4) a `dst` con la parola
    /// `value` (REMAP con la costante A), poi scrive `seq` nel semaforo del copy engine.
    fn fill_cmds(&self, dst: u64, len: u64, value: u32, seq: u32) -> Vec<u32> {
        let ce = |addr: u32, n: u32| mhdr(addr, n) | (SUBCH_COPY << 13);
        let sva = VA_SYS + self.sem.pa + 0x40;
        // Componenti da 4 byte, una sola in uscita, presa dalla costante A.
        let mut c: Vec<u32> = alloc::vec![
            ce(CE_SEMAPHORE_A, 3),
            (sva >> 32) as u32,
            sva as u32,
            seq,
            ce(CE_SET_REMAP_CONST_A, 1),
            value,
            ce(CE_SET_REMAP_COMPONENTS, 1),
            4 | (3 << 16),
        ];
        let mut done = 0;
        while done < len {
            let n = (len - done).min(COPY_CHUNK);
            let d = dst + done;
            let last = done + n == len;
            let flags = DMA_PITCH
                | DMA_DISABLE_PLC
                | DMA_REMAP
                | if done == 0 { DMA_NON_PIPELINED } else { DMA_PIPELINED }
                | if last { DMA_FLUSH | DMA_SEMAPHORE } else { 0 };
            c.extend_from_slice(&[ce(CE_OFFSET_IN_UPPER + 8, 2), (d >> 32) as u32, d as u32]);
            c.extend_from_slice(&[ce(CE_LINE_LENGTH_IN, 1), (n / 4) as u32, ce(CE_LAUNCH_DMA, 1), flags]);
            done += n;
        }
        c
    }

    /// Copia (o riempimento) con il copy engine in un lavoro, e attesa della fine.
    /// Restituisce i microsecondi dal campanello alla fine.
    fn run_copy(&mut self, rpc: &mut Rpc, build: impl Fn(&Gpu, u32) -> Vec<u32>) -> Result<u64, String> {
        if let Err(e) = &self.ce {
            return Err(format!("copy engine non disponibile: {}", e));
        }
        // Il copy engine scrive nel suo semaforo il numero del lavoro che lo contiene.
        let seq = self.seq.wrapping_add(1);
        let cmds = build(self, seq);
        let t0 = crate::arch::cpu::rdtsc();
        let got = self.submit(rpc, &cmds)?;
        debug_assert_eq!(got, seq);
        self.wait(rpc, seq, 10_000_000)?;
        loop {
            crate::arch::cpu::clflush_range(self.sem.pa + 0x40, 4);
            let v = self.sem.r32(0x40);
            if v.wrapping_sub(seq) as i32 >= 0 {
                return Ok(crate::arch::cpu::elapsed_us(t0));
            }
            if crate::arch::cpu::elapsed_us(t0) > 10_000_000 {
                return Err(format!(
                    "copia del lavoro {} non finita entro 10 s: semaforo del copy engine {}, {}",
                    seq,
                    v,
                    mmu_fault(self.bar0)
                ));
            }
            crate::arch::cpu::delay_us(5);
        }
    }

    /// Copia `len` byte da `src` a `dst` (indirizzi virtuali della GPU) con il copy engine.
    pub fn copy(&mut self, rpc: &mut Rpc, src: u64, dst: u64, len: u64) -> Result<u64, String> {
        self.run_copy(rpc, |g, seq| g.copy_cmds(&[(src, dst, len)], seq))
    }

    /// Più copie (sorgente, destinazione, byte) in un solo lavoro del copy engine.
    pub fn copy_list(&mut self, rpc: &mut Rpc, regions: &[(u64, u64, u64)]) -> Result<u64, String> {
        if regions.iter().all(|r| r.2 == 0) {
            return Ok(0);
        }
        self.run_copy(rpc, |g, seq| g.copy_cmds(regions, seq))
    }

    /// Riempie `len` byte (multiplo di 4) a `dst` con la parola `value`.
    pub fn fill(&mut self, rpc: &mut Rpc, dst: u64, len: u64, value: u32) -> Result<u64, String> {
        self.run_copy(rpc, |g, seq| g.fill_cmds(dst, len, value, seq))
    }

    /// Manda un lavoro e ne aspetta la fine (al massimo 3 s).
    pub fn run(&mut self, rpc: &mut Rpc, cmds: &[u32]) -> Result<u64, String> {
        let seq = self.submit(rpc, cmds)?;
        self.wait(rpc, seq, 3_000_000)
    }
}

/// Primo programma per la GPU NVIDIA (compilato con tools/nak-compila.sh):
/// out[i] = i * 3 + k, in blocchi da 64 thread.
static PROVA_CODE: &[u8] = include_bytes!("gpu/nvidia/prova.bin");
static PROVA_QMD: &[u8] = include_bytes!("gpu/nvidia/prova.qmd");
static PROVA_CODE_SM89: &[u8] = include_bytes!("gpu/nvidia/sm89/prova.bin");
static PROVA_QMD_SM89: &[u8] = include_bytes!("gpu/nvidia/sm89/prova.qmd");

/// Programma di prova del chip (codice, QMD di riferimento).
fn prova_bins() -> (&'static [u8], &'static [u8]) {
    if ada() { (PROVA_CODE_SM89, PROVA_QMD_SM89) } else { (PROVA_CODE, PROVA_QMD) }
}
const PROVA_GROUPS: u32 = 64;
const PROVA_N: usize = PROVA_GROUPS as usize * 64;

/// Programma di prova con `slots` lanci preparabili (un QMD e un cbuf 0 per lancio).
struct Prova {
    code_va: u64,
    params: Buf,
    params_va: u64,
    qmds: Buf,
    qmds_va: u64,
    _code: Buf,
}

impl Prova {
    fn new(gpu: &mut Gpu, slots: usize) -> Result<Prova, String> {
        let code = Buf::new(PAGE)?;
        code.put(0, prova_bins().0);
        let params = Buf::new(slots as u64 * 256)?;
        let qmds = Buf::new(slots as u64 * 512)?;
        let code_va = gpu.map_sys(&code)?;
        let params_va = gpu.map_sys(&params)?;
        let qmds_va = gpu.map_sys(&qmds)?;
        Ok(Prova { code_va, params, params_va, qmds, qmds_va, _code: code })
    }

    /// Prepara il lancio `slot` (risultati a `out_va`) e ne restituisce i comandi.
    fn launch(&self, slot: usize, out_va: u64, k: u32) -> [u32; 4] {
        self.params.w64(slot * 256, out_va);
        self.params.w32(slot * 256 + 8, k);
        let q = qmd(prova_bins().1, self.code_va, 0, self.params_va + slot as u64 * 256, [PROVA_GROUPS, 1, 1]);
        for (i, w) in q.iter().enumerate() {
            self.qmds.w32(slot * 512 + i * 4, *w);
        }
        launch(self.qmds_va + slot as u64 * 512)
    }
}

/// Valori sbagliati nei risultati del programma di prova.
fn prova_wrong(words: &[u32], k: u32) -> usize {
    words.iter().enumerate().filter(|(i, w)| **w != (*i as u32).wrapping_mul(3).wrapping_add(k)).count()
}

fn sys_words(b: &Buf, n: usize) -> Vec<u32> {
    crate::arch::cpu::clflush_range(b.pa, n as u64 * 4);
    (0..n).map(|i| b.r32(i * 4)).collect()
}

/// Dopo lo scaricamento di GSP-RM: niente canale di calcolo e allocatore della VRAM da capo
/// (i modelli sulla GPU sono già stati tolti).
/// Il programma di prova del passo "calcolo" ha dato i valori giusti: il canale si può usare
/// per i modelli (un canale che ha fallito la prova resta solo per le indagini).
pub static CHANNEL_OK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub(super) fn forget() {
    CHANNEL_OK.store(false, core::sync::atomic::Ordering::SeqCst);
    *GPU.lock() = None;
    STARTED_GR.store(false, core::sync::atomic::Ordering::SeqCst);
    *mem::VRAM.lock() = None;
}

/// Passo "calcolo": canale di calcolo pronto e primo programma eseguito.
pub(super) fn compute_test() -> Result<String, String> {
    if GPU.lock().is_some() {
        return Ok(String::from("canale di calcolo già pronto"));
    }
    if STARTED_GR.swap(true, core::sync::atomic::Ordering::SeqCst) {
        return Err(String::from("canale di calcolo già preparato: per rifarlo serve un riavvio"));
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut out: Vec<String> = Vec::new();
    let mut gpu = match Gpu::new(rpc, &mut out) {
        Ok(gpu) => gpu,
        Err(e) => return Err(if out.is_empty() { e } else { format!("{}; {}", out.join("; "), e) }),
    };

    // Primo programma: kernel/src/gpu/nvidia/prova.comp compilato con NAK (SM 12.0).
    let res = (|| -> Result<String, String> {
        let p = Prova::new(&mut gpu, 1)?;
        let outb = Buf::new(PROVA_N as u64 * 4)?;
        let out_va = gpu.map_sys(&outb)?;
        let k = 0x1000u32;
        let us = gpu.run(rpc, &p.launch(0, out_va, k))?;
        let wrong = prova_wrong(&sys_words(&outb, PROVA_N), k);
        let msg = format!(
            "programma prova ({} byte di SASS, {} blocchi da 64 thread): {} valori su {} giusti in {} us",
            prova_bins().0.len(),
            PROVA_GROUPS,
            PROVA_N - wrong,
            PROVA_N,
            us
        );
        if wrong != 0 {
            return Err(msg);
        }
        Ok(msg)
    })();
    let events = core::mem::take(&mut gpu.events);
    *GPU.lock() = Some(gpu);
    CHANNEL_OK.store(res.is_ok(), core::sync::atomic::Ordering::SeqCst);
    let ev = if events.is_empty() { String::new() } else { format!("; eventi: {}", events.join(" | ")) };
    match res {
        Ok(m) => {
            out.push(m);
            Ok(format!("{}{}", out.join("; "), ev))
        }
        Err(e) => Err(format!("{}; {}{}", out.join("; "), e, ev)),
    }
}

/// Passo "memoria": allocatore della VRAM, programma che scrive nella VRAM, rimappatura con
/// invalidazione del TLB e molti lanci in un solo lavoro.
pub(super) fn memory_test() -> Result<String, String> {
    let mut out: Vec<String> = alloc::vec![mem::alloc_selftest()?];
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let bar0 = gpu.bar0;
    let res = (|| -> Result<(), String> {
        const LAUNCHES: usize = 100;
        let p = Prova::new(gpu, 3 + LAUNCHES)?;
        let len = PROVA_N as u64 * 4;

        // 1. Risultati nella VRAM (finestra VA_VRAM, pagine da 2 MiB), riletti con PRAMIN.
        let vout = mem::vram_alloc(len, 0)?;
        let k = 0x2000;
        let us = gpu.run(rpc, &p.launch(0, gpu.va_vram(vout), k))?;
        let wrong = prova_wrong(&Mem::Vid { bar0, pa: vout, len }.read_words(0, PROVA_N), k);
        mem::vram_free(vout, len);
        let msg = format!(
            "programma con i risultati nella VRAM ({:#x}, VA {:#x}): {} valori su {} giusti in {} us",
            vout,
            VA_VRAM + vout,
            PROVA_N - wrong,
            PROVA_N,
            us
        );
        if wrong != 0 {
            return Err(msg);
        }
        out.push(msg);

        // 2. Rimappatura: VA_TEST → A, lavoro; poi VA_TEST → B, invalidazione del TLB, lavoro.
        // Senza invalidazione la GPU userebbe ancora la traduzione verso A.
        let a = Buf::new(len)?;
        let b = Buf::new(len)?;
        let (ka, kb) = (0x3000, 0x4000);
        gpu.vmm.map_4k(VA_TEST, a.pa, len, PTE_SYS)?;
        gpu.run(rpc, &p.launch(1, VA_TEST, ka))?;
        let inv_before = gpu.vmm.invalidations;
        gpu.vmm.map_4k(VA_TEST, b.pa, len, PTE_SYS)?;
        gpu.run(rpc, &p.launch(2, VA_TEST, kb))?;
        let (wa, wb) = (sys_words(&a, PROVA_N), sys_words(&b, PROVA_N));
        let (bad_a, bad_b) = (prova_wrong(&wa, ka), prova_wrong(&wb, kb));
        if bad_a != 0 || bad_b != 0 || gpu.vmm.invalidations == inv_before {
            return Err(format!(
                "rimappatura di {:#x}: in A {} valori sbagliati{}, in B {} sbagliati (primi di B: {:#x} {:#x}); invalidazioni {} -> {}",
                VA_TEST,
                bad_a,
                if prova_wrong(&wa, kb) == 0 { " (la GPU ha scritto ancora in A: TLB non invalidato)" } else { "" },
                bad_b,
                wb[0],
                wb[1],
                inv_before,
                gpu.vmm.invalidations
            ));
        }
        let inv_us = gpu.vmm.last_invalidate_us;
        // Controllo: VA_TEST → C SENZA invalidare. La vecchia traduzione (verso B) è ancora
        // valida, quindi nessun fault: si vede solo dove scrive la GPU.
        let c = Buf::new(len)?;
        let kc = 0x4800;
        gpu.vmm.map_4k(VA_TEST, c.pa, len, PTE_SYS)?;
        gpu.vmm.dirty = false;
        gpu.run(rpc, &p.launch(1, VA_TEST, kc))?;
        let (in_b, in_c) = (
            PROVA_N - prova_wrong(&sys_words(&b, PROVA_N), kc),
            PROVA_N - prova_wrong(&sys_words(&c, PROVA_N), kc),
        );
        gpu.vmm.unmap_4k(VA_TEST, len);
        out.push(format!(
            "rimappatura di {:#x} da A a B con invalidazione del TLB in {} us: A intatto, B giusto; controllo senza invalidazione (B → C): {} valori scritti ancora in B, {} in C{}",
            VA_TEST,
            inv_us,
            in_b,
            in_c,
            if in_b == PROVA_N { " (il TLB tiene la vecchia traduzione: l'invalidazione serve e funziona)" } else { "" }
        ));

        // 3. Molti lanci in un solo lavoro, ciascuno con i risultati in un blocco diverso della VRAM.
        let vbig = mem::vram_alloc(len * LAUNCHES as u64, 0)?;
        let mut cmds: Vec<u32> = Vec::new();
        for i in 0..LAUNCHES {
            cmds.extend_from_slice(&p.launch(3 + i, gpu.va_vram(vbig + i as u64 * len), 0x5000 + i as u32));
        }
        let us = gpu.run(rpc, &cmds)?;
        let vm = Mem::Vid { bar0, pa: vbig, len: len * LAUNCHES as u64 };
        let bad: usize = (0..LAUNCHES)
            .map(|i| prova_wrong(&vm.read_words(i * len as usize, PROVA_N), 0x5000 + i as u32))
            .sum();
        mem::vram_free(vbig, len * LAUNCHES as u64);
        let msg = format!(
            "{} lanci in un solo lavoro in {} us ({} ns per lancio): {} valori su {} giusti",
            LAUNCHES,
            us,
            us * 1000 / LAUNCHES as u64,
            PROVA_N * LAUNCHES - bad,
            PROVA_N * LAUNCHES
        );
        if bad != 0 {
            return Err(msg);
        }
        out.push(msg);

        // 4. Copy engine: 256 MiB dalla RAM di sistema alla VRAM e ritorno, poi riempimento.
        if let Err(e) = &gpu.ce {
            return Err(format!("copy engine non disponibile: {}", e));
        }
        const BIG: u64 = 256 << 20;
        let src = Buf::new(BIG)?;
        let back = Buf::new(BIG)?;
        let pat = |i: u64| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa11_a11a_11a1_1a11;
        for i in 0..BIG / 8 {
            src.w64(i as usize * 8, pat(i));
        }
        let vbuf = mem::vram_alloc(BIG, 2 << 20)?;
        let (src_va, back_va, vva) = (gpu.map_sys(&src)?, gpu.map_sys(&back)?, gpu.va_vram(vbuf));
        let gbs = |us: u64| BIG as f64 / us.max(1) as f64 / 1000.0;
        let up = gpu.copy(rpc, src_va, vva, BIG)?;
        // Qualche parola rilette con PRAMIN: la VRAM giusta, all'indirizzo fisico giusto.
        let vm = Mem::Vid { bar0, pa: vbuf, len: BIG };
        let probes = [0u64, 4096, BIG / 2 + 8, BIG - 64];
        let vram_bad = probes
            .iter()
            .filter(|&&o| {
                let w = vm.read_words(o as usize, 2);
                ((w[1] as u64) << 32 | w[0] as u64) != pat(o / 8)
            })
            .count();
        let down = gpu.copy(rpc, vva, back_va, BIG)?;
        let differ = |flush: bool| -> u64 {
            if flush {
                crate::arch::cpu::clflush_range(back.pa, BIG);
            }
            (0..BIG / 8).filter(|&i| back.r64(i as usize * 8) != pat(i)).count() as u64
        };
        let mut bad = differ(false);
        let bad_noflush = bad;
        if bad != 0 {
            bad = differ(true);
        }
        let fill = gpu.fill(rpc, vva, BIG, 0xdead_beef)?;
        let fill_bad = probes.iter().filter(|&&o| vm.read_words(o as usize, 1)[0] != 0xdead_beef).count();
        gpu.vmm.unmap_4k(src_va, BIG);
        gpu.vmm.unmap_4k(back_va, BIG);
        mem::vram_free(vbuf, BIG);
        crate::phys::free(src.pa, src.len);
        crate::phys::free(back.pa, back.len);
        let msg = format!(
            "copy engine: 256 MiB RAM → VRAM in {} us ({:.1} GB/s), VRAM → RAM in {} us ({:.1} GB/s), parole diverse {}{}, controlli nella VRAM sbagliati {}; riempimento di 256 MiB in {} us ({:.1} GB/s), controlli sbagliati {}",
            up,
            gbs(up),
            down,
            gbs(down),
            bad,
            if bad_noflush != bad { format!(" ({} senza clflush)", bad_noflush) } else { String::new() },
            vram_bad,
            fill,
            gbs(fill),
            fill_bad
        );
        if bad != 0 || vram_bad != 0 || fill_bad != 0 {
            return Err(msg);
        }
        out.push(msg);
        Ok(())
    })();
    let (free, largest) = mem::VRAM.lock().as_ref().map(|v| (v.free_total(), v.largest())).unwrap_or((0, 0));
    out.push(format!(
        "VRAM libera {} MiB (blocco più grande {} MiB, contesti {} MiB); tabelle delle pagine {} KiB; {} invalidazioni del TLB",
        free >> 20,
        largest >> 20,
        gpu.ctx_vram >> 20,
        gpu.vmm.table_bytes() >> 10,
        gpu.vmm.invalidations
    ));
    if !gpu.events.is_empty() {
        out.push(format!("eventi: {}", core::mem::take(&mut gpu.events).join(" | ")));
    }
    match res {
        Ok(()) => Ok(out.join("; ")),
        Err(e) => Err(format!("{}; {}", out.join("; "), e)),
    }
}
