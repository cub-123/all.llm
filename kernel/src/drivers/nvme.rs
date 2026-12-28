//! Driver NVMe minimo, a polling (dopo ExitBootServices).
//!
//! Una coda di amministrazione e una coda di I/O, senza interrupt. I trasferimenti
//! piccoli (tabella delle partizioni, kernel aggiornati) passano da un buffer DMA
//! da 128 KiB; quelli grandi (modelli) vanno direttamente da/verso la memoria
//! fisica con più comandi in volo (`read_phys`/`write_phys`).

use super::mmio::{Mmio, wait_until};
use crate::pci::{Pci, PciDevice};
use alloc::format;
use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

const CAP: u32 = 0x00;
const CC: u32 = 0x14;
const CSTS: u32 = 0x1c;
const AQA: u32 = 0x24;
const ASQ: u32 = 0x28;
const ACQ: u32 = 0x30;

const QSIZE: u16 = 64;
const BOUNCE: usize = 128 * 1024;
/// Comandi in volo nei trasferimenti diretti (una pagina di PRP per comando).
const INFLIGHT: usize = 32;
/// Massimo di un comando diretto: una pagina di PRP descrive 512 pagine.
const DIRECT_MAX: usize = 2 << 20;

/// Trasferimento diretto: `bytes` byte dal blocco `lba` alla memoria fisica `phys`
/// (o viceversa). `phys` deve essere allineato a 4 byte; `bytes` multiplo del blocco.
#[derive(Clone, Copy, Debug)]
pub struct Io {
    pub lba: u64,
    pub phys: u64,
    pub bytes: usize,
}

const OPC_FLUSH: u8 = 0x00;
const OPC_WRITE: u8 = 0x01;
const OPC_READ: u8 = 0x02;
const ADM_CREATE_SQ: u8 = 0x01;
const ADM_CREATE_CQ: u8 = 0x05;
const ADM_IDENTIFY: u8 = 0x06;

struct Queue {
    size: u16,
    sq: *mut [u32; 16],
    cq: *mut [u32; 4],
    tail: u16,
    head: u16,
    phase: u32,
    sq_db: u32,
    cq_db: u32,
}

pub struct Nvme {
    regs: Mmio,
    timeout_us: u64,
    admin: Queue,
    io: Queue,
    cid: u16,
    bounce: u64,
    prp_list: *mut u64,
    /// Pagine di PRP dei trasferimenti diretti (INFLIGHT pagine contigue).
    prp_direct: u64,
    max_transfer: usize,
    /// Massimo di un comando diretto (MDTS del controller, al massimo DIRECT_MAX).
    max_direct: usize,
    pub lba_size: u64,
    pub blocks: u64,
    pub model: String,
    pub pci: String,
    /// Un comando è scaduto: il controller è stato spento (si fermano i trasferimenti in
    /// corso) e non si usa più fino al riavvio.
    dead: bool,
}

unsafe impl Send for Nvme {}

fn dma_alloc(bytes: usize) -> Result<u64, String> {
    let p = crate::phys::alloc(bytes as u64, 4096, None).ok_or("memoria DMA esaurita")?;
    unsafe { core::ptr::write_bytes(p as *mut u8, 0, bytes) };
    Ok(p)
}

/// Spegne il controller (dopo l'uscita dal firmware le sue code stanno in
/// memoria che verrà riutilizzata).
pub fn disable(dev: &PciDevice) {
    let Some(base) = dev.first_mem_bar() else { return };
    let r = Mmio(base);
    if r.r32(CSTS) == 0xffff_ffff {
        return;
    }
    let cc = r.r32(CC);
    if cc & 1 != 0 {
        r.w32(CC, cc & !1);
        wait_until(2_000_000, || r.r32(CSTS) & 1 == 0);
    }
}

impl Nvme {
    pub fn new(pci: &Pci, dev: &PciDevice) -> Result<Nvme, String> {
        let base = dev.first_mem_bar().ok_or("nessun BAR di memoria")?;
        pci.enable_dma(dev);
        let r = Mmio(base);
        let cap = r.r32(CAP) as u64 | ((r.r32(CAP + 4) as u64) << 32);
        if cap == u64::MAX {
            return Err(String::from("il controller non risponde"));
        }
        // MQES conta da zero: 0xffff vuol dire 65 536 posti (in 16 bit il +1 tornava a 0 e la
        // coda risultava lunga zero: divisione per zero al primo comando). Almeno 2 posti.
        let mqes = (cap & 0xffff) as u32 + 1;
        let qsize = (QSIZE as u32).min(mqes).max(2) as u16;
        let dstrd = ((cap >> 32) & 0xf) as u32;
        let timeout_us = (((cap >> 24) & 0xff).max(1)) * 500_000;
        let stride = 4u32 << dstrd;

        // Spegnimento e configurazione delle code di amministrazione.
        if r.r32(CC) & 1 != 0 {
            r.w32(CC, r.r32(CC) & !1);
        }
        if !wait_until(timeout_us, || r.r32(CSTS) & 1 == 0) {
            return Err(String::from("il controller non si spegne"));
        }
        let mk_queue = |qid: u32| -> Result<Queue, String> {
            Ok(Queue {
                size: qsize,
                sq: dma_alloc(4096)? as *mut [u32; 16],
                cq: dma_alloc(4096)? as *mut [u32; 4],
                tail: 0,
                head: 0,
                phase: 1,
                sq_db: 0x1000 + (2 * qid) * stride,
                cq_db: 0x1000 + (2 * qid + 1) * stride,
            })
        };
        let admin = mk_queue(0)?;
        let io = mk_queue(1)?;
        r.w32(AQA, ((qsize as u32 - 1) << 16) | (qsize as u32 - 1));
        r.w32(ASQ, admin.sq as u64 as u32);
        r.w32(ASQ + 4, (admin.sq as u64 >> 32) as u32);
        r.w32(ACQ, admin.cq as u64 as u32);
        r.w32(ACQ + 4, (admin.cq as u64 >> 32) as u32);
        // Code da 64 e 16 byte (IOSQES=6, IOCQES=4), pagine da 4 KiB, comandi NVM.
        r.w32(CC, (6 << 16) | (4 << 20) | 1);
        if !wait_until(timeout_us, || r.r32(CSTS) & 3 != 0) || r.r32(CSTS) & 2 != 0 {
            return Err(format!("il controller non si accende (CSTS {:#x})", r.r32(CSTS)));
        }
        let bounce = dma_alloc(BOUNCE)?;
        let prp_list = dma_alloc(4096)? as *mut u64;
        let prp_direct = dma_alloc(4096 * INFLIGHT)?;
        let mut n = Nvme {
            regs: r,
            timeout_us: timeout_us.max(5_000_000),
            admin,
            io,
            cid: 0,
            bounce,
            prp_list,
            prp_direct,
            max_transfer: BOUNCE,
            max_direct: DIRECT_MAX,
            lba_size: 512,
            blocks: 0,
            model: String::new(),
            pci: format!("{:02x}:{:02x}.{}", dev.bus, dev.dev, dev.func),
            dead: false,
        };

        // Identificazione del controller (modello, massimo trasferimento).
        n.admin_cmd(ADM_IDENTIFY, 0, bounce, [1, 0, 0, 0, 0, 0])?;
        let id = unsafe { core::slice::from_raw_parts(bounce as *const u8, 4096) };
        n.model = String::from_utf8_lossy(&id[24..64]).trim().into();
        let mdts = id[77];
        if mdts != 0 {
            let mpsmin = 4096usize << ((cap >> 48) & 0xf);
            n.max_transfer = n.max_transfer.min(mpsmin << mdts);
            n.max_direct = n.max_direct.min(mpsmin << mdts);
        }
        // Namespace 1: dimensione e blocco.
        n.admin_cmd(ADM_IDENTIFY, 1, bounce, [0, 0, 0, 0, 0, 0])?;
        let ns = unsafe { core::slice::from_raw_parts(bounce as *const u8, 4096) };
        n.blocks = u64::from_le_bytes(ns[0..8].try_into().unwrap());
        let flbas = (ns[26] & 0xf) as usize;
        let lbaf = u32::from_le_bytes(ns[128 + 4 * flbas..132 + 4 * flbas].try_into().unwrap());
        n.lba_size = 1u64 << ((lbaf >> 16) & 0xff);
        if n.blocks == 0 || !(512..=4096).contains(&n.lba_size) {
            return Err(format!("namespace 1 non utilizzabile ({} blocchi da {} byte)", n.blocks, n.lba_size));
        }
        // Coda di I/O 1 (fisicamente contigua, senza interrupt).
        let (cq, sq) = (n.io.cq as u64, n.io.sq as u64);
        n.admin_cmd(ADM_CREATE_CQ, 0, cq, [((qsize as u32 - 1) << 16) | 1, 1, 0, 0, 0, 0])?;
        n.admin_cmd(ADM_CREATE_SQ, 0, sq, [((qsize as u32 - 1) << 16) | 1, (1 << 16) | 1, 0, 0, 0, 0])?;
        Ok(n)
    }

    /// Comando senza risposta: il controller si spegne (CC.EN = 0 annulla tutti i comandi e i
    /// loro trasferimenti, che altrimenti scriverebbero in memoria già restituita da chi ha
    /// avuto l'errore) e non si usa più: le risposte arrivate dopo sarebbero prese per quelle
    /// dei comandi successivi.
    fn give_up(&mut self, opc: u8) -> String {
        self.dead = true;
        let regs = self.regs;
        regs.w32(CC, regs.r32(CC) & !1);
        let _ = wait_until(self.timeout_us, || regs.r32(CSTS) & 1 == 0);
        format!("comando {:#04x} senza risposta: disco NVMe fermato fino al riavvio", opc)
    }

    fn submit(&mut self, admin: bool, opc: u8, nsid: u32, prp1: u64, prp2: u64, cdw: [u32; 6]) -> Result<u32, String> {
        if self.dead {
            return Err(String::from("disco NVMe fermato dopo un errore: serve un riavvio"));
        }
        self.cid = self.cid.wrapping_add(1);
        let cid = self.cid;
        let regs = self.regs;
        let timeout = self.timeout_us;
        let q = if admin { &mut self.admin } else { &mut self.io };
        let mut cmd = [0u32; 16];
        cmd[0] = opc as u32 | ((cid as u32) << 16);
        cmd[1] = nsid;
        cmd[6] = prp1 as u32;
        cmd[7] = (prp1 >> 32) as u32;
        cmd[8] = prp2 as u32;
        cmd[9] = (prp2 >> 32) as u32;
        cmd[10..16].copy_from_slice(&cdw);
        unsafe { write_volatile(q.sq.add(q.tail as usize), cmd) };
        q.tail = (q.tail + 1) % q.size;
        fence(Ordering::SeqCst);
        regs.w32(q.sq_db, q.tail as u32);
        let entry = unsafe { q.cq.add(q.head as usize) };
        let phase = q.phase;
        let done = wait_until(timeout, || unsafe { (read_volatile(&raw const (*entry)[3]) >> 16) & 1 == phase });
        if !done {
            return Err(self.give_up(opc));
        }
        fence(Ordering::Acquire);
        let e = unsafe { read_volatile(entry) };
        q.head = (q.head + 1) % q.size;
        if q.head == 0 {
            q.phase ^= 1;
        }
        regs.w32(q.cq_db, q.head as u32);
        let status = (e[3] >> 17) & 0x7fff;
        if status != 0 {
            return Err(format!("comando {:#04x} fallito (stato {:#x})", opc, status));
        }
        Ok(e[0])
    }

    fn admin_cmd(&mut self, opc: u8, nsid: u32, prp1: u64, cdw: [u32; 6]) -> Result<u32, String> {
        self.submit(true, opc, nsid, prp1, 0, cdw)
    }

    /// Un trasferimento dal/al buffer DMA (al massimo `max_transfer` byte).
    fn rw(&mut self, write: bool, lba: u64, bytes: usize) -> Result<(), String> {
        let pages = bytes.div_ceil(4096);
        let prp2 = match pages {
            0 | 1 => 0,
            2 => self.bounce + 4096,
            _ => {
                for i in 1..pages {
                    unsafe { write_volatile(self.prp_list.add(i - 1), self.bounce + (i as u64) * 4096) };
                }
                self.prp_list as u64
            }
        };
        let nlb = (bytes as u64 / self.lba_size) as u32 - 1;
        let opc = if write { OPC_WRITE } else { OPC_READ };
        self.submit(false, opc, 1, self.bounce, prp2, [lba as u32, (lba >> 32) as u32, nlb, 0, 0, 0]).map(|_| ())
    }

    fn check(&self, lba: u64, len: usize) -> Result<(), String> {
        if len as u64 % self.lba_size != 0 {
            return Err(format!("lunghezza {} non multipla del blocco", len));
        }
        if lba + len as u64 / self.lba_size > self.blocks {
            return Err(String::from("oltre la fine del disco"));
        }
        Ok(())
    }

    pub fn read(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), String> {
        self.check(lba, buf.len())?;
        let step = self.max_transfer;
        let mut off = 0;
        while off < buf.len() {
            let n = (buf.len() - off).min(step);
            self.rw(false, lba + off as u64 / self.lba_size, n)?;
            unsafe { core::ptr::copy_nonoverlapping(self.bounce as *const u8, buf[off..].as_mut_ptr(), n) };
            off += n;
        }
        Ok(())
    }

    pub fn write(&mut self, lba: u64, buf: &[u8]) -> Result<(), String> {
        self.check(lba, buf.len())?;
        let step = self.max_transfer;
        let mut off = 0;
        while off < buf.len() {
            let n = (buf.len() - off).min(step);
            unsafe { core::ptr::copy_nonoverlapping(buf[off..].as_ptr(), self.bounce as *mut u8, n) };
            self.rw(true, lba + off as u64 / self.lba_size, n)?;
            off += n;
        }
        Ok(())
    }

    /// Legge direttamente nella memoria fisica (più comandi in volo).
    pub fn read_phys(&mut self, ios: &[Io]) -> Result<(), String> {
        self.direct(false, ios)
    }

    /// Scrive direttamente dalla memoria fisica (più comandi in volo).
    pub fn write_phys(&mut self, ios: &[Io]) -> Result<(), String> {
        self.direct(true, ios)
    }

    fn direct(&mut self, write: bool, ios: &[Io]) -> Result<(), String> {
        if self.dead {
            return Err(String::from("disco NVMe fermato dopo un errore: serve un riavvio"));
        }
        let bs = self.lba_size as usize;
        // Comandi da al massimo `max_direct` byte (meno una pagina se l'indirizzo non è allineato).
        let mut cmds: alloc::vec::Vec<Io> = alloc::vec::Vec::new();
        for io in ios {
            if io.phys % 4 != 0 || io.bytes % bs != 0 {
                return Err(format!("trasferimento non allineato ({:#x}, {} byte)", io.phys, io.bytes));
            }
            self.check(io.lba, io.bytes)?;
            let step = if io.phys % 4096 == 0 { self.max_direct } else { self.max_direct - 4096 };
            let mut off = 0;
            while off < io.bytes {
                let n = (io.bytes - off).min(step);
                cmds.push(Io { lba: io.lba + (off / bs) as u64, phys: io.phys + off as u64, bytes: n });
                off += n;
            }
        }
        let opc = if write { OPC_WRITE } else { OPC_READ };
        let per = INFLIGHT.min(self.io.size as usize - 1);
        for group in cmds.chunks(per) {
            for (k, c) in group.iter().enumerate() {
                let first = 4096 - (c.phys % 4096) as usize;
                let pages = 1 + (c.bytes.saturating_sub(first)).div_ceil(4096);
                let base = c.phys & !4095;
                let prp2 = match pages {
                    1 => 0,
                    2 => base + 4096,
                    _ => {
                        let list = (self.prp_direct + (k as u64) * 4096) as *mut u64;
                        for i in 1..pages {
                            unsafe { write_volatile(list.add(i - 1), base + (i as u64) * 4096) };
                        }
                        list as u64
                    }
                };
                self.cid = self.cid.wrapping_add(1);
                let mut cmd = [0u32; 16];
                cmd[0] = opc as u32 | ((self.cid as u32) << 16);
                cmd[1] = 1;
                cmd[6] = c.phys as u32;
                cmd[7] = (c.phys >> 32) as u32;
                cmd[8] = prp2 as u32;
                cmd[9] = (prp2 >> 32) as u32;
                cmd[10] = c.lba as u32;
                cmd[11] = (c.lba >> 32) as u32;
                cmd[12] = (c.bytes / bs) as u32 - 1;
                let q = &mut self.io;
                unsafe { write_volatile(q.sq.add(q.tail as usize), cmd) };
                q.tail = (q.tail + 1) % q.size;
            }
            fence(Ordering::SeqCst);
            self.regs.w32(self.io.sq_db, self.io.tail as u32);
            // Le risposte arrivano nell'ordine in cui il controller finisce: basta contarle.
            let mut failed = None;
            for _ in 0..group.len() {
                let q = &mut self.io;
                let entry = unsafe { q.cq.add(q.head as usize) };
                let phase = q.phase;
                let done = wait_until(self.timeout_us, || unsafe { (read_volatile(&raw const (*entry)[3]) >> 16) & 1 == phase });
                if !done {
                    return Err(self.give_up(opc));
                }
                fence(Ordering::Acquire);
                let e = unsafe { read_volatile(entry) };
                q.head = (q.head + 1) % q.size;
                if q.head == 0 {
                    q.phase ^= 1;
                }
                self.regs.w32(q.cq_db, q.head as u32);
                let status = (e[3] >> 17) & 0x7fff;
                if status != 0 && failed.is_none() {
                    failed = Some(status);
                }
            }
            if let Some(st) = failed {
                return Err(format!("comando {:#04x} fallito (stato {:#x})", opc, st));
            }
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), String> {
        self.submit(false, OPC_FLUSH, 1, 0, 0, [0; 6]).map(|_| ())
    }
}
