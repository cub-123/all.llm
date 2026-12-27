//! Memoria della GPU NVIDIA: allocatore della VRAM, tabelle delle pagine (MMU ver3 da
//! Hopper, ver2 fino ad Ada) e invalidazione del TLB.
//!
//! Gli indirizzi virtuali della GPU sono fissi: base di una finestra + indirizzo fisico,
//! così non serve un allocatore di indirizzi virtuali (la stessa idea dell'apertura AGP
//! della GPU AMD). Tutto sta sotto 1 TiB, perché le voci del GPFIFO hanno 40 bit di
//! indirizzo:
//! - `VA_PRIV` + spostamento: buffer di contesto di GR (voci privilegiate, pagine da 4 KiB);
//! - `VA_TEST`: finestra libera per le prove di rimappatura;
//! - `VA_SYS` + indirizzo fisico: RAM di sistema, pagine da 4 KiB mappate quando servono;
//! - `VA_VRAM` + indirizzo fisico: tutta la VRAM utilizzabile, pagine da 2 MiB mappate una
//!   volta sola quando si prepara il canale di calcolo.
//!
//! Le tabelle stanno nella RAM di sistema (apertura coerente). Una voce cambiata dopo che
//! la GPU ha già lavorato va resa visibile invalidando il TLB: l'MMU tiene in cache anche
//! le righe delle tabelle già lette (prima dell'invalidazione: fault PTE, XID 31).

use super::*;
use alloc::collections::BTreeMap;

pub(super) const VA_PRIV: u64 = 0x10_0000_0000;
pub(super) const VA_TEST: u64 = 0x20_0000_0000;
pub(super) const VA_SYS: u64 = 0x40_0000_0000;
pub(super) const VA_VRAM: u64 = 0x80_0000_0000;
/// Ampiezza delle finestre `VA_SYS` e `VA_VRAM` (256 GiB).
pub(super) const WINDOW: u64 = 0x40_0000_0000;

// Voci ver3 (dev_mmu.h di GH100). Directory: apertura nei bit 2:1, PCF nei bit 5:3.
/// Directory nella RAM di sistema coerente (PCF VALID_UNCACHED_ATS_NOT_ALLOWED).
pub(super) const PDE_SYS: u64 = 0x1c;
/// Directory nella VRAM.
pub(super) const PDE_VID: u64 = 0x1a;
// Pagine: valida (bit 0), apertura 2:1, PCF 7:3, KIND 11:8 (6 = memoria generica).
/// RAM di sistema coerente, PCF REGULAR_RW_ATOMIC_UNCACHED_ACE.
pub(super) const PTE_SYS: u64 = 0x60d;
/// VRAM fuori dalla cache (prove del copy engine).
pub(super) const PTE_VID: u64 = 0x609;
/// VRAM in cache (PCF REGULAR_RW_ATOMIC_CACHED_ACE): la finestra `VA_VRAM`.
pub(super) const PTE_VID_CACHED: u64 = 0x601;
/// VRAM privilegiata (PRIVILEGE_RW / PRIVILEGE_RO, ATOMIC, CACHED, ACE): contesti di GR.
pub(super) const PTE_VID_PRIV_RW: u64 = 0x611;
pub(super) const PTE_VID_PRIV_RO: u64 = 0x631;

const MIB2: u64 = 2 << 20;

/// Voce di una tabella delle pagine per l'indirizzo fisico `pa` con i flag `flags` (una delle
/// costanti ver3 qui sopra). In ver3 l'indirizzo sta al suo posto (bit 51:12); in ver2 (MMU
/// di GP100-Ada, dev_mmu.h e nouveau vmmgp100.c) l'indirizzo >> 12 va dal bit 8 (cioè
/// `pa >> 4`), l'apertura nei bit 2:1 (directory: 1 VRAM, 2 RAM di sistema coerente; pagine:
/// 0 VRAM, 2 RAM coerente), VOL (niente cache) nel bit 3, PRIV nel 5, sola lettura nel 6,
/// KIND 0 (lineare).
pub(super) fn entry(pa: u64, flags: u64) -> u64 {
    if !super::ada() {
        return pa | flags;
    }
    let f = match flags {
        PDE_SYS => (2 << 1) | (1 << 3),
        PDE_VID => 1 << 1,
        PTE_SYS => 1 | (2 << 1) | (1 << 3),
        PTE_VID => 1 | (1 << 3),
        PTE_VID_CACHED => 1,
        PTE_VID_PRIV_RW => 1 | (1 << 5),
        PTE_VID_PRIV_RO => 1 | (1 << 5) | (1 << 6),
        other => other,
    };
    (pa >> 4) | f
}

/// Voci della radice delle tabelle (per SET_PAGE_DIRECTORY): PD4 di ver3 copre il bit 56
/// (2 voci), PD3 di ver2 i bit 48:47 (4 voci).
pub(super) fn root_entries() -> u32 {
    if super::ada() { 4 } else { 2 }
}

// ---------------------------------------------------------------------------
// Allocatore della VRAM
// ---------------------------------------------------------------------------

/// Granularità dell'allocatore della VRAM.
const VRAM_GRAN: u64 = 64 << 10;
/// I primi 256 MiB restano al firmware della scheda (VBIOS, immagine dello schermo).
const VRAM_FIRST: u64 = 256 << 20;

/// Blocchi liberi della VRAM, il primo abbastanza grande vince (first fit).
pub(super) struct VramAlloc {
    pub start: u64,
    pub end: u64,
    /// (inizio, lunghezza), ordinati per indirizzo e mai adiacenti.
    free: Vec<(u64, u64)>,
}

impl VramAlloc {
    pub fn new(start: u64, end: u64) -> VramAlloc {
        let start = start.max(VRAM_FIRST).next_multiple_of(MIB2);
        let end = (end & !(MIB2 - 1)).max(start);
        VramAlloc { start, end, free: alloc::vec![(start, end - start)] }
    }

    /// Un blocco di `len` byte allineato ad `align` (potenza di 2; minimo 64 KiB).
    pub fn alloc(&mut self, len: u64, align: u64) -> Result<u64, String> {
        let len = len.max(1).next_multiple_of(VRAM_GRAN);
        let align = align.max(VRAM_GRAN).next_power_of_two();
        for i in 0..self.free.len() {
            let (s, l) = self.free[i];
            let a = s.next_multiple_of(align);
            if a + len > s + l {
                continue;
            }
            let mut parts: Vec<(u64, u64)> = Vec::new();
            if a > s {
                parts.push((s, a - s));
            }
            if a + len < s + l {
                parts.push((a + len, s + l - a - len));
            }
            self.free.splice(i..i + 1, parts);
            return Ok(a);
        }
        Err(format!(
            "VRAM esaurita: chiesti {} KiB, blocco libero più grande {} MiB",
            len >> 10,
            self.largest() >> 20
        ))
    }

    /// Restituisce un blocco avuto da `alloc` (stessa lunghezza).
    pub fn free(&mut self, pa: u64, len: u64) {
        let len = len.max(1).next_multiple_of(VRAM_GRAN);
        let i = self.free.partition_point(|&(s, _)| s < pa);
        self.free.insert(i, (pa, len));
        if i + 1 < self.free.len() && pa + len == self.free[i + 1].0 {
            self.free[i].1 += self.free[i + 1].1;
            self.free.remove(i + 1);
        }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == pa {
            self.free[i - 1].1 += self.free[i].1;
            self.free.remove(i);
        }
    }

    pub fn free_total(&self) -> u64 {
        self.free.iter().map(|f| f.1).sum()
    }

    pub fn largest(&self) -> u64 {
        self.free.iter().map(|f| f.1).max().unwrap_or(0)
    }

    pub fn blocks(&self) -> usize {
        self.free.len()
    }
}

pub(super) static VRAM: Mutex<Option<VramAlloc>> = Mutex::new(None);
/// VRAM della scheda in byte, dalle informazioni statiche di GSP-RM (0 = non ancora nota).
pub(super) static VRAM_TOTAL: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Regione utilizzabile della VRAM, dalle informazioni statiche di GSP-RM (passo "info").
pub(super) fn init_vram(base: u64, end: u64) {
    let mut g = VRAM.lock();
    if g.is_none() {
        *g = Some(VramAlloc::new(base, end));
    }
}

pub(super) fn vram_alloc(len: u64, align: u64) -> Result<u64, String> {
    VRAM.lock().as_mut().ok_or("VRAM non ancora nota (prima il passo info)")?.alloc(len, align)
}

pub(super) fn vram_free(pa: u64, len: u64) {
    if let Some(v) = VRAM.lock().as_mut() {
        v.free(pa, len);
    }
}

/// Inizio e fine della regione gestita dall'allocatore.
pub(super) fn vram_range() -> Option<(u64, u64)> {
    VRAM.lock().as_ref().map(|v| (v.start, v.end))
}

// ---------------------------------------------------------------------------
// Tabelle delle pagine (MMU ver3: 6 livelli; ver2: 5 livelli)
// ---------------------------------------------------------------------------

/// Bit dell'indice per livello. ver3: PD4, PD3, PD2, PD1, PD0, tabella delle pagine da
/// 4 KiB; ver2: PD3, PD2, PD1, PD0, tabella (la radice copre i bit 48:47).
const SHIFT3: [u32; 6] = [56, 47, 38, 29, 21, 12];
const SHIFT2: [u32; 5] = [47, 38, 29, 21, 12];

fn shift(lvl: usize) -> u32 {
    if super::ada() { SHIFT2[lvl] } else { SHIFT3[lvl] }
}
fn lvl_pd0() -> usize {
    if super::ada() { 3 } else { 4 }
}
fn lvl_pt() -> usize {
    lvl_pd0() + 1
}

fn index(lvl: usize, va: u64) -> u64 {
    let mask = if lvl == 0 {
        if super::ada() { 0x3 } else { 0x1 }
    } else if lvl == lvl_pd0() {
        0xff
    } else {
        0x1ff
    };
    (va >> shift(lvl)) & mask
}

/// Scrive una voce nella RAM di sistema (indirizzo fisico = virtuale) e la riscrive in RAM.
fn put64(pa: u64, v: u64) {
    unsafe { core::ptr::write_volatile(pa as *mut u64, v) }
    crate::arch::cpu::clflush_range(pa, 8);
}

fn get64(pa: u64) -> u64 {
    unsafe { core::ptr::read_volatile(pa as *const u64) }
}

/// Spazio di indirizzi della GPU: radice (PD4) e tabelle create quando servono.
pub(super) struct Vmm {
    pub root: Buf,
    /// (livello, va >> bit dell'indice del livello superiore) → tabella.
    tables: BTreeMap<(usize, u64), Buf>,
    /// Voci cambiate dopo l'ultima invalidazione del TLB.
    pub dirty: bool,
    /// Invalidazioni fatte e durata dell'ultima (diagnosi).
    pub invalidations: u32,
    pub last_invalidate_us: u64,
}

// Registri NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE* (dev_vm.h di GB100; regione VF a
// BAR0 + 0xb80000, la stessa del campanello).
const NV_VF_MMU_INVALIDATE_PDB: u64 = 0xb8_30a0;
const NV_VF_MMU_INVALIDATE_UPPER_PDB: u64 = 0xb8_30a4;
const NV_VF_MMU_INVALIDATE: u64 = 0xb8_30b0;
const INVALIDATE_ALL_VA: u32 = 1 << 0;
const INVALIDATE_SYS_MEMBAR: u32 = 1 << 6;
const INVALIDATE_ACK_GLOBALLY: u32 = 1 << 7;
const INVALIDATE_TRIGGER: u32 = 1 << 31;

impl Vmm {
    pub fn new() -> Result<Vmm, String> {
        Ok(Vmm { root: Buf::new(PAGE)?, tables: BTreeMap::new(), dirty: false, invalidations: 0, last_invalidate_us: 0 })
    }

    /// Indirizzo fisico della tabella di livello `lvl` (dalla radice, 0, alla tabella delle
    /// pagine da 4 KiB) che copre `va`; se manca la crea e la collega al livello superiore.
    fn table(&mut self, lvl: usize, va: u64) -> Result<u64, String> {
        if lvl == 0 {
            return Ok(self.root.pa);
        }
        let key = (lvl, va >> shift(lvl - 1));
        if let Some(t) = self.tables.get(&key) {
            return Ok(t.pa);
        }
        let parent = self.table(lvl - 1, va)?;
        let t = Buf::new(PAGE)?;
        let pa = t.pa;
        let i = index(lvl - 1, va);
        if lvl == lvl_pt() {
            // PD0: voce doppia da 16 byte; la metà bassa è la tabella delle pagine grandi
            // (o una pagina da 2 MiB), la metà alta la tabella delle pagine da 4 KiB.
            let e = parent + i * 16;
            if get64(e) & 1 != 0 {
                return Err(format!("{:#x}: c'è già una pagina da 2 MiB", va));
            }
            put64(e + 8, entry(pa, PDE_SYS));
        } else {
            put64(parent + i * 8, entry(pa, PDE_SYS));
        }
        self.tables.insert(key, t);
        self.dirty = true;
        Ok(pa)
    }

    /// Pagine da 4 KiB: `va`, `pa` e `len` multipli di 4 KiB.
    pub fn map_4k(&mut self, va: u64, pa: u64, len: u64, flags: u64) -> Result<(), String> {
        if (va | pa | len) & (PAGE - 1) != 0 {
            return Err(format!("mappatura non allineata a 4 KiB: {:#x} -> {:#x} ({:#x} byte)", va, pa, len));
        }
        for p in 0..len / PAGE {
            let v = va + p * PAGE;
            let pt = self.table(lvl_pt(), v)?;
            put64(pt + index(lvl_pt(), v) * 8, entry(pa + p * PAGE, flags));
            // Anche se una pagina dopo fallisce, quelle già scritte vanno invalidate nel TLB.
            self.dirty = true;
        }
        Ok(())
    }

    /// Toglie pagine da 4 KiB (le tabelle restano).
    pub fn unmap_4k(&mut self, va: u64, len: u64) {
        for p in 0..len.div_ceil(PAGE) {
            let v = va + p * PAGE;
            if let Some(t) = self.tables.get(&(lvl_pt(), v >> shift(lvl_pd0()))) {
                put64(t.pa + index(lvl_pt(), v) * 8, 0);
            }
        }
        self.dirty = true;
    }

    /// Pagine da 2 MiB (voci PTE nella PD0): `va`, `pa` e `len` multipli di 2 MiB.
    pub fn map_2m(&mut self, va: u64, pa: u64, len: u64, flags: u64) -> Result<(), String> {
        if (va | pa | len) & (MIB2 - 1) != 0 {
            return Err(format!("mappatura non allineata a 2 MiB: {:#x} -> {:#x} ({:#x} byte)", va, pa, len));
        }
        for p in 0..len / MIB2 {
            let v = va + p * MIB2;
            if self.tables.contains_key(&(lvl_pt(), v >> shift(lvl_pd0()))) {
                return Err(format!("{:#x}: c'è già una tabella di pagine da 4 KiB", v));
            }
            let pd0 = self.table(lvl_pd0(), v)?;
            let e = pd0 + index(lvl_pd0(), v) * 16;
            put64(e + 8, 0);
            put64(e, entry(pa + p * MIB2, flags));
        }
        self.dirty = true;
        Ok(())
    }

    /// Memoria delle tabelle (radice compresa), in byte.
    pub fn table_bytes(&self) -> u64 {
        (self.tables.len() as u64 + 1) * PAGE
    }

    /// Invalida il TLB di questo spazio di indirizzi (tutti gli indirizzi, tutti i livelli
    /// delle tabelle), come kgmmuCommitTlbInvalidate_TU102 del driver NVIDIA (usato fino a
    /// Blackwell) e tu102_vmm_flush di nouveau. Restituisce i microsecondi impiegati.
    pub fn invalidate(&mut self, bar0: u64) -> Result<u64, String> {
        let t0 = crate::arch::cpu::rdtsc();
        let busy = |limit_us: u64| -> Result<(), String> {
            while rd(bar0, NV_VF_MMU_INVALIDATE) & INVALIDATE_TRIGGER != 0 {
                if crate::arch::cpu::elapsed_us(t0) > limit_us {
                    return Err(format!(
                        "invalidazione del TLB non finita in {} ms (registro {:#x})",
                        limit_us / 1000,
                        rd(bar0, NV_VF_MMU_INVALIDATE)
                    ));
                }
                core::hint::spin_loop();
            }
            Ok(())
        };
        // Un'invalidazione già in corso (anche di GSP-RM) va lasciata finire.
        busy(10_000)?;
        let pdb = self.root.pa;
        // PDB: indirizzo >> 12 nei bit 31:4, apertura nel bit 1 (1 = RAM di sistema).
        wr(bar0, NV_VF_MMU_INVALIDATE_PDB, ((((pdb >> 12) & 0x0fff_ffff) << 4) as u32) | 2);
        wr(bar0, NV_VF_MMU_INVALIDATE_UPPER_PDB, ((pdb >> 40) as u32) & 0xf_ffff);
        wr(
            bar0,
            NV_VF_MMU_INVALIDATE,
            INVALIDATE_ALL_VA | INVALIDATE_SYS_MEMBAR | INVALIDATE_ACK_GLOBALLY | INVALIDATE_TRIGGER,
        );
        busy(20_000)?;
        let us = crate::arch::cpu::elapsed_us(t0);
        self.dirty = false;
        self.invalidations += 1;
        self.last_invalidate_us = us;
        Ok(us)
    }
}

/// Prova dell'allocatore (solo CPU): blocchi allineati, riuso di un buco, unione dei liberi.
pub(super) fn alloc_selftest() -> Result<String, String> {
    let mut g = VRAM.lock();
    let v = g.as_mut().ok_or("VRAM non ancora nota (prima il passo info)")?;
    let (free0, blocks0) = (v.free_total(), v.blocks());
    let a = v.alloc(1 << 20, 0)?;
    let b = v.alloc(3 << 20, MIB2)?;
    let c = v.alloc(100, 0)?;
    if b & (MIB2 - 1) != 0 || a == b || c == b || a == c {
        return Err(format!("allocatore: blocchi sbagliati {:#x} {:#x} {:#x}", a, b, c));
    }
    // La stessa richiesta dopo la restituzione deve ridare lo stesso blocco (first fit).
    v.free(b, 3 << 20);
    let d = v.alloc(3 << 20, MIB2)?;
    if d != b {
        return Err(format!("allocatore: il buco di {:#x} non è stato riusato (nuovo blocco {:#x})", b, d));
    }
    for (pa, len) in [(a, 1 << 20), (c, 100), (d, 3 << 20)] {
        v.free(pa, len);
    }
    if v.free_total() != free0 || v.blocks() != blocks0 {
        return Err(format!(
            "allocatore: dopo la restituzione {} MiB liberi in {} blocchi (prima {} in {})",
            v.free_total() >> 20,
            v.blocks(),
            free0 >> 20,
            blocks0
        ));
    }
    Ok(format!(
        "allocatore della VRAM: {:#x}-{:#x}, {} MiB liberi in {} blocchi, prova di allocazione e restituzione superata",
        v.start,
        v.end,
        free0 >> 20,
        blocks0
    ))
}
