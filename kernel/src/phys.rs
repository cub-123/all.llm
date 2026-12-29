//! Memoria fisica libera dopo ExitBootServices, per blocchi grandi
//! (pesi dei modelli, buffer delle GPU, tabelle delle pagine).
//!
//! Con la mappatura identità, indirizzo fisico e virtuale coincidono: un
//! blocco contiguo in memoria fisica è contiguo anche per il programma.

use crate::efi::{self, MemoryDescriptor};
use alloc::vec::Vec;
use spin::Mutex;

#[derive(Clone, Copy, Debug)]
struct Range {
    start: u64,
    end: u64,
}

static FREE: Mutex<Vec<Range>> = Mutex::new(Vec::new());

/// Il primo MiB resta escluso: contiene il codice di avvio dei processori e
/// aree che firmware e dispositivi legacy si aspettano intatte.
const LOW_LIMIT: u64 = 1 << 20;

fn insert(list: &mut Vec<Range>, mut r: Range) {
    r.start = r.start.max(LOW_LIMIT);
    if r.end <= r.start {
        return;
    }
    let pos = list.partition_point(|x| x.start < r.start);
    list.insert(pos, r);
    // Unisce le regioni adiacenti o sovrapposte.
    let mut merged: Vec<Range> = Vec::with_capacity(list.len());
    for x in list.drain(..) {
        if let Some(last) = merged.last_mut() {
            if x.start <= last.end {
                last.end = last.end.max(x.end);
                continue;
            }
        }
        merged.push(x);
    }
    *list = merged;
}

fn add_types(descs: impl Iterator<Item = MemoryDescriptor>, types: &[u32]) {
    let mut list = FREE.lock();
    for d in descs.filter(|d| types.contains(&d.ty)) {
        insert(&mut list, Range { start: d.phys_start, end: d.phys_start + d.num_pages * 4096 });
    }
}

/// Registra la memoria convenzionale (libera) della mappa finale UEFI.
pub fn init(descs: impl Iterator<Item = MemoryDescriptor>) {
    add_types(descs, &[efi::CONVENTIONAL_MEMORY]);
}

/// Aggiunge la memoria usata dai servizi di boot del firmware. Solo dopo
/// essere passati alle nostre tabelle delle pagine e aver avviato (resettato)
/// i processori secondari, che prima potevano eseguire codice del firmware.
pub fn reclaim_boot_services(descs: impl Iterator<Item = MemoryDescriptor>) {
    add_types(descs, &[efi::BOOT_SERVICES_CODE, efi::BOOT_SERVICES_DATA]);
}

/// Alloca `bytes` (arrotondati a 4 KiB) allineati ad `align`, con indirizzo
/// finale non oltre `max_end` se indicato. Memoria NON azzerata.
pub fn alloc(bytes: u64, align: u64, max_end: Option<u64>) -> Option<u64> {
    let bytes = bytes.div_ceil(4096) * 4096;
    let align = align.max(4096);
    let mut list = FREE.lock();
    for i in 0..list.len() {
        let r = list[i];
        let start = r.start.div_ceil(align) * align;
        let end = start.checked_add(bytes)?;
        if end > r.end || max_end.is_some_and(|m| end > m) {
            continue;
        }
        // Ritaglia [start, end) dalla regione.
        list.remove(i);
        if end < r.end {
            list.insert(i, Range { start: end, end: r.end });
        }
        if r.start < start {
            list.insert(i, Range { start: r.start, end: start });
        }
        return Some(start);
    }
    None
}

/// Alloca e azzera.
pub fn alloc_zeroed(bytes: u64, align: u64, max_end: Option<u64>) -> Option<u64> {
    let p = alloc(bytes, align, max_end)?;
    unsafe { core::ptr::write_bytes(p as *mut u8, 0, bytes.div_ceil(4096) as usize * 4096) };
    Some(p)
}

pub fn free(addr: u64, bytes: u64) {
    insert(&mut FREE.lock(), Range { start: addr, end: addr + bytes.div_ceil(4096) * 4096 });
}

/// Blocco contiguo più grande se si liberassero anche `blocks` (indirizzo, byte): per sapere
/// quanta memoria avrà un modello nuovo dopo aver tolto quello caricato.
/// Allocatore delle pagine preso da qualcuno (vedi `mem::busy`).
pub fn busy() -> bool {
    FREE.is_locked()
}

pub fn largest_if_freed(blocks: &[(u64, u64)]) -> u64 {
    let mut list: Vec<Range> = FREE.lock().iter().map(|r| Range { start: r.start, end: r.end }).collect();
    for &(a, l) in blocks {
        insert(&mut list, Range { start: a, end: a + l.div_ceil(4096) * 4096 });
    }
    list.iter().map(|r| r.end - r.start).max().unwrap_or(0)
}

/// (byte liberi in totale, blocco contiguo più grande).
pub fn stats() -> (u64, u64) {
    let list = FREE.lock();
    let total = list.iter().map(|r| r.end - r.start).sum();
    let largest = list.iter().map(|r| r.end - r.start).max().unwrap_or(0);
    (total, largest)
}
