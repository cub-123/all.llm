//! Memoria: heap del kernel e analisi della mappa di memoria UEFI.

use crate::efi::{self, MemoryDescriptor};
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use linked_list_allocator::LockedHeap;

/// Allocatore del kernel: le richieste piccole vanno nell'heap, quelle grandi
/// (cache KV, buffer dei modelli: centinaia di MB) direttamente in memoria
/// fisica, appena disponibile dopo ExitBootServices.
struct KernelAlloc;

static HEAP: LockedHeap = LockedHeap::empty();
static HEAP_START: AtomicU64 = AtomicU64::new(0);
static PHYS_READY: AtomicBool = AtomicBool::new(false);
const LARGE: usize = 1 << 20;

unsafe impl GlobalAlloc for KernelAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() >= LARGE && PHYS_READY.load(Ordering::Acquire) {
            if let Some(p) = crate::phys::alloc(l.size() as u64, l.align().max(4096) as u64, None) {
                return p as *mut u8;
            }
        }
        match small_class(&l) {
            Some(c) => unsafe { small_alloc(c) },
            None => unsafe { HEAP.alloc(l) },
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let start = HEAP_START.load(Ordering::Relaxed);
        let a = p as u64;
        if a >= start && a < start + HEAP_SIZE as u64 {
            match small_class(&l) {
                Some(c) => unsafe { small_free(c, p) },
                None => unsafe { HEAP.dealloc(p, l) },
            }
        } else {
            crate::phys::free(a, l.size() as u64);
        }
    }
}

// Allocazioni piccole (fino a 2 KiB): una lista libera per ogni classe di dimensione
// (potenze di 2 da 16 byte), riempita a lastre da 64 KiB prese dall'heap. Allocare e
// liberare costa sempre poco: linked_list_allocator scorre la lista dei buchi a ogni
// operazione, e liberare le ~400 000 stringhe del tokenizer di Muse-Glimmer (vocabolario
// e merge, in ordine sparso) richiedeva 26 s con la rete ferma. Le lastre restano alla
// loro classe (si riusano al prossimo modello).
const SMALL_CLASSES: usize = 8;
const SMALL_MAX: usize = 16 << (SMALL_CLASSES - 1);
const SLAB: usize = 64 * 1024;
static SMALL: spin::Mutex<[usize; SMALL_CLASSES]> = spin::Mutex::new([0; SMALL_CLASSES]);

/// Classe di un'allocazione piccola: dimensione (almeno l'allineamento) arrotondata alla
/// potenza di 2. Gli oggetti di una lastra (allineata a 4 KiB) stanno a multipli della
/// loro dimensione, quindi l'allineamento è rispettato.
fn small_class(l: &Layout) -> Option<usize> {
    let s = l.size().max(l.align()).max(16);
    (s <= SMALL_MAX).then(|| s.next_power_of_two().trailing_zeros() as usize - 4)
}

unsafe fn small_alloc(c: usize) -> *mut u8 {
    let mut free = SMALL.lock();
    if free[c] == 0 {
        let p = unsafe { HEAP.alloc(Layout::from_size_align_unchecked(SLAB, 4096)) };
        if p.is_null() {
            return p;
        }
        let size = 16 << c;
        let n = SLAB / size;
        for i in 0..n {
            let next = if i + 1 < n { p as usize + (i + 1) * size } else { 0 };
            unsafe { *((p as usize + i * size) as *mut usize) = next };
        }
        free[c] = p as usize;
    }
    let p = free[c] as *mut u8;
    free[c] = unsafe { *(p as *const usize) };
    p
}

unsafe fn small_free(c: usize, p: *mut u8) {
    let mut free = SMALL.lock();
    unsafe { *(p as *mut usize) = free[c] };
    free[c] = p as usize;
}

#[global_allocator]
static ALLOCATOR: KernelAlloc = KernelAlloc;

/// Da qui in poi le allocazioni grandi usano la memoria fisica.
pub fn enable_large_allocations() {
    PHYS_READY.store(true, Ordering::Release);
}

/// Heap del kernel per le strutture di sistema. I pesi dei modelli non
/// passeranno di qui: avranno un allocatore di pagine dedicato.
pub const HEAP_SIZE: usize = 128 * 1024 * 1024;

/// Riserva l'heap con il firmware (pagine LoaderData, che restano nostre anche
/// dopo ExitBootServices).
pub fn init_heap() {
    let p = efi::allocate_pages(HEAP_SIZE / 4096).expect("impossibile riservare l'heap del kernel");
    HEAP_START.store(p as u64, Ordering::Relaxed);
    unsafe { HEAP.lock().init(p, HEAP_SIZE) };
}

/// Heap preso da qualcuno (la sorveglianza non alloca se la CPU ferma lo tiene).
pub fn busy() -> bool {
    HEAP.is_locked() || SMALL.is_locked()
}

pub fn heap_used() -> usize {
    HEAP.lock().used()
}

#[derive(Default, Clone, Copy)]
pub struct MemSummary {
    /// Memoria libera subito dopo ExitBootServices (convenzionale + servizi di boot).
    pub usable: u64,
    pub conventional: u64,
    pub boot_services: u64,
    pub loader: u64,
    pub runtime: u64,
    pub acpi: u64,
    pub highest_ram: u64,
    pub regions: usize,
}

pub fn summarize(descs: impl Iterator<Item = MemoryDescriptor>) -> MemSummary {
    let mut s = MemSummary::default();
    for d in descs {
        let bytes = d.num_pages * 4096;
        let end = d.phys_start + bytes;
        s.regions += 1;
        match d.ty {
            efi::CONVENTIONAL_MEMORY => {
                s.conventional += bytes;
                s.usable += bytes;
            }
            efi::BOOT_SERVICES_CODE | efi::BOOT_SERVICES_DATA => {
                s.boot_services += bytes;
                s.usable += bytes;
            }
            efi::LOADER_CODE | efi::LOADER_DATA => s.loader += bytes,
            efi::RUNTIME_SERVICES_CODE | efi::RUNTIME_SERVICES_DATA => s.runtime += bytes,
            efi::ACPI_RECLAIM_MEMORY | efi::ACPI_NVS_MEMORY => s.acpi += bytes,
            _ => {}
        }
        if matches!(
            d.ty,
            efi::CONVENTIONAL_MEMORY
                | efi::BOOT_SERVICES_CODE
                | efi::BOOT_SERVICES_DATA
                | efi::LOADER_CODE
                | efi::LOADER_DATA
                | efi::RUNTIME_SERVICES_CODE
                | efi::RUNTIME_SERVICES_DATA
                | efi::ACPI_RECLAIM_MEMORY
                | efi::ACPI_NVS_MEMORY
        ) {
            s.highest_ram = s.highest_ram.max(end);
        }
    }
    s
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        efi::RESERVED_MEMORY => "riservata",
        efi::LOADER_CODE => "codice all.llm",
        efi::LOADER_DATA => "dati all.llm",
        efi::BOOT_SERVICES_CODE => "codice boot services",
        efi::BOOT_SERVICES_DATA => "dati boot services",
        efi::RUNTIME_SERVICES_CODE => "codice runtime",
        efi::RUNTIME_SERVICES_DATA => "dati runtime",
        efi::CONVENTIONAL_MEMORY => "libera",
        efi::UNUSABLE_MEMORY => "difettosa",
        efi::ACPI_RECLAIM_MEMORY => "ACPI (recuperabile)",
        efi::ACPI_NVS_MEMORY => "ACPI NVS",
        efi::MMIO => "MMIO",
        efi::MMIO_PORT_SPACE => "MMIO porte",
        efi::PAL_CODE => "PAL",
        efi::PERSISTENT_MEMORY => "persistente",
        _ => "sconosciuta",
    }
}

/// Formatta una quantità di byte in modo leggibile.
pub fn human(bytes: u64) -> alloc::string::String {
    const K: u64 = 1024;
    if bytes >= K * K * K {
        alloc::format!("{:.1} GiB", bytes as f64 / (K * K * K) as f64)
    } else if bytes >= K * K {
        alloc::format!("{:.1} MiB", bytes as f64 / (K * K) as f64)
    } else if bytes >= K {
        alloc::format!("{} KiB", bytes / K)
    } else {
        alloc::format!("{} B", bytes)
    }
}
