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
        unsafe { HEAP.alloc(l) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let start = HEAP_START.load(Ordering::Relaxed);
        let a = p as u64;
        if a >= start && a < start + HEAP_SIZE as u64 {
            unsafe { HEAP.dealloc(p, l) }
        } else {
            crate::phys::free(a, l.size() as u64);
        }
    }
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
