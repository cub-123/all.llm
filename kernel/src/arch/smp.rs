//! Multiprocessore: avvio dei processori secondari (AP) e lavoro in parallelo.
//!
//! Gli AP partono in modalità reale a 16 bit da una pagina sotto 1 MiB
//! (allocata prima di ExitBootServices come codice, così il firmware non la
//! marca come non eseguibile), passano a 32 bit e poi a 64 bit usando le
//! stesse tabelle delle pagine della CPU principale, ed entrano in `ap_main`.
//! Lì aspettano lavoro con MONITOR/MWAIT (a basso consumo) o, se non
//! disponibile, con un ciclo di attesa.

use super::{apic, cpu};
use core::arch::{asm, global_asm};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub const MAX_CPUS: usize = 256;
const AP_STACK_SIZE: usize = 256 * 1024;

/// Pagine sotto 1 MiB: [0] codice di avvio, [1] eventuale copia della PML4.
static LOW_PAGES: AtomicU64 = AtomicU64::new(0);

/// CPU attive, compresa la principale (indice 0).
static ONLINE: AtomicUsize = AtomicUsize::new(1);
static CPU_APIC: [AtomicU32; MAX_CPUS] = [const { AtomicU32::new(u32::MAX) }; MAX_CPUS];
static CPU_KIND: [AtomicU8; MAX_CPUS] = [const { AtomicU8::new(b' ') }; MAX_CPUS];
static AP_STARTED: AtomicU32 = AtomicU32::new(0);
static USE_MWAIT: AtomicBool = AtomicBool::new(false);

// Funzioni SIMD da attivare sugli AP (copiate dalla CPU principale).
static SIMD_INFO: spin::Once<cpu::CpuInfo> = spin::Once::new();

unsafe extern "C" {
    static allm_ap_start: u8;
    static allm_ap_end: u8;
    static allm_ap_pm32: u8;
    static allm_ap_lm64: u8;
    static allm_ap_gdt: u8;
    static allm_ap_gdtr: u8;
    static allm_ap_far32: u8;
    static allm_ap_far64: u8;
    static allm_ap_cr3: u8;
    static allm_ap_cr4: u8;
    static allm_ap_cr0: u8;
    static allm_ap_efer: u8;
    static allm_ap_stack: u8;
    static allm_ap_cpu: u8;
    static allm_ap_entry: u8;
}

fn off(sym: *const u8) -> usize {
    sym as usize - (&raw const allm_ap_start) as usize
}

/// Prima di ExitBootServices: riserva le pagine sotto 1 MiB.
pub fn prepare() -> bool {
    match crate::efi::allocate_pages_below(2, 0x9_ffff, crate::efi::LOADER_CODE) {
        Some(p) => {
            LOW_PAGES.store(p as u64, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

pub fn online() -> usize {
    ONLINE.load(Ordering::Acquire)
}

/// ID APIC della CPU di indice `i` (0 = principale).
pub fn apic_of(i: usize) -> u32 {
    CPU_APIC[i].load(Ordering::Relaxed)
}

/// Toglie l'ultima CPU dal calcolo in parallelo e le fa eseguire `f` per sempre (sorveglianza).
/// `None` con meno di 4 CPU. Da chiamare dalla CPU principale, fuori da `run_on_all`.
pub fn dedicate_last(f: fn(usize) -> !) -> Option<usize> {
    let n = online();
    if n < 4 {
        return None;
    }
    let last = n - 1;
    run_on_all(&|i| {
        if i == last {
            // Il lavoro risulta finito subito: la CPU poi resta in `f`.
            JOB_DONE.fetch_add(1, Ordering::AcqRel);
            f(i)
        }
    });
    ONLINE.store(last, Ordering::Release);
    Some(last)
}

pub fn cpu_kind(i: usize) -> char {
    CPU_KIND[i].load(Ordering::Relaxed) as char
}

pub struct StartReport {
    pub started: usize,
    pub failed: alloc::vec::Vec<u32>,
    pub x2apic: bool,
    pub mwait: bool,
}

/// Dopo ExitBootServices: avvia tutti gli AP elencati (ID APIC dalla MADT).
pub fn start_aps(apic_ids: &[u32], info: &cpu::CpuInfo) -> Result<StartReport, &'static str> {
    let low = LOW_PAGES.load(Ordering::Relaxed);
    if low == 0 {
        return Err("nessuna pagina sotto 1 MiB per il codice di avvio");
    }
    SIMD_INFO.call_once(|| info.clone());
    let bsp = cpu::apic_id();
    CPU_APIC[0].store(bsp, Ordering::Relaxed);
    CPU_KIND[0].store(cpu::core_kind() as u8, Ordering::Relaxed);
    USE_MWAIT.store(cpu::has_mwait(), Ordering::Relaxed);

    let mut mode = apic::mode();
    if apic_ids.iter().any(|&id| id > 254) && mode != apic::Mode::X2Apic && info.features.x2apic {
        mode = apic::enable_x2apic();
    }

    // Copia del codice di avvio e dei suoi parametri.
    let start = (&raw const allm_ap_start) as usize;
    let size = (&raw const allm_ap_end) as usize - start;
    if size > 4096 {
        return Err("codice di avvio troppo grande");
    }
    let base = low as usize;
    unsafe {
        core::ptr::copy_nonoverlapping(start as *const u8, base as *mut u8, size);
        let put32 = |sym: *const u8, v: u32| core::ptr::write_unaligned((base + off(sym)) as *mut u32, v);
        let put64 = |sym: *const u8, v: u64| core::ptr::write_unaligned((base + off(sym)) as *mut u64, v);
        put32(
            ((&raw const allm_ap_gdtr) as usize + 2) as *const u8,
            (base + off(&raw const allm_ap_gdt)) as u32,
        );
        put32(&raw const allm_ap_far32, (base + off(&raw const allm_ap_pm32)) as u32);
        put32(&raw const allm_ap_far64, (base + off(&raw const allm_ap_lm64)) as u32);

        // Tabelle delle pagine: in modalità a 32 bit CR3 deve stare sotto 4 GiB.
        let cr3 = cpu::read_cr3();
        let cr3 = if cr3 >> 32 != 0 {
            let copy = base as u64 + 4096;
            core::ptr::copy_nonoverlapping((cr3 & !0xfff) as *const u8, copy as *mut u8, 4096);
            copy | (cr3 & 0x18)
        } else {
            cr3
        };
        put64(&raw const allm_ap_cr3, cr3 & 0xffff_ffff);
        // CR4 minimo: PAE, SSE (OSFXSR, OSXMMEXCPT: il codice Rust usa SSE2 anche
        // per le copie di memoria) e, se usata dal firmware, la paginazione a 5 livelli.
        put64(&raw const allm_ap_cr4, (1 << 5) | (1 << 9) | (1 << 10) | (cpu::read_cr4() & (1 << 12)));
        // CR0 della CPU principale, con FPU nativa (EM spento, MP acceso).
        put64(&raw const allm_ap_cr0, (cpu::read_cr0() & 0xffff_ffff & !(1 << 2)) | (1 << 1));
        put64(&raw const allm_ap_efer, cpu::rdmsr(0xc000_0080) & !(1 << 10)); // senza LMA (sola lettura)
        put64(&raw const allm_ap_entry, ap_main as *const () as u64);
    }

    let vector = (base >> 12) as u8;
    let mut report = StartReport {
        started: 0,
        failed: alloc::vec::Vec::new(),
        x2apic: mode == apic::Mode::X2Apic,
        mwait: cpu::has_mwait(),
    };
    for &id in apic_ids.iter().filter(|&&id| id != bsp) {
        let index = ONLINE.load(Ordering::Relaxed);
        if index >= MAX_CPUS {
            report.failed.push(id);
            continue;
        }
        let stack = alloc::vec![0u8; AP_STACK_SIZE].leak();
        let top = (stack.as_ptr() as u64 + AP_STACK_SIZE as u64) & !0xf;
        unsafe {
            core::ptr::write_unaligned((base + off(&raw const allm_ap_stack)) as *mut u64, top);
            core::ptr::write_unaligned((base + off(&raw const allm_ap_cpu)) as *mut u64, index as u64);
        }
        CPU_APIC[index].store(id, Ordering::Relaxed);
        core::sync::atomic::fence(Ordering::SeqCst);
        if apic::start_cpu(mode, id, vector, || AP_STARTED.load(Ordering::Acquire) as usize == index) {
            ONLINE.store(index + 1, Ordering::Release);
            report.started += 1;
        } else {
            CPU_APIC[index].store(u32::MAX, Ordering::Relaxed);
            report.failed.push(id);
        }
    }
    Ok(report)
}

/// Punto d'ingresso degli AP, già in modalità a 64 bit sulla propria pila.
extern "sysv64" fn ap_main(index: u64) -> ! {
    let index = index as usize;
    unsafe { super::idt::init_ap() };
    crate::paging::set_pat(); // stessa PAT (con write-combining) su ogni CPU
    if let Some(info) = SIMD_INFO.get() {
        let mut i = info.clone();
        cpu::enable_simd(&mut i);
    }
    CPU_KIND[index].store(cpu::core_kind() as u8, Ordering::Relaxed);
    AP_STARTED.store(index as u32, Ordering::Release);
    worker(index)
}

// ---------------------------------------------------------------------------
// Lavoro in parallelo
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Job {
    func: unsafe fn(*const (), usize),
    ctx: *const (),
}

static JOB_GEN: AtomicU64 = AtomicU64::new(0);
static JOB_DONE: AtomicUsize = AtomicUsize::new(0);
static mut JOB: Job = Job { func: noop, ctx: core::ptr::null() };

unsafe fn noop(_: *const (), _: usize) {}

unsafe fn call_closure<F: Fn(usize) + Sync>(ctx: *const (), cpu: usize) {
    unsafe { (*(ctx as *const F))(cpu) }
}

fn wait_for_change(addr: &AtomicU64, seen: u64) -> u64 {
    loop {
        let g = addr.load(Ordering::Acquire);
        if g != seen {
            return g;
        }
        if USE_MWAIT.load(Ordering::Relaxed) {
            unsafe {
                asm!("monitor", in("rax") addr as *const AtomicU64, in("ecx") 0, in("edx") 0, options(nostack));
                if addr.load(Ordering::Acquire) == seen {
                    asm!("mwait", in("eax") 0, in("ecx") 0, options(nostack));
                }
            }
        } else {
            core::hint::spin_loop();
        }
    }
}

fn worker(index: usize) -> ! {
    let mut seen = JOB_GEN.load(Ordering::Acquire);
    loop {
        seen = wait_for_change(&JOB_GEN, seen);
        let job = unsafe { core::ptr::read_volatile(&raw const JOB) };
        unsafe { (job.func)(job.ctx, index) };
        JOB_DONE.fetch_add(1, Ordering::AcqRel);
    }
}

/// Lavoro breve per la CPU principale a ogni passo parallelo, appena finita la sua parte
/// (0 = nessuno): la staffetta delle schede AMD nei modelli divisi con la CPU, che avvia la
/// scheda seguente appena la precedente ha finito (`amdgpu::llm`). Deve costare poco: le
/// altre CPU intanto finiscono la loro parte, poi aspettano.
pub static IDLE_HOOK: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Esegue `f(indice_cpu)` su tutte le CPU attive (la principale è la 0) e
/// attende che tutte abbiano finito. Va chiamata solo dalla CPU principale.
pub fn run_on_all<F: Fn(usize) + Sync>(f: &F) {
    let aps = online() - 1;
    if aps > 0 {
        unsafe {
            core::ptr::write_volatile(&raw mut JOB, Job { func: call_closure::<F>, ctx: f as *const F as *const () })
        };
        JOB_DONE.store(0, Ordering::Release);
        JOB_GEN.fetch_add(1, Ordering::AcqRel);
    }
    f(0);
    let hook = IDLE_HOOK.load(Ordering::Acquire);
    if hook != 0 {
        let hook: fn() = unsafe { core::mem::transmute(hook) };
        hook();
    }
    while JOB_DONE.load(Ordering::Acquire) < aps {
        core::hint::spin_loop();
    }
}

// ---------------------------------------------------------------------------
// Codice di avvio degli AP (copiato sotto 1 MiB). Sintassi AT&T.
// ---------------------------------------------------------------------------
global_asm!(
    r#"
    .text
    .balign 16
    .global allm_ap_start
allm_ap_start:
    .code16
    cli
    cld
    mov %cs, %ax
    mov %ax, %ds
    # Indirizzo della pagina = CS * 16, in EBX: resta valido nei modi a 32 e
    # 64 bit. (Qui non c'è ancora una pila: niente call/push.)
    movzwl %ax, %ebx
    shl $4, %ebx
    lgdtl (allm_ap_gdtr - allm_ap_start)
    mov %cr0, %eax
    or $1, %eax
    mov %eax, %cr0
    ljmpl *(allm_ap_far32 - allm_ap_start)

    .code32
    .global allm_ap_pm32
allm_ap_pm32:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov %ax, %fs
    mov %ax, %gs
    mov (allm_ap_cr4 - allm_ap_start)(%ebx), %eax
    mov %eax, %cr4
    mov (allm_ap_cr3 - allm_ap_start)(%ebx), %eax
    mov %eax, %cr3
    mov $0xc0000080, %ecx
    mov (allm_ap_efer - allm_ap_start)(%ebx), %eax
    mov (allm_ap_efer - allm_ap_start + 4)(%ebx), %edx
    wrmsr
    mov (allm_ap_cr0 - allm_ap_start)(%ebx), %eax
    mov %eax, %cr0
    ljmpl *(allm_ap_far64 - allm_ap_start)(%ebx)

    .code64
    .global allm_ap_lm64
allm_ap_lm64:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov %ebx, %ebx
    mov (allm_ap_stack - allm_ap_start)(%rbx), %rsp
    mov (allm_ap_cpu - allm_ap_start)(%rbx), %rdi
    mov (allm_ap_entry - allm_ap_start)(%rbx), %rax
    xor %ebp, %ebp
    call *%rax
2:  cli
    hlt
    jmp 2b

    .balign 8
    .global allm_ap_gdt
allm_ap_gdt:
    .quad 0
    .quad 0x00cf9a000000ffff
    .quad 0x00cf92000000ffff
    .quad 0x00af9a000000ffff
allm_ap_gdt_end:
    .global allm_ap_gdtr
allm_ap_gdtr:
    .word allm_ap_gdt_end - allm_ap_gdt - 1
    .long 0
    .global allm_ap_far32
allm_ap_far32:
    .long 0
    .word 0x08
    .global allm_ap_far64
allm_ap_far64:
    .long 0
    .word 0x18
    .balign 8
    .global allm_ap_cr3
allm_ap_cr3: .quad 0
    .global allm_ap_cr4
allm_ap_cr4: .quad 0
    .global allm_ap_cr0
allm_ap_cr0: .quad 0
    .global allm_ap_efer
allm_ap_efer: .quad 0
    .global allm_ap_stack
allm_ap_stack: .quad 0
    .global allm_ap_cpu
allm_ap_cpu: .quad 0
    .global allm_ap_entry
allm_ap_entry: .quad 0
    .global allm_ap_end
allm_ap_end:
    .code64
"#,
    options(att_syntax)
);
