//! GDT, TSS e IDT del kernel.
//!
//! Dopo ExitBootServices le tabelle del firmware stanno in memoria che non è
//! più garantita: installiamo le nostre. Per ora le eccezioni sono fatali e
//! vengono mostrate a schermo e sulla seriale con lo stato dei registri.

use core::arch::{asm, global_asm};
use core::mem::size_of;

#[repr(C, packed)]
struct Tss {
    _reserved0: u32,
    rsp: [u64; 3],
    _reserved1: u64,
    ist: [u64; 7],
    _reserved2: u64,
    _reserved3: u16,
    iomap_base: u16,
}

#[repr(C, packed)]
struct DescriptorPointer {
    limit: u16,
    base: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_lo: u16,
    selector: u16,
    ist: u8,
    attr: u8,
    offset_mid: u16,
    offset_hi: u32,
    _zero: u32,
}

impl IdtEntry {
    const EMPTY: Self = Self { offset_lo: 0, selector: 0, ist: 0, attr: 0, offset_mid: 0, offset_hi: 0, _zero: 0 };

    fn new(handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector: KERNEL_CS,
            ist,
            attr: 0x8e, // presente, DPL 0, interrupt gate a 64 bit
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            _zero: 0,
        }
    }
}

const KERNEL_CS: u16 = 0x08;
const KERNEL_DS: u16 = 0x10;
const TSS_SEL: u16 = 0x18;

#[repr(C, align(16))]
struct Stack<const N: usize>([u8; N]);

static mut DOUBLE_FAULT_STACK: Stack<32768> = Stack([0; 32768]);
static mut NMI_STACK: Stack<16384> = Stack([0; 16384]);
static mut TSS: Tss = Tss {
    _reserved0: 0,
    rsp: [0; 3],
    _reserved1: 0,
    ist: [0; 7],
    _reserved2: 0,
    _reserved3: 0,
    iomap_base: size_of::<Tss>() as u16,
};
static mut GDT: [u64; 5] = [
    0,
    0x00af_9a00_0000_ffff, // codice kernel a 64 bit
    0x00cf_9200_0000_ffff, // dati kernel
    0,                     // TSS (parte bassa)
    0,                     // TSS (parte alta)
];
static mut IDT: [IdtEntry; 256] = [IdtEntry::EMPTY; 256];

unsafe extern "C" {
    static allm_isr_table: [u64; 32];
    fn allm_isr_unexpected();
    fn allm_isr_timer();
    fn allm_isr_spurious();
    fn allm_isr_external();
}

/// Vettore del timer dell'APIC locale (attesa a basso consumo, `apic::sleep_us`) e vettore
/// degli interrupt spuri dell'APIC.
pub const TIMER_VECTOR: u8 = 0xf0;
pub const SPURIOUS_VECTOR: u8 = 0xff;

/// Indirizzo del registro EOI dell'APIC locale in modo xAPIC (0 = x2APIC: EOI con l'MSR 0x80b),
/// per gli stub degli interrupt.
#[unsafe(no_mangle)]
pub static mut allm_eoi_addr: u64 = 0;
/// Interrupt esterni inattesi ricevuti (gli interrupt sono accesi solo durante l'attesa del
/// timer: un dispositivo o una linea lasciati accesi dal firmware arrivano qui, ricevono l'EOI e
/// si ignorano).
#[unsafe(no_mangle)]
pub static allm_irq_unexpected: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Carica una GDT con il suo TSS e ricarica i registri di segmento.
unsafe fn load_gdt_tss(gdt: *mut [u64; 5], tss: *mut Tss) {
    unsafe {
        let base = tss as u64;
        let limit = (size_of::<Tss>() - 1) as u64;
        (*gdt)[0] = 0;
        (*gdt)[1] = 0x00af_9a00_0000_ffff;
        (*gdt)[2] = 0x00cf_9200_0000_ffff;
        (*gdt)[3] = (limit & 0xffff)
            | ((base & 0xff_ffff) << 16)
            | (0x89 << 40)
            | (((limit >> 16) & 0xf) << 48)
            | (((base >> 24) & 0xff) << 56);
        (*gdt)[4] = base >> 32;

        let gdtr = DescriptorPointer { limit: (size_of::<[u64; 5]>() - 1) as u16, base: gdt as u64 };
        asm!(
            "lgdt [{gdtr}]",
            // Ricarica CS con un "far return".
            "push {cs}",
            "lea {tmp}, [rip + 2f]",
            "push {tmp}",
            "retfq",
            "2:",
            "mov ds, {ds:x}",
            "mov es, {ds:x}",
            "mov ss, {ds:x}",
            "xor {tmp:e}, {tmp:e}",
            "mov fs, {tmp:x}",
            "mov gs, {tmp:x}",
            "ltr {tss:x}",
            gdtr = in(reg) &gdtr,
            cs = in(reg) KERNEL_CS as u64,
            ds = in(reg) KERNEL_DS as u64,
            tss = in(reg) TSS_SEL as u64,
            tmp = out(reg) _,
        );
    }
}

unsafe fn load_idt() {
    unsafe {
        let idtr = DescriptorPointer { limit: (size_of::<[IdtEntry; 256]>() - 1) as u16, base: &raw const IDT as u64 };
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack));
    }
}

/// Installa GDT, TSS e IDT sulla CPU principale (BSP).
///
/// # Safety
/// Da chiamare dopo ExitBootServices, con interrupt disabilitati.
pub unsafe fn init() {
    unsafe {
        // Maschera tutte le linee dei due 8259 legacy: un loro interrupt residuo
        // arriverebbe su un vettore inatteso.
        super::port::outb(0x21, 0xff);
        super::port::outb(0xa1, 0xff);

        let tss = &raw mut TSS;
        (*tss).ist[0] = (&raw const DOUBLE_FAULT_STACK as u64) + size_of::<Stack<32768>>() as u64;
        (*tss).ist[1] = (&raw const NMI_STACK as u64) + size_of::<Stack<16384>>() as u64;
        load_gdt_tss(&raw mut GDT, tss);

        let idt = &raw mut IDT;
        let table = &raw const allm_isr_table;
        for v in 0..32 {
            let ist = match v {
                2 => 2,  // NMI
                8 => 1,  // double fault
                18 => 2, // machine check
                _ => 0,
            };
            (*idt)[v] = IdtEntry::new((*table)[v], ist);
        }
        // Vettori esterni: arrivano solo con gli interrupt accesi, cioè durante l'attesa del
        // timer (`apic::sleep_us`). Il timer sveglia, gli spuri si ignorano, gli altri si contano.
        let _ = allm_isr_unexpected as *const ();
        for v in 32..256 {
            let h = match v as u8 {
                TIMER_VECTOR => allm_isr_timer as *const () as u64,
                SPURIOUS_VECTOR => allm_isr_spurious as *const () as u64,
                _ => allm_isr_external as *const () as u64,
            };
            (*idt)[v] = IdtEntry::new(h, 0);
        }
        load_idt();
    }
}

/// Installa GDT e TSS propri (con pile IST proprie) e l'IDT comune su un
/// processore secondario. Ogni CPU ha bisogno del suo TSS: un TSS caricato
/// risulta "occupato" e non può essere caricato da un'altra CPU.
///
/// # Safety
/// Da chiamare una volta per CPU secondaria, dopo `init()` sulla principale.
pub unsafe fn init_ap() {
    unsafe {
        let gdt = alloc::boxed::Box::leak(alloc::boxed::Box::new([0u64; 5]));
        let tss = alloc::boxed::Box::leak(alloc::boxed::Box::new(Tss {
            _reserved0: 0,
            rsp: [0; 3],
            _reserved1: 0,
            ist: [0; 7],
            _reserved2: 0,
            _reserved3: 0,
            iomap_base: size_of::<Tss>() as u16,
        }));
        let df = alloc::boxed::Box::leak(alloc::boxed::Box::new(Stack::<16384>([0; 16384])));
        let nmi = alloc::boxed::Box::leak(alloc::boxed::Box::new(Stack::<16384>([0; 16384])));
        tss.ist[0] = df as *mut _ as u64 + 16384;
        tss.ist[1] = nmi as *mut _ as u64 + 16384;
        load_gdt_tss(gdt, tss);
        load_idt();
    }
}

/// Stato salvato dagli stub assembly: in ordine di indirizzo crescente.
#[repr(C)]
pub struct ExceptionFrame {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rbp: u64,
    rdi: u64,
    rsi: u64,
    rdx: u64,
    rcx: u64,
    rbx: u64,
    rax: u64,
    vector: u64,
    error_code: u64,
    rip: u64,
    cs: u64,
    rflags: u64,
    rsp: u64,
    ss: u64,
}

const NAMES: [&str; 32] = [
    "divisione per zero (#DE)",
    "debug (#DB)",
    "NMI",
    "breakpoint (#BP)",
    "overflow (#OF)",
    "limiti superati (#BR)",
    "istruzione non valida (#UD)",
    "dispositivo non disponibile (#NM)",
    "double fault (#DF)",
    "segmento coprocessore",
    "TSS non valido (#TS)",
    "segmento assente (#NP)",
    "errore di stack (#SS)",
    "protezione generale (#GP)",
    "page fault (#PF)",
    "riservata",
    "errore x87 (#MF)",
    "allineamento (#AC)",
    "machine check (#MC)",
    "errore SIMD (#XM)",
    "virtualizzazione (#VE)",
    "control protection (#CP)",
    "riservata",
    "riservata",
    "riservata",
    "riservata",
    "riservata",
    "riservata",
    "hypervisor injection (#HV)",
    "VMM communication (#VC)",
    "sicurezza (#SX)",
    "riservata",
];

extern "sysv64" fn exception_handler(f: &ExceptionFrame) -> ! {
    // NMI mandato dalla CPU di sorveglianza: annota dove si trovava e si ferma (il rapporto
    // e il riavvio li fa l'altra CPU).
    if f.vector == 2 && crate::sorveglianza::on_nmi(f.rip, f.rsp) {
        super::halt_forever();
    }
    let cr2: u64;
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)) };
    let name = if f.vector < 32 { NAMES[f.vector as usize] } else { "interrupt inatteso" };
    crate::console::emergency(format_args!(
        "\n\x1b[1;91m*** ECCEZIONE CPU: {} (vettore {}, codice errore {:#x}) ***\x1b[0m\n\
         RIP={:#018x} CS={:#06x} RFLAGS={:#010x} RSP={:#018x} SS={:#06x}\n\
         CR2={:#018x}\n\
         RAX={:#018x} RBX={:#018x} RCX={:#018x} RDX={:#018x}\n\
         RSI={:#018x} RDI={:#018x} RBP={:#018x}\n\
         R8 ={:#018x} R9 ={:#018x} R10={:#018x} R11={:#018x}\n\
         R12={:#018x} R13={:#018x} R14={:#018x} R15={:#018x}\n\
         Sistema fermo. Fai una foto di questa schermata e premi il tasto reset.\n",
        name, f.vector, f.error_code, f.rip, f.cs, f.rflags, f.rsp, f.ss, cr2, f.rax, f.rbx, f.rcx, f.rdx,
        f.rsi, f.rdi, f.rbp, f.r8, f.r9, f.r10, f.r11, f.r12, f.r13, f.r14, f.r15
    ));
    // Installato su un disco interno (PC senza nessuno davanti): dopo un po' si
    // riavvia da solo; un kernel di prova difettoso lascia così il posto a quello buono.
    if crate::disco::installed() {
        crate::vivo::set_reason(format_args!("eccezione {} (vettore {}) a RIP {:#x}", name, f.vector, f.rip));
        crate::console::emergency(format_args!(
            "\x1b[93mPC installato: riavvio automatico tra {} s.\x1b[0m\n",
            crate::disco::EXCEPTION_REBOOT_S
        ));
        super::cpu::delay_us(crate::disco::EXCEPTION_REBOOT_S * 1_000_000);
        crate::power::reboot();
    }
    super::halt_forever()
}

// Stub per le 32 eccezioni: uniformano lo stack (codice errore fittizio dove
// la CPU non lo fornisce), salvano i registri e chiamano il gestore Rust.
global_asm!(
    r#"
.macro ALLM_ISR_NOERR n
allm_isr\n:
    push 0
    push \n
    jmp allm_isr_common
.endm
.macro ALLM_ISR_ERR n
allm_isr\n:
    push \n
    jmp allm_isr_common
.endm

.text
.irp n, 0,1,2,3,4,5,6,7,9,15,16,18,19,20,22,23,24,25,26,27,28,31
    ALLM_ISR_NOERR \n
.endr
.irp n, 8,10,11,12,13,14,17,21,29,30
    ALLM_ISR_ERR \n
.endr

.global allm_isr_unexpected
allm_isr_unexpected:
    push 0
    push 255
    jmp allm_isr_common

// Timer dell'APIC locale: solo l'EOI (chi aspettava riprende dopo hlt).
.global allm_isr_timer
allm_isr_timer:
    push rax
    push rcx
    push rdx
3:
    mov rax, [rip + allm_eoi_addr]
    test rax, rax
    jz 4f
    mov dword ptr [rax], 0
    jmp 5f
4:
    mov ecx, 0x80b
    xor eax, eax
    xor edx, edx
    wrmsr
5:
    pop rdx
    pop rcx
    pop rax
    iretq

// Interrupt spurio dell'APIC: niente EOI.
.global allm_isr_spurious
allm_isr_spurious:
    iretq

// Altri vettori esterni: conteggio ed EOI.
.global allm_isr_external
allm_isr_external:
    push rax
    push rcx
    push rdx
    lock inc qword ptr [rip + allm_irq_unexpected]
    jmp 3b

allm_isr_common:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push rbp
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    mov rdi, rsp
    and rsp, -16
    call {handler}
2:
    cli
    hlt
    jmp 2b

.section .rdata,"dr"
.balign 8
.global allm_isr_table
allm_isr_table:
.irp n, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    .quad allm_isr\n
.endr
.text
"#,
    handler = sym exception_handler,
);
