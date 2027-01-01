//! Rilevamento delle funzioni della CPU (CPUID), attivazione di SSE/AVX/AVX-512
//! e misura della frequenza del TSC.

use alloc::string::String;
use core::arch::asm;
use core::arch::x86_64::{__cpuid_count, _rdtsc, _xgetbv};
use core::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Default, Debug)]
pub struct Features {
    pub sse3: bool,
    pub ssse3: bool,
    pub sse41: bool,
    pub sse42: bool,
    pub popcnt: bool,
    pub f16c: bool,
    pub fma: bool,
    pub xsave: bool,
    pub avx: bool,
    pub avx2: bool,
    pub bmi2: bool,
    pub avx_vnni: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
    pub avx512bf16: bool,
    pub amx: bool,
    pub x2apic: bool,
    pub page1gb: bool,
    pub invariant_tsc: bool,
    pub rdrand: bool,
    pub hypervisor: bool,
}

#[derive(Clone, Default)]
pub struct CpuInfo {
    pub vendor: String,
    pub brand: String,
    pub family: u32,
    pub model: u32,
    pub stepping: u32,
    pub phys_addr_bits: u32,
    pub features: Features,
    /// Funzioni SIMD effettivamente abilitate dal kernel (XCR0 configurato).
    pub avx_enabled: bool,
    pub avx512_enabled: bool,
}

static TSC_HZ: AtomicU64 = AtomicU64::new(0);

fn cpuid(leaf: u32, sub: u32) -> (u32, u32, u32, u32) {
    let r = __cpuid_count(leaf, sub);
    (r.eax, r.ebx, r.ecx, r.edx)
}

fn bit(v: u32, n: u32) -> bool {
    v & (1 << n) != 0
}

pub fn detect() -> CpuInfo {
    let (max_leaf, b, c, d) = cpuid(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&b.to_le_bytes());
    vendor[4..8].copy_from_slice(&d.to_le_bytes());
    vendor[8..12].copy_from_slice(&c.to_le_bytes());

    let mut info = CpuInfo { vendor: String::from_utf8_lossy(&vendor).into(), ..Default::default() };

    let (a1, _b1, c1, d1) = cpuid(1, 0);
    let base_family = (a1 >> 8) & 0xf;
    let base_model = (a1 >> 4) & 0xf;
    info.stepping = a1 & 0xf;
    info.family = if base_family == 0xf { base_family + ((a1 >> 20) & 0xff) } else { base_family };
    info.model = if base_family == 0x6 || base_family == 0xf {
        base_model | (((a1 >> 16) & 0xf) << 4)
    } else {
        base_model
    };

    let f = &mut info.features;
    f.sse3 = bit(c1, 0);
    f.ssse3 = bit(c1, 9);
    f.fma = bit(c1, 12);
    f.sse41 = bit(c1, 19);
    f.sse42 = bit(c1, 20);
    f.x2apic = bit(c1, 21);
    f.popcnt = bit(c1, 23);
    f.xsave = bit(c1, 26);
    f.avx = bit(c1, 28);
    f.f16c = bit(c1, 29);
    f.rdrand = bit(c1, 30);
    f.hypervisor = bit(c1, 31);
    let _ = d1;

    if max_leaf >= 7 {
        let (a7, b7, c7, d7) = cpuid(7, 0);
        f.avx2 = bit(b7, 5);
        f.bmi2 = bit(b7, 8);
        f.avx512f = bit(b7, 16);
        f.avx512bw = bit(b7, 30);
        f.avx512vl = bit(b7, 31);
        f.avx512vnni = bit(c7, 11);
        f.amx = bit(d7, 24) && bit(d7, 25);
        if a7 >= 1 {
            let (a71, _, _, _) = cpuid(7, 1);
            f.avx_vnni = bit(a71, 4);
            f.avx512bf16 = bit(a71, 5);
        }
    }

    let (max_ext, _, _, _) = cpuid(0x8000_0000, 0);
    if max_ext >= 0x8000_0001 {
        let (_, _, _, de) = cpuid(0x8000_0001, 0);
        f.page1gb = bit(de, 26);
    }
    if max_ext >= 0x8000_0004 {
        let mut brand = [0u8; 48];
        for (i, leaf) in (0x8000_0002u32..=0x8000_0004).enumerate() {
            let (a, b, c, d) = cpuid(leaf, 0);
            for (j, r) in [a, b, c, d].iter().enumerate() {
                brand[i * 16 + j * 4..i * 16 + j * 4 + 4].copy_from_slice(&r.to_le_bytes());
            }
        }
        info.brand = String::from_utf8_lossy(&brand).trim_matches(|c: char| c == '\0' || c == ' ').into();
    }
    if max_ext >= 0x8000_0007 {
        let (_, _, _, d) = cpuid(0x8000_0007, 0);
        f.invariant_tsc = bit(d, 8);
    }
    info.phys_addr_bits = if max_ext >= 0x8000_0008 { cpuid(0x8000_0008, 0).0 & 0xff } else { 36 };
    info
}

/// Abilita x87/SSE e, se presenti, AVX e AVX-512 (CR0, CR4, XCR0).
///
/// Va eseguita su ogni core prima di usare istruzioni vettoriali.
pub fn enable_simd(info: &mut CpuInfo) {
    unsafe {
        let mut cr0: u64;
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack));
        cr0 &= !(1 << 2); // EM: niente emulazione FPU
        cr0 |= (1 << 1) | (1 << 5); // MP, NE
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack));

        let mut cr4: u64;
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack));
        cr4 |= (1 << 9) | (1 << 10); // OSFXSR, OSXMMEXCPT
        if info.features.xsave {
            cr4 |= 1 << 18; // OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack));

        if info.features.xsave {
            let (supported_lo, _, _, _) = cpuid(0xd, 0);
            let mut xcr0: u64 = 0b11; // x87 + SSE
            if info.features.avx && supported_lo & 0b100 != 0 {
                xcr0 |= 0b100; // stato AVX (YMM alti)
            }
            if info.features.avx512f && supported_lo & 0b1110_0000 == 0b1110_0000 {
                xcr0 |= 0b1110_0000; // opmask, ZMM_Hi256, Hi16_ZMM
            }
            asm!("xsetbv", in("ecx") 0u32, in("eax") xcr0 as u32, in("edx") (xcr0 >> 32) as u32,
                 options(nomem, nostack));
            let now = _xgetbv(0);
            info.avx_enabled = info.features.avx && now & 0b110 == 0b110;
            info.avx512_enabled = info.features.avx512f && now & 0b1110_0110 == 0b1110_0110;
        }
    }
}

#[inline]
pub fn rdtsc() -> u64 {
    unsafe { _rdtsc() }
}

/// Riscrive in RAM e invalida tutte le cache: prima che un dispositivo che non
/// avvisa le cache della CPU (la GPU attraverso l'apertura AGP) legga o scriva la RAM.
pub fn wbinvd() {
    unsafe { core::arch::asm!("wbinvd", options(nostack, preserves_flags)) }
}

/// Invalida (riscrivendole se modificate) le righe di cache di un intervallo:
/// dopo che un dispositivo ha scritto la RAM, prima di leggerla.
pub fn clflush_range(addr: u64, len: u64) {
    unsafe {
        core::arch::asm!("mfence", options(nostack, preserves_flags));
        let mut p = addr & !63;
        while p < addr + len {
            core::arch::asm!("clflush [{}]", in(reg) p, options(nostack, preserves_flags));
            p += 64;
        }
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
}

/// Misura la frequenza del TSC usando un'attesa nota (Stall del firmware).
pub fn calibrate_tsc(stall_us: impl Fn(usize)) -> u64 {
    let mut best = u64::MAX;
    for _ in 0..3 {
        let t0 = rdtsc();
        stall_us(20_000);
        let dt = rdtsc() - t0;
        best = best.min(dt);
    }
    let hz = best * 50;
    TSC_HZ.store(hz, Ordering::Relaxed);
    hz
}

pub fn tsc_hz() -> u64 {
    TSC_HZ.load(Ordering::Relaxed)
}

/// Microsecondi trascorsi da un istante TSC.
pub fn elapsed_us(since: u64) -> u64 {
    let hz = tsc_hz().max(1);
    ((rdtsc() - since) as u128 * 1_000_000 / hz as u128) as u64
}

/// Attesa attiva basata sul TSC (dopo ExitBootServices non c'è più Stall).
pub fn delay_us(us: u64) {
    let start = rdtsc();
    while elapsed_us(start) < us {
        watchdog();
        core::hint::spin_loop();
    }
}

// Riavvio di sicurezza della modalità prova: scatta anche se un driver resta
// in un ciclo di attesa e il ciclo principale (che fa il riavvio normale) non
// riprende più il controllo.
static WATCHDOG_START: AtomicU64 = AtomicU64::new(0);
static WATCHDOG_US: AtomicU64 = AtomicU64::new(0);

/// Riavvia il PC se, da `start` (TSC), passano più di `us` microsecondi.
pub fn set_watchdog(start: u64, us: u64) {
    WATCHDOG_START.store(start, Ordering::Relaxed);
    WATCHDOG_US.store(us, Ordering::Relaxed);
}

/// Controllo del riavvio di sicurezza (nei cicli di attesa).
#[inline]
pub fn watchdog() {
    let us = WATCHDOG_US.load(Ordering::Relaxed);
    if us != 0 && elapsed_us(WATCHDOG_START.load(Ordering::Relaxed)) > us {
        WATCHDOG_US.store(0, Ordering::Relaxed);
        crate::vivo::set_reason(format_args!("riavvio di sicurezza del kernel di prova"));
        crate::power::reboot();
    }
}

// --- Registri di modello (MSR) e altre istruzioni privilegiate ---

pub fn rdmsr(msr: u32) -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
    ((hi as u64) << 32) | lo as u64
}

pub fn wrmsr(msr: u32, v: u64) {
    unsafe { asm!("wrmsr", in("ecx") msr, in("eax") v as u32, in("edx") (v >> 32) as u32, options(nomem, nostack)) };
}

pub fn read_cr0() -> u64 {
    let v: u64;
    unsafe { asm!("mov {}, cr0", out(reg) v, options(nomem, nostack)) };
    v
}

pub fn read_cr3() -> u64 {
    let v: u64;
    unsafe { asm!("mov {}, cr3", out(reg) v, options(nomem, nostack)) };
    v
}

pub fn read_cr4() -> u64 {
    let v: u64;
    unsafe { asm!("mov {}, cr4", out(reg) v, options(nomem, nostack)) };
    v
}

/// ID APIC (x2APIC se disponibile) della CPU che esegue.
pub fn apic_id() -> u32 {
    let (max, _, _, _) = cpuid(0, 0);
    if max >= 0xb {
        let (_, b, _, d) = cpuid(0xb, 0);
        if b != 0 {
            return d;
        }
    }
    cpuid(1, 0).1 >> 24
}

/// Tipo di core sulle CPU Intel ibride: 'P' (prestazioni), 'E' (efficienza), ' ' se non ibrida.
pub fn core_kind() -> char {
    let (max, _, _, _) = cpuid(0, 0);
    if max < 0x1a || cpuid(7, 0).3 & (1 << 15) == 0 {
        return ' ';
    }
    match cpuid(0x1a, 0).0 >> 24 {
        0x40 => 'P',
        0x20 => 'E',
        _ => ' ',
    }
}

pub fn has_mwait() -> bool {
    cpuid(1, 0).2 & (1 << 3) != 0
}
