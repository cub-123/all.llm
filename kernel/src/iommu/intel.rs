//! IOMMU Intel VT-d (tabella ACPI DMAR), modo "legacy": root table (una voce per bus) →
//! context table (una voce per dispositivo.funzione) → tabelle delle pagine second-level.
//! Invalidazioni con i registri (senza la coda), errori letti dai registri di registrazione.
//! Le unità dedicate alla grafica integrata restano spente (come `intel_iommu=igfx_off` di
//! Linux: il framebuffer della console sta nella sua memoria rubata).
//!
//! Alcuni firmware (HP) tengono la traduzione attiva durante l'avvio: dopo ExitBootServices si
//! spegne (`disable`), poi l'attivazione di all.llm la riprende con le sue tabelle.
//! Riferimento: driver Linux `intel-iommu` (drivers/iommu/intel: iommu.c, iommu.h, dmar.c) e
//! specifica Intel Virtualization Technology for Directed I/O.

use super::*;

const CAP: u64 = 0x08;
const ECAP: u64 = 0x10;
const GCMD: u64 = 0x18;
const GSTS: u64 = 0x1c;
const RTADDR: u64 = 0x20;
const CCMD: u64 = 0x28;
const FSTS: u64 = 0x34;
const FECTL: u64 = 0x38;
const PMEN: u64 = 0x64;

const GSTS_TES: u32 = 1 << 31;
const GSTS_RTPS: u32 = 1 << 30;
const GSTS_WBFS: u32 = 1 << 27;
const GSTS_QIES: u32 = 1 << 26;
const GSTS_IRES: u32 = 1 << 25;
const GCMD_TE: u32 = 1 << 31;
const GCMD_SRTP: u32 = 1 << 30;
const GCMD_WBF: u32 = 1 << 27;
const GCMD_QIE: u32 = 1 << 26;
const GCMD_IRE: u32 = 1 << 25;
/// Bit di GSTS da riportare in GCMD quando si cambia un solo comando (si escludono quelli
/// "una tantum": SRTP, SFL, WBF, SIRTP), come da specifica.
const GSTS_PERSISTENT: u32 = 0x96ff_ffff;
const PMEN_EPM: u32 = 1 << 31;
const PMEN_PRS: u32 = 1 << 0;
const CCMD_ICC: u64 = 1 << 63;
const CCMD_GLOBAL: u64 = 1 << 61;
const IOTLB_IVT: u64 = 1 << 63;
const IOTLB_GLOBAL: u64 = 1 << 60;
const IOTLB_DRAIN_R: u64 = 1 << 49;
const IOTLB_DRAIN_W: u64 = 1 << 48;
const FSTS_PFO: u32 = 1 << 0;
const FSTS_PPF: u32 = 1 << 1;
const FSTS_PRO: u32 = 1 << 7;
const FECTL_IM: u32 = 1 << 31;
const FRCD_F: u32 = 1 << 31;
/// Domini (etichette delle cache): 0 è riservato con la modalità caching.
const DOM_FREE: u64 = 1;
const DOM_RMRR: u64 = 2;

/// Voce di scope: tipo (1 endpoint, 2 ponte, 3 IOAPIC, 4 HPET), bus di partenza, percorso
/// (dispositivo, funzione) attraverso i ponti.
#[derive(Clone)]
pub struct Scope {
    pub ty: u8,
    pub bus: u8,
    pub path: Vec<(u8, u8)>,
}

/// Unità di rimappatura (DRHD).
#[derive(Clone)]
pub struct Drhd {
    pub flags: u8,
    pub segment: u16,
    pub base: u64,
    pub scope: Vec<Scope>,
}

impl Drhd {
    /// Copre tutti i dispositivi del segmento non assegnati ad altre unità.
    pub fn include_all(&self) -> bool {
        self.flags & 1 != 0
    }
}

/// Regione di memoria riservata (RMRR): i dispositivi della scope la usano anche dopo l'avvio.
#[derive(Clone)]
pub struct Rmrr {
    pub segment: u16,
    pub base: u64,
    pub limit: u64,
    pub scope: Vec<Scope>,
}

#[derive(Clone, Default)]
pub struct Dmar {
    /// Larghezza degli indirizzi dell'host (bit).
    pub haw: u8,
    /// Bit 0 rimappatura degli interrupt, bit 2 il firmware chiede la protezione DMA.
    pub flags: u8,
    pub drhd: Vec<Drhd>,
    pub rmrr: Vec<Rmrr>,
}

/// Legge la tabella DMAR: unità (DRHD) e regioni riservate (RMRR) con le loro scope.
pub fn parse_dmar(addr: u64) -> Dmar {
    let len = unsafe { read_unaligned((addr + 4) as *const u32) } as usize;
    let len = len.clamp(48, 1 << 20);
    let d = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    let u16_at = |p: usize| u16::from_le_bytes([d[p], d[p + 1]]);
    let u64_at = |p: usize| u64::from_le_bytes(d[p..p + 8].try_into().unwrap());
    let scopes = |mut q: usize, end: usize| {
        let mut v = Vec::new();
        while q + 6 <= end {
            let (ty, l) = (d[q], d[q + 1] as usize);
            if l < 6 || q + l > end {
                break;
            }
            let path = (0..(l - 6) / 2).map(|i| (d[q + 6 + 2 * i], d[q + 7 + 2 * i])).collect();
            v.push(Scope { ty, bus: d[q + 5], path });
            q += l;
        }
        v
    };
    let mut out = Dmar { haw: d[36].saturating_add(1), flags: d[37], ..Default::default() };
    let mut p = 48;
    while p + 4 <= len {
        let (t, l) = (u16_at(p), u16_at(p + 2) as usize);
        if l < 4 || p + l > len {
            break;
        }
        match t {
            0 if l >= 16 => out.drhd.push(Drhd { flags: d[p + 4], segment: u16_at(p + 6), base: u64_at(p + 8), scope: scopes(p + 16, p + l) }),
            1 if l >= 24 => out.rmrr.push(Rmrr { segment: u16_at(p + 6), base: u64_at(p + 8), limit: u64_at(p + 16), scope: scopes(p + 24, p + l) }),
            _ => {}
        }
        p += l;
    }
    out
}

pub struct Status {
    pub translation: bool,
    pub protected_memory: bool,
}

pub fn status(base: u64) -> Status {
    let gsts = r32(base, GSTS);
    let pmen = r32(base, PMEN);
    Status {
        translation: gsts != 0xffff_ffff && gsts & GSTS_TES != 0,
        protected_memory: pmen != 0xffff_ffff && pmen & (PMEN_EPM | PMEN_PRS) != 0,
    }
}

/// Scrive un comando di GCMD conservando gli altri (`on`/`off`) e aspetta lo stato `want`.
fn command(base: u64, on: u32, off: u32, done: impl Fn(u32) -> bool) -> bool {
    let gsts = r32(base, GSTS);
    w32(base, GCMD, ((gsts & GSTS_PERSISTENT) | on) & !off);
    crate::drivers::mmio::wait_until(100_000, || done(r32(base, GSTS)))
}

/// Spegne traduzione, regioni protette, coda delle invalidazioni e rimappatura degli
/// interrupt lasciate dal firmware. Solo dopo ExitBootServices.
pub fn disable(base: u64) -> bool {
    let mut ok = true;
    if r32(base, GSTS) & GSTS_TES != 0 {
        ok &= command(base, 0, GCMD_TE, |s| s & GSTS_TES == 0);
    }
    if r32(base, GSTS) & GSTS_QIES != 0 {
        ok &= command(base, 0, GCMD_QIE, |s| s & GSTS_QIES == 0);
    }
    if r32(base, GSTS) & GSTS_IRES != 0 {
        ok &= command(base, 0, GCMD_IRE, |s| s & GSTS_IRES == 0);
    }
    let pmen = r32(base, PMEN);
    if pmen != 0xffff_ffff && pmen & (PMEN_EPM | PMEN_PRS) != 0 {
        w32(base, PMEN, 0);
        ok &= crate::drivers::mmio::wait_until(100_000, || r32(base, PMEN) & PMEN_PRS == 0);
    }
    ok
}

/// Riga del registro di avvio per un'unità.
pub fn describe(u: &Drhd) -> String {
    let cap = r64(u.base, CAP);
    if cap == u64::MAX {
        return format!("Intel VT-d a {:#x}: registri non accessibili", u.base);
    }
    let st = status(u.base);
    let scope = if u.include_all() {
        String::from("tutti gli altri dispositivi")
    } else {
        let v: Vec<String> = u.scope.iter().map(|s| format!("{:02x}:{}", s.bus, s.path.iter().map(|(d, f)| format!("{:02x}.{}", d, f)).collect::<Vec<_>>().join("/"))).collect();
        v.join(" ")
    };
    format!(
        "Intel VT-d a {:#x} (versione {}.{}, {}): traduzione {}, regioni protette {}, CAP {:#x}, ECAP {:#x}",
        u.base,
        (r32(u.base, 0) >> 4) & 0xf,
        r32(u.base, 0) & 0xf,
        scope,
        if st.translation { "ATTIVA" } else { "spenta" },
        if st.protected_memory { "ATTIVE" } else { "spente" },
        cap,
        r64(u.base, ECAP)
    )
}

/// Identificativi (bus << 8 | dispositivo << 3 | funzione) di una voce di scope: il
/// dispositivo in fondo al percorso e, per un ponte, i bus sotto di lui.
fn resolve(pci: &crate::pci::Pci, seg: u16, s: &Scope) -> (Option<u16>, Option<(u8, u8)>) {
    let mut bus = s.bus;
    for (i, &(dev, func)) in s.path.iter().enumerate() {
        if i + 1 == s.path.len() {
            let id = (bus as u16) << 8 | (dev as u16) << 3 | func as u16;
            let buses = (s.ty == 2).then(|| {
                let v = pci.read32(seg, bus, dev, func, 0x18);
                (((v >> 8) & 0xff) as u8, ((v >> 16) & 0xff) as u8)
            });
            return (Some(id), buses);
        }
        // Bus secondario del ponte intermedio.
        bus = ((pci.read32(seg, bus, dev, func, 0x18) >> 8) & 0xff) as u8;
    }
    (None, None)
}

/// Un'unità attivata da all.llm.
struct Live {
    log: usize,
    base: u64,
    /// Registri di registrazione degli errori: posizione e numero.
    fro: u64,
    nfr: u32,
}

static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());

/// Attiva le unità VT-d (dopo ExitBootServices, con l'archivio già leggibile): stessa scelta
/// dei dispositivi e stesse tabelle delle pagine di AMD-Vi (formato second-level).
#[allow(clippy::too_many_arguments)]
pub fn enable(
    dmar: &Dmar,
    devices: &[crate::pci::PciDevice],
    ram: &[(u64, u64)],
    image: Option<(u64, u64)>,
    fb: Option<(u64, u64)>,
    pci: &crate::pci::Pci,
) {
    let (mode, free) = select(2, devices);
    if mode == Mode::Off {
        crate::info!("IOMMU Intel VT-d lasciata spenta (modo scelto: spento)");
        finish("Intel VT-d", mode, devices, &free, false, alloc::vec![String::from("spenta per scelta")]);
        return;
    }
    let present: Vec<&crate::pci::PciDevice> = devices.iter().filter(|d| d.segment == 0).collect();
    // Unità di ogni dispositivo: quelle con una scope esplicita prima, poi quella che prende
    // tutti gli altri.
    let mut owner: Vec<Option<usize>> = alloc::vec![None; 65536];
    for (ui, u) in dmar.drhd.iter().enumerate().filter(|(_, u)| u.segment == 0 && !u.include_all()) {
        for s in u.scope.iter().filter(|s| s.ty <= 2) {
            match resolve(pci, 0, s) {
                (_, Some((lo, hi))) => {
                    for d in present.iter().filter(|d| (lo..=hi).contains(&d.bus)) {
                        owner[dev_id(d) as usize] = Some(ui);
                    }
                    if let (Some(id), _) = resolve(pci, 0, s) {
                        owner[id as usize] = Some(ui);
                    }
                }
                (Some(id), None) => owner[id as usize] = Some(ui),
                _ => {}
            }
        }
    }
    if let Some(ui) = dmar.drhd.iter().position(|u| u.segment == 0 && u.include_all()) {
        for d in &present {
            owner[dev_id(d) as usize].get_or_insert(ui);
        }
    }
    // Dispositivi delle regioni riservate (RMRR) e le regioni stesse.
    let mut rmrr_dev: Vec<(u16, u64, u64)> = Vec::new();
    for r in dmar.rmrr.iter().filter(|r| r.segment == 0) {
        for s in &r.scope {
            if let (Some(id), _) = resolve(pci, 0, s) {
                rmrr_dev.push((id, r.base & !4095, (r.limit + 1).div_ceil(4096) * 4096));
            }
        }
    }
    let mut lives = Vec::new();
    let mut logs = Vec::new();
    let mut report = Vec::new();
    for (ui, u) in dmar.drhd.iter().enumerate() {
        let base = u.base;
        let mine: Vec<&&crate::pci::PciDevice> = present.iter().filter(|d| owner[dev_id(d) as usize] == Some(ui)).collect();
        if u.segment != 0 {
            report.push(format!("{:#x}: segmento {} non gestito", base, u.segment));
            continue;
        }
        let (cap, ecap) = (r64(base, CAP), r64(base, ECAP));
        if cap == u64::MAX {
            report.push(format!("{:#x}: registri non accessibili", base));
            continue;
        }
        // Unità della sola grafica integrata: resta spenta.
        if !u.include_all() && !mine.is_empty() && mine.iter().all(|d| d.class == 0x03) {
            crate::info!("IOMMU Intel VT-d a {:#x}: unità della grafica integrata, lasciata spenta (framebuffer della console)", base);
            report.push(format!("{:#x}: grafica integrata, spenta", base));
            logs.push(UnitLog::new(format!("{:#x}", base), base, String::from("grafica integrata (spenta)"), false));
            continue;
        }
        let sagaw = (cap >> 8) & 0x1f;
        let (levels, aw) = if sagaw & 4 != 0 {
            (4u32, 2u64)
        } else if sagaw & 2 != 0 {
            (3, 1)
        } else {
            report.push(format!("{:#x}: larghezze degli indirizzi {:#x} non gestite", base, sagaw));
            continue;
        };
        let large = ((cap >> 34) & 1 != 0, (cap >> 35) & 1 != 0);
        let coherent = ecap & 1 != 0;
        let t0 = crate::arch::cpu::rdtsc();
        disable(base);
        // Root table e una context table per ogni bus con dispositivi dell'unità.
        let mut buses: Vec<u8> = mine.iter().map(|d| d.bus).collect();
        buses.sort();
        buses.dedup();
        let Some(root) = crate::phys::alloc_zeroed(4096, 4096, None) else {
            report.push(format!("{:#x}: memoria per le tabelle non disponibile", base));
            continue;
        };
        let mut ctx: Vec<(u8, u64)> = Vec::new();
        for &b in &buses {
            match crate::phys::alloc_zeroed(4096, 4096, None) {
                Some(t) => ctx.push((b, t)),
                None => break,
            }
        }
        if ctx.len() != buses.len() {
            report.push(format!("{:#x}: memoria per le tabelle non disponibile", base));
            continue;
        }
        let mut iommu_mem: Vec<(u64, u64)> = ctx.iter().map(|&(_, t)| (t, t + 4096)).collect();
        iommu_mem.push((root, root + 4096));
        // Dispositivi liberi: tabelle delle pagine nel modo protetto, passthrough (TT = 2) se
        // l'unità lo ha nel modo passthrough.
        let pass = mode == Mode::Passthrough && (ecap >> 6) & 1 != 0;
        let mut free_root = None;
        let mut flush: Vec<(u64, u64)> = Vec::new();
        let mut how = "senza traduzione";
        if !pass {
            let mut ram: Vec<(u64, u64)> = ram.to_vec();
            ram.extend(rmrr_dev.iter().map(|&(_, s, e)| (s, e)));
            match build_tables(&ram, image, fb, &iommu_mem, Fmt::Intel, levels, large) {
                Ok(b) => {
                    crate::info!("Tabelle delle pagine dei dispositivi: {}", b.text);
                    report.push(b.text);
                    flush.push(b.pool);
                    free_root = Some(b.root);
                    TABLES_ON.store(mode == Mode::Protected, Ordering::Relaxed);
                    how = "attraverso le tabelle delle pagine";
                }
                Err(e) => {
                    crate::warn!("IOMMU: tabelle delle pagine non costruite ({}): unità {:#x} lasciata spenta", e, base);
                    report.push(format!("{:#x}: tabelle non costruite: {}", base, e));
                    continue;
                }
            }
        }
        // Dispositivi bloccati con una regione riservata: solo quella.
        let mut rmrr_root = None;
        let blocked_rmrr: Vec<(u64, u64)> = rmrr_dev.iter().filter(|(id, _, _)| !free[*id as usize] && owner[*id as usize] == Some(ui)).map(|&(_, s, e)| (s, e)).collect();
        if !blocked_rmrr.is_empty() {
            match build_tables(&blocked_rmrr, None, None, &iommu_mem, Fmt::Intel, levels, large) {
                Ok(b) => {
                    flush.push(b.pool);
                    rmrr_root = Some(b.root);
                }
                Err(e) => report.push(format!("{:#x}: tabelle delle regioni riservate non costruite: {}", base, e)),
            }
        }
        // Voci: libero → tabelle (o passthrough), bloccato con RMRR → solo le sue regioni,
        // bloccato → voce assente (ogni accesso è un errore registrato).
        let mut n_free = 0;
        for d in &mine {
            let id = dev_id(d);
            let Some(&(_, t)) = ctx.iter().find(|(b, _)| *b == d.bus) else { continue };
            let e = (t + ((id & 0xff) as u64) * 16) as *mut u64;
            let (lo, hi) = if free[id as usize] {
                n_free += 1;
                match free_root {
                    Some(r) => (r | 1, aw | DOM_FREE << 8),
                    None => ((2 << 2) | 1, aw | DOM_FREE << 8),
                }
            } else if let (Some(r), true) = (rmrr_root, rmrr_dev.iter().any(|(x, _, _)| *x == id)) {
                (r | 1, aw | DOM_RMRR << 8)
            } else {
                continue;
            };
            unsafe {
                write_volatile(e.add(1), hi);
                write_volatile(e, lo);
            }
        }
        let rt = root as *mut u64;
        for &(b, t) in &ctx {
            unsafe { write_volatile(rt.add(2 * b as usize), t | 1) };
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        // Unità che non leggono le tabelle attraverso le cache della CPU.
        if !coherent {
            flush.extend(iommu_mem.iter().map(|&(s, e)| (s, e - s)));
            for &(s, n) in &flush {
                crate::arch::cpu::clflush_range(s, n);
            }
        }
        // Errori: senza interrupt (si leggono dal ciclo principale), registri azzerati.
        let (fro, nfr) = (((cap >> 24) & 0x3ff) * 16, ((cap >> 40) & 0xff) as u32 + 1);
        w32(base, FECTL, FECTL_IM);
        for i in 0..nfr as u64 {
            w32(base, fro + i * 16 + 12, FRCD_F);
        }
        w32(base, FSTS, FSTS_PFO | FSTS_PPF | FSTS_PRO);
        // Root table, invalidazione delle cache (se l'impostazione della root table non lo fa
        // da sé), svuotamento delle scritture, traduzione: come Linux.
        w64(base, RTADDR, root);
        let mut ok = command(base, GCMD_SRTP, 0, |s| s & GSTS_RTPS != 0);
        if ok && (cap >> 63) & 1 == 0 {
            w64(base, CCMD, CCMD_ICC | CCMD_GLOBAL);
            ok &= crate::drivers::mmio::wait_until(100_000, || r64(base, CCMD) & CCMD_ICC == 0);
            let iro = ((ecap >> 8) & 0x3ff) * 16;
            let drain = if (cap >> 55) & 1 != 0 { IOTLB_DRAIN_R } else { 0 } | if (cap >> 54) & 1 != 0 { IOTLB_DRAIN_W } else { 0 };
            w64(base, iro + 8, IOTLB_IVT | IOTLB_GLOBAL | drain);
            ok &= crate::drivers::mmio::wait_until(100_000, || r64(base, iro + 8) & IOTLB_IVT == 0);
        }
        if ok && (cap >> 4) & 1 != 0 {
            ok &= command(base, GCMD_WBF, 0, |s| s & GSTS_WBFS == 0);
        }
        if ok {
            ok &= command(base, GCMD_TE, 0, |s| s & GSTS_TES != 0);
        }
        let us = crate::arch::cpu::elapsed_us(t0);
        let info = if u.include_all() { String::from("tutti gli altri dispositivi") } else { format!("{} dispositivi", mine.len()) };
        if ok {
            crate::ok!(
                "IOMMU Intel VT-d {:#x} attiva in {} µs (modo {}, {} livelli{}): {} dispositivi con accesso alla RAM {}, gli altri bloccati",
                base,
                us,
                mode.name(),
                levels,
                if coherent { "" } else { ", tabelle lette senza le cache" },
                n_free,
                how
            );
            report.push(format!("{:#x}: attiva", base));
            lives.push(Live { log: logs.len(), base, fro, nfr });
            logs.push(UnitLog::new(format!("{:#x}", base), base, info, true));
        } else {
            disable(base);
            crate::warn!("IOMMU Intel VT-d {:#x}: attivazione non riuscita (stato {:#x}): spenta", base, r32(base, GSTS));
            report.push(format!("{:#x}: attivazione non riuscita, spenta", base));
            logs.push(UnitLog::new(format!("{:#x}", base), base, info, false));
        }
    }
    finish("Intel VT-d", mode, devices, &free, !lives.is_empty(), report);
    *UNITS.lock() = logs;
    *LIVE.lock() = lives;
}

fn reason_text(r: u8) -> &'static str {
    match r {
        0x1 => "nessuna voce nella root table",
        0x2 => "dispositivo senza voce nella context table (bloccato)",
        0x3 => "voce della context table non valida",
        0x4 => "indirizzo oltre la larghezza delle tabelle",
        0x5 => "pagina senza permesso di scrittura",
        0x6 => "pagina senza permesso di lettura (non mappata)",
        0x7 => "errore leggendo le tabelle delle pagine",
        0x8 => "errore leggendo la root table",
        0x9 => "errore leggendo la context table",
        0xa => "bit riservati nella root table",
        0xb => "bit riservati nella context table",
        0xc => "bit riservati nelle tabelle delle pagine",
        0xd => "richiesta bloccata dal tipo di traduzione",
        _ => "motivo non decodificato",
    }
}

/// Dal ciclo principale: legge e azzera i registri degli errori.
pub(super) fn tick() {
    let Some(lives) = LIVE.try_lock() else { return };
    if lives.is_empty() {
        return;
    }
    let Some(mut logs) = UNITS.try_lock() else { return };
    for l in lives.iter() {
        let Some(log) = logs.get_mut(l.log) else { continue };
        let fsts = r32(l.base, FSTS);
        if fsts == 0xffff_ffff {
            continue;
        }
        let mut printed = 0;
        if fsts & FSTS_PPF != 0 {
            let mut i = ((fsts >> 8) & 0xff) % l.nfr;
            for _ in 0..l.nfr {
                let off = l.fro + i as u64 * 16;
                let hi = r32(l.base, off + 12);
                if hi & FRCD_F == 0 {
                    break;
                }
                let reason = (hi & 0xff) as u8;
                let read = (hi >> 30) & 1 != 0;
                let sid = r32(l.base, off + 8) as u16;
                let addr = r64(l.base, off) & !4095;
                w32(l.base, off + 12, FRCD_F);
                let text = format!("accesso in {} rifiutato a {:#x} ({}, motivo {:#x})", if read { "lettura" } else { "scrittura" }, addr, reason_text(reason), reason);
                log.record(sid, &text, Some((addr, !read)), &mut printed);
                i = (i + 1) % l.nfr;
            }
        }
        if fsts & FSTS_PFO != 0 {
            log.overflows += 1;
        }
        if fsts & (FSTS_PFO | FSTS_PRO) != 0 {
            w32(l.base, FSTS, FSTS_PFO | FSTS_PRO);
        }
    }
}
