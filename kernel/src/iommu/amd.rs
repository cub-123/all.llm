//! IOMMU AMD-Vi (tabella ACPI IVRS): tabella dei dispositivi (una voce per identificativo
//! PCI), buffer dei comandi con attesa di completamento, registro degli eventi.
//! Riferimento: driver Linux `amd_iommu` (init.c, iommu.c, amd_iommu_types.h) e specifica AMD
//! I/O Virtualization Technology.

use super::*;

// Registri (MMIO).
const DEV_TABLE: u64 = 0x00;
const CMD_BUF: u64 = 0x08;
const EVT_BUF: u64 = 0x10;
const CONTROL: u64 = 0x18;
const EXCL_BASE: u64 = 0x20;
const EXCL_LIMIT: u64 = 0x28;
const EFR: u64 = 0x30;
const CMD_HEAD: u64 = 0x2000;
const CMD_TAIL: u64 = 0x2008;
const EVT_HEAD: u64 = 0x2010;
const EVT_TAIL: u64 = 0x2018;
const STATUS: u64 = 0x2020;

// Bit del registro di controllo.
const C_IOMMU_EN: u64 = 1 << 0;
const C_HT_TUN: u64 = 1 << 1;
const C_EVT_LOG: u64 = 1 << 2;
const C_EVT_INT: u64 = 1 << 3;
const C_COMWAIT_INT: u64 = 1 << 4;
const C_INV_TIMEOUT: u64 = 7 << 5;
const C_INV_TIMEOUT_1S: u64 = 4 << 5;
const C_PASSPW: u64 = 1 << 8;
const C_RESPASSPW: u64 = 1 << 9;
const C_COHERENT: u64 = 1 << 10;
const C_ISOC: u64 = 1 << 11;
const C_CMDBUF: u64 = 1 << 12;
const C_PPR_ALL: u64 = 7 << 13;
const C_GA_LOG: u64 = 3 << 28;
const C_GAPPI: u64 = 1 << 55;

// Stato.
const S_EVT_OVERFLOW: u32 = 1 << 0;
const S_EVT_RUN: u32 = 1 << 3;

/// Comandi ed eventi da 16 byte: 512 voci = 8 KiB (lunghezza codificata 9 = 2^9).
const ENTRIES: u32 = 512;
const RING: u32 = ENTRIES * 16;
const LEN_512: u64 = 9 << 56;
/// Tabella dei dispositivi: 65536 voci da 32 byte (2 MiB).
const DEV_ENTRIES: usize = 65536;

// Voce della tabella dei dispositivi (prima parola a 64 bit).
const DTE_V: u64 = 1 << 0;
const DTE_TV: u64 = 1 << 1;
const DTE_IR: u64 = 1 << 61;
const DTE_IW: u64 = 1 << 62;
/// Tabelle delle pagine a 4 livelli (campo Mode, bit 11:9).
const DTE_MODE_4: u64 = 4 << 9;
/// Domini (etichette delle cache di traduzione): 0 è riservato.
const DOM_FREE: u64 = 1;
const DOM_BLOCKED: u64 = 2;

const EFR_IA: u64 = 1 << 6;

// Comandi.
const CMD_COMPLETION_WAIT: u32 = 1;
const CMD_INV_DEV_ENTRY: u32 = 2;
const CMD_INV_IOMMU_PAGES: u32 = 3;
const CMD_INV_ALL: u32 = 8;

/// Unità IOMMU dalla IVRS.
#[derive(Clone, Copy)]
pub struct Unit {
    /// Dispositivo PCI dell'IOMMU stessa (bus << 8 | dispositivo << 3 | funzione).
    pub devid: u16,
    pub base: u64,
    pub segment: u16,
    /// Flag del blocco IVHD (HtTunEn, PassPW, ResPassPW, Isoc, IotlbSup, Coherent, ...).
    pub flags: u8,
    /// Immagine dell'EFR nella IVRS (blocchi 0x11/0x40), 0 altrimenti.
    pub efr: u64,
    pub ivhd: u8,
}

/// Regione di memoria dichiarata dal firmware (IVMD): da lasciare accessibile ai dispositivi.
#[derive(Clone, Copy)]
pub struct Ivmd {
    pub ty: u8,
    pub flags: u8,
    pub first: u16,
    pub last: u16,
    pub start: u64,
    pub len: u64,
}

#[derive(Clone, Default)]
pub struct Ivrs {
    pub ivinfo: u32,
    pub units: Vec<Unit>,
    /// Intervalli di dispositivi coperti (primo, ultimo).
    pub ranges: Vec<(u16, u16)>,
    /// Alias: i dispositivi da primo a ultimo usano l'identificativo `sorgente` per il DMA.
    pub aliases: Vec<(u16, u16, u16)>,
    /// Dispositivi speciali: (varietà 1 = IOAPIC, 2 = HPET; numero; identificativo usato).
    pub special: Vec<(u8, u8, u16)>,
    pub ivmd: Vec<Ivmd>,
}

/// Legge la tabella IVRS. Come Linux, dei blocchi IVHD che descrivono la stessa IOMMU con
/// formati diversi (0x10, 0x11, 0x40) usa solo quelli del tipo più alto.
pub fn parse_ivrs(addr: u64) -> Ivrs {
    let len = unsafe { read_unaligned((addr + 4) as *const u32) } as usize;
    let len = len.clamp(48, 1 << 20);
    let d = unsafe { core::slice::from_raw_parts(addr as *const u8, len) };
    let u16_at = |p: usize| u16::from_le_bytes([d[p], d[p + 1]]);
    let u32_at = |p: usize| u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]);
    let u64_at = |p: usize| u32_at(p) as u64 | (u32_at(p + 4) as u64) << 32;
    let mut out = Ivrs { ivinfo: u32_at(36), ..Default::default() };
    // Tipo di IVHD da usare.
    let mut target = 0u8;
    let mut p = 48;
    while p + 4 <= len {
        let (t, l) = (d[p], u16_at(p + 2) as usize);
        if l < 4 {
            break;
        }
        if matches!(t, 0x10 | 0x11 | 0x40) {
            target = target.max(t);
        }
        p += l;
    }
    let mut p = 48;
    while p + 4 <= len {
        let (t, flags, l) = (d[p], d[p + 1], u16_at(p + 2) as usize);
        if l < 4 || p + l > len {
            break;
        }
        if t == target && l >= 24 {
            let hl = if t == 0x10 { 24 } else { 40 };
            out.units.push(Unit {
                devid: u16_at(p + 4),
                base: u64_at(p + 8),
                segment: u16_at(p + 16),
                flags,
                efr: if t == 0x10 || l < 40 { 0 } else { u64_at(p + 24) },
                ivhd: t,
            });
            // Voci dei dispositivi.
            let mut q = p + hl;
            let mut range_start: Option<(u16, Option<u16>)> = None; // (primo, alias)
            while q + 4 <= p + l {
                let et = d[q];
                let n = match et {
                    0..=0x3f => 4,
                    0x40..=0x7f => 8,
                    0xf0 if q + 22 <= p + l => 22 + d[q + 21] as usize,
                    _ => break,
                };
                if q + n > p + l {
                    break;
                }
                let id = u16_at(q + 1);
                match et {
                    1 => out.ranges.push((0, 0xffff)),
                    2 | 0x46 => out.ranges.push((id, id)),
                    3 | 0x47 => range_start = Some((id, None)),
                    0x43 => range_start = Some((id, Some(u16_at(q + 5)))),
                    4 => {
                        if let Some((first, alias)) = range_start.take() {
                            out.ranges.push((first, id));
                            if let Some(src) = alias {
                                out.aliases.push((first, id, src));
                            }
                        }
                    }
                    0x42 => {
                        out.ranges.push((id, id));
                        out.aliases.push((id, id, u16_at(q + 5)));
                    }
                    0x48 => out.special.push((d[q + 7], d[q + 4], u16_at(q + 5))),
                    _ => {}
                }
                q += n;
            }
        } else if matches!(t, 0x20..=0x22) && l >= 32 {
            let id = u16_at(p + 4);
            let (first, last) = match t {
                0x20 => (0, 0xffff),
                0x21 => (id, id),
                _ => (id, u16_at(p + 6)),
            };
            out.ivmd.push(Ivmd { ty: t, flags, first, last, start: u64_at(p + 16), len: u64_at(p + 24) });
        }
        p += l;
    }
    out
}

/// Riga del registro di avvio per un'unità (prima di toccarla).
pub fn describe(u: &Unit) -> String {
    let ctl = r64(u.base, CONTROL);
    if ctl == u64::MAX {
        return format!("AMD-Vi {} a {:#x}: registri non accessibili", bdf(u.devid), u.base);
    }
    let efr = r64(u.base, EFR);
    format!(
        "AMD-Vi {} a {:#x} (IVHD {:#x}): {}, EFR {:#x}",
        bdf(u.devid),
        u.base,
        u.ivhd,
        if ctl & C_IOMMU_EN != 0 { "ATTIVA (lasciata dal firmware)" } else { "spenta" },
        if efr != 0 { efr } else { u.efr }
    )
}

/// Stato di un'unità attivata da all.llm.
struct Live {
    /// Posto nel registro comune degli eventi (`UNITS`).
    log: usize,
    base: u64,
    cmd: u64,
    cmd_tail: u32,
    sem: u64,
    seq: u64,
    evt: u64,
    evt_head: u32,
}

static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());

fn queue(l: &mut Live, cmd: [u32; 4]) -> bool {
    let base = l.base;
    let next = (l.cmd_tail + 16) % RING;
    // Spazio libero: la testa (prossimo comando che l'IOMMU leggerà) non deve essere `next`.
    if !crate::drivers::mmio::wait_until(100_000, || r32(base, CMD_HEAD) != next) {
        return false;
    }
    unsafe {
        let p = (l.cmd + l.cmd_tail as u64) as *mut u32;
        for (i, v) in cmd.iter().enumerate() {
            write_volatile(p.add(i), *v);
        }
    }
    core::sync::atomic::fence(Ordering::SeqCst);
    l.cmd_tail = next;
    w32(base, CMD_TAIL, next);
    true
}

/// Aspetta che l'IOMMU abbia eseguito tutti i comandi precedenti (COMPLETION_WAIT con
/// scrittura di un numero di sequenza in memoria).
fn sync(l: &mut Live) -> bool {
    l.seq += 1;
    let seq = l.seq;
    let cmd = [(l.sem as u32 & !7) | 1, (l.sem >> 32) as u32 | CMD_COMPLETION_WAIT << 28, seq as u32, (seq >> 32) as u32];
    if !queue(l, cmd) {
        return false;
    }
    let sem = l.sem;
    crate::drivers::mmio::wait_until(200_000, || unsafe { read_volatile(sem as *const u64) } == seq)
}

/// Svuota le cache dell'IOMMU (voci dei dispositivi, traduzioni, interrupt). Le voci dei
/// dispositivi presenti si invalidano anche una per una, come fa Linux quando assegna un
/// dispositivo a un dominio (la QEMU ricalcola la traduzione di un dispositivo solo così).
fn flush_all(l: &mut Live, efr: u64, present: &[u16]) -> bool {
    if efr & EFR_IA != 0 {
        if !queue(l, [0, CMD_INV_ALL << 28, 0, 0]) {
            return false;
        }
        for &id in present {
            if !queue(l, [id as u32, CMD_INV_DEV_ENTRY << 28, 0, 0]) {
                return false;
            }
        }
    } else {
        for id in 0..DEV_ENTRIES as u32 {
            if !queue(l, [id, CMD_INV_DEV_ENTRY << 28, 0, 0]) {
                return false;
            }
        }
        // Tutte le pagine (indirizzo 0x7ffffffffffff000 con S = 1, PDE = 1) dei due domini.
        for dom in [DOM_FREE, DOM_BLOCKED] {
            if !queue(l, [0, dom as u32 | CMD_INV_IOMMU_PAGES << 28, 0xffff_f000 | 3, 0x7fff_ffff]) {
                return false;
            }
        }
    }
    sync(l)
}

fn disable_unit(base: u64) {
    let ctl = r64(base, CONTROL);
    w64(base, CONTROL, ctl & !(C_CMDBUF | C_EVT_INT | C_EVT_LOG | C_GA_LOG | C_GAPPI | C_PPR_ALL | C_COMWAIT_INT));
    let ctl = r64(base, CONTROL);
    w64(base, CONTROL, ctl & !C_IOMMU_EN);
}

/// Attiva le unità AMD-Vi (dopo ExitBootServices, con l'archivio già leggibile).
/// `ram`: zone di RAM di all.llm (dalla mappa della memoria); `image`: immagine del kernel;
/// `fb`: framebuffer (la scheda video lo legge); `vm`: macchina virtuale. Nelle macchine
/// virtuali le tabelle usano solo pagine da 4 KiB: la QEMU 10.2 calcola la dimensione delle
/// pagine grandi dell'IOMMU AMD un livello troppo piccola (una pagina da 2 MiB tradotta con la
/// maschera da 4 KiB: la scheda di rete leggeva descrittori vuoti), mentre il formato è quello
/// di Linux (livello successivo 0 in una tabella di livello 2 o 3).
pub fn enable(ivrs: &Ivrs, devices: &[crate::pci::PciDevice], ram: &[(u64, u64)], image: Option<(u64, u64)>, fb: Option<(u64, u64)>, vm: bool) {
    let (mode, mut free) = select(1, devices);
    // Gli alias dichiarati dal firmware (il DMA arriva con quell'identificativo), le sorgenti
    // degli interrupt dei chipset (IOAPIC, HPET) e i dispositivi delle regioni IVMD (senza
    // tabelle delle pagine si possono solo lasciare liberi).
    for id in 0..65536usize {
        if free[id] {
            for &(first, last, src) in &ivrs.aliases {
                if (first as usize..=last as usize).contains(&id) {
                    free[src as usize] = true;
                }
            }
        }
    }
    for &(_, _, id) in &ivrs.special {
        free[id as usize] = true;
    }
    for m in &ivrs.ivmd {
        for id in m.first..=m.last {
            free[id as usize] = true;
        }
    }
    if mode == Mode::Off {
        crate::info!("IOMMU AMD-Vi lasciata spenta (modo scelto: spento)");
        finish("AMD-Vi", mode, devices, &free, false, alloc::vec![String::from("spenta per scelta")]);
        return;
    }
    let mut lives = Vec::new();
    let mut logs = Vec::new();
    let mut report = Vec::new();
    for u in &ivrs.units {
        if u.segment != 0 {
            report.push(format!("{}: segmento {} non gestito", bdf(u.devid), u.segment));
            continue;
        }
        let base = u.base;
        if r64(base, CONTROL) == u64::MAX {
            report.push(format!("{}: registri non accessibili", bdf(u.devid)));
            continue;
        }
        let efr = match r64(base, EFR) {
            0 => u.efr,
            e => e,
        };
        let t0 = crate::arch::cpu::rdtsc();
        disable_unit(base);
        // Memoria dell'IOMMU: tabella dei dispositivi, comandi, eventi, semaforo e una tabella
        // delle pagine vuota per i dispositivi bloccati.
        let (Some(dt), Some(cmd), Some(evt), Some(sem), Some(empty)) = (
            crate::phys::alloc_zeroed((DEV_ENTRIES * 32) as u64, 2 << 20, None),
            crate::phys::alloc_zeroed(RING as u64, 4096, None),
            crate::phys::alloc_zeroed(RING as u64, 4096, None),
            crate::phys::alloc_zeroed(4096, 4096, None),
            crate::phys::alloc_zeroed(4096, 4096, None),
        ) else {
            report.push(format!("{}: memoria per le tabelle non disponibile", bdf(u.devid)));
            continue;
        };
        // Dispositivi liberi: nel modo protetto tabelle delle pagine (se si riesce a costruirle),
        // altrimenti senza traduzione (passthrough).
        let mut free_dte = DTE_V | DTE_TV | DTE_IR | DTE_IW;
        let mut how = "senza traduzione";
        if mode == Mode::Protected {
            let mine = [(dt, dt + (DEV_ENTRIES * 32) as u64), (cmd, cmd + RING as u64), (evt, evt + RING as u64), (sem, sem + 4096), (empty, empty + 4096)];
            // Le regioni IVMD del firmware restano raggiungibili.
            let mut ram: Vec<(u64, u64)> = ram.to_vec();
            ram.extend(ivrs.ivmd.iter().filter(|m| m.len > 0).map(|m| (m.start, m.start + m.len)));
            match build_tables(&ram, image, fb, &mine, Fmt::Amd, 4, (!vm, !vm)) {
                Ok(b) => {
                    free_dte |= DTE_MODE_4 | b.root;
                    TABLES_ON.store(true, Ordering::Relaxed);
                    how = "attraverso le tabelle delle pagine";
                    crate::info!("Tabelle delle pagine dei dispositivi: {}", b.text);
                    report.push(b.text);
                }
                Err(e) => {
                    crate::warn!("IOMMU: tabelle delle pagine non costruite ({}): DMA senza traduzione per i dispositivi usati", e);
                    report.push(format!("tabelle non costruite: {}", e));
                }
            }
        }
        let table = unsafe { core::slice::from_raw_parts_mut(dt as *mut u64, DEV_ENTRIES * 4) };
        let mut n_free = 0;
        for (id, f) in free.iter().enumerate() {
            if *f {
                table[id * 4] = free_dte;
                table[id * 4 + 1] = DOM_FREE;
                n_free += 1;
            } else {
                // Bloccato: senza permessi (IR = IW = 0, come il dominio bloccato di Linux) e
                // con una tabella delle pagine vuota, così ogni accesso è un errore di pagina
                // anche dove i permessi senza traduzione non bastano (QEMU li ignora).
                table[id * 4] = DTE_V | DTE_TV | DTE_MODE_4 | empty;
                table[id * 4 + 1] = DOM_BLOCKED;
            }
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        // Controllo come Linux (iommu_init_flags): flag della IVHD, accessi coerenti,
        // tempo massimo delle invalidazioni 1 s.
        let mut ctl = r64(base, CONTROL) & !(C_HT_TUN | C_PASSPW | C_RESPASSPW | C_ISOC | C_INV_TIMEOUT);
        if u.flags & 1 != 0 {
            ctl |= C_HT_TUN;
        }
        if u.flags & 2 != 0 {
            ctl |= C_PASSPW;
        }
        if u.flags & 4 != 0 {
            ctl |= C_RESPASSPW;
        }
        if u.flags & 8 != 0 {
            ctl |= C_ISOC;
        }
        ctl |= C_COHERENT | C_INV_TIMEOUT_1S;
        w64(base, CONTROL, ctl);
        w64(base, DEV_TABLE, dt | ((DEV_ENTRIES * 32 / 4096) as u64 - 1));
        w64(base, EXCL_BASE, 0);
        w64(base, EXCL_LIMIT, 0);
        w64(base, CMD_BUF, cmd | LEN_512);
        w32(base, CMD_HEAD, 0);
        w32(base, CMD_TAIL, 0);
        w64(base, EVT_BUF, evt | LEN_512);
        w32(base, EVT_HEAD, 0);
        w32(base, EVT_TAIL, 0);
        w32(base, STATUS, S_EVT_OVERFLOW);
        w64(base, CONTROL, r64(base, CONTROL) | C_CMDBUF | C_EVT_LOG);
        w64(base, CONTROL, r64(base, CONTROL) | C_IOMMU_EN);
        let mut l = Live { log: logs.len(), base, cmd, cmd_tail: 0, sem, seq: 0, evt, evt_head: 0 };
        let present: Vec<u16> = DEVICES.lock().iter().map(|d| d.0).collect();
        let flushed = flush_all(&mut l, efr, &present);
        let us = crate::arch::cpu::elapsed_us(t0);
        let info = format!("IVHD {:#x}", u.ivhd);
        if flushed {
            crate::ok!(
                "IOMMU AMD-Vi {} attiva in {} µs (modo {}): {} identificativi con accesso alla RAM {}, gli altri bloccati",
                bdf(u.devid),
                us,
                mode.name(),
                n_free,
                how
            );
            report.push(format!("{}: attiva", bdf(u.devid)));
            logs.push(UnitLog::new(bdf(u.devid), base, info, true));
            lives.push(l);
        } else {
            // Comandi non eseguiti: meglio spegnerla che lasciare cache incoerenti.
            disable_unit(base);
            crate::warn!(
                "IOMMU AMD-Vi {}: i comandi non vengono eseguiti (testa {:#x}, stato {:#x}): spenta",
                bdf(u.devid),
                r32(base, CMD_HEAD),
                r32(base, STATUS)
            );
            report.push(format!("{}: comandi non eseguiti, spenta", bdf(u.devid)));
            logs.push(UnitLog::new(bdf(u.devid), base, info, false));
        }
    }
    finish("AMD-Vi", mode, devices, &free, !lives.is_empty(), report);
    *UNITS.lock() = logs;
    *LIVE.lock() = lives;
}

fn event_text(e: [u32; 4]) -> (u16, String) {
    let code = e[1] >> 28;
    let id = e[0] as u16;
    let flags = (e[1] >> 16) & 0xfff;
    let addr = e[2] as u64 | (e[3] as u64) << 32;
    let what = match code {
        1 => String::from("voce della tabella dei dispositivi non valida"),
        2 => format!(
            "accesso {} rifiutato a {:#x}{}",
            if flags & 0x20 != 0 { "in scrittura" } else { "in lettura" },
            addr,
            if flags & 0x08 != 0 { " (interrupt)" } else { "" }
        ),
        3 => format!("errore hardware leggendo la tabella dei dispositivi a {:#x}", addr),
        4 => format!("errore hardware leggendo le tabelle delle pagine a {:#x}", addr),
        5 => format!("comando non valido a {:#x}", addr),
        6 => format!("errore hardware leggendo un comando a {:#x}", addr),
        7 => String::from("invalidazione della cache del dispositivo scaduta"),
        8 => format!("richiesta non valida a {:#x}", addr),
        c => format!("evento {} ({:#x} {:#x} {:#x} {:#x})", c, e[0], e[1], e[2], e[3]),
    };
    (id, what)
}

/// Dal ciclo principale: legge gli eventi nuovi.
pub(super) fn tick() {
    let Some(mut lives) = LIVE.try_lock() else { return };
    if lives.is_empty() {
        return;
    }
    let Some(mut logs) = UNITS.try_lock() else { return };
    for l in lives.iter_mut() {
        let Some(log) = logs.get_mut(l.log) else { continue };
        let base = l.base;
        let tail = r32(base, EVT_TAIL) % RING;
        let mut printed = 0;
        while l.evt_head != tail {
            let p = (l.evt + l.evt_head as u64) as *mut u32;
            let mut e = [0u32; 4];
            // La voce può arrivare in memoria dopo il puntatore: si aspetta un poco.
            for _ in 0..100 {
                for (i, v) in e.iter_mut().enumerate() {
                    *v = unsafe { read_volatile(p.add(i)) };
                }
                if e != [0; 4] {
                    break;
                }
                crate::arch::cpu::delay_us(1);
            }
            for i in 0..4 {
                unsafe { write_volatile(p.add(i), 0) };
            }
            l.evt_head = (l.evt_head + 16) % RING;
            let (id, text) = event_text(e);
            let fault = (e[1] >> 28 == 2).then(|| (e[2] as u64 | (e[3] as u64) << 32, (e[1] >> 16) & 0x20 != 0));
            log.record(id, &text, fault, &mut printed);
        }
        w32(base, EVT_HEAD, l.evt_head);
        let st = r32(base, STATUS);
        if st & S_EVT_OVERFLOW != 0 && st & S_EVT_RUN == 0 {
            // Registro pieno: l'IOMMU smette di scrivere finché non si riavvia la registrazione.
            log.overflows += 1;
            let ctl = r64(base, CONTROL);
            w64(base, CONTROL, ctl & !C_EVT_LOG);
            w32(base, STATUS, S_EVT_OVERFLOW);
            w64(base, CONTROL, ctl | C_EVT_LOG);
        }
    }
}
