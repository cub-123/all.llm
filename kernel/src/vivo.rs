//! Segno "vivo" sull'SSD: un blocco da 4 KiB nell'archivio (`impostazioni/vivo`, due copie
//! alternate con sequenza e CRC) con l'inizio dell'avvio, il kernel, l'ultimo istante noto,
//! il lavoro in corso e, alla fine, il motivo del riavvio o dello spegnimento ordinato. Si
//! scrive all'avvio, ogni 30 s e quando cambia il lavoro del ciclo principale (anche da
//! `net::poll`, durante una chat lunga). All'avvio successivo un segno senza motivo vuol dire
//! che l'avvio precedente è finito all'improvviso (reset della CPU come un triple fault,
//! corrente, tasto tenuto premuto): il registro e `GET /api/sistema` (`avvio_precedente`) lo
//! dicono, con l'ultimo lavoro. Il 01/01/2027 un riavvio così non aveva lasciato tracce.

use crate::arch::cpu;
use alloc::string::String;
use core::fmt::Write;
use core::sync::atomic::{AtomicBool, Ordering};

const NAME: &str = "impostazioni/vivo";
const BLK: u64 = 4096;
const MAGIC: &[u8; 8] = b"ALLMVIVO";
/// Secondi fra due segni senza cambi di lavoro.
const EVERY_S: u64 = 30;

struct State {
    /// Posizione del file nella partizione dati e pagina per il DMA.
    off: u64,
    page: u64,
    seq: u64,
    kernel: [u8; 64],
    kernel_n: usize,
    last_tsc: u64,
    /// Lavoro scritto l'ultima volta (puntatore della sorveglianza) e quando è cominciato.
    last_act: usize,
    act_tsc: u64,
}

static STATE: spin::Mutex<Option<State>> = spin::Mutex::new(None);
static READY: AtomicBool = AtomicBool::new(false);
static WRITING: AtomicBool = AtomicBool::new(false);
/// Motivo del prossimo riavvio o spegnimento (impostato da chi lo fa).
static REASON: spin::Mutex<Buf<200>> = spin::Mutex::new(Buf::new());
/// Avvio precedente (JSON per `/api/sistema`, vuoto se non si sa).
static PREVIOUS: spin::Mutex<String> = spin::Mutex::new(String::new());
static ENDED: AtomicBool = AtomicBool::new(false);

/// Testo in un buffer fisso (niente heap: serve anche dopo un'eccezione).
struct Buf<const N: usize> {
    b: [u8; N],
    n: usize,
}

impl<const N: usize> Buf<N> {
    const fn new() -> Self {
        Buf { b: [0; N], n: 0 }
    }
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.b[..self.n]).unwrap_or("")
    }
}

impl<const N: usize> Write for Buf<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        for c in s.chars() {
            let mut t = [0u8; 4];
            let e = c.encode_utf8(&mut t);
            if self.n + e.len() > N {
                break;
            }
            self.b[self.n..self.n + e.len()].copy_from_slice(e.as_bytes());
            self.n += e.len();
        }
        Ok(())
    }
}

/// Campi di un segno letto.
struct Mark {
    seq: u64,
    boot: u64,
    now: u64,
    up: u64,
    kernel: String,
    work: String,
    work_s: u64,
    end: String,
}

fn parse(b: &[u8]) -> Option<Mark> {
    if &b[0..8] != MAGIC || crate::disco::crc32(&b[20..BLK as usize]) != u32::from_le_bytes(b[16..20].try_into().ok()?) {
        return None;
    }
    let seq = u64::from_le_bytes(b[8..16].try_into().ok()?);
    let n = u16::from_le_bytes([b[20], b[21]]) as usize;
    let text = core::str::from_utf8(b.get(22..22 + n)?).ok()?;
    let mut m = Mark { seq, boot: 0, now: 0, up: 0, kernel: String::new(), work: String::new(), work_s: 0, end: String::new() };
    for l in text.lines() {
        let Some((k, v)) = l.split_once('=') else { continue };
        match k {
            "avvio" => m.boot = v.parse().unwrap_or(0),
            "ora" => m.now = v.parse().unwrap_or(0),
            "attivo" => m.up = v.parse().unwrap_or(0),
            "kernel" => m.kernel = String::from(v),
            "lavoro" => m.work = String::from(v),
            "da" => m.work_s = v.parse().unwrap_or(0),
            "fine" => m.end = String::from(v),
            _ => {}
        }
    }
    Some(m)
}

/// All'avvio, con l'archivio dell'SSD pronto: legge il segno dell'avvio precedente, lo
/// racconta nel registro e scrive quello di questo avvio.
pub fn start(kernel: &str) {
    if !crate::disco::archive_ready() {
        return;
    }
    let Some(page) = crate::phys::alloc(2 * BLK, 4096, None) else { return };
    let off = match crate::disco::archive_files(NAME).into_iter().find(|f| f.name == NAME && f.len == 2 * BLK) {
        Some(f) => f.off,
        None => {
            let made = (|| {
                let off = crate::disco::archive_reserve(2 * BLK)?;
                unsafe { core::ptr::write_bytes(page as *mut u8, 0, 2 * BLK as usize) };
                if let Err(e) = crate::disco::archive_write(off, page, 2 * BLK as usize).and_then(|_| crate::disco::archive_commit(NAME, off, 2 * BLK, [0; 32])) {
                    crate::disco::archive_cancel(off);
                    return Err(e);
                }
                Ok(off)
            })();
            match made {
                Ok(o) => o,
                Err(e) => {
                    crate::warn!("Segno \"vivo\" sull'SSD non creato: {}", e);
                    crate::phys::free(page, 2 * BLK);
                    return;
                }
            }
        }
    };
    // Il segno più recente delle due copie.
    let prev = crate::disco::archive_read(off, 0, page, 2 * BLK).ok().and_then(|_| {
        let b = unsafe { core::slice::from_raw_parts(page as *const u8, 2 * BLK as usize) };
        [parse(&b[..BLK as usize]), parse(&b[BLK as usize..])].into_iter().flatten().max_by_key(|m| m.seq)
    });
    let mut seq = 0;
    if let Some(p) = prev {
        seq = p.seq + 1;
        let date = |t: u64| if t > 0 { crate::sysinfo::rfc3339(t) } else { String::from("?") };
        let work = if p.work_s > 0 { alloc::format!("{} (da {} s)", p.work, p.work_s) } else { p.work.clone() };
        if p.end.is_empty() {
            crate::warn!(
                "Avvio precedente finito all'improvviso, senza riavvio né spegnimento ordinato (reset della CPU, corrente o tasto): kernel {}, avviato {}, ultimo segno {} dopo {} s, lavoro: {}",
                p.kernel,
                date(p.boot),
                date(p.now),
                p.up,
                work
            );
        } else {
            crate::info!("Avvio precedente: {} dopo {} s (kernel {}, lavoro: {})", p.end, p.up, p.kernel, work);
        }
        let esc = crate::net::http::json_escape;
        *PREVIOUS.lock() = alloc::format!(
            "{{\"inatteso\":{},\"fine\":\"{}\",\"kernel\":\"{}\",\"avvio\":{},\"ultimo_segno\":{},\"attivo_da_s\":{},\"lavoro\":\"{}\",\"lavoro_da_s\":{}}}",
            p.end.is_empty(),
            esc(&p.end),
            esc(&p.kernel),
            p.boot,
            p.now,
            p.up,
            esc(&p.work),
            p.work_s
        );
    }
    let mut kb = [0u8; 64];
    let kn = kernel.floor_char_boundary(64);
    kb[..kn].copy_from_slice(&kernel.as_bytes()[..kn]);
    let now = cpu::rdtsc();
    *STATE.lock() = Some(State {
        off,
        page,
        seq,
        kernel: kb,
        kernel_n: kn,
        last_tsc: now,
        last_act: 0,
        act_tsc: now,
    });
    READY.store(true, Ordering::Release);
    write(None, true);
}

/// Dal ciclo principale e da `net::poll`: un segno ogni 30 s o quando cambia il lavoro.
pub fn tick() {
    if !READY.load(Ordering::Acquire) {
        return;
    }
    let act = crate::sorveglianza::activity_id();
    let due = match STATE.try_lock() {
        Some(s) => s.as_ref().is_some_and(|s| {
            let gap = cpu::elapsed_us(s.last_tsc) / 1_000_000;
            gap >= EVERY_S || (act != s.last_act && gap >= 1)
        }),
        None => false,
    };
    if due && !crate::disco::busy() {
        write(None, false);
    }
}

/// Motivo del prossimo riavvio o spegnimento (chi lo fa lo dice prima).
pub fn set_reason(args: core::fmt::Arguments) {
    if let Some(mut r) = REASON.try_lock() {
        r.n = 0;
        let _ = r.write_fmt(args);
    }
}

/// Da `power::reboot`/`power::shutdown`: il segno con il motivo (`default` se nessuno l'ha
/// dato). Solo se nessuno tiene la memoria o il disco (dopo un'eccezione chi li teneva è
/// fermo per sempre).
pub fn end(default: &str) {
    if !READY.load(Ordering::Acquire) || ENDED.swap(true, Ordering::AcqRel) {
        return;
    }
    if crate::mem::busy() || crate::phys::busy() || crate::disco::busy() {
        return;
    }
    let mut why: Buf<200> = Buf::new();
    match REASON.try_lock() {
        Some(r) if r.n > 0 => {
            let _ = why.write_str(r.as_str());
        }
        _ => {
            let _ = why.write_str(default);
        }
    }
    write(Some(why.as_str()), true);
}

/// Scrive il segno (con `end` come motivo della fine) nella copia dopo l'ultima.
fn write(end: Option<&str>, flush: bool) {
    if WRITING.swap(true, Ordering::AcqRel) {
        return;
    }
    let mut g = match STATE.try_lock() {
        Some(g) => g,
        None => {
            WRITING.store(false, Ordering::Release);
            return;
        }
    };
    if let Some(s) = g.as_mut() {
        let act = crate::sorveglianza::activity_id();
        if act != s.last_act {
            s.last_act = act;
            s.act_tsc = cpu::rdtsc();
        }
        // L'inizio si ricalcola a ogni segno: all'avvio l'ora è quella del firmware (spesso
        // l'ora locale presa per UTC), poi arriva quella della rete.
        let up = crate::sysinfo::uptime_s();
        let now = crate::sysinfo::unix_now();
        let mut t: Buf<3000> = Buf::new();
        let _ = write!(
            t,
            "avvio={}\nkernel={}\nora={}\nattivo={}\nlavoro={}\n",
            now.saturating_sub(up),
            core::str::from_utf8(&s.kernel[..s.kernel_n]).unwrap_or(""),
            now,
            up,
            crate::sorveglianza::activity_text()
        );
        if act != 0 {
            let _ = write!(t, "da={}\n", cpu::elapsed_us(s.act_tsc) / 1_000_000);
        }
        let _ = write!(t, "fine={}\n", end.unwrap_or(""));
        let b = unsafe { core::slice::from_raw_parts_mut(s.page as *mut u8, BLK as usize) };
        b.fill(0);
        b[0..8].copy_from_slice(MAGIC);
        b[8..16].copy_from_slice(&s.seq.to_le_bytes());
        b[20..22].copy_from_slice(&(t.n as u16).to_le_bytes());
        b[22..22 + t.n].copy_from_slice(&t.b[..t.n]);
        let crc = crate::disco::crc32(&b[20..]);
        b[16..20].copy_from_slice(&crc.to_le_bytes());
        let at = s.off + (s.seq % 2) * BLK;
        let ok = crate::disco::archive_write(at, s.page, BLK as usize).and_then(|_| if flush { crate::disco::archive_flush() } else { Ok(()) });
        if ok.is_ok() {
            s.seq += 1;
        }
        s.last_tsc = cpu::rdtsc();
    }
    drop(g);
    WRITING.store(false, Ordering::Release);
}

/// Avvio precedente per `GET /api/sistema` (JSON, `null` se non si sa).
pub fn previous_json() -> String {
    match PREVIOUS.try_lock() {
        Some(p) if !p.is_empty() => p.clone(),
        _ => String::from("null"),
    }
}
