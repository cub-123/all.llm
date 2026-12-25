//! Prova della memoria (RAM): scrive e rilegge schemi su tutta la memoria libera con
//! tutte le CPU, per controllare la stabilità dopo un cambio di frequenza, di tempi o
//! di tensione della RAM (XMP). Si chiede dalla rete (`POST /api/prova/memoria`) e
//! gira come lavoro del ciclo principale: fra un blocco e l'altro la rete resta servita.
//!
//! Ogni passaggio scrive prima tutti i blocchi e poi li rilegge tutti (fra scrittura e
//! lettura passano secondi: niente risultati dalla cache, e conta anche la ritenzione).
//! Schemi a turno: valore pseudocasuale dell'indirizzo, lo stesso invertito (ogni bit
//! passa da 0 a 1 e viceversa), l'indirizzo stesso (errori di indirizzamento) e il suo
//! inverso; il seme cambia ogni quattro passaggi.

use crate::arch::{cpu, perf, smp};
use alloc::{format, string::String, vec::Vec};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use spin::Mutex;

/// Stato per `GET /api/prova/memoria` (il gestore HTTP lo legge con `try_lock`).
pub static STATO: Mutex<String> = Mutex::new(String::new());
/// Prova chiesta o in corso: una sola alla volta.
pub static ATTIVA: AtomicBool = AtomicBool::new(false);

/// Memoria lasciata libera durante la prova (rete, pagina, allocazioni del kernel).
const MARGIN: u64 = 1 << 30;
const SIZES: [u64; 3] = [256 << 20, 16 << 20, 1 << 20];

static ERRORS: AtomicU64 = AtomicU64::new(0);
/// Bit sbagliati (OR di atteso ^ letto su tutti gli errori).
static BAD_BITS: AtomicU64 = AtomicU64::new(0);
/// Primi errori: (indirizzo, atteso, letto).
static FIRST: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline(always)]
fn pattern(pass: u64, addr: u64) -> u64 {
    let seed = (pass / 4).wrapping_mul(0x2545_f491_4f6c_dd1d);
    match pass % 4 {
        0 => splitmix(addr ^ seed),
        1 => !splitmix(addr ^ seed),
        2 => addr ^ seed,
        _ => !(addr ^ seed),
    }
}

/// Scrive (con scritture non temporali: niente letture per la proprietà della riga) o
/// controlla [start, end) con lo schema del passaggio.
fn fill(pass: u64, start: u64, end: u64) {
    let mut a = start;
    while a < end {
        unsafe { core::arch::x86_64::_mm_stream_si64(a as *mut i64, pattern(pass, a) as i64) };
        a += 8;
    }
    unsafe { core::arch::x86_64::_mm_sfence() };
}

fn check(pass: u64, start: u64, end: u64) {
    let mut a = start;
    let mut local = 0u64;
    while a < end {
        let got = unsafe { core::ptr::read_volatile(a as *const u64) };
        let want = pattern(pass, a);
        if got != want {
            local += 1;
            BAD_BITS.fetch_or(got ^ want, Ordering::Relaxed);
            if local <= 4 {
                let mut f = FIRST.lock();
                if f.len() < 16 {
                    f.push((a, want, got));
                }
            }
        }
        a += 8;
    }
    if local > 0 {
        ERRORS.fetch_add(local, Ordering::Relaxed);
    }
}

/// Divide un blocco fra le CPU (parti allineate a 64 byte).
fn on_all(block: (u64, u64), f: &(dyn Fn(u64, u64) + Sync)) {
    let n = smp::online() as u64;
    let part = (block.1 / n) & !63;
    smp::run_on_all(&|i| {
        let i = i as u64;
        let s = block.0 + i * part;
        let e = if i + 1 == n { block.0 + block.1 } else { s + part };
        f(s, e);
    });
}

fn set_state(s: String) {
    *STATO.lock() = s;
}

/// Lavoro del ciclo principale: prova per `secs` secondi sulla memoria libera.
pub fn run(secs: u64) {
    crate::section!("Prova della memoria");
    ERRORS.store(0, Ordering::Relaxed);
    BAD_BITS.store(0, Ordering::Relaxed);
    FIRST.lock().clear();
    // Tutta la memoria libera meno il margine, a blocchi grandi e poi più piccoli.
    let mut blocks: Vec<(u64, u64)> = Vec::new();
    let mut total = 0u64;
    for size in SIZES {
        while crate::phys::stats().0 >= MARGIN + size {
            match crate::phys::alloc(size, 1 << 20, None) {
                Some(a) => {
                    blocks.push((a, size));
                    total += size;
                }
                None => break,
            }
        }
    }
    blocks.sort_unstable();
    crate::info!(
        "{:.1} GiB in {} blocchi (da {:#x} a {:#x}), {} CPU, {} s",
        total as f64 / (1u64 << 30) as f64,
        blocks.len(),
        blocks.first().map_or(0, |b| b.0),
        blocks.last().map_or(0, |b| b.0 + b.1),
        smp::online(),
        secs
    );
    let t0 = cpu::rdtsc();
    let mut last_tick = 0u64;
    let mut last_line = 0u64;
    let mut err_shown = false;
    let (mut tmin, mut tmax) = (u32::MAX, 0u32);
    let mut pass = 0u64;
    let mut temp_now = None;
    // Fra un blocco e l'altro: rete, ventole e sensori (una volta al secondo).
    let mut between = |tmin: &mut u32, tmax: &mut u32, temp_now: &mut Option<u32>| {
        crate::net::poll();
        let s = cpu::elapsed_us(t0) / 1_000_000;
        if s != last_tick {
            last_tick = s;
            crate::amdgpu::tick();
            crate::nvidia::tick();
            *temp_now = perf::package_temp();
            if let Some(t) = *temp_now {
                *tmin = (*tmin).min(t);
                *tmax = (*tmax).max(t);
            }
        }
    };
    while cpu::elapsed_us(t0) < secs * 1_000_000 {
        for &b in &blocks {
            on_all(b, &|s, e| fill(pass, s, e));
            between(&mut tmin, &mut tmax, &mut temp_now);
        }
        for &b in &blocks {
            on_all(b, &|s, e| check(pass, s, e));
            between(&mut tmin, &mut tmax, &mut temp_now);
        }
        pass += 1;
        let el = cpu::elapsed_us(t0);
        let gbs = (2 * total * pass) as f64 / (el as f64 / 1e6) / 1e9;
        let temp = match temp_now {
            Some(t) => format!(", CPU {} °C (massimo {})", t, tmax),
            None => String::new(),
        };
        let errs = ERRORS.load(Ordering::Relaxed);
        let line = format!(
            "{} passaggi in {} s, {:.1} GB/s fra scrittura e lettura, {} errori{}",
            pass,
            el / 1_000_000,
            gbs,
            errs,
            temp
        );
        set_state(format!("in corso: {}", line));
        // Una riga al minuto nel registro (e subito al primo errore).
        let minute = el / 60_000_000;
        if minute != last_line || (errs > 0 && !err_shown) {
            last_line = minute;
            err_shown |= errs > 0;
            crate::info!("{}", line);
        }
    }
    for &(a, l) in &blocks {
        crate::phys::free(a, l);
    }
    let errs = ERRORS.load(Ordering::Relaxed);
    let secs_done = cpu::elapsed_us(t0) / 1_000_000;
    let temp = if tmax > 0 { format!(", temperatura della CPU da {} a {} °C", tmin, tmax) } else { String::new() };
    let summary = format!(
        "{:.1} GiB per {} s, {} passaggi, {} errori{}",
        total as f64 / (1u64 << 30) as f64,
        secs_done,
        pass,
        errs,
        temp
    );
    if errs == 0 {
        crate::ok!("Prova della memoria superata: {}", summary);
        set_state(format!("finita: {}", summary));
    } else {
        crate::warn!("Prova della memoria FALLITA: {}; bit sbagliati {:#018x}", summary, BAD_BITS.load(Ordering::Relaxed));
        for (a, w, g) in FIRST.lock().iter() {
            crate::info!("  {:#014x}: atteso {:#018x}, letto {:#018x} (bit {:#018x})", a, w, g, w ^ g);
        }
        set_state(format!("finita con errori: {}; bit sbagliati {:#018x}", summary, BAD_BITS.load(Ordering::Relaxed)));
    }
    ATTIVA.store(false, Ordering::Release);
}
