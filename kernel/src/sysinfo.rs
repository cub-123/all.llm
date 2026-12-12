//! Informazioni di sistema raccolte all'avvio, mostrate dall'interfaccia web.

use alloc::string::String;
use spin::Mutex;

#[derive(Default, Clone)]
pub struct SysInfo {
    pub cpu: String,
    pub cpus: usize,
    pub cores_p: usize,
    pub cores_e: usize,
    pub simd: &'static str,
    pub ram_bytes: u64,
    pub free_bytes: u64,
    pub gflops: f64,
    pub mem_bw_gbs: f64,
    pub nic: String,
    pub link: String,
    pub gpus: String,
    pub gpu_list: alloc::vec::Vec<crate::gpu::GpuInfo>,
    pub firmware: String,
    pub boot_tsc: u64,
    /// Ora dell'avvio (secondi Unix, dall'orologio del firmware, considerato UTC).
    pub boot_unix: u64,
}

pub static INFO: Mutex<Option<SysInfo>> = Mutex::new(None);

pub fn update(f: impl FnOnce(&mut SysInfo)) {
    let mut g = INFO.lock();
    f(g.get_or_insert_with(SysInfo::default));
}

pub fn get() -> SysInfo {
    INFO.lock().clone().unwrap_or_default()
}

pub fn uptime_s() -> u64 {
    crate::arch::cpu::elapsed_us(get().boot_tsc) / 1_000_000
}

/// Giorni dal 1/1/1970 per una data del calendario gregoriano.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Secondi Unix attuali (ora del firmware all'avvio + tempo trascorso).
pub fn unix_now() -> u64 {
    let i = get();
    if i.boot_unix == 0 { uptime_s() } else { i.boot_unix + uptime_s() }
}

/// L'ora viene dalla rete (NTP) e non solo dall'orologio del firmware.
pub static TIME_FROM_NET: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Corregge l'ora di sistema (per esempio con l'ora letta via NTP).
pub fn set_unix_now(now: u64) {
    let up = uptime_s();
    update(|i| i.boot_unix = now.saturating_sub(up));
    TIME_FROM_NET.store(true, core::sync::atomic::Ordering::Relaxed);
}

/// Data e ora nel formato RFC 3339 (es. 2026-12-12T14:05:00Z).
pub fn rfc3339(secs: u64) -> String {
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    let s = secs % 86_400;
    alloc::format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, s / 3600, (s / 60) % 60, s % 60)
}
