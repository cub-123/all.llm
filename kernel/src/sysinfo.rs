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
    pub firmware: String,
    pub boot_tsc: u64,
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
