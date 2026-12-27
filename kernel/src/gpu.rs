//! GPU: riconoscimento e lettura delle informazioni di base, in sola lettura.
//!
//! I driver GPU arriveranno nelle fasi 5 (NVIDIA) e 6 (AMD); per ora si
//! leggono solo pochi registri documentati dai driver liberi di Linux
//! (nouveau, amdgpu), per sapere quanta VRAM c'è. Ogni valore viene accettato
//! solo se plausibile; se la scheda è spenta (per esempio la GPU dedicata di
//! un portatile) i registri restituiscono 0xffffffff e la VRAM resta "da rilevare".

use crate::pci::{self, Pci, PciDevice};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::read_volatile;

#[derive(Clone)]
pub struct GpuInfo {
    pub name: String,
    pub family: &'static str,
    pub vendor: u16,
    pub device: u16,
    pub pci: String,
    /// VRAM in byte (0 = non rilevata; per le integrate la memoria è la RAM).
    pub vram: u64,
    pub integrated: bool,
    pub note: &'static str,
    /// La nota in inglese (campo "stato_en" della pagina).
    pub note_en: &'static str,
    /// Valori grezzi letti (per la diagnosi e per i driver futuri).
    pub diag: String,
    /// Il firmware ha attivato la scheda (decodifica della memoria accesa).
    pub active: bool,
}

fn known_name(vendor: u16, device: u16) -> Option<&'static str> {
    Some(match (vendor, device) {
        (0x10de, 0x1e82) | (0x10de, 0x1e87) => "NVIDIA GeForce RTX 2080",
        (0x10de, 0x1e81) => "NVIDIA GeForce RTX 2080 SUPER",
        (0x10de, 0x1e04) | (0x10de, 0x1e07) => "NVIDIA GeForce RTX 2080 Ti",
        (0x10de, 0x13c0) => "NVIDIA GeForce GTX 980",
        (0x10de, 0x13c2) => "NVIDIA GeForce GTX 970",
        (0x10de, 0x17c2) => "NVIDIA GeForce GTX TITAN X",
        (0x10de, 0x17c8) => "NVIDIA GeForce GTX 980 Ti",
        (0x10de, 0x2204) => "NVIDIA GeForce RTX 3090",
        (0x10de, 0x2684) => "NVIDIA GeForce RTX 4090",
        (0x10de, 0x2b85) => "NVIDIA GeForce RTX 5090",
        (0x10de, 0x2c02) => "NVIDIA GeForce RTX 5080",
        (0x10de, 0x2c59) => "NVIDIA GeForce RTX 5080 Laptop",
        (0x1002, 0x67df) => "AMD Radeon RX 470/480/570/580",
        (0x1002, 0x6fdf) => "AMD Radeon RX 580 2048SP",
        (0x1002, 0x744c) => "AMD Radeon RX 7900 XT/XTX",
        (0x8086, 0x7d67) => "Intel Arc (Arrow Lake, integrata)",
        _ => return None,
    })
}

fn mmio32(base: u64, off: u64) -> u32 {
    unsafe { read_volatile((base + off) as *const u32) }
}

/// Valore letto da un registro NVIDIA che esiste (0xbadf.... = errore del bus interno,
/// 0xffffffff = scheda che non risponde).
fn nv_ok(v: u32) -> bool {
    v != 0xffff_ffff && v & 0xfff0_0000 != 0xbad0_0000
}

/// VRAM delle Maxwell GM20x (GTX 900, chipset 0x120-0x12f in PMC_BOOT_0), come nouveau
/// (gf100_ram_ctor con gm107_ram_probe_fbp e gm200_ram_probe_fbp_amount): per ogni FBP
/// acceso (0x022438 FBP, 0x021d38 spenti) e ogni sua FBPA non disattivata (0x022458 per
/// FBP, 0x021c14 disattivate) i MiB in 0x11020c + FBPA · 0x1000.
fn nvidia_vram_gm200(bar0: u64) -> u64 {
    let fbps = mmio32(bar0, 0x022438);
    let fbpas = mmio32(bar0, 0x022458);
    let fbpao = mmio32(bar0, 0x021c14);
    let off = mmio32(bar0, 0x021d38);
    if !(nv_ok(fbps) && nv_ok(fbpas) && nv_ok(fbpao) && nv_ok(off)) || !(1..=16).contains(&fbps) || !(1..=4).contains(&fbpas) {
        return 0;
    }
    let mut mib = 0u64;
    for fbp in 0..fbps {
        if off & (1 << fbp) != 0 {
            continue;
        }
        for k in 0..fbpas {
            let fbpa = fbp * fbpas + k;
            if fbpa >= 32 || fbpao & (1 << fbpa) != 0 {
                continue;
            }
            let v = mmio32(bar0, 0x11020c + fbpa as u64 * 0x1000);
            if !nv_ok(v) || v > 16384 {
                return 0;
            }
            mib += v as u64;
        }
    }
    mib << 20
}

/// VRAM di una GPU NVIDIA dai registri del BAR0 (come nouveau).
fn nvidia_vram(bar0: u64, device: u16) -> u64 {
    let chipset = (mmio32(bar0, 0) >> 20) & 0x1ff;
    if (0x120..=0x12f).contains(&chipset) {
        return nvidia_vram_gm200(bar0);
    }
    let ampere_or_later = device >= 0x2200 && !(0x2320..=0x234f).contains(&device);
    if ampere_or_later {
        // GA102 e successive: MiB in 0x1183a4.
        let v = mmio32(bar0, 0x1183a4);
        if v == 0xffff_ffff { 0 } else { (v as u64) << 20 }
    } else {
        // Da Pascal a Turing: 0x100ce0 = (mantissa << scala), con riduzione per ECC.
        let d = mmio32(bar0, 0x100ce0);
        if d == 0xffff_ffff {
            return 0;
        }
        let lmag = ((d & 0x3f0) >> 4) as u64;
        let lsca = (d & 0xf) as u64;
        let size = lmag << (lsca + 20);
        if d & 0x4000_0000 != 0 { size / 16 * 15 } else { size }
    }
}

/// VRAM di una GPU AMD GCN (Polaris e simili): CONFIG_MEMSIZE nel BAR5, in MiB.
fn amd_vram(bar5: u64) -> u64 {
    let v = mmio32(bar5, 0x150a * 4);
    if v == 0xffff_ffff { 0 } else { (v as u64) << 20 }
}

/// Esamina le GPU trovate sul bus PCI.
pub fn probe(bus: &Pci, devices: &[PciDevice]) -> Vec<GpuInfo> {
    let mut out = Vec::new();
    for d in devices.iter().filter(|d| d.class == 0x03) {
        let cmd = bus.read32(d.segment, d.bus, d.dev, d.func, 0x04);
        let mem_on = cmd & 0x2 != 0 && cmd != 0xffff_ffff;
        let mut diag = format!("comando PCI {:#06x}", cmd & 0xffff);
        let (family, mut vram, integrated) = match d.vendor {
            0x10de => {
                let bar0 = d.bars[0];
                let v = if mem_on && d.bar_io & 1 == 0 && bar0 != 0 {
                    diag += &format!(
                        ", BAR0 {:#x}, PMC_BOOT_0 {:#010x}, 0x100ce0 {:#010x}, 0x1183a4 {:#010x}",
                        bar0,
                        mmio32(bar0, 0),
                        mmio32(bar0, 0x100ce0),
                        mmio32(bar0, 0x1183a4)
                    );
                    nvidia_vram(bar0, d.device)
                } else {
                    diag += ", memoria non abilitata: registri non letti";
                    0
                };
                (pci::nvidia_arch(d.device), v, false)
            }
            0x1002 => {
                let gcn = matches!(d.device, 0x67c0..=0x67ff | 0x6fdf | 0x6980..=0x699f | 0x6860..=0x687f);
                let v = if gcn && mem_on && d.bar_io & (1 << 5) == 0 && d.bars[5] != 0 {
                    diag += &format!(", BAR5 {:#x}, CONFIG_MEMSIZE {:#010x}", d.bars[5], mmio32(d.bars[5], 0x150a * 4));
                    amd_vram(d.bars[5])
                } else {
                    diag += ", registri non letti";
                    0
                };
                (pci::amd_arch(d.device), v, false)
            }
            0x8086 => ("Intel integrata", 0, true),
            _ => ("", 0, false),
        };
        // Valori fuori misura (registro diverso su un'architettura nuova): meglio non mostrarli.
        if !(256u64 << 20..=512u64 << 30).contains(&vram) {
            vram = 0;
        }
        let name = known_name(d.vendor, d.device)
            .map(String::from)
            .unwrap_or_else(|| format!("{} {:04x}", pci::vendor_name(d.vendor), d.device));
        let (note, note_en) = if integrated {
            ("usa la RAM di sistema", "uses the system RAM")
        } else if d.vendor == 0x10de && !pci::nvidia_supported(d.device) {
            (
                "non supportata dal driver di all.llm (serve una RTX 20xx o più recente)",
                "not supported by the all.llm driver (an RTX 20xx or newer is needed)",
            )
        } else if d.vendor == 0x10de || d.vendor == 0x1002 {
            ("driver di all.llm non avviato: l'inferenza usa la CPU", "all.llm driver not started: inference runs on the CPU")
        } else {
            ("non supportata", "not supported")
        };
        out.push(GpuInfo {
            name,
            family,
            vendor: d.vendor,
            device: d.device,
            pci: format!("{:02x}:{:02x}.{}", d.bus, d.dev, d.func),
            vram,
            integrated,
            note,
            note_en,
            diag,
            active: mem_on,
        });
    }
    out
}

pub fn json(gpus: &[GpuInfo]) -> String {
    let items: Vec<String> = gpus
        .iter()
        .map(|g| {
            // VRAM usata e sensori: noti solo per le GPU governate dal driver di all.llm (per
            // la NVIDIA una sola scheda, quella del driver: le altre restano come all'avvio).
            let nv = if g.vendor == 0x10de && crate::nvidia::driver_pci().as_deref() == Some(g.pci.as_str()) {
                crate::nvidia::page_info()
            } else {
                None
            };
            let amd_driver = g.vendor == 0x1002 && crate::amdgpu::is_driver_pci(&g.pci);
            // Con il driver avviato la scheda è attiva e la VRAM la dice il driver (GSP-RM o
            // i registri: le schede AMD attivate da all.llm all'avvio non l'avevano ancora).
            let (vram, active) = match (&nv, amd_driver) {
                (Some(n), _) if n.vram_total > 0 => (n.vram_total, true),
                (_, true) => (crate::amdgpu::vram_total(&g.pci).unwrap_or(g.vram), true),
                _ => (g.vram, g.active),
            };
            let used = match (g.vendor, &nv) {
                (0x1002, _) if amd_driver => crate::amdgpu::vram_used(&g.pci).unwrap_or((0, 0)),
                (0x10de, Some(n)) => match n.vram_free {
                    Some(free) if vram > free => (vram - free, n.vram_model),
                    _ => (0, 0),
                },
                _ => (0, 0),
            };
            let sensors = match (g.vendor, &nv) {
                (0x1002, _) => crate::amdgpu::sensors_json(&g.pci),
                (0x10de, Some(n)) => n.sensors.clone(),
                _ => None,
            };
            let (state, state_en) = match (g.vendor, &nv) {
                (0x1002, _) if amd_driver => (crate::amdgpu::summary(&g.pci), crate::amdgpu::summary_en(&g.pci)),
                (0x10de, Some(n)) => (Some(n.state.clone()), Some(n.state_en.clone())),
                _ => (None, None),
            };
            // Nomi delle famiglie: sigle, tranne due.
            let family_en = match g.family {
                "Intel integrata" => "Intel integrated",
                "famiglia non riconosciuta" => "unrecognized family",
                f => f,
            };
            format!(
                "{{\"nome\":\"{}\",\"famiglia\":\"{}\",\"pci\":\"{}\",\"id\":\"{:04x}:{:04x}\",\"vram_byte\":{},\"vram_usata_byte\":{},\"vram_modello_byte\":{},\
                 \"integrata\":{},\"attiva\":{},\"stato\":\"{}\",\"stato_en\":\"{}\",\"famiglia_en\":\"{}\",\"sensori\":{}}}",
                crate::net::http::json_escape(&g.name),
                g.family,
                g.pci,
                g.vendor,
                g.device,
                vram,
                used.0,
                used.1,
                g.integrated,
                active,
                crate::net::http::json_escape(&state.unwrap_or_else(|| String::from(g.note))),
                crate::net::http::json_escape(&state_en.unwrap_or_else(|| String::from(g.note_en))),
                family_en,
                sensors.unwrap_or_else(|| String::from("null"))
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}
