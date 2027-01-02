//! all.llm — sistema operativo AI che si avvia direttamente dal firmware UEFI.
//!
//! Fase 0: avvio, rilevamento dell'hardware, uscita dal firmware e presa in
//! carico della macchina (GDT/IDT proprie). Nessun Linux, nessuna libc.

#![no_std]
#![no_main]

extern crate alloc;

#[macro_use]
mod console;
mod accessi;
mod app;
mod programmi;
mod secureboot;
mod fat32;
mod acpi;
mod amdgpu;
mod nvidia;
mod atom;
mod disco;
mod ai;
mod arch;
mod drivers;
mod efi;
mod gpu;
mod iommu;
mod json;
mod lingua;
mod mem;
mod net;
mod paging;
mod pci;
mod phys;
mod power;
mod prova_memoria;
mod riposo;
mod sha256;
mod smbios;
mod sorveglianza;
mod vivo;
mod simd;
mod sysinfo;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use arch::cpu::{self, CpuInfo};
use core::fmt::Write;
use drivers::font::{self, Font};
use drivers::framebuffer::{FbConsole, FrameBufferInfo, PixelLayout};
use spin::Once;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Pile del kernel dopo l'uscita dal firmware (quella del firmware sta in
/// memoria "boot services" che in seguito verrà riutilizzata).
const KERNEL_STACK_SIZE: usize = 1024 * 1024;

/// Dati raccolti durante l'avvio e usati dopo ExitBootServices.
struct BootState {
    boot_tsc: u64,
    cpu: CpuInfo,
    cpus: usize,
    status_left: String,
    exit_map: (*const u8, usize, usize),
    /// Prova del gestore eccezioni (file `\allm\test-eccezione` sulla chiavetta).
    test_exception: bool,
    /// Modalità prova: secondi dopo i quali riavviare (file `\allm\riavvio-automatico`).
    auto_reboot_s: Option<u64>,
    /// Tabella DMAR (IOMMU Intel VT-d): unità da spegnere dopo ExitBootServices se il firmware
    /// le lascia attive, poi da attivare con le tabelle di all.llm.
    dmar: Option<iommu::intel::Dmar>,
    /// Tabella IVRS (IOMMU AMD-Vi), da attivare dopo ExitBootServices.
    ivrs: Option<iommu::amd::Ivrs>,
    /// Tutti i dispositivi PCI (per l'IOMMU: chi può fare DMA).
    pci_devices: Vec<pci::PciDevice>,
    /// Immagine di all.llm in memoria (inizio, byte): codice e costanti in sola lettura per i dispositivi.
    image: Option<(u64, u64)>,
    /// ID APIC delle CPU (dalla MADT), per avviare i processori secondari.
    apic_ids: Vec<u32>,
    /// Buffer per misurare la banda di memoria (indirizzo, byte).
    bw_buf: Option<(u64, usize)>,
    /// Framebuffer (inizio, fine), da mappare in write-combining.
    fb_range: Option<(u64, u64)>,
    /// La console di rete parte dopo ExitBootServices (l'IOMMU del firmware blocca il DMA).
    netconsole_deferred: bool,
    /// Controller NVMe e accesso PCI, per il driver dopo l'uscita dal firmware.
    nvme_devs: Vec<pci::PciDevice>,
    ecam: Vec<acpi::EcamRegion>,
}

unsafe impl Send for BootState {}
unsafe impl Sync for BootState {}

static BOOT: Once<BootState> = Once::new();


#[unsafe(no_mangle)]
pub extern "efiapi" fn efi_main(image: efi::Handle, st: *mut efi::SystemTable) -> efi::Status {
    let boot_tsc = cpu::rdtsc();
    unsafe { efi::init(image, st) };
    let has_serial = console::init_serial();
    efi::disable_watchdog();
    mem::init_heap();
    console::start_capture();
    let screen = setup_framebuffer();
    let fb_range = screen.map(|s| s.4);

    kprintln!("\x1b[1;97mall.llm {}\x1b[0m - sistema operativo AI senza sistema operativo", VERSION);
    kprintln!("\x1b[90mFase 0: avvio UEFI, rilevamento hardware, presa in carico della macchina\x1b[0m");

    // --- Firmware ---
    section!("Firmware");
    let (umaj, umin) = efi::uefi_revision();
    ok!("UEFI {}.{} - {} (rev. {:#x})", umaj, umin / 10, efi::firmware_vendor(), efi::firmware_revision());
    secureboot::read_state();
    info!("{}", secureboot::state().1);
    // Scheda madre, BIOS e moduli di memoria dalle tabelle SMBIOS.
    let smb = smbios::read();
    match &smb {
        Some(s) => ok!(
            "Scheda madre: {} - BIOS {} (SMBIOS {}.{})",
            if s.board.trim().is_empty() { "sconosciuta" } else { s.board.trim() },
            s.bios,
            s.version.0,
            s.version.1
        ),
        None => info!("Tabelle SMBIOS non trovate: scheda madre e moduli di memoria sconosciuti"),
    }
    if let Some(t) = efi::get_time() {
        info!("Data e ora: {:02}/{:02}/{} {:02}:{:02}:{:02}", t.day, t.month, t.year, t.hour, t.minute, t.second);
        let days = sysinfo::days_from_civil(t.year as i64, t.month as u32, t.day as u32);
        let unix = days * 86_400 + t.hour as i64 * 3600 + t.minute as i64 * 60 + t.second as i64;
        sysinfo::update(|i| i.boot_unix = unix.max(0) as u64);
    }
    match screen {
        Some((w, h, fw, fh, _)) => ok!("Schermo {}x{} pixel, font {}x{}", w, h, fw, fh),
        None => warn!("Nessun framebuffer grafico: uso solo la seriale"),
    }
    if has_serial {
        ok!("Porta seriale COM1 attiva (115200 baud)");
    } else {
        info!("Porta seriale COM1 assente");
    }
    // Installato su SSD: eventuale kernel aggiornato nei posti della partizione sistema.
    let boot_info = disco::chain_boot();
    match boot_info.slot {
        Some(s) => ok!(
            "Kernel avviato dal posto {} dell'SSD{}",
            ["A (definitivo)", "B (prova)"][s],
            boot_info.prova_secondi.map(|t| format!(", riavvio automatico dopo {} s", t)).unwrap_or_default()
        ),
        None if boot_info.installed => ok!("Kernel di base dell'SSD"),
        None => {}
    }
    disco::set_boot_info(boot_info.clone());

    // --- CPU ---
    section!("Processore");
    let mut cpu_info = cpu::detect();
    cpu::enable_simd(&mut cpu_info);
    let tsc_hz = cpu::calibrate_tsc(efi::stall_us);
    ok!("{} ({})", if cpu_info.brand.is_empty() { "CPU sconosciuta" } else { &cpu_info.brand }, cpu_info.vendor);
    info!(
        "Famiglia {:#x}, modello {:#x}, stepping {} - indirizzi fisici a {} bit",
        cpu_info.family, cpu_info.model, cpu_info.stepping, cpu_info.phys_addr_bits
    );
    info!("Frequenza TSC: {:.0} MHz{}", tsc_hz as f64 / 1e6, if cpu_info.features.invariant_tsc { " (invariante)" } else { "" });
    let f = &cpu_info.features;
    let mut feats = String::new();
    for (on, name) in [
        (f.sse42, "SSE4.2"),
        (f.avx, "AVX"),
        (f.avx2, "AVX2"),
        (f.fma, "FMA"),
        (f.f16c, "F16C"),
        (f.avx_vnni, "AVX-VNNI"),
        (f.avx512f, "AVX-512F"),
        (f.avx512bw, "AVX-512BW"),
        (f.avx512vnni, "AVX-512VNNI"),
        (f.avx512bf16, "AVX-512BF16"),
        (f.amx, "AMX"),
        (f.page1gb, "pagine 1G"),
        (f.x2apic, "x2APIC"),
        (f.hypervisor, "macchina virtuale"),
    ] {
        if on {
            let _ = write!(feats, "{} ", name);
        }
    }
    info!("Funzioni: {}", feats.trim_end());
    let level = simd::best_level(&cpu_info);
    ok!("Unità vettoriali attivate: {}", level.name());
    if let Some(d) = sha256::self_test() {
        warn!("SHA-256: autoverifica fallita già prima dell'uscita dal firmware ({})", d);
    }
    let mut image = None;
    if let Some(li) = efi::handle_protocol::<efi::LoadedImage>(efi::image_handle(), &efi::LOADED_IMAGE_GUID) {
        let (base, size) = unsafe { ((*li).image_base as u64, (*li).image_size) };
        info!("Immagine di all.llm in memoria: {:#x}-{:#x} ({} KiB)", base, base + size, size / 1024);
        image = Some((base, size));
        sorveglianza::set_image(base, size);
    }

    // --- Memoria ---
    section!("Memoria");
    let map = efi::memory_map();
    let ms = mem::summarize(map.iter());
    ok!("RAM utilizzabile: {} (indirizzo massimo {:#x})", mem::human(ms.usable), ms.highest_ram);
    info!(
        "libera {} - boot services {} - all.llm {} - runtime {} - ACPI {}",
        mem::human(ms.conventional),
        mem::human(ms.boot_services),
        mem::human(ms.loader),
        mem::human(ms.runtime),
        mem::human(ms.acpi)
    );
    info!("{} regioni nella mappa UEFI (dettaglio nel file di registro)", ms.regions);
    if let Some(s) = &smb {
        let used: Vec<&smbios::Dimm> = s.dimms.iter().filter(|d| d.size_mb > 0).collect();
        let total: u64 = used.iter().map(|d| d.size_mb).sum();
        info!("Moduli di memoria: {} in {} slot, {} GiB in tutto", used.len(), s.dimms.len(), total / 1024);
        for d in &s.dimms {
            let name = if d.bank.is_empty() { d.locator.clone() } else { format!("{} ({})", d.locator, d.bank) };
            if d.size_mb == 0 {
                info!("  {}: vuoto", name);
            } else {
                let mut l = format!("  {}: {} GiB {}", name, d.size_mb / 1024, d.kind);
                if d.speed > 0 || d.configured > 0 {
                    l.push_str(&format!(" - massimo {} MT/s, in uso {} MT/s", d.speed, d.configured));
                }
                let who = format!("{} {}", d.maker, d.part);
                if !who.trim().is_empty() {
                    l.push_str(&format!(" - {}", who.trim()));
                }
                info!("{}", l.trim_end());
            }
        }
    }
    log_memory_map_to_file(&map);

    // --- ACPI ---
    section!("ACPI");
    let rsdp = efi::config_table(&efi::ACPI_20_TABLE_GUID).or_else(|| efi::config_table(&efi::ACPI_10_TABLE_GUID));
    let acpi_info = match rsdp.map(|p| acpi::parse(p as u64)) {
        Some(Ok(a)) => {
            ok!("ACPI rev. {} - OEM \"{}\" - {} tabelle", a.revision, a.oem_id, a.tables.len());
            let names: Vec<String> = a.tables.iter().map(|(s, _)| acpi::sig_str(s)).collect();
            info!("Tabelle: {}", names.join(" "));
            ok!(
                "{} CPU logiche attive{} - APIC locale a {:#x}",
                a.cpu_apic_ids.len(),
                if a.cpus_online_capable > 0 { format!(" (+{} attivabili)", a.cpus_online_capable) } else { String::new() },
                a.lapic_address
            );
            for io in &a.io_apics {
                info!("IOAPIC {} a {:#x} (GSI da {})", io.id, io.address, io.gsi_base);
            }
            for e in &a.ecam {
                info!("PCIe ECAM: segmento {} bus {}-{} a {:#x}", e.segment, e.bus_start, e.bus_end, e.base);
            }
            if let Some(s) = a.sleep {
                power::set_acpi_sleep(s);
                info!(
                    "Spegnimento ACPI: PM1a {:#x}{}, SLP_TYP {}/{}",
                    s.pm1a,
                    if s.pm1b != 0 { format!(", PM1b {:#x}", s.pm1b) } else { String::new() },
                    s.slp_typ_a,
                    s.slp_typ_b
                );
            } else {
                warn!("Spegnimento ACPI non disponibile (_S5_ non trovato nel DSDT)");
            }
            if let Some(r) = a.reset {
                power::set_acpi_reset(r);
                info!(
                    "Reset ACPI: {} {:#x} <- {:#x}",
                    if r.space == 1 { "porta" } else { "memoria" },
                    r.address,
                    r.value
                );
            }
            Some(a)
        }
        Some(Err(e)) => {
            warn!("Tabelle ACPI non valide: {}", e);
            None
        }
        None => {
            warn!("Il firmware non fornisce tabelle ACPI");
            None
        }
    };
    let cpus = acpi_info.as_ref().map(|a| a.cpu_apic_ids.len()).unwrap_or(1).max(1);

    // --- PCI ---
    section!("Dispositivi PCI");
    let ecam = acpi_info.as_ref().map(|a| a.ecam.clone()).unwrap_or_default();
    let bus = pci::Pci::new(&ecam);
    let devices = bus.enumerate();
    ok!("{} dispositivi trovati (accesso {})", devices.len(), if bus.uses_ecam() { "PCIe ECAM" } else { "porte legacy" });
    for d in &devices {
        let mut line = format!(
            "{:02x}:{:02x}.{} {:04x}:{:04x} {:<28} {}",
            d.bus,
            d.dev,
            d.func,
            d.vendor,
            d.device,
            pci::class_name(d.class, d.subclass, d.prog_if),
            pci::vendor_name(d.vendor)
        );
        if d.class == 0x03 {
            match d.vendor {
                0x10de => line += &format!(" - {}", pci::nvidia_arch(d.device)),
                0x1002 => line += &format!(" - {}", pci::amd_arch(d.device)),
                _ => {}
            }
        }
        kprintln!("    {}", line.trim_end());
        if let Some(note) = pci::support_note(d) {
            kprintln!("               \x1b[90m-> {}\x1b[0m", note);
        }
    }
    let gpus = gpu::probe(&bus, &devices);
    for g in &gpus {
        let vram = if g.integrated {
            String::from("memoria condivisa con la RAM")
        } else if g.vram > 0 {
            format!("VRAM {} (letta dai registri)", mem::human(g.vram))
        } else if !g.active {
            String::from("VRAM da rilevare: scheda non attivata dal firmware (lo farà il driver)")
        } else {
            String::from("VRAM da rilevare: registro non ancora noto per questa famiglia")
        };
        ok!("GPU {} {} - {} - {}", g.pci, g.name, vram, g.note);
        info!("{}", g.diag);
    }
    let gpu_list = gpus.clone();
    sysinfo::update(move |i| i.gpu_list = gpu_list);
    let count = |pred: &dyn Fn(&pci::PciDevice) -> bool| devices.iter().filter(|d| pred(d)).count();
    let gpus_nv = count(&|d| d.vendor == 0x10de && d.class == 0x03);
    let gpus_amd = count(&|d| d.vendor == 0x1002 && d.class == 0x03);
    let nics = count(&|d| d.class == 0x02);
    let nvme = count(&|d| d.class == 0x01 && d.subclass == 0x08);
    let xhci = count(&|d| d.class == 0x0c && d.subclass == 0x03 && d.prog_if == 0x30);

    // --- IOMMU ---
    let dmar = acpi_info.as_ref().and_then(|a| a.dmar).map(iommu::intel::parse_dmar);
    if dmar.is_some() || acpi_info.as_ref().is_some_and(|a| a.ivrs.is_some()) {
        section!("IOMMU");
    }
    if let Some(d) = &dmar {
        for u in &d.drhd {
            info!("{}", iommu::intel::describe(u));
        }
        info!(
            "DMAR: indirizzi dell'host a {} bit, {} unità, {} regioni riservate (RMRR){}{}",
            d.haw,
            d.drhd.len(),
            d.rmrr.len(),
            if d.flags & 1 != 0 { ", rimappatura degli interrupt" } else { "" },
            if d.flags & 4 != 0 { ", il firmware chiede la protezione DMA" } else { "" }
        );
        for r in &d.rmrr {
            info!("  RMRR {:#x}-{:#x} per {} dispositivi", r.base, r.limit, r.scope.len());
        }
    }
    let ivrs = acpi_info.as_ref().and_then(|a| a.ivrs).map(iommu::amd::parse_ivrs);
    if let Some(i) = &ivrs {
        for u in &i.units {
            info!("{}", iommu::amd::describe(u));
        }
        let aliases: Vec<String> = i
            .aliases
            .iter()
            .map(|(a, b, s)| if a == b { format!("{} → {}", iommu::bdf(*a), iommu::bdf(*s)) } else { format!("{}-{} → {}", iommu::bdf(*a), iommu::bdf(*b), iommu::bdf(*s)) })
            .collect();
        info!(
            "IVRS (IVinfo {:#x}{}): {} intervalli di dispositivi, alias {}, {} IOAPIC/HPET, {} regioni di memoria riservate (IVMD)",
            i.ivinfo,
            if i.ivinfo & 2 != 0 { ", il firmware chiede la protezione DMA" } else { "" },
            i.ranges.len(),
            if aliases.is_empty() { String::from("nessuno") } else { aliases.join(", ") },
            i.special.len(),
            i.ivmd.len()
        );
        for m in &i.ivmd {
            info!(
                "  IVMD {:#x}: {:#x}-{:#x} per {}-{} (flag {:#x})",
                m.ty,
                m.start,
                m.start + m.len,
                iommu::bdf(m.first),
                iommu::bdf(m.last),
                m.flags
            );
        }
    }

    // --- Rete ---
    section!("Rete");
    let mut net_dev: Option<alloc::boxed::Box<dyn net::NetDevice>> = None;
    let mut net_extra: Vec<(pci::PciDevice, alloc::boxed::Box<dyn net::NetDevice>)> = Vec::new();
    let probes = net::probe_all(&bus, &devices);
    if probes.is_empty() {
        info!("Nessuna scheda di rete supportata (per ora: Realtek RTL8125/8126, Intel e1000/e1000e, Intel I225/I226)");
    }
    for p in probes {
        let d = p.dev;
        match p.result {
            Ok(dev) => {
                ok!(
                    "{:02x}:{:02x}.{} {} - MAC {}{}",
                    d.bus,
                    d.dev,
                    d.func,
                    dev.name(),
                    net::mac_str(&dev.mac()),
                    if p.detached_from_firmware { " (staccata dal driver del firmware)" } else { "" }
                );
                info!("{}", dev.diagnostics());
                net_extra.push((d, dev));
            }
            Err(e) => warn!("{:02x}:{:02x}.{} non avviata: {}", d.bus, d.dev, d.func, e),
        }
    }
    // Scheda principale: la prima nell'ordine di probe_all, se entro 6 s ha il collegamento
    // (dopo un riavvio o un reset del PHY la negoziazione richiede qualche secondo); altrimenti
    // la prima delle altre che lo ha, altrimenti la prima. Le altre restano accese per le
    // prove (`/api/rete`).
    if !net_extra.is_empty() {
        let t0 = cpu::rdtsc();
        while !net_extra[0].1.link().up && cpu::elapsed_us(t0) < 6_000_000 {
            cpu::delay_us(10_000);
        }
        let found = net_extra.iter_mut().position(|(_, d)| d.link().up);
        let (d, mut dev) = net_extra.remove(found.unwrap_or(0));
        let link = dev.link();
        if link.up {
            ok!(
                "Collegamento attivo a {} (dopo {} ms): rete su {:02x}:{:02x}.{} {}",
                link.speed,
                cpu::elapsed_us(t0) / 1000,
                d.bus,
                d.dev,
                d.func,
                dev.name()
            );
        } else {
            warn!("Nessun collegamento: cavo scollegato o negoziazione non riuscita");
        }
        net_dev = Some(dev);
    }
    let dma_blocked = dmar.as_ref().is_some_and(|d| {
        d.drhd.iter().any(|u| {
            let st = iommu::intel::status(u.base);
            st.translation || st.protected_memory
        })
    });
    let mut netconsole_deferred = false;
    if let Some(mut dev) = net_dev {
        let mac = dev.mac();
        let name = dev.name();
        let link = dev.link();
        sysinfo::update(|i| {
            i.nic = name;
            i.link = String::from(if link.up { link.speed } else { "nessun collegamento" });
        });
        net::install(dev);
        net::EXTRA.lock().extend(net_extra.drain(..));
        if dma_blocked {
            info!("La console di rete partirà dopo l'uscita dal firmware: ora l'IOMMU del firmware blocca il DMA");
            netconsole_deferred = true;
        } else {
            let nc = net::console::NetConsole::new(mac);
            let ip = nc.source_ip();
            console::set_net(nc);
            ok!(
                "Console di rete attiva: UDP broadcast porta {} da {}.{}.{}.{}",
                net::console::PORT,
                ip[0],
                ip[1],
                ip[2],
                ip[3]
            );
            console::with_net(|n| n.drain(200_000));
            let idle = net::with_dev(|d| d.wait_tx_idle(200_000)).unwrap_or(false)
                && console::with_net(|n| n.enabled).unwrap_or(false);
            if idle {
                ok!("Pacchetti trasmessi dalla scheda");
            } else {
                warn!("La scheda non completa la trasmissione (DMA bloccato?)");
            }
        }
    }

    // --- Prova di calcolo ---
    section!("Prova di calcolo vettoriale (1 core)");
    // Prestazioni: il firmware può lasciare la CPU al minimo.
    {
        let before = arch::perf::effective_mhz(20_000);
        let how = arch::perf::request_max();
        cpu::delay_us(5_000);
        let after = arch::perf::effective_mhz(20_000);
        let mhz = |v: Option<u32>| v.map(|m| format!("{} MHz", m)).unwrap_or_else(|| String::from("?"));
        ok!("Prestazioni della CPU: {}; frequenza effettiva di questo core {} -> {}", how, mhz(before), mhz(after));
    }
    let expected = simd::reference_value();
    let mut levels = alloc::vec![simd::Level::Sse2];
    if level != simd::Level::Sse2 {
        if cpu_info.avx_enabled && cpu_info.features.avx2 && cpu_info.features.fma {
            levels.push(simd::Level::Avx2);
        }
        if level == simd::Level::Avx512 {
            levels.push(simd::Level::Avx512);
        }
    }
    for l in levels {
        let r = simd::bench(l);
        let good = (r.value - expected).abs() <= expected.abs() * 1e-4 + 1e-3;
        if good {
            ok!("{:<9} {:>7.2} GFLOPS (risultato corretto)", r.level.name(), r.gflops);
        } else {
            warn!("{:<9} risultato ERRATO: {} invece di {}", r.level.name(), r.value, expected);
        }
    }

    // --- Riepilogo ---
    section!("Riepilogo");
    ok!(
        "CPU: {} logiche - RAM: {} - GPU: {} NVIDIA, {} AMD - rete: {} - NVMe: {} - USB xHCI: {}",
        cpus,
        mem::human(ms.usable),
        gpus_nv,
        gpus_amd,
        nics,
        nvme,
        xhci
    );
    info!("Heap del kernel in uso: {}", mem::human(mem::heap_used() as u64));

    sysinfo::update(|i| {
        i.firmware = format!("UEFI {}.{} - {}", umaj, umin / 10, efi::firmware_vendor());
        i.gpus = devices
            .iter()
            .filter(|d| d.class == 0x03)
            .map(|d| match d.vendor {
                0x10de => format!("NVIDIA {:04x} ({})", d.device, pci::nvidia_arch(d.device)),
                0x1002 => format!("AMD {:04x} ({})", d.device, pci::amd_arch(d.device)),
                0x8086 => format!("Intel {:04x} (integrata)", d.device),
                v => format!("{} {:04x}", pci::vendor_name(v), d.device),
            })
            .collect::<Vec<_>>()
            .join(", ");
    });
    let status_left = format!(
        "all.llm {} | {} | {} CPU | {} RAM",
        VERSION,
        if cpu_info.brand.is_empty() { "CPU" } else { &cpu_info.brand },
        cpus,
        mem::human(ms.usable)
    );
    console::with_fb(|fb| fb.set_status(&status_left, "avvio"));

    // --- Installazione sull'SSD (file \allm\installa sulla chiavetta) ---
    if efi::read_boot_file("allm/installa").is_some() {
        disco::install();
    }

    // Chiave degli aggiornamenti dalla rete (sul disco installato).
    if let Some(k) = efi::read_boot_file("allm/chiave") {
        disco::set_key(&k);
    }
    // GPU AMD: VBIOS e BAR dal firmware (servono dopo, al driver).
    amdgpu::capture(&devices);
    nvidia::capture(&devices);
    let nvme_devs: Vec<pci::PciDevice> =
        devices.iter().filter(|d| d.class == 0x01 && d.subclass == 0x08 && d.prog_if == 0x02).copied().collect();

    // --- File di controllo sulla chiavetta ---
    let test_exception = efi::read_boot_file("allm/test-eccezione").is_some();
    let auto_reboot_s = efi::read_boot_file("allm/riavvio-automatico")
        .and_then(|d| core::str::from_utf8(&d).ok().and_then(|t| t.trim().parse::<u64>().ok()))
        .map(|t| t.clamp(1, 3600))
        .or(boot_info.prova_secondi);

    // --- Registro su file ---
    section!("Uscita dal firmware");
    if test_exception {
        warn!("Trovato \\allm\\test-eccezione: dopo l'avvio verrà provocata un'eccezione di prova");
    }
    if let Some(t) = auto_reboot_s {
        warn!("Modalità prova: riavvio automatico {} s dopo l'avvio", t);
    }
    if !arch::smp::prepare() {
        warn!("Nessuna pagina libera sotto 1 MiB: userò una sola CPU");
    }
    // Buffer per la misura della banda di memoria: 1/8 della RAM, al massimo 1 GiB.
    let bw_len = ((ms.usable / 8).min(1 << 30) as usize) & !((2 << 20) - 1);
    let bw_buf = if bw_len >= (64 << 20) {
        efi::allocate_pages(bw_len / 4096).map(|p| (p as u64, bw_len))
    } else {
        None
    };
    let apic_ids = acpi_info.as_ref().map(|a| a.cpu_apic_ids.clone()).unwrap_or_default();
    let stack = efi::allocate_pages(KERNEL_STACK_SIZE / 4096).expect("impossibile riservare lo stack del kernel");
    let stack_top = stack as u64 + KERNEL_STACK_SIZE as u64;
    info!("Salvataggio del registro di avvio in \\allm\\boot-log.txt ...");
    if let Some(log) = console::history() {
        match efi::write_boot_file("allm/boot-log.txt", log.as_bytes()) {
            Ok(()) => ok!("Registro salvato sul disco di avvio ({} byte)", log.len()),
            Err(e) => warn!("Registro non salvato (errore UEFI {:#x}): volume in sola lettura?", e),
        }
    }
    info!("Chiusura dei servizi di boot UEFI: da qui in poi l'hardware è gestito solo da all.llm");

    let exit_map = unsafe { efi::exit_boot_services() };
    BOOT.call_once(|| BootState {
        boot_tsc,
        cpu: cpu_info,
        cpus,
        status_left,
        exit_map,
        test_exception,
        auto_reboot_s,
        dmar,
        ivrs,
        pci_devices: devices.clone(),
        image,
        apic_ids,
        bw_buf,
        fb_range,
        netconsole_deferred,
        nvme_devs,
        ecam: ecam.clone(),
    });
    unsafe { switch_stack(stack_top, after_exit_boot_services) }
}

/// Continua l'esecuzione su una nuova pila.
unsafe fn switch_stack(top: u64, entry: extern "sysv64" fn() -> !) -> ! {
    unsafe {
        core::arch::asm!(
            // Il firmware può aver lasciato gli interrupt abilitati: li spegniamo
            // prima di toccare pila e IDT (finora si lavora a polling).
            "cli",
            "mov rsp, {top}",
            "xor ebp, ebp",
            "call {entry}",
            "ud2",
            top = in(reg) top & !0xf,
            entry = in(reg) entry,
            options(noreturn)
        )
    }
}

extern "sysv64" fn after_exit_boot_services() -> ! {
    unsafe { arch::idt::init() };
    let boot = BOOT.get().expect("stato di avvio mancante");
    ok!("Servizi di boot chiusi - GDT, TSS e IDT di all.llm installate");
    for u in boot.dmar.iter().flat_map(|d| d.drhd.iter()) {
        let st = iommu::intel::status(u.base);
        if st.translation || st.protected_memory {
            let done = iommu::intel::disable(u.base);
            if done {
                ok!("IOMMU VT-d a {:#x} lasciata attiva dal firmware: disattivata", u.base);
            } else {
                warn!("IOMMU VT-d a {:#x}: disattivazione non riuscita", u.base);
            }
        }
    }
    // I controller NVMe lavorano con code nella memoria del firmware, che verrà riutilizzata: si spengono.
    for d in &boot.nvme_devs {
        drivers::nvme::disable(d);
    }
    if boot.netconsole_deferred {
        if let Some((msg, mac)) = net::with_dev(|d| (d.resume(), d.mac())) {
            console::set_net(net::console::NetConsole::new(mac));
            ok!("Console di rete avviata dopo l'uscita dal firmware: {}", msg);
        }
    } else if let Some((msg, was_stopped)) = console::with_net(|n| n.resume()) {
        if was_stopped {
            console::replay_history_to_net();
        }
        ok!("Rete dopo l'uscita dal firmware: {}", msg);
    }
    for (d, dev) in net::EXTRA.lock().iter_mut() {
        let msg = dev.resume();
        info!("{:02x}:{:02x}.{} {} dopo l'uscita dal firmware: {}", d.bus, d.dev, d.func, dev.name(), msg);
    }

    // Memoria: tabelle delle pagine proprie, poi i processori secondari (che le
    // ereditano), infine il recupero della memoria del firmware.
    let (map_ptr, n, dsize) = boot.exit_map;
    let descs: Vec<efi::MemoryDescriptor> = (0..n)
        .map(|i| unsafe { core::ptr::read_unaligned(map_ptr.add(i * dsize) as *const efi::MemoryDescriptor) })
        .collect();
    section!("Memoria");
    phys::init(descs.iter().copied());
    let paging_ok = match paging::init(&descs, boot.cpu.phys_addr_bits, boot.cpu.features.page1gb, boot.fb_range) {
        Ok(r) => {
            ok!(
                "Tabelle delle pagine di all.llm attive: {} mappati ({} pagine da 1 GiB, {} da 2 MiB, tabelle {}{})",
                mem::human(r.mapped),
                r.pages_1g,
                r.pages_2m,
                mem::human(r.table_bytes),
                if r.five_level { ", 5 livelli" } else { "" }
            );
            info!("RAM in cache (write-back), dispositivi fuori cache, framebuffer in write-combining");
            true
        }
        Err(e) => {
            warn!("Tabelle delle pagine non create ({}): restano quelle del firmware", e);
            false
        }
    };

    start_cpus_and_measure(boot);

    if paging_ok {
        phys::reclaim_boot_services(descs.iter().copied());
    }
    mem::enable_large_allocations();
    let (free, largest) = phys::stats();
    ok!("Memoria libera per i modelli: {} (blocco contiguo più grande {})", mem::human(free), mem::human(largest));
    // Prova: un blocco grande (metà del più grande, massimo 4 GiB), scritto ai bordi e liberato.
    let test_len = (largest / 2).min(4 << 30) & !((2 << 20) - 1);
    if test_len > 0 {
        match phys::alloc(test_len, 2 << 20, None) {
            Some(p) => unsafe {
                let first = p as *mut u64;
                let last = (p + test_len - 8) as *mut u64;
                core::ptr::write_volatile(first, 0xa11_11a);
                core::ptr::write_volatile(last, 0x11a_a11);
                let good = core::ptr::read_volatile(first) == 0xa11_11a && core::ptr::read_volatile(last) == 0x11a_a11;
                phys::free(p, test_len);
                if good {
                    ok!("Prova di allocazione: blocco da {} a {:#x} scritto e liberato", mem::human(test_len), p);
                } else {
                    warn!("Prova di allocazione: lettura diversa dalla scrittura a {:#x}", p);
                }
            },
            None => warn!("Prova di allocazione da {} non riuscita", mem::human(test_len)),
        }
    }
    let ms = mem::summarize(descs.iter().copied());
    // Anche la memoria di all.llm (immagine, heap e buffer della misura di banda,
    // poi restituito) fa parte della RAM a disposizione.
    let ram = ms.usable + ms.loader;
    ok!("Memoria a disposizione di all.llm: {}", mem::human(ram));
    sysinfo::update(|i| {
        i.ram_bytes = ram;
        i.free_bytes = phys::stats().0;
        i.boot_tsc = boot.boot_tsc;
    });

    if !boot.nvme_devs.is_empty() {
        section!("Dischi");
        disco::init_disks(&pci::Pci::new(&boot.ecam), &boot.nvme_devs);
        // Rapporto di un blocco del sistema prima di questo avvio (riavvio della sorveglianza).
        sorveglianza::report_previous();
        // Come è finito l'avvio precedente, e il segno di questo.
        vivo::start(&disco::booted_text());
        // Tempo di riposo delle GPU scelto dalla pagina.
        riposo::load();
    }
    // IOMMU: dopo i dischi, perché il modo scelto sta nell'archivio dell'SSD.
    if boot.ivrs.is_some() || boot.dmar.is_some() {
        section!("IOMMU");
        // RAM di all.llm: quella libera, l'immagine e i dati del caricatore, la memoria del
        // firmware recuperata.
        let ram: Vec<(u64, u64)> = descs
            .iter()
            .filter(|d| {
                matches!(
                    d.ty,
                    efi::CONVENTIONAL_MEMORY | efi::LOADER_CODE | efi::LOADER_DATA | efi::BOOT_SERVICES_CODE | efi::BOOT_SERVICES_DATA
                )
            })
            .map(|d| (d.phys_start, d.phys_start + d.num_pages * 4096))
            .collect();
        if let Some(i) = &boot.ivrs {
            iommu::amd::enable(i, &boot.pci_devices, &ram, boot.image, boot.fb_range, boot.cpu.features.hypervisor);
        } else if let Some(d) = &boot.dmar {
            iommu::intel::enable(d, &boot.pci_devices, &ram, boot.image, boot.fb_range, &pci::Pci::new(&boot.ecam));
        }
    }
    // Account e chiavi (dall'SSD); senza amministratore, codice di configurazione sullo schermo.
    accessi::init();
    net::cluster::init();
    // App create dall'AI (dall'SSD).
    app::init();
    // Programmi che girano nel sistema (dall'SSD).
    programmi::init();
    if nvidia::has_gpu() {
        section!("GPU NVIDIA");
        nvidia::explore(&pci::Pci::new(&boot.ecam));
        nvidia::set_pci(pci::Pci::new(&boot.ecam));
        nvidia::auto_start();
    }
    // Accesso PCI del driver AMD anche senza schede AMD: serve alla fotografia dello spazio
    // di configurazione di tutti i dispositivi (GET /api/pci/config, solo letture).
    amdgpu::set_pci(pci::Pci::new(&boot.ecam));
    if amdgpu::has_gpu() {
        section!("GPU AMD");
        amdgpu::explore(boot.fb_range);
        if disco::has_system() {
            amdgpu::auto_start();
        }
    }

    section!("Rete");
    match sha256::self_test() {
        None => ok!("SHA-256: autoverifica superata"),
        Some(d) => warn!("SHA-256: autoverifica fallita dopo l'uscita dal firmware ({})", d),
    }
    if !allm_llm::model::math_self_test() {
        warn!("Motore di inferenza: prova delle funzioni matematiche fallita");
    }
    let lvl = simd::best_level(&boot.cpu);
    let f = &boot.cpu.features;
    let avx2 = lvl != simd::Level::Sse2 && f.f16c;
    ai::set_simd(avx2, avx2 && boot.cpu.avx512_enabled && f.avx512f && f.avx512bw && f.avx512vl && f.avx512vnni);
    if net::start_stack() {
        ok!("Ricezione attiva, stack TCP/IP avviato: richiesta DHCP in corso, server web sulla porta 80");
        // Ultimo modello usato (archivio dell'SSD): si ricarica nel ciclo principale.
        ai::autoload();
    } else {
        info!("Nessuna scheda di rete: stack TCP/IP non avviato");
    }
    info!(
        "CPU {} - {} logiche - calcolo {}",
        if boot.cpu.brand.is_empty() { "?" } else { &boot.cpu.brand },
        boot.cpus,
        simd::best_level(&boot.cpu).name()
    );
    let secs = cpu::elapsed_us(boot.boot_tsc) as f64 / 1e6;
    ok!("Avvio completato in {:.2} s", secs);
    kprintln!("\n\x1b[1;92mall.llm è in esecuzione sull'hardware, senza sistema operativo.\x1b[0m");
    kprintln!("Prossime fasi: inferenza su CPU, rete e interfaccia web (vedi docs/ROADMAP.md).");
    kprintln!("Per tornare a Linux premi il tasto reset o tieni premuto il pulsante di accensione.");
    kprintln!("\x1b[90m[ALLM-BOOT-OK]\x1b[0m");
    if boot.test_exception {
        kprintln!("Prova del gestore eccezioni: eseguo un'istruzione non valida (ud2)...");
        unsafe { core::arch::asm!("ud2") };
    }

    // Ciclo di attesa: aggiorna l'orologio di sistema nella barra di stato.
    let reboot_at = boot.auto_reboot_s.map(|t| cpu::elapsed_us(boot.boot_tsc) / 1_000_000 + t);
    if let Some(t) = boot.auto_reboot_s {
        PROVA_ATTIVA.store(true, core::sync::atomic::Ordering::Relaxed);
        kprintln!("\x1b[93mModalità prova: riavvio automatico tra {} s.\x1b[0m", t);
        // Riavvio di sicurezza 30 s dopo, se il ciclo principale resta bloccato.
        cpu::set_watchdog(boot.boot_tsc, (cpu::elapsed_us(boot.boot_tsc) / 1_000_000 + t + 30) * 1_000_000);
    }
    let mut last = u64::MAX;
    let mut boot_confirmed = false;
    // Sorveglianza: un'altra CPU controlla che questo ciclo vada avanti.
    sorveglianza::start();
    info!("Sorveglianza del sistema: {}", sorveglianza::summary());
    // Riposo della CPU principale fra un giro e l'altro (timer dell'APIC locale) ed energia del
    // pacchetto della CPU.
    let timer = arch::apic::timer_init();
    let rapl = arch::perf::rapl_init();
    info!(
        "Riposo della CPU principale: attese di 1 ms con hlt dopo 50 ms senza rete né lavori ({}); energia del pacchetto: {}",
        timer,
        rapl.unwrap_or("non misurabile")
    );
    loop {
        net::poll();
        let job = net::take_job();
        let worked = job.is_some();
        if let Some(job) = job {
            riposo::job_starts();
            let (what, limit) = job_kind(&job);
            let _g = sorveglianza::job(what, limit);
            ai::run_job(job);
        }
        // Conversazione dell'ultima risposta sulla cache dell'SSD, prima del lavoro successivo.
        ai::save_cache();
        let s = cpu::elapsed_us(boot.boot_tsc) / 1_000_000;
        if s != last {
            last = s;
            ai::part_tick();
            // Kernel del posto A in funzione da un minuto con la rete attiva: avvio riuscito.
            if !boot_confirmed && s >= 60 && net::ipv4().is_some() {
                boot_confirmed = true;
                disco::confirm_boot();
            }
            sorveglianza::tick();
            vivo::tick();
            amdgpu::tick();
            nvidia::tick();
            net::certificati::tick();
            accessi::tick();
            net::cluster::save_pending();
            app::tick();
            programmi::tick();
            iommu::tick();
            iommu::save();
            riposo::save();
            riposo::cpu_tick();
            accessi::show_pending_code();
            let mut right = format!("attivo da {:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60);
            if let Some(at) = reboot_at {
                if s >= at || PROVA_FINITA.load(core::sync::atomic::Ordering::Relaxed) {
                    kprintln!("Riavvio in corso (modalità prova)...");
                    vivo::set_reason(format_args!(
                        "{}",
                        if s >= at { "tempo del kernel di prova scaduto" } else { "fine della prova" }
                    ));
                    console::with_net(|n| n.drain(300_000));
                    power::reboot();
                }
                right = format!("riavvio tra {} s | {}", at - s, right);
            }
            if let Some(ip) = net::ipv4() {
                right = format!("{}.{}.{}.{} | {}", ip[0], ip[1], ip[2], ip[3], right);
                // Nome nella rete (mDNS), se c'è.
                if let Some(n) = net::mdns::NAME.try_lock().filter(|n| !n.is_empty()) {
                    right = format!("{} | {}", n, right);
                }
            }
            if let Some(code) = accessi::status_text() {
                right = format!("{} | {}", code, right);
            }
            console::with_fb(|fb| fb.set_status(&boot.status_left, &right));
        }
        // Niente da fare da un po' (niente trame né lavori): la CPU principale riposa 1 ms.
        riposo::cpu_step(worked);
        core::hint::spin_loop();
    }
}

/// Nome del lavoro per la sorveglianza e secondi senza battiti tollerati: i passi di prova
/// delle GPU e i caricamenti possono tenere il ciclo principale per minuti senza servire la
/// rete; gli altri lavori hanno il limite normale (0 = quello della sorveglianza).
fn job_kind(job: &net::http::Action) -> (&'static &'static str, u64) {
    use net::http::Action as A;
    match job {
        A::Chat { .. } => (&"chat", 0),
        A::Load(..) => (&"caricamento del modello", 15 * 60),
        A::Part { kind: net::http::PartKind::Load(_), .. } => (&"caricamento della parte di un modello del cluster", 15 * 60),
        A::Part { .. } => (&"parte di un modello del cluster", 10 * 60),
        A::GpuStep(_) | A::GpuFirmware { .. } => (&"passo della GPU AMD", 30 * 60),
        A::NvidiaStep(_) => (&"passo della GPU NVIDIA", 30 * 60),
        A::MemTest { secs, .. } => (&"prova della memoria", secs + 15 * 60),
        A::App(_) => (&"app", 15 * 60),
        A::Programma(_) => (&"programma", 15 * 60),
        A::WriteSlot { .. } | A::SystemUpdate { .. } => (&"aggiornamento del kernel", 5 * 60),
        A::Delete(_) => (&"eliminazione di un file", 0),
        A::NetTest => (&"prova delle schede di rete", 0),
        A::IommuTest => (&"prova dell'IOMMU", 0),
        _ => (&"lavoro del ciclo principale", 0),
    }
}

/// Modalità prova (riavvio automatico) e richiesta di riavvio anticipato dalla rete
/// (`POST /api/prova/fine`, quando la prova remota ha finito).
pub static PROVA_ATTIVA: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
pub static PROVA_FINITA: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Avvia i processori secondari e misura calcolo e banda di memoria.
fn start_cpus_and_measure(boot: &BootState) {
    use core::sync::atomic::{AtomicU64, Ordering};
    section!("Processori");
    match arch::smp::start_aps(&boot.apic_ids, &boot.cpu) {
        Ok(r) => {
            let online = arch::smp::online();
            ok!(
                "{} CPU attive su {} (APIC {}, attesa {})",
                online,
                boot.apic_ids.len().max(1),
                if r.x2apic { "x2APIC" } else { "xAPIC" },
                if r.mwait { "MWAIT a basso consumo" } else { "attiva" }
            );
            if !r.failed.is_empty() {
                warn!("CPU che non hanno risposto (ID APIC): {:?}", r.failed);
            }
            let (p, e) = (0..online).fold((0, 0), |(p, e), i| match arch::smp::cpu_kind(i) {
                'P' => (p + 1, e),
                'E' => (p, e + 1),
                _ => (p, e),
            });
            if p + e > 0 {
                info!("CPU ibrida: {} core per le prestazioni (P), {} per l'efficienza (E)", p, e);
            }
        }
        Err(e) => warn!("Processori secondari non avviati: {}", e),
    }

    let online = arch::smp::online();
    let level = simd::best_level(&boot.cpu);
    sysinfo::update(|i| {
        i.cpus = online;
        i.simd = level.name();
        i.cpu = boot.cpu.brand.clone();
    });
    // Prestazioni massime su tutte le CPU (sui portatili il firmware può lasciarle al minimo).
    let mhz: alloc::vec::Vec<AtomicU64> = (0..online).map(|_| AtomicU64::new(0)).collect();
    arch::smp::run_on_all(&|i| {
        arch::perf::request_max();
        mhz[i].store(arch::perf::effective_mhz(10_000).unwrap_or(0) as u64, Ordering::Relaxed);
    });
    let (lo, hi) = mhz.iter().map(|m| m.load(Ordering::Relaxed)).fold((u64::MAX, 0), |(a, b), v| (a.min(v), b.max(v)));
    if hi > 0 {
        info!("Frequenza effettiva delle CPU: da {} a {} MHz", lo, hi);
    }
    let gflops: alloc::vec::Vec<AtomicU64> = (0..online).map(|_| AtomicU64::new(0)).collect();
    arch::smp::run_on_all(&|i| {
        let r = simd::bench(level);
        gflops[i].store((r.gflops * 1000.0) as u64, Ordering::Relaxed);
    });
    let g = |i: usize| gflops[i].load(Ordering::Relaxed) as f64 / 1000.0;
    let total: f64 = (0..online).map(g).sum();
    let sum_kind = |k: char| (0..online).filter(|&i| arch::smp::cpu_kind(i) == k).map(g).sum::<f64>();
    let (gp, ge) = (sum_kind('P'), sum_kind('E'));
    sysinfo::update(|i| i.gflops = total);
    if gp + ge > 0.0 {
        ok!("Calcolo in parallelo ({}): {:.0} GFLOPS totali (P {:.0}, E {:.0})", level.name(), total, gp, ge);
        let (cp, ce) = (0..online).fold((0, 0), |(p, e), i| match arch::smp::cpu_kind(i) {
            'P' => (p + 1, e),
            'E' => (p, e + 1),
            _ => (p, e),
        });
        sysinfo::update(|i| {
            i.cores_p = cp;
            i.cores_e = ce;
        });
    } else {
        ok!("Calcolo in parallelo ({}): {:.0} GFLOPS totali su {} CPU", level.name(), total, online);
    }

    if let Some((addr, len)) = boot.bw_buf {
        // Prima si scrive il buffer: la memoria mai toccata (soprattutto in
        // macchina virtuale) può non essere davvero allocata e falsare la misura.
        let chunk = (len / online) & !127;
        arch::smp::run_on_all(&|i| unsafe {
            core::ptr::write_bytes((addr as usize + i * chunk) as *mut u8, 0x5a ^ i as u8, chunk);
        });
        // Una CPU sola, poi tutte insieme (ognuna legge la sua parte, 3 passaggi).
        let t0 = cpu::rdtsc();
        core::hint::black_box(simd::read_memory(level, addr as *const u8, len));
        let one = len as f64 / (cpu::elapsed_us(t0) as f64 / 1e6) / 1e9;
        let t0 = cpu::rdtsc();
        arch::smp::run_on_all(&|i| {
            for _ in 0..3 {
                core::hint::black_box(simd::read_memory(level, (addr as usize + i * chunk) as *const u8, chunk));
            }
        });
        let all = (chunk * online * 3) as f64 / (cpu::elapsed_us(t0) as f64 / 1e6) / 1e9;
        ok!("Banda di memoria in lettura: {:.1} GB/s con tutte le CPU ({:.1} GB/s con una sola)", all, one);
        sysinfo::update(|i| i.mem_bw_gbs = all);
        // Il buffer della misura torna disponibile per i modelli.
        phys::free(addr, len as u64);
        info!("Stima per l'inferenza: un modello da 4 GB può generare circa {:.0} token/s su CPU", all / 4.0);
    }
}

/// Imposta la console grafica sul framebuffer del firmware (GOP).
/// Restituisce (larghezza, altezza, larghezza font, altezza font, (inizio, fine) in memoria).
fn setup_framebuffer() -> Option<(usize, usize, usize, usize, (u64, u64))> {
    let gop: *mut efi::GraphicsOutput = efi::locate_protocol(&efi::GOP_GUID)?;
    let mode = unsafe { &*(*gop).mode };
    let mi = unsafe { &*mode.info };
    let layout = match mi.pixel_format {
        efi::PIXEL_RGB8 => PixelLayout { red_shift: 0, green_shift: 8, blue_shift: 16 },
        efi::PIXEL_BGR8 => PixelLayout { red_shift: 16, green_shift: 8, blue_shift: 0 },
        efi::PIXEL_BITMASK => PixelLayout {
            red_shift: mi.mask_red.trailing_zeros(),
            green_shift: mi.mask_green.trailing_zeros(),
            blue_shift: mi.mask_blue.trailing_zeros(),
        },
        _ => return None,
    };
    let info = FrameBufferInfo {
        base: mode.frame_buffer_base,
        width: mi.hres as usize,
        height: mi.vres as usize,
        stride: mi.pixels_per_scan_line as usize,
        layout,
    };
    if info.base == 0 || info.width == 0 || info.height == 0 {
        return None;
    }
    let data = if info.width >= 2560 && info.height >= 1400 { font::TERMINUS_32 } else { font::TERMINUS_16 };
    let f = Font::parse(data)?;
    let (fw, fh) = (f.width, f.height);
    console::set_framebuffer(FbConsole::new(info, f));
    let end = info.base + (info.stride * info.height * 4) as u64;
    Some((info.width, info.height, fw, fh, (info.base, end)))
}

/// Mappa di memoria completa solo nel file di registro (a schermo sarebbe troppo lunga).
fn log_memory_map_to_file(map: &efi::MemoryMap) {
    let mut s = String::from("\n  Mappa di memoria UEFI:\n");
    for d in map.iter() {
        let _ = writeln!(
            s,
            "    {:#014x}-{:#014x} {:>10} {}",
            d.phys_start,
            d.phys_start + d.num_pages * 4096,
            mem::human(d.num_pages * 4096),
            mem::type_name(d.ty)
        );
    }
    console::capture_only(&s);
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    console::emergency(format_args!("\n\x1b[1;91m*** ERRORE FATALE: {} ***\x1b[0m\n", info));
    console::emergency(format_args!("Sistema fermo. Fai una foto di questa schermata e premi il tasto reset.\n"));
    // Come dopo un'eccezione: un PC installato (o in modalità prova) si riavvia da solo,
    // così un kernel di prova difettoso lascia il posto a quello buono.
    if disco::installed() || PROVA_ATTIVA.load(core::sync::atomic::Ordering::Relaxed) {
        vivo::set_reason(format_args!("errore fatale: {}", info));
        console::emergency(format_args!("\x1b[93mRiavvio automatico tra {} s.\x1b[0m\n", disco::EXCEPTION_REBOOT_S));
        cpu::delay_us(disco::EXCEPTION_REBOOT_S * 1_000_000);
        power::reboot();
    }
    arch::halt_forever()
}
