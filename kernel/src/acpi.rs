//! Lettura delle tabelle ACPI: elenco CPU (MADT), spazio di configurazione
//! PCI Express (MCFG), tabella FADT.

use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::read_unaligned;

#[derive(Clone, Copy, Debug)]
pub struct EcamRegion {
    pub base: u64,
    pub segment: u16,
    pub bus_start: u8,
    pub bus_end: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct IoApic {
    pub id: u8,
    pub address: u32,
    pub gsi_base: u32,
}

#[derive(Default)]
pub struct AcpiInfo {
    pub revision: u8,
    pub oem_id: String,
    pub tables: Vec<([u8; 4], u64)>,
    pub lapic_address: u64,
    /// ID APIC delle CPU logiche abilitate.
    pub cpu_apic_ids: Vec<u32>,
    pub cpus_online_capable: usize,
    pub io_apics: Vec<IoApic>,
    pub ecam: Vec<EcamRegion>,
    pub fadt: Option<u64>,
    pub reset: Option<crate::power::AcpiReset>,
    /// Spegnimento (stato S5): registri PM1 della FADT e SLP_TYP da `_S5_` del DSDT.
    pub sleep: Option<crate::power::AcpiSleep>,
    /// Tabella DMAR (IOMMU Intel VT-d) e IVRS (IOMMU AMD-Vi), se presenti.
    pub dmar: Option<u64>,
    pub ivrs: Option<u64>,
}

/// Tabelle trovate all'avvio (firma, indirizzo fisico, lunghezza), DSDT compreso: per
/// esportarle dalla rete (`GET /api/acpi`) e per l'interprete AML.
static TABLES: spin::Mutex<Vec<([u8; 4], u64, u32)>> = spin::Mutex::new(Vec::new());

/// Elenco delle tabelle: (firma, indirizzo, lunghezza).
pub fn tables() -> Vec<([u8; 4], u64, u32)> {
    TABLES.lock().clone()
}

/// Contenuto della tabella numero `i` dell'elenco. La MSDM (codice di licenza di Windows)
/// non si esporta: l'API è aperta a tutta la rete locale.
pub fn table_bytes(i: usize) -> Option<Vec<u8>> {
    let (s, addr, len) = *TABLES.lock().get(i)?;
    if &s == b"MSDM" {
        return None;
    }
    Some(unsafe { core::slice::from_raw_parts(addr as *const u8, len as usize) }.to_vec())
}

fn sum(addr: u64, len: usize) -> u8 {
    (0..len).fold(0u8, |acc, i| acc.wrapping_add(unsafe { *((addr as usize + i) as *const u8) }))
}

fn rd<T: Copy>(addr: u64) -> T {
    unsafe { read_unaligned(addr as *const T) }
}

fn sig(addr: u64) -> [u8; 4] {
    rd::<[u8; 4]>(addr)
}

fn table_len(addr: u64) -> u32 {
    rd::<u32>(addr + 4)
}

pub fn sig_str(s: &[u8; 4]) -> String {
    s.iter().map(|&c| if c.is_ascii_graphic() { c as char } else { '?' }).collect()
}

/// Legge le tabelle a partire dall'RSDP fornito dal firmware.
pub fn parse(rsdp: u64) -> Result<AcpiInfo, &'static str> {
    if rd::<[u8; 8]>(rsdp) != *b"RSD PTR " {
        return Err("firma RSDP non valida");
    }
    if sum(rsdp, 20) != 0 {
        return Err("checksum RSDP errato");
    }
    let mut info = AcpiInfo { revision: rd::<u8>(rsdp + 15), ..Default::default() };
    info.oem_id = rd::<[u8; 6]>(rsdp + 9).iter().map(|&c| c as char).collect::<String>().trim().into();

    let (root, entry_size) = if info.revision >= 2 && rd::<u64>(rsdp + 24) != 0 {
        (rd::<u64>(rsdp + 24), 8u64)
    } else {
        (rd::<u32>(rsdp + 16) as u64, 4u64)
    };
    let root_len = table_len(root) as u64;
    if root_len < 36 || sum(root, root_len as usize) != 0 {
        return Err("tabella XSDT/RSDT non valida");
    }
    let n = (root_len - 36) / entry_size;
    for i in 0..n {
        let p = root + 36 + i * entry_size;
        let addr = if entry_size == 8 { rd::<u64>(p) } else { rd::<u32>(p) as u64 };
        if addr == 0 {
            continue;
        }
        let s = sig(addr);
        info.tables.push((s, addr));
        TABLES.lock().push((s, addr, table_len(addr)));
        match &s {
            b"APIC" => parse_madt(addr, &mut info),
            b"MCFG" => parse_mcfg(addr, &mut info),
            b"DMAR" => info.dmar = Some(addr),
            b"IVRS" => info.ivrs = Some(addr),
            b"FACP" => {
                info.fadt = Some(addr);
                parse_fadt(addr, &mut info);
                // DSDT: X_DSDT (offset 140, ACPI 2.0+) o DSDT (offset 40).
                let len = table_len(addr);
                let x = if len >= 148 { rd::<u64>(addr + 140) } else { 0 };
                let dsdt = if x != 0 { x } else { rd::<u32>(addr + 40) as u64 };
                if dsdt != 0 && &sig(dsdt) == b"DSDT" {
                    TABLES.lock().push((*b"DSDT", dsdt, table_len(dsdt)));
                }
            }
            _ => {}
        }
    }
    Ok(info)
}

fn parse_madt(addr: u64, info: &mut AcpiInfo) {
    let len = table_len(addr) as u64;
    info.lapic_address = rd::<u32>(addr + 36) as u64;
    let mut p = addr + 44;
    while p + 2 <= addr + len {
        let ty = rd::<u8>(p);
        let elen = rd::<u8>(p + 1) as u64;
        if elen < 2 {
            break;
        }
        match ty {
            0 => {
                // APIC locale: bit 0 = abilitata, bit 1 = attivabile in seguito.
                let apic_id = rd::<u8>(p + 3) as u32;
                let flags = rd::<u32>(p + 4);
                if flags & 1 != 0 {
                    info.cpu_apic_ids.push(apic_id);
                } else if flags & 2 != 0 {
                    info.cpus_online_capable += 1;
                }
            }
            1 => info.io_apics.push(IoApic {
                id: rd::<u8>(p + 2),
                address: rd::<u32>(p + 4),
                gsi_base: rd::<u32>(p + 8),
            }),
            5 => info.lapic_address = rd::<u64>(p + 4),
            9 => {
                let x2id = rd::<u32>(p + 4);
                let flags = rd::<u32>(p + 8);
                if flags & 1 != 0 && !info.cpu_apic_ids.contains(&x2id) {
                    info.cpu_apic_ids.push(x2id);
                } else if flags & 2 != 0 {
                    info.cpus_online_capable += 1;
                }
            }
            _ => {}
        }
        p += elen;
    }
}

fn parse_mcfg(addr: u64, info: &mut AcpiInfo) {
    let len = table_len(addr) as u64;
    let mut p = addr + 44;
    while p + 16 <= addr + len {
        info.ecam.push(EcamRegion {
            base: rd::<u64>(p),
            segment: rd::<u16>(p + 8),
            bus_start: rd::<u8>(p + 10),
            bus_end: rd::<u8>(p + 11),
        });
        p += 16;
    }
}

fn parse_fadt(addr: u64, info: &mut AcpiInfo) {
    info.sleep = parse_sleep(addr);
    // Registro di reset (ACPI 2.0+): GAS a offset 116, valore a 128, flag RESET_REG_SUP (bit 10).
    if table_len(addr) < 129 {
        return;
    }
    let flags = rd::<u32>(addr + 112);
    let space = rd::<u8>(addr + 116);
    let address = rd::<u64>(addr + 120);
    if flags & (1 << 10) != 0 && address != 0 && space <= 1 {
        info.reset = Some(crate::power::AcpiReset { space, address, value: rd::<u8>(addr + 128) });
    }
}

/// Registri e valori per lo spegnimento ACPI (S5).
fn parse_sleep(fadt: u64) -> Option<crate::power::AcpiSleep> {
    let len = table_len(fadt) as u64;
    if len < 116 {
        return None;
    }
    let x = |off: u64| if len >= off + 12 { rd::<u64>(fadt + off + 4) } else { 0 };
    // PM1a/PM1b_CNT: porte a 32 bit (offset 64 e 68) o GAS estese (172 e 184), sempre di I/O.
    let pm1a = match rd::<u32>(fadt + 64) as u64 {
        0 => x(172),
        p => p,
    };
    let pm1b = match rd::<u32>(fadt + 68) as u64 {
        0 => x(184),
        p => p,
    };
    if pm1a == 0 || pm1a > 0xffff || pm1b > 0xffff {
        return None;
    }
    let dsdt = match x(136) {
        0 => rd::<u32>(fadt + 40) as u64,
        d => d,
    };
    let (a, b) = s5_from_dsdt(dsdt)?;
    Some(crate::power::AcpiSleep {
        pm1a: pm1a as u16,
        pm1b: pm1b as u16,
        smi_cmd: rd::<u32>(fadt + 48) as u16,
        acpi_enable: rd::<u8>(fadt + 52),
        slp_typ_a: a,
        slp_typ_b: b,
    })
}

/// Cerca nel bytecode AML del DSDT `Name(_S5_, Package(){a, b, ...})`.
fn s5_from_dsdt(dsdt: u64) -> Option<(u8, u8)> {
    if dsdt == 0 || &sig(dsdt) != b"DSDT" {
        return None;
    }
    let len = (table_len(dsdt) as usize).min(4 << 20);
    let aml = unsafe { core::slice::from_raw_parts(dsdt as *const u8, len) };
    let mut i = 36;
    while i + 8 < len {
        if &aml[i..i + 4] == b"_S5_" && (aml[i - 1] == 0x08 || (aml[i - 1] == b'\\' && aml[i - 2] == 0x08)) && aml[i + 4] == 0x12 {
            // PackageOp, PkgLength (1-4 byte), NumElements, poi gli elementi.
            let mut p = i + 5;
            p += 1 + (aml[p] >> 6) as usize;
            p += 1;
            let val = |p: &mut usize| -> Option<u8> {
                let op = *aml.get(*p)?;
                *p += 1;
                match op {
                    0x00 => Some(0),
                    0x01 => Some(1),
                    0x0a => {
                        *p += 1;
                        aml.get(*p - 1).copied()
                    }
                    0x0b => {
                        *p += 2;
                        aml.get(*p - 2).copied()
                    }
                    0x0c => {
                        *p += 4;
                        aml.get(*p - 4).copied()
                    }
                    _ => None,
                }
            };
            let a = val(&mut p)?;
            let b = val(&mut p).unwrap_or(a);
            return Some((a & 7, b & 7));
        }
        i += 1;
    }
    None
}
