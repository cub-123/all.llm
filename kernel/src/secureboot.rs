//! Secure Boot: stato letto dal firmware all'avvio e certificato del firmatario dei file EFI
//! (firma Authenticode: una struttura PKCS#7 nella tabella dei certificati del file PE).
//!
//! Con Secure Boot attivo il firmware avvia il kernel di base solo se è firmato con un
//! certificato della lista "db", e lo stesso vale per i kernel dei posti A e B, caricati con
//! `LoadImage`. Per non scrivere mai sull'SSD un kernel che il firmware rifiuterebbe, gli
//! aggiornamenti si accettano solo se firmati con lo stesso certificato del kernel di base
//! (`disco::check_signature`).

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, Ordering};
use spin::Mutex;

/// 0 sconosciuto (nessun firmware UEFI letto), 1 spento, 2 attivo, 3 modo di configurazione
/// (nessuna chiave: il firmware non verifica niente).
static STATE: AtomicU8 = AtomicU8::new(0);

/// Certificati X.509 della lista `db` del firmware (DER), letti all'avvio.
static DB: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Variabili `db` e `dbx` (EFI_IMAGE_SECURITY_DATABASE_GUID).
const IMAGE_SECURITY_DB: crate::efi::Guid = crate::efi::Guid::new(0xd719b2cb, 0x3d3a, 0x4596, [0xa3, 0xbc, 0xda, 0xd0, 0x0e, 0x67, 0x65, 0x6f]);
/// Tipo EFI_CERT_X509_GUID (a5c059a1-94e4-4aa7-87b5-ab155c2bf072) come byte.
const CERT_X509: [u8; 16] = [0xa1, 0x59, 0xc0, 0xa5, 0xe4, 0x94, 0xa7, 0x4a, 0x87, 0xb5, 0xab, 0x15, 0x5c, 0x2b, 0xf0, 0x72];

/// Voci di una variabile di firme (EFI_SIGNATURE_LIST una dopo l'altra): certificati X.509
/// (DER) e numero delle altre voci (impronte).
fn signature_lists(v: &[u8]) -> (Vec<Vec<u8>>, usize) {
    let (mut certs, mut other) = (Vec::new(), 0);
    let mut p = 0;
    while p + 28 <= v.len() {
        let u32_at = |o: usize| u32::from_le_bytes([v[o], v[o + 1], v[o + 2], v[o + 3]]) as usize;
        let (list, hdr, size) = (u32_at(p + 16), u32_at(p + 20), u32_at(p + 24));
        if list < 28 + hdr || p + list > v.len() || size <= 16 {
            break;
        }
        let x509 = v[p..p + 16] == CERT_X509;
        let mut q = p + 28 + hdr;
        while q + size <= p + list {
            if x509 {
                certs.push(v[q + 16..q + size].to_vec());
            } else {
                other += 1;
            }
            q += size;
        }
        p += list;
    }
    (certs, other)
}

/// Il certificato `cert` è nella lista `db` del firmware (letta all'avvio).
pub fn in_db(cert: &[u8]) -> bool {
    DB.lock().iter().any(|c| c.as_slice() == cert)
}

/// Legge le variabili `SecureBoot` e `SetupMode` e la lista `db`, che scrive nel registro.
/// Prima di ExitBootServices.
pub fn read_state() {
    let db = crate::efi::get_variable("db", &IMAGE_SECURITY_DB).unwrap_or_default();
    let (certs, hashes) = signature_lists(&db);
    let names: Vec<String> = certs.iter().map(|c| cert_name(c)).collect();
    if !db.is_empty() {
        crate::info!("Firme autorizzate dal firmware (db): {} certificati ({}), {} impronte", certs.len(), names.join("; "), hashes);
    }
    *DB.lock() = certs;
    let var = |n: &str| crate::efi::get_variable(n, &crate::efi::GLOBAL_VARIABLE_GUID).and_then(|v| v.first().copied());
    let st = match (var("SecureBoot"), var("SetupMode")) {
        (_, Some(1)) => 3,
        (Some(1), _) => 2,
        _ => 1,
    };
    STATE.store(st, Ordering::Relaxed);
}

pub fn active() -> bool {
    STATE.load(Ordering::Relaxed) == 2
}

/// Stato per il registro e le API: (codice, italiano, inglese).
pub fn state() -> (&'static str, &'static str, &'static str) {
    match STATE.load(Ordering::Relaxed) {
        2 => ("attivo", "Secure Boot attivo: il firmware ha verificato la firma di all.llm", "Secure Boot on: the firmware verified the signature of all.llm"),
        3 => ("configurazione", "Secure Boot in modo di configurazione (nessuna chiave nel firmware)", "Secure Boot in setup mode (no keys in the firmware)"),
        1 => ("spento", "Secure Boot spento", "Secure Boot off"),
        _ => ("sconosciuto", "Secure Boot: stato sconosciuto", "Secure Boot: unknown state"),
    }
}

/// Elemento DER in `d[p..]`: (etichetta, inizio del contenuto, fine).
fn der(d: &[u8], p: usize) -> Option<(u8, usize, usize)> {
    let tag = *d.get(p)?;
    let l0 = *d.get(p + 1)? as usize;
    let (len, hdr) = if l0 < 0x80 {
        (l0, 2)
    } else {
        let n = l0 & 0x7f;
        if n == 0 || n > 4 {
            return None;
        }
        let mut v = 0usize;
        for i in 0..n {
            v = v << 8 | *d.get(p + 2 + i)? as usize;
        }
        (v, 2 + n)
    };
    let end = (p + hdr).checked_add(len)?;
    (end <= d.len()).then_some((tag, p + hdr, end))
}

/// Certificato del firmatario (il primo della firma, DER completo) di un file PE firmato,
/// oppure None se il file non ha una firma Authenticode.
pub fn signer_cert(pe: &[u8]) -> Option<&[u8]> {
    let u16_at = |o: usize| Some(u16::from_le_bytes(pe.get(o..o + 2)?.try_into().ok()?));
    let u32_at = |o: usize| Some(u32::from_le_bytes(pe.get(o..o + 4)?.try_into().ok()?));
    if pe.get(0..2)? != b"MZ" {
        return None;
    }
    let h = u32_at(0x3c)? as usize;
    if pe.get(h..h + 4)? != b"PE\0\0" {
        return None;
    }
    let opt = h + 24;
    // Directory dei dati: la quinta (indice 4) è la tabella dei certificati.
    let dirs = match u16_at(opt)? {
        0x20b => opt + 112,
        0x10b => opt + 96,
        _ => return None,
    };
    let (off, size) = (u32_at(dirs + 32)? as usize, u32_at(dirs + 36)? as usize);
    if off == 0 || size < 8 {
        return None;
    }
    // WIN_CERTIFICATE: lunghezza, revisione, tipo 2 = PKCS#7 SignedData.
    let len = u32_at(off)? as usize;
    if u16_at(off + 6)? != 2 || len < 8 || len > size {
        return None;
    }
    let p7 = pe.get(off + 8..off + len)?;
    // ContentInfo { OID signedData, [0] { SignedData { versione, algoritmi, contenuto,
    // [0] certificati, ... } } }
    let (_, ci, _) = der(p7, 0)?;
    let (_, _, oid_end) = der(p7, ci)?;
    let (_, sd0, _) = der(p7, oid_end)?;
    let (_, sd, sd_end) = der(p7, sd0)?;
    let mut q = sd;
    while q < sd_end {
        let (tag, start, end) = der(p7, q)?;
        if tag == 0xa0 {
            let (_, _, cert_end) = der(p7, start)?;
            return p7.get(start..cert_end);
        }
        q = end;
    }
    None
}

/// Nome comune (CN) del soggetto di un certificato DER, per i messaggi.
pub fn cert_name(cert: &[u8]) -> String {
    // L'ultimo attributo CN (OID 2.5.4.3) è quello del soggetto: viene dopo l'emittente.
    let mut name = String::new();
    let mut i = 0;
    while i + 5 < cert.len() {
        if cert[i..i + 5] == [0x06, 0x03, 0x55, 0x04, 0x03] {
            if let Some((_, s, e)) = der(cert, i + 5) {
                name = String::from_utf8_lossy(&cert[s..e]).into_owned();
            }
        }
        i += 1;
    }
    name
}
