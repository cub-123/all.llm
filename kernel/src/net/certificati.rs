//! Certificati per l'HTTPS di all.llm.
//!
//! all.llm è un'autorità di certificazione per sé stesso: al primo avvio crea una chiave
//! ECDSA P-256 e un certificato radice ("all.llm <id>", valido fino al 2049), salvati
//! nell'archivio dell'SSD. I PC che usano all.llm installano una volta sola questo
//! certificato radice (`GET /ca.crt` o `/ca.pem`); a ogni avvio, quando cambia l'indirizzo
//! IP, 30 giorni prima della scadenza e quando l'orologio si sposta fuori dalla validità,
//! all.llm rilascia con la sua chiave il certificato del server (indirizzo IP e nomi nel
//! Subject Alternative Name, 395 giorni come chiedono i sistemi Apple).
//! Senza SSD (chiavetta, prove) l'autorità si rifà a ogni avvio.
//!
//! I certificati sono scritti a mano in DER (X.509 v3): poche strutture fisse.

use super::tls::Clock;
use crate::sha256::Sha256;
use alloc::{format, string::String, sync::Arc, vec, vec::Vec};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use p256::ecdsa::{Signature, SigningKey};
use rustls::ServerConfig;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivateSec1KeyDer};
use spin::Mutex;

/// Autorità di all.llm: chiave privata (32 byte) e certificato DER.
struct Ca {
    key: SigningKey,
    der: Vec<u8>,
    /// Identificatore della chiave (SHA-256 della chiave pubblica, primi 20 byte).
    kid: [u8; 20],
    name: String,
}

static CA: Mutex<Option<Arc<Ca>>> = Mutex::new(None);
/// Configurazione del server TLS (certificato del server + autorità) e indirizzo per cui è stata fatta.
static SERVER: Mutex<Option<(Arc<ServerConfig>, [u8; 4])>> = Mutex::new(None);
/// Secondo (dall'avvio) in cui si è visto l'indirizzo IP: si aspetta l'ora della rete.
static IP_SEEN: AtomicU64 = AtomicU64::new(0);
/// Indirizzo per cui la preparazione è fallita (non si riprova a ogni secondo).
static FAILED_IP: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// Validità del certificato del server in uso (secondi Unix).
static NOT_BEFORE: AtomicU64 = AtomicU64::new(0);
static NOT_AFTER: AtomicU64 = AtomicU64::new(0);
/// Il certificato del server si rinnova quando mancano meno di 30 giorni alla scadenza.
const RENEW_BEFORE: u64 = 30 * 86_400;

const ARCHIVE_NAME: &str = "impostazioni/tls-autorita";
/// Nuova autorità chiesta dall'amministratore (`POST /api/accesso/autorita`): la crea `tick`.
static RENEW: AtomicBool = AtomicBool::new(false);

/// Dal gestore HTTP (niente stampe né lock): al prossimo giro del ciclo principale all.llm crea
/// una nuova autorità (con i vincoli sui nomi), la salva sull'SSD al posto della vecchia e
/// rifà il certificato del server. Serve per sostituire un'autorità creata da una versione
/// precedente, o una la cui chiave potrebbe essere stata letta. Tutti i client devono poi
/// installare il nuovo certificato.
pub fn request_renew() {
    RENEW.store(true, Ordering::SeqCst);
}
const MAGIC: &[u8; 8] = b"ALLMCA01";

// --- DER ---

fn push_len(v: &mut Vec<u8>, n: usize) {
    if n < 0x80 {
        v.push(n as u8);
    } else if n < 0x100 {
        v.extend_from_slice(&[0x81, n as u8]);
    } else {
        v.extend_from_slice(&[0x82, (n >> 8) as u8, n as u8]);
    }
}

fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut v = vec![tag];
    push_len(&mut v, content.len());
    v.extend_from_slice(content);
    v
}

fn seq(parts: &[&[u8]]) -> Vec<u8> {
    tlv(0x30, &parts.concat())
}

fn oid(bytes: &[u8]) -> Vec<u8> {
    tlv(0x06, bytes)
}

/// INTEGER positivo da byte big-endian.
fn uint(b: &[u8]) -> Vec<u8> {
    let mut b = b;
    while b.len() > 1 && b[0] == 0 {
        b = &b[1..];
    }
    let mut c = Vec::new();
    if b[0] & 0x80 != 0 {
        c.push(0);
    }
    c.extend_from_slice(b);
    tlv(0x02, &c)
}

fn bits(b: &[u8]) -> Vec<u8> {
    let mut c = vec![0u8];
    c.extend_from_slice(b);
    tlv(0x03, &c)
}

fn octets(b: &[u8]) -> Vec<u8> {
    tlv(0x04, b)
}

/// UTCTime (fino al 2049) da secondi Unix.
fn time(secs: u64) -> Vec<u8> {
    let r = crate::sysinfo::rfc3339(secs); // 2026-12-25T13:39:34Z
    let t = format!("{}{}{}{}{}{}Z", &r[2..4], &r[5..7], &r[8..10], &r[11..13], &r[14..16], &r[17..19]);
    tlv(0x17, t.as_bytes())
}

const OID_ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const OID_P256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const OID_CN: &[u8] = &[0x55, 0x04, 0x03];
const OID_O: &[u8] = &[0x55, 0x04, 0x0a];
const OID_BASIC: &[u8] = &[0x55, 0x1d, 0x13];
const OID_KEY_USAGE: &[u8] = &[0x55, 0x1d, 0x0f];
const OID_EXT_KEY_USAGE: &[u8] = &[0x55, 0x1d, 0x25];
const OID_SAN: &[u8] = &[0x55, 0x1d, 0x11];
const OID_SKI: &[u8] = &[0x55, 0x1d, 0x0e];
const OID_AKI: &[u8] = &[0x55, 0x1d, 0x23];
const OID_NAME_CONSTRAINTS: &[u8] = &[0x55, 0x1d, 0x1e];

/// Nomi che l'autorità può firmare (nameConstraints, RFC 5280 §4.2.1.10): solo i nomi locali
/// di all.llm. Chi installa l'autorità fra quelle fidate non rischia nulla per i siti di
/// Internet anche se la sua chiave (sull'SSD) venisse letta. Niente vincoli sugli indirizzi
/// IP: BoringSSL (Bun, quindi il servizio di OpenCode) rifiuta tutta la catena con
/// UNSUPPORTED_CONSTRAINT_TYPE se l'autorità ne ha (provato il 27/12/2026); i vincoli sui
/// nomi DNS li gestiscono tutti (OpenSSL, BoringSSL, Go, rustls, browser).
fn name_constraints() -> Vec<u8> {
    let mut subtrees = Vec::new();
    for n in [&b"allm"[..], b"allm.local", b"localhost"] {
        subtrees.extend_from_slice(&seq(&[&tlv(0x82, n)]));
    }
    seq(&[&tlv(0xa0, &subtrees)])
}
const OID_SERVER_AUTH: &[u8] = &[0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01];

fn name(cn: &str) -> Vec<u8> {
    let o = tlv(0x31, &seq(&[&oid(OID_O), &tlv(0x0c, b"all.llm")]));
    let c = tlv(0x31, &seq(&[&oid(OID_CN), &tlv(0x0c, cn.as_bytes())]));
    seq(&[&o, &c])
}

fn ext(id: &[u8], critical: bool, value: &[u8]) -> Vec<u8> {
    if critical {
        seq(&[&oid(id), &[0x01, 0x01, 0xff], &octets(value)])
    } else {
        seq(&[&oid(id), &octets(value)])
    }
}

fn public_key(k: &SigningKey) -> Vec<u8> {
    k.verifying_key().to_sec1_point(false).as_bytes().to_vec()
}

fn key_id(pubkey: &[u8]) -> [u8; 20] {
    let mut h = Sha256::new();
    h.update(pubkey);
    let d = h.finish();
    let mut id = [0u8; 20];
    id.copy_from_slice(&d[..20]);
    id
}

fn random<const N: usize>() -> [u8; N] {
    let mut b = [0u8; N];
    getrandom::fill(&mut b).expect("generatore casuale hardware");
    b
}

fn new_key() -> SigningKey {
    loop {
        if let Ok(k) = SigningKey::from_slice(&random::<32>()) {
            return k;
        }
    }
}

/// Certificato firmato con `signer`: (DER).
#[allow(clippy::too_many_arguments)]
fn certificate(subject: &str, issuer: &str, pubkey: &[u8], from: u64, to: u64, exts: &[Vec<u8>], signer: &SigningKey) -> Vec<u8> {
    let mut serial = random::<16>();
    serial[0] = (serial[0] & 0x7f) | 0x01;
    let alg = seq(&[&oid(OID_ECDSA_SHA256)]);
    let spki = seq(&[&seq(&[&oid(OID_EC_PUBLIC_KEY), &oid(OID_P256)]), &bits(pubkey)]);
    let exts = tlv(0xa3, &tlv(0x30, &exts.concat()));
    let tbs = seq(&[
        &[0xa0, 0x03, 0x02, 0x01, 0x02], // versione 3
        &uint(&serial),
        &alg,
        &name(issuer),
        &seq(&[&time(from), &time(to)]),
        &name(subject),
        &spki,
        &exts,
    ]);
    let sig: Signature = p256::ecdsa::signature::Signer::sign(signer, &tbs);
    seq(&[&tbs, &alg, &bits(sig.to_der().as_bytes())])
}

/// 1/1/2024 e 31/12/2049 23:59:59: validità dell'autorità (UTCTime arriva al 2049).
const CA_FROM: u64 = 1_704_067_200;
const CA_TO: u64 = 2_524_607_999;

fn new_ca() -> Ca {
    let key = new_key();
    let pk = public_key(&key);
    let kid = key_id(&pk);
    let name = format!("all.llm {}", hex(&random::<4>()));
    let exts = [
        ext(OID_BASIC, true, &seq(&[&[0x01, 0x01, 0xff], &uint(&[0])])), // CA, nessun livello sotto il server
        ext(OID_KEY_USAGE, true, &tlv(0x03, &[0x01, 0x86])),              // firma, certificati, CRL
        ext(OID_SKI, false, &octets(&kid)),
        ext(OID_NAME_CONSTRAINTS, true, &name_constraints()),
    ];
    let der = certificate(&name, &name, &pk, CA_FROM, CA_TO, &exts, &key);
    Ca { key, der, kid, name }
}

/// Certificato del server per `ip` (con l'autorità `ca`): (DER, chiave SEC1 DER, inizio e fine
/// della validità).
fn server_cert(ca: &Ca, ip: [u8; 4]) -> (Vec<u8>, Vec<u8>, u64, u64) {
    let key = new_key();
    let pk = public_key(&key);
    let now = crate::sysinfo::unix_now();
    let ip_s = format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3]);
    let san = seq(&[&tlv(0x87, &ip), &tlv(0x87, &[127, 0, 0, 1]), &tlv(0x82, b"allm"), &tlv(0x82, b"allm.local"), &tlv(0x82, b"localhost")]);
    let exts = [
        ext(OID_BASIC, true, &seq(&[])),
        ext(OID_KEY_USAGE, true, &tlv(0x03, &[0x07, 0x80])), // solo firma digitale
        ext(OID_EXT_KEY_USAGE, false, &seq(&[&oid(OID_SERVER_AUTH)])),
        ext(OID_SAN, false, &san),
        ext(OID_SKI, false, &octets(&key_id(&pk))),
        ext(OID_AKI, false, &seq(&[&tlv(0x80, &ca.kid)])),
    ];
    // Due giorni prima di adesso (orologi dei client un po' indietro), 395 giorni in tutto.
    let (from, to) = (now.saturating_sub(2 * 86_400), now + 393 * 86_400);
    let der = certificate(&ip_s, &ca.name, &pk, from, to, &exts, &ca.key);
    let sec1 = seq(&[&uint(&[1]), &octets(key.to_bytes().as_slice())]);
    (der, sec1, from, to)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

/// Impronta SHA-256 del certificato dell'autorità (AA:BB:...), per controllarlo a vista.
pub fn fingerprint() -> Option<String> {
    let ca = CA.try_lock()?.clone()?;
    let mut h = Sha256::new();
    h.update(&ca.der);
    let d = h.finish();
    Some(d.iter().map(|x| format!("{:02X}", x)).collect::<Vec<_>>().join(":"))
}

/// Certificato dell'autorità in DER.
pub fn ca_der() -> Option<Vec<u8>> {
    Some(CA.try_lock()?.as_ref()?.der.clone())
}

/// Certificato dell'autorità in PEM.
pub fn ca_pem() -> Option<String> {
    let der = ca_der()?;
    let b = base64(&der);
    let mut s = String::from("-----BEGIN CERTIFICATE-----\n");
    for line in b.as_bytes().chunks(64) {
        s.push_str(core::str::from_utf8(line).unwrap_or(""));
        s.push('\n');
    }
    s.push_str("-----END CERTIFICATE-----\n");
    Some(s)
}

pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// Configurazione del server TLS, se pronta (dal gestore HTTP: solo `try_lock`).
pub fn server_config() -> Option<Arc<ServerConfig>> {
    SERVER.try_lock()?.as_ref().map(|(c, _)| c.clone())
}

/// Autorità dall'archivio dell'SSD, o nuova (salvata se c'è l'SSD).
fn load_or_create_ca() -> Ca {
    if let Some(b) = crate::disco::archive_get(ARCHIVE_NAME) {
        if b.len() > 40 && &b[..8] == MAGIC {
            if let Ok(key) = SigningKey::from_slice(&b[8..40]) {
                let der = b[40..].to_vec();
                let pk = public_key(&key);
                // Il nome sta nel certificato: si ricava dal CN (ultimo campo UTF8String).
                let name = cn_of(&der).unwrap_or_else(|| String::from("all.llm"));
                crate::ok!("HTTPS: autorità di certificazione {} letta dall'SSD", name);
                return Ca { key, der, kid: key_id(&pk), name };
            }
        }
        crate::warn!("HTTPS: autorità di certificazione sull'SSD non valida: ne creo una nuova");
    }
    let ca = new_ca();
    store_ca(&ca);
    ca
}

/// Salva l'autorità nell'archivio dell'SSD (al posto di quella che c'era), se c'è l'SSD.
fn store_ca(ca: &Ca) {
    if crate::disco::has_system() {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(ca.key.to_bytes().as_slice());
        b.extend_from_slice(&ca.der);
        match crate::disco::archive_store(ARCHIVE_NAME, &b) {
            Ok(()) => crate::ok!("HTTPS: nuova autorità di certificazione {} salvata sull'SSD", ca.name),
            Err(e) => crate::warn!("HTTPS: autorità {} non salvata sull'SSD: {}", ca.name, e),
        }
    } else {
        crate::info!("HTTPS: autorità di certificazione {} (senza SSD: nuova a ogni avvio)", ca.name);
    }
}

/// CN del soggetto: primo UTF8String preceduto dall'OID commonName nel certificato.
fn cn_of(der: &[u8]) -> Option<String> {
    let pat = [0x06, 0x03, 0x55, 0x04, 0x03, 0x0c];
    let i = der.windows(pat.len()).position(|w| w == pat)? + pat.len();
    let n = *der.get(i)? as usize;
    String::from_utf8(der.get(i + 1..i + 1 + n)?.to_vec()).ok()
}

/// Dal ciclo principale, una volta al secondo: con l'indirizzo IP (e l'ora della rete, o
/// dopo 20 s senza) prepara autorità e certificato del server; lo rifà se l'IP cambia.
pub fn tick() {
    if RENEW.swap(false, Ordering::SeqCst) {
        let ca = new_ca();
        crate::ok!("HTTPS: nuova autorità di certificazione {} chiesta dall'amministratore: va installata di nuovo su tutti i client", ca.name);
        store_ca(&ca);
        *CA.lock() = Some(Arc::new(ca));
        // Il certificato del server si rifà subito qui sotto con la nuova autorità.
        *SERVER.lock() = None;
        FAILED_IP.store(0, Ordering::Relaxed);
    }
    let Some(ip) = super::ipv4() else { return };
    if FAILED_IP.load(Ordering::Relaxed) == u32::from_be_bytes(ip) {
        return;
    }
    if SERVER.lock().as_ref().is_some_and(|(_, a)| *a == ip) {
        // Stesso indirizzo: si rifà solo se la scadenza è vicina o se l'orologio è uscito dalla
        // validità (ora corretta dall'NTP dopo un certificato fatto con l'ora del firmware).
        let now = crate::sysinfo::unix_now();
        let (from, to) = (NOT_BEFORE.load(Ordering::Relaxed), NOT_AFTER.load(Ordering::Relaxed));
        if now >= from && now + RENEW_BEFORE < to {
            return;
        }
        if now < from {
            crate::info!("HTTPS: l'orologio è prima dell'inizio della validità del certificato del server ({}): lo rinnovo", crate::sysinfo::rfc3339(from));
        } else {
            crate::info!("HTTPS: il certificato del server scade il {}: lo rinnovo", crate::sysinfo::rfc3339(to));
        }
    }
    let up = crate::sysinfo::uptime_s();
    let seen = IP_SEEN.load(Ordering::Relaxed);
    if seen == 0 {
        IP_SEEN.store(up.max(1), Ordering::Relaxed);
        return;
    }
    if !crate::sysinfo::TIME_FROM_NET.load(Ordering::Relaxed) && up < seen + 20 {
        return;
    }
    let ca = {
        let cur = CA.lock().clone();
        match cur {
            Some(c) => c,
            None => {
                let c = Arc::new(load_or_create_ca());
                *CA.lock() = Some(c.clone());
                c
            }
        }
    };
    let t0 = crate::arch::cpu::rdtsc();
    let (der, key, from, to) = server_cert(&ca, ip);
    let cfg = ServerConfig::builder_with_details(Arc::new(rustls_rustcrypto::provider()), Arc::new(Clock))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("{:?}", e))
        .and_then(|b| {
            b.with_no_client_auth()
                .with_single_cert(
                    vec![CertificateDer::from(der), CertificateDer::from(ca.der.clone())],
                    PrivateKeyDer::Sec1(PrivateSec1KeyDer::from(key)),
                )
                .map_err(|e| format!("{:?}", e))
        });
    match cfg {
        Ok(cfg) => {
            *SERVER.lock() = Some((Arc::new(cfg), ip));
            NOT_BEFORE.store(from, Ordering::Relaxed);
            NOT_AFTER.store(to, Ordering::Relaxed);
            crate::ok!(
                "HTTPS attivo: https://{}.{}.{}.{}/ (certificato del server rilasciato da {} in {} ms, valido fino al {}{})",
                ip[0],
                ip[1],
                ip[2],
                ip[3],
                ca.name,
                crate::arch::cpu::elapsed_us(t0) / 1000,
                &crate::sysinfo::rfc3339(to)[..10],
                if crate::sysinfo::TIME_FROM_NET.load(Ordering::Relaxed) { "" } else { ", ora del firmware: NTP non ha risposto" }
            );
            if let Some(f) = fingerprint() {
                crate::info!("Impronta SHA-256 dell'autorità: {}", f);
            }
        }
        Err(e) => {
            crate::warn!("HTTPS non disponibile: {}", e);
            *SERVER.lock() = None;
            FAILED_IP.store(u32::from_be_bytes(ip), Ordering::Relaxed);
        }
    }
}
