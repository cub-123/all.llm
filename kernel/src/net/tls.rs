//! HTTPS: TLS 1.2/1.3 con rustls (API "unbuffered", senza sistema operativo),
//! crittografia RustCrypto e certificati radice di Mozilla (webpki-roots).
//!
//! I certificati dei server vengono verificati: servono un'ora corretta
//! (orologio del firmware + TSC) e numeri casuali di qualità (RDSEED/RDRAND).

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use rustls::client::{ClientConnectionData, UnbufferedClientConnection};
use rustls::pki_types::{ServerName, UnixTime};
use rustls::server::{ServerConnectionData, UnbufferedServerConnection};
use rustls::unbuffered::{ConnectionState, EncodeError, EncryptError, UnbufferedStatus};
use rustls::{ClientConfig, RootCertStore, ServerConfig};
use spin::Once;

// --- Numeri casuali hardware per la crittografia ---

fn rdseed() -> Option<u64> {
    for _ in 0..64 {
        let (v, ok): (u64, u8);
        unsafe { core::arch::asm!("rdseed {}", "setc {}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
        if ok != 0 {
            return Some(v);
        }
        core::hint::spin_loop();
    }
    None
}

fn rdrand() -> Option<u64> {
    for _ in 0..64 {
        let (v, ok): (u64, u8);
        unsafe { core::arch::asm!("rdrand {}", "setc {}", out(reg) v, out(reg_byte) ok, options(nomem, nostack)) };
        if ok != 0 {
            return Some(v);
        }
    }
    None
}

fn has_rdseed() -> bool {
    core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 18) != 0
}

fn has_rdrand() -> bool {
    core::arch::x86_64::__cpuid_count(1, 0).ecx & (1 << 30) != 0
}

pub fn random_available() -> bool {
    has_rdseed() || has_rdrand()
}

/// Sorgente per `getrandom`, usata dalla crittografia RustCrypto.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom::Error> {
    let seed = has_rdseed();
    let rand = has_rdrand();
    let mut i = 0;
    while i < len {
        let v = if seed { rdseed().or_else(rdrand) } else if rand { rdrand() } else { None };
        let Some(v) = v else { return Err(getrandom::Error::UNSUPPORTED) };
        for b in v.to_le_bytes() {
            if i < len {
                unsafe { *dest.add(i) = b };
                i += 1;
            }
        }
    }
    Ok(())
}

// --- Configurazione ---

#[derive(Debug)]
pub struct Clock;

impl rustls::time_provider::TimeProvider for Clock {
    fn current_time(&self) -> Option<UnixTime> {
        let now = crate::sysinfo::unix_now();
        // Senza un'ora plausibile i certificati non si possono verificare.
        if now < 1_700_000_000 {
            None
        } else {
            Some(UnixTime::since_unix_epoch(core::time::Duration::from_secs(now)))
        }
    }
}

static CONFIG: Once<Arc<ClientConfig>> = Once::new();

fn config() -> Result<Arc<ClientConfig>, String> {
    if !random_available() {
        return Err(String::from("la CPU non ha un generatore casuale hardware (RDRAND): HTTPS non disponibile"));
    }
    Ok(CONFIG
        .call_once(|| {
            let mut roots = RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let cfg = ClientConfig::builder_with_details(Arc::new(rustls_rustcrypto::provider()), Arc::new(Clock))
                .with_safe_default_protocol_versions()
                .expect("versioni TLS")
                .with_root_certificates(roots)
                .with_no_client_auth();
            Arc::new(cfg)
        })
        .clone())
}

/// Client TLS verso un altro all.llm del cluster (`net::cluster`): si fida solo della sua
/// autorità, fissata all'abbinamento, e il nome da controllare è "allm", che c'è nel
/// certificato del server di ogni all.llm (così non conta l'indirizzo con cui lo si raggiunge).
pub fn pinned_config(ca_der: &[u8]) -> Result<Arc<ClientConfig>, String> {
    if !random_available() {
        return Err(String::from("la CPU non ha un generatore casuale hardware (RDRAND): HTTPS non disponibile"));
    }
    let mut roots = RootCertStore::empty();
    roots
        .add(rustls::pki_types::CertificateDer::from(ca_der.to_vec()))
        .map_err(|e| format!("certificato dell'autorità dell'altro PC non valido: {:?}", e))?;
    let cfg = ClientConfig::builder_with_details(Arc::new(rustls_rustcrypto::provider()), Arc::new(Clock))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS: {:?}", e))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

/// Verifica che accetta qualsiasi certificato (le firme dell'handshake sì): solo per leggere
/// l'autorità di un altro all.llm prima dell'abbinamento, che l'amministratore conferma
/// confrontando l'impronta con quella sullo schermo dell'altro PC.
#[derive(Debug)]
struct AnyCert(rustls::crypto::WebPkiSupportedAlgorithms);

impl rustls::client::danger::ServerCertVerifier for AnyCert {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.0)
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.0)
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.supported_schemes()
    }
}

pub fn unverified_config() -> Result<Arc<ClientConfig>, String> {
    if !random_available() {
        return Err(String::from("la CPU non ha un generatore casuale hardware (RDRAND): HTTPS non disponibile"));
    }
    let provider = Arc::new(rustls_rustcrypto::provider());
    let algs = provider.signature_verification_algorithms;
    let cfg = ClientConfig::builder_with_details(provider, Arc::new(Clock))
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS: {:?}", e))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyCert(algs)))
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

// --- Sessione (client o server) ---

/// Lato della connessione: i due tipi di rustls hanno la stessa macchina a stati.
pub trait Side {
    type Data;
    fn records<'c, 'i>(&'c mut self, buf: &'i mut [u8]) -> UnbufferedStatus<'c, 'i, Self::Data>;
}

impl Side for UnbufferedClientConnection {
    type Data = ClientConnectionData;
    fn records<'c, 'i>(&'c mut self, buf: &'i mut [u8]) -> UnbufferedStatus<'c, 'i, ClientConnectionData> {
        self.process_tls_records(buf)
    }
}

impl Side for UnbufferedServerConnection {
    type Data = ServerConnectionData;
    fn records<'c, 'i>(&'c mut self, buf: &'i mut [u8]) -> UnbufferedStatus<'c, 'i, ServerConnectionData> {
        self.process_tls_records(buf)
    }
}

pub struct Session<C: Side> {
    conn: C,
    /// Byte TLS arrivati dalla rete e non ancora elaborati.
    incoming: Vec<u8>,
    /// Byte TLS da spedire.
    outgoing: Vec<u8>,
    /// Dati in chiaro in attesa di essere cifrati.
    app_out: Vec<u8>,
    /// Dati in chiaro ricevuti.
    pub plain_in: Vec<u8>,
    pub ready: bool,
    pub closed: bool,
    pub error: Option<String>,
    /// Chiusura chiesta: dopo gli ultimi dati si manda l'avviso close_notify.
    close: bool,
    pub close_sent: bool,
}

/// Client HTTPS (scaricamenti, catalogo).
pub type Tls = Session<UnbufferedClientConnection>;
/// Server HTTPS (pagina e API di all.llm).
pub type TlsServer = Session<UnbufferedServerConnection>;

impl<C: Side> Session<C> {
    fn with(conn: C) -> Self {
        Session {
            conn,
            incoming: Vec::new(),
            outgoing: Vec::new(),
            app_out: Vec::new(),
            plain_in: Vec::new(),
            ready: false,
            closed: false,
            error: None,
            close: false,
            close_sent: false,
        }
    }

    pub fn feed(&mut self, data: &[u8]) {
        self.incoming.extend_from_slice(data);
    }

    pub fn write(&mut self, data: &[u8]) {
        self.app_out.extend_from_slice(data);
    }

    /// Chiude la sessione dopo i dati già scritti (avviso close_notify).
    pub fn shutdown(&mut self) {
        self.close = true;
    }

    /// Dati in chiaro non ancora cifrati.
    pub fn pending(&self) -> usize {
        self.app_out.len()
    }

    pub fn take_outgoing(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.outgoing)
    }

    /// Fa avanzare la sessione con i dati disponibili.
    pub fn process(&mut self) {
        let Session { conn, incoming, outgoing, app_out, plain_in, ready, closed, error, close, close_sent } = self;
        // I byte già elaborati si tolgono dal buffer una volta sola, alla fine.
        let mut done_bytes = 0;
        while error.is_none() {
            let status = conn.records(&mut incoming[done_bytes..]);
            let mut discard = status.discard;
            let mut again = false;
            match status.state {
                Err(e) => *error = Some(describe(&e)),
                Ok(ConnectionState::EncodeTlsData(mut s)) => {
                    let mut buf = vec![0u8; 4096];
                    loop {
                        match s.encode(&mut buf) {
                            Ok(n) => {
                                outgoing.extend_from_slice(&buf[..n]);
                                break;
                            }
                            Err(EncodeError::InsufficientSize(e)) => buf.resize(e.required_size, 0),
                            Err(EncodeError::AlreadyEncoded) => break,
                        }
                    }
                    again = true;
                }
                Ok(ConnectionState::TransmitTlsData(mut s)) => {
                    // I byte in `outgoing` verranno spediti dal chiamante.
                    if let Some(mut w) = s.may_encrypt_app_data() {
                        if !app_out.is_empty() {
                            if let Err(e) = encrypt(&mut w, app_out, outgoing) {
                                *error = Some(e);
                            }
                        }
                    }
                    s.done();
                    again = true;
                }
                Ok(ConnectionState::WriteTraffic(mut w)) => {
                    *ready = true;
                    if !app_out.is_empty() {
                        if let Err(e) = encrypt(&mut w, app_out, outgoing) {
                            *error = Some(e);
                        }
                    }
                    if *close && !*close_sent && app_out.is_empty() {
                        let mut buf = vec![0u8; 64];
                        loop {
                            match w.queue_close_notify(&mut buf) {
                                Ok(n) => {
                                    outgoing.extend_from_slice(&buf[..n]);
                                    break;
                                }
                                Err(EncryptError::InsufficientSize(e)) => buf.resize(e.required_size, 0),
                                Err(e) => {
                                    *error = Some(format!("TLS: {:?}", e));
                                    break;
                                }
                            }
                        }
                        *close_sent = true;
                    }
                }
                Ok(ConnectionState::ReadTraffic(mut r)) => {
                    while let Some(rec) = r.next_record() {
                        match rec {
                            Ok(rec) => {
                                discard += rec.discard;
                                plain_in.extend_from_slice(rec.payload);
                            }
                            Err(e) => {
                                *error = Some(format!("TLS: {:?}", e));
                                break;
                            }
                        }
                    }
                    again = true;
                }
                Ok(ConnectionState::PeerClosed) | Ok(ConnectionState::Closed) => *closed = true,
                Ok(_) => {} // BlockedHandshake: servono altri dati dalla rete
            }
            done_bytes += discard;
            if !again {
                break;
            }
        }
        incoming.drain(..done_bytes);
    }
}

impl Tls {
    pub fn new(host: &str) -> Result<Tls, String> {
        Self::with_config(config()?, host)
    }

    /// Con una configurazione propria (cluster: autorità fissata, o nessuna verifica).
    pub fn with_config(cfg: Arc<ClientConfig>, host: &str) -> Result<Tls, String> {
        let name = ServerName::try_from(String::from(host)).map_err(|_| format!("nome di server non valido: {}", host))?;
        let conn = UnbufferedClientConnection::new(cfg, name).map_err(|e| format!("TLS: {:?}", e))?;
        Ok(Session::with(conn))
    }
}

impl TlsServer {
    pub fn server(config: Arc<ServerConfig>) -> Result<TlsServer, String> {
        let conn = UnbufferedServerConnection::new(config).map_err(|e| format!("TLS: {:?}", e))?;
        Ok(Session::with(conn))
    }
}

/// Errore TLS in italiano, con il suggerimento giusto per i casi comuni.
fn describe(e: &rustls::Error) -> String {
    use rustls::CertificateError as C;
    match e {
        rustls::Error::InvalidCertificate(C::Expired | C::ExpiredContext { .. } | C::NotValidYet | C::NotValidYetContext { .. }) => {
            format!(
                "certificato del server scaduto o non ancora valido secondo l'ora di sistema ({}): l'orologio è sbagliato?{}",
                crate::sysinfo::rfc3339(crate::sysinfo::unix_now()),
                if crate::sysinfo::TIME_FROM_NET.load(core::sync::atomic::Ordering::Relaxed) {
                    ""
                } else {
                    " (ora presa dal firmware: correggila nel BIOS o lascia passare NTP, porta UDP 123)"
                }
            )
        }
        rustls::Error::InvalidCertificate(c) => format!("certificato del server non valido: {:?}", c),
        other => format!("TLS: {:?}", other),
    }
}

fn encrypt<D>(
    w: &mut rustls::unbuffered::WriteTraffic<'_, D>,
    app_out: &mut Vec<u8>,
    outgoing: &mut Vec<u8>,
) -> Result<(), String> {
    let mut buf = vec![0u8; app_out.len() + 1024];
    loop {
        match w.encrypt(app_out, &mut buf) {
            Ok(n) => {
                outgoing.extend_from_slice(&buf[..n]);
                app_out.clear();
                return Ok(());
            }
            Err(EncryptError::InsufficientSize(e)) => buf.resize(e.required_size, 0),
            Err(e) => return Err(format!("TLS: {:?}", e)),
        }
    }
}
