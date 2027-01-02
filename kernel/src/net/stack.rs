//! Stack TCP/IP (smoltcp) sopra i nostri driver: DHCP, server web, download.

use super::catalogo;
use super::ntp::Ntp;
use super::fetch::{Fetch, Target};
use super::http::{self, Action, CatalogKind};
use super::{IPV4, NetDevice};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{self, Device, DeviceCapabilities, Medium};
use smoltcp::socket::{dhcpv4, dns};
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpAddress, IpCidr, Ipv4Address};

// --- Adattatore fra il nostro driver e smoltcp ---

struct SmolDev<'a> {
    dev: &'a mut dyn NetDevice,
}

struct RxTok(Vec<u8>);

struct TxTok<'a> {
    dev: &'a mut dyn NetDevice,
}

impl phy::RxToken for RxTok {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}

impl phy::TxToken for TxTok<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut buf = vec![0u8; len];
        let r = f(&mut buf);
        if self.dev.send(&buf) {
            super::TX_FAILS.store(0, Ordering::Relaxed);
        } else {
            super::TX_FAILS.fetch_add(1, Ordering::Relaxed);
        }
        r
    }
}

impl Device for SmolDev<'_> {
    type RxToken<'b>
        = RxTok
    where
        Self: 'b;
    type TxToken<'b>
        = TxTok<'b>
    where
        Self: 'b;

    fn receive(&mut self, _t: Instant) -> Option<(RxTok, TxTok<'_>)> {
        let mut pkt = None;
        // Le trame con errori vengono scartate dal driver: si passa alla successiva.
        while pkt.is_none() && self.dev.recv(&mut |d| pkt = Some(d.to_vec())) {}
        if pkt.is_some() {
            super::RX_FRAMES.fetch_add(1, Ordering::Relaxed);
        }
        pkt.map(|p| (RxTok(p), TxTok { dev: &mut *self.dev }))
    }

    fn transmit(&mut self, _t: Instant) -> Option<TxTok<'_>> {
        Some(TxTok { dev: &mut *self.dev })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = 1514;
        c
    }
}

// --- Stack ---

#[allow(dead_code)] // gateway e DNS serviranno per HTTPS e i nomi (Hugging Face, Ollama)
pub struct NetConfig {
    pub address: String,
    pub gateway: Option<Ipv4Address>,
    pub dns: Vec<Ipv4Address>,
}

/// Cosa fare quando una richiesta di rete finisce.
enum Purpose {
    /// Risposta a una richiesta al catalogo.
    Reply { conn: usize, epoch: u64, kind: CatalogKind },
    /// Manifest Ollama: poi si scarica il GGUF.
    OllamaManifest { name: String, tag: String },
    /// Ricerca nel registro Ollama: 0 = manifest, 1 = config, 2 = pagina dei tag.
    OllamaSearch { conn: usize, epoch: u64, name: String, tag: String, stage: u8, manifest: Option<catalogo::OllamaManifest>, config: Option<Vec<u8>> },
    /// Firmware per il driver GPU AMD.
    GpuFirmware { name: String, sha256: String },
    /// Kernel per la partizione sistema dell'SSD.
    SystemUpdate { sha256: String, slot: usize, prova: Option<u32>, version: String },
    /// Cluster: stato di un altro PC.
    ClusterStatus { name: String },
    /// Cluster, abbinamento: autorità dell'altro PC, poi il suo codice, poi l'abbinamento.
    ClusterCa { conn: usize, epoch: u64, addr: String, mine: String },
    ClusterCode { conn: usize, epoch: u64 },
    ClusterPair { conn: usize, epoch: u64, key: String },
    /// Cluster: avviso a un PC tolto dall'elenco (risposta ignorata).
    ClusterNotify,
}

/// Richiesta inoltrata a un altro PC del cluster: connessione del client, risposta già
/// cominciata, PC, e i dati per farla qui se l'altro PC non risponde.
struct Relay {
    f: Fetch,
    conn: usize,
    epoch: u64,
    begun: bool,
    peer: String,
    path: String,
    body: Vec<u8>,
    api: Option<http::Api>,
}

pub struct Stack {
    iface: Interface,
    sockets: SocketSet<'static>,
    dhcp: SocketHandle,
    dns: SocketHandle,
    http: http::Server,
    /// Download del modello (uno alla volta).
    download: Option<Fetch>,
    /// Pezzi successivi di un modello diviso, da scaricare dopo quello in corso.
    parts: Vec<(String, String, Option<String>)>,
    /// Scaricamento interrotto da un riavvio già cercato (una volta, a rete pronta).
    resume_checked: bool,
    /// Richieste brevi (catalogo, manifest).
    tasks: Vec<(Fetch, Purpose)>,
    /// Cluster: richieste inoltrate agli altri PC e ultimo giro delle richieste di stato.
    relays: Vec<Relay>,
    /// Cluster: richieste del ciclo principale agli altri PC (modello diviso) in corso.
    calls: Vec<(u64, Fetch)>,
    cluster_at: Instant,
    /// Ora dalla rete.
    ntp: Ntp,
    /// Nome nella rete locale (`allm.local`).
    mdns: super::mdns::Mdns,
    /// Ultimo controllo e ultimo stato del collegamento (si aggiorna dal vivo).
    link_checked: Instant,
    link: (bool, &'static str),
    start_tsc: u64,
    next_port: u16,
    pub config: Option<NetConfig>,
    /// Lavori pesanti per il ciclo principale (caricamento modelli, chat).
    pub jobs: Vec<Action>,
    /// Sorveglianza della scheda: trame viste, ultima ricezione, sonda ARP in corso, ultimo
    /// riavvio della scheda e attesa minima prima del prossimo (raddoppia se non serve).
    nic: NicWatch,
}

struct NicWatch {
    rx_seen: u64,
    last_rx: Instant,
    probe_at: Option<Instant>,
    restart_at: Option<Instant>,
    rx_after_restart: bool,
    gap_s: i64,
}

/// Senza trame ricevute per questo tempo si chiede il MAC del gateway (ARP); se non arriva
/// nulla entro `PROBE_MS` la scheda si considera sorda e si riavvia.
const NIC_QUIET_MS: i64 = 15_000;
const NIC_PROBE_MS: i64 = 3_000;
/// Trame rifiutate di fila (anello di trasmissione bloccato) prima del riavvio.
const NIC_TX_FAILS: u32 = 20;

fn now(start_tsc: u64) -> Instant {
    Instant::from_micros(crate::arch::cpu::elapsed_us(start_tsc) as i64)
}

fn random_seed() -> u64 {
    let mut v: u64 = crate::arch::cpu::rdtsc();
    for _ in 0..4 {
        let mut r: u64 = 0;
        let ok: u8;
        unsafe { core::arch::asm!("rdrand {}", "setc {}", out(reg) r, out(reg_byte) ok, options(nomem, nostack)) };
        if ok != 0 {
            v ^= r;
            break;
        }
    }
    v
}

impl Stack {
    pub fn new(dev: &mut dyn NetDevice) -> Self {
        let mac = dev.mac();
        super::RX_WINDOW.store(super::rx_window(dev.rx_ring()), Ordering::Relaxed);
        let start_tsc = crate::arch::cpu::rdtsc();
        let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
        let seed = if crate::arch::cpu::detect().features.rdrand { random_seed() } else { start_tsc };
        cfg.random_seed = seed;
        let iface = Interface::new(cfg, &mut SmolDev { dev }, now(start_tsc));
        let mut sockets = SocketSet::new(Vec::new());
        let dhcp = sockets.add(dhcpv4::Socket::new());
        let dns = sockets.add(dns::Socket::new(&[], Vec::new()));
        let ntp = Ntp::new(&mut sockets);
        let mdns = super::mdns::Mdns::new(&mut sockets, mac);
        super::cluster::MAC_TAIL.store(((mac[4] as u32) << 8) | mac[5] as u32, Ordering::Relaxed);
        // Porta 80: pagina web e API OpenAI; 443: le stesse in HTTPS; 11434: la porta abituale
        // di Ollama (HTTP o HTTPS, riconosciuto dal primo byte).
        let http = http::Server::new(&mut sockets, &[(80, 8), (443, 8), (11434, 4)]);
        Stack {
            iface,
            sockets,
            dhcp,
            dns,
            http,
            download: None,
            parts: Vec::new(),
            resume_checked: false,
            tasks: Vec::new(),
            relays: Vec::new(),
            calls: Vec::new(),
            cluster_at: Instant::from_millis(0),
            ntp,
            mdns,
            link_checked: Instant::from_millis(0),
            link: (false, ""),
            start_tsc,
            next_port: 49152 + (seed % 8192) as u16,
            config: None,
            jobs: Vec::new(),
            nic: NicWatch {
                rx_seen: 0,
                last_rx: Instant::from_millis(0),
                probe_at: None,
                restart_at: None,
                rx_after_restart: false,
                gap_s: 60,
            },
        }
    }

    /// Sorveglianza della scheda principale: se non riceve più nulla (nemmeno la risposta
    /// ARP del gateway) o rifiuta le trasmissioni, la si reinizializza. Con il cavo staccato
    /// o senza indirizzo non si giudica.
    fn watch_nic(&mut self, t: Instant, dev: &mut dyn NetDevice, events: &mut Vec<String>) {
        let w = &mut self.nic;
        let rx = super::RX_FRAMES.load(Ordering::Relaxed);
        if rx != w.rx_seen {
            w.rx_after_restart = true;
            w.rx_seen = rx;
            w.last_rx = t;
            w.probe_at = None;
        }
        let ip = super::IPV4.load(Ordering::Relaxed);
        let gw = super::GATEWAY.load(Ordering::Relaxed);
        if !self.link.0 || ip == 0 || gw == 0 {
            w.last_rx = t;
            w.probe_at = None;
            return;
        }
        let tx_stuck = super::TX_FAILS.load(Ordering::Relaxed) >= NIC_TX_FAILS;
        let quiet = (t - w.last_rx).total_millis() as i64;
        let deaf = match w.probe_at {
            None => {
                if quiet > NIC_QUIET_MS {
                    let mac = dev.mac();
                    let mut f = Vec::with_capacity(60);
                    f.extend_from_slice(&[0xff; 6]);
                    f.extend_from_slice(&mac);
                    f.extend_from_slice(&[0x08, 0x06, 0, 1, 0x08, 0, 6, 4, 0, 1]);
                    f.extend_from_slice(&mac);
                    f.extend_from_slice(&ip.to_be_bytes());
                    f.extend_from_slice(&[0; 6]);
                    f.extend_from_slice(&gw.to_be_bytes());
                    dev.send(&f);
                    w.probe_at = Some(t);
                }
                false
            }
            Some(p) => (t - p).total_millis() as i64 > NIC_PROBE_MS,
        };
        if !deaf && !tx_stuck {
            return;
        }
        if w.restart_at.is_some_and(|r| ((t - r).total_millis() as i64) < w.gap_s * 1000) {
            return;
        }
        let why = if tx_stuck {
            format!("la scheda rifiuta le trasmissioni ({} trame di fila)", NIC_TX_FAILS)
        } else {
            format!("nessuna trama ricevuta da {} s, nemmeno la risposta ARP del gateway", quiet / 1000)
        };
        let what = dev.restart();
        super::TX_FAILS.store(0, Ordering::Relaxed);
        // Se dal riavvio precedente la scheda non ha ricevuto nulla, riavviarla subito di nuovo
        // non serve: il prossimo tentativo aspetta il doppio (fino a 15 minuti).
        w.gap_s = if w.restart_at.is_some() && !w.rx_after_restart { (w.gap_s * 2).min(900) } else { 60 };
        w.rx_after_restart = false;
        w.restart_at = Some(t);
        w.last_rx = t;
        w.probe_at = None;
        let n = super::NIC_RESTARTS.fetch_add(1, Ordering::Relaxed) + 1;
        let text = format!("{}: {} ({})", crate::sysinfo::rfc3339(crate::sysinfo::unix_now()), why, what);
        *super::NIC_LAST.lock() = text;
        events.push(format!("  \x1b[93m[ !! ]\x1b[0m Sorveglianza della rete ({}° riavvio della scheda): {}: {}", n, why, what));
    }

    pub fn poll(&mut self, dev: &mut dyn NetDevice, events: &mut Vec<String>) {
        let t = now(self.start_tsc);
        // Collegamento: un cambio (cavo, switch) si vede subito nella pagina e nella console.
        if (t - self.link_checked).total_millis() >= 1000 {
            self.link_checked = t;
            let l = dev.link();
            let cur = (l.up, if l.up { l.speed } else { "nessun collegamento" });
            if cur != self.link {
                if !self.link.1.is_empty() {
                    events.push(format!("         Collegamento di rete: {}", cur.1));
                }
                self.link = cur;
                crate::sysinfo::update(|i| i.link = String::from(cur.1));
            }
        }
        // Socket chiusi dal client HTTP nel giro scorso: il giro qui sotto spedisce il loro
        // reset, poi si tolgono.
        let closed: Vec<SocketHandle> = core::mem::take(&mut *super::fetch::CLOSED.lock());
        self.iface.poll(t, &mut SmolDev { dev }, &mut self.sockets);
        for h in closed {
            self.sockets.remove(h);
        }
        self.watch_nic(t, dev, events);

        // DHCP
        // Si copiano i dati dell'evento: l'evento tiene in prestito il socket DHCP.
        let dhcp_event = match self.sockets.get_mut::<dhcpv4::Socket>(self.dhcp).poll() {
            Some(dhcpv4::Event::Configured(c)) => {
                Some(Some((c.address, c.router, c.dns_servers.iter().copied().collect::<Vec<Ipv4Address>>())))
            }
            Some(dhcpv4::Event::Deconfigured) => Some(None),
            None => None,
        };
        match dhcp_event {
            Some(Some((addr, router, dns_servers))) => {
                struct C {
                    router: Option<Ipv4Address>,
                    dns_servers: Vec<Ipv4Address>,
                }
                let c = C { router, dns_servers };
                self.iface.update_ip_addrs(|a| {
                    a.clear();
                    let _ = a.push(IpCidr::Ipv4(addr));
                });
                if let Some(r) = c.router {
                    let _ = self.iface.routes_mut().add_default_ipv4_route(r);
                } else {
                    self.iface.routes_mut().remove_default_ipv4_route();
                }
                IPV4.store(u32::from_be_bytes(addr.address().octets()), Ordering::Relaxed);
                let mut dns: Vec<Ipv4Address> = c.dns_servers.iter().copied().collect();
                if dns.is_empty() {
                    // Senza DNS dal DHCP si usa il router come server.
                    dns.extend(c.router);
                }
                let servers: Vec<IpAddress> = dns.iter().map(|a| IpAddress::Ipv4(*a)).collect();
                self.sockets.get_mut::<dns::Socket>(self.dns).update_servers(&servers);
                events.push(format!(
                    "  \x1b[92m[ ok ]\x1b[0m Rete configurata via DHCP: indirizzo IP {} (gateway {}) - interfaccia web: http://{}/",
                    addr,
                    c.router.map(|r| format!("{}", r)).unwrap_or_else(|| String::from("nessuno")),
                    addr.address()
                ));
                super::GATEWAY.store(c.router.map(|r| u32::from_be_bytes(r.octets())).unwrap_or(0), Ordering::Relaxed);
                self.config = Some(NetConfig { address: format!("{}", addr), gateway: c.router, dns });
            }
            Some(None) => {
                self.iface.update_ip_addrs(|a| a.clear());
                self.iface.routes_mut().remove_default_ipv4_route();
                IPV4.store(0, Ordering::Relaxed);
                // All'avvio smoltcp segnala "non configurato" prima di ogni richiesta:
                // è un avviso solo se un indirizzo c'era davvero.
                if self.config.take().is_some() {
                    events.push(String::from("  \x1b[93m[ !! ]\x1b[0m Rete: indirizzo DHCP perso"));
                }
            }
            None => {}
        }

        // Server web e download
        let status = self.status_json();
        let mut actions = Vec::new();
        self.http.poll(&mut self.sockets, &status, &mut actions);
        for a in actions {
            match a {
                Action::Download { url, name, sha256 } => self.start_download(&url, &name, sha256, "", t, events),
                Action::Forward { conn, epoch, peer, path, body, api } => self.forward(conn, epoch, peer, path, body, api, t, events),
                Action::ClusterAdd { conn, epoch, addr, mine } => {
                    *super::cluster::PENDING.lock() = None;
                    let f = super::tls::unverified_config().and_then(|cfg| {
                        Fetch::request("GET", &format!("https://{}/ca.pem", addr), "", Vec::new(), Target::Memory { max: 64 << 10 }, Some((cfg, String::from(super::cluster::TLS_NAME))), t)
                    });
                    match f {
                        Ok(f) => self.tasks.push((f, Purpose::ClusterCa { conn, epoch, addr, mine })),
                        Err(e) => self.http.respond(conn, epoch, http::json_response("502 Bad Gateway", &error_json(&e))),
                    }
                }
                Action::ClusterConfirm { conn, epoch, code } => {
                    let pending = super::cluster::PENDING.lock().as_ref().map(|p| (p.addr.clone(), p.mine.clone(), p.ca.clone()));
                    let started = pending.ok_or_else(|| String::from("nessun abbinamento in corso: aggiungi prima il PC")).and_then(|(addr, mine, ca)| {
                        let (body, key) = super::cluster::pair_body(&code, &mine)?;
                        let cfg = super::tls::pinned_config(&ca)?;
                        let f = Fetch::request(
                            "POST",
                            &format!("https://{}/api/cluster/abbina", addr),
                            "Content-Type: application/json\r\n",
                            body.into_bytes(),
                            Target::Memory { max: 64 << 10 },
                            Some((cfg, String::from(super::cluster::TLS_NAME))),
                            t,
                        )?;
                        Ok((f, key))
                    });
                    match started {
                        Ok((f, key)) => self.tasks.push((f, Purpose::ClusterPair { conn, epoch, key })),
                        Err(e) => self.http.respond(conn, epoch, http::json_response("400 Bad Request", &error_json(&e))),
                    }
                }
                Action::ClusterNotify { addr, token, cfg } => {
                    if let Some(cfg) = cfg {
                        let headers = format!("Authorization: Bearer {}\r\nContent-Type: application/json\r\n", token);
                        if let Ok(f) = Fetch::request(
                            "POST",
                            &format!("https://{}/api/cluster/dimentica", addr),
                            &headers,
                            Vec::from(&b"{}"[..]),
                            Target::Memory { max: 4096 },
                            Some((cfg, String::from(super::cluster::TLS_NAME))),
                            t,
                        ) {
                            self.tasks.push((f, Purpose::ClusterNotify));
                        }
                    }
                }
                Action::CancelDownload => {
                    let parts = core::mem::take(&mut self.parts);
                    if let Some(d) = self.download.as_mut().filter(|d| d.active()) {
                        d.cancel(&mut self.sockets);
                        events.push(format!(
                            "         Download annullato: {}{}",
                            d.origin,
                            if parts.is_empty() { String::new() } else { format!(" (e altri {} pezzi)", parts.len()) }
                        ));
                    }
                }
                Action::DownloadParts(mut parts) => {
                    if !parts.is_empty() {
                        let (url, name, sha256) = parts.remove(0);
                        self.parts = parts;
                        self.start_download(&url, &name, sha256, "", t, events);
                    }
                }
                Action::OllamaPull { name, tag } => {
                    let accept = "Accept: application/vnd.docker.distribution.manifest.v2+json\r\n";
                    match Fetch::new(&catalogo::ollama_manifest_url(&name, &tag), accept, Target::Memory { max: 1 << 20 }, t) {
                        Ok(f) => {
                            events.push(format!("         Ollama: richiesta del modello {}:{}", name, tag));
                            self.tasks.push((f, Purpose::OllamaManifest { name, tag }));
                        }
                        Err(e) => events.push(format!("  \x1b[93m[ !! ]\x1b[0m Ollama: {}", e)),
                    }
                }
                Action::SystemUpdate { url, sha256, slot, prova, version } => {
                    match Fetch::new(&url, "", Target::Memory { max: crate::disco::SLOT_MAX as usize }, t) {
                        Ok(f) => {
                            crate::disco::set_update_status("scaricamento del kernel");
                            events.push(format!("         Aggiornamento: scaricamento del kernel {} da {}", version, url));
                            self.tasks.push((f, Purpose::SystemUpdate { sha256, slot, prova, version }));
                        }
                        Err(e) => crate::disco::set_update_status(&format!("errore: {}", e)),
                    }
                }
                Action::GpuFirmware { url, files } => {
                    for (name, sha256) in files {
                        let full = format!("{}{}{}", url, if url.ends_with('/') { "" } else { "/" }, name);
                        match Fetch::new(&full, "", Target::Memory { max: 4 << 20 }, t) {
                            Ok(f) => self.tasks.push((f, Purpose::GpuFirmware { name, sha256 })),
                            Err(e) => events.push(format!("  \x1b[93m[ !! ]\x1b[0m Firmware GPU {}: {}", name, e)),
                        }
                    }
                }
                Action::Catalog { conn, epoch, kind: CatalogKind::OllamaSearch { name, tag } } => {
                    let accept = "Accept: application/vnd.docker.distribution.manifest.v2+json\r\n";
                    match Fetch::new(&catalogo::ollama_manifest_url(&name, &tag), accept, Target::Memory { max: 1 << 20 }, t) {
                        Ok(f) => self.tasks.push((f, Purpose::OllamaSearch { conn, epoch, name, tag, stage: 0, manifest: None, config: None })),
                        Err(e) => self.http.respond(conn, epoch, http::json_response("400 Bad Request", &error_json(&e))),
                    }
                }
                Action::Catalog { conn, epoch, kind } => {
                    let url = match &kind {
                        CatalogKind::HfSearch(q) => catalogo::hf_search_url(q),
                        CatalogKind::HfFiles { repo, .. } => catalogo::hf_files_url(repo),
                        CatalogKind::OllamaSearch { .. } => unreachable!(),
                    };
                    match Fetch::new(&url, "", Target::Memory { max: 8 << 20 }, t) {
                        Ok(f) => self.tasks.push((f, Purpose::Reply { conn, epoch, kind })),
                        Err(e) => self.http.respond(conn, epoch, http::json_response("400 Bad Request", &error_json(&e))),
                    }
                }
                other => self.jobs.push(other),
            }
        }
        let dns = self.dns;
        if self.config.is_some() {
            self.ntp.poll(&mut self.iface, &mut self.sockets, dns, t, events);
        }
        // Nome nella rete (mDNS): domande di prova, annunci, risposte.
        self.mdns.poll(&mut self.iface, &mut self.sockets, super::IPV4.load(Ordering::Relaxed), t, events);
        // Scaricamento interrotto da un riavvio: riprende dal punto salvato sull'SSD.
        if self.config.is_some() && !self.resume_checked {
            self.resume_checked = true;
            self.resume_saved(t, events);
        }
        let mut next_part = false;
        if let Some(d) = self.download.as_mut() {
            let was_active = d.active();
            d.poll(&mut self.iface, &mut self.sockets, dns, &mut self.next_port, t, events);
            if was_active && d.state == super::fetch::State::Failed {
                events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download fallito ({}): {}", d.url, d.error));
                if !self.parts.is_empty() {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Modello diviso: {} pezzi non scaricati", self.parts.len()));
                    self.parts.clear();
                }
            }
            next_part = was_active && d.state == super::fetch::State::Done && !self.parts.is_empty();
        }
        // Modello diviso: finito un pezzo, il successivo.
        if next_part {
            let (url, name, sha256) = self.parts.remove(0);
            self.start_download(&url, &name, sha256, "", t, events);
        }
        let busy = self.download.as_ref().is_some_and(|d| d.active())
            || !self.parts.is_empty()
            || self.tasks.iter().any(|(_, p)| matches!(p, Purpose::OllamaManifest { .. }));
        // Le richieste accettate dal server HTTP sono già state avviate qui sopra.
        if !busy {
            http::DOWNLOAD_BUSY.store(false, Ordering::Relaxed);
        }
        // Richieste brevi: si fanno avanzare e, se finite, si gestisce il risultato.
        let mut i = 0;
        while i < self.tasks.len() {
            let (f, _) = &mut self.tasks[i];
            f.poll(&mut self.iface, &mut self.sockets, dns, &mut self.next_port, t, events);
            if f.active() {
                i += 1;
                continue;
            }
            let (f, purpose) = self.tasks.remove(i);
            self.finish_task(f, purpose, t, events);
        }
        if self.config.is_some() {
            self.cluster_poll(t, events);
        }
    }

    /// Cluster: richieste di stato agli altri PC (ogni `POLL_MS`) e inoltri in corso.
    fn cluster_poll(&mut self, t: Instant, events: &mut Vec<String>) {
        if (t - self.cluster_at).total_millis() as i64 >= super::cluster::POLL_MS {
            self.cluster_at = t;
            let asks: Vec<(String, String, String, alloc::sync::Arc<rustls::ClientConfig>)> = match super::cluster::PEERS.try_lock() {
                Some(mut peers) => peers
                    .iter_mut()
                    .filter(|p| !p.polling && p.cfg.is_some())
                    .map(|p| {
                        p.polling = true;
                        (p.name.clone(), p.addr.clone(), p.token.clone(), p.cfg.clone().unwrap())
                    })
                    .collect(),
                None => Vec::new(),
            };
            for (name, addr, token, cfg) in asks {
                let headers = format!("Authorization: Bearer {}\r\n", token);
                match Fetch::request(
                    "GET",
                    &format!("https://{}/api/cluster/nodo", addr),
                    &headers,
                    Vec::new(),
                    Target::Memory { max: 1 << 20 },
                    Some((cfg, String::from(super::cluster::TLS_NAME))),
                    t,
                ) {
                    Ok(f) => self.tasks.push((f, Purpose::ClusterStatus { name })),
                    Err(e) => super::cluster::update(&name, Err(e)),
                }
            }
        }
        let dns = self.dns;
        // Richieste del ciclo principale (modello diviso fra i PC): partono qui, la risposta
        // torna a chi aspetta in `cluster::call`.
        for c in super::cluster::take_calls() {
            let f = super::cluster::target(&c.peer).ok_or_else(|| format!("il PC {} non è abbinato", c.peer)).and_then(|(addr, token, cfg)| {
                let headers = format!("Authorization: Bearer {}\r\nContent-Type: application/octet-stream\r\n", token);
                let mut f = Fetch::request(
                    "POST",
                    &format!("https://{}{}", addr, c.path),
                    &headers,
                    c.body,
                    Target::Memory { max: 64 << 20 },
                    Some((cfg, String::from(super::cluster::TLS_NAME))),
                    t,
                )?;
                f.quiet_ms = c.quiet_ms;
                Ok(f)
            });
            match f {
                Ok(f) => self.calls.push((c.id, f)),
                Err(e) => super::cluster::call_done(c.id, Err(e)),
            }
        }
        let mut i = 0;
        while i < self.calls.len() {
            let (_, f) = &mut self.calls[i];
            f.poll(&mut self.iface, &mut self.sockets, dns, &mut self.next_port, t, events);
            if f.active() {
                i += 1;
                continue;
            }
            let (id, f) = self.calls.remove(i);
            let r = if f.state == super::fetch::State::Done { Ok(f.body) } else { Err(f.error) };
            super::cluster::call_done(id, r);
        }
        let mut i = 0;
        while i < self.relays.len() {
            let r = &mut self.relays[i];
            r.f.poll(&mut self.iface, &mut self.sockets, dns, &mut self.next_port, t, events);
            if !r.f.relay.is_empty() {
                let data = core::mem::take(&mut r.f.relay);
                let alive = if r.begun {
                    self.http.stream_push(r.conn, r.epoch, &data)
                } else {
                    r.begun = true;
                    self.http.stream_begin(r.conn, r.epoch, data)
                };
                // Il client se n'è andato: si chiude anche la richiesta all'altro PC (che così
                // smette di generare).
                if !alive {
                    r.f.cancel(&mut self.sockets);
                }
            }
            if r.f.active() {
                i += 1;
                continue;
            }
            let r = self.relays.remove(i);
            if r.begun {
                self.http.stream_end(r.conn, r.epoch);
                continue;
            }
            // L'altro PC non ha risposto: la richiesta la fa questo PC (come senza cluster).
            super::cluster::mark_down(&r.peer, &r.f.error);
            events.push(format!(
                "  \x1b[93m[ !! ]\x1b[0m Cluster: {} non risponde ({}): la richiesta {} la fa questo PC",
                r.peer, r.f.error, r.path
            ));
            match r.api {
                Some(api) => self.jobs.push(Action::Chat { conn: r.conn, epoch: r.epoch, body: r.body, api }),
                None => self.http.respond(
                    r.conn,
                    r.epoch,
                    super::cluster::api_error(&r.path, "502 Bad Gateway", &format!("il PC {} del cluster non risponde", r.peer)),
                ),
            }
        }
    }

    /// Cluster: inoltra una richiesta di un modello al PC `peer`.
    #[allow(clippy::too_many_arguments)]
    fn forward(&mut self, conn: usize, epoch: u64, peer: String, path: String, body: Vec<u8>, api: Option<http::Api>, t: Instant, events: &mut Vec<String>) {
        let f = super::cluster::target(&peer).ok_or_else(|| String::from("PC non abbinato")).and_then(|(addr, token, cfg)| {
            let headers = format!(
                "Authorization: Bearer {}\r\n{}: {}\r\nContent-Type: application/json\r\n",
                token,
                super::cluster::HOP_HEADER,
                super::cluster::my_name()
            );
            Fetch::request("POST", &format!("https://{}{}", addr, path), &headers, body.clone(), Target::Relay, Some((cfg, String::from(super::cluster::TLS_NAME))), t)
        });
        match f {
            Ok(f) => self.relays.push(Relay { f, conn, epoch, begun: false, peer, path, body, api }),
            Err(e) => {
                events.push(format!("  \x1b[93m[ !! ]\x1b[0m Cluster: inoltro a {} non avviato ({}): la richiesta la fa questo PC", peer, e));
                match api {
                    Some(api) => self.jobs.push(Action::Chat { conn, epoch, body, api }),
                    None => self.http.respond(conn, epoch, super::cluster::api_error(&path, "502 Bad Gateway", &e)),
                }
            }
        }
    }

    fn status_json(&self) -> String {
        let info = crate::sysinfo::get();
        let dl = self.download.as_ref().map(|d| d.json()).unwrap_or_else(|| String::from("null"));
        let (free, largest) = crate::phys::stats();
        format!(
            "{{\"versione\":\"{}\",\"cpu\":\"{}\",\"cpu_logiche\":{},\"core_p\":{},\"core_e\":{},\"simd\":\"{}\",\
             \"ram_byte\":{},\"memoria_libera_byte\":{},\"memoria_blocco_max_byte\":{},\"heap_usato_byte\":{},\"heap_byte\":{},\"gflops\":{:.0},\"banda_memoria_gbs\":{:.1},\
             \"rete\":\"{}\",\"collegamento\":\"{}\",\"ip\":\"{}\",\"nome_rete\":\"{}\",\"gpu\":\"{}\",\"firmware\":\"{}\",\
             \"attivo_da_s\":{},\"ora\":\"{}\",\"ora_da_rete\":{},\"https\":{},\"download\":{},\"file\":{},\"archivio\":{},\"caricamento\":{},\"modello\":{},\"visione\":{},\"immagini\":{},\"gpu_elenco\":{},\"riposo_s\":{},\"cpu_energia\":{},\"iommu\":{},\"secure_boot\":{{\"stato\":\"{}\",\"testo\":\"{}\",\"testo_en\":\"{}\"}}}}",
            crate::VERSION,
            http::json_escape(&info.cpu),
            info.cpus,
            info.cores_p,
            info.cores_e,
            info.simd,
            info.ram_bytes,
            free,
            largest,
            crate::mem::heap_used(),
            crate::mem::HEAP_SIZE,
            info.gflops,
            info.mem_bw_gbs,
            http::json_escape(&info.nic),
            http::json_escape(&info.link),
            self.config.as_ref().map(|c| c.address.clone()).unwrap_or_default(),
            http::json_escape(&super::mdns::NAME.try_lock().map(|n| n.clone()).unwrap_or_default()),
            http::json_escape(&info.gpus),
            http::json_escape(&info.firmware),
            crate::sysinfo::uptime_s(),
            crate::sysinfo::rfc3339(crate::sysinfo::unix_now()),
            crate::sysinfo::TIME_FROM_NET.load(Ordering::Relaxed),
            match super::certificati::fingerprint() {
                Some(f) => format!(
                    "{{\"impronta\":\"{}\",\"ultimo_errore\":\"{}\"}}",
                    f,
                    http::json_escape(&http::TLS_LAST_ERROR.try_lock().map(|e| e.clone()).unwrap_or_default())
                ),
                None => String::from("null"),
            },
            dl,
            http::files_json(),
            crate::disco::archive_json(),
            crate::ai::load_progress_json(),
            http::MODEL_INFO.lock().clone().unwrap_or_else(|| String::from("null")),
            crate::ai::vision_file().map_or(String::from("null"), |f| format!("\"{}\"", http::json_escape(&f))),
            crate::ai::vision_enabled(),
            crate::gpu::json(&info.gpu_list),
            crate::riposo::seconds(),
            crate::riposo::cpu_json(),
            crate::iommu::summary_json(),
            crate::secureboot::state().0,
            crate::secureboot::state().1,
            crate::secureboot::state().2
        )
    }
}

impl Stack {
    pub fn respond(&mut self, conn: usize, epoch: u64, resp: Vec<u8>) {
        self.http.respond(conn, epoch, resp);
    }
    pub fn stream_begin(&mut self, conn: usize, epoch: u64, header: Vec<u8>) -> bool {
        self.http.stream_begin(conn, epoch, header)
    }
    pub fn stream_push(&mut self, conn: usize, epoch: u64, data: &[u8]) -> bool {
        self.http.stream_push(conn, epoch, data)
    }
    pub fn stream_end(&mut self, conn: usize, epoch: u64) {
        self.http.stream_end(conn, epoch)
    }
}

fn error_json(e: &str) -> String {
    format!("{{\"errore\":\"{}\"}}", http::json_escape(e))
}

/// Risposta `{"ok":true}` o l'errore che contiene (risposte degli altri PC del cluster).
fn ok_or_error(body: &[u8]) -> Result<(), String> {
    let j = core::str::from_utf8(body).ok().and_then(|s| crate::json::parse(s).ok()).ok_or("risposta non valida")?;
    if j.get("ok").and_then(crate::json::Json::as_bool) == Some(true) {
        return Ok(());
    }
    Err(String::from(j.get("errore").and_then(crate::json::Json::as_str).unwrap_or("rifiutato")))
}

/// Certificato PEM (il primo) in DER.
fn pem_to_der(pem: &[u8]) -> Result<Vec<u8>, String> {
    let text = core::str::from_utf8(pem).map_err(|_| String::from("certificato non valido"))?;
    let start = text.find("-----BEGIN CERTIFICATE-----").ok_or("certificato non valido")? + 27;
    let end = text[start..].find("-----END CERTIFICATE-----").ok_or("certificato non valido")? + start;
    let b64: String = text[start..end].chars().filter(|c| !c.is_whitespace()).collect();
    allm_llm::immagine::base64(&b64).map_err(|_| String::from("certificato non valido"))
}

impl Stack {
    fn start_download(&mut self, url: &str, name: &str, sha256: Option<String>, headers: &str, t: Instant, events: &mut Vec<String>) {
        if self.download.as_ref().is_some_and(|d| d.active()) {
            events.push(String::from("  [ !! ] Download già in corso: richiesta ignorata"));
            return;
        }
        let name = if name.is_empty() { String::from("modello.gguf") } else { String::from(name) };
        if http::FILES.lock().iter().any(|f| f.name == name) {
            events.push(format!("  \x1b[93m[ !! ]\x1b[0m {} è già stato scaricato: eliminalo prima di scaricarlo di nuovo", name));
            return;
        }
        match Fetch::new(url, headers, Target::File { name: name.clone(), expected_sha256: sha256 }, t) {
            Ok(mut f) => {
                events.push(format!("         Download avviato: {} -> {}", url, name));
                // I pezzi successivi vanno nel punto di ripresa (riavvio a metà).
                f.parts = self.parts.clone();
                self.download = Some(f);
            }
            Err(e) => events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download non avviato ({}): {}", url, e)),
        }
    }

    /// All'avvio, a rete pronta: lo scaricamento interrotto dal riavvio precedente, se c'è.
    fn resume_saved(&mut self, t: Instant, events: &mut Vec<String>) {
        let (p, saver) = match super::ripresa::load() {
            None => return,
            Some(Err(e)) => {
                events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download: {}", e));
                return;
            }
            Some(Ok(x)) => x,
        };
        if http::FILES.lock().iter().any(|f| f.name == p.name) || self.download.as_ref().is_some_and(|d| d.active()) {
            saver.discard();
            return;
        }
        let (name, written, total, parts) = (p.name.clone(), p.written, p.total, p.parts.clone());
        match Fetch::from_point(p, saver, t) {
            Ok(f) => {
                events.push(format!(
                    "         Download interrotto dal riavvio: riprendo {} da {} MiB su {}{}",
                    name,
                    written >> 20,
                    total >> 20,
                    if parts.is_empty() { String::new() } else { format!(" (poi altri {} pezzi)", parts.len()) }
                ));
                http::DOWNLOAD_BUSY.store(true, Ordering::Relaxed);
                self.parts = parts;
                self.download = Some(f);
            }
            Err((e, saver)) => {
                saver.discard();
                events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download interrotto dal riavvio non ripreso ({}): spazio liberato", e));
            }
        }
    }

    fn finish_task(&mut self, f: Fetch, purpose: Purpose, t: Instant, events: &mut Vec<String>) {
        let ok = f.state == super::fetch::State::Done;
        match purpose {
            Purpose::ClusterStatus { name } => {
                super::cluster::update(&name, if ok { Ok(&f.body) } else { Err(f.error.clone()) });
            }
            Purpose::ClusterNotify => {
                if !ok {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Cluster: avviso al PC tolto non riuscito ({})", f.error));
                }
            }
            Purpose::ClusterCa { conn, epoch, addr, mine } => {
                let ca = if ok { pem_to_der(&f.body) } else { Err(f.error.clone()) };
                let next = ca.and_then(|ca| {
                    let cfg = super::tls::pinned_config(&ca)?;
                    let f = Fetch::request(
                        "POST",
                        &format!("https://{}/api/cluster/codice", addr),
                        "Content-Type: application/json\r\n",
                        Vec::from(&b"{}"[..]),
                        Target::Memory { max: 4096 },
                        Some((cfg, String::from(super::cluster::TLS_NAME))),
                        t,
                    )?;
                    *super::cluster::PENDING.lock() = Some(super::cluster::Pending { addr: addr.clone(), mine, ca });
                    Ok(f)
                });
                match next {
                    Ok(f) => self.tasks.push((f, Purpose::ClusterCode { conn, epoch })),
                    Err(e) => self.http.respond(conn, epoch, http::json_response("502 Bad Gateway", &error_json(&format!("{}: {}", addr, e)))),
                }
            }
            Purpose::ClusterCode { conn, epoch } => {
                let answer = if ok { ok_or_error(&f.body) } else { Err(f.error.clone()) };
                let resp = match answer {
                    Ok(()) => {
                        let p = super::cluster::PENDING.lock();
                        let (addr, fp) = p.as_ref().map(|p| (p.addr.clone(), super::cluster::fingerprint(&p.ca))).unwrap_or_default();
                        http::json_response(
                            "200 OK",
                            &format!("{{\"ok\":true,\"indirizzo\":\"{}\",\"impronta\":\"{}\"}}", http::json_escape(&addr), fp),
                        )
                    }
                    Err(e) => {
                        *super::cluster::PENDING.lock() = None;
                        http::json_response("502 Bad Gateway", &error_json(&e))
                    }
                };
                self.http.respond(conn, epoch, resp);
            }
            Purpose::ClusterPair { conn, epoch, key } => {
                // L'abbinamento in corso resta finché non riesce (un codice sbagliato si riprova).
                let pending = super::cluster::PENDING.lock().as_ref().map(|p| super::cluster::Pending { addr: p.addr.clone(), mine: p.mine.clone(), ca: p.ca.clone() });
                let res = if ok {
                    match pending {
                        Some(p) => super::cluster::paired(p, &key, &f.body),
                        None => Err(String::from("nessun abbinamento in corso: aggiungi prima il PC")),
                    }
                } else {
                    Err(f.error.clone())
                };
                if res.is_ok() {
                    *super::cluster::PENDING.lock() = None;
                }
                let resp = match res {
                    Ok(name) => {
                        events.push(format!("  \x1b[92m[ ok ]\x1b[0m Cluster: abbinato a {}", name));
                        // Stato subito, senza aspettare il prossimo giro.
                        self.cluster_at = Instant::from_millis(0);
                        http::json_response("200 OK", &format!("{{\"ok\":true,\"nome\":\"{}\"}}", http::json_escape(&name)))
                    }
                    Err(e) => http::json_response("403 Forbidden", &error_json(&e)),
                };
                self.http.respond(conn, epoch, resp);
            }
            Purpose::Reply { conn, epoch, kind } => {
                let result = if !ok {
                    Err(f.error.clone())
                } else {
                    match &kind {
                        CatalogKind::HfSearch(_) => catalogo::hf_search_json(&f.body),
                        CatalogKind::HfFiles { arch, .. } => catalogo::hf_files_json(&f.body, arch),
                        CatalogKind::OllamaSearch { .. } => Err(String::from("richiesta non valida")),
                    }
                };
                let resp = match result {
                    Ok(j) => http::json_response("200 OK", &j),
                    Err(e) => http::json_response("502 Bad Gateway", &error_json(&e)),
                };
                self.http.respond(conn, epoch, resp);
            }
            Purpose::GpuFirmware { name, sha256 } => {
                if !ok {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Firmware GPU {}: {}", name, f.error));
                    return;
                }
                let mut h = crate::sha256::Sha256::new();
                h.update(&f.body);
                if crate::sha256::hex(&h.finish()) != sha256.to_ascii_lowercase() {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Firmware GPU {}: SHA-256 diverso", name));
                    return;
                }
                events.push(format!("         Firmware GPU {} ricevuto ({} byte, SHA-256 verificato)", name, f.body.len()));
                crate::amdgpu::set_firmware(&name, f.body);
                // Arrivati tutti: si salvano sull'SSD per l'avvio automatico della GPU.
                if crate::disco::has_system() && !self.tasks.iter().any(|(_, p)| matches!(p, Purpose::GpuFirmware { .. })) {
                    self.jobs.push(Action::GpuStep(String::from("salva")));
                }
            }
            Purpose::SystemUpdate { sha256, slot, prova, version } => {
                if !ok {
                    crate::disco::set_update_status(&format!("errore: {}", f.error));
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Aggiornamento: download non riuscito: {}", f.error));
                    return;
                }
                let mut h = crate::sha256::Sha256::new();
                h.update(&f.body);
                let got = crate::sha256::hex(&h.finish());
                if got != sha256 {
                    crate::disco::set_update_status("errore: SHA-256 del kernel scaricato diverso");
                    events.push(String::from("  \x1b[93m[ !! ]\x1b[0m Aggiornamento: SHA-256 del kernel scaricato diverso"));
                    return;
                }
                self.jobs.push(Action::WriteSlot { data: f.body, slot, prova, version });
            }
            Purpose::OllamaSearch { conn, epoch, name, tag, stage, manifest, config } => {
                // Passo successivo della catena (o risposta finale).
                let next = |url: String, stage: u8, manifest, config| (url, Purpose::OllamaSearch { conn, epoch, name: name.clone(), tag: tag.clone(), stage, manifest, config });
                let step = match stage {
                    0 => {
                        if !ok {
                            let msg = if f.error.contains("404") {
                                format!("{}:{} non c'è nel registro Ollama", name, tag)
                            } else {
                                format!("registro Ollama: {}", f.error)
                            };
                            self.http.respond(conn, epoch, http::json_response("404 Not Found", &error_json(&msg)));
                            return;
                        }
                        match catalogo::ollama_manifest(&f.body) {
                            Ok(m) => match m.config.clone() {
                                Some(d) => next(catalogo::ollama_blob_url(&name, &d), 1, Some(m), None),
                                None => next(catalogo::ollama_tags_url(&name), 2, Some(m), None),
                            },
                            Err(e) => {
                                self.http.respond(conn, epoch, http::json_response("502 Bad Gateway", &error_json(&e)));
                                return;
                            }
                        }
                    }
                    1 => next(catalogo::ollama_tags_url(&name), 2, manifest, if ok { Some(f.body) } else { None }),
                    _ => {
                        let tags = if ok { catalogo::ollama_tags(&f.body, &name) } else { Vec::new() };
                        let m = manifest.unwrap_or(catalogo::OllamaManifest { size: 0, from: String::new(), config: None, multimodal: false });
                        let j = catalogo::ollama_search_json(&name, &tag, &m, config.as_deref(), &tags);
                        self.http.respond(conn, epoch, http::json_response("200 OK", &j));
                        return;
                    }
                };
                let (url, purpose) = step;
                match Fetch::new(&url, "", Target::Memory { max: 4 << 20 }, t) {
                    Ok(f) => self.tasks.push((f, purpose)),
                    Err(e) => self.http.respond(conn, epoch, http::json_response("502 Bad Gateway", &error_json(&e))),
                }
            }
            Purpose::OllamaManifest { name, tag } => {
                if !ok {
                    events.push(format!("  \x1b[93m[ !! ]\x1b[0m Ollama {}:{}: {}", name, tag, f.error));
                    return;
                }
                match catalogo::ollama_model_blob(&f.body, &name) {
                    Ok((url, sha, size)) => {
                        let file = catalogo::ollama_file_name(&name, &tag);
                        events.push(format!("         Ollama {}:{}: {} MiB", name, tag, size >> 20));
                        self.start_download(&url, &file, Some(sha), "", t, events);
                    }
                    Err(e) => events.push(format!("  \x1b[93m[ !! ]\x1b[0m Ollama {}:{}: {}", name, tag, e)),
                }
            }
        }
    }
}
