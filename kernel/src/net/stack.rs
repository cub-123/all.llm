//! Stack TCP/IP (smoltcp) sopra i nostri driver: DHCP, server web, download.

use super::http::{self, Action, Download};
use super::{IPV4, NetDevice};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{self, Device, DeviceCapabilities, Medium};
use smoltcp::socket::dhcpv4;
use smoltcp::time::Instant;
use smoltcp::wire::{EthernetAddress, HardwareAddress, IpCidr, Ipv4Address};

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
        self.dev.send(&buf);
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

pub struct Stack {
    iface: Interface,
    sockets: SocketSet<'static>,
    dhcp: SocketHandle,
    http: http::Server,
    download: Option<Download>,
    start_tsc: u64,
    next_port: u16,
    pub config: Option<NetConfig>,
    /// Lavori pesanti per il ciclo principale (caricamento modelli, chat).
    pub jobs: Vec<Action>,
}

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
        let start_tsc = crate::arch::cpu::rdtsc();
        let mut cfg = Config::new(HardwareAddress::Ethernet(EthernetAddress(mac)));
        let seed = if crate::arch::cpu::detect().features.rdrand { random_seed() } else { start_tsc };
        cfg.random_seed = seed;
        let iface = Interface::new(cfg, &mut SmolDev { dev }, now(start_tsc));
        let mut sockets = SocketSet::new(Vec::new());
        let dhcp = sockets.add(dhcpv4::Socket::new());
        // Porta 80: pagina web e API OpenAI; 11434: la porta abituale di Ollama.
        let http = http::Server::new(&mut sockets, &[(80, 8), (11434, 4)]);
        Stack {
            iface,
            sockets,
            dhcp,
            http,
            download: None,
            start_tsc,
            next_port: 49152 + (seed % 8192) as u16,
            config: None,
            jobs: Vec::new(),
        }
    }

    pub fn poll(&mut self, dev: &mut dyn NetDevice, events: &mut Vec<String>) {
        let t = now(self.start_tsc);
        self.iface.poll(t, &mut SmolDev { dev }, &mut self.sockets);

        // DHCP
        match self.sockets.get_mut::<dhcpv4::Socket>(self.dhcp).poll() {
            Some(dhcpv4::Event::Configured(c)) => {
                let addr = c.address;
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
                let dns: Vec<Ipv4Address> = c.dns_servers.iter().copied().collect();
                events.push(format!(
                    "  \x1b[92m[ ok ]\x1b[0m Rete configurata via DHCP: indirizzo IP {} (gateway {}) - interfaccia web: http://{}/",
                    addr,
                    c.router.map(|r| format!("{}", r)).unwrap_or_else(|| String::from("nessuno")),
                    addr.address()
                ));
                self.config = Some(NetConfig { address: format!("{}", addr), gateway: c.router, dns });
            }
            Some(dhcpv4::Event::Deconfigured) => {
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
                Action::Download(url) => {
                    if self.download.as_ref().is_some_and(|d| d.active()) {
                        events.push(String::from("  [ !! ] Download già in corso: richiesta ignorata"));
                        continue;
                    }
                    self.next_port = if self.next_port >= 65000 { 49152 } else { self.next_port + 1 };
                    match Download::start(&url, &mut self.iface, &mut self.sockets, self.next_port, t) {
                        Ok(d) => {
                            events.push(format!("         Download avviato: {}", url));
                            self.download = Some(d);
                        }
                        Err(e) => events.push(format!("  \x1b[93m[ !! ]\x1b[0m Download non avviato ({}): {}", url, e)),
                    }
                }
                other => self.jobs.push(other),
            }
        }
        if let Some(d) = self.download.as_mut() {
            d.poll(&mut self.sockets, t, events);
        }
    }

    fn status_json(&self) -> String {
        let info = crate::sysinfo::get();
        let dl = self.download.as_ref().map(|d| d.json()).unwrap_or_else(|| String::from("null"));
        let (free, _) = crate::phys::stats();
        format!(
            "{{\"versione\":\"{}\",\"cpu\":\"{}\",\"cpu_logiche\":{},\"core_p\":{},\"core_e\":{},\"simd\":\"{}\",\
             \"ram_byte\":{},\"memoria_libera_byte\":{},\"gflops\":{:.0},\"banda_memoria_gbs\":{:.1},\
             \"rete\":\"{}\",\"collegamento\":\"{}\",\"ip\":\"{}\",\"gpu\":\"{}\",\"firmware\":\"{}\",\
             \"attivo_da_s\":{},\"download\":{},\"file\":{},\"modello\":{},\"gpu_elenco\":{}}}",
            crate::VERSION,
            http::json_escape(&info.cpu),
            info.cpus,
            info.cores_p,
            info.cores_e,
            info.simd,
            info.ram_bytes,
            free,
            info.gflops,
            info.mem_bw_gbs,
            http::json_escape(&info.nic),
            http::json_escape(&info.link),
            self.config.as_ref().map(|c| c.address.clone()).unwrap_or_default(),
            http::json_escape(&info.gpus),
            http::json_escape(&info.firmware),
            crate::sysinfo::uptime_s(),
            dl,
            http::files_json(),
            http::MODEL_INFO.lock().clone().unwrap_or_else(|| String::from("null")),
            crate::gpu::json(&info.gpu_list)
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
