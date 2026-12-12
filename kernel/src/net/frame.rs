//! Costruzione di trame Ethernet / IPv4 / UDP.

use alloc::vec::Vec;

pub const BROADCAST_MAC: [u8; 6] = [0xff; 6];
pub const BROADCAST_IP: [u8; 4] = [255, 255, 255, 255];

fn checksum(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    for chunk in data.chunks(2) {
        let w = if chunk.len() == 2 { u16::from_be_bytes([chunk[0], chunk[1]]) } else { (chunk[0] as u16) << 8 };
        sum += w as u32;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

pub struct UdpEndpoint {
    pub mac: [u8; 6],
    pub ip: [u8; 4],
    pub port: u16,
}

/// Trama UDP completa (senza checksum UDP, facoltativo in IPv4).
pub fn udp(src: &UdpEndpoint, dst: &UdpEndpoint, ip_id: u16, payload: &[u8]) -> Vec<u8> {
    let udp_len = 8 + payload.len();
    let ip_len = 20 + udp_len;
    let mut f = Vec::with_capacity(14 + ip_len);
    // Ethernet
    f.extend_from_slice(&dst.mac);
    f.extend_from_slice(&src.mac);
    f.extend_from_slice(&0x0800u16.to_be_bytes());
    // IPv4
    let ip_start = f.len();
    f.push(0x45);
    f.push(0);
    f.extend_from_slice(&(ip_len as u16).to_be_bytes());
    f.extend_from_slice(&ip_id.to_be_bytes());
    f.extend_from_slice(&0x4000u16.to_be_bytes()); // non frammentare
    f.push(64); // TTL
    f.push(17); // UDP
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(&src.ip);
    f.extend_from_slice(&dst.ip);
    let c = checksum(&f[ip_start..ip_start + 20]);
    f[ip_start + 10..ip_start + 12].copy_from_slice(&c.to_be_bytes());
    // UDP
    f.extend_from_slice(&src.port.to_be_bytes());
    f.extend_from_slice(&dst.port.to_be_bytes());
    f.extend_from_slice(&(udp_len as u16).to_be_bytes());
    f.extend_from_slice(&[0, 0]);
    f.extend_from_slice(payload);
    f
}

/// Indirizzo IPv4 "link-local" (169.254.x.y) ricavato dal MAC: serve finché non
/// c'è DHCP, ed è accettato come mittente dai sistemi Linux della rete.
pub fn link_local_ip(mac: &[u8; 6]) -> [u8; 4] {
    [169, 254, 1 + mac[4] % 254, 1 + mac[5] % 254]
}
