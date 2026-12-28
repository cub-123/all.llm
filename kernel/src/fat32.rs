//! FAT32 minimo per la partizione EFI di all.llm sull'SSD (creata da `mformat` e copiata
//! dalla chiavetta): leggere un file e sostituirlo, per aggiornare dalla rete il kernel di
//! base `\EFI\BOOT\BOOTX64.EFI`.
//!
//! La sostituzione non tocca il file vecchio finché il nuovo non è completo: dati nei cluster
//! liberi, poi la loro catena nelle FAT, poi la voce della cartella (primo cluster e
//! lunghezza) con una sola scrittura, infine i cluster vecchi liberati. Se la corrente manca a
//! metà, all'avvio c'è il file vecchio o quello nuovo, intero (al massimo restano cluster
//! occupati senza file).

use alloc::{format, string::String, vec, vec::Vec};

/// Accesso a byte alla partizione (offset dall'inizio della partizione).
pub trait Disk {
    fn read(&mut self, off: u64, buf: &mut [u8]) -> Result<(), String>;
    fn write(&mut self, off: u64, data: &[u8]) -> Result<(), String>;
    fn flush(&mut self) -> Result<(), String>;
}

/// Voce di un file: posizione della voce nella cartella, primo cluster, lunghezza.
pub struct Entry {
    off: u64,
    first: u32,
    pub size: u32,
}

pub struct Fat32 {
    fat_start: u64,
    fat_bytes: u64,
    nfats: u64,
    data_start: u64,
    cluster: u64,
    root: u32,
    clusters: u32,
    fsinfo: u64,
}

const EOC: u32 = 0x0fff_ffff;

impl Fat32 {
    pub fn open(d: &mut dyn Disk) -> Result<Fat32, String> {
        let mut b = [0u8; 512];
        d.read(0, &mut b)?;
        let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as u64;
        let (bps, spc, rsvd, nfats) = (u16_at(11), b[13] as u64, u16_at(14), b[16] as u64);
        let (total, fatsz) = (u32_at(32), u32_at(36));
        if b[510..512] != [0x55, 0xaa] || !matches!(bps, 512 | 1024 | 2048 | 4096) || spc == 0 || !spc.is_power_of_two() || nfats == 0 || fatsz == 0 || u16_at(22) != 0 {
            return Err(String::from("la partizione EFI non è un FAT32 valido"));
        }
        let data_sec = rsvd + nfats * fatsz;
        let clusters = total.saturating_sub(data_sec) / spc;
        Ok(Fat32 {
            fat_start: rsvd * bps,
            fat_bytes: fatsz * bps,
            nfats,
            data_start: data_sec * bps,
            cluster: bps * spc,
            root: u32_at(44) as u32,
            clusters: clusters.min((fatsz * bps / 4).saturating_sub(2)) as u32,
            fsinfo: u16_at(48) * bps,
        })
    }

    fn cluster_off(&self, c: u32) -> u64 {
        self.data_start + (c as u64 - 2) * self.cluster
    }

    fn valid(&self, c: u32) -> bool {
        c >= 2 && c < self.clusters + 2
    }

    fn read_fat(&self, d: &mut dyn Disk) -> Result<Vec<u32>, String> {
        let n = (self.clusters as usize + 2) * 4;
        let mut raw = vec![0u8; n.div_ceil(512) * 512];
        d.read(self.fat_start, &mut raw)?;
        Ok(raw[..n].chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Catena dei cluster da `first` (controllata: niente cicli né cluster fuori posto).
    fn chain(&self, fat: &[u32], first: u32) -> Result<Vec<u32>, String> {
        let mut v = Vec::new();
        let mut c = first;
        while self.valid(c) {
            if v.len() > self.clusters as usize {
                return Err(String::from("catena di cluster ciclica"));
            }
            v.push(c);
            c = fat[c as usize] & 0x0fff_ffff;
        }
        if c < 0x0fff_fff8 && !(v.is_empty() && c == 0) {
            return Err(format!("catena di cluster interrotta ({:#x})", c));
        }
        Ok(v)
    }

    /// Legge i cluster `cs` (contigui a gruppi) in `out`.
    fn read_clusters(&self, d: &mut dyn Disk, cs: &[u32], out: &mut Vec<u8>) -> Result<(), String> {
        let mut i = 0;
        while i < cs.len() {
            let mut j = i + 1;
            while j < cs.len() && cs[j] == cs[j - 1] + 1 {
                j += 1;
            }
            let start = out.len();
            out.resize(start + (j - i) * self.cluster as usize, 0);
            d.read(self.cluster_off(cs[i]), &mut out[start..])?;
            i = j;
        }
        Ok(())
    }

    /// Voce del file `path` (nomi brevi 8.3, per esempio ["EFI", "BOOT", "BOOTX64.EFI"]).
    pub fn find(&self, d: &mut dyn Disk, path: &[&str]) -> Result<Entry, String> {
        let fat = self.read_fat(d)?;
        let mut dir = self.root;
        for (k, part) in path.iter().enumerate() {
            let name = short_name(part).ok_or_else(|| format!("nome non valido: {}", part))?;
            let cs = self.chain(&fat, dir)?;
            let mut buf = Vec::new();
            self.read_clusters(d, &cs, &mut buf)?;
            let mut found = None;
            for (i, e) in buf.chunks(32).enumerate() {
                match e[0] {
                    0 => break,
                    0xe5 => continue,
                    _ => {}
                }
                // Nomi lunghi (attributo 0x0f) e etichetta del volume (0x08) saltati.
                if e[11] & 0x0f == 0x0f || e[11] & 0x08 != 0 || e[0..11] != name {
                    continue;
                }
                // Posizione della voce: cluster della cartella e scostamento dentro.
                let per = self.cluster as usize / 32;
                let off = self.cluster_off(cs[i / per]) + (i % per) as u64 * 32;
                let first = (u16::from_le_bytes([e[20], e[21]]) as u32) << 16 | u16::from_le_bytes([e[26], e[27]]) as u32;
                found = Some((e[11], Entry { off, first, size: u32::from_le_bytes([e[28], e[29], e[30], e[31]]) }));
                break;
            }
            let (attr, entry) = found.ok_or_else(|| format!("{} non trovato nella partizione EFI", part))?;
            if k + 1 == path.len() {
                if attr & 0x10 != 0 {
                    return Err(format!("{} è una cartella", part));
                }
                return Ok(entry);
            }
            if attr & 0x10 == 0 {
                return Err(format!("{} non è una cartella", part));
            }
            dir = entry.first;
        }
        Err(String::from("percorso vuoto"))
    }

    pub fn read_file(&self, d: &mut dyn Disk, e: &Entry) -> Result<Vec<u8>, String> {
        let fat = self.read_fat(d)?;
        let cs = self.chain(&fat, e.first)?;
        if (cs.len() as u64) * self.cluster < e.size as u64 {
            return Err(String::from("file più lungo dei suoi cluster"));
        }
        let mut out = Vec::new();
        self.read_clusters(d, &cs, &mut out)?;
        out.truncate(e.size as usize);
        Ok(out)
    }

    /// Scrive le voci `idx` della FAT (tutte le copie), a blocchi di 512 byte.
    fn write_fat(&self, d: &mut dyn Disk, fat: &[u32], idx: &[u32]) -> Result<(), String> {
        let mut blocks: Vec<u64> = idx.iter().map(|&c| c as u64 * 4 / 512).collect();
        blocks.sort();
        blocks.dedup();
        let mut i = 0;
        while i < blocks.len() {
            let mut j = i + 1;
            while j < blocks.len() && blocks[j] == blocks[j - 1] + 1 {
                j += 1;
            }
            let (from, to) = (blocks[i] as usize * 128, (blocks[j - 1] as usize + 1) * 128);
            let mut raw = vec![0u8; (to - from) * 4];
            // Le voci oltre i cluster (in fondo all'ultimo blocco) si rileggono come sono.
            d.read(self.fat_start + from as u64 * 4, &mut raw)?;
            for (k, c) in (from..to.min(fat.len())).enumerate() {
                raw[k * 4..k * 4 + 4].copy_from_slice(&fat[c].to_le_bytes());
            }
            for f in 0..self.nfats {
                d.write(self.fat_start + f * self.fat_bytes + from as u64 * 4, &raw)?;
            }
            i = j;
        }
        Ok(())
    }

    /// Sostituisce il contenuto del file `e` con `data` (vedi l'ordine nella documentazione del
    /// modulo).
    pub fn replace(&self, d: &mut dyn Disk, e: &Entry, data: &[u8]) -> Result<(), String> {
        let mut fat = self.read_fat(d)?;
        let old = self.chain(&fat, e.first)?;
        let need = (data.len() as u64).div_ceil(self.cluster).max(1) as usize;
        // Cluster liberi: una serie contigua se c'è (lettura più veloce per il firmware),
        // altrimenti i primi liberi.
        let free: Vec<u32> = (2..self.clusters + 2).filter(|&c| fat[c as usize] & 0x0fff_ffff == 0).collect();
        if free.len() < need {
            return Err(format!("spazio insufficiente nella partizione EFI ({} cluster liberi, servono {})", free.len(), need));
        }
        let mut new: Vec<u32> = Vec::new();
        let mut run = 0;
        for w in 0..free.len() {
            run = if w > 0 && free[w] == free[w - 1] + 1 { run + 1 } else { 1 };
            if run >= need {
                new = free[w + 1 - need..=w].to_vec();
                break;
            }
        }
        if new.is_empty() {
            new = free[..need].to_vec();
        }
        // 1) Dati nei cluster nuovi (l'ultimo completato con zeri).
        let mut i = 0;
        while i < new.len() {
            let mut j = i + 1;
            while j < new.len() && new[j] == new[j - 1] + 1 {
                j += 1;
            }
            let (a, b) = (i * self.cluster as usize, j * self.cluster as usize);
            let mut chunk = vec![0u8; b - a];
            let n = data.len().min(b).saturating_sub(a);
            chunk[..n].copy_from_slice(&data[a..a + n]);
            d.write(self.cluster_off(new[i]), &chunk)?;
            i = j;
        }
        d.flush()?;
        // 2) Catena nelle FAT.
        for (k, &c) in new.iter().enumerate() {
            let next = new.get(k + 1).copied().unwrap_or(EOC);
            fat[c as usize] = (fat[c as usize] & 0xf000_0000) | next;
        }
        self.write_fat(d, &fat, &new)?;
        d.flush()?;
        // 3) Voce della cartella: primo cluster e lunghezza, una scrittura sola.
        let mut ent = [0u8; 32];
        d.read(e.off, &mut ent)?;
        ent[20..22].copy_from_slice(&((new[0] >> 16) as u16).to_le_bytes());
        ent[26..28].copy_from_slice(&(new[0] as u16).to_le_bytes());
        ent[28..32].copy_from_slice(&(data.len() as u32).to_le_bytes());
        d.write(e.off, &ent)?;
        d.flush()?;
        // 4) Cluster vecchi liberati; il conteggio dei liberi di FSInfo diventa "sconosciuto".
        for &c in &old {
            fat[c as usize] &= 0xf000_0000;
        }
        self.write_fat(d, &fat, &old)?;
        if self.fsinfo > 0 {
            let mut fs = [0u8; 512];
            d.read(self.fsinfo, &mut fs)?;
            if fs[0..4] == 0x4161_5252u32.to_le_bytes() && fs[484..488] == 0x6141_7272u32.to_le_bytes() {
                fs[488..496].fill(0xff);
                d.write(self.fsinfo, &fs)?;
            }
        }
        d.flush()
    }
}

/// Nome 8.3 nel formato delle voci (11 byte, maiuscolo, spazi).
fn short_name(s: &str) -> Option<[u8; 11]> {
    let (base, ext) = match s.rsplit_once('.') {
        Some((b, e)) => (b, e),
        None => (s, ""),
    };
    if base.is_empty() || base.len() > 8 || ext.len() > 3 || !s.is_ascii() {
        return None;
    }
    let mut n = [b' '; 11];
    for (i, c) in base.bytes().enumerate() {
        n[i] = c.to_ascii_uppercase();
    }
    for (i, c) in ext.bytes().enumerate() {
        n[8 + i] = c.to_ascii_uppercase();
    }
    Some(n)
}
