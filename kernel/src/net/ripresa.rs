//! Ripresa degli scaricamenti dell'archivio dopo un riavvio.
//!
//! All'inizio di uno scaricamento verso l'SSD lo spazio del file entra subito nella tabella
//! dell'archivio con un nome nascosto (`impostazioni/scaricamento`, nascosto anche per i
//! kernel più vecchi, che quindi non lo sovrascrivono): dati arrotondati al blocco e, in coda,
//! due copie alternate del punto di ripresa (indirizzo, nome, SHA-256 atteso, dimensione, byte
//! già scritti, stato del calcolo dello SHA-256 a quel punto, pezzi successivi di un modello
//! diviso). Il punto si aggiorna ogni `EVERY` byte, dopo aver atteso che i dati siano sulla
//! memoria permanente dell'SSD. A scaricamento finito il file vero prende il posto del
//! segnaposto (`disco::archive_commit` toglie la voce che comincia nello stesso punto) e la
//! coda torna spazio libero; se lo scaricamento fallisce o si annulla, il segnaposto si toglie.
//! All'avvio dopo, a rete pronta, `Stack` riprende lo scaricamento da lì con una richiesta
//! `Range`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub const PLACEHOLDER: &str = "impostazioni/scaricamento";
/// Una copia del punto di ripresa (multiplo del blocco dell'SSD).
const CK: u64 = 16 * 1024;
const MAGIC: &[u8; 8] = b"ALLMDL01";
/// Byte scritti fra due aggiornamenti del punto di ripresa (al massimo si riscaricano questi).
pub const EVERY: u64 = 256 << 20;

/// Pezzo di un modello diviso ancora da scaricare: indirizzo, nome, SHA-256 atteso.
pub type Part = (String, String, Option<String>);

/// Punto di ripresa.
pub struct Point {
    pub url: String,
    pub name: String,
    pub sha: Option<String>,
    pub total: u64,
    pub written: u64,
    /// Stato del calcolo dello SHA-256 dopo `written` byte.
    pub h: [u32; 8],
    pub parts: Vec<Part>,
}

/// Segnaposto nell'archivio e pagina per scrivere il punto di ripresa.
pub struct Saver {
    /// Posizione dei dati nella partizione e lunghezza della voce (dati + punti di ripresa).
    pub off: u64,
    len: u64,
    page: u64,
    seq: u64,
}

impl Saver {
    /// Spazio per un file di `total` byte più i punti di ripresa, subito nella tabella.
    pub fn create(total: u64) -> Result<Saver, String> {
        let bs = crate::disco::archive_block();
        let len = total.div_ceil(bs) * bs + 2 * CK;
        let off = crate::disco::archive_reserve(len)?;
        let Some(page) = crate::phys::alloc(2 * CK, 4096, None) else {
            crate::disco::archive_cancel(off);
            return Err(String::from("memoria insufficiente per il buffer dell'SSD"));
        };
        if let Err(e) = crate::disco::archive_commit(PLACEHOLDER, off, len, [0; 32]) {
            crate::disco::archive_cancel(off);
            crate::phys::free(page, 2 * CK);
            return Err(e);
        }
        Ok(Saver { off, len, page, seq: 1 })
    }

    /// Scrive il punto di ripresa (i dati fino a `p.written` devono essere già sull'SSD).
    pub fn save(&mut self, p: &Point) -> Result<(), String> {
        let mut t = format!(
            "url={}\nnome={}\nsha={}\ntotale={}\nscritti={}\nh={}\n",
            p.url,
            p.name,
            p.sha.as_deref().unwrap_or(""),
            p.total,
            p.written,
            p.h.iter().map(|w| format!("{:08x}", w)).collect::<String>()
        );
        for (u, n, s) in &p.parts {
            t.push_str(&format!("parte={}\t{}\t{}\n", u, n, s.as_deref().unwrap_or("")));
        }
        if t.len() > CK as usize - 32 || t.bytes().any(|b| b == 0) {
            return Err(String::from("punto di ripresa troppo grande"));
        }
        let b = unsafe { core::slice::from_raw_parts_mut(self.page as *mut u8, CK as usize) };
        b.fill(0);
        b[0..8].copy_from_slice(MAGIC);
        b[8..16].copy_from_slice(&self.seq.to_le_bytes());
        b[20..24].copy_from_slice(&(t.len() as u32).to_le_bytes());
        b[24..24 + t.len()].copy_from_slice(t.as_bytes());
        let crc = crate::disco::crc32(&b[20..]);
        b[16..20].copy_from_slice(&crc.to_le_bytes());
        let at = self.off + self.len - 2 * CK + (self.seq % 2) * CK;
        crate::disco::archive_write(at, self.page, CK as usize)?;
        crate::disco::archive_flush()?;
        self.seq += 1;
        Ok(())
    }

    /// Scaricamento finito e file nella tabella: il segnaposto non c'è più.
    pub fn finish(self) {
        crate::phys::free(self.page, 2 * CK);
    }

    /// Scaricamento fallito o annullato: via il segnaposto (lo spazio torna libero).
    pub fn discard(self) {
        let _ = crate::disco::archive_delete(PLACEHOLDER);
        crate::phys::free(self.page, 2 * CK);
    }
}

fn parse(b: &[u8]) -> Option<(u64, Point)> {
    if &b[0..8] != MAGIC || crate::disco::crc32(&b[20..]) != u32::from_le_bytes(b[16..20].try_into().ok()?) {
        return None;
    }
    let seq = u64::from_le_bytes(b[8..16].try_into().ok()?);
    let n = u32::from_le_bytes(b[20..24].try_into().ok()?) as usize;
    let text = core::str::from_utf8(b.get(24..24 + n)?).ok()?;
    let mut p = Point { url: String::new(), name: String::new(), sha: None, total: 0, written: 0, h: [0; 8], parts: Vec::new() };
    let mut h_ok = false;
    for l in text.lines() {
        let Some((k, v)) = l.split_once('=') else { continue };
        match k {
            "url" => p.url = String::from(v),
            "nome" => p.name = String::from(v),
            "sha" => p.sha = (!v.is_empty()).then(|| String::from(v)),
            "totale" => p.total = v.parse().ok()?,
            "scritti" => p.written = v.parse().ok()?,
            "h" if v.len() == 64 => {
                for (i, w) in p.h.iter_mut().enumerate() {
                    *w = u32::from_str_radix(&v[i * 8..i * 8 + 8], 16).ok()?;
                }
                h_ok = true;
            }
            "parte" => {
                let mut it = v.split('\t');
                let (u, n, s) = (it.next()?, it.next()?, it.next().unwrap_or(""));
                p.parts.push((String::from(u), String::from(n), (!s.is_empty()).then(|| String::from(s))));
            }
            _ => {}
        }
    }
    (h_ok && !p.url.is_empty() && !p.name.is_empty()).then_some((seq, p))
}

/// All'avvio: lo scaricamento interrotto dal riavvio, se c'è. Un segnaposto senza un punto di
/// ripresa valido si toglie (errore con la spiegazione per il registro).
pub fn load() -> Option<Result<(Point, Saver), String>> {
    let f = crate::disco::archive_files(PLACEHOLDER).into_iter().find(|f| f.name == PLACEHOLDER)?;
    let bs = crate::disco::archive_block();
    let bad = |why: &str| {
        let _ = crate::disco::archive_delete(PLACEHOLDER);
        Some(Err(format!("scaricamento interrotto non ripreso ({}): spazio liberato", why)))
    };
    if f.len < 2 * CK || (f.len - 2 * CK) % bs != 0 {
        return bad("segnaposto non valido");
    }
    let Some(page) = crate::phys::alloc(2 * CK, 4096, None) else {
        return Some(Err(String::from("memoria insufficiente per il buffer dell'SSD")));
    };
    let best = crate::disco::archive_read(f.off, f.len - 2 * CK, page, 2 * CK).ok().and_then(|_| {
        let b = unsafe { core::slice::from_raw_parts(page as *const u8, 2 * CK as usize) };
        [parse(&b[..CK as usize]), parse(&b[CK as usize..])].into_iter().flatten().max_by_key(|(s, _)| *s)
    });
    let Some((seq, p)) = best else {
        crate::phys::free(page, 2 * CK);
        return bad("nessun punto di ripresa");
    };
    if p.total.div_ceil(bs) * bs + 2 * CK != f.len || p.written > p.total {
        crate::phys::free(page, 2 * CK);
        return bad("dimensioni diverse da quelle del segnaposto");
    }
    Some(Ok((p, Saver { off: f.off, len: f.len, page, seq: seq + 1 })))
}
