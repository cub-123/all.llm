//! Decodifica delle immagini (PNG, JPEG) in RGB a 8 bit, per i moduli visivi.
//!
//! Scritta da zero, senza dipendenze: inflate (RFC 1951) e zlib per il PNG, tutti i tipi
//! di colore e profondità del PNG (anche interlacciato Adam7; l'alfa si scarta); JPEG
//! baseline, esteso e progressivo con Huffman, intervalli di riavvio, qualunque
//! sottocampionamento, IDCT intera come `jidctint.c` di libjpeg, sovracampionamento
//! "fancy" (filtro triangolare) per 2×1 e 2×2 e conversione YCbCr in virgola fissa come
//! libjpeg. Anche base64 per le immagini delle API (data URI).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Immagine RGB a 8 bit, una riga dopo l'altra.
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

/// Lato massimo accettato (protegge la memoria da file malformati).
const MAX_SIDE: usize = 16384;
const MAX_PIXELS: usize = 64 << 20;

/// Decodifica un'immagine riconoscendone il formato dai primi byte.
pub fn decode(b: &[u8]) -> Result<Rgb, String> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        png(b)
    } else if b.starts_with(&[0xff, 0xd8]) {
        jpeg(b)
    } else if b.starts_with(b"GIF8") {
        Err(String::from("immagine GIF non supportata (usare PNG o JPEG)"))
    } else if b.len() > 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Err(String::from("immagine WebP non supportata (usare PNG o JPEG)"))
    } else {
        Err(String::from("formato dell'immagine non riconosciuto (PNG o JPEG)"))
    }
}

/// Decodifica base64 (standard o URL, con o senza `=`; spazi e a capo ignorati). Accetta
/// anche un data URI (`data:image/png;base64,...`).
pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let s = match s.find(";base64,") {
        Some(i) if s.starts_with("data:") => &s[i + 8..],
        _ => s,
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let (mut acc, mut n) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(String::from("base64 non valido")),
        } as u32;
        acc = (acc << 6) | v;
        n += 6;
        if n >= 8 {
            n -= 8;
            out.push((acc >> n) as u8);
        }
    }
    Ok(out)
}

fn check_size(w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE || w * h > MAX_PIXELS {
        return Err(format!("dimensioni dell'immagine non accettate: {}×{}", w, h));
    }
    Ok(())
}

// ---------------------------------------------------------------- inflate (RFC 1950/1951)

/// Codice di Huffman canonico: tabella veloce per i codici fino a FAST bit, poi ricerca per
/// lunghezza. I codici del deflate si leggono dal bit meno significativo.
struct Huff {
    fast: Vec<u16>, // (lunghezza << 12) | simbolo, 0 = codice più lungo di FAST
    count: [u16; 16],
    symbols: Vec<u16>,
}

const FAST: u32 = 10;

impl Huff {
    fn new(lens: &[u8]) -> Result<Huff, String> {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + count[i - 1];
        }
        let mut symbols = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        // Tabella veloce: per ogni codice di lunghezza ≤ FAST tutte le estensioni.
        let mut fast = vec![0u16; 1 << FAST];
        let mut code = 0u32;
        let mut idx = 0usize;
        for len in 1..16u32 {
            for _ in 0..count[len as usize] {
                if len <= FAST {
                    // Il codice va letto al contrario (bit meno significativo prima).
                    let mut rev = 0u32;
                    for b in 0..len {
                        rev |= ((code >> b) & 1) << (len - 1 - b);
                    }
                    let mut r = rev;
                    while r < (1 << FAST) {
                        fast[r as usize] = ((len as u16) << 12) | symbols[idx];
                        r += 1 << len;
                    }
                }
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        Ok(Huff { fast, count, symbols })
    }
}

struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    fn fill(&mut self) {
        while self.n <= 56 {
            let byte = if self.pos < self.b.len() { self.b[self.pos] } else { 0 };
            self.pos += 1;
            self.acc |= (byte as u64) << self.n;
            self.n += 8;
        }
    }
    fn get(&mut self, k: u32) -> Result<u32, String> {
        if k == 0 {
            return Ok(0);
        }
        if self.n < k {
            self.fill();
        }
        if self.pos > self.b.len() + 8 {
            return Err(String::from("dati compressi troncati"));
        }
        let v = (self.acc & ((1u64 << k) - 1)) as u32;
        self.acc >>= k;
        self.n -= k;
        Ok(v)
    }
    fn decode(&mut self, h: &Huff) -> Result<u16, String> {
        if self.n < 16 {
            self.fill();
        }
        let e = h.fast[(self.acc & ((1 << FAST) - 1)) as usize];
        if e != 0 {
            let l = (e >> 12) as u32;
            self.acc >>= l;
            self.n -= l;
            return Ok(e & 0xfff);
        }
        // Codice lungo: un bit alla volta (come puff.c).
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= self.get(1)? as i32;
            let count = h.count[len] as i32;
            if code - count < first {
                return Ok(h.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err(String::from("codice di Huffman non valido"))
    }
    fn align(&mut self) {
        let r = self.n % 8;
        self.acc >>= r;
        self.n -= r;
    }
}

const LEN_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Decomprime un flusso zlib (intestazione di 2 byte, blocchi deflate; l'Adler-32 non si
/// controlla). `limit`: byte massimi in uscita.
pub fn zlib(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    if data.len() < 2 || data[0] & 0x0f != 8 || ((data[0] as u16) << 8 | data[1] as u16) % 31 != 0 || data[1] & 0x20 != 0 {
        return Err(String::from("intestazione zlib non valida"));
    }
    inflate(&data[2..], limit)
}

/// Decomprime un flusso deflate grezzo.
pub fn inflate(data: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(limit.min(64 << 20));
    let mut bits = Bits { b: data, pos: 0, acc: 0, n: 0 };
    loop {
        let last = bits.get(1)?;
        let ty = bits.get(2)?;
        match ty {
            0 => {
                bits.align();
                let len = bits.get(16)? as usize;
                let nlen = bits.get(16)? as usize;
                if len != !nlen & 0xffff {
                    return Err(String::from("blocco deflate non compresso non valido"));
                }
                for _ in 0..len {
                    out.push(bits.get(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit, dist) = if ty == 1 {
                    let mut l = [0u8; 288];
                    for (i, v) in l.iter_mut().enumerate() {
                        *v = match i {
                            0..=143 => 8,
                            144..=255 => 9,
                            256..=279 => 7,
                            _ => 8,
                        };
                    }
                    (Huff::new(&l)?, Huff::new(&[5u8; 30])?)
                } else {
                    let hlit = bits.get(5)? as usize + 257;
                    let hdist = bits.get(5)? as usize + 1;
                    let hclen = bits.get(4)? as usize + 4;
                    const ORD: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORD.iter().take(hclen) {
                        cl[o] = bits.get(3)? as u8;
                    }
                    let ch = Huff::new(&cl)?;
                    let mut lens = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < hlit + hdist {
                        let s = bits.decode(&ch)?;
                        let (v, rep) = match s {
                            0..=15 => (s as u8, 1),
                            16 => {
                                if i == 0 {
                                    return Err(String::from("deflate: ripetizione senza lunghezza precedente"));
                                }
                                (lens[i - 1], 3 + bits.get(2)? as usize)
                            }
                            17 => (0, 3 + bits.get(3)? as usize),
                            _ => (0, 11 + bits.get(7)? as usize),
                        };
                        if i + rep > hlit + hdist {
                            return Err(String::from("deflate: lunghezze dei codici oltre il limite"));
                        }
                        lens[i..i + rep].fill(v);
                        i += rep;
                    }
                    (Huff::new(&lens[..hlit])?, Huff::new(&lens[hlit..])?)
                };
                loop {
                    let s = bits.decode(&lit)? as usize;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let s = s - 257;
                        if s >= 29 {
                            return Err(String::from("deflate: lunghezza non valida"));
                        }
                        let len = LEN_BASE[s] as usize + bits.get(LEN_EXTRA[s] as u32)? as usize;
                        let d = bits.decode(&dist)? as usize;
                        if d >= 30 {
                            return Err(String::from("deflate: distanza non valida"));
                        }
                        let dist = DIST_BASE[d] as usize + bits.get(DIST_EXTRA[d] as u32)? as usize;
                        if dist > out.len() {
                            return Err(String::from("deflate: distanza oltre l'inizio"));
                        }
                        let start = out.len() - dist;
                        for k in 0..len {
                            let b = out[start + k];
                            out.push(b);
                        }
                    }
                    if out.len() > limit {
                        return Err(String::from("dati decompressi oltre la dimensione attesa"));
                    }
                }
            }
            _ => return Err(String::from("tipo di blocco deflate non valido")),
        }
        if out.len() > limit {
            return Err(String::from("dati decompressi oltre la dimensione attesa"));
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- PNG

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = ((p - a as i16).abs(), (p - b as i16).abs(), (p - c as i16).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Toglie i filtri da `h` righe di `stride` byte (più il byte del filtro) in `src`.
fn unfilter(src: &[u8], h: usize, stride: usize, bpp: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; h * stride];
    for y in 0..h {
        let f = src[y * (stride + 1)];
        let line = &src[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (prev, cur) = out.split_at_mut(y * stride);
        let prev = if y > 0 { &prev[(y - 1) * stride..] } else { &[][..] };
        let cur = &mut cur[..stride];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] } else { 0 };
            let b = if y > 0 { prev[x] } else { 0 };
            let c = if x >= bpp && y > 0 { prev[x - bpp] } else { 0 };
            cur[x] = line[x].wrapping_add(match f {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((a as u16 + b as u16) / 2) as u8,
                4 => paeth(a, b, c),
                _ => return Err(format!("filtro PNG {} non valido", f)),
            });
        }
    }
    Ok(out)
}

fn png(b: &[u8]) -> Result<Rgb, String> {
    let mut p = 8;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut pal: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();
    while p + 8 <= b.len() {
        let len = be32(&b[p..]) as usize;
        let ty = &b[p + 4..p + 8];
        if p + 12 + len > b.len() {
            return Err(String::from("PNG troncato"));
        }
        let d = &b[p + 8..p + 8 + len];
        match ty {
            b"IHDR" => {
                if len < 13 {
                    return Err(String::from("PNG: IHDR troppo corto"));
                }
                w = be32(d) as usize;
                h = be32(&d[4..]) as usize;
                depth = d[8];
                ctype = d[9];
                interlace = d[12];
            }
            b"PLTE" => pal = d.to_vec(),
            b"IDAT" => idat.extend_from_slice(d),
            b"IEND" => break,
            _ => {}
        }
        p += 12 + len;
    }
    check_size(w, h)?;
    let ch = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("PNG: tipo di colore {} non valido", ctype)),
    };
    let ok = match ctype {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        _ => matches!(depth, 8 | 16),
    };
    if !ok || interlace > 1 {
        return Err(format!("PNG: profondità {} con tipo {} (interlacciamento {}) non valida", depth, ctype, interlace));
    }
    if ctype == 3 && pal.is_empty() {
        return Err(String::from("PNG a tavolozza senza PLTE"));
    }
    let bits_px = ch * depth as usize;
    let bpp = bits_px.div_ceil(8).max(1);
    let stride_of = |pw: usize| (pw * bits_px).div_ceil(8);
    // Passi di Adam7 (x0, y0, dx, dy) o un solo passo.
    const ADAM7: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];
    let passes: &[(usize, usize, usize, usize)] = if interlace == 1 { &ADAM7 } else { &[(0, 0, 1, 1)] };
    let mut total = 0usize;
    for &(x0, y0, dx, dy) in passes {
        let (pw, ph) = ((w + dx - 1 - x0) / dx, (h + dy - 1 - y0) / dy);
        if pw > 0 && ph > 0 {
            total += ph * (stride_of(pw) + 1);
        }
    }
    let raw = zlib(&idat, total)?;
    if raw.len() < total {
        return Err(String::from("PNG: dati dell'immagine troncati"));
    }
    let mut out = vec![0u8; w * h * 3];
    let maxv = ((1u32 << depth.min(8)) - 1) as u32;
    let mut off = 0;
    for &(x0, y0, dx, dy) in passes {
        let (pw, ph) = ((w + dx - 1 - x0) / dx, (h + dy - 1 - y0) / dy);
        if pw == 0 || ph == 0 {
            continue;
        }
        let stride = stride_of(pw);
        let img = unfilter(&raw[off..off + ph * (stride + 1)], ph, stride, bpp)?;
        off += ph * (stride + 1);
        for y in 0..ph {
            let row = &img[y * stride..(y + 1) * stride];
            // Campione c del pixel x, ridotto a 8 bit (16 bit: byte alto, come stb_image).
            let sample = |x: usize, c: usize| -> u8 {
                match depth {
                    8 => row[x * ch + c],
                    16 => row[(x * ch + c) * 2],
                    _ => {
                        let bit = (x * ch + c) * depth as usize;
                        let v = (row[bit / 8] >> (8 - depth as usize - bit % 8)) & maxv as u8;
                        if ctype == 3 { v } else { (v as u32 * 255 / maxv) as u8 }
                    }
                }
            };
            for x in 0..pw {
                let o = ((y0 + y * dy) * w + x0 + x * dx) * 3;
                let px = match ctype {
                    0 | 4 => {
                        let g = sample(x, 0);
                        [g, g, g]
                    }
                    3 => {
                        let i = sample(x, 0) as usize * 3;
                        if i + 2 < pal.len() { [pal[i], pal[i + 1], pal[i + 2]] } else { [0, 0, 0] }
                    }
                    _ => [sample(x, 0), sample(x, 1), sample(x, 2)],
                };
                out[o..o + 3].copy_from_slice(&px);
            }
        }
    }
    Ok(Rgb { w, h, data: out })
}

// ---------------------------------------------------------------- JPEG

/// Posizione naturale del k-esimo coefficiente nell'ordine a zigzag.
const ZZ: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50,
    43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Tabella di Huffman del JPEG (codici dal bit più significativo).
#[derive(Clone)]
struct JHuff {
    fast: Vec<u16>, // (lunghezza << 8) | simbolo per i codici fino a 9 bit, 0 = più lungo
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl JHuff {
    /// Tabella dai conteggi dei codici per lunghezza; errore se i codici non stanno nei loro
    /// bit (tabella non valida: riempirebbe la tabella veloce oltre la fine).
    fn new(counts: &[u8; 16], vals: &[u8]) -> Result<JHuff, String> {
        let mut fast = vec![0u16; 512];
        let (mut maxcode, mut valptr, mut mincode) = ([-1i32; 18], [0i32; 17], [0i32; 17]);
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 1..=16usize {
            let n = counts[l - 1] as i32;
            if code + n > 1 << l {
                return Err(String::from("JPEG: tabella di Huffman non valida"));
            }
            valptr[l] = k;
            mincode[l] = code;
            for i in 0..n {
                if l <= 9 {
                    let c = (code + i) << (9 - l);
                    for j in 0..(1 << (9 - l)) {
                        if ((k + i) as usize) < vals.len() {
                            fast[(c + j) as usize] = ((l as u16) << 8) | vals[(k + i) as usize] as u16;
                        }
                    }
                }
            }
            code += n;
            k += n;
            maxcode[l] = if n > 0 { code - 1 } else { -1 };
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Ok(JHuff { fast, maxcode, valptr, mincode, vals: vals.to_vec() })
    }
}

struct JBits<'a> {
    b: &'a [u8],
    pos: usize,
    acc: u32,
    n: u32,
    /// Marcatore incontrato (da lì in poi solo zeri).
    marker: Option<u8>,
}

impl<'a> JBits<'a> {
    fn fill(&mut self) {
        while self.n <= 24 {
            let mut byte = 0u32;
            if self.marker.is_none() && self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == 0xff {
                    let mut nx = self.pos + 1;
                    while nx < self.b.len() && self.b[nx] == 0xff {
                        nx += 1;
                    }
                    let m = if nx < self.b.len() { self.b[nx] } else { 0xd9 };
                    if m == 0 {
                        byte = 0xff;
                        self.pos = nx + 1;
                    } else {
                        self.marker = Some(m);
                        self.pos = nx + 1;
                    }
                } else {
                    byte = c as u32;
                    self.pos += 1;
                }
            }
            self.acc |= byte << (24 - self.n);
            self.n += 8;
        }
    }
    fn bits(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        if self.n < k {
            self.fill();
        }
        let v = self.acc >> (32 - k);
        self.acc <<= k;
        self.n -= k;
        v
    }
    fn bit(&mut self) -> u32 {
        self.bits(1)
    }
    /// Valore con segno di `k` bit (extend del JPEG).
    fn signed(&mut self, k: u32) -> i32 {
        if k == 0 {
            return 0;
        }
        let v = self.bits(k) as i32;
        if v < (1 << (k - 1)) { v - (1 << k) + 1 } else { v }
    }
    fn decode(&mut self, h: &JHuff) -> Result<u8, String> {
        if self.n < 16 {
            self.fill();
        }
        let e = h.fast[(self.acc >> 23) as usize];
        if e != 0 {
            let l = (e >> 8) as u32;
            self.acc <<= l;
            self.n -= l;
            return Ok(e as u8);
        }
        let mut l = 10usize;
        let mut code = (self.acc >> 22) as i32;
        while l <= 16 && code > h.maxcode[l] {
            l += 1;
            code = (self.acc >> (32 - l)) as i32;
        }
        if l > 16 {
            return Err(String::from("JPEG: codice di Huffman non valido"));
        }
        self.acc <<= l;
        self.n -= l as u32;
        let i = h.valptr[l] + code - h.mincode[l];
        h.vals.get(i as usize).copied().ok_or_else(|| String::from("JPEG: codice di Huffman non valido"))
    }
    /// Riavvio: scarta i bit, salta il marcatore RSTn.
    fn restart(&mut self) {
        self.acc = 0;
        self.n = 0;
        match self.marker {
            Some(m) if (0xd0..=0xd7).contains(&m) => self.marker = None,
            Some(_) => {}
            None => {
                // Cerca il marcatore RST.
                while self.pos + 1 < self.b.len() {
                    if self.b[self.pos] == 0xff && (0xd0..=0xd7).contains(&self.b[self.pos + 1]) {
                        self.pos += 2;
                        break;
                    }
                    self.pos += 1;
                }
            }
        }
    }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Blocchi per riga e per colonna (multipli dell'MCU).
    bw: usize,
    bh: usize,
    coef: Vec<i16>,
    dc_pred: i32,
    td: usize,
    ta: usize,
}

fn jpeg(b: &[u8]) -> Result<Rgb, String> {
    let mut qt = [[0u16; 64]; 4];
    let mut dc: [Option<JHuff>; 4] = [None, None, None, None];
    let mut ac: [Option<JHuff>; 4] = [None, None, None, None];
    let mut comps: Vec<Comp> = Vec::new();
    let (mut w, mut h) = (0usize, 0usize);
    let (mut hmax, mut vmax) = (1usize, 1usize);
    let (mut mcux, mut mcuy) = (0usize, 0usize);
    let mut progressive = false;
    let mut restart_iv = 0usize;
    let mut adobe: Option<u8> = None;
    let mut p = 2;
    let seg = |p: usize| -> Result<(usize, &[u8]), String> {
        if p + 2 > b.len() {
            return Err(String::from("JPEG troncato"));
        }
        let len = (b[p] as usize) << 8 | b[p + 1] as usize;
        if len < 2 || p + len > b.len() {
            return Err(String::from("JPEG troncato"));
        }
        Ok((len, &b[p + 2..p + len]))
    };
    loop {
        // Prossimo marcatore.
        while p < b.len() && b[p] != 0xff {
            p += 1;
        }
        while p < b.len() && b[p] == 0xff {
            p += 1;
        }
        if p >= b.len() {
            break;
        }
        let m = b[p];
        p += 1;
        match m {
            0xd8 | 0x01 | 0xd0..=0xd7 => {}
            0xd9 => break,
            0xdb => {
                let (len, d) = seg(p)?;
                let mut i = 0;
                while i < d.len() {
                    let (pq, tq) = ((d[i] >> 4) as usize, (d[i] & 3) as usize);
                    i += 1;
                    for k in 0..64 {
                        let v = if pq == 0 {
                            *d.get(i + k).ok_or("JPEG: DQT troncata")? as u16
                        } else {
                            ((*d.get(i + 2 * k).ok_or("JPEG: DQT troncata")? as u16) << 8) | *d.get(i + 2 * k + 1).ok_or("JPEG: DQT troncata")? as u16
                        };
                        qt[tq][ZZ[k]] = v;
                    }
                    i += if pq == 0 { 64 } else { 128 };
                }
                p += len;
            }
            0xc4 => {
                let (len, d) = seg(p)?;
                let mut i = 0;
                while i + 17 <= d.len() {
                    let (tc, th) = (d[i] >> 4, (d[i] & 3) as usize);
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&d[i + 1..i + 17]);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + 17 + n > d.len() {
                        return Err(String::from("JPEG: DHT troncata"));
                    }
                    let t = JHuff::new(&counts, &d[i + 17..i + 17 + n])?;
                    if tc == 0 {
                        dc[th] = Some(t);
                    } else {
                        ac[th] = Some(t);
                    }
                    i += 17 + n;
                }
                p += len;
            }
            0xdd => {
                let (len, d) = seg(p)?;
                if d.len() < 2 {
                    return Err(String::from("JPEG: DRI troncato"));
                }
                restart_iv = (d[0] as usize) << 8 | d[1] as usize;
                p += len;
            }
            0xee => {
                let (len, d) = seg(p)?;
                if d.len() >= 12 && d.starts_with(b"Adobe") {
                    adobe = Some(d[11]);
                }
                p += len;
            }
            0xc0 | 0xc1 | 0xc2 => {
                let (len, d) = seg(p)?;
                if !comps.is_empty() {
                    return Err(String::from("JPEG con più di un SOF"));
                }
                progressive = m == 0xc2;
                if d.len() < 6 || d[0] != 8 {
                    return Err(String::from("JPEG: solo 8 bit per campione"));
                }
                h = (d[1] as usize) << 8 | d[2] as usize;
                w = (d[3] as usize) << 8 | d[4] as usize;
                check_size(w, h)?;
                let n = d[5] as usize;
                if !(n == 1 || n == 3) || d.len() < 6 + 3 * n {
                    return Err(format!("JPEG con {} componenti non supportato (solo grigio e colore)", n));
                }
                for c in 0..n {
                    let e = &d[6 + 3 * c..];
                    let (hh, vv) = ((e[1] >> 4) as usize, (e[1] & 15) as usize);
                    if !(1..=4).contains(&hh) || !(1..=4).contains(&vv) {
                        return Err(String::from("JPEG: fattori di campionamento non validi"));
                    }
                    comps.push(Comp { id: e[0], h: hh, v: vv, tq: (e[2] & 3) as usize, bw: 0, bh: 0, coef: Vec::new(), dc_pred: 0, td: 0, ta: 0 });
                }
                hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
                vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
                mcux = w.div_ceil(8 * hmax);
                mcuy = h.div_ceil(8 * vmax);
                for c in comps.iter_mut() {
                    c.bw = mcux * c.h;
                    c.bh = mcuy * c.v;
                    c.coef = vec![0i16; c.bw * c.bh * 64];
                }
                p += len;
            }
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                return Err(String::from("JPEG senza perdita o aritmetico non supportato"));
            }
            0xda => {
                let (len, d) = seg(p)?;
                if comps.is_empty() {
                    return Err(String::from("JPEG: SOS prima di SOF"));
                }
                if d.is_empty() {
                    return Err(String::from("JPEG: SOS non valido"));
                }
                let ns = d[0] as usize;
                if ns == 0 || d.len() < 1 + 2 * ns + 3 {
                    return Err(String::from("JPEG: SOS non valido"));
                }
                let mut sc: Vec<usize> = Vec::new();
                for i in 0..ns {
                    let id = d[1 + 2 * i];
                    let ci = comps.iter().position(|c| c.id == id).ok_or("JPEG: componente sconosciuto nello SOS")?;
                    comps[ci].td = (d[2 + 2 * i] >> 4) as usize & 3;
                    comps[ci].ta = (d[2 + 2 * i] & 15) as usize & 3;
                    sc.push(ci);
                }
                let e = &d[1 + 2 * ns..];
                let (ss, se, ah, al) = (e[0] as usize, e[1] as usize, e[2] >> 4, e[2] & 15);
                if ss > 63 || se > 63 || ss > se {
                    return Err(String::from("JPEG: SOS con banda spettrale non valida"));
                }
                p += len;
                let mut bits = JBits { b, pos: p, acc: 0, n: 0, marker: None };
                for c in comps.iter_mut() {
                    c.dc_pred = 0;
                }
                let mut eobrun = 0u32;
                // Unità della scansione: MCU (più componenti) o blocchi (uno solo).
                let single = ns == 1;
                let (ux, uy) = if single {
                    let c = &comps[sc[0]];
                    ((w * c.h).div_ceil(hmax).div_ceil(8), (h * c.v).div_ceil(vmax).div_ceil(8))
                } else {
                    (mcux, mcuy)
                };
                let mut todo = restart_iv;
                for my in 0..uy {
                    for mx in 0..ux {
                        if restart_iv > 0 {
                            if todo == 0 {
                                bits.restart();
                                for c in comps.iter_mut() {
                                    c.dc_pred = 0;
                                }
                                eobrun = 0;
                                todo = restart_iv;
                            }
                            todo -= 1;
                        }
                        for &ci in &sc {
                            let (nh, nv) = if single { (1, 1) } else { (comps[ci].h, comps[ci].v) };
                            for by in 0..nv {
                                for bx in 0..nh {
                                    let (x, y) = if single { (mx, my) } else { (mx * comps[ci].h + bx, my * comps[ci].v + by) };
                                    let c = &mut comps[ci];
                                    let off = (y * c.bw + x) * 64;
                                    let blk = &mut c.coef[off..off + 64];
                                    if !progressive {
                                        let (dt, at) = (dc[c.td].as_ref().ok_or("JPEG: tabella DC mancante")?, ac[c.ta].as_ref().ok_or("JPEG: tabella AC mancante")?);
                                        let t = bits.decode(dt)? as u32;
                                        if t > 16 {
                                            return Err(String::from("JPEG: differenza DC non valida"));
                                        }
                                        c.dc_pred = c.dc_pred.wrapping_add(bits.signed(t));
                                        blk[0] = c.dc_pred as i16;
                                        let mut k = 1;
                                        while k < 64 {
                                            let rs = bits.decode(at)?;
                                            let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                                            if s == 0 {
                                                if r != 15 {
                                                    break;
                                                }
                                                k += 16;
                                                continue;
                                            }
                                            k += r;
                                            if k > 63 {
                                                break;
                                            }
                                            blk[ZZ[k]] = bits.signed(s) as i16;
                                            k += 1;
                                        }
                                    } else if ss == 0 {
                                        // DC progressivo.
                                        if ah == 0 {
                                            let dt = dc[c.td].as_ref().ok_or("JPEG: tabella DC mancante")?;
                                            let t = bits.decode(dt)? as u32;
                                            if t > 16 {
                                                return Err(String::from("JPEG: differenza DC non valida"));
                                            }
                                            c.dc_pred = c.dc_pred.wrapping_add(bits.signed(t));
                                            blk[0] = (c.dc_pred * (1 << al)) as i16;
                                        } else if bits.bit() == 1 {
                                            blk[0] |= 1 << al;
                                        }
                                    } else if ah == 0 {
                                        // AC progressivo, prima passata.
                                        if eobrun > 0 {
                                            eobrun -= 1;
                                            continue;
                                        }
                                        let at = ac[c.ta].as_ref().ok_or("JPEG: tabella AC mancante")?;
                                        let mut k = ss;
                                        while k <= se {
                                            let rs = bits.decode(at)?;
                                            let (r, s) = ((rs >> 4) as u32, (rs & 15) as u32);
                                            if s == 0 {
                                                if r < 15 {
                                                    eobrun = (1 << r) - 1;
                                                    if r > 0 {
                                                        eobrun += bits.bits(r);
                                                    }
                                                    break;
                                                }
                                                k += 16;
                                            } else {
                                                k += r as usize;
                                                if k > 63 {
                                                    break;
                                                }
                                                blk[ZZ[k]] = (bits.signed(s) * (1 << al)) as i16;
                                                k += 1;
                                            }
                                        }
                                    } else {
                                        // AC progressivo, raffinamento (come decode_mcu_AC_refine di libjpeg).
                                        let at = ac[c.ta].as_ref().ok_or("JPEG: tabella AC mancante")?;
                                        let p1 = 1i16 << al;
                                        let m1 = -1i16 << al;
                                        let mut k = ss;
                                        let refine = |v: &mut i16, bits: &mut JBits| {
                                            if bits.bit() == 1 && (*v & p1) == 0 {
                                                if *v >= 0 {
                                                    *v += p1;
                                                } else {
                                                    *v += m1;
                                                }
                                            }
                                        };
                                        if eobrun == 0 {
                                            while k <= se {
                                                let rs = bits.decode(at)?;
                                                let (mut r, s0) = ((rs >> 4) as u32, (rs & 15) as u32);
                                                let mut s = 0i16;
                                                if s0 != 0 {
                                                    s = if bits.bit() == 1 { p1 } else { m1 };
                                                } else if r != 15 {
                                                    eobrun = 1 << r;
                                                    if r > 0 {
                                                        eobrun += bits.bits(r);
                                                    }
                                                    break;
                                                }
                                                while k <= se {
                                                    let z = ZZ[k];
                                                    if blk[z] != 0 {
                                                        refine(&mut blk[z], &mut bits);
                                                    } else {
                                                        if r == 0 {
                                                            break;
                                                        }
                                                        r -= 1;
                                                    }
                                                    k += 1;
                                                }
                                                if s != 0 && k <= se {
                                                    blk[ZZ[k]] = s;
                                                }
                                                k += 1;
                                            }
                                        }
                                        if eobrun > 0 {
                                            while k <= se {
                                                let z = ZZ[k];
                                                if blk[z] != 0 {
                                                    refine(&mut blk[z], &mut bits);
                                                }
                                                k += 1;
                                            }
                                            eobrun -= 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Riprende dal marcatore che ha chiuso i dati della scansione.
                p = bits.pos.saturating_sub(2).min(b.len());
                while p < b.len() && !(b[p] == 0xff && b.get(p + 1).is_some_and(|&x| x != 0 && !(0xd0..=0xd7).contains(&x))) {
                    p += 1;
                }
            }
            _ => {
                // APPn, COM e gli altri segmenti con lunghezza.
                let (len, _) = seg(p)?;
                p += len;
            }
        }
    }
    if comps.is_empty() || w == 0 {
        return Err(String::from("JPEG senza immagine"));
    }
    // Dequantizzazione e IDCT di ogni blocco in un piano per componente.
    let mut planes: Vec<Vec<u8>> = Vec::new();
    for c in &comps {
        let pw = c.bw * 8;
        let mut plane = vec![0u8; pw * c.bh * 8];
        let q = &qt[c.tq];
        for by in 0..c.bh {
            for bx in 0..c.bw {
                let off = (by * c.bw + bx) * 64;
                let mut blk = [0i32; 64];
                for k in 0..64 {
                    blk[k] = c.coef[off + k] as i32 * q[k] as i32;
                }
                let mut px = [0u8; 64];
                idct_islow(&blk, &mut px);
                for y in 0..8 {
                    let o = (by * 8 + y) * pw + bx * 8;
                    plane[o..o + 8].copy_from_slice(&px[y * 8..y * 8 + 8]);
                }
            }
        }
        planes.push(plane);
    }
    let mut out = vec![0u8; w * h * 3];
    if comps.len() == 1 {
        let pw = comps[0].bw * 8;
        for y in 0..h {
            for x in 0..w {
                let g = planes[0][y * pw + x];
                out[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[g, g, g]);
            }
        }
        return Ok(Rgb { w, h, data: out });
    }
    // Sovracampionamento alla risoluzione piena.
    let full: Vec<Vec<u8>> = comps.iter().zip(planes.iter()).map(|(c, pl)| upsample(pl, c.bw * 8, c, hmax, vmax, w, h)).collect();
    // RGB se lo dice Adobe (trasformazione 0) o se i componenti si chiamano R, G, B.
    let rgb = adobe == Some(0) || (comps[0].id == b'R' && comps[1].id == b'G' && comps[2].id == b'B');
    for i in 0..w * h {
        let (y, cb, cr) = (full[0][i], full[1][i], full[2][i]);
        let px = if rgb { [y, cb, cr] } else { ycc_to_rgb(y, cb, cr) };
        out[i * 3..i * 3 + 3].copy_from_slice(&px);
    }
    Ok(Rgb { w, h, data: out })
}

/// YCbCr → RGB come `ycc_rgb_convert` di libjpeg (virgola fissa a 16 bit).
fn ycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    const ONE_HALF: i32 = 1 << 15;
    let fix = |x: f64| (x * 65536.0 + 0.5) as i32;
    let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
    let r = y + ((fix(1.40200) * cr + ONE_HALF) >> 16);
    let g = y + ((-fix(0.34414) * cb - fix(0.71414) * cr + ONE_HALF) >> 16);
    let b = y + ((fix(1.77200) * cb + ONE_HALF) >> 16);
    [r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8]
}

/// Componente alla risoluzione dell'immagine: filtro triangolare per 2×1 e 2×2 (come
/// libjpeg con do_fancy_upsampling), ripetizione per gli altri rapporti. I bordi usano i
/// campioni reali (dimensioni del componente arrotondate per eccesso), non il riempimento
/// dei blocchi.
fn upsample(pl: &[u8], pw: usize, c: &Comp, hmax: usize, vmax: usize, w: usize, h: usize) -> Vec<u8> {
    let (fx, fy) = (hmax / c.h, vmax / c.v);
    let cw = (w * c.h).div_ceil(hmax);
    let chh = (h * c.v).div_ceil(vmax);
    let mut out = vec![0u8; w * h];
    let at = |x: usize, y: usize| pl[y.min(chh - 1) * pw + x.min(cw - 1)] as i32;
    if fx == 1 && fy == 1 {
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = at(x, y) as u8;
            }
        }
    } else if fx == 2 && fy == 1 && cw > 1 {
        for y in 0..h {
            for x in 0..w {
                let i = x / 2;
                let v = if x % 2 == 0 {
                    if i == 0 { at(0, y) } else { (at(i, y) * 3 + at(i - 1, y) + 1) >> 2 }
                } else if i + 1 >= cw {
                    at(cw - 1, y)
                } else {
                    (at(i, y) * 3 + at(i + 1, y) + 2) >> 2
                };
                out[y * w + x] = v as u8;
            }
        }
    } else if fx == 2 && fy == 2 && cw > 1 {
        for y in 0..h {
            let r = y / 2;
            // Riga vicina: sopra per le righe pari, sotto per le dispari.
            let rn = if y % 2 == 0 { r.saturating_sub(1) } else { (r + 1).min(chh - 1) };
            let col = |i: usize| at(i, r) * 3 + at(i, rn);
            for x in 0..w {
                let i = x / 2;
                let this = col(i);
                let v = if x % 2 == 0 {
                    if i == 0 { (this * 4 + 8) >> 4 } else { (this * 3 + col(i - 1) + 8) >> 4 }
                } else if i + 1 >= cw {
                    (this * 4 + 7) >> 4
                } else {
                    (this * 3 + col(i + 1) + 7) >> 4
                };
                out[y * w + x] = v as u8;
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                out[y * w + x] = at(x / fx, y / fy) as u8;
            }
        }
    }
    out
}

/// IDCT intera 8×8 come `jpeg_idct_islow` di libjpeg (coefficienti già dequantizzati, in
/// ordine naturale), con +128 e limitazione a 0..255.
fn idct_islow(inp: &[i32; 64], out: &mut [u8; 64]) {
    const CB: i32 = 13;
    const PB: i32 = 2;
    const F0298: i32 = 2446;
    const F0390: i32 = 3196;
    const F0541: i32 = 4433;
    const F0765: i32 = 6270;
    const F0899: i32 = 7373;
    const F1175: i32 = 9633;
    const F1501: i32 = 12299;
    const F1847: i32 = 15137;
    const F1961: i32 = 16069;
    const F2053: i32 = 16819;
    const F2562: i32 = 20995;
    const F3072: i32 = 25172;
    let descale = |x: i32, n: i32| (x + (1 << (n - 1))) >> n;
    let mut ws = [0i32; 64];
    // Passo 1: colonne.
    for c in 0..8 {
        let v = |r: usize| inp[r * 8 + c];
        if (1..8).all(|r| v(r) == 0) {
            let dcval = v(0) << PB;
            for r in 0..8 {
                ws[r * 8 + c] = dcval;
            }
            continue;
        }
        let (z2, z3) = (v(2), v(6));
        let z1 = (z2 + z3) * F0541;
        let tmp2 = z1 + z3 * -F1847;
        let tmp3 = z1 + z2 * F0765;
        let (z2, z3) = (v(0), v(4));
        let tmp0 = (z2 + z3) << CB;
        let tmp1 = (z2 - z3) << CB;
        let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (mut t0, mut t1, mut t2, mut t3) = (v(7), v(5), v(3), v(1));
        let (mut z1, mut z2, mut z3, mut z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
        let z5 = (z3 + z4) * F1175;
        t0 *= F0298;
        t1 *= F2053;
        t2 *= F3072;
        t3 *= F1501;
        z1 *= -F0899;
        z2 *= -F2562;
        z3 *= -F1961;
        z4 *= -F0390;
        z3 += z5;
        z4 += z5;
        t0 += z1 + z3;
        t1 += z2 + z4;
        t2 += z2 + z3;
        t3 += z1 + z4;
        let n = CB - PB;
        ws[c] = descale(tmp10 + t3, n);
        ws[7 * 8 + c] = descale(tmp10 - t3, n);
        ws[8 + c] = descale(tmp11 + t2, n);
        ws[6 * 8 + c] = descale(tmp11 - t2, n);
        ws[2 * 8 + c] = descale(tmp12 + t1, n);
        ws[5 * 8 + c] = descale(tmp12 - t1, n);
        ws[3 * 8 + c] = descale(tmp13 + t0, n);
        ws[4 * 8 + c] = descale(tmp13 - t0, n);
    }
    // Passo 2: righe.
    let lim = |x: i32| (x + 128).clamp(0, 255) as u8;
    for r in 0..8 {
        let v = |c: usize| ws[r * 8 + c];
        let n = CB + PB + 3;
        if (1..8).all(|c| v(c) == 0) {
            let d = lim(descale(v(0), PB + 3));
            out[r * 8..r * 8 + 8].fill(d);
            continue;
        }
        let (z2, z3) = (v(2), v(6));
        let z1 = (z2 + z3) * F0541;
        let tmp2 = z1 + z3 * -F1847;
        let tmp3 = z1 + z2 * F0765;
        let tmp0 = (v(0) + v(4)) << CB;
        let tmp1 = (v(0) - v(4)) << CB;
        let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
        let (mut t0, mut t1, mut t2, mut t3) = (v(7), v(5), v(3), v(1));
        let (mut z1, mut z2, mut z3, mut z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
        let z5 = (z3 + z4) * F1175;
        t0 *= F0298;
        t1 *= F2053;
        t2 *= F3072;
        t3 *= F1501;
        z1 *= -F0899;
        z2 *= -F2562;
        z3 *= -F1961;
        z4 *= -F0390;
        z3 += z5;
        z4 += z5;
        t0 += z1 + z3;
        t1 += z2 + z4;
        t2 += z2 + z3;
        t3 += z1 + z4;
        let o = &mut out[r * 8..r * 8 + 8];
        o[0] = lim(descale(tmp10 + t3, n));
        o[7] = lim(descale(tmp10 - t3, n));
        o[1] = lim(descale(tmp11 + t2, n));
        o[6] = lim(descale(tmp11 - t2, n));
        o[2] = lim(descale(tmp12 + t1, n));
        o[5] = lim(descale(tmp12 - t1, n));
        o[3] = lim(descale(tmp13 + t0, n));
        o[4] = lim(descale(tmp13 - t0, n));
    }
}
