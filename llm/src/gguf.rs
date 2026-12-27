//! Lettura dei file GGUF (formato di llama.cpp), versioni 2 e 3.
//!
//! Il file è già tutto in memoria: i tensori restano dove sono (nessuna copia).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) if v >= 0 => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::U64(v) => v,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        Some(match *self {
            Value::F32(v) => v,
            Value::F64(v) => v as f32,
            _ => self.as_u64()? as f32,
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

/// Tipi di dato dei tensori (numerazione di ggml).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    BF16,
    IQ4NL,
    IQ4XS,
    Other(u32),
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            20 => Self::IQ4NL,
            23 => Self::IQ4XS,
            30 => Self::BF16,
            o => Self::Other(o),
        }
    }

    /// (valori per blocco, byte per blocco).
    pub fn block(self) -> Option<(usize, usize)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::IQ4NL => (32, 18),
            Self::IQ4XS => (256, 136),
            Self::Other(_) => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensioni come in ggml: `dims[0]` è la più interna (lunghezza di una riga).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
    /// File (pezzo) del modello che contiene il tensore: 0 salvo nei modelli divisi.
    pub shard: usize,
}

impl TensorInfo {
    /// Elementi del tensore (0 se il prodotto delle dimensioni non sta in 64 bit: il file è
    /// rovinato e `parse` lo rifiuta).
    pub fn elements(&self) -> u64 {
        self.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).unwrap_or(0)
    }
    pub fn bytes(&self) -> Option<u64> {
        let (bs, bb) = self.ty.block()?;
        (self.elements() / bs as u64).checked_mul(bb as u64)
    }
}

/// Un file del modello: dove cominciano i dati dei tensori e quali parti sono in memoria.
pub struct Shard<'a> {
    pub data_start: u64,
    pub file_len: u64,
    /// Parti del file in memoria: (posizione nel file, byte). I tensori fuori da queste
    /// parti restano sul disco (per esempio la tabella a n-grammi di Qwen4).
    pub parts: Vec<(u64, &'a [u8])>,
}

pub struct Gguf<'a> {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub shards: Vec<Shard<'a>>,
}

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(msg: &str) -> Result<T, Error> {
    Err(Error(String::from(msg)))
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        // Le lunghezze vengono dal file: la somma non deve poter avvolgere.
        let Some(end) = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()) else {
            return err("file GGUF troncato");
        };
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, Error> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, Error> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 4 {
                    return err("array GGUF annidati troppo in profondità");
                }
                let ety = self.u32()?;
                let n = self.u64()? as usize;
                // Ogni elemento occupa almeno un byte (8 una stringa vuota o un array).
                let min = match ety {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    _ => 8,
                };
                if n > (self.buf.len() - self.pos) / min {
                    return err("array GGUF di lunghezza non valida");
                }
                // Spazio riservato limitato: cresce solo con gli elementi davvero letti.
                let mut v = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    v.push(self.value(ety, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => return err("tipo di metadato GGUF sconosciuto"),
        })
    }
}

/// Metadato `key` dall'inizio di un file GGUF anche troncato (le chiavi che vengono prima
/// del vocabolario).
pub fn first_value(head: &[u8], key: &str) -> Option<Value> {
    if !head.starts_with(b"GGUF") {
        return None;
    }
    let mut r = Reader { buf: head, pos: 4 };
    r.u32().ok()?;
    r.u64().ok()?;
    let nkv = r.u64().ok()?;
    for _ in 0..nkv {
        let k = r.string().ok()?;
        let ty = r.u32().ok()?;
        let v = r.value(ty, 0).ok()?;
        if k == key {
            return Some(v);
        }
    }
    None
}

/// Primo metadato stringa `key` dall'inizio di un file GGUF anche troncato (per esempio
/// l'architettura dal primo MiB, quando il vocabolario non ci entra).
pub fn first_string(head: &[u8], key: &str) -> Option<String> {
    if !head.starts_with(b"GGUF") {
        return None;
    }
    let mut r = Reader { buf: head, pos: 4 };
    r.u32().ok()?;
    r.u64().ok()?;
    let nkv = r.u64().ok()?;
    for _ in 0..nkv {
        let k = r.string().ok()?;
        let ty = r.u32().ok()?;
        let v = r.value(ty, 0).ok()?;
        if k == key {
            return v.as_str().map(String::from);
        }
    }
    None
}

impl<'a> Gguf<'a> {
    /// File intero in memoria.
    pub fn parse(file: &'a [u8]) -> Result<Gguf<'a>, Error> {
        Self::parse_parts(file.len() as u64, alloc::vec![(0, file)])
    }

    /// File di `file_len` byte di cui sono in memoria solo `parts` (posizione, byte); la
    /// prima parte comincia dall'inizio del file e contiene tutta l'intestazione.
    pub fn parse_parts(file_len: u64, parts: Vec<(u64, &'a [u8])>) -> Result<Gguf<'a>, Error> {
        let head = match parts.first() {
            Some((0, h)) => *h,
            _ => return err("manca l'inizio del file GGUF"),
        };
        let mut r = Reader { buf: head, pos: 0 };
        if r.take(4)? != b"GGUF" {
            return err("non è un file GGUF");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return err("versione GGUF non supportata");
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;
        if n_tensors > 1 << 20 || n_kv > 1 << 20 {
            return err("intestazione GGUF non valida");
        }
        let mut metadata = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let v = r.value(ty, 0)?;
            metadata.push((key, v));
        }
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            if nd == 0 || nd > 4 {
                return err("tensore senza dimensioni o con troppe dimensioni");
            }
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let ty = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            let t = TensorInfo { name, dims, ty, offset, shard: 0 };
            // Righe intere di blocchi e un numero di elementi rappresentabile.
            if let Some((bs, _)) = ty.block() {
                if t.dims[0] % bs as u64 != 0 || (t.elements() == 0 && t.dims.iter().all(|&d| d != 0)) {
                    return Err(Error(alloc::format!("tensore {} con dimensioni non valide", t.name)));
                }
            }
            tensors.push(t);
        }
        let align = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(32) as usize;
        let start = (r.pos.div_ceil(align.max(1)) * align.max(1)) as u64;
        if start > file_len {
            return err("file GGUF troncato prima dei dati");
        }
        for t in &tensors {
            if let Some(b) = t.bytes() {
                if start.checked_add(t.offset).and_then(|x| x.checked_add(b)).is_none_or(|e| e > file_len) {
                    return Err(Error(alloc::format!("il tensore {} esce dal file", t.name)));
                }
            }
        }
        Ok(Gguf { version, metadata, tensors, shards: alloc::vec![Shard { data_start: start, file_len, parts }] })
    }

    /// Aggiunge il pezzo successivo di un modello diviso in più file (`split.count`):
    /// i suoi tensori si aggiungono a quelli del primo, i metadati restano quelli del primo.
    pub fn add_shard(&mut self, other: Gguf<'a>) {
        let k = self.shards.len();
        self.tensors.extend(other.tensors.into_iter().map(|mut t| {
            t.shard = k;
            t
        }));
        self.shards.extend(other.shards);
    }

    /// Posizione del tensore nel suo file (per leggerlo dal disco).
    pub fn file_offset(&self, t: &TensorInfo) -> u64 {
        self.shards[t.shard].data_start + t.offset
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key)?.as_f32()
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Byte del tensore; vuoto se il tensore non è in memoria.
    pub fn tensor_data(&self, t: &TensorInfo) -> &'a [u8] {
        let b = t.bytes().unwrap_or(0);
        let at = self.file_offset(t);
        for (start, bytes) in &self.shards[t.shard].parts {
            if at >= *start && at.checked_add(b).is_some_and(|e| e <= start + bytes.len() as u64) {
                let o = (at - start) as usize;
                return &bytes[o..o + b as usize];
            }
        }
        &[]
    }

    /// Il tensore è in memoria (tutto in una delle parti caricate).
    pub fn in_memory(&self, t: &TensorInfo) -> bool {
        t.bytes().is_some_and(|b| b == 0 || !self.tensor_data(t).is_empty())
    }
}

/// Scrittore GGUF minimo, per le prove.
#[cfg(any(feature = "std", test))]
pub mod writer {
    use alloc::string::String;
    use alloc::vec::Vec;

    pub enum Meta {
        U32(u32),
        F32(f32),
        Str(String),
        StrArr(Vec<String>),
        I32Arr(Vec<i32>),
    }

    pub fn write(meta: &[(&str, Meta)], tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]) -> Vec<u8> {
        fn s(out: &mut Vec<u8>, v: &str) {
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            s(&mut out, k);
            match v {
                Meta::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Meta::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Meta::Str(x) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    s(&mut out, x);
                }
                Meta::StrArr(a) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        s(&mut out, x);
                    }
                }
                Meta::I32Arr(a) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for x in a {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (name, dims, ty, data) in tensors {
            s(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset += (data.len() as u64).div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let base = out.len();
        for ((_, _, _, data), off) in tensors.iter().zip(offsets) {
            out.resize(base + off as usize, 0);
            out.extend_from_slice(data);
        }
        out
    }
}
