//! Assemblatore del formato testuale WebAssembly (WAT) per i programmi che girano nel
//! sistema: il modello scrive il programma in WAT, questo modulo lo traduce nel binario che
//! esegue `wasmi`. La libreria `wat` della Bytecode Alliance usa la libreria standard, che nel
//! kernel non c'è: qui c'è il sottoinsieme che serve a programmi piccoli.
//!
//! Supportato: `module` con `type`, `import` (funzioni), `func` (nomi, `param`, `result`,
//! `local`, `export` e `import` in linea), `memory` (con `export` in linea), `data` attivi
//! sulla memoria 0, `global`, `export`, `start`; istruzioni di controllo (`block`, `loop`,
//! `if`/`else`, `br`, `br_if`, `br_table`, `return`, `call`, `select`, `drop`), variabili,
//! accessi alla memoria (`offset=`, `align=`), `memory.size/grow/copy/fill` e le istruzioni
//! numeriche di i32, i64, f32, f64, in forma piatta e annidata. Non supportati: tabelle e
//! `call_indirect`, valori multipli nei blocchi, tipi riferimento e SIMD.
//!
//! Gli errori dicono riga e colonna (servono al modello per correggersi).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Posizione nel testo (riga e colonna da 1).
#[derive(Clone, Copy, Debug)]
struct Pos(u32, u32);

#[derive(Clone, Debug)]
enum Sx {
    List(Vec<Sx>, Pos),
    Atom(String, Pos),
    Str(Vec<u8>, Pos),
}

impl Sx {
    fn pos(&self) -> Pos {
        match self {
            Sx::List(_, p) | Sx::Atom(_, p) | Sx::Str(_, p) => *p,
        }
    }
    fn atom(&self) -> Option<&str> {
        if let Sx::Atom(a, _) = self { Some(a) } else { None }
    }
    /// Lista che comincia con la parola `kw`.
    fn is_list(&self, kw: &str) -> bool {
        matches!(self, Sx::List(v, _) if v.first().and_then(Sx::atom) == Some(kw))
    }
    fn head(&self) -> Option<&str> {
        if let Sx::List(v, _) = self { v.first().and_then(Sx::atom) } else { None }
    }
}

fn err(p: Pos, msg: &str) -> String {
    format!("riga {}, colonna {}: {}", p.0, p.1, msg)
}

// ---------------------------------------------------------------------------
// Lettura del testo
// ---------------------------------------------------------------------------

fn parse_sx(text: &str) -> Result<Vec<Sx>, String> {
    let b = text.as_bytes();
    let (mut i, mut line, mut col) = (0usize, 1u32, 1u32);
    let mut stack: Vec<(Vec<Sx>, Pos)> = vec![(Vec::new(), Pos(1, 1))];
    let adv = |i: &mut usize, line: &mut u32, col: &mut u32, n: usize| {
        for k in 0..n {
            if b[*i + k] == b'\n' {
                *line += 1;
                *col = 1;
            } else if b[*i + k] & 0xc0 != 0x80 {
                *col += 1;
            }
        }
        *i += n;
    };
    while i < b.len() {
        let c = b[i];
        let p = Pos(line, col);
        if c.is_ascii_whitespace() {
            adv(&mut i, &mut line, &mut col, 1);
        } else if c == b';' && b.get(i + 1) == Some(&b';') {
            while i < b.len() && b[i] != b'\n' {
                adv(&mut i, &mut line, &mut col, 1);
            }
        } else if c == b'(' && b.get(i + 1) == Some(&b';') {
            // Commento a blocco, anche annidato.
            let mut depth = 0;
            loop {
                if i + 1 >= b.len() {
                    return Err(err(p, "commento (; non chiuso"));
                }
                if b[i] == b'(' && b[i + 1] == b';' {
                    depth += 1;
                    adv(&mut i, &mut line, &mut col, 2);
                } else if b[i] == b';' && b[i + 1] == b')' {
                    depth -= 1;
                    adv(&mut i, &mut line, &mut col, 2);
                    if depth == 0 {
                        break;
                    }
                } else {
                    adv(&mut i, &mut line, &mut col, 1);
                }
            }
        } else if c == b'(' {
            stack.push((Vec::new(), p));
            adv(&mut i, &mut line, &mut col, 1);
        } else if c == b')' {
            if stack.len() < 2 {
                return Err(err(p, "parentesi ) in più"));
            }
            let (items, start) = stack.pop().unwrap();
            stack.last_mut().unwrap().0.push(Sx::List(items, start));
            adv(&mut i, &mut line, &mut col, 1);
        } else if c == b'"' {
            adv(&mut i, &mut line, &mut col, 1);
            let mut out = Vec::new();
            loop {
                let Some(&ch) = b.get(i) else { return Err(err(p, "stringa non chiusa")) };
                if ch == b'"' {
                    adv(&mut i, &mut line, &mut col, 1);
                    break;
                }
                if ch == b'\\' {
                    let Some(&e) = b.get(i + 1) else { return Err(err(p, "stringa non chiusa")) };
                    let simple = match e {
                        b'n' => Some(b'\n'),
                        b't' => Some(b'\t'),
                        b'r' => Some(b'\r'),
                        b'"' => Some(b'"'),
                        b'\'' => Some(b'\''),
                        b'\\' => Some(b'\\'),
                        _ => None,
                    };
                    if let Some(v) = simple {
                        out.push(v);
                        adv(&mut i, &mut line, &mut col, 2);
                    } else if e == b'u' && b.get(i + 2) == Some(&b'{') {
                        let end = b[i + 3..].iter().position(|&x| x == b'}').ok_or_else(|| err(Pos(line, col), "\\u{ non chiuso"))?;
                        let hex = core::str::from_utf8(&b[i + 3..i + 3 + end]).unwrap_or("");
                        let cp = u32::from_str_radix(&hex.replace('_', ""), 16)
                            .ok()
                            .and_then(char::from_u32)
                            .ok_or_else(|| err(Pos(line, col), "carattere \\u{} non valido"))?;
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(cp.encode_utf8(&mut buf).as_bytes());
                        adv(&mut i, &mut line, &mut col, 4 + end);
                    } else if e.is_ascii_hexdigit() && b.get(i + 2).is_some_and(|x| x.is_ascii_hexdigit()) {
                        let hex = core::str::from_utf8(&b[i + 1..i + 3]).unwrap();
                        out.push(u8::from_str_radix(hex, 16).unwrap());
                        adv(&mut i, &mut line, &mut col, 3);
                    } else {
                        return Err(err(Pos(line, col), "sequenza \\ non valida nella stringa"));
                    }
                } else {
                    out.push(ch);
                    adv(&mut i, &mut line, &mut col, 1);
                }
            }
            stack.last_mut().unwrap().0.push(Sx::Str(out, p));
        } else {
            let start = i;
            while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'(' && b[i] != b')' && b[i] != b'"' && b[i] != b';' {
                adv(&mut i, &mut line, &mut col, 1);
            }
            stack.last_mut().unwrap().0.push(Sx::Atom(String::from_utf8_lossy(&b[start..i]).into_owned(), p));
        }
    }
    if stack.len() != 1 {
        let (_, p) = stack.last().unwrap();
        return Err(err(*p, "parentesi ( non chiusa"));
    }
    Ok(stack.pop().unwrap().0)
}

// ---------------------------------------------------------------------------
// Codifica binaria
// ---------------------------------------------------------------------------

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn name(out: &mut Vec<u8>, s: &[u8]) {
    uleb(out, s.len() as u64);
    out.extend_from_slice(s);
}

fn section(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    out.push(id);
    uleb(out, body.len() as u64);
    out.extend_from_slice(body);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
enum ValType {
    I32,
    I64,
    F32,
    F64,
}

impl ValType {
    fn code(self) -> u8 {
        match self {
            ValType::I32 => 0x7f,
            ValType::I64 => 0x7e,
            ValType::F32 => 0x7d,
            ValType::F64 => 0x7c,
        }
    }
}

fn valtype(s: &Sx) -> Result<ValType, String> {
    match s.atom() {
        Some("i32") => Ok(ValType::I32),
        Some("i64") => Ok(ValType::I64),
        Some("f32") => Ok(ValType::F32),
        Some("f64") => Ok(ValType::F64),
        _ => Err(err(s.pos(), "tipo non valido (servono i32, i64, f32 o f64)")),
    }
}

type FuncType = (Vec<ValType>, Vec<ValType>);

// ---------------------------------------------------------------------------
// Numeri
// ---------------------------------------------------------------------------

fn parse_int(s: &str) -> Option<i128> {
    let t = s.replace('_', "");
    let (neg, t) = match t.strip_prefix('-') {
        Some(r) => (true, String::from(r)),
        None => (false, String::from(t.strip_prefix('+').unwrap_or(&t))),
    };
    let v = if let Some(h) = t.strip_prefix("0x") { i128::from_str_radix(h, 16).ok()? } else { t.parse::<i128>().ok()? };
    Some(if neg { -v } else { v })
}

fn parse_u32(s: &Sx) -> Result<u32, String> {
    s.atom()
        .and_then(parse_int)
        .filter(|v| (0..=u32::MAX as i128).contains(v))
        .map(|v| v as u32)
        .ok_or_else(|| err(s.pos(), "numero intero non negativo atteso"))
}

fn parse_float(s: &str) -> Option<f64> {
    let t = s.replace('_', "");
    match t.as_str() {
        "inf" | "+inf" => return Some(f64::INFINITY),
        "-inf" => return Some(f64::NEG_INFINITY),
        "nan" | "+nan" => return Some(f64::NAN),
        "-nan" => return Some(-f64::NAN),
        _ => {}
    }
    if t.contains("0x") {
        // Esadecimali interi (i float esadecimali con il punto non servono ai programmi).
        return parse_int(&t).map(|v| v as f64);
    }
    t.parse::<f64>().ok()
}

// ---------------------------------------------------------------------------
// Istruzioni
// ---------------------------------------------------------------------------

/// Istruzioni senza immediati: codice (con il prefisso 0xFC per quelle a due byte).
fn simple_op(op: &str) -> Option<&'static [u8]> {
    Some(match op {
        "unreachable" => &[0x00],
        "nop" => &[0x01],
        "return" => &[0x0f],
        "drop" => &[0x1a],
        "select" => &[0x1b],
        "i32.eqz" => &[0x45],
        "i32.eq" => &[0x46],
        "i32.ne" => &[0x47],
        "i32.lt_s" => &[0x48],
        "i32.lt_u" => &[0x49],
        "i32.gt_s" => &[0x4a],
        "i32.gt_u" => &[0x4b],
        "i32.le_s" => &[0x4c],
        "i32.le_u" => &[0x4d],
        "i32.ge_s" => &[0x4e],
        "i32.ge_u" => &[0x4f],
        "i64.eqz" => &[0x50],
        "i64.eq" => &[0x51],
        "i64.ne" => &[0x52],
        "i64.lt_s" => &[0x53],
        "i64.lt_u" => &[0x54],
        "i64.gt_s" => &[0x55],
        "i64.gt_u" => &[0x56],
        "i64.le_s" => &[0x57],
        "i64.le_u" => &[0x58],
        "i64.ge_s" => &[0x59],
        "i64.ge_u" => &[0x5a],
        "f32.eq" => &[0x5b],
        "f32.ne" => &[0x5c],
        "f32.lt" => &[0x5d],
        "f32.gt" => &[0x5e],
        "f32.le" => &[0x5f],
        "f32.ge" => &[0x60],
        "f64.eq" => &[0x61],
        "f64.ne" => &[0x62],
        "f64.lt" => &[0x63],
        "f64.gt" => &[0x64],
        "f64.le" => &[0x65],
        "f64.ge" => &[0x66],
        "i32.clz" => &[0x67],
        "i32.ctz" => &[0x68],
        "i32.popcnt" => &[0x69],
        "i32.add" => &[0x6a],
        "i32.sub" => &[0x6b],
        "i32.mul" => &[0x6c],
        "i32.div_s" => &[0x6d],
        "i32.div_u" => &[0x6e],
        "i32.rem_s" => &[0x6f],
        "i32.rem_u" => &[0x70],
        "i32.and" => &[0x71],
        "i32.or" => &[0x72],
        "i32.xor" => &[0x73],
        "i32.shl" => &[0x74],
        "i32.shr_s" => &[0x75],
        "i32.shr_u" => &[0x76],
        "i32.rotl" => &[0x77],
        "i32.rotr" => &[0x78],
        "i64.clz" => &[0x79],
        "i64.ctz" => &[0x7a],
        "i64.popcnt" => &[0x7b],
        "i64.add" => &[0x7c],
        "i64.sub" => &[0x7d],
        "i64.mul" => &[0x7e],
        "i64.div_s" => &[0x7f],
        "i64.div_u" => &[0x80],
        "i64.rem_s" => &[0x81],
        "i64.rem_u" => &[0x82],
        "i64.and" => &[0x83],
        "i64.or" => &[0x84],
        "i64.xor" => &[0x85],
        "i64.shl" => &[0x86],
        "i64.shr_s" => &[0x87],
        "i64.shr_u" => &[0x88],
        "i64.rotl" => &[0x89],
        "i64.rotr" => &[0x8a],
        "f32.abs" => &[0x8b],
        "f32.neg" => &[0x8c],
        "f32.ceil" => &[0x8d],
        "f32.floor" => &[0x8e],
        "f32.trunc" => &[0x8f],
        "f32.nearest" => &[0x90],
        "f32.sqrt" => &[0x91],
        "f32.add" => &[0x92],
        "f32.sub" => &[0x93],
        "f32.mul" => &[0x94],
        "f32.div" => &[0x95],
        "f32.min" => &[0x96],
        "f32.max" => &[0x97],
        "f32.copysign" => &[0x98],
        "f64.abs" => &[0x99],
        "f64.neg" => &[0x9a],
        "f64.ceil" => &[0x9b],
        "f64.floor" => &[0x9c],
        "f64.trunc" => &[0x9d],
        "f64.nearest" => &[0x9e],
        "f64.sqrt" => &[0x9f],
        "f64.add" => &[0xa0],
        "f64.sub" => &[0xa1],
        "f64.mul" => &[0xa2],
        "f64.div" => &[0xa3],
        "f64.min" => &[0xa4],
        "f64.max" => &[0xa5],
        "f64.copysign" => &[0xa6],
        "i32.wrap_i64" => &[0xa7],
        "i32.trunc_f32_s" => &[0xa8],
        "i32.trunc_f32_u" => &[0xa9],
        "i32.trunc_f64_s" => &[0xaa],
        "i32.trunc_f64_u" => &[0xab],
        "i64.extend_i32_s" => &[0xac],
        "i64.extend_i32_u" => &[0xad],
        "i64.trunc_f32_s" => &[0xae],
        "i64.trunc_f32_u" => &[0xaf],
        "i64.trunc_f64_s" => &[0xb0],
        "i64.trunc_f64_u" => &[0xb1],
        "f32.convert_i32_s" => &[0xb2],
        "f32.convert_i32_u" => &[0xb3],
        "f32.convert_i64_s" => &[0xb4],
        "f32.convert_i64_u" => &[0xb5],
        "f32.demote_f64" => &[0xb6],
        "f64.convert_i32_s" => &[0xb7],
        "f64.convert_i32_u" => &[0xb8],
        "f64.convert_i64_s" => &[0xb9],
        "f64.convert_i64_u" => &[0xba],
        "f64.promote_f32" => &[0xbb],
        "i32.reinterpret_f32" => &[0xbc],
        "i64.reinterpret_f64" => &[0xbd],
        "f32.reinterpret_i32" => &[0xbe],
        "f64.reinterpret_i64" => &[0xbf],
        "i32.extend8_s" => &[0xc0],
        "i32.extend16_s" => &[0xc1],
        "i64.extend8_s" => &[0xc2],
        "i64.extend16_s" => &[0xc3],
        "i64.extend32_s" => &[0xc4],
        "i32.trunc_sat_f32_s" => &[0xfc, 0x00],
        "i32.trunc_sat_f32_u" => &[0xfc, 0x01],
        "i32.trunc_sat_f64_s" => &[0xfc, 0x02],
        "i32.trunc_sat_f64_u" => &[0xfc, 0x03],
        "i64.trunc_sat_f32_s" => &[0xfc, 0x04],
        "i64.trunc_sat_f32_u" => &[0xfc, 0x05],
        "i64.trunc_sat_f64_s" => &[0xfc, 0x06],
        "i64.trunc_sat_f64_u" => &[0xfc, 0x07],
        "memory.size" => &[0x3f, 0x00],
        "memory.grow" => &[0x40, 0x00],
        "memory.copy" => &[0xfc, 0x0a, 0x00, 0x00],
        "memory.fill" => &[0xfc, 0x0b, 0x00],
        _ => return None,
    })
}

/// Accessi alla memoria: (codice, allineamento naturale in log2).
fn mem_op(op: &str) -> Option<(u8, u32)> {
    Some(match op {
        "i32.load" => (0x28, 2),
        "i64.load" => (0x29, 3),
        "f32.load" => (0x2a, 2),
        "f64.load" => (0x2b, 3),
        "i32.load8_s" => (0x2c, 0),
        "i32.load8_u" => (0x2d, 0),
        "i32.load16_s" => (0x2e, 1),
        "i32.load16_u" => (0x2f, 1),
        "i64.load8_s" => (0x30, 0),
        "i64.load8_u" => (0x31, 0),
        "i64.load16_s" => (0x32, 1),
        "i64.load16_u" => (0x33, 1),
        "i64.load32_s" => (0x34, 2),
        "i64.load32_u" => (0x35, 2),
        "i32.store" => (0x36, 2),
        "i64.store" => (0x37, 3),
        "f32.store" => (0x38, 2),
        "f64.store" => (0x39, 3),
        "i32.store8" => (0x3a, 0),
        "i32.store16" => (0x3b, 1),
        "i64.store8" => (0x3c, 0),
        "i64.store16" => (0x3d, 1),
        "i64.store32" => (0x3e, 2),
        _ => return None,
    })
}

/// Nomi del modulo: indice per nome, per ogni spazio.
#[derive(Default)]
struct Names {
    funcs: BTreeMap<String, u32>,
    globals: BTreeMap<String, u32>,
    types: BTreeMap<String, u32>,
    memories: BTreeMap<String, u32>,
}

fn index_of(map: &BTreeMap<String, u32>, s: &Sx, what: &str) -> Result<u32, String> {
    match s.atom() {
        Some(a) if a.starts_with('$') => map.get(a).copied().ok_or_else(|| err(s.pos(), &format!("{} {} non definito", what, a))),
        Some(_) => parse_u32(s),
        None => Err(err(s.pos(), &format!("serve un indice o un nome di {}", what))),
    }
}

/// Compilazione del corpo di una funzione.
struct Body<'a> {
    names: &'a Names,
    locals: BTreeMap<String, u32>,
    labels: Vec<Option<String>>,
    code: Vec<u8>,
}

/// Cosa esporta un `export`: funzione definita (indice fra le definite, prima di contare gli
/// import), funzione per riferimento (risolto quando tutti i nomi sono noti), memoria, globale.
enum Target {
    LocalFunc(u32),
    FuncRef(Sx),
    Memory,
    Global(u32),
}

impl Body<'_> {
    fn label(&self, s: &Sx) -> Result<u32, String> {
        match s.atom() {
            Some(a) if a.starts_with('$') => self
                .labels
                .iter()
                .rev()
                .position(|l| l.as_deref() == Some(a))
                .map(|d| d as u32)
                .ok_or_else(|| err(s.pos(), &format!("etichetta {} non trovata fra i blocchi aperti", a))),
            Some(_) => {
                let d = parse_u32(s)?;
                if d as usize >= self.labels.len() {
                    return Err(err(s.pos(), "profondità del salto oltre i blocchi aperti"));
                }
                Ok(d)
            }
            None => Err(err(s.pos(), "serve un'etichetta")),
        }
    }

    /// Tipo di blocco: `(result t)` facoltativo, letto da `items[*i..]`.
    fn block_type(&mut self, items: &[Sx], i: &mut usize) -> Result<(), String> {
        let mut result: Option<ValType> = None;
        while let Some(s) = items.get(*i) {
            if s.is_list("result") {
                let Sx::List(v, p) = s else { unreachable!() };
                if v.len() > 2 || result.is_some() {
                    return Err(err(*p, "un blocco può dare al massimo un valore"));
                }
                if v.len() == 2 {
                    result = Some(valtype(&v[1])?);
                }
                *i += 1;
            } else if s.is_list("param") {
                return Err(err(s.pos(), "parametri nei blocchi non supportati"));
            } else {
                break;
            }
        }
        self.code.push(result.map_or(0x40, ValType::code));
        Ok(())
    }

    fn label_name(items: &[Sx], i: &mut usize) -> Option<String> {
        match items.get(*i).and_then(Sx::atom) {
            Some(a) if a.starts_with('$') => {
                *i += 1;
                Some(String::from(a))
            }
            _ => None,
        }
    }

    /// Una sequenza di istruzioni (piatte o annidate).
    fn seq(&mut self, items: &[Sx]) -> Result<(), String> {
        let mut i = 0;
        while i < items.len() {
            match &items[i] {
                Sx::List(..) => {
                    self.folded(&items[i])?;
                    i += 1;
                }
                Sx::Atom(op, p) => {
                    let p = *p;
                    let op = op.clone();
                    i += 1;
                    self.flat(&op, p, items, &mut i)?;
                }
                Sx::Str(_, p) => return Err(err(*p, "stringa fuori posto fra le istruzioni")),
            }
        }
        Ok(())
    }

    /// Istruzione piatta `op` con gli immediati che seguono in `items[*i..]`.
    fn flat(&mut self, op: &str, p: Pos, items: &[Sx], i: &mut usize) -> Result<(), String> {
        match op {
            "block" | "loop" | "if" => {
                let l = Self::label_name(items, i);
                self.code.push(match op {
                    "block" => 0x02,
                    "loop" => 0x03,
                    _ => 0x04,
                });
                self.block_type(items, i)?;
                self.labels.push(l);
            }
            "else" => {
                if self.labels.is_empty() {
                    return Err(err(p, "else fuori da un if"));
                }
                self.code.push(0x05);
                Self::label_name(items, i);
            }
            "end" => {
                if self.labels.pop().is_none() {
                    return Err(err(p, "end senza un blocco aperto"));
                }
                self.code.push(0x0b);
                Self::label_name(items, i);
            }
            _ => {
                let imm: Vec<Sx> = items[*i..].iter().take_while(|s| !matches!(s, Sx::List(..))).cloned().collect();
                let used = self.instr(op, p, &imm)?;
                *i += used;
            }
        }
        Ok(())
    }

    /// Istruzione annidata `(op immediati* espressioni*)` o blocco annidato.
    fn folded(&mut self, s: &Sx) -> Result<(), String> {
        let Sx::List(v, p) = s else { unreachable!() };
        let Some(op) = v.first().and_then(Sx::atom) else { return Err(err(*p, "istruzione attesa dopo (")) };
        let mut i = 1;
        match op {
            "block" | "loop" => {
                let l = Self::label_name(v, &mut i);
                self.code.push(if op == "block" { 0x02 } else { 0x03 });
                self.block_type(v, &mut i)?;
                self.labels.push(l);
                self.seq(&v[i..])?;
                self.labels.pop();
                self.code.push(0x0b);
            }
            "if" => {
                let l = Self::label_name(v, &mut i);
                // Il tipo si scrive dopo la condizione: si legge ora, si emette dopo.
                let mut bt_code = Vec::new();
                core::mem::swap(&mut self.code, &mut bt_code);
                self.block_type(v, &mut i)?;
                core::mem::swap(&mut self.code, &mut bt_code);
                let mut then: Option<&Sx> = None;
                let mut els: Option<&Sx> = None;
                for x in &v[i..] {
                    if x.is_list("then") {
                        then = Some(x);
                    } else if x.is_list("else") {
                        els = Some(x);
                    } else if then.is_none() {
                        self.folded_or_err(x)?;
                    } else {
                        return Err(err(x.pos(), "dopo (then ...) può esserci solo (else ...)"));
                    }
                }
                let Some(Sx::List(t, _)) = then else { return Err(err(*p, "if annidato senza (then ...)")) };
                self.code.push(0x04);
                self.code.extend_from_slice(&bt_code);
                self.labels.push(l);
                self.seq(&t[1..])?;
                if let Some(Sx::List(e, _)) = els {
                    self.code.push(0x05);
                    self.seq(&e[1..])?;
                }
                self.labels.pop();
                self.code.push(0x0b);
            }
            _ => {
                let imm: Vec<Sx> = v[1..].iter().take_while(|s| !matches!(s, Sx::List(..))).cloned().collect();
                // Prima gli operandi (le liste dopo gli immediati), poi l'istruzione.
                let n = imm.len();
                for x in &v[1 + n..] {
                    self.folded_or_err(x)?;
                }
                let mut tmp = Vec::new();
                core::mem::swap(&mut self.code, &mut tmp);
                let used = self.instr(op, *p, &imm);
                core::mem::swap(&mut self.code, &mut tmp);
                let used = used?;
                if used != n {
                    return Err(err(imm[used].pos(), "immediato in più nell'istruzione"));
                }
                self.code.extend_from_slice(&tmp);
            }
        }
        Ok(())
    }

    fn folded_or_err(&mut self, x: &Sx) -> Result<(), String> {
        if matches!(x, Sx::List(..)) { self.folded(x) } else { Err(err(x.pos(), "qui serve un'espressione fra parentesi")) }
    }

    /// Scrive l'istruzione `op` con i suoi immediati; restituisce quanti ne ha usati.
    fn instr(&mut self, op: &str, p: Pos, imm: &[Sx]) -> Result<usize, String> {
        let need = |k: usize| -> Result<&Sx, String> { imm.get(k).ok_or_else(|| err(p, &format!("{}: manca un immediato", op))) };
        if let Some(code) = simple_op(op) {
            self.code.extend_from_slice(code);
            return Ok(0);
        }
        if let Some((code, natural)) = mem_op(op) {
            let (mut offset, mut align, mut used) = (0u64, natural, 0);
            for s in imm {
                match s.atom() {
                    Some(a) if a.starts_with("offset=") => {
                        offset = parse_int(&a[7..]).filter(|v| (0..=u32::MAX as i128).contains(v)).ok_or_else(|| err(s.pos(), "offset non valido"))? as u64;
                    }
                    Some(a) if a.starts_with("align=") => {
                        let v = parse_int(&a[6..]).filter(|v| *v > 0 && (*v as u64).is_power_of_two()).ok_or_else(|| err(s.pos(), "align non valido"))?;
                        align = (v as u64).trailing_zeros();
                    }
                    _ => break,
                }
                used += 1;
            }
            self.code.push(code);
            uleb(&mut self.code, align as u64);
            uleb(&mut self.code, offset);
            return Ok(used);
        }
        match op {
            "local.get" | "local.set" | "local.tee" => {
                let s = need(0)?;
                let idx = match s.atom() {
                    Some(a) if a.starts_with('$') => *self.locals.get(a).ok_or_else(|| err(s.pos(), &format!("variabile locale {} non definita", a)))?,
                    _ => parse_u32(s)?,
                };
                self.code.push(match op {
                    "local.get" => 0x20,
                    "local.set" => 0x21,
                    _ => 0x22,
                });
                uleb(&mut self.code, idx as u64);
                Ok(1)
            }
            "global.get" | "global.set" => {
                let idx = index_of(&self.names.globals, need(0)?, "variabile globale")?;
                self.code.push(if op == "global.get" { 0x23 } else { 0x24 });
                uleb(&mut self.code, idx as u64);
                Ok(1)
            }
            "call" => {
                let idx = index_of(&self.names.funcs, need(0)?, "funzione")?;
                self.code.push(0x10);
                uleb(&mut self.code, idx as u64);
                Ok(1)
            }
            "br" | "br_if" => {
                let d = self.label(need(0)?)?;
                self.code.push(if op == "br" { 0x0c } else { 0x0d });
                uleb(&mut self.code, d as u64);
                Ok(1)
            }
            "br_table" => {
                let mut ds = Vec::new();
                for s in imm {
                    match s.atom() {
                        Some(a) if a.starts_with('$') || parse_int(a).is_some() => ds.push(self.label(s)?),
                        _ => break,
                    }
                }
                if ds.is_empty() {
                    return Err(err(p, "br_table senza etichette"));
                }
                let n = ds.len();
                self.code.push(0x0e);
                uleb(&mut self.code, (n - 1) as u64);
                for d in ds {
                    uleb(&mut self.code, d as u64);
                }
                Ok(n)
            }
            "i32.const" | "i64.const" => {
                let s = need(0)?;
                let v = s.atom().and_then(parse_int).ok_or_else(|| err(s.pos(), "costante intera non valida"))?;
                if op == "i32.const" {
                    if !(i32::MIN as i128..=u32::MAX as i128).contains(&v) {
                        return Err(err(s.pos(), "costante fuori dai 32 bit"));
                    }
                    self.code.push(0x41);
                    sleb(&mut self.code, v as u32 as i32 as i64);
                } else {
                    if !(i64::MIN as i128..=u64::MAX as i128).contains(&v) {
                        return Err(err(s.pos(), "costante fuori dai 64 bit"));
                    }
                    self.code.push(0x42);
                    sleb(&mut self.code, v as u64 as i64);
                }
                Ok(1)
            }
            "f32.const" | "f64.const" => {
                let s = need(0)?;
                let v = s.atom().and_then(parse_float).ok_or_else(|| err(s.pos(), "costante decimale non valida"))?;
                if op == "f32.const" {
                    self.code.push(0x43);
                    self.code.extend_from_slice(&(v as f32).to_le_bytes());
                } else {
                    self.code.push(0x44);
                    self.code.extend_from_slice(&v.to_le_bytes());
                }
                Ok(1)
            }
            "call_indirect" => Err(err(p, "call_indirect non supportato (niente tabelle)")),
            _ => Err(err(p, &format!("istruzione sconosciuta: {}", op))),
        }
    }
}

// ---------------------------------------------------------------------------
// Modulo
// ---------------------------------------------------------------------------

struct Func<'a> {
    ty: u32,
    params: Vec<(Option<String>, ValType)>,
    locals: Vec<(Option<String>, ValType)>,
    body: &'a [Sx],
    pos: Pos,
}

fn type_index(types: &mut Vec<FuncType>, t: FuncType) -> u32 {
    if let Some(i) = types.iter().position(|x| *x == t) {
        return i as u32;
    }
    types.push(t);
    (types.len() - 1) as u32
}

/// Legge `(type $t)?`, `(param ...)*`, `(result ...)*` da `items[*i..]`; restituisce il tipo
/// e i parametri con i nomi.
fn func_sig(items: &[Sx], i: &mut usize, names: &Names, types: &mut Vec<FuncType>) -> Result<(u32, Vec<(Option<String>, ValType)>), String> {
    let mut explicit: Option<u32> = None;
    let mut params = Vec::new();
    let mut results = Vec::new();
    while let Some(s) = items.get(*i) {
        let Sx::List(v, p) = s else { break };
        match s.head() {
            Some("type") => {
                let t = v.get(1).ok_or_else(|| err(*p, "(type) senza indice"))?;
                explicit = Some(index_of(&names.types, t, "tipo")?);
            }
            Some("param") => match v.get(1).and_then(Sx::atom) {
                Some(n) if n.starts_with('$') => {
                    let t = v.get(2).ok_or_else(|| err(*p, "parametro senza tipo"))?;
                    params.push((Some(String::from(n)), valtype(t)?));
                }
                _ => {
                    for t in &v[1..] {
                        params.push((None, valtype(t)?));
                    }
                }
            },
            Some("result") => {
                for t in &v[1..] {
                    results.push(valtype(t)?);
                }
            }
            _ => break,
        }
        *i += 1;
    }
    let sig: FuncType = (params.iter().map(|p| p.1).collect(), results);
    let ty = match explicit {
        Some(t) => {
            let decl = types.get(t as usize).cloned().ok_or_else(|| err(items[0].pos(), "tipo inesistente"))?;
            if (!sig.0.is_empty() || !sig.1.is_empty()) && decl != sig {
                return Err(err(items[0].pos(), "la firma non corrisponde al (type) indicato"));
            }
            if params.is_empty() {
                params = decl.0.iter().map(|t| (None, *t)).collect();
            }
            t
        }
        None => type_index(types, sig),
    };
    Ok((ty, params))
}

/// Inline `(export "nome")` e `(import "modulo" "nome")` subito dopo il nome.
fn inline_export_import(items: &[Sx], i: &mut usize) -> Result<(Vec<Vec<u8>>, Option<(Vec<u8>, Vec<u8>)>), String> {
    let mut exports = Vec::new();
    let mut import = None;
    while let Some(s) = items.get(*i) {
        match s {
            Sx::List(v, p) if s.head() == Some("export") => {
                let Some(Sx::Str(n, _)) = v.get(1) else { return Err(err(*p, "(export) senza nome fra virgolette")) };
                exports.push(n.clone());
            }
            Sx::List(v, p) if s.head() == Some("import") => {
                let (Some(Sx::Str(m, _)), Some(Sx::Str(n, _))) = (v.get(1), v.get(2)) else {
                    return Err(err(*p, "(import) vuole modulo e nome fra virgolette"));
                };
                import = Some((m.clone(), n.clone()));
            }
            _ => break,
        }
        *i += 1;
    }
    Ok((exports, import))
}

fn const_expr(s: &Sx, names: &Names) -> Result<Vec<u8>, String> {
    let mut b = Body { names, locals: BTreeMap::new(), labels: Vec::new(), code: Vec::new() };
    b.folded_or_err(s)?;
    let mut c = b.code;
    c.push(0x0b);
    Ok(c)
}

/// Traduce un modulo WAT nel binario WebAssembly.
pub fn assemble(text: &str) -> Result<Vec<u8>, String> {
    let top = parse_sx(text)?;
    // Il modulo può essere scritto con o senza `(module ...)` intorno.
    let fields: Vec<Sx> = match top.as_slice() {
        [m] if m.is_list("module") => {
            let Sx::List(v, _) = m else { unreachable!() };
            let mut i = 1;
            if v.get(1).and_then(Sx::atom).is_some_and(|a| a.starts_with('$')) {
                i = 2;
            }
            v[i..].to_vec()
        }
        _ => top,
    };
    let mut names = Names::default();
    let mut types: Vec<FuncType> = Vec::new();
    // Primo giro: tipi dichiarati e nomi (le funzioni importate vengono prima).
    for f in &fields {
        if let Sx::List(v, p) = f {
            if f.head() == Some("type") {
                let mut i = 1;
                let n = Body::label_name(v, &mut i);
                let Some(Sx::List(fv, fp)) = v.get(i) else { return Err(err(*p, "(type) senza (func ...)")) };
                if fv.first().and_then(Sx::atom) != Some("func") {
                    return Err(err(*fp, "solo tipi di funzione"));
                }
                let mut k = 1;
                let (_, params) = func_sig(fv, &mut k, &names, &mut Vec::new())?;
                let mut results = Vec::new();
                for x in &fv[1..] {
                    if x.is_list("result") {
                        let Sx::List(rv, _) = x else { unreachable!() };
                        for t in &rv[1..] {
                            results.push(valtype(t)?);
                        }
                    }
                }
                let t: FuncType = (params.iter().map(|p| p.1).collect(), results);
                types.push(t);
                if let Some(n) = n {
                    names.types.insert(n, (types.len() - 1) as u32);
                }
            }
        }
    }
    // Funzioni: importate (in ordine), poi definite.
    let mut imports: Vec<(Vec<u8>, Vec<u8>, u32)> = Vec::new();
    let mut funcs: Vec<Func> = Vec::new();
    let mut exports: Vec<(Vec<u8>, Target)> = Vec::new();
    let mut memory: Option<(u32, Option<u32>)> = None;
    let mut globals: Vec<(ValType, bool, Vec<u8>)> = Vec::new();
    let mut datas: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut start: Option<&Sx> = None;
    let mut func_names_defined: Vec<(Option<String>, bool)> = Vec::new(); // (nome, importata)
    for f in &fields {
        let Sx::List(v, p) = f else { return Err(err(f.pos(), "campo del modulo atteso fra parentesi")) };
        match f.head() {
            Some("import") => {
                let (Some(Sx::Str(m, _)), Some(Sx::Str(n, _)), Some(desc)) = (v.get(1), v.get(2), v.get(3)) else {
                    return Err(err(*p, "(import \"modulo\" \"nome\" (func ...))"));
                };
                let Sx::List(dv, dp) = desc else { return Err(err(desc.pos(), "descrizione dell'import attesa")) };
                if desc.head() != Some("func") {
                    return Err(err(*dp, "si possono importare solo funzioni"));
                }
                let mut i = 1;
                let fname = Body::label_name(dv, &mut i);
                let (ty, _) = func_sig(dv, &mut i, &names, &mut types)?;
                imports.push((m.clone(), n.clone(), ty));
                func_names_defined.push((fname, true));
            }
            Some("func") => {
                let mut i = 1;
                let fname = Body::label_name(v, &mut i);
                let (exps, imp) = inline_export_import(v, &mut i)?;
                let (ty, params) = func_sig(v, &mut i, &names, &mut types)?;
                if let Some((m, n)) = imp {
                    imports.push((m, n, ty));
                    func_names_defined.push((fname, true));
                    if !exps.is_empty() {
                        return Err(err(*p, "una funzione importata non si esporta"));
                    }
                    continue;
                }
                let mut locals = Vec::new();
                while let Some(s) = v.get(i) {
                    if !s.is_list("local") {
                        break;
                    }
                    let Sx::List(lv, lp) = s else { unreachable!() };
                    match lv.get(1).and_then(Sx::atom) {
                        Some(n) if n.starts_with('$') => {
                            let t = lv.get(2).ok_or_else(|| err(*lp, "variabile locale senza tipo"))?;
                            locals.push((Some(String::from(n)), valtype(t)?));
                        }
                        _ => {
                            for t in &lv[1..] {
                                locals.push((None, valtype(t)?));
                            }
                        }
                    }
                    i += 1;
                }
                let idx = funcs.len() as u32; // fra le definite: gli import si sommano dopo
                for e in exps {
                    exports.push((e, Target::LocalFunc(idx)));
                }
                funcs.push(Func { ty, params, locals, body: &v[i..], pos: *p });
                func_names_defined.push((fname, false));
            }
            Some("memory") => {
                if memory.is_some() {
                    return Err(err(*p, "una sola memoria"));
                }
                let mut i = 1;
                if let Some(n) = Body::label_name(v, &mut i) {
                    names.memories.insert(n, 0);
                }
                let (exps, imp) = inline_export_import(v, &mut i)?;
                if imp.is_some() {
                    return Err(err(*p, "memoria importata non supportata"));
                }
                for e in exps {
                    exports.push((e, Target::Memory));
                }
                let min = parse_u32(v.get(i).ok_or_else(|| err(*p, "memoria senza dimensione (pagine da 64 KiB)"))?)?;
                let max = v.get(i + 1).map(parse_u32).transpose()?;
                memory = Some((min, max));
            }
            Some("global") => {
                let mut i = 1;
                if let Some(n) = Body::label_name(v, &mut i) {
                    names.globals.insert(n, globals.len() as u32);
                }
                let (exps, _) = inline_export_import(v, &mut i)?;
                for e in exps {
                    exports.push((e, Target::Global(globals.len() as u32)));
                }
                let t = v.get(i).ok_or_else(|| err(*p, "variabile globale senza tipo"))?;
                let (ty, mutable) = if t.is_list("mut") {
                    let Sx::List(mv, mp) = t else { unreachable!() };
                    (valtype(mv.get(1).ok_or_else(|| err(*mp, "(mut) senza tipo"))?)?, true)
                } else {
                    (valtype(t)?, false)
                };
                let init = v.get(i + 1).ok_or_else(|| err(*p, "variabile globale senza valore iniziale"))?;
                globals.push((ty, mutable, Vec::new()));
                let code = const_expr(init, &names)?;
                globals.last_mut().unwrap().2 = code;
            }
            Some("data") => {
                let mut i = 1;
                Body::label_name(v, &mut i);
                let off = v.get(i).ok_or_else(|| err(*p, "(data) senza posizione"))?;
                let off_expr = if off.is_list("offset") {
                    let Sx::List(ov, op) = off else { unreachable!() };
                    const_expr(ov.get(1).ok_or_else(|| err(*op, "(offset) vuoto"))?, &names)?
                } else if off.is_list("memory") {
                    return Err(err(off.pos(), "(data (memory ...)) non supportato: c'è una sola memoria"));
                } else {
                    const_expr(off, &names)?
                };
                let mut bytes = Vec::new();
                for s in &v[i + 1..] {
                    let Sx::Str(b, _) = s else { return Err(err(s.pos(), "nel (data) servono stringhe fra virgolette")) };
                    bytes.extend_from_slice(b);
                }
                datas.push((off_expr, bytes));
            }
            Some("export") => {
                let (Some(Sx::Str(n, _)), Some(d)) = (v.get(1), v.get(2)) else {
                    return Err(err(*p, "(export \"nome\" (func $f))"));
                };
                let Sx::List(dv, dp) = d else { return Err(err(d.pos(), "descrizione dell'export attesa")) };
                let target = dv.get(1).ok_or_else(|| err(*dp, "export senza indice"))?;
                match d.head() {
                    // Le funzioni si risolvono alla fine, quando tutti i nomi sono noti.
                    Some("func") => exports.push((n.clone(), Target::FuncRef(target.clone()))),
                    Some("memory") => exports.push((n.clone(), Target::Memory)),
                    Some("global") => exports.push((n.clone(), Target::Global(index_of(&names.globals, target, "variabile globale")?))),
                    _ => return Err(err(*dp, "si esportano func, memory o global")),
                }
            }
            Some("start") => start = v.get(1),
            Some("type") => {}
            Some(other) => return Err(err(*p, &format!("campo del modulo non supportato: {}", other))),
            None => return Err(err(*p, "campo del modulo vuoto")),
        }
    }
    // Indici delle funzioni: importate prima, poi definite, nell'ordine del testo.
    let n_imp = imports.len() as u32;
    let (mut ki, mut kd) = (0u32, 0u32);
    for (n, imported) in &func_names_defined {
        let idx = if *imported {
            ki += 1;
            ki - 1
        } else {
            kd += 1;
            n_imp + kd - 1
        };
        if let Some(n) = n {
            if names.funcs.insert(n.clone(), idx).is_some() {
                return Err(format!("funzione {} definita due volte", n));
            }
        }
    }
    // Export: (nome, tipo, indice).
    let mut export_list: Vec<(Vec<u8>, u8, u32)> = Vec::new();
    for (n, t) in &exports {
        export_list.push(match t {
            Target::LocalFunc(k) => (n.clone(), 0, n_imp + k),
            Target::FuncRef(s) => (n.clone(), 0, index_of(&names.funcs, s, "funzione")?),
            Target::Memory => {
                if memory.is_none() {
                    return Err(String::from("si esporta una memoria che non c'è"));
                }
                (n.clone(), 2, 0)
            }
            Target::Global(g) => (n.clone(), 3, *g),
        });
    }
    // Corpi delle funzioni.
    let mut codes: Vec<Vec<u8>> = Vec::new();
    for f in &funcs {
        let mut locals = BTreeMap::new();
        for (k, (n, _)) in f.params.iter().chain(f.locals.iter()).enumerate() {
            if let Some(n) = n {
                if locals.insert(n.clone(), k as u32).is_some() {
                    return Err(err(f.pos, &format!("variabile {} definita due volte", n)));
                }
            }
        }
        let mut b = Body { names: &names, locals, labels: Vec::new(), code: Vec::new() };
        b.seq(f.body)?;
        if !b.labels.is_empty() {
            return Err(err(f.pos, "blocco senza end alla fine della funzione"));
        }
        let mut c = Vec::new();
        // Variabili locali raggruppate per tipo consecutivo.
        let mut groups: Vec<(u32, ValType)> = Vec::new();
        for (_, t) in &f.locals {
            match groups.last_mut() {
                Some((n, lt)) if lt == t => *n += 1,
                _ => groups.push((1, *t)),
            }
        }
        uleb(&mut c, groups.len() as u64);
        for (n, t) in groups {
            uleb(&mut c, n as u64);
            c.push(t.code());
        }
        c.extend_from_slice(&b.code);
        c.push(0x0b);
        codes.push(c);
    }
    // Binario.
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let mut s = Vec::new();
    uleb(&mut s, types.len() as u64);
    for (p, r) in &types {
        s.push(0x60);
        uleb(&mut s, p.len() as u64);
        s.extend(p.iter().map(|t| t.code()));
        uleb(&mut s, r.len() as u64);
        s.extend(r.iter().map(|t| t.code()));
    }
    section(&mut out, 1, &s);
    if !imports.is_empty() {
        let mut s = Vec::new();
        uleb(&mut s, imports.len() as u64);
        for (m, n, t) in &imports {
            name(&mut s, m);
            name(&mut s, n);
            s.push(0x00);
            uleb(&mut s, *t as u64);
        }
        section(&mut out, 2, &s);
    }
    if !funcs.is_empty() {
        let mut s = Vec::new();
        uleb(&mut s, funcs.len() as u64);
        for f in &funcs {
            uleb(&mut s, f.ty as u64);
        }
        section(&mut out, 3, &s);
    }
    if let Some((min, max)) = memory {
        let mut s = vec![1];
        match max {
            Some(m) => {
                s.push(1);
                uleb(&mut s, min as u64);
                uleb(&mut s, m as u64);
            }
            None => {
                s.push(0);
                uleb(&mut s, min as u64);
            }
        }
        section(&mut out, 5, &s);
    }
    if !globals.is_empty() {
        let mut s = Vec::new();
        uleb(&mut s, globals.len() as u64);
        for (t, m, init) in &globals {
            s.push(t.code());
            s.push(*m as u8);
            s.extend_from_slice(init);
        }
        section(&mut out, 6, &s);
    }
    if !export_list.is_empty() {
        let mut s = Vec::new();
        uleb(&mut s, export_list.len() as u64);
        for (n, kind, idx) in &export_list {
            name(&mut s, n);
            s.push(*kind);
            uleb(&mut s, *idx as u64);
        }
        section(&mut out, 7, &s);
    }
    if let Some(st) = start {
        let mut s = Vec::new();
        uleb(&mut s, index_of(&names.funcs, st, "funzione")? as u64);
        section(&mut out, 8, &s);
    }
    if !codes.is_empty() {
        let mut s = Vec::new();
        uleb(&mut s, codes.len() as u64);
        for c in &codes {
            uleb(&mut s, c.len() as u64);
            s.extend_from_slice(c);
        }
        section(&mut out, 10, &s);
    }
    if !datas.is_empty() {
        if memory.is_none() {
            return Err(String::from("(data) senza una (memory)"));
        }
        let mut s = Vec::new();
        uleb(&mut s, datas.len() as u64);
        for (off, bytes) in &datas {
            s.push(0x00);
            s.extend_from_slice(off);
            name(&mut s, bytes);
        }
        section(&mut out, 11, &s);
    }
    Ok(out)
}
