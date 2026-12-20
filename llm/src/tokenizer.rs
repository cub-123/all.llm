//! Tokenizer BPE a livello di byte (GPT-2, Qwen2/3, Llama 3), dai metadati GGUF.
//!
//! La pre-tokenizzazione riproduce a mano l'espressione regolare usata da
//! Qwen2/Llama 3:
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//! con k = 1 per Qwen e k = 3 per Llama 3. Per Qwen4 (`pre = "qwen4"`, regola QWEN35 di
//! llama.cpp) i segni combinanti `\p{M}` contano come lettere e ogni pezzo si cerca prima
//! intero nel vocabolario (`ignore_merges`, come tiktoken).
//!
//! Per Muse-Glimmer (`pre = "inkling2"`, regola GPT4O di llama.cpp) le parole seguono
//! l'espressione di o200k, con maiuscole e minuscole:
//! `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|`
//! `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|`
//! `\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`; `ignore_merges`. Il BOS
//! (`<|begin_of_text|>`) si aggiunge, come fa llama.cpp con l'id del BOS del GGUF.

use crate::gguf::Gguf;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

pub struct Tokenizer {
    tokens: Vec<String>,
    kinds: Vec<i32>,
    vocab: BTreeMap<String, u32>,
    merges: BTreeMap<u64, u32>,
    /// Token speciali (controllo / definiti dall'utente), dal più lungo.
    specials: Vec<(String, u32)>,
    byte_enc: [char; 256],
    byte_dec: BTreeMap<char, u8>,
    max_digits: usize,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub eot: Option<u32>,
    pub add_bos: bool,
    pub pre: String,
    /// Qwen4: segni combinanti come lettere e pezzi interi prima delle merge.
    qwen4: bool,
    /// Parole stile o200k (Muse-Glimmer); pezzi interi prima delle merge.
    o200k: bool,
    /// Token di fine per Qwen4 (`<|im_end|>` e `<|endoftext|>`): gli altri token di
    /// controllo (`<think>`, `</think>`, ...) fanno parte del testo generato.
    stops: Vec<u32>,
}

const KIND_CONTROL: i32 = 3;
const KIND_USER: i32 = 4;

fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        table[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    table
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Segni combinanti (categoria Unicode M) più comuni; molti segni delle scritture indiane
/// sono già "alfabetici" per `char::is_alphabetic`.
fn is_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036f | 0x0483..=0x0489 | 0x0591..=0x05bd | 0x05bf | 0x05c1..=0x05c2 | 0x05c4..=0x05c5 | 0x05c7
        | 0x0610..=0x061a | 0x064b..=0x065f | 0x0670 | 0x06d6..=0x06dc | 0x06df..=0x06e4 | 0x06e7..=0x06e8
        | 0x06ea..=0x06ed | 0x0900..=0x0903 | 0x093a..=0x094f | 0x0951..=0x0957 | 0x0962..=0x0963
        | 0x0e31 | 0x0e34..=0x0e3a | 0x0e47..=0x0e4e | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20ff
        | 0x302a..=0x302f | 0x3099..=0x309a | 0xfe00..=0xfe0f | 0xfe20..=0xfe2f | 0xe0100..=0xe01ef)
}

/// Classi dei caratteri per la pre-tokenizzazione (con o senza i segni fra le lettere).
#[derive(Clone, Copy)]
struct Classes {
    marks: bool,
}

impl Classes {
    fn letter(self, c: char) -> bool {
        is_letter(c) || (self.marks && is_mark(c))
    }
    fn other(self, c: char) -> bool {
        !c.is_whitespace() && !self.letter(c) && !is_number(c)
    }
}

/// Lettere "maiuscole" e "minuscole" di o200k: [Lu Lt Lm Lo M] e [Ll Lm Lo M] (dalle proprietà
/// Uppercase/Lowercase di Unicode: le lettere né maiuscole né minuscole stanno in tutte e due).
fn o200k_upper(c: char) -> bool {
    (is_letter(c) && !c.is_lowercase()) || is_mark(c)
}
fn o200k_lower(c: char) -> bool {
    (is_letter(c) && !c.is_uppercase()) || is_mark(c)
}

/// Pre-tokenizzazione di o200k (GPT-4o, Llama 4, Muse-Glimmer): vedi l'espressione in cima.
pub fn pretokenize_o200k(text: &str) -> Vec<&str> {
    let letter = |c: char| is_letter(c) || is_mark(c);
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let off = |i: usize| if i < n { chars[i].0 } else { text.len() };
    // Parola da `i` (senza il carattere iniziale facoltativo): U*L+ (prima) o U+L*, poi la
    // contrazione; fine della parola o None.
    let word = |i: usize| -> Option<usize> {
        let run = |from: usize, f: &dyn Fn(char) -> bool| {
            let mut j = from;
            while j < n && f(chars[j].1) {
                j += 1;
            }
            j
        };
        let ku = run(i, &o200k_upper);
        // U*L+: il più lungo tratto di U seguito da almeno una L (all'indietro come una regex).
        let mut end = None;
        let mut k = ku;
        loop {
            if k < n && o200k_lower(chars[k].1) {
                end = Some(run(k, &o200k_lower));
                break;
            }
            if k == i {
                break;
            }
            k -= 1;
        }
        // U+L*
        if end.is_none() && ku > i {
            end = Some(run(ku, &o200k_lower));
        }
        let mut e = end?;
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if e < n && chars[e].1 == '\'' {
            let lower = |k: usize| chars.get(k).map(|x| x.1.to_ascii_lowercase());
            e = match (lower(e + 1), lower(e + 2)) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => e + 3,
                (Some('s'), _) | (Some('t'), _) | (Some('m'), _) | (Some('d'), _) => e + 2,
                _ => e,
            };
        }
        Some(e)
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let mut end = None;
        // 1-2) parole, con un eventuale carattere iniziale non lettera/cifra/a capo
        if letter(c) {
            end = word(i);
        } else if c != '\r' && c != '\n' && !is_number(c) && i + 1 < n && letter(chars[i + 1].1) {
            end = word(i + 1);
        }
        // 3) cifre (al massimo 3)
        if end.is_none() && is_number(c) {
            let mut j = i;
            while j < n && j - i < 3 && is_number(chars[j].1) {
                j += 1;
            }
            end = Some(j);
        }
        // 4) uno spazio facoltativo, punteggiatura, poi a capo e barre
        let other = |c: char| !c.is_whitespace() && !letter(c) && !is_number(c);
        if end.is_none() {
            let j0 = if c == ' ' { i + 1 } else { i };
            if j0 < n && other(chars[j0].1) {
                let mut j = j0;
                while j < n && other(chars[j].1) {
                    j += 1;
                }
                while j < n && matches!(chars[j].1, '\r' | '\n' | '/') {
                    j += 1;
                }
                end = Some(j);
            }
        }
        // 5-7) spazi
        if end.is_none() && c.is_whitespace() {
            let mut ws = i;
            while ws < n && chars[ws].1.is_whitespace() {
                ws += 1;
            }
            let last_nl = (i..ws).rev().find(|&k| chars[k].1 == '\r' || chars[k].1 == '\n');
            end = Some(if let Some(k) = last_nl {
                k + 1
            } else if ws == n || ws - i == 1 {
                ws
            } else {
                ws - 1
            });
        }
        let e = end.unwrap_or(i + 1).max(i + 1);
        out.push(&text[off(i)..off(e)]);
        i = e;
    }
    out
}

/// Spezza il testo in parti, secondo l'espressione regolare descritta sopra.
pub fn pretokenize(text: &str, max_digits: usize) -> Vec<&str> {
    pretokenize_with(text, max_digits, false)
}

/// Come `pretokenize`; con `marks` i segni combinanti contano come lettere (Qwen4).
pub fn pretokenize_with(text: &str, max_digits: usize, marks: bool) -> Vec<&str> {
    let cl = Classes { marks };
    let is_letter = |c: char| cl.letter(c);
    let is_other = |c: char| cl.other(c);
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars.get(i).map(|c| c.1);
    let off = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let mut end = None;
        // 1) contrazioni inglesi
        if c == '\'' {
            let lower = |k: usize| at(i + k).map(|x| x.to_ascii_lowercase());
            end = match (lower(1), lower(2)) {
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => Some(i + 3),
                (Some('s'), _) | (Some('t'), _) | (Some('m'), _) | (Some('d'), _) => Some(i + 2),
                _ => None,
            };
        }
        // 2) un eventuale carattere non lettera/cifra/a capo seguito da lettere
        if end.is_none() {
            let start = if is_letter(c) {
                Some(i)
            } else if c != '\r' && c != '\n' && !is_number(c) && at(i + 1).is_some_and(is_letter) {
                Some(i + 1)
            } else {
                None
            };
            if let Some(mut j) = start {
                while j < n && is_letter(chars[j].1) {
                    j += 1;
                }
                end = Some(j);
            }
        }
        // 3) cifre (al massimo `max_digits`)
        if end.is_none() && is_number(c) {
            let mut j = i;
            while j < n && j - i < max_digits && is_number(chars[j].1) {
                j += 1;
            }
            end = Some(j);
        }
        // 4) uno spazio facoltativo, punteggiatura, a capo finali
        if end.is_none() {
            let j0 = if c == ' ' { i + 1 } else { i };
            if at(j0).is_some_and(is_other) {
                let mut j = j0;
                while j < n && is_other(chars[j].1) {
                    j += 1;
                }
                while j < n && (chars[j].1 == '\r' || chars[j].1 == '\n') {
                    j += 1;
                }
                end = Some(j);
            }
        }
        // 5-7) spazi
        if end.is_none() && c.is_whitespace() {
            let mut ws = i;
            while ws < n && chars[ws].1.is_whitespace() {
                ws += 1;
            }
            let last_nl = (i..ws).rev().find(|&k| chars[k].1 == '\r' || chars[k].1 == '\n');
            end = Some(if let Some(k) = last_nl {
                k + 1
            } else if ws == n || ws - i == 1 {
                ws
            } else {
                ws - 1
            });
        }
        let e = end.unwrap_or(i + 1).max(i + 1);
        out.push(&text[off(i)..off(e)]);
        i = e;
    }
    out
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Self, String> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("");
        if model != "gpt2" {
            return Err(alloc::format!("tokenizer '{}' non ancora supportato (serve BPE gpt2)", model));
        }
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .ok_or("vocabolario mancante")?
            .iter()
            .map(|v| String::from(v.as_str().unwrap_or("")))
            .collect();
        let kinds: Vec<i32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1) as i32).collect())
            .unwrap_or_else(|| alloc::vec![1; tokens.len()]);
        let mut vocab = BTreeMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = BTreeMap::new();
        if let Some(arr) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (rank, m) in arr.iter().enumerate() {
                let Some((a, b)) = m.as_str().and_then(|s| s.split_once(' ')) else { continue };
                if let (Some(&ia), Some(&ib)) = (vocab.get(a), vocab.get(b)) {
                    merges.entry(((ia as u64) << 32) | ib as u64).or_insert(rank as u32);
                }
            }
        }
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| matches!(kinds.get(*i), Some(&KIND_CONTROL) | Some(&KIND_USER)) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let pre = String::from(g.get_str("tokenizer.ggml.pre").unwrap_or("default"));
        let max_digits = if pre.starts_with("qwen") { 1 } else { 3 };
        let id = |k: &str| g.get_u64(k).map(|v| v as u32);
        let qwen4 = pre == "qwen4" || pre == "qwen35";
        let o200k = matches!(pre.as_str(), "inkling2" | "gpt-4o" | "llama4");
        let stops = if qwen4 {
            [id("tokenizer.ggml.eos_token_id"), id("tokenizer.ggml.padding_token_id")].into_iter().flatten().collect()
        } else {
            Vec::new()
        };
        Ok(Tokenizer {
            qwen4,
            o200k,
            stops,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            eot: id("tokenizer.ggml.eot_token_id"),
            add_bos: g.get("tokenizer.ggml.add_bos_token").map(|v| matches!(v, crate::gguf::Value::Bool(true))).unwrap_or(false),
            tokens,
            kinds,
            vocab,
            merges,
            specials,
            byte_enc,
            byte_dec,
            max_digits,
            pre,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Token di fine: EOS, EOT o qualsiasi token di controllo (Qwen4: solo `<|im_end|>` e
    /// `<|endoftext|>`, perché `<think>`/`</think>` sono testo della risposta).
    /// Id di un token speciale dal suo testo.
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.specials.iter().find(|(s, _)| s == text).map(|(_, id)| *id)
    }

    pub fn is_end(&self, t: u32) -> bool {
        if self.qwen4 {
            return self.stops.contains(&t);
        }
        Some(t) == self.eos || Some(t) == self.eot || self.kinds.get(t as usize) == Some(&KIND_CONTROL)
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        let mut buf = [0u8; 4];
        // ignore_merges (Qwen4 e o200k, come tiktoken): il pezzo intero, se è nel vocabolario.
        if self.qwen4 || self.o200k {
            let whole: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&whole) {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<u32> = Vec::with_capacity(piece.len());
        for b in piece.bytes() {
            let s = self.byte_enc[b as usize].encode_utf8(&mut buf);
            match self.vocab.get(&*s) {
                Some(&id) => syms.push(id),
                None => return, // vocabolario incompleto: si salta
            }
        }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.merges.get(&(((syms[i] as u64) << 32) | syms[i + 1] as u64)) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let mut merged = self.tokens[syms[i] as usize].clone();
            merged.push_str(&self.tokens[syms[i + 1] as usize]);
            match self.vocab.get(&merged) {
                Some(&id) => {
                    syms[i] = id;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
        out.extend_from_slice(&syms);
    }

    /// Testo -> token. I token speciali scritti nel testo (es. `<|im_start|>`)
    /// vengono riconosciuti come tali.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            // Niente BOS doppio se il testo comincia già con il BOS (prompt di Llama 3 con
            // `<|begin_of_text|>`, come avverte llama.cpp).
            let starts = self.bos.and_then(|b| self.tokens.get(b as usize)).is_some_and(|t| !t.is_empty() && text.starts_with(t.as_str()));
            if let (Some(b), false) = (self.bos, starts) {
                out.push(b);
            }
        }
        let mut rest = text;
        while !rest.is_empty() {
            // Primo token speciale nel testo restante.
            let mut found: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if found.is_none_or(|(fp, fs, _)| p < fp || (p == fp && s.len() > fs.len())) {
                        found = Some((p, s.as_str(), *id));
                    }
                }
            }
            let (plain, special) = match found {
                Some((p, s, id)) => (&rest[..p], Some((s.len(), id, p))),
                None => (rest, None),
            };
            let pieces = if self.o200k { pretokenize_o200k(plain) } else { pretokenize_with(plain, self.max_digits, self.qwen4) };
            for piece in pieces {
                self.bpe(piece, &mut out);
            }
            match special {
                Some((len, id, p)) => {
                    out.push(id);
                    rest = &rest[p + len..];
                }
                None => break,
            }
        }
        out
    }

    /// Byte del testo di un token (i token speciali restano come sono).
    pub fn token_bytes(&self, t: u32) -> Vec<u8> {
        let Some(s) = self.tokens.get(t as usize) else { return Vec::new() };
        if matches!(self.kinds.get(t as usize), Some(&KIND_CONTROL) | Some(&KIND_USER)) {
            return s.as_bytes().to_vec();
        }
        s.chars().filter_map(|c| self.byte_dec.get(&c).copied()).collect()
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens.iter().flat_map(|&t| self.token_bytes(t)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Conversazione (ruolo, testo) nel formato del modello (per ora ChatML e Llama 3).
pub fn chat_prompt_messages(arch: &str, messages: &[(&str, &str)]) -> String {
    let mut p = String::new();
    if arch == "muse-glimmer" {
        return muse_glimmer_prompt(messages);
    }
    if arch.starts_with("llama") {
        p.push_str("<|begin_of_text|>");
        for (role, content) in messages {
            p.push_str("<|start_header_id|>");
            p.push_str(role);
            p.push_str("<|end_header_id|>\n\n");
            p.push_str(content);
            p.push_str("<|eot_id|>");
        }
        p.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        if arch == "qwen4exp" {
            // Qwen4: il primo blocco system dice il livello di ragionamento (qui spento).
            p.push_str("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
        }
        for (role, content) in messages {
            p.push_str("<|im_start|>");
            p.push_str(role);
            p.push('\n');
            p.push_str(content);
            p.push_str("<|im_end|>\n");
        }
        p.push_str("<|im_start|>assistant\n");
        if arch == "qwen3" {
            // Risposta diretta, senza la fase di "ragionamento".
            p.push_str("<think>\n\n</think>\n\n");
        } else if arch == "qwen4exp" {
            p.push_str("<think></think>");
        }
    }
    p
}

/// Muse-Glimmer (modello di conversazione del GGUF, senza strumenti): messaggio di sistema
/// con le istruzioni del primo messaggio system, livello di ragionamento 8 ("low") e i
/// destinatari; turni `<|start|>ruolo<|message|>…<|eot|>`; risposta aperta già verso
/// l'utente (`to=user`), senza la fase di ragionamento privato (`to=self`).
fn muse_glimmer_prompt(messages: &[(&str, &str)]) -> String {
    let mut parts: Vec<String> = alloc::vec![
        String::from("You are an open source large language model trained by Meta Superintelligence Labs"),
        String::from("Knowledge cutoff: 2026-02-28."),
    ];
    let (instructions, rest) = match messages.first() {
        Some((r, c)) if *r == "system" || *r == "developer" => (Some(c.replace("Reasoning effort", "Reasoning strength").replace("reasoning effort", "reasoning strength")), &messages[1..]),
        _ => (None, messages),
    };
    let has_strength = instructions.as_ref().is_some_and(|i| i.to_lowercase().contains("reasoning strength:"));
    if let Some(i) = instructions {
        parts.push(i);
    }
    if !has_strength {
        parts.push(String::from("Reasoning strength: 8."));
    }
    parts.push(String::from(
        "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".",
    ));
    let mut p = String::from("<|start|>system<|message|>");
    p.push_str(&parts.join("\n\n"));
    p.push_str("<|eot|>");
    for (role, content) in rest {
        match *role {
            "assistant" => p.push_str("<|start|>assistant to=user<|message|>"),
            "system" | "developer" => {
                p.push_str("<|start|>");
                p.push_str(role);
                p.push_str("<|message|>");
            }
            _ => p.push_str("<|start|>user<|message|>"),
        }
        p.push_str(content);
        p.push_str("<|eot|>");
    }
    p.push_str("<|start|>assistant to=user<|message|>");
    p
}

/// Prompt di chat nel formato del modello (per ora ChatML e Llama 3).
pub fn chat_prompt(arch: &str, system: Option<&str>, user: &str) -> String {
    if arch == "muse-glimmer" {
        let mut m: Vec<(&str, &str)> = Vec::new();
        if let Some(s) = system {
            m.push(("system", s));
        }
        m.push(("user", user));
        return muse_glimmer_prompt(&m);
    }
    let mut p = String::new();
    if arch.starts_with("llama") {
        p.push_str("<|begin_of_text|>");
        if let Some(s) = system {
            p.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
            p.push_str(s);
            p.push_str("<|eot_id|>");
        }
        p.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
        p.push_str(user);
        p.push_str("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        if arch == "qwen4exp" {
            p.push_str("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
        }
        if let Some(s) = system {
            p.push_str("<|im_start|>system\n");
            p.push_str(s);
            p.push_str("<|im_end|>\n");
        }
        p.push_str("<|im_start|>user\n");
        p.push_str(user);
        p.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if arch == "qwen3" {
            // Risposta diretta, senza la fase di "ragionamento".
            p.push_str("<think>\n\n</think>\n\n");
        } else if arch == "qwen4exp" {
            p.push_str("<think></think>");
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::pretokenize;

    #[test]
    fn pretokenize_like_qwen() {
        assert_eq!(pretokenize("Hello world", 1), ["Hello", " world"]);
        assert_eq!(pretokenize("I'm 123 ok!", 1), ["I", "'m", " ", "1", "2", "3", " ok", "!"]);
        assert_eq!(pretokenize("a  b", 1), ["a", " ", " b"]);
        assert_eq!(pretokenize("x\n\ny", 1), ["x", "\n\n", "y"]);
        assert_eq!(pretokenize("2024", 3), ["202", "4"]);
        assert_eq!(pretokenize("Ciao, città!", 1), ["Ciao", ",", " città", "!"]);
    }
}
