//! Motore di inferenza sulla GPU AMD (Polaris, gfx803).
//!
//! I pesi Q8_0 vengono riordinati dalla CPU (valori int8 allineati, scale in
//! f32) e copiati nella VRAM dalla GPU stessa attraverso l'apertura AGP. Il
//! passo del transformer per un token è una sequenza di programmi OpenCL
//! (`gpu/inferenza.cl`) scritta una volta sola in un "indirect buffer" nella
//! VRAM, con una barriera fra un programma e l'altro: per ogni token la CPU
//! scrive solo posizione e numero del token, poi lancia l'indirect buffer. I
//! logit arrivano direttamente nella RAM di sistema.
//!
//! La domanda va a blocchi di `NB` token con un secondo indirect buffer: prodotti che
//! leggono i pesi una volta per blocco (`matmul_*_b`) e attenzione per testa KV e token
//! (`attn_b_gN`).

use super::*;
use allm_llm::gguf::GgmlType;
use allm_llm::model::{Model, Rope};
use allm_llm::quant::Tensor;

// Zona di controllo nella finestra BAR0 (la CPU la scrive direttamente).
const CTL_PROG: u64 = 240 << 20;
const CTL_IB: u64 = 241 << 20;
const CTL_IB_MAX: u64 = 1 << 20;
/// Indirect buffer e argomenti della domanda a blocchi.
const CTL_IB_B: u64 = 242 << 20;
const CTL_ARGS: u64 = 243 << 20;
const CTL_ARGS_MAX: u64 = 1 << 20;
const CTL_ARGS_B: u64 = 244 << 20;
const CTL_PARAMS: u64 = 245 << 20;
/// Parametri del blocco: posizione del primo token, numero di token, indice dell'ultimo, 0,
/// poi i token.
const CTL_PARAMS_B: u64 = (245 << 20) + 4096;
/// Token per blocco della domanda a blocchi (multiplo di TT = 32 dei prodotti a blocchi).
pub const NB: usize = 32;
const TT: usize = 32;
/// Pesi, cache KV e buffer: dalla fine delle zone di misura del driver.
pub const VRAM_BASE: u64 = 768 << 20;
/// Buffer di appoggio nella RAM di sistema per le copie verso la VRAM.
const STAGING: u64 = 64 << 20;
const ARG_SLOT: usize = 128;
static LAST_TICK: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Matrice nella VRAM (offset nella VRAM).
#[derive(Clone, Copy)]
struct Q8 {
    kind: Kind,
    qs: u64,
    sc: u64,
    rows: u32,
    cols: u32,
    /// Passo delle righe in blocchi da 16 byte (righe allungate di `row_pad`).
    rs: u32,
    /// Passo delle righe delle scale di Q8_0 in float.
    ss: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Q8_0 riordinata: int8 riga dopo riga (qs), scale in f32 (sc).
    Q8,
    /// Q4_K nel formato GGUF (blocchi da 144 byte).
    Q4K,
    /// Q6_K con blocchi allargati a 224 byte.
    Q6K,
    /// F16 nel formato GGUF (righe di half).
    F16,
}

/// Byte in più per riga dei pesi e delle scale (Q8_0). Con un passo potenza di due (Q8_0 e F16
/// da 4096 colonne: 4096 e 8192 byte) o vicino (Q6_K: 3584) le righe lette insieme dai thread
/// vicini finiscono su pochi canali della memoria: passo `matmul-b` sulla RX 580, prodotti a
/// blocchi F16 1,16 → 2,52 TFLOPS con 16 byte, Q6_K 1,78 → 2,22 con 64, Q8_0 1,88 → 2,08 con
/// 64; Q4_K (2304 byte) invariato.
fn row_pad(ty: GgmlType) -> (usize, usize) {
    match ty {
        GgmlType::Q8_0 => (64, 16),
        GgmlType::Q6K => (64, 0),
        GgmlType::F16 => (16, 0),
        _ => (0, 0),
    }
}

/// Byte nella VRAM di una matrice del modello (per decidere il contesto).
fn vram_size(t: &Tensor) -> u64 {
    let n = (t.rows * t.cols) as u64;
    let (pad, spad) = row_pad(t.ty);
    let extra = t.rows as u64 * (pad + spad) as u64;
    match t.ty {
        GgmlType::Q8_0 => n + n / 8 + extra,
        GgmlType::Q4K => n / 256 * 144,
        GgmlType::Q6K => n / 256 * 224 + extra,
        GgmlType::F16 if t.cols % 8 == 0 => n * 2 + extra,
        // Gli altri formati che la CPU conosce vanno nella VRAM come copia in Q8_0
        // (`Uploader::matrix`).
        ty if via_q8(ty) && t.cols % 32 == 0 => {
            let (p, s) = row_pad(GgmlType::Q8_0);
            n + n / 8 + t.rows as u64 * (p + s) as u64
        }
        _ => 0,
    }
}

/// Formati senza programmi sulla GPU AMD che si caricano come copia in Q8_0 (Q5_K, che i file
/// Q4_K_M usano per attn_v in metà degli strati, Q2_K, Q3_K, IQ4_XS, ...).
fn via_q8(ty: GgmlType) -> bool {
    !matches!(ty, GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q6K | GgmlType::F16 | GgmlType::F32 | GgmlType::BF16) && allm_llm::quant::supported(ty)
}

pub struct GpuModel {
    /// Strati di ogni scheda, nell'ordine del calcolo.
    parts: Vec<Part>,
    logits: u64,
    /// Stato residuo nella RAM di sistema: scritto dalla CPU quando calcola i primi
    /// strati, o da una scheda per la successiva.
    sys_x: u64,
    n_embd: usize,
    n_vocab: usize,
    pub ctx: usize,
    /// Strati da `first_layer` in poi sulla GPU; prima (e l'embedding, se `cpu_embed`) sulla CPU.
    pub first_layer: usize,
    pub n_layer: usize,
    pub cpu_embed: bool,
    pub vram_bytes: u64,
    pub upload_ms: u64,
    pub dispatches: usize,
    /// Domanda a blocchi: stati residui dei token del blocco nella RAM di sistema (0 se il
    /// modello non la permette: il motivo è in `batch_note`).
    sys_xb: u64,
    pub batch_note: String,
}

/// Blocco della domanda avviato e non ancora aspettato: le parti (scheda, indirect buffer,
/// parole), la parte in corso (scheda, coda) e la prossima da avviare. Globale perché lo usa
/// anche il gancio della CPU principale (`relay_hook`); c'è un solo modello AMD alla volta.
struct Relay {
    parts: Vec<(usize, u64, u32)>,
    running: Option<(usize, RingStarted)>,
    next: usize,
    /// Errore del gancio (la parte in corso resta da aspettare in `batch_x_finish`).
    failed: Option<String>,
}

static RELAY: spin::Mutex<Option<Relay>> = spin::Mutex::new(None);

/// Staffetta (passi `staffetta-0/1`): nei modelli divisi con la CPU, mentre la CPU calcola il
/// blocco dopo, la CPU principale fra un passo parallelo e l'altro avvia ogni scheda appena la
/// precedente ha finito, così anche le schede dopo la prima lavorano insieme alla CPU. Gli
/// anelli delle schede restano quelli di sempre. (Provata e scartata il 01/01/2027 la catena
/// sulla GPU, con la scheda dopo che aspetta con WAIT_REG_MEM un segnale nella RAM: con la
/// memoria NC l'attesa legge la parola una volta nella L2 e non vede più le scritture, in UC
/// con l'apertura APE1 funziona, ma dopo decine di blocchi la scheda prima si è fermata a
/// metà dei suoi ultimi comandi e una volta il PC si è bloccato del tutto.)
pub static RELAY_ON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Gancio della CPU principale (`smp::IDLE_HOOK`): se la parte in corso ha finito avvia la
/// seguente. Una lettura della VRAM quando non c'è niente da fare.
fn relay_hook() {
    let Some(mut g) = RELAY.try_lock() else { return };
    let Some(r) = g.as_mut() else { return };
    while r.failed.is_none() && r.next < r.parts.len() {
        let Some((card, _)) = r.running.as_ref() else { return };
        match target_of(*card) {
            Ok(t) if ring_poll(&t) => r.running = None,
            Ok(_) => return,
            Err(e) => {
                r.failed = Some(e);
                return;
            }
        }
        let (card, ib, len) = r.parts[r.next];
        r.next += 1;
        let saved = *SH_MEM.lock();
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        let s = target_of(card).and_then(|t| ring_start(&t, &ib_body(ib, len)));
        *SH_MEM.lock() = saved;
        match s {
            Ok(s) => r.running = Some((card, s)),
            Err(e) => r.failed = Some(e),
        }
    }
}

/// Anello con un solo indirect buffer.
fn ib_body(ib: u64, len: u32) -> [u32; 4] {
    [pkt3(PKT3_INDIRECT_BUFFER, 2), ib as u32 & !3, (ib >> 32) as u32 & 0xffff, (1 << 23) | len]
}

/// VRAM occupata dal modello caricato su ogni scheda (pesi, cache KV, buffer).
pub static MODEL_VRAM: [core::sync::atomic::AtomicU64; MAX_CARDS] = [const { core::sync::atomic::AtomicU64::new(0) }; MAX_CARDS];

impl Drop for GpuModel {
    fn drop(&mut self) {
        // Un blocco lasciato a metà (errore prima di `batch_x_finish`) non deve bloccare il
        // modello dopo: le code le ripulisce il prossimo `ring_start`.
        crate::arch::smp::IDLE_HOOK.store(0, core::sync::atomic::Ordering::Release);
        *RELAY.lock() = None;
        for v in &MODEL_VRAM {
            v.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        crate::phys::free(self.logits, (self.n_vocab as u64 * 4).div_ceil(4096) * 4096);
        crate::phys::free(self.sys_x, (self.n_embd as u64 * 4).div_ceil(4096) * 4096);
        if self.sys_xb != 0 {
            crate::phys::free(self.sys_xb, (NB as u64 * self.n_embd as u64 * 4).div_ceil(4096) * 4096);
        }
    }
}

/// Argomenti di un programma con l'allineamento di OpenCL (puntatori a 8 byte).
struct Args(Vec<u8>);

impl Args {
    fn new() -> Args {
        Args(Vec::new())
    }
    fn ptr(mut self, v: u64) -> Args {
        while self.0.len() % 8 != 0 {
            self.0.push(0);
        }
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u(mut self, v: u32) -> Args {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f(mut self, v: f32) -> Args {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// Costruzione dell'indirect buffer: un lancio per programma, poi la barriera.
struct Builder {
    fb: u64,
    /// Zona degli argomenti (CTL_ARGS o CTL_ARGS_B).
    args_at: u64,
    ib: Vec<u32>,
    args: Vec<u8>,
    calls: usize,
    /// Thread per gruppo impostati nel COMPUTE_NUM_THREAD_X.
    threads: u32,
}

impl Builder {
    fn new(fb: u64, args_at: u64) -> Builder {
        let mut b = Builder { fb, args_at, ib: Vec::new(), args: Vec::new(), calls: 0, threads: 256 };
        let mut set_sh = |reg: u32, vals: &[u32]| {
            b.ib.push(pkt3(PKT3_SET_SH_REG, vals.len() as u32));
            b.ib.push(reg - SH_REG_START);
            b.ib.extend_from_slice(vals);
        };
        set_sh(COMPUTE_START_X, &[0, 0, 0]);
        set_sh(COMPUTE_NUM_THREAD_X, &[256, 1, 1]);
        set_sh(COMPUTE_RESOURCE_LIMITS, &[0]);
        set_sh(COMPUTE_STATIC_THREAD_MGMT_SE0, &[0xffff_ffff, 0xffff_ffff]);
        set_sh(COMPUTE_TMPRING_SIZE, &[0]);
        set_sh(COMPUTE_STATIC_THREAD_MGMT_SE2, &[0xffff_ffff, 0xffff_ffff]);
        b
    }

    /// Scrive codice, argomenti e indirect buffer nella zona di controllo della scheda.
    fn write(&self, t: &Target, ib_at: u64) -> Result<(), String> {
        if self.ib.len() as u64 * 4 > CTL_IB_MAX || self.args.len() as u64 > CTL_ARGS_MAX {
            return Err(String::from("troppi lanci per la zona di controllo"));
        }
        vram_write(t, self.args_at, &self.args);
        let ib_bytes: Vec<u8> = self.ib.iter().flat_map(|w| w.to_le_bytes()).collect();
        vram_write(t, ib_at, &ib_bytes);
        Ok(())
    }

    fn call(&mut self, name: &str, args: Args, groups: u32) -> Result<(), String> {
        self.call_t(name, args, groups, 256)
    }

    /// Lancio con `threads` thread per gruppo (quelli di reqd_work_group_size del programma).
    fn call_t(&mut self, name: &str, args: Args, groups: u32, threads: u32) -> Result<(), String> {
        let k = cl_kernel(name)?;
        if args.0.len() as u32 != k.kernarg_size {
            return Err(format!("{}: {} byte di argomenti invece di {}", name, args.0.len(), k.kernarg_size));
        }
        let karg = self.fb + self.args_at + self.args.len() as u64;
        let mut a = args.0;
        a.resize(ARG_SLOT, 0);
        self.args.extend_from_slice(&a);
        let user = user_sgprs(&k, karg, name)?;
        let pgm = self.fb + CTL_PROG + k.entry;
        let rsrc2 = (k.rsrc2 & !(0x1ff << 15)) | (k.lds.div_ceil(512) << 15);
        let ib = &mut self.ib;
        let mut set_sh = |reg: u32, vals: &[u32]| {
            ib.push(pkt3(PKT3_SET_SH_REG, vals.len() as u32));
            ib.push(reg - SH_REG_START);
            ib.extend_from_slice(vals);
        };
        if threads != self.threads {
            set_sh(COMPUTE_NUM_THREAD_X, &[threads, 1, 1]);
        }
        set_sh(COMPUTE_PGM_LO, &[(pgm >> 8) as u32, (pgm >> 40) as u32]);
        set_sh(COMPUTE_PGM_RSRC1, &[k.rsrc1, rsrc2]);
        set_sh(COMPUTE_USER_DATA_0, &user);
        self.ib.extend_from_slice(&[pkt3(PKT3_DISPATCH_DIRECT, 3), groups.max(1), 1, 1, 1]);
        // Barriera: il CP aspetta la fine del lancio (CS_PARTIAL_FLUSH), poi vengono
        // invalidate la cache L1 dei CU e la cache scalare (K$): i dati nuovi sono
        // nella L2, comune a tutti. Senza la K$ un programma che legge con istruzioni
        // scalari (indirizzo uguale per tutto il gruppo) vede i dati del lancio precedente.
        self.ib.extend_from_slice(&[pkt3(PKT3_EVENT_WRITE, 0), 7 | (4 << 8)]);
        self.ib.extend_from_slice(&[pkt3(PKT3_ACQUIRE_MEM, 5), (1 << 22) | (1 << 27), 0xffff_ffff, 0xff, 0, 0, 0x0a]);
        self.threads = threads;
        self.calls += 1;
        Ok(())
    }
}

const PKT3_EVENT_WRITE: u32 = 0x46;
const PKT3_INDIRECT_BUFFER: u32 = 0x3f;

/// Registri utente secondo il descrittore (ABI HSA): segmento privato, argomenti.
fn user_sgprs(k: &ClKernel, kernarg: u64, name: &str) -> Result<Vec<u32>, String> {
    let mut user = Vec::new();
    for (bit, n) in [(0, 4), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 1)] {
        if k.props & (1 << bit) != 0 {
            if bit == 3 {
                user.extend_from_slice(&[kernarg as u32, (kernarg >> 32) as u32]);
            } else if bit == 1 || bit == 6 {
                return Err(format!("{}: registri utente non gestiti ({:#x})", name, k.props));
            } else {
                user.extend(core::iter::repeat_n(0, n));
            }
        }
    }
    if user.len() as u32 != (k.rsrc2 >> 1) & 0x1f {
        return Err(format!("{}: {} registri utente invece di {}", name, user.len(), (k.rsrc2 >> 1) & 0x1f));
    }
    Ok(user)
}

/// Copie dalla RAM di sistema alla VRAM fatte dalla GPU (programma "copia").
struct Uploader<'a> {
    t: &'a Target,
    staging: u64,
    bytes: u64,
}

impl Uploader<'_> {
    fn stage(&self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.staging as *mut u8, STAGING as usize) }
    }
    /// Copia i primi `len` byte del buffer di appoggio all'offset `dst` della VRAM.
    fn flush(&mut self, dst: u64, len: usize) -> Result<(), String> {
        let len16 = len.div_ceil(16);
        crate::arch::cpu::wbinvd();
        let args = Args::new().ptr(self.staging).ptr(self.t.fb_base + dst).u(len16 as u32);
        cl_dispatch(self.t, "copia", &args.0, (len16 as u32).div_ceil(256))?;
        self.bytes += len as u64;
        Ok(())
    }
    fn bytes(&mut self, dst: u64, data: &[u8]) -> Result<(), String> {
        for (i, ch) in data.chunks(STAGING as usize).enumerate() {
            self.stage()[..ch.len()].copy_from_slice(ch);
            self.flush(dst + (i as u64) * STAGING, ch.len())?;
        }
        Ok(())
    }
    fn floats(&mut self, dst: u64, v: &[f32]) -> Result<(), String> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(dst, &b)
    }
    /// Una matrice del modello nella VRAM, nel formato adatto alla GPU.
    fn matrix(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        match t.ty {
            GgmlType::Q8_0 => self.q8(alloc, t),
            GgmlType::Q4K => self.raw(alloc, t, Kind::Q4K),
            GgmlType::F16 if t.cols % 8 == 0 => self.f16(alloc, t),
            GgmlType::Q6K => self.q6k(alloc, t),
            ty if via_q8(ty) && t.cols % 32 == 0 => {
                let copy = t.to_q8_0();
                self.q8(alloc, &Tensor { ty: GgmlType::Q8_0, rows: t.rows, cols: t.cols, data: &copy })
            }
            other => Err(format!("formato {:?} non ancora supportato sulla GPU (Q8_0, Q4_K, Q6_K, F16)", other)),
        }
    }

    /// Q4_K (blocchi da 144 byte): già allineati a 16, la GPU li copia direttamente dal file
    /// nella RAM, senza appoggio.
    fn raw(&mut self, alloc: &mut Alloc, t: &Tensor, kind: Kind) -> Result<Q8, String> {
        let len = t.data.len() as u64;
        let at = alloc.take(len + 256)?;
        let src = t.data.as_ptr() as u64;
        if src % 16 != 0 || src + len > AGP_END {
            self.bytes(at, t.data)?;
        } else {
            crate::arch::cpu::wbinvd();
            let len16 = len / 16;
            let mut done = 0u64;
            // Lanci da al massimo 256 MiB (numero di gruppi contenuto).
            while done < len16 {
                let n = (len16 - done).min(16 << 20);
                let args = Args::new().ptr(src + done * 16).ptr(self.t.fb_base + at + done * 16).u(n as u32);
                cl_dispatch(self.t, "copia", &args.0, (n as u32).div_ceil(256))?;
                done += n;
            }
            self.bytes += len;
        }
        let rs = (len / t.rows as u64 / 16) as u32;
        Ok(Q8 { kind, qs: at, sc: 0, rows: t.rows as u32, cols: t.cols as u32, rs, ss: 0 })
    }

    /// F16: righe di half allungate di `row_pad` byte, attraverso il buffer di appoggio.
    fn f16(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        let row = t.cols * 2;
        let stride = row + row_pad(GgmlType::F16).0;
        let at = alloc.take((t.rows * stride) as u64 + 256)?;
        let per = (STAGING as usize / stride).max(1);
        let mut r0 = 0;
        while r0 < t.rows {
            let n = per.min(t.rows - r0);
            {
                let st = self.stage();
                for i in 0..n {
                    st[i * stride..i * stride + row].copy_from_slice(&t.data[(r0 + i) * row..(r0 + i + 1) * row]);
                    st[i * stride + row..(i + 1) * stride].fill(0);
                }
            }
            self.flush(at + (r0 * stride) as u64, n * stride)?;
            r0 += n;
        }
        Ok(Q8 { kind: Kind::F16, qs: at, sc: 0, rows: t.rows as u32, cols: t.cols as u32, rs: (stride / 16) as u32, ss: 0 })
    }

    /// Q6_K: blocchi da 210 byte allargati a 224 (letture allineate a 16), righe allungate di
    /// `row_pad` byte.
    fn q6k(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        let nb = t.cols / 256;
        let row = nb * 224;
        let stride = row + row_pad(GgmlType::Q6K).0;
        let at = alloc.take((t.rows * stride) as u64 + 256)?;
        let per = (STAGING as usize / stride).max(1);
        let mut r0 = 0;
        while r0 < t.rows {
            let n = per.min(t.rows - r0);
            {
                let st = self.stage();
                for i in 0..n {
                    let dst = &mut st[i * stride..(i + 1) * stride];
                    dst.fill(0);
                    for b in 0..nb {
                        let src = ((r0 + i) * nb + b) * 210;
                        dst[b * 224..b * 224 + 210].copy_from_slice(&t.data[src..src + 210]);
                    }
                }
            }
            self.flush(at + (r0 * stride) as u64, n * stride)?;
            r0 += n;
        }
        Ok(Q8 { kind: Kind::Q6K, qs: at, sc: 0, rows: t.rows as u32, cols: t.cols as u32, rs: (stride / 16) as u32, ss: 0 })
    }

    /// Q8_0 dal formato GGUF (blocchi da 34 byte) al formato riordinato, righe dei valori e
    /// delle scale allungate di `row_pad` byte.
    fn q8(&mut self, alloc: &mut Alloc, t: &Tensor) -> Result<Q8, String> {
        let (rows, cols) = (t.rows, t.cols);
        let nb = cols / 32;
        let (pad, spad) = row_pad(GgmlType::Q8_0);
        let (qstride, sstride) = (cols + pad, nb * 4 + spad);
        let qs = alloc.take((rows * qstride) as u64 + 256)?;
        let sc = alloc.take((rows * sstride) as u64 + 256)?;
        let row_bytes = nb * 34;
        let chunk = (STAGING as usize / qstride).max(1);
        let mut r0 = 0;
        while r0 < rows {
            let n = chunk.min(rows - r0);
            {
                let st = self.stage();
                for i in 0..n {
                    let dst = &mut st[i * qstride..(i + 1) * qstride];
                    dst[cols..].fill(0);
                    let src = &t.data[(r0 + i) * row_bytes..(r0 + i + 1) * row_bytes];
                    for (j, blk) in src.chunks(34).enumerate() {
                        dst[j * 32..j * 32 + 32].copy_from_slice(&blk[2..34]);
                    }
                }
            }
            self.flush(qs + (r0 * qstride) as u64, n * qstride)?;
            {
                let st = self.stage();
                for i in 0..n {
                    let dst = &mut st[i * sstride..(i + 1) * sstride];
                    dst[nb * 4..].fill(0);
                    let src = &t.data[(r0 + i) * row_bytes..(r0 + i + 1) * row_bytes];
                    for (j, blk) in src.chunks(34).enumerate() {
                        let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        dst[j * 4..j * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    }
                }
            }
            self.flush(sc + (r0 * sstride) as u64, n * sstride)?;
            r0 += n;
        }
        Ok(Q8 { kind: Kind::Q8, qs, sc, rows: rows as u32, cols: cols as u32, rs: (qstride / 16) as u32, ss: (sstride / 4) as u32 })
    }
}

struct Alloc {
    next: u64,
    end: u64,
}

impl Alloc {
    fn take(&mut self, len: u64) -> Result<u64, String> {
        let at = self.next.div_ceil(256) * 256;
        if at + len > self.end {
            return Err(format!("VRAM insufficiente: servono altri {} MiB", (at + len - self.end) >> 20));
        }
        self.next = at + len;
        Ok(at)
    }
}

/// Limite di strati sulla GPU per le prove (0 = automatico), dal passo "strati-N".
pub static MAX_LAYERS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// Primo strato che le schede possono prendere (0 = nessun limite): la parte di un modello
/// diviso fra i PC del cluster comincia al confine scelto (`ai::parte`).
pub static MIN_FIRST: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Byte nella VRAM di uno strato (matrici e vettori), `None` se un formato non è supportato.
fn layer_size(l: &allm_llm::model::Layer) -> Option<u64> {
    let mut n = 0;
    for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
        let s = vram_size(w);
        if s == 0 {
            return None;
        }
        n += s + 512;
    }
    let bias: usize = [&l.q_bias, &l.k_bias, &l.v_bias].iter().map(|b| b.as_ref().map_or(0, |v| v.len() + 16)).sum();
    Some(n + ((l.attn_norm.len() + l.ffn_norm.len() + bias) as u64 + 512) * 4 + 1024)
}

/// Attenzione di un token per testa KV (`attn_gqa_gN` + `attn_combine_s`: K e V letti una volta
/// per le teste di Q della testa KV) invece che per testa di Q (`attn_part`); passi "gqa-0/1".
pub static GQA: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// Posti (gruppi) per testa KV di attn_gqa: ogni posto fa i pezzi da 256 posizioni s, s + posti,
/// ... (passo "gqa-posti-N").
pub const GQA_SLOTS_DEFAULT: u32 = 32;
pub static GQA_SLOTS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(GQA_SLOTS_DEFAULT);

/// Limite di schede per l'inferenza nelle prove (0 = tutte quelle pronte), dal passo "schede-N".
pub static MAX_GPUS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Strati di una scheda: da `first` a `last` escluso.
struct Part {
    card: usize,
    ib_dwords: u32,
    /// Indirect buffer della domanda a blocchi: lunghezza intera e senza l'uscita (blocchi
    /// che non chiedono i logit); 0 se non c'è.
    ib_b: u32,
    ib_b_nolog: u32,
    first: usize,
    last: usize,
}

/// Dove va lo stato alla fine della parte di una scheda.
#[derive(Clone, Copy)]
enum Out {
    /// Ultima scheda: norma finale e logit nella RAM di sistema.
    Logits(u64),
    /// Stato residuo nella RAM di sistema, per la scheda successiva.
    State(u64),
}

/// Divisione del modello: posizioni della cache KV, embedding sulla CPU e strati per scheda.
struct Plan {
    ctx: usize,
    cpu_embed: bool,
    /// (scheda, primo strato, ultimo strato escluso), nell'ordine del calcolo.
    parts: Vec<(usize, usize, usize)>,
}

/// Strati assegnati a ritroso: l'ultima scheda prende l'uscita e gli ultimi strati,
/// le precedenti gli strati prima. Con `embed` la prima scheda tiene anche
/// l'embedding e la divisione riesce solo se tutti gli strati entrano.
#[allow(clippy::too_many_arguments)]
fn assign(
    cards: &[(usize, u64)],
    layers: &[Option<u64>],
    ctx: u64,
    kv_dim: u64,
    head_dim: u64,
    out_w: u64,
    embed: Option<u64>,
    max_layers: usize,
    ws: u64,
) -> Option<(usize, Vec<(usize, usize, usize)>)> {
    let n = layers.len();
    let mut idx = n;
    let mut parts = Vec::new();
    for (ci, &(card, avail)) in cards.iter().enumerate().rev() {
        // Tabella RoPE, buffer della domanda a blocchi (`ws`) e margine.
        let mut budget = avail.saturating_sub(ctx * head_dim * 4 + ws + (1 << 20));
        if ci + 1 == cards.len() {
            budget = budget.checked_sub(out_w + 4096)?;
        }
        if ci == 0 {
            if let Some(e) = embed {
                budget = budget.checked_sub(e)?;
            }
        }
        let hi = idx;
        while idx > 0 && n - idx < max_layers {
            let Some(w) = layers[idx - 1] else { break };
            let need = w + ctx * kv_dim * 4;
            if need > budget {
                break;
            }
            budget -= need;
            idx -= 1;
        }
        // Una scheda senza strati serve solo se ha l'uscita (o l'embedding all'inizio).
        if idx < hi || ci + 1 == cards.len() || (ci == 0 && embed.is_some()) {
            parts.push((card, idx, hi));
        }
        if layers.get(idx.wrapping_sub(1)).is_some_and(|l| l.is_none()) {
            break;
        }
    }
    parts.reverse();
    if embed.is_some() && idx > 0 {
        return None;
    }
    Some((idx, parts))
}

/// Il modello permette la domanda a blocchi sulla GPU AMD? Altrimenti il motivo.
fn block_check(m: &Model) -> Result<(), String> {
    let c = &m.cfg;
    if c.n_head_kv == 0 || c.n_head % c.n_head_kv != 0 || c.n_head / c.n_head_kv > 8 {
        return Err(format!("{} teste di Q per testa KV: la domanda a blocchi ne gestisce al massimo 8", c.n_head / c.n_head_kv.max(1)));
    }
    if c.head_dim != 128 {
        return Err(format!("teste da {} valori: l'attenzione a blocchi è per teste da 128", c.head_dim));
    }
    if m.tok_embd.ty == GgmlType::F16 {
        return Err(String::from("embedding F16"));
    }
    Ok(())
}

/// Byte nella VRAM dei buffer della domanda a blocchi (una riga per token), 0 se non c'è.
fn block_ws(m: &Model) -> u64 {
    if block_check(m).is_err() {
        return 0;
    }
    let c = &m.cfg;
    let q_dim = c.n_head * c.head_dim;
    let kv_dim = c.n_head_kv * c.head_dim;
    let row = 2 * c.n_embd + c.n_embd.max(q_dim) + 3 * q_dim + 2 * kv_dim + 2 * c.n_ff;
    (NB * row * 4 + 10 * 256) as u64
}

fn plan(m: &Model, ctx: usize, exact: bool, cards: &[(usize, u64)]) -> Result<Plan, String> {
    let c = &m.cfg;
    let ws = block_ws(m);
    let n = c.n_layer;
    let tied = m.tied;
    let out_w = vram_size(&m.output);
    if out_w == 0 {
        return Err(format!("formato {:?} dell'uscita non ancora supportato sulla GPU (Q8_0, Q4_K, Q6_K)", m.output.ty));
    }
    let layers: Vec<Option<u64>> = m.layers.iter().map(layer_size).collect();
    let kv_dim = (c.n_head_kv * c.head_dim) as u64;
    let hd = c.head_dim as u64;
    let max_layers = match MAX_LAYERS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => n,
        k => k.min(n),
    };
    // Parte di un modello diviso fra i PC del cluster: niente strati prima del confine.
    let max_layers = max_layers.min(n - MIN_FIRST.load(core::sync::atomic::Ordering::Relaxed).min(n - 1));
    let want_ctx = (ctx / 256 * 256).max(256);
    // 1) Tutto sulla GPU, con il minor numero di schede: prima con il contesto chiesto,
    //    poi con meno posizioni (fino a 4096).
    if max_layers == n && layers.iter().all(|l| l.is_some()) {
        let embd = vram_size(&m.tok_embd);
        let mut tries = Vec::new();
        let mut cx = want_ctx;
        while cx >= want_ctx.min(4096) {
            tries.push(cx);
            cx -= 256;
        }
        for pass in [&tries[..1], &tries[1..]] {
            for &cx in pass {
                for k in 1..=cards.len() {
                    // Con una scheda sola e i pesi condivisi l'embedding è la matrice dell'uscita.
                    let e = if k == 1 && tied { 0 } else { embd };
                    if embd == 0 {
                        continue;
                    }
                    if let Some((0, parts)) = assign(&cards[..k], &layers, cx as u64, kv_dim, hd, out_w, Some(e), n, ws) {
                        return Ok(Plan { ctx: cx, cpu_embed: false, parts });
                    }
                }
            }
        }
    }
    // 2) Altrimenti la CPU fa l'embedding e i primi strati, le schede gli ultimi, con al
    //    massimo 8192 posizioni (più strati sulle schede) salvo un contesto chiesto.
    let want_ctx = if exact { want_ctx } else { want_ctx.min(8192) };
    match assign(cards, &layers, want_ctx as u64, kv_dim, hd, out_w, None, max_layers, ws) {
        Some((first, parts)) if first < n => Ok(Plan { ctx: want_ctx, cpu_embed: true, parts }),
        _ => Err(String::from("il modello non entra nella VRAM nemmeno in parte")),
    }
}

/// Carica i pesi nella VRAM delle GPU pronte e prepara il passo per token. Il modello
/// è diviso a strati: ogni scheda calcola i suoi e passa lo stato residuo alla
/// successiva attraverso la RAM di sistema. Se non ci sta tutto, le schede prendono
/// gli ultimi strati e l'uscita; embedding e primi strati restano alla CPU.
pub fn load(m: &Model, ctx: usize, exact: bool) -> Result<GpuModel, String> {
    let t0 = crate::arch::cpu::rdtsc();
    check_dims(m)?;
    let cards = cards_ready()?;
    let p = plan(m, ctx, exact, &cards)?;
    load_plan(m, p, true, t0, block_check(m))
}

/// Solo strati, senza uscita, per una GPU di un'altra marca che fa gli strati successivi e
/// l'uscita (la NVIDIA, che parte dallo stato residuo): gli strati prima di `end` che entrano
/// nelle schede AMD pronte, gli ultimi possibili. Alla fine lo stato residuo resta nella RAM
/// di sistema (`forward_state`). Embedding sulla prima scheda se entrano tutti gli strati da
/// 0, altrimenti la CPU fa embedding e primi strati.
pub fn load_layers(m: &Model, ctx: usize, end: usize, batch: bool, min_first: usize) -> Result<GpuModel, String> {
    let t0 = crate::arch::cpu::rdtsc();
    check_dims(m)?;
    let cards = cards_ready()?;
    let c = &m.cfg;
    let layers: Vec<Option<u64>> = m.layers[..end].iter().map(layer_size).collect();
    let (kv_dim, hd) = ((c.n_head_kv * c.head_dim) as u64, c.head_dim as u64);
    let ctx = ctx / 256 * 256;
    let embd = vram_size(&m.tok_embd);
    // Buffer della domanda a blocchi solo se serve; al massimo gli strati da `min_first`.
    let ws = if batch { block_ws(m) } else { 0 };
    let span = end - min_first.min(end);
    let with_embed = if embd > 0 && min_first == 0 { assign(&cards, &layers, ctx as u64, kv_dim, hd, 0, Some(embd), span, ws) } else { None };
    let mut p = match with_embed {
        Some((0, parts)) => Plan { ctx, cpu_embed: false, parts },
        _ => match assign(&cards, &layers, ctx as u64, kv_dim, hd, 0, None, span, ws) {
            Some((first, parts)) if first < end => Plan { ctx, cpu_embed: true, parts },
            _ => return Err(String::from("nessuno strato entra nelle schede AMD")),
        },
    };
    // Schede senza strati: senza uscita non servono (tranne la prima con l'embedding).
    let embed_card = if p.cpu_embed { None } else { p.parts.first().map(|x| x.0) };
    p.parts.retain(|x| x.1 < x.2 || Some(x.0) == embed_card);
    if p.parts.is_empty() {
        return Err(String::from("nessuno strato entra nelle schede AMD"));
    }
    // Con la NVIDIA dopo, la domanda va un token alla volta (niente blocchi qui); con un altro
    // PC del cluster dopo, a blocchi (gli stati del blocco restano in `sys_xb`: `batch_states`).
    load_plan(m, p, false, t0, if batch { Ok(()) } else { Err(String::from("modello diviso con la GPU NVIDIA")) })
}

/// Strati che le schede AMD pronte prenderebbero finendo allo strato `end` escluso (con
/// l'uscita se `end` = n_layer), non prima di `min_first` (con 0 anche l'embedding), con il
/// contesto `ctx`: conti del piano senza caricare niente (divisione fra i PC del cluster).
pub fn capacity(m: &Model, ctx: usize, end: usize, min_first: usize) -> usize {
    if check_dims(m).is_err() {
        return 0;
    }
    let Ok(cards) = cards_ready() else { return 0 };
    let c = &m.cfg;
    let n = c.n_layer;
    let end = end.min(n);
    let (kv_dim, hd) = ((c.n_head_kv * c.head_dim) as u64, c.head_dim as u64);
    let ctx = (ctx / 256 * 256) as u64;
    let ws = block_ws(m);
    let span = end - min_first.min(end);
    let layers: Vec<Option<u64>> = m.layers[..end].iter().map(layer_size).collect();
    let out_w = if end == n { vram_size(&m.output) } else { 0 };
    if end == n && out_w == 0 {
        return 0;
    }
    let embd = vram_size(&m.tok_embd);
    if min_first == 0 && embd > 0 {
        if let Some((0, _)) = assign(&cards, &layers, ctx, kv_dim, hd, out_w, Some(embd), span, ws) {
            return end;
        }
    }
    match assign(&cards, &layers, ctx, kv_dim, hd, out_w, None, span, ws) {
        Some((first, _)) => end - first.min(end),
        None => 0,
    }
}

fn check_dims(m: &Model) -> Result<(), String> {
    let c = &m.cfg;
    // Finestra, strati senza RoPE, gate, norme dopo i blocchi, softcap (Muse-Glimmer): non
    // ancora nei programmi della GPU AMD.
    if c.embd_norm || c.swa > 0 || c.rope_swa_only || c.logit_scale != 1.0 || c.softcap > 0.0
        || m.layers.iter().any(|l| l.attn_gate.is_some() || l.attn_post_norm.is_some() || l.ffn_post_norm.is_some())
    {
        return Err(format!("architettura {} non ancora supportata sulla GPU AMD", c.arch));
    }
    if c.head_dim > 128 || c.head_dim % 8 != 0 || c.n_embd % 256 != 0 || c.n_ff % 256 != 0 {
        return Err(String::from("dimensioni del modello non gestite sulla GPU"));
    }
    Ok(())
}

/// Schede pronte per l'inferenza e VRAM a disposizione di ciascuna.
fn cards_ready() -> Result<Vec<(usize, u64)>, String> {
    let mut cards = Vec::new();
    for i in ready_cards() {
        let t = target_of(i)?;
        if t.regs.r(CP_MEC_CNTL) & (1 << 30) != 0 {
            continue;
        }
        if !agp_on(i) {
            enable_system_memory(&t)?;
        }
        let vram_end = ((t.regs.r(CONFIG_MEMSIZE) as u64) << 20).saturating_sub(16 << 20);
        cards.push((i, vram_end.saturating_sub(VRAM_BASE).saturating_sub(64 << 20)));
    }
    if cards.is_empty() {
        return Err(String::from("GPU non pronta (motore di calcolo fermo)"));
    }
    Ok(cards)
}

/// Carica i pesi secondo la divisione `p`; con `logits` l'ultima scheda fa l'uscita,
/// altrimenti lascia lo stato residuo nella RAM di sistema.
fn load_plan(m: &Model, p: Plan, logits_out: bool, t0: u64, block: Result<(), String>) -> Result<GpuModel, String> {
    let c = &m.cfg;
    let n = c.n_layer;
    let staging = crate::phys::alloc(STAGING, 2 << 20, Some(AGP_END)).ok_or("RAM per il buffer di appoggio non disponibile")?;
    let n_vocab = m.output.rows;
    let logits_len = (n_vocab as u64 * 4).div_ceil(4096) * 4096;
    let x_len = (c.n_embd as u64 * 4).div_ceil(4096) * 4096;
    let (logits, sys_x) = match (crate::phys::alloc(logits_len, 4096, Some(AGP_END)), crate::phys::alloc(x_len, 4096, Some(AGP_END))) {
        (Some(l), Some(x)) => (l, x),
        (l, x) => {
            l.map(|p| crate::phys::free(p, logits_len));
            x.map(|p| crate::phys::free(p, x_len));
            crate::phys::free(staging, STAGING);
            return Err(String::from("RAM per i logit non disponibile"));
        }
    };
    // Le schede scrivono e leggono lo stato senza avvisare le cache della CPU.
    crate::arch::cpu::clflush_range(sys_x, x_len);
    // Stati residui dei token di un blocco (dalla CPU o fra una scheda e l'altra).
    let xb_len = (NB as u64 * c.n_embd as u64 * 4).div_ceil(4096) * 4096;
    let block = block.and_then(|_| crate::phys::alloc(xb_len, 4096, Some(AGP_END)).ok_or_else(|| String::from("RAM per gli stati del blocco non disponibile")));
    let (sys_xb, batch_note) = match block {
        Ok(a) => {
            crate::arch::cpu::clflush_range(a, xb_len);
            (a, String::new())
        }
        Err(e) => (0, e),
    };
    let mut g = GpuModel {
        parts: Vec::new(),
        logits,
        sys_x,
        n_embd: c.n_embd,
        n_vocab,
        ctx: p.ctx,
        first_layer: p.parts.first().map_or(n, |x| x.1),
        n_layer: n,
        cpu_embed: p.cpu_embed,
        vram_bytes: 0,
        upload_ms: 0,
        dispatches: 0,
        sys_xb,
        batch_note,
    };
    let last = p.parts.len() - 1;
    for (pi, &(card, first, end)) in p.parts.iter().enumerate() {
        let res = target_of(card).and_then(|t| {
            let vram_end = ((t.regs.r(CONFIG_MEMSIZE) as u64) << 20).saturating_sub(16 << 20);
            let mut alloc = Alloc { next: VRAM_BASE, end: vram_end };
            let input = if pi == 0 && !p.cpu_embed { None } else { Some(sys_x) };
            let out = if pi == last && logits_out { Out::Logits(logits) } else { Out::State(sys_x) };
            let r = build(m, p.ctx, &t, &mut alloc, staging, first, end, input, out, sys_xb);
            MODEL_VRAM[card].store(alloc.next - VRAM_BASE, core::sync::atomic::Ordering::Relaxed);
            g.vram_bytes += alloc.next - VRAM_BASE;
            r
        });
        match res {
            Ok((ib_dwords, calls, (ib_b, ib_b_nolog))) => {
                g.dispatches += calls;
                g.parts.push(Part { card, ib_dwords, ib_b, ib_b_nolog, first, last: end });
            }
            Err(e) => {
                crate::phys::free(staging, STAGING);
                // `g` libera logit, stato e VRAM contata.
                return Err(if p.parts.len() > 1 { format!("scheda {}: {}", card, e) } else { e });
            }
        }
    }
    crate::phys::free(staging, STAGING);
    g.upload_ms = crate::arch::cpu::elapsed_us(t0) / 1000;
    Ok(g)
}

/// Buffer della domanda a blocchi nella VRAM, disposti per dimensione (valore i del token t
/// in i · NB + t), tranne `qr` (Q dopo la RoPE, una riga per token, per l'attenzione).
struct BlockBufs {
    x: u64,
    xb: u64,
    xb2: u64,
    q: u64,
    qr: u64,
    k: u64,
    v: u64,
    att: u64,
    hb: u64,
    hb2: u64,
}

/// Carica pesi e tabelle degli strati `first..last` nella VRAM della scheda e scrive gli
/// indirect buffer: quello di un token e, se `sys_xb` non è 0, quello della domanda a
/// blocchi. Restituisce le dword dell'indirect buffer di un token, i lanci per token e le
/// lunghezze di quello a blocchi (intero, senza l'uscita).
#[allow(clippy::too_many_arguments)]
fn build(
    m: &Model,
    ctx: usize,
    t: &Target,
    alloc: &mut Alloc,
    staging: u64,
    first: usize,
    last: usize,
    sys_x: Option<u64>,
    out: Out,
    sys_xb: u64,
) -> Result<(u32, usize, (u32, u32)), String> {
    let c = &m.cfg;
    let mut up = Uploader { t, staging, bytes: 0 };
    let fb = t.fb_base;
    let q_dim = c.n_head * c.head_dim;
    let kv_dim = c.n_head_kv * c.head_dim;
    // Buffer di lavoro.
    let mut buf = |n: usize| alloc.take((n as u64 * 4).max(16) + 64);
    let x = buf(c.n_embd)?;
    let xb = buf(c.n_embd.max(q_dim))?;
    let xb2 = buf(c.n_embd)?;
    let q = buf(q_dim)?;
    let k = buf(kv_dim)?;
    let v = buf(kv_dim)?;
    let att_out = buf(q_dim)?;
    // Attenzione in blocchi da 256 posizioni: risultati parziali per testa e blocco.
    let nch = ctx / 256;
    let part_o = buf(c.n_head * nch * c.head_dim)?;
    let part_ms = buf(c.n_head * nch * 2)?;
    let hb = buf(c.n_ff)?;
    let hb2 = buf(c.n_ff)?;
    // Attenzione di un token per testa KV (stesse condizioni dell'attenzione a blocchi).
    let gqa_slots = GQA_SLOTS.load(core::sync::atomic::Ordering::Relaxed).max(1);
    let gqa = GQA.load(core::sync::atomic::Ordering::Relaxed) && block_check(m).is_ok();
    let (gpart_o, gpart_ms) = if gqa {
        (buf(c.n_head * gqa_slots as usize * c.head_dim)?, buf(c.n_head * gqa_slots as usize * 2)?)
    } else {
        (0, 0)
    };
    let bk = if sys_xb != 0 {
        Some(BlockBufs {
            x: buf(NB * c.n_embd)?,
            xb: buf(NB * c.n_embd.max(q_dim))?,
            xb2: buf(NB * c.n_embd)?,
            q: buf(NB * q_dim)?,
            qr: buf(NB * q_dim)?,
            k: buf(NB * kv_dim)?,
            v: buf(NB * kv_dim)?,
            att: buf(NB * q_dim)?,
            hb: buf(NB * c.n_ff)?,
            hb2: buf(NB * c.n_ff)?,
        })
    } else {
        None
    };
    let rope = alloc.take((ctx * c.head_dim * 4) as u64)?;
    // Cache in half per testa KV: (testa · ctx + posizione) · head_dim (vedi qk_rope).
    let kv_layer = (ctx * kv_dim * 2) as u64;
    let gpu_layers = (last - first) as u64;
    let kc = alloc.take(kv_layer * gpu_layers)?;
    let vc = alloc.take(kv_layer * gpu_layers)?;
    // Tabella RoPE: (cos, sin) per posizione e coppia, come la CPU.
    let mut table = Vec::with_capacity(ctx * c.head_dim);
    for pos in 0..ctx {
        for i in 0..c.head_dim / 2 {
            let (co, si) = allm_llm::model::rope_cos_sin_f(c.rope_theta, c.head_dim, pos, i, &c.rope_factors);
            table.push(co);
            table.push(si);
        }
    }
    up.floats(rope, &table)?;
    drop(table);
    // Pesi.
    let vec_f32 = |alloc: &mut Alloc, up: &mut Uploader, v: &[f32]| -> Result<u64, String> {
        let at = alloc.take(v.len() as u64 * 4 + 64)?;
        up.floats(at, v)?;
        Ok(at)
    };
    // Embedding sulla GPU solo se lo fa lei; altrimenti lo stato arriva dalla CPU.
    let tok = if sys_x.is_none() { Some(up.matrix(alloc, &m.tok_embd)?) } else { None };
    // Uscita solo sull'ultima scheda.
    let output = match (out, tok) {
        (Out::State(_), _) => None,
        (Out::Logits(_), Some(tk)) if m.tied => Some(tk),
        (Out::Logits(_), _) => Some(up.matrix(alloc, &m.output)?),
    };
    let out_norm = if output.is_some() { vec_f32(alloc, &mut up, &m.out_norm)? } else { 0 };

    let mut b = Builder::new(fb, CTL_ARGS);
    let mut bb = Builder::new(fb, CTL_ARGS_B);
    let a = |off: u64| fb + off;
    let params = a(CTL_PARAMS);
    let pb = a(CTL_PARAMS_B);
    let matvec = |b: &mut Builder, w: &Q8, src: u64, dst_addr: u64| -> Result<(), String> {
        match w.kind {
            Kind::Q8 => b.call(
                "matvec_q8_0r",
                Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(a(src)).ptr(dst_addr).u(w.rows).u(w.cols).u(w.rs).u(w.ss),
                w.rows.div_ceil(4),
            ),
            Kind::Q4K | Kind::Q6K | Kind::F16 => {
                // Thread per riga (potenza di 2, al massimo una wave): 4 per blocco
                // nei formati K, uno ogni 8 valori in F16.
                let per_row = if w.kind == Kind::F16 { w.cols / 8 } else { w.cols / 256 * 4 };
                let lpr = per_row.next_power_of_two().clamp(4, 64);
                // 4 wave per gruppo, 64/lpr gruppi di thread per wave, 4 righe ciascuno.
                let rows_per_group = 4 * (64 / lpr) * 4;
                let args = Args::new().ptr(a(w.qs)).ptr(a(src)).ptr(dst_addr).u(w.rows).u(w.cols).u(lpr);
                // Q4_K ha le righe contigue (niente passo); Q6_K e F16 il passo allungato.
                let (name, args) = match w.kind {
                    Kind::Q4K => ("matvec_q4_k", args),
                    Kind::Q6K => ("matvec_q6_k", args.u(w.rs)),
                    _ => ("matvec_f16", args.u(w.rs)),
                };
                b.call(name, args, w.rows.div_ceil(rows_per_group))
            }
        }
    };
    // Prodotto a blocchi: 64 righe e TT token per gruppo. Variante a 8 wave (colonne divise
    // in 8, gruppi da 512 thread) con poche righe e per Q8_0 e F16 (passo matmul-b sulla RX
    // 580: Q4_K 1024 righe 1,1 → 1,7 TFLOPS, Q8_0 1,0 → 1,8, F16 0,7 → 1,2; da 4096 righe
    // Q4_K e Q6_K uguali).
    let matmul = |b: &mut Builder, w: &Q8, src: u64, dst: u64| -> Result<(), String> {
        let ngr = w.rows.div_ceil(64);
        let groups = ngr * (NB / TT) as u32;
        let args = match w.kind {
            Kind::Q8 => Args::new().ptr(a(w.qs)).ptr(a(w.sc)),
            _ => Args::new().ptr(a(w.qs)),
        };
        let name = match w.kind {
            Kind::Q8 => "matmul_q8_0r_b",
            Kind::Q4K => "matmul_q4_k_b",
            Kind::Q6K => "matmul_q6_k_b",
            Kind::F16 => "matmul_f16_b",
        };
        let wide = matches!(w.kind, Kind::Q8 | Kind::F16) || w.rows < 4096;
        let args = args.ptr(a(src)).ptr(a(dst)).u(w.rows).u(w.cols).u(ngr).u(w.rs).u(w.ss).ptr(pb);
        if wide { b.call_t(&format!("{}8", name), args, groups, 512) } else { b.call(name, args, groups) }
    };
    let g256 = |n: usize| (n as u32).div_ceil(256);
    match (tok, sys_x) {
        (Some(tok), _) => match tok.kind {
            Kind::Q8 => b.call(
                "embed_q8_0r",
                Args::new().ptr(a(tok.qs)).ptr(a(tok.sc)).ptr(a(x)).ptr(params).u(c.n_embd as u32).u(tok.rs).u(tok.ss),
                g256(c.n_embd),
            )?,
            Kind::Q4K => b.call("embed_q4_k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(params).u(c.n_embd as u32), g256(c.n_embd))?,
            Kind::Q6K => b.call("embed_q6_k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(params).u(c.n_embd as u32).u(tok.rs), g256(c.n_embd))?,
            Kind::F16 => return Err(String::from("embedding F16 sulla GPU non ancora supportato")),
        },
        // Stato residuo calcolato dalla CPU (embedding e primi strati), dalla RAM di sistema.
        (None, Some(sx)) => b.call("copia", Args::new().ptr(sx).ptr(a(x)).u((c.n_embd / 4) as u32), g256(c.n_embd / 4))?,
        (None, None) => return Err(String::from("né embedding né stato dalla CPU")),
    }
    if let Some(bk) = &bk {
        let groups = (NB * c.n_embd / 256) as u32;
        match (tok, sys_x) {
            (Some(tok), _) => match tok.kind {
                Kind::Q8 => bb.call(
                    "embed_q8_0r_b",
                    Args::new().ptr(a(tok.qs)).ptr(a(tok.sc)).ptr(a(bk.x)).ptr(pb).u(c.n_embd as u32).u(tok.rs).u(tok.ss),
                    groups,
                )?,
                Kind::Q4K => bb.call("embed_q4_k_b", Args::new().ptr(a(tok.qs)).ptr(a(bk.x)).ptr(pb).u(c.n_embd as u32), groups)?,
                Kind::Q6K => bb.call("embed_q6_k_b", Args::new().ptr(a(tok.qs)).ptr(a(bk.x)).ptr(pb).u(c.n_embd as u32).u(tok.rs), groups)?,
                Kind::F16 => return Err(String::from("embedding F16 sulla GPU non ancora supportato")),
            },
            // Stati dei token del blocco dalla CPU o dalla scheda precedente.
            _ => bb.call("copia", Args::new().ptr(sys_xb).ptr(a(bk.x)).u((NB * c.n_embd / 4) as u32), g256(NB * c.n_embd / 4))?,
        }
    }
    let (attn_b, attn_gqa) = match c.n_head / c.n_head_kv.max(1) {
        0..=2 => ("attn_b_g2", "attn_gqa_g2"),
        3..=4 => ("attn_b_g4", "attn_gqa_g4"),
        _ => ("attn_b_g8", "attn_gqa_g8"),
    };
    let scale = 1.0 / libm_sqrt(c.head_dim as f32);
    for (l, layer) in m.layers.iter().enumerate().take(last).skip(first) {
        let wq = up.matrix(alloc, &layer.wq)?;
        let wk = up.matrix(alloc, &layer.wk)?;
        let wv = up.matrix(alloc, &layer.wv)?;
        let wo = up.matrix(alloc, &layer.wo)?;
        let wg = up.matrix(alloc, &layer.w_gate)?;
        let wu = up.matrix(alloc, &layer.w_up)?;
        let wd = up.matrix(alloc, &layer.w_down)?;
        let attn_norm = vec_f32(alloc, &mut up, &layer.attn_norm)?;
        let ffn_norm = vec_f32(alloc, &mut up, &layer.ffn_norm)?;
        let qn = match &layer.q_norm {
            Some(v) => a(vec_f32(alloc, &mut up, v)?),
            None => 0,
        };
        let kn = match &layer.k_norm {
            Some(v) => a(vec_f32(alloc, &mut up, v)?),
            None => 0,
        };
        // Bias di Q, K, V (Qwen2/Qwen2.5).
        let mut biases = Vec::new();
        for (dst, dst_b, bias) in [(q, 0usize, &layer.q_bias), (k, 1, &layer.k_bias), (v, 2, &layer.v_bias)] {
            if let Some(bv) = bias {
                biases.push((dst, dst_b, vec_f32(alloc, &mut up, bv)?, bv.len()));
            }
        }
        let gl = (l - first) as u64;
        let (kcl, vcl) = (a(kc + gl * kv_layer), a(vc + gl * kv_layer));
        b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(attn_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matvec(&mut b, &wq, xb, a(q))?;
        matvec(&mut b, &wk, xb, a(k))?;
        matvec(&mut b, &wv, xb, a(v))?;
        for &(dst, _, at, len) in &biases {
            b.call("add", Args::new().ptr(a(dst)).ptr(a(at)).u(len as u32), g256(len))?;
        }
        b.call(
            "qk_rope",
            Args::new()
                .ptr(a(q))
                .ptr(a(k))
                .ptr(a(v))
                .ptr(qn)
                .ptr(kn)
                .ptr(a(rope))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(params)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .u(c.head_dim as u32)
                .u((c.rope == Rope::Neox) as u32)
                .f(c.rms_eps)
                .u(ctx as u32),
            (c.n_head + c.n_head_kv) as u32,
        )?;
        if gqa {
            b.call(
                attn_gqa,
                Args::new()
                    .ptr(a(q))
                    .ptr(kcl)
                    .ptr(vcl)
                    .ptr(a(gpart_o))
                    .ptr(a(gpart_ms))
                    .ptr(params)
                    .u(c.n_head as u32)
                    .u(c.n_head_kv as u32)
                    .f(scale)
                    .u(ctx as u32)
                    .u(gqa_slots),
                c.n_head_kv as u32 * gqa_slots,
            )?;
            b.call(
                "attn_combine_s",
                Args::new().ptr(a(gpart_o)).ptr(a(gpart_ms)).ptr(a(att_out)).ptr(params).u(c.head_dim as u32).u(gqa_slots),
                c.n_head as u32,
            )?;
        } else {
            b.call(
                "attn_part",
                Args::new()
                    .ptr(a(q))
                    .ptr(kcl)
                    .ptr(vcl)
                    .ptr(a(part_o))
                    .ptr(a(part_ms))
                    .ptr(params)
                    .u(c.n_head as u32)
                    .u(c.n_head_kv as u32)
                    .u(c.head_dim as u32)
                    .u(nch as u32)
                    .f(scale),
                (c.n_head * nch) as u32,
            )?;
            b.call(
                "attn_combine",
                Args::new().ptr(a(part_o)).ptr(a(part_ms)).ptr(a(att_out)).ptr(params).u(c.head_dim as u32).u(nch as u32),
                c.n_head as u32,
            )?;
        }
        matvec(&mut b, &wo, att_out, a(xb2))?;
        b.call("add", Args::new().ptr(a(x)).ptr(a(xb2)).u(c.n_embd as u32), g256(c.n_embd))?;
        b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(ffn_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matvec(&mut b, &wg, xb, a(hb))?;
        matvec(&mut b, &wu, xb, a(hb2))?;
        b.call("swiglu", Args::new().ptr(a(hb)).ptr(a(hb2)).u(c.n_ff as u32), g256(c.n_ff))?;
        matvec(&mut b, &wd, hb, a(xb2))?;
        b.call("add", Args::new().ptr(a(x)).ptr(a(xb2)).u(c.n_embd as u32), g256(c.n_embd))?;

        // Lo stesso strato per i token del blocco.
        let Some(bk) = &bk else { continue };
        let nbu = NB as u32;
        bb.call("rmsnorm_b", Args::new().ptr(a(bk.x)).ptr(a(attn_norm)).ptr(a(bk.xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matmul(&mut bb, &wq, bk.xb, bk.q)?;
        matmul(&mut bb, &wk, bk.xb, bk.k)?;
        matmul(&mut bb, &wv, bk.xb, bk.v)?;
        for &(_, which, at, len) in &biases {
            let dst = [bk.q, bk.k, bk.v][which];
            bb.call("add_bias_b", Args::new().ptr(a(dst)).ptr(a(at)).u((NB * len) as u32), g256(NB * len))?;
        }
        bb.call(
            "qk_rope_b",
            Args::new()
                .ptr(a(bk.q))
                .ptr(a(bk.k))
                .ptr(a(bk.v))
                .ptr(a(bk.qr))
                .ptr(qn)
                .ptr(kn)
                .ptr(a(rope))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(pb)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .u(c.head_dim as u32)
                .u((c.rope == Rope::Neox) as u32)
                .f(c.rms_eps)
                .u(ctx as u32),
            nbu * (c.n_head + c.n_head_kv) as u32,
        )?;
        bb.call(
            attn_b,
            Args::new()
                .ptr(a(bk.qr))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(a(bk.att))
                .ptr(pb)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .f(scale)
                .u(ctx as u32),
            c.n_head_kv as u32 * nbu,
        )?;
        matmul(&mut bb, &wo, bk.att, bk.xb2)?;
        bb.call("add", Args::new().ptr(a(bk.x)).ptr(a(bk.xb2)).u((NB * c.n_embd) as u32), g256(NB * c.n_embd))?;
        bb.call("rmsnorm_b", Args::new().ptr(a(bk.x)).ptr(a(ffn_norm)).ptr(a(bk.xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        matmul(&mut bb, &wg, bk.xb, bk.hb)?;
        matmul(&mut bb, &wu, bk.xb, bk.hb2)?;
        bb.call("swiglu", Args::new().ptr(a(bk.hb)).ptr(a(bk.hb2)).u((NB * c.n_ff) as u32), g256(NB * c.n_ff))?;
        matmul(&mut bb, &wd, bk.hb, bk.xb2)?;
        bb.call("add", Args::new().ptr(a(bk.x)).ptr(a(bk.xb2)).u((NB * c.n_embd) as u32), g256(NB * c.n_embd))?;
    }
    let nolog = bb.ib.len() as u32;
    match (out, output) {
        (Out::Logits(logits), Some(output)) => {
            b.call("rmsnorm", Args::new().ptr(a(x)).ptr(a(out_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
            // I logit vanno direttamente nella RAM di sistema (indirizzo fisico = indirizzo GPU).
            matvec(&mut b, &output, xb, logits)?;
            if let Some(bk) = &bk {
                // Solo l'ultimo token del blocco (p[2]).
                bb.call("rmsnorm_last", Args::new().ptr(a(bk.x)).ptr(a(out_norm)).ptr(a(xb)).u(c.n_embd as u32).f(c.rms_eps).ptr(pb), 1)?;
                matvec(&mut bb, &output, xb, logits)?;
            }
        }
        // Stato residuo nella RAM di sistema per la scheda successiva.
        (Out::State(sx), _) => {
            b.call("copia", Args::new().ptr(a(x)).ptr(sx).u((c.n_embd / 4) as u32), g256(c.n_embd / 4))?;
            if let Some(bk) = &bk {
                bb.call("copia", Args::new().ptr(a(bk.x)).ptr(sys_xb).u((NB * c.n_embd / 4) as u32), g256(NB * c.n_embd / 4))?;
            }
        }
        (Out::Logits(_), None) => return Err(String::from("uscita mancante")),
    }
    vram_write(t, CTL_PROG, cl_code());
    b.write(t, CTL_IB)?;
    let blk = if bk.is_some() {
        bb.write(t, CTL_IB_B)?;
        let full = bb.ib.len() as u32;
        (full, if matches!(out, Out::State(_)) { full } else { nolog })
    } else {
        (0, 0)
    };
    Ok((b.ib.len() as u32, b.calls, blk))
}

fn libm_sqrt(x: f32) -> f32 {
    // Newton su f32: basta per la scala dell'attenzione.
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = x;
    for _ in 0..30 {
        g = 0.5 * (g + x / g);
    }
    g
}

impl GpuModel {
    /// Strati successivi e uscita a partire dallo stato residuo `x` calcolato dalla
    /// CPU (modello diviso): restituisce i logit.
    pub fn forward_x(&self, x: &[f32], pos: usize) -> Result<&[f32], String> {
        if x.len() < self.n_embd {
            return Err(String::from("stato residuo troppo corto"));
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(self.sys_x as *mut f32, self.n_embd) };
        dst.copy_from_slice(&x[..self.n_embd]);
        // La GPU non avvisa le cache della CPU: lo stato va in RAM prima del lancio.
        crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        self.forward(0, pos)
    }

    /// Schede usate.
    pub fn cards(&self) -> usize {
        self.parts.len()
    }

    /// Divisione fra le schede, per il registro e la pagina.
    pub fn split_text(&self) -> String {
        self.parts
            .iter()
            .map(|p| {
                let mb = MODEL_VRAM[p.card].load(core::sync::atomic::Ordering::Relaxed) >> 20;
                if p.first == p.last {
                    format!("scheda {}: uscita ({} MiB)", p.card, mb)
                } else {
                    format!("scheda {}: strati {}-{} ({} MiB)", p.card, p.first, p.last - 1, mb)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Un token alla posizione `pos`: restituisce i logit (nella RAM di sistema).
    pub fn forward(&self, token: u32, pos: usize) -> Result<&[f32], String> {
        self.run(token, pos)?;
        crate::arch::cpu::clflush_range(self.logits, self.n_vocab as u64 * 4);
        Ok(unsafe { core::slice::from_raw_parts(self.logits as *const f32, self.n_vocab) })
    }

    /// Modello caricato con `load_layers`: i suoi strati per il token (o a partire dallo stato
    /// residuo `x` della CPU, se c'è); restituisce lo stato residuo alla fine.
    pub fn forward_state(&self, token: u32, x: Option<&[f32]>, pos: usize) -> Result<&[f32], String> {
        if let Some(x) = x {
            if x.len() < self.n_embd {
                return Err(String::from("stato residuo troppo corto"));
            }
            let dst = unsafe { core::slice::from_raw_parts_mut(self.sys_x as *mut f32, self.n_embd) };
            dst.copy_from_slice(&x[..self.n_embd]);
            crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        }
        self.run(token, pos)?;
        crate::arch::cpu::clflush_range(self.sys_x, self.n_embd as u64 * 4);
        Ok(unsafe { core::slice::from_raw_parts(self.sys_x as *const f32, self.n_embd) })
    }

    /// Stati residui dei primi `n` token dell'ultimo blocco calcolato con `forward_batch_x` o
    /// `forward_batch` senza logit (modello senza uscita: tappa in mezzo di un modello diviso
    /// fra i PC del cluster), un token dopo l'altro.
    /// Valori dello stato residuo di un token.
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    pub fn batch_states(&self, n: usize) -> Vec<f32> {
        let e = self.n_embd;
        let mut out = alloc::vec![0.0f32; n * e];
        if self.sys_xb == 0 {
            return out;
        }
        // La GPU non avvisa le cache della CPU: prima di leggere si tolgono le righe vecchie.
        crate::arch::cpu::clflush_range(self.sys_xb, (NB * e * 4) as u64);
        let src = unsafe { core::slice::from_raw_parts(self.sys_xb as *const f32, NB * e) };
        for t in 0..n.min(NB) {
            for i in 0..e {
                out[t * e + i] = src[i * NB + t];
            }
        }
        out
    }

    /// Token per blocco della domanda a blocchi (0 se non c'è).
    pub fn batch_size(&self) -> usize {
        if self.sys_xb != 0 { NB } else { 0 }
    }

    /// Domanda a blocchi: elabora `tokens` (da 1 a NB) alle posizioni da `pos0` con un lancio
    /// dell'indirect buffer a blocchi per scheda e ne scrive K e V nella cache; con `logits`
    /// restituisce i logit dell'ultimo token.
    pub fn forward_batch(&self, tokens: &[u32], pos0: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        if self.cpu_embed {
            return Err(String::from("modello diviso: servono gli stati residui della CPU (forward_batch_x)"));
        }
        self.run_batch(tokens.len(), tokens, pos0, logits)
    }

    /// Come `forward_batch`, a partire dagli stati residui dei token calcolati dalla CPU
    /// (n × n_embd): solo per i modelli divisi con la CPU.
    pub fn forward_batch_x(&self, vecs: &[f32], pos0: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        self.batch_x_start(vecs, pos0, logits)?;
        self.batch_x_finish(logits)
    }

    /// Come `forward_batch_x` senza aspettare: la prima scheda lavora mentre la CPU calcola i
    /// suoi strati del blocco dopo; `batch_x_finish` la aspetta e fa le schede seguenti.
    pub fn batch_x_start(&self, vecs: &[f32], pos0: usize, logits: bool) -> Result<(), String> {
        if !self.cpu_embed {
            return Err(String::from("embedding sulla GPU AMD: vettori d'ingresso non gestiti"));
        }
        let n = vecs.len() / self.n_embd;
        if n == 0 || n > NB || vecs.len() != n * self.n_embd || self.sys_xb == 0 {
            return Err(String::from("vettori del blocco non validi"));
        }
        // Nella disposizione per dimensione dei programmi a blocchi (valore i del token t in i · NB + t).
        let dst = unsafe { core::slice::from_raw_parts_mut(self.sys_xb as *mut f32, NB * self.n_embd) };
        for (t, row) in vecs.chunks(self.n_embd).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                dst[i * NB + t] = v;
            }
        }
        crate::arch::cpu::clflush_range(self.sys_xb, (NB * self.n_embd * 4) as u64);
        self.start_batch(n, &[], pos0, logits)
    }

    /// Fine del blocco di `batch_x_start`: aspetta la parte in corso e fa quelle che la
    /// staffetta non ha ancora avviato, una dopo l'altra; i logit dell'ultimo token se chiesti
    /// (come in `batch_x_start`).
    pub fn batch_x_finish(&self, logits: bool) -> Result<Option<&[f32]>, String> {
        crate::arch::smp::IDLE_HOOK.store(0, core::sync::atomic::Ordering::Release);
        let mut r = RELAY.lock().take().ok_or("nessun blocco in corso sulla GPU")?;
        let saved = *SH_MEM.lock();
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        let res = (|| {
            loop {
                if let Some((card, s)) = r.running.take() {
                    let t = target_of(card)?;
                    ring_wait(&t, &s, t.fb_base + CTL_PROG)?;
                }
                if let Some(e) = r.failed.take() {
                    return Err(e);
                }
                if r.next >= r.parts.len() {
                    return Ok(());
                }
                let (card, ib, len) = r.parts[r.next];
                r.next += 1;
                let t = target_of(card)?;
                r.running = Some((card, ring_start(&t, &ib_body(ib, len))?));
            }
        })();
        *SH_MEM.lock() = saved;
        res?;
        if !logits {
            return Ok(None);
        }
        crate::arch::cpu::clflush_range(self.logits, self.n_vocab as u64 * 4);
        Ok(Some(unsafe { core::slice::from_raw_parts(self.logits as *const f32, self.n_vocab) }))
    }

    /// Lunghezza dell'indirect buffer a blocchi di una parte: senza l'uscita se è l'ultima e
    /// i logit non servono.
    fn ib_len(&self, last: bool, p: &Part, logits: bool) -> u32 {
        if last && !logits { p.ib_b_nolog } else { p.ib_b }
    }

    /// Parametri del blocco in tutte le schede e avvio della prima (senza aspettarla); con la
    /// staffetta le seguenti le avvia il gancio della CPU principale.
    fn start_batch(&self, n: usize, tokens: &[u32], pos0: usize, logits: bool) -> Result<(), String> {
        if self.sys_xb == 0 {
            return Err(format!("domanda a blocchi non disponibile: {}", self.batch_note));
        }
        if n == 0 || n > NB {
            return Err(String::from("blocco vuoto o troppo lungo"));
        }
        if pos0 + n > self.ctx {
            return Err(String::from("contesto pieno"));
        }
        if RELAY.lock().is_some() {
            return Err(String::from("un blocco è ancora in corso sulla GPU"));
        }
        let mut prm = alloc::vec![0u32; 4 + NB];
        prm[0] = pos0 as u32;
        prm[1] = n as u32;
        prm[2] = n as u32 - 1;
        prm[4..4 + tokens.len()].copy_from_slice(tokens);
        let bytes: Vec<u8> = prm.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.tick();
        let last = self.parts.len() - 1;
        let mut parts = Vec::with_capacity(self.parts.len());
        for (i, p) in self.parts.iter().enumerate() {
            let t = target_of(p.card)?;
            vram_write(&t, CTL_PARAMS_B, &bytes);
            parts.push((p.card, t.fb_base + CTL_IB_B, self.ib_len(i == last, p, logits)));
        }
        let (card, ib, len) = parts[0];
        let saved = *SH_MEM.lock();
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        let s = target_of(card).and_then(|t| ring_start(&t, &ib_body(ib, len)));
        *SH_MEM.lock() = saved;
        let relay = parts.len() > 1 && RELAY_ON.load(core::sync::atomic::Ordering::Relaxed);
        *RELAY.lock() = Some(Relay { parts, running: Some((card, s?)), next: 1, failed: None });
        if relay {
            crate::arch::smp::IDLE_HOOK.store(relay_hook as fn() as usize, core::sync::atomic::Ordering::Release);
        }
        Ok(())
    }

    fn run_batch(&self, n: usize, tokens: &[u32], pos0: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        self.start_batch(n, tokens, pos0, logits)?;
        self.batch_x_finish(logits)
    }

    /// Durante una generazione lunga il ciclo principale è fermo: ventola e protezione
    /// termica da qui, una volta al secondo.
    fn tick(&self) {
        let now = crate::arch::cpu::rdtsc();
        let last = LAST_TICK.load(core::sync::atomic::Ordering::Relaxed);
        if crate::arch::cpu::elapsed_us(last) >= 1_000_000 || last == 0 {
            LAST_TICK.store(now, core::sync::atomic::Ordering::Relaxed);
            tick();
        }
    }

    /// Le parti di tutte le schede, una dopo l'altra.
    fn run(&self, token: u32, pos: usize) -> Result<(), String> {
        if pos >= self.ctx {
            return Err(String::from("contesto pieno"));
        }
        self.tick();
        // Cache NC della GPU per tutto il passo (UC rallenta i prodotti del 30%).
        let saved = *SH_MEM.lock();
        *SH_MEM.lock() = ((1 << 5) | (1 << 8) | (3 << 3), saved.1);
        // Una scheda dopo l'altra: ognuna trova lo stato della precedente nella RAM.
        let res = self.parts.iter().try_for_each(|p| {
            let t = target_of(p.card)?;
            vram_w32(&t, CTL_PARAMS, pos as u32);
            vram_w32(&t, CTL_PARAMS + 4, token);
            let ib = t.fb_base + CTL_IB;
            let body = [pkt3(PKT3_INDIRECT_BUFFER, 2), ib as u32 & !3, (ib >> 32) as u32 & 0xffff, (1 << 23) | p.ib_dwords];
            run_ring(&t, &body, t.fb_base + CTL_PROG).map(|_| ())
        });
        *SH_MEM.lock() = saved;
        res
    }
}
