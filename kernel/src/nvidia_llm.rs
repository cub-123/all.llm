//! Inferenza sulla GPU NVIDIA: programmi di calcolo compilati con NAK
//! (`kernel/src/gpu/nvidia/*.comp`, `tools/nak-compila.sh`) e prove contro la CPU.
//!
//! Primo passo ("matvec"): prodotto matrice-vettore con i pesi Q8_0 riordinati come per
//! la GPU AMD (valori int8 riga dopo riga, poi le scale in f32), barriere fra lanci
//! dipendenti e misura della banda della VRAM.

use super::canale::{self, Gpu, GPU};
use super::potenza;
use super::mem::{self, VA_SYS, VA_VRAM};
use super::*;
use allm_llm::gguf::GgmlType;

/// Codice e QMD di riferimento di un programma per i due chip: SM 12.0 (Blackwell, QMD V05,
/// in gpu/nvidia/) e SM 8.9 (Ada, QMD V03, in gpu/nvidia/sm89/), da tools/gpu-programmi-nvidia.sh.
macro_rules! bins {
    ($nome:literal) => {
        Bins {
            code: include_bytes!(concat!("gpu/nvidia/", $nome, ".bin")),
            qmd: include_bytes!(concat!("gpu/nvidia/", $nome, ".qmd")),
            code89: include_bytes!(concat!("gpu/nvidia/sm89/", $nome, ".bin")),
            qmd89: include_bytes!(concat!("gpu/nvidia/sm89/", $nome, ".qmd")),
        }
    };
}

pub(super) struct Bins {
    code: &'static [u8],
    qmd: &'static [u8],
    code89: &'static [u8],
    qmd89: &'static [u8],
}

impl Bins {
    /// Codice e QMD per il chip della GPU.
    pub fn get(&self) -> (&'static [u8], &'static [u8]) {
        if ada() { (self.code89, self.qmd89) } else { (self.code, self.qmd) }
    }
}

/// Varianti di matvec_q8.comp: pezzi da 16 valori letti insieme da ogni thread (UNROLL).
static MATVEC_Q8: [(u32, Bins); 3] = [(1, bins!("matvec_q8_u1")), (2, bins!("matvec_q8_u2")), (4, bins!("matvec_q8_u4"))];
/// Misura della banda della VRAM con sole letture.
static LEGGI: Bins = bins!("leggi");

/// Banda della VRAM con sole letture in GB/s (bit di un f64; 0 = non misurata), misurata alla
/// fine del passo "calcolo": per le stime di velocità del catalogo.
pub(super) static VRAM_GBS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Misura breve della banda della VRAM (256 MiB letti 60 volte dopo 20 giri di riscaldamento,
/// così la GPU alza le frequenze). Restituisce i GB/s.
pub(super) fn measure_bandwidth(gpu: &mut Gpu, rpc: &mut Rpc) -> Result<f64, String> {
    const BYTES: u64 = 256 << 20;
    const GROUPS: u32 = 600;
    let threads = GROUPS * 256;
    let src = mem::vram_alloc(BYTES, 0)?;
    let ob = match mem::vram_alloc(threads as u64 * 4, 0) {
        Ok(b) => b,
        Err(e) => {
            mem::vram_free(src, BYTES);
            return Err(e);
        }
    };
    let res = (|| {
        let mut rp = Program::new(gpu, rpc, LEGGI.get().0, LEGGI.get().1, 16)?;
        let mut lp = [0u8; 24];
        lp[0..8].copy_from_slice(&gpu.va_vram(src).to_le_bytes());
        lp[8..16].copy_from_slice(&gpu.va_vram(ob).to_le_bytes());
        lp[16..20].copy_from_slice(&((BYTES / 16) as u32).to_le_bytes());
        lp[20..24].copy_from_slice(&threads.to_le_bytes());
        let mut run = |gpu: &mut Gpu, rpc: &mut Rpc, n: usize| -> Result<u64, String> {
            let mut cmds: Vec<u32> = Vec::new();
            for _ in 0..n {
                cmds.extend_from_slice(&rp.launch(&lp, [GROUPS, 1, 1]));
                cmds.extend_from_slice(&canale::barrier());
            }
            gpu.run(rpc, &cmds)
        };
        run(gpu, rpc, 20)?;
        let mut best = 0.0f64;
        for _ in 0..4 {
            let us = run(gpu, rpc, 15)?.max(1);
            best = best.max(BYTES as f64 * 15.0 / us as f64 / 1000.0);
        }
        rp.free(gpu);
        Ok(best)
    })();
    mem::vram_free(src, BYTES);
    mem::vram_free(ob, threads as u64 * 4);
    if let Ok(g) = res {
        VRAM_GBS.store(g.to_bits(), core::sync::atomic::Ordering::Relaxed);
    }
    res
}
/// Righe per gruppo di matvec_q8 (256 thread, un warp per riga).
const MATVEC_ROWS_PER_GROUP: u32 = 8;
/// Domanda a blocchi: token per blocco e token per piastrella dei prodotti nei formati K
/// (NT dei programmi matmul_*).
pub const NB: usize = 64;
const NT: usize = 8;
/// Posti dei risultati parziali dell'attenzione della domanda a blocchi, per token e testa:
/// il pezzo da 256 posizioni c va nel posto c % posti (attn_part_b, attn_flash_b,
/// attn_combine*_b). Fino a 65 536 posizioni un posto per pezzo, come prima; oltre, ogni
/// gruppo dell'attenzione fa più pezzi e i parziali restano 256 (con Muse-Glimmer 136 MB
/// invece di 2,2 GB a un milione di posizioni).
const BATCH_SLOTS: usize = 256;
/// Passo "posti-N" (prove): al prossimo caricamento al massimo N posti (0 = BATCH_SLOTS).
/// Con pochi posti anche una domanda corta fa più pezzi per gruppo: il passo `modello`
/// confronta allora l'unione dei pezzi con il calcolo un token alla volta.
pub static SLOTS_TEST: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Byte di parametri (cbuf 0) e di QMD per lancio.
const PARAMS_SLOT: usize = 256;
const QMD_SLOT: usize = 512;

/// Programma compilato con NAK: codice nella VRAM, anello di posti per i parametri e i
/// QMD dei lanci (un lavoro non deve lanciarlo più volte dei posti).
pub(super) struct Program {
    code_pa: u64,
    code_len: u64,
    code_va: u64,
    template: &'static [u8],
    params: Buf,
    params_va: u64,
    qmds: Buf,
    qmds_va: u64,
    slots: usize,
    next: usize,
}

impl Program {
    pub fn new(gpu: &mut Gpu, rpc: &mut Rpc, code: &[u8], template: &'static [u8], slots: usize) -> Result<Program, String> {
        // Codice nella VRAM (con 1 KiB di zeri dopo, per le letture anticipate delle istruzioni).
        let code_len = (code.len() as u64 + 1024).next_multiple_of(256);
        let mut padded = alloc::vec![0u8; code_len as usize];
        padded[..code.len()].copy_from_slice(code);
        let code_pa = upload(gpu, rpc, &padded)?;
        let params = Buf::new((slots * PARAMS_SLOT) as u64)?;
        let qmds = Buf::new((slots * QMD_SLOT) as u64)?;
        let params_va = gpu.map_sys(&params)?;
        let qmds_va = gpu.map_sys(&qmds)?;
        Ok(Program {
            code_pa,
            code_len,
            code_va: gpu.va_vram(code_pa),
            template,
            params,
            params_va,
            qmds,
            qmds_va,
            slots,
            next: 0,
        })
    }

    /// Prepara un lancio con questi parametri (cbuf 0, al massimo 256 byte) e griglia;
    /// restituisce i comandi da mettere nel lavoro.
    pub fn launch(&mut self, params: &[u8], grid: [u32; 3]) -> [u32; 4] {
        let slot = self.next;
        self.next = (self.next + 1) % self.slots;
        self.params.put(slot * PARAMS_SLOT, &params[..params.len().min(PARAMS_SLOT)]);
        let q = canale::qmd(self.template, self.code_va, self.code_len, self.params_va + (slot * PARAMS_SLOT) as u64, grid);
        for (i, w) in q.iter().enumerate() {
            self.qmds.w32(slot * QMD_SLOT + i * 4, *w);
        }
        canale::launch(self.qmds_va + (slot * QMD_SLOT) as u64)
    }

    /// Restituisce la memoria (dopo che la GPU ha finito di usarlo).
    pub fn free(self, gpu: &mut Gpu) {
        gpu.vmm.unmap_4k(self.params_va, self.params.len);
        gpu.vmm.unmap_4k(self.qmds_va, self.qmds.len);
        crate::phys::free(self.params.pa, self.params.len);
        crate::phys::free(self.qmds.pa, self.qmds.len);
        mem::vram_free(self.code_pa, self.code_len);
    }
}

/// Copia dati nella VRAM (nuovo blocco dall'allocatore) passando da un buffer di appoggio
/// nella RAM di sistema e dal copy engine. Restituisce l'indirizzo fisico nella VRAM.
pub(super) fn upload(gpu: &mut Gpu, rpc: &mut Rpc, data: &[u8]) -> Result<u64, String> {
    let len = (data.len() as u64).max(1).next_multiple_of(256);
    let st = Buf::new(len)?;
    st.put(0, data);
    let res = (|| {
        let va = gpu.map_sys(&st)?;
        let pa = mem::vram_alloc(len, 0)?;
        if let Err(e) = gpu.copy(rpc, va, gpu.va_vram(pa), len) {
            mem::vram_free(pa, len);
            return Err(e);
        }
        Ok(pa)
    })();
    gpu.vmm.unmap_4k(VA_SYS + st.pa, st.len);
    crate::phys::free(st.pa, st.len);
    res
}

/// Legge `n` valori f32 dalla VRAM (copy engine verso un buffer nella RAM di sistema).
fn download_f32(gpu: &mut Gpu, rpc: &mut Rpc, pa: u64, n: usize) -> Result<Vec<f32>, String> {
    let len = (n as u64 * 4).next_multiple_of(256);
    let rb = Buf::new(len)?;
    let res = (|| {
        let va = gpu.map_sys(&rb)?;
        gpu.copy(rpc, gpu.va_vram(pa), va, len)?;
        crate::arch::cpu::clflush_range(rb.pa, len);
        Ok((0..n).map(|i| f32::from_bits(rb.r32(i * 4))).collect())
    })();
    gpu.vmm.unmap_4k(VA_SYS + rb.pa, rb.len);
    crate::phys::free(rb.pa, rb.len);
    res
}

/// Matrice Q8_0 nella VRAM, riordinata: valori int8 riga dopo riga (`qs`), scale f32 (`sc`).
pub(super) struct Q8Matrix {
    pub qs: u64,
    pub sc: u64,
    pub rows: u32,
    pub cols: u32,
}

impl Q8Matrix {
    /// Dai blocchi GGUF (34 byte: scala f16 + 32 valori int8).
    pub fn upload(gpu: &mut Gpu, rpc: &mut Rpc, gguf: &[u8], rows: usize, cols: usize) -> Result<Q8Matrix, String> {
        if cols % 32 != 0 || gguf.len() != rows * cols / 32 * 34 {
            return Err(format!("matrice Q8_0 {}x{}: dimensioni non valide", rows, cols));
        }
        let mut qs = alloc::vec![0u8; rows * cols];
        let mut sc = Vec::with_capacity(rows * cols / 32 * 4);
        for (i, blk) in gguf.chunks(34).enumerate() {
            qs[i * 32..(i + 1) * 32].copy_from_slice(&blk[2..34]);
            let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            sc.extend_from_slice(&d.to_le_bytes());
        }
        let qs_pa = upload(gpu, rpc, &qs)?;
        let sc_pa = match upload(gpu, rpc, &sc) {
            Ok(p) => p,
            Err(e) => {
                mem::vram_free(qs_pa, (qs.len() as u64).next_multiple_of(256));
                return Err(e);
            }
        };
        Ok(Q8Matrix { qs: qs_pa, sc: sc_pa, rows: rows as u32, cols: cols as u32 })
    }

    pub fn bytes(&self) -> u64 {
        let n = self.rows as u64 * self.cols as u64;
        n + n / 8
    }

    pub fn free(&self) {
        let n = self.rows as u64 * self.cols as u64;
        mem::vram_free(self.qs, n.next_multiple_of(256));
        mem::vram_free(self.sc, (n / 8).next_multiple_of(256));
    }

    /// Lancio di y = W x (x e y indirizzi fisici nella VRAM).
    fn matvec(&self, prog: &mut Program, gpu: &Gpu, x: u64, y: u64) -> [u32; 4] {
        let mut p = [0u8; 40];
        for (i, a) in [self.qs, self.sc, x, y].iter().enumerate() {
            p[i * 8..i * 8 + 8].copy_from_slice(&gpu.va_vram(*a).to_le_bytes());
        }
        p[32..36].copy_from_slice(&self.rows.to_le_bytes());
        p[36..40].copy_from_slice(&self.cols.to_le_bytes());
        prog.launch(&p, [self.rows.div_ceil(MATVEC_ROWS_PER_GROUP), 1, 1])
    }
}

// ---------------------------------------------------------------------------
// Passo "matvec"
// ---------------------------------------------------------------------------

/// Generatore pseudocasuale (xorshift) per i dati di prova.
struct Rnd(u64);

impl Rnd {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Matrice Q8_0 casuale nei blocchi GGUF (come la prova della GPU AMD).
    fn q8(&mut self, rows: usize, cols: usize) -> Vec<u8> {
        let mut w = alloc::vec![0u8; rows * cols / 32 * 34];
        for blk in w.chunks_mut(34) {
            let d = allm_llm::quant::f32_to_f16(((self.next() % 1000) as f32 + 1.0) * 1e-5);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            for q in blk[2..].iter_mut() {
                *q = self.next() as u8;
            }
        }
        w
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).collect()
    }
}

/// y = W x sulla CPU (riferimento), con la dequantizzazione del motore.
fn cpu_matvec(w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let rb = cols / 32 * 34;
    let mut row = alloc::vec![0f32; cols];
    (0..rows)
        .map(|r| {
            allm_llm::quant::dequant(GgmlType::Q8_0, &w[r * rb..(r + 1) * rb], &mut row);
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        })
        .collect()
}

/// Errore massimo relativo al valore più grande del vettore atteso, e valori fuori
/// tolleranza (1e-4; NaN compresi).
fn compare(got: &[f32], want: &[f32]) -> (f32, usize) {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let mut max = 0f32;
    let mut bad = 0;
    for (g, w) in got.iter().zip(want) {
        let e = (g - w).abs() / scale;
        if !(e <= 1e-4) {
            bad += 1;
        }
        max = if e.is_nan() { f32::INFINITY } else { max.max(e) };
    }
    (max, bad)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Passo "formati": prodotti Q2_K, Q3_K e IQ4_XS sulla GPU (blocchi allungati, x in Q8_K)
/// contro gli stessi prodotti della CPU, su matrici casuali.
pub(super) fn formats_test() -> Result<String, String> {
    use allm_llm::kquant::{self, Q8K};
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let (rows, cols) = (64usize, 2048usize);
    let nb = cols / 256;
    let mut r = Rnd(0x5eed_1234);
    let x = r.vec(cols);
    let mut q8 = Q8K::new(cols);
    q8.quantize(&x);
    let xq: Vec<u8> = q8.q.iter().map(|&v| v as u8).collect();
    let xs: Vec<u8> = q8.bsums.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect();
    let mut bufs: Vec<(u64, u64)> = Vec::new();
    let res = (|| {
        let mut up = |gpu: &mut Gpu, rpc: &mut Rpc, b: &[u8]| -> Result<u64, String> {
            let pa = upload(gpu, rpc, b)?;
            bufs.push((pa, (b.len() as u64).max(1).next_multiple_of(256)));
            Ok(pa)
        };
        let (xq_pa, xd_pa, xs_pa) = (up(gpu, rpc, &xq)?, up(gpu, rpc, &f32_bytes(&q8.d))?, up(gpu, rpc, &xs)?);
        let y_pa = up(gpu, rpc, &alloc::vec![0u8; rows * 4])?;
        let (stage_buf, stage_va) = sys_buf(gpu, STAGE)?;
        let mut st = Stager { buf: stage_buf, va: stage_va, bytes: 0 };
        let mut vram = VramSet(Vec::new());
        let mut parts = Vec::new();
        let mut worst = 0f32;
        for (ty, sb, d_off, dmin) in
            [(GgmlType::Q2K, 84usize, 80usize, true), (GgmlType::Q3K, 110, 108, false), (GgmlType::IQ4XS, 136, 0, false), (GgmlType::Q5K, 176, 0, true)]
        {
            let mut w: Vec<u8> = (0..rows * nb * sb).map(|_| r.next() as u8).collect();
            for b in 0..rows * nb {
                w[b * sb + d_off..b * sb + d_off + 2].copy_from_slice(&allm_llm::quant::f32_to_f16(0.01).to_le_bytes());
                if dmin {
                    w[b * sb + d_off + 2..b * sb + d_off + 4].copy_from_slice(&allm_llm::quant::f32_to_f16(0.003).to_le_bytes());
                }
            }
            let want: Vec<f32> = (0..rows)
                .map(|rw| {
                    let row = &w[rw * nb * sb..(rw + 1) * nb * sb];
                    match ty {
                        GgmlType::Q2K => kquant::dot_q2k(allm_llm::Simd::Scalar, row, &q8, nb),
                        GgmlType::Q3K => kquant::dot_q3k(allm_llm::Simd::Scalar, row, &q8, nb),
                        GgmlType::Q5K => kquant::dot_q5k(allm_llm::Simd::Scalar, row, &q8, nb),
                        _ => kquant::dot_iq4xs(allm_llm::Simd::Scalar, row, &q8, nb),
                    }
                })
                .collect();
            let t = Tensor { ty, rows, cols, data: &w };
            let m = upload_mat(gpu, rpc, &mut st, &mut vram, &t)?;
            let name = m.kind.kprog();
            let bins = &PROGRAMMI.iter().find(|p| p.0 == name).ok_or("programma mancante")?.1;
            let (code, tmpl) = bins.get();
            let mut prog = Program::new(gpu, rpc, code, tmpl, 4)?;
            let args = Args::new()
                .ptr(gpu.va_vram(m.qs))
                .ptr(gpu.va_vram(xq_pa))
                .ptr(gpu.va_vram(xd_pa))
                .ptr(gpu.va_vram(xs_pa))
                .ptr(gpu.va_vram(y_pa))
                .u(rows as u32)
                .u(cols as u32);
            let cmds = prog.launch(&args.0, [(rows / 8) as u32, 1, 1]);
            let run = gpu.run(rpc, &cmds);
            prog.free(gpu);
            run?;
            let got = download_f32(gpu, rpc, y_pa, rows)?;
            let (err, bad) = compare(&got, &want);
            worst = worst.max(err);
            parts.push(format!("{:?}: errore massimo {:.1e} (fuori tolleranza {})", ty, err, bad));
        }
        // Prodotti tensoriali della domanda a blocchi (32 token, ognuno con il suo x in Q8_K)
        // contro la CPU: 16 token per gruppo, 32 per gruppo, colonne in 4 pezzi.
        const NT32: usize = 32;
        let mut xq32: Vec<u8> = Vec::new();
        let mut xd32: Vec<f32> = Vec::new();
        let mut xs32: Vec<u8> = Vec::new();
        let mut q8s: Vec<Q8K> = Vec::new();
        for _ in 0..NT32 {
            let xt = r.vec(cols);
            let mut q = Q8K::new(cols);
            q.quantize(&xt);
            xq32.extend(q.q.iter().map(|&v| v as u8));
            xd32.extend_from_slice(&q.d);
            xs32.extend(q.bsums.iter().flat_map(|&v| (v as i32).to_le_bytes()));
            q8s.push(q);
        }
        let (xq_pa, xd_pa, xs_pa) = (up(gpu, rpc, &xq32)?, up(gpu, rpc, &f32_bytes(&xd32))?, up(gpu, rpc, &xs32)?);
        let y_pa = up(gpu, rpc, &alloc::vec![0u8; NT32 * rows * 4])?;
        let part_pa = up(gpu, rpc, &alloc::vec![0u8; 4 * NT32 * rows * 4])?;
        let cnt_pa = up(gpu, rpc, &alloc::vec![0u8; 1024])?;
        // (formato, byte per blocco da 256, posizione di d, minimi)
        for (ty, sb, d_off, dmin) in [
            (GgmlType::Q4K, 144usize, 0usize, true),
            (GgmlType::Q5K, 176, 0, true),
            (GgmlType::Q6K, 210, 208, false),
            (GgmlType::Q2K, 84, 80, true),
            (GgmlType::Q3K, 110, 108, false),
            (GgmlType::IQ4XS, 136, 0, false),
            (GgmlType::Q8_0, 272, 0, false),
        ] {
            let mut w: Vec<u8> = (0..rows * nb * sb).map(|_| r.next() as u8).collect();
            for b in 0..rows * nb {
                if ty == GgmlType::Q8_0 {
                    for k in 0..8 {
                        let o = b * sb + k * 34;
                        w[o..o + 2].copy_from_slice(&allm_llm::quant::f32_to_f16(0.01 + 0.001 * k as f32).to_le_bytes());
                    }
                    continue;
                }
                w[b * sb + d_off..b * sb + d_off + 2].copy_from_slice(&allm_llm::quant::f32_to_f16(0.01).to_le_bytes());
                if dmin {
                    w[b * sb + d_off + 2..b * sb + d_off + 4].copy_from_slice(&allm_llm::quant::f32_to_f16(0.003).to_le_bytes());
                }
            }
            let mut want = alloc::vec![0f32; NT32 * rows];
            for (t, q) in q8s.iter().enumerate() {
                for rw in 0..rows {
                    let row = &w[rw * nb * sb..(rw + 1) * nb * sb];
                    want[t * rows + rw] = match ty {
                        GgmlType::Q4K => kquant::dot_q4k(allm_llm::Simd::Scalar, row, q, nb),
                        GgmlType::Q5K => kquant::dot_q5k(allm_llm::Simd::Scalar, row, q, nb),
                        GgmlType::Q6K => kquant::dot_q6k(allm_llm::Simd::Scalar, row, q, nb),
                        GgmlType::Q2K => kquant::dot_q2k(allm_llm::Simd::Scalar, row, q, nb),
                        GgmlType::Q3K => kquant::dot_q3k(allm_llm::Simd::Scalar, row, q, nb),
                        GgmlType::IQ4XS => kquant::dot_iq4xs(allm_llm::Simd::Scalar, row, q, nb),
                        // Q8_0 con x in Q8_K: Σ d · Σ w·x · scala del blocco di x.
                        _ => row
                            .chunks(34)
                            .enumerate()
                            .map(|(k, blk)| {
                                let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                                let s: i32 = (0..32).map(|i| blk[2 + i] as i8 as i32 * q.q[k * 32 + i] as i32).sum();
                                d * s as f32 * q.d[k / 8]
                            })
                            .sum(),
                    };
                }
            }
            let t = Tensor { ty, rows, cols, data: &w };
            let m = upload_mat(gpu, rpc, &mut st, &mut vram, &t)?;
            let mut errs = Vec::new();
            for (t32, ks) in [(false, 1u32), (true, 1), (false, 4)] {
                let name = m.kind.tc_prog(t32).ok_or("formato senza prodotto tensoriale")?;
                let bins = &PROGRAMMI.iter().find(|p| p.0 == name).ok_or("programma mancante")?.1;
                let (code, tmpl) = bins.get();
                let mut prog = Program::new(gpu, rpc, code, tmpl, 4)?;
                let (part, cnt) = if ks > 1 { (gpu.va_vram(part_pa), gpu.va_vram(cnt_pa)) } else { (0, 0) };
                let mut args = Args::new()
                    .ptr(gpu.va_vram(m.qs))
                    .ptr(gpu.va_vram(xq_pa))
                    .ptr(gpu.va_vram(xd_pa))
                    .ptr(gpu.va_vram(xs_pa))
                    .ptr(gpu.va_vram(y_pa))
                    .u(rows as u32)
                    .u(cols as u32)
                    .u(ks)
                    .u(if t32 { 1 } else { 2 })
                    .ptr(part)
                    .ptr(cnt);
                if m.kind == Kind::Q8 {
                    args = args.ptr(gpu.va_vram(m.sc));
                }
                let cmds = prog.launch(&args.0, [if t32 { 1 } else { 2 }, (rows / 64) as u32, ks]);
                let run = gpu.run(rpc, &cmds);
                prog.free(gpu);
                run?;
                let got = download_f32(gpu, rpc, y_pa, NT32 * rows)?;
                let (err, bad) = compare(&got, &want);
                worst = worst.max(err);
                errs.push(format!("{}{} {:.1e}{}", if t32 { "32 token" } else { "16 token" }, if ks > 1 { " in 4 pezzi" } else { "" }, err, if bad > 0 { format!(" ({} fuori)", bad) } else { String::new() }));
            }
            parts.push(format!("tensoriale {:?}: {}", ty, errs.join(", ")));
        }
        vram.free();
        gpu.vmm.unmap_4k(st.va, st.buf.len);
        crate::phys::free(st.buf.pa, st.buf.len);
        if worst > 1e-3 {
            return Err(parts.join("; "));
        }
        Ok(parts.join("; "))
    })();
    for (pa, len) in bufs {
        mem::vram_free(pa, len);
    }
    res
}

/// Passo "matvec": prodotto matrice-vettore Q8_0 sulla GPU contro la CPU, catena di due
/// prodotti senza e con barriera, banda della VRAM con una matrice più grande della L2.
pub(super) fn matvec_test() -> Result<String, String> {
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let mut out: Vec<String> = Vec::new();
    let mut progs: Vec<Program> = Vec::new();
    for (_, b) in MATVEC_Q8.iter() {
        let (code, qmd) = b.get();
        match Program::new(gpu, rpc, code, qmd, 64) {
            Ok(p) => progs.push(p),
            Err(e) => {
                for p in progs {
                    p.free(gpu);
                }
                return Err(e);
            }
        }
    }
    let mut mats: Vec<Q8Matrix> = Vec::new();
    let mut vecs: Vec<(u64, u64)> = Vec::new();
    let res = (|| -> Result<(), String> {
        const N: usize = 4096;
        const BIG_ROWS: usize = 16384;
        let mut rnd = Rnd(0x1234_5678_9abc_def0);
        let (wa, wb, wc) = (rnd.q8(N, N), rnd.q8(N, N), rnd.q8(BIG_ROWS, N));
        let x = rnd.vec(N);
        let t_cpu = crate::arch::cpu::rdtsc();
        let want1 = cpu_matvec(&wa, N, N, &x);
        let want2 = cpu_matvec(&wb, N, N, &want1);
        let want3 = cpu_matvec(&wc, BIG_ROWS, N, &x);
        let cpu_ms = crate::arch::cpu::elapsed_us(t_cpu) / 1000;

        let t_up = crate::arch::cpu::rdtsc();
        for (w, rows) in [(&wa, N), (&wb, N), (&wc, BIG_ROWS)] {
            let m = Q8Matrix::upload(gpu, rpc, w, rows, N)?;
            mats.push(m);
        }
        let up_ms = crate::arch::cpu::elapsed_us(t_up) / 1000;
        let xv = upload(gpu, rpc, &f32_bytes(&x))?;
        vecs.push((xv, (N as u64 * 4).next_multiple_of(256)));
        let mut vram_vec = |n: usize| -> Result<u64, String> {
            let len = (n as u64 * 4).next_multiple_of(256);
            let pa = mem::vram_alloc(len, 0)?;
            vecs.push((pa, len));
            Ok(pa)
        };
        let (y1, y2, y3) = (vram_vec(N)?, vram_vec(N)?, vram_vec(BIG_ROWS)?);
        let nan = |gpu: &mut Gpu, rpc: &mut Rpc, pa: u64, n: usize| gpu.fill(rpc, gpu.va_vram(pa), n as u64 * 4, 0x7fc0_0000);
        out.push(format!(
            "matrici Q8_0 casuali {}x{}, {}x{} e {}x{} ({} MiB) nella VRAM in {} ms (riferimento sulla CPU {} ms)",
            N,
            N,
            N,
            N,
            BIG_ROWS,
            N,
            mats.iter().map(|m| m.bytes()).sum::<u64>() >> 20,
            up_ms,
            cpu_ms
        ));

        // 1. Un prodotto 4096x4096 (prima variante).
        let prog = &mut progs[0];
        nan(gpu, rpc, y1, N)?;
        let cmd = mats[0].matvec(prog, gpu, xv, y1);
        let us = gpu.run(rpc, &cmd)?;
        let (err, bad) = compare(&download_f32(gpu, rpc, y1, N)?, &want1);
        let msg = format!("y = A x {}x{}: {} us, errore massimo {:.1e}, valori fuori tolleranza {}", N, N, us, err, bad);
        if bad != 0 {
            return Err(msg);
        }
        out.push(msg);

        // 2. Catena y2 = B (A x) nello stesso lavoro, prima senza barriera (solo per vedere se
        // i lanci si sovrappongono), poi con la barriera.
        let mut chain = |gpu: &mut Gpu, rpc: &mut Rpc, with_barrier: bool| -> Result<(u64, f32, usize), String> {
            nan(gpu, rpc, y1, N)?;
            nan(gpu, rpc, y2, N)?;
            let mut cmds: Vec<u32> = Vec::new();
            cmds.extend_from_slice(&mats[0].matvec(prog, gpu, xv, y1));
            if with_barrier {
                cmds.extend_from_slice(&canale::barrier());
            }
            cmds.extend_from_slice(&mats[1].matvec(prog, gpu, y1, y2));
            let us = gpu.run(rpc, &cmds)?;
            let (err, bad) = compare(&download_f32(gpu, rpc, y2, N)?, &want2);
            Ok((us, err, bad))
        };
        let (us_nb, _, bad_nb) = chain(gpu, rpc, false)?;
        let (us_b, err_b, bad_b) = chain(gpu, rpc, true)?;
        let msg = format!(
            "catena B (A x): senza barriera {} valori sbagliati su {} ({} us){}; con la barriera {} us, errore massimo {:.1e}, fuori tolleranza {}",
            bad_nb,
            N,
            us_nb,
            if bad_nb != 0 { " (i lanci si sovrappongono: la barriera serve)" } else { "" },
            us_b,
            err_b,
            bad_b
        );
        if bad_b != 0 {
            return Err(msg);
        }
        out.push(msg);

        // 3. Banda: matrice da 72 MiB (più grande della L2 da 48 MiB), 10 lanci in un lavoro,
        // per ogni variante del programma.
        const REPS: usize = 10;
        let mut parts: Vec<String> = Vec::new();
        let mut wrong = false;
        for (v, prog) in progs.iter_mut().enumerate() {
            nan(gpu, rpc, y3, BIG_ROWS)?;
            let single = gpu.run(rpc, &mats[2].matvec(prog, gpu, xv, y3))?;
            let (err, bad) = compare(&download_f32(gpu, rpc, y3, BIG_ROWS)?, &want3);
            let mut cmds: Vec<u32> = Vec::new();
            for _ in 0..REPS {
                cmds.extend_from_slice(&mats[2].matvec(prog, gpu, xv, y3));
                cmds.extend_from_slice(&canale::barrier());
            }
            let us = gpu.run(rpc, &cmds)?;
            let per = us as f64 / REPS as f64;
            wrong |= bad != 0;
            parts.push(format!(
                "UNROLL {}: un lancio {} us, di fila {:.0} us = {:.0} GB/s (errore {:.1e}, fuori tolleranza {})",
                MATVEC_Q8[v].0,
                single,
                per,
                mats[2].bytes() as f64 / per / 1000.0,
                err,
                bad
            ));
        }
        // 4. Banda della VRAM con sole letture (i 64 MiB di valori di C), 10 lanci di fila.
        const GROUPS: u32 = 600;
        let threads = GROUPS * 256;
        let ob = mem::vram_alloc(threads as u64 * 4, 0)?;
        vecs.push((ob, threads as u64 * 4));
        let mut rp = Program::new(gpu, rpc, LEGGI.get().0, LEGGI.get().1, 16)?;
        let qs_bytes = mats[2].rows as u64 * mats[2].cols as u64;
        let mut lp = [0u8; 24];
        lp[0..8].copy_from_slice(&gpu.va_vram(mats[2].qs).to_le_bytes());
        lp[8..16].copy_from_slice(&gpu.va_vram(ob).to_le_bytes());
        lp[16..20].copy_from_slice(&((qs_bytes / 16) as u32).to_le_bytes());
        lp[20..24].copy_from_slice(&threads.to_le_bytes());
        let mut cmds: Vec<u32> = Vec::new();
        for _ in 0..REPS {
            cmds.extend_from_slice(&rp.launch(&lp, [GROUPS, 1, 1]));
            cmds.extend_from_slice(&canale::barrier());
        }
        let read = gpu.run(rpc, &cmds);
        progs.push(rp);
        let read_us = read? as f64 / REPS as f64;
        parts.push(format!(
            "sole letture di {} MiB: {:.0} us = {:.0} GB/s",
            qs_bytes >> 20,
            read_us,
            qs_bytes as f64 / read_us / 1000.0
        ));
        // 5. Carico continuo di circa 2 s (lavori da 50 prodotti): la GPU alza le frequenze
        // solo se resta occupata; banda del primo e dell'ultimo lavoro e stato P.
        let prog = &mut progs[1];
        let t_load = crate::arch::cpu::rdtsc();
        let mut jobs: Vec<f64> = Vec::new();
        while crate::arch::cpu::elapsed_us(t_load) < 2_000_000 && jobs.len() < 1000 {
            let mut cmds: Vec<u32> = Vec::new();
            for _ in 0..50 {
                cmds.extend_from_slice(&mats[2].matvec(prog, gpu, xv, y3));
                cmds.extend_from_slice(&canale::barrier());
            }
            let us = gpu.run(rpc, &cmds)?;
            jobs.push(mats[2].bytes() as f64 * 50.0 / us as f64 / 1000.0);
        }
        let best = jobs.iter().cloned().fold(0f64, f64::max);
        parts.push(format!(
            "carico continuo {} ms ({} lavori da 50 prodotti): primo {:.0} GB/s, ultimo {:.0} GB/s, migliore {:.0} GB/s, GPU poi in {}",
            crate::arch::cpu::elapsed_us(t_load) / 1000,
            jobs.len(),
            jobs.first().copied().unwrap_or(0.0),
            jobs.last().copied().unwrap_or(0.0),
            best,
            canale::pstate(rpc)
        ));
        let msg = format!(
            "y = C x {}x{} ({} MiB, GPU in {}): {}",
            BIG_ROWS,
            N,
            mats[2].bytes() >> 20,
            canale::pstate(rpc),
            parts.join(", ")
        );
        if wrong {
            return Err(msg);
        }
        out.push(msg);
        Ok(())
    })();
    for m in &mats {
        m.free();
    }
    for (pa, len) in vecs {
        mem::vram_free(pa, len);
    }
    for p in progs {
        p.free(gpu);
    }
    if !gpu.events.is_empty() {
        out.push(format!("eventi: {}", core::mem::take(&mut gpu.events).join(" | ")));
    }
    match res {
        Ok(()) => Ok(out.join("; ")),
        Err(e) => Err(if out.is_empty() { e } else { format!("{}; {}", out.join("; "), e) }),
    }
}

// ---------------------------------------------------------------------------
// Motore di inferenza (come amdgpu_llm.rs per la GPU AMD)
// ---------------------------------------------------------------------------
//
// I pesi passano dalla RAM di sistema alla VRAM con il copy engine, a blocchi da
// 64 MiB, nel formato adatto alla GPU (Q8_0 riordinata, Q6_K con blocchi da 224 byte,
// Q4_K e F16 come nel file). La lista dei lanci di un token (con una barriera dopo
// ognuno) si prepara una volta sola, con un QMD e un cbuf 0 per lancio: per ogni
// token la CPU scrive solo posizione e numero del token (`ctl`) e manda la lista.
// I logit arrivano direttamente nella RAM di sistema.

use allm_llm::model::{Model, Rope};
use allm_llm::quant::Tensor;

/// Domanda a blocchi con attn_flash_b (passi flash-0/flash-1, al prossimo caricamento).
pub static FLASH: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// attn_flash_b solo nei blocchi che arrivano almeno a questa posizione (passo flash-N,
/// per i confronti: misurato sul portatile, attn_flash_b è più veloce già a 480 posizioni,
/// 82 µs per strato con qwen3-14b contro ~240 di attn_part_b).
pub static FLASH_MIN: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(FLASH_MIN_DEFAULT);
pub const FLASH_MIN_DEFAULT: usize = 0;
/// Attenzione della domanda a blocchi con le unità tensoriali al posto di attn_flash_b
/// (passo tc-N, al prossimo caricamento): 0 = attn_flash_b, 1 = attn_tc_b a gruppi da 128
/// thread (64 domande), 2 = da 256 (128 domande).
pub static TC: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(1);
/// Prodotti Q4_K e Q6_K della domanda a blocchi con le unità tensoriali (matmul_q4k_tc con
/// int8, matmul_q6k_tc con f16) al posto di matmul_q4k_q8/matmul_q6k_q8 (passo
/// tcmm-0/tcmm-1, al prossimo caricamento).
pub static TC_MM: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// Attenzione di un token negli strati senza finestra con un gruppo per testa KV
/// (attn_gqa16_*: K e V letti una volta per le 16 teste di Q che li condividono, al massimo
/// GQA_SLOTS parziali per testa) al posto di attn_rope, dalla posizione GQA_FROM in poi (0 =
/// mai; passo gqa-N, vale subito). Prima conviene attn_rope: con pochi blocchi i gruppi per
/// testa KV sono troppo pochi per la GPU.
pub static GQA_FROM: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(4096);
/// Posti (gruppi) per testa KV di attn_gqa16 (passo gqa-posti-N, al prossimo caricamento; 0 =
/// automatico: 128 con le unità tensoriali, 2 gruppi da 4 warp per SM sulla 4090; 192 senza,
/// 3 gruppi da 8 warp per SM).
pub static GQA_SLOTS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// attn_gqa16 con le unità tensoriali (passo gqa-tc-0/gqa-tc-1, al prossimo caricamento).
pub static GQA_TC: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

impl Batch {
    /// Lista dei lanci per il blocco preparato: attn_part_b al posto di attn_flash_b se il
    /// blocco finisce prima di FLASH_MIN.
    fn launches(&self) -> Vec<Launch> {
        let mut v = self.cmds.clone();
        if self.last.load(core::sync::atomic::Ordering::Relaxed) < FLASH_MIN.load(core::sync::atomic::Ordering::Relaxed) {
            for &(i, l) in &self.alt {
                v[i] = l;
            }
        }
        v
    }
}

macro_rules! programma {
    ($nome:literal) => {
        ($nome, bins!($nome))
    };
}

/// Programmi del motore (tools/gpu-programmi-nvidia.sh).
static PROGRAMMI: [(&str, Bins); 71] = [
    // Attenzione a piastrelle della domanda a blocchi (K e V letti una volta per 32 domande).
    programma!("attn_flash_b_h128"),
    programma!("attn_flash_b_h128_kv8"),
    // La stessa con le unità tensoriali (64 o 128 domande per gruppo).
    programma!("attn_tc_b_h128"),
    programma!("attn_tc_b_h128_kv8"),
    programma!("attn_tc_b_h128_w256"),
    programma!("attn_tc_b_h128_kv8_w256"),
    // Domanda a blocchi con norme sul posto, cache a 8 bit (Muse-Glimmer e contesti lunghi).
    programma!("rms_scale_b"),
    programma!("qk_rope_b_kv8"),
    programma!("attn_part_b_h128_kv8"),
    programma!("attn_part_b_h64_kv8"),
    programma!("attn_part_b_kv8"),
    // Cache KV a 8 bit (contesti lunghi).
    programma!("attn_rope_h128_kv8"),
    programma!("attn_rope_h64_kv8"),
    programma!("attn_rope_kv8"),
    // Attenzione di un token con le 16 teste di Q di una testa KV insieme (Muse-Glimmer).
    programma!("attn_gqa16_h128"),
    programma!("attn_gqa16_h128_kv8"),
    // La stessa con le unità tensoriali (Q·Kᵀ e P·V con le mma, gruppi da 4 warp).
    programma!("attn_gqa16tc_h128"),
    programma!("attn_gqa16tc_h128_kv8"),
    // Formati Q2_K, Q3_K, IQ4_XS, Q5_K (kformati.glsl).
    programma!("matvec_q5k_q8"),
    programma!("matvec_q2k_q8"),
    programma!("matvec_q3k_q8"),
    programma!("matvec_iq4xs_q8"),
    // Muse-Glimmer: norme sul posto (dopo attenzione e FFN, embedding) e softcap dei logit.
    programma!("rms_scale"),
    programma!("logit_cap"),
    // Domanda a blocchi (un token per gl_WorkGroupID.y, prodotti K a piastrelle).
    programma!("matmul_q4k_q8"),
    programma!("matmul_q4k_tc"),
    programma!("matmul_q6k_tc"),
    programma!("matmul_q4k_tc_t32"),
    programma!("matmul_q6k_tc_t32"),
    programma!("matmul_q5k_tc"),
    programma!("matmul_q5k_tc_t32"),
    programma!("matmul_iq4xs_tc"),
    programma!("matmul_iq4xs_tc_t32"),
    programma!("matmul_q8_tc"),
    programma!("matmul_q8_tc_t32"),
    programma!("matmul_q2k_tc"),
    programma!("matmul_q2k_tc_t32"),
    programma!("matmul_q3k_tc"),
    programma!("matmul_q3k_tc_t32"),
    programma!("matmul_q6k_q8"),
    programma!("matvec_q8_b"),
    programma!("matvec_f16_b"),
    programma!("embed_q8_b"),
    programma!("embed_q4k_b"),
    programma!("embed_q6k_b"),
    programma!("add_rmsnorm_q8k_b"),
    programma!("swiglu_q8k_b"),
    programma!("swiglu_b"),
    programma!("attn_combine_q8k_b"),
    programma!("attn_combine_b"),
    programma!("add_b"),
    programma!("qk_rope_b"),
    programma!("attn_part_b_h128"),
    programma!("attn_part_b_h64"),
    programma!("attn_part_b"),
    programma!("attn_rope_h128"),
    programma!("attn_rope_h64"),
    programma!("attn_rope"),
    programma!("attn_combine_q8k"),
    programma!("add_rmsnorm_q8k"),
    programma!("swiglu_q8k"),
    programma!("attn_combine"),
    programma!("swiglu"),
    programma!("add"),
    programma!("embed_q8"),
    programma!("embed_q4k"),
    programma!("embed_q6k"),
    programma!("matvec_q4k_q8"),
    programma!("matvec_q6k_q8"),
    programma!("matvec_f16"),
    programma!("matvec_q8_u2"),
];

/// SHA-256 dei programmi del motore per il chip della GPU (nome, codice e QMD): con
/// programmi diversi la cache KV salvata sull'SSD non vale più.
pub fn programs_hash() -> [u8; 32] {
    let mut h = crate::sha256::Sha256::new();
    for (name, b) in PROGRAMMI.iter() {
        let (code, qmd) = b.get();
        h.update(name.as_bytes());
        h.update(&(code.len() as u64).to_le_bytes());
        h.update(code);
        h.update(qmd);
    }
    h.finish()
}

/// Codice di un programma nella VRAM.
struct Code {
    pa: u64,
    len: u64,
    va: u64,
    template: &'static [u8],
}

/// Parametri (cbuf 0) e QMD dei lanci di un token, nella RAM di sistema.
struct Arena {
    params: Buf,
    params_va: u64,
    qmds: Buf,
    qmds_va: u64,
    slots: usize,
    used: usize,
}

impl Arena {
    fn launch(&mut self, code: &Code, params: &[u8], grid: [u32; 3]) -> Result<[u32; 4], String> {
        if self.used == self.slots || params.len() > PARAMS_SLOT {
            return Err(String::from("troppi lanci (o parametri troppo grandi) per la lista di un token"));
        }
        let slot = self.used;
        self.used += 1;
        self.params.put(slot * PARAMS_SLOT, params);
        let q = canale::qmd(code.template, code.va, code.len, self.params_va + (slot * PARAMS_SLOT) as u64, grid);
        for (i, w) in q.iter().enumerate() {
            self.qmds.w32(slot * QMD_SLOT + i * 4, *w);
        }
        Ok(canale::launch(self.qmds_va + (slot * QMD_SLOT) as u64))
    }
}

/// Parametri di un programma con l'allineamento dei push constant std430
/// (indirizzi a 8 byte, poi valori da 4 byte); il secondo campo ricorda dove stanno gli
/// indirizzi (per rilocarli nelle copie per token della domanda a blocchi di Qwen4).
#[derive(Clone)]
struct Args(Vec<u8>, Vec<usize>);

impl Args {
    fn new() -> Args {
        Args(Vec::new(), Vec::new())
    }
    fn ptr(mut self, v: u64) -> Args {
        while self.0.len() % 8 != 0 {
            self.0.push(0);
        }
        self.1.push(self.0.len());
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn u(mut self, v: u32) -> Args {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f(self, v: f32) -> Args {
        self.u(v.to_bits())
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// Q8_0 riordinata: valori int8 riga dopo riga (`qs`), scale in f32 (`sc`).
    Q8,
    /// Q4_K nel formato GGUF (blocchi da 144 byte).
    Q4K,
    /// Q6_K con blocchi allargati a 224 byte.
    Q6K,
    /// F16 nel formato GGUF (righe di half).
    F16,
    /// Q2_K, Q3_K, IQ4_XS con i blocchi allungati a 96, 112 e 144 byte (letti a uvec4), Q5_K
    /// come nel file (176 byte).
    Q2K,
    Q3K,
    IQ4XS,
    Q5K,
}

impl Kind {
    /// Formati con x quantizzato in Q8_K.
    fn kq(self) -> bool {
        matches!(self, Kind::Q4K | Kind::Q6K | Kind::Q2K | Kind::Q3K | Kind::IQ4XS | Kind::Q5K)
    }
    /// Formati senza programmi a blocchi senza le unità tensoriali (domanda un token alla
    /// volta) né embedding.
    fn single_only(self) -> bool {
        !TC_MM.load(core::sync::atomic::Ordering::Relaxed) && matches!(self, Kind::Q2K | Kind::Q3K | Kind::IQ4XS | Kind::Q5K)
    }
    /// Nome del prodotto tensoriale della domanda a blocchi (32 token per gruppo con `t32`).
    fn tc_prog(self, t32: bool) -> Option<&'static str> {
        Some(match (self, t32) {
            (Kind::Q4K, false) => "matmul_q4k_tc",
            (Kind::Q4K, true) => "matmul_q4k_tc_t32",
            (Kind::Q6K, false) => "matmul_q6k_tc",
            (Kind::Q6K, true) => "matmul_q6k_tc_t32",
            (Kind::Q5K, false) => "matmul_q5k_tc",
            (Kind::Q5K, true) => "matmul_q5k_tc_t32",
            (Kind::IQ4XS, false) => "matmul_iq4xs_tc",
            (Kind::IQ4XS, true) => "matmul_iq4xs_tc_t32",
            (Kind::Q8, false) => "matmul_q8_tc",
            (Kind::Q8, true) => "matmul_q8_tc_t32",
            (Kind::Q2K, false) => "matmul_q2k_tc",
            (Kind::Q2K, true) => "matmul_q2k_tc_t32",
            (Kind::Q3K, false) => "matmul_q3k_tc",
            (Kind::Q3K, true) => "matmul_q3k_tc_t32",
            _ => return None,
        })
    }
    /// Prodotto per un token e x in Q8_K: nome del programma (formati K).
    fn kprog(self) -> &'static str {
        match self {
            Kind::Q4K => "matvec_q4k_q8",
            Kind::Q6K => "matvec_q6k_q8",
            Kind::Q2K => "matvec_q2k_q8",
            Kind::Q3K => "matvec_q3k_q8",
            Kind::Q5K => "matvec_q5k_q8",
            _ => "matvec_iq4xs_q8",
        }
    }
}

/// Copia in Q8_0 di una matrice (embedding nei formati senza programma di embedding).
fn q8_copy(t: &Tensor) -> Vec<u8> {
    let mut out = Vec::with_capacity(t.rows * t.cols / 32 * 34);
    let mut row = alloc::vec![0.0f32; t.cols];
    for r in 0..t.rows {
        t.dequant_row(r, &mut row);
        for blk in row.chunks(32) {
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&allm_llm::quant::f32_to_f16(d).to_le_bytes());
            for v in blk {
                let q = v * id;
                out.push((if q >= 0.0 { q + 0.5 } else { q - 0.5 }) as i32 as i8 as u8);
            }
        }
    }
    out
}

/// Byte allungati dei blocchi da 256 valori: (byte nel file, byte nella VRAM).
fn padded_block(ty: GgmlType) -> Option<(usize, usize)> {
    match ty {
        GgmlType::Q6K => Some((210, 224)),
        GgmlType::Q2K => Some((84, 96)),
        GgmlType::Q3K => Some((110, 112)),
        GgmlType::IQ4XS => Some((136, 144)),
        GgmlType::Q5K => Some((176, 176)),
        _ => None,
    }
}

/// Matrice nella VRAM (indirizzi fisici).
#[derive(Clone, Copy)]
struct Mat {
    kind: Kind,
    qs: u64,
    sc: u64,
    rows: u32,
    cols: u32,
}

/// Byte di appoggio per le copie verso la VRAM.
const STAGE: u64 = 64 << 20;

/// Copie verso la VRAM attraverso un buffer di appoggio nella RAM di sistema.
struct Stager {
    buf: Buf,
    va: u64,
    bytes: u64,
}

impl Stager {
    /// Scrive `total` byte a `dst` (VRAM): `fill(offset, pezzo)` prepara ogni pezzo, lungo
    /// un multiplo di `unit` byte.
    fn put_with(
        &mut self,
        gpu: &mut Gpu,
        rpc: &mut Rpc,
        dst: u64,
        total: usize,
        unit: usize,
        mut fill: impl FnMut(usize, &mut [u8]),
    ) -> Result<(), String> {
        let chunk = (STAGE as usize / unit) * unit;
        let mut off = 0;
        while off < total {
            let n = chunk.min(total - off);
            let st = unsafe { core::slice::from_raw_parts_mut(self.buf.pa as *mut u8, n) };
            fill(off, st);
            gpu.copy(rpc, self.va, gpu.va_vram(dst + off as u64), (n as u64).next_multiple_of(4))?;
            off += n;
        }
        self.bytes += total as u64;
        Ok(())
    }

    fn put(&mut self, gpu: &mut Gpu, rpc: &mut Rpc, dst: u64, data: &[u8]) -> Result<(), String> {
        self.put_with(gpu, rpc, dst, data.len(), 1, |off, st| st.copy_from_slice(&data[off..off + st.len()]))
    }
}

/// Memoria della GPU di un modello: blocchi della VRAM (liberati alla fine).
struct VramSet(Vec<(u64, u64)>);

impl VramSet {
    fn take(&mut self, len: u64) -> Result<u64, String> {
        let len = len.max(256).next_multiple_of(256);
        let pa = mem::vram_alloc(len, 0)?;
        self.0.push((pa, len));
        Ok(pa)
    }
    fn total(&self) -> u64 {
        self.0.iter().map(|b| b.1).sum()
    }
    fn free(&mut self) {
        for (pa, len) in self.0.drain(..) {
            mem::vram_free(pa, len);
        }
    }
}

/// Byte nella VRAM di una matrice nel formato della GPU (0 = formato non gestito).
fn mat_bytes(t: &Tensor) -> u64 {
    let n = (t.rows * t.cols) as u64;
    match t.ty {
        GgmlType::Q8_0 => n + n / 8,
        GgmlType::Q4K => n / 256 * 144,
        GgmlType::Q6K => n / 256 * 224,
        GgmlType::Q2K => n / 256 * 96,
        GgmlType::Q3K => n / 256 * 112,
        GgmlType::IQ4XS => n / 256 * 144,
        GgmlType::Q5K => n / 256 * 176,
        GgmlType::F16 if t.cols % 8 == 0 => n * 2,
        _ => 0,
    }
}

fn upload_mat(gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, t: &Tensor) -> Result<Mat, String> {
    let (rows, cols) = (t.rows, t.cols);
    let m = |kind, qs, sc| Mat { kind, qs, sc, rows: rows as u32, cols: cols as u32 };
    match t.ty {
        GgmlType::Q8_0 => {
            let nb = rows * cols / 32;
            let qs = vram.take((rows * cols) as u64)?;
            let sc = vram.take(nb as u64 * 4)?;
            // Valori int8: pezzi di blocchi interi (32 valori ciascuno).
            st.put_with(gpu, rpc, qs, rows * cols, 32, |off, out| {
                let b0 = off / 32;
                for (i, o) in out.chunks_mut(32).enumerate() {
                    let blk = &t.data[(b0 + i) * 34..(b0 + i) * 34 + 34];
                    o.copy_from_slice(&blk[2..34]);
                }
            })?;
            st.put_with(gpu, rpc, sc, nb * 4, 4, |off, out| {
                let b0 = off / 4;
                for (i, o) in out.chunks_mut(4).enumerate() {
                    let blk = &t.data[(b0 + i) * 34..];
                    let d = allm_llm::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    o.copy_from_slice(&d.to_le_bytes());
                }
            })?;
            Ok(m(Kind::Q8, qs, sc))
        }
        GgmlType::Q4K | GgmlType::F16 if t.ty == GgmlType::Q4K || cols % 8 == 0 => {
            let at = vram.take(t.data.len() as u64)?;
            st.put(gpu, rpc, at, t.data)?;
            Ok(m(if t.ty == GgmlType::Q4K { Kind::Q4K } else { Kind::F16 }, at, 0))
        }
        GgmlType::Q6K | GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS | GgmlType::Q5K if cols % 256 == 0 => {
            let (sb, db) = padded_block(t.ty).unwrap();
            let blocks = t.data.len() / sb;
            let at = vram.take(blocks as u64 * db as u64)?;
            st.put_with(gpu, rpc, at, blocks * db, db, |off, out| {
                let b0 = off / db;
                for (i, o) in out.chunks_mut(db).enumerate() {
                    o[..sb].copy_from_slice(&t.data[(b0 + i) * sb..(b0 + i) * sb + sb]);
                    o[sb..].fill(0);
                }
            })?;
            let kind = match t.ty {
                GgmlType::Q6K => Kind::Q6K,
                GgmlType::Q2K => Kind::Q2K,
                GgmlType::Q3K => Kind::Q3K,
                GgmlType::Q5K => Kind::Q5K,
                _ => Kind::IQ4XS,
            };
            Ok(m(kind, at, 0))
        }
        other => Err(format!("formato {:?} non ancora supportato sulla GPU NVIDIA (Q8_0, Q4_K, Q6_K, F16)", other)),
    }
}

/// Copia del modello sulla GPU NVIDIA, pronta per i token.
pub struct NvModel {
    /// Lanci di un token e barriera dopo ciascuno (se serve).
    cmds: Vec<Launch>,
    ctl: Buf,
    logits: Buf,
    /// Logit scritti dalla GPU nella VRAM (indirizzo virtuale), copiati poi in `logits`.
    logits_vram: u64,
    /// Posti dei QMD dell'attenzione di un token (griglia aggiornata a ogni token), con la
    /// finestra dello strato (0 = tutte le posizioni), i gruppi per blocco da 256 posizioni
    /// (teste di Q con attn_rope, teste KV con attn_gqa16) e i blocchi al massimo (0 =
    /// tutti; attn_gqa16: i posti).
    attn_slots: Vec<(usize, usize, usize, usize)>,
    /// Lanci alternativi (posizione nella lista, lancio) dalla posizione GQA_FROM:
    /// attn_gqa16 e la sua attn_combine al posto di attn_rope e attn_combine.
    alt: Vec<(usize, Launch)>,
    arena: Arena,
    codes: Vec<Code>,
    vram: VramSet,
    n_vocab: usize,
    n_embd: usize,
    /// Modello diviso: stato residuo calcolato dalla CPU (RAM di sistema) e sua copia
    /// nella VRAM (indirizzo virtuale), da cui partono gli strati della GPU.
    xin: Option<Buf>,
    x_vram: u64,
    /// Lanci iniziali della ricerca dell'embedding (saltati quando l'ingresso arriva da
    /// `forward_x`, per esempio un vettore d'immagine).
    embed_cmds: usize,
    pub ctx: usize,
    pub n_layer: usize,
    /// Strati da `first_layer` in poi sulla GPU; prima (ed embedding) sulla CPU.
    pub first_layer: usize,
    pub cpu_embed: bool,
    pub vram_bytes: u64,
    pub upload_ms: u64,
    pub dispatches: usize,
    /// Domanda a blocchi (None: un token alla volta, il motivo in `batch_note`).
    batch: Option<Batch>,
    pub batch_note: String,
    /// Blocco mandato con `batch_x_start` e non ancora aspettato (numero del lavoro + 1).
    pending: core::sync::atomic::AtomicU64,
    /// Cache KV a 8 bit (contesti lunghi).
    pub kv8: bool,
    /// Copia degli anelli degli strati a finestra (None se non ci sono anelli).
    ring_snap: Option<RingSnap>,
    /// Appoggio per le posizioni degli strati senza anello sovrascritte da una domanda di
    /// passaggio (None se il modello non sta tutto sulla GPU).
    side: Option<SideSave>,
    /// Cache KV degli strati senza anello per il salvataggio sull'SSD: per strato e parte (K,
    /// V e le loro scale) indirizzo virtuale della posizione 0 e byte per posizione (vuoto se
    /// il modello non sta tutto sulla GPU).
    kv_parts: Vec<(u64, u64)>,
    /// Strati da `first_layer` a `end_layer - 1` (`n_layer` con l'uscita).
    pub end_layer: usize,
    /// Tappa in mezzo di un modello diviso fra i PC del cluster (`end_layer` < `n_layer`):
    /// niente uscita, lo stato residuo dopo l'ultimo strato si copia qui (RAM di sistema) dalla
    /// VRAM (indirizzo virtuale).
    mid: Option<(Buf, u64)>,
}

/// Posizioni della cache KV degli strati senza anello salvate nella RAM di sistema prima
/// che una domanda di passaggio (OpenCode: titolo della sessione) le sovrascriva, e rimesse
/// a posto dopo: la conversazione lunga resta nella cache.
struct SideSave {
    buf: Buf,
    va: u64,
    /// Posizioni che entrano nell'appoggio.
    cap: usize,
    /// Per strato e parte (K, V e le loro scale): indirizzo virtuale della posizione 0,
    /// byte per posizione, spostamento nell'appoggio.
    parts: Vec<(u64, u64, u64)>,
}

/// Al massimo tante posizioni salvate per una domanda di passaggio (e al massimo
/// SIDE_BYTES di RAM).
const SIDE_MAX: usize = 8192;
const SIDE_BYTES: u64 = 512 << 20;

/// Copia degli anelli della cache KV degli strati a finestra nella RAM di sistema, fatta
/// alla fine di ogni domanda: la richiesta successiva può ripartire da lì anche se la
/// generazione (o la risposta resa in modo diverso dal client) ha sovrascritto le posizioni
/// più vecchie dell'anello. Gli anelli stanno all'inizio di kc, vc (e delle scale con la
/// cache a 8 bit): una copia per zona.
struct RingSnap {
    buf: Buf,
    va: u64,
    /// (indirizzo virtuale nella VRAM, spostamento nella copia, byte).
    parts: Vec<(u64, u64, u64)>,
    /// Posizioni dell'anello.
    ring: usize,
}

/// VRAM da lasciare libera al caricamento del prossimo modello di testo (modulo visivo).
pub(crate) static VRAM_RESERVE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// VRAM occupata dal modello caricato (per la pagina).
pub(super) static MODEL_VRAM: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

impl Drop for NvModel {
    fn drop(&mut self) {
        MODEL_VRAM.store(0, core::sync::atomic::Ordering::Relaxed);
        self.vram.free();
        for c in &self.codes {
            mem::vram_free(c.pa, c.len);
        }
        let mut sys: Vec<&Buf> = alloc::vec![&self.ctl, &self.logits, &self.arena.params, &self.arena.qmds];
        if let Some(b) = &self.xin {
            sys.push(b);
        }
        if let Some((b, _)) = &self.mid {
            sys.push(b);
        }
        if let Some(r) = &self.ring_snap {
            sys.push(&r.buf);
        }
        if let Some(s) = &self.side {
            sys.push(&s.buf);
        }
        if let Some(b) = &mut self.batch {
            b.vram.free();
        }
        if let Some(b) = &self.batch {
            sys.extend([&b.ctl, &b.arena.params, &b.arena.qmds, &b.xin]);
            if let Some((o, _)) = &b.xout {
                sys.push(o);
            }
        }
        if let Some(gpu) = GPU.lock().as_mut() {
            for b in &sys {
                gpu.vmm.unmap_4k(VA_SYS + b.pa, b.len);
            }
        }
        for b in &sys {
            crate::phys::free(b.pa, b.len);
        }
    }
}

/// Il canale di calcolo è pronto (passo "calcolo" fatto): si possono caricare modelli.
pub fn ready() -> bool {
    GPU.lock().is_some() && canale::CHANNEL_OK.load(core::sync::atomic::Ordering::SeqCst)
}

fn sys_buf(gpu: &mut Gpu, len: u64) -> Result<(Buf, u64), String> {
    let b = Buf::new(len)?;
    match gpu.map_sys(&b) {
        Ok(va) => Ok((b, va)),
        Err(e) => {
            crate::phys::free(b.pa, b.len);
            Err(e)
        }
    }
}

/// Buffer nella RAM di sistema visibile alla GPU (conversazioni messe da parte): indirizzo
/// fisico, lunghezza e indirizzo virtuale della GPU.
pub fn conv_buf(len: u64) -> Result<(u64, u64, u64), String> {
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
    let (b, va) = sys_buf(gpu, len)?;
    Ok((b.pa, b.len, va))
}

/// Libera un buffer di `conv_buf`.
pub fn conv_buf_free(pa: u64, len: u64) {
    if let Some(gpu) = GPU.lock().as_mut() {
        gpu.vmm.unmap_4k(VA_SYS + pa, len);
    }
    crate::phys::free(pa, len);
}

/// Limite di strati sulla GPU per le prove (0 = automatico), dal passo "strati-N".
pub(super) static MAX_LAYERS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
/// Primo strato che la GPU può prendere (0 = nessun limite): la parte di un modello diviso
/// fra i PC del cluster comincia al confine scelto (`ai::parte`).
pub static MIN_FIRST: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Byte nella VRAM di uno strato senza la cache KV (`None` se un formato non è gestito).
fn layer_bytes(l: &allm_llm::model::Layer) -> Option<u64> {
    let mut n = 0;
    for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter().chain(l.attn_gate.as_ref()) {
        let b = mat_bytes(w);
        if b == 0 {
            return None;
        }
        // Granularità dell'allocatore (64 KiB per blocco, due blocchi per Q8_0).
        n += b + (128 << 10);
    }
    let vecs = l.attn_norm.len()
        + l.ffn_norm.len()
        + l.attn_post_norm.as_ref().map_or(0, |v| v.len())
        + l.ffn_post_norm.as_ref().map_or(0, |v| v.len())
        + [&l.q_norm, &l.k_norm, &l.q_bias, &l.k_bias, &l.v_bias].iter().map(|v| v.as_ref().map_or(0, |v| v.len())).sum::<usize>();
    Some(n + vecs as u64 * 4 + (7 << 16))
}

/// Come dividere il modello: primo strato sulla GPU e contesto. Se tutto il modello ci
/// sta con almeno 4096 posizioni (o il contesto voluto, se è minore), va tutto sulla GPU
/// con il contesto più grande che entra, fino a quello voluto; altrimenti la GPU prende
/// gli ultimi strati che ci stanno e l'uscita, la CPU l'embedding e i primi strati, con al
/// massimo 8192 posizioni (più strati sulla GPU) salvo un contesto chiesto (`exact`).
/// Posizioni in più nell'anello oltre la finestra e il blocco: una richiesta nuova si può
/// riprendere (dall'anello vivo, dalla sua copia o dall'SSD) solo se diverge al massimo
/// `anello − finestra` posizioni prima della fine della conversazione in cache. Con 256 di
/// margine (finestra + NB arrotondati) una risposta di OpenCode di 915 token con una chiamata
/// a uno strumento faceva rielaborare da capo 480 722 token (01/01/2027): il client riscrive
/// l'ultimo turno in modo diverso da come era nella domanda.
const RING_MARGIN: usize = 2048;

/// Posizioni dell'anello della cache degli strati a finestra (0 = niente anello): la finestra
/// più un blocco della domanda a blocchi (i suoi NB token scrivono K e V prima
/// dell'attenzione e non devono coprire le posizioni più vecchie della finestra dei primi)
/// più `RING_MARGIN`, arrotondata a 256.
fn ring_len(c: &allm_llm::model::Config) -> usize {
    if c.swa > 0 { (c.swa + NB + RING_MARGIN).next_multiple_of(256) } else { 0 }
}

/// Il modello ha la domanda a blocchi sulla GPU NVIDIA (tutti i formati hanno programmi a
/// piastrelle).
fn batch_capable(m: &Model) -> bool {
    // Con le unità tensoriali tutti i formati hanno programmi a blocchi.
    let tc = TC_MM.load(core::sync::atomic::Ordering::Relaxed);
    let single = |t: &Tensor| !tc && matches!(t.ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS | GgmlType::Q5K);
    let any_single = single(&m.output)
        || m.layers.iter().any(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter().chain(l.attn_gate.as_ref()).any(single));
    !any_single
}

/// Divisione scelta: primo strato sulla GPU, contesto, cache KV a 8 bit.
struct NvPlan {
    first: usize,
    ctx: usize,
    kv8: bool,
}

fn plan(m: &Model, ctx: usize, exact: bool, free: u64, end: usize) -> Result<NvPlan, String> {
    let c = &m.cfg;
    let n = c.n_layer;
    // Margine per programmi, buffer di lavoro, tabelle e frammentazione.
    let avail = free.saturating_sub(256 << 20);
    let tied = m.tied;
    // L'embedding in Q2_K, Q3_K, IQ4_XS o Q5_K va nella VRAM come copia in Q8_0 (vedi
    // `build_inner`), anche come uscita se le matrici sono legate.
    let q8 = matches!(m.tok_embd.ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS | GgmlType::Q5K);
    let n_embd_vals = (m.tok_embd.rows * m.tok_embd.cols) as u64;
    let embd_bytes = if q8 { n_embd_vals + n_embd_vals / 8 } else { mat_bytes(&m.tok_embd) };
    let out_w = if tied { embd_bytes } else { mat_bytes(&m.output) } + (64 << 10);
    let embd_w = if tied { Some(0) } else { Some(embd_bytes).filter(|&b| b > 0) };
    let layers: Vec<Option<u64>> = m.layers.iter().map(layer_bytes).collect();
    let kv_dim = (c.n_head_kv * c.head_dim) as u64;
    // K e V per strato e posizione: f16, oppure int8 con una scala f32 ogni 32 valori.
    let kv_pos = kv_dim * 2 * 2;
    let kv_pos8 = kv_dim * 2 + kv_dim / 32 * 4 * 2;
    let batch = batch_capable(m);
    // Per posizione fuori dagli strati: tabella RoPE e risultati parziali dell'attenzione di
    // un token (o e massimo/somma per pezzo da 256). Quelli dei NB token della domanda a
    // blocchi sono al massimo BATCH_SLOTS pezzi: un costo fisso.
    let pos_fixed = (c.head_dim * 4 + (c.n_head * c.head_dim * 4 + c.n_head * 8) / 256 + 16) as u64;
    let batch_parts = if batch { (NB * BATCH_SLOTS * (c.n_head * c.head_dim * 4 + c.n_head * 8)) as u64 } else { 0 };
    let max_layers = match MAX_LAYERS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => n,
        k => k.min(n),
    };
    // Parte di un modello diviso fra i PC del cluster: niente strati prima del confine.
    let max_layers = max_layers.min(n - MIN_FIRST.load(core::sync::atomic::Ordering::Relaxed).min(n - 1));
    let want = (ctx / 256 * 256).max(256);
    // Strati a finestra: anello di posizioni fisso; gli altri crescono con il contesto.
    let ring = ring_len(c) as u64;
    let n_ring = (0..n).filter(|&l| c.is_swa(l)).count() as u64;
    // Tappa in mezzo di un modello diviso fra i PC (strati prima di `end`, niente uscita): il
    // contesto è quello già scelto con l'altro PC; la GPU prende gli ultimi strati prima del
    // confine che entrano, con l'embedding se entra tutto. La domanda a blocchi ha i parziali
    // dell'attenzione dei NB token (al massimo BATCH_SLOTS pezzi da 256 posizioni).
    if end < n {
        let pieces = (want / 256).clamp(1, BATCH_SLOTS);
        let bparts = if batch { (NB * pieces * (c.n_head * c.head_dim * 4 + c.n_head * 8)) as u64 } else { 0 };
        let mut used = want as u64 * pos_fixed + bparts;
        let mut first = end;
        let min_first = MIN_FIRST.load(core::sync::atomic::Ordering::Relaxed);
        for l in (min_first.min(end)..end).rev() {
            let Some(w) = layers[l] else { break };
            let slots = if c.is_swa(l) && ring > 0 { (want as u64).min(ring) } else { want as u64 };
            let mut need = w + slots * kv_pos;
            if l == 0 {
                need += embd_bytes + (64 << 10);
            }
            if end - l > max_layers || used + need > avail {
                break;
            }
            used += need;
            first = l;
        }
        if first == end {
            return Err(format!("nessuno strato prima del confine entra nella VRAM ({} MiB liberi)", free >> 20));
        }
        return Ok(NvPlan { first, ctx: want, kv8: false });
    }
    if let (Some(ew), true, true) = (embd_w, layers.iter().all(|l| l.is_some()), max_layers == n) {
        let w = ew + out_w + layers.iter().map(|l| l.unwrap()).sum::<u64>() + batch_parts;
        let fit = |kvp: u64| {
            let per_pos = (n as u64 - n_ring) * kvp + pos_fixed;
            ((avail.saturating_sub(w + n_ring * ring * kvp) / per_pos) as usize).min(want) / 256 * 256
        };
        let ctx_full = fit(kv_pos);
        // A 8 bit solo se a 16 il contesto voluto non entra.
        if ctx_full < want && c.head_dim % 32 == 0 {
            let ctx8 = fit(kv_pos8);
            if ctx8 > ctx_full && ctx8 >= want.min(4096) {
                return Ok(NvPlan { first: 0, ctx: ctx8, kv8: true });
            }
        }
        if ctx_full >= want.min(4096) {
            return Ok(NvPlan { first: 0, ctx: ctx_full, kv8: false });
        }
    }
    let want = if exact { want } else { want.min(8192) };
    let mut used = out_w + want as u64 * pos_fixed;
    let mut first = n;
    for l in (0..n).rev() {
        let Some(w) = layers[l] else { break };
        let slots = if c.is_swa(l) && ring > 0 { (want as u64).min(ring) } else { want as u64 };
        let need = w + slots * kv_pos;
        if n - l > max_layers || used + need > avail {
            break;
        }
        used += need;
        first = l;
    }
    if first == n {
        return Err(format!("il modello non entra nella VRAM nemmeno in parte ({} MiB liberi)", free >> 20));
    }
    Ok(NvPlan { first, ctx: want, kv8: false })
}

/// Strati che la GPU prenderebbe finendo allo strato `end` escluso (con l'uscita se `end` =
/// n_layer), non prima di `MIN_FIRST`, con il contesto `ctx`: conti del piano senza caricare
/// niente (per dividere un modello fra i PC del cluster). 0 se non entra niente.
pub fn capacity(m: &Model, ctx: usize, end: usize) -> usize {
    let free = mem::VRAM.lock().as_ref().map_or(0, |v| v.free_total()).saturating_sub(VRAM_RESERVE.load(core::sync::atomic::Ordering::Relaxed));
    let end = end.min(m.cfg.n_layer);
    match plan(m, ctx, true, free, end) {
        Ok(p) => end - p.first.min(end),
        Err(_) => 0,
    }
}

/// Strati che entrano nella VRAM libera dal primo (con l'embedding, senza l'uscita), al
/// massimo n_layer − 1: dove mettere il confine di un modello diviso fra i PC del cluster
/// quando questa GPU fa la tappa in mezzo (stessi conti di `plan`).
pub fn mid_layers(m: &Model, ctx: usize) -> usize {
    let c = &m.cfg;
    let n = c.n_layer;
    let free = mem::VRAM.lock().as_ref().map_or(0, |v| v.free_total()).saturating_sub(VRAM_RESERVE.load(core::sync::atomic::Ordering::Relaxed));
    let avail = free.saturating_sub(256 << 20);
    let q8 = matches!(m.tok_embd.ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS | GgmlType::Q5K);
    let n_embd_vals = (m.tok_embd.rows * m.tok_embd.cols) as u64;
    let embd_bytes = if q8 { n_embd_vals + n_embd_vals / 8 } else { mat_bytes(&m.tok_embd) };
    let kv_pos = (c.n_head_kv * c.head_dim) as u64 * 2 * 2;
    let pos_fixed = (c.head_dim * 4 + (c.n_head * c.head_dim * 4 + c.n_head * 8) / 256 + 16) as u64;
    let want = (ctx / 256 * 256).max(256);
    let pieces = (want / 256).clamp(1, BATCH_SLOTS);
    let bparts = if batch_capable(m) { (NB * pieces * (c.n_head * c.head_dim * 4 + c.n_head * 8)) as u64 } else { 0 };
    let ring = ring_len(c) as u64;
    let max_layers = match MAX_LAYERS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => n,
        k => k.min(n),
    };
    let mut used = want as u64 * pos_fixed + bparts + embd_bytes + (64 << 10);
    let mut k = 0;
    for l in 0..n - 1 {
        let Some(w) = layer_bytes(&m.layers[l]) else { break };
        let slots = if c.is_swa(l) && ring > 0 { (want as u64).min(ring) } else { want as u64 };
        let need = w + slots * kv_pos;
        if l + 1 > max_layers || used + need > avail {
            break;
        }
        used += need;
        k = l + 1;
    }
    k
}

/// Carica i pesi nella VRAM e prepara la lista dei lanci di un token. Se il modello non
/// ci sta tutto, la GPU prende gli ultimi strati e l'uscita (`first_layer`, `cpu_embed`).
pub fn load(m: &Model, ctx: usize, exact: bool) -> Result<NvModel, String> {
    load_range(m, ctx, exact, m.cfg.n_layer)
}

/// Come `load`, solo con gli strati prima di `end` (tappa in mezzo di un modello diviso fra
/// i PC del cluster, se `end` < n_layer: niente uscita, restituisce lo stato residuo con
/// `forward_state` e `batch_states`).
pub fn load_range(m: &Model, ctx: usize, exact: bool, end: usize) -> Result<NvModel, String> {
    let t0 = crate::arch::cpu::rdtsc();
    let c = &m.cfg;
    let end = end.clamp(1, c.n_layer);
    if c.head_dim > 128
        || c.head_dim % 8 != 0
        || c.n_embd % 256 != 0
        || c.n_ff % 256 != 0
        || (c.n_head * c.head_dim) % 256 != 0
        || c.n_head % c.n_head_kv != 0
    {
        return Err(String::from("dimensioni del modello non gestite sulla GPU NVIDIA"));
    }
    for t in [&m.tok_embd, &m.output] {
        if mat_bytes(t) == 0 {
            return Err(format!("formato {:?} non ancora supportato sulla GPU NVIDIA", t.ty));
        }
    }
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (passo calcolo)")?;
    // Contesto: multiplo di 256 (blocchi dell'attenzione), secondo la VRAM libera.
    // Senza la VRAM riservata al modulo visivo (se il modello ne ha uno).
    let free = mem::VRAM.lock().as_ref().map_or(0, |v| v.free_total()).saturating_sub(VRAM_RESERVE.load(core::sync::atomic::Ordering::Relaxed));
    let NvPlan { first, ctx, kv8 } = plan(m, ctx, exact, free, end)?;
    let mut vram = VramSet(Vec::new());
    let mut codes: Vec<Code> = Vec::new();
    let mut bufs: Vec<Buf> = Vec::new();
    let res = build(m, ctx, first, end, kv8, gpu, rpc, &mut vram, &mut codes, &mut bufs);
    match res {
        Ok(mut b) => Ok(NvModel {
            logits_vram: b.logits_vram,
            attn_slots: b.attn_slots,
            alt: core::mem::take(&mut b.alt),
            cmds: b.cmds,
            ctl: b.ctl,
            logits: b.logits,
            arena: b.arena,
            xin: b.xin,
            x_vram: b.x_vram,
            embed_cmds: b.embed_cmds,
            codes,
            vram_bytes: {
                let total = vram.total() + b.batch.as_ref().map_or(0, |b| b.vram.total());
                MODEL_VRAM.store(total, core::sync::atomic::Ordering::Relaxed);
                total
            },
            batch: b.batch.take(),
            batch_note: core::mem::take(&mut b.batch_note),
            pending: core::sync::atomic::AtomicU64::new(0),
            ring_snap: b.ring_snap.take(),
            side: b.side.take(),
            kv_parts: core::mem::take(&mut b.kv_parts),
            end_layer: end,
            mid: b.mid.take(),
            kv8,
            vram,
            n_vocab: m.output.rows,
            n_embd: c.n_embd,
            ctx,
            n_layer: c.n_layer,
            first_layer: first,
            cpu_embed: first > 0,
            upload_ms: crate::arch::cpu::elapsed_us(t0) / 1000,
            dispatches: b.dispatches,
        }),
        Err(e) => {
            vram.free();
            for c in &codes {
                mem::vram_free(c.pa, c.len);
            }
            for b in &bufs {
                gpu.vmm.unmap_4k(VA_SYS + b.pa, b.len);
                crate::phys::free(b.pa, b.len);
            }
            Err(e)
        }
    }
}

/// Risultato della preparazione del modello sulla GPU.
/// Pesi e buffer di uno strato, per la lista dei lanci della domanda a blocchi.
struct LayerG {
    /// wq, wk, wv, wo, w_gate, w_up, w_down.
    w: [Mat; 7],
    attn_norm: u64,
    ffn_norm: u64,
    /// Pesi della norma per testa di Q e K (indirizzi virtuali; 0 se il modello non li ha).
    qn: u64,
    kn: u64,
    /// Bias di Q, K, V (indirizzo fisico e lunghezza).
    bias: [Option<(u64, u32)>; 3],
    /// Cache K e V dello strato (indirizzi virtuali) e scale della cache a 8 bit (0: f16).
    kc: u64,
    vc: u64,
    ksc: u64,
    vsc: u64,
    /// Muse-Glimmer: gate sigmoide dell'attenzione, norme dopo attenzione e FFN (indirizzi
    /// fisici, 0 = niente), anello e finestra della cache, RoPE sì/no.
    gate: Option<Mat>,
    post_attn: u64,
    post_ffn: u64,
    ring: u32,
    win: u32,
    rope_on: bool,
}

/// Lista dei lanci di un blocco di NB token (domanda a blocchi): i token di un blocco non
/// pieno stanno negli ultimi posti, così l'ultimo token è sempre nel posto NB - 1.
struct Batch {
    cmds: Vec<Launch>,
    /// Il primo lancio è l'embedding (no nei modelli divisi: solo `forward_batch_x`).
    embed: bool,
    /// Contatori dei prodotti con le colonne divise (indirizzo virtuale, byte): da azzerare
    /// una volta dopo la costruzione (poi li rimette a zero l'ultimo gruppo di ogni lancio).
    zero: Vec<(u64, u64)>,
    /// Da qui: norma finale e logit dell'ultimo posto (solo nell'ultimo blocco).
    logits_from: usize,
    arena: Arena,
    /// Controllo: posizione del primo token, primo posto usato, posizione dell'ultimo, 0,
    /// poi i token dei posti.
    ctl: Buf,
    /// Posti dei QMD di attn_part_b/attn_flash_b (griglia secondo l'ultima posizione del
    /// blocco) con la finestra dello strato (0 = tutte le posizioni)
    /// e le teste nella griglia (n_head per attn_part_b, n_head_kv per attn_flash_b).
    attn_slots: Vec<(usize, usize, usize)>,
    /// Lanci di attn_flash_b (posto nella lista) e il lancio di attn_part_b da usare al
    /// loro posto nei blocchi che finiscono prima di `FLASH_MIN` posizioni (pochi blocchi
    /// da 256: attn_flash_b avrebbe troppo pochi gruppi).
    alt: Vec<(usize, Launch)>,
    /// Ultima posizione del blocco preparato (`set_batch`).
    last: core::sync::atomic::AtomicUsize,
    /// Posti dei parziali dell'attenzione per token e testa (pezzi da 256 posizioni, al
    /// massimo BATCH_SLOTS): i gruppi in x non sono mai più dei posti.
    pslots: usize,
    vram: VramSet,
    /// Ingresso da vettori (immagini): NB vettori nella RAM di sistema, copiati nella VRAM
    /// al posto del lancio dell'embedding (il primo della lista).
    xin: Buf,
    x_vram: u64,
    /// Tappa in mezzo: stati residui finali dei NB posti (RAM di sistema) e dove stanno nella
    /// VRAM (indirizzo virtuale).
    xout: Option<(Buf, u64)>,
}

struct Built {
    attn_slots: Vec<(usize, usize, usize, usize)>,
    alt: Vec<(usize, Launch)>,
    cmds: Vec<Launch>,
    arena: Arena,
    ctl: Buf,
    logits: Buf,
    logits_vram: u64,
    xin: Option<Buf>,
    x_vram: u64,
    embed_cmds: usize,
    dispatches: usize,
    batch: Option<Batch>,
    /// Perché la domanda a blocchi non c'è (per il rapporto).
    batch_note: String,
    ring_snap: Option<RingSnap>,
    side: Option<SideSave>,
    kv_parts: Vec<(u64, u64)>,
    /// Tappa in mezzo: stato residuo finale (vedi `NvModel::mid`).
    mid: Option<(Buf, u64)>,
}

/// Un lancio della lista di un token: comandi, barriera dopo, programma, gruppi.
type Launch = ([u32; 4], bool, &'static str, u32);

#[allow(clippy::too_many_arguments)]
fn build(
    m: &Model,
    ctx: usize,
    first: usize,
    end: usize,
    kv8: bool,
    gpu: &mut Gpu,
    rpc: &mut Rpc,
    vram: &mut VramSet,
    codes: &mut Vec<Code>,
    bufs: &mut Vec<Buf>,
) -> Result<Built, String> {
    // Programmi nella VRAM.
    for (_, b) in PROGRAMMI.iter() {
        let (code, template) = b.get();
        let len = (code.len() as u64 + 1024).next_multiple_of(256);
        let mut padded = alloc::vec![0u8; len as usize];
        padded[..code.len()].copy_from_slice(code);
        let pa = upload(gpu, rpc, &padded)?;
        codes.push(Code { pa, len, va: VA_VRAM + pa, template });
    }
    // Appoggio per le copie (liberato alla fine).
    let (stage_buf, stage_va) = sys_buf(gpu, STAGE)?;
    let mut st = Stager { buf: stage_buf, va: stage_va, bytes: 0 };
    let res = build_inner(m, ctx, first, end, kv8, gpu, rpc, vram, codes, bufs, &mut st);
    gpu.vmm.unmap_4k(st.va, st.buf.len);
    crate::phys::free(st.buf.pa, st.buf.len);
    res
}

#[allow(clippy::too_many_arguments)]
fn build_inner(
    m: &Model,
    ctx: usize,
    first: usize,
    end: usize,
    kv8: bool,
    gpu: &mut Gpu,
    rpc: &mut Rpc,
    vram: &mut VramSet,
    codes: &[Code],
    bufs: &mut Vec<Buf>,
    st: &mut Stager,
) -> Result<Built, String> {
    let c = &m.cfg;
    let prog = |name: &str| &codes[PROGRAMMI.iter().position(|p| p.0 == name).unwrap()];
    let a = |pa: u64| VA_VRAM + pa;
    // Tappa in mezzo (niente uscita).
    let mid = end < c.n_layer;

    // RAM di sistema: controllo (posizione e token), logit, parametri e QMD dei lanci.
    let mut sys = |gpu: &mut Gpu, len: u64| -> Result<(Buf, u64), String> {
        let (b, va) = sys_buf(gpu, len)?;
        bufs.push(Buf { pa: b.pa, len: b.len });
        Ok((b, va))
    };
    let (ctl, ctl_va) = sys(gpu, PAGE)?;
    let (logits, _logits_va) = sys(gpu, (m.output.rows as u64 * 4).next_multiple_of(PAGE))?;
    let logits_vram = vram.take(m.output.rows as u64 * 4)?;
    let slots = 32 * c.n_layer + 64;
    let (params, params_va) = sys(gpu, (slots * PARAMS_SLOT) as u64)?;
    let (qmds, qmds_va) = sys(gpu, (slots * QMD_SLOT) as u64)?;
    let mut arena = Arena { params, params_va, qmds, qmds_va, slots, used: 0 };

    // Buffer di lavoro nella VRAM.
    let q_dim = c.n_head * c.head_dim;
    let kv_dim = c.n_head_kv * c.head_dim;
    let nch = ctx / 256;
    let x = vram.take(c.n_embd as u64 * 4)?;
    // Secondo buffer del residuo: add_rmsnorm_q8k scrive x + y nell'altro buffer.
    let x2 = vram.take(c.n_embd as u64 * 4)?;
    let xb = vram.take(c.n_embd.max(q_dim) as u64 * 4)?;
    let xb2 = vram.take(c.n_embd as u64 * 4)?;
    let q = vram.take(q_dim as u64 * 4)?;
    let k = vram.take(kv_dim as u64 * 4)?;
    let v = vram.take(kv_dim as u64 * 4)?;
    let att_out = vram.take(q_dim as u64 * 4)?;
    let part_o = vram.take((c.n_head * nch * c.head_dim) as u64 * 4)?;
    let part_ms = vram.take((c.n_head * nch * 2) as u64 * 4)?;
    let hb = vram.take(c.n_ff as u64 * 4)?;
    let hb2 = vram.take(c.n_ff as u64 * 4)?;
    // Attivazioni quantizzate in Q8_K per i prodotti nei formati K (valori, scale, somme).
    let n_max = c.n_embd.max(q_dim).max(c.n_ff) as u64;
    let xq = vram.take(n_max)?;
    let xd = vram.take(n_max / 256 * 4)?;
    let xs = vram.take(n_max / 16 * 4)?;
    // Tabella RoPE: (cos, sin) per posizione e coppia, come la CPU.
    let table = allm_llm::model::rope_table(c.rope_theta, c.head_dim, ctx, &c.rope_factors);
    let rope = vram.take(table.len() as u64)?;
    st.put(gpu, rpc, rope, &table)?;
    drop(table);
    // Cache KV uno strato dopo l'altro: f16, oppure int8 con le scale a parte (`kv8`). Gli
    // strati a finestra hanno un anello di `ring_len` posizioni (se il contesto è più lungo).
    let ring = ring_len(c);
    let ring_of = |l: usize| if c.is_swa(l) && ring > 0 && ctx > ring { ring } else { 0 };
    let bpv = if kv8 { 1u64 } else { 2 };
    // Prima gli strati con l'anello (una zona sola da copiare per il riuso), poi gli altri.
    let mut kv_off: Vec<(u64, u64)> = alloc::vec![(0, 0); end - first];
    let (mut kv_tot, mut sc_tot) = (0u64, 0u64);
    let (mut ring_kv, mut ring_sc) = (0u64, 0u64);
    for with_ring in [true, false] {
        for l in first..end {
            if (ring_of(l) > 0) != with_ring {
                continue;
            }
            let slots = if ring_of(l) > 0 { ring_of(l) } else { ctx } as u64;
            kv_off[l - first] = (kv_tot, sc_tot);
            kv_tot += slots * kv_dim as u64 * bpv;
            sc_tot += slots * (kv_dim / 32) as u64 * 4;
        }
        if with_ring {
            (ring_kv, ring_sc) = (kv_tot, sc_tot);
        }
    }
    let kc = vram.take(kv_tot)?;
    let vc = vram.take(kv_tot)?;
    let (ksc, vsc) = if kv8 { (vram.take(sc_tot)?, vram.take(sc_tot)?) } else { (0, 0) };
    // Copia degli anelli nella RAM di sistema (la usa solo la GPU: niente righe della CPU
    // in sospeso nelle cache, che potrebbero coprire quello che scrive la GPU).
    let ring_snap = if ring_kv > 0 {
        let mut parts = alloc::vec![(a(kc), 0, ring_kv), (a(vc), ring_kv, ring_kv)];
        if kv8 {
            parts.push((a(ksc), 2 * ring_kv, ring_sc));
            parts.push((a(vsc), 2 * ring_kv + ring_sc, ring_sc));
        }
        let (b, va) = sys(gpu, parts.iter().map(|p| p.2).sum())?;
        crate::arch::cpu::clflush_range(b.pa, b.len);
        Some(RingSnap { buf: b, va, parts, ring })
    } else {
        None
    };
    // Appoggio per le domande di passaggio: strati senza anello, solo con il modello tutto
    // sulla GPU (gli strati della CPU hanno la loro cache). Le stesse parti servono al
    // salvataggio della cache sull'SSD.
    let mut kv_parts: Vec<(u64, u64)> = Vec::new();
    let side = {
        let mut parts: Vec<(u64, u64, u64)> = Vec::new();
        for l in first..end {
            if ring_of(l) > 0 {
                continue;
            }
            let (ko, so) = kv_off[l - first];
            let kvb = kv_dim as u64 * bpv;
            parts.push((a(kc + ko), kvb, 0));
            parts.push((a(vc + ko), kvb, 0));
            if kv8 {
                let scb = (kv_dim / 32) as u64 * 4;
                parts.push((a(ksc + so), scb, 0));
                parts.push((a(vsc + so), scb, 0));
            }
        }
        let per_pos: u64 = parts.iter().map(|p| p.1).sum();
        if first == 0 && !mid {
            kv_parts = parts.iter().map(|p| (p.0, p.1)).collect();
        }
        let cap = if first > 0 || mid || per_pos == 0 { 0 } else { ((SIDE_BYTES / per_pos) as usize).min(SIDE_MAX).min(ctx) / 256 * 256 };
        if cap >= 1024 {
            let mut off = 0;
            for p in parts.iter_mut() {
                p.2 = off;
                off += p.1 * cap as u64;
            }
            let (b, va) = sys(gpu, off)?;
            crate::arch::cpu::clflush_range(b.pa, b.len);
            Some(SideSave { buf: b, va, cap, parts })
        } else {
            None
        }
    };
    // Modello diviso: lo stato residuo arriva dalla CPU attraverso questo buffer.
    let cpu_embed = first > 0;
    // Ingresso dalla CPU: stato residuo (modello diviso) o vettore d'immagine.
    let xin = Some(sys(gpu, (c.n_embd as u64 * 4).next_multiple_of(PAGE))?.0);
    let floats = |gpu: &mut Gpu, rpc: &mut Rpc, st: &mut Stager, vram: &mut VramSet, v: &[f32]| -> Result<u64, String> {
        let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let at = vram.take(b.len() as u64)?;
        st.put(gpu, rpc, at, &b)?;
        Ok(at)
    };

    // Embedding e uscita (la stessa matrice se sono legate).
    let tied = m.tied;
    // Embedding nei formati senza programma di embedding (Q2_K, Q3_K, IQ4_XS): copia in Q8_0.
    let q8_tok;
    let tok_t = match m.tok_embd.ty {
        GgmlType::Q2K | GgmlType::Q3K | GgmlType::IQ4XS | GgmlType::Q5K => {
            q8_tok = q8_copy(&m.tok_embd);
            Tensor { ty: GgmlType::Q8_0, rows: m.tok_embd.rows, cols: m.tok_embd.cols, data: &q8_tok }
        }
        _ => Tensor { ty: m.tok_embd.ty, rows: m.tok_embd.rows, cols: m.tok_embd.cols, data: m.tok_embd.data },
    };
    let tok = if !cpu_embed || (tied && !mid) { Some(upload_mat(gpu, rpc, st, vram, &tok_t)?) } else { None };
    // Uscita e norma finale (non nella tappa in mezzo).
    let output = match tok {
        _ if mid => None,
        Some(t) if tied => Some(t),
        _ => Some(upload_mat(gpu, rpc, st, vram, &m.output)?),
    };
    let out_norm = if mid { 0 } else { floats(gpu, rpc, st, vram, &m.out_norm)? };

    // Lanci di un token; il secondo valore dice se dopo serve la barriera (il lancio
    // successivo legge i suoi risultati). Q, K, V e gate, up sono indipendenti.
    let mut cmds: Vec<Launch> = Vec::new();
    // Posti dei QMD di attn_part: la loro griglia segue la posizione (vedi `set_pos`).
    let mut attn_slots: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut alt: Vec<(usize, Launch)> = Vec::new();
    // Muse-Glimmer: un vettore di uni per la norma dell'embedding, buffer del gate.
    let ones = if c.embd_norm { Some(floats(gpu, rpc, st, vram, &alloc::vec![1.0f32; c.n_embd])?) } else { None };
    let gate_buf = if m.layers.iter().any(|l| l.attn_gate.is_some()) { Some(vram.take(q_dim as u64 * 4)?) } else { None };
    let call_w = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, groups: u32, wait: bool| -> Result<(), String> {
        let label = PROGRAMMI.iter().find(|p| p.0 == name).map(|p| p.0).unwrap_or("?");
        cmds.push((arena.launch(prog(name), &args.0, [groups.max(1), 1, 1])?, wait, label, groups));
        Ok(())
    };
    let call = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, groups: u32| -> Result<(), String> {
        call_w(cmds, arena, name, args, groups, true)
    };
    let g256 = |n: usize| (n as u32).div_ceil(256);
    // y = W x. Q8_0 e formati K: un warp per riga (8 righe per gruppo); i formati K leggono
    // x già quantizzato in Q8_K (`quant`), come la CPU. F16: `lpr` thread per riga (uno
    // ogni 8 valori) e 4 righe per thread, con x in f32.
    let matvec = |w: &Mat, src: u64, dst: u64| -> (&'static str, Args, u32) {
        match w.kind {
            Kind::Q8 => (
                "matvec_q8_u2",
                Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(a(src)).ptr(dst).u(w.rows).u(w.cols),
                w.rows.div_ceil(MATVEC_ROWS_PER_GROUP),
            ),
            Kind::Q4K | Kind::Q6K | Kind::Q2K | Kind::Q3K | Kind::IQ4XS | Kind::Q5K => (
                w.kind.kprog(),
                Args::new().ptr(a(w.qs)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)).ptr(dst).u(w.rows).u(w.cols),
                w.rows.div_ceil(8),
            ),
            Kind::F16 => {
                let lpr = (w.cols / 8).next_power_of_two().clamp(4, 32);
                let rows_per_group = 8 * (32 / lpr) * 4;
                ("matvec_f16", Args::new().ptr(a(w.qs)).ptr(a(src)).ptr(dst).u(w.rows).u(w.cols).u(lpr), w.rows.div_ceil(rows_per_group))
            }
        }
    };
    // Embedding sulla GPU, se non lo fa la CPU (modello diviso).
    let mut embed_cmds = 0;
    if let (false, Some(tok)) = (cpu_embed, tok) {
        let embd = match tok.kind {
            Kind::Q8 => ("embed_q8", Args::new().ptr(a(tok.qs)).ptr(a(tok.sc)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            Kind::Q4K => ("embed_q4k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            Kind::Q6K => ("embed_q6k", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            _ => return Err(format!("embedding {:?} sulla GPU NVIDIA non ancora supportato", tok.kind)),
        };
        call(&mut cmds, &mut arena, embd.0, embd.1, g256(c.n_embd))?;
        embed_cmds = cmds.len();
        if let Some(o) = ones {
            call(&mut cmds, &mut arena, "rms_scale", Args::new().ptr(a(x)).ptr(a(o)).u(c.n_embd as u32).f(c.rms_eps), 1)?;
        }
    }
    // Somma residua (x += xb2, se `add`), RMSNorm in xb e, se uno dei prodotti che seguono
    // è in un formato K, quantizzazione di xb in Q8_K: un solo lancio.
    let kq = |ws: &[&Mat]| ws.iter().any(|w| w.kind.kq());
    // Il residuo passa a turno fra x e x2 (`cur` = dove sta ora).
    let mut cur = x;
    let mut add_rms = |w: u64, add: bool, quant: bool| {
        let xin = cur;
        let xout = if add { if cur == x { x2 } else { x } } else { cur };
        cur = xout;
        Args::new()
            .ptr(a(xin))
            .ptr(a(xb2))
            .ptr(a(xout))
            .ptr(a(w))
            .ptr(a(xb))
            .ptr(a(xq))
            .ptr(a(xd))
            .ptr(a(xs))
            .u(c.n_embd as u32)
            .f(c.rms_eps)
            .u(add as u32)
            .u(quant as u32)
    };
    let mut layers_g: Vec<LayerG> = Vec::new();
    for (l, layer) in m.layers.iter().enumerate().take(end).skip(first) {
        let wq = upload_mat(gpu, rpc, st, vram, &layer.wq)?;
        let wk = upload_mat(gpu, rpc, st, vram, &layer.wk)?;
        let wv = upload_mat(gpu, rpc, st, vram, &layer.wv)?;
        let wo = upload_mat(gpu, rpc, st, vram, &layer.wo)?;
        let wg = upload_mat(gpu, rpc, st, vram, &layer.w_gate)?;
        let wu = upload_mat(gpu, rpc, st, vram, &layer.w_up)?;
        let wd = upload_mat(gpu, rpc, st, vram, &layer.w_down)?;
        let wgate = match &layer.attn_gate {
            Some(t) => Some(upload_mat(gpu, rpc, st, vram, t)?),
            None => None,
        };
        let attn_post = match &layer.attn_post_norm {
            Some(v) => Some(floats(gpu, rpc, st, vram, v)?),
            None => None,
        };
        let ffn_post = match &layer.ffn_post_norm {
            Some(v) => Some(floats(gpu, rpc, st, vram, v)?),
            None => None,
        };
        let attn_norm = floats(gpu, rpc, st, vram, &layer.attn_norm)?;
        let ffn_norm = floats(gpu, rpc, st, vram, &layer.ffn_norm)?;
        let (qn, kn) = match (&layer.q_norm, &layer.k_norm) {
            (Some(qn), Some(kn)) => (a(floats(gpu, rpc, st, vram, qn)?), a(floats(gpu, rpc, st, vram, kn)?)),
            _ => (0, 0),
        };
        let (ko, so) = kv_off[l - first];
        let (kcl, vcl) = (a(kc + ko), a(vc + ko));
        let (kscl, vscl) = if kv8 { (a(ksc + so), a(vsc + so)) } else { (0, 0) };
        // Dal secondo strato della GPU la somma residua dello strato precedente (x += xb2)
        // sta qui; nel primo lo stato è completo (embedding o CPU).
        let kq_in = kq(&[&wq, &wk, &wv]) || wgate.as_ref().is_some_and(|w| kq(&[w]));
        call(&mut cmds, &mut arena, "add_rmsnorm_q8k", add_rms(attn_norm, l > first, kq_in), (c.n_embd / 256) as u32)?;
        // Q, K, V (e il gate di Muse-Glimmer) dallo stesso ingresso: barriera dopo l'ultimo.
        let mut proj: Vec<(&Mat, u64)> = alloc::vec![(&wq, q), (&wk, k), (&wv, v)];
        if let (Some(w), Some(gb)) = (wgate.as_ref(), gate_buf) {
            proj.push((w, gb));
        }
        let np = proj.len();
        for (i, (w, dst)) in proj.into_iter().enumerate() {
            let (n, args, gr) = matvec(w, xb, a(dst));
            call_w(&mut cmds, &mut arena, n, args, gr, i + 1 == np)?;
        }
        // Bias di Q, K, V (Qwen2/Qwen2.5): indipendenti fra loro, barriera dopo l'ultima.
        let mut bias_at: [Option<(u64, u32)>; 3] = [None; 3];
        for (i, (dst, bias)) in [(q, &layer.q_bias), (k, &layer.k_bias), (v, &layer.v_bias)].into_iter().enumerate() {
            if let Some(bv) = bias {
                let at = floats(gpu, rpc, st, vram, bv)?;
                bias_at[i] = Some((at, bv.len() as u32));
                call_w(&mut cmds, &mut arena, "add", Args::new().ptr(a(dst)).ptr(a(at)).u(bv.len() as u32), g256(bv.len()), false)?;
            }
        }
        layers_g.push(LayerG {
            w: [wq, wk, wv, wo, wg, wu, wd],
            attn_norm,
            ffn_norm,
            qn,
            kn,
            bias: bias_at,
            kc: kcl,
            vc: vcl,
            ksc: kscl,
            vsc: vscl,
            gate: wgate,
            post_attn: attn_post.unwrap_or(0),
            post_ffn: ffn_post.unwrap_or(0),
            ring: ring_of(l) as u32,
            win: if c.is_swa(l) { c.swa as u32 } else { 0 },
            rope_on: c.has_rope(l),
        });
        if let Some(last) = cmds.last_mut() {
            last.1 = true;
        }
        // Norma e RoPE di Q e K, K e V nella cache e attenzione in un lancio (attn_rope:
        // niente lancio e barriera di qk_rope); variante con head_dim costante, se c'è. Negli
        // strati senza finestra con 16 teste di Q per testa KV (Muse-Glimmer) anche
        // attn_gqa16 con la sua attn_combine, scelti a ogni token dalla posizione GQA_FROM.
        let gqa = c.head_dim == 128 && c.n_head == 16 * c.n_head_kv && !c.is_swa(l);
        let gqa_tc = GQA_TC.load(core::sync::atomic::Ordering::Relaxed);
        let gslots = nch.min(match GQA_SLOTS.load(core::sync::atomic::Ordering::Relaxed) {
            0 if gqa_tc => 128,
            0 => 192,
            k => k,
        });
        let attn = match (c.head_dim, kv8) {
            (128, false) => "attn_rope_h128",
            (64, false) => "attn_rope_h64",
            (_, false) => "attn_rope",
            (128, true) => "attn_rope_h128_kv8",
            (64, true) => "attn_rope_h64_kv8",
            (_, true) => "attn_rope_kv8",
        };
        let rargs = |nch: usize| {
            let mut rargs = Args::new()
                .ptr(a(q))
                .ptr(a(k))
                .ptr(a(v))
                .ptr(qn)
                .ptr(kn)
                .ptr(a(rope))
                .ptr(kcl)
                .ptr(vcl)
                .ptr(kcl)
                .ptr(vcl)
                .ptr(a(part_o))
                .ptr(a(part_ms))
                .ptr(ctl_va)
                .u(c.n_head as u32)
                .u(c.n_head_kv as u32)
                .u(c.head_dim as u32)
                .u(nch as u32)
                .f(1.0 / sqrt(c.head_dim as f32))
                .u((c.rope == Rope::Neox) as u32)
                .u((qn != 0) as u32)
                .f(c.rms_eps)
                .u(c.has_rope(l) as u32)
                .u(if c.is_swa(l) { c.swa as u32 } else { 0 })
                .u(ring_of(l) as u32);
            if kv8 {
                rargs = rargs.ptr(kscl).ptr(vscl);
            }
            rargs
        };
        call(&mut cmds, &mut arena, attn, rargs(nch), (c.n_head * nch) as u32)?;
        let win = if c.is_swa(l) { c.swa } else { 0 };
        attn_slots.push((arena.used - 1, win, c.n_head, 0));
        if gqa {
            let i = cmds.len() - 1;
            let name = match (gqa_tc, kv8) {
                (true, true) => "attn_gqa16tc_h128_kv8",
                (true, false) => "attn_gqa16tc_h128",
                (false, true) => "attn_gqa16_h128_kv8",
                (false, false) => "attn_gqa16_h128",
            };
            call(&mut cmds, &mut arena, name, rargs(gslots), (c.n_head_kv * gslots) as u32)?;
            alt.push((i, cmds.pop().unwrap()));
            attn_slots.push((arena.used - 1, 0, c.n_head_kv, gslots));
        }
        let (gate_va, gated) = match (wgate.is_some(), gate_buf) {
            (true, Some(gb)) => (a(gb), 1u32),
            _ => (0, 0),
        };
        // Unione dei blocchi (con attn_gqa16 al massimo `gslots` posti, la sua alternativa).
        let combine = |cmds: &mut Vec<Launch>, arena: &mut Arena, nch: usize| -> Result<(), String> {
            if kq(&[&wo]) {
                // attn_combine e quantizzazione per il prodotto O in un lancio.
                call(
                    cmds,
                    arena,
                    "attn_combine_q8k",
                    Args::new()
                        .ptr(a(part_o))
                        .ptr(a(part_ms))
                        .ptr(a(att_out))
                        .ptr(ctl_va)
                        .ptr(a(xq))
                        .ptr(a(xd))
                        .ptr(a(xs))
                        .u(c.head_dim as u32)
                        .u(nch as u32)
                        .ptr(gate_va)
                        .u(gated)
                        .u(win as u32),
                    (c.n_head * c.head_dim / 256) as u32,
                )
            } else {
                call(
                    cmds,
                    arena,
                    "attn_combine",
                    Args::new()
                        .ptr(a(part_o))
                        .ptr(a(part_ms))
                        .ptr(a(att_out))
                        .ptr(ctl_va)
                        .u(c.head_dim as u32)
                        .u(nch as u32)
                        .ptr(gate_va)
                        .u(gated)
                        .u(win as u32),
                    c.n_head as u32,
                )
            }
        };
        combine(&mut cmds, &mut arena, nch)?;
        if gqa {
            let i = cmds.len() - 1;
            combine(&mut cmds, &mut arena, gslots)?;
            alt.push((i, cmds.pop().unwrap()));
        }
        let (n, args, gr) = matvec(&wo, att_out, a(xb2));
        call(&mut cmds, &mut arena, n, args, gr)?;
        if let Some(pn) = attn_post {
            call(&mut cmds, &mut arena, "rms_scale", Args::new().ptr(a(xb2)).ptr(a(pn)).u(c.n_embd as u32).f(c.post_norm_eps), 1)?;
        }
        call(&mut cmds, &mut arena, "add_rmsnorm_q8k", add_rms(ffn_norm, true, kq(&[&wg, &wu])), (c.n_embd / 256) as u32)?;
        let (n, args, gr) = matvec(&wg, xb, a(hb));
        call_w(&mut cmds, &mut arena, n, args, gr, false)?;
        let (n, args, gr) = matvec(&wu, xb, a(hb2));
        call(&mut cmds, &mut arena, n, args, gr)?;
        if kq(&[&wd]) {
            call(
                &mut cmds,
                &mut arena,
                "swiglu_q8k",
                Args::new().ptr(a(hb)).ptr(a(hb2)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)),
                (c.n_ff / 256) as u32,
            )?;
        } else {
            call(&mut cmds, &mut arena, "swiglu", Args::new().ptr(a(hb)).ptr(a(hb2)).u(c.n_ff as u32), g256(c.n_ff))?;
        }
        let (n, args, gr) = matvec(&wd, hb, a(xb2));
        call(&mut cmds, &mut arena, n, args, gr)?;
        if let Some(pn) = ffn_post {
            call(&mut cmds, &mut arena, "rms_scale", Args::new().ptr(a(xb2)).ptr(a(pn)).u(c.n_embd as u32).f(c.post_norm_eps), 1)?;
        }
    }
    let mid_out = match &output {
        Some(output) => {
            call(&mut cmds, &mut arena, "add_rmsnorm_q8k", add_rms(out_norm, true, kq(&[output])), (c.n_embd / 256) as u32)?;
            // Logit nella VRAM: alla fine del token il copy engine li porta nella RAM di sistema
            // in un colpo (scritti uno per uno nella RAM, attraverso il PCIe, costavano 5 ms).
            let (n, args, gr) = matvec(output, xb, a(logits_vram));
            call(&mut cmds, &mut arena, n, args, gr)?;
            if c.logit_scale != 1.0 || c.softcap > 0.0 {
                let args = Args::new().ptr(a(logits_vram)).u(m.output.rows as u32).f(c.logit_scale).f(c.softcap);
                call(&mut cmds, &mut arena, "logit_cap", args, g256(m.output.rows))?;
            }
            None
        }
        None => {
            // Tappa in mezzo: la somma residua dell'ultimo strato (x += xb2, come fa
            // add_rmsnorm_q8k prima della norma finale), poi la copia nella RAM di sistema.
            call(&mut cmds, &mut arena, "add", Args::new().ptr(a(cur)).ptr(a(xb2)).u(c.n_embd as u32), g256(c.n_embd))?;
            Some((sys(gpu, (c.n_embd as u64 * 4).next_multiple_of(PAGE))?.0, a(cur)))
        }
    };
    let dispatches = cmds.len();
    // Domanda a blocchi: solo con il modello tutto sulla GPU (embedding compreso), e non
    // ancora per i modelli con finestra, gate, norme dopo i blocchi o softcap (Muse-Glimmer).
    let special = c.embd_norm || c.swa > 0 || c.rope_swa_only || c.logit_scale != 1.0 || c.softcap > 0.0
        || m.layers.iter().any(|l| l.attn_gate.is_some() || l.attn_post_norm.is_some() || l.ffn_post_norm.is_some());
    // Q2_K, Q3_K, IQ4_XS: niente programmi a piastrelle.
    // (anche il gate dell'attenzione di Muse-Glimmer, che non sta in `w`)
    let single = output.as_ref().is_some_and(|o| o.kind.single_only())
        || layers_g.iter().any(|l| l.w.iter().any(|w| w.kind.single_only()) || l.gate.as_ref().is_some_and(|w| w.kind.single_only()));
    let _ = special;
    let (batch, batch_note) = match (cpu_embed, tok) {
        _ if single => (None, String::from("non ancora per i formati Q2_K, Q3_K, Q5_K e IQ4_XS")),
        // Modello diviso: il blocco parte dagli stati residui calcolati dalla CPU (embedding e
        // la sua norma compresi), senza il lancio dell'embedding.
        (true, _) | (false, Some(_)) => {
            let (tok, ones) = if cpu_embed { (None, None) } else { (tok, ones) };
            let ctx_b = BatchCtx { m, ctx, codes, layers: &layers_g, tok, output, out_norm, rope, logits_vram, ones, kv8 };
            match build_batch(&ctx_b, gpu) {
                Ok(b) => {
                    for &(va, len) in &b.zero {
                        gpu.fill(rpc, va, len, 0)?;
                    }
                    (Some(b), String::new())
                }
                Err(e) => (None, e),
            }
        }
        _ => (None, String::from("embedding non sulla GPU")),
    };
    Ok(Built {
        cmds,
        arena,
        ctl,
        logits,
        logits_vram: VA_VRAM + logits_vram,
        xin,
        x_vram: VA_VRAM + x,
        embed_cmds,
        attn_slots,
        dispatches,
        batch,
        batch_note,
        ring_snap,
        side,
        kv_parts,
        alt,
        mid: mid_out,
    })
}

/// Quello che serve a `build_batch` della costruzione del modello.
struct BatchCtx<'a> {
    m: &'a Model<'a>,
    ctx: usize,
    codes: &'a [Code],
    layers: &'a [LayerG],
    /// Embedding sulla GPU (None nei modelli divisi: il blocco parte dai vettori).
    tok: Option<Mat>,
    /// Uscita (None nella tappa in mezzo: il blocco finisce con gli stati residui).
    output: Option<Mat>,
    out_norm: u64,
    rope: u64,
    logits_vram: u64,
    /// Pesi a 1 della norma dell'embedding (Muse-Glimmer), cache a 8 bit.
    ones: Option<u64>,
    kv8: bool,
}

/// Lista dei lanci della domanda a blocchi (buffer per NB token). In caso di errore
/// restituisce la memoria presa.
fn build_batch(b: &BatchCtx, gpu: &mut Gpu) -> Result<Batch, String> {
    let mut vram = VramSet(Vec::new());
    let mut sys: Vec<Buf> = Vec::new();
    match build_batch_inner(b, gpu, &mut vram, &mut sys) {
        Ok(r) => Ok(r),
        Err(e) => {
            vram.free();
            for s in &sys {
                gpu.vmm.unmap_4k(VA_SYS + s.pa, s.len);
                crate::phys::free(s.pa, s.len);
            }
            Err(e)
        }
    }
}

fn build_batch_inner(b: &BatchCtx, gpu: &mut Gpu, vram: &mut VramSet, sysl: &mut Vec<Buf>) -> Result<Batch, String> {
    let (m, c) = (b.m, &b.m.cfg);
    // Attenzione a piastrelle (attn_flash_b) con head_dim 128 e teste di Q multiple di
    // quelle KV (il programma c'è anche per 64, ma nessun modello approvato che va sulla GPU
    // lo usa: non provato). Provato su Blackwell e Ada, con gli strati a finestra e con la
    // cache a 8 bit.
    let flash = FLASH.load(core::sync::atomic::Ordering::Relaxed) && c.head_dim == 128 && c.n_head % c.n_head_kv == 0;
    let a = |pa: u64| VA_VRAM + pa;
    let nb = NB as u64;
    let nbu = NB as u32;
    let mut sys = |gpu: &mut Gpu, len: u64| -> Result<(Buf, u64), String> {
        let (buf, va) = sys_buf(gpu, len)?;
        sysl.push(Buf { pa: buf.pa, len: buf.len });
        Ok((buf, va))
    };
    let (ctl, ctl_va) = sys(gpu, PAGE)?;
    let (bxin, _) = sys(gpu, (nb * c.n_embd as u64 * 4).next_multiple_of(PAGE))?;
    let slots = 32 * c.n_layer + 64;
    let (params, params_va) = sys(gpu, (slots * PARAMS_SLOT) as u64)?;
    let (qmds, qmds_va) = sys(gpu, (slots * QMD_SLOT) as u64)?;
    let mut arena = Arena { params, params_va, qmds, qmds_va, slots, used: 0 };

    // Buffer di lavoro per NB token, un token dopo l'altro.
    let q_dim = c.n_head * c.head_dim;
    let kv_dim = c.n_head_kv * c.head_dim;
    // Posti dei parziali dell'attenzione (BATCH_SLOTS al massimo, anche a un milione di posizioni).
    let lim = match SLOTS_TEST.load(core::sync::atomic::Ordering::Relaxed) {
        0 => BATCH_SLOTS,
        k => k.min(BATCH_SLOTS),
    };
    let nch = (b.ctx / 256).min(lim);
    let x = vram.take(nb * c.n_embd as u64 * 4)?;
    let x2 = vram.take(nb * c.n_embd as u64 * 4)?;
    let xb = vram.take(nb * c.n_embd.max(q_dim) as u64 * 4)?;
    let xb2 = vram.take(nb * c.n_embd as u64 * 4)?;
    let q = vram.take(nb * q_dim as u64 * 4)?;
    let k = vram.take(nb * kv_dim as u64 * 4)?;
    let v = vram.take(nb * kv_dim as u64 * 4)?;
    let att_out = vram.take(nb * q_dim as u64 * 4)?;
    let part_o = vram.take(nb * (c.n_head * nch * c.head_dim) as u64 * 4)?;
    let part_ms = vram.take(nb * (c.n_head * nch * 2) as u64 * 4)?;
    let hb = vram.take(nb * c.n_ff as u64 * 4)?;
    let hb2 = vram.take(nb * c.n_ff as u64 * 4)?;
    let gt = if b.layers.iter().any(|l| l.gate.is_some()) { vram.take(nb * q_dim as u64 * 4)? } else { 0 };
    let n_max = c.n_embd.max(q_dim).max(c.n_ff) as u64;
    let xq = vram.take(nb * n_max)?;
    let xd = vram.take(nb * n_max / 256 * 4)?;
    let xs = vram.take(nb * n_max / 16 * 4)?;

    let mut cmds: Vec<Launch> = Vec::new();
    let mut attn_slots: Vec<(usize, usize, usize)> = Vec::new();
    let mut alt: Vec<(usize, Launch)> = Vec::new();
    let call = |cmds: &mut Vec<Launch>, arena: &mut Arena, name: &str, args: Args, grid: [u32; 3], wait: bool| -> Result<(), String> {
        let i = PROGRAMMI.iter().position(|p| p.0 == name).ok_or_else(|| format!("programma {} mancante", name))?;
        cmds.push((arena.launch(&b.codes[i], &args.0, [grid[0].max(1), grid[1], grid[2]])?, wait, PROGRAMMI[i].0, grid[0] * grid[1]));
        Ok(())
    };
    let g256 = |n: usize| (n as u32).div_ceil(256);
    // Prodotti tensoriali con le colonne divise in ks pezzi quando i gruppi sarebbero pochi
    // (K e V di Muse: 256 righe, 8 gruppi): almeno ~256 gruppi, almeno 2 blocchi da 256
    // colonne per pezzo, al massimo 16 pezzi. Gruppi in x: NB / 32 (32 token per gruppo,
    // matrici con almeno 16 384 righe) o NB / 16.
    let tc_mm = TC_MM.load(core::sync::atomic::Ordering::Relaxed);
    const SPLIT_TARGET: u32 = 256;
    let tc_gx = |rows: u32| if rows >= 16384 { (NB / 32) as u32 } else { (NB / 16) as u32 };
    let split_of = |rows: u32, cols: u32| -> u32 {
        let groups = tc_gx(rows) * rows.div_ceil(64);
        if groups >= SPLIT_TARGET { 1 } else { SPLIT_TARGET.div_ceil(groups).min(cols / 256 / 2).clamp(1, 16) }
    };
    // Un'area per punto della lista (Q, K, V, gate dell'attenzione, O, gate e up della FFN,
    // down), la stessa in tutti gli strati (separati da barriere): parziali e contatori.
    let mut site_need = [(0u64, 0u64); 8];
    for lg in b.layers {
        let mut ws: Vec<(usize, Mat)> = alloc::vec![(0, lg.w[0]), (1, lg.w[1]), (2, lg.w[2]), (4, lg.w[3]), (5, lg.w[4]), (6, lg.w[5]), (7, lg.w[6])];
        if let Some(g) = lg.gate {
            ws.push((3, g));
        }
        for (site, w) in ws {
            if tc_mm && w.kind.tc_prog(false).is_some() {
                let ks = split_of(w.rows, w.cols) as u64;
                if ks > 1 {
                    let need = &mut site_need[site];
                    need.0 = need.0.max(ks * NB as u64 * w.rows as u64 * 4);
                    need.1 = need.1.max(tc_gx(w.rows) as u64 * w.rows.div_ceil(64) as u64 * 4 * 2);
                }
            }
        }
    }
    let mut sites = [(0u64, 0u64); 8];
    let mut zero: Vec<(u64, u64)> = Vec::new();
    for (i, &(pl, cl)) in site_need.iter().enumerate() {
        if pl > 0 {
            let cnt = vram.take(cl)?;
            sites[i] = (vram.take(pl)?, cnt);
            zero.push((a(cnt), cl.next_multiple_of(4)));
        }
    }
    // y = W x per i token del blocco: formati K a piastrelle di NT token (x in Q8_K),
    // Q8_0 e F16 un token per gl_WorkGroupID.y (x in f32).
    let mm = |w: &Mat, src: u64, dst: u64, site: usize| -> (&'static str, Args, [u32; 3]) {
        match w.kind {
            Kind::Q8 => (
                "matvec_q8_b",
                Args::new().ptr(a(w.qs)).ptr(a(w.sc)).ptr(a(src)).ptr(a(dst)).u(w.rows).u(w.cols),
                [w.rows.div_ceil(MATVEC_ROWS_PER_GROUP), nbu, 1],
            ),
            // Con le unità tensoriali (tutti i formati tranne F16): gruppi di 64 righe (4 warp)
            // e 16 token (NB / 16 gruppi in x); con almeno 16 384 righe 32 token per gruppo
            // (meno gruppi che rileggono gli stessi pesi: lì conta la banda, altrove il numero
            // dei gruppi). I gruppi in x delle stesse righe partono insieme: i pesi arrivano
            // dalla memoria una volta e per gli altri dalla L2. x in Q8_K anche per Q8_0 (scale
            // di Q8_0 in fondo ai parametri).
            k if tc_mm && k.tc_prog(false).is_some() => {
                let big = w.rows >= 16384;
                let ks = split_of(w.rows, w.cols);
                let (part, cnt) = if ks > 1 { (a(sites[site].0), a(sites[site].1)) } else { (0, 0) };
                let mut args =
                    Args::new().ptr(a(w.qs)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)).ptr(a(dst)).u(w.rows).u(w.cols).u(ks).u(tc_gx(w.rows)).ptr(part).ptr(cnt);
                if k == Kind::Q8 {
                    args = args.ptr(a(w.sc));
                }
                (k.tc_prog(big).unwrap(), args, [tc_gx(w.rows), w.rows.div_ceil(64), ks])
            }
            Kind::Q4K | Kind::Q6K => (
                if w.kind == Kind::Q4K { "matmul_q4k_q8" } else { "matmul_q6k_q8" },
                Args::new().ptr(a(w.qs)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)).ptr(a(dst)).u(w.rows).u(w.cols),
                // 4 warp per gruppo (WG=128), 4 righe per warp (RW dei programmi matmul_*).
                [w.rows.div_ceil(16), (NB / NT) as u32, 1],
            ),
            Kind::F16 => {
                let lpr = (w.cols / 8).next_power_of_two().clamp(4, 32);
                let rows_per_group = 8 * (32 / lpr) * 4;
                ("matvec_f16_b", Args::new().ptr(a(w.qs)).ptr(a(src)).ptr(a(dst)).u(w.rows).u(w.cols).u(lpr), [w.rows.div_ceil(rows_per_group), nbu, 1])
            }
            // Esclusi prima di costruire la lista a blocchi (`single_only`).
            _ => unreachable!("formato senza programmi a blocchi"),
        }
    };
    // x in Q8_K per i formati K e, con le unità tensoriali, anche per Q8_0.
    let kq = |ws: &[&Mat]| ws.iter().any(|w| w.kind.kq() || (tc_mm && w.kind == Kind::Q8));
    if let Some(tok) = b.tok {
        let embd = match tok.kind {
            Kind::Q8 => ("embed_q8_b", Args::new().ptr(a(tok.qs)).ptr(a(tok.sc)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            Kind::Q4K => ("embed_q4k_b", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            Kind::Q6K => ("embed_q6k_b", Args::new().ptr(a(tok.qs)).ptr(a(x)).ptr(ctl_va).u(c.n_embd as u32)),
            Kind::F16 => return Err(String::from("embedding F16 non supportato")),
            _ => unreachable!("formato senza programmi a blocchi"),
        };
        call(&mut cmds, &mut arena, embd.0, embd.1, [g256(c.n_embd), nbu, 1], true)?;
    }
    // Norma dell'embedding senza pesi (Muse-Glimmer).
    if let Some(o) = b.ones {
        call(&mut cmds, &mut arena, "rms_scale_b", Args::new().ptr(a(x)).ptr(a(o)).u(c.n_embd as u32).f(c.rms_eps).ptr(ctl_va), [1, nbu, 1], true)?;
    }
    // Residuo a turno fra x e x2, come nella lista di un token.
    let mut cur = x;
    let mut add_rms = |w: u64, add: bool, quant: bool| {
        let xin = cur;
        let xout = if add { if cur == x { x2 } else { x } } else { cur };
        cur = xout;
        Args::new()
            .ptr(a(xin))
            .ptr(a(xb2))
            .ptr(a(xout))
            .ptr(a(w))
            .ptr(a(xb))
            .ptr(a(xq))
            .ptr(a(xd))
            .ptr(a(xs))
            .u(c.n_embd as u32)
            .f(c.rms_eps)
            .u(add as u32)
            .u(quant as u32)
    };
    let norm_grid = [(c.n_embd / 256) as u32, nbu, 1];
    for (l, lg) in b.layers.iter().enumerate() {
        let [wq, wk, wv, wo, wg, wu, wd] = lg.w;
        let kq_in = kq(&[&wq, &wk, &wv]) || lg.gate.as_ref().is_some_and(|w| kq(&[w]));
        call(&mut cmds, &mut arena, "add_rmsnorm_q8k_b", add_rms(lg.attn_norm, l > 0, kq_in), norm_grid, true)?;
        let mut proj: Vec<(Mat, u64, usize)> = alloc::vec![(wq, q, 0), (wk, k, 1), (wv, v, 2)];
        if let Some(w) = lg.gate {
            proj.push((w, gt, 3));
        }
        for (w, dst, site) in proj {
            let (n, args, gr) = mm(&w, xb, dst, site);
            call(&mut cmds, &mut arena, n, args, gr, false)?;
        }
        // I bias si sommano a Q, K, V: prima devono finire i prodotti che li scrivono (i lanci
        // dello stesso lavoro si sovrappongono), come nella lista di un token.
        if lg.bias.iter().any(Option::is_some) {
            if let Some(last) = cmds.last_mut() {
                last.1 = true;
            }
        }
        for (dst, bias) in [(q, lg.bias[0]), (k, lg.bias[1]), (v, lg.bias[2])] {
            if let Some((at, len)) = bias {
                call(&mut cmds, &mut arena, "add_b", Args::new().ptr(a(dst)).ptr(a(at)).u(len), [len.div_ceil(256), nbu, 1], false)?;
            }
        }
        if let Some(last) = cmds.last_mut() {
            last.1 = true;
        }
        // Norma e RoPE di Q e K, K e V nella cache per tutti i token; poi l'attenzione.
        let mut rargs = Args::new()
            .ptr(a(q))
            .ptr(a(k))
            .ptr(a(v))
            .ptr(lg.qn)
            .ptr(lg.kn)
            .ptr(a(b.rope))
            .ptr(lg.kc)
            .ptr(lg.vc)
            .ptr(ctl_va)
            .u(c.n_head as u32)
            .u(c.n_head_kv as u32)
            .u(c.head_dim as u32)
            .u((c.rope == Rope::Neox) as u32)
            .u((lg.qn != 0) as u32)
            .f(c.rms_eps)
            .u(lg.rope_on as u32)
            .u(lg.ring);
        if b.kv8 {
            rargs = rargs.ptr(lg.ksc).ptr(lg.vsc);
        }
        let rope_prog = if b.kv8 { "qk_rope_b_kv8" } else { "qk_rope_b" };
        call(&mut cmds, &mut arena, rope_prog, rargs, [(c.n_head + c.n_head_kv) as u32, nbu, 1], true)?;
        let attn = match (flash, c.head_dim, b.kv8) {
            (false, 128, false) => "attn_part_b_h128",
            (false, 64, false) => "attn_part_b_h64",
            (false, _, false) => "attn_part_b",
            (false, 128, true) => "attn_part_b_h128_kv8",
            (false, 64, true) => "attn_part_b_h64_kv8",
            (false, _, true) => "attn_part_b_kv8",
            (true, _, false) => "attn_flash_b_h128",
            (true, _, true) => "attn_flash_b_h128_kv8",
        };
        // Con le unità tensoriali: domande per gruppo secondo i thread del gruppo.
        let (attn, qn) = match (flash, TC.load(core::sync::atomic::Ordering::Relaxed), b.kv8) {
            (true, 1, false) => ("attn_tc_b_h128", 64),
            (true, 1, true) => ("attn_tc_b_h128_kv8", 64),
            (true, 2.., false) => ("attn_tc_b_h128_w256", 128),
            (true, 2.., true) => ("attn_tc_b_h128_kv8_w256", 128),
            _ => (attn, 32),
        };
        let mut pargs = Args::new()
            .ptr(a(q))
            .ptr(lg.kc)
            .ptr(lg.vc)
            .ptr(a(part_o))
            .ptr(a(part_ms))
            .ptr(ctl_va)
            .u(c.n_head as u32)
            .u(c.n_head_kv as u32)
            .u(c.head_dim as u32)
            .u(nch as u32)
            .f(1.0 / sqrt(c.head_dim as f32))
            .u(lg.win)
            .u(lg.ring);
        if b.kv8 {
            pargs = pargs.ptr(lg.ksc).ptr(lg.vsc);
        }
        // attn_flash_b: un gruppo per testa KV e blocco da 256, qn domande (token × teste di Q
        // della testa KV) per gruppo in y. attn_tc_b: gruppi di domande, teste KV e blocchi tutti
        // in x, con il gruppo di domande che varia più in fretta (K e V letti dalla L2).
        let nqg = (NB * (c.n_head / c.n_head_kv)).div_ceil(qn);
        let tc_attn = attn.starts_with("attn_tc_b");
        let grid = if flash && tc_attn {
            [(c.n_head_kv * nqg) as u32, 1, 1]
        } else if flash {
            [c.n_head_kv as u32, nqg as u32, 1]
        } else {
            [c.n_head as u32, nbu, 1]
        };
        if flash {
            // Anche attn_part_b, per i blocchi con poche posizioni.
            let part = if b.kv8 { "attn_part_b_h128_kv8" } else { "attn_part_b_h128" };
            call(&mut cmds, &mut arena, part, pargs.clone(), [c.n_head as u32, nbu, 1], true)?;
            attn_slots.push((arena.used - 1, lg.win as usize, c.n_head));
            let l = cmds.pop().ok_or("lista vuota")?;
            call(&mut cmds, &mut arena, attn, pargs, grid, true)?;
            attn_slots.push((arena.used - 1, lg.win as usize, c.n_head_kv * if tc_attn { nqg } else { 1 }));
            alt.push((cmds.len() - 1, l));
        } else {
            call(&mut cmds, &mut arena, attn, pargs, grid, true)?;
            attn_slots.push((arena.used - 1, lg.win as usize, c.n_head));
        }
        let (gate_va, gated) = if lg.gate.is_some() { (a(gt), 1u32) } else { (0, 0) };
        if kq(&[&wo]) {
            call(
                &mut cmds,
                &mut arena,
                "attn_combine_q8k_b",
                Args::new()
                    .ptr(a(part_o))
                    .ptr(a(part_ms))
                    .ptr(a(att_out))
                    .ptr(ctl_va)
                    .ptr(a(xq))
                    .ptr(a(xd))
                    .ptr(a(xs))
                    .u(c.head_dim as u32)
                    .u(nch as u32)
                    .u(q_dim as u32)
                    .ptr(gate_va)
                    .u(gated)
                    .u(lg.win),
                [(q_dim / 256) as u32, nbu, 1],
                true,
            )?;
        } else {
            call(
                &mut cmds,
                &mut arena,
                "attn_combine_b",
                Args::new()
                    .ptr(a(part_o))
                    .ptr(a(part_ms))
                    .ptr(a(att_out))
                    .ptr(ctl_va)
                    .u(c.head_dim as u32)
                    .u(nch as u32)
                    .u(c.n_head as u32)
                    .ptr(gate_va)
                    .u(gated)
                    .u(lg.win),
                [c.n_head as u32, nbu, 1],
                true,
            )?;
        }
        let (n, args, gr) = mm(&wo, att_out, xb2, 4);
        call(&mut cmds, &mut arena, n, args, gr, true)?;
        if lg.post_attn != 0 {
            let args = Args::new().ptr(a(xb2)).ptr(a(lg.post_attn)).u(c.n_embd as u32).f(c.post_norm_eps).ptr(ctl_va);
            call(&mut cmds, &mut arena, "rms_scale_b", args, [1, nbu, 1], true)?;
        }
        call(&mut cmds, &mut arena, "add_rmsnorm_q8k_b", add_rms(lg.ffn_norm, true, kq(&[&wg, &wu])), norm_grid, true)?;
        let (n, args, gr) = mm(&wg, xb, hb, 5);
        call(&mut cmds, &mut arena, n, args, gr, false)?;
        let (n, args, gr) = mm(&wu, xb, hb2, 6);
        call(&mut cmds, &mut arena, n, args, gr, true)?;
        if kq(&[&wd]) {
            call(
                &mut cmds,
                &mut arena,
                "swiglu_q8k_b",
                Args::new().ptr(a(hb)).ptr(a(hb2)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)).u(c.n_ff as u32),
                [(c.n_ff / 256) as u32, nbu, 1],
                true,
            )?;
        } else {
            call(&mut cmds, &mut arena, "swiglu_b", Args::new().ptr(a(hb)).ptr(a(hb2)).u(c.n_ff as u32), [g256(c.n_ff), nbu, 1], true)?;
        }
        let (n, args, gr) = mm(&wd, hb, xb2, 7);
        call(&mut cmds, &mut arena, n, args, gr, true)?;
        if lg.post_ffn != 0 {
            let args = Args::new().ptr(a(xb2)).ptr(a(lg.post_ffn)).u(c.n_embd as u32).f(c.post_norm_eps).ptr(ctl_va);
            call(&mut cmds, &mut arena, "rms_scale_b", args, [1, nbu, 1], true)?;
        }
    }
    // Tappa in mezzo: somma residua dell'ultimo strato per tutti i posti, poi gli stati si
    // copiano nella RAM di sistema (`xout`); niente logit.
    let Some(out) = b.output else {
        call(&mut cmds, &mut arena, "add", Args::new().ptr(a(cur)).ptr(a(xb2)).u((NB * c.n_embd) as u32), [g256(NB * c.n_embd), 1, 1], true)?;
        let (xo, _) = sys(gpu, (nb * c.n_embd as u64 * 4).next_multiple_of(PAGE))?;
        return Ok(Batch {
            embed: b.tok.is_some(),
            zero,
            xin: bxin,
            alt,
            last: core::sync::atomic::AtomicUsize::new(0),
            pslots: nch,
            x_vram: a(x),
            logits_from: cmds.len(),
            cmds,
            arena,
            ctl,
            attn_slots,
            vram: core::mem::replace(vram, VramSet(Vec::new())),
            xout: Some((xo, a(cur))),
        });
    };
    // Ultimo posto: somma residua, norma finale e logit, con i programmi di un token.
    let logits_from = cmds.len();
    let last = (NB as u64 - 1) * c.n_embd as u64 * 4;
    let other = if cur == x { x2 } else { x };
    call(
        &mut cmds,
        &mut arena,
        "add_rmsnorm_q8k",
        Args::new()
            .ptr(a(cur + last))
            .ptr(a(xb2 + last))
            .ptr(a(other + last))
            .ptr(a(b.out_norm))
            .ptr(a(xb + last))
            .ptr(a(xq))
            .ptr(a(xd))
            .ptr(a(xs))
            .u(c.n_embd as u32)
            .f(c.rms_eps)
            .u(1)
            .u(kq(&[&out]) as u32),
        [(c.n_embd / 256) as u32, 1, 1],
        true,
    )?;
    let (n, args, groups) = match out.kind {
        Kind::Q8 => (
            "matvec_q8_u2",
            Args::new().ptr(a(out.qs)).ptr(a(out.sc)).ptr(a(xb + last)).ptr(a(b.logits_vram)).u(out.rows).u(out.cols),
            out.rows.div_ceil(MATVEC_ROWS_PER_GROUP),
        ),
        k if k.kq() => (
            k.kprog(),
            Args::new().ptr(a(out.qs)).ptr(a(xq)).ptr(a(xd)).ptr(a(xs)).ptr(a(b.logits_vram)).u(out.rows).u(out.cols),
            out.rows.div_ceil(8),
        ),
        Kind::F16 => {
            let lpr = (out.cols / 8).next_power_of_two().clamp(4, 32);
            let rows_per_group = 8 * (32 / lpr) * 4;
            ("matvec_f16", Args::new().ptr(a(out.qs)).ptr(a(xb + last)).ptr(a(b.logits_vram)).u(out.rows).u(out.cols).u(lpr), out.rows.div_ceil(rows_per_group))
        }
        _ => unreachable!("formato senza programmi a blocchi"),
    };
    call(&mut cmds, &mut arena, n, args, [groups, 1, 1], true)?;
    // Scala e softcap dei logit (Muse-Glimmer).
    if c.logit_scale != 1.0 || c.softcap > 0.0 {
        let args = Args::new().ptr(a(b.logits_vram)).u(m.output.rows as u32).f(c.logit_scale).f(c.softcap);
        call(&mut cmds, &mut arena, "logit_cap", args, [g256(m.output.rows), 1, 1], true)?;
    }
    Ok(Batch {
        embed: b.tok.is_some(),
        zero,
        xin: bxin,
        alt,
        last: core::sync::atomic::AtomicUsize::new(0),
        pslots: nch,
        xout: None,
        x_vram: a(x), cmds, logits_from, arena, ctl, attn_slots, vram: core::mem::replace(vram, VramSet(Vec::new())) })
}

/// Barriera usata fra i lanci dipendenti del modello (indice in `BARRIER_NAMES`),
/// scelta con il passo "barriera-N" per le prove.
pub(super) static BARRIER: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

pub(super) const BARRIER_NAMES: [&str; 6] = [
    "INVALIDATE_SHADER_CACHES dati+flush",
    "INVALIDATE_SHADER_CACHES dati",
    "WAIT_FOR_IDLE",
    "WAIT_FOR_IDLE + invalidazione L1",
    "WFI dell'host",
    "nessuna",
];

/// Comandi di una variante di barriera.
pub(super) fn barrier_words(v: usize) -> Vec<u32> {
    // Metodi della classe di calcolo: WAIT_FOR_IDLE 0x110, INVALIDATE_SHADER_CACHES 0x21c
    // (con attesa), INVALIDATE_SHADER_CACHES_NO_WFI 0x1698 (GLOBAL_DATA = bit 4);
    // dell'host: WFI 0x78.
    match v {
        0 => alloc::vec![canale::cmhdr(0x21c, 1), 0x14],
        1 => alloc::vec![canale::cmhdr(0x21c, 1), 0x10],
        2 => alloc::vec![canale::cmhdr(0x110, 1), 0],
        3 => alloc::vec![canale::cmhdr(0x110, 1), 0, canale::cmhdr(0x1698, 1), 0x10],
        4 => alloc::vec![canale::cmhdr(0x78, 1), 0],
        _ => Vec::new(),
    }
}

/// Passo "barriere": 200 lanci in catena (o = x + 1, a ping-pong fra due buffer, con x
/// letto passando dalla cache L1) per ogni variante di barriera: tempo per lancio e
/// risultato (giusto: tutti i valori a 200).
pub(super) fn barrier_test() -> Result<String, String> {
    static INC: Bins = bins!("inc");
    const N: usize = 65536;
    const LAUNCHES: usize = 200;
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let mut prog = Program::new(gpu, rpc, INC.get().0, INC.get().1, LAUNCHES + 8)?;
    let mut vram = VramSet(Vec::new());
    let res = (|| -> Result<Vec<String>, String> {
        let (pb, qb) = (vram.take(N as u64 * 4)?, vram.take(N as u64 * 4)?);
        let mut out = Vec::new();
        for v in 0..BARRIER_NAMES.len() {
            gpu.fill(rpc, VA_VRAM + pb, N as u64 * 4, 0)?;
            gpu.fill(rpc, VA_VRAM + qb, N as u64 * 4, 0)?;
            let bw = barrier_words(v);
            let mut cmds: Vec<u32> = Vec::new();
            for i in 0..LAUNCHES {
                let (src, dst) = if i % 2 == 0 { (pb, qb) } else { (qb, pb) };
                let args = Args::new().ptr(VA_VRAM + src).ptr(VA_VRAM + dst).u(N as u32);
                cmds.extend_from_slice(&prog.launch(&args.0, [(N / 256) as u32, 1, 1]));
                if i + 1 < LAUNCHES {
                    cmds.extend_from_slice(&bw);
                }
            }
            let us = gpu.run(rpc, &cmds)?;
            let res = download_f32(gpu, rpc, pb, N)?;
            let bad = res.iter().filter(|&&x| x != LAUNCHES as f32).count();
            let min = res.iter().cloned().fold(f32::INFINITY, f32::min);
            out.push(format!(
                "{}: {:.1} us per lancio, {}",
                BARRIER_NAMES[v],
                us as f64 / LAUNCHES as f64,
                if bad == 0 { String::from("giusto") } else { format!("{} valori sbagliati (minimo {})", bad, min) }
            ));
        }
        Ok(out)
    })();
    vram.free();
    prog.free(gpu);
    res.map(|v| format!("{} lanci in catena da {} thread: {}", LAUNCHES, N, v.join("; ")))
}

/// Passo "pstato": prova i controlli che potrebbero far uscire la GPU dallo stato P4
/// e dopo ciascuno misura la banda della VRAM sotto carico continuo (300 ms di
/// letture con leggi.comp): ~540 GB/s = memoria a 9001 MHz, oltre 800 = 14001 MHz.
pub(super) fn pstate_test() -> Result<String, String> {
    potenza::set_auto(false);
    let r = pstate_test_inner();
    potenza::set_auto(true);
    r
}

fn pstate_test_inner() -> Result<String, String> {
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let (hic, his) = rpc.internal.ok_or("prima il passo info")?;
    const LEN: u64 = 256 << 20;
    const GROUPS: u32 = 600;
    let threads = GROUPS * 256;
    let mut vram = VramSet(Vec::new());
    let mut prog = Program::new(gpu, rpc, LEGGI.get().0, LEGGI.get().1, 16)?;
    let res = (|| -> Result<Vec<String>, String> {
        let data = vram.take(LEN)?;
        let ob = vram.take(threads as u64 * 4)?;
        let mut lp = [0u8; 24];
        lp[0..8].copy_from_slice(&(VA_VRAM + data).to_le_bytes());
        lp[8..16].copy_from_slice(&(VA_VRAM + ob).to_le_bytes());
        lp[16..20].copy_from_slice(&((LEN / 16) as u32).to_le_bytes());
        lp[20..24].copy_from_slice(&threads.to_le_bytes());
        // Banda media degli ultimi 10 lavori su 300 ms di letture continue.
        let mut measure = |gpu: &mut Gpu, rpc: &mut Rpc| -> Result<String, String> {
            let t0 = crate::arch::cpu::rdtsc();
            let mut last: Vec<f64> = Vec::new();
            while crate::arch::cpu::elapsed_us(t0) < 300_000 {
                let mut cmds: Vec<u32> = Vec::new();
                for _ in 0..8 {
                    cmds.extend_from_slice(&prog.launch(&lp, [GROUPS, 1, 1]));
                    cmds.extend_from_slice(&canale::barrier());
                }
                let us = gpu.run(rpc, &cmds)?;
                last.push(LEN as f64 * 8.0 / us.max(1) as f64 / 1000.0);
                if last.len() > 10 {
                    last.remove(0);
                }
            }
            let avg = last.iter().sum::<f64>() / last.len().max(1) as f64;
            Ok(format!("{:.0} GB/s, {}", avg, canale::pstate(rpc)))
        };
        let ctl = |rpc: &mut Rpc, h: (u32, u32), cmd: u32, p: &[u8]| -> String {
            match rpc.control(h.0, h.1, cmd, p) {
                Ok(_) => String::from("ok"),
                Err(e) => e,
            }
        };
        let mut out = Vec::new();
        // Registri dei falcon PMU (0x10a000) e GSP (0x110000): mailbox, OS, HWCFG2, CPUCTL
        // del falcon e del RISC-V (+0x1388), codice di ritorno del bootrom (+0x1400).
        let bar0 = gpu.bar0();
        let falcon = |base: u64| -> String {
            let r = |o: u64| crate::nvidia::rd_bar0(bar0, base + o);
            format!(
                "mailbox {:#x}/{:#x} OS {:#x} HWCFG2 {:#x} CPUCTL {:#x} RISCV_CPUCTL {:#x} RETCODE {:#x}",
                r(0x40),
                r(0x44),
                r(0x80),
                r(0xf4),
                r(0x100),
                r(0x1388),
                r(0x1400)
            )
        };
        out.push(format!("PMU: {}; GSP: {}", falcon(0x10_a000), falcon(0x11_0000)));
        out.push(format!("all'inizio: {}", measure(gpu, rpc)?));
        // Informazioni sul vPstate (GET_VPSTATE_INFO) e mappatura P-state -> vPstate.
        let info = match rpc.control(hic, his, 0x2080_0ad4, &[0u8; 8]) {
            Ok(c) => format!("PS2.0 {}, vPstate più alto {}", c[0], le32(&c, 4)),
            Err(e) => e,
        };
        let maps: Vec<String> = (0..5u32)
            .map(|ps| match rpc.control(hic, his, 0x2080_0ad5, &[ps.to_le_bytes(), [0; 4]].concat()) {
                Ok(c) => format!("P{}->{}", ps, le32(&c, 4)),
                Err(_) => format!("P{}->?", ps),
            })
            .collect();
        out.push(format!("vPstate: {}; mappatura {}", info, maps.join(" ")));
        // Notifiche di Kernel RM alla gestione di potenza (PMGR_LOAD) e termica (THERM_INIT).
        let mut sync = [0u8; 16];
        let a = ctl(rpc, (hic, his), 0x2080_0acc, &sync);
        sync[0] = 1;
        let b = ctl(rpc, (hic, his), 0x2080_0acd, &sync);
        out.push(format!("PMGR_LOAD {}, THERM_INIT {}: {}", a, b, measure(gpu, rpc)?));
        // vPstate massimo consentito = 0 (il più veloce), come una richiesta del BIOS.
        let r = ctl(rpc, (hic, his), 0x2080_0ad6, &0u32.to_le_bytes());
        out.push(format!("SET_VPSTATE 0 {}: {}", r, measure(gpu, rpc)?));
        // Limite di potenza del Dynamic Boost (potenza::set_limit): quello di riposo e quello
        // di lavoro, con la gestione automatica spenta (altrimenti il primo lavoro della
        // misura lo rialzerebbe).
        for mw in [potenza::IDLE_MW, potenza::BUSY_MW] {
            let r = match potenza::set_limit(rpc, mw) {
                Ok(()) => String::from("ok"),
                Err(e) => e,
            };
            out.push(format!("limite Dynamic Boost {} W {}: {}", mw / 1000, r, measure(gpu, rpc)?));
        }
        // Boost senza il flag CUDA (che su alcune GPU limita la memoria).
        let mut boost = [0u8; 8];
        boost[0] = 0x02;
        boost[4..8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        let r = ctl(rpc, (H_CLIENT, H_SUBDEVICE), 0x2080_0a9a, &boost);
        out.push(format!("boost senza CUDA {}: {}", r, measure(gpu, rpc)?));
        Ok(out)
    })();
    vram.free();
    prog.free(gpu);
    res.map(|v| v.join("; "))
}

/// Passo "potenza": sensori e stato della GPU a riposo con il limite di riposo e con
/// quello di lavoro, banda nel tempo dopo l'inizio del carico (con il limite già alto,
/// con il limite alzato insieme al carico come fa la gestione automatica, e con quello di
/// riposo) e consumo sotto carico. Gestione automatica spenta durante la prova.
pub(super) fn power_test() -> Result<String, String> {
    potenza::set_auto(false);
    let r = power_test_inner();
    potenza::set_auto(true);
    r
}

fn power_test_inner() -> Result<String, String> {
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    const LEN: u64 = 64 << 20;
    const GROUPS: u32 = 600;
    const LOAD_US: u64 = 1_500_000;
    const REST_US: u64 = 3_000_000;
    let threads = GROUPS * 256;
    let mut vram = VramSet(Vec::new());
    let mut prog = Program::new(gpu, rpc, LEGGI.get().0, LEGGI.get().1, 16)?;
    let res = (|| -> Result<Vec<String>, String> {
        let data = vram.take(LEN)?;
        let ob = vram.take(threads as u64 * 4)?;
        let mut lp = [0u8; 24];
        lp[0..8].copy_from_slice(&(VA_VRAM + data).to_le_bytes());
        lp[8..16].copy_from_slice(&(VA_VRAM + ob).to_le_bytes());
        lp[16..20].copy_from_slice(&((LEN / 16) as u32).to_le_bytes());
        lp[20..24].copy_from_slice(&threads.to_le_bytes());
        // Carico continuo per LOAD_US: banda di ogni lavoro (4 letture da 64 MiB) con il
        // momento in cui è finito; alla fine i sensori (aggiornati ogni 500 ms).
        let mut load = |gpu: &mut Gpu, rpc: &mut Rpc, raise: bool| -> Result<(Vec<(u64, f64)>, String), String> {
            let t0 = crate::arch::cpu::rdtsc();
            if raise {
                potenza::set_limit(rpc, potenza::BUSY_MW)?;
            }
            let mut v = Vec::new();
            while crate::arch::cpu::elapsed_us(t0) < LOAD_US {
                let mut cmds: Vec<u32> = Vec::new();
                for _ in 0..4 {
                    cmds.extend_from_slice(&prog.launch(&lp, [GROUPS, 1, 1]));
                    cmds.extend_from_slice(&canale::barrier());
                }
                let us = gpu.run(rpc, &cmds)?;
                v.push((crate::arch::cpu::elapsed_us(t0), LEN as f64 * 4.0 / us.max(1) as f64 / 1000.0));
            }
            Ok((v, potenza::sensors_text()))
        };
        // Banda media in finestre di tempo dall'inizio del carico.
        let windows = |v: &[(u64, f64)]| -> String {
            let edges = [0u64, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, LOAD_US];
            let mut parts = Vec::new();
            for w in edges.windows(2) {
                let xs: Vec<f64> = v.iter().filter(|(t, _)| *t > w[0] && *t <= w[1]).map(|(_, b)| *b).collect();
                if !xs.is_empty() {
                    parts.push(format!("{}-{} ms {:.0}", w[0] / 1000, w[1] / 1000, xs.iter().sum::<f64>() / xs.len() as f64));
                }
            }
            parts.join(", ")
        };
        let rest = || crate::arch::cpu::delay_us(REST_US);
        let mut out = Vec::new();
        out.push(format!("all'inizio: {}", potenza::sensors_text()));
        potenza::set_limit(rpc, potenza::IDLE_MW)?;
        rest();
        out.push(format!("a riposo con {} W: {}", potenza::IDLE_MW / 1000, potenza::sensors_text()));
        potenza::set_limit(rpc, potenza::BUSY_MW)?;
        rest();
        out.push(format!("a riposo con {} W: {}", potenza::BUSY_MW / 1000, potenza::sensors_text()));
        let (v, s) = load(gpu, rpc, false)?;
        out.push(format!("carico con il limite già a {} W: GB/s {}; sotto carico: {}", potenza::BUSY_MW / 1000, windows(&v), s));
        potenza::set_limit(rpc, potenza::IDLE_MW)?;
        rest();
        let (v, s) = load(gpu, rpc, true)?;
        out.push(format!("carico con il limite alzato all'inizio (automatico): GB/s {}; sotto carico: {}", windows(&v), s));
        potenza::set_limit(rpc, potenza::IDLE_MW)?;
        rest();
        let (v, s) = load(gpu, rpc, false)?;
        out.push(format!("carico con il limite di riposo {} W: GB/s {}; sotto carico: {}", potenza::IDLE_MW / 1000, windows(&v), s));
        rest();
        out.push(format!("di nuovo a riposo: {}", potenza::sensors_text()));
        // Scansione dei limiti: banda a regime (dopo 500 ms) e consumo sotto carico.
        let mut scan = Vec::new();
        for w in [90u32, 100, 110, 120, 130, 150] {
            potenza::set_limit(rpc, w * 1000)?;
            crate::arch::cpu::delay_us(1_000_000);
            let (v, _) = load(gpu, rpc, false)?;
            let xs: Vec<f64> = v.iter().filter(|(t, _)| *t > 500_000).map(|(_, b)| *b).collect();
            let gbs = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
            scan.push(format!("{} W {:.0} GB/s ({})", w, gbs, potenza::sensors_short()));
        }
        potenza::set_limit(rpc, potenza::IDLE_MW)?;
        out.push(format!("scansione dei limiti: {}", scan.join(", ")));
        Ok(out)
    })();
    vram.free();
    prog.free(gpu);
    res.map(|v| v.join("; "))
}

/// Radice quadrata (Newton; core non ha sqrt senza std): per la scala dell'attenzione.
fn sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = x;
    for _ in 0..30 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Tempi di `run` (cicli del TSC): preparazione, invio, attesa del token, copia dei logit;
/// l'ultimo conta i token. Per il profilo.
static RUN_TSC: [core::sync::atomic::AtomicU64; 5] = [const { core::sync::atomic::AtomicU64::new(0) }; 5];

impl NvModel {
    /// Posizioni dell'anello degli strati a finestra (0 = nessun anello: la cache KV
    /// tiene tutte le posizioni).
    pub fn ring(&self) -> usize {
        self.ring_snap.as_ref().map_or(0, |r| r.ring)
    }

    /// Copia degli anelli degli strati a finestra nella RAM di sistema (`save`) o loro
    /// ripristino dalla copia. Restituisce i microsecondi.
    pub fn ring_copy(&self, save: bool) -> Result<u64, String> {
        let Some(r) = &self.ring_snap else { return Ok(0) };
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let regions: Vec<(u64, u64, u64)> =
            r.parts.iter().map(|&(vram, off, len)| if save { (vram, r.va + off, len) } else { (r.va + off, vram, len) }).collect();
        gpu.copy_list(rpc, &regions)
    }

    /// Byte di una conversazione di `n` posizioni messa da parte nella RAM (strati senza
    /// anello fino a `n`, anelli interi); None se il modello non sta tutto sulla GPU.
    pub fn conv_bytes(&self, n: usize) -> Option<u64> {
        let s = self.side.as_ref()?;
        let per: u64 = s.parts.iter().map(|p| p.1).sum();
        let ring: u64 = self.ring_snap.as_ref().map_or(0, |r| r.parts.iter().map(|p| p.2).sum());
        Some(per * n as u64 + ring)
    }

    /// Copia una conversazione di `n` posizioni fra la cache della GPU e un buffer nella RAM
    /// di sistema (`buf_va`, indirizzo virtuale della GPU): `save` dalla GPU al buffer, se no
    /// il contrario. Con `ring_from_snapshot` gli anelli salvati sono quelli della copia fatta
    /// alla fine della domanda (dopo una domanda di passaggio quelli vivi non valgono).
    pub fn conv_copy(&self, save: bool, n: usize, buf_va: u64, ring_from_snapshot: bool) -> Result<u64, String> {
        let s = self.side.as_ref().ok_or("conversazioni da mettere da parte solo con il modello tutto sulla GPU")?;
        let mut regions: Vec<(u64, u64, u64)> = Vec::new();
        let mut off = 0u64;
        for &(vram, bpp, _) in &s.parts {
            let len = bpp * n as u64;
            regions.push(if save { (vram, buf_va + off, len) } else { (buf_va + off, vram, len) });
            off += len;
        }
        if let Some(r) = &self.ring_snap {
            for &(vram, snap_off, len) in &r.parts {
                let live_or_snap = if save && ring_from_snapshot { r.va + snap_off } else { vram };
                regions.push(if save { (live_or_snap, buf_va + off, len) } else { (buf_va + off, vram, len) });
                off += len;
            }
        }
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        gpu.copy_list(rpc, &regions)
    }

    /// Cache KV per il salvataggio sull'SSD: byte per posizione di ogni parte degli strati
    /// senza anello (ognuna ha `ctx` posizioni) e byte della copia degli anelli (0 = niente
    /// anelli). None se il modello non sta tutto sulla GPU.
    pub fn disk_layout(&self) -> Option<(Vec<u64>, u64)> {
        if self.kv_parts.is_empty() {
            return None;
        }
        Some((self.kv_parts.iter().map(|p| p.1).collect(), self.ring_snap.as_ref().map_or(0, |r| r.buf.len)))
    }

    /// Copia i byte `off..off + len` della parte `i` (vedi `disk_layout`) fra la VRAM e un
    /// buffer nella RAM di sistema (`buf_va`, indirizzo virtuale della GPU): `save` dalla VRAM
    /// al buffer, se no il contrario. Restituisce i microsecondi.
    pub fn disk_copy(&self, save: bool, i: usize, off: u64, len: u64, buf_va: u64) -> Result<u64, String> {
        let &(vram, bpp) = self.kv_parts.get(i).ok_or("parte della cache KV inesistente")?;
        if off + len > bpp * self.ctx as u64 {
            return Err(format!("byte {}..{} fuori dalla parte {} della cache KV", off, off + len, i));
        }
        let region = if save { (vram + off, buf_va, len) } else { (buf_va, vram + off, len) };
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        gpu.copy_list(rpc, &[region])
    }

    /// Copia degli anelli fatta alla fine della domanda (`ring_copy(true)`): indirizzo fisico
    /// e byte, per scriverla sull'SSD o rileggerla (poi `ring_copy(false)`). La CPU non la
    /// tocca mai: la scrivono e la leggono solo la GPU e l'SSD.
    pub fn ring_snap_phys(&self) -> Option<(u64, u64)> {
        self.ring_snap.as_ref().map(|r| (r.buf.pa, r.buf.len))
    }

    /// Posizioni che l'appoggio delle domande di passaggio può tenere (0 = niente appoggio).
    pub fn side_cap(&self) -> usize {
        self.side.as_ref().map_or(0, |s| s.cap)
    }

    /// Salva (`save`) o rimette a posto le posizioni `from..to` degli strati senza anello;
    /// nell'appoggio la posizione `base` è la prima. Restituisce i microsecondi.
    pub fn side_copy(&self, save: bool, base: usize, from: usize, to: usize) -> Result<u64, String> {
        let Some(s) = &self.side else { return Err(String::from("niente appoggio per le domande di passaggio")) };
        if from < base || to > base + s.cap || to > self.ctx {
            return Err(format!("posizioni {}..{} fuori dall'appoggio ({} da {})", from, to, s.cap, base));
        }
        if to <= from {
            return Ok(0);
        }
        let regions: Vec<(u64, u64, u64)> = s
            .parts
            .iter()
            .map(|&(vram, bpp, off)| {
                let v = vram + from as u64 * bpp;
                let b = s.va + off + (from - base) as u64 * bpp;
                let n = (to - from) as u64 * bpp;
                if save { (v, b, n) } else { (b, v, n) }
            })
            .collect();
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        gpu.copy_list(rpc, &regions)
    }

    /// 20 token veri dalla posizione `pos`: tempo per token e sue fasi lato CPU.
    pub fn time_tokens(&self, token: u32, pos: usize) -> Result<String, String> {
        for a in RUN_TSC.iter() {
            a.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        let t0 = crate::arch::cpu::rdtsc();
        for i in 0..20 {
            self.forward(token, pos + i)?;
        }
        let total = crate::arch::cpu::elapsed_us(t0) as f64 / 20.0;
        let hz = crate::arch::cpu::tsc_hz().max(1) as f64;
        let us = |i: usize| RUN_TSC[i].load(core::sync::atomic::Ordering::Relaxed) as f64 * 1e6 / hz / 20.0;
        Ok(format!(
            "20 token: {:.0} us l'uno ({:.1} token/s): preparazione {:.0} us, invio {:.0} us, attesa del lavoro {:.0} us, copia dei logit {:.0} us",
            total,
            1e6 / total,
            us(0),
            us(1),
            us(2),
            us(3)
        ))
    }

    /// Energia dell'inferenza: token al secondo, consumo e frequenze con vari limiti di
    /// potenza (4 s di generazione per limite dopo 1 s di riscaldamento, posizioni da 100),
    /// con la gestione automatica del limite spenta.
    pub fn energy(&self, token: u32) -> Result<String, String> {
        potenza::set_auto(false);
        let r = self.energy_inner(token);
        potenza::set_auto(true);
        r
    }

    fn energy_inner(&self, token: u32) -> Result<String, String> {
        let span = self.ctx.saturating_sub(101).clamp(1, 300);
        let set = |mw: u32, gfx: Option<u32>| -> Result<(), String> {
            let mut g = RPC.lock();
            let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
            potenza::set_limit(rpc, mw)?;
            potenza::set_gfx_clock(rpc, gfx)
        };
        let mut i = 0usize;
        let mut out = Vec::new();
        // Limite di potenza in W e frequenza della grafica bloccata (None = libera).
        let configs: [(u32, Option<u32>); 6] = [(150, None), (130, None), (150, Some(2600)), (150, Some(2400)), (150, Some(2100)), (150, Some(1800))];
        for (w, gfx) in configs {
            if let Err(e) = set(w * 1000, gfx) {
                out.push(format!("{} W, grafica {:?}: {}", w, gfx, e));
                continue;
            }
            let mut run = |us: u64| -> Result<usize, String> {
                let t0 = crate::arch::cpu::rdtsc();
                let mut n = 0;
                while crate::arch::cpu::elapsed_us(t0) < us {
                    self.forward(token, 100 + i % span)?;
                    i += 1;
                    n += 1;
                }
                Ok(n)
            };
            run(1_000_000)?;
            let t0 = crate::arch::cpu::rdtsc();
            let n = run(4_000_000)?;
            let tps = n as f64 * 1e6 / crate::arch::cpu::elapsed_us(t0).max(1) as f64;
            let joule = potenza::sensors()
                .and_then(|s| s.avg_mw.filter(|a| *a > 0).or(s.gpu_mw))
                .map(|mw| format!(", {:.2} J/token", mw as f64 / 1000.0 / tps))
                .unwrap_or_default();
            let label = gfx.map(|m| format!(", grafica a {} MHz", m)).unwrap_or_default();
            out.push(format!("{} W{}: {:.1} token/s ({}{})", w, label, tps, potenza::sensors_short(), joule));
        }
        set(potenza::IDLE_MW, None)?;
        Ok(out.join("; "))
    }

    /// Profilo di un token alla posizione `pos`: dopo ogni lancio una barriera e un
    /// semaforo con il timestamp della GPU; tempi sommati per programma.
    pub fn profile(&self, token: u32, pos: usize) -> Result<String, String> {
        if pos >= self.ctx {
            return Err(String::from("posizione oltre il contesto"));
        }
        self.set_pos(token, pos);
        let (n, total, us, top) = Self::profile_list(&self.launches(pos))?;
        Ok(format!(
            "un token alla posizione {}: {} lanci, {:.0} us di GPU (timestamp), {} us in tutto; per programma (nome x gruppi): {}",
            pos,
            n,
            total as f64 / 1e3,
            us,
            top
        ))
    }

    /// Profilo di un blocco pieno della domanda a blocchi (NB token da `pos0`, logit
    /// compresi).
    pub fn profile_batch(&self, token: u32, pos0: usize) -> Result<String, String> {
        let b = self.batch.as_ref().ok_or("domanda a blocchi non disponibile")?;
        self.set_batch(b, &[token; NB], pos0)?;
        let (n, total, us, top) = Self::profile_list(&b.launches())?;
        Ok(format!(
            "un blocco di {} token dalla posizione {}: {} lanci, {:.0} us di GPU ({:.0} us per token), {} us in tutto; per programma (nome x gruppi): {}",
            NB,
            pos0,
            n,
            total as f64 / 1e3,
            total as f64 / 1e3 / NB as f64,
            us,
            top
        ))
    }

    /// Esegue una lista di lanci con una barriera e un semaforo con il timestamp della GPU
    /// dopo ognuno: lanci, ns di GPU, us in tutto e tempi sommati per programma.
    fn profile_list(list: &[Launch]) -> Result<(usize, u64, u64, String), String> {
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        let n = list.len();
        let (ts, ts_va) = sys_buf(gpu, (n as u64 + 1) * 16)?;
        let sem = |slot: usize| -> [u32; 7] {
            let va = ts_va + slot as u64 * 16;
            // SEM_EXECUTE: RELEASE, RELEASE_WFI (bit 20), RELEASE_TIMESTAMP (bit 25).
            [canale::mhdr(0x5c, 4), va as u32, (va >> 32) as u32, slot as u32, 0, canale::mhdr(0x6c, 1), 1 | (1 << 20) | (1 << 25)]
        };
        let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
        let mut cmds: Vec<u32> = Vec::with_capacity(n * 14 + 8);
        cmds.extend_from_slice(&sem(0));
        for (i, (l, _, _, _)) in list.iter().enumerate() {
            cmds.extend_from_slice(l);
            cmds.extend_from_slice(&b);
            cmds.extend_from_slice(&sem(i + 1));
        }
        let res = gpu.run(rpc, &cmds);
        crate::arch::cpu::clflush_range(ts.pa, ts.len);
        let t: Vec<u64> = (0..=n).map(|i| ts.r64(i * 16 + 8)).collect();
        gpu.vmm.unmap_4k(ts_va, ts.len);
        crate::phys::free(ts.pa, ts.len);
        let us = res?;
        // Somme per programma (e per numero di gruppi, che distingue le matrici).
        let mut by: Vec<(String, u64, usize)> = Vec::new();
        for (i, (_, _, name, groups)) in list.iter().enumerate() {
            let d = t[i + 1].wrapping_sub(t[i]);
            let key = format!("{}x{}", name, groups);
            match by.iter_mut().find(|e| e.0 == key) {
                Some(e) => {
                    e.1 += d;
                    e.2 += 1;
                }
                None => by.push((key, d, 1)),
            }
        }
        by.sort_by(|a, b| b.1.cmp(&a.1));
        let total = t[n].wrapping_sub(t[0]);
        let top: Vec<String> = by
            .iter()
            .take(14)
            .map(|(k, d, c)| format!("{} {} lanci {:.0} us ({:.1} us l'uno, {:.0}%)", k, c, *d as f64 / 1e3, *d as f64 / 1e3 / *c as f64, *d as f64 * 100.0 / total.max(1) as f64))
            .collect();
        Ok((n, total, us, top.join("; ")))
    }

    /// Un token alla posizione `pos`: restituisce i logit (nella RAM di sistema).
    /// Token per blocco della domanda a blocchi (0 se non c'è).
    pub fn batch_size(&self) -> usize {
        if self.batch.is_some() { NB } else { 0 }
    }

    /// Domanda a blocchi: elabora `tokens` (da 1 a NB) alle posizioni da `pos0` in un
    /// lavoro solo e ne scrive K e V nella cache; con `logits` restituisce i logit
    /// dell'ultimo token (gli altri blocchi della domanda non ne hanno bisogno).
    pub fn forward_batch(&self, tokens: &[u32], pos0: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        let b = self.batch.as_ref().ok_or("domanda a blocchi non disponibile")?;
        if !b.embed {
            return Err(String::from("modello diviso: servono gli stati residui della CPU (forward_batch_x)"));
        }
        self.set_batch(b, tokens, pos0)?;
        self.run_batch(b, logits, None)
    }

    /// Come `forward_batch`, con i vettori d'ingresso (n × n_embd: righe di embedding o
    /// vettori d'immagine) al posto della ricerca dell'embedding.
    pub fn forward_batch_x(&self, vecs: &[f32], pos0: usize, logits: bool) -> Result<Option<&[f32]>, String> {
        let b = self.batch.as_ref().ok_or("domanda a blocchi non disponibile")?;
        let n = vecs.len() / self.n_embd;
        if n == 0 || n > NB || vecs.len() != n * self.n_embd {
            return Err(String::from("vettori del blocco non validi"));
        }
        self.set_batch(b, &alloc::vec![0u32; n], pos0)?;
        // Negli ultimi n posti del blocco.
        let off = (NB - n) * self.n_embd;
        let dst = unsafe { core::slice::from_raw_parts_mut(b.xin.pa as *mut f32, NB * self.n_embd) };
        dst[off..].copy_from_slice(vecs);
        crate::arch::cpu::clflush_range(b.xin.pa, (NB * self.n_embd * 4) as u64);
        self.run_batch(b, logits, Some((off * 4) as u64))
    }

    /// Controllo del blocco (posizioni e token) e griglia dell'attenzione.
    fn set_batch(&self, b: &Batch, tokens: &[u32], pos0: usize) -> Result<(), String> {
        let n = tokens.len();
        if n == 0 || n > NB {
            return Err(format!("blocco di {} token (da 1 a {})", n, NB));
        }
        let last = pos0 + n - 1;
        if last >= self.ctx {
            return Err(String::from("contesto pieno"));
        }
        // I token negli ultimi posti: l'ultimo è sempre nel posto NB - 1.
        let first = NB - n;
        for (i, v) in [pos0 as u32, first as u32, last as u32, 0].into_iter().enumerate() {
            b.ctl.w32(4 * i, v);
        }
        for slot in 0..NB {
            b.ctl.w32(16 + 4 * slot, if slot >= first { tokens[slot - first] } else { 0 });
        }
        crate::arch::cpu::clflush_range(b.ctl.pa, (16 + 4 * NB) as u64);
        b.last.store(last, core::sync::atomic::Ordering::Relaxed);
        for &(slot, win, heads) in &b.attn_slots {
            // Con la finestra i pezzi partono dal blocco da 256 del primo token visto.
            let lo = if win > 0 && pos0 + 1 > win { pos0 + 1 - win } else { 0 };
            let groups = (heads * (last / 256 - lo / 256 + 1).min(b.pslots)) as u32;
            let off = slot * QMD_SLOT + canale::QMD_GRID_X[ada() as usize] * 4;
            b.arena.qmds.w32(off, groups);
            crate::arch::cpu::clflush_range(b.arena.qmds.pa + off as u64, 4);
        }
        Ok(())
    }

    /// `x_off`: vettori d'ingresso già nella RAM (byte dall'inizio del blocco): si copiano
    /// nella VRAM e si salta il lancio dell'embedding.
    fn run_batch(&self, b: &Batch, logits: bool, x_off: Option<u64>) -> Result<Option<&[f32]>, String> {
        let seq = self.submit_batch(b, logits, x_off)?;
        self.wait_batch(seq, logits)
    }

    /// Manda il blocco alla GPU (dopo aver copiato nella VRAM i vettori d'ingresso, se ci
    /// sono): restituisce il numero del lavoro da aspettare.
    fn submit_batch(&self, b: &Batch, logits: bool, x_off: Option<u64>) -> Result<u32, String> {
        let mut g = RPC.lock();
        let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
        let mut gl = GPU.lock();
        let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
        if let Some(off) = x_off {
            let len = (NB * self.n_embd * 4) as u64 - off;
            gpu.copy(rpc, VA_SYS + b.xin.pa + off, b.x_vram + off, len)?;
        }
        let bw = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
        let end = if logits { b.cmds.len() } else { b.logits_from };
        let skip = if x_off.is_some() && b.embed { 1 } else { 0 };
        let mut cmds: Vec<u32> = Vec::with_capacity(end * 8);
        let list = b.launches();
        for (l, wait, _, _) in &list[skip..end] {
            cmds.extend_from_slice(l);
            if *wait {
                cmds.extend_from_slice(&bw);
            }
        }
        gpu.submit(rpc, &cmds)
    }

    /// Aspetta il lavoro `seq` di un blocco; con `logits` li copia nella RAM.
    fn wait_batch(&self, seq: u32, logits: bool) -> Result<Option<&[f32]>, String> {
        {
            let mut g = RPC.lock();
            let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
            let mut gl = GPU.lock();
            let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
            gpu.wait(rpc, seq, 10_000_000)?;
            if !logits {
                return Ok(None);
            }
            gpu.copy(rpc, self.logits_vram, VA_SYS + self.logits.pa, (self.n_vocab as u64 * 4).next_multiple_of(4))?;
        }
        Ok(Some(unsafe { core::slice::from_raw_parts(self.logits.pa as *const f32, self.n_vocab) }))
    }

    /// Come `forward_batch_x`, senza aspettare la fine: intanto la CPU calcola i suoi strati
    /// del blocco dopo (modello diviso). Va chiuso con `batch_x_finish` (stesso `logits`)
    /// prima di qualunque altro lavoro sulla GPU.
    pub fn batch_x_start(&self, vecs: &[f32], pos0: usize, logits: bool) -> Result<(), String> {
        let b = self.batch.as_ref().ok_or("domanda a blocchi non disponibile")?;
        let n = vecs.len() / self.n_embd;
        if n == 0 || n > NB || vecs.len() != n * self.n_embd {
            return Err(String::from("vettori del blocco non validi"));
        }
        if self.pending.load(core::sync::atomic::Ordering::Relaxed) != 0 {
            return Err(String::from("un blocco è ancora in corso sulla GPU"));
        }
        self.set_batch(b, &alloc::vec![0u32; n], pos0)?;
        let off = (NB - n) * self.n_embd;
        let dst = unsafe { core::slice::from_raw_parts_mut(b.xin.pa as *mut f32, NB * self.n_embd) };
        dst[off..].copy_from_slice(vecs);
        crate::arch::cpu::clflush_range(b.xin.pa, (NB * self.n_embd * 4) as u64);
        let seq = self.submit_batch(b, logits, Some((off * 4) as u64))?;
        self.pending.store(seq as u64 + 1, core::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Fine del blocco di `batch_x_start`: i logit dell'ultimo token se chiesti.
    pub fn batch_x_finish(&self, logits: bool) -> Result<Option<&[f32]>, String> {
        let p = self.pending.swap(0, core::sync::atomic::Ordering::Relaxed);
        if p == 0 {
            return Err(String::from("nessun blocco in corso sulla GPU"));
        }
        self.wait_batch((p - 1) as u32, logits)
    }

    pub fn forward(&self, token: u32, pos: usize) -> Result<&[f32], String> {
        if self.cpu_embed {
            return Err(String::from("modello diviso: serve lo stato della CPU (forward_x)"));
        }
        if self.mid.is_some() {
            return Err(String::from("tappa in mezzo: niente logit (forward_state)"));
        }
        self.run(token, pos, false)
    }

    /// Tappa in mezzo di un modello diviso fra i PC: strati `first_layer..end_layer` di un
    /// token (dall'embedding, o da `x` se la CPU ha fatto gli strati prima) e stato residuo
    /// dopo l'ultimo.
    pub fn forward_state(&self, token: u32, x: Option<&[f32]>, pos: usize) -> Result<&[f32], String> {
        let (out, _) = self.mid.as_ref().ok_or("non è una tappa in mezzo")?;
        match x {
            Some(x) => {
                let xin = self.xin.as_ref().ok_or("ingresso dalla CPU non preparato")?;
                if x.len() < self.n_embd {
                    return Err(String::from("stato residuo troppo corto"));
                }
                let dst = unsafe { core::slice::from_raw_parts_mut(xin.pa as *mut f32, self.n_embd) };
                dst.copy_from_slice(&x[..self.n_embd]);
                crate::arch::cpu::clflush_range(xin.pa, self.n_embd as u64 * 4);
                self.run(0, pos, true)?;
            }
            None if self.cpu_embed => return Err(String::from("modello diviso: serve lo stato della CPU")),
            None => {
                self.run(token, pos, false)?;
            }
        }
        Ok(unsafe { core::slice::from_raw_parts(out.pa as *const f32, self.n_embd) })
    }

    /// Tappa in mezzo, domanda a blocchi: stati residui dopo l'ultimo strato dei token del
    /// blocco (dai vettori della CPU `vecs`, n × n_embd, o dai `tokens` se la GPU parte
    /// dall'embedding), un token dopo l'altro.
    pub fn batch_states(&self, tokens: &[u32], vecs: Option<&[f32]>, pos0: usize) -> Result<Vec<f32>, String> {
        let b = self.batch.as_ref().ok_or("domanda a blocchi non disponibile")?;
        let (out, src) = b.xout.as_ref().ok_or("non è una tappa in mezzo")?;
        let e = self.n_embd;
        let (n, x_off) = match vecs {
            Some(v) => {
                let n = v.len() / e;
                if n == 0 || n > NB || v.len() != n * e {
                    return Err(String::from("vettori del blocco non validi"));
                }
                self.set_batch(b, &alloc::vec![0u32; n], pos0)?;
                let off = (NB - n) * e;
                let dst = unsafe { core::slice::from_raw_parts_mut(b.xin.pa as *mut f32, NB * e) };
                dst[off..].copy_from_slice(v);
                crate::arch::cpu::clflush_range(b.xin.pa, (NB * e * 4) as u64);
                (n, Some((off * 4) as u64))
            }
            None if !b.embed => return Err(String::from("modello diviso: servono gli stati residui della CPU")),
            None => {
                self.set_batch(b, tokens, pos0)?;
                (tokens.len(), None)
            }
        };
        let seq = self.submit_batch(b, true, x_off)?;
        // I token stanno negli ultimi n posti.
        let off = ((NB - n) * e * 4) as u64;
        let len = (n * e * 4) as u64;
        {
            let mut g = RPC.lock();
            let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
            let mut gl = GPU.lock();
            let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
            gpu.wait(rpc, seq, 10_000_000)?;
            gpu.copy(rpc, src + off, VA_SYS + out.pa + off, len)?;
        }
        // Copia del copy engine: coerente con le cache della CPU (vedi `run`).
        let s = unsafe { core::slice::from_raw_parts((out.pa + off) as *const f32, n * e) };
        Ok(s.to_vec())
    }

    /// Strati della GPU e uscita a partire da `x` nella RAM: lo stato residuo calcolato
    /// dalla CPU (modello diviso: embedding e primi strati) oppure, con il modello tutto
    /// sulla GPU, il vettore che prende il posto della riga di embedding (immagini).
    /// Restituisce i logit.
    pub fn forward_x(&self, x: &[f32], pos: usize) -> Result<&[f32], String> {
        if self.mid.is_some() {
            return Err(String::from("tappa in mezzo: niente logit (forward_state)"));
        }
        let xin = self.xin.as_ref().ok_or("ingresso dalla CPU non preparato")?;
        if x.len() < self.n_embd {
            return Err(String::from("stato residuo troppo corto"));
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(xin.pa as *mut f32, self.n_embd) };
        dst.copy_from_slice(&x[..self.n_embd]);
        crate::arch::cpu::clflush_range(xin.pa, self.n_embd as u64 * 4);
        self.run(0, pos, true)
    }

    fn run(&self, token: u32, pos: usize, with_x: bool) -> Result<&[f32], String> {
        if pos >= self.ctx {
            return Err(String::from("contesto pieno"));
        }
        let t0 = crate::arch::cpu::rdtsc();
        self.set_pos(token, pos);
        {
            let mut g = RPC.lock();
            let rpc = g.as_mut().ok_or("GSP-RM non avviato")?;
            let mut gl = GPU.lock();
            let gpu = gl.as_mut().ok_or("canale di calcolo non pronto")?;
            // Stato della CPU nella VRAM con il copy engine (lavoro a sé, prima del token).
            if let (true, Some(xin)) = (with_x, &self.xin) {
                gpu.copy(rpc, VA_SYS + xin.pa, self.x_vram, self.n_embd as u64 * 4)?;
            }
            let b = barrier_words(BARRIER.load(core::sync::atomic::Ordering::Relaxed));
            let mut cmds: Vec<u32> = Vec::with_capacity(self.cmds.len() * 6);
            let skip = if with_x { self.embed_cmds } else { 0 };
            let list = self.launches(pos);
            for (l, wait, _, _) in &list[skip..] {
                cmds.extend_from_slice(l);
                if *wait {
                    cmds.extend_from_slice(&b);
                }
            }
            let t1 = crate::arch::cpu::rdtsc();
            // Il lavoro del token, poi la copia dei logit nella RAM di sistema: lavori in
            // ordine nello stesso canale, basta aspettare la copia.
            let seq = gpu.submit(rpc, &cmds)?;
            let t2 = crate::arch::cpu::rdtsc();
            gpu.wait(rpc, seq, 3_000_000)?;
            let t3 = crate::arch::cpu::rdtsc();
            match &self.mid {
                // Tappa in mezzo: lo stato residuo al posto dei logit.
                Some((out, src)) => gpu.copy(rpc, *src, VA_SYS + out.pa, self.n_embd as u64 * 4)?,
                None => gpu.copy(rpc, self.logits_vram, VA_SYS + self.logits.pa, (self.n_vocab as u64 * 4).next_multiple_of(4))?,
            };
            let t4 = crate::arch::cpu::rdtsc();
            for (i, (a, b)) in [(t0, t1), (t1, t2), (t2, t3), (t3, t4)].iter().enumerate() {
                RUN_TSC[i].fetch_add(b - a, core::sync::atomic::Ordering::Relaxed);
            }
            RUN_TSC[4].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        // Niente clflush: il copy engine scrive nella RAM con lo snoop (coerente con le
        // cache della CPU; provato con 256 MiB nel passo "memoria").
        Ok(unsafe { core::slice::from_raw_parts(self.logits.pa as *const f32, self.n_vocab) })
    }

    /// Lista dei lanci di un token alla posizione `pos`: con le alternative (attn_gqa16) dalla
    /// posizione GQA_FROM.
    fn launches(&self, pos: usize) -> Vec<Launch> {
        let mut v = self.cmds.clone();
        let from = GQA_FROM.load(core::sync::atomic::Ordering::Relaxed);
        if from > 0 && pos >= from {
            for &(i, l) in &self.alt {
                v[i] = l;
            }
        }
        v
    }

    /// Posizione e token per i programmi; griglia di attn_part = teste * blocchi da 256
    /// posizioni fino a quella corrente (gli altri gruppi uscirebbero subito).
    fn set_pos(&self, token: u32, pos: usize) {
        self.ctl.w32(0, pos as u32);
        self.ctl.w32(4, token);
        crate::arch::cpu::clflush_range(self.ctl.pa, 8);
        for &(slot, win, heads, cap) in &self.attn_slots {
            // Con la finestra i gruppi partono dal primo blocco da 256 che la tocca.
            let lo = if win > 0 && pos + 1 > win { pos + 1 - win } else { 0 };
            let blocks = pos / 256 - lo / 256 + 1;
            let groups = (heads * if cap > 0 { blocks.min(cap) } else { blocks }) as u32;
            let off = slot * QMD_SLOT + canale::QMD_GRID_X[ada() as usize] * 4;
            self.arena.qmds.w32(off, groups);
            crate::arch::cpu::clflush_range(self.arena.qmds.pa + off as u64, 4);
        }
    }
}

/// Qwen4-35B-A3B (qwen4exp): motore a parte, con i suoi programmi.
#[path = "nvidia_qwen4.rs"]
pub(crate) mod qwen4;

/// Moduli visivi (mmproj): codifica delle immagini.
#[path = "nvidia_visione.rs"]
pub(crate) mod visione;
