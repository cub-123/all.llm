//! Inferenza sulla GPU NVIDIA: programmi di calcolo compilati con NAK
//! (`kernel/src/gpu/nvidia/*.comp`, `tools/nak-compila.sh`) e prove contro la CPU.
//!
//! Primo passo ("matvec"): prodotto matrice-vettore con i pesi Q8_0 riordinati come per
//! la GPU AMD (valori int8 riga dopo riga, poi le scale in f32), barriere fra lanci
//! dipendenti e misura della banda della VRAM.

use super::canale::{self, Gpu, GPU};
use super::mem::{self, VA_SYS};
use super::*;
use allm_llm::gguf::GgmlType;

/// Varianti di matvec_q8.comp: pezzi da 16 valori letti insieme da ogni thread (UNROLL).
static MATVEC_Q8: [(u32, &[u8], &[u8; 384]); 3] = [
    (1, include_bytes!("gpu/nvidia/matvec_q8_u1.bin"), include_bytes!("gpu/nvidia/matvec_q8_u1.qmd")),
    (2, include_bytes!("gpu/nvidia/matvec_q8_u2.bin"), include_bytes!("gpu/nvidia/matvec_q8_u2.qmd")),
    (4, include_bytes!("gpu/nvidia/matvec_q8_u4.bin"), include_bytes!("gpu/nvidia/matvec_q8_u4.qmd")),
];
/// Misura della banda della VRAM con sole letture.
static LEGGI_CODE: &[u8] = include_bytes!("gpu/nvidia/leggi.bin");
static LEGGI_QMD: &[u8; 384] = include_bytes!("gpu/nvidia/leggi.qmd");
/// Righe per gruppo di matvec_q8 (256 thread, un warp per riga).
const MATVEC_ROWS_PER_GROUP: u32 = 8;

/// Byte di parametri (cbuf 0) e di QMD per lancio.
const PARAMS_SLOT: usize = 256;
const QMD_SLOT: usize = 512;

/// Programma compilato con NAK: codice nella VRAM, anello di posti per i parametri e i
/// QMD dei lanci (un lavoro non deve lanciarlo più volte dei posti).
pub(super) struct Program {
    code_pa: u64,
    code_len: u64,
    code_va: u64,
    template: &'static [u8; 384],
    params: Buf,
    params_va: u64,
    qmds: Buf,
    qmds_va: u64,
    slots: usize,
    next: usize,
}

impl Program {
    pub fn new(gpu: &mut Gpu, rpc: &mut Rpc, code: &[u8], template: &'static [u8; 384], slots: usize) -> Result<Program, String> {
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
        let q = canale::qmd(self.template, self.code_va, self.params_va + (slot * PARAMS_SLOT) as u64, grid);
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

/// Passo "matvec": prodotto matrice-vettore Q8_0 sulla GPU contro la CPU, catena di due
/// prodotti senza e con barriera, banda della VRAM con una matrice più grande della L2.
pub(super) fn matvec_test() -> Result<String, String> {
    let mut g = RPC.lock();
    let rpc = g.as_mut().ok_or("GSP-RM non avviato (prima i passi gsp e info)")?;
    let mut gl = GPU.lock();
    let gpu = gl.as_mut().ok_or("canale di calcolo non pronto (prima il passo calcolo)")?;
    let mut out: Vec<String> = Vec::new();
    let mut progs: Vec<Program> = Vec::new();
    for (_, code, qmd) in MATVEC_Q8.iter() {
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
        let mut rp = Program::new(gpu, rpc, LEGGI_CODE, LEGGI_QMD, 16)?;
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
