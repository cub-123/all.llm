//! Riposo delle GPU: dopo `seconds()` secondi senza lavori le GPU lasciano le prestazioni
//! massime (AMD: motore e memoria al livello più basso della tabella PowerPlay; NVIDIA: tolto
//! il boost chiesto a GSP-RM, la GPU scende da sola in P8) e il primo lavoro le riporta su in
//! pochi millisecondi. Il modello resta nella VRAM. Lo applicano i driver (`amdgpu::tick`,
//! `nvidia::tick` una volta al secondo; il risveglio prima di ogni lavoro). Il tempo si sceglie
//! dalla pagina (`POST /api/riposo`) e si salva nell'archivio dell'SSD (`impostazioni/riposo`).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Secondi senza lavori prima del riposo (0 = mai).
static SECONDS: AtomicU64 = AtomicU64::new(DEFAULT_S);
pub const DEFAULT_S: u64 = 60;
/// Valore cambiato dalla pagina, da salvare dal ciclo principale.
static DIRTY: AtomicBool = AtomicBool::new(false);
const SETTINGS: &str = "impostazioni/riposo";

pub fn seconds() -> u64 {
    SECONDS.load(Relaxed)
}

pub fn set_seconds(s: u64) {
    SECONDS.store(s, Relaxed);
}

/// Dalla pagina: vale subito e si salva sull'SSD (dal ciclo principale, `save`).
pub fn choose(s: u64) {
    set_seconds(s);
    DIRTY.store(true, Relaxed);
}

/// All'avvio, dopo i dischi: il valore scelto, se salvato.
pub fn load() {
    if let Some(s) = crate::disco::archive_get(SETTINGS).and_then(|v| core::str::from_utf8(&v).ok().and_then(|t| t.trim().parse::<u64>().ok())) {
        set_seconds(s);
        crate::info!("Riposo delle GPU: {}", text(s));
    }
}

/// Dal ciclo principale: salva il valore cambiato dalla pagina.
pub fn save() {
    if !DIRTY.swap(false, Relaxed) || !crate::disco::has_system() {
        return;
    }
    let s = alloc::format!("{}", seconds());
    if let Err(e) = crate::disco::archive_store(SETTINGS, s.as_bytes()) {
        crate::warn!("Riposo delle GPU: impostazione non salvata ({})", e);
    }
}

fn text(s: u64) -> alloc::string::String {
    if s == 0 { alloc::string::String::from("spento") } else { alloc::format!("dopo {} s senza lavori", s) }
}

/// Testo del passo di prova "riposo-N" (uguale per i due driver; non si salva).
pub fn set_text(s: u64) -> alloc::string::String {
    set_seconds(s);
    if s == 0 {
        alloc::string::String::from("riposo delle GPU spento: frequenze di lavoro sempre (vale subito)")
    } else {
        alloc::format!("GPU a riposo dopo {} s senza lavori (vale subito)", s)
    }
}
