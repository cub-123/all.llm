//! Console unificata: seriale + framebuffer + copia in memoria del registro
//! di avvio (salvata su file prima di lasciare il firmware).

use crate::drivers::framebuffer::FbConsole;
use crate::drivers::serial::Serial;
use crate::net::console::NetConsole;
use alloc::string::String;
use core::fmt::{self, Write};
use spin::Mutex;

pub struct Console {
    serial: Option<Serial>,
    fb: Option<FbConsole>,
    capture: Option<String>,
    net: Option<NetConsole>,
}

impl Console {
    fn write_all(&mut self, s: &str) {
        if let Some(se) = self.serial.as_mut() {
            se.write_str(s);
        }
        if let Some(fb) = self.fb.as_mut() {
            fb.write_str(s);
        }
        if let Some(net) = self.net.as_mut() {
            net.push(s);
        }
        if let Some(cap) = self.capture.as_mut().filter(|c| c.len() < HISTORY_MAX) {
            // Nel registro niente sequenze di colore ANSI.
            let mut in_esc = false;
            for c in s.chars() {
                if in_esc {
                    if c.is_ascii_alphabetic() {
                        in_esc = false;
                    }
                } else if c == '\x1b' {
                    in_esc = true;
                } else {
                    cap.push(c);
                }
            }
        }
    }
}

impl Write for Console {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.write_all(s);
        Ok(())
    }
}

pub static CONSOLE: Mutex<Console> = Mutex::new(Console { serial: None, fb: None, capture: None, net: None });

pub fn init_serial() -> bool {
    let s = Serial::probe();
    let ok = s.is_some();
    CONSOLE.lock().serial = s;
    ok
}

pub fn set_framebuffer(fb: FbConsole) {
    CONSOLE.lock().fb = Some(fb);
}

/// Limite del registro in memoria (tutto quello che è stato stampato dall'avvio).
const HISTORY_MAX: usize = 8 * 1024 * 1024;

fn replay(net: &mut NetConsole, history: &str) {
    net.push("\n--- all.llm: registro dall'inizio dell'avvio ---\n");
    net.push(history);
    net.push("--- fine del registro accumulato, da qui in diretta ---\n");
    net.flush();
}

/// Attiva la console di rete, inviando prima il registro accumulato dall'avvio.
pub fn set_net(mut net: NetConsole) {
    let mut c = CONSOLE.lock();
    if let Some(cap) = c.capture.as_ref() {
        replay(&mut net, cap);
    }
    c.net = Some(net);
}

/// Ritrasmette tutto il registro sulla console di rete (dopo un'interruzione).
pub fn replay_history_to_net() {
    let mut c = CONSOLE.lock();
    let Console { capture, net, .. } = &mut *c;
    if let (Some(cap), Some(net)) = (capture.as_ref(), net.as_mut()) {
        replay(net, cap);
    }
}

pub fn with_net<R>(f: impl FnOnce(&mut NetConsole) -> R) -> Option<R> {
    CONSOLE.lock().net.as_mut().map(f)
}

pub fn start_capture() {
    CONSOLE.lock().capture = Some(String::with_capacity(64 * 1024));
}

/// Aggiunge testo solo al registro su file.
pub fn capture_only(s: &str) {
    if let Some(cap) = CONSOLE.lock().capture.as_mut() {
        cap.push_str(s);
    }
}

/// Copia del registro accumulato dall'avvio.
pub fn history() -> Option<String> {
    CONSOLE.lock().capture.clone()
}

/// Testo solo per chi è davanti al PC: schermo e seriale, non la console di rete né il
/// registro (per esempio il codice per configurare l'accesso).
pub fn local_only(s: &str) {
    let mut c = CONSOLE.lock();
    if let Some(se) = c.serial.as_mut() {
        se.write_str(s);
    }
    if let Some(fb) = c.fb.as_mut() {
        fb.write_str(s);
        fb.flush();
    }
}

pub fn with_fb<R>(f: impl FnOnce(&mut FbConsole) -> R) -> Option<R> {
    let mut c = CONSOLE.lock();
    let r = c.fb.as_mut().map(f);
    if let Some(fb) = c.fb.as_mut() {
        fb.flush();
    }
    r
}

pub fn _print(args: fmt::Arguments) {
    let mut c = CONSOLE.lock();
    let _ = c.write_fmt(args);
    if let Some(fb) = c.fb.as_mut() {
        fb.flush();
    }
    if let Some(net) = c.net.as_mut() {
        net.flush();
    }
}

/// Solo schermo e seriale, anche se il lock è tenuto da una CPU ferma (sorveglianza): niente
/// registro né console di rete, che possono allocare.
pub fn emergency_local(args: fmt::Arguments) {
    struct Local<'a>(&'a mut Console);
    impl Write for Local<'_> {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            if let Some(se) = self.0.serial.as_mut() {
                se.write_str(s);
            }
            if let Some(fb) = self.0.fb.as_mut() {
                fb.write_str(s);
            }
            Ok(())
        }
    }
    if CONSOLE.is_locked() {
        unsafe { CONSOLE.force_unlock() };
    }
    let mut c = CONSOLE.lock();
    let _ = Local(&mut c).write_fmt(args);
    if let Some(fb) = c.fb.as_mut() {
        fb.flush();
    }
}

/// Stampa anche se il lock è tenuto da codice interrotto (panic, eccezioni).
pub fn emergency(args: fmt::Arguments) {
    if CONSOLE.is_locked() {
        unsafe { CONSOLE.force_unlock() };
    }
    _print(args);
}

#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => { $crate::console::_print(format_args!($($arg)*)) };
}

#[macro_export]
macro_rules! kprintln {
    () => { $crate::kprint!("\n") };
    ($($arg:tt)*) => { $crate::console::_print(format_args!("{}\n", format_args!($($arg)*))) };
}

/// Titolo di sezione.
#[macro_export]
macro_rules! section {
    ($($arg:tt)*) => { $crate::kprintln!("\n\x1b[1;96m== {} ==\x1b[0m", format_args!($($arg)*)) };
}

/// Riga "ok".
#[macro_export]
macro_rules! ok {
    ($($arg:tt)*) => { $crate::kprintln!("  \x1b[92m[ ok ]\x1b[0m {}", format_args!($($arg)*)) };
}

/// Riga di avviso.
#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::kprintln!("  \x1b[93m[ !! ]\x1b[0m {}", format_args!($($arg)*)) };
}

/// Riga informativa.
#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::kprintln!("         {}", format_args!($($arg)*)) };
}
