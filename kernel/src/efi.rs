//! Interfacce UEFI minime, scritte a mano.
//!
//! Le usiamo solo nella fase di avvio, prima di `ExitBootServices`: dopo,
//! il firmware non è più coinvolto e l'hardware è gestito interamente dal
//! kernel. Le strutture seguono la specifica UEFI 2.10 (layout x86-64).

#![allow(dead_code)]

use alloc::vec::Vec;
use core::ffi::c_void;
use core::ptr::{null, null_mut};

pub type Handle = *mut c_void;
pub type Status = usize;

const ERROR_BIT: usize = 1 << 63;
pub const SUCCESS: Status = 0;
pub const INVALID_PARAMETER: Status = ERROR_BIT | 2;
pub const UNSUPPORTED: Status = ERROR_BIT | 3;
pub const BUFFER_TOO_SMALL: Status = ERROR_BIT | 5;
pub const NOT_FOUND: Status = ERROR_BIT | 14;

pub fn is_error(s: Status) -> bool {
    s & ERROR_BIT != 0
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Guid {
    pub a: u32,
    pub b: u16,
    pub c: u16,
    pub d: [u8; 8],
}

impl Guid {
    pub const fn new(a: u32, b: u16, c: u16, d: [u8; 8]) -> Self {
        Self { a, b, c, d }
    }
}

pub const ACPI_20_TABLE_GUID: Guid =
    Guid::new(0x8868e871, 0xe4f1, 0x11d3, [0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88, 0x81]);
pub const ACPI_10_TABLE_GUID: Guid =
    Guid::new(0xeb9d2d30, 0x2d88, 0x11d3, [0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1, 0x4d]);
pub const GOP_GUID: Guid =
    Guid::new(0x9042a9de, 0x23dc, 0x4a38, [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a]);
pub const LOADED_IMAGE_GUID: Guid =
    Guid::new(0x5b1b31a1, 0x9562, 0x11d2, [0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b]);
pub const SIMPLE_FS_GUID: Guid =
    Guid::new(0x964e5b22, 0x6459, 0x11d2, [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b]);
pub const BLOCK_IO_GUID: Guid =
    Guid::new(0x964e5b21, 0x6459, 0x11d2, [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b]);
pub const DEVICE_PATH_GUID: Guid =
    Guid::new(0x09576e91, 0x6d3f, 0x11d2, [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b]);
/// Variabili globali UEFI (Boot####, BootOrder, ...).
pub const GLOBAL_VARIABLE_GUID: Guid =
    Guid::new(0x8be4df61, 0x93ca, 0x11d2, [0xaa, 0x0d, 0x00, 0xe0, 0x98, 0x03, 0x2b, 0x8c]);
pub const FILE_INFO_GUID: Guid =
    Guid::new(0x09576e92, 0x6d3f, 0x11d2, [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b]);

#[repr(C)]
pub struct TableHeader {
    pub signature: u64,
    pub revision: u32,
    pub header_size: u32,
    pub crc32: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct SystemTable {
    pub hdr: TableHeader,
    pub firmware_vendor: *const u16,
    pub firmware_revision: u32,
    pub console_in_handle: Handle,
    pub con_in: *mut SimpleTextInput,
    pub console_out_handle: Handle,
    pub con_out: *mut SimpleTextOutput,
    pub stderr_handle: Handle,
    pub stderr: *mut SimpleTextOutput,
    pub runtime_services: *mut RuntimeServices,
    pub boot_services: *mut BootServices,
    pub number_of_table_entries: usize,
    pub configuration_table: *const ConfigurationTable,
}

#[repr(C)]
pub struct ConfigurationTable {
    pub vendor_guid: Guid,
    pub vendor_table: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InputKey {
    pub scan_code: u16,
    pub unicode_char: u16,
}

#[repr(C)]
pub struct SimpleTextInput {
    pub reset: unsafe extern "efiapi" fn(*mut SimpleTextInput, u8) -> Status,
    pub read_key_stroke: unsafe extern "efiapi" fn(*mut SimpleTextInput, *mut InputKey) -> Status,
    pub wait_for_key: *mut c_void,
}

#[repr(C)]
pub struct SimpleTextOutput {
    pub reset: unsafe extern "efiapi" fn(*mut SimpleTextOutput, bool) -> Status,
    pub output_string: unsafe extern "efiapi" fn(*mut SimpleTextOutput, *const u16) -> Status,
    _rest: [usize; 7],
    pub mode: *mut c_void,
}

// Tipi di memoria UEFI.
pub const RESERVED_MEMORY: u32 = 0;
pub const LOADER_CODE: u32 = 1;
pub const LOADER_DATA: u32 = 2;
pub const BOOT_SERVICES_CODE: u32 = 3;
pub const BOOT_SERVICES_DATA: u32 = 4;
pub const RUNTIME_SERVICES_CODE: u32 = 5;
pub const RUNTIME_SERVICES_DATA: u32 = 6;
pub const CONVENTIONAL_MEMORY: u32 = 7;
pub const UNUSABLE_MEMORY: u32 = 8;
pub const ACPI_RECLAIM_MEMORY: u32 = 9;
pub const ACPI_NVS_MEMORY: u32 = 10;
pub const MMIO: u32 = 11;
pub const MMIO_PORT_SPACE: u32 = 12;
pub const PAL_CODE: u32 = 13;
pub const PERSISTENT_MEMORY: u32 = 14;

const ALLOCATE_ANY_PAGES: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryDescriptor {
    pub ty: u32,
    pub phys_start: u64,
    pub virt_start: u64,
    pub num_pages: u64,
    pub attribute: u64,
}

#[repr(C)]
pub struct BootServices {
    pub hdr: TableHeader,
    _raise_tpl: usize,
    _restore_tpl: usize,
    pub allocate_pages: unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> Status,
    pub free_pages: unsafe extern "efiapi" fn(u64, usize) -> Status,
    pub get_memory_map: unsafe extern "efiapi" fn(
        *mut usize,
        *mut MemoryDescriptor,
        *mut usize,
        *mut usize,
        *mut u32,
    ) -> Status,
    pub allocate_pool: unsafe extern "efiapi" fn(u32, usize, *mut *mut u8) -> Status,
    pub free_pool: unsafe extern "efiapi" fn(*mut u8) -> Status,
    _create_event: usize,
    _set_timer: usize,
    _wait_for_event: usize,
    _signal_event: usize,
    _close_event: usize,
    _check_event: usize,
    _install_protocol_interface: usize,
    _reinstall_protocol_interface: usize,
    _uninstall_protocol_interface: usize,
    pub handle_protocol: unsafe extern "efiapi" fn(Handle, *const Guid, *mut *mut c_void) -> Status,
    _reserved: usize,
    _register_protocol_notify: usize,
    _locate_handle: usize,
    _locate_device_path: usize,
    _install_configuration_table: usize,
    pub load_image: unsafe extern "efiapi" fn(u8, Handle, *mut c_void, *mut c_void, usize, *mut Handle) -> Status,
    pub start_image: unsafe extern "efiapi" fn(Handle, *mut usize, *mut *mut u16) -> Status,
    _exit: usize,
    _unload_image: usize,
    pub exit_boot_services: unsafe extern "efiapi" fn(Handle, usize) -> Status,
    _get_next_monotonic_count: usize,
    pub stall: unsafe extern "efiapi" fn(usize) -> Status,
    pub set_watchdog_timer: unsafe extern "efiapi" fn(usize, u64, usize, *const u16) -> Status,
    pub connect_controller: unsafe extern "efiapi" fn(Handle, *mut Handle, *mut c_void, u8) -> Status,
    pub disconnect_controller: unsafe extern "efiapi" fn(Handle, Handle, Handle) -> Status,
    _open_protocol: usize,
    _close_protocol: usize,
    _open_protocol_information: usize,
    _protocols_per_handle: usize,
    pub locate_handle_buffer:
        unsafe extern "efiapi" fn(u32, *const Guid, *mut c_void, *mut usize, *mut *mut Handle) -> Status,
    pub locate_protocol: unsafe extern "efiapi" fn(*const Guid, *mut c_void, *mut *mut c_void) -> Status,
    _install_multiple_protocol_interfaces: usize,
    _uninstall_multiple_protocol_interfaces: usize,
    _calculate_crc32: usize,
    _copy_mem: usize,
    _set_mem: usize,
    _create_event_ex: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Time {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    _pad1: u8,
    pub nanosecond: u32,
    pub time_zone: i16,
    pub daylight: u8,
    _pad2: u8,
}

pub const RESET_COLD: u32 = 0;
pub const RESET_SHUTDOWN: u32 = 2;

#[repr(C)]
pub struct RuntimeServices {
    pub hdr: TableHeader,
    pub get_time: unsafe extern "efiapi" fn(*mut Time, *mut c_void) -> Status,
    _set_time: usize,
    _get_wakeup_time: usize,
    _set_wakeup_time: usize,
    _set_virtual_address_map: usize,
    _convert_pointer: usize,
    pub get_variable: unsafe extern "efiapi" fn(*const u16, *const Guid, *mut u32, *mut usize, *mut c_void) -> Status,
    _get_next_variable_name: usize,
    pub set_variable: unsafe extern "efiapi" fn(*const u16, *const Guid, u32, usize, *const c_void) -> Status,
    _get_next_high_monotonic_count: usize,
    // Per specifica non ritorna; lo dichiariamo senza `!` per poter provare
    // altri metodi se un firmware difettoso ritornasse comunque.
    pub reset_system: unsafe extern "efiapi" fn(u32, Status, usize, *const c_void),
}

// --- Grafica (GOP) ---

pub const PIXEL_RGB8: u32 = 0;
pub const PIXEL_BGR8: u32 = 1;
pub const PIXEL_BITMASK: u32 = 2;
pub const PIXEL_BLT_ONLY: u32 = 3;

#[repr(C)]
pub struct GraphicsOutput {
    pub query_mode:
        unsafe extern "efiapi" fn(*mut GraphicsOutput, u32, *mut usize, *mut *const GopModeInfo) -> Status,
    pub set_mode: unsafe extern "efiapi" fn(*mut GraphicsOutput, u32) -> Status,
    _blt: usize,
    pub mode: *const GopMode,
}

#[repr(C)]
pub struct GopMode {
    pub max_mode: u32,
    pub mode: u32,
    pub info: *const GopModeInfo,
    pub size_of_info: usize,
    pub frame_buffer_base: u64,
    pub frame_buffer_size: usize,
}

#[repr(C)]
pub struct GopModeInfo {
    pub version: u32,
    pub hres: u32,
    pub vres: u32,
    pub pixel_format: u32,
    pub mask_red: u32,
    pub mask_green: u32,
    pub mask_blue: u32,
    pub mask_reserved: u32,
    pub pixels_per_scan_line: u32,
}

// --- PCI I/O (solo per individuare il dispositivo e staccarlo dal firmware) ---

pub const PCI_IO_GUID: Guid =
    Guid::new(0x4cf5b200, 0x68b8, 0x4ca5, [0x9e, 0xec, 0xb2, 0x3e, 0x3f, 0x50, 0x02, 0x9a]);

#[repr(C)]
pub struct PciIo {
    _before: [usize; 14],
    pub get_location: unsafe extern "efiapi" fn(*mut PciIo, *mut usize, *mut usize, *mut usize, *mut usize) -> Status,
    _attributes: usize,
    pub get_bar_attributes: unsafe extern "efiapi" fn(*mut PciIo, u8, *mut u64, *mut *mut u8) -> Status,
    _set_bar_attributes: usize,
    pub rom_size: u64,
    pub rom_image: *const u8,
}

/// ROM d'espansione (per le GPU: il VBIOS) e dimensione dei BAR di un
/// dispositivo PCI, come li conosce il firmware (nessuna scrittura nella
/// configurazione PCI del dispositivo).
pub fn pci_rom_and_bars(seg: u16, bus: u8, dev: u8, func: u8) -> Option<(Vec<u8>, [u64; 6])> {
    let mut count = 0usize;
    let mut handles: *mut Handle = null_mut();
    let st = unsafe { (bs().locate_handle_buffer)(BY_PROTOCOL, &PCI_IO_GUID, null_mut(), &mut count, &mut handles) };
    if is_error(st) || handles.is_null() {
        return None;
    }
    let mut out = None;
    for i in 0..count {
        let h = unsafe { *handles.add(i) };
        let Some(io) = handle_protocol::<PciIo>(h, &PCI_IO_GUID) else { continue };
        let (mut s, mut b, mut d, mut f) = (0usize, 0usize, 0usize, 0usize);
        if is_error(unsafe { ((*io).get_location)(io, &mut s, &mut b, &mut d, &mut f) }) {
            continue;
        }
        if (s, b, d, f) != (seg as usize, bus as usize, dev as usize, func as usize) {
            continue;
        }
        unsafe {
            let rom = if (*io).rom_image.is_null() || (*io).rom_size == 0 || (*io).rom_size > (16 << 20) {
                Vec::new()
            } else {
                core::slice::from_raw_parts((*io).rom_image, (*io).rom_size as usize).to_vec()
            };
            let mut lens = [0u64; 6];
            for (bar, len) in lens.iter_mut().enumerate() {
                let mut supports = 0u64;
                let mut res: *mut u8 = null_mut();
                if !is_error(((*io).get_bar_attributes)(io, bar as u8, &mut supports, &mut res)) && !res.is_null() {
                    // Descrittore ACPI QWORD: lunghezza a +38.
                    if *res == 0x8a {
                        *len = core::ptr::read_unaligned(res.add(38) as *const u64);
                    }
                    (bs().free_pool)(res);
                }
            }
            out = Some((rom, lens));
        }
        break;
    }
    unsafe { (bs().free_pool)(handles as *mut u8) };
    out
}

const BY_PROTOCOL: u32 = 2;

/// Stacca i driver del firmware da un dispositivo PCI (per esempio il driver
/// di rete UEFI), così non interferiscono con il nostro né lo spengono
/// durante ExitBootServices. Restituisce true se il dispositivo è stato trovato.
pub fn disconnect_pci_device(seg: u16, bus: u8, dev: u8, func: u8) -> bool {
    let mut count = 0usize;
    let mut handles: *mut Handle = null_mut();
    let st = unsafe { (bs().locate_handle_buffer)(BY_PROTOCOL, &PCI_IO_GUID, null_mut(), &mut count, &mut handles) };
    if is_error(st) || handles.is_null() {
        return false;
    }
    let mut found = false;
    for i in 0..count {
        let h = unsafe { *handles.add(i) };
        let Some(io) = handle_protocol::<PciIo>(h, &PCI_IO_GUID) else { continue };
        let (mut s, mut b, mut d, mut f) = (0usize, 0usize, 0usize, 0usize);
        if is_error(unsafe { ((*io).get_location)(io, &mut s, &mut b, &mut d, &mut f) }) {
            continue;
        }
        if s == seg as usize && b == bus as usize && d == dev as usize && f == func as usize {
            unsafe { (bs().disconnect_controller)(h, null_mut(), null_mut()) };
            found = true;
            break;
        }
    }
    unsafe { (bs().free_pool)(handles as *mut u8) };
    found
}

/// Memoria per il DMA dei dispositivi: pagine fisiche contigue, azzerate.
/// Con la mappatura identità l'indirizzo fisico coincide con il puntatore.
pub fn alloc_dma(bytes: usize) -> Option<*mut u8> {
    let pages = bytes.div_ceil(4096);
    let p = allocate_pages(pages)?;
    unsafe { core::ptr::write_bytes(p, 0, pages * 4096) };
    Some(p)
}

// --- Immagine caricata e file system ---

#[repr(C)]
pub struct LoadedImage {
    pub revision: u32,
    pub parent_handle: Handle,
    pub system_table: *mut SystemTable,
    pub device_handle: Handle,
    pub file_path: *mut c_void,
    pub reserved: *mut c_void,
    pub load_options_size: u32,
    pub load_options: *mut c_void,
    pub image_base: *mut c_void,
    pub image_size: u64,
    pub image_code_type: u32,
    pub image_data_type: u32,
    pub unload: usize,
}

#[repr(C)]
pub struct SimpleFileSystem {
    pub revision: u64,
    pub open_volume: unsafe extern "efiapi" fn(*mut SimpleFileSystem, *mut *mut FileProtocol) -> Status,
}

pub const FILE_MODE_READ: u64 = 0x1;
pub const FILE_MODE_WRITE: u64 = 0x2;
pub const FILE_MODE_CREATE: u64 = 0x8000_0000_0000_0000;
pub const FILE_DIRECTORY: u64 = 0x10;

#[repr(C)]
pub struct FileProtocol {
    pub revision: u64,
    pub open: unsafe extern "efiapi" fn(*mut FileProtocol, *mut *mut FileProtocol, *const u16, u64, u64) -> Status,
    pub close: unsafe extern "efiapi" fn(*mut FileProtocol) -> Status,
    pub delete: unsafe extern "efiapi" fn(*mut FileProtocol) -> Status,
    pub read: unsafe extern "efiapi" fn(*mut FileProtocol, *mut usize, *mut c_void) -> Status,
    pub write: unsafe extern "efiapi" fn(*mut FileProtocol, *mut usize, *const c_void) -> Status,
    pub get_position: unsafe extern "efiapi" fn(*mut FileProtocol, *mut u64) -> Status,
    pub set_position: unsafe extern "efiapi" fn(*mut FileProtocol, u64) -> Status,
    pub get_info: unsafe extern "efiapi" fn(*mut FileProtocol, *const Guid, *mut usize, *mut c_void) -> Status,
    _set_info: usize,
    pub flush: unsafe extern "efiapi" fn(*mut FileProtocol) -> Status,
}

// ---------------------------------------------------------------------------
// Accesso globale alle tabelle del firmware (valido solo prima di ExitBootServices)
// ---------------------------------------------------------------------------

static mut SYSTEM_TABLE: *mut SystemTable = null_mut();
static mut IMAGE_HANDLE: Handle = null_mut();
static mut BOOT_SERVICES_ACTIVE: bool = false;

/// # Safety
/// Da chiamare una sola volta, all'inizio di `efi_main`.
pub unsafe fn init(image: Handle, st: *mut SystemTable) {
    unsafe {
        SYSTEM_TABLE = st;
        IMAGE_HANDLE = image;
        BOOT_SERVICES_ACTIVE = true;
    }
}

pub fn boot_services_active() -> bool {
    unsafe { BOOT_SERVICES_ACTIVE }
}

pub fn system_table() -> &'static SystemTable {
    unsafe { &*SYSTEM_TABLE }
}

pub fn image_handle() -> Handle {
    unsafe { IMAGE_HANDLE }
}

fn bs() -> &'static BootServices {
    assert!(boot_services_active(), "servizi di boot UEFI non più disponibili");
    unsafe { &*system_table().boot_services }
}

/// Le runtime services restano utilizzabili anche dopo ExitBootServices, finché
/// la mappatura identità della memoria resta valida (non chiamiamo SetVirtualAddressMap).
pub fn runtime_services() -> &'static RuntimeServices {
    unsafe { &*system_table().runtime_services }
}

pub fn firmware_vendor() -> alloc::string::String {
    let mut s = alloc::string::String::new();
    let p = system_table().firmware_vendor;
    if p.is_null() {
        return s;
    }
    let mut i = 0;
    loop {
        let c = unsafe { *p.add(i) };
        if c == 0 || i > 128 {
            break;
        }
        s.push(char::from_u32(c as u32).unwrap_or('?'));
        i += 1;
    }
    s
}

pub fn firmware_revision() -> u32 {
    system_table().firmware_revision
}

pub fn uefi_revision() -> (u16, u16) {
    let r = system_table().hdr.revision;
    ((r >> 16) as u16, (r & 0xffff) as u16)
}

pub fn disable_watchdog() {
    unsafe {
        (bs().set_watchdog_timer)(0, 0, 0, null());
    }
}

pub fn stall_us(us: usize) {
    unsafe {
        (bs().stall)(us);
    }
}

pub fn get_time() -> Option<Time> {
    let mut t = Time::default();
    let st = unsafe { (runtime_services().get_time)(&mut t, null_mut()) };
    if is_error(st) { None } else { Some(t) }
}

/// Alloca `pages` pagine da 4 KiB come LoaderData: restano nostre anche dopo
/// ExitBootServices.
pub fn allocate_pages(pages: usize) -> Option<*mut u8> {
    let mut addr: u64 = 0;
    let st = unsafe { (bs().allocate_pages)(ALLOCATE_ANY_PAGES, LOADER_DATA, pages, &mut addr) };
    if is_error(st) { None } else { Some(addr as *mut u8) }
}

/// Alloca pagine con indirizzo finale non oltre `max_addr` (per esempio sotto
/// 1 MiB, dove devono stare le istruzioni di avvio dei processori secondari).
pub fn free_pages(p: *mut u8, pages: usize) {
    unsafe { (bs().free_pages)(p as u64, pages) };
}

pub fn allocate_pages_below(pages: usize, max_addr: u64, mem_type: u32) -> Option<*mut u8> {
    let mut addr: u64 = max_addr;
    let st = unsafe { (bs().allocate_pages)(1 /* AllocateMaxAddress */, mem_type, pages, &mut addr) };
    if is_error(st) { None } else { Some(addr as *mut u8) }
}

pub fn locate_protocol<T>(guid: &Guid) -> Option<*mut T> {
    let mut iface: *mut c_void = null_mut();
    let st = unsafe { (bs().locate_protocol)(guid, null_mut(), &mut iface) };
    if is_error(st) || iface.is_null() { None } else { Some(iface as *mut T) }
}

pub fn handle_protocol<T>(handle: Handle, guid: &Guid) -> Option<*mut T> {
    let mut iface: *mut c_void = null_mut();
    let st = unsafe { (bs().handle_protocol)(handle, guid, &mut iface) };
    if is_error(st) || iface.is_null() { None } else { Some(iface as *mut T) }
}

pub fn config_table(guid: &Guid) -> Option<*mut c_void> {
    let st = system_table();
    for i in 0..st.number_of_table_entries {
        let e = unsafe { &*st.configuration_table.add(i) };
        if e.vendor_guid == *guid {
            return Some(e.vendor_table);
        }
    }
    None
}

/// Copia della mappa di memoria UEFI.
pub struct MemoryMap {
    pub buf: Vec<u8>,
    pub desc_size: usize,
    pub len: usize,
    pub key: usize,
}

impl MemoryMap {
    pub fn iter(&self) -> impl Iterator<Item = MemoryDescriptor> + '_ {
        (0..self.len).map(move |i| unsafe {
            core::ptr::read_unaligned(self.buf.as_ptr().add(i * self.desc_size) as *const MemoryDescriptor)
        })
    }
}

pub fn memory_map() -> MemoryMap {
    let mut size = 0usize;
    let mut key = 0usize;
    let mut dsize = 0usize;
    let mut dver = 0u32;
    unsafe {
        (bs().get_memory_map)(&mut size, null_mut(), &mut key, &mut dsize, &mut dver);
    }
    loop {
        // Margine: l'allocazione del buffer stesso può aggiungere descrittori.
        size += 8 * dsize.max(48);
        let mut buf = alloc::vec![0u8; size];
        let mut sz = size;
        let st = unsafe {
            (bs().get_memory_map)(&mut sz, buf.as_mut_ptr() as *mut MemoryDescriptor, &mut key, &mut dsize, &mut dver)
        };
        if st == SUCCESS {
            buf.truncate(sz);
            return MemoryMap { len: sz / dsize, buf, desc_size: dsize, key };
        }
        if st != BUFFER_TOO_SMALL {
            panic!("GetMemoryMap fallita: {:#x}", st);
        }
        size = sz;
    }
}

/// Termina i servizi di boot del firmware. Da qui in poi l'hardware è tutto nostro.
///
/// Il buffer per la mappa finale è preallocato in pagine LoaderData; tra
/// GetMemoryMap ed ExitBootServices non si chiama nessun altro servizio.
/// Restituisce la mappa di memoria definitiva (puntatore, numero di
/// descrittori, dimensione di un descrittore).
///
/// # Safety
/// Dopo il ritorno non si possono più usare le boot services.
pub unsafe fn exit_boot_services() -> (*const u8, usize, usize) {
    let mut size = 0usize;
    let mut key = 0usize;
    let mut dsize = 0usize;
    let mut dver = 0u32;
    unsafe {
        (bs().get_memory_map)(&mut size, null_mut(), &mut key, &mut dsize, &mut dver);
    }
    let cap = size + 16 * dsize.max(48);
    let pages = cap.div_ceil(4096);
    let buf = allocate_pages(pages).expect("allocazione buffer mappa memoria");
    let cap = pages * 4096;
    for _ in 0..8 {
        let mut sz = cap;
        let st = unsafe {
            (bs().get_memory_map)(&mut sz, buf as *mut MemoryDescriptor, &mut key, &mut dsize, &mut dver)
        };
        if st != SUCCESS {
            continue;
        }
        let st = unsafe { (bs().exit_boot_services)(image_handle(), key) };
        if st == SUCCESS {
            unsafe { BOOT_SERVICES_ACTIVE = false };
            return (buf, sz / dsize, dsize);
        }
        // Mappa cambiata nel frattempo: si riprova (consentito dalla specifica).
    }
    panic!("ExitBootServices non riuscita");
}

// ---------------------------------------------------------------------------
// File sul volume da cui siamo stati avviati (chiavetta USB / ESP)
// ---------------------------------------------------------------------------

fn utf16z(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().map(|c| if c == b'/' as u16 { b'\\' as u16 } else { c }).collect();
    v.push(0);
    v
}

/// Radice del volume di avvio.
fn boot_volume_root() -> Option<*mut FileProtocol> {
    let li: *mut LoadedImage = handle_protocol(image_handle(), &LOADED_IMAGE_GUID)?;
    let dev = unsafe { (*li).device_handle };
    let fs: *mut SimpleFileSystem = handle_protocol(dev, &SIMPLE_FS_GUID)?;
    let mut root: *mut FileProtocol = null_mut();
    let st = unsafe { ((*fs).open_volume)(fs, &mut root) };
    if is_error(st) || root.is_null() { None } else { Some(root) }
}

/// Legge un file grande del volume di avvio in pagine LoaderData (restano di all.llm anche
/// dopo ExitBootServices, senza passare dall'heap): indirizzo e lunghezza; None se manca,
/// è vuoto, supera `max_len` o non si legge.
pub fn read_boot_file_pages(path: &str, max_len: u64) -> Option<(u64, usize)> {
    let root = boot_volume_root()?;
    unsafe {
        let name = utf16z(path);
        let mut f: *mut FileProtocol = null_mut();
        let st = ((*root).open)(root, &mut f, name.as_ptr(), FILE_MODE_READ, 0);
        ((*root).close)(root);
        if is_error(st) || f.is_null() {
            return None;
        }
        // Dimensione da EFI_FILE_INFO (FileSize all'offset 8).
        let mut info = [0u64; 128];
        let mut isz = core::mem::size_of_val(&info);
        let st = ((*f).get_info)(f, &FILE_INFO_GUID, &mut isz, info.as_mut_ptr() as *mut c_void);
        let len = info[1];
        if is_error(st) || len == 0 || len > max_len {
            ((*f).close)(f);
            return None;
        }
        let len = len as usize;
        let pages = len.div_ceil(4096);
        let Some(p) = allocate_pages(pages) else {
            ((*f).close)(f);
            return None;
        };
        // A pezzi: alcuni firmware non leggono blocchi molto grandi in una volta.
        let mut off = 0usize;
        while off < len {
            let mut n = (len - off).min(16 << 20);
            let st = ((*f).read)(f, &mut n, p.add(off) as *mut c_void);
            if is_error(st) || n == 0 {
                ((*f).close)(f);
                free_pages(p, pages);
                return None;
            }
            off += n;
        }
        ((*f).close)(f);
        Some((p as u64, len))
    }
}

/// Libera le pagine di un file letto con `read_boot_file_pages` (solo prima di
/// ExitBootServices).
pub fn free_boot_file(addr: u64, len: usize) {
    free_pages(addr as *mut u8, len.div_ceil(4096));
}

/// Scrive (sovrascrivendo) un file sul volume di avvio, creando le cartelle.
pub fn write_boot_file(path: &str, data: &[u8]) -> Result<(), Status> {
    let root = boot_volume_root().ok_or(NOT_FOUND)?;
    unsafe {
        let mut dir = root;
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        let (file_name, dirs) = parts.split_last().ok_or(INVALID_PARAMETER)?;
        for d in dirs {
            let mut next: *mut FileProtocol = null_mut();
            let name = utf16z(d);
            let st = ((*dir).open)(
                dir,
                &mut next,
                name.as_ptr(),
                FILE_MODE_READ | FILE_MODE_WRITE | FILE_MODE_CREATE,
                FILE_DIRECTORY,
            );
            if dir != root {
                ((*dir).close)(dir);
            }
            if is_error(st) {
                ((*root).close)(root);
                return Err(st);
            }
            dir = next;
        }
        let name = utf16z(file_name);
        // Se esiste già lo cancelliamo, così il nuovo contenuto non lascia code del vecchio.
        let mut f: *mut FileProtocol = null_mut();
        if !is_error(((*dir).open)(dir, &mut f, name.as_ptr(), FILE_MODE_READ | FILE_MODE_WRITE, 0)) {
            ((*f).delete)(f);
        }
        let st = ((*dir).open)(dir, &mut f, name.as_ptr(), FILE_MODE_READ | FILE_MODE_WRITE | FILE_MODE_CREATE, 0);
        let result = if is_error(st) {
            Err(st)
        } else {
            let mut len = data.len();
            let st = ((*f).write)(f, &mut len, data.as_ptr() as *const c_void);
            ((*f).flush)(f);
            ((*f).close)(f);
            if is_error(st) { Err(st) } else { Ok(()) }
        };
        if dir != root {
            ((*dir).close)(dir);
        }
        ((*root).close)(root);
        result
    }
}

// ---------------------------------------------------------------------------
// Dischi (Block I/O), percorsi dei dispositivi, tastiera, variabili
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct BlockIoMedia {
    pub media_id: u32,
    pub removable_media: u8,
    pub media_present: u8,
    pub logical_partition: u8,
    pub read_only: u8,
    pub write_caching: u8,
    pub block_size: u32,
    pub io_align: u32,
    pub last_block: u64,
}

#[repr(C)]
pub struct BlockIo {
    pub revision: u64,
    pub media: *mut BlockIoMedia,
    pub reset: unsafe extern "efiapi" fn(*mut BlockIo, u8) -> Status,
    pub read_blocks: unsafe extern "efiapi" fn(*mut BlockIo, u32, u64, usize, *mut c_void) -> Status,
    pub write_blocks: unsafe extern "efiapi" fn(*mut BlockIo, u32, u64, usize, *const c_void) -> Status,
    pub flush_blocks: unsafe extern "efiapi" fn(*mut BlockIo) -> Status,
}

/// Un disco o una partizione visti dal firmware.
#[derive(Clone, Copy)]
pub struct Block {
    pub handle: Handle,
    pub io: *mut BlockIo,
}

impl Block {
    fn media(&self) -> &BlockIoMedia {
        unsafe { &*(*self.io).media }
    }
    pub fn block_size(&self) -> u64 {
        self.media().block_size as u64
    }
    pub fn blocks(&self) -> u64 {
        self.media().last_block + 1
    }
    pub fn bytes(&self) -> u64 {
        self.blocks() * self.block_size()
    }
    pub fn removable(&self) -> bool {
        self.media().removable_media != 0
    }
    pub fn present(&self) -> bool {
        self.media().media_present != 0
    }
    pub fn is_partition(&self) -> bool {
        self.media().logical_partition != 0
    }
    pub fn read_only(&self) -> bool {
        self.media().read_only != 0
    }
    /// Legge `buf.len()` byte (multiplo del blocco) a partire dal blocco `lba`.
    pub fn read(&self, lba: u64, buf: &mut [u8]) -> Result<(), Status> {
        let st = unsafe { ((*self.io).read_blocks)(self.io, self.media().media_id, lba, buf.len(), buf.as_mut_ptr() as *mut c_void) };
        if is_error(st) { Err(st) } else { Ok(()) }
    }
    pub fn write(&self, lba: u64, buf: &[u8]) -> Result<(), Status> {
        let st = unsafe { ((*self.io).write_blocks)(self.io, self.media().media_id, lba, buf.len(), buf.as_ptr() as *const c_void) };
        if is_error(st) { Err(st) } else { Ok(()) }
    }
    pub fn flush(&self) -> Result<(), Status> {
        let st = unsafe { ((*self.io).flush_blocks)(self.io) };
        if is_error(st) { Err(st) } else { Ok(()) }
    }
    /// Percorso del dispositivo (nodi grezzi, senza il nodo finale).
    pub fn device_path(&self) -> Vec<u8> {
        device_path(self.handle).unwrap_or_default()
    }
}

/// Tutti i dispositivi a blocchi (dischi interi e partizioni).
pub fn block_devices() -> Vec<Block> {
    let mut out = Vec::new();
    let mut count = 0usize;
    let mut handles: *mut Handle = null_mut();
    let st = unsafe { (bs().locate_handle_buffer)(BY_PROTOCOL, &BLOCK_IO_GUID, null_mut(), &mut count, &mut handles) };
    if is_error(st) || handles.is_null() {
        return out;
    }
    for i in 0..count {
        let h = unsafe { *handles.add(i) };
        if let Some(io) = handle_protocol::<BlockIo>(h, &BLOCK_IO_GUID) {
            if !unsafe { (*io).media }.is_null() {
                out.push(Block { handle: h, io });
            }
        }
    }
    unsafe { (bs().free_pool)(handles as *mut u8) };
    out
}

/// Collega tutti i driver a tutti i dispositivi (come `connect -r` della shell
/// UEFI): con l'avvio rapido il firmware collega solo il disco di avvio.
pub fn connect_all() {
    const ALL_HANDLES: u32 = 0;
    let mut count = 0usize;
    let mut handles: *mut Handle = null_mut();
    let st = unsafe { (bs().locate_handle_buffer)(ALL_HANDLES, null(), null_mut(), &mut count, &mut handles) };
    if is_error(st) || handles.is_null() {
        return;
    }
    for i in 0..count {
        unsafe { (bs().connect_controller)(*handles.add(i), null_mut(), null_mut(), 1) };
    }
    unsafe { (bs().free_pool)(handles as *mut u8) };
}

/// Nodi del percorso del dispositivo `h`, senza il nodo di fine.
pub fn device_path(h: Handle) -> Option<Vec<u8>> {
    let p: *mut u8 = handle_protocol(h, &DEVICE_PATH_GUID)?;
    let mut out = Vec::new();
    let mut off = 0usize;
    unsafe {
        loop {
            let ty = *p.add(off);
            let len = u16::from_le_bytes([*p.add(off + 2), *p.add(off + 3)]) as usize;
            if ty == 0x7f || len < 4 || off > 4096 {
                break;
            }
            out.extend_from_slice(core::slice::from_raw_parts(p.add(off), len));
            off += len;
        }
    }
    Some(out)
}

/// Nodi di un percorso: (tipo, sottotipo, dati).
pub fn path_nodes(path: &[u8]) -> Vec<(u8, u8, &[u8])> {
    let mut out = Vec::new();
    let mut off = 0;
    while off + 4 <= path.len() {
        let len = u16::from_le_bytes([path[off + 2], path[off + 3]]) as usize;
        if len < 4 || off + len > path.len() {
            break;
        }
        out.push((path[off], path[off + 1], &path[off + 4..off + len]));
        off += len;
    }
    out
}

/// Dispositivo (partizione) da cui è stata caricata questa immagine.
pub fn boot_device_handle() -> Handle {
    match handle_protocol::<LoadedImage>(image_handle(), &LOADED_IMAGE_GUID) {
        Some(li) => unsafe { (*li).device_handle },
        None => null_mut(),
    }
}

/// Opzioni di caricamento di questa immagine (testo UTF-16).
pub fn load_options() -> alloc::string::String {
    let Some(li) = handle_protocol::<LoadedImage>(image_handle(), &LOADED_IMAGE_GUID) else {
        return alloc::string::String::new();
    };
    unsafe {
        let n = (*li).load_options_size as usize / 2;
        let p = (*li).load_options as *const u16;
        if p.is_null() || n == 0 {
            return alloc::string::String::new();
        }
        let v: Vec<u16> = core::slice::from_raw_parts(p, n).iter().copied().take_while(|&c| c != 0).collect();
        alloc::string::String::from_utf16_lossy(&v)
    }
}

/// Tasto premuto (carattere), se c'è.
pub fn read_key() -> Option<char> {
    let ci = system_table().con_in;
    if ci.is_null() {
        return None;
    }
    let mut k = InputKey::default();
    let st = unsafe { ((*ci).read_key_stroke)(ci, &mut k) };
    if is_error(st) {
        return None;
    }
    if k.scan_code == 0x17 {
        return Some('\x1b'); // Esc
    }
    char::from_u32(k.unicode_char as u32)
}

/// Svuota i tasti già premuti.
pub fn flush_keys() {
    while read_key().is_some() {}
}

pub const VAR_NON_VOLATILE: u32 = 1;
pub const VAR_BOOTSERVICE_ACCESS: u32 = 2;
pub const VAR_RUNTIME_ACCESS: u32 = 4;

pub fn get_variable(name: &str, guid: &Guid) -> Option<Vec<u8>> {
    let n = utf16z(name);
    let rt = runtime_services();
    let mut size = 0usize;
    let mut attrs = 0u32;
    let st = unsafe { (rt.get_variable)(n.as_ptr(), guid, &mut attrs, &mut size, null_mut()) };
    if st != BUFFER_TOO_SMALL {
        return if st == SUCCESS { Some(Vec::new()) } else { None };
    }
    let mut buf = alloc::vec![0u8; size];
    let st = unsafe { (rt.get_variable)(n.as_ptr(), guid, &mut attrs, &mut size, buf.as_mut_ptr() as *mut c_void) };
    if is_error(st) {
        return None;
    }
    buf.truncate(size);
    Some(buf)
}

pub fn set_variable(name: &str, guid: &Guid, attrs: u32, data: &[u8]) -> Result<(), Status> {
    let n = utf16z(name);
    let st = unsafe { (runtime_services().set_variable)(n.as_ptr(), guid, attrs, data.len(), data.as_ptr() as *const c_void) };
    if is_error(st) { Err(st) } else { Ok(()) }
}

/// Carica un'immagine UEFI dalla memoria e la avvia, passandole le opzioni
/// e il dispositivo di avvio. Ritorna solo se l'avvio non riesce.
///
/// Il percorso dato a LoadImage (dispositivo di avvio + `name`) serve solo a dire da dove
/// viene l'immagine: i dati sono quelli in memoria. Con Secure Boot il firmware (EDK2: verifica
/// e misura dell'immagine) rifiuta un percorso assente con EFI_INVALID_PARAMETER.
pub fn start_image_from_memory(image: &[u8], options: &str, device: Handle, name: &str) -> Status {
    unsafe {
        let mut path = device_path(device).unwrap_or_default();
        let file: Vec<u16> = name.encode_utf16().chain(core::iter::once(0)).collect();
        path.extend_from_slice(&[4, 4]);
        path.extend_from_slice(&((4 + file.len() * 2) as u16).to_le_bytes());
        for c in &file {
            path.extend_from_slice(&c.to_le_bytes());
        }
        path.extend_from_slice(&[0x7f, 0xff, 4, 0]);
        let mut child: Handle = null_mut();
        let st = (bs().load_image)(0, image_handle(), path.as_ptr() as *mut c_void, image.as_ptr() as *mut c_void, image.len(), &mut child);
        if is_error(st) {
            return st;
        }
        let opts: &'static mut Vec<u16> = alloc::boxed::Box::leak(alloc::boxed::Box::new(utf16z(options)));
        if let Some(li) = handle_protocol::<LoadedImage>(child, &LOADED_IMAGE_GUID) {
            (*li).load_options = opts.as_mut_ptr() as *mut c_void;
            (*li).load_options_size = (opts.len() * 2) as u32;
            if (*li).device_handle.is_null() {
                (*li).device_handle = device;
            }
        }
        let mut exit_size = 0usize;
        let mut exit_data: *mut u16 = null_mut();
        (bs().start_image)(child, &mut exit_size, &mut exit_data)
    }
}

// Controlli a tempo di compilazione sugli offset delle tabelle (specifica UEFI, x86-64).
const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(SystemTable, boot_services) == 96);
    assert!(offset_of!(SystemTable, configuration_table) == 112);
    assert!(offset_of!(BootServices, allocate_pages) == 40);
    assert!(offset_of!(BootServices, get_memory_map) == 56);
    assert!(offset_of!(BootServices, handle_protocol) == 152);
    assert!(offset_of!(BootServices, exit_boot_services) == 232);
    assert!(offset_of!(BootServices, stall) == 248);
    assert!(offset_of!(BootServices, set_watchdog_timer) == 256);
    assert!(offset_of!(BootServices, locate_protocol) == 320);
    assert!(offset_of!(BootServices, disconnect_controller) == 272);
    assert!(offset_of!(BootServices, locate_handle_buffer) == 312);
    assert!(offset_of!(PciIo, get_location) == 112);
    assert!(offset_of!(PciIo, get_bar_attributes) == 128);
    assert!(offset_of!(PciIo, rom_size) == 144);
    assert!(offset_of!(PciIo, rom_image) == 152);
    assert!(offset_of!(RuntimeServices, reset_system) == 104);
    assert!(core::mem::size_of::<MemoryDescriptor>() == 40);
    assert!(core::mem::size_of::<Time>() == 16);
    assert!(offset_of!(LoadedImage, device_handle) == 24);
    assert!(offset_of!(LoadedImage, image_base) == 64);
    assert!(offset_of!(FileProtocol, flush) == 80);
    assert!(offset_of!(BootServices, load_image) == 200);
    assert!(offset_of!(BootServices, connect_controller) == 264);
    assert!(offset_of!(BootServices, start_image) == 208);
    assert!(offset_of!(RuntimeServices, get_variable) == 72);
    assert!(offset_of!(RuntimeServices, set_variable) == 88);
    assert!(offset_of!(BlockIoMedia, block_size) == 12);
    assert!(offset_of!(BlockIoMedia, last_block) == 24);
    assert!(offset_of!(BlockIo, flush_blocks) == 40);
    assert!(offset_of!(SystemTable, con_in) == 48);
};

/// Legge un file dal volume di avvio. `None` se non esiste o non è leggibile.
pub fn read_boot_file(path: &str) -> Option<Vec<u8>> {
    let root = boot_volume_root()?;
    unsafe {
        let mut f: *mut FileProtocol = null_mut();
        let name = utf16z(path);
        let st = ((*root).open)(root, &mut f, name.as_ptr(), FILE_MODE_READ, 0);
        ((*root).close)(root);
        if is_error(st) || f.is_null() {
            return None;
        }
        let mut out = Vec::new();
        let mut chunk = alloc::vec![0u8; 1 << 20];
        loop {
            let mut len = chunk.len();
            let st = ((*f).read)(f, &mut len, chunk.as_mut_ptr() as *mut c_void);
            if is_error(st) {
                ((*f).close)(f);
                return None;
            }
            if len == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..len]);
        }
        ((*f).close)(f);
        Some(out)
    }
}
