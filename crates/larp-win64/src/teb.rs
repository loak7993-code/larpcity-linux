//! The Windows x64 thread and process environment: TEB, PEB and the GS base.
//!
//! Title code reaches its thread environment through `gs`:
//!
//! * `gs:[0x30]` is `TEB.Self` (the `NT_TIB` at the start of the TEB),
//! * `gs:[0x58]` is `TEB.ThreadLocalStoragePointer` (the array of static-TLS
//!   block pointers, one slot per TLS index),
//! * `gs:[0x60]` is `TEB.ProcessEnvironmentBlock` (the PEB),
//!
//! and the TEB also holds the thread's client id, stack bounds and the inline
//! `TlsSlots`. On Linux the GS base is a per-thread value set with
//! `arch_prctl(ARCH_SET_GS)`, so [`install_thread`] (and [`install_main`] for
//! the first thread) allocate a zeroed TEB, fill it in, point GS at it, and
//! the returned [`ThreadEnvironment`] restores the previous GS base when it
//! is dropped.
//!
//! The PEB is process-wide: it is created once, with a loader block whose
//! lists are empty (we are not the Windows loader) and process parameters
//! (command line, image path, current directory, environment) built from the
//! host process. Title code that reads them sees the values the Linux
//! process was started with.
//!
//! The layouts follow the published x64 Windows structures so that offsets
//! hardcoded in title code (`gs:[0x58]`, `PEB+0x18`, ...) land on the right
//! fields; every field this crate defines is checked by `offset_of!` below.

use std::ffi::c_void;
use std::io;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::tls::{self, ThreadTls, TlsError};

/// `ARCH_SET_GS` of `arch_prctl` (not exported by the `libc` crate).
const ARCH_SET_GS: libc::c_long = 0x1001;
/// `ARCH_GET_GS`.
const ARCH_GET_GS: libc::c_long = 0x1004;

/// Bytes reserved for a TEB (the structure is under 0x1800; two pages hold
/// it, the TLS expansion array is allocated separately).
const TEB_ALLOC: usize = 0x4000;

/// Size of the TEB structure we lay out.
pub const TEB_SIZE: usize = 0x1800;
/// Size of the PEB structure we lay out.
pub const PEB_SIZE: usize = 0x1000;

/// A doubly linked list head (`LIST_ENTRY`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ListEntry {
    pub flink: *mut ListEntry,
    pub blink: *mut ListEntry,
}

/// `UNICODE_STRING`: a counted UTF-16 string, `length` in bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *mut u16,
}

impl UnicodeString {
    fn empty() -> Self {
        UnicodeString {
            length: 0,
            maximum_length: 0,
            buffer: std::ptr::null_mut(),
        }
    }

    fn from_wide(text: &[u16]) -> Self {
        // A trailing NUL is part of the buffer, not of the length.
        let len = text
            .strip_suffix(&[0])
            .map_or(text.len(), |content| content.len());
        UnicodeString {
            length: (len * 2) as u16,
            maximum_length: (text.len() * 2) as u16,
            buffer: text.as_ptr().cast_mut(),
        }
    }

    /// The string as a slice (empty for a null buffer).
    pub fn as_slice(&self) -> &[u16] {
        if self.buffer.is_null() {
            return &[];
        }
        let len = usize::from(self.length) / 2;
        // SAFETY: the buffer holds `length` bytes by construction, and the
        // TEB/PEB strings live for the process's life.
        unsafe { std::slice::from_raw_parts(self.buffer, len) }
    }
}

/// `PEB_LDR_DATA`: the module lists. We are not the Windows loader, so the
/// lists are initialised empty; title code that walks them finds nothing.
#[repr(C)]
pub struct PebLdrData {
    pub length: u32,
    pub initialized: u8,
    padding0: [u8; 3],
    pub ss_handle: *mut c_void,
    pub in_load_order_module_list: ListEntry,
    pub in_memory_order_module_list: ListEntry,
    pub in_initialization_order_module_list: ListEntry,
    pub entry_in_progress: *mut c_void,
    pub shutdown_in_progress: u8,
    padding1: [u8; 3],
    pub shutdown_thread_id: u32,
}

impl PebLdrData {
    fn new() -> Box<Self> {
        let mut ldr = Box::new(PebLdrData {
            length: std::mem::size_of::<PebLdrData>() as u32,
            initialized: 1,
            padding0: [0; 3],
            ss_handle: std::ptr::null_mut(),
            in_load_order_module_list: ListEntry {
                flink: std::ptr::null_mut(),
                blink: std::ptr::null_mut(),
            },
            in_memory_order_module_list: ListEntry {
                flink: std::ptr::null_mut(),
                blink: std::ptr::null_mut(),
            },
            in_initialization_order_module_list: ListEntry {
                flink: std::ptr::null_mut(),
                blink: std::ptr::null_mut(),
            },
            entry_in_progress: std::ptr::null_mut(),
            shutdown_in_progress: 0,
            padding1: [0; 3],
            shutdown_thread_id: 0,
        });
        let this = &mut *ldr;
        for list in [
            &mut this.in_load_order_module_list,
            &mut this.in_memory_order_module_list,
            &mut this.in_initialization_order_module_list,
        ] {
            let head: *mut ListEntry = list;
            list.flink = head;
            list.blink = head;
        }
        ldr
    }
}

/// `CURDIR`: the process's current directory.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CurDir {
    pub dos_path: UnicodeString,
    pub handle: *mut c_void,
}

/// `RTL_USER_PROCESS_PARAMETERS`, the fields title code reads.
#[repr(C)]
pub struct ProcessParameters {
    pub maximum_length: u32,
    pub length: u32,
    pub flags: u32,
    pub debug_flags: u32,
    pub console_handle: *mut c_void,
    pub console_flags: u32,
    padding0: u32,
    pub standard_input: *mut c_void,
    pub standard_output: *mut c_void,
    pub standard_error: *mut c_void,
    pub current_directory: CurDir,
    pub dll_path: UnicodeString,
    pub image_path_name: UnicodeString,
    pub command_line: UnicodeString,
    pub environment: *mut u16,
    reserved: [u8; 0x400 - 0x88],
}

/// `PEB`, the fields title code reads.
#[repr(C)]
pub struct Peb {
    pub inherited_address_space: u8,
    pub read_image_file_exec_options: u8,
    pub being_debugged: u8,
    pub bit_field: u8,
    padding0: u32,
    pub mutant: *mut c_void,
    pub image_base_address: *mut c_void,
    pub ldr: *mut PebLdrData,
    pub process_parameters: *mut ProcessParameters,
    pub sub_system_data: *mut c_void,
    pub process_heap: *mut c_void,
    pub fast_peb_lock: *mut c_void,
    reserved0: [u8; 0xBC - 0x40],
    pub nt_global_flag: u32,
    reserved1: [u8; PEB_SIZE - 0xC0],
}

/// `TEB`, the fields title code reads (NT_TIB first, then the thread data).
///
/// The reserved ranges are Windows fields this crate does not implement
/// (locale, RPC, user32, instrumentation, ...): they stay zero.
#[repr(C)]
pub struct Teb {
    /// 0x000 `NT_TIB.ExceptionList` (unused by x64 SEH).
    pub exception_list: *mut c_void,
    /// 0x008 `NT_TIB.StackBase`: the highest address of the thread's stack.
    pub stack_base: *mut c_void,
    /// 0x010 `NT_TIB.StackLimit`: the lowest usable address.
    pub stack_limit: *mut c_void,
    /// 0x018 `NT_TIB.SubSystemTib`.
    pub sub_system_tib: *mut c_void,
    /// 0x020 `NT_TIB.Version` / `FiberData`.
    pub version: *mut c_void,
    /// 0x028 `NT_TIB.ArbitraryUserPointer`.
    pub arbitrary_user_pointer: *mut c_void,
    /// 0x030 `NT_TIB.Self`: the TEB's own address (what `gs:[0x30]` reads).
    pub self_pointer: *mut Teb,
    /// 0x038 `EnvironmentPointer`.
    pub environment_pointer: *mut c_void,
    /// 0x040 `ClientId.UniqueProcess`.
    pub client_id_process: u64,
    /// 0x048 `ClientId.UniqueThread`.
    pub client_id_thread: u64,
    /// 0x050 `ActiveRpcHandle`.
    pub active_rpc_handle: *mut c_void,
    /// 0x058 `ThreadLocalStoragePointer`: the static-TLS array (`gs:[0x58]`).
    pub thread_local_storage_pointer: *mut *mut c_void,
    /// 0x060 `ProcessEnvironmentBlock` (`gs:[0x60]`).
    pub process_environment_block: *mut Peb,
    /// 0x068 `LastErrorValue`.
    pub last_error_value: u32,
    /// 0x06C `CountOfOwnedCriticalSections`.
    pub count_of_owned_critical_sections: u32,
    /// 0x070 `CsrClientThread`.
    pub csr_client_thread: *mut c_void,
    /// 0x078 `Win32ThreadInfo`.
    pub win32_thread_info: *mut c_void,
    user32_reserved: [u32; 26], // 0x080
    user_reserved: [u32; 5],    // 0x0E8
    padding0: u32,              // 0x0FC
    /// 0x100 `WOW32Reserved`.
    pub wow32_reserved: *mut c_void,
    /// 0x108 `CurrentLocale`.
    pub current_locale: u32,
    /// 0x10C `FpSoftwareStatusRegister`.
    pub fp_software_status_register: u32,
    reserved0: [u8; 0x1478 - 0x110],
    /// 0x1478 `DeallocationStack`: the bottom of the stack reservation.
    pub deallocation_stack: *mut c_void,
    /// 0x1480 `TlsSlots[64]`: the inline static-TLS array.
    pub tls_slots: [*mut c_void; 64],
    reserved1: [u8; 0x1780 - 0x1680],
    /// 0x1780 `TlsExpansionSlots`: the static-TLS array past the 64 inline
    /// slots, allocated on first use.
    pub tls_expansion_slots: *mut *mut c_void,
    reserved2: [u8; TEB_SIZE - 0x1788],
}

// The offsets title code hardcodes. A change to a field breaks these.
const _: () = {
    assert!(std::mem::offset_of!(Teb, stack_base) == 0x008);
    assert!(std::mem::offset_of!(Teb, stack_limit) == 0x010);
    assert!(std::mem::offset_of!(Teb, self_pointer) == 0x030);
    assert!(std::mem::offset_of!(Teb, client_id_process) == 0x040);
    assert!(std::mem::offset_of!(Teb, client_id_thread) == 0x048);
    assert!(std::mem::offset_of!(Teb, thread_local_storage_pointer) == 0x058);
    assert!(std::mem::offset_of!(Teb, process_environment_block) == 0x060);
    assert!(std::mem::offset_of!(Teb, last_error_value) == 0x068);
    assert!(std::mem::offset_of!(Teb, wow32_reserved) == 0x100);
    assert!(std::mem::offset_of!(Teb, deallocation_stack) == 0x1478);
    assert!(std::mem::offset_of!(Teb, tls_slots) == 0x1480);
    assert!(std::mem::offset_of!(Teb, tls_expansion_slots) == 0x1780);
    assert!(std::mem::size_of::<Teb>() == TEB_SIZE);

    assert!(std::mem::offset_of!(Peb, mutant) == 0x008);
    assert!(std::mem::offset_of!(Peb, image_base_address) == 0x010);
    assert!(std::mem::offset_of!(Peb, ldr) == 0x018);
    assert!(std::mem::offset_of!(Peb, process_parameters) == 0x020);
    assert!(std::mem::offset_of!(Peb, process_heap) == 0x030);
    assert!(std::mem::offset_of!(Peb, fast_peb_lock) == 0x038);
    assert!(std::mem::offset_of!(Peb, nt_global_flag) == 0xBC);
    assert!(std::mem::size_of::<Peb>() == PEB_SIZE);

    assert!(std::mem::offset_of!(PebLdrData, ss_handle) == 0x08);
    assert!(std::mem::offset_of!(PebLdrData, in_load_order_module_list) == 0x10);
    assert!(std::mem::offset_of!(PebLdrData, in_memory_order_module_list) == 0x20);
    assert!(std::mem::offset_of!(PebLdrData, in_initialization_order_module_list) == 0x30);

    assert!(std::mem::offset_of!(ProcessParameters, current_directory) == 0x38);
    assert!(std::mem::offset_of!(ProcessParameters, dll_path) == 0x50);
    assert!(std::mem::offset_of!(ProcessParameters, image_path_name) == 0x60);
    assert!(std::mem::offset_of!(ProcessParameters, command_line) == 0x70);
    assert!(std::mem::offset_of!(ProcessParameters, environment) == 0x80);
};

/// Why a thread environment could not be installed.
#[derive(Debug, thiserror::Error)]
pub enum TebError {
    #[error("cannot allocate the TEB: {0}")]
    Allocate(io::Error),
    #[error("cannot install the GS base: {0}")]
    SetGs(io::Error),
    #[error("the static TLS of the thread cannot be set up: {0}")]
    Tls(#[from] TlsError),
}

/// The process-wide PEB and the buffers its pointers refer to.
struct ProcessEnvironment {
    peb: Box<Peb>,
    _ldr: Box<PebLdrData>,
    _parameters: Box<ProcessParameters>,
    // The UTF-16 buffers the UNICODE_STRINGs point into: boxed so their
    // addresses never change.
    _image_path: Box<[u16]>,
    _command_line: Box<[u16]>,
    _current_directory: Box<[u16]>,
    _environment: Box<[u16]>,
}

// SAFETY: everything in it is written once under the OnceLock and only read
// afterwards; the raw pointers point into the boxes it owns.
unsafe impl Send for ProcessEnvironment {}
// SAFETY: as above; no interior mutability.
unsafe impl Sync for ProcessEnvironment {}

static PROCESS: OnceLock<ProcessEnvironment> = OnceLock::new();
/// The main image's base, set before the PEB exists (applied at creation).
static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// The PEB of this process, creating it (and its process parameters) on
/// first use.
fn process() -> &'static ProcessEnvironment {
    PROCESS.get_or_init(|| {
        let image_path = wide(std::env::current_exe().unwrap_or_default().as_os_str());
        let command = command_line();
        let command_line = wide(std::ffi::OsStr::new(&command));
        let current_directory = wide(std::env::current_dir().unwrap_or_default().as_os_str());
        let environment = environment_block();

        let mut parameters = Box::new(ProcessParameters {
            maximum_length: std::mem::size_of::<ProcessParameters>() as u32,
            length: std::mem::size_of::<ProcessParameters>() as u32,
            flags: 0,
            debug_flags: 0,
            console_handle: std::ptr::null_mut(),
            console_flags: 0,
            padding0: 0,
            standard_input: std::ptr::null_mut(),
            standard_output: std::ptr::null_mut(),
            standard_error: std::ptr::null_mut(),
            current_directory: CurDir {
                dos_path: UnicodeString::empty(),
                handle: std::ptr::null_mut(),
            },
            dll_path: UnicodeString::empty(),
            image_path_name: UnicodeString::empty(),
            command_line: UnicodeString::empty(),
            environment: std::ptr::null_mut(),
            reserved: [0; 0x400 - 0x88],
        });
        parameters.current_directory.dos_path = UnicodeString::from_wide(&current_directory);
        parameters.image_path_name = UnicodeString::from_wide(&image_path);
        parameters.command_line = UnicodeString::from_wide(&command_line);
        parameters.environment = environment.as_ptr().cast_mut();

        let ldr = PebLdrData::new();
        let mut peb = Box::new(Peb {
            inherited_address_space: 0,
            read_image_file_exec_options: 0,
            being_debugged: 0,
            bit_field: 0,
            padding0: 0,
            mutant: std::ptr::null_mut(),
            image_base_address: MAIN_IMAGE_BASE.load(Ordering::SeqCst) as *mut c_void,
            ldr: &*ldr as *const PebLdrData as *mut PebLdrData,
            process_parameters: &mut *parameters,
            sub_system_data: std::ptr::null_mut(),
            process_heap: std::ptr::null_mut(),
            fast_peb_lock: std::ptr::null_mut(),
            reserved0: [0; 0xBC - 0x40],
            nt_global_flag: 0,
            reserved1: [0; PEB_SIZE - 0xC0],
        });
        // The parameters' own pointers are into the boxes above; the PEB
        // points at the boxes themselves.
        peb.process_parameters = &mut *parameters;
        ProcessEnvironment {
            peb,
            _ldr: ldr,
            _parameters: parameters,
            _image_path: image_path,
            _command_line: command_line,
            _current_directory: current_directory,
            _environment: environment,
        }
    })
}

/// The PEB of this process (Windows' `NtCurrentTeb()->ProcessEnvironmentBlock`,
/// process-wide).
pub fn peb() -> *mut Peb {
    &*process().peb as *const Peb as *mut Peb
}

/// Records the main image's base for `PEB.ImageBaseAddress`; call it when the
/// main image is mapped (before or after the PEB exists).
pub fn set_main_image_base(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::SeqCst);
    if let Some(process) = PROCESS.get() {
        let peb = &*process.peb as *const Peb as *mut Peb;
        // SAFETY: the PEB outlives the process, and this field is a plain
        // pointer written before title code runs.
        unsafe { (*peb).image_base_address = base as *mut c_void };
    }
}

fn wide(text: &std::ffi::OsStr) -> Box<[u16]> {
    use std::os::unix::ffi::OsStrExt;
    let lossy = String::from_utf8_lossy(text.as_bytes());
    lossy.encode_utf16().chain(Some(0)).collect()
}

/// A Windows-style command line: the quoted executable then the arguments.
fn command_line() -> String {
    let mut args = std::env::args_os();
    let exe = args
        .next()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let mut line = quote(&exe);
    for arg in args {
        line.push(' ');
        line.push_str(&quote(&arg.to_string_lossy()));
    }
    line
}

fn quote(arg: &str) -> String {
    if !arg.contains([' ', '\t', '"']) {
        return arg.to_owned();
    }
    let mut out = String::from("\"");
    for c in arg.chars() {
        if c == '"' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('"');
    out
}

/// The host environment as a Windows environment block: `KEY=VALUE` UTF-16
/// strings, each NUL-terminated, and a final NUL.
fn environment_block() -> Box<[u16]> {
    let mut block: Vec<u16> = Vec::new();
    let mut vars: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    vars.sort();
    for (key, value) in vars {
        block.extend(format!("{key}={value}").encode_utf16());
        block.push(0);
    }
    block.push(0);
    block.into_boxed_slice()
}

thread_local! {
    /// The TEB installed on this thread, if any. Reading it never touches the
    /// GS base, so it is safe before one is installed (and in a signal
    /// handler on a thread that has none).
    static INSTALLED_TEB: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reads this thread's TEB; null when no TEB is installed (the GS base is
/// only read by code that already has one).
pub fn current_teb() -> *mut Teb {
    INSTALLED_TEB.with(|teb| teb.get()) as *mut Teb
}

/// Reads this thread's static-TLS array; null when no TEB is installed.
pub fn tls_array() -> *mut *mut c_void {
    let teb = current_teb();
    if teb.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the TEB is installed on this thread and alive.
    unsafe { (*teb).thread_local_storage_pointer }
}

/// The current thread's id as Windows sees it here (the Linux tid).
pub fn current_thread_id() -> u32 {
    // SAFETY: a plain query of the calling thread.
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}

fn get_gs() -> u64 {
    let mut base: u64 = 0;
    // SAFETY: ARCH_GET_GS writes one u64 to the pointer.
    unsafe {
        libc::syscall(
            libc::SYS_arch_prctl,
            ARCH_GET_GS,
            &mut base as *mut u64 as libc::c_long,
        )
    };
    base
}

fn set_gs(base: u64) -> io::Result<()> {
    // SAFETY: ARCH_SET_GS sets the calling thread's GS base to a canonical
    // user address (our mapped TEB, or a value read from ARCH_GET_GS).
    let r = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base as libc::c_long) };
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn allocate(size: usize) -> io::Result<*mut u8> {
    // SAFETY: a fresh anonymous mapping, checked before use.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(p.cast())
    }
}

/// The thread's stack bounds `(base, limit, deallocation)` from pthread.
fn stack_bounds() -> (*mut c_void, *mut c_void, *mut c_void) {
    // SAFETY: pthread attribute queries on the calling thread; the attribute
    // object is initialised before use and destroyed after.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
        let mut addr: *mut c_void = std::ptr::null_mut();
        let mut size: usize = 0;
        let mut guard: usize = 0;
        let ok = libc::pthread_attr_getstack(&attr, &mut addr, &mut size) == 0
            && libc::pthread_attr_getguardsize(&attr, &mut guard) == 0;
        libc::pthread_attr_destroy(&mut attr);
        if !ok {
            return (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
        let base = addr.wrapping_add(size).cast();
        let limit = addr.wrapping_add(guard).cast();
        (base, limit, addr)
    }
}

/// Fills `teb` with this thread's and process's identity and stack bounds.
fn fill(teb: &mut Teb) {
    let (stack_base, stack_limit, deallocation) = stack_bounds();
    teb.stack_base = stack_base;
    teb.stack_limit = stack_limit;
    teb.deallocation_stack = deallocation;
    teb.self_pointer = teb;
    teb.client_id_process = u64::from(std::process::id());
    teb.client_id_thread = u64::from(current_thread_id());
    teb.process_environment_block = peb();
    teb.thread_local_storage_pointer = teb.tls_slots.as_mut_ptr();
}

/// The static-TLS slot of `index` on this thread: inline for the first 64,
/// in the expansion array after that (allocated on first use).
pub(crate) fn tls_slot(teb: *mut Teb, index: u32) -> Option<*mut *mut c_void> {
    if index >= tls::MAX_TLS_INDEX {
        return None;
    }
    let index = index as usize;
    // SAFETY: the TEB is this thread's, alive while installed.
    unsafe {
        if index < 64 {
            return Some((*teb).tls_slots.as_mut_ptr().add(index));
        }
        let mut expansion = (*teb).tls_expansion_slots;
        if expansion.is_null() {
            let count = tls::MAX_TLS_INDEX as usize - 64;
            let fresh =
                allocate(count * std::mem::size_of::<*mut c_void>()).ok()? as *mut *mut c_void;
            (*teb).tls_expansion_slots = fresh;
            expansion = fresh;
        }
        Some(expansion.add(index - 64))
    }
}

/// Installs the thread environment on this thread: a TEB of its own, GS
/// pointed at it, and the static-TLS blocks of every registered image
/// allocated (with `DLL_THREAD_ATTACH`/`DLL_THREAD_DETACH` callbacks run by
/// the returned guard's lifetime).
///
/// The PEB is the process's one; a thread always shares it.
pub fn install_thread() -> Result<ThreadEnvironment, TebError> {
    install(false)
}

/// Installs the thread environment on the process's first thread: like
/// [`install_thread`], but the static-TLS blocks are allocated without
/// running TLS callbacks (the loader runs each image's callbacks itself, in
/// `DLL_PROCESS_ATTACH` order), and they live for the process.
pub fn install_main() -> Result<ThreadEnvironment, TebError> {
    install(true)
}

fn install(main: bool) -> Result<ThreadEnvironment, TebError> {
    // The PEB exists before any TEB points at it.
    let _ = process();
    let memory = allocate(TEB_ALLOC).map_err(TebError::Allocate)?;
    // SAFETY: a fresh, zeroed, page-aligned mapping of TEB_ALLOC bytes, which
    // the layout of `Teb` fits in.
    let teb = memory.cast::<Teb>();
    let saved_gs = get_gs();
    // SAFETY: the mapping is ours and zeroed; `fill` writes plain fields.
    let filled = unsafe {
        teb.write(std::mem::zeroed());
        fill(&mut *teb);
        teb
    };
    if let Err(error) = set_gs(filled as u64) {
        // SAFETY: the mapping made above, unmapped once.
        unsafe { libc::munmap(memory.cast(), TEB_ALLOC) };
        return Err(TebError::SetGs(error));
    }
    let previous_teb = INSTALLED_TEB.with(|installed| installed.replace(filled as usize));
    match tls::attach(main, tls_slot) {
        Ok(tls) => Ok(ThreadEnvironment {
            teb,
            saved_gs,
            previous_teb,
            tls: Some(tls),
            main,
        }),
        Err(error) => {
            INSTALLED_TEB.with(|installed| installed.set(previous_teb));
            let _ = set_gs(saved_gs);
            // SAFETY: as above.
            unsafe { libc::munmap(memory.cast(), TEB_ALLOC) };
            Err(TebError::Tls(error))
        }
    }
}

/// An installed thread environment; dropping it restores the GS base the
/// thread had and frees the TEB (a thread's static-TLS blocks are detached
/// first; the main thread's stay for the process's life).
pub struct ThreadEnvironment {
    teb: *mut Teb,
    saved_gs: u64,
    /// The TEB installed before this one (restored on drop).
    previous_teb: usize,
    tls: Option<ThreadTls>,
    main: bool,
}

// Not `Send`: the TEB and the TLS blocks belong to the installing thread
// (raw pointers make that automatic).

impl ThreadEnvironment {
    /// The installed TEB.
    pub fn teb(&self) -> *mut Teb {
        self.teb
    }

    /// The PEB every thread shares.
    pub fn peb(&self) -> *mut Peb {
        // SAFETY: the TEB is installed and alive.
        unsafe { (*self.teb).process_environment_block }
    }

    /// Whether this is the process's main thread environment.
    pub fn is_main(&self) -> bool {
        self.main
    }
}

impl Drop for ThreadEnvironment {
    fn drop(&mut self) {
        if let Some(tls) = self.tls.take() {
            if self.main {
                // Other title threads may still run at process exit; as on
                // Windows, the blocks live until the process ends.
                std::mem::forget(tls);
            } else {
                tls.detach();
            }
        }
        let _ = set_gs(self.saved_gs);
        INSTALLED_TEB.with(|installed| installed.set(self.previous_teb));
        // SAFETY: the TEB was made by `install`, on this thread, and is
        // unmapped once.
        unsafe { libc::munmap(self.teb.cast(), TEB_ALLOC) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_windows() {
        // The `const _` offset assertions compile or do not; also check the
        // high-level invariants here.
        assert_eq!(TEB_SIZE, 0x1800);
        assert_eq!(std::mem::size_of::<Teb>(), TEB_SIZE);
        assert_eq!(std::mem::size_of::<Peb>(), PEB_SIZE);
    }

    #[test]
    fn unicode_string_reads_back() {
        let text: Vec<u16> = "hello".encode_utf16().chain(Some(0)).collect();
        let s = UnicodeString::from_wide(&text);
        assert_eq!(s.length, 10);
        assert_eq!(s.as_slice(), "hello".encode_utf16().collect::<Vec<_>>());
    }
}
