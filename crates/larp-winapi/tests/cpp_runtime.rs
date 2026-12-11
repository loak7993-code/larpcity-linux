//! The C++ runtime surface, end to end: every name in the census must bind,
//! a thrown exception must reach a vectored handler and resume, and the
//! unwinder must report the caller of a real Win64 frame.
//!
//! The export tables are reached the way the title reaches them: through
//! `LoadLibrary`/`GetProcAddress` on the DLL that exports each name
//! (`vcruntime140.dll`, `msvcp140.dll`, and `kernel32.dll` for the ucrtbase
//! start-up names that share the native table).

#![cfg(all(not(windows), target_os = "linux", target_arch = "x86_64"))]
#![allow(non_snake_case)]

use std::ffi::{CString, c_char, c_int, c_void};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_win64::seh::{
    Context, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, ExceptionPointers,
    add_vectored_exception_handler, remove_vectored_exception_handler,
};
use larp_winapi::Win32::Foundation::HMODULE;
use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

const VCRUNTIME_EXPORTS: &[&str] = &[
    "__C_specific_handler",
    "__current_exception",
    "__current_exception_context",
    "__CxxFrameHandler3",
    "_CxxThrowException",
    "__intrinsic_setjmp",
    "longjmp",
    "memchr",
    "memcmp",
    "memcpy",
    "memmove",
    "memset",
    "_purecall",
    "__RTDynamicCast",
    "_set_purecall_handler",
    "__std_exception_copy",
    "__std_exception_destroy",
    "__std_terminate",
    "__std_type_info_compare",
    "strchr",
    "strrchr",
    "strstr",
    "wcsrchr",
];

const MSVCP_EXPORTS: &[&str] = &[
    "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
    "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z",
    "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ",
    "??0ios_base@std@@IEAA@XZ",
    "??0_Locinfo@std@@QEAA@HPEBD@Z",
    "??0_Lockit@std@@QEAA@H@Z",
    "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    "??1ios_base@std@@UEAA@XZ",
    "??1_Locinfo@std@@QEAA@XZ",
    "??1_Lockit@std@@QEAA@XZ",
    "??4?$_Yarn@D@std@@QEAAAEAV01@PEBD@Z",
    "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z",
    "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z",
    "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@",
    "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@",
    "??_7ios_base@std@@6B@",
    "?always_noconv@codecvt_base@std@@QEBA_NXZ",
    "??Bid@locale@std@@QEAA_KXZ",
    "?classic@locale@std@@SAAEBV12@XZ",
    "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
    "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ",
    "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    "?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ",
    "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ",
    "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ",
    "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
    "?good@ios_base@std@@QEBA_NXZ",
    "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
    "?id@?$ctype@_W@std@@2V0locale@2@A",
    "?_Id_cnt@id@locale@std@@0HA",
    "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
    "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z",
    "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z",
    "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z",
    "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ",
    "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z",
    "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z",
    "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
    "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ",
    "?_Makeloc@_Locimp@locale@std@@CAPEAV123@AEBV_Locinfo@3@HPEAV123@PEBV23@@Z",
    "_Mtx_destroy_in_situ",
    "_Mtx_init_in_situ",
    "_Mtx_lock",
    "_Mtx_unlock",
    "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@_N@Z",
    "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
    "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ",
    "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
    "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ",
    "_Query_perf_counter",
    "_Query_perf_frequency",
    "?_Random_device@std@@YAIXZ",
    "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
    "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
    "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z",
    "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z",
    "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z",
    "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z",
    "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ",
    "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ",
    "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z",
    "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z",
    "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ",
    "?_Syserror_map@std@@YAPEBDH@Z",
    "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    "?_Throw_C_error@std@@YAXH@Z",
    "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ",
    "?uncaught_exception@std@@YA_NXZ",
    "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ",
    "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
    "?widen@?$ctype@_W@std@@QEBA_WD@Z",
    "?_Winerror_map@std@@YAHH@Z",
    "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z",
    "?_Xbad_alloc@std@@YAXXZ",
    "?_Xbad_function_call@std@@YAXXZ",
    "?_Xinvalid_argument@std@@YAXPEBD@Z",
    "?_Xlength_error@std@@YAXPEBD@Z",
    "?_Xout_of_range@std@@YAXPEBD@Z",
    "?_Xruntime_error@std@@YAXPEBD@Z",
    "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
    "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z",
    "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z",
    "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z",
    "_Xtime_get_ticks",
    // The streambuf/ios_base/_Locinfo batch (the second census).
    "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?fail@ios_base@std@@QEBA_NXZ",
    "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z",
    "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ",
    "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?pbase@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z",
    "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ",
    "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z",
    "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z",
    "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z",
    "_Thrd_yield",
    "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ",
    "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ",
];

/// The built-in module handle (the native export tables).
fn builtin() -> HMODULE {
    // SAFETY: a NUL-terminated module name.
    unsafe { LoadLibraryA(c"kernel32.dll".as_ptr().cast()) }
}

/// The C++ runtime DLL's handle (the same native table).
fn vcruntime() -> HMODULE {
    // SAFETY: a NUL-terminated module name; vcruntime140.dll is built in.
    unsafe { LoadLibraryA(c"vcruntime140.dll".as_ptr().cast()) }
}

/// The C++ standard library runtime DLL's handle.
fn msvcp() -> HMODULE {
    // SAFETY: a NUL-terminated module name; msvcp140.dll is built in.
    unsafe { LoadLibraryA(c"msvcp140.dll".as_ptr().cast()) }
}

/// `GetProcAddress`, as an address (0 when the name does not bind).
fn lookup(module: HMODULE, name: &str) -> usize {
    let name = CString::new(name).expect("export names have no NUL");
    // SAFETY: a loaded module and a NUL-terminated name.
    unsafe { GetProcAddress(module, name.as_ptr().cast()) }
        .map(|procedure| procedure as *const () as usize)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------
// Coverage: every census name binds.
// ---------------------------------------------------------------------

#[test]
fn every_vcruntime_export_resolves() {
    let module = vcruntime();
    assert!(
        !module.is_null(),
        "vcruntime140.dll must be a built-in module"
    );
    assert_eq!(VCRUNTIME_EXPORTS.len(), 23);
    for name in VCRUNTIME_EXPORTS {
        let address = lookup(module, name);
        assert!(
            address > 0x1_0000,
            "vcruntime140.dll!{name} did not resolve"
        );
    }
}

#[test]
fn every_msvcp_export_resolves_to_an_implementation_or_a_trap() {
    // SAFETY: a NUL-terminated module name; msvcp140.dll is built in.
    let module = msvcp();
    assert!(!module.is_null(), "msvcp140.dll must be a built-in module");
    assert_eq!(MSVCP_EXPORTS.len(), 127);

    let mut addresses = Vec::with_capacity(MSVCP_EXPORTS.len());
    for name in MSVCP_EXPORTS {
        let address = lookup(module, name);
        assert!(address > 0x1_0000, "msvcp140.dll!{name} did not resolve");
        addresses.push((name, address));
    }

    // Every trap is its own function, so two different unimplemented
    // exports are two different addresses; nothing is a shared null stub.
    let lockit = addresses
        .iter()
        .find(|(name, _)| **name == "??0_Lockit@std@@QEAA@H@Z")
        .map(|(_, address)| *address)
        .expect("Lockit constructor in the census");
    let locinfo = addresses
        .iter()
        .find(|(name, _)| **name == "??0_Locinfo@std@@QEAA@HPEBD@Z")
        .map(|(_, address)| *address)
        .expect("Locinfo constructor in the census");
    assert_ne!(lockit, locinfo);
}

// ---------------------------------------------------------------------
// A C++ throw reaches a vectored handler and execution resumes.
// ---------------------------------------------------------------------

/// Vectored handlers are process-global; the handler tests take turns.
static HANDLER_SERIAL: Mutex<()> = Mutex::new(());

static THROW_HANDLED: AtomicUsize = AtomicUsize::new(0);
static THROWN_CODE: AtomicUsize = AtomicUsize::new(0);
static THROWN_MAGIC: AtomicUsize = AtomicUsize::new(0);
static THROWN_OBJECT: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn catch_cxx_throw(pointers: *mut ExceptionPointers) -> i32 {
    if pointers.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the dispatcher passes a live exception record.
    let record = unsafe { &*(*pointers).exception_record };
    if record.exception_code != 0xE06D_7363 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    THROWN_CODE.store(record.exception_code as usize, Ordering::SeqCst);
    if record.number_parameters >= 3 {
        THROWN_MAGIC.store(record.exception_information[0] as usize, Ordering::SeqCst);
        THROWN_OBJECT.store(record.exception_information[1] as usize, Ordering::SeqCst);
    }
    THROW_HANDLED.fetch_add(1, Ordering::SeqCst);
    // Resuming lets `_CxxThrowException` return to the test: proof the
    // dispatch reached the handler instead of terminating.
    EXCEPTION_CONTINUE_EXECUTION
}

#[test]
fn a_thrown_cxx_exception_reaches_a_vectored_handler_and_resumes() {
    let _serial = HANDLER_SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let module = vcruntime();
    let address = lookup(module, "_CxxThrowException");
    assert!(address > 0x1_0000, "_CxxThrowException must bind");
    // SAFETY: the export has the Win64 C++ throw signature.
    let throw: unsafe extern "win64" fn(*mut c_void, *const c_void) =
        unsafe { std::mem::transmute(address) };

    THROW_HANDLED.store(0, Ordering::SeqCst);
    THROWN_CODE.store(0, Ordering::SeqCst);
    THROWN_MAGIC.store(0, Ordering::SeqCst);
    THROWN_OBJECT.store(0, Ordering::SeqCst);

    let token =
        add_vectored_exception_handler(true, catch_cxx_throw).expect("a vectored handler token");
    let mut exception_object = 0xA5A5_5A5A_u64;
    let object_address = (&mut exception_object as *mut u64) as usize;
    // SAFETY: a fake exception object and a null _ThrowInfo; the handler
    // resumes immediately and does not dereference either.
    unsafe { throw((&mut exception_object as *mut u64).cast(), std::ptr::null()) };
    remove_vectored_exception_handler(token);

    assert_eq!(THROW_HANDLED.load(Ordering::SeqCst), 1, "handler ran once");
    assert_eq!(THROWN_CODE.load(Ordering::SeqCst), 0xE06D_7363);
    assert_eq!(THROWN_MAGIC.load(Ordering::SeqCst), 0x1993_0520);
    assert_eq!(THROWN_OBJECT.load(Ordering::SeqCst), object_address);
    // Reaching this point is the "resumes past the call" assertion.
}

// ---------------------------------------------------------------------
// RaiseException: an arbitrary record goes through the same dispatch.
// ---------------------------------------------------------------------

static RAISE_CODE: AtomicUsize = AtomicUsize::new(0);
static RAISE_ARGUMENT: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn catch_raised(pointers: *mut ExceptionPointers) -> i32 {
    if pointers.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the dispatcher passes a live exception record.
    let record = unsafe { &*(*pointers).exception_record };
    if record.exception_code != 0xDEAD_BEEF {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    RAISE_CODE.store(record.exception_code as usize, Ordering::SeqCst);
    if record.number_parameters >= 1 {
        RAISE_ARGUMENT.store(record.exception_information[0] as usize, Ordering::SeqCst);
    }
    EXCEPTION_CONTINUE_EXECUTION
}

#[test]
fn raise_exception_dispatches_a_caller_built_record() {
    let _serial = HANDLER_SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let module = vcruntime();
    let address = lookup(module, "RaiseException");
    assert!(address > 0x1_0000, "RaiseException must bind");
    // SAFETY: the RaiseException signature.
    let raise: unsafe extern "win64" fn(u32, u32, u32, *const usize) =
        unsafe { std::mem::transmute(address) };

    RAISE_CODE.store(0, Ordering::SeqCst);
    RAISE_ARGUMENT.store(0, Ordering::SeqCst);
    let token =
        add_vectored_exception_handler(true, catch_raised).expect("a vectored handler token");
    let argument: usize = 0x1234_5678;
    // SAFETY: one argument word, as announced by `nargs`.
    unsafe { raise(0xDEAD_BEEF, 0, 1, &argument) };
    remove_vectored_exception_handler(token);

    assert_eq!(RAISE_CODE.load(Ordering::SeqCst), 0xDEAD_BEEF);
    assert_eq!(RAISE_ARGUMENT.load(Ordering::SeqCst), argument);
}

// ---------------------------------------------------------------------
// RtlVirtualUnwind reports a real Win64 frame's caller.
// ---------------------------------------------------------------------

/// A small Win64 leaf function: it has no `.pdata`, so its frame is exactly
/// `rsp -> return address`, the case `RtlVirtualUnwind` resolves by reading
/// the stack.
extern "win64" fn leaf_frame() {}

/// Returns the caller's return address: `[rsp]` at entry is the address the
/// call will resume at.
#[unsafe(naked)]
unsafe extern "win64" fn caller_return_address() -> u64 {
    core::arch::naked_asm!("mov rax, [rsp]", "ret");
}

#[test]
fn rtl_virtual_unwind_returns_the_callers_rip() {
    let module = vcruntime();
    let address = lookup(module, "RtlVirtualUnwind");
    assert!(address > 0x1_0000, "RtlVirtualUnwind must bind");
    // SAFETY: the RtlVirtualUnwind signature.
    let unwind: unsafe extern "win64" fn(
        u32,
        u64,
        u64,
        *const c_void,
        *mut Context,
        *mut *mut c_void,
        *mut u64,
        *mut c_void,
    ) -> *mut c_void = unsafe { std::mem::transmute(address) };

    // A real return address, observed at a call site in this function.
    // SAFETY: returns `[rsp]` and returns normally.
    let expected_return_address = unsafe { caller_return_address() };
    assert_ne!(expected_return_address, 0);

    // The leaf frame of `leaf_frame`: `rsp` points at the return address.
    // The slot is a live local, so the unwind call's own frame (below this
    // one) cannot overwrite it.
    let mut return_slot = expected_return_address;
    let slot_address = (&mut return_slot as *mut u64) as usize;
    let mut context = Context {
        rip: leaf_frame as *const () as usize as u64,
        rsp: slot_address as u64,
        ..Context::default()
    };

    let mut handler_data: *mut c_void = std::ptr::null_mut();
    let mut establisher_frame = 0u64;
    // SAFETY: a live context; nothing is registered at this RIP, so the
    // unwinder takes the leaf path.
    unsafe {
        unwind(
            0,
            0,
            context.rip,
            std::ptr::null(),
            &mut context,
            &mut handler_data,
            &mut establisher_frame,
            std::ptr::null_mut(),
        );
    }

    assert_eq!(
        context.rip, expected_return_address,
        "the unwound RIP must be the frame's return address"
    );
    assert_eq!(
        context.rsp,
        slot_address as u64 + 8,
        "the stack must unwind by one slot"
    );
    assert!(handler_data.is_null(), "no chained handler is reported");
}

#[test]
fn rtl_capture_context_describes_the_call_site() {
    let module = vcruntime();
    let address = lookup(module, "RtlCaptureContext");
    assert!(address > 0x1_0000, "RtlCaptureContext must bind");
    // SAFETY: the RtlCaptureContext signature.
    let capture: unsafe extern "win64" fn(*mut Context) = unsafe { std::mem::transmute(address) };
    let mut context = Context::default();
    // SAFETY: a writable CONTEXT.
    unsafe { capture(&mut context) };
    assert_ne!(
        context.rip, 0,
        "RIP must be the return address into the caller"
    );
    assert_ne!(context.rsp, 0, "RSP must be the caller's stack pointer");
}

// ---------------------------------------------------------------------
// CRT start-up tables.
// ---------------------------------------------------------------------

static INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static INIT_E_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn init_one() {
    INIT_CALLS.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "win64" fn init_two() {
    INIT_CALLS.fetch_add(1, Ordering::SeqCst);
}

static INIT_TABLE: [Option<unsafe extern "win64" fn()>; 3] = [Some(init_one), Some(init_two), None];

unsafe extern "win64" fn init_e_ok() -> i32 {
    INIT_E_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

unsafe extern "win64" fn init_e_stop() -> i32 {
    INIT_E_CALLS.fetch_add(1, Ordering::SeqCst);
    7
}

static INIT_E_TABLE: [Option<unsafe extern "win64" fn() -> i32>; 3] =
    [Some(init_e_ok), Some(init_e_stop), None];

#[test]
fn initterm_calls_the_table_and_stops_at_null() {
    let module = builtin();
    let address = lookup(module, "_initterm");
    assert!(address > 0x1_0000, "_initterm must bind");
    // SAFETY: the _initterm signature.
    let initterm: unsafe extern "win64" fn(
        *mut Option<unsafe extern "win64" fn()>,
        *mut Option<unsafe extern "win64" fn()>,
    ) = unsafe { std::mem::transmute(address) };
    INIT_CALLS.store(0, Ordering::SeqCst);
    let begin = INIT_TABLE.as_ptr().cast_mut();
    // SAFETY: three entries; the third is null (the table's terminator).
    unsafe { initterm(begin, begin.add(INIT_TABLE.len())) };
    assert_eq!(INIT_CALLS.load(Ordering::SeqCst), 2);

    let e_address = lookup(module, "_initterm_e");
    assert!(e_address > 0x1_0000, "_initterm_e must bind");
    // SAFETY: the _initterm_e signature.
    let initterm_e: unsafe extern "win64" fn(
        *mut Option<unsafe extern "win64" fn() -> i32>,
        *mut Option<unsafe extern "win64" fn() -> i32>,
    ) -> i32 = unsafe { std::mem::transmute(e_address) };
    INIT_E_CALLS.store(0, Ordering::SeqCst);
    let begin = INIT_E_TABLE.as_ptr().cast_mut();
    // SAFETY: three entries; entry two returns 7 and stops the walk.
    let result = unsafe { initterm_e(begin, begin.add(INIT_E_TABLE.len())) };
    assert_eq!(result, 7, "_initterm_e returns the first failing status");
    assert_eq!(INIT_E_CALLS.load(Ordering::SeqCst), 2);
}

static ONEXIT_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn on_exit() -> i32 {
    ONEXIT_CALLS.fetch_add(1, Ordering::SeqCst);
    0
}

/// The `_onexit_table_t` shape the CRT passes around (three cursors).
#[repr(C)]
struct OnexitTable {
    first: *mut c_void,
    last: *mut c_void,
    end: *mut c_void,
}

#[test]
fn onexit_table_runs_a_registered_function_once() {
    let module = builtin();
    let initialize_address = lookup(module, "_initialize_onexit_table");
    let register_address = lookup(module, "_register_onexit_function");
    let execute_address = lookup(module, "_execute_onexit_table");
    assert!(initialize_address > 0x1_0000 && register_address > 0x1_0000);
    assert!(execute_address > 0x1_0000);

    // SAFETY: the CRT's onexit signatures.
    let initialize: unsafe extern "win64" fn(*mut OnexitTable) -> i32 =
        unsafe { std::mem::transmute(initialize_address) };
    // SAFETY: as above.
    let register: unsafe extern "win64" fn(
        *mut OnexitTable,
        Option<unsafe extern "win64" fn() -> i32>,
    ) -> i32 = unsafe { std::mem::transmute(register_address) };
    // SAFETY: as above.
    let execute: unsafe extern "win64" fn(*mut OnexitTable) -> i32 =
        unsafe { std::mem::transmute(execute_address) };

    let mut table = OnexitTable {
        first: std::ptr::null_mut(),
        last: std::ptr::null_mut(),
        end: std::ptr::null_mut(),
    };
    ONEXIT_CALLS.store(0, Ordering::SeqCst);
    // SAFETY: a table owned by this test.
    assert_eq!(unsafe { initialize(&mut table) }, 0);
    // SAFETY: as above.
    assert_eq!(unsafe { register(&mut table, Some(on_exit)) }, 0);
    // SAFETY: as above.
    assert_eq!(unsafe { execute(&mut table) }, 0);
    assert_eq!(ONEXIT_CALLS.load(Ordering::SeqCst), 1);
    // Executing again runs nothing: the table was emptied.
    // SAFETY: as above.
    assert_eq!(unsafe { execute(&mut table) }, 0);
    assert_eq!(ONEXIT_CALLS.load(Ordering::SeqCst), 1);
}

// ---------------------------------------------------------------------
// setjmp/longjmp round trip (validates the naked _JUMP_BUFFER code).
// ---------------------------------------------------------------------

fn setjmp_then_longjmp(
    setjmp: unsafe extern "win64" fn(*mut u8) -> i32,
    longjmp: unsafe extern "win64" fn(*const u8, i32),
    buffer: *mut u8,
) -> i32 {
    // SAFETY: `buffer` is a `_JUMP_BUFFER`-sized, writable block.
    let first = unsafe { setjmp(buffer) };
    if first == 0 {
        // SAFETY: the buffer was just filled by setjmp.
        unsafe { longjmp(buffer, 7) };
        unreachable!("longjmp must not return");
    }
    first
}

#[test]
fn setjmp_longjmp_round_trip() {
    let module = vcruntime();
    let setjmp_address = lookup(module, "__intrinsic_setjmp");
    let longjmp_address = lookup(module, "longjmp");
    assert!(setjmp_address > 0x1_0000 && longjmp_address > 0x1_0000);
    // SAFETY: the setjmp/longjmp signatures.
    let setjmp: unsafe extern "win64" fn(*mut u8) -> i32 =
        unsafe { std::mem::transmute(setjmp_address) };
    // SAFETY: as above.
    let longjmp: unsafe extern "win64" fn(*const u8, i32) =
        unsafe { std::mem::transmute(longjmp_address) };

    // `_JUMP_BUFFER` is 0x100 bytes; over-align it for the XMM stores.
    #[repr(C, align(16))]
    struct JumpBuffer([u8; 0x100]);
    let mut buffer = JumpBuffer([0; 0x100]);
    let value = setjmp_then_longjmp(setjmp, longjmp, buffer.0.as_mut_ptr());
    assert_eq!(value, 7, "longjmp makes setjmp return its value");
}

// ---------------------------------------------------------------------
// The implemented msvcp140 subset.
// ---------------------------------------------------------------------

#[test]
fn mutexes_lock_recursively_and_destroy_cleanly() {
    // SAFETY: msvcp140.dll is built in.
    let module = msvcp();
    assert!(!module.is_null());
    let init_address = lookup(module, "_Mtx_init_in_situ");
    let lock_address = lookup(module, "_Mtx_lock");
    let unlock_address = lookup(module, "_Mtx_unlock");
    let destroy_address = lookup(module, "_Mtx_destroy_in_situ");
    assert!(init_address > 0x1_0000 && lock_address > 0x1_0000);
    assert!(unlock_address > 0x1_0000 && destroy_address > 0x1_0000);
    // SAFETY: the CRT mutex signatures.
    let init: unsafe extern "win64" fn(*mut u8, i32) = unsafe { std::mem::transmute(init_address) };
    // SAFETY: as above.
    let lock: unsafe extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(lock_address) };
    // SAFETY: as above.
    let unlock: unsafe extern "win64" fn(*mut u8) = unsafe { std::mem::transmute(unlock_address) };
    // SAFETY: as above.
    let destroy: unsafe extern "win64" fn(*mut u8) =
        unsafe { std::mem::transmute(destroy_address) };

    // The caller's storage: MSVC's `_Mtx_internal_imp_t` (0x38 bytes).
    let mut storage = [0u8; 0x40];
    // SAFETY: a storage block at least as large as MSVC's mutex.
    unsafe {
        init(storage.as_mut_ptr(), 0);
        lock(storage.as_mut_ptr());
        lock(storage.as_mut_ptr()); // recursive, like CRITICAL_SECTION
        unlock(storage.as_mut_ptr());
        unlock(storage.as_mut_ptr());
        destroy(storage.as_mut_ptr());
    }

    // Current MSVC constructs `std::mutex` with a constexpr zeroed storage
    // and never calls `_Mtx_init_in_situ`: the first lock must initialize it.
    let mut storage = [0u8; 0x40];
    // SAFETY: as above; no init call, exactly like the constexpr ctor.
    unsafe {
        lock(storage.as_mut_ptr());
        unlock(storage.as_mut_ptr());
        destroy(storage.as_mut_ptr());
    }
}

#[test]
fn clocks_are_consistent() {
    let module = msvcp();
    let counter_address = lookup(module, "_Query_perf_counter");
    let frequency_address = lookup(module, "_Query_perf_frequency");
    assert!(counter_address > 0x1_0000 && frequency_address > 0x1_0000);
    // SAFETY: the QPC signatures.
    let counter: unsafe extern "win64" fn() -> i64 =
        unsafe { std::mem::transmute(counter_address) };
    // SAFETY: as above.
    let frequency: unsafe extern "win64" fn() -> i64 =
        unsafe { std::mem::transmute(frequency_address) };
    // SAFETY: no arguments.
    let ticks_per_second = unsafe { frequency() };
    assert_eq!(ticks_per_second, 10_000_000);
    // SAFETY: no arguments.
    let first = unsafe { counter() };
    // SAFETY: no arguments.
    let second = unsafe { counter() };
    assert!(
        second >= first,
        "the performance counter must not go backwards"
    );
    assert!(first > 0);
}

#[test]
fn std_exception_data_copies_and_destroys() {
    let module = vcruntime();
    let copy_address = lookup(module, "__std_exception_copy");
    let destroy_address = lookup(module, "__std_exception_destroy");
    assert!(copy_address > 0x1_0000 && destroy_address > 0x1_0000);
    // SAFETY: the `__std_exception_data` signatures.
    let copy: unsafe extern "win64" fn(*const ExceptionData, *mut ExceptionData) =
        unsafe { std::mem::transmute(copy_address) };
    // SAFETY: as above.
    let destroy: unsafe extern "win64" fn(*mut ExceptionData) =
        unsafe { std::mem::transmute(destroy_address) };

    let source = ExceptionData {
        what: c"boom".as_ptr(),
        do_free: false,
    };
    let mut destination = ExceptionData {
        what: std::ptr::null(),
        do_free: false,
    };
    // SAFETY: both structs are valid; the implementation allocates the copy.
    unsafe { copy(&source, &mut destination) };
    assert!(destination.do_free, "the copied text is owned");
    // SAFETY: `what` is the NUL-terminated copy just allocated.
    assert_eq!(
        unsafe { std::ffi::CStr::from_ptr(destination.what) },
        c"boom"
    );
    // SAFETY: the destination is the struct filled above.
    unsafe { destroy(&mut destination) };
    assert!(destination.what.is_null());
    assert!(!destination.do_free);
}

#[repr(C)]
struct ExceptionData {
    what: *const std::ffi::c_char,
    do_free: bool,
}

#[test]
fn std_type_info_compare_ignores_the_leading_dot() {
    let module = vcruntime();
    let compare_address = lookup(module, "__std_type_info_compare");
    assert!(
        compare_address > 0x1_0000,
        "__std_type_info_compare must bind"
    );
    // SAFETY: the comparison signature.
    let compare: unsafe extern "win64" fn(*const c_void, *const c_void) -> i32 =
        unsafe { std::mem::transmute(compare_address) };

    // `__std_type_info_data` is one pointer to the decorated name.
    let thing = c".?AVThing@@".as_ptr();
    let same = c".?AVThing@@".as_ptr();
    let other = c".?AVOther@@".as_ptr();
    // SAFETY: pointers to the decorated-name fields of two type_info data
    // objects; the function only reads through them.
    unsafe {
        assert_eq!(
            compare(
                &thing as *const _ as *const c_void,
                &same as *const _ as *const c_void
            ),
            0
        );
        assert_ne!(
            compare(
                &thing as *const _ as *const c_void,
                &other as *const _ as *const c_void
            ),
            0
        );
    }
}

// ---------------------------------------------------------------------
// A trap is never executed in this process: a child test binary calls one
// and must print the mangled symbol and exit with code 3.
// ---------------------------------------------------------------------

const TRAP_PROBE_ENV: &str = "LARP_CPP_TRAP_PROBE";
const TRAP_PROBE_SYMBOL: &str = "??0_Lockit@std@@QEAA@H@Z";

#[test]
fn msvcp_trap_child() {
    // Only the parent's `Command` reaches this body with the variable set.
    if std::env::var_os(TRAP_PROBE_ENV).is_none() {
        return;
    }
    let module = msvcp();
    assert!(!module.is_null());
    let address = lookup(module, TRAP_PROBE_SYMBOL);
    assert!(address > 0x1_0000, "the trap must bind");
    // SAFETY: a trap function never returns; no argument is read.
    let trap: unsafe extern "win64" fn() = unsafe { std::mem::transmute(address) };
    unsafe { trap() };
    panic!("the trap returned instead of stopping the process");
}

#[test]
fn msvcp_trap_names_its_symbol_and_stops_in_a_child() {
    let executable = std::env::current_exe().expect("the test binary path");
    let output = Command::new(executable)
        .args([
            "--exact",
            "msvcp_trap_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(TRAP_PROBE_ENV, "1")
        .output()
        .expect("the child test binary runs");
    assert!(
        !output.status.success(),
        "the child must not exit successfully"
    );
    assert_eq!(
        output.status.code(),
        Some(3),
        "the trap exits with Windows abort's code"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(TRAP_PROBE_SYMBOL),
        "the trap log must name the symbol; got: {stderr}"
    );
}

// ---------------------------------------------------------------------
// The MSVC object layouts the streambuf/ios_base/_Locinfo exports name.
// Every offset here is the documented x64 layout; the test fails if the
// accessors and this description disagree.
// ---------------------------------------------------------------------

/// `basic_streambuf<char, char_traits<char>>` (x64).
#[repr(C)]
struct Streambuf {
    vtable: usize,
    gfirst: *mut c_char,
    pfirst: *mut c_char,
    igfirst: *mut *mut c_char,
    ipfirst: *mut *mut c_char,
    gnext: *mut c_char,
    pnext: *mut c_char,
    ignext: *mut *mut c_char,
    ipnext: *mut *mut c_char,
    gcount: c_int,
    pcount: c_int,
    igcount: *mut c_int,
    ipcount: *mut c_int,
    plocale: usize,
}

/// `_Cvtvec`, 44 bytes.
#[repr(C)]
struct Cvtvec {
    page: u32,
    mbcurmax: u32,
    isclocale: c_int,
    isleadbyte: [u8; 32],
}

type Eback = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Gptr = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Pptr = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Egptr = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Epptr = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Pbase = unsafe extern "win64" fn(*const u8) -> *mut c_char;
type Bump = unsafe extern "win64" fn(*mut u8, c_int);
type Setg = unsafe extern "win64" fn(*mut u8, *mut c_char, *mut c_char, *mut c_char);
type Setp2 = unsafe extern "win64" fn(*mut u8, *mut c_char, *mut c_char);
type Setp3 = unsafe extern "win64" fn(*mut u8, *mut c_char, *mut c_char, *mut c_char);
type Fail = unsafe extern "win64" fn(*const u8) -> bool;
type Getcvt = unsafe extern "win64" fn(*mut Cvtvec, *const u8) -> *mut Cvtvec;
type WideTable = unsafe extern "win64" fn(*const u8) -> *const u16;
type Yield = unsafe extern "win64" fn();

fn msvcp_fn<T: Copy>(name: &str) -> T {
    let address = lookup(msvcp(), name);
    assert!(address > 0x1_0000, "msvcp140.dll!{name} did not resolve");
    unsafe { std::mem::transmute_copy(&address) }
}

#[test]
fn the_streambuf_field_offsets_are_the_documented_x64_layout() {
    assert_eq!(core::mem::size_of::<Streambuf>(), 0x68);
    assert_eq!(core::mem::offset_of!(Streambuf, gfirst), 0x08);
    assert_eq!(core::mem::offset_of!(Streambuf, pfirst), 0x10);
    assert_eq!(core::mem::offset_of!(Streambuf, igfirst), 0x18);
    assert_eq!(core::mem::offset_of!(Streambuf, ipfirst), 0x20);
    assert_eq!(core::mem::offset_of!(Streambuf, gnext), 0x28);
    assert_eq!(core::mem::offset_of!(Streambuf, pnext), 0x30);
    assert_eq!(core::mem::offset_of!(Streambuf, ignext), 0x38);
    assert_eq!(core::mem::offset_of!(Streambuf, ipnext), 0x40);
    assert_eq!(core::mem::offset_of!(Streambuf, gcount), 0x48);
    assert_eq!(core::mem::offset_of!(Streambuf, pcount), 0x4c);
    assert_eq!(core::mem::offset_of!(Streambuf, igcount), 0x50);
    assert_eq!(core::mem::offset_of!(Streambuf, ipcount), 0x58);
    assert_eq!(core::mem::size_of::<Cvtvec>(), 44);
}

#[test]
fn the_read_buffer_accessors_walk_the_documented_fields() {
    let eback: Eback = msvcp_fn("?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let gptr: Gptr = msvcp_fn("?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let egptr: Egptr = msvcp_fn("?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let gbump: Bump = msvcp_fn("?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z");
    let setg: Setg = msvcp_fn("?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z");

    let mut characters = [0u8; 16];
    let base = characters.as_mut_ptr().cast::<c_char>();
    let mut buf: Streambuf = unsafe { core::mem::zeroed() };
    // `_Init` points the indirect members at their inline slots.
    buf.igfirst = core::ptr::addr_of_mut!(buf.gfirst);
    buf.ipfirst = core::ptr::addr_of_mut!(buf.pfirst);
    buf.ignext = core::ptr::addr_of_mut!(buf.gnext);
    buf.ipnext = core::ptr::addr_of_mut!(buf.pnext);
    buf.igcount = core::ptr::addr_of_mut!(buf.gcount);
    buf.ipcount = core::ptr::addr_of_mut!(buf.pcount);
    let this = core::ptr::addr_of_mut!(buf).cast::<u8>();

    unsafe { setg(this, base, base.add(2), base.add(6)) };
    assert_eq!(unsafe { eback(this.cast_const()) }, base);
    assert_eq!(unsafe { gptr(this.cast_const()) }, unsafe { base.add(2) });
    assert_eq!(unsafe { egptr(this.cast_const()) }, unsafe { base.add(6) });
    assert_eq!(buf.gcount, 4);
    unsafe { gbump(this, 3) };
    assert_eq!(buf.gnext, unsafe { base.add(5) });
    assert_eq!(buf.gcount, 1);
    // egptr is gnext + gcount, so it is unchanged by the bump.
    assert_eq!(unsafe { egptr(this.cast_const()) }, unsafe { base.add(6) });
}

#[test]
fn the_write_buffer_accessors_walk_the_documented_fields() {
    let pptr: Pptr = msvcp_fn("?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let epptr: Epptr = msvcp_fn("?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let pbase: Pbase = msvcp_fn("?pbase@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ");
    let pbump: Bump = msvcp_fn("?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z");
    let setp2: Setp2 = msvcp_fn("?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z");
    let setp3: Setp3 = msvcp_fn("?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z");

    let mut characters = [0u8; 16];
    let base = characters.as_mut_ptr().cast::<c_char>();
    let mut buf: Streambuf = unsafe { core::mem::zeroed() };
    buf.igfirst = core::ptr::addr_of_mut!(buf.gfirst);
    buf.ipfirst = core::ptr::addr_of_mut!(buf.pfirst);
    buf.ignext = core::ptr::addr_of_mut!(buf.gnext);
    buf.ipnext = core::ptr::addr_of_mut!(buf.pnext);
    buf.igcount = core::ptr::addr_of_mut!(buf.gcount);
    buf.ipcount = core::ptr::addr_of_mut!(buf.pcount);
    let this = core::ptr::addr_of_mut!(buf).cast::<u8>();

    unsafe { setp2(this, base, base.add(8)) };
    assert_eq!(unsafe { pptr(this.cast_const()) }, base);
    assert_eq!(unsafe { pbase(this.cast_const()) }, base);
    assert_eq!(unsafe { epptr(this.cast_const()) }, unsafe { base.add(8) });
    assert_eq!(buf.pcount, 8);
    unsafe { pbump(this, 2) };
    assert_eq!(buf.pnext, unsafe { base.add(2) });
    assert_eq!(buf.pcount, 6);
    assert_eq!(unsafe { epptr(this.cast_const()) }, unsafe { base.add(8) });

    unsafe { setp3(this, base, base.add(4), base.add(10)) };
    assert_eq!(buf.pnext, unsafe { base.add(4) });
    assert_eq!(buf.pcount, 6);
    assert_eq!(unsafe { epptr(this.cast_const()) }, unsafe { base.add(10) });
}

#[test]
fn ios_base_fail_reads_the_state_word_and_locinfo_answers_the_c_locale() {
    let fail: Fail = msvcp_fn("?fail@ios_base@std@@QEBA_NXZ");
    let mut ios = [0u8; 0x50];
    // `_Mystate` sits after the vftable and `_Stdstr`.
    assert!(!unsafe { fail(ios.as_ptr()) });
    ios[0x10..0x14].copy_from_slice(&4u32.to_le_bytes());
    assert!(unsafe { fail(ios.as_ptr()) });
    ios[0x10..0x14].copy_from_slice(&2u32.to_le_bytes());
    assert!(!unsafe { fail(ios.as_ptr()) });
    ios[0x10..0x14].copy_from_slice(&1u32.to_le_bytes());
    assert!(unsafe { fail(ios.as_ptr()) });

    let getcvt: Getcvt = msvcp_fn("?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ");
    let mut cvt = Cvtvec {
        page: 0xFFFF_FFFF,
        mbcurmax: 0xFFFF_FFFF,
        isclocale: -1,
        isleadbyte: [0xFF; 32],
    };
    let returned = unsafe { getcvt(&mut cvt, core::ptr::null()) };
    assert_eq!(returned as usize, core::ptr::addr_of_mut!(cvt) as usize);
    assert_eq!(cvt.page, 0, "the C locale's code page");
    assert_eq!(cvt.mbcurmax, 1);
    assert_eq!(cvt.isclocale, 1);
    assert!(cvt.isleadbyte.iter().all(|byte| *byte == 0));

    let days: WideTable = msvcp_fn("?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ");
    let table = unsafe { days(core::ptr::null()) };
    assert!(!table.is_null());
    let mut text = Vec::new();
    for index in 0..256 {
        let unit = unsafe { *table.add(index) };
        if unit == 0 {
            break;
        }
        text.push(unit);
    }
    let text = String::from_utf16(&text).expect("the day table is UTF-16");
    assert!(text.starts_with(":Sun:Sunday:Mon:Monday"), "got {text}");

    let months: WideTable = msvcp_fn("?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ");
    let table = unsafe { months(core::ptr::null()) };
    let mut text = Vec::new();
    for index in 0..256 {
        let unit = unsafe { *table.add(index) };
        if unit == 0 {
            break;
        }
        text.push(unit);
    }
    let text = String::from_utf16(&text).expect("the month table is UTF-16");
    assert!(text.starts_with(":Jan:January:Feb:February"), "got {text}");

    let yield_to_others: Yield = msvcp_fn("_Thrd_yield");
    unsafe { yield_to_others() };
}
