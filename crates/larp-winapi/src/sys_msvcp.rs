//! `msvcp140.dll`: the parts of Microsoft's C++ standard library runtime
//! this build can model safely, and a diagnosable stop for everything else.
//!
//! MSVC's exported C++ symbols traffic in object layouts (iostreams, locales,
//! stream buffers, `std::exception` hierarchies) that only the exact CRT
//! version knows. Returning a plausible-looking fake for one of those is
//! silent corruption, so the policy here is:
//!
//! * implement what is layout-free or whose layout is ours to own — mutexes
//!   (the caller's storage holds a host mutex pointer), clocks, randomness,
//!   error text, `uncaught_exception`, two character-trait queries, the
//!   `locale::id` counters, and trap-filled stream vtables;
//! * the `std::_X*` throwers log and abort (they must never return, and this
//!   build cannot construct the `std::exception` objects behind them);
//! * every other mangled export resolves to its own small trap function that
//!   names the symbol in the log and ends the process with code 3.
//!
//! The census list and this module are checked against each other in
//! `tests/cpp_runtime.rs`: every name must resolve to an implementation or a
//! trap, never to null.

use core::ffi::{CStr, c_char, c_int, c_void};
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Once;

use crate::sys_vcruntime::{abort_with, uncaught_count};

// ---------------------------------------------------------------------
// Mutexes: `_Mtx_t` points at MSVC's `_Mtx_internal_imp_t` embedded in the
// caller's object (std::mutex: `_Mtx_internal_imp_t _Mtx_storage`). We place
// a host pthread mutex at the start of that storage and use the trailing
// `_Thread_id`/`_Count` words as a magic marker.
//
// This matters: current MSVC constructs `std::mutex` with a *constexpr*
// constructor that only zeroes the storage (no call to `_Mtx_init_in_situ`),
// so the first `_Mtx_lock` can be our first contact with the object. It also
// defaults the destructor, so `_Mtx_destroy_in_situ` may never run: in-place
// storage leaks nothing.
// ---------------------------------------------------------------------

/// `_Mtx_internal_imp_t` on x64: int `_Type`; CRITICAL_SECTION (40 bytes);
/// long `_Thread_id`; int `_Count`; 56 bytes total. The last two words are
/// unused by us, so they carry the marker.
const MTX_STORAGE_SIZE: usize = 0x38;
const MTX_MAGIC_OFFSET: usize = 0x30;
const MTX_MAGIC: u64 = 0x4C41_5250_4D54_5801; // "LARP" "MTX" version 1
const _: () = assert!(MTX_MAGIC_OFFSET + 8 == MTX_STORAGE_SIZE);

type HostMutex = libc::pthread_mutex_t;

unsafe fn mutex_marker(storage: *mut u8) -> *const u64 {
    // SAFETY: the caller's MSVC mutex storage is 0x38 bytes; the marker sits
    // in its final two words.
    unsafe { storage.add(MTX_MAGIC_OFFSET).cast() }
}

unsafe fn mutex_is_ours(storage: *mut u8) -> bool {
    // SAFETY: as above.
    unsafe { *mutex_marker(storage) == MTX_MAGIC }
}

/// `_Mtx_init_in_situ`: initialize a recursive host mutex in the caller's
/// storage (MSVC's CRITICAL_SECTION is recursive).
unsafe extern "win64" fn mtx_init(storage: *mut u8, _kind: c_int) {
    if storage.is_null() {
        return;
    }
    // SAFETY: a zeroed attributes object, then initialized below.
    let mut attributes: libc::pthread_mutexattr_t = unsafe { core::mem::zeroed() };
    // SAFETY: the attributes object is local and the caller's storage is a
    // properly aligned `_Mtx_internal_imp_t`.
    unsafe {
        if libc::pthread_mutexattr_init(&mut attributes) != 0 {
            abort_with("msvcp140: _Mtx_init_in_situ: pthread_mutexattr_init failed");
        }
        libc::pthread_mutexattr_settype(&mut attributes, libc::PTHREAD_MUTEX_RECURSIVE);
        if libc::pthread_mutex_init(storage.cast::<HostMutex>(), &attributes) != 0 {
            abort_with("msvcp140: _Mtx_init_in_situ: pthread_mutex_init failed");
        }
        libc::pthread_mutexattr_destroy(&mut attributes);
        *mutex_marker(storage).cast_mut() = MTX_MAGIC;
    }
}

/// `_Mtx_destroy_in_situ`: release the host mutex in place.
unsafe extern "win64" fn mtx_destroy(storage: *mut u8) {
    if storage.is_null() || !unsafe { mutex_is_ours(storage) } {
        return;
    }
    // SAFETY: the marker says this storage holds our initialized mutex.
    unsafe {
        libc::pthread_mutex_destroy(storage.cast::<HostMutex>());
        *mutex_marker(storage).cast_mut() = 0;
    }
}

/// The host mutex in `storage`, initializing it on first lock when the
/// title's constexpr constructor left the storage zeroed.
unsafe fn host_mutex(storage: *mut u8) -> *mut HostMutex {
    if !unsafe { mutex_is_ours(storage) } {
        // SAFETY: initializing the caller's storage in place.
        unsafe { mtx_init(storage, 0) };
    }
    storage.cast::<HostMutex>()
}

/// `_Mtx_lock`.
unsafe extern "win64" fn mtx_lock(storage: *mut u8) {
    if storage.is_null() {
        abort_with("msvcp140: _Mtx_lock: null mutex");
    }
    // SAFETY: `host_mutex` returns storage holding our initialized mutex.
    unsafe { libc::pthread_mutex_lock(host_mutex(storage)) };
}

/// `_Mtx_unlock`.
unsafe extern "win64" fn mtx_unlock(storage: *mut u8) {
    if storage.is_null() {
        return;
    }
    // SAFETY: as above.
    unsafe { libc::pthread_mutex_unlock(host_mutex(storage)) };
}

// ---------------------------------------------------------------------
// Clocks and randomness.
// ---------------------------------------------------------------------

const TICKS_PER_SECOND: i64 = 10_000_000;

fn monotonic_ticks() -> i64 {
    // SAFETY: `clock_gettime` fills a fresh timespec.
    let mut now: libc::timespec = unsafe { core::mem::zeroed() };
    // SAFETY: as above.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } != 0 {
        return 0;
    }
    now.tv_sec as i64 * TICKS_PER_SECOND + now.tv_nsec as i64 / 100
}

/// `_Query_perf_counter`: a monotonic 100 ns tick count.
unsafe extern "win64" fn query_perf_counter() -> i64 {
    monotonic_ticks()
}

/// `_Query_perf_frequency`: the counter's ticks per second.
unsafe extern "win64" fn query_perf_frequency() -> i64 {
    TICKS_PER_SECOND
}

/// `_Xtime_get_ticks`: `FILETIME` ticks (100 ns since 1601).
unsafe extern "win64" fn xtime_get_ticks() -> i64 {
    const EPOCH_DIFFERENCE: i64 = 116_444_736_000_000_000;
    // SAFETY: `clock_gettime` fills a fresh timespec.
    let mut now: libc::timespec = unsafe { core::mem::zeroed() };
    // SAFETY: as above.
    if unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) } != 0 {
        return EPOCH_DIFFERENCE;
    }
    now.tv_sec as i64 * TICKS_PER_SECOND + now.tv_nsec as i64 / 100 + EPOCH_DIFFERENCE
}

static RANDOM_SEED: AtomicU64 = AtomicU64::new(0x2545_F491_4F6C_DD1D);

/// `std::_Random_device`: one fresh 32-bit value.
unsafe extern "win64" fn random_device() -> u32 {
    let mut bytes = [0u8; 4];
    if crate::sys_vcruntime::urandom(&mut bytes) {
        return u32::from_ne_bytes(bytes);
    }
    let mut state = RANDOM_SEED.load(Ordering::Relaxed);
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    RANDOM_SEED.store(state, Ordering::Relaxed);
    (state >> 16) as u32
}

// ---------------------------------------------------------------------
// Error text.
// ---------------------------------------------------------------------

/// `std::_Syserror_map`: a static message for an errno-style value.
unsafe extern "win64" fn syserror_map(code: c_int) -> *const c_char {
    let message: &CStr = match code {
        0 => c"No error",
        1 => c"Operation not permitted",
        2 => c"No such file or directory",
        9 => c"Bad file descriptor",
        12 => c"Not enough memory",
        13 => c"Permission denied",
        22 => c"Invalid argument",
        28 => c"No space left on device",
        32 => c"Broken pipe",
        34 => c"Result too large",
        _ => c"Unknown error",
    };
    message.as_ptr()
}

/// `std::_Winerror_map`: no `FormatMessage` table is modelled, which the
/// caller reports as "unknown error".
unsafe extern "win64" fn winerror_map(_code: c_int) -> c_int {
    0
}

/// `std::uncaught_exception`.
unsafe extern "win64" fn uncaught_exception() -> bool {
    uncaught_count() > 0
}

// ---------------------------------------------------------------------
// Character traits with no layout dependency.
// ---------------------------------------------------------------------

/// `codecvt_base::always_noconv`: the only instantiation the title imports
/// is `codecvt<char, char, mbstate_t>`, for which this is true.
unsafe extern "win64" fn always_noconv(_this: *const c_void) -> bool {
    true
}

/// `ctype<wchar_t>::widen(char)`: the character itself as a wide unit.
unsafe extern "win64" fn ctype_widen(_this: *const c_void, value: i8) -> u16 {
    value as u8 as u16
}

// ---------------------------------------------------------------------
// Data objects.
// ---------------------------------------------------------------------

static mut LOCALE_ID_COUNT: i32 = 0;
static mut CODECVT_ID: u64 = 0;
static mut CTYPE_W_ID: u64 = 0;

/// A virtual call through one of the stream vtables this build cannot
/// model: report the vtable family and stop. Never returns.
unsafe extern "win64" fn vtable_trap() -> ! {
    abort_with(
        "msvcp140: virtual call through a C++ stream vtable (ios_base/basic_ios) \
         this build does not model",
    )
}

/// Slot 0 of an MSVC vtable is the RTTI locator; the virtual functions
/// follow. Fill the function slots with the trap so a call is diagnosable.
fn fill_vtable(slots: *mut usize) {
    // SAFETY: `slots` points at the 32-slot array owned by this module; the
    // `Once` guards concurrent initialisation.
    unsafe {
        for index in 1..32 {
            *slots.add(index) = vtable_trap as *const () as usize;
        }
    }
}

static mut IOS_BASE_VTABLE: [usize; 32] = [0; 32];
static IOS_BASE_VTABLE_INIT: Once = Once::new();
static mut BASIC_IOS_NARROW_VTABLE: [usize; 32] = [0; 32];
static BASIC_IOS_NARROW_INIT: Once = Once::new();
static mut BASIC_IOS_WIDE_VTABLE: [usize; 32] = [0; 32];
static BASIC_IOS_WIDE_INIT: Once = Once::new();

/// The address of the requested stream vtable, filled on first request.
fn ios_vtable(which: u8) -> usize {
    match which {
        0 => {
            // The `Once` serializes the in-place fill of this module's array.
            BASIC_IOS_NARROW_INIT
                .call_once(|| fill_vtable((&raw mut BASIC_IOS_NARROW_VTABLE).cast::<usize>()));
            (&raw mut BASIC_IOS_NARROW_VTABLE).cast::<usize>() as usize
        }
        1 => {
            BASIC_IOS_WIDE_INIT
                .call_once(|| fill_vtable((&raw mut BASIC_IOS_WIDE_VTABLE).cast::<usize>()));
            (&raw mut BASIC_IOS_WIDE_VTABLE).cast::<usize>() as usize
        }
        _ => {
            IOS_BASE_VTABLE_INIT
                .call_once(|| fill_vtable((&raw mut IOS_BASE_VTABLE).cast::<usize>()));
            (&raw mut IOS_BASE_VTABLE).cast::<usize>() as usize
        }
    }
}

// ---------------------------------------------------------------------
// `std::_X*` throwers: they must not return. Without a modelled exception
// hierarchy the honest action is a named stop.
// ---------------------------------------------------------------------

fn throw_message(name: &str, message: *const c_char) -> ! {
    let detail = if message.is_null() {
        String::new()
    } else {
        // SAFETY: the caller passed a NUL-terminated message.
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    };
    abort_with(&format!(
        "msvcp140: {name}: {detail} (C++ exceptions cannot be constructed or thrown in this build; terminating)"
    ))
}

/// `std::_Xbad_alloc`.
unsafe extern "win64" fn x_bad_alloc() {
    abort_with("msvcp140: std::_Xbad_alloc (bad_alloc cannot be thrown in this build)");
}

/// `std::_Xbad_function_call`.
unsafe extern "win64" fn x_bad_function_call() {
    abort_with(
        "msvcp140: std::_Xbad_function_call (bad_function_call cannot be thrown in this build)",
    );
}

/// `std::_Xbad_cast` (outside the census; kept for forward coverage).
unsafe extern "win64" fn x_bad_cast() {
    abort_with("msvcp140: std::_Xbad_cast (bad_cast cannot be thrown in this build)");
}

/// `std::_Xinvalid_argument`.
unsafe extern "win64" fn x_invalid_argument(message: *const c_char) {
    throw_message("std::_Xinvalid_argument", message)
}

/// `std::_Xlength_error`.
unsafe extern "win64" fn x_length_error(message: *const c_char) {
    throw_message("std::_Xlength_error", message)
}

/// `std::_Xout_of_range`.
unsafe extern "win64" fn x_out_of_range(message: *const c_char) {
    throw_message("std::_Xout_of_range", message)
}

/// `std::_Xruntime_error`.
unsafe extern "win64" fn x_runtime_error(message: *const c_char) {
    throw_message("std::_Xruntime_error", message)
}

/// `std::_Xoverflow_error` (outside the census; kept for forward coverage).
unsafe extern "win64" fn x_overflow_error(message: *const c_char) {
    throw_message("std::_Xoverflow_error", message)
}

/// `std::_Throw_C_error`: a C errno turned into a C++ exception.
unsafe extern "win64" fn throw_c_error(code: c_int) {
    abort_with(&format!(
        "msvcp140: std::_Throw_C_error({code}) (C++ exceptions cannot be thrown in this build; terminating)"
    ));
}

/// `std::_Throw_Cpp_error` (outside the census; kept for forward coverage).
unsafe extern "win64" fn throw_cpp_error(code: c_int) {
    abort_with(&format!(
        "msvcp140: std::_Throw_Cpp_error({code}) (C++ exceptions cannot be thrown in this build; terminating)"
    ));
}

// ---------------------------------------------------------------------
// The trap surface: one function per unimplemented export.
// ---------------------------------------------------------------------

/// Defines one never-returning trap per `symbol`, and the lookup that maps
/// the mangled name to it. The symbol text lives in each function's body so
/// the log (and the binary) name exactly which import was reached.
macro_rules! traps {
    ($($ident:ident => $symbol:literal,)*) => {
        $(
            #[doc = concat!("Trap for the unimplemented msvcp140 export `", $symbol, "`.")]
            unsafe extern "win64" fn $ident() -> ! {
                abort_with(concat!(
                    "msvcp140: unsupported C++ export `",
                    $symbol,
                    "` was called; this build does not model the MSVC C++ object layout for it, stopping"
                ))
            }
        )*

        fn trap_export(name: &str) -> Option<usize> {
            match name {
                $($symbol => Some($ident as *const () as usize),)*
                _ => None,
            }
        }
    };
}

traps! {
    trap_000 => "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    trap_001 => "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z",
    trap_002 => "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z",
    trap_003 => "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    trap_004 => "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z",
    trap_005 => "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ",
    trap_006 => "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ",
    trap_007 => "??0ios_base@std@@IEAA@XZ",
    trap_008 => "??0_Locinfo@std@@QEAA@HPEBD@Z",
    trap_009 => "??0_Lockit@std@@QEAA@H@Z",
    trap_010 => "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    trap_011 => "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    trap_012 => "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    trap_013 => "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    trap_014 => "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    trap_015 => "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    trap_016 => "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ",
    trap_017 => "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ",
    trap_018 => "??1ios_base@std@@UEAA@XZ",
    trap_019 => "??1_Locinfo@std@@QEAA@XZ",
    trap_020 => "??1_Lockit@std@@QEAA@XZ",
    trap_021 => "??4?$_Yarn@D@std@@QEAAAEAV01@PEBD@Z",
    trap_022 => "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z",
    trap_023 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z",
    trap_024 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z",
    trap_025 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z",
    trap_026 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z",
    trap_027 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z",
    trap_028 => "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z",
    trap_029 => "??Bid@locale@std@@QEAA_KXZ",
    trap_030 => "?classic@locale@std@@SAAEBV12@XZ",
    trap_031 => "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    trap_032 => "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ",
    trap_033 => "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ",
    trap_034 => "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    trap_035 => "?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z",
    trap_036 => "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ",
    trap_037 => "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ",
    trap_038 => "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ",
    trap_039 => "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
    trap_040 => "?good@ios_base@std@@QEBA_NXZ",
    trap_041 => "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z",
    trap_042 => "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z",
    trap_043 => "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z",
    trap_044 => "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    trap_045 => "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z",
    trap_046 => "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ",
    trap_047 => "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z",
    trap_048 => "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z",
    trap_049 => "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z",
    trap_050 => "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    trap_051 => "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ",
    trap_052 => "?_Makeloc@_Locimp@locale@std@@CAPEAV123@AEBV_Locinfo@3@HPEAV123@PEBV23@@Z",
    trap_053 => "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@_N@Z",
    trap_054 => "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ",
    trap_055 => "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ",
    trap_056 => "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z",
    trap_057 => "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ",
    trap_058 => "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ",
    trap_059 => "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z",
    trap_060 => "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ",
    trap_061 => "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z",
    trap_062 => "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z",
    trap_063 => "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z",
    trap_064 => "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z",
    trap_065 => "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z",
    trap_066 => "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z",
    trap_067 => "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ",
    trap_068 => "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ",
    trap_069 => "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z",
    trap_070 => "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z",
    trap_071 => "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    trap_072 => "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ",
    trap_073 => "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    trap_074 => "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ",
    trap_075 => "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ",
    trap_076 => "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ",
    trap_077 => "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ",
    trap_078 => "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ",
    trap_079 => "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z",
    trap_080 => "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z",
    trap_081 => "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z",
    trap_082 => "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z",
    trap_083 => "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z",
    trap_084 => "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z",

}

// ---------------------------------------------------------------------
// Export table.
// ---------------------------------------------------------------------

/// The address of the msvcp140 export `name`, if this module answers it.
pub(crate) fn export(name: &str) -> Option<usize> {
    let address = match name {
        // --- implemented -------------------------------------------------
        // Mutexes: the caller's storage holds one pointer to a host mutex.
        "_Mtx_init_in_situ" => mtx_init as *const () as usize,
        "_Mtx_destroy_in_situ" => mtx_destroy as *const () as usize,
        "_Mtx_lock" => mtx_lock as *const () as usize,
        "_Mtx_unlock" => mtx_unlock as *const () as usize,

        // Clocks and randomness.
        "_Query_perf_counter" => query_perf_counter as *const () as usize,
        "_Query_perf_frequency" => query_perf_frequency as *const () as usize,
        "_Xtime_get_ticks" => xtime_get_ticks as *const () as usize,
        "?_Random_device@std@@YAIXZ" => random_device as *const () as usize,

        // Error text and C++ throw state.
        "?_Syserror_map@std@@YAPEBDH@Z" => syserror_map as *const () as usize,
        "?_Winerror_map@std@@YAHH@Z" => winerror_map as *const () as usize,
        "?uncaught_exception@std@@YA_NXZ" => uncaught_exception as *const () as usize,

        // Character traits with no layout dependency.
        "?always_noconv@codecvt_base@std@@QEBA_NXZ" => always_noconv as *const () as usize,
        "?widen@?$ctype@_W@std@@QEBA_WD@Z" => ctype_widen as *const () as usize,

        // Data objects: locale ids and the stream vtables (trap slots).
        "?_Id_cnt@id@locale@std@@0HA" => &raw mut LOCALE_ID_COUNT as usize,
        "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A" => &raw mut CODECVT_ID as usize,
        "?id@?$ctype@_W@std@@2V0locale@2@A" => &raw mut CTYPE_W_ID as usize,
        "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@" => ios_vtable(0),
        "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@" => ios_vtable(1),
        "??_7ios_base@std@@6B@" => ios_vtable(2),

        // --- throwers: they must not return ------------------------------
        "?_Xbad_alloc@std@@YAXXZ" => x_bad_alloc as *const () as usize,
        "?_Xbad_function_call@std@@YAXXZ" => x_bad_function_call as *const () as usize,
        "?_Xinvalid_argument@std@@YAXPEBD@Z" => x_invalid_argument as *const () as usize,
        "?_Xlength_error@std@@YAXPEBD@Z" => x_length_error as *const () as usize,
        "?_Xout_of_range@std@@YAXPEBD@Z" => x_out_of_range as *const () as usize,
        "?_Xruntime_error@std@@YAXPEBD@Z" => x_runtime_error as *const () as usize,
        "?_Throw_C_error@std@@YAXH@Z" => throw_c_error as *const () as usize,

        // Throwers outside the census, for forward coverage.
        "?_Xoverflow_error@std@@YAXPEBD@Z" => x_overflow_error as *const () as usize,
        "?_Xbad_cast@std@@YAXXZ" => x_bad_cast as *const () as usize,
        "?_Throw_Cpp_error@std@@YAXH@Z" => throw_cpp_error as *const () as usize,

        _ => return trap_export(name),
    };
    Some(address)
}
