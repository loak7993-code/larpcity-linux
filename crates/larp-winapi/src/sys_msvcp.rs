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
// basic_streambuf accessors.
//
// MSVC's `basic_streambuf<_Elem, _Traits>` (x64, `_CRT_PACKING` 8) is
// derived from nothing but its own vftable and stores *pointers to* the
// buffer pointers, so a derived class can share them with arrays of its
// own. The layout (stl/inc/streambuf, private members in declaration
// order):
//
//   0x00 vftable
//   0x08 _Gfirst   _Elem*   beginning of the read buffer
//   0x10 _Pfirst   _Elem*   beginning of the write buffer
//   0x18 _IGfirst  _Elem**  pointer to _Gfirst
//   0x20 _IPfirst  _Elem**  pointer to _Pfirst
//   0x28 _Gnext    _Elem*   current position in the read buffer
//   0x30 _Pnext    _Elem*   current position in the write buffer
//   0x38 _IGnext   _Elem**  pointer to _Gnext
//   0x40 _IPnext   _Elem**  pointer to _Pnext
//   0x48 _Gcount   int      length of the read buffer
//   0x4c _Pcount   int      length of the write buffer
//   0x50 _IGcount  int*     pointer to _Gcount
//   0x58 _IPcount  int*     pointer to _Pcount
//   0x60 _Plocale  locale*  imbued locale
//
// `_Init` points each indirect member at its inline slot. An object whose
// indirect member is null was not initialized by the STL (a zeroed static,
// say); the inline slot is then used directly, so the accessors still name
// the same storage instead of dereferencing null.

const SB_GFIRST: usize = 0x08;
const SB_PFIRST: usize = 0x10;
const SB_IGFIRST: usize = 0x18;
const SB_IPFIRST: usize = 0x20;
const SB_GNEXT: usize = 0x28;
const SB_PNEXT: usize = 0x30;
const SB_IGNEXT: usize = 0x38;
const SB_IPNEXT: usize = 0x40;
const SB_GCOUNT: usize = 0x48;
const SB_PCOUNT: usize = 0x4c;
const SB_IGCOUNT: usize = 0x50;
const SB_IPCOUNT: usize = 0x58;

/// The indirect member at `pointer_at`, or the inline slot at `slot_at`
/// when the object never ran `_Init`.
unsafe fn sb_pointer(this: *mut u8, pointer_at: usize, slot_at: usize) -> *mut *mut c_char {
    // SAFETY: the caller passes a streambuf of the layout above.
    let indirect = unsafe { *(this.add(pointer_at) as *const *mut *mut c_char) };
    if indirect.is_null() {
        // SAFETY: the inline slot is storage of the same type.
        unsafe { this.add(slot_at) as *mut *mut c_char }
    } else {
        indirect
    }
}

/// The count member behind an indirect one (same fallback).
unsafe fn sb_count(this: *mut u8, pointer_at: usize, slot_at: usize) -> *mut i32 {
    // SAFETY: as above.
    let indirect = unsafe { *(this.add(pointer_at) as *const *mut i32) };
    if indirect.is_null() {
        // SAFETY: as above.
        unsafe { this.add(slot_at) as *mut i32 }
    } else {
        indirect
    }
}

unsafe extern "win64" fn sb_eback(this: *const u8) -> *mut c_char {
    // SAFETY: a streambuf of the layout above.
    unsafe { *sb_pointer(this.cast_mut(), SB_IGFIRST, SB_GFIRST) }
}

unsafe extern "win64" fn sb_gptr(this: *const u8) -> *mut c_char {
    // SAFETY: as above.
    unsafe { *sb_pointer(this.cast_mut(), SB_IGNEXT, SB_GNEXT) }
}

unsafe extern "win64" fn sb_pptr(this: *const u8) -> *mut c_char {
    // SAFETY: as above.
    unsafe { *sb_pointer(this.cast_mut(), SB_IPNEXT, SB_PNEXT) }
}

unsafe extern "win64" fn sb_egptr(this: *const u8) -> *mut c_char {
    let this = this.cast_mut();
    // SAFETY: as above.
    unsafe {
        let next = *sb_pointer(this, SB_IGNEXT, SB_GNEXT);
        let count = *sb_count(this, SB_IGCOUNT, SB_GCOUNT);
        next.offset(count as isize)
    }
}

unsafe extern "win64" fn sb_epptr(this: *const u8) -> *mut c_char {
    let this = this.cast_mut();
    // SAFETY: as above.
    unsafe {
        let next = *sb_pointer(this, SB_IPNEXT, SB_PNEXT);
        let count = *sb_count(this, SB_IPCOUNT, SB_PCOUNT);
        next.offset(count as isize)
    }
}

unsafe extern "win64" fn sb_gbump(this: *mut u8, offset: c_int) {
    // SAFETY: a streambuf of the layout above.
    unsafe {
        let count = sb_count(this, SB_IGCOUNT, SB_GCOUNT);
        *count -= offset;
        let next = sb_pointer(this, SB_IGNEXT, SB_GNEXT);
        *next = (*next).offset(offset as isize);
    }
}

unsafe extern "win64" fn sb_setg(
    this: *mut u8,
    first: *mut c_char,
    next: *mut c_char,
    last: *mut c_char,
) {
    // SAFETY: a streambuf of the layout above.
    unsafe {
        *sb_pointer(this, SB_IGFIRST, SB_GFIRST) = first;
        *sb_pointer(this, SB_IGNEXT, SB_GNEXT) = next;
        *sb_count(this, SB_IGCOUNT, SB_GCOUNT) = (last as isize - next as isize) as c_int;
    }
}

unsafe extern "win64" fn sb_setp_two(this: *mut u8, first: *mut c_char, last: *mut c_char) {
    // SAFETY: as above.
    unsafe {
        *sb_pointer(this, SB_IPFIRST, SB_PFIRST) = first;
        *sb_pointer(this, SB_IPNEXT, SB_PNEXT) = first;
        *sb_count(this, SB_IPCOUNT, SB_PCOUNT) = (last as isize - first as isize) as c_int;
    }
}

unsafe extern "win64" fn sb_setp_three(
    this: *mut u8,
    first: *mut c_char,
    next: *mut c_char,
    last: *mut c_char,
) {
    // SAFETY: as above.
    unsafe {
        *sb_pointer(this, SB_IPFIRST, SB_PFIRST) = first;
        *sb_pointer(this, SB_IPNEXT, SB_PNEXT) = next;
        *sb_count(this, SB_IPCOUNT, SB_PCOUNT) = (last as isize - next as isize) as c_int;
    }
}

unsafe extern "win64" fn sb_pbase(this: *const u8) -> *mut c_char {
    // SAFETY: as above.
    unsafe { *sb_pointer(this.cast_mut(), SB_IPFIRST, SB_PFIRST) }
}

unsafe extern "win64" fn sb_pbump(this: *mut u8, offset: c_int) {
    // SAFETY: as above.
    unsafe {
        let count = sb_count(this, SB_IPCOUNT, SB_PCOUNT);
        *count -= offset;
        let next = sb_pointer(this, SB_IPNEXT, SB_PNEXT);
        *next = (*next).offset(offset as isize);
    }
}

// ---------------------------------------------------------------------
// ios_base and _Locinfo.
// ---------------------------------------------------------------------

/// `_Mystate` in `ios_base` (x64): vftable, `_Stdstr` (size_t), then the
/// state word. Bad and fail bits are `0x1` and `0x4`.
const IOSBASE_STATE_AT: usize = 0x10;

unsafe extern "win64" fn ios_base_fail(this: *const u8) -> bool {
    // SAFETY: an ios_base of the layout above.
    unsafe { (*(this.add(IOSBASE_STATE_AT) as *const u32) & 0x5) != 0 }
}

/// `_Cvtvec` (MSVC x64): page, max bytes per character, "is the C locale",
/// and a 256-bit lead-byte table.
#[repr(C)]
struct Cvtvec {
    page: u32,
    mbcurmax: u32,
    isclocale: c_int,
    isleadbyte: [u8; 32],
}

/// `_Locinfo::_Getcvt`: the classic "C" locale's conversion state (code
/// page 0, one byte per character, the C locale, no lead bytes). Returned
/// in the caller's `_Cvtvec` (44 bytes, so by hidden pointer on x64).
unsafe extern "win64" fn locinfo_getcvt(out: *mut Cvtvec, _this: *const u8) -> *mut Cvtvec {
    if out.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: the caller's `_Cvtvec`.
    unsafe {
        out.write(Cvtvec {
            page: 0,
            mbcurmax: 1,
            isclocale: 1,
            isleadbyte: [0; 32],
        })
    };
    out
}

fn wide_table(text: &str) -> *const u16 {
    // The tables are built once and live for the process.
    let units: Vec<u16> = text.encode_utf16().chain([0]).collect();
    Box::leak(units.into_boxed_slice()).as_ptr()
}

/// `_Locinfo::_W_Getdays`: the classic wide day names, as the C locale's
/// `_W_Getdays` table has them (`:Sun:Sunday:...`).
unsafe extern "win64" fn locinfo_w_days(_this: *const u8) -> *const u16 {
    use std::sync::OnceLock;
    static DAYS: OnceLock<usize> = OnceLock::new();
    *DAYS.get_or_init(|| {
        wide_table(":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday")
            as usize
    }) as *const u16
}

/// `_Locinfo::_W_Getmonths`: the classic wide month names, likewise.
unsafe extern "win64" fn locinfo_w_months(_this: *const u8) -> *const u16 {
    use std::sync::OnceLock;
    static MONTHS: OnceLock<usize> = OnceLock::new();
    *MONTHS.get_or_init(|| {
        wide_table(
            ":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December",
        ) as usize
    }) as *const u16
}

/// `void _Thrd_yield(void)`.
unsafe extern "win64" fn thrd_yield() {
    std::thread::yield_now();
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

/// Whether the bring-up switch is on: MSVC's iostream objects are
/// constructed and used, but their full layout and formatting are not
/// modelled. The constructors leave the object alone, `init`/`clear`/
/// `setstate` touch only the documented `_Mystrbuf`/`_Mystate` slots, and
/// the insertion/extraction operators return the stream, so a title that
/// only logs through them continues (`LARP_APPROX_IOSTREAM=1`).
fn approx_iostream() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_APPROX_IOSTREAM").is_some_and(|v| v != "0"))
}

/// A constructor: the object is left as the caller made it, and `this` is
/// returned in RAX as a destructor/constructor body may.
unsafe extern "win64" fn ios_constructor(this: *mut u8) -> *mut u8 {
    this
}

unsafe extern "win64" fn ios_destructor(_this: *mut u8) {}

/// `basic_ios::init(buf, narrow)`: the one field the documented layout can
/// place is `_Mystrbuf`, after `ios_base`'s vftable, `_Stdstr`, `_Mystate`,
/// `_Except` and `_Ploc`.
unsafe extern "win64" fn ios_init(this: *mut u8, buffer: *mut u8, _narrow: u8) {
    if !this.is_null() {
        // SAFETY: an ios_base/basic_ios of the documented x64 layout.
        unsafe { *(this.add(0x20) as *mut *mut u8) = buffer };
    }
}

unsafe extern "win64" fn ios_clear(this: *mut u8, state: u32, _throw: u8) {
    if !this.is_null() {
        // SAFETY: `_Mystate` at 0x10 in `ios_base`.
        unsafe { *(this.add(0x10) as *mut u32) = state };
    }
}

unsafe extern "win64" fn ios_setstate(this: *mut u8, state: u32, _throw: u8) {
    if !this.is_null() {
        // SAFETY: `_Mystate` at 0x10 in `ios_base`.
        unsafe {
            let at = this.add(0x10) as *mut u32;
            *at |= state;
        }
    }
}

unsafe extern "win64" fn ios_good(_this: *const u8) -> u8 {
    1
}

/// `operator<<`, `operator>>` and `flush` return the stream they were given.
unsafe extern "win64" fn stream_operator(this: *mut u8) -> *mut u8 {
    this
}

fn approx_iostream_export(name: &str) -> Option<usize> {
    if !approx_iostream() {
        return None;
    }
    let address = match name {
        n if n.starts_with("??0?$basic_ios@")
            || n.starts_with("??0?$basic_iostream@")
            || n.starts_with("??0?$basic_istream@")
            || n.starts_with("??0?$basic_ostream@")
            || n.starts_with("??0ios_base@") =>
        {
            ios_constructor as *const () as usize
        }
        n if n.starts_with("??0?$basic_streambuf@") => ios_constructor as *const () as usize,
        n if n.starts_with("??1?$basic_ios@")
            || n.starts_with("??1?$basic_iostream@")
            || n.starts_with("??1?$basic_istream@")
            || n.starts_with("??1?$basic_ostream@")
            || n.starts_with("??1ios_base@")
            || n.starts_with("??1?$basic_streambuf@") =>
        {
            ios_destructor as *const () as usize
        }
        n if n.starts_with("?_Init@?$basic_streambuf@") => ios_destructor as *const () as usize,
        n if n.starts_with("?init@?$basic_ios@") => ios_init as *const () as usize,
        n if n.starts_with("?clear@?$basic_ios@") => ios_clear as *const () as usize,
        n if n.starts_with("?setstate@?$basic_ios@") => ios_setstate as *const () as usize,
        n if n.starts_with("?good@ios_base@") => ios_good as *const () as usize,
        n if n.starts_with("??6?$basic_ostream@")
            || n.starts_with("??5?$basic_istream@")
            || n.starts_with("?flush@?$basic_ostream@") =>
        {
            stream_operator as *const () as usize
        }
        _ => return None,
    };
    Some(address)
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
    if let Some(address) = approx_iostream_export(name) {
        return Some(address);
    }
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

        // basic_streambuf<char> accessors (the x64 layout documented above).
        "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_eback as *const () as usize,
        "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_gptr as *const () as usize,
        "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_pptr as *const () as usize,
        "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_egptr as *const () as usize,
        "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_epptr as *const () as usize,
        "?pbase@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => sb_pbase as *const () as usize,
        "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z" => sb_gbump as *const () as usize,
        "?pbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z" => sb_pbump as *const () as usize,
        "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => sb_setg as *const () as usize,
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z" => sb_setp_two as *const () as usize,
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => sb_setp_three as *const () as usize,

        // ios_base and _Locinfo.
        "?fail@ios_base@std@@QEBA_NXZ" => ios_base_fail as *const () as usize,
        "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ" => locinfo_getcvt as *const () as usize,
        "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ" => locinfo_w_days as *const () as usize,
        "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ" => locinfo_w_months as *const () as usize,
        "_Thrd_yield" => thrd_yield as *const () as usize,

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
