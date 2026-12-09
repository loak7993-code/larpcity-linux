//! SEH on Linux: a synthetic PE's `.pdata` unwinds a faulting frame, a
//! vectored handler resumes past the fault, and an unhandled fault reaches
//! the unhandled filter.
//!
//! The image (built here, no game data) has two functions with
//! `RUNTIME_FUNCTION`/`UNWIND_INFO`:
//!
//! * `faulty`: `push rbp; mov rbp, rsp; sub rsp, 0x20; mov byte [rcx], 1`
//!   (the fault), then the epilogue - its unwind codes are `ALLOC_SMALL`
//!   and `SET_FPREG`, chained to a shared `UNWIND_INFO` with `PUSH_NONVOL`;
//! * `divide`: `mov eax, 10; xor edx, edx; xor ecx, ecx; div ecx` (the
//!   fault), `ret` - no prologue, no unwind codes.
//!
//! Each is called from a caller function in the same image, so the unwound
//! caller RIP is a known RVA.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use common::{directory, headers, put, put16, put32, put64, section, section_header};
use larp_pe::ImageInfo;
use larp_win64::seh::{
    self, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_INT_DIVIDE_BY_ZERO, ExceptionPointers,
};
use larp_win64::{map_image, unmap};

const IMAGE_BASE: u64 = 0x3_0000_0000;
const SIZE_OF_IMAGE: u32 = 0x5000;
const SIZE_OF_HEADERS: u32 = 0x400;

const TEXT_RVA: u32 = 0x1000;
const TEXT_FILE: usize = 0x400;
const RDATA_RVA: u32 = 0x2000;
const RDATA_FILE: usize = 0x800;
const DATA_RVA: u32 = 0x3000;
const DATA_FILE: usize = 0xA00;
const RELOC_RVA: u32 = 0x4000;
const RELOC_FILE: usize = 0xC00;

const FAULTY_RVA: u32 = TEXT_RVA;
/// `mov byte ptr [rcx], 1` is 8 bytes into `faulty` and 3 bytes long.
const FAULT_OFFSET: u32 = 8;
const FAULT_LENGTH: u32 = 3;
const FAULTY_END_RVA: u32 = TEXT_RVA + 0x10;

const CALLER_RVA: u32 = 0x1040;
/// The address the `call faulty` pushes: the instruction after it.
const CALLER_RETURN: u32 = CALLER_RVA + 9;

const DIVIDE_RVA: u32 = 0x1080;
/// `div ecx` is 9 bytes into `divide` and 2 bytes long.
const DIVIDE_OFFSET: u32 = 9;
const DIVIDE_LENGTH: u32 = 2;
const DIVIDE_END_RVA: u32 = DIVIDE_RVA + 0xB;

const DIVIDE_CALLER_RVA: u32 = 0x10A0;

const PDATA_RVA: u32 = RDATA_RVA;
const UNWIND_FAULTY_RVA: u32 = RDATA_RVA + 0x100;
/// The `UNWIND_INFO` chained from `faulty`'s: the `push rbp` part of the
/// prologue, which it shares with the function it names.
const UNWIND_CHAIN_RVA: u32 = RDATA_RVA + 0x120;
const UNWIND_DIVIDE_RVA: u32 = RDATA_RVA + 0x140;

fn synthetic_seh_pe() -> Vec<u8> {
    let mut bytes = vec![0u8; 0xE00];
    headers(
        &mut bytes,
        4,
        FAULTY_RVA,
        IMAGE_BASE,
        SIZE_OF_IMAGE,
        SIZE_OF_HEADERS,
    );
    directory(&mut bytes, 3, PDATA_RVA, 24); // exception (.pdata)
    directory(&mut bytes, 5, RELOC_RVA, 0x10); // base relocations

    let sh = section_header(0);
    section(
        &mut bytes,
        sh,
        b".text",
        0x400,
        TEXT_RVA,
        0x400,
        0x400,
        0x6000_0020,
    );
    section(
        &mut bytes,
        sh + 40,
        b".rdata",
        0x400,
        RDATA_RVA,
        0x200,
        0x800,
        0x4000_0040,
    );
    section(
        &mut bytes,
        sh + 80,
        b".data",
        0x200,
        DATA_RVA,
        0x200,
        0xA00,
        0xC000_0040,
    );
    section(
        &mut bytes,
        sh + 120,
        b".reloc",
        0x200,
        RELOC_RVA,
        0x200,
        0xC00,
        0x4200_0040,
    );

    let text = |rva: u32| TEXT_FILE + (rva - TEXT_RVA) as usize;

    // faulty: push rbp; mov rbp, rsp; sub rsp, 0x20; mov byte [rcx], 1;
    //         add rsp, 0x20; pop rbp; ret.
    let faulty = text(FAULTY_RVA);
    put(
        &mut bytes,
        faulty,
        &[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20],
    );
    put(&mut bytes, faulty + 8, &[0xC6, 0x01, 0x01]);
    put(
        &mut bytes,
        faulty + 11,
        &[0x48, 0x83, 0xC4, 0x20, 0x5D, 0xC3],
    );

    // caller: sub rsp, 0x28; call faulty; add rsp, 0x28; ret.
    let caller = text(CALLER_RVA);
    put(&mut bytes, caller, &[0x48, 0x83, 0xEC, 0x28]);
    put(&mut bytes, caller + 4, &[0xE8]);
    put32(
        &mut bytes,
        caller + 5,
        (FAULTY_RVA as i64 - i64::from(CALLER_RVA + 9)) as u32,
    );
    put(&mut bytes, caller + 9, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);

    // divide: mov eax, 10; xor edx, edx; xor ecx, ecx; div ecx; ret.
    let divide = text(DIVIDE_RVA);
    put(&mut bytes, divide, &[0xB8, 0x0A, 0, 0, 0]);
    put(&mut bytes, divide + 5, &[0x31, 0xD2]);
    put(&mut bytes, divide + 7, &[0x31, 0xC9]);
    put(&mut bytes, divide + 9, &[0xF7, 0xF1]);
    put(&mut bytes, divide + 11, &[0xC3]);

    // divide caller: sub rsp, 0x28; call divide; add rsp, 0x28; ret.
    let divide_caller = text(DIVIDE_CALLER_RVA);
    put(&mut bytes, divide_caller, &[0x48, 0x83, 0xEC, 0x28]);
    put(&mut bytes, divide_caller + 4, &[0xE8]);
    put32(
        &mut bytes,
        divide_caller + 5,
        (DIVIDE_RVA as i64 - i64::from(DIVIDE_CALLER_RVA + 9)) as u32,
    );
    put(
        &mut bytes,
        divide_caller + 9,
        &[0x48, 0x83, 0xC4, 0x28, 0xC3],
    );

    // .pdata: two RUNTIME_FUNCTIONs, sorted by BeginAddress.
    let pdata = RDATA_FILE;
    put32(&mut bytes, pdata, FAULTY_RVA);
    put32(&mut bytes, pdata + 4, FAULTY_END_RVA);
    put32(&mut bytes, pdata + 8, UNWIND_FAULTY_RVA);
    put32(&mut bytes, pdata + 12, DIVIDE_RVA);
    put32(&mut bytes, pdata + 16, DIVIDE_END_RVA);
    put32(&mut bytes, pdata + 20, UNWIND_DIVIDE_RVA);

    // UNWIND_INFO of faulty: version 1 with CHAININFO, 2 codes, frame
    // register RBP offset 0. Codes are the last prologue operations in
    // reverse: alloc 0x20, set fpreg; the `push rbp` is the chained info's.
    let unwind = RDATA_FILE + (UNWIND_FAULTY_RVA - RDATA_RVA) as usize;
    put(&mut bytes, unwind, &[0x21, 0x08, 0x02, 0x05]);
    put(&mut bytes, unwind + 4, &[0x08, 0x32, 0x04, 0x03]);
    // The chained RUNTIME_FUNCTION follows the (absent) handler field.
    put32(&mut bytes, unwind + 8, FAULTY_RVA);
    put32(&mut bytes, unwind + 12, FAULTY_END_RVA);
    put32(&mut bytes, unwind + 16, UNWIND_CHAIN_RVA);
    // The chained UNWIND_INFO: one code, push rbp.
    let chain = RDATA_FILE + (UNWIND_CHAIN_RVA - RDATA_RVA) as usize;
    put(&mut bytes, chain, &[0x01, 0x01, 0x01, 0x00]);
    put(&mut bytes, chain + 4, &[0x01, 0x50]);
    // UNWIND_INFO of divide: no prologue, no codes.
    let unwind = RDATA_FILE + (UNWIND_DIVIDE_RVA - RDATA_RVA) as usize;
    put(&mut bytes, unwind, &[0x01, 0x00, 0x00, 0x00]);

    // .data: one pointer for a DIR64 relocation (so the image can rebase).
    put64(&mut bytes, DATA_FILE, IMAGE_BASE + 0x1000);

    // .reloc: one DIR64 for it.
    put32(&mut bytes, RELOC_FILE, DATA_RVA);
    put32(&mut bytes, RELOC_FILE + 4, 12);
    put16(&mut bytes, RELOC_FILE + 8, 0xA000);
    put16(&mut bytes, RELOC_FILE + 10, 0x0000);
    bytes
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

static FAULT_RIP: AtomicUsize = AtomicUsize::new(0);
static CALLER_RIP: AtomicUsize = AtomicUsize::new(0);
static EXCEPTION_CODE: AtomicU32 = AtomicU32::new(0);
static EXCEPTION_ADDRESS: AtomicUsize = AtomicUsize::new(0);
static RESUMED: AtomicBool = AtomicBool::new(false);

/// A handler for the memory fault: records the faulting context, checks the
/// unwound caller, and resumes after the 3-byte faulting instruction.
unsafe extern "win64" fn resume_handler(pointers: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher passes the live exception and context.
    let pointers = unsafe { &mut *pointers };
    // SAFETY: as above.
    let context = unsafe { &mut *pointers.context_record };
    let record = unsafe { &*pointers.exception_record };
    if FAULT_RIP.load(Ordering::SeqCst) != 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    FAULT_RIP.store(context.rip as usize, Ordering::SeqCst);
    EXCEPTION_CODE.store(record.exception_code, Ordering::SeqCst);
    EXCEPTION_ADDRESS.store(record.exception_information[1] as usize, Ordering::SeqCst);
    let caller = match seh::caller_context(context) {
        Ok(caller) => caller,
        Err(error) => {
            eprintln!("unwind error: {error}");
            return EXCEPTION_CONTINUE_SEARCH;
        }
    };
    CALLER_RIP.store(caller.rip as usize, Ordering::SeqCst);
    context.rip += u64::from(FAULT_LENGTH);
    EXCEPTION_CONTINUE_EXECUTION
}

static DIVIDE_RIP: AtomicUsize = AtomicUsize::new(0);
static DIVIDE_CODE: AtomicU32 = AtomicU32::new(0);

unsafe extern "win64" fn divide_handler(pointers: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher passes the live exception and context.
    let pointers = unsafe { &mut *pointers };
    // SAFETY: as above.
    let context = unsafe { &mut *pointers.context_record };
    let record = unsafe { &*pointers.exception_record };
    if DIVIDE_RIP.load(Ordering::SeqCst) != 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    DIVIDE_RIP.store(context.rip as usize, Ordering::SeqCst);
    DIVIDE_CODE.store(record.exception_code, Ordering::SeqCst);
    context.rip += u64::from(DIVIDE_LENGTH);
    EXCEPTION_CONTINUE_EXECUTION
}

static FILTER_CALLED: AtomicBool = AtomicBool::new(false);
static FILTER_CODE: AtomicU32 = AtomicU32::new(0);
static FILTER_ADDRESS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "win64" fn filter(pointers: *mut ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher passes the live exception and context.
    let pointers = unsafe { &mut *pointers };
    let record = unsafe { &*pointers.exception_record };
    let context = unsafe { &mut *pointers.context_record };
    FILTER_CALLED.store(true, Ordering::SeqCst);
    FILTER_CODE.store(record.exception_code, Ordering::SeqCst);
    FILTER_ADDRESS.store(record.exception_information[1] as usize, Ordering::SeqCst);
    // Resume past the faulting instruction.
    context.rip += u64::from(FAULT_LENGTH);
    EXCEPTION_CONTINUE_EXECUTION
}

fn fault_page() -> *mut u8 {
    // SAFETY: a fresh inaccessible page, checked before use.
    let page = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(page, libc::MAP_FAILED);
    page.cast()
}

fn release_page(page: *mut u8) {
    // SAFETY: the page made by `fault_page`, unmapped once.
    unsafe { libc::munmap(page.cast(), 4096) };
}

fn caller(base: usize, rva: u32) -> unsafe extern "win64" fn(*mut u8) {
    // SAFETY: the test's own machine code at `rva` follows the Win64 ABI and
    // returns to the Rust caller.
    unsafe { std::mem::transmute(base + rva as usize) }
}

#[test]
fn a_handler_resumes_past_the_fault_and_the_caller_rip_unwinds() {
    let _serial = serial();
    let bytes = synthetic_seh_pe();
    let info = ImageInfo::parse(&bytes).expect("parse");
    let image = map_image(&bytes, "seh-test.dll").expect("map");
    let base = image.base();
    FAULT_RIP.store(0, Ordering::SeqCst);
    CALLER_RIP.store(0, Ordering::SeqCst);
    RESUMED.store(false, Ordering::SeqCst);
    assert!(seh::register_image(base, &info));
    let alt = seh::install_for_thread().expect("alt stack");
    let token = seh::add_vectored_exception_handler(true, resume_handler).expect("handler");

    let page = fault_page();
    let call = caller(base, CALLER_RVA);
    // SAFETY: the image is mapped and registered; the page is inaccessible,
    // which the handler recovers from.
    unsafe { call(page) };
    RESUMED.store(true, Ordering::SeqCst);

    assert!(
        RESUMED.load(Ordering::SeqCst),
        "the faulting function must return"
    );
    assert_eq!(
        FAULT_RIP.load(Ordering::SeqCst),
        base + (FAULTY_RVA + FAULT_OFFSET) as usize,
        "the CONTEXT's RIP is the faulting instruction"
    );
    assert_eq!(
        CALLER_RIP.load(Ordering::SeqCst),
        base + CALLER_RETURN as usize,
        "one unwound frame gives the caller's return address"
    );
    assert_eq!(
        EXCEPTION_CODE.load(Ordering::SeqCst),
        EXCEPTION_ACCESS_VIOLATION
    );
    assert_eq!(EXCEPTION_ADDRESS.load(Ordering::SeqCst), page as usize);

    assert!(seh::remove_vectored_exception_handler(token));
    drop(alt);
    release_page(page);
    assert!(seh::unregister_image(base));
    // SAFETY: no thread runs the image's code.
    unsafe { assert!(unmap(base)) };
}

#[test]
fn an_unhandled_fault_reaches_the_unhandled_filter() {
    let _serial = serial();
    let bytes = synthetic_seh_pe();
    let info = ImageInfo::parse(&bytes).expect("parse");
    let image = map_image(&bytes, "seh-filter-test.dll").expect("map");
    let base = image.base();
    assert!(seh::register_image(base, &info));
    let alt = seh::install_for_thread().expect("alt stack");
    FILTER_CALLED.store(false, Ordering::SeqCst);
    FILTER_CODE.store(0, Ordering::SeqCst);
    FILTER_ADDRESS.store(0, Ordering::SeqCst);
    let previous = seh::set_unhandled_exception_filter(filter);

    let page = fault_page();
    let call = caller(base, CALLER_RVA);
    // SAFETY: as in the handler test; the filter recovers.
    unsafe { call(page) };

    assert!(
        FILTER_CALLED.load(Ordering::SeqCst),
        "no handler, so the filter runs"
    );
    assert_eq!(
        FILTER_CODE.load(Ordering::SeqCst),
        EXCEPTION_ACCESS_VIOLATION
    );
    assert_eq!(FILTER_ADDRESS.load(Ordering::SeqCst), page as usize);
    match previous {
        Some(previous) => {
            seh::set_unhandled_exception_filter(previous);
        }
        None => {
            seh::clear_unhandled_exception_filter();
        }
    }
    drop(alt);
    release_page(page);
    assert!(seh::unregister_image(base));
    // SAFETY: no thread runs the image's code.
    unsafe { assert!(unmap(base)) };
}

#[test]
fn a_divide_by_zero_fault_resumes_past_the_division() {
    let _serial = serial();
    let bytes = synthetic_seh_pe();
    let info = ImageInfo::parse(&bytes).expect("parse");
    let image = map_image(&bytes, "seh-divide-test.dll").expect("map");
    let base = image.base();
    assert!(seh::register_image(base, &info));
    let alt = seh::install_for_thread().expect("alt stack");
    DIVIDE_RIP.store(0, Ordering::SeqCst);
    DIVIDE_CODE.store(0, Ordering::SeqCst);
    let token = seh::add_vectored_exception_handler(true, divide_handler).expect("handler");

    let call = caller(base, DIVIDE_CALLER_RVA);
    // SAFETY: the image is mapped and registered; the divide by zero is
    // recovered by the handler.
    unsafe { call(std::ptr::null_mut()) };

    assert_eq!(
        DIVIDE_RIP.load(Ordering::SeqCst),
        base + (DIVIDE_RVA + DIVIDE_OFFSET) as usize
    );
    assert_eq!(
        DIVIDE_CODE.load(Ordering::SeqCst),
        EXCEPTION_INT_DIVIDE_BY_ZERO
    );

    assert!(seh::remove_vectored_exception_handler(token));
    drop(alt);
    assert!(seh::unregister_image(base));
    // SAFETY: no thread runs the image's code.
    unsafe { assert!(unmap(base)) };
}
