//! The thread runtime: `CreateThread` runs a title entry point under a TEB
//! (read back through `gs:[0x30]`), with a real id, exit code, suspend count
//! and waitable handle.

#![cfg(all(not(windows), target_os = "linux", target_arch = "x86_64"))]
#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::time::Duration;

use larp_winapi::Win32::Foundation::{BOOL, CloseHandle, GetLastError, HANDLE};
use larp_winapi::Win32::System::Threading::{
    CREATE_SUSPENDED, CreateThread, ExitThread, GetCurrentThreadId, GetExitCodeThread,
    ResumeThread, STILL_ACTIVE, SuspendThread, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
    WaitForSingleObject,
};

fn wait(handle: HANDLE) -> u32 {
    WaitForSingleObject(handle, 10_000)
}

fn ok(flag: BOOL) -> bool {
    flag.as_bool()
}

// ---------------------------------------------------------------------
// A thread runs with a TEB whose address is gs:[0x30], and returns a code.
// ---------------------------------------------------------------------

static SEEN_TEB: AtomicUsize = AtomicUsize::new(0);
static SEEN_GS: AtomicUsize = AtomicUsize::new(0);
static OBSERVED_TEB: AtomicBool = AtomicBool::new(false);

unsafe extern "win64" fn records_teb(_parameter: *mut c_void) -> u32 {
    let teb = larp_win64::teb::current_teb();
    SEEN_TEB.store(teb as usize, Ordering::SeqCst);
    OBSERVED_TEB.store(!teb.is_null(), Ordering::SeqCst);
    let gs: usize;
    // SAFETY: reads the GS base, which this thread's TEB was installed as.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x30]",
            out(reg) gs,
            options(nostack, preserves_flags, readonly)
        )
    };
    SEEN_GS.store(gs, Ordering::SeqCst);
    eprintln!(
        "title thread: teb={:#x} gs:[0x30]={gs:#x} id={}",
        teb as usize,
        GetCurrentThreadId()
    );
    42
}

#[test]
fn a_thread_runs_with_a_teb_and_reports_its_exit_code() {
    let mut id = 0u32;
    let handle = CreateThread(None, 0, Some(records_teb), std::ptr::null_mut(), 0, &mut id);
    assert!(!handle.is_null(), "CreateThread failed: {}", GetLastError());
    assert_ne!(id, 0, "the thread id is the TEB's");
    assert_eq!(wait(handle), WAIT_OBJECT_0);

    let mut code = 0u32;
    assert!(ok(GetExitCodeThread(handle, &mut code)));
    assert_eq!(code, 42, "the exit code is what the entry point returned");

    let teb = SEEN_TEB.load(Ordering::SeqCst);
    let gs = SEEN_GS.load(Ordering::SeqCst);
    assert!(OBSERVED_TEB.load(Ordering::SeqCst), "the entry saw a TEB");
    assert_ne!(teb, 0);
    assert_eq!(gs, teb, "gs:[0x30] is the installed TEB");

    assert!(ok(CloseHandle(handle)));
}

// ---------------------------------------------------------------------
// A suspended thread does not run until ResumeThread.
// ---------------------------------------------------------------------

static RAN: AtomicBool = AtomicBool::new(false);
static SUSPEND_RAN: AtomicBool = AtomicBool::new(false);

unsafe extern "win64" fn marks_ran(_parameter: *mut c_void) -> u32 {
    RAN.store(true, Ordering::SeqCst);
    3
}

unsafe extern "win64" fn marks_suspend_ran(_parameter: *mut c_void) -> u32 {
    SUSPEND_RAN.store(true, Ordering::SeqCst);
    3
}

#[test]
fn a_suspended_thread_waits_for_resume() {
    SUSPEND_RAN.store(false, Ordering::SeqCst);
    let mut id = 0u32;
    let handle = CreateThread(
        None,
        0,
        Some(marks_suspend_ran),
        std::ptr::null_mut(),
        CREATE_SUSPENDED,
        &mut id,
    );
    assert!(!handle.is_null());
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        !SUSPEND_RAN.load(Ordering::SeqCst),
        "a suspended thread must not run"
    );
    assert_eq!(WaitForSingleObject(handle, 0), WAIT_TIMEOUT);
    let mut code = 0u32;
    assert!(ok(GetExitCodeThread(handle, &mut code)));
    assert_eq!(code, STILL_ACTIVE);

    // The suspend count starts at one; resuming runs it, resuming again
    // reports the count was already zero.
    assert_eq!(ResumeThread(handle), 1);
    assert_eq!(ResumeThread(handle), 0);
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    assert!(SUSPEND_RAN.load(Ordering::SeqCst));
    assert!(ok(CloseHandle(handle)));
}

// ---------------------------------------------------------------------
// SuspendThread/ResumeThread count.
// ---------------------------------------------------------------------

#[test]
fn suspend_and_resume_count_the_thread() {
    let handle = CreateThread(
        None,
        0,
        Some(marks_ran),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(!handle.is_null());
    // Regardless of how far the thread has run, the count is the object's.
    assert_eq!(SuspendThread(handle), 0);
    assert_eq!(ResumeThread(handle), 1);
    assert_eq!(ResumeThread(handle), 0);
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    assert!(ok(CloseHandle(handle)));
}

// ---------------------------------------------------------------------
// Two threads have different TEBs and ids, while both are alive.
// ---------------------------------------------------------------------

static PAIRS: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
static BOTH: OnceLock<Arc<Barrier>> = OnceLock::new();

unsafe extern "win64" fn records_identity(_parameter: *mut c_void) -> u32 {
    let teb = larp_win64::teb::current_teb() as usize;
    let id = GetCurrentThreadId();
    PAIRS.lock().unwrap().push((teb, id));
    // Both threads stay alive until both have recorded their identity, so
    // neither TEB can be unmapped (and its address reused) before that.
    if let Some(both) = BOTH.get() {
        both.wait();
    }
    0
}

#[test]
fn two_threads_have_different_tebs_and_ids() {
    PAIRS.lock().unwrap().clear();
    BOTH.get_or_init(|| Arc::new(Barrier::new(2)));
    let first = CreateThread(
        None,
        0,
        Some(records_identity),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    let second = CreateThread(
        None,
        0,
        Some(records_identity),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(!first.is_null() && !second.is_null());
    assert_eq!(wait(first), WAIT_OBJECT_0);
    assert_eq!(wait(second), WAIT_OBJECT_0);
    let pairs = PAIRS.lock().unwrap().clone();
    assert_eq!(pairs.len(), 2);
    eprintln!(
        "two title threads: teb={:#x} id={}; teb={:#x} id={}",
        pairs[0].0, pairs[0].1, pairs[1].0, pairs[1].1
    );
    assert_ne!(pairs[0].0, 0);
    assert_ne!(pairs[0].0, pairs[1].0, "each thread has its own TEB");
    assert_ne!(pairs[0].1, pairs[1].1, "each thread has its own id");
    assert!(ok(CloseHandle(first)) && ok(CloseHandle(second)));
}

// ---------------------------------------------------------------------
// ExitThread ends the thread with the code GetExitCodeThread reports.
// ---------------------------------------------------------------------

unsafe extern "win64" fn exits_with_seven(_parameter: *mut c_void) -> u32 {
    ExitThread(7)
}

#[test]
fn exit_thread_records_its_code() {
    let handle = CreateThread(
        None,
        0,
        Some(exits_with_seven),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(!handle.is_null());
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    let mut code = 0u32;
    assert!(ok(GetExitCodeThread(handle, &mut code)));
    assert_eq!(code, 7);
    assert!(ok(CloseHandle(handle)));
}

// ---------------------------------------------------------------------
// CloseHandle releases a thread handle, and a closed handle is not waitable.
// ---------------------------------------------------------------------

#[test]
fn a_closed_thread_handle_is_not_waitable() {
    let handle = CreateThread(
        None,
        0,
        Some(marks_ran),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(!handle.is_null());
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    assert!(ok(CloseHandle(handle)));
    assert_eq!(WaitForSingleObject(handle, 0), WAIT_FAILED);
    assert_eq!(GetLastError(), 6, "ERROR_INVALID_HANDLE");
    assert!(!ok(CloseHandle(handle)), "closing twice fails");
}

// ---------------------------------------------------------------------
// A stack size is honoured (and too small a request is raised to 64 KiB).
// ---------------------------------------------------------------------

#[test]
fn a_requested_stack_size_is_accepted() {
    let handle = CreateThread(
        None,
        1 << 20,
        Some(marks_ran),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(!handle.is_null());
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    assert!(ok(CloseHandle(handle)));

    let handle = CreateThread(
        None,
        1,
        Some(marks_ran),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    assert!(
        !handle.is_null(),
        "a tiny stack request is raised to 64 KiB"
    );
    assert_eq!(wait(handle), WAIT_OBJECT_0);
    assert!(ok(CloseHandle(handle)));
}

// ---------------------------------------------------------------------
// The exported kernel32 table answers the thread names larp-hle forwards.
// ---------------------------------------------------------------------

#[test]
fn kernel32_export_table_answers_thread_names() {
    use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExA};

    let name = c"kernel32.dll";
    let module = unsafe { LoadLibraryExA(name.as_ptr().cast(), std::ptr::null_mut(), 0) };
    assert!(!module.is_null());
    for export in [
        "CreateThread",
        "ResumeThread",
        "SuspendThread",
        "ExitThread",
        "GetExitCodeThread",
        "GetCurrentThread",
        "GetCurrentThreadId",
        "SetThreadAffinityMask",
        "SetThreadGroupAffinity",
        "SetThreadIdealProcessorEx",
        "GetThreadPriority",
        "SetThreadPriority",
        "SetThreadDescription",
        "GetThreadDescription",
        "Sleep",
        "SwitchToThread",
        "GetProcessIdOfThread",
    ] {
        let symbol = std::ffi::CString::new(export).unwrap();
        let address = unsafe { GetProcAddress(module, symbol.as_ptr().cast()) };
        assert!(address.is_some(), "kernel32!{export} is not exported");
    }
}

/// `PROCESSOR_NUMBER`'s layout, spelled out here so the test checks the ABI
/// the title's DLLs pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct ProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

#[test]
fn thread_ideal_processor_ex_accepts_a_processor_and_remembers_it() {
    use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExA};

    type SetIdeal =
        unsafe extern "win64" fn(HANDLE, *const ProcessorNumber, *mut ProcessorNumber) -> BOOL;

    let module =
        unsafe { LoadLibraryExA(c"kernel32.dll".as_ptr().cast(), std::ptr::null_mut(), 0) };
    assert!(!module.is_null());
    let address =
        unsafe { GetProcAddress(module, c"SetThreadIdealProcessorEx".as_ptr().cast()) }
        .expect("kernel32!SetThreadIdealProcessorEx is not exported");
    // SAFETY: the export has this signature.
    let set: SetIdeal = unsafe { std::mem::transmute(address as usize) };

    // `GetCurrentThread()`'s pseudo handle.
    let me = (-2isize) as HANDLE;
    let wanted = ProcessorNumber {
        group: 0,
        number: 0,
        reserved: 0,
    };
    let mut previous = ProcessorNumber {
        group: 1,
        number: 9,
        reserved: 0,
    };
    // SAFETY: the pseudo handle and two `PROCESSOR_NUMBER`s.
    assert!(unsafe { set(me, &wanted, &mut previous) }.as_bool());
    assert_eq!(previous.group, 0);
    assert_eq!(previous.number, 0, "the hint starts at processor 0");

    let bad = ProcessorNumber {
        group: 0,
        number: u8::MAX,
        reserved: 0,
    };
    let mut ignored = ProcessorNumber::default();
    // SAFETY: as above.
    assert!(!unsafe { set(me, &bad, &mut ignored) }.as_bool());
    assert_eq!(GetLastError(), 87, "ERROR_INVALID_PARAMETER");
}
