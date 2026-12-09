//! `Win32::System::Diagnostics::Debug`: process memory reads and
//! unwind/backtrace helpers.
//!
//! `ReadProcessMemory` is real for the calling process on Linux (through
//! `/proc/self/mem`); the unwind and backtrace calls are stubbed.

use core::ffi::c_void;

use crate::Win32::Foundation::{
    BOOL, ERROR_INVALID_ADDRESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, FALSE, HANDLE,
    TRUE, set_last_error,
};

// The exception shapes the `windows`-shaped face already defines (its
// CONTEXT is the subset larp reads), so both faces name the same types.
pub use larp_winapi::Win32::info::debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_CONTINUE_EXECUTION,
    EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS, EXCEPTION_RECORD,
    PVECTORED_EXCEPTION_HANDLER, RtlVirtualUnwind, UNW_FLAG_NHANDLER,
};

/// A top-level (unhandled) exception filter.
pub type LPTOP_LEVEL_EXCEPTION_FILTER =
    Option<unsafe extern "system" fn(exceptioninfo: *const EXCEPTION_POINTERS) -> i32>;

/// Installs the last-chance filter.
///
/// Stub on Linux: faults are signals, not an exception chain, so nothing is
/// registered; null (no previous filter) is returned.
///
/// # Safety
/// As Win32: the filter must outlive the registration.
pub unsafe fn SetUnhandledExceptionFilter(
    _filter: LPTOP_LEVEL_EXCEPTION_FILTER,
) -> LPTOP_LEVEL_EXCEPTION_FILTER {
    None
}

/// Breaks into a debugger, as `int3` would: a trap that a debugger catches
/// and that otherwise ends the process. On Linux: `raise(SIGTRAP)`.
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn DebugBreak() {
    // SAFETY: raises a signal in this process; no memory is touched.
    unsafe { libc::raise(libc::SIGTRAP) };
}

/// Whether a debugger is tracing this process. On Linux, read from
/// `/proc/self/status`'s `TracerPid` (0 when none).
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn IsDebuggerPresent() -> BOOL {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let traced = status
        .lines()
        .find_map(|l| l.strip_prefix("TracerPid:"))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .is_some_and(|pid| pid != 0);
    traced as BOOL
}

/// A PE runtime function entry (exception/unwind data).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IMAGE_RUNTIME_FUNCTION_ENTRY {
    pub BeginAddress: u32,
    pub EndAddress: u32,
    pub Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0,
}

impl Default for IMAGE_RUNTIME_FUNCTION_ENTRY {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
    pub UnwindInfoAddress: u32,
    pub UnwindData: u32,
}

impl Default for IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// One cached unwind entry.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UNWIND_HISTORY_TABLE_ENTRY {
    pub ImageBase: usize,
    pub FunctionEntry: *mut IMAGE_RUNTIME_FUNCTION_ENTRY,
}

/// The unwind history cache.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UNWIND_HISTORY_TABLE {
    pub Count: u32,
    pub LocalHint: u8,
    pub GlobalHint: u8,
    pub Search: u8,
    pub Once: u8,
    pub LowAddress: usize,
    pub HighAddress: usize,
    pub Entry: [UNWIND_HISTORY_TABLE_ENTRY; 12],
}

impl Default for UNWIND_HISTORY_TABLE {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Reads another process's memory.
///
/// Real on Linux for the calling process: reads through
/// `/proc/self/mem`, which fails on unmapped pages exactly where a direct
/// read would fault. Other processes fail with `ERROR_INVALID_HANDLE`
/// (no cross-process access is modelled). Documented TODO: `process_vm_readv`
/// for other processes.
///
/// Returns [`TRUE`] when at least one byte
/// was read; `lpnumberofbytesread` gets the count.
///
/// # Safety
/// As Win32: `lpbuffer` must be writable for `nsize` bytes and
/// `lpnumberofbytesread` writable.
pub unsafe fn ReadProcessMemory(
    hprocess: HANDLE,
    lpbaseaddress: *const c_void,
    lpbuffer: *mut c_void,
    nsize: usize,
    lpnumberofbytesread: *mut usize,
) -> BOOL {
    if !lpnumberofbytesread.is_null() {
        unsafe { lpnumberofbytesread.write(0) };
    }
    if lpbuffer.is_null() || lpbaseaddress.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    if hprocess != unsafe { crate::Win32::System::Threading::GetCurrentProcess() } {
        set_last_error(ERROR_INVALID_HANDLE);
        return FALSE;
    }
    let Ok(file) = std::fs::File::open("/proc/self/mem") else {
        set_last_error(ERROR_INVALID_HANDLE);
        return FALSE;
    };
    let buffer = unsafe { core::slice::from_raw_parts_mut(lpbuffer.cast::<u8>(), nsize) };
    use std::os::unix::fs::FileExt;
    match file.read_at(buffer, lpbaseaddress as usize as u64) {
        Ok(read) => {
            if !lpnumberofbytesread.is_null() {
                unsafe { lpnumberofbytesread.write(read) };
            }
            if read > 0 { TRUE } else { FALSE }
        }
        Err(_) => {
            set_last_error(ERROR_INVALID_ADDRESS);
            FALSE
        }
    }
}

/// Captures a stack backtrace.
///
/// Stubbed: returns 0 and writes nothing. Documented TODO: walk frames
/// with the `backtrace` crate or libunwind.
///
/// # Safety
/// As Win32: `backtrace` must be writable for `framestocapture` entries.
pub unsafe fn RtlCaptureStackBackTrace(
    framestoskip: u32,
    framestocapture: u32,
    backtrace: *mut *mut c_void,
    backtracehash: *mut u32,
) -> u16 {
    let _ = (framestoskip, framestocapture, backtrace);
    if !backtracehash.is_null() {
        unsafe { backtracehash.write(0) };
    }
    0
}

/// Flushes the instruction cache after patching code.
///
/// On x86 the instruction cache is coherent with writes, so this is a
/// successful no-op. (On ARM it would need a real cache flush.)
///
/// # Safety
/// As Win32: the range follows the usual mapping rules.
pub unsafe fn FlushInstructionCache(
    hprocess: HANDLE,
    lpbaseaddress: *const c_void,
    dwsize: usize,
) -> BOOL {
    let _ = (hprocess, lpbaseaddress, dwsize);
    TRUE
}

/// Looks up a function's unwind entry.
///
/// Stubbed: returns null (no table is built from the ELF images).
/// Documented TODO: read `.eh_frame` and `.pdata`.
///
/// # Safety
/// As Win32: the out pointers follow the Win32 contract.
pub unsafe fn RtlLookupFunctionEntry(
    controlpc: usize,
    imagebase: *mut usize,
    historytable: *mut UNWIND_HISTORY_TABLE,
) -> *mut IMAGE_RUNTIME_FUNCTION_ENTRY {
    let _ = (controlpc, historytable);
    if !imagebase.is_null() {
        unsafe { imagebase.write(0) };
    }
    core::ptr::null_mut()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    use crate::Win32::System::Threading::GetCurrentProcess;

    #[test]
    fn reads_own_memory() {
        // SAFETY: one page reserved and committed by this test.
        let page = unsafe {
            VirtualAlloc(
                core::ptr::null(),
                4096,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!page.is_null());
        // SAFETY: our committed page.
        unsafe { page.cast::<u8>().write_bytes(0x5A, 16) };
        let mut buffer = [0u8; 16];
        let mut read = 0usize;
        // SAFETY: our process, a local buffer, and our page.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                page,
                buffer.as_mut_ptr().cast(),
                buffer.len(),
                &mut read,
            )
        };
        assert_ne!(ok, 0);
        assert_eq!(read, buffer.len());
        assert_eq!(buffer, [0x5A; 16]);
        // SAFETY: our reservation, released once.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
    }
}
