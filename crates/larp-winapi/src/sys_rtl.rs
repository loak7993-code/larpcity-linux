//! Error state, debugger presence, the unhandled-exception filter, RTL
//! unwind entry points and local memory, exported through
//! [`crate::sys_kernel32_extra::export`].
//!
//! `GetLastError`/`SetLastError` are the per-thread slot in
//! [`crate::foundation`]. `IsDebuggerPresent` is false: larp is not a
//! debugger. The RTL unwind entry points report no function tables (ELF has
//! none), which callers handle by walking the stack.

#![allow(non_camel_case_types, non_upper_case_globals)]

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::sys_extra_common::{ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE, S_OK};
use crate::Win32::Foundation::SetLastError;
use crate::Win32::System::Diagnostics::Debug::{
    CONTEXT, EXCEPTION_POINTERS, EXCEPTION_ROUTINE, IMAGE_RUNTIME_FUNCTION_ENTRY,
    KNONVOLATILE_CONTEXT_POINTERS, RTL_VIRTUAL_UNWIND_HANDLER_TYPE, UNWIND_HISTORY_TABLE,
};

/// `EXCEPTION_EXECUTE_HANDLER`.
const EXCEPTION_EXECUTE_HANDLER: i32 = 1;
/// `LMEM_ZEROINIT`.
const LMEM_ZEROINIT: u32 = 0x40;

/// `GetLastError`: this thread's last error code.
pub extern "win64" fn GetLastError() -> u32 {
    crate::foundation::GetLastError()
}

/// `SetLastError`: replaces this thread's error code.
pub extern "win64" fn SetLastErrorRaw(code: u32) {
    crate::foundation::SetLastError(code);
}

pub extern "win64" fn IsDebuggerPresent() -> i32 {
    FALSE
}

/// The filter `SetUnhandledExceptionFilter` installed (0 = none).
fn filter_slot() -> &'static AtomicUsize {
    static FILTER: AtomicUsize = AtomicUsize::new(0);
    &FILTER
}

pub unsafe extern "win64" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    filter_slot().swap(filter, Ordering::AcqRel)
}

pub unsafe extern "win64" fn UnhandledExceptionFilter(info: *mut EXCEPTION_POINTERS) -> i32 {
    let filter = filter_slot().load(Ordering::Acquire);
    if filter != 0 {
        // SAFETY: a filter installed through `SetUnhandledExceptionFilter`
        // with the Win64 signature.
        let filter: unsafe extern "win64" fn(*mut EXCEPTION_POINTERS) -> i32 =
            unsafe { core::mem::transmute(filter) };
        // SAFETY: the caller's exception pointers.
        let result = unsafe { filter(info) };
        if result != 0 {
            return result;
        }
    }
    // No filter (or it declined): Windows terminates the process; the exit
    // code it would use is `EXCEPTION_EXECUTE_HANDLER` here.
    EXCEPTION_EXECUTE_HANDLER
}

/// Captures the caller's general registers into the subset of `CONTEXT`
/// this facade models.
///
/// # Safety
/// `context` must point to a writable `CONTEXT` (or the title's larger one:
/// only the modelled fields are written).
pub unsafe extern "win64" fn RtlCaptureContext(context: *mut CONTEXT) {
    if context.is_null() {
        return;
    }
    let mut rax: u64;
    let mut rbx: u64;
    let mut rcx: u64;
    let mut rdx: u64;
    let mut r9: u64;
    let mut r10: u64;
    let mut r11: u64;
    let mut r12: u64;
    let mut r13: u64;
    let mut r14: u64;
    let mut r15: u64;
    let mut rsi: u64;
    let mut rdi: u64;
    let mut rbp: u64;
    let mut rsp: u64;
    let mut r8: u64;
    let mut rip: u64;
    // SAFETY: reads the registers; no memory is touched.
    unsafe {
        std::arch::asm!(
            "mov {rax}, rax",
            "mov {rbx}, rbx",
            "mov {rcx}, rcx",
            "mov {rdx}, rdx",
            "mov {rsi}, rsi",
            "mov {rdi}, rdi",
            "mov {rbp}, rbp",
            "mov {rsp}, rsp",
            rax = out(reg) rax,
            rbx = out(reg) rbx,
            rcx = out(reg) rcx,
            rdx = out(reg) rdx,
            rsi = out(reg) rsi,
            rdi = out(reg) rdi,
            rbp = out(reg) rbp,
            rsp = out(reg) rsp,
            options(nostack),
        );
        std::arch::asm!(
            "mov {r8}, r8",
            "mov {r9}, r9",
            "mov {r10}, r10",
            "mov {r11}, r11",
            "mov {r12}, r12",
            "mov {r13}, r13",
            "mov {r14}, r14",
            "mov {r15}, r15",
            r8 = out(reg) r8,
            r9 = out(reg) r9,
            r10 = out(reg) r10,
            r11 = out(reg) r11,
            r12 = out(reg) r12,
            r13 = out(reg) r13,
            r14 = out(reg) r14,
            r15 = out(reg) r15,
            options(nostack),
        );
        std::arch::asm!("lea {rip}, [rip]", rip = out(reg) rip);
    }
    // SAFETY: the caller's context (checked above).
    unsafe {
        *context = CONTEXT {
            Rax: rax,
            Rcx: rcx,
            Rdx: rdx,
            Rbx: rbx,
            Rsp: rsp,
            Rbp: rbp,
            Rsi: rsi,
            Rdi: rdi,
            R8: r8,
            R9: r9,
            R10: r10,
            R11: r11,
            R12: r12,
            R13: r13,
            R14: r14,
            R15: r15,
            Rip: rip,
            EFlags: 0,
        };
    }
}

pub unsafe extern "win64" fn RtlLookupFunctionEntry(
    control_pc: u64,
    image_base: *mut u64,
    history: *mut UNWIND_HISTORY_TABLE,
) -> *mut IMAGE_RUNTIME_FUNCTION_ENTRY {
    // SAFETY: forwarded to the diagnostics implementation.
    unsafe {
        crate::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry(
            control_pc, image_base, history,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn RtlVirtualUnwind(
    handler_type: RTL_VIRTUAL_UNWIND_HANDLER_TYPE,
    image_base: u64,
    control_pc: u64,
    function_entry: *const IMAGE_RUNTIME_FUNCTION_ENTRY,
    context: *mut CONTEXT,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    context_pointers: *mut KNONVOLATILE_CONTEXT_POINTERS,
) -> EXCEPTION_ROUTINE {
    // SAFETY: forwarded to the diagnostics implementation.
    unsafe {
        crate::Win32::System::Diagnostics::Debug::RtlVirtualUnwind(
            handler_type,
            image_base,
            control_pc,
            function_entry,
            context,
            handler_data,
            establisher_frame,
            context_pointers,
        )
    }
}

// =====================================================================
// Local memory
// =====================================================================

fn local_allocations() -> &'static Mutex<HashSet<usize>> {
    static ALLOCATIONS: OnceLock<Mutex<HashSet<usize>>> = OnceLock::new();
    ALLOCATIONS.get_or_init(|| Mutex::new(HashSet::new()))
}

pub unsafe extern "win64" fn LocalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    if bytes == 0 {
        return core::ptr::null_mut();
    }
    let zeroed = flags & LMEM_ZEROINIT != 0;
    // SAFETY: a plain allocation of `bytes`.
    let pointer = unsafe {
        if zeroed {
            libc::calloc(1, bytes)
        } else {
            libc::malloc(bytes)
        }
    };
    if pointer.is_null() {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return core::ptr::null_mut();
    }
    local_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(pointer as usize);
    pointer
}

pub unsafe extern "win64" fn LocalReAlloc(
    pointer: *mut c_void,
    bytes: usize,
    _flags: u32,
) -> *mut c_void {
    if pointer.is_null() {
        return unsafe { LocalAlloc(0, bytes) };
    }
    {
        let allocations = local_allocations()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !allocations.contains(&(pointer as usize)) {
            // Unknown provenance: do not touch it.
            return core::ptr::null_mut();
        }
    }
    // SAFETY: the pointer came from `LocalAlloc`/`LocalReAlloc`.
    let resized = unsafe { libc::realloc(pointer, bytes) };
    let mut allocations = local_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    allocations.remove(&(pointer as usize));
    if resized.is_null() {
        return core::ptr::null_mut();
    }
    allocations.insert(resized as usize);
    resized
}

pub unsafe extern "win64" fn LocalFree(pointer: *mut c_void) -> *mut c_void {
    if pointer.is_null() {
        return core::ptr::null_mut();
    }
    let ours = local_allocations()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .remove(&(pointer as usize));
    if ours {
        // SAFETY: the pointer came from `LocalAlloc` and is not used after.
        unsafe { libc::free(pointer) };
        core::ptr::null_mut()
    } else {
        // Not one of ours: leave it alone and report it, as Windows reports
        // a bad local handle.
        SetLastError(ERROR_INVALID_PARAMETER);
        pointer
    }
}

/// `WerRegisterFile`: Windows Error Reporting has no receiver here; the
/// registration is accepted and dropped.
pub unsafe extern "win64" fn WerRegisterFile(_file: *const u16, _kind: u32, _flags: u32) -> i32 {
    S_OK
}

pub unsafe extern "win64" fn WerUnregisterFile(_file: *const u16) -> i32 {
    S_OK
}

// =====================================================================
// Export table
// =====================================================================

/// The address of the export `name`, if this module implements it.
pub fn export(name: &str) -> Option<usize> {
    macro_rules! exports {
        ($($export:literal => $function:path),* $(,)?) => {
            match name {
                $($export => Some($function as *const () as usize),)*
                _ => None,
            }
        };
    }
    exports!(
        "GetLastError" => GetLastError,
        "SetLastError" => SetLastErrorRaw,
        "IsDebuggerPresent" => IsDebuggerPresent,
        "SetUnhandledExceptionFilter" => SetUnhandledExceptionFilter,
        "UnhandledExceptionFilter" => UnhandledExceptionFilter,
        "RtlCaptureContext" => RtlCaptureContext,
        "RtlLookupFunctionEntry" => RtlLookupFunctionEntry,
        "RtlVirtualUnwind" => RtlVirtualUnwind,
        "LocalAlloc" => LocalAlloc,
        "LocalReAlloc" => LocalReAlloc,
        "LocalFree" => LocalFree,
        "WerRegisterFile" => WerRegisterFile,
        "WerUnregisterFile" => WerUnregisterFile,
    )
}
