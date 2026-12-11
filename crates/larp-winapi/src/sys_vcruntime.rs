//! `vcruntime140.dll` (and the msvcp140 surface in [`msvcp`]): the C++
//! support the title imports on top of the C runtime.
//!
//! What is real here, and what it is made of:
//!
//! * **Exceptions.** `_CxxThrowException` builds the Windows SEH record
//!   (`0xE06D7363`, magic `0x19930520`, the exception object and its
//!   `_ThrowInfo`) and dispatches it through [`larp_win64::seh`]: the
//!   registered vectored handlers first, then the unhandled filter.
//!   `RaiseException`, `RtlRaiseException`, `RtlVirtualUnwind`,
//!   `RtlLookupFunctionEntry` and `RtlCaptureContext` are wired to the same
//!   `.pdata` unwinder the signal bridge uses.
//! * **Unwinding.** `__CxxFrameHandler3`/`4`, `__C_specific_handler` and the
//!   GS handlers return `ExceptionContinueSearch`: the handler *syntax* is
//!   accepted, but `__try`/`__except` blocks in *title* code are not
//!   dispatched (the frame walk stops at the host boundary, see
//!   [`larp_win64::seh::dispatch_software_exception`]). A thrown exception
//!   no handler takes terminates the process with the exit code Windows'
//!   `abort` uses (3).
//! * **Process start-up.** `_initterm`/`_initterm_e` and a real onexit
//!   table, plus the `_set_app_type`/argv/environ globals the CRT start-up
//!   conventions read.
//! * **Bulk memory.** `memcpy` and friends are implemented here with the
//!   Win64 ABI (the host libc has the SysV one, so the symbols cannot be
//!   forwarded).
//! * **`setjmp`/`longjmp`.** A Win64 `_JUMP_BUFFER` is captured and restored
//!   by naked assembly, matching MSVC's x64 layout.
//!
//! `msvcp140.dll`'s exported C++ surface is either implemented (a small,
//! layout-safe subset) or bound to a trap that names the symbol and aborts;
//! see [`msvcp`].

use core::cell::Cell;
use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use larp_win64::seh::{
    Context, EXCEPTION_CONTINUE_SEARCH, ExceptionRecord, RuntimeFunction, lookup_function,
    unwind_frame,
};

#[path = "sys_msvcp.rs"]
pub(crate) mod msvcp;

/// `MSVC`'s C++ exception code (`'msc' | 0xE0000000`).
const CXX_EXCEPTION_CODE: u32 = 0xE06D_7363;
/// The x64 exception magic for `/EHsc` (`EH_EXCEPTION_NUMBER`).
const CXX_EXCEPTION_MAGIC: u64 = 0x1993_0520;
/// The record cannot be continued after the handlers search it.
const EXCEPTION_NONCONTINUABLE: u32 = 1;
/// `EXCEPTION_DISPOSITION::ExceptionContinueSearch` (the language-handler
/// return value; distinct from `EXCEPTION_CONTINUE_SEARCH`, a filter code).
const DISPOSITION_CONTINUE_SEARCH: i32 = 1;

// ---------------------------------------------------------------------
// Logging and the one process-ending helper every trap path uses.
// ---------------------------------------------------------------------

/// Writes one line to stderr and flushes it (the process may end next).
pub(crate) fn report(message: &str) {
    use std::io::Write;
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(stderr, "{message}");
    let _ = stderr.flush();
}

/// Reports why the process has to stop, then ends it with exit code 3, the
/// code Microsoft's `abort()` uses. Never unwinds through Rust frames.
pub(crate) fn abort_with(message: &str) -> ! {
    report(message);
    // SAFETY: `_exit` ends the process immediately; no Rust destructors run,
    // which is the point (a C++ throw must not unwind through Rust frames).
    unsafe { libc::_exit(3) }
}

// ---------------------------------------------------------------------
// Per-thread C++ exception state (`__current_exception*`, uncaught count).
// ---------------------------------------------------------------------

thread_local! {
    static CURRENT_EXCEPTION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static CURRENT_EXCEPTION_CONTEXT: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static UNCAUGHT: Cell<u32> = const { Cell::new(0) };
}

/// The exception object the thread is currently throwing, for `msvcp140`'s
/// `_Throw_Cpp_error` paths and `exception_ptr`.
pub(crate) fn current_exception_pointer() -> *mut c_void {
    CURRENT_EXCEPTION.with(Cell::get)
}

/// The exception's `_ThrowInfo`, paired with [`current_exception_pointer`].
pub(crate) fn current_exception_context() -> *mut c_void {
    CURRENT_EXCEPTION_CONTEXT.with(Cell::get)
}

/// `std::uncaught_exception()`: whether a throw is in flight on this thread.
pub(crate) fn uncaught_count() -> u32 {
    UNCAUGHT.with(Cell::get)
}

/// Dispatches a C++ exception record; returns whether a handler resumed
/// execution. Bookkeeping for `__current_exception` and the uncaught count
/// is done around the dispatch.
fn raise_cxx_record(exception: *mut c_void, throw_info: *const c_void) -> bool {
    let mut record = ExceptionRecord {
        exception_code: CXX_EXCEPTION_CODE,
        exception_flags: EXCEPTION_NONCONTINUABLE,
        number_parameters: 3,
        ..ExceptionRecord::default()
    };
    record.exception_information[0] = CXX_EXCEPTION_MAGIC;
    record.exception_information[1] = exception as u64;
    record.exception_information[2] = throw_info as u64;

    CURRENT_EXCEPTION.with(|slot| slot.set(exception));
    CURRENT_EXCEPTION_CONTEXT.with(|slot| slot.set(throw_info as *mut c_void));
    UNCAUGHT.with(|slot| slot.set(slot.get().saturating_add(1)));
    let handled = larp_win64::seh::dispatch_software_exception(&mut record);
    UNCAUGHT.with(|slot| slot.set(slot.get().saturating_sub(1)));
    CURRENT_EXCEPTION.with(|slot| slot.set(ptr::null_mut()));
    CURRENT_EXCEPTION_CONTEXT.with(|slot| slot.set(ptr::null_mut()));
    handled
}

/// `_CxxThrowException(void* exception, _ThrowInfo* throw_info)`: raise the
/// C++ exception through the SEH dispatch; if nothing takes it, terminate.
unsafe extern "win64" fn CxxThrowException(exception: *mut c_void, throw_info: *const c_void) {
    if !raise_cxx_record(exception, throw_info) {
        abort_with(
            "vcruntime140: uncaught C++ exception (0xE06D7363, magic 0x19930520); \
             C++ catch dispatch is not implemented in this build, terminating",
        );
    }
}

/// `RaiseException(code, flags, nargs, args)`.
unsafe extern "win64" fn RaiseException(code: u32, flags: u32, nargs: u32, args: *const usize) {
    let mut record = ExceptionRecord {
        exception_code: code,
        exception_flags: flags,
        number_parameters: nargs.min(15),
        ..ExceptionRecord::default()
    };
    if !args.is_null() {
        // SAFETY: the caller promised `nargs` argument words.
        for index in 0..record.number_parameters as usize {
            record.exception_information[index] = unsafe { *args.add(index) } as u64;
        }
    }
    if !larp_win64::seh::dispatch_software_exception(&mut record) {
        abort_with(&format!(
            "vcruntime140: unhandled exception 0x{code:08X} raised by RaiseException"
        ));
    }
}

/// `RtlRaiseException(EXCEPTION_RECORD*)`: dispatch an already-built record.
unsafe extern "win64" fn RtlRaiseException(record: *const ExceptionRecord) {
    if record.is_null() {
        abort_with("vcruntime140: RtlRaiseException called with a null record");
    }
    // SAFETY: the caller passed a readable record.
    let mut copy = unsafe { *record };
    if !larp_win64::seh::dispatch_software_exception(&mut copy) {
        abort_with(&format!(
            "vcruntime140: unhandled exception 0x{:08X} raised by RtlRaiseException",
            copy.exception_code
        ));
    }
}

/// `__current_exception`: the thread's in-flight exception object.
unsafe extern "win64" fn current_exception() -> *mut c_void {
    current_exception_pointer()
}

/// `__current_exception_context`.
unsafe extern "win64" fn current_exception_context_value() -> *mut c_void {
    current_exception_context()
}

/// `__CxxFrameHandler3/4`: the language-specific handler for MSVC's C++
/// frame tables. This build has no C++ catch dispatch (the host cannot walk
/// title frames from a software raise), so the only honest answer is
/// "not mine"; the exception goes on to the unhandled filter and terminates.
unsafe extern "win64" fn CxxFrameHandler(
    _record: *mut ExceptionRecord,
    _frame: *mut c_void,
    _context: *mut Context,
    _dispatcher: *mut c_void,
) -> i32 {
    DISPOSITION_CONTINUE_SEARCH
}

/// `__C_specific_handler`, the `__try`/`__except` frame-table handler: same
/// answer for the same reason.
unsafe extern "win64" fn C_specific_handler(
    _record: *mut ExceptionRecord,
    _frame: *mut c_void,
    _context: *mut Context,
    _dispatcher: *mut c_void,
) -> i32 {
    DISPOSITION_CONTINUE_SEARCH
}

/// `_seh_filter_exe`/`_seh_filter_dll`: the CRT's top-level SEH filter.
unsafe extern "win64" fn seh_filter(_record: *mut ExceptionRecord, _context: *mut Context) -> i32 {
    EXCEPTION_CONTINUE_SEARCH
}

/// `__GSHandlerCheck`/`__GSHandlerCheck_SEH`: GS cookie validation during
/// unwinding is not modelled; search continues.
unsafe extern "win64" fn gs_handler_check(
    _record: *mut ExceptionRecord,
    _frame: *mut c_void,
    _context: *mut Context,
    _dispatcher: *mut c_void,
) -> i32 {
    DISPOSITION_CONTINUE_SEARCH
}

// ---------------------------------------------------------------------
// Rtl* unwinding and context capture, over larp-win64's .pdata unwinder.
// ---------------------------------------------------------------------

thread_local! {
    /// The copy `RtlLookupFunctionEntry` returns a pointer to (the caller
    /// reads the entry, it does not own it).
    static FUNCTION_ENTRY: Cell<RuntimeFunction> = const {
        Cell::new(RuntimeFunction {
            begin_address: 0,
            end_address: 0,
            unwind_info_address: 0,
        })
    };
}

/// `RtlLookupFunctionEntry`: the `.pdata` entry for `control_pc` in a
/// registered image.
unsafe extern "win64" fn RtlLookupFunctionEntry(
    control_pc: u64,
    image_base: *mut u64,
    _history: *mut c_void,
) -> *mut RuntimeFunction {
    match lookup_function(control_pc as usize) {
        Some((base, function)) => {
            if !image_base.is_null() {
                // SAFETY: the caller passed a writable out-parameter.
                unsafe { *image_base = base as u64 };
            }
            FUNCTION_ENTRY.with(|entry| {
                entry.set(function);
                entry.as_ptr()
            })
        }
        None => {
            if !image_base.is_null() {
                // SAFETY: as above.
                unsafe { *image_base = 0 };
            }
            ptr::null_mut()
        }
    }
}

/// `RtlVirtualUnwind`: one virtual unwind of `context`, delegated to
/// [`unwind_frame`]. There is no chained exception handler to report.
unsafe extern "win64" fn RtlVirtualUnwind(
    _handler_type: u32,
    _image_base: u64,
    _control_pc: u64,
    _function_entry: *const RuntimeFunction,
    context: *mut Context,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    _context_pointers: *mut c_void,
) -> *mut c_void {
    if !handler_data.is_null() {
        // SAFETY: the caller passed a writable out-parameter.
        unsafe { *handler_data = ptr::null_mut() };
    }
    if context.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: the caller passed a writable CONTEXT.
    let saved_rsp = unsafe { (*context).rsp };
    if !establisher_frame.is_null() {
        // SAFETY: as above.
        unsafe { *establisher_frame = saved_rsp };
    }
    // SAFETY: as above.
    let _ = unwind_frame(unsafe { &mut *context });
    ptr::null_mut()
}

/// `RtlCaptureContext`: this thread's registers, converted from the Linux
/// `ucontext_t` the signal bridge also uses. Adjusts RIP/RSP so the context
/// describes *this function's caller* at the call site, as Windows' capture
/// does, which is what an unwinder expects.
#[unsafe(naked)]
unsafe extern "win64" fn RtlCaptureContext(_context: *mut Context) {
    core::arch::naked_asm!(
        // At entry: [rsp] is the return address into the caller, and
        // rsp + 8 is the caller's stack pointer after the call returns.
        "sub rsp, 0x28",
        "mov rdx, [rsp + 0x28]",
        "lea r8, [rsp + 0x30]",
        "call {helper}",
        "add rsp, 0x28",
        "ret",
        helper = sym capture_caller_context,
    );
}

/// Fills `out` with the live context and then rewrites RIP/RSP to the caller
/// of [`RtlCaptureContext`] (`return_address` and `caller_rsp`).
unsafe extern "win64" fn capture_caller_context(
    out: *mut Context,
    return_address: u64,
    caller_rsp: u64,
) {
    if out.is_null() {
        return;
    }
    let mut ucontext: libc::ucontext_t = unsafe { core::mem::zeroed() };
    // SAFETY: `getcontext` fills a fresh ucontext.
    if unsafe { libc::getcontext(&mut ucontext) } != 0 {
        return;
    }
    // SAFETY: the kernel filled the context.
    let mut context = unsafe { Context::from_ucontext(&ucontext) };
    context.rip = return_address;
    context.rsp = caller_rsp;
    // SAFETY: the caller passed a writable CONTEXT.
    unsafe { *out = context };
}

/// `RtlUnwind`: the target frame and termination handlers of a non-local
/// exit are not walked; the dispatcher that called us already has the
/// record. Documented no-op.
unsafe extern "win64" fn RtlUnwind(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _record: *mut ExceptionRecord,
    _return_value: *mut c_void,
) {
}

/// `RtlUnwindEx`: as [`RtlUnwind`], plus the continuation context, which is
/// left for the caller's handler to resume.
unsafe extern "win64" fn RtlUnwindEx(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _record: *mut ExceptionRecord,
    _return_value: *mut c_void,
    _context: *mut Context,
    _history: *mut c_void,
) {
}

/// `RtlCaptureStackBackTrace`: host return addresses (the frames include the
/// thunks that entered this build); hashed the way RtlCaptureStackBackTrace
/// hashes them.
unsafe extern "win64" fn RtlCaptureStackBackTrace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    const MAX_FRAMES: usize = 128;
    let mut buffer = [ptr::null_mut::<c_void>(); MAX_FRAMES];
    // SAFETY: `backtrace` fills at most MAX_FRAMES entries in our buffer.
    let captured = unsafe { libc::backtrace(buffer.as_mut_ptr(), MAX_FRAMES as c_int) };
    let captured = (captured.max(0) as usize).min(MAX_FRAMES);
    let skip = (frames_to_skip as usize).saturating_add(1);
    let count = captured
        .saturating_sub(skip)
        .min(frames_to_capture as usize)
        .min(MAX_FRAMES);
    let mut hash = 0u32;
    for index in 0..count {
        let frame = buffer[skip + index];
        if !back_trace.is_null() {
            // SAFETY: the caller provided room for `frames_to_capture`.
            unsafe { *back_trace.add(index) = frame };
        }
        hash = hash.rotate_right(1).wrapping_add(frame as u32);
    }
    if !back_trace_hash.is_null() {
        // SAFETY: the caller passed a writable out-parameter.
        unsafe { *back_trace_hash = hash };
    }
    count as u16
}

// ---------------------------------------------------------------------
// setjmp/longjmp, with the x64 `_JUMP_BUFFER` layout MSVC uses.
// ---------------------------------------------------------------------

// `_JUMP_BUFFER` (x64):
//   0x00 Frame, 0x08 Rbx, 0x10 Rsp, 0x18 Rbp, 0x20 Rsi, 0x28 Rdi,
//   0x30 R12, 0x38 R13, 0x40 R14, 0x48 R15, 0x50 Rip,
//   0x58 MxCsr, 0x5C FpCsr, 0x5E Spare, 0x60..0x100 Xmm6..Xmm15.
const JB_FRAME: usize = 0x00;
const JB_RBX: usize = 0x08;
const JB_RSP: usize = 0x10;
const JB_RBP: usize = 0x18;
const JB_RSI: usize = 0x20;
const JB_RDI: usize = 0x28;
const JB_R12: usize = 0x30;
const JB_R13: usize = 0x38;
const JB_R14: usize = 0x40;
const JB_R15: usize = 0x48;
const JB_RIP: usize = 0x50;
const JB_MXCSR: usize = 0x58;
const JB_FPCSR: usize = 0x5C;
const JB_SPARE: usize = 0x5E;
const JB_XMM6: usize = 0x60;

/// `__intrinsic_setjmp`: capture the Win64 non-volatile state, return 0.
#[unsafe(naked)]
unsafe extern "win64" fn __intrinsic_setjmp(_buffer: *mut u8) -> i32 {
    core::arch::naked_asm!(
        "mov [rcx + {frame}], rbp",
        "mov [rcx + {rbx}], rbx",
        "lea rax, [rsp + 8]",
        "mov [rcx + {rsp}], rax",
        "mov [rcx + {rbp}], rbp",
        "mov [rcx + {rsi}], rsi",
        "mov [rcx + {rdi}], rdi",
        "mov [rcx + {r12}], r12",
        "mov [rcx + {r13}], r13",
        "mov [rcx + {r14}], r14",
        "mov [rcx + {r15}], r15",
        "mov rax, [rsp]",
        "mov [rcx + {rip}], rax",
        "stmxcsr [rcx + {mxcsr}]",
        "fnstcw [rcx + {fpcsr}]",
        "mov word ptr [rcx + {spare}], 0",
        "movdqu [rcx + {xmm6} + 0x00], xmm6",
        "movdqu [rcx + {xmm6} + 0x10], xmm7",
        "movdqu [rcx + {xmm6} + 0x20], xmm8",
        "movdqu [rcx + {xmm6} + 0x30], xmm9",
        "movdqu [rcx + {xmm6} + 0x40], xmm10",
        "movdqu [rcx + {xmm6} + 0x50], xmm11",
        "movdqu [rcx + {xmm6} + 0x60], xmm12",
        "movdqu [rcx + {xmm6} + 0x70], xmm13",
        "movdqu [rcx + {xmm6} + 0x80], xmm14",
        "movdqu [rcx + {xmm6} + 0x90], xmm15",
        "xor eax, eax",
        "ret",
        frame = const JB_FRAME,
        rbx = const JB_RBX,
        rsp = const JB_RSP,
        rbp = const JB_RBP,
        rsi = const JB_RSI,
        rdi = const JB_RDI,
        r12 = const JB_R12,
        r13 = const JB_R13,
        r14 = const JB_R14,
        r15 = const JB_R15,
        rip = const JB_RIP,
        mxcsr = const JB_MXCSR,
        fpcsr = const JB_FPCSR,
        spare = const JB_SPARE,
        xmm6 = const JB_XMM6,
    );
}

/// `longjmp`: restore the state saved by [`__intrinsic_setjmp`] and resume
/// at its return address, making it return `value` (or 1 when zero).
#[unsafe(naked)]
unsafe extern "win64" fn longjmp(_buffer: *const u8, _value: i32) {
    core::arch::naked_asm!(
        "mov eax, edx",
        "test eax, eax",
        "jnz 1f",
        "mov eax, 1",
        "1:",
        "ldmxcsr [rcx + {mxcsr}]",
        "fldcw [rcx + {fpcsr}]",
        "movdqu xmm6, [rcx + {xmm6} + 0x00]",
        "movdqu xmm7, [rcx + {xmm6} + 0x10]",
        "movdqu xmm8, [rcx + {xmm6} + 0x20]",
        "movdqu xmm9, [rcx + {xmm6} + 0x30]",
        "movdqu xmm10, [rcx + {xmm6} + 0x40]",
        "movdqu xmm11, [rcx + {xmm6} + 0x50]",
        "movdqu xmm12, [rcx + {xmm6} + 0x60]",
        "movdqu xmm13, [rcx + {xmm6} + 0x70]",
        "movdqu xmm14, [rcx + {xmm6} + 0x80]",
        "movdqu xmm15, [rcx + {xmm6} + 0x90]",
        "mov rbx, [rcx + {rbx}]",
        "mov rbp, [rcx + {rbp}]",
        "mov rsi, [rcx + {rsi}]",
        "mov rdi, [rcx + {rdi}]",
        "mov r12, [rcx + {r12}]",
        "mov r13, [rcx + {r13}]",
        "mov r14, [rcx + {r14}]",
        "mov r15, [rcx + {r15}]",
        "mov r11, [rcx + {rip}]",
        "mov rsp, [rcx + {rsp}]",
        "jmp r11",
        rbx = const JB_RBX,
        rsp = const JB_RSP,
        rbp = const JB_RBP,
        rsi = const JB_RSI,
        rdi = const JB_RDI,
        r12 = const JB_R12,
        r13 = const JB_R13,
        r14 = const JB_R14,
        r15 = const JB_R15,
        rip = const JB_RIP,
        mxcsr = const JB_MXCSR,
        fpcsr = const JB_FPCSR,
        xmm6 = const JB_XMM6,
    );
}

// ---------------------------------------------------------------------
// C string/memory routines with the Win64 argument registers.
// ---------------------------------------------------------------------

unsafe extern "win64" fn memcpy(
    destination: *mut c_void,
    source: *const c_void,
    count: usize,
) -> *mut c_void {
    if count != 0 && !destination.is_null() && !source.is_null() {
        // SAFETY: the caller promised `count` readable/writable bytes.
        unsafe { ptr::copy_nonoverlapping(source.cast::<u8>(), destination.cast::<u8>(), count) };
    }
    destination
}

unsafe extern "win64" fn memmove(
    destination: *mut c_void,
    source: *const c_void,
    count: usize,
) -> *mut c_void {
    if count != 0 && !destination.is_null() && !source.is_null() {
        // SAFETY: as above; `copy` handles overlap.
        unsafe { ptr::copy(source.cast::<u8>(), destination.cast::<u8>(), count) };
    }
    destination
}

unsafe extern "win64" fn memset(
    destination: *mut c_void,
    value: c_int,
    count: usize,
) -> *mut c_void {
    if count != 0 && !destination.is_null() {
        // SAFETY: the caller promised `count` writable bytes.
        unsafe { ptr::write_bytes(destination.cast::<u8>(), value as u8, count) };
    }
    destination
}

unsafe extern "win64" fn memcmp(left: *const c_void, right: *const c_void, count: usize) -> c_int {
    if count == 0 {
        return 0;
    }
    if left.is_null() || right.is_null() {
        return (left as isize).cmp(&(right as isize)) as c_int;
    }
    // SAFETY: the caller promised `count` readable bytes on both sides.
    let a = unsafe { core::slice::from_raw_parts(left.cast::<u8>(), count) };
    // SAFETY: as above.
    let b = unsafe { core::slice::from_raw_parts(right.cast::<u8>(), count) };
    match a.cmp(b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "win64" fn memchr(memory: *const c_void, value: c_int, count: usize) -> *mut c_void {
    if memory.is_null() || count == 0 {
        return ptr::null_mut();
    }
    // SAFETY: the caller promised `count` readable bytes.
    let bytes = unsafe { core::slice::from_raw_parts(memory.cast::<u8>(), count) };
    match bytes.iter().position(|byte| *byte == value as u8) {
        // SAFETY: the index is in bounds, so this is `memory + index`.
        Some(index) => unsafe { memory.cast::<u8>().cast_mut().add(index) }.cast(),
        None => ptr::null_mut(),
    }
}

unsafe extern "win64" fn strchr(text: *const c_char, value: c_int) -> *mut c_char {
    if text.is_null() {
        return ptr::null_mut();
    }
    let mut current = text;
    loop {
        // SAFETY: the caller promised a NUL-terminated string.
        let byte = unsafe { *current };
        if byte == value as c_char {
            return current.cast_mut();
        }
        if byte == 0 {
            return ptr::null_mut();
        }
        // SAFETY: still inside the string (we stopped at its NUL).
        current = unsafe { current.add(1) };
    }
}

unsafe extern "win64" fn strrchr(text: *const c_char, value: c_int) -> *mut c_char {
    if text.is_null() {
        return ptr::null_mut();
    }
    let mut found = ptr::null_mut();
    let mut current = text;
    loop {
        // SAFETY: the caller promised a NUL-terminated string.
        let byte = unsafe { *current };
        if byte == value as c_char {
            found = current.cast_mut();
        }
        if byte == 0 {
            return found;
        }
        // SAFETY: still inside the string.
        current = unsafe { current.add(1) };
    }
}

unsafe extern "win64" fn strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char {
    if haystack.is_null() || needle.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: both are NUL-terminated strings per the caller.
    if unsafe { *needle } == 0 {
        return haystack.cast_mut();
    }
    let mut start = haystack;
    loop {
        // SAFETY: `start` is inside the haystack.
        if unsafe { *start } == 0 {
            return ptr::null_mut();
        }
        let mut a = start;
        let mut b = needle;
        loop {
            // SAFETY: `b` has not passed its NUL; `a` not past the haystack's
            // NUL either (checked by `*a != 0` before advancing beyond).
            let left = unsafe { *a };
            let right = unsafe { *b };
            if right == 0 {
                return start.cast_mut();
            }
            if left != right {
                break;
            }
            a = unsafe { a.add(1) };
            b = unsafe { b.add(1) };
        }
        start = unsafe { start.add(1) };
    }
}

unsafe extern "win64" fn wcsrchr(text: *const u16, value: u16) -> *mut u16 {
    if text.is_null() {
        return ptr::null_mut();
    }
    let mut found = ptr::null_mut();
    let mut current = text;
    loop {
        // SAFETY: the caller promised a NUL-terminated wide string.
        let unit = unsafe { *current };
        if unit == value {
            found = current.cast_mut();
        }
        if unit == 0 {
            return found;
        }
        // SAFETY: still inside the string.
        current = unsafe { current.add(1) };
    }
}

// ---------------------------------------------------------------------
// Security cookies and CFG guards.
// ---------------------------------------------------------------------

static SECURITY_COOKIE: AtomicU64 = AtomicU64::new(0);
static SECURITY_COOKIE_COMPLEMENT: AtomicU64 = AtomicU64::new(0);

fn initial_cookie() -> u64 {
    let mut bytes = [0u8; 8];
    if urandom(&mut bytes) {
        let cookie = u64::from_ne_bytes(bytes);
        if cookie != 0 && cookie != 0x2B99_2DDF_A232 {
            return cookie;
        }
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let place = &SECURITY_COOKIE as *const _ as usize as u64;
    let mut mixed = now ^ place.rotate_left(17) ^ (std::process::id() as u64) << 32;
    mixed ^= mixed >> 30;
    mixed = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed ^= mixed >> 27;
    mixed = mixed.wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^= mixed >> 31;
    if mixed == 0 { 0x2B99_2DDF_A232 } else { mixed }
}

/// Fills `bytes` from the host entropy source; false when it is unavailable.
pub(crate) fn urandom(bytes: &mut [u8]) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open("/dev/urandom") else {
        return false;
    };
    file.read_exact(bytes).is_ok()
}

/// `__security_init_cookie`: install the process cookie once.
unsafe extern "win64" fn security_init_cookie() {
    if SECURITY_COOKIE.load(Ordering::Relaxed) == 0 {
        let cookie = initial_cookie();
        SECURITY_COOKIE.store(cookie, Ordering::Relaxed);
        SECURITY_COOKIE_COMPLEMENT.store(!cookie, Ordering::Relaxed);
    }
}

/// `__security_check_cookie`: compare the caller's cookie with ours.
unsafe extern "win64" fn security_check_cookie(cookie: usize) {
    if SECURITY_COOKIE.load(Ordering::Relaxed) == 0 {
        // SAFETY: installing the cookie is safe on any thread.
        unsafe { security_init_cookie() };
    }
    if cookie as u64 != SECURITY_COOKIE.load(Ordering::Relaxed) {
        // SAFETY: reporting ends the process.
        unsafe { report_gsfailure(cookie) };
    }
}

/// `__report_gsfailure`: the stack cookie was overwritten.
unsafe extern "win64" fn report_gsfailure(_cookie: usize) {
    abort_with("vcruntime140: __report_gsfailure: stack buffer overrun detected");
}

/// `_guard_check_icall`: CFG validation is not modelled; the call proceeds.
unsafe extern "win64" fn guard_check_icall(_target: usize) {}

/// `_guard_dispatch_icall`: tail-call the validated target.
#[unsafe(naked)]
unsafe extern "win64" fn guard_dispatch_icall(_target: usize) {
    core::arch::naked_asm!("jmp rcx");
}

/// `__chkstk`: probe each page of a large stack allocation so the Linux
/// guard page (and the growable stack) is touched in order. Leaves RAX
/// (the size) intact, as MSVC's callers subtract it afterwards.
#[unsafe(naked)]
unsafe extern "win64" fn __chkstk() {
    core::arch::naked_asm!(
        "cmp rax, 0x1000",
        "jb 3f",
        "mov r10, rsp",
        "sub r10, rax",
        "lea r11, [rsp - 0x1000]",
        "1:",
        "test byte ptr [r11], 0",
        "cmp r11, r10",
        "jbe 2f",
        "sub r11, 0x1000",
        "jmp 1b",
        "2:",
        "test byte ptr [r10], 0",
        "3:",
        "ret",
    );
}

// ---------------------------------------------------------------------
// Termination paths.
// ---------------------------------------------------------------------

static PURE_CALL_HANDLER: AtomicUsize = AtomicUsize::new(0);

/// `_purecall`: a pure virtual function was called.
unsafe extern "win64" fn purecall() {
    let handler = PURE_CALL_HANDLER.load(Ordering::Relaxed);
    if handler != 0 {
        // SAFETY: the handler was installed with this signature.
        let handler: unsafe extern "win64" fn() = unsafe { core::mem::transmute(handler) };
        unsafe { handler() };
    }
    abort_with("vcruntime140: _purecall: pure virtual function called");
}

/// `_set_purecall_handler`: install and return the previous handler.
unsafe extern "win64" fn set_purecall_handler(handler: usize) -> usize {
    PURE_CALL_HANDLER.swap(handler, Ordering::Relaxed)
}

/// `__std_terminate`: `std::terminate` reached through the std exception
/// machinery.
unsafe extern "win64" fn std_terminate() {
    abort_with("vcruntime140: std::terminate called");
}

/// `terminate`: the CRT's terminate entry point.
unsafe extern "win64" fn terminate() {
    abort_with("vcruntime140: terminate called");
}

/// `_invoke_watson`: the CRT's invalid-parameter death path.
unsafe extern "win64" fn invoke_watson(
    _expression: *const u16,
    _function: *const u16,
    _file: *const u16,
    _line: u32,
    _reserved: usize,
) {
    abort_with("vcruntime140: _invoke_watson: invalid parameter");
}

/// `abort`: Microsoft's abort exits with code 3 (via `_exit`, not a signal).
unsafe extern "win64" fn abort() {
    abort_with("vcruntime140: abort called");
}

// ---------------------------------------------------------------------
// std::exception data helpers and type_info.
// ---------------------------------------------------------------------

/// `__std_exception_data`: the `what()` text and whether we allocated it.
#[repr(C)]
struct StdExceptionData {
    what: *const c_char,
    do_free: bool,
}

/// `__std_exception_copy`: copy the what() string into an owned buffer.
unsafe extern "win64" fn std_exception_copy(
    from: *const StdExceptionData,
    to: *mut StdExceptionData,
) {
    if to.is_null() {
        return;
    }
    let mut what: *const c_char = ptr::null();
    let mut do_free = false;
    if !from.is_null() {
        // SAFETY: the caller passed a readable `__std_exception_data`.
        let source = unsafe { &*from };
        if !source.what.is_null() {
            // SAFETY: `what` is a NUL-terminated string.
            let length = unsafe { libc::strlen(source.what) } + 1;
            // SAFETY: a plain allocation of `length` bytes.
            let memory = unsafe { libc::malloc(length) }.cast::<c_char>();
            if !memory.is_null() {
                // SAFETY: both buffers have `length` usable bytes.
                unsafe { ptr::copy_nonoverlapping(source.what, memory, length) };
                what = memory;
                do_free = true;
            }
        }
    }
    // SAFETY: the caller passed a writable output struct.
    unsafe { *to = StdExceptionData { what, do_free } };
}

/// `__std_exception_destroy`: release the copied what() string.
unsafe extern "win64" fn std_exception_destroy(data: *mut StdExceptionData) {
    if data.is_null() {
        return;
    }
    // SAFETY: the caller passed a readable/writable struct.
    let exception = unsafe { &mut *data };
    if exception.do_free && !exception.what.is_null() {
        // SAFETY: `what` was allocated by `std_exception_copy` with malloc.
        unsafe { libc::free(exception.what.cast_mut().cast()) };
    }
    exception.what = ptr::null();
    exception.do_free = false;
}

/// `__std_type_info_compare`: compare the decorated names of two
/// `__std_type_info_data` objects (the leading `.` is not compared).
/// One node of the CRT's type-info name list: `{ _Next, _MemPtr }` as
/// `__type_info_node` is laid out on x64 (the name string is `_MemPtr`).
#[repr(C)]
struct TypeInfoNode {
    next: *mut TypeInfoNode,
    name: *mut c_void,
}

/// `void __std_type_info_destroy_list(__type_info_node *list)`: releases
/// each `type_info` name and its node at process exit, as the CRT does.
///
/// # Safety
/// `list` must be the CRT's linked list (or null).
unsafe extern "win64" fn std_type_info_destroy_list(list: *mut TypeInfoNode) {
    let mut node = list;
    while !node.is_null() {
        // SAFETY: a node the CRT allocated; its `next` is read before free.
        let next = unsafe { (*node).next };
        let name = unsafe { (*node).name };
        if !name.is_null() {
            // SAFETY: the name came from this heap and is not used after.
            unsafe { libc::free(name) };
        }
        // SAFETY: the node itself came from this heap.
        unsafe { libc::free(node.cast()) };
        node = next;
    }
}

unsafe extern "win64" fn std_type_info_compare(left: *const c_void, right: *const c_void) -> c_int {
    if left == right {
        return 0;
    }
    if left.is_null() {
        return -1;
    }
    if right.is_null() {
        return 1;
    }
    // SAFETY: each `__std_type_info_data` begins with the decorated name.
    let left_name = unsafe { *(left as *const *const c_char) };
    // SAFETY: as above.
    let right_name = unsafe { *(right as *const *const c_char) };
    if left_name.is_null() || right_name.is_null() {
        return (left_name as isize).cmp(&(right_name as isize)) as c_int;
    }
    // SAFETY: both names are NUL-terminated; the first character ('.') is
    // skipped, as vcruntime does.
    unsafe { libc::strcmp(left_name.add(1), right_name.add(1)) }
}

/// The inline name of an MSVC `_TypeDescriptor` (vtable, spare, `name[]`).
const TYPE_DESCRIPTOR_NAME: usize = 0x10;

fn descriptor_name(descriptor: *const c_void) -> *const c_char {
    if descriptor.is_null() {
        return ptr::null();
    }
    // SAFETY: the descriptor's name array starts at offset 0x10.
    unsafe {
        descriptor
            .cast::<u8>()
            .add(TYPE_DESCRIPTOR_NAME)
            .cast::<c_char>()
    }
}

/// `__RTDynamicCast`: `dynamic_cast` for the title. Without the full MSVC
/// RTTI graph only the identity cast is answered; anything else is null for
/// a pointer cast and a diagnosable abort for a reference cast (where the
/// standard requires `std::bad_cast`, which this build cannot throw).
unsafe extern "win64" fn rt_dynamic_cast(
    pointer: *mut c_void,
    _vfdelta: isize,
    source: *mut c_void,
    target: *mut c_void,
    is_reference: i32,
) -> *mut c_void {
    if pointer.is_null() {
        return ptr::null_mut();
    }
    let same = source == target
        || (!source.is_null()
            && !target.is_null()
            && unsafe { libc::strcmp(descriptor_name(source), descriptor_name(target)) == 0 });
    if same {
        return pointer;
    }
    if is_reference != 0 {
        abort_with(
            "vcruntime140: __RTDynamicCast: reference dynamic_cast failed; \
             std::bad_cast cannot be thrown (no C++ catch dispatch)",
        );
    }
    ptr::null_mut()
}

// ---------------------------------------------------------------------
// CRT start-up: initterm and the onexit table.
// ---------------------------------------------------------------------

/// `_PVFV`: an initializer that returns void.
type InitFn = Option<unsafe extern "win64" fn()>;
/// `_PIFV`: an initializer that returns a status.
type InitFnE = Option<unsafe extern "win64" fn() -> c_int>;
/// `_onexit_t`: an atexit callback.
type OnexitFn = Option<unsafe extern "win64" fn() -> c_int>;

/// `_onexit_table_t`: three cursors into a growable array of callbacks.
#[repr(C)]
struct OnexitTable {
    first: *mut OnexitFn,
    last: *mut OnexitFn,
    end: *mut OnexitFn,
}

/// `_initterm`: call the initializers up to the first null entry.
unsafe extern "win64" fn initterm(mut begin: *mut InitFn, end: *mut InitFn) {
    while (begin as usize) < (end as usize) {
        // SAFETY: the caller passed a range of readable function pointers.
        let function = unsafe { *begin };
        let Some(function) = function else {
            return;
        };
        // SAFETY: an initializer with the CRT's signature.
        unsafe { function() };
        // SAFETY: still inside the caller's range.
        begin = unsafe { begin.add(1) };
    }
}

/// `_initterm_e`: as [`initterm`], stopping on the first nonzero result.
unsafe extern "win64" fn initterm_e(mut begin: *mut InitFnE, end: *mut InitFnE) -> c_int {
    while (begin as usize) < (end as usize) {
        // SAFETY: the caller passed a range of readable function pointers.
        let function = unsafe { *begin };
        let Some(function) = function else {
            return 0;
        };
        // SAFETY: an initializer with the CRT's signature.
        let result = unsafe { function() };
        if result != 0 {
            return result;
        }
        // SAFETY: still inside the caller's range.
        begin = unsafe { begin.add(1) };
    }
    0
}

/// `_initialize_onexit_table`: empty the table without running it.
unsafe extern "win64" fn initialize_onexit_table(table: *mut OnexitTable) -> c_int {
    if table.is_null() {
        return -1;
    }
    // SAFETY: the caller passed a writable table.
    unsafe {
        (*table).first = ptr::null_mut();
        (*table).last = ptr::null_mut();
        (*table).end = ptr::null_mut();
    }
    0
}

/// `_register_onexit_function`: append a callback, growing the table.
unsafe extern "win64" fn register_onexit_function(
    table: *mut OnexitTable,
    function: OnexitFn,
) -> c_int {
    if table.is_null() || function.is_none() {
        return -1;
    }
    // SAFETY: the caller passed a writable table.
    let table_ref = unsafe { &mut *table };
    if table_ref.first.is_null() || table_ref.last.is_null() || table_ref.end.is_null() {
        const INITIAL: usize = 32;
        // SAFETY: allocate a zeroed block of INITIAL pointers.
        let block =
            unsafe { libc::calloc(INITIAL, core::mem::size_of::<OnexitFn>()).cast::<OnexitFn>() };
        if block.is_null() {
            return -1;
        }
        table_ref.first = block;
        table_ref.last = block;
        // SAFETY: `block` has INITIAL slots.
        table_ref.end = unsafe { block.add(INITIAL) };
    } else if table_ref.last == table_ref.end {
        let capacity =
            (table_ref.end as usize - table_ref.first as usize) / core::mem::size_of::<OnexitFn>();
        let doubled = capacity.saturating_mul(2).max(1);
        // SAFETY: reallocate the block this table owns.
        let block = unsafe {
            libc::realloc(
                table_ref.first.cast(),
                doubled * core::mem::size_of::<OnexitFn>(),
            )
            .cast::<OnexitFn>()
        };
        if block.is_null() {
            return -1;
        }
        table_ref.first = block;
        // SAFETY: the first `capacity` slots are still populated.
        table_ref.last = unsafe { block.add(capacity) };
        // SAFETY: the block now has `doubled` slots.
        table_ref.end = unsafe { block.add(doubled) };
    }
    // SAFETY: `last` points at a free slot.
    unsafe { *table_ref.last = function };
    // SAFETY: as above.
    table_ref.last = unsafe { table_ref.last.add(1) };
    0
}

/// `_execute_onexit_table`: run the callbacks in reverse order, then empty
/// the table.
unsafe extern "win64" fn execute_onexit_table(table: *mut OnexitTable) -> c_int {
    if table.is_null() {
        return -1;
    }
    // SAFETY: the caller passed a readable/writable table.
    let table_ref = unsafe { &mut *table };
    if table_ref.first.is_null() || table_ref.last.is_null() {
        return 0;
    }
    let mut cursor = table_ref.last;
    while (cursor as usize) > (table_ref.first as usize) {
        // SAFETY: cursor is inside the block and moves down by one.
        cursor = unsafe { cursor.sub(1) };
        // SAFETY: the slot is an initialized callback or null.
        if let Some(function) = unsafe { *cursor } {
            // SAFETY: a callback registered with the CRT's signature.
            unsafe { function() };
        }
    }
    table_ref.last = table_ref.first;
    0
}

// ---------------------------------------------------------------------
// CRT process globals.
// ---------------------------------------------------------------------

static APP_TYPE: AtomicUsize = AtomicUsize::new(0);
static USER_MATHERR: AtomicUsize = AtomicUsize::new(0);

/// `_set_app_type`: 1 for console, 2 for GUI; remembered for diagnostics.
unsafe extern "win64" fn set_app_type(kind: u32) {
    APP_TYPE.store(kind as usize, Ordering::Relaxed);
}

/// `_setusermatherr`: install (and ignore) the floating-point error handler.
unsafe extern "win64" fn setusermatherr(handler: usize) {
    USER_MATHERR.store(handler, Ordering::Relaxed);
}

/// `_configure_narrow_argv`: the host already has the command line.
unsafe extern "win64" fn configure_narrow_argv(_mode: c_int) -> c_int {
    0
}

/// `_configure_wide_argv`: as above.
unsafe extern "win64" fn configure_wide_argv(_mode: c_int) -> c_int {
    0
}

static mut ARGC: c_int = 0;
static mut ARGV_STORAGE: [*mut c_char; 1] = [ptr::null_mut(); 1];
static mut ARGV_POINTER: *mut *mut c_char = ptr::null_mut();
static mut ENVIRON_STORAGE: [*mut c_char; 1] = [ptr::null_mut(); 1];
static mut ENVIRON_POINTER: *mut *mut c_char = ptr::null_mut();

/// `__p___argc`: the CRT's argc cell.
unsafe extern "win64" fn p_argc() -> *mut c_int {
    &raw mut ARGC
}

/// `__p___argv`: a pointer to the CRT's argv pointer (empty: no host
/// command line is exposed to the title).
unsafe extern "win64" fn p_argv() -> *mut *mut *mut c_char {
    unsafe {
        if ARGV_POINTER.is_null() {
            ARGV_POINTER = (&raw mut ARGV_STORAGE).cast::<*mut c_char>();
        }
        &raw mut ARGV_POINTER
    }
}

/// `__p__environ`: a pointer to the CRT's environment pointer.
unsafe extern "win64" fn p_environ() -> *mut *mut *mut c_char {
    unsafe {
        if ENVIRON_POINTER.is_null() {
            ENVIRON_POINTER = (&raw mut ENVIRON_STORAGE).cast::<*mut c_char>();
        }
        &raw mut ENVIRON_POINTER
    }
}

/// `_get_initial_narrow_environment`: the empty environment array.
unsafe extern "win64" fn get_initial_narrow_environment() -> *mut *mut c_char {
    (&raw mut ARGV_STORAGE).cast::<*mut c_char>()
}

// ---------------------------------------------------------------------
// std::exception_ptr (`__ExceptionPtr*`), over a ref-counted wrapper.
// ---------------------------------------------------------------------

/// A held exception: the wrapper's refcount and what it refers to.
#[repr(C)]
struct HeldException {
    references: AtomicUsize,
    exception_object: *mut c_void,
    throw_info: *const c_void,
    code: u32,
    number_parameters: u32,
    information: [u64; 15],
}

impl HeldException {
    fn new(exception_object: *mut c_void, throw_info: *const c_void) -> *mut HeldException {
        let held = Box::new(HeldException {
            references: AtomicUsize::new(1),
            exception_object,
            throw_info,
            code: CXX_EXCEPTION_CODE,
            number_parameters: 3,
            information: [
                CXX_EXCEPTION_MAGIC,
                exception_object as u64,
                throw_info as u64,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
        });
        Box::into_raw(held)
    }
}

fn acquire(held: *mut HeldException) {
    if !held.is_null() {
        // SAFETY: a live `HeldException` allocated by `HeldException::new`.
        unsafe { (*held).references.fetch_add(1, Ordering::Relaxed) };
    }
}

fn release(held: *mut HeldException) {
    if held.is_null() {
        return;
    }
    // SAFETY: a live `HeldException` allocated by `HeldException::new`.
    let previous = unsafe { (*held).references.fetch_sub(1, Ordering::AcqRel) };
    if previous == 1 {
        // SAFETY: the last reference; reclaim the box.
        drop(unsafe { Box::from_raw(held) });
    }
}

fn store_exception_ptr(slot: *mut *mut HeldException, held: *mut HeldException) {
    if slot.is_null() {
        return;
    }
    // SAFETY: the caller passed a writable exception_ptr cell.
    let previous = unsafe { *slot };
    unsafe { *slot = held };
    release(previous);
}

/// `__ExceptionPtrCreate`: an empty `exception_ptr`.
unsafe extern "win64" fn exception_ptr_create(slot: *mut *mut HeldException) {
    if !slot.is_null() {
        // SAFETY: writable cell.
        unsafe { *slot = ptr::null_mut() };
    }
}

/// `__ExceptionPtrDestroy`: drop the reference.
unsafe extern "win64" fn exception_ptr_destroy(slot: *mut *mut HeldException) {
    if slot.is_null() {
        return;
    }
    // SAFETY: readable/writable cell.
    let held = unsafe { *slot };
    release(held);
    // SAFETY: as above.
    unsafe { *slot = ptr::null_mut() };
}

/// `__ExceptionPtrCopy`: share the source's exception.
unsafe extern "win64" fn exception_ptr_copy(
    destination: *mut *mut HeldException,
    source: *const *mut HeldException,
) {
    if destination.is_null() || source.is_null() {
        return;
    }
    // SAFETY: readable source cell.
    let held = unsafe { *source };
    acquire(held);
    store_exception_ptr(destination, held);
}

/// `__ExceptionPtrAssign`: as [`exception_ptr_copy`] (the CRT name used by
/// `operator=`).
unsafe extern "win64" fn exception_ptr_assign(
    destination: *mut *mut HeldException,
    source: *const *mut HeldException,
) {
    // SAFETY: forwarded to the copy helper with the same contract.
    unsafe { exception_ptr_copy(destination, source) };
}

/// `__ExceptionPtrCopyException`: capture a raw exception object and its
/// `_ThrowInfo`.
unsafe extern "win64" fn exception_ptr_copy_exception(
    destination: *mut *mut HeldException,
    exception_object: *mut c_void,
    throw_info: *const c_void,
) {
    let held = HeldException::new(exception_object, throw_info);
    store_exception_ptr(destination, held);
}

/// `__ExceptionPtrCurrentException`: capture the thread's in-flight throw.
unsafe extern "win64" fn exception_ptr_current_exception(slot: *mut *mut HeldException) {
    let object = current_exception_pointer();
    if object.is_null() {
        store_exception_ptr(slot, ptr::null_mut());
        return;
    }
    let held = HeldException::new(object, current_exception_context());
    store_exception_ptr(slot, held);
}

/// `__ExceptionPtrToBool`: whether the ptr refers to an exception.
unsafe extern "win64" fn exception_ptr_to_bool(slot: *const *mut HeldException) -> bool {
    !slot.is_null() && unsafe { !(*slot).is_null() }
}

/// `__ExceptionPtrRethrow`: throw the held C++ exception again.
unsafe extern "win64" fn exception_ptr_rethrow(slot: *const *mut HeldException) {
    let held = if slot.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: readable cell.
        unsafe { *slot }
    };
    if held.is_null() {
        abort_with("msvcp140: __ExceptionPtrRethrow on an empty exception_ptr");
    }
    // SAFETY: a live held exception.
    let (object, info) = unsafe { ((*held).exception_object, (*held).throw_info) };
    if !raise_cxx_record(object, info) {
        abort_with("msvcp140: __ExceptionPtrRethrow: uncaught C++ exception, terminating");
    }
}

/// `__ExceptionPtrRethrowForeign`: rethrow a held foreign (SEH) record.
unsafe extern "win64" fn exception_ptr_rethrow_foreign(slot: *const *mut HeldException) {
    let held = if slot.is_null() {
        ptr::null_mut()
    } else {
        // SAFETY: readable cell.
        unsafe { *slot }
    };
    if held.is_null() {
        abort_with("msvcp140: __ExceptionPtrRethrowForeign on an empty exception_ptr");
    }
    // SAFETY: a live held exception.
    let record = unsafe { &*held };
    let mut exception = ExceptionRecord {
        exception_code: record.code,
        exception_flags: 0,
        number_parameters: record.number_parameters.min(15),
        ..ExceptionRecord::default()
    };
    exception.exception_information = record.information;
    if !larp_win64::seh::dispatch_software_exception(&mut exception) {
        abort_with("msvcp140: __ExceptionPtrRethrowForeign: unhandled foreign exception");
    }
}

// ---------------------------------------------------------------------
// Export table.
// ---------------------------------------------------------------------

/// The address of the export `name`: a vcruntime140 function or data object,
/// or (chained) the msvcp140 surface in [`msvcp`].
pub fn export(name: &str) -> Option<usize> {
    let address = match name {
        // Exceptions and the language handlers.
        "_CxxThrowException" | "__CxxThrowException" => CxxThrowException as *const () as usize,
        "__CxxFrameHandler3" | "__CxxFrameHandler4" | "__CxxFrameHandler" | "_CxxFrameHandler" => {
            CxxFrameHandler as *const () as usize
        }
        "__C_specific_handler" => C_specific_handler as *const () as usize,
        "__current_exception" => current_exception as *const () as usize,
        "__current_exception_context" => current_exception_context_value as *const () as usize,
        "_seh_filter_exe" | "_seh_filter_dll" => seh_filter as *const () as usize,

        // Win32/NT exception entry points.
        "RaiseException" => RaiseException as *const () as usize,
        "RtlRaiseException" => RtlRaiseException as *const () as usize,
        "RtlUnwind" => RtlUnwind as *const () as usize,
        "RtlUnwindEx" => RtlUnwindEx as *const () as usize,
        "RtlVirtualUnwind" => RtlVirtualUnwind as *const () as usize,
        "RtlLookupFunctionEntry" => RtlLookupFunctionEntry as *const () as usize,
        "RtlCaptureContext" => RtlCaptureContext as *const () as usize,
        "RtlCaptureStackBackTrace" => RtlCaptureStackBackTrace as *const () as usize,

        // setjmp/longjmp.
        "__intrinsic_setjmp" => __intrinsic_setjmp as *const () as usize,
        "longjmp" => longjmp as *const () as usize,

        // Bulk memory and strings (Win64 ABI wrappers around safe Rust).
        "memcpy" => memcpy as *const () as usize,
        "memmove" => memmove as *const () as usize,
        "memset" => memset as *const () as usize,
        "memcmp" => memcmp as *const () as usize,
        "memchr" => memchr as *const () as usize,
        "strchr" => strchr as *const () as usize,
        "strrchr" => strrchr as *const () as usize,
        "strstr" => strstr as *const () as usize,
        "wcsrchr" => wcsrchr as *const () as usize,

        // Termination.
        "_purecall" => purecall as *const () as usize,
        "_set_purecall_handler" => set_purecall_handler as *const () as usize,
        "__std_terminate" => std_terminate as *const () as usize,
        "terminate" => terminate as *const () as usize,
        "_invoke_watson" => invoke_watson as *const () as usize,
        "abort" => abort as *const () as usize,

        // std::exception / type_info helpers.
        "__std_exception_copy" => std_exception_copy as *const () as usize,
        "__std_exception_destroy" => std_exception_destroy as *const () as usize,
        "__std_type_info_compare" => std_type_info_compare as *const () as usize,
        "__std_type_info_destroy_list" => std_type_info_destroy_list as *const () as usize,
        "__RTDynamicCast" => rt_dynamic_cast as *const () as usize,

        // Security and CFG.
        "__security_init_cookie" => security_init_cookie as *const () as usize,
        "__security_check_cookie" => security_check_cookie as *const () as usize,
        "__security_cookie" => &SECURITY_COOKIE as *const _ as usize,
        "__security_cookie_complement" => &SECURITY_COOKIE_COMPLEMENT as *const _ as usize,
        "__report_gsfailure" => report_gsfailure as *const () as usize,
        "__GSHandlerCheck" | "__GSHandlerCheck_SEH" => gs_handler_check as *const () as usize,
        "_guard_check_icall" => guard_check_icall as *const () as usize,
        "_guard_dispatch_icall" => guard_dispatch_icall as *const () as usize,
        "__chkstk" | "_chkstk" => __chkstk as *const () as usize,

        // CRT start-up.
        "_initterm" => initterm as *const () as usize,
        "_initterm_e" => initterm_e as *const () as usize,
        "_initialize_onexit_table" => initialize_onexit_table as *const () as usize,
        "_register_onexit_function" => register_onexit_function as *const () as usize,
        "_execute_onexit_table" => execute_onexit_table as *const () as usize,
        "_set_app_type" => set_app_type as *const () as usize,
        "_setusermatherr" => setusermatherr as *const () as usize,
        "_configure_narrow_argv" => configure_narrow_argv as *const () as usize,
        "_configure_wide_argv" => configure_wide_argv as *const () as usize,
        "__p___argc" => p_argc as *const () as usize,
        "__p___argv" => p_argv as *const () as usize,
        "__p__environ" => p_environ as *const () as usize,
        "_get_initial_narrow_environment" => get_initial_narrow_environment as *const () as usize,

        // std::exception_ptr.
        "__ExceptionPtrCreate" => exception_ptr_create as *const () as usize,
        "__ExceptionPtrDestroy" => exception_ptr_destroy as *const () as usize,
        "__ExceptionPtrCopy" => exception_ptr_copy as *const () as usize,
        "__ExceptionPtrAssign" => exception_ptr_assign as *const () as usize,
        "__ExceptionPtrCopyException" => exception_ptr_copy_exception as *const () as usize,
        "__ExceptionPtrCurrentException" => exception_ptr_current_exception as *const () as usize,
        "__ExceptionPtrToBool" => exception_ptr_to_bool as *const () as usize,
        "__ExceptionPtrRethrow" => exception_ptr_rethrow as *const () as usize,
        "__ExceptionPtrRethrowForeign" => exception_ptr_rethrow_foreign as *const () as usize,

        // `_invalid_parameter` family: the CRT's non-returning report paths.
        "_invalid_parameter"
        | "_invalid_parameter_noinfo"
        | "_invalid_parameter_noinfo_noreturn" => invalid_parameter as *const () as usize,

        _ => return msvcp::export(name),
    };
    Some(address)
}

/// `_invalid_parameter`: report and die (the no-return flavour does not
/// come back; neither does this one, so both are one implementation).
unsafe extern "win64" fn invalid_parameter(
    _expression: *const u16,
    _function: *const u16,
    _file: *const u16,
    _line: u32,
    _reserved: usize,
) {
    abort_with("vcruntime140: _invalid_parameter: invalid parameter to a CRT function");
}
