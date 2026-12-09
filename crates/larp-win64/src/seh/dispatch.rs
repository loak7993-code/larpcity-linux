//! Exception dispatch: Linux signals in Windows shape.
//!
//! `SIGSEGV`, `SIGBUS`, `SIGILL` and `SIGFPE` are turned into the Windows
//! exception a title expects: a [`Context`] built from the signal's
//! `ucontext_t`, an [`ExceptionRecord`] with the matching exception code and
//! information (access violation read/write/execute and the fault address,
//! divide by zero, illegal instruction), and [`ExceptionPointers`] carrying
//! both.
//!
//! Handlers registered with [`add_vectored_exception_handler`] run in order
//! with the faulting frame, and then, if all of them return
//! [`EXCEPTION_CONTINUE_SEARCH`], with each caller context as the stack is
//! unwound through `.pdata` (see [`crate::seh::unwind`]). A handler returning
//! [`EXCEPTION_CONTINUE_EXECUTION`] resumes the (possibly modified) context.
//! If no handler takes the exception, the filter registered with
//! [`set_unhandled_exception_filter`] sees it; if that also declines, the
//! signal is re-raised with its default action.
//!
//! The signal handler runs on an alternate stack ([`install_for_thread`]
//! sets one up), so a stack overflow is still reportable.

use std::cell::Cell;
use std::ffi::c_void;
use std::io;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::seh::context::{
    Context, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_FLT_DIVIDE_BY_ZERO,
    EXCEPTION_FLT_INVALID_OPERATION, EXCEPTION_FLT_OVERFLOW, EXCEPTION_FLT_STACK_CHECK,
    EXCEPTION_FLT_UNDERFLOW, EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_IN_PAGE_ERROR,
    EXCEPTION_INT_DIVIDE_BY_ZERO, ExceptionPointers, ExceptionRecord,
};
use crate::seh::unwind::unwind_frame;

/// The handler wants the context (as it may have changed it) to resume.
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
/// The handler wants the next handler, or the next frame, to see it.
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// The handler found a handler for it (treated like a continue by the bridge).
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;

/// A vectored exception handler (`AddVectoredExceptionHandler`'s callback).
pub type VectoredHandler = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;

/// The top-level unhandled exception filter (`SetUnhandledExceptionFilter`'s).
pub type UnhandledExceptionFilter = unsafe extern "win64" fn(*mut ExceptionPointers) -> i32;

/// The most frames one fault is unwound through while handlers search.
const MAX_FRAMES: usize = 64;
/// Size of each thread's alternate signal stack.
const ALT_STACK: usize = 64 << 10;

static HANDLERS: Mutex<Vec<(usize, VectoredHandler)>> = Mutex::new(Vec::new());
static NEXT_TOKEN: AtomicUsize = AtomicUsize::new(1);
static UNHANDLED: Mutex<Option<UnhandledExceptionFilter>> = Mutex::new(None);

/// Why the signal bridge could not be set up.
#[derive(Debug, thiserror::Error)]
pub enum SehError {
    #[error("cannot install the signal handlers: {0}")]
    Install(io::Error),
    #[error("cannot allocate the alternate signal stack: {0}")]
    AltStack(io::Error),
}

/// Registers a vectored handler, first or last in the call order; returns
/// its token for [`remove_vectored_exception_handler`].
pub fn add_vectored_exception_handler(first: bool, handler: VectoredHandler) -> Option<usize> {
    let token = NEXT_TOKEN.fetch_add(1, Ordering::SeqCst);
    let mut handlers = HANDLERS.lock().unwrap_or_else(|e| e.into_inner());
    if first {
        handlers.insert(0, (token, handler));
    } else {
        handlers.push((token, handler));
    }
    Some(token)
}

/// Removes a handler by its token; returns whether it was there.
pub fn remove_vectored_exception_handler(token: usize) -> bool {
    let mut handlers = HANDLERS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = handlers.iter().position(|(t, _)| *t == token) else {
        return false;
    };
    handlers.remove(at);
    true
}

/// Installs the unhandled exception filter, returning the previous one.
pub fn set_unhandled_exception_filter(
    filter: UnhandledExceptionFilter,
) -> Option<UnhandledExceptionFilter> {
    let mut slot = UNHANDLED.lock().unwrap_or_else(|e| e.into_inner());
    slot.replace(filter)
}

/// Removes the unhandled exception filter, returning it.
pub fn clear_unhandled_exception_filter() -> Option<UnhandledExceptionFilter> {
    UNHANDLED.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// The handlers to run now, in order. From a signal handler the list may be
/// locked by the faulting thread itself; then it is skipped rather than
/// deadlocking.
fn snapshot_handlers() -> Vec<VectoredHandler> {
    match HANDLERS.try_lock() {
        Ok(handlers) => handlers.iter().map(|(_, handler)| *handler).collect(),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned
            .into_inner()
            .iter()
            .map(|(_, handler)| *handler)
            .collect(),
        Err(std::sync::TryLockError::WouldBlock) => Vec::new(),
    }
}

/// Installs the signal handlers for the process (once); every thread that
/// may fault also needs [`install_for_thread`]'s alternate stack.
pub fn install_process_handlers() -> Result<(), SehError> {
    static INSTALLED: OnceLock<i32> = OnceLock::new();
    let code = *INSTALLED.get_or_init(|| {
        // SAFETY: a zeroed sigaction is filled in before use, and the handler
        // has the `SA_SIGINFO` signature.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_fault as *const () as usize;
            action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK | libc::SA_NODEFER;
            libc::sigemptyset(&mut action.sa_mask);
            for signal in [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE] {
                if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                    return io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(libc::EINVAL);
                }
            }
            0
        }
    });
    if code == 0 {
        Ok(())
    } else {
        Err(SehError::Install(io::Error::from_raw_os_error(code)))
    }
}

/// An alternate signal stack for the calling thread; dropping it disables
/// the stack and releases it.
pub struct AltStack {
    memory: *mut u8,
    len: usize,
}

// Not `Send`: a signal stack belongs to the thread it was set on.

impl Drop for AltStack {
    fn drop(&mut self) {
        // SAFETY: disable this thread's alternate stack and unmap our own.
        unsafe {
            let disable = libc::stack_t {
                ss_sp: std::ptr::null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            };
            libc::sigaltstack(&disable, std::ptr::null_mut());
            libc::munmap(self.memory.cast(), self.len);
        }
    }
}

/// Installs the process's signal handlers (once) and an alternate signal
/// stack for the calling thread, so its faults can be handled even when its
/// own stack is exhausted.
pub fn install_for_thread() -> Result<AltStack, SehError> {
    install_process_handlers()?;
    // SAFETY: a fresh anonymous mapping, checked before use.
    let memory = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            ALT_STACK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if memory == libc::MAP_FAILED {
        return Err(SehError::AltStack(io::Error::last_os_error()));
    }
    let stack = libc::stack_t {
        ss_sp: memory,
        ss_flags: 0,
        ss_size: ALT_STACK,
    };
    // SAFETY: the mapping is ours and is released only when the guard drops.
    if unsafe { libc::sigaltstack(&stack, std::ptr::null_mut()) } != 0 {
        let error = io::Error::last_os_error();
        // SAFETY: the mapping made above.
        unsafe { libc::munmap(memory, ALT_STACK) };
        return Err(SehError::AltStack(error));
    }
    Ok(AltStack {
        memory: memory.cast(),
        len: ALT_STACK,
    })
}

thread_local! {
    /// Whether this thread is already inside the fault handler: a fault in
    /// it cannot be handled again.
    static IN_HANDLER: Cell<bool> = const { Cell::new(false) };
}

/// The signal handler: builds the Windows exception shape and dispatches it.
extern "C" fn on_fault(signal: libc::c_int, info: *mut libc::siginfo_t, ucontext: *mut c_void) {
    IN_HANDLER.with(|inside| {
        if inside.get() {
            // A fault while handling one: nothing safe is left to do.
            // SAFETY: restore the default action and take it.
            unsafe {
                libc::signal(signal, libc::SIG_DFL);
                libc::raise(signal);
            }
            // SAFETY: ends this process, which is already dying.
            unsafe { libc::_exit(128 + signal) };
        }
        inside.set(true);
        // SAFETY: the kernel passed the live signal frame of this thread.
        unsafe { handle(signal, info, ucontext) };
        inside.set(false);
    });
}

/// `SIGFPE` codes (`si_code`): the POSIX values (not exported by this
/// `libc` build).
const FPE_INTDIV: libc::c_int = 1;
const FPE_FLTDIV: libc::c_int = 3;
const FPE_FLTOVF: libc::c_int = 4;
const FPE_FLTUND: libc::c_int = 5;
const FPE_FLTINV: libc::c_int = 7;
const FPE_FLTSUB: libc::c_int = 8;

fn exception_record(
    signal: libc::c_int,
    info: *const libc::siginfo_t,
    context: &Context,
) -> ExceptionRecord {
    let mut record = ExceptionRecord {
        exception_address: context.rip as *mut c_void,
        ..ExceptionRecord::default()
    };
    // SAFETY: the kernel passed the siginfo of this signal.
    let (code, address) = unsafe {
        let code = if info.is_null() { 0 } else { (*info).si_code };
        let address = if info.is_null() {
            std::ptr::null_mut()
        } else {
            (*info).si_addr()
        };
        (code, address)
    };
    match signal {
        libc::SIGSEGV | libc::SIGBUS => {
            record.exception_code = if signal == libc::SIGBUS {
                EXCEPTION_IN_PAGE_ERROR
            } else {
                EXCEPTION_ACCESS_VIOLATION
            };
            record.number_parameters = 2;
            // [0] is the access kind (read/write/execute), refined from the
            // page-fault error code by the caller; [1] is the address.
            record.exception_information[0] = 0;
            record.exception_information[1] = address as u64;
        }
        libc::SIGILL => {
            record.exception_code = EXCEPTION_ILLEGAL_INSTRUCTION;
        }
        libc::SIGFPE => {
            record.exception_code = match code {
                FPE_INTDIV => EXCEPTION_INT_DIVIDE_BY_ZERO,
                FPE_FLTDIV => EXCEPTION_FLT_DIVIDE_BY_ZERO,
                FPE_FLTINV => EXCEPTION_FLT_INVALID_OPERATION,
                FPE_FLTOVF => EXCEPTION_FLT_OVERFLOW,
                FPE_FLTUND => EXCEPTION_FLT_UNDERFLOW,
                FPE_FLTSUB => EXCEPTION_FLT_STACK_CHECK,
                _ => EXCEPTION_INT_DIVIDE_BY_ZERO,
            };
        }
        _ => {
            record.exception_code = EXCEPTION_ACCESS_VIOLATION;
        }
    }
    record
}

/// The registers at the fault, the exception record and the dispatch walk.
///
/// # Safety
/// `ucontext` is the live signal frame of this thread.
unsafe fn handle(signal: libc::c_int, info: *mut libc::siginfo_t, ucontext: *mut c_void) {
    // SAFETY: forwarded from the caller.
    let uc = unsafe { &mut *ucontext.cast::<libc::ucontext_t>() };
    // SAFETY: as above; the kernel filled the context.
    let original = unsafe { Context::from_ucontext(uc) };
    let mut record = exception_record(signal, info, &original);
    if signal == libc::SIGSEGV || signal == libc::SIGBUS {
        // Refine read/write/execute from the page-fault error code.
        let error = uc.uc_mcontext.gregs[libc::REG_ERR as usize] as u64;
        record.exception_information[0] = if error & 0x10 != 0 {
            8 // execute
        } else if error & 0x2 != 0 {
            1 // write
        } else {
            0 // read
        };
    }
    let mut current = original;
    for _ in 0..MAX_FRAMES {
        let before = current;
        let mut pointers = ExceptionPointers {
            exception_record: &mut record,
            context_record: &mut current,
        };
        let handlers = snapshot_handlers();
        for handler in handlers {
            // SAFETY: the handler has the vectored exception signature and
            // gets the live exception and context.
            let code = unsafe { handler(&mut pointers) };
            if code == EXCEPTION_CONTINUE_EXECUTION {
                // SAFETY: the signal frame is live; the handler may have
                // changed the context.
                unsafe { current.write_ucontext(uc) };
                return;
            }
        }
        // Changes a searching handler made to the context are ignored, as
        // on Windows: the unwinder starts again from the faulting frame.
        current = before;
        if crate::seh::unwind::image_containing(current.rip as usize).is_none() {
            // Past the title's own code; no more frames to offer.
            break;
        }
        if unwind_frame(&mut current).is_err() {
            break;
        }
    }
    if let Some(filter) = snapshot_filter() {
        let mut filtered = original;
        let mut pointers = ExceptionPointers {
            exception_record: &mut record,
            context_record: &mut filtered,
        };
        // SAFETY: the filter has the unhandled-filter signature; it gets the
        // original exception and context.
        if unsafe { filter(&mut pointers) } == EXCEPTION_CONTINUE_EXECUTION {
            // SAFETY: as above.
            unsafe { filtered.write_ucontext(uc) };
            return;
        }
    }
    // Nothing took it: take the default action, as Windows terminates.
    // SAFETY: restores the default disposition and raises it.
    unsafe {
        libc::signal(signal, libc::SIG_DFL);
        libc::raise(signal);
    }
}

/// The unhandled filter to consult now, if any. From a signal handler the
/// lock may be held by the faulting thread itself, so it is skipped rather
/// than deadlocked.
fn snapshot_filter() -> Option<UnhandledExceptionFilter> {
    match UNHANDLED.try_lock() {
        Ok(slot) => *slot,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => *poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Dispatches an exception record built by a caller (a software raise:
/// `RaiseException`, `RtlRaiseException` or a C++ `throw`) through the same
/// vectored handlers and unhandled filter the signal bridge uses.
///
/// The context offered to the handlers is this thread's context at the raise
/// site, and the frame walk proceeds only while it is inside an image
/// registered with [`crate::seh::unwind::register_image`]. Changes a
/// searching handler makes to it are ignored, as on Windows. A handler
/// returning [`EXCEPTION_CONTINUE_EXECUTION`] ends the search and makes this
/// return `true`: there is no signal frame to resume, so the caller returns
/// normally from the raise (a context change has no effect here). If no
/// handler or filter takes the exception it returns `false` and the caller
/// decides how the process dies (Windows runs its default action).
pub fn dispatch_software_exception(record: &mut ExceptionRecord) -> bool {
    // SAFETY: `getcontext` fills a fresh ucontext; handlers are called with a
    // live exception record and context, and the context is written back only
    // when a handler resumes.
    unsafe {
        let mut uc: libc::ucontext_t = std::mem::zeroed();
        if libc::getcontext(&mut uc) != 0 {
            return false;
        }
        let original = Context::from_ucontext(&uc);
        if record.exception_address.is_null() {
            record.exception_address = original.rip as *mut c_void;
        }
        let mut current = original;
        for _ in 0..MAX_FRAMES {
            let before = current;
            let mut pointers = ExceptionPointers {
                exception_record: record,
                context_record: &mut current,
            };
            let mut resumed = false;
            for handler in snapshot_handlers() {
                // SAFETY: the handler has the vectored exception signature and
                // gets the live exception and context.
                if handler(&mut pointers) == EXCEPTION_CONTINUE_EXECUTION {
                    resumed = true;
                    break;
                }
            }
            if resumed {
                current.write_ucontext(&mut uc);
                return true;
            }
            current = before;
            if crate::seh::unwind::image_containing(current.rip as usize).is_none() {
                break;
            }
            if unwind_frame(&mut current).is_err() {
                break;
            }
        }
        if let Some(filter) = snapshot_filter() {
            let mut filtered = original;
            let mut pointers = ExceptionPointers {
                exception_record: record,
                context_record: &mut filtered,
            };
            // SAFETY: the filter has the unhandled-filter signature.
            if filter(&mut pointers) == EXCEPTION_CONTINUE_EXECUTION {
                filtered.write_ucontext(&mut uc);
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handlers_are_ordered_and_removable() {
        unsafe extern "win64" fn first(_: *mut ExceptionPointers) -> i32 {
            EXCEPTION_CONTINUE_SEARCH
        }
        unsafe extern "win64" fn last(_: *mut ExceptionPointers) -> i32 {
            EXCEPTION_CONTINUE_SEARCH
        }
        let a = add_vectored_exception_handler(false, first).unwrap();
        let b = add_vectored_exception_handler(true, last).unwrap();
        {
            let handlers = HANDLERS.lock().unwrap();
            assert_eq!(handlers.first().map(|(t, _)| *t), Some(b));
            assert_eq!(handlers.last().map(|(t, _)| *t), Some(a));
        }
        assert!(remove_vectored_exception_handler(b));
        assert!(remove_vectored_exception_handler(a));
        assert!(!remove_vectored_exception_handler(a));
    }

    #[test]
    fn unhandled_filter_can_be_replaced() {
        unsafe extern "win64" fn filter(_: *mut ExceptionPointers) -> i32 {
            EXCEPTION_CONTINUE_SEARCH
        }
        let previous = set_unhandled_exception_filter(filter);
        assert!(set_unhandled_exception_filter(filter).is_some());
        if let Some(previous) = previous {
            set_unhandled_exception_filter(previous);
        } else {
            // No previous filter: leave ours (the test binary is ending).
        }
    }
}
