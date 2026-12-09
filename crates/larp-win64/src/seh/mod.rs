//! Windows exception handling on Linux: `.pdata` unwinding and the signal
//! bridge.
//!
//! * [`context`] defines the Windows x64 `CONTEXT`, `EXCEPTION_RECORD` and
//!   `EXCEPTION_POINTERS` and converts them from a Linux `ucontext_t`;
//! * [`unwind`] parses an image's exception directory and virtually unwinds
//!   one frame at a time (`RtlVirtualUnwind`);
//! * [`dispatch`] turns `SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE` into Windows
//!   exceptions and runs the registered handlers and the unhandled filter.
//!
//! Wiring an image in is [`unwind::register_image`] after mapping it;
//! enabling the bridge is [`dispatch::install_process_handlers`] plus
//! [`dispatch::install_for_thread`] on each thread that runs title code.

pub mod context;
pub mod dispatch;
pub mod unwind;

pub use context::{
    CONTEXT_FULL, Context, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_IN_PAGE_ERROR, EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_STACK_OVERFLOW,
    ExceptionPointers, ExceptionRecord,
};
pub use dispatch::{
    AltStack, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_EXECUTE_HANDLER,
    SehError, UnhandledExceptionFilter, VectoredHandler, add_vectored_exception_handler,
    clear_unhandled_exception_filter, dispatch_software_exception, install_for_thread,
    install_process_handlers, remove_vectored_exception_handler, set_unhandled_exception_filter,
};
pub use unwind::{
    RuntimeFunction, UnwindError, caller_context, lookup_function, register_image,
    unregister_image, unwind_frame,
};
