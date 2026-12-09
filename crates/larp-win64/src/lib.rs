//! The Win64 ABI bridge and native PE32+ image mapping for running title
//! code on Linux.
//!
//! Xbox Series X|S titles are x86-64 PE32+ images, so their machine code runs
//! unchanged on a Linux host. What is missing is the platform underneath:
//! the Windows loader that maps the image, and the Win64 calling convention
//! that the code and everything it calls agree on.
//!
//! * [`map_image`] maps a PE32+ image without the Windows loader: it
//!   reserves `SizeOfImage`, copies headers and sections with the
//!   protections their characteristics ask for, applies base relocations
//!   and registers the module so exports can be found (`GetProcAddress`-
//!   and `GetModuleHandle`-style lookups live in this crate's registry).
//! * [`mod@abi`] documents the Win64 convention and provides the macros that
//!   declare title-facing exports as `extern "win64"` functions forwarding
//!   to Rust implementations, plus the ABI types of entry points, `DllMain`
//!   and TLS callbacks.
//! * [`mod@teb`] is the Windows thread/process environment on Linux: a TEB
//!   per thread (installed as the GS base), the process's PEB, and the
//!   client id, stack bounds and TLS slots title code reads.
//! * [`mod@tls`] is static TLS: an index and a per-thread block for every
//!   mapped image with a TLS directory, with the image's TLS callbacks run on
//!   thread attach/detach.
//! * [`mod@seh`] is exception handling: the Windows x64 `CONTEXT` and
//!   `EXCEPTION_RECORD`, `.pdata`/`UNWIND_INFO` virtual unwinding, and a
//!   signal bridge that turns `SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE` into
//!   Windows exceptions dispatched to vectored handlers and the unhandled
//!   filter.
//!
//! # What still stands between this and running title code
//!
//! The mapping, ABI and execution environment are the foundation; a title
//! also needs:
//!
//! * **Thread notices for title-created threads.** Threads the title creates
//!   itself run title code without a TEB unless their entry point installs
//!   one with [`teb::install_thread`] (and then their TLS callbacks get
//!   `DLL_THREAD_ATTACH`/`DLL_THREAD_DETACH`). The Win32 `CreateThread` path
//!   in the runtime is the place to do that.
//! * **The HLE export table.** `larp-hle`'s implementations must be turned
//!   into named exports (through the macros here) and registered in the
//!   module registry, so the title's imports bind to them.
//!
//! Only x86-64 is supported: the ABI types and macros expand to
//! `extern "win64"`, which rustc accepts on that architecture alone.

pub mod abi;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod seh;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod teb;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod tls;

#[cfg(unix)]
mod mapping;
#[cfg(unix)]
mod reader;
#[cfg(unix)]
mod registry;

#[cfg(unix)]
pub use mapping::{MapError, MappedImage, map_image, unmap};
#[cfg(unix)]
pub use registry::{RegistryError, add_alias, export, export_ordinal, module_handle, module_name};
