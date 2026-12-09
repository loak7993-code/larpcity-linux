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
//!
//! # What still stands between this and running title code
//!
//! The mapping and the ABI are the foundation; a title also needs:
//!
//! * **TEB/GS setup.** Title code reads `gs:[0x58]`
//!   (`TEB.ThreadLocalStoragePointer`) and `gs:[0x60]`
//!   (`TEB.ProcessEnvironmentBlock`), and often `gs:[0x30]` (`TEB.Self`).
//!   On Linux the GS base is per-thread (`arch_prctl(ARCH_SET_GS)`), so a
//!   TEB, a PEB and the TLS array must be allocated per thread and the GS
//!   base pointed at them. The mapper does not allocate static TLS or run
//!   TLS callbacks.
//! * **SEH unwinding.** The `.pdata` exception directory holds
//!   `RUNTIME_FUNCTION` tables that the Windows unwinder walks; on Linux the
//!   equivalent is Rust/LLVM unwinding over signals, which needs a bridge
//!   that understands the title's unwind info.
//! * **Stack argument passing for HLE functions.** Four arguments (the
//!   register ones) are handled by `extern "win64"`; a function with more
//!   arguments, floats or an aggregate return must be declared with its
//!   real prototype (`win64_export!`) so rustc lays out the stack and
//!   registers as Windows does.
//! * **TLS callbacks.** The image's TLS directory names callbacks that must
//!   run at attach/detach, with a working static-TLS block behind them.
//! * **The HLE export table.** `larp-hle`'s implementations must be turned
//!   into named exports (through the macros here) and registered in the
//!   module registry, so the title's imports bind to them.
//!
//! Only x86-64 is supported: the ABI types and macros expand to
//! `extern "win64"`, which rustc accepts on that architecture alone.

pub mod abi;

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
