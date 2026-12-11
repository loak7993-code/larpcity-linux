//! The native `kernel32`/`kernelbase`/API-set surface beyond files and
//! threads: synchronization, process and system information, virtual
//! memory, COM basics, localization, file times and RTL helpers.
//!
//! [`crate::sys_kernel32::export`] asks this module before its own table, so
//! [`CloseHandle`](sys_sync::CloseHandle) here also closes the mutex,
//! semaphore and timer handles created here, and falls back to the file,
//! find and foundation tables for everything else.
//!
//! The entry points are Win64 (`extern "win64"`), because the title calls
//! them through the address the export table hands out; the modules keep
//! the semantics in ordinary Rust and the wrappers only marshal.

#![allow(non_camel_case_types, non_upper_case_globals)]

#[path = "sys_com.rs"]
pub(crate) mod sys_com;
#[path = "sys_extra_common.rs"]
pub(crate) mod sys_extra_common;
#[path = "sys_locale.rs"]
pub(crate) mod sys_locale;
#[path = "sys_proc.rs"]
pub(crate) mod sys_proc;
#[path = "sys_rtl.rs"]
pub(crate) mod sys_rtl;
#[path = "sys_sync.rs"]
pub(crate) mod sys_sync;

/// The address of the export `name`, if this module implements it.
pub fn export(name: &str) -> Option<usize> {
    crate::sys_threadpool::export(name)
        .or_else(|| sys_sync::export(name))
        .or_else(|| sys_proc::export(name))
        .or_else(|| sys_com::export(name))
        .or_else(|| sys_locale::export(name))
        .or_else(|| sys_rtl::export(name))
}
