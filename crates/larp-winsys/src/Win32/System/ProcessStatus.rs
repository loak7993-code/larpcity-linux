//! `Win32::System::ProcessStatus`: process memory and module accounting.
//!
//! Stubbed: these read Windows' process bookkeeping (working sets, handle
//! counts, module lists). The types are shaped after `windows-sys` so call
//! sites compile; the functions return failure and set the last error.
//! Documented TODO: fill `K32GetProcessMemoryInfo` from `/proc/self/statm`
//! and `K32QueryWorkingSetEx` from `/proc/self/pagemap`.

use core::ffi::c_void;

use crate::Win32::Foundation::{
    BOOL, ERROR_CALL_NOT_IMPLEMENTED, FALSE, HANDLE, HMODULE, set_last_error,
};

/// A process's memory counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PROCESS_MEMORY_COUNTERS {
    pub cb: u32,
    pub PageFaultCount: u32,
    pub PeakWorkingSetSize: usize,
    pub WorkingSetSize: usize,
    pub QuotaPeakPagedPoolUsage: usize,
    pub QuotaPagedPoolUsage: usize,
    pub QuotaPeakNonPagedPoolUsage: usize,
    pub QuotaNonPagedPoolUsage: usize,
    pub PagefileUsage: usize,
    pub PeakPagefileUsage: usize,
}

/// A process's memory counters, with private bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PROCESS_MEMORY_COUNTERS_EX {
    pub cb: u32,
    pub PageFaultCount: u32,
    pub PeakWorkingSetSize: usize,
    pub WorkingSetSize: usize,
    pub QuotaPeakPagedPoolUsage: usize,
    pub QuotaPagedPoolUsage: usize,
    pub QuotaPeakNonPagedPoolUsage: usize,
    pub QuotaNonPagedPoolUsage: usize,
    pub PagefileUsage: usize,
    pub PeakPagefileUsage: usize,
    pub PrivateUsage: usize,
}

/// System-wide performance counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PERFORMANCE_INFORMATION {
    pub cb: u32,
    pub CommitTotal: usize,
    pub CommitLimit: usize,
    pub CommitPeak: usize,
    pub PhysicalTotal: usize,
    pub PhysicalAvailable: usize,
    pub SystemCache: usize,
    pub KernelTotal: usize,
    pub KernelPaged: usize,
    pub KernelNonpaged: usize,
    pub PageSize: usize,
    pub HandleCount: u32,
    pub ProcessCount: u32,
    pub ThreadCount: u32,
}

/// One page's working-set attributes.
#[repr(C)]
#[derive(Clone, Copy)]
pub union PSAPI_WORKING_SET_EX_BLOCK {
    pub Flags: usize,
    pub Anonymous: PSAPI_WORKING_SET_EX_BLOCK_0,
}

impl Default for PSAPI_WORKING_SET_EX_BLOCK {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// The bitfield view of [`PSAPI_WORKING_SET_EX_BLOCK`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union PSAPI_WORKING_SET_EX_BLOCK_0 {
    pub Anonymous: PSAPI_WORKING_SET_EX_BLOCK_0_0,
    pub Invalid: PSAPI_WORKING_SET_EX_BLOCK_0_1,
}

impl Default for PSAPI_WORKING_SET_EX_BLOCK_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PSAPI_WORKING_SET_EX_BLOCK_0_0 {
    pub _bitfield: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PSAPI_WORKING_SET_EX_BLOCK_0_1 {
    pub _bitfield: usize,
}

/// A page address and its working-set attributes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSAPI_WORKING_SET_EX_INFORMATION {
    pub VirtualAddress: *mut c_void,
    pub VirtualAttributes: PSAPI_WORKING_SET_EX_BLOCK,
}

impl Default for PSAPI_WORKING_SET_EX_INFORMATION {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Stubbed: zeroes `ppsmemcounters` (when `cb` is its size) and returns
/// [`FALSE`].
///
/// # Safety
/// As Win32: `ppsmemcounters` must be writable for `cb` bytes.
pub unsafe fn K32GetProcessMemoryInfo(
    process: HANDLE,
    ppsmemcounters: *mut PROCESS_MEMORY_COUNTERS,
    cb: u32,
) -> BOOL {
    let _ = process;
    if !ppsmemcounters.is_null() && cb as usize >= core::mem::size_of::<PROCESS_MEMORY_COUNTERS>() {
        unsafe { ppsmemcounters.write(PROCESS_MEMORY_COUNTERS::default()) };
    }
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// Stubbed: zeroes the structure and returns
/// [`FALSE`].
///
/// # Safety
/// As Win32: `pperformanceinformation` must be writable for `cb` bytes.
pub unsafe fn K32GetPerformanceInfo(
    pperformanceinformation: *mut PERFORMANCE_INFORMATION,
    cb: u32,
) -> BOOL {
    if !pperformanceinformation.is_null()
        && cb as usize >= core::mem::size_of::<PERFORMANCE_INFORMATION>()
    {
        unsafe { pperformanceinformation.write(PERFORMANCE_INFORMATION::default()) };
    }
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// Stubbed: writes 0 modules and returns
/// [`FALSE`].
///
/// # Safety
/// As Win32: the out pointers must be writable for the sizes given.
pub unsafe fn EnumProcessModules(
    hprocess: HANDLE,
    lphmodule: *mut HMODULE,
    cb: u32,
    lpcbneeded: *mut u32,
) -> BOOL {
    let _ = (hprocess, lphmodule, cb);
    if !lpcbneeded.is_null() {
        unsafe { lpcbneeded.write(0) };
    }
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}

/// Stubbed: returns [`FALSE`] without
/// touching the pages.
///
/// # Safety
/// As Win32: `pv` must be writable for `cb` bytes.
pub unsafe fn K32QueryWorkingSetEx(hprocess: HANDLE, pv: *mut c_void, cb: u32) -> BOOL {
    let _ = (hprocess, pv, cb);
    set_last_error(ERROR_CALL_NOT_IMPLEMENTED);
    FALSE
}
