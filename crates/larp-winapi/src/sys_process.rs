//! `Win32::System::{Threading, ProcessStatus, Performance}`: the process
//! and thread queries larp uses, over Linux's `/proc` and `clock_gettime`.
//!
//! Thread and process handles are Windows' pseudo-handles (`-1`, `-2`):
//! Linux has no handle table for them and every call here acts on the
//! calling thread or process anyway.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{BOOL, FALSE, FILETIME, HANDLE, TRUE};

/// A thread access mask.
pub type THREAD_ACCESS_RIGHTS = u32;
/// A thread priority.
pub type THREAD_PRIORITY = i32;

/// The C library clock calls.
mod clock {
    use core::ffi::c_int;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Timespec {
        pub tv_sec: i64,
        pub tv_nsec: i64,
    }

    pub const CLOCK_PROCESS_CPUTIME_ID: c_int = 2;
    pub const CLOCK_THREAD_CPUTIME_ID: c_int = 3;

    unsafe extern "C" {
        pub fn clock_gettime(clockid: c_int, tp: *mut Timespec) -> c_int;
    }
}

/// The CPU time of a clock, in nanoseconds.
fn cpu_time(clock_id: i32) -> Option<u128> {
    let mut time = clock::Timespec::default();
    // SAFETY: a valid clock id and a stack Timespec.
    if unsafe { clock::clock_gettime(clock_id, &mut time) } != 0 {
        return None;
    }
    Some((time.tv_sec as u128) * 1_000_000_000 + time.tv_nsec as u128)
}

/// Fills the four out pointers of the `*Times` calls: creation and exit are
/// unknown (zero), the CPU time goes in user, kernel is zero.
///
/// # Safety
/// The four pointers must be writable `FILETIME`s.
unsafe fn fill_times(
    created: *mut FILETIME,
    exited: *mut FILETIME,
    kernel: *mut FILETIME,
    user: *mut FILETIME,
    cpu: Option<u128>,
) {
    let Some(cpu) = cpu else {
        return;
    };
    // SAFETY: the caller passed writable out pointers.
    unsafe {
        if !created.is_null() {
            *created = FILETIME::default();
        }
        if !exited.is_null() {
            *exited = FILETIME::default();
        }
        if !kernel.is_null() {
            *kernel = FILETIME::default();
        }
        if !user.is_null() {
            *user = FILETIME::from_nanos(cpu);
        }
    }
}

/// Threads and processes: identity and CPU time.
pub mod threading {
    use super::*;

    pub const THREAD_QUERY_LIMITED_INFORMATION: THREAD_ACCESS_RIGHTS = 0x800;
    pub const THREAD_SET_LIMITED_INFORMATION: THREAD_ACCESS_RIGHTS = 0x400;

    pub const THREAD_PRIORITY_NORMAL: THREAD_PRIORITY = 0;
    pub const THREAD_PRIORITY_BELOW_NORMAL: THREAD_PRIORITY = -1;

    /// The running process (Windows' pseudo-handle).
    pub fn GetCurrentProcess() -> HANDLE {
        -1isize as HANDLE
    }

    /// The calling thread (Windows' pseudo-handle).
    pub fn GetCurrentThread() -> HANDLE {
        -2isize as HANDLE
    }

    /// The process id.
    pub fn GetCurrentProcessId() -> u32 {
        std::process::id()
    }

    /// Opens another thread. Only this thread is addressable here: any
    /// other id answers null.
    pub fn OpenThread(
        _desired_access: THREAD_ACCESS_RIGHTS,
        _inherit_handle: i32,
        thread_id: u32,
    ) -> HANDLE {
        if thread_id == crate::Win32::System::Threading::GetCurrentThreadId() {
            GetCurrentThread()
        } else {
            core::ptr::null_mut()
        }
    }

    /// The name a thread was given. Thread names are not kept here yet: the
    /// out pointer is set to null and the call fails.
    ///
    /// # Safety
    /// `ppszthreaddescription` must be a writable out pointer.
    pub unsafe fn GetThreadDescription(
        _thread: HANDLE,
        ppszthreaddescription: *mut *mut u16,
    ) -> i32 {
        if !ppszthreaddescription.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *ppszthreaddescription = core::ptr::null_mut() };
        }
        0x8000_4005u32 as i32 // E_FAIL
    }

    /// This thread's CPU time (`clock_gettime`).
    ///
    /// # Safety
    /// The four pointers must be writable `FILETIME`s.
    pub unsafe fn GetThreadTimes(
        _thread: HANDLE,
        created: *mut FILETIME,
        exited: *mut FILETIME,
        kernel: *mut FILETIME,
        user: *mut FILETIME,
    ) -> BOOL {
        let cpu = cpu_time(clock::CLOCK_THREAD_CPUTIME_ID);
        // SAFETY: the caller passed the out pointers.
        unsafe { fill_times(created, exited, kernel, user, cpu) };
        if cpu.is_some() { TRUE } else { FALSE }
    }

    /// This process's CPU time (`clock_gettime`).
    ///
    /// # Safety
    /// The four pointers must be writable `FILETIME`s.
    pub unsafe fn GetProcessTimes(
        _process: HANDLE,
        created: *mut FILETIME,
        exited: *mut FILETIME,
        kernel: *mut FILETIME,
        user: *mut FILETIME,
    ) -> BOOL {
        let cpu = cpu_time(clock::CLOCK_PROCESS_CPUTIME_ID);
        // SAFETY: the caller passed the out pointers.
        unsafe { fill_times(created, exited, kernel, user, cpu) };
        if cpu.is_some() { TRUE } else { FALSE }
    }
}

/// `Win32::System::ProcessStatus`: memory counters from `/proc`.
pub mod process_status {
    use super::*;

    /// One page, as Linux x86-64 uses it.
    const PAGE: usize = 4096;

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

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PSAPI_WORKING_SET_EX_INFORMATION {
        pub VirtualAddress: *mut core::ffi::c_void,
        pub VirtualAttributes: PSAPI_WORKING_SET_EX_BLOCK,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union PSAPI_WORKING_SET_EX_BLOCK {
        pub Flags: usize,
        pub Anonymous: PSAPI_WORKING_SET_EX_BLOCK_0,
    }

    impl Default for PSAPI_WORKING_SET_EX_BLOCK {
        fn default() -> Self {
            Self { Flags: 0 }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct PSAPI_WORKING_SET_EX_BLOCK_0 {
        pub _bitfield: usize,
    }

    /// A field of `/proc/self/status` or `/proc/meminfo`, in bytes.
    fn proc_kib(path: &str, field: &str) -> Option<u64> {
        let text = std::fs::read_to_string(path).ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix(field) {
                let value: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(value * 1024);
            }
        }
        None
    }

    /// This process's memory counters (`/proc/self/status`).
    ///
    /// # Safety
    /// `ppsmemcounters` must be writable for `cb` bytes.
    pub unsafe fn K32GetProcessMemoryInfo(
        _process: HANDLE,
        ppsmemcounters: *mut PROCESS_MEMORY_COUNTERS,
        cb: u32,
    ) -> BOOL {
        if ppsmemcounters.is_null()
            || (cb as usize) < core::mem::size_of::<PROCESS_MEMORY_COUNTERS>()
        {
            return FALSE;
        }
        let rss = proc_kib("/proc/self/status", "VmRSS:").unwrap_or(0) as usize;
        let peak = proc_kib("/proc/self/status", "VmHWM:").unwrap_or(0) as usize;
        let virtual_size = proc_kib("/proc/self/status", "VmSize:").unwrap_or(0) as usize;
        let virtual_peak = proc_kib("/proc/self/status", "VmPeak:").unwrap_or(0) as usize;
        // SAFETY: the caller's buffer is at least `cb` bytes (checked above).
        unsafe {
            *ppsmemcounters = PROCESS_MEMORY_COUNTERS {
                cb: core::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                PageFaultCount: 0,
                PeakWorkingSetSize: peak,
                WorkingSetSize: rss,
                QuotaPeakPagedPoolUsage: 0,
                QuotaPagedPoolUsage: 0,
                QuotaPeakNonPagedPoolUsage: 0,
                QuotaNonPagedPoolUsage: 0,
                PagefileUsage: virtual_size,
                PeakPagefileUsage: virtual_peak,
            }
        };
        TRUE
    }

    /// The system's memory counters (`/proc/meminfo`).
    ///
    /// # Safety
    /// `pperformanceinformation` must be writable for `cb` bytes.
    pub unsafe fn K32GetPerformanceInfo(
        pperformanceinformation: *mut PERFORMANCE_INFORMATION,
        cb: u32,
    ) -> BOOL {
        if pperformanceinformation.is_null()
            || (cb as usize) < core::mem::size_of::<PERFORMANCE_INFORMATION>()
        {
            return FALSE;
        }
        let total = proc_kib("/proc/meminfo", "MemTotal:").unwrap_or(0) as usize;
        let available = proc_kib("/proc/meminfo", "MemAvailable:").unwrap_or(0) as usize;
        let cached = proc_kib("/proc/meminfo", "Cached:").unwrap_or(0) as usize;
        let swap = proc_kib("/proc/meminfo", "SwapTotal:").unwrap_or(0) as usize;
        let buffers = proc_kib("/proc/meminfo", "Buffers:").unwrap_or(0) as usize;
        // SAFETY: the caller's buffer is at least `cb` bytes (checked above).
        unsafe {
            *pperformanceinformation = PERFORMANCE_INFORMATION {
                cb: core::mem::size_of::<PERFORMANCE_INFORMATION>() as u32,
                CommitTotal: (total - available) / PAGE,
                CommitLimit: (total + swap) / PAGE,
                CommitPeak: (total - available) / PAGE,
                PhysicalTotal: total / PAGE,
                PhysicalAvailable: available / PAGE,
                SystemCache: cached / PAGE,
                KernelTotal: buffers / PAGE,
                KernelPaged: cached / PAGE,
                KernelNonpaged: 0,
                PageSize: PAGE,
                HandleCount: 0,
                ProcessCount: 0,
                ThreadCount: 0,
            }
        };
        TRUE
    }

    /// Which pages of this process are resident, from the kernel's
    /// `/proc/self/pagemap`.
    ///
    /// # Safety
    /// `pv` must hold `cb / size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()`
    /// entries.
    pub unsafe fn K32QueryWorkingSetEx(
        hprocess: HANDLE,
        pv: *mut core::ffi::c_void,
        cb: u32,
    ) -> BOOL {
        if pv.is_null() || hprocess.is_null() {
            return FALSE;
        }
        use std::os::unix::fs::FileExt;
        let Ok(pagemap) = std::fs::File::open("/proc/self/pagemap") else {
            return FALSE;
        };
        let count = cb as usize / core::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>();
        // SAFETY: the caller promised `count` initialized entries.
        let mut entries = unsafe {
            core::slice::from_raw_parts_mut(pv as *mut PSAPI_WORKING_SET_EX_INFORMATION, count)
        };
        let mut raw = [[0u8; 8]; 256];
        while let Some(first) = entries.first() {
            let first_page = first.VirtualAddress as usize / PAGE;
            let count = entries
                .iter()
                .take(raw.len())
                .enumerate()
                .take_while(|(i, entry)| entry.VirtualAddress as usize / PAGE == first_page + i)
                .count();
            let (run, rest) = entries.split_at_mut(count);
            let offset = first_page as u64 * 8;
            let words = &mut raw[..count];
            let read_run = pagemap
                .read_exact_at(words.as_flattened_mut(), offset)
                .is_ok();
            for (i, (entry, word)) in run.iter_mut().zip(words).enumerate() {
                // A run can straddle the end of pagemap. Preserve the result of each readable entry.
                let read = read_run
                    || (count > 1 && pagemap.read_exact_at(word, offset + i as u64 * 8).is_ok());
                let present = read && u64::from_ne_bytes(*word) >> 63 != 0;
                entry.VirtualAttributes = PSAPI_WORKING_SET_EX_BLOCK {
                    Flags: usize::from(present),
                };
            }
            entries = rest;
        }
        TRUE
    }

    /// Lists this process's modules.
    ///
    /// Stub: modules here are ELF objects with no HMODULE table, so the
    /// call reports none and fails.
    ///
    /// # Safety
    /// The out pointers must be writable as on Windows.
    pub unsafe fn EnumProcessModules(
        _process: HANDLE,
        _lphmodule: *mut crate::Win32::Foundation::HMODULE,
        _cb: u32,
        lpcbneeded: *mut u32,
    ) -> BOOL {
        if !lpcbneeded.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *lpcbneeded = 0 };
        }
        FALSE
    }
}

/// `Win32::System::Performance`: the monotonic performance counter.
pub mod performance {
    use super::*;

    /// Ticks per second of the counter below (nanoseconds).
    pub const FREQUENCY: i64 = 1_000_000_000;

    /// The process's monotonic clock, in nanoseconds since it first asked.
    ///
    /// # Safety
    /// `lp_performance_count` must be a writable `i64`.
    pub unsafe fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> BOOL {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        if lp_performance_count.is_null() {
            return FALSE;
        }
        let start = START.get_or_init(Instant::now);
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *lp_performance_count = start.elapsed().as_nanos() as i64 };
        TRUE
    }

    /// The counter's frequency (nanoseconds, see [`FREQUENCY`]).
    ///
    /// # Safety
    /// `lp_frequency` must be a writable `i64`.
    pub unsafe fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> BOOL {
        if lp_frequency.is_null() {
            return FALSE;
        }
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *lp_frequency = FREQUENCY };
        TRUE
    }
}
