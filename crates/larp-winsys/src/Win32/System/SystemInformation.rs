//! `Win32::System::SystemInformation`: machine and time information.
//!
//! `GetSystemInfo`, `GlobalMemoryStatusEx` and `GetLocalTime` are real on
//! Linux (processor and page facts, `/proc/meminfo`, the C library's local
//! time). The structures keep the `windows-sys` layout.

use core::ffi::c_void;

use crate::Win32::Foundation::{BOOL, FALSE, SYSTEMTIME, TRUE};

/// The processor architecture field of [`SYSTEM_INFO`].
pub type PROCESSOR_ARCHITECTURE = u16;
/// An architecture-neutral processor type.
pub type PROCESSOR_TYPE = u32;

pub const PROCESSOR_ARCHITECTURE_INTEL: PROCESSOR_ARCHITECTURE = 0;
pub const PROCESSOR_ARCHITECTURE_AMD64: PROCESSOR_ARCHITECTURE = 9;
pub const PROCESSOR_ARCHITECTURE_ARM64: PROCESSOR_ARCHITECTURE = 12;
pub const PROCESSOR_ARCHITECTURE_UNKNOWN: PROCESSOR_ARCHITECTURE = 0xFFFF;

/// The machine's processor and page facts.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SYSTEM_INFO {
    pub Anonymous: SYSTEM_INFO_0,
    pub dwPageSize: u32,
    pub lpMinimumApplicationAddress: *mut c_void,
    pub lpMaximumApplicationAddress: *mut c_void,
    pub dwActiveProcessorMask: usize,
    pub dwNumberOfProcessors: u32,
    pub dwProcessorType: PROCESSOR_TYPE,
    pub dwAllocationGranularity: u32,
    pub wProcessorLevel: u16,
    pub wProcessorRevision: u16,
}

impl Default for SYSTEM_INFO {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union SYSTEM_INFO_0 {
    pub dwOemId: u32,
    pub Anonymous: SYSTEM_INFO_0_0,
}

impl Default for SYSTEM_INFO_0 {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SYSTEM_INFO_0_0 {
    pub wProcessorArchitecture: PROCESSOR_ARCHITECTURE,
    pub wReserved: u16,
}

/// The machine's memory state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MEMORYSTATUSEX {
    pub dwLength: u32,
    pub dwMemoryLoad: u32,
    pub ullTotalPhys: u64,
    pub ullAvailPhys: u64,
    pub ullTotalPageFile: u64,
    pub ullAvailPageFile: u64,
    pub ullTotalVirtual: u64,
    pub ullAvailVirtual: u64,
    pub ullAvailExtendedVirtual: u64,
}

fn page_size() -> usize {
    super::Memory::page_size()
}

/// Fills in the machine's page size, processor count, and address limits.
///
/// Real on Linux: page size from `sysconf`, processors from
/// `available_parallelism`, the user address range of the architecture,
/// and a 64 KiB allocation granularity.
///
/// # Safety
/// As Win32: `lpsysteminfo` must be writable.
pub unsafe fn GetSystemInfo(lpsysteminfo: *mut SYSTEM_INFO) {
    if lpsysteminfo.is_null() {
        return;
    }
    let page = page_size() as u32;
    let processors = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1) as u32;
    let architecture = if cfg!(target_arch = "x86_64") {
        PROCESSOR_ARCHITECTURE_AMD64
    } else if cfg!(target_arch = "aarch64") {
        PROCESSOR_ARCHITECTURE_ARM64
    } else {
        PROCESSOR_ARCHITECTURE_UNKNOWN
    };
    let minimum = page as usize;
    let maximum = if cfg!(target_pointer_width = "64") {
        0x0000_7fff_ffff_f000usize
    } else {
        0xBFFF_FFFFusize
    };
    let info = SYSTEM_INFO {
        Anonymous: SYSTEM_INFO_0 {
            Anonymous: SYSTEM_INFO_0_0 {
                wProcessorArchitecture: architecture,
                wReserved: 0,
            },
        },
        dwPageSize: page,
        lpMinimumApplicationAddress: minimum as *mut c_void,
        lpMaximumApplicationAddress: maximum as *mut c_void,
        dwActiveProcessorMask: if processors >= usize::BITS {
            usize::MAX
        } else {
            (1usize << processors) - 1
        },
        dwNumberOfProcessors: processors,
        dwProcessorType: 0,
        dwAllocationGranularity: 64 * 1024,
        wProcessorLevel: 0,
        wProcessorRevision: 0,
    };
    unsafe { lpsysteminfo.write(info) };
}

fn meminfo() -> Option<Vec<(String, u64)>> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(
        text.lines()
            .filter_map(|line| {
                let (key, rest) = line.split_once(':')?;
                let value = rest
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()?;
                Some((key.to_owned(), value))
            })
            .collect(),
    )
}

fn field(info: &[(String, u64)], name: &str) -> u64 {
    info.iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| *value)
        .unwrap_or(0)
}

/// Fills in physical and commit memory from `/proc/meminfo`.
///
/// Real on Linux. Returns [`FALSE`] when the buffer is null, too small
/// (`dwLength` is not the structure's size), or `/proc/meminfo` cannot be
/// read.
///
/// # Safety
/// As Win32: `lpbuffer` must be writable for `dwLength` bytes.
pub unsafe fn GlobalMemoryStatusEx(lpbuffer: *mut MEMORYSTATUSEX) -> BOOL {
    if lpbuffer.is_null() {
        return FALSE;
    }
    let size = core::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: non-null, and the caller promises dwLength writable bytes.
    if unsafe { (*lpbuffer).dwLength } != size {
        unsafe { (*lpbuffer).dwLength = size };
        return FALSE;
    }
    let Some(info) = meminfo() else {
        return FALSE;
    };
    let total_phys = field(&info, "MemTotal") * 1024;
    let free = field(&info, "MemFree");
    let available = {
        let cached = field(&info, "MemAvailable");
        if cached != 0 {
            cached
        } else {
            free + field(&info, "Buffers") + field(&info, "Cached")
        }
    } * 1024;
    let (swap_total, swap_free) = (
        field(&info, "SwapTotal") * 1024,
        field(&info, "SwapFree") * 1024,
    );
    let used = total_phys.saturating_sub(available);
    // SAFETY: non-null, and dwLength was checked above.
    let status = unsafe { &mut *lpbuffer };
    status.dwMemoryLoad = used
        .saturating_mul(100)
        .checked_div(total_phys)
        .unwrap_or(0) as u32;
    status.ullTotalPhys = total_phys;
    status.ullAvailPhys = available;
    status.ullTotalPageFile = total_phys + swap_total;
    status.ullAvailPageFile = available + swap_free;
    status.ullTotalVirtual = 0x0000_7fff_ffff_f000u64;
    status.ullAvailVirtual = status.ullTotalVirtual.saturating_sub(used);
    status.ullAvailExtendedVirtual = 0;
    TRUE
}

/// The current local date and time.
///
/// Real on Linux, through the C library's `localtime_r`.
///
/// # Safety
/// As Win32: `lpsystemtime` must be writable.
pub unsafe fn GetLocalTime(lpsystemtime: *mut SYSTEMTIME) {
    if lpsystemtime.is_null() {
        return;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = now.as_secs() as libc::time_t;
    let mut tm: libc::tm = unsafe { core::mem::zeroed() };
    // SAFETY: a valid time and a local struct.
    unsafe { libc::localtime_r(&seconds, &mut tm) };
    let time = SYSTEMTIME {
        wYear: (tm.tm_year + 1900) as u16,
        wMonth: (tm.tm_mon + 1) as u16,
        wDayOfWeek: tm.tm_wday as u16,
        wDay: tm.tm_mday as u16,
        wHour: tm.tm_hour as u16,
        wMinute: tm.tm_min as u16,
        wSecond: tm.tm_sec as u16,
        wMilliseconds: now.subsec_millis() as u16,
    };
    unsafe { lpsystemtime.write(time) };
}
