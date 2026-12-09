//! `Win32::System::{SystemInformation, Diagnostics::Debug}`: the machine's
//! shape from `/proc`, and the exception/dispatch surface as
//! `windows-sys` spells it.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::{BOOL, FALSE, HANDLE, NTSTATUS, TRUE};

/// A processor architecture code.
pub type PROCESSOR_ARCHITECTURE = u16;

/// `PROCESSOR_ARCHITECTURE_AMD64`: x86-64.
pub const PROCESSOR_ARCHITECTURE_AMD64: PROCESSOR_ARCHITECTURE = 9;

/// The machine's memory, as `GlobalMemoryStatusEx` reports it.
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

/// The machine's shape, as `GetSystemInfo` reports it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SYSTEM_INFO {
    pub Anonymous: SYSTEM_INFO_0,
    pub dwPageSize: u32,
    pub lpMinimumApplicationAddress: *mut core::ffi::c_void,
    pub lpMaximumApplicationAddress: *mut core::ffi::c_void,
    pub dwActiveProcessorMask: usize,
    pub dwNumberOfProcessors: u32,
    pub dwProcessorType: u32,
    pub dwAllocationGranularity: u32,
    pub wProcessorLevel: u16,
    pub wProcessorRevision: u16,
}

impl Default for SYSTEM_INFO {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is a valid value.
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
        Self { dwOemId: 0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SYSTEM_INFO_0_0 {
    pub wProcessorArchitecture: PROCESSOR_ARCHITECTURE,
    pub wReserved: u16,
}

/// A field of `/proc/meminfo` or `/proc/self/status`, in bytes.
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

/// The machine's memory (`/proc/meminfo`).
///
/// # Safety
/// `lpbuffer` must be a writable `MEMORYSTATUSEX` whose `dwLength` is its
/// size.
pub unsafe fn GlobalMemoryStatusEx(lpbuffer: *mut MEMORYSTATUSEX) -> BOOL {
    if lpbuffer.is_null() {
        return FALSE;
    }
    // SAFETY: the caller passed a live structure (checked above).
    let asked = unsafe { (*lpbuffer).dwLength };
    if (asked as usize) < core::mem::size_of::<MEMORYSTATUSEX>() {
        return FALSE;
    }
    let total = proc_kib("/proc/meminfo", "MemTotal:").unwrap_or(0);
    let available = proc_kib("/proc/meminfo", "MemAvailable:").unwrap_or(0);
    let swap_total = proc_kib("/proc/meminfo", "SwapTotal:").unwrap_or(0);
    let swap_free = proc_kib("/proc/meminfo", "SwapFree:").unwrap_or(0);
    let load = ((total - available) * 100).checked_div(total).unwrap_or(0) as u32;
    // SAFETY: the caller's structure, at least its own size (checked above).
    unsafe {
        *lpbuffer = MEMORYSTATUSEX {
            dwLength: core::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: load,
            ullTotalPhys: total,
            ullAvailPhys: available,
            ullTotalPageFile: total + swap_total,
            ullAvailPageFile: available + swap_free,
            ullTotalVirtual: usize::MAX as u64,
            ullAvailVirtual: available,
            ullAvailExtendedVirtual: 0,
        }
    };
    TRUE
}

/// The machine's shape: page size, address range, processor count.
///
/// # Safety
/// `lpsysteminfo` must be a writable `SYSTEM_INFO`.
pub unsafe fn GetSystemInfo(lpsysteminfo: *mut SYSTEM_INFO) {
    if lpsysteminfo.is_null() {
        return;
    }
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
    // SAFETY: the caller's structure (checked above).
    unsafe {
        *lpsysteminfo = SYSTEM_INFO {
            Anonymous: SYSTEM_INFO_0 {
                Anonymous: SYSTEM_INFO_0_0 {
                    wProcessorArchitecture: PROCESSOR_ARCHITECTURE_AMD64,
                    wReserved: 0,
                },
            },
            dwPageSize: 4096,
            // The user-space half, as Linux gives it.
            lpMinimumApplicationAddress: 0x1_0000 as *mut core::ffi::c_void,
            lpMaximumApplicationAddress: 0x7FFF_FFFF_F000usize as *mut core::ffi::c_void,
            dwActiveProcessorMask: (1u64 << processors.min(64)).wrapping_sub(1) as usize,
            dwNumberOfProcessors: processors,
            dwProcessorType: 0,
            dwAllocationGranularity: 65536,
            wProcessorLevel: 0,
            wProcessorRevision: 0,
        }
    };
}

/// `Win32::System::Diagnostics::Debug`: faults, contexts and stack walks.
pub mod debug {
    use super::*;

    /// A continue code: resume at the faulting instruction.
    pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
    /// A continue code: pass the fault to the next handler.
    pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

    /// An unwind handler kind.
    pub type RTL_VIRTUAL_UNWIND_HANDLER_TYPE = u32;
    /// No unwind handler.
    pub const UNW_FLAG_NHANDLER: RTL_VIRTUAL_UNWIND_HANDLER_TYPE = 0;

    /// The machine's registers at a fault.
    ///
    /// This is the subset of Windows' x64 `CONTEXT` larp reads and writes
    /// (the general registers and the instruction and stack pointers); the
    /// rest of the Windows structure (the floating point and segment
    /// state) has no reader here.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct CONTEXT {
        pub Rax: u64,
        pub Rcx: u64,
        pub Rdx: u64,
        pub Rbx: u64,
        pub Rsp: u64,
        pub Rbp: u64,
        pub Rsi: u64,
        pub Rdi: u64,
        pub R8: u64,
        pub R9: u64,
        pub R10: u64,
        pub R11: u64,
        pub R12: u64,
        pub R13: u64,
        pub R14: u64,
        pub R15: u64,
        pub Rip: u64,
        pub EFlags: u32,
    }

    /// What a fault was.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EXCEPTION_RECORD {
        pub ExceptionCode: NTSTATUS,
        pub ExceptionFlags: u32,
        pub ExceptionRecord: *mut EXCEPTION_RECORD,
        pub ExceptionAddress: *mut core::ffi::c_void,
        pub NumberParameters: u32,
        pub ExceptionInformation: [usize; 15],
    }

    impl Default for EXCEPTION_RECORD {
        fn default() -> Self {
            // SAFETY: all fields are plain data and zero is valid.
            unsafe { core::mem::zeroed() }
        }
    }

    /// The fault and the thread's context when it happened.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct EXCEPTION_POINTERS {
        pub ExceptionRecord: *mut EXCEPTION_RECORD,
        pub ContextRecord: *mut CONTEXT,
    }

    /// A first-chance exception handler.
    pub type PVECTORED_EXCEPTION_HANDLER =
        Option<unsafe extern "system" fn(exceptioninfo: *mut EXCEPTION_POINTERS) -> i32>;

    /// A procedure the unwinder reports a frame's handler as.
    pub type EXCEPTION_ROUTINE = Option<
        unsafe extern "system" fn(
            exceptionrecord: *mut EXCEPTION_RECORD,
            establisherframe: *mut core::ffi::c_void,
            contextrecord: *mut CONTEXT,
            dispatchercontext: *mut core::ffi::c_void,
        ) -> i32,
    >;

    /// One entry of a module's unwind tables.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IMAGE_RUNTIME_FUNCTION_ENTRY {
        pub BeginAddress: u32,
        pub EndAddress: u32,
        pub Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
        pub UnwindInfoAddress: u32,
        pub UnwindData: u32,
    }

    impl Default for IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
        fn default() -> Self {
            Self {
                UnwindInfoAddress: 0,
            }
        }
    }

    /// The unwinder's cache of looked-up entries (opaque here).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct UNWIND_HISTORY_TABLE {
        pub Count: u32,
        pub LocalHint: u32,
        pub GlobalHint: u32,
        pub Search: u32,
        pub LowAddress: usize,
        pub HighAddress: usize,
    }

    /// Nonvolatile register pointers the unwinder fills (opaque here).
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct KNONVOLATILE_CONTEXT_POINTERS {
        pub Dummy: usize,
    }

    /// Installs a first-chance exception handler.
    ///
    /// Stub: Linux delivers faults as signals (SIGSEGV), not as an
    /// exception chain, so there is nothing to register with yet; null is
    /// returned, as Windows does on failure.
    ///
    /// # Safety
    /// As on Windows: the handler must outlive the registration.
    pub unsafe fn AddVectoredExceptionHandler(
        _first: u32,
        _handler: PVECTORED_EXCEPTION_HANDLER,
    ) -> *mut core::ffi::c_void {
        core::ptr::null_mut()
    }

    /// The unwind entry of the function holding `pc`.
    ///
    /// Stub: ELF has no Windows-style runtime function tables here, so the
    /// call reports none (a leaf), which callers handle by walking the
    /// stack.
    ///
    /// # Safety
    /// `imagebase` and `historytable` must be as on Windows.
    pub unsafe fn RtlLookupFunctionEntry(
        _controlpc: u64,
        imagebase: *mut u64,
        _historytable: *mut UNWIND_HISTORY_TABLE,
    ) -> *mut IMAGE_RUNTIME_FUNCTION_ENTRY {
        if !imagebase.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *imagebase = 0 };
        }
        core::ptr::null_mut()
    }

    /// Unwinds one frame. Stub: with no unwind tables ([`RtlLookupFunctionEntry`])
    /// callers never reach this; the context is left as it is.
    ///
    /// # Safety
    /// `contextrecord` must point to a live `CONTEXT`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn RtlVirtualUnwind(
        _handlertype: RTL_VIRTUAL_UNWIND_HANDLER_TYPE,
        _imagebase: u64,
        _controlpc: u64,
        _functionentry: *const IMAGE_RUNTIME_FUNCTION_ENTRY,
        _contextrecord: *mut CONTEXT,
        _handlerdata: *mut *mut core::ffi::c_void,
        _establisherframe: *mut u64,
        _contextpointers: *mut KNONVOLATILE_CONTEXT_POINTERS,
    ) -> EXCEPTION_ROUTINE {
        None
    }

    /// Walks the calling stack, over the C library's `backtrace`.
    ///
    /// # Safety
    /// `backtrace` must be writable for `framestocapture` pointers.
    pub unsafe fn RtlCaptureStackBackTrace(
        framestoskip: u32,
        framestocapture: u32,
        backtrace: *mut *mut core::ffi::c_void,
        backtracehash: *mut u32,
    ) -> u16 {
        if backtracehash.is_null() {
            // Nothing to hash into.
        } else {
            // SAFETY: the caller's out pointer, when not null.
            unsafe { *backtracehash = 0 };
        }
        if backtrace.is_null() || framestocapture == 0 {
            return 0;
        }
        // glibc's unwinder writes return addresses; room for the skipped ones too.
        let want = (framestoskip + framestocapture) as usize;
        let mut frames = vec![core::ptr::null_mut::<core::ffi::c_void>(); want];
        // SAFETY: a buffer of `want` pointers.
        let got = unsafe { libc_backtrace(frames.as_mut_ptr(), want as i32) }.max(0) as usize;
        let taken = got
            .saturating_sub(framestoskip as usize)
            .min(framestocapture as usize);
        // SAFETY: `taken` frames are in `frames`, the caller's buffer has room.
        unsafe {
            core::ptr::copy_nonoverlapping(
                frames.as_ptr().add(framestoskip as usize),
                backtrace,
                taken,
            )
        };
        taken as u16
    }

    unsafe extern "C" {
        fn backtrace(buffer: *mut *mut core::ffi::c_void, size: i32) -> i32;
    }

    /// The C library's `backtrace`, under a plain name.
    ///
    /// # Safety
    /// `buffer` must be valid for `size` pointers.
    unsafe fn libc_backtrace(buffer: *mut *mut core::ffi::c_void, size: i32) -> i32 {
        // SAFETY: the caller's buffer and size.
        unsafe { backtrace(buffer, size) }
    }

    /// Makes written code visible to the instruction stream. x86-64 keeps
    /// instructions and data coherent, so this is a no-op that succeeds.
    ///
    /// # Safety
    /// As on Windows: the range should be code the caller wrote.
    pub unsafe fn FlushInstructionCache(
        _process: HANDLE,
        _base_address: *const core::ffi::c_void,
        _size: usize,
    ) -> BOOL {
        TRUE
    }

    /// Reads this process's memory with the kernel checking access during the copy.
    ///
    /// # Safety
    /// `lpbuffer` must be writable for `nsize` bytes.
    #[cfg(target_os = "linux")]
    pub unsafe fn ReadProcessMemory(
        hprocess: HANDLE,
        lpbaseaddress: *const core::ffi::c_void,
        lpbuffer: *mut core::ffi::c_void,
        nsize: usize,
        lpnumberofbytesread: *mut usize,
    ) -> BOOL {
        if hprocess.is_null() || lpbaseaddress.is_null() || lpbuffer.is_null() {
            return FALSE;
        }
        let local = libc::iovec {
            iov_base: lpbuffer,
            iov_len: nsize,
        };
        let remote = libc::iovec {
            iov_base: lpbaseaddress.cast_mut(),
            iov_len: nsize,
        };
        // SAFETY: both vectors live through the call. The kernel validates the mapped ranges.
        let read = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        let copied = if read >= 0 {
            Some(read as usize)
        } else if matches!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM | libc::EACCES | libc::ENOSYS)
        ) {
            // Some Linux runtimes disable process_vm_readv even for self-reads.
            read_through_pipe(lpbaseaddress, lpbuffer, nsize)
        } else {
            None
        };
        if !lpnumberofbytesread.is_null() {
            // SAFETY: the caller supplied a writable count.
            unsafe { *lpnumberofbytesread = copied.unwrap_or(0) };
        }
        BOOL::from(copied == Some(nsize))
    }

    #[cfg(target_os = "linux")]
    fn read_through_pipe(
        source: *const core::ffi::c_void,
        destination: *mut core::ffi::c_void,
        len: usize,
    ) -> Option<usize> {
        use std::os::fd::AsRawFd;

        let (reader, writer) = std::io::pipe().ok()?;
        let mut copied = 0;
        while copied < len {
            let src = source.wrapping_byte_add(copied);
            let dst = destination.wrapping_byte_add(copied);
            // A page-sized write fits in an empty pipe. Stop at page boundaries to report partial copies.
            let size = (len - copied)
                .min(4096 - src.addr() % 4096)
                .min(4096 - dst.addr() % 4096);
            // SAFETY: the kernel checks both pointers during the copy.
            let staged = unsafe { libc::write(writer.as_raw_fd(), src, size) };
            if staged <= 0 {
                break;
            }
            let read = unsafe { libc::read(reader.as_raw_fd(), dst, staged as usize) };
            if read <= 0 {
                break;
            }
            copied += read as usize;
            if read != staged {
                break;
            }
        }
        Some(copied)
    }
}
