//! Section objects, views and placeholders: a section's pages mapped at a
//! placeholder address, shared between views and between opens of a name.
//!
//! These exercise larp-winsys's own implementation, which is the non-Windows
//! one; on Windows the crate is `windows-sys` itself.
#![cfg(not(windows))]

use core::ffi::c_void;
use std::sync::{Mutex, MutexGuard};

use larp_winsys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use larp_winsys::Win32::System::Memory::{
    CreateFileMappingW, MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_FREE, MEM_MAPPED,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE,
    SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualQuery,
};
use larp_winsys::Win32::System::Threading::GetCurrentProcess;

/// The region table and the section registry are process-wide; the tests
/// share them, so they run one at a time.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The region at `at`, as `VirtualQuery` reports it.
fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a local structure of the right size.
    let n = unsafe { VirtualQuery(at as *const c_void, &mut info, core::mem::size_of_val(&info)) };
    assert_eq!(n, core::mem::size_of_val(&info));
    info
}

/// Reserves `size` bytes as a placeholder and checks it reads as reserved.
fn reserve_placeholder(size: usize) -> usize {
    // SAFETY: a fresh reservation of our own.
    let base = unsafe {
        VirtualAlloc2(
            core::ptr::null_mut(),
            core::ptr::null(),
            size,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            core::ptr::null_mut(),
            0,
        )
    } as usize;
    assert_ne!(base, 0, "{}", std::io::Error::last_os_error());
    let info = query(base);
    assert_eq!(info.State, MEM_RESERVE);
    assert_eq!(info.AllocationBase as usize, base);
    assert_eq!(info.RegionSize, size);
    base
}

/// A section of `size` bytes, `protect` being a `PAGE_*` and `SEC_*` mix.
fn section(size: usize, protect: u32, name: *const u16) -> *mut c_void {
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            core::ptr::null(),
            protect,
            0,
            size as u32,
            name,
        )
    };
    assert!(!handle.is_null(), "{}", std::io::Error::last_os_error());
    handle
}

/// Maps `size` bytes of `section` at `base`, replacing the placeholder there.
fn map_at(section: *mut c_void, base: usize, size: usize) -> *mut c_void {
    // SAFETY: `base` is a placeholder of exactly `size` bytes.
    let view = unsafe {
        MapViewOfFile3(
            section,
            GetCurrentProcess(),
            base as *const c_void,
            0,
            size,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            core::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(view.Value as usize, base);
    view.Value
}

/// Releases the placeholder at `base`.
fn release(base: usize) {
    // SAFETY: a placeholder of ours, released whole.
    assert_ne!(unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }, 0);
}

#[test]
fn a_placeholder_splits_and_joins() {
    let _serial = serial();
    const PAGE: usize = 4096;
    const SIZE: usize = 4 * PAGE;
    let base = reserve_placeholder(SIZE);
    // SAFETY: inside our placeholder, keeping the page as a placeholder.
    assert_ne!(
        unsafe {
            VirtualFree(
                (base + PAGE) as *mut c_void,
                PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        },
        0
    );
    // Three placeholders now, each its own allocation.
    for (at, len) in [
        (base, PAGE),
        (base + PAGE, PAGE),
        (base + 2 * PAGE, 2 * PAGE),
    ] {
        let info = query(at);
        assert_eq!(info.State, MEM_RESERVE);
        assert_eq!(info.AllocationBase as usize, at);
        assert_eq!(info.RegionSize, len);
    }
    // Joining them back makes one placeholder of the whole range.
    // SAFETY: adjacent placeholders of ours covering exactly the range.
    assert_ne!(
        unsafe {
            VirtualFree(
                base as *mut c_void,
                SIZE,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
        },
        0
    );
    let info = query(base);
    assert_eq!(info.AllocationBase as usize, base);
    assert_eq!(info.RegionSize, SIZE);
    release(base);
}

#[test]
fn a_section_maps_into_a_placeholder_and_unmaps_preserving_it() {
    let _serial = serial();
    const SIZE: usize = 1 << 20;
    let base = reserve_placeholder(SIZE);
    let section = section(SIZE, PAGE_READWRITE | SEC_COMMIT, core::ptr::null());
    let view = map_at(section, base, SIZE);

    // A pattern written through the view reads back through it.
    // SAFETY: the whole view is committed read-write memory.
    unsafe { core::ptr::write_bytes(view.cast::<u8>(), 0xA5, SIZE) };
    // SAFETY: as above.
    unsafe {
        assert_eq!(view.cast::<u8>().read(), 0xA5);
        assert_eq!(view.cast::<u8>().add(SIZE - 1).read(), 0xA5);
    }

    let info = query(base);
    assert_eq!(info.State, MEM_COMMIT);
    assert_eq!(info.Type, MEM_MAPPED);
    assert_eq!(info.AllocationBase as usize, base);
    assert_eq!(info.RegionSize, SIZE);
    assert_eq!(info.Protect, PAGE_READWRITE);

    // Unmapping with the placeholder kept leaves it reserved, whole.
    // SAFETY: our view, taken away once.
    assert_ne!(
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                larp_winsys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view },
                MEM_PRESERVE_PLACEHOLDER,
            )
        },
        0
    );
    let info = query(base);
    assert_eq!(info.State, MEM_RESERVE);
    assert_eq!(info.AllocationBase as usize, base);
    assert_eq!(info.RegionSize, SIZE);

    release(base);
    assert_eq!(query(base).State, MEM_FREE);
    // SAFETY: our handle, closed once.
    assert_ne!(unsafe { CloseHandle(section) }, 0);
}

#[test]
fn a_named_section_is_shared_by_a_second_open() {
    let _serial = serial();
    const SIZE: usize = 64 << 10;
    let name: Vec<u16> = "larp-test-shared-section\0".encode_utf16().collect();
    let first = section(SIZE, PAGE_READWRITE | SEC_COMMIT, name.as_ptr());
    let second = section(SIZE, PAGE_READWRITE | SEC_COMMIT, name.as_ptr());
    assert_ne!(first, second, "each open is its own handle");
    // SAFETY: reads this thread's last error, set by the open above.
    let error = unsafe { larp_winsys::Win32::Foundation::GetLastError() };
    assert_eq!(
        error, 183,
        "the second open of a name says ERROR_ALREADY_EXISTS"
    );

    let base1 = reserve_placeholder(SIZE);
    let view1 = map_at(first, base1, SIZE);
    let base2 = reserve_placeholder(SIZE);
    let view2 = map_at(second, base2, SIZE);

    // What one view writes, the other sees: one section's pages.
    // SAFETY: both views are committed read-write memory of SIZE bytes.
    unsafe {
        core::ptr::write_bytes(view1.cast::<u8>(), 0x3C, SIZE);
        assert_eq!(view2.cast::<u8>().read(), 0x3C);
        assert_eq!(view2.cast::<u8>().add(SIZE - 1).read(), 0x3C);
        view2.cast::<u8>().write(0x77);
        assert_eq!(view1.cast::<u8>().read(), 0x77);
    }

    // Both views go, the placeholders stay and are released.
    for (section, view, base) in [(first, view1, base1), (second, view2, base2)] {
        let address = larp_winsys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view };
        // SAFETY: our view, taken away once.
        assert_ne!(
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), address, MEM_PRESERVE_PLACEHOLDER) },
            0
        );
        release(base);
        // SAFETY: our handle, closed once.
        assert_ne!(unsafe { CloseHandle(section) }, 0);
    }
}

#[test]
fn sec_reserve_pages_read_zero_and_commit_on_demand() {
    let _serial = serial();
    const SIZE: usize = 3 * 4096;
    let base = reserve_placeholder(SIZE);
    let section = section(SIZE, PAGE_READWRITE | SEC_RESERVE, core::ptr::null());
    let view = map_at(section, base, SIZE);

    // The view is of reserved pages: mapped, but uncommitted in the section.
    let info = query(base);
    assert_eq!(info.State, MEM_RESERVE);
    assert_eq!(info.Type, MEM_MAPPED);

    // The sparse file's untouched pages read zero before any write.
    for i in 0..SIZE {
        // SAFETY: the view is mapped read-write for SIZE bytes.
        assert_eq!(unsafe { view.cast::<u8>().add(i).read() }, 0);
    }

    // Committing through the view commits the pages, and writes land.
    // SAFETY: the whole view is inside the mapping.
    let committed = unsafe { VirtualAlloc(base as *const c_void, SIZE, MEM_COMMIT, PAGE_READWRITE) };
    assert_eq!(committed as usize, base);
    assert_eq!(query(base).State, MEM_COMMIT);
    // SAFETY: committed read-write memory.
    unsafe {
        core::ptr::write_bytes(view.cast::<u8>(), 0x5A, SIZE);
        assert_eq!(view.cast::<u8>().read(), 0x5A);
        assert_eq!(view.cast::<u8>().add(SIZE - 1).read(), 0x5A);
    }

    let address = larp_winsys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view };
    // SAFETY: our view, taken away once, the placeholder kept.
    assert_ne!(
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), address, MEM_PRESERVE_PLACEHOLDER) },
        0
    );
    release(base);
    // SAFETY: our handle, closed once.
    assert_ne!(unsafe { CloseHandle(section) }, 0);
}
