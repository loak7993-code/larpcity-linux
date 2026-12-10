//! The facade's foundation and the first D3D12 slice: events, fences and
//! queues over Vulkan.
//!
//! The D3D12 tests skip when there is no Vulkan device.

use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

#[cfg(target_os = "linux")]
#[test]
fn residency_queries_preserve_input_order_across_batches_and_gaps() {
    use larp_winapi::Win32::System::ProcessStatus::*;

    let bytes = vec![1u8; 258 * 4096];
    let first = bytes.as_ptr() as usize;
    let mut addresses: Vec<_> = (0..258).map(|page| first + page * 4096).collect();
    addresses.extend([0, first + 4096, first, first, usize::MAX]);
    let mut entries: Vec<_> = addresses
        .iter()
        .map(|&addr| PSAPI_WORKING_SET_EX_INFORMATION {
            VirtualAddress: addr as *mut _,
            ..Default::default()
        })
        .collect();

    // SAFETY: the query writes one result per entry and never dereferences the queried addresses.
    unsafe {
        assert_eq!(
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                entries.as_mut_ptr().cast(),
                size_of_val(entries.as_slice()) as u32
            ),
            TRUE
        );
        for (entry, addr) in entries.iter().zip(addresses) {
            assert_eq!(
                entry.VirtualAttributes.Flags,
                usize::from((first..first + bytes.len()).contains(&addr))
            );
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn process_memory_reads_cross_readable_mappings_and_report_short_copies() {
    use larp_winapi::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Memory::*};

    // SAFETY: the test owns both pages until VirtualFree and supplies writable output buffers.
    unsafe {
        let base = VirtualAlloc(
            std::ptr::null(),
            8192,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
        .cast::<u8>();
        assert!(!base.is_null());
        base.add(4095).write(21);
        base.add(4096).write(34);
        let mut old = 0;
        let mut bytes = [0u8; 2];
        let mut read = 0;
        assert_eq!(
            VirtualProtect(base.add(4096).cast(), 4096, PAGE_READONLY, &mut old),
            TRUE
        );
        assert_eq!(
            ReadProcessMemory(
                GetCurrentProcess(),
                base.add(4095).cast(),
                bytes.as_mut_ptr().cast(),
                2,
                &mut read
            ),
            TRUE
        );
        assert_eq!((bytes, read), ([21, 34], 2));
        assert_eq!(
            VirtualProtect(base.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old),
            TRUE
        );
        bytes = [0; 2];
        assert_eq!(
            ReadProcessMemory(
                GetCurrentProcess(),
                base.add(4095).cast(),
                bytes.as_mut_ptr().cast(),
                2,
                &mut read
            ),
            FALSE
        );
        assert_eq!((bytes, read), ([21, 0], 1));
        assert_eq!(VirtualFree(base.cast(), 0, MEM_RELEASE), TRUE);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn virtual_query_observes_external_protection_changes_and_free_regions() {
    use larp_winapi::Win32::System::Memory::*;
    let query = |address| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: VirtualQuery only inspects the address and fills the supplied structure.
        assert_eq!(unsafe { VirtualQuery(address, &mut info, size_of_val(&info)) }, size_of_val(&info));
        info
    };

    // SAFETY: the middle page belongs to this allocation until VirtualFree.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 * 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert!(!base.is_null());
        let middle = base.byte_add(4096);
        assert_eq!(query(middle).Protect, PAGE_READWRITE);
        assert_eq!(libc::mprotect(middle, 4096, libc::PROT_READ), 0);
        let info = query(middle.byte_add(7));
        assert_eq!((info.BaseAddress, info.RegionSize, info.State, info.Protect), (middle, 4096, MEM_COMMIT, PAGE_READONLY));
        assert_eq!(VirtualFree(base, 0, MEM_RELEASE), TRUE);
    }
    assert_eq!(query(std::ptr::null()).State, MEM_FREE);
    assert_eq!(query(usize::MAX as *const _).State, MEM_FREE);
}

#[test]
fn events_are_manual_or_auto_reset() {
    let event = CreateEventW(None, false, false, None).expect("event");
    assert_eq!(WaitForSingleObject(event, 0), WAIT_TIMEOUT);
    assert_eq!(SetEvent(event), TRUE);
    assert_eq!(WaitForSingleObject(event, 0), WAIT_OBJECT_0);
    // An automatic event is lowered by the wait that saw it.
    assert_eq!(WaitForSingleObject(event, 0), WAIT_TIMEOUT);
    assert_eq!(CloseHandle(event), TRUE);

    let manual = CreateEventW(None, true, false, None).expect("manual event");
    assert_eq!(SetEvent(manual), TRUE);
    assert_eq!(WaitForSingleObject(manual, 0), WAIT_OBJECT_0);
    assert_eq!(WaitForSingleObject(manual, 0), WAIT_OBJECT_0);
    assert_eq!(ResetEvent(manual), TRUE);
    assert_eq!(WaitForSingleObject(manual, 0), WAIT_TIMEOUT);
    assert_eq!(CloseHandle(manual), TRUE);
}

#[test]
fn a_closed_handle_is_not_waitable() {
    let event = CreateEventW(None, false, false, None).expect("event");
    assert_eq!(CloseHandle(event), TRUE);
    assert_eq!(WaitForSingleObject(event, 0), WAIT_FAILED);
    assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
}

#[test]
fn a_fence_signals_an_event() {
    let Ok(device) = ID3D12Device::new() else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let queue: ID3D12CommandQueue = device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue");
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    assert_eq!(fence.GetCompletedValue(), 0);
    queue.Signal(&fence, 1).expect("signal");
    assert_eq!(fence.GetCompletedValue(), 1);

    let event = CreateEventW(None, false, false, None).expect("event");
    fence.SetEventOnCompletion(2, event).expect("event on completion");
    assert_eq!(WaitForSingleObject(event, 50), WAIT_TIMEOUT);
    queue.Signal(&fence, 2).expect("signal");
    assert_eq!(WaitForSingleObject(event, 5000), WAIT_OBJECT_0);
    assert_eq!(CloseHandle(event), TRUE);

    let compute: ID3D12CommandQueue = device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        })
        .expect("compute queue");
    assert_eq!(compute.kind(), D3D12_COMMAND_LIST_TYPE_COMPUTE);
}

#[test]
fn interface_versions_of_one_device_share_an_object() {
    let Ok(device) = ID3D12Device::new() else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let luid = device.GetAdapterLuid();
    let device2: ID3D12Device2 = device.cast().expect("device2");
    let device10: ID3D12Device10 = device2.cast().expect("device10");
    assert_eq!(device10.GetAdapterLuid(), luid);
    // A fence is not a device.
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let wrong: larp_winapi::core::Result<ID3D12Device2> = fence.cast();
    assert!(wrong.is_err());
}

/// `XMemVirtualAlloc` makes placeholder reservations and the title frees
/// one with `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` and a size: the range
/// must stay reserved (a placeholder), not disappear or fail.
#[cfg(target_os = "linux")]
#[test]
fn a_placeholder_release_keeps_its_range_reserved() {
    use larp_winapi::Win32::System::Memory::*;
    // SAFETY: the test owns the range until the final VirtualFree.
    unsafe {
        let base = VirtualAlloc(
            std::ptr::null(),
            2 * 4096,
            MEM_RESERVE,
            PAGE_NOACCESS,
        );
        assert!(!base.is_null());
        assert_eq!(
            VirtualFree(base, 2 * 4096, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
            TRUE
        );
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a live address in the range and a local structure.
        assert_eq!(
            VirtualQuery(base, &mut info, size_of_val(&info)),
            size_of_val(&info)
        );
        assert_ne!(info.State, MEM_FREE, "the placeholder stays address space");
        assert_eq!(VirtualFree(base, 0, MEM_RELEASE), TRUE);
    }
}
