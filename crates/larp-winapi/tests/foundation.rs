//! The facade's foundation and the first D3D12 slice: events, fences and
//! queues over Vulkan.
//!
//! The D3D12 tests skip when there is no Vulkan device.

use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::core::Interface;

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
