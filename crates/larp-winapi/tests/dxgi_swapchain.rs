//! The DXGI swap chain on the Vulkan host, end to end.
//!
//! A window made through the Win32 facade (a real X11 window on Linux), a
//! D3D12 device on Vulkan, a DXGI factory and a swap chain for the `HWND`.
//! Each frame clears the current back buffer through a D3D12 command list
//! with an RTV on the swap chain resource, copies it to a readback buffer
//! (proving what was drawn), presents it (proving the X server took the
//! frame), and acquires again; then the swap chain is resized and presents
//! once more.
//!
//! Skips cleanly when there is no X display or no Vulkan device.

#![cfg(target_os = "linux")]

use std::mem::ManuallyDrop;
use std::ptr::null_mut;

use larp_winapi::w;
use larp_winapi::Win32::Foundation::*;
use larp_winapi::Win32::Graphics::Direct3D12::*;
use larp_winapi::Win32::Graphics::Dxgi::Common::*;
use larp_winapi::Win32::System::Threading::*;
use larp_winapi::Win32::UI::WindowsAndMessaging::*;
use larp_winapi::core::Interface;

use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};

fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    }
}

fn committed(
    device: &ID3D12Device,
    ty: D3D12_HEAP_TYPE,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let properties = D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    device
        .CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
        .expect("CreateCommittedResource");
    made.expect("a committed resource")
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn map_read(resource: &ID3D12Resource, len: usize) -> Vec<u8> {
    let mut pointer: *mut core::ffi::c_void = null_mut();
    let range = D3D12_RANGE { Begin: 0, End: len };
    unsafe {
        resource.Map(0, Some(&range), Some(&mut pointer)).expect("Map");
        assert!(!pointer.is_null());
        let bytes = std::slice::from_raw_parts(pointer.cast::<u8>(), len).to_vec();
        resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        bytes
    }
}

/// Signals `fence` to `value` on the queue and waits for it.
fn wait_for(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
    queue.Signal(fence, value).expect("Signal");
    let event = CreateEventW(None, false, false, None).expect("event");
    fence.SetEventOnCompletion(value, event).expect("SetEventOnCompletion");
    let result = WaitForSingleObject(event, 30_000);
    CloseHandle(event);
    assert_eq!(result, WAIT_OBJECT_0, "the GPU did not reach fence value {value}");
}

fn allocator_and_list(
    device: &ID3D12Device,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let allocator: ID3D12CommandAllocator =
        device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
    let list: ID3D12GraphicsCommandList =
        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
            .expect("list");
    (allocator, list)
}

/// The bytes a clear of `color` writes to `format`: the channels in the
/// format's memory order, sRGB-encoded when the format is an sRGB one.
fn expected_pixel(format: DXGI_FORMAT, color: [f32; 4]) -> [u8; 4] {
    let srgb = matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
    );
    let channel = |value: f32| -> u8 {
        let value = value.clamp(0.0, 1.0);
        let value = if srgb {
            if value <= 0.003_130_8 {
                12.92 * value
            } else {
                1.055 * value.powf(1.0 / 2.4) - 0.055
            }
        } else {
            value
        };
        (value * 255.0).round() as u8
    };
    let [r, g, b, a] = color.map(channel);
    match format {
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => [b, g, r, a],
        _ => [r, g, b, a],
    }
}

/// Clears the current back buffer, reads it back, and presents it.
///
/// Returns the first pixel of the back buffer as the readback saw it.
fn frame(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    swapchain: &IDXGISwapChain3,
    fence_value: u64,
    color: [f32; 4],
) -> [u8; 4] {
    let index = unsafe { swapchain.GetCurrentBackBufferIndex() };
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    let desc = back.GetDesc();
    let (width, height) = (desc.Width as u32, desc.Height.max(1));
    let pitch = (width * 4).div_ceil(256) * 256;
    let readback = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        buffer_desc(pitch as u64 * height as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let rtv_heap: ID3D12DescriptorHeap = device
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            ..Default::default()
        })
        .expect("rtv heap");
    let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
    device.CreateRenderTargetView(&back, None, rtv);

    let (allocator, list) = allocator_and_list(device);
    unsafe {
        list.ClearRenderTargetView(rtv, &color, None);
        list.ResourceBarrier(&[transition(
            &back,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let mut destination = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: desc.Format,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        let mut source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(back.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
        // The windows-shaped structs do not own their interface fields.
        ManuallyDrop::drop(&mut source.pResource);
        ManuallyDrop::drop(&mut destination.pResource);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    queue.ExecuteCommandLists(&[Some(command_list)]);
    wait_for(queue, fence, fence_value);

    let pixel: [u8; 4] = map_read(&readback, 4).try_into().expect("four bytes");
    // The frame reaches the X server here: Present returns S_OK.
    let result = unsafe { swapchain.Present(0, DXGI_PRESENT(0)) };
    assert_eq!(result, S_OK, "Present returned {result:?}");
    // Release the RTV before the next frame (and any resize).
    drop(rtv_heap);
    drop(allocator);
    pixel
}

#[test]
fn a_swap_chain_clears_presents_acquires_and_resizes() {
    // A window through the facade: on Linux it is a real X11 window.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("larp-swapchain"),
            w!("larp swap chain test"),
            WINDOW_STYLE(0),
            0,
            0,
            320,
            240,
            None,
            None,
            None,
            None,
        )
    }
    .expect("window");
    let extensions = instance_extensions(hwnd);
    if extensions.is_empty() {
        eprintln!("skipping: no X display");
        return;
    }

    // A Vulkan instance that can make the window's surface, and a device on
    // it (the DXGI facade then presents through that device).
    let mut options = InstanceOptions::from_env();
    for extension in extensions {
        options = options.extension(extension);
    }
    let Ok(instance) = Instance::new(&options) else {
        eprintln!("skipping: no Vulkan instance");
        return;
    };
    let Some(surface) = create_surface(hwnd, &instance) else {
        eprintln!("skipping: no Vulkan surface");
        return;
    };
    let device = match Device::new(
        &instance,
        &DeviceOptions {
            prefer_nvidia: true,
            surface: Some(surface.handle()),
            ..Default::default()
        },
    ) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("skipping: no Vulkan device ({error})");
            return;
        }
    };
    drop(surface);
    let device = ID3D12Device::from_vulkan(device);

    let queue: ID3D12CommandQueue = device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue");
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .expect("factory");
    // The factory enumerates the Vulkan adapters.
    let factory1: IDXGIFactory1 = factory.cast().expect("factory1");
    let adapter: IDXGIAdapter1 = unsafe { factory1.EnumAdapters1(0) }.expect("an adapter");
    let adapter_desc = unsafe { adapter.GetDesc1() }.expect("adapter description");
    assert!(adapter_desc.VendorId != 0, "the adapter has a vendor");

    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: 320,
        Height: 240,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        ..Default::default()
    };
    let swapchain: IDXGISwapChain1 = unsafe {
        factory.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
    }
    .expect("swap chain");
    let swapchain: IDXGISwapChain3 = swapchain.cast().expect("swap chain 3");

    // Frame 1: clear to a known colour, read it back, present it.
    let color = [1.0f32, 0.5, 0.25, 1.0];
    let index = unsafe { swapchain.GetCurrentBackBufferIndex() };
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    let format = back.GetDesc().Format;
    drop(back);
    let pixel = frame(&device, &queue, &fence, &swapchain, 1, color);
    let expected = expected_pixel(format, color);
    for (got, want) in pixel.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "presented pixel {pixel:?}, wanted about {expected:?} (format {format:?})"
        );
    }

    // Frame 2: the acquire after Present gave a new back buffer; present it
    // too (a second colour so a stale image would not pass).
    let second = [0.0f32, 1.0, 0.0, 1.0];
    let pixel = frame(&device, &queue, &fence, &swapchain, 2, second);
    let expected = expected_pixel(format, second);
    for (got, want) in pixel.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "second pixel {pixel:?}, wanted about {expected:?} (format {format:?})"
        );
    }

    // Resize (to the window's size) and present once more.
    let index = unsafe { swapchain.GetCurrentBackBufferIndex() };
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    drop(back);
    unsafe {
        swapchain
            .ResizeBuffers(0, 0, 0, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0))
            .expect("ResizeBuffers");
    }
    let third = [0.0f32, 0.0, 1.0, 1.0];
    let pixel = frame(&device, &queue, &fence, &swapchain, 3, third);
    let expected = expected_pixel(format, third);
    for (got, want) in pixel.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "resized pixel {pixel:?}, wanted about {expected:?} (format {format:?})"
        );
    }

    // And the window closes with its display connection.
    unsafe { DestroyWindow(hwnd) };
}

/// The facade's own device constructor (no surface prepared by the caller)
/// still gets an instance with the window-system extensions, so a swap
/// chain can be made for a window and presented.
#[test]
fn the_default_device_presents_to_a_window() {
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("larp-swapchain-default"),
            w!("larp swap chain default device"),
            WINDOW_STYLE(0),
            0,
            0,
            256,
            192,
            None,
            None,
            None,
            None,
        )
    }
    .expect("window");
    if instance_extensions(hwnd).is_empty() {
        eprintln!("skipping: no X display");
        return;
    }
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
    let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .expect("factory");
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: 256,
        Height: 192,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        ..Default::default()
    };
    let swapchain = match unsafe {
        factory.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
    } {
        Ok(swapchain) => swapchain,
        Err(error) => {
            // The graphics queue family may not present to this surface.
            eprintln!("skipping: the default device cannot present here ({error})");
            unsafe { DestroyWindow(hwnd) };
            return;
        }
    };
    let swapchain: IDXGISwapChain3 = swapchain.cast().expect("swap chain 3");
    let color = [0.25f32, 0.5, 0.75, 1.0];
    let index = unsafe { swapchain.GetCurrentBackBufferIndex() };
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    let format = back.GetDesc().Format;
    drop(back);
    let pixel = frame(&device, &queue, &fence, &swapchain, 1, color);
    let expected = expected_pixel(format, color);
    for (got, want) in pixel.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "presented pixel {pixel:?}, wanted about {expected:?} (format {format:?})"
        );
    }
    unsafe { DestroyWindow(hwnd) };
}


/// Copies the current back buffer into a fresh readback buffer and returns
/// its first four bytes: what the D3D12 side still sees in `GetBuffer`.
fn read_back_buffer(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    swapchain: &IDXGISwapChain3,
    index: u32,
    fence_value: u64,
) -> [u8; 4] {
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    let desc = back.GetDesc();
    let (width, height) = (desc.Width as u32, desc.Height.max(1));
    let pitch = (width * 4).div_ceil(256) * 256;
    let readback = committed(
        device,
        D3D12_HEAP_TYPE_READBACK,
        buffer_desc(pitch as u64 * height as u64),
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let (allocator, list) = allocator_and_list(device);
    unsafe {
        list.ResourceBarrier(&[transition(
            &back,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        let mut destination = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: desc.Format,
                        Width: width,
                        Height: height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        let mut source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(back.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
        ManuallyDrop::drop(&mut source.pResource);
        ManuallyDrop::drop(&mut destination.pResource);
        list.Close().expect("Close");
    }
    let command_list: ID3D12CommandList = list.cast().expect("command list");
    unsafe { queue.ExecuteCommandLists(&[Some(command_list)]) };
    wait_for(queue, fence, fence_value);
    map_read(&readback, 4).try_into().expect("four bytes")
}

#[test]
fn a_presented_back_buffer_still_holds_the_frame_after_present() {
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("larp-swapchain-present"),
            w!("larp swap chain present readback"),
            WINDOW_STYLE(0),
            0,
            0,
            320,
            240,
            None,
            None,
            None,
            None,
        )
    }
    .expect("window");
    let extensions = instance_extensions(hwnd);
    if extensions.is_empty() {
        eprintln!("skipping: no X display");
        return;
    }
    let mut options = InstanceOptions::from_env();
    for extension in extensions {
        options = options.extension(extension);
    }
    let Ok(instance) = Instance::new(&options) else {
        eprintln!("skipping: no Vulkan instance");
        return;
    };
    let Some(surface) = create_surface(hwnd, &instance) else {
        eprintln!("skipping: no Vulkan surface");
        return;
    };
    let device = match Device::new(
        &instance,
        &DeviceOptions {
            prefer_nvidia: true,
            surface: Some(surface.handle()),
            ..Default::default()
        },
    ) {
        Ok(device) => device,
        Err(error) => {
            eprintln!("skipping: no Vulkan device ({error})");
            return;
        }
    };
    drop(surface);
    let device = ID3D12Device::from_vulkan(device);
    let queue: ID3D12CommandQueue = device
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .expect("queue");
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
    let factory: IDXGIFactory2 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }
        .expect("factory");
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: 320,
        Height: 240,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        Scaling: DXGI_SCALING_STRETCH,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        ..Default::default()
    };
    let swapchain: IDXGISwapChain1 = unsafe {
        factory.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
    }
    .expect("swap chain");
    let swapchain: IDXGISwapChain3 = swapchain.cast().expect("swap chain 3");

    // The drawn frame, read before Present...
    let color = [0.25f32, 0.75, 0.5, 1.0];
    let index = unsafe { swapchain.GetCurrentBackBufferIndex() };
    let back: ID3D12Resource = unsafe { swapchain.GetBuffer(index) }.expect("back buffer");
    let format = back.GetDesc().Format;
    drop(back);
    let before = frame(&device, &queue, &fence, &swapchain, 1, color);
    let expected = expected_pixel(format, color);
    for (got, want) in before.iter().zip(expected) {
        assert!(got.abs_diff(want) <= 1, "pixel before Present {before:?}");
    }
    // ...and the same content after Present. The acquire happened inside
    // Present, after the drawing list ran, so if the ordering is wrong this
    // readback is a different (often blank) image.
    let after = read_back_buffer(&device, &queue, &fence, &swapchain, index, 2);
    for (got, want) in after.iter().zip(expected) {
        assert!(
            got.abs_diff(want) <= 1,
            "the presented frame is gone after Present: {after:?}, wanted about {expected:?}"
        );
    }
    unsafe { DestroyWindow(hwnd) };
}
