//! `ID3D12Heap` over a Vulkan [`MemoryBlock`].
//!
//! A D3D12 heap is a reservation of memory that resources are placed in.
//! Vulkan's equivalent is one `VkDeviceMemory` allocation: a
//! [`larp_vk::heaps::MemoryBlock`]. The heap's description decides its size,
//! memory type and whether the CPU can map it.

use ash::vk;

use larp_vk::device::Device;
use larp_vk::heaps::MemoryBlock;

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
};
use crate::core::{Error, Result};

use super::{HasObject, ID3D12Heap};

/// The memory properties a heap type asks Vulkan for.
pub fn memory_flags(properties: D3D12_HEAP_PROPERTIES) -> vk::MemoryPropertyFlags {
    if properties.Type == D3D12_HEAP_TYPE_UPLOAD {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    } else if properties.Type == D3D12_HEAP_TYPE_READBACK {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED
    } else if properties.Type == D3D12_HEAP_TYPE_DEFAULT {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    } else if properties.Type == D3D12_HEAP_TYPE_CUSTOM && properties.CPUPageProperty.0 != 0 {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    } else {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    }
}

/// A D3D12 heap.
pub struct HeapState {
    pub device: Device,
    pub desc: D3D12_HEAP_DESC,
    pub block: MemoryBlock,
}

impl HeapState {
    pub fn desc(&self) -> D3D12_HEAP_DESC {
        self.desc
    }

    pub fn block(&self) -> &MemoryBlock {
        &self.block
    }

    pub fn properties(&self) -> D3D12_HEAP_PROPERTIES {
        self.desc.Properties
    }

    pub fn flags(&self) -> D3D12_HEAP_FLAGS {
        self.desc.Flags
    }
}

impl std::fmt::Debug for HeapState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeapState")
            .field("desc", &self.desc)
            .field("block", &self.block)
            .finish()
    }
}

/// Makes a heap of `desc`: one Vulkan memory allocation of its size, in
/// memory matching its type.
pub fn create(device: &Device, desc: &D3D12_HEAP_DESC) -> Result<HeapState> {
    if desc.SizeInBytes == 0 {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    // The memory types the heap allows: every type the device has, narrowed
    // by the properties asked for.
    let properties = device.memory_properties();
    let type_bits = (0..properties.memory_type_count)
        .filter(|index| {
            properties.memory_types_as_slice()[*index as usize]
                .property_flags
                .contains(memory_flags(desc.Properties))
        })
        .fold(0u32, |bits, index| bits | (1 << index));
    let type_bits = if type_bits != 0 {
        type_bits
    } else {
        // No type has every property: let the block choose the closest.
        (1 << properties.memory_type_count) - 1
    };
    let block = MemoryBlock::with_device_address(
        device,
        desc.SizeInBytes,
        type_bits,
        memory_flags(desc.Properties),
        device.features().buffer_device_address,
    )
    .map_err(|_| Error::from_hresult(E_OUTOFMEMORY))?;
    Ok(HeapState {
        device: device.clone(),
        desc: *desc,
        block,
    })
}

impl super::ID3D12Device {
    /// Creates a heap: one Vulkan memory allocation.
    pub fn CreateHeap<T>(
        &self,
        pdesc: *const D3D12_HEAP_DESC,
        result__: *mut Option<T>,
    ) -> Result<()>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        if result__.is_null() {
            return Err(Error::from_hresult(E_INVALIDARG));
        }
        let state = create(&device, desc)?;
        let heap = ID3D12Heap {
            object: std::sync::Arc::new(super::Object {
                kind: super::Kind::Heap(state),
            }),
        };
        let made = T::try_from_object(heap.object_ptr().cast())?;
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = Some(made) };
        Ok(())
    }
}

impl ID3D12Heap {
    /// The heap behind the interface.
    pub fn heap_state(&self) -> &HeapState {
        match &self.object.kind {
            super::Kind::Heap(state) => state,
            _ => unreachable!("the interface kind matches the object"),
        }
    }

    /// The heap description.
    pub fn GetDesc(&self) -> D3D12_HEAP_DESC {
        self.heap_state().desc()
    }

    /// The Vulkan memory block behind it.
    pub fn block(&self) -> &MemoryBlock {
        self.heap_state().block()
    }
}
