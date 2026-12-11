//! `ID3D12DescriptorHeap` and its descriptors.
//!
//! D3D12 hands out two kinds of handles into a descriptor heap: a CPU handle
//! (the address a view is written to) and a GPU handle (the address a shader
//! reads through a descriptor table). Vulkan has no descriptors in memory the
//! CPU writes with a plain store; the closest thing is `VK_EXT_descriptor_buffer`
//! and, for the per-draw binds, push descriptors.
//!
//! The heap here is the D3D12 object: a fixed table of view records, addressed
//! by tagged handles. A view records what it names (resource, kind, range) and
//! is materialized into Vulkan descriptors when a command list binds it (see
//! [`super::d3d12_list`]). The handles are not real GPU addresses:
//! `TODO(port): descriptor-buffer addresses` would put the GPU handle on the
//! heap's descriptor buffer.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;

use larp_vk::device::Device;
use larp_vk::sampler::{Sampler, SamplerInfo};

use crate::Win32::Foundation::*;
use crate::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_CONSTANT_BUFFER_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_FLAGS,
    D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RENDER_TARGET_VIEW_DESC,
    D3D12_SAMPLER_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_STATIC_SAMPLER_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC,
};
use crate::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use crate::core::{Error, Param, Result};

use super::d3d12_format::vk_format;
use super::{HasObject, ID3D12DescriptorHeap, ID3D12Device, ID3D12Resource, Object};

/// Heap ids are process-wide so handles of heaps of different devices never
/// overlap.
static NEXT_HEAP: AtomicU64 = AtomicU64::new(1);

/// The CPU handle space starts above this.
const CPU_BASE: usize = 0x0000_1000;
/// The GPU handle space starts above this.
const GPU_BASE: u64 = 0x8000_0000_0000_0000;

/// The increment size of a heap type, as D3D12 reports it.
pub fn increment_size(ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
        32
    } else {
        64
    }
}

/// What a descriptor names.
#[derive(Clone)]
pub enum View {
    /// A constant buffer view: a GPU address and a size.
    Cbv { location: u64, size: u32 },
    /// A shader resource view of a buffer.
    SrvBuffer {
        resource: Arc<Object>,
        offset: u64,
        range: u64,
        format: vk::Format,
    },
    /// A shader resource view of a texture (the view is made when first
    /// bound).
    SrvImage {
        resource: Arc<Object>,
        format: DXGI_FORMAT,
        view_type: vk::ImageViewType,
        range: vk::ImageSubresourceRange,
        view: Option<vk::ImageView>,
    },
    /// An unordered access view of a buffer.
    UavBuffer {
        resource: Arc<Object>,
        offset: u64,
        range: u64,
        format: vk::Format,
    },
    /// An unordered access view of a texture.
    UavImage {
        resource: Arc<Object>,
        format: DXGI_FORMAT,
        view_type: vk::ImageViewType,
        range: vk::ImageSubresourceRange,
        view: Option<vk::ImageView>,
    },
    /// A render target view.
    Rtv {
        resource: Arc<Object>,
        format: DXGI_FORMAT,
        range: vk::ImageSubresourceRange,
        view: Option<vk::ImageView>,
    },
    /// A depth stencil view.
    Dsv {
        resource: Arc<Object>,
        format: DXGI_FORMAT,
        range: vk::ImageSubresourceRange,
        view: Option<vk::ImageView>,
    },
    /// A sampler.
    Sampler { sampler: vk::Sampler },
}

/// The kind of a descriptor, for tests and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewKind {
    Empty,
    Cbv,
    Srv,
    Uav,
    Rtv,
    Dsv,
    Sampler,
}

impl View {
    pub fn kind(&self) -> ViewKind {
        match self {
            View::Cbv { .. } => ViewKind::Cbv,
            View::SrvBuffer { .. } | View::SrvImage { .. } => ViewKind::Srv,
            View::UavBuffer { .. } | View::UavImage { .. } => ViewKind::Uav,
            View::Rtv { .. } => ViewKind::Rtv,
            View::Dsv { .. } => ViewKind::Dsv,
            View::Sampler { .. } => ViewKind::Sampler,
        }
    }

    /// The resource it names, when it names one.
    pub fn resource(&self) -> Option<&Arc<Object>> {
        match self {
            View::SrvBuffer { resource, .. }
            | View::SrvImage { resource, .. }
            | View::UavBuffer { resource, .. }
            | View::UavImage { resource, .. }
            | View::Rtv { resource, .. }
            | View::Dsv { resource, .. } => Some(resource),
            View::Cbv { .. } | View::Sampler { .. } => None,
        }
    }

    /// The image view, making it on first use.
    pub fn image_view(&mut self) -> Option<vk::ImageView> {
        match self {
            View::SrvImage {
                resource,
                format,
                view_type,
                range,
                view,
            }
            | View::UavImage {
                resource,
                format,
                view_type,
                range,
                view,
            } => {
                if view.is_none() {
                    let state = match &resource.kind {
                        super::Kind::Resource(state) => state,
                        _ => return None,
                    };
                    *view = state.make_view(*format, *view_type, *range).ok();
                }
                *view
            }
            View::Rtv {
                resource,
                format,
                range,
                view,
            }
            | View::Dsv {
                resource,
                format,
                range,
                view,
            } => {
                if view.is_none() {
                    let state = match &resource.kind {
                        super::Kind::Resource(state) => state,
                        _ => return None,
                    };
                    *view = state
                        .make_view(*format, vk::ImageViewType::TYPE_2D, *range)
                        .ok();
                }
                *view
            }
            _ => None,
        }
    }

    /// The buffer range it names (buffer handle, offset, range).
    pub fn buffer_range(&self) -> Option<(vk::Buffer, u64, u64)> {
        match self {
            View::Cbv { .. } => None,
            View::SrvBuffer {
                resource,
                offset,
                range,
                ..
            }
            | View::UavBuffer {
                resource,
                offset,
                range,
                ..
            } => {
                let state = match &resource.kind {
                    super::Kind::Resource(state) => state,
                    _ => return None,
                };
                state.buffer().map(|buffer| (buffer, *offset, *range))
            }
            _ => None,
        }
    }
}

impl std::fmt::Debug for View {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("View").field("kind", &self.kind()).finish()
    }
}

pub(super) struct DescriptorSlots {
    views: Vec<Option<View>>,
    changed_at: Vec<u64>,
    last_write: std::ops::Range<usize>,
}

impl DescriptorSlots {
    pub(super) fn visit_table_range(
        &mut self,
        start: u32,
        count: u32,
        since: Option<u64>,
        generation: u64,
        mut visit: impl FnMut(u32, &mut View),
    ) {
        let base = start as usize;
        let mut start = base;
        let mut end = base.saturating_add(count as usize).min(self.views.len());
        if since.is_some_and(|old| old.checked_add(1) == Some(generation)) {
            start = start.max(self.last_write.start);
            end = end.min(self.last_write.end);
        }
        for index in start..end {
            if since.is_none_or(|old| self.changed_at[index] > old)
                && let Some(view) = self.views[index].as_mut()
            {
                visit((index - base) as u32, view);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DescriptorSlots, View};

    #[test]
    fn table_updates_keep_array_indices_and_ignore_unrelated_writes() {
        let mut slots = DescriptorSlots {
            views: vec![Some(View::Cbv { location: 0, size: 256 }); 8],
            changed_at: vec![0, 1, 2, 1, 3, 1, 4, 0],
            last_write: 6..7,
        };
        let mut elements = |since, start, count| {
            let mut visited = Vec::new();
            slots.visit_table_range(start, count, since, 4, |element, _| visited.push(element));
            visited
        };
        assert_eq!(elements(None, 1, 4), [0, 1, 2, 3]);
        assert!(elements(Some(3), 1, 4).is_empty());
        assert_eq!(elements(Some(1), 1, 4), [1, 3]);
        assert_eq!(elements(Some(3), 4, u32::MAX), [2]);
        assert!(elements(None, u32::MAX, u32::MAX).is_empty());
    }
}

/// A D3D12 descriptor heap.
pub struct DescriptorHeapState {
    pub device: Device,
    pub desc: D3D12_DESCRIPTOR_HEAP_DESC,
    pub increment: u32,
    /// The tagged base of the CPU handle range.
    pub cpu_base: usize,
    /// The tagged base of the GPU handle range.
    pub gpu_base: u64,
    slots: Mutex<DescriptorSlots>,
    /// Bumped whenever a descriptor is written: a bind that cached the
    /// views a table named can tell whether they changed since.
    generation: AtomicU64,
    /// Samplers made for this heap, destroyed with it.
    samplers: Mutex<Vec<vk::Sampler>>,
}

impl DescriptorHeapState {
    pub fn desc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.desc
    }

    pub fn capacity(&self) -> u32 {
        self.desc.NumDescriptors
    }

    pub fn shader_visible(&self) -> bool {
        self.desc
            .Flags
            .contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)
    }

    /// The index a CPU handle names in this heap, if it names one.
    pub fn index_of_cpu(&self, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u32> {
        let offset = handle.ptr.checked_sub(self.cpu_base)?;
        if offset % self.increment as usize != 0 {
            return None;
        }
        let index = (offset / self.increment as usize) as u32;
        (index < self.capacity()).then_some(index)
    }

    /// The index a GPU handle names in this heap, if it names one.
    pub fn index_of_gpu(&self, handle: D3D12_GPU_DESCRIPTOR_HANDLE) -> Option<u32> {
        let offset = handle.ptr.checked_sub(self.gpu_base)?;
        if offset % self.increment as u64 != 0 {
            return None;
        }
        let index = (offset / self.increment as u64) as u32;
        (index < self.capacity()).then_some(index)
    }

    pub fn cpu_handle(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + index as usize * self.increment as usize,
        }
    }

    pub fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + index as u64 * self.increment as u64,
        }
    }

    /// The view at `index`, cloned out.
    pub fn view(&self, index: u32) -> Option<View> {
        self.lock_slots().views.get(index as usize)
            .and_then(|slot| slot.clone())
    }

    /// Runs `f` on the view at `index` while the heap is locked: no clone of
    /// the view (and of the resource it names) per bind.
    pub fn with_view<R>(&self, index: u32, f: impl FnOnce(Option<&mut View>) -> R) -> R {
        let mut slots = self.lock_slots();
        f(slots.views.get_mut(index as usize).and_then(|slot| slot.as_mut()))
    }

    /// How many descriptor writes this heap has seen: a table bind is only
    /// re-materialized when this changed since it was last pushed.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(super) fn lock_slots(&self) -> std::sync::MutexGuard<'_, DescriptorSlots> {
        self.slots.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn touch(&self, slots: &mut DescriptorSlots, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        let next = self.generation.load(Ordering::Relaxed) + 1;
        if !slots.changed_at.is_empty() {
            slots.changed_at[range.clone()].fill(next);
            slots.last_write = range;
        }
        self.generation.store(next, Ordering::Release);
    }

    /// The kind at `index`.
    pub fn kind(&self, index: u32) -> ViewKind {
        self.view(index)
            .map(|view| view.kind())
            .unwrap_or(ViewKind::Empty)
    }

    /// Replaces the view at `index`.
    pub fn set(&self, index: u32, view: Option<View>) -> Result<()> {
        let index = index as usize;
        let mut slots = self.lock_slots();
        let slot = slots.views.get_mut(index).ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
        *slot = view;
        self.touch(&mut slots, index..index + 1);
        Ok(())
    }

    /// The materialized image view at `index`, if the view has one.
    pub fn image_view(&self, index: u32) -> Option<vk::ImageView> {
        self.with_view(index, |view| view?.image_view())
    }
}

impl Drop for DescriptorHeapState {
    fn drop(&mut self) {
        let samplers = std::mem::take(
            &mut *self
                .samplers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        // SAFETY: the device is kept alive; nothing uses the samplers.
        unsafe {
            for sampler in samplers {
                self.device.raw().destroy_sampler(sampler, None);
            }
        }
    }
}

impl std::fmt::Debug for DescriptorHeapState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DescriptorHeapState")
            .field("desc", &self.desc)
            .field("increment", &self.increment)
            .finish()
    }
}

/// Makes a heap of `desc` on `device`.
pub fn create(device: &Device, desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Result<DescriptorHeapState> {
    if desc.NumDescriptors == 0 {
        return Err(Error::from_hresult(E_INVALIDARG));
    }
    let id = NEXT_HEAP.fetch_add(1, Ordering::Relaxed);
    let increment = increment_size(desc.Type);
    Ok(DescriptorHeapState {
        device: device.clone(),
        desc: *desc,
        increment,
        cpu_base: CPU_BASE + (id as usize) * 0x1_0000,
        gpu_base: GPU_BASE + id * 0x1_0000,
        slots: Mutex::new(DescriptorSlots {
            views: vec![None; desc.NumDescriptors as usize],
            changed_at: if desc.Flags.contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
                vec![0; desc.NumDescriptors as usize]
            } else {
                Vec::new()
            },
            last_write: 0..0,
        }),
        generation: AtomicU64::new(0),
        samplers: Mutex::new(Vec::new()),
    })
}

impl ID3D12Device {
    /// Creates a descriptor heap and registers it for handle resolution.
    pub fn CreateDescriptorHeap<T>(
        &self,
        pdescriptorheapdesc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    ) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .vulkan()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        // SAFETY: the caller passes a valid description.
        let Some(desc) = (unsafe { pdescriptorheapdesc.as_ref() }) else {
            return Err(Error::from_hresult(E_INVALIDARG));
        };
        let state = create(&device, desc)?;
        let heap = ID3D12DescriptorHeap {
            object: Arc::new(Object {
                kind: super::Kind::DescriptorHeap(state),
            }),
        };
        register(self.device_state().descriptor_heaps(), &heap.object_arc());
        T::try_from_object(heap.object_ptr().cast())
    }
}

impl ID3D12DescriptorHeap {
    /// The heap behind the interface.
    pub fn heap_state(&self) -> &DescriptorHeapState {
        match &self.object.kind {
            super::Kind::DescriptorHeap(state) => state,
            _ => unreachable!("the interface kind matches the object"),
        }
    }

    /// The first CPU handle.
    pub fn GetCPUDescriptorHandleForHeapStart(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.heap_state().cpu_handle(0)
    }

    /// The first GPU handle (meaningful for shader-visible heaps).
    pub fn GetGPUDescriptorHandleForHeapStart(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        self.heap_state().gpu_handle(0)
    }

    /// The description.
    pub fn GetDesc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.heap_state().desc()
    }

    /// The kind of the descriptor at `index`.
    pub fn descriptor_kind(&self, index: u32) -> ViewKind {
        self.heap_state().kind(index)
    }

    /// The materialized image view at `index`.
    pub fn image_view(&self, index: u32) -> Option<vk::ImageView> {
        self.heap_state().image_view(index)
    }
}

/// Finds the heap a CPU handle belongs to, in a device object's registry.
pub fn heap_of_cpu_object(
    device_object: &Arc<Object>,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Result<(Arc<Object>, u32)> {
    let super::Kind::Device(device) = &device_object.kind else {
        return Err(Error::from_hresult(E_INVALIDARG));
    };
    let registry = device.descriptor_heaps();
    let heaps = registry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for weak in heaps.iter() {
        if let Some(heap) = weak.upgrade()
            && let super::Kind::DescriptorHeap(state) = &heap.kind
            && let Some(index) = state.index_of_cpu(handle)
        {
            return Ok((heap, index));
        }
    }
    Err(Error::from_hresult(E_INVALIDARG))
}

/// Finds the heap a CPU handle belongs to, in `device`'s registry.
pub fn heap_of_cpu(
    device: &ID3D12Device,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Result<(Arc<Object>, u32)> {
    heap_of_cpu_object(&device.object_arc(), handle)
}

/// GPU-address interval index over the resources of each device: a map keyed
/// by base address, searched by range, so resolving an address is O(log n)
/// instead of a scan of the device's whole registry.
///
/// The device registry itself (in `DeviceState`) stays authoritative; this is
/// a side index updated on registration and pruned of dead entries lazily.
/// Entries are keyed by the device object they were registered on (a weak
/// reference, compared by identity), so resources of different devices never
/// resolve into each other.
static RESOURCE_INDEX: Mutex<Vec<DeviceResources>> = Mutex::new(Vec::new());

struct DeviceResources {
    device: Weak<Object>,
    by_address: BTreeMap<u64, Weak<Object>>,
    /// Registrations since dead entries were last purged.
    since_purge: usize,
}

fn index_lock() -> std::sync::MutexGuard<'static, Vec<DeviceResources>> {
    RESOURCE_INDEX
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The index of `device_object`, made on first use.
fn device_resources<'a>(
    devices: &'a mut Vec<DeviceResources>,
    device_object: &Arc<Object>,
) -> &'a mut DeviceResources {
    let at = devices.iter().position(|entry| {
        entry
            .device
            .upgrade()
            .is_some_and(|device| Arc::ptr_eq(&device, device_object))
    });
    let at = match at {
        Some(at) => at,
        None => {
            // Devices whose object is gone can never be asked for again.
            devices.retain(|entry| entry.device.strong_count() > 0);
            devices.push(DeviceResources {
                device: Arc::downgrade(device_object),
                by_address: BTreeMap::new(),
                since_purge: 0,
            });
            devices.len() - 1
        }
    };
    &mut devices[at]
}

/// Finds the resource whose GPU address range contains `address`.
pub fn resource_at(device_object: &Arc<Object>, address: u64) -> Option<Arc<Object>> {
    if address == 0 {
        return None;
    }
    let mut devices = index_lock();
    let entry = devices.iter_mut().find(|entry| {
        entry
            .device
            .upgrade()
            .is_some_and(|device| Arc::ptr_eq(&device, device_object))
    })?;
    loop {
        let (&base, weak) = entry.by_address.range(..=address).next_back()?;
        match weak.upgrade() {
            Some(object) => {
                // Live buffer ranges never overlap, so the last range
                // starting at or before the address is the only candidate.
                let super::Kind::Resource(resource) = &object.kind else {
                    return None;
                };
                return (address < base + resource.size()).then_some(object);
            }
            None => {
                entry.by_address.remove(&base);
            }
        }
    }
}

/// Finds the heap a GPU handle belongs to among `heaps`.
pub fn heap_of_gpu(
    heaps: &[Arc<Object>],
    handle: D3D12_GPU_DESCRIPTOR_HANDLE,
) -> Option<(&DescriptorHeapState, u32)> {
    for heap in heaps {
        if let super::Kind::DescriptorHeap(state) = &heap.kind
            && state.shader_visible()
            && let Some(index) = state.index_of_gpu(handle)
        {
            return Some((state, index));
        }
    }
    None
}

/// The CPU handle of `index` in `heap`.
pub fn cpu_at(heap: &Object, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    match &heap.kind {
        super::Kind::DescriptorHeap(state) => Some(state.cpu_handle(index)),
        _ => None,
    }
}

fn resource_of<S: Param<ID3D12Resource>>(resource: S) -> Option<ID3D12Resource> {
    resource.param()
}

impl ID3D12Device {
    fn descriptor_heap(&self, index: u32) -> Result<(Arc<Object>, Option<View>)> {
        let registry = self.device_state().descriptor_heaps();
        let heaps = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for weak in heaps.iter() {
            if let Some(heap) = weak.upgrade()
                && let super::Kind::DescriptorHeap(state) = &heap.kind
                && (index as usize) < state.capacity() as usize
            {
                return Ok((heap.clone(), state.view(index)));
            }
        }
        Err(Error::from_hresult(E_INVALIDARG))
    }

    /// The CPU handle of the descriptor at `index` of the heap registered
    /// first for `ty` (a helper for tests; D3D12 callers hold handles).
    pub(crate) fn descriptor_handle(
        &self,
        heap_index: usize,
        index: u32,
    ) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let registry = self.device_state().descriptor_heaps();
        let heaps = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let heap = heaps.get(heap_index)?.upgrade()?;
        cpu_at(&heap, index)
    }

    /// Writes a view at a CPU handle.
    fn put_view(&self, handle: D3D12_CPU_DESCRIPTOR_HANDLE, view: View) -> Result<()> {
        let (heap, index) = heap_of_cpu(self, handle)?;
        match &heap.kind {
            super::Kind::DescriptorHeap(state) => state.set(index, Some(view)),
            _ => Err(Error::from_hresult(E_INVALIDARG)),
        }
    }

    /// Copies `numdescriptors` descriptors from one CPU handle to another.
    pub fn CopyDescriptorsSimple(
        &self,
        numdescriptors: u32,
        destdescriptorrangestart: D3D12_CPU_DESCRIPTOR_HANDLE,
        srcdescriptorrangestart: D3D12_CPU_DESCRIPTOR_HANDLE,
        descriptorheapstype: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        let _ = descriptorheapstype;
        let Ok((dest_heap, dest_index)) = heap_of_cpu(self, destdescriptorrangestart) else {
            return;
        };
        let Ok((src_heap, src_index)) = heap_of_cpu(self, srcdescriptorrangestart) else {
            return;
        };
        let (super::Kind::DescriptorHeap(dest), super::Kind::DescriptorHeap(src)) =
            (&dest_heap.kind, &src_heap.kind)
        else {
            return;
        };
        let count = numdescriptors
            .min(src.capacity() - src_index)
            .min(dest.capacity() - dest_index) as usize;
        let src_index = src_index as usize;
        let dest_index = dest_index as usize;
        let range = dest_index..dest_index + count;
        if Arc::ptr_eq(&dest_heap, &src_heap) {
            let mut slots = dest.lock_slots();
            for i in 0..count {
                slots.views[dest_index + i] = slots.views[src_index + i].clone();
            }
            dest.touch(&mut slots, range);
        } else {
            // Opposite-direction copies must acquire the two heaps in the same order.
            let (src_slots, mut dest_slots) = if src.cpu_base < dest.cpu_base {
                (src.lock_slots(), dest.lock_slots())
            } else {
                let dest_slots = dest.lock_slots();
                (src.lock_slots(), dest_slots)
            };
            dest_slots.views[range.clone()]
                .clone_from_slice(&src_slots.views[src_index..src_index + count]);
            dest.touch(&mut dest_slots, range);
        }
    }

    /// Creates a constant buffer view.
    pub fn CreateConstantBufferView(
        &self,
        pdesc: Option<*const D3D12_CONSTANT_BUFFER_VIEW_DESC>,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let Some(desc) = (unsafe { pdesc.and_then(|desc| desc.as_ref().copied()) }) else {
            return;
        };
        let _ = self.put_view(
            destdescriptor,
            View::Cbv {
                location: desc.BufferLocation,
                size: desc.SizeInBytes,
            },
        );
    }

    /// Creates a shader resource view.
    pub fn CreateShaderResourceView<P0>(
        &self,
        presource: P0,
        pdesc: Option<*const D3D12_SHADER_RESOURCE_VIEW_DESC>,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) where
        P0: Param<ID3D12Resource>,
    {
        let Some(resource) = resource_of(presource) else {
            return;
        };
        // SAFETY: the caller's descriptor, when it passes one.
        let desc = unsafe { pdesc.and_then(|desc| desc.as_ref().copied()) };
        let view = srv_of(&resource, desc);
        if let Some(view) = view {
            let _ = self.put_view(destdescriptor, view);
        }
    }

    /// Creates an unordered access view.
    pub fn CreateUnorderedAccessView<P0, P1>(
        &self,
        presource: P0,
        pcounterresource: P1,
        pdesc: Option<*const D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) where
        P0: Param<ID3D12Resource>,
        P1: Param<ID3D12Resource>,
    {
        let Some(resource) = resource_of(presource) else {
            return;
        };
        let _counter = resource_of(pcounterresource);
        // SAFETY: the caller's descriptor, when it passes one.
        let desc = unsafe { pdesc.and_then(|desc| desc.as_ref().copied()) };
        if let Some(view) = uav_of(&resource, desc) {
            let _ = self.put_view(destdescriptor, view);
        }
    }

    /// Creates a render target view.
    pub fn CreateRenderTargetView<P0>(
        &self,
        presource: P0,
        pdesc: Option<*const D3D12_RENDER_TARGET_VIEW_DESC>,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) where
        P0: Param<ID3D12Resource>,
    {
        let Some(resource) = resource_of(presource) else {
            return;
        };
        // SAFETY: the caller's descriptor, when it passes one.
        let desc = unsafe { pdesc.and_then(|desc| desc.as_ref().copied()) };
        if let Some(view) = rtv_of(&resource, desc) {
            let _ = self.put_view(destdescriptor, view);
        }
    }

    /// Creates a depth stencil view.
    pub fn CreateDepthStencilView<P0>(
        &self,
        presource: P0,
        pdesc: Option<*const D3D12_DEPTH_STENCIL_VIEW_DESC>,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) where
        P0: Param<ID3D12Resource>,
    {
        let Some(resource) = resource_of(presource) else {
            return;
        };
        // SAFETY: the caller's descriptor, when it passes one.
        let desc = unsafe { pdesc.and_then(|desc| desc.as_ref().copied()) };
        if let Some(view) = dsv_of(&resource, desc) {
            let _ = self.put_view(destdescriptor, view);
        }
    }

    /// Creates a sampler.
    pub fn CreateSampler(
        &self,
        pdesc: *const D3D12_SAMPLER_DESC,
        destdescriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller's descriptor.
        let Some(desc) = (unsafe { pdesc.as_ref().copied() }) else {
            return;
        };
        let Ok((heap, index)) = heap_of_cpu(self, destdescriptor) else {
            return;
        };
        let super::Kind::DescriptorHeap(state) = &heap.kind else {
            return;
        };
        let info = sampler_info(&desc);
        let Ok(sampler) = Sampler::new(&state.device, &info) else {
            return;
        };
        let handle = sampler.handle();
        // The heap owns the raw sampler for its lifetime (and destroys it),
        // so the wrapper must not destroy it here.
        std::mem::forget(sampler);
        state
            .samplers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(handle);
        let _ = state.set(index, Some(View::Sampler { sampler: handle }));
    }
}

/// The Vulkan sampler description of a D3D12 one.
pub fn sampler_info(desc: &D3D12_SAMPLER_DESC) -> SamplerInfo {
    let mut info = SamplerInfo::default();
    // The D3D12 filter's low bits choose the min/mag/mip filters; the rest
    // are comparison and anisotropy. The full decode is the shader layer's;
    // here the common cases are enough for recording.
    let filter = desc.Filter.0;
    let (mag, min, mip) = match filter & 0x3 {
        0 => (
            vk::Filter::NEAREST,
            vk::Filter::NEAREST,
            vk::SamplerMipmapMode::NEAREST,
        ),
        1 => (
            vk::Filter::LINEAR,
            vk::Filter::LINEAR,
            vk::SamplerMipmapMode::NEAREST,
        ),
        2 => (
            vk::Filter::NEAREST,
            vk::Filter::NEAREST,
            vk::SamplerMipmapMode::LINEAR,
        ),
        _ => (
            vk::Filter::LINEAR,
            vk::Filter::LINEAR,
            vk::SamplerMipmapMode::LINEAR,
        ),
    };
    info.mag_filter = mag;
    info.min_filter = min;
    info.mipmap_mode = mip;
    info.address_u = address_mode(desc.AddressU.0);
    info.address_v = address_mode(desc.AddressV.0);
    info.address_w = address_mode(desc.AddressW.0);
    info.mip_lod_bias = desc.MipLODBias;
    info.anisotropy = desc.MaxAnisotropy.max(1) as f32;
    if desc.ComparisonFunc.0 != 0 {
        info.compare = Some(compare_op(desc.ComparisonFunc.0));
    }
    info.min_lod = desc.MinLOD;
    info.max_lod = desc.MaxLOD;
    info.border = border_color(desc.BorderColor);
    info
}

/// The sampler a `D3D12_STATIC_SAMPLER_DESC` (a root signature's static
/// sampler) describes. The filter bits are decoded properly here: a static
/// sampler's filter is the full `D3D12_FILTER` (mag in bit 2, min in bit 4,
/// mip in bit 8), not the low-two-bit shortcut the descriptor heap's
/// sampler records use.
pub fn sampler_info_static(desc: &D3D12_STATIC_SAMPLER_DESC) -> SamplerInfo {
    let filter = desc.Filter.0;
    let mut info = SamplerInfo::default();
    let linear = |bit: i32| filter & bit != 0;
    info.mag_filter = if linear(0x4) { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    info.min_filter = if linear(0x10) { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    info.mipmap_mode = if linear(0x100) {
        vk::SamplerMipmapMode::LINEAR
    } else {
        vk::SamplerMipmapMode::NEAREST
    };
    info.address_u = address_mode(desc.AddressU.0);
    info.address_v = address_mode(desc.AddressV.0);
    info.address_w = address_mode(desc.AddressW.0);
    info.mip_lod_bias = desc.MipLODBias;
    info.anisotropy = if filter & 0x40 != 0 {
        desc.MaxAnisotropy.max(1) as f32
    } else {
        1.0
    };
    if filter & 0x80 != 0 || desc.ComparisonFunc.0 != 0 {
        info.compare = Some(compare_op(desc.ComparisonFunc.0));
    }
    info.min_lod = desc.MinLOD.max(0.0);
    // Static samplers spell "no limit" as FLT_MAX; Vulkan takes a large
    // finite limit the same way.
    info.max_lod = if desc.MaxLOD.is_finite() {
        desc.MaxLOD.max(0.0)
    } else {
        1000.0
    };
    info.border = match desc.BorderColor.0 {
        0 => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_OPAQUE_BLACK,
    };
    info
}

fn address_mode(mode: i32) -> vk::SamplerAddressMode {
    // D3D12_TEXTURE_ADDRESS_MODE: 1 WRAP, 2 MIRROR, 3 CLAMP, 4 BORDER,
    // 5 MIRROR_ONCE.
    match mode {
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::REPEAT,
    }
}

fn compare_op(func: i32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

fn border_color(color: [f32; 4]) -> vk::BorderColor {
    if color == [0.0, 0.0, 0.0, 0.0] {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if color == [1.0, 1.0, 1.0, 1.0] {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    }
}

/// The subresource range of a texture view.
fn view_range(
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
    mip: u32,
    mips: u32,
    first_layer: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    let state = resource.resource_state();
    let mut aspect = super::d3d12_format::aspect(format);
    if !super::d3d12_format::is_depth(format) {
        aspect = vk::ImageAspectFlags::COLOR;
    }
    vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(mip)
        .level_count(
            if mips == 0 { u32::MAX } else { mips }.min(state.desc.MipLevels.max(1) as u32),
        )
        .base_array_layer(first_layer)
        .layer_count(
            if layers == 0 { u32::MAX } else { layers }
                .min(state.desc.DepthOrArraySize.max(1) as u32),
        )
}

fn srv_of(
    resource: &ID3D12Resource,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
) -> Option<View> {
    let state = resource.resource_state();
    let object = resource.object_arc();
    let desc = desc.unwrap_or_default();
    let format = if desc.Format.0 == 0 {
        state.desc.Format
    } else {
        desc.Format
    };
    if state.is_buffer() {
        let (first, count, stride) = match desc.ViewDimension.0 {
            1 => {
                // SAFETY: the union's active member is the buffer for this
                // dimension.
                let buffer = unsafe { desc.Anonymous.Buffer };
                (
                    buffer.FirstElement,
                    buffer.NumElements,
                    buffer.StructureByteStride,
                )
            }
            _ => (0, 0, 0),
        };
        let element = stride
            .max(super::d3d12_format::texel_size(format).unwrap_or(4) as u32)
            .max(1);
        let offset = state.gpu_address() + first * element as u64;
        let range = if count == 0 {
            state.size().saturating_sub(first * element as u64)
        } else {
            count as u64 * element as u64
        };
        return Some(View::SrvBuffer {
            resource: object,
            offset,
            range,
            format: vk_format(format),
        });
    }
    let (mip, mips, layer, layers) = match desc.ViewDimension.0 {
        4 => {
            // SAFETY: the union's active member is Texture2D here.
            let tex = unsafe { desc.Anonymous.Texture2D };
            (tex.MostDetailedMip, tex.MipLevels, 0, 1)
        }
        5 => {
            // SAFETY: the union's active member is Texture2DArray here.
            let tex = unsafe { desc.Anonymous.Texture2DArray };
            (
                tex.MostDetailedMip,
                tex.MipLevels,
                tex.FirstArraySlice,
                tex.ArraySize,
            )
        }
        _ => (0, 0, 0, 0),
    };
    Some(View::SrvImage {
        resource: object,
        format,
        view_type: vk::ImageViewType::TYPE_2D,
        range: view_range(resource, format, mip, mips, layer, layers),
        view: None,
    })
}

fn uav_of(
    resource: &ID3D12Resource,
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<View> {
    let state = resource.resource_state();
    let object = resource.object_arc();
    let desc = desc.unwrap_or_default();
    let format = if desc.Format.0 == 0 {
        state.desc.Format
    } else {
        desc.Format
    };
    if state.is_buffer() {
        let (first, count, stride) = match desc.ViewDimension.0 {
            1 => {
                // SAFETY: the union's active member is the buffer for this
                // dimension.
                let buffer = unsafe { desc.Anonymous.Buffer };
                (
                    buffer.FirstElement,
                    buffer.NumElements,
                    buffer.StructureByteStride,
                )
            }
            _ => (0, 0, 0),
        };
        let element = stride
            .max(super::d3d12_format::texel_size(format).unwrap_or(4) as u32)
            .max(1);
        let offset = state.gpu_address() + first * element as u64;
        let range = if count == 0 {
            state.size().saturating_sub(first * element as u64)
        } else {
            count as u64 * element as u64
        };
        return Some(View::UavBuffer {
            resource: object,
            offset,
            range,
            format: vk_format(format),
        });
    }
    let (mip, layer, layers) = match desc.ViewDimension.0 {
        4 => {
            // SAFETY: the union's active member is Texture2D here.
            let tex = unsafe { desc.Anonymous.Texture2D };
            (tex.MipSlice, 0, 1)
        }
        5 => {
            // SAFETY: the union's active member is Texture2DArray here.
            let tex = unsafe { desc.Anonymous.Texture2DArray };
            (tex.MipSlice, tex.FirstArraySlice, tex.ArraySize)
        }
        _ => (0, 0, 0),
    };
    Some(View::UavImage {
        resource: object,
        format,
        view_type: vk::ImageViewType::TYPE_2D,
        range: view_range(resource, format, mip, 1, layer, layers),
        view: None,
    })
}

fn rtv_of(resource: &ID3D12Resource, desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>) -> Option<View> {
    let state = resource.resource_state();
    let desc = desc.unwrap_or_default();
    let format = if desc.Format.0 == 0 {
        state.desc.Format
    } else {
        desc.Format
    };
    let (mip, layer, layers) = match desc.ViewDimension.0 {
        4 => {
            // SAFETY: the union's active member is Texture2D here.
            let tex = unsafe { desc.Anonymous.Texture2D };
            (tex.MipSlice, 0, 1)
        }
        5 => {
            // SAFETY: the union's active member is Texture2DArray here.
            let tex = unsafe { desc.Anonymous.Texture2DArray };
            (tex.MipSlice, tex.FirstArraySlice, tex.ArraySize)
        }
        _ => (0, 0, 1),
    };
    Some(View::Rtv {
        resource: resource.object_arc(),
        format,
        range: view_range(resource, format, mip, 1, layer, layers),
        view: None,
    })
}

fn dsv_of(resource: &ID3D12Resource, desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>) -> Option<View> {
    let state = resource.resource_state();
    let desc = desc.unwrap_or_default();
    let format = if desc.Format.0 == 0 {
        state.desc.Format
    } else {
        desc.Format
    };
    let (mip, layer, layers) = match desc.ViewDimension.0 {
        4 => {
            // SAFETY: the union's active member is Texture2D here.
            let tex = unsafe { desc.Anonymous.Texture2D };
            (tex.MipSlice, 0, 1)
        }
        5 => {
            // SAFETY: the union's active member is Texture2DArray here.
            let tex = unsafe { desc.Anonymous.Texture2DArray };
            (tex.MipSlice, tex.FirstArraySlice, tex.ArraySize)
        }
        _ => (0, 0, 1),
    };
    Some(View::Dsv {
        resource: resource.object_arc(),
        format,
        range: view_range(resource, format, mip, 1, layer, layers),
        view: None,
    })
}

/// The heap flags of a descriptor heap.
pub fn heap_flags(desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> D3D12_DESCRIPTOR_HEAP_FLAGS {
    desc.Flags
}

/// The heap types that take shader-visible descriptors.
pub fn is_shader_heap(ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> bool {
    ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
}

/// The heap types that take render target or depth views.
pub fn is_attachment_heap(ty: D3D12_DESCRIPTOR_HEAP_TYPE) -> bool {
    ty == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || ty == D3D12_DESCRIPTOR_HEAP_TYPE_DSV
}

/// Registers a heap with a device.
pub fn register(registry: &Mutex<Vec<Weak<Object>>>, heap: &Arc<Object>) {
    registry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(Arc::downgrade(heap));
}

/// Registers a resource with a device, so GPU addresses resolve to it.
pub fn register_resource(device_object: &Arc<Object>, resource: &Arc<Object>) {
    let super::Kind::Device(device) = &device_object.kind else {
        return;
    };
    device
        .resources()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(Arc::downgrade(resource));
    let super::Kind::Resource(state) = &resource.kind else {
        return;
    };
    let address = state.gpu_address();
    if address == 0 {
        // Textures have no GPU virtual address to resolve.
        return;
    }
    let mut devices = index_lock();
    let entry = device_resources(&mut devices, device_object);
    entry.by_address.insert(address, Arc::downgrade(resource));
    entry.since_purge += 1;
    if entry.since_purge >= 1024 {
        entry.since_purge = 0;
        entry.by_address.retain(|_, weak| weak.strong_count() > 0);
    }
}
