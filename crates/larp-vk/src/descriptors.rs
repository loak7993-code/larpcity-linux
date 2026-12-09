//! Descriptor set layouts, pools and sets.
//!
//! D3D12 gives the title one big descriptor heap it indexes freely. Vulkan
//! has two shapes for that: descriptor sets with descriptor indexing (used
//! here), and `VK_EXT_descriptor_buffer` for the closest match to a heap.
//! This module provides the classic path plus push descriptors, which are
//! the natural fit for the per-draw root descriptors the title's command
//! lists bind.

use ash::vk;

use crate::device::Device;
use crate::memory::Buffer;
use crate::Result;

/// One binding in a layout.
#[derive(Clone, Debug)]
pub struct BindingSpec {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
    pub flags: vk::DescriptorBindingFlags,
    pub immutable_samplers: Vec<vk::Sampler>,
}

/// Builds a [`DescriptorLayout`].
#[derive(Clone, Debug, Default)]
pub struct DescriptorLayoutBuilder {
    bindings: Vec<BindingSpec>,
    descriptor_buffer: bool,
    push_descriptor: bool,
}

impl DescriptorLayoutBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a binding, replacing one with the same number.
    pub fn binding(
        mut self,
        binding: u32,
        ty: vk::DescriptorType,
        count: u32,
        stages: vk::ShaderStageFlags,
    ) -> Self {
        self.bindings.retain(|spec| spec.binding != binding);
        self.bindings.push(BindingSpec {
            binding,
            ty,
            count: count.max(1),
            stages,
            flags: vk::DescriptorBindingFlags::empty(),
            immutable_samplers: Vec::new(),
        });
        self
    }

    /// Adds a binding with descriptor-indexing flags (update after bind,
    /// partially bound, variable count).
    pub fn binding_with_flags(
        mut self,
        binding: u32,
        ty: vk::DescriptorType,
        count: u32,
        stages: vk::ShaderStageFlags,
        flags: vk::DescriptorBindingFlags,
    ) -> Self {
        self = self.binding(binding, ty, count, stages);
        if let Some(spec) = self.bindings.iter_mut().find(|spec| spec.binding == binding) {
            spec.flags = flags;
        }
        self
    }

    /// Adds a binding whose sampler is immutable, like D3D12 static samplers.
    pub fn immutable_sampler(
        mut self,
        binding: u32,
        ty: vk::DescriptorType,
        stages: vk::ShaderStageFlags,
        samplers: &[vk::Sampler],
    ) -> Self {
        self = self.binding(binding, ty, samplers.len() as u32, stages);
        if let Some(spec) = self.bindings.iter_mut().find(|spec| spec.binding == binding) {
            spec.immutable_samplers = samplers.to_vec();
        }
        self
    }

    /// Makes the layout usable with descriptor buffers
    /// (`VK_EXT_descriptor_buffer`), the closest match to a D3D12
    /// descriptor heap.
    pub fn descriptor_buffer(mut self) -> Self {
        self.descriptor_buffer = true;
        self
    }

    /// Makes the layout usable with push descriptors
    /// (`vkCmdPushDescriptorSetKHR`), the closest match to a D3D12 root
    /// descriptor. It cannot then be used with allocated sets.
    pub fn push_descriptor(mut self) -> Self {
        self.push_descriptor = true;
        self
    }

    /// Makes the layout.
    pub fn build(self, device: &Device) -> Result<DescriptorLayout> {
        let mut bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = self
            .bindings
            .iter()
            .map(|spec| {
                let mut binding = vk::DescriptorSetLayoutBinding::default()
                    .binding(spec.binding)
                    .descriptor_type(spec.ty)
                    .descriptor_count(spec.count)
                    .stage_flags(spec.stages);
                // Leave the pointer null when there is nothing immutable:
                // NVIDIA's driver returns a zero-size descriptor-buffer
                // layout for a non-null pointer with a zero count (seen on
                // 610.57).
                if !spec.immutable_samplers.is_empty() {
                    binding = binding.immutable_samplers(&spec.immutable_samplers);
                }
                binding
            })
            .collect();
        // Stable order is nice for reproducible layouts, and the driver does
        // not care.
        bindings.sort_by_key(|binding| binding.binding);
        let flags: Vec<vk::DescriptorBindingFlags> = {
            let mut flags: Vec<(u32, vk::DescriptorBindingFlags)> = self
                .bindings
                .iter()
                .map(|spec| (spec.binding, spec.flags))
                .collect();
            flags.sort_by_key(|(binding, _)| *binding);
            flags.into_iter().map(|(_, flags)| flags).collect()
        };
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
            .binding_flags(&flags);
        // Only chain the flags struct when a binding actually uses a flag:
        // drivers are not required to accept an extension struct with
        // nothing in it, and NVIDIA returns a zero-size layout for one.
        let any_flags = flags.iter().any(|flags| !flags.is_empty());
        // Update-after-bind bindings require a layout (and pool) made for
        // it; infer it from the bindings so callers cannot forget.
        let update_after_bind = self
            .bindings
            .iter()
            .any(|spec| spec.flags.contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND));
        let mut create_flags = if self.descriptor_buffer {
            vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::DescriptorSetLayoutCreateFlags::empty()
        };
        // A layout that push descriptors are written through must say so:
        // VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR (0x1),
        // which ash 0.38 does not name. Only when asked: a layout made for
        // allocated descriptor sets must not carry the flag.
        if self.push_descriptor {
            anyhow::ensure!(
                device.features().push_descriptor,
                "the layout was made for push descriptors but the device does not support them"
            );
            anyhow::ensure!(
                !self.descriptor_buffer,
                "a layout cannot be both a descriptor-buffer and a push-descriptor layout"
            );
            create_flags |= vk::DescriptorSetLayoutCreateFlags::from_raw(0x1);
        }
        if update_after_bind {
            create_flags |= vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        }
        let mut create_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .flags(create_flags);
        if any_flags {
            create_info = create_info.push_next(&mut flags_info);
        }
        // SAFETY: the create info borrows locals that outlive the call.
        let layout = unsafe { device.raw().create_descriptor_set_layout(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating a descriptor set layout: {error}"))?;
        Ok(DescriptorLayout {
            inner: std::sync::Arc::new(DescriptorLayoutInner {
                device: device.clone(),
                layout,
                bindings: self.bindings,
                descriptor_buffer: self.descriptor_buffer,
                update_after_bind,
            }),
        })
    }
}

struct DescriptorLayoutInner {
    device: Device,
    layout: vk::DescriptorSetLayout,
    bindings: Vec<BindingSpec>,
    descriptor_buffer: bool,
    /// Whether a binding updates while bound (needs an update-after-bind
    /// pool).
    update_after_bind: bool,
}

/// A descriptor set layout, shared by the sets made from it.
#[derive(Clone)]
pub struct DescriptorLayout {
    inner: std::sync::Arc<DescriptorLayoutInner>,
}

impl DescriptorLayout {
    pub fn handle(&self) -> vk::DescriptorSetLayout {
        self.inner.layout
    }

    /// The bindings it describes.
    pub fn bindings(&self) -> &[BindingSpec] {
        &self.inner.bindings
    }

    /// One binding, by number.
    pub fn binding(&self, binding: u32) -> Option<&BindingSpec> {
        self.inner.bindings.iter().find(|spec| spec.binding == binding)
    }

    /// Whether it was made for descriptor buffers.
    pub fn is_descriptor_buffer(&self) -> bool {
        self.inner.descriptor_buffer
    }

    /// Whether a binding may be updated while the set is bound.
    pub fn update_after_bind(&self) -> bool {
        self.inner.update_after_bind
    }

    /// The counts per descriptor type, for sizing a pool.
    pub fn pool_sizes(&self) -> Vec<vk::DescriptorPoolSize> {
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for binding in &self.inner.bindings {
            match sizes
                .iter_mut()
                .find(|size| size.ty == binding.ty)
            {
                Some(size) => size.descriptor_count += binding.count,
                None => sizes.push(
                    vk::DescriptorPoolSize::default()
                        .ty(binding.ty)
                        .descriptor_count(binding.count),
                ),
            }
        }
        sizes
    }
}

impl Drop for DescriptorLayoutInner {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive and every set made from this
        // layout holds a clone, so none is alive here.
        unsafe {
            self.device
                .raw()
                .destroy_descriptor_set_layout(self.layout, None)
        };
    }
}

/// A descriptor pool.
pub struct DescriptorPool {
    device: Device,
    pool: vk::DescriptorPool,
}

impl DescriptorPool {
    /// Makes a pool that can hold `max_sets` sets of the given sizes.
    pub fn new(device: &Device, max_sets: u32, sizes: &[vk::DescriptorPoolSize]) -> Result<Self> {
        Self::with_flags(
            device,
            max_sets,
            sizes,
            vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET,
        )
    }

    /// Makes a pool with explicit flags: add `UPDATE_AFTER_BIND` for sets
    /// whose bindings update while bound (see [`DescriptorLayout::update_after_bind`]).
    pub fn with_flags(
        device: &Device,
        max_sets: u32,
        sizes: &[vk::DescriptorPoolSize],
        flags: vk::DescriptorPoolCreateFlags,
    ) -> Result<Self> {
        let create_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(sizes)
            .flags(flags);
        // SAFETY: the device is alive.
        let pool = unsafe { device.raw().create_descriptor_pool(&create_info, None) }
            .map_err(|error| anyhow::anyhow!("creating a descriptor pool: {error}"))?;
        Ok(Self {
            device: device.clone(),
            pool,
        })
    }

    /// Makes a pool sized for `sets` sets of `layouts`.
    pub fn for_layouts(
        device: &Device,
        max_sets: u32,
        layouts: &[&DescriptorLayout],
    ) -> Result<Self> {
        let mut sizes: Vec<vk::DescriptorPoolSize> = Vec::new();
        for layout in layouts {
            for size in layout.pool_sizes() {
                match sizes.iter_mut().find(|existing| existing.ty == size.ty) {
                    Some(existing) => existing.descriptor_count += size.descriptor_count * max_sets,
                    None => sizes.push(
                        vk::DescriptorPoolSize::default()
                            .ty(size.ty)
                            .descriptor_count(size.descriptor_count * max_sets),
                    ),
                }
            }
        }
        let mut flags = vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET;
        if layouts.iter().any(|layout| layout.update_after_bind()) {
            flags |= vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
        }
        Self::with_flags(device, max_sets, &sizes, flags)
    }

    pub fn handle(&self) -> vk::DescriptorPool {
        self.pool
    }

    /// Allocates one set per layout.
    pub fn allocate(&self, layouts: &[&DescriptorLayout]) -> Result<Vec<DescriptorSet>> {
        self.allocate_with_counts(layouts, None)
    }

    /// Allocates one set per layout, giving the binding made with
    /// `VARIABLE_DESCRIPTOR_COUNT` its count from `counts` (one per set).
    ///
    /// The layout's declared descriptor count is the upper bound; the pool
    /// must have room for the counts actually asked for.
    pub fn allocate_variable(
        &self,
        layouts: &[&DescriptorLayout],
        counts: &[u32],
    ) -> Result<Vec<DescriptorSet>> {
        anyhow::ensure!(
            counts.len() >= layouts.len(),
            "{} counts for {} sets",
            counts.len(),
            layouts.len()
        );
        self.allocate_with_counts(layouts, Some(counts))
    }

    fn allocate_with_counts(
        &self,
        layouts: &[&DescriptorLayout],
        counts: Option<&[u32]>,
    ) -> Result<Vec<DescriptorSet>> {
        let raw: Vec<vk::DescriptorSetLayout> =
            layouts.iter().map(|layout| layout.inner.layout).collect();
        let mut variable_info = counts.map(|counts| {
            vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                .descriptor_counts(&counts[..layouts.len()])
        });
        let mut info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool)
            .set_layouts(&raw);
        if let Some(variable_info) = variable_info.as_mut() {
            info = info.push_next(variable_info);
        }
        // SAFETY: the pool and layouts are alive.
        let sets = unsafe { self.device.raw().allocate_descriptor_sets(&info) }
            .map_err(|error| anyhow::anyhow!("allocating descriptor sets: {error}"))?;
        Ok(sets
            .into_iter()
            .zip(layouts.iter())
            .map(|(set, layout)| DescriptorSet {
                device: self.device.clone(),
                set,
                layout: (*layout).clone(),
            })
            .collect())
    }

    /// Frees every set allocated from the pool (Vulkan resets the whole
    /// pool).
    pub fn reset(&self) -> Result<()> {
        // SAFETY: the pool is alive; the caller guarantees no set from it is
        // in flight.
        unsafe { self.device.raw().reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty()) }
            .map_err(|error| anyhow::anyhow!("resetting a descriptor pool: {error}"))
    }
}

impl Drop for DescriptorPool {
    fn drop(&mut self) {
        // SAFETY: the device is kept alive; sets hold a device clone, so
        // this only runs when the last set is gone.
        unsafe { self.device.raw().destroy_descriptor_pool(self.pool, None) };
    }
}

/// One allocated descriptor set.
pub struct DescriptorSet {
    device: Device,
    set: vk::DescriptorSet,
    /// Keeps the layout (and its device) alive while the set exists.
    layout: DescriptorLayout,
}

impl DescriptorSet {
    pub fn handle(&self) -> vk::DescriptorSet {
        self.set
    }

    pub fn layout(&self) -> vk::DescriptorSetLayout {
        self.layout.handle()
    }

    /// Points an image binding at a view.
    pub fn set_image(
        &self,
        binding: u32,
        element: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) {
        let image = vk::DescriptorImageInfo::default()
            .image_view(view)
            .sampler(sampler)
            .image_layout(layout);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(element)
            .descriptor_type(self.ty(binding))
            .image_info(std::slice::from_ref(&image));
        // SAFETY: the set is alive and the write borrows a local that
        // outlives the call.
        unsafe {
            self.device
                .raw()
                .update_descriptor_sets(std::slice::from_ref(&write), &[])
        };
    }

    /// Points a buffer binding at a range.
    pub fn set_buffer(&self, binding: u32, element: u32, buffer: vk::Buffer, offset: u64, size: u64) {
        let info = vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(size);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(element)
            .descriptor_type(self.ty(binding))
            .buffer_info(std::slice::from_ref(&info));
        // SAFETY: as above.
        unsafe {
            self.device
                .raw()
                .update_descriptor_sets(std::slice::from_ref(&write), &[])
        };
    }

    /// Points a sampler binding at a sampler.
    pub fn set_sampler(&self, binding: u32, element: u32, sampler: vk::Sampler) {
        let info = vk::DescriptorImageInfo::default().sampler(sampler);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(binding)
            .dst_array_element(element)
            .descriptor_type(self.ty(binding))
            .image_info(std::slice::from_ref(&info));
        // SAFETY: as above.
        unsafe {
            self.device
                .raw()
                .update_descriptor_sets(std::slice::from_ref(&write), &[])
        };
    }

    fn ty(&self, binding: u32) -> vk::DescriptorType {
        self.layout
            .bindings()
            .iter()
            .find(|spec| spec.binding == binding)
            .map(|spec| spec.ty)
            .unwrap_or(vk::DescriptorType::SAMPLED_IMAGE)
    }
}

impl std::fmt::Debug for DescriptorSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DescriptorSet")
            .field("set", &self.set)
            .finish()
    }
}

/// The descriptor info of one push write.
enum PushInfo {
    Image(vk::DescriptorImageInfo),
    Buffer(vk::DescriptorBufferInfo),
}

struct PushEntry {
    element: u32,
    binding: u32,
    ty: vk::DescriptorType,
    info: PushInfo,
}

/// Builds the push-descriptor writes a command list sends.
#[derive(Default)]
pub struct PushWrites {
    entries: Vec<PushEntry>,
}

impl PushWrites {
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with room for `writes` bindings.
    pub fn with_capacity(writes: usize) -> Self {
        Self {
            entries: Vec::with_capacity(writes),
        }
    }

    /// Whether any write was added.
    pub fn has_writes(&self) -> bool {
        !self.entries.is_empty()
    }

    /// How many writes were added.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no write was added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Empties it, keeping the allocation for the next draw.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Makes room for `additional` more writes.
    pub fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
    }

    /// Adds an image write.
    pub fn image(
        &mut self,
        binding: u32,
        ty: vk::DescriptorType,
        view: vk::ImageView,
        sampler: vk::Sampler,
        layout: vk::ImageLayout,
    ) -> &mut Self {
        self.entries.push(PushEntry {
            element: 0,
            binding,
            ty,
            info: PushInfo::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .sampler(sampler)
                    .image_layout(layout),
            ),
        });
        self
    }

    /// Adds a buffer write.
    pub fn buffer(
        &mut self,
        binding: u32,
        ty: vk::DescriptorType,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
    ) -> &mut Self {
        self.entries.push(PushEntry {
            element: 0,
            binding,
            ty,
            info: PushInfo::Buffer(
                vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(offset)
                    .range(size),
            ),
        });
        self
    }

    /// Sets the destination array element of the write just appended.
    pub fn element(&mut self, element: u32) -> &mut Self {
        if let Some(entry) = self.entries.last_mut() {
            entry.element = element;
        }
        self
    }

    /// The write for one entry.
    fn write_at<'a>(
        &'a self,
        set: vk::DescriptorSet,
        entry: &'a PushEntry,
    ) -> vk::WriteDescriptorSet<'a> {
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(entry.binding)
            .dst_array_element(entry.element)
            .descriptor_type(entry.ty);
        match &entry.info {
            PushInfo::Image(info) => write.image_info(std::slice::from_ref(info)),
            PushInfo::Buffer(info) => write.buffer_info(std::slice::from_ref(info)),
        }
    }

    /// Fills `out` with the writes, in order.
    fn fill<'a>(&'a self, set: vk::DescriptorSet, out: &mut [vk::WriteDescriptorSet<'a>]) {
        for (slot, entry) in out.iter_mut().zip(&self.entries) {
            *slot = self.write_at(set, entry);
        }
    }

    /// Appends the writes to `out` (cleared first), borrowing the accumulated
    /// descriptor info.
    ///
    /// `out` is the caller's scratch: a hot path reuses one Vec across calls
    /// instead of allocating per push.
    pub fn build_into<'a>(
        &'a self,
        set: vk::DescriptorSet,
        out: &mut Vec<vk::WriteDescriptorSet<'a>>,
    ) {
        out.clear();
        out.resize(self.entries.len(), vk::WriteDescriptorSet::default());
        self.fill(set, out);
    }

    /// The writes, borrowing the accumulated info.
    fn build(&self, set: vk::DescriptorSet) -> Vec<vk::WriteDescriptorSet<'_>> {
        let mut out = Vec::with_capacity(self.entries.len());
        self.build_into(set, &mut out);
        out
    }
}

impl crate::commands::CommandList {
    /// Pushes descriptors for `layout` (push descriptors, no set).
    pub fn push_descriptors(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        writes: &PushWrites,
    ) {
        let Some(functions) = self.device().push_descriptor_fn() else {
            return;
        };
        // The per-draw root path binds a handful of descriptors: up to this
        // many go in a stack buffer, so it never allocates.
        const INLINE_WRITES: usize = 16;
        let count = writes.len();
        if count <= INLINE_WRITES {
            let mut inline: [vk::WriteDescriptorSet<'_>; INLINE_WRITES] =
                [vk::WriteDescriptorSet::default(); INLINE_WRITES];
            writes.fill(vk::DescriptorSet::null(), &mut inline[..count]);
            // SAFETY: the command buffer is recording, the writes borrow
            // `writes` (alive for the call) and the function was loaded from
            // this device.
            unsafe {
                (functions.cmd_push_descriptor_set_khr)(
                    self.handle(),
                    bind_point,
                    layout,
                    0,
                    count as u32,
                    inline.as_ptr(),
                )
            };
        } else {
            let raw = writes.build(vk::DescriptorSet::null());
            // SAFETY: as above, with the writes owning the Vec for the call.
            unsafe {
                (functions.cmd_push_descriptor_set_khr)(
                    self.handle(),
                    bind_point,
                    layout,
                    0,
                    count as u32,
                    raw.as_ptr(),
                )
            };
        }
    }
}

/// The descriptor sizes the driver reports, by type.
#[derive(Clone, Copy, Debug, Default)]
pub struct DescriptorSizes {
    pub sampler: usize,
    pub combined_image_sampler: usize,
    pub sampled_image: usize,
    pub storage_image: usize,
    pub uniform_texel_buffer: usize,
    pub storage_texel_buffer: usize,
    pub uniform_buffer: usize,
    pub storage_buffer: usize,
    pub offset_alignment: u64,
}

impl DescriptorSizes {
    /// Reads them from the physical device.
    pub fn query(device: &Device) -> Self {
        let mut properties = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        // SAFETY: the instance and physical device are alive, and the chain
        // points at a local that outlives the call.
        unsafe {
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut properties);
            device
                .instance()
                .raw()
                .get_physical_device_properties2(device.physical(), &mut properties2);
        }
        Self {
            sampler: properties.sampler_descriptor_size,
            combined_image_sampler: properties.combined_image_sampler_descriptor_size,
            sampled_image: properties.sampled_image_descriptor_size,
            storage_image: properties.storage_image_descriptor_size,
            uniform_texel_buffer: properties.uniform_texel_buffer_descriptor_size,
            storage_texel_buffer: properties.storage_texel_buffer_descriptor_size,
            uniform_buffer: properties.uniform_buffer_descriptor_size,
            storage_buffer: properties.storage_buffer_descriptor_size,
            offset_alignment: properties.descriptor_buffer_offset_alignment,
        }
    }

    /// The size for a descriptor type.
    pub fn size(&self, ty: vk::DescriptorType) -> usize {
        match ty {
            vk::DescriptorType::SAMPLER => self.sampler,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => self.combined_image_sampler,
            vk::DescriptorType::SAMPLED_IMAGE => self.sampled_image,
            vk::DescriptorType::STORAGE_IMAGE => self.storage_image,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => self.uniform_texel_buffer,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => self.storage_texel_buffer,
            vk::DescriptorType::UNIFORM_BUFFER => self.uniform_buffer,
            vk::DescriptorType::STORAGE_BUFFER => self.storage_buffer,
            _ => self.storage_buffer,
        }
    }
}

/// A descriptor heap: one GPU buffer holding many descriptors of one
/// layout, written by the CPU and read by shaders through descriptor
/// buffers - the Vulkan shape of a D3D12 descriptor heap.
pub struct DescriptorHeap {
    device: Device,
    layout: DescriptorLayout,
    buffer: Buffer,
    capacity: u32,
    /// Bytes per descriptor set (the layout's size).
    stride: u64,
    sizes: DescriptorSizes,
}

impl DescriptorHeap {
    /// Makes a heap of `capacity` descriptors of `layout`.
    pub fn new(device: &Device, layout: DescriptorLayout, capacity: u32) -> Result<Self> {
        anyhow::ensure!(
            device.features().descriptor_buffer,
            "VK_EXT_descriptor_buffer is not enabled"
        );
        anyhow::ensure!(
            layout.is_descriptor_buffer(),
            "the layout was not made with descriptor_buffer()"
        );
        anyhow::ensure!(capacity > 0, "an empty descriptor heap");
        let loader = ash::ext::descriptor_buffer::Device::new(
            device.instance().raw(),
            device.raw(),
        );
        // SAFETY: the layout is alive and is a descriptor-buffer layout.
        let stride = unsafe { loader.get_descriptor_set_layout_size(layout.handle()) };
        let sizes = DescriptorSizes::query(device);
        let buffer = Buffer::new(
            device,
            "descriptor heap",
            stride * capacity as u64,
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            crate::memory::Location::CpuToGpu,
        )?;
        Ok(Self {
            device: device.clone(),
            layout,
            buffer,
            capacity,
            stride,
            sizes,
        })
    }

    pub fn layout(&self) -> &DescriptorLayout {
        &self.layout
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The byte size of one descriptor set.
    pub fn stride(&self) -> u64 {
        self.stride
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The GPU address shaders and command buffers use.
    pub fn device_address(&self) -> vk::DeviceAddress {
        self.buffer.device_address().unwrap_or(0)
    }

    fn write(
        &self,
        index: u32,
        binding: u32,
        get: &vk::DescriptorGetInfoEXT<'_>,
        size: usize,
    ) -> Result<()> {
        anyhow::ensure!(index < self.capacity, "descriptor index {index} out of range");
        let loader = ash::ext::descriptor_buffer::Device::new(
            self.device.instance().raw(),
            self.device.raw(),
        );
        // SAFETY: the layout is alive and `binding` names one of its
        // bindings (checked by the caller through the layout).
        let binding_offset = unsafe {
            loader.get_descriptor_set_layout_binding_offset(self.layout.handle(), binding)
        };
        let mut data = vec![0u8; size];
        // SAFETY: `get` names a valid descriptor info that outlives the
        // call, and `data` is sized by the driver's reported descriptor
        // size.
        unsafe { loader.get_descriptor(get, &mut data) };
        self.buffer
            .write(index as u64 * self.stride + binding_offset, &data)
    }

    /// Writes an image descriptor (sampled image, storage image, combined
    /// image sampler or sampler).
    pub fn write_image(
        &self,
        index: u32,
        binding: u32,
        view: vk::ImageView,
        sampler: vk::Sampler,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        let spec = self
            .layout
            .binding(binding)
            .ok_or_else(|| anyhow::anyhow!("binding {binding} is not in the layout"))?;
        let info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .sampler(sampler)
            .image_layout(image_layout);
        let data = match spec.ty {
            vk::DescriptorType::SAMPLER => vk::DescriptorDataEXT {
                p_sampler: std::ptr::from_ref(&sampler),
            },
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => vk::DescriptorDataEXT {
                p_combined_image_sampler: std::ptr::from_ref(&info),
            },
            vk::DescriptorType::SAMPLED_IMAGE => vk::DescriptorDataEXT {
                p_sampled_image: std::ptr::from_ref(&info),
            },
            vk::DescriptorType::STORAGE_IMAGE => vk::DescriptorDataEXT {
                p_storage_image: std::ptr::from_ref(&info),
            },
            other => anyhow::bail!("binding {binding} is {other:?}, not an image"),
        };
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(spec.ty)
            .data(data);
        let size = self.sizes.size(spec.ty);
        self.write(index, binding, &get, size)
    }

    /// Writes a buffer descriptor (uniform or storage buffer, or a texel
    /// buffer with a format).
    pub fn write_buffer(
        &self,
        index: u32,
        binding: u32,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        let spec = self
            .layout
            .binding(binding)
            .ok_or_else(|| anyhow::anyhow!("binding {binding} is not in the layout"))?;
        let info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(format);
        let data = match spec.ty {
            vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT {
                p_uniform_buffer: std::ptr::from_ref(&info),
            },
            vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT {
                p_storage_buffer: std::ptr::from_ref(&info),
            },
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT {
                p_uniform_texel_buffer: std::ptr::from_ref(&info),
            },
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT {
                p_storage_texel_buffer: std::ptr::from_ref(&info),
            },
            other => anyhow::bail!("binding {binding} is {other:?}, not a buffer"),
        };
        let get = vk::DescriptorGetInfoEXT::default()
            .ty(spec.ty)
            .data(data);
        let size = self.sizes.size(spec.ty);
        self.write(index, binding, &get, size)
    }

    /// Binds the heap at `set` in `layout` on a command list.
    pub fn bind(
        &self,
        list: &mut crate::commands::CommandList,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        set: u32,
        descriptor_index: u32,
    ) {
        let loader = ash::ext::descriptor_buffer::Device::new(
            self.device.instance().raw(),
            self.device.raw(),
        );
        let info = vk::DescriptorBufferBindingInfoEXT::default()
            .address(self.device_address())
            .usage(
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
            );
        let indices = [0u32];
        let offsets = [descriptor_index as u64 * self.stride];
        // SAFETY: the command buffer is recording, and the heap's buffer
        // outlives the recorded commands (the caller keeps it).
        unsafe {
            loader.cmd_bind_descriptor_buffers(list.handle(), std::slice::from_ref(&info));
            loader.cmd_set_descriptor_buffer_offsets(
                list.handle(),
                bind_point,
                pipeline_layout,
                set,
                &indices,
                &offsets,
            );
        }
    }
}
