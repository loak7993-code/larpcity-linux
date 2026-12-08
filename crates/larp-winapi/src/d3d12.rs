//! `Win32::Graphics::Direct3D12` on Vulkan.
//!
//! Objects are reference-counted Rust values behind a raw pointer, the way
//! COM objects are behind an interface pointer: [`Interface::as_raw`] hands
//! out a reference, `Clone` is `AddRef`, `Drop` is `Release`, and `cast`
//! checks what the object is. Unlike COM there are no vtables - callers use
//! the Rust methods - which keeps the facade small while preserving the
//! pointer-level behaviour the existing larp-gpu code expects.

use std::ffi::c_void;
use std::sync::Arc;

use larp_vk::device::{Device, DeviceOptions};
use larp_vk::instance::{Instance, InstanceOptions};
use larp_vk::sync::TimelineSemaphore;

use crate::Win32::Foundation::{
    BOOL, FALSE, GetLastError, HANDLE, HRESULT, LUID, SetLastError, TRUE, E_FAIL, ERROR_INVALID_HANDLE,
    ERROR_NOT_ENOUGH_MEMORY, S_OK,
};
use crate::core::{Error, GUID, Interface, Result};

pub use crate::d3d12_types::*;
// The root-signature and shader-model values live with the Direct3D types
// but D3D12 call sites name them unqualified, as the `windows` crate's
// D3D12 module has them.
pub use crate::d3d_types::{
    D3D_ROOT_SIGNATURE_VERSION, D3D_ROOT_SIGNATURE_VERSION_1, D3D_ROOT_SIGNATURE_VERSION_1_1,
    D3D_SHADER_MODEL, D3D_SHADER_MODEL_6_6,
};

/// An interface of the facade with no host object behind it yet: a stub's
/// result, for calls that must return an object but have nothing to return.
pub fn make_marker<T: ObjectInterface>() -> Result<T> {
    T::from_object(Arc::new(Object { kind: Kind::Other }))
}



/// A command queue description.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct D3D12_COMMAND_QUEUE_DESC {
    pub Type: D3D12_COMMAND_LIST_TYPE,
    pub Priority: i32,
    pub Flags: u32,
    pub NodeMask: u32,
}

/// What an object is, behind every interface pointer.
enum Kind {
    Device(DeviceState),
    Queue(QueueState),
    Fence(FenceState),
    /// An interface with no behavior yet.
    Other,
}

struct DeviceState {
    device: Device,
}

struct QueueState {
    device: Device,
    kind: D3D12_COMMAND_LIST_TYPE,
}

struct FenceState {
    timeline: TimelineSemaphore,
}

/// The heap object behind an interface pointer.
pub struct Object {
    kind: Kind,
}

impl Object {
    fn device(&self) -> Option<&Device> {
        match &self.kind {
            Kind::Device(state) => Some(&state.device),
            Kind::Queue(state) => Some(&state.device),
            Kind::Fence(_) | Kind::Other => None,
        }
    }
}

/// An interface that wraps an [`Object`].
pub trait ObjectInterface: HasObject + Clone + Sized {
    /// Wraps an object, checking it is the right kind.
    fn from_object(object: Arc<Object>) -> Result<Self>;
}

impl<T: ObjectInterface> Interface for T {
    const IID: GUID = GUID::from_u128(0);

    fn as_raw(&self) -> *mut c_void {
        // One reference goes to the caller.
        Arc::into_raw(self.object_arc()) as *mut c_void
    }

    unsafe fn from_raw(raw: *mut c_void) -> Self {
        // SAFETY: the caller promises `raw` came from `as_raw` and is not
        // used again; the Arc takes back its reference.
        let object = unsafe { Arc::from_raw(raw as *const Object) };
        T::from_object(object).expect("the interface kind matches the pointer")
    }

    fn cast<U: Interface + crate::core::FromObject>(&self) -> Result<U> {
        U::try_from_object(Arc::as_ptr(&self.object_arc()).cast())
    }
}

/// The Arc behind an interface, for casting.
pub trait HasObject {
    fn object_ptr(&self) -> *const Object;
    fn object_arc(&self) -> Arc<Object>;
}

impl<T: ObjectInterface> crate::core::FromObject for T {
    fn try_from_object(object: *const c_void) -> Result<Self> {
        // SAFETY: `cast` only hands over a pointer from an object that is
        // alive for the call; the new interface adds its own reference.
        let object: Arc<Object> = unsafe { Arc::from_raw(object.cast()) };
        let made = T::from_object(object.clone());
        // `from_raw` took a reference; give it back, `made` holds its own.
        let _ = Arc::into_raw(object);
        made
    }
}

macro_rules! object_interface {
    ($name:ident, $variant:path) => {
        /// A Win32 COM interface, backed by an [`Object`].
        // The one field is the whole value: the interfaces of one object
        // can be viewed as each other (see the `Deref` chains below).
        #[repr(transparent)]
        #[derive(Clone)]
        pub struct $name {
            object: Arc<Object>,
        }

        impl HasObject for $name {
            fn object_ptr(&self) -> *const Object {
                Arc::as_ptr(&self.object)
            }
            fn object_arc(&self) -> Arc<Object> {
                self.object.clone()
            }
        }

        impl ObjectInterface for $name {
            fn from_object(object: Arc<Object>) -> Result<Self> {
                match &object.kind {
                    $variant(_) => Ok(Self { object }),
                    _ => Err(Error::from_hresult(crate::Win32::Foundation::E_NOINTERFACE)),
                }
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name)).finish()
            }
        }
        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                Arc::as_ptr(&self.object) == Arc::as_ptr(&other.object)
            }
        }
        impl Eq for $name {}
    };
}


/// Interfaces that exist by name for the host layer to hold, but whose
/// methods are not implemented yet. Casting between markers succeeds;
/// methods are added as the Vulkan backend grows.
macro_rules! marker_interface {
    ($($name:ident),* $(,)?) => {
        $(
            #[repr(transparent)]
            #[derive(Clone)]
            pub struct $name {
                object: Arc<Object>,
            }
            impl HasObject for $name {
                fn object_ptr(&self) -> *const Object {
                    Arc::as_ptr(&self.object)
                }
                fn object_arc(&self) -> Arc<Object> {
                    self.object.clone()
                }
            }
            impl ObjectInterface for $name {
                fn from_object(object: Arc<Object>) -> Result<Self> {
                    Ok(Self { object })
                }
            }
            impl std::fmt::Debug for $name {
                fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.debug_struct(stringify!($name)).finish()
                }
            }
            impl PartialEq for $name {
                fn eq(&self, other: &Self) -> bool {
                    Arc::as_ptr(&self.object) == Arc::as_ptr(&other.object)
                }
            }
            impl Eq for $name {}
            impl crate::core::Type<$name> for $name {
            type Kind = crate::core::InterfaceKind;
        }
            impl crate::core::CanInto<$name> for $name {}
        )*
    };
}

/// Marker interfaces that can also be passed where an `IUnknown` is wanted.
macro_rules! marker_interface_into_unknown {
    ($($name:ident),* $(,)?) => {
        $(
            impl crate::core::CanInto<crate::core::IUnknown> for $name {}
        )*
    };
}

object_interface!(ID3D12Device, Kind::Device);
object_interface!(ID3D12CommandQueue, Kind::Queue);
object_interface!(ID3D12Fence, Kind::Fence);

// The object interfaces stand in for `IUnknown` in parameters, as the
// `windows` crate's `CanInto` lets every interface do.
impl crate::core::CanInto<crate::core::IUnknown> for ID3D12Device {}
impl crate::core::CanInto<crate::core::IUnknown> for ID3D12CommandQueue {}
impl crate::core::CanInto<crate::core::IUnknown> for ID3D12Fence {}

/// The inheritance chain of COM interfaces, as `windows` has it: a child
/// view of the same object, without a reference-count change.
///
/// Every interface here is `#[repr(transparent)]` over the same field, so a
/// child reference is a parent reference.
macro_rules! inherits {
    ($child:ident: $parent:ident) => {
        impl core::ops::Deref for $child {
            type Target = $parent;
            fn deref(&self) -> &$parent {
                // SAFETY: both are repr(transparent) over the same object.
                unsafe { &*(self as *const Self as *const $parent) }
            }
        }
    };
}
inherits!(ID3D12Device: ID3D12Object);
inherits!(ID3D12CommandQueue: ID3D12Pageable);
inherits!(ID3D12Fence: ID3D12Pageable);
inherits!(ID3D12Resource: ID3D12Pageable);
inherits!(ID3D12Heap: ID3D12Pageable);
inherits!(ID3D12Pageable: ID3D12DeviceChild);
inherits!(ID3D12DeviceChild: ID3D12Object);

// Interface versions are the same object type: every method of every
// version lives on the base type, the way the `windows` crate inherits
// them. Casts between versions succeed, which is what the host layer wants
// (it casts to the newest version it can use).
pub type ID3D12Device1 = ID3D12Device;
pub type ID3D12Device2 = ID3D12Device;
pub type ID3D12Device4 = ID3D12Device;
pub type ID3D12Device5 = ID3D12Device;
pub type ID3D12Device8 = ID3D12Device;
pub type ID3D12Device9 = ID3D12Device;
pub type ID3D12Device10 = ID3D12Device;
pub type ID3D12Device11 = ID3D12Device;
pub type ID3D12Device12 = ID3D12Device;
pub type ID3D12Device14 = ID3D12Device;
pub type ID3D12Device15 = ID3D12Device;
pub type ID3D12CommandQueue1 = ID3D12CommandQueue;
pub type ID3D12Fence1 = ID3D12Fence;

impl ID3D12Device {
    /// Makes a D3D12-shaped device on Vulkan, NVIDIA first.
    pub fn new() -> Result<Self> {
        let instance = Instance::new(&InstanceOptions::from_env())
            .map_err(|_| Error::from_hresult(E_FAIL))?;
        let device = Device::new(
            &instance,
            &DeviceOptions {
                prefer_nvidia: true,
                ..Default::default()
            },
        )
        .map_err(|_| Error::from_hresult(E_FAIL))?;
        Ok(Self {
            object: Arc::new(Object {
                kind: Kind::Device(DeviceState { device }),
            }),
        })
    }

    /// Wraps an existing Vulkan device (used by tests and by the host layer
    /// when the device is already made).
    pub fn from_vulkan(device: Device) -> Self {
        Self {
            object: Arc::new(Object {
                kind: Kind::Device(DeviceState { device }),
            }),
        }
    }

    /// The Vulkan device behind it.
    pub fn vulkan(&self) -> Option<&Device> {
        self.object.device()
    }

    /// Creates a command queue of the described type.
    pub fn CreateCommandQueue<T>(&self, desc: &D3D12_COMMAND_QUEUE_DESC) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .object
            .device()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let queue = ID3D12CommandQueue {
            object: Arc::new(Object {
                kind: Kind::Queue(QueueState {
                    device,
                    kind: desc.Type,
                }),
            }),
        };
        T::try_from_object(queue.as_raw().cast())
    }

    /// Creates a fence at `initial`.
    pub fn CreateFence<T>(&self, initial: u64, _flags: D3D12_FENCE_FLAGS) -> Result<T>
    where
        T: crate::core::FromObject,
    {
        let device = self
            .object
            .device()
            .cloned()
            .ok_or_else(|| Error::from_hresult(E_FAIL))?;
        let timeline = TimelineSemaphore::new(&device, initial)
            .map_err(|_| Error::from_hresult(HRESULT(ERROR_NOT_ENOUGH_MEMORY as i32)))?;
        let fence = ID3D12Fence {
            object: Arc::new(Object {
                kind: Kind::Fence(FenceState { timeline }),
            }),
        };
        T::try_from_object(fence.as_raw().cast())
    }

    /// The adapter's locally unique id, derived from the Vulkan device.
    pub fn GetAdapterLuid(&self) -> LUID {
        match self.object.device() {
            Some(device) => {
                let adapter = device.adapter();
                LUID::new(
                    adapter.device_id ^ (adapter.vendor_id << 16),
                    adapter.vendor_id as i32,
                )
            }
            None => LUID::default(),
        }
    }

    /// Whether the device was removed (never, for now).
    pub fn GetDeviceRemovedReason(&self) -> crate::core::Result<()> {
        crate::core::hresult(S_OK)
    }

    /// The descriptor increment size for a heap type.
    pub fn GetDescriptorHandleIncrementSize(&self, heap: D3D12_DESCRIPTOR_HEAP_TYPE) -> u32 {
        match heap {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => 32,
            _ => 64,
        }
    }
}

impl ID3D12CommandQueue {
    /// Signals `fence` to `value` after what is on the queue (host-signalled
    /// for now: the queue's submissions are synchronous in this slice).
    pub fn Signal(&self, fence: &ID3D12Fence, value: u64) -> crate::core::Result<()> {
        match (&self.object.kind, &fence.object.kind) {
            (Kind::Queue(_), Kind::Fence(state)) => state.timeline.signal(value).map_err(|_| Error::from_hresult(E_FAIL)),
            _ => Err(Error::from_hresult(E_FAIL)),
        }
    }

    /// Waits for `fence` to reach `value`.
    pub fn Wait(&self, fence: &ID3D12Fence, value: u64) -> crate::core::Result<()> {
        match (&self.object.kind, &fence.object.kind) {
            (Kind::Queue(_), Kind::Fence(state)) => {
                // A GPU queue wait is queued; with nothing queued yet it is
                // the CPU wait.
                match state.timeline.wait(value, u64::MAX) {
                    Ok(true) => Ok(()),
                    _ => Err(Error::from_hresult(E_FAIL)),
                }
            }
            _ => Err(Error::from_hresult(E_FAIL)),
        }
    }

    /// The queue type.
    pub fn kind(&self) -> D3D12_COMMAND_LIST_TYPE {
        match &self.object.kind {
            Kind::Queue(state) => state.kind,
            _ => D3D12_COMMAND_LIST_TYPE_DIRECT,
        }
    }
}

impl ID3D12Fence {
    /// The value the GPU has reached.
    pub fn GetCompletedValue(&self) -> u64 {
        match &self.object.kind {
            Kind::Fence(state) => state.timeline.completed().unwrap_or(0),
            _ => 0,
        }
    }

    /// The next value the CPU has handed out.
    pub fn value(&self) -> u64 {
        match &self.object.kind {
            Kind::Fence(state) => state.timeline.value(),
            _ => 0,
        }
    }

    /// Raises the fence from the CPU (the host layer signals queues; this is
    /// for tests and immediate work).
    pub fn Signal(&self, value: u64) -> crate::core::Result<()> {
        match &self.object.kind {
            Kind::Fence(state) => state.timeline.signal(value).map_err(|_| Error::from_hresult(E_FAIL)),
            _ => Err(Error::from_hresult(E_FAIL)),
        }
    }

    /// Sets `event` once the fence reaches `value`.
    ///
    /// The wait is asynchronous on D3D12, so a helper thread performs it.
    /// The caller keeps `event` open until it is raised, as on Windows.
    pub fn SetEventOnCompletion(&self, value: u64, event: HANDLE) -> crate::core::Result<()> {
        if event.is_null() {
            SetLastError(ERROR_INVALID_HANDLE);
            return Err(Error::from_hresult(E_FAIL));
        }
        let reached = match &self.object.kind {
            Kind::Fence(state) => state.timeline.completed().unwrap_or(0) >= value,
            _ => return Err(Error::from_hresult(E_FAIL)),
        };
        if reached {
            crate::Win32::System::Threading::SetEvent(event);
            return Ok(());
        }
        // The object keeps the semaphore alive while the thread waits. The
        // handle is passed as an integer because raw pointers are not Send.
        let object = self.object.clone();
        let event = event as usize;
        std::thread::Builder::new()
            .name("fence-event".into())
            .spawn(move || {
                if let Kind::Fence(state) = &object.kind
                    && state.timeline.wait(value, u64::MAX).unwrap_or(false)
                {
                    crate::Win32::System::Threading::SetEvent(event as HANDLE);
                }
            })
            .map(|_| ())
            .map_err(|_| Error::from_hresult(E_FAIL))
    }
}

/// Keeps a BOOL result reachable for code that only reads the last error.
pub fn last_error_result() -> (BOOL, u32) {
    (FALSE, GetLastError())
}


marker_interface!(
    IUnknown,
    IDXGIOutput,
    IDXGISwapChain1,
    ID3D12CommandAllocator,
    ID3D12CommandList,
    ID3D12CommandSignature,
    ID3D12Debug,
    ID3D12Debug1,
    ID3D12Debug2,
    ID3D12DescriptorHeap,
    ID3D12Device14_Vtbl,
    ID3D12DeviceChild,
    ID3D12DeviceRemovedExtendedData1,
    ID3D12DeviceRemovedExtendedDataSettings,
    ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList1,
    ID3D12GraphicsCommandList2,
    ID3D12GraphicsCommandList2_Vtbl,
    ID3D12GraphicsCommandList4,
    ID3D12GraphicsCommandList4_Vtbl,
    ID3D12GraphicsCommandList6,
    ID3D12GraphicsCommandList7,
    ID3D12GraphicsCommandList7_Vtbl,
    ID3D12GraphicsCommandList_Vtbl,
    ID3D12Heap,
    ID3D12InfoQueue,
    ID3D12Object,
    ID3D12Pageable,
    ID3D12PipelineState,
    ID3D12ProtectedResourceSession,
    ID3D12QueryHeap,
    ID3D12Resource,
    ID3D12RootSignature,
    ID3D12XboxDmaCommandList,
    ID3DBlob,
    IDXGIAdapter,
    IDXGIAdapter1,
    IDXGIAdapter3,
    IDXGIDevice,
    IDXGIFactory1,
    IDXGIFactory2,
    IDXGIFactory4,
    IDXGIFactory5,
    IDXGIFactory6,
    IDXGIOutput6,
    IDXGISwapChain3,
);
marker_interface_into_unknown!(
    IDXGIOutput,
    IDXGISwapChain1,
    ID3D12CommandAllocator,
    ID3D12CommandList,
    ID3D12CommandSignature,
    ID3D12Debug,
    ID3D12Debug1,
    ID3D12Debug2,
    ID3D12DescriptorHeap,
    ID3D12Device14_Vtbl,
    ID3D12DeviceChild,
    ID3D12DeviceRemovedExtendedData1,
    ID3D12DeviceRemovedExtendedDataSettings,
    ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList1,
    ID3D12GraphicsCommandList2,
    ID3D12GraphicsCommandList2_Vtbl,
    ID3D12GraphicsCommandList4,
    ID3D12GraphicsCommandList4_Vtbl,
    ID3D12GraphicsCommandList6,
    ID3D12GraphicsCommandList7,
    ID3D12GraphicsCommandList7_Vtbl,
    ID3D12GraphicsCommandList_Vtbl,
    ID3D12Heap,
    ID3D12InfoQueue,
    ID3D12Object,
    ID3D12Pageable,
    ID3D12PipelineState,
    ID3D12ProtectedResourceSession,
    ID3D12QueryHeap,
    ID3D12Resource,
    ID3D12RootSignature,
    ID3D12XboxDmaCommandList,
    ID3DBlob,
    IDXGIAdapter,
    IDXGIAdapter1,
    IDXGIAdapter3,
    IDXGIDevice,
    IDXGIFactory1,
    IDXGIFactory2,
    IDXGIFactory4,
    IDXGIFactory5,
    IDXGIFactory6,
    IDXGIOutput6,
    IDXGISwapChain3,
);


#[path = "d3d12_methods.rs"]
mod methods;

// Free functions of `Win32::Graphics::Direct3D12`, as the `windows` crate
// has them beside the interfaces.

/// Makes a D3D12 device on Vulkan (the facade's [`ID3D12Device`]).
///
/// `padapter` and `minimumfeaturelevel` are what the caller would choose on
/// Windows; the Vulkan device picks its own adapter (NVIDIA first) and the
/// facade answers the highest feature level it has.
///
/// # Safety
/// `result__`, when not null, must be writable.
pub unsafe fn D3D12CreateDevice<P0, T>(
    padapter: P0,
    minimumfeaturelevel: crate::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL,
    result__: *mut Option<T>,
) -> crate::core::Result<()>
where
    P0: crate::core::Param<crate::core::IUnknown>,
    T: crate::core::FromObject,
{
    let _ = (padapter, minimumfeaturelevel);
    if result__.is_null() {
        return Err(Error::from_hresult(crate::Win32::Foundation::E_INVALIDARG));
    }
    let device = ID3D12Device::new()?;
    let made = <T as crate::core::FromObject>::try_from_object(device.object_ptr().cast())?;
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *result__ = Some(made) };
    Ok(())
}

/// Asks for a D3D12 debug interface.
///
/// The facade has no debug layer to hand out yet (the Vulkan host has
/// validation, not D3D12's interface), so it answers `E_NOINTERFACE`, which
/// the callers treat as "no debug layer".
///
/// # Safety
/// `result__`, when not null, must be writable.
pub unsafe fn D3D12GetDebugInterface<T>(result__: *mut Option<T>) -> crate::core::Result<()>
where
    T: crate::core::Interface,
{
    if !result__.is_null() {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *result__ = None };
    }
    Err(Error::from_hresult(crate::Win32::Foundation::E_NOINTERFACE))
}

/// Serializes a root signature.
///
/// Not implemented natively yet: the serializer's DXBC container is still to
/// write, so it answers `E_NOTIMPL` with both blobs left empty.
///
/// # Safety
/// The pointers, when not null, must be valid for the call.
pub unsafe fn D3D12SerializeRootSignature(
    prootsignature: *const D3D12_ROOT_SIGNATURE_DESC,
    version: D3D_ROOT_SIGNATURE_VERSION,
    ppblob: *mut Option<ID3DBlob>,
    pperrorblob: Option<*mut Option<ID3DBlob>>,
) -> crate::core::Result<()> {
    let _ = (prootsignature, version);
    if !ppblob.is_null() {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *ppblob = None };
    }
    if let Some(pperrorblob) = pperrorblob
        && !pperrorblob.is_null()
    {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *pperrorblob = None };
    }
    // TODO: serialize root signatures natively (the DXBC container).
    Err(Error::from_hresult(crate::Win32::Foundation::E_NOTIMPL))
}

/// Serializes a versioned root signature.
///
/// As [`D3D12SerializeRootSignature`].
///
/// # Safety
/// The pointers, when not null, must be valid for the call.
pub unsafe fn D3D12SerializeVersionedRootSignature(
    prootsignature: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    ppblob: *mut Option<ID3DBlob>,
    pperrorblob: Option<*mut Option<ID3DBlob>>,
) -> crate::core::Result<()> {
    let _ = prootsignature;
    if !ppblob.is_null() {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *ppblob = None };
    }
    if let Some(pperrorblob) = pperrorblob
        && !pperrorblob.is_null()
    {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *pperrorblob = None };
    }
    // TODO: serialize root signatures natively (the DXBC container).
    Err(Error::from_hresult(crate::Win32::Foundation::E_NOTIMPL))
}
