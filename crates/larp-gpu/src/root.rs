//! Root signatures.
//!
//! Serializing goes to the host's `D3D12SerializeRootSignature` (or its
//! versioned form): the description is laid out as on PC, and the blob it
//! returns works as the console's, whose two methods sit in the same slots.
//! The console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;

use crate::object::{
    self, E_INVALIDARG, E_NOTIMPL, E_POINTER, HRESULT, Iid, Object, ROOT_SIGNATURE, S_OK, Table,
    This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const CONSOLE_FLAGS: u32 = 0xff00_0000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Desc {
    parameter_count: u32,
    parameters: *const c_void,
    sampler_count: u32,
    samplers: *const c_void,
    flags: u32,
}

/// Every version's description starts with the fields of [`Desc`].
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VersionedDesc {
    version: u32,
    desc: Desc,
}

type Serialize =
    unsafe extern "win64" fn(*const Desc, u32, *mut *mut c_void, *mut *mut c_void) -> HRESULT;
type SerializeVersioned =
    unsafe extern "win64" fn(*const VersionedDesc, *mut *mut c_void, *mut *mut c_void) -> HRESULT;

/// An export of the host's `d3d12.dll` in System32, looked up once.
fn host_export(cache: &OnceLock<Option<usize>>, name: &CStr) -> Option<usize> {
    *cache.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<u16> = "d3d12.dll".encode_utf16().chain([0]).collect();
        // SAFETY: a NUL-terminated name; System32 only.
        let module = unsafe {
            LoadLibraryExW(
                dll.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }.map(|f| f as usize)
    })
}

fn without_console_flags(desc: Desc) -> Desc {
    if desc.flags & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", desc.flags),
            "root signature: the console's flags dropped"
        );
    }
    Desc {
        flags: desc.flags & !CONSOLE_FLAGS,
        ..desc
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "win64" fn serialize(
    desc: *const Desc,
    version: u32,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let desc = without_console_flags(desc);
    #[cfg(windows)]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12SerializeRootSignature") else {
            tracing::warn!("root signatures: no host d3d12.dll to serialize them");
            return E_NOTIMPL;
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe { std::mem::transmute::<usize, Serialize>(address)(&desc, version, blob, error) }
    }
    #[cfg(not(windows))]
    {
        native::serialize(&desc, version, blob, error)
    }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "win64" fn serialize_versioned(
    desc: *const VersionedDesc,
    blob: *mut *mut c_void,
    error: *mut *mut c_void,
) -> HRESULT {
    // The raw pointer is kept for the native serializer, which reads the
    // version's own union member; the value is what the Windows path copies.
    let versioned = desc;
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    #[cfg(windows)]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12SerializeVersionedRootSignature") else {
            tracing::warn!("root signatures: no host d3d12.dll to serialize them");
            return E_NOTIMPL;
        };
        let desc = VersionedDesc {
            desc: without_console_flags(desc.desc),
            ..desc
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe { std::mem::transmute::<usize, SerializeVersioned>(address)(&desc, blob, error) }
    }
    #[cfg(not(windows))]
    {
        // The versioned description is passed through as the title laid it
        // out: only its flags are the console's, and they sit at the same
        // offset in every version's struct.
        native::serialize_versioned(versioned, blob, error)
    }
}

type Deserialize =
    unsafe extern "win64" fn(*const u8, usize, *const Iid, *mut *mut c_void) -> HRESULT;

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`: our blobs are the
/// host's serialization, so the host's deserializer reads them, and its
/// object (IUnknown, then the description getter) is laid out as the
/// console's. The title's upscaler asks with the PC interface id.
pub extern "win64" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    {
        static FUNCTION: OnceLock<Option<usize>> = OnceLock::new();
        let Some(address) = host_export(&FUNCTION, c"D3D12CreateRootSignatureDeserializer") else {
            tracing::warn!("root signatures: no host d3d12.dll to deserialize them");
            return E_NOTIMPL;
        };
        // SAFETY: the export has this signature; it takes what the title passed.
        unsafe { std::mem::transmute::<usize, Deserialize>(address)(blob, size, iid, out) }
    }
    #[cfg(not(windows))]
    {
        native::create_deserializer(blob, size, iid, out)
    }
}

/// The native serializer: on Linux the facade (`larp-winapi`) writes the
/// `LRS1` blob its `CreateRootSignature` reads back, and the title gets a
/// console `ID3DBlob` over those bytes.
#[cfg(not(windows))]
mod native {
    use super::*;
    use windows::Win32::Graphics::Direct3D12 as d3d12;

    /// `ID3DBlob`: `8BA5FB08-5195-40E2-AC58-0D989C3A0102`.
    const BLOB_IID: Iid = guid(
        0x8ba5_fb08,
        0x5195,
        0x40e2,
        [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
    );
    /// `IUnknown`: `00000000-0000-0000-C000-000000000046`.
    const IUNKNOWN_IID: Iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

    /// A console `ID3DBlob` over the bytes the facade serialized.
    #[repr(C)]
    struct Blob {
        object: Object,
        bytes: Vec<u8>,
    }

    extern "win64" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
        let found = object::is(iid, &[BLOB_IID, IUNKNOWN_IID]).then_some(this);
        object::answer(object::BLOB, iid, found, out)
    }
    extern "win64" fn blob_pointer(this: This) -> *mut c_void {
        // SAFETY: `this` is one of our blobs.
        unsafe { (*this.cast::<Blob>()).bytes.as_ptr().cast_mut().cast() }
    }
    extern "win64" fn blob_size(this: This) -> usize {
        // SAFETY: as above.
        unsafe { (*this.cast::<Blob>()).bytes.len() }
    }
    /// The vtable's `Release`: the title calls it with the Win64 ABI, and
    /// `release_boxed` is a Rust function.
    extern "win64" fn blob_release(this: This) -> u32 {
        object::release_boxed::<Blob>(this)
    }

    /// IUnknown's three slots, then `GetBufferPointer` (0x18) and
    /// `GetBufferSize` (0x20).
    static BLOB_FUNCTIONS: Table<5> = Table([
        blob_query as *const (),
        object::add_ref as *const (),
        blob_release as *const (),
        blob_pointer as *const (),
        blob_size as *const (),
    ]);

    /// Hands a new `ID3DBlob` (taking its first reference) to `out`.
    fn hand_out_blob(bytes: Vec<u8>, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        let blob = Box::new(Blob {
            object: Object::new(&BLOB_FUNCTIONS),
            bytes,
        });
        let raw = Box::into_raw(blob).cast::<Object>();
        // SAFETY: a fresh object; `answer` takes its first reference and
        // writes the pointer.
        unsafe { object::answer(object::BLOB, &BLOB_IID, Some(raw), out.cast()) }
    }

    /// Turns the facade's result into the title's `(blob, error)` pair.
    fn hand_out(
        result: windows::core::Result<()>,
        made: Option<d3d12::ID3DBlob>,
        reason: Option<d3d12::ID3DBlob>,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        match result {
            Ok(()) => {
                let bytes = made
                    .as_ref()
                    .map(|made| {
                        // SAFETY: the blob's bytes live as long as the blob.
                        unsafe {
                            std::slice::from_raw_parts(
                                made.GetBufferPointer().cast::<u8>(),
                                made.GetBufferSize(),
                            )
                        }
                        .to_vec()
                    })
                    .unwrap_or_default();
                let _ = reason;
                if !blob.is_null() {
                    let outcome = hand_out_blob(bytes, blob);
                    if outcome < 0 {
                        return outcome;
                    }
                }
                if !error.is_null() {
                    // SAFETY: the title's optional out pointer.
                    unsafe { error.write(std::ptr::null_mut()) };
                }
                S_OK
            }
            Err(error_) => {
                if !blob.is_null() {
                    // SAFETY: the title's out pointer.
                    unsafe { blob.write(std::ptr::null_mut()) };
                }
                if !error.is_null() {
                    let _ = hand_out_blob(error_.message().into_bytes(), error);
                }
                error_.code().0
            }
        }
    }

    /// `D3D12SerializeRootSignature` through the facade.
    pub fn serialize(
        desc: &Desc,
        version: u32,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        let facade = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: desc.parameter_count,
            pParameters: desc.parameters.cast(),
            NumStaticSamplers: desc.sampler_count,
            pStaticSamplers: desc.samplers.cast(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAGS(desc.flags as i32),
        };
        let mut made: Option<d3d12::ID3DBlob> = None;
        let mut reason: Option<d3d12::ID3DBlob> = None;
        // SAFETY: the facade reads the description and fills the outs.
        let result = unsafe {
            d3d12::D3D12SerializeRootSignature(
                &facade,
                d3d12::D3D_ROOT_SIGNATURE_VERSION(version as i32),
                &mut made,
                Some(&mut reason),
            )
        };
        hand_out(result, made, reason, blob, error)
    }

    /// `D3D12SerializeVersionedRootSignature` through the facade: the
    /// description is copied whole (its union is the version's) and the
    /// console bits of the active version's flags are dropped.
    pub fn serialize_versioned(
        desc: *const VersionedDesc,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        // SAFETY: the pointer to the title's description is valid for its
        // version's struct.
        let mut copy: d3d12::D3D12_VERSIONED_ROOT_SIGNATURE_DESC =
            unsafe { std::ptr::read_unaligned(desc.cast()) };
        // SAFETY: `Version` names the active union member.
        unsafe {
            let (flags, where_) = match copy.Version.0 {
                2 => {
                    let flags = &mut copy.Anonymous.Desc_1_1.Flags;
                    (flags, "1.1")
                }
                3 => {
                    let flags = &mut copy.Anonymous.Desc_1_2.Flags;
                    (flags, "1.2")
                }
                _ => {
                    let flags = &mut copy.Anonymous.Desc_1_0.Flags;
                    (flags, "1.0")
                }
            };
            if flags.0 as u32 & CONSOLE_FLAGS != 0 {
                tracing::debug!(
                    version = where_,
                    flags = format_args!("{:#x}", flags.0),
                    "root signature: the console's flags dropped"
                );
            }
            flags.0 &= !(CONSOLE_FLAGS as i32);
        }
        let mut made: Option<d3d12::ID3DBlob> = None;
        let mut reason: Option<d3d12::ID3DBlob> = None;
        // SAFETY: the facade reads the versioned description and fills the outs.
        let result = unsafe {
            d3d12::D3D12SerializeVersionedRootSignature(&copy, &mut made, Some(&mut reason))
        };
        hand_out(result, made, reason, blob, error)
    }

    /// The parsed description of an `LRS1` blob, with the arrays the
    /// description points at kept alive beside it.
    #[repr(C)]
    struct Deserializer {
        object: Object,
        params: Vec<d3d12::D3D12_ROOT_PARAMETER>,
        ranges: Vec<Box<[d3d12::D3D12_DESCRIPTOR_RANGE]>>,
        samplers: Vec<d3d12::D3D12_STATIC_SAMPLER_DESC>,
        desc: d3d12::D3D12_ROOT_SIGNATURE_DESC,
    }

    /// `IID_ID3D12RootSignatureDeserializer`:
    /// `34AB647B-3CC8-46AC-841B-C0965645C046`.
    const DESERIALIZER_IID: Iid = guid(
        0x34ab_647b,
        0x3cc8,
        0x46ac,
        [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
    );

    extern "win64" fn deserializer_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
        let found = object::is(iid, &[DESERIALIZER_IID, IUNKNOWN_IID]).then_some(this);
        object::answer(object::DESERIALIZER, iid, found, out)
    }
    extern "win64" fn deserializer_release(this: This) -> u32 {
        object::release_boxed::<Deserializer>(this)
    }
    /// `GetRootSignatureDesc`: the description the blob held.
    extern "win64" fn deserializer_desc(this: This) -> *const d3d12::D3D12_ROOT_SIGNATURE_DESC {
        // SAFETY: `this` is one of our deserializers.
        unsafe { &(*this.cast::<Deserializer>()).desc }
    }
    static DESERIALIZER_FUNCTIONS: Table<4> = Table([
        deserializer_query as *const (),
        object::add_ref as *const (),
        deserializer_release as *const (),
        deserializer_desc as *const (),
    ]);

    /// One parameter as the blob holds it, before its ranges are placed.
    enum ParsedParam {
        Table(Vec<d3d12::D3D12_DESCRIPTOR_RANGE>),
        Constants { register: u32, space: u32, count: u32 },
        Descriptor { register: u32, space: u32 },
    }

    struct Cursor<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Cursor<'_> {
        fn u32(&mut self) -> Option<u32> {
            let slice = self.bytes.get(self.at..self.at + 4)?;
            self.at += 4;
            Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        }
        fn f32(&mut self) -> Option<f32> {
            Some(f32::from_bits(self.u32()?))
        }
    }

    /// Parses the facade's `LRS1` blob into the description `CreateRootSignature`
    /// reads back (`d3d12_root`'s format).
    fn parse(blob: &[u8]) -> Option<(Vec<d3d12::D3D12_ROOT_PARAMETER>, Vec<Box<[d3d12::D3D12_DESCRIPTOR_RANGE]>>, Vec<d3d12::D3D12_STATIC_SAMPLER_DESC>, i32)> {
        if blob.get(..8)? != b"LRS1\0\0\0\0" {
            return None;
        }
        let mut cursor = Cursor { bytes: blob, at: 8 };
        let _version = cursor.u32()?;
        let flags = cursor.u32()? as i32;
        let param_count = cursor.u32()?;
        let sampler_count = cursor.u32()?;
        let mut parsed: Vec<(d3d12::D3D12_ROOT_PARAMETER_TYPE, d3d12::D3D12_SHADER_VISIBILITY, ParsedParam)> = Vec::new();
        for _ in 0..param_count {
            let ty = cursor.u32()?;
            let visibility = cursor.u32()?;
            let param = match ty {
                0 => {
                    let count = cursor.u32()?;
                    let mut ranges = Vec::with_capacity(count as usize);
                    for _ in 0..count {
                        ranges.push(d3d12::D3D12_DESCRIPTOR_RANGE {
                            RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE(cursor.u32()? as i32),
                            NumDescriptors: cursor.u32()?,
                            BaseShaderRegister: cursor.u32()?,
                            RegisterSpace: cursor.u32()?,
                            OffsetInDescriptorsFromTableStart: cursor.u32()?,
                        });
                    }
                    ParsedParam::Table(ranges)
                }
                1 => ParsedParam::Constants {
                    register: cursor.u32()?,
                    space: cursor.u32()?,
                    count: cursor.u32()?,
                },
                _ => ParsedParam::Descriptor {
                    register: cursor.u32()?,
                    space: cursor.u32()?,
                },
            };
            parsed.push((
                d3d12::D3D12_ROOT_PARAMETER_TYPE(ty as i32),
                d3d12::D3D12_SHADER_VISIBILITY(visibility as i32),
                param,
            ));
        }
        let mut samplers = Vec::with_capacity(sampler_count as usize);
        for _ in 0..sampler_count {
            let mut sampler = d3d12::D3D12_STATIC_SAMPLER_DESC::default();
            sampler.Filter = d3d12::D3D12_FILTER(cursor.u32()? as i32);
            sampler.AddressU = d3d12::D3D12_TEXTURE_ADDRESS_MODE(cursor.u32()? as i32);
            sampler.AddressV = d3d12::D3D12_TEXTURE_ADDRESS_MODE(cursor.u32()? as i32);
            sampler.AddressW = d3d12::D3D12_TEXTURE_ADDRESS_MODE(cursor.u32()? as i32);
            sampler.MipLODBias = cursor.f32()?;
            sampler.MaxAnisotropy = cursor.u32()?;
            sampler.ComparisonFunc = d3d12::D3D12_COMPARISON_FUNC(cursor.u32()? as i32);
            sampler.BorderColor = d3d12::D3D12_STATIC_BORDER_COLOR(cursor.u32()? as i32);
            sampler.MinLOD = cursor.f32()?;
            sampler.MaxLOD = cursor.f32()?;
            sampler.ShaderRegister = cursor.u32()?;
            sampler.RegisterSpace = cursor.u32()?;
            sampler.ShaderVisibility = d3d12::D3D12_SHADER_VISIBILITY(cursor.u32()? as i32);
            samplers.push(sampler);
        }
        let mut ranges: Vec<Box<[d3d12::D3D12_DESCRIPTOR_RANGE]>> = Vec::new();
        for (_, _, param) in &parsed {
            if let ParsedParam::Table(table) = param {
                ranges.push(table.clone().into_boxed_slice());
            }
        }
        let mut params = Vec::with_capacity(parsed.len());
        let mut table = 0usize;
        for (ty, visibility, param) in parsed {
            let mut root = d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: ty,
                ShaderVisibility: visibility,
                ..Default::default()
            };
            // SAFETY: the union member set matches `ParameterType`.
            unsafe {
                match param {
                    ParsedParam::Table(_) => {
                        root.Anonymous.DescriptorTable = d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: ranges[table].len() as u32,
                            pDescriptorRanges: ranges[table].as_ptr(),
                        };
                        table += 1;
                    }
                    ParsedParam::Constants { register, space, count } => {
                        root.Anonymous.Constants = d3d12::D3D12_ROOT_CONSTANTS {
                            ShaderRegister: register,
                            RegisterSpace: space,
                            Num32BitValues: count,
                        };
                    }
                    ParsedParam::Descriptor { register, space } => {
                        root.Anonymous.Descriptor = d3d12::D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: register,
                            RegisterSpace: space,
                        };
                    }
                }
            }
            params.push(root);
        }
        Some((params, ranges, samplers, flags))
    }

    /// `D3D12CreateRootSignatureDeserializer` on an `LRS1` blob: real D3D12
    /// answers `ID3D12RootSignatureDeserializer` only (its versioned
    /// interface has a separate entry point).
    pub fn create_deserializer(
        blob: *const u8,
        size: usize,
        iid: *const Iid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        let wanted = unsafe { iid.as_ref() };
        if wanted != Some(&DESERIALIZER_IID) {
            let iid = wanted.map(object::guid_text).unwrap_or_default();
            tracing::warn!(%iid, "root signature deserializer: interface not known");
            return object::E_NOINTERFACE;
        }
        // SAFETY: the title passes `size` readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
        let Some((params, ranges, samplers, flags)) = parse(bytes) else {
            tracing::warn!(size, "root signature deserializer: not an LRS1 blob");
            return E_INVALIDARG;
        };
        let desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAGS(flags),
        };
        let object = Box::new(Deserializer {
            object: Object::new(&DESERIALIZER_FUNCTIONS),
            params,
            ranges,
            samplers,
            desc,
        });
        let raw = Box::into_raw(object).cast::<Object>();
        // SAFETY: a fresh object; `answer` takes its first reference.
        unsafe { object::answer(object::DESERIALIZER, &DESERIALIZER_IID, Some(raw), out.cast()) }
    }
}

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "win64" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature: created");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

