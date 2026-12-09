//! Host DXIL compatibility through the standalone dxil-spirv C ABI (major 2).
//! The library is loaded only for PC-layout shaders, which includes renderer
//! translations and the replacement shaders compiled by DXC.

use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

use libloading::Library;
use super::super::d3d12_root::{RootParam, RootSignatureState};

type Handle = *mut c_void;
#[repr(C)]
struct Register { stage: u32, kind: u32, index: u32, space: u32, register: u32, count: u32, alignment: u32 }
#[derive(Default, Clone, Copy)]
#[repr(C)]
struct Binding { set: u32, binding: u32, root_word: u32, heap_offset: u32, heap: u8, descriptor: u32 }
#[repr(C)]
struct Uav { register: Register, counter: u8 }
#[repr(C)]
struct Cbv { binding: Binding, push: u8 }
#[repr(C)]
struct Compiled { data: *const u32, size: usize }

type ResourceCallback = unsafe extern "C" fn(Handle, *const Register, *mut Binding) -> u8;
type UavCallback = unsafe extern "C" fn(Handle, *const Uav, *mut Binding) -> u8;
type CbvCallback = unsafe extern "C" fn(Handle, *const Register, *mut Cbv) -> u8;

// The high bits let a declaration beginning inside a table range address
// that range at its own Vulkan binding, with array element zero at its base.
pub const BINDING_STRIDE: u32 = 4096;
fn map_register(root: &RootSignatureState, reg: &Register, class: i32) -> Option<Binding> {
    let stage = match reg.stage { 6 => 0, 13 => 6, 14 => 7, n => n as i32 };
    for (index, parameter) in root.params.iter().enumerate() {
        if parameter.visibility != 0 && parameter.visibility != stage { continue; }
        let base = match &parameter.kind {
            RootParam::Table(ranges) => {
                let Some((i, range)) = ranges.iter().enumerate().find(|(_, r)| {
                    r.range_type == class && r.space == reg.space && reg.register >= r.base_register
                        && u64::from(reg.register - r.base_register) + u64::from(reg.count) <= u64::from(r.count)
                }) else { continue };
                let delta = reg.register - range.base_register;
                root.binding(index as u32, i as u32)?.checked_add(delta.checked_mul(BINDING_STRIDE)?)?
            }
            kind => {
                let c = match kind { RootParam::Srv => 0, RootParam::Uav => 1, RootParam::Cbv => 2,
                    RootParam::Constants { .. } => 2, _ => continue };
                if c != class || parameter.space != reg.space || parameter.register != reg.register || reg.count != 1 { continue; }
                if let RootParam::Constants { .. } = kind {
                    return Some(Binding { root_word: root.constants_range(index as u32)?.0 / 4, descriptor: u32::MAX, ..Default::default() });
                }
                root.binding(index as u32, 0)?
            }
        };
        let descriptor = match reg.kind { 11 | 12 => 1, _ => 0 };
        return Some(Binding { binding: base, descriptor, ..Default::default() });
    }
    if class == 3 && reg.count == 1 {
        let i = root.static_samplers.iter().position(|s| s.ShaderRegister == reg.register
            && s.RegisterSpace == reg.space && (s.ShaderVisibility.0 == 0 || s.ShaderVisibility.0 == stage))?;
        return Some(Binding { binding: root.static_binding(i), ..Default::default() });
    }
    None
}

unsafe fn remap(user: Handle, reg: *const Register, class: i32) -> Option<Binding> {
    // The synchronous converter call borrows both from its caller.
    unsafe { map_register(user.cast::<RootSignatureState>().as_ref()?, reg.as_ref()?, class) }
}
unsafe extern "C" fn srv(user: Handle, reg: *const Register, out: *mut Binding) -> u8 {
    let Some(b) = (unsafe { remap(user, reg, 0) }) else { return 0 };
    unsafe { out.write(b); out.add(1).write(Binding::default()); }
    1
}
unsafe extern "C" fn sampler(user: Handle, reg: *const Register, out: *mut Binding) -> u8 {
    let Some(b) = (unsafe { remap(user, reg, 3) }) else { return 0 };
    unsafe { out.write(b); }
    1
}
unsafe extern "C" fn uav(user: Handle, reg: *const Uav, out: *mut Binding) -> u8 {
    if unsafe { (*reg).counter != 0 } { return 0; }
    let Some(b) = (unsafe { remap(user, reg.cast(), 1) }) else { return 0 };
    unsafe { out.write(b); out.add(1).write(Binding::default()); out.add(2).write(Binding::default()); }
    1
}
unsafe extern "C" fn cbv(user: Handle, reg: *const Register, out: *mut Cbv) -> u8 {
    let Some(mut b) = (unsafe { remap(user, reg, 2) }) else { return 0 };
    let push = b.descriptor == u32::MAX;
    if push { b.set = b.root_word; } // First word of the C union is offset_in_words.
    unsafe { out.write(Cbv { binding: b, push: push.into() }); }
    1
}

macro_rules! api {
    ($($name:ident: $ty:ty),+ $(,)?) => {
        struct Api { _library: Library, $($name: $ty),+ }
        impl Api {
            fn load() -> Result<Self, String> {
                // The SONAME pins ABI major 2; all pointers remain live with the library.
                unsafe {
                    let library = Library::new("libdxil-spirv-c-shared.so.2").map_err(|e| e.to_string())?;
                    Ok(Self {
                        $($name: *library.get(concat!("dxil_spv_",stringify!($name),"\0").as_bytes()).map_err(|e| e.to_string())?),+,
                        _library: library,
                    })
                }
            }
        }
    };
}
api! {
    parse_dxil_blob: unsafe extern "C" fn(*const c_void, usize, *mut Handle) -> i32,
    parsed_blob_free: unsafe extern "C" fn(Handle),
    parsed_blob_get_shader_stage: unsafe extern "C" fn(Handle) -> u32,
    create_converter: unsafe extern "C" fn(Handle, *mut Handle) -> i32,
    converter_free: unsafe extern "C" fn(Handle),
    converter_set_root_constant_word_count: unsafe extern "C" fn(Handle,u32),
    converter_set_srv_remapper: unsafe extern "C" fn(Handle,ResourceCallback,Handle),
    converter_set_sampler_remapper: unsafe extern "C" fn(Handle,ResourceCallback,Handle),
    converter_set_cbv_remapper: unsafe extern "C" fn(Handle,CbvCallback,Handle),
    converter_set_uav_remapper: unsafe extern "C" fn(Handle,UavCallback,Handle),
    converter_add_option: unsafe extern "C" fn(Handle,*const c_void) -> i32,
    converter_run: unsafe extern "C" fn(Handle) -> i32,
    converter_get_compiled_spirv: unsafe extern "C" fn(Handle,*mut Compiled) -> i32,
    get_version: unsafe extern "C" fn(*mut u32,*mut u32,*mut u32),
}
struct Owned(Handle, unsafe extern "C" fn(Handle));
impl Drop for Owned {
    fn drop(&mut self) { unsafe { (self.1)(self.0) }; }
}
fn api() -> Result<&'static Api, String> {
    static LIB: OnceLock<Result<Api, String>> = OnceLock::new();
    LIB.get_or_init(Api::load).as_ref().map_err(Clone::clone)
}
pub fn version() -> Result<[u32; 3], String> {
    let mut v = [0; 3];
    unsafe { (api()?.get_version)(&mut v[0], &mut v[1], &mut v[2]) };
    Ok(v)
}
pub fn compile(bytes: &[u8], expected_stage: u32, root: Option<&RootSignatureState>) -> Result<Vec<u32>, String> {
    let api = api()?;
    let check = |code, operation| if code == 0 { Ok(()) } else { Err(format!("dxil-spirv {operation} returned {code}")) };
    unsafe {
        let mut parsed = ptr::null_mut();
        check((api.parse_dxil_blob)(bytes.as_ptr().cast(),bytes.len(),&mut parsed), "parse")?;
        let blob = Owned(parsed,api.parsed_blob_free);
        if (api.parsed_blob_get_shader_stage)(blob.0) != expected_stage { return Err("DXIL stage mismatch".into()) }
        let mut converter = ptr::null_mut();
        check((api.create_converter)(blob.0,&mut converter), "create")?;
        let converter = Owned(converter,api.converter_free);
        let user = root.map_or(ptr::null_mut(), |r| ptr::from_ref(r).cast_mut().cast());
        (api.converter_set_srv_remapper)(converter.0,srv,user);
        (api.converter_set_uav_remapper)(converter.0,uav,user);
        (api.converter_set_cbv_remapper)(converter.0,cbv,user);
        (api.converter_set_sampler_remapper)(converter.0,sampler,user);
        (api.converter_set_root_constant_word_count)(converter.0,root.map_or(0, |r| r.push_size / 4));
        // dxil_spv_option_barycentric_khr: extension form used by the Vulkan backend.
        let barycentric = [21u32, 1];
        check((api.converter_add_option)(converter.0,barycentric.as_ptr().cast()), "barycentric option")?;
        check((api.converter_run)(converter.0), "compile")?;
        let mut output = Compiled { data: ptr::null(), size: 0 };
        check((api.converter_get_compiled_spirv)(converter.0,&mut output), "read result")?;
        if output.size < 20 || output.size % 4 != 0 || output.data.is_null() { return Err("invalid compiled SPIR-V".into()) }
        Ok(std::slice::from_raw_parts(output.data,output.size / 4).to_vec())
    }
}
