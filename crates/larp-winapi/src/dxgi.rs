//! `DXGI` values used as data: formats and flags.
//!
//! The console's format numbers are not DXGI's; larp-gpu maps them itself
//! (`resource::pc_format`), so these are only the PC values it compares
//! against.

pub use crate::dxgi_types::*;

/// Makes a DXGI factory.
///
/// The facade's DXGI objects are markers over the same reference-counted
/// object model as the D3D12 interfaces: factory and adapter enumeration are
/// stubbed (`EnumAdapter*`) until a DXGI host layer exists, but the factory
/// itself is a real object that casts and lives by reference counting, as
/// on Windows.
///
/// # Safety
/// As on Windows; nothing is dereferenced here.
pub unsafe fn CreateDXGIFactory1<T: crate::Win32::Graphics::Direct3D12::ObjectInterface>() -> crate::core::Result<T> {
    crate::Win32::Graphics::Direct3D12::make_marker()
}

/// As [`CreateDXGIFactory1`]; `flags` only matter to DXGI's debug layer.
///
/// # Safety
/// As on Windows; nothing is dereferenced here.
pub unsafe fn CreateDXGIFactory2<T: crate::Win32::Graphics::Direct3D12::ObjectInterface>(
    flags: DXGI_CREATE_FACTORY_FLAGS,
) -> crate::core::Result<T> {
    let _ = flags;
    crate::Win32::Graphics::Direct3D12::make_marker()
}

// DXGI interfaces (the marker implementations live beside the D3D12 ones).
pub use crate::Win32::Graphics::Direct3D12::{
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
};
