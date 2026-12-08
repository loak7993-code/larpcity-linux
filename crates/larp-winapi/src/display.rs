//! `Win32::Devices::Display`: display device information.
//!
//! There is no display server here yet, so `DisplayConfigGetDeviceInfo`
//! is a stub that reports `ERROR_NOT_SUPPORTED`; callers fall back to the
//! DXGI description.

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]
use crate::Win32::Foundation::LUID;

/// What a display-info packet asks for.
pub type DISPLAYCONFIG_DEVICE_INFO_TYPE = i32;
/// The adapter's device name.
pub const DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME: DISPLAYCONFIG_DEVICE_INFO_TYPE = 4;

/// The head of every display-info packet.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DISPLAYCONFIG_DEVICE_INFO_HEADER {
    pub r#type: DISPLAYCONFIG_DEVICE_INFO_TYPE,
    pub size: u32,
    pub adapterId: LUID,
    pub id: u32,
}

/// Asks for an adapter's device name.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DISPLAYCONFIG_ADAPTER_NAME {
    pub header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
    pub adapterDevicePath: [u16; 128],
}

impl Default for DISPLAYCONFIG_ADAPTER_NAME {
    fn default() -> Self {
        // SAFETY: all fields are plain data and zero is valid.
        unsafe { core::mem::zeroed() }
    }
}

/// The device name of an adapter.
///
/// Stub: no display server is queried, so it reports
/// `ERROR_NOT_SUPPORTED` (31) and fills nothing.
///
/// # Safety
/// `request_packet` must point to a packet of the size its header declares.
pub unsafe fn DisplayConfigGetDeviceInfo(
    request_packet: *mut DISPLAYCONFIG_DEVICE_INFO_HEADER,
) -> i32 {
    let _ = request_packet;
    31
}
