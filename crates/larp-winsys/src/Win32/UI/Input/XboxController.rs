//! `Win32::UI::Input::XboxController`: XInput's shapes, with no pads.
//!
//! Linux has no XInput: `XInputGetState` reports every slot empty
//! (`ERROR_DEVICE_NOT_CONNECTED`), so the caller falls back to its other
//! pad sources. The structs and button bits are the real ones, so the
//! conversion code around them compiles and runs unchanged.

#![allow(non_snake_case, non_upper_case_globals)]

/// The controller is not plugged in.
pub const ERROR_DEVICE_NOT_CONNECTED: u32 = 1167;

pub type XINPUT_GAMEPAD_BUTTON_FLAGS = u16;

/// A pad's buttons and axes.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XINPUT_GAMEPAD {
    pub wButtons: XINPUT_GAMEPAD_BUTTON_FLAGS,
    pub bLeftTrigger: u8,
    pub bRightTrigger: u8,
    pub sThumbLX: i16,
    pub sThumbLY: i16,
    pub sThumbRX: i16,
    pub sThumbRY: i16,
}

/// A pad's state and when it changed.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XINPUT_STATE {
    pub dwPacketNumber: u32,
    pub Gamepad: XINPUT_GAMEPAD,
}

/// Motor speeds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XINPUT_VIBRATION {
    pub wLeftMotorSpeed: u16,
    pub wRightMotorSpeed: u16,
}

pub const XINPUT_GAMEPAD_DPAD_UP: XINPUT_GAMEPAD_BUTTON_FLAGS = 1;
pub const XINPUT_GAMEPAD_DPAD_DOWN: XINPUT_GAMEPAD_BUTTON_FLAGS = 2;
pub const XINPUT_GAMEPAD_DPAD_LEFT: XINPUT_GAMEPAD_BUTTON_FLAGS = 4;
pub const XINPUT_GAMEPAD_DPAD_RIGHT: XINPUT_GAMEPAD_BUTTON_FLAGS = 8;
pub const XINPUT_GAMEPAD_START: XINPUT_GAMEPAD_BUTTON_FLAGS = 16;
pub const XINPUT_GAMEPAD_BACK: XINPUT_GAMEPAD_BUTTON_FLAGS = 32;
pub const XINPUT_GAMEPAD_LEFT_THUMB: XINPUT_GAMEPAD_BUTTON_FLAGS = 64;
pub const XINPUT_GAMEPAD_RIGHT_THUMB: XINPUT_GAMEPAD_BUTTON_FLAGS = 128;
pub const XINPUT_GAMEPAD_LEFT_SHOULDER: XINPUT_GAMEPAD_BUTTON_FLAGS = 256;
pub const XINPUT_GAMEPAD_RIGHT_SHOULDER: XINPUT_GAMEPAD_BUTTON_FLAGS = 512;
pub const XINPUT_GAMEPAD_A: XINPUT_GAMEPAD_BUTTON_FLAGS = 4096;
pub const XINPUT_GAMEPAD_B: XINPUT_GAMEPAD_BUTTON_FLAGS = 8192;
pub const XINPUT_GAMEPAD_X: XINPUT_GAMEPAD_BUTTON_FLAGS = 16384;
pub const XINPUT_GAMEPAD_Y: XINPUT_GAMEPAD_BUTTON_FLAGS = 32768;

/// Reads a pad's state. Stubbed on Linux: no slot has a pad.
///
/// # Safety
/// As Win32: `pstate` must be writable when the call succeeds; it is not
/// touched here.
pub unsafe fn XInputGetState(_dwuserindex: u32, pstate: *mut XINPUT_STATE) -> u32 {
    if !pstate.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { pstate.write(XINPUT_STATE::default()) };
    }
    ERROR_DEVICE_NOT_CONNECTED
}

/// Sets a pad's motors. Stubbed on Linux: no slot has a pad.
///
/// # Safety
/// As Win32: `pvibration` must be readable when the call succeeds; it is
/// not read here.
pub unsafe fn XInputSetState(_dwuserindex: u32, pvibration: *const XINPUT_VIBRATION) -> u32 {
    let _ = pvibration;
    ERROR_DEVICE_NOT_CONNECTED
}
