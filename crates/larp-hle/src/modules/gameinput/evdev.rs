//! Linux input through evdev: the keyboard, the mouse and the gamepads as
//! `/dev/input/event*` devices, behind the same [`Source`] seam as the
//! Windows host path (`super::host`) and SDL (`super::sdl`).
//!
//! One thread owns every open device. It polls them, decodes their
//! `input_event`s into the layer's Windows vocabulary (VK_ virtual keys and
//! the XInput-shaped [`PadState`]), rescans `/dev/input` for hot-plug, and
//! applies rumble through the force-feedback interface. The hub's poll
//! thread reads snapshots under a mutex, as it does with SDL.
//!
//! Keys map by position, qwerty (evdev `KEY_A` is VK `A`, wherever the
//! layout puts the character), the way X11 keycodes do; auto-repeat
//! (`value == 2`) is ignored. The mouse feeds the layer's atomics through
//! [`super::mouse::evdev_motion`] and friends, so relative motion, buttons
//! and the wheel go through the same capture lock as Raw Input does on
//! Windows. Absolute tablets are read as motion between their positions.
//!
//! # Permissions
//!
//! `/dev/input/event*` is `root:input 0660` by default. Either add the user
//! to the `input` group (`sudo usermod -aG input "$USER"`, then log in
//! again) or install a udev rule, e.g. in
//! `/etc/udev/rules.d/60-larp-input.rules`:
//!
//! ```text
//! KERNEL=="event*", SUBSYSTEM=="input", TAG+="uaccess"
//! ```
//!
//! (`uaccess` gives the user logged in at the seat access, on desktops that
//! run systemd-logind; a plain `MODE:="0660", GROUP:="input"` works too.)
//! Without either, this module logs once and leaves the existing stubs.
//!
//! # What remains
//!
//! - SDL3 as the Linux backend (its gamepad database would recognise more
//!   pads, and it handles Bluetooth reconnects itself).
//! - DualSense / DualShock 4 through `hidraw`: their touchpad, gyro,
//!   adaptive triggers and light bar (here they only work as evdev pads).
//! - Force feedback beyond rumble (trigger motors, haptics).
//! - Keyboard layout beside qwerty, and dead keys / characters (`code_point`
//!   stays 0: the title reads virtual keys and scan codes only).

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::raw::{c_int, c_ulong};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::host;
use super::mouse;
use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PADS, PadState, Packets, RIGHT,
    RIGHT_SHOULDER, RIGHT_STICK, Rumbler, Source, UP, VIEW, X, Y,
};

/// Where Linux input devices live.
const INPUT_DIR: &str = "/dev/input";
/// How often `/dev/input` is rescanned for devices that came or went.
const SCAN: Duration = Duration::from_millis(500);
/// `struct input_event` is 24 bytes on 64-bit Linux; every arch we build for
/// is 64-bit.
const EVENT_SIZE: usize = 24;
/// evdev's `KEY_CNT`: `KEY_MAX + 1`.
const KEY_COUNT: usize = 0x300;
/// The largest evdev code this module indexes arrays with (`ABS_CNT`).
const ABS_COUNT: usize = 0x40;

/// Event types and codes (`linux/input-event-codes.h`).
const EV_KEY: u16 = 1;
const EV_REL: u16 = 2;
const EV_ABS: u16 = 3;
const EV_FF: u16 = 0x15;

const REL_X: u16 = 0;
const REL_Y: u16 = 1;
const REL_HWHEEL: u16 = 6;
const REL_WHEEL: u16 = 8;

const ABS_X: u16 = 0;
const ABS_Y: u16 = 1;
const ABS_Z: u16 = 2;
const ABS_RX: u16 = 3;
const ABS_RY: u16 = 4;
const ABS_RZ: u16 = 5;
const ABS_GAS: u16 = 9;
const ABS_BRAKE: u16 = 10;
const ABS_HAT0X: u16 = 0x10;
const ABS_HAT0Y: u16 = 0x11;

const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const BTN_SIDE: u16 = 0x113;
const BTN_EXTRA: u16 = 0x114;
const BTN_SOUTH: u16 = 0x130;
const BTN_EAST: u16 = 0x131;
const BTN_NORTH: u16 = 0x133;
const BTN_WEST: u16 = 0x134;
const BTN_TL: u16 = 0x136;
const BTN_TR: u16 = 0x137;
const BTN_TL2: u16 = 0x138;
const BTN_TR2: u16 = 0x139;
const BTN_SELECT: u16 = 0x13a;
const BTN_START: u16 = 0x13b;
const BTN_THUMBL: u16 = 0x13d;
const BTN_THUMBR: u16 = 0x13e;
const BTN_DPAD_UP: u16 = 0x220;
const BTN_DPAD_DOWN: u16 = 0x221;
const BTN_DPAD_LEFT: u16 = 0x222;
const BTN_DPAD_RIGHT: u16 = 0x223;
const BTN_TOOL_PEN: u16 = 0x140;
const BTN_STYLUS: u16 = 0x14b;

const KEY_A: u16 = 30;
const KEY_SPACE: u16 = 57;
const KEY_ENTER: u16 = 28;

/// `O_NONBLOCK` (the same on every 64-bit Linux arch we build for).
const O_NONBLOCK: i32 = 0o4000;

mod sys {
    use std::os::raw::{c_int, c_ulong};

    pub const POLLIN: i16 = 0x1;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: i16,
        pub revents: i16,
    }

    // SAFETY: standard C library entry points, called with a live fd array
    // and a request built from the kernel's own _IOC macros.
    unsafe extern "C" {
        pub fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
        pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }
}

/// `struct input_event`: a timestamp and the event (64-bit `timeval`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct InputEvent {
    seconds: i64,
    micros: i64,
    kind: u16,
    code: u16,
    value: i32,
}

const _: () = assert!(size_of::<InputEvent>() == EVENT_SIZE);

impl InputEvent {
    fn bytes(&self) -> [u8; EVENT_SIZE] {
        // SAFETY: plain integers, no padding (size asserted above), so every
        // bit pattern is valid and the array copies exactly the struct.
        unsafe { std::ptr::read_unaligned((self as *const InputEvent).cast::<[u8; EVENT_SIZE]>()) }
    }
}

/// The events in a buffer read from a device (whole events only).
fn parse_events(bytes: &[u8]) -> impl Iterator<Item = InputEvent> + '_ {
    bytes.chunks_exact(EVENT_SIZE).map(|chunk| {
        // SAFETY: InputEvent is plain integers (every bit pattern valid) and
        // chunk is exactly its size.
        unsafe { std::ptr::read_unaligned(chunk.as_ptr().cast::<InputEvent>()) }
    })
}

/// A key event's press (1) or release (0); auto-repeat (2) is none.
fn edge(value: i32) -> Option<bool> {
    match value {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

// ioctl requests, as the kernel's `_IOC` macros build them.
const fn ioc(dir: u64, type_: u8, nr: u8, size: usize) -> c_ulong {
    (dir << 30) | ((size as u64) << 16) | ((type_ as u64) << 8) | nr as u64
}
const fn ior(type_: u8, nr: u8, size: usize) -> c_ulong {
    ioc(2, type_, nr, size)
}
const fn iow(type_: u8, nr: u8, size: usize) -> c_ulong {
    ioc(1, type_, nr, size)
}
const fn eviocgbit(ev: u16, len: usize) -> c_ulong {
    ior(b'E', 0x20 + ev as u8, len)
}
const fn eviocgabs(abs: u16) -> c_ulong {
    ior(b'E', 0x40 + abs as u8, size_of::<AbsInfo>())
}
const fn eviocgname(len: usize) -> c_ulong {
    ior(b'E', 0x06, len)
}
const fn eviocsff() -> c_ulong {
    iow(b'E', 0x80, size_of::<FfEffect>())
}
const fn eviocrmff() -> c_ulong {
    iow(b'E', 0x81, size_of::<i32>())
}

fn bit(bits: &[u8], n: u16) -> bool {
    bits.get(n as usize / 8)
        .is_some_and(|byte| byte & (1 << (n % 8)) != 0)
}

/// A device's event-type or code bits, or none when the ioctl fails.
fn event_bits(fd: RawFd, ev: u16, len: usize) -> Option<Vec<u8>> {
    let mut bits = vec![0u8; len];
    // SAFETY: `len` writable bytes for the kernel to fill.
    let result = unsafe { sys::ioctl(fd, eviocgbit(ev, len), bits.as_mut_ptr()) };
    (result >= 0).then_some(bits)
}

/// What a device can do, from its capability bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Caps {
    keyboard: bool,
    mouse: bool,
    gamepad: bool,
    tablet: bool,
    force_feedback: bool,
}

impl Caps {
    fn any(self) -> bool {
        self.keyboard || self.mouse || self.gamepad || self.tablet || self.force_feedback
    }
}

/// Reads a device's capabilities; `None` when it is not an evdev device (or
/// not readable).
fn probe(fd: RawFd) -> Option<Caps> {
    let types = event_bits(fd, 0, 8)?;
    let has = |ev: u16| bit(&types, ev);
    let keys = event_bits(fd, EV_KEY, KEY_COUNT / 8).unwrap_or_default();
    let rel = event_bits(fd, EV_REL, 8).unwrap_or_default();
    let abs = event_bits(fd, EV_ABS, ABS_COUNT / 8).unwrap_or_default();
    let ff = event_bits(fd, EV_FF, 16).unwrap_or_default();
    let gamepad = has(EV_KEY)
        && bit(&keys, BTN_SOUTH)
        && (bit(&abs, ABS_X) || bit(&abs, ABS_HAT0X) || bit(&keys, BTN_TL));
    let mouse = bit(&rel, REL_X)
        || bit(&rel, REL_Y)
        || (has(EV_KEY) && bit(&keys, BTN_LEFT));
    let tablet = has(EV_ABS)
        && bit(&abs, ABS_X)
        && bit(&abs, ABS_Y)
        && (bit(&keys, BTN_TOOL_PEN) || bit(&keys, BTN_STYLUS));
    let keyboard = has(EV_KEY)
        && !gamepad
        && (bit(&keys, KEY_A) || bit(&keys, KEY_SPACE) || bit(&keys, KEY_ENTER));
    Some(Caps {
        keyboard,
        mouse,
        gamepad,
        tablet,
        force_feedback: has(EV_FF) && bit(&ff, FF_RUMBLE),
    })
}

fn device_name(fd: RawFd) -> String {
    let mut name = [0u8; 128];
    // SAFETY: 128 writable bytes for the kernel to fill.
    let result = unsafe { sys::ioctl(fd, eviocgname(name.len()), name.as_mut_ptr()) };
    if result <= 0 {
        return String::new();
    }
    let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
    String::from_utf8_lossy(&name[..end]).into_owned()
}

/// `struct input_absinfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

/// An absolute axis' range, to bring its values into stick (-1..1) or
/// trigger (0..1) units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AbsRange {
    min: i32,
    max: i32,
}

impl AbsRange {
    fn read(fd: RawFd, code: u16) -> Option<AbsRange> {
        let mut info = AbsInfo::default();
        // SAFETY: room for the kernel's input_absinfo.
        let result = unsafe { sys::ioctl(fd, eviocgabs(code), &mut info) };
        (result >= 0 && info.maximum > info.minimum)
            .then_some(AbsRange { min: info.minimum, max: info.maximum })
    }

    fn span(self) -> f64 {
        f64::from(self.max - self.min)
    }

    /// `value` as -1..1 (the middle is 0).
    fn stick(self, value: i32) -> f32 {
        let unit = f64::from(value - self.min) / self.span() * 2.0 - 1.0;
        unit.clamp(-1.0, 1.0) as f32
    }

    /// `value` as 0..1.
    fn trigger(self, value: i32) -> f32 {
        (f64::from(value - self.min) / self.span()).clamp(0.0, 1.0) as f32
    }
}

// ---------------------------------------------------------------------------
// Mapping tables: evdev codes to the layer's Windows vocabulary.
// ---------------------------------------------------------------------------

/// evdev `KEY_*` to Win32 virtual keys, qwerty by position (not by the
/// character the layout gives the key). Codes appear once each.
const KEYS: &[(u16, u8)] = &[
    (0x01, 0x1B), // ESC
    (0x02, b'1'),
    (0x03, b'2'),
    (0x04, b'3'),
    (0x05, b'4'),
    (0x06, b'5'),
    (0x07, b'6'),
    (0x08, b'7'),
    (0x09, b'8'),
    (0x0a, b'9'),
    (0x0b, b'0'),
    (0x0c, 0xBD), // MINUS
    (0x0d, 0xBB), // EQUAL
    (0x0e, 0x08), // BACKSPACE
    (0x0f, 0x09), // TAB
    (0x10, b'Q'),
    (0x11, b'W'),
    (0x12, b'E'),
    (0x13, b'R'),
    (0x14, b'T'),
    (0x15, b'Y'),
    (0x16, b'U'),
    (0x17, b'I'),
    (0x18, b'O'),
    (0x19, b'P'),
    (0x1a, 0xDB), // LEFTBRACE
    (0x1b, 0xDD), // RIGHTBRACE
    (0x1c, 0x0D), // ENTER
    (0x1d, 0xA2), // LEFTCTRL
    (0x1e, b'A'),
    (0x1f, b'S'),
    (0x20, b'D'),
    (0x21, b'F'),
    (0x22, b'G'),
    (0x23, b'H'),
    (0x24, b'J'),
    (0x25, b'K'),
    (0x26, b'L'),
    (0x27, 0xBA), // SEMICOLON
    (0x28, 0xDE), // APOSTROPHE
    (0x29, 0xC0), // GRAVE
    (0x2a, 0xA0), // LEFTSHIFT
    (0x2b, 0xDC), // BACKSLASH
    (0x2c, b'Z'),
    (0x2d, b'X'),
    (0x2e, b'C'),
    (0x2f, b'V'),
    (0x30, b'B'),
    (0x31, b'N'),
    (0x32, b'M'),
    (0x33, 0xBC), // COMMA
    (0x34, 0xBE), // DOT
    (0x35, 0xBF), // SLASH
    (0x36, 0xA1), // RIGHTSHIFT
    (0x37, 0x6A), // KPASTERISK
    (0x38, 0xA4), // LEFTALT
    (0x39, 0x20), // SPACE
    (0x3a, 0x14), // CAPSLOCK
    (0x3b, 0x70), // F1
    (0x3c, 0x71),
    (0x3d, 0x72),
    (0x3e, 0x73),
    (0x3f, 0x74),
    (0x40, 0x75),
    (0x41, 0x76),
    (0x42, 0x77),
    (0x43, 0x78),
    (0x44, 0x79), // F10
    (0x45, 0x90), // NUMLOCK
    (0x46, 0x91), // SCROLLLOCK
    (0x47, 0x67), // KP7
    (0x48, 0x68),
    (0x49, 0x69),
    (0x4a, 0x6D), // KPMINUS
    (0x4b, 0x64),
    (0x4c, 0x65),
    (0x4d, 0x66),
    (0x4e, 0x6B), // KPPLUS
    (0x4f, 0x61),
    (0x50, 0x62),
    (0x51, 0x63),
    (0x52, 0x60), // KP0
    (0x53, 0x6E), // KPDOT
    (0x56, 0xE2), // 102ND
    (0x57, 0x7A), // F11
    (0x58, 0x7B), // F12
    (0x60, 0x0D), // KPENTER
    (0x61, 0xA3), // RIGHTCTRL
    (0x62, 0x6F), // KPSLASH
    (0x63, 0x2C), // SYSRQ
    (0x64, 0xA5), // RIGHTALT
    (0x66, 0x24), // HOME
    (0x67, 0x26), // UP
    (0x68, 0x21), // PAGEUP
    (0x69, 0x25), // LEFT
    (0x6a, 0x27), // RIGHT
    (0x6b, 0x23), // END
    (0x6c, 0x28), // DOWN
    (0x6d, 0x22), // PAGEDOWN
    (0x6e, 0x2D), // INSERT
    (0x6f, 0x2E), // DELETE
    (0x71, 0xAD), // MUTE
    (0x72, 0xAE), // VOLUMEDOWN
    (0x73, 0xAF), // VOLUMEUP
    (0x77, 0x13), // PAUSE
    (0x7d, 0x5B), // LEFTMETA
    (0x7e, 0x5C), // RIGHTMETA
    (0x7f, 0x5D), // COMPOSE
];

fn key_vk(code: u16) -> Option<u8> {
    KEYS.iter().find(|&&(evdev, _)| evdev == code).map(|&(_, vk)| vk)
}

/// evdev mouse buttons to the layer's Mouse1..Mouse5 virtual keys.
const MOUSE_BUTTONS: &[(u16, u8)] = &[
    (BTN_LEFT, 0x01),
    (BTN_RIGHT, 0x02),
    (BTN_MIDDLE, 0x04),
    (BTN_SIDE, 0x05),
    (BTN_EXTRA, 0x06),
];

fn mouse_button(code: u16) -> Option<u8> {
    MOUSE_BUTTONS.iter().find(|&&(evdev, _)| evdev == code).map(|&(_, vk)| vk)
}

/// evdev gamepad buttons to the layer's pad bits (XInput's by position:
/// south is A, east B, west X, north Y).
const GAMEPAD_BUTTONS: &[(u16, u32)] = &[
    (BTN_SOUTH, A),
    (BTN_EAST, B),
    (BTN_WEST, X),
    (BTN_NORTH, Y),
    (BTN_TL, LEFT_SHOULDER),
    (BTN_TR, RIGHT_SHOULDER),
    (BTN_SELECT, VIEW),
    (BTN_START, MENU),
    (BTN_THUMBL, LEFT_STICK),
    (BTN_THUMBR, RIGHT_STICK),
    // Pads whose d-pad is buttons instead of a hat.
    (BTN_DPAD_UP, UP),
    (BTN_DPAD_DOWN, DOWN),
    (BTN_DPAD_LEFT, LEFT),
    (BTN_DPAD_RIGHT, RIGHT),
];

fn gamepad_button(code: u16) -> Option<u32> {
    GAMEPAD_BUTTONS.iter().find(|&&(evdev, _)| evdev == code).map(|&(_, bit)| bit)
}

/// The analog axes of a pad, as the layer names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    LeftX,
    LeftY,
    RightX,
    RightY,
    LeftTrigger,
    RightTrigger,
}

impl Axis {
    fn default_range(self) -> AbsRange {
        match self {
            Axis::LeftTrigger | Axis::RightTrigger => AbsRange { min: 0, max: 255 },
            _ => AbsRange { min: -32768, max: 32767 },
        }
    }
}

fn gamepad_axis(code: u16) -> Option<Axis> {
    Some(match code {
        ABS_X => Axis::LeftX,
        ABS_Y => Axis::LeftY,
        ABS_RX => Axis::RightX,
        ABS_RY => Axis::RightY,
        ABS_Z | ABS_BRAKE => Axis::LeftTrigger,
        ABS_RZ | ABS_GAS => Axis::RightTrigger,
        _ => return None,
    })
}

/// What a relative mouse event does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Relative {
    Motion(i32, i32),
    Wheel(i32),
    Ignore,
}

/// A notch of the wheel is 120, as `WM_MOUSEWHEEL`'s delta.
const WHEEL_NOTCH: i32 = 120;

fn relative(code: u16, value: i32) -> Relative {
    match code {
        REL_X => Relative::Motion(value, 0),
        REL_Y => Relative::Motion(0, value),
        REL_WHEEL | REL_HWHEEL => Relative::Wheel(value * WHEEL_NOTCH),
        _ => Relative::Ignore,
    }
}

/// A pad's state, decoded to the layer's XInput-shaped reading.
struct Pad {
    state: PadState,
    hat: (i32, i32),
    ranges: [Option<AbsRange>; ABS_COUNT],
}

impl Default for Pad {
    fn default() -> Pad {
        Pad { state: PadState::default(), hat: (0, 0), ranges: [None; ABS_COUNT] }
    }
}

impl Pad {
    fn set_range(&mut self, code: u16, range: AbsRange) {
        if let Some(slot) = self.ranges.get_mut(code as usize) {
            *slot = Some(range);
        }
    }

    fn range(&self, code: u16, axis: Axis) -> AbsRange {
        self.ranges
            .get(code as usize)
            .copied()
            .flatten()
            .unwrap_or_else(|| axis.default_range())
    }

    /// Applies one evdev event; true when the reading changed.
    fn event(&mut self, event: InputEvent) -> bool {
        let before = self.state;
        match event.kind {
            EV_KEY => {
                if let Some(bit) = gamepad_button(event.code) {
                    if event.value != 0 {
                        self.state.buttons |= bit;
                    } else {
                        self.state.buttons &= !bit;
                    }
                } else if event.code == BTN_TL2 {
                    self.state.left_trigger = if event.value != 0 { 1.0 } else { 0.0 };
                } else if event.code == BTN_TR2 {
                    self.state.right_trigger = if event.value != 0 { 1.0 } else { 0.0 };
                } else {
                    return false;
                }
            }
            EV_ABS if event.code == ABS_HAT0X || event.code == ABS_HAT0Y => {
                if event.code == ABS_HAT0X {
                    self.hat.0 = event.value;
                } else {
                    self.hat.1 = event.value;
                }
                self.state.buttons &= !(UP | DOWN | LEFT | RIGHT);
                if self.hat.0 < 0 {
                    self.state.buttons |= LEFT;
                } else if self.hat.0 > 0 {
                    self.state.buttons |= RIGHT;
                }
                if self.hat.1 < 0 {
                    self.state.buttons |= UP;
                } else if self.hat.1 > 0 {
                    self.state.buttons |= DOWN;
                }
            }
            EV_ABS => {
                let Some(axis) = gamepad_axis(event.code) else {
                    return false;
                };
                let range = self.range(event.code, axis);
                match axis {
                    Axis::LeftTrigger => self.state.left_trigger = range.trigger(event.value),
                    Axis::RightTrigger => self.state.right_trigger = range.trigger(event.value),
                    // evdev's Y is positive down; the layer's is positive up.
                    Axis::LeftX => self.state.left_x = range.stick(event.value),
                    Axis::LeftY => self.state.left_y = -range.stick(event.value),
                    Axis::RightX => self.state.right_x = range.stick(event.value),
                    Axis::RightY => self.state.right_y = -range.stick(event.value),
                }
            }
            _ => return false,
        }
        self.state != before
    }

    /// What is down, in the layout [`Packets::read`] logs: XInput's button
    /// bits, the triggers past half way above them.
    fn down(&self) -> u32 {
        u32::from(host::xinput_buttons(self.state.buttons))
            | (u32::from(self.state.left_trigger >= 0.5) << 16)
            | (u32::from(self.state.right_trigger >= 0.5) << 17)
    }
}

/// The keyboard's held keys: a count per evdev code (two keyboards can hold
/// the same key), with the order they went down in.
struct Keyboard {
    counts: [u16; KEY_COUNT],
    order: Vec<u16>,
}

impl Default for Keyboard {
    fn default() -> Keyboard {
        Keyboard { counts: [0; KEY_COUNT], order: Vec::new() }
    }
}

impl Keyboard {
    fn device_key(&mut self, held: &mut std::collections::BTreeSet<u16>, code: u16, pressed: bool) -> bool {
        let changed = if pressed { held.insert(code) } else { held.remove(&code) };
        if changed {
            self.press(code, pressed);
        }
        changed
    }

    fn release_device(&mut self, held: std::collections::BTreeSet<u16>) {
        for code in held {
            self.press(code, false);
        }
    }

    fn press(&mut self, code: u16, pressed: bool) {
        let Some(count) = self.counts.get_mut(code as usize) else {
            return;
        };
        if pressed {
            if *count == 0 {
                self.order.push(code);
            }
            *count = count.saturating_add(1);
        } else if *count > 0 {
            *count -= 1;
            if *count == 0 {
                self.order.retain(|&held| held != code);
            }
        }
    }

    /// The held keys, in the order they went down, as the layer reads them.
    fn keys(&self) -> Vec<KeyState> {
        self.order
            .iter()
            .filter_map(|&code| {
                let virtual_key = key_vk(code)?;
                Some(KeyState {
                    // X11's keycode is evdev's plus 8: the hardware code the
                    // title expects in a scan code.
                    scan_code: u32::from(code) + 8,
                    virtual_key,
                    ..Default::default()
                })
            })
            .collect()
    }
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A slot's pad as the poll thread reads it.
#[derive(Clone, Copy, Default)]
struct PadSnapshot {
    /// The changes of the slot's state the thread has seen (stands in for
    /// XInput's packet number).
    changes: u32,
    /// What is down, in [`Packets`]' layout.
    down: u32,
    state: PadState,
}

/// Between the device thread and the source.
struct Shared {
    state: Mutex<State>,
    /// The motor speeds the title asked for last per slot (low, high) that
    /// the device thread has not sent yet.
    rumble: Mutex<[Option<(u16, u16)>; PADS]>,
}

#[derive(Default)]
struct State {
    keys: Vec<KeyState>,
    pads: [Option<PadSnapshot>; PADS],
}

impl Default for Shared {
    fn default() -> Shared {
        Shared { state: Mutex::new(State::default()), rumble: Mutex::new([None; PADS]) }
    }
}

/// The source: evdev's keyboard, mouse and pads.
pub(super) struct Linux {
    shared: Arc<Shared>,
    packets: Packets,
}

impl Source for Linux {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            // Nothing else on Linux drives the layer's capture.
            mouse::sync_capture();
        }
        let snapshot = lock(&self.shared.state).pads[slot];
        match snapshot {
            Some(pad) => {
                self.packets.read(slot, pad.changes, pad.down, &pad.state);
                Some(pad.state)
            }
            None => {
                self.packets.gone(slot);
                None
            }
        }
    }

    fn keys(&mut self) -> Vec<KeyState> {
        if !host::focused() {
            return Vec::new();
        }
        lock(&self.shared.state).keys.clone()
    }

    fn rumbler(&self) -> Rumbler {
        let shared = self.shared.clone();
        Box::new(move |slot, low, high| lock(&shared.rumble)[slot] = Some((low, high)))
    }
}

/// Opens the Linux input devices behind a [`Source`], or none when they
/// cannot be read (the existing stubs stay).
pub(super) fn start() -> Option<Box<dyn Source>> {
    let paths = list_devices();
    if paths.is_empty() {
        if !Path::new(INPUT_DIR).is_dir() {
            tracing::debug!("linux input: no /dev/input; the input stubs stay");
            return None;
        }
        // Nothing plugged in: the scanner waits for hot-plug.
    } else if !paths.iter().any(|path| accessible(path)) {
        tracing::warn!(
            "linux input: no /dev/input device is readable, the input stubs stay (add the user to the `input` group or install a udev rule)"
        );
        return None;
    }
    let shared = Arc::new(Shared::default());
    let scanner = shared.clone();
    std::thread::spawn(move || {
        larp_tracy::thread_name("gameinput: evdev");
        Thread::default().run(scanner);
    });
    Some(Box::new(Linux { shared, packets: Packets::default() }))
}

/// Whether a gamepad is on `/dev/input` right now (asked once at start for
/// the prompt style, like XInput).
pub(super) fn pad_present() -> bool {
    list_devices().iter().any(|path| {
        OpenOptions::new()
            .read(true)
            .open(path)
            .ok()
            .and_then(|file| probe(file.as_raw_fd()))
            .is_some_and(|caps| caps.gamepad)
    })
}

fn accessible(path: &Path) -> bool {
    OpenOptions::new().read(true).open(path).is_ok()
}

fn list_devices() -> Vec<PathBuf> {
    list_devices_in(Path::new(INPUT_DIR))
}

/// The `event*` nodes in `dir`, sorted; empty when it does not exist.
fn list_devices_in(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("event"))
        })
        .collect();
    paths.sort();
    paths
}

fn open_file(path: &Path) -> Option<(File, bool)> {
    let mut options = OpenOptions::new();
    options.read(true).custom_flags(O_NONBLOCK);
    // Rumble needs to write to the device; pads that refuse write access are
    // still read.
    if let Ok(file) = options.write(true).open(path) {
        return Some((file, true));
    }
    options.write(false).open(path).ok().map(|file| (file, false))
}

/// One open device.
struct Device {
    file: File,
    path: PathBuf,
    name: String,
    caps: Caps,
    writable: bool,
    gone: bool,
    slot: Option<usize>,
    pad: Pad,
    held_keys: std::collections::BTreeSet<u16>,
    /// Ranges of a tablet's absolute axes.
    abs: [Option<AbsRange>; ABS_COUNT],
    /// The tablet's last position (both axes known).
    tablet_at: Option<(i32, i32)>,
    /// The force-feedback effect uploaded for rumble, if any.
    ff: Option<i16>,
    ff_refused: bool,
}

impl Device {
    fn open(path: &Path) -> Option<Device> {
        let (file, writable) = open_file(path)?;
        let fd = file.as_raw_fd();
        let caps = probe(fd)?;
        if !caps.any() {
            return None;
        }
        let mut device = Device {
            file,
            path: path.to_path_buf(),
            name: device_name(fd),
            caps,
            writable,
            gone: false,
            slot: None,
            pad: Pad::default(),
            held_keys: Default::default(),
            abs: [None; ABS_COUNT],
            tablet_at: None,
            ff: None,
            ff_refused: false,
        };
        for code in [ABS_X, ABS_Y, ABS_RX, ABS_RY, ABS_Z, ABS_RZ, ABS_GAS, ABS_BRAKE, ABS_HAT0X, ABS_HAT0Y] {
            if let Some(range) = AbsRange::read(fd, code) {
                device.pad.set_range(code, range);
                device.abs[code as usize] = Some(range);
            }
        }
        tracing::info!(
            path = %device.path.display(),
            name = %device.name,
            caps = ?device.caps,
            "linux input: opened"
        );
        Some(device)
    }

    /// Absolute pointer (tablet): the motion is the difference between
    /// positions, fed through the same capture lock as a mouse's.
    fn tablet(&mut self, event: InputEvent) {
        if event.code != ABS_X && event.code != ABS_Y {
            return;
        }
        let (last_x, last_y) = self.tablet_at.unwrap_or((event.value, event.value));
        let (x, y) = if event.code == ABS_X {
            (event.value, last_y)
        } else {
            (last_x, event.value)
        };
        if self.tablet_at.is_some() {
            mouse::evdev_motion(x - last_x, y - last_y);
        }
        self.tablet_at = Some((x, y));
    }
}

/// The thread that owns the devices.
#[derive(Default)]
struct Thread {
    devices: Vec<Device>,
    keyboard: Keyboard,
    /// Per slot, the changes of its state seen (it only rises).
    changes: [u32; PADS],
    /// A permission failure was logged.
    warned_access: bool,
}

impl Thread {
    fn run(mut self, shared: Arc<Shared>) {
        let mut last_scan = Instant::now().checked_sub(SCAN).unwrap_or_else(Instant::now);
        loop {
            if last_scan.elapsed() >= SCAN {
                self.scan(&shared);
                last_scan = Instant::now();
            }
            self.wait(&shared, last_scan + SCAN);
            self.rumble(&shared);
        }
    }

    /// Waits for events (or the next scan), then reads the devices ready.
    fn wait(&mut self, shared: &Shared, deadline: Instant) {
        let mut fds: Vec<sys::PollFd> = self
            .devices
            .iter()
            .map(|device| sys::PollFd { fd: device.file.as_raw_fd(), events: sys::POLLIN, revents: 0 })
            .collect();
        let timeout = deadline
            .saturating_duration_since(Instant::now())
            .as_millis()
            .min(250) as c_int;
        // SAFETY: an array of `fds.len()` poll entries, valid for the call;
        // with none, poll only sleeps.
        let ready = unsafe { sys::poll(fds.as_mut_ptr(), fds.len() as c_ulong, timeout) };
        if ready <= 0 {
            return;
        }
        let mut gone = Vec::new();
        for (index, fd) in fds.iter().enumerate() {
            if fd.revents == 0 {
                continue;
            }
            if !self.read(index, shared) {
                gone.push(index);
            }
        }
        for index in gone.into_iter().rev() {
            self.remove(index, shared);
        }
    }

    /// Reads and decodes one device's events; false when it went away.
    fn read(&mut self, index: usize, shared: &Shared) -> bool {
        let mut buffer = [0u8; EVENT_SIZE * 64];
        let mut keys_changed = false;
        let mut pad_changed = false;
        {
            let keyboard = &mut self.keyboard;
            let device = &mut self.devices[index];
            loop {
                match device.file.read(&mut buffer) {
                    Ok(0) => return false,
                    Ok(n) => {
                        for event in parse_events(&buffer[..n]) {
                            match event.kind {
                                EV_KEY => {
                                    let Some(pressed) = edge(event.value) else {
                                        continue; // auto-repeat
                                    };
                                    if let Some(vk) = mouse_button(event.code) {
                                        mouse::evdev_button(vk, pressed);
                                    } else if device.caps.gamepad
                                        && (gamepad_button(event.code).is_some()
                                            || event.code == BTN_TL2
                                            || event.code == BTN_TR2)
                                    {
                                        pad_changed |= device.pad.event(event);
                                    } else if device.caps.keyboard {
                                        keys_changed |= keyboard.device_key(&mut device.held_keys, event.code, pressed);
                                    }
                                }
                                EV_REL if device.caps.mouse => {
                                    match relative(event.code, event.value) {
                                        Relative::Motion(dx, dy) => mouse::evdev_motion(dx, dy),
                                        Relative::Wheel(delta) => mouse::evdev_wheel(delta),
                                        Relative::Ignore => {}
                                    }
                                }
                                EV_ABS if device.caps.gamepad => {
                                    pad_changed |= device.pad.event(event);
                                }
                                EV_ABS if device.caps.tablet => device.tablet(event),
                                _ => {}
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            }
        }
        if keys_changed {
            lock(&shared.state).keys = self.keyboard.keys();
        }
        if pad_changed {
            if let Some(slot) = self.devices[index].slot {
                self.changes[slot] = self.changes[slot].wrapping_add(1);
                let pad = &self.devices[index].pad;
                lock(&shared.state).pads[slot] = Some(PadSnapshot {
                    changes: self.changes[slot],
                    down: pad.down(),
                    state: pad.state,
                });
            }
        }
        true
    }

    fn remove(&mut self, index: usize, shared: &Shared) {
        let device = self.devices.remove(index);
        let mut state = lock(&shared.state);
        self.keyboard.release_device(device.held_keys);
        state.keys = self.keyboard.keys();
        if let Some(slot) = device.slot {
            state.pads[slot] = None;
        }
        drop(state);
        tracing::info!(path = %device.path.display(), "linux input: closed");
    }

    /// Reconciles the open devices with `/dev/input`: opens those that came,
    /// closes those that went (or failed), and hands pads their slots.
    fn scan(&mut self, shared: &Shared) {
        let paths = list_devices();
        let mut index = 0;
        while index < self.devices.len() {
            if self.devices[index].gone || !paths.contains(&self.devices[index].path) {
                self.remove(index, shared);
            } else {
                index += 1;
            }
        }
        for path in &paths {
            if self.devices.iter().any(|device| &device.path == path) {
                continue;
            }
            match Device::open(path) {
                Some(device) => self.devices.push(device),
                None if !self.warned_access => {
                    self.warned_access = true;
                    tracing::warn!(
                        path = %path.display(),
                        "linux input: cannot open this device (permissions: add the user to the `input` group or install a udev rule)"
                    );
                }
                None => {}
            }
        }
        self.assign(shared);
    }

    /// Gives each gamepad the lowest free slot, keeping slots stable while a
    /// pad stays, and publishes their first states.
    fn assign(&mut self, shared: &Shared) {
        let mut used = [false; PADS];
        for device in self.devices.iter_mut().filter(|device| device.caps.gamepad) {
            match device.slot {
                Some(slot) if !used[slot] => used[slot] = true,
                _ => device.slot = None,
            }
        }
        let mut state = lock(&shared.state);
        for device in self.devices.iter_mut().filter(|device| device.caps.gamepad) {
            if device.slot.is_some() {
                continue;
            }
            let Some(slot) = (0..PADS).find(|&slot| !used[slot]) else {
                break;
            };
            used[slot] = true;
            device.slot = Some(slot);
            state.pads[slot] = Some(PadSnapshot {
                changes: self.changes[slot],
                down: device.pad.down(),
                state: device.pad.state,
            });
            tracing::info!(slot, path = %device.path.display(), "linux input: pad in slot");
        }
        for slot in 0..PADS {
            if !self.devices.iter().any(|device| device.slot == Some(slot)) {
                state.pads[slot] = None;
            }
        }
    }

    /// Sends the motor speeds the title asked for through evdev's
    /// force-feedback interface, where the pad has one.
    fn rumble(&mut self, shared: &Shared) {
        let asked = std::mem::replace(&mut *lock(&shared.rumble), [None; PADS]);
        for (slot, speeds) in asked.into_iter().enumerate() {
            let Some((low, high)) = speeds else {
                continue;
            };
            let Some(device) = self.devices.iter_mut().find(|device| device.slot == Some(slot)) else {
                continue;
            };
            device.set_rumble(low, high);
        }
    }
}

/// `struct ff_effect` for a rumble (64-bit layout; the union is padded to 8).
#[repr(C)]
#[derive(Clone, Copy)]
struct FfEffect {
    kind: u16,
    id: i16,
    direction: u16,
    button: u16,
    interval: u16,
    length: u16,
    delay: u16,
    _pad: u16,
    strong: u16,
    weak: u16,
    _rest: [u8; 28],
}

const FF_RUMBLE: u16 = 0x50;
const _: () = assert!(size_of::<FfEffect>() == 48);

impl FfEffect {
    fn rumble(strong: u16, weak: u16) -> FfEffect {
        FfEffect {
            kind: FF_RUMBLE,
            id: -1, // the kernel assigns one
            direction: 0,
            button: 0,
            interval: 0,
            length: 0, // plays until stopped
            delay: 0,
            _pad: 0,
            strong,
            weak,
            _rest: [0; 28],
        }
    }
}

impl Device {
    fn set_rumble(&mut self, low: u16, high: u16) {
        if !self.writable || !self.caps.force_feedback {
            return;
        }
        let fd = self.file.as_raw_fd();
        if let Some(id) = self.ff.take() {
            let _ = self.play(id, 0);
            // SAFETY: the effect id this device uploaded.
            unsafe { sys::ioctl(fd, eviocrmff(), i32::from(id)) };
        }
        if low == 0 && high == 0 {
            return;
        }
        // Low frequency is the left (strong) motor, high the right (weak).
        let mut effect = FfEffect::rumble(low, high);
        // SAFETY: a ff_effect for the kernel to read (and write its id into).
        if unsafe { sys::ioctl(fd, eviocsff(), &mut effect) } < 0 {
            if !self.ff_refused {
                self.ff_refused = true;
                tracing::warn!(
                    path = %self.path.display(),
                    error = %std::io::Error::last_os_error(),
                    "linux input: the pad refused a rumble effect, it stays still"
                );
            }
            return;
        }
        self.ff = Some(effect.id);
        let _ = self.play(effect.id, 1);
    }

    fn play(&mut self, id: i16, value: i32) -> std::io::Result<()> {
        let event = InputEvent { kind: EV_FF, code: id as u16, value, ..Default::default() };
        self.file.write_all(&event.bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn press(code: u16, value: i32) -> InputEvent {
        InputEvent { kind: EV_KEY, code, value, ..Default::default() }
    }

    fn abs(code: u16, value: i32) -> InputEvent {
        InputEvent { kind: EV_ABS, code, value, ..Default::default() }
    }

    #[test]
    fn every_key_event_has_a_virtual_key_and_no_code_repeats() {
        let mut seen = HashSet::new();
        for &(code, vk) in KEYS {
            assert_ne!(vk, 0, "evdev code {code:#x} has no VK");
            assert!(seen.insert(code), "evdev code {code:#x} is mapped twice");
        }
        // Every duplicate VK destination is the keypad's Enter sharing Enter.
        let mut destinations = HashSet::new();
        for &(_, vk) in KEYS {
            if !destinations.insert(vk) {
                assert_eq!(vk, 0x0D, "VK {vk:#x} is a destination more than once");
            }
        }
    }

    #[test]
    fn keyboard_positions_follow_qwerty_not_characters() {
        for (code, vk) in [
            (0x11, b'W'),
            (0x1e, b'A'),
            (0x1f, b'S'),
            (0x20, b'D'),
            (0x67, 0x26), // UP
            (0x69, 0x25), // LEFT
            (0x6c, 0x28), // DOWN
            (0x6a, 0x27), // RIGHT
            (0x01, 0x1B), // ESC
            (0x39, 0x20), // SPACE
            (0x1d, 0xA2), // LEFTCTRL
            (0x2a, 0xA0), // LEFTSHIFT
            (0x1c, 0x0D), // ENTER
            (0x44, 0x79), // F10
            (0x66, 0x24), // HOME
            (0x52, 0x60), // KP0
            (0x7d, 0x5B), // LEFTMETA
        ] {
            assert_eq!(key_vk(code), Some(vk), "evdev code {code:#x}");
        }
        // Media keys with no Win32 vocabulary stay unmapped.
        assert_eq!(key_vk(0x10f), None);
    }

    #[test]
    fn every_gamepad_button_has_a_pad_bit_and_no_code_repeats() {
        let known = A | B | X | Y | UP | DOWN | LEFT | RIGHT | LEFT_SHOULDER | RIGHT_SHOULDER
            | LEFT_STICK | RIGHT_STICK | MENU | VIEW;
        let mut seen = HashSet::new();
        for &(code, bit) in GAMEPAD_BUTTONS {
            assert_ne!(bit & known, 0, "evdev code {code:#x} has no pad bit");
            assert!(seen.insert(code), "evdev code {code:#x} is mapped twice");
        }
        let mut bits = HashSet::new();
        for &(_, bit) in GAMEPAD_BUTTONS {
            assert!(bits.insert(bit), "pad bit {bit:#x} is a destination more than once");
        }
    }

    #[test]
    fn mouse_buttons_are_mouse1_to_mouse5() {
        assert_eq!(mouse_button(BTN_LEFT), Some(0x01));
        assert_eq!(mouse_button(BTN_RIGHT), Some(0x02));
        assert_eq!(mouse_button(BTN_MIDDLE), Some(0x04));
        assert_eq!(mouse_button(BTN_SIDE), Some(0x05));
        assert_eq!(mouse_button(BTN_EXTRA), Some(0x06));
        assert_eq!(mouse_button(BTN_SOUTH), None);
    }

    #[test]
    fn absolute_axes_normalize_to_sticks_and_triggers() {
        let range = AbsRange { min: -32768, max: 32767 };
        assert!((range.stick(-32768) + 1.0).abs() < 1e-6);
        assert!(range.stick(0).abs() < 0.001);
        assert!((range.stick(32767) - 1.0).abs() < 1e-6);
        let trigger = AbsRange { min: 0, max: 255 };
        assert_eq!(trigger.trigger(0), 0.0);
        assert_eq!(trigger.trigger(255), 1.0);
        assert_eq!(trigger.trigger(300), 1.0);
        assert_eq!(trigger.trigger(-5), 0.0);
    }

    #[test]
    fn a_pad_decodes_buttons_axes_and_the_hat() {
        let mut pad = Pad::default();
        pad.set_range(ABS_X, AbsRange { min: -32768, max: 32767 });
        pad.set_range(ABS_Y, AbsRange { min: -32768, max: 32767 });
        pad.set_range(ABS_Z, AbsRange { min: 0, max: 255 });
        assert!(pad.event(press(BTN_SOUTH, 1)));
        assert_eq!(pad.state.buttons, A);
        assert!(pad.event(press(BTN_WEST, 1)));
        assert_eq!(pad.state.buttons, A | X);
        assert!(pad.event(press(BTN_SOUTH, 0)));
        assert_eq!(pad.state.buttons, X);
        // Sticks -1..1, up positive; triggers 0..1.
        pad.event(abs(ABS_X, 32767));
        pad.event(abs(ABS_Y, 32767));
        pad.event(abs(ABS_Z, 255));
        assert!((pad.state.left_x - 1.0).abs() < 1e-3);
        assert!((pad.state.left_y + 1.0).abs() < 1e-3);
        assert!((pad.state.left_trigger - 1.0).abs() < 1e-3);
        // The hat presses and releases the d-pad bits.
        pad.event(abs(ABS_HAT0X, 1));
        assert_ne!(pad.state.buttons & RIGHT, 0);
        pad.event(abs(ABS_HAT0X, 0));
        assert_eq!(pad.state.buttons & RIGHT, 0);
        pad.event(abs(ABS_HAT0Y, -1));
        assert_ne!(pad.state.buttons & UP, 0);
        pad.event(abs(ABS_HAT0Y, 0));
        assert_eq!(pad.state.buttons & UP, 0);
        // A digital trigger button fills the trigger too.
        pad.event(press(BTN_TL2, 1));
        assert_eq!(pad.state.left_trigger, 1.0);
        pad.event(press(BTN_TL2, 0));
        assert_eq!(pad.state.left_trigger, 0.0);
        // XInput's bit for A appears in the edge-line layout.
        pad.event(press(BTN_SOUTH, 1));
        assert_eq!(pad.down() & 0x1000, 0x1000);
    }

    #[test]
    fn relative_mouse_events_split_motion_and_wheel_notches() {
        assert_eq!(relative(REL_X, 5), Relative::Motion(5, 0));
        assert_eq!(relative(REL_Y, -3), Relative::Motion(0, -3));
        assert_eq!(relative(REL_WHEEL, 1), Relative::Wheel(120));
        assert_eq!(relative(REL_HWHEEL, -2), Relative::Wheel(-240));
        assert_eq!(relative(0x0b, 120), Relative::Ignore); // hi-res duplicates
    }

    #[test]
    fn auto_repeat_is_not_a_press_or_release() {
        assert_eq!(edge(0), Some(false));
        assert_eq!(edge(1), Some(true));
        assert_eq!(edge(2), None);
    }

    #[test]
    fn a_pipe_of_synthesized_events_decodes_through_the_keyboard() {
        let (mut reader, mut writer) = std::io::pipe().unwrap();
        let events = [
            press(0x11, 1), // W down
            press(0x11, 2), // auto-repeat: ignored
            press(0x11, 0), // W up
            press(0x67, 1), // UP down (still held at the end)
        ];
        for event in events {
            writer.write_all(&event.bytes()).unwrap();
        }
        drop(writer);
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();

        let mut keyboard = Keyboard::default();
        let mut states = Vec::new();
        for event in parse_events(&bytes) {
            if event.kind != EV_KEY {
                continue;
            }
            if let Some(pressed) = edge(event.value) {
                keyboard.press(event.code, pressed);
                states.push(keyboard.keys().iter().map(|key| key.virtual_key).collect::<Vec<_>>());
            }
        }
        assert_eq!(states, [vec![b'W'], vec![], vec![0x26]]);
        let held = keyboard.keys();
        assert_eq!(held.len(), 1);
        assert_eq!(held[0].virtual_key, 0x26);
        assert_eq!(held[0].scan_code, 0x67 + 8);
    }

    #[test]
    fn unplugging_a_keyboard_only_releases_its_keys() {
        let mut keyboard = Keyboard::default();
        let mut first = Default::default();
        let mut second = Default::default();
        keyboard.device_key(&mut first, 17, true);
        keyboard.device_key(&mut first, 18, true);
        keyboard.device_key(&mut second, 17, true);
        keyboard.release_device(first);
        assert_eq!(keyboard.order, [17]);
        keyboard.release_device(second);
        assert!(keyboard.keys().is_empty());
    }

    #[test]
    fn two_devices_holding_one_key_keep_it_until_both_release() {
        let mut keyboard = Keyboard::default();
        keyboard.press(0x11, true);
        keyboard.press(0x11, true);
        keyboard.press(0x11, false);
        assert_eq!(keyboard.keys().len(), 1);
        keyboard.press(0x11, false);
        assert!(keyboard.keys().is_empty());
    }

    #[test]
    fn scanning_a_missing_directory_finds_nothing() {
        assert!(list_devices_in(Path::new("/nonexistent/larp/dev/input")).is_empty());
    }

    #[test]
    fn scanning_an_empty_directory_finds_nothing() {
        let dir = std::env::temp_dir().join(format!("larp-evdev-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(list_devices_in(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn input_events_round_trip_through_their_bytes() {
        let event = InputEvent { seconds: 7, micros: 11, kind: EV_KEY, code: 0x11, value: 1 };
        let bytes = event.bytes();
        assert_eq!(bytes.len(), EVENT_SIZE);
        let decoded: Vec<InputEvent> = parse_events(&bytes).collect();
        assert_eq!(decoded, [event]);
    }
}
