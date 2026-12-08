//! The platform-neutral event vocabulary.
//!
//! The X11 backend (and a future Wayland one) translates its native events
//! into these; the app never sees an `XEvent` or a Wayland message.

/// A simple window event.
///
/// Coordinates are in client-area pixels with the origin at the top-left,
/// the convention every backend is normalized to. Key and button codes are
/// the platform's raw codes for now (X11 keycodes and button numbers); a
/// later input layer maps them to keysyms and gamepad-style names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Event {
    /// A key went down (`pressed`) or came up.
    Key { keycode: u32, pressed: bool },
    /// The pointer moved inside the window.
    MouseMove { x: i32, y: i32 },
    /// A mouse button went down (`pressed`) or came up.
    Button { button: u32, pressed: bool },
    /// The client area changed size.
    Resized { width: u32, height: u32 },
    /// The window manager (or the user) asked for the window to close, or
    /// the window was destroyed behind our back.
    CloseRequested,
    /// The window needs drawing again (first map, uncovered area).
    Expose,
}
