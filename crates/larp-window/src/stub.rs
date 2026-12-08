//! Placeholder for platforms without a window backend.
//!
//! The type is uninhabited: [`Window::new`] always fails, and every other
//! method is unreachable, so callers can keep writing platform-neutral code
//! that compiles (and gets a clear error at run time) on Windows et al.

use std::convert::Infallible;

use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

use crate::Event;

/// A window on a platform this crate does not implement yet.
pub struct Window {
    _never: Infallible,
}

impl Window {
    /// Always fails: there is no backend for this platform yet.
    pub fn new(_title: &str, _width: u32, _height: u32) -> anyhow::Result<Self> {
        anyhow::bail!(
            "larp-window has no backend for this platform yet (X11 is Linux-only for now)"
        )
    }

    /// Unreachable: no `Window` can exist on this platform.
    pub fn raw_handles(&self) -> (RawWindowHandle, RawDisplayHandle) {
        match self._never {}
    }

    /// Unreachable: no `Window` can exist on this platform.
    pub fn size(&self) -> (u32, u32) {
        match self._never {}
    }

    /// Unreachable: no `Window` can exist on this platform.
    pub fn poll(&mut self) -> impl Iterator<Item = Event> + '_ {
        // The never type does not coerce to an opaque iterator, so say it
        // explicitly. Unreachable all the same.
        std::iter::empty()
    }

    /// Unreachable: no `Window` can exist on this platform.
    pub fn wait(&mut self) -> Option<Event> {
        match self._never {}
    }

    /// Unreachable: no `Window` can exist on this platform.
    pub fn set_title(&mut self, _title: &str) {
        match self._never {}
    }

    /// Nothing to close: no `Window` can exist on this platform.
    pub fn close(&mut self) {}

    /// Always true: no `Window` can exist on this platform.
    pub fn is_closed(&self) -> bool {
        true
    }
}
