//! The X11 backend: one window on one `Display` connection.
//!
//! Everything here is synchronous and single-threaded: the window owns its
//! display, and `XNextEvent` is only ever called from the thread that owns
//! the [`Window`]. The event queue is drained non-blockingly with
//! `XPending`/`XNextEvent`, or blocked in for [`Window::wait`].

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr::{self, NonNull};

use anyhow::{Result, anyhow, bail};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle, XlibDisplayHandle, XlibWindowHandle};
use x11_dl::xlib::{self, Xlib};

use crate::Event;

/// An X11 window and its display connection.
///
/// The window is created and mapped by [`Window::new`]. Dropping it destroys
/// the window and closes the display, so any Vulkan surface made from
/// [`Window::raw_handles`] must be dropped first.
pub struct Window {
    xlib: Xlib,
    /// The `Display` connection, or null once [`Window::close`] ran.
    display: *mut xlib::Display,
    screen: i32,
    /// The X window id, or 0 once it was destroyed.
    window: xlib::Window,
    wm_protocols: xlib::Atom,
    wm_delete_window: xlib::Atom,
    /// Last client size seen in a `ConfigureNotify`.
    size: (u32, u32),
    pending: VecDeque<Event>,
}

impl Window {
    /// Opens `$DISPLAY` and creates, maps and listens on a window.
    ///
    /// Fails when there is no X server (no `DISPLAY`, or it is unreachable).
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
        let xlib = Xlib::open().map_err(|error| anyhow!("loading libX11: {error}"))?;
        let width = width.max(1);
        let height = height.max(1);

        // SAFETY: libX11 is loaded, and every pointer below is either the
        // display the calls returned or owned data that outlives the call.
        unsafe {
            let display = (xlib.XOpenDisplay)(ptr::null());
            if display.is_null() {
                bail!(
                    "cannot open an X display (DISPLAY={:?})",
                    std::env::var("DISPLAY").unwrap_or_default()
                );
            }
            let screen = (xlib.XDefaultScreen)(display);
            let root = (xlib.XRootWindow)(display, screen);
            let black = (xlib.XBlackPixel)(display, screen);
            let window =
                (xlib.XCreateSimpleWindow)(display, root, 0, 0, width, height, 0, black, black);
            if window == 0 {
                (xlib.XCloseDisplay)(display);
                bail!("XCreateSimpleWindow returned no window");
            }

            let wm_protocols = (xlib.XInternAtom)(display, c"WM_PROTOCOLS".as_ptr(), 0);
            let wm_delete_window = (xlib.XInternAtom)(display, c"WM_DELETE_WINDOW".as_ptr(), 0);
            let mut protocols = [wm_delete_window];
            (xlib.XSetWMProtocols)(
                display,
                window,
                protocols.as_mut_ptr(),
                protocols.len() as _,
            );

            let title = CString::new(title.replace('\0', "")).unwrap_or_default();
            (xlib.XStoreName)(display, window, title.as_ptr());

            let mask = xlib::KeyPressMask
                | xlib::KeyReleaseMask
                | xlib::ButtonPressMask
                | xlib::ButtonReleaseMask
                | xlib::PointerMotionMask
                | xlib::ButtonMotionMask
                | xlib::ExposureMask
                | xlib::StructureNotifyMask;
            (xlib.XSelectInput)(display, window, mask);

            (xlib.XMapWindow)(display, window);
            (xlib.XFlush)(display);

            Ok(Self {
                xlib,
                display,
                screen,
                window,
                wm_protocols,
                wm_delete_window,
                size: (width, height),
                pending: VecDeque::new(),
            })
        }
    }

    /// The handles a graphics API needs: the Xlib window and display.
    ///
    /// The handles are only valid while the window is open (not after
    /// [`Window::close`]).
    pub fn raw_handles(&self) -> (RawWindowHandle, RawDisplayHandle) {
        let window = XlibWindowHandle::new(self.window);
        let display =
            XlibDisplayHandle::new(NonNull::new(self.display.cast::<c_void>()), self.screen);
        (
            RawWindowHandle::Xlib(window),
            RawDisplayHandle::Xlib(display),
        )
    }

    /// The current client-area size, from the last `ConfigureNotify`.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Drains the events that are already waiting, without blocking.
    pub fn poll(&mut self) -> impl Iterator<Item = Event> + '_ {
        if !self.display.is_null() {
            self.pump_pending();
        }
        self.pending.drain(..)
    }

    /// Blocks until one event arrives, or returns `None` once the window is
    /// closed.
    pub fn wait(&mut self) -> Option<Event> {
        if let Some(event) = self.pending.pop_front() {
            return Some(event);
        }
        while !self.is_closed() {
            let event = self.next_event();
            self.translate(event);
            if let Some(event) = self.pending.pop_front() {
                return Some(event);
            }
        }
        None
    }

    /// Sets the window title.
    pub fn set_title(&mut self, title: &str) {
        if self.display.is_null() || self.window == 0 {
            return;
        }
        let title = CString::new(title.replace('\0', "")).unwrap_or_default();
        // SAFETY: the display and window are alive, and the string outlives
        // the call.
        unsafe {
            (self.xlib.XStoreName)(self.display, self.window, title.as_ptr());
            (self.xlib.XFlush)(self.display);
        }
    }

    /// Destroys the window and closes the display. Idempotent.
    pub fn close(&mut self) {
        if self.display.is_null() {
            return;
        }
        // SAFETY: the display is open and the window (when nonzero) belongs
        // to it. The fields are cleared so nothing is used twice.
        unsafe {
            if self.window != 0 {
                (self.xlib.XDestroyWindow)(self.display, self.window);
                self.window = 0;
            }
            (self.xlib.XCloseDisplay)(self.display);
            self.display = ptr::null_mut();
        }
    }

    /// Whether the window was closed or destroyed.
    pub fn is_closed(&self) -> bool {
        self.display.is_null() || self.window == 0
    }

    /// Reads every queued X event into [`Self::pending`].
    fn pump_pending(&mut self) {
        // SAFETY: the display is alive and owned by this window.
        while unsafe { (self.xlib.XPending)(self.display) } > 0 {
            let event = self.next_event();
            self.translate(event);
        }
    }

    /// Blocks for the next X event. Only call with an open display.
    fn next_event(&self) -> xlib::XEvent {
        // SAFETY: the display is alive; XNextEvent fills the event it is
        // given, which is then fully initialized.
        unsafe {
            let mut event = std::mem::MaybeUninit::<xlib::XEvent>::zeroed();
            (self.xlib.XNextEvent)(self.display, event.as_mut_ptr());
            event.assume_init()
        }
    }

    /// Turns one X event into zero or one [`Event`] (and updates the size).
    fn translate(&mut self, event: xlib::XEvent) {
        let event_type = event.get_type();
        match event_type {
            xlib::KeyPress | xlib::KeyRelease => {
                // SAFETY: KeyPress/KeyRelease carry an XKeyEvent.
                let key = unsafe { event.key };
                if key.window == self.window {
                    self.pending.push_back(Event::Key {
                        keycode: key.keycode as u32,
                        pressed: event_type == xlib::KeyPress,
                    });
                }
            }
            xlib::ButtonPress | xlib::ButtonRelease => {
                // SAFETY: ButtonPress/ButtonRelease carry an XButtonEvent.
                let button = unsafe { event.button };
                if button.window == self.window {
                    self.pending.push_back(Event::Button {
                        button: button.button as u32,
                        pressed: event_type == xlib::ButtonPress,
                    });
                }
            }
            xlib::MotionNotify => {
                // SAFETY: MotionNotify carries an XMotionEvent.
                let motion = unsafe { event.motion };
                if motion.window == self.window {
                    self.pending.push_back(Event::MouseMove {
                        x: motion.x,
                        y: motion.y,
                    });
                }
            }
            xlib::Expose => {
                // SAFETY: Expose carries an XExposeEvent.
                let expose = unsafe { event.expose };
                // count is the number of Expose events still to come; only
                // the last one matters for a redraw.
                if expose.window == self.window && expose.count == 0 {
                    self.pending.push_back(Event::Expose);
                }
            }
            xlib::ConfigureNotify => {
                // SAFETY: ConfigureNotify carries an XConfigureEvent.
                let configure = unsafe { event.configure };
                if configure.window == self.window {
                    let size = (
                        configure.width.max(0) as u32,
                        configure.height.max(0) as u32,
                    );
                    if size != self.size {
                        self.size = size;
                        self.pending.push_back(Event::Resized {
                            width: size.0,
                            height: size.1,
                        });
                    }
                }
            }
            xlib::ClientMessage => {
                // SAFETY: ClientMessage carries an XClientMessageEvent.
                let message = unsafe { event.client_message };
                let protocol = message.data.get_long(0) as xlib::Atom;
                if message.window == self.window
                    && message.message_type == self.wm_protocols
                    && message.format == 32
                    && protocol == self.wm_delete_window
                {
                    self.pending.push_back(Event::CloseRequested);
                }
            }
            xlib::DestroyNotify => {
                // SAFETY: DestroyNotify carries an XDestroyWindowEvent.
                let destroy = unsafe { event.destroy_window };
                if destroy.window == self.window {
                    // The window is gone; do not destroy it a second time.
                    self.window = 0;
                    self.pending.push_back(Event::CloseRequested);
                }
            }
            _ => {}
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        self.close();
    }
}
