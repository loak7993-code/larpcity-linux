//! The native Linux window larp renders into.
//!
//! This crate owns the one platform piece the rest of the stack is missing:
//! a real window. [`Window`] opens a display connection, creates and maps a
//! window, feeds [`Event`]s to the app and hands out the `raw-window-handle`
//! pair that [`larp-vk`](../larp_vk/index.html) turns into a Vulkan surface
//! and swapchain.
//!
//! ```no_run
//! use larp_window::{Event, Window};
//!
//! let mut window = Window::new("larp", 1280, 720)?;
//! loop {
//!     let events: Vec<Event> = window.poll().collect();
//!     for event in events {
//!         match event {
//!             Event::CloseRequested => {
//!                 window.close();
//!             }
//!             Event::Resized { width, height } => {
//!                 let _ = (width, height); // remake the swapchain
//!             }
//!             Event::Expose => { /* draw */ }
//!             _ => {}
//!         }
//!     }
//!     if window.is_closed() {
//!         break;
//!     }
//!     // ... render a frame ...
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! # Design: X11 first
//!
//! - **It is the lowest common denominator on Linux.** Xorg sessions,
//!   XWayland (where most games still end up), Xvfb in CI and remote X all
//!   speak it, so one backend covers nearly everything.
//! - **It has no build-time system dependencies.** `x11-dl` `dlopen`s
//!   `libX11` at run time, so building larp needs no X headers, no
//!   `pkg-config` and no `-lX11`, and a headless build still links.
//! - **Vulkan already speaks it.** `VK_KHR_xlib_surface` is in the loader's
//!   instance extension set on every desktop driver, and `larp-vk` already
//!   matches `RawWindowHandle::Xlib` / `RawDisplayHandle::Xlib` when it
//!   creates a surface.
//! - **It is small.** A window is `XCreateSimpleWindow` plus an event mask;
//!   there is no toolkit or compositor protocol state machine to embed.
//!
//! # How Wayland slots in
//!
//! [`Window`] is a facade and [`Event`] is protocol-neutral, so a Wayland
//! backend is a sibling module, not a redesign:
//!
//! - It implements the same contract: `new`, `raw_handles`, `size`,
//!   `poll`, `wait`, `set_title`, `close`. `raw_handles` returns
//!   `RawWindowHandle::Wayland` / `RawDisplayHandle::Wayland`, which
//!   `larp-vk` already understands (`VK_KHR_wayland_surface`), so the
//!   Vulkan side needs no changes at all.
//! - Events map straight across: `wl_keyboard` key/enter/leave to
//!   [`Event::Key`], `wl_pointer` motion/button to [`Event::MouseMove`] and
//!   [`Event::Button`], `xdg_toplevel.configure` to [`Event::Resized`],
//!   `xdg_toplevel.close` to [`Event::CloseRequested`], and a redraw request
//!   to [`Event::Expose`].
//! - Selection happens at run time in `Window::new` (`WAYLAND_DISPLAY` set
//!   and `XDG_SESSION_TYPE=wayland`, falling back to X11 through XWayland),
//!   or behind a cargo feature if a build should pin one backend.
//! - Keycodes need one extra translation step (evdev codes on Wayland vs
//!   X11 keycodes), which stays inside the backend; the [`Event`] stays the
//!   same.
//!
//! Until then, platforms other than Linux get a placeholder whose
//! constructor always fails, so the crate still builds everywhere.

mod event;

pub use event::Event;

#[cfg(target_os = "linux")]
mod x11;
#[cfg(target_os = "linux")]
pub use x11::Window;

#[cfg(not(target_os = "linux"))]
mod stub;
#[cfg(not(target_os = "linux"))]
pub use stub::Window;
