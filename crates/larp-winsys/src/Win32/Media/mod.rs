//! `Win32::Media`: multimedia timers and audio.
//!
//! The timer-resolution calls are real no-ops on Linux (the scheduler has
//! no per-process timer resolution to raise); the audio calls are stubs.

pub mod Audio;

/// No error from a multimedia call.
pub const TIMERR_NOERROR: u32 = 0;
/// The requested timer resolution is not supported.
pub const TIMERR_NOCANDO: u32 = 97;

/// Raises the timer resolution.
///
/// Real no-op on Linux: returns [`TIMERR_NOERROR`] (there is no process
/// timer-resolution setting to change).
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn timeBeginPeriod(uperiod: u32) -> u32 {
    let _ = uperiod;
    TIMERR_NOERROR
}

/// Lowers the timer resolution.
///
/// Real no-op on Linux: returns [`TIMERR_NOERROR`].
///
/// # Safety
/// As Win32: always callable.
pub unsafe fn timeEndPeriod(uperiod: u32) -> u32 {
    let _ = uperiod;
    TIMERR_NOERROR
}
