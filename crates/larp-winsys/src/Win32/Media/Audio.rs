//! `Win32::Media::Audio`: sound playback.
//!
//! Stubbed on Linux: this facade has no audio backend. The types and
//! signatures are `windows-sys`-shaped so call sites compile.
//! Documented TODO: play through ALSA/PulseAudio, or hand the sound to
//! larp-hle's audio output.

use crate::Win32::Foundation::{BOOL, FALSE, HMODULE, PCWSTR};

/// Flags for `PlaySoundW`.
pub type SND_FLAGS = u32;

pub const SND_SYNC: SND_FLAGS = 0x0;
pub const SND_ASYNC: SND_FLAGS = 0x1;
pub const SND_NODEFAULT: SND_FLAGS = 0x2;
pub const SND_MEMORY: SND_FLAGS = 0x4;
pub const SND_LOOP: SND_FLAGS = 0x8;
pub const SND_NOSTOP: SND_FLAGS = 0x10;
pub const SND_APPLICATION: SND_FLAGS = 0x80;
pub const SND_ALIAS: SND_FLAGS = 0x10000;
pub const SND_FILENAME: SND_FLAGS = 0x20000;
pub const SND_RESOURCE: SND_FLAGS = 0x40004;

/// A waveform format.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WAVEFORMATEX {
    pub wFormatTag: u16,
    pub nChannels: u16,
    pub nSamplesPerSec: u32,
    pub nAvgBytesPerSec: u32,
    pub nBlockAlign: u16,
    pub wBitsPerSample: u16,
    pub cbSize: u16,
}

/// Plays a sound.
///
/// Stubbed: returns [`FALSE`] without playing (see the module TODO).
///
/// # Safety
/// As Win32: `pszsound` follows the flags.
pub unsafe fn PlaySoundW(pszsound: PCWSTR, hmod: HMODULE, fdwsound: SND_FLAGS) -> BOOL {
    let _ = (pszsound, hmod, fdwsound);
    FALSE
}
