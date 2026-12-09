//! XAudio2 2.9 over ALSA, natively on Linux.
//!
//! The console's audio stack reaches XAudio2 through COM: `LoadLibraryExW`
//! of `xaudio2_9.dll`, `GetProcAddress` of `XAudio2Create`, then calls
//! through the returned interface's vtable. This module is the export table
//! behind that lookup ([`export`]) and the objects behind the vtable, with
//! the title's ABI: every method is `extern "win64"` (RCX = interface,
//! RDX/R8/R9 = arguments, floats in XMM), and every object starts with a
//! pointer to a table of method pointers, as COM lays it out.
//!
//! The vtable layouts follow the Windows 10 SDK's `xaudio2.h` (XAudio2 2.9),
//! which is the ABI `xaudio2_9.dll` ships. That header defines
//! `IID_IXAudio2` and `IID_IXAudio2Extension`; the voice interfaces have no
//! published IIDs, so a voice answers `IID_IUnknown` and nothing else, as the
//! real implementation does. For completeness, `IID_IXAudio2`'s pre-Windows
//! 10 value (XAudio2 2.8) is answered too, with a 2.8-shaped view of the
//! engine (the `LegacyVtable`): 2.8 is where `Initialize`, `GetDeviceCount`
//! and `GetDeviceDetails` exist - 2.9 dropped them from `IXAudio2`.
//!
//! # The mixer
//!
//! Each engine has a mixing thread, started by `StartEngine`. Every period
//! (10 ms by default) it pulls one frame from each started source voice,
//! converts the submitted buffers to `f32`, resamples linearly to the
//! mastering voice's rate (times the voice's frequency ratio), maps the
//! source's channels onto the destination's, adds them with the voice's
//! per-channel volume, applies the mastering voice's volumes, and writes the
//! period to the sink ([`crate::audio_sink`]): the ALSA device, or a pacing
//! null sink when there is no device.
//!
//! # Limits
//!
//! - Effects (XAPO), filters and the DSP graph are accepted and stored but
//!   not processed; submix voices are not created (`E_NOTIMPL`).
//! - Resampling is linear interpolation, no anti-alias filter.
//! - Submitted buffers are copied (real XAudio2 reads them in place), so the
//!   title may free its memory as soon as `SubmitSourceBuffer` returns.
//! - A source voice sends to the mastering voices named in its send list;
//!   with none set, to the first mastering voice.
//! - Multiple mastering voices with different rates share one source
//!   cursor, computed at the first destination's rate.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use crate::audio_sink::{self, AudioSink, Capture, SinkFormat, SinkKind};

/// A Win32 result code.
pub type HRESULT = i32;

pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
pub const XAUDIO2_E_INVALID_CALL: HRESULT = 0x8896_0001u32 as i32;
pub const XAUDIO2_E_DEVICE_INVALIDATED: HRESULT = 0x8896_0004u32 as i32;

/// `XAUDIO2_LOOP_INFINITE`: `XAUDIO2_BUFFER.LoopCount` for a forever loop.
pub const XAUDIO2_LOOP_INFINITE: u32 = 255;
/// `XAUDIO2_END_OF_STREAM`.
pub const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
/// `XAUDIO2_VOICE_NOSAMPLESPLAYED`: `GetState` may skip the sample count.
pub const XAUDIO2_VOICE_NOSAMPLESPLAYED: u32 = 0x0100;
/// `XAUDIO2_MAX_QUEUED_BUFFERS`.
pub const XAUDIO2_MAX_QUEUED_BUFFERS: usize = 64;
/// `XAUDIO2_MAX_FREQ_RATIO`.
pub const XAUDIO2_MAX_FREQ_RATIO: f32 = 1024.0;
/// `XAUDIO2_MIN_FREQ_RATIO`.
pub const XAUDIO2_MIN_FREQ_RATIO: f32 = 1.0 / 1024.0;
/// `XAUDIO2_DEFAULT_FREQ_RATIO`.
pub const XAUDIO2_DEFAULT_FREQ_RATIO: f32 = 2.0;

/// `WAVE_FORMAT_PCM`.
pub const WAVE_FORMAT_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT`.
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE`.
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// A COM GUID, as `windows` spells it (`data1`, `data2`, `data3`, `data4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// `IID_IUnknown`: {00000000-0000-0000-C000-000000000046}.
pub const IID_IUNKNOWN: GUID = GUID {
    data1: 0,
    data2: 0,
    data3: 0,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

/// `IID_IXAudio2` as XAudio2 2.9 publishes it (Windows 10 SDK
/// `xaudio2.h`): {2B02E3CF-2E0B-4EC3-BE45-1B2A3FE7210D}.
pub const IID_IXAUDIO2: GUID = GUID {
    data1: 0x2B02_E3CF,
    data2: 0x2E0B,
    data3: 0x4EC3,
    data4: [0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D],
};

/// `IID_IXAudio2` as XAudio2 2.8 had it ({60D8DAC8-5AA1-4E8E-B597-
/// 2F5E2883D484}): the same header, under `NTDDI_VERSION` before Windows 10.
pub const IID_IXAUDIO2_28: GUID = GUID {
    data1: 0x60D8_DAC8,
    data2: 0x5AA1,
    data3: 0x4E8E,
    data4: [0xB5, 0x97, 0x2F, 0x5E, 0x28, 0x83, 0xD4, 0x84],
};

/// `IID_IXAudio2Extension` ({84AC29BB-D619-44D2-B197-E4ACF7DF3ED6}).
pub const IID_IXAUDIO2EXTENSION: GUID = GUID {
    data1: 0x84AC_29BB,
    data2: 0xD619,
    data3: 0x44D2,
    data4: [0xB1, 0x97, 0xE4, 0xAC, 0xF7, 0xDF, 0x3E, 0xD6],
};

/// `WAVEFORMATEX`, packed as `mmreg.h` has it (18 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WAVEFORMATEX {
    pub wFormatTag: u16,
    pub nChannels: u16,
    pub nSamplesPerSec: u32,
    pub nAvgBytesPerSec: u32,
    pub nBlockAlign: u16,
    pub wBitsPerSample: u16,
    pub cbSize: u16,
}

/// `WAVEFORMATEXTENSIBLE`: the base format, then the extension fields.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct WAVEFORMATEXTENSIBLE {
    pub Format: WAVEFORMATEX,
    pub Samples: u16,
    pub dwChannelMask: u32,
    pub SubFormat: GUID,
}

/// `XAUDIO2_VOICE_DETAILS`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XAUDIO2_VOICE_DETAILS {
    pub CreationFlags: u32,
    pub ActiveFlags: u32,
    pub InputChannels: u32,
    pub InputSampleRate: u32,
}

/// `XAUDIO2_SEND_DESCRIPTOR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_SEND_DESCRIPTOR {
    pub Flags: u32,
    pub pOutputVoice: *mut c_void,
}

/// `XAUDIO2_VOICE_SENDS`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_VOICE_SENDS {
    pub SendCount: u32,
    pub pSends: *mut XAUDIO2_SEND_DESCRIPTOR,
}

/// `XAUDIO2_EFFECT_DESCRIPTOR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_EFFECT_DESCRIPTOR {
    pub pEffect: *mut c_void,
    pub InitialState: i32,
    pub OutputChannels: u32,
}

/// `XAUDIO2_EFFECT_CHAIN`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_EFFECT_CHAIN {
    pub EffectCount: u32,
    pub pEffectDescriptors: *mut XAUDIO2_EFFECT_DESCRIPTOR,
}

/// `XAUDIO2_FILTER_PARAMETERS`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_FILTER_PARAMETERS {
    pub Type: i32,
    pub Frequency: f32,
    pub OneOverQ: f32,
}

impl Default for XAUDIO2_FILTER_PARAMETERS {
    fn default() -> Self {
        Self {
            Type: 0,
            Frequency: 1.0,
            OneOverQ: 1.0,
        }
    }
}

/// `XAUDIO2_BUFFER`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_BUFFER {
    pub Flags: u32,
    pub AudioBytes: u32,
    pub pAudioData: *const u8,
    pub PlayBegin: u32,
    pub PlayLength: u32,
    pub LoopBegin: u32,
    pub LoopLength: u32,
    pub LoopCount: u32,
    pub pContext: *mut c_void,
}

/// `XAUDIO2_BUFFER_WMA` (accepted, never decoded).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAUDIO2_BUFFER_WMA {
    pub pDecodedPacketCumulativeBytes: *const u32,
    pub PacketCount: u32,
}

/// `XAUDIO2_VOICE_STATE`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XAUDIO2_VOICE_STATE {
    pub pCurrentBufferContext: *mut c_void,
    pub BuffersQueued: u32,
    pub SamplesPlayed: u64,
}

/// `XAUDIO2_PERFORMANCE_DATA`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XAUDIO2_PERFORMANCE_DATA {
    pub AudioCyclesSinceLastQuery: u64,
    pub TotalCyclesSinceLastQuery: u64,
    pub MinimumCyclesPerQuantum: u32,
    pub MaximumCyclesPerQuantum: u32,
    pub MemoryUsageInBytes: u32,
    pub CurrentLatencyInSamples: u32,
    pub GlitchesSinceEngineStarted: u32,
    pub ActiveSourceVoiceCount: u32,
    pub TotalSourceVoiceCount: u32,
    pub ActiveSubmixVoiceCount: u32,
    pub ActiveResamplerCount: u32,
    pub ActiveMatrixMixCount: u32,
    pub ActiveXmaSourceVoices: u32,
    pub ActiveXmaStreams: u32,
}

/// `XAUDIO2_DEBUG_CONFIGURATION`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XAUDIO2_DEBUG_CONFIGURATION {
    pub TraceMask: u32,
    pub BreakMask: u32,
    pub LogThreadID: i32,
    pub LogFileline: i32,
    pub LogFunctionName: i32,
    pub LogTiming: i32,
}

/// `XAUDIO2_DEVICE_DETAILS`, the 2.8 structure the legacy view fills.
#[repr(C)]
pub struct XAUDIO2_DEVICE_DETAILS {
    pub DeviceID: [u16; 256],
    pub DisplayName: [u16; 256],
    pub Role: i32,
    pub OutputFormat: WAVEFORMATEXTENSIBLE,
}

impl Default for XAUDIO2_DEVICE_DETAILS {
    fn default() -> Self {
        Self {
            DeviceID: [0; 256],
            DisplayName: [0; 256],
            Role: 0,
            OutputFormat: WAVEFORMATEXTENSIBLE {
                Format: WAVEFORMATEX {
                    wFormatTag: WAVE_FORMAT_EXTENSIBLE,
                    nChannels: 2,
                    nSamplesPerSec: 48_000,
                    nAvgBytesPerSec: 48_000 * 4,
                    nBlockAlign: 8,
                    wBitsPerSample: 32,
                    cbSize: 22,
                },
                Samples: 32,
                dwChannelMask: 0x3,
                SubFormat: GUID {
                    data1: WAVE_FORMAT_IEEE_FLOAT as u32,
                    data2: 0,
                    data3: 0x0010,
                    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
                },
            },
        }
    }
}

/// The source format, as copied from the title's `WAVEFORMATEX`.
#[derive(Clone, Copy, Debug)]
struct WavFormat {
    tag: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits: u16,
    /// The `SubFormat` GUID's first word when the format is extensible.
    subformat: u32,
}

impl WavFormat {
    /// Reads the title's structure (it is only valid during the call).
    unsafe fn read(format: *const WAVEFORMATEX) -> Option<Self> {
        if format.is_null() {
            return None;
        }
        // SAFETY: the caller passed a WAVEFORMATEX, as XAudio2's prototype
        // promises; packed field reads copy the values.
        let (tag, channels, sample_rate, block_align, bits, cb_size) = unsafe {
            let f = &*format;
            (
                f.wFormatTag,
                f.nChannels,
                f.nSamplesPerSec,
                f.nBlockAlign,
                f.wBitsPerSample,
                f.cbSize,
            )
        };
        let subformat = if tag == WAVE_FORMAT_EXTENSIBLE && cb_size >= 22 {
            // WAVEFORMATEXTENSIBLE::SubFormat.Data1 follows the 18-byte
            // base format, the 2-byte Samples union and dwChannelMask.
            // SAFETY: the title passed at least 22 extension bytes.
            unsafe { (format as *const u8).add(24).cast::<u32>().read_unaligned() }
        } else {
            0
        };
        Some(Self {
            tag,
            channels,
            sample_rate,
            block_align,
            bits,
            subformat,
        })
    }

    /// `WAVE_FORMAT_PCM`, `WAVE_FORMAT_IEEE_FLOAT` or the extensible
    /// sub-format - the tag that says how samples are stored.
    fn kind(&self) -> u16 {
        if self.tag == WAVE_FORMAT_EXTENSIBLE {
            self.subformat as u16
        } else {
            self.tag
        }
    }

    /// Enough of a format to mix it.
    fn supported(&self) -> bool {
        let samples = match self.kind() {
            WAVE_FORMAT_PCM => matches!(self.bits, 8 | 16 | 24 | 32),
            WAVE_FORMAT_IEEE_FLOAT => matches!(self.bits, 32 | 64),
            _ => false,
        };
        matches!(self.channels, 1..=8) && (1_000..=384_000).contains(&self.sample_rate) && samples
    }

    /// Decodes `bytes` (whole frames) to interleaved `f32`.
    fn decode(&self, bytes: &[u8]) -> Vec<f32> {
        let channels = self.channels as usize;
        let bits = self.bits as usize;
        let bytes_per = bits.div_ceil(8);
        let block = self.block_align as usize;
        let block = if block >= channels * bytes_per && channels > 0 {
            block
        } else {
            channels * bytes_per
        };
        let frames = bytes.len().checked_div(block).unwrap_or(0);
        let mut out = Vec::with_capacity(frames * channels);
        let float = self.kind() == WAVE_FORMAT_IEEE_FLOAT;
        for frame in 0..frames {
            let base = frame * block;
            for channel in 0..channels {
                let at = base + channel * bytes_per;
                let Some(sample) = bytes.get(at..at + bytes_per) else {
                    break;
                };
                let value = match (bits, float) {
                    (8, false) => (sample[0] as f32 - 128.0) / 128.0,
                    (16, false) => {
                        i16::from_le_bytes([sample[0], sample[1]]) as f32 / 32_768.0
                    }
                    (24, false) => {
                        // Sign-extend the 24-bit word placed at the low end.
                        let raw = i32::from_le_bytes([sample[0], sample[1], sample[2], 0]);
                        ((raw << 8) >> 8) as f32 / 8_388_608.0
                    }
                    (32, false) => {
                        i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]) as f32
                            / 2_147_483_648.0
                    }
                    (32, true) => f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]),
                    (64, true) => f64::from_le_bytes([
                        sample[0], sample[1], sample[2], sample[3], sample[4], sample[5],
                        sample[6], sample[7],
                    ]) as f32,
                    _ => 0.0,
                };
                out.push(value);
            }
        }
        out
    }
}

/// One submitted buffer, decoded and copied.
#[derive(Clone)]
struct QueuedBuffer {
    data: Vec<f32>,
    channels: usize,
    play_begin: usize,
    play_end: usize,
    loop_begin: usize,
    loop_end: usize,
    loop_count: u32,
    loops_done: u32,
    context: usize,
    /// `XAUDIO2_END_OF_STREAM` was set.
    end_of_stream: bool,
}

/// The buffer being consumed, with its fractional cursor.
struct PlayingBuffer {
    buffer: QueuedBuffer,
    position: f64,
}

/// A buffer the mixer finished, for the voice's callback.
struct FinishedBuffer {
    context: usize,
    end_of_stream: bool,
}

/// The queue and cursor state of a source voice.
#[derive(Default)]
struct BufferState {
    queue: VecDeque<QueuedBuffer>,
    playing: Option<PlayingBuffer>,
    samples_played: u64,
    started: bool,
    exited_loop: bool,
    /// Buffers that finished since the mixer last invoked callbacks.
    finished: Vec<FinishedBuffer>,
}

/// `IXAudio2VoiceCallback`'s vtable slots (an `IUnknown` plus the voice
/// notifications).
const CALLBACK_ADD_REF: usize = 1;
const CALLBACK_RELEASE: usize = 2;
const CALLBACK_PROCESSING_PASS_START: usize = 3;
const CALLBACK_PROCESSING_PASS_END: usize = 4;
const CALLBACK_STREAM_END: usize = 5;
const CALLBACK_BUFFER_END: usize = 7;

type CallbackVoid = unsafe extern "win64" fn(*mut c_void);
type CallbackBytes = unsafe extern "win64" fn(*mut c_void, u32);
type CallbackBuffer = unsafe extern "win64" fn(*mut c_void, *mut c_void);

/// The entry point `index` of a callback object's vtable, when there is one.
fn callback_entry(callback: usize, index: usize) -> Option<usize> {
    if callback == 0 {
        return None;
    }
    // SAFETY: a COM object starts with its vtable pointer; the caller made
    // it and keeps it alive (the voice holds a reference).
    let vtable = unsafe { *(callback as *const *const usize) };
    if vtable.is_null() {
        return None;
    }
    // SAFETY: the vtable has at least the entries this file names.
    let entry = unsafe { *vtable.add(index) };
    (entry != 0).then_some(entry)
}

fn callback_function<F: Copy>(pointer: usize, index: usize) -> Option<F> {
    let entry = callback_entry(pointer, index)?;
    // SAFETY: `F` is the entry's prototype (a Win64 COM call).
    Some(unsafe { std::mem::transmute_copy(&entry) })
}

fn callback_call0(pointer: usize, index: usize) {
    if let Some(function) = callback_function::<CallbackVoid>(pointer, index) {
        // SAFETY: the object and its vtable are alive.
        unsafe { function(pointer as *mut c_void) };
    }
}

fn callback_call_buffer(pointer: usize, index: usize, context: usize) {
    if let Some(function) = callback_function::<CallbackBuffer>(pointer, index) {
        // SAFETY: as above; the context is the caller's `pContext`.
        unsafe { function(pointer as *mut c_void, context as *mut c_void) };
    }
}

fn callback_call_bytes(pointer: usize, index: usize, bytes: u32) {
    if let Some(function) = callback_function::<CallbackBytes>(pointer, index) {
        // SAFETY: as above.
        unsafe { function(pointer as *mut c_void, bytes) };
    }
}

/// The caller's `IXAudio2VoiceCallback` as a voice owns it: a reference
/// taken at creation and released when the voice goes.
struct VoiceCallback(std::sync::atomic::AtomicUsize);

impl Default for VoiceCallback {
    fn default() -> Self {
        Self(std::sync::atomic::AtomicUsize::new(0))
    }
}

impl VoiceCallback {
    fn get(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }

    fn set(&self, pointer: usize) {
        self.0.store(pointer, Ordering::Release);
    }
}

impl Drop for VoiceCallback {
    fn drop(&mut self) {
        let pointer = *self.0.get_mut();
        if pointer != 0 {
            if let Some(release) =
                callback_function::<unsafe extern "win64" fn(*mut c_void) -> u32>(
                    pointer,
                    CALLBACK_RELEASE,
                )
            {
                // SAFETY: the voice took a reference at creation.
                unsafe { release(pointer as *mut c_void) };
            }
        }
    }
}

/// Pulls one frame (interpolated at `position`) and advances by `step`.
fn pull_frame(
    state: &mut BufferState,
    channels: usize,
    step: f64,
    frame: &mut [f32],
) -> bool {
    loop {
        if !state.started {
            return false;
        }
        if state.playing.is_none() {
            let Some(next) = state.queue.pop_front() else {
                return false;
            };
            let position = next.play_begin as f64;
            state.playing = Some(PlayingBuffer {
                buffer: next,
                position,
            });
            continue;
        }
        let Some(playing) = state.playing.as_mut() else {
            return false;
        };
        if playing.position >= playing.buffer.play_end as f64 {
            let end_of_stream = playing.buffer.end_of_stream;
            state.finished.push(FinishedBuffer {
                context: playing.buffer.context,
                end_of_stream,
            });
            state.playing = None;
            // A loop exit applies to the loop it was called in, not to the
            // voice's whole life.
            state.exited_loop = false;
            if end_of_stream {
                // XAUDIO2_END_OF_STREAM: the voice stops when the buffer
                // finishes.
                state.started = false;
                return false;
            }
            continue;
        }
        let i0 = playing.position.floor() as usize;
        let frac = (playing.position - i0 as f64) as f32;
        let i1 = (i0 + 1).min(playing.buffer.play_end.saturating_sub(1));
        for (channel, value) in frame.iter_mut().enumerate().take(channels) {
            let a = playing
                .buffer
                .data
                .get(i0 * channels + channel)
                .copied()
                .unwrap_or(0.0);
            let b = playing
                .buffer
                .data
                .get(i1 * channels + channel)
                .copied()
                .unwrap_or(0.0);
            *value = a + (b - a) * frac;
        }
        playing.position += step;
        // Wrap the loop region, honouring its repeat count.
        let buffer = &mut playing.buffer;
        let loop_len = buffer.loop_end.saturating_sub(buffer.loop_begin);
        if loop_len > 0 && !state.exited_loop && playing.position >= buffer.loop_end as f64 {
            let over = playing.position - buffer.loop_end as f64;
            let crossings = (over / loop_len as f64).floor() as u64 + 1;
            let allowed = if buffer.loop_count == XAUDIO2_LOOP_INFINITE {
                crossings
            } else {
                let remaining = u64::from(buffer.loop_count.saturating_sub(buffer.loops_done));
                crossings.min(remaining)
            };
            playing.position -= allowed as f64 * loop_len as f64;
            buffer.loops_done = buffer.loops_done.saturating_add(allowed as u32);
        }
        state.samples_played = state.samples_played.saturating_add(1);
        return true;
    }
}

/// A per-destination output matrix a title set with `SetOutputMatrix`.
struct MatrixEntry {
    destination: usize,
    source_channels: usize,
    destination_channels: usize,
    levels: Vec<f32>,
}

/// What a voice is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VoiceKind {
    Source,
    Submix,
    Mastering,
}

/// The device side of a mastering voice.
struct MasteringState {
    sink: Mutex<Box<dyn AudioSink>>,
    format: SinkFormat,
    capture: Capture,
    kind: SinkKind,
}

/// One voice's shared state; the COM interface objects point here.
struct VoiceState {
    kind: VoiceKind,
    creation_flags: u32,
    channels: u32,
    sample_rate: u32,
    format: Mutex<Option<WavFormat>>,
    max_frequency_ratio: Mutex<f32>,
    destroyed: AtomicBool,
    volume: Mutex<Vec<f32>>,
    frequency_ratio: Mutex<f32>,
    filter: Mutex<XAUDIO2_FILTER_PARAMETERS>,
    output_filters: Mutex<Vec<(usize, XAUDIO2_FILTER_PARAMETERS)>>,
    sends: Mutex<Vec<Arc<VoiceState>>>,
    matrix: Mutex<Vec<MatrixEntry>>,
    buffers: Mutex<BufferState>,
    mastering: Option<MasteringState>,
    engine: Option<Arc<Engine>>,
    /// The caller's `IXAudio2VoiceCallback` (null for a voice without one);
    /// the voice holds a reference to it while it lives.
    callback: VoiceCallback,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl VoiceState {
    fn new(
        kind: VoiceKind,
        channels: u32,
        sample_rate: u32,
        creation_flags: u32,
        engine: Option<Arc<Engine>>,
    ) -> Self {
        Self {
            kind,
            creation_flags,
            channels,
            sample_rate,
            format: Mutex::new(None),
            max_frequency_ratio: Mutex::new(XAUDIO2_DEFAULT_FREQ_RATIO),
            destroyed: AtomicBool::new(false),
            volume: Mutex::new(vec![1.0; channels as usize]),
            frequency_ratio: Mutex::new(1.0),
            filter: Mutex::new(XAUDIO2_FILTER_PARAMETERS::default()),
            output_filters: Mutex::new(Vec::new()),
            sends: Mutex::new(Vec::new()),
            matrix: Mutex::new(Vec::new()),
            buffers: Mutex::new(BufferState::default()),
            mastering: None,
            engine,
            callback: VoiceCallback::default(),
        }
    }

    /// The caller's `IXAudio2VoiceCallback` pointer, or 0.
    fn callback_ptr(&self) -> usize {
        self.callback.get()
    }

    /// Invokes the voice callback's `OnBufferEnd` for each finished buffer,
    /// then `OnStreamEnd` after an end-of-stream buffer.
    ///
    /// Called from the mixer thread with the buffers lock released: a title
    /// may submit the next buffer (or destroy the voice) from the callback.
    fn notify_finished(&self, finished: Vec<FinishedBuffer>) {
        let callback = self.callback_ptr();
        if callback == 0 {
            return;
        }
        for buffer in finished {
            callback_call_buffer(callback, CALLBACK_BUFFER_END, buffer.context);
            if buffer.end_of_stream {
                callback_call0(callback, CALLBACK_STREAM_END);
            }
        }
    }

    /// The matrix from this voice's input channels to `destination`'s input
    /// channels: the title's if it set one, the default mapping otherwise.
    fn matrix_for(&self, destination: &VoiceState) -> Vec<f32> {
        let source_channels = self.channels as usize;
        let destination_channels = destination.channels as usize;
        let key = destination as *const VoiceState as usize;
        if let Some(entry) = lock(&self.matrix).iter().find(|entry| {
            entry.destination == key
                && entry.source_channels == source_channels
                && entry.destination_channels == destination_channels
        }) {
            return entry.levels.clone();
        }
        default_matrix(source_channels, destination_channels)
    }

    /// Mixes this source voice into `outputs[destination]` for one period.
    ///
    /// The frame is pulled once and sent to every destination, so a voice
    /// with two sends does not consume its buffers twice.
    fn mix_into(
        &self,
        outputs: &mut [Option<(SinkFormat, Vec<f32>)>],
        destinations: &[usize],
        matrices: &[Vec<f32>],
        step: f64,
        volumes: &[f32],
    ) {
        let channels = self.channels as usize;
        let callback = self.callback_ptr();
        let mut frame = vec![0.0f32; channels.max(1)];
        let mut state = lock(&self.buffers);
        let frames = destinations
            .iter()
            .filter_map(|index| {
                outputs
                    .get(*index)
                    .and_then(Option::as_ref)
                    .map(|(format, _)| format.period_frames as usize)
            })
            .max()
            .unwrap_or(0);
        if callback != 0 && state.started {
            // `OnVoiceProcessingPassStart` reports the bytes this pass needs
            // for one destination period.
            callback_call_bytes(
                callback,
                CALLBACK_PROCESSING_PASS_START,
                (frames * channels.max(1) * 4) as u32,
            );
        }
        for frame_index in 0..frames {
            if !pull_frame(&mut state, channels, step, &mut frame) {
                break;
            }
            for (entry, destination) in destinations.iter().enumerate() {
                let Some((format, out)) = outputs.get_mut(*destination).and_then(Option::as_mut)
                else {
                    continue;
                };
                let out_channels = format.channels as usize;
                let matrix = &matrices[entry];
                for source in 0..channels {
                    let value = frame[source] * volumes.get(source).copied().unwrap_or(1.0);
                    if value == 0.0 {
                        continue;
                    }
                    for channel in 0..out_channels {
                        let level = matrix
                            .get(source + channels * channel)
                            .copied()
                            .unwrap_or(0.0);
                        if level == 0.0 {
                            continue;
                        }
                        if let Some(slot) = out.get_mut(frame_index * out_channels + channel) {
                            *slot += value * level;
                        }
                    }
                }
            }
        }
        let finished = std::mem::take(&mut state.finished);
        let was_started = state.started;
        drop(state);
        // The callback may submit buffers or read the voice state, so it
        // runs with no lock held.
        self.notify_finished(finished);
        if callback != 0 && was_started {
            callback_call0(callback, CALLBACK_PROCESSING_PASS_END);
        }
    }
}

/// The default channel mapping from `input` channels to `output` channels,
/// as a `[source + input * destination]` matrix.
///
/// Mono spreads to every output; several inputs to mono average; to stereo,
/// 5.1 downmixes as FL+0.707C+0.707BL+0.5LFE and FR+0.707C+0.707BR+0.5LFE,
/// quad as front plus 0.707 back, 3.0 with the center at 0.707. Anything
/// else maps channel `n` to channel `n` for the channels both sides share.
fn default_matrix(input: usize, output: usize) -> Vec<f32> {
    fn put(m: &mut [f32], input: usize, s: usize, d: usize, v: f32) {
        m[s + input * d] = v;
    }
    let mut m = vec![0.0f32; input * output];
    if input == 1 {
        for d in 0..output {
            put(&mut m, input, 0, d, 1.0);
        }
    } else if output == 1 {
        let gain = 1.0 / input as f32;
        for s in 0..input {
            put(&mut m, input, s, 0, gain);
        }
    } else if output == 2 {
        match input {
            2 => {
                put(&mut m, input, 0, 0, 1.0);
                put(&mut m, input, 1, 1, 1.0);
            }
            3 => {
                put(&mut m, input, 0, 0, 1.0);
                put(&mut m, input, 1, 1, 1.0);
                put(&mut m, input, 2, 0, 0.707);
                put(&mut m, input, 2, 1, 0.707);
            }
            4 => {
                put(&mut m, input, 0, 0, 1.0);
                put(&mut m, input, 1, 1, 1.0);
                put(&mut m, input, 2, 0, 0.707);
                put(&mut m, input, 3, 1, 0.707);
            }
            6 => {
                // FL FR FC LFE BL BR
                put(&mut m, input, 0, 0, 1.0);
                put(&mut m, input, 1, 1, 1.0);
                put(&mut m, input, 2, 0, 0.707);
                put(&mut m, input, 2, 1, 0.707);
                put(&mut m, input, 3, 0, 0.5);
                put(&mut m, input, 3, 1, 0.5);
                put(&mut m, input, 4, 0, 0.707);
                put(&mut m, input, 5, 1, 0.707);
            }
            _ => {
                for s in 0..input.min(2) {
                    put(&mut m, input, s, s, 1.0);
                }
            }
        }
    } else {
        for s in 0..input.min(output) {
            put(&mut m, input, s, s, 1.0);
        }
    }
    m
}

/// The engine: the voice graph and the mixing thread.
struct Engine {
    /// Every live voice, weakly (the COM objects own the strong refs).
    voices: Mutex<Vec<Weak<VoiceState>>>,
    mastering: Mutex<Vec<Weak<VoiceState>>>,
    running: AtomicBool,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    callbacks: Mutex<Vec<usize>>,
    processor: AtomicU32,
}

impl Engine {
    fn new() -> Self {
        Self {
            voices: Mutex::new(Vec::new()),
            mastering: Mutex::new(Vec::new()),
            running: AtomicBool::new(false),
            thread: Mutex::new(None),
            callbacks: Mutex::new(Vec::new()),
            processor: AtomicU32::new(1),
        }
    }

    fn live_masters(&self) -> Vec<Arc<VoiceState>> {
        let mut list = lock(&self.mastering);
        let mut live = Vec::new();
        list.retain(|weak| match weak.upgrade() {
            Some(state) if !state.destroyed.load(Ordering::SeqCst) => {
                live.push(state);
                true
            }
            _ => false,
        });
        live
    }

    fn live_sources(&self) -> Vec<Arc<VoiceState>> {
        let mut list = lock(&self.voices);
        let mut live = Vec::new();
        list.retain(|weak| match weak.upgrade() {
            Some(state) if !state.destroyed.load(Ordering::SeqCst) => {
                live.push(state);
                true
            }
            _ => false,
        });
        live
    }

    /// One mixer pass: every source voice into the mastering voices' sinks.
    /// Returns false when there is nothing to play into.
    fn render(&self) -> bool {
        let masters = self.live_masters();
        if masters.is_empty() {
            return false;
        }
        let mut outputs: Vec<Option<(SinkFormat, Vec<f32>)>> = masters
            .iter()
            .map(|master| {
                master.mastering.as_ref().map(|m| {
                    let format = m.format;
                    (format, vec![0.0f32; format.period_samples()])
                })
            })
            .collect();
        let sources = self.live_sources();
        for source in sources {
            if source.kind != VoiceKind::Source || source.destroyed.load(Ordering::SeqCst) {
                continue;
            }
            let sends = lock(&source.sends).clone();
            let destinations: Vec<usize> = masters
                .iter()
                .enumerate()
                .filter(|(index, master)| {
                    if sends.is_empty() {
                        *index == 0
                    } else {
                        sends.iter().any(|send| Arc::ptr_eq(send, master))
                    }
                })
                .map(|(index, _)| index)
                .collect();
            if destinations.is_empty() {
                continue;
            }
            // The step is computed at the first destination's rate; all
            // destinations of one voice normally share it.
            let rate = outputs[destinations[0]]
                .as_ref()
                .map(|(format, _)| format.sample_rate)
                .unwrap_or(source.sample_rate);
            let ratio = *lock(&source.frequency_ratio);
            let step = source.sample_rate as f64 / rate.max(1) as f64 * ratio as f64;
            let matrices: Vec<Vec<f32>> = destinations
                .iter()
                .map(|index| source.matrix_for(&masters[*index]))
                .collect();
            let volumes = lock(&source.volume).clone();
            source.mix_into(&mut outputs, &destinations, &matrices, step, &volumes);
        }
        for (index, output) in outputs.iter_mut().enumerate() {
            let Some((format, out)) = output else {
                continue;
            };
            let master = &masters[index];
            let volumes = lock(&master.volume);
            let channels = format.channels as usize;
            for frame in out.chunks_exact_mut(channels) {
                for (channel, value) in frame.iter_mut().enumerate() {
                    *value *= volumes.get(channel).copied().unwrap_or(1.0);
                }
            }
            drop(volumes);
            if let Some(m) = &master.mastering {
                let mut sink = lock(&m.sink);
                let _ = sink.write(out);
            }
        }
        true
    }

    fn start(self: &Arc<Self>) -> HRESULT {
        let mut thread = lock(&self.thread);
        if thread.is_some() {
            return S_OK;
        }
        self.running.store(true, Ordering::SeqCst);
        let weak = Arc::downgrade(self);
        match std::thread::Builder::new()
            .name("larp xaudio2 mixer".into())
            .spawn(move || mixer_loop(weak))
        {
            Ok(handle) => {
                *thread = Some(handle);
                S_OK
            }
            Err(_) => {
                self.running.store(false, Ordering::SeqCst);
                E_FAIL
            }
        }
    }

    fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        let handle = lock(&self.thread).take();
        if let Some(handle) = handle
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        let handle = lock(&self.thread).take();
        if let Some(handle) = handle {
            // If the last reference was dropped by the mixer thread itself,
            // joining would deadlock: dropping the handle detaches instead.
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

/// The mixing thread: render a period, repeat while the engine lives and runs.
fn mixer_loop(engine: Weak<Engine>) {
    loop {
        let Some(engine) = engine.upgrade() else {
            break;
        };
        if !engine.running.load(Ordering::SeqCst) {
            break;
        }
        let rendered = engine.render();
        // Dropping here may be the last reference (if the title released the
        // engine meanwhile): `Engine::drop` handles running on this thread.
        drop(engine);
        if !rendered {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

// =====================================================================
// COM objects.
//
// Every object starts with its vtable pointer, as COM requires. The state
// behind it is `Arc`-shared with the mixer; the object's own reference count
// is the COM one (`AddRef`/`Release`).
// =====================================================================

/// A COM interface pointer.
type This = *mut c_void;

#[repr(C)]
struct EngineObject {
    vtable: *const EngineVtable,
    refs: AtomicU32,
    engine: Arc<Engine>,
    extension_vtable: *const ExtensionVtable,
    legacy_vtable: *const LegacyVtable,
}

#[repr(C)]
struct VoiceObject {
    vtable: *const c_void,
    refs: AtomicU32,
    state: Arc<VoiceState>,
}

fn add_ref(refs: &AtomicU32) -> u32 {
    refs.fetch_add(1, Ordering::SeqCst).saturating_add(1)
}

/// Returns the count left; frees `object` at zero.
unsafe fn release<T>(refs: &AtomicU32, object: *mut T) -> u32 {
    let previous = refs.fetch_sub(1, Ordering::SeqCst);
    let left = previous.saturating_sub(1);
    if previous == 1 && !object.is_null() {
        // SAFETY: the object was made by `Box::into_raw`, and this is its
        // last reference.
        unsafe { drop(Box::from_raw(object)) };
    }
    left
}

fn new_engine_object() -> *mut c_void {
    let engine = Arc::new(Engine::new());
    let object = Box::new(EngineObject {
        vtable: &ENGINE_VTABLE,
        refs: AtomicU32::new(1),
        engine,
        extension_vtable: &EXTENSION_VTABLE,
        legacy_vtable: &LEGACY_VTABLE,
    });
    Box::into_raw(object) as *mut c_void
}

fn new_voice_object(state: Arc<VoiceState>, vtable: *const c_void) -> *mut c_void {
    let object = Box::new(VoiceObject {
        vtable,
        refs: AtomicU32::new(1),
        state,
    });
    Box::into_raw(object) as *mut c_void
}

/// The engine behind an interface pointer (any of its three views).
unsafe fn engine_of(this: This) -> &'static EngineObject {
    // SAFETY: interface pointers only come from `new_engine_object`.
    unsafe { &*(this as *mut EngineObject) }
}

/// The engine behind a tail interface pointer (extension or legacy).
unsafe fn tail_engine(this: This, offset: usize) -> &'static EngineObject {
    // SAFETY: a tail pointer is the base object plus the field's offset.
    unsafe { &*((this as *mut u8).sub(offset) as *mut EngineObject) }
}

/// The voice behind an interface pointer.
unsafe fn voice_of(this: This) -> &'static VoiceObject {
    // SAFETY: voice interface pointers only come from `new_voice_object`.
    unsafe { &*(this as *mut VoiceObject) }
}

/// The identity of a destination voice interface: its shared state's
/// address (interface pointers of one voice differ by interface, the state
/// does not). Null maps to 0, "no destination".
fn destination_key(destination: *mut c_void) -> usize {
    if destination.is_null() {
        return 0;
    }
    // SAFETY: the caller passed a voice interface of this engine, as the
    // XAudio2 prototypes promise.
    let object = unsafe { voice_of(destination) };
    Arc::as_ptr(&object.state) as usize
}

// ---------------------------------------------------------------------
// IXAudio2 (2.9).
// ---------------------------------------------------------------------

#[repr(C)]
struct EngineVtable {
    query_interface: unsafe extern "win64" fn(This, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "win64" fn(This) -> u32,
    release: unsafe extern "win64" fn(This) -> u32,
    register_for_callbacks: unsafe extern "win64" fn(This, *mut c_void) -> HRESULT,
    unregister_for_callbacks: unsafe extern "win64" fn(This, *mut c_void),
    create_source_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        *const WAVEFORMATEX,
        u32,
        f32,
        *mut c_void,
        *const XAUDIO2_VOICE_SENDS,
        *const XAUDIO2_EFFECT_CHAIN,
    ) -> HRESULT,
    create_submix_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const XAUDIO2_VOICE_SENDS,
        *const XAUDIO2_EFFECT_CHAIN,
    ) -> HRESULT,
    create_mastering_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const XAUDIO2_EFFECT_CHAIN,
        u32,
    ) -> HRESULT,
    start_engine: unsafe extern "win64" fn(This) -> HRESULT,
    stop_engine: unsafe extern "win64" fn(This),
    commit_changes: unsafe extern "win64" fn(This, u32) -> HRESULT,
    get_performance_data: unsafe extern "win64" fn(This, *mut XAUDIO2_PERFORMANCE_DATA),
    set_debug_configuration:
        unsafe extern "win64" fn(This, *const XAUDIO2_DEBUG_CONFIGURATION, *mut c_void) -> HRESULT,
}

static ENGINE_VTABLE: EngineVtable = EngineVtable {
    query_interface: engine_query_interface,
    add_ref: engine_add_ref,
    release: engine_release,
    register_for_callbacks: engine_register_for_callbacks,
    unregister_for_callbacks: engine_unregister_for_callbacks,
    create_source_voice: engine_create_source_voice,
    create_submix_voice: engine_create_submix_voice,
    create_mastering_voice: engine_create_mastering_voice,
    start_engine: engine_start_engine,
    stop_engine: engine_stop_engine,
    commit_changes: engine_commit_changes,
    get_performance_data: engine_get_performance_data,
    set_debug_configuration: engine_set_debug_configuration,
};

unsafe extern "win64" fn engine_query_interface(
    this: This,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: the out pointer is writable.
    unsafe { *ppv = core::ptr::null_mut() };
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller passed a REFIID.
    let iid = unsafe { *riid };
    let object = unsafe { engine_of(this) };
    if iid == IID_IUNKNOWN || iid == IID_IXAUDIO2 {
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = this };
        S_OK
    } else if iid == IID_IXAUDIO2_28 {
        add_ref(&object.refs);
        let offset = core::mem::offset_of!(EngineObject, legacy_vtable);
        // SAFETY: the legacy view lives in the same allocation.
        unsafe { *ppv = (this as *mut u8).add(offset) as *mut c_void };
        S_OK
    } else if iid == IID_IXAUDIO2EXTENSION {
        add_ref(&object.refs);
        let offset = core::mem::offset_of!(EngineObject, extension_vtable);
        // SAFETY: the extension view lives in the same allocation.
        unsafe { *ppv = (this as *mut u8).add(offset) as *mut c_void };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn engine_add_ref(this: This) -> u32 {
    let object = unsafe { engine_of(this) };
    add_ref(&object.refs)
}

unsafe extern "win64" fn engine_release(this: This) -> u32 {
    let object = unsafe { engine_of(this) };
    // SAFETY: the refs field is in the object this interface points to.
    unsafe { release(&object.refs, this as *mut EngineObject) }
}

unsafe extern "win64" fn engine_register_for_callbacks(
    this: This,
    callback: *mut c_void,
) -> HRESULT {
    if callback.is_null() {
        return E_INVALIDARG;
    }
    let object = unsafe { engine_of(this) };
    let mut callbacks = lock(&object.engine.callbacks);
    let address = callback as usize;
    if callbacks.contains(&address) {
        return XAUDIO2_E_INVALID_CALL;
    }
    callbacks.push(address);
    S_OK
}

unsafe extern "win64" fn engine_unregister_for_callbacks(this: This, callback: *mut c_void) {
    let object = unsafe { engine_of(this) };
    let mut callbacks = lock(&object.engine.callbacks);
    callbacks.retain(|&registered| registered != callback as usize);
}

unsafe extern "win64" fn engine_create_source_voice(
    this: This,
    source_voice: *mut *mut c_void,
    format: *const WAVEFORMATEX,
    flags: u32,
    max_frequency_ratio: f32,
    callback: *mut c_void,
    sends: *const XAUDIO2_VOICE_SENDS,
    _effects: *const XAUDIO2_EFFECT_CHAIN,
) -> HRESULT {
    if source_voice.is_null() || format.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable out pointer checked above.
    unsafe { *source_voice = core::ptr::null_mut() };
    // SAFETY: the caller passed a WAVEFORMATEX.
    let Some(wav) = (unsafe { WavFormat::read(format) }) else {
        return E_INVALIDARG;
    };
    if !wav.supported() {
        return E_INVALIDARG;
    }
    if !(XAUDIO2_MIN_FREQ_RATIO..=XAUDIO2_MAX_FREQ_RATIO).contains(&max_frequency_ratio) {
        return E_INVALIDARG;
    }
    let object = unsafe { engine_of(this) };
    let engine = object.engine.clone();
    let state = Arc::new(VoiceState::new(
        VoiceKind::Source,
        wav.channels as u32,
        wav.sample_rate,
        flags,
        Some(engine.clone()),
    ));
    // The format is kept for decoding submitted buffers.
    *lock(&state.format) = Some(wav);
    *lock(&state.max_frequency_ratio) = max_frequency_ratio;
    // The voice keeps its callback alive (as XAudio2 does) and invokes it
    // from the mixer thread when buffers finish.
    if !callback.is_null() {
        state.callback.set(callback as usize);
        if let Some(add_ref) =
            callback_function::<unsafe extern "win64" fn(*mut c_void) -> u32>(callback as usize, CALLBACK_ADD_REF)
        {
            // SAFETY: the caller passed a live callback object.
            unsafe { add_ref(callback) };
        }
    }
    // A send list names the destinations; without one the first mastering
    // voice is picked at mix time.
    if !sends.is_null() {
        // SAFETY: the caller passed a XAUDIO2_VOICE_SENDS.
        let list = unsafe { &*sends };
        if list.SendCount > 0 && list.pSends.is_null() {
            return E_INVALIDARG;
        }
        let mut targets = lock(&state.sends);
        let descriptors: &[XAUDIO2_SEND_DESCRIPTOR] = if list.SendCount == 0 {
            &[]
        } else {
            // SAFETY: SendCount descriptors, as the structure promises.
            unsafe { core::slice::from_raw_parts(list.pSends, list.SendCount as usize) }
        };
        for descriptor in descriptors {
            if descriptor.pOutputVoice.is_null() {
                continue;
            }
            let target = unsafe { voice_of(descriptor.pOutputVoice) };
            targets.push(target.state.clone());
        }
    }
    engine
        .voices
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&state));
    // SAFETY: writable out pointer checked above.
    unsafe {
        *source_voice = new_voice_object(state, &SOURCE_VOICE_VTABLE as *const _ as *const c_void)
    };
    S_OK
}

unsafe extern "win64" fn engine_create_submix_voice(
    this: This,
    submix_voice: *mut *mut c_void,
    _channels: u32,
    _sample_rate: u32,
    _flags: u32,
    _stage: u32,
    _sends: *const XAUDIO2_VOICE_SENDS,
    _effects: *const XAUDIO2_EFFECT_CHAIN,
) -> HRESULT {
    if !submix_voice.is_null() {
        // SAFETY: writable out pointer.
        unsafe { *submix_voice = core::ptr::null_mut() };
    }
    let _ = this;
    // Documented limit: the mixer graph is source -> mastering only.
    E_NOTIMPL
}

unsafe extern "win64" fn engine_create_mastering_voice(
    this: This,
    mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    device: *const u16,
    _effects: *const XAUDIO2_EFFECT_CHAIN,
    _category: u32,
) -> HRESULT {
    if mastering_voice.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable out pointer checked above.
    unsafe { *mastering_voice = core::ptr::null_mut() };
    if input_channels > 8 {
        return E_INVALIDARG;
    }
    if input_sample_rate != 0 && !(1_000..=384_000).contains(&input_sample_rate) {
        return E_INVALIDARG;
    }
    let object = unsafe { engine_of(this) };
    let engine = object.engine.clone();
    let format = SinkFormat::new(input_sample_rate, input_channels as u16);
    // L"null" asks for the capturing null sink (tests, debugging); any other
    // name is the default device, with a fallback to null when ALSA fails.
    let device_name = unsafe { wide_name(device) };
    let wants_null = device_name
        .as_deref()
        .map(|name| name.eq_ignore_ascii_case("null"))
        .unwrap_or(false);
    let (sink, kind, capture) = if wants_null {
        let (sink, capture) = audio_sink::null(format);
        (sink, SinkKind::Null, capture)
    } else {
        audio_sink::open(format)
    };
    let mut state = VoiceState::new(
        VoiceKind::Mastering,
        format.channels as u32,
        format.sample_rate,
        flags,
        Some(engine.clone()),
    );
    state.mastering = Some(MasteringState {
        sink: Mutex::new(sink),
        format,
        capture,
        kind,
    });
    let state = Arc::new(state);
    engine
        .mastering
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&state));
    engine
        .voices
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(&state));
    // XAudio2's samples never call StartEngine: creating the mastering
    // voice is what starts processing. `StartEngine` stays idempotent.
    let _ = engine.start();
    // SAFETY: writable out pointer checked above.
    unsafe {
        *mastering_voice =
            new_voice_object(state, &MASTERING_VOICE_VTABLE as *const _ as *const c_void)
    };
    S_OK
}

unsafe extern "win64" fn engine_start_engine(this: This) -> HRESULT {
    let object = unsafe { engine_of(this) };
    object.engine.start()
}

unsafe extern "win64" fn engine_stop_engine(this: This) {
    let object = unsafe { engine_of(this) };
    object.engine.stop();
}

unsafe extern "win64" fn engine_commit_changes(_this: This, _operation_set: u32) -> HRESULT {
    // Every call applies immediately (no deferred operation sets).
    S_OK
}

unsafe extern "win64" fn engine_get_performance_data(
    _this: This,
    data: *mut XAUDIO2_PERFORMANCE_DATA,
) {
    if data.is_null() {
        return;
    }
    // SAFETY: the caller passed an out pointer.
    unsafe { data.write(XAUDIO2_PERFORMANCE_DATA::default()) };
}

unsafe extern "win64" fn engine_set_debug_configuration(
    _this: This,
    _configuration: *const XAUDIO2_DEBUG_CONFIGURATION,
    _reserved: *mut c_void,
) -> HRESULT {
    // No debug output to configure; the call succeeds.
    S_OK
}

// ---------------------------------------------------------------------
// IXAudio2Extension: the processor and quantum accessors (Windows 10).
// ---------------------------------------------------------------------

#[repr(C)]
struct ExtensionVtable {
    query_interface: unsafe extern "win64" fn(This, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "win64" fn(This) -> u32,
    release: unsafe extern "win64" fn(This) -> u32,
    get_processing_quantum: unsafe extern "win64" fn(This, *mut u32, *mut u32),
    get_processor: unsafe extern "win64" fn(This, *mut u32),
}

static EXTENSION_VTABLE: ExtensionVtable = ExtensionVtable {
    query_interface: extension_query_interface,
    add_ref: extension_add_ref,
    release: extension_release,
    get_processing_quantum: extension_get_processing_quantum,
    get_processor: extension_get_processor,
};

unsafe extern "win64" fn extension_query_interface(
    this: This,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable out pointer checked above.
    unsafe { *ppv = core::ptr::null_mut() };
    // SAFETY: the caller passed a REFIID.
    let iid = unsafe { *riid };
    let offset = core::mem::offset_of!(EngineObject, extension_vtable);
    let object = unsafe { tail_engine(this, offset) };
    if iid == IID_IUNKNOWN || iid == IID_IXAUDIO2 {
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = object as *const EngineObject as *mut c_void };
        S_OK
    } else if iid == IID_IXAUDIO2EXTENSION {
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = this };
        S_OK
    } else if iid == IID_IXAUDIO2_28 {
        add_ref(&object.refs);
        let offset = core::mem::offset_of!(EngineObject, legacy_vtable);
        // SAFETY: the legacy view lives in the same allocation.
        unsafe { *ppv = (object as *const EngineObject as *mut u8).add(offset) as *mut c_void };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn extension_add_ref(this: This) -> u32 {
    let offset = core::mem::offset_of!(EngineObject, extension_vtable);
    let object = unsafe { tail_engine(this, offset) };
    add_ref(&object.refs)
}

unsafe extern "win64" fn extension_release(this: This) -> u32 {
    let offset = core::mem::offset_of!(EngineObject, extension_vtable);
    let object = unsafe { tail_engine(this, offset) };
    // SAFETY: the base object is the allocation.
    unsafe { release(&object.refs, object as *const EngineObject as *mut EngineObject) }
}

unsafe extern "win64" fn extension_get_processing_quantum(
    this: This,
    numerator: *mut u32,
    denominator: *mut u32,
) {
    let _ = this;
    if !numerator.is_null() {
        // SAFETY: writable out pointer.
        unsafe { *numerator = 10 };
    }
    if !denominator.is_null() {
        // SAFETY: writable out pointer.
        unsafe { *denominator = 1000 };
    }
}

unsafe extern "win64" fn extension_get_processor(this: This, processor: *mut u32) {
    if processor.is_null() {
        return;
    }
    let offset = core::mem::offset_of!(EngineObject, extension_vtable);
    let object = unsafe { tail_engine(this, offset) };
    let value = object.engine.processor.load(Ordering::SeqCst);
    // SAFETY: writable out pointer checked above.
    unsafe { *processor = if value == 0 { 1 } else { value } };
}

// ---------------------------------------------------------------------
// The XAudio2 2.8 view (Initialize / GetDeviceCount / GetDeviceDetails).
// ---------------------------------------------------------------------

#[repr(C)]
struct LegacyVtable {
    query_interface: unsafe extern "win64" fn(This, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "win64" fn(This) -> u32,
    release: unsafe extern "win64" fn(This) -> u32,
    initialize: unsafe extern "win64" fn(This, u32, u32) -> HRESULT,
    get_device_count: unsafe extern "win64" fn(This, *mut u32) -> HRESULT,
    get_device_details: unsafe extern "win64" fn(This, u32, *mut XAUDIO2_DEVICE_DETAILS) -> HRESULT,
    register_for_callbacks: unsafe extern "win64" fn(This, *mut c_void) -> HRESULT,
    unregister_for_callbacks: unsafe extern "win64" fn(This, *mut c_void),
    create_source_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        *const WAVEFORMATEX,
        u32,
        f32,
        *mut c_void,
        *const XAUDIO2_VOICE_SENDS,
        *const XAUDIO2_EFFECT_CHAIN,
    ) -> HRESULT,
    create_submix_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const XAUDIO2_VOICE_SENDS,
        *const XAUDIO2_EFFECT_CHAIN,
    ) -> HRESULT,
    create_mastering_voice: unsafe extern "win64" fn(
        This,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const XAUDIO2_EFFECT_CHAIN,
        u32,
    ) -> HRESULT,
    start_engine: unsafe extern "win64" fn(This) -> HRESULT,
    stop_engine: unsafe extern "win64" fn(This),
    commit_changes: unsafe extern "win64" fn(This, u32) -> HRESULT,
    get_performance_data: unsafe extern "win64" fn(This, *mut XAUDIO2_PERFORMANCE_DATA),
    set_debug_configuration:
        unsafe extern "win64" fn(This, *const XAUDIO2_DEBUG_CONFIGURATION, *mut c_void) -> HRESULT,
}

static LEGACY_VTABLE: LegacyVtable = LegacyVtable {
    query_interface: legacy_query_interface,
    add_ref: legacy_add_ref,
    release: legacy_release,
    initialize: legacy_initialize,
    get_device_count: legacy_get_device_count,
    get_device_details: legacy_get_device_details,
    register_for_callbacks: legacy_register_for_callbacks,
    unregister_for_callbacks: legacy_unregister_for_callbacks,
    create_source_voice: legacy_create_source_voice,
    create_submix_voice: legacy_create_submix_voice,
    create_mastering_voice: legacy_create_mastering_voice,
    start_engine: legacy_start_engine,
    stop_engine: legacy_stop_engine,
    commit_changes: legacy_commit_changes,
    get_performance_data: legacy_get_performance_data,
    set_debug_configuration: legacy_set_debug_configuration,
};

const LEGACY_OFFSET: usize = core::mem::offset_of!(EngineObject, legacy_vtable);

/// The base object of a legacy interface pointer.
unsafe fn legacy_base(this: This) -> &'static EngineObject {
    // SAFETY: a legacy pointer is the base object plus LEGACY_OFFSET.
    unsafe { tail_engine(this, LEGACY_OFFSET) }
}

unsafe extern "win64" fn legacy_query_interface(
    this: This,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable out pointer checked above.
    unsafe { *ppv = core::ptr::null_mut() };
    // SAFETY: the caller passed a REFIID.
    let iid = unsafe { *riid };
    let object = unsafe { legacy_base(this) };
    if iid == IID_IUNKNOWN || iid == IID_IXAUDIO2_28 {
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = this };
        S_OK
    } else if iid == IID_IXAUDIO2 {
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = object as *const EngineObject as *mut c_void };
        S_OK
    } else if iid == IID_IXAUDIO2EXTENSION {
        add_ref(&object.refs);
        let offset = core::mem::offset_of!(EngineObject, extension_vtable);
        // SAFETY: the extension view lives in the same allocation.
        unsafe { *ppv = (object as *const EngineObject as *mut u8).add(offset) as *mut c_void };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn legacy_add_ref(this: This) -> u32 {
    let object = unsafe { legacy_base(this) };
    add_ref(&object.refs)
}

unsafe extern "win64" fn legacy_release(this: This) -> u32 {
    let object = unsafe { legacy_base(this) };
    // SAFETY: the base object is the allocation.
    unsafe { release(&object.refs, object as *const EngineObject as *mut EngineObject) }
}

unsafe extern "win64" fn legacy_initialize(_this: This, _flags: u32, _processor: u32) -> HRESULT {
    // The engine is already initialized by XAudio2Create.
    S_OK
}

unsafe extern "win64" fn legacy_get_device_count(this: This, count: *mut u32) -> HRESULT {
    if count.is_null() {
        return E_POINTER;
    }
    let _ = this;
    // One output: the default device (or the null sink).
    // SAFETY: writable out pointer checked above.
    unsafe { *count = 1 };
    S_OK
}

unsafe extern "win64" fn legacy_get_device_details(
    this: This,
    index: u32,
    details: *mut XAUDIO2_DEVICE_DETAILS,
) -> HRESULT {
    if index != 0 {
        return XAUDIO2_E_INVALID_CALL;
    }
    if details.is_null() {
        return E_POINTER;
    }
    let format = {
        let object = unsafe { legacy_base(this) };
        let masters = object.engine.live_masters();
        masters
            .first()
            .and_then(|master| master.mastering.as_ref().map(|m| m.format))
            .unwrap_or(SinkFormat::DEFAULT)
    };
    let mut value = XAUDIO2_DEVICE_DETAILS::default();
    let id: Vec<u16> = "default".encode_utf16().collect();
    value.DeviceID[..id.len()].copy_from_slice(&id);
    let name: Vec<u16> = "Default Audio Device".encode_utf16().collect();
    value.DisplayName[..name.len()].copy_from_slice(&name);
    // Default console device | default game device.
    value.Role = 0x1 | 0x8;
    value.OutputFormat = WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE,
            nChannels: format.channels,
            nSamplesPerSec: format.sample_rate,
            nAvgBytesPerSec: format.sample_rate * format.channels as u32 * 4,
            nBlockAlign: format.channels * 4,
            wBitsPerSample: 32,
            cbSize: 22,
        },
        Samples: 32,
        dwChannelMask: channel_mask(format.channels),
        SubFormat: GUID {
            data1: WAVE_FORMAT_IEEE_FLOAT as u32,
            data2: 0,
            data3: 0x0010,
            data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
        },
    };
    // SAFETY: writable out pointer checked above.
    unsafe { details.write(value) };
    S_OK
}

unsafe extern "win64" fn legacy_register_for_callbacks(
    this: This,
    callback: *mut c_void,
) -> HRESULT {
    let object = unsafe { legacy_base(this) };
    // The base interface is at the object's start.
    // SAFETY: the base IXAudio2 interface of this object.
    unsafe { engine_register_for_callbacks(object as *const EngineObject as *mut c_void, callback) }
}

unsafe extern "win64" fn legacy_unregister_for_callbacks(this: This, callback: *mut c_void) {
    let object = unsafe { legacy_base(this) };
    let mut callbacks = lock(&object.engine.callbacks);
    callbacks.retain(|&registered| registered != callback as usize);
}

unsafe extern "win64" fn legacy_create_source_voice(
    this: This,
    source_voice: *mut *mut c_void,
    format: *const WAVEFORMATEX,
    flags: u32,
    max_frequency_ratio: f32,
    callback: *mut c_void,
    sends: *const XAUDIO2_VOICE_SENDS,
    effects: *const XAUDIO2_EFFECT_CHAIN,
) -> HRESULT {
    let object = unsafe { legacy_base(this) };
    // SAFETY: forwarding the caller's arguments unchanged to the 2.9 method.
    unsafe {
        engine_create_source_voice(
            object as *const EngineObject as *mut c_void,
            source_voice,
            format,
            flags,
            max_frequency_ratio,
            callback,
            sends,
            effects,
        )
    }
}

unsafe extern "win64" fn legacy_create_submix_voice(
    this: This,
    submix_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    flags: u32,
    stage: u32,
    sends: *const XAUDIO2_VOICE_SENDS,
    effects: *const XAUDIO2_EFFECT_CHAIN,
) -> HRESULT {
    let object = unsafe { legacy_base(this) };
    // SAFETY: forwarding the caller's arguments unchanged.
    unsafe {
        engine_create_submix_voice(
            object as *const EngineObject as *mut c_void,
            submix_voice,
            channels,
            sample_rate,
            flags,
            stage,
            sends,
            effects,
        )
    }
}

unsafe extern "win64" fn legacy_create_mastering_voice(
    this: This,
    mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    device: *const u16,
    effects: *const XAUDIO2_EFFECT_CHAIN,
    category: u32,
) -> HRESULT {
    let object = unsafe { legacy_base(this) };
    // SAFETY: forwarding the caller's arguments unchanged.
    unsafe {
        engine_create_mastering_voice(
            object as *const EngineObject as *mut c_void,
            mastering_voice,
            input_channels,
            input_sample_rate,
            flags,
            device,
            effects,
            category,
        )
    }
}

unsafe extern "win64" fn legacy_start_engine(this: This) -> HRESULT {
    let object = unsafe { legacy_base(this) };
    object.engine.start()
}

unsafe extern "win64" fn legacy_stop_engine(this: This) {
    let object = unsafe { legacy_base(this) };
    object.engine.stop();
}

unsafe extern "win64" fn legacy_commit_changes(_this: This, _operation_set: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn legacy_get_performance_data(
    _this: This,
    data: *mut XAUDIO2_PERFORMANCE_DATA,
) {
    if data.is_null() {
        return;
    }
    // SAFETY: the caller passed an out pointer.
    unsafe { data.write(XAUDIO2_PERFORMANCE_DATA::default()) };
}

unsafe extern "win64" fn legacy_set_debug_configuration(
    _this: This,
    _configuration: *const XAUDIO2_DEBUG_CONFIGURATION,
    _reserved: *mut c_void,
) -> HRESULT {
    S_OK
}

// ---------------------------------------------------------------------
// IXAudio2Voice, IXAudio2SourceVoice, IXAudio2MasteringVoice.
// ---------------------------------------------------------------------

macro_rules! voice_vtable_base {
    ($name:ident) => {
        #[repr(C)]
        struct $name {
            query_interface:
                unsafe extern "win64" fn(This, *const GUID, *mut *mut c_void) -> HRESULT,
            add_ref: unsafe extern "win64" fn(This) -> u32,
            release: unsafe extern "win64" fn(This) -> u32,
            get_voice_details: unsafe extern "win64" fn(This, *mut XAUDIO2_VOICE_DETAILS),
            set_output_voices: unsafe extern "win64" fn(This, *const XAUDIO2_VOICE_SENDS)
                -> HRESULT,
            set_effect_chain: unsafe extern "win64" fn(This, *const XAUDIO2_EFFECT_CHAIN)
                -> HRESULT,
            enable_effect: unsafe extern "win64" fn(This, u32, u32) -> HRESULT,
            disable_effect: unsafe extern "win64" fn(This, u32, u32) -> HRESULT,
            get_effect_state: unsafe extern "win64" fn(This, u32, *mut i32),
            set_effect_parameters:
                unsafe extern "win64" fn(This, u32, *const c_void, u32, u32) -> HRESULT,
            get_effect_parameters:
                unsafe extern "win64" fn(This, u32, *mut c_void, u32) -> HRESULT,
            set_filter_parameters:
                unsafe extern "win64" fn(This, *const XAUDIO2_FILTER_PARAMETERS, u32) -> HRESULT,
            get_filter_parameters:
                unsafe extern "win64" fn(This, *mut XAUDIO2_FILTER_PARAMETERS),
            set_output_filter_parameters: unsafe extern "win64" fn(
                This,
                *mut c_void,
                *const XAUDIO2_FILTER_PARAMETERS,
                u32,
            ) -> HRESULT,
            get_output_filter_parameters:
                unsafe extern "win64" fn(This, *mut c_void, *mut XAUDIO2_FILTER_PARAMETERS),
            set_volume: unsafe extern "win64" fn(This, f32, u32) -> HRESULT,
            get_volume: unsafe extern "win64" fn(This, *mut f32),
            set_channel_volumes: unsafe extern "win64" fn(This, u32, *const f32, u32) -> HRESULT,
            get_channel_volumes: unsafe extern "win64" fn(This, u32, *mut f32),
            set_output_matrix:
                unsafe extern "win64" fn(This, *mut c_void, u32, u32, *const f32, u32) -> HRESULT,
            get_output_matrix:
                unsafe extern "win64" fn(This, *mut c_void, u32, u32, *mut f32),
            destroy_voice: unsafe extern "win64" fn(This),
        }
    };
}

voice_vtable_base!(VoiceVtable);

#[repr(C)]
struct SourceVoiceVtable {
    base: VoiceVtable,
    start: unsafe extern "win64" fn(This, u32, u32) -> HRESULT,
    stop: unsafe extern "win64" fn(This, u32, u32) -> HRESULT,
    submit_source_buffer:
        unsafe extern "win64" fn(This, *const XAUDIO2_BUFFER, *const XAUDIO2_BUFFER_WMA) -> HRESULT,
    flush_source_buffers: unsafe extern "win64" fn(This) -> HRESULT,
    discontinuity: unsafe extern "win64" fn(This) -> HRESULT,
    exit_loop: unsafe extern "win64" fn(This, u32) -> HRESULT,
    get_state: unsafe extern "win64" fn(This, *mut XAUDIO2_VOICE_STATE, u32),
    set_frequency_ratio: unsafe extern "win64" fn(This, f32, u32) -> HRESULT,
    get_frequency_ratio: unsafe extern "win64" fn(This, *mut f32),
    set_source_sample_rate: unsafe extern "win64" fn(This, u32) -> HRESULT,
}

static SOURCE_VOICE_VTABLE: SourceVoiceVtable = SourceVoiceVtable {
    base: VOICE_BASE_METHODS,
    start: source_start,
    stop: source_stop,
    submit_source_buffer: source_submit_source_buffer,
    flush_source_buffers: source_flush_source_buffers,
    discontinuity: source_discontinuity,
    exit_loop: source_exit_loop,
    get_state: source_get_state,
    set_frequency_ratio: source_set_frequency_ratio,
    get_frequency_ratio: source_get_frequency_ratio,
    set_source_sample_rate: source_set_source_sample_rate,
};

#[repr(C)]
struct MasteringVoiceVtable {
    base: VoiceVtable,
    get_channel_mask: unsafe extern "win64" fn(This, *mut u32) -> HRESULT,
}

static MASTERING_VOICE_VTABLE: MasteringVoiceVtable = MasteringVoiceVtable {
    base: VOICE_BASE_METHODS,
    get_channel_mask: mastering_get_channel_mask,
};

#[repr(C)]
struct SubmixVoiceVtable {
    base: VoiceVtable,
}

static SUBMIX_VOICE_VTABLE: SubmixVoiceVtable = SubmixVoiceVtable {
    base: VOICE_BASE_METHODS,
};

/// The shared `IXAudio2Voice` method table.
const VOICE_BASE_METHODS: VoiceVtable = VoiceVtable {
    query_interface: voice_query_interface,
    add_ref: voice_add_ref,
    release: voice_release,
    get_voice_details: voice_get_voice_details,
    set_output_voices: voice_set_output_voices,
    set_effect_chain: voice_set_effect_chain,
    enable_effect: voice_enable_effect,
    disable_effect: voice_disable_effect,
    get_effect_state: voice_get_effect_state,
    set_effect_parameters: voice_set_effect_parameters,
    get_effect_parameters: voice_get_effect_parameters,
    set_filter_parameters: voice_set_filter_parameters,
    get_filter_parameters: voice_get_filter_parameters,
    set_output_filter_parameters: voice_set_output_filter_parameters,
    get_output_filter_parameters: voice_get_output_filter_parameters,
    set_volume: voice_set_volume,
    get_volume: voice_get_volume,
    set_channel_volumes: voice_set_channel_volumes,
    get_channel_volumes: voice_get_channel_volumes,
    set_output_matrix: voice_set_output_matrix,
    get_output_matrix: voice_get_output_matrix,
    destroy_voice: voice_destroy,
};

unsafe extern "win64" fn voice_query_interface(
    this: This,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: writable out pointer checked above.
    unsafe { *ppv = core::ptr::null_mut() };
    // SAFETY: the caller passed a REFIID.
    let iid = unsafe { *riid };
    // The voice interfaces have no published IIDs (xaudio2.h defines none):
    // IUnknown is the only interface a voice answers.
    if iid == IID_IUNKNOWN {
        let object = unsafe { voice_of(this) };
        add_ref(&object.refs);
        // SAFETY: writable out pointer checked above.
        unsafe { *ppv = this };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn voice_add_ref(this: This) -> u32 {
    let object = unsafe { voice_of(this) };
    add_ref(&object.refs)
}

unsafe extern "win64" fn voice_release(this: This) -> u32 {
    let object = unsafe { voice_of(this) };
    // SAFETY: the refs field is in the object this interface points to.
    unsafe { release(&object.refs, this as *mut VoiceObject) }
}

unsafe extern "win64" fn voice_get_voice_details(this: This, details: *mut XAUDIO2_VOICE_DETAILS) {
    if details.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let value = XAUDIO2_VOICE_DETAILS {
        CreationFlags: state.creation_flags,
        ActiveFlags: 0,
        InputChannels: state.channels,
        InputSampleRate: state.sample_rate,
    };
    // SAFETY: the caller passed an out pointer.
    unsafe { details.write(value) };
}

unsafe extern "win64" fn voice_set_output_voices(
    this: This,
    sends: *const XAUDIO2_VOICE_SENDS,
) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    let mut targets = lock(&state.sends);
    targets.clear();
    if sends.is_null() {
        // NULL means the default: the first mastering voice.
        return S_OK;
    }
    // SAFETY: the caller passed a XAUDIO2_VOICE_SENDS.
    let list = unsafe { &*sends };
    if list.SendCount > 0 && list.pSends.is_null() {
        return E_INVALIDARG;
    }
    let descriptors: &[XAUDIO2_SEND_DESCRIPTOR] = if list.SendCount == 0 {
        &[]
    } else {
        // SAFETY: SendCount descriptors, as the structure promises.
        unsafe { core::slice::from_raw_parts(list.pSends, list.SendCount as usize) }
    };
    for descriptor in descriptors {
        if descriptor.pOutputVoice.is_null() {
            continue;
        }
        let target = unsafe { voice_of(descriptor.pOutputVoice) };
        targets.push(target.state.clone());
    }
    S_OK
}

unsafe extern "win64" fn voice_set_effect_chain(
    _this: This,
    _chain: *const XAUDIO2_EFFECT_CHAIN,
) -> HRESULT {
    // Effects are accepted but not processed.
    S_OK
}

unsafe extern "win64" fn voice_enable_effect(_this: This, _index: u32, _set: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn voice_disable_effect(_this: This, _index: u32, _set: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn voice_get_effect_state(this: This, _index: u32, enabled: *mut i32) {
    let _ = this;
    if !enabled.is_null() {
        // SAFETY: writable out pointer.
        unsafe { *enabled = 0 };
    }
}

unsafe extern "win64" fn voice_set_effect_parameters(
    this: This,
    _index: u32,
    parameters: *const c_void,
    _size: u32,
    _set: u32,
) -> HRESULT {
    let _ = this;
    if parameters.is_null() {
        return E_POINTER;
    }
    S_OK
}

unsafe extern "win64" fn voice_get_effect_parameters(
    this: This,
    _index: u32,
    parameters: *mut c_void,
    _size: u32,
) -> HRESULT {
    let _ = this;
    if parameters.is_null() {
        return E_POINTER;
    }
    // No effect parameters were ever stored.
    E_NOTIMPL
}

unsafe extern "win64" fn voice_set_filter_parameters(
    this: This,
    parameters: *const XAUDIO2_FILTER_PARAMETERS,
    _set: u32,
) -> HRESULT {
    if parameters.is_null() {
        return E_POINTER;
    }
    let state = &unsafe { voice_of(this) }.state;
    // SAFETY: the caller passed a XAUDIO2_FILTER_PARAMETERS.
    *lock(&state.filter) = unsafe { *parameters };
    S_OK
}

unsafe extern "win64" fn voice_get_filter_parameters(
    this: This,
    parameters: *mut XAUDIO2_FILTER_PARAMETERS,
) {
    if parameters.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let value = *lock(&state.filter);
    // SAFETY: the caller passed an out pointer.
    unsafe { parameters.write(value) };
}

unsafe extern "win64" fn voice_set_output_filter_parameters(
    this: This,
    destination: *mut c_void,
    parameters: *const XAUDIO2_FILTER_PARAMETERS,
    _set: u32,
) -> HRESULT {
    if parameters.is_null() {
        return E_POINTER;
    }
    let state = &unsafe { voice_of(this) }.state;
    let value = unsafe { *parameters };
    let key = destination_key(destination);
    let mut filters = lock(&state.output_filters);
    filters.retain(|(dest, _)| *dest != key);
    filters.push((key, value));
    S_OK
}

unsafe extern "win64" fn voice_get_output_filter_parameters(
    this: This,
    destination: *mut c_void,
    parameters: *mut XAUDIO2_FILTER_PARAMETERS,
) {
    if parameters.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let key = destination_key(destination);
    let value = lock(&state.output_filters)
        .iter()
        .find(|(dest, _)| *dest == key)
        .map(|(_, filter)| *filter)
        .unwrap_or_default();
    // SAFETY: the caller passed an out pointer.
    unsafe { parameters.write(value) };
}

unsafe extern "win64" fn voice_set_volume(this: This, volume: f32, _set: u32) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    for value in lock(&state.volume).iter_mut() {
        *value = volume;
    }
    S_OK
}

unsafe extern "win64" fn voice_get_volume(this: This, volume: *mut f32) {
    if volume.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let value = lock(&state.volume).first().copied().unwrap_or(1.0);
    // SAFETY: the caller passed an out pointer.
    unsafe { *volume = value };
}

unsafe extern "win64" fn voice_set_channel_volumes(
    this: This,
    channels: u32,
    volumes: *const f32,
    _set: u32,
) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    if channels != state.channels || volumes.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller passed `channels` floats, matching the voice.
    let values = unsafe { core::slice::from_raw_parts(volumes, channels as usize) };
    *lock(&state.volume) = values.to_vec();
    S_OK
}

unsafe extern "win64" fn voice_get_channel_volumes(this: This, channels: u32, volumes: *mut f32) {
    if volumes.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let stored = lock(&state.volume);
    let count = (channels as usize).min(stored.len());
    for index in 0..count {
        // SAFETY: the caller passed `channels` writable floats.
        unsafe { *volumes.add(index) = stored[index] };
    }
}

unsafe extern "win64" fn voice_set_output_matrix(
    this: This,
    destination: *mut c_void,
    source_channels: u32,
    destination_channels: u32,
    levels: *const f32,
    _set: u32,
) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    if source_channels != state.channels || levels.is_null() {
        return E_INVALIDARG;
    }
    let count = source_channels as usize * destination_channels as usize;
    if count == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the caller passed the matrix the counts describe.
    let values = unsafe { core::slice::from_raw_parts(levels, count) };
    let key = destination_key(destination);
    let mut matrices = lock(&state.matrix);
    matrices.retain(|entry| entry.destination != key);
    matrices.push(MatrixEntry {
        destination: key,
        source_channels: source_channels as usize,
        destination_channels: destination_channels as usize,
        levels: values.to_vec(),
    });
    S_OK
}

unsafe extern "win64" fn voice_get_output_matrix(
    this: This,
    destination: *mut c_void,
    source_channels: u32,
    destination_channels: u32,
    levels: *mut f32,
) {
    if levels.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let key = destination_key(destination);
    let stored = lock(&state.matrix)
        .iter()
        .find(|entry| {
            entry.destination == key
                && entry.source_channels == source_channels as usize
                && entry.destination_channels == destination_channels as usize
        })
        .map(|entry| entry.levels.clone())
        .unwrap_or_else(|| {
            default_matrix(source_channels as usize, destination_channels as usize)
        });
    for (index, value) in stored.iter().enumerate() {
        // SAFETY: the caller passed source*destination writable floats.
        unsafe { *levels.add(index) = *value };
    }
}

unsafe extern "win64" fn voice_destroy(this: This) {
    let object = unsafe { voice_of(this) };
    let state = &object.state;
    state.destroyed.store(true, Ordering::SeqCst);
    // The sink (and the ALSA device) is released now, not at the last COM
    // reference: `DestroyVoice` is how titles give a voice back.
    if let Some(mastering) = &state.mastering {
        lock(&mastering.sink).close();
    }
    if let Some(engine) = &state.engine {
        lock(&engine.voices).retain(|weak| {
            weak.upgrade()
                .map(|voice| !Arc::ptr_eq(&voice, state))
                .unwrap_or(false)
        });
        lock(&engine.mastering).retain(|weak| {
            weak.upgrade()
                .map(|voice| !Arc::ptr_eq(&voice, state))
                .unwrap_or(false)
        });
    }
}

unsafe extern "win64" fn mastering_get_channel_mask(
    this: This,
    mask: *mut u32,
) -> HRESULT {
    if mask.is_null() {
        return E_POINTER;
    }
    let state = &unsafe { voice_of(this) }.state;
    // SAFETY: writable out pointer checked above.
    unsafe { *mask = channel_mask(state.channels as u16) };
    S_OK
}

/// `WAVEFORMATEXTENSIBLE.dwChannelMask` for a channel count.
fn channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x4,  // center
        2 => 0x3,  // front left | right
        3 => 0x7,  // + center
        4 => 0x33, // front L/R | back L/R
        6 => 0x3F, // 5.1
        8 => 0x63F,
        n if n >= 32 => u32::MAX,
        n => (1u32 << n) - 1,
    }
}

// ---------------------------------------------------------------------
// IXAudio2SourceVoice's own methods.
// ---------------------------------------------------------------------

unsafe extern "win64" fn source_start(this: This, _flags: u32, _set: u32) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    if state.destroyed.load(Ordering::SeqCst) {
        return XAUDIO2_E_INVALID_CALL;
    }
    lock(&state.buffers).started = true;
    S_OK
}

unsafe extern "win64" fn source_stop(this: This, _flags: u32, _set: u32) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    lock(&state.buffers).started = false;
    S_OK
}

unsafe extern "win64" fn source_submit_source_buffer(
    this: This,
    buffer: *const XAUDIO2_BUFFER,
    _wma: *const XAUDIO2_BUFFER_WMA,
) -> HRESULT {
    if buffer.is_null() {
        return E_POINTER;
    }
    let state = &unsafe { voice_of(this) }.state;
    // SAFETY: the caller passed a XAUDIO2_BUFFER.
    let buffer = unsafe { &*buffer };
    if buffer.AudioBytes > 0 && buffer.pAudioData.is_null() {
        return E_INVALIDARG;
    }
    let Some(format) = *lock(&state.format) else {
        return XAUDIO2_E_INVALID_CALL;
    };
    // SAFETY: AudioBytes bytes at pAudioData, as the structure promises.
    let bytes = if buffer.AudioBytes == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(buffer.pAudioData, buffer.AudioBytes as usize) }
    };
    let data = format.decode(bytes);
    let channels = format.channels as usize;
    let frames = data.len().checked_div(channels).unwrap_or(0);
    let play_begin = (buffer.PlayBegin as usize).min(frames);
    let play_end = if buffer.PlayLength == 0 {
        frames
    } else {
        play_begin.saturating_add(buffer.PlayLength as usize).min(frames)
    };
    // An empty buffer is a legal end-of-stream marker; a region that asks
    // for samples but has none is not.
    if play_end < play_begin || (play_end == play_begin && frames > 0) {
        return E_INVALIDARG;
    }
    let loop_begin = (buffer.LoopBegin as usize).max(play_begin).min(play_end);
    let loop_end = if buffer.LoopLength == 0 {
        play_end
    } else {
        loop_begin.saturating_add(buffer.LoopLength as usize).min(play_end)
    };
    let loop_begin = if buffer.LoopCount == 0 { 0 } else { loop_begin };
    let loop_end = if buffer.LoopCount == 0 { 0 } else { loop_end };
    let queued = QueuedBuffer {
        data,
        channels,
        play_begin,
        play_end,
        loop_begin,
        loop_end,
        loop_count: buffer.LoopCount,
        loops_done: 0,
        context: buffer.pContext as usize,
        end_of_stream: buffer.Flags & XAUDIO2_END_OF_STREAM != 0,
    };
    let mut buffers = lock(&state.buffers);
    if buffers.queue.len() + usize::from(buffers.playing.is_some()) >= XAUDIO2_MAX_QUEUED_BUFFERS
    {
        return XAUDIO2_E_INVALID_CALL;
    }
    buffers.queue.push_back(queued);
    S_OK
}

unsafe extern "win64" fn source_flush_source_buffers(this: This) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    let mut buffers = lock(&state.buffers);
    buffers.queue.clear();
    buffers.playing = None;
    buffers.samples_played = 0;
    S_OK
}

unsafe extern "win64" fn source_discontinuity(this: This) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    let mut buffers = lock(&state.buffers);
    buffers.samples_played = 0;
    S_OK
}

unsafe extern "win64" fn source_exit_loop(this: This, _set: u32) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    lock(&state.buffers).exited_loop = true;
    S_OK
}

unsafe extern "win64" fn source_get_state(
    this: This,
    voice_state: *mut XAUDIO2_VOICE_STATE,
    flags: u32,
) {
    if voice_state.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let buffers = lock(&state.buffers);
    let queued = buffers.queue.len() + usize::from(buffers.playing.is_some());
    // The buffer being consumed, or the first one waiting: XAudio2 reports
    // the context of the buffer a caller would call "current".
    let context = buffers
        .playing
        .as_ref()
        .map(|playing| playing.buffer.context)
        .or_else(|| buffers.queue.front().map(|buffer| buffer.context))
        .map(|context| context as *mut c_void)
        .unwrap_or(core::ptr::null_mut());
    let samples = if flags & XAUDIO2_VOICE_NOSAMPLESPLAYED != 0 {
        0
    } else {
        buffers.samples_played
    };
    let value = XAUDIO2_VOICE_STATE {
        pCurrentBufferContext: context,
        BuffersQueued: queued as u32,
        SamplesPlayed: samples,
    };
    // SAFETY: the caller passed an out pointer.
    unsafe { voice_state.write(value) };
}

unsafe extern "win64" fn source_set_frequency_ratio(
    this: This,
    ratio: f32,
    _set: u32,
) -> HRESULT {
    let state = &unsafe { voice_of(this) }.state;
    let max = lock(&state.max_frequency_ratio);
    if !(XAUDIO2_MIN_FREQ_RATIO..=*max).contains(&ratio) {
        return E_INVALIDARG;
    }
    *lock(&state.frequency_ratio) = ratio;
    S_OK
}

unsafe extern "win64" fn source_get_frequency_ratio(this: This, ratio: *mut f32) {
    if ratio.is_null() {
        return;
    }
    let state = &unsafe { voice_of(this) }.state;
    let value = *lock(&state.frequency_ratio);
    // SAFETY: the caller passed an out pointer.
    unsafe { *ratio = value };
}

unsafe extern "win64" fn source_set_source_sample_rate(this: This, rate: u32) -> HRESULT {
    // Honoured as a no-op: the voice keeps its creation format (documented).
    let _ = this;
    let _ = rate;
    S_OK
}

// =====================================================================
// Exports.
// =====================================================================

/// A wide string at `text`, up to its NUL.
unsafe fn wide_name(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    while len < 4096 {
        // SAFETY: the caller passed a NUL-terminated wide string.
        if unsafe { *text.add(len) } == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: len units were read above and stop at the NUL.
    Some(String::from_utf16_lossy(unsafe {
        core::slice::from_raw_parts(text, len)
    }))
}

/// `XAudio2Create(IXAudio2 **ppXAudio2, UINT32 Flags, XAUDIO2_PROCESSOR)`.
///
/// Win64 ABI: RCX = out pointer, RDX = flags, R8 = processor.
///
/// # Safety
/// `xaudio2`, when not null, must be writable for one interface pointer.
pub unsafe extern "win64" fn XAudio2Create(
    xaudio2: *mut *mut c_void,
    _flags: u32,
    processor: u32,
) -> HRESULT {
    if xaudio2.is_null() {
        return E_POINTER;
    }
    let object = new_engine_object();
    // Remember the requested processor for IXAudio2Extension::GetProcessor.
    let engine = unsafe { engine_of(object) };
    engine.engine.processor.store(processor, Ordering::SeqCst);
    // SAFETY: writable out pointer checked above.
    unsafe { *xaudio2 = object };
    S_OK
}

/// `XAudio2CreateWithVersionInfo`: as [`XAudio2Create`], ignoring the
/// Windows version the caller was built against.
///
/// # Safety
/// As [`XAudio2Create`].
pub unsafe extern "win64" fn XAudio2CreateWithVersionInfo(
    xaudio2: *mut *mut c_void,
    flags: u32,
    processor: u32,
    _version: u32,
) -> HRESULT {
    // SAFETY: the arguments are the XAudio2Create ones plus the version.
    unsafe { XAudio2Create(xaudio2, flags, processor) }
}

/// The export table of the built-in `xaudio2_9.dll` pseudo module: the
/// names `GetProcAddress` resolves.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "XAudio2Create" => Some(XAudio2Create as *const () as usize),
        "XAudio2CreateWithVersionInfo" => Some(XAudio2CreateWithVersionInfo as *const () as usize),
        _ => None,
    }
}

/// Exports by ordinal: `xaudio2_9.dll` exports `XAudio2Create` as ordinal 1.
pub fn export_ordinal(ordinal: usize) -> Option<usize> {
    (ordinal == 1).then_some(XAudio2Create as *const () as usize)
}

/// What the tests need to look inside a mastering voice: the format it
/// opened and the frames the null sink captured.
pub mod testing {
    pub use crate::audio_sink::{Capture, SinkFormat, SinkKind};

    use super::*;

    /// The sink format of a mastering voice, if `voice` is one.
    ///
    /// # Safety
    /// `voice` must be an interface pointer from `CreateMasteringVoice`, or
    /// null.
    pub unsafe fn format(voice: *mut c_void) -> Option<SinkFormat> {
        if voice.is_null() {
            return None;
        }
        // SAFETY: the caller promises a mastering voice interface.
        let state = &unsafe { voice_of(voice) }.state;
        state.mastering.as_ref().map(|m| m.format)
    }

    /// The null sink capture of a mastering voice, if it plays into one.
    ///
    /// # Safety
    /// `voice` must be an interface pointer from `CreateMasteringVoice`, or
    /// null.
    pub unsafe fn capture(voice: *mut c_void) -> Option<Capture> {
        if voice.is_null() {
            return None;
        }
        // SAFETY: the caller promises a mastering voice interface.
        let state = &unsafe { voice_of(voice) }.state;
        state.mastering.as_ref().map(|m| m.capture.clone())
    }

    /// Which sink a mastering voice got.
    ///
    /// # Safety
    /// `voice` must be an interface pointer from `CreateMasteringVoice`, or
    /// null.
    pub unsafe fn sink_kind(voice: *mut c_void) -> Option<SinkKind> {
        if voice.is_null() {
            return None;
        }
        // SAFETY: the caller promises a mastering voice interface.
        let state = &unsafe { voice_of(voice) }.state;
        state.mastering.as_ref().map(|m| m.kind)
    }
}
