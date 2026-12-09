//! Audio output sinks: the real ALSA device, or a capturing null sink.
//!
//! The XAudio2 engine ([`crate::sys_xaudio2`]) mixes into interleaved `f32`
//! frames and hands them to an [`AudioSink`]. Two sinks exist:
//!
//! - [`AlsaSink`]: `libasound.so.2` loaded with `dlopen` (no build-time
//!   dependency, no new crate), only the six entry points a playback stream
//!   needs. The plug layer converts the float frames to whatever the device
//!   takes.
//! - [`NullSink`]: no device; it keeps the written frames in a [`Capture`]
//!   a test can wait on, and paces writes at the device period so the mixer
//!   runs at real time like it would on hardware.
//!
//! Opening the ALSA device can fail (no sound server in a container, no
//! card): [`open`] then logs once and returns the null sink, so audio never
//! takes the title down.

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::{Duration, Instant};

/// The format a sink plays: interleaved frames of `channels` `f32`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkFormat {
    pub sample_rate: u32,
    pub channels: u16,
    /// Frames per mixer pass (the device period).
    pub period_frames: u32,
}

impl SinkFormat {
    /// What a mastering voice with no explicit format gets: 48 kHz stereo,
    /// 10 ms periods.
    pub const DEFAULT: Self = Self {
        sample_rate: 48_000,
        channels: 2,
        period_frames: 480,
    };

    /// The format at an explicit rate and channel count, keeping the 10 ms
    /// period (rounded to at least one frame). Zero means the default.
    pub fn new(sample_rate: u32, channels: u16) -> Self {
        let sample_rate = if sample_rate == 0 {
            Self::DEFAULT.sample_rate
        } else {
            sample_rate
        };
        let channels = if channels == 0 {
            Self::DEFAULT.channels
        } else {
            channels
        };
        Self {
            sample_rate,
            channels,
            period_frames: (sample_rate / 100).max(1),
        }
    }

    /// How long one period takes.
    pub fn period(&self) -> Duration {
        Duration::from_secs_f64(self.period_frames as f64 / self.sample_rate as f64)
    }

    /// Interleaved values in one period.
    pub fn period_samples(&self) -> usize {
        self.period_frames as usize * self.channels as usize
    }
}

/// Why a sink write failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkError {
    /// The underlying code (a negative ALSA errno, or `-1` for a wrong
    /// period length).
    pub code: i32,
}

impl SinkError {
    pub const fn new(code: i32) -> Self {
        Self { code }
    }
}

/// Where the engine's mixed frames go.
///
/// `write` takes exactly one period (`format().period_samples()` values,
/// interleaved) and finishes when the device (or the null sink's clock) has
/// consumed it, so the mixer thread runs at the device's pace.
pub trait AudioSink: Send {
    fn write(&mut self, samples: &[f32]) -> Result<(), SinkError>;
    /// Plays out what is buffered and releases the device.
    fn close(&mut self);
}

/// The frames a [`NullSink`] received, shared with the test that waits on
/// them.
///
/// Each `write` appends one period and bumps [`periods`](Self::periods);
/// [`wait_periods`](Self::wait_periods) waits for a count with a timeout.
#[derive(Clone, Default)]
pub struct Capture {
    shared: Arc<CaptureShared>,
}

#[derive(Default)]
struct CaptureShared {
    state: Mutex<CaptureState>,
    ready: Condvar,
}

#[derive(Default)]
struct CaptureState {
    samples: Vec<f32>,
    periods: usize,
}

impl Capture {
    fn push(&self, samples: &[f32]) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.samples.extend_from_slice(samples);
        state.periods += 1;
        self.shared.ready.notify_all();
    }

    /// Periods written so far.
    pub fn periods(&self) -> usize {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner()).periods
    }

    /// Interleaved values written so far.
    pub fn sample_count(&self) -> usize {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .samples
            .len()
    }

    /// Takes everything written so far, leaving the capture empty.
    pub fn take(&self) -> Vec<f32> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.periods = 0;
        core::mem::take(&mut state.samples)
    }

    /// Blocks until at least `periods` periods were written (or the timeout
    /// passes); returns whether they arrived.
    pub fn wait_periods(&self, periods: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.periods < periods {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .shared
                .ready
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            state = next;
        }
        true
    }
}

/// A sink with no device behind it: writes are captured and paced at the
/// period, so time passes exactly as on hardware.
pub struct NullSink {
    format: SinkFormat,
    capture: Capture,
}

impl NullSink {
    /// A pacing null sink with a fresh capture.
    pub fn new(format: SinkFormat) -> Self {
        Self {
            format,
            capture: Capture::default(),
        }
    }

    /// The capture the written frames land in.
    pub fn capture(&self) -> Capture {
        self.capture.clone()
    }
}

impl AudioSink for NullSink {
    fn write(&mut self, samples: &[f32]) -> Result<(), SinkError> {
        if samples.len() != self.format.period_samples() {
            return Err(SinkError::new(-1));
        }
        self.capture.push(samples);
        // A real device consumes the period over its duration; the null
        // sink does the same in wall-clock time so the mixer does not
        // free-run.
        std::thread::sleep(self.format.period());
        Ok(())
    }

    fn close(&mut self) {}
}

/// The `libasound` entry points used, loaded at run time.
mod alsa {
    use super::*;

    // The library handle is never closed: it stays loaded for the process,
    // as libasound is when linked normally.

    pub const SND_PCM_STREAM_PLAYBACK: c_int = 0;
    pub const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
    pub const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;

    pub type PcmOpen = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
    pub type PcmSetParams =
        unsafe extern "C" fn(*mut c_void, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
    pub type PcmWritei = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> isize;
    pub type PcmRecover = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
    pub type PcmDrain = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub type PcmClose = unsafe extern "C" fn(*mut c_void) -> c_int;

    /// The six functions; plain function pointers, so the struct is
    /// `Send`/`Sync` as any pointer to code is.
    pub struct Functions {
        pub open: PcmOpen,
        pub set_params: PcmSetParams,
        pub writei: PcmWritei,
        pub recover: PcmRecover,
        pub drain: PcmDrain,
        pub close: PcmClose,
    }

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    const RTLD_NOW: c_int = 2;

    /// Loads the library once and reads the six symbols.
    pub fn functions() -> Option<&'static Functions> {
        static FUNCTIONS: std::sync::OnceLock<Option<Functions>> = std::sync::OnceLock::new();
        FUNCTIONS
            .get_or_init(|| {
                // SAFETY: a NUL-terminated library name and a plain flag.
                let handle = unsafe { dlopen(c"libasound.so.2".as_ptr(), RTLD_NOW) };
                if handle.is_null() {
                    return None;
                }
                macro_rules! symbol {
                    ($name:literal, $ty:ty) => {{
                        // SAFETY: a loaded handle and a NUL-terminated name.
                        let address = unsafe { dlsym(handle, concat!($name, "\0").as_ptr().cast()) };
                        if address.is_null() {
                            return None;
                        }
                        // SAFETY: the symbol has the C prototype named above.
                        unsafe { core::mem::transmute::<*mut c_void, $ty>(address) }
                    }};
                }
                Some(Functions {
                    open: symbol!("snd_pcm_open", PcmOpen),
                    set_params: symbol!("snd_pcm_set_params", PcmSetParams),
                    writei: symbol!("snd_pcm_writei", PcmWritei),
                    recover: symbol!("snd_pcm_recover", PcmRecover),
                    drain: symbol!("snd_pcm_drain", PcmDrain),
                    close: symbol!("snd_pcm_close", PcmClose),
                })
            })
            .as_ref()
    }
}

/// A playback stream on the default ALSA device.
pub struct AlsaSink {
    pcm: *mut c_void,
    functions: &'static alsa::Functions,
    format: SinkFormat,
}

// The PCM handle is only used by the sink's own thread through `&mut self`.
unsafe impl Send for AlsaSink {}

impl AlsaSink {
    /// Opens the default device for `format`, or `None` when ALSA (or the
    /// device) is not usable.
    pub fn open(format: SinkFormat) -> Option<Self> {
        let functions = alsa::functions()?;
        let mut pcm = core::ptr::null_mut();
        // SAFETY: an out pointer and the conventional device name.
        let code = unsafe {
            (functions.open)(
                &mut pcm,
                c"default".as_ptr(),
                alsa::SND_PCM_STREAM_PLAYBACK,
                0,
            )
        };
        if code < 0 || pcm.is_null() {
            return None;
        }
        // 10 ms periods, 4 of them buffered: the latency the mixer paces by.
        let latency = (format.period_frames as u64 * 4 * 1_000_000 / format.sample_rate as u64)
            .min(u32::MAX as u64) as u32;
        // SAFETY: an open PCM handle and a supported format.
        let code = unsafe {
            (functions.set_params)(
                pcm,
                alsa::SND_PCM_FORMAT_FLOAT_LE,
                alsa::SND_PCM_ACCESS_RW_INTERLEAVED,
                format.channels as c_uint,
                format.sample_rate,
                1,
                latency,
            )
        };
        if code < 0 {
            // SAFETY: the handle opened above.
            unsafe { (functions.close)(pcm) };
            return None;
        }
        Some(Self {
            pcm,
            functions,
            format,
        })
    }
}

impl AudioSink for AlsaSink {
    fn write(&mut self, samples: &[f32]) -> Result<(), SinkError> {
        if self.pcm.is_null() || samples.len() != self.format.period_samples() {
            return Err(SinkError::new(-1));
        }
        let mut left = self.format.period_frames as usize;
        let mut offset = 0usize;
        // One recovery per period: an underrun after a stall is expected, a
        // stream that keeps failing is given back to the caller.
        let mut recovered = false;
        while left > 0 {
            // SAFETY: an open PCM handle and a period-sized interleaved
            // buffer; the offset stays inside it.
            let written = unsafe {
                (self.functions.writei)(self.pcm, samples.as_ptr().add(offset).cast(), left)
            };
            if written < 0 {
                let code = written as i32;
                if recovered {
                    return Err(SinkError::new(code));
                }
                recovered = true;
                // SAFETY: an open PCM handle.
                if unsafe { (self.functions.recover)(self.pcm, code, 1) } < 0 {
                    return Err(SinkError::new(code));
                }
                continue;
            }
            let written = written as usize;
            if written == 0 {
                return Err(SinkError::new(-1));
            }
            recovered = false;
            offset += written * self.format.channels as usize;
            left -= written;
        }
        Ok(())
    }

    fn close(&mut self) {
        if self.pcm.is_null() {
            return;
        }
        // SAFETY: the handle is open until the null store below.
        unsafe {
            (self.functions.drain)(self.pcm);
            (self.functions.close)(self.pcm);
        }
        self.pcm = core::ptr::null_mut();
    }
}

impl Drop for AlsaSink {
    fn drop(&mut self) {
        self.close();
    }
}

/// Which sink [`open`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkKind {
    Alsa,
    Null,
}

/// A sink for `format`: ALSA when the device opens, the pacing null sink
/// otherwise. The capture is always returned; only the null sink writes to
/// it.
pub fn open(format: SinkFormat) -> (Box<dyn AudioSink>, SinkKind, Capture) {
    match AlsaSink::open(format) {
        Some(sink) => (Box::new(sink), SinkKind::Alsa, Capture::default()),
        None => {
            warn_once();
            let (sink, capture) = null(format);
            (sink, SinkKind::Null, capture)
        }
    }
}

/// The null sink alone, for tests and for a `L"null"` device request.
pub fn null(format: SinkFormat) -> (Box<dyn AudioSink>, Capture) {
    let sink = NullSink::new(format);
    let capture = sink.capture();
    (Box::new(sink), capture)
}

fn warn_once() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        eprintln!("larp-winapi: audio: no ALSA playback device, mixing to a silent null sink");
    });
}
