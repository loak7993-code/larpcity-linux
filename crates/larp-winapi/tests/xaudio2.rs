#![cfg(not(windows))]

//! XAudio2 through the facade: the host-DLL lookup path, the win64 COM ABI,
//! and the mixer's measured output.
//!
//! Every call here goes through the same two steps title code uses:
//! `LoadLibraryA("xaudio2_9.dll")` + `GetProcAddress("XAudio2Create")`, then
//! virtual calls through the returned interface pointer. The mastering
//! voices use the `L"null"` device, so the tests are deterministic and need
//! no sound card; the null sink still paces at the device period, so buffer
//! timing is real.

use std::ffi::c_void;
use std::ptr;
use std::time::{Duration, Instant};

use larp_winapi::Win32::Media::Audio::XAudio2::testing;
use larp_winapi::Win32::Media::Audio::XAudio2::{
    E_NOINTERFACE, GUID, IID_IUNKNOWN, IID_IXAUDIO2, S_OK, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM,
    WAVEFORMATEX, XAUDIO2_BUFFER, XAUDIO2_VOICE_STATE,
};
use larp_winapi::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

// ---------------------------------------------------------------------
// Vtable plumbing, as a title's C headers would lay it out.
// ---------------------------------------------------------------------

/// The address of vtable entry `index` of the interface at `this`.
unsafe fn entry(this: *mut c_void, index: usize) -> usize {
    // SAFETY: every COM pointer starts with its vtable pointer.
    let vtable = unsafe { *(this as *const *const usize) };
    // SAFETY: the vtable has at least the entries this test names.
    unsafe { *vtable.add(index) }
}

/// Vtable entry `index` as a function pointer of type `F`.
unsafe fn call<F: Copy>(this: *mut c_void, index: usize) -> F {
    let address = unsafe { entry(this, index) };
    // SAFETY: `F` is the entry's real prototype (8-byte pointer).
    unsafe { std::mem::transmute_copy(&address) }
}

// Engine (IXAudio2) slots.
const ENGINE_QI: usize = 0;
const ENGINE_ADD_REF: usize = 1;
const ENGINE_RELEASE: usize = 2;
const ENGINE_CREATE_SOURCE: usize = 5;
const ENGINE_CREATE_MASTERING: usize = 7;

// Voice slots shared by every voice interface.
const VOICE_QI: usize = 0;
const VOICE_ADD_REF: usize = 1;
const VOICE_RELEASE: usize = 2;
const VOICE_SET_VOLUME: usize = 15;
const VOICE_SET_CHANNEL_VOLUMES: usize = 17;
const VOICE_DESTROY: usize = 21;

// Source voice slots after the voice base.
const SOURCE_START: usize = 22;
const SOURCE_STOP: usize = 23;
const SOURCE_SUBMIT: usize = 24;
const SOURCE_FLUSH: usize = 25;
const SOURCE_GET_STATE: usize = 28;
const SOURCE_SET_FREQUENCY_RATIO: usize = 29;
const SOURCE_GET_FREQUENCY_RATIO: usize = 30;

// Mastering voice slot after the voice base.
const MASTERING_GET_CHANNEL_MASK: usize = 22;

type QueryInterface = unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32;
type AddRef = unsafe extern "win64" fn(*mut c_void) -> u32;
type Release = unsafe extern "win64" fn(*mut c_void) -> u32;
type CreateEngine = unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32;
type CreateSourceVoice = unsafe extern "win64" fn(
    *mut c_void,
    *mut *mut c_void,
    *const WAVEFORMATEX,
    u32,
    f32,
    *mut c_void,
    *const c_void,
    *const c_void,
) -> i32;
type CreateMasteringVoice = unsafe extern "win64" fn(
    *mut c_void,
    *mut *mut c_void,
    u32,
    u32,
    u32,
    *const u16,
    *const c_void,
    u32,
) -> i32;
type SetVolume = unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32;
type SetChannelVolumes = unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32;
type DestroyVoice = unsafe extern "win64" fn(*mut c_void);
type Start = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
type Stop = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
type SubmitSourceBuffer =
    unsafe extern "win64" fn(*mut c_void, *const XAUDIO2_BUFFER, *const c_void) -> i32;
type FlushSourceBuffers = unsafe extern "win64" fn(*mut c_void) -> i32;
type GetState = unsafe extern "win64" fn(*mut c_void, *mut XAUDIO2_VOICE_STATE, u32);
type SetFrequencyRatio = unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32;
type GetFrequencyRatio = unsafe extern "win64" fn(*mut c_void, *mut f32);
type GetChannelMask = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

// ---------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------

/// `XAudio2Create` from the built-in `xaudio2_9.dll`, as the title gets it.
fn create_engine() -> *mut c_void {
    // SAFETY: the literal is NUL-terminated.
    let module = unsafe { LoadLibraryA(c"xaudio2_9.dll".as_ptr().cast()) };
    assert!(!module.is_null(), "xaudio2_9.dll is a built-in module");
    // SAFETY: the literal is NUL-terminated and the module is loaded.
    let procedure = unsafe { GetProcAddress(module, c"XAudio2Create".as_ptr().cast()) }
        .expect("XAudio2Create is exported");
    // SAFETY: XAudio2Create's prototype is the CreateEngine one.
    let create: CreateEngine = unsafe { std::mem::transmute(procedure) };
    let mut engine = ptr::null_mut();
    // SAFETY: a writable out pointer.
    let hr = unsafe { create(&mut engine, 0, 1) };
    assert_eq!(hr, S_OK, "XAudio2Create");
    assert!(!engine.is_null());
    engine
}

/// A mastering voice on the null sink, at `channels`/`rate` (0 = default).
fn create_mastering(engine: *mut c_void, channels: u32, rate: u32) -> *mut c_void {
    // SAFETY: the engine pointer is a live IXAudio2.
    let create: CreateMasteringVoice = unsafe { call(engine, ENGINE_CREATE_MASTERING) };
    let device: Vec<u16> = "null\0".encode_utf16().collect();
    let mut voice = ptr::null_mut();
    // SAFETY: writable out pointer; L"null" selects the capturing sink.
    let hr = unsafe {
        create(
            engine,
            &mut voice,
            channels,
            rate,
            0,
            device.as_ptr(),
            ptr::null(),
            0,
        )
    };
    assert_eq!(hr, S_OK, "CreateMasteringVoice");
    assert!(!voice.is_null());
    voice
}

fn wave_format(channels: u16, rate: u32, tag: u16, bits: u16) -> WAVEFORMATEX {
    WAVEFORMATEX {
        wFormatTag: tag,
        nChannels: channels,
        nSamplesPerSec: rate,
        nAvgBytesPerSec: rate * channels as u32 * (bits as u32 / 8),
        nBlockAlign: channels * (bits / 8),
        wBitsPerSample: bits,
        cbSize: 0,
    }
}

/// A source voice with `format`, created the way a title does it.
fn create_source(engine: *mut c_void, format: &WAVEFORMATEX) -> *mut c_void {
    // SAFETY: the engine pointer is a live IXAudio2.
    let create: CreateSourceVoice = unsafe { call(engine, ENGINE_CREATE_SOURCE) };
    let mut voice = ptr::null_mut();
    // SAFETY: writable out pointer and a valid format.
    let hr = unsafe {
        create(
            engine,
            &mut voice,
            format,
            0,
            2.0,
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
        )
    };
    assert_eq!(hr, S_OK, "CreateSourceVoice");
    assert!(!voice.is_null());
    voice
}

fn submit(voice: *mut c_void, samples: &[f32], context: *mut c_void) -> i32 {
    let buffer = XAUDIO2_BUFFER {
        Flags: 0,
        AudioBytes: (samples.len() * 4) as u32,
        pAudioData: samples.as_ptr().cast(),
        PlayBegin: 0,
        PlayLength: 0,
        LoopBegin: 0,
        LoopLength: 0,
        LoopCount: 0,
        pContext: context,
    };
    let submit: SubmitSourceBuffer = unsafe { call(voice, SOURCE_SUBMIT) };
    // SAFETY: a valid buffer; the facade copies it before returning.
    unsafe { submit(voice, &buffer, ptr::null()) }
}

fn start(voice: *mut c_void) -> i32 {
    let start: Start = unsafe { call(voice, SOURCE_START) };
    // SAFETY: a live source voice.
    unsafe { start(voice, 0, 0) }
}

fn state(voice: *mut c_void) -> XAUDIO2_VOICE_STATE {
    let get_state: GetState = unsafe { call(voice, SOURCE_GET_STATE) };
    let mut state = XAUDIO2_VOICE_STATE::default();
    // SAFETY: a live source voice and a writable out pointer.
    unsafe { get_state(voice, &mut state, 0) };
    state
}

fn release(object: *mut c_void) {
    // Release is slot 2 on every COM interface here.
    let release: Release = unsafe { call(object, 2) };
    // SAFETY: a live COM object.
    unsafe { release(object) };
}

fn destroy(voice: *mut c_void) {
    let destroy: DestroyVoice = unsafe { call(voice, VOICE_DESTROY) };
    // SAFETY: a live voice.
    unsafe { destroy(voice) };
}

/// A 1000 Hz sine at `rate`, `frames` frames, mono.
fn sine(frames: usize, rate: u32) -> Vec<f32> {
    (0..frames)
        .map(|n| (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / rate as f32).sin())
        .collect()
}

// ---------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------

#[test]
fn the_host_dll_path_exports_xaudio2_create() {
    // SAFETY: NUL-terminated literals.
    let module = unsafe { LoadLibraryA(c"xaudio2_9.dll".as_ptr().cast()) };
    assert!(!module.is_null());
    // SAFETY: as above.
    let by_name = unsafe { GetProcAddress(module, c"XAudio2Create".as_ptr().cast()) };
    assert!(by_name.is_some(), "XAudio2Create by name");
    // SAFETY: as above.
    let by_ordinal = unsafe { GetProcAddress(module, std::ptr::without_provenance::<u8>(1)) };
    assert!(by_ordinal.is_some(), "XAudio2Create by ordinal 1");
    assert_eq!(by_name.map(|f| f as usize), by_ordinal.map(|f| f as usize));
    // SAFETY: as above.
    assert!(unsafe { GetProcAddress(module, c"NoSuchExport".as_ptr().cast()) }.is_none());
    // The module handle is the same one GetModuleHandleW gives.
    // SAFETY: as above.
    let handle = unsafe {
        larp_winapi::Win32::System::LibraryLoader::GetModuleHandleW(
            "xaudio2_9.dll\0".encode_utf16().collect::<Vec<_>>().as_ptr(),
        )
    };
    assert_eq!(handle, module);
}

#[test]
fn the_default_device_path_never_fails_the_title() {
    // No L"null" here: the real device is tried, and when there is none
    // (or ALSA is missing) the sink falls back to null instead of failing.
    let engine = create_engine();
    let create: CreateMasteringVoice = unsafe { call(engine, ENGINE_CREATE_MASTERING) };
    let device: Vec<u16> = "default\0".encode_utf16().collect();
    let mut voice = ptr::null_mut();
    // SAFETY: writable out pointer and a wide device name.
    let hr = unsafe {
        create(
            engine,
            &mut voice,
            0,
            0,
            0,
            device.as_ptr(),
            ptr::null(),
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!voice.is_null());
    // SAFETY: a live mastering voice.
    let kind = unsafe { testing::sink_kind(voice) };
    println!("default device sink: {kind:?}");
    assert!(matches!(
        kind,
        Some(testing::SinkKind::Alsa) | Some(testing::SinkKind::Null)
    ));
    destroy(voice);
    release(voice);
    release(engine);
}

#[test]
fn the_legacy_28_view_reports_one_device() {
    use larp_winapi::Win32::Media::Audio::XAudio2::{IID_IXAUDIO2_28, XAUDIO2_DEVICE_DETAILS};

    let engine = create_engine();
    let qi: QueryInterface = unsafe { call(engine, ENGINE_QI) };
    let mut legacy = ptr::null_mut();
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { qi(engine, &IID_IXAUDIO2_28, &mut legacy) }, S_OK);
    assert!(!legacy.is_null());

    // The 2.8 vtable: 3 Initialize, 4 GetDeviceCount, 5 GetDeviceDetails.
    let initialize: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
        unsafe { call(legacy, 3) };
    // SAFETY: a live legacy interface.
    assert_eq!(unsafe { initialize(legacy, 0, 1) }, S_OK);
    let count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 = unsafe { call(legacy, 4) };
    let mut devices = 0u32;
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { count(legacy, &mut devices) }, S_OK);
    assert_eq!(devices, 1);
    let details: unsafe extern "win64" fn(*mut c_void, u32, *mut XAUDIO2_DEVICE_DETAILS) -> i32 =
        unsafe { call(legacy, 5) };
    let mut info = XAUDIO2_DEVICE_DETAILS::default();
    // SAFETY: a writable details pointer.
    assert_eq!(unsafe { details(legacy, 0, &mut info) }, S_OK);
    let channels = info.OutputFormat.Format.nChannels;
    let rate = info.OutputFormat.Format.nSamplesPerSec;
    assert_eq!(channels, 2);
    assert_eq!(rate, 48_000);
    // A second device does not exist.
    // SAFETY: as above.
    assert_ne!(unsafe { details(legacy, 1, &mut info) }, S_OK);

    let release_legacy: Release = unsafe { call(legacy, 2) };
    let release_engine: Release = unsafe { call(engine, 2) };
    // SAFETY: the legacy view and then the base interface share one count.
    assert_eq!(unsafe { release_legacy(legacy) }, 1);
    // SAFETY: the last reference.
    assert_eq!(unsafe { release_engine(engine) }, 0);
}

#[test]
fn query_interface_and_reference_counting() {
    let engine = create_engine();
    let qi: QueryInterface = unsafe { call(engine, ENGINE_QI) };
    let add_ref: AddRef = unsafe { call(engine, ENGINE_ADD_REF) };
    let release: Release = unsafe { call(engine, ENGINE_RELEASE) };
    // SAFETY: live engine interface.
    assert_eq!(unsafe { add_ref(engine) }, 2);
    let mut unknown = ptr::null_mut();
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { qi(engine, &IID_IUNKNOWN, &mut unknown) }, S_OK);
    assert_eq!(unknown, engine, "IUnknown is the same object");
    let mut xaudio2 = ptr::null_mut();
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { qi(engine, &IID_IXAUDIO2, &mut xaudio2) }, S_OK);
    assert_eq!(xaudio2, engine);
    let bogus = GUID {
        data1: 0xDEAD_BEEF,
        data2: 0x1234,
        data3: 0x5678,
        data4: [0; 8],
    };
    let mut none = engine;
    // SAFETY: writable out pointer.
    assert_eq!(
        unsafe { qi(engine, &bogus, &mut none) },
        E_NOINTERFACE
    );
    assert!(none.is_null(), "a failed query clears the out pointer");
    // One initial + two successful queries.
    // SAFETY: live engine interface.
    assert_eq!(unsafe { release(engine) }, 3);
    // SAFETY: as above.
    assert_eq!(unsafe { release(engine) }, 2);
    // SAFETY: as above.
    assert_eq!(unsafe { release(engine) }, 1);
    // SAFETY: the last reference.
    assert_eq!(unsafe { release(engine) }, 0);
}

#[test]
fn a_sine_is_mixed_to_the_null_sink() {
    let engine = create_engine();
    let mastering = create_mastering(engine, 0, 0);
    // SAFETY: a live mastering voice.
    let format = unsafe { testing::format(mastering) }.expect("a mastering format");
    assert_eq!(format.channels, 2);
    assert_eq!(format.sample_rate, 48_000);
    // SAFETY: a live mastering voice on the null sink.
    let capture = unsafe { testing::capture(mastering) }.expect("a null capture");
    assert_eq!(unsafe { testing::sink_kind(mastering) }, Some(testing::SinkKind::Null));

    let wav = wave_format(1, 48_000, WAVE_FORMAT_IEEE_FLOAT, 32);
    let source = create_source(engine, &wav);
    let samples = sine(9600, 48_000); // 200 ms
    assert_eq!(submit(source, &samples, ptr::null_mut()), S_OK);
    // Everything captured before the start is silence; the first period
    // after it may be partial, so the analysis uses the settled ones.
    let _ = capture.take();
    assert_eq!(start(source), S_OK);

    assert!(
        capture.wait_periods(12, Duration::from_secs(5)),
        "the mixer produced 12 periods"
    );
    let captured = capture.take();
    let period = format.period_samples();
    // Periods 2..=11: ten full periods, each exactly ten 1000 Hz cycles.
    let settled = &captured[2 * period..12 * period];
    let left: Vec<f32> = settled.chunks_exact(2).map(|frame| frame[0]).collect();
    // Mono spreads to both channels.
    for frame in settled.chunks_exact(2) {
        assert_eq!(frame[0], frame[1]);
    }
    let peak = left.iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()));
    let rms = (left.iter().map(|sample| sample * sample).sum::<f32>() / left.len() as f32).sqrt();
    println!("sine: {} frames, peak {peak:.4}, rms {rms:.4}", left.len());
    assert!((peak - 1.0).abs() < 0.02, "peak {peak}");
    assert!((rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.02, "rms {rms}");

    destroy(source);
    release(source);
    destroy(mastering);
    release(mastering);
    release(engine);
}

#[test]
fn two_voices_at_different_volumes_mix() {
    let engine = create_engine();
    let mastering = create_mastering(engine, 0, 0);
    // SAFETY: a live mastering voice on the null sink.
    let capture = unsafe { testing::capture(mastering) }.expect("a null capture");
    let wav = wave_format(1, 48_000, WAVE_FORMAT_IEEE_FLOAT, 32);
    let a = create_source(engine, &wav);
    let b = create_source(engine, &wav);
    // Long constant buffers: every period is the same, so which period is
    // measured does not matter.
    let dc = |value: f32| vec![value; 24_000];
    assert_eq!(submit(a, &dc(0.25), ptr::null_mut()), S_OK);
    assert_eq!(submit(b, &dc(0.25), ptr::null_mut()), S_OK);
    let set_volume: SetVolume = unsafe { call(b, VOICE_SET_VOLUME) };
    // SAFETY: a live source voice.
    assert_eq!(unsafe { set_volume(b, 0.5, 0) }, S_OK);
    let _ = capture.take();
    assert_eq!(start(a), S_OK);
    assert_eq!(start(b), S_OK);

    assert!(capture.wait_periods(3, Duration::from_secs(5)));
    let first = capture.take();
    let expected = 0.25 + 0.25 * 0.5;
    let last_period = &first[first.len() - 960..];
    for (index, sample) in last_period.iter().enumerate() {
        assert!(
            (sample - expected).abs() < 1e-6,
            "sample {index}: {sample} != {expected}"
        );
    }
    println!("two voices: {} samples at {expected}", last_period.len());

    // The per-channel volume of b scales it further: 0.25 * 0.25.
    let set_channels: SetChannelVolumes = unsafe { call(b, VOICE_SET_CHANNEL_VOLUMES) };
    // SAFETY: one channel, one level.
    assert_eq!(unsafe { set_channels(b, 1, [0.25f32].as_ptr(), 0) }, S_OK);
    assert!(capture.wait_periods(3, Duration::from_secs(5)));
    let second = capture.take();
    let expected = 0.25 + 0.25 * 0.25;
    let last_period = &second[second.len() - 960..];
    for sample in last_period {
        assert!((sample - expected).abs() < 1e-6, "{sample} != {expected}");
    }

    destroy(a);
    release(a);
    destroy(b);
    release(b);
    destroy(mastering);
    release(mastering);
    release(engine);
}

#[test]
fn get_state_reports_buffers_finished() {
    let engine = create_engine();
    let mastering = create_mastering(engine, 0, 0);
    let wav = wave_format(1, 48_000, WAVE_FORMAT_IEEE_FLOAT, 32);
    let source = create_source(engine, &wav);
    let marker = 0x1234usize as *mut c_void;
    let samples = vec![0.1f32; 2400]; // 50 ms
    assert_eq!(submit(source, &samples, marker), S_OK);
    let queued = state(source);
    assert_eq!(queued.BuffersQueued, 1);
    assert_eq!(queued.pCurrentBufferContext, marker);
    assert_eq!(start(source), S_OK);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut last = state(source);
    while last.BuffersQueued != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
        last = state(source);
    }
    println!(
        "state after 2400 frames: queued {}, played {}",
        last.BuffersQueued, last.SamplesPlayed
    );
    assert_eq!(last.BuffersQueued, 0, "buffers finished");
    assert!(last.pCurrentBufferContext.is_null());
    assert_eq!(last.SamplesPlayed, 2400, "every frame was played");

    destroy(source);
    release(source);
    destroy(mastering);
    release(mastering);
    release(engine);
}

#[test]
fn pcm16_is_converted_and_resampled() {
    let engine = create_engine();
    // A 24 kHz mastering voice: the 48 kHz source needs the linear
    // resampler.
    let mastering = create_mastering(engine, 0, 24_000);
    // SAFETY: a live mastering voice.
    let format = unsafe { testing::format(mastering) }.expect("a mastering format");
    assert_eq!(format.sample_rate, 24_000);
    let capture = unsafe { testing::capture(mastering) }.expect("a null capture");
    let wav = wave_format(1, 48_000, WAVE_FORMAT_PCM, 16);
    let source = create_source(engine, &wav);
    // A full-scale DC of 0.5 in 16-bit PCM.
    let pcm: Vec<i16> = vec![16384; 4800];
    let bytes: Vec<u8> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
    let buffer = XAUDIO2_BUFFER {
        Flags: 0,
        AudioBytes: bytes.len() as u32,
        pAudioData: bytes.as_ptr(),
        PlayBegin: 0,
        PlayLength: 0,
        LoopBegin: 0,
        LoopLength: 0,
        LoopCount: 0,
        pContext: ptr::null_mut(),
    };
    let submit: SubmitSourceBuffer = unsafe { call(source, SOURCE_SUBMIT) };
    // SAFETY: a valid buffer; it is copied before returning.
    assert_eq!(unsafe { submit(source, &buffer, ptr::null()) }, S_OK);
    let _ = capture.take();
    assert_eq!(start(source), S_OK);
    assert!(capture.wait_periods(2, Duration::from_secs(5)));
    let captured = capture.take();
    for sample in &captured {
        // 16384 / 32768 = 0.5, within a hair of the linear interpolation.
        assert!((sample - 0.5).abs() < 1e-6, "{sample} != 0.5");
    }
    println!("pcm16 at 48k -> 24k: {} samples at 0.5", captured.len());

    destroy(source);
    release(source);
    destroy(mastering);
    release(mastering);
    release(engine);
}

#[test]
fn source_voice_controls() {
    let engine = create_engine();
    let mastering = create_mastering(engine, 0, 0);
    let wav = wave_format(2, 48_000, WAVE_FORMAT_IEEE_FLOAT, 32);
    let source = create_source(engine, &wav);

    let get_ratio: GetFrequencyRatio = unsafe { call(source, SOURCE_GET_FREQUENCY_RATIO) };
    let set_ratio: SetFrequencyRatio = unsafe { call(source, SOURCE_SET_FREQUENCY_RATIO) };
    let mut ratio = 0.0f32;
    // SAFETY: writable out pointer.
    unsafe { get_ratio(source, &mut ratio) };
    assert_eq!(ratio, 1.0);
    // SAFETY: a live source voice; the max ratio is 2.0.
    assert_eq!(unsafe { set_ratio(source, 1.5, 0) }, S_OK);
    // SAFETY: as above.
    unsafe { get_ratio(source, &mut ratio) };
    assert_eq!(ratio, 1.5);
    // Beyond the voice's max frequency ratio.
    // SAFETY: as above.
    assert_ne!(unsafe { set_ratio(source, 3.0, 0) }, S_OK);

    let mask: GetChannelMask = unsafe { call(mastering, MASTERING_GET_CHANNEL_MASK) };
    let mut mask_value = 0u32;
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { mask(mastering, &mut mask_value) }, S_OK);
    assert_eq!(mask_value, 0x3, "stereo: front left | right");

    // A voice answers IUnknown (and nothing else: xaudio2.h publishes no
    // voice IIDs), and its COM count is real.
    let qi: QueryInterface = unsafe { call(source, VOICE_QI) };
    let add_ref: AddRef = unsafe { call(source, VOICE_ADD_REF) };
    let release_voice: Release = unsafe { call(source, VOICE_RELEASE) };
    let mut unknown = ptr::null_mut();
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { qi(source, &IID_IUNKNOWN, &mut unknown) }, S_OK);
    assert_eq!(unknown, source);
    // SAFETY: writable out pointer.
    assert_eq!(unsafe { qi(source, &IID_IXAUDIO2, &mut unknown) }, E_NOINTERFACE);
    // SAFETY: a live voice.
    assert_eq!(unsafe { add_ref(source) }, 3);
    // SAFETY: as above.
    assert_eq!(unsafe { release_voice(source) }, 2);
    // SAFETY: as above.
    assert_eq!(unsafe { release_voice(source) }, 1);

    let stop: Stop = unsafe { call(source, SOURCE_STOP) };
    let flush: FlushSourceBuffers = unsafe { call(source, SOURCE_FLUSH) };
    assert_eq!(submit(source, &[0.0; 480], ptr::null_mut()), S_OK);
    // SAFETY: a live source voice.
    assert_eq!(unsafe { stop(source, 0, 0) }, S_OK);
    // SAFETY: as above.
    assert_eq!(unsafe { flush(source) }, S_OK);
    assert_eq!(state(source).BuffersQueued, 0);

    destroy(source);
    release(source);
    destroy(mastering);
    release(mastering);
    release(engine);
}

// ---------------------------------------------------------------------
// Voice callbacks: a title's IXAudio2VoiceCallback receives one
// OnBufferEnd per finished buffer and OnStreamEnd after an end-of-stream
// buffer.
// ---------------------------------------------------------------------

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The callback object a title would implement, with the vtable slots
/// `IXAudio2VoiceCallback` has.
#[repr(C)]
struct FakeCallback {
    vtable: *const usize,
    buffer_ends: Mutex<Vec<usize>>,
    stream_ends: AtomicUsize,
    pass_ends: AtomicUsize,
}

unsafe extern "win64" fn cb_query_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _out: *mut *mut c_void,
) -> i32 {
    E_NOINTERFACE
}

unsafe extern "win64" fn cb_add_ref(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "win64" fn cb_release(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "win64" fn cb_pass_start(_this: *mut c_void, _bytes: u32) {}

unsafe extern "win64" fn cb_pass_end(this: *mut c_void) {
    // SAFETY: `this` is the live FakeCallback the test made.
    let callback = unsafe { &*(this as *const FakeCallback) };
    callback.pass_ends.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "win64" fn cb_stream_end(this: *mut c_void) {
    // SAFETY: as above.
    let callback = unsafe { &*(this as *const FakeCallback) };
    callback.stream_ends.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "win64" fn cb_buffer_start(_this: *mut c_void, _context: *mut c_void) {}

unsafe extern "win64" fn cb_buffer_end(this: *mut c_void, context: *mut c_void) {
    // SAFETY: as above.
    let callback = unsafe { &*(this as *const FakeCallback) };
    callback
        .buffer_ends
        .lock()
        .unwrap()
        .push(context as usize);
}

unsafe extern "win64" fn cb_loop_end(_this: *mut c_void, _context: *mut c_void) {}

unsafe extern "win64" fn cb_voice_error(
    _this: *mut c_void,
    _context: *mut c_void,
    _error: i32,
) {
}

fn fake_vtable() -> &'static [usize; 10] {
    // Function pointers cannot be cast to integers in a `static` initializer;
    // the table is built once at run time and lives forever.
    static VTABLE: std::sync::OnceLock<[usize; 10]> = std::sync::OnceLock::new();
    VTABLE.get_or_init(|| [
        cb_query_interface as *const () as usize,
        cb_add_ref as *const () as usize,
        cb_release as *const () as usize,
        cb_pass_start as *const () as usize,
        cb_pass_end as *const () as usize,
        cb_stream_end as *const () as usize,
        cb_buffer_start as *const () as usize,
        cb_buffer_end as *const () as usize,
        cb_loop_end as *const () as usize,
        cb_voice_error as *const () as usize,
    ])
}

/// A source voice created with `callback`.
fn create_source_with_callback(
    engine: *mut c_void,
    format: &WAVEFORMATEX,
    callback: *mut c_void,
) -> *mut c_void {
    // SAFETY: the engine pointer is a live IXAudio2.
    let create: CreateSourceVoice = unsafe { call(engine, ENGINE_CREATE_SOURCE) };
    let mut voice = ptr::null_mut();
    // SAFETY: writable out pointer, a valid format and a live callback.
    let hr = unsafe {
        create(
            engine,
            &mut voice,
            format,
            0,
            2.0,
            callback,
            ptr::null(),
            ptr::null(),
        )
    };
    assert_eq!(hr, S_OK, "CreateSourceVoice with a callback");
    assert!(!voice.is_null());
    voice
}

fn submit_with_flags(
    voice: *mut c_void,
    samples: &[f32],
    context: *mut c_void,
    flags: u32,
) -> i32 {
    let buffer = XAUDIO2_BUFFER {
        Flags: flags,
        AudioBytes: (samples.len() * 4) as u32,
        pAudioData: samples.as_ptr().cast(),
        PlayBegin: 0,
        PlayLength: 0,
        LoopBegin: 0,
        LoopLength: 0,
        LoopCount: 0,
        pContext: context,
    };
    let submit: SubmitSourceBuffer = unsafe { call(voice, SOURCE_SUBMIT) };
    // SAFETY: a valid buffer; the facade copies it before returning.
    unsafe { submit(voice, &buffer, ptr::null()) }
}

#[test]
fn finishing_buffers_invoke_on_buffer_end_and_end_of_stream() {
    let engine = create_engine();
    let mastering = create_mastering(engine, 0, 0);
    let wav = wave_format(1, 48_000, WAVE_FORMAT_IEEE_FLOAT, 32);
    let callback = Box::into_raw(Box::new(FakeCallback {
        vtable: fake_vtable().as_ptr(),
        buffer_ends: Mutex::new(Vec::new()),
        stream_ends: AtomicUsize::new(0),
        pass_ends: AtomicUsize::new(0),
    }));
    let source = create_source_with_callback(engine, &wav, callback.cast());
    let first = 0x1111usize as *mut c_void;
    let second = 0x2222usize as *mut c_void;
    let samples = vec![0.05f32; 2400];
    assert_eq!(
        submit_with_flags(source, &samples, first, 0),
        S_OK
    );
    assert_eq!(
        submit_with_flags(
            source,
            &samples,
            second,
            larp_winapi::Win32::Media::Audio::XAudio2::XAUDIO2_END_OF_STREAM,
        ),
        S_OK
    );
    assert_eq!(start(source), S_OK);

    let deadline = Instant::now() + Duration::from_secs(5);
    while state(source).BuffersQueued != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(state(source).BuffersQueued, 0, "both buffers finished");

    // The mixer calls the callback from its thread; give the last call a
    // moment to be observed after the state says the buffers are done.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        // SAFETY: the callback is alive until the voice releases it below.
        let callback_ref = unsafe { &*callback };
        let ends = callback_ref.buffer_ends.lock().unwrap().clone();
        let stream_ends = callback_ref.stream_ends.load(Ordering::SeqCst);
        if (ends.len() >= 2 && stream_ends >= 1) || Instant::now() > deadline {
            assert_eq!(
                ends,
                vec![first as usize, second as usize],
                "one OnBufferEnd per buffer, with the caller's contexts"
            );
            assert!(stream_ends >= 1, "OnStreamEnd after the end-of-stream buffer");
            assert!(
                callback_ref.pass_ends.load(Ordering::SeqCst) >= 1,
                "OnVoiceProcessingPassEnd is called for a mixing pass"
            );
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    destroy(source);
    release(source);
    destroy(mastering);
    release(mastering);
    release(engine);
    // Drop the callback object: the voice released its reference in destroy.
    drop(unsafe { Box::from_raw(callback) });
}
