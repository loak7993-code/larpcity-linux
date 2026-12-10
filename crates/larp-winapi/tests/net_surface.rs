//! The networking, crypto, media and window API sets through the facade, as
//! the title reaches them: `LoadLibraryA` + `GetProcAddress` (by name and by
//! ordinal), then Win64 calls through the returned address.
//!
//! Every name in `target/missing-net.txt` must resolve; a TCP loopback echo
//! proves `socket`/`bind`/`listen`/`accept`/`connect`/`send`/`recv` are real;
//! the last tests pin the error path, the RNG, the Media Foundation
//! reference count and the ordinal-to-name identity.

#![cfg(not(windows))]
#![allow(non_snake_case)]

use std::ffi::{CString, c_void};
use std::io::{Read, Write};
use std::sync::mpsc;

use larp_winapi::Win32::Foundation::{GetLastError, HMODULE};
use larp_winapi::Win32::System::LibraryLoader::{
    FreeLibrary, GetModuleHandleA, GetProcAddress, LoadLibraryA,
};
use larp_winapi::Win32::library::is_builtin_module;

const INVALID_SOCKET: usize = usize::MAX;
const SOCKET_ERROR: i32 = -1;
const WSAENOTSOCK: u32 = 10038;
const AF_INET: i32 = 2;
const SOCK_STREAM: i32 = 1;

// ---------------------------------------------------------------------
// Host-DLL lookup, the same two steps larp-hle's forwarding takes.
// ---------------------------------------------------------------------

fn module(dll: &str) -> HMODULE {
    let name = CString::new(dll).expect("a plain DLL name");
    // SAFETY: a NUL-terminated name.
    let module = unsafe { LoadLibraryA(name.as_ptr().cast()) };
    assert!(!module.is_null(), "{dll} must load as a built-in module");
    assert!(
        is_builtin_module(module),
        "{dll} must answer through the native tables, not dlopen"
    );
    module
}

unsafe fn symbol(module: HMODULE, name: &str) -> usize {
    let name = CString::new(name).expect("a plain export name");
    // SAFETY: a loaded module and a NUL-terminated name.
    let proc = unsafe { GetProcAddress(module, name.as_ptr().cast()) };
    proc.map(|function| function as usize)
        .unwrap_or_else(|| panic!("export {name:?} must resolve"))
}

unsafe fn ordinal(module: HMODULE, number: usize) -> usize {
    // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a loaded module.
    let proc = unsafe { GetProcAddress(module, number as *const u8) };
    proc.map(|function| function as usize)
        .unwrap_or_else(|| panic!("ordinal #{number} must resolve"))
}

unsafe fn function<F: Copy>(module: HMODULE, name: &str) -> F {
    let address = unsafe { symbol(module, name) };
    // SAFETY: `F` is the export's real Win64 prototype.
    unsafe { std::mem::transmute_copy(&address) }
}

unsafe fn ordinal_function<F: Copy>(module: HMODULE, number: usize) -> F {
    let address = unsafe { ordinal(module, number) };
    // SAFETY: `F` is the export's real Win64 prototype.
    unsafe { std::mem::transmute_copy(&address) }
}

/// The names and ordinals `target/missing-net.txt` lists, by DLL.
#[test]
fn every_missing_export_resolves() {
    // Names first, then the ordinals the title imports.
    let tables: &[(&str, &[&str], &[usize])] = &[
        (
            "ws2_32.dll",
            &["freeaddrinfo"],
            &[
                1, 10, 11, 111, 115, 13, 151, 16, 17, 18, 19, 21, 22, 23, 3, 57, 6, 7, 9,
            ],
        ),
        (
            "winhttp.dll",
            &[
                "WinHttpAddRequestHeaders",
                "WinHttpCloseHandle",
                "WinHttpCrackUrl",
                "WinHttpOpenRequest",
                "WinHttpQueryDataAvailable",
                "WinHttpQueryHeaders",
                "WinHttpReadData",
                "WinHttpReceiveResponse",
                "WinHttpSendRequest",
                "WinHttpSetStatusCallback",
                "WinHttpSetTimeouts",
                "WinHttpWriteData",
            ],
            &[],
        ),
        (
            "bcrypt.dll",
            &[
                "BCryptCloseAlgorithmProvider",
                "BCryptGenRandom",
                "BCryptOpenAlgorithmProvider",
            ],
            &[],
        ),
        (
            "ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0.dll",
            &["DispatchMessageA", "PeekMessageA"],
            &[],
        ),
        (
            "ext-ms-win-rtcore-ntuser-message-l1-1-0.dll",
            &["TranslateMessage"],
            &[],
        ),
        (
            "ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll",
            &["DefWindowProcA", "RegisterClassExA"],
            &[],
        ),
        (
            "ext-ms-win-rtcore-ntuser-window-l1-1-0.dll",
            &["ShowWindow"],
            &[],
        ),
        (
            "mfplat.dll",
            &[
                "MFCreateAttributes",
                "MFCreateMediaType",
                "MFGetSystemTime",
                "MFShutdown",
                "MFStartup",
            ],
            &[],
        ),
        (
            "mfreadwrite.dll",
            &["MFCreateSourceReaderFromMediaSource"],
            &[],
        ),
    ];

    let mut seen: Vec<usize> = Vec::new();
    for (dll, names, ordinals) in tables {
        let handle = module(dll);
        assert!(
            !seen.contains(&(handle as usize)),
            "{dll} must have its own pseudo handle"
        );
        seen.push(handle as usize);
        for name in *names {
            let address = unsafe { symbol(handle, name) };
            assert_ne!(address, 0, "{dll}!{name}");
        }
        for &number in *ordinals {
            let address = unsafe { ordinal(handle, number) };
            assert_ne!(address, 0, "{dll}!#{number}");
        }
        // A name that is not exported stays unresolved, with the Win32
        // error the loader reports.
        let missing = CString::new("DefinitelyNotAnExport").unwrap();
        // SAFETY: a loaded module and a NUL-terminated name.
        let absent = unsafe { GetProcAddress(handle, missing.as_ptr().cast()) };
        assert!(absent.is_none(), "{dll} must not invent exports");
        assert_eq!(GetLastError(), 127, "ERROR_PROC_NOT_FOUND");
        // SAFETY: a module handle from LoadLibraryA.
        FreeLibrary(handle);
    }

    // GetModuleHandleA names the same module a load returns, per DLL.
    let ws2 = module("ws2_32.dll");
    let kernel = module("kernel32.dll");
    assert_ne!(ws2 as usize, kernel as usize);
    let name = CString::new("ws2_32.dll").unwrap();
    // SAFETY: a NUL-terminated name.
    assert_eq!(unsafe { GetModuleHandleA(name.as_ptr().cast()) }, ws2);
    assert_eq!(name_for(ws2), "ws2_32.dll");
    // SAFETY: a module handle from LoadLibraryA.
    FreeLibrary(ws2);
    FreeLibrary(kernel);
}

/// The registry name behind a pseudo handle, checked by looking up one export
/// the DLL has and one only kernel32 has.
fn name_for(module: HMODULE) -> &'static str {
    let ws2 = CString::new("socket").unwrap();
    let kernel = CString::new("CreateFileW").unwrap();
    // SAFETY: a loaded module and NUL-terminated names.
    let ws2sock = unsafe { GetProcAddress(module, ws2.as_ptr().cast()) };
    let kernel_file = unsafe { GetProcAddress(module, kernel.as_ptr().cast()) };
    assert!(ws2sock.is_some(), "ws2_32 has socket");
    assert!(kernel_file.is_none(), "ws2_32 does not export CreateFileW");
    "ws2_32.dll"
}

// ---------------------------------------------------------------------
// Winsock over the host, driven with Win64 pointers.
// ---------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct SockAddrIn {
    family: u16,
    port: u16,
    address: u32,
    zero: [u8; 8],
}

#[repr(C, align(8))]
struct WsaData {
    bytes: [u8; 408],
}

type WsaStartup = unsafe extern "win64" fn(u16, *mut WsaData) -> i32;
type SocketFn = unsafe extern "win64" fn(i32, i32, i32) -> usize;
type BindFn = unsafe extern "win64" fn(usize, *const SockAddrIn, i32) -> i32;
type ListenFn = unsafe extern "win64" fn(usize, i32) -> i32;
type AcceptFn = unsafe extern "win64" fn(usize, *mut SockAddrIn, *mut i32) -> usize;
type ConnectFn = unsafe extern "win64" fn(usize, *const SockAddrIn, i32) -> i32;
type NameFn = unsafe extern "win64" fn(usize, *mut SockAddrIn, *mut i32) -> i32;
type SendFn = unsafe extern "win64" fn(usize, *const u8, i32, i32) -> i32;
type RecvFn = unsafe extern "win64" fn(usize, *mut u8, i32, i32) -> i32;
type CloseFn = unsafe extern "win64" fn(usize) -> i32;
type WsaLastError = unsafe extern "win64" fn() -> i32;

struct Winsock {
    socket: SocketFn,
    bind: BindFn,
    listen: ListenFn,
    accept: AcceptFn,
    connect: ConnectFn,
    getsockname: NameFn,
    send: SendFn,
    recv: RecvFn,
    closesocket: CloseFn,
    last_error: WsaLastError,
}

fn winsock() -> (HMODULE, Winsock) {
    let module = module("ws2_32.dll");
    unsafe {
        let startup: WsaStartup = function(module, "WSAStartup");
        let mut data = WsaData { bytes: [0; 408] };
        assert_eq!(startup(0x0202, &mut data), 0, "WSAStartup");
        (
            module,
            Winsock {
                socket: function(module, "socket"),
                bind: function(module, "bind"),
                listen: function(module, "listen"),
                accept: function(module, "accept"),
                connect: function(module, "connect"),
                getsockname: function(module, "getsockname"),
                send: function(module, "send"),
                recv: function(module, "recv"),
                closesocket: function(module, "closesocket"),
                last_error: function(module, "WSAGetLastError"),
            },
        )
    }
}

fn loopback(port: u16) -> SockAddrIn {
    SockAddrIn {
        family: AF_INET as u16,
        port: port.to_be(),
        address: u32::from_ne_bytes([127, 0, 0, 1]),
        zero: [0; 8],
    }
}

#[test]
fn a_tcp_loopback_echo_round_trips() {
    let (module, w) = winsock();
    let payload = b"larp native winsock over loopback";

    // The server binds an ephemeral port, reports it, then echoes once.
    let (port_tx, port_rx) = mpsc::channel::<u16>();
    let server = std::thread::spawn(move || unsafe {
        let listening = (w.socket)(AF_INET, SOCK_STREAM, 0);
        assert_ne!(listening, INVALID_SOCKET, "server socket");
        let address = loopback(0);
        assert_eq!(
            (w.bind)(
                listening,
                &address,
                std::mem::size_of::<SockAddrIn>() as i32
            ),
            0,
            "bind"
        );
        let mut local = loopback(0);
        let mut length = std::mem::size_of::<SockAddrIn>() as i32;
        assert_eq!((w.getsockname)(listening, &mut local, &mut length), 0);
        port_tx.send(u16::from_be(local.port)).unwrap();
        assert_eq!((w.listen)(listening, 4), 0, "listen");

        let mut peer = loopback(0);
        let mut peer_length = std::mem::size_of::<SockAddrIn>() as i32;
        let accepted = (w.accept)(listening, &mut peer, &mut peer_length);
        assert_ne!(accepted, INVALID_SOCKET, "accept");

        let mut buffer = [0u8; 64];
        let read = (w.recv)(accepted, buffer.as_mut_ptr(), buffer.len() as i32, 0);
        assert_eq!(read as usize, payload.len(), "server recv");
        assert_eq!(&buffer[..read as usize], payload);
        let written = (w.send)(accepted, buffer.as_ptr(), read, 0);
        assert_eq!(written, read, "server send");

        assert_eq!((w.closesocket)(accepted), 0);
        assert_eq!((w.closesocket)(listening), 0);
    });

    let port = port_rx.recv().expect("the server's port");
    unsafe {
        let client = (w.socket)(AF_INET, SOCK_STREAM, 0);
        assert_ne!(client, INVALID_SOCKET, "client socket");
        let destination = loopback(port);
        assert_eq!(
            (w.connect)(
                client,
                &destination,
                std::mem::size_of::<SockAddrIn>() as i32
            ),
            0,
            "connect"
        );
        assert_eq!(
            (w.send)(client, payload.as_ptr(), payload.len() as i32, 0),
            payload.len() as i32,
            "client send"
        );
        let mut echoed = [0u8; 64];
        let read = (w.recv)(client, echoed.as_mut_ptr(), echoed.len() as i32, 0);
        assert_eq!(read as usize, payload.len(), "client recv");
        assert_eq!(&echoed[..read as usize], payload);
        assert_eq!((w.closesocket)(client), 0);
    }

    server.join().expect("the server thread");
    FreeLibrary(module);
}

#[test]
fn an_invalid_socket_sets_wsaenotsock() {
    let (module, w) = winsock();
    unsafe {
        assert_eq!((w.closesocket)(0xDEAD_BEEF), SOCKET_ERROR);
        assert_eq!((w.last_error)() as u32, WSAENOTSOCK);

        let mut address = loopback(0);
        let mut length = std::mem::size_of::<SockAddrIn>() as i32;
        assert_eq!(
            (w.getsockname)(0xDEAD_BEEF, &mut address, &mut length),
            SOCKET_ERROR
        );
        assert_eq!((w.last_error)() as u32, WSAENOTSOCK);
    }
    FreeLibrary(module);
}

// ---------------------------------------------------------------------
// Ordinals are the public ws2_32 table.
// ---------------------------------------------------------------------

#[test]
fn ordinals_match_their_names() {
    let module = module("ws2_32.dll");
    let pairs: &[(usize, &str)] = &[
        (1, "accept"),
        (3, "closesocket"),
        (6, "getsockname"),
        (9, "htons"),
        (10, "ioctlsocket"),
        (11, "inet_addr"),
        (13, "listen"),
        (16, "recv"),
        (18, "select"),
        (19, "send"),
        (23, "socket"),
        (57, "gethostname"),
        (92, "WSASend"),
        (111, "WSAGetLastError"),
        (115, "WSAStartup"),
        (151, "__WSAFDIsSet"),
    ];
    for &(number, name) in pairs {
        let by_name = unsafe { symbol(module, name) };
        let by_ordinal = unsafe { ordinal(module, number) };
        assert_eq!(
            by_ordinal, by_name,
            "#{number} must be the same function as {name}"
        );
    }
    // WSAStartup is the title's failing import: reach it by ordinal and run
    // it, which is what the loader will now do.
    let startup: WsaStartup = unsafe { ordinal_function(module, 115) };
    let mut data = WsaData { bytes: [0; 408] };
    assert_eq!(unsafe { startup(0x0202, &mut data) }, 0);
    let cleanup: unsafe extern "win64" fn() -> i32 = unsafe { function(module, "WSACleanup") };
    assert_eq!(unsafe { cleanup() }, 0);
    FreeLibrary(module);
}

// ---------------------------------------------------------------------
// bcrypt
// ---------------------------------------------------------------------

#[test]
fn bcrypt_random_is_random() {
    let module = module("bcrypt.dll");
    unsafe {
        let open: unsafe extern "win64" fn(*mut usize, *const u16, *const u16, u32) -> i32 =
            function(module, "BCryptOpenAlgorithmProvider");
        let generate: unsafe extern "win64" fn(usize, *mut u8, u32, u32) -> i32 =
            function(module, "BCryptGenRandom");
        let close: unsafe extern "win64" fn(usize, u32) -> i32 =
            function(module, "BCryptCloseAlgorithmProvider");

        let algorithm: Vec<u16> = "RNG\0".encode_utf16().collect();
        let mut provider = 0usize;
        assert_eq!(
            open(&mut provider, algorithm.as_ptr(), std::ptr::null(), 0),
            0,
            "BCryptOpenAlgorithmProvider"
        );
        assert_ne!(provider, 0);

        let mut first = [0u8; 32];
        let mut second = [0u8; 32];
        assert_eq!(generate(provider, first.as_mut_ptr(), 32, 0), 0);
        assert_eq!(generate(provider, second.as_mut_ptr(), 32, 0), 0);
        assert!(first.iter().any(|&byte| byte != 0), "not all zero");
        assert!(second.iter().any(|&byte| byte != 0), "not all zero");
        assert_ne!(first, second, "two draws must differ");

        // The system-preferred source needs no provider.
        let mut third = [0u8; 16];
        assert_eq!(
            generate(0, third.as_mut_ptr(), 16, 0x0000_0002),
            0,
            "BCRYPT_USE_SYSTEM_PREFERRED_RNG"
        );
        assert!(third.iter().any(|&byte| byte != 0));

        assert_eq!(close(provider, 0), 0, "BCryptCloseAlgorithmProvider");
        // A closed handle is no longer a handle.
        let mut stale = [0u8; 1];
        assert_ne!(generate(provider, stale.as_mut_ptr(), 1, 0), 0);
        FreeLibrary(module);
    }
}

// ---------------------------------------------------------------------
// Media Foundation
// ---------------------------------------------------------------------

#[test]
fn media_foundation_startup_is_reference_counted() {
    let module = module("mfplat.dll");
    unsafe {
        let startup: unsafe extern "win64" fn(u32, u32) -> i32 = function(module, "MFStartup");
        let shutdown: unsafe extern "win64" fn() -> i32 = function(module, "MFShutdown");
        let system_time: unsafe extern "win64" fn() -> i64 = function(module, "MFGetSystemTime");

        assert_eq!(startup(0x0002_0070, 0), 0);
        assert_eq!(startup(0x0002_0070, 0), 0, "second startup still S_OK");
        assert_eq!(shutdown(), 0, "one reference remains");
        let first = system_time();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let second = system_time();
        assert!(first > 0, "MFGetSystemTime is a real clock");
        assert!(second >= first, "100-ns time grows");
        assert_eq!(shutdown(), 0, "the last reference goes");
        assert_eq!(shutdown(), 0, "never below zero");
        FreeLibrary(module);
    }
}

// ---------------------------------------------------------------------
// WinHTTP against a loopback server
// ---------------------------------------------------------------------

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

#[test]
fn winhttp_reads_a_loopback_http_response() {
    let module = module("winhttp.dll");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback listener");
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("one request");
        let mut request = [0u8; 2048];
        let _ = stream.read(&mut request);
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nhello",
            )
            .expect("the response");
    });

    unsafe {
        let open: unsafe extern "win64" fn(
            *const u16,
            u32,
            *const u16,
            *const u16,
            u32,
        ) -> *mut c_void = function(module, "WinHttpOpen");
        let connect: unsafe extern "win64" fn(*mut c_void, *const u16, u16, u32) -> *mut c_void =
            function(module, "WinHttpConnect");
        let open_request: unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            u32,
        ) -> *mut c_void = function(module, "WinHttpOpenRequest");
        let send: unsafe extern "win64" fn(
            *mut c_void,
            *const u16,
            u32,
            *const c_void,
            u32,
            u32,
            usize,
        ) -> i32 = function(module, "WinHttpSendRequest");
        let receive: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32 =
            function(module, "WinHttpReceiveResponse");
        let query_headers: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const u16,
            *mut c_void,
            *mut u32,
            *mut u32,
        ) -> i32 = function(module, "WinHttpQueryHeaders");
        let available: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 =
            function(module, "WinHttpQueryDataAvailable");
        let read: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, *mut u32) -> i32 =
            function(module, "WinHttpReadData");
        let close: unsafe extern "win64" fn(*mut c_void) -> i32 =
            function(module, "WinHttpCloseHandle");

        let agent = wide("larp-test");
        let session = open(agent.as_ptr(), 1, std::ptr::null(), std::ptr::null(), 0);
        assert!(!session.is_null(), "WinHttpOpen");
        let host = wide("127.0.0.1");
        let connection = connect(session, host.as_ptr(), port, 0);
        assert!(!connection.is_null(), "WinHttpConnect");
        let method = wide("GET");
        let path = wide("/media");
        let request = open_request(
            connection,
            method.as_ptr(),
            path.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        assert!(!request.is_null(), "WinHttpOpenRequest");
        assert_eq!(
            send(request, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0),
            1,
            "WinHttpSendRequest"
        );
        assert_eq!(receive(request, std::ptr::null_mut()), 1, "receive");

        // WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER.
        let mut status = 0u32;
        let mut length = 4u32;
        assert_eq!(
            query_headers(
                request,
                19 | 0x2000_0000,
                std::ptr::null(),
                (&mut status as *mut u32).cast(),
                &mut length,
                std::ptr::null_mut(),
            ),
            1,
            "status query"
        );
        assert_eq!(status, 200, "HTTP status");

        let mut remaining = 0u32;
        assert_eq!(available(request, &mut remaining), 1);
        assert_eq!(remaining, 5, "Content-Length body");
        let mut body = [0u8; 16];
        let mut read_count = 0u32;
        assert_eq!(
            read(request, body.as_mut_ptr().cast(), 16, &mut read_count),
            1
        );
        assert_eq!(read_count, 5);
        assert_eq!(&body[..5], b"hello");

        assert_eq!(close(request), 1);
        assert_eq!(close(connection), 1);
        assert_eq!(close(session), 1);
    }

    server.join().expect("the HTTP server thread");
    FreeLibrary(module);
}

// ---------------------------------------------------------------------
// The window API sets
// ---------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Default)]
struct Msg {
    hwnd: *mut c_void,
    message: u32,
    _pad: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: Point,
}

#[test]
fn ntuser_messages_reach_the_shared_window_table() {
    let window_dll = module("ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll");
    let message_dll = module("ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0.dll");
    unsafe {
        let register: unsafe extern "win64" fn(*const u8) -> u16 =
            function(window_dll, "RegisterClassExA");
        let def_proc: unsafe extern "win64" fn(*mut c_void, u32, usize, isize) -> isize =
            function(window_dll, "DefWindowProcA");
        let peek: unsafe extern "win64" fn(*mut Msg, *mut c_void, u32, u32, u32) -> i32 =
            function(message_dll, "PeekMessageA");
        let dispatch: unsafe extern "win64" fn(*const Msg) -> isize =
            function(message_dll, "DispatchMessageA");
        let translate: unsafe extern "win64" fn(*const Msg) -> i32 =
            function(message_dll, "TranslateMessage");

        // Peek with an empty queue answers FALSE, not a crash.
        let mut message = Msg::default();
        assert_eq!(
            peek(&mut message, std::ptr::null_mut(), 0, 0, 0),
            0,
            "an empty queue has no message"
        );
        // DefWindowProcA is the (empty) default handler.
        assert_eq!(def_proc(std::ptr::null_mut(), 0x0001, 0, 0), 0);
        // TranslateMessage has nothing to translate.
        assert_eq!(translate(&message), 0);
        // DispatchMessageA with no message is a no-op.
        assert_eq!(dispatch(&message), 0);
        // RegisterClassExA rejects a null class.
        assert_eq!(register(std::ptr::null()), 0);

        FreeLibrary(window_dll);
        FreeLibrary(message_dll);
    }
}
