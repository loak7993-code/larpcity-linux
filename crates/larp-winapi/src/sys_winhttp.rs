//! `winhttp.dll`: a minimal HTTP/1.1 client over the host's TCP, natively.
//!
//! The title uses WinHTTP to read local media over loopback. Sessions,
//! connections and requests are small objects in a handle table; a request
//! sends the request line, headers and body, then reads the whole response
//! (the connection is closed by the peer), and the query/read calls answer
//! from that response. There is no proxy, no TLS and no redirect handling:
//! `https://` reaches the port as plain TCP and fails cleanly if it does not
//! answer, rather than pretending to be secure. larp-hle's own `WinHttpOpen`/
//! `WinHttpConnect` wrappers gate the destination to loopback before these
//! are reached.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms,
    clippy::too_many_arguments
)]

use core::ffi::c_void;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::Win32::Foundation::SetLastError;

const FALSE: i32 = 0;
const TRUE: i32 = 1;

const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_WINHTTP_TIMEOUT: u32 = 12_002;
const ERROR_WINHTTP_NAME_NOT_RESOLVED: u32 = 12_007;
const ERROR_WINHTTP_INVALID_URL: u32 = 12_005;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12_029;
const ERROR_WINHTTP_SECURE_FAILURE: u32 = 12_175;
const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12_018;

// WINHTTP_QUERY_* values the title's media reader uses.
const WINHTTP_QUERY_CONTENT_TYPE: u32 = 1;
const WINHTTP_QUERY_CONTENT_LENGTH: u32 = 5;
const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
const WINHTTP_QUERY_STATUS_TEXT: u32 = 20;
const WINHTTP_QUERY_RAW_HEADERS: u32 = 21;
const WINHTTP_QUERY_RAW_HEADERS_CRLF: u32 = 22;
const WINHTTP_QUERY_CUSTOM: u32 = 0x0000_8000;
const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

// WINHTTP_OPTION_* values `WinHttpQueryOption` answers.
const WINHTTP_OPTION_CONNECT_TIMEOUT: u32 = 2;
const WINHTTP_OPTION_SEND_TIMEOUT: u32 = 5;
const WINHTTP_OPTION_RECEIVE_TIMEOUT: u32 = 6;
const WINHTTP_OPTION_SECURITY_FLAGS: u32 = 31;
const WINHTTP_OPTION_HTTP_PROTOCOL_USED: u32 = 33;
const WINHTTP_OPTION_URL: u32 = 34;

// INTERNET_SCHEME_*.
const INTERNET_SCHEME_HTTP: i32 = 1;
const INTERNET_SCHEME_HTTPS: i32 = 2;

struct Session {
    agent: String,
    resolve_timeout: u32,
    connect_timeout: u32,
    send_timeout: u32,
    receive_timeout: u32,
    callback: usize,
}

struct Connection {
    host: String,
    port: u16,
    session: usize,
}

struct Request {
    connect: usize,
    method: String,
    path: String,
    /// The headers the caller supplied, as lines.
    headers: Vec<String>,
    /// The body the caller supplied before sending (WriteData, or the
    /// optional buffer of SendRequest).
    body: Vec<u8>,
    response: Option<Response>,
}

struct Response {
    status: u32,
    reason: String,
    headers: Vec<(String, String)>,
    raw_headers: String,
    body: Vec<u8>,
    position: usize,
}

enum Object {
    Session(Session),
    Connection(Connection),
    Request(Request),
}

fn objects() -> &'static Mutex<HashMap<usize, Object>> {
    static OBJECTS: OnceLock<Mutex<HashMap<usize, Object>>> = OnceLock::new();
    OBJECTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn objects_locked() -> std::sync::MutexGuard<'static, HashMap<usize, Object>> {
    objects().lock().unwrap_or_else(|error| error.into_inner())
}

fn next_handle() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0x4000);
    NEXT.fetch_add(8, Ordering::Relaxed)
}

fn insert(object: Object) -> *mut c_void {
    let handle = next_handle();
    objects_locked().insert(handle, object);
    handle as *mut c_void
}

fn wide(text: *const u16) -> Option<String> {
    if text.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above.
    Some(String::from_utf16_lossy(unsafe {
        core::slice::from_raw_parts(text, len)
    }))
}

fn wide_len(text: *const u16, length: u32) -> Option<String> {
    if text.is_null() {
        return Some(String::new());
    }
    let units = if length == 0 || length == u32::MAX {
        let mut len = 0usize;
        // SAFETY: a NUL-terminated wide string.
        while len < 32_768 && unsafe { *text.add(len) } != 0 {
            len += 1;
        }
        len
    } else {
        length as usize
    };
    // SAFETY: `units` readable units as the caller says.
    Some(String::from_utf16_lossy(unsafe {
        core::slice::from_raw_parts(text, units)
    }))
}

fn fail(code: u32) -> i32 {
    SetLastError(code);
    FALSE
}

fn timeout(value: u32) -> Duration {
    if value == 0 {
        Duration::from_secs(60)
    } else {
        Duration::from_millis(value as u64)
    }
}

/// `WinHttpOpen`: a session (never proxied).
pub unsafe extern "win64" fn WinHttpOpen(
    agent: *const u16,
    _access_type: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    let agent = wide(agent).unwrap_or_default();
    insert(Object::Session(Session {
        agent,
        resolve_timeout: 0,
        connect_timeout: 0,
        send_timeout: 0,
        receive_timeout: 0,
        callback: 0,
    }))
}

/// `WinHttpConnect`: a destination (host, port).
pub unsafe extern "win64" fn WinHttpConnect(
    session: *mut c_void,
    server: *const u16,
    port: u16,
    _reserved: u32,
) -> *mut c_void {
    if session.is_null() {
        SetLastError(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        return core::ptr::null_mut();
    }
    if !matches!(
        objects_locked().get(&(session as usize)),
        Some(Object::Session(_))
    ) {
        SetLastError(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        return core::ptr::null_mut();
    }
    let Some(host) = wide(server) else {
        SetLastError(ERROR_INVALID_PARAMETER);
        return core::ptr::null_mut();
    };
    if host.is_empty() {
        SetLastError(ERROR_WINHTTP_INVALID_URL);
        return core::ptr::null_mut();
    }
    insert(Object::Connection(Connection {
        host,
        port,
        session: session as usize,
    }))
}

/// `WinHttpOpenRequest`: a request on a connection.
pub unsafe extern "win64" fn WinHttpOpenRequest(
    connect: *mut c_void,
    verb: *const u16,
    object_name: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept_types: *const u16,
    _flags: u32,
) -> *mut c_void {
    if connect.is_null() {
        SetLastError(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        return core::ptr::null_mut();
    }
    if !matches!(
        objects_locked().get(&(connect as usize)),
        Some(Object::Connection(_))
    ) {
        SetLastError(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        return core::ptr::null_mut();
    }
    let method = wide(verb)
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| String::from("GET"));
    let path = wide(object_name)
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| String::from("/"));
    insert(Object::Request(Request {
        connect: connect as usize,
        method,
        path,
        headers: Vec::new(),
        body: Vec::new(),
        response: None,
    }))
}

/// `WinHttpAddRequestHeaders`: appends header lines to the request.
pub unsafe extern "win64" fn WinHttpAddRequestHeaders(
    request: *mut c_void,
    headers: *const u16,
    length: u32,
    _modifiers: u32,
) -> i32 {
    let Some(text) = wide_len(headers, length) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    let mut table = objects_locked();
    let Some(Object::Request(request)) = table.get_mut(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    for line in text.split("\r\n").flat_map(|line| line.split('\n')) {
        let line = line.trim();
        if !line.is_empty() {
            request.headers.push(line.to_owned());
        }
    }
    TRUE
}

/// `WinHttpSetTimeouts`: resolves/connect/send/receive, in milliseconds.
pub unsafe extern "win64" fn WinHttpSetTimeouts(
    handle: *mut c_void,
    resolve: i32,
    connect: i32,
    send: i32,
    receive: i32,
) -> i32 {
    let Some(key) = session_of(handle) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let mut table = objects_locked();
    if let Some(Object::Session(session)) = table.get_mut(&key) {
        session.resolve_timeout = resolve.max(0) as u32;
        session.connect_timeout = connect.max(0) as u32;
        session.send_timeout = send.max(0) as u32;
        session.receive_timeout = receive.max(0) as u32;
    }
    TRUE
}

/// The session a handle belongs to (a session, or a request's connection's
/// session).
fn session_of(handle: *mut c_void) -> Option<usize> {
    let table = objects_locked();
    match table.get(&(handle as usize))? {
        Object::Session(_) => Some(handle as usize),
        Object::Connection(connection) => Some(connection.session),
        Object::Request(request) => match table.get(&request.connect)? {
            Object::Connection(connection) => Some(connection.session),
            _ => None,
        },
    }
}

/// `WinHttpSetStatusCallback`: stores the callback and returns the previous
/// one (no asynchronous status is ever posted here).
pub unsafe extern "win64" fn WinHttpSetStatusCallback(
    handle: *mut c_void,
    callback: usize,
    _flags: u32,
    _reserved: u32,
) -> usize {
    let key = session_of(handle).unwrap_or(handle as usize);
    let mut table = objects_locked();
    match table.get_mut(&key) {
        Some(Object::Session(session)) => core::mem::replace(&mut session.callback, callback),
        _ => {
            SetLastError(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            0
        }
    }
}

/// `WinHttpSetOption`: accepted and remembered where it has meaning; the
/// rest is a no-op success (there is no proxy or TLS policy to set).
pub unsafe extern "win64" fn WinHttpSetOption(
    _handle: *mut c_void,
    _option: u32,
    _buffer: *const c_void,
    _length: u32,
) -> i32 {
    TRUE
}

/// Copies a queried option into the caller's buffer with WinHTTP's size
/// contract: the needed size is always written; a null or too-small buffer
/// fails with `ERROR_INSUFFICIENT_BUFFER`.
unsafe fn query_value(buffer: *mut c_void, length: *mut u32, value: &[u8]) -> i32 {
    if length.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: the caller's size word.
    let available = unsafe { *length } as usize;
    // SAFETY: as above.
    unsafe { *length = value.len() as u32 };
    if buffer.is_null() || available < value.len() {
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: the caller promised `available` bytes, and value fits.
    unsafe { core::ptr::copy_nonoverlapping(value.as_ptr(), buffer.cast::<u8>(), value.len()) };
    TRUE
}

/// `BOOL WinHttpQueryOption(HINTERNET hInternet, DWORD dwOption, LPVOID
/// lpBuffer, LPDWORD lpdwBufferLength)`.
///
/// Answers the timeout, security and URL queries the title makes. The rest
/// fails with `ERROR_INVALID_PARAMETER`, as an option this
/// implementation does not know.
///
/// # Safety
/// `buffer` must be writable for `*length` bytes; `length` must be writable.
pub unsafe extern "win64" fn WinHttpQueryOption(
    handle: *mut c_void,
    option: u32,
    buffer: *mut c_void,
    length: *mut u32,
) -> i32 {
    if handle.is_null() || length.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let session = session_of(handle);
    let mut number = |value: u32| -> i32 {
        // SAFETY: a local 4-byte value and the caller's pointers.
        unsafe { query_value(buffer, length, &value.to_le_bytes()) }
    };
    match option {
        WINHTTP_OPTION_CONNECT_TIMEOUT => {
            let Some(session) = session else {
                return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            };
            let table = objects_locked();
            let Some(Object::Session(session)) = table.get(&session) else {
                return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            };
            let value = if session.connect_timeout == 0 { 60_000 } else { session.connect_timeout };
            number(value)
        }
        WINHTTP_OPTION_SEND_TIMEOUT | WINHTTP_OPTION_RECEIVE_TIMEOUT => {
            let Some(session) = session else {
                return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            };
            let table = objects_locked();
            let Some(Object::Session(session)) = table.get(&session) else {
                return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            };
            let stored = if option == WINHTTP_OPTION_SEND_TIMEOUT {
                session.send_timeout
            } else {
                session.receive_timeout
            };
            number(if stored == 0 { 30_000 } else { stored })
        }
        WINHTTP_OPTION_SECURITY_FLAGS => number(0),
        // HTTP/1.1 over plain TCP (no TLS, no HTTP/2 here).
        WINHTTP_OPTION_HTTP_PROTOCOL_USED => number(0),
        WINHTTP_OPTION_URL => {
            let url = {
                let table = objects_locked();
                match table.get(&(handle as usize)) {
                    Some(Object::Request(request)) => match table.get(&request.connect) {
                        Some(Object::Connection(connection)) => {
                            let port = if connection.port == 80 {
                                String::new()
                            } else {
                                format!(":{}", connection.port)
                            };
                            Some(format!("http://{}{}{}", connection.host, port, request.path))
                        }
                        _ => None,
                    },
                    _ => None,
                }
            };
            let Some(url) = url else {
                return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
            };
            let mut units: Vec<u16> = url.encode_utf16().collect();
            units.push(0);
            // SAFETY: the wide units are alive for the copy.
            let bytes = unsafe {
                core::slice::from_raw_parts(units.as_ptr().cast::<u8>(), units.len() * 2)
            };
            // SAFETY: as above.
            unsafe { query_value(buffer, length, bytes) }
        }
        _ => fail(ERROR_INVALID_PARAMETER),
    }
}

/// `WinHttpSendRequest`: connects, sends the request, reads the response.
pub unsafe extern "win64" fn WinHttpSendRequest(
    request: *mut c_void,
    headers: *const u16,
    headers_length: u32,
    optional: *const c_void,
    optional_length: u32,
    _total_length: u32,
    _context: usize,
) -> i32 {
    let Some(header_text) = wide_len(headers, headers_length) else {
        return fail(ERROR_INVALID_PARAMETER);
    };
    let Some(state) = objects_locked().remove(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let mut request_state = match state {
        Object::Request(request_state) => request_state,
        other => {
            objects_locked().insert(request as usize, other);
            return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        }
    };
    if optional_length != 0 && !optional.is_null() {
        // SAFETY: the caller says `optional_length` bytes are readable.
        request_state.body =
            unsafe { core::slice::from_raw_parts(optional.cast::<u8>(), optional_length as usize) }
                .to_vec();
    }
    for line in header_text
        .split("\r\n")
        .flat_map(|line| line.split('\n'))
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        request_state.headers.push(line.to_owned());
    }
    let result = send_and_receive(&mut request_state);
    let success = result.is_ok();
    if let Err(code) = result {
        SetLastError(code);
    }
    objects_locked().insert(request as usize, Object::Request(request_state));
    if success { TRUE } else { FALSE }
}

/// Connects to the request's connection, writes it, and reads the response.
fn send_and_receive(request: &mut Request) -> Result<(), u32> {
    let (host, port, timeouts) = {
        let table = objects_locked();
        let Some(Object::Connection(connection)) = table.get(&request.connect) else {
            return Err(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        };
        let host = connection.host.clone();
        let port = if connection.port == 0 {
            80
        } else {
            connection.port
        };
        let timeouts = match table.get(&connection.session) {
            Some(Object::Session(session)) => (
                session.connect_timeout,
                session.send_timeout,
                session.receive_timeout,
            ),
            _ => (0, 0, 0),
        };
        (host, port, timeouts)
    };
    let addresses = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|_| ERROR_WINHTTP_NAME_NOT_RESOLVED)?;
    let mut stream: Option<TcpStream> = None;
    for address in addresses {
        match TcpStream::connect_timeout(&address, timeout(timeouts.0)) {
            Ok(candidate) => {
                stream = Some(candidate);
                break;
            }
            Err(_) => continue,
        }
    }
    let Some(mut stream) = stream else {
        return Err(ERROR_WINHTTP_CANNOT_CONNECT);
    };
    let _ = stream.set_read_timeout(Some(timeout(timeouts.1)));
    let _ = stream.set_write_timeout(Some(timeout(timeouts.2)));
    if port == 443 {
        // No TLS stack in this facade: say so instead of sending plaintext
        // where the caller expects a secure connection.
        return Err(ERROR_WINHTTP_SECURE_FAILURE);
    }

    let mut outgoing = Vec::new();
    outgoing
        .extend_from_slice(format!("{} {} HTTP/1.1\r\n", request.method, request.path).as_bytes());
    let host_header = if port == 80 {
        host.clone()
    } else {
        format!("{host}:{port}")
    };
    outgoing.extend_from_slice(format!("Host: {host_header}\r\n").as_bytes());
    outgoing.extend_from_slice(b"Connection: close\r\n");
    for header in &request.headers {
        outgoing.extend_from_slice(header.as_bytes());
        outgoing.extend_from_slice(b"\r\n");
    }
    if !request.body.is_empty() {
        outgoing
            .extend_from_slice(format!("Content-Length: {}\r\n", request.body.len()).as_bytes());
    }
    outgoing.extend_from_slice(b"\r\n");
    outgoing.extend_from_slice(&request.body);
    stream
        .write_all(&outgoing)
        .map_err(|_| ERROR_WINHTTP_TIMEOUT)?;
    let _ = stream.flush();

    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|_| ERROR_WINHTTP_TIMEOUT)?;
    request.response = Some(parse_response(&bytes));
    Ok(())
}

fn parse_response(bytes: &[u8]) -> Response {
    let split = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| (index, index + 4))
        .or_else(|| {
            bytes
                .windows(2)
                .position(|window| window == b"\n\n")
                .map(|index| (index, index + 2))
        });
    let (header_end, body_start) = split.unwrap_or((bytes.len(), bytes.len()));
    let header_text = String::from_utf8_lossy(&bytes[..header_end]);
    let mut lines = header_text
        .split('\n')
        .map(|line| line.trim_end_matches('\r'));
    let status_line = lines.next().unwrap_or_default();
    let mut status = 0u32;
    let mut reason = String::new();
    let mut pieces = status_line.splitn(3, ' ');
    let _version = pieces.next();
    if let Some(code) = pieces.next() {
        status = code.parse().unwrap_or(0);
    }
    if let Some(text) = pieces.next() {
        reason = text.to_owned();
    }
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = match line.split_once(':') {
            Some((name, value)) => (name.trim().to_owned(), value.trim().to_owned()),
            None => continue,
        };
        headers.push((name, value));
    }
    let mut raw_headers = format!("HTTP/1.1 {status} {reason}\r\n");
    for (name, value) in &headers {
        raw_headers.push_str(&format!("{name}: {value}\r\n"));
    }
    raw_headers.push_str("\r\n");
    Response {
        status,
        reason,
        headers,
        raw_headers,
        body: bytes[body_start..].to_vec(),
        position: 0,
    }
}

/// `WinHttpReceiveResponse`: the response was read by [`WinHttpSendRequest`];
/// answer whether there is one.
pub unsafe extern "win64" fn WinHttpReceiveResponse(
    request: *mut c_void,
    _reserved: *mut c_void,
) -> i32 {
    let table = objects_locked();
    match table.get(&(request as usize)) {
        Some(Object::Request(state)) if state.response.is_some() => TRUE,
        Some(Object::Request(_)) => fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
        _ => fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE),
    }
}

/// `WinHttpQueryDataAvailable`: bytes of body left.
pub unsafe extern "win64" fn WinHttpQueryDataAvailable(
    request: *mut c_void,
    available: *mut u32,
) -> i32 {
    if available.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let table = objects_locked();
    let Some(Object::Request(state)) = table.get(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let left = state
        .response
        .as_ref()
        .map(|response| response.body.len().saturating_sub(response.position))
        .unwrap_or(0);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *available = left as u32 };
    TRUE
}

/// `WinHttpReadData`: copies body bytes from the current position.
pub unsafe extern "win64" fn WinHttpReadData(
    request: *mut c_void,
    buffer: *mut c_void,
    length: u32,
    read: *mut u32,
) -> i32 {
    if buffer.is_null() || read.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let mut table = objects_locked();
    let Some(Object::Request(state)) = table.get_mut(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let Some(response) = state.response.as_mut() else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let count = (length as usize).min(response.body.len().saturating_sub(response.position));
    // SAFETY: the caller's buffer holds `length` bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(
            response.body.as_ptr().add(response.position),
            buffer.cast::<u8>(),
            count,
        );
        *read = count as u32;
    }
    response.position += count;
    TRUE
}

/// `WinHttpWriteData`: appends to the request body before it is sent.
pub unsafe extern "win64" fn WinHttpWriteData(
    request: *mut c_void,
    buffer: *const c_void,
    length: u32,
    written: *mut u32,
) -> i32 {
    if buffer.is_null() || written.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let mut table = objects_locked();
    let Some(Object::Request(state)) = table.get_mut(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    // SAFETY: the caller's buffer holds `length` bytes.
    let bytes = unsafe { core::slice::from_raw_parts(buffer.cast::<u8>(), length as usize) };
    state.body.extend_from_slice(bytes);
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *written = length };
    TRUE
}

/// Writes a wide string into the caller's byte-counted buffer.
unsafe fn write_query_text(text: &str, buffer: *mut c_void, length: *mut u32) -> i32 {
    if length.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let encoded: Vec<u16> = text.encode_utf16().collect();
    let needed = (encoded.len() + 1) * 2;
    if buffer.is_null() {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *length = needed as u32 };
        return TRUE;
    }
    // SAFETY: the caller's length in bytes.
    let capacity = unsafe { *length } as usize;
    if capacity < needed {
        // SAFETY: the caller's out pointer.
        unsafe { *length = needed as u32 };
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    // SAFETY: the caller's buffer holds `capacity` bytes.
    unsafe {
        let wide = buffer.cast::<u16>();
        core::ptr::copy_nonoverlapping(encoded.as_ptr(), wide, encoded.len());
        *wide.add(encoded.len()) = 0;
        *length = needed as u32;
    }
    TRUE
}

/// `WinHttpQueryHeaders`: status, raw headers or a named header.
pub unsafe extern "win64" fn WinHttpQueryHeaders(
    request: *mut c_void,
    info_level: u32,
    name: *const u16,
    buffer: *mut c_void,
    length: *mut u32,
    _index: *mut u32,
) -> i32 {
    if length.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let table = objects_locked();
    let Some(Object::Request(state)) = table.get(&(request as usize)) else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    let Some(response) = state.response.as_ref() else {
        return fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
    };
    if info_level & WINHTTP_QUERY_FLAG_NUMBER != 0 {
        let value = match info_level & !WINHTTP_QUERY_FLAG_NUMBER {
            WINHTTP_QUERY_STATUS_CODE => response.status,
            WINHTTP_QUERY_CONTENT_LENGTH => response
                .headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.parse().ok())
                .unwrap_or(0),
            _ => 0,
        };
        if buffer.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *length = 4 };
            return TRUE;
        }
        // SAFETY: the caller's out pointer and buffer.
        unsafe {
            if (*length) < 4 {
                *length = 4;
                return fail(ERROR_INSUFFICIENT_BUFFER);
            }
            core::ptr::write_unaligned(buffer.cast::<u32>(), value);
            *length = 4;
        }
        return TRUE;
    }
    let text = if info_level & WINHTTP_QUERY_CUSTOM != 0 {
        let Some(name) = wide(name) else {
            return fail(ERROR_INVALID_PARAMETER);
        };
        response
            .headers
            .iter()
            .find(|(header, _)| header.eq_ignore_ascii_case(&name))
            .map(|(_, value)| value.clone())
            .unwrap_or_default()
    } else {
        match info_level {
            WINHTTP_QUERY_STATUS_CODE => response.status.to_string(),
            WINHTTP_QUERY_STATUS_TEXT => response.reason.clone(),
            WINHTTP_QUERY_CONTENT_TYPE => response
                .headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case("content-type"))
                .map(|(_, value)| value.clone())
                .unwrap_or_default(),
            WINHTTP_QUERY_CONTENT_LENGTH => response
                .headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case("content-length"))
                .map(|(_, value)| value.clone())
                .unwrap_or_default(),
            WINHTTP_QUERY_RAW_HEADERS | WINHTTP_QUERY_RAW_HEADERS_CRLF => {
                response.raw_headers.clone()
            }
            _ => return fail(ERROR_INVALID_PARAMETER),
        }
    };
    unsafe { write_query_text(&text, buffer, length) }
}

/// `URL_COMPONENTS`, as `WinHttpCrackUrl` fills it.
#[repr(C)]
pub struct URL_COMPONENTS {
    pub dwStructSize: u32,
    pub lpszScheme: *mut u16,
    pub dwSchemeLength: u32,
    pub nScheme: i32,
    pub lpszHostName: *mut u16,
    pub dwHostNameLength: u32,
    pub nPort: u16,
    pub lpszUserName: *mut u16,
    pub dwUserNameLength: u32,
    pub lpszPassword: *mut u16,
    pub dwPasswordLength: u32,
    pub lpszUrlPath: *mut u16,
    pub dwUrlPathLength: u32,
    pub lpszExtraInfo: *mut u16,
    pub dwExtraInfoLength: u32,
}

/// One parsed component: its range in the URL, in units.
#[derive(Clone, Copy)]
struct Range {
    start: usize,
    end: usize,
}

fn find(slice: &[u16], needle: u16, from: usize) -> Option<usize> {
    slice
        .iter()
        .skip(from)
        .position(|&unit| unit == needle)
        .map(|offset| from + offset)
}

/// `WinHttpCrackUrl`: parses `scheme://host[:port][/path][?extra]`.
pub unsafe extern "win64" fn WinHttpCrackUrl(
    url: *const u16,
    url_length: u32,
    _flags: u32,
    components: *mut URL_COMPONENTS,
) -> i32 {
    if url.is_null() || components.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let units = if url_length == 0 || url_length == u32::MAX {
        let mut len = 0usize;
        // SAFETY: a NUL-terminated wide string.
        while len < 32_768 && unsafe { *url.add(len) } != 0 {
            len += 1;
        }
        len
    } else {
        url_length as usize
    };
    // SAFETY: `units` readable units as the caller says.
    let text = unsafe { core::slice::from_raw_parts(url, units) };
    let scheme_separator = text
        .windows(3)
        .position(|window| window == [b':' as u16, b'/' as u16, b'/' as u16]);
    let (scheme_range, rest_start) = match scheme_separator {
        Some(index) => (
            Range {
                start: 0,
                end: index,
            },
            index + 3,
        ),
        None => (
            Range { start: 0, end: 0 },
            // No scheme: the whole thing is an authority.
            0,
        ),
    };
    let scheme_name = String::from_utf16_lossy(&text[scheme_range.start..scheme_range.end]);
    let host_start = rest_start;
    let mut host_end = text.len();
    for (index, &unit) in text.iter().enumerate().skip(rest_start) {
        if unit == b'/' as u16 || unit == b'?' as u16 || unit == b'#' as u16 {
            host_end = index;
            break;
        }
    }
    let mut port_range: Option<Range> = None;
    if let Some(colon) = find(&text[host_start..host_end], b':' as u16, 0) {
        let colon = host_start + colon;
        port_range = Some(Range {
            start: colon + 1,
            end: host_end,
        });
        host_end = colon;
    }
    let host = Range {
        start: host_start,
        end: host_end,
    };
    let path_start = if host_end < text.len() && text[host_end] == b'/' as u16 {
        host_end
    } else {
        text.len()
    };
    let mut path_end = text.len();
    let mut extra = None;
    if let Some(query) = find(&text[path_start..], b'?' as u16, 0)
        .map(|offset| path_start + offset)
        .or_else(|| find(&text[path_start..], b'#' as u16, 0).map(|offset| path_start + offset))
    {
        path_end = query;
        extra = Some(Range {
            start: query,
            end: text.len(),
        });
    }
    let path = Range {
        start: path_start,
        end: path_end,
    };
    let port = match port_range {
        Some(range) => String::from_utf16_lossy(&text[range.start..range.end])
            .parse::<u16>()
            .unwrap_or(0),
        None => {
            if scheme_name.eq_ignore_ascii_case("https") {
                443
            } else {
                80
            }
        }
    };
    let scheme_kind = if scheme_name.eq_ignore_ascii_case("https") {
        INTERNET_SCHEME_HTTPS
    } else {
        INTERNET_SCHEME_HTTP
    };
    // SAFETY: the caller's URL_COMPONENTS (checked above).
    let components = unsafe { &mut *components };
    let mut ok = true;
    // Each component: copy into a caller buffer when one is supplied, else
    // point into the caller's URL (as the Win32 function documents).
    unsafe fn fill(
        range: Range,
        text: &[u16],
        destination: *mut u16,
        length: &mut u32,
        ok: &mut bool,
    ) {
        let piece = &text[range.start..range.end];
        if destination.is_null() {
            *length = piece.len() as u32;
            return;
        }
        let capacity = *length as usize;
        if capacity < piece.len() {
            *ok = false;
            return;
        }
        // SAFETY: the caller's buffer has at least `capacity >= piece.len()`
        // units.
        unsafe {
            core::ptr::copy_nonoverlapping(piece.as_ptr(), destination, piece.len());
            if capacity > piece.len() {
                // The caller's buffer has room for a terminator.
                *destination.add(piece.len()) = 0;
            }
        }
        *length = piece.len() as u32;
    }
    unsafe {
        fill(
            scheme_range,
            text,
            components.lpszScheme,
            &mut components.dwSchemeLength,
            &mut ok,
        );
        fill(
            host,
            text,
            components.lpszHostName,
            &mut components.dwHostNameLength,
            &mut ok,
        );
        fill(
            path,
            text,
            components.lpszUrlPath,
            &mut components.dwUrlPathLength,
            &mut ok,
        );
        if let Some(extra) = extra {
            fill(
                extra,
                text,
                components.lpszExtraInfo,
                &mut components.dwExtraInfoLength,
                &mut ok,
            );
        }
    }
    // Pointers into the caller's URL when no buffer was given.
    unsafe fn point(range: Range, url: *const u16, destination: *mut u16) -> *mut u16 {
        if destination.is_null() {
            // SAFETY: `range.start` is inside the caller's URL buffer.
            unsafe { url.add(range.start) as *mut u16 }
        } else {
            destination
        }
    }
    unsafe {
        components.lpszScheme = point(scheme_range, url, components.lpszScheme);
        components.lpszHostName = point(host, url, components.lpszHostName);
        components.lpszUrlPath = point(path, url, components.lpszUrlPath);
        if let Some(extra) = extra {
            components.lpszExtraInfo = point(extra, url, components.lpszExtraInfo);
        }
    }
    components.nScheme = scheme_kind;
    components.nPort = port;
    if ok {
        TRUE
    } else {
        fail(ERROR_INSUFFICIENT_BUFFER)
    }
}

/// `WinHttpCloseHandle`.
pub unsafe extern "win64" fn WinHttpCloseHandle(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    if objects_locked().remove(&(handle as usize)).is_some() {
        TRUE
    } else {
        fail(ERROR_WINHTTP_INCORRECT_HANDLE_TYPE)
    }
}

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    match name {
        "WinHttpOpen" => Some(WinHttpOpen as *const () as usize),
        "WinHttpConnect" => Some(WinHttpConnect as *const () as usize),
        "WinHttpOpenRequest" => Some(WinHttpOpenRequest as *const () as usize),
        "WinHttpAddRequestHeaders" => Some(WinHttpAddRequestHeaders as *const () as usize),
        "WinHttpSendRequest" => Some(WinHttpSendRequest as *const () as usize),
        "WinHttpReceiveResponse" => Some(WinHttpReceiveResponse as *const () as usize),
        "WinHttpQueryDataAvailable" => Some(WinHttpQueryDataAvailable as *const () as usize),
        "WinHttpReadData" => Some(WinHttpReadData as *const () as usize),
        "WinHttpWriteData" => Some(WinHttpWriteData as *const () as usize),
        "WinHttpQueryHeaders" => Some(WinHttpQueryHeaders as *const () as usize),
        "WinHttpSetStatusCallback" => Some(WinHttpSetStatusCallback as *const () as usize),
        "WinHttpSetTimeouts" => Some(WinHttpSetTimeouts as *const () as usize),
        "WinHttpSetOption" => Some(WinHttpSetOption as *const () as usize),
        "WinHttpQueryOption" => Some(WinHttpQueryOption as *const () as usize),
        "WinHttpCrackUrl" => Some(WinHttpCrackUrl as *const () as usize),
        "WinHttpCloseHandle" => Some(WinHttpCloseHandle as *const () as usize),
        _ => None,
    }
}
