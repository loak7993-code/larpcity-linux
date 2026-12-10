//! `ws2_32.dll` over the host's POSIX sockets, natively on Linux.
//!
//! larp-hle forwards the title's Winsock imports to the host's own system
//! DLL; on Linux there is no such DLL, so this module is the export table
//! those lookups land on (see [`crate::sys_kernel32::export_for`] and
//! [`crate::Win32::library`]). Every symbol is a `SOCKET` value this module
//! owns: `socket`/`accept` hand out ids from a process-wide table, so an id
//! that was closed (or never made here) is `WSAENOTSOCK` rather than a
//! descriptor of some unrelated file. Errors are the Winsock codes
//! (`WSAGetLastError`), and an unreachable network is an honest error, never
//! an abort.
//!
//! Ordinals follow the public `ws2_32.dll` table that Windows has kept
//! stable for compatibility (`#1` accept, `#23` socket, `#115` `WSAStartup`,
//! `#151` `__WSAFDIsSet`); a name and its ordinal resolve to the same
//! function. The ANSI name lookup functions (`gethostbyname`, `getaddrinfo`,
//! ...) are real: they build the Windows structures over `libc`'s resolver,
//! and `freeaddrinfo` frees what `getaddrinfo` allocated.
//!
//! Everything is Win64 (`extern "win64"`) because the title calls through
//! the address `GetProcAddress` hands out.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::upper_case_acronyms,
    clippy::too_many_arguments
)]

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::net::ToSocketAddrs;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Win32::Foundation::{GetLastError, SetLastError};

type Socket = usize;

const INVALID_SOCKET: Socket = !0;
const SOCKET_ERROR: i32 = -1;

// Winsock error codes.
const WSAEINTR: i32 = 10004;
const WSAEACCES: i32 = 10013;
const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAEMFILE: i32 = 10024;
const WSAEWOULDBLOCK: i32 = 10035;
const WSAEINPROGRESS: i32 = 10036;
const WSAEALREADY: i32 = 10037;
const WSAENOTSOCK: i32 = 10038;
const WSAEDESTADDRREQ: i32 = 10039;
const WSAEMSGSIZE: i32 = 10040;
const WSAEPROTOTYPE: i32 = 10041;
const WSAENOPROTOOPT: i32 = 10042;
const WSAEPROTONOSUPPORT: i32 = 10043;
const WSAESOCKTNOSUPPORT: i32 = 10044;
const WSAEOPNOTSUPP: i32 = 10045;
const WSAEAFNOSUPPORT: i32 = 10047;
const WSAEADDRINUSE: i32 = 10048;
const WSAEADDRNOTAVAIL: i32 = 10049;
const WSAENETDOWN: i32 = 10050;
const WSAENETUNREACH: i32 = 10051;
const WSAENETRESET: i32 = 10052;
const WSAECONNABORTED: i32 = 10053;
const WSAECONNRESET: i32 = 10054;
const WSAENOBUFS: i32 = 10055;
const WSAEISCONN: i32 = 10056;
const WSAENOTCONN: i32 = 10057;
const WSAESHUTDOWN: i32 = 10058;
const WSAETIMEDOUT: i32 = 10060;
const WSAECONNREFUSED: i32 = 10061;
const WSAEHOSTUNREACH: i32 = 10065;
const WSAHOST_NOT_FOUND: i32 = 11001;
const WSATRY_AGAIN: i32 = 11002;
const WSANO_RECOVERY: i32 = 11003;
const WSANO_DATA: i32 = 11004;

// Socket families, as Windows and Linux spell them.
const AF_UNSPEC: c_int = 0;
const AF_INET: c_int = 2;
const AF_INET6_WIN: c_int = 23;
const AF_INET6: c_int = 10;

// Socket types and protocols (the Winsock and POSIX values agree).
const SOCK_STREAM: c_int = 1;
const SOCK_DGRAM: c_int = 2;
const SOCK_RAW: c_int = 3;
const SGD_MSG: c_int = 0x4000; // MSG_NOSIGNAL on Linux: no SIGPIPE on send.

// ioctlsocket commands.
const FIONBIO_WIN: u32 = 0x8004_667E;
const FIONREAD_WIN: u32 = 0x4004_667F;

// WSAIoctl extension-function pointers.
const SIO_GET_EXTENSION_FUNCTION_POINTER: u32 = 0xC800_0006;

const WSA_FLAG_OVERLAPPED: u32 = 1;

/// `WSADATA`, as `WSAStartup` fills it.
#[repr(C)]
pub struct WSADATA {
    pub wVersion: u16,
    pub wHighVersion: u16,
    pub szDescription: [u8; 257],
    pub szSystemStatus: [u8; 129],
    pub iMaxSockets: u16,
    pub iMaxUdpDg: u16,
    pub lpVendorInfo: *mut u8,
}

/// `WSABUF` on x64: a 32-bit length, then a pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WSABUF {
    pub len: u32,
    pub buf: *mut u8,
}

/// `WSAPOLLFD`: a `SOCKET`, then two 16-bit event words.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WSAPOLLFD {
    pub fd: Socket,
    pub events: i16,
    pub revents: i16,
}

/// `fd_set` for `select`/`__WSAFDIsSet`: a count and up to 64 sockets.
#[repr(C)]
pub struct FD_SET {
    pub fd_count: u32,
    pub fd_array: [Socket; 64],
}

/// `TIMEVAL` on Win64: two 32-bit longs, unlike Linux's two 64-bit longs.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TIMEVAL {
    pub tv_sec: i32,
    pub tv_usec: i32,
}

/// `HOSTENT`, as the title reads it (`h_addrtype`/`h_length` are shorts).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HOSTENT {
    pub h_name: *mut c_char,
    pub h_aliases: *mut *mut c_char,
    pub h_addrtype: i16,
    pub h_length: i16,
    pub h_addr_list: *mut *mut c_char,
}

/// One `SOCKET_ADDRESS`.
#[repr(C)]
pub struct SOCKET_ADDRESS {
    pub lpSockaddr: *const u8,
    pub iSockaddrLength: i32,
}

/// `WSAMSG`, for `WSASendMsg`.
#[repr(C)]
pub struct WSAMSG {
    pub name: *const u8,
    pub namelen: i32,
    pub lpBuffers: *mut WSABUF,
    pub dwBufferCount: u32,
    pub Control: WSABUF,
    pub dwFlags: u32,
}

/// The Windows `ADDRINFOA` this module builds over the resolver.
#[repr(C)]
pub struct ADDRINFOA {
    pub ai_flags: i32,
    pub ai_family: i32,
    pub ai_socktype: i32,
    pub ai_protocol: i32,
    pub ai_addrlen: usize,
    pub ai_canonname: *mut c_char,
    pub ai_addr: *mut u8,
    pub ai_next: *mut ADDRINFOA,
}

// =====================================================================
// Socket handles
// =====================================================================

fn sockets() -> &'static Mutex<HashMap<usize, c_int>> {
    static SOCKETS: OnceLock<Mutex<HashMap<usize, c_int>>> = OnceLock::new();
    SOCKETS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn sockets_locked() -> std::sync::MutexGuard<'static, HashMap<usize, c_int>> {
    sockets().lock().unwrap_or_else(|error| error.into_inner())
}

fn add_socket(fd: c_int) -> Socket {
    static NEXT: AtomicUsize = AtomicUsize::new(0x1000);
    let handle = NEXT.fetch_add(4, Ordering::Relaxed);
    sockets_locked().insert(handle, fd);
    handle
}

fn fd_of(handle: Socket) -> Option<c_int> {
    sockets_locked().get(&handle).copied()
}

/// The last error a Winsock call reported: the Win32 thread error, as Wine
/// aliases it (`WSAGetLastError` is `GetLastError`).
fn error_now() -> i32 {
    GetLastError() as i32
}

fn fail(code: i32) -> i32 {
    SetLastError(code as u32);
    SOCKET_ERROR
}

fn invalid(code: i32) -> Socket {
    SetLastError(code as u32);
    INVALID_SOCKET
}

/// The Winsock error for the host's `errno`.
fn wsa_error(errno: i32) -> i32 {
    match errno {
        4 => WSAEINTR,            // EINTR
        9 => 10009,               // EBADF
        13 | 1 => WSAEACCES,      // EACCES, EPERM
        14 => WSAEFAULT,          // EFAULT
        22 => WSAEINVAL,          // EINVAL
        23 | 24 => WSAEMFILE,     // ENFILE, EMFILE
        11 => WSAEWOULDBLOCK,     // EAGAIN/EWOULDBLOCK
        115 => WSAEINPROGRESS,    // EINPROGRESS
        114 => WSAEALREADY,       // EALREADY
        88 => WSAENOTSOCK,        // ENOTSOCK
        89 => WSAEDESTADDRREQ,    // EDESTADDRREQ
        90 => WSAEMSGSIZE,        // EMSGSIZE
        91 => WSAEPROTOTYPE,      // EPROTOTYPE
        92 => WSAENOPROTOOPT,     // ENOPROTOOPT
        93 => WSAEPROTONOSUPPORT, // EPROTONOSUPPORT
        94 => WSAESOCKTNOSUPPORT, // ESOCKTNOSUPPORT
        95 | 97 => WSAEOPNOTSUPP, // EOPNOTSUPP, EAFNOSUPPORT (mapped below)
        98 => WSAEADDRINUSE,      // EADDRINUSE
        99 => WSAEADDRNOTAVAIL,   // EADDRNOTAVAIL
        100 => WSAENETDOWN,       // ENETDOWN
        101 => WSAENETUNREACH,    // ENETUNREACH
        102 => WSAENETRESET,      // ENETRESET
        103 => WSAECONNABORTED,   // ECONNABORTED
        104 => WSAECONNRESET,     // ECONNRESET
        105 => WSAENOBUFS,        // ENOBUFS
        106 => WSAEISCONN,        // EISCONN
        107 => WSAENOTCONN,       // ENOTCONN
        108 => WSAESHUTDOWN,      // ESHUTDOWN
        110 => WSAETIMEDOUT,      // ETIMEDOUT
        111 => WSAECONNREFUSED,   // ECONNREFUSED
        112 => WSAEHOSTUNREACH,   // EHOSTUNREACH
        _ => WSAEINVAL,
    }
}

fn fail_errno() -> i32 {
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    let code = if errno == 97 {
        WSAEAFNOSUPPORT
    } else {
        wsa_error(errno)
    };
    fail(code)
}

/// Adapts a Windows `sockaddr` (family 2 or 23, both little-endian) to its
/// Linux spelling, keeping the caller's bytes in a local buffer.
fn to_linux_sockaddr(addr: *const u8, len: i32) -> Option<([u8; 128], u32)> {
    if addr.is_null() || !(2..=128).contains(&len) {
        return None;
    }
    let len = len as usize;
    let mut buffer = [0u8; 128];
    // SAFETY: the caller says `len` bytes are readable there.
    unsafe { core::ptr::copy_nonoverlapping(addr, buffer.as_mut_ptr(), len) };
    let family = u16::from_ne_bytes([buffer[0], buffer[1]]);
    let linux_family: u16 = match c_int::from(family) {
        AF_INET => AF_INET as u16,
        AF_INET6_WIN => AF_INET6 as u16,
        other => other as u16,
    };
    buffer[0..2].copy_from_slice(&linux_family.to_ne_bytes());
    Some((buffer, len as u32))
}

/// Rewrites a Linux family back to the Winsock spelling in place.
fn from_linux_family(buffer: &mut [u8]) {
    if buffer.len() < 2 {
        return;
    }
    let family = u16::from_ne_bytes([buffer[0], buffer[1]]);
    let windows: u16 = match c_int::from(family) {
        AF_INET => AF_INET as u16,
        AF_INET6 => AF_INET6_WIN as u16,
        other => other as u16,
    };
    buffer[0..2].copy_from_slice(&windows.to_ne_bytes());
}

// =====================================================================
// Startup, errors, byte order
// =====================================================================

pub unsafe extern "win64" fn WSAStartup(version: u16, data: *mut WSADATA) -> i32 {
    // Wine (and Windows in practice) accepts any nonzero version up to
    // 2.2 and answers with what it will speak; a title that asks for
    // "version 2" gets 2 back rather than WSAVERNOTSUPPORTED. Zero is the
    // one request that is refused.
    if version == 0 {
        return 10_092; // WSAVERNOTSUPPORTED
    }
    let negotiated = version.min(0x0202);
    if !data.is_null() {
        // A local value, zeroed, then written once to the caller's buffer.
        // SAFETY: every field of WSADATA is plain data.
        let mut value: WSADATA = unsafe { core::mem::zeroed() };
        value.wVersion = negotiated;
        value.wHighVersion = 0x0202;
        let description = b"larp native Winsock";
        value.szDescription[..description.len()].copy_from_slice(description);
        let status = b"Running";
        value.szSystemStatus[..status.len()].copy_from_slice(status);
        value.iMaxSockets = 0xFFFF;
        value.iMaxUdpDg = 65_507;
        // SAFETY: the caller passed room for a WSADATA (408 bytes on x64).
        unsafe { core::ptr::write(data, value) };
    }
    0
}

pub unsafe extern "win64" fn WSACleanup() -> i32 {
    0
}

pub unsafe extern "win64" fn WSAGetLastError() -> i32 {
    error_now()
}

pub unsafe extern "win64" fn WSASetLastError(code: i32) {
    SetLastError(code as u32);
}

pub unsafe extern "win64" fn htons(value: u16) -> u16 {
    u16::from_be(value)
}

pub unsafe extern "win64" fn htonl(value: u32) -> u32 {
    u32::from_be(value)
}

pub unsafe extern "win64" fn ntohs(value: u16) -> u16 {
    u16::from_be(value)
}

pub unsafe extern "win64" fn ntohl(value: u32) -> u32 {
    u32::from_be(value)
}

/// `inet_addr`: dotted quad to a network-order `u_long`, `INADDR_NONE` when
/// it is not one.
pub unsafe extern "win64" fn inet_addr(text: *const c_char) -> u32 {
    if text.is_null() {
        return u32::MAX;
    }
    // SAFETY: the caller passed a NUL-terminated string.
    let text = unsafe { std::ffi::CStr::from_ptr(text) }.to_string_lossy();
    match text.parse::<std::net::Ipv4Addr>() {
        Ok(address) => u32::from_ne_bytes(address.octets()),
        Err(_) => u32::MAX,
    }
}

thread_local! {
    /// The buffer `inet_ntoa` points into: per-thread, as Winsock's is.
    static INET_NTOA: core::cell::RefCell<[u8; 16]> = const { core::cell::RefCell::new([0; 16]) };
}

/// `inet_ntoa`: a network-order `u_long` as dotted text in a thread-static
/// buffer.
pub unsafe extern "win64" fn inet_ntoa(address: u32) -> *const c_char {
    let octets = address.to_ne_bytes();
    let text = format!("{}.{}.{}.{}", octets[0], octets[1], octets[2], octets[3]);
    INET_NTOA.with(|buffer| {
        let mut buffer = buffer.borrow_mut();
        buffer.fill(0);
        let bytes = text.as_bytes();
        let len = bytes.len().min(buffer.len() - 1);
        buffer[..len].copy_from_slice(&bytes[..len]);
        buffer.as_ptr().cast()
    })
}

/// The host's name, in the caller's buffer.
pub unsafe extern "win64" fn gethostname(name: *mut c_char, len: i32) -> i32 {
    if name.is_null() || len <= 0 {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller passed `len` writable bytes.
    let written = unsafe { libc::gethostname(name, len as usize) };
    if written == 0 {
        // SAFETY: the caller's buffer has `len` bytes; the last is ours.
        unsafe { name.add(len as usize - 1).write(0) };
        0
    } else {
        fail_errno()
    }
}

// =====================================================================
// Sockets
// =====================================================================

fn linux_family(family: c_int) -> Option<c_int> {
    match family {
        AF_UNSPEC => Some(AF_UNSPEC),
        AF_INET => Some(AF_INET),
        AF_INET6_WIN => Some(AF_INET6),
        _ => None,
    }
}

pub unsafe extern "win64" fn socket(family: c_int, kind: c_int, protocol: c_int) -> Socket {
    let Some(linux_family) = linux_family(family) else {
        return invalid(WSAEAFNOSUPPORT);
    };
    let socket_type = kind & 0xFF;
    if !matches!(socket_type, SOCK_STREAM | SOCK_DGRAM | SOCK_RAW) {
        return invalid(WSAESOCKTNOSUPPORT);
    }
    // SAFETY: plain arguments to the C library.
    let fd = unsafe { libc::socket(linux_family, socket_type, protocol) };
    if fd < 0 {
        invalid(fail_errno_code())
    } else {
        add_socket(fd)
    }
}

fn fail_errno_code() -> i32 {
    let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    if errno == 97 {
        WSAEAFNOSUPPORT
    } else {
        wsa_error(errno)
    }
}

pub unsafe extern "win64" fn closesocket(handle: Socket) -> i32 {
    let fd = sockets_locked().remove(&handle);
    match fd {
        Some(fd) => {
            // SAFETY: a descriptor this table handed out and just removed.
            unsafe { libc::close(fd) };
            0
        }
        None => fail(WSAENOTSOCK),
    }
}

pub unsafe extern "win64" fn bind(handle: Socket, name: *const u8, len: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    let Some((address, len)) = to_linux_sockaddr(name, len) else {
        return fail(WSAEFAULT);
    };
    // SAFETY: a socket of ours and a converted address.
    let result = unsafe { libc::bind(fd, address.as_ptr().cast(), len) };
    if result == 0 { 0 } else { fail_errno() }
}

pub unsafe extern "win64" fn connect(handle: Socket, name: *const u8, len: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    let Some((address, len)) = to_linux_sockaddr(name, len) else {
        return fail(WSAEFAULT);
    };
    // SAFETY: a socket of ours and a converted address.
    let result = unsafe { libc::connect(fd, address.as_ptr().cast(), len) };
    if result == 0 { 0 } else { fail_errno() }
}

pub unsafe extern "win64" fn WSAConnect(
    handle: Socket,
    name: *const u8,
    len: i32,
    _caller_data: *const c_void,
    _callee_data: *mut c_void,
    _sqos: *const c_void,
    _gqos: *const c_void,
) -> i32 {
    // QUALITY OF SERVICE is not modelled; the connect itself is.
    unsafe { connect(handle, name, len) }
}

pub unsafe extern "win64" fn listen(handle: Socket, backlog: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    // SOMAXCONN (0x7FFFFFFF) is larger than any host's queue.
    let backlog = backlog.clamp(1, 4096);
    // SAFETY: a socket of ours.
    let result = unsafe { libc::listen(fd, backlog) };
    if result == 0 { 0 } else { fail_errno() }
}

pub unsafe extern "win64" fn accept(handle: Socket, name: *mut u8, len: *mut i32) -> Socket {
    let Some(fd) = fd_of(handle) else {
        return invalid(WSAENOTSOCK);
    };
    let mut address = [0u8; 128];
    let mut address_len: u32 = 128;
    // SAFETY: a socket of ours and a local address buffer.
    let accepted = unsafe { libc::accept(fd, address.as_mut_ptr().cast(), &mut address_len) };
    if accepted < 0 {
        return invalid(fail_errno_code());
    }
    if !name.is_null() && !len.is_null() {
        // SAFETY: the caller passed an out pointer and its length.
        let capacity = unsafe { *len }.max(0) as usize;
        let count = (address_len as usize).min(capacity);
        from_linux_family(&mut address[..address_len as usize]);
        // SAFETY: the caller's buffer holds `capacity` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(address.as_ptr(), name, count);
            *len = address_len as i32;
        }
    }
    add_socket(accepted)
}

pub unsafe extern "win64" fn send(handle: Socket, buffer: *const u8, len: i32, flags: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if len < 0 || (buffer.is_null() && len != 0) {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller's buffer holds `len` bytes.
    let sent = unsafe { libc::send(fd, buffer.cast(), len as usize, flags | SGD_MSG) };
    if sent < 0 { fail_errno() } else { sent as i32 }
}

pub unsafe extern "win64" fn recv(handle: Socket, buffer: *mut u8, len: i32, flags: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if len < 0 || (buffer.is_null() && len != 0) {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller's buffer holds `len` bytes.
    let received = unsafe { libc::recv(fd, buffer.cast(), len as usize, flags) };
    if received < 0 {
        fail_errno()
    } else {
        received as i32
    }
}

pub unsafe extern "win64" fn sendto(
    handle: Socket,
    buffer: *const u8,
    len: i32,
    flags: i32,
    to: *const u8,
    to_len: i32,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if len < 0 || (buffer.is_null() && len != 0) {
        return fail(WSAEFAULT);
    }
    let Some((address, address_len)) = to_linux_sockaddr(to, to_len) else {
        return fail(WSAEFAULT);
    };
    // SAFETY: a socket of ours, the caller's buffer, a converted address.
    let sent = unsafe {
        libc::sendto(
            fd,
            buffer.cast(),
            len as usize,
            flags | SGD_MSG,
            address.as_ptr().cast(),
            address_len,
        )
    };
    if sent < 0 { fail_errno() } else { sent as i32 }
}

pub unsafe extern "win64" fn recvfrom(
    handle: Socket,
    buffer: *mut u8,
    len: i32,
    flags: i32,
    from: *mut u8,
    from_len: *mut i32,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if len < 0 || (buffer.is_null() && len != 0) {
        return fail(WSAEFAULT);
    }
    let mut address = [0u8; 128];
    let mut address_len: u32 = 128;
    // SAFETY: a socket of ours, the caller's buffer, a local address.
    let received = unsafe {
        libc::recvfrom(
            fd,
            buffer.cast(),
            len as usize,
            flags,
            address.as_mut_ptr().cast(),
            &mut address_len,
        )
    };
    if received < 0 {
        return fail_errno();
    }
    if !from.is_null() && !from_len.is_null() {
        // SAFETY: the caller passed an out pointer and its length.
        let capacity = unsafe { *from_len }.max(0) as usize;
        let count = (address_len as usize).min(capacity);
        from_linux_family(&mut address[..address_len as usize]);
        // SAFETY: the caller's buffer holds `capacity` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(address.as_ptr(), from, count);
            *from_len = address_len as i32;
        }
    }
    received as i32
}

pub unsafe extern "win64" fn shutdown(handle: Socket, how: i32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if !matches!(how, 0..=2) {
        return fail(WSAEINVAL);
    }
    // SAFETY: a socket of ours; SD_* and SHUT_* agree.
    let result = unsafe { libc::shutdown(fd, how) };
    if result == 0 { 0 } else { fail_errno() }
}

pub unsafe extern "win64" fn getpeername(handle: Socket, name: *mut u8, len: *mut i32) -> i32 {
    unsafely_getname(handle, name, len, false)
}

pub unsafe extern "win64" fn getsockname(handle: Socket, name: *mut u8, len: *mut i32) -> i32 {
    unsafely_getname(handle, name, len, true)
}

fn unsafely_getname(handle: Socket, name: *mut u8, len: *mut i32, local: bool) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if name.is_null() || len.is_null() {
        return fail(WSAEFAULT);
    }
    let mut address = [0u8; 128];
    let mut address_len: u32 = 128;
    // SAFETY: a socket of ours, a local address buffer.
    let result = unsafe {
        if local {
            libc::getsockname(fd, address.as_mut_ptr().cast(), &mut address_len)
        } else {
            libc::getpeername(fd, address.as_mut_ptr().cast(), &mut address_len)
        }
    };
    if result != 0 {
        return fail_errno();
    }
    // SAFETY: the caller passed a writable buffer and its length.
    let capacity = unsafe { *len }.max(0) as usize;
    let count = (address_len as usize).min(capacity);
    from_linux_family(&mut address[..address_len as usize]);
    // SAFETY: the caller's buffer holds `capacity` bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(address.as_ptr(), name, count);
        *len = address_len as i32;
    }
    0
}

/// Maps the Winsock option level and name onto the host's.
fn linux_option(level: i32, name: i32) -> (i32, i32) {
    if level == 0xFFFF {
        // SOL_SOCKET: the Winsock SO_* numbers are not the POSIX ones.
        let converted = match name {
            0x0004 => 2,  // SO_REUSEADDR
            0x1001 => 7,  // SO_SNDBUF
            0x1002 => 8,  // SO_RCVBUF
            0x1005 => 21, // SO_SNDTIMEO
            0x1006 => 20, // SO_RCVTIMEO
            0x1007 => 4,  // SO_ERROR
            0x1008 => 3,  // SO_TYPE
            0x0008 => 9,  // SO_KEEPALIVE
            0x0020 => 6,  // SO_BROADCAST
            0x0080 => 13, // SO_LINGER
            other => other,
        };
        (1, converted) // SOL_SOCKET
    } else if level == 0 {
        (0, name) // IPPROTO_IP: the IP_* numbers agree
    } else {
        (level, name)
    }
}

pub unsafe extern "win64" fn getsockopt(
    handle: Socket,
    level: i32,
    name: i32,
    value: *mut u8,
    len: *mut i32,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if value.is_null() || len.is_null() {
        return fail(WSAEFAULT);
    }
    let (level, name) = linux_option(level, name);
    // SAFETY: the caller passed a writable option buffer and its length.
    let mut option_len = unsafe { *len }.max(0) as u32;
    let result = unsafe { libc::getsockopt(fd, level, name, value.cast(), &mut option_len) };
    if result == 0 {
        // SAFETY: the caller's out pointer (checked above).
        unsafe { *len = option_len as i32 };
        0
    } else {
        fail_errno()
    }
}

pub unsafe extern "win64" fn setsockopt(
    handle: Socket,
    level: i32,
    name: i32,
    value: *const u8,
    len: i32,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if value.is_null() || len < 0 {
        return fail(WSAEFAULT);
    }
    let (level, name) = linux_option(level, name);
    // SAFETY: the caller's option buffer holds `len` bytes.
    let result = unsafe { libc::setsockopt(fd, level, name, value.cast(), len as u32) };
    if result == 0 { 0 } else { fail_errno() }
}

pub unsafe extern "win64" fn ioctlsocket(handle: Socket, command: u32, argument: *mut u32) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if argument.is_null() {
        return fail(WSAEFAULT);
    }
    match command {
        FIONBIO_WIN => {
            // SAFETY: the caller passed a u_long out/in parameter.
            let nonblocking = unsafe { *argument } != 0;
            // SAFETY: a socket of ours.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags < 0 {
                return fail_errno();
            }
            let flags = if nonblocking {
                flags | libc::O_NONBLOCK
            } else {
                flags & !libc::O_NONBLOCK
            };
            // SAFETY: as above.
            if unsafe { libc::fcntl(fd, libc::F_SETFL, flags) } < 0 {
                return fail_errno();
            }
            0
        }
        FIONREAD_WIN => {
            let mut available: c_int = 0;
            // SAFETY: a socket of ours and a local out value.
            if unsafe { libc::ioctl(fd, libc::FIONREAD, &mut available) } < 0 {
                return fail_errno();
            }
            // SAFETY: the caller's out parameter (checked above).
            unsafe { *argument = available.max(0) as u32 };
            0
        }
        _ => fail(WSAEINVAL),
    }
}

/// `select`: the Win32 `fd_set`s over `poll`, so any number of sockets works.
pub unsafe extern "win64" fn select(
    _nfds: i32,
    read: *mut FD_SET,
    write: *mut FD_SET,
    except: *mut FD_SET,
    timeout: *const TIMEVAL,
) -> i32 {
    if read.is_null() && write.is_null() && except.is_null() {
        // No sets: Windows waits out the timeout and reports no events.
        if !timeout.is_null() {
            // SAFETY: the caller passed a TIMEVAL.
            let seconds = unsafe { (*timeout).tv_sec }.max(0) as u64;
            let micros = unsafe { (*timeout).tv_usec }.clamp(0, 999_999) as u64;
            std::thread::sleep(std::time::Duration::from_micros(
                seconds * 1_000_000 + micros,
            ));
        }
        return 0;
    }
    #[derive(Clone, Copy)]
    enum Which {
        Read,
        Write,
        Except,
    }
    let mut entries: Vec<(Which, usize, Socket, c_int)> = Vec::new();
    let mut invalid_socket = false;
    for (which, set) in [
        (Which::Read, read),
        (Which::Write, write),
        (Which::Except, except),
    ] {
        if set.is_null() {
            continue;
        }
        // SAFETY: the caller passed a live fd_set.
        let set = unsafe { &*set };
        let count = (set.fd_count as usize).min(64);
        for index in 0..count {
            let handle = set.fd_array[index];
            match fd_of(handle) {
                Some(fd) => entries.push((which, index, handle, fd)),
                None => invalid_socket = true,
            }
        }
    }
    if invalid_socket {
        return fail(WSAENOTSOCK);
    }
    let mut poll_fds: Vec<libc::pollfd> = entries
        .iter()
        .map(|(which, _, _, fd)| libc::pollfd {
            fd: *fd,
            events: match which {
                Which::Read => libc::POLLIN,
                Which::Write => libc::POLLOUT,
                Which::Except => libc::POLLPRI,
            },
            revents: 0,
        })
        .collect();
    let timeout_ms: c_int = if timeout.is_null() {
        -1
    } else {
        // SAFETY: the caller passed a TIMEVAL.
        let seconds = unsafe { (*timeout).tv_sec }.max(0) as i64;
        let micros = unsafe { (*timeout).tv_usec }.clamp(0, 999_999) as i64;
        (seconds * 1000 + micros / 1000).min(i64::from(c_int::MAX)) as c_int
    };
    // SAFETY: the poll array is ours for the call.
    let ready = unsafe {
        libc::poll(
            poll_fds.as_mut_ptr(),
            poll_fds.len() as libc::nfds_t,
            timeout_ms,
        )
    };
    if ready < 0 {
        return fail_errno();
    }
    let mut ready: [Vec<Socket>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (index, (which, _, handle, _)) in entries.iter().enumerate() {
        let mask = poll_fds[index].revents;
        let wanted = match which {
            Which::Read => mask & (libc::POLLIN | libc::POLLERR | libc::POLLHUP) != 0,
            Which::Write => mask & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0,
            Which::Except => mask & libc::POLLPRI != 0,
        };
        if wanted {
            ready[*which as usize].push(*handle);
        }
    }
    let sets: [Option<*mut FD_SET>; 3] = [Some(read), Some(write), Some(except)];
    let mut total = 0i32;
    for (group, set) in sets.iter().enumerate() {
        let Some(set) = *set else {
            continue;
        };
        let ready = &ready[group];
        // SAFETY: the caller passed this set; the count stays within 64.
        unsafe {
            let set = &mut *set;
            let count = ready.len().min(64);
            set.fd_count = count as u32;
            set.fd_array[..count].copy_from_slice(&ready[..count]);
        }
        total += ready.len() as i32;
    }
    total
}

/// `__WSAFDIsSet`: whether a socket is in a set (ordinal 151).
pub unsafe extern "win64" fn __WSAFDIsSet(handle: Socket, set: *mut FD_SET) -> i32 {
    // A pointer below the first page cannot be a live `fd_set` (and a caller
    // that bound this ordinal to `WSAPoll` passes a small count here): treat
    // it as "not in the set" rather than dereferencing it.
    if set.is_null() || (set as usize) < 0x1000 {
        return 0;
    }
    // SAFETY: the caller passed a live fd_set.
    let set = unsafe { &*set };
    let count = (set.fd_count as usize).min(64);
    i32::from(set.fd_array[..count].contains(&handle))
}

// =====================================================================
// Scatter/gather
// =====================================================================

/// `WSASend`: every buffer goes out in order; returns 0 like Winsock, with
/// the byte count in `sent`.
pub unsafe extern "win64" fn WSASend(
    handle: Socket,
    buffers: *const WSABUF,
    count: u32,
    sent: *mut u32,
    flags: u32,
    _overlapped: *mut c_void,
    _completion: *const c_void,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if buffers.is_null() && count != 0 {
        return fail(WSAEFAULT);
    }
    let mut total = 0u32;
    for index in 0..count as usize {
        // SAFETY: the caller passed `count` WSABUFs.
        let buffer = unsafe { &*buffers.add(index) };
        if buffer.len == 0 {
            continue;
        }
        // SAFETY: the buffer holds `len` bytes as promised.
        let written = unsafe {
            libc::send(
                fd,
                buffer.buf.cast(),
                buffer.len as usize,
                flags as i32 | SGD_MSG,
            )
        };
        if written < 0 {
            if total != 0 {
                break;
            }
            return fail_errno();
        }
        total += written as u32;
        if (written as u32) < buffer.len {
            break;
        }
    }
    if !sent.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *sent = total };
    }
    0
}

/// `WSARecv`: fills the buffers in order.
pub unsafe extern "win64" fn WSARecv(
    handle: Socket,
    buffers: *mut WSABUF,
    count: u32,
    received: *mut u32,
    flags: *mut u32,
    _overlapped: *mut c_void,
    _completion: *const c_void,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    if buffers.is_null() && count != 0 {
        return fail(WSAEFAULT);
    }
    let flags_value = if flags.is_null() {
        0
    } else {
        // SAFETY: the caller's flags in/out.
        unsafe { *flags as i32 }
    };
    let mut total = 0u32;
    for index in 0..count as usize {
        // SAFETY: the caller passed `count` WSABUFs.
        let buffer = unsafe { &*buffers.add(index) };
        if buffer.len == 0 {
            continue;
        }
        // SAFETY: the buffer holds `len` bytes as promised.
        let read = unsafe { libc::recv(fd, buffer.buf.cast(), buffer.len as usize, flags_value) };
        if read < 0 {
            if total != 0 {
                break;
            }
            return fail_errno();
        }
        total += read as u32;
        if (read as u32) < buffer.len {
            break;
        }
    }
    if !received.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *received = total };
    }
    if !flags.is_null() {
        // SAFETY: the caller's flags out.
        unsafe { *flags = 0 };
    }
    0
}

pub unsafe extern "win64" fn WSASendTo(
    handle: Socket,
    buffers: *const WSABUF,
    count: u32,
    sent: *mut u32,
    flags: u32,
    to: *const u8,
    to_len: i32,
    _overlapped: *mut c_void,
    _completion: *const c_void,
) -> i32 {
    let Some(fd) = fd_of(handle) else {
        return fail(WSAENOTSOCK);
    };
    let Some((address, address_len)) = to_linux_sockaddr(to, to_len) else {
        return fail(WSAEFAULT);
    };
    let mut total = 0u32;
    for index in 0..count as usize {
        // SAFETY: the caller passed `count` WSABUFs.
        let buffer = unsafe { &*buffers.add(index) };
        if buffer.len == 0 {
            continue;
        }
        // SAFETY: the buffer holds `len` bytes as promised.
        let written = unsafe {
            libc::sendto(
                fd,
                buffer.buf.cast(),
                buffer.len as usize,
                flags as i32 | SGD_MSG,
                address.as_ptr().cast(),
                address_len,
            )
        };
        if written < 0 {
            if total != 0 {
                break;
            }
            return fail_errno();
        }
        total += written as u32;
    }
    if !sent.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *sent = total };
    }
    0
}

pub unsafe extern "win64" fn WSASendMsg(
    handle: Socket,
    message: *const WSAMSG,
    flags: u32,
    sent: *mut u32,
    _overlapped: *mut c_void,
    _completion: *const c_void,
) -> i32 {
    if message.is_null() {
        return fail(WSAEFAULT);
    }
    // SAFETY: the caller passed a WSAMSG.
    let message = unsafe { &*message };
    unsafe {
        WSASendTo(
            handle,
            message.lpBuffers,
            message.dwBufferCount,
            sent,
            flags,
            message.name,
            message.namelen,
            core::ptr::null_mut(),
            core::ptr::null(),
        )
    }
}

/// `WSAJoinLeaf`: a multicast leaf joins with the address it is given; the
/// datagram that carries the request is the join, as on the host.
pub unsafe extern "win64" fn WSAJoinLeaf(
    handle: Socket,
    name: *const u8,
    len: i32,
    _caller_data: *const WSABUF,
    _callee_data: *mut WSABUF,
    _sqos: *const c_void,
    _gqos: *const c_void,
    _flags: u32,
) -> Socket {
    let empty = WSABUF {
        len: 0,
        buf: core::ptr::null_mut(),
    };
    let mut sent = 0u32;
    // SAFETY: one zero-length buffer: a join notification.
    let result = unsafe {
        WSASendTo(
            handle,
            &empty,
            1,
            &mut sent,
            0,
            name,
            len,
            core::ptr::null_mut(),
            core::ptr::null(),
        )
    };
    if result == 0 { handle } else { INVALID_SOCKET }
}

// =====================================================================
// WSAPoll
// =====================================================================

pub unsafe extern "win64" fn WSAPoll(fds: *mut WSAPOLLFD, count: u32, timeout: i32) -> i32 {
    if fds.is_null() || count == 0 {
        if timeout > 0 {
            std::thread::sleep(std::time::Duration::from_millis(timeout as u64));
        }
        return 0;
    }
    let count = count as usize;
    let mut poll_fds: Vec<libc::pollfd> = Vec::with_capacity(count);
    let mut bad = false;
    for index in 0..count {
        // SAFETY: the caller passed `count` WSAPOLLFDs.
        let entry = unsafe { &*fds.add(index) };
        let events = entry.events;
        let mut linux = 0i16;
        if events & 0x0100 != 0 || events & 0x0001 != 0 {
            linux |= libc::POLLIN;
        }
        if events & 0x0010 != 0 || events & 0x0004 != 0 {
            linux |= libc::POLLOUT;
        }
        if events & 0x0400 != 0 {
            linux |= libc::POLLPRI;
        }
        match fd_of(entry.fd) {
            Some(fd) => poll_fds.push(libc::pollfd {
                fd,
                events: linux,
                revents: 0,
            }),
            None => {
                bad = true;
                poll_fds.push(libc::pollfd {
                    fd: -1,
                    events: 0,
                    revents: libc::POLLNVAL,
                });
            }
        }
    }
    let _ = bad;
    // SAFETY: the poll array is ours for the call.
    let ready = unsafe {
        libc::poll(
            poll_fds.as_mut_ptr(),
            poll_fds.len() as libc::nfds_t,
            timeout,
        )
    };
    if ready < 0 {
        return fail_errno();
    }
    for index in 0..count {
        let mask = poll_fds[index].revents;
        let mut windows = 0i16;
        if mask & (libc::POLLIN | libc::POLLRDNORM) != 0 {
            windows |= 0x0100; // POLLRDNORM
        }
        if mask & (libc::POLLOUT | libc::POLLWRNORM) != 0 {
            windows |= 0x0010; // POLLWRNORM
        }
        if mask & libc::POLLPRI != 0 {
            windows |= 0x0400; // POLLPRI
        }
        if mask & libc::POLLERR != 0 {
            windows |= 0x0001; // POLLERR
        }
        if mask & libc::POLLHUP != 0 {
            windows |= 0x0002; // POLLHUP
        }
        if mask & libc::POLLNVAL != 0 {
            windows |= 0x0004; // POLLNVAL
        }
        // SAFETY: the caller's array of `count` entries.
        unsafe { (*fds.add(index)).revents = windows };
    }
    ready
}

// =====================================================================
// WSAIoctl and ConnectEx
// =====================================================================

struct Guid([u8; 16]);

const WSAID_CONNECTEX: Guid = Guid([
    0xb9, 0x07, 0xa2, 0x25, 0xf3, 0xdd, 0x60, 0x46, 0x8e, 0xe9, 0x76, 0xe5, 0x8c, 0x74, 0x06, 0x3e,
]);
const WSAID_WSASENDMSG: Guid = Guid([
    0x12, 0xe7, 0x41, 0xa4, 0x4f, 0x75, 0xca, 0x43, 0x84, 0xa7, 0x0d, 0xee, 0x44, 0xcf, 0x60, 0x6d,
]);

pub unsafe extern "win64" fn WSAIoctl(
    handle: Socket,
    code: u32,
    input: *mut c_void,
    input_len: u32,
    output: *mut c_void,
    output_len: u32,
    returned: *mut u32,
    _overlapped: *mut c_void,
    _completion: *const c_void,
) -> i32 {
    let _ = (input, input_len);
    if code == SIO_GET_EXTENSION_FUNCTION_POINTER {
        if input.is_null() || output.is_null() || input_len < 16 || output_len < 8 {
            return fail(WSAEFAULT);
        }
        // SAFETY: the caller passed a GUID and an out pointer.
        let guid = unsafe { core::slice::from_raw_parts(input.cast::<u8>(), 16) };
        let function: usize = if guid == WSAID_CONNECTEX.0 {
            ConnectEx as *const () as usize
        } else if guid == WSAID_WSASENDMSG.0 {
            WSASendMsg as *const () as usize
        } else {
            return fail(WSAEOPNOTSUPP);
        };
        // SAFETY: the caller's output buffer holds at least 8 bytes.
        unsafe {
            core::ptr::write_unaligned(output.cast::<usize>(), function);
            if !returned.is_null() {
                *returned = 8;
            }
        }
        return 0;
    }
    if code == FIONBIO_WIN || code == FIONREAD_WIN {
        if output.is_null() {
            return fail(WSAEFAULT);
        }
        // SAFETY: the caller's out pointer.
        let result = unsafe { ioctlsocket(handle, code, output.cast::<u32>()) };
        if result == 0 && !returned.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *returned = 4 };
        }
        return result;
    }
    fail(WSAEOPNOTSUPP)
}

/// `ConnectEx`: blocking connect, then the optional initial send.
pub unsafe extern "win64" fn ConnectEx(
    handle: Socket,
    name: *const u8,
    len: i32,
    send_buffer: *const c_void,
    send_len: u32,
    sent: *mut u32,
    _overlapped: *mut c_void,
) -> i32 {
    if unsafe { connect(handle, name, len) } != 0 {
        return 0;
    }
    if !sent.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *sent = 0 };
    }
    if !send_buffer.is_null() && send_len != 0 {
        // SAFETY: the caller's buffer holds `send_len` bytes.
        let written = unsafe { send(handle, send_buffer.cast(), send_len as i32, 0) };
        if written < 0 {
            return 0;
        }
        if !sent.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *sent = written as u32 };
        }
    }
    1
}

// =====================================================================
// Name resolution
// =====================================================================

/// The host's `struct addrinfo` (glibc/musl layout on 64-bit).
#[repr(C)]
struct LinuxAddrInfo {
    ai_flags: c_int,
    ai_family: c_int,
    ai_socktype: c_int,
    ai_protocol: c_int,
    ai_addrlen: u32,
    ai_addr: *mut c_void,
    ai_canonname: *mut c_char,
    ai_next: *mut LinuxAddrInfo,
}

unsafe extern "C" {
    #[link_name = "getaddrinfo"]
    fn host_getaddrinfo(
        node: *const c_char,
        service: *const c_char,
        hints: *const LinuxAddrInfo,
        result: *mut *mut LinuxAddrInfo,
    ) -> c_int;
    #[link_name = "freeaddrinfo"]
    fn host_freeaddrinfo(result: *mut LinuxAddrInfo);
    #[link_name = "getnameinfo"]
    fn host_getnameinfo(
        addr: *const u8,
        addr_len: u32,
        host: *mut c_char,
        host_len: u32,
        service: *mut c_char,
        service_len: u32,
        flags: c_int,
    ) -> c_int;
}

/// Cuts a Windows `ADDRINFOA` out of a host result, converting the
/// `sockaddr` family (and copying every string: the caller owns the list).
unsafe fn clone_addrinfo(source: *const LinuxAddrInfo) -> *mut ADDRINFOA {
    let source = unsafe { &*source };
    let node = unsafe { libc::malloc(core::mem::size_of::<ADDRINFOA>()) } as *mut ADDRINFOA;
    if node.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: freshly allocated.
    unsafe {
        core::ptr::write_bytes(node.cast::<u8>(), 0, core::mem::size_of::<ADDRINFOA>());
        (*node).ai_flags = source.ai_flags;
        (*node).ai_family = match source.ai_family {
            AF_INET6 => AF_INET6_WIN,
            other => other,
        };
        (*node).ai_socktype = source.ai_socktype;
        (*node).ai_protocol = source.ai_protocol;
        (*node).ai_addrlen = source.ai_addrlen as usize;
    }
    if !source.ai_addr.is_null() && source.ai_addrlen != 0 {
        let length = source.ai_addrlen as usize;
        let address = unsafe { libc::malloc(length) } as *mut u8;
        if !address.is_null() {
            // SAFETY: the host address is `length` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(source.ai_addr.cast::<u8>(), address, length);
                if length >= 2 {
                    from_linux_family(core::slice::from_raw_parts_mut(address, length));
                }
                (*node).ai_addr = address;
            }
        }
    }
    if !source.ai_canonname.is_null() {
        // SAFETY: a NUL-terminated host name.
        let text = unsafe { std::ffi::CStr::from_ptr(source.ai_canonname) };
        let bytes = text.to_bytes_with_nul();
        let copy = unsafe { libc::malloc(bytes.len()) } as *mut c_char;
        if !copy.is_null() {
            // SAFETY: `copy` has room for the string and its NUL.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), copy, bytes.len());
                (*node).ai_canonname = copy;
            }
        }
    }
    node
}

/// Runs the resolver for `node`/`service` and builds a Windows list.
unsafe fn resolve(
    node: *const c_char,
    service: *const c_char,
    hints: *const ADDRINFOA,
    result: *mut *mut ADDRINFOA,
) -> i32 {
    if result.is_null() {
        return WSAEFAULT;
    }
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *result = core::ptr::null_mut() };
    let mut linux_hints = LinuxAddrInfo {
        ai_flags: 0,
        ai_family: AF_UNSPEC,
        ai_socktype: 0,
        ai_protocol: 0,
        ai_addrlen: 0,
        ai_addr: core::ptr::null_mut(),
        ai_canonname: core::ptr::null_mut(),
        ai_next: core::ptr::null_mut(),
    };
    if !hints.is_null() {
        // SAFETY: the caller passed the Windows hints struct.
        let hints = unsafe { &*hints };
        linux_hints.ai_flags = hints.ai_flags;
        linux_hints.ai_family = match hints.ai_family {
            AF_INET6_WIN => AF_INET6,
            other => other,
        };
        linux_hints.ai_socktype = hints.ai_socktype;
        linux_hints.ai_protocol = hints.ai_protocol;
    }
    let mut first: *mut LinuxAddrInfo = core::ptr::null_mut();
    // SAFETY: C strings and hints as the resolver expects.
    let status = unsafe { host_getaddrinfo(node, service, &linux_hints, &mut first) };
    if status != 0 {
        return match status {
            -3 => WSATRY_AGAIN,       // EAI_AGAIN
            -4 => WSANO_RECOVERY,     // EAI_FAIL
            -5 => WSANO_DATA,         // EAI_NODATA
            -6 => WSAEAFNOSUPPORT,    // EAI_FAMILY
            -7 => WSAESOCKTNOSUPPORT, // EAI_SOCKTYPE
            _ => WSAHOST_NOT_FOUND,   // EAI_NONAME and the rest
        };
    }
    let mut head: *mut ADDRINFOA = core::ptr::null_mut();
    let mut tail: *mut ADDRINFOA = core::ptr::null_mut();
    let mut current = first;
    while !current.is_null() {
        // SAFETY: the resolver's list.
        let node = unsafe { clone_addrinfo(current) };
        if !node.is_null() {
            if head.is_null() {
                head = node;
            } else {
                // SAFETY: `tail` is the previous cloned node.
                unsafe { (*tail).ai_next = node };
            }
            tail = node;
        }
        // SAFETY: the resolver's list link.
        current = unsafe { (*current).ai_next };
    }
    // SAFETY: the list came from `getaddrinfo`.
    unsafe { host_freeaddrinfo(first) };
    if head.is_null() {
        return WSANO_DATA;
    }
    // SAFETY: the caller's out pointer (checked above).
    unsafe { *result = head };
    0
}

pub unsafe extern "win64" fn getaddrinfo(
    node: *const c_char,
    service: *const c_char,
    hints: *const ADDRINFOA,
    result: *mut *mut ADDRINFOA,
) -> i32 {
    unsafe { resolve(node, service, hints, result) }
}

pub unsafe extern "win64" fn GetAddrInfoW(
    node: *const u16,
    service: *const u16,
    hints: *const ADDRINFOA,
    result: *mut *mut ADDRINFOA,
) -> i32 {
    let node = if node.is_null() {
        None
    } else {
        // SAFETY: the caller passed a NUL-terminated wide string.
        let text = unsafe { wide_string(node) };
        std::ffi::CString::new(text).ok()
    };
    let service = if service.is_null() {
        None
    } else {
        // SAFETY: the caller passed a NUL-terminated wide string.
        let text = unsafe { wide_string(service) };
        std::ffi::CString::new(text).ok()
    };
    unsafe {
        resolve(
            node.as_ref()
                .map_or(core::ptr::null(), |text| text.as_ptr()),
            service
                .as_ref()
                .map_or(core::ptr::null(), |text| text.as_ptr()),
            hints,
            result,
        )
    }
}

pub unsafe extern "win64" fn GetAddrInfoExA(
    node: *const c_char,
    service: *const c_char,
    namespace: u32,
    provider: *const c_void,
    hints: *const ADDRINFOA,
    result: *mut *mut ADDRINFOA,
    _timeout: *const c_void,
    _overlapped: *mut c_void,
    _completion: *const c_void,
    handle: *mut usize,
) -> i32 {
    let _ = (namespace, provider, handle);
    // The asynchronous form is answered synchronously; the resize handle
    // stays null, which callers that do not wait on it accept.
    unsafe { resolve(node, service, hints, result) }
}

pub unsafe extern "win64" fn GetAddrInfoExW(
    node: *const u16,
    service: *const u16,
    namespace: u32,
    provider: *const c_void,
    hints: *const ADDRINFOA,
    result: *mut *mut ADDRINFOA,
    _timeout: *const c_void,
    _overlapped: *mut c_void,
    _completion: *const c_void,
    handle: *mut usize,
) -> i32 {
    let _ = (namespace, provider, handle);
    unsafe { GetAddrInfoW(node, service, hints, result) }
}

pub unsafe extern "win64" fn freeaddrinfo(mut list: *mut ADDRINFOA) {
    while !list.is_null() {
        // SAFETY: the node came from `getaddrinfo` above.
        unsafe {
            if !(*list).ai_addr.is_null() {
                libc::free((*list).ai_addr.cast());
            }
            if !(*list).ai_canonname.is_null() {
                libc::free((*list).ai_canonname.cast());
            }
            let next = (*list).ai_next;
            libc::free(list.cast());
            list = next;
        }
    }
}

const NI_NUMERICHOST: c_int = 0x02;
const NI_NUMERICSERV: c_int = 0x08;
const NI_NAMEREQD: c_int = 0x04;

unsafe fn name_info(
    addr: *const u8,
    addr_len: i32,
    host: *mut u8,
    host_len: u32,
    service: *mut u8,
    service_len: u32,
    flags: i32,
    wide: bool,
) -> i32 {
    if addr.is_null() || !(2..=128).contains(&addr_len) {
        return WSAEFAULT;
    }
    // SAFETY: the caller passed `addr_len` bytes.
    let address = unsafe { core::slice::from_raw_parts(addr, addr_len as usize) };
    let mut linux = address.to_vec();
    let family = u16::from_ne_bytes([linux[0], linux[1]]);
    let linux_family: u16 = match c_int::from(family) {
        AF_INET => AF_INET as u16,
        AF_INET6_WIN => AF_INET6 as u16,
        other => other as u16,
    };
    linux[0..2].copy_from_slice(&linux_family.to_ne_bytes());
    let mut host_buffer = vec![0u8; host_len.max(1) as usize];
    let mut service_buffer = vec![0u8; service_len.max(1) as usize];
    // SAFETY: a converted address and local buffers.
    let status = unsafe {
        host_getnameinfo(
            linux.as_ptr(),
            linux.len() as u32,
            host_buffer.as_mut_ptr().cast(),
            host_buffer.len() as u32,
            service_buffer.as_mut_ptr().cast(),
            service_buffer.len() as u32,
            flags,
        )
    };
    if status != 0 {
        return if status == -2 || status == -3 || flags & NI_NAMEREQD != 0 {
            WSAHOST_NOT_FOUND
        } else {
            WSANO_DATA
        };
    }
    if !host.is_null() && host_len != 0 {
        if wide {
            let text = String::from_utf8_lossy(&host_buffer).into_owned();
            write_wide(host.cast::<u16>(), host_len as usize, &text);
        } else {
            // SAFETY: the caller's buffer is `host_len` bytes.
            unsafe {
                let count = host_buffer.len().min(host_len as usize);
                core::ptr::copy_nonoverlapping(host_buffer.as_ptr(), host, count);
            }
        }
    }
    if !service.is_null() && service_len != 0 {
        if wide {
            let text = String::from_utf8_lossy(&service_buffer).into_owned();
            write_wide(service.cast::<u16>(), service_len as usize, &text);
        } else {
            // SAFETY: the caller's buffer is `service_len` bytes.
            unsafe {
                let count = service_buffer.len().min(service_len as usize);
                core::ptr::copy_nonoverlapping(service_buffer.as_ptr(), service, count);
            }
        }
    }
    0
}

fn write_wide(destination: *mut u16, units: usize, text: &str) {
    let encoded: Vec<u16> = text.encode_utf16().collect();
    let count = encoded.len().min(units.saturating_sub(1));
    // SAFETY: the caller's buffer has `units` wide units.
    unsafe {
        core::ptr::copy_nonoverlapping(encoded.as_ptr(), destination, count);
        *destination.add(count) = 0;
    }
}

pub unsafe extern "win64" fn getnameinfo(
    addr: *const u8,
    addr_len: i32,
    host: *mut c_char,
    host_len: u32,
    service: *mut c_char,
    service_len: u32,
    flags: i32,
) -> i32 {
    unsafe {
        name_info(
            addr,
            addr_len,
            host.cast(),
            host_len,
            service.cast(),
            service_len,
            flags,
            false,
        )
    }
}

pub unsafe extern "win64" fn GetNameInfoW(
    addr: *const u8,
    addr_len: i32,
    host: *mut u16,
    host_len: u32,
    service: *mut u16,
    service_len: u32,
    flags: i32,
) -> i32 {
    unsafe {
        name_info(
            addr,
            addr_len,
            host.cast(),
            host_len,
            service.cast(),
            service_len,
            flags,
            true,
        )
    }
}

/// A wide (UTF-16) string up to its NUL, as UTF-8.
unsafe fn wide_string(text: *const u16) -> String {
    let mut len = 0usize;
    // SAFETY: the caller passed a NUL-terminated wide string.
    while len < 32_768 && unsafe { *text.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `len` units were read above.
    let units = unsafe { core::slice::from_raw_parts(text, len) };
    String::from_utf16_lossy(units)
}

/// A `HOSTENT` and its data, rebuilt on every lookup in this thread (as the
/// non-reentrant Winsock lookups are).
struct HostStorage {
    name: Vec<u8>,
    aliases: Vec<*mut c_char>,
    addresses: Vec<[u8; 4]>,
    address_ptrs: Vec<*mut c_char>,
    entry: core::mem::MaybeUninit<HOSTENT>,
}

impl Default for HostStorage {
    fn default() -> Self {
        Self {
            name: Vec::new(),
            aliases: Vec::new(),
            addresses: Vec::new(),
            address_ptrs: Vec::new(),
            entry: core::mem::MaybeUninit::uninit(),
        }
    }
}

thread_local! {
    static HOST_STORAGE: core::cell::RefCell<Box<HostStorage>> =
        core::cell::RefCell::new(Box::new(HostStorage::default()));
}

/// Builds a `HOSTENT` for `name` from up to `addresses` IPv4 addresses.
fn hostent(name: &str, addresses: Vec<[u8; 4]>, family: i16) -> *mut HOSTENT {
    HOST_STORAGE.with(|storage| {
        let mut storage = storage.borrow_mut();
        storage.name.clear();
        storage.name.extend_from_slice(name.as_bytes());
        storage.name.push(0);
        storage.aliases.clear();
        storage.aliases.push(core::ptr::null_mut());
        storage.addresses = addresses;
        storage.address_ptrs.clear();
        let base = storage.addresses.as_mut_ptr();
        for index in 0..storage.addresses.len() {
            // SAFETY: `index` is inside the vector.
            storage
                .address_ptrs
                .push(unsafe { base.add(index).cast::<c_char>() });
        }
        storage.address_ptrs.push(core::ptr::null_mut());
        let name_ptr = storage.name.as_mut_ptr().cast();
        let aliases = storage.aliases.as_mut_ptr();
        let address_list = storage.address_ptrs.as_mut_ptr();
        let entry = storage.entry.write(HOSTENT {
            h_name: name_ptr,
            h_aliases: aliases,
            h_addrtype: family,
            h_length: 4,
            h_addr_list: address_list,
        });
        entry as *mut HOSTENT
    })
}

/// The IPv4 addresses a name resolves to, or none.
fn lookup_v4(name: &str) -> Option<Vec<[u8; 4]>> {
    if let Ok(address) = name.parse::<std::net::Ipv4Addr>() {
        return Some(vec![address.octets()]);
    }
    // SAFETY: no pointers; the resolver is thread-safe.
    match name.to_socket_addrs() {
        Ok(addresses) => {
            let list: Vec<[u8; 4]> = addresses
                .filter_map(|address| match address.ip() {
                    std::net::IpAddr::V4(address) => Some(address.octets()),
                    std::net::IpAddr::V6(_) => None,
                })
                .collect();
            (!list.is_empty()).then_some(list)
        }
        Err(_) => None,
    }
}

pub unsafe extern "win64" fn gethostbyname(name: *const c_char) -> *mut HOSTENT {
    if name.is_null() {
        SetLastError(WSAEFAULT as u32);
        return core::ptr::null_mut();
    }
    // SAFETY: the caller passed a NUL-terminated string.
    let text = unsafe { std::ffi::CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    match lookup_v4(&text) {
        Some(addresses) => hostent(&text, addresses, AF_INET as i16),
        None => {
            SetLastError(WSAHOST_NOT_FOUND as u32);
            core::ptr::null_mut()
        }
    }
}

pub unsafe extern "win64" fn gethostbyaddr(
    address: *const c_char,
    len: i32,
    kind: i32,
) -> *mut HOSTENT {
    if address.is_null() || len < 4 || kind != AF_INET {
        SetLastError(WSAEFAULT as u32);
        return core::ptr::null_mut();
    }
    // SAFETY: the caller passed `len` bytes of address.
    let bytes = unsafe { core::slice::from_raw_parts(address.cast::<u8>(), len as usize) };
    let Some(octets) = bytes.get(..4) else {
        SetLastError(WSAEFAULT as u32);
        return core::ptr::null_mut();
    };
    let ip = std::net::Ipv4Addr::new(octets[0], octets[1], octets[2], octets[3]);
    hostent(&ip.to_string(), vec![ip.octets()], AF_INET as i16)
}

/// `WSAAsyncGetHostByName`: the synchronous answer dropped into the
/// caller's buffer (the message is never posted here).
pub unsafe extern "win64" fn WSAAsyncGetHostByName(
    _window: usize,
    _message: u32,
    name: *const c_char,
    buffer: *mut c_char,
    buffer_len: i32,
) -> usize {
    let entry = unsafe { gethostbyname(name) };
    if entry.is_null() || buffer.is_null() || buffer_len < 64 {
        return 0;
    }
    // SAFETY: the caller's buffer holds `buffer_len` bytes.
    unsafe {
        core::ptr::write_unaligned(buffer.cast::<HOSTENT>(), *entry);
    }
    1
}

pub unsafe extern "win64" fn WSAAsyncGetHostByAddr(
    _window: usize,
    _message: u32,
    address: *const c_char,
    len: i32,
    kind: i32,
    buffer: *mut c_char,
    buffer_len: i32,
) -> usize {
    let entry = unsafe { gethostbyaddr(address, len, kind) };
    if entry.is_null() || buffer.is_null() || buffer_len < 64 {
        return 0;
    }
    // SAFETY: the caller's buffer holds `buffer_len` bytes.
    unsafe {
        core::ptr::write_unaligned(buffer.cast::<HOSTENT>(), *entry);
    }
    1
}

/// `WSAConnectByList`: try each address in turn.
pub unsafe extern "win64" fn WSAConnectByList(
    handle: Socket,
    list: *const c_void,
    _local_len: *mut u32,
    _local: *mut c_void,
    remote_len: *mut u32,
    remote: *mut c_void,
    _timeout: *const c_void,
    _reserved: *mut c_void,
) -> i32 {
    if list.is_null() {
        SetLastError(WSAEFAULT as u32);
        return 0;
    }
    // SAFETY: the caller passed a SOCKET_ADDRESS_LIST: a count, pad, then
    // the entries at byte 8.
    let count = unsafe { (list.cast::<i32>()).read_unaligned() }.max(0) as usize;
    let entries = unsafe { list.cast::<u8>().add(8) as *const SOCKET_ADDRESS };
    for index in 0..count {
        // SAFETY: the list has `count` entries.
        let entry = unsafe { &*entries.add(index) };
        if unsafe { connect(handle, entry.lpSockaddr, entry.iSockaddrLength) } == 0 {
            if !remote.is_null() && !remote_len.is_null() {
                // SAFETY: the caller's out buffer and length.
                unsafe {
                    let capacity = *remote_len as usize;
                    let copied = (entry.iSockaddrLength.max(0) as usize).min(capacity);
                    core::ptr::copy_nonoverlapping(entry.lpSockaddr, remote.cast::<u8>(), copied);
                    *remote_len = entry.iSockaddrLength.max(0) as u32;
                }
            }
            return 1;
        }
    }
    0
}

/// `WSAConnectByNameA`: resolve and connect to the first address.
pub unsafe extern "win64" fn WSAConnectByNameA(
    handle: Socket,
    node: *const c_char,
    service: *const c_char,
    _local_len: *mut u32,
    _local: *mut c_void,
    remote_len: *mut u32,
    remote: *mut c_void,
    _timeout: *const c_void,
    _reserved: *mut c_void,
) -> i32 {
    let name = if node.is_null() {
        "localhost".to_owned()
    } else {
        // SAFETY: the caller passed a NUL-terminated string.
        unsafe { std::ffi::CStr::from_ptr(node) }
            .to_string_lossy()
            .into_owned()
    };
    let port = if service.is_null() {
        0u16
    } else {
        // SAFETY: the caller passed a NUL-terminated string.
        let text = unsafe { std::ffi::CStr::from_ptr(service) }.to_string_lossy();
        if let Ok(port) = text.parse::<u16>() {
            port
        } else {
            match text.to_ascii_lowercase().as_str() {
                "http" => 80,
                "https" => 443,
                _ => 0,
            }
        }
    };
    connect_by_name(handle, &name, port, remote_len, remote)
}

fn connect_by_name(
    handle: Socket,
    name: &str,
    port: u16,
    remote_len: *mut u32,
    remote: *mut c_void,
) -> i32 {
    let Ok(addresses) = (name, port).to_socket_addrs() else {
        SetLastError(WSAHOST_NOT_FOUND as u32);
        return 0;
    };
    for address in addresses {
        let mut bytes: Vec<u8> = match address {
            std::net::SocketAddr::V4(address) => {
                let mut bytes = vec![0u8; 16];
                bytes[0..2].copy_from_slice(&(AF_INET as u16).to_ne_bytes());
                bytes[2..4].copy_from_slice(&address.port().to_be_bytes());
                bytes[4..8].copy_from_slice(&address.ip().octets());
                bytes
            }
            std::net::SocketAddr::V6(address) => {
                let mut bytes = vec![0u8; 28];
                bytes[0..2].copy_from_slice(&(AF_INET6_WIN as u16).to_ne_bytes());
                bytes[2..4].copy_from_slice(&address.port().to_be_bytes());
                bytes[8..24].copy_from_slice(&address.ip().octets());
                bytes
            }
        };
        if unsafe { connect(handle, bytes.as_mut_ptr(), bytes.len() as i32) } == 0 {
            if !remote.is_null() && !remote_len.is_null() {
                // SAFETY: the caller's out buffer and length.
                unsafe {
                    let capacity = *remote_len as usize;
                    let copied = bytes.len().min(capacity);
                    core::ptr::copy_nonoverlapping(bytes.as_ptr(), remote.cast::<u8>(), copied);
                    *remote_len = bytes.len() as u32;
                }
            }
            return 1;
        }
    }
    0
}

/// `WSAConnectByNameW`: the wide form of [`WSAConnectByNameA`].
pub unsafe extern "win64" fn WSAConnectByNameW(
    handle: Socket,
    node: *const u16,
    service: *const u16,
    local_len: *mut u32,
    local: *mut c_void,
    remote_len: *mut u32,
    remote: *mut c_void,
    timeout: *const c_void,
    reserved: *mut c_void,
) -> i32 {
    let name = if node.is_null() {
        None
    } else {
        // SAFETY: the caller passed a NUL-terminated wide string.
        Some(std::ffi::CString::new(unsafe { wide_string(node) }).ok())
    };
    let service = if service.is_null() {
        None
    } else {
        // SAFETY: the caller passed a NUL-terminated wide string.
        Some(std::ffi::CString::new(unsafe { wide_string(service) }).ok())
    };
    unsafe {
        WSAConnectByNameA(
            handle,
            name.flatten()
                .as_ref()
                .map_or(core::ptr::null(), |text| text.as_ptr()),
            service
                .flatten()
                .as_ref()
                .map_or(core::ptr::null(), |text| text.as_ptr()),
            local_len,
            local,
            remote_len,
            remote,
            timeout,
            reserved,
        )
    }
}

// =====================================================================
// Export table
// =====================================================================

/// The address of the export `name` in this table, if it is one of ours.
pub fn export(name: &str) -> Option<usize> {
    macro_rules! exports {
        ($name:expr, { $($export:literal => $function:path),* $(,)? }) => {
            match $name {
                $($export => Some($function as *const () as usize),)*
                _ => None,
            }
        };
    }
    exports!(name, {
        // Winsock 1.1.
        "accept" => accept,
        "bind" => bind,
        "closesocket" => closesocket,
        "connect" => connect,
        "getpeername" => getpeername,
        "getsockname" => getsockname,
        "getsockopt" => getsockopt,
        "htonl" => htonl,
        "htons" => htons,
        "inet_addr" => inet_addr,
        "inet_ntoa" => inet_ntoa,
        "ioctlsocket" => ioctlsocket,
        "listen" => listen,
        "ntohl" => ntohl,
        "ntohs" => ntohs,
        "recv" => recv,
        "recvfrom" => recvfrom,
        "select" => select,
        "send" => send,
        "sendto" => sendto,
        "setsockopt" => setsockopt,
        "shutdown" => shutdown,
        "socket" => socket,
        // Winsock 1.1 lookups.
        "gethostbyaddr" => gethostbyaddr,
        "gethostbyname" => gethostbyname,
        "gethostname" => gethostname,
        // Winsock 2.
        "WSAStartup" => WSAStartup,
        "WSACleanup" => WSACleanup,
        "WSAGetLastError" => WSAGetLastError,
        "WSASetLastError" => WSASetLastError,
        "WSASend" => WSASend,
        "WSARecv" => WSARecv,
        "WSASendTo" => WSASendTo,
        "WSASendMsg" => WSASendMsg,
        "WSAPoll" => WSAPoll,
        "WSAConnect" => WSAConnect,
        "WSAConnectByList" => WSAConnectByList,
        "WSAConnectByNameA" => WSAConnectByNameA,
        "WSAConnectByNameW" => WSAConnectByNameW,
        "WSAJoinLeaf" => WSAJoinLeaf,
        "WSAIoctl" => WSAIoctl,
        "__WSAFDIsSet" => __WSAFDIsSet,
        // Name resolution.
        "getaddrinfo" => getaddrinfo,
        "GetAddrInfoW" => GetAddrInfoW,
        "GetAddrInfoExA" => GetAddrInfoExA,
        "GetAddrInfoExW" => GetAddrInfoExW,
        "freeaddrinfo" => freeaddrinfo,
        "getnameinfo" => getnameinfo,
        "GetNameInfoW" => GetNameInfoW,
        "WSAAsyncGetHostByAddr" => WSAAsyncGetHostByAddr,
        "WSAAsyncGetHostByName" => WSAAsyncGetHostByName,
    })
}

/// The address of an export by Winsock ordinal, following the stable public
/// `ws2_32.dll` table (the same numbering larp-hle's own ordinal exports
/// use).
pub fn export_ordinal(ordinal: u32) -> Option<usize> {
    let name = match ordinal {
        1 => "accept",
        2 => "bind",
        3 => "closesocket",
        4 => "connect",
        5 => "getpeername",
        6 => "getsockname",
        7 => "getsockopt",
        8 => "htonl",
        9 => "htons",
        10 => "ioctlsocket",
        11 => "inet_addr",
        12 => "inet_ntoa",
        13 => "listen",
        14 => "ntohl",
        15 => "ntohs",
        16 => "recv",
        17 => "recvfrom",
        18 => "select",
        19 => "send",
        20 => "sendto",
        21 => "setsockopt",
        22 => "shutdown",
        23 => "socket",
        42 => "WSAConnect",
        43 => "WSAConnectByList",
        44 => "WSAConnectByNameA",
        45 => "WSAConnectByNameW",
        51 => "gethostbyaddr",
        52 => "gethostbyname",
        57 => "gethostname",
        74 => "WSAIoctl",
        75 => "WSAJoinLeaf",
        84 => "WSAPoll",
        87 => "WSARecv",
        92 => "WSASend",
        94 => "WSASendMsg",
        95 => "WSASendTo",
        111 => "WSAGetLastError",
        112 => "WSASetLastError",
        115 => "WSAStartup",
        116 => "WSACleanup",
        151 => "__WSAFDIsSet",
        162 => "freeaddrinfo",
        163 => "getaddrinfo",
        164 => "getnameinfo",
        _ => return None,
    };
    export(name)
}
