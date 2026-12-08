//! `std::os::windows::ffi`'s wide-string extensions, on Linux.
//!
//! `OsStr`/`OsString` are bytes on Unix, not UTF-16: `encode_wide` reads the
//! bytes as UTF-8 (lossily) and encodes UTF-16, `from_wide` decodes UTF-16
//! back. A path that is not UTF-8 comes out lossily, which the Windows
//! extension's exact units cannot represent on Unix.

/// `OsStr` to UTF-16, as `std::os::windows::ffi::OsStrExt` does.
pub trait OsStrExt {
    fn encode_wide(&self) -> std::vec::IntoIter<u16>;
}

impl OsStrExt for std::ffi::OsStr {
    fn encode_wide(&self) -> std::vec::IntoIter<u16> {
        self.to_string_lossy().encode_utf16().collect::<Vec<_>>().into_iter()
    }
}

/// UTF-16 to `OsString`, as `std::os::windows::ffi::OsStringExt` does.
pub trait OsStringExt {
    fn from_wide(wide: &[u16]) -> Self;
}

impl OsStringExt for std::ffi::OsString {
    fn from_wide(wide: &[u16]) -> Self {
        String::from_utf16_lossy(wide).into()
    }
}
