//! The `windows` crate's string-literal macros: [`s!`] and [`w!`].
//!
//! They are defined here (and exported at the crate root) so that
//! `windows::core::s!` and `windows::core::w!` resolve through the `core`
//! module's re-export, as in the real crate.

/// A literal UTF-8 string as a NUL-terminated [`PCSTR`](crate::core::PCSTR),
/// like the `windows` crate's `s!`.
#[macro_export]
macro_rules! s {
    ($s:literal) => {
        $crate::core::PCSTR::from_raw(::core::concat!($s, '\0').as_ptr())
    };
}

/// A literal UTF-8 string as a NUL-terminated [`PCWSTR`](crate::core::PCWSTR)
/// of UTF-16, like the `windows` crate's `w!`. Evaluated at compile time, so
/// it is usable in constants.
#[macro_export]
macro_rules! w {
    ($s:literal) => {{
        const INPUT: &[u8] = $s.as_bytes();
        const OUTPUT_LEN: usize = $crate::core::utf16_len(INPUT) + 1;
        const OUTPUT: &[u16; OUTPUT_LEN] = {
            let mut buffer = [0; OUTPUT_LEN];
            let mut input_pos = 0;
            let mut output_pos = 0;
            while input_pos < INPUT.len() {
                let (mut code_point, new_pos) = $crate::core::decode_utf8_char(INPUT, input_pos);
                input_pos = new_pos;
                if code_point <= 0xffff {
                    buffer[output_pos] = code_point as u16;
                    output_pos += 1;
                } else {
                    code_point -= 0x10000;
                    buffer[output_pos] = 0xd800 + (code_point >> 10) as u16;
                    output_pos += 1;
                    buffer[output_pos] = 0xdc00 + (code_point & 0x3ff) as u16;
                    output_pos += 1;
                }
            }
            &{ buffer }
        };
        $crate::core::PCWSTR::from_raw(OUTPUT.as_ptr())
    }};
}
