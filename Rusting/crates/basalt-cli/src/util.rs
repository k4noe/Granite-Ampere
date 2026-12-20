//! C-library number parsing and printf formatting, so the Rust CLI's flag semantics match the C++
//! engine bit for bit (`atoi`, `atoll`, `atof`, `strtol`, `strtoul`, `strtoull`, `strtod`, `strtof`, `%g`).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int, c_long, c_ulong, c_ulonglong};

unsafe extern "C" {
    #[link_name = "atoi"]
    fn c_atoi(s: *const c_char) -> c_int;
    #[link_name = "atoll"]
    fn c_atoll(s: *const c_char) -> i64;
    #[link_name = "strtol"]
    fn c_strtol(s: *const c_char, end: *mut *mut c_char, base: c_int) -> c_long;
    #[link_name = "strtoul"]
    fn c_strtoul(s: *const c_char, end: *mut *mut c_char, base: c_int) -> c_ulong;
    #[link_name = "strtoull"]
    fn c_strtoull(s: *const c_char, end: *mut *mut c_char, base: c_int) -> c_ulonglong;
    #[link_name = "strtod"]
    fn c_strtod(s: *const c_char, end: *mut *mut c_char) -> c_double;
    #[link_name = "strtof"]
    fn c_strtof(s: *const c_char, end: *mut *mut c_char) -> c_float;
    #[link_name = "strerror"]
    fn c_strerror(errnum: c_int) -> *const c_char;
}

pub fn strerror(errnum: i32) -> String {
    unsafe {
        let p = c_strerror(errnum);
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

pub fn cstring(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', "")).unwrap())
}

pub fn atoi(s: &str) -> i32 {
    let c = cstring(s);
    unsafe { c_atoi(c.as_ptr()) }
}

pub fn atoll(s: &str) -> i64 {
    let c = cstring(s);
    unsafe { c_atoll(c.as_ptr()) }
}

pub fn atof(s: &str) -> f64 {
    let c = cstring(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    unsafe { c_strtod(c.as_ptr(), &mut end) }
}

#[cfg(windows)]
type NativeLong = i32;
#[cfg(not(windows))]
type NativeLong = i64;

// `long` differs by platform; normalise to i64 through helper functions below.
pub fn strtol_full_i64(s: &str) -> Option<i64> {
    let c = cstring(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { c_strtol(c.as_ptr(), &mut end, 10) };
    let base = c.as_ptr() as usize;
    let consumed = end as usize - base;
    if consumed == 0 || consumed != s.len() {
        return None;
    }
    Some(v as NativeLong as i64)
}

pub fn strtoul_i64(s: &str) -> (u64, bool) {
    let c = cstring(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { c_strtoul(c.as_ptr(), &mut end, 10) };
    let base = c.as_ptr() as usize;
    let consumed = end as usize - base;
    let full = consumed != 0 && consumed == s.len();
    (v as u64, full)
}

pub fn strtoull_nonstrict(s: &str) -> u64 {
    let c = cstring(s);
    unsafe { c_strtoull(c.as_ptr(), std::ptr::null_mut(), 10) as u64 }
}

/// C `strtod` with the full string consumed (a trailing space fails, as it does in the engine).
pub fn strtod_full(s: &str) -> Option<f64> {
    let c = cstring(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { c_strtod(c.as_ptr(), &mut end) };
    let consumed = end as usize - c.as_ptr() as usize;
    if consumed == 0 || consumed != s.len() {
        return None;
    }
    Some(v)
}

pub fn strtof_full(s: &str) -> Option<f32> {
    let c = cstring(s);
    let mut end: *mut c_char = std::ptr::null_mut();
    let v = unsafe { c_strtof(c.as_ptr(), &mut end) };
    let consumed = end as usize - c.as_ptr() as usize;
    if consumed == 0 || consumed != s.len() {
        return None;
    }
    Some(v)
}

pub fn strtof_ignore(s: &str) -> f32 {
    let c = cstring(s);
    unsafe { c_strtof(c.as_ptr(), std::ptr::null_mut()) }
}

/// C `printf("%.*g", precision, v)`: `precision` significant digits, trailing zeros removed,
/// scientific notation when the decimal exponent is below -4 or at least `precision`.
pub fn format_g(v: f64, precision: usize) -> String {
    let p = precision.max(1);
    if v.is_nan() {
        return if v.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let neg = v.is_sign_negative();
    let av = v.abs();
    let sign = if neg { "-" } else { "" };
    if av == 0.0 {
        return format!("{sign}0");
    }
    // Rust's scientific formatter rounds to the requested digits after the decimal point.
    let sci = format!("{:.*e}", p - 1, av);
    let (mant, exp_s) = sci.split_once('e').unwrap();
    let exp: i32 = exp_s.parse().unwrap_or(0);
    if exp < -4 || exp >= p as i32 {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        let esign = if exp < 0 { '-' } else { '+' };
        let eabs = exp.unsigned_abs();
        return format!("{sign}{m}e{esign}{eabs:02}");
    }
    let decimals = (p as i32 - 1 - exp).max(0) as usize;
    let mut s = format!("{:.*}", decimals, av);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    format!("{sign}{s}")
}

/// Convenience for `%g` / `%.6g` / `%.6f` messages (no width/padding).
pub fn g6(v: f64) -> String {
    format_g(v, 6)
}

pub fn c_g(v: f64) -> String {
    format_g(v, 6)
}

pub fn c_gf(v: f32) -> String {
    format_g(v as f64, 6)
}

pub fn f6(v: f64) -> String {
    format!("{v:.6}")
}

/// `std::from_chars` for a signed 64-bit decimal integer: no whitespace, no leading plus.
pub fn from_chars_i64(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0;
    let neg = bytes[0] == b'-';
    if neg {
        i = 1;
        if i == bytes.len() {
            return None;
        }
    }
    let mut acc: u64 = 0;
    for &b in &bytes[i..] {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    if neg {
        if acc == (i64::MAX as u64) + 1 {
            Some(i64::MIN)
        } else if acc <= i64::MAX as u64 {
            Some(-(acc as i64))
        } else {
            None
        }
    } else if acc <= i64::MAX as u64 {
        Some(acc as i64)
    } else {
        None
    }
}

/// `std::from_chars` for an unsigned 64-bit decimal integer: no whitespace, no leading plus or minus.
pub fn from_chars_u64(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for &b in s.as_bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(acc)
}

#[allow(dead_code)]
pub fn cstr_bytes(ptr: *const c_char) -> String {
    unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
}
