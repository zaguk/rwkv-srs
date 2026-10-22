//! Version-neutral primitives shared by the frozen V1 and binary-model history
//! fingerprint canonicalizers.
//!
//! Field selection and ordering remain in each schema-specific batch module;
//! only byte-identical scalar formatting and SHA-256 hex handling live here.

use std::ffi::CStr;
use std::io::Write as _;
use std::os::raw::c_char;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::state::MaybeId;

pub(super) const INITIAL_HISTORY_DIGEST: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

pub(super) fn append_maybe_id(output: &mut Vec<u8>, value: MaybeId) {
    match value {
        MaybeId::Present(value) => {
            write!(output, "{value}").expect("writing to Vec cannot fail");
        }
        MaybeId::Missing => output.extend_from_slice(b"null"),
    }
}

pub(super) fn append_python_float(
    py: Python<'_>,
    output: &mut Vec<u8>,
    value: f64,
) -> PyResult<()> {
    // This is the same formatter CPython's JSON encoder reaches through
    // `float.__repr__`, including exponent spelling and the required `.0`.
    let pointer = unsafe {
        pyo3::ffi::PyOS_double_to_string(
            value,
            b'r' as c_char,
            0,
            pyo3::ffi::Py_DTSF_ADD_DOT_0,
            std::ptr::null_mut(),
        )
    };
    if pointer.is_null() {
        return Err(PyErr::fetch(py));
    }
    let value = unsafe { CStr::from_ptr(pointer) };
    output.extend_from_slice(value.to_bytes());
    unsafe { pyo3::ffi::PyMem_Free(pointer.cast()) };
    Ok(())
}

pub(super) fn decode_sha256_hex(value: &str) -> PyResult<[u8; 32]> {
    if value.len() != 64 {
        return Err(PyValueError::new_err(
            "history digest must contain exactly 64 hexadecimal characters",
        ));
    }
    let mut decoded = [0u8; 32];
    for (index, pair) in value.as_bytes().chunks_exact(2).enumerate() {
        decoded[index] = (hex_nibble(pair[0])? << 4) | hex_nibble(pair[1])?;
    }
    Ok(decoded)
}

fn hex_nibble(value: u8) -> PyResult<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        b'A'..=b'F' => Ok(value - b'A' + 10),
        _ => Err(PyValueError::new_err(
            "history digest must contain only hexadecimal characters",
        )),
    }
}

pub(super) fn encode_sha256_hex(value: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(64);
    for byte in value {
        encoded.push(HEX[(byte >> 4) as usize] as char);
        encoded.push(HEX[(byte & 0x0f) as usize] as char);
    }
    encoded
}
