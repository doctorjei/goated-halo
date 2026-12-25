//! Decoders of tensor formats: from encoded bytes to the values they stand for.
//! Each format has a module; the C interface is `gufo/tensor_codec.h`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod half;
pub mod q6_k;

use gufo_ffi::{guard_or, input, output};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A buffer has another size than its blocks need.
    Shape,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTensorCodecStatus {
    Ok = 0,
    Shape = 1,
    Internal = 2,
}

impl From<Result<(), Error>> for GufoTensorCodecStatus {
    fn from(result: Result<(), Error>) -> Self {
        match result {
            Ok(()) => Self::Ok,
            Err(Error::Shape) => Self::Shape,
        }
    }
}

/// Decodes `blocks` blocks of 210 bytes to 256 weights each; see
/// `q6_k::decode`.
///
/// # Safety
/// `data` points to `210 * blocks` readable bytes and `out` to `256 * blocks`
/// initialized, writable floats apart from them.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_q6_k_decode(
    data: *const u8,
    blocks: usize,
    out: *mut f32,
) -> GufoTensorCodecStatus {
    // SAFETY: the caller upholds the contract above.
    guard_or(GufoTensorCodecStatus::Internal, || unsafe {
        let data = input(data, blocks.checked_mul(q6_k::BYTES)?)?;
        let out = output(out, blocks.checked_mul(q6_k::WEIGHTS)?)?;
        Some(q6_k::decode(data, out).into())
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn the_c_interface_decodes_and_refuses_null_pointers() {
        let (data, mut out) = ([0; q6_k::BYTES], [1.0; q6_k::WEIGHTS]);
        // SAFETY: both buffers hold one block.
        let status = unsafe { gufo_q6_k_decode(data.as_ptr(), 1, out.as_mut_ptr()) };
        assert_eq!(status, GufoTensorCodecStatus::Ok);
        assert!(out.iter().all(|&value| value == 0.0));
        // SAFETY: a null input is refused before it is read.
        let status = unsafe { gufo_q6_k_decode(std::ptr::null(), 1, out.as_mut_ptr()) };
        assert_eq!(status, GufoTensorCodecStatus::Internal);
    }
}
