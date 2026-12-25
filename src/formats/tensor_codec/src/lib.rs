//! Codecs of tensor formats: matrices of weights to and from their bytes.
//! Each format has a module; the C interface is `gufo/tensor_codec.h`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod goat;
mod hadamard;
mod half;

use goat::Shape;
use gufo_ffi::{guard, guard_or, input, output};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The format does not hold a matrix of this shape, or a buffer has
    /// another size than the shape needs.
    Shape,
    /// An input of the encoder is not finite, not in its range or too large.
    Values,
    Memory,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTensorCodecStatus {
    Ok = 0,
    Shape = 1,
    Values = 2,
    Memory = 3,
    Internal = 4,
}

impl From<Result<(), Error>> for GufoTensorCodecStatus {
    fn from(result: Result<(), Error>) -> Self {
        match result {
            Ok(()) => Self::Ok,
            Err(Error::Shape) => Self::Shape,
            Err(Error::Values) => Self::Values,
            Err(Error::Memory) => Self::Memory,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoGoatShape {
    pub group: usize,
    pub rows: usize,
    pub cols: usize,
}

impl GufoGoatShape {
    fn checked(self) -> Option<Shape> {
        Shape::new(self.group, self.rows, self.cols)
    }
}

/// Encoded bytes of a matrix, or 0 when the format does not hold it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_goat_bytes(shape: GufoGoatShape) -> usize {
    guard(0, || shape.checked().map_or(0, |shape| shape.bytes()))
}

/// Decodes a matrix; see `goat::decode`.
///
/// # Safety
/// For a shape `gufo_goat_bytes` accepts, `data` points to that many readable
/// bytes, `input_signs` to `2 * cols`, `output_signs` to `2 * rows`, and `out`
/// to `rows * cols` initialized, writable floats apart from them.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_goat_decode(
    shape: GufoGoatShape,
    data: *const u8,
    input_signs: *const u8,
    output_signs: *const u8,
    out: *mut f32,
) -> GufoTensorCodecStatus {
    guard_or(GufoTensorCodecStatus::Internal, || {
        let Some(shape) = shape.checked() else {
            return Some(GufoTensorCodecStatus::Shape);
        };
        // SAFETY: the caller guarantees the three inputs at these lengths.
        let (data, input_signs, output_signs) = unsafe {
            (
                input(data, shape.bytes())?,
                input(input_signs, 2 * shape.cols())?,
                input(output_signs, 2 * shape.rows())?,
            )
        };
        // SAFETY: the caller guarantees the output, apart from the inputs.
        let out = unsafe { output(out, shape.weights()) }?;
        Some(goat::decode(shape, data, input_signs, output_signs, out).into())
    })
}

/// Encodes a matrix; see `goat::encode`.
///
/// # Safety
/// For a shape `gufo_goat_bytes` accepts, `weights` points to `rows * cols`
/// writable floats, `upper` to `cols * cols` and `importance` to `cols`
/// readable ones, and `out` to `gufo_goat_bytes(shape)` initialized, writable
/// bytes; the two outputs overlap nothing.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_goat_encode(
    shape: GufoGoatShape,
    weights: *mut f32,
    upper: *const f32,
    importance: *const f32,
    out: *mut u8,
) -> GufoTensorCodecStatus {
    guard_or(GufoTensorCodecStatus::Internal, || {
        let Some(shape) = shape.checked() else {
            return Some(GufoTensorCodecStatus::Shape);
        };
        let Some(factor) = shape.cols().checked_mul(shape.cols()) else {
            return Some(GufoTensorCodecStatus::Shape);
        };
        // SAFETY: the caller guarantees both inputs at these lengths.
        let (upper, importance) =
            unsafe { (input(upper, factor)?, input(importance, shape.cols())?) };
        // SAFETY: the caller guarantees both outputs, apart from all else.
        let (weights, out) =
            unsafe { (output(weights, shape.weights())?, output(out, shape.bytes())?) };
        Some(goat::encode(shape, weights, upper, importance, out).into())
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn the_c_interface_reports_shapes_and_null_pointers() {
        let shape = GufoGoatShape { group: 128, rows: 128, cols: 256 };
        assert_eq!(gufo_goat_bytes(shape), 128 * 135);
        assert_eq!(gufo_goat_bytes(GufoGoatShape { group: 16, ..shape }), 0);
        let none = std::ptr::null();
        // SAFETY: null pointers and a refused shape are reported, not read.
        unsafe {
            let status = gufo_goat_decode(shape, none, none, none, std::ptr::null_mut());
            assert_eq!(status, GufoTensorCodecStatus::Internal);
            let odd = GufoGoatShape { cols: 100, ..shape };
            let status = gufo_goat_decode(odd, none, none, none, std::ptr::null_mut());
            assert_eq!(status, GufoTensorCodecStatus::Shape);
        }
    }
}
