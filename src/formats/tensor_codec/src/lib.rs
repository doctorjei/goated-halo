//! Codecs of tensor formats: matrices of weights to and from their bytes.
//! Each format has a module; the C interface is `gufo/tensor_codec.h`. The
//! `rotation` module reads the metadata of rotated tensors.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod exl3;
pub mod goat;
mod hadamard;
mod half;
mod layout;
pub mod nvfp4;
mod parallel;
pub mod q6_k;
pub mod rotation;

pub use layout::Layout;

use std::ffi::{c_int, c_void};

use gufo_ffi::{guard, guard_or, input, output};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The format does not hold a matrix of this shape, or a buffer has
    /// another size than the shape needs.
    Shape,
    /// Encoded bytes no encoder writes, or an input of the encoder that is not
    /// finite, not in its range or too large.
    Values,
    Memory,
    /// The caller's tile search failed.
    Search,
}

/// `count` zeros, or an error without memory for them.
fn zeros<T: Clone + Default>(count: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::Memory)?;
    values.resize(count, T::default());
    Ok(values)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoTensorCodecStatus {
    Ok = 0,
    Shape = 1,
    Values = 2,
    Memory = 3,
    Internal = 4,
    Search = 5,
}

impl From<Result<(), Error>> for GufoTensorCodecStatus {
    fn from(result: Result<(), Error>) -> Self {
        match result {
            Ok(()) => Self::Ok,
            Err(Error::Shape) => Self::Shape,
            Err(Error::Values) => Self::Values,
            Err(Error::Memory) => Self::Memory,
            Err(Error::Search) => Self::Search,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoGoatShape {
    pub bits: usize,
    pub group: usize,
    pub rows: usize,
    pub cols: usize,
}

impl GufoGoatShape {
    fn checked(self) -> Option<goat::Shape> {
        goat::Shape::new(self.bits, self.group, self.rows, self.cols)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTensorLayout {
    pub block_weights: u32,
    pub block_bytes: u32,
    pub tail_weights: u32,
    pub tail_bytes: u32,
    pub rotation_block: u32,
}

impl GufoTensorLayout {
    /// All zeros for no layout.
    fn new(layout: Option<Layout>) -> Self {
        let of = |field: fn(Layout) -> usize| {
            layout.map_or(0, |layout| u32::try_from(field(layout)).unwrap_or(0))
        };
        Self {
            block_weights: of(|l| l.block_weights),
            block_bytes: of(|l| l.block_bytes),
            tail_weights: of(|l| l.tail_weights),
            tail_bytes: of(|l| l.tail_bytes),
            rotation_block: of(|l| l.rotation_block),
        }
    }
}

/// The layout of the Goat format with codes of `bits` bits and `group` weights
/// per gain and offset; all zeros when there is none.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_goat_layout(bits: usize, group: usize) -> GufoTensorLayout {
    guard(GufoTensorLayout::new(None), || GufoTensorLayout::new(goat::layout(bits, group)))
}

/// The layout of EXL3 with `bits` bits per weight; all zeros when these codecs
/// do not have it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_exl3_layout(bits: usize) -> GufoTensorLayout {
    guard(GufoTensorLayout::new(None), || GufoTensorLayout::new(exl3::layout(bits)))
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoExl3Shape {
    pub bits: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Decodes a matrix; see `exl3::decode`.
///
/// # Safety
/// For a shape `exl3::Shape::new` accepts, `data` points to
/// `rows * cols / 8 * bits` readable bytes, `input_signs` to `2 * cols`,
/// `output_signs` to `2 * rows`, and `out` to `rows * cols` initialized,
/// writable floats apart from them.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_exl3_decode(
    shape: GufoExl3Shape,
    data: *const u8,
    input_signs: *const u8,
    output_signs: *const u8,
    out: *mut f32,
) -> GufoTensorCodecStatus {
    guard_or(GufoTensorCodecStatus::Internal, || {
        let Some(shape) = exl3::Shape::new(shape.bits, shape.rows, shape.cols) else {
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
        Some(exl3::decode(shape, data, input_signs, output_signs, out).into())
    })
}

/// Copies the tiles of some rows in the order of the GPU kernels; see
/// `exl3::tiles_by_band`.
///
/// # Safety
/// For a shape `exl3::Shape::new` accepts, `data` points to the matrix's
/// `rows * cols / 8 * bits` readable bytes, and `out` to
/// `count * cols / 8 * bits` initialized, writable bytes apart from them.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_exl3_tiles_by_band(
    shape: GufoExl3Shape,
    data: *const u8,
    first_row: usize,
    count: usize,
    out: *mut u8,
) -> GufoTensorCodecStatus {
    guard_or(GufoTensorCodecStatus::Internal, || {
        let shape = exl3::Shape::new(shape.bits, shape.rows, shape.cols);
        let Some((shape, part)) = shape.and_then(|s| Some((s, s.with_rows(count)?))) else {
            return Some(GufoTensorCodecStatus::Shape);
        };
        // SAFETY: the caller guarantees the input at this length.
        let data = unsafe { input(data, shape.bytes()) }?;
        // SAFETY: the caller guarantees the output, apart from the input.
        let out = unsafe { output(out, part.bytes()) }?;
        Some(exl3::tiles_by_band(shape, data, first_row, out).into())
    })
}

/// Writes the states nearest the 256 targets of each tile; returns nonzero for
/// a failure.
pub type GufoExl3SearchFn = unsafe extern "C" fn(
    context: *mut c_void,
    bits: usize,
    targets: *const f32,
    tiles: usize,
    states: *mut u16,
) -> c_int;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoExl3Options {
    pub seed: u64,
    pub damp: f32,
    pub threads: usize,
    pub search: Option<GufoExl3SearchFn>,
    pub context: *mut c_void,
}

/// Encodes a matrix; see `exl3::encode`.
///
/// # Safety
/// For a shape `exl3::Shape::new` accepts, `weights` points to `rows * cols`
/// and `moments` to `cols * cols` readable floats, and `data`, `input_signs`
/// and `output_signs` to as many initialized, writable bytes as
/// `gufo_exl3_decode` reads, which overlap nothing. `options.search` is null or
/// accepts `options.context`, does not unwind and keeps to its buffers.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_exl3_encode(
    shape: GufoExl3Shape,
    options: GufoExl3Options,
    weights: *const f32,
    moments: *const f32,
    data: *mut u8,
    input_signs: *mut u8,
    output_signs: *mut u8,
) -> GufoTensorCodecStatus {
    guard_or(GufoTensorCodecStatus::Internal, || {
        let factor = shape.cols.checked_mul(shape.cols);
        let checked = exl3::Shape::new(shape.bits, shape.rows, shape.cols);
        let (Some(shape), Some(factor)) = (checked, factor) else {
            return Some(GufoTensorCodecStatus::Shape);
        };
        // SAFETY: the caller guarantees both inputs at these lengths.
        let (weights, moments) =
            unsafe { (input(weights, shape.weights())?, input(moments, factor)?) };
        // SAFETY: the caller guarantees the outputs, apart from all else.
        let out = unsafe {
            exl3::Encoded {
                data: output(data, shape.bytes())?,
                input_signs: output(input_signs, 2 * shape.cols())?,
                output_signs: output(output_signs, 2 * shape.rows())?,
            }
        };
        let mut search = options.search.map(|search| {
            move |targets: &[f32], states: &mut [u16]| {
                let (tiles, states) = (targets.len() / 256, states.as_mut_ptr());
                // SAFETY: both buffers hold `tiles` tiles of 256 values.
                unsafe {
                    search(options.context, shape.bits(), targets.as_ptr(), tiles, states) == 0
                }
            }
        });
        let options = exl3::Options {
            seed: options.seed,
            damp: options.damp,
            threads: options.threads,
            search: search.as_mut().map(|search| search as exl3::TileSearch),
        };
        Some(exl3::encode(shape, weights, moments, options, out).into())
    })
}

/// Decodes `blocks` blocks of 36 bytes to 64 weights each; see
/// `nvfp4::decode`.
///
/// # Safety
/// `data` points to `36 * blocks` readable bytes and `out` to `64 * blocks`
/// initialized, writable floats apart from them.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_nvfp4_decode(
    data: *const u8,
    blocks: usize,
    out: *mut f32,
) -> GufoTensorCodecStatus {
    // SAFETY: the caller upholds the contract above.
    guard_or(GufoTensorCodecStatus::Internal, || unsafe {
        let data = input(data, blocks.checked_mul(nvfp4::BYTES)?)?;
        let out = output(out, blocks.checked_mul(nvfp4::WEIGHTS)?)?;
        Some(nvfp4::decode(data, out).into())
    })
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
    fn the_c_interface_reports_shapes_and_null_pointers() {
        let shape = GufoGoatShape { bits: 4, group: 128, rows: 128, cols: 256 };
        assert_eq!(gufo_goat_bytes(shape), 128 * 135);
        let layout = gufo_goat_layout(4, 32);
        assert_eq!((layout.block_weights, layout.block_bytes), (256, 144));
        assert_eq!((layout.tail_weights, layout.tail_bytes, layout.rotation_block), (128, 74, 128));
        assert_eq!(gufo_exl3_layout(5).block_bytes, 80);
        assert_eq!(
            (gufo_goat_layout(4, 16).block_weights, gufo_exl3_layout(8).block_weights),
            (0, 0)
        );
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
