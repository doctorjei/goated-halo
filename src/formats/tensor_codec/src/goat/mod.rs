//! Goat (Gain-Offset-Angle Tensor): 4-bit or 3-bit codes with a 6-bit gain and
//! a 6-bit offset per group of weights. A matrix takes, in this order:
//!
//! - 4-bit codes, rows * cols / 2 bytes: per 128 weights, byte b holds weight b
//!   in its low nibble and weight 64 + b in its high nibble;
//! - or 3-bit codes, rows * cols * 3 / 8 bytes: the bytes above, but of every
//!   16 only the first 12, whose nibbles have room for one more bit. Bit j of
//!   the nibbles in the last four is the top bit of those in the j-th four;
//! - gains and offsets, 12 bits per group, gain | offset << 6: two groups in
//!   three bytes, the first in the low bits; a row with an odd number of
//!   groups leaves its last 12 bits unused;
//! - masters: per 256 weights an f16 gain and an f16 offset; the last 128 of a
//!   row that is no multiple of 256 have their own.
//!
//! A code c stands for master_gain * gain * c - master_offset * offset, an
//! entry of the weights rotated on both sides in blocks of 128.

mod decode;
mod encode;

pub use decode::decode;
pub use encode::encode;

use crate::Layout;
use crate::hadamard::BLOCK;

/// Weights that share a pair of masters.
const MASTER: usize = 256;

/// The layout with codes of `bits` bits and `group` weights per gain and
/// offset: codes, gains and offsets, and masters of a row's part. `None` when
/// there is no such format.
pub fn layout(bits: usize, group: usize) -> Option<Layout> {
    let bytes = |weights: usize| weights / 8 * bits + pair_bytes(weights, group) + 4;
    matches!((bits, group), (3 | 4, 32 | 64 | 128)).then(|| Layout {
        block_weights: MASTER,
        block_bytes: bytes(MASTER),
        tail_weights: BLOCK,
        tail_bytes: bytes(BLOCK),
        rotation_block: BLOCK,
    })
}

/// Bytes of the gains and offsets of `weights` weights of a row.
fn pair_bytes(weights: usize, group: usize) -> usize {
    (weights / group).div_ceil(2) * 3
}

/// Where weight `place` of a block of 128 has its code, among 4-bit codes: the
/// byte, and the shift to its nibble.
fn nibble(place: usize) -> (usize, usize) {
    (place % 64, place / 64 * 4)
}

/// The same among 3-bit codes: for each bit of the code its byte and place.
fn three_bits(place: usize) -> [(usize, usize); 3] {
    let (byte, shift) = nibble(place);
    let (quarter, byte) = (byte / 16 * 12, byte % 16);
    std::array::from_fn(|bit| match byte.checked_sub(12) {
        None => (quarter + byte, shift + bit),
        Some(byte) => (quarter + 4 * bit + byte, shift + 3),
    })
}

/// A matrix some Goat format holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    bits: usize,
    group: usize,
    rows: usize,
    cols: usize,
}

impl Shape {
    /// Codes have `bits` bits, and `group` weights share a gain and an offset.
    /// `None` when no format holds the matrix.
    pub fn new(bits: usize, group: usize, rows: usize, cols: usize) -> Option<Self> {
        let whole = |n: usize| n != 0 && n.is_multiple_of(BLOCK);
        let known = layout(bits, group).is_some() && whole(rows) && whole(cols);
        // The decoded matrix is the largest buffer, so no size overflows.
        let floats = rows.checked_mul(cols)?.checked_mul(size_of::<f32>())?;
        (known && isize::try_from(floats).is_ok()).then_some(Self { bits, group, rows, cols })
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn cols(self) -> usize {
        self.cols
    }

    pub fn weights(self) -> usize {
        self.rows * self.cols
    }

    /// Bytes of the encoded matrix.
    pub fn bytes(self) -> usize {
        layout(self.bits, self.group).map_or(0, |layout| self.rows * layout.row_bytes(self.cols))
    }

    /// Bytes of the codes of `weights` weights.
    fn code_bytes(self, weights: usize) -> usize {
        weights / 8 * self.bits
    }

    /// Bytes of a row's gains and offsets.
    fn row_pairs(self) -> usize {
        pair_bytes(self.cols, self.group)
    }

    /// Bytes of a row's masters.
    fn row_masters(self) -> usize {
        self.cols.div_ceil(MASTER) * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    #[test]
    fn sizes_follow_from_the_layout() {
        let bytes = |group, cols| Shape::new(4, group, 128, cols).unwrap().bytes() / 128;
        assert_eq!([bytes(128, 256), bytes(64, 256), bytes(32, 256)], [135, 138, 144]);
        assert_eq!([bytes(128, 384), bytes(64, 384), bytes(32, 384)], [206, 209, 218]);
        for (group, cols) in [(128, 640), (64, 640), (32, 640), (32, 128), (32, 2048)] {
            let shape = Shape::new(4, group, 128, cols).unwrap();
            assert_eq!(shape.bytes() / 128, cols / 2 + shape.row_pairs() + shape.row_masters());
        }
        let three = |group, cols| Shape::new(3, group, 128, cols).unwrap().bytes() / 128;
        assert_eq!([three(128, 256), three(64, 256), three(32, 256)], [103, 106, 112]);
        assert_eq!([three(128, 384), three(64, 384), three(32, 384)], [158, 161, 170]);
        for (bits, group, rows, cols) in [
            (4, 16, 128, 128),
            (4, 0, 128, 128),
            (4, 128, 0, 128),
            (4, 128, 64, 128),
            (4, 128, 128, 192),
            (3, 16, 128, 128),
            (2, 32, 128, 128),
        ] {
            assert_eq!(Shape::new(bits, group, rows, cols), None);
        }
        assert_eq!(Shape::new(4, 32, 1 << 40, 1 << 40), None);
    }

    #[test]
    fn three_bit_codes_fill_their_bytes_once() {
        let mut seen = [0u8; 48];
        for (byte, shift) in (0..BLOCK).flat_map(three_bits) {
            assert_eq!(seen[byte] >> shift & 1, 0);
            seen[byte] |= 1 << shift;
        }
        assert_eq!(seen, [0xFF; 48]);
        // Weight 64 + 29 is the 14th byte's high nibble of the second quarter.
        assert_eq!(three_bits(93), [(13, 7), (17, 7), (21, 7)]);
        assert_eq!(three_bits(17), [(13, 0), (13, 1), (13, 2)]);
    }

    /// Repeatable values in [-1, 1).
    fn noise(count: usize, mut state: u32) -> Vec<f32> {
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..count).map(|_| next()).collect()
    }

    fn identity(cols: usize) -> Vec<f32> {
        (0..cols * cols).map(|i| f32::from(i % (cols + 1) == 0)).collect()
    }

    /// Relative squared error of coding `weights` and decoding them, both in
    /// the rotated basis, whose transform keeps squared sums.
    fn round_trip(shape: Shape, weights: &[f32], upper: &[f32]) -> f32 {
        let mut data = vec![0xA5; shape.bytes()];
        let mut work = weights.to_vec();
        encode(shape, &mut work, upper, &vec![1.0; shape.cols()], &mut data).unwrap();
        let ones = |n: usize| [0x00, 0x3C].repeat(n);
        let mut out = vec![0.0; shape.weights()];
        decode(shape, &data, &ones(shape.cols()), &ones(shape.rows()), &mut out).unwrap();
        // Rotate the result back: the transform is its own inverse.
        crate::hadamard::along_rows(&mut out);
        crate::hadamard::along_columns(&mut out, shape.cols());
        let error: f32 = out.iter().zip(weights).map(|(o, w)| (o / 128.0 - w).powi(2)).sum();
        error / weights.iter().map(|w| w * w).sum::<f32>()
    }

    #[test]
    fn coded_weights_decode_close_to_the_originals() {
        for cols in [128, 384] {
            let weights = noise(128 * cols, 7);
            let error = |group| {
                round_trip(Shape::new(4, group, 128, cols).unwrap(), &weights, &identity(cols))
            };
            let errors = [error(128), error(64), error(32)];
            // Uniform values on 16 levels leave 1/256 of their variance.
            assert!(errors[0] < 0.0045, "{errors:?}");
            assert!(errors[1] < errors[0] && errors[2] < errors[1], "{errors:?}");
            // And 1/64 on 8.
            let three = [128, 64, 32].map(|group| {
                round_trip(Shape::new(3, group, 128, cols).unwrap(), &weights, &identity(cols))
            });
            assert!(three[0] < 0.018 && errors[0] < three[2], "{three:?}");
            assert!(three[1] < three[0] && three[2] < three[1], "{three:?}");
        }
    }

    #[test]
    fn weights_on_the_grid_are_exact() {
        // Gain 63/63 and offset 63/63 of masters that halves hold.
        for (bits, levels) in [(4, 16), (3, 8)] {
            let shape = Shape::new(bits, 32, 128, 256).unwrap();
            let code = |i: usize| (i * 7 % levels) as f32 - (levels / 2) as f32;
            let weights: Vec<f32> = (0..shape.weights()).map(|i| 0.984_375 * code(i)).collect();
            assert!(round_trip(shape, &weights, &identity(256)) < 1e-10);
            assert_eq!(encode_zeros(shape), vec![0; shape.bytes()]);
        }
    }

    fn encode_zeros(shape: Shape) -> Vec<u8> {
        let mut data = vec![0xA5; shape.bytes()];
        let mut weights = vec![0.0; shape.weights()];
        let ones = vec![1.0; shape.cols()];
        encode(shape, &mut weights, &identity(shape.cols()), &ones, &mut data).unwrap();
        data
    }

    #[test]
    fn the_factor_moves_errors_to_later_columns() {
        // Inputs i and i + 1 almost equal: H = I + 0.9 on the first
        // off-diagonals of pairs, whose inverse has this factor.
        let (cols, rho) = (256, 0.9f32);
        let shape = Shape::new(4, 128, 128, cols).unwrap();
        let scale = 1.0 / (1.0 - rho * rho).sqrt();
        let mut upper = identity(cols);
        for i in (0..cols).step_by(2) {
            upper[i * cols + i] = scale;
            upper[i * cols + i + 1] = -rho * scale;
        }
        let weights = noise(shape.weights(), 11);
        let loss = |upper: &[f32]| {
            let mut data = vec![0; shape.bytes()];
            encode(shape, &mut weights.clone(), upper, &vec![1.0; cols], &mut data).unwrap();
            let ones = |n: usize| [0x00, 0x3C].repeat(n);
            let mut out = vec![0.0; shape.weights()];
            decode(shape, &data, &ones(cols), &ones(128), &mut out).unwrap();
            crate::hadamard::along_rows(&mut out);
            crate::hadamard::along_columns(&mut out, cols);
            let error: Vec<f32> = out.iter().zip(&weights).map(|(o, w)| o / 128.0 - w).collect();
            error.as_chunks::<2>().0.iter().map(|[a, b]| a * a + b * b + 2.0 * rho * a * b).sum()
        };
        let (with, without): (f32, f32) = (loss(&upper), loss(&identity(cols)));
        assert!(with < 0.8 * without, "{with} {without}");
    }

    #[test]
    fn wrong_buffers_and_values_are_refused() {
        let shape = Shape::new(4, 64, 128, 128).unwrap();
        let (upper, ones) = (identity(128), vec![1.0; 128]);
        let mut data = vec![0; shape.bytes()];
        let mut code = |weight: f32, upper: &[f32], ones: &[f32]| {
            encode(shape, &mut vec![weight; shape.weights()], upper, ones, &mut data)
        };
        assert_eq!(code(1.0, &upper, &ones), Ok(()));
        assert_eq!(code(1.0, &upper[1..], &ones), Err(Error::Shape));
        assert_eq!(code(f32::NAN, &upper, &ones), Err(Error::Values));
        assert_eq!(code(1e30, &upper, &ones), Err(Error::Values));
        assert_eq!(code(1.0, &vec![0.0; 128 * 128], &ones), Err(Error::Values));
        assert_eq!(code(1.0, &upper, &[-1.0; 128]), Err(Error::Values));
        let mut out = vec![0.0; shape.weights()];
        assert_eq!(decode(shape, &data[1..], &[0; 256], &[0; 256], &mut out), Err(Error::Shape));
        assert_eq!(decode(shape, &data, &[0; 255], &[0; 256], &mut out), Err(Error::Shape));
    }
}
