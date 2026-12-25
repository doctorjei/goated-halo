//! EXL3 (<https://github.com/turboderp-org/exllamav3>) with the mul1 codebook
//! and transforms of 128 on both sides. A matrix is tiles of 16 inputs by 16
//! outputs, 32 bytes per bit of a weight, all output tiles of an input tile
//! together. A tile is one circular bit stream of little-endian words, each
//! read from its top bit. The state of weight i, for `bits` bits a weight, is
//! the 16 stream bits that end with bit bits * (i + 1) - 1, and its value the
//! codebook's for that state.

mod decode;
mod encode;
mod feedback;
mod search;

pub use decode::decode;
pub use encode::{Encoded, Options, TileSearch, encode};
pub use search::Search;

use crate::hadamard::BLOCK;
use crate::half::round_to_half;
use crate::{Error, Layout};

/// Inputs and outputs of a tile.
const SIDE: usize = 16;
/// Weights of a tile.
const TILE: usize = SIDE * SIDE;

/// The layout with `bits` bits per weight. `None` when these codecs do not have
/// it.
pub fn layout(bits: usize) -> Option<Layout> {
    matches!(bits, 3..=5).then_some(Layout {
        block_weights: BLOCK,
        block_bytes: BLOCK / 8 * bits,
        tail_weights: 0,
        tail_bytes: 0,
        rotation_block: BLOCK,
    })
}

/// A matrix of `rows` outputs by `cols` inputs that EXL3 holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    bits: usize,
    rows: usize,
    cols: usize,
}

impl Shape {
    /// `None` when these codecs do not hold the matrix.
    pub fn new(bits: usize, rows: usize, cols: usize) -> Option<Self> {
        let whole = |n: usize| n != 0 && n.is_multiple_of(BLOCK);
        let known = layout(bits).is_some() && whole(rows) && whole(cols);
        // The decoded matrix is the largest buffer, so no size overflows.
        let floats = rows.checked_mul(cols)?.checked_mul(size_of::<f32>())?;
        (known && isize::try_from(floats).is_ok()).then_some(Self { bits, rows, cols })
    }

    pub fn bits(self) -> usize {
        self.bits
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
        layout(self.bits).map_or(0, |layout| self.rows * layout.row_bytes(self.cols))
    }

    /// A matrix with another number of rows.
    pub fn with_rows(self, rows: usize) -> Option<Self> {
        Self::new(self.bits, rows, self.cols)
    }

    fn tile_bytes(self) -> usize {
        TILE / 8 * self.bits
    }

    /// Where in the matrix, row by row, the first weight of tile `tile` is.
    fn tile_start(self, tile: usize) -> usize {
        let outputs = self.rows / SIDE;
        tile % outputs * SIDE * self.cols + tile / outputs * SIDE
    }

    /// Where weight `i` of a tile is, from the tile's first.
    fn place(self, i: usize) -> usize {
        let output = i / 32 + i / 4 % 2 * 8;
        let input = i / 8 % 4 * 2 + i % 2 + i / 2 % 2 * 8;
        output * self.cols + input
    }
}

/// Copies the tiles of the rows from `first_row` on that fill `out`, whole
/// groups of 128, from the stored order to the one the GPU kernels read: by 128
/// outputs, then input tile, then output tile.
pub fn tiles_by_band(
    shape: Shape,
    data: &[u8],
    first_row: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    // The tiles of 128 outputs by one input tile stay together.
    let run = BLOCK / SIDE * shape.tile_bytes();
    let band_bytes = shape.cols / SIDE * run;
    let bands = shape.rows / BLOCK;
    let first = first_row / BLOCK;
    if data.len() != shape.bytes()
        || !first_row.is_multiple_of(BLOCK)
        || !out.len().is_multiple_of(band_bytes)
        || first > bands
        || out.len() / band_bytes > bands - first
    {
        return Err(Error::Shape);
    }
    for (b, band) in out.chunks_exact_mut(band_bytes).enumerate() {
        for (input, to) in band.chunks_exact_mut(run).enumerate() {
            to.copy_from_slice(&data[(input * bands + first + b) * run..][..run]);
        }
    }
    Ok(())
}

/// The mul1 codebook, whose values are halves.
#[inline(always)]
fn codebook(state: u16) -> f32 {
    let sum: u32 =
        u32::from(state).wrapping_mul(0x83DC_D12D).to_le_bytes().map(u32::from).iter().sum();
    // Exact, as the numerator is below 2^24.
    round_to_half((1774.0 * sum as f32 - 905_216.0) / 262_144.0)
}

/// The 256 states of a tile.
fn states(tile: &[u8], bits: usize, out: &mut [u16; TILE]) {
    let words = tile.as_chunks::<4>().0;
    let word = |i: usize| u64::from(u32::from_le_bytes(words[i % words.len()]));
    for (i, out) in out.iter_mut().enumerate() {
        let first = (bits * (i + 1) + 8 * tile.len() - 16) % (8 * tile.len());
        let pair = word(first / 32) << 32 | word(first / 32 + 1);
        *out = (pair >> (48 - first % 32)) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hadamard::{along_columns, along_rows};

    #[test]
    fn the_codebook_has_known_values() {
        assert_eq!(codebook(0), -3.453125);
        assert_eq!(codebook(0xFFFF), -0.651_367_2);
        let mean = (0..=u16::MAX).map(|s| f64::from(codebook(s))).sum::<f64>() / 65536.0;
        let square = (0..=u16::MAX).map(|s| f64::from(codebook(s)).powi(2)).sum::<f64>() / 65536.0;
        assert!(mean.abs() < 0.01 && (square - 1.0).abs() < 0.1, "{mean} {square}");
    }

    #[test]
    fn states_are_windows_of_a_circular_stream() {
        for bits in 3..=5 {
            let tile: Vec<u8> = (0..32 * bits).map(|i| (i * 151 + 43) as u8).collect();
            let stream: Vec<u16> = tile
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|w| {
                    let word = u32::from_le_bytes(*w);
                    (0..32).map(move |b| (word >> (31 - b) & 1) as u16)
                })
                .collect();
            let mut out = [0; TILE];
            states(&tile, bits, &mut out);
            for (i, &state) in out.iter().enumerate() {
                let end = bits * (i + 1) + stream.len();
                let expected = (end - 16..end).fold(0, |s, b| s << 1 | stream[b % stream.len()]);
                assert_eq!(state, expected, "bits {bits}, weight {i}");
            }
        }
    }

    #[test]
    fn a_tile_covers_its_square_once() {
        let shape = Shape::new(5, 128, 128).unwrap();
        let mut places: Vec<usize> = (0..TILE).map(|i| shape.place(i)).collect();
        assert_eq!(places[..9], [0, 1, 8, 9, 1024, 1025, 1032, 1033, 2]);
        places.sort_unstable();
        assert!(places.iter().enumerate().all(|(i, &p)| p == i / 16 * 128 + i % 16));
    }

    #[test]
    fn tiles_by_band_picks_the_rows_asked_for() {
        // Every run of 8 tiles holds its number: 3 bands of 8 input tiles.
        let shape = Shape::new(4, 384, 128).unwrap();
        let data: Vec<u8> = (0..24).flat_map(|run| [run; 1024]).collect();
        let runs = |first_row, bands: usize| {
            let mut out = vec![0; bands * 8 * 1024];
            tiles_by_band(shape, &data, first_row, &mut out).map(|()| {
                assert!(out.as_chunks::<1024>().0.iter().all(|run| *run == [run[0]; 1024]));
                out.into_iter().step_by(1024).collect::<Vec<u8>>()
            })
        };
        assert_eq!(runs(256, 1), Ok(vec![2, 5, 8, 11, 14, 17, 20, 23]));
        assert_eq!(runs(0, 3).unwrap()[7..10], [21, 1, 4]);
        for (first_row, bands) in [(256, 2), (64, 1), (512, 0)] {
            assert_eq!(runs(first_row, bands), Err(Error::Shape));
        }
    }

    #[test]
    fn decodes_tiles_at_their_places_with_both_scales() {
        // One tile of ones among zeros, rotated back after decoding.
        let shape = Shape::new(4, 128, 256).unwrap();
        let mut data = vec![0; shape.bytes()];
        let tile = 11; // output tile 3 of input tile 1
        data[tile * 128..][..128].fill(0xFF);
        let mut out = vec![0.0; shape.weights()];
        let (input, output) = ([0x00, 0xBC].repeat(256), [0x00, 0x38].repeat(128));
        decode(shape, &data, &input, &output, &mut out).unwrap();
        along_rows(&mut out);
        along_columns(&mut out, 256);
        for (i, &v) in out.iter().enumerate() {
            let inside = i / 256 / 16 == 3 && i % 256 / 16 == 1;
            let value = if inside { codebook(0xFFFF) } else { codebook(0) };
            assert!((v / 128.0 + 0.5 * value).abs() < 1e-5, "{i}: {v}");
        }
        assert_eq!(decode(shape, &data[1..], &input, &output, &mut out), Err(Error::Shape));
        for (bits, rows, cols) in [(2, 128, 128), (6, 128, 128), (5, 64, 128), (5, 128, 0)] {
            assert_eq!(Shape::new(bits, rows, cols), None);
        }
    }
}
