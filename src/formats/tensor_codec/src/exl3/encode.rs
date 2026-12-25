use super::feedback::feedback;
use super::search::Search;
use super::{SIDE, Shape, TILE, codebook};
use crate::hadamard::{BLOCK, along_columns, along_rows};
use crate::half::{from_half, to_half};
use crate::parallel::for_each;
use crate::{Error, zeros};

/// Finds, for whole tiles of targets, the states of the nearest values: as
/// `Search` does, but elsewhere, such as on a GPU. False: it failed.
pub type TileSearch<'a> = &'a mut dyn FnMut(&[f32], &mut [u16]) -> bool;

pub struct Options<'a> {
    /// Picks the random signs of the inputs and outputs.
    pub seed: u64,
    /// Added to the diagonal of the moments, as a fraction of its mean.
    pub damp: f32,
    pub threads: usize,
    /// `None` searches on the CPU.
    pub search: Option<TileSearch<'a>>,
}

/// The buffers of an encoded matrix, as `decode` reads them.
pub struct Encoded<'a> {
    pub data: &'a mut [u8],
    pub input_signs: &'a mut [u8],
    pub output_signs: &'a mut [u8],
}

/// Encodes `weights`, `cols` inputs by row, block of columns by block: each
/// block's errors move into the columns after it (block LDLQ), where the
/// inputs' correlations, their second `moments` E[x x^T], make up for them.
pub fn encode(
    shape: Shape,
    weights: &[f32],
    moments: &[f32],
    options: Options,
    out: Encoded,
) -> Result<(), Error> {
    let Shape { bits, rows, cols } = shape;
    let Options { seed, damp, threads, mut search } = options;
    if weights.len() != shape.weights()
        || Some(moments.len()) != cols.checked_mul(cols)
        || out.data.len() != shape.bytes()
        || out.input_signs.len() != 2 * cols
        || out.output_signs.len() != 2 * rows
    {
        return Err(Error::Shape);
    }
    if !weights.iter().chain(moments).chain([&damp]).all(|v| v.is_finite()) {
        return Err(Error::Values);
    }
    let signs: Vec<f32> = (0..cols).map(|c| random_sign(seed, c)).collect();
    write_halves(&signs, out.input_signs);
    let feedback = feedback(moments, &signs, damp, threads)?;

    // The rows, scaled to a mean square of one and rotated.
    let mut rotated = zeros::<f32>(shape.weights())?;
    let bands = rotated.chunks_exact_mut(BLOCK * cols).zip(weights.chunks_exact(BLOCK * cols));
    for_each(
        threads,
        bands.enumerate(),
        || (),
        |(), (b, (band, weights))| {
            let pairs = band.chunks_exact_mut(cols).zip(weights.chunks_exact(cols));
            for (r, (row, weights)) in pairs.enumerate() {
                let square: f64 = weights.iter().map(|&w| f64::from(w) * f64::from(w)).sum();
                let size = (square / cols as f64).sqrt() as f32;
                // A random sign per row too, which the fit of its scale keeps.
                let scale = if size > 0.0 { size } else { 1.0 } * random_sign(!seed, b * BLOCK + r);
                for ((value, weight), sign) in row.iter_mut().zip(weights).zip(&signs) {
                    *value = weight * (sign / scale);
                }
            }
            rotate(band, cols);
        },
    );

    let tiles = rows / SIDE;
    let mut moved = zeros::<f32>(shape.weights())?;
    let mut coded = zeros::<f32>(shape.weights())?;
    let mut targets = zeros::<f32>(tiles * TILE)?;
    let mut states = zeros::<u16>(tiles * TILE)?;
    let places: [usize; TILE] = std::array::from_fn(|i| shape.place(i));
    for (block, data) in out.data.chunks_exact_mut(tiles * shape.tile_bytes()).enumerate() {
        let start = |tile: usize| shape.tile_start(block * tiles + tile);
        for (t, targets) in targets.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
            for (target, place) in targets.iter_mut().zip(places) {
                *target = rotated[start(t) + place] + moved[start(t) + place];
            }
        }
        match &mut search {
            Some(search) => {
                if !search(&targets, &mut states) {
                    return Err(Error::Search);
                }
            }
            None => {
                let tiles = targets.as_chunks().0.iter().zip(states.as_chunks_mut().0);
                for_each(
                    threads,
                    tiles,
                    || Search::new(bits),
                    |search, (targets, states)| {
                        search.tile(targets, states);
                    },
                );
            }
        }
        let tiles = states.as_chunks::<TILE>().0.iter().zip(data.chunks_exact_mut(32 * bits));
        for (t, (states, data)) in tiles.enumerate() {
            pack(states, bits, data);
            for (state, place) in states.iter().zip(places) {
                coded[start(t) + place] = codebook(*state);
            }
        }
        let first = block * SIDE;
        let rows = moved.chunks_exact_mut(cols).enumerate();
        for_each(
            threads,
            rows,
            || (),
            |(), (r, moved)| {
                let at = r * cols + first;
                let errors: [f32; SIDE] = std::array::from_fn(|i| rotated[at + i] - coded[at + i]);
                carry(&mut moved[first + SIDE..], &errors, &feedback[first * cols..], cols);
            },
        );
    }

    // Rotate the coded rows back and fit each one's scale to its weights.
    let bands = coded.chunks_exact_mut(BLOCK * cols).zip(weights.chunks_exact(BLOCK * cols));
    let bands = bands.zip(out.output_signs.as_chunks_mut::<{ 2 * BLOCK }>().0);
    for_each(
        threads,
        bands,
        || (),
        |(), ((band, weights), scales)| {
            rotate(band, cols);
            let pairs = band.chunks_exact(cols).zip(weights.chunks_exact(cols));
            for ((row, weights), scale) in pairs.zip(scales.as_chunks_mut::<2>().0) {
                let (mut product, mut square) = (0.0, 0.0);
                for ((value, weight), sign) in row.iter().zip(weights).zip(&signs) {
                    let value = f64::from(*value) * f64::from(*sign);
                    product += value * f64::from(*weight);
                    square += value * value;
                }
                let fitted = if square > 0.0 { (product / square) as f32 } else { 0.0 };
                *scale = to_half(fitted).to_le_bytes();
            }
        },
    );
    let finite = |half: &[u8; 2]| from_half(u16::from_le_bytes(*half)).is_finite();
    let scales = out.output_signs.as_chunks::<2>().0;
    if scales.iter().all(finite) { Ok(()) } else { Err(Error::Values) }
}

/// Applies the orthonormal transform to both sides of 128 rows.
fn rotate(band: &mut [f32], cols: usize) {
    along_rows(band);
    along_columns(band, cols);
    for value in band {
        *value /= BLOCK as f32;
    }
}

/// Adds a block's `errors`, times the ends of its rows of feedback, to the
/// `rest` of a row.
fn carry(rest: &mut [f32], errors: &[f32; SIDE], feedback: &[f32], cols: usize) {
    let start = cols - rest.len();
    for (i, e) in errors.as_chunks::<4>().0.iter().enumerate() {
        let ends = |j: usize| feedback[(4 * i + j) * cols + start..][..rest.len()].iter();
        let ends = ends(0).zip(ends(1)).zip(ends(2)).zip(ends(3));
        for (value, (((a, b), c), d)) in rest.iter_mut().zip(ends) {
            *value = *value + e[0] * a + e[1] * b + e[2] * c + e[3] * d;
        }
    }
}

/// Writes the newest bits of each state as the stream of a tile.
fn pack(states: &[u16; TILE], bits: usize, tile: &mut [u8]) {
    let (words, _) = tile.as_chunks_mut::<4>();
    let mut stream = 0u64;
    let mut held = 0;
    let mut words = words.iter_mut();
    for state in states {
        stream = stream << bits | u64::from(state & ((1 << bits) - 1));
        held += bits;
        if held >= 32 {
            held -= 32;
            if let Some(word) = words.next() {
                *word = ((stream >> held) as u32).to_le_bytes();
            }
        }
    }
}

fn write_halves(values: &[f32], out: &mut [u8]) {
    for (value, out) in values.iter().zip(out.as_chunks_mut::<2>().0) {
        *out = to_half(*value).to_le_bytes();
    }
}

/// The `i`-th sign of a seed.
fn random_sign(seed: u64, i: usize) -> f32 {
    if mix(seed ^ mix(i as u64)) & 1 == 0 { 1.0 } else { -1.0 }
}

/// A step of the SplitMix64 generator.
fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::{decode, states};

    #[test]
    fn packed_states_read_back() {
        for bits in 3..=5 {
            let tile: Vec<u8> = (0..32 * bits).map(|i| (i * 73 + 19) as u8).collect();
            let mut path = [0; TILE];
            states(&tile, bits, &mut path);
            let mut packed = vec![0; tile.len()];
            pack(&path, bits, &mut packed);
            assert_eq!(packed, tile);
        }
    }

    /// Errors of coding a matrix for inputs with these moments: the outputs'
    /// share of the squares, tr(E H E^T) / tr(W H W^T).
    fn loss(shape: Shape, weights: &[f32], coded_for: &[f32], moments: &[f32], gpu: bool) -> f64 {
        let Shape { bits, rows, cols } = shape;
        let (mut data, mut input, mut output) =
            (vec![0; shape.bytes()], vec![0; 2 * cols], vec![0; 2 * rows]);
        let mut calls = 0;
        let mut elsewhere = |targets: &[f32], states: &mut [u16]| {
            calls += 1;
            let mut search = Search::new(bits);
            for (t, s) in targets.as_chunks().0.iter().zip(states.as_chunks_mut().0) {
                search.tile(t, s);
            }
            true
        };
        let search: Option<TileSearch> = if gpu { Some(&mut elsewhere) } else { None };
        let options = Options { seed: 3, damp: 0.01, threads: 4, search };
        let out = Encoded { data: &mut data, input_signs: &mut input, output_signs: &mut output };
        encode(shape, weights, coded_for, options, out).unwrap();
        assert_eq!(calls, if gpu { cols / SIDE } else { 0 });
        let mut coded = vec![0.0; shape.weights()];
        decode(shape, &data, &input, &output, &mut coded).unwrap();
        let norm = |of: &dyn Fn(usize) -> f32| -> f64 {
            let row = |r: usize| (0..cols).map(|c| of(r * cols + c)).collect::<Vec<_>>();
            let square = |row: Vec<f32>| -> f64 {
                let products = moments.chunks_exact(cols).zip(&row).map(|(h, a)| {
                    let sum: f32 = h.iter().zip(&row).map(|(h, b)| h * b).sum();
                    f64::from(a * sum)
                });
                products.sum()
            };
            (0..rows).map(|r| square(row(r))).sum()
        };
        norm(&|i| coded[i] - weights[i]) / norm(&|i| weights[i])
    }

    #[test]
    fn coding_for_the_inputs_lowers_the_loss() {
        let cols = 128;
        let shape = Shape::new(3, 128, cols).unwrap();
        let weights: Vec<f32> = (0..shape.weights())
            .map(|i| random_sign(1, i) * (0.2 + (mix(i as u64) % 1000) as f32 / 1000.0))
            .collect();
        let moments: Vec<f32> =
            (0..cols * cols).map(|i| 0.95f32.powi((i / cols).abs_diff(i % cols) as i32)).collect();
        let plain: Vec<f32> = (0..cols * cols).map(|i| f32::from(i % (cols + 1) == 0)).collect();
        let without = loss(shape, &weights, &plain, &moments, true);
        let with = loss(shape, &weights, &moments, &moments, false);
        // Three bits leave about 1/50 of the squares.
        assert!(without < 0.03 && with < 0.8 * without, "{with} {without}");
    }

    #[test]
    fn wrong_buffers_and_values_are_refused() {
        let shape = Shape::new(4, 128, 128).unwrap();
        let code = |weight: f32, moment: f32, bytes: usize| {
            let options =
                Options { seed: 1, damp: 0.01, threads: 1, search: Some(&mut |_, _| false) };
            let (mut data, mut input, mut output) = (vec![0; bytes], [0; 256], [0; 256]);
            let out =
                Encoded { data: &mut data, input_signs: &mut input, output_signs: &mut output };
            encode(shape, &[weight; 128 * 128], &[moment; 128 * 128], options, out)
        };
        assert_eq!(code(1.0, 1.0, shape.bytes()), Err(Error::Search));
        assert_eq!(code(1.0, 1.0, 1), Err(Error::Shape));
        assert_eq!(code(f32::NAN, 1.0, shape.bytes()), Err(Error::Values));
        assert_eq!(code(1.0, -1.0, shape.bytes()), Err(Error::Values));
    }
}
