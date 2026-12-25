use super::{Shape, TILE, codebook, states};
use crate::Error;
use crate::hadamard::{BLOCK, along_columns, along_rows};
use crate::half::half_at;

/// Decodes the matrix in `data` to `out`, row by row, and undoes the rotation
/// as `goat::decode` does. The magnitudes of the two diagonals scale the
/// weights.
pub fn decode(
    shape: Shape,
    data: &[u8],
    input_signs: &[u8],
    output_signs: &[u8],
    out: &mut [f32],
) -> Result<(), Error> {
    if data.len() != shape.bytes()
        || input_signs.len() != 2 * shape.cols
        || output_signs.len() != 2 * shape.rows
        || out.len() != shape.weights()
    {
        return Err(Error::Shape);
    }
    let places: [usize; TILE] = std::array::from_fn(|i| shape.place(i));
    let mut codes = [0; TILE];
    for (t, tile) in data.chunks_exact(shape.tile_bytes()).enumerate() {
        states(tile, shape.bits, &mut codes);
        let values = codes.map(codebook);
        let out = &mut out[shape.tile_start(t)..];
        for (value, place) in values.iter().zip(places) {
            out[place] = *value;
        }
    }
    along_rows(out);
    along_columns(out, shape.cols);
    for (r, out) in out.chunks_exact_mut(shape.cols).enumerate() {
        let output = half_at(output_signs, r);
        for (value, input) in out.iter_mut().zip(input_signs.as_chunks::<2>().0) {
            // The two factors 1/sqrt(128) are applied together, exactly.
            *value = *value * output * (half_at(input, 0) / BLOCK as f32);
        }
    }
    Ok(())
}
