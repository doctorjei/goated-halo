use super::{MASTER, Shape, three_bits};
use crate::Error;
use crate::hadamard::{BLOCK, along_columns, along_rows};
use crate::half::half_at;

/// Decodes the matrix in `data` to `out` and undoes the rotation:
/// W = diag(output) * H * M * H * diag(input), with H the orthonormal
/// Hadamard matrix. The two diagonals are little-endian f16 values.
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
    let (codes, rest) = data.split_at(shape.code_bytes(shape.weights()));
    let (pairs, masters) = rest.split_at(shape.rows * shape.row_pairs());
    let rows = out
        .chunks_exact_mut(shape.cols)
        .zip(codes.chunks_exact(shape.code_bytes(shape.cols)))
        .zip(pairs.chunks_exact(shape.row_pairs()))
        .zip(masters.chunks_exact(shape.row_masters()));
    for (((out, codes), pairs), masters) in rows {
        expand(shape, codes, out);
        for (g, out) in out.chunks_exact_mut(shape.group).enumerate() {
            let pair = &pairs[g / 2 * 3..][..3];
            let pair = u32::from_le_bytes([pair[0], pair[1], pair[2], 0]) >> (g % 2 * 12);
            let master = g * shape.group / MASTER;
            let gain = half_at(masters, 2 * master) * (pair & 63) as f32;
            let offset = half_at(masters, 2 * master + 1) * (pair >> 6 & 63) as f32;
            for value in out {
                *value = gain * *value - offset;
            }
        }
    }
    along_rows(out);
    along_columns(out, shape.cols);
    for (r, out) in out.chunks_exact_mut(shape.cols).enumerate() {
        // The two factors 1/sqrt(128) are applied together, exactly.
        let output = half_at(output_signs, r) / BLOCK as f32;
        for (value, input) in out.iter_mut().zip(input_signs.as_chunks::<2>().0) {
            *value *= output * half_at(input, 0);
        }
    }
    Ok(())
}

/// The codes of a row, as floats.
fn expand(shape: Shape, codes: &[u8], out: &mut [f32]) {
    let blocks = codes.chunks_exact(shape.code_bytes(BLOCK)).zip(out.as_chunks_mut::<BLOCK>().0);
    for (codes, out) in blocks {
        if shape.bits == 3 {
            for (place, out) in out.iter_mut().enumerate() {
                let [a, b, c] = three_bits(place).map(|(byte, shift)| codes[byte] >> shift & 1);
                *out = f32::from(a | b << 1 | c << 2);
            }
            continue;
        }
        let (low, high) = out.split_at_mut(64);
        for ((code, low), high) in codes.iter().zip(low).zip(high) {
            *low = f32::from(code & 15);
            *high = f32::from(code >> 4);
        }
    }
}
