//! NVFP4: per 64 weights, four unsigned E4M3 scales and four groups of 16
//! signed E2M1 codes. Of a group, byte b holds weight b in its low nibble and
//! weight 8 + b in its high nibble.

use crate::Error;

/// Weights and bytes of a block.
pub const WEIGHTS: usize = 64;
pub const BYTES: usize = 36;

/// Twice the E2M1 values, whose halves the scale takes.
const CODES: [f32; 16] =
    [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0];

/// Decodes the blocks in `data` to `out`. A scale with its sign bit set is not
/// valid.
pub fn decode(data: &[u8], out: &mut [f32]) -> Result<(), Error> {
    let (blocks, rest) = data.as_chunks::<BYTES>();
    let (weights, tail) = out.as_chunks_mut::<WEIGHTS>();
    if !rest.is_empty() || !tail.is_empty() || blocks.len() != weights.len() {
        return Err(Error::Shape);
    }
    for (block, weights) in blocks.iter().zip(weights) {
        let (scales, codes) = block.split_at(4);
        let groups = codes.as_chunks::<8>().0.iter().zip(weights.as_chunks_mut::<16>().0);
        for (&scale, (codes, weights)) in scales.iter().zip(groups) {
            let scale = half_scale(scale).ok_or(Error::Values)?;
            let (low, high) = weights.split_at_mut(8);
            for ((code, low), high) in codes.iter().zip(low).zip(high) {
                *low = scale * CODES[usize::from(code & 15)];
                *high = scale * CODES[usize::from(code >> 4)];
            }
        }
    }
    Ok(())
}

/// Half an E4M3 scale; its NaN counts as zero, as in GGML.
fn half_scale(bits: u8) -> Option<f32> {
    let (exponent, mantissa) = (u32::from(bits >> 3), f32::from(bits & 7));
    let power = |exponent: u32| f32::from_bits(exponent << 23);
    match bits {
        0x7F => Some(0.0),
        0x80.. => None,
        // 2^-10 and 2^(exponent - 11).
        _ if exponent == 0 => Some(mantissa * power(117)),
        _ => Some((8.0 + mantissa) * power(exponent + 116)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_every_code_and_scale() {
        for bits in 0..=u8::MAX {
            let mut block = [0; BYTES];
            block[1] = bits;
            block[12..20]
                .copy_from_slice(&std::array::from_fn::<u8, 8, _>(|i| (i * 17 + 128) as u8));
            let mut out = [1.0; WEIGHTS];
            let result = decode(&block, &mut out);
            if bits > 127 {
                assert_eq!(result, Err(Error::Values));
                continue;
            }
            let (exponent, mantissa) = (i32::from(bits >> 3), f32::from(bits & 7));
            let scale = match exponent {
                _ if bits == 127 => 0.0,
                0 => mantissa * 2f32.powi(-9),
                _ => (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7),
            };
            for (i, value) in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].into_iter().enumerate() {
                assert_eq!((out[16 + i], out[24 + i]), (scale * value, -scale * value));
            }
            assert!(out[..16].iter().chain(&out[32..]).all(|&v| v == 0.0));
        }
        assert_eq!(decode(&[0; BYTES], &mut [0.0; 32]), Err(Error::Shape));
        assert_eq!(decode(&[0; 35], &mut []), Err(Error::Shape));
    }
}
