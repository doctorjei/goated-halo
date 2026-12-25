//! GGML's Q6_K: per 256 weights, 128 bytes of low nibbles, 64 of high bit
//! pairs, a signed scale per 16 weights and an f16 scale. Each 128 weights are
//! four runs of 32: runs 0 and 2, and 1 and 3, share the bytes of low nibbles,
//! and all four those of high bits.

use crate::Error;
use crate::half::half_at;

/// Weights and bytes of a block.
pub const WEIGHTS: usize = 256;
pub const BYTES: usize = 210;

/// Decodes the blocks in `data` to `out`.
pub fn decode(data: &[u8], out: &mut [f32]) -> Result<(), Error> {
    let (blocks, rest) = data.as_chunks::<BYTES>();
    let (weights, tail) = out.as_chunks_mut::<WEIGHTS>();
    if !rest.is_empty() || !tail.is_empty() || blocks.len() != weights.len() {
        return Err(Error::Shape);
    }
    for (block, weights) in blocks.iter().zip(weights) {
        let (low, rest) = block.split_at(128);
        let (high, scales) = rest.split_at(64);
        let block_scale = half_at(scales, 8);
        for (r, run) in weights.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (half, r) = (r / 4, r % 4);
            let low = &low[half * 64 + r % 2 * 32..][..32];
            let high = &high[half * 32..][..32];
            for (s, run) in run.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let scale = block_scale * f32::from(scales[half * 8 + r * 2 + s] as i8);
                let codes = low[s * 16..][..16].iter().zip(&high[s * 16..][..16]);
                for (weight, (low, high)) in run.iter_mut().zip(codes) {
                    let code = low >> (r / 2 * 4) & 15 | (high >> (r * 2) & 3) << 4;
                    *weight = scale * (f32::from(code) - 32.0);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_what_the_layout_says() {
        let mut data = [0; 2 * BYTES];
        let mut expected = Vec::new();
        for (b, block) in data.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
            let (bits, scale) = [(0x3C, 1.0), (0xB8, -0.5)][b];
            block[209] = bits;
            for i in 0..WEIGHTS {
                let code = (i * 5 + i / 64 + b) % 64;
                let group_scale = (i / 16) as i32 * 17 - 128;
                block[192 + i / 16] = group_scale as u8;
                let (half, run, at) = (i / 128, i % 128 / 32, i % 32);
                block[half * 64 + run % 2 * 32 + at] |= ((code & 15) << (run / 2 * 4)) as u8;
                block[128 + half * 32 + at] |= ((code >> 4) << (run * 2)) as u8;
                expected.push(scale * group_scale as f32 * (code as f32 - 32.0));
            }
        }
        let mut out = [1.0; 2 * WEIGHTS];
        decode(&data, &mut out).unwrap();
        assert_eq!(out[..], expected[..]);
        assert_eq!(decode(&data, &mut out[1..]), Err(Error::Shape));
        assert_eq!(decode(&data[1..], &mut out), Err(Error::Shape));
    }
}
