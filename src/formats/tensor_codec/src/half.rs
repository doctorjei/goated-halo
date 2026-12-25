//! IEEE half precision, without branches so that loops over it vectorize.

/// The value of the half with these bits, exactly.
#[inline(always)]
pub fn from_half(half: u16) -> f32 {
    let word = u32::from(half) << 16;
    let sign = word & 0x8000_0000;
    let magnitude = word << 1;
    let normal = f32::from_bits((magnitude >> 4) + (0xE0 << 23)) * f32::from_bits(0x0780_0000);
    let subnormal = f32::from_bits((magnitude >> 17) | (126 << 23)) - 0.5;
    let bits = if magnitude < 1 << 27 { subnormal.to_bits() } else { normal.to_bits() };
    f32::from_bits(sign | bits)
}

/// The bits of the half nearest to `value`, ties to even.
#[inline(always)]
pub fn to_half(value: f32) -> u16 {
    let word = value.to_bits();
    let magnitude = word << 1;
    // Adding a power of two chosen by the exponent rounds the significand;
    // the two factors overflow what a half cannot hold to infinity.
    let scaled = value.abs() * f32::from_bits(0x7780_0000) * f32::from_bits(0x0880_0000);
    let bias = (magnitude & 0xFF00_0000).max(0x7100_0000);
    let rounded = (f32::from_bits((bias >> 1) + 0x0780_0000) + scaled).to_bits();
    let finite = ((rounded >> 13) & 0x7C00) + (rounded & 0x0FFF);
    let bits = if magnitude > 0xFF00_0000 { 0x7E00 } else { finite };
    ((word >> 16) & 0x8000 | bits) as u16
}

/// `from_half(to_half(value))`, but for the sign of a NaN.
#[inline(always)]
pub fn round_to_half(value: f32) -> f32 {
    // As in `to_half`, where the sum has the ulp of a half times four.
    let scaled = value.abs() * f32::from_bits(0x7780_0000) * f32::from_bits(0x0880_0000);
    let bias = ((value.to_bits() << 1) & 0xFF00_0000).clamp(0x7100_0000, 0x8F00_0000);
    let bias = f32::from_bits((bias >> 1) + 0x0780_0000);
    let rounded = (bias + scaled - bias) * 0.25;
    // The next power of two after the largest half is infinite.
    let rounded = if rounded >= 65536.0 { f32::INFINITY } else { rounded };
    rounded.copysign(value)
}

/// The `i`-th of the little-endian halves in `bytes`.
#[inline(always)]
pub fn half_at(bytes: &[u8], i: usize) -> f32 {
    from_half(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of a half from its fields.
    fn by_definition(half: u16) -> f32 {
        let (exponent, mantissa) = (i32::from(half >> 10 & 31), f32::from(half & 1023));
        let value = match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 if mantissa == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024.0 + mantissa) * 2f32.powi(exponent - 25),
        };
        if half >> 15 == 1 { -value } else { value }
    }

    #[test]
    fn every_half_reads_and_writes_back() {
        for half in 0..=u16::MAX {
            let (value, expected) = (from_half(half), by_definition(half));
            if expected.is_nan() {
                assert!(value.is_nan() && from_half(to_half(value)).is_nan());
            } else {
                assert_eq!(value.to_bits(), expected.to_bits(), "{half:#x}");
                assert_eq!(to_half(value), half);
            }
        }
    }

    #[test]
    fn rounds_to_nearest_and_ties_to_even() {
        for half in 0..0x7BFFu16 {
            let (low, high) = (from_half(half), from_half(half + 1));
            let middle = (low + high) / 2.0; // exact: a half has 11 bits
            assert_eq!(to_half(middle), half + (half & 1), "{half:#x}");
            assert_eq!(to_half(f32::from_bits(middle.to_bits() - 1)), half);
            assert_eq!(to_half(-f32::from_bits(middle.to_bits() + 1)), (half + 1) | 0x8000);
        }
        for bits in (0..=u32::MAX).step_by(65_521) {
            let value = f32::from_bits(bits);
            let (rounded, expected) = (round_to_half(value), from_half(to_half(value)));
            assert!(
                rounded.to_bits() == expected.to_bits() || rounded.is_nan() && value.is_nan(),
                "{value:e}"
            );
        }
        assert_eq!(to_half(65519.99), 0x7BFF);
        assert_eq!(to_half(65520.0), 0x7C00);
        assert_eq!(to_half(f32::MAX), 0x7C00);
        assert_eq!(to_half(-0.0), 0x8000);
    }
}
