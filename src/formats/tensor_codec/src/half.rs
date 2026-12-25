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
    fn every_half_has_its_value() {
        for half in 0..=u16::MAX {
            let (value, expected) = (from_half(half), by_definition(half));
            assert!(value.to_bits() == expected.to_bits() || value.is_nan() && expected.is_nan());
        }
        assert_eq!(half_at(&[0, 0, 0x00, 0xB8], 1), -0.5);
    }
}
