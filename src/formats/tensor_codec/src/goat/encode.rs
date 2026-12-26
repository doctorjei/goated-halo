use super::{MASTER, Shape, nibble, three_bits};
use crate::hadamard::BLOCK;
use crate::half::{round_to_half, to_half};
use crate::{Error, zeros};

/// The largest gain and offset.
const STEPS: f32 = 63.0;
/// The largest value of a half.
const LARGEST: f32 = 65504.0;
/// Values summed side by side. The sums, and so the codes, do not depend on
/// the instructions the compiler picks.
const LANES: usize = 16;

/// Encodes the rotated `weights` of a matrix into `out`, column group by column
/// group: each group's rounding errors move into the columns after it (LDLQ),
/// where the inputs' correlations make up for them. `weights` ends as the
/// weights the codes were chosen for.
///
/// With H the second moments of the inputs in the rotated basis, usually
/// damped, `upper` is the upper triangular U with inv(H) = transpose(U) * U,
/// row by row, and `importance` the diagonal of H.
pub fn encode(
    shape: Shape,
    weights: &mut [f32],
    upper: &[f32],
    importance: &[f32],
    out: &mut [u8],
) -> Result<(), Error> {
    let Shape { bits, group, rows, cols } = shape;
    let half = if bits == 3 { 4.0 } else { 8.0 };
    if weights.len() != shape.weights()
        || Some(upper.len()) != cols.checked_mul(cols)
        || importance.len() != cols
        || out.len() != shape.bytes()
    {
        return Err(Error::Shape);
    }
    let positive = |v: f32| v.is_finite() && v > 0.0;
    if !weights.iter().chain(upper).all(|v| v.is_finite())
        || !upper.iter().step_by(cols + 1).all(|&v| positive(v))
        || !importance.iter().all(|&v| v == 0.0 || positive(v))
    {
        return Err(Error::Values);
    }
    let mut errors = zeros::<f32>(rows * group)?;
    // Per row, the masters and the fit of the first group they cover.
    let mut masters = Vec::new();
    masters.try_reserve_exact(rows).map_err(|_| Error::Memory)?;

    out.fill(0);
    let (codes, rest) = out.split_at_mut(shape.code_bytes(shape.weights()));
    let (pairs, halves) = rest.split_at_mut(rows * shape.row_pairs());
    for at in (0..cols).step_by(group) {
        if at % MASTER == 0 {
            masters.clear();
            let end = cols.min(at + MASTER);
            for (row, halves) in
                weights.chunks_exact(cols).zip(halves.chunks_exact_mut(shape.row_masters()))
            {
                let (master, first) = fit_masters(&row[at..end], &importance[at..end], group, half)
                    .ok_or(Error::Values)?;
                let halves = &mut halves[at / MASTER * 4..][..4];
                halves[..2].copy_from_slice(&to_half(master.gain).to_le_bytes());
                halves[2..].copy_from_slice(&to_half(master.offset).to_le_bytes());
                masters.push((master, first));
            }
        }
        for (r, row) in weights.chunks_exact_mut(cols).enumerate() {
            let values = &mut row[at..at + group];
            let (master, first) = masters[r];
            let part = Group::new(values, &importance[at..at + group], half);
            let fit = if at % MASTER == 0 { first } else { search(&part) };
            let (gain, offset) = quantize(&part, master, fit);
            let pair = u32::from(gain) | u32::from(offset) << 6;
            let index = at / group;
            let to = &mut pairs[r * shape.row_pairs() + index / 2 * 3..][..3];
            for (to, bits) in to.iter_mut().zip((pair << (index % 2 * 12)).to_le_bytes()) {
                *to |= bits;
            }
            let scale = Scale {
                gain: master.gain * f32::from(gain),
                offset: master.offset * f32::from(offset),
                most: 2.0 * half - 1.0,
            };
            let block = shape.code_bytes(BLOCK);
            let codes = &mut codes[(r * cols + at) / BLOCK * block..][..block];
            for i in 0..group {
                let code = scale.code(values[i]);
                let place = (at + i) % BLOCK;
                put(bits, codes, place, code as u8);
                let factors = &upper[(at + i) * cols + at..][..group];
                let error = (values[i] - scale.value(code)) / factors[i];
                errors[r * group + i] = error;
                for (value, factor) in values[i + 1..].iter_mut().zip(&factors[i + 1..]) {
                    *value -= error * factor;
                }
            }
        }
        if at + group < cols {
            let factors = &upper[at * cols..][..group * cols];
            for (row, errors) in weights.chunks_exact_mut(cols).zip(errors.chunks_exact(group)) {
                carry(&mut row[at + group..], errors, factors, cols);
            }
        }
    }
    Ok(())
}

/// Stores the code of weight `place` in the zeroed `codes` of its block.
fn put(bits: usize, codes: &mut [u8], place: usize, code: u8) {
    if bits == 3 {
        for (bit, (byte, shift)) in three_bits(place).into_iter().enumerate() {
            codes[byte] |= (code >> bit & 1) << shift;
        }
    } else {
        let (byte, shift) = nibble(place);
        codes[byte] |= code << shift;
    }
}

/// Subtracts the `errors` of a group, times the ends of its rows of factors,
/// from the `rest` of a row.
fn carry(rest: &mut [f32], errors: &[f32], factors: &[f32], cols: usize) {
    let start = cols - rest.len();
    for (e, factors) in errors.as_chunks::<4>().0.iter().zip(factors.chunks_exact(4 * cols)) {
        let ends = |i: usize| factors[i * cols + start..][..rest.len()].iter();
        let ends = ends(0).zip(ends(1)).zip(ends(2)).zip(ends(3));
        for (value, (((a, b), c), d)) in rest.iter_mut().zip(ends) {
            *value -= e[0] * a + e[1] * b + e[2] * c + e[3] * d;
        }
    }
}

/// Values are gain * code - offset, codes 0 to `most`.
#[derive(Debug, Clone, Copy)]
struct Scale {
    gain: f32,
    offset: f32,
    most: f32,
}

impl Scale {
    fn code(self, value: f32) -> f32 {
        if self.gain == 0.0 {
            return 0.0;
        }
        ((value + self.offset) / self.gain).round_ties_even().clamp(0.0, self.most)
    }

    fn value(self, code: f32) -> f32 {
        self.gain * code - self.offset
    }
}

/// Values are step * code + center, codes -half to half - 1 and a step of
/// either sign.
#[derive(Debug, Clone, Copy)]
struct Fit {
    step: f32,
    center: f32,
    error: f32,
}

impl Fit {
    /// The same values with codes from 0, but for an offset below zero.
    fn scale(self, half: f32) -> Scale {
        let lowest = if self.step > 0.0 { -half } else { half - 1.0 };
        let offset = (-(self.center + lowest * self.step)).max(0.0);
        Scale { gain: self.step.abs(), offset, most: 2.0 * half - 1.0 }
    }
}

/// The masters of a row's `values`, and the fit of their first group. `None`
/// when a half cannot hold them.
fn fit_masters(
    values: &[f32],
    importance: &[f32],
    group: usize,
    half: f32,
) -> Option<(Scale, Fit)> {
    // The steps of larger values may not fit; this also refuses a NaN.
    if !values.iter().all(|v| v.abs() <= LARGEST) {
        return None;
    }
    let mut most = Scale { gain: 0.0, offset: 0.0, most: 2.0 * half - 1.0 };
    let mut first = None;
    for (values, importance) in values.chunks_exact(group).zip(importance.chunks_exact(group)) {
        let fit = search(&Group::new(values, importance, half));
        let scale = fit.scale(half);
        most.gain = most.gain.max(scale.gain);
        most.offset = most.offset.max(scale.offset);
        first.get_or_insert(fit);
    }
    let master = Scale {
        gain: round_to_half(most.gain / STEPS),
        offset: round_to_half(most.offset / STEPS),
        ..most
    };
    (master.gain.is_finite() && master.offset.is_finite()).then_some((master, first?))
}

/// The gain and offset near `fit` that code the values best.
fn quantize(group: &Group, master: Scale, fit: Fit) -> (u8, u8) {
    if master.gain <= 0.0 {
        return (0, 0);
    }
    let scale = fit.scale(group.half);
    // A conversion to an integer saturates.
    let nearest = |value: f32, master: f32| {
        if master > 0.0 { (value / master).round_ties_even() as i32 } else { 0 }
    };
    let gain = nearest(scale.gain, master.gain).min(1 << 16);
    let offset = nearest(scale.offset, master.offset).min(1 << 16);
    let mut best = None;
    let mut least = f32::INFINITY;
    let mut codes = [0.0; BLOCK];
    for gain in (gain - 2).max(1)..=(gain + 2).min(63) {
        for offset in (offset - 2).max(0)..=(offset + 2).min(63) {
            let step = master.gain * gain as f32;
            let center = group.half * step - master.offset * offset as f32;
            let error = group.round(step, center, &mut codes);
            if error < least {
                least = error;
                best = Some((gain as u8, offset as u8));
            }
        }
    }
    // The nearest ones in range.
    best.unwrap_or((gain.clamp(1, 63) as u8, offset.clamp(0, 63) as u8))
}

/// The step and center that code the values best: a grid of starting points,
/// each refined by least squares.
fn search(group: &Group) -> Fit {
    let half = group.half;
    let (low, high) = group
        .values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &v| (low.min(v), high.max(v)));
    let largest = high.max(-low);
    let mut codes = [0.0; BLOCK];
    let mut best = Fit { step: 0.0, center: 0.0, error: f32::INFINITY };
    if largest > 0.0 {
        for k in 0..16u8 {
            let step = largest / (half - 1.5 + 0.05 * half * f32::from(k));
            refine(group, step, None, &mut codes, &mut best);
            refine(group, -step, None, &mut codes, &mut best);
        }
    }
    if high > low {
        for k in 0..16u8 {
            let step = (high - low) / (2.0 * half - 2.0 + 0.0875 * half * f32::from(k));
            // Clip both ends, only the top, or only the bottom.
            let middle = 0.5 * (high + low) + 0.5 * step;
            for center in [middle, low + half * step, high - (half - 1.0) * step] {
                refine(group, step, Some(center), &mut codes, &mut best);
            }
        }
    }
    best
}

/// Rounds with a step and center, then twice with the ones that suit those
/// codes best, and keeps the best of the three in `best`. Without a center it
/// stays zero.
fn refine(
    group: &Group,
    mut step: f32,
    center: Option<f32>,
    codes: &mut [f32; BLOCK],
    best: &mut Fit,
) {
    let fitted = center.is_some();
    let mut center = center.unwrap_or(0.0);
    for pass in 0..3 {
        step = round_to_half(step);
        center = round_to_half(center);
        if step == 0.0 {
            return;
        }
        let error = group.round(step, center, codes);
        if error < best.error {
            *best = Fit { step, center, error };
        }
        if pass == 2 {
            return;
        }
        let [qq, q, qv] = group.moments(codes);
        let (one, v) = (group.one, group.value);
        if fitted {
            let determinant = qq * one - q * q;
            if determinant <= 1e-12 * qq * one {
                return;
            }
            step = (one * qv - q * v) / determinant;
            center = (qq * v - q * qv) / determinant;
        } else {
            if qq <= 0.0 {
                return;
            }
            step = qv / qq;
        }
    }
}

/// The values of a group with their weights in the error, and the sums over
/// them that no code changes.
struct Group<'a> {
    values: &'a [f32],
    importance: &'a [f32],
    /// Codes go from -half to half - 1.
    half: f32,
    /// The weighted sums of 1 and value.
    one: f32,
    value: f32,
}

impl<'a> Group<'a> {
    fn new(values: &'a [f32], importance: &'a [f32], half: f32) -> Self {
        let mut sums = [[0.0; LANES]; 2];
        for (v, w) in values.as_chunks::<LANES>().0.iter().zip(importance.as_chunks::<LANES>().0) {
            for i in 0..LANES {
                sums[0][i] += w[i];
                sums[1][i] += w[i] * v[i];
            }
        }
        let [one, value] = sums.map(total);
        Self { values, importance, half, one, value }
    }

    /// The values and weights, `LANES` at a time.
    fn lanes(&self) -> impl Iterator<Item = (&[f32; LANES], &[f32; LANES])> {
        self.values.as_chunks().0.iter().zip(self.importance.as_chunks().0)
    }

    /// Codes the values with a step and center and returns the weighted
    /// squared error.
    #[inline]
    fn round(&self, step: f32, center: f32, codes: &mut [f32; BLOCK]) -> f32 {
        let inverse = 1.0 / step;
        let (lowest, highest) = (-self.half, self.half - 1.0);
        let mut sums = [0.0; LANES];
        for ((v, w), codes) in self.lanes().zip(codes.as_chunks_mut::<LANES>().0) {
            for i in 0..LANES {
                let from_center = v[i] - center;
                let code = (from_center * inverse).round_ties_even();
                let code = if code < lowest { lowest } else { code };
                let code = if code > highest { highest } else { code };
                codes[i] = code;
                let error = from_center - code * step;
                sums[i] += w[i] * error * error;
            }
        }
        total(sums)
    }

    /// The weighted sums of code * code, code and code * value.
    #[inline]
    fn moments(&self, codes: &[f32; BLOCK]) -> [f32; 3] {
        let mut sums = [[0.0; LANES]; 3];
        for ((v, w), q) in self.lanes().zip(codes.as_chunks::<LANES>().0) {
            for i in 0..LANES {
                let weighted = w[i] * q[i];
                sums[0][i] += weighted * q[i];
                sums[1][i] += weighted;
                sums[2][i] += weighted * v[i];
            }
        }
        sums.map(total)
    }
}

/// The sum of the lanes, pair by pair.
#[inline]
fn total(lanes: [f32; LANES]) -> f32 {
    let eight: [f32; 8] = std::array::from_fn(|i| lanes[i] + lanes[i + 8]);
    let four: [f32; 4] = std::array::from_fn(|i| eight[i] + eight[i + 4]);
    (four[0] + four[2]) + (four[1] + four[3])
}
