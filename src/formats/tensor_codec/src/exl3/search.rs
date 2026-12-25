use super::{TILE, codebook};

const STATES: usize = 1 << 16;
/// The cost of a state no path may use.
const CLOSED: f32 = 3.0e38;
const LANES: usize = 16;

/// Finds the states whose codebook values are nearest a tile's targets, on the
/// CPU: two passes of the Viterbi algorithm over all 65,536 states.
///
/// The stream is a circle, so the first state's oldest bits are the last
/// state's newest. A free pass over the weights turned by half finds good bits
/// for that seam in the middle of its path, and a pass in order keeps them at
/// both ends.
pub struct Search {
    bits: usize,
    codebook: Vec<f32>,
    /// Per state, the least cost of a path to it.
    costs: Vec<f32>,
    next: Vec<f32>,
    /// Per weight and newest 16 - bits bits of the state before, the bits that
    /// state shifts out.
    back: Vec<u8>,
}

impl Search {
    pub fn new(bits: usize) -> Self {
        Self {
            bits,
            codebook: (0..=u16::MAX).map(codebook).collect(),
            costs: vec![0.0; STATES],
            next: vec![0.0; STATES],
            back: vec![0; TILE * (STATES >> bits)],
        }
    }

    pub fn tile(&mut self, targets: &[f32; TILE], states: &mut [u16; TILE]) {
        let mut turned = *targets;
        turned.rotate_left(TILE / 2);
        self.pass(&turned, None, states);
        let seam = states[TILE / 2 - 1] & self.kept();
        self.pass(targets, Some(seam), states);
    }

    /// The bits of a state that the next one keeps.
    fn kept(&self) -> u16 {
        u16::MAX >> self.bits
    }

    /// The best path, whose ends share the bits `seam` if there is one. Of
    /// equal costs the lowest state wins.
    fn pass(&mut self, targets: &[f32; TILE], seam: Option<u16>, states: &mut [u16; TILE]) {
        let (bits, kept) = (self.bits, self.kept());
        let groups = STATES >> bits;
        for ((s, cost), value) in (0..=u16::MAX).zip(&mut self.costs).zip(&self.codebook) {
            let open = seam.is_none_or(|seam| s >> bits == seam);
            *cost = if open { (targets[0] - value) * (targets[0] - value) } else { CLOSED };
        }
        for (target, back) in targets.iter().zip(self.back.chunks_exact_mut(groups)).skip(1) {
            let mut least = [0.0; LANES];
            for (g, back) in back.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
                cheapest(&self.costs, groups, g * LANES, &mut least, back);
                let from = (g * LANES) << bits;
                let to = self.next[from..][..LANES << bits].chunks_exact_mut(1 << bits);
                let values = self.codebook[from..][..LANES << bits].chunks_exact(1 << bits);
                for ((least, to), values) in least.iter().zip(to).zip(values) {
                    for (to, value) in to.iter_mut().zip(values) {
                        *to = least + (target - value) * (target - value);
                    }
                }
            }
            std::mem::swap(&mut self.costs, &mut self.next);
        }
        let mut last = (CLOSED, 0);
        for (s, &cost) in (0..=u16::MAX).zip(&self.costs) {
            if cost < last.0 && seam.is_none_or(|seam| s & kept == seam) {
                last = (cost, s);
            }
        }
        let mut state = last.1;
        for i in (0..TILE).rev() {
            states[i] = state;
            let group = state >> bits;
            let oldest = u16::from(self.back[i * groups + usize::from(group)]);
            state = oldest << (16 - bits) | group;
        }
    }
}

/// For the `LANES` groups of states from `first` on, which share their newest
/// bits, the least cost and the oldest bits of the state that has it.
#[inline]
fn cheapest(
    costs: &[f32],
    groups: usize,
    first: usize,
    least: &mut [f32; LANES],
    oldest: &mut [u8; LANES],
) {
    *least = [f32::INFINITY; LANES];
    let mut from = [0u32; LANES];
    for (h, costs) in costs.chunks_exact(groups).enumerate() {
        let costs: &[f32; LANES] = costs[first..].first_chunk().expect("groups fill whole lanes");
        for i in 0..LANES {
            let lower = costs[i] < least[i];
            least[i] = if lower { costs[i] } else { least[i] };
            from[i] = if lower { h as u32 } else { from[i] };
        }
    }
    *oldest = from.map(|h| h as u8);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_path_its_targets_come_from() {
        for bits in 3..=5 {
            let mut tile = vec![0u8; 32 * bits];
            for (i, byte) in tile.iter_mut().enumerate() {
                *byte = (i * i * 37 + i * 91 + 5) as u8;
            }
            let mut path = [0; TILE];
            super::super::states(&tile, bits, &mut path);
            let mut found = [0; TILE];
            Search::new(bits).tile(&path.map(codebook), &mut found);
            assert_eq!(found, path, "bits {bits}");
        }
    }
}
