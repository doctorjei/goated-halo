/// How the bytes of a format follow from the length of a row: every
/// `block_weights` take `block_bytes`, and the end of a row may be
/// `tail_weights` that take `tail_bytes` (zero: it may not). The bytes of a
/// matrix need not lie row by row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub block_weights: usize,
    pub block_bytes: usize,
    pub tail_weights: usize,
    pub tail_bytes: usize,
    /// Weights per transform of the rotation, on both sides.
    pub rotation_block: usize,
}

impl Layout {
    /// The bytes for a row of `cols` weights, whole blocks and at most a tail.
    pub(crate) fn row_bytes(self, cols: usize) -> usize {
        let tail = if cols.is_multiple_of(self.block_weights) { 0 } else { self.tail_bytes };
        cols / self.block_weights * self.block_bytes + tail
    }
}
