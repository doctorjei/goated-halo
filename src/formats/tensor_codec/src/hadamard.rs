//! The Walsh-Hadamard transform in Sylvester order, not normalized.

/// Weights of a transform.
pub const BLOCK: usize = 128;

fn butterflies(low: &mut [f32], high: &mut [f32]) {
    for (a, b) in low.iter_mut().zip(high) {
        (*a, *b) = (*a + *b, *a - *b);
    }
}

/// Transforms every `BLOCK` values of `values`.
pub fn along_rows(values: &mut [f32]) {
    for block in values.as_chunks_mut::<BLOCK>().0 {
        // Short runs at a constant length vectorize.
        for run in block.as_chunks_mut::<8>().0 {
            let [a, b, c, d, e, f, g, h] = *run;
            let [a, b, c, d, e, f, g, h] = [a + b, a - b, c + d, c - d, e + f, e - f, g + h, g - h];
            let [a, b, c, d, e, f, g, h] = [a + c, b + d, a - c, b - d, e + g, f + h, e - g, f - h];
            *run = [a + e, b + f, c + g, d + h, a - e, b - f, c - g, d - h];
        }
        let mut step = 8;
        while step < BLOCK {
            for pair in block.chunks_exact_mut(2 * step) {
                let (low, high) = pair.split_at_mut(step);
                butterflies(low, high);
            }
            step *= 2;
        }
    }
}

/// Transforms every column of every `BLOCK` rows of `cols` values.
pub fn along_columns(values: &mut [f32], cols: usize) {
    for band in values.chunks_exact_mut(BLOCK * cols) {
        let mut step = 1;
        while step < BLOCK {
            for pair in band.chunks_exact_mut(2 * step * cols) {
                let (low, high) = pair.split_at_mut(step * cols);
                butterflies(low, high);
            }
            step *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walsh(i: usize, j: usize) -> f32 {
        if (i & j).count_ones().is_multiple_of(2) { 1.0 } else { -1.0 }
    }

    #[test]
    fn unit_vectors_become_walsh_functions() {
        const COLS: usize = 2 * BLOCK;
        for at in [0, 1, 6, 77, 127] {
            let mut row = vec![0.0; COLS];
            row[BLOCK + at] = 1.0;
            along_rows(&mut row);
            assert!(row[..BLOCK].iter().all(|&v| v == 0.0));
            assert!((0..BLOCK).all(|i| row[BLOCK + i] == walsh(at, i)));

            let mut columns = vec![0.0; 2 * BLOCK * 3];
            columns[(BLOCK + at) * 3 + 1] = 1.0;
            along_columns(&mut columns, 3);
            for (i, &v) in columns.iter().enumerate() {
                let inside = i >= BLOCK * 3 && i % 3 == 1;
                assert_eq!(v, if inside { walsh(at, i / 3 - BLOCK) } else { 0.0 });
            }
        }
    }
}
