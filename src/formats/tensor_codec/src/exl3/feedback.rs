use crate::Error;
use crate::hadamard::{BLOCK, along_rows};
use crate::parallel::for_each;
use crate::zeros;

use super::SIDE;

/// Columns factored together. The sums run in the order of the columns
/// whatever their number, so the result does not depend on it.
const PANEL: usize = 32;

/// How the errors of a block of `SIDE` columns move into the columns after it:
/// a `cols` x `cols` matrix N, zero but for the blocks above the diagonal,
/// with H = (I + N) D (I + N)^T. H is the second `moments` of the inputs with
/// the `signs` and the rotation applied and `damp` times its mean diagonal
/// added to the diagonal, D is block diagonal.
pub fn feedback(
    moments: &[f32],
    signs: &[f32],
    damp: f32,
    threads: usize,
) -> Result<Vec<f32>, Error> {
    let cols = signs.len();
    let mut h = zeros::<f64>(cols * cols)?;
    let rows = h.chunks_exact_mut(cols).enumerate();
    for_each(
        threads,
        rows,
        || (),
        |(), (r, row)| {
            for (c, value) in row.iter_mut().enumerate() {
                let sum = f64::from(moments[r * cols + c]) + f64::from(moments[c * cols + r]);
                *value = 0.5 * sum * (f64::from(signs[r]) * f64::from(signs[c]));
            }
        },
    );
    for _ in 0..2 {
        for_each(
            threads,
            h.chunks_exact_mut(cols),
            || vec![0.0f32; cols],
            |single, row| {
                for (single, value) in single.iter_mut().zip(&*row) {
                    *single = *value as f32;
                }
                along_rows(single);
                for (value, single) in row.iter_mut().zip(&*single) {
                    *value = f64::from(*single) / (BLOCK as f64).sqrt();
                }
            },
        );
        // The second pass transforms the other side.
        transpose(&mut h, cols);
    }
    let diagonal = || (0..cols).map(|i| i * (cols + 1));
    let mean = diagonal().map(|i| h[i]).sum::<f64>() / cols as f64;
    for i in diagonal() {
        h[i] += f64::from(damp) * if mean > 0.0 { mean } else { 1.0 };
    }
    // The Cholesky factor of the matrix in reversed order, made unit in its
    // diagonal blocks, is N in reversed order.
    h.reverse();
    cholesky(&mut h, cols, threads)?;
    let mut out = zeros::<f32>(cols * cols)?;
    let factor = &h;
    let rows = out.chunks_exact_mut(cols).rev().enumerate();
    for_each(
        threads,
        rows,
        || (),
        |(), (r, out)| {
            for start in (0..r / SIDE * SIDE).step_by(SIDE) {
                // x * (diagonal block) = (this row's entries of the block).
                let mut x: [f64; SIDE] =
                    *factor[r * cols + start..].first_chunk().expect("a block");
                for q in (0..SIDE).rev() {
                    for later in q + 1..SIDE {
                        x[q] -= x[later] * factor[(start + later) * cols + start + q];
                    }
                    x[q] /= factor[(start + q) * (cols + 1)];
                    out[cols - 1 - (start + q)] = x[q] as f32;
                }
            }
        },
    );
    Ok(out)
}

fn transpose(values: &mut [f64], side: usize) {
    // In tiles, so that both ends of a swap stay in the cache.
    for top in (0..side).step_by(SIDE) {
        for left in (top..side).step_by(SIDE) {
            for r in top..top + SIDE {
                for c in left.max(r + 1)..left + SIDE {
                    values.swap(r * side + c, c * side + r);
                }
            }
        }
    }
}

/// Replaces the lower triangle of `a` with its Cholesky factor.
fn cholesky(a: &mut [f64], side: usize, threads: usize) -> Result<(), Error> {
    for start in (0..side).step_by(PANEL) {
        let (done, below) = a.split_at_mut((start + PANEL) * side);
        let panel = &mut done[start * side..];
        for j in 0..PANEL {
            let (above, row) = panel.split_at_mut(j * side);
            let row = &mut row[start..][..PANEL];
            for i in 0..j {
                let other = &above[i * side + start..][..PANEL];
                row[i] = (0..i).fold(row[i], |v, p| v - row[p] * other[p]) / other[i];
            }
            let square = (0..j).fold(row[j], |v, p| v - row[p] * row[p]);
            if !(square > 0.0 && square.is_finite()) {
                return Err(Error::Values);
            }
            row[j] = square.sqrt();
        }
        // The rows below, first in the panel's columns.
        let panel = &*panel;
        for_each(
            threads,
            below.chunks_exact_mut(side),
            || (),
            |(), row| {
                let row = &mut row[start..][..PANEL];
                for j in 0..PANEL {
                    let other = &panel[j * side + start..][..PANEL];
                    row[j] = (0..j).fold(row[j], |v, p| v - row[p] * other[p]) / other[j];
                }
            },
        );
        // Then the rest of each, for which the panel's columns lie as rows.
        let rest = side - start - PANEL;
        let mut columns = zeros::<f64>(PANEL * rest)?;
        for (r, row) in below.chunks_exact(side).enumerate() {
            for p in 0..PANEL {
                columns[p * rest + r] = row[start + p];
            }
        }
        let rows = below.chunks_exact_mut(side).enumerate();
        for_each(
            threads,
            rows,
            || (),
            |(), (r, row)| {
                let (factors, row) = row[start..].split_at_mut(PANEL);
                let row = &mut row[..=r];
                for (f, columns) in
                    factors.as_chunks::<4>().0.iter().zip(columns.chunks_exact(4 * rest))
                {
                    let column = |i: usize| columns[i * rest..][..row.len()].iter();
                    let columns = column(0).zip(column(1)).zip(column(2)).zip(column(3));
                    for (value, (((a, b), c), d)) in row.iter_mut().zip(columns) {
                        *value = *value - f[0] * a - f[1] * b - f[2] * c - f[3] * d;
                    }
                }
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_factors_multiply_to_the_matrix() {
        let side = 3 * PANEL;
        let entry = |r: usize, c: usize| {
            let near = 1.0 / (1.0 + (r as f64 - c as f64).abs());
            if r == c { 2.0 + r as f64 / 50.0 } else { near }
        };
        let mut a: Vec<f64> = (0..side * side).map(|i| entry(i / side, i % side)).collect();
        cholesky(&mut a, side, 2).unwrap();
        for r in 0..side {
            for c in 0..=r {
                let sum: f64 = (0..=c).map(|p| a[r * side + p] * a[c * side + p]).sum();
                assert!((sum - entry(r, c)).abs() < 1e-12, "{r} {c}");
            }
        }
        let mut indefinite = vec![1.0; side * side];
        assert_eq!(cholesky(&mut indefinite, side, 1), Err(Error::Values));
    }

    #[test]
    fn transposes() {
        let mut values: Vec<f64> = (0..48 * 48).map(f64::from).collect();
        transpose(&mut values, 48);
        assert!(values.iter().enumerate().all(|(i, &v)| v == (i % 48 * 48 + i / 48) as f64));
    }
}
