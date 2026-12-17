//! Dense symmetric solves shared by the natural gradient and the second-order optimizers
//! (`docs/variational-extensions.md` D3, `docs/natural-gradient-newton.md` D3 and D4).
//!
//! Sequential loops in a fixed order, so the same input gives the same bits on every
//! machine and thread count.

/// The Cholesky factor `L` (row-major, lower triangle) of the symmetric row-major
/// `n × n` matrix `a`, with `a = L Lᵀ`. Only the lower triangle of `a` is read.
///
/// Fails with the index of the first pivot that is NaN or at or below `1e-12` times the
/// largest absolute diagonal entry of `a`.
pub(crate) fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>, usize> {
    let scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    let floor = 1e-12 * scale;
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum.is_nan() || sum <= floor {
                    return Err(i);
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solves `L Lᵀ x = b` for the factor `l` of [`cholesky`], by forward then back
/// substitution.
pub(crate) fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in i + 1..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_positive_definite_system() {
        // A = [[4, 2, 0], [2, 3, 1], [0, 1, 2]], x = [1, -1, 2] → b = A x = [2, 1, 3].
        let a = [4.0, 2.0, 0.0, 2.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let l = cholesky(&a, 3).unwrap();
        let x = cholesky_solve(&l, &[2.0, 1.0, 3.0], 3);
        for (got, want) in x.iter().zip([1.0, -1.0, 2.0]) {
            assert!((got - want).abs() < 1e-12, "{x:?}");
        }
    }

    #[test]
    fn reports_the_first_failing_pivot() {
        // Rank 1 in its leading 2 × 2 block: the second pivot is 0.
        let a = [1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(cholesky(&a, 3), Err(1));
        // Indefinite: the first pivot is negative.
        assert_eq!(cholesky(&[-1.0, 0.0, 0.0, 1.0], 2), Err(0));
        // NaN on the diagonal.
        assert_eq!(cholesky(&[f64::NAN], 1), Err(0));
    }
}
