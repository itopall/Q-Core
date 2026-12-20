//! Dense symmetric solves and products shared by the natural gradient and the
//! second-order optimizers (`docs/variational-extensions.md` D3,
//! `docs/natural-gradient-newton.md` D3 and D4, `docs/newton-cg-lbfgsb.md` D2), and the
//! symmetric eigensolver of QN-SPSA (`docs/shot-aware-optimization.md` D5).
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

/// The product `A v` of the symmetric row-major `n × n` matrix `a` with `v`, reading
/// only the lower triangle of `a` (entry `(i, j)` comes from `a[max(i, j)·n + min(i, j)]`)
/// and summing each row in index order (`docs/newton-cg-lbfgsb.md` D2). For a symmetric
/// `a` this is the ordinary matrix–vector product.
///
/// The Newton-CG methods (M25) use the Hessian only through this product.
pub(crate) fn symmetric_mul_vec(a: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let mut sum = 0.0;
            for (j, vj) in v.iter().enumerate().take(n) {
                let entry = if j <= i { a[i * n + j] } else { a[j * n + i] };
                sum += entry * vj;
            }
            sum
        })
        .collect()
}

/// Sweeps after which [`symmetric_eigen`] stops even if the off-diagonal part has not
/// reached its tolerance. Cyclic Jacobi converges quadratically, so a well-scaled
/// matrix needs well under ten.
const JACOBI_MAX_SWEEPS: usize = 64;

/// The eigen-decomposition `A = V Λ Vᵀ` of the symmetric row-major `n × n` matrix `a`
/// by the cyclic Jacobi method (Golub and Van Loan, *Matrix Computations*, 4th ed.,
/// §8.5.3). Returns the eigenvalues `λ` (in the order of the final diagonal, not sorted)
/// and the orthogonal `V` (row-major, eigenvector `j` in column `j`).
///
/// Each sweep visits the pairs `(p, q)`, `p < q`, row by row, and zeroes `a[p][q]` with
/// one rotation unless it is already zero; the sweeps stop once the off-diagonal
/// Frobenius norm is at most `f64::EPSILON` times the matrix's, or after
/// [`JACOBI_MAX_SWEEPS`]. Sequential `f64` arithmetic in that fixed order, so the same
/// input gives the same bits on every machine and thread count (D7). The input is
/// symmetrised as `(a[i][j] + a[j][i]) / 2` first.
pub(crate) fn symmetric_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = m.iter().map(|x| x * x).sum();
    let floor = f64::EPSILON * f64::EPSILON * total;
    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += 2.0 * m[p * n + q] * m[p * n + q];
            }
        }
        if off <= floor {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                // Golub and Van Loan's sym.schur2: cos and sin of the rotation that
                // zeroes entry (p, q) of Jᵀ A J.
                let tau = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = if tau.abs() > 1e150 {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                // A ← A J (columns p and q), then A ← Jᵀ A (rows p and q), V ← V J.
                for k in 0..n {
                    let akp = m[k * n + p];
                    let akq = m[k * n + q];
                    m[k * n + p] = c * akp - s * akq;
                    m[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = m[p * n + k];
                    let aqk = m[q * n + k];
                    m[p * n + k] = c * apk - s * aqk;
                    m[q * n + k] = s * apk + c * aqk;
                }
                m[p * n + q] = 0.0;
                m[q * n + p] = 0.0;
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let values = (0..n).map(|i| m[i * n + i]).collect();
    (values, v)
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

    #[test]
    fn symmetric_product_reads_the_lower_triangle() {
        // The lower triangle is the symmetric matrix [[2, -1, 0.5], [-1, 3, 4], [0.5, 4, -6]];
        // the upper triangle holds unrelated entries that must not be read.
        let a = [
            2.0, 100.0, 200.0, //
            -1.0, 3.0, 300.0, //
            0.5, 4.0, -6.0,
        ];
        let v = [1.0, -2.0, 0.25];
        let want = [
            2.0 * 1.0 + -1.0 * -2.0 + 0.5 * 0.25,
            -1.0 + 3.0 * -2.0 + 4.0 * 0.25,
            0.5 * 1.0 + 4.0 * -2.0 + -6.0 * 0.25,
        ];
        assert_eq!(symmetric_mul_vec(&a, &v, 3), want);
        assert_eq!(symmetric_mul_vec(&[], &[], 0), Vec::<f64>::new());
    }

    /// `n × n` symmetric matrices with entries in `[-scale, scale)` from `SeededRng`.
    fn random_symmetric(rng: &mut qcore_sim::SeededRng, n: usize, scale: f64) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                let x = scale * (2.0 * u - 1.0);
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        a
    }

    fn check_decomposition(a: &[f64], n: usize, tolerance: f64) {
        let (values, v) = symmetric_eigen(a, n);
        for i in 0..n {
            for j in 0..n {
                // V Λ Vᵀ reconstructs A.
                let rebuilt: f64 = (0..n)
                    .map(|k| v[i * n + k] * values[k] * v[j * n + k])
                    .sum();
                assert!(
                    (rebuilt - a[i * n + j]).abs() < tolerance,
                    "n = {n}, ({i}, {j}): {rebuilt} vs {}",
                    a[i * n + j]
                );
                // Vᵀ V = I.
                let gram: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram - want).abs() < 1e-12,
                    "n = {n}, VᵀV ({i}, {j}) = {gram}"
                );
            }
        }
    }

    #[test]
    fn jacobi_reconstructs_random_symmetric_matrices() {
        let mut rng = qcore_sim::SeededRng::new(436);
        for n in 1..=8 {
            for _ in 0..20 {
                let a = random_symmetric(&mut rng, n, 1.0);
                check_decomposition(&a, n, 1e-12);
            }
        }
        // Wider scales, still within 1e-12 relative to the entries.
        for &scale in &[1e-6, 1e3] {
            let a = random_symmetric(&mut rng, 5, scale);
            check_decomposition(&a, 5, 1e-12 * scale);
        }
    }

    #[test]
    fn jacobi_handles_degenerate_and_known_spectra() {
        // Diagonal: no rotation, V = I.
        let (values, v) = symmetric_eigen(&[3.0, 0.0, 0.0, -2.0], 2);
        assert_eq!(values, vec![3.0, -2.0]);
        assert_eq!(v, vec![1.0, 0.0, 0.0, 1.0]);
        // [[1, 2], [2, 1]] has eigenvalues 3 and -1.
        let (mut values, _) = symmetric_eigen(&[1.0, 2.0, 2.0, 1.0], 2);
        values.sort_by(f64::total_cmp);
        assert!((values[0] + 1.0).abs() < 1e-14 && (values[1] - 3.0).abs() < 1e-14);
        // A repeated eigenvalue and a zero matrix.
        check_decomposition(&[2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0], 3, 1e-14);
        check_decomposition(&[0.0; 9], 3, 0.0 + f64::MIN_POSITIVE);
        assert_eq!(symmetric_eigen(&[], 0), (Vec::new(), Vec::new()));
    }

    #[test]
    fn jacobi_is_deterministic() {
        let mut rng = qcore_sim::SeededRng::new(7);
        let a = random_symmetric(&mut rng, 6, 1.0);
        let bits = |(l, v): (Vec<f64>, Vec<f64>)| {
            l.iter().chain(&v).map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(bits(symmetric_eigen(&a, 6)), bits(symmetric_eigen(&a, 6)));
    }
}
