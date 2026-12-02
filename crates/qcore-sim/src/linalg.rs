//! Small dense complex linear algebra for the MPS backend: Householder QR and a
//! one-sided Jacobi SVD.
//!
//! Both are written here rather than taken from a crate so that results stay
//! identical on every CPU and thread count (see `docs/benchmarks/mps-backend-model.md`):
//! the loops are sequential, use plain `Complex64` arithmetic (Rust never contracts
//! `a * b + c` into a fused multiply-add on its own) and visit elements in a fixed order.
//!
//! Matrices are row-major `&[Complex64]` slices with explicit dimensions.

use num_complex::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Sweeps after which the Jacobi SVD stops even if some column pair is still above the
/// tolerance. Measured convergence takes 8–14 sweeps for matrices up to 128×128; the
/// cap only bounds the run time if rounding ever stalls a rotation.
const MAX_SWEEPS: usize = 60;

/// `A = Q R` for an `m × n` matrix, with `k = min(m, n)`: `Q` is `m × k` with
/// orthonormal columns, `R` is `k × n` upper triangular. Rank-deficient input is fine:
/// `Q` stays orthonormal and `R` gets zero rows.
pub(crate) struct Qr {
    pub q: Vec<Complex64>,
    pub r: Vec<Complex64>,
    pub k: usize,
}

/// Householder QR of the row-major `m × n` matrix `a`.
pub(crate) fn qr(a: &[Complex64], m: usize, n: usize) -> Qr {
    debug_assert_eq!(a.len(), m * n);
    let k = m.min(n);
    let mut w = a.to_vec();
    // Reflector j acts on rows j..m and is stored as a unit vector (or none for H = I).
    let mut reflectors: Vec<Option<Vec<Complex64>>> = Vec::with_capacity(k);
    for j in 0..k {
        let norm = (j..m).map(|i| w[i * n + j].norm_sqr()).sum::<f64>().sqrt();
        if norm == 0.0 {
            reflectors.push(None);
            continue;
        }
        let x0 = w[j * n + j];
        // alpha = -e^{i arg x0} ‖x‖ avoids cancellation in v0 = x0 - alpha.
        let phase = if x0.norm() == 0.0 {
            Complex64::new(1.0, 0.0)
        } else {
            x0 / x0.norm()
        };
        let alpha = -phase * norm;
        let mut v: Vec<Complex64> = (j..m).map(|i| w[i * n + j]).collect();
        v[0] -= alpha;
        let vnorm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if vnorm == 0.0 {
            reflectors.push(None);
            continue;
        }
        for z in &mut v {
            *z /= vnorm;
        }
        // Apply H = I - 2 v v† to the trailing columns j..n.
        for c in j..n {
            let dot: Complex64 = (j..m).map(|i| v[i - j].conj() * w[i * n + c]).sum();
            let scale = dot * 2.0;
            for i in j..m {
                w[i * n + c] -= v[i - j] * scale;
            }
        }
        reflectors.push(Some(v));
    }
    let mut r = vec![ZERO; k * n];
    for i in 0..k {
        for c in i..n {
            r[i * n + c] = w[i * n + c];
        }
    }
    // Q = H_0 H_1 … H_{k-1} applied to the first k columns of the identity.
    let mut q = vec![ZERO; m * k];
    for i in 0..k {
        q[i * k + i] = Complex64::new(1.0, 0.0);
    }
    for (j, v) in reflectors.iter().enumerate().rev() {
        let Some(v) = v else { continue };
        for c in 0..k {
            let dot: Complex64 = (j..m).map(|i| v[i - j].conj() * q[i * k + c]).sum();
            let scale = dot * 2.0;
            for i in j..m {
                q[i * k + c] -= v[i - j] * scale;
            }
        }
    }
    Qr { q, r, k }
}

/// `A = U diag(s) V†` for an `m × n` matrix, with `k = min(m, n)`: `u` is `m × k` with
/// orthonormal columns (for nonzero `s`), `s` descending, `vh` is `k × n`.
pub(crate) struct Svd {
    pub u: Vec<Complex64>,
    pub s: Vec<f64>,
    pub vh: Vec<Complex64>,
    pub k: usize,
}

/// One-sided (Hestenes) Jacobi SVD of the row-major `m × n` matrix `a`.
///
/// For `m ≥ n` the columns of `A` are rotated in pairs until all are orthogonal to
/// `m · ε` relative; their norms are the singular values, the normalised columns `U`,
/// and the accumulated rotations `V`. Wide matrices are handled through `A†`. Jacobi
/// gets small singular values to high relative accuracy, which the truncation rule
/// reads. A column whose norm is exactly zero gets a zero `U` column; callers drop
/// those values.
pub(crate) fn svd(a: &[Complex64], m: usize, n: usize) -> Svd {
    debug_assert_eq!(a.len(), m * n);
    if m < n {
        // A† = V S U†, so the SVD of A† gives A's factors with roles swapped.
        let at = adjoint(a, m, n);
        let t = svd(&at, n, m);
        return Svd {
            u: adjoint(&t.vh, t.k, m),
            s: t.s,
            vh: adjoint(&t.u, n, t.k),
            k: t.k,
        };
    }
    // Work column-major: column c of A is cols[c * m .. (c + 1) * m].
    let mut cols = vec![ZERO; m * n];
    for i in 0..m {
        for c in 0..n {
            cols[c * m + i] = a[i * n + c];
        }
    }
    // V column-major as well (n × n), starting at the identity.
    let mut v = vec![ZERO; n * n];
    for c in 0..n {
        v[c * n + c] = Complex64::new(1.0, 0.0);
    }
    let tol = (m as f64) * f64::EPSILON;
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        for i in 0..n.saturating_sub(1) {
            for j in i + 1..n {
                let (ci, cj) = (&cols[i * m..(i + 1) * m], &cols[j * m..(j + 1) * m]);
                let alpha: f64 = ci.iter().map(|z| z.norm_sqr()).sum();
                let beta: f64 = cj.iter().map(|z| z.norm_sqr()).sum();
                let gamma: Complex64 = ci.iter().zip(cj).map(|(x, y)| x.conj() * y).sum();
                let g = gamma.norm();
                if g == 0.0 || g <= tol * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let phase = gamma / g;
                let zeta = (beta - alpha) / (2.0 * g);
                let t = if zeta == 0.0 {
                    1.0
                } else {
                    zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                rotate(&mut cols, m, i, j, c, s, phase);
                rotate(&mut v, n, i, j, c, s, phase);
            }
        }
        if !rotated {
            break;
        }
    }
    let norms: Vec<f64> = (0..n)
        .map(|c| {
            cols[c * m..(c + 1) * m]
                .iter()
                .map(|z| z.norm_sqr())
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    // Stable sort, descending, so ties keep column order and results are reproducible.
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let k = n;
    let mut u = vec![ZERO; m * k];
    let mut vh = vec![ZERO; k * n];
    let mut s = Vec::with_capacity(k);
    for (dst, &src) in order.iter().enumerate() {
        let sigma = norms[src];
        s.push(sigma);
        if sigma > 0.0 {
            for i in 0..m {
                u[i * k + dst] = cols[src * m + i] / sigma;
            }
        }
        // Row dst of V† is the conjugate of column src of V.
        for c in 0..n {
            vh[dst * n + c] = v[src * n + c].conj();
        }
    }
    Svd { u, s, vh, k }
}

/// Rotates columns `i` and `j` (length `len`, column-major in `w`):
/// `w_i ← c w_i − s φ̄ w_j`, `w_j ← s φ w_i + c w_j`, a unitary that zeroes `w_i† w_j`.
fn rotate(w: &mut [Complex64], len: usize, i: usize, j: usize, c: f64, s: f64, phase: Complex64) {
    let (lo, hi) = w.split_at_mut(j * len);
    let wi = &mut lo[i * len..(i + 1) * len];
    let wj = &mut hi[..len];
    let a = phase.conj() * s;
    let b = phase * s;
    for (x, y) in wi.iter_mut().zip(wj.iter_mut()) {
        let (xi, yj) = (*x, *y);
        *x = xi * c - a * yj;
        *y = b * xi + yj * c;
    }
}

/// The conjugate transpose of the row-major `m × n` matrix `a` (an `n × m` matrix).
pub(crate) fn adjoint(a: &[Complex64], m: usize, n: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; m * n];
    for i in 0..m {
        for c in 0..n {
            out[c * m + i] = a[i * n + c].conj();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{RandomSource, SeededRng};

    fn random(m: usize, n: usize, rng: &mut SeededRng) -> Vec<Complex64> {
        (0..m * n)
            .map(|_| Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect()
    }

    fn matmul(a: &[Complex64], b: &[Complex64], m: usize, k: usize, n: usize) -> Vec<Complex64> {
        let mut out = vec![ZERO; m * n];
        for i in 0..m {
            for l in 0..k {
                for c in 0..n {
                    out[i * n + c] += a[i * k + l] * b[l * n + c];
                }
            }
        }
        out
    }

    fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm())
            .fold(0.0, f64::max)
    }

    /// `‖X† X − I‖_max` for the `m × k` matrix `x`.
    fn orthonormality_error(x: &[Complex64], m: usize, k: usize) -> f64 {
        let gram = matmul(&adjoint(x, m, k), x, k, m, k);
        let mut worst: f64 = 0.0;
        for i in 0..k {
            for c in 0..k {
                let want = if i == c { 1.0 } else { 0.0 };
                worst = worst.max((gram[i * k + c] - want).norm());
            }
        }
        worst
    }

    const SHAPES: [(usize, usize); 7] = [(1, 1), (2, 2), (4, 2), (2, 4), (8, 8), (16, 6), (6, 16)];

    #[test]
    fn qr_reconstructs_with_orthonormal_q_and_triangular_r() {
        let mut rng = SeededRng::new(1);
        for (m, n) in SHAPES {
            let a = random(m, n, &mut rng);
            let f = qr(&a, m, n);
            assert!(
                max_diff(&matmul(&f.q, &f.r, m, f.k, n), &a) < 1e-13,
                "{m}x{n}"
            );
            assert!(orthonormality_error(&f.q, m, f.k) < 1e-13, "{m}x{n}");
            for i in 0..f.k {
                for c in 0..i.min(n) {
                    assert_eq!(f.r[i * n + c], ZERO, "R not triangular at {m}x{n}");
                }
            }
        }
    }

    #[test]
    fn qr_keeps_q_orthonormal_for_rank_deficient_input() {
        // Two identical columns and a zero column.
        let mut rng = SeededRng::new(2);
        let col = random(4, 1, &mut rng);
        let mut a = vec![ZERO; 4 * 3];
        for i in 0..4 {
            a[i * 3] = col[i];
            a[i * 3 + 1] = col[i];
        }
        let f = qr(&a, 4, 3);
        assert!(max_diff(&matmul(&f.q, &f.r, 4, 3, 3), &a) < 1e-13);
        assert!(orthonormality_error(&f.q, 4, 3) < 1e-13);
    }

    #[test]
    fn svd_reconstructs_with_descending_values_and_orthonormal_factors() {
        let mut rng = SeededRng::new(3);
        for (m, n) in SHAPES {
            let a = random(m, n, &mut rng);
            let f = svd(&a, m, n);
            let mut us = f.u.clone();
            for i in 0..m {
                for c in 0..f.k {
                    us[i * f.k + c] *= f.s[c];
                }
            }
            assert!(
                max_diff(&matmul(&us, &f.vh, m, f.k, n), &a) < 1e-13,
                "{m}x{n}"
            );
            assert!(orthonormality_error(&f.u, m, f.k) < 1e-13, "{m}x{n}");
            let v = adjoint(&f.vh, f.k, n);
            assert!(orthonormality_error(&v, n, f.k) < 1e-13, "{m}x{n}");
            assert!(f.s.windows(2).all(|w| w[0] >= w[1]), "{m}x{n} not sorted");
        }
    }

    #[test]
    fn svd_finds_known_singular_values() {
        // diag(3, 2e-9, 1) with a unitary mixing of rows: values 3, 1, 2e-9.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let i = Complex64::new(0.0, 1.0);
        let u = [
            h.into(),
            (h * i),
            ZERO,
            (h * i),
            h.into(),
            ZERO,
            ZERO,
            ZERO,
            1.0.into(),
        ];
        let d = [
            Complex64::new(3.0, 0.0),
            ZERO,
            ZERO,
            ZERO,
            Complex64::new(2e-9, 0.0),
            ZERO,
            ZERO,
            ZERO,
            Complex64::new(1.0, 0.0),
        ];
        let a = matmul(&u, &d, 3, 3, 3);
        let f = svd(&a, 3, 3);
        let want = [3.0, 1.0, 2e-9];
        for (got, want) in f.s.iter().zip(want) {
            assert!(
                (got - want).abs() <= 1e-15 * 3.0 + 1e-12 * want,
                "{got} vs {want}"
            );
        }
        // Small values to high relative accuracy.
        assert!((f.s[2] - 2e-9).abs() < 1e-20);
    }

    #[test]
    fn svd_of_zero_and_rank_one_matrices() {
        let f = svd(&[ZERO; 6], 3, 2);
        assert_eq!(f.s, vec![0.0, 0.0]);
        let mut rng = SeededRng::new(4);
        let x = random(4, 1, &mut rng);
        let y = random(1, 3, &mut rng);
        let a = matmul(&x, &y, 4, 1, 3);
        let f = svd(&a, 4, 3);
        let norm = |v: &[Complex64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!((f.s[0] - norm(&x) * norm(&y)).abs() < 1e-14);
        assert!(f.s[1] < 1e-15 && f.s[2] < 1e-15);
    }

    #[test]
    fn svd_is_bitwise_reproducible() {
        let mut rng = SeededRng::new(5);
        let a = random(12, 9, &mut rng);
        let (f, g) = (svd(&a, 12, 9), svd(&a, 12, 9));
        assert_eq!(f.s, g.s);
        assert_eq!(f.u, g.u);
        assert_eq!(f.vh, g.vh);
    }
}
