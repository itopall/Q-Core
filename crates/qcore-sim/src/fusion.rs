//! Matrix helpers for two-qubit block fusion.
//!
//! A block acts on qubits `low < high`; its 4×4 matrix uses basis index
//! `bit(low) + 2·bit(high)`, matching `kernels::apply_2q`.

use crate::gates::Mat2;
use crate::kernels::Mat4;
use num_complex::Complex64;
use qcore_ir::Op;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// `a · b` (apply `b` first, then `a`).
pub(crate) fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[ZERO; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c];
        }
    }
    out
}

/// A single-qubit matrix acting on the block's `high` (true) or `low` (false) qubit.
pub(crate) fn expand(g: &Mat2, on_high: bool) -> Mat4 {
    let mut out = [[ZERO; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            let (rl, rh, cl, ch) = (r & 1, r >> 1, c & 1, c >> 1);
            *cell = if on_high {
                if rl == cl {
                    g[rh][ch]
                } else {
                    ZERO
                }
            } else if rh == ch {
                g[rl][cl]
            } else {
                ZERO
            };
        }
    }
    out
}

/// The 4×4 matrix of a numeric two-qubit op on `(low, high)`, or `None` for other ops.
pub(crate) fn two_qubit_matrix(op: &Op, low: usize, high: usize) -> Option<Mat4> {
    // Each basis state maps to one basis state times a phase: a monomial matrix.
    let map: Box<dyn Fn(usize, usize) -> (usize, usize, Complex64)> = match *op {
        Op::Cx { control, target } => {
            let control_is_low = control == low;
            debug_assert!(target == if control_is_low { high } else { low });
            Box::new(move |l, h| {
                let c = if control_is_low { l } else { h };
                match (c, control_is_low) {
                    (0, _) => (l, h, ONE),
                    (_, true) => (l, h ^ 1, ONE),
                    (_, false) => (l ^ 1, h, ONE),
                }
            })
        }
        Op::Cz { .. } => Box::new(|l, h| (l, h, if l & h == 1 { -ONE } else { ONE })),
        Op::Swap { .. } => Box::new(|l, h| (h, l, ONE)),
        Op::Mcp { ref qubits, lambda } if qubits.len() == 2 => {
            let lambda = lambda.value()?;
            // Exact −1 for λ = π, as in the unfused kernel.
            let phase = if lambda == std::f64::consts::PI {
                -ONE
            } else {
                Complex64::from_polar(1.0, lambda)
            };
            Box::new(move |l, h| (l, h, if l & h == 1 { phase } else { ONE }))
        }
        _ => return None,
    };
    let mut m = [[ZERO; 4]; 4];
    for (col, (l, h, phase)) in (0..4).map(|c| (c, map(c & 1, c >> 1))) {
        m[l + 2 * h][col] = phase;
    }
    Some(m)
}

/// True when every off-diagonal entry is exactly zero.
pub(crate) fn is_diagonal(m: &Mat4) -> bool {
    (0..4).all(|r| (0..4).all(|c| r == c || (m[r][c].re == 0.0 && m[r][c].im == 0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates::matrix;
    use qcore_ir::{Angle, Gate};

    fn close(a: &Mat4, b: &Mat4) -> bool {
        (0..16).all(|i| (a[i / 4][i % 4] - b[i / 4][i % 4]).norm() < 1e-14)
    }

    #[test]
    fn cx_matrices_for_both_orientations() {
        // Control low, target high: |l=1,h=0⟩ (index 1) ↔ |l=1,h=1⟩ (index 3).
        let m = two_qubit_matrix(
            &Op::Cx {
                control: 2,
                target: 5,
            },
            2,
            5,
        )
        .unwrap();
        assert_eq!((m[0][0], m[3][1], m[2][2], m[1][3]), (ONE, ONE, ONE, ONE));
        // Control high, target low: index 2 ↔ index 3.
        let m = two_qubit_matrix(
            &Op::Cx {
                control: 5,
                target: 2,
            },
            2,
            5,
        )
        .unwrap();
        assert_eq!((m[0][0], m[1][1], m[3][2], m[2][3]), (ONE, ONE, ONE, ONE));
    }

    #[test]
    fn swap_and_phases() {
        let s = two_qubit_matrix(&Op::Swap { a: 0, b: 1 }, 0, 1).unwrap();
        assert_eq!((s[2][1], s[1][2]), (ONE, ONE));
        let z = two_qubit_matrix(&Op::Cz { a: 1, b: 0 }, 0, 1).unwrap();
        assert!(is_diagonal(&z) && z[3][3] == -ONE);
        let p = Op::Mcp {
            qubits: vec![0, 1],
            lambda: Angle::Value(std::f64::consts::PI),
        };
        assert_eq!(two_qubit_matrix(&p, 0, 1).unwrap()[3][3], -ONE);
        let unbound = Op::Mcp {
            qubits: vec![0, 1],
            lambda: Angle::param(0),
        };
        assert!(two_qubit_matrix(&unbound, 0, 1).is_none());
    }

    #[test]
    fn expand_composes_like_a_tensor_product() {
        // (X on high)·(H on low) = H on low then X on high; columns of a tensor product.
        let x = matrix(Gate::X).unwrap();
        let h = matrix(Gate::H).unwrap();
        let both = mul4(&expand(&x, true), &expand(&h, false));
        let other_order = mul4(&expand(&h, false), &expand(&x, true));
        assert!(
            close(&both, &other_order),
            "gates on different qubits commute"
        );
        let s = std::f64::consts::FRAC_1_SQRT_2;
        // Column 0 (|00⟩) → (|0⟩+|1⟩)/√2 on low, |1⟩ on high: indices 2 and 3.
        assert!((both[2][0].re - s).abs() < 1e-15 && (both[3][0].re - s).abs() < 1e-15);
    }
}
