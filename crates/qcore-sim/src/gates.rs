//! 2x2 matrices of the single-qubit gates in `qcore_ir::Gate`.

use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Angle, Gate};
use std::f64::consts::FRAC_1_SQRT_2;
use std::f64::consts::FRAC_PI_4;

/// Row-major 2x2 complex matrix.
pub type Mat2 = [[Complex64; 2]; 2];

/// Row-major 4x4 complex matrix.
pub type Mat4 = [[Complex64; 4]; 4];

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const I: Complex64 = Complex64::new(0.0, 1.0);

fn diag(a: Complex64, b: Complex64) -> Mat2 {
    [[a, ZERO], [ZERO, b]]
}

fn value(angle: Angle) -> Result<f64, SimError> {
    angle
        .value()
        .ok_or(SimError::UnboundParameters { count: 1 })
}

/// Matrix of `gate`, in Qiskit conventions. Fails if its angle is still a parameter.
pub fn matrix(gate: Gate) -> Result<Mat2, SimError> {
    Ok(match gate {
        Gate::I => diag(ONE, ONE),
        Gate::X => [[ZERO, ONE], [ONE, ZERO]],
        Gate::Y => [[ZERO, -I], [I, ZERO]],
        Gate::Z => diag(ONE, -ONE),
        Gate::H => {
            let h = Complex64::new(FRAC_1_SQRT_2, 0.0);
            [[h, h], [h, -h]]
        }
        Gate::S => diag(ONE, I),
        Gate::Sdg => diag(ONE, -I),
        Gate::T => diag(ONE, Complex64::from_polar(1.0, FRAC_PI_4)),
        Gate::Tdg => diag(ONE, Complex64::from_polar(1.0, -FRAC_PI_4)),
        Gate::Rx(theta) => {
            let half = value(theta)? / 2.0;
            let c = Complex64::new(half.cos(), 0.0);
            let s = Complex64::new(0.0, -half.sin());
            [[c, s], [s, c]]
        }
        Gate::Ry(theta) => {
            let half = value(theta)? / 2.0;
            let c = Complex64::new(half.cos(), 0.0);
            let s = Complex64::new(half.sin(), 0.0);
            [[c, -s], [s, c]]
        }
        Gate::Rz(theta) => {
            let half = value(theta)? / 2.0;
            diag(
                Complex64::from_polar(1.0, -half),
                Complex64::from_polar(1.0, half),
            )
        }
        Gate::Phase(lambda) => diag(ONE, Complex64::from_polar(1.0, value(lambda)?)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_gates() -> Vec<Gate> {
        vec![
            Gate::I,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::H,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx(Angle::Value(0.7)),
            Gate::Ry(Angle::Value(-1.3)),
            Gate::Rz(Angle::Value(2.9)),
            Gate::Phase(Angle::Value(0.4)),
        ]
    }

    #[test]
    fn every_gate_is_unitary() {
        for g in all_gates() {
            let m = matrix(g).unwrap();
            for r in 0..2 {
                for c in 0..2 {
                    // (M M†)[r][c] = sum_k M[r][k] * conj(M[c][k])
                    let v: Complex64 = (0..2).map(|k| m[r][k] * m[c][k].conj()).sum();
                    let expected = if r == c { ONE } else { ZERO };
                    assert!((v - expected).norm() < 1e-12, "{g:?} not unitary");
                }
            }
        }
    }

    #[test]
    fn s_squared_is_z_and_t_squared_is_s() {
        let mul = |a: Mat2, b: Mat2| -> Mat2 {
            let mut out = [[ZERO; 2]; 2];
            for r in 0..2 {
                for c in 0..2 {
                    out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c];
                }
            }
            out
        };
        let close =
            |a: Mat2, b: Mat2| (0..4).all(|i| (a[i / 2][i % 2] - b[i / 2][i % 2]).norm() < 1e-12);
        assert!(close(
            mul(matrix(Gate::S).unwrap(), matrix(Gate::S).unwrap()),
            matrix(Gate::Z).unwrap()
        ));
        assert!(close(
            mul(matrix(Gate::T).unwrap(), matrix(Gate::T).unwrap()),
            matrix(Gate::S).unwrap()
        ));
    }
}
