//! Exact gradients of an expectation value by adjoint differentiation
//! (`docs/variational.md`, D1 and D2; Jones and Gacon 2020, arXiv:2009.02823).
//!
//! Every parametric op is `U(θ) = e^{-iθG}`, so `dU/dθ = −iG U` with `G` = `X/2`,
//! `Y/2`, `Z/2` (`Rx`, `Ry`, `Rz`), `−|1⟩⟨1|` (`Phase`) and minus the projector onto
//! the all-ones state of its qubits (`Mcp`). For `ψ_k = U_k…U_1|0⟩` and
//! `λ_k = U_{k+1}†…U_N† O ψ_N`, `∂⟨O⟩/∂θ_k = 2 Re⟨λ_k| −iG_k |ψ_k⟩`. The backward pass
//! walks `k = N … 1` and keeps `ψ_k`, `λ_k` and one scratch vector.
//!
//! Determinism: the ops are applied one at a time (no fusion, cache blocking or
//! remapping), the kernels are element-wise, and the inner products are sequential sums
//! in index order, so the result does not depend on the thread count.

use super::{i_pow, StateVector};
use crate::gates::{self, Mat2};
use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Angle, Circuit, Gate, Observable, Op, Qubit};
use rayon::prelude::*;

/// The exact expectation value of an observable and its gradient with respect to every
/// circuit parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Gradient {
    /// `⟨O⟩` at the given values. Equal to the expectation of the bound circuit up to
    /// rounding (that path fuses gates; this one does not).
    pub value: f64,
    /// `∂⟨O⟩/∂values[i]` for every `i < num_params`; 0 for a parameter used nowhere.
    pub gradient: Vec<f64>,
}

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

impl StateVector {
    /// [`Gradient`] of `⟨O⟩` on the final state of the parametric `circuit` at `values`
    /// (`values[i]` is parameter `i`), by adjoint differentiation.
    ///
    /// Each occurrence `θ = coeff · values[i]` of a parameter adds
    /// `coeff · ∂⟨O⟩/∂θ` to component `i`. `options` choose threads and SIMD only:
    /// fusion, cache blocking and remapping are not used, and the result is bitwise the
    /// same for every thread count. Memory is three state vectors.
    ///
    /// Fails with [`SimError::NonUnitaryCircuit`] for measurements, resets and control
    /// flow, [`SimError::InvalidParameters`] when `values` has a length other than
    /// `num_params` or a value that is not finite, and
    /// [`SimError::ObservableSizeMismatch`] when the observable's width differs.
    pub fn adjoint_gradient(
        circuit: &Circuit,
        observable: &Observable,
        values: &[f64],
        options: super::SimOptions,
    ) -> Result<Gradient, SimError> {
        if circuit.has_non_unitary() {
            return Err(SimError::NonUnitaryCircuit);
        }
        let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
        if observable.num_qubits() != circuit.num_qubits() {
            return Err(SimError::ObservableSizeMismatch {
                state: circuit.num_qubits(),
                observable: observable.num_qubits(),
            });
        }
        let mut psi = StateVector::zero_with(circuit.num_qubits(), options)?;
        for op in bound.ops() {
            psi.apply_unitary_op(op, false)?;
        }
        let mut lambda = psi.observable_applied(observable)?;
        let value = psi.inner(&lambda).re;
        let mut gradient = vec![0.0; circuit.num_params()];
        let mut scratch = psi.clone();
        // `bind` maps every top-level op to one op in the same place.
        for (op, bound_op) in circuit.ops().iter().zip(bound.ops()).rev() {
            if let Some(Angle::Param { index, coeff }) = op.angle() {
                scratch.amps.copy_from_slice(&psi.amps);
                scratch.apply_minus_i_generator(bound_op);
                gradient[index] += coeff * 2.0 * lambda.inner(&scratch).re;
            }
            psi.apply_unitary_op(bound_op, true)?;
            lambda.apply_unitary_op(bound_op, true)?;
        }
        Ok(Gradient { value, gradient })
    }

    /// Applies one bound unitary op (or its inverse) straight to the amplitudes, with no
    /// fusion or queuing. `Barrier` and `Delay` are the identity.
    pub(super) fn apply_unitary_op(&mut self, op: &Op, inverse: bool) -> Result<(), SimError> {
        match *op {
            Op::Gate { gate, target } => {
                let m = gates::matrix(gate)?;
                let m = if inverse { dagger(&m) } else { m };
                self.apply_1q(&m, target);
            }
            Op::Cx { control, target } => self.apply_cx(control, target),
            Op::Cz { a, b } => self.apply_cz(a, b),
            Op::Swap { a, b } => self.apply_swap(a, b),
            Op::Mcp { ref qubits, lambda } => {
                let l = lambda
                    .value()
                    .ok_or(SimError::UnboundParameters { count: 1 })?;
                self.apply_mcp(qubits, if inverse { -l } else { l });
            }
            Op::Barrier | Op::Delay { .. } => {}
            _ => return Err(SimError::NonUnitaryCircuit),
        }
        Ok(())
    }

    /// Multiplies the state by `−iG` for the generator `G` of a parametric op (D1); any
    /// other op leaves it unchanged (never called for one).
    pub(super) fn apply_minus_i_generator(&mut self, op: &Op) {
        let h = 0.5;
        let m: Mat2 = match *op {
            Op::Gate { gate, .. } => match gate {
                // −i X/2
                Gate::Rx(_) => [
                    [ZERO, Complex64::new(0.0, -h)],
                    [Complex64::new(0.0, -h), ZERO],
                ],
                // −i Y/2 = [[0, −1/2], [1/2, 0]]
                Gate::Ry(_) => [
                    [ZERO, Complex64::new(-h, 0.0)],
                    [Complex64::new(h, 0.0), ZERO],
                ],
                // −i Z/2
                Gate::Rz(_) => [
                    [Complex64::new(0.0, -h), ZERO],
                    [ZERO, Complex64::new(0.0, h)],
                ],
                // −i·(−|1⟩⟨1|) = i|1⟩⟨1|
                Gate::Phase(_) => [[ZERO, ZERO], [ZERO, Complex64::new(0.0, 1.0)]],
                _ => return,
            },
            Op::Mcp { ref qubits, .. } => {
                self.times_i_on_all_ones(qubits);
                return;
            }
            _ => return,
        };
        let target = match *op {
            Op::Gate { target, .. } => target,
            _ => return,
        };
        self.apply_1q(&m, target);
    }

    /// `i·Π`, `Π` the projector onto the states whose `qubits` are all 1: those
    /// amplitudes are multiplied by `i`, every other one becomes 0.
    fn times_i_on_all_ones(&mut self, qubits: &[Qubit]) {
        let mask = qubits.iter().fold(0usize, |m, &q| m | (1usize << q));
        let f = |(i, a): (usize, &mut Complex64)| {
            *a = if i & mask == mask {
                Complex64::new(-a.im, a.re)
            } else {
                ZERO
            };
        };
        if self.exec().parallel {
            self.amps.par_iter_mut().enumerate().for_each(f);
        } else {
            self.amps.iter_mut().enumerate().for_each(f);
        }
    }

    /// The new state `O ψ = Σ_k c_k P_k ψ`, element-wise: amplitude `i` sums the terms in
    /// term order, using `P|j⟩ = i^{#Y} (−1)^{popcount(j ∧ z)} |j ⊕ x⟩` with `j = i ⊕ x`.
    pub(crate) fn observable_applied(&self, observable: &Observable) -> Result<Self, SimError> {
        if observable.num_qubits() != self.num_qubits {
            return Err(SimError::ObservableSizeMismatch {
                state: self.num_qubits,
                observable: observable.num_qubits(),
            });
        }
        debug_assert!(self.run.is_empty(), "queued kernels must be flushed first");
        // Masks fit in usize: the state has at most HARD_MAX_QUBITS qubits.
        let terms: Vec<(Complex64, usize, usize)> = observable
            .terms()
            .iter()
            .map(|&(coeff, ref pauli)| {
                (
                    i_pow(pauli.num_y()) * coeff,
                    pauli.x_mask() as usize,
                    pauli.z_mask() as usize,
                )
            })
            .collect();
        let src = &self.amps;
        let amplitude = |i: usize| {
            let mut acc = ZERO;
            for &(w, x, z) in &terms {
                let j = i ^ x;
                let t = w * src[j];
                if (j & z).count_ones() % 2 == 1 {
                    acc -= t;
                } else {
                    acc += t;
                }
            }
            acc
        };
        let amps: Vec<Complex64> = if self.exec().parallel {
            (0..src.len()).into_par_iter().map(amplitude).collect()
        } else {
            (0..src.len()).map(amplitude).collect()
        };
        Ok(StateVector {
            num_qubits: self.num_qubits,
            amps,
            options: self.options,
            run: Vec::new(),
        })
    }

    /// `⟨self|other⟩`, summed sequentially in index order.
    pub(super) fn inner(&self, other: &StateVector) -> Complex64 {
        self.amps
            .iter()
            .zip(&other.amps)
            .fold(ZERO, |acc, (a, b)| acc + a.conj() * b)
    }
}

/// The conjugate transpose of a 2×2 matrix.
fn dagger(m: &Mat2) -> Mat2 {
    [
        [m[0][0].conj(), m[1][0].conj()],
        [m[0][1].conj(), m[1][1].conj()],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimOptions;
    use std::f64::consts::PI;

    fn z_on(n: usize, q: usize) -> Observable {
        let mut label = vec!['I'; n];
        label[n - 1 - q] = 'Z';
        Observable::from_labels(&[(label.into_iter().collect::<String>().as_str(), 1.0)]).unwrap()
    }

    fn grad(c: &Circuit, o: &Observable, v: &[f64]) -> Gradient {
        StateVector::adjoint_gradient(c, o, v, SimOptions::PLAIN).unwrap()
    }

    #[test]
    fn ry_on_zero_gives_minus_sine() {
        let mut c = Circuit::new(1, 0);
        c.ry(Angle::param(0), 0).unwrap();
        for theta in [0.0, 0.3, 1.2, -2.5, PI] {
            let g = grad(&c, &z_on(1, 0), &[theta]);
            assert!((g.value - theta.cos()).abs() < 1e-12);
            assert!((g.gradient[0] + theta.sin()).abs() < 1e-12);
        }
    }
}
