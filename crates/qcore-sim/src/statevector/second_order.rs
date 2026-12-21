//! Second-order quantities on the state vector (`docs/variational-extensions.md`, D1, D3
//! and D4): the exact Hessian of an expectation value, by the parameter-shift rule
//! applied to the adjoint gradient, and the Fubini–Study metric tensor, as a covariance
//! of the generators.
//!
//! Both work per **occurrence**: a parametric top-level op `θ_j = coeff_j ·
//! values[index_j]`. They are formed for the angles `θ` and then mapped to the
//! parameters by the chain rule, so a parameter used in several gates sums its
//! occurrences' contributions and a parameter used nowhere gets 0.
//!
//! Determinism: as in [`StateVector::adjoint_gradient`], ops are applied one at a time
//! (no fusion, cache blocking or remapping), kernels are element-wise and inner products
//! are sequential sums in index order, so the results are bitwise the same for every
//! thread count and `SimOptions`.

use super::gradient::Gradient;
use super::{SimOptions, StateVector};
use crate::SimError;
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use std::f64::consts::FRAC_PI_2;

/// The exact expectation value of an observable, its gradient and its Hessian with
/// respect to every circuit parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Hessian {
    /// `⟨O⟩` at the given values (as [`Gradient::value`]).
    pub value: f64,
    /// `∂⟨O⟩/∂values[i]` for every `i < num_params` (as [`Gradient::gradient`]).
    pub gradient: Vec<f64>,
    /// `∂²⟨O⟩/∂values[a]∂values[b]`, row-major: entry `a · num_params + b`. Symmetric.
    pub hessian: Vec<f64>,
}

/// One parametric top-level op: its position in the circuit, its parameter and its
/// coefficient.
pub(super) struct Occurrence {
    pos: usize,
    index: usize,
    coeff: f64,
}

/// The parametric top-level ops of `circuit`, in op order.
pub(super) fn occurrences(circuit: &Circuit) -> Vec<Occurrence> {
    circuit
        .ops()
        .iter()
        .enumerate()
        .filter_map(|(pos, op)| match op.angle() {
            Some(Angle::Param { index, coeff }) => Some(Occurrence { pos, index, coeff }),
            _ => None,
        })
        .collect()
}

/// `op` with its angle replaced by the value `theta`; called for parametric ops only.
fn with_angle(op: &Op, theta: f64) -> Op {
    let a = Angle::Value(theta);
    match *op {
        Op::Gate { gate, target } => {
            let gate = match gate {
                Gate::Rx(_) => Gate::Rx(a),
                Gate::Ry(_) => Gate::Ry(a),
                Gate::Rz(_) => Gate::Rz(a),
                Gate::Phase(_) => Gate::Phase(a),
                other => other,
            };
            Op::Gate { gate, target }
        }
        Op::Mcp { ref qubits, .. } => Op::Mcp {
            qubits: qubits.clone(),
            lambda: a,
        },
        ref other => other.clone(),
    }
}

/// The bound angle of a parametric op of a bound circuit.
fn bound_angle(op: &Op) -> f64 {
    // `Circuit::bind` turns every `Angle::Param` into an `Angle::Value`.
    op.angle()
        .and_then(Angle::value)
        .expect("a bound parametric op carries a value")
}

/// `(M + Mᵀ)/2` in place, for a row-major `n × n` matrix.
pub(super) fn symmetrise(m: &mut [f64], n: usize) {
    for a in 0..n {
        for b in a + 1..n {
            let s = (m[a * n + b] + m[b * n + a]) / 2.0;
            m[a * n + b] = s;
            m[b * n + a] = s;
        }
    }
}

/// The chain rule from an occurrence matrix (row-major `occ × occ`) to the parameters
/// (row-major `num_params × num_params`): entry `(a, b)` sums
/// `coeff_j · coeff_k · per_occ[j][k]` over the occurrences `j` of `a` and `k` of `b`.
pub(super) fn to_parameters(per_occ: &[f64], occ: &[Occurrence], num_params: usize) -> Vec<f64> {
    let m = occ.len();
    let mut out = vec![0.0; num_params * num_params];
    for (j, oj) in occ.iter().enumerate() {
        for (k, ok) in occ.iter().enumerate() {
            out[oj.index * num_params + ok.index] += oj.coeff * ok.coeff * per_occ[j * m + k];
        }
    }
    out
}

impl StateVector {
    /// [`Hessian`] of `⟨O⟩` on the final state of the parametric `circuit` at `values`.
    ///
    /// For each occurrence `j`, two adjoint passes with only `θ_j` shifted by `±π/2` give
    /// `h_jk = (∂⟨O⟩/∂θ_k(θ_j + π/2) − ∂⟨O⟩/∂θ_k(θ_j − π/2)) / 2` for every occurrence
    /// `k`. This is exact: as a function of one angle, `⟨O⟩` and every derivative are
    /// `A + B cos θ_j + C sin θ_j`. The chain rule maps `h` to the parameters, and the
    /// result is symmetrised as `(H + Hᵀ)/2`. `value` and `gradient` are those of
    /// [`StateVector::adjoint_gradient`].
    ///
    /// Cost: `1 + 2 × occurrences` adjoint passes; memory: three state vectors and the
    /// `occurrences²` matrix. Fails as [`StateVector::adjoint_gradient`] does.
    pub fn adjoint_hessian(
        circuit: &Circuit,
        observable: &Observable,
        values: &[f64],
        options: SimOptions,
    ) -> Result<Hessian, SimError> {
        let Gradient { value, gradient } =
            Self::adjoint_gradient(circuit, observable, values, options)?;
        let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
        let occ = occurrences(circuit);
        let m = occ.len();
        let mut ops: Vec<Op> = bound.ops().to_vec();
        let mut per_occ = vec![0.0; m * m];
        for (j, oj) in occ.iter().enumerate() {
            let original = &bound.ops()[oj.pos];
            let theta = bound_angle(original);
            ops[oj.pos] = with_angle(original, theta + FRAC_PI_2);
            let plus =
                occurrence_derivatives(circuit.num_qubits(), &ops, &occ, observable, options)?;
            ops[oj.pos] = with_angle(original, theta - FRAC_PI_2);
            let minus =
                occurrence_derivatives(circuit.num_qubits(), &ops, &occ, observable, options)?;
            ops[oj.pos] = original.clone();
            for k in 0..m {
                per_occ[j * m + k] = (plus[k] - minus[k]) / 2.0;
            }
        }
        let num_params = circuit.num_params();
        let mut hessian = to_parameters(&per_occ, &occ, num_params);
        symmetrise(&mut hessian, num_params);
        Ok(Hessian {
            value,
            gradient,
            hessian,
        })
    }

    /// The Fubini–Study metric `g_ab = Re(⟨∂_aψ|∂_bψ⟩ − ⟨∂_aψ|ψ⟩⟨ψ|∂_bψ⟩)` of the final
    /// state of the parametric `circuit` at `values`, row-major (`a · num_params + b`).
    /// The quantum Fisher information is `4g`.
    ///
    /// Per occurrence pair `j ≤ k`, `g_jk = Re⟨G̃_j ψ_k| G_k ψ_k⟩ − ⟨G_j⟩_{ψ_j}⟨G_k⟩_{ψ_k}`
    /// with `G̃_j` the generator of `j` carried to `ψ_k`. For each `j` the state is run to
    /// `ψ_j`, `χ = −iG_jψ_j` is formed, and both are carried forward through the
    /// remaining ops. Cost: about `occurrences` forward passes; memory: four state
    /// vectors. The chain rule maps `g` to the parameters, and the result is symmetrised.
    ///
    /// Fails with [`SimError::NonUnitaryCircuit`] for measurements, resets and control
    /// flow and [`SimError::InvalidParameters`] when `values` has a length other than
    /// `num_params` or a value that is not finite.
    pub fn metric_tensor(
        circuit: &Circuit,
        values: &[f64],
        options: SimOptions,
    ) -> Result<Vec<f64>, SimError> {
        if circuit.has_non_unitary() {
            return Err(SimError::NonUnitaryCircuit);
        }
        let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
        let ops = bound.ops();
        let occ = occurrences(circuit);
        let m = occ.len();
        let mut main = StateVector::zero_with(circuit.num_qubits(), options)?;
        let mut psi = main.clone();
        let mut chi = main.clone();
        let mut scratch = main.clone();
        // ⟨G_j⟩ at ψ_j, and Re⟨χ_j|−iG_k ψ_k⟩ for j ≤ k (the phase term is taken off
        // at the end, once every ⟨G_k⟩ is known).
        let mut expect = vec![0.0; m];
        let mut overlap = vec![0.0; m * m];
        let mut next = 0;
        for (pos, op) in ops.iter().enumerate() {
            main.apply_unitary_op(op, false)?;
            if next == m || occ[next].pos != pos {
                continue;
            }
            let j = next;
            next += 1;
            chi.amps.copy_from_slice(&main.amps);
            chi.apply_minus_i_generator(op);
            // ⟨ψ|−iGψ⟩ = −i⟨G⟩.
            expect[j] = -main.inner(&chi).im;
            overlap[j * m + j] = chi.inner(&chi).re;
            psi.amps.copy_from_slice(&main.amps);
            let mut k = j + 1;
            for (later, later_op) in ops.iter().enumerate().skip(pos + 1) {
                if k == m {
                    break;
                }
                psi.apply_unitary_op(later_op, false)?;
                chi.apply_unitary_op(later_op, false)?;
                if occ[k].pos == later {
                    scratch.amps.copy_from_slice(&psi.amps);
                    scratch.apply_minus_i_generator(later_op);
                    overlap[j * m + k] = chi.inner(&scratch).re;
                    k += 1;
                }
            }
        }
        let mut per_occ = vec![0.0; m * m];
        for j in 0..m {
            for k in j..m {
                let g = overlap[j * m + k] - expect[j] * expect[k];
                per_occ[j * m + k] = g;
                per_occ[k * m + j] = g;
            }
        }
        let num_params = circuit.num_params();
        let mut metric = to_parameters(&per_occ, &occ, num_params);
        symmetrise(&mut metric, num_params);
        Ok(metric)
    }
}

/// `∂⟨O⟩/∂θ_j` for every occurrence `j`, by one adjoint pass over the bound `ops`
/// (`docs/variational.md`, D2, before the chain rule).
fn occurrence_derivatives(
    num_qubits: usize,
    ops: &[Op],
    occ: &[Occurrence],
    observable: &Observable,
    options: SimOptions,
) -> Result<Vec<f64>, SimError> {
    let mut psi = StateVector::zero_with(num_qubits, options)?;
    for op in ops {
        psi.apply_unitary_op(op, false)?;
    }
    let mut lambda = psi.observable_applied(observable)?;
    let mut scratch = psi.clone();
    let mut d = vec![0.0; occ.len()];
    let mut next = occ.len();
    for (pos, op) in ops.iter().enumerate().rev() {
        if next > 0 && occ[next - 1].pos == pos {
            next -= 1;
            scratch.amps.copy_from_slice(&psi.amps);
            scratch.apply_minus_i_generator(op);
            d[next] = 2.0 * lambda.inner(&scratch).re;
        }
        psi.apply_unitary_op(op, true)?;
        lambda.apply_unitary_op(op, true)?;
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ry_then_z_has_minus_cosine_curvature() {
        let mut c = Circuit::new(1, 0);
        c.ry(Angle::param(0), 0).unwrap();
        let z = Observable::from_labels(&[("Z", 1.0)]).unwrap();
        for theta in [0.0, 0.4, 1.3, -2.2] {
            let h = StateVector::adjoint_hessian(&c, &z, &[theta], SimOptions::PLAIN).unwrap();
            assert!((h.hessian[0] + theta.cos()).abs() < 1e-12);
        }
    }

    #[test]
    fn ry_then_rz_metric_is_diagonal() {
        let mut c = Circuit::new(1, 0);
        c.ry(Angle::param(0), 0).unwrap();
        c.rz(Angle::param(1), 0).unwrap();
        let theta: f64 = 0.7;
        let g = StateVector::metric_tensor(&c, &[theta, -0.3], SimOptions::PLAIN).unwrap();
        let expected = [0.25, 0.0, 0.0, theta.sin().powi(2) / 4.0];
        for (got, want) in g.iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{g:?}");
        }
    }
}
