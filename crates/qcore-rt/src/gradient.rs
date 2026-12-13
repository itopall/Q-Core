//! Gradients of an expectation value with respect to circuit parameters
//! (`docs/variational.md`, D1–D3): exact by adjoint differentiation, or from shots by
//! the parameter-shift rule.

use crate::estimate::{estimate_with_options, EstimateError, EstimateOptions};
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use qcore_sim::{Backend, SeededRng, SimError, SimOptions, StateVector};
use std::f64::consts::FRAC_PI_2;

pub use qcore_sim::Gradient;

/// Exact `⟨O⟩` and its gradient with respect to every parameter of `circuit` at
/// `values`, by adjoint differentiation on a state vector (one gate at a time, no
/// fusion; the same result for every thread count). See
/// [`StateVector::adjoint_gradient`] for the errors.
pub fn gradient(
    circuit: &Circuit,
    observable: &Observable,
    values: &[f64],
) -> Result<Gradient, SimError> {
    StateVector::adjoint_gradient(circuit, observable, values, SimOptions::default())
}

/// A shot-based gradient from the parameter-shift rule.
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftGradient {
    /// The estimated `∂⟨O⟩/∂values[i]` for every `i < num_params`.
    pub gradient: Vec<f64>,
    /// The standard error of each component (0 for a parameter used nowhere).
    pub std_errors: Vec<f64>,
}

/// Estimates the gradient of `⟨O⟩` with respect to every parameter of `circuit` at
/// `values` by the parameter-shift rule, on `backend` (a backend built with a noise
/// model runs the shifted circuits under that noise).
///
/// For each occurrence `θ_j = coeff_j · values[i]` of a parameter, in op order, the
/// circuit runs twice through [`estimate_with_options`] with `shots` and `options`:
/// once with only that angle at `θ_j + π/2`, once at `θ_j − π/2`. The occurrence adds
/// `coeff_j · (E₊ − E₋)/2` to component `i`; for the generators of `Rx`, `Ry`, `Rz`,
/// `Phase` and `Mcp` the rule is exact, so the only error is shot noise. Component `i`'s
/// standard error is `sqrt(Σ_j coeff_j² (σ₊,j² + σ₋,j²) / 4)` over its occurrences.
///
/// The seed of every run is the next `next_u64()` of one `SeededRng::new(seed)`, in
/// occurrence order with `+` before `−`, so the same seed and options give the same
/// gradient. Cost: `2 × occurrences` estimates, each measuring every qubit-wise
/// commuting group of the observable.
///
/// Fails as [`estimate_with_options`] does, and with [`SimError::InvalidParameters`]
/// when `values` has a length other than `num_params` or a value that is not finite.
#[allow(clippy::too_many_arguments)]
pub fn parameter_shift(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    values: &[f64],
    shots: usize,
    seed: u64,
    options: EstimateOptions,
) -> Result<ShiftGradient, EstimateError> {
    if circuit.has_non_unitary() {
        return Err(SimError::NonUnitaryCircuit.into());
    }
    let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
    if observable.num_qubits() != circuit.num_qubits() {
        return Err(SimError::ObservableSizeMismatch {
            state: circuit.num_qubits(),
            observable: observable.num_qubits(),
        }
        .into());
    }
    let num_params = circuit.num_params();
    let mut gradient = vec![0.0; num_params];
    let mut variances = vec![0.0; num_params];
    let mut rng = SeededRng::new(seed);
    for (k, op) in circuit.ops().iter().enumerate() {
        let Some(Angle::Param { index, coeff }) = op.angle() else {
            continue;
        };
        let theta = coeff * values[index];
        let mut run = |shift: f64| {
            let shifted = with_op_angle(&bound, k, theta + shift)?;
            estimate_with_options(
                backend,
                &shifted,
                observable,
                shots,
                rng.next_u64(),
                options,
            )
        };
        let plus = run(FRAC_PI_2)?;
        let minus = run(-FRAC_PI_2)?;
        gradient[index] += coeff * (plus.value - minus.value) / 2.0;
        variances[index] +=
            coeff * coeff * (plus.std_error.powi(2) + minus.std_error.powi(2)) / 4.0;
    }
    Ok(ShiftGradient {
        gradient,
        std_errors: variances.into_iter().map(f64::sqrt).collect(),
    })
}

/// A copy of the bound circuit `bound` whose op `k` has the angle `theta`.
fn with_op_angle(bound: &Circuit, k: usize, theta: f64) -> Result<Circuit, SimError> {
    let mut out = bound.empty_like();
    for (i, op) in bound.ops().iter().enumerate() {
        let op = if i == k {
            set_angle(op, Angle::Value(theta))
        } else {
            op.clone()
        };
        // Every op already passed `Circuit::push` in `bound`, and a finite angle keeps
        // it valid; a non-finite shifted angle is refused like a non-finite value.
        out.push(op).map_err(SimError::InvalidParameters)?;
    }
    Ok(out)
}

/// `op` with its angle replaced; ops without an angle are returned unchanged.
fn set_angle(op: &Op, a: Angle) -> Op {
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
