//! Gradients of an expectation value with respect to circuit parameters
//! (`docs/variational.md`, D1–D3): exact by adjoint differentiation, or from shots by
//! the parameter-shift rule; and second-order quantities (`docs/variational-extensions.md`,
//! D1–D3): exact and shot-based Hessians, the metric tensor and the natural gradient.

use crate::estimate::{estimate_with_options, EstimateError, EstimateOptions};
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use qcore_sim::{Backend, SeededRng, SimError, SimOptions, StateVector};
use std::f64::consts::{FRAC_PI_2, PI};

pub use qcore_sim::{Gradient, Hessian};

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
            let shifted = with_op_angles(&bound, &[(k, theta + shift)])?;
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

/// Exact `⟨O⟩`, its gradient and its Hessian with respect to every parameter of
/// `circuit` at `values`, on a state vector (parameter-shift on the adjoint gradient,
/// `docs/variational-extensions.md` D1; bitwise the same for every thread count). See
/// [`StateVector::adjoint_hessian`] for the cost and the errors.
pub fn hessian(
    circuit: &Circuit,
    observable: &Observable,
    values: &[f64],
) -> Result<Hessian, SimError> {
    StateVector::adjoint_hessian(circuit, observable, values, SimOptions::default())
}

/// The Fubini–Study metric tensor of the final state of `circuit` at `values`, row-major
/// `num_params × num_params` (D3). See [`StateVector::metric_tensor`].
pub fn metric_tensor(circuit: &Circuit, values: &[f64]) -> Result<Vec<f64>, SimError> {
    StateVector::metric_tensor(circuit, values, SimOptions::default())
}

/// The natural gradient of `⟨O⟩` at `values` and the quantities it is built from.
#[derive(Clone, Debug, PartialEq)]
pub struct NaturalGradient {
    /// `⟨O⟩` at `values`.
    pub value: f64,
    /// `∇⟨O⟩`, as [`gradient`] returns it.
    pub gradient: Vec<f64>,
    /// The metric tensor `g`, row-major, as [`metric_tensor`] returns it.
    pub metric: Vec<f64>,
    /// The solution `x` of `(g + εI) x = ∇⟨O⟩`.
    pub direction: Vec<f64>,
}

/// [`NaturalGradient`] of `⟨O⟩` at `values` with regularisation `ε = regularization`:
/// the exact gradient and metric tensor (D3), then `(g + εI) x = ∇⟨O⟩` solved by a
/// Cholesky factorisation with sequential loops. It is a step direction for an
/// optimizer, not an optimizer.
///
/// Fails with [`SimError::InvalidRegularization`] when `regularization` is negative or
/// not finite, with [`SimError::NotPositiveDefinite`] when a Cholesky pivot is not above
/// `1e-12` times the largest diagonal entry of `g + εI` (for example `ε = 0` with a
/// redundant parameter), and as [`gradient`] and [`metric_tensor`] do.
pub fn natural_gradient(
    circuit: &Circuit,
    observable: &Observable,
    values: &[f64],
    regularization: f64,
) -> Result<NaturalGradient, SimError> {
    if !(regularization.is_finite() && regularization >= 0.0) {
        return Err(SimError::InvalidRegularization);
    }
    let Gradient { value, gradient } = gradient(circuit, observable, values)?;
    let metric = metric_tensor(circuit, values)?;
    let n = gradient.len();
    let mut a = metric.clone();
    for i in 0..n {
        a[i * n + i] += regularization;
    }
    let direction = cholesky_solve(&a, &gradient, n)?;
    Ok(NaturalGradient {
        value,
        gradient,
        metric,
        direction,
    })
}

/// Solves `A x = b` for a symmetric row-major `n × n` matrix `A` by `A = L Lᵀ`, refusing a
/// pivot at or below `1e-12` times the largest diagonal entry.
fn cholesky_solve(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, SimError> {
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
                    return Err(SimError::NotPositiveDefinite { pivot: i });
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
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
    Ok(x)
}

/// A shot-based Hessian from the second-order parameter-shift rule.
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftHessian {
    /// The estimated `∂²⟨O⟩/∂values[a]∂values[b]`, row-major `num_params × num_params`.
    pub hessian: Vec<f64>,
    /// The standard error of each entry, row-major (0 where no occurrence enters).
    pub std_errors: Vec<f64>,
}

/// Estimates the Hessian of `⟨O⟩` with respect to every parameter of `circuit` at
/// `values` by the second-order parameter-shift rule on `backend`
/// (`docs/variational-extensions.md`, D2).
///
/// Per pair of occurrences `j < k` (angles `θ_j`, `θ_k`):
/// `h_jk = (E₊₊ − E₊₋ − E₋₊ + E₋₋)/4` with both angles shifted by `±π/2`; per occurrence
/// `h_jj = (E(θ_j + π) − E(θ_j))/2`. Each term is exact for the expectation value, so
/// the only error is shot noise. Every `E` is one [`estimate_with_options`] run with
/// `shots` and `options`; its seed is the next `next_u64()` of one
/// `SeededRng::new(seed)`, pairs in occurrence order row by row (`j ≤ k`), runs in the
/// order `++, +−, −+, −−` (diagonal: `+π`, then unshifted). Each pair has its own runs,
/// so the terms are independent.
///
/// The chain rule adds `coeff_j · coeff_k · h_jk` to entries `(a, b)` and `(b, a)` (twice
/// to `(a, a)` when both occurrences belong to parameter `a`), and the standard error of
/// an entry is `sqrt(Σ w² Var(term))` over the terms that enter it with total weight `w`,
/// `Var(term)` being the sum of its runs' variances over 16 (off the diagonal) or 4.
///
/// Cost: `2 × occurrences²` estimates. Fails as [`parameter_shift`] does.
#[allow(clippy::too_many_arguments)]
pub fn parameter_shift_hessian(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    values: &[f64],
    shots: usize,
    seed: u64,
    options: EstimateOptions,
) -> Result<ShiftHessian, EstimateError> {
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
    // (op position, parameter, coefficient, bound angle) of every occurrence.
    let occ: Vec<(usize, usize, f64, f64)> = circuit
        .ops()
        .iter()
        .enumerate()
        .filter_map(|(k, op)| match op.angle() {
            Some(Angle::Param { index, coeff }) => Some((k, index, coeff, coeff * values[index])),
            _ => None,
        })
        .collect();
    let p = circuit.num_params();
    let mut hessian = vec![0.0; p * p];
    let mut variances = vec![0.0; p * p];
    let mut rng = SeededRng::new(seed);
    let mut run = |angles: &[(usize, f64)]| {
        let shifted = with_op_angles(&bound, angles)?;
        estimate_with_options(
            backend,
            &shifted,
            observable,
            shots,
            rng.next_u64(),
            options,
        )
    };
    for (j, &(kj, aj, cj, tj)) in occ.iter().enumerate() {
        for &(kk, ak, ck, tk) in &occ[j..] {
            let (term, var) = if kk == kj {
                let shifted = run(&[(kj, tj + PI)])?;
                let unshifted = run(&[])?;
                (
                    (shifted.value - unshifted.value) / 2.0,
                    (shifted.std_error.powi(2) + unshifted.std_error.powi(2)) / 4.0,
                )
            } else {
                let mut e = [0.0; 4];
                let mut v = 0.0;
                for (slot, (sj, sk)) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]
                    .into_iter()
                    .enumerate()
                {
                    let r = run(&[(kj, tj + sj * FRAC_PI_2), (kk, tk + sk * FRAC_PI_2)])?;
                    e[slot] = r.value;
                    v += r.std_error.powi(2);
                }
                ((e[0] - e[1] - e[2] + e[3]) / 4.0, v / 16.0)
            };
            let w = cj * ck;
            let ab = aj * p + ak;
            let ba = ak * p + aj;
            if kk == kj {
                hessian[ab] += w * term;
                variances[ab] += w * w * var;
            } else if ab == ba {
                hessian[ab] += 2.0 * w * term;
                variances[ab] += 4.0 * w * w * var;
            } else {
                hessian[ab] += w * term;
                hessian[ba] += w * term;
                variances[ab] += w * w * var;
                variances[ba] += w * w * var;
            }
        }
    }
    Ok(ShiftHessian {
        hessian,
        std_errors: variances.into_iter().map(f64::sqrt).collect(),
    })
}

/// A copy of the bound circuit `bound` where op `k` has the angle `theta` for every
/// `(k, theta)` in `angles`.
fn with_op_angles(bound: &Circuit, angles: &[(usize, f64)]) -> Result<Circuit, SimError> {
    let mut out = bound.empty_like();
    for (i, op) in bound.ops().iter().enumerate() {
        let op = match angles.iter().find(|&&(k, _)| k == i) {
            Some(&(_, theta)) => set_angle(op, Angle::Value(theta)),
            None => op.clone(),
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
