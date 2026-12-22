//! Building blocks for shot-aware optimization (`docs/shot-aware-optimization.md` D4):
//! the fidelity between two parameter points, exact and from shots, and cost functions
//! that take a [`Request`] and compute only what it asks for.

use crate::estimate::{estimate_with_options, Estimate, EstimateError, EstimateOptions};
use crate::gradient::{check_shot_count, gradient, hessian, shift_gradient};
use crate::metric::{metric_tensor_approx, metric_tensor_shots};
use crate::optimize::{Evaluation, Request};
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use qcore_sim::{Backend, SeededRng, SimError, StateVector};

/// `|⟨ψ(x)|ψ(y)⟩|²` for the final states of `circuit` at `x` and at `y`, from two state
/// vectors; the inner product is summed sequentially in basis order, so the result does
/// not depend on the thread count.
///
/// Fails with [`SimError::InvalidParameters`] when `x` or `y` does not fit the circuit's
/// parameters, with [`SimError::NonUnitaryCircuit`] when the circuit holds an op other
/// than a gate, `Cx`, `Cz`, `Swap`, `Mcp` or a barrier, and as a state-vector run does.
pub fn fidelity(circuit: &Circuit, x: &[f64], y: &[f64]) -> Result<f64, SimError> {
    let a = bound_unitary(circuit, x)?;
    let b = bound_unitary(circuit, y)?;
    let a = StateVector::from_circuit(&a)?;
    let b = StateVector::from_circuit(&b)?;
    let (mut re, mut im) = (0.0, 0.0);
    for (p, q) in a.amplitudes().iter().zip(b.amplitudes()) {
        // conj(p) · q
        re += p.re * q.re + p.im * q.im;
        im += p.re * q.im - p.im * q.re;
    }
    Ok(re * re + im * im)
}

/// Estimates [`fidelity`] from `shots` shots of the compute–uncompute circuit
/// `U(y)† U(x)` on `backend`: the fraction of shots that measure every qubit 0. The
/// standard error is `√(p(1 − p) / shots)`; [`Estimate::groups`] is 1. The shots draw
/// from `SeededRng::new(seed)`, so the same seed gives the same estimate. `U(y)†` applies
/// the inverse of each op of the circuit bound at `y`, in reverse order (`Sdg` for `S`,
/// `Tdg` for `T`, the negated angle for `Rx`, `Ry`, `Rz`, `Phase` and `Mcp`).
///
/// Fails with [`EstimateError::TooFewShots`] below two shots, and as [`fidelity`] does.
pub fn fidelity_shots(
    backend: &dyn Backend,
    circuit: &Circuit,
    x: &[f64],
    y: &[f64],
    shots: usize,
    seed: u64,
) -> Result<Estimate, EstimateError> {
    if shots < 2 {
        return Err(EstimateError::TooFewShots { shots, groups: 1 });
    }
    let p = zeros_fraction(
        backend,
        &bound_unitary(circuit, x)?,
        &bound_unitary(circuit, y)?,
        shots,
        seed,
    )?;
    Ok(Estimate {
        value: p,
        std_error: (p * (1.0 - p) / shots as f64).sqrt(),
        groups: 1,
        shots,
        group_shots: vec![shots],
    })
}

/// The fraction of `shots` shots of `U(backward)† U(forward)` on `backend` that measure
/// every qubit 0; both circuits are bound and unitary ([`bound_unitary`]).
pub(crate) fn zeros_fraction(
    backend: &dyn Backend,
    forward: &Circuit,
    backward: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<f64, SimError> {
    let inverse = inverse(backward)?;
    let ops = forward.ops().iter().chain(inverse.ops()).cloned();
    let mut zeros = 0usize;
    let mut rng = SeededRng::new(seed);
    backend.run_shots(
        &measured(forward.num_qubits(), ops),
        shots,
        &mut rng,
        &mut |clbits| {
            if clbits.iter().all(|&b| !b) {
                zeros += 1;
            }
        },
    )?;
    Ok(zeros as f64 / shots as f64)
}

/// `ops`, unitary ops on `n` qubits, followed by a measurement of every qubit.
pub(crate) fn measured(n: usize, ops: impl Iterator<Item = Op>) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    let measures = (0..n).map(|q| Op::Measure { qubit: q, clbit: q });
    for op in ops.chain(measures) {
        // Every op acts on qubits of a circuit with `n` qubits, and clbit `q < n`.
        circuit
            .push(op)
            .expect("unitary ops of an n-qubit circuit and in-range measurements");
    }
    circuit
}

/// `circuit` bound at `values`, checked to hold only ops [`inverse`] can invert.
pub(crate) fn bound_unitary(circuit: &Circuit, values: &[f64]) -> Result<Circuit, SimError> {
    let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
    for op in bound.ops() {
        inverse_op(op)?;
    }
    Ok(bound)
}

/// The inverse of a bound unitary circuit: each op's inverse, in reverse order.
fn inverse(circuit: &Circuit) -> Result<Circuit, SimError> {
    let mut out = Circuit::new(circuit.num_qubits(), 0);
    for op in circuit.ops().iter().rev() {
        // The inverse acts on the same qubits as the op, which was valid in a circuit
        // with as many qubits.
        out.push(inverse_op(op)?)
            .expect("the inverse of a valid op acts on the same qubits");
    }
    Ok(out)
}

fn negated(angle: Angle) -> Result<Angle, SimError> {
    match angle {
        Angle::Value(v) => Ok(Angle::Value(-v)),
        _ => Err(SimError::NonUnitaryCircuit),
    }
}

/// The inverse of one op, or [`SimError::NonUnitaryCircuit`] for an op that is not a
/// unitary gate with a bound angle.
fn inverse_op(op: &Op) -> Result<Op, SimError> {
    Ok(match op {
        Op::Gate { gate, target } => {
            let gate = match *gate {
                Gate::S => Gate::Sdg,
                Gate::Sdg => Gate::S,
                Gate::T => Gate::Tdg,
                Gate::Tdg => Gate::T,
                Gate::Rx(a) => Gate::Rx(negated(a)?),
                Gate::Ry(a) => Gate::Ry(negated(a)?),
                Gate::Rz(a) => Gate::Rz(negated(a)?),
                Gate::Phase(a) => Gate::Phase(negated(a)?),
                g @ (Gate::I | Gate::X | Gate::Y | Gate::Z | Gate::H) => g,
            };
            Op::Gate {
                gate,
                target: *target,
            }
        }
        Op::Cx { .. } | Op::Cz { .. } | Op::Swap { .. } | Op::Barrier => op.clone(),
        Op::Mcp { qubits, lambda } => Op::Mcp {
            qubits: qubits.clone(),
            lambda: negated(*lambda)?,
        },
        _ => return Err(SimError::NonUnitaryCircuit),
    })
}

/// A cost for [`crate::optimize::Optimizer::minimize_requested`] that computes `⟨O⟩`
/// exactly and only the requested parts: the gradient by adjoint differentiation
/// ([`gradient`]), the metric tensor ([`metric_tensor_approx`], with the request's
/// `metric_approx`), the Hessian ([`hessian`]).
/// The value always comes from [`crate::expectation`] of the bound circuit, whatever the
/// request, so a run's values do not depend on what each call asked for. Shots and
/// standard errors are not reported (the cost is exact).
pub fn exact_cost<'a>(
    circuit: &'a Circuit,
    observable: &'a Observable,
) -> impl FnMut(&[f64], &Request) -> Result<Evaluation, SimError> + 'a {
    move |x: &[f64], request: &Request| {
        let bound = circuit.bind(x).map_err(SimError::InvalidParameters)?;
        let mut evaluation = Evaluation::value_only(crate::expectation(&bound, observable)?);
        if request.gradient {
            evaluation.gradient = Some(gradient(circuit, observable, x)?.gradient);
        }
        if request.metric {
            evaluation.metric = Some(metric_tensor_approx(circuit, x, request.metric_approx)?);
        }
        if request.hessian {
            evaluation.hessian = Some(hessian(circuit, observable, x)?.hessian);
        }
        Ok(evaluation)
    }
}

/// A cost for [`crate::optimize::Optimizer::minimize_requested`] that estimates `⟨O⟩`
/// from shots on `backend` with `options`, and the gradient, when requested, by
/// [`crate::parameter_shift_per_component`]. The value takes the request's
/// `value_shots` (or `default_shots`); gradient component `i` takes
/// `gradient_shots[i]` (or `default_shots`) per shifted estimate. It reports the shots
/// its estimates ran ([`Evaluation::shots`]) and the standard errors of the value and
/// of each gradient component. With `options.allocation =`
/// [`crate::Allocation::Sampled`] it is Rosalin's estimator
/// (`docs/shot-aware-optimization.md` D4, D6).
///
/// Every call draws two seeds from one `SeededRng::new(seed)` the cost owns, the
/// value's then the gradient's, whether or not the gradient is requested, so call `n`
/// gets the same seeds whatever earlier calls asked for and the same seed gives the
/// same run.
///
/// A metric request is answered by [`metric_tensor_shots`] with the request's
/// `metric_approx` and `metric_shots` (or `default_shots`) per circuit, and its shots
/// are added to the reported total (`docs/shot-based-metrics.md` D4). Its seeds come from
/// a second generator the cost owns, `SeededRng::new(seed ^ 0x6D65_7472_6963)`, one
/// `next_u64` per call whether or not the metric is requested, so the value and gradient
/// draws are those of a cost that never sees a metric request.
///
/// A Hessian request fails with [`EstimateError::UnsupportedRequest`];
/// `gradient_shots` of a length other than `num_params` with
/// [`SimError::InvalidParameters`]; otherwise it fails as the estimates do. Shot counts
/// above `usize::MAX` saturate.
pub fn shot_cost<'a>(
    backend: &'a dyn Backend,
    circuit: &'a Circuit,
    observable: &'a Observable,
    default_shots: usize,
    options: EstimateOptions,
    seed: u64,
) -> impl FnMut(&[f64], &Request) -> Result<Evaluation, EstimateError> + 'a {
    let mut rng = SeededRng::new(seed);
    let mut metric_rng = SeededRng::new(seed ^ METRIC_SEED_KEY);
    move |x: &[f64], request: &Request| {
        shot_evaluation(
            backend,
            circuit,
            observable,
            default_shots,
            options,
            (&mut rng, &mut metric_rng),
            x,
            request,
        )
    }
}

/// [`shot_cost`] owning its backend, circuit and observable, for callers that cannot
/// lend them for the cost's lifetime (the Python binding). [`ShotCost::evaluate`] gives
/// what the closure `shot_cost` returns would give for the same arguments, call for
/// call.
#[derive(Clone, Debug)]
pub struct ShotCost<B> {
    backend: B,
    circuit: Circuit,
    observable: Observable,
    default_shots: usize,
    options: EstimateOptions,
    rng: SeededRng,
    metric_rng: SeededRng,
}

impl<B: Backend> ShotCost<B> {
    /// The cost [`shot_cost`] would return for these arguments.
    pub fn new(
        backend: B,
        circuit: Circuit,
        observable: Observable,
        default_shots: usize,
        options: EstimateOptions,
        seed: u64,
    ) -> Self {
        Self {
            backend,
            circuit,
            observable,
            default_shots,
            options,
            rng: SeededRng::new(seed),
            metric_rng: SeededRng::new(seed ^ METRIC_SEED_KEY),
        }
    }

    /// One call of the cost at `x` with `request`.
    pub fn evaluate(&mut self, x: &[f64], request: &Request) -> Result<Evaluation, EstimateError> {
        shot_evaluation(
            &self.backend,
            &self.circuit,
            &self.observable,
            self.default_shots,
            self.options,
            (&mut self.rng, &mut self.metric_rng),
            x,
            request,
        )
    }

    /// The circuit the cost estimates.
    pub fn circuit(&self) -> &Circuit {
        &self.circuit
    }
}

/// The key the metric's seed generator is offset by (`docs/shot-based-metrics.md` D4).
const METRIC_SEED_KEY: u64 = 0x6D65_7472_6963;

/// One call of a [`shot_cost`]: two seeds from `rng` and one from `metric_rng`, then the
/// requested estimates.
#[allow(clippy::too_many_arguments)]
fn shot_evaluation(
    backend: &dyn Backend,
    circuit: &Circuit,
    observable: &Observable,
    default_shots: usize,
    options: EstimateOptions,
    (rng, metric_rng): (&mut SeededRng, &mut SeededRng),
    x: &[f64],
    request: &Request,
) -> Result<Evaluation, EstimateError> {
    let value_seed = rng.next_u64();
    let gradient_seed = rng.next_u64();
    let metric_seed = metric_rng.next_u64();
    if request.hessian {
        return Err(EstimateError::UnsupportedRequest);
    }
    let to_usize = |s: u64| usize::try_from(s).unwrap_or(usize::MAX);
    let bound = circuit.bind(x).map_err(SimError::InvalidParameters)?;
    let value_shots = request.value_shots.map_or(default_shots, to_usize);
    let estimate = estimate_with_options(
        backend,
        &bound,
        observable,
        value_shots,
        value_seed,
        options,
    )?;
    let mut spent: u64 = estimate.group_shots.iter().map(|&n| n as u64).sum();
    let mut evaluation = Evaluation::value_only(estimate.value);
    let mut gradient_std_errors = None;
    if request.gradient {
        let shots: Vec<usize> = match &request.gradient_shots {
            Some(s) => s.iter().map(|&n| to_usize(n)).collect(),
            None => vec![default_shots; circuit.num_params()],
        };
        check_shot_count(circuit, shots.len())?;
        let (shift, shift_shots) = shift_gradient(
            backend,
            circuit,
            observable,
            x,
            &|i| shots[i],
            gradient_seed,
            options,
        )?;
        spent += shift_shots;
        evaluation.gradient = Some(shift.gradient);
        gradient_std_errors = Some(shift.std_errors);
    }
    if request.metric {
        let shots = request.metric_shots.map_or(default_shots, to_usize);
        let estimate = metric_tensor_shots(
            backend,
            circuit,
            x,
            request.metric_approx,
            shots,
            metric_seed,
        )?;
        spent = spent.saturating_add(estimate.shots);
        evaluation.metric = Some(estimate.metric);
    }
    Ok(evaluation
        .with_shots(spent)
        .with_std_errors(Some(estimate.std_error), gradient_std_errors))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A circuit with every gate kind `inverse` handles, three parameters. Every qubit
    /// is in superposition before the phase gates, so a wrong inverse of `S`, `Sdg`, `T`
    /// or `Tdg` changes the state instead of only its global phase.
    fn every_gate() -> Circuit {
        let mut c = Circuit::new(3, 0);
        c.h(0).unwrap().h(1).unwrap().h(2).unwrap();
        c.x(1).unwrap().y(2).unwrap().z(0).unwrap();
        c.push(Op::Gate {
            gate: Gate::I,
            target: 1,
        })
        .unwrap();
        c.s(1).unwrap().t(2).unwrap();
        c.push(Op::Gate {
            gate: Gate::Sdg,
            target: 0,
        })
        .unwrap();
        c.push(Op::Gate {
            gate: Gate::Tdg,
            target: 1,
        })
        .unwrap();
        c.rx(Angle::param(0), 0).unwrap();
        c.ry(Angle::param(1), 1).unwrap();
        c.rz(Angle::param(2), 2).unwrap();
        c.p(0.37, 0).unwrap();
        c.cx(0, 1).unwrap().cz(1, 2).unwrap().swap(0, 2).unwrap();
        c.push(Op::Barrier).unwrap();
        c.mcp(
            Angle::Param {
                index: 0,
                coeff: 2.0,
            },
            &[0, 1, 2],
        )
        .unwrap();
        c.h(1).unwrap().s(0).unwrap();
        c
    }

    #[test]
    fn inverse_undoes_every_gate_kind() {
        let values = [0.4, -1.1, 2.3];
        let forward = bound_unitary(&every_gate(), &values).unwrap();
        let mut both = forward.clone();
        for op in inverse(&forward).unwrap().ops() {
            both.push(op.clone()).unwrap();
        }
        let state = StateVector::from_circuit(&both).unwrap();
        let a = state.amplitudes();
        assert!((a[0].re - 1.0).abs() < 1e-12 && a[0].im.abs() < 1e-12);
        assert!(a[1..].iter().all(|z| z.norm() < 1e-12));
        // The forward circuit alone is far from the identity, so the check means something.
        let alone = StateVector::from_circuit(&forward).unwrap();
        assert!(alone.amplitudes()[0].norm() < 0.9);
    }

    #[test]
    fn non_unitary_ops_are_refused() {
        let mut measured = Circuit::new(1, 1);
        measured.h(0).unwrap().measure(0, 0).unwrap();
        assert_eq!(
            bound_unitary(&measured, &[]).unwrap_err(),
            SimError::NonUnitaryCircuit
        );
        let mut reset = Circuit::new(1, 0);
        reset.h(0).unwrap().reset(0).unwrap();
        assert_eq!(inverse(&reset).unwrap_err(), SimError::NonUnitaryCircuit);
    }
}
