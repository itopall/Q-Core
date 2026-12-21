//! Shot-based and block-diagonal metrics (`docs/shot-based-metrics.md`, D1–D3 and D6):
//! the exact block-diagonal and diagonal parts of the metric tensor, and estimates of
//! the full metric and of both parts from shots.

use crate::cost::{bound_unitary, measured, zeros_fraction};
use crate::estimate::EstimateError;
use crate::gradient::{metric_tensor, with_op_angles};
use qcore_ir::{Angle, Circuit};
use qcore_sim::{
    metric_layers, occurrence_metric_to_parameters, Backend, SeededRng, SimError, SimOptions,
    StateVector,
};
use std::f64::consts::{FRAC_PI_2, PI};

/// Which part of the metric tensor to form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetricApprox {
    /// Every entry.
    #[default]
    Full,
    /// The pairs of gates within one layer: a maximal run of consecutive parametric ops
    /// whose generators are read in one product basis ([`qcore_sim::metric_layers`]).
    BlockDiagonal,
    /// Each gate with itself only.
    Diagonal,
}

/// A metric estimated from shots.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricEstimate {
    /// Row-major `num_params × num_params`, symmetric.
    pub metric: Vec<f64>,
    /// Shots spent in total.
    pub shots: u64,
    /// Circuits run.
    pub circuits: usize,
}

/// The exact metric of `circuit` at `values`, or its block-diagonal or diagonal part,
/// row-major `num_params × num_params`. [`MetricApprox::Full`] is [`metric_tensor`].
///
/// A part drops pairs of parametric gates, not of parameters, and then applies the chain
/// rule: it is positive semidefinite, and equals the corresponding entries of the full
/// metric when no parameter is used twice.
///
/// Fails as [`metric_tensor`] does.
pub fn metric_tensor_approx(
    circuit: &Circuit,
    values: &[f64],
    approx: MetricApprox,
) -> Result<Vec<f64>, SimError> {
    let diagonal = match approx {
        MetricApprox::Full => return metric_tensor(circuit, values),
        MetricApprox::BlockDiagonal => false,
        MetricApprox::Diagonal => true,
    };
    StateVector::metric_tensor_layers(circuit, values, diagonal, SimOptions::default())
}

/// [`metric_tensor_approx`] estimated from `shots` shots per circuit on `backend`,
/// unbiased for a noiseless backend. On a noisy backend the circuits measure the noisy
/// device, and the result is not an estimate of the pure-state metric.
///
/// For `m` parametric gates, [`MetricApprox::Full`] applies the parameter-shift rule to
/// the fidelity (Mari et al. 2021) with `2m² − m` compute–uncompute circuits; it can be
/// indefinite. The block-diagonal and diagonal parts run one circuit per layer and take
/// sample covariances (Stokes et al. 2020); they are positive semidefinite. Every
/// circuit's seed is the next `next_u64()` of one `SeededRng::new(seed)`. A circuit with
/// no parametric gate gives the zero matrix from no circuits.
///
/// Fails with [`EstimateError::TooFewShots`] below two shots, with
/// [`SimError::NonUnitaryCircuit`] as [`crate::fidelity`] does, with
/// [`SimError::InvalidParameters`] when `values` does not fit the circuit's parameters,
/// and as the backend does.
pub fn metric_tensor_shots(
    backend: &dyn Backend,
    circuit: &Circuit,
    values: &[f64],
    approx: MetricApprox,
    shots: usize,
    seed: u64,
) -> Result<MetricEstimate, EstimateError> {
    if shots < 2 {
        return Err(EstimateError::TooFewShots { shots, groups: 1 });
    }
    let bound = bound_unitary(circuit, values)?;
    let mut rng = SeededRng::new(seed);
    let mut circuits = 0usize;
    let diagonal = match approx {
        MetricApprox::Full => {
            let metric = fidelity_shift(circuit, &bound, |shifted| {
                circuits += 1;
                zeros_fraction(backend, shifted, &bound, shots, rng.next_u64())
            })?;
            return Ok(MetricEstimate {
                metric,
                shots: circuits as u64 * shots as u64,
                circuits,
            });
        }
        MetricApprox::BlockDiagonal => false,
        MetricApprox::Diagonal => true,
    };
    let layers = metric_layers(circuit);
    let m: usize = layers.iter().map(|l| l.generators.len()).sum();
    let mut per_occ = vec![0.0; m * m];
    let mut first = 0;
    for layer in &layers {
        let ops = bound.ops()[..layer.ops.start]
            .iter()
            .chain(&layer.rotations)
            .cloned();
        let len = layer.generators.len();
        // Every value is in {±1/2} or {0, −1}, so these sums are exact.
        let mut sums = vec![0.0; len];
        let mut products = vec![0.0; len * len];
        let mut values = vec![0.0; len];
        let mut shot_rng = SeededRng::new(rng.next_u64());
        backend.run_shots(
            &measured(circuit.num_qubits(), ops),
            shots,
            &mut shot_rng,
            &mut |clbits| {
                for (v, generator) in values.iter_mut().zip(&layer.generators) {
                    *v = generator.value(|q| clbits[q]);
                }
                for j in 0..len {
                    sums[j] += values[j];
                    for k in j..len {
                        products[j * len + k] += values[j] * values[k];
                    }
                }
            },
        )?;
        circuits += 1;
        let n = shots as f64;
        for j in 0..len {
            let last = if diagonal { j + 1 } else { len };
            for k in j..last {
                let g = (products[j * len + k] - sums[j] * sums[k] / n) / (n - 1.0);
                per_occ[(first + j) * m + first + k] = g;
                per_occ[(first + k) * m + first + j] = g;
            }
        }
        first += len;
    }
    Ok(MetricEstimate {
        metric: occurrence_metric_to_parameters(circuit, &per_occ),
        shots: circuits as u64 * shots as u64,
        circuits,
    })
}

/// The metric by the two-point shift rule on `F(θ') = |⟨ψ(θ)|ψ(θ')⟩|²` (D2), with `F`
/// taken from `fidelity`, which gets `bound` with one or two angles of `θ` shifted.
/// Called over the gate pairs `j ≤ k` in lexicographic order, for `j < k` in the order
/// `++, +−, −+, −−`.
fn fidelity_shift<E: From<SimError>>(
    circuit: &Circuit,
    bound: &Circuit,
    mut fidelity: impl FnMut(&Circuit) -> Result<f64, E>,
) -> Result<Vec<f64>, E> {
    // (op position, bound angle) of every parametric gate.
    let occ: Vec<(usize, f64)> = circuit
        .ops()
        .iter()
        .zip(bound.ops())
        .enumerate()
        .filter_map(|(pos, (op, bound))| match op.angle() {
            Some(Angle::Param { .. }) => bound.angle()?.value().map(|theta| (pos, theta)),
            _ => None,
        })
        .collect();
    let m = occ.len();
    let mut per_occ = vec![0.0; m * m];
    let mut run = |angles: &[(usize, f64)]| fidelity(&with_op_angles(bound, angles)?);
    for (j, &(pj, tj)) in occ.iter().enumerate() {
        per_occ[j * m + j] = (1.0 - run(&[(pj, tj + PI)])?) / 4.0;
        for (k, &(pk, tk)) in occ.iter().enumerate().skip(j + 1) {
            let mut at = |a: f64, b: f64| run(&[(pj, tj + a), (pk, tk + b)]);
            let s = FRAC_PI_2;
            let (pp, pm, mp, mm) = (at(s, s)?, at(s, -s)?, at(-s, s)?, at(-s, -s)?);
            let g = -(pp - pm - mp + mm) / 8.0;
            per_occ[j * m + k] = g;
            per_occ[k * m + j] = g;
        }
    }
    Ok(occurrence_metric_to_parameters(circuit, &per_occ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_ir::Gate;

    /// Every parametric gate kind, a repeated and a scaled parameter and `Mcp`.
    fn every_gate() -> Circuit {
        let p = Angle::param;
        let mut c = Circuit::new(3, 0);
        c.h(0).unwrap().h(1).unwrap().h(2).unwrap();
        c.rx(p(0), 0).unwrap().ry(p(1), 1).unwrap();
        c.cx(0, 1).unwrap();
        c.rz(p(2), 1).unwrap().gate(Gate::Phase(p(3)), 2).unwrap();
        c.mcp(p(4), &[0, 1, 2]).unwrap();
        c.ry(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            2,
        )
        .unwrap();
        c.cx(2, 0).unwrap();
        c.ry(p(5), 0).unwrap();
        c
    }

    #[test]
    fn fidelity_shift_with_exact_fidelities_is_the_metric_tensor() {
        let c = every_gate();
        let values = [0.4, -1.1, 2.3, 0.7, -0.6, 1.9];
        let bound = bound_unitary(&c, &values).unwrap();
        let at = StateVector::from_circuit(&bound).unwrap();
        let got = fidelity_shift(&c, &bound, |shifted| -> Result<f64, SimError> {
            let other = StateVector::from_circuit(shifted)?;
            let pairs = at.amplitudes().iter().zip(other.amplitudes());
            let (mut re, mut im) = (0.0, 0.0);
            for (a, b) in pairs {
                re += a.re * b.re + a.im * b.im;
                im += a.re * b.im - a.im * b.re;
            }
            Ok(re * re + im * im)
        })
        .unwrap();
        let want = metric_tensor(&c, &values).unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() < 1e-12, "entry {i}: {g} vs {w}");
        }
        assert!(want.iter().filter(|x| x.abs() > 1e-3).count() > 20);
    }
}
