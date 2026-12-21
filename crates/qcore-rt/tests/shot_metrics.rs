//! `metric_tensor_approx` and `metric_tensor_shots` (`docs/shot-based-metrics.md`,
//! D1–D3 and D6): the exact parts against `metric_tensor`, the estimates against the
//! exact matrices over seeds, their costs and their determinism.

use qcore_ir::{Angle, Circuit, Gate};
use qcore_rt::{
    metric_tensor, metric_tensor_approx, metric_tensor_shots, EstimateError, MetricApprox,
};
use qcore_sim::{SimError, SimOptions, StateVectorBackend};

const TOL: f64 = 1e-12;
const VALUES: [f64; 7] = [0.4, -1.1, 2.3, 0.7, -0.6, 1.9, 0.3];
const APPROXES: [MetricApprox; 3] = [
    MetricApprox::Full,
    MetricApprox::BlockDiagonal,
    MetricApprox::Diagonal,
];
/// The layer of each parameter of [`layered`] with distinct parameters.
const LAYER: [usize; 7] = [0, 0, 1, 1, 1, 2, 2];

/// Three layers with every parametric gate kind; `index(i)` names gate `i`'s parameter.
/// The first layer has `Y` on two qubits and the second `Phase`, `Rz` and `Mcp`, so
/// both have off-diagonal entries.
fn layered(index: impl Fn(usize) -> usize) -> Circuit {
    let p = |i| Angle::param(index(i));
    let mut c = Circuit::new(3, 0);
    c.h(0).unwrap().ry(0.5, 1).unwrap().h(2).unwrap();
    c.cx(0, 1).unwrap().cx(1, 2).unwrap().t(2).unwrap();
    c.ry(p(0), 0).unwrap().ry(p(1), 1).unwrap();
    c.cx(0, 2).unwrap();
    c.gate(Gate::Phase(p(2)), 0).unwrap();
    c.rz(p(3), 1).unwrap();
    c.mcp(p(4), &[0, 2]).unwrap();
    c.rx(p(5), 0).unwrap().ry(p(6), 1).unwrap();
    c
}

fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < TOL, "{what}: {got} vs {want}");
}

#[test]
fn exact_parts_are_the_entries_of_the_metric_tensor() {
    let c = layered(|i| i);
    let n = VALUES.len();
    let full = metric_tensor(&c, &VALUES).unwrap();
    let approx = |a| metric_tensor_approx(&c, &VALUES, a).unwrap();
    assert_eq!(approx(MetricApprox::Full), full);
    let block = approx(MetricApprox::BlockDiagonal);
    let diagonal = approx(MetricApprox::Diagonal);
    for (a, la) in LAYER.iter().enumerate() {
        for (b, lb) in LAYER.iter().enumerate() {
            let (i, what) = (a * n + b, format!("({a}, {b})"));
            let kept = |keep: bool| if keep { full[i] } else { 0.0 };
            close(block[i], kept(la == lb), &what);
            close(diagonal[i], kept(a == b), &what);
        }
    }
    // The off-diagonal entries the comparison rests on are not zero.
    for (a, b) in [(0, 1), (2, 3), (2, 4), (5, 6)] {
        assert!(
            block[a * n + b].abs() > 1e-3,
            "({a}, {b}): {}",
            block[a * n + b]
        );
    }
}

#[test]
fn a_repeated_parameter_follows_the_chain_rule() {
    // Gates 0 and 1 share parameter 0 (one layer), gates 2 and 5 parameter 1 (two).
    let index = [0, 0, 1, 2, 3, 1, 4];
    let shared = layered(|i| index[i]);
    let values = [0.4, 2.3, 0.7, -0.6, 0.3];
    let split_values: Vec<f64> = index.iter().map(|&i| values[i]).collect();
    for approx in [MetricApprox::BlockDiagonal, MetricApprox::Diagonal] {
        let got = metric_tensor_approx(&shared, &values, approx).unwrap();
        let split = metric_tensor_approx(&layered(|i| i), &split_values, approx).unwrap();
        for a in 0..5 {
            for b in 0..5 {
                let mut want = 0.0;
                for j in (0..7).filter(|&j| index[j] == a) {
                    for k in (0..7).filter(|&k| index[k] == b) {
                        want += split[j * 7 + k];
                    }
                }
                close(got[a * 5 + b], want, &format!("{approx:?} ({a}, {b})"));
            }
        }
    }
}

#[test]
fn estimates_are_unbiased_over_seeds() {
    let c = layered(|i| i);
    let backend = StateVectorBackend::default();
    let seeds = 200;
    for approx in APPROXES {
        let exact = metric_tensor_approx(&c, &VALUES, approx).unwrap();
        let mut sum = vec![0.0; exact.len()];
        let mut squares = vec![0.0; exact.len()];
        for seed in 0..seeds {
            let e = metric_tensor_shots(&backend, &c, &VALUES, approx, 20, seed).unwrap();
            for (i, &x) in e.metric.iter().enumerate() {
                sum[i] += x;
                squares[i] += x * x;
            }
        }
        let n = seeds as f64;
        for (i, &want) in exact.iter().enumerate() {
            let mean = sum[i] / n;
            let variance = (squares[i] - n * mean * mean).max(0.0) / (n - 1.0);
            let bound = 4.0 * (variance / n).sqrt() + TOL;
            assert!(
                (mean - want).abs() <= bound,
                "{approx:?} entry {i}: {mean} vs {want} (bound {bound})"
            );
        }
    }
}

#[test]
fn shots_and_circuits_are_counted() {
    let c = layered(|i| i);
    let backend = StateVectorBackend::default();
    // Seven gates: 2·49 − 7 circuits for the full metric, one per layer otherwise.
    for (approx, circuits) in APPROXES.into_iter().zip([91, 3, 3]) {
        let e = metric_tensor_shots(&backend, &c, &VALUES, approx, 11, 1).unwrap();
        assert_eq!((e.circuits, e.shots), (circuits, circuits as u64 * 11));
    }
    let mut constant = Circuit::new(2, 0);
    constant.h(0).unwrap().rz(0.3, 0).unwrap();
    for approx in APPROXES {
        let e = metric_tensor_shots(&backend, &constant, &[], approx, 2, 1).unwrap();
        assert_eq!((e.metric.len(), e.shots, e.circuits), (0, 0, 0));
    }
}

#[test]
fn estimates_depend_on_the_seed_but_not_on_threads_or_simd() {
    let c = layered(|i| i);
    let serial = StateVectorBackend::default().with_options(SimOptions {
        parallel_min_qubits: usize::MAX,
        simd: false,
        ..SimOptions::default()
    });
    let threaded = StateVectorBackend::default().with_options(SimOptions {
        parallel_min_qubits: 1,
        block_qubits: 2,
        remap_min_qubits: 1,
        ..SimOptions::default()
    });
    for approx in APPROXES {
        let run = |b, seed| metric_tensor_shots(b, &c, &VALUES, approx, 100, seed).unwrap();
        assert_eq!(run(&serial, 5), run(&threaded, 5));
        assert_ne!(run(&serial, 5).metric, run(&serial, 6).metric);
    }
}

#[test]
fn errors() {
    let backend = StateVectorBackend::default();
    let c = layered(|i| i);
    for approx in APPROXES {
        assert_eq!(
            metric_tensor_shots(&backend, &c, &VALUES, approx, 1, 0),
            Err(EstimateError::TooFewShots {
                shots: 1,
                groups: 1
            })
        );
        assert!(matches!(
            metric_tensor_shots(&backend, &c, &VALUES[1..], approx, 2, 0),
            Err(EstimateError::Sim(SimError::InvalidParameters(_)))
        ));
        assert!(matches!(
            metric_tensor_approx(&c, &VALUES[1..], approx),
            Err(SimError::InvalidParameters(_))
        ));
        let mut reset = Circuit::new(1, 0);
        reset.ry(Angle::param(0), 0).unwrap().reset(0).unwrap();
        assert_eq!(
            metric_tensor_shots(&backend, &reset, &[0.1], approx, 2, 0),
            Err(EstimateError::Sim(SimError::NonUnitaryCircuit))
        );
        assert_eq!(
            metric_tensor_approx(&reset, &[0.1], approx),
            Err(SimError::NonUnitaryCircuit)
        );
    }
}
