//! Analytic and behavioural tests for the second-order quantities of M23
//! (`docs/variational-extensions.md`, D1–D3): [`qcore_rt::hessian`],
//! [`qcore_rt::parameter_shift_hessian`], [`qcore_rt::metric_tensor`] and
//! [`qcore_rt::natural_gradient`].

use qcore_ir::{Angle, Circuit, IrError, Observable};
use qcore_rt::{
    gradient, hessian, metric_tensor, natural_gradient, parameter_shift_hessian, EstimateError,
    EstimateOptions,
};
use qcore_sim::{SimError, StateVector, StateVectorBackend};

const ANALYTIC_TOL: f64 = 1e-12;

fn obs(terms: &[(&str, f64)]) -> Observable {
    Observable::from_labels(terms).unwrap()
}

/// A 3-qubit circuit with every parametric op kind, a parameter used three times and
/// coefficients other than 1.
fn rich_circuit() -> Circuit {
    let mut c = Circuit::new(3, 0);
    c.h(0).unwrap();
    c.ry(Angle::param(0), 1).unwrap();
    c.rx(
        Angle::Param {
            index: 1,
            coeff: -0.5,
        },
        2,
    )
    .unwrap();
    c.cx(0, 1).unwrap();
    c.rz(
        Angle::Param {
            index: 0,
            coeff: 2.0,
        },
        1,
    )
    .unwrap();
    c.p(Angle::param(2), 2).unwrap();
    c.cp(Angle::param(1), 1, 2).unwrap();
    c.mcp(
        Angle::Param {
            index: 0,
            coeff: 0.75,
        },
        &[0, 1, 2],
    )
    .unwrap();
    c.ry(Angle::param(2), 0).unwrap();
    c.cx(2, 0).unwrap();
    c
}

fn rich_observable() -> Observable {
    obs(&[("ZZI", 0.8), ("IXY", -0.6), ("YIZ", 0.45), ("III", 0.3)])
}

const RICH_VALUES: [f64; 3] = [0.41, -0.77, 1.13];

#[test]
fn ry_curvature_is_minus_cosine() {
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0).unwrap();
    let z = obs(&[("Z", 1.0)]);
    for theta in [0.0, 0.25, 0.9, -1.7, 2.3] {
        let h = hessian(&c, &z, &[theta]).unwrap();
        assert!((h.value - theta.cos()).abs() < ANALYTIC_TOL);
        assert!((h.gradient[0] + theta.sin()).abs() < ANALYTIC_TOL);
        assert!((h.hessian[0] + theta.cos()).abs() < ANALYTIC_TOL);
    }
}

#[test]
fn hessian_value_and_gradient_equal_the_adjoint_gradient() {
    let c = rich_circuit();
    let o = rich_observable();
    let h = hessian(&c, &o, &RICH_VALUES).unwrap();
    let g = gradient(&c, &o, &RICH_VALUES).unwrap();
    assert_eq!(h.value, g.value);
    assert_eq!(h.gradient, g.gradient);
}

#[test]
fn hessian_is_symmetric_and_matches_a_finite_difference_of_the_gradient() {
    let c = rich_circuit();
    let o = rich_observable();
    let h = hessian(&c, &o, &RICH_VALUES).unwrap();
    let n = RICH_VALUES.len();
    let step = 1e-5;
    for a in 0..n {
        let mut plus = RICH_VALUES.to_vec();
        let mut minus = RICH_VALUES.to_vec();
        plus[a] += step;
        minus[a] -= step;
        let gp = gradient(&c, &o, &plus).unwrap().gradient;
        let gm = gradient(&c, &o, &minus).unwrap().gradient;
        for b in 0..n {
            assert_eq!(h.hessian[a * n + b], h.hessian[b * n + a]);
            let fd = (gp[b] - gm[b]) / (2.0 * step);
            assert!(
                (fd - h.hessian[a * n + b]).abs() < 1e-8,
                "H[{b},{a}] = {} vs finite difference {fd}",
                h.hessian[a * n + b]
            );
        }
    }
    assert!(h.hessian.iter().filter(|x| x.abs() > 1e-6).count() >= n * n - 1);
}

/// A shared parameter equals the chain rule over separate ones: `ry(a)`, `rz(−0.5·a)`
/// against `ry(a)`, `rz(b)` at `b = −0.5·a`.
#[test]
fn a_shared_parameter_follows_the_chain_rule() {
    let build = |shared: bool| {
        let mut c = Circuit::new(2, 0);
        c.h(1).unwrap();
        c.ry(Angle::param(0), 0).unwrap();
        c.cx(0, 1).unwrap();
        let second = if shared {
            Angle::Param {
                index: 0,
                coeff: -0.5,
            }
        } else {
            Angle::param(1)
        };
        c.rz(second, 1).unwrap();
        c.rx(Angle::param(0), 1).unwrap();
        c
    };
    let o = obs(&[("XZ", 0.7), ("YY", -0.4), ("ZI", 0.5)]);
    let a = 0.63;
    let shared = hessian(&build(true), &o, &[a]).unwrap().hessian[0];
    let split = hessian(&build(false), &o, &[a, -0.5 * a]).unwrap().hessian;
    let expected = split[0] - 0.5 * (split[1] + split[2]) + 0.25 * split[3];
    assert!(
        (shared - expected).abs() < ANALYTIC_TOL,
        "{shared} vs {expected}"
    );

    let shared = metric_tensor(&build(true), &[a]).unwrap()[0];
    let split = metric_tensor(&build(false), &[a, -0.5 * a]).unwrap();
    let expected = split[0] - 0.5 * (split[1] + split[2]) + 0.25 * split[3];
    assert!(
        (shared - expected).abs() < ANALYTIC_TOL,
        "{shared} vs {expected}"
    );
}

#[test]
fn unused_parameters_get_zero_rows() {
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(1), 0).unwrap();
    let h = hessian(&c, &obs(&[("Z", 1.0)]), &[0.3, 0.5]).unwrap();
    assert_eq!(h.hessian[0], 0.0);
    assert_eq!(h.hessian[1], 0.0);
    assert_eq!(h.hessian[2], 0.0);
    assert!(h.hessian[3] != 0.0);
    let g = metric_tensor(&c, &[0.3, 0.5]).unwrap();
    assert_eq!(&g[..3], &[0.0, 0.0, 0.0]);
    assert!((g[3] - 0.25).abs() < ANALYTIC_TOL);
}

#[test]
fn ry_then_rz_metric() {
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0).unwrap();
    c.rz(Angle::param(1), 0).unwrap();
    for theta in [0.2_f64, 1.1, -2.4] {
        let g = metric_tensor(&c, &[theta, 0.9]).unwrap();
        let expected = [0.25, 0.0, 0.0, theta.sin().powi(2) / 4.0];
        for (got, want) in g.iter().zip(expected) {
            assert!((got - want).abs() < ANALYTIC_TOL, "θ = {theta}: {g:?}");
        }
    }
}

/// After `h`, `Rx(θ)` only adds a phase: the overlap term and the phase term cancel.
#[test]
fn a_phase_only_rotation_has_zero_metric() {
    let mut c = Circuit::new(1, 0);
    c.h(0).unwrap();
    c.rx(Angle::param(0), 0).unwrap();
    let g = metric_tensor(&c, &[0.8]).unwrap();
    assert!(g[0].abs() < ANALYTIC_TOL, "{g:?}");
}

#[test]
fn metric_is_symmetric_psd_and_matches_the_fidelity_hessian() {
    let c = rich_circuit();
    let g = metric_tensor(&c, &RICH_VALUES).unwrap();
    let n = RICH_VALUES.len();
    let state = |v: &[f64]| {
        StateVector::from_circuit(&c.bind(v).unwrap())
            .unwrap()
            .amplitudes()
            .to_vec()
    };
    let psi = state(&RICH_VALUES);
    let fidelity = |delta: &[f64]| {
        let v: Vec<f64> = RICH_VALUES.iter().zip(delta).map(|(a, d)| a + d).collect();
        let phi = state(&v);
        let overlap = psi
            .iter()
            .zip(&phi)
            .fold(num_complex::Complex64::new(0.0, 0.0), |acc, (a, b)| {
                acc + a.conj() * b
            });
        overlap.norm_sqr()
    };
    let eps = 1e-4;
    for a in 0..n {
        for b in 0..n {
            assert_eq!(g[a * n + b], g[b * n + a]);
            let f = |sa: f64, sb: f64| {
                let mut d = vec![0.0; n];
                d[a] += sa * eps;
                d[b] += sb * eps;
                fidelity(&d)
            };
            let fd =
                (f(1.0, 1.0) - f(1.0, -1.0) - f(-1.0, 1.0) + f(-1.0, -1.0)) / (4.0 * eps * eps);
            assert!(
                (fd + 2.0 * g[a * n + b]).abs() < 1e-6,
                "g[{a},{b}] = {} vs fidelity Hessian {fd}",
                g[a * n + b]
            );
        }
    }
    // Positive semidefinite: a tiny shift makes it factor.
    let r = natural_gradient(&c, &rich_observable(), &RICH_VALUES, 1e-9);
    assert!(r.is_ok(), "{r:?}");
}

#[test]
fn natural_gradient_solves_the_regularised_system() {
    let c = rich_circuit();
    let o = rich_observable();
    let eps = 0.05;
    let r = natural_gradient(&c, &o, &RICH_VALUES, eps).unwrap();
    let n = RICH_VALUES.len();
    assert_eq!(r.metric, metric_tensor(&c, &RICH_VALUES).unwrap());
    assert_eq!(r.gradient, gradient(&c, &o, &RICH_VALUES).unwrap().gradient);
    for i in 0..n {
        let lhs: f64 = (0..n)
            .map(|j| (r.metric[i * n + j] + if i == j { eps } else { 0.0 }) * r.direction[j])
            .sum();
        assert!((lhs - r.gradient[i]).abs() < ANALYTIC_TOL, "row {i}");
    }
}

#[test]
fn a_redundant_parameter_needs_regularisation() {
    // ry(a)·ry(b) on one qubit depends on a + b only: g is singular.
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0).unwrap();
    c.ry(Angle::param(1), 0).unwrap();
    let z = obs(&[("Z", 1.0)]);
    assert_eq!(
        natural_gradient(&c, &z, &[0.3, 0.4], 0.0),
        Err(SimError::NotPositiveDefinite { pivot: 1 })
    );
    let r = natural_gradient(&c, &z, &[0.3, 0.4], 0.1).unwrap();
    assert!(r.direction.iter().all(|x| x.is_finite()));
    for bad in [-1e-3, f64::NAN, f64::INFINITY] {
        assert_eq!(
            natural_gradient(&c, &z, &[0.3, 0.4], bad),
            Err(SimError::InvalidRegularization)
        );
    }
}

#[test]
fn exact_and_shot_hessians_agree_within_five_sigma() {
    let c = rich_circuit();
    let o = rich_observable();
    let exact = hessian(&c, &o, &RICH_VALUES).unwrap().hessian;
    let backend = StateVectorBackend::default();
    let shots = 20_000;
    let options = EstimateOptions::default();
    let est = parameter_shift_hessian(&backend, &c, &o, &RICH_VALUES, shots, 23, options).unwrap();
    for (i, ((&h, &se), &e)) in est
        .hessian
        .iter()
        .zip(&est.std_errors)
        .zip(&exact)
        .enumerate()
    {
        assert!(se > 0.0 && se.is_finite(), "entry {i}: std error {se}");
        assert!(
            (h - e).abs() <= 5.0 * se,
            "entry {i}: {h} vs {e} (σ = {se})"
        );
    }
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(est.hessian[a * 3 + b], est.hessian[b * 3 + a]);
        }
    }
    // Same seed, same result.
    let again =
        parameter_shift_hessian(&backend, &c, &o, &RICH_VALUES, shots, 23, options).unwrap();
    assert_eq!(again, est);
}

#[test]
fn errors_match_the_gradient_functions() {
    let mut c = Circuit::new(1, 1);
    c.ry(Angle::param(0), 0).unwrap();
    let z = obs(&[("Z", 1.0)]);
    assert!(matches!(
        hessian(&c, &z, &[0.1, 0.2]),
        Err(SimError::InvalidParameters(
            IrError::ParamCountMismatch { .. }
        ))
    ));
    assert!(matches!(
        metric_tensor(&c, &[]),
        Err(SimError::InvalidParameters(
            IrError::ParamCountMismatch { .. }
        ))
    ));
    c.measure(0, 0).unwrap();
    assert_eq!(hessian(&c, &z, &[0.1]), Err(SimError::NonUnitaryCircuit));
    assert_eq!(metric_tensor(&c, &[0.1]), Err(SimError::NonUnitaryCircuit));
    let backend = StateVectorBackend::default();
    assert!(matches!(
        parameter_shift_hessian(&backend, &c, &z, &[0.1], 10, 0, EstimateOptions::default()),
        Err(EstimateError::Sim(SimError::NonUnitaryCircuit))
    ));
}

/// The Hessian with respect to a parametric Trotter time: `⟨O⟩(t)` of the first-order
/// formula on commuting terms is exact, so it equals the analytic second derivative.
#[test]
fn hessian_with_respect_to_the_trotter_time() {
    // H = 0.6·ZI + 0.4·IZ on |++⟩: ⟨XX⟩(t) = cos(1.2 t)·cos(0.8 t).
    let h_obs = obs(&[("ZI", 0.6), ("IZ", 0.4)]);
    let evo =
        qcore_algo::trotter(&h_obs, Angle::param(0), 1, qcore_algo::TrotterOrder::First).unwrap();
    let mut c = Circuit::new(2, 0);
    c.h(0).unwrap();
    c.h(1).unwrap();
    for op in evo.ops() {
        c.push(op.clone()).unwrap();
    }
    let xx = obs(&[("XX", 1.0)]);
    for t in [0.0, 0.35, 1.4] {
        let h = hessian(&c, &xx, &[t]).unwrap();
        let (a, b) = (1.2_f64, 0.8_f64);
        let expected = -(a * a + b * b) * (a * t).cos() * (b * t).cos()
            + 2.0 * a * b * (a * t).sin() * (b * t).sin();
        assert!((h.value - (a * t).cos() * (b * t).cos()).abs() < ANALYTIC_TOL);
        assert!((h.hessian[0] - expected).abs() < ANALYTIC_TOL, "t = {t}");
    }
}
