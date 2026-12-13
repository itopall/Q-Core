//! Analytic and behavioural tests for [`qcore_rt::gradient`] (adjoint
//! differentiation) and [`qcore_rt::parameter_shift`] (`docs/variational.md`,
//! D1–D3, #183).

use qcore_ir::{Angle, Circuit, IrError, Observable};
use qcore_rt::{expectation, gradient, parameter_shift, EstimateError, EstimateOptions};
use qcore_sim::{NoiseModel, PauliChannel, SimError, StateVectorBackend};
use std::f64::consts::PI;

const ANALYTIC_TOL: f64 = 1e-12;
const FD_STEP: f64 = 1e-6;
const FD_TOL: f64 = 1e-7;

/// Central finite difference of `expectation(circuit.bind(values), obs)` at step `FD_STEP`.
fn finite_difference(circuit: &Circuit, obs: &Observable, values: &[f64]) -> Vec<f64> {
    let mut grad = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let mut plus = values.to_vec();
        let mut minus = values.to_vec();
        plus[i] += FD_STEP;
        minus[i] -= FD_STEP;
        let e_plus = expectation(&circuit.bind(&plus).unwrap(), obs).unwrap();
        let e_minus = expectation(&circuit.bind(&minus).unwrap(), obs).unwrap();
        grad.push((e_plus - e_minus) / (2.0 * FD_STEP));
    }
    grad
}

#[test]
fn ry_on_zero_analytic() {
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0).unwrap();
    let z = Observable::from_labels(&[("Z", 1.0)]).unwrap();

    for theta in [0.0, 0.25, 0.9, -1.7, PI, 2.3] {
        let g = gradient(&c, &z, &[theta]).unwrap();
        let expected_val = theta.cos();
        let expected_grad = -theta.sin();
        assert!(
            (g.value - expected_val).abs() < ANALYTIC_TOL,
            "theta={theta}: value {} vs {expected_val}",
            g.value
        );
        assert!(
            (g.gradient[0] - expected_grad).abs() < ANALYTIC_TOL,
            "theta={theta}: grad {} vs {expected_grad}",
            g.gradient[0]
        );
    }
}

#[test]
fn shared_parameter_and_negative_half_coeff_closed_form_and_fd() {
    // Circuit: ry(a) q0; rx(-0.5 * a) q0 on |0⟩, observable Z.
    // Bloch vector after Ry(a)|0⟩ is (sin a, 0, cos a).
    // Rx(b) rotates around X, giving z' = cos(a) * cos(b).
    // With b = -0.5 * a:
    //   ⟨Z⟩ = cos(a) * cos(0.5 * a)
    //   d⟨Z⟩/da = -sin(a) * cos(0.5 * a) - 0.5 * cos(a) * sin(0.5 * a).
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .rx(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            0,
        )
        .unwrap();
    let z = Observable::from_labels(&[("Z", 1.0)]).unwrap();

    for a in [0.3, -0.8, 1.4, 2.1] {
        let g = gradient(&c, &z, &[a]).unwrap();
        let expected_val = a.cos() * (0.5 * a).cos();
        let expected_grad = -a.sin() * (0.5 * a).cos() - 0.5 * a.cos() * (0.5 * a).sin();
        assert!(
            (g.value - expected_val).abs() < ANALYTIC_TOL,
            "a={a}: value {} vs {expected_val}",
            g.value
        );
        assert!(
            (g.gradient[0] - expected_grad).abs() < ANALYTIC_TOL,
            "a={a}: grad {} vs {expected_grad}",
            g.gradient[0]
        );

        let fd = finite_difference(&c, &z, &[a]);
        assert!(
            (g.gradient[0] - fd[0]).abs() < FD_TOL,
            "a={a}: grad {} vs fd {}",
            g.gradient[0],
            fd[0]
        );
    }

    // Also check a two-occurrence parameter with unit coeff (`ry(a); rx(a)`) and a second
    // parameter with coeff -0.5 against finite differences.
    let mut c2 = Circuit::new(2, 0);
    c2.ry(Angle::param(0), 0)
        .unwrap()
        .rx(Angle::param(0), 0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .ry(
            Angle::Param {
                index: 1,
                coeff: -0.5,
            },
            1,
        )
        .unwrap()
        .rz(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            1,
        )
        .unwrap();
    let obs = Observable::from_labels(&[("ZZ", 0.7), ("XY", -0.4), ("IZ", 0.5)]).unwrap();
    let values = [0.65, -1.1];
    let g = gradient(&c2, &obs, &values).unwrap();
    let fd = finite_difference(&c2, &obs, &values);
    for i in 0..values.len() {
        assert!(
            (g.gradient[i] - fd[i]).abs() < FD_TOL,
            "param {i}: grad {} vs fd {}",
            g.gradient[i],
            fd[i]
        );
    }
}

#[test]
fn phase_cp_and_mcp_gradients_match_finite_differences() {
    let mut c = Circuit::new(3, 0);
    c.h(0)
        .unwrap()
        .h(1)
        .unwrap()
        .h(2)
        .unwrap()
        .p(Angle::param(0), 0)
        .unwrap()
        .cp(Angle::param(1), 0, 1)
        .unwrap()
        .mcp(Angle::param(2), &[0, 1, 2])
        .unwrap()
        .p(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            2,
        )
        .unwrap();

    // Non-diagonal observables so diagonal phase gates produce non-zero gradients.
    let obs = Observable::from_labels(&[("XXX", 1.0), ("XYI", -0.6), ("IZX", 0.4)]).unwrap();
    let values = [0.45, -0.9, 1.25];

    let g = gradient(&c, &obs, &values).unwrap();
    let fd = finite_difference(&c, &obs, &values);

    for i in 0..values.len() {
        assert!(
            g.gradient[i].abs() > 1e-3,
            "param {i} gradient should be non-trivial, got {}",
            g.gradient[i]
        );
        assert!(
            (g.gradient[i] - fd[i]).abs() < FD_TOL,
            "param {i}: grad {} vs fd {}",
            g.gradient[i],
            fd[i]
        );
    }
}

#[test]
fn unused_parameter_index_has_exact_zero_gradient() {
    // Only parameter 1 is referenced, so num_params is 2 and parameter 0 is unused.
    let mut c = Circuit::new(1, 0);
    c.ry(Angle::param(1), 0).unwrap();
    assert_eq!(c.num_params(), 2);

    let z = Observable::from_labels(&[("Z", 1.0)]).unwrap();
    let values = [1.23, 0.7];

    let g = gradient(&c, &z, &values).unwrap();
    assert_eq!(g.gradient.len(), 2);
    assert_eq!(g.gradient[0], 0.0);
    assert!((g.gradient[1] + values[1].sin()).abs() < ANALYTIC_TOL);

    let backend = StateVectorBackend::default();
    let shift = parameter_shift(
        &backend,
        &c,
        &z,
        &values,
        1_000,
        42,
        EstimateOptions::default(),
    )
    .unwrap();
    assert_eq!(shift.gradient[0], 0.0);
    assert_eq!(shift.std_errors[0], 0.0);
    assert!(shift.std_errors[1] > 0.0);
}

#[test]
fn error_cases_for_adjoint_and_parameter_shift() {
    let mut c = Circuit::new(2, 1);
    c.ry(Angle::param(0), 0).unwrap().cx(0, 1).unwrap();

    let obs_ok = Observable::from_labels(&[("ZZ", 1.0)]).unwrap();
    let obs_wrong_width = Observable::from_labels(&[("Z", 1.0)]).unwrap();

    let mut c_measured = c.clone();
    c_measured.measure(0, 0).unwrap();

    let backend = StateVectorBackend::default();
    let opts = EstimateOptions::default();

    // 1. Wrong number of parameter values.
    assert!(matches!(
        gradient(&c, &obs_ok, &[0.1, 0.2]),
        Err(SimError::InvalidParameters(IrError::ParamCountMismatch {
            expected: 1,
            got: 2
        }))
    ));
    assert!(matches!(
        parameter_shift(&backend, &c, &obs_ok, &[0.1, 0.2], 100, 0, opts),
        Err(EstimateError::Sim(SimError::InvalidParameters(
            IrError::ParamCountMismatch {
                expected: 1,
                got: 2
            }
        )))
    ));

    // 2. NaN parameter value.
    assert!(matches!(
        gradient(&c, &obs_ok, &[f64::NAN]),
        Err(SimError::InvalidParameters(_))
    ));
    assert!(matches!(
        parameter_shift(&backend, &c, &obs_ok, &[f64::NAN], 100, 0, opts),
        Err(EstimateError::Sim(SimError::InvalidParameters(_)))
    ));

    // 3. Measurement in the circuit.
    assert!(matches!(
        gradient(&c_measured, &obs_ok, &[0.3]),
        Err(SimError::NonUnitaryCircuit)
    ));
    assert!(matches!(
        parameter_shift(&backend, &c_measured, &obs_ok, &[0.3], 100, 0, opts),
        Err(EstimateError::Sim(SimError::NonUnitaryCircuit))
    ));

    // 4. Observable width mismatch.
    assert!(matches!(
        gradient(&c, &obs_wrong_width, &[0.3]),
        Err(SimError::ObservableSizeMismatch {
            state: 2,
            observable: 1
        })
    ));
    assert!(matches!(
        parameter_shift(&backend, &c, &obs_wrong_width, &[0.3], 100, 0, opts),
        Err(EstimateError::Sim(SimError::ObservableSizeMismatch {
            state: 2,
            observable: 1
        }))
    ));
}

#[test]
fn gradient_value_matches_expectation_of_bound_circuit() {
    let mut c = Circuit::new(3, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .rx(Angle::param(1), 1)
        .unwrap()
        .h(2)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .cp(Angle::param(2), 1, 2)
        .unwrap()
        .rz(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            2,
        )
        .unwrap()
        .cx(2, 0)
        .unwrap();

    let obs = Observable::from_labels(&[("XYZ", 0.8), ("ZZI", -0.5), ("IXY", 0.3), ("III", 0.2)])
        .unwrap();
    let values = [0.4, -0.7, 1.1];

    let g = gradient(&c, &obs, &values).unwrap();
    let bound = c.bind(&values).unwrap();
    let exp = expectation(&bound, &obs).unwrap();

    assert!(
        (g.value - exp).abs() < ANALYTIC_TOL,
        "gradient value {} vs expectation {exp}",
        g.value
    );
}

#[test]
fn parameter_shift_is_deterministic_per_seed_and_varies_across_seeds() {
    let mut c = Circuit::new(2, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .rx(Angle::param(1), 1)
        .unwrap();
    let obs = Observable::from_labels(&[("ZZ", 1.0), ("XI", -0.5)]).unwrap();
    let values = [0.6, -0.4];
    let backend = StateVectorBackend::default();
    let opts = EstimateOptions::default();

    let a = parameter_shift(&backend, &c, &obs, &values, 2_000, 123, opts).unwrap();
    let b = parameter_shift(&backend, &c, &obs, &values, 2_000, 123, opts).unwrap();
    let d = parameter_shift(&backend, &c, &obs, &values, 2_000, 124, opts).unwrap();

    assert_eq!(a, b);
    assert_ne!(a.gradient, d.gradient);
}

#[test]
fn adjoint_and_parameter_shift_agree_on_entangled_three_qubit_circuit() {
    let mut c = Circuit::new(3, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .ry(Angle::param(1), 1)
        .unwrap()
        .h(2)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .cp(Angle::param(2), 1, 2)
        .unwrap()
        .rz(
            Angle::Param {
                index: 0,
                coeff: 1.5,
            },
            2,
        )
        .unwrap()
        .cx(2, 0)
        .unwrap()
        .rx(
            Angle::Param {
                index: 1,
                coeff: -0.5,
            },
            1,
        )
        .unwrap();

    let obs = Observable::from_labels(&[
        ("XYZ", 0.9),
        ("ZZI", -0.6),
        ("IXZ", 0.5),
        ("YII", -0.4),
        ("III", 0.25),
    ])
    .unwrap();
    let values = [0.52, -0.78, 0.91];

    let exact = gradient(&c, &obs, &values).unwrap();
    let shift = parameter_shift(
        &StateVectorBackend::default(),
        &c,
        &obs,
        &values,
        20_000,
        777,
        EstimateOptions::default(),
    )
    .unwrap();

    assert_eq!(exact.gradient.len(), shift.gradient.len());
    for (i, ((&e, &s), &se)) in exact
        .gradient
        .iter()
        .zip(&shift.gradient)
        .zip(&shift.std_errors)
        .enumerate()
    {
        assert!(se > 0.0 && se.is_finite(), "std_errors[{i}] = {se}");
        let diff = (e - s).abs();
        let bound = 5.0 * se;
        assert!(
            diff <= bound,
            "param {i}: adjoint={e}, shift={s}, diff={diff:e} > 5σ ({bound:e})"
        );
    }
}

#[test]
fn parameter_shift_accepts_noisy_backend() {
    let mut c = Circuit::new(2, 0);
    c.ry(Angle::param(0), 0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .rz(Angle::param(1), 1)
        .unwrap();
    let obs = Observable::from_labels(&[("ZZ", 1.0), ("XX", 0.5)]).unwrap();
    let values = [0.7, -0.5];

    let noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.01).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.02).unwrap())
        .unwrap();
    let backend = StateVectorBackend::default().with_noise(noise);

    let shift = parameter_shift(
        &backend,
        &c,
        &obs,
        &values,
        2_000,
        99,
        EstimateOptions::default(),
    )
    .unwrap();
    assert_eq!(shift.gradient.len(), 2);
    assert_eq!(shift.std_errors.len(), 2);
    for i in 0..2 {
        assert!(
            shift.gradient[i].is_finite(),
            "noisy gradient[{i}] = {}",
            shift.gradient[i]
        );
        assert!(
            shift.std_errors[i].is_finite() && shift.std_errors[i] >= 0.0,
            "noisy std_errors[{i}] = {}",
            shift.std_errors[i]
        );
    }
}

#[test]
fn gradient_with_respect_to_trotter_time_matches_finite_difference() {
    let h =
        Observable::from_labels(&[("XX", 0.5), ("ZI", 0.3), ("IY", -0.2), ("II", 0.7)]).unwrap();
    let obs = Observable::from_labels(&[("ZZ", 0.8), ("XI", -0.6), ("IY", 0.4)]).unwrap();

    let mut c = Circuit::new(2, 0);
    c.ry(0.7, 0)
        .unwrap()
        .rz(0.4, 0)
        .unwrap()
        .h(1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .ry(-0.5, 1)
        .unwrap();

    let evol =
        qcore_algo::trotter(&h, Angle::param(0), 3, qcore_algo::TrotterOrder::Second).unwrap();
    for op in evol.ops() {
        c.push(op.clone()).unwrap();
    }

    let t = [0.6];
    let g = gradient(&c, &obs, &t).unwrap();
    let fd = finite_difference(&c, &obs, &t);

    assert_eq!(g.gradient.len(), 1);
    assert!(
        g.gradient[0].abs() > 1e-3,
        "expected non-trivial Trotter time gradient, got {}",
        g.gradient[0]
    );
    assert!(
        (g.gradient[0] - fd[0]).abs() < FD_TOL,
        "Trotter time gradient {} vs fd {}",
        g.gradient[0],
        fd[0]
    );
}
