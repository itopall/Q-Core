//! Box-bound projection tests for M22 (`docs/optimizer-extensions.md`, D1 & D3)
//! and bitwise regression checks for M14 default runs.

use qcore_rt::optimize::{
    Adam, Bounds, Evaluation, GradientDescent, Lbfgs, OptimizeError, OptimizeResult, Optimizer,
    Spsa, StopReason,
};
use std::convert::Infallible;

/// `f(x) = ½ Σ cᵢ xᵢ²`, gradient `cᵢ xᵢ` (same as `tests/optimize.rs`).
fn quadratic(c: Vec<f64>) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x| {
        let value = 0.5 * x.iter().zip(&c).map(|(v, c)| c * v * v).sum::<f64>();
        let gradient = x.iter().zip(&c).map(|(v, c)| c * v).collect();
        Ok(Evaluation::with_gradient(value, gradient))
    }
}

/// `f(x) = Σ cᵢ (xᵢ − tᵢ)²`, gradient `2 cᵢ (xᵢ − tᵢ)`, asserting every call stays in `bounds`.
fn bounded_shifted_quadratic(
    c: Vec<f64>,
    target: Vec<f64>,
    bounds: Bounds,
) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x| {
        assert_in_bounds(x, &bounds);
        let value = x
            .iter()
            .zip(&c)
            .zip(&target)
            .map(|((v, c), t)| c * (v - t).powi(2))
            .sum();
        let gradient = x
            .iter()
            .zip(&c)
            .zip(&target)
            .map(|((v, c), t)| 2.0 * c * (v - t))
            .collect();
        Ok(Evaluation::with_gradient(value, gradient))
    }
}

fn rosenbrock(x: &[f64]) -> Result<Evaluation, Infallible> {
    let (a, b) = (x[0], x[1]);
    let value = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
    let gradient = vec![
        -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
        200.0 * (b - a * a),
    ];
    Ok(Evaluation::with_gradient(value, gradient))
}

fn assert_in_bounds(x: &[f64], bounds: &Bounds) {
    assert_eq!(x.len(), bounds.len());
    for (i, (&v, (&lo, &hi))) in x
        .iter()
        .zip(bounds.lower().iter().zip(bounds.upper()))
        .enumerate()
    {
        assert!(
            v >= lo && v <= hi,
            "component {i} = {v} left bounds [{lo}, {hi}]"
        );
    }
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol, "{a:?} vs {b:?} (tol {tol})");
    }
}

// --- Separable quadratics on a face and on a corner --------------------------

#[test]
fn separable_quadratics_on_face_and_corner() {
    let box_bounds = Bounds::new(&[(Some(-1.0), Some(1.0)), (Some(-1.0), Some(1.0))]).unwrap();
    // Face minimum at (1.0, 0.3); corner minimum at (1.0, -1.0).
    let cases = [
        (vec![1.0, 2.0], vec![1.5, 0.3], vec![1.0, 0.3]),
        (vec![1.0, 2.0], vec![1.5, -1.5], vec![1.0, -1.0]),
    ];

    for (c, target, expected) in cases {
        let gd = GradientDescent {
            learning_rate: 0.1,
            momentum: 0.5,
            max_iterations: 2000,
            gradient_tolerance: 1e-10,
            bounds: Some(box_bounds.clone()),
            ..Default::default()
        };
        let mut cost = bounded_shifted_quadratic(c.clone(), target.clone(), box_bounds.clone());
        let r_gd = gd.minimize(&mut cost, &[0.0, 0.0]).unwrap();
        assert_eq!(r_gd.reason, StopReason::GradientTolerance);
        assert!(r_gd.converged);
        close(&r_gd.x, &expected, 1e-6);

        let adam = Adam {
            learning_rate: 0.05,
            max_iterations: 5000,
            gradient_tolerance: 1e-10,
            bounds: Some(box_bounds.clone()),
            ..Default::default()
        };
        let mut cost = bounded_shifted_quadratic(c.clone(), target.clone(), box_bounds.clone());
        let r_adam = adam.minimize(&mut cost, &[0.0, 0.0]).unwrap();
        assert_eq!(r_adam.reason, StopReason::GradientTolerance);
        assert!(r_adam.converged);
        close(&r_adam.x, &expected, 1e-6);

        let spsa = Spsa {
            a: 0.4,
            c: 0.02,
            big_a: 5.0,
            alpha: 1.0,
            max_iterations: 20_000,
            seed: 7,
            bounds: Some(box_bounds.clone()),
            ..Default::default()
        };
        let mut cost = bounded_shifted_quadratic(c, target, box_bounds.clone());
        let r_spsa = spsa.minimize(&mut cost, &[0.0, 0.0]).unwrap();
        assert_in_bounds(&r_spsa.x, &box_bounds);
        close(&r_spsa.x, &expected, 1e-3);
    }
}

#[test]
fn open_sides_and_fixed_parameter_bounds() {
    // Open lower bound on x0, fixed x1 = 0.5 (lower == upper).
    let bounds = Bounds::new(&[(None, Some(1.0)), (Some(0.5), Some(0.5))]).unwrap();
    assert_eq!(bounds.lower(), &[f64::NEG_INFINITY, 0.5]);
    assert_eq!(bounds.upper(), &[1.0, 0.5]);
    assert_eq!(bounds.len(), 2);
    assert!(!bounds.is_empty());

    let gd = GradientDescent {
        learning_rate: 0.1,
        max_iterations: 1000,
        gradient_tolerance: 1e-10,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0, 2.0], vec![-3.0, 4.0], bounds.clone());
    let r = gd.minimize(&mut cost, &[0.0, 0.5]).unwrap();
    assert_eq!(r.reason, StopReason::GradientTolerance);
    close(&r.x, &[-3.0, 0.5], 1e-6);
}

// --- Non-separable quadratic with face minimum & projected gradient ----------

#[test]
fn non_separable_quadratic_stops_on_projected_gradient() {
    // f(x0, x1) = (x0 - 2)^2 + 2 x1^2 + x0 x1.
    // g = (2(x0 - 2) + x1, 4 x1 + x0).
    // On [-1, 1] x [-2, 2], the unique box minimum is at (1.0, -0.25),
    // where raw g = (-2.25, 0.0) and projected g = (0.0, 0.0).
    let bounds = Bounds::new(&[(Some(-1.0), Some(1.0)), (Some(-2.0), Some(2.0))]).unwrap();
    let expected = [1.0, -0.25];
    let tol = 1e-8;

    let make_cost = |b: Bounds| {
        move |x: &[f64]| {
            assert_in_bounds(x, &b);
            let (x0, x1) = (x[0], x[1]);
            let value = (x0 - 2.0).powi(2) + 2.0 * x1 * x1 + x0 * x1;
            let gradient = vec![2.0 * (x0 - 2.0) + x1, 4.0 * x1 + x0];
            Ok::<_, Infallible>(Evaluation::with_gradient(value, gradient))
        }
    };

    let projected_norm = |x: &[f64]| {
        let g = [2.0 * (x[0] - 2.0) + x[1], 4.0 * x[1] + x[0]];
        let mut m = 0.0f64;
        for i in 0..2 {
            let pg = if (x[i] == bounds.lower()[i] && g[i] > 0.0)
                || (x[i] == bounds.upper()[i] && g[i] < 0.0)
            {
                0.0
            } else {
                g[i]
            };
            m = m.max(pg.abs());
        }
        m
    };

    let gd = GradientDescent {
        learning_rate: 0.1,
        momentum: 0.3,
        max_iterations: 2000,
        gradient_tolerance: tol,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = make_cost(bounds.clone());
    let r_gd = gd.minimize(&mut cost, &[0.0, 1.0]).unwrap();
    assert_eq!(r_gd.reason, StopReason::GradientTolerance);
    assert!(r_gd.converged);
    close(&r_gd.x, &expected, 1e-6);
    let pg_gd = projected_norm(&r_gd.x);
    assert!(pg_gd <= tol, "projected norm {pg_gd} > {tol}");
    assert_eq!(r_gd.history.last().unwrap().gradient_norm, Some(pg_gd));

    let adam = Adam {
        learning_rate: 0.05,
        max_iterations: 5000,
        gradient_tolerance: tol,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = make_cost(bounds.clone());
    let r_adam = adam.minimize(&mut cost, &[0.0, 1.0]).unwrap();
    assert_eq!(r_adam.reason, StopReason::GradientTolerance);
    assert!(r_adam.converged);
    close(&r_adam.x, &expected, 1e-6);
    let pg_adam = projected_norm(&r_adam.x);
    assert!(pg_adam <= tol, "projected norm {pg_adam} > {tol}");
    assert_eq!(r_adam.history.last().unwrap().gradient_norm, Some(pg_adam));
}

// --- Every evaluated point stays inside the box ------------------------------

#[test]
fn all_evaluated_points_stay_inside_box_next_to_wall() {
    // Start directly on a corner with large step/perturbation sizes so unclipped
    // steps and SPSA +/- perturbations would leave the box immediately.
    let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]).unwrap();

    let gd = GradientDescent {
        learning_rate: 2.0,
        momentum: 0.8,
        max_iterations: 20,
        gradient_tolerance: 0.0,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0, 1.0], vec![5.0, -5.0], bounds.clone());
    let r_gd = gd.minimize(&mut cost, &[1.0, 0.0]).unwrap();
    assert_in_bounds(&r_gd.x, &bounds);

    let adam = Adam {
        learning_rate: 1.0,
        max_iterations: 20,
        gradient_tolerance: 0.0,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0, 1.0], vec![5.0, -5.0], bounds.clone());
    let r_adam = adam.minimize(&mut cost, &[1.0, 0.0]).unwrap();
    assert_in_bounds(&r_adam.x, &bounds);

    let spsa = Spsa {
        a: 1.0,
        c: 0.5,
        max_iterations: 30,
        seed: 11,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0, 1.0], vec![5.0, -5.0], bounds.clone());
    let r_spsa = spsa.minimize(&mut cost, &[1.0, 0.0]).unwrap();
    assert_in_bounds(&r_spsa.x, &bounds);
}

// --- Error handling ----------------------------------------------------------

#[test]
fn invalid_bounds_and_out_of_box_starts_are_rejected() {
    assert!(Bounds::new(&[(Some(f64::NAN), Some(1.0))]).is_err());
    assert!(Bounds::new(&[(Some(0.0), Some(f64::NAN))]).is_err());
    assert!(Bounds::new(&[(Some(2.0), Some(1.0))]).is_err());
    assert!(Bounds::new(&[]).unwrap().is_empty());

    let wrong_len = Bounds::new(&[(Some(0.0), Some(1.0))]).unwrap();
    let unit_box = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(0.0), Some(1.0))]).unwrap();

    for (bounds, start) in [
        (wrong_len, [0.5, 0.5]),
        (unit_box.clone(), [-0.1, 0.5]),
        (unit_box, [0.5, 1.1]),
    ] {
        let mut calls = 0usize;
        let mut counting_cost = |x: &[f64]| {
            calls += 1;
            Ok::<_, Infallible>(Evaluation::with_gradient(0.0, vec![0.0; x.len()]))
        };

        let gd = GradientDescent {
            bounds: Some(bounds.clone()),
            ..Default::default()
        };
        assert!(matches!(
            gd.minimize(&mut counting_cost, &start),
            Err(OptimizeError::InvalidOptions(_))
        ));

        let adam = Adam {
            bounds: Some(bounds.clone()),
            ..Default::default()
        };
        assert!(matches!(
            adam.minimize(&mut counting_cost, &start),
            Err(OptimizeError::InvalidOptions(_))
        ));

        let spsa = Spsa {
            bounds: Some(bounds),
            ..Default::default()
        };
        assert!(matches!(
            spsa.minimize(&mut counting_cost, &start),
            Err(OptimizeError::InvalidOptions(_))
        ));

        assert_eq!(calls, 0, "cost must not be called when validation fails");
    }
}

// --- Mutation-sensitive tests ------------------------------------------------

#[test]
fn momentum_resets_velocity_to_clipped_step_at_wall() {
    // 1-D quadratic f(x) = 5 (x - 0.2)^2, g(x) = 10 (x - 0.2), bounds [0, 10],
    // start = 0.5, lr = 0.2, momentum = 0.5.
    //
    // Step 0: x0 = 0.5, v0 = 0, g0 = 3.0
    //   v_raw = -0.6, x_raw = -0.1 -> x1 = clip(-0.1) = 0.0
    //   v1 = x1 - x0 = -0.5 (without reset, v1 would stay -0.6).
    // Step 1: x1 = 0.0, g1 = -2.0
    //   v2 = 0.5 * (-0.5) - 0.2 * (-2.0) = +0.15 -> x2 = 0.15
    //   (without reset, v2 = 0.5 * (-0.6) + 0.4 = +0.10 -> x2 = 0.10).
    // Step 2: x2 = 0.15, g2 = -0.5
    //   v3 = 0.5 * 0.15 - 0.2 * (-0.5) = 0.175 -> x3 = 0.325
    //   (without reset, x3 = 0.35).
    let bounds = Bounds::new(&[(Some(0.0), Some(10.0))]).unwrap();
    let expected = [(1, 0.0), (2, 0.15), (3, 0.325)];

    for (iters, want_x) in expected {
        let gd = GradientDescent {
            learning_rate: 0.2,
            momentum: 0.5,
            max_iterations: iters,
            gradient_tolerance: 0.0,
            bounds: Some(bounds.clone()),
            ..Default::default()
        };
        let mut cost = bounded_shifted_quadratic(vec![5.0], vec![0.2], bounds.clone());
        let r = gd.minimize(&mut cost, &[0.5]).unwrap();
        close(&r.x, &[want_x], 1e-14);
    }
}

#[test]
fn stop_test_uses_projected_gradient_not_raw() {
    // f(x) = (x - 3)^2 on [0, 1]: at x = 1, raw gradient is -4 (large),
    // but projected gradient is 0. Both GradientDescent and Adam must stop on
    // GradientTolerance well before max_iterations.
    let bounds = Bounds::new(&[(Some(0.0), Some(1.0))]).unwrap();

    let gd = GradientDescent {
        learning_rate: 0.2,
        max_iterations: 50,
        gradient_tolerance: 1e-8,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0], vec![3.0], bounds.clone());
    let r_gd = gd.minimize(&mut cost, &[0.5]).unwrap();
    assert_eq!(r_gd.reason, StopReason::GradientTolerance);
    assert!(r_gd.converged);
    assert!(r_gd.iterations < 50, "iterations = {}", r_gd.iterations);
    assert_eq!(r_gd.history.last().unwrap().gradient_norm, Some(0.0));

    let adam = Adam {
        learning_rate: 0.2,
        max_iterations: 50,
        gradient_tolerance: 1e-8,
        bounds: Some(bounds.clone()),
        ..Default::default()
    };
    let mut cost = bounded_shifted_quadratic(vec![1.0], vec![3.0], bounds.clone());
    let r_adam = adam.minimize(&mut cost, &[0.5]).unwrap();
    assert_eq!(r_adam.reason, StopReason::GradientTolerance);
    assert!(r_adam.converged);
    assert!(r_adam.iterations < 50, "iterations = {}", r_adam.iterations);
    assert_eq!(r_adam.history.last().unwrap().gradient_norm, Some(0.0));
}

// --- M14 bitwise unchanged check ---------------------------------------------

fn assert_bitwise(
    result: &OptimizeResult,
    expected_evals: usize,
    expected_x: &[u64],
    expected_value: u64,
    expected_history_values: &[u64],
    expected_history_gnorms: &[Option<u64>],
) {
    assert_eq!(result.evaluations, expected_evals);
    let x_bits: Vec<u64> = result.x.iter().map(|v| v.to_bits()).collect();
    assert_eq!(x_bits, expected_x);
    assert_eq!(result.value.to_bits(), expected_value);
    let hv_bits: Vec<u64> = result.history.iter().map(|s| s.value.to_bits()).collect();
    assert_eq!(hv_bits, expected_history_values);
    let hg_bits: Vec<Option<u64>> = result
        .history
        .iter()
        .map(|s| s.gradient_norm.map(f64::to_bits))
        .collect();
    assert_eq!(hg_bits, expected_history_gnorms);
}

#[test]
fn m14_runs_unchanged_bitwise() {
    // Constants pinned on commit 5daef44afb4116ddaedd6eb970feeac63bd202de before M22 bounds changes.
    let gd = GradientDescent {
        momentum: 0.5,
        max_iterations: 5,
        ..Default::default()
    };
    let r_gd = gd
        .minimize(&mut quadratic(vec![1.0, 4.0]), &[1.0, 2.0])
        .unwrap();
    assert_bitwise(
        &r_gd,
        6,
        &[0x3fd752fc2656abde, 0xbfd6887a8d64d7f0],
        0x3fd41df700bad678,
        &[
            0x4021000000000000,
            0x400a47ae147ae148,
            0x3fdf972474538ef2,
            0x3fd3efb6dca07f67,
            0x3fdf564201015cca,
            0x3fd41df700bad678,
        ],
        &[
            Some(0x4020000000000000),
            Some(0x4013333333333333),
            Some(0x3ff47ae147ae147a),
            Some(0x3fefbe76c8b43958),
            Some(0x3ffbb2fec56d5cfa),
            Some(0x3ff6887a8d64d7f0),
        ],
    );

    let adam = Adam {
        max_iterations: 5,
        ..Default::default()
    };
    let r_adam = adam.minimize(&mut rosenbrock, &[-1.2, 1.0]).unwrap();
    assert_bitwise(
        &r_adam,
        6,
        &[0xbff0018cd784bea0, 0x3ff3295e6fecc9a0],
        0x401f8140385e5d37,
        &[
            0x4038333333333332,
            0x402818a3d70f7b9c,
            0x40171c73bb502e22,
            0x40111d5e98c20f48,
            0x4016cb42ea2ece5b,
            0x401f8140385e5d37,
        ],
        &[
            Some(0x406af33333333333),
            Some(0x406034cccccfa8a3),
            Some(0x404bcc1a41c48ca0),
            Some(0x4010f4ca39a5da1f),
            Some(0x4047e4fa3073c282),
            Some(0x4052b108973cc7ae),
        ],
    );

    let lbfgs = Lbfgs {
        max_iterations: 5,
        ..Default::default()
    };
    let r_lbfgs = lbfgs.minimize(&mut rosenbrock, &[-1.2, 1.0]).unwrap();
    assert_bitwise(
        &r_lbfgs,
        8,
        &[0xbff03056d5444483, 0x3ff0a82782b99bee],
        0x40104f2af2a773b9,
        &[
            0x4038333333333332,
            0x40194936117b3c7c,
            0x4010c8e6f650d4ae,
            0x401075ad417b7071,
            0x40107239db838ebb,
            0x40104f2af2a773b9,
        ],
        &[
            Some(0x406af33333333333),
            Some(0x404c5434760236af),
            Some(0x402532b65d3b64c7),
            Some(0x3ffa13b4ebda1e82),
            Some(0x3ff7ddcbc5ac38f8),
            Some(0x400bb28c373e7dd0),
        ],
    );

    let spsa = Spsa {
        max_iterations: 5,
        ..Default::default()
    };
    let r_spsa = spsa
        .minimize(&mut quadratic(vec![1.0, 4.0]), &[1.0, 2.0])
        .unwrap();
    assert_bitwise(
        &r_spsa,
        11,
        &[0x3fdd668e9a37b270, 0x3fe7b62269a0bf9e],
        0x3ff34210d1df12ea,
        &[
            0x40210ccccccccccd,
            0x401498185928a0ae,
            0x400a20e7afd372e1,
            0x4003162189148b7c,
            0x3ffdcb7da763b1d6,
            0x3ff34210d1df12ea,
        ],
        &[None, None, None, None, None, None],
    );
}
