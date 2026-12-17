//! M22 SPSA gain calibration and resampling (`docs/optimizer-extensions.md` D5).

use qcore_rt::optimize::{
    Bounds, Evaluation, OptimizeError, OptimizeResult, Optimizer, Spsa, SpsaCalibration,
};
use qcore_sim::SeededRng;
use std::convert::Infallible;

/// `f = ½ Σ cᵢ xᵢ²`, value only.
fn quadratic(c: Vec<f64>) -> impl FnMut(&[f64]) -> Result<Evaluation, Infallible> {
    move |x: &[f64]| {
        let value = 0.5 * x.iter().zip(&c).map(|(v, ci)| ci * v * v).sum::<f64>();
        Ok(Evaluation::value_only(value))
    }
}

/// The ±1 draws SPSA makes, reproduced from the documented stream.
fn draws(rng: &mut SeededRng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
        .collect()
}

fn assert_same_run(a: &OptimizeResult, b: &OptimizeResult) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.x), bits(&b.x));
    assert_eq!(a.value.to_bits(), b.value.to_bits());
    assert_eq!(a.iterations, b.iterations);
    assert_eq!(a.history.len(), b.history.len());
    for (sa, sb) in a.history.iter().zip(&b.history) {
        assert_eq!(sa.iteration, sb.iteration);
        assert_eq!(sa.value.to_bits(), sb.value.to_bits());
        assert_eq!(sa.gradient_norm, sb.gradient_norm);
    }
}

// --- calibration ----------------------------------------------------------------

#[test]
fn one_dimensional_calibration_matches_the_gradient() {
    // On ½k x² the difference f(x + cΔ) − f(x − cΔ) = 2ckxΔ, so every m_j = |kx|.
    for &(k, x0, target, big_a, alpha, seed) in &[
        (3.0, 0.7, 0.1, 10.0, 0.602, 0u64),
        (0.5, -2.0, 0.25, 0.0, 0.602, 7),
        (12.0, 0.03, 0.05, 30.0, 1.0, 99),
    ] {
        let spsa = Spsa {
            big_a,
            alpha,
            calibration: Some(SpsaCalibration {
                target_magnitude: target,
                seed,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut calls = 0;
        let mut cost = |x: &[f64]| {
            calls += 1;
            Ok::<_, Infallible>(Evaluation::value_only(0.5 * k * x[0] * x[0]))
        };
        let calibrated = spsa.calibrated(&mut cost, &[x0]).unwrap();
        let expected = target * (big_a + 1.0_f64).powf(alpha) / (k * x0).abs();
        assert!(
            (calibrated.a - expected).abs() <= 1e-12 * expected.max(1.0),
            "a = {} expected {expected}",
            calibrated.a
        );
        assert_eq!(calls, 2 * SpsaCalibration::default().steps);
        assert!(calibrated.calibration.is_none());
        assert_eq!(calibrated.seed, spsa.seed);
        assert_eq!(calibrated.c, spsa.c);
    }
}

#[test]
fn several_dimensions_recompute_the_mean_from_the_seed_draws() {
    let c = vec![1.0, 4.0, 0.5, 2.0];
    let x0 = [0.3, -0.2, 1.1, 0.6];
    for &(steps, seed) in &[(25usize, 0u64), (7, 3), (1, 42)] {
        let spsa = Spsa {
            calibration: Some(SpsaCalibration {
                steps,
                target_magnitude: 0.1,
                seed,
            }),
            ..Default::default()
        };
        let calibrated = spsa.calibrated(&mut quadratic(c.clone()), &x0).unwrap();

        // m_j = |Σ cᵢ xᵢ Δᵢ| exactly on this quadratic; the draws come from the
        // calibration's own stream.
        let mut rng = SeededRng::new(seed);
        let mut sum = 0.0;
        for _ in 0..steps {
            let delta = draws(&mut rng, x0.len());
            let slope: f64 = c
                .iter()
                .zip(&x0)
                .zip(&delta)
                .map(|((ci, xi), d)| ci * xi * d)
                .sum();
            sum += slope.abs();
        }
        let mean = sum / steps as f64;
        let expected = 0.1 * (10.0_f64 + 1.0).powf(0.602) / mean;
        assert!(
            (calibrated.a - expected).abs() <= 1e-12 * expected.max(1.0),
            "steps {steps} seed {seed}: a = {} expected {expected}",
            calibrated.a
        );
    }
}

#[test]
fn minimize_with_calibration_is_calibrated_then_minimize() {
    let c = vec![1.0, 3.0, 0.5];
    let start = [0.8, -0.6, 0.4];
    let bounds = Bounds::new(&[(Some(-1.0), Some(1.0)), (None, Some(0.0)), (None, None)]).unwrap();
    for (resamplings, bounds) in [(1, None), (2, None), (3, Some(bounds))] {
        let spsa = Spsa {
            max_iterations: 40,
            seed: 11,
            resamplings,
            bounds,
            calibration: Some(SpsaCalibration {
                steps: 9,
                target_magnitude: 0.2,
                seed: 5,
            }),
            ..Default::default()
        };
        let direct = spsa.minimize(&mut quadratic(c.clone()), &start).unwrap();
        let calibrated = spsa.calibrated(&mut quadratic(c.clone()), &start).unwrap();
        let two_step = calibrated
            .minimize(&mut quadratic(c.clone()), &start)
            .unwrap();
        assert_same_run(&direct, &two_step);
        // The calibration's evaluations count but add no history entry.
        assert_eq!(direct.evaluations, two_step.evaluations + 2 * 9);
        assert_eq!(two_step.evaluations, 2 * resamplings * 40 + 1);
        assert_eq!(direct.history.len(), 40 + 1);
    }
}

#[test]
fn calibration_stream_leaves_the_iteration_draws_alone() {
    // Owner decision 4: switching calibration on changes `a`, not the draws. With the
    // calibrated `a` set by hand and no calibration, the run is the same.
    let c = vec![2.0, 1.0];
    let start = [0.5, 0.5];
    for cal_seed in [0, 1, 2] {
        let spsa = Spsa {
            max_iterations: 15,
            calibration: Some(SpsaCalibration {
                seed: cal_seed,
                ..Default::default()
            }),
            ..Default::default()
        };
        let calibrated = spsa.calibrated(&mut quadratic(c.clone()), &start).unwrap();
        let by_hand = Spsa {
            a: calibrated.a,
            max_iterations: 15,
            ..Default::default()
        };
        let a = spsa.minimize(&mut quadratic(c.clone()), &start).unwrap();
        let b = by_hand.minimize(&mut quadratic(c.clone()), &start).unwrap();
        assert_same_run(&a, &b);
    }
}

#[test]
fn calibrated_without_calibration_is_an_unchanged_copy() {
    let spsa = Spsa {
        a: 0.37,
        ..Default::default()
    };
    let mut calls = 0;
    let mut cost = |_: &[f64]| {
        calls += 1;
        Ok::<_, Infallible>(Evaluation::value_only(1.0))
    };
    let copy = spsa.calibrated(&mut cost, &[0.0]).unwrap();
    assert_eq!(calls, 0);
    assert_eq!(copy.a, 0.37);
}

#[test]
fn flat_cost_and_invalid_options_are_rejected() {
    let calibrating = Spsa {
        calibration: Some(SpsaCalibration::default()),
        ..Default::default()
    };
    let mut flat = |_: &[f64]| Ok::<_, Infallible>(Evaluation::value_only(2.5));
    match calibrating.minimize(&mut flat, &[0.1, 0.2]) {
        Err(OptimizeError::InvalidOptions(m)) => assert!(m.contains("calibration"), "{m}"),
        other => panic!("expected InvalidOptions, got {other:?}"),
    }
    match calibrating.calibrated(&mut flat, &[0.1, 0.2]) {
        Err(OptimizeError::InvalidOptions(m)) => assert!(m.contains("calibration"), "{m}"),
        other => panic!("expected InvalidOptions, got {other:?}"),
    }

    let cases = [
        Spsa {
            resamplings: 0,
            ..Default::default()
        },
        Spsa {
            calibration: Some(SpsaCalibration {
                steps: 0,
                ..Default::default()
            }),
            ..Default::default()
        },
        Spsa {
            calibration: Some(SpsaCalibration {
                target_magnitude: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        },
        Spsa {
            calibration: Some(SpsaCalibration {
                target_magnitude: f64::NAN,
                ..Default::default()
            }),
            ..Default::default()
        },
    ];
    for spsa in cases {
        let mut calls = 0;
        let mut cost = |x: &[f64]| {
            calls += 1;
            Ok::<_, Infallible>(Evaluation::value_only(x[0] * x[0]))
        };
        assert!(matches!(
            spsa.minimize(&mut cost, &[1.0]),
            Err(OptimizeError::InvalidOptions(_))
        ));
        assert_eq!(calls, 0, "options are checked before the first evaluation");
    }

    // `a` is replaced by calibration, so an unusable `a` is not an error then.
    let spsa = Spsa {
        a: 0.0,
        max_iterations: 3,
        calibration: Some(SpsaCalibration::default()),
        ..Default::default()
    };
    assert!(spsa
        .minimize(&mut quadratic(vec![1.0]), &[0.5])
        .unwrap()
        .value
        .is_finite());
}

// --- resampling -----------------------------------------------------------------

#[test]
fn resampling_value_is_the_mean_of_the_evaluations_in_order() {
    let r = 3;
    let mut values = Vec::new();
    let mut points = Vec::new();
    let mut cost = |x: &[f64]| {
        let v = (x[0] - 0.2).powi(2) + 3.0 * x[1].powi(2) + 0.1 * x[0] * x[1];
        values.push(v);
        points.push(x.to_vec());
        Ok::<_, Infallible>(Evaluation::value_only(v))
    };
    let spsa = Spsa {
        max_iterations: 6,
        resamplings: r,
        seed: 2,
        ..Default::default()
    };
    let result = spsa.minimize(&mut cost, &[1.0, -1.0]).unwrap();
    assert_eq!(result.evaluations, 2 * r * 6 + 1);
    assert_eq!(values.len(), result.evaluations);
    for (k, step) in result.history.iter().take(6).enumerate() {
        let chunk = &values[2 * r * k..2 * r * (k + 1)];
        let mut sum = chunk[0];
        for v in &chunk[1..] {
            sum += v;
        }
        assert_eq!(step.value.to_bits(), (sum / (2.0 * r as f64)).to_bits());
        // Each pair is x ± c_k Δ⁽ʲ⁾ around the same x, with the draws in order.
        let centre = |j: usize| -> Vec<f64> {
            let (plus, minus) = (&points[2 * r * k + 2 * j], &points[2 * r * k + 2 * j + 1]);
            plus.iter().zip(minus).map(|(p, m)| 0.5 * (p + m)).collect()
        };
        for j in 1..r {
            for (a, b) in centre(j).iter().zip(&centre(0)) {
                assert!((a - b).abs() <= 1e-14);
            }
        }
    }
    // The draws come from the iteration stream in order: Δ⁽¹⁾…Δ⁽ʳ⁾ of iteration 0
    // are the stream's first r·n draws.
    let mut rng = SeededRng::new(2);
    let c_0 = 0.1;
    for j in 0..r {
        let delta = draws(&mut rng, 2);
        let plus = [1.0 + c_0 * delta[0], -1.0 + c_0 * delta[1]];
        let minus = [1.0 - c_0 * delta[0], -1.0 - c_0 * delta[1]];
        assert_eq!(points[2 * j].as_slice(), &plus);
        assert_eq!(points[2 * j + 1].as_slice(), &minus);
    }
}

#[test]
fn resampling_variance_matches_the_analytic_value() {
    // On f = ½ Σ cᵢ xᵢ² the difference is exact, f₊ − f₋ = 2c_k Σ cᵢ xᵢ Δᵢ, so
    // ĝᵢ = cᵢxᵢ + (1/r) Σ_j Σ_{l≠i} c_l x_l Δ_l⁽ʲ⁾ Δᵢ⁽ʲ⁾ with
    // Var(ĝᵢ) = Σ_{l≠i} (c_l x_l)² / r. One iteration from x₀ gives ĝ = (x₀ − x₁)/a₀.
    let c = vec![1.0, 2.0, 3.0];
    let x0 = [0.3, -0.5, 0.8];
    let exact: Vec<f64> = c.iter().zip(&x0).map(|(ci, xi)| ci * xi).collect();
    let spsa_base = Spsa::default();
    let a_0 = spsa_base.a / (spsa_base.big_a + 1.0).powf(spsa_base.alpha);
    let runs = 4000u64;
    for r in [1usize, 4] {
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); c.len()];
        for seed in 0..runs {
            let spsa = Spsa {
                max_iterations: 1,
                resamplings: r,
                seed,
                ..Default::default()
            };
            let result = spsa.minimize(&mut quadratic(c.clone()), &x0).unwrap();
            for i in 0..c.len() {
                samples[i].push((x0[i] - result.x[i]) / a_0);
            }
        }
        for i in 0..c.len() {
            let expected: f64 = (0..c.len())
                .filter(|&l| l != i)
                .map(|l| exact[l] * exact[l])
                .sum::<f64>()
                / r as f64;
            // The mean is known (unbiased estimate), so the variance is the mean
            // square deviation; its standard error comes from the fourth moment.
            let n = runs as f64;
            let dev2: Vec<f64> = samples[i].iter().map(|g| (g - exact[i]).powi(2)).collect();
            let var = dev2.iter().sum::<f64>() / n;
            let m4 = dev2.iter().map(|d| d * d).sum::<f64>() / n;
            let sigma = ((m4 - var * var) / n).sqrt();
            assert!(
                (var - expected).abs() <= 5.0 * sigma,
                "r = {r}, i = {i}: variance {var}, expected {expected} ± {sigma}"
            );
        }
    }
}

#[test]
fn resampling_and_calibration_keep_every_point_inside_the_box() {
    let bounds = Bounds::new(&[(Some(0.0), Some(1.0)), (Some(-0.05), Some(0.05))]).unwrap();
    let (lo, hi) = (bounds.lower().to_vec(), bounds.upper().to_vec());
    let mut cost = |x: &[f64]| {
        for i in 0..2 {
            assert!(x[i] >= lo[i] && x[i] <= hi[i], "x = {x:?} left the box");
        }
        Ok::<_, Infallible>(Evaluation::value_only(
            (x[0] + 2.0).powi(2) + (x[1] - 3.0).powi(2),
        ))
    };
    let spsa = Spsa {
        max_iterations: 60,
        resamplings: 2,
        bounds: Some(bounds),
        calibration: Some(SpsaCalibration::default()),
        ..Default::default()
    };
    let result = spsa.minimize(&mut cost, &[0.02, 0.0]).unwrap();
    // The minimum of the box is its corner (0, 0.05).
    assert!((result.x[0] - 0.0).abs() <= 1e-3, "{:?}", result.x);
    assert!((result.x[1] - 0.05).abs() <= 1e-3, "{:?}", result.x);
}

#[test]
fn single_resampling_is_the_default_run() {
    let c = vec![1.0, 4.0];
    let default = Spsa {
        max_iterations: 30,
        ..Default::default()
    };
    let explicit = Spsa {
        resamplings: 1,
        calibration: None,
        ..default.clone()
    };
    let a = default
        .minimize(&mut quadratic(c.clone()), &[1.0, 2.0])
        .unwrap();
    let b = explicit.minimize(&mut quadratic(c), &[1.0, 2.0]).unwrap();
    assert_same_run(&a, &b);
    assert_eq!(a.evaluations, 2 * 30 + 1);
}
