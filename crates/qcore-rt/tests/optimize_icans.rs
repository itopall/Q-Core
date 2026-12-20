//! iCANS and Rosalin (`docs/shot-aware-optimization.md` D6, #435).

use qcore_ir::{Angle, Circuit, Observable};
use qcore_rt::optimize::{
    Evaluation, GradientDescent, Icans, OptimizeError, Optimizer, Request, RequestedCost,
    StopReason,
};
use qcore_rt::{expectation, shot_cost, Allocation, EstimateError, EstimateOptions};
use qcore_sim::{SeededRng, StateVectorBackend};
use std::convert::Infallible;

/// A request-taking cost over shot estimates.
type ShotCost<'a> = RequestedCost<'a, EstimateError>;

/// The direct evaluation of D6's steps 4–6 for one iteration, kept apart from the
/// implementation: running averages `chi`, `xi`, iteration `k`, then the next shots.
#[allow(clippy::too_many_arguments)]
fn direct_rule(
    o: &Icans,
    l: f64,
    k: i32,
    chi: &mut [f64],
    xi: &mut [f64],
    g: &[f64],
    s_var: &[f64],
) -> Vec<u64> {
    let (a, mu, b) = (o.learning_rate, o.mu, o.bias);
    let mut s = Vec::new();
    let mut gamma = Vec::new();
    for i in 0..g.len() {
        chi[i] = mu * chi[i] + (1.0 - mu) * g[i];
        xi[i] = mu * xi[i] + (1.0 - mu) * s_var[i];
        let c = chi[i] / (1.0 - mu.powi(k + 1));
        let x = xi[i] / (1.0 - mu.powi(k + 1));
        let si = (2.0 * l * a / (2.0 - l * a) * x / (c * c + b * mu.powi(k))).ceil();
        gamma.push(((a - l * a * a / 2.0) * c * c - l * a * a / (2.0 * si) * x) / si);
        s.push(si as u64);
    }
    let best = (0..g.len()).fold(0, |m, i| if gamma[i] > gamma[m] { i } else { m });
    let s_max = s[best];
    s.iter().map(|&si| si.min(s_max).max(o.min_shots)).collect()
}

/// Prescribed gradients and per-shot variances, three parameters, eight iterations.
fn script() -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let g = vec![
        [0.8, -0.3, 0.05],
        [0.6, -0.25, 0.04],
        [0.5, 0.1, -0.02],
        [0.3, 0.12, 0.01],
        [0.2, -0.05, 0.03],
        [0.1, 0.02, -0.01],
        [0.05, 0.01, 0.002],
        [0.02, -0.004, 0.001],
    ];
    let s = vec![
        [1.0, 4.0, 0.5],
        [1.2, 3.5, 0.4],
        [0.9, 3.0, 0.6],
        [1.1, 2.5, 0.5],
        [1.0, 2.0, 0.3],
        [0.8, 2.2, 0.4],
        [1.0, 1.8, 0.5],
        [0.9, 2.1, 0.45],
    ];
    (g, s)
}

#[test]
fn shot_rule_matches_a_direct_evaluation() {
    let (g, s_var) = script();
    let l = 2.0;
    let options = Icans {
        learning_rate: 0.3,
        lipschitz: Some(l),
        min_shots: 3,
        mu: 0.9,
        bias: 1e-6,
        value_shots: 50,
        max_iterations: g.len(),
        shot_budget: None,
    };
    let mut requests: Vec<Request> = Vec::new();
    let mut points: Vec<Vec<f64>> = Vec::new();
    let mut cost = |x: &[f64], r: &Request| {
        let k = requests.len();
        requests.push(r.clone());
        points.push(x.to_vec());
        let Some(shots) = r.gradient_shots.clone() else {
            return Ok::<_, Infallible>(Evaluation::value_only(1.0));
        };
        let errors = (0..3)
            .map(|i| (s_var[k][i] / shots[i] as f64).sqrt())
            .collect();
        Ok(Evaluation::with_gradient(1.0 + k as f64, g[k].to_vec())
            .with_std_errors(None, Some(errors)))
    };
    let start = [0.1, 0.2, 0.3];
    let result = options.minimize_requested(&mut cost, &start).unwrap();

    let (mut chi, mut xi) = (vec![0.0; 3], vec![0.0; 3]);
    let mut shots = vec![3u64; 3];
    let mut x = start.to_vec();
    for k in 0..g.len() {
        let r = &requests[k];
        assert!(r.gradient && !r.metric && !r.hessian);
        assert_eq!(r.value_shots, Some(50));
        assert_eq!(
            r.gradient_shots.as_deref(),
            Some(&shots[..]),
            "iteration {k}"
        );
        assert_eq!(points[k], x);
        // The per-shot variance the optimizer recovers is `s_i σ_i²`.
        let recovered: Vec<f64> = (0..3)
            .map(|i| {
                let e = (s_var[k][i] / shots[i] as f64).sqrt();
                shots[i] as f64 * e * e
            })
            .collect();
        let next = direct_rule(&options, l, k as i32, &mut chi, &mut xi, &g[k], &recovered);
        assert!(next.iter().all(|&s| s >= 3));
        shots = next;
        for (xi, gi) in x.iter_mut().zip(&g[k]) {
            *xi -= 0.3 * gi;
        }
    }
    // Mixed caps: the script makes the rule raise, cap and floor shots.
    let all: Vec<u64> = requests[..g.len()]
        .iter()
        .flat_map(|r| r.gradient_shots.clone().unwrap())
        .collect();
    assert!(all.iter().any(|&s| s > 3) && all.contains(&3));
    let last = &requests[g.len()];
    assert!(!last.gradient && last.gradient_shots.is_none());
    assert_eq!(last.value_shots, Some(50));
    assert_eq!(result.x, x);
    assert_eq!(result.iterations, g.len());
    assert_eq!(result.evaluations, g.len() + 1);
    assert_eq!(result.reason, StopReason::MaxIterations);
    assert!(!result.converged);
    assert_eq!(result.history.len(), g.len() + 1);
    assert_eq!(result.history[1].value, 2.0);
    assert_eq!(result.history[0].gradient_norm, Some(0.8));
}

/// Standard normal draws by Box–Muller from a seeded stream.
fn normal(rng: &mut SeededRng) -> f64 {
    let u = |r: &mut SeededRng| ((r.next_u64() >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64);
    let (u1, u2) = (u(rng), u(rng));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[test]
fn quadratic_with_known_noise_reaches_the_noise_floor() {
    // f = ½ Σ λ_i x_i², gradient noise with per-shot variance 1 per component.
    let lambda = [1.0, 0.5, 2.0];
    let mut rng = SeededRng::new(17);
    let mut cost = |x: &[f64], r: &Request| {
        let value = 0.5 * x.iter().zip(&lambda).map(|(v, l)| l * v * v).sum::<f64>();
        let Some(shots) = r.gradient_shots.clone() else {
            return Ok::<_, Infallible>(
                Evaluation::value_only(value).with_shots(r.value_shots.unwrap()),
            );
        };
        let errors: Vec<f64> = shots.iter().map(|&s| (1.0 / s as f64).sqrt()).collect();
        let gradient = (0..3)
            .map(|i| lambda[i] * x[i] + errors[i] * normal(&mut rng))
            .collect();
        Ok(Evaluation::with_gradient(value, gradient)
            .with_std_errors(None, Some(errors))
            .with_shots(shots.iter().sum()))
    };
    let options = Icans {
        learning_rate: 0.4,
        lipschitz: Some(2.0),
        max_iterations: 400,
        ..Default::default()
    };
    let result = options
        .minimize_requested(&mut cost, &[1.0, -2.0, 0.5])
        .unwrap();
    // The shot rule keeps the step's noise below the expected decrease, so the run
    // ends inside a floor far below the start's distance (2.0). Over noise seeds 1–20
    // the largest final distance was 0.0017; 0.01 leaves a margin of about six.
    let distance = result.x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(distance < 0.01, "{:?}", result.x);
    assert!(
        result.shots.unwrap() > 400 * 3 * 2,
        "the rule raised the shots"
    );
}

/// The VQE of `examples/vqe.rs`: ground energy −√2, and `L = Σ|c_k| = 2`.
fn vqe() -> (Circuit, Observable) {
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)]).unwrap();
    let mut ansatz = Circuit::new(2, 0);
    ansatz.ry(Angle::param(0), 0).unwrap();
    ansatz.ry(Angle::param(1), 1).unwrap();
    ansatz.cx(0, 1).unwrap();
    ansatz.ry(Angle::param(2), 0).unwrap();
    ansatz.ry(Angle::param(3), 1).unwrap();
    (ansatz, h)
}

const START: [f64; 4] = [0.5, -0.5, 0.5, -0.5];
const TARGET: f64 = 1e-2;

/// Reported shots until the exact energy at an evaluated point is first within
/// `TARGET` of the ground energy, and the exact energy at the run's final point.
fn shots_to_target(
    optimizer: &dyn Fn(&mut ShotCost<'_>) -> Vec<f64>,
    allocation: Allocation,
    seed: u64,
) -> (Option<u64>, f64) {
    let (ansatz, h) = vqe();
    let ground = -std::f64::consts::SQRT_2;
    let backend = StateVectorBackend::default();
    let options = EstimateOptions {
        allocation,
        ..EstimateOptions::default()
    };
    let mut inner = shot_cost(&backend, &ansatz, &h, 100, options, seed);
    let (mut spent, mut reached) = (0u64, None);
    let mut cost = |x: &[f64], r: &Request| {
        let exact = expectation(&ansatz.bind(x).unwrap(), &h).unwrap();
        if reached.is_none() && exact - ground < TARGET {
            reached = Some(spent);
        }
        let e = inner(x, r)?;
        spent += e.shots.unwrap();
        Ok(e)
    };
    let x = optimizer(&mut cost);
    let exact = expectation(&ansatz.bind(&x).unwrap(), &h).unwrap();
    (reached, exact - ground)
}

fn icans_run(cost: &mut ShotCost<'_>) -> Vec<f64> {
    let options = Icans {
        learning_rate: 0.5,
        lipschitz: Some(2.0),
        shot_budget: Some(400_000),
        max_iterations: 10_000,
        ..Default::default()
    };
    options.minimize_requested(cost, &START).unwrap().x
}

fn gd_run(cost: &mut ShotCost<'_>) -> Vec<f64> {
    let mut fixed = |x: &[f64], r: &Request| {
        let r = r
            .clone()
            .with_value_shots(Some(100))
            .with_gradient_shots(r.gradient.then(|| vec![1000; 4]));
        cost(x, &r)
    };
    let options = GradientDescent {
        learning_rate: 0.5,
        max_iterations: 200,
        ..Default::default()
    };
    options.minimize_requested(&mut fixed, &START).unwrap().x
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

#[test]
fn icans_reaches_the_vqe_ground_energy_with_fewer_shots_than_gradient_descent() {
    let seeds = 0..11u64;
    let icans: Vec<(Option<u64>, f64)> = seeds
        .clone()
        .map(|s| shots_to_target(&icans_run, Allocation::Equal, s))
        .collect();
    let gd: Vec<(Option<u64>, f64)> = seeds
        .map(|s| shots_to_target(&gd_run, Allocation::Equal, s))
        .collect();
    let mut gaps: Vec<f64> = icans.iter().map(|r| r.1).collect();
    gaps.sort_by(f64::total_cmp);
    assert!(
        gaps[5] < TARGET,
        "median final gap {}, gaps {gaps:?}",
        gaps[5]
    );
    let unreached = u64::MAX;
    let icans_shots = median(icans.iter().map(|r| r.0.unwrap_or(unreached)).collect());
    let gd_shots = median(gd.iter().map(|r| r.0.unwrap_or(unreached)).collect());
    assert!(gd_shots < unreached, "gradient descent reached the target");
    assert!(
        icans_shots < gd_shots,
        "iCANS {icans_shots} shots vs gradient descent {gd_shots}"
    );
}

#[test]
fn rosalin_reaches_the_vqe_ground_energy() {
    let runs: Vec<(Option<u64>, f64)> = (0..11u64)
        .map(|s| shots_to_target(&icans_run, Allocation::Sampled, s))
        .collect();
    let mut gaps: Vec<f64> = runs.iter().map(|r| r.1).collect();
    gaps.sort_by(f64::total_cmp);
    assert!(
        gaps[5] < TARGET,
        "median final gap {}, gaps {gaps:?}",
        gaps[5]
    );
    let shots = median(runs.iter().map(|r| r.0.unwrap_or(u64::MAX)).collect());
    // Recorded, not compared: with three terms Rosalin need not beat equal allocation.
    eprintln!("Rosalin median shots to {TARGET}: {shots}");
}

#[test]
fn shot_budget_counts_requested_shots() {
    let budget = 5_000u64;
    let mut asked = Vec::new();
    let mut cost = |x: &[f64], r: &Request| {
        let n = r.value_shots.unwrap() + r.gradient_shots.as_ref().map_or(0, |s| s.iter().sum());
        asked.push(n);
        let gradient = x.iter().map(|v| 2.0 * v).collect();
        // Reports twice what it was asked, as a cost that groups terms would. The
        // errors are tiny, so the rule keeps every iteration at min_shots.
        Ok::<_, Infallible>(
            Evaluation::with_gradient(x.iter().map(|v| v * v).sum(), gradient)
                .with_std_errors(None, Some(vec![1e-9, 1e-9]))
                .with_shots(2 * n),
        )
    };
    let options = Icans {
        learning_rate: 0.2,
        lipschitz: Some(2.0),
        value_shots: 40,
        max_iterations: 100_000,
        shot_budget: Some(budget),
        ..Default::default()
    };
    let result = options.minimize_requested(&mut cost, &[1.0, -1.0]).unwrap();
    let total: u64 = asked.iter().sum();
    assert_eq!(result.reason, StopReason::ShotBudget);
    assert!(!result.converged);
    assert!(total <= budget, "{total} > {budget}");
    // Every iteration asked for value_shots plus min_shots per parameter, and the run
    // stopped only because one more would not fit beside the final evaluation.
    assert!(asked[..asked.len() - 1].iter().all(|&n| n == 44));
    assert!(total + 44 > budget, "stopped early at {total}");
    assert_eq!(result.shots, Some(2 * total));
}

#[test]
fn options_and_inputs_are_checked() {
    let mut good = |x: &[f64], _: &Request| {
        Ok::<_, Infallible>(
            Evaluation::with_gradient(0.0, vec![0.0; x.len()])
                .with_std_errors(None, Some(vec![0.1; x.len()])),
        )
    };
    let invalid = |o: Icans, cost: &mut RequestedCost<'_, Infallible>| {
        matches!(
            o.minimize_requested(cost, &[0.0]),
            Err(OptimizeError::InvalidOptions(_))
        )
    };
    let base = Icans {
        lipschitz: Some(2.0),
        ..Default::default()
    };
    assert!(invalid(Icans::default(), &mut good));
    assert!(invalid(
        Icans {
            learning_rate: 1.0,
            ..base.clone()
        },
        &mut good
    ));
    assert!(invalid(
        Icans {
            min_shots: 0,
            ..base.clone()
        },
        &mut good
    ));
    assert!(invalid(
        Icans {
            mu: 1.0,
            ..base.clone()
        },
        &mut good
    ));
    assert!(invalid(
        Icans {
            bias: 0.0,
            ..base.clone()
        },
        &mut good
    ));
    assert!(invalid(
        Icans {
            shot_budget: Some(99),
            ..base.clone()
        },
        &mut good
    ));
    assert!(base.minimize_requested(&mut good, &[0.0]).is_ok());

    let mut no_errors = |x: &[f64], _: &Request| {
        Ok::<_, Infallible>(Evaluation::with_gradient(0.0, vec![0.0; x.len()]))
    };
    assert!(matches!(
        base.minimize_requested(&mut no_errors, &[0.0]),
        Err(OptimizeError::StdErrorRequired)
    ));
    // Through `minimize`, a cost that ignores requests still needs standard errors.
    let mut plain = |x: &[f64]| {
        Ok::<_, Infallible>(
            Evaluation::with_gradient(0.0, vec![0.0; x.len()])
                .with_std_errors(None, Some(vec![0.1; x.len()])),
        )
    };
    assert!(base.minimize(&mut plain, &[0.0, 1.0]).is_ok());
}
