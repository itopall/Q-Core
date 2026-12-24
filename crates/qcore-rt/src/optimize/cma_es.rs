//! CMA-ES (`docs/cma-es.md` D1–D6): the covariance matrix adaptation evolution strategy
//! of N. Hansen, *The CMA Evolution Strategy: A Tutorial*, arXiv:1604.00772. Equation
//! numbers are the tutorial's.
//!
//! Matrices are row-major. The arithmetic is sequential in a fixed order; `ln` and `exp`
//! come from the platform's mathematics library (D6).

use super::{
    check_bounds, check_start, clip_point, finish, invalid, non_negative, positive, Bounds,
    Evaluator, Failure, OptimizeResult, Optimizer, Request, RequestedCost, Step, StopReason,
};
use crate::linalg::{symmetric_eigen, symmetric_mul_vec};
use qcore_sim::{RandomSource, SeededRng};

/// The run ends with [`StopReason::RoundingErrors`] above this condition number of `C`.
const MAX_CONDITION: f64 = 1e14;
/// The run ends with [`StopReason::Diverged`] once the largest standard deviation is over
/// this many times `initial_step`.
const MAX_GROWTH: f64 = 1e4;

/// CMA-ES, the covariance matrix adaptation evolution strategy (`docs/cma-es.md`), value
/// only (a gradient the cost returns is ignored).
///
/// Every generation draws `population` points from a normal distribution, ranks their
/// costs and moves the mean, the step size and the covariance of the distribution towards
/// the better ones. Only the ranking enters, so the method suits costs that are noisy or
/// have no gradient. With exact gradients [`Lbfgs`](super::Lbfgs) needs far fewer
/// evaluations. On a cost with many local minima a larger `population` helps.
///
/// **Limits.** Set `max_evaluations` for a noisy cost: its default is large (21 588 for 4
/// parameters), and the tolerances cannot tell when noise hides all progress. Such a run
/// goes on for long and can then end with [`StopReason::RoundingErrors`], or even
/// "converged" with [`StopReason::StepTolerance`], which says nothing about the minimum.
///
/// **Bounds.** The cost is evaluated at the drawn point clipped to the box, so no
/// evaluation leaves it, and a penalty on the clipped distance enters the ranking. The
/// start must lie in the box.
///
/// **What is returned.** The best evaluated point, the start included, with the cost seen
/// there; for a noisy cost that value is biased low. With `return_mean` it is the final
/// mean instead. [`OptimizeResult::iterations`] counts generations, and
/// [`OptimizeResult::history`] has the start, then the best cost of each generation.
///
/// **How a run ends.** After a generation, by the first of these that holds:
///
/// - [`StopReason::ValueTolerance`] (converged): the best costs of the last
///   `10 + ⌈30 P/population⌉` generations and all costs of this one lie within
///   `value_tolerance`;
/// - [`StopReason::StepTolerance`] (converged): the standard deviation and the evolution
///   path of every parameter are below `step_tolerance`;
/// - [`StopReason::RoundingErrors`]: the condition number of the covariance is over
///   `1e14`, or an eigenvalue is not positive;
/// - [`StopReason::Diverged`]: the largest standard deviation is over `1e4` times
///   `initial_step`. The cost has no minimum, or `initial_step` was far too small.
///
/// [`StopReason::MaxEvaluations`] ends it before a generation that would pass
/// `max_evaluations`.
#[derive(Clone, Debug)]
pub struct CmaEs {
    /// The first standard deviation of every parameter: about a third of the distance
    /// within which the minimum is expected.
    pub initial_step: f64,
    /// Points per generation, at least 4; `None`: `4 + ⌊3 ln P⌋`. The tutorial advises
    /// against fewer than the default.
    pub population: Option<usize>,
    /// Limit on cost evaluations, at least the start and one generation (and the final
    /// mean with `return_mean`); `None`: `100 λ + 150 (P + 3)² √λ` for a population `λ`.
    pub max_evaluations: Option<usize>,
    /// The spread of the recent costs at which a run converges (the tutorial's TolFun).
    pub value_tolerance: f64,
    /// The standard deviation at which a run converges (the tutorial's TolX).
    pub step_tolerance: f64,
    pub seed: u64,
    /// Ends the run with one more evaluation, at the final mean clipped to the box, and
    /// returns that point: better than the best noisy value when `population` is large.
    pub return_mean: bool,
    /// Optional box bounds; the cost is never evaluated outside them.
    pub bounds: Option<Bounds>,
}

impl Default for CmaEs {
    fn default() -> Self {
        Self {
            initial_step: 0.5,
            population: None,
            max_evaluations: None,
            value_tolerance: 1e-12,
            step_tolerance: 1e-11,
            seed: 0,
            return_mean: false,
            bounds: None,
        }
    }
}

/// Standard normal numbers in pairs by Marsaglia's polar method. The second number of a
/// pair is the next draw, also across generations.
struct PolarNormal {
    rng: SeededRng,
    spare: Option<f64>,
}

impl PolarNormal {
    fn new(seed: u64) -> Self {
        Self {
            rng: SeededRng::new(seed),
            spare: None,
        }
    }

    fn next(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        loop {
            let u = 2.0 * self.rng.next_f64() - 1.0;
            let v = 2.0 * self.rng.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.spare = Some(v * factor);
                return u * factor;
            }
        }
    }
}

/// The default parameters of Table 1.
struct Parameters {
    /// One weight per rank, the best first; the second half is not positive.
    weights: Vec<f64>,
    mu_eff: f64,
    c_sigma: f64,
    d_sigma: f64,
    c_c: f64,
    c_1: f64,
    c_mu: f64,
}

impl Parameters {
    fn new(n: usize, population: usize) -> Self {
        let p = n as f64;
        let middle = ((population as f64 + 1.0) / 2.0).ln();
        let raw: Vec<f64> = (1..=population)
            .map(|rank| middle - (rank as f64).ln())
            .collect(); // (49)
        let effective = |w: &[f64]| {
            let sum: f64 = w.iter().sum();
            sum * sum / w.iter().map(|v| v * v).sum::<f64>()
        };
        let (better, worse) = raw.split_at(population / 2);
        let mu_eff = effective(better);
        let mu_eff_minus = effective(worse);

        let c_1 = 2.0 / ((p + 1.3) * (p + 1.3) + mu_eff); // (57)
        let c_mu = (2.0 * (0.25 + mu_eff + 1.0 / mu_eff - 2.0) / ((p + 2.0) * (p + 2.0) + mu_eff))
            .min(1.0 - c_1); // (58)
        let c_c = (4.0 + mu_eff / p) / (p + 4.0 + 2.0 * mu_eff / p); // (56)
        let c_sigma = (mu_eff + 2.0) / (p + mu_eff + 5.0); // (55)
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (p + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma; // (55)

        let negative_sum = (1.0 + c_1 / c_mu) // (50)
            .min(1.0 + 2.0 * mu_eff_minus / (mu_eff + 2.0)) // (51)
            .min((1.0 - c_1 - c_mu) / (p * c_mu)); // (52)
        let positive: f64 = raw.iter().filter(|w| **w > 0.0).sum();
        let negative: f64 = -raw.iter().filter(|w| **w < 0.0).sum::<f64>();
        let weights = raw
            .iter()
            .map(|&w| {
                if w >= 0.0 {
                    w / positive
                } else {
                    negative_sum * w / negative
                }
            })
            .collect(); // (53)
        Self {
            weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
        }
    }
}

/// One drawn point.
struct Sample {
    /// `y = B D Bᵀ z`. The update reads this, never `(x − m)/σ`, which loses its digits as
    /// `σ` falls.
    y: Vec<f64>,
    /// The cost at `x = m + σ y`, clipped to the box.
    value: f64,
    /// `‖x − clip(x)‖²`.
    clipped: f64,
}

/// The distribution `N(m, σ² C)` and its evolution paths.
struct State {
    n: usize,
    mean: Vec<f64>,
    sigma: f64,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    c: Vec<f64>,
    /// The eigenvalues of `C` and its eigenvectors in columns.
    values: Vec<f64>,
    vectors: Vec<f64>,
    /// `(1 − c_σ)^(2g)` after `g` generations.
    unsettled: f64,
}

impl State {
    fn new(start: &[f64], sigma: f64) -> Self {
        let n = start.len();
        let mut c = vec![0.0; n * n];
        for i in 0..n {
            c[i * n + i] = 1.0;
        }
        Self {
            n,
            mean: start.to_vec(),
            sigma,
            p_sigma: vec![0.0; n],
            p_c: vec![0.0; n],
            values: vec![1.0; n],
            vectors: c.clone(),
            c,
            unsettled: 1.0,
        }
    }

    fn variance(&self, i: usize) -> f64 {
        self.c[i * self.n + i]
    }

    /// `B diag(f(λ)) Bᵀ`: with `√λ` the symmetric root of `C`, which does not depend on
    /// the signs or the order of the eigenvectors (D2).
    fn spectral(&self, f: impl Fn(f64) -> f64) -> Vec<f64> {
        let n = self.n;
        let scaled: Vec<f64> = self.values.iter().map(|&v| f(v)).collect();
        (0..n * n)
            .map(|at| {
                let (i, j) = (at / n, at % n);
                (0..n)
                    .map(|k| self.vectors[i * n + k] * scaled[k] * self.vectors[j * n + k])
                    .sum()
            })
            .collect()
    }

    /// The samples in the order of their costs, equal ones in the order drawn. With
    /// bounds the cost gets the penalty (63) with the weight of D3.
    fn rank<'a>(&self, samples: &'a [Sample]) -> Vec<&'a Sample> {
        let (least, greatest) = extremes(samples.iter().map(|s| s.value));
        let trace: f64 = (0..self.n).map(|i| self.variance(i)).sum();
        let scale = self.sigma * self.sigma * trace / self.n as f64;
        let mut keyed: Vec<(f64, &Sample)> = samples
            .iter()
            .map(|s| {
                let penalty = if s.clipped > 0.0 {
                    (greatest - least) * s.clipped / scale
                } else {
                    0.0
                };
                // Adding 0.0 turns −0.0 into 0.0, so that the two are equal below.
                let key = s.value + penalty + 0.0;
                // Overflow in both parts of the penalty: the point is far outside.
                (if key.is_nan() { f64::INFINITY } else { key }, s)
            })
            .collect();
        keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
        keyed.into_iter().map(|(_, s)| s).collect()
    }

    /// Steps 2 to 4 of D2 on the ranked samples.
    fn update(&mut self, parameters: &Parameters, ranked: &[&Sample]) {
        let n = self.n;
        let p = n as f64;
        let Parameters {
            ref weights,
            mu_eff,
            c_sigma,
            d_sigma,
            c_c,
            c_1,
            c_mu,
        } = *parameters;
        let inverse_root = self.spectral(|v| 1.0 / v.sqrt());

        let shift: Vec<f64> = (0..n)
            .map(|i| {
                let better = weights.iter().zip(ranked).take(ranked.len() / 2);
                better.map(|(w, s)| w * s.y[i]).sum()
            })
            .collect(); // (41)
        for (m, d) in self.mean.iter_mut().zip(&shift) {
            *m += self.sigma * d; // (42)
        }

        let gain = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let whitened = symmetric_mul_vec(&inverse_root, &shift, n);
        for (path, w) in self.p_sigma.iter_mut().zip(&whitened) {
            *path = (1.0 - c_sigma) * *path + gain * w; // (43)
        }
        let norm = self.p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
        let expected_norm = p.sqrt() * (1.0 - 1.0 / (4.0 * p) + 1.0 / (21.0 * p * p));
        // The generation just drawn counts in the exponent: 2 in the first one.
        self.unsettled *= (1.0 - c_sigma) * (1.0 - c_sigma);
        let h_sigma =
            norm / (1.0 - self.unsettled).sqrt() < (1.4 + 2.0 / (p + 1.0)) * expected_norm;
        self.sigma *= (c_sigma / d_sigma * (norm / expected_norm - 1.0))
            .min(1.0)
            .exp(); // (44)

        let gain = if h_sigma {
            (c_c * (2.0 - c_c) * mu_eff).sqrt()
        } else {
            0.0
        };
        for (path, d) in self.p_c.iter_mut().zip(&shift) {
            *path = (1.0 - c_c) * *path + gain * d; // (45)
        }

        let scaled: Vec<f64> = weights
            .iter()
            .zip(ranked)
            .map(|(&w, s)| {
                if w < 0.0 {
                    let u = symmetric_mul_vec(&inverse_root, &s.y, n);
                    w * (p / u.iter().map(|v| v * v).sum::<f64>())
                } else {
                    w
                }
            })
            .collect(); // (46)
        let stalled = if h_sigma { 0.0 } else { c_c * (2.0 - c_c) };
        let keep = 1.0 + c_1 * stalled - c_1 - c_mu * weights.iter().sum::<f64>();
        for i in 0..n {
            for j in 0..=i {
                let rank_mu: f64 = scaled
                    .iter()
                    .zip(ranked)
                    .map(|(w, s)| w * (s.y[i] * s.y[j]))
                    .sum();
                // Symmetric term by term, so one triangle gives both entries.
                let entry =
                    keep * self.c[i * n + j] + c_1 * (self.p_c[i] * self.p_c[j]) + c_mu * rank_mu; // (47)
                self.c[i * n + j] = entry;
                self.c[j * n + i] = entry;
            }
        }
        (self.values, self.vectors) = symmetric_eigen(&self.c, n);
    }
}

/// The least and the greatest of `values`.
fn extremes(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
        (low.min(v), high.max(v))
    })
}

impl CmaEs {
    /// The population and the evaluation limit for `n` parameters.
    fn limits<E>(&self, n: usize) -> Result<(usize, usize), Failure<E>> {
        positive("initial_step", self.initial_step)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        non_negative("step_tolerance", self.step_tolerance)?;
        let p = n as f64;
        let population = self
            .population
            .unwrap_or_else(|| 4 + (3.0 * p.ln()).floor() as usize); // (48)
        if population < 4 {
            return Err(invalid("population must be at least 4"));
        }
        let lambda = population as f64;
        let max_evaluations = self.max_evaluations.unwrap_or_else(|| {
            (100.0 * lambda + 150.0 * (p + 3.0) * (p + 3.0) * lambda.sqrt()).floor() as usize
        });
        let least = population.saturating_add(1 + usize::from(self.return_mean));
        if max_evaluations < least {
            return Err(invalid(format!(
                "max_evaluations must be at least {least} (the start, one generation and, \
                 with return_mean, the final mean)"
            )));
        }
        Ok((population, max_evaluations))
    }

    /// The tests of D4 after a generation, in the order of its table.
    fn stop(&self, state: &State, samples: &[Sample], history: &[Step]) -> Option<StopReason> {
        let n = state.n;
        let window = 10 + (30.0 * n as f64 / samples.len() as f64).ceil() as usize;
        // The first entry is the start, not a generation.
        if history.len() > window {
            let recent = history[history.len() - window..].iter().map(|s| s.value);
            let (least, greatest) = extremes(recent.chain(samples.iter().map(|s| s.value)));
            if greatest - least <= self.value_tolerance {
                return Some(StopReason::ValueTolerance);
            }
        }
        let small = |v: f64| state.sigma * v < self.step_tolerance;
        if (0..n).all(|i| small(state.variance(i).sqrt()) && small(state.p_c[i].abs())) {
            return Some(StopReason::StepTolerance);
        }
        let (least, greatest) = extremes(state.values.iter().copied());
        // `all` and not `least`: a NaN eigenvalue is not positive either.
        if !state.values.iter().all(|&v| v > 0.0) || greatest > MAX_CONDITION * least {
            return Some(StopReason::RoundingErrors);
        }
        if state.sigma * greatest.sqrt() > MAX_GROWTH * self.initial_step {
            return Some(StopReason::Diverged);
        }
        None
    }

    /// The run. `observe` gets the samples and the updated state of every generation.
    fn run<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
        observe: &mut dyn FnMut(&[Sample], &State),
    ) -> Result<OptimizeResult, Failure<E>> {
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;
        let n = start.len();
        let (population, max_evaluations) = self.limits(n)?;
        let parameters = Parameters::new(n, population);
        let mut normal = PolarNormal::new(self.seed);
        let mut state = State::new(start, self.initial_step);
        let mut evaluator = Evaluator::new(cost, n);

        let mut x = start.to_vec();
        let mut value = evaluator.evaluate(&x, &Request::value())?.value;
        let mut history = vec![Step {
            iteration: 0,
            value,
            gradient_norm: None,
            shots: evaluator.shots,
        }];
        let per_generation = population.saturating_add(usize::from(self.return_mean));
        let reason = loop {
            if evaluator.count.saturating_add(per_generation) > max_evaluations {
                break StopReason::MaxEvaluations;
            }
            let root = state.spectral(f64::sqrt);
            let mut samples = Vec::with_capacity(population);
            for _ in 0..population {
                let z: Vec<f64> = (0..n).map(|_| normal.next()).collect(); // (38)
                let y = symmetric_mul_vec(&root, &z, n); // (39), by the symmetric root
                let moved = state.mean.iter().zip(&y);
                let raw: Vec<f64> = moved.map(|(m, v)| m + state.sigma * v).collect(); // (40)
                let mut point = raw.clone();
                clip_point(&mut point, self.bounds.as_ref());
                let sampled = evaluator.evaluate(&point, &Request::value())?.value;
                let off = raw.iter().zip(&point).map(|(a, b)| (a - b) * (a - b));
                samples.push(Sample {
                    y,
                    value: sampled,
                    clipped: off.sum(),
                });
                if sampled < value {
                    value = sampled;
                    x = point;
                }
            }
            state.update(&parameters, &state.rank(&samples));
            observe(&samples, &state);
            history.push(Step {
                iteration: history.len(),
                value: extremes(samples.iter().map(|s| s.value)).0,
                gradient_norm: None,
                shots: evaluator.shots,
            });
            if let Some(reason) = self.stop(&state, &samples, &history) {
                break reason;
            }
        };
        if self.return_mean {
            x = state.mean;
            clip_point(&mut x, self.bounds.as_ref());
            value = evaluator.evaluate(&x, &Request::value())?.value;
        }
        Ok(finish(
            x,
            value,
            history.len() - 1,
            evaluator.count,
            reason,
            history,
            evaluator.shots,
        ))
    }
}

impl Optimizer for CmaEs {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, Failure<E>> {
        self.run(cost, start, &mut |_, _| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::Evaluation;
    use serde_json::Value;
    use std::convert::Infallible;

    /// Whole runs against the reference (D6).
    const TOLERANCE: f64 = 1e-10;

    fn floats(v: &Value) -> Vec<f64> {
        match v {
            Value::Array(items) => items.iter().flat_map(floats).collect(),
            other => vec![other.as_f64().expect("number")],
        }
    }

    #[track_caller]
    fn assert_near(what: &str, got: &[f64], want: &Value, tolerance: f64) {
        let want = floats(want);
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(&want) {
            // Written so that a NaN fails.
            assert!((g - w).abs() <= tolerance, "{what}: {g:e} vs {w:e}");
        }
    }

    fn cases() -> Vec<Value> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/scipy/cma_es.json"
        );
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let fixture: Value = serde_json::from_str(&text).expect("fixture file is valid JSON");
        fixture["cases"].as_array().expect("cases").clone()
    }

    fn assert_parameters(what: &str, got: &Parameters, want: &Value, tolerance: f64) {
        assert_near(what, &got.weights, &want["weights"], tolerance);
        for (name, value) in [
            ("mu_eff", got.mu_eff),
            ("c_sigma", got.c_sigma),
            ("d_sigma", got.d_sigma),
            ("c_c", got.c_c),
            ("c_1", got.c_1),
            ("c_mu", got.c_mu),
        ] {
            assert_near(&format!("{what}, {name}"), &[value], &want[name], tolerance);
        }
    }

    /// The draws, the parameters, the unclipped points and the state of every generation.
    /// The costs are the reference's own, in call order, so this does not depend on how a
    /// cost function rounds; `tests/optimize_cma_es.rs` runs the functions themselves.
    #[test]
    fn the_state_follows_the_reference() {
        let cases = cases();
        assert_eq!(cases.len(), 9);
        for case in &cases {
            let name = case["name"].as_str().expect("name");
            let options = &case["options"];
            let start = floats(&case["start"]);
            let n = start.len();
            let population = options["population"].as_u64().unwrap() as usize;
            let generations = case["generations"].as_array().expect("generations");

            assert_parameters(
                name,
                &Parameters::new(n, population),
                &case["parameters"],
                1e-14,
            );
            let seed = options["seed"].as_u64().unwrap();
            let mut normal = PolarNormal::new(seed);
            for g in generations {
                let draws: Vec<f64> = (0..n * population).map(|_| normal.next()).collect();
                assert_near(name, &draws, &g["draws"], 1e-14);
            }

            let mut costs = floats(&case["start_value"]);
            for g in generations {
                costs.extend(floats(&g["costs"]));
            }
            let mut costs = costs.into_iter();
            let mut cost = |_: &[f64], _: &Request| -> Result<Evaluation, Infallible> {
                Ok(Evaluation::value_only(costs.next().expect("a cost")))
            };
            let bounds = options["bounds"].as_array().map(|pairs| {
                let pair = |p: &Value| (p[0].as_f64(), p[1].as_f64());
                Bounds::new(&pairs.iter().map(pair).collect::<Vec<_>>()).unwrap()
            });
            let optimizer = CmaEs {
                max_evaluations: options["max_evaluations"].as_u64().map(|m| m as usize),
                seed,
                bounds,
                ..CmaEs::default()
            };
            let (mut mean, mut sigma, mut seen) = (start.clone(), optimizer.initial_step, 0);
            let result = optimizer
                .run(&mut cost, &start, &mut |samples, state| {
                    let g = &generations[seen];
                    let what = format!("{name}, generation {seen}");
                    let points: Vec<f64> = samples
                        .iter()
                        .flat_map(|s| s.y.iter().zip(&mean).map(|(y, m)| m + sigma * y))
                        .collect();
                    assert_near(&what, &points, &g["points"], TOLERANCE);
                    assert_near(&what, &state.mean, &g["mean"], TOLERANCE);
                    assert_near(&what, &[state.sigma], &g["step"], TOLERANCE);
                    assert_near(&what, &state.p_sigma, &g["p_sigma"], TOLERANCE);
                    assert_near(&what, &state.p_c, &g["p_c"], TOLERANCE);
                    assert_near(&what, &state.c, &g["c"], TOLERANCE);
                    mean.clone_from(&state.mean);
                    sigma = state.sigma;
                    seen += 1;
                })
                .expect("run succeeds");
            assert_eq!(seen, generations.len(), "{name}");
            assert_eq!(format!("{:?}", result.reason), case["reason"], "{name}");
        }
    }

    /// Table 1 for the default population, from a separate calculation with 40 digits.
    #[test]
    fn parameters_are_those_of_table_1() {
        let table = r#"[
            [1, 4, {"weights": [0.8041628599327295, 0.1958371400672705, -0.5500162853285431,
                -1.417877593820792], "mu_eff": 1.4597898888525864,
                "c_sigma": 0.4637918681895674, "d_sigma": 1.4637918681895674,
                "c_c": 0.6894039888609658, "c_1": 0.29630551956928913,
                "c_mu": 0.07549290832280983}],
            [2, 6, {"weights": [0.6370425712412168, 0.2845702574380329, 0.07838717132075036,
                -0.2863837825965531, -0.7649580940851277, -1.1559817781589212],
                "mu_eff": 2.028611464610062, "c_sigma": 0.44620498737831715,
                "d_sigma": 1.4462049873783172, "c_c": 0.6245545390268264,
                "c_1": 0.15481539989641357, "c_mu": 0.08559277942666428}],
            [5, 8, {"weights": [0.5299301844787793, 0.2857142857142857, 0.14285714285714285,
                0.041498386949792174, -0.14853743453079085, -0.40557467601302966,
                -0.622896567138545, -0.8111493520260593], "mu_eff": 2.600178826113179,
                "c_sigma": 0.3650883760934853, "d_sigma": 1.3650883760934853,
                "c_c": 0.4501995579928079, "c_1": 0.047292304159400896,
                "c_mu": 0.047859049602982436}],
            [10, 10, {"weights": [0.45627264690340585, 0.2707530970017852,
                0.16223111715866978, 0.08523354710016444, 0.02550959183597474,
                -0.0800126075808723, -0.22176416099914656, -0.3445549417848211,
                -0.4528640863784216, -0.5497499176973851], "mu_eff": 3.167299281410703,
                "c_sigma": 0.2844285879463675, "d_sigma": 1.2844285879463675,
                "c_c": 0.29499038303562225, "c_1": 0.015283824524751716,
                "c_mu": 0.023551776650417487}]
        ]"#;
        let table: Value = serde_json::from_str(table).unwrap();
        for row in table.as_array().unwrap() {
            let n = row[0].as_u64().unwrap() as usize;
            let (population, _) = CmaEs::default().limits::<Infallible>(n).unwrap();
            assert_eq!(population as u64, row[1].as_u64().unwrap());
            let parameters = Parameters::new(n, population);
            assert_parameters(&format!("P = {n}"), &parameters, &row[2], 1e-14);
            let positive: f64 = parameters.weights.iter().filter(|w| **w > 0.0).sum();
            assert!((positive - 1.0).abs() <= 1e-15);
        }
        // From 4 parameters on, (50) decides the negative weights: `C` does not decay.
        for n in 4..=40 {
            let (population, _) = CmaEs::default().limits::<Infallible>(n).unwrap();
            let p = Parameters::new(n, population);
            let decay = p.c_1 + p.c_mu * p.weights.iter().sum::<f64>();
            assert!(decay.abs() <= 1e-15, "P = {n}: {decay:e}");
        }
    }

    /// The damping's root in (55) is above 1 only for large populations, which neither
    /// the table nor the fixture has.
    #[test]
    fn a_large_population_raises_the_damping() {
        let p = Parameters::new(2, 200);
        let raised = 2.0 * (((p.mu_eff - 1.0) / 3.0).sqrt() - 1.0);
        assert!(raised > 1.0);
        assert!((p.d_sigma - (1.0 + raised + p.c_sigma)).abs() <= 1e-14);
        assert!(p.c_1 + p.c_mu <= 1.0);
    }

    #[test]
    fn default_limits() {
        for (n, population, evaluations) in [(1, 4, 5200), (4, 8, 21_588), (5, 8, 27_952)] {
            let limits = CmaEs::default().limits::<Infallible>(n).unwrap();
            assert_eq!(limits, (population, evaluations));
        }
    }

    #[test]
    fn normal_draws_have_the_moments_of_a_normal_distribution() {
        let count = 100_000;
        let mut normal = PolarNormal::new(498);
        let draws: Vec<f64> = (0..count).map(|_| normal.next()).collect();
        let moment = |k: i32| draws.iter().map(|z| z.powi(k)).sum::<f64>() / f64::from(count);
        // Five standard errors: the variances of z, z² and z⁴ are 1, 2 and 96.
        let error = |variance: f64| 5.0 * (variance / f64::from(count)).sqrt();
        assert!(moment(1).abs() <= error(1.0), "{}", moment(1));
        assert!((moment(2) - 1.0).abs() <= error(2.0), "{}", moment(2));
        assert!((moment(4) - 3.0).abs() <= error(96.0), "{}", moment(4));
        // The two numbers of a pair are uncorrelated.
        let pairs: f64 = draws.chunks(2).map(|p| p[0] * p[1]).sum();
        let correlation = pairs / f64::from(count / 2);
        assert!(correlation.abs() <= 5.0 / f64::from(count / 2).sqrt());
    }

    fn sample(value: f64, clipped: f64) -> Sample {
        Sample {
            y: vec![0.0],
            value,
            clipped,
        }
    }

    /// The first generation of one parameter with every `y` equal to `y`, so that the
    /// mean moves by `σ y` and `‖p_σ‖/√(1 − (1 − c_σ)²)` is `√µ_eff · y`.
    fn first_generation(y: f64) -> State {
        let mut state = State::new(&[0.0], 0.5);
        let samples: Vec<Sample> = (0..4)
            .map(|_| Sample {
                y: vec![y],
                ..sample(0.0, 0.0)
            })
            .collect();
        let ranked: Vec<&Sample> = samples.iter().collect();
        state.update(&Parameters::new(1, 4), &ranked);
        state
    }

    /// `h_σ` turns 0 where that ratio reaches `(1.4 + 2/2) E‖N(0, 1)‖`, with
    /// `E = 1 − 1/4 + 1/21`. This holds for the exponent 2 in the first generation only;
    /// the fixture does not come close enough to the threshold to tell.
    #[test]
    fn the_generation_just_drawn_counts_in_h_sigma() {
        let mu_eff = 1.4597898888525864f64;
        let threshold = 2.4 * (1.0 - 0.25 + 1.0 / 21.0) / mu_eff.sqrt();
        assert!(first_generation(0.999 * threshold).p_c[0] > 0.0);
        assert_eq!(first_generation(1.001 * threshold).p_c[0], 0.0);
    }

    #[test]
    fn the_step_grows_by_a_factor_e_at_most() {
        assert_eq!(first_generation(100.0).sigma, 0.5 * 1.0f64.exp());
        assert!(first_generation(1.0).sigma < 0.5 * 1.0f64.exp());
    }

    /// Each state meets its own test of D4 and every later one it can.
    #[test]
    fn the_termination_tests_run_in_the_order_of_the_table() {
        let optimizer = CmaEs::default();
        let samples: Vec<Sample> = (0..4).map(|_| sample(0.0, 0.0)).collect();
        // One parameter and a population of 4: the window is 18 generations.
        let history = |generations: usize| -> Vec<Step> {
            let step = |iteration| Step {
                iteration,
                value: 0.0,
                gradient_norm: None,
                shots: None,
            };
            (0..=generations).map(step).collect()
        };
        let mut state = State::new(&[0.0], 1e-12);
        state.values = vec![f64::NAN];
        let stop =
            |state: &State, generations| optimizer.stop(state, &samples, &history(generations));
        assert_eq!(stop(&state, 18), Some(StopReason::ValueTolerance));
        assert_eq!(stop(&state, 17), Some(StopReason::StepTolerance));
        state.sigma = 1e9;
        assert_eq!(stop(&state, 17), Some(StopReason::RoundingErrors));
        state.values = vec![0.0];
        assert_eq!(stop(&state, 17), Some(StopReason::RoundingErrors));
        state.values = vec![1.0];
        assert_eq!(stop(&state, 17), Some(StopReason::Diverged));
        state.sigma = 1.0;
        assert_eq!(stop(&state, 17), None);
    }

    #[test]
    fn ranking_keeps_the_order_drawn_and_survives_overflow() {
        let state = State::new(&[0.0], 0.5);
        let order = |samples: &[Sample]| -> Vec<usize> {
            let ranked = state.rank(samples);
            let position = |r: &&Sample| samples.iter().position(|s| std::ptr::eq(s, *r));
            ranked.iter().map(|r| position(r).unwrap()).collect()
        };
        // 0.0 and −0.0 are equal.
        let ties = [
            sample(1.0, 0.0),
            sample(0.0, 0.0),
            sample(-0.0, 0.0),
            sample(1.0, 0.0),
        ];
        assert_eq!(order(&ties), [1, 2, 0, 3]);
        // The spread of the costs overflows: points outside the box go last.
        let huge = [
            sample(-1.5e308, 0.1),
            sample(1.5e308, 0.0),
            sample(0.0, 0.0),
            sample(-1.5e308, 0.0),
        ];
        assert_eq!(order(&huge), [3, 2, 1, 0]);
        // (f − f_min) grows with the clipped distance over σ² tr C / P = 1/4.
        let weighed = [sample(0.0, 0.3), sample(1.0, 0.0), sample(0.5, 0.1)];
        assert_eq!(order(&weighed), [2, 1, 0]);
    }
}
