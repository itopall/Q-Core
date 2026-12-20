//! iCANS, the individual coupled adaptive number of shots optimizer
//! (Kübler, Arrasmith, Cincio and Coles, Quantum 4, 263 (2020); iCANS1),
//! `docs/shot-aware-optimization.md` D6.

use super::{
    finish, invalid, max_norm, positive, unit_interval, Evaluator, Failure, OptimizeError,
    OptimizeResult, Optimizer, Request, RequestedCost, Step, StopReason,
};

/// iCANS: gradient descent that chooses, per iteration and per parameter, how many
/// shots the gradient estimate gets, from running averages of the gradient and of its
/// per-shot variance (`docs/shot-aware-optimization.md` D6).
///
/// Each iteration evaluates at `x` with [`Request::with_gradient`],
/// `value_shots` and the current per-parameter `gradient_shots`, and reads the
/// gradient's standard errors (a cost without them fails with
/// [`OptimizeError::StdErrorRequired`]). The step is `x ← x − α g`; the next shots
/// follow the paper's rule with bias-corrected exponential averages, capped at the
/// shots of the parameter with the largest expected gain per shot and kept at least
/// `min_shots`.
///
/// With [`crate::shot_cost`] on `Allocation::Sampled` this is Rosalin (Arrasmith et
/// al., 2020): iCANS's shot rule over weighted random sampling of terms.
///
/// The run ends after `max_iterations`, or with [`StopReason::ShotBudget`] when the
/// next iteration's requested shots plus the final evaluation's `value_shots` would
/// pass `shot_budget`; `converged` is `false` either way. The budget counts the shots
/// the optimizer requests, which it knows exactly, not those the cost reports (a cost
/// that groups terms spends a multiple of them). A final value-only evaluation at `x`
/// with `value_shots` gives [`OptimizeResult::value`] and the last history entry.
#[derive(Clone, Debug)]
pub struct Icans {
    /// The step size `α`; `0 < α < 2 / L`.
    pub learning_rate: f64,
    /// A Lipschitz constant `L` of the gradient. Required: `None` is
    /// [`OptimizeError::InvalidOptions`]. For a cost `⟨ψ(x)| Σ c_k P_k |ψ(x)⟩` whose
    /// parameters enter through Pauli rotations, `L = Σ|c_k|` is a valid bound.
    pub lipschitz: Option<f64>,
    /// The fewest shots a gradient component gets, and the shots of the first
    /// iteration; at least 1.
    pub min_shots: u64,
    /// The averaging constant `μ` of the running averages, in `[0, 1)`.
    pub mu: f64,
    /// The bias `b` that keeps the shot rule finite while the gradient average is
    /// small; positive.
    pub bias: f64,
    /// The shots each value estimate requests; at least 1.
    pub value_shots: u64,
    pub max_iterations: usize,
    /// The most shots the run requests, final evaluation included; at least
    /// `value_shots`.
    pub shot_budget: Option<u64>,
}

impl Default for Icans {
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            lipschitz: None,
            min_shots: 2,
            mu: 0.99,
            bias: 1e-6,
            value_shots: 100,
            max_iterations: 100,
            shot_budget: None,
        }
    }
}

/// The per-parameter state of iCANS's shot rule.
struct ShotRule {
    alpha: f64,
    lipschitz: f64,
    mu: f64,
    bias: f64,
    min_shots: u64,
    /// The running averages `χ` of the gradient and `ξ` of its per-shot variance.
    chi: Vec<f64>,
    xi: Vec<f64>,
    /// `μ^k` for the iteration `k` about to be folded in.
    mu_k: f64,
}

impl ShotRule {
    /// Folds in one iteration's gradient `g` and per-shot variances `s_var`, and
    /// returns the next shots per parameter (`docs/shot-aware-optimization.md` D6,
    /// steps 4–6).
    fn next(&mut self, gradient: &[f64], s_var: &[f64]) -> Vec<u64> {
        let (alpha, l, mu) = (self.alpha, self.lipschitz, self.mu);
        let correction = 1.0 - self.mu_k * mu;
        let factor = 2.0 * l * alpha / (2.0 - l * alpha);
        let mut shots = Vec::with_capacity(gradient.len());
        let mut gains = Vec::with_capacity(gradient.len());
        for i in 0..gradient.len() {
            self.chi[i] = mu * self.chi[i] + (1.0 - mu) * gradient[i];
            self.xi[i] = mu * self.xi[i] + (1.0 - mu) * s_var[i];
            let chi = self.chi[i] / correction;
            let xi = self.xi[i] / correction;
            // `as` saturates: an infinite count becomes u64::MAX and is capped below.
            let s = (factor * xi / (chi * chi + self.bias * self.mu_k)).ceil() as u64;
            // A component whose variance average is zero asks for no shots and has no
            // gain per shot to compare; it ends at `min_shots`.
            let gain = if s == 0 {
                f64::NEG_INFINITY
            } else {
                let sf = s as f64;
                ((alpha - l * alpha * alpha / 2.0) * chi * chi
                    - l * alpha * alpha / (2.0 * sf) * xi)
                    / sf
            };
            shots.push(s);
            gains.push(gain);
        }
        let mut best = 0;
        for (i, &g) in gains.iter().enumerate() {
            if g > gains[best] {
                best = i;
            }
        }
        let s_max = shots[best];
        self.mu_k *= mu;
        shots
            .into_iter()
            .map(|s| s.min(s_max).max(self.min_shots))
            .collect()
    }
}

impl Icans {
    fn checked_lipschitz<E>(&self) -> Result<f64, Failure<E>> {
        let l = self
            .lipschitz
            .ok_or_else(|| invalid("lipschitz is required"))?;
        positive("lipschitz", l)?;
        positive("learning_rate", self.learning_rate)?;
        if self.learning_rate * l >= 2.0 {
            return Err(invalid("learning_rate must be below 2 / lipschitz"));
        }
        unit_interval("mu", self.mu)?;
        positive("bias", self.bias)?;
        if self.min_shots == 0 {
            return Err(invalid("min_shots must be at least 1"));
        }
        if self.value_shots == 0 {
            return Err(invalid("value_shots must be at least 1"));
        }
        if self.shot_budget.is_some_and(|b| b < self.value_shots) {
            return Err(invalid("shot_budget must be at least value_shots"));
        }
        Ok(l)
    }
}

impl Optimizer for Icans {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        let lipschitz = self.checked_lipschitz()?;
        super::check_start(start)?;

        let n = start.len();
        let mut ev = Evaluator::new(cost, n);
        let mut rule = ShotRule {
            alpha: self.learning_rate,
            lipschitz,
            mu: self.mu,
            bias: self.bias,
            min_shots: self.min_shots,
            chi: vec![0.0; n],
            xi: vec![0.0; n],
            mu_k: 1.0,
        };
        let mut x = start.to_vec();
        let mut shots = vec![self.min_shots; n];
        let mut requested = 0u64;
        let mut history = Vec::new();
        let mut reason = StopReason::MaxIterations;
        let mut k = 0;
        while k < self.max_iterations {
            let next = shots
                .iter()
                .fold(self.value_shots, |t, &s| t.saturating_add(s));
            if let Some(budget) = self.shot_budget {
                let total = requested
                    .saturating_add(next)
                    .saturating_add(self.value_shots);
                if total > budget {
                    reason = StopReason::ShotBudget;
                    break;
                }
            }
            requested = requested.saturating_add(next);
            let request = Request::with_gradient()
                .with_value_shots(Some(self.value_shots))
                .with_gradient_shots(Some(shots.clone()));
            let evaluation = ev.evaluate(&x, &request)?;
            let errors = evaluation
                .gradient_std_errors
                .clone()
                .ok_or(OptimizeError::StdErrorRequired)?;
            let value = evaluation.value;
            let gradient = ev.checked_gradient(evaluation.gradient)?;
            if errors.len() != n {
                return Err(OptimizeError::DimensionMismatch {
                    expected: n,
                    got: errors.len(),
                });
            }
            if errors.iter().any(|e| !e.is_finite()) {
                return Err(OptimizeError::NonFinite);
            }
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(max_norm(&gradient)),
                shots: ev.shots,
            });
            let s_var: Vec<f64> = errors
                .iter()
                .zip(&shots)
                .map(|(e, &s)| s as f64 * e * e)
                .collect();
            for (xi, gi) in x.iter_mut().zip(&gradient) {
                *xi -= self.learning_rate * gi;
            }
            shots = rule.next(&gradient, &s_var);
            k += 1;
        }
        let final_request = Request::value().with_value_shots(Some(self.value_shots));
        let value = ev.evaluate(&x, &final_request)?.value;
        history.push(Step {
            iteration: k,
            value,
            gradient_norm: None,
            shots: ev.shots,
        });
        Ok(finish(x, value, k, ev.count, reason, history, ev.shots))
    }
}
