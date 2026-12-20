//! QN-SPSA (`docs/shot-aware-optimization.md` D5): SPSA's gradient estimate
//! preconditioned by a running average of a simultaneous-perturbation estimate of the
//! Fubini–Study metric, built from four fidelities per resampling (Gacon, Zoufal,
//! Carleo and Woerner, *Simultaneous Perturbation Stochastic Approximation of the
//! Quantum Fisher Information*, Quantum 5, 567, 2021).
//!
//! Sequential `f64` arithmetic in a fixed order; the only randomness is the run's own
//! [`SeededRng`] (D7).

use super::{
    check_bounds, check_start, clip_value, finish, invalid, non_negative, positive, spsa_delta,
    spsa_point, Bounds, Evaluation, Evaluator, Failure, OptimizeError, OptimizeResult, Optimizer,
    Request, RequestedCost, Step, StopReason,
};
use crate::linalg;
use qcore_sim::SeededRng;

/// The fidelity QN-SPSA reads: `F(x, y) = |⟨ψ(x)|ψ(y)⟩|²`, exact
/// ([`crate::fidelity`]) or estimated (a closure over [`crate::fidelity_shots`]).
pub type Fidelity<'a, E> = dyn FnMut(&[f64], &[f64]) -> Result<f64, E> + 'a;

/// Quantum-natural SPSA (`docs/shot-aware-optimization.md` D5). Each iteration `k` at
/// `x`, with `a_k = a / (A + k + 1)^α` and `c_k = c / (k + 1)^γ` as in [`super::Spsa`],
/// and for each of the `r` resamplings:
///
/// 1. draws `Δ₁` then `Δ₂` (`±1` entries) from one `SeededRng::new(seed)`, resampling
///    by resampling;
/// 2. estimates the gradient as SPSA, `ĝ = (f(x + c_kΔ₁) − f(x − c_kΔ₁)) / (2c_k) · Δ₁`,
///    from two value-only evaluations;
/// 3. estimates the metric from four fidelities with the reference point `x`,
///    `δF = F(x, x + c_kΔ₁ + c_kΔ₂) − F(x, x + c_kΔ₁) − F(x, x − c_kΔ₁ + c_kΔ₂) + F(x, x − c_kΔ₁)`,
///    `Ĝ = −½ · δF / (2c_k²) · (Δ₁Δ₂ᵀ + Δ₂Δ₁ᵀ) / 2`.
///
/// Then, with `ĝ` and `Ĝ` averaged over the resamplings, it keeps the running average
/// `Ḡ_k = (k·Ḡ_{k−1} + Ĝ) / (k + 1)`, regularises it to `M = |Ḡ_k| + βI` (`|Ḡ|` has
/// `Ḡ`'s eigenvectors and the absolute values of its eigenvalues, from a cyclic Jacobi
/// eigensolver) and steps `x ← x − a_k M⁻¹ ĝ`, solving through the same eigenvectors.
///
/// With `bounds`, every point the cost or the fidelity sees and every iterate is
/// clipped to the box. There is no gain calibration. The run ends after
/// `max_iterations` ([`StopReason::MaxIterations`], `converged = false`) with one final
/// value-only evaluation at `x`; [`Step::value`] is the mean of the iteration's `2r`
/// perturbed values, as for SPSA. An iteration costs `2r` evaluations and `4r` fidelity
/// calls. Fidelity calls are not counted in [`OptimizeResult::evaluations`] and are
/// reported nowhere else in the result.
///
/// The fidelity comes through [`QnSpsa::minimize_with_fidelity`];
/// [`Optimizer::minimize`] and [`Optimizer::minimize_requested`] fail with
/// [`OptimizeError::FidelityRequired`] before any evaluation.
#[derive(Clone, Debug)]
pub struct QnSpsa {
    pub a: f64,
    pub c: f64,
    /// Stability constant `A` of the step gain.
    pub big_a: f64,
    pub alpha: f64,
    pub gamma: f64,
    pub max_iterations: usize,
    pub seed: u64,
    /// Optional box bounds on the parameters.
    pub bounds: Option<Bounds>,
    /// Perturbation pairs averaged per iteration (`r`, at least 1).
    pub resamplings: usize,
    /// `β`, added to `|Ḡ|`'s eigenvalues (positive).
    pub regularization: f64,
}

impl Default for QnSpsa {
    /// [`super::Spsa`]'s defaults, with `regularization = 1e-2`.
    fn default() -> Self {
        Self {
            a: 0.2,
            c: 0.1,
            big_a: 10.0,
            alpha: 0.602,
            gamma: 0.101,
            max_iterations: 200,
            seed: 0,
            bounds: None,
            resamplings: 1,
            regularization: 1e-2,
        }
    }
}

impl Optimizer for QnSpsa {
    /// Always [`OptimizeError::FidelityRequired`], before any evaluation: use
    /// [`QnSpsa::minimize_with_fidelity`].
    fn minimize_requested<E>(
        &self,
        _cost: &mut RequestedCost<'_, E>,
        _start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        Err(OptimizeError::FidelityRequired)
    }
}

impl QnSpsa {
    /// Minimizes `cost` from `start` with `fidelity(x, y) = |⟨ψ(x)|ψ(y)⟩|²` for the
    /// metric. A fidelity error is passed through as [`OptimizeError::Cost`]; a fidelity
    /// that is not finite is [`OptimizeError::NonFinite`].
    pub fn minimize_with_fidelity<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        fidelity: &mut Fidelity<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.minimize_with_fidelity_requested(
            &mut |x: &[f64], _: &Request| cost(x),
            fidelity,
            start,
        )
    }

    /// [`QnSpsa::minimize_with_fidelity`] for a cost that receives a [`Request`]
    /// (`docs/shot-aware-optimization.md` D1): every evaluation requests the value only.
    pub fn minimize_with_fidelity_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        fidelity: &mut Fidelity<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("a", self.a)?;
        positive("c", self.c)?;
        non_negative("big_a", self.big_a)?;
        positive("alpha", self.alpha)?;
        positive("gamma", self.gamma)?;
        positive("regularization", self.regularization)?;
        if self.resamplings == 0 {
            return Err(invalid("resamplings must be at least 1"));
        }
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;

        let n = start.len();
        let r = self.resamplings;
        let rf = r as f64;
        let bounds = self.bounds.as_ref();
        let mut ev = Evaluator::new(cost, n);
        let mut fid = |x: &[f64], y: &[f64]| -> Result<f64, Failure<E>> {
            let f = fidelity(x, y).map_err(OptimizeError::Cost)?;
            if f.is_finite() {
                Ok(f)
            } else {
                Err(OptimizeError::NonFinite)
            }
        };
        let mut rng = SeededRng::new(self.seed);
        let mut x = start.to_vec();
        let mut average = vec![0.0; n * n];
        let mut history = Vec::new();
        for k in 0..self.max_iterations {
            let kf = k as f64;
            let a_k = self.a / (self.big_a + kf + 1.0).powf(self.alpha);
            let c_k = self.c / (kf + 1.0).powf(self.gamma);
            let pairs: Vec<(Vec<f64>, Vec<f64>)> = (0..r)
                .map(|_| {
                    let d1 = spsa_delta(&mut rng, n);
                    let d2 = spsa_delta(&mut rng, n);
                    (d1, d2)
                })
                .collect();
            let mut value_sum = 0.0;
            let mut gradient = vec![0.0; n];
            let mut metric = vec![0.0; n * n];
            for (j, (d1, d2)) in pairs.iter().enumerate() {
                let plus = spsa_point(&x, d1, c_k, false, bounds);
                let minus = spsa_point(&x, d1, c_k, true, bounds);
                let (f_plus, _) = ev.call(&plus, false)?;
                let (f_minus, _) = ev.call(&minus, false)?;
                if j == 0 {
                    value_sum = f_plus + f_minus;
                } else {
                    value_sum += f_plus;
                    value_sum += f_minus;
                }
                // 1/Δᵢ = Δᵢ for a ±1 draw.
                let slope = (f_plus - f_minus) / (2.0 * c_k);
                for (gi, d) in gradient.iter_mut().zip(d1) {
                    *gi += slope * d;
                }

                let unclipped_plus = spsa_point(&x, d1, c_k, false, None);
                let unclipped_minus = spsa_point(&x, d1, c_k, true, None);
                let plus_plus = spsa_point(&unclipped_plus, d2, c_k, false, bounds);
                let minus_plus = spsa_point(&unclipped_minus, d2, c_k, false, bounds);
                let delta_f = fid(&x, &plus_plus)? - fid(&x, &plus)? - fid(&x, &minus_plus)?
                    + fid(&x, &minus)?;
                let scale = -0.5 * delta_f / (2.0 * c_k * c_k);
                for i in 0..n {
                    for l in 0..n {
                        metric[i * n + l] += scale * (d1[i] * d2[l] + d2[i] * d1[l]) / 2.0;
                    }
                }
            }
            for gi in &mut gradient {
                *gi /= rf;
            }
            for (bar, m) in average.iter_mut().zip(&metric) {
                *bar = (kf * *bar + m / rf) / (kf + 1.0);
            }
            history.push(Step {
                iteration: k,
                value: value_sum / (2.0 * rf),
                gradient_norm: None,
                shots: ev.shots,
            });

            let step = regularized_solve(&average, &gradient, n, self.regularization);
            for (i, (xi, si)) in x.iter_mut().zip(&step).enumerate() {
                let next = *xi - a_k * si;
                *xi = match bounds {
                    Some(bounds) => clip_value(next, bounds.lower[i], bounds.upper[i]),
                    None => next,
                };
            }
        }
        let (value, _) = ev.call(&x, false)?;
        history.push(Step {
            iteration: self.max_iterations,
            value,
            gradient_norm: None,
            shots: ev.shots,
        });
        Ok(finish(
            x,
            value,
            self.max_iterations,
            ev.count,
            StopReason::MaxIterations,
            history,
            ev.shots,
        ))
    }
}

/// `(|G| + βI)⁻¹ g` for the symmetric row-major `n × n` matrix `g_bar`, through its
/// eigen-decomposition `G = V Λ Vᵀ`: `V diag(1 / (|λ| + β)) Vᵀ g`.
fn regularized_solve(g_bar: &[f64], g: &[f64], n: usize, beta: f64) -> Vec<f64> {
    let (values, v) = linalg::symmetric_eigen(g_bar, n);
    let projected: Vec<f64> = (0..n)
        .map(|j| {
            let mut sum = 0.0;
            for (i, gi) in g.iter().enumerate() {
                sum += v[i * n + j] * gi;
            }
            sum / (values[j].abs() + beta)
        })
        .collect();
    (0..n)
        .map(|i| {
            let mut sum = 0.0;
            for (j, pj) in projected.iter().enumerate() {
                sum += v[i * n + j] * pj;
            }
            sum
        })
        .collect()
}
