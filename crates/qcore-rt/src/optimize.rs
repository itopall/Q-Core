//! Optimizers for variational algorithms (`docs/optimizers.md`,
//! `docs/optimizer-extensions.md`): gradient descent with momentum, Adam, L-BFGS, SPSA
//! and Nelder–Mead behind one [`Optimizer`] interface over a cost function.
//!
//! Every optimizer is single-threaded sequential `f64` arithmetic in a fixed order, so
//! the same cost function, start and options give the same result bit for bit. SPSA's
//! only randomness is its own [`SeededRng`].

use qcore_sim::SeededRng;
use std::fmt;

/// The value of a cost function at one point, and its gradient when it can give one.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    pub value: f64,
    /// One entry per parameter, or `None` for a value-only cost.
    pub gradient: Option<Vec<f64>>,
}

impl Evaluation {
    /// A value without a gradient (all SPSA needs).
    pub fn value_only(value: f64) -> Self {
        Self {
            value,
            gradient: None,
        }
    }

    /// A value with its gradient.
    pub fn with_gradient(value: f64, gradient: Vec<f64>) -> Self {
        Self {
            value,
            gradient: Some(gradient),
        }
    }
}

/// Why a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// `‖g‖∞ ≤ gradient_tolerance`.
    GradientTolerance,
    /// `|f_k − f_{k−1}| ≤ value_tolerance · max(1, |f_k|)`.
    ValueTolerance,
    /// The iteration limit, or (L-BFGS) a line search that found no acceptable step.
    MaxIterations,
    /// Nelder–Mead: the simplex is within `xatol` of its best vertex in every component
    /// and its values within `fatol` of the best value.
    SimplexTolerance,
    /// Nelder–Mead: the next evaluation would pass `max_evaluations`.
    MaxEvaluations,
}

/// One entry of [`OptimizeResult::history`].
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub iteration: usize,
    /// The cost at the iteration's point. For SPSA the mean of the iteration's two
    /// perturbed evaluations (an estimate of the cost at the point), and the exact
    /// final evaluation for the last entry.
    pub value: f64,
    /// `‖g‖∞`, or `None` for SPSA.
    pub gradient_norm: Option<f64>,
}

/// The outcome of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizeResult {
    /// The final parameters.
    pub x: Vec<f64>,
    /// The cost at `x`.
    pub value: f64,
    /// Steps taken.
    pub iterations: usize,
    /// Calls of the cost function.
    pub evaluations: usize,
    /// `true` when the run stopped on a tolerance (never for SPSA).
    pub converged: bool,
    pub reason: StopReason,
    /// One entry per iteration, the start included.
    pub history: Vec<Step>,
}

/// Why a run failed.
#[derive(Debug)]
pub enum OptimizeError<E> {
    /// The cost function's own error, passed through.
    Cost(E),
    /// A gradient-based optimizer got a value-only evaluation.
    GradientRequired,
    /// A gradient whose length is not the number of parameters.
    DimensionMismatch { expected: usize, got: usize },
    /// A parameter, value or gradient that is not finite.
    NonFinite,
    /// An option out of range, or an empty start.
    InvalidOptions(String),
}

impl<E: fmt::Display> fmt::Display for OptimizeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cost(e) => write!(f, "cost function failed: {e}"),
            Self::GradientRequired => write!(f, "this optimizer needs a gradient"),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "gradient has {got} entries for {expected} parameters")
            }
            Self::NonFinite => write!(f, "a parameter, value or gradient is not finite"),
            Self::InvalidOptions(m) => write!(f, "invalid options: {m}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for OptimizeError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cost(e) => Some(e),
            _ => None,
        }
    }
}

/// A box: one closed interval per parameter, where either side may be infinite.
#[derive(Clone, Debug, PartialEq)]
pub struct Bounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Bounds {
    /// Builds box bounds from `(lower, upper)` pairs.
    ///
    /// `None` leaves that side open (`-inf` for lower, `+inf` for upper). Fails if any
    /// bound is `NaN` or if `lower > upper`. `lower == upper` is allowed and fixes that
    /// parameter.
    pub fn new(pairs: &[(Option<f64>, Option<f64>)]) -> Result<Self, String> {
        let mut lower = Vec::with_capacity(pairs.len());
        let mut upper = Vec::with_capacity(pairs.len());
        for (i, &(lo, hi)) in pairs.iter().enumerate() {
            let lo = lo.unwrap_or(f64::NEG_INFINITY);
            let hi = hi.unwrap_or(f64::INFINITY);
            if lo.is_nan() || hi.is_nan() {
                return Err(format!("bound {i} is NaN"));
            }
            if lo > hi {
                return Err(format!("bound {i} has lower ({lo}) > upper ({hi})"));
            }
            lower.push(lo);
            upper.push(hi);
        }
        Ok(Self { lower, upper })
    }

    /// The lower bound of each parameter (`-inf` where open).
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// The upper bound of each parameter (`+inf` where open).
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// Number of parameters covered by this box.
    pub fn len(&self) -> usize {
        self.lower.len()
    }

    /// `true` when the box has zero parameters.
    pub fn is_empty(&self) -> bool {
        self.lower.is_empty()
    }
}

/// A minimizer of a cost function over a parameter vector.
pub trait Optimizer {
    /// Minimizes `cost` from `start`. The cost function is called at least once.
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>>;
}

type Failure<E> = OptimizeError<E>;

fn invalid<E>(message: impl Into<String>) -> Failure<E> {
    OptimizeError::InvalidOptions(message.into())
}

fn positive<E>(name: &str, v: f64) -> Result<(), Failure<E>> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be positive and finite")))
    }
}

fn non_negative<E>(name: &str, v: f64) -> Result<(), Failure<E>> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be non-negative and finite")))
    }
}

fn unit_interval<E>(name: &str, v: f64) -> Result<(), Failure<E>> {
    if v.is_finite() && (0.0..1.0).contains(&v) {
        Ok(())
    } else {
        Err(invalid(format!("{name} must be in [0, 1)")))
    }
}

fn check_start<E>(start: &[f64]) -> Result<(), Failure<E>> {
    if start.is_empty() {
        return Err(invalid("start is empty"));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizeError::NonFinite);
    }
    Ok(())
}

fn check_bounds<E>(bounds: Option<&Bounds>, start: &[f64]) -> Result<(), Failure<E>> {
    let Some(bounds) = bounds else {
        return Ok(());
    };
    if bounds.len() != start.len() {
        return Err(invalid(format!(
            "bounds has {} entries for {} parameters",
            bounds.len(),
            start.len()
        )));
    }
    for (i, (&x, (&lo, &hi))) in start
        .iter()
        .zip(bounds.lower.iter().zip(&bounds.upper))
        .enumerate()
    {
        if x < lo || x > hi {
            return Err(invalid(format!(
                "start[{i}] = {x} is outside bounds [{lo}, {hi}]"
            )));
        }
    }
    Ok(())
}

fn clip_value(v: f64, lower: f64, upper: f64) -> f64 {
    if v.is_nan() {
        v
    } else {
        v.max(lower).min(upper)
    }
}

fn projected_max_norm(x: &[f64], gradient: &[f64], bounds: &Bounds) -> f64 {
    let mut m = 0.0f64;
    for ((&xi, &gi), (&lo, &hi)) in x
        .iter()
        .zip(gradient)
        .zip(bounds.lower.iter().zip(&bounds.upper))
    {
        let pg = if (xi == lo && gi > 0.0) || (xi == hi && gi < 0.0) {
            0.0
        } else {
            gi
        };
        m = m.max(pg.abs());
    }
    m
}

/// Calls the cost function, counts the calls and checks what comes back.
struct Evaluator<'a, E> {
    cost: &'a mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
    n: usize,
    count: usize,
}

impl<E> Evaluator<'_, E> {
    /// The value, and the gradient when `need_gradient` (an empty vector otherwise).
    fn call(&mut self, x: &[f64], need_gradient: bool) -> Result<(f64, Vec<f64>), Failure<E>> {
        if x.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::NonFinite);
        }
        self.count += 1;
        let evaluation = (self.cost)(x).map_err(OptimizeError::Cost)?;
        if !evaluation.value.is_finite() {
            return Err(OptimizeError::NonFinite);
        }
        if !need_gradient {
            return Ok((evaluation.value, Vec::new()));
        }
        let gradient = evaluation.gradient.ok_or(OptimizeError::GradientRequired)?;
        if gradient.len() != self.n {
            return Err(OptimizeError::DimensionMismatch {
                expected: self.n,
                got: gradient.len(),
            });
        }
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::NonFinite);
        }
        Ok((evaluation.value, gradient))
    }
}

fn max_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, a| m.max(a.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The stopping tests shared by the gradient-based optimizers, run on the point of
/// iteration `k` once its value and gradient norm are known.
fn tolerance_stop(
    k: usize,
    gradient_norm: f64,
    gradient_tolerance: f64,
    value_tolerance: f64,
    value: f64,
    previous: f64,
) -> Option<StopReason> {
    if gradient_norm <= gradient_tolerance {
        return Some(StopReason::GradientTolerance);
    }
    if k > 0
        && value_tolerance > 0.0
        && (value - previous).abs() <= value_tolerance * value.abs().max(1.0)
    {
        return Some(StopReason::ValueTolerance);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn finish(
    x: Vec<f64>,
    value: f64,
    iterations: usize,
    evaluations: usize,
    reason: StopReason,
    history: Vec<Step>,
) -> OptimizeResult {
    OptimizeResult {
        x,
        value,
        iterations,
        evaluations,
        converged: matches!(
            reason,
            StopReason::GradientTolerance
                | StopReason::ValueTolerance
                | StopReason::SimplexTolerance
        ),
        reason,
        history,
    }
}

/// Gradient descent with heavy-ball momentum: `v ← μ·v − η·g`, `x ← x + v`.
#[derive(Clone, Debug)]
pub struct GradientDescent {
    pub learning_rate: f64,
    pub momentum: f64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// Optional box bounds on the parameters.
    pub bounds: Option<Bounds>,
}

impl Default for GradientDescent {
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            momentum: 0.0,
            max_iterations: 1000,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            bounds: None,
        }
    }
}

impl Optimizer for GradientDescent {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("learning_rate", self.learning_rate)?;
        unit_interval("momentum", self.momentum)?;
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;

        let mut ev = Evaluator {
            cost,
            n: start.len(),
            count: 0,
        };
        let mut x = start.to_vec();
        let mut velocity = vec![0.0; x.len()];
        let mut history = Vec::new();
        let mut previous = f64::NAN;
        let mut k = 0;
        loop {
            let (value, gradient) = ev.call(&x, true)?;
            let grad_norm = match &self.bounds {
                Some(bounds) => projected_max_norm(&x, &gradient, bounds),
                None => max_norm(&gradient),
            };
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
            });
            let stop = tolerance_stop(
                k,
                grad_norm,
                self.gradient_tolerance,
                self.value_tolerance,
                value,
                previous,
            )
            .or((k == self.max_iterations).then_some(StopReason::MaxIterations));
            if let Some(reason) = stop {
                return Ok(finish(x, value, k, ev.count, reason, history));
            }
            if let Some(bounds) = &self.bounds {
                for (((xi, vi), gi), (&lo, &hi)) in x
                    .iter_mut()
                    .zip(&mut velocity)
                    .zip(&gradient)
                    .zip(bounds.lower.iter().zip(&bounds.upper))
                {
                    *vi = self.momentum * *vi - self.learning_rate * gi;
                    let next = clip_value(*xi + *vi, lo, hi);
                    *vi = next - *xi;
                    *xi = next;
                }
            } else {
                for ((xi, vi), gi) in x.iter_mut().zip(&mut velocity).zip(&gradient) {
                    *vi = self.momentum * *vi - self.learning_rate * gi;
                    *xi += *vi;
                }
            }
            previous = value;
            k += 1;
        }
    }
}

/// Adam (Kingma and Ba) with bias correction.
#[derive(Clone, Debug)]
pub struct Adam {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// Optional box bounds on the parameters.
    pub bounds: Option<Bounds>,
}

impl Default for Adam {
    fn default() -> Self {
        Self {
            learning_rate: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            max_iterations: 1000,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            bounds: None,
        }
    }
}

impl Optimizer for Adam {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("learning_rate", self.learning_rate)?;
        unit_interval("beta1", self.beta1)?;
        unit_interval("beta2", self.beta2)?;
        positive("epsilon", self.epsilon)?;
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;

        let mut ev = Evaluator {
            cost,
            n: start.len(),
            count: 0,
        };
        let mut x = start.to_vec();
        let mut first = vec![0.0; x.len()];
        let mut second = vec![0.0; x.len()];
        // β₁ᵗ and β₂ᵗ as running products, so no `powf` is involved.
        let (mut b1t, mut b2t) = (1.0, 1.0);
        let mut history = Vec::new();
        let mut previous = f64::NAN;
        let mut k = 0;
        loop {
            let (value, gradient) = ev.call(&x, true)?;
            let grad_norm = match &self.bounds {
                Some(bounds) => projected_max_norm(&x, &gradient, bounds),
                None => max_norm(&gradient),
            };
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
            });
            let stop = tolerance_stop(
                k,
                grad_norm,
                self.gradient_tolerance,
                self.value_tolerance,
                value,
                previous,
            )
            .or((k == self.max_iterations).then_some(StopReason::MaxIterations));
            if let Some(reason) = stop {
                return Ok(finish(x, value, k, ev.count, reason, history));
            }
            b1t *= self.beta1;
            b2t *= self.beta2;
            if let Some(bounds) = &self.bounds {
                for i in 0..x.len() {
                    let g = gradient[i];
                    first[i] = self.beta1 * first[i] + (1.0 - self.beta1) * g;
                    second[i] = self.beta2 * second[i] + (1.0 - self.beta2) * g * g;
                    let m_hat = first[i] / (1.0 - b1t);
                    let s_hat = second[i] / (1.0 - b2t);
                    let next = x[i] - self.learning_rate * m_hat / (s_hat.sqrt() + self.epsilon);
                    x[i] = clip_value(next, bounds.lower[i], bounds.upper[i]);
                }
            } else {
                for i in 0..x.len() {
                    let g = gradient[i];
                    first[i] = self.beta1 * first[i] + (1.0 - self.beta1) * g;
                    second[i] = self.beta2 * second[i] + (1.0 - self.beta2) * g * g;
                    let m_hat = first[i] / (1.0 - b1t);
                    let s_hat = second[i] / (1.0 - b2t);
                    x[i] -= self.learning_rate * m_hat / (s_hat.sqrt() + self.epsilon);
                }
            }
            previous = value;
            k += 1;
        }
    }
}

/// Limited-memory BFGS with a backtracking line search on the Armijo condition.
#[derive(Clone, Debug)]
pub struct Lbfgs {
    /// Number of `(s, y)` pairs kept.
    pub memory: usize,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// Step halvings tried per iteration before the run gives up.
    pub max_line_search_steps: usize,
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iterations: 200,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            max_line_search_steps: 30,
        }
    }
}

const ARMIJO: f64 = 1e-4;
const CURVATURE: f64 = 1e-10;

impl Optimizer for Lbfgs {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        if self.memory == 0 {
            return Err(invalid("memory must be at least 1"));
        }
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;

        let mut ev = Evaluator {
            cost,
            n: start.len(),
            count: 0,
        };
        let mut x = start.to_vec();
        let (mut value, mut gradient) = ev.call(&x, true)?;
        // Pairs (s, y, 1/sᵀy), oldest first.
        let mut pairs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
        let mut history = Vec::new();
        let mut previous = f64::NAN;
        let mut k = 0;
        loop {
            let grad_norm = max_norm(&gradient);
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
            });
            let stop = tolerance_stop(
                k,
                grad_norm,
                self.gradient_tolerance,
                self.value_tolerance,
                value,
                previous,
            )
            .or((k == self.max_iterations).then_some(StopReason::MaxIterations));
            if let Some(reason) = stop {
                return Ok(finish(x, value, k, ev.count, reason, history));
            }

            let mut direction = two_loop(&gradient, &pairs);
            let mut slope = dot(&gradient, &direction);
            if slope >= 0.0 {
                // Not a descent direction: forget the memory, go downhill.
                pairs.clear();
                direction = gradient.iter().map(|g| -g).collect();
                slope = dot(&gradient, &direction);
            }
            let mut alpha = if pairs.is_empty() {
                (1.0 / dot(&gradient, &gradient).sqrt()).min(1.0)
            } else {
                1.0
            };

            let mut accepted = None;
            for _ in 0..=self.max_line_search_steps {
                let candidate: Vec<f64> = x
                    .iter()
                    .zip(&direction)
                    .map(|(xi, di)| xi + alpha * di)
                    .collect();
                let (v, g) = ev.call(&candidate, true)?;
                if v <= value + ARMIJO * alpha * slope {
                    accepted = Some((candidate, v, g));
                    break;
                }
                alpha *= 0.5;
            }
            let Some((next_x, next_value, next_gradient)) = accepted else {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::MaxIterations,
                    history,
                ));
            };

            let s: Vec<f64> = next_x.iter().zip(&x).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = next_gradient
                .iter()
                .zip(&gradient)
                .map(|(a, b)| a - b)
                .collect();
            let sy = dot(&s, &y);
            if sy > CURVATURE * dot(&s, &s).sqrt() * dot(&y, &y).sqrt() {
                if pairs.len() == self.memory {
                    pairs.remove(0);
                }
                pairs.push((s, y, 1.0 / sy));
            }
            previous = value;
            x = next_x;
            value = next_value;
            gradient = next_gradient;
            k += 1;
        }
    }
}

/// The L-BFGS direction `−H·g` from the stored pairs (steepest descent when empty).
fn two_loop(gradient: &[f64], pairs: &[(Vec<f64>, Vec<f64>, f64)]) -> Vec<f64> {
    let mut q = gradient.to_vec();
    let mut alphas = vec![0.0; pairs.len()];
    for (i, (s, y, rho)) in pairs.iter().enumerate().rev() {
        alphas[i] = rho * dot(s, &q);
        for (qj, yj) in q.iter_mut().zip(y) {
            *qj -= alphas[i] * yj;
        }
    }
    if let Some((s, y, _)) = pairs.last() {
        let scale = dot(s, y) / dot(y, y);
        for qj in &mut q {
            *qj *= scale;
        }
    }
    for (i, (s, y, rho)) in pairs.iter().enumerate() {
        let beta = rho * dot(y, &q);
        for (qj, sj) in q.iter_mut().zip(s) {
            *qj += sj * (alphas[i] - beta);
        }
    }
    q.iter().map(|v| -v).collect()
}

/// Simultaneous perturbation stochastic approximation (Spall): two cost evaluations
/// per iteration whatever the number of parameters, and no gradient needed.
#[derive(Clone, Debug)]
pub struct Spsa {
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
}

impl Default for Spsa {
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
        }
    }
}

impl Optimizer for Spsa {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("a", self.a)?;
        positive("c", self.c)?;
        non_negative("big_a", self.big_a)?;
        positive("alpha", self.alpha)?;
        positive("gamma", self.gamma)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;

        let mut ev = Evaluator {
            cost,
            n: start.len(),
            count: 0,
        };
        let mut rng = SeededRng::new(self.seed);
        let mut x = start.to_vec();
        let mut history = Vec::new();
        for k in 0..self.max_iterations {
            let kf = k as f64;
            let a_k = self.a / (self.big_a + kf + 1.0).powf(self.alpha);
            let c_k = self.c / (kf + 1.0).powf(self.gamma);
            let delta: Vec<f64> = (0..x.len())
                .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
                .collect();
            let (plus, minus): (Vec<f64>, Vec<f64>) = if let Some(bounds) = &self.bounds {
                let plus = x
                    .iter()
                    .zip(&delta)
                    .zip(bounds.lower.iter().zip(&bounds.upper))
                    .map(|((v, d), (&lo, &hi))| clip_value(v + c_k * d, lo, hi))
                    .collect();
                let minus = x
                    .iter()
                    .zip(&delta)
                    .zip(bounds.lower.iter().zip(&bounds.upper))
                    .map(|((v, d), (&lo, &hi))| clip_value(v - c_k * d, lo, hi))
                    .collect();
                (plus, minus)
            } else {
                let plus = x.iter().zip(&delta).map(|(v, d)| v + c_k * d).collect();
                let minus = x.iter().zip(&delta).map(|(v, d)| v - c_k * d).collect();
                (plus, minus)
            };
            let (f_plus, _) = ev.call(&plus, false)?;
            let (f_minus, _) = ev.call(&minus, false)?;
            history.push(Step {
                iteration: k,
                value: 0.5 * (f_plus + f_minus),
                gradient_norm: None,
            });
            // 1/Δᵢ = Δᵢ for a ±1 draw.
            let slope = (f_plus - f_minus) / (2.0 * c_k);
            if let Some(bounds) = &self.bounds {
                for ((xi, di), (&lo, &hi)) in x
                    .iter_mut()
                    .zip(&delta)
                    .zip(bounds.lower.iter().zip(&bounds.upper))
                {
                    *xi = clip_value(*xi - a_k * slope * di, lo, hi);
                }
            } else {
                for (xi, di) in x.iter_mut().zip(&delta) {
                    *xi -= a_k * slope * di;
                }
            }
        }
        let (value, _) = ev.call(&x, false)?;
        history.push(Step {
            iteration: self.max_iterations,
            value,
            gradient_norm: None,
        });
        Ok(finish(
            x,
            value,
            self.max_iterations,
            ev.count,
            StopReason::MaxIterations,
            history,
        ))
    }
}

/// The Nelder–Mead downhill simplex method, value only (a gradient the cost returns is
/// ignored). It follows SciPy 1.15.3's `_minimize_neldermead` step for step, with its
/// arithmetic in the same order (`docs/optimizer-extensions.md`, D2).
#[derive(Clone, Debug)]
pub struct NelderMead {
    /// Gao and Han's dimension-dependent coefficients instead of the standard ones.
    pub adaptive: bool,
    /// Stop when every component of every vertex is within `xatol` of the best vertex…
    pub xatol: f64,
    /// …and every vertex value is within `fatol` of the best value.
    pub fatol: f64,
    /// Limit on completed simplex updates. With both limits `None`, SciPy's defaults
    /// apply: `200·n − 1` updates (SciPy's `maxiter = 200·n`, its count starting at 1)
    /// and `200·n` evaluations. A limit that is set applies alone.
    pub max_iterations: Option<usize>,
    /// Limit on cost evaluations, the initial simplex included; at least `n + 1`. The
    /// run stops before an evaluation that would pass it.
    pub max_evaluations: Option<usize>,
    /// `n + 1` vertices of length `n` replacing the default simplex around `start`.
    pub initial_simplex: Option<Vec<Vec<f64>>>,
    /// Optional box bounds: trial points are clipped to the box before evaluation.
    pub bounds: Option<Bounds>,
}

impl Default for NelderMead {
    fn default() -> Self {
        Self {
            adaptive: false,
            xatol: 1e-4,
            fatol: 1e-4,
            max_iterations: None,
            max_evaluations: None,
            initial_simplex: None,
            bounds: None,
        }
    }
}

/// Reflection, expansion, contraction and shrink coefficients `(ρ, χ, ψ, σ)`.
struct SimplexCoefficients {
    rho: f64,
    chi: f64,
    psi: f64,
    sigma: f64,
}

impl SimplexCoefficients {
    fn new(adaptive: bool, n: usize) -> Self {
        if adaptive {
            // SciPy: `dim = float(len(x0))`, then the expressions below in this order.
            let dim = n as f64;
            Self {
                rho: 1.0,
                chi: 1.0 + 2.0 / dim,
                psi: 0.75 - 1.0 / (2.0 * dim),
                sigma: 1.0 - 1.0 / dim,
            }
        } else {
            Self {
                rho: 1.0,
                chi: 2.0,
                psi: 0.5,
                sigma: 0.5,
            }
        }
    }
}

fn clip_point(x: &mut [f64], bounds: Option<&Bounds>) {
    if let Some(bounds) = bounds {
        for ((xi, &lo), &hi) in x.iter_mut().zip(&bounds.lower).zip(&bounds.upper) {
            *xi = clip_value(*xi, lo, hi);
        }
    }
}

/// `a·x̄ − b·v` component-wise, SciPy's `a * xbar - b * sim[-1]`.
fn affine(a: f64, xbar: &[f64], b: f64, v: &[f64]) -> Vec<f64> {
    xbar.iter().zip(v).map(|(x, w)| a * x - b * w).collect()
}

/// Sorts the vertices by value with a stable sort (equal values keep their order).
fn sort_simplex(sim: &mut Vec<Vec<f64>>, fsim: &mut Vec<f64>) {
    let mut order: Vec<usize> = (0..fsim.len()).collect();
    // The values are finite (the evaluator rejects others), so `partial_cmp` always
    // answers; `Equal` keeps `-0.0` and `0.0` tied, as NumPy's comparison does.
    order.sort_by(|&a, &b| {
        fsim[a]
            .partial_cmp(&fsim[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    *sim = order.iter().map(|&j| sim[j].clone()).collect();
    *fsim = order.iter().map(|&j| fsim[j]).collect();
}

impl NelderMead {
    /// The `(max updates, max evaluations)` pair after SciPy's defaulting rules.
    fn limits(&self, n: usize) -> (usize, usize) {
        let default = n.saturating_mul(200);
        match (self.max_iterations, self.max_evaluations) {
            (None, None) => (default - 1, default),
            (Some(m), None) => (m, usize::MAX),
            (None, Some(e)) => (usize::MAX, e),
            (Some(m), Some(e)) => (m, e),
        }
    }

    /// The initial simplex, before bounds are applied.
    fn initial<E>(&self, start: &[f64]) -> Result<Vec<Vec<f64>>, Failure<E>> {
        let n = start.len();
        if let Some(given) = &self.initial_simplex {
            if given.len() != n + 1 || given.iter().any(|v| v.len() != n) {
                return Err(invalid(format!(
                    "initial_simplex must have {} vertices of length {n}",
                    n + 1
                )));
            }
            if given.iter().flatten().any(|v| !v.is_finite()) {
                return Err(OptimizeError::NonFinite);
            }
            return Ok(given.clone());
        }
        let mut sim = vec![start.to_vec()];
        for k in 0..n {
            let mut y = start.to_vec();
            y[k] = if y[k] != 0.0 {
                (1.0 + 0.05) * y[k]
            } else {
                0.00025
            };
            sim.push(y);
        }
        Ok(sim)
    }
}

/// Evaluates `x` unless the evaluation limit is reached (`None` then).
fn limited_value<E>(
    ev: &mut Evaluator<'_, E>,
    x: &[f64],
    limit: usize,
) -> Result<Option<f64>, Failure<E>> {
    if ev.count >= limit {
        return Ok(None);
    }
    ev.call(x, false).map(|(value, _)| Some(value))
}

/// One simplex update on a sorted simplex. `Ok(false)` when it stopped before an
/// evaluation that would pass `limit`; the simplex then holds only evaluated vertices.
fn simplex_update<E>(
    sim: &mut [Vec<f64>],
    fsim: &mut [f64],
    ev: &mut Evaluator<'_, E>,
    c: &SimplexCoefficients,
    bounds: Option<&Bounds>,
    limit: usize,
) -> Result<bool, Failure<E>> {
    let n = sim.len() - 1;
    // SciPy: `np.add.reduce(sim[:-1], 0) / N`, rows added in vertex order.
    let mut xbar = sim[0].clone();
    for vertex in &sim[1..n] {
        for (s, v) in xbar.iter_mut().zip(vertex) {
            *s += v;
        }
    }
    let nf = n as f64;
    for s in &mut xbar {
        *s /= nf;
    }
    let worst = sim[n].clone();

    let mut xr = affine(1.0 + c.rho, &xbar, c.rho, &worst);
    clip_point(&mut xr, bounds);
    let Some(fxr) = limited_value(ev, &xr, limit)? else {
        return Ok(false);
    };

    if fxr < fsim[0] {
        let mut xe = affine(1.0 + c.rho * c.chi, &xbar, c.rho * c.chi, &worst);
        clip_point(&mut xe, bounds);
        let Some(fxe) = limited_value(ev, &xe, limit)? else {
            return Ok(false);
        };
        if fxe < fxr {
            sim[n] = xe;
            fsim[n] = fxe;
        } else {
            sim[n] = xr;
            fsim[n] = fxr;
        }
        return Ok(true);
    }
    if fxr < fsim[n - 1] {
        sim[n] = xr;
        fsim[n] = fxr;
        return Ok(true);
    }
    if fxr < fsim[n] {
        // Outside contraction.
        let mut xc = affine(1.0 + c.psi * c.rho, &xbar, c.psi * c.rho, &worst);
        clip_point(&mut xc, bounds);
        let Some(fxc) = limited_value(ev, &xc, limit)? else {
            return Ok(false);
        };
        if fxc <= fxr {
            sim[n] = xc;
            fsim[n] = fxc;
            return Ok(true);
        }
    } else {
        // Inside contraction: `(1 − ψ)·x̄ + ψ·v_n`.
        let mut xcc: Vec<f64> = xbar
            .iter()
            .zip(&worst)
            .map(|(x, w)| (1.0 - c.psi) * x + c.psi * w)
            .collect();
        clip_point(&mut xcc, bounds);
        let Some(fxcc) = limited_value(ev, &xcc, limit)? else {
            return Ok(false);
        };
        if fxcc < fsim[n] {
            sim[n] = xcc;
            fsim[n] = fxcc;
            return Ok(true);
        }
    }
    // Shrink toward the best vertex. Each vertex moves only once it is evaluated
    // (owner decision 6: SciPy moves it first and may leave a stale value).
    for j in 1..=n {
        let mut v: Vec<f64> = sim[0]
            .iter()
            .zip(&sim[j])
            .map(|(b, x)| b + c.sigma * (x - b))
            .collect();
        clip_point(&mut v, bounds);
        let Some(fv) = limited_value(ev, &v, limit)? else {
            return Ok(false);
        };
        sim[j] = v;
        fsim[j] = fv;
    }
    Ok(true)
}

/// The simplex a Nelder–Mead run ended with (SciPy's `final_simplex`), sorted by value.
#[derive(Clone, Debug, PartialEq)]
pub struct Simplex {
    /// The `n + 1` vertices, best first.
    pub vertices: Vec<Vec<f64>>,
    /// The cost at each vertex, in the same order.
    pub values: Vec<f64>,
}

impl Optimizer for NelderMead {
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.minimize_with_simplex(cost, start)
            .map(|(result, _)| result)
    }
}

impl NelderMead {
    /// [`Optimizer::minimize`], also returning the final simplex. Every vertex's value
    /// was computed at that vertex, whatever stopped the run.
    pub fn minimize_with_simplex<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<(OptimizeResult, Simplex), OptimizeError<E>> {
        non_negative("xatol", self.xatol)?;
        non_negative("fatol", self.fatol)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;
        let n = start.len();
        let (max_updates, max_evaluations) = self.limits(n);
        if max_evaluations < n + 1 {
            return Err(invalid(format!(
                "max_evaluations must be at least {} (the initial simplex)",
                n + 1
            )));
        }
        let mut sim = self.initial(start)?;
        if let Some(bounds) = &self.bounds {
            // Reflect components above the upper bound into the box, then clip.
            for vertex in &mut sim {
                for ((v, &lo), &hi) in vertex.iter_mut().zip(&bounds.lower).zip(&bounds.upper) {
                    if *v > hi {
                        *v = 2.0 * hi - *v;
                    }
                    *v = clip_value(*v, lo, hi);
                }
            }
        }
        let coefficients = SimplexCoefficients::new(self.adaptive, n);

        let mut ev = Evaluator { cost, n, count: 0 };
        let mut fsim = Vec::with_capacity(n + 1);
        for vertex in &sim {
            fsim.push(ev.call(vertex, false)?.0);
        }
        sort_simplex(&mut sim, &mut fsim);
        let mut history = vec![Step {
            iteration: 0,
            value: fsim[0],
            gradient_norm: None,
        }];
        let mut k = 0;
        loop {
            let stop = if ev.count >= max_evaluations {
                Some(StopReason::MaxEvaluations)
            } else if k >= max_updates {
                Some(StopReason::MaxIterations)
            } else {
                let spread = sim[1..]
                    .iter()
                    .flat_map(|v| v.iter().zip(&sim[0]).map(|(a, b)| (a - b).abs()))
                    .fold(f64::NEG_INFINITY, f64::max);
                let value_spread = fsim[1..]
                    .iter()
                    .map(|f| (fsim[0] - f).abs())
                    .fold(f64::NEG_INFINITY, f64::max);
                (spread <= self.xatol && value_spread <= self.fatol)
                    .then_some(StopReason::SimplexTolerance)
            };
            if let Some(reason) = stop {
                let result = finish(sim[0].clone(), fsim[0], k, ev.count, reason, history);
                return Ok((
                    result,
                    Simplex {
                        vertices: sim,
                        values: fsim,
                    },
                ));
            }
            let completed = simplex_update(
                &mut sim,
                &mut fsim,
                &mut ev,
                &coefficients,
                self.bounds.as_ref(),
                max_evaluations,
            )?;
            sort_simplex(&mut sim, &mut fsim);
            if completed {
                k += 1;
                history.push(Step {
                    iteration: k,
                    value: fsim[0],
                    gradient_norm: None,
                });
            }
        }
    }
}
