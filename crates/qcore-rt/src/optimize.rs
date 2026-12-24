//! Optimizers for variational algorithms (`docs/optimizers.md`,
//! `docs/optimizer-extensions.md`, `docs/natural-gradient-newton.md`): gradient descent
//! with momentum, Adam, L-BFGS, SPSA, Nelder–Mead, COBYLA with inequality constraints
//! (`docs/cobyla-constraints.md`), CMA-ES (`docs/cma-es.md`), quantum natural gradient and
//! damped Newton behind one [`Optimizer`] interface over a cost function.
//!
//! Every optimizer is single-threaded sequential `f64` arithmetic in a fixed order, so
//! the same cost function, start and options give the same result bit for bit. The
//! only randomness of SPSA and CMA-ES is their own [`SeededRng`].

use crate::linalg;
use crate::metric::MetricApprox;
use qcore_sim::{Hessian, SeededRng};
use std::fmt;

mod cma_es;
mod cobyla;
mod dcsrch;
mod icans;
mod lbfgsb;
mod newton_cg;
mod qn_spsa;
mod trust_ncg;

pub use cma_es::CmaEs;
pub use cobyla::{Cobyla, Constraints};
pub use icans::Icans;
pub use lbfgsb::LbfgsB;
pub use newton_cg::NewtonCg;
pub use qn_spsa::{Fidelity, QnSpsa};
pub use trust_ncg::TrustNcg;

/// MINPACK-2's `dcsrch` line search (`docs/newton-cg-lbfgsb.md` D3). Public for the
/// SciPy fixture tests; not part of the stable API.
#[doc(hidden)]
pub use dcsrch::{dcsrch, Dcsrch, DcsrchOptions, DcsrchResult, DcsrchTask};

/// The value of a cost function at one point, and its gradient when it can give one.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    pub value: f64,
    /// One entry per parameter, or `None` for a value-only cost.
    pub gradient: Option<Vec<f64>>,
    /// The metric tensor `g`, row-major `P × P`, or `None`. Read only by the quantum
    /// natural-gradient optimizer (`docs/natural-gradient-newton.md` D1), which reads
    /// its lower triangle.
    pub metric: Option<Vec<f64>>,
    /// The Hessian, row-major `P × P`, or `None`. Read only by the Newton optimizer
    /// (`docs/natural-gradient-newton.md` D1), which reads its lower triangle.
    pub hessian: Option<Vec<f64>>,
    /// Shots this evaluation spent, when the cost reports them
    /// (`docs/shot-aware-optimization.md` D3).
    pub shots: Option<u64>,
    /// The standard error of `value`, when the cost estimates it from shots.
    pub value_std_error: Option<f64>,
    /// The standard error of each gradient component (`P` entries), when the cost
    /// estimates the gradient from shots.
    pub gradient_std_errors: Option<Vec<f64>>,
}

impl Evaluation {
    /// A value without a gradient (all SPSA needs).
    pub fn value_only(value: f64) -> Self {
        Self {
            value,
            gradient: None,
            metric: None,
            hessian: None,
            shots: None,
            value_std_error: None,
            gradient_std_errors: None,
        }
    }

    /// A value with its gradient.
    pub fn with_gradient(value: f64, gradient: Vec<f64>) -> Self {
        Self {
            value,
            gradient: Some(gradient),
            metric: None,
            hessian: None,
            shots: None,
            value_std_error: None,
            gradient_std_errors: None,
        }
    }

    /// A value with its gradient and the metric tensor (row-major `P × P`).
    pub fn with_metric(value: f64, gradient: Vec<f64>, metric: Vec<f64>) -> Self {
        Self {
            value,
            gradient: Some(gradient),
            metric: Some(metric),
            hessian: None,
            shots: None,
            value_std_error: None,
            gradient_std_errors: None,
        }
    }

    /// A value with its gradient and the Hessian (row-major `P × P`).
    pub fn with_hessian(value: f64, gradient: Vec<f64>, hessian: Vec<f64>) -> Self {
        Self {
            value,
            gradient: Some(gradient),
            metric: None,
            hessian: Some(hessian),
            shots: None,
            value_std_error: None,
            gradient_std_errors: None,
        }
    }

    /// This evaluation with the shots it spent.
    pub fn with_shots(self, shots: u64) -> Self {
        Self {
            shots: Some(shots),
            ..self
        }
    }

    /// This evaluation with the standard errors of its value and gradient components.
    pub fn with_std_errors(
        self,
        value_std_error: Option<f64>,
        gradient_std_errors: Option<Vec<f64>>,
    ) -> Self {
        Self {
            value_std_error,
            gradient_std_errors,
            ..self
        }
    }
}

/// A cost function that receives a [`Request`] with every call
/// (`docs/shot-aware-optimization.md` D1).
pub type RequestedCost<'a, E> = dyn FnMut(&[f64], &Request) -> Result<Evaluation, E> + 'a;

/// What an optimizer asks of one cost evaluation (`docs/shot-aware-optimization.md`
/// D1). The value is always requested. A cost may return more than it was asked (the
/// optimizer ignores or reuses it) but not less: a missing requested part fails as
/// [`OptimizeError::GradientRequired`], [`OptimizeError::MetricRequired`] or
/// [`OptimizeError::HessianRequired`]. Shots are a request, not a contract: the
/// optimizer reads only what the cost reports in [`Evaluation::shots`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Request {
    pub gradient: bool,
    pub metric: bool,
    pub hessian: bool,
    /// Shots for the value's estimate; `None`: the cost chooses.
    pub value_shots: Option<u64>,
    /// Shots per gradient component (`P` entries); `None`: the cost chooses.
    pub gradient_shots: Option<Vec<u64>>,
    /// Which part of the metric is asked for; read only when `metric` is true
    /// (`docs/shot-based-metrics.md` D4). A cost may return more.
    pub metric_approx: MetricApprox,
    /// Shots per metric circuit; `None`: the cost chooses. Read only when `metric` is
    /// true.
    pub metric_shots: Option<u64>,
}

impl Request {
    /// The value only.
    pub fn value() -> Self {
        Self::default()
    }

    /// The value and the gradient.
    pub fn with_gradient() -> Self {
        Self {
            gradient: true,
            ..Self::default()
        }
    }

    /// This request with the gradient asked for or not.
    pub fn gradient(self, gradient: bool) -> Self {
        Self { gradient, ..self }
    }

    /// This request with the metric tensor asked for or not.
    pub fn metric(self, metric: bool) -> Self {
        Self { metric, ..self }
    }

    /// This request with the Hessian asked for or not.
    pub fn hessian(self, hessian: bool) -> Self {
        Self { hessian, ..self }
    }

    /// This request with shots for the value.
    pub fn with_value_shots(self, shots: Option<u64>) -> Self {
        Self {
            value_shots: shots,
            ..self
        }
    }

    /// This request with the part of the metric asked for.
    pub fn with_metric_approx(self, metric_approx: MetricApprox) -> Self {
        Self {
            metric_approx,
            ..self
        }
    }

    /// This request with shots per metric circuit.
    pub fn with_metric_shots(self, shots: Option<u64>) -> Self {
        Self {
            metric_shots: shots,
            ..self
        }
    }

    /// This request with shots per gradient component.
    pub fn with_gradient_shots(self, shots: Option<Vec<u64>>) -> Self {
        Self {
            gradient_shots: shots,
            ..self
        }
    }
}

/// The value, gradient and Hessian of [`crate::hessian`], so
/// `qcore_rt::hessian(..).map(Evaluation::from)` is a Newton cost.
impl From<Hessian> for Evaluation {
    fn from(h: Hessian) -> Self {
        Self::with_hessian(h.value, h.gradient, h.hessian)
    }
}

/// Why a run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The optimizer's gradient test (see its `gradient_tolerance`).
    GradientTolerance,
    /// `|f_k − f_{k−1}| ≤ value_tolerance · max(1, |f_k|)`. CMA-ES: the costs of the last
    /// generations lie within `value_tolerance` (see [`CmaEs`]).
    ValueTolerance,
    /// The iteration limit, or (L-BFGS) a line search that found no acceptable step.
    MaxIterations,
    /// Nelder–Mead: the simplex is within `xatol` of its best vertex in every component
    /// and its values within `fatol` of the best value.
    SimplexTolerance,
    /// Nelder–Mead and COBYLA: the next evaluation would pass `max_evaluations`. CMA-ES:
    /// the next generation would.
    MaxEvaluations,
    /// Newton-CG: the step just taken has `‖Δx‖₁ ≤ P · step_tolerance` (SciPy's `xtol`
    /// test, `docs/newton-cg-lbfgsb.md` D1). CMA-ES: every parameter's standard deviation
    /// is below `step_tolerance`.
    StepTolerance,
    /// The next iteration's requested shots would pass the optimizer's `shot_budget`
    /// (`docs/shot-aware-optimization.md` D6).
    ShotBudget,
    /// COBYLA: the trust region reached `final_radius` and a point within the
    /// feasibility tolerance is returned (`docs/cobyla-constraints.md` D4).
    RadiusTolerance,
    /// COBYLA: the trust region reached `final_radius`, but no evaluated point is within
    /// the feasibility tolerance.
    Infeasible,
    /// COBYLA: rounding errors damaged the simplex, or a step is NaN. CMA-ES: the
    /// covariance is too ill-conditioned to go on.
    RoundingErrors,
    /// CMA-ES: the standard deviation grew to `1e4` times `initial_step`
    /// (`docs/cma-es.md` D4). The cost has no minimum, or `initial_step` was far too
    /// small.
    Diverged,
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
    /// Shots the cost reported up to and including this step, or `None` once one
    /// evaluation reported none (`docs/shot-aware-optimization.md` D3).
    pub shots: Option<u64>,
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
    /// Calls of the cost function, including the follow-up calls that fetch the parts
    /// an accepted trial point lacks (`docs/shot-aware-optimization.md` D2).
    pub evaluations: usize,
    /// `true` when the run stopped on a tolerance (never for SPSA; for COBYLA see
    /// [`Cobyla`]).
    pub converged: bool,
    pub reason: StopReason,
    /// One entry per iteration, the start included.
    pub history: Vec<Step>,
    /// Shots the cost reported over the run, follow-up calls included, or `None` when
    /// one evaluation reported none (`docs/shot-aware-optimization.md` D3).
    pub shots: Option<u64>,
    /// COBYLA: the greatest constraint violation at `x`, `max(0, −g_1(x), …)`, bounds
    /// included. `None` for every other optimizer.
    pub max_violation: Option<f64>,
}

/// Why a run failed.
#[derive(Debug)]
pub enum OptimizeError<E> {
    /// The cost function's own error, passed through.
    Cost(E),
    /// A gradient-based optimizer got a value-only evaluation.
    GradientRequired,
    /// The quantum natural-gradient optimizer got an evaluation without a metric.
    MetricRequired,
    /// The Newton optimizer got an evaluation without a Hessian.
    HessianRequired,
    /// A gradient whose length is not the number of parameters `P`, or a metric or
    /// Hessian whose length is not `P²`, or a constraint that returns another number of
    /// values than at the start.
    DimensionMismatch { expected: usize, got: usize },
    /// A matrix the optimizer factorises (`g + εI` for the natural gradient) is not
    /// positive definite: the Cholesky pivot `pivot` is not above `1e-12` times the
    /// largest diagonal entry.
    NotPositiveDefinite { pivot: usize },
    /// A parameter, value, gradient or constraint value that is not finite.
    NonFinite,
    /// An option out of range, or an empty start.
    InvalidOptions(String),
    /// A shot-adaptive optimizer got a gradient without standard errors
    /// (`docs/shot-aware-optimization.md` D3).
    StdErrorRequired,
    /// QN-SPSA was run without a fidelity (`docs/shot-aware-optimization.md` D5).
    FidelityRequired,
    /// A `shot_budget` was set but the cost reported no shots
    /// (`docs/shot-based-metrics.md` D5).
    ShotsRequired,
}

impl<E: fmt::Display> fmt::Display for OptimizeError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cost(e) => write!(f, "cost function failed: {e}"),
            Self::GradientRequired => write!(f, "this optimizer needs a gradient"),
            Self::MetricRequired => write!(f, "this optimizer needs a metric tensor"),
            Self::HessianRequired => write!(f, "this optimizer needs a Hessian"),
            Self::DimensionMismatch { expected, got } => write!(
                f,
                "gradient, metric, Hessian or constraint has {got} entries, expected {expected}"
            ),
            Self::NotPositiveDefinite { pivot } => {
                write!(f, "matrix is not positive definite at pivot {pivot}")
            }
            Self::NonFinite => write!(
                f,
                "a parameter, value, gradient or constraint is not finite"
            ),
            Self::InvalidOptions(m) => write!(f, "invalid options: {m}"),
            Self::StdErrorRequired => {
                write!(f, "this optimizer needs the gradient's standard errors")
            }
            Self::FidelityRequired => write!(f, "this optimizer needs a fidelity"),
            Self::ShotsRequired => write!(f, "a shot budget needs a cost that reports its shots"),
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
    /// Minimizes `cost` from `start`, telling the cost what each evaluation needs
    /// (`docs/shot-aware-optimization.md` D1, D2). The cost function is called at least
    /// once.
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>>;

    /// Minimizes a cost that ignores requests from `start`. The cost function is
    /// called at least once.
    fn minimize<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.minimize_requested(&mut |x: &[f64], _: &Request| cost(x), start)
    }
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

/// Calls the cost function with a request per call, counts the calls, sums the shots
/// the cost reports and checks what comes back (`docs/shot-aware-optimization.md` D2).
struct Evaluator<'a, E> {
    cost: &'a mut RequestedCost<'a, E>,
    n: usize,
    count: usize,
    /// The running sum of reported shots; `None` once one evaluation reported none.
    shots: Option<u64>,
}

/// The second-order part an optimizer reads from an [`Evaluation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SecondOrder {
    Metric,
    Hessian,
}

impl SecondOrder {
    fn is_missing(self, evaluation: &Evaluation) -> bool {
        match self {
            SecondOrder::Metric => evaluation.metric.is_none(),
            SecondOrder::Hessian => evaluation.hessian.is_none(),
        }
    }
}

impl<'a, E> Evaluator<'a, E> {
    fn new(cost: &'a mut RequestedCost<'a, E>, n: usize) -> Self {
        Self {
            cost,
            n,
            count: 0,
            shots: Some(0),
        }
    }
}

impl<E> Evaluator<'_, E> {
    /// The value, and the gradient when `need_gradient` (an empty vector otherwise).
    fn call(&mut self, x: &[f64], need_gradient: bool) -> Result<(f64, Vec<f64>), Failure<E>> {
        let request = Request::value().gradient(need_gradient);
        let evaluation = self.evaluate(x, &request)?;
        if !need_gradient {
            return Ok((evaluation.value, Vec::new()));
        }
        let gradient = self.checked_gradient(evaluation.gradient)?;
        Ok((evaluation.value, gradient))
    }

    /// The value and gradient of a trial point that was evaluated for its value only
    /// and has been accepted: the trial's own gradient when the cost returned one,
    /// otherwise one follow-up call at `x` for the gradient alone. The value stays the
    /// trial's.
    fn complete_gradient(
        &mut self,
        x: &[f64],
        mut evaluation: Evaluation,
    ) -> Result<(f64, Vec<f64>), Failure<E>> {
        if evaluation.gradient.is_none() {
            let more = self.evaluate(x, &Request::with_gradient())?;
            evaluation.gradient = more.gradient;
        }
        let gradient = self.checked_gradient(evaluation.gradient)?;
        Ok((evaluation.value, gradient))
    }

    /// The value, the gradient and the metric or Hessian (`P²` entries, row-major),
    /// each checked for presence, length and finite entries, in that order.
    fn call_second_order(
        &mut self,
        x: &[f64],
        need: SecondOrder,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), Failure<E>> {
        self.call_second_order_with(x, need, &Request::default())
    }

    /// [`Self::call_second_order`] with `base` carrying the request's shots and metric
    /// approximation; the parts asked for are set on a copy of it.
    fn call_second_order_with(
        &mut self,
        x: &[f64],
        need: SecondOrder,
        base: &Request,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), Failure<E>> {
        let request = Request {
            gradient: true,
            metric: need == SecondOrder::Metric,
            hessian: need == SecondOrder::Hessian,
            ..base.clone()
        };
        let evaluation = self.evaluate(x, &request)?;
        self.second_order_parts(evaluation, need)
    }

    /// The checked parts of an accepted trial point at `x`: what the trial's
    /// evaluation already carries, and one follow-up call requesting only the parts it
    /// lacks (`docs/shot-aware-optimization.md` D2). The value stays the trial's. A
    /// cost that ignores requests returns every part, so no follow-up call happens.
    fn complete_second_order(
        &mut self,
        x: &[f64],
        evaluation: Evaluation,
        need: SecondOrder,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), Failure<E>> {
        self.complete_second_order_with(x, evaluation, need, &Request::default())
    }

    /// [`Self::complete_second_order`] with `base` carrying the request's shots and
    /// metric approximation.
    fn complete_second_order_with(
        &mut self,
        x: &[f64],
        mut evaluation: Evaluation,
        need: SecondOrder,
        base: &Request,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), Failure<E>> {
        let need_gradient = evaluation.gradient.is_none();
        let need_matrix = need.is_missing(&evaluation);
        if need_gradient || need_matrix {
            let request = Request {
                gradient: need_gradient,
                metric: need_matrix && need == SecondOrder::Metric,
                hessian: need_matrix && need == SecondOrder::Hessian,
                ..base.clone()
            };
            let more = self.evaluate(x, &request)?;
            if need_gradient {
                evaluation.gradient = more.gradient;
            }
            if need_matrix {
                match need {
                    SecondOrder::Metric => evaluation.metric = more.metric,
                    SecondOrder::Hessian => evaluation.hessian = more.hessian,
                }
            }
        }
        self.second_order_parts(evaluation, need)
    }

    /// The checked value, gradient and metric or Hessian of an evaluation already made.
    fn second_order_parts(
        &self,
        evaluation: Evaluation,
        need: SecondOrder,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), Failure<E>> {
        let gradient = self.checked_gradient(evaluation.gradient)?;
        let matrix = match need {
            SecondOrder::Metric => evaluation.metric.ok_or(OptimizeError::MetricRequired)?,
            SecondOrder::Hessian => evaluation.hessian.ok_or(OptimizeError::HessianRequired)?,
        };
        let expected = self.n * self.n;
        if matrix.len() != expected {
            return Err(OptimizeError::DimensionMismatch {
                expected,
                got: matrix.len(),
            });
        }
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::NonFinite);
        }
        Ok((evaluation.value, gradient, matrix))
    }

    /// One counted call of the cost at a finite `x` with `request`, with a finite
    /// value; its reported shots join the running sum.
    fn evaluate(&mut self, x: &[f64], request: &Request) -> Result<Evaluation, Failure<E>> {
        if x.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::NonFinite);
        }
        self.count += 1;
        let evaluation = (self.cost)(x, request).map_err(OptimizeError::Cost)?;
        self.shots = match (self.shots, evaluation.shots) {
            (Some(total), Some(spent)) => Some(total.saturating_add(spent)),
            _ => None,
        };
        if !evaluation.value.is_finite() {
            return Err(OptimizeError::NonFinite);
        }
        Ok(evaluation)
    }

    /// The gradient of an evaluation: present, `P` entries, all finite.
    fn checked_gradient(&self, gradient: Option<Vec<f64>>) -> Result<Vec<f64>, Failure<E>> {
        let gradient = gradient.ok_or(OptimizeError::GradientRequired)?;
        if gradient.len() != self.n {
            return Err(OptimizeError::DimensionMismatch {
                expected: self.n,
                got: gradient.len(),
            });
        }
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::NonFinite);
        }
        Ok(gradient)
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
    shots: Option<u64>,
) -> OptimizeResult {
    OptimizeResult {
        x,
        value,
        iterations,
        evaluations,
        shots,
        converged: matches!(
            reason,
            StopReason::GradientTolerance
                | StopReason::ValueTolerance
                | StopReason::SimplexTolerance
                | StopReason::StepTolerance
        ),
        reason,
        history,
        max_violation: None,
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
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("learning_rate", self.learning_rate)?;
        unit_interval("momentum", self.momentum)?;
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)?;

        let mut ev = Evaluator::new(cost, start.len());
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
                shots: ev.shots,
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
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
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
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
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

        let mut ev = Evaluator::new(cost, start.len());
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
                shots: ev.shots,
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
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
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

/// The line search [`Lbfgs`] runs along each direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LineSearch {
    /// Backtracking on the Armijo condition, halving the step up to
    /// [`Lbfgs::max_line_search_steps`] times (the M14 search).
    #[default]
    Armijo,
    /// A step meeting both strong-Wolfe conditions (`c₁ = 10⁻⁴`, `c₂ = 0.9`): SciPy's
    /// `scalar_search_wolfe2` with its bracketing and zoom, starting at `α = 1` on the
    /// direction scaled by the first step length (`docs/optimizer-extensions.md` D4).
    StrongWolfe,
}

/// Limited-memory BFGS with a backtracking line search on the Armijo condition, or a
/// strong-Wolfe line search ([`LineSearch`]).
#[derive(Clone, Debug)]
pub struct Lbfgs {
    /// Number of `(s, y)` pairs kept.
    pub memory: usize,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// Step halvings tried per iteration before the run gives up ([`LineSearch::Armijo`]
    /// only).
    pub max_line_search_steps: usize,
    pub line_search: LineSearch,
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iterations: 200,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            max_line_search_steps: 30,
            line_search: LineSearch::Armijo,
        }
    }
}

const ARMIJO: f64 = 1e-4;
const CURVATURE: f64 = 1e-10;

impl Optimizer for Lbfgs {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        if self.memory == 0 {
            return Err(invalid("memory must be at least 1"));
        }
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;

        let mut ev = Evaluator::new(cost, start.len());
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
                shots: ev.shots,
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
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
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
            match self.line_search {
                LineSearch::Armijo => {
                    for _ in 0..=self.max_line_search_steps {
                        let candidate: Vec<f64> = x
                            .iter()
                            .zip(&direction)
                            .map(|(xi, di)| xi + alpha * di)
                            .collect();
                        let evaluation = ev.evaluate(&candidate, &Request::value())?;
                        if evaluation.value <= value + ARMIJO * alpha * slope {
                            let (v, g) = ev.complete_gradient(&candidate, evaluation)?;
                            accepted = Some((candidate, v, g));
                            break;
                        }
                        alpha *= 0.5;
                    }
                }
                LineSearch::StrongWolfe => {
                    // SciPy's `line_search_wolfe2` with `pk = t·d`: the first length
                    // scales the direction and the search starts at `α = 1` (D4).
                    let scaled: Vec<f64> = direction.iter().map(|di| alpha * di).collect();
                    let slope0 = dot(&gradient, &scaled);
                    // Every trial is one evaluation; the accepted step is always the
                    // last one evaluated, so keep it with its gradient.
                    let mut last = None;
                    let mut phi = |a: f64| -> Result<(f64, f64), Failure<E>> {
                        let candidate: Vec<f64> =
                            x.iter().zip(&scaled).map(|(xi, di)| xi + a * di).collect();
                        let (v, g) = ev.call(&candidate, true)?;
                        let s = dot(&g, &scaled);
                        last = Some((candidate, v, g));
                        Ok((v, s))
                    };
                    if strong_wolfe_search(&mut phi, value, slope0)?.is_some() {
                        accepted = last;
                    }
                }
            }
            let Some((next_x, next_value, next_gradient)) = accepted else {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::MaxIterations,
                    history,
                    ev.shots,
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

const WOLFE_C1: f64 = 1e-4;
const WOLFE_C2: f64 = 0.9;
/// Bracketing steps of the search, and zoom steps after the first trial of the zoom.
const WOLFE_MAX_STEPS: usize = 10;

/// A step length meeting both strong-Wolfe conditions on `φ(α) = f(x + α·d)`, by
/// SciPy 1.15.3's `scalar_search_wolfe2` with `old_phi0 = None`, `c1 = 1e-4`,
/// `c2 = 0.9`, `amax = None` and `maxiter = 10`, in its order of operations
/// (`docs/optimizer-extensions.md` D4).
///
/// `phi(α)` returns `(φ(α), φ'(α))` from one evaluation of the cost; SciPy calls
/// `φ'` only at the step it has just passed to `φ`, so the trial steps and the number
/// of `phi` calls equal SciPy's `φ` calls. `phi0` and `derphi0` are `φ(0)` and `φ'(0)`.
///
/// Returns `(α, φ(α), φ'(α))` of the accepted step, which is always the last step
/// passed to `phi`, or `None` when the search ends without one: an exhausted zoom, or
/// ten bracketing steps without a conclusion (where SciPy returns a step but no
/// derivative). Public for the SciPy fixture tests; not part of the stable API.
#[doc(hidden)]
pub fn strong_wolfe_search<F>(
    phi: &mut dyn FnMut(f64) -> Result<(f64, f64), F>,
    phi0: f64,
    derphi0: f64,
) -> Result<Option<(f64, f64, f64)>, F> {
    strong_wolfe_search_from(phi, phi0, derphi0, 1.0, WOLFE_C1, WOLFE_C2)
}

/// [`strong_wolfe_search`] from the first trial `alpha1` with the constants `c1` and
/// `c2`: SciPy's `scalar_search_wolfe2` with `amax = None` and `maxiter = 10`, whose
/// `alpha1` the caller computes from `old_phi0`. Newton-CG's fallback search
/// (`docs/newton-cg-lbfgsb.md` D3); with `alpha1 = 1` and the default constants it is
/// [`strong_wolfe_search`], operation for operation.
fn strong_wolfe_search_from<F>(
    phi: &mut dyn FnMut(f64) -> Result<(f64, f64), F>,
    phi0: f64,
    derphi0: f64,
    alpha1: f64,
    c1: f64,
    c2: f64,
) -> Result<Option<(f64, f64, f64)>, F> {
    let mut alpha0 = 0.0;
    let mut alpha1 = alpha1;
    let (mut phi_a1, mut derphi_a1) = phi(alpha1)?;
    let mut phi_a0 = phi0;
    let mut derphi_a0 = derphi0;
    for i in 0..WOLFE_MAX_STEPS {
        if alpha1 == 0.0 {
            // SciPy: "Rounding errors prevent the line search from converging".
            return Ok(None);
        }
        if (phi_a1 > phi0 + c1 * alpha1 * derphi0) || ((phi_a1 >= phi_a0) && i > 0) {
            return wolfe_zoom(
                alpha0, alpha1, phi_a0, phi_a1, derphi_a0, phi, phi0, derphi0, c1, c2,
            );
        }
        if derphi_a1.abs() <= -c2 * derphi0 {
            return Ok(Some((alpha1, phi_a1, derphi_a1)));
        }
        if derphi_a1 >= 0.0 {
            return wolfe_zoom(
                alpha1, alpha0, phi_a1, phi_a0, derphi_a1, phi, phi0, derphi0, c1, c2,
            );
        }
        let alpha2 = 2.0 * alpha1;
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        derphi_a0 = derphi_a1;
        (phi_a1, derphi_a1) = phi(alpha1)?;
    }
    // SciPy: "The line search algorithm did not converge" (a step, no derivative).
    Ok(None)
}

/// SciPy's `_zoom` (Nocedal and Wright, Algorithm 3.6): cubic interpolation through
/// `(a_lo, a_hi, a_rec)`, else quadratic, else bisection.
#[allow(clippy::too_many_arguments)]
fn wolfe_zoom<F>(
    mut a_lo: f64,
    mut a_hi: f64,
    mut phi_lo: f64,
    mut phi_hi: f64,
    mut derphi_lo: f64,
    phi: &mut dyn FnMut(f64) -> Result<(f64, f64), F>,
    phi0: f64,
    derphi0: f64,
    c1: f64,
    c2: f64,
) -> Result<Option<(f64, f64, f64)>, F> {
    const DELTA1: f64 = 0.2; // cubic interpolant check
    const DELTA2: f64 = 0.1; // quadratic interpolant check
    let mut phi_rec = phi0;
    let mut a_rec = 0.0;
    let mut i = 0;
    loop {
        let dalpha = a_hi - a_lo;
        let (a, b) = if dalpha < 0.0 {
            (a_hi, a_lo)
        } else {
            (a_lo, a_hi)
        };
        // `cchk` and `qchk` keep the sign of `dalpha`, as in SciPy.
        let cubic = if i > 0 {
            let cchk = DELTA1 * dalpha;
            cubicmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec)
                .filter(|&a_j| !((a_j > b - cchk) || (a_j < a + cchk)))
        } else {
            None
        };
        let a_j = match cubic {
            Some(a_j) => a_j,
            None => {
                let qchk = DELTA2 * dalpha;
                match quadmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi) {
                    Some(a_j) if !((a_j > b - qchk) || (a_j < a + qchk)) => a_j,
                    _ => a_lo + 0.5 * dalpha,
                }
            }
        };
        let (phi_aj, derphi_aj) = phi(a_j)?;
        if (phi_aj > phi0 + c1 * a_j * derphi0) || (phi_aj >= phi_lo) {
            phi_rec = phi_hi;
            a_rec = a_hi;
            a_hi = a_j;
            phi_hi = phi_aj;
        } else {
            if derphi_aj.abs() <= -c2 * derphi0 {
                return Ok(Some((a_j, phi_aj, derphi_aj)));
            }
            if derphi_aj * (a_hi - a_lo) >= 0.0 {
                phi_rec = phi_hi;
                a_rec = a_hi;
                a_hi = a_lo;
                phi_hi = phi_lo;
            } else {
                phi_rec = phi_lo;
                a_rec = a_lo;
            }
            a_lo = a_j;
            phi_lo = phi_aj;
            derphi_lo = derphi_aj;
        }
        i += 1;
        if i > WOLFE_MAX_STEPS {
            return Ok(None);
        }
    }
}

/// `Some(v)` for a finite `v`. SciPy's interpolants run under
/// `np.errstate(divide, over, invalid = 'raise')` and give up on the first raise; with
/// finite inputs an operation raises exactly when its result is not finite, so each
/// intermediate goes through this check.
fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// SciPy's `_cubicmin`: the minimizer of the cubic through `(a, fa)`, `(b, fb)`,
/// `(c, fc)` with slope `fpa` at `a`, or `None`.
fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    // `x ** 2` and `x ** 3` are C `pow` in CPython and NumPy, so `powf`, not `powi`.
    let cc = fpa;
    let db = finite(b - a)?;
    let dc = finite(c - a)?;
    let denom = finite(finite(finite(db * dc)?.powf(2.0))? * finite(db - dc)?)?;
    let d00 = finite(dc.powf(2.0))?;
    let d01 = -finite(db.powf(2.0))?;
    let d10 = -finite(dc.powf(3.0))?;
    let d11 = finite(db.powf(3.0))?;
    let v0 = finite(finite(fb - fa)? - finite(cc * db)?)?;
    let v1 = finite(finite(fc - fa)? - finite(cc * dc)?)?;
    // `np.dot(d1, v)`, row by row.
    let big_a = finite(finite(d00 * v0)? + finite(d01 * v1)?)?;
    let big_b = finite(finite(d10 * v0)? + finite(d11 * v1)?)?;
    let big_a = finite(big_a / denom)?;
    let big_b = finite(big_b / denom)?;
    let radical = finite(finite(big_b * big_b)? - finite(finite(3.0 * big_a)? * cc)?)?;
    let root = finite(radical.sqrt())?;
    finite(a + finite(finite(-big_b + root)? / finite(3.0 * big_a)?)?)
}

/// SciPy's `_quadmin`: the minimizer of the quadratic through `(a, fa)`, `(b, fb)` with
/// slope `fpa` at `a`, or `None`.
fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let db = finite(b - a * 1.0)?;
    let num = finite(finite(fb - fa)? - finite(fpa * db)?)?;
    let big_b = finite(num / finite(db * db)?)?;
    finite(a - finite(fpa / finite(2.0 * big_b)?)?)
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
/// per iteration and resampling whatever the number of parameters, and no gradient
/// needed.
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
    /// Perturbations averaged per iteration (`r`, at least 1): `2r` evaluations per
    /// iteration.
    pub resamplings: usize,
    /// When set, `minimize` first sets `a` from the cost at `start`
    /// ([`Spsa::calibrated`]).
    pub calibration: Option<SpsaCalibration>,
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
            resamplings: 1,
            calibration: None,
        }
    }
}

/// Gain calibration for [`Spsa`] (Spall 1998): `a` is chosen so that the first step
/// moves each parameter by about `target_magnitude`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpsaCalibration {
    /// Perturbations drawn at `start` (at least 1): `2·steps` evaluations.
    pub steps: usize,
    pub target_magnitude: f64,
    /// Seed of the calibration's own random stream, separate from [`Spsa::seed`].
    pub seed: u64,
}

impl Default for SpsaCalibration {
    fn default() -> Self {
        Self {
            steps: 25,
            target_magnitude: 0.1,
            seed: 0,
        }
    }
}

/// A `±1` perturbation of `n` entries drawn from `rng`.
fn spsa_delta(rng: &mut SeededRng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| if rng.next_u64() & 1 == 0 { -1.0 } else { 1.0 })
        .collect()
}

/// `x + step·Δ` (or `x − step·Δ` when `minus`), clipped to the box when there is one.
fn spsa_point(
    x: &[f64],
    delta: &[f64],
    step: f64,
    minus: bool,
    bounds: Option<&Bounds>,
) -> Vec<f64> {
    let raw = x
        .iter()
        .zip(delta)
        .map(|(v, d)| if minus { v - step * d } else { v + step * d });
    match bounds {
        Some(bounds) => raw
            .zip(bounds.lower.iter().zip(&bounds.upper))
            .map(|(v, (&lo, &hi))| clip_value(v, lo, hi))
            .collect(),
        None => raw.collect(),
    }
}

impl Spsa {
    /// Checks every option a run reads except `a`, which calibration may replace.
    fn check_options<E>(&self, start: &[f64]) -> Result<(), Failure<E>> {
        positive("c", self.c)?;
        non_negative("big_a", self.big_a)?;
        positive("alpha", self.alpha)?;
        positive("gamma", self.gamma)?;
        if self.resamplings == 0 {
            return Err(invalid("resamplings must be at least 1"));
        }
        if let Some(calibration) = &self.calibration {
            if calibration.steps == 0 {
                return Err(invalid("calibration steps must be at least 1"));
            }
            positive("calibration target_magnitude", calibration.target_magnitude)?;
        }
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)
    }

    /// The calibrated gain `a = target_magnitude · (A + 1)^α / m̄`, with
    /// `m̄` the mean of `|f(x₀ + cΔ) − f(x₀ − cΔ)|/(2c)` over the calibration draws.
    fn calibrate<E>(
        &self,
        calibration: &SpsaCalibration,
        ev: &mut Evaluator<'_, E>,
        start: &[f64],
    ) -> Result<f64, Failure<E>> {
        let mut rng = SeededRng::new(calibration.seed);
        let mut sum = 0.0;
        for _ in 0..calibration.steps {
            let delta = spsa_delta(&mut rng, start.len());
            let plus = spsa_point(start, &delta, self.c, false, self.bounds.as_ref());
            let minus = spsa_point(start, &delta, self.c, true, self.bounds.as_ref());
            let (f_plus, _) = ev.call(&plus, false)?;
            let (f_minus, _) = ev.call(&minus, false)?;
            sum += (f_plus - f_minus).abs() / (2.0 * self.c);
        }
        let mean = sum / calibration.steps as f64;
        if mean == 0.0 {
            return Err(invalid(
                "calibration found a flat cost at start (mean slope 0); set `a` instead",
            ));
        }
        let a = calibration.target_magnitude * (self.big_a + 1.0).powf(self.alpha) / mean;
        if !(a.is_finite() && a > 0.0) {
            return Err(invalid(format!(
                "calibration gave a = {a}, which is not positive and finite"
            )));
        }
        Ok(a)
    }

    /// A copy with `a` calibrated from `cost` at `start` and `calibration` cleared, so
    /// `self.minimize(cost, start)` is `self.calibrated(cost, start)?.minimize(cost,
    /// start)` apart from the count of evaluations. Without `calibration` it is an
    /// unchanged copy and evaluates nothing.
    pub fn calibrated<E>(
        &self,
        cost: &mut dyn FnMut(&[f64]) -> Result<Evaluation, E>,
        start: &[f64],
    ) -> Result<Spsa, OptimizeError<E>> {
        self.check_options(start)?;
        let Some(calibration) = &self.calibration else {
            return Ok(self.clone());
        };
        let mut cost = |x: &[f64], _: &Request| cost(x);
        let mut ev = Evaluator::new(&mut cost, start.len());
        let a = self.calibrate(calibration, &mut ev, start)?;
        Ok(Spsa {
            a,
            calibration: None,
            ..self.clone()
        })
    }
}

impl Optimizer for Spsa {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        if self.calibration.is_none() {
            positive("a", self.a)?;
        }
        self.check_options(start)?;

        let mut ev = Evaluator::new(cost, start.len());
        let gain = match &self.calibration {
            Some(calibration) => self.calibrate(calibration, &mut ev, start)?,
            None => self.a,
        };
        let r = self.resamplings;
        let bounds = self.bounds.as_ref();
        let mut rng = SeededRng::new(self.seed);
        let mut x = start.to_vec();
        let mut history = Vec::new();
        for k in 0..self.max_iterations {
            let kf = k as f64;
            let a_k = gain / (self.big_a + kf + 1.0).powf(self.alpha);
            let c_k = self.c / (kf + 1.0).powf(self.gamma);
            let deltas: Vec<Vec<f64>> = (0..r).map(|_| spsa_delta(&mut rng, x.len())).collect();
            // Sums start from their first term, not from 0.0, so that with r = 1 the
            // value and the estimate round (and sign their zeros) exactly as M14's.
            let mut value_sum = 0.0;
            let mut estimate = Vec::new();
            for (j, delta) in deltas.iter().enumerate() {
                let plus = spsa_point(&x, delta, c_k, false, bounds);
                let minus = spsa_point(&x, delta, c_k, true, bounds);
                let (f_plus, _) = ev.call(&plus, false)?;
                let (f_minus, _) = ev.call(&minus, false)?;
                // 1/Δᵢ = Δᵢ for a ±1 draw.
                let slope = (f_plus - f_minus) / (2.0 * c_k);
                if j == 0 {
                    value_sum = f_plus + f_minus;
                    estimate = delta.iter().map(|d| slope * d).collect();
                } else {
                    // In evaluation order: (s + f₊) + f₋.
                    value_sum += f_plus;
                    value_sum += f_minus;
                    for (gi, d) in estimate.iter_mut().zip(delta) {
                        *gi += slope * d;
                    }
                }
            }
            let rf = r as f64;
            for gi in &mut estimate {
                *gi /= rf;
            }
            history.push(Step {
                iteration: k,
                value: value_sum / (2.0 * rf),
                gradient_norm: None,
                shots: ev.shots,
            });
            match bounds {
                Some(bounds) => {
                    for ((xi, gi), (&lo, &hi)) in x
                        .iter_mut()
                        .zip(&estimate)
                        .zip(bounds.lower.iter().zip(&bounds.upper))
                    {
                        *xi = clip_value(*xi - a_k * gi, lo, hi);
                    }
                }
                None => {
                    for (xi, gi) in x.iter_mut().zip(&estimate) {
                        *xi -= a_k * gi;
                    }
                }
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
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.minimize_with_simplex_requested(cost, start)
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
        self.minimize_with_simplex_requested(&mut |x: &[f64], _: &Request| cost(x), start)
    }

    /// [`Optimizer::minimize_requested`], also returning the final simplex
    /// (`docs/shot-aware-optimization.md` D1).
    pub fn minimize_with_simplex_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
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

        let mut ev = Evaluator::new(cost, n);
        let mut fsim = Vec::with_capacity(n + 1);
        for vertex in &sim {
            fsim.push(ev.call(vertex, false)?.0);
        }
        sort_simplex(&mut sim, &mut fsim);
        let mut history = vec![Step {
            iteration: 0,
            value: fsim[0],
            gradient_norm: None,
            shots: ev.shots,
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
                let result = finish(
                    sim[0].clone(),
                    fsim[0],
                    k,
                    ev.count,
                    reason,
                    history,
                    ev.shots,
                );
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
                    shots: ev.shots,
                });
            }
        }
    }
}

/// Quantum natural gradient (`docs/natural-gradient-newton.md` D3): each step solves
/// `(g + εI) d = ∇f` by a Cholesky factorisation, with the metric tensor `g` from the
/// cost's [`Evaluation::metric`] (for example [`crate::metric_evaluation`]), and moves to
/// `x − η·d`, or with [`backtracking`](Qng::backtracking) to `x − α·d` for the first
/// `α = η, η/2, …` that satisfies the Armijo condition.
///
/// The cost must return a gradient and a metric at every point that becomes an iterate
/// ([`OptimizeError::MetricRequired`] otherwise); a rejected line-search trial is
/// evaluated but its metric is not read. `g + εI` that is not positive definite is
/// [`OptimizeError::NotPositiveDefinite`]. QNG takes no bounds: a projected
/// preconditioned step need not descend.
///
/// With shot-based costs (`docs/shot-based-metrics.md` D5) `metric` picks the part of the
/// metric asked for, `absolute_metric` solves `(|g| + εI) d = ∇f` so an indefinite
/// sampled metric still gives a step, the `*_shots` fields go into every request, and
/// `shot_budget` stops the run on the shots the cost reports. The budget is a
/// prediction: before an iteration the run stops with [`StopReason::ShotBudget`] when the
/// total so far plus the previous iteration's spend (the first evaluation's, for the
/// first iteration) would exceed it. With fixed shots and no backtracking the total never
/// passes the budget apart from the first evaluation; with backtracking the spend varies
/// and the total can. A budget with a cost that reports no shots is
/// [`OptimizeError::ShotsRequired`].
#[derive(Clone, Debug)]
pub struct Qng {
    /// The step `η` (the first trial with backtracking).
    pub learning_rate: f64,
    /// `ε`, added to the diagonal of the metric before the solve.
    pub regularization: f64,
    /// Armijo backtracking on the step, halving from `η` each iteration.
    pub backtracking: bool,
    /// Step halvings tried per iteration before the run gives up (backtracking only).
    pub max_line_search_steps: usize,
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// The part of the metric each request asks for.
    pub metric: MetricApprox,
    /// Solve `(|g| + εI) d = ∇f`, with `|g|` from `g`'s eigendecomposition, instead of
    /// `(g + εI) d = ∇f`.
    pub absolute_metric: bool,
    /// `value_shots` of every request.
    pub value_shots: Option<u64>,
    /// Shots per gradient component of every request.
    pub gradient_shots: Option<u64>,
    /// `metric_shots` of every request.
    pub metric_shots: Option<u64>,
    /// Stop before an iteration whose predicted shots would pass this total.
    pub shot_budget: Option<u64>,
}

impl Default for Qng {
    fn default() -> Self {
        Self {
            learning_rate: 0.1,
            regularization: 1e-3,
            backtracking: false,
            max_line_search_steps: 30,
            max_iterations: 1000,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            metric: MetricApprox::Full,
            absolute_metric: false,
            value_shots: None,
            gradient_shots: None,
            metric_shots: None,
            shot_budget: None,
        }
    }
}

impl Qng {
    /// The request of an iterate and of the trial's follow-up calls.
    fn base_request(&self, n: usize) -> Request {
        Request::default()
            .with_value_shots(self.value_shots)
            .with_gradient_shots(self.gradient_shots.map(|s| vec![s; n]))
            .with_metric_approx(self.metric)
            .with_metric_shots(self.metric_shots)
    }

    /// The step direction `d` of `(g + εI) d = ∇f`, or of `(|g| + εI) d = ∇f`.
    fn direction<E>(
        &self,
        metric: &mut [f64],
        gradient: &[f64],
        n: usize,
    ) -> Result<Vec<f64>, Failure<E>> {
        if !self.absolute_metric {
            for i in 0..n {
                metric[i * n + i] += self.regularization;
            }
            let l = linalg::cholesky(metric, n)
                .map_err(|pivot| OptimizeError::NotPositiveDefinite { pivot })?;
            return Ok(linalg::cholesky_solve(&l, gradient, n));
        }
        let (lambda, v) = linalg::symmetric_eigen(metric, n);
        let denominators: Vec<f64> = lambda
            .iter()
            .map(|l| l.abs() + self.regularization)
            .collect();
        let largest = denominators.iter().fold(0.0f64, |m, &d| m.max(d));
        if let Some(pivot) = denominators.iter().position(|&d| d <= 1e-12 * largest) {
            return Err(OptimizeError::NotPositiveDefinite { pivot });
        }
        // d = V diag(1 / (|λ| + ε)) Vᵀ ∇f.
        let mut direction = vec![0.0; n];
        for (j, denominator) in denominators.iter().enumerate() {
            let coefficient: f64 =
                (0..n).map(|i| v[i * n + j] * gradient[i]).sum::<f64>() / denominator;
            for (i, d) in direction.iter_mut().enumerate() {
                *d += v[i * n + j] * coefficient;
            }
        }
        Ok(direction)
    }
}

impl Optimizer for Qng {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        positive("learning_rate", self.learning_rate)?;
        non_negative("regularization", self.regularization)?;
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;

        let n = start.len();
        let base = self.base_request(n);
        let mut ev = Evaluator::new(cost, n);
        let mut x = start.to_vec();
        let (mut value, mut gradient, mut metric) =
            ev.call_second_order_with(&x, SecondOrder::Metric, &base)?;
        // The shots the previous iteration spent: the first evaluation's, to start.
        let mut spent = ev.shots.unwrap_or(0);
        let mut history = Vec::new();
        let mut previous = f64::NAN;
        let mut k = 0;
        loop {
            let grad_norm = max_norm(&gradient);
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
                shots: ev.shots,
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
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
            }
            if let Some(budget) = self.shot_budget {
                let total = ev.shots.ok_or(OptimizeError::ShotsRequired)?;
                if total.saturating_add(spent) > budget {
                    return Ok(finish(
                        x,
                        value,
                        k,
                        ev.count,
                        StopReason::ShotBudget,
                        history,
                        ev.shots,
                    ));
                }
            }
            let before = ev.shots;

            // `(g + εI) d = ∇f`, in the order of `natural_gradient` (D3).
            let direction = self.direction(&mut metric, &gradient, n)?;

            let (next_x, next) = if self.backtracking {
                let slope = dot(&gradient, &direction);
                let mut alpha = self.learning_rate;
                let mut accepted = None;
                for _ in 0..=self.max_line_search_steps {
                    let candidate: Vec<f64> = x
                        .iter()
                        .zip(&direction)
                        .map(|(xi, di)| xi - alpha * di)
                        .collect();
                    let trial = Request::value().with_value_shots(self.value_shots);
                    let evaluation = ev.evaluate(&candidate, &trial)?;
                    if evaluation.value <= value - ARMIJO * alpha * slope {
                        let parts = ev.complete_second_order_with(
                            &candidate,
                            evaluation,
                            SecondOrder::Metric,
                            &base,
                        )?;
                        accepted = Some((candidate, parts));
                        break;
                    }
                    alpha *= 0.5;
                }
                let Some(step) = accepted else {
                    return Ok(finish(
                        x,
                        value,
                        k,
                        ev.count,
                        StopReason::MaxIterations,
                        history,
                        ev.shots,
                    ));
                };
                step
            } else {
                for (xi, di) in x.iter_mut().zip(&direction) {
                    *xi -= self.learning_rate * di;
                }
                let parts = ev.call_second_order_with(&x, SecondOrder::Metric, &base)?;
                (x, parts)
            };
            previous = value;
            x = next_x;
            (value, gradient, metric) = next;
            if let (Some(after), Some(before)) = (ev.shots, before) {
                spent = after.saturating_sub(before);
            }
            k += 1;
        }
    }
}

/// Damped Newton (`docs/natural-gradient-newton.md` D4): each step solves
/// `(H + τI) p = −∇f` by a Cholesky factorisation, with the Hessian `H` from the cost's
/// [`Evaluation::hessian`] (for example `qcore_rt::hessian(...).map(Evaluation::from)`),
/// and moves to `x + α·p` for the first `α = 1, 1/2, …` that satisfies the Armijo
/// condition.
///
/// `τ` follows Nocedal and Wright's Algorithm 3.3 with `β = 10⁻³·max(1, maxᵢ|Hᵢᵢ|)`:
/// `τ = 0` when every `Hᵢᵢ > 0`, else `−minᵢ Hᵢᵢ + β`, then `τ ← max(2τ, β)` until the
/// factorisation succeeds, at most 64 tries ([`OptimizeError::NotPositiveDefinite`]
/// after that). `p` is then a descent direction even where `H` is indefinite, and the
/// pure Newton step where `H` is positive definite. Only the lower triangle of `H` is
/// read.
///
/// The cost must return a gradient and a Hessian at every point that becomes an iterate
/// ([`OptimizeError::HessianRequired`] otherwise); a rejected line-search trial is
/// evaluated but its Hessian is not read. A line search that finds no step stops the run
/// with [`StopReason::MaxIterations`]. Newton takes no bounds: a projected Newton step
/// need not descend.
#[derive(Clone, Debug)]
pub struct Newton {
    pub max_iterations: usize,
    pub gradient_tolerance: f64,
    pub value_tolerance: f64,
    /// Step halvings tried per iteration before the run gives up.
    pub max_line_search_steps: usize,
}

impl Default for Newton {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            max_line_search_steps: 30,
        }
    }
}

/// Factorisation attempts per Newton iteration before the run fails (D4).
const MAX_DAMPING_TRIES: usize = 64;

/// The Cholesky factor of `H + τI` for the first `τ` of Algorithm 3.3 (D4) that
/// factorises, or the failed pivot of the last try.
fn damped_cholesky(hessian: &[f64], n: usize) -> Result<Vec<f64>, usize> {
    let diagonal = || (0..n).map(|i| hessian[i * n + i]);
    let beta = 1e-3 * diagonal().fold(1.0, |m: f64, h| m.max(h.abs()));
    let min_diagonal = diagonal().fold(f64::INFINITY, f64::min);
    let mut tau = if min_diagonal > 0.0 {
        0.0
    } else {
        -min_diagonal + beta
    };
    let mut pivot = 0;
    for _ in 0..MAX_DAMPING_TRIES {
        let mut damped = hessian.to_vec();
        for i in 0..n {
            damped[i * n + i] += tau;
        }
        match linalg::cholesky(&damped, n) {
            Ok(l) => return Ok(l),
            Err(p) => pivot = p,
        }
        tau = (2.0 * tau).max(beta);
    }
    Err(pivot)
}

impl Optimizer for Newton {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;

        let n = start.len();
        let mut ev = Evaluator::new(cost, n);
        let mut x = start.to_vec();
        let (mut value, mut gradient, mut hessian) =
            ev.call_second_order(&x, SecondOrder::Hessian)?;
        let mut history = Vec::new();
        let mut previous = f64::NAN;
        let mut k = 0;
        loop {
            let grad_norm = max_norm(&gradient);
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
                shots: ev.shots,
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
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
            }

            let l = damped_cholesky(&hessian, n)
                .map_err(|pivot| OptimizeError::NotPositiveDefinite { pivot })?;
            let negative: Vec<f64> = gradient.iter().map(|g| -g).collect();
            let direction = linalg::cholesky_solve(&l, &negative, n);
            let slope = dot(&gradient, &direction);

            let mut alpha = 1.0;
            let mut accepted = None;
            for _ in 0..=self.max_line_search_steps {
                let candidate: Vec<f64> = x
                    .iter()
                    .zip(&direction)
                    .map(|(xi, pi)| xi + alpha * pi)
                    .collect();
                let evaluation = ev.evaluate(&candidate, &Request::value())?;
                if evaluation.value <= value + ARMIJO * alpha * slope {
                    let parts =
                        ev.complete_second_order(&candidate, evaluation, SecondOrder::Hessian)?;
                    accepted = Some((candidate, parts));
                    break;
                }
                alpha *= 0.5;
            }
            let Some((next_x, next)) = accepted else {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::MaxIterations,
                    history,
                    ev.shots,
                ));
            };
            previous = value;
            x = next_x;
            (value, gradient, hessian) = next;
            k += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    /// Calls `call_second_order` once on a cost that always returns `evaluation`.
    fn check(
        evaluation: Evaluation,
        need: SecondOrder,
    ) -> Result<(f64, Vec<f64>, Vec<f64>), OptimizeError<Infallible>> {
        let mut cost =
            |_: &[f64], _: &Request| -> Result<Evaluation, Infallible> { Ok(evaluation.clone()) };
        let mut ev = Evaluator::new(&mut cost, 2);
        ev.call_second_order(&[0.0, 0.0], need)
    }

    const M: [f64; 4] = [2.0, 0.5, 0.5, 1.0];

    #[test]
    fn second_order_parts_are_returned() {
        let (v, g, m) = check(
            Evaluation::with_metric(1.5, vec![0.1, 0.2], M.to_vec()),
            SecondOrder::Metric,
        )
        .unwrap();
        assert_eq!((v, g, m), (1.5, vec![0.1, 0.2], M.to_vec()));
        let (_, _, h) = check(
            Evaluation::with_hessian(1.5, vec![0.1, 0.2], M.to_vec()),
            SecondOrder::Hessian,
        )
        .unwrap();
        assert_eq!(h, M.to_vec());
    }

    #[test]
    fn a_missing_part_is_named() {
        let metric_only = Evaluation::with_metric(1.0, vec![0.0, 0.0], M.to_vec());
        let hessian_only = Evaluation::with_hessian(1.0, vec![0.0, 0.0], M.to_vec());
        assert!(matches!(
            check(hessian_only, SecondOrder::Metric),
            Err(OptimizeError::MetricRequired)
        ));
        assert!(matches!(
            check(metric_only, SecondOrder::Hessian),
            Err(OptimizeError::HessianRequired)
        ));
        assert!(matches!(
            check(Evaluation::value_only(1.0), SecondOrder::Hessian),
            Err(OptimizeError::GradientRequired)
        ));
    }

    #[test]
    fn a_matrix_of_the_wrong_length_is_a_mismatch() {
        let short = Evaluation::with_hessian(1.0, vec![0.0, 0.0], vec![1.0, 0.0, 1.0]);
        assert!(matches!(
            check(short, SecondOrder::Hessian),
            Err(OptimizeError::DimensionMismatch {
                expected: 4,
                got: 3
            })
        ));
    }

    #[test]
    fn a_non_finite_matrix_entry_is_refused() {
        let nan = Evaluation::with_metric(1.0, vec![0.0, 0.0], vec![1.0, f64::NAN, 0.0, 1.0]);
        assert!(matches!(
            check(nan, SecondOrder::Metric),
            Err(OptimizeError::NonFinite)
        ));
    }
}
