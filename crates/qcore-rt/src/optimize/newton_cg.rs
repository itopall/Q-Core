//! Line-search Newton-CG (`docs/newton-cg-lbfgsb.md` D3): SciPy's `_minimize_newtoncg`,
//! line by line, with `_line_search_wolfe12` (the `dcsrch` port, then
//! `line_search_wolfe2` when it returns no step).

use super::{
    check_start, dcsrch, dot, finish, invalid, max_norm, non_negative, strong_wolfe_search_from,
    tolerance_stop, DcsrchOptions, Evaluation, Evaluator, Failure, OptimizeError, OptimizeResult,
    Optimizer, Request, RequestedCost, SecondOrder, Step, StopReason,
};
use crate::linalg::symmetric_mul_vec;

/// Line-search Newton-CG (`docs/newton-cg-lbfgsb.md` D3), as SciPy's
/// `minimize(method="Newton-CG")`: each iteration solves `H p = −∇f` by truncated
/// conjugate gradients (Nocedal and Wright, Algorithm 7.1, with SciPy's forcing term
/// `min(0.5, √‖∇f‖₁)·‖∇f‖₁`), then takes a step `α p` from MINPACK-2's `dcsrch` line
/// search, falling back to the strong-Wolfe search of [`super::Lbfgs`] (SciPy's
/// `line_search_wolfe2`) when `dcsrch` finds no step.
///
/// The Hessian `H` comes from the cost's [`Evaluation::hessian`] (for example
/// `qcore_rt::hessian(...).map(Evaluation::from)`) and is used only through products
/// `H v` that read its lower triangle. Where the first CG direction meets negative
/// curvature the step is steepest descent scaled by that curvature, so the method
/// leaves saddle points.
///
/// The run stops with [`StopReason::StepTolerance`] when the step just taken has
/// `‖α p‖₁ ≤ P · step_tolerance` (SciPy's only test). The cost must return a gradient
/// at every point it is called at and a Hessian at every point that becomes an
/// iterate ([`OptimizeError::HessianRequired`] otherwise, after the first evaluation).
/// A line search that finds no step, or an inner CG loop that runs out (a Hessian that
/// is not positive definite), ends the run with [`StopReason::MaxIterations`] and
/// `converged = false`. `NewtonCg` takes no bounds.
#[derive(Clone, Debug)]
pub struct NewtonCg {
    /// SciPy `maxiter`, whose default is `200·P`.
    pub max_iterations: usize,
    /// SciPy `xtol`: stop when the step has `‖Δx‖₁ ≤ P · step_tolerance`.
    pub step_tolerance: f64,
    /// Stop when `‖∇f‖∞ ≤ gradient_tolerance` at an iterate; 0 turns it off. SciPy has
    /// no gradient test.
    pub gradient_tolerance: f64,
    /// `|f_k − f_{k−1}| ≤ value_tolerance · max(1, |f_k|)`; 0 turns it off.
    pub value_tolerance: f64,
    /// Inner CG steps per iteration; `None` is SciPy's `20·P`.
    pub max_cg_iterations: Option<usize>,
    /// The sufficient-decrease constant of both line searches (SciPy `c1`).
    pub armijo: f64,
    /// The curvature constant of both line searches (SciPy `c2`), above `armijo`.
    pub curvature: f64,
}

impl Default for NewtonCg {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            step_tolerance: 1e-5,
            gradient_tolerance: 1e-8,
            value_tolerance: 0.0,
            max_cg_iterations: None,
            armijo: 1e-4,
            curvature: 0.9,
        }
    }
}

/// `scalar_search_wolfe1`'s fixed arguments.
const AMAX: f64 = 50.0;
const AMIN: f64 = 1e-8;
const XTOL: f64 = 1e-14;
const MAX_DCSRCH_ITERATIONS: usize = 100;

/// The first trial step of SciPy's `scalar_search_wolfe1` and `scalar_search_wolfe2`.
fn first_trial(phi0: f64, old_phi0: Option<f64>, derphi0: f64) -> f64 {
    let alpha1 = match old_phi0 {
        Some(old) if derphi0 != 0.0 => 1.0f64.min(1.01 * 2.0 * (phi0 - old) / derphi0),
        _ => 1.0,
    };
    // `alpha1 < 0` is false for NaN, which SciPy keeps too.
    if alpha1 < 0.0 {
        1.0
    } else {
        alpha1
    }
}

fn l1_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |s, a| s + a.abs())
}

/// The truncated CG of `_minimize_newtoncg`: the direction, or `None` when the inner
/// loop runs out (SciPy's status 3).
pub(super) fn truncated_cg(
    gradient: &[f64],
    hessian: &[f64],
    max_steps: usize,
) -> Option<Vec<f64>> {
    let n = gradient.len();
    let b: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let maggrad = l1_norm(&b);
    let eta = 0.5f64.min(maggrad.sqrt());
    let termcond = eta * maggrad;
    let mut xsupi = vec![0.0; n];
    let mut ri: Vec<f64> = b.iter().map(|v| -v).collect();
    let mut psupi: Vec<f64> = ri.iter().map(|v| -v).collect();
    let mut dri0 = dot(&ri, &ri);
    for i in 0..max_steps {
        if l1_norm(&ri) <= termcond {
            return Some(xsupi);
        }
        let ap = symmetric_mul_vec(hessian, &psupi, n);
        let curv = dot(&psupi, &ap);
        if (0.0..=3.0 * f64::EPSILON).contains(&curv) {
            return Some(xsupi);
        } else if curv < 0.0 {
            if i == 0 {
                // Steepest descent, scaled by the curvature met.
                let scale = dri0 / -curv;
                xsupi = b.iter().map(|bi| scale * bi).collect();
            }
            return Some(xsupi);
        }
        let alphai = dri0 / curv;
        for (x, p) in xsupi.iter_mut().zip(&psupi) {
            *x += alphai * p;
        }
        for (r, a) in ri.iter_mut().zip(&ap) {
            *r += alphai * a;
        }
        let dri1 = dot(&ri, &ri);
        let betai = dri1 / dri0;
        psupi = ri.iter().zip(&psupi).map(|(r, p)| -r + betai * p).collect();
        dri0 = dri1;
    }
    None
}

impl NewtonCg {
    fn check_options<E>(&self) -> Result<(), Failure<E>> {
        non_negative("step_tolerance", self.step_tolerance)?;
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        if self.max_cg_iterations == Some(0) {
            return Err(invalid("max_cg_iterations must be at least 1"));
        }
        // SciPy's `_check_c1_c2`.
        if !(self.armijo.is_finite()
            && self.curvature.is_finite()
            && 0.0 < self.armijo
            && self.armijo < self.curvature
            && self.curvature < 1.0)
        {
            return Err(invalid(
                "armijo and curvature must satisfy 0 < armijo < curvature < 1",
            ));
        }
        Ok(())
    }
}

/// The last point evaluated: the accepted step when a line search succeeds.
struct Trial {
    x: Vec<f64>,
    value: f64,
    gradient: Vec<f64>,
    hessian: Option<Vec<f64>>,
}

impl Optimizer for NewtonCg {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.check_options()?;
        check_start(start)?;

        let n = start.len();
        let cg_steps = self.max_cg_iterations.unwrap_or(20 * n);
        let step_limit = n as f64 * self.step_tolerance;
        let search_options = DcsrchOptions {
            ftol: self.armijo,
            gtol: self.curvature,
            xtol: XTOL,
            stpmin: AMIN,
            stpmax: AMAX,
        };
        let mut ev = Evaluator::new(cost, n);
        let mut x = start.to_vec();
        let (mut value, mut gradient, mut hessian) =
            ev.call_second_order(&x, SecondOrder::Hessian)?;
        let mut history = Vec::new();
        let mut previous: Option<f64> = None;
        let mut k = 0;
        loop {
            let grad_norm = max_norm(&gradient);
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(grad_norm),
                shots: ev.shots,
            });
            let stop = (k == self.max_iterations)
                .then_some(StopReason::MaxIterations)
                .or_else(|| {
                    // `tolerance_stop` with the gradient test off at 0 (D3).
                    let gradient_tolerance = if self.gradient_tolerance > 0.0 {
                        self.gradient_tolerance
                    } else {
                        -1.0
                    };
                    tolerance_stop(
                        k,
                        grad_norm,
                        gradient_tolerance,
                        self.value_tolerance,
                        value,
                        previous.unwrap_or(f64::NAN),
                    )
                });
            if let Some(reason) = stop {
                return Ok(finish(x, value, k, ev.count, reason, history, ev.shots));
            }

            let Some(p) = truncated_cg(&gradient, &hessian, cg_steps) else {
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
            let derphi0 = dot(&gradient, &p);

            // `_line_search_wolfe12`: φ(α) = f(x + α p). SciPy's `ScalarFunction`
            // remembers the last point it evaluated, so a trial at that point (the
            // iterate itself, or the last trial of `dcsrch` retried by the fallback)
            // costs no call; `last` plays that part, starting at the iterate.
            let mut last = Trial {
                x: x.clone(),
                value,
                gradient: gradient.clone(),
                hessian: Some(hessian.clone()),
            };
            let mut phi = |alpha: f64| -> Result<(f64, f64), Failure<E>> {
                let candidate: Vec<f64> =
                    x.iter().zip(&p).map(|(xi, pi)| xi + alpha * pi).collect();
                if candidate != last.x {
                    let evaluation = ev.evaluate(&candidate, &Request::with_gradient())?;
                    let trial_gradient = ev.checked_gradient(evaluation.gradient)?;
                    last = Trial {
                        x: candidate,
                        value: evaluation.value,
                        gradient: trial_gradient,
                        hessian: evaluation.hessian,
                    };
                }
                Ok((last.value, dot(&last.gradient, &p)))
            };
            let alpha1 = first_trial(value, previous, derphi0);
            let mut step = dcsrch(
                &mut phi,
                alpha1,
                value,
                derphi0,
                &search_options,
                MAX_DCSRCH_ITERATIONS,
            )?
            .step;
            if step.is_none() {
                let alpha1 = first_trial(value, previous, derphi0);
                step = strong_wolfe_search_from(
                    &mut phi,
                    value,
                    derphi0,
                    alpha1,
                    self.armijo,
                    self.curvature,
                )?
                .map(|(alpha, _, _)| alpha);
            }
            // Both searches end on the step they accept, so `last` is that step.
            let trial = last;
            let Some(alpha) = step else {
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
            let update: Vec<f64> = p.iter().map(|pi| alpha * pi).collect();
            let update_l1norm = l1_norm(&update);
            let parts = ev.complete_second_order(
                &trial.x,
                Evaluation {
                    hessian: trial.hessian,
                    ..Evaluation::with_gradient(trial.value, trial.gradient)
                },
                SecondOrder::Hessian,
            )?;
            previous = Some(value);
            x = trial.x;
            (value, gradient, hessian) = parts;
            k += 1;
            if update_l1norm <= step_limit {
                history.push(Step {
                    iteration: k,
                    value,
                    gradient_norm: Some(max_norm(&gradient)),
                    shots: ev.shots,
                });
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::StepTolerance,
                    history,
                    ev.shots,
                ));
            }
        }
    }
}
