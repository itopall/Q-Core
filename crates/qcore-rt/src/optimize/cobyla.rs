//! COBYLA (`docs/cobyla-constraints.md` D1–D4): Powell's trust-region method on linear
//! approximations of the cost and the constraints, ported from the Fortran of SciPy
//! 1.15.3 (`cobyla2.f`: `COBYLB`, `trstlp.f`: `TRSTLP`) in its order of operations.
//!
//! Matrices are column-major as in the Fortran, with indices from 0. The Fortran's
//! single-precision literals (`1.0E-6`, `2.2E-16`, `0.1`) keep their single-precision
//! values.

use super::{
    check_bounds, check_start, finish, invalid, non_negative, positive, Bounds, Evaluator, Failure,
    OptimizeError, OptimizeResult, Optimizer, Request, RequestedCost, Step, StopReason,
};
use std::fmt;
use std::sync::Arc;

type ConstraintFn = dyn Fn(&[f64]) -> Vec<f64> + Send + Sync;

#[derive(Clone)]
struct Constraint {
    function: Arc<ConstraintFn>,
    /// `h(x) = 0`, imposed as `h(x) ≥ 0`, then `−h(x) ≥ 0`.
    equality: bool,
}

/// Inequality constraints `g(x) ≥ 0`, in the order they were added
/// (`docs/cobyla-constraints.md` D1). Only [`Cobyla`] reads them.
///
/// The functions are classical and cannot fail. A value that is not finite ends the run
/// with [`OptimizeError::NonFinite`], and a function that returns another number of
/// values than at the start with [`OptimizeError::DimensionMismatch`].
#[derive(Clone, Default)]
pub struct Constraints {
    constraints: Vec<Constraint>,
}

impl Constraints {
    /// No constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every value `g` returns must be non-negative.
    pub fn at_least_zero(self, g: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self {
        self.with(g, false)
    }

    /// Every value `h` returns must be zero: `h(x) ≥ 0`, then `−h(x) ≥ 0`.
    pub fn equal_zero(self, h: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static) -> Self {
        self.with(h, true)
    }

    fn with(
        mut self,
        function: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
        equality: bool,
    ) -> Self {
        self.constraints.push(Constraint {
            function: Arc::new(function),
            equality,
        });
        self
    }
}

impl fmt::Debug for Constraints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Constraints")
            .field("functions", &self.constraints.len())
            .finish()
    }
}

/// COBYLA, Powell's *Constrained Optimization BY Linear Approximations*
/// (`docs/cobyla-constraints.md`), value only (a gradient the cost returns is ignored).
/// It follows SciPy 1.15.3's `minimize(method="COBYLA")`; SciPy 1.16 and later run other
/// code and take other steps.
///
/// The method keeps `P + 1` points, models the cost and every constraint linearly
/// through them, and moves within a trust region whose radius falls from
/// `initial_radius` to `final_radius`. `max_evaluations` must allow the first `P + 1`
/// points. [`OptimizeResult::iterations`] counts the evaluations after those, and each
/// [`Step::value`] is the cost at the best point by the merit function
/// `f(x) + μ · max(0, −g_1(x), …)`; it can rise when `μ` changes or a violation is
/// repaired.
///
/// **Constraints and bounds hold at the end, not during the run.** Unlike every other
/// optimizer with `bounds`, COBYLA evaluates the cost outside the box: bounds are linear
/// constraints after the caller's. The start may violate a constraint but must lie in
/// the box.
///
/// **What is returned.** The run returns SciPy's point when its violation is at most
/// `feasibility_tolerance`. Otherwise it returns the evaluated point with the lowest cost
/// among those within the tolerance or, without one, the point with the least violation.
/// [`OptimizeResult::max_violation`] is the violation at the returned point. A run that
/// reaches `final_radius` ends with
///
/// - [`StopReason::RadiusTolerance`] and `converged = true` at SciPy's point;
/// - [`StopReason::RadiusTolerance`] and `converged = false` at another point within the
///   tolerance, which can be far from the minimum;
/// - [`StopReason::Infeasible`] when no evaluated point is within the tolerance. This
///   speaks of the evaluated points; the problem may still have a feasible one.
///
/// The remedy for the last two is a smaller `final_radius`. The run can also end with
/// [`StopReason::MaxEvaluations`] or [`StopReason::RoundingErrors`].
#[derive(Clone, Debug)]
pub struct Cobyla {
    /// The first trust-region radius, a reasonable first change of every parameter
    /// (SciPy `rhobeg`).
    pub initial_radius: f64,
    /// The last trust-region radius, roughly the accuracy in the parameters (SciPy
    /// `tol`); at most `initial_radius`.
    pub final_radius: f64,
    /// Limit on cost evaluations (SciPy `maxiter`), at least `P + 1`.
    pub max_evaluations: usize,
    /// The largest violation a converged result may have (SciPy `catol`).
    pub feasibility_tolerance: f64,
    /// Constraints on the parameters, evaluated once per cost evaluation, after the
    /// cost and at the same point.
    pub constraints: Option<Constraints>,
    /// Optional box bounds, imposed as constraints: the cost is evaluated outside them.
    pub bounds: Option<Bounds>,
}

impl Default for Cobyla {
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            final_radius: 1e-4,
            max_evaluations: 1000,
            feasibility_tolerance: 2e-4,
            constraints: None,
            bounds: None,
        }
    }
}

impl Cobyla {
    fn check_options<E>(&self, n: usize) -> Result<(), Failure<E>> {
        positive("initial_radius", self.initial_radius)?;
        positive("final_radius", self.final_radius)?;
        if self.final_radius > self.initial_radius {
            return Err(invalid("final_radius must be at most initial_radius"));
        }
        non_negative("feasibility_tolerance", self.feasibility_tolerance)?;
        if self.max_evaluations < n + 1 {
            return Err(invalid(format!(
                "max_evaluations must be at least {} (the initial simplex)",
                n + 1
            )));
        }
        Ok(())
    }
}

/// `DMAX1`: `b` when the two are equal or one is NaN, as the compiled `maxsd` gives.
fn fmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// `DMIN1`, likewise.
fn fmin(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// `start + Σ a_i b_i`, added in order.
fn sum_products(start: f64, a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(start, |sum, (x, y)| sum + x * y)
}

/// Column `k` of a column-major matrix with `rows` rows.
fn column(matrix: &[f64], rows: usize, k: usize) -> &[f64] {
    &matrix[k * rows..(k + 1) * rows]
}

/// One evaluated point.
#[derive(Clone)]
struct Point {
    x: Vec<f64>,
    value: f64,
    violation: f64,
}

/// Evaluates the cost and the constraints together and remembers the points D4 may
/// return.
struct Problem<'a, 'c, E> {
    evaluator: Evaluator<'c, E>,
    constraints: &'a [Constraint],
    bounds: Option<&'a Bounds>,
    /// Values per constraint function, known from the first evaluation on.
    lengths: Vec<usize>,
    tolerance: f64,
    /// The lowest cost among the points within the tolerance, the first of equals.
    best_feasible: Option<Point>,
    /// The least violation, the first of equals.
    least_violation: Option<Point>,
}

impl<E> Problem<'_, '_, E> {
    /// The constraint values at `x`, then the cost, then the greatest violation: one
    /// column of the Fortran's `DATMAT`.
    fn evaluate(&mut self, x: &[f64]) -> Result<Vec<f64>, Failure<E>> {
        let value = self.evaluator.evaluate(x, &Request::value())?.value;
        let mut column = Vec::new();
        for (i, constraint) in self.constraints.iter().enumerate() {
            let values = (constraint.function)(x);
            match self.lengths.get(i) {
                None => self.lengths.push(values.len()),
                Some(&expected) if expected != values.len() => {
                    return Err(OptimizeError::DimensionMismatch {
                        expected,
                        got: values.len(),
                    });
                }
                Some(_) => {}
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err(OptimizeError::NonFinite);
            }
            column.extend_from_slice(&values);
            if constraint.equality {
                column.extend(values.iter().map(|v| -v));
            }
        }
        if let Some(bounds) = self.bounds {
            let finite = |(_, b): &(&f64, &f64)| b.is_finite();
            column.extend(
                x.iter()
                    .zip(&bounds.lower)
                    .filter(finite)
                    .map(|(x, l)| x - l),
            );
            column.extend(
                x.iter()
                    .zip(&bounds.upper)
                    .filter(finite)
                    .map(|(x, u)| u - x),
            );
        }
        let violation = column.iter().fold(0.0, |worst, g| fmax(worst, -g));
        column.extend([value, violation]);
        self.remember(x, value, violation);
        Ok(column)
    }

    fn remember(&mut self, x: &[f64], value: f64, violation: f64) {
        let point = || {
            Some(Point {
                x: x.to_vec(),
                value,
                violation,
            })
        };
        if violation <= self.tolerance
            && self.best_feasible.as_ref().is_none_or(|p| value < p.value)
        {
            self.best_feasible = point();
        }
        if self
            .least_violation
            .as_ref()
            .is_none_or(|p| violation < p.violation)
        {
            self.least_violation = point();
        }
    }
}

/// The simplex of `COBYLB` and what is known at its vertices.
struct Simplex {
    n: usize,
    /// The number of constraints. A column of `data` has `m + 2` entries: the
    /// constraint values, the cost (`m`) and the greatest violation (`m + 1`).
    m: usize,
    /// `SIM`, `n × (n + 1)`: the displacements of the other vertices from the best one,
    /// then the best vertex.
    sim: Vec<f64>,
    /// `SIMI`, `n × n`: the inverse of the displacements.
    simi: Vec<f64>,
    /// `DATMAT`, `(m + 2) × (n + 1)`: a column per vertex.
    data: Vec<f64>,
}

impl Simplex {
    fn value(&self, vertex: usize) -> f64 {
        self.data[vertex * (self.m + 2) + self.m]
    }

    fn violation(&self, vertex: usize) -> f64 {
        self.data[vertex * (self.m + 2) + self.m + 1]
    }

    fn merit(&self, vertex: usize, mu: f64) -> f64 {
        self.value(vertex) + mu * self.violation(vertex)
    }

    fn set_data(&mut self, vertex: usize, column: &[f64]) {
        let rows = self.m + 2;
        self.data[vertex * rows..(vertex + 1) * rows].copy_from_slice(column);
    }

    fn best(&self) -> &[f64] {
        column(&self.sim, self.n, self.n)
    }

    /// The best vertex plus `dx`.
    fn at_offset(&self, dx: &[f64]) -> Vec<f64> {
        self.best().iter().zip(dx).map(|(b, d)| b + d).collect()
    }

    /// Row `j` of the inverse times `dx`.
    fn inverse_times(&self, j: usize, dx: &[f64]) -> f64 {
        (0..self.n).fold(0.0, |sum, i| sum + self.simi[i * self.n + j] * dx[i])
    }

    /// The vertex with the least merit. While `mu = 0`, equal merits go to the smaller
    /// violation.
    fn best_by_merit(&self, mu: f64) -> usize {
        let mut best = self.n;
        let mut least = self.merit(self.n, mu);
        for j in 0..self.n {
            let merit = self.merit(j, mu);
            if merit < least {
                best = j;
                least = merit;
            } else if merit == least && mu == 0.0 && self.violation(j) < self.violation(best) {
                best = j;
            }
        }
        best
    }

    /// Makes `vertex` the best one, the origin of the displacements.
    fn switch_best(&mut self, vertex: usize) {
        let n = self.n;
        if vertex == n {
            return;
        }
        let rows = self.m + 2;
        for i in 0..rows {
            self.data.swap(n * rows + i, vertex * rows + i);
        }
        for i in 0..n {
            let shift = self.sim[vertex * n + i];
            self.sim[vertex * n + i] = 0.0;
            self.sim[n * n + i] += shift;
            let mut sum = 0.0;
            for k in 0..n {
                self.sim[k * n + i] -= shift;
                sum -= self.simi[i * n + k];
            }
            self.simi[i * n + vertex] = sum;
        }
    }

    /// Whether the kept inverse is off by more than 0.1 in an entry, or is NaN.
    fn inverse_is_damaged(&self) -> bool {
        let n = self.n;
        (0..n).any(|i| {
            (0..n).any(|j| {
                let identity = if i == j { -1.0 } else { 0.0 };
                let error = (0..n).fold(identity, |sum, k| {
                    sum + self.simi[k * n + i] * self.sim[j * n + k]
                });
                error.is_nan() || error.abs() > 0.1
            })
        })
    }

    /// The gradients of the linear models, one column per constraint, then minus the
    /// cost's.
    fn model_gradients(&self) -> Vec<f64> {
        let (n, rows) = (self.n, self.m + 2);
        let mut a = Vec::with_capacity(n * (self.m + 1));
        for k in 0..=self.m {
            let at_best = -self.data[n * rows + k];
            let differences: Vec<f64> = (0..n).map(|j| self.data[j * rows + k] + at_best).collect();
            for i in 0..n {
                let slope = sum_products(0.0, &differences, column(&self.simi, n, i));
                a.push(if k == self.m { -slope } else { slope });
            }
        }
        a
    }

    /// Replaces the displacement of `vertex` by `dx` and updates the inverse.
    fn replace(&mut self, vertex: usize, dx: &[f64]) {
        let n = self.n;
        self.sim[vertex * n..(vertex + 1) * n].copy_from_slice(dx);
        let pivot = self.inverse_times(vertex, dx);
        for i in 0..n {
            self.simi[i * n + vertex] /= pivot;
        }
        for j in (0..n).filter(|&j| j != vertex) {
            let factor = self.inverse_times(j, dx);
            for i in 0..n {
                self.simi[i * n + j] -= factor * self.simi[i * n + vertex];
            }
        }
    }

    /// The penalty for the reduced radius: 0 when no constraint is close to deciding,
    /// otherwise lowered to the ratio of the cost's range to the least constraint range.
    fn reduced_penalty(&self, mu: f64) -> f64 {
        let (n, m, rows) = (self.n, self.m, self.m + 2);
        let range = |k: usize| {
            let at_best = self.data[n * rows + k];
            (0..n).fold((at_best, at_best), |(low, high), i| {
                let v = self.data[i * rows + k];
                (fmin(low, v), fmax(high, v))
            })
        };
        let mut denominator = 0.0;
        for k in 0..m {
            let (low, high) = range(k);
            if low < 0.5 * high {
                let width = fmax(high, 0.0) - low;
                denominator = if denominator <= 0.0 {
                    width
                } else {
                    fmin(denominator, width)
                };
            }
        }
        let (low, high) = range(m);
        if denominator == 0.0 {
            0.0
        } else if high - low < mu * denominator {
            (high - low) / denominator
        } else {
            mu
        }
    }
}

/// How `COBYLB` ended, with SciPy's point.
struct End {
    reason: StopReason,
    point: Point,
}

const ALPHA: f64 = 0.25;
const BETA: f64 = 2.1;
const GAMMA: f64 = 0.5;
const DELTA: f64 = 1.1;

/// The geometry of the simplex at radius `rho`.
struct Geometry {
    /// The least distance of a vertex from the opposite face, `ρ/4`.
    least_distance: f64,
    /// The greatest distance of a vertex from the best one, `2.1ρ`.
    greatest_edge: f64,
    /// `VSIG`: the distance of each vertex from the opposite face.
    distances: Vec<f64>,
    /// `VETA`: the distance of each vertex from the best one.
    edges: Vec<f64>,
}

impl Geometry {
    fn new(simplex: &Simplex, rho: f64) -> Self {
        let n = simplex.n;
        let square = |sum: f64, v: f64| sum + v * v;
        Self {
            least_distance: ALPHA * rho,
            greatest_edge: BETA * rho,
            distances: (0..n)
                .map(|j| {
                    let row = (0..n).map(|i| simplex.simi[i * n + j]);
                    1.0 / row.fold(0.0, square).sqrt()
                })
                .collect(),
            edges: (0..n)
                .map(|j| {
                    let edge = column(&simplex.sim, n, j).iter().copied();
                    edge.fold(0.0, square).sqrt()
                })
                .collect(),
        }
    }

    fn is_acceptable(&self) -> bool {
        !self
            .distances
            .iter()
            .zip(&self.edges)
            .any(|(&d, &e)| d < self.least_distance || e > self.greatest_edge)
    }

    /// The vertex to replace in a simplex that is not acceptable: the farthest from the
    /// best one if any is too far, else the nearest to its opposite face.
    fn vertex_to_repair(&self) -> Option<usize> {
        let mut vertex = None;
        let mut limit = self.greatest_edge;
        for (j, &edge) in self.edges.iter().enumerate() {
            if edge > limit {
                vertex = Some(j);
                limit = edge;
            }
        }
        if vertex.is_none() {
            for (j, &distance) in self.distances.iter().enumerate() {
                if distance < limit {
                    vertex = Some(j);
                    limit = distance;
                }
            }
        }
        vertex
    }
}

/// The step that repairs the geometry by moving `vertex`: `ρ/2` along the normal of the
/// opposite face, on the side where the merit is predicted to be lower.
fn repair_step(simplex: &Simplex, a: &[f64], scale: f64, vertex: usize, mu: f64) -> Vec<f64> {
    let (n, m) = (simplex.n, simplex.m);
    let mut dx: Vec<f64> = (0..n)
        .map(|i| scale * simplex.simi[i * n + vertex])
        .collect();
    let at_best = column(&simplex.data, m + 2, n);
    let (mut violation_plus, mut violation_minus) = (0.0, 0.0);
    for (k, &value) in at_best[..m].iter().enumerate() {
        let change = sum_products(0.0, column(a, n, k), &dx);
        violation_plus = fmax(violation_plus, -change - value);
        violation_minus = fmax(violation_minus, change - value);
    }
    let reduction = sum_products(0.0, column(a, n, m), &dx);
    if mu * (violation_plus - violation_minus) > reduction + reduction {
        for d in &mut dx {
            *d = -*d;
        }
    }
    dx
}

/// The vertex a trial at `dx` from the best one replaces, or `None` to leave the simplex.
fn vertex_to_drop(
    simplex: &Simplex,
    geometry: &Geometry,
    dx: &[f64],
    reduction: f64,
    rho: f64,
) -> Option<usize> {
    let n = simplex.n;
    // A trial that improves the merit must enter, so any ratio will do.
    let mut ratio = if reduction <= 0.0 { 1.0 } else { 0.0 };
    let mut vertex = None;
    let mut new_distances = Vec::with_capacity(n);
    for (j, &distance) in geometry.distances.iter().enumerate() {
        let size = simplex.inverse_times(j, dx).abs();
        if size > ratio {
            vertex = Some(j);
            ratio = size;
        }
        new_distances.push(size * distance);
    }
    let mut longest = DELTA * rho;
    let mut far = None;
    for (j, &distance) in new_distances.iter().enumerate() {
        if distance >= geometry.least_distance || distance >= geometry.distances[j] {
            let edge = if reduction > 0.0 {
                let other = column(&simplex.sim, n, j);
                dx.iter()
                    .zip(other)
                    .fold(0.0, |sum, (d, s)| sum + (d - s) * (d - s))
                    .sqrt()
            } else {
                geometry.edges[j]
            };
            if edge > longest {
                far = Some(j);
                longest = edge;
            }
        }
    }
    far.or(vertex)
}

/// `COBYLB`, with one [`Step`] per evaluation after the initial simplex.
fn cobylb<E>(
    options: &Cobyla,
    problem: &mut Problem<'_, '_, E>,
    start: &[f64],
    history: &mut Vec<Step>,
) -> Result<End, Failure<E>> {
    let n = start.len();
    let mut rho = options.initial_radius;
    let mut mu = 0.0;
    let mut simplex = initial_simplex(problem, start, rho)?;
    let m = simplex.m;

    let mut record = |simplex: &Simplex, mu: f64, shots: Option<u64>| {
        history.push(Step {
            iteration: history.len(),
            value: simplex.value(simplex.best_by_merit(mu)),
            gradient_norm: None,
            shots,
        });
    };
    record(&simplex, mu, problem.evaluator.shots);

    let end_at_best = |simplex: &Simplex, reason: StopReason| End {
        reason,
        point: Point {
            x: simplex.best().to_vec(),
            value: simplex.value(n),
            violation: simplex.violation(n),
        },
    };

    // `IBRNCH = 1`: take a trust-region step even when the simplex is not acceptable.
    let mut step_anyway = true;
    loop {
        simplex.switch_best(simplex.best_by_merit(mu));
        if simplex.inverse_is_damaged() {
            return Ok(end_at_best(&simplex, StopReason::RoundingErrors));
        }
        let a = simplex.model_gradients();
        let geometry = Geometry::new(&simplex, rho);
        let acceptable = geometry.is_acceptable();

        if !step_anyway && !acceptable {
            let vertex = geometry
                .vertex_to_repair()
                .expect("an edge or a distance is out of range in an unacceptable simplex");
            let scale = GAMMA * rho * geometry.distances[vertex];
            let dx = repair_step(&simplex, &a, scale, vertex, mu);
            simplex.replace(vertex, &dx);
            if problem.evaluator.count >= options.max_evaluations {
                return Ok(end_at_best(&simplex, StopReason::MaxEvaluations));
            }
            let evaluated = problem.evaluate(&simplex.at_offset(&dx))?;
            simplex.set_data(vertex, &evaluated);
            record(&simplex, mu, problem.evaluator.shots);
            step_anyway = true;
            continue;
        }

        let b: Vec<f64> = column(&simplex.data, m + 2, n)[..m]
            .iter()
            .map(|g| -g)
            .collect();
        let (dx, full) = LinearStep::solve(&a, &b, n, rho);
        if dx.iter().any(|d| d.is_nan()) {
            return Ok(end_at_best(&simplex, StopReason::RoundingErrors));
        }
        let mut last_trial = None;
        if full || sum_products(0.0, &dx, &dx) >= 0.25 * rho * rho {
            // The predicted change of the cost and the predicted greatest violation.
            let modelled = |k: usize, at_best: f64| {
                let gradient = column(&a, n, k);
                gradient
                    .iter()
                    .zip(&dx)
                    .fold(at_best, |s, (g, d)| s - g * d)
            };
            let new_violation = (0..m).fold(0.0, |worst, k| fmax(worst, modelled(k, b[k])));
            let change = modelled(m, 0.0);
            let violation_reduction = simplex.violation(n) - new_violation;
            let least_mu = if violation_reduction > 0.0 {
                change / violation_reduction
            } else {
                0.0
            };
            if mu < 1.5 * least_mu {
                mu = 2.0 * least_mu;
                if simplex.best_by_merit(mu) != n {
                    continue;
                }
            }
            let mut predicted = mu * violation_reduction - change;

            step_anyway = true;
            if problem.evaluator.count >= options.max_evaluations {
                return Ok(end_at_best(&simplex, StopReason::MaxEvaluations));
            }
            let x = simplex.at_offset(&dx);
            let evaluated = problem.evaluate(&x)?;
            let (value, violation) = (evaluated[m], evaluated[m + 1]);
            let mut reduction = simplex.merit(n, mu) - (value + mu * violation);
            if mu == 0.0 && value == simplex.value(n) {
                predicted = violation_reduction;
                reduction = simplex.violation(n) - violation;
            }
            let dropped = vertex_to_drop(&simplex, &geometry, &dx, reduction, rho);
            if let Some(vertex) = dropped {
                simplex.replace(vertex, &dx);
                simplex.set_data(vertex, &evaluated);
            }
            record(&simplex, mu, problem.evaluator.shots);
            if dropped.is_some() && reduction > 0.0 && reduction >= 0.1 * predicted {
                continue;
            }
            last_trial = Some(Point {
                x,
                value,
                violation,
            });
        } else {
            step_anyway = true;
        }

        if !acceptable {
            step_anyway = false;
        } else if rho > options.final_radius {
            rho *= 0.5;
            if rho <= 1.5 * options.final_radius {
                rho = options.final_radius;
            }
            if mu > 0.0 {
                mu = simplex.reduced_penalty(mu);
            }
        } else {
            // SciPy returns the last trial after a step of full length, better or not
            // (owner decision 3).
            return Ok(match last_trial.filter(|_| full) {
                Some(point) => End {
                    reason: StopReason::RadiusTolerance,
                    point,
                },
                None => end_at_best(&simplex, StopReason::RadiusTolerance),
            });
        }
    }
}

/// The start and `rho` added to one component at a time, from the best vertex so far
/// (by cost alone).
fn initial_simplex<E>(
    problem: &mut Problem<'_, '_, E>,
    start: &[f64],
    rho: f64,
) -> Result<Simplex, Failure<E>> {
    let n = start.len();
    let mut x = start.to_vec();
    let first = problem.evaluate(&x)?;
    let rows = first.len();
    let mut s = Simplex {
        n,
        m: rows - 2,
        sim: vec![0.0; n * (n + 1)],
        simi: vec![0.0; n * n],
        data: vec![0.0; rows * (n + 1)],
    };
    s.sim[n * n..].copy_from_slice(start);
    for i in 0..n {
        s.sim[i * n + i] = rho;
        s.simi[i * n + i] = 1.0 / rho;
    }
    s.set_data(n, &first);
    for j in 0..n {
        x[j] += rho;
        let evaluated = problem.evaluate(&x)?;
        if s.value(n) <= evaluated[s.m] {
            s.set_data(j, &evaluated);
            x[j] = s.sim[n * n + j];
        } else {
            s.sim[n * n + j] = x[j];
            let previous = column(&s.data, rows, n).to_vec();
            s.set_data(j, &previous);
            s.set_data(n, &evaluated);
            for k in 0..=j {
                s.sim[k * n + j] = -rho;
                s.simi[k * n + j] = (k..=j).fold(0.0, |sum, i| sum - s.simi[k * n + i]);
            }
        }
    }
    Ok(s)
}

/// Whether `value` could be zero but for rounding, next to terms whose absolute values
/// add up to `size`.
fn is_negligible(value: f64, size: f64, tenth: f64, fifth: f64) -> bool {
    let a = size + tenth * value.abs();
    let b = size + fifth * value.abs();
    size >= a || a >= b
}

/// How a stage of [`LinearStep`] ended.
#[derive(PartialEq)]
enum StageEnd {
    /// The step reached the boundary of the trust region.
    Boundary,
    /// Stage one: no violation is left. Either stage: no further progress is possible.
    Inside,
}

/// `TRSTLP`: the step `dx` with `‖dx‖ ≤ ρ` that first minimises the greatest violation of
/// `a_k · dx ≥ b_k`, then, with the freedom left, maximises `a_m · dx` (minus the
/// modelled cost) without increasing a greatest violation.
struct LinearStep<'a> {
    n: usize,
    /// The number of constraints; index `m` is the cost, treated as a constraint in
    /// stage two.
    m: usize,
    a: &'a [f64],
    b: &'a [f64],
    rho: f64,
    dx: Vec<f64>,
    /// The greatest violation at `dx`.
    violation: f64,
    /// `IACT`: the constraint indices, the `active` ones first.
    order: Vec<usize>,
    /// `NACT`.
    active: usize,
    /// `Z`, orthogonal; its first `active` columns come from Gram–Schmidt on the active
    /// gradients.
    z: Vec<f64>,
    /// `ZDOTA`: each of those columns times its active gradient.
    z_dot_a: Vec<f64>,
    /// `VMULTC`: the multipliers of the active constraints, then the residuals of the
    /// others, in the order of `order`.
    multipliers: Vec<f64>,
    direction: Vec<f64>,
}

impl<'a> LinearStep<'a> {
    /// The step, and `false` when a degeneracy kept it from the full length `rho`
    /// (`IFULL`).
    fn solve(a: &'a [f64], b: &'a [f64], n: usize, rho: f64) -> (Vec<f64>, bool) {
        let m = b.len();
        let mut violation = 0.0;
        let mut worst = 0;
        for (k, &bk) in b.iter().enumerate() {
            if bk > violation {
                violation = bk;
                worst = k;
            }
        }
        let mut z = vec![0.0; n * n];
        for i in 0..n {
            z[i * n + i] = 1.0;
        }
        let mut multipliers: Vec<f64> = b.iter().map(|bk| violation - bk).collect();
        multipliers.push(0.0);
        let mut step = Self {
            n,
            m,
            a,
            b,
            rho,
            dx: vec![0.0; n],
            violation,
            order: (0..=m).collect(),
            active: 0,
            z,
            z_dot_a: vec![0.0; n],
            multipliers,
            direction: vec![0.0; n],
        };
        if violation != 0.0 && step.run_stage(m, worst) == StageEnd::Boundary {
            return (step.dx, true);
        }
        step.order[m] = m;
        step.multipliers[m] = 0.0;
        let full = step.run_stage(m + 1, m) == StageEnd::Boundary;
        (step.dx, full)
    }

    fn gradient(&self, constraint: usize) -> &'a [f64] {
        column(self.a, self.n, constraint)
    }

    /// One stage over the first `count` entries of `order` (`MCON`: `m` in stage one,
    /// `m + 1` in stage two), starting with the constraint at `position` (`ICON`).
    fn run_stage(&mut self, count: usize, mut position: usize) -> StageEnd {
        let stage_one = count == self.m;
        // The stage ends after three iterations in a row that neither improve on the best
        // objective nor enlarge the active set since then.
        let mut best = 0.0;
        let mut best_active = 0;
        let mut patience = 0;
        loop {
            let objective = if stage_one {
                self.violation
            } else {
                let cost = self.gradient(self.m);
                self.dx.iter().zip(cost).fold(0.0, |s, (d, g)| s - d * g)
            };
            if patience == 0 || objective < best {
                best = objective;
                best_active = self.active;
                patience = 3;
            } else if self.active > best_active {
                best_active = self.active;
                patience = 3;
            } else {
                patience -= 1;
                if patience == 0 {
                    return StageEnd::Inside;
                }
            }

            if position < self.active {
                self.deactivate(position);
                if stage_one {
                    let normal = column(&self.z, self.n, self.active);
                    let along = sum_products(0.0, &self.direction, normal);
                    for (d, z) in self.direction.iter_mut().zip(normal) {
                        *d -= along * z;
                    }
                }
            } else {
                if !self.activate(position, stage_one) {
                    return StageEnd::Inside;
                }
                if stage_one {
                    let last = self.active - 1;
                    let gradient = self.gradient(self.order[last]);
                    let excess = sum_products(0.0, &self.direction, gradient) - 1.0;
                    let scale = excess / self.z_dot_a[last];
                    let normal = column(&self.z, self.n, last);
                    for (d, z) in self.direction.iter_mut().zip(normal) {
                        *d -= scale * z;
                    }
                }
            }
            if !stage_one {
                // The cost is the last active constraint throughout stage two.
                let last = self.active - 1;
                let scale = 1.0 / self.z_dot_a[last];
                let normal = column(&self.z, self.n, last);
                for (d, z) in self.direction.iter_mut().zip(normal) {
                    *d = scale * z;
                }
            }

            let Some((length, to_boundary)) = self.step_length(stage_one) else {
                return StageEnd::Inside;
            };
            match self.advance(length, count, stage_one) {
                Some(blocking) => position = blocking,
                None if length == to_boundary => return StageEnd::Boundary,
                None if length.is_nan() => {
                    self.dx.fill(length);
                    return StageEnd::Boundary;
                }
                None => return StageEnd::Inside,
            }
        }
    }

    /// Adds the constraint at `position` to the active set, in place of the last active
    /// one when its gradient depends linearly on the active gradients. `false` when that
    /// is impossible.
    fn activate(&mut self, position: usize, stage_one: bool) -> bool {
        let n = self.n;
        let constraint = self.order[position];
        let gradient = self.gradient(constraint);
        // Rotate the free columns of `z` so that all but the first of them are orthogonal
        // to the gradient.
        let mut total = 0.0;
        for k in (self.active..n).rev() {
            let (mut product, mut size) = (0.0, 0.0);
            for (z, g) in column(&self.z, n, k).iter().zip(gradient) {
                let term = z * g;
                product += term;
                size += term.abs();
            }
            if is_negligible(product, size, 0.1, 0.2) {
                product = 0.0;
            }
            if total == 0.0 {
                total = product;
            } else {
                let norm = (product * product + total * total).sqrt();
                let (alpha, beta) = (product / norm, total / norm);
                total = norm;
                for i in 0..n {
                    let (zk, zp) = (self.z[k * n + i], self.z[(k + 1) * n + i]);
                    self.z[(k + 1) * n + i] = alpha * zp - beta * zk;
                    self.z[k * n + i] = alpha * zk + beta * zp;
                }
            }
        }
        if total != 0.0 {
            self.z_dot_a[self.active] = total;
            self.multipliers[position] = self.multipliers[self.active];
            self.multipliers[self.active] = 0.0;
            self.active += 1;
        } else {
            let Some(ratio) = self.exchange_ratio(gradient) else {
                return false;
            };
            // The Fortran finds the constraint that should leave (`IOUT`) but never reads
            // it, and its reordering loop cannot run (`ICON > NACT` here): the last
            // active constraint leaves.
            let last = self.active - 1;
            let product = sum_products(0.0, column(&self.z, n, last), gradient);
            if product == 0.0 {
                return false;
            }
            self.z_dot_a[last] = product;
            self.multipliers[position] = 0.0;
            self.multipliers[last] = ratio;
        }
        let last = self.active - 1;
        self.order[position] = self.order[last];
        self.order[last] = constraint;
        if !stage_one && constraint != self.m {
            // Keep the cost last.
            self.swap_active(last - 1);
        }
        true
    }

    /// Writes `gradient` as a combination of the active gradients and lowers their
    /// multipliers by the largest multiple of it that keeps them non-negative. Returns
    /// that multiple, or `None` when nothing bounds it.
    fn exchange_ratio(&mut self, gradient: &[f64]) -> Option<f64> {
        let mut rest = gradient.to_vec();
        let mut coefficients = vec![0.0; self.active];
        let mut ratio = -1.0;
        // With no active constraint the gradient is zero. The Fortran then reads before
        // `Z`, multiplies by that zero gradient and ends the stage, as `None` does.
        for k in (0..self.active).rev() {
            let (mut product, mut size) = (0.0, 0.0);
            for (z, g) in column(&self.z, self.n, k).iter().zip(&rest) {
                let term = z * g;
                product += term;
                size += term.abs();
            }
            if is_negligible(product, size, 0.1, 0.2) {
                continue;
            }
            let coefficient = product / self.z_dot_a[k];
            if coefficient > 0.0 && self.order[k] < self.m {
                let bound = self.multipliers[k] / coefficient;
                if ratio < 0.0 || bound < ratio {
                    ratio = bound;
                }
            }
            if k > 0 {
                for (r, g) in rest.iter_mut().zip(self.gradient(self.order[k])) {
                    *r -= coefficient * g;
                }
            }
            coefficients[k] = coefficient;
        }
        if ratio < 0.0 {
            return None;
        }
        for (multiplier, coefficient) in self.multipliers.iter_mut().zip(&coefficients) {
            *multiplier = fmax(0.0, *multiplier - ratio * coefficient);
        }
        Some(ratio)
    }

    /// Removes the constraint at `position` from the active set.
    fn deactivate(&mut self, position: usize) {
        for k in position..self.active - 1 {
            self.swap_active(k);
        }
        self.active -= 1;
    }

    /// Exchanges the active constraints at `k` and `k + 1`, rotating their columns of `z`.
    fn swap_active(&mut self, k: usize) {
        let n = self.n;
        let next = k + 1;
        let product = sum_products(0.0, column(&self.z, n, k), self.gradient(self.order[next]));
        let norm = (product * product + self.z_dot_a[next] * self.z_dot_a[next]).sqrt();
        let (alpha, beta) = (self.z_dot_a[next] / norm, product / norm);
        self.z_dot_a[next] = alpha * self.z_dot_a[k];
        self.z_dot_a[k] = norm;
        for i in 0..n {
            let (zk, zn) = (self.z[k * n + i], self.z[next * n + i]);
            self.z[next * n + i] = alpha * zk - beta * zn;
            self.z[k * n + i] = alpha * zn + beta * zk;
        }
        self.order.swap(k, next);
        self.multipliers.swap(k, next);
    }

    /// The step length along the direction and the length to the boundary: equal, unless
    /// stage one removes the violation earlier. `None` when `dx` is on the boundary or
    /// the step could be zero but for rounding.
    fn step_length(&self, stage_one: bool) -> Option<(f64, f64)> {
        let small = f64::from(1.0e-6_f32);
        let mut room = self.rho * self.rho;
        let (mut along, mut square) = (0.0, 0.0);
        for (&x, &d) in self.dx.iter().zip(&self.direction) {
            if x.abs() >= small * self.rho {
                room -= x * x;
            }
            along += x * d;
            square += d * d;
        }
        if room <= 0.0 {
            return None;
        }
        let mut root = (square * room).sqrt();
        if along.abs() >= small * root {
            root = (square * room + along * along).sqrt();
        }
        let to_boundary = room / (root + along);
        if !stage_one {
            return Some((to_boundary, to_boundary));
        }
        if is_negligible(self.violation, to_boundary, 0.1, 0.2) {
            return None;
        }
        Some((fmin(to_boundary, self.violation), to_boundary))
    }

    /// Moves `dx` by `length` along the direction, or up to where a multiplier or a
    /// residual would turn negative. Returns the position of the constraint that blocks.
    fn advance(&mut self, length: f64, count: usize, stage_one: bool) -> Option<usize> {
        let trial: Vec<f64> = self
            .dx
            .iter()
            .zip(&self.direction)
            .map(|(x, d)| x + length * d)
            .collect();
        let old_violation = self.violation;
        if stage_one {
            self.violation = self.order[..self.active].iter().fold(0.0, |worst, &k| {
                let products = trial.iter().zip(self.gradient(k));
                fmax(worst, products.fold(self.b[k], |s, (x, g)| s - g * x))
            });
        }

        // The multipliers and residuals at the trial point.
        let mut next = vec![0.0; count];
        let mut rest = trial.clone();
        for k in (0..self.active).rev() {
            let (mut product, mut size) = (0.0, 0.0);
            for (z, r) in column(&self.z, self.n, k).iter().zip(&rest) {
                let term = z * r;
                product += term;
                size += term.abs();
            }
            if is_negligible(product, size, 0.1, 0.2) {
                product = 0.0;
            }
            next[k] = product / self.z_dot_a[k];
            if k > 0 {
                for (r, g) in rest.iter_mut().zip(self.gradient(self.order[k])) {
                    *r -= next[k] * g;
                }
            }
        }
        if !stage_one {
            next[self.active - 1] = fmax(0.0, next[self.active - 1]);
        }
        let (tenth, fifth) = (f64::from(0.1_f32), f64::from(0.2_f32));
        for k in self.active..count {
            let constraint = self.order[k];
            let bound = self.b[constraint];
            let mut residual = self.violation - bound;
            let mut size = self.violation + bound.abs();
            for (g, x) in self.gradient(constraint).iter().zip(&trial) {
                let term = g * x;
                residual += term;
                size += term.abs();
            }
            if is_negligible(residual, size, tenth, fifth) {
                residual = 0.0;
            }
            next[k] = residual;
        }

        // The fraction of the step that can be taken.
        let epsilon = f64::from(2.2e-16_f32);
        let mut ratio = 1.0;
        let mut blocking = None;
        for (k, v) in next.iter_mut().enumerate() {
            if *v > -epsilon && *v < epsilon {
                *v = 0.0;
            }
            if *v < 0.0 {
                let fraction = self.multipliers[k] / (self.multipliers[k] - *v);
                if fraction < ratio {
                    ratio = fraction;
                    blocking = Some(k);
                }
            }
        }
        let kept = 1.0 - ratio;
        for (x, t) in self.dx.iter_mut().zip(&trial) {
            *x = kept * *x + ratio * t;
        }
        for (multiplier, v) in self.multipliers.iter_mut().zip(&next) {
            *multiplier = fmax(0.0, kept * *multiplier + ratio * v);
        }
        if stage_one {
            self.violation = old_violation + ratio * (self.violation - old_violation);
        }
        blocking
    }
}

impl Optimizer for Cobyla {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        check_start(start)?;
        self.check_options(start.len())?;
        check_bounds(self.bounds.as_ref(), start)?;
        let mut problem = Problem {
            evaluator: Evaluator::new(cost, start.len()),
            constraints: self
                .constraints
                .as_ref()
                .map_or(&[], |c| c.constraints.as_slice()),
            bounds: self.bounds.as_ref(),
            lengths: Vec::new(),
            tolerance: self.feasibility_tolerance,
            best_feasible: None,
            least_violation: None,
        };
        let mut history = Vec::new();
        let End { reason, point } = cobylb(self, &mut problem, start, &mut history)?;

        // D4: SciPy's point, or the best point within the tolerance, or the least violation.
        let within = point.violation <= self.feasibility_tolerance;
        let reached_radius = reason == StopReason::RadiusTolerance;
        let (reason, point) = if within {
            (reason, point)
        } else if let Some(feasible) = problem.best_feasible {
            (reason, feasible)
        } else {
            let reason = if reached_radius {
                StopReason::Infeasible
            } else {
                reason
            };
            (reason, problem.least_violation.unwrap_or(point))
        };
        let iterations = history.len() - 1;
        Ok(OptimizeResult {
            converged: reached_radius && within,
            // `+ 0.0` turns the −0 of a constraint that is exactly 0 into 0.
            max_violation: Some(point.violation + 0.0),
            ..finish(
                point.x,
                point.value,
                iterations,
                problem.evaluator.count,
                reason,
                history,
                problem.evaluator.shots,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_inverse_is_detected() {
        // SIM = [[2, 1], [0, 4]] by columns (2, 0) and (1, 4), and its inverse.
        let simplex = |change: f64| Simplex {
            n: 2,
            m: 0,
            sim: vec![2.0, 0.0, 1.0, 4.0, 7.0, 7.0],
            simi: vec![0.5, 0.0, -0.125, 0.25 + change],
            data: vec![0.0; 6],
        };
        // The entry times 4 is the error of the product: within 0.1, then above it.
        assert!(!simplex(0.0).inverse_is_damaged());
        assert!(!simplex(0.02).inverse_is_damaged());
        assert!(simplex(0.03).inverse_is_damaged());
        assert!(simplex(-0.03).inverse_is_damaged());
        assert!(simplex(f64::NAN).inverse_is_damaged());
    }
}
