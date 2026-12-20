//! Trust-region Newton-CG (`docs/newton-cg-lbfgsb.md` D4): SciPy's
//! `_minimize_trust_region` with `CGSteihaugSubproblem`, line by line.

use super::{
    check_start, dot, finish, invalid, max_norm, non_negative, Evaluator, Failure, OptimizeError,
    OptimizeResult, Optimizer, Request, RequestedCost, SecondOrder, Step, StopReason,
};
use crate::linalg::symmetric_mul_vec;

/// Trust-region Newton-CG (`docs/newton-cg-lbfgsb.md` D4), as SciPy's
/// `minimize(method="trust-ncg")`: each iteration minimises the quadratic model
/// `m(p) = f + ∇fᵀp + ½ pᵀHp` inside `‖p‖₂ ≤ Δ` by Steihaug's conjugate gradients
/// (Nocedal and Wright, Algorithm 7.2), evaluates the cost at `x + p` and, with
/// `ρ = (f − f(x + p)) / (f − m(p))`, quarters the radius when `ρ < 0.25`, doubles it
/// (up to `max_radius`) when `ρ > 0.75` on a step that reached the boundary, and
/// accepts the step when `ρ > eta`. There is no line search.
///
/// The Hessian `H` comes from the cost's [`Evaluation::hessian`] (for example
/// `qcore_rt::hessian(...).map(Evaluation::from)`) and is used only through products
/// `H v` that read its lower triangle, so it may be indefinite: a direction of
/// non-positive curvature ends the inner solve on the region's boundary.
///
/// The cost must return a gradient and a Hessian at every point that becomes an
/// iterate ([`OptimizeError::HessianRequired`] otherwise, after the first evaluation);
/// a rejected step is evaluated but its gradient and Hessian are not read. A rejected
/// step counts as an iteration, as in SciPy. A model that predicts no decrease ends
/// the run with [`StopReason::MaxIterations`] and `converged = false` (SciPy's
/// status 2). `TrustNcg` takes no bounds.
#[derive(Clone, Debug)]
pub struct TrustNcg {
    /// The radius `Δ` of the first iteration (SciPy `initial_trust_radius`).
    pub initial_radius: f64,
    /// The largest radius (SciPy `max_trust_radius`); must exceed `initial_radius`.
    pub max_radius: f64,
    /// The acceptance threshold on `ρ` (SciPy `eta`), in `[0, 0.25)`.
    pub eta: f64,
    /// Iterations, rejected steps included (SciPy `maxiter`, whose default is `200·P`).
    pub max_iterations: usize,
    /// Stop when `‖∇f‖₂ < gradient_tolerance` (SciPy `gtol`; note the 2-norm and the
    /// strict inequality, which SciPy's test uses).
    pub gradient_tolerance: f64,
    /// `|f_k − f_{k−1}| ≤ value_tolerance · max(1, |f_k|)`, tested on accepted steps;
    /// 0 turns it off. SciPy has none.
    pub value_tolerance: f64,
}

impl Default for TrustNcg {
    fn default() -> Self {
        Self {
            initial_radius: 1.0,
            max_radius: 1000.0,
            eta: 0.15,
            max_iterations: 1000,
            gradient_tolerance: 1e-4,
            value_tolerance: 0.0,
        }
    }
}

fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// `m(p) − f = ∇fᵀp + ½ pᵀHp`, without `f`, as Steihaug compares boundary points.
fn model_change(gradient: &[f64], hessian: &[f64], p: &[f64]) -> f64 {
    let hp = symmetric_mul_vec(hessian, p, p.len());
    dot(gradient, p) + 0.5 * dot(p, &hp)
}

/// Both `t` with `‖z + t d‖₂ = Δ`, sorted, by SciPy's stable formula
/// (`get_boundaries_intersections`).
fn boundary_intersections(z: &[f64], d: &[f64], radius: f64) -> (f64, f64) {
    let a = dot(d, d);
    let b = 2.0 * dot(z, d);
    let c = dot(z, z) - radius * radius;
    let sqrt_discriminant = (b * b - 4.0 * a * c).sqrt();
    let aux = b + sqrt_discriminant.copysign(b);
    let ta = -aux / (2.0 * a);
    let tb = -2.0 * c / aux;
    if ta <= tb {
        (ta, tb)
    } else {
        (tb, ta)
    }
}

fn along(z: &[f64], t: f64, d: &[f64]) -> Vec<f64> {
    z.iter().zip(d).map(|(zi, di)| zi + t * di).collect()
}

/// `CGSteihaugSubproblem.solve`: the step and whether it lies on the boundary.
pub(super) fn steihaug(gradient: &[f64], hessian: &[f64], radius: f64) -> (Vec<f64>, bool) {
    let n = gradient.len();
    let jac_mag = norm2(gradient);
    let tolerance = 0.5f64.min(jac_mag.sqrt()) * jac_mag;
    if jac_mag < tolerance {
        return (vec![0.0; n], false);
    }
    let mut z = vec![0.0; n];
    let mut r = gradient.to_vec();
    let mut d: Vec<f64> = r.iter().map(|v| -v).collect();
    loop {
        let bd = symmetric_mul_vec(hessian, &d, n);
        let dbd = dot(&d, &bd);
        if dbd <= 0.0 {
            // Non-positive curvature: the boundary point with the lower model value.
            let (ta, tb) = boundary_intersections(&z, &d, radius);
            let pa = along(&z, ta, &d);
            let pb = along(&z, tb, &d);
            let p = if model_change(gradient, hessian, &pa) < model_change(gradient, hessian, &pb) {
                pa
            } else {
                pb
            };
            return (p, true);
        }
        let r_squared = dot(&r, &r);
        let alpha = r_squared / dbd;
        let z_next = along(&z, alpha, &d);
        if norm2(&z_next) >= radius {
            // The CG step leaves the region: stop on the boundary along `d` (t ≥ 0).
            let (_, tb) = boundary_intersections(&z, &d, radius);
            return (along(&z, tb, &d), true);
        }
        let r_next = along(&r, alpha, &bd);
        let r_next_squared = dot(&r_next, &r_next);
        if r_next_squared.sqrt() < tolerance {
            return (z_next, false);
        }
        let beta_next = r_next_squared / r_squared;
        d = r_next
            .iter()
            .zip(&d)
            .map(|(ri, di)| -ri + beta_next * di)
            .collect();
        z = z_next;
        r = r_next;
    }
}

impl TrustNcg {
    fn check_options<E>(&self) -> Result<(), Failure<E>> {
        if !(self.eta.is_finite() && (0.0..0.25).contains(&self.eta)) {
            return Err(invalid("eta must be in [0, 0.25)"));
        }
        if !(self.max_radius.is_finite() && self.max_radius > 0.0) {
            return Err(invalid("max_radius must be positive and finite"));
        }
        if !(self.initial_radius.is_finite() && self.initial_radius > 0.0) {
            return Err(invalid("initial_radius must be positive and finite"));
        }
        if self.initial_radius >= self.max_radius {
            return Err(invalid("initial_radius must be less than max_radius"));
        }
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)
    }
}

impl Optimizer for TrustNcg {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.check_options()?;
        check_start(start)?;

        let n = start.len();
        let mut ev = Evaluator::new(cost, n);
        let mut x = start.to_vec();
        let (mut value, mut gradient, mut hessian) =
            ev.call_second_order(&x, SecondOrder::Hessian)?;
        let mut radius = self.initial_radius;
        let mut history = vec![Step {
            iteration: 0,
            value,
            gradient_norm: Some(max_norm(&gradient)),
            shots: ev.shots,
        }];
        if norm2(&gradient) < self.gradient_tolerance {
            return Ok(finish(
                x,
                value,
                0,
                ev.count,
                StopReason::GradientTolerance,
                history,
                ev.shots,
            ));
        }
        let mut k = 0;
        loop {
            if k == self.max_iterations {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::MaxIterations,
                    history,
                    ev.shots,
                ));
            }
            let (p, hits_boundary) = steihaug(&gradient, &hessian, radius);
            let hp = symmetric_mul_vec(&hessian, &p, n);
            let predicted_value = value + dot(&gradient, &p) + 0.5 * dot(&p, &hp);
            let proposed: Vec<f64> = x.iter().zip(&p).map(|(xi, pi)| xi + pi).collect();
            let evaluation = ev.evaluate(&proposed, &Request::value())?;
            let actual_reduction = value - evaluation.value;
            let predicted_reduction = value - predicted_value;
            if predicted_reduction <= 0.0 {
                // SciPy's status 2: the model predicts no decrease.
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::MaxIterations,
                    history,
                    ev.shots,
                ));
            }
            let rho = actual_reduction / predicted_reduction;
            if rho < 0.25 {
                radius *= 0.25;
            } else if rho > 0.75 && hits_boundary {
                radius = (2.0 * radius).min(self.max_radius);
            }
            let accepted = rho > self.eta;
            let previous = value;
            if accepted {
                (value, gradient, hessian) =
                    ev.complete_second_order(&proposed, evaluation, SecondOrder::Hessian)?;
                x = proposed;
            }
            k += 1;
            history.push(Step {
                iteration: k,
                value,
                gradient_norm: Some(max_norm(&gradient)),
                shots: ev.shots,
            });
            if norm2(&gradient) < self.gradient_tolerance {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::GradientTolerance,
                    history,
                    ev.shots,
                ));
            }
            if accepted
                && self.value_tolerance > 0.0
                && (value - previous).abs() <= self.value_tolerance * value.abs().max(1.0)
            {
                return Ok(finish(
                    x,
                    value,
                    k,
                    ev.count,
                    StopReason::ValueTolerance,
                    history,
                    ev.shots,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steihaug_steps_stay_inside_the_radius() {
        // Positive definite, indefinite and negative definite Hessians, at several radii.
        let cases: [(&[f64], &[f64]); 3] = [
            (&[2.0, 1.0], &[2.0, 1.0, 1.0, 8.0]),
            (&[1.0, -0.02], &[2.0, 0.0, 0.0, -2.0]),
            (&[0.3, 0.4], &[-1.0, 0.0, 0.5, -3.0]),
        ];
        for (g, h) in cases {
            for radius in [1e-3, 0.1, 1.0, 10.0] {
                let (p, hits) = steihaug(g, h, radius);
                let length = norm2(&p);
                assert!(length <= radius * (1.0 + 1e-12), "{length} > {radius}");
                if hits {
                    assert!((length - radius).abs() <= 1e-12 * radius, "{length}");
                }
            }
        }
    }

    #[test]
    fn steihaug_reaches_the_newton_step_inside_a_large_region() {
        // H = [[2, 1], [1, 8]], g = (2, 1): the Newton step −H⁻¹g = (−1, 0).
        let (p, hits) = steihaug(&[2.0, 1.0], &[2.0, 1.0, 1.0, 8.0], 100.0);
        assert!(!hits);
        assert!((p[0] + 1.0).abs() < 1e-12 && p[1].abs() < 1e-12, "{p:?}");
    }

    #[test]
    fn a_step_leaving_the_region_stops_forward_along_the_direction() {
        // The first CG step −(g·g / gᵀHg)·g leaves a small region; the boundary point is
        // along −g, not behind the origin.
        let g = [1.0, 0.0];
        let (p, hits) = steihaug(&g, &[1.0, 0.0, 0.0, 1.0], 0.5);
        assert!(hits);
        assert_eq!(p, vec![-0.5, 0.0]);
    }
}
