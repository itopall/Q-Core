//! MINPACK-2's `dcsrch` line search (Moré and Thuente), a line-by-line port of SciPy
//! 1.15.3's `scipy/optimize/_dcsrch.py` (`DCSRCH.__call__`, `DCSRCH._iterate` and
//! `dcstep`), shared by Newton-CG and L-BFGS-B (`docs/newton-cg-lbfgsb.md` D3, D5).
//!
//! The port keeps SciPy's order of operations and the semantics of the Python and
//! NumPy built-ins it calls (`max`/`min` keep the first of equal or unordered
//! arguments, `np.clip` and `np.sign` propagate NaN), so the trial steps agree with
//! SciPy's on `fixtures/scipy/dcsrch.json` within `1e-12` relative. Sequential `f64`
//! arithmetic, no FMA, no randomness (D7).

/// The search's state on exit from [`Dcsrch::iterate`] or [`dcsrch`]: SciPy's `task`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DcsrchTask {
    /// `FG`: evaluate `φ` and `φ'` at the returned step and call `iterate` again.
    Evaluate,
    /// `CONVERGENCE`: the step satisfies the sufficient decrease and curvature
    /// conditions.
    Convergence,
    /// `WARNING: ROUNDING ERRORS PREVENT PROGRESS`.
    RoundingErrors,
    /// `WARNING: XTOL TEST SATISFIED`.
    XtolTest,
    /// `WARNING: STP = STPMAX`.
    AtStpmax,
    /// `WARNING: STP = STPMIN`.
    AtStpmin,
    /// `WARN`: the driver met a trial step that is not finite.
    NotFinite,
    /// `WARNING: dcsrch did not converge within max iterations`.
    MaxIterations,
    /// `ERROR: STP .LT. STPMIN`.
    StpBelowStpmin,
    /// `ERROR: STP .GT. STPMAX`.
    StpAboveStpmax,
    /// `ERROR: INITIAL G .GE. ZERO`.
    InitialSlopeNotNegative,
    /// `ERROR: FTOL .LT. ZERO`.
    FtolNegative,
    /// `ERROR: GTOL .LT. ZERO`.
    GtolNegative,
    /// `ERROR: XTOL .LT. ZERO`.
    XtolNegative,
    /// `ERROR: STPMIN .LT. ZERO`.
    StpminNegative,
    /// `ERROR: STPMAX .LT. STPMIN`.
    StpmaxBelowStpmin,
}

impl DcsrchTask {
    /// SciPy's `task` text for this state.
    pub fn message(self) -> &'static str {
        match self {
            Self::Evaluate => "FG",
            Self::Convergence => "CONVERGENCE",
            Self::RoundingErrors => "WARNING: ROUNDING ERRORS PREVENT PROGRESS",
            Self::XtolTest => "WARNING: XTOL TEST SATISFIED",
            Self::AtStpmax => "WARNING: STP = STPMAX",
            Self::AtStpmin => "WARNING: STP = STPMIN",
            Self::NotFinite => "WARN",
            Self::MaxIterations => "WARNING: dcsrch did not converge within max iterations",
            Self::StpBelowStpmin => "ERROR: STP .LT. STPMIN",
            Self::StpAboveStpmax => "ERROR: STP .GT. STPMAX",
            Self::InitialSlopeNotNegative => "ERROR: INITIAL G .GE. ZERO",
            Self::FtolNegative => "ERROR: FTOL .LT. ZERO",
            Self::GtolNegative => "ERROR: GTOL .LT. ZERO",
            Self::XtolNegative => "ERROR: XTOL .LT. ZERO",
            Self::StpminNegative => "ERROR: STPMIN .LT. ZERO",
            Self::StpmaxBelowStpmin => "ERROR: STPMAX .LT. STPMIN",
        }
    }

    /// A `WARNING` or `WARN` state: the search ended without an acceptable step.
    pub fn is_warning(self) -> bool {
        matches!(
            self,
            Self::RoundingErrors
                | Self::XtolTest
                | Self::AtStpmax
                | Self::AtStpmin
                | Self::NotFinite
                | Self::MaxIterations
        )
    }

    /// An `ERROR` state: the arguments of the first call were out of range.
    pub fn is_error(self) -> bool {
        matches!(
            self,
            Self::StpBelowStpmin
                | Self::StpAboveStpmax
                | Self::InitialSlopeNotNegative
                | Self::FtolNegative
                | Self::GtolNegative
                | Self::XtolNegative
                | Self::StpminNegative
                | Self::StpmaxBelowStpmin
        )
    }
}

/// The tolerances and step bounds of `DCSRCH(phi, derphi, ftol, gtol, xtol, stpmin,
/// stpmax)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcsrchOptions {
    /// Sufficient decrease: `φ(α) ≤ φ(0) + ftol·α·φ'(0)`.
    pub ftol: f64,
    /// Curvature: `|φ'(α)| ≤ gtol·|φ'(0)|`.
    pub gtol: f64,
    /// Relative width of the bracket below which the search gives up.
    pub xtol: f64,
    /// Lower bound of the step.
    pub stpmin: f64,
    /// Upper bound of the step.
    pub stpmax: f64,
}

/// The reverse-communication form of `dcsrch` (SciPy's `DCSRCH._iterate`), for a
/// caller that drives the evaluations itself, as L-BFGS-B's `lnsrlb` does.
///
/// The first call of [`Dcsrch::iterate`] takes the first trial step with `φ(0)` and
/// `φ'(0)` (SciPy's `task = 'START'`); each later call takes the step it last returned
/// with `φ` and `φ'` there.
#[derive(Clone, Debug)]
pub struct Dcsrch {
    options: DcsrchOptions,
    started: bool,
    brackt: bool,
    stage: u8,
    ginit: f64,
    gtest: f64,
    gx: f64,
    gy: f64,
    finit: f64,
    fx: f64,
    fy: f64,
    stx: f64,
    sty: f64,
    stmin: f64,
    stmax: f64,
    width: f64,
    width1: f64,
}

impl Dcsrch {
    /// A search that has not started.
    pub fn new(options: DcsrchOptions) -> Self {
        Self {
            options,
            started: false,
            brackt: false,
            stage: 0,
            ginit: 0.0,
            gtest: 0.0,
            gx: 0.0,
            gy: 0.0,
            finit: 0.0,
            fx: 0.0,
            fy: 0.0,
            stx: 0.0,
            sty: 0.0,
            stmin: 0.0,
            stmax: 0.0,
            width: 0.0,
            width1: 0.0,
        }
    }

    /// One call of `DCSRCH._iterate`: returns the next step and the task.
    ///
    /// On the first call, `f` and `g` are `φ(0)` and `φ'(0)`; an argument out of range
    /// returns an `ERROR` task (the last failing check wins, as in SciPy) and leaves the
    /// search unstarted.
    pub fn iterate(&mut self, stp: f64, f: f64, g: f64) -> (f64, DcsrchTask) {
        const P5: f64 = 0.5;
        const P66: f64 = 0.66;
        const XTRAPL: f64 = 1.1;
        const XTRAPU: f64 = 4.0;
        let o = self.options;

        if !self.started {
            let mut task = None;
            if stp < o.stpmin {
                task = Some(DcsrchTask::StpBelowStpmin);
            }
            if stp > o.stpmax {
                task = Some(DcsrchTask::StpAboveStpmax);
            }
            if g >= 0.0 {
                task = Some(DcsrchTask::InitialSlopeNotNegative);
            }
            if o.ftol < 0.0 {
                task = Some(DcsrchTask::FtolNegative);
            }
            if o.gtol < 0.0 {
                task = Some(DcsrchTask::GtolNegative);
            }
            if o.xtol < 0.0 {
                task = Some(DcsrchTask::XtolNegative);
            }
            if o.stpmin < 0.0 {
                task = Some(DcsrchTask::StpminNegative);
            }
            if o.stpmax < o.stpmin {
                task = Some(DcsrchTask::StpmaxBelowStpmin);
            }
            if let Some(task) = task {
                return (stp, task);
            }
            self.started = true;
            self.brackt = false;
            self.stage = 1;
            self.finit = f;
            self.ginit = g;
            self.gtest = o.ftol * self.ginit;
            self.width = o.stpmax - o.stpmin;
            self.width1 = self.width / P5;
            self.stx = 0.0;
            self.fx = self.finit;
            self.gx = self.ginit;
            self.sty = 0.0;
            self.fy = self.finit;
            self.gy = self.ginit;
            self.stmin = 0.0;
            self.stmax = stp + XTRAPU * stp;
            return (stp, DcsrchTask::Evaluate);
        }

        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }

        let mut task = None;
        if self.brackt && (stp <= self.stmin || stp >= self.stmax) {
            task = Some(DcsrchTask::RoundingErrors);
        }
        if self.brackt && self.stmax - self.stmin <= o.xtol * self.stmax {
            task = Some(DcsrchTask::XtolTest);
        }
        if stp == o.stpmax && f <= ftest && g <= self.gtest {
            task = Some(DcsrchTask::AtStpmax);
        }
        if stp == o.stpmin && (f > ftest || g >= self.gtest) {
            task = Some(DcsrchTask::AtStpmin);
        }
        if f <= ftest && g.abs() <= o.gtol * -self.ginit {
            task = Some(DcsrchTask::Convergence);
        }
        if let Some(task) = task {
            return (stp, task);
        }

        let mut stp = stp;
        if self.stage == 1 && f <= self.fx && f > ftest {
            // The modified function ψ(α) = φ(α) − φ(0) − ftol·α·φ'(0).
            let fm = f - stp * self.gtest;
            let mut fxm = self.fx - self.stx * self.gtest;
            let mut fym = self.fy - self.sty * self.gtest;
            let gm = g - self.gtest;
            let mut gxm = self.gx - self.gtest;
            let mut gym = self.gy - self.gtest;
            dcstep(
                &mut self.stx,
                &mut fxm,
                &mut gxm,
                &mut self.sty,
                &mut fym,
                &mut gym,
                &mut stp,
                fm,
                gm,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
            self.fx = fxm + self.stx * self.gtest;
            self.fy = fym + self.sty * self.gtest;
            self.gx = gxm + self.gtest;
            self.gy = gym + self.gtest;
        } else {
            dcstep(
                &mut self.stx,
                &mut self.fx,
                &mut self.gx,
                &mut self.sty,
                &mut self.fy,
                &mut self.gy,
                &mut stp,
                f,
                g,
                &mut self.brackt,
                self.stmin,
                self.stmax,
            );
        }

        if self.brackt {
            if (self.sty - self.stx).abs() >= P66 * self.width1 {
                stp = self.stx + P5 * (self.sty - self.stx);
            }
            self.width1 = self.width;
            self.width = (self.sty - self.stx).abs();
        }

        if self.brackt {
            self.stmin = py_min(self.stx, self.sty);
            self.stmax = py_max(self.stx, self.sty);
        } else {
            self.stmin = stp + XTRAPL * (stp - self.stx);
            self.stmax = stp + XTRAPU * (stp - self.stx);
        }

        stp = np_clip(stp, o.stpmin, o.stpmax);

        if (self.brackt && (stp <= self.stmin || stp >= self.stmax))
            || (self.brackt && self.stmax - self.stmin <= o.xtol * self.stmax)
        {
            stp = self.stx;
        }
        (stp, DcsrchTask::Evaluate)
    }
}

/// The outcome of [`dcsrch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DcsrchResult {
    /// The accepted step, or `None` when the search ended on a warning or an error.
    pub step: Option<f64>,
    /// `φ` at the last evaluated step (`φ(0)` when nothing was evaluated).
    pub value: f64,
    /// `φ'` at the last evaluated step (`φ'(0)` when nothing was evaluated).
    pub slope: f64,
    /// The task the search ended on.
    pub task: DcsrchTask,
}

/// SciPy's `DCSRCH(...)(alpha1, phi0, derphi0, maxiter)`: drives [`Dcsrch`] from the
/// first trial step `alpha1` for at most `max_iterations` calls of `iterate`.
///
/// `phi(α)` returns `(φ(α), φ'(α))` from one evaluation; SciPy calls `φ'` only right
/// after `φ` at the same step, so the trial steps equal SciPy's. On success the
/// accepted step is the last one passed to `phi`. Public for the SciPy fixture tests;
/// not part of the stable API.
pub fn dcsrch<F>(
    phi: &mut dyn FnMut(f64) -> Result<(f64, f64), F>,
    alpha1: f64,
    phi0: f64,
    derphi0: f64,
    options: &DcsrchOptions,
    max_iterations: usize,
) -> Result<DcsrchResult, F> {
    let mut search = Dcsrch::new(*options);
    let mut alpha1 = alpha1;
    let mut phi1 = phi0;
    let mut derphi1 = derphi0;
    let mut step = None;
    let mut task = DcsrchTask::MaxIterations;
    for _ in 0..max_iterations {
        let (stp, next) = search.iterate(alpha1, phi1, derphi1);
        task = next;
        if !stp.is_finite() {
            task = DcsrchTask::NotFinite;
            step = None;
            break;
        }
        if task == DcsrchTask::Evaluate {
            alpha1 = stp;
            (phi1, derphi1) = phi(stp)?;
        } else {
            step = Some(stp);
            break;
        }
    }
    if task == DcsrchTask::Evaluate {
        // The `for ... else` branch: every call asked for another evaluation.
        task = DcsrchTask::MaxIterations;
        step = None;
    }
    if task.is_error() || task.is_warning() {
        step = None;
    }
    Ok(DcsrchResult {
        step,
        value: phi1,
        slope: derphi1,
        task,
    })
}

/// Python's built-in `max(a, b)`: `b` only when `b > a`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's built-in `min(a, b)`: `b` only when `b < a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `np.maximum`: NaN when either argument is NaN.
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `np.minimum`: NaN when either argument is NaN.
fn np_minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// `np.clip(x, lo, hi)` = `np.minimum(np.maximum(x, lo), hi)`, also when `lo > hi`.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    np_minimum(np_maximum(x, lo), hi)
}

/// `np.sign`: −1, 0 or 1, NaN for NaN.
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// MINPACK-2's `dcstep`: a safeguarded trial step and the updated interval
/// `[stx, sty]`, as SciPy's `dcstep`.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) {
    let sgnd = np_sign(dp) * np_sign(*dx);
    let stpf;

    if fp > *fx {
        // Case 1: a higher value. The minimum is bracketed.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = py_max(py_max(theta.abs(), dx.abs()), dp.abs());
        let (ts, xs, ps) = (theta / s, *dx / s, dp / s);
        let mut gamma = s * (ts * ts - xs * ps).sqrt();
        if *stp < *stx {
            gamma *= -1.0;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        if (stpc - *stx).abs() <= (stpq - *stx).abs() {
            stpf = stpc;
        } else {
            stpf = stpc + (stpq - stpc) / 2.0;
        }
        *brackt = true;
    } else if sgnd < 0.0 {
        // Case 2: a lower value and derivatives of opposite sign. Bracketed.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = py_max(py_max(theta.abs(), dx.abs()), dp.abs());
        let (ts, xs, ps) = (theta / s, *dx / s, dp / s);
        let mut gamma = s * (ts * ts - xs * ps).sqrt();
        if *stp > *stx {
            gamma *= -1.0;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpf = stpc;
        } else {
            stpf = stpq;
        }
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        // Case 3: a lower value, derivatives of the same sign, and the derivative's
        // magnitude decreases.
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = py_max(py_max(theta.abs(), dx.abs()), dp.abs());
        let (ts, xs, ps) = (theta / s, *dx / s, dp / s);
        let radicand = ts * ts - xs * ps;
        // Python's `max(0, radicand)`: 0 unless `radicand > 0` (also for NaN).
        let mut gamma = s * (if radicand > 0.0 { radicand } else { 0.0 }).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if *brackt {
            let mut f = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            if *stp > *stx {
                f = py_min(*stp + 0.66 * (*sty - *stp), f);
            } else {
                f = py_max(*stp + 0.66 * (*sty - *stp), f);
            }
            stpf = f;
        } else {
            let f = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = np_clip(f, stpmin, stpmax);
        }
    } else {
        // Case 4: a lower value, derivatives of the same sign, and the derivative's
        // magnitude does not decrease.
        if *brackt {
            let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
            let s = py_max(py_max(theta.abs(), dy.abs()), dp.abs());
            let (ts, ys, ps) = (theta / s, *dy / s, dp / s);
            let mut gamma = s * (ts * ts - ys * ps).sqrt();
            if *stp > *sty {
                gamma = -gamma;
            }
            let p = (gamma - dp) + theta;
            let q = ((gamma - dp) + gamma) + *dy;
            let r = p / q;
            stpf = *stp + r * (*sty - *stp);
        } else if *stp > *stx {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }

    // Update the interval that contains a minimiser.
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    const OPTIONS: DcsrchOptions = DcsrchOptions {
        ftol: 1e-4,
        gtol: 0.9,
        xtol: 1e-14,
        stpmin: 1e-8,
        stpmax: 50.0,
    };

    #[test]
    fn python_and_numpy_builtins() {
        assert_eq!(py_max(1.0, f64::NAN), 1.0);
        assert!(py_max(f64::NAN, 1.0).is_nan());
        assert_eq!(py_min(1.0, f64::NAN), 1.0);
        assert!(np_clip(f64::NAN, 0.0, 1.0).is_nan());
        // `lo > hi`: NumPy gives `hi`.
        assert_eq!(np_clip(0.5, 2.0, 1.0), 1.0);
        assert_eq!(np_clip(-1.0, 0.0, 1.0), 0.0);
        assert_eq!(np_clip(3.0, 0.0, 1.0), 1.0);
        assert!(np_sign(f64::NAN).is_nan());
        assert_eq!(np_sign(-0.0), 0.0);
    }

    #[test]
    fn errors_keep_the_last_failing_check() {
        let mut search = Dcsrch::new(DcsrchOptions {
            ftol: -1.0,
            stpmax: 1e-9,
            ..OPTIONS
        });
        // stp > stpmax, g ≥ 0, ftol < 0 and stpmax < stpmin all fail; SciPy reports the
        // last.
        let (stp, task) = search.iterate(1.0, 0.0, 1.0);
        assert_eq!((stp, task), (1.0, DcsrchTask::StpmaxBelowStpmin));
        assert!(task.is_error() && !task.is_warning());
    }

    #[test]
    fn an_error_evaluates_nothing() {
        let mut calls = 0;
        let mut phi = |_: f64| -> Result<(f64, f64), Infallible> {
            calls += 1;
            Ok((0.0, 0.0))
        };
        let result = dcsrch(&mut phi, 1.0, 0.0, 1.0, &OPTIONS, 100).unwrap();
        assert_eq!(calls, 0);
        assert_eq!(result.task, DcsrchTask::InitialSlopeNotNegative);
        assert_eq!(result.step, None);
        assert_eq!((result.value, result.slope), (0.0, 1.0));
    }

    // The expected outcomes of the next three tests were taken from SciPy 1.15.3's
    // `DCSRCH` on the same inputs.

    #[test]
    fn a_nan_trial_step_ends_the_search() {
        // An infinite value at the first trial makes dcstep's next step NaN: SciPy's
        // `task = b"WARN"`, `stp = None`, after one evaluation.
        let mut calls = 0;
        let mut phi = |_: f64| -> Result<(f64, f64), Infallible> {
            calls += 1;
            Ok((f64::INFINITY, 1.0))
        };
        let result = dcsrch(&mut phi, 1.0, 1.0, -1.0, &OPTIONS, 100).unwrap();
        assert_eq!(calls, 1);
        assert_eq!(result.task, DcsrchTask::NotFinite);
        assert_eq!(result.step, None);
        assert_eq!(result.value, f64::INFINITY);
    }

    #[test]
    fn a_nan_slope_runs_to_the_iteration_limit() {
        // NaN slopes never satisfy a test; the steps go 1, 5, 21, then stay at stpmax
        // (NaN fails the `g <= gtest` part of the stpmax warning) for all 100 calls.
        let mut steps = Vec::new();
        let mut phi = |a: f64| -> Result<(f64, f64), Infallible> {
            steps.push(a);
            Ok((0.5, f64::NAN))
        };
        let result = dcsrch(&mut phi, 1.0, 1.0, -1.0, &OPTIONS, 100).unwrap();
        assert_eq!(result.task, DcsrchTask::MaxIterations);
        assert_eq!(result.step, None);
        assert_eq!(steps.len(), 100);
        assert_eq!(steps[..4], [1.0, 5.0, 21.0, 50.0]);
        assert!(steps[3..].iter().all(|&a| a == 50.0));
    }

    #[test]
    fn running_out_of_iterations_fails() {
        // Two calls of `iterate` evaluate twice (START asks for α = 1, the second call
        // for α = 5) and then stop without converging.
        let mut steps = Vec::new();
        let mut phi = |a: f64| -> Result<(f64, f64), Infallible> {
            steps.push(a);
            Ok(((a - 10.0) * (a - 10.0), 2.0 * (a - 10.0)))
        };
        let options = DcsrchOptions {
            gtol: 0.1,
            ..OPTIONS
        };
        let result = dcsrch(&mut phi, 1.0, 100.0, -20.0, &options, 2).unwrap();
        assert_eq!(steps, [1.0, 5.0]);
        assert_eq!(result.task, DcsrchTask::MaxIterations);
        assert_eq!(result.step, None);
        assert_eq!(result.value, 25.0);
    }

    #[test]
    fn the_cost_error_passes_through() {
        let mut phi = |_: f64| -> Result<(f64, f64), &'static str> { Err("boom") };
        assert_eq!(dcsrch(&mut phi, 1.0, 1.0, -1.0, &OPTIONS, 100), Err("boom"));
    }
}
