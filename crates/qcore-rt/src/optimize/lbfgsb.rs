//! L-BFGS-B (`docs/newton-cg-lbfgsb.md` D5): Byrd, Lu, Nocedal and Zhu's algorithm in
//! version 3.0 (with Morales and Nocedal's 2011 correction of the subspace step), ported
//! routine by routine from the C translation SciPy 1.15.3 compiles
//! (`scipy/optimize/__lbfgsb.c`: `mainlb`, `active`, `projgr`, `cauchy`, `hpsolb`,
//! `freev`, `formk`, `cmprlb`, `subsm`, `lnsrlb`, `matupd`, `formt`, `bmv`), driven as
//! SciPy's `_minimize_lbfgsb` drives `setulb`.
//!
//! The matrices keep the reference's column-major layout and index arithmetic
//! (`ws[i + n·j]`, `sy[i + m·j]`, `wn[i + 2m·j]`), so each routine can be read side by
//! side with the C. BLAS and LAPACK calls become sequential loops in the reference
//! BLAS/LAPACK order; SciPy's BLAS may sum in another order, which is why the fixtures
//! compare within `1e-10` (owner decision 3). Sequential `f64` arithmetic, no FMA, no
//! randomness (D7).

use super::{
    check_bounds, check_start, dcsrch::Dcsrch, finish, invalid, max_norm, non_negative, Bounds,
    DcsrchOptions, DcsrchTask, Evaluator, Failure, OptimizeError, OptimizeResult, Optimizer,
    RequestedCost, Step, StopReason,
};

/// L-BFGS-B (`docs/newton-cg-lbfgsb.md` D5), as SciPy's `minimize(method="L-BFGS-B")`:
/// limited-memory BFGS with box bounds. Each iteration finds the generalised Cauchy
/// point along the projected steepest-descent path, minimises the limited-memory
/// quadratic model over the variables still free there (with the 2011 projection of
/// the subspace step), and searches along the resulting direction with MINPACK-2's
/// `dcsrch`, never leaving the box.
///
/// The cost must return a gradient at every point ([`OptimizeError::GradientRequired`]
/// otherwise). Stops, in the reference's order at each new iterate: the iteration and
/// evaluation limits ([`StopReason::MaxIterations`], [`StopReason::MaxEvaluations`]),
/// then the projected gradient's `‖·‖∞ ≤ gradient_tolerance`
/// ([`StopReason::GradientTolerance`]) and SciPy's relative reduction
/// `(f_k − f_{k+1}) / max(|f_k|, |f_{k+1}|, 1) ≤ value_tolerance`
/// ([`StopReason::ValueTolerance`], on by default as in SciPy). A line search that fails
/// with an empty memory ends the run with [`StopReason::MaxIterations`] and
/// `converged = false`; with a non-empty memory the memory is dropped and the iteration
/// restarts from steepest descent, as in the reference.
///
/// `LbfgsB` with `bounds = None` is still L-BFGS-B, not [`super::Lbfgs`]: its line
/// search, scaling and stop tests differ. A start outside the box is
/// [`OptimizeError::InvalidOptions`] (SciPy would clip it).
#[derive(Clone, Debug)]
pub struct LbfgsB {
    /// Correction pairs kept (SciPy `maxcor`).
    pub memory: usize,
    /// Iterations (SciPy `maxiter`), tested at each new iterate.
    pub max_iterations: usize,
    /// Cost evaluations (SciPy `maxfun`): the run stops at the first new iterate after
    /// the evaluations exceed it, as SciPy's wrapper tests `nfev > maxfun`.
    pub max_evaluations: usize,
    /// The projected gradient's `‖·‖∞` test (SciPy `gtol`, `pgtol`).
    pub gradient_tolerance: f64,
    /// SciPy's relative reduction test (`ftol = factr·ε`); 0 turns it off.
    pub value_tolerance: f64,
    /// Trial steps per line search (SciPy `maxls`).
    pub max_line_search_steps: usize,
    /// The box; `None` leaves every side open.
    pub bounds: Option<Bounds>,
}

impl Default for LbfgsB {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iterations: 15000,
            max_evaluations: 15000,
            gradient_tolerance: 1e-5,
            value_tolerance: 2.220446049250313e-9,
            max_line_search_steps: 20,
            bounds: None,
        }
    }
}

const EPSMACH: f64 = f64::EPSILON;

// --- BLAS and LAPACK in reference order -----------------------------------------

fn ddot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

fn dnrm2(v: &[f64]) -> f64 {
    ddot(v, v).sqrt()
}

/// `y += a·x`.
fn daxpy(a: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `dpotrf('U')` (`dpotf2` order) on the `n × n` block at `off` with leading dimension
/// `lda`: `A = UᵀU`, `U` overwriting the upper triangle. `false` when a pivot is not
/// positive (LAPACK's `info > 0`).
fn dpotrf_upper(a: &mut [f64], off: usize, lda: usize, n: usize) -> bool {
    let at = |i: usize, j: usize| off + i + lda * j;
    for j in 0..n {
        let mut ajj = a[at(j, j)];
        for k in 0..j {
            ajj -= a[at(k, j)] * a[at(k, j)];
        }
        if ajj.is_nan() || ajj <= 0.0 {
            a[at(j, j)] = ajj;
            return false;
        }
        let ajj = ajj.sqrt();
        a[at(j, j)] = ajj;
        let scale = 1.0 / ajj;
        for i in j + 1..n {
            let mut s = a[at(j, i)];
            for k in 0..j {
                s -= a[at(k, i)] * a[at(k, j)];
            }
            a[at(j, i)] = s * scale;
        }
    }
    true
}

/// `dtrtrs('U', trans, 'N')` for one right-hand side `b` (length `n`) with the upper
/// triangular `n × n` block of `a` at `off`, leading dimension `lda`: `U x = b`, or
/// `Uᵀ x = b` when `transpose`. `false` on an exactly zero diagonal entry.
fn dtrtrs_upper(
    a: &[f64],
    off: usize,
    lda: usize,
    n: usize,
    transpose: bool,
    b: &mut [f64],
) -> bool {
    let at = |i: usize, j: usize| off + i + lda * j;
    if (0..n).any(|i| a[at(i, i)] == 0.0) {
        return false;
    }
    if transpose {
        for i in 0..n {
            let mut temp = b[i];
            for k in 0..i {
                temp -= a[at(k, i)] * b[k];
            }
            b[i] = temp / a[at(i, i)];
        }
    } else {
        for j in (0..n).rev() {
            if b[j] != 0.0 {
                b[j] /= a[at(j, j)];
                let bj = b[j];
                for i in 0..j {
                    b[i] -= bj * a[at(i, j)];
                }
            }
        }
    }
    true
}

// --- The reference's routines ----------------------------------------------------

/// The problem: `nbd[i]` is 0 (free), 1 (lower), 2 (both) or 3 (upper), as SciPy's
/// wrapper sets it, with 0 in `l`/`u` where a side is open.
struct Problem {
    n: usize,
    m: usize,
    l: Vec<f64>,
    u: Vec<f64>,
    nbd: Vec<u8>,
}

/// `active`: `iwhere`, `cnstnd` and `boxed` for a start inside the box.
fn active(p: &Problem, iwhere: &mut [i32]) -> (bool, bool) {
    let mut cnstnd = false;
    let mut boxed = true;
    for i in 0..p.n {
        if p.nbd[i] != 2 {
            boxed = false;
        }
        if p.nbd[i] == 0 {
            iwhere[i] = -1;
        } else {
            cnstnd = true;
            iwhere[i] = if p.nbd[i] == 2 && p.u[i] - p.l[i] <= 0.0 {
                3
            } else {
                0
            };
        }
    }
    (cnstnd, boxed)
}

/// `projgr`: the projected gradient's `‖·‖∞`.
fn projgr(p: &Problem, x: &[f64], g: &[f64]) -> f64 {
    let mut sbgnrm: f64 = 0.0;
    for i in 0..p.n {
        let mut gi = g[i];
        if gi.is_nan() {
            return gi;
        }
        if p.nbd[i] != 0 {
            if gi < 0.0 {
                if p.nbd[i] >= 2 {
                    gi = (x[i] - p.u[i]).max(gi);
                }
            } else if p.nbd[i] <= 2 {
                gi = (x[i] - p.l[i]).min(gi);
            }
        }
        sbgnrm = sbgnrm.max(gi.abs());
    }
    sbgnrm
}

/// The limited-memory matrices and their factors.
struct Memory {
    ws: Vec<f64>,
    wy: Vec<f64>,
    sy: Vec<f64>,
    ss: Vec<f64>,
    wt: Vec<f64>,
    wn: Vec<f64>,
    snd: Vec<f64>,
    theta: f64,
    col: usize,
    head: usize,
    itail: usize,
    iupdat: usize,
    updatd: bool,
}

impl Memory {
    fn new(n: usize, m: usize) -> Self {
        Self {
            ws: vec![0.0; m * n],
            wy: vec![0.0; m * n],
            sy: vec![0.0; m * m],
            ss: vec![0.0; m * m],
            wt: vec![0.0; m * m],
            wn: vec![0.0; 4 * m * m],
            snd: vec![0.0; 4 * m * m],
            theta: 1.0,
            col: 0,
            head: 0,
            itail: 0,
            iupdat: 0,
            updatd: false,
        }
    }

    /// The reference's reset after a failed factorisation or line search: drop every
    /// pair and restart from steepest descent.
    fn reset(&mut self) {
        self.col = 0;
        self.head = 0;
        self.theta = 1.0;
        self.iupdat = 0;
        self.updatd = false;
    }
}

/// `bmv`: `p = M v` for the `2col` vector `v`, with the middle matrix `M` of the compact
/// representation. `false` when a triangular solve fails.
fn bmv(m: usize, sy: &[f64], wt: &[f64], col: usize, v: &[f64], p: &mut [f64]) -> bool {
    if col == 0 {
        return true;
    }
    p[col] = v[col];
    for i in 1..col {
        let i2 = col + i;
        let mut ssum = 0.0;
        for k in 0..i {
            ssum += sy[i + m * k] * v[k] / sy[k + m * k];
        }
        p[i2] = v[i2] + ssum;
    }
    if !dtrtrs_upper(wt, 0, m, col, true, &mut p[col..2 * col]) {
        return false;
    }
    for i in 0..col {
        p[i] = v[i] / sy[i + m * i].sqrt();
    }
    if !dtrtrs_upper(wt, 0, m, col, false, &mut p[col..2 * col]) {
        return false;
    }
    for i in 0..col {
        p[i] = -p[i] / sy[i + m * i].sqrt();
    }
    for i in 0..col {
        let mut ssum = 0.0;
        for k in i + 1..col {
            ssum += sy[k + m * i] * p[col + k] / sy[i + m * i];
        }
        p[i] += ssum;
    }
    true
}

/// `hpsolb`: with `iheap = 0` first arrange `t[0..=n]` as a heap; then move the least
/// element to `t[n]` and restore the heap on `t[0..n]`. One-based indices as in the
/// reference, so ties fall the same way.
fn hpsolb(n: usize, t: &mut [f64], iorder: &mut [usize], iheap: usize) {
    if iheap == 0 {
        for k in 2..=n + 1 {
            let ddum = t[k - 1];
            let indxin = iorder[k - 1];
            let mut i = k;
            while i > 1 {
                let j = i / 2;
                if ddum < t[j - 1] {
                    t[i - 1] = t[j - 1];
                    iorder[i - 1] = iorder[j - 1];
                    i = j;
                } else {
                    break;
                }
            }
            t[i - 1] = ddum;
            iorder[i - 1] = indxin;
        }
    }
    if n > 0 {
        let mut i = 1;
        let out = t[0];
        let indxout = iorder[0];
        let ddum = t[n];
        let indxin = iorder[n];
        loop {
            let mut j = i + i;
            if j <= n {
                if t[j] < t[j - 1] {
                    j += 1;
                }
                if t[j - 1] < ddum {
                    t[i - 1] = t[j - 1];
                    iorder[i - 1] = iorder[j - 1];
                    i = j;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        t[i - 1] = ddum;
        iorder[i - 1] = indxin;
        t[n] = out;
        iorder[n] = indxout;
    }
}

/// Work vectors of `mainlb`.
struct Work {
    z: Vec<f64>,
    r: Vec<f64>,
    d: Vec<f64>,
    t: Vec<f64>,
    xp: Vec<f64>,
    /// `p`, `c`, `wbp` and `v` of `cauchy` (each `2m`), reused by `cmprlb` and `subsm`.
    wa: Vec<f64>,
    index: Vec<usize>,
    iwhere: Vec<i32>,
    indx2: Vec<usize>,
}

/// `cauchy`: the generalised Cauchy point into `w.z` and `c = Wᵀ(xcp − x)` into
/// `w.wa[2m..4m]`. `false` when `bmv` fails.
fn cauchy(
    p: &Problem,
    x: &[f64],
    g: &[f64],
    mem: &Memory,
    w: &mut Work,
    nseg: &mut usize,
    sbgnrm: f64,
) -> bool {
    let (n, m) = (p.n, p.m);
    let (col, head, theta) = (mem.col, mem.head, mem.theta);
    let (l, u, nbd) = (&p.l, &p.u, &p.nbd);
    let xcp = &mut w.z;
    let d = &mut w.d;
    let t = &mut w.t;
    let iorder = &mut w.indx2;
    let iwhere = &mut w.iwhere;
    let (pv, rest) = w.wa.split_at_mut(2 * m);
    let (c, rest) = rest.split_at_mut(2 * m);
    let (wbp, v) = rest.split_at_mut(2 * m);

    if sbgnrm <= 0.0 {
        xcp.copy_from_slice(x);
        return true;
    }
    let mut bnded = true;
    let mut nfree = n as isize;
    let mut nbreak: isize = -1;
    let mut ibkmin: usize = 0;
    let mut bkmin = 0.0;
    let col2 = 2 * col;
    let mut f1 = 0.0;
    let mut tl = 0.0;
    let mut tu = 0.0;
    for pj in pv.iter_mut().take(col2) {
        *pj = 0.0;
    }
    for i in 0..n {
        let neggi = -g[i];
        if iwhere[i] != 3 && iwhere[i] != -1 {
            if nbd[i] <= 2 {
                tl = x[i] - l[i];
            }
            if nbd[i] >= 2 {
                tu = u[i] - x[i];
            }
            let xlower = nbd[i] <= 2 && tl <= 0.0;
            let xupper = nbd[i] >= 2 && tu <= 0.0;
            iwhere[i] = 0;
            if xlower {
                if neggi <= 0.0 {
                    iwhere[i] = 1;
                }
            } else if xupper {
                if neggi >= 0.0 {
                    iwhere[i] = 2;
                }
            } else if neggi.abs() <= 0.0 {
                iwhere[i] = -3;
            }
        }
        let mut pointr = head;
        if iwhere[i] != 0 && iwhere[i] != -1 {
            d[i] = 0.0;
        } else {
            d[i] = neggi;
            f1 -= neggi * neggi;
            for j in 0..col {
                pv[j] += mem.wy[i + n * pointr] * neggi;
                pv[col + j] += mem.ws[i + n * pointr] * neggi;
                pointr = (pointr + 1) % m;
            }
            if nbd[i] <= 2 && nbd[i] != 0 && neggi < 0.0 {
                nbreak += 1;
                let nb = nbreak as usize;
                iorder[nb] = i;
                t[nb] = tl / (-neggi);
                if nbreak == 0 || t[nb] < bkmin {
                    bkmin = t[nb];
                    ibkmin = nb;
                }
            } else if nbd[i] >= 2 && neggi > 0.0 {
                nbreak += 1;
                let nb = nbreak as usize;
                iorder[nb] = i;
                t[nb] = tu / neggi;
                if nbreak == 0 || t[nb] < bkmin {
                    bkmin = t[nb];
                    ibkmin = nb;
                }
            } else {
                nfree -= 1;
                iorder[nfree as usize] = i;
                if neggi.abs() > 0.0 {
                    bnded = false;
                }
            }
        }
    }
    if theta != 1.0 {
        for pj in pv[col..col2].iter_mut() {
            *pj *= theta;
        }
    }
    xcp.copy_from_slice(x);
    if nbreak == -1 && nfree == n as isize {
        return true;
    }
    for cj in c.iter_mut().take(col2) {
        *cj = 0.0;
    }
    let mut f2 = -theta * f1;
    let f2_org = f2;
    if col > 0 {
        if !bmv(m, &mem.sy, &mem.wt, col, pv, v) {
            return false;
        }
        f2 -= ddot(&v[..col2], &pv[..col2]);
    }
    let mut dtm = -f1 / f2;
    let mut tsum = 0.0;
    let mut reached_last = false;
    if nbreak != -1 {
        let mut nleft = nbreak;
        let mut iter = 0usize;
        let mut tj = 0.0;
        loop {
            let tj0 = tj;
            let ibp;
            if iter == 0 {
                tj = bkmin;
                ibp = iorder[ibkmin];
            } else {
                if iter == 1 && ibkmin != nbreak as usize {
                    t[ibkmin] = t[nbreak as usize];
                    iorder[ibkmin] = iorder[nbreak as usize];
                }
                hpsolb(nleft as usize, t, iorder, iter - 1);
                tj = t[nleft as usize];
                ibp = iorder[nleft as usize];
            }
            let dt = tj - tj0;
            if dtm < dt {
                break;
            }
            tsum += dt;
            nleft -= 1;
            iter += 1;
            let mut dibp = d[ibp];
            d[ibp] = 0.0;
            let zibp;
            if dibp > 0.0 {
                zibp = u[ibp] - x[ibp];
                xcp[ibp] = u[ibp];
                iwhere[ibp] = 2;
            } else {
                zibp = l[ibp] - x[ibp];
                xcp[ibp] = l[ibp];
                iwhere[ibp] = 1;
            }
            // The shipped C keeps Fortran's `nbreak == n` with a zero-based `nbreak`, so
            // this exit never runs there; kept as written.
            if nleft == -1 && nbreak == n as isize {
                dtm = dt;
                reached_last = true;
                break;
            }
            *nseg += 1;
            let dibp2 = dibp * dibp;
            f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp;
            f2 -= theta * dibp2;
            if col > 0 {
                daxpy(dt, &pv[..col2], &mut c[..col2]);
                let mut pointr = head;
                for j in 0..col {
                    wbp[j] = mem.wy[ibp + n * pointr];
                    wbp[col + j] = theta * mem.ws[ibp + n * pointr];
                    pointr = (pointr + 1) % m;
                }
                if !bmv(m, &mem.sy, &mem.wt, col, wbp, v) {
                    return false;
                }
                let wmc = ddot(&c[..col2], &v[..col2]);
                let wmp = ddot(&pv[..col2], &v[..col2]);
                let wmw = ddot(&wbp[..col2], &v[..col2]);
                dibp = -dibp;
                daxpy(dibp, &wbp[..col2], &mut pv[..col2]);
                dibp = -dibp;
                f1 += dibp * wmc;
                f2 = f2 + dibp * 2.0 * wmp - dibp2 * wmw;
            }
            f2 = (EPSMACH * f2_org).max(f2);
            if nleft >= 0 {
                dtm = -f1 / f2;
            } else if bnded {
                dtm = 0.0;
                break;
            } else {
                dtm = -f1 / f2;
                break;
            }
        }
    }
    if !reached_last {
        // LINE888
        if dtm <= 0.0 {
            dtm = 0.0;
        }
        tsum += dtm;
        daxpy(tsum, d, xcp);
    }
    // LINE999
    if col > 0 {
        daxpy(dtm, &pv[..col2], &mut c[..col2]);
    }
    true
}

/// The free-set bookkeeping `freev` leaves for `formk`.
struct FreeSet {
    nfree: usize,
    nenter: usize,
    ileave: usize,
}

/// `freev`: the free variables at the Cauchy point into `index`, the variables entering
/// and leaving the free set into `indx2`; returns `wrk`.
fn freev(
    n: usize,
    fs: &mut FreeSet,
    w: &mut Work,
    updatd: bool,
    cnstnd: bool,
    iter: usize,
) -> bool {
    fs.nenter = 0;
    fs.ileave = n;
    if iter > 0 && cnstnd {
        for i in 0..fs.nfree {
            let k = w.index[i];
            if w.iwhere[k] > 0 {
                fs.ileave -= 1;
                w.indx2[fs.ileave] = k;
            }
        }
        for i in fs.nfree..n {
            let k = w.index[i];
            if w.iwhere[k] <= 0 {
                w.indx2[fs.nenter] = k;
                fs.nenter += 1;
            }
        }
    }
    let wrk = fs.ileave < n || fs.nenter > 0 || updatd;
    fs.nfree = 0;
    let mut iact = n;
    for i in 0..n {
        if w.iwhere[i] <= 0 {
            w.index[fs.nfree] = i;
            fs.nfree += 1;
        } else {
            iact -= 1;
            w.index[iact] = i;
        }
    }
    wrk
}

/// `formk`: the `2col × 2col` matrix `K` of the subspace problem, factorised into `wn`,
/// with `snd` (the reference's `wn1`) updated incrementally. `false` on a failed
/// factorisation.
fn formk(n: usize, fs: &FreeSet, w: &Work, mem: &mut Memory, m: usize) -> bool {
    let nsub = fs.nfree;
    let ind = &w.index;
    let indx2 = &w.indx2;
    let (col, head, theta) = (mem.col, mem.head, mem.theta);
    let m2 = 2 * m;
    let ws = &mem.ws;
    let wy = &mem.wy;
    let wn1 = &mut mem.snd;
    let upcl = if mem.updatd {
        if mem.iupdat > m {
            for jy in 0..m - 1 {
                let js = m + jy;
                let len = m - (jy + 1);
                let src = (jy + 1) + m2 * (jy + 1);
                wn1.copy_within(src..src + len, jy + m2 * jy);
                let src = (js + 1) + m2 * (js + 1);
                wn1.copy_within(src..src + len, js + m2 * js);
                let src = (m + 1) + m2 * (jy + 1);
                wn1.copy_within(src..src + (m - 1), m + m2 * jy);
            }
        }
        let iy = col - 1;
        let is = m + col - 1;
        let mut ipntr = head + col - 1;
        if ipntr >= m {
            ipntr -= m;
        }
        let mut jpntr = head;
        for jy in 0..col {
            let js = m + jy;
            let mut temp1 = 0.0;
            let mut temp2 = 0.0;
            let mut temp3 = 0.0;
            for &k1 in &ind[0..nsub] {
                temp1 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
            }
            for &k1 in &ind[nsub..n] {
                temp2 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
                temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
            }
            wn1[iy + m2 * jy] = temp1;
            wn1[is + m2 * js] = temp2;
            wn1[is + m2 * jy] = temp3;
            jpntr = (jpntr + 1) % m;
        }
        let jy = col - 1;
        let mut jpntr = head + col - 1;
        if jpntr >= m {
            jpntr -= m;
        }
        let mut ipntr = head;
        for i in 0..col {
            let is = m + i;
            let mut temp3 = 0.0;
            for &k1 in &ind[0..nsub] {
                temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
            }
            ipntr = (ipntr + 1) % m;
            wn1[is + m2 * jy] = temp3;
        }
        col - 1
    } else {
        col
    };
    let entering = &indx2[0..fs.nenter];
    let leaving = &indx2[fs.ileave..n];
    let mut ipntr = head;
    for iy in 0..upcl {
        let is = m + iy;
        let mut jpntr = head;
        for jy in 0..=iy {
            let js = m + jy;
            let mut temp1 = 0.0;
            let mut temp2 = 0.0;
            let mut temp3 = 0.0;
            let mut temp4 = 0.0;
            for &k1 in entering {
                temp1 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
                temp2 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
            }
            for &k1 in leaving {
                temp3 += wy[k1 + n * ipntr] * wy[k1 + n * jpntr];
                temp4 += ws[k1 + n * ipntr] * ws[k1 + n * jpntr];
            }
            wn1[iy + m2 * jy] = wn1[iy + m2 * jy] + temp1 - temp3;
            wn1[is + m2 * js] = wn1[is + m2 * js] - temp2 + temp4;
            jpntr = (jpntr + 1) % m;
        }
        ipntr = (ipntr + 1) % m;
    }
    let mut ipntr = head;
    for is in m..m + upcl {
        let mut jpntr = head;
        for jy in 0..upcl {
            let mut temp1 = 0.0;
            let mut temp3 = 0.0;
            for &k1 in entering {
                temp1 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
            }
            for &k1 in leaving {
                temp3 += ws[k1 + n * ipntr] * wy[k1 + n * jpntr];
            }
            if is <= jy + m {
                wn1[is + m2 * jy] = wn1[is + m2 * jy] + temp1 - temp3;
            } else {
                wn1[is + m2 * jy] = wn1[is + m2 * jy] - temp1 + temp3;
            }
            jpntr = (jpntr + 1) % m;
        }
        ipntr = (ipntr + 1) % m;
    }
    let wn = &mut mem.wn;
    for iy in 0..col {
        let is = col + iy;
        let is1 = m + iy;
        for jy in 0..=iy {
            let js = col + jy;
            let js1 = m + jy;
            wn[jy + m2 * iy] = wn1[iy + m2 * jy] / theta;
            wn[js + m2 * is] = wn1[is1 + m2 * js1] * theta;
        }
        for jy in 0..iy {
            wn[jy + m2 * is] = -wn1[is1 + m2 * jy];
        }
        for jy in iy..col {
            wn[jy + m2 * is] = wn1[is1 + m2 * jy];
        }
        wn[iy + m2 * iy] += mem.sy[iy + m * iy];
    }
    if !dpotrf_upper(wn, 0, m2, col) {
        return false;
    }
    let col2 = 2 * col;
    // `dtrtrs` with `col` right-hand sides: columns `col..2col` of `wn`, rows `0..col`.
    let mut rhs = vec![0.0; col];
    for js in col..col2 {
        rhs.copy_from_slice(&wn[m2 * js..m2 * js + col]);
        dtrtrs_upper(wn, 0, m2, col, true, &mut rhs);
        wn[m2 * js..m2 * js + col].copy_from_slice(&rhs);
    }
    for is in col..col2 {
        for js in is..col2 {
            let dot = ddot(&wn[m2 * is..m2 * is + col], &wn[m2 * js..m2 * js + col]);
            wn[is + m2 * js] += dot;
        }
    }
    dpotrf_upper(wn, col + m2 * col, m2, col)
}

/// `formt`: `T = θ SᵀS + L D⁻¹ Lᵀ` into the upper triangle of `wt`, then its Cholesky
/// factor. `false` on a failed factorisation.
fn formt(m: usize, mem: &mut Memory) -> bool {
    let (col, theta) = (mem.col, mem.theta);
    let (sy, ss, wt) = (&mem.sy, &mem.ss, &mut mem.wt);
    for j in 0..col {
        wt[m * j] = theta * ss[m * j];
    }
    for i in 1..col {
        for j in i..col {
            let k1 = i.min(j);
            let mut ddum = 0.0;
            for k in 0..k1 {
                ddum += (sy[i + m * k] * sy[j + m * k]) / sy[k + m * k];
            }
            wt[i + m * j] = ddum + theta * ss[i + m * j];
        }
    }
    dpotrf_upper(wt, 0, m, col)
}

/// `cmprlb`: the reduced gradient `r = −Z(θ(xcp − x) + g − W M c)` on the free
/// variables. `false` when `bmv` fails (the reference's `info = −8`).
#[allow(clippy::too_many_arguments)]
fn cmprlb(
    n: usize,
    m: usize,
    x: &[f64],
    g: &[f64],
    mem: &Memory,
    w: &mut Work,
    nfree: usize,
    cnstnd: bool,
) -> bool {
    let (col, head, theta) = (mem.col, mem.head, mem.theta);
    if !cnstnd && col > 0 {
        for i in 0..n {
            w.r[i] = -g[i];
        }
        return true;
    }
    for i in 0..nfree {
        let k = w.index[i];
        w.r[i] = -theta * (w.z[k] - x[k]) - g[k];
    }
    let (out, rest) = w.wa.split_at_mut(2 * m);
    if !bmv(m, &mem.sy, &mem.wt, col, &rest[..2 * m], out) {
        return false;
    }
    let mut pointr = head;
    for j in 0..col {
        let a1 = out[j];
        let a2 = theta * out[col + j];
        for i in 0..nfree {
            let k = w.index[i];
            w.r[i] = w.r[i] + mem.wy[k + n * pointr] * a1 + mem.ws[k + n * pointr] * a2;
        }
        pointr = (pointr + 1) % m;
    }
    true
}

/// `subsm`: the direct primal subspace minimisation from the Cauchy point `w.z` along
/// the free variables, then the 2011 correction: a projected step that is not a descent
/// direction is replaced by the longest feasible step along the unprojected one.
/// `false` when a triangular solve fails.
fn subsm(p: &Problem, x: &[f64], g: &[f64], mem: &Memory, w: &mut Work, nsub: usize) -> bool {
    let (n, m) = (p.n, p.m);
    let (col, head, theta) = (mem.col, mem.head, mem.theta);
    if nsub == 0 {
        return true;
    }
    let ind = &w.index;
    let d = &mut w.r;
    let z = &mut w.z;
    let wv = &mut w.wa;
    let mut pointr = head;
    for i in 0..col {
        let mut temp1 = 0.0;
        let mut temp2 = 0.0;
        for j in 0..nsub {
            let k = ind[j];
            temp1 += mem.wy[k + n * pointr] * d[j];
            temp2 += mem.ws[k + n * pointr] * d[j];
        }
        wv[i] = temp1;
        wv[col + i] = theta * temp2;
        pointr = (pointr + 1) % m;
    }
    let m2 = 2 * m;
    let col2 = 2 * col;
    if !dtrtrs_upper(&mem.wn, 0, m2, col2, true, &mut wv[..col2]) {
        return false;
    }
    for v in wv.iter_mut().take(col) {
        *v = -*v;
    }
    if !dtrtrs_upper(&mem.wn, 0, m2, col2, false, &mut wv[..col2]) {
        return false;
    }
    let mut pointr = head;
    for jy in 0..col {
        let js = col + jy;
        for i in 0..nsub {
            let k = ind[i];
            d[i] = d[i]
                + (mem.wy[k + n * pointr] * wv[jy] / theta)
                + (mem.ws[k + n * pointr] * wv[js]);
        }
        pointr = (pointr + 1) % m;
    }
    let temp = 1.0 / theta;
    for di in d.iter_mut().take(nsub) {
        *di *= temp;
    }

    // The projected subspace minimiser.
    let (l, u, nbd) = (&p.l, &p.u, &p.nbd);
    let mut iword = false;
    w.xp.copy_from_slice(z);
    for i in 0..nsub {
        let k = ind[i];
        let dk = d[i];
        let xk = z[k];
        match nbd[k] {
            0 => z[k] = xk + dk,
            1 => {
                z[k] = l[k].max(xk + dk);
                if z[k] == l[k] {
                    iword = true;
                }
            }
            2 => {
                let xk = l[k].max(xk + dk);
                z[k] = u[k].min(xk);
                if z[k] == l[k] || z[k] == u[k] {
                    iword = true;
                }
            }
            _ => {
                z[k] = u[k].min(xk + dk);
                if z[k] == u[k] {
                    iword = true;
                }
            }
        }
    }
    if !iword {
        return true;
    }
    // The 2011 correction: keep the projection only if it descends.
    let mut dd_p = 0.0;
    for i in 0..n {
        dd_p += (z[i] - x[i]) * g[i];
    }
    if dd_p > 0.0 {
        z.copy_from_slice(&w.xp);
    } else {
        return true;
    }
    let mut alpha = 1.0;
    let mut temp1 = 1.0;
    let mut ibd = 0;
    for i in 0..nsub {
        let k = ind[i];
        let dk = d[i];
        if nbd[k] != 0 {
            if dk < 0.0 && nbd[k] <= 2 {
                let temp2 = l[k] - z[k];
                if temp2 >= 0.0 {
                    temp1 = 0.0;
                } else if dk * alpha < temp2 {
                    temp1 = temp2 / dk;
                }
            } else if dk > 0.0 && nbd[k] >= 2 {
                let temp2 = u[k] - z[k];
                if temp2 <= 0.0 {
                    temp1 = 0.0;
                } else if dk * alpha > temp2 {
                    temp1 = temp2 / dk;
                }
            }
            if temp1 < alpha {
                alpha = temp1;
                ibd = i;
            }
        }
    }
    if alpha < 1.0 {
        let dk = d[ibd];
        let k = ind[ibd];
        if dk > 0.0 {
            z[k] = u[k];
            d[ibd] = 0.0;
        } else if dk < 0.0 {
            z[k] = l[k];
            d[ibd] = 0.0;
        }
    }
    for i in 0..nsub {
        let k = ind[i];
        z[k] += alpha * d[i];
    }
    true
}

/// `matupd`: append the pair `(s, y) = (w.d, w.r)` (already scaled by the step) and
/// update `SᵀY`, `SᵀS` and `θ`.
#[allow(clippy::too_many_arguments)]
fn matupd(
    n: usize,
    m: usize,
    mem: &mut Memory,
    d: &[f64],
    r: &[f64],
    rr: f64,
    dr: f64,
    stp: f64,
    dtd: f64,
) {
    if mem.iupdat <= m {
        mem.col = mem.iupdat;
        mem.itail = (mem.head + mem.iupdat - 1) % m;
    } else {
        mem.itail = (mem.itail + 1) % m;
        mem.head = (mem.head + 1) % m;
    }
    let itail = mem.itail;
    mem.ws[itail * n..itail * n + n].copy_from_slice(d);
    mem.wy[itail * n..itail * n + n].copy_from_slice(r);
    mem.theta = rr / dr;
    let col = mem.col;
    if mem.iupdat > m {
        for j in 1..col {
            let src = 1 + m * j;
            mem.ss.copy_within(src..src + j, m * (j - 1));
            let src = j + m * j;
            mem.sy
                .copy_within(src..src + (col - j), (j - 1) + m * (j - 1));
        }
    }
    let mut pointr = mem.head;
    for j in 0..col - 1 {
        mem.sy[col - 1 + m * j] = ddot(d, &mem.wy[pointr * n..pointr * n + n]);
        mem.ss[j + m * (col - 1)] = ddot(&mem.ws[pointr * n..pointr * n + n], d);
        pointr = (pointr + 1) % m;
    }
    mem.ss[(col - 1) + m * (col - 1)] = if stp == 1.0 { dtd } else { stp * stp * dtd };
    mem.sy[(col - 1) + m * (col - 1)] = dr;
}

// --- The driver ------------------------------------------------------------------

impl LbfgsB {
    fn check_options<E>(&self, start: &[f64]) -> Result<(), Failure<E>> {
        if self.memory == 0 {
            return Err(invalid("memory must be at least 1"));
        }
        if self.max_line_search_steps == 0 {
            return Err(invalid("max_line_search_steps must be positive"));
        }
        non_negative("gradient_tolerance", self.gradient_tolerance)?;
        non_negative("value_tolerance", self.value_tolerance)?;
        check_start(start)?;
        check_bounds(self.bounds.as_ref(), start)
    }

    /// SciPy's `nbd`, `low_bnd` and `upper_bnd`.
    fn problem(&self, n: usize) -> Problem {
        let mut l = vec![0.0; n];
        let mut u = vec![0.0; n];
        let mut nbd = vec![0u8; n];
        if let Some(bounds) = &self.bounds {
            for i in 0..n {
                let (lo, hi) = (bounds.lower()[i], bounds.upper()[i]);
                let has_lo = lo.is_finite();
                let has_hi = hi.is_finite();
                if has_lo {
                    l[i] = lo;
                }
                if has_hi {
                    u[i] = hi;
                }
                nbd[i] = match (has_lo, has_hi) {
                    (false, false) => 0,
                    (true, false) => 1,
                    (true, true) => 2,
                    (false, true) => 3,
                };
            }
        }
        Problem {
            n,
            m: self.memory,
            l,
            u,
            nbd,
        }
    }
}

/// What ended a line search of `lnsrlb`.
enum Search {
    /// `NEW_X`: the search accepted the point now in `x`.
    NewX,
    /// The reference's `info ≠ 0` or `iback ≥ maxls`: no acceptable step.
    Failed,
}

impl Optimizer for LbfgsB {
    fn minimize_requested<E>(
        &self,
        cost: &mut RequestedCost<'_, E>,
        start: &[f64],
    ) -> Result<OptimizeResult, OptimizeError<E>> {
        self.check_options(start)?;
        let n = start.len();
        let p = self.problem(n);
        let m = p.m;
        let maxls = self.max_line_search_steps;
        let pgtol = self.gradient_tolerance;
        // SciPy: `factr = ftol / eps`, then `tol = factr · epsmach`.
        let tol = (self.value_tolerance / EPSMACH) * EPSMACH;

        let mut ev = Evaluator::new(cost, n);
        let mut x = start.to_vec();
        let mut mem = Memory::new(n, m);
        let mut w = Work {
            z: vec![0.0; n],
            r: vec![0.0; n],
            d: vec![0.0; n],
            t: vec![0.0; n],
            xp: vec![0.0; n],
            wa: vec![0.0; 8 * m],
            index: vec![0; n],
            iwhere: vec![0; n],
            indx2: vec![0; n],
        };
        let mut fs = FreeSet {
            nfree: n,
            nenter: 0,
            ileave: 0,
        };
        let (cnstnd, boxed) = active(&p, &mut w.iwhere);

        // FG_START. SciPy's `ScalarFunction` remembers the last point it evaluated, so
        // a request at that point costs no call; `last_x` plays that part.
        let (mut f, mut g) = ev.call(&x, true)?;
        let mut last_x = x.clone();
        let mut last = (f, g.clone());
        // The cost at the current iterate: after a failed line search the reference
        // restores `x` and `g` but keeps the last trial's `f`, which it reports.
        let mut iterate_value = f;
        let mut history = vec![Step {
            iteration: 0,
            value: f,
            gradient_norm: Some(max_norm(&g)),
            shots: ev.shots,
        }];
        let mut n_iterations = 0;
        let mut iter = 0usize;
        // `nseg`: Cauchy-path segments, kept as the reference counts them.
        let mut nseg = 0usize;

        let mut sbgnrm = projgr(&p, &x, &g);
        if sbgnrm <= pgtol {
            return Ok(finish(
                x,
                f,
                0,
                ev.count,
                StopReason::GradientTolerance,
                history,
                ev.shots,
            ));
        }
        loop {
            // LINE222
            let wrk = if !cnstnd && mem.col > 0 {
                w.z.copy_from_slice(&x);
                nseg = 0;
                mem.updatd
            } else {
                if !cauchy(&p, &x, &g, &mem, &mut w, &mut nseg, sbgnrm) {
                    mem.reset();
                    continue;
                }
                freev(n, &mut fs, &mut w, mem.updatd, cnstnd, iter)
            };
            // LINE333
            if fs.nfree != 0 && mem.col != 0 {
                if wrk && !formk(n, &fs, &w, &mut mem, m) {
                    mem.reset();
                    continue;
                }
                if !cmprlb(n, m, &x, &g, &mem, &mut w, fs.nfree, cnstnd)
                    || !subsm(&p, &x, &g, &mem, &mut w, fs.nfree)
                {
                    mem.reset();
                    continue;
                }
            }
            // LINE555
            for i in 0..n {
                w.d[i] = w.z[i] - x[i];
            }

            // LINE666: `lnsrlb`.
            let dnorm = dnrm2(&w.d);
            let dtd = dnorm * dnorm;
            let mut stpmx = 1.0e10;
            if cnstnd {
                if iter == 0 {
                    stpmx = 1.0;
                } else {
                    for i in 0..n {
                        let a1 = w.d[i];
                        if p.nbd[i] != 0 {
                            if a1 < 0.0 && p.nbd[i] <= 2 {
                                let a2 = p.l[i] - x[i];
                                if a2 >= 0.0 {
                                    stpmx = 0.0;
                                } else if a1 * stpmx < a2 {
                                    stpmx = a2 / a1;
                                }
                            } else if a1 > 0.0 && p.nbd[i] >= 2 {
                                let a2 = p.u[i] - x[i];
                                if a2 <= 0.0 {
                                    stpmx = 0.0;
                                } else if a1 * stpmx > a2 {
                                    stpmx = a2 / a1;
                                }
                            }
                        }
                    }
                }
            }
            let mut stp = if iter == 0 && !boxed {
                (1.0 / dnorm).min(stpmx)
            } else {
                1.0
            };
            w.t.copy_from_slice(&x);
            w.r.copy_from_slice(&g);
            let fold = f;
            let mut ifun = 0usize;
            let mut iback;
            let mut gd;
            let mut gdold = 0.0;
            let mut search = Dcsrch::new(DcsrchOptions {
                ftol: 1e-3,
                gtol: 0.9,
                xtol: 0.1,
                stpmin: 0.0,
                stpmax: stpmx,
            });
            let outcome = loop {
                // LINE556
                gd = ddot(&g, &w.d);
                if ifun == 0 {
                    gdold = gd;
                    if gd >= 0.0 {
                        break Search::Failed; // info = −4
                    }
                }
                let (next, task) = search.iterate(stp, f, gd);
                stp = next;
                if task.is_error() || !stp.is_finite() {
                    break Search::Failed;
                }
                if task != DcsrchTask::Evaluate {
                    // CONVERGENCE or a WARNING: the point in `x` is the new iterate.
                    break Search::NewX;
                }
                ifun += 1;
                iback = ifun - 1;
                if stp == 1.0 {
                    x.copy_from_slice(&w.z);
                } else {
                    for i in 0..n {
                        x[i] = stp * w.d[i] + w.t[i];
                        if p.nbd[i] == 1 || p.nbd[i] == 2 {
                            x[i] = x[i].max(p.l[i]);
                        }
                        if p.nbd[i] == 2 || p.nbd[i] == 3 {
                            x[i] = x[i].min(p.u[i]);
                        }
                    }
                }
                if iback >= maxls {
                    break Search::Failed;
                }
                if x != last_x {
                    last = ev.call(&x, true)?;
                    last_x.copy_from_slice(&x);
                }
                (f, g) = (last.0, last.1.clone());
            };

            match outcome {
                Search::Failed => {
                    x.copy_from_slice(&w.t);
                    g.copy_from_slice(&w.r);
                    if mem.col == 0 {
                        return Ok(finish(
                            x,
                            iterate_value,
                            n_iterations,
                            ev.count,
                            StopReason::MaxIterations,
                            history,
                            ev.shots,
                        ));
                    }
                    mem.reset();
                    continue;
                }
                Search::NewX => {
                    iter += 1;
                    sbgnrm = projgr(&p, &x, &g);
                }
            }
            iterate_value = f;

            // SciPy's wrapper on `NEW_X`.
            n_iterations += 1;
            history.push(Step {
                iteration: n_iterations,
                value: f,
                gradient_norm: Some(max_norm(&g)),
                shots: ev.shots,
            });
            let limit = if n_iterations >= self.max_iterations {
                Some(StopReason::MaxIterations)
            } else if ev.count > self.max_evaluations {
                Some(StopReason::MaxEvaluations)
            } else {
                None
            };
            if let Some(reason) = limit {
                return Ok(finish(
                    x,
                    f,
                    n_iterations,
                    ev.count,
                    reason,
                    history,
                    ev.shots,
                ));
            }

            // LINE777
            if sbgnrm <= pgtol {
                return Ok(finish(
                    x,
                    f,
                    n_iterations,
                    ev.count,
                    StopReason::GradientTolerance,
                    history,
                    ev.shots,
                ));
            }
            let ddum = fold.abs().max(f.abs()).max(1.0);
            if fold - f <= tol * ddum {
                return Ok(finish(
                    x,
                    f,
                    n_iterations,
                    ev.count,
                    StopReason::ValueTolerance,
                    history,
                    ev.shots,
                ));
            }
            for i in 0..n {
                w.r[i] = g[i] - w.r[i];
            }
            let rr = {
                let r = dnrm2(&w.r);
                r * r
            };
            let (dr, ddum) = if stp == 1.0 {
                (gd - gdold, -gdold)
            } else {
                for di in w.d.iter_mut() {
                    *di *= stp;
                }
                ((gd - gdold) * stp, -gdold * stp)
            };
            if dr <= EPSMACH * ddum {
                // Skip the pair: `sᵀy` is not safely positive.
                mem.updatd = false;
                continue;
            }
            mem.updatd = true;
            mem.iupdat += 1;
            matupd(n, m, &mut mem, &w.d, &w.r, rr, dr, stp, dtd);
            if !formt(m, &mut mem) {
                mem.reset();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpsolb_pops_breakpoints_in_increasing_order() {
        let mut t = [0.7, 0.2, 0.9, 0.2, 0.5];
        let mut order = [0, 1, 2, 3, 4];
        let mut popped = Vec::new();
        let mut n = t.len() - 1;
        for iheap in 0.. {
            hpsolb(n, &mut t, &mut order, iheap);
            popped.push((t[n], order[n]));
            if n == 0 {
                break;
            }
            n -= 1;
        }
        let values: Vec<f64> = popped.iter().map(|p| p.0).collect();
        assert_eq!(values, [0.2, 0.2, 0.5, 0.7, 0.9]);
    }

    #[test]
    fn cholesky_and_triangular_solves_agree() {
        // A = [[4, 2], [2, 3]] column-major in a 3 × 3 block with lda 3.
        let mut a = [4.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0];
        assert!(dpotrf_upper(&mut a, 0, 3, 2));
        // Solve A x = b by Uᵀ y = b, U x = y; b = A (1, −1) = (2, −1).
        let mut b = [2.0, -1.0];
        assert!(dtrtrs_upper(&a, 0, 3, 2, true, &mut b));
        assert!(dtrtrs_upper(&a, 0, 3, 2, false, &mut b));
        assert!(
            (b[0] - 1.0).abs() < 1e-15 && (b[1] + 1.0).abs() < 1e-15,
            "{b:?}"
        );
        let mut indefinite = [1.0, 0.0, 2.0, 1.0];
        assert!(!dpotrf_upper(&mut indefinite, 0, 2, 2));
    }
}
