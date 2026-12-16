//! Matrix-product-state (MPS) simulation for circuits with little entanglement.
//!
//! The state is a chain of site tensors `A[k]` of shape `(χ_{k−1}, 2, χ_k)`, one per
//! qubit, so memory grows with the bond dimensions χ instead of 2^n. Circuits whose
//! entanglement stays low (chains, shallow nearest-neighbour layers, Trotter steps,
//! QAOA on sparse graphs) run on hundreds of qubits; circuits that entangle everything
//! cost more than the state vector. Design and measurements:
//! `docs/benchmarks/mps-backend-model.md`.
//!
//! - **Canonical form.** One site is the orthogonality centre; sites left of it are
//!   left-orthonormal, sites right of it right-orthonormal, so norms computed at the
//!   centre are norms of the whole state. The centre moves by QR.
//! - **Gates.** One-qubit gates update one site. A two-qubit gate on neighbours
//!   contracts the pair, applies the 4×4 matrix and splits it again with an SVD; on
//!   distant qubits, the second qubit is swapped next to the first and back afterwards.
//!   A phase on three or more qubits is applied as a bond-dimension-2 operator over
//!   the span of its qubits, followed by one compression sweep.
//! - **Truncation** follows Aer's `matrix_product_state` rules: after each SVD the
//!   smallest singular values are dropped while their squared sum stays within
//!   `truncation_threshold` of the pair's weight, then at most `max_bond` are kept and
//!   the rest is rescaled. Every dropped share is added to the state's
//!   [`TruncationReport`].
//! - **Determinism.** The work uses Q-Core's own QR and Jacobi SVD. Every reduction
//!   runs in a fixed order; only the disjoint column pairs of one Jacobi step on large
//!   matrices run on threads. So results do not depend on the thread count or CPU
//!   features, and a seed gives the
//!   same counts for a given Q-Core version and [`MpsOptions`].

use crate::branch;
use crate::frames::Frames;
use crate::gates::{self, Mat2};
use crate::linalg;
use crate::noise::{self, NoiseModel, Step};
use crate::rng::RandomSource;
use crate::statevector::{self, StateVector};
use crate::{Backend, Capabilities, SimError};
use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op, Qubit};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// A two-qubit matrix on `(a, b)`, row and column index `2·x_a + x_b`.
type Mat4 = [[Complex64; 4]; 4];

fn diag4(d: [Complex64; 4]) -> Mat4 {
    let mut m = [[ZERO; 4]; 4];
    for (i, v) in d.into_iter().enumerate() {
        m[i][i] = v;
    }
    m
}

fn permutation4(map: [usize; 4]) -> Mat4 {
    let mut m = [[ZERO; 4]; 4];
    for (from, to) in map.into_iter().enumerate() {
        m[to][from] = ONE;
    }
    m
}

/// CX with `a` the control: |c t⟩ → |c, t ⊕ c⟩.
fn cx4() -> Mat4 {
    permutation4([0, 1, 3, 2])
}

fn swap4() -> Mat4 {
    permutation4([0, 2, 1, 3])
}

/// The same gate with its two qubits listed the other way round.
fn flipped(g: &Mat4) -> Mat4 {
    let p = [0, 2, 1, 3];
    let mut out = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[p[i]][p[j]] = g[i][j];
        }
    }
    out
}

/// `x · y`.
fn mul4(x: &Mat4, y: &Mat4) -> Mat4 {
    let mut out = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] =
                x[i][0] * y[0][j] + x[i][1] * y[1][j] + x[i][2] * y[2][j] + x[i][3] * y[3][j];
        }
    }
    out
}

/// `x · y`.
fn mul2(x: &Mat2, y: &Mat2) -> Mat2 {
    [
        [
            x[0][0] * y[0][0] + x[0][1] * y[1][0],
            x[0][0] * y[0][1] + x[0][1] * y[1][1],
        ],
        [
            x[1][0] * y[0][0] + x[1][1] * y[1][0],
            x[1][0] * y[0][1] + x[1][1] * y[1][1],
        ],
    ]
}

/// `p_a ⊗ p_b` with index `2·x_a + x_b`.
fn kron(pa: &Mat2, pb: &Mat2) -> Mat4 {
    let mut out = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = pa[i >> 1][j >> 1] * pb[i & 1][j & 1];
        }
    }
    out
}

const IDENTITY2: Mat2 = [[ONE, ZERO], [ZERO, ONE]];

fn is_diagonal(g: &Mat4) -> bool {
    (0..4).all(|i| (0..4).all(|j| i == j || g[i][j] == ZERO))
}

/// Execution options of the MPS backend, with Aer's names and defaults
/// (`matrix_product_state_max_bond_dimension`,
/// `matrix_product_state_truncation_threshold`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MpsOptions {
    /// Largest bond dimension kept after an SVD; `None` for no cap.
    pub max_bond: Option<usize>,
    /// Singular values are dropped, smallest first, while their squared sum is at most
    /// this share of the split's total weight. In `[0, 1)`; `0` keeps every nonzero value.
    pub truncation_threshold: f64,
    /// Fail with [`SimError::TruncationRequired`] instead of truncating when `max_bond`
    /// would drop more than the threshold allows.
    pub fail_on_truncation: bool,
    /// Merge runs of gates on the same one or two qubits into one matrix before they
    /// reach the state (runs without gate errors only). Changes results by rounding
    /// and, under truncation, by cutting once per merged block instead of once per gate.
    pub fuse: bool,
}

impl Default for MpsOptions {
    fn default() -> Self {
        Self {
            max_bond: None,
            truncation_threshold: 1e-16,
            fail_on_truncation: false,
            fuse: true,
        }
    }
}

impl MpsOptions {
    fn validate(&self) -> Result<(), SimError> {
        let threshold_ok = (0.0..1.0).contains(&self.truncation_threshold);
        if !threshold_ok || self.max_bond == Some(0) {
            return Err(SimError::InvalidMpsOptions);
        }
        Ok(())
    }
}

/// How far a run moved from the exact state by truncation.
///
/// Each cut that drops a share `ε` of its weight (the rest of the chain is
/// orthonormal, so the dropped part is orthogonal to the kept one) turns the state by
/// the angle `θ = arcsin √ε` (`|⟨ψ|ψ'⟩|² = 1 − ε`); gates keep angles, and angles
/// between states obey the triangle inequality, so the fidelity with the untruncated
/// state is at least `cos²(Σ θ)` (0 once `Σ θ ≥ π/2`). Before #63 the report gave
/// `Π (1 − ε)`, which is not a bound for two or more cuts: their errors add as angles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruncationReport {
    /// `Σ ε` over all cuts.
    pub discarded_weight: f64,
    /// `cos²(Σ arcsin √ε)`, a lower bound on the fidelity with the exact state.
    pub fidelity_lower_bound: f64,
    /// Largest bond dimension the state reached.
    pub max_bond: usize,
    /// Number of cuts that dropped anything.
    pub truncations: usize,
}

impl TruncationReport {
    pub(crate) fn exact() -> Self {
        Self {
            discarded_weight: 0.0,
            fidelity_lower_bound: 1.0,
            max_bond: 1,
            truncations: 0,
        }
    }

    /// Keeps the worse value of each field (for reports over several shots).
    pub(crate) fn worst(&mut self, other: &Self) {
        self.discarded_weight = self.discarded_weight.max(other.discarded_weight);
        self.fidelity_lower_bound = self.fidelity_lower_bound.min(other.fidelity_lower_bound);
        self.max_bond = self.max_bond.max(other.max_bond);
        self.truncations = self.truncations.max(other.truncations);
    }
}

/// One site tensor `t[(a·2 + s)·r + b]` with left bond `l` and right bond `r`.
#[derive(Clone, Debug, PartialEq)]
struct Site {
    l: usize,
    r: usize,
    t: Vec<Complex64>,
}

impl Site {
    fn at(&self, a: usize, s: usize, b: usize) -> Complex64 {
        self.t[(a * 2 + s) * self.r + b]
    }
}

/// `a (m × k) · b (k × n)`, row-major.
fn matmul(a: &[Complex64], b: &[Complex64], m: usize, k: usize, n: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; m * n];
    for i in 0..m {
        let row = &mut out[i * n..(i + 1) * n];
        for l in 0..k {
            let x = a[i * k + l];
            if x == ZERO {
                continue;
            }
            for (o, y) in row.iter_mut().zip(&b[l * n..(l + 1) * n]) {
                *o += x * y;
            }
        }
    }
    out
}

/// A matrix-product state on `n` qubits.
#[derive(Clone, Debug, PartialEq)]
pub struct MpsState {
    sites: Vec<Site>,
    centre: usize,
    options: MpsOptions,
    report: TruncationReport,
    /// `Σ arcsin √ε` over the cuts so far.
    angle: f64,
}

impl MpsState {
    /// |0…0⟩ with the default options.
    pub fn zero(num_qubits: usize) -> Self {
        Self::zero_with(num_qubits, MpsOptions::default()).expect("the default options are valid")
    }

    /// |0…0⟩ (every bond dimension 1) with the given options.
    pub fn zero_with(num_qubits: usize, options: MpsOptions) -> Result<Self, SimError> {
        options.validate()?;
        let sites = (0..num_qubits)
            .map(|_| Site {
                l: 1,
                r: 1,
                t: vec![ONE, ZERO],
            })
            .collect();
        Ok(Self {
            sites,
            centre: 0,
            options,
            report: TruncationReport::exact(),
            angle: 0.0,
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.sites.len()
    }

    /// Bond dimensions between neighbouring qubits (`n − 1` values).
    pub fn bond_dimensions(&self) -> Vec<usize> {
        self.sites.iter().skip(1).map(|s| s.l).collect()
    }

    /// The truncation options this state runs with.
    pub fn options(&self) -> MpsOptions {
        self.options
    }

    /// Truncation so far.
    pub fn report(&self) -> TruncationReport {
        self.report
    }

    /// Bytes held by the site tensors.
    pub fn memory_bytes(&self) -> usize {
        self.sites.iter().map(|s| s.t.len()).sum::<usize>() * std::mem::size_of::<Complex64>()
    }

    // ----------------------------------------------------------------- canonical form

    /// Moves the orthogonality centre to site `k` by QR steps.
    fn move_centre(&mut self, k: usize) {
        while self.centre < k {
            let c = self.centre;
            let (l, r) = (self.sites[c].l, self.sites[c].r);
            let f = linalg::qr(&self.sites[c].t, 2 * l, r);
            self.sites[c] = Site { l, r: f.k, t: f.q };
            let next = &self.sites[c + 1];
            let t = matmul(&f.r, &next.t, f.k, r, 2 * next.r);
            self.sites[c + 1] = Site {
                l: f.k,
                r: next.r,
                t,
            };
            self.centre += 1;
        }
        while self.centre > k {
            let c = self.centre;
            let (l, r) = (self.sites[c].l, self.sites[c].r);
            // M = R† Q† from the QR of M† (2r × l).
            let f = linalg::qr(&linalg::adjoint(&self.sites[c].t, l, 2 * r), 2 * r, l);
            self.sites[c] = Site {
                l: f.k,
                r,
                t: linalg::adjoint(&f.q, 2 * r, f.k),
            };
            let prev = &self.sites[c - 1];
            let rt = linalg::adjoint(&f.r, f.k, l);
            let t = matmul(&prev.t, &rt, 2 * prev.l, l, f.k);
            self.sites[c - 1] = Site {
                l: prev.l,
                r: f.k,
                t,
            };
            self.centre -= 1;
        }
    }

    /// How many singular values to keep, and the dropped share of the weight; updates
    /// the report. `s` is sorted descending.
    fn cut(&mut self, s: &[f64]) -> Result<(usize, f64), SimError> {
        let weight: f64 = s.iter().map(|x| x * x).sum();
        let mut keep = s.len();
        if weight > 0.0 {
            let mut tail = 0.0;
            while keep > 1
                && tail + s[keep - 1] * s[keep - 1] <= self.options.truncation_threshold * weight
            {
                tail += s[keep - 1] * s[keep - 1];
                keep -= 1;
            }
        } else {
            keep = 1;
        }
        if let Some(cap) = self.options.max_bond {
            if keep > cap {
                if self.options.fail_on_truncation {
                    return Err(SimError::TruncationRequired { max_bond: cap });
                }
                keep = cap;
            }
        }
        let dropped = if weight > 0.0 {
            s[keep..].iter().map(|x| x * x).sum::<f64>() / weight
        } else {
            0.0
        };
        if dropped > 0.0 {
            self.report.discarded_weight += dropped;
            self.angle += dropped.min(1.0).sqrt().asin();
            self.report.fidelity_lower_bound =
                self.angle.min(std::f64::consts::FRAC_PI_2).cos().powi(2);
            self.report.truncations += 1;
        }
        self.report.max_bond = self.report.max_bond.max(keep);
        Ok((keep, weight))
    }

    /// Rescales the kept values so they carry the split's whole weight.
    fn rescaled(s: &[f64], keep: usize, weight: f64) -> Vec<f64> {
        let kept: f64 = s[..keep].iter().map(|x| x * x).sum();
        let factor = if kept > 0.0 {
            (weight / kept).sqrt()
        } else {
            1.0
        };
        s[..keep].iter().map(|x| x * factor).collect()
    }

    // ----------------------------------------------------------------- gates

    /// Applies the 2×2 matrix `m` to qubit `q`.
    pub fn apply_1q(&mut self, m: &Mat2, q: Qubit) {
        let site = &mut self.sites[q];
        let r = site.r;
        for a in 0..site.l {
            for b in 0..r {
                let (i0, i1) = ((a * 2) * r + b, (a * 2 + 1) * r + b);
                let (x0, x1) = (site.t[i0], site.t[i1]);
                site.t[i0] = m[0][0] * x0 + m[0][1] * x1;
                site.t[i1] = m[1][0] * x0 + m[1][1] * x1;
            }
        }
    }

    /// Applies `g` (index `2·s_k + s_{k+1}`) to the neighbouring sites `k, k+1`.
    fn two_site(&mut self, k: usize, g: &Mat4) -> Result<(), SimError> {
        self.move_centre(k);
        let (a, b) = (&self.sites[k], &self.sites[k + 1]);
        let (l, m, r) = (a.l, a.r, b.r);
        // θ[(a·2 + s1)·2r + s2·r + b] = Σ_m A[a, s1, m] B[m, s2, b]
        let theta = matmul(&a.t, &b.t, 2 * l, m, 2 * r);
        let mut out = vec![ZERO; theta.len()];
        for x in 0..l {
            for y in 0..r {
                let at = |i: usize| (x * 4 + i) * r + y;
                let v = [theta[at(0)], theta[at(1)], theta[at(2)], theta[at(3)]];
                for (i, row) in g.iter().enumerate() {
                    out[at(i)] = row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3];
                }
            }
        }
        let f = linalg::svd(&out, 2 * l, 2 * r);
        let (keep, weight) = self.cut(&f.s)?;
        let s = Self::rescaled(&f.s, keep, weight);
        let mut left = vec![ZERO; 2 * l * keep];
        for row in 0..2 * l {
            left[row * keep..(row + 1) * keep].copy_from_slice(&f.u[row * f.k..row * f.k + keep]);
        }
        let mut right = vec![ZERO; keep * 2 * r];
        for (j, sj) in s.iter().enumerate() {
            for c in 0..2 * r {
                right[j * 2 * r + c] = f.vh[j * 2 * r + c] * sj;
            }
        }
        self.sites[k] = Site {
            l,
            r: keep,
            t: left,
        };
        self.sites[k + 1] = Site {
            l: keep,
            r,
            t: right,
        };
        self.centre = k + 1;
        Ok(())
    }

    /// Applies `g` (index `2·x_a + x_b`) to qubits `a` and `b`. Distant qubits are
    /// brought together by swapping `b` towards `a`, and swapped back afterwards.
    fn apply_2q(&mut self, g: &Mat4, a: Qubit, b: Qubit) -> Result<(), SimError> {
        if a.abs_diff(b) > 1 && is_diagonal(g) {
            let d = [g[0][0], g[1][1], g[2][2], g[3][3]];
            // f[x_lo][x_hi]
            let f = if a < b {
                [[d[0], d[1]], [d[2], d[3]]]
            } else {
                [[d[0], d[2]], [d[1], d[3]]]
            };
            return self.apply_diag_mpo(a.min(b), a.max(b), f);
        }
        let swap = swap4();
        if b > a {
            for k in (a + 1..b).rev() {
                self.two_site(k, &swap)?;
            }
            self.two_site(a, g)?;
            for k in a + 1..b {
                self.two_site(k, &swap)?;
            }
        } else {
            for k in b..a - 1 {
                self.two_site(k, &swap)?;
            }
            self.two_site(a - 1, &flipped(g))?;
            for k in (b..a - 1).rev() {
                self.two_site(k, &swap)?;
            }
        }
        Ok(())
    }

    /// `e^{iλ}` on the amplitudes where every qubit in `qubits` (three or more,
    /// distinct) is 1, as the operator `I + (e^{iλ} − 1) Π P1` of bond dimension 2 over
    /// the span of the qubits, followed by a QR sweep and an SVD compression sweep.
    fn apply_mcp_mpo(&mut self, qubits: &[Qubit], lambda: f64) -> Result<(), SimError> {
        let c = Complex64::from_polar(1.0, lambda) - ONE;
        if c == ZERO {
            return Ok(());
        }
        let lo = *qubits.iter().min().expect("at least three qubits");
        let hi = *qubits.iter().max().expect("at least three qubits");
        let mut involved = vec![false; hi - lo + 1];
        for &q in qubits {
            involved[q - lo] = true;
        }
        self.move_centre(lo);
        for k in lo..=hi {
            let site = &self.sites[k];
            let (l, r) = (site.l, site.r);
            // Channel 0 carries the identity; channel 1 the projector product.
            let (nl, nr) = (
                if k == lo { l } else { 2 * l },
                if k == hi { r } else { 2 * r },
            );
            let mut t = vec![ZERO; nl * 2 * nr];
            for ch in 0..2 {
                for a in 0..l {
                    for s in 0..2 {
                        for b in 0..r {
                            let mut v = site.at(a, s, b);
                            if ch == 1 {
                                if involved[k - lo] && s == 0 {
                                    continue;
                                }
                                if k == lo {
                                    v *= c;
                                }
                            }
                            let na = if k == lo { a } else { ch * l + a };
                            let nb = if k == hi { b } else { ch * r + b };
                            // The first site feeds both channels from one left index; the
                            // last site sums both channels into one right index.
                            t[(na * 2 + s) * nr + nb] += v;
                        }
                    }
                }
            }
            self.sites[k] = Site { l: nl, r: nr, t };
        }
        // The span is no longer in canonical form; the centre is still at `lo`.
        self.compress(lo, hi)
    }

    /// `f[x_lo][x_hi]` on the amplitudes, for distant qubits `lo < hi`, as an operator
    /// of bond dimension 2 over `lo..=hi` (channel `x_lo`: the projector on `lo`, the
    /// identity in between, `diag(f[x_lo][0], f[x_lo][1])` on `hi`), followed by a QR
    /// sweep and an SVD compression sweep. It replaces the `2·(hi − lo) − 1` SVDs of
    /// the swap path by `hi − lo` QRs and SVDs.
    fn apply_diag_mpo(
        &mut self,
        lo: Qubit,
        hi: Qubit,
        f: [[Complex64; 2]; 2],
    ) -> Result<(), SimError> {
        self.move_centre(lo);
        for (k, site) in self.sites.iter_mut().enumerate().take(hi + 1).skip(lo) {
            let (l, r) = (site.l, site.r);
            let (nl, nr) = (
                if k == lo { l } else { 2 * l },
                if k == hi { r } else { 2 * r },
            );
            let mut t = vec![ZERO; nl * 2 * nr];
            for (ch, fc) in f.iter().enumerate() {
                for a in 0..l {
                    for s in 0..2 {
                        if k == lo && s != ch {
                            continue;
                        }
                        for b in 0..r {
                            let mut v = site.at(a, s, b);
                            if k == hi {
                                v *= fc[s];
                            }
                            let na = if k == lo { a } else { ch * l + a };
                            let nb = if k == hi { b } else { ch * r + b };
                            t[(na * 2 + s) * nr + nb] += v;
                        }
                    }
                }
            }
            *site = Site { l: nl, r: nr, t };
        }
        self.compress(lo, hi)
    }

    /// Restores canonical form over `lo..=hi` after an operator raised its bonds, with
    /// the centre at `lo`: a QR sweep to `hi`, then an SVD sweep back that truncates
    /// every bond of the span. Leaves the centre at `lo`.
    fn compress(&mut self, lo: usize, hi: usize) -> Result<(), SimError> {
        self.move_centre(hi);
        for k in (lo + 1..=hi).rev() {
            let (l, r) = (self.sites[k].l, self.sites[k].r);
            let f = linalg::svd(&self.sites[k].t, l, 2 * r);
            let (keep, weight) = self.cut(&f.s)?;
            let s = Self::rescaled(&f.s, keep, weight);
            self.sites[k] = Site {
                l: keep,
                r,
                t: f.vh[..keep * 2 * r].to_vec(),
            };
            let mut us = vec![ZERO; l * keep];
            for i in 0..l {
                for (j, sj) in s.iter().enumerate() {
                    us[i * keep + j] = f.u[i * f.k + j] * sj;
                }
            }
            let prev = &self.sites[k - 1];
            let t = matmul(&prev.t, &us, 2 * prev.l, l, keep);
            self.sites[k - 1] = Site {
                l: prev.l,
                r: keep,
                t,
            };
            self.centre = k - 1;
        }
        Ok(())
    }

    /// Applies one unitary op. Measure and reset are handled by the caller.
    fn apply_unitary(&mut self, op: &Op) -> Result<(), SimError> {
        let value = |a: qcore_ir::Angle| a.value().ok_or(SimError::UnboundParameters { count: 1 });
        match *op {
            Op::Gate { gate, target } => self.apply_1q(&gates::matrix(gate)?, target),
            Op::Cx { control, target } => self.apply_2q(&cx4(), control, target)?,
            Op::Cz { a, b } => self.apply_2q(&diag4([ONE, ONE, ONE, -ONE]), a, b)?,
            Op::Swap { a, b } => self.apply_2q(&swap4(), a, b)?,
            Op::Mcp { ref qubits, lambda } => {
                let phase = Complex64::from_polar(1.0, value(lambda)?);
                match qubits[..] {
                    [q] => self.apply_1q(&[[ONE, ZERO], [ZERO, phase]], q),
                    [a, b] => self.apply_2q(&diag4([ONE, ONE, ONE, phase]), a, b)?,
                    _ => self.apply_mcp_mpo(qubits, value(lambda)?)?,
                }
            }
            Op::Measure { .. } | Op::Reset { .. } | Op::Delay { .. } | Op::Barrier => {}
            // `run_ops` expands control flow before any op gets here.
            Op::IfElse { .. }
            | Op::While { .. }
            | Op::For { .. }
            | Op::Switch { .. }
            | Op::Store { .. }
            | Op::Break
            | Op::Continue => return Err(SimError::NonUnitaryCircuit),
        }
        Ok(())
    }

    /// Applies the unitary ops of `ops` (measure and reset are not allowed here),
    /// merged by [`Fuser`] when the options ask for it.
    fn apply_unitaries(&mut self, ops: &[Op]) -> Result<(), SimError> {
        if !self.options.fuse {
            for op in ops {
                self.apply_unitary(op)?;
            }
            return Ok(());
        }
        let mut fuser = Fuser::new(self.num_qubits());
        for op in ops {
            fuser.push(self, op)?;
        }
        fuser.flush_all(self)
    }

    // ----------------------------------------------------------------- measurement

    /// `(‖A[q][:, 0, :]‖², ‖A[q][:, 1, :]‖²)` with the centre at `q`.
    fn branch_weights(&mut self, q: Qubit) -> (f64, f64) {
        self.move_centre(q);
        let site = &self.sites[q];
        let (mut p0, mut p1) = (0.0, 0.0);
        for a in 0..site.l {
            for b in 0..site.r {
                p0 += site.at(a, 0, b).norm_sqr();
                p1 += site.at(a, 1, b).norm_sqr();
            }
        }
        (p0, p1)
    }

    /// Probability that measuring `q` gives 1, without collapsing (the orthogonality
    /// centre moves to `q`; the state is unchanged).
    pub fn probability(&mut self, q: Qubit) -> f64 {
        let (p0, p1) = self.branch_weights(q);
        p1 / (p0 + p1)
    }

    /// Projective Z-basis measurement of `q` with one draw from `rng`; collapses the
    /// state and returns the outcome.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        let (p0, p1) = self.branch_weights(q);
        // As in the state vector: scaling r by the total keeps the choice valid even if
        // rounding drifted the norm.
        let outcome = rng.next_f64() * (p0 + p1) < p1;
        let scale = 1.0 / if outcome { p1 } else { p0 }.sqrt();
        let site = &mut self.sites[q];
        let r = site.r;
        for a in 0..site.l {
            for s in 0..2 {
                for b in 0..r {
                    let v = &mut site.t[(a * 2 + s) * r + b];
                    *v = if (s == 1) == outcome {
                        *v * scale
                    } else {
                        ZERO
                    };
                }
            }
        }
        outcome
    }

    /// Resets `q` to |0⟩ (measure, then flip on outcome 1).
    pub fn reset(&mut self, q: Qubit, rng: &mut dyn RandomSource) {
        if self.measure(q, rng) {
            self.apply_1q(&[[ZERO, ONE], [ONE, ZERO]], q);
        }
    }

    /// Samples one Kraus operator of `channel` on `q` (one draw) and applies it.
    fn apply_kraus(&mut self, channel: &noise::KrausChannel, q: Qubit, rng: &mut dyn RandomSource) {
        self.move_centre(q);
        let site = &self.sites[q];
        let probs: Vec<f64> = channel
            .ops()
            .iter()
            .map(|k| {
                let mut p = 0.0;
                for a in 0..site.l {
                    for b in 0..site.r {
                        let (x0, x1) = (site.at(a, 0, b), site.at(a, 1, b));
                        p += (k[0][0] * x0 + k[0][1] * x1).norm_sqr()
                            + (k[1][0] * x0 + k[1][1] * x1).norm_sqr();
                    }
                }
                p
            })
            .collect();
        let m = channel.choose(&probs, rng);
        self.apply_1q(&m, q);
    }

    /// Samples one operator of the two-qubit `channel` on `(q0, q1)` (one draw) and
    /// applies it. Distant qubits are brought together by swaps first, as for gates;
    /// at the joined pair the centre form gives `‖K_i ψ‖²` from the two-site tensor.
    fn apply_kraus2(
        &mut self,
        channel: &noise::TwoQubitKrausChannel,
        q0: Qubit,
        q1: Qubit,
        rng: &mut dyn RandomSource,
    ) -> Result<(), SimError> {
        // Qiskit's index x0 + 2·x1 to this module's 2·x_a + x_b with a = q0.
        let to_local = |k: &Mat4| flipped(k);
        let ops: Vec<Mat4> = channel.ops().iter().map(to_local).collect();
        let swap = swap4();
        // The site of the pair's left qubit, and whether q0 is its right qubit.
        let (site, q0_right) = if q1 > q0 {
            for k in (q0 + 1..q1).rev() {
                self.two_site(k, &swap)?;
            }
            (q0, false)
        } else {
            for k in q1..q0 - 1 {
                self.two_site(k, &swap)?;
            }
            (q0 - 1, true)
        };
        let ops: Vec<Mat4> = if q0_right {
            ops.iter().map(flipped).collect()
        } else {
            ops
        };
        self.move_centre(site);
        let (a, b) = (&self.sites[site], &self.sites[site + 1]);
        let (l, m, r) = (a.l, a.r, b.r);
        let theta = matmul(&a.t, &b.t, 2 * l, m, 2 * r);
        let probs: Vec<f64> = ops
            .iter()
            .map(|g| {
                let mut p = 0.0;
                for x in 0..l {
                    for y in 0..r {
                        let at = |i: usize| (x * 4 + i) * r + y;
                        let v = [theta[at(0)], theta[at(1)], theta[at(2)], theta[at(3)]];
                        for row in g {
                            p += (row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + row[3] * v[3])
                                .norm_sqr();
                        }
                    }
                }
                p
            })
            .collect();
        let pick = noise::pick(&probs, rng);
        let scale = Complex64::new(1.0 / probs[pick].sqrt(), 0.0);
        let mut g = ops[pick];
        for z in g.iter_mut().flatten() {
            *z *= scale;
        }
        self.two_site(site, &g)?;
        if q1 > q0 {
            for k in q0 + 1..q1 {
                self.two_site(k, &swap)?;
            }
        } else {
            for k in (q1..q0 - 1).rev() {
                self.two_site(k, &swap)?;
            }
        }
        Ok(())
    }

    /// Draws every qubit up to and including `last` once from the conditional
    /// distributions (one draw per qubit), writing the outcomes into `bits`. The centre
    /// must be at site 0, so the sites after it are right-orthonormal and the
    /// conditionals need only a χ-vector.
    fn sample_into(&self, last: usize, rng: &mut dyn RandomSource, bits: &mut [bool]) {
        debug_assert_eq!(self.centre, 0);
        let mut v = vec![ONE];
        for (k, site) in self.sites[..=last].iter().enumerate() {
            let r = site.r;
            let mut branch = [vec![ZERO; r], vec![ZERO; r]];
            for (a, va) in v.iter().enumerate() {
                for (s, out) in branch.iter_mut().enumerate() {
                    for (b, o) in out.iter_mut().enumerate() {
                        *o += va * site.at(a, s, b);
                    }
                }
            }
            let p: Vec<f64> = branch
                .iter()
                .map(|x| x.iter().map(|z| z.norm_sqr()).sum())
                .collect();
            let one = rng.next_f64() * (p[0] + p[1]) < p[1];
            bits[k] = one;
            let chosen = usize::from(one);
            let scale = 1.0 / p[chosen].sqrt();
            v = branch[chosen].iter().map(|z| z * scale).collect();
        }
    }

    /// Draws `shots` bitstrings of all qubits (element `q` is qubit `q`) without
    /// collapsing the state: `n` draws per shot, `O(n χ²)` work each.
    pub fn sample(&mut self, shots: usize, rng: &mut dyn RandomSource) -> Vec<Vec<bool>> {
        let n = self.num_qubits();
        if n == 0 {
            return vec![Vec::new(); shots];
        }
        self.move_centre(0);
        (0..shots)
            .map(|_| {
                let mut bits = vec![false; n];
                self.sample_into(n - 1, rng, &mut bits);
                bits
            })
            .collect()
    }

    // ----------------------------------------------------------------- readout

    /// `⟨ψ|P|ψ⟩` for one Pauli per qubit (0 = I, 1 = X, 2 = Y, 3 = Z), by transfer
    /// matrices over the sites between the first non-identity factor (or the centre)
    /// and the last one (or the centre): `O(n χ³)`.
    fn pauli_expectation(&self, paulis: &[u8]) -> f64 {
        let i = Complex64::new(0.0, 1.0);
        let matrices: [Mat2; 4] = [
            [[ONE, ZERO], [ZERO, ONE]],
            [[ZERO, ONE], [ONE, ZERO]],
            [[ZERO, -i], [i, ZERO]],
            [[ONE, ZERO], [ZERO, -ONE]],
        ];
        let Some(first) = paulis.iter().position(|&p| p != 0) else {
            return self.norm_sqr();
        };
        let last = paulis
            .iter()
            .rposition(|&p| p != 0)
            .expect("a non-identity factor exists");
        let (from, to) = (first.min(self.centre), last.max(self.centre));
        // Left of `from` every site is left-orthonormal: the environment is the identity.
        let l0 = self.sites[from].l;
        let mut env = vec![ZERO; l0 * l0];
        for a in 0..l0 {
            env[a * l0 + a] = ONE;
        }
        for k in from..=to {
            let site = &self.sites[k];
            let (l, r) = (site.l, site.r);
            let p = &matrices[usize::from(paulis[k])];
            // pa[a', s, b'] = Σ_t P[s][t] A[a', t, b']
            let mut pa = vec![ZERO; l * 2 * r];
            for a in 0..l {
                for b in 0..r {
                    let (x0, x1) = (site.at(a, 0, b), site.at(a, 1, b));
                    pa[(a * 2) * r + b] = p[0][0] * x0 + p[0][1] * x1;
                    pa[(a * 2 + 1) * r + b] = p[1][0] * x0 + p[1][1] * x1;
                }
            }
            // f[a, (s, b')] = Σ_a' env[a, a'] pa[a', (s, b')]
            let f = matmul(&env, &pa, l, l, 2 * r);
            // env'[b, b'] = Σ_{a, s} conj(A[a, s, b]) f[a, s, b']
            let mut next = vec![ZERO; r * r];
            for a in 0..l {
                for s in 0..2 {
                    for b in 0..r {
                        let x = site.at(a, s, b).conj();
                        if x == ZERO {
                            continue;
                        }
                        let row = &f[(a * 2 + s) * r..(a * 2 + s + 1) * r];
                        for (o, y) in next[b * r..(b + 1) * r].iter_mut().zip(row) {
                            *o += x * y;
                        }
                    }
                }
            }
            env = next;
        }
        // Right of `to` every site is right-orthonormal: close with the trace.
        let r = self.sites[to].r;
        (0..r).map(|b| env[b * r + b]).sum::<Complex64>().re
    }

    /// `⟨ψ|ψ⟩`, the squared norm of the centre site.
    fn norm_sqr(&self) -> f64 {
        self.sites
            .get(self.centre)
            .map_or(1.0, |s| s.t.iter().map(|z| z.norm_sqr()).sum())
    }

    /// Exact `⟨ψ|P|ψ⟩` of a Pauli string given as a label in Qiskit order (one of `IXYZ`
    /// per qubit, the rightmost character on qubit 0); `None` when the label's length
    /// differs from the qubit count or it has another character. Labels may be longer
    /// than the 64 qubits of [`qcore_ir::PauliString`].
    pub fn expectation_label(&self, label: &str) -> Option<f64> {
        if label.chars().count() != self.num_qubits() {
            return None;
        }
        let paulis = label
            .chars()
            .rev()
            .map(|ch| match ch {
                'I' => Some(0),
                'X' => Some(1),
                'Y' => Some(2),
                'Z' => Some(3),
                _ => None,
            })
            .collect::<Option<Vec<u8>>>()?;
        Some(self.pauli_expectation(&paulis))
    }

    /// Exact `⟨ψ|O|ψ⟩` for an observable on the same number of qubits.
    pub fn expectation(&self, observable: &Observable) -> Result<f64, SimError> {
        let n = self.num_qubits();
        if observable.num_qubits() != n {
            return Err(SimError::ObservableSizeMismatch {
                state: n,
                observable: observable.num_qubits(),
            });
        }
        let mut total = 0.0;
        for (coeff, pauli) in observable.terms() {
            let paulis: Vec<u8> = (0..n)
                .map(|q| {
                    let (x, z) = (pauli.x_mask() >> q & 1, pauli.z_mask() >> q & 1);
                    match (x, z) {
                        (0, 0) => 0,
                        (1, 0) => 1,
                        (1, _) => 2,
                        _ => 3,
                    }
                })
                .collect();
            total += coeff * self.pauli_expectation(&paulis);
        }
        Ok(total)
    }

    /// The amplitudes as a dense state vector (qubit `q` is bit `q` of the index), for
    /// states of at most [`StateVector::HARD_MAX_QUBITS`] qubits.
    pub fn amplitudes(&self) -> Result<Vec<Complex64>, SimError> {
        let n = self.num_qubits();
        if n > StateVector::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: n,
                max: StateVector::HARD_MAX_QUBITS,
            });
        }
        // cur[p·r + b]: amplitude prefix `p` over the qubits so far, open bond `b`.
        let mut cur = vec![ONE];
        let mut width = 1usize;
        for (k, site) in self.sites.iter().enumerate() {
            let r = site.r;
            let mut next = vec![ZERO; 2 * width * r];
            for p in 0..width {
                for a in 0..site.l {
                    let x = cur[p * site.l + a];
                    if x == ZERO {
                        continue;
                    }
                    for s in 0..2 {
                        let np = p | (s << k);
                        for b in 0..r {
                            next[np * r + b] += x * site.at(a, s, b);
                        }
                    }
                }
            }
            cur = next;
            width *= 2;
        }
        Ok(cur)
    }

    // ----------------------------------------------------------------- circuits

    /// Runs every op of a bound `circuit` on the same number of qubits, continuing from
    /// the current state, and returns the circuit's classical register.
    pub fn run_circuit(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_carrying(
            circuit,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`MpsState::run_circuit`] on a classical state carried from earlier runs, as
    /// [`crate::StateVector::run_circuit_carrying`]: the register starts as `clbits` and
    /// the variables as `values`, and both hold the end of the run.
    pub fn run_circuit_carrying(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.num_qubits() {
            return Err(SimError::CircuitSizeMismatch {
                state: self.num_qubits(),
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        crate::check_classical(circuit, clbits, values)?;
        self.run_ops(circuit, None, None, rng, clbits, values)
    }

    /// As [`MpsState::run_circuit`], with the errors of `noise`: each noisy gate's error
    /// is drawn when the gate runs (Pauli channels one draw, Kraus channels sampled from
    /// the state), then the readout error takes one draw per measured clbit, in clbit
    /// order — or, in a circuit with conditional blocks, one draw right after each
    /// measurement. This is the draw order of one shot of [`MpsBackend`].
    pub fn run_circuit_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_with_noise_carrying(
            circuit,
            noise,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`MpsState::run_circuit_with_noise`] on a carried classical state, as
    /// [`crate::StateVector::run_circuit_with_noise_carrying`]: readout errors touch only
    /// the clbits the circuit measures.
    pub fn run_circuit_with_noise_carrying(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.num_qubits() {
            return Err(SimError::CircuitSizeMismatch {
                state: self.num_qubits(),
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        crate::check_classical(circuit, clbits, values)?;
        let gate_noise = Some(noise).filter(|n| n.has_gate_errors());
        let readout = circuit.has_conditions().then_some(noise);
        self.run_ops(circuit, gate_noise, readout, rng, clbits, values)?;
        noise.misread(clbits, &noise::measured_clbits(circuit), rng);
        Ok(())
    }

    /// Runs the ops, with the errors from `noise` sampled at each noisy op (before a
    /// measurement, after any other op), in the order of the op's chain. A conditional
    /// block runs the body its condition selects when it is reached. With `readout`,
    /// each measurement's readout error is drawn right after it (circuits with
    /// conditional blocks, D3 of `docs/dynamic-circuits.md`). The variables start as
    /// `values` and hold their final values at the end.
    fn run_ops(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        readout: Option<&NoiseModel>,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        // MPS runs take no `SimOptions`: loops use the default iteration limit.
        let mut frames = Frames::with_values(
            circuit.ops(),
            crate::DEFAULT_MAX_WHILE_ITERATIONS,
            circuit.vars(),
            values.to_vec(),
        );
        if noise.is_none() && self.options.fuse {
            let mut fuser = Fuser::new(self.num_qubits());
            while let Some(op) = frames.next(clbits)? {
                let op: &Op = &op;
                match *op {
                    Op::Measure { qubit, clbit } => {
                        fuser.flush_qubit(self, qubit)?;
                        clbits[clbit] = self.measure_read(qubit, readout, rng);
                    }
                    Op::Reset { qubit } => {
                        fuser.flush_qubit(self, qubit)?;
                        self.reset(qubit, rng);
                    }
                    _ => fuser.push(self, op)?,
                }
            }
            fuser.flush_all(self)?;
            values.copy_from_slice(frames.values());
            return Ok(());
        }
        while let Some(op) = frames.next(clbits)? {
            let op: &Op = &op;
            if noise::is_before(op) {
                self.apply_errors(op, noise, rng)?;
            }
            match *op {
                Op::Measure { qubit, clbit } => {
                    clbits[clbit] = self.measure_read(qubit, readout, rng);
                }
                Op::Reset { qubit } => self.reset(qubit, rng),
                _ => self.apply_unitary(op)?,
            }
            if !noise::is_before(op) {
                self.apply_errors(op, noise, rng)?;
            }
        }
        values.copy_from_slice(frames.values());
        Ok(())
    }

    /// Measures `qubit`; with `readout`, then draws its readout error (one draw when
    /// the qubit has one) and returns the bit as read.
    fn measure_read(
        &mut self,
        qubit: Qubit,
        readout: Option<&NoiseModel>,
        rng: &mut dyn RandomSource,
    ) -> bool {
        let bit = self.measure(qubit, rng);
        match readout.and_then(|m| m.flip_probability(qubit, bit)) {
            Some(p) => bit ^ branch::draw(rng, 1.0 - p, p),
            None => bit,
        }
    }

    /// Samples and applies the error chain of `op`, in order.
    fn apply_errors(
        &mut self,
        op: &Op,
        noise: Option<&NoiseModel>,
        rng: &mut dyn RandomSource,
    ) -> Result<(), SimError> {
        let Some(noise) = noise else {
            return Ok(());
        };
        for step in noise.steps(op, rng)? {
            match step {
                Step::Paulis(paulis) => {
                    for p in &paulis {
                        self.apply_unitary(p)?;
                    }
                }
                Step::Kraus(channel, q) => self.apply_kraus(&channel, q, rng),
                Step::TwoQubitKraus(channel, q0, q1) => self.apply_kraus2(channel, q0, q1, rng)?,
            }
        }
        Ok(())
    }
}

/// Merges unitary ops before they reach an [`MpsState`].
///
/// One-qubit gates on a free qubit multiply into that qubit's pending matrix. A
/// two-qubit gate opens a block on its pair, absorbing both pending matrices; later
/// gates that act only on the pair's qubits multiply into the block. An op that needs a
/// qubit held by a block on another pair first applies that block. Blocks on disjoint
/// qubits commute, so they stay open side by side and are applied in the order they
/// were opened. A block runs as one gate: one SVD on neighbours, and the operator
/// path instead of swaps when it is diagonal on distant qubits.
struct Fuser {
    /// Pending one-qubit matrix of each qubit that no block holds.
    one: Vec<Option<Mat2>>,
    /// The block holding each qubit, as an index into `blocks`.
    owner: Vec<Option<usize>>,
    /// Blocks in the order they were opened; `None` once applied.
    blocks: Vec<Option<(Qubit, Qubit, Mat4)>>,
}

impl Fuser {
    fn new(n: usize) -> Self {
        Self {
            one: vec![None; n],
            owner: vec![None; n],
            blocks: Vec::new(),
        }
    }

    fn push(&mut self, st: &mut MpsState, op: &Op) -> Result<(), SimError> {
        let value = |a: qcore_ir::Angle| a.value().ok_or(SimError::UnboundParameters { count: 1 });
        let (g, a, b) = match *op {
            Op::Gate { gate, target } => {
                self.one_qubit(gates::matrix(gate)?, target);
                return Ok(());
            }
            Op::Cx { control, target } => (cx4(), control, target),
            Op::Cz { a, b } => (diag4([ONE, ONE, ONE, -ONE]), a, b),
            Op::Swap { a, b } => (swap4(), a, b),
            Op::Mcp { ref qubits, lambda } => {
                let phase = Complex64::from_polar(1.0, value(lambda)?);
                match qubits[..] {
                    [q] => {
                        self.one_qubit([[ONE, ZERO], [ZERO, phase]], q);
                        return Ok(());
                    }
                    [a, b] => (diag4([ONE, ONE, ONE, phase]), a, b),
                    _ => {
                        for &q in qubits {
                            self.flush_qubit(st, q)?;
                        }
                        return st.apply_unitary(op);
                    }
                }
            }
            // Transparent to fusion: a delay is the identity.
            Op::Delay { .. } | Op::Barrier => return Ok(()),
            Op::Measure { .. } | Op::Reset { .. } => {
                unreachable!("the caller handles measure and reset")
            }
            // `run_ops` expands control flow before any op gets here.
            Op::IfElse { .. }
            | Op::While { .. }
            | Op::For { .. }
            | Op::Switch { .. }
            | Op::Store { .. }
            | Op::Break
            | Op::Continue => return Err(SimError::NonUnitaryCircuit),
        };
        match (self.owner[a], self.owner[b]) {
            (Some(x), Some(y)) if x == y => {
                let block = self.blocks[x].as_mut().expect("an owner's block is open");
                let g = if block.0 == a { g } else { flipped(&g) };
                block.2 = mul4(&g, &block.2);
            }
            (x, y) => {
                for owner in [x, y].into_iter().flatten() {
                    self.apply_block(st, owner)?;
                }
                let g = match (self.one[a].take(), self.one[b].take()) {
                    (None, None) => g,
                    (pa, pb) => mul4(
                        &g,
                        &kron(&pa.unwrap_or(IDENTITY2), &pb.unwrap_or(IDENTITY2)),
                    ),
                };
                let index = self.blocks.len();
                self.blocks.push(Some((a, b, g)));
                self.owner[a] = Some(index);
                self.owner[b] = Some(index);
            }
        }
        Ok(())
    }

    fn one_qubit(&mut self, m: Mat2, q: Qubit) {
        match self.owner[q] {
            Some(x) => {
                let block = self.blocks[x].as_mut().expect("an owner's block is open");
                let embedded = if block.0 == q {
                    kron(&m, &IDENTITY2)
                } else {
                    kron(&IDENTITY2, &m)
                };
                block.2 = mul4(&embedded, &block.2);
            }
            None => {
                self.one[q] = Some(match self.one[q] {
                    Some(p) => mul2(&m, &p),
                    None => m,
                });
            }
        }
    }

    fn apply_block(&mut self, st: &mut MpsState, index: usize) -> Result<(), SimError> {
        let (a, b, g) = self.blocks[index].take().expect("applied once");
        self.owner[a] = None;
        self.owner[b] = None;
        st.apply_2q(&g, a, b)
    }

    /// Applies everything pending on `q`.
    fn flush_qubit(&mut self, st: &mut MpsState, q: Qubit) -> Result<(), SimError> {
        if let Some(x) = self.owner[q] {
            self.apply_block(st, x)?;
        }
        if let Some(m) = self.one[q].take() {
            st.apply_1q(&m, q);
        }
        Ok(())
    }

    /// Applies every open block in opening order, then the pending one-qubit matrices
    /// in qubit order.
    fn flush_all(&mut self, st: &mut MpsState) -> Result<(), SimError> {
        for index in 0..self.blocks.len() {
            if self.blocks[index].is_some() {
                self.apply_block(st, index)?;
            }
        }
        for q in 0..self.one.len() {
            if let Some(m) = self.one[q].take() {
                st.apply_1q(&m, q);
            }
        }
        Ok(())
    }
}

/// Backend for any circuit on up to `max_qubits` qubits (default 1024), as a
/// matrix-product state. Cost follows entanglement, not the qubit count; see the
/// module documentation.
#[derive(Clone, Debug)]
pub struct MpsBackend {
    max_qubits: usize,
    options: MpsOptions,
    noise: Option<NoiseModel>,
}

impl MpsBackend {
    pub fn with_max_qubits(max_qubits: usize) -> Self {
        Self {
            max_qubits,
            options: MpsOptions::default(),
            noise: None,
        }
    }

    /// The same backend with different truncation options.
    pub fn with_options(mut self, options: MpsOptions) -> Self {
        self.options = options;
        self
    }

    /// The same backend with gate and readout errors, sampled per shot as quantum
    /// trajectories (Pauli and Kraus channels, readout errors).
    pub fn with_noise(mut self, noise: NoiseModel) -> Self {
        self.noise = Some(noise);
        self
    }

    fn check(&self, circuit: &Circuit) -> Result<(), SimError> {
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        self.options.validate()?;
        statevector::check_bound(circuit)
    }

    fn gate_noise(&self) -> Option<&NoiseModel> {
        self.noise.as_ref().filter(|n| n.has_gate_errors())
    }

    /// One shot on a fresh state: the classical register and the shot's truncation.
    /// With gate errors, [`MpsBackend::run_shots_with_report`] is a loop of these.
    pub(crate) fn shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<(Vec<bool>, TruncationReport), SimError> {
        self.check(circuit)?;
        let mut state = MpsState::zero_with(circuit.num_qubits(), self.options)?;
        let clbits = match &self.noise {
            Some(noise) => state.run_circuit_with_noise(circuit, noise, rng)?,
            None => state.run_circuit(circuit, rng)?,
        };
        Ok((clbits, state.report()))
    }

    /// As [`Backend::run_shots`], and returns how much truncation the run needed: the
    /// worst value of each field over all shots.
    ///
    /// With terminal measurements and no gate errors, the gates run once and every shot
    /// is drawn sequentially from the canonical form (one draw per qubit up to the last
    /// measured one, then the readout errors); otherwise each shot runs the circuit.
    pub fn run_shots_with_report(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<TruncationReport, SimError> {
        let terminal = if self.gate_noise().is_some() {
            None
        } else {
            crate::terminal_measurements(circuit)
        };
        let Some(measurements) = terminal else {
            let mut report = TruncationReport::exact();
            for _ in 0..shots {
                let (clbits, r) = self.shot(circuit, rng)?;
                report.worst(&r);
                record(&clbits);
            }
            return Ok(report);
        };
        self.check(circuit)?;
        let mut state = MpsState::zero_with(circuit.num_qubits(), self.options)?;
        // Every measurement is terminal: run the gates, then sample.
        let gates: Vec<Op> = circuit
            .ops()
            .iter()
            .filter(|op| !op.is_non_unitary())
            .cloned()
            .collect();
        state.apply_unitaries(&gates)?;
        let mut clbits = vec![false; circuit.num_clbits()];
        let Some(last) = measurements.iter().map(|&(q, _)| q).max() else {
            for _ in 0..shots {
                record(&clbits);
            }
            return Ok(state.report());
        };
        state.move_centre(0);
        let measured = noise::measured_clbits(circuit);
        let mut bits = vec![false; last + 1];
        for _ in 0..shots {
            state.sample_into(last, rng, &mut bits);
            for &(qubit, clbit) in &measurements {
                clbits[clbit] = bits[qubit];
            }
            if let Some(noise) = &self.noise {
                noise.misread(&mut clbits, &measured, rng);
            }
            record(&clbits);
        }
        Ok(state.report())
    }
}

impl Default for MpsBackend {
    fn default() -> Self {
        Self::with_max_qubits(1024)
    }
}

impl Backend for MpsBackend {
    fn name(&self) -> &str {
        "mps"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_qubits: self.max_qubits,
            mid_circuit_measurement: true,
            noise: true,
        }
    }

    fn run_shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        Ok(self.shot(circuit, rng)?.0)
    }

    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        self.run_shots_with_report(circuit, shots, rng, record)
            .map(|_| ())
    }
}
