//! Small dense complex linear algebra for the MPS backend: Householder QR and a
//! one-sided Jacobi SVD.
//!
//! Both are written here rather than taken from a crate so that results stay
//! identical on every CPU and thread count (see `docs/benchmarks/mps-backend-model.md`):
//! the arithmetic is plain `f64` (Rust never contracts `a * b + c` into a fused
//! multiply-add on its own), every sum runs in a fixed order set by the length alone
//! ([`LANES`]), and the AVX2 build of the loops rounds exactly like the scalar one.
//! The only threads are those of [`sweeps_blocked`], whose tasks share no data.
//!
//! Matrices are row-major `&[Complex64]` slices with explicit dimensions at the
//! interface. Inside, QR and Jacobi work on split columns: column-major, each column's
//! real parts followed by its imaginary parts, so the loops run over contiguous `f64`
//! and vectorise (`docs/benchmarks/mps-jacobi.md`).

use num_complex::Complex64;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Sweeps after which the Jacobi SVD stops even if some column pair is still above the
/// tolerance. Measured convergence takes 8–14 sweeps for matrices up to 128×128; the
/// cap only bounds the run time if rounding ever stalls a rotation.
const MAX_SWEEPS: usize = 60;

/// Smallest column count (of the taller orientation) for which the SVD runs Jacobi on
/// the triangular factor of a pivoted QR. Below it the QR and the extra products cost
/// more than the sweeps they save: measured on the MPS benchmark circuits, 4–8 is the
/// optimum (GHZ chains, whose splits are 4 × 2, ran 2.6× slower with 2), and 16 or
/// more loses up to 40 % on χ = 4–10 circuits (`docs/benchmarks/mps-speedup.md`).
const PRECONDITION_MIN_COLS: usize = 8;

/// Smallest column count of the matrix Jacobi rotates from which the sweeps run in
/// blocks on `rayon` threads ([`sweeps_blocked`]). Below it the cyclic order on one
/// thread is faster: it needs fewer sweeps, and a step has too little work for a
/// fork-join. Measured on the MPS benchmark: 64 is slower than one thread on QFT,
/// 128 gains about 1.3× on QFT-16, 192 less (`docs/benchmarks/mps-jacobi.md`).
const PARALLEL_MIN_COLS: usize = 128;

/// `A = Q R` for an `m × n` matrix, with `k = min(m, n)`: `Q` is `m × k` with
/// orthonormal columns, `R` is `k × n` upper triangular. Rank-deficient input is fine:
/// `Q` stays orthonormal and `R` gets zero rows.
pub(crate) struct Qr {
    pub q: Vec<Complex64>,
    pub r: Vec<Complex64>,
    pub k: usize,
}

/// Householder QR of the row-major `m × n` matrix `a`.
pub(crate) fn qr(a: &[Complex64], m: usize, n: usize) -> Qr {
    householder(a, m, n, None, crate::kernels::avx2_available())
}

/// Householder QR with column pivoting: `A P = Q R`, where column `j` of `A P` is
/// column `perm[j]` of `A`. Each step moves the remaining column of largest norm
/// (the first one on ties) to the front, so `|R_jj|` does not increase.
fn qr_pivoted(a: &[Complex64], m: usize, n: usize) -> (Qr, Vec<usize>) {
    let mut perm: Vec<usize> = (0..n).collect();
    let f = householder(a, m, n, Some(&mut perm), crate::kernels::avx2_available());
    (f, perm)
}

/// `‖x‖²` of `re + i·im` through the AVX2 build when `avx2` is set.
fn norm_sqr_parts(re: &[f64], im: &[f64], avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` is true only if the CPU reported AVX2 (`householder`).
        return unsafe { avx2::norm_sqr_parts(re, im) };
    }
    let _ = avx2;
    inner::norm_sqr_parts(re, im)
}

/// [`inner::reflect`] through the AVX2 build when `avx2` is set.
fn reflect(vr: &[f64], vi: &[f64], wr: &mut [f64], wi: &mut [f64], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` is true only if the CPU reported AVX2 (`householder`).
        unsafe { avx2::reflect(vr, vi, wr, wi) };
        return;
    }
    let _ = avx2;
    inner::reflect(vr, vi, wr, wi);
}

/// Householder QR on split columns: the matrix is held column-major with each
/// column's `m` real parts, then its `m` imaginary parts, so that every loop runs over
/// contiguous memory. `avx2` selects the AVX2 build (honoured only when the CPU has
/// it); both builds give bit-identical results.
fn householder(
    a: &[Complex64],
    m: usize,
    n: usize,
    mut perm: Option<&mut Vec<usize>>,
    avx2: bool,
) -> Qr {
    debug_assert_eq!(a.len(), m * n);
    let avx2 = avx2 && crate::kernels::avx2_available();
    let k = m.min(n);
    let mut w = vec![0.0; 2 * m * n];
    for i in 0..m {
        for c in 0..n {
            let z = a[i * n + c];
            w[c * 2 * m + i] = z.re;
            w[c * 2 * m + m + i] = z.im;
        }
    }
    // Rows j..m of column c, as (re, im).
    fn tail(w: &[f64], m: usize, c: usize, j: usize) -> (&[f64], &[f64]) {
        let col = &w[c * 2 * m..(c + 1) * 2 * m];
        (&col[j..m], &col[m + j..])
    }
    fn tail_mut(w: &mut [f64], m: usize, c: usize, j: usize) -> (&mut [f64], &mut [f64]) {
        let (re, im) = w[c * 2 * m..(c + 1) * 2 * m].split_at_mut(m);
        (&mut re[j..], &mut im[j..])
    }
    // Reflector j acts on rows j..m and is stored as a unit vector (re, im), or none
    // for H = I.
    let mut reflectors: Vec<Option<(Vec<f64>, Vec<f64>)>> = Vec::with_capacity(k);
    for j in 0..k {
        if let Some(perm) = perm.as_deref_mut() {
            let tail_norm = |c: usize| {
                let (re, im) = tail(&w, m, c, j);
                norm_sqr_parts(re, im, avx2)
            };
            let mut best = j;
            let mut best_norm = tail_norm(j);
            for c in j + 1..n {
                let x = tail_norm(c);
                if x > best_norm {
                    (best, best_norm) = (c, x);
                }
            }
            if best != j {
                let (lo, hi) = w.split_at_mut(best * 2 * m);
                lo[j * 2 * m..(j + 1) * 2 * m].swap_with_slice(&mut hi[..2 * m]);
                perm.swap(j, best);
            }
        }
        let (xr, xi) = tail(&w, m, j, j);
        let norm = norm_sqr_parts(xr, xi, avx2).sqrt();
        if norm == 0.0 {
            reflectors.push(None);
            continue;
        }
        let x0 = Complex64::new(xr[0], xi[0]);
        // alpha = -e^{i arg x0} ‖x‖ avoids cancellation in v0 = x0 - alpha.
        let phase = if x0.norm() == 0.0 {
            Complex64::new(1.0, 0.0)
        } else {
            x0 / x0.norm()
        };
        let alpha = -phase * norm;
        let (mut vr, mut vi) = (xr.to_vec(), xi.to_vec());
        vr[0] -= alpha.re;
        vi[0] -= alpha.im;
        let vnorm = norm_sqr_parts(&vr, &vi, avx2).sqrt();
        if vnorm == 0.0 {
            reflectors.push(None);
            continue;
        }
        for x in vr.iter_mut().chain(vi.iter_mut()) {
            *x /= vnorm;
        }
        // Apply H to the trailing columns j..n.
        for c in j..n {
            let (wr, wi) = tail_mut(&mut w, m, c, j);
            reflect(&vr, &vi, wr, wi, avx2);
        }
        reflectors.push(Some((vr, vi)));
    }
    let mut r = vec![ZERO; k * n];
    for c in 0..n {
        let col = &w[c * 2 * m..(c + 1) * 2 * m];
        for i in 0..k.min(c + 1) {
            r[i * n + c] = Complex64::new(col[i], col[m + i]);
        }
    }
    // Q = H_0 H_1 … H_{k-1} applied to the first k columns of the identity, also on
    // split columns.
    let mut q = vec![0.0; 2 * m * k];
    for c in 0..k {
        q[c * 2 * m + c] = 1.0;
    }
    for (j, h) in reflectors.iter().enumerate().rev() {
        let Some((vr, vi)) = h else { continue };
        for c in 0..k {
            let (wr, wi) = tail_mut(&mut q, m, c, j);
            reflect(vr, vi, wr, wi, avx2);
        }
    }
    let mut qm = vec![ZERO; m * k];
    for c in 0..k {
        let col = &q[c * 2 * m..(c + 1) * 2 * m];
        for i in 0..m {
            qm[i * k + c] = Complex64::new(col[i], col[m + i]);
        }
    }
    Qr { q: qm, r, k }
}

/// `A = U diag(s) V†` for an `m × n` matrix, with `k = min(m, n)`: `u` is `m × k` with
/// orthonormal columns (for nonzero `s`), `s` descending, `vh` is `k × n`.
pub(crate) struct Svd {
    pub u: Vec<Complex64>,
    pub s: Vec<f64>,
    pub vh: Vec<Complex64>,
    pub k: usize,
}

/// One-sided (Hestenes) Jacobi SVD of the row-major `m × n` matrix `a`.
///
/// For `m ≥ n` the columns of `A` are rotated in pairs until all are orthogonal to
/// `m · ε` relative; their norms are the singular values, the normalised columns `U`,
/// and the accumulated rotations `V`. Wide matrices are handled through `A†`. Jacobi
/// gets small singular values to high relative accuracy, which the truncation rule
/// reads. Matrices with two or more columns are first reduced by a pivoted QR (see
/// the body). An exactly zero singular value may get a zero `U` column and a zero `V†`
/// row; callers drop those values.
pub(crate) fn svd(a: &[Complex64], m: usize, n: usize) -> Svd {
    debug_assert_eq!(a.len(), m * n);
    if m < n {
        // A† = V S U†, so the SVD of A† gives A's factors with roles swapped.
        let at = adjoint(a, m, n);
        let t = svd(&at, n, m);
        return Svd {
            u: adjoint(&t.vh, t.k, m),
            s: t.s,
            vh: adjoint(&t.u, n, t.k),
            k: t.k,
        };
    }
    if n < PRECONDITION_MIN_COLS {
        return jacobi(a, m, n);
    }
    // QR preconditioning (Drmač–Veselić): A P = Q R with column pivoting, then Jacobi
    // on the n × n matrix R† = U₁ S V₁†. So R = V₁ S U₁† and A = (Q V₁) S (P U₁)†.
    // The pivoted R† is already close to having orthogonal columns, so Jacobi needs far
    // fewer sweeps, and it works on n rows instead of m.
    let (f, perm) = qr_pivoted(a, m, n);
    let t = jacobi(&adjoint(&f.r, n, n), n, n);
    let v1 = adjoint(&t.vh, n, n);
    let mut u = vec![ZERO; m * n];
    for i in 0..m {
        let row = &mut u[i * n..(i + 1) * n];
        for l in 0..n {
            let x = f.q[i * n + l];
            for (o, y) in row.iter_mut().zip(&v1[l * n..(l + 1) * n]) {
                *o += x * y;
            }
        }
    }
    // Row r of (P U₁)† is the conjugate of column r of U₁, with entry j landing on
    // column perm[j] of A.
    let mut vh = vec![ZERO; n * n];
    for r in 0..n {
        for (j, &c) in perm.iter().enumerate() {
            vh[r * n + c] = t.u[j * n + r].conj();
        }
    }
    Svd {
        u,
        s: t.s,
        vh,
        k: n,
    }
}

/// One-sided Jacobi SVD of the row-major `m × n` matrix `a`, `m ≥ n`, without
/// preconditioning, with the AVX2 build of the sweeps where the CPU has it.
fn jacobi(a: &[Complex64], m: usize, n: usize) -> Svd {
    jacobi_with(a, m, n, crate::kernels::avx2_available())
}

/// [`jacobi`] with the AVX2 build chosen by `avx2` (only honoured when the CPU has it).
/// Both builds give bit-identical results.
fn jacobi_with(a: &[Complex64], m: usize, n: usize, avx2: bool) -> Svd {
    debug_assert!(m >= n);
    let avx2 = avx2 && crate::kernels::avx2_available();
    // Work column-major with real and imaginary parts apart, so that the loops are
    // plain element-wise `f64` arithmetic: column c of A is w[c * 2m .. (c + 1) * 2m],
    // its m real parts first, then its m imaginary parts.
    let mut w = vec![0.0; 2 * m * n];
    for i in 0..m {
        for c in 0..n {
            let z = a[i * n + c];
            w[c * 2 * m + i] = z.re;
            w[c * 2 * m + m + i] = z.im;
        }
    }
    // V the same way (n × n), starting at the identity.
    let mut v = vec![0.0; 2 * n * n];
    for c in 0..n {
        v[c * 2 * n + c] = 1.0;
    }
    let tol = (m as f64) * f64::EPSILON;
    if n >= PARALLEL_MIN_COLS {
        sweeps_blocked(&mut w, &mut v, m, n, tol, avx2);
    } else {
        sweeps_cyclic(&mut w, &mut v, m, n, tol, avx2);
    }
    let norms: Vec<f64> = w
        .chunks_exact(2 * m)
        .map(|c| inner::norm_sqr(c).sqrt())
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    // Stable sort, descending, so ties keep column order and results are reproducible.
    order.sort_by(|&x, &y| norms[y].total_cmp(&norms[x]));
    let k = n;
    let mut u = vec![ZERO; m * k];
    let mut vh = vec![ZERO; k * n];
    let mut s = Vec::with_capacity(k);
    for (dst, &src) in order.iter().enumerate() {
        let sigma = norms[src];
        s.push(sigma);
        let col = &w[src * 2 * m..(src + 1) * 2 * m];
        if sigma > 0.0 {
            for i in 0..m {
                u[i * k + dst] = Complex64::new(col[i] / sigma, col[m + i] / sigma);
            }
        }
        // Row dst of V† is the conjugate of column src of V.
        let vc = &v[src * 2 * n..(src + 1) * 2 * n];
        for c in 0..n {
            vh[dst * n + c] = Complex64::new(vc[c], -vc[n + c]);
        }
    }
    Svd { u, s, vh, k }
}

/// Cyclic-by-rows sweeps: pairs `(0, 1), (0, 2), …, (n − 2, n − 1)`, one after the
/// other. Squared column norms are exact at the start of each sweep.
fn sweeps_cyclic(w: &mut [f64], v: &mut [f64], m: usize, n: usize, tol: f64, avx2: bool) {
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        let mut d: Vec<f64> = w.chunks_exact(2 * m).map(inner::norm_sqr).collect();
        for i in 0..n.saturating_sub(1) {
            for j in i + 1..n {
                let (wi, wj) = column_pair(w, 2 * m, i, j);
                let (vi, vj) = column_pair(v, 2 * n, i, j);
                let (mut di, mut dj) = (d[i], d[j]);
                if rotate_pair(wi, wj, vi, vj, &mut di, &mut dj, tol, avx2) {
                    rotated = true;
                    (d[i], d[j]) = (di, dj);
                }
            }
        }
        if !rotated {
            break;
        }
    }
}

/// Columns per block of [`sweeps_blocked`]: the block pairs of one step become tasks
/// of `BLOCK_COLS²` column pairs, enough work to amortise a fork-join.
const BLOCK_COLS: usize = 8;

/// The columns, `V` columns and cached squared norms of one block.
struct Block<'a> {
    w: &'a mut [f64],
    v: &'a mut [f64],
    d: &'a mut [f64],
}

/// One task of a [`sweeps_blocked`] step: a block and its partner (the higher-indexed
/// one), or a block without a partner when the block count is odd.
struct Task<'a> {
    lo: Block<'a>,
    hi: Option<Block<'a>>,
    rotated: bool,
}

/// Block round-robin sweeps. Columns form blocks of [`BLOCK_COLS`] (the last may be
/// shorter); a sweep has `B − 1` steps (`B` blocks, rounded up to even), and each
/// step pairs every block with another one by the circle method (block 0 stays, the
/// others shift by one per step). A task rotates every column of its lower block
/// against every column of its upper block, in cyclic order; in the first step it
/// first rotates the pairs inside each of its blocks. So every column pair is visited
/// once per sweep.
///
/// The tasks of one step touch different columns, so `rayon` runs them on any number
/// of threads; each task is sequential, and its result does not depend on which
/// thread runs it or when. The order depends only on `n`, never on the thread count.
fn sweeps_blocked(w: &mut [f64], v: &mut [f64], m: usize, n: usize, tol: f64, avx2: bool) {
    use rayon::prelude::*;
    let blocks = n.div_ceil(BLOCK_COLS);
    let players = blocks + blocks % 2;
    let mut slots: Vec<usize> = (0..players).collect();
    for _ in 0..MAX_SWEEPS {
        let mut rotated = false;
        let mut d: Vec<f64> = w.chunks_exact(2 * m).map(inner::norm_sqr).collect();
        for step in 0..players - 1 {
            let mut parts: Vec<Option<Block>> = w
                .chunks_mut(BLOCK_COLS * 2 * m)
                .zip(v.chunks_mut(BLOCK_COLS * 2 * n))
                .zip(d.chunks_mut(BLOCK_COLS))
                .map(|((w, v), d)| Some(Block { w, v, d }))
                .collect();
            let mut take = |b: usize| {
                parts[b]
                    .take()
                    // The circle method puts every block in exactly one task per step.
                    .expect("each block is in one task per step")
            };
            let mut tasks: Vec<Task> = Vec::with_capacity(players / 2);
            for k in 0..players / 2 {
                let (x, y) = (slots[k], slots[players - 1 - k]);
                let (lo, hi) = (x.min(y), x.max(y));
                if hi < blocks {
                    let lo = take(lo);
                    tasks.push(Task {
                        lo,
                        hi: Some(take(hi)),
                        rotated: false,
                    });
                } else if step == 0 {
                    // The block whose partner is the padding still needs its inner
                    // pairs once per sweep.
                    tasks.push(Task {
                        lo: take(lo),
                        hi: None,
                        rotated: false,
                    });
                }
            }
            let first = step == 0;
            tasks
                .par_iter_mut()
                .for_each(|t| t.rotated = run_task(t, m, n, tol, first, avx2));
            rotated |= tasks.iter().any(|t| t.rotated);
            slots[1..].rotate_right(1);
        }
        if !rotated {
            break;
        }
    }
}

/// The column pairs of one [`sweeps_blocked`] task, in a fixed order; true if any
/// pair rotated.
fn run_task(t: &mut Task, m: usize, n: usize, tol: f64, first: bool, avx2: bool) -> bool {
    let (cw, cv) = (2 * m, 2 * n);
    let mut rotated = false;
    if first {
        for b in std::iter::once(&mut t.lo).chain(t.hi.as_mut()) {
            let k = b.d.len();
            for i in 0..k {
                for j in i + 1..k {
                    let (wi, wj) = column_pair(b.w, cw, i, j);
                    let (vi, vj) = column_pair(b.v, cv, i, j);
                    let (mut di, mut dj) = (b.d[i], b.d[j]);
                    if rotate_pair(wi, wj, vi, vj, &mut di, &mut dj, tol, avx2) {
                        rotated = true;
                        (b.d[i], b.d[j]) = (di, dj);
                    }
                }
            }
        }
    }
    if let Some(hi) = t.hi.as_mut() {
        let lo = &mut t.lo;
        for i in 0..lo.d.len() {
            for j in 0..hi.d.len() {
                let (mut di, mut dj) = (lo.d[i], hi.d[j]);
                if rotate_pair(
                    &mut lo.w[i * cw..(i + 1) * cw],
                    &mut hi.w[j * cw..(j + 1) * cw],
                    &mut lo.v[i * cv..(i + 1) * cv],
                    &mut hi.v[j * cv..(j + 1) * cv],
                    &mut di,
                    &mut dj,
                    tol,
                    avx2,
                ) {
                    rotated = true;
                    (lo.d[i], hi.d[j]) = (di, dj);
                }
            }
        }
    }
    rotated
}

/// [`inner::rotate_pair`] in the AVX2 build when `avx2` is set. The kernel is called
/// once per pair rather than inlined into the sweep loops: measured, the inlined
/// AVX2 sweep ran at half the speed.
#[allow(clippy::too_many_arguments)]
fn rotate_pair(
    wi: &mut [f64],
    wj: &mut [f64],
    vi: &mut [f64],
    vj: &mut [f64],
    di: &mut f64,
    dj: &mut f64,
    tol: f64,
    avx2: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` is true only if the CPU reported AVX2 (`jacobi_with`).
        return unsafe { avx2::rotate_pair(wi, wj, vi, vj, di, dj, tol) };
    }
    let _ = avx2;
    inner::rotate_pair(wi, wj, vi, vj, di, dj, tol)
}

/// Partial sums an inner product keeps: element `e` goes to sum `e mod LANES`, and the
/// sums are added pairwise, `((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))`. The
/// order depends on the length alone, so it is the same on every CPU, build and thread
/// count. Independent sums let the CPU overlap additions that one running sum would
/// serialise, and fill whole vector registers.
const LANES: usize = 8;

/// The arithmetic loops on split columns (`m` real parts, then `m` imaginary parts),
/// written once. `#[inline(always)]` makes every caller, including the
/// `#[target_feature]` wrappers in `avx2`, compile its own copy.
mod inner {
    use super::LANES;

    #[inline(always)]
    fn add_lanes(s: [f64; LANES]) -> f64 {
        ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
    }

    /// `‖x‖²` of a split column, in the fixed order of [`LANES`].
    #[inline(always)]
    pub(super) fn norm_sqr(x: &[f64]) -> f64 {
        let (re, im) = x.split_at(x.len() / 2);
        norm_sqr_parts(re, im)
    }

    /// `‖x‖²` of `x = re + i·im`, in the fixed order of [`LANES`].
    #[inline(always)]
    pub(super) fn norm_sqr_parts(re: &[f64], im: &[f64]) -> f64 {
        let mut acc = [0.0; LANES];
        let ((rs, rr), (is, ir)) = (re.as_chunks::<LANES>(), im.as_chunks::<LANES>());
        for (r, i) in rs.iter().zip(is) {
            for l in 0..LANES {
                acc[l] += r[l] * r[l] + i[l] * i[l];
            }
        }
        for (l, (r, i)) in rr.iter().zip(ir).enumerate() {
            acc[l] += r * r + i * i;
        }
        add_lanes(acc)
    }

    /// `x† y` of two split columns, in the fixed order of [`LANES`].
    #[inline(always)]
    pub(super) fn dot(x: &[f64], y: &[f64]) -> (f64, f64) {
        let (xr, xi) = x.split_at(x.len() / 2);
        let (yr, yi) = y.split_at(y.len() / 2);
        dot_parts(xr, xi, yr, yi)
    }

    /// `x† y` in the fixed order of [`LANES`]: `Re = Σ xr yr + xi yi`,
    /// `Im = Σ xr yi − xi yr`.
    #[inline(always)]
    pub(super) fn dot_parts(xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64]) -> (f64, f64) {
        let m = xr.len();
        let (xi, yr, yi) = (&xi[..m], &yr[..m], &yi[..m]);
        let mut sr = [0.0; LANES];
        let mut si = [0.0; LANES];
        let chunks = m / LANES * LANES;
        for c in (0..chunks).step_by(LANES) {
            let (a, b) = (&xr[c..c + LANES], &xi[c..c + LANES]);
            let (p, q) = (&yr[c..c + LANES], &yi[c..c + LANES]);
            for l in 0..LANES {
                sr[l] += a[l] * p[l] + b[l] * q[l];
                si[l] += a[l] * q[l] - b[l] * p[l];
            }
        }
        for (l, e) in (chunks..m).enumerate() {
            sr[l] += xr[e] * yr[e] + xi[e] * yi[e];
            si[l] += xr[e] * yi[e] - xi[e] * yr[e];
        }
        (add_lanes(sr), add_lanes(si))
    }

    /// Applies the Householder reflector `H = I − 2 v v†` (`v` a unit vector) to `w`:
    /// `w ← w − v (2 v† w)`, with `v† w` in the fixed order of [`LANES`].
    #[inline(always)]
    pub(super) fn reflect(vr: &[f64], vi: &[f64], wr: &mut [f64], wi: &mut [f64]) {
        let (dr, di) = dot_parts(vr, vi, wr, wi);
        let (sr, si) = (dr * 2.0, di * 2.0);
        let m = vr.len();
        let (vi, wr, wi) = (&vi[..m], &mut wr[..m], &mut wi[..m]);
        for e in 0..m {
            wr[e] -= vr[e] * sr - vi[e] * si;
            wi[e] -= vr[e] * si + vi[e] * sr;
        }
    }

    /// `x ← c x − a y`, `y ← b x + c y` for split columns, with `a = φ̄ s`, `b = φ s`
    /// given as (re, im). Element-wise, so any vector width gives the same bits.
    #[inline(always)]
    fn rotate(x: &mut [f64], y: &mut [f64], c: f64, a: (f64, f64), b: (f64, f64)) {
        let m = x.len() / 2;
        let (xr, xi) = x.split_at_mut(m);
        let (yr, yi) = y.split_at_mut(m);
        let ((ar, ai), (br, bi)) = (a, b);
        for (((xr, xi), yr), yi) in xr
            .iter_mut()
            .zip(xi.iter_mut())
            .zip(yr.iter_mut())
            .zip(yi.iter_mut())
        {
            let (pr, pi, qr, qi) = (*xr, *xi, *yr, *yi);
            *xr = pr * c - (ar * qr - ai * qi);
            *xi = pi * c - (ar * qi + ai * qr);
            *yr = (br * pr - bi * pi) + qr * c;
            *yi = (br * pi + bi * pr) + qi * c;
        }
    }

    /// One Jacobi rotation of the split columns `w_i`, `w_j` (and of `V`'s `v_i`,
    /// `v_j`) that zeroes `w_i† w_j`; `di`, `dj` are their cached squared norms, updated
    /// in closed form (`‖w_i‖² − t·g`, `‖w_j‖² + t·g`). Returns false, and changes
    /// nothing, when the pair is already orthogonal to `tol` relative.
    #[inline(always)]
    pub(super) fn rotate_pair(
        wi: &mut [f64],
        wj: &mut [f64],
        vi: &mut [f64],
        vj: &mut [f64],
        di: &mut f64,
        dj: &mut f64,
        tol: f64,
    ) -> bool {
        let (alpha, beta) = (*di, *dj);
        let (gr, gi) = dot(wi, wj);
        let g = gr.hypot(gi);
        if g == 0.0 || g <= tol * (alpha * beta).sqrt() {
            return false;
        }
        let (pr, pi) = (gr / g, gi / g);
        let zeta = (beta - alpha) / (2.0 * g);
        let t = if zeta == 0.0 {
            1.0
        } else {
            zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = c * t;
        let (a, b) = ((pr * s, -pi * s), (pr * s, pi * s));
        rotate(wi, wj, c, a, b);
        rotate(vi, vj, c, a, b);
        *di = (alpha - t * g).max(0.0);
        *dj = beta + t * g;
        true
    }
}

/// AVX2 builds of the `inner` loops (no FMA, so rounding matches the scalar build).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::inner;

    #[target_feature(enable = "avx2")]
    pub(super) fn norm_sqr_parts(re: &[f64], im: &[f64]) -> f64 {
        inner::norm_sqr_parts(re, im)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn reflect(vr: &[f64], vi: &[f64], wr: &mut [f64], wi: &mut [f64]) {
        inner::reflect(vr, vi, wr, wi);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rotate_pair(
        wi: &mut [f64],
        wj: &mut [f64],
        vi: &mut [f64],
        vj: &mut [f64],
        di: &mut f64,
        dj: &mut f64,
        tol: f64,
    ) -> bool {
        inner::rotate_pair(wi, wj, vi, vj, di, dj, tol)
    }
}

/// Columns `i < j` (each `len` long) of the column-major `w`, both mutable.
fn column_pair(w: &mut [f64], len: usize, i: usize, j: usize) -> (&mut [f64], &mut [f64]) {
    let (lo, hi) = w.split_at_mut(j * len);
    (&mut lo[i * len..(i + 1) * len], &mut hi[..len])
}

/// The conjugate transpose of the row-major `m × n` matrix `a` (an `n × m` matrix).
pub(crate) fn adjoint(a: &[Complex64], m: usize, n: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; m * n];
    for i in 0..m {
        for c in 0..n {
            out[c * m + i] = a[i * n + c].conj();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{RandomSource, SeededRng};

    fn random(m: usize, n: usize, rng: &mut SeededRng) -> Vec<Complex64> {
        (0..m * n)
            .map(|_| Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect()
    }

    fn matmul(a: &[Complex64], b: &[Complex64], m: usize, k: usize, n: usize) -> Vec<Complex64> {
        let mut out = vec![ZERO; m * n];
        for i in 0..m {
            for l in 0..k {
                for c in 0..n {
                    out[i * n + c] += a[i * k + l] * b[l * n + c];
                }
            }
        }
        out
    }

    fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).norm())
            .fold(0.0, f64::max)
    }

    /// `‖X† X − I‖_max` for the `m × k` matrix `x`.
    fn orthonormality_error(x: &[Complex64], m: usize, k: usize) -> f64 {
        let gram = matmul(&adjoint(x, m, k), x, k, m, k);
        let mut worst: f64 = 0.0;
        for i in 0..k {
            for c in 0..k {
                let want = if i == c { 1.0 } else { 0.0 };
                worst = worst.max((gram[i * k + c] - want).norm());
            }
        }
        worst
    }

    const SHAPES: [(usize, usize); 7] = [(1, 1), (2, 2), (4, 2), (2, 4), (8, 8), (16, 6), (6, 16)];

    #[test]
    fn qr_reconstructs_with_orthonormal_q_and_triangular_r() {
        let mut rng = SeededRng::new(1);
        for (m, n) in SHAPES {
            let a = random(m, n, &mut rng);
            let f = qr(&a, m, n);
            assert!(
                max_diff(&matmul(&f.q, &f.r, m, f.k, n), &a) < 1e-13,
                "{m}x{n}"
            );
            assert!(orthonormality_error(&f.q, m, f.k) < 1e-13, "{m}x{n}");
            for i in 0..f.k {
                for c in 0..i.min(n) {
                    assert_eq!(f.r[i * n + c], ZERO, "R not triangular at {m}x{n}");
                }
            }
        }
    }

    #[test]
    fn qr_keeps_q_orthonormal_for_rank_deficient_input() {
        // Two identical columns and a zero column.
        let mut rng = SeededRng::new(2);
        let col = random(4, 1, &mut rng);
        let mut a = vec![ZERO; 4 * 3];
        for i in 0..4 {
            a[i * 3] = col[i];
            a[i * 3 + 1] = col[i];
        }
        let f = qr(&a, 4, 3);
        assert!(max_diff(&matmul(&f.q, &f.r, 4, 3, 3), &a) < 1e-13);
        assert!(orthonormality_error(&f.q, 4, 3) < 1e-13);
    }

    #[test]
    fn pivoted_qr_reconstructs_the_permuted_matrix_with_decreasing_diagonal() {
        let mut rng = SeededRng::new(6);
        for (m, n) in SHAPES {
            let a = random(m, n, &mut rng);
            let (f, perm) = qr_pivoted(&a, m, n);
            let qr = matmul(&f.q, &f.r, m, f.k, n);
            for i in 0..m {
                for (j, &c) in perm.iter().enumerate() {
                    assert!((qr[i * n + j] - a[i * n + c]).norm() < 1e-13, "{m}x{n}");
                }
            }
            assert!(orthonormality_error(&f.q, m, f.k) < 1e-13, "{m}x{n}");
            let diag: Vec<f64> = (0..f.k).map(|i| f.r[i * n + i].norm()).collect();
            assert!(
                diag.windows(2).all(|w| w[0] >= w[1] * (1.0 - 1e-12)),
                "{m}x{n}: {diag:?}"
            );
        }
    }

    #[test]
    fn svd_keeps_graded_singular_values_to_high_relative_accuracy() {
        // U diag(1, 1e-2, …, 1e-14) V† with random unitaries from QR (8 columns, so the
        // preconditioned path): every value comes back to within rounding of the input
        // (~1e-16 absolute), as the truncation rule needs.
        let mut rng = SeededRng::new(7);
        let (m, n) = (16, 8);
        let u = qr(&random(m, n, &mut rng), m, n).q;
        let v = qr(&random(n, n, &mut rng), n, n).q;
        let want: Vec<f64> = (0..n).map(|i| 10f64.powi(-2 * i as i32)).collect();
        let mut us = u.clone();
        for i in 0..m {
            for c in 0..n {
                us[i * n + c] *= want[c];
            }
        }
        let a = matmul(&us, &adjoint(&v, n, n), m, n, n);
        let f = svd(&a, m, n);
        for (got, want) in f.s.iter().zip(&want) {
            // Absolute error at the scale of the largest value, ~1e-16.
            assert!(
                (got - want).abs() < 1e-14 * want + 1e-15,
                "{got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn svd_of_rank_deficient_matrices_reconstructs() {
        let mut rng = SeededRng::new(8);
        // 12 × 9 of rank 2: the 2-site splits of a low-entanglement state look like this.
        let a = matmul(&random(12, 2, &mut rng), &random(2, 9, &mut rng), 12, 2, 9);
        for (m, n, a) in [(12, 9, a.clone()), (9, 12, adjoint(&a, 12, 9))] {
            let f = svd(&a, m, n);
            let mut us = f.u.clone();
            for i in 0..m {
                for c in 0..f.k {
                    us[i * f.k + c] *= f.s[c];
                }
            }
            assert!(
                max_diff(&matmul(&us, &f.vh, m, f.k, n), &a) < 1e-13,
                "{m}x{n}"
            );
            assert!(f.s[2] < 1e-14 * f.s[0], "{m}x{n}: {:?}", f.s);
            // The two kept columns of U and rows of V† are orthonormal.
            let u2: Vec<Complex64> = (0..m)
                .flat_map(|i| f.u[i * f.k..i * f.k + 2].to_vec())
                .collect();
            assert!(orthonormality_error(&u2, m, 2) < 1e-13, "{m}x{n}");
            let v2 = adjoint(&f.vh[..2 * n], 2, n);
            assert!(orthonormality_error(&v2, n, 2) < 1e-13, "{m}x{n}");
        }
    }

    #[test]
    fn svd_reconstructs_with_descending_values_and_orthonormal_factors() {
        let mut rng = SeededRng::new(3);
        for (m, n) in SHAPES {
            let a = random(m, n, &mut rng);
            let f = svd(&a, m, n);
            let mut us = f.u.clone();
            for i in 0..m {
                for c in 0..f.k {
                    us[i * f.k + c] *= f.s[c];
                }
            }
            assert!(
                max_diff(&matmul(&us, &f.vh, m, f.k, n), &a) < 1e-13,
                "{m}x{n}"
            );
            assert!(orthonormality_error(&f.u, m, f.k) < 1e-13, "{m}x{n}");
            let v = adjoint(&f.vh, f.k, n);
            assert!(orthonormality_error(&v, n, f.k) < 1e-13, "{m}x{n}");
            assert!(f.s.windows(2).all(|w| w[0] >= w[1]), "{m}x{n} not sorted");
        }
    }

    #[test]
    fn svd_finds_known_singular_values() {
        // diag(3, 2e-9, 1) with a unitary mixing of rows: values 3, 1, 2e-9.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let i = Complex64::new(0.0, 1.0);
        let u = [
            h.into(),
            (h * i),
            ZERO,
            (h * i),
            h.into(),
            ZERO,
            ZERO,
            ZERO,
            1.0.into(),
        ];
        let d = [
            Complex64::new(3.0, 0.0),
            ZERO,
            ZERO,
            ZERO,
            Complex64::new(2e-9, 0.0),
            ZERO,
            ZERO,
            ZERO,
            Complex64::new(1.0, 0.0),
        ];
        let a = matmul(&u, &d, 3, 3, 3);
        let f = svd(&a, 3, 3);
        let want = [3.0, 1.0, 2e-9];
        for (got, want) in f.s.iter().zip(want) {
            assert!(
                (got - want).abs() <= 1e-15 * 3.0 + 1e-12 * want,
                "{got} vs {want}"
            );
        }
        // Small values to high relative accuracy.
        assert!((f.s[2] - 2e-9).abs() < 1e-20);
    }

    #[test]
    fn svd_of_zero_and_rank_one_matrices() {
        let f = svd(&[ZERO; 6], 3, 2);
        assert_eq!(f.s, vec![0.0, 0.0]);
        let mut rng = SeededRng::new(4);
        let x = random(4, 1, &mut rng);
        let y = random(1, 3, &mut rng);
        let a = matmul(&x, &y, 4, 1, 3);
        let f = svd(&a, 4, 3);
        let norm = |v: &[Complex64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!((f.s[0] - norm(&x) * norm(&y)).abs() < 1e-14);
        assert!(f.s[1] < 1e-15 && f.s[2] < 1e-15);
    }

    #[test]
    fn svd_is_bitwise_reproducible() {
        let mut rng = SeededRng::new(5);
        let a = random(12, 9, &mut rng);
        let (f, g) = (svd(&a, 12, 9), svd(&a, 12, 9));
        assert_eq!(f.s, g.s);
        assert_eq!(f.u, g.u);
        assert_eq!(f.vh, g.vh);
    }

    /// Shapes whose Jacobi stage takes the blocked parallel path: an even block count,
    /// and odd ones (a block without a partner in every step) with a short last block.
    const BLOCKED_SHAPES: [(usize, usize); 3] = [(128, 128), (150, 131), (131, 150)];

    #[test]
    fn blocked_svd_reconstructs_with_orthonormal_factors() {
        assert!(BLOCKED_SHAPES
            .iter()
            .all(|&(m, n)| m.min(n) >= PARALLEL_MIN_COLS));
        let mut rng = SeededRng::new(9);
        for (m, n) in BLOCKED_SHAPES {
            let a = random(m, n, &mut rng);
            let f = svd(&a, m, n);
            let k = f.k;
            assert!(f.s.windows(2).all(|w| w[0] >= w[1]), "{m}×{n}: not sorted");
            let mut us = f.u.clone();
            for i in 0..m {
                for c in 0..k {
                    us[i * k + c] *= f.s[c];
                }
            }
            let back = matmul(&us, &f.vh, m, k, n);
            assert!(max_diff(&back, &a) < 1e-12, "{m}×{n}: reconstruction");
            assert!(orthonormality_error(&f.u, m, k) < 1e-12, "{m}×{n}: U");
            assert!(
                orthonormality_error(&adjoint(&f.vh, k, n), n, k) < 1e-12,
                "{m}×{n}: V"
            );
        }
    }

    #[test]
    fn blocked_svd_is_bitwise_independent_of_the_thread_count() {
        let run = |threads: usize, a: &[Complex64], m: usize, n: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| svd(a, m, n))
        };
        let mut rng = SeededRng::new(10);
        for (m, n) in BLOCKED_SHAPES {
            let a = random(m, n, &mut rng);
            let one = run(1, &a, m, n);
            for threads in [2, 3, 8] {
                let f = run(threads, &a, m, n);
                assert_eq!(f.s, one.s, "{m}×{n}, {threads} threads: s");
                assert_eq!(f.u, one.u, "{m}×{n}, {threads} threads: U");
                assert_eq!(f.vh, one.vh, "{m}×{n}, {threads} threads: V†");
            }
        }
    }

    #[test]
    fn avx2_and_scalar_sweeps_give_identical_bits() {
        if !crate::kernels::avx2_available() {
            eprintln!("skipped: the CPU has no AVX2");
            return;
        }
        let mut rng = SeededRng::new(11);
        let shapes = SHAPES.iter().chain(&BLOCKED_SHAPES);
        for &(m, n) in shapes.filter(|(m, n)| m >= n) {
            let a = random(m, n, &mut rng);
            let (f, g) = (jacobi_with(&a, m, n, true), jacobi_with(&a, m, n, false));
            assert_eq!(f.s, g.s, "{m}×{n}: s");
            assert_eq!(f.u, g.u, "{m}×{n}: U");
            assert_eq!(f.vh, g.vh, "{m}×{n}: V†");
        }
    }

    #[test]
    fn avx2_and_scalar_qr_give_identical_bits() {
        if !crate::kernels::avx2_available() {
            eprintln!("skipped: the CPU has no AVX2");
            return;
        }
        let mut rng = SeededRng::new(13);
        for &(m, n) in SHAPES.iter().chain(&BLOCKED_SHAPES) {
            let a = random(m, n, &mut rng);
            for pivot in [false, true] {
                let (mut p, mut q) = ((0..n).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>());
                let f = householder(&a, m, n, pivot.then_some(&mut p), true);
                let g = householder(&a, m, n, pivot.then_some(&mut q), false);
                assert_eq!(f.q, g.q, "{m}×{n}, pivot {pivot}: Q");
                assert_eq!(f.r, g.r, "{m}×{n}, pivot {pivot}: R");
                assert_eq!(p, q, "{m}×{n}: permutation");
            }
        }
    }

    /// `(re, im)` of `x` as a split column.
    fn split(x: &[Complex64]) -> Vec<f64> {
        x.iter()
            .map(|z| z.re)
            .chain(x.iter().map(|z| z.im))
            .collect()
    }

    #[test]
    fn fixed_order_sums_match_a_running_sum_to_rounding() {
        let mut rng = SeededRng::new(12);
        for len in [0, 1, 3, 7, 8, 9, 15, 16, 33] {
            let (x, y) = (random(len, 1, &mut rng), random(len, 1, &mut rng));
            let want: Complex64 = x.iter().zip(&y).map(|(a, b)| a.conj() * b).sum();
            let (re, im) = inner::dot(&split(&x), &split(&y));
            assert!(
                (Complex64::new(re, im) - want).norm() < 1e-14,
                "dot, length {len}"
            );
            let want: f64 = x.iter().map(|a| a.norm_sqr()).sum();
            assert!(
                (inner::norm_sqr(&split(&x)) - want).abs() < 1e-14,
                "norm, length {len}"
            );
        }
    }

    #[test]
    fn sums_use_the_documented_lane_order() {
        // Element e goes to lane e mod 8 and the lanes are added pairwise. Lane 0
        // holds 1e16, lane 1 holds 1 + 0.5 (element 9 is in the tail), lane 4 −1e16
        // and lane 5 1. Pairwise: (1e16 + 1.5) + (−1e16 + 1) rounds to
        // (1e16 + 2) + (−1e16) = 2. A running sum gives 1.5, a left-to-right sum of
        // the lanes 3.
        let mut x = [0.0; 10];
        (x[0], x[1], x[4], x[5], x[9]) = (1e16, 1.0, -1e16, 1.0, 0.5);
        let ones: Vec<Complex64> = vec![Complex64::new(1.0, 0.0); 10];
        let xs: Vec<Complex64> = x.iter().map(|&r| Complex64::new(r, 0.0)).collect();
        assert_eq!(inner::dot(&split(&ones), &split(&xs)), (2.0, 0.0));
        let ys: Vec<Complex64> = x.iter().map(|&r| Complex64::new(0.0, r)).collect();
        assert_eq!(inner::dot(&split(&ones), &split(&ys)), (0.0, 2.0));
    }
}
