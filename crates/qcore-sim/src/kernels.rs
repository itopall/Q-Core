//! State-vector kernels.
//!
//! Every kernel works on aligned block pairs: for the highest qubit `h` an op
//! touches, the vector splits into chunks of `2·2^h` amplitudes whose lower half has
//! bit `h` clear (`lo`) and upper half has it set (`hi`). Each half is cut into
//! blocks of equal size `B` (a power of two dividing `2^h`, and a multiple of
//! `2·2^l` for the op's lower qubit `l`), so `lo[k]` and `hi[k]` differ only in bit
//! `h` and the bit pattern of `l` repeats identically inside every block.
//!
//! This keeps inner loops branch-free and lets `rayon` hand disjoint block pairs to
//! threads without `unsafe`. Every amplitude gets exactly the same arithmetic in the
//! sequential and the parallel path, so results do not depend on the thread count.
//!
//! The arithmetic loops (`inner`) are also compiled a second time with AVX2 enabled
//! and chosen at run time. FMA stays off: separate vector multiplies and adds round
//! exactly like the scalar code, so both builds give bit-identical results on every CPU.

use crate::gates::Mat2;
use num_complex::Complex64;
use rayon::prelude::*;

/// Preferred block length (amplitudes): 64 KiB of `Complex64`.
const BLOCK: usize = 1 << 12;

type C = Complex64;

/// Row-major 4×4 matrix on two qubits; basis index = bit(q0) + 2·bit(q1).
pub(crate) type Mat4 = [[C; 4]; 4];

/// How a kernel runs: across threads or not, and with the AVX2 build of the loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Exec {
    pub parallel: bool,
    /// True only when the CPU reports AVX2 (checked once in [`Exec::new`]).
    avx2: bool,
}

impl Exec {
    pub(crate) fn new(parallel: bool, simd: bool) -> Self {
        Exec {
            parallel,
            avx2: simd && avx2_available(),
        }
    }

    /// The same settings without threads (used inside a cache-blocking chunk).
    pub(crate) fn sequential(self) -> Self {
        Exec {
            parallel: false,
            ..self
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn avx2_available() -> bool {
    false
}

/// The arithmetic loops, written once. `#[inline(always)]` makes every caller,
/// including the `#[target_feature]` wrappers below, compile its own copy.
mod inner {
    use super::{Mat4, C};
    use crate::gates::Mat2;

    #[inline(always)]
    pub(super) fn mat2(lo: &mut [C], hi: &mut [C], m: &Mat2) {
        let [[m00, m01], [m10, m11]] = *m;
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = m00 * x + m01 * y;
            *b = m10 * x + m11 * y;
        }
    }

    #[inline(always)]
    pub(super) fn scale(x: &mut [C], d: C) {
        x.iter_mut().for_each(|a| *a *= d);
    }

    #[inline(always)]
    pub(super) fn mat4(x0: &mut [C], x1: &mut [C], x2: &mut [C], x3: &mut [C], m: &Mat4) {
        for (((a, b), c), d) in x0
            .iter_mut()
            .zip(x1.iter_mut())
            .zip(x2.iter_mut())
            .zip(x3.iter_mut())
        {
            let v = [*a, *b, *c, *d];
            let row = |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
            *a = row(0);
            *b = row(1);
            *c = row(2);
            *d = row(3);
        }
    }
}

/// AVX2 builds of the `inner` loops (no FMA, so rounding matches the scalar build).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{inner, Mat4, C};
    use crate::gates::Mat2;

    #[target_feature(enable = "avx2")]
    pub(super) fn mat2(lo: &mut [C], hi: &mut [C], m: &Mat2) {
        inner::mat2(lo, hi, m);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn scale(x: &mut [C], d: C) {
        inner::scale(x, d);
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn mat4(x0: &mut [C], x1: &mut [C], x2: &mut [C], x3: &mut [C], m: &Mat4) {
        inner::mat4(x0, x1, x2, x3, m);
    }
}

fn mat2(e: Exec, lo: &mut [C], hi: &mut [C], m: &Mat2) {
    #[cfg(target_arch = "x86_64")]
    if e.avx2 {
        // SAFETY: `e.avx2` is true only if the CPU reported AVX2 (`Exec::new`).
        unsafe { avx2::mat2(lo, hi, m) };
        return;
    }
    let _ = e;
    inner::mat2(lo, hi, m);
}

fn scale(e: Exec, x: &mut [C], d: C) {
    #[cfg(target_arch = "x86_64")]
    if e.avx2 {
        // SAFETY: `e.avx2` is true only if the CPU reported AVX2 (`Exec::new`).
        unsafe { avx2::scale(x, d) };
        return;
    }
    let _ = e;
    inner::scale(x, d);
}

fn mat4(e: Exec, x0: &mut [C], x1: &mut [C], x2: &mut [C], x3: &mut [C], m: &Mat4) {
    #[cfg(target_arch = "x86_64")]
    if e.avx2 {
        // SAFETY: `e.avx2` is true only if the CPU reported AVX2 (`Exec::new`).
        unsafe { avx2::mat4(x0, x1, x2, x3, m) };
        return;
    }
    let _ = e;
    inner::mat4(x0, x1, x2, x3, m);
}

/// Calls `f(lo_block, hi_block)` for every aligned block pair of qubit `high`;
/// blocks hold at least `2·2^low` amplitudes when `low` is given.
fn for_each_pair<F>(amps: &mut [C], high: usize, low: Option<usize>, parallel: bool, f: F)
where
    F: Fn(&mut [C], &mut [C]) + Sync + Send,
{
    let bh = 1usize << high;
    let min_block = low.map_or(1, |l| 2usize << l);
    let block = bh.min(BLOCK.max(min_block));
    if parallel {
        amps.par_chunks_mut(2 * bh).for_each(|chunk| {
            let (lo, hi) = chunk.split_at_mut(bh);
            lo.par_chunks_mut(block)
                .zip(hi.par_chunks_mut(block))
                .for_each(|(a, b)| f(a, b));
        });
    } else {
        for chunk in amps.chunks_mut(2 * bh) {
            let (lo, hi) = chunk.split_at_mut(bh);
            for (a, b) in lo.chunks_mut(block).zip(hi.chunks_mut(block)) {
                f(a, b);
            }
        }
    }
}

/// Calls `f(x0, x1, x2, x3)` with four equal-length slices whose amplitudes share
/// every bit except `low` and `high`; `xk` holds basis state `k = bit(low) + 2·bit(high)`.
fn for_each_quad<F>(amps: &mut [C], low: usize, high: usize, parallel: bool, f: F)
where
    F: Fn(&mut [C], &mut [C], &mut [C], &mut [C]) + Sync + Send,
{
    let bl = 1usize << low;
    for_each_pair(amps, high, Some(low), parallel, |lo, hi| {
        for (s0, s1) in lo.chunks_mut(2 * bl).zip(hi.chunks_mut(2 * bl)) {
            let (x0, x1) = s0.split_at_mut(bl);
            let (x2, x3) = s1.split_at_mut(bl);
            f(x0, x1, x2, x3);
        }
    });
}

fn is_zero(c: C) -> bool {
    c.re == 0.0 && c.im == 0.0
}

fn is_one(c: C) -> bool {
    c.re == 1.0 && c.im == 0.0
}

/// Applies the 2×2 matrix `m` to qubit `q`, with exact fast paths for diagonal and
/// X-shaped matrices.
pub(crate) fn apply_1q(amps: &mut [C], m: &Mat2, q: usize, e: Exec) {
    let [[m00, m01], [m10, m11]] = *m;
    if is_zero(m01) && is_zero(m10) {
        if is_one(m00) && is_one(m11) {
            return;
        }
        for_each_pair(amps, q, None, e.parallel, |lo, hi| {
            if !is_one(m00) {
                scale(e, lo, m00);
            }
            if !is_one(m11) {
                scale(e, hi, m11);
            }
        });
    } else if is_zero(m00) && is_zero(m11) && is_one(m01) && is_one(m10) {
        for_each_pair(amps, q, None, e.parallel, |lo, hi| lo.swap_with_slice(hi));
    } else {
        for_each_pair(amps, q, None, e.parallel, |lo, hi| mat2(e, lo, hi, m));
    }
}

/// CX: swaps the target bit wherever the control bit is 1.
pub(crate) fn apply_cx(amps: &mut [C], control: usize, target: usize, e: Exec) {
    let (bc, bt) = (1usize << control, 1usize << target);
    if control > target {
        // Both partners sit in `hi` (control = 1); flip the target inside it.
        for_each_pair(amps, control, Some(target), e.parallel, |_, hi| {
            for sub in hi.chunks_mut(2 * bt) {
                let (a, b) = sub.split_at_mut(bt);
                a.swap_with_slice(b);
            }
        });
    } else {
        // Partners differ in the target bit (lo ↔ hi); only where the control bit is 1.
        for_each_pair(amps, target, Some(control), e.parallel, |lo, hi| {
            for (a, b) in lo.chunks_mut(2 * bc).zip(hi.chunks_mut(2 * bc)) {
                a[bc..].swap_with_slice(&mut b[bc..]);
            }
        });
    }
}

/// Multiplies amplitudes with bits `a` and `b` both set by `phase` (exact negation for CZ).
pub(crate) fn apply_cphase(amps: &mut [C], a: usize, b: usize, phase: C, negate: bool, e: Exec) {
    let (high, low) = (a.max(b), a.min(b));
    let bl = 1usize << low;
    for_each_pair(amps, high, Some(low), e.parallel, |_, hi| {
        for sub in hi.chunks_mut(2 * bl) {
            if negate {
                sub[bl..].iter_mut().for_each(|x| *x = -*x);
            } else {
                scale(e, &mut sub[bl..], phase);
            }
        }
    });
}

/// SWAP: exchanges amplitudes with (a, b) = (1, 0) and (0, 1).
pub(crate) fn apply_swap(amps: &mut [C], a: usize, b: usize, e: Exec) {
    let (high, low) = (a.max(b), a.min(b));
    let bl = 1usize << low;
    for_each_pair(amps, high, Some(low), e.parallel, |lo, hi| {
        // `lo` has high = 0: take its low = 1 halves; `hi` has high = 1: take low = 0 halves.
        for (x, y) in lo.chunks_mut(2 * bl).zip(hi.chunks_mut(2 * bl)) {
            x[bl..].swap_with_slice(&mut y[..bl]);
        }
    });
}

/// Multiplies every amplitude whose `mask` bits are all set by `phase` (any number of qubits).
pub(crate) fn apply_masked_phase(amps: &mut [C], mask: usize, phase: C, negate: bool, e: Exec) {
    let update = |(i, x): (usize, &mut C)| {
        if i & mask == mask {
            *x = if negate { -*x } else { *x * phase };
        }
    };
    if e.parallel {
        amps.par_iter_mut()
            .enumerate()
            .with_min_len(BLOCK)
            .for_each(update);
    } else {
        amps.iter_mut().enumerate().for_each(update);
    }
}

/// [`for_each_quad`] on two distinct qubits in either order: the slices come in the
/// matrix's basis order `k = bit(q0) + 2·bit(q1)`, so the same arithmetic reaches every
/// amplitude whichever of `q0` and `q1` is the higher physical qubit (qubit remapping
/// relies on this for bitwise-identical results).
fn for_each_quad_ordered<F>(amps: &mut [C], q0: usize, q1: usize, parallel: bool, f: F)
where
    F: Fn(&mut [C], &mut [C], &mut [C], &mut [C]) + Sync + Send,
{
    if q0 < q1 {
        for_each_quad(amps, q0, q1, parallel, f);
    } else {
        for_each_quad(amps, q1, q0, parallel, |x0, x1, x2, x3| f(x0, x2, x1, x3));
    }
}

/// Applies a dense 4×4 matrix (basis index `bit(q0) + 2·bit(q1)`) in one pass.
pub(crate) fn apply_2q(amps: &mut [C], m: &Mat4, q0: usize, q1: usize, e: Exec) {
    for_each_quad_ordered(amps, q0, q1, e.parallel, |x0, x1, x2, x3| {
        mat4(e, x0, x1, x2, x3, m)
    });
}

/// Multiplies basis state `k = bit(q0) + 2·bit(q1)` by `diag[k]` (entries equal to 1 are skipped).
pub(crate) fn apply_2q_diag(amps: &mut [C], diag: [C; 4], q0: usize, q1: usize, e: Exec) {
    for_each_quad_ordered(amps, q0, q1, e.parallel, |x0, x1, x2, x3| {
        for (x, &d) in [x0, x1, x2, x3].into_iter().zip(&diag) {
            if !is_one(d) {
                scale(e, x, d);
            }
        }
    });
}
