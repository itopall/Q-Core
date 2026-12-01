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

use crate::gates::Mat2;
use num_complex::Complex64;
use rayon::prelude::*;

/// Preferred block length (amplitudes): 64 KiB of `Complex64`.
const BLOCK: usize = 1 << 12;

type C = Complex64;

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

fn is_zero(c: C) -> bool {
    c.re == 0.0 && c.im == 0.0
}

fn is_one(c: C) -> bool {
    c.re == 1.0 && c.im == 0.0
}

/// Applies the 2×2 matrix `m` to qubit `q`, with exact fast paths for diagonal and
/// X-shaped matrices.
pub(crate) fn apply_1q(amps: &mut [C], m: &Mat2, q: usize, parallel: bool) {
    let [[m00, m01], [m10, m11]] = *m;
    if is_zero(m01) && is_zero(m10) {
        if is_one(m00) && is_one(m11) {
            return;
        }
        for_each_pair(amps, q, None, parallel, |lo, hi| {
            if !is_one(m00) {
                lo.iter_mut().for_each(|a| *a *= m00);
            }
            if !is_one(m11) {
                hi.iter_mut().for_each(|b| *b *= m11);
            }
        });
    } else if is_zero(m00) && is_zero(m11) && is_one(m01) && is_one(m10) {
        for_each_pair(amps, q, None, parallel, |lo, hi| lo.swap_with_slice(hi));
    } else {
        for_each_pair(amps, q, None, parallel, |lo, hi| {
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let (x, y) = (*a, *b);
                *a = m00 * x + m01 * y;
                *b = m10 * x + m11 * y;
            }
        });
    }
}

/// CX: swaps the target bit wherever the control bit is 1.
pub(crate) fn apply_cx(amps: &mut [C], control: usize, target: usize, parallel: bool) {
    let (bc, bt) = (1usize << control, 1usize << target);
    if control > target {
        // Both partners sit in `hi` (control = 1); flip the target inside it.
        for_each_pair(amps, control, Some(target), parallel, |_, hi| {
            for sub in hi.chunks_mut(2 * bt) {
                let (a, b) = sub.split_at_mut(bt);
                a.swap_with_slice(b);
            }
        });
    } else {
        // Partners differ in the target bit (lo ↔ hi); only where the control bit is 1.
        for_each_pair(amps, target, Some(control), parallel, |lo, hi| {
            for (a, b) in lo.chunks_mut(2 * bc).zip(hi.chunks_mut(2 * bc)) {
                a[bc..].swap_with_slice(&mut b[bc..]);
            }
        });
    }
}

/// Multiplies amplitudes with bits `a` and `b` both set by `phase` (exact negation for CZ).
pub(crate) fn apply_cphase(
    amps: &mut [C],
    a: usize,
    b: usize,
    phase: C,
    negate: bool,
    parallel: bool,
) {
    let (high, low) = (a.max(b), a.min(b));
    let bl = 1usize << low;
    for_each_pair(amps, high, Some(low), parallel, |_, hi| {
        for sub in hi.chunks_mut(2 * bl) {
            for x in &mut sub[bl..] {
                *x = if negate { -*x } else { *x * phase };
            }
        }
    });
}

/// SWAP: exchanges amplitudes with (a, b) = (1, 0) and (0, 1).
pub(crate) fn apply_swap(amps: &mut [C], a: usize, b: usize, parallel: bool) {
    let (high, low) = (a.max(b), a.min(b));
    let bl = 1usize << low;
    for_each_pair(amps, high, Some(low), parallel, |lo, hi| {
        // `lo` has high = 0: take its low = 1 halves; `hi` has high = 1: take low = 0 halves.
        for (x, y) in lo.chunks_mut(2 * bl).zip(hi.chunks_mut(2 * bl)) {
            x[bl..].swap_with_slice(&mut y[..bl]);
        }
    });
}

/// Multiplies every amplitude whose `mask` bits are all set by `phase` (any number of qubits).
pub(crate) fn apply_masked_phase(
    amps: &mut [C],
    mask: usize,
    phase: C,
    negate: bool,
    parallel: bool,
) {
    let update = |(i, x): (usize, &mut C)| {
        if i & mask == mask {
            *x = if negate { -*x } else { *x * phase };
        }
    };
    if parallel {
        amps.par_iter_mut()
            .enumerate()
            .with_min_len(BLOCK)
            .for_each(update);
    } else {
        amps.iter_mut().enumerate().for_each(update);
    }
}
