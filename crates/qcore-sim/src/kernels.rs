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
pub(crate) fn avx2_available() -> bool {
    is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn avx2_available() -> bool {
    false
}

/// The arithmetic loops, written once. `#[inline(always)]` makes every caller,
/// including the `#[target_feature]` wrappers below, compile its own copy.
mod inner {
    use super::{Mat4, Quad16, C, LANES16};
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

    /// The 16×16 kernel on one piece of the four slices of [`super::apply_4q`]: the
    /// groups of the piece (indices with bits `a` and `b` clear) in batches of
    /// `LANES16`. Per group and output this is `acc = 0; acc += x · v[l]` over the
    /// row's nonzero entries in column order, with the complex product written out as
    /// `num_complex` computes it, so every lane rounds as the one-group loop did.
    #[inline(always)]
    pub(super) fn mat16(ys: [&mut [C]; 4], q: &Quad16) {
        let mut ys = ys;
        let groups = ys[0].len() >> 2;
        let (low_a, low_b) = ((1usize << q.a) - 1, (1usize << q.b) - 1);
        // The index of group `i`: `i` with zero bits inserted at `a`, then at `b`.
        let index = |i: usize| {
            let j = (i & low_a) | ((i >> q.a) << (q.a + 1));
            (j & low_b) | ((j >> q.b) << (q.b + 1))
        };
        let mut start = 0;
        while start < groups {
            let count = LANES16.min(groups - start);
            let mut js = [0usize; LANES16];
            for (t, j) in js.iter_mut().enumerate().take(count) {
                *j = index(start + t);
            }
            let mut vre = [[0.0; LANES16]; 16];
            let mut vim = [[0.0; LANES16]; 16];
            for k in 0..16 {
                let y = &ys[q.slice[k]];
                for t in 0..count {
                    let x = y[js[t] + q.off[k]];
                    vre[k][t] = x.re;
                    vim[k][t] = x.im;
                }
            }
            let mut ore = [[0.0; LANES16]; 16];
            let mut oim = [[0.0; LANES16]; 16];
            for (k, row) in q.rows.iter().enumerate() {
                let mut ar = [0.0; LANES16];
                let mut ai = [0.0; LANES16];
                for &(l, x) in row {
                    let (xr, xi) = (x.re, x.im);
                    let (vr, vi) = (&vre[l], &vim[l]);
                    for t in 0..LANES16 {
                        ar[t] += xr * vr[t] - xi * vi[t];
                        ai[t] += xr * vi[t] + xi * vr[t];
                    }
                }
                ore[k] = ar;
                oim[k] = ai;
            }
            for k in 0..16 {
                let y = &mut ys[q.slice[k]];
                for t in 0..count {
                    y[js[t] + q.off[k]] = C::new(ore[k][t], oim[k][t]);
                }
            }
            start += count;
        }
    }
}

/// AVX2 builds of the `inner` loops (no FMA, so rounding matches the scalar build).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{inner, Mat4, Quad16, C};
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

    #[target_feature(enable = "avx2")]
    pub(super) fn mat16(ys: [&mut [C]; 4], q: &Quad16) {
        inner::mat16(ys, q);
    }
}

fn mat16(e: Exec, ys: [&mut [C]; 4], q: &Quad16) {
    #[cfg(target_arch = "x86_64")]
    if e.avx2 {
        // SAFETY: `e.avx2` is true only if the CPU reported AVX2 (`Exec::new`).
        unsafe { avx2::mat16(ys, q) };
        return;
    }
    let _ = e;
    inner::mat16(ys, q);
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

/// Smallest block (2^this amplitudes) [`apply_bit_exchange`] cuts the state into, so
/// tiny exchanged low bits do not turn into millions of tiny groups.
pub(crate) const MIN_EXCHANGE_BLOCK_BITS: usize = 12;

/// Exchanges index bit `h` with index bit `l` for every `(h, l)` in `pairs` at once:
/// one pass that moves each amplitude whose index changes. Amplitudes move exactly,
/// so this equals the same exchanges done as separate swap kernels, bit for bit.
///
/// Every low bit must lie below every high bit, and all bits must be distinct. The
/// state is cut into blocks of 2^b amplitudes with `b` above every low bit and at most
/// the lowest high bit; blocks whose indices differ only in the high bits form a group
/// of 2^k blocks that exchanges amplitudes only among itself. Groups go to threads
/// when `parallel`, so no thread needs scattered access to the state.
pub(crate) fn apply_bit_exchange(amps: &mut [C], pairs: &[(usize, usize)], parallel: bool) {
    let k = pairs.len();
    if k == 0 {
        return;
    }
    let low: Vec<usize> = pairs.iter().map(|&(_, l)| l).collect();
    let l_max = low.iter().copied().max().unwrap_or(0);
    let h_min = pairs.iter().map(|&(h, _)| h).min().unwrap_or(0);
    debug_assert!(l_max < h_min, "every low bit must lie below every high bit");
    let b = (l_max + 1).max(MIN_EXCHANGE_BLOCK_BITS).min(h_min);
    // Bit i of `a` placed at position `pos[i]`.
    let spread = |a: usize, pos: &[usize]| {
        pos.iter()
            .enumerate()
            .fold(0usize, |m, (i, &p)| m | ((a >> i & 1) << p))
    };
    let high_in_block_index: Vec<usize> = pairs.iter().map(|&(h, _)| h - b).collect();
    let high_mask = spread(usize::MAX, &high_in_block_index);
    let low_mask = spread(usize::MAX, &low);
    let low_pattern: Vec<usize> = (0..1usize << k).map(|a| spread(a, &low)).collect();

    let mut blocks: Vec<Option<&mut [C]>> = amps.chunks_mut(1usize << b).map(Some).collect();
    let mut groups: Vec<Vec<&mut [C]>> = Vec::with_capacity(blocks.len() >> k);
    for key in (0..blocks.len()).filter(|key| key & high_mask == 0) {
        groups.push(
            (0..1usize << k)
                .map(|a| {
                    blocks[key | spread(a, &high_in_block_index)]
                        .take()
                        .expect("every block belongs to exactly one group")
                })
                .collect(),
        );
    }
    // Block `a` of a group holds the amplitudes whose high bits read `a`. The amplitude
    // at offset `pos` of block `a` belongs in block `t` (the low bits of `pos`) at
    // offset `pos` with its low bits replaced by `a`; each pair is swapped once, from
    // the side with the smaller block number.
    let exchange = |group: &mut Vec<&mut [C]>| {
        for a in 0..group.len() {
            let (head, tail) = group.split_at_mut(a + 1);
            for (pos, x) in head[a].iter_mut().enumerate() {
                let t = low
                    .iter()
                    .enumerate()
                    .fold(0usize, |m, (i, &l)| m | ((pos >> l & 1) << i));
                if t > a {
                    let target = (pos & !low_mask) | low_pattern[a];
                    std::mem::swap(x, &mut tail[t - a - 1][target]);
                }
            }
        }
    };
    if parallel {
        groups.par_iter_mut().for_each(exchange);
    } else {
        groups.iter_mut().for_each(exchange);
    }
}

/// Row-major 16×16 matrix on four qubits `qs`; basis index `Σ bit(qs[j]) << j`.
pub(crate) type Mat16 = [[C; 16]; 16];

/// Groups of 16 amplitudes the 16×16 kernel handles at once: their values sit in
/// split real and imaginary arrays of this many lanes, so the arithmetic is a loop
/// over lanes that the AVX2 build vectorises. Each lane is one group and gets the
/// same operations in the same order as on its own.
const LANES16: usize = 8;

/// A 16×16 matrix prepared for [`apply_4q`] on one set of four qubits.
struct Quad16 {
    /// Nonzero entries of each row, `(column, value)`, in column order.
    rows: Vec<Vec<(usize, C)>>,
    /// For basis index `k`: which of the four slices holds it (bits `c`, `d`)…
    slice: [usize; 16],
    /// …and its offset inside that slice (bits `a`, `b`).
    off: [usize; 16],
    /// The two lowest of the four qubits, `a < b`.
    a: usize,
    b: usize,
}

/// Applies a 16×16 matrix (a two-qubit superoperator on a density matrix's row and
/// column qubits) to four distinct qubits in one pass. Entries equal to zero are
/// skipped (a Pauli channel's superoperator has 64 of 256 nonzero); every output
/// sums its nonzero terms in column order, so the arithmetic per amplitude is the
/// same in the sequential and the parallel path.
///
/// With `c < d` the two highest of the four qubits, the state splits into groups of
/// four equal slices that differ only in bits `c` and `d` (as in [`for_each_quad`]);
/// inside them the two lower qubits pick the offset. Slices are cut into aligned
/// pieces of at least `2·2^b` amplitudes (`b` the second-lowest qubit), which go to
/// threads when `e.parallel`, so no thread needs scattered access to the state.
/// Inside a piece, groups run `LANES16` at a time in split real and imaginary
/// arrays (vectorised by the AVX2 build), each with the one-group arithmetic.
pub(crate) fn apply_4q(amps: &mut [C], qs: [usize; 4], m: &Mat16, e: Exec) {
    let mut sorted = qs;
    sorted.sort_unstable();
    let [a, b, c, d] = sorted;
    debug_assert!(a < b && b < c && c < d, "the four qubits must be distinct");
    // For basis index k (in `qs` order): its slice (bits c, d) and its offset (bits a, b).
    let mut slice = [0usize; 16];
    let mut off = [0usize; 16];
    for k in 0..16 {
        for (j, &q) in qs.iter().enumerate() {
            if k >> j & 1 == 1 {
                if q == c {
                    slice[k] |= 1;
                } else if q == d {
                    slice[k] |= 2;
                } else {
                    off[k] |= 1 << q;
                }
            }
        }
    }
    let quad16 = Quad16 {
        rows: m
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(_, x)| !is_zero(**x))
                    .map(|(l, &x)| (l, x))
                    .collect()
            })
            .collect(),
        slice,
        off,
        a,
        b,
    };
    let (bc, bd) = (1usize << c, 1usize << d);
    let piece = BLOCK.max(2usize << b).min(bc);
    let work = |y0: &mut [C], y1: &mut [C], y2: &mut [C], y3: &mut [C]| {
        mat16(e, [y0, y1, y2, y3], &quad16);
    };
    let quad = |s0: &mut [C], s1: &mut [C]| {
        let (x0, x1) = s0.split_at_mut(bc);
        let (x2, x3) = s1.split_at_mut(bc);
        if e.parallel {
            x0.par_chunks_mut(piece)
                .zip(x1.par_chunks_mut(piece))
                .zip(x2.par_chunks_mut(piece))
                .zip(x3.par_chunks_mut(piece))
                .for_each(|(((y0, y1), y2), y3)| work(y0, y1, y2, y3));
        } else {
            let pieces = x0
                .chunks_mut(piece)
                .zip(x1.chunks_mut(piece))
                .zip(x2.chunks_mut(piece))
                .zip(x3.chunks_mut(piece));
            for (((y0, y1), y2), y3) in pieces {
                work(y0, y1, y2, y3);
            }
        }
    };
    if e.parallel {
        amps.par_chunks_mut(2 * bd).for_each(|chunk| {
            let (lo, hi) = chunk.split_at_mut(bd);
            lo.par_chunks_mut(2 * bc)
                .zip(hi.par_chunks_mut(2 * bc))
                .for_each(|(s0, s1)| quad(s0, s1));
        });
    } else {
        for chunk in amps.chunks_mut(2 * bd) {
            let (lo, hi) = chunk.split_at_mut(bd);
            for (s0, s1) in lo.chunks_mut(2 * bc).zip(hi.chunks_mut(2 * bc)) {
                quad(s0, s1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{RandomSource, SeededRng};

    /// The 16×16 kernel as first built (#78): one group at a time, sequential.
    /// [`apply_4q`] must match it bitwise in every execution mode.
    fn apply_4q_one_group_at_a_time(amps: &mut [C], qs: [usize; 4], m: &Mat16) {
        let rows: Vec<Vec<(usize, C)>> = m
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(_, x)| !is_zero(**x))
                    .map(|(l, &x)| (l, x))
                    .collect()
            })
            .collect();
        let mask = qs.iter().fold(0, |acc, &q| acc | 1usize << q);
        for base in (0..amps.len()).filter(|i| i & mask == 0) {
            let idx: [usize; 16] = std::array::from_fn(|k| {
                base + (0..4)
                    .filter(|j| k >> j & 1 == 1)
                    .map(|j| 1usize << qs[j])
                    .sum::<usize>()
            });
            let v: [C; 16] = std::array::from_fn(|k| amps[idx[k]]);
            for (k, row) in rows.iter().enumerate() {
                let mut acc = C::new(0.0, 0.0);
                for &(l, x) in row {
                    acc += x * v[l];
                }
                amps[idx[k]] = acc;
            }
        }
    }

    fn random_c(rng: &mut SeededRng) -> C {
        C::new(rng.next_f64() * 2.0 - 1.0, rng.next_f64() * 2.0 - 1.0)
    }

    /// A random 16×16 matrix with about `zeros` of its entries zero (some rows
    /// entirely), and one entry a negative zero, which is skipped like a zero.
    fn random_mat16(rng: &mut SeededRng, zeros: f64) -> Mat16 {
        let mut m = [[C::new(0.0, 0.0); 16]; 16];
        for (r, row) in m.iter_mut().enumerate() {
            for cell in row.iter_mut() {
                if r % 7 != 3 && rng.next_f64() >= zeros {
                    *cell = random_c(rng);
                }
            }
        }
        m[5][9] = C::new(-0.0, 0.0);
        m
    }

    fn bits(v: &[C]) -> Vec<(u64, u64)> {
        v.iter().map(|x| (x.re.to_bits(), x.im.to_bits())).collect()
    }

    #[test]
    fn the_batched_16x16_kernel_matches_the_one_group_loop_bitwise() {
        let mut rng = SeededRng::new(16);
        // (number of qubits, the four qubits in matrix order): every relative order,
        // adjacent and spread qubits, fewer groups than lanes, and pieces split by BLOCK.
        let cases: [(usize, [usize; 4]); 9] = [
            (4, [0, 1, 2, 3]),
            (4, [3, 1, 0, 2]),
            (5, [4, 0, 2, 1]),
            (6, [0, 1, 3, 4]),
            (8, [1, 5, 0, 7]),
            (10, [2, 3, 7, 8]),
            (13, [0, 6, 12, 1]),
            (14, [5, 4, 11, 13]),
            (14, [12, 13, 10, 11]),
        ];
        for (n, qs) in cases {
            for zeros in [0.0, 0.75] {
                let m = random_mat16(&mut rng, zeros);
                let start: Vec<C> = (0..1usize << n).map(|_| random_c(&mut rng)).collect();
                let mut want = start.clone();
                apply_4q_one_group_at_a_time(&mut want, qs, &m);
                for (parallel, simd) in [(false, false), (false, true), (true, false), (true, true)]
                {
                    let mut got = start.clone();
                    apply_4q(&mut got, qs, &m, Exec::new(parallel, simd));
                    assert!(
                        bits(&got) == bits(&want),
                        "n = {n}, qs = {qs:?}, parallel = {parallel}, simd = {simd}"
                    );
                }
            }
        }
    }

    /// Throughput of the 16×16 kernel against the one-group loop and a 4×4 pass, on a
    /// 20-qubit vector (ρ of 10 qubits). Not a check; run with
    /// `cargo test --release -p qcore-sim --lib kernel16_timings -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn kernel16_timings() {
        let mut rng = SeededRng::new(3);
        let n = 20;
        let mut amps: Vec<C> = (0..1usize << n).map(|_| random_c(&mut rng)).collect();
        let pauli = {
            let mut m = random_mat16(&mut rng, 0.0);
            for (r, row) in m.iter_mut().enumerate() {
                for (c, x) in row.iter_mut().enumerate() {
                    // A Pauli channel's pattern: the row and column parts of r ⊕ c agree.
                    if (r ^ c) & 3 != (r ^ c) >> 2 {
                        *x = C::new(0.0, 0.0);
                    }
                }
            }
            m
        };
        let dense = random_mat16(&mut rng, 0.0);
        let m4 = [[C::new(0.5, 0.1); 4]; 4];
        let time = |f: &mut dyn FnMut()| {
            f();
            let t = std::time::Instant::now();
            for _ in 0..5 {
                f();
            }
            t.elapsed().as_secs_f64() * 200.0
        };
        let nnz = |m: &Mat16| m.iter().flatten().filter(|x| !is_zero(**x)).count();
        for (qs, label) in [([0, 1, 10, 11], "low"), ([4, 7, 14, 17], "mid")] {
            for (m, name) in [(&pauli, "pauli"), (&dense, "dense")] {
                let one = time(&mut || apply_4q_one_group_at_a_time(&mut amps, qs, m));
                let scalar = time(&mut || apply_4q(&mut amps, qs, m, Exec::new(false, false)));
                let simd = time(&mut || apply_4q(&mut amps, qs, m, Exec::new(false, true)));
                println!(
                    "{label} {name} ({} nonzero): one-group {one:.1} ms, batched {scalar:.1}, batched avx2 {simd:.1}",
                    nnz(m)
                );
            }
            let (a, b) = (qs[0], qs[2]);
            let mat4 = time(&mut || apply_2q(&mut amps, &m4, a, b, Exec::new(false, true)));
            println!("{label} 4x4 pass on ({a}, {b}): {mat4:.1} ms");
        }
    }
}
