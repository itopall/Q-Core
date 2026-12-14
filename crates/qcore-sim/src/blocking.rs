//! Kernel queue and cache-blocked execution.
//!
//! Gates reach the state as [`Kernel`]s: numeric operations whose angles were resolved
//! when they were queued, so applying them cannot fail. A kernel can run on the whole
//! state or on any aligned chunk of 2^c amplitudes whose index bits above `c` are
//! fixed, as long as it only touches qubits below `c`: inside such a chunk the local
//! index has the same low bits as the global one, so the same arithmetic reaches every
//! amplitude in the same order. Cache blocking relies on that to apply a run of local
//! kernels chunk by chunk, keeping each chunk in cache, with results bitwise identical
//! to applying the kernels one by one.
//!
//! Qubit remapping ([`apply_remapped`]) extends this to kernels on high qubits: a
//! logical → physical qubit map lets one permutation pass move the qubits of the next
//! stretch of kernels below `c`, so the whole stretch runs chunk-wise. Permutations move
//! amplitudes exactly and every kernel does the same arithmetic per amplitude under any
//! map, so once the identity map is restored the state is bitwise the one plain
//! execution gives. Cost models and measurements: `docs/benchmarks/qubit-remapping*.md`
//! and `docs/benchmarks/batched-permutation-model.md`.

use crate::gates::{self, Mat2};
use crate::kernels::{self, Exec, Mat16, Mat4};
use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Op, Qubit};

const ONE: Complex64 = Complex64::new(1.0, 0.0);
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// One numeric operation on the state.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kernel {
    Mat2 {
        q: Qubit,
        m: Mat2,
    },
    /// Basis index `bit(q0) + 2·bit(q1)`; `q0` and `q1` may come in either order.
    Mat4 {
        q0: Qubit,
        q1: Qubit,
        m: Mat4,
    },
    Cx {
        control: Qubit,
        target: Qubit,
    },
    Swap {
        a: Qubit,
        b: Qubit,
    },
    /// `e^{iλ}` on the states where all `qubits` are 1 (CZ is `λ = π` on two qubits).
    Phase {
        qubits: Vec<Qubit>,
        lambda: f64,
    },
    /// A 16×16 matrix on four distinct qubits, basis `Σ bit(qs[j]) << j` (the
    /// density matrix's two-qubit error superoperators).
    Mat16 {
        qs: [Qubit; 4],
        m: Box<Mat16>,
    },
}

impl Kernel {
    /// The kernel for a unitary op; `None` for measure, reset, delay and barrier; an
    /// error for control flow, which the cursors expand first.
    pub(crate) fn from_op(op: &Op) -> Result<Option<Kernel>, SimError> {
        Ok(Some(match *op {
            Op::Gate { gate, target } => Kernel::Mat2 {
                q: target,
                m: gates::matrix(gate)?,
            },
            Op::Cx { control, target } => Kernel::Cx { control, target },
            Op::Cz { a, b } => Kernel::Phase {
                qubits: vec![a, b],
                lambda: std::f64::consts::PI,
            },
            Op::Swap { a, b } => Kernel::Swap { a, b },
            Op::Mcp { ref qubits, lambda } => Kernel::Phase {
                qubits: qubits.clone(),
                lambda: lambda
                    .value()
                    .ok_or(SimError::UnboundParameters { count: 1 })?,
            },
            Op::Measure { .. } | Op::Reset { .. } | Op::Delay { .. } | Op::Barrier => {
                return Ok(None)
            }
            // Cursors expand control flow before any op reaches a kernel; this only
            // guards a path that would otherwise drop the block silently.
            Op::IfElse { .. }
            | Op::While { .. }
            | Op::For { .. }
            | Op::Switch { .. }
            | Op::Store { .. }
            | Op::Break
            | Op::Continue => return Err(SimError::NonUnitaryCircuit),
        }))
    }

    /// The highest qubit the kernel touches.
    pub(crate) fn max_qubit(&self) -> Qubit {
        match *self {
            Kernel::Mat2 { q, .. } => q,
            Kernel::Mat4 { q0, q1, .. } => q0.max(q1),
            Kernel::Cx { control, target } => control.max(target),
            Kernel::Swap { a, b } => a.max(b),
            Kernel::Phase { ref qubits, .. } => qubits.iter().copied().max().unwrap_or(0),
            Kernel::Mat16 { qs, .. } => qs.iter().copied().max().unwrap_or(0),
        }
    }

    /// Bit mask of the qubits the kernel touches.
    fn qubit_mask(&self) -> usize {
        let bit = |q: Qubit| 1usize << q;
        match *self {
            Kernel::Mat2 { q, .. } => bit(q),
            Kernel::Mat4 { q0, q1, .. } => bit(q0) | bit(q1),
            Kernel::Cx { control, target } => bit(control) | bit(target),
            Kernel::Swap { a, b } => bit(a) | bit(b),
            Kernel::Phase { ref qubits, .. } => qubits.iter().fold(0, |m, &q| m | bit(q)),
            Kernel::Mat16 { qs, .. } => qs.iter().fold(0, |m, &q| m | bit(q)),
        }
    }

    /// Share of the state the kernel reads and writes (a full pass is 1), the weights
    /// of `tools/fusion_model.py`. Only steers remapping decisions, never results.
    fn passes(&self) -> f64 {
        match *self {
            Kernel::Mat2 { .. } | Kernel::Mat4 { .. } | Kernel::Mat16 { .. } => 1.0,
            Kernel::Cx { .. } | Kernel::Swap { .. } => 0.5,
            Kernel::Phase { ref qubits, .. } => match qubits.len() {
                1 => 0.5,
                2 => 0.25,
                _ => 1.0,
            },
        }
    }

    /// The same kernel on physical qubits: logical qubit `q` sits at `phys[q]`.
    fn mapped(&self, phys: &[Qubit]) -> Kernel {
        let p = |q: Qubit| phys[q];
        match *self {
            Kernel::Mat2 { q, m } => Kernel::Mat2 { q: p(q), m },
            Kernel::Mat4 { q0, q1, m } => Kernel::Mat4 {
                q0: p(q0),
                q1: p(q1),
                m,
            },
            Kernel::Cx { control, target } => Kernel::Cx {
                control: p(control),
                target: p(target),
            },
            Kernel::Swap { a, b } => Kernel::Swap { a: p(a), b: p(b) },
            Kernel::Phase { ref qubits, lambda } => Kernel::Phase {
                qubits: qubits.iter().map(|&q| p(q)).collect(),
                lambda,
            },
            Kernel::Mat16 { qs, ref m } => Kernel::Mat16 {
                qs: qs.map(p),
                m: m.clone(),
            },
        }
    }

    /// Applies the kernel to `amps`: the whole state, or an aligned chunk that
    /// contains every qubit the kernel touches.
    pub(crate) fn apply(&self, amps: &mut [Complex64], e: Exec) {
        match *self {
            Kernel::Mat2 { q, ref m } => kernels::apply_1q(amps, m, q, e),
            Kernel::Mat4 { q0, q1, ref m } => {
                if crate::fusion::is_diagonal(m) {
                    let d = [m[0][0], m[1][1], m[2][2], m[3][3]];
                    kernels::apply_2q_diag(amps, d, q0, q1, e);
                } else {
                    kernels::apply_2q(amps, m, q0, q1, e);
                }
            }
            Kernel::Cx { control, target } => kernels::apply_cx(amps, control, target, e),
            Kernel::Swap { a, b } => kernels::apply_swap(amps, a, b, e),
            Kernel::Phase { ref qubits, lambda } => {
                // λ = π negates exactly; e^{iπ} would leave a 1e-16 imaginary residue.
                let exact_z = lambda == std::f64::consts::PI;
                let phase = if exact_z {
                    -ONE
                } else {
                    Complex64::from_polar(1.0, lambda)
                };
                match qubits[..] {
                    [q] => kernels::apply_1q(amps, &[[ONE, ZERO], [ZERO, phase]], q, e),
                    [a, b] => kernels::apply_cphase(amps, a, b, phase, exact_z, e),
                    _ => {
                        let mask = qubits.iter().fold(0usize, |m, &q| m | (1usize << q));
                        kernels::apply_masked_phase(amps, mask, phase, exact_z, e);
                    }
                }
            }
            Kernel::Mat16 { qs, ref m } => kernels::apply_4q(amps, qs, m, e),
        }
    }
}

/// Applies `run` (kernels on qubits below `chunk_qubits` only) chunk by chunk: every
/// kernel of the run on chunk 0, then on chunk 1, and so on. Chunks go to threads
/// when `outer.parallel`; inside a chunk the kernels run sequentially.
pub(crate) fn apply_run(amps: &mut [Complex64], run: &[Kernel], chunk_qubits: usize, outer: Exec) {
    use rayon::prelude::*;
    debug_assert!(run.iter().all(|k| k.max_qubit() < chunk_qubits));
    let chunk = 1usize << chunk_qubits;
    let inner = outer.sequential();
    let apply_all = |ch: &mut [Complex64]| run.iter().for_each(|k| k.apply(ch, inner));
    if outer.parallel {
        amps.par_chunks_mut(chunk).for_each(apply_all);
    } else {
        amps.chunks_mut(chunk).for_each(apply_all);
    }
}

/// Applies kernels on physical qubits: runs of local ones (all qubits below `c`)
/// chunk by chunk, any other at once after the queued run.
struct Executor<'a> {
    amps: &'a mut [Complex64],
    c: usize,
    outer: Exec,
    run: Vec<Kernel>,
    /// Passes the queued run would cost unblocked.
    run_passes: f64,
}

impl Executor<'_> {
    fn push(&mut self, k: Kernel) {
        if k.max_qubit() < self.c {
            self.run_passes += k.passes();
            self.run.push(k);
        } else {
            self.flush();
            k.apply(self.amps, self.outer);
        }
    }

    fn flush(&mut self) {
        if !self.run.is_empty() {
            apply_run(self.amps, &self.run, self.c, self.outer);
            self.run.clear();
        }
        self.run_passes = 0.0;
    }
}

/// Logical → physical qubit map and its inverse.
struct QubitMap {
    phys: Vec<Qubit>,
    logical: Vec<Qubit>,
}

impl QubitMap {
    fn identity(n: usize) -> Self {
        QubitMap {
            phys: (0..n).collect(),
            logical: (0..n).collect(),
        }
    }

    /// True when every logical qubit in `mask` sits below physical qubit `c`.
    fn is_local(&self, mask: usize, c: usize) -> bool {
        bits(mask).all(|q| self.phys[q] < c)
    }

    /// Swaps the physical positions of logical qubits `a` and `b` in the map only.
    fn relabel(&mut self, a: Qubit, b: Qubit) {
        let (pa, pb) = (self.phys[a], self.phys[b]);
        self.phys.swap(a, b);
        self.logical[pa] = b;
        self.logical[pb] = a;
    }

    /// Swaps the physical positions of logical qubits `a` and `b`, moving the
    /// amplitudes with a swap kernel (queued in the run when both are local).
    fn swap(&mut self, a: Qubit, b: Qubit, ex: &mut Executor) {
        let (pa, pb) = (self.phys[a], self.phys[b]);
        ex.push(Kernel::Swap { a: pa, b: pb });
        self.relabel(a, b);
    }

    /// Exchanges the physical positions of each `(high, low)` pair of logical qubits
    /// (`high` mapped at or above `c`, `low` below it) in one permutation pass.
    ///
    /// The `low` qubits are first moved to the physical positions just below
    /// `MIN_EXCHANGE_BLOCK_BITS` (2^12-amplitude blocks) with local swaps, which join
    /// the current chunked run and cost no extra pass. Small blocks split the pass into
    /// many independent groups for the threads; low positions at the top of the block
    /// keep each group's writes in contiguous runs. Measured at 24 qubits: exchanged
    /// positions at the top of a 2^16 chunk left threads idle (QFT at 26 qubits ran
    /// slower than plain swaps), and positions 0..k scattered every write.
    ///
    /// At most [`MAX_EXCHANGE_PAIRS`] pairs go into one pass; more are split over
    /// several. Returns the number of passes.
    fn exchange(&mut self, pairs: &[(Qubit, Qubit)], ex: &mut Executor) -> usize {
        for batch in pairs.chunks(MAX_EXCHANGE_PAIRS) {
            let k = batch.len();
            let top = kernels::MIN_EXCHANGE_BLOCK_BITS.min(ex.c).max(k);
            for (i, &(_, low)) in batch.iter().enumerate() {
                let slot = top - k + i;
                if self.phys[low] != slot {
                    let occupant = self.logical[slot];
                    self.swap(low, occupant, ex);
                }
            }
            let physical: Vec<(usize, usize)> = batch
                .iter()
                .map(|&(h, l)| (self.phys[h], self.phys[l]))
                .collect();
            debug_assert!(physical.iter().all(|&(h, l)| h >= ex.c && l < ex.c));
            ex.flush();
            kernels::apply_bit_exchange(ex.amps, &physical, ex.outer.parallel);
            for &(h, l) in batch {
                self.relabel(h, l);
            }
        }
        pairs.len().div_ceil(MAX_EXCHANGE_PAIRS)
    }

    /// Returns to the identity map. One permutation pass first exchanges every high
    /// position holding a low qubit with a low position holding a high one, preferring
    /// the position the high qubit belongs in; any qubits still misplaced (within the
    /// low or within the high positions) are then swapped one by one. Returns the
    /// number of permutation and swap passes outside the chunked runs.
    fn restore(&mut self, ex: &mut Executor) -> usize {
        let c = ex.c;
        let n = self.phys.len();
        let mut passes = 0;
        // High positions holding low qubits, and low positions holding high qubits.
        let wrong_high: Vec<usize> = (c..n).filter(|&p| self.logical[p] < c).collect();
        let mut wrong_low: Vec<usize> = (0..c).filter(|&p| self.logical[p] >= c).collect();
        let mut pairs = Vec::with_capacity(wrong_high.len());
        let mut unmatched = Vec::new();
        for &p in &wrong_high {
            // The high qubit that belongs at `p` sits low: bring it straight home.
            match wrong_low.iter().position(|&l| self.logical[l] == p) {
                Some(i) => pairs.push((self.logical[wrong_low.swap_remove(i)], self.logical[p])),
                None => unmatched.push(p),
            }
        }
        debug_assert_eq!(unmatched.len(), wrong_low.len());
        for (&p, &l) in unmatched.iter().zip(&wrong_low) {
            pairs.push((self.logical[l], self.logical[p]));
        }
        // `pairs` holds (high logical sitting low, low logical sitting high); the
        // exchange wants (qubit mapped high, qubit mapped low).
        let pairs: Vec<(Qubit, Qubit)> = pairs.into_iter().map(|(h, l)| (l, h)).collect();
        passes += self.exchange(&pairs, ex);
        for p in 0..n {
            if self.phys[p] != p {
                if p >= c {
                    passes += 1;
                }
                let other = self.logical[p];
                self.swap(p, other, ex);
            }
        }
        passes
    }
}

/// Most qubit pairs one permutation pass exchanges. Measured at 24 qubits on 20 threads
/// (one full kernel pass = 11.8 ms): 1–7 pairs cost 6.0–14.7 ms, close to the share of
/// amplitudes moved (1 − 2^−k passes), but 8, 9 and 10 pairs cost 21.9, 41.4 and
/// 74.0 ms as each group's 2^k blocks outgrow the caches; two passes are cheaper then.
const MAX_EXCHANGE_PAIRS: usize = 7;

/// Expected passes to exchange `k` qubit pairs: 1 − 2^−k per pass of at most
/// [`MAX_EXCHANGE_PAIRS`] pairs (the share of amplitudes each pass moves).
fn exchange_passes(k: usize) -> f64 {
    let full = k / MAX_EXCHANGE_PAIRS;
    let rest = k % MAX_EXCHANGE_PAIRS;
    let pass = |k: usize| 1.0 - 0.5f64.powi(k as i32);
    full as f64 * pass(MAX_EXCHANGE_PAIRS) + if rest > 0 { pass(rest) } else { 0.0 }
}

/// Indices of the set bits of `mask`, lowest first.
fn bits(mask: usize) -> impl Iterator<Item = usize> {
    (0..usize::BITS as usize).filter(move |&b| mask >> b & 1 == 1)
}

/// Applies `kernels` (on logical qubits) to the whole state with cache blocking at
/// chunk size `c` and qubit remapping, leaving the identity map: the result is bitwise
/// the state that applying the kernels one by one gives.
///
/// At each kernel that touches a qubit mapped at or above `c`, the window starting
/// there is the longest stretch of kernels touching at most `c` distinct qubits. If
/// moving the window's k high qubits below `c` in one permutation pass (costed
/// 1 − 2^−k passes, the share of amplitudes it moves) and running the window as one
/// chunked run costs fewer passes than plain blocking of the window, the permutation
/// happens; the evicted local qubits are those used again last (Belady), the lowest
/// positions first among equals, which gives the permutation more independent groups.
/// This is the rule `tools/fusion_model.py --remap` models with batched permutations.
/// Returns the number of permutation and swap passes outside the chunked runs.
pub(crate) fn apply_remapped(
    amps: &mut [Complex64],
    kernels: &[Kernel],
    c: usize,
    outer: Exec,
) -> usize {
    let n = amps.len().trailing_zeros() as usize;
    debug_assert!(c > 0 && c < n);
    let masks: Vec<usize> = kernels.iter().map(Kernel::qubit_mask).collect();
    // uses[q]: indices of the kernels touching logical qubit q, ascending.
    let mut uses = vec![Vec::new(); n];
    for (i, &m) in masks.iter().enumerate() {
        bits(m).for_each(|q| uses[q].push(i));
    }
    let next_use = |q: Qubit, from: usize| {
        let u = &uses[q];
        u.get(u.partition_point(|&i| i < from))
            .copied()
            .unwrap_or(usize::MAX)
    };
    let mut map = QubitMap::identity(n);
    let mut passes = 0;
    let mut ex = Executor {
        amps,
        c,
        outer,
        run: Vec::new(),
        run_passes: 0.0,
    };
    let mut i = 0;
    while i < kernels.len() {
        if map.is_local(masks[i], c) {
            ex.push(kernels[i].mapped(&map.phys));
            i += 1;
            continue;
        }
        let (mut window, mut j) = (0usize, i);
        while j < kernels.len() && (window | masks[j]).count_ones() as usize <= c {
            window |= masks[j];
            j += 1;
        }
        if j == i {
            // Touches more than `c` qubits: no map makes it local.
            ex.push(kernels[i].mapped(&map.phys));
            i += 1;
            continue;
        }
        let need: Vec<Qubit> = bits(window).filter(|&q| map.phys[q] >= c).collect();
        let (mut stay, mut run) = (0.0, ex.run_passes);
        for (k, &m) in kernels[i..j].iter().zip(&masks[i..j]) {
            if map.is_local(m, c) {
                run += k.passes();
            } else {
                stay += run.min(1.0) + k.passes();
                run = 0.0;
            }
        }
        stay += run.min(1.0);
        let window_passes: f64 = kernels[i..j].iter().map(Kernel::passes).sum();
        let permutation = exchange_passes(need.len());
        let remap = ex.run_passes.min(1.0) + permutation + window_passes.min(1.0);
        if remap < stay {
            let mut victims: Vec<Qubit> = (0..c)
                .map(|p| map.logical[p])
                .filter(|&q| window >> q & 1 == 0)
                .collect();
            victims.sort_by_key(|&q| (std::cmp::Reverse(next_use(q, j)), map.phys[q]));
            // The window holds at most `c` qubits, so enough local ones are outside it.
            debug_assert!(victims.len() >= need.len());
            let pairs: Vec<(Qubit, Qubit)> = need.iter().copied().zip(victims).collect();
            passes += map.exchange(&pairs, &mut ex);
            // The window is now local; the loop queues it as one run.
            continue;
        }
        for k in &kernels[i..j] {
            ex.push(k.mapped(&map.phys));
        }
        i = j;
    }
    passes += map.restore(&mut ex);
    ex.flush();
    passes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{RandomSource, SeededRng};
    use qcore_ir::{Angle, Gate};

    #[test]
    fn from_op_resolves_angles_and_skips_non_unitary_ops() {
        let rz = Op::Gate {
            gate: Gate::Rz(Angle::Value(0.5)),
            target: 3,
        };
        assert!(matches!(
            Kernel::from_op(&rz),
            Ok(Some(Kernel::Mat2 { q: 3, .. }))
        ));
        let unbound = Op::Mcp {
            qubits: vec![0, 1],
            lambda: Angle::param(0),
        };
        assert_eq!(
            Kernel::from_op(&unbound),
            Err(SimError::UnboundParameters { count: 1 })
        );
        assert_eq!(Kernel::from_op(&Op::Barrier), Ok(None));
        assert_eq!(Kernel::from_op(&Op::Reset { qubit: 0 }), Ok(None));
        let cz = Kernel::from_op(&Op::Cz { a: 4, b: 1 }).unwrap().unwrap();
        assert_eq!(cz.max_qubit(), 4);
    }

    /// A dense, non-symmetric 4×4 matrix (not unitary; only bitwise equality matters).
    fn dense4(seed: u64) -> Mat4 {
        let mut rng = SeededRng::new(seed);
        let mut m = [[ZERO; 4]; 4];
        for row in m.iter_mut() {
            for x in row.iter_mut() {
                *x = Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            }
        }
        m
    }

    fn start_state(n: usize) -> Vec<Complex64> {
        let mut rng = SeededRng::new(7);
        (0..1usize << n)
            .map(|_| Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect()
    }

    #[test]
    fn remapped_execution_is_bitwise_identical_to_one_by_one() {
        let n = 9;
        // Long stretches on high qubits force swaps; dense 4x4 kernels on a low and a
        // high qubit end up with their physical order reversed.
        let mut ks = Vec::new();
        for round in 0..6u64 {
            for &(q0, q1) in &[(8, 1), (7, 8), (0, 6), (5, 7)] {
                for rep in 0..4 {
                    ks.push(Kernel::Mat4 {
                        q0,
                        q1,
                        m: dense4(round * 100 + rep),
                    });
                    ks.push(Kernel::Mat2 {
                        q: q1,
                        m: [[ONE, ZERO], [ZERO, Complex64::new(0.0, 1.0)]],
                    });
                    ks.push(Kernel::Cx {
                        control: q0,
                        target: q1,
                    });
                    ks.push(Kernel::Phase {
                        qubits: vec![q0, q1, 2],
                        lambda: 0.3,
                    });
                }
            }
        }
        let mut want = start_state(n);
        let seq = Exec::new(false, false);
        ks.iter().for_each(|k| k.apply(&mut want, seq));
        for c in [2, 3, 4, 8] {
            for parallel in [false, true] {
                let mut got = start_state(n);
                let passes = apply_remapped(&mut got, &ks, c, Exec::new(parallel, true));
                assert!(passes > 0, "c = {c}: the test must exercise remapping");
                assert_eq!(got, want, "c = {c}, parallel = {parallel}");
            }
        }
    }

    #[test]
    fn bit_exchange_equals_the_same_swaps_one_by_one() {
        let n = 15;
        // Low bits below, at and above the minimum block size (2^12), one to five pairs.
        let cases: &[&[(usize, usize)]] = &[
            &[(14, 0)],
            &[(13, 3), (14, 5)],
            &[(12, 0), (13, 1), (14, 2)],
            &[(13, 11), (14, 12)],
            &[(10, 0), (11, 4), (12, 9), (13, 2), (14, 7)],
            &[(14, 13)],
        ];
        for &pairs in cases {
            let mut want = start_state(n);
            for &(h, l) in pairs {
                Kernel::Swap { a: h, b: l }.apply(&mut want, Exec::new(false, false));
            }
            for parallel in [false, true] {
                let mut got = start_state(n);
                kernels::apply_bit_exchange(&mut got, pairs, parallel);
                assert_eq!(got, want, "{pairs:?}, parallel = {parallel}");
            }
        }
    }

    #[test]
    fn remapping_splits_large_exchanges_and_stays_bitwise_identical() {
        // A long stretch on all eight high qubits of a 16-qubit register with c = 8
        // needs eight pairs at once, more than one pass takes.
        let n = 16;
        let mut ks = Vec::new();
        for round in 0..4u64 {
            for q in 8..16 {
                ks.push(Kernel::Mat4 {
                    q0: q,
                    q1: 8 + (q + 1) % 8,
                    m: dense4(round * 16 + q as u64),
                });
            }
            for q in 0..8 {
                ks.push(Kernel::Mat2 {
                    q,
                    m: [[ONE, ZERO], [ZERO, Complex64::new(0.0, 1.0)]],
                });
            }
        }
        let mut want = start_state(n);
        ks.iter()
            .for_each(|k| k.apply(&mut want, Exec::new(false, false)));
        assert_eq!(exchange_passes(8), exchange_passes(7) + exchange_passes(1));
        for parallel in [false, true] {
            let mut got = start_state(n);
            let passes = apply_remapped(&mut got, &ks, 8, Exec::new(parallel, true));
            assert!(passes >= 2, "the test must exercise a split exchange");
            assert_eq!(got, want, "parallel = {parallel}");
        }
    }
}
