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
//! logical → physical qubit map lets swap passes move the qubits of the next stretch of
//! kernels below `c`, so the whole stretch runs chunk-wise. Swaps move amplitudes
//! exactly and every kernel does the same arithmetic per amplitude under any map, so
//! once the identity map is restored the state is bitwise the one plain execution
//! gives. Cost model and measurements: `docs/benchmarks/qubit-remapping-model.md`.

use crate::gates::{self, Mat2};
use crate::kernels::{self, Exec, Mat4};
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
}

impl Kernel {
    /// The kernel for a unitary op; `None` for measure, reset and barrier.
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
            Op::Measure { .. } | Op::Reset { .. } | Op::Barrier => return Ok(None),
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
        }
    }

    /// Share of the state the kernel reads and writes (a full pass is 1), the weights
    /// of `tools/fusion_model.py`. Only steers remapping decisions, never results.
    fn passes(&self) -> f64 {
        match *self {
            Kernel::Mat2 { .. } | Kernel::Mat4 { .. } => 1.0,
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

    /// Swaps the physical positions of logical qubits `a` and `b`, moving the
    /// amplitudes with a swap kernel.
    fn swap(&mut self, a: Qubit, b: Qubit, ex: &mut Executor) {
        let (pa, pb) = (self.phys[a], self.phys[b]);
        ex.push(Kernel::Swap { a: pa, b: pb });
        self.phys.swap(a, b);
        self.logical[pa] = b;
        self.logical[pb] = a;
    }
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
/// swapping the window's high qubits below `c` (0.5 passes per swap) and running the
/// window as one chunked run costs fewer passes than plain blocking of the window, the
/// swaps happen; the evicted local qubits are those used again last (Belady). This is
/// the rule `tools/fusion_model.py --remap` models. Returns the number of swaps.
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
    let mut swaps = 0;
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
        let remap = ex.run_passes.min(1.0) + 0.5 * need.len() as f64 + window_passes.min(1.0);
        if remap < stay {
            let mut victims: Vec<Qubit> = (0..c)
                .map(|p| map.logical[p])
                .filter(|&q| window >> q & 1 == 0)
                .collect();
            victims.sort_by_key(|&q| (std::cmp::Reverse(next_use(q, j)), q));
            // The window holds at most `c` qubits, so enough local ones are outside it.
            debug_assert!(victims.len() >= need.len());
            for (&q, &v) in need.iter().zip(&victims) {
                map.swap(q, v, &mut ex);
                swaps += 1;
            }
            // The window is now local; the loop queues it as one run.
            continue;
        }
        for k in &kernels[i..j] {
            ex.push(k.mapped(&map.phys));
        }
        i = j;
    }
    for p in 0..n {
        if map.phys[p] != p {
            let other = map.logical[p];
            map.swap(p, other, &mut ex);
            swaps += 1;
        }
    }
    ex.flush();
    swaps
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
                let swaps = apply_remapped(&mut got, &ks, c, Exec::new(parallel, true));
                assert!(swaps > 0, "c = {c}: the test must exercise remapping");
                assert_eq!(got, want, "c = {c}, parallel = {parallel}");
            }
        }
    }
}
