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
    Mat4 {
        low: Qubit,
        high: Qubit,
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
            Kernel::Mat4 { high, .. } => high,
            Kernel::Cx { control, target } => control.max(target),
            Kernel::Swap { a, b } => a.max(b),
            Kernel::Phase { ref qubits, .. } => qubits.iter().copied().max().unwrap_or(0),
        }
    }

    /// Applies the kernel to `amps`: the whole state, or an aligned chunk that
    /// contains every qubit the kernel touches.
    pub(crate) fn apply(&self, amps: &mut [Complex64], e: Exec) {
        match *self {
            Kernel::Mat2 { q, ref m } => kernels::apply_1q(amps, m, q, e),
            Kernel::Mat4 { low, high, ref m } => {
                if crate::fusion::is_diagonal(m) {
                    let d = [m[0][0], m[1][1], m[2][2], m[3][3]];
                    kernels::apply_2q_diag(amps, d, low, high, e);
                } else {
                    kernels::apply_2q(amps, m, low, high, e);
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

#[cfg(test)]
mod tests {
    use super::*;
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
}
