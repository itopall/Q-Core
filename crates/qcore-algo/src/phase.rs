//! Quantum phase estimation in Qiskit's layout (`docs/variational.md`, D5; owner
//! decision 2), the same circuit as `qiskit.circuit.library.phase_estimation`.
//!
//! The evaluation qubits are `0..m`, the target register follows them. After Hadamards
//! on the evaluation qubits, evaluation qubit `j` controls `U^{2^j}`, so the evaluation
//! register holds `Σ_k e^{2πi φ k} |k⟩` (little-endian `k`) for an eigenphase `φ`. Qiskit
//! then applies the inverse QFT and reverses the evaluation qubits. That pair equals the
//! gates of [`crate::append_inverse_qft`] without its swaps, applied to the evaluation
//! qubits in reverse order, which this module uses. The outcome therefore reads `φ·2^m`
//! with evaluation qubit 0 as the **most** significant bit: count keys equal Qiskit's,
//! and [`phase_from_bits`] decodes them.

use crate::controlled::append_controlled;
use crate::{check_register, AlgoError};
use qcore_ir::{Angle, Circuit, Condition, Gate, Op, Qubit};
use std::f64::consts::PI;

/// The phase-estimation circuit for `unitary` with `num_evaluation` evaluation qubits:
/// `num_evaluation + unitary.num_qubits()` qubits, the evaluation qubits first, and
/// `num_evaluation` classical bits for measuring them (clbit `j` for evaluation qubit
/// `j`; no measurement is included). `U^{2^j}` is the controlled unitary repeated
/// `2^j` times, so the circuit has `2^m − 1` controlled copies; for an evolution whose
/// powers have a cheaper form, use [`phase_estimation_powers`].
///
/// The target register starts in `|0…0⟩`: to estimate the phase of another state,
/// prepare it on qubits `num_evaluation..` before these ops.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// and with [`AlgoError::NotControllable`] when `unitary` holds a measurement, reset or
/// control flow.
pub fn phase_estimation(num_evaluation: usize, unitary: &Circuit) -> Result<Circuit, AlgoError> {
    check_register(num_evaluation)?;
    let m = num_evaluation;
    let mut c = Circuit::new(m + unitary.num_qubits(), m);
    let targets: Vec<Qubit> = (m..m + unitary.num_qubits()).collect();
    for q in 0..m {
        c.h(q)?;
    }
    for j in 0..m {
        for _ in 0..(1u64 << j) {
            append_controlled(&mut c, unitary, j, &targets)?;
        }
    }
    append_reversed_inverse_qft(&mut c, m)?;
    Ok(c)
}

/// As [`phase_estimation`], with `powers[j]` the circuit for `U^{2^j}` given by the
/// caller (for example a Trotter evolution over `2^j·t`), applied once each.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// [`AlgoError::RegisterMismatch`] when `powers` does not hold `num_evaluation`
/// circuits or their widths differ, and [`AlgoError::NotControllable`] as
/// [`phase_estimation`].
pub fn phase_estimation_powers(
    num_evaluation: usize,
    powers: &[Circuit],
) -> Result<Circuit, AlgoError> {
    let m = num_evaluation;
    let width = check_powers(m, powers)?;
    let mut c = Circuit::new(m + width, m);
    let targets: Vec<Qubit> = (m..m + width).collect();
    for q in 0..m {
        c.h(q)?;
    }
    for (j, power) in powers.iter().enumerate() {
        append_controlled(&mut c, power, j, &targets)?;
    }
    append_reversed_inverse_qft(&mut c, m)?;
    Ok(c)
}

/// As [`phase_estimation_powers`], with `prep` applied to the target register first.
///
/// The layout is unchanged: evaluation qubits `0..m`, target qubits `m..m + width`, and
/// `m` classical bits. `prep` acts on the target register before the controlled powers.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `m` is 0 or above 63,
/// [`AlgoError::RegisterMismatch`] when `powers` does not hold `m` circuits, their widths
/// differ, or `prep.num_qubits()` differs from that width, and
/// [`AlgoError::NotControllable`] when `prep` or any circuit in `powers` holds a
/// measurement, reset or control flow.
pub fn phase_estimation_powers_from(
    m: usize,
    prep: &Circuit,
    powers: &[Circuit],
) -> Result<Circuit, AlgoError> {
    let width = check_powers(m, powers)?;
    if prep.num_qubits() != width {
        return Err(AlgoError::RegisterMismatch {
            expected: width,
            got: prep.num_qubits(),
        });
    }
    let mut c = Circuit::new(m + width, m);
    let targets: Vec<Qubit> = (m..m + width).collect();
    append_remapped(&mut c, prep, &targets)?;
    for q in 0..m {
        c.h(q)?;
    }
    for (j, power) in powers.iter().enumerate() {
        append_controlled(&mut c, power, j, &targets)?;
    }
    append_reversed_inverse_qft(&mut c, m)?;
    Ok(c)
}

/// Iterative phase estimation (`docs/variational-extensions.md`, D6): the bits of
/// `φ = 0.b_1 b_2 … b_m` (`m = num_bits`) read one at a time through a single ancilla,
/// with `powers[j]` the caller's circuit for `U^{2^j}` as in [`phase_estimation_powers`].
///
/// Qubit 0 is the ancilla, the target register is qubits `1..1 + width`, and the circuit
/// has `m` classical bits. Iteration `i = m, m − 1, …, 1` applies `h` to the ancilla, the
/// controlled `powers[i − 1]`, then for every bit `l > i` already measured a
/// `Phase(−2π / 2^{l−i+1})` on the ancilla conditioned on clbit `l − 1` being 1, then `h`,
/// measures the ancilla into clbit `i − 1` and resets it (except after the last
/// iteration). Clbit `j` thus holds `b_{j+1}`: the count keys equal those of
/// [`phase_estimation`] for the same `U`, the distribution is the same key for key, and
/// [`phase_from_bits`] decodes both.
///
/// The target register starts in `|0…0⟩`; [`iterative_phase_estimation_from`] prepares
/// another state.
///
/// Fails as [`phase_estimation_powers`].
pub fn iterative_phase_estimation(
    num_bits: usize,
    powers: &[Circuit],
) -> Result<Circuit, AlgoError> {
    let width = check_powers(num_bits, powers)?;
    iterative_phase_estimation_from(num_bits, &Circuit::new(width, 0), powers)
}

/// As [`iterative_phase_estimation`], with `prep` applied to the target register first.
///
/// Fails as [`phase_estimation_powers_from`].
pub fn iterative_phase_estimation_from(
    num_bits: usize,
    prep: &Circuit,
    powers: &[Circuit],
) -> Result<Circuit, AlgoError> {
    let m = num_bits;
    let width = check_powers(m, powers)?;
    if prep.num_qubits() != width {
        return Err(AlgoError::RegisterMismatch {
            expected: width,
            got: prep.num_qubits(),
        });
    }
    const ANCILLA: Qubit = 0;
    let mut c = Circuit::new(1 + width, m);
    let targets: Vec<Qubit> = (1..1 + width).collect();
    append_remapped(&mut c, prep, &targets)?;
    for i in (1..=m).rev() {
        c.h(ANCILLA)?;
        append_controlled(&mut c, &powers[i - 1], ANCILLA, &targets)?;
        for l in i + 1..=m {
            let correction = Op::Gate {
                gate: Gate::Phase(Angle::from(-2.0 * PI / 2f64.powi((l - i + 1) as i32))),
                target: ANCILLA,
            };
            c.if_else(Condition::bit(l - 1, true), vec![correction], Vec::new())?;
        }
        c.h(ANCILLA)?;
        c.measure(ANCILLA, i - 1)?;
        if i > 1 {
            c.reset(ANCILLA)?;
        }
    }
    Ok(c)
}

/// The phase `k / 2^m` that the evaluation register value `bits` stands for (bit `j` of
/// `bits` is clbit `j`, i.e. evaluation qubit `j`; `m = num_evaluation`). Evaluation
/// qubit 0 is the most significant bit of `k`, so a count key such as `"110"` (clbit 2
/// first) is `bits = 0b110`, `k = 0b011` and the phase 3/8.
///
/// Fails with [`AlgoError::InvalidRegisterSize`] when `num_evaluation` is 0 or above 63,
/// and with [`AlgoError::MaskOutOfRange`] when `bits` does not fit in it.
pub fn phase_from_bits(bits: u64, num_evaluation: usize) -> Result<f64, AlgoError> {
    check_register(num_evaluation)?;
    crate::error::check_mask(bits, num_evaluation)?;
    let k = bits.reverse_bits() >> (64 - num_evaluation);
    Ok(k as f64 / 2f64.powi(num_evaluation as i32))
}

/// Checks `1 ≤ m ≤ 63`, that `powers` holds `m` circuits and that their widths agree;
/// returns that width.
fn check_powers(m: usize, powers: &[Circuit]) -> Result<usize, AlgoError> {
    check_register(m)?;
    if powers.len() != m {
        return Err(AlgoError::RegisterMismatch {
            expected: m,
            got: powers.len(),
        });
    }
    let width = powers[0].num_qubits();
    if let Some(p) = powers.iter().find(|p| p.num_qubits() != width) {
        return Err(AlgoError::RegisterMismatch {
            expected: width,
            got: p.num_qubits(),
        });
    }
    Ok(width)
}

/// Qiskit's inverse QFT followed by its reversal of the qubits `0..m`: the gates of
/// [`crate::append_inverse_qft`] without the swaps, on the qubits in reverse order.
fn append_reversed_inverse_qft(c: &mut Circuit, m: usize) -> Result<(), AlgoError> {
    let qubits: Vec<Qubit> = (0..m).rev().collect();
    for j in 0..m {
        for k in 0..j {
            c.cp(-PI / 2f64.powi((j - k) as i32), qubits[k], qubits[j])?;
        }
        c.h(qubits[j])?;
    }
    Ok(())
}

/// Appends `prep`'s ops onto `targets` (`prep` qubit `q` → `targets[q]`).
///
/// Fails with [`AlgoError::RegisterMismatch`] when `targets` has a length other than
/// `prep.num_qubits()`, and [`AlgoError::NotControllable`] for a measurement, reset or
/// control-flow op.
fn append_remapped(c: &mut Circuit, prep: &Circuit, targets: &[Qubit]) -> Result<(), AlgoError> {
    if targets.len() != prep.num_qubits() {
        return Err(AlgoError::RegisterMismatch {
            expected: prep.num_qubits(),
            got: targets.len(),
        });
    }
    for (index, op) in prep.ops().iter().enumerate() {
        match *op {
            Op::Gate { gate, target } => {
                c.gate(gate, targets[target])?;
            }
            Op::Cx { control, target } => {
                c.cx(targets[control], targets[target])?;
            }
            Op::Cz { a, b } => {
                c.cz(targets[a], targets[b])?;
            }
            Op::Swap { a, b } => {
                c.swap(targets[a], targets[b])?;
            }
            Op::Mcp { ref qubits, lambda } => {
                let qs: Vec<Qubit> = qubits.iter().map(|&q| targets[q]).collect();
                c.mcp(lambda, &qs)?;
            }
            Op::Barrier => {
                c.barrier()?;
            }
            Op::Delay { qubit, duration } => {
                c.push(Op::Delay {
                    qubit: targets[qubit],
                    duration,
                })?;
            }
            _ => return Err(AlgoError::NotControllable { index }),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_sim::StateVector;

    const TOL: f64 = 1e-12;

    fn z_powers(m: usize) -> Vec<Circuit> {
        (0..m)
            .map(|j| {
                let mut p = Circuit::new(1, 0);
                for _ in 0..(1usize << j) {
                    p.z(0).unwrap();
                }
                p
            })
            .collect()
    }

    fn eval_marginals(c: &Circuit, m: usize) -> Vec<f64> {
        let sv = StateVector::from_circuit(c).unwrap();
        let denom = 1usize << m;
        let mask = denom - 1;
        let mut marginals = vec![0.0; denom];
        for (idx, a) in sv.amplitudes().iter().enumerate() {
            marginals[idx & mask] += a.norm_sqr();
        }
        marginals
    }

    #[test]
    fn empty_prep_matches_phase_estimation_powers_op_for_op() {
        let m = 3;
        let mut u = Circuit::new(2, 0);
        u.rz(0.7, 0).unwrap().cx(0, 1).unwrap().p(1.1, 1).unwrap();
        let powers: Vec<Circuit> = (0..m)
            .map(|j| {
                let mut p = Circuit::new(2, 0);
                for _ in 0..(1usize << j) {
                    for op in u.ops() {
                        p.push(op.clone()).unwrap();
                    }
                }
                p
            })
            .collect();

        let empty_prep = Circuit::new(2, 0);
        let base = phase_estimation_powers(m, &powers).unwrap();
        let from = phase_estimation_powers_from(m, &empty_prep, &powers).unwrap();

        assert_eq!(from.num_qubits(), base.num_qubits());
        assert_eq!(from.num_clbits(), base.num_clbits());
        assert_eq!(from.ops(), base.ops());
    }

    #[test]
    fn prep_x_with_z_reads_phase_half() {
        let m = 3;
        let mut prep = Circuit::new(1, 0);
        prep.x(0).unwrap();
        let powers = z_powers(m);

        let c = phase_estimation_powers_from(m, &prep, &powers).unwrap();
        let marginals = eval_marginals(&c, m);

        let peaks: Vec<(usize, f64)> = marginals
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.5)
            .map(|(i, &p)| (i, p))
            .collect();
        assert_eq!(peaks.len(), 1, "expected one peak, got {peaks:?}");
        let (outcome, prob) = peaks[0];
        assert!(
            (prob - 1.0).abs() < TOL,
            "peak probability {prob} not within {TOL:e} of 1"
        );
        for (i, &p) in marginals.iter().enumerate() {
            if i != outcome {
                assert!(p < TOL, "non-peak outcome {i} has probability {p:e}");
            }
        }
        let phase = phase_from_bits(outcome as u64, m).unwrap();
        assert!(
            (phase - 0.5).abs() < TOL,
            "decoded phase {phase} != 0.5 (outcome {outcome:#b})"
        );
    }

    #[test]
    fn prep_error_cases() {
        let powers = z_powers(3);

        let wrong_width = Circuit::new(2, 0);
        assert_eq!(
            phase_estimation_powers_from(3, &wrong_width, &powers),
            Err(AlgoError::RegisterMismatch {
                expected: 1,
                got: 2,
            })
        );

        let mut with_measure = Circuit::new(1, 1);
        with_measure.x(0).unwrap().measure(0, 0).unwrap();
        assert_eq!(
            phase_estimation_powers_from(3, &with_measure, &powers),
            Err(AlgoError::NotControllable { index: 1 })
        );

        let mut with_reset = Circuit::new(1, 0);
        with_reset.reset(0).unwrap();
        assert_eq!(
            phase_estimation_powers_from(3, &with_reset, &powers),
            Err(AlgoError::NotControllable { index: 0 })
        );
    }

    #[test]
    fn dropping_prep_changes_estimated_phase() {
        let m = 3;
        let powers = z_powers(m);

        let empty = Circuit::new(1, 0);
        let mut prep = Circuit::new(1, 0);
        prep.x(0).unwrap();

        let without_prep = eval_marginals(
            &phase_estimation_powers_from(m, &empty, &powers).unwrap(),
            m,
        );
        let with_prep =
            eval_marginals(&phase_estimation_powers_from(m, &prep, &powers).unwrap(), m);

        // Without prep, |0⟩ is the +1 eigenstate of Z (phase 0, outcome 0b000).
        // With prep = X, |1⟩ is the -1 eigenstate of Z (phase 1/2, outcome 0b001).
        assert!((without_prep[0] - 1.0).abs() < TOL);
        assert!(with_prep[0] < TOL);
        assert!((with_prep[1] - 1.0).abs() < TOL);
        assert!(without_prep[1] < TOL);
    }
}
