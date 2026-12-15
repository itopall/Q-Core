//! Amplitude estimation.
//!
//! `A` prepares `A|0⟩` on `n` qubits and a phase oracle `χ` flips the sign of the good
//! basis states, so `a = ‖P_good A|0⟩‖² = sin²θ`. The Grover operator
//! `Q = A (2|0⟩⟨0| − I) A† χ` rotates by `2θ` in the plane of the good and bad parts, so
//! its eigenphases are `±2θ` and `Q^k A|0⟩` is good with probability `sin²((2k+1)θ)`.
//!
//! Two ways to read `θ`: phase estimation of `Q` ([`amplitude_estimation`]), or counts of
//! good outcomes at several powers of `Q` combined by maximum likelihood ([`mlae`]).
//! This crate builds circuits and reads counts; running the shots belongs to the caller.

use crate::error::check_mask;
use crate::phase::{phase_estimation_powers_from, phase_from_bits};
use crate::{check_register, AlgoError};
use qcore_ir::{Circuit, Gate, Op, Qubit};
use std::f64::consts::{FRAC_PI_2, PI};

/// Phase oracle for a list of basis states: flips the sign of each state in `good`.
///
/// Built like the oracle of [`crate::grover`]: the zero bits of a state are flipped by `X`,
/// a multi-controlled `Z` marks it, and the `X` gates are undone. Qubit `q` is bit `q` of
/// the state. No measurements, so `append_controlled` accepts it.
pub fn good_state_oracle(n: usize, good: &[u64]) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    if good.is_empty() {
        return Err(AlgoError::NoMarkedStates);
    }
    let mut sorted = good.to_vec();
    sorted.sort_unstable();
    for pair in sorted.windows(2) {
        if pair[0] == pair[1] {
            return Err(AlgoError::DuplicateMarkedState { state: pair[0] });
        }
    }
    for &g in &sorted {
        check_mask(g, n)?;
    }
    let all: Vec<Qubit> = (0..n).collect();
    let mut c = Circuit::new(n, 0);
    for &g in good {
        for q in (0..n).filter(|q| g >> q & 1 == 0) {
            c.x(q)?;
        }
        c.mcz(&all)?;
        for q in (0..n).filter(|q| g >> q & 1 == 0) {
            c.x(q)?;
        }
    }
    Ok(c)
}

/// The inverse of a circuit of unitary ops: reversed, with each gate inverted.
fn inverse(c: &Circuit) -> Result<Vec<Op>, AlgoError> {
    let mut ops = Vec::with_capacity(c.ops().len());
    for (index, op) in c.ops().iter().enumerate().rev() {
        ops.push(match op {
            Op::Gate { gate, target } => {
                let inv = match *gate {
                    Gate::S => Gate::Sdg,
                    Gate::Sdg => Gate::S,
                    Gate::T => Gate::Tdg,
                    Gate::Tdg => Gate::T,
                    Gate::Rx(a) => Gate::Rx(a.scaled(-1.0)),
                    Gate::Ry(a) => Gate::Ry(a.scaled(-1.0)),
                    Gate::Rz(a) => Gate::Rz(a.scaled(-1.0)),
                    Gate::Phase(a) => Gate::Phase(a.scaled(-1.0)),
                    other => other, // I, X, Y, Z and H are their own inverses.
                };
                Op::Gate {
                    gate: inv,
                    target: *target,
                }
            }
            Op::Mcp { qubits, lambda } => Op::Mcp {
                qubits: qubits.clone(),
                lambda: lambda.scaled(-1.0),
            },
            Op::Cx { .. } | Op::Cz { .. } | Op::Swap { .. } | Op::Barrier | Op::Delay { .. } => {
                op.clone()
            }
            _ => return Err(AlgoError::NotControllable { index }),
        });
    }
    Ok(ops)
}

/// Checks that `c` holds only ops with a controlled form, naming the first that has none.
fn check_unitary(c: &Circuit) -> Result<(), AlgoError> {
    inverse(c).map(|_| ())
}

/// `Q = A (2|0⟩⟨0| − I) A† χ` as a circuit on the state qubits, exact including sign.
///
/// `2|0⟩⟨0| − I = −(I − 2|0⟩⟨0|)`; `X…X · MCZ · X…X` gives `I − 2|0⟩⟨0|` and the circuit
/// IR has no global phase, so the `−1` is written as the gate sequence `Z X Z X` on
/// qubit 0 (`ZXZX = −I`). [`crate::append_controlled`] then controls it exactly, as a `Z` on the
/// control, which is what puts the eigenphases at `±2θ` instead of `π ± 2θ`.
///
/// Fails with [`AlgoError::RegisterMismatch`] when the widths differ and with
/// [`AlgoError::NotControllable`] when `state_prep` or `oracle` holds a measurement, a
/// reset or control flow.
pub fn grover_operator(state_prep: &Circuit, oracle: &Circuit) -> Result<Circuit, AlgoError> {
    let n = state_prep.num_qubits();
    check_register(n)?;
    if oracle.num_qubits() != n {
        return Err(AlgoError::RegisterMismatch {
            expected: n,
            got: oracle.num_qubits(),
        });
    }
    let a_inv = inverse(state_prep)?;
    check_unitary(oracle)?;
    let all: Vec<Qubit> = (0..n).collect();
    let mut q = Circuit::new(n, 0);
    for op in oracle.ops() {
        q.push(op.clone())?;
    }
    for op in a_inv {
        q.push(op)?;
    }
    for &t in &all {
        q.x(t)?;
    }
    q.mcz(&all)?;
    for &t in &all {
        q.x(t)?;
    }
    q.z(0)?.x(0)?.z(0)?.x(0)?;
    for op in state_prep.ops() {
        q.push(op.clone())?;
    }
    Ok(q)
}

/// `A`, then `Q` applied `k` times, on `n` qubits and `n` classical bits (no measurements:
/// the caller measures and decides which outcomes are good).
pub fn grover_power(
    state_prep: &Circuit,
    oracle: &Circuit,
    k: usize,
) -> Result<Circuit, AlgoError> {
    let q = grover_operator(state_prep, oracle)?;
    let n = state_prep.num_qubits();
    let mut c = Circuit::new(n, n);
    for op in state_prep.ops() {
        c.push(op.clone())?;
    }
    for _ in 0..k {
        for op in q.ops() {
            c.push(op.clone())?;
        }
    }
    Ok(c)
}

/// `A`, then phase estimation of `Q` on `m` evaluation qubits.
///
/// Evaluation qubits are `0..m`, the state qubits `m..m+n`; `m` classical bits. Control
/// qubit `j` applies `Q` `2^j` times. Read an outcome with [`amplitude_from_bits`].
pub fn amplitude_estimation(
    m: usize,
    state_prep: &Circuit,
    oracle: &Circuit,
) -> Result<Circuit, AlgoError> {
    check_register(m)?;
    let q = grover_operator(state_prep, oracle)?;
    let powers: Vec<Circuit> = (0..m)
        .map(|j| {
            let mut p = Circuit::new(q.num_qubits(), 0);
            for _ in 0..(1u64 << j) {
                for op in q.ops() {
                    p.push(op.clone())?;
                }
            }
            Ok(p)
        })
        .collect::<Result<_, AlgoError>>()?;
    phase_estimation_powers_from(m, state_prep, &powers)
}

/// `sin²(π k / 2^m)`, with `k` read as [`phase_from_bits`] reads it.
///
/// `k` and `2^m − k` give the same value, as the two eigenphases `±2θ` demand.
pub fn amplitude_from_bits(bits: u64, m: usize) -> Result<f64, AlgoError> {
    let phase = phase_from_bits(bits, m)?;
    Ok((PI * phase).sin().powi(2))
}

/// Good outcomes counted at one power of `Q`: `hits` of `shots` runs of
/// [`grover_power`]`(k)` ended in a good state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerCount {
    /// Grover power.
    pub k: usize,
    /// Number of runs.
    pub shots: u64,
    /// Runs that ended in a good state.
    pub hits: u64,
}

/// Result of [`mlae`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmplitudeEstimate {
    /// The angle `θ ∈ [0, π/2]` with `a = sin²θ`.
    pub theta: f64,
    /// The amplitude estimate `sin²θ`.
    pub amplitude: f64,
    /// Cramér–Rao bound `|sin 2θ| / (2·sqrt(Σ N_k (2k+1)²))` on the amplitude's
    /// standard error; 0 at `a ∈ {0, 1}`.
    pub std_error: f64,
}

/// `count · ln p`, with `0 · ln 0 = 0`.
fn xlogy(count: u64, p: f64) -> f64 {
    if count == 0 {
        0.0
    } else {
        count as f64 * p.ln()
    }
}

fn log_likelihood(data: &[PowerCount], theta: f64) -> f64 {
    data.iter()
        .map(|d| {
            let s = ((2 * d.k + 1) as f64 * theta).sin();
            let p = s * s;
            xlogy(d.hits, p) + xlogy(d.shots - d.hits, 1.0 - p)
        })
        .sum()
}

/// Maximum-likelihood estimate of `θ` from good-outcome counts at several Grover powers.
///
/// Maximises `Π sin²((2k+1)θ)^{h_k} cos²((2k+1)θ)^{N_k−h_k}` over `θ ∈ [0, π/2]`: a fixed
/// grid of `4·Σ(2k+1)` cells, then golden-section refinement around the best grid point
/// (the first, on ties). No randomness: the result is a pure function of `data`.
///
/// Data at a single power `k > 0` cannot tell `θ` from its aliases `θ + jπ/(2k+1)`; include
/// `k = 0` (the usual schedule is `0, 1, 2, 4, …`).
pub fn mlae(data: &[PowerCount]) -> Result<AmplitudeEstimate, AlgoError> {
    if data.is_empty() {
        return Err(AlgoError::EmptyData);
    }
    for d in data {
        if d.shots == 0 {
            return Err(AlgoError::ZeroShots);
        }
        if d.hits > d.shots {
            return Err(AlgoError::HitsExceedShots {
                k: d.k,
                shots: d.shots,
                hits: d.hits,
            });
        }
    }
    let cells = data
        .iter()
        .fold(0usize, |acc, d| {
            acc.saturating_add(d.k.saturating_mul(2).saturating_add(1))
        })
        .saturating_mul(4);
    let step = FRAC_PI_2 / cells as f64;

    let (mut best_i, mut best_l) = (0usize, f64::NEG_INFINITY);
    for i in 0..=cells {
        let l = log_likelihood(data, i as f64 * step);
        if l > best_l {
            (best_i, best_l) = (i, l);
        }
    }
    let mut lo = (best_i.saturating_sub(1) as f64 * step).max(0.0);
    let mut hi = ((best_i + 1) as f64 * step).min(FRAC_PI_2);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    let (mut x1, mut x2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
    let (mut l1, mut l2) = (log_likelihood(data, x1), log_likelihood(data, x2));
    for _ in 0..200 {
        if hi - lo < 1e-15 {
            break;
        }
        if l1 < l2 {
            lo = x1;
            (x1, l1) = (x2, l2);
            x2 = lo + phi * (hi - lo);
            l2 = log_likelihood(data, x2);
        } else {
            hi = x2;
            (x2, l2) = (x1, l1);
            x1 = hi - phi * (hi - lo);
            l1 = log_likelihood(data, x1);
        }
    }
    let refined = 0.5 * (lo + hi);
    let theta = if log_likelihood(data, refined) > best_l {
        refined
    } else {
        best_i as f64 * step
    };

    let info: f64 = data
        .iter()
        .map(|d| d.shots as f64 * ((2 * d.k + 1) as f64).powi(2))
        .sum();
    Ok(AmplitudeEstimate {
        theta,
        amplitude: theta.sin().powi(2),
        std_error: (2.0 * theta).sin().abs() / (2.0 * info.sqrt()),
    })
}
