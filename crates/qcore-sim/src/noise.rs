//! Noise models for trajectory simulation: Pauli channels after gates and readout
//! errors on measured bits.
//!
//! Each shot samples its errors from the seeded generator before the state is touched,
//! one draw per noisy gate, and inserts them as ordinary X/Y/Z gates. Averaged over
//! shots this is exactly the channel `ρ → (1 − Σ p) ρ + Σ p_P · P ρ P`, the noisy
//! circuit runs on the normal fast path, and memory stays at 2^n amplitudes.

use crate::rng::RandomSource;
use qcore_ir::{Circuit, Gate, Op, Qubit};
use std::fmt;

/// Errors raised when building a noise model.
#[derive(Clone, Debug, PartialEq)]
pub enum NoiseError {
    /// A probability is not a finite number in [0, 1].
    InvalidProbability { value: f64 },
    /// The error probabilities of a channel add up to more than 1.
    ProbabilitiesExceedOne { total: f64 },
    /// A Pauli label is empty, not over `IXYZ`, the identity, or of the wrong length.
    InvalidPauliLabel { label: String },
    /// A channel acts on a different number of qubits than its slot needs.
    WrongChannelSize { expected: usize, found: usize },
}

impl fmt::Display for NoiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NoiseError::InvalidProbability { value } => {
                write!(f, "probability {value} is not a finite number in [0, 1]")
            }
            NoiseError::ProbabilitiesExceedOne { total } => {
                write!(f, "error probabilities add up to {total}, more than 1")
            }
            NoiseError::InvalidPauliLabel { label } => write!(
                f,
                "invalid Pauli error label {label:?}: use I, X, Y, Z, not all I, same length"
            ),
            NoiseError::WrongChannelSize { expected, found } => write!(
                f,
                "channel acts on {found} qubits, this error needs {expected}"
            ),
        }
    }
}

impl std::error::Error for NoiseError {}

fn probability(value: f64) -> Result<f64, NoiseError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(NoiseError::InvalidProbability { value })
    }
}

/// One-qubit Paulis an error can apply (the identity is "no error").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pauli {
    X,
    Y,
    Z,
}

/// A Pauli channel on one or two qubits: with probability `p_P` the Pauli string `P`
/// follows the gate, otherwise nothing does.
#[derive(Clone, Debug, PartialEq)]
pub struct PauliChannel {
    num_qubits: usize,
    /// (Pauli on each of the gate's qubits, in the gate's qubit order; probability).
    terms: Vec<(Vec<Option<Pauli>>, f64)>,
}

impl PauliChannel {
    /// A channel from `(label, probability)` pairs. Labels follow Qiskit: one character
    /// per qubit from `IXYZ`, the rightmost character acting on the gate's first qubit
    /// (`"ZX"` on `cx(c, t)` is X on `c`, Z on `t`). The identity takes the remaining
    /// probability, so it is not listed.
    pub fn new(terms: &[(&str, f64)]) -> Result<Self, NoiseError> {
        let num_qubits = terms.first().map_or(1, |(label, _)| label.len());
        let mut parsed = Vec::with_capacity(terms.len());
        let mut total = 0.0;
        for &(label, p) in terms {
            let bad = || NoiseError::InvalidPauliLabel {
                label: label.to_owned(),
            };
            if label.len() != num_qubits || !(1..=2).contains(&num_qubits) {
                return Err(bad());
            }
            let paulis = label
                .chars()
                .rev()
                .map(|ch| match ch {
                    'I' => Ok(None),
                    'X' => Ok(Some(Pauli::X)),
                    'Y' => Ok(Some(Pauli::Y)),
                    'Z' => Ok(Some(Pauli::Z)),
                    _ => Err(bad()),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if paulis.iter().all(Option::is_none) {
                return Err(bad());
            }
            total += probability(p)?;
            parsed.push((paulis, p));
        }
        if total > 1.0 + 1e-12 {
            return Err(NoiseError::ProbabilitiesExceedOne { total });
        }
        Ok(PauliChannel {
            num_qubits,
            terms: parsed,
        })
    }

    /// Depolarizing channel `ρ → (1 − p) ρ + p · I / 2^n` on `num_qubits` (1 or 2),
    /// Qiskit's convention: each of the 4^n − 1 non-identity Paulis has probability
    /// `p / 4^n`, so `p` may go up to `4^n / (4^n − 1)`.
    pub fn depolarizing(num_qubits: usize, p: f64) -> Result<Self, NoiseError> {
        if !(1..=2).contains(&num_qubits) {
            return Err(NoiseError::WrongChannelSize {
                expected: 2,
                found: num_qubits,
            });
        }
        let dim = 4usize.pow(num_qubits as u32);
        if !p.is_finite() || p < 0.0 || p > dim as f64 / (dim - 1) as f64 {
            return Err(NoiseError::InvalidProbability { value: p });
        }
        let each = p / dim as f64;
        let labels: Vec<String> = (1..dim)
            .map(|k| {
                (0..num_qubits)
                    .rev()
                    .map(|q| ['I', 'X', 'Y', 'Z'][(k >> (2 * q)) & 3])
                    .collect()
            })
            .collect();
        let terms: Vec<(&str, f64)> = labels.iter().map(|l| (l.as_str(), each)).collect();
        Self::new(&terms)
    }

    /// X with probability `p`.
    pub fn bit_flip(p: f64) -> Result<Self, NoiseError> {
        Self::new(&[("X", p)])
    }

    /// Z with probability `p` (also phase damping: Z with probability (1 − √(1 − λ)) / 2).
    pub fn phase_flip(p: f64) -> Result<Self, NoiseError> {
        Self::new(&[("Z", p)])
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// One draw: the Pauli string to apply, or `None` for no error.
    fn sample(&self, rng: &mut dyn RandomSource) -> Option<&[Option<Pauli>]> {
        let r = rng.next_f64();
        let mut below = 0.0;
        for (paulis, p) in &self.terms {
            below += p;
            if r < below {
                return Some(paulis);
            }
        }
        None
    }
}

/// Misreading a measured bit: it is recorded flipped with these probabilities. The
/// state is not affected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadoutError {
    p1_given_0: f64,
    p0_given_1: f64,
}

impl ReadoutError {
    /// Records 1 for a true 0 with probability `p1_given_0`, 0 for a true 1 with
    /// probability `p0_given_1`.
    pub fn new(p1_given_0: f64, p0_given_1: f64) -> Result<Self, NoiseError> {
        Ok(ReadoutError {
            p1_given_0: probability(p1_given_0)?,
            p0_given_1: probability(p0_given_1)?,
        })
    }

    /// One draw: the recorded bit for a true `bit`.
    fn read(&self, bit: bool, rng: &mut dyn RandomSource) -> bool {
        let flip = if bit {
            self.p0_given_1
        } else {
            self.p1_given_0
        };
        if rng.next_f64() < flip {
            !bit
        } else {
            bit
        }
    }
}

/// Which errors a backend adds: one Pauli channel after every one-qubit gate, one after
/// every two-qubit gate (`cx`, `cz`, `swap` and two-qubit `cp`/`mcp`; multi-controlled
/// phases on more qubits get none), and a readout error on every measured clbit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseModel {
    one_qubit: Option<PauliChannel>,
    two_qubit: Option<PauliChannel>,
    readout: Option<ReadoutError>,
}

impl NoiseModel {
    /// No errors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `channel` (on one qubit) after every one-qubit gate.
    pub fn with_one_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 1)?;
        self.one_qubit = Some(channel);
        Ok(self)
    }

    /// Adds `channel` (on two qubits) after every two-qubit gate.
    pub fn with_two_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 2)?;
        self.two_qubit = Some(channel);
        Ok(self)
    }

    /// Adds `error` to every measured clbit.
    pub fn with_readout_error(mut self, error: ReadoutError) -> Self {
        self.readout = Some(error);
        self
    }

    /// True when any gate has an error channel (each shot then needs its own run).
    pub fn has_gate_errors(&self) -> bool {
        self.one_qubit.is_some() || self.two_qubit.is_some()
    }

    /// The circuit with one sampled error after each noisy gate, as X/Y/Z gates; one
    /// draw from `rng` per noisy gate, in op order.
    pub(crate) fn sample_errors(&self, circuit: &Circuit, rng: &mut dyn RandomSource) -> Circuit {
        let mut out = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
        let valid =
            "ops of a valid circuit, and Paulis on their qubits, are valid on the same registers";
        for op in circuit.ops() {
            out.push(op.clone()).expect(valid);
            let qubits = op.qubits();
            let channel = match op {
                Op::Measure { .. } | Op::Reset { .. } | Op::Barrier => None,
                _ if qubits.len() == 1 => self.one_qubit.as_ref(),
                _ if qubits.len() == 2 => self.two_qubit.as_ref(),
                _ => None,
            };
            if let Some(paulis) = channel.and_then(|c| c.sample(rng)) {
                for (&q, pauli) in qubits.iter().zip(paulis) {
                    if let Some(p) = pauli {
                        out.push(pauli_op(*p, q)).expect(valid);
                    }
                }
            }
        }
        out
    }

    /// Applies the readout error to every clbit a measurement writes, one draw each in
    /// clbit order.
    pub(crate) fn misread(
        &self,
        clbits: &mut [bool],
        measured: &[bool],
        rng: &mut dyn RandomSource,
    ) {
        if let Some(r) = &self.readout {
            for (bit, _) in clbits.iter_mut().zip(measured).filter(|(_, &m)| m) {
                *bit = r.read(*bit, rng);
            }
        }
    }
}

fn expect_size(channel: &PauliChannel, expected: usize) -> Result<(), NoiseError> {
    if channel.num_qubits == expected {
        Ok(())
    } else {
        Err(NoiseError::WrongChannelSize {
            expected,
            found: channel.num_qubits,
        })
    }
}

fn pauli_op(p: Pauli, target: Qubit) -> Op {
    let gate = match p {
        Pauli::X => Gate::X,
        Pauli::Y => Gate::Y,
        Pauli::Z => Gate::Z,
    };
    Op::Gate { gate, target }
}

/// Clbits written by some measurement of `circuit`.
pub(crate) fn measured_clbits(circuit: &Circuit) -> Vec<bool> {
    let mut measured = vec![false; circuit.num_clbits()];
    for op in circuit.ops() {
        if let Op::Measure { clbit, .. } = *op {
            measured[clbit] = true;
        }
    }
    measured
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SeededRng;

    #[test]
    fn depolarizing_follows_qiskits_convention() {
        for (n, terms) in [(1, 3), (2, 15)] {
            let dim = 4f64.powi(n as i32);
            let ch = PauliChannel::depolarizing(n, 0.3).unwrap();
            assert_eq!(ch.terms.len(), terms);
            assert!(ch.terms.iter().all(|(_, p)| *p == 0.3 / dim));
            // p = 4^n / (4^n − 1) is the full depolarizer: every Pauli equally likely.
            let full = PauliChannel::depolarizing(n, dim / (dim - 1.0)).unwrap();
            let total: f64 = full.terms.iter().map(|(_, p)| p).sum();
            assert!((total - 1.0).abs() < 1e-15);
            assert!(PauliChannel::depolarizing(n, dim / (dim - 1.0) + 1e-9).is_err());
        }
        assert!(PauliChannel::depolarizing(3, 0.1).is_err());
    }

    #[test]
    fn labels_put_the_rightmost_character_on_the_first_qubit() {
        let ch = PauliChannel::new(&[("ZX", 0.5)]).unwrap();
        assert_eq!(ch.terms[0].0, vec![Some(Pauli::X), Some(Pauli::Z)]);
        let ch = PauliChannel::new(&[("IY", 0.5)]).unwrap();
        assert_eq!(ch.terms[0].0, vec![Some(Pauli::Y), None]);
    }

    #[test]
    fn invalid_channels_and_models_are_rejected() {
        let label = |l: &str| NoiseError::InvalidPauliLabel { label: l.into() };
        assert_eq!(PauliChannel::new(&[("I", 0.1)]), Err(label("I")));
        assert_eq!(PauliChannel::new(&[("XQ", 0.1)]), Err(label("XQ")));
        assert_eq!(
            PauliChannel::new(&[("X", 0.1), ("ZZ", 0.1)]),
            Err(label("ZZ"))
        );
        assert_eq!(PauliChannel::new(&[("XYZ", 0.1)]), Err(label("XYZ")));
        assert_eq!(
            PauliChannel::new(&[("X", 0.6), ("Z", 0.6)]),
            Err(NoiseError::ProbabilitiesExceedOne { total: 1.2 })
        );
        assert_eq!(
            PauliChannel::bit_flip(-0.1),
            Err(NoiseError::InvalidProbability { value: -0.1 })
        );
        assert!(PauliChannel::phase_flip(f64::NAN).is_err());
        assert!(ReadoutError::new(0.1, 1.5).is_err());
        let one = PauliChannel::bit_flip(0.1).unwrap();
        let two = PauliChannel::depolarizing(2, 0.1).unwrap();
        assert_eq!(
            NoiseModel::new().with_two_qubit_error(one.clone()),
            Err(NoiseError::WrongChannelSize {
                expected: 2,
                found: 1
            })
        );
        assert!(NoiseModel::new().with_one_qubit_error(two).is_err());
        assert!(NoiseModel::new().with_one_qubit_error(one).is_ok());
    }

    #[test]
    fn readout_flips_each_value_with_its_own_probability() {
        let r = ReadoutError::new(0.1, 0.4).unwrap();
        let mut rng = SeededRng::new(3);
        let n = 40_000;
        let ones_from_0 = (0..n).filter(|_| r.read(false, &mut rng)).count() as f64 / n as f64;
        let zeros_from_1 = (0..n).filter(|_| !r.read(true, &mut rng)).count() as f64 / n as f64;
        // 5 sigma at 40 000 draws: 0.0075 for p = 0.1, 0.0122 for p = 0.4.
        assert!((ones_from_0 - 0.1).abs() < 0.0075, "P(1|0) = {ones_from_0}");
        assert!(
            (zeros_from_1 - 0.4).abs() < 0.0122,
            "P(0|1) = {zeros_from_1}"
        );
    }

    #[test]
    fn each_noisy_gate_takes_exactly_one_draw() {
        // h, cx, a three-qubit mcz (no channel), a barrier, a measurement. Full
        // depolarizers always insert an error, so the expected shape is exact.
        let mut c = Circuit::new(3, 1);
        c.h(0).unwrap().cx(0, 1).unwrap().mcz(&[0, 1, 2]).unwrap();
        c.barrier().unwrap().measure(2, 0).unwrap();
        let model = NoiseModel::new()
            .with_one_qubit_error(PauliChannel::depolarizing(1, 4.0 / 3.0).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::depolarizing(2, 16.0 / 15.0).unwrap())
            .unwrap();
        let mut rng = SeededRng::new(8);
        let noisy = model.sample_errors(&c, &mut rng);
        let mut fresh = SeededRng::new(8);
        fresh.next_f64();
        fresh.next_f64();
        assert_eq!(
            rng.next_f64(),
            fresh.next_f64(),
            "two noisy gates, two draws"
        );
        let ops = noisy.ops();
        assert_eq!(ops[0], c.ops()[0]);
        assert!(
            matches!(ops[1], Op::Gate { target: 0, .. }),
            "error after h"
        );
        let mcz = ops
            .iter()
            .position(|op| matches!(op, Op::Mcp { .. }))
            .unwrap();
        assert!(mcz >= 4, "cx gets one or two Paulis");
        assert_eq!(
            &ops[mcz..],
            &c.ops()[2..],
            "nothing after mcz, barrier, measure"
        );
    }
}
