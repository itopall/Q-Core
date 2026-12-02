//! Noise models for trajectory simulation: Pauli or Kraus channels after gates and
//! readout errors on measured bits.
//!
//! Pauli channels: each shot samples its errors from the seeded generator before the
//! state is touched, one draw per noisy gate, and inserts them as ordinary X/Y/Z gates.
//! Averaged over shots this is exactly the channel `ρ → (1 − Σ p) ρ + Σ p_P · P ρ P`,
//! the noisy circuit runs on the normal fast path, and memory stays at 2^n amplitudes.
//!
//! Kraus channels (amplitude damping, thermal relaxation) depend on the state, so they
//! are sampled during the run: after each noisy gate one sequential pass computes
//! `p_i = ‖K_i ψ‖²`, one draw picks `i`, and `K_i / √p_i` is applied with the one-qubit
//! kernel. Averaged over shots this is exactly `ρ → Σ K_i ρ K_i†`. Two-qubit Kraus
//! channels work the same way with a 4×4 operator.
//!
//! Errors attach to gates through the model's all-gate slots (`with_one_qubit_error`,
//! `with_one_qubit_kraus`, `with_two_qubit_error`) or through rules
//! ([`NoiseModel::with_gate_error`]) that name gates and/or qubits.

use crate::gates::{Mat2, Mat4};
use crate::rng::RandomSource;
use crate::statevector::StateVector;
use crate::SimError;
use num_complex::Complex64;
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
    /// Kraus operators are empty, not finite, or `Σ K†K` differs from the identity.
    NotTracePreserving { deviation: f64 },
    /// Relaxation times must be positive, the gate time non-negative, and T2 ≤ 2·T1.
    InvalidRelaxationTimes { t1: f64, t2: f64, time: f64 },
    /// A gate name a noise rule cannot attach to (see [`NoiseModel::with_gate_error`]).
    UnknownGate { name: String },
    /// A rule's qubits are not distinct or not as many as its error acts on.
    InvalidQubits { qubits: Vec<usize>, expected: usize },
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
            NoiseError::NotTracePreserving { deviation } => write!(
                f,
                "Kraus operators are not trace preserving (Σ K†K is {deviation} from I)"
            ),
            NoiseError::InvalidRelaxationTimes { t1, t2, time } => write!(
                f,
                "invalid relaxation times T1 = {t1}, T2 = {t2}, time = {time}: need T1, T2 > 0, time ≥ 0, T2 ≤ 2·T1"
            ),
            NoiseError::UnknownGate { name } => write!(
                f,
                "no noise rule for gate {name:?}: use id, x, y, z, h, s, sdg, t, tdg, rx, ry, rz, p, cx, cz, swap or cp"
            ),
            NoiseError::InvalidQubits { qubits, expected } => write!(
                f,
                "noise rule qubits {qubits:?}: need {expected} distinct qubits"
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

/// A one-qubit channel given by Kraus operators `K_i` with `Σ K_i† K_i = I`.
#[derive(Clone, Debug, PartialEq)]
pub struct KrausChannel {
    ops: Vec<Mat2>,
}

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn real(x: f64) -> Complex64 {
    Complex64::new(x, 0.0)
}

impl KrausChannel {
    /// A channel from its Kraus operators; `Σ K†K` must equal the identity within 1e-10.
    /// All-zero operators are dropped.
    pub fn new(ops: Vec<Mat2>) -> Result<Self, NoiseError> {
        let ops: Vec<Mat2> = ops
            .into_iter()
            .filter(|k| k.iter().flatten().any(|x| *x != ZERO))
            .collect();
        let mut sum = [[ZERO; 2]; 2];
        for k in &ops {
            for (r, row) in sum.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell += k[0][r].conj() * k[0][c] + k[1][r].conj() * k[1][c];
                }
            }
        }
        let deviation = (0..4)
            .map(|i| (sum[i / 2][i % 2] - if i % 3 == 0 { ONE } else { ZERO }).norm())
            .fold(0.0, f64::max);
        let finite = ops
            .iter()
            .flatten()
            .flatten()
            .all(|x| x.re.is_finite() && x.im.is_finite());
        if ops.is_empty() || !finite || !deviation.is_finite() || deviation > 1e-10 {
            return Err(NoiseError::NotTracePreserving {
                deviation: if finite { deviation } else { f64::NAN },
            });
        }
        Ok(KrausChannel { ops })
    }

    /// Amplitude damping (energy relaxation, T1): |1⟩ decays to |0⟩ with probability `gamma`.
    pub fn amplitude_damping(gamma: f64) -> Result<Self, NoiseError> {
        let g = probability(gamma)?;
        Self::new(vec![
            [[ONE, ZERO], [ZERO, real((1.0 - g).sqrt())]],
            [[ZERO, real(g.sqrt())], [ZERO, ZERO]],
        ])
    }

    /// Generalised amplitude damping: amplitude damping towards |0⟩ with weight `1 − p1`
    /// and towards |1⟩ with weight `p1`, so populations relax towards `(1 − p1, p1)`.
    fn generalized_amplitude_damping(gamma: f64, p1: f64) -> Result<Self, NoiseError> {
        let g = probability(gamma)?;
        let (w0, w1) = ((1.0 - p1).sqrt(), p1.sqrt());
        let (keep, jump) = ((1.0 - g).sqrt(), g.sqrt());
        Self::new(vec![
            [[real(w0), ZERO], [ZERO, real(w0 * keep)]],
            [[ZERO, real(w0 * jump)], [ZERO, ZERO]],
            [[real(w1 * keep), ZERO], [ZERO, real(w1)]],
            [[ZERO, ZERO], [real(w1 * jump), ZERO]],
        ])
    }

    /// Phase damping (pure dephasing): coherences shrink by `√(1 − lambda)`.
    pub fn phase_damping(lambda: f64) -> Result<Self, NoiseError> {
        let l = probability(lambda)?;
        Self::new(vec![
            [[ONE, ZERO], [ZERO, real((1.0 - l).sqrt())]],
            [[ZERO, ZERO], [ZERO, real(l.sqrt())]],
        ])
    }

    /// Thermal relaxation for `time` with relaxation times `t1`, `t2` (any one time
    /// unit, `t2 ≤ 2·t1`), towards |0⟩ (Qiskit's default excited-state population 0):
    /// populations decay by `e^{−t/T1}`, coherences by `e^{−t/T2}`. Built as amplitude
    /// damping with γ = 1 − e^{−t/T1} followed by phase damping with
    /// λ = 1 − e^{−2t(1/T2 − 1/(2·T1))}.
    pub fn thermal_relaxation(t1: f64, t2: f64, time: f64) -> Result<Self, NoiseError> {
        Self::thermal_relaxation_with_excited_population(t1, t2, time, 0.0)
    }

    /// Thermal relaxation towards the equilibrium populations `(1 − p1, p1)`, as
    /// Qiskit's `thermal_relaxation_error(t1, t2, time, excited_state_population=p1)`:
    /// populations relax to equilibrium by `e^{−t/T1}`, coherences decay by
    /// `e^{−t/T2}`. Built as generalised amplitude damping (γ = 1 − e^{−t/T1}, towards
    /// |0⟩ with weight `1 − p1` and towards |1⟩ with weight `p1`) followed by the same
    /// phase damping as [`Self::thermal_relaxation`]. With `p1 = 0` the operators are
    /// exactly those of [`Self::thermal_relaxation`].
    pub fn thermal_relaxation_with_excited_population(
        t1: f64,
        t2: f64,
        time: f64,
        p1: f64,
    ) -> Result<Self, NoiseError> {
        let p1 = probability(p1)?;
        let ok = t1.is_finite() && t2.is_finite() && time.is_finite();
        if !ok || t1 <= 0.0 || t2 <= 0.0 || time < 0.0 || t2 > 2.0 * t1 * (1.0 + 1e-12) {
            return Err(NoiseError::InvalidRelaxationTimes { t1, t2, time });
        }
        let gamma = 1.0 - (-time / t1).exp();
        let dephasing = (1.0 / t2 - 0.5 / t1).max(0.0);
        let lambda = 1.0 - (-2.0 * time * dephasing).exp();
        let a = if p1 == 0.0 {
            Self::amplitude_damping(gamma)?
        } else {
            Self::generalized_amplitude_damping(gamma, p1)?
        };
        let p = Self::phase_damping(lambda)?;
        let mut ops = Vec::with_capacity(4);
        for pk in &p.ops {
            for ak in &a.ops {
                ops.push(mul2(pk, ak));
            }
        }
        Self::new(ops)
    }

    /// Applies one sampled Kraus operator to `qubit` of `state`: one sequential pass for
    /// the probabilities `‖K_i ψ‖²`, one draw from `rng`, then `K_i / √p_i`.
    pub(crate) fn apply(&self, state: &mut StateVector, qubit: Qubit, rng: &mut dyn RandomSource) {
        let bit = 1usize << qubit;
        let amps = state.amplitudes();
        let mut probs = vec![0.0; self.ops.len()];
        for i in (0..amps.len()).filter(|i| i & bit == 0) {
            let (a0, a1) = (amps[i], amps[i | bit]);
            for (p, k) in probs.iter_mut().zip(&self.ops) {
                *p += (k[0][0] * a0 + k[0][1] * a1).norm_sqr()
                    + (k[1][0] * a0 + k[1][1] * a1).norm_sqr();
            }
        }
        let m = self.choose(&probs, rng);
        state.apply_1q(&m, qubit);
    }

    /// The Kraus operators `K_i`.
    pub(crate) fn ops(&self) -> &[Mat2] {
        &self.ops
    }

    /// Picks operator `i` with probability `probs[i] / Σ probs` (one draw) and returns
    /// `K_i / √p_i`, the update that keeps the state normalised.
    pub(crate) fn choose(&self, probs: &[f64], rng: &mut dyn RandomSource) -> Mat2 {
        let pick = pick(probs, rng);
        let scale = real(1.0 / probs[pick].sqrt());
        let k = self.ops[pick];
        [
            [k[0][0] * scale, k[0][1] * scale],
            [k[1][0] * scale, k[1][1] * scale],
        ]
    }
}

/// Index `i` with probability `probs[i] / Σ probs`, from one draw.
pub(crate) fn pick(probs: &[f64], rng: &mut dyn RandomSource) -> usize {
    let total: f64 = probs.iter().sum();
    let r = rng.next_f64() * total;
    let last = probs.iter().rposition(|&p| p > 0.0).unwrap_or(0);
    let mut below = 0.0;
    probs
        .iter()
        .position(|&p| {
            below += p;
            r < below
        })
        .unwrap_or(last)
}

/// A two-qubit channel given by 4×4 Kraus operators `K_i` with `Σ K_i† K_i = I`.
///
/// Rows and columns use Qiskit's order: index `x_0 + 2·x_1`, where `x_0` is the bit of
/// the gate's first qubit and `x_1` that of its second.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoQubitKrausChannel {
    ops: Vec<Mat4>,
}

impl TwoQubitKrausChannel {
    /// A channel from its Kraus operators; `Σ K†K` must equal the identity within 1e-10.
    /// All-zero operators are dropped.
    pub fn new(ops: Vec<Mat4>) -> Result<Self, NoiseError> {
        let ops: Vec<Mat4> = ops
            .into_iter()
            .filter(|k| k.iter().flatten().any(|x| *x != ZERO))
            .collect();
        let finite = ops
            .iter()
            .flatten()
            .flatten()
            .all(|x| x.re.is_finite() && x.im.is_finite());
        let mut deviation: f64 = 0.0;
        for r in 0..4 {
            for c in 0..4 {
                let sum: Complex64 = ops
                    .iter()
                    .map(|k| (0..4).map(|i| k[i][r].conj() * k[i][c]).sum::<Complex64>())
                    .sum();
                let want = if r == c { ONE } else { ZERO };
                deviation = deviation.max((sum - want).norm());
            }
        }
        if ops.is_empty() || !finite || !deviation.is_finite() || deviation > 1e-10 {
            return Err(NoiseError::NotTracePreserving {
                deviation: if finite { deviation } else { f64::NAN },
            });
        }
        Ok(Self { ops })
    }

    /// Independent one-qubit channels: `first` on the gate's first qubit, `second` on
    /// its second (Qiskit's `second.tensor(first)`), with operators `B_j ⊗ A_i` in
    /// `i`-major order.
    pub fn product(first: &KrausChannel, second: &KrausChannel) -> Self {
        let mut ops = Vec::with_capacity(first.ops.len() * second.ops.len());
        for a in &first.ops {
            for b in &second.ops {
                let mut k = [[ZERO; 4]; 4];
                for (r, row) in k.iter_mut().enumerate() {
                    for (c, cell) in row.iter_mut().enumerate() {
                        *cell = a[r & 1][c & 1] * b[r >> 1][c >> 1];
                    }
                }
                ops.push(k);
            }
        }
        // Each factor is trace preserving, so the product is: Σ (B†B ⊗ A†A) = I ⊗ I.
        Self { ops }
    }

    /// The Kraus operators `K_i`.
    pub(crate) fn ops(&self) -> &[Mat4] {
        &self.ops
    }

    /// Picks operator `i` with probability `probs[i] / Σ probs` (one draw) and returns
    /// `K_i / √p_i`.
    pub(crate) fn choose(&self, probs: &[f64], rng: &mut dyn RandomSource) -> Mat4 {
        let pick = pick(probs, rng);
        let scale = real(1.0 / probs[pick].sqrt());
        let mut k = self.ops[pick];
        for x in k.iter_mut().flatten() {
            *x *= scale;
        }
        k
    }

    /// Applies one sampled operator to qubits `(q0, q1)` of `state`: one sequential pass
    /// for the probabilities `‖K_i ψ‖²`, one draw, then `K_i / √p_i`.
    pub(crate) fn apply(
        &self,
        state: &mut StateVector,
        q0: Qubit,
        q1: Qubit,
        rng: &mut dyn RandomSource,
    ) {
        let (b0, b1) = (1usize << q0, 1usize << q1);
        let amps = state.amplitudes();
        let mut probs = vec![0.0; self.ops.len()];
        for i in (0..amps.len()).filter(|i| i & (b0 | b1) == 0) {
            let x = [amps[i], amps[i | b0], amps[i | b1], amps[i | b0 | b1]];
            for (p, k) in probs.iter_mut().zip(&self.ops) {
                for row in k {
                    *p +=
                        (row[0] * x[0] + row[1] * x[1] + row[2] * x[2] + row[3] * x[3]).norm_sqr();
                }
            }
        }
        let m = self.choose(&probs, rng);
        state.apply_2q_matrix(&m, q0, q1);
    }
}

/// An error a noise rule attaches to gates ([`NoiseModel::with_gate_error`]).
#[derive(Clone, Debug, PartialEq)]
pub enum QuantumError {
    Pauli(PauliChannel),
    Kraus(KrausChannel),
    TwoQubitKraus(TwoQubitKrausChannel),
}

impl QuantumError {
    pub fn num_qubits(&self) -> usize {
        match self {
            QuantumError::Pauli(p) => p.num_qubits(),
            QuantumError::Kraus(_) => 1,
            QuantumError::TwoQubitKraus(_) => 2,
        }
    }
}

impl From<PauliChannel> for QuantumError {
    fn from(c: PauliChannel) -> Self {
        QuantumError::Pauli(c)
    }
}

impl From<KrausChannel> for QuantumError {
    fn from(c: KrausChannel) -> Self {
        QuantumError::Kraus(c)
    }
}

impl From<TwoQubitKrausChannel> for QuantumError {
    fn from(c: TwoQubitKrausChannel) -> Self {
        QuantumError::TwoQubitKraus(c)
    }
}

/// Gate names a rule can name, with the number of qubits of each gate.
const GATE_NAMES: [(&str, usize); 17] = [
    ("id", 1),
    ("x", 1),
    ("y", 1),
    ("z", 1),
    ("h", 1),
    ("s", 1),
    ("sdg", 1),
    ("t", 1),
    ("tdg", 1),
    ("rx", 1),
    ("ry", 1),
    ("rz", 1),
    ("p", 1),
    ("cx", 2),
    ("cz", 2),
    ("swap", 2),
    ("cp", 2),
];

/// The name of `op` as a noise rule names it, if a rule can name it (Aer's names; a
/// one-qubit `mcp` is `p`, a two-qubit one `cp`).
fn gate_name(op: &Op) -> Option<&'static str> {
    Some(match op {
        Op::Gate { gate, .. } => match gate {
            Gate::I => "id",
            Gate::X => "x",
            Gate::Y => "y",
            Gate::Z => "z",
            Gate::H => "h",
            Gate::S => "s",
            Gate::Sdg => "sdg",
            Gate::T => "t",
            Gate::Tdg => "tdg",
            Gate::Rx(_) => "rx",
            Gate::Ry(_) => "ry",
            Gate::Rz(_) => "rz",
            Gate::Phase(_) => "p",
        },
        Op::Cx { .. } => "cx",
        Op::Cz { .. } => "cz",
        Op::Swap { .. } => "swap",
        Op::Mcp { qubits, .. } => match qubits.len() {
            1 => "p",
            2 => "cp",
            _ => return None,
        },
        Op::Measure { .. } | Op::Reset { .. } | Op::Barrier => return None,
    })
}

/// One `with_gate_error` call.
#[derive(Clone, Debug, PartialEq)]
struct Rule {
    /// Gate names; empty for every gate with as many qubits as the error.
    gates: Vec<String>,
    /// The op's qubits, in order; `None` for any qubits.
    qubits: Option<Vec<Qubit>>,
    error: QuantumError,
}

impl Rule {
    fn matches(&self, name: &str, qubits: &[Qubit]) -> bool {
        qubits.len() == self.error.num_qubits()
            && (self.gates.is_empty() || self.gates.iter().any(|g| g == name))
            && self.qubits.as_deref().is_none_or(|q| q == qubits)
    }
}

/// A gate error as Kraus operators on the op's qubits, for exact (density-matrix)
/// simulation: Pauli channels become `√p_P · P` plus `√(1 − Σ p) · I`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum KrausOps {
    One(Vec<Mat2>, Qubit),
    /// Operators in Qiskit's order (`x_0 + 2·x_1`) on `(q0, q1)`, the op's qubit order.
    Two(Vec<Mat4>, Qubit, Qubit),
}

fn pauli_matrix(p: Option<Pauli>) -> Mat2 {
    let i = Complex64::new(0.0, 1.0);
    match p {
        None => [[ONE, ZERO], [ZERO, ONE]],
        Some(Pauli::X) => [[ZERO, ONE], [ONE, ZERO]],
        Some(Pauli::Y) => [[ZERO, -i], [i, ZERO]],
        Some(Pauli::Z) => [[ONE, ZERO], [ZERO, -ONE]],
    }
}

/// `a · b` for 2×2 matrices.
fn mul2(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut out = [[ZERO; 2]; 2];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = a[r][0] * b[0][c] + a[r][1] * b[1][c];
        }
    }
    out
}

/// The error that follows one op of a trajectory, from [`NoiseModel::after`].
pub(crate) enum After<'a> {
    /// Pauli gates to apply now (empty for no error).
    Paulis(Vec<Op>),
    /// A Kraus channel on this qubit, to be sampled from the state.
    Kraus(&'a KrausChannel, Qubit),
    /// A two-qubit Kraus channel on the op's qubits `(q0, q1)`, in their order.
    TwoQubitKraus(&'a TwoQubitKrausChannel, Qubit, Qubit),
}

/// The error a noise model attaches to one op.
enum Attached<'a> {
    Pauli(&'a PauliChannel),
    Kraus(&'a KrausChannel, Qubit),
    TwoQubitKraus(&'a TwoQubitKrausChannel, Qubit, Qubit),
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

/// Which errors a backend adds: one channel (Pauli or Kraus) after every one-qubit gate,
/// one Pauli channel after every two-qubit gate (`cx`, `cz`, `swap` and two-qubit
/// `cp`/`mcp`; multi-controlled phases on more qubits get none), and a readout error on
/// every measured clbit.
///
/// Rules from [`NoiseModel::with_gate_error`] refine this per gate name and qubits. Each
/// gate gets exactly one error: the last added rule naming its qubits that matches,
/// else the last added rule without qubits that matches, else the all-gate slot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseModel {
    one_qubit: Option<PauliChannel>,
    one_qubit_kraus: Option<KrausChannel>,
    two_qubit: Option<PauliChannel>,
    readout: Option<ReadoutError>,
    rules: Vec<Rule>,
}

impl NoiseModel {
    /// No errors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `channel` (on one qubit) after every one-qubit gate, replacing any
    /// one-qubit channel set before.
    pub fn with_one_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 1)?;
        self.one_qubit = Some(channel);
        self.one_qubit_kraus = None;
        Ok(self)
    }

    /// Adds the Kraus `channel` after every one-qubit gate, replacing any one-qubit
    /// channel set before.
    pub fn with_one_qubit_kraus(mut self, channel: KrausChannel) -> Self {
        self.one_qubit_kraus = Some(channel);
        self.one_qubit = None;
        self
    }

    /// Adds `channel` (on two qubits) after every two-qubit gate.
    pub fn with_two_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 2)?;
        self.two_qubit = Some(channel);
        Ok(self)
    }

    /// Attaches `error` to the gates named in `gates` (Aer's names: `id`, `x`, `y`, `z`,
    /// `h`, `s`, `sdg`, `t`, `tdg`, `rx`, `ry`, `rz`, `p`, `cx`, `cz`, `swap`, `cp`;
    /// empty for every gate with as many qubits as the error) when they act on exactly
    /// `qubits`, in that order (`None` for any qubits), as Aer's `add_quantum_error` /
    /// `add_all_qubit_quantum_error`. The error replaces, for those gates, the all-gate
    /// slot and any earlier rule of the same kind (with or without qubits); errors are
    /// not composed. For a two-qubit error, its first qubit is the gate's first qubit
    /// (the control of `cx`).
    pub fn with_gate_error(
        mut self,
        error: impl Into<QuantumError>,
        gates: &[&str],
        qubits: Option<&[Qubit]>,
    ) -> Result<Self, NoiseError> {
        let error = error.into();
        let size = error.num_qubits();
        for &name in gates {
            match GATE_NAMES.iter().find(|(n, _)| *n == name) {
                None => {
                    return Err(NoiseError::UnknownGate {
                        name: name.to_owned(),
                    })
                }
                Some(&(_, arity)) if arity != size => {
                    return Err(NoiseError::WrongChannelSize {
                        expected: arity,
                        found: size,
                    })
                }
                Some(_) => {}
            }
        }
        if let Some(qs) = qubits {
            let distinct = qs.iter().enumerate().all(|(i, q)| !qs[..i].contains(q));
            if qs.len() != size || !distinct {
                return Err(NoiseError::InvalidQubits {
                    qubits: qs.to_vec(),
                    expected: size,
                });
            }
        }
        self.rules.push(Rule {
            gates: gates.iter().map(|g| (*g).to_owned()).collect(),
            qubits: qubits.map(<[Qubit]>::to_vec),
            error,
        });
        Ok(self)
    }

    /// Adds `error` to every measured clbit.
    pub fn with_readout_error(mut self, error: ReadoutError) -> Self {
        self.readout = Some(error);
        self
    }

    /// True when any gate has an error channel (each shot then needs its own run).
    pub fn has_gate_errors(&self) -> bool {
        self.one_qubit.is_some()
            || self.one_qubit_kraus.is_some()
            || self.two_qubit.is_some()
            || !self.rules.is_empty()
    }

    /// True when errors depend on the state, so they are sampled during the run.
    pub(crate) fn has_kraus(&self) -> bool {
        self.one_qubit_kraus.is_some()
            || self
                .rules
                .iter()
                .any(|r| !matches!(r.error, QuantumError::Pauli(_)))
    }

    fn attached(&self, op: &Op) -> Option<Attached<'_>> {
        let qubits = op.qubits();
        let name = gate_name(op)?;
        let rule = |with_qubits: bool| {
            self.rules
                .iter()
                .rev()
                .find(|r| r.qubits.is_some() == with_qubits && r.matches(name, &qubits))
        };
        if let Some(rule) = rule(true).or_else(|| rule(false)) {
            return Some(match &rule.error {
                QuantumError::Pauli(p) => Attached::Pauli(p),
                QuantumError::Kraus(k) => Attached::Kraus(k, qubits[0]),
                QuantumError::TwoQubitKraus(k) => Attached::TwoQubitKraus(k, qubits[0], qubits[1]),
            });
        }
        match qubits.len() {
            1 => match &self.one_qubit_kraus {
                Some(k) => Some(Attached::Kraus(k, qubits[0])),
                None => self.one_qubit.as_ref().map(Attached::Pauli),
            },
            2 => self.two_qubit.as_ref().map(Attached::Pauli),
            _ => None,
        }
    }

    /// The error after `op` as Kraus operators on its qubits, or `None` for no error.
    /// For backends that apply channels exactly (the planned density matrix, M8).
    // Not used by a backend yet; the tests check it against the trajectory channels.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn kraus_for(&self, op: &Op) -> Option<KrausOps> {
        let qubits = op.qubits();
        Some(match self.attached(op)? {
            Attached::Kraus(k, q) => KrausOps::One(k.ops().to_vec(), q),
            Attached::TwoQubitKraus(k, q0, q1) => KrausOps::Two(k.ops().to_vec(), q0, q1),
            Attached::Pauli(channel) => {
                let rest = 1.0 - channel.terms.iter().map(|(_, p)| p).sum::<f64>();
                let terms = std::iter::once((vec![None; channel.num_qubits], rest.max(0.0)))
                    .chain(channel.terms.iter().cloned());
                match qubits[..] {
                    [q] => KrausOps::One(
                        terms
                            .map(|(ps, p)| {
                                let m = pauli_matrix(ps[0]);
                                let s = real(p.sqrt());
                                [[m[0][0] * s, m[0][1] * s], [m[1][0] * s, m[1][1] * s]]
                            })
                            .collect(),
                        q,
                    ),
                    [q0, q1] => KrausOps::Two(
                        terms
                            .map(|(ps, p)| {
                                let (a, b) = (pauli_matrix(ps[0]), pauli_matrix(ps[1]));
                                let s = real(p.sqrt());
                                let mut k = [[ZERO; 4]; 4];
                                for (r, row) in k.iter_mut().enumerate() {
                                    for (c, cell) in row.iter_mut().enumerate() {
                                        *cell = a[r & 1][c & 1] * b[r >> 1][c >> 1] * s;
                                    }
                                }
                                k
                            })
                            .collect(),
                        q0,
                        q1,
                    ),
                    _ => return None,
                }
            }
        })
    }

    /// The error after `op` in a trajectory: Pauli gates sampled now (one draw from
    /// `rng` when the op has a Pauli channel), or a Kraus channel the backend samples
    /// from its own state. Backends other than the state vector use this.
    pub(crate) fn after(&self, op: &Op, rng: &mut dyn RandomSource) -> After<'_> {
        match self.attached(op) {
            Some(Attached::Pauli(channel)) => {
                let ops = channel
                    .sample(rng)
                    .map(|paulis| {
                        op.qubits()
                            .iter()
                            .zip(paulis)
                            .filter_map(|(&q, p)| p.map(|p| pauli_op(p, q)))
                            .collect()
                    })
                    .unwrap_or_default();
                After::Paulis(ops)
            }
            Some(Attached::Kraus(channel, q)) => After::Kraus(channel, q),
            Some(Attached::TwoQubitKraus(channel, q0, q1)) => After::TwoQubitKraus(channel, q0, q1),
            None => After::Paulis(Vec::new()),
        }
    }

    /// Runs `circuit` on `state` with this model's errors, writing measurements into
    /// `clbits`: Kraus models sample during the run ([`Self::run_trajectory`]), Pauli-only
    /// models pre-sample their errors (one draw per noisy gate, in op order), then the
    /// readout error takes one draw per measured clbit, in clbit order. This is the draw
    /// order of one shot of the state-vector backend.
    pub(crate) fn run(
        &self,
        state: &mut StateVector,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        if self.has_kraus() {
            self.run_trajectory(state, circuit, rng, clbits)?;
        } else if self.has_gate_errors() {
            state.run_ops(&self.sample_errors(circuit, rng), rng, clbits)?;
        } else {
            state.run_ops(circuit, rng, clbits)?;
        }
        self.misread(clbits, &measured_clbits(circuit), rng);
        Ok(())
    }

    /// Runs `circuit` on `state` with Kraus errors sampled during the run: gates between
    /// noisy points run fused; after each noisy one-qubit gate the queued gates run and a
    /// Kraus operator is sampled (one draw); Pauli errors are sampled when their gate is
    /// reached (one draw) and queued as gates. Measurements write into `clbits`.
    pub(crate) fn run_trajectory(
        &self,
        state: &mut StateVector,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        let (n, m) = (circuit.num_qubits(), circuit.num_clbits());
        let valid =
            "ops of a valid circuit, and Paulis on their qubits, are valid on the same registers";
        let mut queued = Circuit::new(n, m);
        for op in circuit.ops() {
            queued.push(op.clone()).expect(valid);
            match self.attached(op) {
                Some(Attached::Pauli(channel)) => {
                    if let Some(paulis) = channel.sample(rng) {
                        for (&q, pauli) in op.qubits().iter().zip(paulis) {
                            if let Some(p) = pauli {
                                queued.push(pauli_op(*p, q)).expect(valid);
                            }
                        }
                    }
                }
                Some(Attached::Kraus(channel, q)) => {
                    state.run_ops(&queued, rng, clbits)?;
                    queued = Circuit::new(n, m);
                    channel.apply(state, q, rng);
                }
                Some(Attached::TwoQubitKraus(channel, q0, q1)) => {
                    state.run_ops(&queued, rng, clbits)?;
                    queued = Circuit::new(n, m);
                    channel.apply(state, q0, q1, rng);
                }
                None => {}
            }
        }
        state.run_ops(&queued, rng, clbits)
    }

    /// The circuit with one sampled error after each noisy gate, as X/Y/Z gates; one
    /// draw from `rng` per noisy gate, in op order.
    pub(crate) fn sample_errors(&self, circuit: &Circuit, rng: &mut dyn RandomSource) -> Circuit {
        let mut out = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
        let valid =
            "ops of a valid circuit, and Paulis on their qubits, are valid on the same registers";
        debug_assert!(!self.has_kraus(), "Kraus errors are sampled during the run");
        for op in circuit.ops() {
            out.push(op.clone()).expect(valid);
            let qubits = op.qubits();
            let channel = match self.attached(op) {
                Some(Attached::Pauli(c)) => Some(c),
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

    /// `‖Σ K†K − I‖_max` for 4×4 operators.
    fn deviation4(ops: &[Mat4]) -> f64 {
        let mut worst: f64 = 0.0;
        for r in 0..4 {
            for c in 0..4 {
                let sum: Complex64 = ops
                    .iter()
                    .map(|k| (0..4).map(|i| k[i][r].conj() * k[i][c]).sum::<Complex64>())
                    .sum();
                worst = worst.max((sum - if r == c { ONE } else { ZERO }).norm());
            }
        }
        worst
    }

    #[test]
    fn product_of_channels_is_trace_preserving_with_qiskit_order() {
        let a = KrausChannel::amplitude_damping(0.3).unwrap();
        let b =
            KrausChannel::thermal_relaxation_with_excited_population(40.0, 30.0, 3.0, 0.1).unwrap();
        let p = TwoQubitKrausChannel::product(&a, &b);
        assert_eq!(p.ops().len(), a.ops().len() * b.ops().len());
        assert!(deviation4(p.ops()) < 1e-14);
        // Index x0 + 2·x1: the first factor acts on bit 0. Decay of the first qubit
        // alone moves |01⟩ (index 1) to |00⟩.
        let lone = TwoQubitKrausChannel::product(
            &KrausChannel::amplitude_damping(1.0).unwrap(),
            &KrausChannel::new(vec![[[ONE, ZERO], [ZERO, ONE]]]).unwrap(),
        );
        let moved: f64 = lone.ops().iter().map(|k| k[0][1].norm_sqr()).sum();
        assert!((moved - 1.0).abs() < 1e-15);
    }

    #[test]
    fn kraus_for_gives_every_error_as_trace_preserving_operators() {
        let model = NoiseModel::new()
            .with_one_qubit_error(PauliChannel::new(&[("X", 0.1), ("Z", 0.2)]).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::new(&[("ZX", 0.3), ("YI", 0.1)]).unwrap())
            .unwrap()
            .with_gate_error(KrausChannel::amplitude_damping(0.2).unwrap(), &["h"], None)
            .unwrap();
        let x = Op::Gate {
            gate: Gate::X,
            target: 3,
        };
        let Some(KrausOps::One(ops, 3)) = model.kraus_for(&x) else {
            panic!("one-qubit Pauli as Kraus")
        };
        assert_eq!(ops.len(), 3);
        // √0.7·I, √0.1·X, √0.2·Z.
        assert!((ops[0][0][0].re - 0.7f64.sqrt()).abs() < 1e-15);
        assert!((ops[1][0][1].re - 0.1f64.sqrt()).abs() < 1e-15);
        assert!((ops[2][1][1].re + 0.2f64.sqrt()).abs() < 1e-15);
        let cx = Op::Cx {
            control: 2,
            target: 0,
        };
        let Some(KrausOps::Two(ops, 2, 0)) = model.kraus_for(&cx) else {
            panic!("two-qubit Pauli as Kraus")
        };
        assert!(deviation4(&ops) < 1e-15);
        // "ZX": X on the first qubit (bit 0), Z on the second: K|00⟩ = √0.3 |01⟩ (index 1).
        assert!((ops[1][1][0].re - 0.3f64.sqrt()).abs() < 1e-15);
        let h = Op::Gate {
            gate: Gate::H,
            target: 1,
        };
        assert_eq!(
            model.kraus_for(&h),
            Some(KrausOps::One(
                KrausChannel::amplitude_damping(0.2).unwrap().ops,
                1
            ))
        );
        assert_eq!(model.kraus_for(&Op::Measure { qubit: 0, clbit: 0 }), None);
        assert_eq!(NoiseModel::new().kraus_for(&x), None);
    }

    #[test]
    fn excited_population_relaxes_populations_and_keeps_t2() {
        // ρ = |+⟩⟨+|: after the channel ρ11 = p1 + (1/2 − p1)·e^{−t/T1} and
        // |ρ01| = e^{−t/T2} / 2.
        let (t1, t2, t, p1) = (20.0, 30.0, 7.0, 0.15);
        let k = KrausChannel::thermal_relaxation_with_excited_population(t1, t2, t, p1).unwrap();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let psi = [real(h), real(h)];
        let mut rho = [[ZERO; 2]; 2];
        for op in k.ops() {
            let v = [
                op[0][0] * psi[0] + op[0][1] * psi[1],
                op[1][0] * psi[0] + op[1][1] * psi[1],
            ];
            for r in 0..2 {
                for c in 0..2 {
                    rho[r][c] += v[r] * v[c].conj();
                }
            }
        }
        let want11 = p1 + (0.5 - p1) * (-t / t1).exp();
        assert!((rho[1][1].re - want11).abs() < 1e-14);
        assert!((rho[0][1].norm() - 0.5 * (-t / t2).exp()).abs() < 1e-14);
    }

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

    /// `Σ K ρ K†` for a one-qubit density matrix.
    fn average(ch: &KrausChannel, rho: [[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
        let mut out = [[ZERO; 2]; 2];
        for k in &ch.ops {
            let kr = mul2(k, &rho);
            let kd = [
                [k[0][0].conj(), k[1][0].conj()],
                [k[0][1].conj(), k[1][1].conj()],
            ];
            let term = mul2(&kr, &kd);
            for r in 0..2 {
                for c in 0..2 {
                    out[r][c] += term[r][c];
                }
            }
        }
        out
    }

    #[test]
    fn thermal_relaxation_matches_t1_and_t2_exactly() {
        let plus = [[real(0.5), real(0.5)], [real(0.5), real(0.5)]];
        for (t1, t2, time) in [(50.0, 30.0, 5.0), (40.0, 80.0, 10.0), (20.0, 5.0, 3.0)] {
            let ch = KrausChannel::thermal_relaxation(t1, t2, time).unwrap();
            let rho = average(&ch, plus);
            let p1 = 0.5 * (-time / t1).exp();
            let coherence = 0.5 * (-time / t2).exp();
            assert!(
                (rho[1][1].re - p1).abs() < 1e-14,
                "T1 {t1}: {:?}",
                rho[1][1]
            );
            assert!((rho[0][0].re - (1.0 - p1)).abs() < 1e-14);
            assert!(
                (rho[0][1] - real(coherence)).norm() < 1e-14,
                "T2 {t2}: {:?}",
                rho[0][1]
            );
        }
        // Amplitude damping alone: |1⟩ keeps 1 − γ of its population.
        let one = [[ZERO, ZERO], [ZERO, ONE]];
        let rho = average(&KrausChannel::amplitude_damping(0.3).unwrap(), one);
        assert!((rho[1][1].re - 0.7).abs() < 1e-15 && (rho[0][0].re - 0.3).abs() < 1e-15);
    }

    #[test]
    fn invalid_kraus_channels_and_times_are_rejected() {
        let half = real(0.5f64.sqrt());
        assert!(KrausChannel::new(vec![[[half, ZERO], [ZERO, half]]]).is_err());
        assert!(KrausChannel::new(vec![]).is_err());
        assert!(KrausChannel::new(vec![[[ONE, ZERO], [ZERO, real(f64::NAN)]]]).is_err());
        assert!(KrausChannel::new(vec![[[ZERO, ONE], [ONE, ZERO]]]).is_ok());
        assert!(KrausChannel::amplitude_damping(1.2).is_err());
        assert!(KrausChannel::phase_damping(-0.1).is_err());
        let bad = |t1, t2, time| KrausChannel::thermal_relaxation(t1, t2, time).is_err();
        assert!(bad(10.0, 25.0, 1.0), "T2 > 2·T1");
        assert!(bad(0.0, 1.0, 1.0) && bad(10.0, 5.0, -1.0) && bad(f64::NAN, 5.0, 1.0));
        assert!(!bad(10.0, 20.0, 0.0), "T2 = 2·T1 and zero time are fine");
    }

    #[test]
    fn amplitude_damping_trajectories_decay_at_the_right_rate() {
        let model =
            NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.3).unwrap());
        let mut c = Circuit::new(1, 1);
        c.x(0).unwrap().measure(0, 0).unwrap();
        let mut rng = SeededRng::new(12);
        let n = 20_000;
        let mut ones = 0;
        for _ in 0..n {
            let mut sv = StateVector::zero(1).unwrap();
            let mut bits = [false];
            model
                .run_trajectory(&mut sv, &c, &mut rng, &mut bits)
                .unwrap();
            // Every trajectory ends in a normalised basis state.
            assert!((sv.norm_sqr() - 1.0).abs() < 1e-12);
            ones += usize::from(bits[0]);
        }
        let f = ones as f64 / n as f64;
        // 5 sigma for p = 0.7 at 20 000 shots is about 0.016.
        assert!((f - 0.7).abs() < 0.016, "survival = {f}");
    }

    #[test]
    fn each_kraus_gate_takes_exactly_one_draw() {
        // Two one-qubit gates (h, h) with Kraus errors; cx has no channel here.
        let model =
            NoiseModel::new().with_one_qubit_kraus(KrausChannel::phase_damping(0.4).unwrap());
        let mut c = Circuit::new(2, 0);
        c.h(0).unwrap().cx(0, 1).unwrap().h(1).unwrap();
        let mut rng = SeededRng::new(6);
        let mut sv = StateVector::zero(2).unwrap();
        model
            .run_trajectory(&mut sv, &c, &mut rng, &mut [])
            .unwrap();
        let mut fresh = SeededRng::new(6);
        fresh.next_f64();
        fresh.next_f64();
        assert_eq!(rng.next_f64(), fresh.next_f64());
    }

    #[test]
    fn kraus_trajectories_do_not_depend_on_the_thread_count() {
        use crate::{Backend, SimOptions, StateVectorBackend};
        let mut c = Circuit::new(14, 14);
        for q in 0..14 {
            c.h(q).unwrap().ry(0.1 * q as f64, q).unwrap();
        }
        for q in 0..13 {
            c.cx(q, q + 1).unwrap();
        }
        c.measure_all().unwrap();
        let model = NoiseModel::new()
            .with_one_qubit_kraus(KrausChannel::thermal_relaxation(30.0, 20.0, 2.0).unwrap())
            .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
            .unwrap();
        let backend = StateVectorBackend::default()
            .with_options(SimOptions {
                parallel_min_qubits: 0,
                ..SimOptions::default()
            })
            .with_noise(model);
        let shots = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut rng = SeededRng::new(2);
                    (0..20)
                        .map(|_| backend.run_shot(&c, &mut rng).unwrap())
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(shots(1), shots(4));
    }
}
