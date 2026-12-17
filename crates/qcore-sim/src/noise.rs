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
//! ([`NoiseModel::with_gate_error`]) that name gates and/or qubits. Several errors on
//! the same gate compose in the order they were added, as in Qiskit Aer (M9,
//! `docs/noise-parity.md`). A `delay` takes errors by name, and thermal relaxation over
//! its duration ([`NoiseModel::with_delay_relaxation`], Aer's `RelaxationNoisePass`).

use crate::frames::Frames;
use crate::gates::{Mat2, Mat4};
use crate::rng::RandomSource;
use crate::statevector::StateVector;
use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Case, Circuit, Gate, Op, Qubit};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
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
    /// The sample time `dt` is not a positive finite number of seconds.
    InvalidDt { value: f64 },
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
                "no noise rule for gate {name:?}: use id, x, y, z, h, s, sdg, t, tdg, rx, ry, rz, p, cx, cz, swap, cp, mcphase, measure, reset or delay"
            ),
            NoiseError::InvalidQubits { qubits, expected } => write!(
                f,
                "noise rule qubits {qubits:?}: need {expected} distinct qubits"
            ),
            NoiseError::InvalidDt { value } => {
                write!(f, "dt = {value} s: need a positive finite number of seconds")
            }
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pauli {
    X,
    Y,
    Z,
}

/// The product of two Paulis up to phase (`None` is the identity).
fn pauli_product(a: Option<Pauli>, b: Option<Pauli>) -> Option<Pauli> {
    let bits = |p: Option<Pauli>| match p {
        None => 0u8,
        Some(Pauli::X) => 1,
        Some(Pauli::Z) => 2,
        Some(Pauli::Y) => 3,
    };
    match bits(a) ^ bits(b) {
        0 => None,
        1 => Some(Pauli::X),
        2 => Some(Pauli::Z),
        _ => Some(Pauli::Y),
    }
}

/// The largest Pauli channel, in qubits: `depolarizing(8)` already has 65 535 terms.
pub const MAX_PAULI_QUBITS: usize = 8;

/// A Pauli channel on 1 to [`MAX_PAULI_QUBITS`] qubits: with probability `p_P` the Pauli
/// string `P` follows the gate, otherwise nothing does.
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
    /// probability, so it is not listed. Labels longer than [`MAX_PAULI_QUBITS`] are
    /// [`NoiseError::InvalidPauliLabel`].
    pub fn new(terms: &[(&str, f64)]) -> Result<Self, NoiseError> {
        let num_qubits = terms.first().map_or(1, |(label, _)| label.len());
        let mut parsed = Vec::with_capacity(terms.len());
        let mut total = 0.0;
        for &(label, p) in terms {
            let bad = || NoiseError::InvalidPauliLabel {
                label: label.to_owned(),
            };
            if label.len() != num_qubits || !(1..=MAX_PAULI_QUBITS).contains(&num_qubits) {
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

    /// Depolarizing channel `ρ → (1 − p) ρ + p · I / 2^n` on `num_qubits` (1 to
    /// [`MAX_PAULI_QUBITS`]; more is [`NoiseError::WrongChannelSize`]), Qiskit's
    /// convention: each of the 4^n − 1 non-identity Paulis has probability `p / 4^n`, so
    /// `p` may go up to `4^n / (4^n − 1)`.
    pub fn depolarizing(num_qubits: usize, p: f64) -> Result<Self, NoiseError> {
        if !(1..=MAX_PAULI_QUBITS).contains(&num_qubits) {
            return Err(NoiseError::WrongChannelSize {
                expected: MAX_PAULI_QUBITS,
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

    /// True when no term has a nonzero probability (Aer's `ideal()`).
    fn is_ideal(&self) -> bool {
        self.terms.iter().all(|(_, p)| *p == 0.0)
    }

    /// The terms with the identity first, carrying the remaining probability.
    fn terms_with_identity(&self) -> impl Iterator<Item = (Vec<Option<Pauli>>, f64)> + '_ {
        let rest = 1.0 - self.terms.iter().map(|(_, p)| p).sum::<f64>();
        std::iter::once((vec![None; self.num_qubits], rest.max(0.0)))
            .chain(self.terms.iter().cloned())
    }

    /// `self` followed by `next` as one channel (Aer's `compose`): probabilities multiply
    /// and the Pauli strings multiply, the phase dropped. Terms keep the order in which
    /// they first appear, `self`'s terms outermost.
    fn then(&self, next: &PauliChannel) -> PauliChannel {
        let mut terms: Vec<(Vec<Option<Pauli>>, f64)> = Vec::new();
        let mut index: HashMap<Vec<Option<Pauli>>, usize> = HashMap::new();
        for (a, pa) in self.terms_with_identity() {
            for (b, pb) in next.terms_with_identity() {
                let product: Vec<Option<Pauli>> = a
                    .iter()
                    .zip(&b)
                    .map(|(&x, &y)| pauli_product(x, y))
                    .collect();
                if product.iter().all(Option::is_none) {
                    continue;
                }
                match index.get(&product) {
                    Some(&i) => terms[i].1 += pa * pb,
                    None => {
                        index.insert(product.clone(), terms.len());
                        terms.push((product, pa * pb));
                    }
                }
            }
        }
        PauliChannel {
            num_qubits: self.num_qubits,
            terms,
        }
    }

    /// Every term on `qubits` (the gate's qubits, in order), identity first, as
    /// `(x, z, p)`: bit masks over the register of the qubits where the Pauli has an X
    /// part (X, Y) and a Z part (Z, Y).
    pub(crate) fn masks(&self, qubits: &[Qubit]) -> Vec<(usize, usize, f64)> {
        self.terms_with_identity()
            .map(|(ps, p)| {
                let (mut x, mut z) = (0usize, 0usize);
                for (&q, pauli) in qubits.iter().zip(&ps) {
                    match pauli {
                        Some(Pauli::X) => x |= 1 << q,
                        Some(Pauli::Z) => z |= 1 << q,
                        Some(Pauli::Y) => {
                            x |= 1 << q;
                            z |= 1 << q;
                        }
                        None => {}
                    }
                }
                (x, z, p)
            })
            .collect()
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

    /// True when the error is the identity up to a global phase: a Pauli channel whose
    /// probabilities are all 0, or a single Kraus operator equal to a phase times the
    /// identity within 1e-12 (Aer's `ideal()`).
    pub fn is_ideal(&self) -> bool {
        match self {
            QuantumError::Pauli(p) => p.is_ideal(),
            QuantumError::Kraus(k) => k.ops.len() == 1 && phase_identity(&k.ops[0]),
            QuantumError::TwoQubitKraus(k) => k.ops.len() == 1 && phase_identity(&k.ops[0]),
        }
    }
}

/// True when `k` is `e^{iφ} · I` within 1e-12 per entry.
fn phase_identity<const N: usize>(k: &[[Complex64; N]; N]) -> bool {
    let d = k[0][0];
    (0..N).all(|r| (0..N).all(|c| (k[r][c] - if r == c { d } else { ZERO }).norm() <= 1e-12))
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

/// Number of qubits of `mcphase` in [`GATE_NAMES`]: any number from 3 on.
const ANY_FROM_3: usize = 0;

/// Names a rule can name, with the number of qubits of each (Aer's names).
const GATE_NAMES: [(&str, usize); 21] = [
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
    ("mcphase", ANY_FROM_3),
    ("measure", 1),
    ("reset", 1),
    ("delay", 1),
];

/// True for the names of unitary gates (not `measure`, `reset` or `delay`).
fn is_gate(name: &str) -> bool {
    !matches!(name, "measure" | "reset" | "delay")
}

/// The gates a rule or slot without names covers for an error on `size` qubits:
/// every unitary gate on that many qubits (`mcphase` from 3 qubits on), never
/// `measure`, `reset` or `delay`.
fn gates_of_size(size: usize) -> Vec<&'static str> {
    if size >= 3 {
        return vec!["mcphase"];
    }
    GATE_NAMES
        .iter()
        .filter(|&&(name, arity)| arity == size && is_gate(name))
        .map(|&(name, _)| name)
        .collect()
}

/// The name of `op` as a noise rule names it (Aer's names; a one-qubit `mcp` is `p`, a
/// two-qubit one `cp`, a larger one `mcphase`).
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
            _ => "mcphase",
        },
        Op::Measure { .. } => "measure",
        Op::Reset { .. } => "reset",
        Op::Delay { .. } => "delay",
        Op::Barrier
        | Op::IfElse { .. }
        | Op::While { .. }
        | Op::For { .. }
        | Op::Switch { .. }
        | Op::Store { .. }
        | Op::Break
        | Op::Continue => return None,
    })
}

/// One `with_gate_error` call.
#[derive(Clone, Debug, PartialEq)]
struct Rule {
    /// Gate names; empty for every gate with as many qubits as the error.
    gates: Vec<&'static str>,
    /// The op's qubits, in order; `None` for any qubits.
    qubits: Option<Vec<Qubit>>,
    error: QuantumError,
}

/// The errors that follow one op, in the order they act. Adjacent Pauli channels are
/// folded into one, so a chain of Pauli channels is a single channel (one draw).
type Chain = Vec<QuantumError>;

fn push_error(chain: &mut Chain, error: &QuantumError) {
    if let (Some(QuantumError::Pauli(last)), QuantumError::Pauli(next)) = (chain.last_mut(), error)
    {
        *last = last.then(next);
    } else {
        chain.push(error.clone());
    }
}

/// Every op's error chain, resolved once when the model changes.
#[derive(Clone, Debug, Default, PartialEq)]
struct ErrorTable {
    /// `(name, number of qubits)` → the slot, then the rules without qubits, in the
    /// order they were added.
    defaults: BTreeMap<(&'static str, usize), Chain>,
    /// `name` → `(qubits, rules with exactly those qubits in the order added)`.
    locals: BTreeMap<&'static str, Vec<(Vec<Qubit>, Chain)>>,
}

/// A gate error as Kraus operators on the op's qubits, for exact (density-matrix)
/// simulation: Pauli channels become `√p_P · P` plus `√(1 − Σ p) · I`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum KrausOps {
    /// The chain's channels in the order they act, each as its Kraus operators.
    One(Vec<Vec<Mat2>>, Qubit),
    /// As `One`, with operators in Qiskit's order (`x_0 + 2·x_1`) on `(q0, q1)`, the
    /// op's qubit order.
    Two(Vec<Vec<Mat4>>, Qubit, Qubit),
    /// A Pauli channel on three or more qubits, in the op's qubit order (its 4^k × 4^k
    /// superoperator is never built).
    Pauli(PauliChannel, Vec<Qubit>),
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

/// The one-qubit Pauli channel's Kraus operators `√p_P · P`, identity first.
fn pauli_kraus1(channel: &PauliChannel) -> Vec<Mat2> {
    channel
        .terms_with_identity()
        .map(|(ps, p)| {
            let m = pauli_matrix(ps[0]);
            let s = real(p.sqrt());
            [[m[0][0] * s, m[0][1] * s], [m[1][0] * s, m[1][1] * s]]
        })
        .collect()
}

/// The two-qubit Pauli channel's Kraus operators `√p_P · P`, identity first, in
/// Qiskit's order (`x_0 + 2·x_1`).
fn pauli_kraus2(channel: &PauliChannel) -> Vec<Mat4> {
    channel
        .terms_with_identity()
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
        .collect()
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

    /// True when no bit is ever flipped (Aer's `ideal()`).
    pub fn is_ideal(&self) -> bool {
        self.p1_given_0 == 0.0 && self.p0_given_1 == 0.0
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

/// Which errors a backend adds, resolved per op as in Qiskit Aer:
///
/// - The all-gate slots put one channel after every one-qubit gate (Pauli or Kraus)
///   and one Pauli channel after every two-qubit gate (`cx`, `cz`, `swap` and
///   two-qubit `cp`/`mcp`); multi-controlled phases on more qubits, `measure` and
///   `reset` get no slot error.
/// - Rules from [`NoiseModel::with_gate_error`] add errors per gate name and qubits.
/// - An op's errors are a chain. If any rule names the op's exact qubits, the chain is
///   those rules in the order they were added (they replace the rest). Otherwise it is
///   the slot, then the matching rules without qubits in the order they were added.
///   The chain acts in that order; adjacent Pauli channels fold into one.
/// - An error on `measure` acts before the measurement; every other error after its op.
/// - A `delay` takes errors only from rules that name it; after them comes thermal
///   relaxation over its duration ([`NoiseModel::with_delay_relaxation`]). A delay
///   with neither is the identity and costs nothing.
/// - A readout error on every measured clbit, or per qubit
///   ([`NoiseModel::with_readout_error_on`]), which replaces it on that qubit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NoiseModel {
    one_qubit: Option<PauliChannel>,
    one_qubit_kraus: Option<KrausChannel>,
    two_qubit: Option<PauliChannel>,
    readout: Option<ReadoutError>,
    /// Per-qubit readout errors, in the order first set.
    qubit_readout: Vec<(Qubit, ReadoutError)>,
    rules: Vec<Rule>,
    table: ErrorTable,
    /// `with_delay_relaxation` calls in the order added (the last matching one wins).
    delay_relaxation: Vec<(Option<Vec<Qubit>>, DelayRelaxation)>,
    /// Seconds per `dt`, for delays measured in samples.
    dt: Option<f64>,
}

/// Thermal relaxation over a delay's duration: relaxation times `t1`, `t2` in seconds
/// (`t2 ≤ 2·t1`) and the excited-state population at equilibrium.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DelayRelaxation {
    t1: f64,
    t2: f64,
    excited_state_population: f64,
}

impl NoiseModel {
    /// No errors.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `channel` (on one qubit) after every one-qubit gate, replacing any
    /// one-qubit channel set before. It acts before the rules without qubits.
    pub fn with_one_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 1)?;
        self.one_qubit = Some(channel);
        self.one_qubit_kraus = None;
        self.rebuild();
        Ok(self)
    }

    /// Adds the Kraus `channel` after every one-qubit gate, replacing any one-qubit
    /// channel set before. It acts before the rules without qubits.
    pub fn with_one_qubit_kraus(mut self, channel: KrausChannel) -> Self {
        self.one_qubit_kraus = Some(channel);
        self.one_qubit = None;
        self.rebuild();
        self
    }

    /// Adds `channel` (on two qubits) after every two-qubit gate, replacing any
    /// two-qubit channel set before. It acts before the rules without qubits.
    pub fn with_two_qubit_error(mut self, channel: PauliChannel) -> Result<Self, NoiseError> {
        expect_size(&channel, 2)?;
        self.two_qubit = Some(channel);
        self.rebuild();
        Ok(self)
    }

    /// Adds `error` to the ops named in `gates` (Aer's names: `id`, `x`, `y`, `z`, `h`,
    /// `s`, `sdg`, `t`, `tdg`, `rx`, `ry`, `rz`, `p`, `cx`, `cz`, `swap`, `cp`, `mcphase`
    /// for a multi-controlled phase on three or more qubits, `measure`, `reset`, `delay`;
    /// empty for every unitary gate with as many qubits as the error, which never
    /// includes `measure`, `reset` or `delay`) when they act on exactly
    /// `qubits`, in that order (`None` for any qubits), as Aer's `add_quantum_error` /
    /// `add_all_qubit_quantum_error`.
    ///
    /// Errors added for the same op compose in the order they were added; an error with
    /// qubits replaces, on those qubits, the slot and the errors without qubits (see
    /// [`NoiseModel`]). An ideal error ([`QuantumError::is_ideal`]) is checked and then
    /// ignored, as in Aer. For a two-qubit error, its first qubit is the gate's first
    /// qubit (the control of `cx`). `measure`, `reset` and `delay` take one-qubit errors;
    /// the error on `measure` acts before the measurement.
    pub fn with_gate_error(
        mut self,
        error: impl Into<QuantumError>,
        gates: &[&str],
        qubits: Option<&[Qubit]>,
    ) -> Result<Self, NoiseError> {
        let error = error.into();
        let size = error.num_qubits();
        let mut names = Vec::with_capacity(gates.len());
        for &name in gates {
            match GATE_NAMES.iter().find(|(n, _)| *n == name) {
                None => {
                    return Err(NoiseError::UnknownGate {
                        name: name.to_owned(),
                    })
                }
                Some(&(_, ANY_FROM_3)) if size < 3 => {
                    return Err(NoiseError::WrongChannelSize {
                        expected: 3,
                        found: size,
                    })
                }
                Some(&(_, arity)) if arity != ANY_FROM_3 && arity != size => {
                    return Err(NoiseError::WrongChannelSize {
                        expected: arity,
                        found: size,
                    })
                }
                Some(&(n, _)) => names.push(n),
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
        if error.is_ideal() {
            return Ok(self);
        }
        self.rules.push(Rule {
            gates: names,
            qubits: qubits.map(<[Qubit]>::to_vec),
            error,
        });
        self.rebuild();
        Ok(self)
    }

    /// Adds `error` to every measured clbit, replacing any all-qubit readout error set
    /// before. A per-qubit error replaces it on its qubit.
    pub fn with_readout_error(mut self, error: ReadoutError) -> Self {
        self.readout = Some(error);
        self
    }

    /// Sets the readout error of measurements of `qubit`, replacing the all-qubit error
    /// and any earlier error set for that qubit, as Aer's `add_readout_error(e, [q])`. An
    /// ideal error is ignored, as in Aer. A clbit takes the error of the qubit whose
    /// measurement wrote it last.
    pub fn with_readout_error_on(mut self, qubit: Qubit, error: ReadoutError) -> Self {
        if error.is_ideal() {
            return self;
        }
        match self.qubit_readout.iter_mut().find(|(q, _)| *q == qubit) {
            Some(entry) => entry.1 = error,
            None => self.qubit_readout.push((qubit, error)),
        }
        self
    }

    /// Adds thermal relaxation after every `delay` on `qubits` (`None` for every qubit),
    /// over the delay's duration, as Aer's `RelaxationNoisePass(t1s, t2s, dt,
    /// op_types=[Delay])` (which `NoiseModel.from_backend` installs): the channel is
    /// [`KrausChannel::thermal_relaxation_with_excited_population`]`(t1, t2, duration in
    /// seconds, excited_state_population)`, acting after the errors the delay takes by
    /// name. `t1` and `t2` are in seconds. A later call replaces an earlier one on the
    /// qubits they share. A delay in `dt` needs [`NoiseModel::with_dt`]; without it the
    /// run returns [`SimError::MissingDt`].
    pub fn with_delay_relaxation(
        mut self,
        t1: f64,
        t2: f64,
        excited_state_population: f64,
        qubits: Option<&[Qubit]>,
    ) -> Result<Self, NoiseError> {
        KrausChannel::thermal_relaxation_with_excited_population(
            t1,
            t2,
            0.0,
            excited_state_population,
        )?;
        if let Some(qs) = qubits {
            let distinct = qs.iter().enumerate().all(|(i, q)| !qs[..i].contains(q));
            if qs.is_empty() || !distinct {
                return Err(NoiseError::InvalidQubits {
                    qubits: qs.to_vec(),
                    expected: qs.len().max(1),
                });
            }
        }
        self.delay_relaxation.push((
            qubits.map(<[Qubit]>::to_vec),
            DelayRelaxation {
                t1,
                t2,
                excited_state_population,
            },
        ));
        Ok(self)
    }

    /// Sets the duration of one `dt` sample, in seconds (Aer's `dt` argument of
    /// `RelaxationNoisePass`), for delays measured in `dt`.
    pub fn with_dt(mut self, dt: f64) -> Result<Self, NoiseError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(NoiseError::InvalidDt { value: dt });
        }
        self.dt = Some(dt);
        Ok(self)
    }

    /// True when any op has an error channel (each shot then needs its own run).
    pub fn has_gate_errors(&self) -> bool {
        !self.table.defaults.is_empty()
            || !self.table.locals.is_empty()
            || !self.delay_relaxation.is_empty()
    }

    /// True when errors depend on the state, so they are sampled during the run (any
    /// error that is not a Pauli channel, delay relaxation included). The stabilizer
    /// backend and stabilizer sessions reject such models.
    pub fn has_kraus(&self) -> bool {
        let kraus = |chain: &Chain| chain.iter().any(|e| !matches!(e, QuantumError::Pauli(_)));
        !self.delay_relaxation.is_empty()
            || self.table.defaults.values().any(kraus)
            || self
                .table
                .locals
                .values()
                .flatten()
                .any(|(_, chain)| kraus(chain))
    }

    /// Resolves every op's chain from the slots and rules.
    fn rebuild(&mut self) {
        let mut table = ErrorTable::default();
        let slots = [
            (
                1,
                self.one_qubit_kraus
                    .clone()
                    .map(QuantumError::Kraus)
                    .or_else(|| self.one_qubit.clone().map(QuantumError::Pauli)),
            ),
            (2, self.two_qubit.clone().map(QuantumError::Pauli)),
        ];
        for (size, slot) in &slots {
            if let Some(error) = slot {
                for name in gates_of_size(*size) {
                    push_error(table.defaults.entry((name, *size)).or_default(), error);
                }
            }
        }
        for rule in &self.rules {
            let size = rule.error.num_qubits();
            let names = if rule.gates.is_empty() {
                gates_of_size(size)
            } else {
                rule.gates.clone()
            };
            for name in names {
                match &rule.qubits {
                    None => {
                        push_error(table.defaults.entry((name, size)).or_default(), &rule.error)
                    }
                    Some(qs) => {
                        let list = table.locals.entry(name).or_default();
                        let i = match list.iter().position(|(q, _)| q == qs) {
                            Some(i) => i,
                            None => {
                                list.push((qs.clone(), Chain::new()));
                                list.len() - 1
                            }
                        };
                        push_error(&mut list[i].1, &rule.error);
                    }
                }
            }
        }
        self.table = table;
    }

    /// The errors after `op` (before it for a measurement), in the order they act.
    fn chain(&self, op: &Op) -> &[QuantumError] {
        let Some(name) = gate_name(op) else {
            return &[];
        };
        let qubits = op.qubits();
        if let Some((_, chain)) = self
            .table
            .locals
            .get(name)
            .and_then(|list| list.iter().find(|(q, _)| *q == qubits))
        {
            return chain;
        }
        self.table
            .defaults
            .get(&(name, qubits.len()))
            .map_or(&[], Vec::as_slice)
    }

    /// The thermal relaxation after a `delay` over its duration, if a
    /// [`NoiseModel::with_delay_relaxation`] call covers its qubit and the duration is
    /// not 0 (`None` for any other op).
    fn delay_relaxation(&self, op: &Op) -> Result<Option<KrausChannel>, SimError> {
        let Op::Delay { qubit, duration } = *op else {
            return Ok(None);
        };
        let Some((_, r)) = self
            .delay_relaxation
            .iter()
            .rev()
            .find(|(qs, _)| qs.as_ref().is_none_or(|qs| qs.contains(&qubit)))
        else {
            return Ok(None);
        };
        let time = duration.seconds(self.dt).ok_or(SimError::MissingDt)?;
        if time == 0.0 {
            return Ok(None);
        }
        KrausChannel::thermal_relaxation_with_excited_population(
            r.t1,
            r.t2,
            time,
            r.excited_state_population,
        )
        .map(Some)
        .map_err(|_| SimError::InvalidDelayTime)
    }

    /// The errors of `op` as Kraus operators on its qubits, in the order they act, or
    /// `None` for no error. For backends that apply channels exactly (the density
    /// matrix, M8). The error of a measurement acts before it.
    pub(crate) fn kraus_for(&self, op: &Op) -> Result<Option<KrausOps>, SimError> {
        let chain = self.chain(op);
        let relaxation = self.delay_relaxation(op)?;
        if chain.is_empty() && relaxation.is_none() {
            return Ok(None);
        }
        let qubits = op.qubits();
        Ok(Some(match qubits[..] {
            [q] => KrausOps::One(
                chain
                    .iter()
                    .map(|e| match e {
                        QuantumError::Pauli(p) => pauli_kraus1(p),
                        QuantumError::Kraus(k) => k.ops.clone(),
                        QuantumError::TwoQubitKraus(_) => {
                            unreachable!("rules match only errors of the op's size")
                        }
                    })
                    .chain(relaxation.map(|k| k.ops))
                    .collect(),
                q,
            ),
            [q0, q1] => KrausOps::Two(
                chain
                    .iter()
                    .map(|e| match e {
                        QuantumError::Pauli(p) => pauli_kraus2(p),
                        QuantumError::TwoQubitKraus(k) => k.ops.clone(),
                        QuantumError::Kraus(_) => {
                            unreachable!("rules match only errors of the op's size")
                        }
                    })
                    .collect(),
                q0,
                q1,
            ),
            _ => match chain {
                // Errors on three or more qubits are Pauli channels, which fold into one.
                [QuantumError::Pauli(p)] => KrausOps::Pauli(p.clone(), qubits),
                _ => unreachable!("chains on 3+ qubits hold one folded Pauli channel"),
            },
        }))
    }

    /// The Pauli gates of one draw from `channel` on `qubits` (none for no error).
    fn sample_paulis(
        channel: &PauliChannel,
        qubits: &[Qubit],
        rng: &mut dyn RandomSource,
    ) -> Vec<Op> {
        channel
            .sample(rng)
            .map(|paulis| {
                qubits
                    .iter()
                    .zip(paulis)
                    .filter_map(|(&q, p)| p.map(|p| pauli_op(p, q)))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The errors of `op` for a trajectory backend, each as a [`Step`]: Pauli channels
    /// are sampled now (one draw each), Kraus channels are left to the backend to
    /// sample from its state. Steps run after `op`, or before it for a measurement
    /// ([`is_before`]).
    /// A delay's relaxation comes last, as a Kraus step.
    pub(crate) fn steps<'a>(
        &'a self,
        op: &Op,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<Step<'a>>, SimError> {
        let chain = self.chain(op);
        let relaxation = self.delay_relaxation(op)?;
        if chain.is_empty() && relaxation.is_none() {
            return Ok(Vec::new());
        }
        let qubits = op.qubits();
        let mut steps: Vec<Step<'a>> = chain
            .iter()
            .map(|e| match e {
                QuantumError::Pauli(c) => Step::Paulis(Self::sample_paulis(c, &qubits, rng)),
                QuantumError::Kraus(k) => Step::Kraus(Cow::Borrowed(k), qubits[0]),
                QuantumError::TwoQubitKraus(k) => Step::TwoQubitKraus(k, qubits[0], qubits[1]),
            })
            .collect();
        if let Some(k) = relaxation {
            steps.push(Step::Kraus(Cow::Owned(k), qubits[0]));
        }
        Ok(steps)
    }

    /// Runs `circuit` on `state` with this model's errors, writing measurements into
    /// `clbits`: Kraus models, and every model with gate errors on a circuit with loops,
    /// sample during the run ([`Self::run_trajectory`]); other Pauli-only models
    /// pre-sample their errors (one draw per noisy op, in op order, the ops of every body
    /// of a conditional block or switch included), then the readout error takes one
    /// draw per measured clbit, in clbit order — or, in a circuit with conditional
    /// blocks, one draw right after each measurement. This is the draw order of one
    /// shot of the state-vector backend.
    ///
    /// The register starts as `clbits` and the variables as `values` (a session's
    /// carried state, or zero and the initial values); both hold the end of the run.
    pub(crate) fn run(
        &self,
        state: &mut StateVector,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        let readout = circuit.has_conditions().then_some(self);
        if self.has_kraus() || (self.has_gate_errors() && circuit.has_loops()) {
            self.run_trajectory(state, circuit, rng, clbits, values)?;
        } else if self.has_gate_errors() {
            let sampled = self.sample_errors(circuit, rng)?;
            state.run_ops(&sampled, rng, clbits, values, readout)?;
        } else {
            state.run_ops(circuit, rng, clbits, values, readout)?;
        }
        self.misread(clbits, &measured_clbits(circuit), rng);
        Ok(())
    }

    /// Runs `circuit` on `state` with Kraus errors sampled during the run: gates between
    /// noisy points run fused; at each Kraus channel the queued ops run and a Kraus
    /// operator is sampled (one draw); Pauli errors are sampled when their op is reached
    /// (one draw per channel) and queued as gates. Before control flow reads the
    /// register (a condition, a `while` check, a switch, a store) the queued ops run,
    /// wherever the read happens, right after a body closes included; only the ops
    /// a path reaches run, each with its errors (`docs/control-flow.md`, D4).
    /// Measurements write into `clbits`; the variables start as `values` and hold
    /// their final values at the end.
    pub(crate) fn run_trajectory(
        &self,
        state: &mut StateVector,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        let mut t = Trajectory {
            model: self,
            readout: circuit.has_conditions().then_some(self),
            queued: Circuit::new(circuit.num_qubits(), circuit.num_clbits()),
        };
        let max = state.options().max_while_iterations;
        let mut frames = Frames::with_values(circuit.ops(), max, circuit.vars(), values.to_vec());
        t.run(state, &mut frames, rng, clbits)?;
        t.flush(state, rng, clbits)?;
        values.copy_from_slice(frames.values());
        Ok(())
    }

    /// The circuit with one sampled error at each noisy op, as X/Y/Z gates (before a
    /// measurement, after any other op); one draw from `rng` per noisy op, in op order,
    /// through every body of every conditional block and switch (in [`Op::bodies`]
    /// order), so the draws do not depend on the outcomes. The errors of a body that
    /// does not run are dropped. A loop has no fixed number of draws: it fails with
    /// [`SimError::UnsupportedNoise`] (callers that can, sample during the run instead).
    pub(crate) fn sample_errors(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Circuit, SimError> {
        debug_assert!(!self.has_kraus(), "Kraus errors are sampled during the run");
        let mut out = circuit.empty_like();
        for op in self.sample_ops(circuit.ops(), rng)? {
            out.push(op).expect(
                "ops of a valid circuit, and Paulis on their qubits, are valid on the same registers",
            );
        }
        Ok(out)
    }

    fn sample_ops(&self, ops: &[Op], rng: &mut dyn RandomSource) -> Result<Vec<Op>, SimError> {
        let mut out = Vec::with_capacity(ops.len());
        for op in ops {
            match op {
                Op::IfElse {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    let then_ops = self.sample_ops(then_ops, rng)?;
                    let else_ops = self.sample_ops(else_ops, rng)?;
                    out.push(Op::IfElse {
                        condition: condition.clone(),
                        then_ops,
                        else_ops,
                    });
                    continue;
                }
                Op::Switch {
                    value,
                    cases,
                    default,
                } => {
                    let mut sampled = Vec::with_capacity(cases.len());
                    for case in cases {
                        sampled.push(Case::new(
                            case.values.clone(),
                            self.sample_ops(&case.body, rng)?,
                        ));
                    }
                    let default = self.sample_ops(default, rng)?;
                    out.push(Op::Switch {
                        value: value.clone(),
                        cases: sampled,
                        default,
                    });
                    continue;
                }
                Op::While { .. } | Op::For { .. } => return Err(SimError::UnsupportedNoise),
                _ => {}
            }
            let before = is_before(op);
            if !before {
                out.push(op.clone());
            }
            out.extend(self.pauli_errors(op, rng)?);
            if before {
                out.push(op.clone());
            }
        }
        Ok(out)
    }

    /// The Pauli errors of one run of `op` (not a block), sampled now: one draw per
    /// Pauli channel in its chain. They go before `op` when [`is_before`], else after.
    pub(crate) fn pauli_errors(
        &self,
        op: &Op,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<Op>, SimError> {
        let mut out = Vec::new();
        for step in self.steps(op, rng)? {
            if let Step::Paulis(paulis) = step {
                out.extend(paulis);
            }
        }
        Ok(out)
    }

    /// The readout error of a measurement of `qubit`, if any.
    fn readout_for(&self, qubit: Qubit) -> Option<&ReadoutError> {
        self.qubit_readout
            .iter()
            .find(|(q, _)| *q == qubit)
            .map(|(_, e)| e)
            .or(self.readout.as_ref())
    }

    /// The probability that a measurement of `qubit` with outcome `bit` is read as the
    /// other value, if the qubit has a readout error (drawn at the measurement in a
    /// circuit with conditional blocks, as one outcome-tree point).
    pub(crate) fn flip_probability(&self, qubit: Qubit, bit: bool) -> Option<f64> {
        self.readout_for(qubit)
            .map(|r| if bit { r.p0_given_1 } else { r.p1_given_0 })
    }

    /// Applies the readout errors to every clbit a measurement writes (`measured[c]` is
    /// the qubit measured into clbit `c` last), one draw per clbit that has an error,
    /// in clbit order.
    pub(crate) fn misread(
        &self,
        clbits: &mut [bool],
        measured: &[Option<Qubit>],
        rng: &mut dyn RandomSource,
    ) {
        for (bit, q) in clbits.iter_mut().zip(measured) {
            if let Some(r) = q.and_then(|q| self.readout_for(q)) {
                *bit = r.read(*bit, rng);
            }
        }
    }
}

/// The state of one Kraus trajectory ([`NoiseModel::run_trajectory`]): the ops queued
/// since the last Kraus channel or conditional block.
struct Trajectory<'m> {
    model: &'m NoiseModel,
    readout: Option<&'m NoiseModel>,
    queued: Circuit,
}

impl Trajectory<'_> {
    const VALID: &'static str =
        "ops of a valid circuit, and Paulis on their qubits, are valid on the same registers";

    /// Runs the queued ops and empties the queue.
    fn flush(
        &mut self,
        state: &mut StateVector,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        let (n, m) = (self.queued.num_qubits(), self.queued.num_clbits());
        let queued = std::mem::replace(&mut self.queued, Circuit::new(n, m));
        // The queue holds gates, measurements and resets only: no variable to carry.
        state.run_ops(&queued, rng, clbits, &mut [], self.readout)
    }

    fn run(
        &mut self,
        state: &mut StateVector,
        frames: &mut Frames<'_>,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        loop {
            // Queued measurements write the register control flow is about to read: run
            // them before every read, including the reads `next` makes after a body
            // closes (the enclosing `while` check, the block after a block).
            let Some(op) = frames.next_with(clbits, |register| self.flush(state, rng, register))?
            else {
                return Ok(());
            };
            let op: &Op = &op;
            let before = is_before(op);
            if !before {
                self.queued.push(op.clone()).expect(Self::VALID);
            }
            for step in self.model.steps(op, rng)? {
                match step {
                    Step::Paulis(paulis) => {
                        for p in paulis {
                            self.queued.push(p).expect(Self::VALID);
                        }
                    }
                    Step::Kraus(channel, q) => {
                        self.flush(state, rng, clbits)?;
                        channel.apply(state, q, rng);
                    }
                    Step::TwoQubitKraus(channel, q0, q1) => {
                        self.flush(state, rng, clbits)?;
                        channel.apply(state, q0, q1, rng);
                    }
                }
            }
            if before {
                self.queued.push(op.clone()).expect(Self::VALID);
            }
        }
    }
}

/// One error of an op's chain in a trajectory, from [`NoiseModel::steps`].
pub(crate) enum Step<'a> {
    /// Pauli gates sampled for this channel (empty for no error).
    Paulis(Vec<Op>),
    /// A Kraus channel on this qubit, to be sampled from the state (owned for a
    /// delay's relaxation, which depends on its duration).
    Kraus(Cow<'a, KrausChannel>, Qubit),
    /// A two-qubit Kraus channel on the op's qubits `(q0, q1)`, in their order.
    TwoQubitKraus(&'a TwoQubitKrausChannel, Qubit, Qubit),
}

/// True when an op's errors act before it (a measurement), not after.
pub(crate) fn is_before(op: &Op) -> bool {
    matches!(op, Op::Measure { .. })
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

/// For each clbit, the qubit whose measurement writes it last (`None` if never
/// measured): the clbits [`NoiseModel::misread`] applies readout errors to at the end
/// of a shot. All `None` for a circuit with conditional blocks, whose readout errors
/// are drawn at each measurement instead, so a condition reads the misread bit
/// (`docs/dynamic-circuits.md`, D3).
pub(crate) fn measured_clbits(circuit: &Circuit) -> Vec<Option<Qubit>> {
    let mut measured = vec![None; circuit.num_clbits()];
    if circuit.has_conditions() {
        return measured;
    }
    for op in circuit.ops() {
        if let Op::Measure { qubit, clbit } = *op {
            measured[clbit] = Some(qubit);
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
        let Some(KrausOps::One(chain, 3)) = model.kraus_for(&x).unwrap() else {
            panic!("one-qubit Pauli as Kraus")
        };
        let [ops] = &chain[..] else {
            panic!("one channel")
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
        let Some(KrausOps::Two(chain, 2, 0)) = model.kraus_for(&cx).unwrap() else {
            panic!("two-qubit Pauli as Kraus")
        };
        let [ops] = &chain[..] else {
            panic!("one channel")
        };
        assert!(deviation4(ops) < 1e-15);
        // "ZX": X on the first qubit (bit 0), Z on the second: K|00⟩ = √0.3 |01⟩ (index 1).
        assert!((ops[1][1][0].re - 0.3f64.sqrt()).abs() < 1e-15);
        let h = Op::Gate {
            gate: Gate::H,
            target: 1,
        };
        // The slot acts first, then the rule (D1): two channels in that order.
        let Some(KrausOps::One(chain, 1)) = model.kraus_for(&h).unwrap() else {
            panic!("slot and rule on h")
        };
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0], pauli_kraus1(model.one_qubit.as_ref().unwrap()));
        assert_eq!(chain[1], KrausChannel::amplitude_damping(0.2).unwrap().ops);
        assert_eq!(
            model
                .kraus_for(&Op::Measure { qubit: 0, clbit: 0 })
                .unwrap(),
            None
        );
        assert_eq!(NoiseModel::new().kraus_for(&x).unwrap(), None);
    }

    #[test]
    fn pauli_chains_fold_into_one_channel() {
        let a = PauliChannel::new(&[("X", 0.1), ("Z", 0.2)]).unwrap();
        let b = PauliChannel::new(&[("X", 0.3)]).unwrap();
        let ab = a.then(&b);
        let p = |label: &str| {
            let want = PauliChannel::new(&[(label, 0.5)]).unwrap().terms[0]
                .0
                .clone();
            ab.terms
                .iter()
                .find(|(t, _)| *t == want)
                .map_or(0.0, |t| t.1)
        };
        // I: 0.7·0.7 + 0.1·0.3; X: 0.7·0.3 + 0.1·0.7; Z: 0.2·0.7; Y = ZX: 0.2·0.3.
        assert!((p("X") - 0.28).abs() < 1e-15);
        assert!((p("Z") - 0.14).abs() < 1e-15);
        assert!((p("Y") - 0.06).abs() < 1e-15);
        assert_eq!(ab.terms.len(), 3, "the identity is implicit");
        // In a model: the slot and a rule on `x` fold into one channel (one draw); a
        // Kraus channel between Pauli channels keeps three steps.
        let x = Op::Gate {
            gate: Gate::X,
            target: 0,
        };
        let folded = NoiseModel::new()
            .with_one_qubit_error(a.clone())
            .unwrap()
            .with_gate_error(b.clone(), &["x"], None)
            .unwrap();
        assert_eq!(folded.chain(&x), [QuantumError::Pauli(ab)]);
        let mixed = NoiseModel::new()
            .with_one_qubit_error(a)
            .unwrap()
            .with_gate_error(KrausChannel::amplitude_damping(0.1).unwrap(), &["x"], None)
            .unwrap()
            .with_gate_error(b, &["x"], None)
            .unwrap();
        assert_eq!(mixed.chain(&x).len(), 3);
        assert!(mixed.has_kraus() && !folded.has_kraus());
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
        assert_eq!(
            PauliChannel::depolarizing(8, 0.1).unwrap().terms.len(),
            65_535
        );
        assert_eq!(
            PauliChannel::depolarizing(9, 0.1),
            Err(NoiseError::WrongChannelSize {
                expected: MAX_PAULI_QUBITS,
                found: 9
            })
        );
        assert!(PauliChannel::depolarizing(0, 0.1).is_err());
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
        assert!(PauliChannel::new(&[("XYZ", 0.1)]).is_ok());
        assert!(PauliChannel::new(&[("XYZIIIIX", 0.1)]).is_ok());
        assert_eq!(
            PauliChannel::new(&[("XYZIIIIIX", 0.1)]),
            Err(label("XYZIIIIIX"))
        );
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
        let noisy = model.sample_errors(&c, &mut rng).unwrap();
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
                .run_trajectory(&mut sv, &c, &mut rng, &mut bits, &mut [])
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
            .run_trajectory(&mut sv, &c, &mut rng, &mut [], &mut [])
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
