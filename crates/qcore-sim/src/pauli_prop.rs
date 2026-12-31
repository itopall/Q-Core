//! Expectation values of wide circuits by Pauli propagation.
//!
//! The observable moves backwards through the circuit (the Heisenberg picture) instead
//! of a state moving forwards: `⟨0|U† O U|0⟩` needs only the Pauli strings of `U† O U`,
//! and on |0…0⟩ only those without X or Y count. The cost follows the number of strings,
//! not the number of qubits. Design: `docs/pauli-propagation.md`.
//!
//! - **Clifford gates cost nothing per string.** The circuit is first rewritten as
//!   `U = C · R_m … R_1`, `C` Clifford and each `R_i = exp(−i θ_i G_i / 2)` with a Pauli
//!   string `G_i`: every Clifford gate only updates a frame that says what each Pauli
//!   becomes behind it. A phase on `k` qubits is `2^k − 1` such rotations.
//! - **A rotation** leaves a string that commutes with `G` alone and turns the pair
//!   `(P, iGP)` by `θ` otherwise, so it can at most double the number of strings.
//! - **Strings that can only give 0 go first.** On |0…0⟩ a string with an X or Y counts 0,
//!   and only a rotation whose generator has an X or Y on that qubit can remove it. Once no
//!   such rotation is left, the string is removed at no error.
//! - **Truncation.** After a rotation, strings whose coefficient fell below `min_coeff`
//!   are dropped, and the smallest ones when more than `max_terms` are left. A Pauli
//!   string's expectation value is in `[−1, 1]` in every state, so a dropped `c·P` moves
//!   the result by at most `|c|`, whatever the rest of the circuit does. The sum of all
//!   dropped `|c|` is therefore a guaranteed bound on the truncation error, reported as
//!   [`PauliPropagation::error_bound`].
//! - **Determinism.** The strings live in a fixed number of shards and every sum runs in
//!   shard order, so results do not depend on the thread count.

mod sum;

use crate::statevector::check_bound;
use crate::SimError;
use qcore_ir::{Circuit, Gate, IrError, Op, Qubit};
use std::f64::consts::{FRAC_PI_2, PI};
use sum::PauliSum;

/// When a propagation drops strings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PauliPropagationOptions {
    /// Drops a string once a rotation leaves its coefficient below this magnitude, in the
    /// units of the observable. 0 keeps every string that is not exactly zero.
    pub min_coeff: f64,
    /// Keeps at most this many strings, the largest coefficients first. One string takes
    /// about `40 + n/4` bytes for `n` qubits, twice that while a rotation runs.
    pub max_terms: usize,
}

impl Default for PauliPropagationOptions {
    fn default() -> Self {
        Self {
            min_coeff: 1e-6,
            max_terms: 1 << 20,
        }
    }
}

/// An expectation value from [`propagate`], and how far it can be off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PauliPropagation {
    /// The expectation value, truncated as the options say.
    pub value: f64,
    /// The exact value is within this distance of `value`, up to rounding: the sum of the
    /// magnitudes of every dropped coefficient. It is 0 when nothing was dropped. It
    /// assumes that all dropped strings err the same way, so the real error is usually
    /// much smaller, but how much smaller is not known. See
    /// [`PauliPropagation::bound_is_informative`].
    pub error_bound: f64,
    /// `Σ |c_k|` over the observable's distinct strings: no state gives a value outside
    /// `[−observable_norm, observable_norm]`.
    pub observable_norm: f64,
    /// How many times a string was dropped.
    pub dropped_terms: u64,
    /// The most strings held after any rotation.
    pub peak_terms: usize,
    /// Rotations the circuit came down to; Clifford gates are not among them.
    pub rotations: usize,
}

impl PauliPropagation {
    /// False when `error_bound` is no smaller than `observable_norm`: then it says nothing
    /// that the observable alone does not, and the error of `value` is not known.
    pub fn bound_is_informative(&self) -> bool {
        self.error_bound < self.observable_norm || self.error_bound == 0.0
    }
}

/// The most qubits [`propagate`] accepts, as the stabilizer backend's default.
pub const MAX_QUBITS: usize = 10_000;

/// The most qubits of one phase gate ([`Op::Mcp`]) that [`propagate`] accepts: it becomes
/// `2^k − 1` rotations.
pub const MAX_PHASE_QUBITS: usize = 16;

/// `⟨0…0|U† O U|0…0⟩` for the bound, unitary `circuit` `U` and `O = Σ coeff · label`, the
/// labels in Qiskit order (the rightmost character on qubit 0) and of any length.
///
/// The circuit may have up to [`MAX_QUBITS`] qubits. The run gets slow and large, or its
/// bound useless, when the circuit has many non-Clifford gates inside the observable's
/// light cone; it never fails for that reason, so read `error_bound`.
///
/// Errors: a circuit that is too wide (`TooManyQubits`), has unbound parameters, a
/// measurement, a reset or control flow (`NonUnitaryCircuit`) or a phase gate on more
/// than [`MAX_PHASE_QUBITS`] qubits (`PhaseTooWide`), terms that form no observable
/// (`InvalidObservable`, as `Observable::from_labels`) or of another width
/// (`ObservableSizeMismatch`), and options out of range (`InvalidPropagationOptions`).
pub fn propagate(
    circuit: &Circuit,
    terms: &[(&str, f64)],
    options: PauliPropagationOptions,
) -> Result<PauliPropagation, SimError> {
    let n = circuit.num_qubits();
    if !options.min_coeff.is_finite() || options.min_coeff < 0.0 || options.max_terms == 0 {
        return Err(SimError::InvalidPropagationOptions);
    }
    if n > MAX_QUBITS {
        return Err(SimError::TooManyQubits {
            requested: n,
            max: MAX_QUBITS,
        });
    }
    check_bound(circuit)?;
    if circuit.has_non_unitary() {
        return Err(SimError::NonUnitaryCircuit);
    }
    let observable = parse(terms, n)?;
    let mut frame = Frame::new(n);
    let mut rotations = Vec::new();
    for op in circuit.ops() {
        frame.push(op, &mut rotations)?;
    }
    let observable: Vec<(Pauli, f64)> = observable
        .iter()
        .map(|(letters, c)| (frame.image(letters), *c))
        .collect();
    // Strings of a fixed width keep them inline and the loops short.
    let run = match n.div_ceil(64) {
        0..=1 => run::<1>,
        2 => run::<2>,
        3 => run::<3>,
        4 => run::<4>,
        5..=8 => run::<8>,
        9..=16 => run::<16>,
        17..=48 => run::<48>,
        _ => run::<{ MAX_QUBITS.div_ceil(64) }>,
    };
    Ok(run(&observable, &rotations, options))
}

fn run<const W: usize>(
    observable: &[(Pauli, f64)],
    rotations: &[Rotation],
    options: PauliPropagationOptions,
) -> PauliPropagation {
    let mut sum = PauliSum::<W>::new(options);
    for (p, c) in observable {
        sum.add(p, *c);
    }
    let observable_norm = sum.norm();
    // `closing[i]`: the qubits where rotation `i` is the first of the circuit, and so the
    // last on the way back, with an X or Y.
    let mut seen = vec![0u64; W];
    let closing: Vec<Vec<u64>> = rotations
        .iter()
        .map(|r| {
            let new = r.generator.x.iter().zip(&mut seen).map(|(x, seen)| {
                let new = x & !*seen;
                *seen |= x;
                new
            });
            new.collect()
        })
        .collect();
    sum.close(&seen.iter().map(|w| !w).collect::<Vec<_>>());
    let mut peak_terms = sum.len();
    for (r, closing) in rotations.iter().zip(&closing).rev() {
        sum.rotate(r, closing);
        peak_terms = peak_terms.max(sum.len());
    }
    let (error_bound, dropped_terms) = sum.dropped();
    PauliPropagation {
        value: sum.total(),
        error_bound,
        observable_norm,
        dropped_terms,
        peak_terms,
        rotations: rotations.len(),
    }
}

/// The letters of a Pauli string other than I, and their qubits.
type Letters = Vec<(Qubit, char)>;

/// The letters of each term and its coefficient, with the checks and errors
/// of `Observable::from_labels`.
fn parse(terms: &[(&str, f64)], n: usize) -> Result<Vec<(Letters, f64)>, SimError> {
    let invalid = |e| Err(SimError::InvalidObservable(e));
    let Some(first) = terms.first() else {
        return invalid(IrError::EmptyObservable);
    };
    let expected = first.0.chars().count();
    let mut out = Vec::with_capacity(terms.len());
    for &(label, coeff) in terms {
        if !label.chars().all(|c| matches!(c, 'I' | 'X' | 'Y' | 'Z')) {
            return invalid(IrError::InvalidPauliLabel {
                label: label.to_owned(),
            });
        }
        if !coeff.is_finite() {
            return invalid(IrError::NonFiniteCoefficient);
        }
        if label.len() != expected {
            return invalid(IrError::PauliSizeMismatch {
                expected,
                got: label.len(),
            });
        }
        let letters = label.chars().rev().enumerate().filter(|&(_, c)| c != 'I');
        out.push((letters.collect(), coeff));
    }
    if expected != n {
        return Err(SimError::ObservableSizeMismatch {
            state: n,
            observable: expected,
        });
    }
    Ok(out)
}

/// `±` a Pauli string as X and Z bit masks (Y sets both), so it is always Hermitian.
#[derive(Clone, Debug, PartialEq)]
struct Pauli {
    x: Vec<u64>,
    z: Vec<u64>,
    negative: bool,
}

/// `|a ∧ b|`.
fn overlap(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(a, b)| (a & b).count_ones()).sum()
}

impl Pauli {
    fn identity(words: usize) -> Self {
        Self {
            x: vec![0; words],
            z: vec![0; words],
            negative: false,
        }
    }

    fn anticommutes(&self, other: &Self) -> bool {
        (overlap(&self.x, &other.z) + overlap(&self.z, &other.x)) % 2 == 1
    }

    /// `i^k · self · other`, which must be Hermitian: `k` is 0 when the two commute and 1
    /// when they do not.
    ///
    /// With `P = i^{|x∧z|} X^x Z^z`, moving `Z^z` past `X^x'` gives `(−1)^{|z∧x'|}`.
    fn product(&self, other: &Self, k: u32) -> Self {
        let xor = |a: &[u64], b: &[u64]| a.iter().zip(b).map(|(a, b)| a ^ b).collect();
        let mut out = Self {
            x: xor(&self.x, &other.x),
            z: xor(&self.z, &other.z),
            negative: false,
        };
        let ys = overlap(&self.x, &self.z) + overlap(&other.x, &other.z);
        let power =
            (k + ys + 2 * overlap(&self.z, &other.x)).wrapping_sub(overlap(&out.x, &out.z)) % 4;
        debug_assert!(power.is_multiple_of(2), "the product is not Hermitian");
        out.negative = self.negative ^ other.negative ^ (power == 2);
        out
    }
}

/// `exp(−i θ G / 2)`, kept as `cos θ` and `sin θ`.
struct Rotation {
    generator: Pauli,
    cos: f64,
    sin: f64,
}

/// `θ` as a number of quarter turns (0–3) when it is a multiple of π/2 to the last few
/// bits. Closer than the stabilizer backend's test: an angle that is merely near one must
/// stay a rotation, or the error bound would miss the difference.
fn quarter_turns(theta: f64) -> Option<u8> {
    let k = (theta / FRAC_PI_2).round();
    let close = (theta - k * FRAC_PI_2).abs() <= 4.0 * f64::EPSILON * (1.0 + theta.abs());
    close.then(|| k.rem_euclid(4.0) as u8)
}

/// The images `C† X_q C` and `C† Z_q C` under the Clifford part `C` of the circuit read so
/// far.
struct Frame {
    x: Vec<Pauli>,
    z: Vec<Pauli>,
}

impl Frame {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let unit = |q: usize, is_x: bool| {
            let mut p = Pauli::identity(words);
            let mask = if is_x { &mut p.x } else { &mut p.z };
            mask[q / 64] |= 1 << (q % 64);
            p
        };
        Self {
            x: (0..n).map(|q| unit(q, true)).collect(),
            z: (0..n).map(|q| unit(q, false)).collect(),
        }
    }

    fn y(&self, q: Qubit) -> Pauli {
        self.x[q].product(&self.z[q], 1)
    }

    /// The image of the string with these letters.
    fn image(&self, letters: &[(Qubit, char)]) -> Pauli {
        let words = self.x.first().map_or(0, |p| p.x.len());
        letters
            .iter()
            .fold(Pauli::identity(words), |p, &(q, letter)| match letter {
                'X' => p.product(&self.x[q], 0),
                'Z' => p.product(&self.z[q], 0),
                _ => p.product(&self.y(q), 0),
            })
    }

    /// Appends `exp(−i θ G / 2)`, `generator` being the image of a `G` on `qubits`: a
    /// multiple of π/2 joins the frame, anything else becomes a rotation.
    fn turn(&mut self, generator: Pauli, theta: f64, qubits: &[Qubit], out: &mut Vec<Rotation>) {
        let Some(k) = quarter_turns(theta) else {
            out.push(Rotation {
                generator,
                cos: theta.cos(),
                sin: theta.sin(),
            });
            return;
        };
        if k == 0 {
            return;
        }
        // G†-conjugation: P → iGP, −P, −iGP for one, two and three quarter turns.
        for &q in qubits {
            for p in [&mut self.x[q], &mut self.z[q]] {
                if p.anticommutes(&generator) {
                    if k != 2 {
                        *p = generator.product(p, 1);
                    }
                    p.negative ^= k != 1;
                }
            }
        }
    }

    fn push(&mut self, op: &Op, out: &mut Vec<Rotation>) -> Result<(), SimError> {
        match *op {
            Op::Gate { gate, target: q } => {
                let angle = || {
                    gate.angle()
                        .and_then(qcore_ir::Angle::value)
                        .expect("bound and outside any loop, as propagate checked")
                };
                let (generator, theta) = match gate {
                    Gate::I => return Ok(()),
                    Gate::H => {
                        std::mem::swap(&mut self.x[q], &mut self.z[q]);
                        return Ok(());
                    }
                    Gate::X => (self.x[q].clone(), PI),
                    Gate::Y => (self.y(q), PI),
                    Gate::Z => (self.z[q].clone(), PI),
                    Gate::S => (self.z[q].clone(), FRAC_PI_2),
                    Gate::Sdg => (self.z[q].clone(), -FRAC_PI_2),
                    Gate::T => (self.z[q].clone(), PI / 4.0),
                    Gate::Tdg => (self.z[q].clone(), -PI / 4.0),
                    Gate::Rx(_) => (self.x[q].clone(), angle()),
                    Gate::Ry(_) => (self.y(q), angle()),
                    // Equal up to a global phase, which no expectation value sees.
                    Gate::Rz(_) | Gate::Phase(_) => (self.z[q].clone(), angle()),
                };
                self.turn(generator, theta, &[q], out);
            }
            Op::Cx { control, target } => {
                self.x[control] = self.x[control].product(&self.x[target], 0);
                self.z[target] = self.z[target].product(&self.z[control], 0);
            }
            Op::Cz { a, b } => {
                self.x[a] = self.x[a].product(&self.z[b], 0);
                self.x[b] = self.x[b].product(&self.z[a], 0);
            }
            Op::Swap { a, b } => {
                self.x.swap(a, b);
                self.z.swap(a, b);
            }
            Op::Mcp { ref qubits, lambda } => {
                let lambda = lambda
                    .value()
                    .expect("bound and outside any loop, as propagate checked");
                self.phase(qubits, lambda, out)?;
            }
            Op::Barrier | Op::Delay { .. } => {}
            _ => unreachable!("propagate refused circuits with other ops"),
        }
        Ok(())
    }

    /// `e^{iλ}` on the all-ones state of `qubits`: the projector on that state is
    /// `2^{−k} Σ_S (−1)^{|S|} Z_S` over the subsets `S`, whose terms commute, so the gate is
    /// one rotation about each `Z_S` by `−(−1)^{|S|} λ / 2^{k−1}`.
    fn phase(
        &mut self,
        qubits: &[Qubit],
        lambda: f64,
        out: &mut Vec<Rotation>,
    ) -> Result<(), SimError> {
        let k = qubits.len();
        let half_turns = quarter_turns(lambda).filter(|t| t % 2 == 0);
        if half_turns == Some(0) {
            return Ok(());
        }
        if let ([a, b], Some(_)) = (qubits, half_turns) {
            return self.push(&Op::Cz { a: *a, b: *b }, out);
        }
        if k > MAX_PHASE_QUBITS {
            return Err(SimError::PhaseTooWide {
                qubits: k,
                max: MAX_PHASE_QUBITS,
            });
        }
        let theta = lambda / (1u64 << (k - 1)) as f64;
        // The images of Z do not change under rotations about Z strings.
        let z: Vec<Pauli> = qubits.iter().map(|&q| self.z[q].clone()).collect();
        for subset in 1u32..1 << k {
            let members = (0..k).filter(|j| subset >> j & 1 == 1);
            let generator = members.fold(Pauli::identity(z[0].x.len()), |p, j| p.product(&z[j], 0));
            let sign = if subset.count_ones() % 2 == 1 {
                1.0
            } else {
                -1.0
            };
            self.turn(generator, sign * theta, qubits, out);
        }
        Ok(())
    }
}
