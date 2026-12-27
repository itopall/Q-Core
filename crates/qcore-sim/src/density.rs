//! Density-matrix backend (M8): exact mixed states, every gate error applied as a
//! channel, no trajectories. Design and measurements:
//! `docs/benchmarks/density-matrix-model.md`.
//!
//! ρ is stored as a 2n-qubit vector with the row index in the high n bits, so
//! `vec[r · 2^n + c] = ρ[r][c]` (ρ in row-major order). Circuit qubit `q` is vector
//! qubit `q` (column) and `q + n` (row). `UρU†` is `U` on the row qubits and `U*` on
//! the column qubits, so the vector runs on the state vector's own kernel queue:
//! fusion, SIMD, cache blocking, qubit remapping and the determinism rules carry over.
//!
//! - One-qubit gates are one 4×4 superoperator pass `U ⊗ U*` on `(q, q+n)`
//!   (diagonal and X-shaped ones a row pass and a column pass, which are cheaper).
//! - Two-qubit gates (and fused two-qubit blocks) are a row pass plus a conjugate
//!   column pass.
//! - A gate error with Kraus operators `K` is the superoperator `Σ K ⊗ K*`: on one
//!   qubit it is folded into the gate's pass, on two qubits it is a 16×16 pass on
//!   `(a, b, a+n, b+n)`. Gate errors draw nothing from the generator.
//! - With fusion on, noisy gates fold (#139, `docs/benchmarks/density-matrix-fold.md`):
//!   a noisy one-qubit gate's superoperator waits on its qubit and multiplies with the
//!   next one there, and a noisy two-qubit gate with a numeric 4×4 matrix becomes one
//!   16×16 pass `S_err · (U ⊗ U*) · (S_a ⊗ S_b)` that takes the waiting superoperators
//!   of its qubits. Anything else on a qubit applies its waiting superoperator first.
//! - Reset is the channel `{|0⟩⟨0|, |0⟩⟨1|}` (no draw), as in Aer.
//! - A measurement draws its outcome from the diagonal and projects ρ onto it.

use crate::blocking::Kernel;
use crate::branch::{self, Point};
use crate::frames::Frames;
use crate::fusion::{mul4, two_qubit_matrix};
use crate::gates::Mat2;
use crate::kernels::{Mat16, Mat4};
use crate::noise::{self, KrausOps, NoiseModel, PauliChannel};
use crate::rng::RandomSource;
use crate::statevector::{self, Fuser, KernelSink, SimOptions, StateVector};
use crate::{Backend, Capabilities, SimError};
use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op, Qubit};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// A density matrix on `n` qubits (see the module documentation for the layout).
#[derive(Clone, Debug)]
pub struct DensityMatrix {
    num_qubits: usize,
    /// ρ as a 2n-qubit vector; its options are the execution options.
    rho: StateVector,
}

impl PartialEq for DensityMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.num_qubits == other.num_qubits && self.rho == other.rho
    }
}

/// Circuit kernels turned into passes on ρ: what the fuser emits into.
struct Passes<'a>(&'a mut DensityMatrix);

impl KernelSink for Passes<'_> {
    fn emit(&mut self, k: Kernel) {
        self.0.emit_circuit_kernel(k);
    }
}

impl DensityMatrix {
    /// Largest register this type will allocate: 4^14 entries, 4 GiB.
    pub const HARD_MAX_QUBITS: usize = 14;

    /// |0…0⟩⟨0…0| with default options.
    pub fn zero(num_qubits: usize) -> Result<Self, SimError> {
        Self::zero_with(num_qubits, SimOptions::default())
    }

    /// |0…0⟩⟨0…0| with explicit execution options (as for [`StateVector`]; they
    /// change speed only, never the result).
    pub fn zero_with(num_qubits: usize, options: SimOptions) -> Result<Self, SimError> {
        if num_qubits > Self::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: Self::HARD_MAX_QUBITS,
            });
        }
        Ok(Self {
            num_qubits,
            rho: StateVector::zero_with(2 * num_qubits, options)?,
        })
    }

    /// The density matrix with the given entries in row-major order, as
    /// [`DensityMatrix::matrix`] returns them, kept bit for bit. Returns
    /// [`SimError::InvalidState`] unless there are 4^n of them, all finite, Hermitian and
    /// of trace 1 within 1e-6. Negative eigenvalues are not looked for.
    pub fn from_matrix_with(matrix: Vec<Complex64>, options: SimOptions) -> Result<Self, SimError> {
        let tolerance = StateVector::NORM_TOLERANCE;
        let rho = StateVector::from_values(matrix, options)?;
        let num_qubits = rho.num_qubits() / 2;
        if rho.num_qubits() % 2 == 1 {
            return Err(SimError::InvalidState);
        }
        let (dim, entries) = (1usize << num_qubits, rho.amplitudes());
        // A value that is not finite fails its comparison.
        let hermitian = (0..dim).all(|r| {
            (0..=r)
                .all(|c| (entries[r * dim + c] - entries[c * dim + r].conj()).norm() <= tolerance)
        });
        let trace: f64 = (0..dim).map(|i| entries[i * (dim + 1)].re).sum();
        if !hermitian || (trace - 1.0).abs() > tolerance {
            return Err(SimError::InvalidState);
        }
        Ok(Self { num_qubits, rho })
    }

    /// ρ after a bound circuit without measurements (resets are channels), noiseless.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, SimError> {
        Self::from_circuit_with(circuit, None, SimOptions::default())
    }

    /// ρ after a bound circuit without measurements, with the gate errors of `noise`
    /// applied as channels (its readout errors do not change ρ).
    pub fn from_circuit_with(
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        options: SimOptions,
    ) -> Result<Self, SimError> {
        if circuit
            .ops()
            .iter()
            .any(|op| matches!(op, Op::Measure { .. }) || op.is_control_flow())
        {
            return Err(SimError::NonUnitaryCircuit);
        }
        let mut dm = Self::zero_with(circuit.num_qubits(), options)?;
        // No measurement occurs, so the generator is never drawn from.
        dm.run_ops(circuit, noise, &mut crate::SeededRng::new(0), &mut [])?;
        Ok(dm)
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Runs a bound circuit on this state, continuing from it, and returns the
    /// classical register. Measurements draw from `rng` and project ρ.
    pub fn run_circuit(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        self.run_circuit_with_noise(circuit, &NoiseModel::new(), rng)
    }

    /// [`DensityMatrix::run_circuit`] with the gate errors of `noise` applied as
    /// channels and its readout errors applied to the returned bits (one draw per
    /// measured bit after the run, as on the state vector).
    pub fn run_circuit_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_with_noise_carrying(
            circuit,
            noise,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`DensityMatrix::run_circuit`] on a classical state carried from earlier runs, as
    /// [`crate::StateVector::run_circuit_carrying`]: the register starts as `clbits` and
    /// the variables as `values`, and both hold the end of the run.
    pub fn run_circuit_carrying(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        self.run_circuit_with_noise_carrying(circuit, &NoiseModel::new(), rng, clbits, values)
    }

    /// [`DensityMatrix::run_circuit_with_noise`] on a carried classical state, as
    /// [`crate::StateVector::run_circuit_with_noise_carrying`]: readout errors touch only
    /// the clbits the circuit measures.
    pub fn run_circuit_with_noise_carrying(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.num_qubits {
            return Err(SimError::CircuitSizeMismatch {
                state: self.num_qubits,
                circuit: circuit.num_qubits(),
            });
        }
        crate::check_classical(circuit, clbits, values)?;
        self.run_ops_carrying(circuit, Some(noise), rng, clbits, values)?;
        noise.misread(clbits, &noise::measured_clbits(circuit), rng);
        Ok(())
    }

    /// Runs every op of `circuit`, writing measurement outcomes into `clbits` (no
    /// readout errors). Gates between errors, measurements and resets run fused.
    pub(crate) fn run_ops(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        let mut values = crate::initial_values(circuit);
        self.run_ops_carrying(circuit, noise, rng, clbits, &mut values)
    }

    /// [`Self::run_ops`] with the variables starting as `values`, which hold their final
    /// values at the end.
    fn run_ops_carrying(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.num_qubits {
            return Err(SimError::CircuitSizeMismatch {
                state: self.num_qubits,
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        let mut cursor = Cursor::new(circuit, noise, self, values.to_vec());
        loop {
            let outcome = match cursor.advance(self, clbits)? {
                Point::End => {
                    values.copy_from_slice(cursor.frames.values());
                    return Ok(());
                }
                Point::Draw { p0, p1 } => branch::draw(rng, p0, p1),
                Point::Fixed(bit) => bit,
            };
            cursor.resolve(self, outcome, clbits);
        }
    }

    /// Applies a unitary op followed by its error chain (if any).
    fn apply_noisy(&mut self, op: &Op, error: Option<KrausOps>) -> Result<(), SimError> {
        let n = self.num_qubits;
        let kernel = Kernel::from_op(op)?;
        match error {
            // A one-qubit gate and its errors become one pass.
            Some(KrausOps::One(chain, q)) if op.qubits() == [q] => {
                let m = noisy_superop1(kernel.as_ref(), &chain);
                self.rho.emit(Kernel::Mat4 {
                    q0: q,
                    q1: q + n,
                    m,
                });
            }
            error => {
                if let Some(k) = kernel {
                    self.emit_circuit_kernel(k);
                }
                if let Some(e) = error {
                    self.apply_error(e);
                }
            }
        }
        Ok(())
    }

    /// A one-qubit superoperator on `q` as one pass on `(q, q+n)`.
    fn apply_superop1(&mut self, q: Qubit, m: Mat4) {
        let n = self.num_qubits;
        self.rho.emit(Kernel::Mat4 {
            q0: q,
            q1: q + n,
            m,
        });
    }

    /// A noisy two-qubit gate as one 16×16 pass on `(q0, q1, q0+n, q1+n)`:
    /// `S_err · (U ⊗ U*) · (S_0 ⊗ S_1)`, with `u` in Qiskit's order on `(q0, q1)` and
    /// `pre` the one-qubit superoperators waiting on `q0` and `q1` (if any). A monomial
    /// `u` (every gate [`two_qubit_matrix`] knows) keeps the error's sparsity.
    fn apply_folded(
        &mut self,
        chain: &[Vec<Mat4>],
        u: &Mat4,
        qs: [Qubit; 2],
        pre: [Option<Mat4>; 2],
    ) {
        let n = self.num_qubits;
        let mut m = mul16(&chain_superop2(chain), &superop2(&[*u]));
        if pre.iter().any(Option::is_some) {
            let id = superop1(&[[[ONE, ZERO], [ZERO, ONE]]]);
            m = mul16(
                &m,
                &kron_superop1(&pre[0].unwrap_or(id), &pre[1].unwrap_or(id)),
            );
        }
        self.rho.emit(Kernel::Mat16 {
            qs: [qs[0], qs[1], qs[0] + n, qs[1] + n],
            m: Box::new(m),
        });
    }

    /// Applies an error chain as one superoperator pass (a Pauli channel on three or
    /// more qubits as [`DensityMatrix::apply_pauli_channel`]).
    fn apply_error(&mut self, error: KrausOps) {
        let n = self.num_qubits;
        match error {
            KrausOps::One(chain, q) => self.rho.emit(Kernel::Mat4 {
                q0: q,
                q1: q + n,
                m: chain_superop1(&chain),
            }),
            KrausOps::Two(chain, q0, q1) => self.rho.emit(Kernel::Mat16 {
                qs: [q0, q1, q0 + n, q1 + n],
                m: Box::new(chain_superop2(&chain)),
            }),
            KrausOps::Pauli(channel, qubits) => self.apply_pauli_channel(&channel, &qubits),
        }
    }

    /// `ρ → Σ_P p_P · P ρ P` for a Pauli channel on `qubits` (any number), without its
    /// 4^k × 4^k superoperator. For `P` with X-part `x` and Z-part `z`,
    /// `(P ρ P)[r][c] = (−1)^{|(r ⊕ c) ∧ z|} · ρ[r ⊕ x][c ⊕ x]` (the phases of `Y` cancel),
    /// so terms with the same `x` share one read of `ρ[r ⊕ x][c ⊕ x]` with a weight
    /// that depends only on the bits of `r ⊕ c` on `qubits`. One sequential pass.
    fn apply_pauli_channel(&mut self, channel: &PauliChannel, qubits: &[Qubit]) {
        let n = self.num_qubits;
        let dim = 1usize << n;
        let k = qubits.len();
        // Groups of terms by X-part, each with its weight for every pattern of r ⊕ c on
        // `qubits` (bit j of the pattern is qubit `qubits[j]`).
        let mut groups: Vec<(usize, Vec<f64>)> = Vec::new();
        for (x, z, p) in channel.masks(qubits) {
            let i = match groups.iter().position(|(gx, _)| *gx == x) {
                Some(i) => i,
                None => {
                    groups.push((x, vec![0.0; 1 << k]));
                    groups.len() - 1
                }
            };
            for (t, w) in groups[i].1.iter_mut().enumerate() {
                let d: usize = (0..k)
                    .filter(|j| t >> j & 1 == 1)
                    .map(|j| 1 << qubits[j])
                    .sum();
                *w += if (d & z).count_ones() % 2 == 1 { -p } else { p };
            }
        }
        let src = self.rho.amplitudes_mut().to_vec();
        let amps = self.rho.amplitudes_mut();
        for (idx, out) in amps.iter_mut().enumerate() {
            let (r, c) = (idx >> n, idx & (dim - 1));
            let d = r ^ c;
            let t: usize = (0..k).map(|j| (d >> qubits[j] & 1) << j).sum();
            let mut acc = ZERO;
            for (x, weights) in &groups {
                acc += src[((r ^ x) << n) | (c ^ x)] * weights[t];
            }
            *out = acc;
        }
    }

    /// A kernel on circuit qubits as passes on ρ: `U` on the rows, `U*` on the
    /// columns (one superoperator pass for a dense one-qubit matrix).
    fn emit_circuit_kernel(&mut self, k: Kernel) {
        let n = self.num_qubits;
        let row = |q: Qubit| q + n;
        let (rows, cols) = match k {
            Kernel::Mat2 { q, m } => {
                let cheap =
                    (m[0][1] == ZERO && m[1][0] == ZERO) || (m[0][0] == ZERO && m[1][1] == ZERO);
                if !cheap {
                    self.rho.emit(Kernel::Mat4 {
                        q0: q,
                        q1: row(q),
                        m: superop1(&[m]),
                    });
                    return;
                }
                (
                    Kernel::Mat2 { q: row(q), m },
                    Kernel::Mat2 {
                        q,
                        m: m.map(|r| r.map(|x| x.conj())),
                    },
                )
            }
            Kernel::Mat4 { q0, q1, m } => (
                Kernel::Mat4 {
                    q0: row(q0),
                    q1: row(q1),
                    m,
                },
                Kernel::Mat4 {
                    q0,
                    q1,
                    m: m.map(|r| r.map(|x| x.conj())),
                },
            ),
            Kernel::Cx { control, target } => (
                Kernel::Cx {
                    control: row(control),
                    target: row(target),
                },
                Kernel::Cx { control, target },
            ),
            Kernel::Swap { a, b } => (
                Kernel::Swap {
                    a: row(a),
                    b: row(b),
                },
                Kernel::Swap { a, b },
            ),
            Kernel::Phase { qubits, lambda } => {
                // e^{iπ} is applied as an exact −1, which is its own conjugate.
                let conj = if lambda == std::f64::consts::PI {
                    lambda
                } else {
                    -lambda
                };
                (
                    Kernel::Phase {
                        qubits: qubits.iter().map(|&q| row(q)).collect(),
                        lambda,
                    },
                    Kernel::Phase {
                        qubits,
                        lambda: conj,
                    },
                )
            }
            // Only this module builds 16×16 kernels, directly on ρ's qubits.
            Kernel::Mat16 { .. } => unreachable!("circuit ops never give a 16×16 kernel"),
        };
        self.rho.emit(rows);
        self.rho.emit(cols);
    }

    /// Projective Z-basis measurement of `q`: one draw from `rng` against the
    /// outcome probabilities on the diagonal, then ρ ← PρP / p.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        let (p0, p1) = self.outcome_probabilities(q);
        let outcome = branch::draw(rng, p0, p1);
        self.project(q, outcome, p0, p1);
        outcome
    }

    /// The probabilities `(p0, p1)` of measuring `q` as 0 and 1, from the diagonal.
    fn outcome_probabilities(&mut self, q: Qubit) -> (f64, f64) {
        let (mut p0, mut p1) = (0.0, 0.0);
        for (i, d) in self.diagonal().into_iter().enumerate() {
            if i >> q & 1 == 0 {
                p0 += d;
            } else {
                p1 += d;
            }
        }
        (p0, p1)
    }

    /// ρ ← PρP / p for `outcome` of `q`, given [`Self::outcome_probabilities`].
    fn project(&mut self, q: Qubit, outcome: bool, p0: f64, p1: f64) {
        let n = self.num_qubits;
        let scale = Complex64::new(1.0 / if outcome { p1 } else { p0 }, 0.0);
        // Basis k = bit(column q) + 2·bit(row q): keep only k = 0 or k = 3.
        let d = if outcome {
            [ZERO, ZERO, ZERO, scale]
        } else {
            [scale, ZERO, ZERO, ZERO]
        };
        let m = std::array::from_fn(|r| std::array::from_fn(|c| if r == c { d[r] } else { ZERO }));
        self.rho.emit(Kernel::Mat4 {
            q0: q,
            q1: q + n,
            m,
        });
        self.rho.flush_run();
    }

    /// Resets `q` to |0⟩ as the channel `{|0⟩⟨0|, |0⟩⟨1|}`; draws nothing.
    pub fn reset(&mut self, q: Qubit) {
        let k0 = [[ONE, ZERO], [ZERO, ZERO]];
        let k1 = [[ZERO, ONE], [ZERO, ZERO]];
        self.rho.emit(Kernel::Mat4 {
            q0: q,
            q1: q + self.num_qubits,
            m: superop1(&[k0, k1]),
        });
        self.rho.flush_run();
    }

    /// `Re ρ[i][i]`, clamped at 0 (rounding can leave tiny negative values).
    fn diagonal(&mut self) -> Vec<f64> {
        let dim = 1usize << self.num_qubits;
        let amps = self.rho.amplitudes_mut();
        (0..dim).map(|i| amps[i * (dim + 1)].re.max(0.0)).collect()
    }

    /// Probability of each basis state: the diagonal of ρ.
    pub fn probabilities(&mut self) -> Vec<f64> {
        self.diagonal()
    }

    /// Probability that measuring `q` gives 1.
    pub fn probability(&mut self, q: Qubit) -> f64 {
        self.diagonal()
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i >> q & 1 == 1)
            .map(|(_, d)| d)
            .sum()
    }

    /// `Tr ρ`; stays 1 up to rounding.
    pub fn trace(&mut self) -> f64 {
        let dim = 1usize << self.num_qubits;
        let amps = self.rho.amplitudes_mut();
        (0..dim).map(|i| amps[i * (dim + 1)].re).sum()
    }

    /// `Tr ρ²` (1 for a pure state).
    pub fn purity(&mut self) -> f64 {
        // ρ is Hermitian, so Tr ρ² = Σ |ρ[r][c]|².
        self.rho.amplitudes_mut().iter().map(|x| x.norm_sqr()).sum()
    }

    /// ρ in row-major order: entry `r · 2^n + c` is `ρ[r][c]`.
    pub fn matrix(&mut self) -> &[Complex64] {
        self.rho.amplitudes_mut()
    }

    /// Exact `Tr(ρ O)` for a Hermitian observable on the same number of qubits.
    ///
    /// With `P|a⟩ = i^{#Y} (−1)^{popcount(a ∧ z)} |a ⊕ x⟩`,
    /// `Tr(ρP) = Σ_a i^{#Y} (−1)^{popcount(a ∧ z)} ρ[a][a ⊕ x]`, summed sequentially.
    pub fn expectation(&mut self, observable: &Observable) -> Result<f64, SimError> {
        if observable.num_qubits() != self.num_qubits {
            return Err(SimError::ObservableSizeMismatch {
                state: self.num_qubits,
                observable: observable.num_qubits(),
            });
        }
        let dim = 1usize << self.num_qubits;
        let amps = self.rho.amplitudes_mut();
        let mut total = 0.0;
        for (coeff, pauli) in observable.terms() {
            // Masks fit in usize: the state has at most HARD_MAX_QUBITS qubits.
            let x = pauli.x_mask() as usize;
            let z = pauli.z_mask() as usize;
            let mut acc = ZERO;
            for a in 0..dim {
                let term = amps[a * dim + (a ^ x)];
                if (a & z).count_ones() % 2 == 1 {
                    acc -= term;
                } else {
                    acc += term;
                }
            }
            total += coeff * (i_pow(pauli.num_y()) * acc).re;
        }
        Ok(total)
    }

    /// Draws `shots` basis-state indices from the diagonal, one `rng` draw per shot,
    /// with the state vector's sampler (sorted draws, one sweep).
    pub fn sample(&mut self, shots: usize, rng: &mut dyn RandomSource) -> Vec<usize> {
        sample_from(&self.diagonal(), shots, rng)
    }
}

/// `i^k` for `k = 0..3`.
fn i_pow(k: u32) -> Complex64 {
    match k % 4 {
        0 => ONE,
        1 => Complex64::new(0.0, 1.0),
        2 => -ONE,
        _ => Complex64::new(0.0, -1.0),
    }
}

/// The 2×2 matrix of a one-qubit kernel.
fn one_qubit_matrix(k: &Kernel) -> Option<Mat2> {
    match *k {
        Kernel::Mat2 { m, .. } => Some(m),
        Kernel::Phase { ref qubits, lambda } if qubits.len() == 1 => {
            let phase = if lambda == std::f64::consts::PI {
                -ONE
            } else {
                Complex64::from_polar(1.0, lambda)
            };
            Some([[ONE, ZERO], [ZERO, phase]])
        }
        _ => None,
    }
}

/// A one-qubit gate (`None`: the identity, as on `delay`) and its error chain as one
/// superoperator: `S_err · (U ⊗ U*)`.
fn noisy_superop1(kernel: Option<&Kernel>, chain: &[Vec<Mat2>]) -> Mat4 {
    let u = kernel
        .and_then(one_qubit_matrix)
        .unwrap_or([[ONE, ZERO], [ZERO, ONE]]);
    mul4(&chain_superop1(chain), &superop1(&[u]))
}

/// The 4×4 matrix of a numeric two-qubit op in Qiskit's order on `op.qubits()`
/// (`x_0 + 2·x_1`, as the Kraus operators), or `None` for other ops.
fn gate_matrix2(op: &Op) -> Option<Mat4> {
    let [q0, q1] = op.qubits()[..] else {
        return None;
    };
    let m = two_qubit_matrix(op, q0.min(q1), q0.max(q1))?;
    if q0 < q1 {
        return Some(m);
    }
    // `two_qubit_matrix` puts the lower qubit first: swap the two index bits.
    let swap = |i: usize| (i & 1) << 1 | i >> 1;
    Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| m[swap(r)][swap(c)])
    }))
}

/// Superoperators `a` on `q0` and `b` on `q1` (each in the basis of [`superop1`]) as
/// one 16×16 matrix in the basis of [`superop2`]: bit 0 of the index is `q0`'s column,
/// bit 1 `q1`'s column, bit 2 `q0`'s row, bit 3 `q1`'s row.
fn kron_superop1(a: &Mat4, b: &Mat4) -> Mat16 {
    let on0 = |i: usize| (i & 1) | (i >> 2 & 1) << 1;
    let on1 = |i: usize| (i >> 1 & 1) | (i >> 3 & 1) << 1;
    std::array::from_fn(|r| std::array::from_fn(|c| a[on0(r)][on0(c)] * b[on1(r)][on1(c)]))
}

/// `Σ K ⊗ K*` on `(q, q+n)`, basis `k = bit(column) + 2·bit(row)`.
fn superop1(kraus: &[Mat2]) -> Mat4 {
    let mut s = [[ZERO; 4]; 4];
    for k in kraus {
        for (i, row) in s.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell += k[i >> 1][j >> 1] * k[i & 1][j & 1].conj();
            }
        }
    }
    s
}

/// The superoperator of channels applied in order: `S_k ⋯ S_1`.
fn chain_superop1(chain: &[Vec<Mat2>]) -> Mat4 {
    let mut s = superop1(&chain[0]);
    for ks in &chain[1..] {
        s = mul4(&superop1(ks), &s);
    }
    s
}

/// `a · b` for 16×16 matrices.
fn mul16(a: &Mat16, b: &Mat16) -> Mat16 {
    let mut out = [[ZERO; 16]; 16];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (0..16).map(|i| a[r][i] * b[i][c]).sum();
        }
    }
    out
}

/// The two-qubit superoperator of channels applied in order: `S_k ⋯ S_1`.
fn chain_superop2(chain: &[Vec<Mat4>]) -> Mat16 {
    let mut s = superop2(&chain[0]);
    for ks in &chain[1..] {
        s = mul16(&superop2(ks), &s);
    }
    s
}

/// `Σ K ⊗ K*` on `(q0, q1, q0+n, q1+n)`, basis `k = kc + 4·kr` with `kc`, `kr` the
/// column and row indices `x0 + 2·x1` (Qiskit's order, as the Kraus operators).
fn superop2(kraus: &[Mat4]) -> Mat16 {
    let mut s = [[ZERO; 16]; 16];
    for k in kraus {
        for (i, row) in s.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell += k[i >> 2][j >> 2] * k[i & 3][j & 3].conj();
            }
        }
    }
    s
}

/// The state vector's sampler on explicit probabilities: draws scaled by the total,
/// sorted, matched in one sweep; states with probability 0 are never drawn.
fn sample_from(probs: &[f64], shots: usize, rng: &mut dyn RandomSource) -> Vec<usize> {
    let total: f64 = probs.iter().sum();
    let mut draws: Vec<(f64, usize)> = (0..shots)
        .map(|shot| (rng.next_f64() * total, shot))
        .collect();
    draws.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let last = probs.iter().rposition(|&p| p > 0.0).unwrap_or(0);
    let mut out = vec![0; shots];
    let (mut state, mut below) = (0usize, 0.0);
    for &(r, shot) in &draws {
        while state < last && below + probs[state] <= r {
            below += probs[state];
            state += 1;
        }
        out[shot] = state;
    }
    out
}

/// The `(qubit, clbit)` pairs of `circuit`'s measurements, in order, if they are all
/// terminal: no op touches a measured qubit afterwards (measuring it again is fine;
/// a delay without errors under `noise` is the identity). Unlike the state vector's
/// rule, resets elsewhere are allowed: here they are channels, not measurements.
fn terminal_measurements(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
) -> Result<Option<Vec<(Qubit, usize)>>, SimError> {
    let mut measured = vec![false; circuit.num_qubits()];
    let mut out = Vec::new();
    for op in circuit.ops() {
        match *op {
            Op::Measure { qubit, clbit } => {
                measured[qubit] = true;
                out.push((qubit, clbit));
            }
            Op::Delay { .. } if noise.map_or(Ok(None), |m| m.kraus_for(op))?.is_none() => {}
            _ if op.is_control_flow() => return Ok(None),
            _ => {
                if op.qubits().iter().any(|&q| measured[q]) {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(out))
}

/// A position in a circuit's ops plus the fused work pending there, stopped at each
/// measurement (resets draw nothing and run inline). [`DensityMatrix::run_ops`] is a
/// cursor run with a draw at every stop, so the outcome tree of
/// [`DensityMatrixBackend::run_shots`] applies the same passes in the same order.
#[derive(Clone)]
struct Cursor<'c> {
    frames: Frames<'c>,
    noise: Option<&'c NoiseModel>,
    fuser: Option<Fuser>,
    /// One-qubit superoperators of noisy gates waiting per qubit (fusion on only).
    waiting: Vec<Option<Mat4>>,
    pending: Option<Pending>,
    /// Readout errors drawn at each measurement (circuits with conditional blocks,
    /// D3 of `docs/dynamic-circuits.md`), and the flip still to draw.
    readout: Option<&'c NoiseModel>,
    flip: Option<(usize, f64)>,
    worked: bool,
}

/// The point a [`Cursor`] stopped at.
#[derive(Clone, Copy)]
enum Pending {
    /// A measurement `(qubit, clbit, p0, p1)`.
    Measure(Qubit, usize, f64, f64),
    /// A readout error: outcome `true` flips the clbit.
    Flip(usize),
}

impl<'c> Cursor<'c> {
    /// A cursor at the start of `circuit` whose variables hold `values`.
    fn new(
        circuit: &'c Circuit,
        noise: Option<&'c NoiseModel>,
        dm: &DensityMatrix,
        values: Vec<u64>,
    ) -> Self {
        let options = dm.rho.options();
        Cursor {
            frames: Frames::with_values(
                circuit.ops(),
                options.max_while_iterations,
                circuit.vars(),
                values,
            ),
            noise,
            readout: noise.filter(|_| circuit.has_conditions()),
            flip: None,
            fuser: options
                .fuse
                .then(|| Fuser::new(dm.num_qubits, options.fuse_two_qubit)),
            waiting: vec![None; dm.num_qubits],
            pending: None,
            worked: false,
        }
    }

    /// Runs ops on `dm` up to the next measurement, or to the end (flushing all pending
    /// work). As on the state vector, an error found part-way first applies the passes
    /// waiting in ρ's blocked run, so `dm` holds every pass emitted before the error,
    /// bitwise as without blocking or remapping; work still pending in the fuser, and
    /// the waiting one-qubit superoperators, are dropped.
    fn advance(
        &mut self,
        dm: &mut DensityMatrix,
        register: &mut [bool],
    ) -> Result<Point, SimError> {
        let point = self.advance_ops(dm, register);
        if point.is_err() {
            dm.rho.flush_run();
        }
        point
    }

    /// [`Self::advance`] without the flush on error.
    fn advance_ops(
        &mut self,
        dm: &mut DensityMatrix,
        register: &mut [bool],
    ) -> Result<Point, SimError> {
        debug_assert!(self.pending.is_none(), "resolve the last point first");
        self.worked = false;
        if let Some((clbit, p)) = self.flip.take() {
            self.pending = Some(Pending::Flip(clbit));
            return Ok(Point::Draw { p0: 1.0 - p, p1: p });
        }
        while let Some(op) = self.frames.next(register)? {
            let op: &Op = &op;
            let error = match self.noise {
                Some(m) => m.kraus_for(op)?,
                None => None,
            };
            if error.is_none() && matches!(op, Op::Delay { .. }) {
                // The identity: no flush, no pass, so the run is bitwise as without it.
                continue;
            }
            let gate = !matches!(op, Op::Measure { .. } | Op::Reset { .. });
            if let (Some(f), true) = (self.fuser.as_mut(), gate) {
                match &error {
                    // A noisy one-qubit gate waits, multiplied into what waits there.
                    Some(KrausOps::One(chain, q)) if op.qubits() == [*q] => {
                        f.flush_qubit(&mut Passes(dm), *q);
                        let s = noisy_superop1(Kernel::from_op(op)?.as_ref(), chain);
                        let w = &mut self.waiting[*q];
                        *w = Some(match w {
                            Some(prev) => mul4(&s, prev),
                            None => s,
                        });
                        self.worked = true;
                        continue;
                    }
                    // A noisy two-qubit gate folds into its error's 16×16 pass.
                    Some(KrausOps::Two(chain, q0, q1)) => {
                        if let Some(u) = gate_matrix2(op) {
                            f.flush_qubit(&mut Passes(dm), *q0);
                            f.flush_qubit(&mut Passes(dm), *q1);
                            let pre = [self.waiting[*q0].take(), self.waiting[*q1].take()];
                            dm.apply_folded(chain, &u, [*q0, *q1], pre);
                            self.worked = true;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            for q in op.qubits() {
                if let Some(w) = self.waiting[q].take() {
                    dm.apply_superop1(q, w);
                }
            }
            let plain = error.is_none() && gate;
            if let Some(f) = self.fuser.as_mut() {
                if plain && f.absorb(&mut Passes(dm), op)? {
                    self.worked = true;
                    continue;
                }
                for q in op.qubits() {
                    f.flush_qubit(&mut Passes(dm), q);
                }
            }
            match *op {
                Op::Measure { qubit, clbit } => {
                    // An error on a measurement acts before it.
                    if let Some(e) = error {
                        self.worked = true;
                        dm.apply_error(e);
                    }
                    let (p0, p1) = dm.outcome_probabilities(qubit);
                    self.pending = Some(Pending::Measure(qubit, clbit, p0, p1));
                    return Ok(Point::Draw { p0, p1 });
                }
                Op::Reset { qubit } => {
                    self.worked = true;
                    dm.reset(qubit);
                    if let Some(e) = error {
                        dm.apply_error(e);
                    }
                }
                _ => {
                    self.worked = true;
                    dm.apply_noisy(op, error)?;
                }
            }
        }
        for q in 0..self.waiting.len() {
            if let Some(w) = self.waiting[q].take() {
                dm.apply_superop1(q, w);
            }
        }
        if let Some(f) = self.fuser.as_mut() {
            f.flush_all(&mut Passes(dm));
        }
        dm.rho.flush_run();
        Ok(Point::End)
    }

    fn resolve(&mut self, dm: &mut DensityMatrix, outcome: bool, clbits: &mut [bool]) {
        match self.pending.take() {
            Some(Pending::Measure(qubit, clbit, p0, p1)) => {
                dm.project(qubit, outcome, p0, p1);
                clbits[clbit] = outcome;
                self.flip = self
                    .readout
                    .and_then(|m| m.flip_probability(qubit, outcome))
                    .map(|p| (clbit, p));
            }
            Some(Pending::Flip(clbit)) => {
                if outcome {
                    clbits[clbit] = !clbits[clbit];
                }
            }
            None => debug_assert!(false, "resolve called without a pending point"),
        }
    }
}

/// A density matrix and its cursor, for the outcome tree.
#[derive(Clone)]
struct Walker<'c> {
    dm: DensityMatrix,
    cursor: Cursor<'c>,
    clbits: Vec<bool>,
}

impl branch::Walker for Walker<'_> {
    fn advance(&mut self) -> Result<Point, SimError> {
        self.cursor.advance(&mut self.dm, &mut self.clbits)
    }

    fn resolve(&mut self, outcome: bool) {
        self.cursor.resolve(&mut self.dm, outcome, &mut self.clbits);
    }

    fn clbits(&self) -> &[bool] {
        &self.clbits
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.dm.rho.amplitudes())
    }

    fn worked(&self) -> bool {
        self.cursor.worked
    }
}

impl Walker<'_> {
    /// True when the walker stands inside a `while` body.
    fn in_while(&self) -> bool {
        self.cursor.frames.in_while()
    }
}

/// The result of [`DensityMatrix::outcome_average`]: a dynamic circuit's exact
/// output, averaged over every outcome of its measurements and readout errors.
#[derive(Clone, Debug)]
pub struct OutcomeAverage {
    /// Each final register value that occurs, with its probability (summing to 1 up
    /// to the dropped branches), ordered by the register as a `Vec<bool>` (clbit 0
    /// first).
    pub registers: Vec<(Vec<bool>, f64)>,
    /// `Σ p ρ` over the outcome paths: the state a shot leaves, averaged.
    pub rho: DensityMatrix,
    /// The number of outcome paths walked.
    pub paths: usize,
    /// The total probability of the paths dropped inside `while` loops, where a branch
    /// of absolute probability at most [`DensityMatrix::NEGLIGIBLE_PATH`] is not
    /// followed (`docs/control-flow.md`, D5): 0 for circuits without `while`.
    pub dropped: f64,
}

impl DensityMatrix {
    /// Default limit on the outcome paths [`DensityMatrix::outcome_average`] walks.
    pub const DEFAULT_MAX_BRANCHES: usize = 1 << 16;

    /// A branch whose probability given its parent is at most this is dropped: such
    /// outcomes are rounding of impossible ones, and following them would divide by
    /// rounding noise and multiply the paths.
    pub const NEGLIGIBLE_BRANCH: f64 = 1e-15;

    /// Inside a `while`, a branch whose absolute probability is at most this is dropped
    /// and counted in [`OutcomeAverage::dropped`]: a repeat-until-success loop has a
    /// path for every number of rounds.
    pub const NEGLIGIBLE_PATH: f64 = 1e-15;

    /// The exact output of a bound `circuit` with measurements, conditional blocks and
    /// `noise` (gate errors as channels, readout errors as branches): the probability of
    /// every final register value and the state averaged over all outcomes
    /// (`docs/dynamic-circuits.md`, D5). Walks the outcome tree depth first, both
    /// branches of every measurement and readout error, with one ρ per level of the
    /// current path; at most [`Self::DEFAULT_MAX_BRANCHES`] paths, else
    /// [`SimError::TooManyBranches`]. Loops are walked as a shot runs them; inside a
    /// `while`, branches at absolute probability ≤ [`Self::NEGLIGIBLE_PATH`] are
    /// dropped and reported in [`OutcomeAverage::dropped`]. Readout errors act on the bit each measurement
    /// writes (as in conditioned circuits), which gives the final registers the same
    /// distribution as the shot backends' end-of-shot draws.
    pub fn outcome_average(
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        options: SimOptions,
    ) -> Result<OutcomeAverage, SimError> {
        Self::outcome_average_with_limit(circuit, noise, options, Self::DEFAULT_MAX_BRANCHES)
    }

    /// [`Self::outcome_average`] with at most `max_branches` outcome paths.
    pub fn outcome_average_with_limit(
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        options: SimOptions,
        max_branches: usize,
    ) -> Result<OutcomeAverage, SimError> {
        use branch::Walker as _;
        statevector::check_bound(circuit)?;
        let n = circuit.num_qubits();
        let dm = Self::zero_with(n, options)?;
        let mut cursor = Cursor::new(circuit, noise, &dm, crate::initial_values(circuit));
        cursor.readout = noise;
        let start = Walker {
            dm,
            cursor,
            clbits: vec![false; circuit.num_clbits()],
        };
        let dim = 1usize << n;
        let mut sum = vec![ZERO; dim * dim];
        let mut registers = std::collections::BTreeMap::<Vec<bool>, f64>::new();
        let mut paths = 0;
        let mut dropped = 0.0;
        let mut stack = vec![(start, 1.0)];
        'paths: while let Some((mut w, mut weight)) = stack.pop() {
            loop {
                match w.advance()? {
                    Point::End => break,
                    Point::Fixed(bit) => w.resolve(bit),
                    Point::Draw { p0, p1 } => {
                        let total = p0 + p1;
                        let (q0, q1) = (p0 / total, p1 / total);
                        let (mut keep0, mut keep1) =
                            (q0 > Self::NEGLIGIBLE_BRANCH, q1 > Self::NEGLIGIBLE_BRANCH);
                        // Inside a `while`, also drop branches negligible in absolute
                        // terms; their probability is reported.
                        let mut lost = false;
                        if w.in_while() {
                            for (keep, q) in [(&mut keep0, q0), (&mut keep1, q1)] {
                                if *keep && weight * q <= Self::NEGLIGIBLE_PATH {
                                    *keep = false;
                                    dropped += weight * q;
                                    lost = true;
                                }
                            }
                        }
                        match (keep0, keep1) {
                            (true, true) => {
                                let mut other = w.clone();
                                other.resolve(true);
                                stack.push((other, weight * q1));
                                w.resolve(false);
                                weight *= q0;
                            }
                            (false, true) => {
                                w.resolve(true);
                                if lost {
                                    weight *= q1;
                                }
                            }
                            (true, false) => {
                                w.resolve(false);
                                if lost {
                                    weight *= q0;
                                }
                            }
                            // Both branches were dropped: the path ends here.
                            (false, false) if lost => continue 'paths,
                            (false, false) => w.resolve(false),
                        }
                    }
                }
            }
            paths += 1;
            if paths > max_branches {
                return Err(SimError::TooManyBranches { max: max_branches });
            }
            for (acc, x) in sum.iter_mut().zip(w.dm.matrix()) {
                *acc += x * weight;
            }
            *registers.entry(w.clbits.clone()).or_insert(0.0) += weight;
        }
        let mut rho = Self::zero_with(n, options)?;
        rho.rho.amplitudes_mut().copy_from_slice(&sum);
        Ok(OutcomeAverage {
            registers: registers.into_iter().collect(),
            rho,
            paths,
            dropped,
        })
    }
}

/// Exact mixed-state backend. Memory is 16 · 4^n bytes: 256 MiB at the default
/// limit of 12 qubits, 4 GiB at the hard limit of 14.
#[derive(Clone, Debug)]
pub struct DensityMatrixBackend {
    max_qubits: usize,
    options: SimOptions,
    noise: Option<NoiseModel>,
}

impl DensityMatrixBackend {
    /// Default qubit limit: 12 qubits, 256 MiB.
    pub const DEFAULT_MAX_QUBITS: usize = 12;

    /// Backend limited to `max_qubits` (capped at [`DensityMatrix::HARD_MAX_QUBITS`]).
    pub fn with_max_qubits(max_qubits: usize) -> Self {
        Self {
            max_qubits: max_qubits.min(DensityMatrix::HARD_MAX_QUBITS),
            options: SimOptions::default(),
            noise: None,
        }
    }

    /// The same backend with different execution options (speed only).
    pub fn with_options(mut self, options: SimOptions) -> Self {
        self.options = options;
        self
    }

    /// The same backend with gate errors (applied as channels) and readout errors
    /// (applied to the sampled bits).
    pub fn with_noise(mut self, noise: NoiseModel) -> Self {
        self.noise = Some(noise);
        self
    }

    fn check(&self, circuit: &Circuit) -> Result<(), SimError> {
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        statevector::check_bound(circuit)
    }

    /// Runs `ops` on `dm`, then applies the readout errors to `clbits`.
    /// Shots of `rest` from copies of `base` through an outcome tree of at most
    /// `budget` bytes: per shot, the same bits as running `rest` on a copy of `base`
    /// (measurement draws in op order, then readout errors).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_tree(
        &self,
        base: &DensityMatrix,
        rest: &Circuit,
        full: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
        budget: usize,
    ) -> Result<(), SimError> {
        statevector::check_bound(rest)?;
        let measured = noise::measured_clbits(full);
        let fresh = || {
            Ok(Walker {
                dm: base.clone(),
                cursor: Cursor::new(rest, self.noise.as_ref(), base, crate::initial_values(rest)),
                clbits: vec![false; full.num_clbits()],
            })
        };
        let mut finish = |clbits: &mut [bool], rng: &mut dyn RandomSource| {
            if let Some(noise) = &self.noise {
                noise.misread(clbits, &measured, rng);
            }
        };
        branch::run_tree(&fresh, shots, budget, rng, &mut finish, record)
    }

    /// The old per-shot path for tests: `circuit`'s ops before the first measurement
    /// (or conditional block)
    /// run once into a base state, and `(base, rest)` is returned; with
    /// [`Self::per_shot`] each shot continues from a copy.
    #[cfg(test)]
    pub(crate) fn split(&self, circuit: &Circuit) -> Result<(DensityMatrix, Circuit), SimError> {
        let first = circuit
            .ops()
            .iter()
            .position(|op| matches!(op, Op::Measure { .. }) || op.is_control_flow())
            .unwrap_or(circuit.ops().len());
        let mut base = DensityMatrix::zero_with(circuit.num_qubits(), self.options)?;
        let prefix = {
            let mut p = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
            for op in &circuit.ops()[..first] {
                p.push(op.clone()).unwrap();
            }
            p
        };
        base.run_ops(
            &prefix,
            self.noise.as_ref(),
            &mut crate::SeededRng::new(0),
            &mut [],
        )?;
        Ok((base, ops_from(circuit, first)))
    }

    /// One shot of the old per-shot path from [`Self::split`].
    #[cfg(test)]
    pub(crate) fn per_shot(
        &self,
        base: &DensityMatrix,
        rest: &Circuit,
        full: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        self.finish_shot(&mut base.clone(), rest, full, rng)
    }

    fn finish_shot(
        &self,
        dm: &mut DensityMatrix,
        rest: &Circuit,
        full: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; full.num_clbits()];
        dm.run_ops(rest, self.noise.as_ref(), rng, &mut clbits)?;
        if let Some(noise) = &self.noise {
            noise.misread(&mut clbits, &noise::measured_clbits(full), rng);
        }
        Ok(clbits)
    }
}

impl Default for DensityMatrixBackend {
    fn default() -> Self {
        Self::with_max_qubits(Self::DEFAULT_MAX_QUBITS)
    }
}

/// `circuit`'s ops from `start` on, as a circuit of the same size.
fn ops_from(circuit: &Circuit, start: usize) -> Circuit {
    let mut out = circuit.empty_like();
    for op in &circuit.ops()[start..] {
        out.push(op.clone())
            .expect("ops of a valid circuit are valid on registers of the same size");
    }
    out
}

impl Backend for DensityMatrixBackend {
    fn name(&self) -> &str {
        "density_matrix"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_qubits: self.max_qubits,
            mid_circuit_measurement: true,
            noise: true,
        }
    }

    fn run_shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        self.check(circuit)?;
        let mut dm = DensityMatrix::zero_with(circuit.num_qubits(), self.options)?;
        self.finish_shot(&mut dm, circuit, circuit, rng)
    }

    /// With terminal measurements, ρ is computed once (with the errors on the
    /// measurements, unless a qubit with such an error is measured twice) and its
    /// diagonal sampled (one draw per shot, then each shot's readout errors). Otherwise the ops before the
    /// first measurement (or conditional block) run once, and each shot continues from a copy, drawing its
    /// measurement outcomes in op order, then its readout errors.
    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        if shots == 0 {
            return Ok(());
        }
        self.check(circuit)?;
        let first_measure = circuit
            .ops()
            .iter()
            .position(|op| matches!(op, Op::Measure { .. }) || op.is_control_flow())
            .unwrap_or(circuit.ops().len());
        let mut prefix = Circuit::new(circuit.num_qubits(), circuit.num_clbits());
        for op in &circuit.ops()[..first_measure] {
            prefix
                .push(op.clone())
                .expect("ops of a valid circuit are valid on registers of the same size");
        }
        let mut base = DensityMatrix::zero_with(circuit.num_qubits(), self.options)?;
        base.run_ops(&prefix, self.noise.as_ref(), rng, &mut [])?;
        let rest = ops_from(circuit, first_measure);
        // Errors on measurements act before them; a qubit measured twice then needs the
        // per-shot path, since its first outcome is recorded before the second error.
        let measure_errors: Vec<Option<KrausOps>> = rest
            .ops()
            .iter()
            .filter(|op| matches!(op, Op::Measure { .. }))
            .map(|op| match &self.noise {
                Some(m) => m.kraus_for(op),
                None => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        let terminal = terminal_measurements(&rest, self.noise.as_ref())?.filter(|ms| {
            measure_errors.iter().all(Option::is_none)
                || ms
                    .iter()
                    .enumerate()
                    .all(|(i, (q, _))| ms[..i].iter().all(|(r, _)| r != q))
        });
        let Some(measurements) = terminal else {
            return self.run_tree(
                &base,
                &rest,
                circuit,
                shots,
                rng,
                record,
                branch::TREE_BUDGET_BYTES,
            );
        };
        // Terminal: only measurements (and ops on unmeasured qubits) follow; run the
        // latter, then sample.
        let mut unitary = Circuit::new(circuit.num_qubits(), 0);
        for op in rest.ops() {
            if !matches!(op, Op::Measure { .. }) {
                unitary
                    .push(op.clone())
                    .expect("ops of a valid circuit are valid on a register of the same size");
            }
        }
        base.run_ops(&unitary, self.noise.as_ref(), rng, &mut [])?;
        for error in measure_errors.into_iter().flatten() {
            base.apply_error(error);
        }
        let measured = noise::measured_clbits(circuit);
        let mut clbits = vec![false; circuit.num_clbits()];
        for state in base.sample(shots, rng) {
            for &(qubit, clbit) in &measurements {
                clbits[clbit] = state >> qubit & 1 == 1;
            }
            if let Some(noise) = &self.noise {
                noise.misread(&mut clbits, &measured, rng);
            }
            record(&clbits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::{KrausChannel, PauliChannel};
    use crate::SeededRng;

    #[test]
    fn errors_on_measurements_act_before_the_terminal_sample() {
        // x|0⟩ = |1⟩, then damping γ = 0.3 and a flip with p = 0.1 before the
        // measurement (in that order): P(1) = 0.7·0.9 + 0.3·0.1 = 0.66 exactly.
        let model = NoiseModel::new()
            .with_gate_error(
                KrausChannel::amplitude_damping(0.3).unwrap(),
                &["measure"],
                None,
            )
            .unwrap()
            .with_gate_error(PauliChannel::bit_flip(0.1).unwrap(), &["measure"], None)
            .unwrap();
        let measure = Op::Measure { qubit: 0, clbit: 0 };
        let mut dm = DensityMatrix::zero(1).unwrap();
        dm.run_ops(
            &{
                let mut c = Circuit::new(1, 0);
                c.x(0).unwrap();
                c
            },
            Some(&model),
            &mut SeededRng::new(0),
            &mut [],
        )
        .unwrap();
        dm.apply_error(model.kraus_for(&measure).unwrap().unwrap());
        assert!((dm.probabilities()[1] - 0.66).abs() < 1e-15);
        // The backend's terminal path samples that distribution.
        let mut c = Circuit::new(1, 1);
        c.x(0).unwrap().measure(0, 0).unwrap();
        let backend = DensityMatrixBackend::default().with_noise(model);
        let (mut ones, shots) = (0usize, 40_000);
        backend
            .run_shots(&c, shots, &mut SeededRng::new(4), &mut |bits| {
                ones += usize::from(bits[0])
            })
            .unwrap();
        let f = ones as f64 / shots as f64;
        let five_sigma = 5.0 * (0.66f64 * 0.34 / shots as f64).sqrt();
        assert!((f - 0.66).abs() < five_sigma, "P(1) sampled {f}");
    }
}
