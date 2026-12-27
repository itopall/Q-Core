//! Dense state-vector simulation.

use crate::blocking::{self, Kernel};
use crate::branch::{self, Point};
use crate::frames::Frames;
use crate::fusion::{expand, mul4, two_qubit_matrix};
use crate::gates::{self, Mat2};
use crate::kernels::{self, Mat4};
use crate::noise::NoiseModel;
use crate::rng::{RandomSource, SeededRng};
use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op, Qubit};

/// Execution settings for the state-vector simulator. Results are the same for any
/// thread count; fusion changes them only by floating-point rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimOptions {
    /// Merge consecutive single-qubit gates on the same qubit into one matrix.
    pub fuse: bool,
    /// With `fuse`, also merge two-qubit gates and the gates around them on the same
    /// pair of qubits into one 4×4 matrix (one pass over the state instead of several).
    pub fuse_two_qubit: bool,
    /// Use `rayon` kernels for registers of at least this many qubits.
    pub parallel_min_qubits: usize,
    /// Use the AVX2 build of the arithmetic loops when the CPU has it. Results are
    /// bit-identical either way (no FMA); this only changes speed.
    pub simd: bool,
    /// Cache blocking: runs of kernels that only touch qubits below this number are
    /// applied chunk by chunk (2^`block_qubits` amplitudes per chunk) on registers
    /// with more qubits than that; parallel runs shrink the chunk to keep at least 32
    /// chunks. 0 turns it off. Results are bit-identical for every value.
    pub block_qubits: usize,
    /// Qubit remapping for registers of at least this many qubits (`usize::MAX` turns it
    /// off): with cache blocking on the parallel path, swap passes move qubits at or
    /// above the chunk size into it when a stretch of kernels needs them and that saves
    /// passes. The original qubit order is restored before every measurement, reset and
    /// the end of the circuit. Single-threaded runs never remap: they are compute-bound,
    /// so the extra swap passes cost more than they save (measured: +24 % at 22 qubits).
    /// Results are bit-identical for every value.
    pub remap_min_qubits: usize,
    /// The most iterations one entry of an `Op::While` may run in a shot; one more
    /// fails the run with `SimError::LoopLimit` (`docs/control-flow.md`, decision 2).
    pub max_while_iterations: u64,
}

impl SimOptions {
    /// No fusion, single-threaded, scalar: the most literal execution of the gate list.
    pub const PLAIN: SimOptions = SimOptions {
        fuse: false,
        fuse_two_qubit: false,
        parallel_min_qubits: usize::MAX,
        simd: false,
        block_qubits: 0,
        remap_min_qubits: usize::MAX,
        max_while_iterations: DEFAULT_MAX_WHILE_ITERATIONS,
    };
}

impl Default for SimOptions {
    /// All fusion on, SIMD on; parallel from 16 qubits; cache blocking with 2^16-amplitude
    /// (1 MiB) chunks; qubit remapping from 22 qubits. Measured on a 20-thread laptop CPU
    /// (2 MiB L2 per core, 24 MiB L3): threads win from 16 qubits, 2^15–2^16 chunks were
    /// fastest at 20–24 qubits, and remapping (batched permutations) saves 32–52 % once
    /// the state outgrows L3 (64 MiB at 22 qubits), costs 23–68 % on states that fit
    /// (18–20 qubits) and 4–5 % at 21 qubits (`docs/benchmarks/batched-permutation.md`).
    fn default() -> Self {
        SimOptions {
            fuse: true,
            fuse_two_qubit: true,
            parallel_min_qubits: 16,
            simd: true,
            block_qubits: 16,
            remap_min_qubits: 22,
            max_while_iterations: DEFAULT_MAX_WHILE_ITERATIONS,
        }
    }
}

/// The default [`SimOptions::max_while_iterations`]: 2^20.
/// Backends that take no `SimOptions` (MPS, stabilizer) use it as their limit.
pub const DEFAULT_MAX_WHILE_ITERATIONS: u64 = 1 << 20;

/// Parallel cache blocking keeps at least 2^5 = 32 chunks (see `StateVector::chunk_qubits`).
const MIN_PARALLEL_CHUNK_BITS: usize = 5;

/// `p` followed by `m` (either may be absent).
fn compose(m: Mat2, p: Option<Mat2>) -> Mat2 {
    match p {
        Some(p) => mat_mul(&m, &p),
        None => m,
    }
}

/// A pending block on qubits `low < high`: `post · first · pre`, plus any further
/// two-qubit gates on the same pair. `m` always holds the full product.
#[derive(Clone)]
struct Block {
    low: Qubit,
    high: Qubit,
    m: Mat4,
    /// Single-qubit matrices that were pending on (low, high) when the block opened.
    pre: [Option<Mat2>; 2],
    /// The two-qubit gate that opened the block.
    first: Op,
    /// Single-qubit gates absorbed afterwards, on (low, high).
    post: [Option<Mat2>; 2],
    two_qubit_gates: usize,
}

/// Pending fused work: single-qubit matrices and two-qubit blocks on disjoint qubits.
///
/// Cost rule: the dense 4×4 kernel runs only for blocks holding at least two
/// two-qubit gates. A block with one is replayed (pre, native kernel) and its `post`
/// matrices go back to the single-qubit queue, so a cheap gate such as `cp` (which
/// touches a quarter of the state) is never replaced by a dense pass.
#[derive(Clone)]
pub(crate) struct Fuser {
    two_qubit: bool,
    single: Vec<Option<Mat2>>,
    blocks: Vec<Option<Block>>,
    owner: Vec<Option<usize>>,
}

/// Where fused work goes: the state vector itself, or a density matrix that turns
/// each kernel into its row and column passes.
pub(crate) trait KernelSink {
    fn emit(&mut self, k: Kernel);
}

impl KernelSink for StateVector {
    fn emit(&mut self, k: Kernel) {
        StateVector::emit(self, k);
    }
}

impl Fuser {
    pub(crate) fn new(num_qubits: usize, two_qubit: bool) -> Self {
        Fuser {
            two_qubit,
            single: vec![None; num_qubits],
            blocks: Vec::new(),
            owner: vec![None; num_qubits],
        }
    }

    fn block_mut(&mut self, id: usize) -> &mut Block {
        self.blocks[id]
            .as_mut()
            .expect("owner points at a live block")
    }

    /// Absorbs `op` if it can be fused; returns `false` when the caller must run it.
    pub(crate) fn absorb(&mut self, sv: &mut impl KernelSink, op: &Op) -> Result<bool, SimError> {
        if let Op::Gate { gate, target } = *op {
            let g = gates::matrix(gate)?;
            match self.owner[target] {
                Some(id) => {
                    let block = self.block_mut(id);
                    let on_high = target == block.high;
                    block.m = mul4(&expand(&g, on_high), &block.m);
                    let slot = &mut block.post[usize::from(on_high)];
                    *slot = Some(compose(g, *slot));
                }
                None => self.single[target] = Some(compose(g, self.single[target])),
            }
            return Ok(true);
        }
        if !self.two_qubit {
            return Ok(false);
        }
        let qubits = op.qubits();
        let [a, b] = qubits[..] else {
            return Ok(false);
        };
        let (low, high) = (a.min(b), a.max(b));
        let Some(u) = two_qubit_matrix(op, low, high) else {
            return Ok(false);
        };
        if let (Some(x), Some(y)) = (self.owner[low], self.owner[high]) {
            if x == y {
                let block = self.block_mut(x);
                block.m = mul4(&u, &block.m);
                block.two_qubit_gates += 1;
                return Ok(true);
            }
        }
        self.flush_block_of(sv, low);
        self.flush_block_of(sv, high);
        let pre = [self.single[low].take(), self.single[high].take()];
        let mut m = u;
        for (p, on_high) in pre.iter().zip([false, true]) {
            if let Some(p) = p {
                m = mul4(&m, &expand(p, on_high));
            }
        }
        self.blocks.push(Some(Block {
            low,
            high,
            m,
            pre,
            first: op.clone(),
            post: [None, None],
            two_qubit_gates: 1,
        }));
        let id = self.blocks.len() - 1;
        self.owner[low] = Some(id);
        self.owner[high] = Some(id);
        Ok(true)
    }

    /// Applies the block holding `q`, if any. A single-gate block leaves its `post`
    /// matrices queued as pending single-qubit work.
    fn flush_block_of(&mut self, sv: &mut impl KernelSink, q: Qubit) {
        let Some(id) = self.owner[q] else {
            return;
        };
        let block = self.blocks[id]
            .take()
            .expect("owner points at a live block");
        self.owner[block.low] = None;
        self.owner[block.high] = None;
        if block.two_qubit_gates >= 2 {
            sv.emit(Kernel::Mat4 {
                q0: block.low,
                q1: block.high,
                m: block.m,
            });
            return;
        }
        for (p, q) in block.pre.iter().zip([block.low, block.high]) {
            if let Some(p) = p {
                sv.emit(Kernel::Mat2 { q, m: *p });
            }
        }
        let first = Kernel::from_op(&block.first)
            .ok()
            .flatten()
            .expect("a block opens with a numeric two-qubit gate");
        sv.emit(first);
        self.single[block.low] = block.post[0];
        self.single[block.high] = block.post[1];
    }

    /// Applies everything pending on `q`.
    pub(crate) fn flush_qubit(&mut self, sv: &mut impl KernelSink, q: Qubit) {
        self.flush_block_of(sv, q);
        if let Some(m) = self.single[q].take() {
            sv.emit(Kernel::Mat2 { q, m });
        }
    }

    pub(crate) fn flush_all(&mut self, sv: &mut impl KernelSink) {
        for q in 0..self.owner.len() {
            self.flush_qubit(sv, q);
        }
    }
}

/// `a · b` (apply `b` first, then `a`).
fn mat_mul(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut out = [[Complex64::new(0.0, 0.0); 2]; 2];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = a[r][0] * b[0][c] + a[r][1] * b[1][c];
        }
    }
    out
}

/// `i^k` for `k = 0..3`.
fn i_pow(k: u32) -> Complex64 {
    match k % 4 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    }
}

/// Errors unless every angle of `circuit` is a number.
pub(crate) fn check_bound(circuit: &Circuit) -> Result<(), SimError> {
    match circuit.num_params() {
        0 => Ok(()),
        count => Err(SimError::UnboundParameters { count }),
    }
}

/// Amplitudes of an n-qubit pure state; qubit `q` is bit `q` of the index.
///
/// Equality compares the state only, not the execution options.
#[derive(Clone, Debug)]
pub struct StateVector {
    num_qubits: usize,
    amps: Vec<Complex64>,
    options: SimOptions,
    /// Queued kernels: those on qubits below the chunk size (cache blocking), or, with
    /// remapping, every kernel since the last measurement or reset.
    run: Vec<Kernel>,
}

impl PartialEq for StateVector {
    fn eq(&self, other: &Self) -> bool {
        self.num_qubits == other.num_qubits && self.amps == other.amps
    }
}

impl StateVector {
    /// Largest register this type will allocate (2^30 amplitudes ≈ 16 GiB).
    pub const HARD_MAX_QUBITS: usize = 30;

    /// The all-zero state |0…0⟩ with default options.
    pub fn zero(num_qubits: usize) -> Result<Self, SimError> {
        Self::zero_with(num_qubits, SimOptions::default())
    }

    /// The all-zero state |0…0⟩.
    pub fn zero_with(num_qubits: usize, options: SimOptions) -> Result<Self, SimError> {
        if num_qubits > Self::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: Self::HARD_MAX_QUBITS,
            });
        }
        let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << num_qubits];
        amps[0] = Complex64::new(1.0, 0.0);
        Ok(Self {
            num_qubits,
            amps,
            options,
            run: Vec::new(),
        })
    }

    /// How far a state given as values may be from norm (or trace) 1. Rounding moves a
    /// state that a long session keeps, so this is far wider than one gate's error.
    pub(crate) const NORM_TOLERANCE: f64 = 1e-6;

    /// The state with the given amplitudes, kept bit for bit. Returns
    /// [`SimError::InvalidState`] unless there are 2^n of them, all finite, with
    /// `Σ|amplitude|²` within 1e-6 of 1.
    pub fn from_amplitudes_with(
        amplitudes: Vec<Complex64>,
        options: SimOptions,
    ) -> Result<Self, SimError> {
        let sv = Self::from_values(amplitudes, options)?;
        // Not finite if any amplitude is not, and then the comparison is false.
        if (sv.norm_sqr() - 1.0).abs() <= Self::NORM_TOLERANCE {
            Ok(sv)
        } else {
            Err(SimError::InvalidState)
        }
    }

    /// A register over `amps` with the size checked but not the norm.
    pub(crate) fn from_values(amps: Vec<Complex64>, options: SimOptions) -> Result<Self, SimError> {
        if !amps.len().is_power_of_two() {
            return Err(SimError::InvalidState);
        }
        let num_qubits = amps.len().trailing_zeros() as usize;
        if num_qubits > Self::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: Self::HARD_MAX_QUBITS,
            });
        }
        Ok(Self {
            num_qubits,
            amps,
            options,
            run: Vec::new(),
        })
    }

    /// Final state of a bound circuit that holds only unitary operations.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, SimError> {
        Self::from_circuit_with(circuit, SimOptions::default())
    }

    /// [`StateVector::from_circuit`] with explicit execution options.
    pub fn from_circuit_with(circuit: &Circuit, options: SimOptions) -> Result<Self, SimError> {
        if circuit.has_non_unitary() {
            return Err(SimError::NonUnitaryCircuit);
        }
        let mut sv = Self::zero_with(circuit.num_qubits(), options)?;
        // No measurement or reset can occur, so the generator is never drawn from.
        sv.run_ops(
            circuit,
            &mut SeededRng::new(0),
            &mut [],
            &mut crate::initial_values(circuit),
            None,
        )?;
        Ok(sv)
    }

    pub(crate) fn exec(&self) -> kernels::Exec {
        kernels::Exec::new(
            self.num_qubits >= self.options.parallel_min_qubits,
            self.options.simd,
        )
    }

    /// Exact `⟨ψ|O|ψ⟩` for a Hermitian observable on the same number of qubits.
    ///
    /// Uses `P|i⟩ = i^{#Y} (−1)^{popcount(i ∧ z)} |i ⊕ x⟩` for each Pauli term.
    pub fn expectation(&self, observable: &Observable) -> Result<f64, SimError> {
        if observable.num_qubits() != self.num_qubits {
            return Err(SimError::ObservableSizeMismatch {
                state: self.num_qubits,
                observable: observable.num_qubits(),
            });
        }
        let mut total = 0.0;
        for (coeff, pauli) in observable.terms() {
            // Masks fit in usize: the state has at most HARD_MAX_QUBITS qubits.
            let x = pauli.x_mask() as usize;
            let z = pauli.z_mask() as usize;
            let mut acc = Complex64::new(0.0, 0.0);
            for (i, a) in self.amps.iter().enumerate() {
                let term = self.amps[i ^ x].conj() * a;
                if (i & z).count_ones() % 2 == 1 {
                    acc -= term;
                } else {
                    acc += term;
                }
            }
            total += coeff * (i_pow(pauli.num_y()) * acc).re;
        }
        Ok(total)
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amps
    }

    /// The execution options.
    pub(crate) fn options(&self) -> SimOptions {
        self.options
    }

    /// The amplitudes for in-place work, after applying every queued kernel.
    pub(crate) fn amplitudes_mut(&mut self) -> &mut [Complex64] {
        self.flush_run();
        &mut self.amps
    }

    /// Probability of each basis state.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amps.iter().map(|a| a.norm_sqr()).collect()
    }

    /// Sum of |amplitude|²; stays 1 up to rounding.
    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    pub fn apply_1q(&mut self, m: &Mat2, q: Qubit) {
        let e = self.exec();
        kernels::apply_1q(&mut self.amps, m, q, e);
    }

    /// Applies the 4×4 matrix `m` (index `bit(q0) + 2·bit(q1)`, need not be unitary) to
    /// qubits `q0`, `q1`, element-wise like every other kernel.
    pub(crate) fn apply_2q_matrix(&mut self, m: &crate::gates::Mat4, q0: Qubit, q1: Qubit) {
        let e = self.exec();
        kernels::apply_2q(&mut self.amps, m, q0, q1, e);
    }

    pub fn apply_cx(&mut self, control: Qubit, target: Qubit) {
        let e = self.exec();
        kernels::apply_cx(&mut self.amps, control, target, e);
    }

    pub fn apply_cz(&mut self, a: Qubit, b: Qubit) {
        self.apply_mcp(&[a, b], std::f64::consts::PI);
    }

    pub fn apply_swap(&mut self, a: Qubit, b: Qubit) {
        let e = self.exec();
        kernels::apply_swap(&mut self.amps, a, b, e);
    }

    /// Multiplies every amplitude whose `qubits` are all 1 by `e^{iλ}` (exactly −1 for λ = π).
    pub fn apply_mcp(&mut self, qubits: &[Qubit], lambda: f64) {
        let e = self.exec();
        Kernel::Phase {
            qubits: qubits.to_vec(),
            lambda,
        }
        .apply(&mut self.amps, e);
    }

    /// Pauli X on `q`.
    pub fn apply_x(&mut self, q: Qubit) {
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        self.apply_1q(&[[zero, one], [one, zero]], q);
    }

    /// Sends a kernel to the state. With remapping every kernel is queued until the
    /// next flush, which plans the swaps over the whole sequence. Otherwise it joins the
    /// current cache-blocking run when it only touches qubits below the chunk size, or
    /// is applied at once (after the queued run, which keeps the original order).
    pub(crate) fn emit(&mut self, k: Kernel) {
        let c = self.chunk_qubits();
        if self.remapping() || (c > 0 && self.num_qubits > c && k.max_qubit() < c) {
            self.run.push(k);
            return;
        }
        self.flush_run();
        let e = self.exec();
        k.apply(&mut self.amps, e);
    }

    /// Chunk size for cache blocking (0 = off). Parallel runs keep at least
    /// 2^[`MIN_PARALLEL_CHUNK_BITS`] chunks: with fewer, threads sit idle — measured on a
    /// 20-thread CPU, 4 chunks at n = 18 made blocking slower than no blocking.
    /// The chunk size never changes results, only speed.
    fn chunk_qubits(&self) -> usize {
        let c = self.options.block_qubits;
        if c > 0 && self.exec().parallel {
            c.min(self.num_qubits.saturating_sub(MIN_PARALLEL_CHUNK_BITS))
        } else {
            c
        }
    }

    /// True when kernels go through qubit remapping: a register of at least
    /// `remap_min_qubits` and larger than one chunk, parallel kernels, blocking on.
    fn remapping(&self) -> bool {
        let c = self.chunk_qubits();
        self.num_qubits >= self.options.remap_min_qubits
            && self.exec().parallel
            && c > 0
            && self.num_qubits > c
    }

    /// Applies the queued kernels: chunk by chunk, with remapping when it is on.
    pub(crate) fn flush_run(&mut self) {
        if self.run.is_empty() {
            return;
        }
        let e = self.exec();
        let c = self.chunk_qubits();
        if self.remapping() {
            blocking::apply_remapped(&mut self.amps, &self.run, c, e);
        } else {
            blocking::apply_run(&mut self.amps, &self.run, c, e);
        }
        self.run.clear();
    }

    /// Projective Z-basis measurement of `q`; collapses the state and returns the outcome.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        let (p0, p1) = self.outcome_probabilities(q);
        let outcome = branch::draw(rng, p0, p1);
        self.project(q, outcome, p0, p1);
        outcome
    }

    /// The probabilities `(p0, p1)` of measuring `q` as 0 and 1, summed in index order.
    fn outcome_probabilities(&self, q: Qubit) -> (f64, f64) {
        let bit = 1usize << q;
        let (mut p0, mut p1) = (0.0, 0.0);
        for (i, a) in self.amps.iter().enumerate() {
            if i & bit == 0 {
                p0 += a.norm_sqr();
            } else {
                p1 += a.norm_sqr();
            }
        }
        (p0, p1)
    }

    /// Collapses `q` to `outcome`, given the probabilities from
    /// [`Self::outcome_probabilities`].
    fn project(&mut self, q: Qubit, outcome: bool, p0: f64, p1: f64) {
        let bit = 1usize << q;
        let scale = 1.0 / if outcome { p1 } else { p0 }.sqrt();
        for (i, a) in self.amps.iter_mut().enumerate() {
            if (i & bit != 0) == outcome {
                *a *= scale;
            } else {
                *a = Complex64::new(0.0, 0.0);
            }
        }
    }

    /// Draws `shots` basis-state indices from the probabilities |amplitude|², one `rng`
    /// draw per shot, returned in shot order.
    ///
    /// The draws are sorted and matched against the running sum of probabilities in one
    /// sequential sweep, so no 2^n-sized table is allocated. As in [`StateVector::measure`],
    /// each draw is scaled by the total probability, so rounding drift in the norm cannot
    /// push it past the last state; states with probability 0 are never drawn.
    pub fn sample(&self, shots: usize, rng: &mut dyn RandomSource) -> Vec<usize> {
        let total = self.norm_sqr();
        let mut draws: Vec<(f64, usize)> = (0..shots)
            .map(|shot| (rng.next_f64() * total, shot))
            .collect();
        draws.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // The last state that can be drawn: the last with nonzero probability.
        let last = self
            .amps
            .iter()
            .rposition(|a| a.norm_sqr() > 0.0)
            .unwrap_or(0);
        let mut out = vec![0; shots];
        let (mut state, mut below) = (0usize, 0.0);
        for &(r, shot) in &draws {
            // State `state` covers [below, below + p); skip states that end at or before r.
            while state < last && below + self.amps[state].norm_sqr() <= r {
                below += self.amps[state].norm_sqr();
                state += 1;
            }
            out[shot] = state;
        }
        out
    }

    /// Resets `q` to |0⟩ (measure, then flip on outcome 1).
    pub fn reset(&mut self, q: Qubit, rng: &mut dyn RandomSource) {
        if self.measure(q, rng) {
            self.apply_x(q);
        }
    }

    /// Runs every op of a bound `circuit` on the same number of qubits, continuing from
    /// the current state, and returns the circuit's classical register. Measurements
    /// and resets draw from `rng`; fusion, blocking and remapping apply as in
    /// [`StateVector::from_circuit_with`].
    pub fn run_circuit(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_carrying(
            circuit,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`StateVector::run_circuit`] on a classical state carried from earlier runs: the
    /// register starts as `clbits` (one bit per clbit of `circuit`) and the variables as
    /// `values` (one per declaration, each fitting its type), and both hold the
    /// register and the values at the end of the run (`docs/session-state.md`, D4).
    /// With a zero register and the declared initial values this is `run_circuit`, with
    /// the same kernels and draws. A register or values that do not fit the circuit
    /// fail with [`SimError::ClassicalStateMismatch`] or [`SimError::ValueOutOfRange`]
    /// before anything runs; after another error `clbits` may hold partial results and
    /// `values` is unchanged.
    pub fn run_circuit_carrying(
        &mut self,
        circuit: &Circuit,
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
        self.run_ops(circuit, rng, clbits, values, None)
    }

    /// [`StateVector::run_circuit`] with the gate and readout errors of `noise`, sampled
    /// from `rng` exactly as one shot of a noisy [`crate::StateVectorBackend`] samples
    /// them (see [`crate::noise`]): this state becomes one quantum trajectory. Readout
    /// errors change the returned bits, never the state. An empty model runs the circuit
    /// like `run_circuit`, with the same draws.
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

    /// [`StateVector::run_circuit_with_noise`] on a carried classical state, as
    /// [`StateVector::run_circuit_carrying`]. Readout errors follow the circuit's own
    /// rule and touch only the clbits it measures; a carried clbit it does not measure
    /// keeps its value.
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
        check_bound(circuit)?;
        crate::check_classical(circuit, clbits, values)?;
        noise.run(self, circuit, rng, clbits, values)
    }

    /// Runs every op of a bound `circuit` on this state, writing measurements into `clbits`.
    /// With `readout`, each measurement's readout error is drawn right after its outcome
    /// (circuits with conditional blocks, see [`Cursor::new`]).
    ///
    /// With fusion on, single-qubit gates (and, with `fuse_two_qubit`, two-qubit blocks)
    /// wait until another op touches their qubits or the circuit ends. Pending work on
    /// disjoint qubits commutes, so the order of flushing does not matter.
    pub(crate) fn run_ops(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
        readout: Option<&NoiseModel>,
    ) -> Result<(), SimError> {
        check_bound(circuit)?;
        let mut cursor = Cursor::with_values(circuit, self, readout, values.to_vec());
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
}

/// A measurement or reset whose probabilities are known and outcome is not.
#[derive(Clone, Copy)]
enum Pending {
    Measure {
        qubit: Qubit,
        clbit: usize,
        p0: f64,
        p1: f64,
    },
    Reset {
        qubit: Qubit,
        p0: f64,
        p1: f64,
    },
    /// The readout error of the measurement just resolved: outcome `true` flips `clbit`.
    Flip {
        clbit: usize,
    },
}

/// A position in a circuit's ops plus the fused work pending there: runs the ops on a
/// state up to each measurement or reset, so the outcome can be drawn (or taken from
/// an outcome tree) in between. [`StateVector::run_ops`] is a cursor run with a draw
/// at every stop, so both apply the same kernels in the same order.
#[derive(Clone)]
pub(crate) struct Cursor<'c> {
    frames: Frames<'c>,
    fuser: Option<Fuser>,
    pending: Option<Pending>,
    /// Readout errors drawn at each measurement, and the flip still to draw.
    readout: Option<&'c NoiseModel>,
    flip: Option<(usize, f64)>,
    worked: bool,
}

impl<'c> Cursor<'c> {
    /// A cursor at the start of `circuit` (bound, on `sv`'s register). With `readout`,
    /// each measurement's readout error is drawn as its own point right after the
    /// outcome, and the register holds the misread bit (D3 of
    /// `docs/dynamic-circuits.md`: only for circuits with conditional blocks).
    pub(crate) fn new(
        circuit: &'c Circuit,
        sv: &StateVector,
        readout: Option<&'c NoiseModel>,
    ) -> Self {
        Self::with_values(circuit, sv, readout, crate::initial_values(circuit))
    }

    /// [`Cursor::new`] with the variables holding `values` instead of their initial
    /// values.
    pub(crate) fn with_values(
        circuit: &'c Circuit,
        sv: &StateVector,
        readout: Option<&'c NoiseModel>,
        values: Vec<u64>,
    ) -> Self {
        Cursor {
            frames: Frames::with_values(
                circuit.ops(),
                sv.options.max_while_iterations,
                circuit.vars(),
                values,
            ),
            fuser: sv
                .options
                .fuse
                .then(|| Fuser::new(sv.num_qubits, sv.options.fuse_two_qubit)),
            pending: None,
            readout,
            flip: None,
            worked: false,
        }
    }

    /// Runs ops on `sv` up to the next measurement or reset, whose outcome
    /// probabilities it returns, or to the end (flushing all pending work). Conditions
    /// read `register` when their block is reached.
    ///
    /// An error found part-way (a `while` loop past its limit, a division by zero)
    /// first applies the kernels waiting in `sv`'s blocked run, so `sv` holds every
    /// kernel emitted before the error, bitwise as without blocking or remapping,
    /// instead of leaving them for the next run; work still pending in the fuser is
    /// dropped.
    pub(crate) fn advance(
        &mut self,
        sv: &mut StateVector,
        register: &mut [bool],
    ) -> Result<Point, SimError> {
        let point = self.advance_ops(sv, register);
        if point.is_err() {
            sv.flush_run();
        }
        point
    }

    /// [`Self::advance`] without the flush on error.
    fn advance_ops(
        &mut self,
        sv: &mut StateVector,
        register: &mut [bool],
    ) -> Result<Point, SimError> {
        debug_assert!(self.pending.is_none(), "resolve the last point first");
        self.worked = false;
        if let Some((clbit, p)) = self.flip.take() {
            self.pending = Some(Pending::Flip { clbit });
            return Ok(Point::Draw { p0: 1.0 - p, p1: p });
        }
        while let Some(op) = self.frames.next(register)? {
            let op: &Op = &op;
            if matches!(op, Op::Delay { .. }) {
                // The identity: it neither flushes fused work nor emits a kernel, so a
                // circuit runs bitwise as without its delays.
                continue;
            }
            if let Some(f) = self.fuser.as_mut() {
                if f.absorb(sv, op)? {
                    self.worked = true;
                    continue;
                }
                for q in op.qubits() {
                    f.flush_qubit(sv, q);
                }
            }
            match *op {
                Op::Measure { qubit, clbit } => {
                    sv.flush_run();
                    let (p0, p1) = sv.outcome_probabilities(qubit);
                    self.pending = Some(Pending::Measure {
                        qubit,
                        clbit,
                        p0,
                        p1,
                    });
                    return Ok(Point::Draw { p0, p1 });
                }
                Op::Reset { qubit } => {
                    sv.flush_run();
                    let (p0, p1) = sv.outcome_probabilities(qubit);
                    self.pending = Some(Pending::Reset { qubit, p0, p1 });
                    return Ok(Point::Draw { p0, p1 });
                }
                _ => {
                    self.worked = true;
                    if let Some(k) = Kernel::from_op(op)? {
                        sv.emit(k);
                    }
                }
            }
        }
        if let Some(f) = self.fuser.as_mut() {
            f.flush_all(sv);
        }
        sv.flush_run();
        Ok(Point::End)
    }

    /// Applies `outcome` at the point the last [`Self::advance`] stopped at: collapses
    /// a measured qubit and writes its clbit, or resets the qubit.
    pub(crate) fn resolve(&mut self, sv: &mut StateVector, outcome: bool, clbits: &mut [bool]) {
        match self.pending.take() {
            Some(Pending::Measure {
                qubit,
                clbit,
                p0,
                p1,
            }) => {
                sv.project(qubit, outcome, p0, p1);
                clbits[clbit] = outcome;
                self.flip = self
                    .readout
                    .and_then(|m| m.flip_probability(qubit, outcome))
                    .map(|p| (clbit, p));
            }
            Some(Pending::Flip { clbit }) => {
                if outcome {
                    clbits[clbit] = !clbits[clbit];
                }
            }
            Some(Pending::Reset { qubit, p0, p1 }) => {
                sv.project(qubit, outcome, p0, p1);
                if outcome {
                    sv.apply_x(qubit);
                }
            }
            None => debug_assert!(false, "resolve called without a pending point"),
        }
    }

    /// Whether the last [`Self::advance`] ran or queued any op besides the point it
    /// stopped at.
    pub(crate) fn worked(&self) -> bool {
        self.worked
    }
}

/// A state vector and its cursor, for the outcome tree of
/// [`crate::StateVectorBackend::run_shots`].
#[derive(Clone)]
pub(crate) struct Walker<'c> {
    sv: StateVector,
    cursor: Cursor<'c>,
    clbits: Vec<bool>,
}

impl<'c> Walker<'c> {
    /// |0…0⟩ at the start of `circuit` (bound, within the register limit); `readout`
    /// as for [`Cursor::new`].
    pub(crate) fn new(
        circuit: &'c Circuit,
        options: SimOptions,
        readout: Option<&'c NoiseModel>,
    ) -> Result<Self, SimError> {
        let sv = StateVector::zero_with(circuit.num_qubits(), options)?;
        Ok(Walker {
            cursor: Cursor::new(circuit, &sv, readout),
            sv,
            clbits: vec![false; circuit.num_clbits()],
        })
    }
}

impl branch::Walker for Walker<'_> {
    fn advance(&mut self) -> Result<Point, SimError> {
        self.cursor.advance(&mut self.sv, &mut self.clbits)
    }

    fn resolve(&mut self, outcome: bool) {
        self.cursor.resolve(&mut self.sv, outcome, &mut self.clbits);
    }

    fn clbits(&self) -> &[bool] {
        &self.clbits
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.sv.amplitudes())
            + self.sv.run.len() * std::mem::size_of::<Kernel>()
    }

    fn worked(&self) -> bool {
        self.cursor.worked()
    }
}

mod gradient;
mod metric_layers;
mod second_order;

pub use gradient::Gradient;
pub use metric_layers::{metric_layers, occurrence_metric_to_parameters, Generator, MetricLayer};
pub use second_order::Hessian;

#[cfg(test)]
mod dm_layout_bench;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SeededRng;
    use proptest::prelude::*;
    use qcore_ir::{Angle, Gate};
    use std::f64::consts::FRAC_1_SQRT_2;

    fn assert_amps(sv: &StateVector, expected: &[(f64, f64)]) {
        assert_eq!(sv.amplitudes().len(), expected.len());
        for (i, (a, &(re, im))) in sv.amplitudes().iter().zip(expected).enumerate() {
            assert!(
                (a - Complex64::new(re, im)).norm() < 1e-12,
                "amp[{i}] = {a}, expected {re}+{im}i"
            );
        }
    }

    #[test]
    fn sample_skips_zero_probability_states_and_follows_the_weights() {
        // Probabilities 1/4, 0, 0, 3/4 on two qubits (states 0 and 3).
        let mut c = Circuit::new(2, 0);
        c.ry(2.0 * (3.0f64.sqrt()).atan(), 0)
            .unwrap()
            .cx(0, 1)
            .unwrap();
        let sv = StateVector::from_circuit(&c).unwrap();
        let draws = sv.sample(20_000, &mut SeededRng::new(4));
        assert!(draws.iter().all(|&s| s == 0 || s == 3));
        let f = draws.iter().filter(|&&s| s == 3).count() as f64 / 20_000.0;
        // 5 sigma for p = 3/4 at 20 000 draws is about 0.015.
        assert!((f - 0.75).abs() < 0.015, "fraction of state 3 = {f}");
        assert!(sv.sample(0, &mut SeededRng::new(4)).is_empty());
    }

    #[test]
    fn little_endian_ordering() {
        let mut c = Circuit::new(2, 0);
        c.x(1).unwrap();
        // |q1 q0⟩ = |10⟩ is index 2.
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)],
        );
    }

    #[test]
    fn hzh_equals_x() {
        let mut c = Circuit::new(1, 0);
        c.h(0).unwrap().z(0).unwrap().h(0).unwrap();
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.0, 0.0), (1.0, 0.0)],
        );
    }

    #[test]
    fn cx_control_and_target_are_respected() {
        let mut c = Circuit::new(2, 0);
        c.x(1).unwrap().cx(1, 0).unwrap(); // |10⟩ → |11⟩
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
        );
        let mut c = Circuit::new(2, 0);
        c.x(1).unwrap().cx(0, 1).unwrap(); // control 0 is |0⟩: unchanged
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)],
        );
    }

    #[test]
    fn swap_moves_excitation() {
        let mut c = Circuit::new(3, 0);
        c.x(0).unwrap().swap(0, 2).unwrap(); // |001⟩ → |100⟩
        let p = StateVector::from_circuit(&c).unwrap().probabilities();
        assert!((p[4] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cz_phases_only_11() {
        let mut c = Circuit::new(2, 0);
        c.h(0).unwrap().h(1).unwrap().cz(0, 1).unwrap();
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.5, 0.0), (0.5, 0.0), (0.5, 0.0), (-0.5, 0.0)],
        );
    }

    #[test]
    fn rz_matches_qiskit_phase_convention() {
        let mut c = Circuit::new(1, 0);
        c.h(0).unwrap().rz(std::f64::consts::PI, 0).unwrap();
        // Rz(π) = diag(-i, i): H|0⟩ → (-i|0⟩ + i|1⟩)/√2
        assert_amps(
            &StateVector::from_circuit(&c).unwrap(),
            &[(0.0, -FRAC_1_SQRT_2), (0.0, FRAC_1_SQRT_2)],
        );
    }

    #[test]
    fn from_circuit_rejects_measurement() {
        let mut c = Circuit::new(1, 1);
        c.measure(0, 0).unwrap();
        assert_eq!(
            StateVector::from_circuit(&c),
            Err(SimError::NonUnitaryCircuit)
        );
    }

    #[test]
    fn too_many_qubits_is_an_error() {
        assert!(matches!(
            StateVector::zero(StateVector::HARD_MAX_QUBITS + 1),
            Err(SimError::TooManyQubits { .. })
        ));
    }

    #[test]
    fn measurement_collapses_bell_state() {
        let mut c = Circuit::new(2, 0);
        c.h(0).unwrap().cx(0, 1).unwrap();
        let mut rng = SeededRng::new(3);
        for _ in 0..50 {
            let mut sv = StateVector::from_circuit(&c).unwrap();
            let first = sv.measure(0, &mut rng);
            // Entangled partner must agree, deterministically.
            assert_eq!(sv.measure(1, &mut rng), first);
            assert!((sv.norm_sqr() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn reset_returns_to_zero() {
        let mut sv = StateVector::zero(1).unwrap();
        sv.apply_1q(&gates::matrix(Gate::H).unwrap(), 0);
        sv.reset(0, &mut SeededRng::new(9));
        assert!((sv.probabilities()[0] - 1.0).abs() < 1e-12);
    }

    fn arb_op(n: usize) -> impl Strategy<Value = Op> {
        let q = 0..n;
        let angle = (-10.0f64..10.0).prop_map(Angle::Value);
        let gate = prop_oneof![
            Just(Gate::X),
            Just(Gate::Y),
            Just(Gate::Z),
            Just(Gate::H),
            Just(Gate::S),
            Just(Gate::Sdg),
            Just(Gate::T),
            Just(Gate::Tdg),
            angle.clone().prop_map(Gate::Rx),
            angle.clone().prop_map(Gate::Ry),
            angle.clone().prop_map(Gate::Rz),
            angle.prop_map(Gate::Phase),
        ];
        let single = (gate, q.clone()).prop_map(|(gate, target)| Op::Gate { gate, target });
        let mcp = (
            prop::sample::subsequence((0..n).collect::<Vec<_>>(), 1..=n),
            -10.0f64..10.0,
        )
            .prop_map(|(qubits, lambda)| Op::Mcp {
                qubits,
                lambda: Angle::Value(lambda),
            });
        let pair = (q.clone(), q)
            .prop_filter("distinct qubits", |(a, b)| a != b)
            .prop_flat_map(|(a, b)| {
                prop_oneof![
                    Just(Op::Cx {
                        control: a,
                        target: b
                    }),
                    Just(Op::Cz { a, b }),
                    Just(Op::Swap { a, b }),
                ]
            });
        prop_oneof![3 => single, 1 => pair, 1 => mcp]
    }

    #[test]
    fn mcp_matches_cz_and_targets_only_all_ones() {
        let mut a = Circuit::new(2, 0);
        a.h(0).unwrap().h(1).unwrap().cz(0, 1).unwrap();
        let mut b = Circuit::new(2, 0);
        b.h(0).unwrap().h(1).unwrap().mcz(&[1, 0]).unwrap();
        assert_eq!(
            StateVector::from_circuit(&a).unwrap(),
            StateVector::from_circuit(&b).unwrap()
        );

        let mut c = Circuit::new(3, 0);
        c.h(0).unwrap().h(1).unwrap().h(2).unwrap();
        c.mcp(std::f64::consts::FRAC_PI_2, &[0, 1, 2]).unwrap();
        let sv = StateVector::from_circuit(&c).unwrap();
        let amp = std::f64::consts::FRAC_1_SQRT_2 / 2.0;
        for (i, a) in sv.amplitudes().iter().enumerate() {
            let expected = if i == 7 {
                Complex64::new(0.0, amp)
            } else {
                Complex64::new(amp, 0.0)
            };
            assert!((a - expected).norm() < 1e-12, "i={i} a={a}");
        }
    }

    fn arb_circuit() -> impl Strategy<Value = Circuit> {
        (2usize..=6).prop_flat_map(|n| {
            prop::collection::vec(arb_op(n), 0..60).prop_map(move |ops| {
                let mut c = Circuit::new(n, 0);
                for op in ops {
                    c.push(op).unwrap();
                }
                c
            })
        })
    }

    proptest! {
        #[test]
        fn random_unitary_circuits_preserve_norm(c in arb_circuit()) {
            let sv = StateVector::from_circuit(&c).unwrap();
            prop_assert!((sv.norm_sqr() - 1.0).abs() < 1e-10);
        }

        #[test]
        fn single_pauli_expectations_lie_in_unit_interval(
            c in arb_circuit(),
            label_seed in any::<u64>(),
        ) {
            let sv = StateVector::from_circuit(&c).unwrap();
            let label: String = (0..c.num_qubits())
                .map(|q| ['I', 'X', 'Y', 'Z'][(label_seed >> (2 * q) & 3) as usize])
                .collect();
            let obs = Observable::from_labels(&[(label.as_str(), 1.0)]).unwrap();
            let e = sv.expectation(&obs).unwrap();
            prop_assert!(e.abs() <= 1.0 + 1e-10, "{label}: {e}");
        }
    }

    fn expect(c: &Circuit, terms: &[(&str, f64)]) -> f64 {
        StateVector::from_circuit(c)
            .unwrap()
            .expectation(&Observable::from_labels(terms).unwrap())
            .unwrap()
    }

    #[test]
    fn single_qubit_eigenstates() {
        let mut zero = Circuit::new(1, 0);
        zero.gate(Gate::I, 0).unwrap();
        let mut one = Circuit::new(1, 0);
        one.x(0).unwrap();
        let mut plus = Circuit::new(1, 0);
        plus.h(0).unwrap();
        let mut plus_i = Circuit::new(1, 0);
        plus_i.h(0).unwrap().s(0).unwrap();

        assert!((expect(&zero, &[("Z", 1.0)]) - 1.0).abs() < 1e-12);
        assert!((expect(&one, &[("Z", 1.0)]) + 1.0).abs() < 1e-12);
        assert!((expect(&plus, &[("X", 1.0)]) - 1.0).abs() < 1e-12);
        assert!(expect(&plus, &[("Z", 1.0)]).abs() < 1e-12);
        assert!((expect(&plus_i, &[("Y", 1.0)]) - 1.0).abs() < 1e-12);
        assert!(expect(&plus_i, &[("X", 1.0)]).abs() < 1e-12);
    }

    #[test]
    fn bell_correlations_and_weighted_sum() {
        let mut c = Circuit::new(2, 0);
        c.h(0).unwrap().cx(0, 1).unwrap();
        assert!((expect(&c, &[("ZZ", 1.0)]) - 1.0).abs() < 1e-12);
        assert!((expect(&c, &[("XX", 1.0)]) - 1.0).abs() < 1e-12);
        assert!((expect(&c, &[("YY", 1.0)]) + 1.0).abs() < 1e-12);
        assert!(expect(&c, &[("ZI", 1.0)]).abs() < 1e-12);
        // 0.5·I − 0.5·ZZ is the "cut" indicator: 0 on a Bell state.
        assert!(expect(&c, &[("II", 0.5), ("ZZ", -0.5)]).abs() < 1e-12);
        // Label order: qubit 0 is rightmost. X on qubit 1 only flips |00⟩ to |10⟩.
        let mut d = Circuit::new(2, 0);
        d.x(1).unwrap();
        assert!((expect(&d, &[("ZI", 1.0)]) + 1.0).abs() < 1e-12);
        assert!((expect(&d, &[("IZ", 1.0)]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn expectation_rejects_size_mismatch() {
        let sv = StateVector::zero(2).unwrap();
        let obs = Observable::from_labels(&[("Z", 1.0)]).unwrap();
        assert_eq!(
            sv.expectation(&obs),
            Err(SimError::ObservableSizeMismatch {
                state: 2,
                observable: 1
            })
        );
    }

    #[test]
    fn unbound_circuits_are_rejected_and_bound_ones_run() {
        let mut c = Circuit::new(1, 0);
        c.rx(Angle::param(0), 0).unwrap();
        assert_eq!(
            StateVector::from_circuit(&c),
            Err(SimError::UnboundParameters { count: 1 })
        );
        let bound = c.bind(&[std::f64::consts::PI]).unwrap();
        assert!((expect(&bound, &[("Z", 1.0)]) + 1.0).abs() < 1e-12);
        assert_eq!(
            gates::matrix(Gate::Rz(Angle::param(0))),
            Err(SimError::UnboundParameters { count: 1 })
        );
    }
}
