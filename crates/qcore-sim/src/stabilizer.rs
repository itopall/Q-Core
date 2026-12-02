//! Stabilizer simulation of Clifford circuits (Aaronson–Gottesman tableau).
//!
//! The state is stored as n destabilizer and n stabilizer generators, plus one scratch
//! row. Each row is a Pauli string with a sign: bit `q` of `x` and `z` gives I, X, Z or Y
//! (both set) on qubit `q`, and `r` set means a minus sign. Bits are packed into `u64`
//! words, so a gate costs O(n) and a measurement O(n²) word operations. Memory is
//! about n²/4 bytes, so thousands of qubits fit where a state vector stops at 30.
//!
//! Only Clifford ops run here: they are compiled to H, S, X, Y, Z, CX, CZ and SWAP steps
//! first, and anything else is rejected with [`SimError::NotClifford`] before the state
//! is touched. Global phases are not tracked; they never change measurement outcomes.

use crate::noise::{self, NoiseModel};
use crate::rng::RandomSource;
use crate::{statevector, Backend, Capabilities, SimError};
use qcore_ir::{Circuit, Gate, Op, Qubit};
use std::f64::consts::FRAC_PI_2;

/// One primitive Clifford step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    H(Qubit),
    S(Qubit),
    X(Qubit),
    Y(Qubit),
    Z(Qubit),
    Cx(Qubit, Qubit),
    Cz(Qubit, Qubit),
    Swap(Qubit, Qubit),
    Measure(Qubit, usize),
    Reset(Qubit),
}

/// `θ` as a number of quarter turns (0–3), if it is a multiple of π/2.
fn quarter_turns(theta: f64) -> Option<u8> {
    let k = (theta / FRAC_PI_2).round();
    let close = (theta - k * FRAC_PI_2).abs() <= 1e-9 * (1.0 + theta.abs());
    // `k` is an integer-valued float here, so the cast is exact.
    close.then(|| k.rem_euclid(4.0) as u8)
}

/// `S^k` (a phase of k·π/2 up to global phase).
fn s_power(q: Qubit, k: u8, out: &mut Vec<Step>) {
    match k {
        1 => out.push(Step::S(q)),
        2 => out.push(Step::Z(q)),
        3 => out.extend([Step::Z(q), Step::S(q)]),
        _ => {}
    }
}

/// The circuit as primitive Clifford steps, or the index of the first op that is not
/// Clifford. The circuit must be bound.
fn compile(circuit: &Circuit) -> Result<Vec<Step>, SimError> {
    let mut out = Vec::with_capacity(circuit.ops().len());
    for (index, op) in circuit.ops().iter().enumerate() {
        let not_clifford = SimError::NotClifford { index };
        let quarter = |angle: qcore_ir::Angle| {
            angle
                .value()
                .and_then(quarter_turns)
                .ok_or(SimError::NotClifford { index })
        };
        match *op {
            Op::Gate { gate, target: q } => match gate {
                Gate::I => {}
                Gate::X => out.push(Step::X(q)),
                Gate::Y => out.push(Step::Y(q)),
                Gate::Z => out.push(Step::Z(q)),
                Gate::H => out.push(Step::H(q)),
                Gate::S => out.push(Step::S(q)),
                Gate::Sdg => s_power(q, 3, &mut out),
                Gate::T | Gate::Tdg => return Err(not_clifford),
                Gate::Rz(a) | Gate::Phase(a) => s_power(q, quarter(a)?, &mut out),
                Gate::Rx(a) => {
                    // Rx(θ) = H · Rz(θ) · H.
                    out.push(Step::H(q));
                    s_power(q, quarter(a)?, &mut out);
                    out.push(Step::H(q));
                }
                Gate::Ry(a) => {
                    // Ry(θ) = S · Rx(θ) · S†: S† first in time.
                    s_power(q, 3, &mut out);
                    out.push(Step::H(q));
                    s_power(q, quarter(a)?, &mut out);
                    out.push(Step::H(q));
                    out.push(Step::S(q));
                }
            },
            Op::Cx { control, target } => out.push(Step::Cx(control, target)),
            Op::Cz { a, b } => out.push(Step::Cz(a, b)),
            Op::Swap { a, b } => out.push(Step::Swap(a, b)),
            Op::Mcp { ref qubits, lambda } => match (&qubits[..], quarter(lambda)?) {
                (&[q], k) => s_power(q, k, &mut out),
                (_, 0) => {}
                (&[a, b], 2) => out.push(Step::Cz(a, b)),
                _ => return Err(not_clifford),
            },
            Op::Measure { qubit, clbit } => out.push(Step::Measure(qubit, clbit)),
            Op::Reset { qubit } => out.push(Step::Reset(qubit)),
            Op::Barrier => {}
        }
    }
    Ok(out)
}

/// True when every op of `circuit` compiles to Clifford steps (bound angles only).
pub(crate) fn is_clifford(circuit: &Circuit) -> bool {
    compile(circuit).is_ok()
}

/// A stabilizer state on `n` qubits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilizerState {
    n: usize,
    words: usize,
    /// Rows 0..n are destabilizers, n..2n stabilizers, row 2n is scratch.
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<bool>,
}

impl StabilizerState {
    /// |0…0⟩: destabilizer `i` is X on qubit `i`, stabilizer `i` is Z on qubit `i`.
    pub fn zero(num_qubits: usize) -> Self {
        let n = num_qubits;
        let words = n.div_ceil(64).max(1);
        let rows = 2 * n + 1;
        let mut s = StabilizerState {
            n,
            words,
            x: vec![0; rows * words],
            z: vec![0; rows * words],
            r: vec![false; rows],
        };
        for q in 0..n {
            let (w, m) = (q / 64, 1u64 << (q % 64));
            s.x[q * words + w] |= m;
            s.z[(n + q) * words + w] |= m;
        }
        s
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Word index and mask of qubit `q` in `row`.
    fn at(&self, row: usize, q: Qubit) -> (usize, u64) {
        (row * self.words + q / 64, 1u64 << (q % 64))
    }

    fn get(v: &[u64], (i, m): (usize, u64)) -> bool {
        v[i] & m != 0
    }

    fn h(&mut self, q: Qubit) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= xb && zb;
            if xb != zb {
                self.x[at.0] ^= at.1;
                self.z[at.0] ^= at.1;
            }
        }
    }

    fn s(&mut self, q: Qubit) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= xb && zb;
            if xb {
                self.z[at.0] ^= at.1;
            }
        }
    }

    /// X, Y or Z on `q`: flips the sign of rows that anticommute with it.
    fn pauli(&mut self, q: Qubit, px: bool, pz: bool) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= (xb && pz) ^ (zb && px);
        }
    }

    fn cx(&mut self, a: Qubit, b: Qubit) {
        for row in 0..2 * self.n {
            let (ia, ib) = (self.at(row, a), self.at(row, b));
            let (xa, za) = (Self::get(&self.x, ia), Self::get(&self.z, ia));
            let (xb, zb) = (Self::get(&self.x, ib), Self::get(&self.z, ib));
            self.r[row] ^= xa && zb && (xb == za);
            if xa {
                self.x[ib.0] ^= ib.1;
            }
            if zb {
                self.z[ia.0] ^= ia.1;
            }
        }
    }

    fn cz(&mut self, a: Qubit, b: Qubit) {
        self.h(b);
        self.cx(a, b);
        self.h(b);
    }

    fn swap(&mut self, a: Qubit, b: Qubit) {
        self.cx(a, b);
        self.cx(b, a);
        self.cx(a, b);
    }

    /// Row `h` ← row `h` · row `i`, with the sign from the product's phase.
    fn rowsum(&mut self, h: usize, i: usize) {
        let w = self.words;
        let mut phase = 2 * i64::from(self.r[h]) + 2 * i64::from(self.r[i]);
        for k in 0..w {
            let (x1, z1) = (self.x[i * w + k], self.z[i * w + k]);
            let (x2, z2) = (self.x[h * w + k], self.z[h * w + k]);
            // Exponent of i in P1·P2 per qubit: +1, −1 or 0 (Aaronson–Gottesman's g).
            let (y1, xo, zo) = (x1 & z1, x1 & !z1, !x1 & z1);
            let plus = (y1 & z2 & !x2) | (xo & z2 & x2) | (zo & x2 & !z2);
            let minus = (y1 & x2 & !z2) | (xo & z2 & !x2) | (zo & x2 & z2);
            phase += i64::from(plus.count_ones()) - i64::from(minus.count_ones());
            self.x[h * w + k] ^= x1;
            self.z[h * w + k] ^= z1;
        }
        self.r[h] = phase.rem_euclid(4) == 2;
    }

    fn clear_row(&mut self, row: usize) {
        let w = self.words;
        self.x[row * w..(row + 1) * w].fill(0);
        self.z[row * w..(row + 1) * w].fill(0);
        self.r[row] = false;
    }

    fn copy_row(&mut self, from: usize, to: usize) {
        let w = self.words;
        self.x.copy_within(from * w..(from + 1) * w, to * w);
        self.z.copy_within(from * w..(from + 1) * w, to * w);
        self.r[to] = self.r[from];
    }

    /// Measures `q` in the Z basis. A random outcome takes one draw from `rng`; a
    /// determined one takes none.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        let n = self.n;
        let random = (n..2 * n).find(|&row| Self::get(&self.x, self.at(row, q)));
        if let Some(p) = random {
            for row in 0..2 * n {
                if row != p && Self::get(&self.x, self.at(row, q)) {
                    self.rowsum(row, p);
                }
            }
            self.copy_row(p, p - n);
            self.clear_row(p);
            let at = self.at(p, q);
            self.z[at.0] |= at.1;
            let outcome = rng.next_f64() < 0.5;
            self.r[p] = outcome;
            outcome
        } else {
            let scratch = 2 * n;
            self.clear_row(scratch);
            for i in 0..n {
                if Self::get(&self.x, self.at(i, q)) {
                    self.rowsum(scratch, i + n);
                }
            }
            self.r[scratch]
        }
    }

    /// Exact `⟨ψ|P|ψ⟩` (+1, −1 or 0) of a Pauli string given as a label in Qiskit order
    /// (one of `IXYZ` per qubit, the rightmost character on qubit 0); `None` when the
    /// label's length differs from the qubit count or it has another character.
    pub fn expectation(&mut self, label: &str) -> Option<i8> {
        let (n, w) = (self.n, self.words);
        if label.len() != n {
            return None;
        }
        let (mut px, mut pz) = (vec![0u64; w], vec![0u64; w]);
        for (q, ch) in label.chars().rev().enumerate() {
            let (bx, bz) = match ch {
                'I' => (false, false),
                'X' => (true, false),
                'Y' => (true, true),
                'Z' => (false, true),
                _ => return None,
            };
            px[q / 64] |= u64::from(bx) << (q % 64);
            pz[q / 64] |= u64::from(bz) << (q % 64);
        }
        let anticommutes = |s: &Self, row: usize| {
            (0..w)
                .map(|k| {
                    (s.x[row * w + k] & pz[k]).count_ones()
                        + (s.z[row * w + k] & px[k]).count_ones()
                })
                .sum::<u32>()
                % 2
                == 1
        };
        if (n..2 * n).any(|row| anticommutes(self, row)) {
            return Some(0);
        }
        // P is ± a product of stabilizers: those whose destabilizer anticommutes with P.
        let scratch = 2 * n;
        self.clear_row(scratch);
        for i in 0..n {
            if anticommutes(self, i) {
                self.rowsum(scratch, i + n);
            }
        }
        debug_assert!(
            self.x[scratch * w..(scratch + 1) * w] == px[..]
                && self.z[scratch * w..(scratch + 1) * w] == pz[..],
            "a Pauli commuting with every stabilizer is in the stabilizer group"
        );
        Some(if self.r[scratch] { -1 } else { 1 })
    }

    /// Runs a bound Clifford `circuit` on the same number of qubits, continuing from
    /// the current state, and returns its classical register. Fails without touching
    /// the state if an op is not Clifford.
    pub fn run_circuit(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        if circuit.num_qubits() != self.n {
            return Err(SimError::CircuitSizeMismatch {
                state: self.n,
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        let steps = compile(circuit)?;
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run(&steps, rng, &mut clbits);
        Ok(clbits)
    }

    fn run(&mut self, steps: &[Step], rng: &mut dyn RandomSource, clbits: &mut [bool]) {
        for &step in steps {
            match step {
                Step::H(q) => self.h(q),
                Step::S(q) => self.s(q),
                Step::X(q) => self.pauli(q, true, false),
                Step::Y(q) => self.pauli(q, true, true),
                Step::Z(q) => self.pauli(q, false, true),
                Step::Cx(a, b) => self.cx(a, b),
                Step::Cz(a, b) => self.cz(a, b),
                Step::Swap(a, b) => self.swap(a, b),
                Step::Measure(q, c) => clbits[c] = self.measure(q, rng),
                Step::Reset(q) => {
                    if self.measure(q, rng) {
                        self.pauli(q, true, false);
                    }
                }
            }
        }
    }
}

/// Backend for Clifford circuits on up to `max_qubits` qubits (default 10 000, about
/// 25 MiB of tableau), with Pauli gate errors and readout errors from a [`NoiseModel`].
#[derive(Clone, Debug)]
pub struct StabilizerBackend {
    max_qubits: usize,
    noise: Option<NoiseModel>,
}

impl StabilizerBackend {
    pub fn with_max_qubits(max_qubits: usize) -> Self {
        StabilizerBackend {
            max_qubits,
            noise: None,
        }
    }

    /// The same backend with Pauli gate errors and readout errors. Kraus channels are not
    /// Clifford; circuits run with them fail with [`SimError::UnsupportedNoise`].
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
        statevector::check_bound(circuit)?;
        if self.noise.as_ref().is_some_and(NoiseModel::has_kraus) {
            return Err(SimError::UnsupportedNoise);
        }
        Ok(())
    }

    fn gate_noise(&self) -> bool {
        self.noise.as_ref().is_some_and(NoiseModel::has_gate_errors)
    }
}

impl Default for StabilizerBackend {
    fn default() -> Self {
        Self::with_max_qubits(10_000)
    }
}

impl Backend for StabilizerBackend {
    fn name(&self) -> &str {
        "stabilizer"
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
        let noisy;
        let to_run = match &self.noise {
            Some(noise) if noise.has_gate_errors() => {
                // Check the circuit itself first, so errors name its own op indices.
                compile(circuit)?;
                noisy = noise.sample_errors(circuit, rng);
                &noisy
            }
            _ => circuit,
        };
        let steps = compile(to_run)?;
        let mut state = StabilizerState::zero(circuit.num_qubits());
        let mut clbits = vec![false; circuit.num_clbits()];
        state.run(&steps, rng, &mut clbits);
        if let Some(noise) = &self.noise {
            noise.misread(&mut clbits, &noise::measured_clbits(circuit), rng);
        }
        Ok(clbits)
    }

    /// With terminal measurements and no gate errors, runs the gates once and measures a
    /// copy of the resulting state for every shot; otherwise runs shot by shot.
    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        let terminal = if self.gate_noise() {
            None
        } else {
            crate::terminal_measurements(circuit)
        };
        let Some(measurements) = terminal else {
            for _ in 0..shots {
                record(&self.run_shot(circuit, rng)?);
            }
            return Ok(());
        };
        if shots == 0 {
            return Ok(());
        }
        self.check(circuit)?;
        let steps: Vec<Step> = compile(circuit)?
            .into_iter()
            .filter(|s| !matches!(s, Step::Measure(..)))
            .collect();
        let mut prepared = StabilizerState::zero(circuit.num_qubits());
        prepared.run(&steps, rng, &mut []);
        let measured = noise::measured_clbits(circuit);
        let mut clbits = vec![false; circuit.num_clbits()];
        for _ in 0..shots {
            let mut state = prepared.clone();
            for &(qubit, clbit) in &measurements {
                clbits[clbit] = state.measure(qubit, rng);
            }
            if let Some(noise) = &self.noise {
                noise.misread(&mut clbits, &measured, rng);
            }
            record(&clbits);
        }
        Ok(())
    }
}
