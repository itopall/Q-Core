//! Interactive sessions: apply gates, measure and peek step by step on one state.

use num_complex::Complex64;
use qcore_ir::{Case, Circuit, Gate, Observable, Op, Var, VarDecl};
use qcore_sim::{
    DensityMatrix, MpsOptions, MpsState, NoiseModel, PauliChannel, SeededRng, SimError, SimOptions,
    StabilizerBackend, StabilizerState, StateVector, TruncationReport,
};

mod save;

pub use save::SaveError;

/// A live quantum state that a program drives step by step, e.g. a game.
///
/// Unitary gates passed to [`Session::apply`] are queued and run together at the next
/// call that needs the state (a measurement, a reset or a peek), so gates from several
/// calls can fuse. Peeks never collapse the state. All randomness comes from the
/// session's seeded generator: the same seed and the same sequence of calls give the
/// same outcomes for a given Q-Core version and `SimOptions`. Where the queue is
/// flushed can change results by floating-point rounding only.
///
/// A session made with [`Session::with_noise`] is one quantum trajectory of a noisy
/// device, sampled like one shot of `qcore_rt::run_with_noise`:
/// - every gate it runs, queued or inside a circuit with measurements, gets the
///   model's error chain, drawn from the session's generator when the gate runs
///   (Pauli errors one draw per noisy gate in op order, Kraus errors during the run);
/// - [`Session::measure`] applies the model's error on `measure` before measuring and
///   [`Session::reset`] its error on `reset` after resetting, as the backends do;
/// - the readout error of the measured qubit flips the bits that [`Session::measure`]
///   and [`Session::apply`] report (one draw per measured bit), never the state;
/// - peeks show the current trajectory's pure state, not the average over
///   trajectories, and `sample` draws from it without readout error.
///
/// The same seed, model and sequence of calls still give the same outcomes. A call
/// that returns an error draws nothing.
///
/// A session made with [`Session::with_mps`] keeps a matrix-product state instead of
/// a state vector, so it can hold far more than 30 qubits while their entanglement
/// stays low (see `qcore_sim::mps`). Everything above holds for it too, with these
/// differences:
/// - peeks that return 2^n values (`probabilities`, `amplitudes`) need n ≤ 30, and
///   `sample` returns indices, so it needs n ≤ 64;
/// - `sample` takes one draw per qubit and shot instead of one per shot;
/// - peeks may move the state's orthogonality centre, which changes amplitudes by
///   rounding only;
/// - [`Session::truncation`] reports how far truncation moved the state from the exact
///   one; with `fail_on_truncation`, a call that would truncate returns
///   [`SimError::TruncationRequired`] and leaves the session as it was.
///
/// A session made with [`Session::with_density_matrix`] keeps the density matrix ρ
/// (at most 14 qubits): the exact average over all trajectories of a noisy device.
/// - gate errors are applied as channels and draw nothing; readout errors flip the
///   reported bits as above;
/// - [`Session::measure`] draws its outcome from ρ and projects ρ onto it;
///   [`Session::reset`] is a channel and draws nothing;
/// - peeks show ρ: `probabilities` is its diagonal, `expectation` is `Tr(ρO)`,
///   [`Session::density_matrix`] returns it, and [`Session::amplitudes`] returns
///   [`SimError::MixedState`] (a mixed state has no amplitude vector);
/// - [`Session::depolarize`] makes one qubit less certain between gates.
///
/// A session made with [`Session::with_stabilizer`] keeps a stabilizer tableau (at
/// most 10 000 qubits) and runs Clifford gates only:
/// - [`Session::apply`] returns [`SimError::NotClifford`] for a circuit with another
///   op and leaves the session as it was; a noise model with Kraus channels is
///   rejected when the session is made ([`SimError::UnsupportedNoise`]);
/// - noisy calls draw like one shot of `StabilizerBackend`;
/// - `probability`, `expectation` and [`Session::expectation_labels`] are exact (each
///   Pauli term is +1, −1 or 0) and cost O(n²) per term at any size; peeks that
///   return 2^n values (`probabilities`, `amplitudes`) need n ≤ 30, and `sample`
///   n ≤ 64;
/// - a tableau has no global phase, so [`Session::amplitudes`] fixes it: the nonzero
///   amplitude with the smallest index is real and positive;
/// - `sample` takes one draw per shot for each qubit whose outcome is random given the
///   qubits before it.
///
/// # Shared classical state
///
/// By default each [`Session::apply`] call gets its own register, which starts at zero,
/// and its variables start at their declared initial values. After
/// [`Session::share_classical`] the session owns a register and variables that persist
/// across calls (`docs/session-state.md`): a call whose clbits and variable
/// declarations match them ([`Session::apply`]) starts from their current values and
/// writes its register and values back when it returns `Ok`, so a later call can
/// branch on an earlier call's outcome or on a counter it keeps. [`Session::measure`]
/// and [`Session::reset`] never touch the shared state.
///
/// # Errors in the middle of a run
///
/// Checks that can fail before anything runs (size, parameters, Clifford ops, the
/// shared-state match) leave the session as it was. A `while` loop that exceeds the
/// iteration limit ([`SimError::LoopLimit`]) or a division by zero
/// ([`SimError::DivisionByZero`]) is only found when the run reaches it: the state
/// vector, density matrix and stabilizer then keep the ops already run and the
/// generator keeps the draws already taken; an MPS session does the same unless
/// `fail_on_truncation` is set, in which case its state and generator are restored.
/// With fusion, a gate still waiting in the fuser is dropped. A state-vector session
/// whose noise is sampled during the run (a noise model with Kraus channels, or gate
/// errors and a circuit with a loop) also holds back the ops since the last Kraus
/// channel, with their sampled Pauli errors, and runs them before the next channel and
/// before every read of the register (a condition, a `while` check, a switch, a
/// store); such a read is where a run fails, so the state keeps them, fusion on or
/// off. Cache blocking and remapping change
/// none of this: the kernels still waiting in the blocked run are applied before the
/// error is returned, so the state is bitwise the one an unblocked run leaves. In every
/// case the shared register and variables are left as they were before the call.
#[derive(Clone, Debug)]
pub struct Session {
    state: Engine,
    pending: Circuit,
    rng: SeededRng,
    noise: Option<NoiseModel>,
    /// The register and variables shared across calls, once
    /// [`Session::share_classical`] has been called.
    shared: Option<Shared>,
    /// Dense amplitudes of an MPS or stabilizer state, filled by
    /// [`Session::amplitudes`], or a pure
    /// state's density matrix, filled by [`Session::density_matrix`].
    dense: Vec<Complex64>,
}

/// A session's shared classical state (`docs/session-state.md`, D1).
#[derive(Clone, Debug)]
struct Shared {
    register: Vec<bool>,
    decls: Vec<VarDecl>,
    values: Vec<u64>,
}

/// The state a session drives.
#[derive(Clone, Debug)]
enum Engine {
    StateVector(StateVector),
    Mps(MpsState),
    DensityMatrix(DensityMatrix),
    Stabilizer(StabilizerState),
}

impl Session {
    /// A session on `num_qubits` qubits in |0…0⟩ with default options.
    pub fn new(num_qubits: usize, seed: u64) -> Result<Self, SimError> {
        Self::with_options(num_qubits, seed, SimOptions::default())
    }

    /// A session with explicit execution options.
    pub fn with_options(
        num_qubits: usize,
        seed: u64,
        options: SimOptions,
    ) -> Result<Self, SimError> {
        Ok(Session {
            state: Engine::StateVector(StateVector::zero_with(num_qubits, options)?),
            pending: Circuit::new(num_qubits, 0),
            rng: SeededRng::new(seed),
            noise: None,
            shared: None,
            dense: Vec::new(),
        })
    }

    /// A session on a matrix-product state with the given truncation options, and the
    /// errors of `noise` when given (see the type's documentation).
    pub fn with_mps(
        num_qubits: usize,
        seed: u64,
        options: MpsOptions,
        noise: Option<NoiseModel>,
    ) -> Result<Self, SimError> {
        Ok(Session {
            state: Engine::Mps(MpsState::zero_with(num_qubits, options)?),
            pending: Circuit::new(num_qubits, 0),
            rng: SeededRng::new(seed),
            noise,
            shared: None,
            dense: Vec::new(),
        })
    }

    /// A session on a density matrix (at most 14 qubits), with the errors of `noise`
    /// applied as channels when given (see the type's documentation).
    pub fn with_density_matrix(
        num_qubits: usize,
        seed: u64,
        options: SimOptions,
        noise: Option<NoiseModel>,
    ) -> Result<Self, SimError> {
        Ok(Session {
            state: Engine::DensityMatrix(DensityMatrix::zero_with(num_qubits, options)?),
            pending: Circuit::new(num_qubits, 0),
            rng: SeededRng::new(seed),
            noise,
            shared: None,
            dense: Vec::new(),
        })
    }

    /// A session on a stabilizer tableau (at most
    /// [`StabilizerBackend::DEFAULT_MAX_QUBITS`] qubits), with the Pauli and readout
    /// errors of `noise` when given; a model with Kraus channels returns
    /// [`SimError::UnsupportedNoise`] (see the type's documentation).
    pub fn with_stabilizer(
        num_qubits: usize,
        seed: u64,
        noise: Option<NoiseModel>,
    ) -> Result<Self, SimError> {
        if num_qubits > StabilizerBackend::DEFAULT_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: StabilizerBackend::DEFAULT_MAX_QUBITS,
            });
        }
        if noise.as_ref().is_some_and(NoiseModel::has_kraus) {
            return Err(SimError::UnsupportedNoise);
        }
        Ok(Session {
            state: Engine::Stabilizer(StabilizerState::zero(num_qubits)),
            pending: Circuit::new(num_qubits, 0),
            rng: SeededRng::new(seed),
            noise,
            shared: None,
            dense: Vec::new(),
        })
    }

    /// A session whose gates and measurements carry the errors of `noise` (see the
    /// type's documentation). An empty model gives the same outcomes as
    /// [`Session::with_options`].
    pub fn with_noise(
        num_qubits: usize,
        seed: u64,
        options: SimOptions,
        noise: NoiseModel,
    ) -> Result<Self, SimError> {
        let mut session = Self::with_options(num_qubits, seed, options)?;
        session.noise = Some(noise);
        Ok(session)
    }

    /// A copy of the session whose later draws come from a generator of its own,
    /// started at `seed`: the state, queued gates, noise model and shared classical
    /// state are copied, and nothing done to one affects the other.
    ///
    /// Use it to look ahead ("what would the odds be if …"). A plain `clone` copies the
    /// generator too, so its next measurement gives away the original's.
    pub fn fork(&self, seed: u64) -> Self {
        Session {
            rng: SeededRng::new(seed),
            ..self.clone()
        }
    }

    /// Whether this is a density-matrix session ([`Session::with_density_matrix`]), whose
    /// state can be mixed. A session with a noise model on another engine samples errors
    /// along one trajectory and stays pure.
    pub fn is_mixed(&self) -> bool {
        matches!(self.state, Engine::DensityMatrix(_))
    }

    pub fn num_qubits(&self) -> usize {
        match &self.state {
            Engine::StateVector(sv) => sv.num_qubits(),
            Engine::Mps(mps) => mps.num_qubits(),
            Engine::DensityMatrix(dm) => dm.num_qubits(),
            Engine::Stabilizer(st) => st.num_qubits(),
        }
    }

    /// For an MPS session, how much truncation the state has needed so far (after
    /// running the queued gates); `None` for other sessions.
    pub fn truncation(&mut self) -> Result<Option<TruncationReport>, SimError> {
        self.flush()?;
        Ok(match &self.state {
            Engine::StateVector(_) | Engine::DensityMatrix(_) | Engine::Stabilizer(_) => None,
            Engine::Mps(mps) => Some(mps.report()),
        })
    }

    /// The session's noise model, if it has one.
    pub fn noise(&self) -> Option<&NoiseModel> {
        self.noise.as_ref()
    }

    /// Gives the session a register of `num_clbits` bits, all `false`, and the
    /// variables `vars` at their initial values, shared by every later call of
    /// [`Session::apply`] whose circuit matches them; replaces any shared state the
    /// session had. The declarations follow `Circuit::declare_var`'s rules: a duplicate
    /// name or an invalid type returns [`SimError::ClassicalStateMismatch`], an initial
    /// value that does not fit its type [`SimError::ValueOutOfRange`]; on error the
    /// session keeps the shared state it had. Variable `i` of `vars` is `Var(i)`.
    pub fn share_classical(&mut self, num_clbits: usize, vars: &[VarDecl]) -> Result<(), SimError> {
        for (i, d) in vars.iter().enumerate() {
            if !d.ty.is_valid() || vars[..i].iter().any(|e| e.name == d.name) {
                return Err(SimError::ClassicalStateMismatch);
            }
            if !d.ty.fits(d.init) {
                return Err(SimError::ValueOutOfRange {
                    value: d.init,
                    ty: d.ty,
                });
            }
        }
        self.shared = Some(Shared {
            register: vec![false; num_clbits],
            decls: vars.to_vec(),
            values: vars.iter().map(|d| d.init).collect(),
        });
        Ok(())
    }

    /// [`Session::share_classical`] with the clbit count and variable declarations of
    /// `template` (its qubits and ops are ignored).
    pub fn share_classical_of(&mut self, template: &Circuit) -> Result<(), SimError> {
        self.share_classical(template.num_clbits(), template.vars())
    }

    /// An empty circuit of the session's width with the shared clbits and variable
    /// declarations (the same `Var` ids), for building the next call; with no shared
    /// state, an empty circuit without clbits.
    pub fn circuit(&self) -> Circuit {
        let n = self.num_qubits();
        let Some(shared) = &self.shared else {
            return Circuit::new(n, 0);
        };
        let mut c = Circuit::new(n, shared.register.len());
        for d in &shared.decls {
            c.declare_var(d.name.clone(), d.ty, d.init)
                .expect("share_classical checked the declarations");
        }
        c
    }

    /// The shared register (empty when the session has no shared state).
    pub fn register(&self) -> &[bool] {
        self.shared.as_ref().map_or(&[], |s| &s.register)
    }

    /// Overwrites the shared register; `bits` must have exactly as many bits as it
    /// ([`SimError::ClassicalStateMismatch`] otherwise).
    pub fn set_register(&mut self, bits: &[bool]) -> Result<(), SimError> {
        match &mut self.shared {
            Some(s) if s.register.len() == bits.len() => {
                s.register.copy_from_slice(bits);
                Ok(())
            }
            None if bits.is_empty() => Ok(()),
            _ => Err(SimError::ClassicalStateMismatch),
        }
    }

    /// The current value of the shared variable `var`
    /// ([`SimError::ClassicalStateMismatch`] when the session declares no such variable).
    pub fn value(&self, var: Var) -> Result<u64, SimError> {
        self.shared
            .as_ref()
            .and_then(|s| s.values.get(var.0 as usize).copied())
            .ok_or(SimError::ClassicalStateMismatch)
    }

    /// The value of the shared `Float` variable `var` ([`SimError::ClassicalStateMismatch`]
    /// when the session declares no such variable or it is not a `Float`).
    pub fn value_f64(&self, var: Var) -> Result<f64, SimError> {
        let s = self
            .shared
            .as_ref()
            .ok_or(SimError::ClassicalStateMismatch)?;
        match s.decls.get(var.0 as usize) {
            Some(d) if d.ty == qcore_ir::ClassicalType::Float => {
                Ok(f64::from_bits(s.values[var.0 as usize]))
            }
            _ => Err(SimError::ClassicalStateMismatch),
        }
    }

    /// Sets the shared `Float` variable `var` to `value` (any `f64`, NaN and the
    /// infinities included, as a run can produce them); errors as [`Session::value_f64`].
    pub fn set_value_f64(&mut self, var: Var, value: f64) -> Result<(), SimError> {
        self.value_f64(var)?;
        self.set_value(var, value.to_bits())
    }

    /// Sets the shared variable `var` to `value`, which must fit its type
    /// ([`SimError::ValueOutOfRange`]; [`SimError::ClassicalStateMismatch`] when the
    /// session declares no such variable).
    pub fn set_value(&mut self, var: Var, value: u64) -> Result<(), SimError> {
        let s = self
            .shared
            .as_mut()
            .filter(|s| (var.0 as usize) < s.values.len())
            .ok_or(SimError::ClassicalStateMismatch)?;
        let ty = s.decls[var.0 as usize].ty;
        if !ty.fits(value) {
            return Err(SimError::ValueOutOfRange { value, ty });
        }
        s.values[var.0 as usize] = value;
        Ok(())
    }

    /// Fails with [`SimError::ClassicalStateMismatch`] unless `circuit` may run on the
    /// shared state: at most as many clbits as the shared register (clbit `i` is
    /// shared clbit `i`) and variable declarations that are a prefix of the shared ones
    /// (same id, name, type and initial value). Always passes without shared state.
    fn check_shared(&self, circuit: &Circuit) -> Result<(), SimError> {
        let Some(s) = &self.shared else {
            return Ok(());
        };
        let vars = circuit.vars();
        if circuit.num_clbits() > s.register.len()
            || vars.len() > s.decls.len()
            || vars != &s.decls[..vars.len()]
        {
            return Err(SimError::ClassicalStateMismatch);
        }
        Ok(())
    }

    /// Applies a bound circuit on the session's qubits and returns its classical
    /// register (all `false` when it measures nothing).
    ///
    /// A purely unitary circuit is queued; a circuit with measure, reset or a
    /// conditional block runs at once, after the queue. Without shared state,
    /// conditions read this circuit's own register, which starts at zero on every call,
    /// and its variables start at their initial values. With shared state
    /// ([`Session::share_classical`]), the circuit must match it
    /// ([`SimError::ClassicalStateMismatch`]); its register starts as the first
    /// `circuit.num_clbits()` shared bits and its variables at their shared values, both
    /// are written back when the call returns `Ok`, and the returned bits are those
    /// clbits after the call. Readout errors follow the circuit's own rule and never
    /// touch a clbit it does not measure. Errors found before the run leave the session
    /// as it was (a stabilizer session returns [`SimError::NotClifford`] for a circuit
    /// with an op that is not Clifford); see the type's documentation for errors in the
    /// middle of a run. [`Session::apply_on`] applies a narrower circuit to chosen
    /// qubits.
    pub fn apply(&mut self, circuit: &Circuit) -> Result<Vec<bool>, SimError> {
        if circuit.num_qubits() != self.num_qubits() {
            return Err(SimError::CircuitSizeMismatch {
                state: self.num_qubits(),
                circuit: circuit.num_qubits(),
            });
        }
        if circuit.num_params() > 0 {
            return Err(SimError::UnboundParameters {
                count: circuit.num_params(),
            });
        }
        if matches!(self.state, Engine::Stabilizer(_)) {
            StabilizerState::check_clifford(circuit)?;
        }
        self.check_shared(circuit)?;
        if circuit.has_non_unitary() {
            self.flush()?;
            if self.shared.is_some() {
                return self.run_shared(circuit);
            }
            return self.run(circuit);
        }
        for op in circuit.ops() {
            if !matches!(op, Op::Barrier) {
                self.pending
                    .push(op.clone())
                    .expect("a valid op of a circuit on the same register is valid here");
            }
        }
        // A unitary circuit neither reads nor writes clbits: report them as they are.
        let m = circuit.num_clbits();
        Ok(match &self.shared {
            Some(s) => s.register[..m].to_vec(),
            None => vec![false; m],
        })
    }

    /// Applies a bound circuit narrower than (or as wide as) the session with its qubit
    /// `i` on session qubit `qubits[i]`, and returns its classical register as
    /// [`Session::apply`] does: one bit per clbit of `circuit`, `false` where nothing
    /// measured into it.
    ///
    /// The call is [`Session::apply`] of the full-width circuit with every op moved to
    /// the mapped qubits, so it gives the same outcomes per seed, and the noise model's
    /// qubit rules name session qubits. `qubits` must list `circuit.num_qubits()`
    /// distinct session qubits ([`SimError::QubitMapSizeMismatch`],
    /// [`SimError::DuplicateQubit`], [`SimError::QubitOutOfRange`]); on any error nothing
    /// is applied or queued.
    pub fn apply_on(&mut self, circuit: &Circuit, qubits: &[usize]) -> Result<Vec<bool>, SimError> {
        if qubits.len() != circuit.num_qubits() {
            return Err(SimError::QubitMapSizeMismatch {
                circuit: circuit.num_qubits(),
                qubits: qubits.len(),
            });
        }
        let mut used = vec![false; self.num_qubits()];
        for &q in qubits {
            self.check(q)?;
            if std::mem::replace(&mut used[q], true) {
                return Err(SimError::DuplicateQubit { qubit: q });
            }
        }
        let mut mapped = if circuit.is_loop_body() {
            Circuit::loop_body(self.num_qubits(), circuit.num_clbits())
        } else {
            Circuit::new(self.num_qubits(), circuit.num_clbits())
        };
        for d in circuit.vars() {
            mapped
                .declare_var(d.name.clone(), d.ty, d.init)
                .expect("the circuit's own variables are valid in a copy");
        }
        for op in circuit.ops() {
            mapped.push(map_op(op, qubits)).expect(
                "distinct in-range qubits and the circuit's own clbits keep every op valid",
            );
        }
        self.apply(&mapped)
    }

    /// Measures `qubit` in the Z basis, collapsing the state.
    pub fn measure(&mut self, qubit: usize) -> Result<bool, SimError> {
        self.check(qubit)?;
        self.flush()?;
        if self.noise.is_none() {
            return Ok(match &mut self.state {
                Engine::StateVector(sv) => sv.measure(qubit, &mut self.rng),
                Engine::Mps(mps) => mps.measure(qubit, &mut self.rng),
                Engine::DensityMatrix(dm) => dm.measure(qubit, &mut self.rng),
                Engine::Stabilizer(st) => st.measure(qubit, &mut self.rng),
            });
        }
        let mut read = Circuit::new(self.num_qubits(), 1);
        read.measure(qubit, 0)
            .expect("the qubit was checked and clbit 0 exists");
        Ok(self.run(&read)?[0])
    }

    /// Resets `qubit` to |0⟩ (measure, then flip on 1; a channel without a draw on a
    /// density matrix), followed by the noise model's error on `reset`, if any.
    pub fn reset(&mut self, qubit: usize) -> Result<(), SimError> {
        self.check(qubit)?;
        self.flush()?;
        if self.noise.is_some() {
            // Through the noisy run, which applies the error on `reset`; without one it
            // takes the same draws as the plain reset below.
            let mut reset = Circuit::new(self.num_qubits(), 0);
            reset
                .reset(qubit)
                .expect("the qubit was checked against the session's register");
            return self.run(&reset).map(|_| ());
        }
        match &mut self.state {
            Engine::StateVector(sv) => sv.reset(qubit, &mut self.rng),
            Engine::Mps(mps) => mps.reset(qubit, &mut self.rng),
            Engine::DensityMatrix(dm) => dm.reset(qubit),
            Engine::Stabilizer(st) => {
                let mut reset = Circuit::new(st.num_qubits(), 0);
                reset
                    .reset(qubit)
                    .expect("the qubit was checked against the session's register");
                st.run_circuit(&reset, &mut self.rng)?;
            }
        }
        Ok(())
    }

    /// Depolarizes `qubit` by `amount` in [0, 1]: `ρ → (1 − amount) ρ + amount · I/2` on
    /// that qubit, Qiskit's convention. Its odds move towards 50 % and its links to other
    /// qubits weaken; the odds of the others stay. `amount` 1 forgets the qubit.
    ///
    /// Takes no draw, and the session's noise model does not act on it. Needs a
    /// density-matrix session ([`SimError::NeedsDensityMatrix`] otherwise); any other
    /// `amount` returns [`SimError::InvalidProbability`]. A refused call leaves the
    /// session as it was.
    pub fn depolarize(&mut self, qubit: usize, amount: f64) -> Result<(), SimError> {
        self.check(qubit)?;
        if !matches!(self.state, Engine::DensityMatrix(_)) {
            return Err(SimError::NeedsDensityMatrix);
        }
        if !(0.0..=1.0).contains(&amount) {
            return Err(SimError::InvalidProbability);
        }
        self.flush()?;
        // An identity gate with a one-off error.
        let error = PauliChannel::depolarizing(1, amount).expect("the amount was checked");
        let error = NoiseModel::new()
            .with_gate_error(error, &["id"], Some(&[qubit]))
            .expect("a one-qubit error fits the one-qubit gate `id`");
        let mut identity = Circuit::new(self.num_qubits(), 0);
        identity
            .gate(Gate::I, qubit)
            .expect("the qubit was checked against the session's register");
        if let Engine::DensityMatrix(dm) = &mut self.state {
            dm.run_circuit_with_noise(&identity, &error, &mut self.rng)?;
        }
        Ok(())
    }

    /// Probability of each basis state, without collapsing. An MPS or stabilizer
    /// session needs at most 30 qubits for this.
    pub fn probabilities(&mut self) -> Result<Vec<f64>, SimError> {
        self.flush()?;
        match &mut self.state {
            Engine::DensityMatrix(dm) => return Ok(dm.probabilities()),
            Engine::Stabilizer(st) => return st.probabilities(),
            Engine::StateVector(_) | Engine::Mps(_) => {}
        }
        Ok(self.amplitudes()?.iter().map(|a| a.norm_sqr()).collect())
    }

    /// The state's amplitudes (qubit `q` is bit `q` of the index), without collapsing.
    /// An MPS or stabilizer session needs at most 30 qubits for this (a stabilizer
    /// session fixes the global phase: the nonzero amplitude with the smallest index
    /// is real and positive); a density-matrix session has no amplitudes
    /// ([`SimError::MixedState`]).
    pub fn amplitudes(&mut self) -> Result<&[Complex64], SimError> {
        self.flush()?;
        match &self.state {
            Engine::StateVector(sv) => Ok(sv.amplitudes()),
            Engine::Mps(mps) => {
                self.dense = mps.amplitudes()?;
                Ok(&self.dense)
            }
            Engine::Stabilizer(st) => {
                self.dense = st.amplitudes()?;
                Ok(&self.dense)
            }
            Engine::DensityMatrix(_) => Err(SimError::MixedState),
        }
    }

    /// The density matrix in row-major order (entry `r · 2^n + c` is `ρ[r][c]`),
    /// without collapsing: ρ itself for a density-matrix session, |ψ⟩⟨ψ| for the
    /// others. Needs at most 14 qubits.
    pub fn density_matrix(&mut self) -> Result<&[Complex64], SimError> {
        let n = self.num_qubits();
        if n > DensityMatrix::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: n,
                max: DensityMatrix::HARD_MAX_QUBITS,
            });
        }
        self.flush()?;
        if !matches!(self.state, Engine::DensityMatrix(_)) {
            let psi = self.amplitudes()?.to_vec();
            let dim = psi.len();
            self.dense = (0..dim * dim)
                .map(|i| psi[i / dim] * psi[i % dim].conj())
                .collect();
        }
        match &mut self.state {
            Engine::DensityMatrix(dm) => Ok(dm.matrix()),
            _ => Ok(&self.dense),
        }
    }

    /// Probability that measuring `qubit` would give 1, without collapsing.
    pub fn probability(&mut self, qubit: usize) -> Result<f64, SimError> {
        self.check(qubit)?;
        self.flush()?;
        Ok(match &mut self.state {
            Engine::StateVector(sv) => sv
                .amplitudes()
                .iter()
                .enumerate()
                .filter(|(i, _)| i >> qubit & 1 == 1)
                .map(|(_, a)| a.norm_sqr())
                .sum(),
            Engine::Mps(mps) => mps.probability(qubit),
            Engine::DensityMatrix(dm) => dm.probability(qubit),
            Engine::Stabilizer(st) => st.probability(qubit)?,
        })
    }

    /// Exact `⟨ψ|O|ψ⟩` (`Tr(ρO)` on a density matrix), without collapsing.
    pub fn expectation(&mut self, observable: &Observable) -> Result<f64, SimError> {
        self.flush()?;
        match &mut self.state {
            Engine::StateVector(sv) => sv.expectation(observable),
            Engine::Mps(mps) => mps.expectation(observable),
            Engine::DensityMatrix(dm) => dm.expectation(observable),
            Engine::Stabilizer(st) => st.expectation_of(observable),
        }
    }

    /// [`Session::expectation`] of `Σ coeff · Pauli(label)` given as `(label, coeff)`
    /// pairs in Qiskit order (the rightmost character on qubit 0), without collapsing.
    /// Invalid terms return [`SimError::InvalidObservable`] with the error
    /// `Observable::from_labels` gives. Stabilizer and MPS sessions take labels of any
    /// length (wider than 64 qubits they contract each label directly); the other
    /// sessions, and every session of at most 64 qubits, build an `Observable`.
    pub fn expectation_labels(&mut self, terms: &[(&str, f64)]) -> Result<f64, SimError> {
        let n = self.num_qubits();
        if !matches!(self.state, Engine::Stabilizer(_) | Engine::Mps(_)) || n <= 64 {
            let observable = Observable::from_labels(terms).map_err(SimError::InvalidObservable)?;
            return self.expectation(&observable);
        }
        check_long_labels(terms)?;
        if terms[0].0.len() != n {
            return Err(SimError::ObservableSizeMismatch {
                state: n,
                observable: terms[0].0.len(),
            });
        }
        self.flush()?;
        let mut total = 0.0;
        match &mut self.state {
            Engine::Stabilizer(st) => {
                for &(label, coeff) in terms {
                    let value = st
                        .expectation(label)
                        .expect("labels were checked: IXYZ only, n characters each");
                    total += coeff * f64::from(value);
                }
            }
            Engine::Mps(mps) => {
                // The same per-term contraction and summation order as
                // `MpsState::expectation`, without the 64-qubit `PauliString`.
                for &(label, coeff) in terms {
                    let value = mps
                        .expectation_label(label)
                        .expect("labels were checked: IXYZ only, n characters each");
                    total += coeff * value;
                }
            }
            _ => unreachable!("checked above: only stabilizer and MPS sessions get here"),
        }
        Ok(total)
    }

    /// [`Session::expectation_labels`] of sparse `(letters, qubits, coeff)` terms, the
    /// `k`-th letter acting on `qubits[k]` (list order, as Qiskit's
    /// `SparsePauliOp.from_sparse_list`): `("ZZZZ", &[1, 2, 4, 5], 1.0)` is a weight-4 Z
    /// check whatever the session's width. Each term is expanded to a dense label with
    /// [`qcore_ir::sparse_label`], whose errors come back as
    /// [`SimError::InvalidObservable`]; stabilizer and MPS sessions take any width, the
    /// others at most 64 qubits.
    pub fn expectation_sparse(&mut self, terms: &[(&str, &[usize], f64)]) -> Result<f64, SimError> {
        let n = self.num_qubits();
        let labels = dense_labels(n, terms)?;
        let refs: Vec<(&str, f64)> = labels.iter().map(|(l, c)| (l.as_str(), *c)).collect();
        self.expectation_labels(&refs)
    }

    /// Draws `shots` basis-state indices from the current state without collapsing it:
    /// one draw from the session's generator per shot, or one per qubit and shot for
    /// an MPS session, or one per random qubit and shot for a stabilizer session (both
    /// need at most 64 qubits here, so indices fit).
    pub fn sample(&mut self, shots: usize) -> Result<Vec<usize>, SimError> {
        let n = self.num_qubits();
        if matches!(self.state, Engine::Mps(_) | Engine::Stabilizer(_)) && n > usize::BITS as usize
        {
            return Err(SimError::TooManyQubits {
                requested: n,
                max: usize::BITS as usize,
            });
        }
        self.flush()?;
        Ok(match &mut self.state {
            Engine::StateVector(sv) => sv.sample(shots, &mut self.rng),
            Engine::DensityMatrix(dm) => dm.sample(shots, &mut self.rng),
            Engine::Mps(mps) => indices(mps.sample(shots, &mut self.rng)),
            Engine::Stabilizer(st) => indices(st.sample(shots, &mut self.rng)),
        })
    }

    fn check(&self, qubit: usize) -> Result<(), SimError> {
        if qubit < self.num_qubits() {
            Ok(())
        } else {
            Err(SimError::QubitOutOfRange {
                qubit,
                num_qubits: self.num_qubits(),
            })
        }
    }

    /// Runs the queued gates.
    fn flush(&mut self) -> Result<(), SimError> {
        if self.pending.ops().is_empty() {
            return Ok(());
        }
        let n = self.num_qubits();
        let pending = std::mem::replace(&mut self.pending, Circuit::new(n, 0));
        let out = self.run(&pending).map(|_| ());
        if out.is_err() {
            // The run changed nothing (see `run`); keep the gates queued.
            self.pending = pending;
        }
        out
    }

    /// Runs a bound circuit of the session's size on the state with its own register
    /// (starting at zero) and its variables at their initial values, untouched by any
    /// shared state, and returns the register.
    fn run(&mut self, circuit: &Circuit) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        let mut values: Vec<u64> = circuit.vars().iter().map(|d| d.init).collect();
        self.run_carrying(circuit, &mut clbits, &mut values)?;
        Ok(clbits)
    }

    /// Runs a circuit that matched the shared state ([`Session::check_shared`]) on a
    /// copy of it, writes the copy back when the run succeeds, and returns the
    /// circuit's clbits after the run.
    fn run_shared(&mut self, circuit: &Circuit) -> Result<Vec<bool>, SimError> {
        let (m, k) = (circuit.num_clbits(), circuit.vars().len());
        let shared = self
            .shared
            .as_ref()
            .expect("run_shared runs only with shared state");
        let mut clbits = shared.register[..m].to_vec();
        let mut values = shared.values[..k].to_vec();
        self.run_carrying(circuit, &mut clbits, &mut values)?;
        let shared = self
            .shared
            .as_mut()
            .expect("run_shared runs only with shared state");
        shared.register[..m].copy_from_slice(&clbits);
        shared.values[..k].copy_from_slice(&values);
        Ok(clbits)
    }

    /// Runs a bound circuit of the session's size on the state, with the noise model's
    /// errors when there is one, its register starting as `clbits` and its variables as
    /// `values` (both hold the end of the run; after an error their contents are
    /// unspecified).
    ///
    /// An MPS run can fail half-way (`fail_on_truncation`); the state and the
    /// generator are then restored, so a failed call changes nothing.
    fn run_carrying(
        &mut self,
        circuit: &Circuit,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        let rng = &mut self.rng;
        match (&mut self.state, &self.noise) {
            (Engine::StateVector(sv), Some(noise)) => {
                sv.run_circuit_with_noise_carrying(circuit, noise, rng, clbits, values)
            }
            (Engine::StateVector(sv), None) => {
                sv.run_circuit_carrying(circuit, rng, clbits, values)
            }
            (Engine::DensityMatrix(dm), Some(noise)) => {
                dm.run_circuit_with_noise_carrying(circuit, noise, rng, clbits, values)
            }
            (Engine::DensityMatrix(dm), None) => {
                dm.run_circuit_carrying(circuit, rng, clbits, values)
            }
            // Both check every op before touching the state or drawing.
            (Engine::Stabilizer(st), Some(noise)) => {
                st.run_circuit_with_noise_carrying(circuit, noise, rng, clbits, values)
            }
            (Engine::Stabilizer(st), None) => st.run_circuit_carrying(circuit, rng, clbits, values),
            (Engine::Mps(mps), noise) => {
                // Only a run that may refuse to truncate can fail after touching the
                // state, so only then is a snapshot worth its copy.
                let snapshot = mps
                    .options()
                    .fail_on_truncation
                    .then(|| (mps.clone(), rng.clone()));
                let out = match noise {
                    Some(noise) => {
                        mps.run_circuit_with_noise_carrying(circuit, noise, rng, clbits, values)
                    }
                    None => mps.run_circuit_carrying(circuit, rng, clbits, values),
                };
                if let (Err(_), Some((state, generator))) = (&out, snapshot) {
                    *mps = state;
                    *rng = generator;
                }
                out
            }
        }
    }
}

/// `op` with circuit qubit `i` moved to `qubits[i]`; clbits, angles and durations
/// unchanged.
fn map_op(op: &Op, qubits: &[usize]) -> Op {
    let m = |q: usize| qubits[q];
    match *op {
        Op::Gate { gate, target } => Op::Gate {
            gate,
            target: m(target),
        },
        Op::Cx { control, target } => Op::Cx {
            control: m(control),
            target: m(target),
        },
        Op::Cz { a, b } => Op::Cz { a: m(a), b: m(b) },
        Op::Swap { a, b } => Op::Swap { a: m(a), b: m(b) },
        Op::Mcp {
            qubits: ref qs,
            lambda,
        } => Op::Mcp {
            qubits: qs.iter().map(|&q| m(q)).collect(),
            lambda,
        },
        Op::Measure { qubit, clbit } => Op::Measure {
            qubit: m(qubit),
            clbit,
        },
        Op::Reset { qubit } => Op::Reset { qubit: m(qubit) },
        Op::Delay { qubit, duration } => Op::Delay {
            qubit: m(qubit),
            duration,
        },
        Op::Barrier => Op::Barrier,
        Op::IfElse {
            ref condition,
            ref then_ops,
            ref else_ops,
        } => Op::IfElse {
            condition: condition.clone(),
            then_ops: map_body(then_ops, qubits),
            else_ops: map_body(else_ops, qubits),
        },
        Op::While {
            ref condition,
            ref body,
        } => Op::While {
            condition: condition.clone(),
            body: map_body(body, qubits),
        },
        Op::For { range, ref body } => Op::For {
            range,
            body: map_body(body, qubits),
        },
        Op::Switch {
            ref value,
            ref cases,
            ref default,
        } => Op::Switch {
            value: value.clone(),
            cases: cases
                .iter()
                .map(|c| Case::new(c.values.clone(), map_body(&c.body, qubits)))
                .collect(),
            default: map_body(default, qubits),
        },
        Op::Store { .. } => op.clone(),
        Op::Break => Op::Break,
        Op::Continue => Op::Continue,
    }
}

/// The ops of `body` mapped by [`map_op`].
fn map_body(body: &[Op], qubits: &[usize]) -> Vec<Op> {
    body.iter().map(|op| map_op(op, qubits)).collect()
}

/// Basis-state indices of sampled bits (bit `q` is qubit `q`); at most 64 qubits.
fn indices(shots: Vec<Vec<bool>>) -> Vec<usize> {
    shots
        .into_iter()
        .map(|bits| {
            bits.iter()
                .enumerate()
                .map(|(q, &b)| usize::from(b) << q)
                .sum()
        })
        .collect()
}

/// Sparse `(letters, qubits, coeff)` terms on `n` qubits as dense labels, of any width.
pub(crate) fn dense_labels(
    n: usize,
    terms: &[(&str, &[usize], f64)],
) -> Result<Vec<(String, f64)>, SimError> {
    terms
        .iter()
        .map(|&(letters, qubits, coeff)| {
            qcore_ir::sparse_label(n, letters, qubits).map(|label| (label, coeff))
        })
        .collect::<Result<_, _>>()
        .map_err(SimError::InvalidObservable)
}

/// The checks of `Observable::from_labels` for labels longer than 64 qubits, which an
/// `Observable` cannot hold, in the same order and with the same errors.
fn check_long_labels(terms: &[(&str, f64)]) -> Result<(), SimError> {
    let invalid = SimError::InvalidObservable;
    for &(label, _) in terms {
        if !label.chars().all(|c| matches!(c, 'I' | 'X' | 'Y' | 'Z')) {
            return Err(invalid(qcore_ir::IrError::InvalidPauliLabel {
                label: label.to_owned(),
            }));
        }
    }
    let first = terms
        .first()
        .ok_or(invalid(qcore_ir::IrError::EmptyObservable))?;
    for &(label, coeff) in terms {
        if !coeff.is_finite() {
            return Err(invalid(qcore_ir::IrError::NonFiniteCoefficient));
        }
        if label.len() != first.0.len() {
            return Err(invalid(qcore_ir::IrError::PauliSizeMismatch {
                expected: first.0.len(),
                got: label.len(),
            }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_ir::Angle;
    use qcore_sim::{Backend, KrausChannel, PauliChannel, ReadoutError, StateVectorBackend};

    fn layer(n: usize, theta: f64) -> Circuit {
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            c.h(q).unwrap().rz(theta * (q + 1) as f64, q).unwrap();
        }
        for q in 0..n - 1 {
            c.cx(q, q + 1).unwrap().cp(theta, q + 1, q).unwrap();
        }
        c
    }

    #[test]
    fn apply_on_maps_qubits_inside_loops_and_switches() {
        use qcore_ir::{Case, Condition, Gate, LoopRange};
        let x = |target| Op::Gate {
            gate: Gate::X,
            target,
        };
        let mut c = Circuit::new(2, 2);
        c.for_loop(LoopRange::new(0, 3), vec![x(0)]).unwrap();
        c.measure(0, 0).unwrap();
        c.switch(vec![0], vec![Case::new(vec![1], vec![x(1)])], vec![])
            .unwrap();
        c.measure(1, 1).unwrap();
        c.while_loop(Condition::bit(1, false), vec![x(0), Op::Break])
            .unwrap();
        let mut s = Session::new(4, 0).unwrap();
        assert_eq!(s.apply_on(&c, &[3, 1]).unwrap(), [true, true]);
        let bits: Vec<bool> = (0..4).map(|q| s.measure(q).unwrap()).collect();
        assert_eq!(bits, [false, true, false, true]);
    }

    #[test]
    fn one_apply_matches_direct_simulation_bitwise() {
        let c = layer(5, 0.3);
        let mut s = Session::new(5, 0).unwrap();
        s.apply(&c).unwrap();
        let direct = StateVector::from_circuit(&c).unwrap();
        assert_eq!(s.amplitudes().unwrap(), direct.amplitudes());
    }

    #[test]
    fn queued_applies_match_one_circuit_up_to_rounding() {
        let (a, b) = (layer(4, 0.2), layer(4, 0.7));
        let mut s = Session::new(4, 0).unwrap();
        s.apply(&a).unwrap();
        s.apply(&b).unwrap();
        let mut both = a.clone();
        for op in b.ops() {
            both.push(op.clone()).unwrap();
        }
        let direct = StateVector::from_circuit(&both).unwrap();
        for (x, y) in s.amplitudes().unwrap().iter().zip(direct.amplitudes()) {
            assert!((x - y).norm() < 1e-12);
        }
    }

    #[test]
    fn measurements_see_the_gates_queued_before_them() {
        let mut flip = Circuit::new(2, 0);
        flip.x(1).unwrap();
        let mut read = Circuit::new(2, 2);
        read.measure(0, 0).unwrap().measure(1, 1).unwrap();
        let mut s = Session::new(2, 3).unwrap();
        s.apply(&flip).unwrap();
        assert_eq!(s.apply(&read).unwrap(), vec![false, true]);
        s.apply(&flip).unwrap();
        assert!(!s.measure(1).unwrap());
        s.apply(&flip).unwrap();
        s.reset(1).unwrap();
        assert_eq!(s.probability(1).unwrap(), 0.0);
    }

    #[test]
    fn peeks_do_not_collapse_and_measurements_do() {
        let mut plus = Circuit::new(1, 0);
        plus.h(0).unwrap();
        let mut s = Session::new(1, 5).unwrap();
        s.apply(&plus).unwrap();
        let before = s.probabilities().unwrap();
        assert!((s.probability(0).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(s.sample(100).unwrap().len(), 100);
        assert_eq!(s.probabilities().unwrap(), before);
        let outcome = s.measure(0).unwrap();
        assert_eq!(s.probability(0).unwrap(), if outcome { 1.0 } else { 0.0 });
    }

    #[test]
    fn outcomes_follow_the_born_rule_and_repeat_per_seed() {
        // P(1) = sin²(θ/2) = 0.3 for one qubit after Ry(θ).
        let theta = 2.0 * 0.3f64.sqrt().asin();
        let mut ry = Circuit::new(1, 0);
        ry.ry(theta, 0).unwrap();
        let play = |seed: u64| {
            let mut s = Session::new(1, seed).unwrap();
            (0..4000)
                .map(|_| {
                    s.apply(&ry).unwrap();
                    let one = s.measure(0).unwrap();
                    if one {
                        s.reset(0).unwrap();
                    }
                    one
                })
                .collect::<Vec<bool>>()
        };
        let ones = play(11).iter().filter(|&&b| b).count() as f64 / 4000.0;
        // 5 sigma for p = 0.3 at 4000 draws is about 0.036.
        assert!((ones - 0.3).abs() < 0.036, "fraction of ones = {ones}");
        assert_eq!(play(11), play(11));
        assert_ne!(play(11), play(12));
    }

    #[test]
    fn errors_leave_the_session_usable() {
        let mut s = Session::new(2, 0).unwrap();
        let mut x = Circuit::new(2, 0);
        x.x(0).unwrap();
        s.apply(&x).unwrap();
        assert_eq!(
            s.apply(&Circuit::new(3, 0)),
            Err(SimError::CircuitSizeMismatch {
                state: 2,
                circuit: 3
            })
        );
        let mut unbound = Circuit::new(2, 0);
        unbound.rz(Angle::param(0), 1).unwrap();
        assert_eq!(
            s.apply(&unbound),
            Err(SimError::UnboundParameters { count: 1 })
        );
        assert_eq!(
            s.measure(2),
            Err(SimError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            })
        );
        assert!(s.reset(5).is_err() && s.probability(2).is_err());
        assert_eq!(s.probabilities().unwrap(), vec![0.0, 1.0, 0.0, 0.0]);
    }

    fn noisy_gates() -> Circuit {
        let mut c = Circuit::new(2, 0);
        c.ry(1.1, 0)
            .unwrap()
            .cx(0, 1)
            .unwrap()
            .rx(0.7, 1)
            .unwrap()
            .x(0)
            .unwrap();
        c
    }

    fn with_measurements(gates: &Circuit) -> Circuit {
        let mut c = Circuit::new(gates.num_qubits(), gates.num_qubits());
        for op in gates.ops() {
            c.push(op.clone()).unwrap();
        }
        for q in 0..gates.num_qubits() {
            c.measure(q, q).unwrap();
        }
        c
    }

    fn pauli_model() -> NoiseModel {
        NoiseModel::new()
            .with_one_qubit_error(PauliChannel::depolarizing(1, 0.2).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::depolarizing(2, 0.15).unwrap())
            .unwrap()
            .with_readout_error(ReadoutError::new(0.03, 0.08).unwrap())
    }

    fn thermal_model() -> NoiseModel {
        NoiseModel::new()
            .with_one_qubit_kraus(KrausChannel::thermal_relaxation(1.0, 1.2, 0.25).unwrap())
            .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
            .unwrap()
            .with_readout_error(ReadoutError::new(0.02, 0.05).unwrap())
    }

    fn noisy(seed: u64, noise: &NoiseModel) -> Session {
        Session::with_noise(2, seed, SimOptions::default(), noise.clone()).unwrap()
    }

    /// Outcome counts (index `b0 + 2·b1`) of `rounds` game rounds on one noisy session:
    /// queue the gates, then read both qubits with `measure` (or, with `whole`, apply
    /// the circuit with its measurements), then reset.
    fn session_counts(noise: &NoiseModel, rounds: usize, seed: u64, whole: bool) -> [usize; 4] {
        let gates = noisy_gates();
        let measured = with_measurements(&gates);
        let mut s = noisy(seed, noise);
        let mut counts = [0; 4];
        for _ in 0..rounds {
            let bits = if whole {
                s.apply(&measured).unwrap()
            } else {
                s.apply(&gates).unwrap();
                vec![s.measure(0).unwrap(), s.measure(1).unwrap()]
            };
            counts[bits[0] as usize + 2 * bits[1] as usize] += 1;
            s.reset(0).unwrap();
            s.reset(1).unwrap();
        }
        counts
    }

    fn assert_matches_batch(noise: &NoiseModel) {
        const ROUNDS: usize = 20_000;
        let batch =
            crate::run_with_noise(&with_measurements(&noisy_gates()), ROUNDS, 1, noise).unwrap();
        let noiseless = crate::run(&with_measurements(&noisy_gates()), ROUNDS, 1).unwrap();
        let mut moved = 0.0f64;
        for whole in [false, true] {
            let counts = session_counts(noise, ROUNDS, 2, whole);
            for (k, label) in ["00", "01", "10", "11"].iter().enumerate() {
                let b = batch.get(label) as f64 / ROUNDS as f64;
                let s = counts[k] as f64 / ROUNDS as f64;
                let p = (b + s) / 2.0;
                // Difference of two independent frequencies: σ² = 2·p(1 − p) / N.
                let sigma = (2.0 * p * (1.0 - p) / ROUNDS as f64)
                    .sqrt()
                    .max(1.0 / ROUNDS as f64);
                assert!(
                    (s - b).abs() < 5.0 * sigma,
                    "outcome {label} (whole = {whole}): session {s}, batch {b}, 5σ = {}",
                    5.0 * sigma
                );
                moved = moved.max((b - noiseless.get(label) as f64 / ROUNDS as f64).abs());
            }
        }
        // The model must move the distribution well beyond the tolerance, or the test
        // could not tell a noisy session from a noiseless one.
        assert!(
            moved > 0.05,
            "noise moves outcome frequencies by only {moved}"
        );
    }

    #[test]
    fn noisy_session_statistics_match_batch_runs_with_pauli_noise() {
        assert_matches_batch(&pauli_model());
    }

    #[test]
    fn noisy_session_statistics_match_batch_runs_with_thermal_relaxation() {
        assert_matches_batch(&thermal_model());
    }

    #[test]
    fn a_circuit_with_measurements_draws_like_one_backend_shot() {
        let c = with_measurements(&noisy_gates());
        for noise in [pauli_model(), thermal_model()] {
            let backend = StateVectorBackend::default().with_noise(noise.clone());
            for seed in 0..40 {
                let shot = backend.run_shot(&c, &mut SeededRng::new(seed)).unwrap();
                assert_eq!(noisy(seed, &noise).apply(&c).unwrap(), shot, "seed {seed}");
            }
        }
    }

    #[test]
    fn gate_errors_hit_queued_gates_and_measured_circuits() {
        // A certain X after every one-qubit gate undoes each `x`; a certain XX after
        // every two-qubit gate flips both qubits of a `cx`.
        let noise = NoiseModel::new()
            .with_one_qubit_error(PauliChannel::bit_flip(1.0).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::new(&[("XX", 1.0)]).unwrap())
            .unwrap();
        let mut s = noisy(0, &noise);
        let mut x0 = Circuit::new(2, 0);
        x0.x(0).unwrap();
        s.apply(&x0).unwrap();
        assert_eq!(s.probabilities().unwrap(), vec![1.0, 0.0, 0.0, 0.0]);
        let mut read = Circuit::new(2, 1);
        read.x(1).unwrap().measure(1, 0).unwrap();
        assert_eq!(s.apply(&read).unwrap(), vec![false]);
        let mut cx = Circuit::new(2, 0);
        cx.cx(0, 1).unwrap();
        s.apply(&cx).unwrap();
        assert_eq!(s.probabilities().unwrap(), vec![0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn errors_on_measure_and_reset_and_per_qubit_readout_apply_in_sessions() {
        let flip = PauliChannel::bit_flip(1.0).unwrap();
        let noise = NoiseModel::new()
            .with_gate_error(flip.clone(), &["measure"], None)
            .unwrap()
            .with_gate_error(flip, &["reset"], None)
            .unwrap()
            .with_readout_error_on(1, ReadoutError::new(1.0, 1.0).unwrap());
        let sessions = [
            Session::with_noise(2, 3, SimOptions::default(), noise.clone()).unwrap(),
            Session::with_mps(2, 3, MpsOptions::default(), Some(noise.clone())).unwrap(),
            Session::with_density_matrix(2, 3, SimOptions::default(), Some(noise.clone())).unwrap(),
        ];
        for mut s in sessions {
            // The flip before each measurement: |0⟩ reads 1, the state stays |1⟩, and
            // the next measurement flips it back and reads 0.
            assert!(s.measure(0).unwrap());
            assert!(!s.measure(0).unwrap());
            // Qubit 1 reads its bit flipped (per-qubit readout), the state is |1⟩
            // after the flip on `measure`: reported 0.
            assert!(!s.measure(1).unwrap());
            // A reset leaves |1⟩ after its flip.
            s.reset(0).unwrap();
            assert!((s.probability(0).unwrap() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn readout_errors_change_reported_bits_not_the_state() {
        let noise = NoiseModel::new().with_readout_error(ReadoutError::new(1.0, 1.0).unwrap());
        let mut s = noisy(0, &noise);
        let mut x0 = Circuit::new(2, 0);
        x0.x(0).unwrap();
        s.apply(&x0).unwrap();
        assert!(!s.measure(0).unwrap());
        let mut read = Circuit::new(2, 2);
        read.measure(0, 0).unwrap().measure(1, 1).unwrap();
        assert_eq!(s.apply(&read).unwrap(), vec![false, true]);
        assert_eq!(s.probabilities().unwrap(), vec![0.0, 1.0, 0.0, 0.0]);
        // Without gate errors the state is the noiseless one, amplitude for amplitude.
        let gates = layer(2, 0.4);
        let mut quiet = Session::new(2, 0).unwrap();
        let mut s = noisy(0, &noise);
        s.apply(&gates).unwrap();
        quiet.apply(&gates).unwrap();
        assert_eq!(s.amplitudes().unwrap(), quiet.amplitudes().unwrap());
    }

    /// Outcomes and final amplitudes of a short game on `s`.
    fn play_game(s: &mut Session) -> (Vec<bool>, Vec<Complex64>) {
        let gates = layer(3, 0.9);
        let mut read = Circuit::new(3, 2);
        read.h(2)
            .unwrap()
            .measure(2, 1)
            .unwrap()
            .measure(0, 0)
            .unwrap();
        let mut outcomes = Vec::new();
        for round in 0..30 {
            s.apply(&gates).unwrap();
            outcomes.push(s.measure(round % 3).unwrap());
            outcomes.extend(s.apply(&read).unwrap());
            if round % 4 == 0 {
                s.reset(1).unwrap();
            }
        }
        (outcomes, s.amplitudes().unwrap().to_vec())
    }

    #[test]
    fn an_empty_noise_model_changes_nothing() {
        let mut quiet = Session::new(3, 9).unwrap();
        let mut empty =
            Session::with_noise(3, 9, SimOptions::default(), NoiseModel::new()).unwrap();
        assert_eq!(play_game(&mut empty), play_game(&mut quiet));
    }

    #[test]
    fn noisy_sessions_repeat_per_seed() {
        for noise in [pauli_model(), thermal_model()] {
            let play = |seed| {
                let mut s =
                    Session::with_noise(3, seed, SimOptions::default(), noise.clone()).unwrap();
                play_game(&mut s)
            };
            assert_eq!(play(4), play(4));
            assert_ne!(play(4).0, play(5).0);
        }
    }

    #[test]
    fn errors_in_a_noisy_session_draw_nothing() {
        assert_eq!(
            Session::with_noise(31, 0, SimOptions::default(), pauli_model()).unwrap_err(),
            SimError::TooManyQubits {
                requested: 31,
                max: StateVector::HARD_MAX_QUBITS
            }
        );
        for noise in [pauli_model(), thermal_model()] {
            let new = || Session::with_noise(3, 7, SimOptions::default(), noise.clone()).unwrap();
            let mut clean = new();
            let mut s = new();
            assert_eq!(s.noise(), Some(&noise));
            let mut unbound = Circuit::new(3, 1);
            unbound
                .rz(Angle::param(0), 1)
                .unwrap()
                .measure(1, 0)
                .unwrap();
            assert_eq!(
                s.apply(&unbound),
                Err(SimError::UnboundParameters { count: 1 })
            );
            assert!(s.apply(&Circuit::new(2, 0)).is_err());
            assert!(s.measure(3).is_err() && s.reset(3).is_err());
            assert_eq!(play_game(&mut s), play_game(&mut clean));
        }
    }

    #[test]
    fn expectation_peeks_the_current_state() {
        let mut bell = Circuit::new(2, 0);
        bell.h(0).unwrap().cx(0, 1).unwrap();
        let zz = Observable::from_labels(&[("ZZ", 1.0)]).unwrap();
        let mut s = Session::new(2, 0).unwrap();
        s.apply(&bell).unwrap();
        assert!((s.expectation(&zz).unwrap() - 1.0).abs() < 1e-12);
        s.measure(0).unwrap();
        assert!((s.expectation(&zz).unwrap() - 1.0).abs() < 1e-12);
    }

    fn mps(seed: u64, noise: Option<&NoiseModel>) -> Session {
        let exact = MpsOptions {
            truncation_threshold: 0.0,
            ..MpsOptions::default()
        };
        Session::with_mps(3, seed, exact, noise.cloned()).unwrap()
    }

    #[test]
    fn mps_sessions_play_the_game_like_state_vector_sessions() {
        for seed in 0..5 {
            let (sv_out, sv_amps) = play_game(&mut Session::new(3, seed).unwrap());
            let mut m = mps(seed, None);
            let (mps_out, mps_amps) = play_game(&mut m);
            assert_eq!(mps_out, sv_out, "seed {seed}");
            for (a, b) in mps_amps.iter().zip(&sv_amps) {
                assert!((a - b).norm() < 1e-12, "seed {seed}");
            }
            assert_eq!(m.truncation().unwrap().unwrap().truncations, 0);
        }
        assert_eq!(Session::new(2, 0).unwrap().truncation().unwrap(), None);
    }

    #[test]
    fn noisy_mps_sessions_draw_like_one_mps_backend_shot() {
        let gates = noisy_gates();
        let c = with_measurements(&gates);
        for noise in [pauli_model(), thermal_model()] {
            let backend = qcore_sim::MpsBackend::default().with_noise(noise.clone());
            let mut differs = 0;
            for seed in 0..40 {
                let shot = backend.run_shot(&c, &mut SeededRng::new(seed)).unwrap();
                let mut s =
                    Session::with_mps(2, seed, MpsOptions::default(), Some(noise.clone())).unwrap();
                assert_eq!(s.apply(&c).unwrap(), shot, "seed {seed}");
                // Queued gates then `measure` draw in the same order as well.
                let mut q =
                    Session::with_mps(2, seed, MpsOptions::default(), Some(noise.clone())).unwrap();
                q.apply(&gates).unwrap();
                let bits = vec![q.measure(0).unwrap(), q.measure(1).unwrap()];
                differs += usize::from(bits != shot);
            }
            // `measure` reads one qubit per call, so its readout draws interleave
            // differently from a two-clbit circuit; outcomes may differ, but not always.
            assert!(differs < 40);
        }
    }

    #[test]
    fn mps_sessions_hold_many_qubits() {
        let n = 120;
        let mut ghz = Circuit::new(n, 0);
        ghz.h(0).unwrap();
        for q in 0..n - 1 {
            ghz.cx(q, q + 1).unwrap();
        }
        let mut s = Session::with_mps(n, 4, MpsOptions::default(), None).unwrap();
        s.apply(&ghz).unwrap();
        assert!((s.probability(n - 1).unwrap() - 0.5).abs() < 1e-12);
        let zz = format!("Z{}Z", "I".repeat(62));
        let mut small = Session::with_mps(64, 4, MpsOptions::default(), None).unwrap();
        let mut ghz64 = Circuit::new(64, 0);
        ghz64.h(0).unwrap();
        for q in 0..63 {
            ghz64.cx(q, q + 1).unwrap();
        }
        small.apply(&ghz64).unwrap();
        let obs = Observable::from_labels(&[(zz.as_str(), 1.0)]).unwrap();
        assert!((small.expectation(&obs).unwrap() - 1.0).abs() < 1e-12);
        let samples = small.sample(50).unwrap();
        assert!(samples.iter().all(|&i| i == 0 || i == usize::MAX));
        let first = s.measure(60).unwrap();
        for q in (0..n).step_by(17) {
            assert_eq!(s.measure(q).unwrap(), first);
        }
        let report = s.truncation().unwrap().unwrap();
        assert_eq!((report.max_bond, report.truncations), (2, 0));
        assert_eq!(
            s.probabilities(),
            Err(SimError::TooManyQubits {
                requested: n,
                max: 30
            })
        );
        assert_eq!(
            s.sample(1),
            Err(SimError::TooManyQubits {
                requested: n,
                max: 64
            })
        );
    }

    #[test]
    fn mps_samples_follow_the_probabilities() {
        let mut s = mps(6, None);
        let mut tilt = Circuit::new(3, 0);
        tilt.ry(0.4, 0)
            .unwrap()
            .ry(1.1, 2)
            .unwrap()
            .cx(2, 0)
            .unwrap();
        s.apply(&layer(3, 0.45)).unwrap();
        s.apply(&tilt).unwrap();
        let probs = s.probabilities().unwrap();
        let shots = 20_000;
        let mut counts = [0usize; 8];
        for i in s.sample(shots).unwrap() {
            counts[i] += 1;
        }
        for (k, p) in counts.iter().zip(&probs) {
            let f = *k as f64 / shots as f64;
            let sigma = (p * (1.0 - p) / shots as f64).sqrt().max(1e-4);
            assert!((f - p).abs() < 5.0 * sigma, "{f} vs {p}");
        }
        // Sampling does not collapse (moving the orthogonality centre only rounds).
        for (a, b) in s.probabilities().unwrap().iter().zip(&probs) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn failed_mps_runs_leave_the_session_unchanged() {
        let strict = MpsOptions {
            max_bond: Some(1),
            fail_on_truncation: true,
            ..MpsOptions::default()
        };
        let mut h0 = Circuit::new(2, 0);
        h0.h(0).unwrap();
        let mut entangle = Circuit::new(2, 1);
        // The measurement draws before the cx fails, so the generator must be restored.
        entangle.measure(1, 0).unwrap().cx(0, 1).unwrap();
        let mut s = Session::with_mps(2, 9, strict, None).unwrap();
        s.apply(&h0).unwrap();
        let before = s.amplitudes().unwrap().to_vec();
        assert_eq!(
            s.apply(&entangle),
            Err(SimError::TruncationRequired { max_bond: 1 })
        );
        assert_eq!(s.amplitudes().unwrap(), &before[..]);
        // The generator was restored too: the next draw is the one a fresh session makes.
        let mut fresh = Session::with_mps(2, 9, strict, None).unwrap();
        fresh.apply(&h0).unwrap();
        assert_eq!(s.sample(64).unwrap(), fresh.sample(64).unwrap());
        assert_eq!(s.measure(0).unwrap(), fresh.measure(0).unwrap());
        // Queued gates that cannot run stay queued, and every peek reports why.
        let mut cx = Circuit::new(2, 0);
        cx.h(0).unwrap().cx(0, 1).unwrap();
        s.apply(&cx).unwrap();
        assert_eq!(
            s.probability(1),
            Err(SimError::TruncationRequired { max_bond: 1 })
        );
        assert_eq!(
            s.truncation(),
            Err(SimError::TruncationRequired { max_bond: 1 })
        );
    }

    fn dm_session(seed: u64, noise: Option<NoiseModel>) -> Session {
        Session::with_density_matrix(2, seed, SimOptions::default(), noise).unwrap()
    }

    #[test]
    fn density_matrix_sessions_peek_the_exact_noisy_state() {
        for noise in [pauli_model(), thermal_model()] {
            let mut s = dm_session(0, Some(noise.clone()));
            s.apply(&noisy_gates()).unwrap();
            let mut want = qcore_sim::DensityMatrix::from_circuit_with(
                &noisy_gates(),
                Some(&noise),
                SimOptions::default(),
            )
            .unwrap();
            assert_eq!(s.density_matrix().unwrap(), want.matrix());
            assert_eq!(s.probabilities().unwrap(), want.probabilities());
            let zz = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5)]).unwrap();
            assert_eq!(s.expectation(&zz).unwrap(), want.expectation(&zz).unwrap());
            assert_eq!(s.amplitudes(), Err(SimError::MixedState));
            // The batch distribution through the backend, and a pure session's ρ.
            let backend = qcore_sim::DensityMatrixBackend::default().with_noise(noise.clone());
            let counts =
                crate::run_on(&backend, &with_measurements(&noisy_gates()), 2000, 4).unwrap();
            assert_eq!(counts.shots(), 2000);
        }
        let mut pure = Session::new(2, 0).unwrap();
        pure.apply(&noisy_gates()).unwrap();
        let psi = pure.amplitudes().unwrap().to_vec();
        let rho = pure.density_matrix().unwrap();
        // Entry (r, c) = (1, 2) sits at r · 4 + c.
        assert_eq!(rho[6], psi[1] * psi[2].conj());
    }

    #[test]
    fn density_matrix_sessions_match_batch_runs() {
        // Measure-and-reset rounds on one session follow the exact distribution.
        const ROUNDS: usize = 20_000;
        let noise = thermal_model();
        let gates = noisy_gates();
        let mut s = dm_session(3, Some(noise.clone()));
        let mut counts = [0usize; 4];
        for _ in 0..ROUNDS {
            s.apply(&gates).unwrap();
            let b = [s.measure(0).unwrap(), s.measure(1).unwrap()];
            counts[b[0] as usize + 2 * b[1] as usize] += 1;
            s.reset(0).unwrap();
            s.reset(1).unwrap();
        }
        let backend = qcore_sim::DensityMatrixBackend::default().with_noise(noise);
        let batch = crate::run_on(&backend, &with_measurements(&gates), ROUNDS, 1).unwrap();
        for (k, label) in ["00", "01", "10", "11"].iter().enumerate() {
            let b = batch.get(label) as f64 / ROUNDS as f64;
            let f = counts[k] as f64 / ROUNDS as f64;
            let p = (b + f) / 2.0;
            let sigma = (2.0 * p * (1.0 - p) / ROUNDS as f64)
                .sqrt()
                .max(1.0 / ROUNDS as f64);
            assert!((f - b).abs() < 5.0 * sigma, "{label}: {f} vs {b}");
        }
        // Same seed, same calls, same outcomes; a reset draws nothing.
        let play = |seed| {
            let mut s = dm_session(seed, Some(thermal_model()));
            (0..50)
                .map(|_| {
                    s.apply(&gates).unwrap();
                    s.reset(1).unwrap();
                    s.measure(0).unwrap()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(play(8), play(8));
    }
}
