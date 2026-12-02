//! Interactive sessions: apply gates, measure and peek step by step on one state.

use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op};
use qcore_sim::{NoiseModel, SeededRng, SimError, SimOptions, StateVector};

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
///   model's error channel, drawn from the session's generator when the gate runs
///   (Pauli errors one draw per noisy gate in op order, Kraus errors during the run);
/// - the readout error flips the bits that [`Session::measure`] and [`Session::apply`]
///   report (one draw per measured bit), never the state;
/// - resets get no error, as in the backends;
/// - peeks show the current trajectory's pure state, not the average over
///   trajectories, and `sample` draws from it without readout error.
///
/// The same seed, model and sequence of calls still give the same outcomes. A call
/// that returns an error draws nothing.
#[derive(Clone, Debug)]
pub struct Session {
    state: StateVector,
    pending: Circuit,
    rng: SeededRng,
    noise: Option<NoiseModel>,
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
            state: StateVector::zero_with(num_qubits, options)?,
            pending: Circuit::new(num_qubits, 0),
            rng: SeededRng::new(seed),
            noise: None,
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

    pub fn num_qubits(&self) -> usize {
        self.state.num_qubits()
    }

    /// The session's noise model, if it has one.
    pub fn noise(&self) -> Option<&NoiseModel> {
        self.noise.as_ref()
    }

    /// Applies a bound circuit on the session's qubits and returns its classical
    /// register (all `false` when it measures nothing).
    ///
    /// A purely unitary circuit is queued; a circuit with measure or reset runs at
    /// once, after the queue. On error nothing is applied or queued.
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
        if circuit.has_non_unitary() {
            self.flush()?;
            return self.run(circuit);
        }
        for op in circuit.ops() {
            if !matches!(op, Op::Barrier) {
                self.pending
                    .push(op.clone())
                    .expect("a valid op of a circuit on the same register is valid here");
            }
        }
        Ok(vec![false; circuit.num_clbits()])
    }

    /// Measures `qubit` in the Z basis, collapsing the state.
    pub fn measure(&mut self, qubit: usize) -> Result<bool, SimError> {
        self.check(qubit)?;
        self.flush()?;
        if self.noise.is_none() {
            return Ok(self.state.measure(qubit, &mut self.rng));
        }
        let mut read = Circuit::new(self.num_qubits(), 1);
        read.measure(qubit, 0)
            .expect("the qubit was checked and clbit 0 exists");
        Ok(self.run(&read)?[0])
    }

    /// Resets `qubit` to |0⟩ (measure, then flip on 1).
    pub fn reset(&mut self, qubit: usize) -> Result<(), SimError> {
        self.check(qubit)?;
        self.flush()?;
        self.state.reset(qubit, &mut self.rng);
        Ok(())
    }

    /// Probability of each basis state, without collapsing.
    pub fn probabilities(&mut self) -> Result<Vec<f64>, SimError> {
        self.flush()?;
        Ok(self.state.probabilities())
    }

    /// The state's amplitudes (qubit `q` is bit `q` of the index), without collapsing.
    pub fn amplitudes(&mut self) -> Result<&[Complex64], SimError> {
        self.flush()?;
        Ok(self.state.amplitudes())
    }

    /// Probability that measuring `qubit` would give 1, without collapsing.
    pub fn probability(&mut self, qubit: usize) -> Result<f64, SimError> {
        self.check(qubit)?;
        self.flush()?;
        let bit = 1usize << qubit;
        Ok(self
            .state
            .amplitudes()
            .iter()
            .enumerate()
            .filter(|(i, _)| i & bit != 0)
            .map(|(_, a)| a.norm_sqr())
            .sum())
    }

    /// Exact `⟨ψ|O|ψ⟩`, without collapsing.
    pub fn expectation(&mut self, observable: &Observable) -> Result<f64, SimError> {
        self.flush()?;
        self.state.expectation(observable)
    }

    /// Draws `shots` basis-state indices from the current state without collapsing it,
    /// one draw from the session's generator per shot.
    pub fn sample(&mut self, shots: usize) -> Result<Vec<usize>, SimError> {
        self.flush()?;
        Ok(self.state.sample(shots, &mut self.rng))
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
        self.run(&pending).map(|_| ())
    }

    /// Runs a bound circuit of the session's size on the state, with the noise model's
    /// errors when there is one.
    fn run(&mut self, circuit: &Circuit) -> Result<Vec<bool>, SimError> {
        match &self.noise {
            Some(noise) => self
                .state
                .run_circuit_with_noise(circuit, noise, &mut self.rng),
            None => self.state.run_circuit(circuit, &mut self.rng),
        }
    }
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
}
