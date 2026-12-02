//! Interactive sessions: apply gates, measure and peek step by step on one state.

use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op};
use qcore_sim::{SeededRng, SimError, SimOptions, StateVector};

/// A live quantum state that a program drives step by step, e.g. a game.
///
/// Unitary gates passed to [`Session::apply`] are queued and run together at the next
/// call that needs the state (a measurement, a reset or a peek), so gates from several
/// calls can fuse. Peeks never collapse the state. All randomness comes from the
/// session's seeded generator: the same seed and the same sequence of calls give the
/// same outcomes for a given Q-Core version and `SimOptions`. Where the queue is
/// flushed can change results by floating-point rounding only.
#[derive(Clone, Debug)]
pub struct Session {
    state: StateVector,
    pending: Circuit,
    rng: SeededRng,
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
        })
    }

    pub fn num_qubits(&self) -> usize {
        self.state.num_qubits()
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
            return self.state.run_circuit(circuit, &mut self.rng);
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
        Ok(self.state.measure(qubit, &mut self.rng))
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
        self.state.run_circuit(&pending, &mut self.rng).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_ir::Angle;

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
