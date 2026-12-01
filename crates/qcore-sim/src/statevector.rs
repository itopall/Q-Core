//! Dense state-vector simulation.

use crate::gates::{self, Mat2};
use crate::rng::RandomSource;
use crate::SimError;
use num_complex::Complex64;
use qcore_ir::{Circuit, Observable, Op, Qubit};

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
#[derive(Clone, Debug, PartialEq)]
pub struct StateVector {
    num_qubits: usize,
    amps: Vec<Complex64>,
}

impl StateVector {
    /// Largest register this type will allocate (2^30 amplitudes ≈ 16 GiB).
    pub const HARD_MAX_QUBITS: usize = 30;

    /// The all-zero state |0…0⟩.
    pub fn zero(num_qubits: usize) -> Result<Self, SimError> {
        if num_qubits > Self::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: Self::HARD_MAX_QUBITS,
            });
        }
        let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << num_qubits];
        amps[0] = Complex64::new(1.0, 0.0);
        Ok(Self { num_qubits, amps })
    }

    /// Final state of a bound circuit that holds only unitary operations.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, SimError> {
        if circuit.has_non_unitary() {
            return Err(SimError::NonUnitaryCircuit);
        }
        check_bound(circuit)?;
        let mut sv = Self::zero(circuit.num_qubits())?;
        for op in circuit.ops() {
            sv.apply_unitary(op)?;
        }
        Ok(sv)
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

    /// Probability of each basis state.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amps.iter().map(|a| a.norm_sqr()).collect()
    }

    /// Sum of |amplitude|²; stays 1 up to rounding.
    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    pub fn apply_1q(&mut self, m: &Mat2, q: Qubit) {
        let bit = 1usize << q;
        for i in 0..self.amps.len() {
            if i & bit == 0 {
                let j = i | bit;
                let (a, b) = (self.amps[i], self.amps[j]);
                self.amps[i] = m[0][0] * a + m[0][1] * b;
                self.amps[j] = m[1][0] * a + m[1][1] * b;
            }
        }
    }

    pub fn apply_cx(&mut self, control: Qubit, target: Qubit) {
        let (c, t) = (1usize << control, 1usize << target);
        for i in 0..self.amps.len() {
            if i & c != 0 && i & t == 0 {
                self.amps.swap(i, i | t);
            }
        }
    }

    pub fn apply_cz(&mut self, a: Qubit, b: Qubit) {
        let mask = (1usize << a) | (1usize << b);
        for (i, amp) in self.amps.iter_mut().enumerate() {
            if i & mask == mask {
                *amp = -*amp;
            }
        }
    }

    pub fn apply_swap(&mut self, a: Qubit, b: Qubit) {
        let (ba, bb) = (1usize << a, 1usize << b);
        for i in 0..self.amps.len() {
            if i & ba != 0 && i & bb == 0 {
                self.amps.swap(i, i ^ ba ^ bb);
            }
        }
    }

    /// Multiplies every amplitude whose `qubits` are all 1 by `e^{iλ}`.
    pub fn apply_mcp(&mut self, qubits: &[Qubit], lambda: f64) {
        let mask = qubits.iter().fold(0usize, |m, &q| m | (1usize << q));
        // λ = π (multi-controlled Z) negates exactly; e^{iπ} would leave a 1e-16 imaginary residue.
        let exact_z = lambda == std::f64::consts::PI;
        let phase = Complex64::from_polar(1.0, lambda);
        for (i, amp) in self.amps.iter_mut().enumerate() {
            if i & mask == mask {
                *amp = if exact_z { -*amp } else { *amp * phase };
            }
        }
    }

    /// Pauli X on `q`.
    pub fn apply_x(&mut self, q: Qubit) {
        let bit = 1usize << q;
        for i in 0..self.amps.len() {
            if i & bit == 0 {
                self.amps.swap(i, i | bit);
            }
        }
    }

    /// Applies a unitary op; measure, reset and barrier are no-ops here.
    fn apply_unitary(&mut self, op: &Op) -> Result<(), SimError> {
        match *op {
            Op::Mcp { ref qubits, lambda } => {
                let lambda = lambda
                    .value()
                    .ok_or(SimError::UnboundParameters { count: 1 })?;
                self.apply_mcp(qubits, lambda);
            }
            Op::Gate { gate, target } => self.apply_1q(&gates::matrix(gate)?, target),
            Op::Cx { control, target } => self.apply_cx(control, target),
            Op::Cz { a, b } => self.apply_cz(a, b),
            Op::Swap { a, b } => self.apply_swap(a, b),
            Op::Measure { .. } | Op::Reset { .. } | Op::Barrier => {}
        }
        Ok(())
    }

    /// Projective Z-basis measurement of `q`; collapses the state and returns the outcome.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        let bit = 1usize << q;
        let (mut p0, mut p1) = (0.0, 0.0);
        for (i, a) in self.amps.iter().enumerate() {
            if i & bit == 0 {
                p0 += a.norm_sqr();
            } else {
                p1 += a.norm_sqr();
            }
        }
        // Scaling r by the total keeps the choice valid even if rounding drifted the norm.
        let outcome = rng.next_f64() * (p0 + p1) < p1;
        let scale = 1.0 / if outcome { p1 } else { p0 }.sqrt();
        for (i, a) in self.amps.iter_mut().enumerate() {
            if (i & bit != 0) == outcome {
                *a *= scale;
            } else {
                *a = Complex64::new(0.0, 0.0);
            }
        }
        outcome
    }

    /// Resets `q` to |0⟩ (measure, then flip on outcome 1).
    pub fn reset(&mut self, q: Qubit, rng: &mut dyn RandomSource) {
        if self.measure(q, rng) {
            self.apply_x(q);
        }
    }

    /// Runs every op of a bound `circuit` on this state, writing measurements into `clbits`.
    pub(crate) fn run_ops(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
    ) -> Result<(), SimError> {
        check_bound(circuit)?;
        for op in circuit.ops() {
            match *op {
                Op::Measure { qubit, clbit } => clbits[clbit] = self.measure(qubit, rng),
                Op::Reset { qubit } => self.reset(qubit, rng),
                _ => self.apply_unitary(op)?,
            }
        }
        Ok(())
    }
}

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
