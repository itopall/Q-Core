//! The stabilizer backend against the state-vector backend on random Clifford circuits:
//! exact Pauli expectation values, measured distributions, noise and errors.

use qcore_ir::{Angle, Circuit, Observable, Op};
use qcore_sim::{
    Backend, KrausChannel, NoiseModel, PauliChannel, RandomSource, SeededRng, SimError,
    StabilizerBackend, StabilizerState, StateVector, StateVectorBackend,
};
use std::f64::consts::FRAC_PI_2;

/// A random Clifford circuit on `n` qubits with `len` ops from every supported form.
fn random_clifford(n: usize, len: usize, rng: &mut SeededRng) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut pick = |k: usize| (rng.next_f64() * k as f64) as usize;
    for _ in 0..len {
        let q = pick(n);
        let quarter = (pick(8) as f64 - 4.0) * FRAC_PI_2;
        let kind = if n > 1 { pick(16) } else { pick(11) };
        let other = (q + 1 + pick(n.max(2) - 1)) % n;
        match kind {
            0 => c.h(q),
            1 => c.s(q),
            2 => c.push(Op::Gate {
                gate: qcore_ir::Gate::Sdg,
                target: q,
            }),
            3 => c.x(q),
            4 => c.y(q),
            5 => c.z(q),
            6 => c.rz(quarter, q),
            7 => c.rx(quarter, q),
            8 => c.ry(quarter, q),
            9 => c.p(quarter, q),
            10 => c.push(Op::Gate {
                gate: qcore_ir::Gate::I,
                target: q,
            }),
            11 => c.cx(q, other),
            12 => c.cz(q, other),
            13 => c.swap(q, other),
            14 => c.cp(std::f64::consts::PI, q, other),
            _ => c.cp(0.0, q, other),
        }
        .unwrap();
    }
    c
}

fn labels(n: usize) -> Vec<String> {
    (0..4usize.pow(n as u32))
        .map(|k| {
            (0..n)
                .rev()
                .map(|q| ['I', 'X', 'Y', 'Z'][(k >> (2 * q)) & 3])
                .collect()
        })
        .collect()
}

#[test]
fn every_pauli_expectation_matches_the_state_vector() {
    let mut rng = SeededRng::new(17);
    let mut nonzero = 0;
    for trial in 0..60 {
        let n = 1 + trial % 4;
        let c = random_clifford(n, 6 + 4 * n, &mut rng);
        let sv = StateVector::from_circuit(&c).unwrap();
        let mut st = StabilizerState::zero(n);
        st.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        for label in labels(n) {
            let want = sv
                .expectation(&Observable::from_labels(&[(&label, 1.0)]).unwrap())
                .unwrap();
            let got = st.expectation(&label).unwrap();
            assert!(
                (f64::from(got) - want).abs() < 1e-9,
                "trial {trial}, {label}: {got} vs {want}"
            );
            nonzero += usize::from(got != 0);
        }
    }
    // Each n-qubit stabilizer state has exactly 2^n Paulis with value ±1:
    // 15 trials each of n = 1..4 give 15 · (2 + 4 + 8 + 16).
    assert_eq!(nonzero, 450);
}

#[test]
fn larger_circuits_agree_on_random_and_stabilizer_paulis() {
    let mut rng = SeededRng::new(5);
    for n in [6, 8] {
        let c = random_clifford(n, 80, &mut rng);
        let sv = StateVector::from_circuit(&c).unwrap();
        let mut st = StabilizerState::zero(n);
        st.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        let all = labels(n);
        for k in 0..400 {
            let label = &all[(k * 7919 + 13) % all.len()];
            let want = sv
                .expectation(&Observable::from_labels(&[(label, 1.0)]).unwrap())
                .unwrap();
            assert!(
                (f64::from(st.expectation(label).unwrap()) - want).abs() < 1e-9,
                "{label}"
            );
        }
    }
}

#[test]
fn measured_counts_match_state_vector_probabilities() {
    let mut rng = SeededRng::new(23);
    for _ in 0..4 {
        let n = 5;
        let unitary = random_clifford(n, 30, &mut rng);
        let probs = StateVector::from_circuit(&unitary).unwrap().probabilities();
        let mut c = Circuit::new(n, n);
        for op in unitary.ops() {
            c.push(op.clone()).unwrap();
        }
        c.measure_all().unwrap();
        let shots = 20_000;
        let mut seen = vec![0usize; 1 << n];
        StabilizerBackend::default()
            .run_shots(&c, shots, &mut SeededRng::new(9), &mut |bits| {
                seen[(0..n).fold(0, |s, q| s | usize::from(bits[q]) << q)] += 1;
            })
            .unwrap();
        for (state, (&k, &p)) in seen.iter().zip(&probs).enumerate() {
            let f = k as f64 / shots as f64;
            let sigma = (p * (1.0 - p) / shots as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * sigma + 1e-12,
                "state {state}: {f} vs {p}"
            );
        }
    }
}

#[test]
fn ghz_on_a_thousand_qubits() {
    let n = 1000;
    let mut c = Circuit::new(n, n);
    c.h(0).unwrap();
    for q in 1..n {
        c.cx(q - 1, q).unwrap();
    }
    let mut st = StabilizerState::zero(n);
    st.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
    assert_eq!(st.expectation(&"X".repeat(n)), Some(1));
    assert_eq!(st.expectation(&format!("{}ZZ", "I".repeat(n - 2))), Some(1));
    assert_eq!(st.expectation(&format!("{}Z", "I".repeat(n - 1))), Some(0));
    c.measure_all().unwrap();
    let mut outcomes = Vec::new();
    StabilizerBackend::default()
        .run_shots(&c, 40, &mut SeededRng::new(1), &mut |bits| {
            assert!(bits.iter().all(|&b| b == bits[0]), "GHZ bits disagree");
            outcomes.push(bits[0]);
        })
        .unwrap();
    assert!(outcomes.contains(&true) && outcomes.contains(&false));
}

#[test]
fn mid_circuit_measurement_and_reset() {
    let mut c = Circuit::new(2, 3);
    c.h(0).unwrap().cx(0, 1).unwrap().measure(0, 0).unwrap();
    c.reset(0)
        .unwrap()
        .measure(0, 1)
        .unwrap()
        .measure(1, 2)
        .unwrap();
    let backend = StabilizerBackend::default();
    let mut rng = SeededRng::new(4);
    for _ in 0..200 {
        let bits = backend.run_shot(&c, &mut rng).unwrap();
        assert!(!bits[1], "reset gives 0");
        assert_eq!(bits[0], bits[2], "Bell partners agree");
    }
}

#[test]
fn random_outcomes_take_one_draw_and_determined_ones_none() {
    let mut plus = StabilizerState::zero(2);
    let mut h = Circuit::new(2, 0);
    h.h(0).unwrap();
    plus.run_circuit(&h, &mut SeededRng::new(0)).unwrap();
    let mut rng = SeededRng::new(3);
    let first = plus.measure(0, &mut rng);
    assert_eq!(
        plus.measure(0, &mut rng),
        first,
        "a repeated measurement repeats"
    );
    assert!(!plus.measure(1, &mut rng), "|0⟩ measures 0");
    let mut fresh = SeededRng::new(3);
    fresh.next_f64();
    assert_eq!(rng.next_f64(), fresh.next_f64(), "one draw in total");
}

#[test]
fn non_clifford_ops_and_kraus_noise_are_rejected() {
    let backend = StabilizerBackend::default();
    let mut rng = SeededRng::new(0);
    let mut t = Circuit::new(2, 0);
    t.h(0).unwrap().t(1).unwrap();
    assert_eq!(
        backend.run_shot(&t, &mut rng),
        Err(SimError::NotClifford { index: 1 })
    );
    let mut rz = Circuit::new(1, 0);
    rz.rz(0.3, 0).unwrap();
    assert_eq!(
        backend.run_shot(&rz, &mut rng),
        Err(SimError::NotClifford { index: 0 })
    );
    let mut cp = Circuit::new(2, 0);
    cp.cx(0, 1).unwrap().cp(FRAC_PI_2, 0, 1).unwrap();
    assert_eq!(
        backend.run_shot(&cp, &mut rng),
        Err(SimError::NotClifford { index: 1 })
    );
    let mut unbound = Circuit::new(1, 0);
    unbound.rz(Angle::param(0), 0).unwrap();
    assert!(matches!(
        backend.run_shot(&unbound, &mut rng),
        Err(SimError::UnboundParameters { .. })
    ));
    let kraus =
        NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap());
    let mut ok = Circuit::new(1, 1);
    ok.h(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(
        backend.clone().with_noise(kraus).run_shot(&ok, &mut rng),
        Err(SimError::UnsupportedNoise)
    );
    let mut big = Circuit::new(3, 0);
    big.h(2).unwrap();
    assert!(matches!(
        StabilizerBackend::with_max_qubits(2).run_shot(&big, &mut rng),
        Err(SimError::TooManyQubits { .. })
    ));
}

#[test]
fn pauli_noise_matches_the_noisy_state_vector() {
    let mut rng = SeededRng::new(31);
    let unitary = random_clifford(3, 15, &mut rng);
    let mut c = Circuit::new(3, 3);
    for op in unitary.ops() {
        c.push(op.clone()).unwrap();
    }
    c.measure_all().unwrap();
    let noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.05).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.08).unwrap())
        .unwrap()
        .with_readout_error(qcore_sim::ReadoutError::new(0.02, 0.04).unwrap());
    let shots = 20_000;
    let count = |backend: &dyn Backend, seed| {
        let mut seen = vec![0usize; 8];
        backend
            .run_shots(&c, shots, &mut SeededRng::new(seed), &mut |bits| {
                seen[(0..3).fold(0, |s, q| s | usize::from(bits[q]) << q)] += 1;
            })
            .unwrap();
        seen
    };
    let a = count(&StabilizerBackend::default().with_noise(noise.clone()), 1);
    let b = count(&StateVectorBackend::default().with_noise(noise), 2);
    for (state, (&x, &y)) in a.iter().zip(&b).enumerate() {
        let (fa, fb) = (x as f64 / shots as f64, y as f64 / shots as f64);
        let p = (fa + fb) / 2.0;
        let bound = 6.0 * (2.0 * p * (1.0 - p) / shots as f64).sqrt() + 1e-12;
        assert!((fa - fb).abs() <= bound, "state {state}: {fa} vs {fb}");
    }
}

/// A generator that always returns the same number, to force a measurement outcome
/// on the state vector: `StateVector::measure` gives 1 for 0.0 (if P(1) > 0) and 0
/// for a value just below 1 (if P(0) > 0).
struct Fixed(f64);

impl RandomSource for Fixed {
    fn next_f64(&mut self) -> f64 {
        self.0
    }
}

#[test]
fn states_after_measurements_match_the_projected_state_vector() {
    let mut rng = SeededRng::new(41);
    for trial in 0..40 {
        let n = 2 + trial % 3;
        let c = random_clifford(n, 10 + 5 * n, &mut rng);
        let mut sv = StateVector::from_circuit(&c).unwrap();
        let mut st = StabilizerState::zero(n);
        st.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        let mut outcomes = SeededRng::new(trial as u64);
        for q in (0..n).rev().step_by(2).chain([0]) {
            let m = st.measure(q, &mut outcomes);
            let forced = if m { 0.0 } else { 1.0 - 1e-12 };
            assert_eq!(
                sv.measure(q, &mut Fixed(forced)),
                m,
                "trial {trial}: impossible outcome"
            );
            for label in labels(n) {
                let want = sv
                    .expectation(&Observable::from_labels(&[(&label, 1.0)]).unwrap())
                    .unwrap();
                let got = st.expectation(&label).unwrap();
                assert!(
                    (f64::from(got) - want).abs() < 1e-9,
                    "trial {trial}, after measuring {q}: {label}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn shuffled_partial_and_repeated_terminal_measurements_match_the_state_vector() {
    // Qubits 5, 2, 0, 3 into clbits 0..4, then qubit 2 again into clbit 4 (qubits 1
    // and 4 unmeasured): the marginal of the measured qubits, with the repeat equal.
    let order = [5, 2, 0, 3];
    let mut rng = SeededRng::new(41);
    for _ in 0..4 {
        let n = 6;
        let unitary = random_clifford(n, 40, &mut rng);
        let probs = StateVector::from_circuit(&unitary).unwrap().probabilities();
        let mut c = Circuit::new(n, order.len() + 1);
        for op in unitary.ops() {
            c.push(op.clone()).unwrap();
        }
        for (clbit, &q) in order.iter().enumerate() {
            c.measure(q, clbit).unwrap();
        }
        c.measure(2, order.len()).unwrap();
        let mut want = vec![0.0; 1 << order.len()];
        for (index, p) in probs.iter().enumerate() {
            let key = (0..order.len()).fold(0, |s, k| s | ((index >> order[k]) & 1) << k);
            want[key] += p;
        }
        let shots = 20_000;
        let mut seen = vec![0usize; 1 << order.len()];
        StabilizerBackend::default()
            .run_shots(&c, shots, &mut SeededRng::new(8), &mut |bits| {
                assert_eq!(bits[order.len()], bits[1], "a repeated measurement repeats");
                seen[(0..order.len()).fold(0, |s, k| s | usize::from(bits[k]) << k)] += 1;
            })
            .unwrap();
        for (key, (&k, &p)) in seen.iter().zip(&want).enumerate() {
            let f = k as f64 / shots as f64;
            let sigma = (p * (1.0 - p) / shots as f64).sqrt();
            assert!(
                (f - p).abs() <= 5.0 * sigma + 1e-12,
                "key {key}: {f} vs {p}"
            );
        }
    }
}
