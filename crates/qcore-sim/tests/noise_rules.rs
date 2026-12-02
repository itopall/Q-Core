//! Noise rules per gate name and qubits, two-qubit Kraus channels, and the rule that
//! models with only Pauli channels keep their counts per seed (#39, #66).

use num_complex::Complex64;
use qcore_ir::Circuit;
use qcore_sim::{
    Backend, KrausChannel, MpsBackend, NoiseError, NoiseModel, PauliChannel, ReadoutError,
    SeededRng, SimError, StabilizerBackend, StateVectorBackend, TwoQubitKrausChannel,
};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn histogram(backend: &dyn Backend, c: &Circuit, shots: usize, seed: u64) -> Vec<usize> {
    let mut h = vec![0usize; 1 << c.num_clbits()];
    let mut rng = SeededRng::new(seed);
    backend
        .run_shots(c, shots, &mut rng, &mut |bits| {
            h[bits
                .iter()
                .enumerate()
                .map(|(i, &x)| usize::from(x) << i)
                .sum::<usize>()] += 1
        })
        .unwrap();
    h
}

fn backends(model: &NoiseModel) -> [(&'static str, Box<dyn Backend>); 2] {
    [
        (
            "statevector",
            Box::new(StateVectorBackend::default().with_noise(model.clone())),
        ),
        (
            "mps",
            Box::new(MpsBackend::default().with_noise(model.clone())),
        ),
    ]
}

fn pauli_circuit() -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.h(0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .s(1)
        .unwrap()
        .cx(1, 2)
        .unwrap();
    c.h(2).unwrap().cz(0, 2).unwrap().measure_all().unwrap();
    c
}

#[test]
fn pauli_only_counts_per_seed_match_the_previous_release() {
    // Counts from the code before #66 (v0.1.0's noise module), seed 39, 2000 shots.
    let one = PauliChannel::new(&[("X", 0.03), ("Y", 0.02), ("Z", 0.05)]).unwrap();
    let two = PauliChannel::depolarizing(2, 0.08).unwrap();
    let readout = ReadoutError::new(0.02, 0.04).unwrap();
    let slots = NoiseModel::new()
        .with_one_qubit_error(one.clone())
        .unwrap()
        .with_two_qubit_error(two.clone())
        .unwrap()
        .with_readout_error(readout);
    // The same errors as rules for every gate: the same draws, so the same counts.
    let rules = NoiseModel::new()
        .with_gate_error(one, &[], None)
        .unwrap()
        .with_gate_error(two, &[], None)
        .unwrap()
        .with_readout_error(readout);
    let c = pauli_circuit();
    let want_sv = vec![443, 98, 100, 409, 375, 80, 104, 391];
    let want_stab = vec![430, 92, 91, 418, 398, 81, 108, 382];
    for model in [&slots, &rules] {
        let sv = StateVectorBackend::default().with_noise(model.clone());
        let stab = StabilizerBackend::default().with_noise(model.clone());
        let mps = MpsBackend::default().with_noise(model.clone());
        assert_eq!(histogram(&sv, &c, 2000, 39), want_sv);
        assert_eq!(histogram(&stab, &c, 2000, 39), want_stab);
        assert_eq!(histogram(&mps, &c, 2000, 39), want_sv);
    }
}

/// `x` on both qubits, then measure: "11" without errors.
fn flip_both() -> Circuit {
    let mut c = Circuit::new(2, 2);
    c.x(0).unwrap().x(1).unwrap().measure_all().unwrap();
    c
}

fn outcome(model: &NoiseModel, c: &Circuit) -> usize {
    let h = histogram(
        &StateVectorBackend::default().with_noise(model.clone()),
        c,
        20,
        1,
    );
    let seen: Vec<usize> = (0..h.len()).filter(|&i| h[i] > 0).collect();
    assert_eq!(seen.len(), 1, "deterministic model, got {h:?}");
    seen[0]
}

#[test]
fn rules_pick_by_qubits_then_gate_then_slot_and_the_last_one_wins() {
    let flip = PauliChannel::bit_flip(1.0).unwrap();
    let phase = PauliChannel::phase_flip(1.0).unwrap();
    let c = flip_both();
    // The all-gate slot flips both qubits back.
    let slot = NoiseModel::new()
        .with_one_qubit_error(flip.clone())
        .unwrap();
    assert_eq!(outcome(&slot, &c), 0b00);
    // A rule for `x` (Z: no visible effect) replaces the slot on both qubits.
    let named = slot
        .clone()
        .with_gate_error(phase.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&named, &c), 0b11);
    // A rule for `x` on qubit 1 beats it there, even though it was added first.
    let local_first = slot
        .clone()
        .with_gate_error(flip.clone(), &["x"], Some(&[1]))
        .unwrap()
        .with_gate_error(phase.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&local_first, &c), 0b01);
    // Among rules of the same kind, the last one wins.
    let later = local_first
        .with_gate_error(phase.clone(), &[], Some(&[1]))
        .unwrap();
    assert_eq!(outcome(&later, &c), 0b11);
    // Gates a rule does not name keep the slot: h, X, h, X takes |0⟩ to |1⟩ (the first
    // X leaves |+⟩ alone), where `h h` without errors would give 0.
    let mut hh = Circuit::new(1, 1);
    hh.h(0).unwrap().h(0).unwrap().measure(0, 0).unwrap();
    let only_x = slot.with_gate_error(phase, &["x"], None).unwrap();
    assert_eq!(outcome(&only_x, &hh), 0b1);
    // Two-qubit rules follow the op's qubit order.
    let mut cx = Circuit::new(2, 2);
    cx.cx(0, 1).unwrap().measure_all().unwrap();
    let mut cx_rev = Circuit::new(2, 2);
    cx_rev.cx(1, 0).unwrap().measure_all().unwrap();
    let on_first = NoiseModel::new()
        .with_gate_error(
            PauliChannel::new(&[("IX", 1.0)]).unwrap(),
            &["cx"],
            Some(&[0, 1]),
        )
        .unwrap();
    assert_eq!(outcome(&on_first, &cx), 0b01);
    assert_eq!(
        outcome(&on_first, &cx_rev),
        0b00,
        "qubits (1, 0) do not match"
    );
}

#[test]
fn invalid_rules_are_errors() {
    let one = PauliChannel::bit_flip(0.1).unwrap();
    let m = NoiseModel::new();
    assert_eq!(
        m.clone().with_gate_error(one.clone(), &["ccx"], None),
        Err(NoiseError::UnknownGate { name: "ccx".into() })
    );
    assert_eq!(
        m.clone().with_gate_error(one.clone(), &["cx"], None),
        Err(NoiseError::WrongChannelSize {
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        m.clone()
            .with_gate_error(one.clone(), &["x"], Some(&[0, 1])),
        Err(NoiseError::InvalidQubits {
            qubits: vec![0, 1],
            expected: 1
        })
    );
    let two = PauliChannel::depolarizing(2, 0.1).unwrap();
    assert_eq!(
        m.with_gate_error(two, &[], Some(&[3, 3])),
        Err(NoiseError::InvalidQubits {
            qubits: vec![3, 3],
            expected: 2
        })
    );
}

/// `√g |00⟩⟨11|` and `diag(1, 1, 1, √(1 − g))`: |11⟩ decays to |00⟩ with probability g.
fn correlated_decay(g: f64) -> TwoQubitKrausChannel {
    let mut k0 = [[ZERO; 4]; 4];
    for (i, row) in k0.iter_mut().enumerate() {
        row[i] = if i == 3 {
            Complex64::new((1.0 - g).sqrt(), 0.0)
        } else {
            ONE
        };
    }
    let mut k1 = [[ZERO; 4]; 4];
    k1[0][3] = Complex64::new(g.sqrt(), 0.0);
    TwoQubitKrausChannel::new(vec![k0, k1]).unwrap()
}

fn assert_within_5_sigma(h: &[usize], index: usize, p: f64, what: &str) {
    let shots: usize = h.iter().sum();
    let f = h[index] as f64 / shots as f64;
    let sigma = (p * (1.0 - p) / shots as f64).sqrt();
    assert!(
        (f - p).abs() <= 5.0 * sigma + 1e-12,
        "{what}: frequency {f} vs {p} (5σ = {})",
        5.0 * sigma
    );
}

#[test]
fn two_qubit_kraus_matches_analytic_probabilities_on_near_and_far_qubits() {
    let g = 0.3;
    let model = NoiseModel::new()
        .with_gate_error(correlated_decay(g), &["cx"], None)
        .unwrap();
    // Bell pairs on (0, 1), (0, 3) and (3, 0) of four qubits: P(both 1) = (1 − g) / 2.
    for (a, b) in [(0, 1), (0, 3), (3, 0), (2, 1)] {
        let mut c = Circuit::new(4, 2);
        c.h(a).unwrap().cx(a, b).unwrap();
        c.measure(a, 0).unwrap().measure(b, 1).unwrap();
        for (name, backend) in backends(&model) {
            let h = histogram(backend.as_ref(), &c, 20_000, 7);
            assert_eq!(h[0b01] + h[0b10], 0, "{name} ({a}, {b})");
            assert_within_5_sigma(&h, 0b11, (1.0 - g) / 2.0, name);
        }
    }
}

#[test]
fn two_qubit_kraus_follows_the_gate_qubit_order() {
    // Amplitude damping on the gate's first qubit only.
    let g = 0.4;
    let identity = KrausChannel::new(vec![[[ONE, ZERO], [ZERO, ONE]]]).unwrap();
    let first_decays =
        TwoQubitKrausChannel::product(&KrausChannel::amplitude_damping(g).unwrap(), &identity);
    let model = NoiseModel::new()
        .with_gate_error(first_decays, &["cz"], None)
        .unwrap();
    for (a, b) in [(0, 2), (2, 0)] {
        let mut c = Circuit::new(3, 2);
        c.x(a).unwrap().x(b).unwrap().cz(a, b).unwrap();
        c.measure(a, 0).unwrap().measure(b, 1).unwrap();
        for (name, backend) in backends(&model) {
            let h = histogram(backend.as_ref(), &c, 20_000, 8);
            // Only the cz's first qubit (clbit 0) can decay.
            assert_eq!(h[0b01] + h[0b00], 0, "{name} ({a}, {b}): {h:?}");
            assert_within_5_sigma(&h, 0b10, g, name);
        }
    }
}

#[test]
fn invalid_two_qubit_kraus_and_kraus_on_stabilizer_are_rejected() {
    let a = KrausChannel::thermal_relaxation(50.0, 30.0, 4.0).unwrap();
    let b = KrausChannel::amplitude_damping(0.2).unwrap();
    let p = TwoQubitKrausChannel::product(&a, &b);
    assert!(matches!(
        TwoQubitKrausChannel::new(vec![[[ONE; 4]; 4]]),
        Err(NoiseError::NotTracePreserving { .. })
    ));
    let model = NoiseModel::new().with_gate_error(p, &["cx"], None).unwrap();
    let mut c = Circuit::new(2, 2);
    c.cx(0, 1).unwrap().measure_all().unwrap();
    let mut rng = SeededRng::new(0);
    assert_eq!(
        StabilizerBackend::default()
            .with_noise(model)
            .run_shots(&c, 1, &mut rng, &mut |_| {}),
        Err(SimError::UnsupportedNoise)
    );
}

#[test]
fn excited_state_population_sets_the_equilibrium() {
    // After a time much longer than T1 every state relaxes to P(1) = p1.
    let p1 = 0.25;
    let k =
        KrausChannel::thermal_relaxation_with_excited_population(10.0, 15.0, 400.0, p1).unwrap();
    let model = NoiseModel::new().with_one_qubit_kraus(k);
    for prepare_one in [false, true] {
        let mut c = Circuit::new(1, 1);
        if prepare_one {
            c.x(0).unwrap();
        } else {
            c.h(0).unwrap();
        }
        c.measure(0, 0).unwrap();
        for (name, backend) in backends(&model) {
            let h = histogram(backend.as_ref(), &c, 20_000, 9);
            assert_within_5_sigma(&h, 1, p1, name);
        }
    }
    // p1 = 0 is the old constructor, operator for operator.
    assert_eq!(
        KrausChannel::thermal_relaxation_with_excited_population(50.0, 30.0, 5.0, 0.0),
        KrausChannel::thermal_relaxation(50.0, 30.0, 5.0)
    );
    assert!(matches!(
        KrausChannel::thermal_relaxation_with_excited_population(50.0, 30.0, 5.0, 1.5),
        Err(NoiseError::InvalidProbability { .. })
    ));
}
