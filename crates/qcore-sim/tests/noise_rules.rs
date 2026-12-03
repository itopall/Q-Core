//! Noise rules per gate name and qubits, two-qubit Kraus channels, and the rule that
//! models with only Pauli channels keep their counts per seed (#39, #66). M9: errors on
//! the same op compose in the order added, qubit-specific chains replace the default
//! chain, errors on `measure` and `reset`, per-qubit readout errors, `mcphase`, ideal
//! errors ignored, and models without overlapping errors keep their counts per seed.

use num_complex::Complex64;
use qcore_ir::Circuit;
use qcore_sim::{
    Backend, DensityMatrixBackend, KrausChannel, MpsBackend, NoiseError, NoiseModel, PauliChannel,
    ReadoutError, SeededRng, SimError, StabilizerBackend, StateVectorBackend, TwoQubitKrausChannel,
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
fn errors_compose_in_order_and_qubit_rules_replace_the_rest() {
    let flip = PauliChannel::bit_flip(1.0).unwrap();
    let phase = PauliChannel::phase_flip(1.0).unwrap();
    let c = flip_both();
    // The all-gate slot flips both qubits back.
    let slot = NoiseModel::new()
        .with_one_qubit_error(flip.clone())
        .unwrap();
    assert_eq!(outcome(&slot, &c), 0b00);
    // A rule for `x` composes after the slot (X, then Z: still flipped back).
    let named = slot
        .clone()
        .with_gate_error(phase.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&named, &c), 0b00);
    // A second flip composes with the first: no net error.
    let twice = slot
        .clone()
        .with_gate_error(flip.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&twice, &c), 0b11);
    // A rule for `x` on qubit 1 replaces the slot and the rules without qubits there,
    // even though it was added first.
    let local_first = slot
        .clone()
        .with_gate_error(phase.clone(), &["x"], Some(&[1]))
        .unwrap()
        .with_gate_error(flip.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&local_first, &c), 0b11);
    let local_only = slot
        .clone()
        .with_gate_error(phase.clone(), &["x"], Some(&[1]))
        .unwrap();
    assert_eq!(outcome(&local_only, &c), 0b10);
    // Rules with the same qubits compose too (Z, then X on qubit 1).
    let later = local_only
        .with_gate_error(flip.clone(), &[], Some(&[1]))
        .unwrap();
    assert_eq!(outcome(&later, &c), 0b00);
    // Kraus chains act in the order added: x|0⟩ = |1⟩, then full decay and a flip give
    // 1; the flip first, then decay, gives 0.
    let decay = KrausChannel::amplitude_damping(1.0).unwrap();
    let mut x0 = Circuit::new(1, 1);
    x0.x(0).unwrap().measure(0, 0).unwrap();
    let decay_then_flip = NoiseModel::new()
        .with_gate_error(decay.clone(), &["x"], None)
        .unwrap()
        .with_gate_error(flip.clone(), &["x"], None)
        .unwrap();
    assert_eq!(outcome(&decay_then_flip, &x0), 0b1);
    let flip_then_decay = NoiseModel::new()
        .with_gate_error(flip.clone(), &["x"], None)
        .unwrap()
        .with_gate_error(decay, &["x"], None)
        .unwrap();
    assert_eq!(outcome(&flip_then_decay, &x0), 0b0);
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

/// A Clifford circuit for the M9 pinned counts (every backend runs it).
fn clifford_circuit() -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.h(0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .s(1)
        .unwrap()
        .cx(1, 2)
        .unwrap();
    c.h(2)
        .unwrap()
        .cz(0, 2)
        .unwrap()
        .y(1)
        .unwrap()
        .h(0)
        .unwrap();
    c.swap(0, 2).unwrap().measure_all().unwrap();
    c
}

#[test]
fn models_without_overlapping_errors_keep_their_counts_per_seed() {
    // Slots, rules with qubits (which replace the slot) and rules without qubits on
    // gates no slot covers: every op has at most one error, so M9's composition changes
    // nothing. Counts from the code before M9 (origin/main 2ae6e42), seed 86, 2000 shots.
    let pauli = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::new(&[("X", 0.03), ("Z", 0.05)]).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.06).unwrap())
        .unwrap()
        .with_gate_error(
            PauliChannel::new(&[("Y", 0.2)]).unwrap(),
            &["h"],
            Some(&[0]),
        )
        .unwrap()
        .with_gate_error(
            PauliChannel::new(&[("XZ", 0.15)]).unwrap(),
            &["cx"],
            Some(&[1, 2]),
        )
        .unwrap()
        .with_readout_error(ReadoutError::new(0.02, 0.04).unwrap());
    let kraus = NoiseModel::new()
        .with_one_qubit_kraus(KrausChannel::thermal_relaxation(40.0, 30.0, 3.0).unwrap())
        .with_gate_error(
            TwoQubitKrausChannel::product(
                &KrausChannel::phase_damping(0.2).unwrap(),
                &KrausChannel::amplitude_damping(0.15).unwrap(),
            ),
            &["cz"],
            None,
        )
        .unwrap()
        .with_gate_error(
            KrausChannel::amplitude_damping(0.1).unwrap(),
            &["y"],
            Some(&[1]),
        )
        .unwrap()
        .with_readout_error(ReadoutError::new(0.03, 0.01).unwrap());
    let c = clifford_circuit();
    let pauli_trajectories = vec![285, 235, 264, 275, 258, 231, 214, 238];
    let run = |backend: &dyn Backend| histogram(backend, &c, 2000, 86);
    assert_eq!(
        run(&StateVectorBackend::default().with_noise(pauli.clone())),
        pauli_trajectories
    );
    assert_eq!(
        run(&StabilizerBackend::default().with_noise(pauli.clone())),
        pauli_trajectories
    );
    assert_eq!(
        run(&MpsBackend::default().with_noise(pauli.clone())),
        pauli_trajectories
    );
    assert_eq!(
        run(&DensityMatrixBackend::default().with_noise(pauli)),
        vec![284, 258, 245, 233, 242, 255, 261, 222]
    );
    let kraus_trajectories = vec![297, 200, 324, 253, 260, 164, 304, 198];
    assert_eq!(
        run(&StateVectorBackend::default().with_noise(kraus.clone())),
        kraus_trajectories
    );
    assert_eq!(
        run(&MpsBackend::default().with_noise(kraus.clone())),
        kraus_trajectories
    );
    assert_eq!(
        run(&DensityMatrixBackend::default().with_noise(kraus)),
        vec![309, 200, 307, 212, 279, 186, 311, 196]
    );
}

/// The single outcome of `c` under `model` on every backend that takes it (all of
/// them agree), from 20 shots.
fn outcome_everywhere(model: &NoiseModel, c: &Circuit) -> usize {
    let mut backends: Vec<(&str, Box<dyn Backend>)> = vec![
        (
            "statevector",
            Box::new(StateVectorBackend::default().with_noise(model.clone())),
        ),
        (
            "mps",
            Box::new(MpsBackend::default().with_noise(model.clone())),
        ),
        (
            "density_matrix",
            Box::new(DensityMatrixBackend::default().with_noise(model.clone())),
        ),
    ];
    let stabilizer = StabilizerBackend::default().with_noise(model.clone());
    if stabilizer.run_shot(c, &mut SeededRng::new(0)).is_ok() {
        backends.push((
            "stabilizer",
            Box::new(StabilizerBackend::default().with_noise(model.clone())),
        ));
    }
    let mut found = None;
    for (label, backend) in backends {
        let h = histogram(backend.as_ref(), c, 20, 1);
        let seen: Vec<usize> = (0..h.len()).filter(|&i| h[i] > 0).collect();
        assert_eq!(seen.len(), 1, "{label}: deterministic model, got {h:?}");
        assert_eq!(*found.get_or_insert(seen[0]), seen[0], "{label} disagrees");
    }
    found.unwrap()
}

#[test]
fn errors_on_measure_act_before_it_and_on_reset_after_it() {
    let flip = PauliChannel::bit_flip(1.0).unwrap();
    let on = |gate: &str| {
        NoiseModel::new()
            .with_gate_error(flip.clone(), &[gate], None)
            .unwrap()
    };
    // x, then qubit 0 measured twice: a flip before each measurement reads 0, then 1.
    let mut twice = Circuit::new(1, 2);
    twice
        .x(0)
        .unwrap()
        .measure(0, 0)
        .unwrap()
        .measure(0, 1)
        .unwrap();
    assert_eq!(outcome_everywhere(&on("measure"), &twice), 0b10);
    // Terminal measurements of different qubits (the sampled path of each backend).
    let mut both = Circuit::new(2, 2);
    both.x(0).unwrap().measure_all().unwrap();
    assert_eq!(outcome_everywhere(&on("measure"), &both), 0b10);
    // A flip after a reset leaves |1⟩.
    let mut reset = Circuit::new(1, 1);
    reset.h(0).unwrap().reset(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(outcome_everywhere(&on("reset"), &reset), 0b1);
    // Neither is covered by a slot or a rule without names.
    let slots = NoiseModel::new()
        .with_one_qubit_error(flip.clone())
        .unwrap()
        .with_gate_error(flip.clone(), &[], None)
        .unwrap();
    assert_eq!(outcome_everywhere(&slots, &reset), 0b0);
    // A Kraus error on `measure`: full decay before reading x|0⟩ gives 0.
    let decay = NoiseModel::new()
        .with_gate_error(
            KrausChannel::amplitude_damping(1.0).unwrap(),
            &["measure"],
            None,
        )
        .unwrap();
    let mut x0 = Circuit::new(1, 1);
    x0.x(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(outcome_everywhere(&decay, &x0), 0b0);
    // `measure` and `reset` take one-qubit errors only.
    assert_eq!(
        NoiseModel::new().with_gate_error(
            PauliChannel::depolarizing(2, 0.1).unwrap(),
            &["measure"],
            None
        ),
        Err(NoiseError::WrongChannelSize {
            expected: 1,
            found: 2
        })
    );
}

#[test]
fn readout_errors_per_qubit_replace_the_all_qubit_error() {
    // x on qubit 0: true bits 0, 0, 1 (qubit 2 … qubit 0).
    let mut c = Circuit::new(3, 3);
    c.x(0).unwrap().measure_all().unwrap();
    let flip_all = ReadoutError::new(1.0, 1.0).unwrap();
    let model = NoiseModel::new().with_readout_error(flip_all);
    assert_eq!(outcome_everywhere(&model, &c), 0b110);
    // Qubit 2 reads ones wrongly only (its 0 stays 0); an ideal per-qubit error is
    // ignored, so qubit 1 keeps the all-qubit error.
    let model = model
        .with_readout_error_on(2, ReadoutError::new(0.0, 1.0).unwrap())
        .with_readout_error_on(1, ReadoutError::new(0.0, 0.0).unwrap());
    assert_eq!(outcome_everywhere(&model, &c), 0b010);
    // A second error on qubit 2 replaces the first; on qubit 0 it flips 1 to 0 only.
    let model = model
        .with_readout_error_on(2, ReadoutError::new(1.0, 0.0).unwrap())
        .with_readout_error_on(0, ReadoutError::new(0.0, 1.0).unwrap());
    assert_eq!(outcome_everywhere(&model, &c), 0b110);
    // A clbit takes the error of the qubit that wrote it last.
    let mut moved = Circuit::new(2, 1);
    moved
        .x(0)
        .unwrap()
        .measure(1, 0)
        .unwrap()
        .measure(0, 0)
        .unwrap();
    let only_q1 = NoiseModel::new().with_readout_error_on(1, flip_all);
    assert_eq!(outcome_everywhere(&only_q1, &moved), 0b1);
}

#[test]
fn mcphase_takes_pauli_errors_of_its_size() {
    // A phase on three qubits of |000⟩ does nothing; its error shows.
    let mut c = Circuit::new(3, 3);
    c.mcz(&[0, 1, 2]).unwrap().measure_all().unwrap();
    let xyx = PauliChannel::new(&[("XYX", 1.0)]).unwrap();
    let named = NoiseModel::new()
        .with_gate_error(xyx.clone(), &["mcphase"], None)
        .unwrap();
    assert_eq!(outcome_everywhere(&named, &c), 0b111);
    // A rule without names covers `mcphase` of the error's size, and composes after
    // the named one: XYX then IXI leaves X on qubits 0 and 2.
    let composed = named
        .with_gate_error(PauliChannel::new(&[("IXI", 1.0)]).unwrap(), &[], None)
        .unwrap();
    assert_eq!(outcome_everywhere(&composed, &c), 0b101);
    // Qubit order: a rule for (2, 1, 0) does not match mcz(0, 1, 2).
    let reversed = NoiseModel::new()
        .with_gate_error(xyx.clone(), &["mcphase"], Some(&[2, 1, 0]))
        .unwrap();
    assert_eq!(outcome_everywhere(&reversed, &c), 0b000);
    // Slots stay one- and two-qubit: no error on a three-qubit phase.
    let slots = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(1.0).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::new(&[("XX", 1.0)]).unwrap())
        .unwrap();
    assert_eq!(outcome_everywhere(&slots, &c), 0b000);
    // `mcphase` needs an error on three or more qubits; four-qubit errors match only
    // four-qubit phases.
    assert_eq!(
        NoiseModel::new().with_gate_error(PauliChannel::bit_flip(0.1).unwrap(), &["mcphase"], None),
        Err(NoiseError::WrongChannelSize {
            expected: 3,
            found: 1
        })
    );
    let four = NoiseModel::new()
        .with_gate_error(
            PauliChannel::new(&[("XXXX", 1.0)]).unwrap(),
            &["mcphase"],
            None,
        )
        .unwrap();
    assert_eq!(outcome_everywhere(&four, &c), 0b000);
}

#[test]
fn ideal_rules_are_ignored_and_slots_keep_theirs() {
    let flip = PauliChannel::bit_flip(1.0).unwrap();
    let c = flip_both();
    let slot = NoiseModel::new().with_one_qubit_error(flip).unwrap();
    // An ideal rule on qubit 0 is not added, so the slot still flips it back.
    let ideal_local = slot
        .clone()
        .with_gate_error(PauliChannel::bit_flip(0.0).unwrap(), &["x"], Some(&[0]))
        .unwrap()
        .with_gate_error(
            KrausChannel::amplitude_damping(0.0).unwrap(),
            &["x"],
            Some(&[1]),
        )
        .unwrap();
    assert_eq!(ideal_local, slot);
    assert_eq!(outcome_everywhere(&ideal_local, &c), 0b00);
    // Ideal errors are still checked.
    assert!(slot
        .clone()
        .with_gate_error(PauliChannel::bit_flip(0.0).unwrap(), &["nope"], None)
        .is_err());
    // An ideal slot is kept: it changes no distribution, and the draws stay.
    let ideal_slot = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(0.0).unwrap())
        .unwrap();
    assert!(ideal_slot.has_gate_errors());
}
