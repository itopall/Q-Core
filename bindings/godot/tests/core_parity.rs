//! Parity and error-handling tests for `qcore_godot::core`.
//!
//! These tests use only the Godot-free `core` module so `cargo test` verifies
//! bit-for-bit parity with `qcore_rt::Session` and full puzzle behaviour
//! without a Godot runtime.

use qcore_director::{
    Director, Disposition, Event, EventKind, Factor, Link, LootItem, LootTable, WorldSpec,
};
use qcore_game::{chapters, evaluate as game_evaluate, levels, LevelNoise};
use qcore_godot::core::{
    seed_from_i64, seed_to_i64, DirectorCore, PuzzleCore, ReplayInfo, SessionCore, MAX_MIXED_QUBITS,
};
use qcore_ir::{Circuit, Gate, IrError};
use qcore_rt::Session;
use qcore_sim::{NoiseModel, PauliChannel, SimOptions};

fn assert_f64_slice_bitwise_eq(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{i}] differs: actual={a:?} (0x{:016x}), expected={e:?} (0x{:016x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

fn flatten_amplitudes(session: &mut Session) -> Vec<f64> {
    session
        .amplitudes()
        .expect("statevector session has amplitudes")
        .iter()
        .flat_map(|c| [c.re, c.im])
        .collect()
}

#[test]
fn session_parity_all_gates_probabilities_and_amplitudes() {
    let num_qubits = 3;
    let seed = seed_from_i64(-0x1234_5678_9ABC_DEF0_i64);

    let mut core = SessionCore::new(num_qubits, seed).expect("valid 3-qubit session");
    let mut direct = Session::new(num_qubits, seed).expect("valid 3-qubit session");

    // Exercise every gate in the puzzle gate set (H, X, Z, S, T, CX, CZ) so
    // non-zero real and imaginary parts appear across all basis states.
    let ops: &[(&str, &[usize])] = &[
        ("H", &[0]),
        ("X", &[1]),
        ("Z", &[0]),
        ("S", &[2]),
        ("T", &[1]),
        ("CX", &[0, 1]),
        ("CZ", &[1, 2]),
        ("H", &[2]),
        ("S", &[0]),
        ("T", &[2]),
        ("CX", &[2, 0]),
    ];

    let mut circuit = Circuit::new(num_qubits, 0);
    for &(name, qubits) in ops {
        core.apply_gate(name, qubits)
            .expect("valid gate application on SessionCore");
        match name {
            "H" => {
                circuit.h(qubits[0]).unwrap();
            }
            "X" => {
                circuit.x(qubits[0]).unwrap();
            }
            "Z" => {
                circuit.z(qubits[0]).unwrap();
            }
            "S" => {
                circuit.s(qubits[0]).unwrap();
            }
            "T" => {
                circuit.t(qubits[0]).unwrap();
            }
            "CX" => {
                circuit.cx(qubits[0], qubits[1]).unwrap();
            }
            "CZ" => {
                circuit.cz(qubits[0], qubits[1]).unwrap();
            }
            other => unreachable!("unexpected gate {other}"),
        }
    }
    direct.apply(&circuit).expect("valid direct circuit");

    let core_probs = core.probabilities().expect("core probabilities");
    let direct_probs = direct.probabilities().expect("direct probabilities");
    assert_f64_slice_bitwise_eq(&core_probs, &direct_probs, "probabilities");

    for q in 0..num_qubits {
        let cp = core.probability(q).expect("core marginal probability");
        let dp = direct.probability(q).expect("direct marginal probability");
        assert_eq!(
            cp.to_bits(),
            dp.to_bits(),
            "marginal probability for qubit {q} differs"
        );
    }

    let core_amps = core.amplitudes().expect("core amplitudes");
    let direct_amps = flatten_amplitudes(&mut direct);
    assert_f64_slice_bitwise_eq(&core_amps, &direct_amps, "amplitudes");
    // Confirm the test state actually has non-zero imaginary components so a
    // swapped (im, re) pair would be caught.
    assert!(
        core_amps
            .as_chunks::<2>()
            .0
            .iter()
            .any(|pair| pair[1].abs() > 1e-6),
        "test state must contain non-zero imaginary amplitudes"
    );
}

#[test]
fn session_parity_measurement_and_reset_sequence() {
    let seeds: [u64; 4] = [0, 42, seed_from_i64(-1), seed_from_i64(i64::MIN)];

    for seed in seeds {
        let mut core = SessionCore::new(3, seed).expect("core session");
        let mut direct = Session::new(3, seed).expect("direct session");

        // Stage 1: prepare entangled state with phases.
        core.apply_gate("H", &[0]).unwrap();
        core.apply_gate("CX", &[0, 1]).unwrap();
        core.apply_gate("T", &[1]).unwrap();
        core.apply_gate("H", &[2]).unwrap();
        core.apply_gate("CZ", &[1, 2]).unwrap();

        let mut c1 = Circuit::new(3, 0);
        c1.h(0)
            .unwrap()
            .cx(0, 1)
            .unwrap()
            .t(1)
            .unwrap()
            .h(2)
            .unwrap()
            .cz(1, 2)
            .unwrap();
        direct.apply(&c1).unwrap();

        let mut core_outcomes = Vec::new();
        let mut direct_outcomes = Vec::new();

        // Measure qubits 0 and 1, then reset qubit 0 and apply more gates.
        core_outcomes.push(core.measure(0).unwrap());
        direct_outcomes.push(direct.measure(0).unwrap());
        core_outcomes.push(core.measure(1).unwrap());
        direct_outcomes.push(direct.measure(1).unwrap());

        core.reset(0).unwrap();
        direct.reset(0).unwrap();

        core.apply_gate("H", &[0]).unwrap();
        core.apply_gate("S", &[0]).unwrap();
        core.apply_gate("CX", &[0, 2]).unwrap();
        core.apply_gate("X", &[1]).unwrap();

        let mut c2 = Circuit::new(3, 0);
        c2.h(0)
            .unwrap()
            .s(0)
            .unwrap()
            .cx(0, 2)
            .unwrap()
            .x(1)
            .unwrap();
        direct.apply(&c2).unwrap();

        for q in [2, 0, 1] {
            core_outcomes.push(core.measure(q).unwrap());
            direct_outcomes.push(direct.measure(q).unwrap());
        }

        assert_eq!(
            core_outcomes, direct_outcomes,
            "measured sequence mismatch for seed {seed}"
        );
        assert_f64_slice_bitwise_eq(
            &core.probabilities().unwrap(),
            &direct.probabilities().unwrap(),
            "post-measure probabilities",
        );
        assert_f64_slice_bitwise_eq(
            &core.amplitudes().unwrap(),
            &flatten_amplitudes(&mut direct),
            "post-measure amplitudes",
        );
    }
}

#[test]
fn puzzle_built_in_levels_empty_and_solved() {
    let built_in = levels();
    let mut puzzle = PuzzleCore::new();
    assert_eq!(puzzle.level_count(), built_in.len());
    assert_eq!(puzzle.level_count(), 12);

    for (index, level) in built_in.iter().enumerate() {
        puzzle
            .load_level(index)
            .unwrap_or_else(|e| panic!("failed to load level {index} ({}): {e}", level.name));

        let info = puzzle.level_info();
        assert_eq!(info.index, index);
        assert_eq!(info.id, level.id);
        assert_eq!(info.name, level.name);
        assert_eq!(info.num_qubits, level.num_qubits);
        assert_eq!(info.num_columns, level.num_columns);
        assert_eq!(info.gate_budget, level.gate_budget);
        let expected_gates: Vec<String> = level
            .allowed_gates
            .iter()
            .map(|g| g.as_str().to_owned())
            .collect();
        assert_eq!(info.allowed_gates, expected_gates);
        assert_f64_slice_bitwise_eq(&info.target, &level.target, "level target");
        assert_eq!(info.tolerance.to_bits(), level.tolerance.to_bits());

        // An empty board must not solve any built-in level.
        let empty_eval = puzzle.evaluate().expect("empty board evaluates");
        assert!(
            !empty_eval.solved,
            "level {} ({}) should not be solved when empty",
            index, level.name
        );
        assert!(empty_eval.max_diff > level.tolerance);

        // Place the reference solution through PuzzleCore.
        for placement in &level.solution {
            puzzle
                .place(
                    placement.column,
                    placement.qubit,
                    placement.gate.as_str(),
                    placement.partner,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "failed to place {:?} on level {} ({}): {e}",
                        placement, index, level.name
                    )
                });
        }

        let solved_eval = puzzle.evaluate().expect("solved board evaluates");
        assert!(
            solved_eval.solved,
            "level {} ({}) should be solved by reference solution (max_diff={})",
            index, level.name, solved_eval.max_diff
        );
        assert!(solved_eval.max_diff <= level.tolerance);

        // Compare bit-for-bit against qcore_game::evaluate directly.
        let reference = game_evaluate(&level.solved_board().unwrap(), level).unwrap();
        assert_f64_slice_bitwise_eq(
            &solved_eval.probabilities,
            &reference.probabilities,
            "solved probabilities",
        );
        assert_eq!(solved_eval.max_diff.to_bits(), reference.max_diff.to_bits());

        // Clearing a gate (including via the partner end of a two-qubit gate)
        // must un-solve the level.
        let last = level.solution.last().expect("solution is non-empty");
        let clear_qubit = last.partner.unwrap_or(last.qubit);
        puzzle
            .clear(last.column, clear_qubit)
            .expect("clearing placed slot succeeds");
        let after_clear = puzzle.evaluate().expect("post-clear board evaluates");
        assert!(
            !after_clear.solved,
            "level {} ({}) should no longer be solved after clearing a gate",
            index, level.name
        );
    }
}

#[test]
fn puzzle_measure_parity_and_determinism() {
    let mut puzzle = PuzzleCore::new();
    // Load Bell level (index 2): H(0) then CX(0, 1).
    puzzle.load_level(2).expect("load Bell level");
    puzzle.place(0, 0, "H", None).unwrap();
    puzzle.place(1, 0, "CX", Some(1)).unwrap();

    let mut saw_zero = false;
    let mut saw_three = false;

    for raw_seed in [-5_i64, -1, 0, 1, 7, 42, 100, 999, 12345] {
        let seed = seed_from_i64(raw_seed);
        let outcome = puzzle.measure(seed).expect("puzzle measure succeeds");
        let repeat = puzzle
            .measure(seed)
            .expect("repeat puzzle measure succeeds");
        assert_eq!(
            outcome, repeat,
            "measure must be deterministic for seed {seed}"
        );

        // Compare against a fresh Session running the same circuit and measuring q0, q1.
        let mut session = Session::new(2, seed).unwrap();
        let mut circuit = Circuit::new(2, 0);
        circuit.h(0).unwrap().cx(0, 1).unwrap();
        session.apply(&circuit).unwrap();
        let b0 = usize::from(session.measure(0).unwrap());
        let b1 = usize::from(session.measure(1).unwrap());
        let expected = b0 | (b1 << 1);
        assert_eq!(
            outcome, expected,
            "puzzle measure differs from direct Session for seed {seed}"
        );

        assert!(
            outcome == 0 || outcome == 3,
            "Bell state outcome must be 0 (00) or 3 (11), got {outcome}"
        );
        saw_zero |= outcome == 0;
        saw_three |= outcome == 3;
    }

    assert!(
        saw_zero && saw_three,
        "expected Bell measurement to produce both 0 and 3 across test seeds"
    );
}

#[test]
fn puzzle_chapters_list_every_level_once_in_play_order() {
    let built_in = levels();
    let mut puzzle = PuzzleCore::new();
    let chapter_infos = puzzle.chapters().expect("built-in chapters resolve");
    let expected = chapters();
    assert_eq!(chapter_infos.len(), expected.len());

    let mut seen = vec![0usize; built_in.len()];
    for (info, chapter) in chapter_infos.iter().zip(&expected) {
        assert_eq!(info.name, chapter.name);
        assert_eq!(info.level_ids, chapter.levels);
        assert_eq!(info.level_indices.len(), info.level_ids.len());
        for (&index, id) in info.level_indices.iter().zip(&info.level_ids) {
            assert_eq!(
                &built_in[index].id, id,
                "chapter {} index {index}",
                info.name
            );
            seen[index] += 1;
            puzzle.load_level(index).unwrap();
            assert_eq!(puzzle.level_info().chapter, info.name, "level {id}");
        }
    }
    assert!(
        seen.iter().all(|&n| n == 1),
        "every level appears in exactly one chapter: {seen:?}"
    );

    // Pinned play order (docs/game-noise.md, D1).
    let indices: Vec<Vec<usize>> = chapter_infos
        .iter()
        .map(|c| c.level_indices.clone())
        .collect();
    assert_eq!(
        indices,
        vec![vec![0, 1, 4], vec![2, 5, 6], vec![3, 7, 8, 9], vec![10, 11]]
    );
}

#[test]
fn puzzle_level_info_reports_each_levels_noise() {
    let mut puzzle = PuzzleCore::new();
    for (index, level) in levels().iter().enumerate() {
        puzzle.load_level(index).unwrap();
        assert_eq!(puzzle.level_info().noise, level.noise, "level {}", level.id);
    }
    let noisy: Vec<usize> = (0..puzzle.level_count())
        .filter(|&i| {
            puzzle.load_level(i).unwrap();
            puzzle.level_info().noise.is_some()
        })
        .collect();
    assert_eq!(noisy, vec![10, 11]);
    puzzle.load_level(10).unwrap();
    assert_eq!(
        puzzle.level_info().noise,
        Some(LevelNoise {
            one_qubit: 0.1,
            two_qubit: 0.1
        })
    );
}

/// A density-matrix session with depolarizing errors built here from the
/// level's numbers, not through `qcore_game`.
fn independent_noisy_session(num_qubits: usize, seed: u64, noise: LevelNoise) -> Session {
    let model = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, noise.one_qubit).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, noise.two_qubit).unwrap())
        .unwrap();
    Session::with_density_matrix(num_qubits, seed, SimOptions::default(), Some(model)).unwrap()
}

#[test]
fn puzzle_noisy_measure_runs_on_the_levels_density_matrix() {
    let mut puzzle = PuzzleCore::new();
    puzzle.load_level(10).expect("load fragile-bell");
    let info = puzzle.level_info();
    assert_eq!(info.id, "fragile-bell");
    let noise = info.noise.expect("fragile-bell is noisy");
    puzzle.place(0, 0, "H", None).unwrap();
    puzzle.place(1, 0, "CX", Some(1)).unwrap();

    let mut circuit = Circuit::new(2, 0);
    circuit.h(0).unwrap().cx(0, 1).unwrap();

    let mut odd = 0usize;
    for raw_seed in -20_i64..180 {
        let seed = seed_from_i64(raw_seed);
        let outcome = puzzle.measure(seed).expect("noisy measure succeeds");
        assert_eq!(
            outcome,
            puzzle.measure(seed).unwrap(),
            "noisy measure must be deterministic for seed {seed}"
        );

        let mut session = independent_noisy_session(2, seed, noise);
        session.apply(&circuit).unwrap();
        let b0 = usize::from(session.measure(0).unwrap());
        let b1 = usize::from(session.measure(1).unwrap());
        assert_eq!(
            outcome,
            b0 | (b1 << 1),
            "noisy measure differs from a direct density-matrix Session for seed {seed}"
        );
        odd += usize::from(outcome == 1 || outcome == 2);
    }
    // Without noise a Bell pair never gives 01 or 10; with 10 % depolarizing per
    // gate it does on some seeds, so a state-vector measure would fail here.
    assert!(
        odd > 0,
        "no 01 or 10 outcome on 200 seeds of a noisy Bell pair"
    );
}

/// A three-qubit state with no symmetry, so a wrong qubit or sign shows.
const TILT: [(usize, f64); 3] = [(0, 0.4), (1, 1.1), (2, 2.3)];

#[test]
fn session_parity_new_gates_and_rotations() {
    type Push = fn(&mut Circuit) -> Result<&mut Circuit, IrError>;
    let gates: [(&str, &[usize], Push); 5] = [
        ("Y", &[1], |c| c.y(1)),
        ("SDG", &[2], |c| c.gate(Gate::Sdg, 2)),
        ("TDG", &[0], |c| c.gate(Gate::Tdg, 0)),
        ("SWAP", &[0, 2], |c| c.swap(0, 2)),
        ("CX", &[2, 1], |c| c.cx(2, 1)),
    ];
    let rotations: [(&str, usize, Push); 4] = [
        ("RX", 0, |c| c.rx(0.7, 0)),
        ("RY", 1, |c| c.ry(0.7, 1)),
        ("RZ", 2, |c| c.rz(0.7, 2)),
        ("P", 1, |c| c.p(0.7, 1)),
    ];
    let mut core = SessionCore::new(3, 5).unwrap();
    let mut direct = Session::new(3, 5).unwrap();
    let mut tilt = Circuit::new(3, 0);
    for (q, angle) in TILT {
        core.rotate("RY", q, angle).unwrap();
        core.rotate("RZ", q, angle).unwrap();
        tilt.ry(angle, q).unwrap().rz(angle, q).unwrap();
    }
    direct.apply(&tilt).unwrap();
    // Both sessions run their queue after every step, so the bits can be compared.
    assert_f64_slice_bitwise_eq(
        &core.amplitudes().unwrap(),
        &flatten_amplitudes(&mut direct),
        "tilt",
    );
    let mut apply = |push: Push| {
        let mut c = Circuit::new(3, 0);
        push(&mut c).unwrap();
        direct.apply(&c).unwrap();
        flatten_amplitudes(&mut direct)
    };
    for (name, qubits, push) in gates {
        core.apply_gate(name, qubits).unwrap();
        assert_f64_slice_bitwise_eq(&core.amplitudes().unwrap(), &apply(push), name);
    }
    for (name, qubit, push) in rotations {
        core.rotate(name, qubit, 0.7).unwrap();
        assert_f64_slice_bitwise_eq(&core.amplitudes().unwrap(), &apply(push), name);
    }
}

/// `rotate_if` is `register::rotate_if`, bit for bit, and refuses what it refuses.
#[test]
fn session_rotate_if_matches_the_register_and_refuses() {
    use qcore_director::register::{rotate_if, Rotation};
    let cases: [(&str, Rotation, &[usize], usize, f64); 4] = [
        ("RX", Rotation::X, &[0], 1, 0.7),
        ("RY", Rotation::Y, &[2], 0, -1.3),
        ("RZ", Rotation::Z, &[0, 1], 2, 2.2),
        ("P", Rotation::Phase, &[1, 2], 0, std::f64::consts::PI),
    ];
    let mut core = SessionCore::new(3, 5).unwrap();
    let mut direct = Session::new(3, 5).unwrap();
    let mut tilt = Circuit::new(3, 0);
    for (q, angle) in TILT {
        core.rotate("RY", q, angle).unwrap();
        tilt.ry(angle, q).unwrap();
    }
    direct.apply(&tilt).unwrap();
    for (name, rotation, controls, qubit, angle) in cases {
        core.rotate_if(name, controls, qubit, angle).unwrap();
        rotate_if(&mut direct, rotation, controls, qubit, angle).unwrap();
        assert_f64_slice_bitwise_eq(
            &core.amplitudes().unwrap(),
            &flatten_amplitudes(&mut direct),
            name,
        );
    }
    let before = core.amplitudes().unwrap();
    assert!(core
        .rotate_if("H", &[0], 1, 0.1)
        .unwrap_err()
        .contains("unknown rotation"));
    for (controls, qubit, angle) in [
        (&[][..], 1, 0.1),
        (&[1][..], 1, 0.1),
        (&[0, 0][..], 1, 0.1),
        (&[3][..], 1, 0.1),
        (&[0][..], 3, 0.1),
        (&[0][..], 1, f64::NAN),
    ] {
        assert!(
            core.rotate_if("RY", controls, qubit, angle).is_err(),
            "{controls:?} {qubit} {angle}"
        );
    }
    assert_f64_slice_bitwise_eq(&core.amplitudes().unwrap(), &before, "after refusals");
}

/// `entanglement` and `entanglement_with_rest` are the register's, bit for bit.
#[test]
fn session_entanglement_matches_the_register_and_refuses() {
    use qcore_director::register::{entanglement, entanglement_with_rest};
    for mixed in [false, true] {
        let (mut core, mut direct) = if mixed {
            (
                SessionCore::new_mixed(3, 5).unwrap(),
                Session::with_density_matrix(3, 5, SimOptions::default(), None).unwrap(),
            )
        } else {
            (SessionCore::new(3, 5).unwrap(), Session::new(3, 5).unwrap())
        };
        let mut tilt = Circuit::new(3, 0);
        for (q, angle) in TILT {
            core.rotate("RY", q, angle).unwrap();
            tilt.ry(angle, q).unwrap();
        }
        core.apply_gate("CX", &[0, 2]).unwrap();
        tilt.cx(0, 2).unwrap();
        direct.apply(&tilt).unwrap();
        for (a, b) in [(0, 2), (2, 0), (0, 1)] {
            assert_eq!(
                core.entanglement(a, b).unwrap().to_bits(),
                entanglement(&mut direct, a, b).unwrap().to_bits(),
                "{a} {b}"
            );
        }
        assert!(core.entanglement(0, 2).unwrap() > 0.1);
        assert_eq!(core.is_mixed(), mixed);
        assert_eq!(core.is_mixed(), direct.is_mixed());
        if mixed {
            assert!(core
                .entanglement_with_rest(0)
                .unwrap_err()
                .contains("pure session"));
        } else {
            assert_eq!(
                core.entanglement_with_rest(0).unwrap().to_bits(),
                entanglement_with_rest(&mut direct, 0).unwrap().to_bits()
            );
        }
        assert!(core.entanglement(1, 1).is_err());
        assert!(core.entanglement(0, 3).is_err());
        assert!(core.entanglement_with_rest(3).is_err());
    }
}

#[test]
fn session_inverse_gates_undo() {
    for (gate, inverse) in [("S", "SDG"), ("T", "TDG"), ("SDG", "S"), ("TDG", "T")] {
        let mut core = SessionCore::new(1, 0).unwrap();
        core.rotate("RY", 0, 1.1).unwrap();
        core.rotate("RZ", 0, 0.3).unwrap();
        let before = core.amplitudes().unwrap();
        core.apply_gate(gate, &[0]).unwrap();
        core.apply_gate(inverse, &[0]).unwrap();
        for (a, b) in core.amplitudes().unwrap().iter().zip(&before) {
            assert!((a - b).abs() < 1e-12, "{gate} then {inverse}");
        }
    }
}

#[test]
fn session_prepare_sets_the_odds_and_leaves_the_rest() {
    // Out of order: bit 0 of the outcome is qubit 3, bit 1 is qubit 1.
    let mut core = SessionCore::new(4, 0).unwrap();
    core.rotate("RY", 2, 0.9).unwrap();
    let other = core.probability(2).unwrap();
    core.prepare(&[3, 1], &[5.0, 3.0, 2.0]).unwrap();
    let mut odds = [0.0; 4];
    for (i, p) in core.probabilities().unwrap().iter().enumerate() {
        odds[(i >> 3 & 1) | (i >> 1 & 1) << 1] += p;
        assert!(i & 1 == 0 || *p == 0.0, "qubit 0 stays in |0⟩");
    }
    for (got, want) in odds.iter().zip([0.5, 0.3, 0.2, 0.0]) {
        assert!((got - want).abs() < 1e-12, "{odds:?}");
    }
    assert!((core.probability(2).unwrap() - other).abs() < 1e-12);

    // Fewer weights than outcomes: the higher qubits stay in |0⟩.
    let mut core = SessionCore::new(3, 0).unwrap();
    core.prepare(&[0, 1, 2], &[0.7, 0.3]).unwrap();
    assert!((core.probability(0).unwrap() - 0.3).abs() < 1e-12);
    assert_eq!(core.probability(1).unwrap(), 0.0);

    // A measured qubit is refused until it is reset.
    let mut core = SessionCore::new(1, 0).unwrap();
    core.apply_gate("X", &[0]).unwrap();
    assert!(core
        .prepare(&[0], &[1.0, 1.0])
        .unwrap_err()
        .contains("reset"));
    assert_eq!(core.probability(0).unwrap(), 1.0);
    core.reset(0).unwrap();
    core.prepare(&[0], &[1.0, 3.0]).unwrap();
    assert!((core.probability(0).unwrap() - 0.75).abs() < 1e-12);
}

#[test]
fn session_prepare_refusals_leave_the_session_as_it_was() {
    let mut core = SessionCore::new(3, 0).unwrap();
    core.rotate("RY", 2, 0.9).unwrap();
    let before = core.amplitudes().unwrap();
    let refused: [(&[usize], &[f64]); 9] = [
        (&[0, 3], &[1.0, 1.0]),
        (&[0, 0], &[1.0, 1.0, 1.0]),
        (&[0], &[1.0, 1.0, 1.0]),
        (&[], &[1.0]),
        (&[0], &[]),
        (&[0], &[0.0, 0.0]),
        (&[0], &[1.0, -1.0]),
        (&[0], &[1.0, f64::NAN]),
        (&[0, 2], &[1.0, 1.0]),
    ];
    for (qubits, weights) in refused {
        assert!(
            core.prepare(qubits, weights).is_err(),
            "{qubits:?} {weights:?}"
        );
        assert_f64_slice_bitwise_eq(&core.amplitudes().unwrap(), &before, "refused prepare");
    }
}

#[test]
fn session_odds_matches_prepared_marginals_and_full_probabilities() {
    let assert_close = |got: &[f64], want: &[f64], label: &str| {
        assert_eq!(got.len(), want.len(), "{label}: {got:?} vs {want:?}");
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{label}: {got:?} vs {want:?}");
        }
    };

    for mut core in [
        SessionCore::new(4, 0).unwrap(),
        SessionCore::new_mixed(4, 0).unwrap(),
    ] {
        core.rotate("RY", 2, 0.9).unwrap();
        core.prepare(&[3, 1], &[5.0, 3.0, 2.0]).unwrap();

        assert_close(
            &core.odds(&[3, 1]).unwrap(),
            &[0.5, 0.3, 0.2, 0.0],
            "[3, 1]",
        );
        assert_close(
            &core.odds(&[1, 3]).unwrap(),
            &[0.5, 0.2, 0.3, 0.0],
            "[1, 3]",
        );

        for q in 0..4 {
            let p = core.probability(q).unwrap();
            assert_close(&core.odds(&[q]).unwrap(), &[1.0 - p, p], "single qubit");
        }

        assert_f64_slice_bitwise_eq(
            &core.odds(&[0, 1, 2, 3]).unwrap(),
            &core.probabilities().unwrap(),
            "all qubits in order",
        );
    }
}

#[test]
fn session_odds_refusals_leave_the_session_as_it_was() {
    let mut core = SessionCore::new(3, 0).unwrap();
    core.rotate("RY", 2, 0.9).unwrap();
    let before = core.amplitudes().unwrap();
    let refused: [&[usize]; 5] = [&[], &[3], &[0, 3], &[0, 0], &[1, 2, 1]];
    for qubits in refused {
        assert!(core.odds(qubits).is_err(), "{qubits:?}");
        assert_f64_slice_bitwise_eq(&core.amplitudes().unwrap(), &before, "refused odds");
    }
}

#[test]
fn session_odds_does_not_change_later_measurements() {
    for seed in 0..50 {
        let mut with_reads = SessionCore::new(4, seed).unwrap();
        let mut plain = SessionCore::new(4, seed).unwrap();
        for core in [&mut with_reads, &mut plain] {
            core.rotate("RY", 2, 0.9).unwrap();
            core.prepare(&[3, 1], &[5.0, 3.0, 2.0]).unwrap();
            core.apply_gate("CX", &[2, 0]).unwrap();
        }
        with_reads.odds(&[3, 1]).unwrap();
        with_reads.odds(&[0, 2]).unwrap();
        with_reads.odds(&[1]).unwrap();
        for q in 0..4 {
            assert_eq!(
                with_reads.measure(q).unwrap(),
                plain.measure(q).unwrap(),
                "seed {seed}, qubit {q}"
            );
        }
    }
}

#[test]
fn session_correlation_of_known_pairs() {
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    // A pair that always agrees, at even and at uneven odds, and one that always differs.
    for p in [0.5, 0.3, 0.01] {
        let mut core = SessionCore::new(3, 0).unwrap();
        core.prepare(&[0], &[1.0 - p, p]).unwrap();
        core.apply_gate("CX", &[0, 2]).unwrap();
        close(core.correlation(0, 2).unwrap(), 1.0);
        core.apply_gate("X", &[2]).unwrap();
        close(core.correlation(2, 0).unwrap(), -1.0);
        assert_eq!(core.correlation(0, 1).unwrap(), 0.0, "qubit 1 is certain");
    }
    // In between: neither qubit at 50 %, joint odds 0.5, 0.1, 0.2, 0.2 for (b, a) = 00, 01, 10, 11.
    let mut core = SessionCore::new(2, 0).unwrap();
    core.prepare(&[0, 1], &[0.5, 0.1, 0.2, 0.2]).unwrap();
    close(
        core.correlation(0, 1).unwrap(),
        (0.2 - 0.3 * 0.4) / (0.21f64 * 0.24).sqrt(),
    );
    // Independent coins, then entangled by CZ: outcomes stay independent.
    let mut core = SessionCore::new(2, 0).unwrap();
    core.apply_gate("H", &[0]).unwrap();
    core.apply_gate("H", &[1]).unwrap();
    close(core.correlation(0, 1).unwrap(), 0.0);
    core.apply_gate("CZ", &[0, 1]).unwrap();
    close(core.correlation(0, 1).unwrap(), 0.0);
    // Reading does not collapse; measuring does.
    let mut core = SessionCore::new(2, 0).unwrap();
    core.apply_gate("H", &[0]).unwrap();
    core.apply_gate("CX", &[0, 1]).unwrap();
    core.correlation(0, 1).unwrap();
    close(core.probability(0).unwrap(), 0.5);
    core.measure(0).unwrap();
    assert_eq!(core.correlation(0, 1).unwrap(), 0.0);
}

/// The session of the wave tests: `√(1−p) |0…0⟩ + e^{iφ} √p |1…1⟩` on `qubits`, with X on
/// the qubits in `flipped`.
fn two_ways(core: &mut SessionCore, qubits: &[usize], flipped: &[usize], p: f64, phase: f64) {
    core.prepare(&qubits[..1], &[1.0 - p, p]).unwrap();
    core.rotate("P", qubits[0], phase).unwrap();
    for &q in &qubits[1..] {
        core.apply_gate("CX", &[qubits[0], q]).unwrap();
    }
    for &q in flipped {
        core.apply_gate("X", &[q]).unwrap();
    }
}

#[test]
fn session_wave_is_twice_the_product_of_the_two_ways() {
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    for new in [SessionCore::new, SessionCore::new_mixed] {
        for (qubits, flipped) in [
            (&[1][..], &[][..]),
            (&[0, 2], &[]),
            (&[2, 0], &[0]),
            (&[3, 1, 0], &[1]),
        ] {
            for p in [0.0, 0.15, 0.5, 0.85, 1.0] {
                for phase in [0.0, 0.7, 1.5, 3.0, -2.0] {
                    let mut core = new(4, 0).unwrap();
                    two_ways(&mut core, qubits, flipped, p, phase);
                    let (x, y) = core.wave(qubits).unwrap();
                    let strength = 2.0 * (p * (1.0 - p)).sqrt();
                    close(x, strength * phase.cos());
                    close(y, strength * phase.sin());
                }
            }
        }
    }
}

#[test]
fn session_wave_tells_the_odds_after_the_ways_meet() {
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    for phase in [0.0, 0.7, 2.0, 3.0] {
        // One qubit: an H. A linked group: the same H between the CX that link it.
        for linked in [&[][..], &[1], &[1, 2]] {
            let mut core = SessionCore::new(3, 0).unwrap();
            let group = [&[0], linked].concat();
            two_ways(&mut core, &group, &[], 0.3, phase);
            let (x, _) = core.wave(&group).unwrap();
            for &q in linked {
                core.apply_gate("CX", &[0, q]).unwrap();
            }
            core.apply_gate("H", &[0]).unwrap();
            close(1.0 - core.probability(0).unwrap(), (1.0 + x) / 2.0);
        }
    }
    // One of two linked qubits alone has no wave: the other one knows its way.
    let mut core = SessionCore::new(2, 0).unwrap();
    two_ways(&mut core, &[0, 1], &[], 0.5, 0.0);
    let (x, y) = core.wave(&[0]).unwrap();
    close(x, 0.0);
    close(y, 0.0);
}

#[test]
fn session_wave_does_not_change_later_measurements() {
    for seed in 0..50 {
        let mut read = SessionCore::new(2, seed).unwrap();
        let mut plain = SessionCore::new(2, seed).unwrap();
        for (core, look) in [(&mut read, true), (&mut plain, false)] {
            core.apply_gate("H", &[0]).unwrap();
            core.link(0, 1, 0.8).unwrap();
            if look {
                core.wave(&[0]).unwrap();
                core.wave(&[1, 0]).unwrap();
            }
        }
        for q in 0..2 {
            assert_eq!(read.measure(q).unwrap(), plain.measure(q).unwrap());
        }
    }
}

#[test]
fn session_link_sets_the_agreement_and_keeps_the_odds_of_the_first() {
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    for new in [SessionCore::new, SessionCore::new_mixed] {
        for p in [0.0, 0.3, 0.5, 1.0] {
            for agreement in [0.0, 1e-9, 0.15, 0.5, 0.85, 1.0] {
                let mut core = new(3, 0).unwrap();
                core.prepare(&[2], &[1.0 - p, p]).unwrap();
                core.link(2, 0, agreement).unwrap();
                // Entry i has bit 0 on qubit 2 and bit 1 on qubit 0.
                let odds = core.odds(&[2, 0]).unwrap();
                close(odds[0], (1.0 - p) * agreement);
                close(odds[1], p * (1.0 - agreement));
                close(odds[2], (1.0 - p) * (1.0 - agreement));
                close(odds[3], p * agreement);
                close(core.probability(1).unwrap(), 0.0);
                // What the link leaves of the first qubit's wave.
                let kept = 2.0 * (agreement * (1.0 - agreement)).sqrt();
                let (x, y) = core.wave(&[2]).unwrap();
                close(x, 2.0 * (p * (1.0 - p)).sqrt() * kept);
                close(y, 0.0);
            }
        }
    }
}

#[test]
fn session_wave_and_link_refusals_leave_the_session_as_it_was() {
    let mut core = SessionCore::new(3, 7).unwrap();
    core.apply_gate("H", &[0]).unwrap();
    core.apply_gate("X", &[1]).unwrap();
    let before = core.save().unwrap();
    for qubits in [&[][..], &[3], &[0, 0]] {
        assert!(core.wave(qubits).is_err(), "{qubits:?}");
    }
    for (a, b, agreement) in [
        (0, 0, 0.5),
        (0, 3, 0.5),
        (3, 2, 0.5),
        (0, 1, 0.5), // qubit 1 is in |1⟩
        (2, 0, 0.5), // qubit 0 is undecided
        (0, 2, -0.1),
        (0, 2, 1.1),
        (0, 2, f64::NAN),
    ] {
        assert!(core.link(a, b, agreement).is_err(), "{a} {b} {agreement}");
    }
    assert_eq!(core.save().unwrap(), before);
}

#[test]
fn session_fork_previews_without_touching_the_original() {
    let mut same = 0;
    for seed in 0..200 {
        let mut core = SessionCore::new(1, seed).unwrap();
        core.apply_gate("H", &[0]).unwrap();
        let mut fork = core.fork(seed + 1000);
        let preview = fork.measure(0).unwrap();
        assert!((core.probability(0).unwrap() - 0.5).abs() < 1e-12);
        let mut plain = SessionCore::new(1, seed).unwrap();
        plain.apply_gate("H", &[0]).unwrap();
        let outcome = core.measure(0).unwrap();
        assert_eq!(outcome, plain.measure(0).unwrap());
        same += u32::from(preview == outcome);
    }
    assert!(
        (60..140).contains(&same),
        "{same} of 200: a fork gives nothing away"
    );
}

#[test]
fn session_save_and_restore_continue_the_same_run() {
    for seed in 0..50 {
        let mut core = SessionCore::new(3, seed).unwrap();
        core.prepare(&[0, 1], &[5.0, 3.0, 2.0]).unwrap();
        core.measure(0).unwrap();
        core.apply_gate("H", &[2]).unwrap();
        let bytes = core.save().unwrap();
        let mut restored = SessionCore::restore(&bytes).unwrap();
        for session in [&mut core, &mut restored] {
            session.rotate("RY", 1, 0.8).unwrap();
        }
        for q in 0..3 {
            assert_eq!(core.measure(q).unwrap(), restored.measure(q).unwrap());
        }
        assert_f64_slice_bitwise_eq(
            &core.amplitudes().unwrap(),
            &restored.amplitudes().unwrap(),
            "restored amplitudes",
        );
        assert!(SessionCore::restore(&bytes[1..]).is_err());
        assert!(SessionCore::restore(&[]).is_err());
    }
}

#[test]
fn director_from_log_continues_the_run() {
    let mut director = DirectorCore::new(12);
    let play = |d: &mut DirectorCore, floor: usize| {
        d.push_event("rat", "Damaged", 0.5).unwrap();
        let names = ["potion".to_owned(), "gold".to_owned()];
        (
            d.decide("rat").unwrap(),
            d.roll_loot(&format!("chest/{floor}"), &names, &[1.0, 3.0], 0.2)
                .unwrap(),
        )
    };
    for floor in 0..5 {
        play(&mut director, floor);
    }
    // An event that no decision has used yet is part of the log too.
    director.push_event("rat", "NoiseHeard", 1.0).unwrap();
    let mut continued = DirectorCore::from_log(&director.log()).unwrap();
    assert_eq!(continued.run_seed(), 12);
    for floor in 5..15 {
        assert_eq!(play(&mut director, floor), play(&mut continued, floor));
    }
    assert_eq!(director.log(), continued.log());

    assert!(DirectorCore::from_log("").is_err());
    let log = director.log();
    let other_version = log.replacen("version ", "version 9", 1);
    assert_ne!(other_version, log);
    assert!(DirectorCore::from_log(&other_version).is_err());
}

/// The table of `docs/game-session.md`: a pair that agrees, with 30 % for `11`, after one
/// of them fades.
#[test]
fn session_fade_matches_the_table_of_the_design() {
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    for (amount, odds) in [(0.0, 0.3), (0.25, 0.35), (0.5, 0.4), (1.0, 0.5)] {
        let mut core = SessionCore::new_mixed(3, 0).unwrap();
        core.prepare(&[0], &[7.0, 3.0]).unwrap();
        core.apply_gate("CX", &[0, 2]).unwrap();
        core.fade(0, amount).unwrap();
        close(core.probability(0).unwrap(), odds);
        close(core.probability(2).unwrap(), 0.3);
        close(core.probability(1).unwrap(), 0.0);
        let link = (1.0 - amount) * 0.21 / (odds * (1.0 - odds) * 0.21f64).sqrt();
        close(core.correlation(0, 2).unwrap(), link);
    }
}

#[test]
fn mixed_session_agrees_with_a_pure_one_until_it_fades() {
    for seed in 0..50 {
        let mut pure = SessionCore::new(3, seed).unwrap();
        let mut mixed = SessionCore::new_mixed(3, seed).unwrap();
        for core in [&mut pure, &mut mixed] {
            core.prepare(&[2, 0], &[5.0, 3.0, 2.0]).unwrap();
            core.apply_gate("CX", &[0, 1]).unwrap();
            core.rotate("RY", 1, 0.8).unwrap();
        }
        let odds = pure.probabilities().unwrap();
        for (a, b) in odds.iter().zip(mixed.probabilities().unwrap()) {
            assert!((a - b).abs() < 1e-12);
        }
        for q in 0..3 {
            assert_eq!(pure.measure(q).unwrap(), mixed.measure(q).unwrap());
        }
    }
}

#[test]
fn session_fade_refusals_leave_the_session_as_it_was() {
    assert!(SessionCore::new_mixed(MAX_MIXED_QUBITS, 0).is_ok());
    assert!(SessionCore::new_mixed(MAX_MIXED_QUBITS + 1, 0).is_err());
    let mut pure = SessionCore::new(1, 0).unwrap();
    assert!(pure.fade(0, 0.5).unwrap_err().contains("create_mixed"));
    let mut core = SessionCore::new_mixed(2, 0).unwrap();
    core.apply_gate("H", &[0]).unwrap();
    let before = core.save().unwrap();
    for (q, amount) in [(2, 0.5), (0, -0.1), (0, 1.1), (0, f64::NAN)] {
        assert!(core.fade(q, amount).is_err(), "{q} {amount}");
    }
    assert!(core.amplitudes().is_err());
    assert_eq!(core.save().unwrap(), before);
}

#[test]
fn session_error_cases() {
    // Excessive qubit count fails without panicking.
    assert!(SessionCore::new(100, 0).is_err());

    let mut session = SessionCore::new(2, 7).expect("valid 2-qubit session");

    // Unknown gate names.
    for bad_gate in ["RX", "I", "h", "cx", ""] {
        assert!(
            session.apply_gate(bad_gate, &[0]).is_err(),
            "gate {bad_gate:?} should be rejected"
        );
    }

    // Wrong arity.
    assert!(session.apply_gate("H", &[]).is_err());
    assert!(session.apply_gate("H", &[0, 1]).is_err());
    assert!(session.apply_gate("CX", &[0]).is_err());
    assert!(session.apply_gate("CZ", &[0, 1, 2]).is_err());

    assert!(session.apply_gate("SWAP", &[0]).is_err());

    // Rotations: unknown names and angles that are not finite.
    for bad in ["H", "rx", "R", ""] {
        assert!(session.rotate(bad, 0, 0.1).is_err(), "rotation {bad:?}");
    }
    assert!(session.rotate("RX", 0, f64::NAN).is_err());
    assert!(session.rotate("P", 0, f64::INFINITY).is_err());
    assert!(session.rotate("RY", 2, 0.1).is_err());

    // Correlation.
    assert!(session.correlation(0, 0).is_err());
    assert!(session.correlation(0, 2).is_err());
    assert!(session.correlation(2, 0).is_err());

    // Qubit out of range.
    assert!(session.apply_gate("H", &[2]).is_err());
    assert!(session.apply_gate("CX", &[0, 2]).is_err());
    assert!(session.apply_gate("CZ", &[2, 0]).is_err());
    assert!(session.measure(2).is_err());
    assert!(session.reset(2).is_err());
    assert!(session.probability(2).is_err());

    // Two-qubit gate with equal qubits.
    assert!(session.apply_gate("CX", &[0, 0]).is_err());
    assert!(session.apply_gate("CZ", &[1, 1]).is_err());
}

#[test]
fn puzzle_error_cases() {
    let mut puzzle = PuzzleCore::new();

    // Level index out of range leaves current level intact.
    let count = puzzle.level_count();
    assert!(puzzle.load_level(count).is_err());
    assert!(puzzle.load_level(999).is_err());
    assert_eq!(puzzle.level_info().index, 0);

    // Level 0 (Flip): 1 qubit, 2 columns, budget 1, allowed [X].
    // Unknown gate name.
    assert!(puzzle.place(0, 0, "Y", None).is_err());
    assert!(puzzle.place(0, 0, "x", None).is_err());

    // Gate not allowed in this level.
    assert!(puzzle.place(0, 0, "H", None).is_err());
    assert!(puzzle.place(0, 0, "Z", None).is_err());

    // Qubit and column out of range.
    assert!(puzzle.place(0, 1, "X", None).is_err());
    assert!(puzzle.place(2, 0, "X", None).is_err());
    assert!(puzzle.clear(0, 1).is_err());
    assert!(puzzle.clear(2, 0).is_err());

    // Slot occupied and budget exceeded.
    puzzle.place(0, 0, "X", None).unwrap();
    assert!(puzzle.place(0, 0, "X", None).is_err());
    assert!(puzzle.place(1, 0, "X", None).is_err());

    // Level 2 (Bell): 2 qubits, allowed [H, CX].
    puzzle.load_level(2).unwrap();
    // Gate not allowed in Bell.
    assert!(puzzle.place(0, 0, "CZ", Some(1)).is_err());
    assert!(puzzle.place(0, 0, "X", None).is_err());
    // Two-qubit gate with equal qubits.
    assert!(puzzle.place(0, 0, "CX", Some(0)).is_err());
    assert!(puzzle.place(0, 1, "CX", Some(1)).is_err());
    // Partner out of range.
    assert!(puzzle.place(0, 0, "CX", Some(2)).is_err());
    // Wrong arity.
    assert!(puzzle.place(0, 0, "H", Some(1)).is_err());
    assert!(puzzle.place(0, 0, "CX", None).is_err());
}

#[test]
fn director_parity_with_qcore_director_and_replay() {
    let seed = 42u64;
    let weights = [0.1, 0.5, 0.2, 0.2];
    let loot_names: Vec<String> = ["common", "uncommon", "rare", "legendary"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let loot_weights = [0.55, 0.25, 0.15, 0.05];

    let mut core = DirectorCore::new(seed);
    let mut direct = Director::new(seed);
    assert_eq!(core.run_seed(), direct.run_seed());

    core.set_disposition("goblin", weights).unwrap();
    direct
        .set_disposition("goblin", Disposition::new(weights).unwrap())
        .unwrap();

    core.push_event("goblin", "PlayerNear", 0.8).unwrap();
    direct
        .push_event("goblin", Event::new(EventKind::PlayerNear, 0.8).unwrap())
        .unwrap();

    let core_dist = core.intent_distribution("goblin").unwrap();
    let direct_dist = direct.intent_distribution("goblin").unwrap();
    assert_f64_slice_bitwise_eq(&core_dist, &direct_dist, "intent_distribution");

    let core_intent = core.decide("goblin").unwrap();
    let direct_intent = direct.decide("goblin").unwrap();
    assert_eq!(core_intent, direct_intent.as_str());

    let members = vec!["goblin".to_owned(), "scout".to_owned()];
    let core_pack = core.decide_pack("pack_1", &members, 0.7).unwrap();
    let direct_pack = direct
        .decide_pack("pack_1", &["goblin", "scout"], 0.7)
        .unwrap();
    let direct_pack_names: Vec<String> = direct_pack
        .iter()
        .map(|intent| intent.as_str().to_owned())
        .collect();
    assert_eq!(core_pack, direct_pack_names);

    let factors = vec![("storm".to_owned(), 0.8), ("richness".to_owned(), 0.25)];
    let links = vec![(0usize, 1usize, 0.35)];
    let core_world = core.generate_world("world_1", &factors, &links).unwrap();
    let direct_spec = WorldSpec::new(
        vec![
            Factor {
                name: "storm".to_owned(),
                prior: 0.8,
            },
            Factor {
                name: "richness".to_owned(),
                prior: 0.25,
            },
        ],
        vec![Link {
            from: 0,
            to: 1,
            strength: 0.35,
        }],
    )
    .unwrap();
    let direct_world = direct.generate_world("world_1", &direct_spec).unwrap();
    let direct_world_pairs: Vec<(String, bool)> = direct_world
        .names()
        .iter()
        .cloned()
        .zip(direct_world.values().iter().copied())
        .collect();
    assert_eq!(core_world, direct_world_pairs);

    let (core_loot_idx, core_loot_name) = core
        .roll_loot("chest_1", &loot_names, &loot_weights, 0.5)
        .unwrap();
    let direct_table = LootTable::new(
        loot_names
            .iter()
            .zip(loot_weights.iter())
            .map(|(name, &weight)| LootItem {
                name: name.clone(),
                weight,
            })
            .collect(),
    )
    .unwrap();
    let direct_loot_idx = direct.roll_loot("chest_1", &direct_table, 0.5).unwrap();
    assert_eq!(core_loot_idx, direct_loot_idx);
    assert_eq!(core_loot_name, loot_names[direct_loot_idx]);

    // Logs must match byte for byte.
    let core_log = core.log();
    let direct_log = direct.log();
    assert_eq!(core_log, direct_log);

    // Pin the exact seed-42 outcomes mirrored in examples/godot-puzzle/tests/headless_check.gd.
    assert_eq!(core_intent, "Chase");
    assert_eq!(core_pack, vec!["Chase".to_owned(), "Chase".to_owned()]);
    assert_eq!(
        core_world,
        vec![("storm".to_owned(), true), ("richness".to_owned(), false)]
    );
    assert_eq!((core_loot_idx, core_loot_name.as_str()), (2, "rare"));

    // Valid replay reports exact line and decision counts.
    let info = DirectorCore::replay(&core_log).expect("produced log must replay cleanly");
    assert_eq!(
        info,
        ReplayInfo {
            lines: 9,
            decisions: 4,
        }
    );

    // Tampering with line 6 (the `decide` line) fails with line = Some(6).
    let other_intent = if core_intent == "Patrol" {
        "Chase"
    } else {
        "Patrol"
    };
    let mut lines: Vec<String> = core_log.lines().map(str::to_owned).collect();
    assert!(lines[5].starts_with("decide goblin 0 "));
    lines[5] = format!("decide goblin 0 {other_intent}");
    let mut tampered = lines.join("\n");
    tampered.push('\n');

    let failure = DirectorCore::replay(&tampered).expect_err("tampered log must fail replay");
    let direct_err = Director::replay(&tampered).expect_err("direct replay must also fail");
    assert_eq!(failure.line, Some(6));
    assert_eq!(failure.message, direct_err.to_string());

    // Header errors carry no line number.
    let missing = DirectorCore::replay("").expect_err("empty log must fail replay");
    assert_eq!(missing.line, None);
    assert!(!missing.message.is_empty());
}

#[test]
fn director_decoherence_parity_and_replay() {
    let seed = 2026u64;
    let mut core = DirectorCore::new(seed);
    let mut direct = Director::new(seed);
    assert_eq!(core.decoherence("guard"), 0.0);

    for (key, weights) in [
        ("guard", [0.2, 0.5, 0.2, 0.1]),
        ("scout", [0.4, 0.3, 0.2, 0.1]),
    ] {
        core.set_disposition(key, weights).unwrap();
        direct
            .set_disposition(key, Disposition::new(weights).unwrap())
            .unwrap();
    }
    core.set_decoherence("guard", 0.4).unwrap();
    direct.set_decoherence("guard", 0.4).unwrap();
    assert_eq!(core.decoherence("guard"), 0.4);
    assert_eq!(core.decoherence("scout"), 0.0);

    let members = vec!["guard".to_owned(), "scout".to_owned()];
    for turn in 0..10 {
        for key in ["guard", "scout"] {
            core.push_event(key, "PlayerNear", 0.9).unwrap();
            direct
                .push_event(key, Event::new(EventKind::PlayerNear, 0.9).unwrap())
                .unwrap();
        }
        if turn == 5 {
            core.set_decoherence("scout", 1.0).unwrap();
            direct.set_decoherence("scout", 1.0).unwrap();
        }
        assert_f64_slice_bitwise_eq(
            &core.intent_distribution("guard").unwrap(),
            &direct.intent_distribution("guard").unwrap(),
            "intent_distribution",
        );
        assert_eq!(
            core.decide("guard").unwrap(),
            direct.decide("guard").unwrap().as_str()
        );
        let direct_pack: Vec<String> = direct
            .decide_pack("pack", &["guard", "scout"], 0.6)
            .unwrap()
            .iter()
            .map(|intent| intent.as_str().to_owned())
            .collect();
        assert_eq!(
            core.decide_pack("pack", &members, 0.6).unwrap(),
            direct_pack
        );
    }

    // At full strength the distribution is uniform whatever the events.
    core.push_event("scout", "Damaged", 2.0).unwrap();
    direct
        .push_event("scout", Event::new(EventKind::Damaged, 2.0).unwrap())
        .unwrap();
    assert_eq!(core.intent_distribution("scout").unwrap(), vec![0.25; 4]);

    let log = core.log();
    assert_eq!(log, direct.log());
    assert!(log.contains("\ndecoherence guard 0.4\n"));
    assert!(log.contains("\ndecoherence scout 1\n"));
    let info = DirectorCore::replay(&log).expect("log with decoherence must replay");
    assert_eq!(info.decisions, 20);

    // A tampered strength is rejected at its line.
    let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
    let idx = lines
        .iter()
        .position(|line| line == "decoherence guard 0.4")
        .unwrap();
    lines[idx] = "decoherence guard 1.5".to_owned();
    let mut tampered = lines.join("\n");
    tampered.push('\n');
    let failure = DirectorCore::replay(&tampered).expect_err("out-of-range strength");
    assert_eq!(failure.line, Some(idx + 1));
    assert_eq!(
        failure.message,
        Director::replay(&tampered).unwrap_err().to_string()
    );

    // Invalid strengths and keys are errors and leave the log unchanged.
    let before = core.log();
    for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        let err = core
            .set_decoherence("guard", bad)
            .expect_err("invalid strength");
        assert!(err.contains("decoherence"), "{err}");
    }
    assert!(core.set_decoherence("bad key", 0.5).is_err());
    assert_eq!(core.log(), before);
    assert_eq!(core.decoherence("guard"), 0.4);
}

#[test]
fn director_seed_from_negative_i64_round_trips_and_matches_u64() {
    let seed = seed_from_i64(-1);
    assert_eq!(seed, u64::MAX);
    assert_eq!(seed_to_i64(seed), -1);

    let mut core = DirectorCore::new(seed);
    let mut direct = Director::new(u64::MAX);
    assert_eq!(core.run_seed(), u64::MAX);

    core.set_disposition("enemy", [0.25, 0.25, 0.25, 0.25])
        .unwrap();
    direct
        .set_disposition("enemy", Disposition::new([0.25, 0.25, 0.25, 0.25]).unwrap())
        .unwrap();
    core.push_event("enemy", "NoiseHeard", 0.5).unwrap();
    direct
        .push_event("enemy", Event::new(EventKind::NoiseHeard, 0.5).unwrap())
        .unwrap();

    assert_eq!(
        core.decide("enemy").unwrap(),
        direct.decide("enemy").unwrap().as_str()
    );
    assert_eq!(core.log(), direct.log());
    assert!(DirectorCore::replay(&core.log()).is_ok());
}

#[test]
fn director_stream_seed_matches_qcore_director_and_writes_no_log() {
    for run_seed in [0_u64, 42, u64::MAX] {
        let core = DirectorCore::new(run_seed);
        let log_before = core.log();
        for key in ["map:f1", "map:f2", "world:f1", "f1:e0", ""] {
            assert_eq!(
                core.stream_seed(key),
                qcore_director::stream_seed(run_seed, key),
                "run_seed {run_seed}, key {key:?}"
            );
        }
        assert_ne!(core.stream_seed("map:f1"), core.stream_seed("map:f2"));
        if run_seed == 42 {
            // Pinned in examples/godot-puzzle/tests/headless_check.gd.
            assert_eq!(
                seed_to_i64(core.stream_seed("map:f1")),
                3_264_469_961_220_370_510
            );
        }
        assert_eq!(core.log(), log_before);
    }
    assert_ne!(
        DirectorCore::new(1).stream_seed("map:f1"),
        DirectorCore::new(2).stream_seed("map:f1")
    );
}

#[test]
fn director_error_cases_and_unknown_event_lists_valid_names() {
    let mut core = DirectorCore::new(7);
    let baseline = core.log();

    // Unknown event kind error must list all five valid names.
    let err = core
        .push_event("goblin", "Dance", 0.5)
        .expect_err("unknown event kind must fail");
    for valid in [
        "NoiseHeard",
        "PlayerNear",
        "Damaged",
        "AllyDown",
        "PlayerGone",
    ] {
        assert!(
            err.contains(valid),
            "unknown event error {err:?} must mention valid name {valid:?}"
        );
    }

    // Keys containing whitespace are rejected across every method without mutating log.
    let bad_key = "bad key";
    assert!(core.set_disposition(bad_key, [0.25; 4]).is_err());
    assert!(core.push_event(bad_key, "PlayerNear", 0.5).is_err());
    assert!(core.intent_distribution(bad_key).is_err());
    assert!(core.decide(bad_key).is_err());
    assert!(core
        .decide_pack(bad_key, &["goblin".to_owned()], 0.5)
        .is_err());
    assert!(core
        .decide_pack("pack_ok", &[bad_key.to_owned()], 0.5)
        .is_err());
    assert!(core
        .generate_world(bad_key, &[("storm".to_owned(), 0.5)], &[])
        .is_err());
    assert!(core
        .roll_loot(bad_key, &["a".to_owned(), "b".to_owned()], &[0.5, 0.5], 0.0,)
        .is_err());

    // Mismatched loot names / weights length is rejected.
    assert!(core
        .roll_loot("chest", &["a".to_owned()], &[0.5, 0.5], 0.0)
        .is_err());

    assert_eq!(core.log(), baseline);
}
