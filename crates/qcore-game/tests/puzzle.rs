use std::str::FromStr;

use qcore_game::{
    evaluate, levels, Board, GameError, Gate, Level, Placement, Slot, DEFAULT_TOLERANCE,
};
use qcore_ir::{Gate as IrGate, Op};

#[test]
fn gate_parse_and_display_round_trip() {
    let expected = [
        (Gate::H, "H", 1),
        (Gate::X, "X", 1),
        (Gate::Z, "Z", 1),
        (Gate::S, "S", 1),
        (Gate::T, "T", 1),
        (Gate::CX, "CX", 2),
        (Gate::CZ, "CZ", 2),
    ];

    assert_eq!(Gate::ALL.len(), expected.len());
    for (gate, id, arity) in expected {
        assert_eq!(gate.as_str(), id);
        assert_eq!(gate.to_string(), id);
        assert_eq!(Gate::from_str(id), Ok(gate));
        assert_eq!(gate.arity(), arity);
        assert_eq!(gate.is_two_qubit(), arity == 2);
    }

    for bad in ["", "h", "Y", "CNOT", "SWAP", "RX", "cx"] {
        assert_eq!(
            Gate::from_str(bad),
            Err(GameError::UnknownGate { id: bad.to_owned() })
        );
    }
}

#[test]
fn reference_solutions_match_analytic_targets_and_solve_all_levels() {
    // The first four levels keep their M18 data; tests/campaign.rs covers the rest.
    let all_levels = levels();
    assert_eq!(all_levels.len(), 12);

    let expected_targets: [(&str, &[f64]); 4] = [
        ("flip", &[0.0, 1.0]),
        ("coin", &[0.5, 0.5]),
        ("bell", &[0.5, 0.0, 0.0, 0.5]),
        ("interference", &[0.0, 1.0]),
    ];

    for (level, (expected_id, analytic)) in all_levels.iter().zip(expected_targets) {
        assert_eq!(level.id, expected_id);
        assert_eq!(level.target, analytic);
        assert_eq!(level.tolerance, DEFAULT_TOLERANCE);

        let board = level.solved_board().expect("reference solution must place");
        let eval = evaluate(&board, level).expect("reference solution must evaluate");

        assert!(eval.solved, "level {} must be solved", level.id);
        assert!(
            eval.max_diff < 1e-12,
            "level {} max_diff {} exceeded 1e-12",
            level.id,
            eval.max_diff
        );
        for (got, want) in eval.probabilities.iter().zip(analytic) {
            assert!(
                (got - want).abs() < 1e-12,
                "level {}: got {got}, want {want}",
                level.id
            );
        }
    }
}

#[test]
fn empty_board_does_not_solve_any_level() {
    for level in levels() {
        let board = level.board().expect("level board must construct");
        let eval = evaluate(&board, &level).expect("empty board must evaluate");
        assert!(
            !eval.solved,
            "empty board unexpectedly solved level {}",
            level.id
        );
        assert!(eval.max_diff > level.tolerance);
    }
}

#[test]
fn interference_trap_hh_does_not_solve() {
    let interference = levels()
        .into_iter()
        .find(|l| l.id == "interference")
        .expect("interference level exists");

    let mut board = interference.board().expect("board constructs");
    board
        .place(Placement::single(0, Gate::H, 0))
        .expect("first H places");
    board
        .place(Placement::single(1, Gate::H, 0))
        .expect("second H places");

    let eval = evaluate(&board, &interference).expect("evaluates");
    assert!(!eval.solved, "H H must not solve Interference");
    assert!((eval.probabilities[0] - 1.0).abs() < 1e-12);
    assert!(eval.probabilities[1].abs() < 1e-12);
    assert!((eval.max_diff - 1.0).abs() < 1e-12);
}

#[test]
fn win_comparison_respects_tolerance_boundary() {
    let base = Level {
        id: "boundary".to_owned(),
        name: "Boundary".to_owned(),
        num_qubits: 1,
        num_columns: 1,
        gate_budget: 1,
        allowed_gates: vec![Gate::H],
        target: vec![0.0, 1.0],
        tolerance: 0.4,
        solution: vec![],
        noise: None,
    };

    let mut board = base.board().expect("board constructs");
    board
        .place(Placement::single(0, Gate::H, 0))
        .expect("H places");

    // H|0> has probabilities [0.5, 0.5], so max_diff to [0.0, 1.0] is 0.5.
    let eval_strict = evaluate(&board, &base).expect("evaluates");
    assert!((eval_strict.max_diff - 0.5).abs() < 1e-12);
    assert!(
        !eval_strict.solved,
        "max_diff 0.5 must not pass tolerance 0.4"
    );

    let mut level_at_boundary = base.clone();
    level_at_boundary.tolerance = 0.5 + 1e-12;
    let eval_pass = evaluate(&board, &level_at_boundary).expect("evaluates");
    assert!(
        eval_pass.solved,
        "max_diff 0.5 must pass tolerance 0.5 + 1e-12"
    );
}

#[test]
fn outcome_index_uses_little_endian_qubit_ordering() {
    let mut board_q0 = Board::new(2, 1).expect("board constructs");
    board_q0
        .place(Placement::single(0, Gate::X, 0))
        .expect("X on q0");
    let level_q0 = Level {
        id: "q0".to_owned(),
        name: "Q0".to_owned(),
        num_qubits: 2,
        num_columns: 1,
        gate_budget: 1,
        allowed_gates: vec![Gate::X],
        target: vec![0.0, 1.0, 0.0, 0.0],
        tolerance: DEFAULT_TOLERANCE,
        solution: vec![],
        noise: None,
    };
    let eval0 = evaluate(&board_q0, &level_q0).expect("evaluates");
    assert!(eval0.solved);
    assert!(eval0.max_diff < 1e-12);

    let mut board_q1 = Board::new(2, 1).expect("board constructs");
    board_q1
        .place(Placement::single(0, Gate::X, 1))
        .expect("X on q1");
    let level_q1 = Level {
        target: vec![0.0, 0.0, 1.0, 0.0],
        ..level_q0
    };
    let eval1 = evaluate(&board_q1, &level_q1).expect("evaluates");
    assert!(eval1.solved);
    assert!(eval1.max_diff < 1e-12);
}

#[test]
fn to_circuit_emits_column_by_column_and_ascending_qubit_order() {
    let mut board = Board::new(3, 2).expect("board constructs");
    // Place out of order within column 0 and across columns.
    board
        .place(Placement::single(1, Gate::T, 2))
        .expect("T on col 1 q2");
    board
        .place(Placement::single(0, Gate::Z, 2))
        .expect("Z on col 0 q2");
    board
        .place(Placement::single(0, Gate::H, 0))
        .expect("H on col 0 q0");
    board
        .place(Placement::single(0, Gate::S, 1))
        .expect("S on col 0 q1");
    board
        .place(Placement::two_qubit(1, Gate::CZ, 1, 0))
        .expect("CZ(1, 0) on col 1");

    let circuit = board.to_circuit().expect("circuit builds");
    assert_eq!(
        circuit.ops(),
        &[
            Op::Gate {
                gate: IrGate::H,
                target: 0,
            },
            Op::Gate {
                gate: IrGate::S,
                target: 1,
            },
            Op::Gate {
                gate: IrGate::Z,
                target: 2,
            },
            Op::Cz { a: 1, b: 0 },
            Op::Gate {
                gate: IrGate::T,
                target: 2,
            },
        ]
    );
}

#[test]
fn to_circuit_column_order_affects_bell_state() {
    let bell = levels()
        .into_iter()
        .find(|l| l.id == "bell")
        .expect("bell level exists");

    // Reversed columns: CX in col 0, H in col 1 -> |+0> ([0.5, 0.5, 0, 0]), not Bell.
    let mut reversed = bell.board().expect("board constructs");
    reversed
        .place(Placement::two_qubit(0, Gate::CX, 0, 1))
        .expect("CX col 0");
    reversed
        .place(Placement::single(1, Gate::H, 0))
        .expect("H col 1");

    let eval = evaluate(&reversed, &bell).expect("evaluates");
    assert!(!eval.solved);
    assert!((eval.probabilities[0] - 0.5).abs() < 1e-12);
    assert!((eval.probabilities[1] - 0.5).abs() < 1e-12);
    assert!(eval.probabilities[2].abs() < 1e-12);
    assert!(eval.probabilities[3].abs() < 1e-12);
}

#[test]
fn clear_removes_single_and_both_ends_of_two_qubit_gate() {
    let mut board = Board::new(2, 2).expect("board constructs");
    board
        .place(Placement::two_qubit(0, Gate::CX, 0, 1))
        .expect("CX places");
    assert_eq!(board.gate_count(), 1);
    assert_eq!(
        board.slot(0, 0),
        Ok(Some(Slot::TwoQubitPrimary {
            gate: Gate::CX,
            partner: 1,
        }))
    );
    assert_eq!(
        board.slot(0, 1),
        Ok(Some(Slot::TwoQubitPartner {
            gate: Gate::CX,
            primary: 0,
        }))
    );

    // Clear via the partner end; both slots must clear and budget count must drop.
    board.clear(0, 1).expect("clear partner end");
    assert_eq!(board.gate_count(), 0);
    assert_eq!(board.slot(0, 0), Ok(None));
    assert_eq!(board.slot(0, 1), Ok(None));

    // Clearing an empty slot is a no-op.
    board.clear(0, 0).expect("clear empty slot");
    assert_eq!(board.gate_count(), 0);

    // Re-placing and clearing via the primary end also clears both slots.
    board
        .place(Placement::two_qubit(0, Gate::CZ, 1, 0))
        .expect("CZ places");
    board.clear(0, 1).expect("clear primary end");
    assert_eq!(board.gate_count(), 0);
    assert_eq!(board.slot(0, 0), Ok(None));
    assert_eq!(board.slot(0, 1), Ok(None));
}

#[test]
fn placement_and_board_error_cases() {
    // Invalid board dimensions.
    assert_eq!(
        Board::new(0, 1),
        Err(GameError::InvalidQubitCount { num_qubits: 0 })
    );
    assert_eq!(
        Board::new(5, 1),
        Err(GameError::InvalidQubitCount { num_qubits: 5 })
    );
    assert_eq!(
        Board::new(1, 0),
        Err(GameError::InvalidColumnCount { num_columns: 0 })
    );

    let mut board = Board::new(2, 2).expect("board constructs");

    // Column out of range.
    assert_eq!(
        board.place(Placement::single(2, Gate::H, 0)),
        Err(GameError::ColumnOutOfRange {
            column: 2,
            num_columns: 2,
        })
    );
    assert_eq!(
        board.clear(2, 0),
        Err(GameError::ColumnOutOfRange {
            column: 2,
            num_columns: 2,
        })
    );

    // Qubit out of range (primary and partner).
    assert_eq!(
        board.place(Placement::single(0, Gate::H, 2)),
        Err(GameError::QubitOutOfRange {
            qubit: 2,
            num_qubits: 2,
        })
    );
    assert_eq!(
        board.place(Placement::two_qubit(0, Gate::CX, 0, 2)),
        Err(GameError::QubitOutOfRange {
            qubit: 2,
            num_qubits: 2,
        })
    );

    // Equal qubits for two-qubit gate.
    assert_eq!(
        board.place(Placement::two_qubit(0, Gate::CX, 1, 1)),
        Err(GameError::DuplicateQubit { qubit: 1 })
    );

    // Arity mismatch.
    assert_eq!(
        board.place(Placement::single(0, Gate::CX, 0)),
        Err(GameError::InvalidGateArity {
            gate: Gate::CX,
            expected: 2,
            got: 1,
        })
    );
    assert_eq!(
        board.place(Placement::two_qubit(0, Gate::H, 0, 1)),
        Err(GameError::InvalidGateArity {
            gate: Gate::H,
            expected: 1,
            got: 2,
        })
    );

    // Slot already used (both single-qubit and partner end of two-qubit gate).
    board
        .place(Placement::two_qubit(0, Gate::CX, 0, 1))
        .expect("CX places");
    assert_eq!(
        board.place(Placement::single(0, Gate::H, 0)),
        Err(GameError::SlotOccupied {
            column: 0,
            qubit: 0,
        })
    );
    assert_eq!(
        board.place(Placement::single(0, Gate::H, 1)),
        Err(GameError::SlotOccupied {
            column: 0,
            qubit: 1,
        })
    );

    // Disallowed gate and gate budget exceeded on a level board.
    let flip = levels()
        .into_iter()
        .find(|l| l.id == "flip")
        .expect("flip level exists");
    let mut flip_board = flip.board().expect("flip board constructs");
    assert_eq!(
        flip_board.place(Placement::single(0, Gate::H, 0)),
        Err(GameError::GateNotAllowed { gate: Gate::H })
    );
    flip_board
        .place(Placement::single(0, Gate::X, 0))
        .expect("first X fits budget");
    assert_eq!(
        flip_board.place(Placement::single(1, Gate::X, 0)),
        Err(GameError::BudgetExceeded { budget: 1 })
    );
    // Clearing frees the budget again.
    flip_board.clear(0, 0).expect("clear frees budget");
    flip_board
        .place(Placement::single(1, Gate::X, 0))
        .expect("X fits again after clear");
}

#[test]
fn evaluate_error_cases() {
    let flip = levels()
        .into_iter()
        .find(|l| l.id == "flip")
        .expect("flip level exists");
    let two_qubit_board = Board::new(2, 1).expect("board constructs");

    assert_eq!(
        evaluate(&two_qubit_board, &flip),
        Err(GameError::BoardLevelMismatch {
            board_qubits: 2,
            level_qubits: 1,
        })
    );

    let one_qubit_board = Board::new(1, 1).expect("board constructs");
    let mut bad_target = flip.clone();
    bad_target.target = vec![1.0];
    assert!(matches!(
        evaluate(&one_qubit_board, &bad_target),
        Err(GameError::InvalidLevel { .. })
    ));

    let mut bad_tol = flip.clone();
    bad_tol.tolerance = -0.1;
    assert!(matches!(
        evaluate(&one_qubit_board, &bad_tol),
        Err(GameError::InvalidLevel { .. })
    ));

    let mut nan_tol = flip;
    nan_tol.tolerance = f64::NAN;
    assert!(matches!(
        evaluate(&one_qubit_board, &nan_tol),
        Err(GameError::InvalidLevel { .. })
    ));
}

#[test]
fn two_qubit_gate_keeps_control_and_target_when_control_is_the_higher_qubit() {
    // X on qubit 1 gives |10> (index 2); CX with control 1 and target 0 then gives |11>
    // (index 3). A swapped control and target would leave index 2 unchanged.
    let mut board = Board::new(2, 2).expect("board");
    board
        .place(Placement::single(0, Gate::X, 1))
        .expect("place X");
    board
        .place(Placement::two_qubit(1, Gate::CX, 1, 0))
        .expect("place CX");
    let level = Level {
        id: "reversed-control".to_owned(),
        name: "Reversed control".to_owned(),
        num_qubits: 2,
        num_columns: 2,
        gate_budget: 2,
        allowed_gates: vec![Gate::X, Gate::CX],
        target: vec![0.0, 0.0, 0.0, 1.0],
        tolerance: DEFAULT_TOLERANCE,
        solution: Vec::new(),
        noise: None,
    };
    let evaluation = evaluate(&board, &level).expect("evaluate");
    assert!(evaluation.solved, "max_diff {}", evaluation.max_diff);
}
