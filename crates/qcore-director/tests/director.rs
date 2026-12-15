use std::error::Error;

use qcore_director::{
    distribution_qubits, prepare_distribution, stream_seed, DirectorError, MAX_DISTRIBUTION_QUBITS,
};
use qcore_ir::{Gate, IrError, Op};
use qcore_rt::Session;
use qcore_sim::{RandomSource, SeededRng};

fn assert_only_ry_and_cx(ops: &[Op]) {
    for op in ops {
        assert!(
            matches!(
                op,
                Op::Gate {
                    gate: Gate::Ry(_),
                    ..
                } | Op::Cx { .. }
            ),
            "unexpected op in prepared circuit: {op:?}"
        );
    }
}

fn check_prepared_distribution(weights: &[f64]) {
    let k = distribution_qubits(weights.len());
    let circuit = prepare_distribution(weights).expect("valid weights must prepare");

    assert_eq!(circuit.num_qubits(), k);
    assert_eq!(circuit.num_clbits(), 0);
    assert_only_ry_and_cx(circuit.ops());

    let mut session = Session::new(k, 0).expect("session must construct");
    session.apply(&circuit).expect("circuit must apply");
    let probs = session.probabilities().expect("probabilities must succeed");
    let amps = session.amplitudes().expect("amplitudes must succeed");

    let num_outcomes = 1usize << k;
    assert_eq!(probs.len(), num_outcomes);
    assert_eq!(amps.len(), num_outcomes);

    let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
    let total: f64 = weights.iter().map(|&w| w / max_w).sum();

    for i in 0..num_outcomes {
        let expected_p = if i < weights.len() {
            (weights[i] / max_w) / total
        } else {
            0.0
        };
        assert!(
            (probs[i] - expected_p).abs() < 1e-12,
            "len={}, outcome {i}: got prob {}, expected {expected_p}",
            weights.len(),
            probs[i]
        );
        // Real non-negative amplitude check also catches sign flips in controlled-Ry order.
        let expected_amp = expected_p.sqrt();
        assert!(
            (amps[i].re - expected_amp).abs() < 1e-12 && amps[i].im.abs() < 1e-12,
            "len={}, outcome {i}: got amp {:?}, expected ({expected_amp}, 0)",
            weights.len(),
            amps[i]
        );
    }
}

#[test]
fn distribution_qubits_matches_ceil_log2_with_floor_one() {
    assert_eq!(MAX_DISTRIBUTION_QUBITS, 4);
    let expected = [
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (6, 3),
        (7, 3),
        (8, 3),
        (9, 4),
        (10, 4),
        (16, 4),
        (17, 5),
    ];
    for (len, qubits) in expected {
        assert_eq!(distribution_qubits(len), qubits, "len={len}");
    }
}

#[test]
fn prepare_distribution_fixed_and_random_lengths_1_to_16() {
    let mut rng = SeededRng::new(2026_0275);

    for len in 1..=16 {
        // Fixed asymmetric weight vector so every branch has distinct angles.
        let fixed: Vec<f64> = (0..len)
            .map(|i| {
                let x = (i + 1) as f64;
                x * x + 0.3 * x
            })
            .collect();
        check_prepared_distribution(&fixed);

        // Three pseudo-random weight vectors per length.
        for _ in 0..3 {
            let mut weights = Vec::with_capacity(len);
            for _ in 0..len {
                // Keep weights strictly positive in [0.01, 10.01) so every branch is exercised.
                weights.push(0.01 + 10.0 * rng.next_f64());
            }
            check_prepared_distribution(&weights);
        }
    }
}

#[test]
fn prepare_distribution_single_weight_and_point_distributions() {
    // One weight gives a 1-qubit circuit with no gates (probability 1 for outcome 0).
    let single = prepare_distribution(&[5.0]).expect("single positive weight");
    assert_eq!(single.num_qubits(), 1);
    assert_eq!(single.num_clbits(), 0);
    assert!(single.ops().is_empty(), "single weight must emit no gates");
    check_prepared_distribution(&[5.0]);

    // Outcome 0 point distribution on 4 qubits needs no gates.
    let mut point0 = vec![0.0; 16];
    point0[0] = 1.0;
    let c0 = prepare_distribution(&point0).expect("point0");
    assert!(
        c0.ops().is_empty(),
        "outcome-0 point distribution needs no gates"
    );
    check_prepared_distribution(&point0);

    // Every basis state 0..16 as a point distribution.
    for target in 0..16 {
        let mut weights = vec![0.0; 16];
        weights[target] = 1.0;
        check_prepared_distribution(&weights);
    }

    // Extreme finite scales do not overflow or underflow normalization.
    check_prepared_distribution(&[1e308, 1e308, 0.5e308]);
    check_prepared_distribution(&[1e-308, 3e-308]);

    // Sparse mixtures of zero and positive weights.
    check_prepared_distribution(&[0.0, 2.0, 0.0, 3.0]);
    check_prepared_distribution(&[0.0, 0.0, 5.0, 0.0, 1.0, 0.0, 7.0]);
}

#[test]
fn prepare_distribution_controlled_ry_order_matches_closed_form() {
    // Asymmetric 2-qubit and 3-qubit distributions where every control branch
    // has a distinct nonzero angle, verifying both probabilities and positive
    // real amplitudes (a reversed Ry(a)/Ry(b) order flips amplitude signs on
    // control = 1 branches).
    check_prepared_distribution(&[1.0, 4.0, 9.0, 2.0]);
    check_prepared_distribution(&[1.0, 2.0, 5.0, 3.0, 7.0, 11.0, 4.0, 6.0]);
}

#[test]
fn prepare_distribution_error_cases() {
    assert_eq!(prepare_distribution(&[]), Err(DirectorError::EmptyWeights));

    let seventeen = vec![1.0; 17];
    assert_eq!(
        prepare_distribution(&seventeen),
        Err(DirectorError::TooManyWeights { len: 17, max: 16 })
    );

    assert_eq!(
        prepare_distribution(&[1.0, -0.5, 2.0]),
        Err(DirectorError::InvalidWeight {
            index: 1,
            value: -0.5,
        })
    );

    let nan_err = prepare_distribution(&[1.0, f64::NAN]).expect_err("NaN weight must fail");
    assert!(
        matches!(nan_err, DirectorError::InvalidWeight { index: 1, value } if value.is_nan()),
        "unexpected error for NaN: {nan_err:?}"
    );

    assert_eq!(
        prepare_distribution(&[f64::INFINITY, 1.0]),
        Err(DirectorError::InvalidWeight {
            index: 0,
            value: f64::INFINITY,
        })
    );

    assert_eq!(
        prepare_distribution(&[1.0, f64::NEG_INFINITY]),
        Err(DirectorError::InvalidWeight {
            index: 1,
            value: f64::NEG_INFINITY,
        })
    );

    assert_eq!(
        prepare_distribution(&[0.0, 0.0, 0.0]),
        Err(DirectorError::ZeroTotalWeight)
    );

    // Display and Error::source coverage.
    assert!(!DirectorError::EmptyWeights.to_string().is_empty());
    let ir_err: DirectorError = IrError::NonFiniteAngle.into();
    assert!(ir_err.source().is_some());
    assert!(DirectorError::ZeroTotalWeight.source().is_none());
}

#[test]
fn stream_seed_properties_and_pinned_values() {
    // Pinned outputs for the documented FNV-1a + SeededRng derivation.
    // Any change here breaks replay compatibility.
    const PINNED: [(u64, &str, u64); 3] = [
        (0, "world", 0x1016_3b9a_fafb_f493),
        (42, "enemy:goblin-1", 0xe893_3be5_f914_3db9),
        (0x1234_5678_9abc_def0, "loot:room-3", 0xbb2f_ef7e_99be_7817),
    ];
    for (run_seed, key, expected) in PINNED {
        assert_eq!(
            stream_seed(run_seed, key),
            expected,
            "pinned stream_seed mismatch for ({run_seed:#x}, {key:?})"
        );
    }

    // Equal inputs produce equal seeds.
    assert_eq!(
        stream_seed(42, "enemy:goblin-1"),
        stream_seed(42, "enemy:goblin-1")
    );

    // Different keys produce different seeds.
    assert_ne!(
        stream_seed(42, "enemy:goblin-1"),
        stream_seed(42, "enemy:goblin-2")
    );
    assert_ne!(stream_seed(0, ""), stream_seed(0, "world"));

    // Different run seeds produce different seeds.
    assert_ne!(
        stream_seed(42, "enemy:goblin-1"),
        stream_seed(43, "enemy:goblin-1")
    );
    assert_ne!(stream_seed(0, "world"), stream_seed(1, "world"));

    // Calling stream_seed for ten other keys in between changes nothing.
    let before = stream_seed(99, "pack:alpha");
    for i in 0..10 {
        let _ = stream_seed(99, &format!("distractor:{i}"));
    }
    let after = stream_seed(99, "pack:alpha");
    assert_eq!(before, after);
}
