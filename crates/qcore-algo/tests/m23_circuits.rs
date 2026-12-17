//! Analytic tests for Suzuki product formulas above order 2 and iterative phase
//! estimation (`docs/variational-extensions.md`, D5–D6).

use num_complex::Complex64;
use qcore_algo::{
    append_controlled, append_trotter, iterative_phase_estimation, iterative_phase_estimation_from,
    phase_estimation_powers_from, phase_from_bits, trotter, AlgoError, TrotterOrder,
};
use qcore_ir::{Angle, Circuit, Observable, Op};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, MpsBackend, SeededRng, SimOptions, StateVector,
    StateVectorBackend,
};
use std::collections::BTreeMap;
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `H v` for an observable `H = Σ c_k P_k` (qubit 0 is bit 0 of the index).
fn apply_observable(obs: &Observable, v: &[Complex64]) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); v.len()];
    for (coeff, pauli) in obs.terms() {
        let (x, z) = (pauli.x_mask() as usize, pauli.z_mask() as usize);
        // P|i⟩ = i^{#Y} (−1)^{|i & z|} |i ^ x⟩ with Y = i X Z.
        let ys = (x & z).count_ones();
        let y_phase = Complex64::new(0.0, 1.0).powu(ys);
        for (i, &a) in v.iter().enumerate() {
            let sign = if (i & z).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            out[i ^ x] += a * y_phase * sign * *coeff;
        }
    }
    out
}

/// `e^{-iHt} v` by its Taylor series (converged to `1e-16` for the small `‖H t‖` used).
fn exact_time_evolution(obs: &Observable, t: f64, initial: &[Complex64]) -> Vec<Complex64> {
    let mut result = initial.to_vec();
    let mut term = initial.to_vec();
    let neg_i_t = Complex64::new(0.0, -t);
    for k in 1..=80 {
        let next = apply_observable(obs, &term);
        let scale = neg_i_t / (k as f64);
        let mut norm_sq = 0.0;
        for (slot, (r, n)) in term.iter_mut().zip(result.iter_mut().zip(next)) {
            let v = n * scale;
            *slot = v;
            *r += v;
            norm_sq += v.norm_sqr();
        }
        if norm_sq < 1e-34 {
            break;
        }
    }
    result
}

fn state_distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn prep_two_qubits() -> Circuit {
    let mut prep = Circuit::new(2, 0);
    prep.ry(0.7, 0)
        .unwrap()
        .h(1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .rz(-0.5, 1)
        .unwrap();
    prep
}

/// Distance between the Trotter state and the exact `e^{-iHt}` state (identity terms
/// restored as `e^{-i c_I t}`) after [`prep_two_qubits`].
fn trotter_error(
    obs: &Observable,
    identity: f64,
    t: f64,
    steps: usize,
    order: TrotterOrder,
) -> f64 {
    let prep = prep_two_qubits();
    let init = StateVector::from_circuit(&prep).unwrap();
    let exact = exact_time_evolution(obs, t, init.amplitudes());
    let mut c = prep;
    append_trotter(&mut c, &[0, 1], obs, t, steps, order, None).unwrap();
    let phase = Complex64::from_polar(1.0, -identity * t);
    let ours: Vec<Complex64> = StateVector::from_circuit(&c)
        .unwrap()
        .amplitudes()
        .iter()
        .map(|&a| a * phase)
        .collect();
    state_distance(&ours, &exact)
}

/// `powers[j]` = `P(2π φ · 2^j)` on one qubit.
fn phase_powers(phi: f64, m: usize) -> Vec<Circuit> {
    (0..m)
        .map(|j| {
            let mut p = Circuit::new(1, 0);
            p.p(2.0 * PI * phi * (1u64 << j) as f64, 0).unwrap();
            p
        })
        .collect()
}

fn x_prep() -> Circuit {
    let mut prep = Circuit::new(1, 0);
    prep.x(0).unwrap();
    prep
}

/// Register value with clbit `j` as bit `j`.
fn register_index(bits: &[bool]) -> usize {
    bits.iter()
        .enumerate()
        .map(|(j, &b)| usize::from(b) << j)
        .sum()
}

/// The exact final-register distribution of a dynamic circuit, indexed by register value.
fn ipe_distribution(c: &Circuit) -> Vec<f64> {
    let avg = DensityMatrix::outcome_average(c, None, SimOptions::default()).unwrap();
    let mut p = vec![0.0; 1 << c.num_clbits()];
    for (bits, prob) in &avg.registers {
        p[register_index(bits)] += prob;
    }
    p
}

/// QPE's exact evaluation-register distribution (evaluation qubit `j` = clbit `j`).
fn qpe_distribution(m: usize, prep: &Circuit, powers: &[Circuit]) -> Vec<f64> {
    let c = phase_estimation_powers_from(m, prep, powers).unwrap();
    let sv = StateVector::from_circuit(&c).unwrap();
    let mask = (1usize << m) - 1;
    let mut p = vec![0.0; 1 << m];
    for (i, a) in sv.amplitudes().iter().enumerate() {
        p[i & mask] += a.norm_sqr();
    }
    p
}

fn counts(backend: &dyn Backend, c: &Circuit, shots: usize, seed: u64) -> BTreeMap<usize, usize> {
    let mut out = BTreeMap::new();
    let mut rng = SeededRng::new(seed);
    backend
        .run_shots(c, shots, &mut rng, &mut |bits| {
            *out.entry(register_index(bits)).or_insert(0) += 1;
        })
        .unwrap();
    out
}

// ---------------------------------------------------------------------------
// Suzuki
// ---------------------------------------------------------------------------

#[test]
fn suzuki_on_commuting_terms_is_exact() {
    let (c_zz, c_zi, c_iz, c_ii) = (0.6, -0.35, 0.8, 0.5);
    let t = 0.9;
    let obs =
        Observable::from_labels(&[("ZZ", c_zz), ("ZI", c_zi), ("IZ", c_iz), ("II", c_ii)]).unwrap();
    for k in [4, 6, 8] {
        for steps in [1, 3] {
            let err = trotter_error(&obs, c_ii, t, steps, TrotterOrder::Suzuki(k));
            assert!(err < TOL, "Suzuki({k}) steps={steps}: error {err:e}");
        }
    }
}

#[test]
fn suzuki_order_four_error_falls_as_steps_to_the_fourth() {
    let obs = Observable::from_labels(&[("XX", 1.0), ("ZI", 0.7), ("IY", -0.4)]).unwrap();
    let t = 1.2;
    let e2 = trotter_error(&obs, 0.0, t, 2, TrotterOrder::Suzuki(4));
    let e4 = trotter_error(&obs, 0.0, t, 4, TrotterOrder::Suzuki(4));
    let e8 = trotter_error(&obs, 0.0, t, 8, TrotterOrder::Suzuki(4));
    for (label, ratio) in [("err(2)/err(4)", e2 / e4), ("err(4)/err(8)", e4 / e8)] {
        assert!(
            (12.0..=20.0).contains(&ratio),
            "{label} = {ratio} (errors {e2:e}, {e4:e}, {e8:e}), expected near 16"
        );
    }
}

#[test]
fn higher_suzuki_orders_beat_second_order_at_equal_steps() {
    let obs = Observable::from_labels(&[("XX", 1.0), ("ZI", 0.7), ("IY", -0.4)]).unwrap();
    let t = 0.8;
    for steps in [1, 2, 4] {
        let second = trotter_error(&obs, 0.0, t, steps, TrotterOrder::Second);
        let mut previous = second;
        for k in [4, 6, 8] {
            let err = trotter_error(&obs, 0.0, t, steps, TrotterOrder::Suzuki(k));
            assert!(
                err < second,
                "steps={steps}: Suzuki({k}) error {err:e} not below second order {second:e}"
            );
            assert!(
                err < previous,
                "steps={steps}: Suzuki({k}) error {err:e} not below the previous order {previous:e}"
            );
            previous = err;
        }
    }
}

#[test]
fn suzuki_block_counts_and_parametric_time() {
    let obs = Observable::from_labels(&[("XX", 0.5), ("ZI", 0.3), ("II", 0.7)]).unwrap();
    // Two non-identity terms: one second-order block is 3 rotations.
    let rotations = |c: &Circuit| {
        c.ops()
            .iter()
            .filter(|op| matches!(op, Op::Gate { gate, .. } if gate.angle().is_some()))
            .count()
    };
    for (k, blocks) in [(4, 5), (6, 25), (8, 125), (12, 3125)] {
        let c = trotter(&obs, 0.4, 2, TrotterOrder::Suzuki(k)).unwrap();
        assert_eq!(rotations(&c), 2 * blocks * 3, "Suzuki({k})");
    }

    let t = 0.65;
    let fixed = trotter(&obs, t, 3, TrotterOrder::Suzuki(6)).unwrap();
    let param = trotter(&obs, Angle::param(0), 3, TrotterOrder::Suzuki(6)).unwrap();
    let bound = param.bind(&[t]).unwrap();
    let a = StateVector::from_circuit(&fixed).unwrap();
    let b = StateVector::from_circuit(&bound).unwrap();
    let diff = state_distance(a.amplitudes(), b.amplitudes());
    assert!(diff < TOL, "parametric vs fixed time: {diff:e}");
}

#[test]
fn controlled_suzuki_keeps_the_identity_phase_rule() {
    let c_id = 0.7;
    let t = 0.65;
    let obs =
        Observable::from_labels(&[("XX", 0.5), ("ZI", 0.3), ("IY", -0.2), ("II", c_id)]).unwrap();
    let mut prep = Circuit::new(3, 0);
    prep.h(0).unwrap().ry(0.4, 1).unwrap().rx(-0.9, 2).unwrap();

    let mut direct = prep.clone();
    append_trotter(
        &mut direct,
        &[1, 2],
        &obs,
        t,
        2,
        TrotterOrder::Suzuki(4),
        Some(0),
    )
    .unwrap();

    let base = trotter(&obs, t, 2, TrotterOrder::Suzuki(4)).unwrap();
    let mut reference = prep;
    append_controlled(&mut reference, &base, 0, &[1, 2]).unwrap();
    reference.p(-c_id * t, 0).unwrap();

    let a = StateVector::from_circuit(&direct).unwrap();
    let b = StateVector::from_circuit(&reference).unwrap();
    let diff = state_distance(a.amplitudes(), b.amplitudes());
    assert!(
        diff < TOL,
        "controlled Suzuki vs controlled + Phase: {diff:e}"
    );
}

#[test]
fn invalid_suzuki_orders_are_errors() {
    let obs = Observable::from_labels(&[("ZZ", 1.0)]).unwrap();
    for k in [0, 1, 2, 3, 5, 7, 13, 14, 100] {
        assert_eq!(
            trotter(&obs, 0.5, 1, TrotterOrder::Suzuki(k)),
            Err(AlgoError::InvalidTrotterOrder { order: k }),
            "order {k}"
        );
        let mut c = Circuit::new(3, 0);
        assert_eq!(
            append_trotter(
                &mut c,
                &[0, 1],
                &obs,
                0.5,
                1,
                TrotterOrder::Suzuki(k),
                Some(2)
            ),
            Err(AlgoError::InvalidTrotterOrder { order: k }),
            "order {k}, controlled"
        );
    }
}

// ---------------------------------------------------------------------------
// Iterative phase estimation
// ---------------------------------------------------------------------------

#[test]
fn ipe_circuit_layout() {
    let m = 4;
    let c = iterative_phase_estimation_from(m, &x_prep(), &phase_powers(0.3, m)).unwrap();
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.num_clbits(), m);
    let measures: Vec<(usize, usize)> = c
        .ops()
        .iter()
        .filter_map(|op| match *op {
            Op::Measure { qubit, clbit } => Some((qubit, clbit)),
            _ => None,
        })
        .collect();
    assert_eq!(measures, vec![(0, 3), (0, 2), (0, 1), (0, 0)]);
    let resets = c
        .ops()
        .iter()
        .filter(|op| matches!(op, Op::Reset { qubit: 0 }))
        .count();
    assert_eq!(resets, m - 1);
    let corrections = c
        .ops()
        .iter()
        .filter(|op| matches!(op, Op::IfElse { .. }))
        .count();
    assert_eq!(corrections, m * (m - 1) / 2);
    assert!(!matches!(c.ops().last(), Some(Op::Reset { .. })));
}

#[test]
fn ipe_exact_phase_gives_one_outcome_on_every_backend() {
    let m = 4;
    let phi = 5.0 / 16.0;
    let c = iterative_phase_estimation_from(m, &x_prep(), &phase_powers(phi, m)).unwrap();

    let p = ipe_distribution(&c);
    let (best, &pmax) = p
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!((pmax - 1.0).abs() < TOL, "density matrix: p = {pmax}");
    assert!((phase_from_bits(best as u64, m).unwrap() - phi).abs() < TOL);

    let shots = 256;
    let backends: [(&str, Box<dyn Backend>); 3] = [
        ("state vector", Box::new(StateVectorBackend::default())),
        ("MPS", Box::new(MpsBackend::default())),
        ("density matrix", Box::new(DensityMatrixBackend::default())),
    ];
    for (name, backend) in &backends {
        let got = counts(backend.as_ref(), &c, shots, 7);
        assert_eq!(got, BTreeMap::from([(best, shots)]), "{name}");
    }
}

#[test]
fn ipe_distribution_equals_qpe_key_for_key() {
    let m = 4;
    for phi in [0.3, 0.123, 0.77, 0.5 + 1.0 / 64.0, 0.91] {
        let powers = phase_powers(phi, m);
        let ipe =
            ipe_distribution(&iterative_phase_estimation_from(m, &x_prep(), &powers).unwrap());
        let qpe = qpe_distribution(m, &x_prep(), &powers);
        for (k, (a, b)) in ipe.iter().zip(&qpe).enumerate() {
            assert!(
                (a - b).abs() < TOL,
                "phi={phi} key {k:04b}: IPE {a} vs QPE {b}"
            );
        }
    }

    // A two-qubit unitary on a superposition of eigenstates.
    let mut u = Circuit::new(2, 0);
    u.rz(0.7, 0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .p(1.3, 1)
        .unwrap()
        .cx(0, 1)
        .unwrap();
    let m = 3;
    let powers: Vec<Circuit> = (0..m)
        .map(|j| {
            let mut p = Circuit::new(2, 0);
            for _ in 0..(1usize << j) {
                for op in u.ops() {
                    p.push(op.clone()).unwrap();
                }
            }
            p
        })
        .collect();
    let mut prep = Circuit::new(2, 0);
    prep.ry(0.8, 0).unwrap().h(1).unwrap();
    let ipe = ipe_distribution(&iterative_phase_estimation_from(m, &prep, &powers).unwrap());
    let qpe = qpe_distribution(m, &prep, &powers);
    for (k, (a, b)) in ipe.iter().zip(&qpe).enumerate() {
        assert!(
            (a - b).abs() < TOL,
            "two-qubit key {k:03b}: IPE {a} vs QPE {b}"
        );
    }

    // Without prep the target starts in |0⟩, the eigenphase-0 state of P(·).
    let ipe0 = ipe_distribution(&iterative_phase_estimation(3, &phase_powers(0.3, 3)).unwrap());
    assert!((ipe0[0] - 1.0).abs() < TOL);
}

const SINGLE_QUBIT_FUSION: SimOptions = SimOptions {
    fuse: true,
    ..SimOptions::PLAIN
};

const SEQUENTIAL_FULL_FUSION: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    ..SimOptions::PLAIN
};

const FORCED_PARALLEL: SimOptions = SimOptions {
    parallel_min_qubits: 0,
    ..SEQUENTIAL_FULL_FUSION
};

#[test]
fn ipe_counts_are_reproducible_and_independent_of_execution_options() {
    let m = 4;
    let mut prep = Circuit::new(1, 0);
    prep.ry(1.2, 0).unwrap();
    let c = iterative_phase_estimation_from(m, &prep, &phase_powers(0.3, m)).unwrap();
    let (shots, seed) = (2000, 2323);

    let reference = counts(&StateVectorBackend::default(), &c, shots, seed);
    assert!(reference.len() > 2, "the test needs a spread distribution");
    assert_eq!(
        counts(&StateVectorBackend::default(), &c, shots, seed),
        reference,
        "same seed, same counts"
    );
    assert_ne!(
        counts(&StateVectorBackend::default(), &c, shots, seed + 1),
        reference,
        "another seed draws other counts"
    );
    for base in [
        SimOptions::PLAIN,
        SINGLE_QUBIT_FUSION,
        SEQUENTIAL_FULL_FUSION,
        FORCED_PARALLEL,
    ] {
        for block_qubits in [1, 2] {
            for remap_min_qubits in [usize::MAX, 0] {
                let options = SimOptions {
                    block_qubits,
                    remap_min_qubits,
                    ..base
                };
                let sv = StateVectorBackend::default().with_options(options);
                assert_eq!(
                    counts(&sv, &c, shots, seed),
                    reference,
                    "state vector {options:?}"
                );
                let dm = DensityMatrixBackend::default().with_options(options);
                assert_eq!(
                    counts(&dm, &c, shots, seed),
                    counts(&DensityMatrixBackend::default(), &c, shots, seed),
                    "density matrix {options:?}"
                );
            }
        }
    }
}

#[test]
fn ipe_error_cases() {
    let powers = phase_powers(0.3, 3);
    assert_eq!(
        iterative_phase_estimation(0, &[]),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
    assert_eq!(
        iterative_phase_estimation(4, &powers),
        Err(AlgoError::RegisterMismatch {
            expected: 4,
            got: 3,
        })
    );
    let mut mixed = powers.clone();
    mixed[1] = Circuit::new(2, 0);
    assert_eq!(
        iterative_phase_estimation(3, &mixed),
        Err(AlgoError::RegisterMismatch {
            expected: 1,
            got: 2,
        })
    );
    assert_eq!(
        iterative_phase_estimation_from(3, &Circuit::new(2, 0), &powers),
        Err(AlgoError::RegisterMismatch {
            expected: 1,
            got: 2,
        })
    );
    let mut with_reset = Circuit::new(1, 0);
    with_reset.reset(0).unwrap();
    assert_eq!(
        iterative_phase_estimation_from(3, &with_reset, &powers),
        Err(AlgoError::NotControllable { index: 0 })
    );
    let mut measured_power = powers.clone();
    measured_power[2] = Circuit::new(1, 1);
    measured_power[2].measure(0, 0).unwrap();
    assert_eq!(
        iterative_phase_estimation(3, &measured_power),
        Err(AlgoError::NotControllable { index: 0 })
    );
}
