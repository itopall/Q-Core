//! Amplitude estimation: analytic checks of `Q`, the QPE distribution and `mlae`.

use qcore_algo::{
    amplitude_estimation, amplitude_from_bits, good_state_oracle, grover_operator, grover_power,
    mlae, phase_from_bits, AlgoError, PowerCount,
};
use qcore_ir::Circuit;
use qcore_sim::{SeededRng, StateVector};
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

/// `A = Ry(2θ)` on qubit 0 of `n` qubits: `a = sin²θ` for the good state `|0…01⟩`.
fn ry_prep(n: usize, theta: f64) -> Circuit {
    let mut a = Circuit::new(n, 0);
    a.ry(2.0 * theta, 0).unwrap();
    a
}

/// Marginal distribution of the first `m` qubits.
fn eval_marginals(c: &Circuit, m: usize) -> Vec<f64> {
    let sv = StateVector::from_circuit(c).unwrap();
    let mut marginals = vec![0.0; 1 << m];
    for (idx, a) in sv.amplitudes().iter().enumerate() {
        marginals[idx & ((1 << m) - 1)] += a.norm_sqr();
    }
    marginals
}

/// `a = sin²(π j / 2^m)` peaks at `k = j` and `2^m − j`, half of the mass each.
#[test]
fn estimation_peaks_at_j_and_its_mirror() {
    for (m, js) in [(3usize, vec![1u64, 2, 3]), (4, vec![1, 3, 5, 7])] {
        // (state qubits, whether q1 starts in |+⟩, good states). The last one has an A|0⟩
        // that is not the bad eigenvector's own component, so dropping A shows.
        for (n, plus, good) in [
            (1usize, false, vec![1u64]),
            (2, false, vec![1]),
            (2, true, vec![1, 3]),
        ] {
            for &j in &js {
                let theta = PI * j as f64 / (1u64 << m) as f64;
                let mut a = ry_prep(n, theta);
                if plus {
                    a.h(1).unwrap();
                }
                let oracle = good_state_oracle(n, &good).unwrap();
                let c = amplitude_estimation(m, &a, &oracle).unwrap();
                assert_eq!(c.num_qubits(), m + n);
                assert_eq!(c.num_clbits(), m);
                let marginals = eval_marginals(&c, m);

                let mut mass = 0.0;
                for (bits, &p) in marginals.iter().enumerate() {
                    let k = (phase_from_bits(bits as u64, m).unwrap() * (1u64 << m) as f64).round()
                        as u64;
                    if k == j || k == (1u64 << m) - j {
                        assert!((p - 0.5).abs() < TOL, "m={m} n={n} j={j} k={k} p={p}");
                        let est = amplitude_from_bits(bits as u64, m).unwrap();
                        assert!((est - theta.sin().powi(2)).abs() < TOL, "m={m} j={j}");
                        mass += p;
                    } else {
                        assert!(p < TOL, "m={m} n={n} j={j} stray k={k} p={p:e}");
                    }
                }
                assert!((mass - 1.0).abs() < TOL, "m={m} n={n} j={j} mass={mass}");
            }
        }
    }
}

/// `A` then `Q^k` succeeds with probability `sin²((2k+1)θ)`.
#[test]
fn grover_power_success_probability_is_sin_squared() {
    // Two good states out of eight, an A that is not a plain Hadamard layer.
    let mut a = Circuit::new(3, 0);
    a.ry(0.9, 0).unwrap();
    a.cx(0, 1).unwrap();
    a.ry(1.3, 2).unwrap();
    a.h(1).unwrap();
    let good = [2u64, 5];
    let oracle = good_state_oracle(3, &good).unwrap();

    let p0 = StateVector::from_circuit(&grover_power(&a, &oracle, 0).unwrap())
        .unwrap()
        .probabilities();
    let amp: f64 = good.iter().map(|&g| p0[g as usize]).sum();
    let theta = amp.sqrt().asin();
    assert!(amp > 0.05 && amp < 0.95, "a = {amp}");

    for k in 0..=6usize {
        let c = grover_power(&a, &oracle, k).unwrap();
        assert_eq!(c.num_qubits(), 3);
        assert_eq!(c.num_clbits(), 3);
        let p = StateVector::from_circuit(&c).unwrap().probabilities();
        let got: f64 = good.iter().map(|&g| p[g as usize]).sum();
        let want = ((2 * k + 1) as f64 * theta).sin().powi(2);
        assert!((got - want).abs() < TOL, "k={k} got={got} want={want}");
    }
}

/// `grover_power(k)` is `A` followed by `k` copies of `grover_operator`.
#[test]
fn grover_power_repeats_the_operator() {
    let a = ry_prep(2, 0.4);
    let oracle = good_state_oracle(2, &[1]).unwrap();
    let q = grover_operator(&a, &oracle).unwrap();
    let c = grover_power(&a, &oracle, 3).unwrap();
    let mut want = Circuit::new(2, 2);
    for op in a.ops() {
        want.push(op.clone()).unwrap();
    }
    for _ in 0..3 {
        for op in q.ops() {
            want.push(op.clone()).unwrap();
        }
    }
    assert_eq!(c.ops(), want.ops());
}

#[test]
fn good_state_oracle_flips_exactly_the_listed_states() {
    let oracle = good_state_oracle(3, &[1, 6]).unwrap();
    let mut c = Circuit::new(3, 0);
    for q in 0..3 {
        c.h(q).unwrap();
    }
    for op in oracle.ops() {
        c.push(op.clone()).unwrap();
    }
    let sv = StateVector::from_circuit(&c).unwrap();
    let s = (1.0f64 / 8.0).sqrt();
    for (i, amp) in sv.amplitudes().iter().enumerate() {
        let want = if i == 1 || i == 6 { -s } else { s };
        assert!((amp.re - want).abs() < TOL && amp.im.abs() < TOL, "i={i}");
    }
}

#[test]
fn circuit_errors() {
    let a = ry_prep(2, 0.4);
    let narrow = good_state_oracle(1, &[1]).unwrap();
    assert_eq!(
        grover_operator(&a, &narrow),
        Err(AlgoError::RegisterMismatch {
            expected: 2,
            got: 1
        })
    );
    assert!(matches!(
        amplitude_estimation(3, &a, &narrow),
        Err(AlgoError::RegisterMismatch { .. })
    ));
    assert!(matches!(
        grover_power(&a, &narrow, 1),
        Err(AlgoError::RegisterMismatch { .. })
    ));

    let oracle = good_state_oracle(2, &[1]).unwrap();
    let mut measured = Circuit::new(2, 1);
    measured.h(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(
        grover_operator(&measured, &oracle),
        Err(AlgoError::NotControllable { index: 1 })
    );
    let mut reset = Circuit::new(2, 0);
    reset.reset(0).unwrap();
    assert_eq!(
        grover_operator(&a, &reset),
        Err(AlgoError::NotControllable { index: 0 })
    );

    assert_eq!(
        amplitude_estimation(0, &a, &oracle),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
    assert_eq!(
        good_state_oracle(0, &[0]),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
    assert_eq!(good_state_oracle(2, &[]), Err(AlgoError::NoMarkedStates));
    assert_eq!(
        good_state_oracle(2, &[1, 1]),
        Err(AlgoError::DuplicateMarkedState { state: 1 })
    );
    assert_eq!(
        good_state_oracle(2, &[4]),
        Err(AlgoError::MaskOutOfRange { mask: 4, n: 2 })
    );
    assert_eq!(
        amplitude_from_bits(8, 3),
        Err(AlgoError::MaskOutOfRange { mask: 8, n: 3 })
    );
    assert_eq!(
        amplitude_from_bits(0, 0),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
}

#[test]
fn amplitude_from_bits_reads_bits_like_phase_from_bits() {
    // bits 0b110 has qubit 0 as the most significant phase bit: k = 0b011 = 3.
    let got = amplitude_from_bits(0b110, 3).unwrap();
    assert!((got - (3.0 * PI / 8.0).sin().powi(2)).abs() < TOL);
    assert_eq!(amplitude_from_bits(0, 3).unwrap(), 0.0);
}

// ---------------------------------------------------------------- mlae

fn draw_hits(rng: &mut SeededRng, shots: u64, p: f64) -> u64 {
    (0..shots)
        .filter(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 <= p)
        .count() as u64
}

fn sample(rng: &mut SeededRng, a: f64, ks: &[usize], shots: u64) -> Vec<PowerCount> {
    let theta = a.sqrt().asin();
    ks.iter()
        .map(|&k| PowerCount {
            k,
            shots,
            hits: draw_hits(rng, shots, ((2 * k + 1) as f64 * theta).sin().powi(2)),
        })
        .collect()
}

#[test]
fn mlae_stays_within_five_sigma_of_the_truth() {
    let ks = [0usize, 1, 2, 4, 8];
    let mut rng = SeededRng::new(2026);
    for &a in &[0.05, 0.2, 0.5, 0.77, 0.95] {
        let data = sample(&mut rng, a, &ks, 200);
        let est = mlae(&data).unwrap();
        assert!(
            (est.amplitude - a).abs() <= 5.0 * est.std_error,
            "a={a} est={est:?}"
        );
        assert!((est.amplitude - est.theta.sin().powi(2)).abs() < TOL);
        assert!(est.std_error > 0.0);
    }
}

#[test]
fn mlae_recovers_expected_counts_closely() {
    // Counts equal to the expectation (rounded at a million shots) give back theta.
    let theta: f64 = 0.37;
    let data: Vec<PowerCount> = [0usize, 1, 2, 4, 8]
        .iter()
        .map(|&k| PowerCount {
            k,
            shots: 1_000_000,
            hits: (1_000_000.0 * ((2 * k + 1) as f64 * theta).sin().powi(2)).round() as u64,
        })
        .collect();
    let est = mlae(&data).unwrap();
    assert!((est.theta - theta).abs() < 1e-5, "{est:?}");
}

#[test]
fn mlae_is_exact_at_the_edges_and_deterministic() {
    let zero: Vec<PowerCount> = [0usize, 1, 2]
        .iter()
        .map(|&k| PowerCount {
            k,
            shots: 50,
            hits: 0,
        })
        .collect();
    let est = mlae(&zero).unwrap();
    assert_eq!((est.amplitude, est.std_error), (0.0, 0.0));
    let one: Vec<PowerCount> = [0usize, 1, 2]
        .iter()
        .map(|&k| PowerCount {
            k,
            shots: 50,
            hits: 50,
        })
        .collect();
    let est = mlae(&one).unwrap();
    assert!((est.amplitude - 1.0).abs() < TOL);
    assert!(est.std_error < 1e-6);

    let mut rng = SeededRng::new(7);
    let data = sample(&mut rng, 0.3, &[0, 1, 3], 80);
    assert_eq!(mlae(&data), mlae(&data));
}

/// With the same total shots, powers up to 8 give a smaller RMSE than `hits / shots`.
#[test]
fn mlae_beats_plain_sampling_at_equal_shots() {
    let ks = [0usize, 1, 2, 4, 8];
    let per_power = 100u64;
    let total = per_power * ks.len() as u64;
    let a = 0.3;
    let trials = 300;
    let mut rng = SeededRng::new(99);
    let (mut se_mlae, mut se_plain) = (0.0, 0.0);
    for _ in 0..trials {
        let est = mlae(&sample(&mut rng, a, &ks, per_power)).unwrap();
        se_mlae += (est.amplitude - a).powi(2);
        let hits = draw_hits(&mut rng, total, a);
        se_plain += (hits as f64 / total as f64 - a).powi(2);
    }
    let (rmse_mlae, rmse_plain) = (
        (se_mlae / trials as f64).sqrt(),
        (se_plain / trials as f64).sqrt(),
    );
    assert!(
        rmse_mlae < 0.5 * rmse_plain,
        "mlae {rmse_mlae} vs plain {rmse_plain}"
    );
}

#[test]
fn std_error_is_the_cramer_rao_bound() {
    let data = [
        PowerCount {
            k: 0,
            shots: 100,
            hits: 30,
        },
        PowerCount {
            k: 3,
            shots: 50,
            hits: 20,
        },
    ];
    let est = mlae(&data).unwrap();
    let info: f64 = 100.0 + 50.0 * 49.0;
    let want = (2.0 * est.theta).sin().abs() / (2.0 * info.sqrt());
    assert!((est.std_error - want).abs() < TOL);
}

#[test]
fn mlae_errors() {
    assert_eq!(mlae(&[]), Err(AlgoError::EmptyData));
    let zero_shots = [PowerCount {
        k: 1,
        shots: 0,
        hits: 0,
    }];
    assert_eq!(mlae(&zero_shots), Err(AlgoError::ZeroShots));
    let too_many = [PowerCount {
        k: 1,
        shots: 5,
        hits: 6,
    }];
    assert_eq!(
        mlae(&too_many),
        Err(AlgoError::HitsExceedShots {
            k: 1,
            shots: 5,
            hits: 6
        })
    );
}

/// The library's own circuit gives the same state in every execution mode: within 1e-12
/// across fusion, bitwise across blocking and remapping.
#[test]
fn library_circuit_is_independent_of_blocking_and_fusion() {
    use qcore_sim::SimOptions;
    let mut a = Circuit::new(3, 0);
    a.ry(0.9, 0).unwrap().cx(0, 1).unwrap().ry(1.3, 2).unwrap();
    let oracle = good_state_oracle(3, &[2, 5]).unwrap();
    let c = amplitude_estimation(4, &a, &oracle).unwrap();
    let plain = StateVector::from_circuit_with(&c, SimOptions::PLAIN).unwrap();
    let fused = StateVector::from_circuit(&c).unwrap();
    for (x, y) in plain.amplitudes().iter().zip(fused.amplitudes()) {
        assert!((x - y).norm() < TOL);
    }
    for base in [SimOptions::PLAIN, SimOptions::default()] {
        let unblocked = StateVector::from_circuit_with(&c, base).unwrap();
        for block_qubits in [1, 3, 5] {
            for remap_min_qubits in [usize::MAX, 0] {
                let blocked = StateVector::from_circuit_with(
                    &c,
                    SimOptions {
                        block_qubits,
                        remap_min_qubits,
                        ..base
                    },
                )
                .unwrap();
                assert_eq!(blocked, unblocked, "{block_qubits} {remap_min_qubits}");
            }
        }
    }
}
