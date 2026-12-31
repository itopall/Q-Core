//! Order finding with one control qubit (`iterative_order_finding`, #532): the same
//! distribution as `order_finding` key for key, on far fewer qubits.

use qcore_algo::{
    default_evaluation_qubits, factors_from_order, iterative_order_finding,
    iterative_phase_estimation_from, modular_multiplier, order_finding, order_from_bits, AlgoError,
};
use qcore_ir::{Circuit, Op};
use qcore_sim::{Backend, DensityMatrix, SeededRng, SimOptions, StateVector, StateVectorBackend};
use serde_json::Value;
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn register_value(bits: &[bool]) -> u64 {
    bits.iter()
        .enumerate()
        .fold(0, |acc, (j, &b)| acc | (u64::from(b) << j))
}

/// The exact distribution of the classical register, over every measurement outcome.
fn iterative_distribution(c: &Circuit) -> Vec<f64> {
    let average = DensityMatrix::outcome_average(c, None, SimOptions::default()).unwrap();
    let mut p = vec![0.0; 1 << c.num_clbits()];
    for (bits, prob) in &average.registers {
        p[register_value(bits) as usize] += prob;
    }
    p
}

/// The evaluation-register distribution of `order_finding` for an order `r`, as
/// `m17_shor.rs` checks it: the mixture over `s` of phase estimation of `s / r`.
fn analytic(bits: u64, m: usize, r: u64) -> f64 {
    let k = bits.reverse_bits() >> (64 - m);
    let two_m = 1u64 << m;
    let mut total = 0.0;
    for s in 0..r {
        let num = s as i128 * two_m as i128 - k as i128 * r as i128;
        let den = r as i128 * two_m as i128;
        if num % den == 0 {
            total += 1.0;
        } else {
            let numerator = (PI * num as f64 / r as f64).sin();
            let denominator = two_m as f64 * (PI * num as f64 / den as f64).sin();
            total += (numerator / denominator).powi(2);
        }
    }
    total / r as f64
}

fn order(a: u64, n: u64) -> u64 {
    let mut x = a % n;
    let mut r = 1;
    while x != 1 {
        x = x * a % n;
        r += 1;
    }
    r
}

fn assert_matches_analytic(a: u64, n: u64, m: usize) {
    let iterative = iterative_distribution(&iterative_order_finding(a, n, m).unwrap());
    let r = order(a, n);
    let worst = iterative
        .iter()
        .enumerate()
        .map(|(bits, p)| (p - analytic(bits as u64, m, r)).abs())
        .fold(0.0, f64::max);
    assert!(worst < TOL, "a={a} n={n} m={m}: deviation {worst:e}");
}

/// The circuit against `order_finding` itself, key for key.
fn assert_same_distribution(a: u64, n: u64, m: usize) {
    let iterative = iterative_distribution(&iterative_order_finding(a, n, m).unwrap());
    let sv = StateVector::from_circuit(&order_finding(a, n, m).unwrap()).unwrap();
    let mut canonical = vec![0.0; 1 << m];
    for (i, amplitude) in sv.amplitudes().iter().enumerate() {
        canonical[i & ((1 << m) - 1)] += amplitude.norm_sqr();
    }
    let worst = iterative
        .iter()
        .zip(&canonical)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max);
    assert!(worst < TOL, "a={a} n={n} m={m}: deviation {worst:e}");
}

#[test]
fn layout() {
    for (a, n, qubits) in [(7u64, 15u64, 5usize), (2, 21, 6), (2, 35, 7), (2, 143, 9)] {
        let m = default_evaluation_qubits(n);
        let c = iterative_order_finding(a, n, m).unwrap();
        assert_eq!(c.num_qubits(), qubits, "n={n}");
        assert_eq!(c.num_clbits(), m, "n={n}");
        // One measurement per bit, all on the control.
        let measured: Vec<usize> = c
            .ops()
            .iter()
            .filter_map(|op| match op {
                Op::Measure { qubit, clbit } => Some((*qubit, *clbit)),
                _ => None,
            })
            .map(|(qubit, clbit)| {
                assert_eq!(qubit, 0);
                clbit
            })
            .collect();
        assert_eq!(measured, (0..m).rev().collect::<Vec<_>>(), "n={n}");
    }
}

#[test]
fn every_base_of_15_gives_the_canonical_distribution() {
    for a in (2..15).filter(|&a| gcd(a, 15) == 1) {
        for m in [3, 8] {
            assert_same_distribution(a, 15, m);
        }
    }
}

#[test]
fn bases_of_21_give_the_canonical_distribution() {
    // Every outcome is a branch of the exact average, so `m` stays small here.
    assert_same_distribution(2, 21, 5);
    assert_matches_analytic(4, 21, 5);
}

/// Larger moduli, where the exact average would take long: the circuit is iterative phase
/// estimation of the multipliers by `a^(2^j) mod n` on a register prepared in `|1⟩`.
#[test]
fn larger_moduli_are_built_from_the_multipliers() {
    for (a, n) in [(2u64, 35u64), (3, 35), (2, 143)] {
        let m = default_evaluation_qubits(n);
        let t = (64 - (n - 1).leading_zeros()) as usize;
        let mut prep = Circuit::new(t, 0);
        prep.x(0).unwrap();
        let mut power = a;
        let powers: Vec<Circuit> = (0..m)
            .map(|_| {
                let multiplier = modular_multiplier(power, n).unwrap();
                power = power * power % n;
                multiplier
            })
            .collect();
        assert_eq!(
            iterative_order_finding(a, n, m).unwrap(),
            iterative_phase_estimation_from(m, &prep, &powers).unwrap(),
            "a={a} n={n}"
        );
    }
}

/// The fixture of `aer_m17_shor.rs`: Qiskit Aer's distribution for `order_finding(7, 15,
/// 8)` holds for the circuit with one control too.
#[test]
fn matches_the_aer_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m17_shor.json"
    );
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let a = case["a"].as_u64().unwrap();
        let n = case["n"].as_u64().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let ours = iterative_distribution(&iterative_order_finding(a, n, m).unwrap());
        let expected = case["probabilities"].as_object().unwrap();
        let mut worst = 0.0f64;
        for (bits, p) in ours.iter().enumerate() {
            let want = expected
                .get(&format!("{bits:0m$b}"))
                .map_or(0.0, |v| v.as_f64().unwrap());
            worst = worst.max((p - want).abs());
        }
        assert!(worst < 1e-10, "deviation {worst:e}");
    }
}

/// Factors `n` with up to `shots` shots for each base, one attempt per shot.
fn shor(n: u64, bases: &[u64], seed: u64, shots: usize) -> (u64, u64) {
    let m = default_evaluation_qubits(n);
    for &a in bases {
        let circuit = iterative_order_finding(a, n, m).unwrap();
        let mut rng = SeededRng::new(seed);
        let mut found = None;
        StateVectorBackend::default()
            .run_shots(&circuit, shots, &mut rng, &mut |bits| {
                if found.is_none() {
                    let order = order_from_bits(register_value(bits), m, a, n).unwrap();
                    found = order.and_then(|r| factors_from_order(a, r, n).unwrap());
                }
            })
            .unwrap();
        if let Some(factors) = found {
            return factors;
        }
    }
    panic!("no base factored {n}");
}

#[test]
fn factors_35() {
    assert_eq!(shor(35, &[2, 3], 3, 20), (5, 7));
}

#[test]
fn factors_143_on_9_qubits() {
    // order_finding would need 24 qubits here.
    assert_eq!(shor(143, &[2, 3], 1, 4), (11, 13));
}

#[test]
fn argument_errors_are_those_of_order_finding() {
    for (a, n, m) in [
        (2u64, 2u64, 4usize),
        (2, 1 << 32, 4),
        (1, 15, 4),
        (15, 15, 4),
        (5, 15, 4),
        (2, 15, 0),
        (2, 15, 64),
    ] {
        let want = order_finding(a, n, m).unwrap_err();
        assert_eq!(iterative_order_finding(a, n, m).unwrap_err(), want);
    }
    assert_eq!(
        iterative_order_finding(6, 21, 4).unwrap_err(),
        AlgoError::NotCoprime { a: 6, n: 21 }
    );
}
