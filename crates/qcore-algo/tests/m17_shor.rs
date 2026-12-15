//! Analytic tests for order finding and Shor (`docs/algorithms.md`, D3, #249).

use qcore_algo::{
    default_evaluation_qubits, factors_from_order, modular_multiplier, order_finding,
    order_from_bits, AlgoError,
};
use qcore_ir::Circuit;
use qcore_sim::{Backend, SeededRng, StateVector, StateVectorBackend};
use std::f64::consts::PI;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn pow_mod(a: u64, e: u64, n: u64) -> u64 {
    (0..e).fold(1, |acc, _| acc * a % n)
}

/// The multiplicative order of `a` mod `n`, by brute force.
fn order(a: u64, n: u64) -> u64 {
    (1..).find(|&r| pow_mod(a, r, n) == 1).unwrap()
}

fn coprime_bases(n: u64) -> Vec<u64> {
    (2..n).filter(|&a| gcd(a, n) == 1).collect()
}

fn width(n: u64) -> usize {
    (64 - (n - 1).leading_zeros()) as usize
}

#[test]
fn multiplier_permutes_basis_states() {
    for n in [3u64, 5, 7, 15, 21, 35] {
        let t = width(n);
        for c in (1..n).filter(|&c| gcd(c, n) == 1) {
            let mult = modular_multiplier(c, n).unwrap();
            assert_eq!(mult.num_qubits(), t);
            for y in 0..(1u64 << t) {
                let mut circ = Circuit::new(t, 0);
                for q in 0..t {
                    if y >> q & 1 == 1 {
                        circ.x(q).unwrap();
                    }
                }
                for op in mult.ops() {
                    circ.push(op.clone()).unwrap();
                }
                let sv = StateVector::from_circuit(&circ).unwrap();
                let want = if y < n { c * y % n } else { y };
                for (i, a) in sv.amplitudes().iter().enumerate() {
                    let expected = if i as u64 == want { 1.0 } else { 0.0 };
                    assert!(
                        (a.re - expected).abs() < 1e-12 && a.im.abs() < 1e-12,
                        "n={n} c={c} y={y} i={i} a={a}"
                    );
                }
            }
        }
    }
}

#[test]
fn multiplier_by_one_is_the_identity() {
    assert!(modular_multiplier(1, 15).unwrap().ops().is_empty());
}

#[test]
fn argument_errors() {
    for n in [0, 1, 2, 1 << 32] {
        assert_eq!(
            order_finding(2, n, 4).unwrap_err(),
            AlgoError::InvalidModulus { n }
        );
        assert_eq!(
            modular_multiplier(1, n).unwrap_err(),
            AlgoError::InvalidModulus { n }
        );
        assert_eq!(
            order_from_bits(0, 4, 2, n).unwrap_err(),
            AlgoError::InvalidModulus { n }
        );
        assert_eq!(
            factors_from_order(2, 2, n).unwrap_err(),
            AlgoError::InvalidModulus { n }
        );
    }
    for a in [0, 1, 15, 16] {
        assert_eq!(
            order_finding(a, 15, 4).unwrap_err(),
            AlgoError::InvalidBase { a, n: 15 }
        );
        assert_eq!(
            order_from_bits(0, 4, a, 15).unwrap_err(),
            AlgoError::InvalidBase { a, n: 15 }
        );
        assert_eq!(
            factors_from_order(a, 2, 15).unwrap_err(),
            AlgoError::InvalidBase { a, n: 15 }
        );
    }
    for a in [3, 5, 6, 9, 10, 12] {
        assert_eq!(
            order_finding(a, 15, 4).unwrap_err(),
            AlgoError::NotCoprime { a, n: 15 }
        );
        assert_eq!(
            modular_multiplier(a, 15).unwrap_err(),
            AlgoError::NotCoprime { a, n: 15 }
        );
        assert_eq!(
            order_from_bits(0, 4, a, 15).unwrap_err(),
            AlgoError::NotCoprime { a, n: 15 }
        );
        assert_eq!(
            factors_from_order(a, 2, 15).unwrap_err(),
            AlgoError::NotCoprime { a, n: 15 }
        );
    }
    assert!(matches!(
        modular_multiplier(15, 15),
        Err(AlgoError::InvalidBase { .. })
    ));
    assert!(matches!(
        order_finding(7, 15, 0),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    ));
    assert!(matches!(
        order_finding(7, 15, 64),
        Err(AlgoError::InvalidRegisterSize { n: 64 })
    ));
    assert!(matches!(
        order_from_bits(16, 4, 7, 15),
        Err(AlgoError::MaskOutOfRange { .. })
    ));
}

#[test]
fn default_evaluation_size() {
    assert_eq!(default_evaluation_qubits(15), 8);
    assert_eq!(default_evaluation_qubits(21), 10);
    assert_eq!(default_evaluation_qubits(35), 12);
    assert_eq!(default_evaluation_qubits(16), 8);
    assert_eq!(default_evaluation_qubits(17), 10);
    assert_eq!(default_evaluation_qubits(3), 4);
}

#[test]
fn circuit_layout() {
    let c = order_finding(7, 15, 8).unwrap();
    assert_eq!(c.num_qubits(), 12);
    assert_eq!(c.num_clbits(), 8);
    assert_eq!(order_finding(2, 21, 10).unwrap().num_qubits(), 15);
    assert_eq!(order_finding(2, 35, 12).unwrap().num_qubits(), 18);
}

/// Probability of the evaluation-register value `bits` (clbit `j` = evaluation qubit
/// `j`, qubit 0 the most significant bit of `k`) for the order-finding circuit: the
/// mixture over `s` of the phase-estimation distribution for the phase `s / r`,
/// `P(k) = (1/r) Σ_s |(1/2^m) Σ_j e^{2πi j (s/r − k/2^m)}|²`.
fn analytic(bits: u64, m: usize, r: u64) -> f64 {
    let k = bits.reverse_bits() >> (64 - m);
    let two_m = 1u64 << m;
    let mut total = 0.0;
    for s in 0..r {
        // δ = s/r − k/2^m = num / (r·2^m).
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

fn marginal(circuit: &Circuit, m: usize) -> Vec<f64> {
    let sv = StateVector::from_circuit(circuit).unwrap();
    let mut out = vec![0.0; 1 << m];
    for (i, a) in sv.amplitudes().iter().enumerate() {
        out[i & ((1 << m) - 1)] += a.norm_sqr();
    }
    out
}

fn assert_matches_analytic(a: u64, n: u64) {
    let m = default_evaluation_qubits(n);
    let r = order(a, n);
    let probs = marginal(&order_finding(a, n, m).unwrap(), m);
    let mut worst = 0.0f64;
    for (bits, p) in probs.iter().enumerate() {
        worst = worst.max((p - analytic(bits as u64, m, r)).abs());
    }
    assert!(worst < 1e-12, "a={a} n={n} r={r}: deviation {worst:e}");
}

#[test]
fn evaluation_register_matches_the_analytic_mixture_n15() {
    for a in coprime_bases(15) {
        assert_matches_analytic(a, 15);
    }
}

#[test]
fn evaluation_register_matches_the_analytic_mixture_n21() {
    assert_matches_analytic(2, 21);
    assert_matches_analytic(4, 21);
}

#[test]
fn evaluation_register_matches_the_analytic_mixture_n35() {
    assert_matches_analytic(2, 35);
}

/// The exact probability that one attempt yields the factors.
fn success_probability(a: u64, n: u64, m: usize) -> f64 {
    let r = order(a, n);
    (0..1u64 << m)
        .filter(|&bits| {
            order_from_bits(bits, m, a, n)
                .unwrap()
                .is_some_and(|found| factors_from_order(a, found, n).unwrap().is_some())
        })
        .map(|bits| analytic(bits, m, r))
        .sum()
}

#[test]
fn measured_success_rates_follow_the_analytic_probability() {
    let shots = 20_000usize;
    for (a, n) in [(7u64, 15u64), (2, 15), (11, 15), (2, 21), (4, 21)] {
        let m = default_evaluation_qubits(n);
        let p = success_probability(a, n, m);
        assert!(p > 0.0 || !order(a, n).is_multiple_of(2), "a={a} n={n}");
        let mut circuit = order_finding(a, n, m).unwrap();
        for j in 0..m {
            circuit.measure(j, j).unwrap();
        }
        let mut rng = SeededRng::new(2024);
        let mut hits = 0usize;
        StateVectorBackend::default()
            .run_shots(&circuit, shots, &mut rng, &mut |bits| {
                let value = bits
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (j, &b)| acc | (u64::from(b) << j));
                let found = order_from_bits(value, m, a, n).unwrap();
                if found.is_some_and(|r| factors_from_order(a, r, n).unwrap().is_some()) {
                    hits += 1;
                }
            })
            .unwrap();
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
        let diff = (hits as f64 - shots as f64 * p).abs();
        assert!(
            diff <= 5.0 * sigma + 1.0,
            "a={a} n={n}: {hits}/{shots} vs p={p} (5σ = {})",
            5.0 * sigma
        );
    }
}

#[test]
fn single_attempt_success_probability_for_n15() {
    // a = 7 has order 4 and the evaluation register peaks at k = 2^m·s/4. s = 1, 3 give
    // the denominator 4, s = 2 gives 1/2 and the multiple 2·2 = 4 (7² = 4 ≢ 1), all with
    // the factors 3 × 5; s = 0 gives no convergent, so the success probability is 3/4.
    let p = success_probability(7, 15, 8);
    assert!((p - 0.75).abs() < 1e-12, "p = {p}");
}

/// Factors `n` with the retry loop: bases in order, one circuit run per base, up to 20
/// shots per run (the run is the same, so the shots model repeated attempts).
fn shor(n: u64, bases: &[u64], seed: u64) -> (u64, u64) {
    let m = default_evaluation_qubits(n);
    for &a in bases {
        let g = gcd(a, n);
        if g > 1 {
            return (g.min(n / g), g.max(n / g));
        }
        let mut circuit = order_finding(a, n, m).unwrap();
        for j in 0..m {
            circuit.measure(j, j).unwrap();
        }
        let mut rng = SeededRng::new(seed);
        let mut found = None;
        StateVectorBackend::default()
            .run_shots(&circuit, 20, &mut rng, &mut |bits| {
                if found.is_some() {
                    return;
                }
                let value = bits
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (j, &b)| acc | (u64::from(b) << j));
                if let Some(r) = order_from_bits(value, m, a, n).unwrap() {
                    found = factors_from_order(a, r, n).unwrap();
                }
            })
            .unwrap();
        if let Some(f) = found {
            return f;
        }
    }
    panic!("no base factored {n}");
}

#[test]
fn shor_factors_15_and_21() {
    assert_eq!(shor(15, &[7], 1), (3, 5));
    assert_eq!(shor(15, &[2, 7], 7), (3, 5));
    assert_eq!(shor(21, &[2, 5], 1), (3, 7));
}

#[test]
fn shor_factors_35() {
    assert_eq!(shor(35, &[2, 3], 3), (5, 7));
}

#[test]
fn order_from_bits_answers_only_true_orders() {
    for n in [15u64, 21, 35] {
        let m = default_evaluation_qubits(n);
        for a in coprime_bases(n) {
            let r = order(a, n);
            for bits in 0..(1u64 << m) {
                if let Some(found) = order_from_bits(bits, m, a, n).unwrap() {
                    assert!(
                        found >= 1 && found < n && pow_mod(a, found, n) == 1,
                        "a={a} n={n} bits={bits}: {found} is not an order"
                    );
                    assert_eq!(found % r, 0, "a={a} n={n} bits={bits}: {found}");
                }
            }
        }
    }
}

#[test]
fn order_from_bits_finds_the_order_at_every_exact_peak() {
    // The peak nearest to 2^m·s/r with gcd(s, r) = 1 must give r itself.
    for n in [15u64, 21, 35] {
        let m = default_evaluation_qubits(n);
        for a in coprime_bases(n) {
            let r = order(a, n);
            for s in (1..r).filter(|&s| gcd(s, r) == 1) {
                let k = ((s << m) as f64 / r as f64).round() as u64;
                let bits = k.reverse_bits() >> (64 - m);
                assert_eq!(
                    order_from_bits(bits, m, a, n).unwrap(),
                    Some(r),
                    "a={a} n={n} r={r} s={s}"
                );
            }
        }
    }
}

#[test]
fn order_from_bits_gives_nothing_for_the_zero_phase() {
    assert_eq!(order_from_bits(0, 8, 7, 15).unwrap(), None);
}

#[test]
fn factors_from_order_agrees_with_trial_division() {
    for n in [15u64, 21, 35, 77, 91, 143] {
        let divisors: Vec<u64> = (2..n).filter(|d| n % d == 0).collect();
        let p = divisors[0];
        let q = n / p;
        for a in coprime_bases(n) {
            let r = order(a, n);
            let got = factors_from_order(a, r, n).unwrap();
            let expected = r.is_multiple_of(2) && pow_mod(a, r / 2, n) != n - 1;
            assert_eq!(got.is_some(), expected, "a={a} n={n} r={r}");
            if let Some((f, g)) = got {
                assert_eq!((f, g), (p, q), "a={a} n={n} r={r}");
            }
            // Not an order: nothing.
            assert_eq!(factors_from_order(a, r + 1, n).unwrap(), None);
            assert_eq!(factors_from_order(a, 0, n).unwrap(), None);
        }
    }
}

#[test]
fn factors_from_order_returns_divisors_of_a_composite_with_three_factors() {
    // n = 45 is not a product of two primes: the result is still two non-trivial divisors.
    let n = 45;
    for a in coprime_bases(n) {
        if let Some((f, g)) = factors_from_order(a, order(a, n), n).unwrap() {
            assert!(f > 1 && g > 1 && f < n && g < n && n % f == 0 && n % g == 0);
            assert!(f <= g);
        }
    }
}
