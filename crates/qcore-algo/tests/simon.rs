//! Simon's algorithm: analytic distribution, recovery and errors (D1 of `docs/algorithms.md`).

use qcore_algo::{simon, simon_recover, AlgoError};
use qcore_sim::StateVector;

/// Probability of each value of the input register (qubits `0..n`).
fn input_marginal(n: usize, secret: u64) -> Vec<f64> {
    let probs = StateVector::from_circuit(&simon(n, secret).unwrap())
        .unwrap()
        .probabilities();
    let mut marginal = vec![0.0; 1 << n];
    for (i, p) in probs.iter().enumerate() {
        marginal[i & ((1 << n) - 1)] += p;
    }
    marginal
}

fn orthogonal(y: u64, s: u64) -> bool {
    (y & s).count_ones().is_multiple_of(2)
}

#[test]
fn input_register_is_uniform_on_the_orthogonal_subspace() {
    for n in 1..=4usize {
        for secret in 1..(1u64 << n) {
            let marginal = input_marginal(n, secret);
            let p = 2f64.powi(1 - n as i32);
            for (y, got) in marginal.iter().enumerate() {
                let want = if orthogonal(y as u64, secret) { p } else { 0.0 };
                assert!(
                    (got - want).abs() < 1e-12,
                    "n={n} s={secret:#b} y={y}: {got}"
                );
            }
        }
    }
}

#[test]
fn circuit_shape_follows_the_layout() {
    let c = simon(3, 0b110).unwrap();
    assert_eq!(c.num_qubits(), 6);
    assert_eq!(c.num_clbits(), 3);
}

#[test]
fn all_valid_samples_recover_the_secret() {
    for n in 1..=4usize {
        for secret in 1..(1u64 << n) {
            let valid: Vec<u64> = (0..1u64 << n).filter(|&y| orthogonal(y, secret)).collect();
            assert_eq!(valid.len(), 1 << (n - 1));
            assert_eq!(
                simon_recover(n, &valid).unwrap(),
                Some(secret),
                "n={n} s={secret:#b}"
            );
            // Order and repeats do not matter.
            let mut shuffled: Vec<u64> = valid.iter().rev().chain(valid.iter()).copied().collect();
            shuffled.rotate_left(valid.len() / 2);
            assert_eq!(simon_recover(n, &shuffled).unwrap(), Some(secret));
        }
    }
}

#[test]
fn fewer_independent_samples_give_none() {
    // n = 4, s = 0b1011: three independent valid samples are enough, two are not.
    let s = 0b1011;
    let independent = [0b0011u64, 0b1001, 0b0100];
    assert!(independent.iter().all(|&y| orthogonal(y, s)));
    assert_eq!(simon_recover(4, &independent).unwrap(), Some(s));
    assert_eq!(simon_recover(4, &independent[..2]).unwrap(), None);
    // Dependent samples do not count: 0b0011 ^ 0b1001 = 0b1010.
    assert_eq!(simon_recover(4, &[0b0011, 0b1001, 0b1010]).unwrap(), None);
    assert_eq!(simon_recover(4, &[0, 0, 0]).unwrap(), None);
    assert_eq!(simon_recover(4, &[]).unwrap(), None);
    // Samples that span all n dimensions leave only the zero string.
    assert_eq!(simon_recover(2, &[0b01, 0b10]).unwrap(), None);
    // n = 1 needs no samples: the only non-zero string is 1.
    assert_eq!(simon_recover(1, &[]).unwrap(), Some(1));
}

#[test]
fn recovery_works_for_wide_registers() {
    let n = 40;
    let secret = (1u64 << 39) | 0b1010_0110;
    // n - 1 independent valid samples: e_k, plus the top bit when s_k = 1 (s's top bit is set).
    let top = 39;
    let samples: Vec<u64> = (0..top as u32)
        .map(|k| (1u64 << k) | ((secret >> k & 1) << top))
        .collect();
    assert!(samples.iter().all(|&y| orthogonal(y, secret)));
    assert_eq!(simon_recover(n, &samples).unwrap(), Some(secret));
}

#[test]
fn invalid_arguments_are_errors() {
    assert_eq!(simon(3, 0).unwrap_err(), AlgoError::ZeroSecret);
    assert_eq!(
        simon(3, 0b1000).unwrap_err(),
        AlgoError::MaskOutOfRange { mask: 0b1000, n: 3 }
    );
    assert_eq!(
        simon(0, 1).unwrap_err(),
        AlgoError::InvalidRegisterSize { n: 0 }
    );
    assert_eq!(
        simon_recover(3, &[0b111, 0b1000]).unwrap_err(),
        AlgoError::MaskOutOfRange { mask: 0b1000, n: 3 }
    );
    assert_eq!(
        simon_recover(0, &[]).unwrap_err(),
        AlgoError::InvalidRegisterSize { n: 0 }
    );
}

#[test]
fn output_register_holds_the_two_to_one_function_with_the_lowest_bit_pivot() {
    // f(x) = x ^ (x_j · s), j the lowest set bit of s: uniform on the image of f, and
    // output bit j is constant 0. (The input register alone cannot tell the pivot apart.)
    for n in 1..=4usize {
        for secret in 1..(1u64 << n) {
            let j = secret.trailing_zeros();
            let probs = StateVector::from_circuit(&simon(n, secret).unwrap())
                .unwrap()
                .probabilities();
            let mut output = vec![0.0; 1 << n];
            for (i, p) in probs.iter().enumerate() {
                output[i >> n] += p;
            }
            let mut want = vec![0.0; 1 << n];
            for x in 0..1u64 << n {
                let f = x ^ ((x >> j & 1) * secret);
                want[f as usize] += 2f64.powi(-(n as i32));
            }
            for (y, (g, w)) in output.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() < 1e-12,
                    "n={n} s={secret:#b} f={y}: {g} vs {w}"
                );
            }
        }
    }
}
