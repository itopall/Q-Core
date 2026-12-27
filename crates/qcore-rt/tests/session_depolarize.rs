//! `Session::depolarize` (`docs/game-session.md`, D4).

use num_complex::Complex64;
use qcore_ir::Circuit;
use qcore_rt::Session;
use qcore_sim::{
    MpsOptions, NoiseModel, PauliChannel, RandomSource, SeededRng, SimError, SimOptions,
};

fn mixed(n: usize, seed: u64, noise: Option<NoiseModel>) -> Session {
    Session::with_density_matrix(n, seed, SimOptions::default(), noise).unwrap()
}

/// An entangled state on three qubits without a symmetry between them.
fn scramble() -> Circuit {
    let mut c = Circuit::new(3, 0);
    c.ry(0.7, 0).unwrap().cx(0, 1).unwrap();
    c.rx(1.1, 1).unwrap().cx(1, 2).unwrap();
    c.ry(0.4, 2).unwrap().rz(0.9, 0).unwrap();
    c
}

/// `(1 − p) ρ + p · Tr_q(ρ) ⊗ I/2`, entry by entry.
fn depolarized(rho: &[Complex64], n: usize, q: usize, p: f64) -> Vec<Complex64> {
    let (dim, bit) = (1 << n, 1 << q);
    (0..dim * dim)
        .map(|i| {
            let (r, c) = (i / dim, i % dim);
            let traced = if (r ^ c) & bit == 0 {
                (rho[(r & !bit) * dim + (c & !bit)] + rho[(r | bit) * dim + (c | bit)]) * 0.5
            } else {
                Complex64::new(0.0, 0.0)
            };
            rho[i] * (1.0 - p) + traced * p
        })
        .collect()
}

#[test]
fn it_is_the_depolarizing_channel_on_that_qubit() {
    for q in 0..3 {
        for p in [0.0, 0.1, 0.5, 1.0] {
            let mut s = mixed(3, 0, None);
            s.apply(&scramble()).unwrap();
            let expected = depolarized(s.density_matrix().unwrap(), 3, q, p);
            s.depolarize(q, p).unwrap();
            for (a, b) in s.density_matrix().unwrap().iter().zip(&expected) {
                assert!((a - b).norm() < 1e-12, "qubit {q}, amount {p}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn it_runs_after_the_queued_gates_and_before_later_ones() {
    // Before the CX, the fade would reach qubit 1 through it; after it, it does not.
    let mut link = Circuit::new(2, 0);
    link.x(0).unwrap().cx(0, 1).unwrap();
    let mut s = mixed(2, 0, None);
    s.apply(&link).unwrap(); // queued: nothing has read the state yet
    s.depolarize(0, 0.5).unwrap();
    let mut unlink = Circuit::new(2, 0);
    unlink.cx(0, 1).unwrap();
    s.apply(&unlink).unwrap();
    assert!((s.probability(0).unwrap() - 0.75).abs() < 1e-12);
    // Qubit 1 was 1 for certain, and the second CX flips it when qubit 0 is 1.
    assert!((s.probability(1).unwrap() - 0.25).abs() < 1e-12);
}

#[test]
fn it_takes_no_draw() {
    let generator = |s: &mut Session| s.save().unwrap()[12..44].to_vec();
    let mut s = mixed(3, 11, None);
    s.apply(&scramble()).unwrap();
    s.measure(1).unwrap();
    let before = generator(&mut s);
    s.depolarize(0, 0.3).unwrap();
    s.depolarize(2, 1.0).unwrap();
    assert_eq!(generator(&mut s), before);
    s.measure(0).unwrap();
    assert_ne!(generator(&mut s), before);
}

#[test]
fn measured_frequencies_are_the_odds_shown() {
    const SEEDS: u64 = 20_000;
    let mut odds = Vec::new();
    let mut counts = [0u32; 8];
    for seed in 0..SEEDS {
        let mut s = mixed(3, seed, None);
        s.apply(&scramble()).unwrap();
        s.depolarize(0, 0.4).unwrap();
        s.depolarize(1, 0.2).unwrap();
        odds = s.probabilities().unwrap();
        let outcome: usize = (0..3)
            .map(|q| usize::from(s.measure(q).unwrap()) << q)
            .sum();
        counts[outcome] += 1;
    }
    for (i, (&p, &count)) in odds.iter().zip(&counts).enumerate() {
        let error = (p * (1.0 - p) / SEEDS as f64).sqrt();
        let found = f64::from(count) / SEEDS as f64;
        assert!((found - p).abs() < 4.0 * error, "{i}: {found} vs {p}");
    }
}

#[test]
fn a_faded_session_is_saved_and_continues_bit_for_bit() {
    for seed in 0..40 {
        let mut original = mixed(3, seed, None);
        original.apply(&scramble()).unwrap();
        original.depolarize(1, 0.3).unwrap();
        let mut restored = Session::restore(&original.save().unwrap()).unwrap();
        let mut script = SeededRng::new(seed + 90);
        for _ in 0..10 {
            let q = (script.next_u64() % 3) as usize;
            let amount = script.next_f64();
            for s in [&mut original, &mut restored] {
                s.depolarize(q, amount).unwrap();
                s.apply(&scramble()).unwrap();
            }
            let t = (q + 1) % 3;
            assert_eq!(original.measure(t).unwrap(), restored.measure(t).unwrap());
        }
        assert_eq!(original.save().unwrap(), restored.save().unwrap());
    }
}

#[test]
fn the_sessions_own_noise_stays_out_of_it() {
    let noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(0.5).unwrap())
        .unwrap();
    let mut s = mixed(1, 0, Some(noise));
    s.depolarize(0, 0.2).unwrap();
    assert!((s.probability(0).unwrap() - 0.1).abs() < 1e-12);
}

#[test]
fn refusals_leave_the_session_as_it_was() {
    let mut s = mixed(3, 5, None);
    s.apply(&scramble()).unwrap();
    let before = s.save().unwrap();
    for amount in [-0.1, 1.0 + 1e-9, f64::NAN, f64::INFINITY] {
        assert_eq!(s.depolarize(0, amount), Err(SimError::InvalidProbability));
    }
    assert_eq!(
        s.depolarize(3, 0.5),
        Err(SimError::QubitOutOfRange {
            qubit: 3,
            num_qubits: 3
        })
    );
    assert_eq!(s.save().unwrap(), before);
    for mut s in [
        Session::new(3, 0).unwrap(),
        Session::with_mps(3, 0, MpsOptions::default(), None).unwrap(),
        Session::with_stabilizer(3, 0, None).unwrap(),
    ] {
        assert_eq!(s.depolarize(0, 0.5), Err(SimError::NeedsDensityMatrix));
    }
}
