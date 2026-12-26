//! `Session::fork`: a copy with a generator of its own (`docs/game-session.md`, D6).

use qcore_ir::{Circuit, Observable};
use qcore_rt::Session;
use qcore_sim::{MpsOptions, NoiseModel, PauliChannel, SimOptions};

const N: usize = 4;

/// One session of every engine, two of them noisy.
fn sessions(seed: u64) -> Vec<Session> {
    let noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.1).unwrap())
        .unwrap();
    let options = SimOptions::default();
    vec![
        Session::new(N, seed).unwrap(),
        Session::with_noise(N, seed, options, noise.clone()).unwrap(),
        Session::with_mps(N, seed, MpsOptions::default(), None).unwrap(),
        Session::with_density_matrix(N, seed, options, Some(noise)).unwrap(),
        Session::with_stabilizer(N, seed, None).unwrap(),
    ]
}

/// `H` on every qubit: each measurement is a fair coin.
fn coins() -> Circuit {
    let mut c = Circuit::new(N, 0);
    for q in 0..N {
        c.h(q).unwrap();
    }
    c
}

fn measure_all(s: &mut Session) -> Vec<bool> {
    (0..N).map(|q| s.measure(q).unwrap()).collect()
}

#[test]
fn a_fork_starts_from_the_same_state_with_queued_gates() {
    for mut s in sessions(3) {
        s.apply(&coins()).unwrap();
        s.measure(1).unwrap();
        s.apply(&coins()).unwrap(); // still queued
        let mut twin = s.clone();
        let mut fork = s.fork(3);
        let x = Observable::from_labels(&[("IIXI", 1.0), ("ZIIZ", 0.5)]).unwrap();
        if s.noise().is_none() {
            let expected = twin.expectation(&x).unwrap();
            assert_eq!(fork.expectation(&x).unwrap().to_bits(), expected.to_bits());
        }
        assert_eq!(fork.num_qubits(), N);
        assert_eq!(fork.noise(), s.noise());
    }
}

#[test]
fn acting_on_a_fork_changes_nothing_in_the_original() {
    for seed in 0..50 {
        let forked = sessions(seed).into_iter().map(|mut s| {
            s.apply(&coins()).unwrap();
            let mut fork = s.fork(seed + 1000);
            measure_all(&mut fork);
            fork.reset(0).unwrap();
            measure_all(&mut s)
        });
        let plain = sessions(seed).into_iter().map(|mut s| {
            s.apply(&coins()).unwrap();
            measure_all(&mut s)
        });
        assert!(forked.eq(plain), "seed {seed}");
    }
}

#[test]
fn a_fork_draws_from_its_own_seed() {
    // A fork that kept the original's generator would agree every time; four fair coins
    // agree by chance once in 16.
    let mut agree = [0; 5];
    for seed in 0..200 {
        for (i, mut s) in sessions(seed).into_iter().enumerate() {
            s.apply(&coins()).unwrap();
            let mut fork = s.fork(seed + 1000);
            let mut again = s.fork(seed + 1000);
            let preview = measure_all(&mut fork);
            assert_eq!(preview, measure_all(&mut again), "one seed, one outcome");
            agree[i] += u32::from(preview == measure_all(&mut s));
        }
    }
    assert!(agree.iter().all(|&n| n < 40), "{agree:?} of 200");
}

#[test]
fn a_fork_copies_the_shared_register() {
    let mut s = Session::new(1, 0).unwrap();
    s.share_classical(2, &[]).unwrap();
    s.set_register(&[true, false]).unwrap();
    let mut fork = s.fork(9);
    assert_eq!(fork.register(), [true, false]);
    fork.set_register(&[false, true]).unwrap();
    assert_eq!(s.register(), [true, false]);
}
