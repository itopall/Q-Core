//! `Session::save` and `Session::restore` (`docs/game-session.md`, D3).

use num_complex::Complex64;
use qcore_ir::Circuit;
use qcore_rt::{SaveError, Session};
use qcore_sim::{
    DensityMatrix, MpsOptions, NoiseModel, RandomSource, SeededRng, SimError, SimOptions,
    StateVector,
};

/// `|0⟩` on one qubit, seed 0, before any draw: written by a separate Python script from
/// the table in `session/save.rs`.
const GOLDEN: &str = "51434f524553455301000001afcd1d7b39a820e2f465b9a16a9e786e4f450980185dc406ec814c72a8b88bf8000000000000f03f000000000000000000000000000000000000000000000000ad170ca540c72721";

const N: usize = 5;
const HEADER: usize = 44;

fn golden() -> Vec<u8> {
    (0..GOLDEN.len() / 2)
        .map(|i| u8::from_str_radix(&GOLDEN[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// The checksum of the format, to seal bytes edited by a test.
fn seal(mut content: Vec<u8>) -> Vec<u8> {
    let sum = content.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    content.extend_from_slice(&sum.to_le_bytes());
    content
}

fn engines(seed: u64) -> [Session; 2] {
    [
        Session::new(N, seed).unwrap(),
        Session::with_density_matrix(N, seed, SimOptions::default(), None).unwrap(),
    ]
}

/// One pseudo-random call: mostly gates, sometimes a measurement or a reset. Returns the
/// outcome of a measurement.
fn step(s: &mut Session, script: &mut SeededRng) -> Option<bool> {
    let q = (script.next_u64() % N as u64) as usize;
    let t = (q + 1 + (script.next_u64() % (N as u64 - 1)) as usize) % N;
    let angle = 6.0 * script.next_f64();
    let mut c = Circuit::new(N, 0);
    match script.next_u64() % 8 {
        0 | 1 => {
            c.h(q).unwrap();
        }
        2 | 3 => {
            c.ry(angle, q).unwrap();
        }
        4 => {
            c.rz(angle, q).unwrap();
        }
        5 => {
            c.cx(q, t).unwrap();
        }
        6 => return Some(s.measure(q).unwrap()),
        _ => {
            s.reset(q).unwrap();
            return None;
        }
    }
    s.apply(&c).unwrap();
    None
}

fn state_bits(s: &mut Session) -> Vec<[u64; 2]> {
    let rho = s.density_matrix().unwrap();
    rho.iter()
        .map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

#[test]
fn a_restored_session_continues_bit_for_bit() {
    for seed in 0..40 {
        for mut original in engines(seed) {
            let mut script = SeededRng::new(seed + 500);
            for _ in 0..(seed % 13) * 3 {
                step(&mut original, &mut script);
            }
            let bytes = original.save().unwrap();
            let mut restored = Session::restore(&bytes).unwrap();
            assert_eq!(restored.num_qubits(), N);
            assert_eq!(
                restored.save().unwrap(),
                bytes,
                "saving again gives the same bytes"
            );
            let mut twin = script.clone();
            for _ in 0..30 {
                assert_eq!(
                    step(&mut original, &mut script),
                    step(&mut restored, &mut twin)
                );
            }
            assert_eq!(
                state_bits(&mut original),
                state_bits(&mut restored),
                "seed {seed}"
            );
            assert_eq!(original.sample(20).unwrap(), restored.sample(20).unwrap());
        }
    }
}

#[test]
fn a_save_holds_the_queued_gates() {
    for mut s in engines(1) {
        let mut c = Circuit::new(N, 0);
        c.x(2).unwrap();
        s.apply(&c).unwrap(); // queued: nothing has read the state yet
        let len = s.save_len().unwrap();
        let bytes = s.save().unwrap();
        assert_eq!(bytes.len(), len);
        assert_eq!(
            Session::restore(&bytes).unwrap().probability(2).unwrap(),
            1.0
        );
    }
}

#[test]
fn a_restored_session_gives_the_outcome_the_original_would_have() {
    // The generator is part of the save: loading again does not turn the luck.
    let mut ones = 0;
    for seed in 0..200 {
        let mut s = Session::new(1, seed).unwrap();
        let mut c = Circuit::new(1, 0);
        c.h(0).unwrap();
        s.apply(&c).unwrap();
        s.measure(0).unwrap();
        s.apply(&c).unwrap();
        let bytes = s.save().unwrap();
        let outcome = s.measure(0).unwrap();
        for _ in 0..3 {
            assert_eq!(
                Session::restore(&bytes).unwrap().measure(0).unwrap(),
                outcome
            );
        }
        ones += u32::from(outcome);
    }
    assert!((60..140).contains(&ones), "{ones} of 200");
}

#[test]
fn the_format_is_pinned() {
    assert_eq!(Session::new(1, 0).unwrap().save().unwrap(), golden());
    let mut dm = Session::with_density_matrix(2, 9, SimOptions::default(), None).unwrap();
    let bytes = dm.save().unwrap();
    assert_eq!(bytes.len(), HEADER + 16 * 16 + 8);
    assert_eq!(bytes[8..12], [1, 0, 1, 2]);
    assert_eq!(seal(bytes[..bytes.len() - 8].to_vec()), bytes);
    // ρ is stored row by row: after Rx(θ) on |0⟩, ρ[0][1] = i·sin(θ)/2 and ρ[1][0] is its
    // conjugate.
    let mut c = Circuit::new(1, 0);
    c.rx(1.0, 0).unwrap();
    let mut dm = Session::with_density_matrix(1, 0, SimOptions::default(), None).unwrap();
    dm.apply(&c).unwrap();
    let bytes = dm.save().unwrap();
    let im = f64::from_le_bytes(bytes[HEADER + 24..HEADER + 32].try_into().unwrap());
    assert!((im - 0.5 * 1f64.sin()).abs() < 1e-12, "Im ρ[0][1] = {im}");
}

#[test]
fn every_damaged_byte_and_length_is_refused() {
    let good = golden();
    for i in 0..good.len() {
        for flip in [1u8, 0x80, 0xff] {
            let mut bad = good.clone();
            bad[i] ^= flip;
            assert!(Session::restore(&bad).is_err(), "byte {i} ^ {flip}");
        }
    }
    for len in 0..good.len() {
        assert!(Session::restore(&good[..len]).is_err(), "cut to {len}");
    }
    let mut long = good.clone();
    long.push(0);
    assert!(matches!(
        Session::restore(&long),
        Err(SaveError::WrongLength {
            expected: 84,
            found: 85
        })
    ));
}

#[test]
fn each_refusal_names_its_reason() {
    let content = golden()[..76].to_vec();
    let edited = |at: usize, bytes: &[u8]| {
        let mut c = content.clone();
        c[at..at + bytes.len()].copy_from_slice(bytes);
        Session::restore(&seal(c)).unwrap_err()
    };
    assert_eq!(edited(0, b"X"), SaveError::NotASave);
    assert_eq!(Session::restore(&[]).unwrap_err(), SaveError::NotASave);
    assert!(matches!(
        Session::restore(b"QCORESES\x01").unwrap_err(),
        SaveError::WrongLength { found: 9, .. }
    ));
    assert_eq!(edited(8, &[2]), SaveError::UnknownVersion { version: 2 });
    assert_eq!(
        edited(8, &[1, 1]),
        SaveError::UnknownVersion { version: 257 }
    );
    assert_eq!(edited(10, &[2]), SaveError::UnknownEngine { engine: 2 });
    for (engine, max) in [(0, 30), (1, 14)] {
        // Refused by the size before any length is computed or memory asked for.
        assert_eq!(
            edited(10, &[engine, 255]),
            SaveError::Sim(SimError::TooManyQubits {
                requested: 255,
                max
            })
        );
        assert!(matches!(
            edited(10, &[engine, max as u8]),
            SaveError::WrongLength { .. }
        ));
    }
    let mut damaged = golden();
    damaged[60] ^= 1;
    assert_eq!(Session::restore(&damaged).unwrap_err(), SaveError::Damaged);
    assert_eq!(
        edited(12, &[0; 32]),
        SaveError::InvalidState,
        "a generator of zeros"
    );
    for bad in [f64::NAN, f64::INFINITY, 0.0, 1.001] {
        assert_eq!(
            edited(HEADER, &bad.to_le_bytes()),
            SaveError::InvalidState,
            "{bad}"
        );
    }
}

#[test]
fn sessions_the_format_cannot_hold_are_refused_and_stay() {
    let options = SimOptions::default();
    let noise = NoiseModel::new();
    let mut shared = Session::new(2, 3).unwrap();
    shared.share_classical(1, &[]).unwrap();
    let sessions = [
        Session::with_noise(2, 3, options, noise.clone()).unwrap(),
        Session::with_density_matrix(2, 3, options, Some(noise)).unwrap(),
        shared,
        Session::with_mps(2, 3, MpsOptions::default(), None).unwrap(),
        Session::with_stabilizer(2, 3, None).unwrap(),
    ];
    let mut c = Circuit::new(2, 0);
    c.h(0).unwrap().cx(0, 1).unwrap();
    for mut s in sessions {
        s.apply(&c).unwrap();
        let mut twin = s.clone();
        let refused = s.save().unwrap_err();
        assert!(matches!(refused, SaveError::Unsupported { .. }));
        assert_eq!(s.save_len(), Err(refused));
        assert_eq!(s.measure(0).unwrap(), twin.measure(0).unwrap());
    }
}

#[test]
fn a_long_session_stays_within_the_tolerance() {
    // Rounding adds up over a long game; its save must still load.
    for mut s in engines(5) {
        let mut script = SeededRng::new(77);
        let mut c = Circuit::new(N, 0);
        for _ in 0..20_000 {
            let q = (script.next_u64() % N as u64) as usize;
            c.ry(6.0 * script.next_f64(), q).unwrap();
            c.cx(q, (q + 1) % N).unwrap();
        }
        s.apply(&c).unwrap();
        let bytes = s.save().unwrap();
        let drift = (s.probabilities().unwrap().iter().sum::<f64>() - 1.0).abs();
        assert!(drift < 1e-9, "norm drift {drift:e} after 40 000 gates");
        Session::restore(&bytes).unwrap();
    }
}

#[test]
fn states_from_values_are_checked() {
    let options = SimOptions::default();
    let z = |re: f64, im: f64| Complex64::new(re, im);
    let sv = |v: Vec<Complex64>| StateVector::from_amplitudes_with(v, options);
    let dm = |v: Vec<Complex64>| DensityMatrix::from_matrix_with(v, options);
    assert_eq!(sv(vec![z(0.6, 0.0), z(0.0, -0.8)]).unwrap().num_qubits(), 1);
    assert_eq!(
        dm(vec![z(0.5, 0.0), z(0.0, 0.5), z(0.0, -0.5), z(0.5, 0.0)])
            .unwrap()
            .num_qubits(),
        1
    );
    let invalid = Err(SimError::InvalidState);
    assert_eq!(sv(vec![]).map(|_| ()), invalid);
    assert_eq!(
        sv(vec![z(1.0, 0.0), z(0.0, 0.0), z(0.0, 0.0)]).map(|_| ()),
        invalid
    );
    assert_eq!(sv(vec![z(1.0, 0.0), z(f64::NAN, 0.0)]).map(|_| ()), invalid);
    // Eight entries are no square matrix; then trace, Hermiticity and finiteness.
    let mut eight = vec![z(0.0, 0.0); 8];
    eight[0] = z(1.0, 0.0);
    assert_eq!(dm(eight).map(|_| ()), invalid);
    assert_eq!(
        dm(vec![z(0.5, 0.0), z(0.0, 0.0), z(0.0, 0.0), z(0.4, 0.0)]).map(|_| ()),
        invalid
    );
    assert_eq!(
        dm(vec![z(0.5, 0.0), z(0.0, 0.5), z(0.0, 0.5), z(0.5, 0.0)]).map(|_| ()),
        invalid
    );
    assert_eq!(
        dm(vec![z(0.5, 0.1), z(0.0, 0.0), z(0.0, 0.0), z(0.5, 0.0)]).map(|_| ()),
        invalid
    );
    assert_eq!(
        dm(vec![
            z(f64::NAN, 0.0),
            z(0.0, 0.0),
            z(0.0, 0.0),
            z(1.0, 0.0)
        ])
        .map(|_| ()),
        invalid
    );
}
