//! Circuits with mid-circuit measurement or reset (#100): `run_shots` shares the
//! work before each measurement across shots (an outcome tree), and must give the
//! same bits per seed, shot by shot, as the per-shot path of v0.3.0.
//!
//! `delay` (#98) is the identity on the shared path; idle noise on the density matrix
//! goes through the tree (unit tests in `branch.rs`), and on the other backends it
//! keeps the per-shot path.
//!
//! The digests below were computed with v0.3.0 (`f797a5d`), before the tree existed:
//! each is a hash of every shot's bits, in shot order.

use qcore_ir::{Circuit, TimeUnit};
use qcore_sim::{
    Backend, DensityMatrixBackend, KrausChannel, NoiseModel, PauliChannel, RandomSource,
    ReadoutError, SeededRng, SimOptions, StabilizerBackend, StateVectorBackend,
};

const SHOTS: usize = 400;

/// FNV-1a over every shot's bits, with a separator per shot.
fn digest(backend: &dyn Backend, c: &Circuit, seed: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    backend
        .run_shots(c, SHOTS, &mut SeededRng::new(seed), &mut |bits| {
            for &b in bits {
                eat(u8::from(b));
            }
            eat(2);
        })
        .unwrap();
    h
}

fn random_layer(c: &mut Circuit, n: usize, depth: usize, seed: u64) {
    let mut rng = SeededRng::new(seed);
    for _ in 0..depth {
        for q in 0..n {
            c.ry(rng.next_f64() * 3.0, q).unwrap();
            c.rz(rng.next_f64() * 3.0, q).unwrap();
        }
        for q in 0..n - 1 {
            c.cx(q, q + 1).unwrap();
        }
    }
}

/// Two qubits measured mid-circuit and used again, then everything measured.
fn teleport(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n + 2);
    random_layer(&mut c, n, 4, n as u64);
    c.cx(0, 1).unwrap().h(0).unwrap();
    c.measure(0, n).unwrap().measure(1, n + 1).unwrap();
    c.cx(1, 2).unwrap().h(0).unwrap().cx(0, 2).unwrap();
    c.ry(0.4, 1).unwrap();
    for q in 0..n {
        c.measure(q, q).unwrap();
    }
    c
}

/// Rounds of rotate, entangle, measure and reset on qubit 0 (random outcomes).
fn meas_reset(n: usize, rounds: usize) -> Circuit {
    let mut c = Circuit::new(n, rounds + n);
    random_layer(&mut c, n, 3, 7 + n as u64);
    for r in 0..rounds {
        c.ry(0.3 + 0.2 * r as f64, 0).unwrap().cx(0, 1).unwrap();
        c.measure(0, r).unwrap().reset(0).unwrap();
    }
    for q in 0..n {
        c.measure(q, rounds + q).unwrap();
    }
    c
}

/// A distance-`d` repetition code in a GHZ state with `rounds` rounds of parity
/// checks, measure and reset; Clifford, with deterministic syndromes.
fn syndrome(d: usize, rounds: usize) -> Circuit {
    let n = 2 * d - 1;
    let mut c = Circuit::new(n, rounds * (d - 1) + d);
    c.h(0).unwrap();
    for q in 0..d - 1 {
        c.cx(q, q + 1).unwrap();
    }
    let mut clbit = 0;
    for _ in 0..rounds {
        for a in 0..d - 1 {
            c.cx(a, d + a).unwrap().cx(a + 1, d + a).unwrap();
        }
        for a in 0..d - 1 {
            c.measure(d + a, clbit).unwrap().reset(d + a).unwrap();
            clbit += 1;
        }
    }
    for q in 0..d {
        c.measure(q, clbit + q).unwrap();
    }
    c
}

/// A Clifford circuit with random mid-circuit outcomes: H, S and CX between
/// measurements and resets.
fn clifford_mid(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 2 * n);
    for round in 0..2 {
        for q in 0..n {
            c.h(q).unwrap();
            if q % 2 == round {
                c.s(q).unwrap();
            }
        }
        for q in 0..n - 1 {
            c.cx(q, q + 1).unwrap();
        }
        c.measure(round, round).unwrap().reset(round).unwrap();
        c.h(round).unwrap();
    }
    for q in 0..n {
        c.measure(q, n + q).unwrap();
    }
    c
}

fn readout() -> NoiseModel {
    NoiseModel::new().with_readout_error(ReadoutError::new(0.03, 0.05).unwrap())
}

fn kraus_model() -> NoiseModel {
    NoiseModel::new()
        .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.05).unwrap())
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.02).unwrap())
        .unwrap()
        .with_readout_error(ReadoutError::new(0.02, 0.04).unwrap())
}

/// `(name, backend, circuit)` for every pinned case.
fn cases() -> Vec<(String, Box<dyn Backend>, Circuit)> {
    let mut out: Vec<(String, Box<dyn Backend>, Circuit)> = Vec::new();
    let circuits = [
        ("teleport5", teleport(5)),
        ("meas_reset4x6", meas_reset(4, 6)),
        ("syndrome3x3", syndrome(3, 3)),
    ];
    for (name, c) in &circuits {
        for (opt, options) in [
            ("default", SimOptions::default()),
            ("plain", SimOptions::PLAIN),
        ] {
            let sv = StateVectorBackend::default().with_options(options);
            out.push((format!("sv/{name}/{opt}"), Box::new(sv.clone()), c.clone()));
            out.push((
                format!("sv/{name}/{opt}/readout"),
                Box::new(sv.with_noise(readout())),
                c.clone(),
            ));
        }
        for (opt, options) in [
            ("default", SimOptions::default()),
            ("plain", SimOptions::PLAIN),
        ] {
            let dm = DensityMatrixBackend::default().with_options(options);
            out.push((format!("dm/{name}/{opt}"), Box::new(dm.clone()), c.clone()));
            out.push((
                format!("dm/{name}/{opt}/noisy"),
                Box::new(dm.with_noise(kraus_model())),
                c.clone(),
            ));
        }
    }
    for (name, c) in [
        ("syndrome4x3", syndrome(4, 3)),
        ("clifford_mid6", clifford_mid(6)),
    ] {
        let st = StabilizerBackend::default();
        out.push((format!("stab/{name}"), Box::new(st.clone()), c.clone()));
        out.push((
            format!("stab/{name}/readout"),
            Box::new(st.with_noise(readout())),
            c,
        ));
    }
    out
}

const PINNED: &[(&str, [u64; 2])] = &[
    (
        "sv/teleport5/default",
        [0xab2c4f73d805430f, 0x6df398d2e96eebf3],
    ),
    (
        "sv/teleport5/default/readout",
        [0x79381a9a0a2bf51e, 0x43c122925ce22822],
    ),
    (
        "sv/teleport5/plain",
        [0xab2c4f73d805430f, 0x6df398d2e96eebf3],
    ),
    (
        "sv/teleport5/plain/readout",
        [0x79381a9a0a2bf51e, 0x43c122925ce22822],
    ),
    (
        "dm/teleport5/default",
        [0xab2c4f73d805430f, 0x6df398d2e96eebf3],
    ),
    (
        "dm/teleport5/default/noisy",
        [0x1807ed42c2cda677, 0x8ea3d53f848d53dc],
    ),
    (
        "dm/teleport5/plain",
        [0xab2c4f73d805430f, 0x6df398d2e96eebf3],
    ),
    (
        "dm/teleport5/plain/noisy",
        [0x1807ed42c2cda677, 0x8ea3d53f848d53dc],
    ),
    (
        "sv/meas_reset4x6/default",
        [0x91ac3581df20c4a6, 0x418d5f0d3b934f2d],
    ),
    (
        "sv/meas_reset4x6/default/readout",
        [0x9dfb6b45bd78f2e5, 0x287e808e82ac6301],
    ),
    (
        "sv/meas_reset4x6/plain",
        [0x91ac3581df20c4a6, 0x418d5f0d3b934f2d],
    ),
    (
        "sv/meas_reset4x6/plain/readout",
        [0x9dfb6b45bd78f2e5, 0x287e808e82ac6301],
    ),
    (
        "dm/meas_reset4x6/default",
        [0xf89427a27f2b1625, 0xc4147511d71531d9],
    ),
    (
        "dm/meas_reset4x6/default/noisy",
        [0x6de258142b74b86a, 0xed64de6f867b7d37],
    ),
    (
        "dm/meas_reset4x6/plain",
        [0xf89427a27f2b1625, 0xc4147511d71531d9],
    ),
    (
        "dm/meas_reset4x6/plain/noisy",
        [0x6de258142b74b86a, 0xed64de6f867b7d37],
    ),
    (
        "sv/syndrome3x3/default",
        [0xb5ece3d3da55a2ae, 0xb3c350d81ecb982d],
    ),
    (
        "sv/syndrome3x3/default/readout",
        [0xcf1611cb108b97df, 0x0ebd9f1ad12f6486],
    ),
    (
        "sv/syndrome3x3/plain",
        [0xb5ece3d3da55a2ae, 0xb3c350d81ecb982d],
    ),
    (
        "sv/syndrome3x3/plain/readout",
        [0xcf1611cb108b97df, 0x0ebd9f1ad12f6486],
    ),
    (
        "dm/syndrome3x3/default",
        [0x7b10943827242875, 0x1307a16f9867197e],
    ),
    (
        "dm/syndrome3x3/default/noisy",
        [0xca10607bf0dcbbdf, 0x691a7c0b6bfb9c73],
    ),
    (
        "dm/syndrome3x3/plain",
        [0x7b10943827242875, 0x1307a16f9867197e],
    ),
    (
        "dm/syndrome3x3/plain/noisy",
        [0xca10607bf0dcbbdf, 0x691a7c0b6bfb9c73],
    ),
    ("stab/syndrome4x3", [0xeca3978f9b996915, 0x398eb4013bb8937d]),
    (
        "stab/syndrome4x3/readout",
        [0x4dad6724b74e7ede, 0x9c4e5c4e15457f3b],
    ),
    (
        "stab/clifford_mid6",
        [0x5c6ba3fe1b1926ad, 0xcfe6f1c4eb7242bf],
    ),
    (
        "stab/clifford_mid6/readout",
        [0x5ccb57b14d6cb58e, 0x1e7f18adf905b155],
    ),
];

#[test]
fn bits_per_seed_match_v0_3_0() {
    let mut actual = Vec::new();
    for (name, backend, c) in cases() {
        actual.push((name, [digest(&*backend, &c, 1), digest(&*backend, &c, 2)]));
    }
    let listing: String = actual
        .iter()
        .map(|(n, d)| format!("    (\"{n}\", [{:#018x}, {:#018x}]),\n", d[0], d[1]))
        .collect();
    assert_eq!(actual.len(), PINNED.len(), "pinned digests:\n{listing}");
    for ((name, d), (pinned_name, pinned)) in actual.iter().zip(PINNED) {
        assert_eq!(name, pinned_name, "pinned digests:\n{listing}");
        assert_eq!(d, pinned, "{name} changed; digests now:\n{listing}");
    }
}

/// One `run_shot` per shot: the per-shot path.
fn per_shot(backend: &dyn Backend, c: &Circuit, shots: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut rng = SeededRng::new(seed);
    (0..shots)
        .map(|_| backend.run_shot(c, &mut rng).unwrap())
        .collect()
}

fn run_shots(backend: &dyn Backend, c: &Circuit, shots: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut out = Vec::new();
    backend
        .run_shots(c, shots, &mut SeededRng::new(seed), &mut |b| {
            out.push(b.to_vec())
        })
        .unwrap();
    out
}

/// `c` with a delay before every op on each of its qubits.
fn with_delays(c: &Circuit) -> Circuit {
    let mut out = Circuit::new(c.num_qubits(), c.num_clbits());
    for (i, op) in c.ops().iter().enumerate() {
        for q in op.qubits() {
            out.delay(0.5 + (i % 4) as f64, TimeUnit::Us, q).unwrap();
        }
        out.push(op.clone()).unwrap();
    }
    out
}

/// A delay is the identity on the shared path, and idle noise (errors on `delay`,
/// relaxation over its duration) gives the same bits per seed as the per-shot path.
#[test]
fn delays_with_mid_circuit_measurement_match_the_per_shot_path() {
    let idle_pauli = || {
        NoiseModel::new()
            .with_gate_error(PauliChannel::bit_flip(0.05).unwrap(), &["delay"], None)
            .unwrap()
    };
    let idle = idle_pauli()
        .with_delay_relaxation(20e-6, 30e-6, 0.0, None)
        .unwrap();
    for (name, c) in [
        ("teleport5", teleport(5)),
        ("meas_reset4x6", meas_reset(4, 6)),
        ("syndrome3x3", syndrome(3, 3)),
    ] {
        let delayed = with_delays(&c);
        for options in [SimOptions::default(), SimOptions::PLAIN] {
            let sv = StateVectorBackend::default().with_options(options);
            // Without errors a delay changes nothing, bit for bit.
            assert_eq!(
                run_shots(&sv, &delayed, SHOTS, 3),
                run_shots(&sv, &c, SHOTS, 3),
                "sv/{name}"
            );
            let dm = DensityMatrixBackend::default().with_options(options);
            assert_eq!(
                run_shots(&dm, &delayed, SHOTS, 3),
                run_shots(&dm, &c, SHOTS, 3),
                "dm/{name}"
            );
            for model in [readout(), idle.clone()] {
                let noisy = sv.clone().with_noise(model);
                assert_eq!(
                    run_shots(&noisy, &delayed, SHOTS, 3),
                    per_shot(&noisy, &delayed, SHOTS, 3),
                    "sv/{name} with noise"
                );
            }
        }
    }
    for (name, c) in [
        ("syndrome4x3", syndrome(4, 3)),
        ("clifford_mid6", clifford_mid(6)),
    ] {
        let delayed = with_delays(&c);
        let st = StabilizerBackend::default();
        assert_eq!(
            run_shots(&st, &delayed, SHOTS, 3),
            run_shots(&st, &c, SHOTS, 3),
            "stab/{name}"
        );
        for model in [readout(), idle_pauli()] {
            let noisy = st.clone().with_noise(model);
            assert_eq!(
                run_shots(&noisy, &delayed, SHOTS, 3),
                per_shot(&noisy, &delayed, SHOTS, 3),
                "stab/{name} with noise"
            );
        }
    }
}
