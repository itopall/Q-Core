//! Session peeks on every backend: each peek agrees with a state-vector session on
//! circuits both can run, peeks never change later outcomes per seed, unsupported
//! combinations return the documented errors, and peeks do not depend on threads or
//! SIMD.

use num_complex::Complex64;
use qcore_ir::{Circuit, IrError, Observable, Op};
use qcore_rt::Session;
use qcore_sim::{
    Backend, KrausChannel, MpsOptions, NoiseModel, PauliChannel, RandomSource, ReadoutError,
    SeededRng, SimError, SimOptions, StabilizerBackend,
};
use std::f64::consts::{FRAC_PI_2, PI};

const TOL: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
enum Method {
    StateVector,
    Mps,
    DensityMatrix,
    Stabilizer,
}

const ALL: [Method; 4] = [
    Method::StateVector,
    Method::Mps,
    Method::DensityMatrix,
    Method::Stabilizer,
];

fn session(method: Method, n: usize, seed: u64, noise: Option<NoiseModel>) -> Session {
    let exact = MpsOptions {
        truncation_threshold: 0.0,
        ..MpsOptions::default()
    };
    match (method, noise) {
        (Method::StateVector, None) => Session::new(n, seed),
        (Method::StateVector, Some(noise)) => {
            Session::with_noise(n, seed, SimOptions::default(), noise)
        }
        (Method::Mps, noise) => Session::with_mps(n, seed, exact, noise),
        (Method::DensityMatrix, noise) => {
            Session::with_density_matrix(n, seed, SimOptions::default(), noise)
        }
        (Method::Stabilizer, noise) => Session::with_stabilizer(n, seed, noise),
    }
    .unwrap()
}

fn pick(rng: &mut SeededRng, k: usize) -> usize {
    // `next_f64` is in [0, 1), so the product is below `k`.
    (rng.next_f64() * k as f64) as usize
}

/// A random circuit on `n ≥ 2` qubits; Clifford only when `clifford`.
fn random_circuit(n: usize, len: usize, clifford: bool, rng: &mut SeededRng) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..len {
        let q = pick(rng, n);
        let other = (q + 1 + pick(rng, n - 1)) % n;
        let angle = if clifford {
            (pick(rng, 8) as f64 - 4.0) * FRAC_PI_2
        } else {
            rng.next_f64() * 2.0 * PI - PI
        };
        match pick(rng, 12) {
            0 => c.h(q),
            1 => c.s(q),
            2 => c.x(q),
            3 => c.y(q),
            4 => c.z(q),
            5 => c.rz(angle, q),
            6 => c.rx(angle, q),
            7 => c.ry(angle, q),
            8 => c.cx(q, other),
            9 => c.cz(q, other),
            10 => c.swap(q, other),
            _ => c.cp(if clifford { PI } else { angle }, q, other),
        }
        .unwrap();
    }
    c
}

/// A random Hermitian observable with `terms` Pauli terms.
fn random_observable(n: usize, terms: usize, rng: &mut SeededRng) -> Vec<(String, f64)> {
    (0..terms)
        .map(|_| {
            let label = (0..n).map(|_| ['I', 'X', 'Y', 'Z'][pick(rng, 4)]).collect();
            (label, rng.next_f64() * 2.0 - 1.0)
        })
        .collect()
}

fn refs(terms: &[(String, f64)]) -> Vec<(&str, f64)> {
    terms.iter().map(|(l, c)| (l.as_str(), *c)).collect()
}

fn assert_close(a: &[Complex64], b: &[Complex64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).norm() <= TOL, "{what}[{i}]: {x} vs {y}");
    }
}

fn assert_close_real(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= TOL, "{what}[{i}]: {x} vs {y}");
    }
}

/// `psi` times the phase that makes its nonzero amplitude with the smallest index real
/// and positive (the stabilizer's convention).
fn fix_phase(psi: &[Complex64]) -> Vec<Complex64> {
    let first = psi
        .iter()
        .find(|a| a.norm() > 1e-9)
        .expect("a state has a nonzero amplitude");
    let phase = first.conj() / first.norm();
    psi.iter().map(|a| a * phase).collect()
}

/// Every peek of `method` against a state-vector session after the same circuit.
fn assert_peeks_match(method: Method, c: &Circuit, rng: &mut SeededRng) {
    let n = c.num_qubits();
    let mut reference = session(Method::StateVector, n, 1, None);
    let mut s = session(method, n, 1, None);
    reference.apply(c).unwrap();
    s.apply(c).unwrap();
    let what = format!("{method:?}");

    let probs = reference.probabilities().unwrap();
    assert_close_real(&s.probabilities().unwrap(), &probs, &what);
    for q in 0..n {
        let p = reference.probability(q).unwrap();
        assert!(
            (s.probability(q).unwrap() - p).abs() <= TOL,
            "{what} P({q})"
        );
    }

    let psi = reference.amplitudes().unwrap().to_vec();
    match method {
        Method::DensityMatrix => assert_eq!(s.amplitudes(), Err(SimError::MixedState)),
        Method::Stabilizer => assert_close(s.amplitudes().unwrap(), &fix_phase(&psi), &what),
        _ => assert_close(s.amplitudes().unwrap(), &psi, &what),
    }
    let rho = reference.density_matrix().unwrap().to_vec();
    assert_close(s.density_matrix().unwrap(), &rho, &what);

    for terms in 1..4 {
        let obs = random_observable(n, terms, rng);
        let expected = reference.expectation_labels(&refs(&obs)).unwrap();
        let observable = Observable::from_labels(&refs(&obs)).unwrap();
        assert_eq!(reference.expectation(&observable).unwrap(), expected);
        let got = s.expectation_labels(&refs(&obs)).unwrap();
        assert!((got - expected).abs() <= TOL, "{what} ⟨{obs:?}⟩");
        assert_eq!(s.expectation(&observable).unwrap(), got, "{what}");
    }
}

#[test]
fn every_peek_matches_the_state_vector_on_clifford_circuits() {
    let mut rng = SeededRng::new(11);
    for n in 2..=6 {
        for _ in 0..12 {
            let c = random_circuit(n, 6 * n, true, &mut rng);
            for method in ALL {
                assert_peeks_match(method, &c, &mut rng);
            }
        }
    }
}

#[test]
fn every_peek_matches_the_state_vector_on_general_circuits() {
    let mut rng = SeededRng::new(12);
    for n in 2..=6 {
        for _ in 0..6 {
            let c = random_circuit(n, 6 * n, false, &mut rng);
            for method in [Method::Mps, Method::DensityMatrix] {
                assert_peeks_match(method, &c, &mut rng);
            }
        }
    }
}

#[test]
fn stabilizer_amplitudes_take_the_documented_global_phase() {
    // S·H|0⟩ = (|0⟩ + i|1⟩)/√2 already has a real first amplitude; Y|0⟩ = i|1⟩ does not.
    let mut c = Circuit::new(1, 0);
    c.y(0).unwrap();
    let mut s = session(Method::Stabilizer, 1, 0, None);
    s.apply(&c).unwrap();
    assert_eq!(
        s.amplitudes().unwrap(),
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)]
    );
    let mut c = Circuit::new(2, 0);
    c.h(1).unwrap();
    c.s(1).unwrap();
    c.x(1).unwrap();
    let mut s = session(Method::Stabilizer, 2, 0, None);
    s.apply(&c).unwrap();
    // X·S·H|0⟩ = (i|0⟩ + |1⟩)/√2 on qubit 1 → (|0⟩ − i|1⟩)/√2 after fixing the phase.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let expected = [
        Complex64::new(h, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, -h),
        Complex64::new(0.0, 0.0),
    ];
    assert_close(s.amplitudes().unwrap(), &expected, "phase");
}

/// A game on `n` qubits: gates, peeks (when `peek`), measurements and resets; returns
/// every measured bit.
fn play(method: Method, seed: u64, noise: Option<NoiseModel>, peek: bool) -> Vec<bool> {
    let n = 4;
    let mut s = session(method, n, seed, noise);
    let mut rng = SeededRng::new(5);
    let mut bits = Vec::new();
    for round in 0..6 {
        s.apply(&random_circuit(n, 10, true, &mut rng)).unwrap();
        if peek {
            s.probabilities().unwrap();
            s.probability(round % n).unwrap();
            s.expectation_labels(&[("XZIY", 0.5), ("ZZZZ", -1.0)])
                .unwrap();
            if !matches!(method, Method::DensityMatrix) {
                s.amplitudes().unwrap();
            }
            s.density_matrix().unwrap();
            s.truncation().unwrap();
        }
        bits.push(s.measure(round % n).unwrap());
        s.reset((round + 1) % n).unwrap();
        let mut m = Circuit::new(n, 2);
        m.h(0).unwrap();
        m.measure(0, 0).unwrap();
        m.measure(2, 1).unwrap();
        bits.extend(s.apply(&m).unwrap());
    }
    bits.extend(s.sample(20).unwrap().iter().map(|&i| i % 2 == 1));
    bits
}

fn pauli_noise() -> NoiseModel {
    NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.1).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.1).unwrap())
        .unwrap()
        .with_readout_error(ReadoutError::new(0.05, 0.1).unwrap())
}

#[test]
fn peeks_do_not_change_later_outcomes_per_seed() {
    for method in ALL {
        for noise in [None, Some(pauli_noise())] {
            for seed in 0..8 {
                assert_eq!(
                    play(method, seed, noise.clone(), true),
                    play(method, seed, noise.clone(), false),
                    "{method:?}, seed {seed}, noise {}",
                    noise.is_some()
                );
            }
        }
    }
}

#[test]
fn noisy_stabilizer_sessions_draw_like_one_backend_shot() {
    let noise = pauli_noise();
    let backend = StabilizerBackend::default().with_noise(noise.clone());
    let mut rng = SeededRng::new(3);
    for seed in 0..40 {
        let gates = random_circuit(5, 20, true, &mut rng);
        let mut c = Circuit::new(5, 5);
        for op in gates.ops() {
            c.push(op.clone()).unwrap();
        }
        c.measure(2, 0).unwrap();
        c.reset(2).unwrap();
        c.h(2).unwrap();
        for q in 0..5 {
            c.measure(q, q).unwrap();
        }
        let shot = backend.run_shot(&c, &mut SeededRng::new(seed)).unwrap();
        let mut s = session(Method::Stabilizer, 5, seed, Some(noise.clone()));
        assert_eq!(s.apply(&c).unwrap(), shot, "seed {seed}");
    }
}

#[test]
fn stabilizer_samples_follow_the_probabilities() {
    let mut rng = SeededRng::new(9);
    let c = random_circuit(5, 30, true, &mut rng);
    let mut s = session(Method::Stabilizer, 5, 4, None);
    s.apply(&c).unwrap();
    let probs = s.probabilities().unwrap();
    let shots = 20_000;
    let mut counts = vec![0usize; 32];
    for i in s.sample(shots).unwrap() {
        counts[i] += 1;
    }
    for (i, (&k, &p)) in counts.iter().zip(&probs).enumerate() {
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
        let diff = (k as f64 - shots as f64 * p).abs();
        assert!(diff <= 5.0 * sigma + 1e-9, "index {i}: {k} vs p = {p}");
    }
}

#[test]
fn stabilizer_sessions_hold_thousands_of_qubits() {
    let n = 2000;
    let mut s = session(Method::Stabilizer, n, 21, None);
    let mut ghz = Circuit::new(n, 0);
    ghz.h(0).unwrap();
    for q in 1..n {
        ghz.cx(q - 1, q).unwrap();
    }
    s.apply(&ghz).unwrap();
    assert_eq!(s.probability(n - 1).unwrap(), 0.5);
    let zz: String = (0..n)
        .map(|q| if q == 0 || q == n - 1 { 'Z' } else { 'I' })
        .collect();
    let xs = "X".repeat(n);
    let z0: String = (0..n).map(|q| if q == n - 1 { 'Z' } else { 'I' }).collect();
    assert_eq!(
        s.expectation_labels(&[(&zz, 2.0), (&xs, 0.5), (&z0, 3.0)])
            .unwrap(),
        2.5
    );
    let first = s.measure(0).unwrap();
    for q in [1, n / 2, n - 1] {
        assert_eq!(s.probability(q).unwrap(), f64::from(u8::from(first)));
        assert_eq!(s.measure(q).unwrap(), first);
    }
}

#[test]
fn unsupported_combinations_return_the_documented_errors() {
    // Non-Clifford ops are refused at `apply` and leave the session as it was.
    let mut s = session(Method::Stabilizer, 2, 5, None);
    let mut bell = Circuit::new(2, 0);
    bell.h(0).unwrap();
    bell.cx(0, 1).unwrap();
    s.apply(&bell).unwrap();
    let mut t = Circuit::new(2, 1);
    t.h(1).unwrap();
    t.push(Op::Gate {
        gate: qcore_ir::Gate::T,
        target: 0,
    })
    .unwrap();
    t.measure(0, 0).unwrap();
    assert_eq!(s.apply(&t), Err(SimError::NotClifford { index: 1 }));
    // A unitary circuit would be queued: it is refused before that, so later peeks work.
    let mut unitary = Circuit::new(2, 0);
    unitary.x(1).unwrap();
    unitary.rz(0.3, 0).unwrap();
    assert_eq!(s.apply(&unitary), Err(SimError::NotClifford { index: 1 }));
    let mut fresh = session(Method::Stabilizer, 2, 5, None);
    fresh.apply(&bell).unwrap();
    assert_eq!(s.amplitudes().unwrap(), fresh.amplitudes().unwrap());
    assert_eq!(s.measure(0).unwrap(), fresh.measure(0).unwrap());

    // Kraus noise and size limits.
    let kraus =
        NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap());
    assert_eq!(
        Session::with_stabilizer(2, 0, Some(kraus)).unwrap_err(),
        SimError::UnsupportedNoise
    );
    assert_eq!(
        Session::with_stabilizer(10_001, 0, None).unwrap_err(),
        SimError::TooManyQubits {
            requested: 10_001,
            max: 10_000
        }
    );
    let too_many = |requested, max| SimError::TooManyQubits { requested, max };
    let mut big = session(Method::Stabilizer, 31, 0, None);
    assert_eq!(big.probabilities().unwrap_err(), too_many(31, 30));
    assert_eq!(big.amplitudes().unwrap_err(), too_many(31, 30));
    let mut mid = session(Method::Stabilizer, 15, 0, None);
    assert_eq!(mid.density_matrix().unwrap_err(), too_many(15, 14));
    let mut wide = session(Method::Stabilizer, 65, 0, None);
    assert_eq!(wide.sample(1).unwrap_err(), too_many(65, 64));

    // Observables given as labels: the errors of `Observable::from_labels`, for long
    // labels on stabilizer and MPS sessions too.
    let invalid = |e| Err(SimError::InvalidObservable(e));
    for (method, n) in [
        (Method::Stabilizer, 3),
        (Method::Stabilizer, 100),
        (Method::Mps, 3),
        (Method::Mps, 100),
    ] {
        let mut s = session(method, n, 0, None);
        let good = "Z".repeat(n);
        let bad = format!("Q{}", "I".repeat(n - 1));
        assert_eq!(
            s.expectation_labels(&[(&good, 1.0), (&bad, 1.0)]),
            invalid(IrError::InvalidPauliLabel { label: bad.clone() })
        );
        assert_eq!(s.expectation_labels(&[]), invalid(IrError::EmptyObservable));
        assert_eq!(
            s.expectation_labels(&[(&good, f64::NAN)]),
            invalid(IrError::NonFiniteCoefficient)
        );
        let short = "Z".repeat(n - 1);
        assert_eq!(
            s.expectation_labels(&[(&good, 1.0), (&short, 1.0)]),
            invalid(IrError::PauliSizeMismatch {
                expected: n,
                got: n - 1
            })
        );
        assert_eq!(
            s.expectation_labels(&[(&short, 1.0)]),
            Err(SimError::ObservableSizeMismatch {
                state: n,
                observable: n - 1
            })
        );
    }
}

#[test]
fn peeks_do_not_depend_on_threads_or_simd() {
    let serial = SimOptions {
        parallel_min_qubits: usize::MAX,
        simd: false,
        ..SimOptions::default()
    };
    let threaded = SimOptions {
        parallel_min_qubits: 1,
        block_qubits: 3,
        remap_min_qubits: 1,
        ..SimOptions::default()
    };
    let mut rng = SeededRng::new(8);
    let c = random_circuit(7, 60, false, &mut rng);
    let obs = random_observable(7, 4, &mut rng);
    let peeks = |mut s: Session| {
        s.apply(&c).unwrap();
        let amps = s.amplitudes().map(<[_]>::to_vec).ok();
        (
            s.probabilities().unwrap(),
            amps,
            s.density_matrix().unwrap().to_vec(),
            s.probability(3).unwrap().to_bits(),
            s.expectation_labels(&refs(&obs)).unwrap().to_bits(),
            s.sample(50).unwrap(),
        )
    };
    let sv = |o| Session::with_options(7, 2, o).unwrap();
    let dm = |o| Session::with_density_matrix(7, 2, o, None).unwrap();
    assert_eq!(peeks(sv(serial)), peeks(sv(threaded)));
    assert_eq!(peeks(dm(serial)), peeks(dm(threaded)));
}

/// A label in Qiskit order (qubit 0 rightmost) with `letters[k]` on `qubits[k]`.
fn label_on(n: usize, letters: &str, qubits: &[usize]) -> String {
    let mut chars = vec!['I'; n];
    for (ch, &q) in letters.chars().zip(qubits) {
        chars[n - 1 - q] = ch;
    }
    chars.into_iter().collect()
}

#[test]
fn mps_sessions_take_observables_wider_than_64_qubits() {
    let mut rng = SeededRng::new(31);
    for n in [65, 120] {
        // Clifford circuits with gates at distance up to 4 (small bonds): every term
        // agrees with a stabilizer session, which is exact (+1, −1 or 0).
        let mut c = Circuit::new(n, 0);
        for _ in 0..3 * n {
            let q = pick(&mut rng, n);
            let other = (q + 1 + pick(&mut rng, 4)).min(n - 1);
            match pick(&mut rng, 6) {
                0 => c.h(q),
                1 => c.s(q),
                2 => c.x(q),
                3 if other != q => c.cx(q, other),
                4 if other != q => c.cz(q, other),
                5 if other != q => c.swap(other, q),
                _ => c.h(q),
            }
            .unwrap();
        }
        let mut mps = session(Method::Mps, n, 0, None);
        let mut tab = session(Method::Stabilizer, n, 0, None);
        mps.apply(&c).unwrap();
        tab.apply(&c).unwrap();
        let terms: Vec<(String, f64)> = (0..150)
            .map(|_| {
                let mut label = vec!['I'; n];
                let start = pick(&mut rng, n - 6);
                for ch in label.iter_mut().skip(start).take(6) {
                    *ch = ['I', 'X', 'Y', 'Z'][pick(&mut rng, 4)];
                }
                (label.into_iter().collect(), rng.next_f64() * 2.0 - 1.0)
            })
            .collect();
        let mut nonzero = 0;
        for (label, coeff) in &terms {
            let want = tab.expectation_labels(&[(label, *coeff)]).unwrap();
            let got = mps.expectation_labels(&[(label, *coeff)]).unwrap();
            assert!(
                (got - want).abs() < TOL,
                "n = {n}, {label}: {got} vs {want}"
            );
            nonzero += usize::from(want != 0.0);
        }
        assert!(nonzero > 0, "n = {n}: some labels must be stabilizers");
        let want = tab.expectation_labels(&refs(&terms)).unwrap();
        let got = mps.expectation_labels(&refs(&terms)).unwrap();
        assert!((got - want).abs() < TOL, "n = {n}: {got} vs {want}");

        // GHZ: ⟨Z₀Z_{n−1}⟩ = ⟨X…X⟩ = 1, ⟨Y₀Y₁X…X⟩ = −1, ⟨Z₀⟩ = 0.
        let mut ghz = Circuit::new(n, 0);
        ghz.h(0).unwrap();
        for q in 1..n {
            ghz.cx(q - 1, q).unwrap();
        }
        let mut s = session(Method::Mps, n, 0, None);
        s.apply(&ghz).unwrap();
        let zz = label_on(n, "ZZ", &[0, n - 1]);
        let xs = "X".repeat(n);
        let yy = format!("{}YY", "X".repeat(n - 2));
        let z0 = label_on(n, "Z", &[0]);
        for (label, want) in [(&zz, 1.0), (&xs, 1.0), (&yy, -1.0), (&z0, 0.0)] {
            let got = s.expectation_labels(&[(label, 1.0)]).unwrap();
            assert!((got - want).abs() < TOL, "n = {n}, GHZ {label}: {got}");
        }
        let got = s
            .expectation_labels(&[(&zz, 2.0), (&xs, 0.5), (&yy, 1.5), (&z0, 3.0)])
            .unwrap();
        assert!((got - 1.0).abs() < TOL, "n = {n}, GHZ sum: {got}");

        // Product of Ry(θ_q)|0⟩ (not Clifford): ⟨X_q⟩ = sin θ_q, ⟨Z_q⟩ = cos θ_q, and
        // a product observable gives the product of its factors. Sparse terms reach the
        // same contraction as their dense labels.
        let theta = |q: usize| 0.1 + 0.37 * q as f64;
        let mut product = Circuit::new(n, 0);
        for q in 0..n {
            product.ry(theta(q), q).unwrap();
        }
        let mut s = session(Method::Mps, n, 0, None);
        s.apply(&product).unwrap();
        let qubits = [0, 33, n - 2, n - 1];
        let want = theta(0).sin() * theta(33).cos() * theta(n - 2).cos() * theta(n - 1).sin();
        let dense = label_on(n, "XZZX", &qubits);
        let got = s.expectation_labels(&[(&dense, 1.0)]).unwrap();
        assert!(
            (got - want).abs() < TOL,
            "n = {n}, product: {got} vs {want}"
        );
        assert_eq!(
            s.expectation_sparse(&[("XZZX", &qubits, 1.0)]).unwrap(),
            got
        );
        let y = label_on(n, "Y", &[n / 2]);
        assert!(s.expectation_labels(&[(&y, 1.0)]).unwrap().abs() < TOL);
    }
}

/// Up to 64 qubits an MPS session still builds an `Observable`; the label contraction
/// used beyond that gives bitwise the same values on the same state (the same
/// per-term contraction and summation order), so the switch at 65 qubits has no
/// rounding seam.
#[test]
fn mps_label_contraction_matches_the_observable_path_bitwise() {
    let mut rng = SeededRng::new(32);
    for n in [6, 12] {
        let c = random_circuit(n, 6 * n, false, &mut rng);
        let terms = random_observable(n, 8, &mut rng);
        let observable = Observable::from_labels(&refs(&terms)).unwrap();
        let exact = MpsOptions {
            truncation_threshold: 0.0,
            ..MpsOptions::default()
        };
        let mut state = qcore_sim::MpsState::zero_with(n, exact).unwrap();
        state.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        let by_labels = terms.iter().fold(0.0, |acc, (label, coeff)| {
            acc + coeff * state.expectation_label(label).unwrap()
        });
        assert_eq!(
            by_labels,
            state.expectation(&observable).unwrap(),
            "n = {n}"
        );
    }
}

/// `is_mixed` is true for a density-matrix session only, also with noise on another engine,
/// and a fork keeps it.
#[test]
fn is_mixed_names_the_density_matrix_engine() {
    for method in ALL {
        let s = session(method, 2, 1, None);
        let want = matches!(method, Method::DensityMatrix);
        assert_eq!(s.is_mixed(), want, "{method:?}");
        assert_eq!(s.fork(2).is_mixed(), want, "{method:?} fork");
    }
    let noisy = Session::with_noise(
        2,
        1,
        SimOptions::default(),
        NoiseModel::new()
            .with_gate_error(PauliChannel::depolarizing(1, 0.1).unwrap(), &["h"], None)
            .unwrap(),
    )
    .unwrap();
    assert!(!noisy.is_mixed());
}
