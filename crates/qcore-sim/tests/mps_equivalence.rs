//! The MPS backend against the state vector and the stabilizer backend: exact
//! amplitudes and expectation values without truncation, sampling, truncation reports,
//! noise, determinism and errors.

use num_complex::Complex64;
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use qcore_sim::{
    Backend, KrausChannel, MpsBackend, MpsOptions, MpsState, NoiseModel, PauliChannel,
    RandomSource, SeededRng, SimError, StabilizerState, StateVector, StateVectorBackend,
};
use std::f64::consts::PI;

fn exact() -> MpsOptions {
    MpsOptions {
        truncation_threshold: 0.0,
        ..MpsOptions::default()
    }
}

fn run_mps(c: &Circuit, options: MpsOptions) -> MpsState {
    let mut st = MpsState::zero_with(c.num_qubits(), options).unwrap();
    st.run_circuit(c, &mut SeededRng::new(0)).unwrap();
    st
}

/// A random unitary circuit on `n` qubits with every op form, including distant
/// two-qubit gates and multi-controlled phases on three or more qubits.
fn random_circuit(n: usize, len: usize, rng: &mut SeededRng) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let pick = |k: usize, rng: &mut SeededRng| (rng.next_f64() * k as f64) as usize;
    for _ in 0..len {
        let q = pick(n, rng);
        let other = (q + 1 + pick(n.max(2) - 1, rng)) % n;
        let theta = (rng.next_f64() - 0.5) * 4.0 * PI;
        let kind = match n {
            1 => pick(13, rng),
            2 => pick(18, rng),
            _ => pick(20, rng),
        };
        let gate = |g: Gate| Op::Gate { gate: g, target: q };
        match kind {
            0 => c.h(q),
            1 => c.x(q),
            2 => c.y(q),
            3 => c.z(q),
            4 => c.s(q),
            5 => c.push(gate(Gate::Sdg)),
            6 => c.t(q),
            7 => c.push(gate(Gate::Tdg)),
            8 => c.rx(theta, q),
            9 => c.ry(theta, q),
            10 => c.rz(theta, q),
            11 => c.p(theta, q),
            12 => c.push(gate(Gate::I)),
            13 => c.cx(q, other),
            14 => c.cx(other, q),
            15 => c.cz(q, other),
            16 => c.swap(q, other),
            17 => c.cp(theta, q, other),
            _ => {
                let mut qs: Vec<usize> = (0..n).collect();
                // A random subset of three or more qubits, in random order.
                for i in (1..n).rev() {
                    qs.swap(i, pick(i + 1, rng));
                }
                qs.truncate(3 + pick(n - 2, rng));
                c.mcp(theta, &qs)
            }
        }
        .unwrap();
    }
    c
}

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

#[test]
fn amplitudes_match_the_state_vector_without_truncation() {
    let mut rng = SeededRng::new(7);
    let mut worst: f64 = 0.0;
    for trial in 0..120 {
        let n = 1 + trial % 9;
        let c = random_circuit(n, 10 + 6 * n, &mut rng);
        let want = StateVector::from_circuit(&c).unwrap();
        // Fused (the default) and gate by gate.
        for fuse in [true, false] {
            let st = run_mps(&c, MpsOptions { fuse, ..exact() });
            let d = max_diff(&st.amplitudes().unwrap(), want.amplitudes());
            worst = worst.max(d);
            assert!(d < 1e-12, "trial {trial} (n = {n}, fuse {fuse}): {d:e}");
            assert_eq!(st.report().truncations, 0);
        }
    }
    assert!(
        worst > 0.0,
        "rounding differences are expected, so the check is live"
    );
}

/// Gates that fusion merges: runs on one pair in both qubit orders with one-qubit
/// gates in between, blocks on disjoint and overlapping pairs, distant diagonal
/// blocks (`rzz`, `cp`, `cz`), multi-controlled phases and mid-circuit measurement.
fn fusion_circuit(n: usize, rng: &mut SeededRng) -> Circuit {
    let mut c = Circuit::new(n, n);
    let mut angle = || (rng.next_f64() - 0.5) * 4.0 * PI;
    for q in 0..n {
        c.ry(angle(), q).unwrap().rz(angle(), q).unwrap();
    }
    for layer in 0..4 {
        for q in (layer % 2..n - 1).step_by(2) {
            c.cx(q, q + 1).unwrap().rx(angle(), q).unwrap();
            c.cx(q + 1, q).unwrap().rz(angle(), q + 1).unwrap();
            c.rzz(angle(), q, q + 1).unwrap();
        }
        c.rzz(angle(), 0, n - 1).unwrap();
        c.cp(angle(), n - 1, 1).unwrap().h(1).unwrap();
        c.cz(0, n - 2).unwrap().cx(2, n - 1).unwrap();
        if layer == 1 {
            c.mcp(angle(), &[0, 2, n - 1]).unwrap();
        }
    }
    c
}

#[test]
fn fused_runs_match_the_state_vector_and_unfused_runs() {
    let mut rng = SeededRng::new(17);
    for n in 4..10 {
        let c = fusion_circuit(n, &mut rng);
        let want = StateVector::from_circuit(&c).unwrap();
        let fused = run_mps(&c, exact());
        let plain = run_mps(
            &c,
            MpsOptions {
                fuse: false,
                ..exact()
            },
        );
        let (a, b) = (fused.amplitudes().unwrap(), plain.amplitudes().unwrap());
        assert!(max_diff(&a, want.amplitudes()) < 1e-12, "n = {n}");
        assert!(max_diff(&a, &b) < 1e-12, "n = {n}");
        if n > 6 {
            continue;
        }
        // A measurement in the middle: the gates before it must be flushed first.
        let mut m = c.clone();
        m.measure(1, 1).unwrap();
        m.rzz(0.3, 0, 1)
            .unwrap()
            .cx(1, 2)
            .unwrap()
            .measure(2, 2)
            .unwrap();
        let backend = |fuse| MpsBackend::default().with_options(MpsOptions { fuse, ..exact() });
        let hist = |fuse| {
            let mut rng = SeededRng::new(5);
            let mut hist = [0usize; 4];
            backend(fuse)
                .run_shots(&m, 100, &mut rng, &mut |bits| {
                    hist[usize::from(bits[1]) + 2 * usize::from(bits[2])] += 1
                })
                .unwrap();
            hist
        };
        // Same seed and the same draws: the outcome probabilities agree to rounding, so
        // the counts agree unless a draw lands within ~1e-12 of a boundary.
        assert_eq!(hist(true), hist(false), "n = {n}");
    }
}

#[test]
fn default_threshold_keeps_amplitudes_within_1e_12() {
    let mut rng = SeededRng::new(8);
    for trial in 0..30 {
        let n = 4 + trial % 7;
        let c = random_circuit(n, 8 * n, &mut rng);
        let want = StateVector::from_circuit(&c).unwrap();
        let st = run_mps(&c, MpsOptions::default());
        let d = max_diff(&st.amplitudes().unwrap(), want.amplitudes());
        assert!(d < 1e-12, "trial {trial}: {d:e}");
        assert!(st.report().discarded_weight < 1e-14);
    }
}

#[test]
fn expectation_values_match_the_state_vector() {
    let mut rng = SeededRng::new(9);
    for trial in 0..40 {
        let n = 2 + trial % 7;
        let c = random_circuit(n, 6 * n, &mut rng);
        let sv = StateVector::from_circuit(&c).unwrap();
        let st = run_mps(&c, exact());
        let label = |rng: &mut SeededRng| -> String {
            (0..n)
                .map(|_| ['I', 'X', 'Y', 'Z'][(rng.next_f64() * 4.0) as usize])
                .collect()
        };
        let (l1, l2) = (label(&mut rng), label(&mut rng));
        let obs = Observable::from_labels(&[(&l1, 0.7), (&l2, -1.3)]).unwrap();
        let want = sv.expectation(&obs).unwrap();
        let got = st.expectation(&obs).unwrap();
        assert!((got - want).abs() < 1e-12, "trial {trial}: {got} vs {want}");
        let one = sv
            .expectation(&Observable::from_labels(&[(&l1, 1.0)]).unwrap())
            .unwrap();
        assert!((st.expectation_label(&l1).unwrap() - one).abs() < 1e-12);
    }
}

#[test]
fn expectation_labels_reach_beyond_64_qubits() {
    let n = 100;
    let mut c = Circuit::new(n, 0);
    c.h(0).unwrap();
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
    }
    let st = run_mps(&c, MpsOptions::default());
    assert_eq!(st.bond_dimensions(), vec![2; n - 1]);
    let z0z99: String = (0..n)
        .map(|q| if q == 0 || q == n - 1 { 'Z' } else { 'I' })
        .collect();
    let all_x = "X".repeat(n);
    let one_z = format!("{}Z", "I".repeat(n - 1));
    assert!((st.expectation_label(&z0z99).unwrap() - 1.0).abs() < 1e-12);
    assert!((st.expectation_label(&all_x).unwrap() - 1.0).abs() < 1e-12);
    assert!(st.expectation_label(&one_z).unwrap().abs() < 1e-12);
    assert_eq!(st.expectation_label("XZ"), None);
    assert_eq!(st.expectation_label(&"Q".repeat(n)), None);
}

/// Clifford circuits on 120 qubits with gates at distance up to 4: every Pauli
/// expectation agrees with the stabilizer tableau (+1, −1 or 0).
#[test]
fn clifford_circuits_on_120_qubits_agree_with_the_stabilizer_backend() {
    let n = 120;
    let mut rng = SeededRng::new(10);
    let pick = |k: usize, rng: &mut SeededRng| (rng.next_f64() * k as f64) as usize;
    let mut nonzero = 0;
    for trial in 0..3 {
        let mut c = Circuit::new(n, 0);
        for _ in 0..300 {
            let q = pick(n, &mut rng);
            let other = (q + 1 + pick(4, &mut rng)).min(n - 1);
            match pick(6, &mut rng) {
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
        let st = run_mps(&c, MpsOptions::default());
        let mut tab = StabilizerState::zero(n);
        tab.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        for _ in 0..200 {
            let mut label = vec!['I'; n];
            let start = pick(n - 6, &mut rng);
            for ch in label.iter_mut().skip(start).take(6) {
                *ch = ['I', 'X', 'Y', 'Z'][pick(4, &mut rng)];
            }
            let label: String = label.into_iter().collect();
            let want = f64::from(tab.expectation(&label).unwrap());
            let got = st.expectation_label(&label).unwrap();
            assert!(
                (got - want).abs() < 1e-10,
                "trial {trial}, {label}: {got} vs {want}"
            );
            nonzero += usize::from(want != 0.0);
        }
    }
    assert!(nonzero > 0, "some labels must be stabilizers");
}

/// Pearson χ² of observed counts against probabilities, over outcomes expected at
/// least 5 times; returns (χ², degrees of freedom).
fn chi_square(counts: &[usize], probs: &[f64], shots: usize) -> (f64, usize) {
    let mut chi = 0.0;
    let mut bins = 0usize;
    for (&k, &p) in counts.iter().zip(probs) {
        let e = p * shots as f64;
        if e >= 5.0 {
            chi += (k as f64 - e).powi(2) / e;
            bins += 1;
        }
    }
    (chi, bins.saturating_sub(1))
}

fn assert_fits(counts: &[usize], probs: &[f64], shots: usize, what: &str) {
    let (chi, dof) = chi_square(counts, probs, shots);
    let limit = dof as f64 + 5.0 * (2.0 * dof as f64).sqrt() + 5.0;
    assert!(
        chi < limit,
        "{what}: χ² {chi:.1} for {dof} dof (limit {limit:.1})"
    );
}

fn index(clbits: &[bool]) -> usize {
    clbits
        .iter()
        .enumerate()
        .map(|(i, &b)| usize::from(b) << i)
        .sum()
}

#[test]
fn sampled_counts_follow_the_state_vector_probabilities() {
    let n = 6;
    let unitary = random_circuit(n, 40, &mut SeededRng::new(11));
    let probs = StateVector::from_circuit(&unitary).unwrap().probabilities();
    let mut c = Circuit::new(n, n);
    for op in unitary.ops() {
        c.push(op.clone()).unwrap();
    }
    c.measure_all().unwrap();
    let shots = 40_000;
    let mut counts = vec![0usize; 1 << n];
    MpsBackend::default()
        .run_shots(&c, shots, &mut SeededRng::new(12), &mut |b| {
            counts[index(b)] += 1
        })
        .unwrap();
    assert_fits(&counts, &probs, shots, "terminal sampling");

    // MpsState::sample uses the same walk.
    let mut st = run_mps(&random_circuit(n, 40, &mut SeededRng::new(11)), exact());
    let mut counts = vec![0usize; 1 << n];
    for bits in st.sample(shots, &mut SeededRng::new(13)) {
        counts[index(&bits)] += 1;
    }
    assert_fits(&counts, &probs, shots, "MpsState::sample");
}

#[test]
fn partial_and_repeated_measurements_give_exact_marginals() {
    // Measure qubits 3 and 1 (into clbits 0, 1) and qubit 3 again (clbit 2).
    let n = 5;
    let mut c = random_circuit(n, 30, &mut SeededRng::new(14));
    let probs = StateVector::from_circuit(&c).unwrap().probabilities();
    let mut marginal = vec![0.0; 4];
    for (i, p) in probs.iter().enumerate() {
        marginal[(i >> 3 & 1) | (i >> 1 & 1) << 1] += p;
    }
    let mut c3 = Circuit::new(n, 3);
    for op in c.ops() {
        c3.push(op.clone()).unwrap();
    }
    c3.measure(3, 0)
        .unwrap()
        .measure(1, 1)
        .unwrap()
        .measure(3, 2)
        .unwrap();
    c = c3;
    let shots = 30_000;
    let mut counts = vec![0usize; 4];
    MpsBackend::default()
        .run_shots(&c, shots, &mut SeededRng::new(15), &mut |b| {
            assert_eq!(b[0], b[2], "a repeated measurement repeats its outcome");
            counts[usize::from(b[0]) | usize::from(b[1]) << 1] += 1;
        })
        .unwrap();
    assert_fits(&counts, &marginal, shots, "marginal of qubits 3 and 1");
}

#[test]
fn mid_circuit_measurement_and_reset_match_the_state_vector_backend() {
    let n = 4;
    let mut c = Circuit::new(n, 3);
    c.h(0).unwrap().cx(0, 2).unwrap().ry(1.1, 3).unwrap();
    c.measure(2, 0).unwrap();
    c.cx(2, 1)
        .unwrap()
        .reset(0)
        .unwrap()
        .h(0)
        .unwrap()
        .cz(0, 3)
        .unwrap();
    c.mcp(0.8, &[0, 1, 3]).unwrap().h(3).unwrap();
    c.measure(1, 1).unwrap().measure(3, 2).unwrap();
    let shots = 30_000;
    let collect = |backend: &dyn Backend, seed: u64| {
        let mut counts = vec![0usize; 8];
        backend
            .run_shots(&c, shots, &mut SeededRng::new(seed), &mut |b| {
                counts[index(b)] += 1
            })
            .unwrap();
        counts
    };
    let sv = collect(&StateVectorBackend::default(), 16);
    let probs: Vec<f64> = sv.iter().map(|&k| k as f64 / shots as f64).collect();
    let mps = collect(&MpsBackend::default(), 17);
    // Two samples of the same distribution: the variance doubles.
    let (chi, dof) = chi_square(&mps, &probs, shots);
    let limit = 2.0 * (dof as f64 + 5.0 * (2.0 * dof as f64).sqrt()) + 5.0;
    assert!(chi < limit, "χ² {chi:.1} for {dof} dof");
}

#[test]
fn ghz_on_500_qubits_samples_only_all_zeros_and_all_ones() {
    let n = 500;
    let mut c = Circuit::new(n, n);
    c.h(0).unwrap();
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
    }
    c.measure_all().unwrap();
    let mut ones = 0;
    let shots = 400;
    MpsBackend::default()
        .run_shots(&c, shots, &mut SeededRng::new(18), &mut |b| {
            assert!(b.iter().all(|&x| x == b[0]));
            ones += usize::from(b[0]);
        })
        .unwrap();
    assert!(
        (ones as f64 - 200.0).abs() < 5.0 * 10.0,
        "{ones} of {shots}"
    );
}

#[test]
fn truncation_is_reported() {
    let mut bell = Circuit::new(2, 0);
    bell.h(0).unwrap().cx(0, 1).unwrap();
    let capped = MpsOptions {
        max_bond: Some(1),
        ..MpsOptions::default()
    };
    let st = run_mps(&bell, capped);
    let r = st.report();
    assert!((r.discarded_weight - 0.5).abs() < 1e-15);
    assert!((r.fidelity_lower_bound - 0.5).abs() < 1e-15);
    assert_eq!((r.truncations, r.max_bond), (1, 1));
    // The kept branch is renormalised: |00⟩ (or |11⟩) with norm 1.
    let amps = st.amplitudes().unwrap();
    let norm: f64 = amps.iter().map(|a| a.norm_sqr()).sum();
    assert!((norm - 1.0).abs() < 1e-14);

    let strict = MpsOptions {
        fail_on_truncation: true,
        ..capped
    };
    let mut st = MpsState::zero_with(2, strict).unwrap();
    assert_eq!(
        st.run_circuit(&bell, &mut SeededRng::new(0)),
        Err(SimError::TruncationRequired { max_bond: 1 })
    );

    // GHZ never needs more than χ = 2 and never truncates.
    let mut ghz = Circuit::new(40, 0);
    ghz.h(0).unwrap();
    for q in 0..39 {
        ghz.cx(q, q + 1).unwrap();
    }
    let r = run_mps(&ghz, MpsOptions::default()).report();
    assert_eq!((r.truncations, r.max_bond), (0, 2));
}

#[test]
fn reported_fidelity_bound_holds_against_the_state_vector() {
    let mut rng = SeededRng::new(19);
    let mut truncated = 0;
    for trial in 0..20 {
        let n = 6 + trial % 5;
        let c = random_circuit(n, 6 * n, &mut rng);
        let want = StateVector::from_circuit(&c).unwrap();
        let options = MpsOptions {
            max_bond: Some(3),
            ..MpsOptions::default()
        };
        let st = run_mps(&c, options);
        let got = st.amplitudes().unwrap();
        let overlap: Complex64 = want
            .amplitudes()
            .iter()
            .zip(&got)
            .map(|(a, b)| a.conj() * b)
            .sum();
        let fidelity = overlap.norm_sqr();
        let r = st.report();
        assert!(
            fidelity >= r.fidelity_lower_bound - 1e-12,
            "trial {trial}: fidelity {fidelity} below bound {}",
            r.fidelity_lower_bound
        );
        assert!(st.bond_dimensions().iter().all(|&b| b <= 3));
        truncated += usize::from(r.truncations > 0);
    }
    assert!(truncated > 10, "the cap must bite in most trials");
}

#[test]
fn run_shots_with_report_returns_the_worst_shot() {
    let mut c = Circuit::new(3, 1);
    c.h(0)
        .unwrap()
        .cx(0, 2)
        .unwrap()
        .measure(0, 0)
        .unwrap()
        .h(1)
        .unwrap()
        .cx(1, 2)
        .unwrap();
    let backend = MpsBackend::default().with_options(MpsOptions {
        max_bond: Some(1),
        ..MpsOptions::default()
    });
    let r = backend
        .run_shots_with_report(&c, 10, &mut SeededRng::new(20), &mut |_| {})
        .unwrap();
    assert!(r.truncations >= 1 && r.discarded_weight > 0.0);
}

#[test]
fn noisy_runs_match_analytic_probabilities() {
    let shots = 20_000;
    let rate = |noise: NoiseModel, c: &Circuit, seed: u64| {
        let mut ones = 0;
        MpsBackend::default()
            .with_noise(noise)
            .run_shots(c, shots, &mut SeededRng::new(seed), &mut |b| {
                ones += usize::from(b[0])
            })
            .unwrap();
        ones as f64 / shots as f64
    };
    let close = |got: f64, p: f64| {
        let sigma = (p * (1.0 - p) / shots as f64).sqrt();
        assert!((got - p).abs() < 5.0 * sigma + 1e-9, "{got} vs {p}");
    };
    // X then amplitude damping γ = 0.3: P(1) = 0.7.
    let mut c = Circuit::new(2, 1);
    c.x(0).unwrap().measure(0, 0).unwrap();
    let damping =
        NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.3).unwrap());
    close(rate(damping, &c, 21), 0.7);
    // X then a bit flip with p = 0.2: P(1) = 0.8.
    let flip = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(0.2).unwrap())
        .unwrap();
    close(rate(flip, &c, 22), 0.8);
    // X on the target after a distant cx (2 → 0) with p = 0.25: P(1) = 0.75. The
    // rightmost label character acts on the gate's first qubit (the control).
    let mut c = Circuit::new(3, 1);
    c.x(2).unwrap().cx(2, 0).unwrap().measure(0, 0).unwrap();
    let two = NoiseModel::new()
        .with_two_qubit_error(PauliChannel::new(&[("XI", 0.25)]).unwrap())
        .unwrap();
    close(rate(two, &c, 23), 0.75);
}

#[test]
fn results_are_reproducible_and_thread_independent() {
    let mut c = random_circuit(8, 60, &mut SeededRng::new(24));
    c.push(Op::Barrier).unwrap();
    let mut measured = Circuit::new(8, 8);
    for op in c.ops() {
        measured.push(op.clone()).unwrap();
    }
    measured.measure_all().unwrap();
    let run = || {
        let mut out = Vec::new();
        MpsBackend::default()
            .run_shots(&measured, 300, &mut SeededRng::new(25), &mut |b| {
                out.push(index(b))
            })
            .unwrap();
        out
    };
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let a = one.install(run);
    let b = four.install(run);
    assert_eq!(a, b);
    assert_eq!(a, run());
    let amps =
        |pool: &rayon::ThreadPool| pool.install(|| run_mps(&c, exact()).amplitudes().unwrap());
    assert_eq!(amps(&one), amps(&four));
}

/// A QFT on rotated inputs: its bond dimension reaches 64 at 14 qubits, so the middle
/// splits are at least 128 × 128 and their Jacobi stage takes the blocked parallel path.
fn wide_qft(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.ry(0.1 + 0.05 * q as f64, q).unwrap();
    }
    for j in (0..n).rev() {
        c.h(j).unwrap();
        for k in (0..j).rev() {
            c.cp(PI / f64::from(1u32 << (j - k)), k, j).unwrap();
        }
    }
    c
}

/// About 2 minutes in a debug build, so it runs on request:
/// `cargo test --release -p qcore-sim --test mps_equivalence -- --ignored`. The blocked
/// path itself is checked in every run by the `linalg` unit tests.
#[test]
#[ignore]
fn large_bond_dimension_matches_the_state_vector_on_any_thread_count() {
    let c = wide_qft(14);
    let want = StateVector::from_circuit(&c).unwrap();
    let pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let run = |threads: usize| pool(threads).install(|| run_mps(&c, exact()));
    let one = run(1);
    assert!(one.report().max_bond >= 64, "{}", one.report().max_bond);
    assert_eq!(one.report().truncations, 0);
    let amps = one.amplitudes().unwrap();
    let d = max_diff(&amps, want.amplitudes());
    assert!(d < 1e-12, "{d:e}");
    assert_eq!(run(4).amplitudes().unwrap(), amps);
}

#[test]
fn errors_are_returned() {
    let backend = MpsBackend::with_max_qubits(10);
    let mut rng = SeededRng::new(0);
    assert_eq!(
        backend.run_shot(&Circuit::new(11, 0), &mut rng),
        Err(SimError::TooManyQubits {
            requested: 11,
            max: 10
        })
    );
    let mut c = Circuit::new(2, 0);
    c.rx(Angle::param(0), 1).unwrap();
    assert_eq!(
        backend.run_shot(&c, &mut rng),
        Err(SimError::UnboundParameters { count: 1 })
    );
    for bad in [
        MpsOptions {
            truncation_threshold: 1.0,
            ..MpsOptions::default()
        },
        MpsOptions {
            truncation_threshold: -1e-3,
            ..MpsOptions::default()
        },
        MpsOptions {
            max_bond: Some(0),
            ..MpsOptions::default()
        },
    ] {
        assert_eq!(
            MpsState::zero_with(2, bad),
            Err(SimError::InvalidMpsOptions)
        );
        assert_eq!(
            MpsBackend::default()
                .with_options(bad)
                .run_shot(&Circuit::new(2, 0), &mut rng),
            Err(SimError::InvalidMpsOptions)
        );
    }
    let mut st = MpsState::zero(3);
    assert_eq!(
        st.run_circuit(&Circuit::new(2, 0), &mut rng),
        Err(SimError::CircuitSizeMismatch {
            state: 3,
            circuit: 2
        })
    );
    assert_eq!(
        MpsState::zero(31).amplitudes(),
        Err(SimError::TooManyQubits {
            requested: 31,
            max: 30
        })
    );
    let obs = Observable::from_labels(&[("ZZ", 1.0)]).unwrap();
    assert_eq!(
        st.expectation(&obs),
        Err(SimError::ObservableSizeMismatch {
            state: 3,
            observable: 2
        })
    );
}
