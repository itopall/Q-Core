//! The density-matrix backend against |ψ⟩⟨ψ| from the state vector and against a
//! naive dense reference (`Σ K ρ K†` with full 2^n × 2^n operators): noiseless and
//! noisy evolution, invariants, measurement, reset, sampling and determinism.

use num_complex::Complex64 as C;
use qcore_ir::{Angle, Circuit, Gate, Observable, Op};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, NoiseModel, PauliChannel,
    RandomSource, ReadoutError, SeededRng, SimError, SimOptions, StateVector, TwoQubitKrausChannel,
};
use std::f64::consts::PI;

const Z: C = C::new(0.0, 0.0);
const O: C = C::new(1.0, 0.0);

/// A random unitary circuit with every op form (as in `mps_equivalence.rs`).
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

/// |ψ⟩⟨ψ| in row-major order.
fn pure(psi: &[C]) -> Vec<C> {
    let dim = psi.len();
    (0..dim * dim)
        .map(|i| psi[i / dim] * psi[i % dim].conj())
        .collect()
}

fn max_diff(a: &[C], b: &[C]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

fn options_list() -> Vec<SimOptions> {
    vec![
        SimOptions::default(),
        SimOptions::PLAIN,
        // Parallel from the start, small chunks and remapping on: every path.
        SimOptions {
            parallel_min_qubits: 0,
            block_qubits: 3,
            remap_min_qubits: 4,
            ..SimOptions::default()
        },
        SimOptions {
            simd: false,
            fuse_two_qubit: false,
            ..SimOptions::default()
        },
    ]
}

#[test]
fn noiseless_runs_equal_the_pure_state() {
    let mut rng = SeededRng::new(11);
    let mut worst: f64 = 0.0;
    for trial in 0..80 {
        let n = 1 + trial % 6;
        let c = random_circuit(n, 10 + 6 * n, &mut rng);
        let want = pure(StateVector::from_circuit(&c).unwrap().amplitudes());
        for options in options_list() {
            let mut dm = DensityMatrix::from_circuit_with(&c, None, options).unwrap();
            let d = max_diff(dm.matrix(), &want);
            worst = worst.max(d);
            assert!(d < 1e-12, "trial {trial} (n = {n}): {d:e}");
        }
    }
    assert!(worst > 0.0, "rounding differences are expected");
}

// ---------- naive dense reference ----------

/// A `dim × dim` row-major matrix.
type Dense = Vec<C>;

fn matmul(a: &Dense, b: &Dense, dim: usize) -> Dense {
    let mut out = vec![Z; dim * dim];
    for i in 0..dim {
        for k in 0..dim {
            let x = a[i * dim + k];
            if x == Z {
                continue;
            }
            for j in 0..dim {
                out[i * dim + j] += x * b[k * dim + j];
            }
        }
    }
    out
}

fn dagger(a: &Dense, dim: usize) -> Dense {
    (0..dim * dim)
        .map(|i| a[(i % dim) * dim + i / dim].conj())
        .collect()
}

/// A k-qubit operator (basis `Σ bit(qs[j]) << j`) on n qubits.
fn embed(op: &[C], qs: &[usize], n: usize) -> Dense {
    let dim = 1usize << n;
    let k = 1usize << qs.len();
    let mask: usize = qs.iter().map(|&q| 1usize << q).sum();
    let sub = |i: usize| -> usize { qs.iter().enumerate().map(|(j, &q)| (i >> q & 1) << j).sum() };
    let mut out = vec![Z; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            if i & !mask == j & !mask {
                out[i * dim + j] = op[sub(i) * k + sub(j)];
            }
        }
    }
    out
}

/// The full unitary of one op, column by column from the state vector.
fn unitary(op: &Op, n: usize) -> Dense {
    let dim = 1usize << n;
    let mut c = Circuit::new(n, 0);
    c.push(op.clone()).unwrap();
    let mut u = vec![Z; dim * dim];
    for j in 0..dim {
        let mut sv = StateVector::zero_with(n, SimOptions::PLAIN).unwrap();
        for q in 0..n {
            if j >> q & 1 == 1 {
                sv.apply_x(q);
            }
        }
        sv.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
        for (i, a) in sv.amplitudes().iter().enumerate() {
            u[i * dim + j] = *a;
        }
    }
    u
}

fn channel(rho: &Dense, kraus: &[Dense], dim: usize) -> Dense {
    let mut out = vec![Z; dim * dim];
    for k in kraus {
        let t = matmul(&matmul(k, rho, dim), &dagger(k, dim), dim);
        out.iter_mut().zip(t).for_each(|(o, x)| *o += x);
    }
    out
}

fn flat2(m: [[C; 2]; 2]) -> Vec<C> {
    m.iter().flatten().copied().collect()
}

fn flat4(m: [[C; 4]; 4]) -> Vec<C> {
    m.iter().flatten().copied().collect()
}

fn amplitude_damping(g: f64) -> Vec<[[C; 2]; 2]> {
    vec![
        [[O, Z], [Z, C::new((1.0 - g).sqrt(), 0.0)]],
        [[Z, C::new(g.sqrt(), 0.0)], [Z, Z]],
    ]
}

fn paulis() -> [[[C; 2]; 2]; 4] {
    let i = C::new(0.0, 1.0);
    [
        [[O, Z], [Z, O]],
        [[Z, O], [O, Z]],
        [[Z, -i], [i, Z]],
        [[O, Z], [Z, -O]],
    ]
}

/// `√(1−p)·I` and `√p·CX·(S ⊗ I)` (S and the control on the first qubit) on two
/// qubits: a complex, non-product, non-Pauli two-qubit channel, so a swapped row and
/// column order or a missing conjugate in its superoperator shows.
fn cx_kraus(p: f64) -> Vec<[[C; 4]; 4]> {
    let s = |x: f64| C::new(x.sqrt(), 0.0);
    let mut id = [[Z; 4]; 4];
    let mut cx = [[Z; 4]; 4];
    // Basis x0 + 2·x1; S gives x0 = 1 the phase i, then control x0 flips x1.
    for (k, row) in id.iter_mut().enumerate() {
        row[k] = s(1.0 - p);
        let t = if k & 1 == 1 { k ^ 2 } else { k };
        let phase = if k & 1 == 1 { C::new(0.0, 1.0) } else { O };
        cx[t][k] = s(p) * phase;
    }
    vec![id, cx]
}

/// Depolarizing p on two qubits as Kraus operators in the basis `x0 + 2·x1`.
fn depol2(p: f64) -> Vec<[[C; 4]; 4]> {
    let ps = paulis();
    let mut out = Vec::new();
    for (ka, a) in ps.iter().enumerate() {
        for (kb, b) in ps.iter().enumerate() {
            let w = if ka == 0 && kb == 0 {
                1.0 - 15.0 * p / 16.0
            } else {
                p / 16.0
            };
            let mut m = [[Z; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    m[r][c] = a[r & 1][c & 1] * b[r >> 1][c >> 1] * w.sqrt();
                }
            }
            out.push(m);
        }
    }
    out
}

/// The noise model of the reference test: a slot on every one- and two-qubit gate, a
/// rule without qubits on `h`/`rx` (composed after the slot) and one with qubits on
/// `cx(1, 0)` (replacing the slot there).
fn model() -> NoiseModel {
    let one = KrausChannel::new(amplitude_damping(0.07)).unwrap();
    let two = TwoQubitKrausChannel::new(cx_kraus(0.1)).unwrap();
    NoiseModel::new()
        .with_one_qubit_kraus(KrausChannel::new(amplitude_damping(0.03)).unwrap())
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
        .unwrap()
        .with_gate_error(one, &["h", "rx"], None)
        .unwrap()
        .with_gate_error(two, &["cx"], Some(&[1, 0]))
        .unwrap()
}

/// Reference ρ for `c` under [`model`]: every op's unitary, then its error.
fn reference(c: &Circuit) -> Dense {
    let n = c.num_qubits();
    let dim = 1usize << n;
    let mut rho = vec![Z; dim * dim];
    rho[0] = O;
    for op in c.ops() {
        let u = unitary(op, n);
        rho = matmul(&matmul(&u, &rho, dim), &dagger(&u, dim), dim);
        let qs = op.qubits();
        let damping = |g: f64| -> Vec<Dense> {
            amplitude_damping(g)
                .into_iter()
                .map(|k| embed(&flat2(k), &qs, n))
                .collect()
        };
        // Each op's chain, in the order it acts: the slot, then the rule without qubits
        // (they compose, M9); a rule with qubits replaces both.
        let chain: Vec<Vec<Dense>> = match (op, qs.len()) {
            (Op::Gate { gate, .. }, 1) => match gate {
                Gate::H | Gate::Rx(_) => vec![damping(0.03), damping(0.07)],
                _ => vec![damping(0.03)],
            },
            (Op::Mcp { .. }, 1) => vec![damping(0.03)],
            (Op::Cx { .. }, 2) if qs == [1, 0] => vec![cx_kraus(0.1)
                .into_iter()
                .map(|k| embed(&flat4(k), &qs, n))
                .collect()],
            (_, 2) => vec![depol2(0.05)
                .into_iter()
                .map(|k| embed(&flat4(k), &qs, n))
                .collect()],
            _ => continue,
        };
        for kraus in &chain {
            rho = channel(&rho, kraus, dim);
        }
    }
    rho
}

#[test]
fn noisy_runs_match_a_dense_reference() {
    let mut rng = SeededRng::new(23);
    let noise = model();
    for trial in 0..24 {
        let n = 1 + trial % 4;
        let mut c = random_circuit(n, 6 + 4 * n, &mut rng);
        if n >= 2 {
            // Make sure the qubit-specific two-qubit rule fires.
            c.cx(1, 0).unwrap();
        }
        let want = reference(&c);
        for options in options_list() {
            let mut dm = DensityMatrix::from_circuit_with(&c, Some(&noise), options).unwrap();
            let d = max_diff(dm.matrix(), &want);
            assert!(d < 1e-12, "trial {trial} (n = {n}): {d:e}");
            assert!((dm.trace() - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn noisy_states_stay_hermitian_with_trace_one() {
    let mut rng = SeededRng::new(5);
    let noise = model();
    for trial in 0..20 {
        let n = 2 + trial % 4;
        let c = random_circuit(n, 30, &mut rng);
        let mut dm =
            DensityMatrix::from_circuit_with(&c, Some(&noise), SimOptions::default()).unwrap();
        let dim = 1usize << n;
        let (trace, purity) = (dm.trace(), dm.purity());
        let m = dm.matrix();
        for r in 0..dim {
            for c in 0..dim {
                let d = (m[r * dim + c] - m[c * dim + r].conj()).norm();
                assert!(d < 1e-12, "not Hermitian at ({r}, {c}): {d:e}");
            }
            assert!(m[r * dim + r].re > -1e-15);
        }
        assert!((trace - 1.0).abs() < 1e-12, "trace {trace}");
        assert!(
            purity < 0.999,
            "purity {purity}: the noise must mix the state"
        );
    }
}

#[test]
fn results_are_bitwise_identical_for_every_option() {
    let mut rng = SeededRng::new(31);
    let noise = model();
    for trial in 0..10 {
        let n = 3 + trial % 3;
        let c = random_circuit(n, 40, &mut rng);
        let runs: Vec<Vec<C>> = [
            SimOptions::PLAIN,
            SimOptions {
                fuse: false,
                parallel_min_qubits: 0,
                block_qubits: 3,
                remap_min_qubits: 4,
                ..SimOptions::default()
            },
            SimOptions {
                fuse: false,
                simd: true,
                ..SimOptions::PLAIN
            },
        ]
        .into_iter()
        .map(|o| {
            let mut dm = DensityMatrix::from_circuit_with(&c, Some(&noise), o).unwrap();
            dm.matrix().to_vec()
        })
        .collect();
        assert!(runs.windows(2).all(|w| w[0] == w[1]), "trial {trial}");
    }
}

/// With fusion on, noisy gates fold into superoperator passes (#139); the folded run
/// is still bitwise the same for every thread count, chunk size, qubit map and build.
#[test]
fn folded_noisy_gates_are_bitwise_identical_for_every_execution_option() {
    let mut rng = SeededRng::new(37);
    let noise = model();
    for trial in 0..10 {
        let n = 3 + trial % 3;
        let c = random_circuit(n, 40, &mut rng);
        let runs: Vec<Vec<C>> = [
            SimOptions::default(),
            SimOptions {
                parallel_min_qubits: 0,
                block_qubits: 3,
                remap_min_qubits: 4,
                ..SimOptions::default()
            },
            SimOptions {
                simd: false,
                ..SimOptions::default()
            },
            SimOptions {
                parallel_min_qubits: usize::MAX,
                block_qubits: 64,
                ..SimOptions::default()
            },
        ]
        .into_iter()
        .map(|o| {
            let mut dm = DensityMatrix::from_circuit_with(&c, Some(&noise), o).unwrap();
            dm.matrix().to_vec()
        })
        .collect();
        assert!(runs.windows(2).all(|w| w[0] == w[1]), "trial {trial}");
    }
}

/// Folding changes ρ by rounding only: around mid-circuit measurements and resets
/// (which apply what waits on their qubit first) it agrees with the unfused run, draws
/// the same outcomes and keeps ρ Hermitian with trace 1.
/// Errors that do not commute with the gates (amplitude damping, different on the two
/// qubits of a two-qubit gate), so a fold in the wrong order or on swapped qubits shows.
/// [`model`]'s depolarizing channel commutes with every unitary.
fn asymmetric_model() -> NoiseModel {
    let ad = |g: f64| KrausChannel::new(amplitude_damping(g)).unwrap();
    NoiseModel::new()
        .with_one_qubit_kraus(ad(0.04))
        .with_gate_error(
            TwoQubitKrausChannel::product(&ad(0.05), &ad(0.11)),
            &[],
            None,
        )
        .unwrap()
}

#[test]
fn folding_matches_unfused_runs_around_measurements_and_resets() {
    let mut rng = SeededRng::new(41);
    for trial in 0..48 {
        let noise = if trial % 2 == 0 {
            model()
        } else {
            asymmetric_model()
        };
        let n = 2 + trial % 4;
        let mut c = Circuit::new(n, n);
        for round in 0..3 {
            let block = random_circuit(n, 12, &mut rng);
            for op in block.ops() {
                c.push(op.clone()).unwrap();
            }
            let q = (trial + round) % n;
            if round % 2 == 0 {
                c.measure(q, q).unwrap();
            } else {
                c.reset(q).unwrap();
            }
        }
        let run = |fuse: bool| {
            let options = SimOptions {
                fuse,
                ..SimOptions::default()
            };
            let mut dm = DensityMatrix::zero_with(n, options).unwrap();
            let bits = dm
                .run_circuit_with_noise(&c, &noise, &mut SeededRng::new(trial as u64))
                .unwrap();
            (bits, dm)
        };
        let (bits, mut folded) = run(true);
        let (want_bits, mut unfused) = run(false);
        assert_eq!(bits, want_bits, "trial {trial}");
        let d = max_diff(folded.matrix(), unfused.matrix());
        assert!(d < 1e-12, "trial {trial} (n = {n}): {d:e}");
        let dim = 1usize << n;
        let trace = folded.trace();
        let m = folded.matrix();
        for r in 0..dim {
            for c in 0..dim {
                let h = (m[r * dim + c] - m[c * dim + r].conj()).norm();
                assert!(
                    h < 1e-12,
                    "trial {trial}: not Hermitian at ({r}, {c}): {h:e}"
                );
            }
        }
        assert!((trace - 1.0).abs() < 1e-12, "trial {trial}: trace {trace}");
    }
}

#[test]
fn expectations_match_the_state_vector_and_the_matrix() {
    let mut rng = SeededRng::new(41);
    for trial in 0..20 {
        let n = 1 + trial % 5;
        let c = random_circuit(n, 20, &mut rng);
        let labels: Vec<String> = (0..4)
            .map(|k| {
                (0..n)
                    .map(|q| ['I', 'X', 'Y', 'Z'][(q * 7 + k * 3 + trial) % 4])
                    .collect()
            })
            .collect();
        let terms: Vec<(&str, f64)> = labels
            .iter()
            .enumerate()
            .map(|(i, l)| (l.as_str(), 0.5 + i as f64))
            .collect();
        let obs = Observable::from_labels(&terms).unwrap();
        let sv = StateVector::from_circuit(&c).unwrap();
        let mut dm = DensityMatrix::from_circuit(&c).unwrap();
        let (a, b) = (sv.expectation(&obs).unwrap(), dm.expectation(&obs).unwrap());
        assert!((a - b).abs() < 1e-12, "trial {trial}: {a} vs {b}");
    }
}

#[test]
fn reset_is_a_channel_and_measurement_projects() {
    // H then reset: |0⟩⟨0| exactly, with no draw.
    let mut c = Circuit::new(1, 0);
    c.h(0).unwrap();
    c.push(Op::Reset { qubit: 0 }).unwrap();
    let mut dm = DensityMatrix::from_circuit(&c).unwrap();
    assert!(max_diff(dm.matrix(), &[O, Z, Z, Z]) < 1e-15);

    // Bell pair, measure qubit 0: both qubits collapse together.
    let mut bell = Circuit::new(2, 0);
    bell.h(0).unwrap();
    bell.cx(0, 1).unwrap();
    for seed in 0..20 {
        let mut dm = DensityMatrix::from_circuit(&bell).unwrap();
        let outcome = dm.measure(0, &mut SeededRng::new(seed));
        let k = if outcome { 3 } else { 0 };
        let mut want = vec![Z; 16];
        want[k * 4 + k] = O;
        assert!(max_diff(dm.matrix(), &want) < 1e-12);
    }
    let err = DensityMatrix::from_circuit(&{
        let mut m = Circuit::new(1, 1);
        m.push(Op::Measure { qubit: 0, clbit: 0 }).unwrap();
        m
    });
    assert_eq!(err.unwrap_err(), SimError::NonUnitaryCircuit);
}

fn counts(backend: &DensityMatrixBackend, c: &Circuit, shots: usize, seed: u64) -> Vec<usize> {
    let mut hist = vec![0usize; 1 << c.num_clbits()];
    let mut rng = SeededRng::new(seed);
    backend
        .run_shots(c, shots, &mut rng, &mut |bits| {
            let i: usize = bits
                .iter()
                .enumerate()
                .map(|(k, &b)| usize::from(b) << k)
                .sum();
            hist[i] += 1;
        })
        .unwrap();
    hist
}

/// Within 5σ of `shots · p` for every outcome.
fn assert_counts_match(hist: &[usize], probs: &[f64], shots: usize) {
    for (k, (&h, &p)) in hist.iter().zip(probs).enumerate() {
        let mean = shots as f64 * p;
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
        assert!(
            (h as f64 - mean).abs() < 5.0 * sigma,
            "outcome {k}: {h} vs {mean:.1}"
        );
    }
}

#[test]
fn terminal_counts_follow_the_diagonal_and_repeat_per_seed() {
    let mut rng = SeededRng::new(51);
    let noise = model().with_readout_error(ReadoutError::new(0.02, 0.05).unwrap());
    let backend = DensityMatrixBackend::default().with_noise(noise.clone());
    let mut c = random_circuit(3, 20, &mut rng);
    let mut probs = DensityMatrix::from_circuit_with(&c, Some(&noise), SimOptions::default())
        .unwrap()
        .probabilities();
    // Readout confusion per bit.
    let mut read = vec![0.0; 8];
    for (t, p) in probs.iter().enumerate() {
        for (r, slot) in read.iter_mut().enumerate() {
            let mut w = *p;
            for q in 0..3 {
                let (tb, rb) = (t >> q & 1, r >> q & 1);
                w *= match (tb, rb) {
                    (0, 0) => 0.98,
                    (0, _) => 0.02,
                    (_, 0) => 0.05,
                    _ => 0.95,
                };
            }
            *slot += w;
        }
    }
    probs = read;
    let mut m = Circuit::new(3, 3);
    for op in c.ops() {
        m.push(op.clone()).unwrap();
    }
    for q in 0..3 {
        m.push(Op::Measure { qubit: q, clbit: q }).unwrap();
    }
    c = m;
    let shots = 20_000;
    let a = counts(&backend, &c, shots, 9);
    assert_eq!(a, counts(&backend, &c, shots, 9), "same seed, same counts");
    assert_ne!(a, counts(&backend, &c, shots, 10));
    assert_counts_match(&a, &probs, shots);
}

#[test]
fn mid_circuit_measurement_samples_and_projects_per_shot() {
    // Measure qubit 0 of |+⟩, then copy it to qubit 1 and flip qubit 0 back by
    // reusing it: the two bits must always agree after the X.
    let mut c = Circuit::new(2, 2);
    c.h(0).unwrap();
    c.push(Op::Measure { qubit: 0, clbit: 0 }).unwrap();
    c.cx(0, 1).unwrap();
    c.x(0).unwrap();
    c.push(Op::Measure { qubit: 0, clbit: 0 }).unwrap();
    c.push(Op::Measure { qubit: 1, clbit: 1 }).unwrap();
    let backend = DensityMatrixBackend::default();
    let shots = 4000;
    let h = counts(&backend, &c, shots, 3);
    // Outcome bits (clbit0, clbit1): first measure m, then clbit0 = !m, clbit1 = m.
    assert_eq!(h[0] + h[3], 0, "{h:?}");
    assert_counts_match(&h, &[0.0, 0.5, 0.5, 0.0], shots);
    assert_eq!(h, counts(&backend, &c, shots, 3));
}

#[test]
fn the_backend_enforces_its_limits() {
    let backend = DensityMatrixBackend::default();
    assert_eq!(backend.capabilities().max_qubits, 12);
    let c = Circuit::new(13, 0);
    assert_eq!(
        backend.run_shot(&c, &mut SeededRng::new(0)),
        Err(SimError::TooManyQubits {
            requested: 13,
            max: 12
        })
    );
    assert_eq!(
        DensityMatrixBackend::with_max_qubits(40)
            .capabilities()
            .max_qubits,
        14
    );
    assert!(matches!(
        DensityMatrix::zero(15),
        Err(SimError::TooManyQubits { .. })
    ));
    let mut p = Circuit::new(1, 0);
    p.rx(Angle::param(0), 0).unwrap();
    assert!(matches!(
        DensityMatrix::from_circuit(&p),
        Err(SimError::UnboundParameters { .. })
    ));
}

#[test]
fn pauli_channels_on_three_qubits_match_conjugations_for_every_option() {
    // A three-qubit depolarizing error on `mcphase` composed with a Pauli term: the
    // density matrix applies it without a 64×64 superoperator. Compare with the sum of
    // conjugations `Σ p_P · P ρ P` on the dense reference for every option set.
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.h(q).unwrap();
    }
    c.rx(0.7, 2).unwrap().cx(0, 4).unwrap().ry(1.1, 5).unwrap();
    c.mcp(0.9, &[0, 3, 5]).unwrap();
    c.mcp(-0.4, &[5, 1, 2]).unwrap();
    let noise = NoiseModel::new()
        .with_gate_error(
            PauliChannel::depolarizing(3, 0.2).unwrap(),
            &["mcphase"],
            None,
        )
        .unwrap()
        .with_gate_error(
            PauliChannel::new(&[("XYZ", 0.15)]).unwrap(),
            &["mcphase"],
            Some(&[5, 1, 2]),
        )
        .unwrap();
    let run = |o: SimOptions| {
        DensityMatrix::from_circuit_with(&c, Some(&noise), o)
            .unwrap()
            .matrix()
            .to_vec()
    };
    // Bitwise across threads, chunking, remapping and SIMD (fusion off, as in
    // `results_are_bitwise_identical_for_every_option`).
    let plain = run(SimOptions::PLAIN);
    for o in [
        SimOptions {
            fuse: false,
            parallel_min_qubits: 0,
            block_qubits: 3,
            remap_min_qubits: 4,
            ..SimOptions::default()
        },
        SimOptions {
            fuse: false,
            simd: true,
            ..SimOptions::PLAIN
        },
    ] {
        assert!(run(o) == plain, "not bitwise equal for {o:?}");
    }
    let runs: Vec<Vec<C>> = options_list().into_iter().map(run).collect();
    // Dense reference: unitaries, then the Pauli channel as conjugations.
    let dim = 1usize << n;
    let mut rho = vec![Z; dim * dim];
    rho[0] = O;
    let paulis = paulis();
    let conjugate = |rho: &Dense, labels: &[usize], qs: &[usize]| -> Dense {
        let mut p: Dense = vec![Z; dim * dim];
        for (i, row) in p.chunks_mut(dim).enumerate() {
            row[i] = O;
        }
        for (&l, &q) in labels.iter().zip(qs) {
            p = matmul(&embed(&flat2(paulis[l]), &[q], n), &p, dim);
        }
        matmul(&matmul(&p, rho, dim), &dagger(&p, dim), dim)
    };
    for op in c.ops() {
        let u = unitary(op, n);
        rho = matmul(&matmul(&u, &rho, dim), &dagger(&u, dim), dim);
        let qs = op.qubits();
        // Pauli strings as (labels on the op's qubits in order, probability), the
        // identity included: paulis() is I, X, Y, Z.
        let terms: Vec<([usize; 3], f64)> = match qs[..] {
            // The rule with these qubits replaces the default: "XYZ" is Z on the
            // first qubit, Y on the second, X on the third.
            [5, 1, 2] => vec![([0, 0, 0], 0.85), ([3, 2, 1], 0.15)],
            [_, _, _] => (0..64)
                .map(|k| {
                    let p = if k == 0 {
                        1.0 - 63.0 * 0.2 / 64.0
                    } else {
                        0.2 / 64.0
                    };
                    ([k & 3, (k >> 2) & 3, (k >> 4) & 3], p)
                })
                .collect(),
            _ => continue,
        };
        let mut next: Dense = vec![Z; dim * dim];
        for (labels, p) in &terms {
            let term = conjugate(&rho, labels, &qs);
            for (a, b) in next.iter_mut().zip(&term) {
                *a += b * p;
            }
        }
        rho = next;
    }
    for got in &runs {
        let d = max_diff(got, &rho);
        assert!(d < 1e-12, "three-qubit Pauli channel differs by {d:e}");
    }
}
