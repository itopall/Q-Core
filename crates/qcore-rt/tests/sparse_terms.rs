//! Sparse Pauli terms (`("ZZ", [1, 2], c)`, the `k`-th letter on the `k`-th listed
//! qubit, as Qiskit's `SparsePauliOp.from_sparse_list`) give the same values as the
//! equivalent dense labels on every session engine, in `expectation` and in the
//! shot-based estimator (the same estimate per seed), and on stabilizer and MPS sessions
//! wider than the 64-qubit `PauliString` limit.

use qcore_ir::{Circuit, IrError, Observable};
use qcore_rt::Session;
use qcore_sim::{
    Backend, DensityMatrixBackend, MpsBackend, MpsOptions, RandomSource, SeededRng, SimError,
    SimOptions, StabilizerBackend, StateVectorBackend,
};

const TOL: f64 = 1e-12;

fn pick(rng: &mut SeededRng, k: usize) -> usize {
    // `next_f64` is in [0, 1), so the product is below `k`.
    (rng.next_f64() * k as f64) as usize
}

/// A sparse term: distinct qubits in random order, a random letter on each.
struct Sparse {
    letters: String,
    qubits: Vec<usize>,
    coeff: f64,
}

fn random_sparse(n: usize, terms: usize, rng: &mut SeededRng) -> Vec<Sparse> {
    (0..terms)
        .map(|_| {
            let mut pool: Vec<usize> = (0..n).collect();
            let weight = pick(rng, n + 1);
            let qubits: Vec<usize> = (0..weight)
                .map(|_| pool.swap_remove(pick(rng, pool.len())))
                .collect();
            let letters = qubits
                .iter()
                .map(|_| ['I', 'X', 'Y', 'Z'][pick(rng, 4)])
                .collect();
            Sparse {
                letters,
                qubits,
                coeff: rng.next_f64() * 2.0 - 1.0,
            }
        })
        .collect()
}

/// The dense label written out independently of `qcore_ir::sparse_label`: qubit `q`
/// is character `n - 1 - q`.
fn dense(n: usize, term: &Sparse) -> String {
    (0..n)
        .rev()
        .map(|q| {
            term.qubits
                .iter()
                .position(|&p| p == q)
                .map_or('I', |k| term.letters.as_bytes()[k] as char)
        })
        .collect()
}

fn sparse_refs(terms: &[Sparse]) -> Vec<(&str, &[usize], f64)> {
    terms
        .iter()
        .map(|t| (t.letters.as_str(), t.qubits.as_slice(), t.coeff))
        .collect()
}

fn dense_labels(n: usize, terms: &[Sparse]) -> Vec<(String, f64)> {
    terms.iter().map(|t| (dense(n, t), t.coeff)).collect()
}

fn refs(terms: &[(String, f64)]) -> Vec<(&str, f64)> {
    terms.iter().map(|(l, c)| (l.as_str(), *c)).collect()
}

fn random_circuit(n: usize, len: usize, clifford: bool, rng: &mut SeededRng) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..len {
        let q = pick(rng, n);
        let other = (q + 1 + pick(rng, n - 1)) % n;
        match pick(rng, if clifford { 4 } else { 6 }) {
            0 => c.h(q),
            1 => c.s(q),
            2 => c.cx(q, other),
            3 => c.cz(q, other),
            4 => c.rx(rng.next_f64() * 3.0, q),
            _ => c.ry(rng.next_f64() * 3.0, q),
        }
        .unwrap();
    }
    c
}

fn sessions(n: usize, clifford: bool) -> Vec<(&'static str, Session)> {
    let exact = MpsOptions {
        truncation_threshold: 0.0,
        ..MpsOptions::default()
    };
    let mut all = vec![
        ("statevector", Session::new(n, 1).unwrap()),
        ("mps", Session::with_mps(n, 1, exact, None).unwrap()),
        (
            "density_matrix",
            Session::with_density_matrix(n, 1, SimOptions::default(), None).unwrap(),
        ),
    ];
    if clifford {
        all.push(("stabilizer", Session::with_stabilizer(n, 1, None).unwrap()));
    }
    all
}

#[test]
fn sparse_terms_equal_dense_labels_on_every_session() {
    let mut rng = SeededRng::new(117);
    for (n, clifford) in [(1, true), (3, false), (5, true), (6, false)] {
        for _ in 0..4 {
            let circuit = random_circuit(n.max(2), 20, clifford, &mut rng);
            let circuit = if n == 1 {
                let mut c = Circuit::new(1, 0);
                c.h(0).unwrap().s(0).unwrap();
                c
            } else {
                circuit
            };
            let terms = random_sparse(n, 5, &mut rng);
            let dense_terms = dense_labels(n, &terms);
            for (name, mut s) in sessions(n, clifford) {
                s.apply(&circuit).unwrap();
                let want = s.expectation_labels(&refs(&dense_terms)).unwrap();
                let got = s.expectation_sparse(&sparse_refs(&terms)).unwrap();
                assert!(
                    (got - want).abs() <= TOL,
                    "{name}, n = {n}: {got} vs {want}"
                );
            }
            let obs = Observable::from_sparse(n, &sparse_refs(&terms)).unwrap();
            assert_eq!(obs, Observable::from_labels(&refs(&dense_terms)).unwrap());
            let free = qcore_rt::expectation(&circuit, &obs).unwrap();
            let want = qcore_rt::expectation(
                &circuit,
                &Observable::from_labels(&refs(&dense_terms)).unwrap(),
            )
            .unwrap();
            assert!((free - want).abs() <= TOL, "expectation, n = {n}");
        }
    }
}

#[test]
fn sparse_terms_estimate_like_dense_labels_per_seed() {
    let mut rng = SeededRng::new(7);
    let n = 4;
    let circuit = random_circuit(n, 16, true, &mut rng);
    let terms = random_sparse(n, 6, &mut rng);
    let sparse = Observable::from_sparse(n, &sparse_refs(&terms)).unwrap();
    let dense = Observable::from_labels(&refs(&dense_labels(n, &terms))).unwrap();
    let backends: Vec<(&str, Box<dyn Backend>)> = vec![
        ("statevector", Box::new(StateVectorBackend::default())),
        ("mps", Box::new(MpsBackend::default())),
        ("density_matrix", Box::new(DensityMatrixBackend::default())),
        ("stabilizer", Box::new(StabilizerBackend::default())),
    ];
    for (name, backend) in &backends {
        for seed in [0, 5] {
            let a = qcore_rt::estimate_on(backend.as_ref(), &circuit, &sparse, 200, seed).unwrap();
            let b = qcore_rt::estimate_on(backend.as_ref(), &circuit, &dense, 200, seed).unwrap();
            assert_eq!(a, b, "{name}, seed {seed}");
        }
    }
}

#[test]
fn sparse_terms_reach_wide_stabilizer_and_mps_sessions() {
    let n = 300;
    let mut ghz = Circuit::new(n, 0);
    ghz.h(0).unwrap();
    for q in 1..n {
        ghz.cx(q - 1, q).unwrap();
    }
    let mut s = Session::with_stabilizer(n, 3, None).unwrap();
    s.apply(&ghz).unwrap();
    let ends = [0, n - 1];
    let all: Vec<usize> = (0..n).rev().collect();
    let xs = "X".repeat(n);
    // ⟨Z_0 Z_{n-1}⟩ = 1, ⟨X…X⟩ = 1, ⟨Z_{n-1}⟩ = 0, ⟨Y_0 Y_1 X_2…⟩ = −1.
    let mut yy = String::from("YY");
    yy.push_str(&"X".repeat(n - 2));
    let order: Vec<usize> = (0..n).collect();
    let terms = [
        ("ZZ", &ends[..], 2.0),
        (xs.as_str(), &all[..], 0.5),
        ("Z", &[n - 1][..], 3.0),
        (yy.as_str(), &order[..], 0.25),
    ];
    assert_eq!(s.expectation_sparse(&terms).unwrap(), 2.25);
    let dense_zz: String = (0..n)
        .map(|i| if i == 0 || i == n - 1 { 'Z' } else { 'I' })
        .collect();
    assert_eq!(
        s.expectation_sparse(&[("ZZ", &ends[..], 1.0)]).unwrap(),
        s.expectation_labels(&[(dense_zz.as_str(), 1.0)]).unwrap()
    );
    // An MPS session contracts the same wide terms (#126).
    let mut mps = Session::with_mps(n, 3, MpsOptions::default(), None).unwrap();
    mps.apply(&ghz).unwrap();
    let got = mps.expectation_sparse(&terms).unwrap();
    assert!((got - 2.25).abs() < 1e-12, "MPS: {got}");
    assert_eq!(
        mps.expectation_sparse(&[("ZZ", &ends[..], 1.0)]).unwrap(),
        mps.expectation_labels(&[(dense_zz.as_str(), 1.0)]).unwrap()
    );
}

#[test]
fn bad_sparse_terms_are_errors() {
    for mut s in [
        Session::new(3, 0).unwrap(),
        Session::with_stabilizer(3, 0, None).unwrap(),
        Session::with_stabilizer(70, 0, None).unwrap(),
    ] {
        let n = s.num_qubits();
        let invalid = |e| Err(SimError::InvalidObservable(e));
        assert_eq!(
            s.expectation_sparse(&[("ZZ", &[0][..], 1.0)]),
            invalid(IrError::SparsePauliLengthMismatch {
                letters: 2,
                qubits: 1
            })
        );
        assert_eq!(
            s.expectation_sparse(&[("Z", &[n][..], 1.0)]),
            invalid(IrError::QubitOutOfRange {
                qubit: n,
                num_qubits: n
            })
        );
        assert_eq!(
            s.expectation_sparse(&[("ZX", &[1, 1][..], 1.0)]),
            invalid(IrError::DuplicatePauliQubit { qubit: 1 })
        );
        assert_eq!(
            s.expectation_sparse(&[("Q", &[0][..], 1.0)]),
            invalid(IrError::InvalidPauliLabel {
                label: "Q".to_owned()
            })
        );
        assert_eq!(
            s.expectation_sparse(&[("Z", &[0][..], f64::NAN)]),
            invalid(IrError::NonFiniteCoefficient)
        );
        assert_eq!(s.expectation_sparse(&[]), invalid(IrError::EmptyObservable));
        // The identity: no letters, no qubits.
        assert_eq!(s.expectation_sparse(&[("", &[][..], 1.5)]), Ok(1.5));
    }
}
