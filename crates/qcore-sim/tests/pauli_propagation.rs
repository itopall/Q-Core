//! Pauli propagation against answers known another way: the state vector on small
//! circuits, and on wide ones the stabilizer tableau, the free-fermion solution of the
//! transverse-field Ising chain, the matrix-product state and the observable's light cone.

use proptest::prelude::*;
use qcore_ir::{Circuit, Gate, IrError, Observable, Op, TimeUnit};
use qcore_sim::pauli_prop::{propagate, MAX_PHASE_QUBITS, MAX_QUBITS};
use qcore_sim::{
    MpsState, PauliPropagationOptions, RandomSource, SeededRng, SimError, StabilizerState,
    StateVector,
};
use std::f64::consts::PI;

const EXACT: PauliPropagationOptions = PauliPropagationOptions {
    min_coeff: 0.0,
    max_terms: usize::MAX,
};

fn cut(min_coeff: f64) -> PauliPropagationOptions {
    PauliPropagationOptions {
        min_coeff,
        ..PauliPropagationOptions::default()
    }
}

/// `letters` on `qubits`, `I` elsewhere.
fn label(n: usize, letters: &str, qubits: &[usize]) -> String {
    qcore_ir::sparse_label(n, letters, qubits).unwrap()
}

fn state_vector_value(c: &Circuit, terms: &[(&str, f64)]) -> f64 {
    let o = Observable::from_labels(terms).unwrap();
    StateVector::from_circuit(c)
        .unwrap()
        .expectation(&o)
        .unwrap()
}

const N: usize = 5;

/// Any unitary op on `N` qubits; special angles are as likely as generic ones.
fn op() -> impl Strategy<Value = Op> {
    let angle = prop_oneof![
        -7.0..7.0f64,
        (-8i32..=8).prop_map(|k| f64::from(k) * PI / 4.0),
    ];
    let qubits = Just((0..N).collect::<Vec<_>>()).prop_shuffle();
    (0..17usize, angle, qubits, 1..=N).prop_map(|(kind, a, q, k)| {
        let gate = |gate| Op::Gate { gate, target: q[0] };
        match kind {
            0 => gate(Gate::X),
            1 => gate(Gate::Y),
            2 => gate(Gate::Z),
            3 => gate(Gate::H),
            4 => gate(Gate::S),
            5 => gate(Gate::Sdg),
            6 => gate(Gate::T),
            7 => gate(Gate::Tdg),
            8 => gate(Gate::Rx(a.into())),
            9 => gate(Gate::Ry(a.into())),
            10 => gate(Gate::Rz(a.into())),
            11 => gate(Gate::Phase(a.into())),
            12 => Op::Cx {
                control: q[0],
                target: q[1],
            },
            13 => Op::Cz { a: q[0], b: q[1] },
            14 => Op::Swap { a: q[0], b: q[1] },
            _ => Op::Mcp {
                qubits: q[..k].to_vec(),
                lambda: a.into(),
            },
        }
    })
}

fn circuit(ops: Vec<Op>) -> Circuit {
    let mut c = Circuit::new(N, 0);
    for op in ops {
        c.push(op).unwrap();
    }
    c
}

fn observable() -> impl Strategy<Value = Vec<(String, f64)>> {
    proptest::collection::vec(("[IXYZ]{5}", -2.0..2.0f64), 1..5)
}

fn refs(terms: &[(String, f64)]) -> Vec<(&str, f64)> {
    terms.iter().map(|(l, c)| (l.as_str(), *c)).collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn without_a_cut_it_equals_the_state_vector(
        ops in proptest::collection::vec(op(), 0..40),
        terms in observable(),
    ) {
        let c = circuit(ops);
        let terms = refs(&terms);
        let p = propagate(&c, &terms, EXACT).unwrap();
        prop_assert!((p.value - state_vector_value(&c, &terms)).abs() < 1e-12);
        prop_assert_eq!((p.error_bound, p.dropped_terms), (0.0, 0));
        prop_assert!(p.peak_terms <= 1 << (2 * N));
    }

    /// The reported bound holds, for either way of cutting and for both together.
    #[test]
    fn the_error_never_exceeds_the_bound(
        ops in proptest::collection::vec(op(), 20..60),
        terms in observable(),
        min_coeff in prop_oneof![Just(0.0), 1e-3..0.5f64],
        max_terms in prop_oneof![Just(usize::MAX), 1..40usize],
    ) {
        let c = circuit(ops);
        let terms = refs(&terms);
        let options = PauliPropagationOptions { min_coeff, max_terms };
        let p = propagate(&c, &terms, options).unwrap();
        let error = (p.value - state_vector_value(&c, &terms)).abs();
        prop_assert!(error <= p.error_bound + 1e-12, "{error} > {}", p.error_bound);
        prop_assert!(p.peak_terms <= max_terms.max(terms.len()));
    }
}

#[test]
fn every_clifford_gate_agrees_with_the_tableau_on_300_qubits() {
    let n = 300;
    let mut rng = SeededRng::new(11);
    let mut pick = |k: usize| (rng.next_f64() * k as f64) as usize;
    let mut c = Circuit::new(n, 0);
    for _ in 0..6 * n {
        let a = pick(n);
        let b = (a + 1 + pick(n - 1)) % n;
        let quarter = pick(8) as f64 * PI / 2.0 - 2.0 * PI;
        match pick(14) {
            0 => c.h(a),
            1 => c.s(a),
            2 => c.gate(Gate::Sdg, a),
            3 => c.x(a),
            4 => c.y(a),
            5 => c.z(a),
            6 => c.rx(quarter, a),
            7 => c.ry(quarter, a),
            8 => c.rz(quarter, a),
            9 => c.p(quarter, a),
            10 => c.cz(a, b),
            11 => c.swap(a, b),
            12 => c.cp(PI, a, b),
            _ => c.cx(a, b),
        }
        .unwrap();
    }
    let mut tableau = StabilizerState::zero(n);
    tableau.run_circuit(&c, &mut SeededRng::new(0)).unwrap();

    // Random labels are almost never in the stabilizer group, so take products of the
    // group's own elements too: a Z string moved through the circuit has the value ±1.
    let mut nonzero = 0;
    for k in 0..40 {
        let mut letters = vec!['I'; n];
        for _ in 0..1 + k % 7 {
            letters[pick(n)] = ['X', 'Y', 'Z'][pick(3)];
        }
        let random: String = letters.into_iter().collect();
        let through = tableau_image(&c, pick(n));
        for label in [random, through] {
            let p = propagate(&c, &[(&label, 1.0)], EXACT).unwrap();
            assert_eq!(p.value, f64::from(tableau.expectation(&label).unwrap()));
            assert_eq!((p.rotations, p.error_bound), (0, 0.0));
            nonzero += usize::from(p.value != 0.0);
        }
    }
    assert!(nonzero >= 40, "{nonzero} values are not 0");
}

/// The label of `U Z_q U†` up to sign, `U` the Clifford circuit `c`: gate by gate, on
/// letters, with nothing shared with the crate.
fn tableau_image(c: &Circuit, q: usize) -> String {
    let n = c.num_qubits();
    let (mut x, mut z) = (vec![false; n], vec![false; n]);
    z[q] = true;
    let odd = |a: qcore_ir::Angle| (a.value().unwrap() / (PI / 2.0)).round() as i64 % 2 != 0;
    for op in c.ops() {
        match *op {
            Op::Gate { gate, target: t } => match gate {
                Gate::H => std::mem::swap(&mut x[t], &mut z[t]),
                Gate::S | Gate::Sdg => z[t] ^= x[t],
                Gate::Rz(a) | Gate::Phase(a) if odd(a) => z[t] ^= x[t],
                Gate::Rx(a) if odd(a) => x[t] ^= z[t],
                Gate::Ry(a) if odd(a) => std::mem::swap(&mut x[t], &mut z[t]),
                _ => {}
            },
            Op::Cx { control, target } => {
                x[target] ^= x[control];
                z[control] ^= z[target];
            }
            Op::Cz { a, b } => {
                z[a] ^= x[b];
                z[b] ^= x[a];
            }
            Op::Mcp { ref qubits, .. } => {
                let (a, b) = (qubits[0], qubits[1]);
                z[a] ^= x[b];
                z[b] ^= x[a];
            }
            Op::Swap { a, b } => {
                x.swap(a, b);
                z.swap(a, b);
            }
            _ => unreachable!("the circuit has no other op"),
        }
    }
    let letter = |q: usize| match (x[q], z[q]) {
        (false, false) => 'I',
        (true, false) => 'X',
        (false, true) => 'Z',
        (true, true) => 'Y',
    };
    (0..n).rev().map(letter).collect()
}

/// `steps` of `Rzz(a)` on neighbours, `Rx(b)` and `Rz(c)` on every qubit of a chain.
fn chain(n: usize, steps: usize, a: f64, b: f64, c: f64) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for _ in 0..steps {
        for q in 0..n - 1 {
            circuit.rzz(a, q, q + 1).unwrap();
        }
        for q in 0..n {
            circuit.rx(b, q).unwrap();
            if c != 0.0 {
                circuit.rz(c, q).unwrap();
            }
        }
    }
    circuit
}

/// `⟨X_m⟩` after [`chain`] with `c = 0` on |0…0⟩, by free fermions. With the Majorana
/// operators `a_j = X_0…X_{j−1} Z_j` and `b_j = X_0…X_{j−1} Y_j`, both generators are
/// pairs: `X_j = i a_j b_j` and `Z_j Z_{j+1} = i b_j a_{j+1}`, and a rotation about
/// `i g g'` turns `g → cos g + sin g'`, `g' → cos g' − sin g`. So `a_m` and `b_m` stay sums
/// of `2n` operators, and on |0…0⟩ only the pairs `i b_j a_{j+1}` have a value, 1.
fn free_fermion_x(n: usize, steps: usize, a: f64, b: f64, m: usize) -> f64 {
    let (at_a, at_b) = (|j: usize| 2 * j, |j: usize| 2 * j + 1);
    let evolve = |start: usize| {
        let mut v = vec![0.0; 2 * n];
        v[start] = 1.0;
        let mut turn = |g: usize, h: usize, theta: f64| {
            let (vg, vh) = (v[g], v[h]);
            v[g] = theta.cos() * vg - theta.sin() * vh;
            v[h] = theta.cos() * vh + theta.sin() * vg;
        };
        for _ in 0..steps {
            (0..n).for_each(|j| turn(at_a(j), at_b(j), b));
            (0..n - 1).for_each(|j| turn(at_b(j), at_a(j + 1), a));
        }
        v
    };
    let (va, vb) = (evolve(at_a(m)), evolve(at_b(m)));
    (0..n - 1)
        .map(|j| va[at_b(j)] * vb[at_a(j + 1)] - va[at_a(j + 1)] * vb[at_b(j)])
        .sum()
}

#[test]
fn free_fermion_chains_of_200_qubits_are_exact() {
    let n = 200;
    for (steps, a, b, m) in [(10, 0.2, 0.2, 100), (14, 0.9, -1.3, 71), (30, 0.4, 0.7, 3)] {
        let c = chain(n, steps, a, b, 0.0);
        let p = propagate(&c, &[(&label(n, "X", &[m]), 1.0)], EXACT).unwrap();
        let expected = free_fermion_x(n, steps, a, b, m);
        assert!(expected.abs() > 1e-3, "a reference near 0 tests little");
        assert!(
            (p.value - expected).abs() < 1e-12,
            "{} vs {expected}",
            p.value
        );
        assert_eq!(p.error_bound, 0.0);

        // With a cut the bound is not 0 and still holds.
        let p = propagate(&c, &[(&label(n, "X", &[m]), 1.0)], cut(1e-3)).unwrap();
        assert!(p.error_bound > 0.0);
        assert!((p.value - expected).abs() <= p.error_bound);
    }
}

#[test]
fn an_interacting_chain_of_130_qubits_agrees_with_the_matrix_product_state() {
    let n = 130;
    let c = chain(n, 6, 0.2, 0.18, 0.1);
    let mut mps = MpsState::zero(n);
    mps.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
    for (letters, qubits) in [("Z", vec![65]), ("ZZ", vec![63, 64]), ("XY", vec![64, 66])] {
        let label = label(n, letters, &qubits);
        let expected = mps.expectation_label(&label).unwrap();
        let p = propagate(&c, &[(&label, 1.0)], cut(1e-7)).unwrap();
        // The state's own cuts, at 1e-16 of the weight, leave about 1e-8.
        let error = (p.value - expected).abs();
        assert!(
            error <= p.error_bound + 1e-7,
            "{letters}: {error} > {}",
            p.error_bound
        );
        assert!(p.error_bound < 1e-2 && error < 1e-5, "{letters}: {p:?}");
    }
}

/// A grid of 11 × 11 qubits: too wide for a state vector and too entangled for MPS, but
/// after three layers only the 13 qubits within two couplings of the measured one matter.
#[test]
fn a_two_dimensional_circuit_agrees_with_the_state_vector_on_its_light_cone() {
    let side = 11usize;
    let centre = (5usize, 5usize);
    let distance = |q: usize| (q % side).abs_diff(centre.0) + (q / side).abs_diff(centre.1);
    let cone: Vec<usize> = (0..side * side).filter(|&q| distance(q) <= 2).collect();
    assert_eq!(cone.len(), 13);

    // `place` gives a qubit's index in the circuit to build, or None to leave it out.
    let build = |n: usize, place: &dyn Fn(usize) -> Option<usize>| {
        let mut c = Circuit::new(n, 0);
        for layer in 0..3 {
            for q in 0..side * side {
                let Some(p) = place(q) else { continue };
                let angle = 0.4 + 0.01 * (q % 17) as f64 + 0.3 * f64::from(layer);
                c.rx(angle, p).unwrap().rz(1.1 - angle, p).unwrap();
            }
            if layer == 2 {
                break;
            }
            for q in 0..side * side {
                for (in_grid, r) in [
                    (q % side + 1 < side, q + 1),
                    (q / side + 1 < side, q + side),
                ] {
                    if let (true, Some(a), Some(b)) = (in_grid, place(q), place(r)) {
                        c.rzz(0.7 + 0.02 * (q % 5) as f64, a, b).unwrap();
                    }
                }
            }
        }
        c
    };
    let q = centre.1 * side + centre.0;
    let wide = build(side * side, &Some);
    let small = build(cone.len(), &|q| cone.iter().position(|&c| c == q));
    for letter in ["X", "Y", "Z"] {
        let at = cone.iter().position(|&c| c == q).unwrap();
        let expected = state_vector_value(&small, &[(&label(cone.len(), letter, &[at]), 1.0)]);
        let p = propagate(&wide, &[(&label(121, letter, &[q]), 1.0)], EXACT).unwrap();
        assert!(expected.abs() > 1e-3);
        assert!((p.value - expected).abs() < 1e-12, "{letter}: {p:?}");
    }
}

/// `Ry(θ_j)` on every qubit, then one phase `λ` on `k` of them: with `p_j = sin²(θ_j / 2)`,
/// `⟨X⟩` of the first is `sin θ_0 · (1 − Π_{j>0} p_j · (1 − cos λ))`.
#[test]
fn wide_phase_gates_match_the_closed_form() {
    let n = 150;
    let qubits = [140, 3, 77, 64, 63, 128, 9];
    let theta = |j: usize| 1.9 + 0.1 * j as f64;
    for k in 1..=qubits.len() {
        for lambda in [0.8, PI, -2.5, 2.0 * PI] {
            let mut c = Circuit::new(n, 0);
            for (j, &q) in qubits.iter().enumerate() {
                c.ry(theta(j), q).unwrap();
            }
            c.mcp(lambda, &qubits[..k]).unwrap();
            let p = propagate(&c, &[(&label(n, "X", &qubits[..1]), 1.0)], EXACT).unwrap();
            let all_ones: f64 = (1..k).map(|j| (theta(j) / 2.0).sin().powi(2)).product();
            let expected = theta(0).sin() * (1.0 - all_ones * (1.0 - lambda.cos()));
            assert!((p.value - expected).abs() < 1e-13, "k = {k}, λ = {lambda}");
        }
    }
}

#[test]
fn an_angle_near_a_quarter_turn_is_not_rounded_to_it() {
    for offset in [1e-10, -3e-12] {
        let mut c = Circuit::new(1, 0);
        c.rx(PI / 2.0 + offset, 0).unwrap();
        let p = propagate(&c, &[("Z", 1.0)], EXACT).unwrap();
        // π/2 + offset is itself rounded, to about 2e-16.
        assert!((p.value + offset).abs() < 4e-16, "{}", p.value);
        assert_eq!(p.rotations, 1);
    }
}

/// T-like rotations everywhere, so that equal coefficients abound.
fn many_ties(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            c.rx(PI / 4.0, q).unwrap().t(q).unwrap();
        }
        for q in 0..n - 1 {
            c.cz(q, q + 1).unwrap();
        }
    }
    c
}

#[test]
fn the_term_limit_holds_and_the_largest_strings_stay() {
    let c = many_ties(100, 6);
    let z = label(100, "Z", &[50]);
    let run = |max_terms| {
        let options = PauliPropagationOptions {
            min_coeff: 0.0,
            max_terms,
        };
        propagate(&c, &[(&z, 1.0)], options).unwrap()
    };
    let exact = run(usize::MAX);
    assert_eq!(exact.dropped_terms, 0);
    // Below and above the size where the limit is found with a histogram.
    for max_terms in [1, 100, 5_000, 20_000] {
        let p = run(max_terms);
        assert_eq!(p.peak_terms, max_terms);
        assert!(p.dropped_terms > 0);
        assert!((p.value - exact.value).abs() <= p.error_bound);
    }
    assert!(run(20_000).error_bound < run(5_000).error_bound);

    // One rotation makes cos · Z and sin · Y; the limit keeps the larger. The second
    // rotation turns either back, so the value says which one stayed.
    let mut c = Circuit::new(1, 0);
    c.rx(0.3, 0).unwrap().rx(0.2, 0).unwrap();
    let one = PauliPropagationOptions {
        min_coeff: 0.0,
        max_terms: 1,
    };
    let p = propagate(&c, &[("Z", 1.0)], one).unwrap();
    assert!((p.value - 0.2f64.cos() * 0.3f64.cos()).abs() < 1e-15);
    assert!((p.error_bound - 0.2f64.sin()).abs() < 1e-15);
    assert_eq!((p.dropped_terms, p.peak_terms), (1, 1));

    // Of equal strings only as many go as the limit asks for.
    let n = 100;
    let labels: Vec<String> = (0..n).map(|q| label(n, "Z", &[q])).collect();
    let terms: Vec<(&str, f64)> = labels.iter().map(|l| (l.as_str(), 1.0)).collect();
    let mut c = Circuit::new(n, 0);
    // Turns no string by a visible amount, but the limit applies after each rotation.
    c.rx(1e-9, 0).unwrap();
    for max_terms in 1..n {
        let options = PauliPropagationOptions {
            min_coeff: 1e-6,
            max_terms,
        };
        let p = propagate(&c, &terms, options).unwrap();
        assert_eq!(p.dropped_terms, (n - max_terms) as u64, "limit {max_terms}");
    }
}

#[test]
fn the_thread_count_changes_no_bit() {
    let c = many_ties(100, 6);
    let z = label(100, "Z", &[50]);
    let options = PauliPropagationOptions {
        min_coeff: 1e-5,
        max_terms: 12_000,
    };
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let p = pool.install(|| propagate(&c, &[(&z, 1.0)], options).unwrap());
        (
            p.value.to_bits(),
            p.error_bound.to_bits(),
            p.dropped_terms,
            p.peak_terms,
        )
    };
    let one = run(1);
    assert!(one.3 == 12_000 && one.2 > 0);
    for threads in [2, 3, 5] {
        assert_eq!(run(threads), one, "{threads} threads");
    }
}

#[test]
fn the_report_says_when_its_bound_is_useless() {
    let mut c = Circuit::new(2, 0);
    c.rx(0.3, 0)
        .unwrap()
        .rz(0.4, 0)
        .unwrap()
        .rx(0.3, 0)
        .unwrap();
    let run = |terms: &[(&str, f64)], min_coeff| propagate(&c, terms, cut(min_coeff)).unwrap();
    let exact = run(&[("IZ", 1.0)], 0.0);
    assert!(exact.bound_is_informative() && exact.error_bound == 0.0);
    let cut_a_little = run(&[("IZ", 1.0)], 0.12);
    assert!(cut_a_little.bound_is_informative() && cut_a_little.error_bound > 0.0);
    // Everything is dropped: the value 0 is no answer, and the bound says so.
    let lost = run(&[("IZ", 1.0)], 2.0);
    assert_eq!((lost.value.to_bits(), lost.peak_terms), (0, 1));
    assert!(!lost.bound_is_informative());

    // Equal strings merge before the norm is taken; a coefficient no rotation touches is
    // kept however small it is.
    let merged = run(&[("ZI", 1e-9), ("II", 0.75), ("II", -0.25)], 0.1);
    assert_eq!(merged.value, 0.5 + 1e-9);
    assert_eq!(merged.observable_norm, 0.5 + 1e-9);
    assert_eq!(merged.error_bound, 0.0);
}

#[test]
fn what_it_does_not_take_is_an_error() {
    let c = Circuit::new(2, 1);
    let run = |c: &Circuit, terms: &[(&str, f64)]| propagate(c, terms, EXACT);
    for (min_coeff, max_terms) in [(-1.0, 1), (f64::NAN, 1), (f64::INFINITY, 1), (0.0, 0)] {
        let options = PauliPropagationOptions {
            min_coeff,
            max_terms,
        };
        assert_eq!(
            propagate(&c, &[("ZZ", 1.0)], options),
            Err(SimError::InvalidPropagationOptions)
        );
    }
    let invalid = |e| Err(SimError::InvalidObservable(e));
    assert_eq!(run(&c, &[]), invalid(IrError::EmptyObservable));
    assert_eq!(
        run(&c, &[("ZA", 1.0)]),
        invalid(IrError::InvalidPauliLabel { label: "ZA".into() })
    );
    assert_eq!(
        run(&c, &[("ZZ", f64::NAN)]),
        invalid(IrError::NonFiniteCoefficient)
    );
    assert_eq!(
        run(&c, &[("ZZ", 1.0), ("Z", 1.0)]),
        invalid(IrError::PauliSizeMismatch {
            expected: 2,
            got: 1
        })
    );
    assert_eq!(
        run(&c, &[("ZZZ", 1.0)]),
        Err(SimError::ObservableSizeMismatch {
            state: 2,
            observable: 3
        })
    );
    let mut measured = c.clone();
    measured.measure(0, 0).unwrap();
    assert_eq!(
        run(&measured, &[("ZZ", 1.0)]),
        Err(SimError::NonUnitaryCircuit)
    );
    let mut parametric = c.clone();
    parametric.rx(qcore_ir::Angle::param(0), 0).unwrap();
    assert_eq!(
        run(&parametric, &[("ZZ", 1.0)]),
        Err(SimError::UnboundParameters { count: 1 })
    );
    let wide = Circuit::new(MAX_QUBITS + 1, 0);
    assert_eq!(
        run(&wide, &[("Z", 1.0)]),
        Err(SimError::TooManyQubits {
            requested: MAX_QUBITS + 1,
            max: MAX_QUBITS
        })
    );
    let k = MAX_PHASE_QUBITS + 1;
    let mut phase = Circuit::new(k, 0);
    phase.mcz(&(0..k).collect::<Vec<_>>()).unwrap();
    assert_eq!(
        run(&phase, &[(&"Z".repeat(k), 1.0)]),
        Err(SimError::PhaseTooWide {
            qubits: k,
            max: MAX_PHASE_QUBITS
        })
    );
}

#[test]
fn idle_ops_and_edge_widths() {
    let empty = Circuit::new(0, 0);
    assert_eq!(propagate(&empty, &[("", 0.3)], EXACT).unwrap().value, 0.3);
    // The first and last qubit of every storage width, and the widest circuit.
    for n in [1, 64, 65, 128, 129, 200, 256, 500, 1000, 3000, MAX_QUBITS] {
        let mut c = Circuit::new(n, 0);
        c.delay(1.0, TimeUnit::Ns, 0).unwrap().barrier().unwrap();
        c.id(0).unwrap().rx(0.7, n - 1).unwrap();
        if n > 1 {
            c.cx(n - 1, 0).unwrap();
        }
        let p = propagate(&c, &[(&label(n, "Z", &[0]), 1.0)], EXACT).unwrap();
        assert!((p.value - 0.7f64.cos()).abs() < 1e-15, "{n} qubits");
    }
}
