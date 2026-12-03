//! Controlled forms of the standard gates, checked against dense reference matrices
//! written here in Qiskit's conventions (independent of the parser's lowering), and
//! exactly: a controlled gate makes the target's global phase a relative phase, so
//! no phase is removed before comparing.

use num_complex::Complex64;
use qcore_qasm::{parse, to_qasm3};
use qcore_sim::{DensityMatrix, MpsState, SeededRng, StabilizerState, StateVector};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};

const TOLERANCE: f64 = 1e-12;

type Mat2 = [[Complex64; 2]; 2];

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn e(phi: f64) -> Complex64 {
    Complex64::from_polar(1.0, phi)
}

/// The reference matrix of the one-qubit standard gate `name`.
fn matrix(name: &str, p: &[f64]) -> Mat2 {
    let (o, l) = (c(0.0, 0.0), c(1.0, 0.0));
    let r = FRAC_1_SQRT_2;
    match name {
        "id" => [[l, o], [o, l]],
        "x" => [[o, l], [l, o]],
        "y" => [[o, c(0.0, -1.0)], [c(0.0, 1.0), o]],
        "z" => [[l, o], [o, -l]],
        "h" => [[c(r, 0.0), c(r, 0.0)], [c(r, 0.0), c(-r, 0.0)]],
        "s" => [[l, o], [o, c(0.0, 1.0)]],
        "sdg" => [[l, o], [o, c(0.0, -1.0)]],
        "t" => [[l, o], [o, e(FRAC_PI_4)]],
        "tdg" => [[l, o], [o, e(-FRAC_PI_4)]],
        "sx" => [[c(0.5, 0.5), c(0.5, -0.5)], [c(0.5, -0.5), c(0.5, 0.5)]],
        "rx" => {
            let (cs, sn) = ((p[0] / 2.0).cos(), (p[0] / 2.0).sin());
            [[c(cs, 0.0), c(0.0, -sn)], [c(0.0, -sn), c(cs, 0.0)]]
        }
        "ry" => {
            let (cs, sn) = ((p[0] / 2.0).cos(), (p[0] / 2.0).sin());
            [[c(cs, 0.0), c(-sn, 0.0)], [c(sn, 0.0), c(cs, 0.0)]]
        }
        "rz" => [[e(-p[0] / 2.0), o], [o, e(p[0] / 2.0)]],
        "p" | "u1" => [[l, o], [o, e(p[0])]],
        // Qiskit's `u2(φ, λ) = U(π/2, φ, λ)` and `u3 = U`, with no extra global phase.
        "u2" => matrix("U", &[FRAC_PI_2, p[0], p[1]]),
        "u3" => matrix("U", p),
        "U" => {
            let (cs, sn) = ((p[0] / 2.0).cos(), (p[0] / 2.0).sin());
            [
                [c(cs, 0.0), -e(p[2]) * sn],
                [e(p[1]) * sn, e(p[1] + p[2]) * cs],
            ]
        }
        // cu(θ, φ, λ, γ) without its control: e^{iγ}·U(θ, φ, λ).
        "cu" => matrix("U", p).map(|row| row.map(|z| z * e(p[3]))),
        _ => panic!("no reference for {name}"),
    }
}

/// What a call does once its controls are satisfied.
enum Action {
    One(Mat2),
    Swap,
}

/// Applies `action` to `targets` of `state` where every `(qubit, wanted)` control holds.
fn apply(state: &mut [Complex64], controls: &[(usize, bool)], targets: &[usize], action: &Action) {
    let on = |i: usize| controls.iter().all(|&(q, want)| (i >> q & 1 == 1) == want);
    match action {
        Action::One(m) => {
            let bit = 1 << targets[0];
            for i in 0..state.len() {
                if i & bit == 0 && on(i) {
                    let (a, b) = (state[i], state[i | bit]);
                    state[i] = m[0][0] * a + m[0][1] * b;
                    state[i | bit] = m[1][0] * a + m[1][1] * b;
                }
            }
        }
        Action::Swap => {
            let (a, b) = (1 << targets[0], 1 << targets[1]);
            for i in 0..state.len() {
                if i & a != 0 && i & b == 0 && on(i) {
                    state.swap(i, i ^ a ^ b);
                }
            }
        }
    }
}

/// A state with every amplitude distinct and non-zero, so a wrong phase anywhere shows.
const PREP: &str = "ry(0.31) q[0];\nry(1.17) q[1];\nry(-0.83) q[2];\nry(2.05) q[3];\n\
                    rz(0.4) q[0];\nrz(-1.3) q[1];\nrz(0.9) q[2];\nrz(2.2) q[3];\n\
                    cx q[0], q[2];\ncx q[3], q[1];\nry(0.6) q[2];\nrz(0.7) q[1];\n";

fn program(body: &str) -> String {
    format!("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[4] q;\n{PREP}{body}")
}

fn state(src: &str) -> Vec<Complex64> {
    let circuit = parse(src).unwrap_or_else(|e| panic!("{src}\n{e}"));
    StateVector::from_circuit(&circuit)
        .unwrap()
        .amplitudes()
        .to_vec()
}

fn max_distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// One reference step: `(qubit, wanted)` controls, targets, action.
type Step<'a> = (&'a [(usize, bool)], &'a [usize], Action);

/// Checks `line` against the reference steps applied in order to the prepared state;
/// also checks that Q-Core's export parses back to the same circuit.
fn check_steps(line: &str, steps: &[Step]) {
    let src = program(line);
    let mut want = state(&program(""));
    for (controls, targets, action) in steps {
        apply(&mut want, controls, targets, action);
    }
    let got = state(&src);
    let d = max_distance(&got, &want);
    assert!(d < TOLERANCE, "{line}: deviation {d:e}");

    let circuit = parse(&src).unwrap();
    let text = to_qasm3(&circuit).unwrap();
    assert_eq!(parse(&text).unwrap(), circuit, "{line}\n{text}");
}

fn check(line: &str, controls: &[(usize, bool)], targets: &[usize], action: Action) {
    check_steps(line, &[(controls, targets, action)]);
}

const ONE_QUBIT: &[(&str, &[f64])] = &[
    ("id", &[]),
    ("x", &[]),
    ("y", &[]),
    ("z", &[]),
    ("h", &[]),
    ("s", &[]),
    ("sdg", &[]),
    ("t", &[]),
    ("tdg", &[]),
    ("sx", &[]),
    ("rx", &[0.73]),
    ("ry", &[-1.21]),
    ("rz", &[0.47]),
    ("p", &[0.91]),
    ("U", &[0.37, -0.82, 1.74]),
    ("u1", &[-0.58]),
    ("u2", &[0.66, -1.35]),
    ("u3", &[-1.12, 0.29, 2.04]),
];

fn call(name: &str, p: &[f64]) -> String {
    if p.is_empty() {
        name.to_string()
    } else {
        let list: Vec<String> = p.iter().map(|v| format!("{v}")).collect();
        format!("{name}({})", list.join(", "))
    }
}

#[test]
fn every_one_qubit_gate_with_controls_matches_its_matrix() {
    for &(name, p) in ONE_QUBIT {
        let m = || Action::One(matrix(name, p));
        let g = call(name, p);
        // Uncontrolled, up to nothing: the lowering keeps the global phase too.
        check(&format!("{g} q[2];"), &[], &[2], m());
        check(&format!("ctrl @ {g} q[3], q[1];"), &[(3, true)], &[1], m());
        check(
            &format!("ctrl(2) @ {g} q[0], q[3], q[2];"),
            &[(0, true), (3, true)],
            &[2],
            m(),
        );
        check(
            &format!("ctrl(3) @ {g} q[2], q[0], q[1], q[3];"),
            &[(2, true), (0, true), (1, true)],
            &[3],
            m(),
        );
        check(
            &format!("negctrl @ {g} q[1], q[0];"),
            &[(1, false)],
            &[0],
            m(),
        );
        check(
            &format!("ctrl @ negctrl(2) @ {g} q[3], q[2], q[0], q[1];"),
            &[(3, true), (2, false), (0, false)],
            &[1],
            m(),
        );
    }
}

#[test]
fn controlled_swap_and_standard_controlled_names_match() {
    let one = |name: &str, p: &[f64]| Action::One(matrix(name, p));
    check("swap q[1], q[3];", &[], &[1, 3], Action::Swap);
    check(
        "cswap q[2], q[0], q[3];",
        &[(2, true)],
        &[0, 3],
        Action::Swap,
    );
    check(
        "ctrl @ negctrl @ swap q[1], q[0], q[2], q[3];",
        &[(1, true), (0, false)],
        &[2, 3],
        Action::Swap,
    );
    check(
        "ctrl @ cswap q[3], q[1], q[0], q[2];",
        &[(3, true), (1, true)],
        &[0, 2],
        Action::Swap,
    );
    check(
        "ccx q[3], q[0], q[1];",
        &[(3, true), (0, true)],
        &[1],
        one("x", &[]),
    );
    check(
        "ctrl @ ccx q[2], q[3], q[0], q[1];",
        &[(2, true), (3, true), (0, true)],
        &[1],
        one("x", &[]),
    );
    check(
        "ctrl @ cx q[0], q[1], q[2];",
        &[(0, true), (1, true)],
        &[2],
        one("x", &[]),
    );
    check("ch q[1], q[2];", &[(1, true)], &[2], one("h", &[]));
    check("cy q[2], q[0];", &[(2, true)], &[0], one("y", &[]));
    check(
        "crx(0.61) q[0], q[3];",
        &[(0, true)],
        &[3],
        one("rx", &[0.61]),
    );
    check(
        "cry(-1.4) q[3], q[2];",
        &[(3, true)],
        &[2],
        one("ry", &[-1.4]),
    );
    check(
        "crz(2.3) q[1], q[0];",
        &[(1, true)],
        &[0],
        one("rz", &[2.3]),
    );
    check(
        "negctrl @ crz(2.3) q[2], q[1], q[0];",
        &[(2, false), (1, true)],
        &[0],
        one("rz", &[2.3]),
    );
    let cu = [0.37, -0.82, 1.74, 0.55];
    check(
        "cu(0.37, -0.82, 1.74, 0.55) q[2], q[1];",
        &[(2, true)],
        &[1],
        one("cu", &cu),
    );
    check(
        "ctrl @ cu(0.37, -0.82, 1.74, 0.55) q[0], q[2], q[1];",
        &[(0, true), (2, true)],
        &[1],
        one("cu", &cu),
    );
}

#[test]
fn inverse_power_parameters_and_defined_gates_under_ctrl() {
    let one = |name: &str, p: &[f64]| Action::One(matrix(name, p));
    // inv @ ctrl @ ry(θ) is ctrl @ ry(-θ); pow(2) @ ctrl(2) @ sx is ctrl(2) @ x.
    check(
        "inv @ ctrl @ ry(0.8) q[0], q[2];",
        &[(0, true)],
        &[2],
        one("ry", &[-0.8]),
    );
    check(
        "pow(2) @ ctrl(2) @ sx q[0], q[1], q[3];",
        &[(0, true), (1, true)],
        &[3],
        one("x", &[]),
    );
    check(
        "inv @ ctrl @ U(0.37, -0.82, 1.74) q[3], q[0];",
        &[(3, true)],
        &[0],
        one("U", &[-0.37, -1.74, 0.82]),
    );
    // The Qiskit `u` family under modifiers: the inverse of u1/u2/u3 is the matrix
    // inverse, and powers repeat the matrix.
    check(
        "inv @ ctrl @ u3(0.37, -0.82, 1.74) q[3], q[0];",
        &[(3, true)],
        &[0],
        one("U", &[-0.37, -1.74, 0.82]),
    );
    check(
        "inv @ negctrl @ u2(0.4, 0.9) q[1], q[2];",
        &[(1, false)],
        &[2],
        one("U", &[-FRAC_PI_2, -0.9, -0.4]),
    );
    check(
        "pow(3) @ ctrl @ u1(0.2) q[0], q[1];",
        &[(0, true)],
        &[1],
        one("p", &[0.6]),
    );
    check_steps(
        "gate g(a) t { u3(a, 0.1, 0.2) t; u1(a) t; }\nctrl @ g(0.5) q[2], q[3];",
        &[
            (&[(2, true)], &[3], one("u3", &[0.5, 0.1, 0.2])),
            (&[(2, true)], &[3], one("u1", &[0.5])),
        ],
    );
    // A defined gate under ctrl: every op of its body gets the controls.
    check_steps(
        "gate hy(a) u, v { h u; ry(a) v; cx v, u; }\nnegctrl @ hy(0.3) q[1], q[2], q[0];",
        &[
            (&[(1, false)], &[2], one("h", &[])),
            (&[(1, false)], &[0], one("ry", &[0.3])),
            (&[(1, false), (0, true)], &[2], one("x", &[])),
        ],
    );
}

#[test]
fn parameterised_controlled_rotations_bind() {
    // An affine angle under ctrl lowers term by term; binding gives the same state as
    // the constant angle.
    let src = format!(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] a;\ninput float[64] b;\n\
         qubit[4] q;\n{PREP}ctrl @ ry(2*a - b/2 + 0.1) q[1], q[3];\n\
         crx(a + b) q[3], q[0];\nctrl(2) @ U(a, b, -a) q[0], q[1], q[2];\n\
         cu(a, 0.2, b, a - b) q[2], q[0];\n"
    );
    let (a, b) = (0.43_f64, -1.27_f64);
    let template = parse(&src).unwrap();
    assert_eq!(template.num_params(), 2);
    let bound = template.bind(&[a, b]).unwrap();
    let constant = format!(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[4] q;\n{PREP}\
         ctrl @ ry({}) q[1], q[3];\ncrx({}) q[3], q[0];\nctrl(2) @ U({a}, {b}, {}) q[0], q[1], q[2];\n\
         cu({a}, 0.2, {b}, {}) q[2], q[0];\n",
        2.0 * a - b / 2.0 + 0.1,
        a + b,
        -a,
        a - b
    );
    let d = max_distance(
        StateVector::from_circuit(&bound).unwrap().amplitudes(),
        &state(&constant),
    );
    assert!(d < TOLERANCE, "deviation {d:e}");
    let text = to_qasm3(&template).unwrap();
    assert_eq!(parse(&text).unwrap(), template, "{text}");
}

/// The lowered ops run on every backend: Clifford controlled gates on the stabilizer
/// backend, non-Clifford ones rejected there; MPS and the density matrix agree with
/// the state vector.
#[test]
fn every_backend_runs_the_lowered_ops() {
    let clifford = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\n\
                    h q[0];\nh q[1];\ncy q[0], q[2];\nctrl @ z q[1], q[2];\n\
                    negctrl @ x q[2], q[0];\nctrl @ y q[1], q[0];\n";
    let mut rng = SeededRng::new(7);
    let mut stab = StabilizerState::zero(3);
    stab.run_circuit(&parse(clifford).unwrap(), &mut rng)
        .expect("single-controlled x, y, z are Clifford");
    for gate in [
        "ccx q[0], q[1], q[2];",
        "ch q[0], q[1];",
        "cswap q[0], q[1], q[2];",
    ] {
        let src = format!("OPENQASM 3.0;\nqubit[3] q;\n{gate}\n");
        let mut stab = StabilizerState::zero(3);
        assert!(
            stab.run_circuit(&parse(&src).unwrap(), &mut rng).is_err(),
            "{gate} is not Clifford"
        );
    }

    let src = program(
        "ccx q[0], q[3], q[1];\ncswap q[2], q[0], q[3];\nctrl(2) @ h q[1], q[3], q[0];\n\
         cu(0.3, 0.2, -0.4, 0.9) q[3], q[2];\nnegctrl @ ctrl @ ry(1.1) q[0], q[2], q[1];\n",
    );
    let circuit = parse(&src).unwrap();
    let want = state(&src);
    let mut mps = MpsState::zero(4);
    mps.run_circuit(&circuit, &mut rng).unwrap();
    let d = max_distance(&mps.amplitudes().unwrap(), &want);
    assert!(d < 1e-10, "MPS deviation {d:e}");
    let mut rho = DensityMatrix::from_circuit(&circuit).unwrap();
    let n = want.len();
    let m = rho.matrix();
    let d = (0..n * n)
        .map(|k| (m[k] - want[k / n] * want[k % n].conj()).norm())
        .fold(0.0, f64::max);
    assert!(d < 1e-10, "density matrix deviation {d:e}");
}

#[test]
fn reference_matrices_are_unitary_and_controlled_phase_is_visible() {
    // Guards the references themselves, and shows why the comparison keeps the
    // phase: ctrl @ rz(θ) and ctrl @ p(θ) differ only by the target's global phase.
    for &(name, p) in ONE_QUBIT {
        let m = matrix(name, p);
        for i in 0..2 {
            for j in 0..2 {
                let dot = m[0][i].conj() * m[0][j] + m[1][i].conj() * m[1][j];
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).norm() < TOLERANCE, "{name} not unitary");
            }
        }
    }
    let rz = state(&program("ctrl @ rz(1.0) q[0], q[1];"));
    let p = state(&program("ctrl @ p(1.0) q[0], q[1];"));
    assert!(max_distance(&rz, &p) > 1e-3);
}
