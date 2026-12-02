//! Unitary equivalence of the gate modifiers (`inv`, `pow`, `negctrl`) and affine
//! angle expressions against independent references, on the state vector.

use num_complex::Complex64;
use qcore_ir::{Circuit, Gate, Op};
use qcore_qasm::{parse, to_qasm3};
use qcore_sim::StateVector;

const TOL: f64 = 1e-12;

/// Column `k` of the circuit's unitary: its output on basis state `k`.
fn unitary(c: &Circuit) -> Vec<Vec<Complex64>> {
    let n = c.num_qubits();
    (0..1usize << n)
        .map(|k| {
            let mut run = Circuit::new(n, 0);
            for q in (0..n).filter(|q| k >> q & 1 == 1) {
                run.push(Op::Gate {
                    gate: Gate::X,
                    target: q,
                })
                .unwrap();
            }
            for op in c.ops() {
                run.push(op.clone()).unwrap();
            }
            StateVector::from_circuit(&run)
                .unwrap()
                .amplitudes()
                .to_vec()
        })
        .collect()
}

fn distance(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// A program with a three-qubit gate `blk` covering every invertible op kind.
fn circuit(body: &str, n: usize) -> Circuit {
    let src = format!(
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n\
         gate blk a, b, c {{\n  h a; t a; cx a, b; rx(0.7) b; cp(1.1) c, a;\n  \
         s c; swap b, c; ry(-0.4) a; rz(2.3) c; cz b, a; sdg b; tdg c; p(0.9) a; y c; x b;\n}}\n\
         qubit[{n}] q;\n{body}"
    );
    parse(&src).unwrap_or_else(|e| panic!("{body}: {e}"))
}

/// Both bodies (on `n` qubits) give the same unitary, global phase included.
fn assert_same(n: usize, got: &str, want: &str) {
    let (a, b) = (circuit(got, n), circuit(want, n));
    let d = distance(&unitary(&a), &unitary(&b));
    assert!(d < TOL, "{got:?} vs {want:?}: deviation {d:e}");
}

fn assert_identity(n: usize, body: &str) {
    let c = circuit(body, n);
    let d = distance(&unitary(&c), &unitary(&Circuit::new(n, 0)));
    assert!(d < TOL, "{body:?}: deviation from identity {d:e}");
}

/// The reference unitary `diag(phase(k))` as columns.
fn diagonal(n: usize, phase: impl Fn(usize) -> Complex64) -> Vec<Vec<Complex64>> {
    (0..1usize << n)
        .map(|k| {
            let mut col = vec![Complex64::new(0.0, 0.0); 1 << n];
            col[k] = phase(k);
            col
        })
        .collect()
}

#[test]
fn inv_undoes_the_body() {
    assert_identity(3, "blk q[0], q[1], q[2]; inv @ blk q[0], q[1], q[2];");
    assert_identity(3, "inv @ blk q[2], q[0], q[1]; blk q[2], q[0], q[1];");
    // Inverting twice is the body itself.
    assert_same(
        3,
        "inv @ inv @ blk q[1], q[2], q[0];",
        "blk q[1], q[2], q[0];",
    );
}

#[test]
fn inv_of_standard_gates_matches_the_adjoint() {
    assert_same(1, "inv @ s q[0];", "sdg q[0];");
    assert_same(1, "inv @ tdg q[0];", "t q[0];");
    assert_same(1, "inv @ rx(0.3) q[0];", "rx(-0.3) q[0];");
    assert_same(1, "inv @ p(1.2) q[0];", "p(-1.2) q[0];");
    assert_same(2, "inv @ cp(0.8) q[0], q[1];", "cp(-0.8) q[0], q[1];");
    assert_same(2, "inv @ ctrl @ p(0.8) q[0], q[1];", "cp(-0.8) q[0], q[1];");
}

#[test]
fn pow_is_repeated_application() {
    assert_same(
        3,
        "pow(3) @ blk q[0], q[1], q[2];",
        "blk q[0], q[1], q[2]; blk q[0], q[1], q[2]; blk q[0], q[1], q[2];",
    );
    assert_same(1, "pow(5) @ rz(0.3) q[0];", "rz(1.5) q[0];");
    assert_same(1, "pow(0) @ rz(0.3) q[0];", "");
    assert_same(
        3,
        "pow(-2) @ blk q[0], q[1], q[2];",
        "inv @ blk q[0], q[1], q[2]; inv @ blk q[0], q[1], q[2];",
    );
    assert_same(
        3,
        "pow(2) @ pow(3) @ inv @ blk q[0], q[1], q[2];",
        "pow(-6) @ blk q[0], q[1], q[2];",
    );
    assert_identity(
        3,
        "pow(4) @ blk q[0], q[1], q[2]; pow(-4) @ blk q[0], q[1], q[2];",
    );
}

#[test]
fn negctrl_matches_the_analytic_controlled_unitary() {
    let a = 0.83f64;
    let phase = Complex64::from_polar(1.0, a);
    let one = Complex64::new(1.0, 0.0);
    // q[0] is the control (must be 0), q[1] the target.
    let got = unitary(&circuit("negctrl @ p(0.83) q[0], q[1];", 2));
    let want = diagonal(2, |k| if k & 3 == 2 { phase } else { one });
    assert!(distance(&got, &want) < TOL);
    // Mixed polarities: q[0] must be 1, q[1] must be 0, phase when q[2] is 1.
    let got = unitary(&circuit("ctrl @ negctrl @ p(0.83) q[0], q[1], q[2];", 3));
    let want = diagonal(3, |k| if k & 7 == 0b101 { phase } else { one });
    assert!(distance(&got, &want) < TOL);
    // negctrl(2) @ z: -1 only on |001> (controls 0, target 1).
    let got = unitary(&circuit("negctrl(2) @ z q[0], q[1], q[2];", 3));
    let want = diagonal(3, |k| if k & 7 == 0b100 { -one } else { one });
    assert!(distance(&got, &want) < TOL);
    // negctrl @ x flips the target only when the control is 0.
    assert_same(
        2,
        "negctrl @ x q[0], q[1];",
        "x q[0]; cx q[0], q[1]; x q[0];",
    );
}

#[test]
fn modifier_order_does_not_matter() {
    let want = "pow(-2) @ blk q[0], q[1], q[2];";
    for src in [
        "inv @ pow(2) @ blk q[0], q[1], q[2];",
        "pow(2) @ inv @ blk q[0], q[1], q[2];",
        "pow(-1) @ pow(2) @ blk q[0], q[1], q[2];",
    ] {
        assert_same(3, src, want);
    }
    assert_same(
        3,
        "inv @ negctrl @ p(0.4) q[0], q[1];",
        "negctrl @ inv @ p(0.4) q[0], q[1];",
    );
    assert_same(
        3,
        "pow(3) @ negctrl @ p(0.4) q[2], q[1];",
        "negctrl @ p(1.2) q[2], q[1];",
    );
}

#[test]
fn affine_expressions_equal_their_values() {
    let c = parse(
        "input float[64] theta;\ninput float[64] phi;\nqubit[2] q;\n\
         rz(2*theta - pi/4) q[0];\nrx(theta + phi + 1) q[1];\n\
         gate g(a, b) x, y { ry(a - b/2 + 0.25) x; cp(2*a + 1) x, y; }\n\
         g(phi - theta, 3*theta) q[1], q[0];\ninv @ rz(theta - 3) q[1];\n\
         negctrl @ p(0.5*phi - theta + 2) q[0], q[1];\n",
    )
    .unwrap();
    let (theta, phi) = (0.37, -1.21);
    let bound = c.bind(&[theta, phi]).unwrap();
    let a = phi - theta;
    let b = 3.0 * theta;
    let direct = circuit(
        &format!(
            "rz({}) q[0]; rx({}) q[1]; ry({}) q[1]; cp({}) q[1], q[0]; rz({}) q[1]; \
             negctrl @ p({}) q[0], q[1];",
            2.0 * theta - std::f64::consts::FRAC_PI_4,
            theta + phi + 1.0,
            a - b / 2.0 + 0.25,
            2.0 * a + 1.0,
            -(theta - 3.0),
            0.5 * phi - theta + 2.0
        ),
        2,
    );
    let d = distance(&unitary(&bound), &unitary(&direct));
    assert!(d < TOL, "deviation {d:e}");
    // Export and re-parse keeps the lowered circuit.
    assert_eq!(parse(&to_qasm3(&c).unwrap()).unwrap(), c);
}

#[test]
fn modified_programs_round_trip_through_the_exporter() {
    for body in [
        "inv @ blk q[0], q[1], q[2];",
        "pow(-3) @ blk q[2], q[1], q[0];",
        "ctrl @ negctrl @ p(0.83) q[0], q[1], q[2];",
        "negctrl(2) @ z q[0], q[1], q[2]; negctrl @ x q[2], q[0];",
    ] {
        let c = circuit(body, 3);
        assert_eq!(parse(&to_qasm3(&c).unwrap()).unwrap(), c, "{body}");
    }
}
