//! OpenQASM 3 subset parser and exporter for Q-Core circuits.
//!
//! The subset is what `qiskit.qasm3.dumps` emits for Q-Core's gate set:
//! `OPENQASM 3[.x];`, `include "stdgates.inc";`, `qubit`/`bit` and `qreg`/`creg`
//! declarations (laid out in declaration order) or physical qubits `$k`, the gates
//! of `stdgates.inc` (`id x y z h s sdg t tdg sx rx ry rz p u1 u2 u3 cx
//! cy cz ch cp crx cry crz cu ccx swap cswap`, plus `phase`, `cphase`, `CX`) and the
//! built-in `U`, both `measure` forms, `reset`, `barrier`, and register broadcast.
//! Angles are expressions over numbers, `pi`, `tau`, `euler`, `+ - * /` and
//! parentheses.
//!
//! On top of that:
//! - `input float[64] name;` declares parameter `k` (declaration order); an angle may
//!   be an affine form of the parameters (`2*theta - pi/4`, `a + b`), which lowers to
//!   one gate per term because rotations and phases add;
//! - `gate name(params) qubits { ... }` definitions are inlined at each call; a body
//!   may call standard gates and gates defined before it;
//! - `ctrl @` / `ctrl(n) @` apply to every standard gate and to defined gates; a
//!   controlled one-qubit gate lowers exactly to one-qubit gates around
//!   multi-controlled phases (one control keeps `cx`/`cz`), so Qiskit's `mcphase`
//!   and `mcx` definitions parse as written;
//! - `negctrl @`, `inv @` and `pow(k) @` (constant integer `k`; negative is an inverse)
//!   lower to existing ops: X gates around the control, the reversed body with
//!   angles negated, the body repeated;
//! - `delay[<number><unit>] qubits;` (units `dt`, `ns`, `us`/`µs`, `ms`, `s`; every
//!   qubit declared so far without operands) becomes one `Op::Delay` per qubit;
//!   `to_qasm3` writes it back as Qiskit does (`delay[100.0ns] q[0];`, `delay[20dt]`);
//! - classical control flow as Qiskit writes it: `if … else`, `while`, `for int _ in
//!   [a:b]` / `[a:s:b]` (inclusive end; the loop variable may appear only in gate
//!   angles, as an affine form `a*i + b` over the loop variables and parameters (M21)),
//!   `break`, `continue`, and `int x;` … `x = c;` `switch (x) { case … default … }`;
//! - classical variables and expressions (M15): `bool b;` and `uint[n] u;` (with an
//!   initial value, or Qiskit's declare-then-assign form), assignments to a variable,
//!   a clbit `c[i]` or a register `c`, expressions over clbits, registers, variables
//!   and integer literals with OpenQASM's operator precedence (`! ~`, `* /`, `+ -`,
//!   `<< >>`, `< <= > >=`, `== !=`, `&`, `^`, `|`, `&&`, `||`) and the casts `bool(e)`
//!   and `uint[n](e)`, used as `if` / `while` conditions and `switch` values;
//! - float variables and bit access (M21, `docs/classical-extensions.md`): `float[64] x;`
//!   with float literals as Python's `repr` writes them (`1.5`, `1e-05`), unary minus
//!   on a float, the cast `float[64](e)`, and `u[k]` / `c[k]` reads and `u[k] = e;`
//!   stores of one bit, `k` any `uint` expression.
//!
//! Everything else (`input` variables other than `float[64]`, angle variables,
//! `duration`/`stretch` values, non-integer powers) is rejected with a line and
//! column.

mod export;
mod lexer;
mod parser;

pub use export::to_qasm3;
pub use parser::parse;

use std::fmt;

/// A parse failure at a 1-based line and column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl ParseError {
    pub(crate) fn new(line: usize, col: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            col,
            message: message.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {}, column {}: {}",
            self.line, self.col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

/// A circuit that cannot be written in the supported subset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportError {
    pub message: String,
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ExportError {}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_ir::{Angle, Circuit, Gate, Op};
    use std::f64::consts::PI;

    /// Verbatim output of `qiskit.qasm3.dumps` (Qiskit 2.6.2) for a three-register circuit.
    const QISKIT_SAMPLE: &str = r#"OPENQASM 3.0;
include "stdgates.inc";
bit[3] c;
qubit[2] a;
qubit[1] b;
h a[0];
rz(pi/2) a[1];
rx(0.123456789) b[0];
cp(-pi/4) a[0], b[0];
p(2.5) a[1];
sdg a[0];
tdg a[1];
swap a[0], b[0];
cz a[1], b[0];
barrier a[0], a[1], b[0];
reset a[1];
id a[0];
y b[0];
c[0] = measure a[0];
c[1] = measure a[1];
c[2] = measure b[0];
"#;

    #[test]
    fn parses_qiskit_output_with_registers_in_declaration_order() {
        let c = parse(QISKIT_SAMPLE).unwrap();
        assert_eq!((c.num_qubits(), c.num_clbits()), (3, 3));
        let ops = c.ops();
        assert_eq!(ops.len(), 16);
        assert_eq!(
            ops[0],
            Op::Gate {
                gate: Gate::H,
                target: 0
            }
        );
        assert_eq!(
            ops[1],
            Op::Gate {
                gate: Gate::Rz(Angle::Value(PI / 2.0)),
                target: 1
            }
        );
        // b[0] is qubit 2: declared after a[0], a[1].
        assert_eq!(
            ops[2],
            Op::Gate {
                gate: Gate::Rx(Angle::Value(0.123456789)),
                target: 2
            }
        );
        assert_eq!(
            ops[3],
            Op::Mcp {
                qubits: vec![0, 2],
                lambda: Angle::Value(-PI / 4.0)
            }
        );
        assert_eq!(
            ops[4],
            Op::Gate {
                gate: Gate::Phase(Angle::Value(2.5)),
                target: 1
            }
        );
        assert_eq!(ops[9], Op::Barrier);
        assert_eq!(ops[10], Op::Reset { qubit: 1 });
        assert_eq!(ops[15], Op::Measure { qubit: 2, clbit: 2 });
    }

    #[test]
    fn expressions_constants_and_broadcast() {
        let src = "OPENQASM 3;\nqubit[3] q; bit[3] c;\n\
                   rz(-(pi + tau) / 3 * 2) q[0];\nry(2*π - 1.5e-1) q[1];\nh q;\nmeasure q -> c;\n\
                   cx q[0], q;";
        // `cx q[0], q` broadcasts q[0] against every qubit, including itself.
        let e = parse(src).unwrap_err();
        assert!(e.message.contains("used twice"), "{e}");
        assert_eq!(e.line, 7);

        let ok = parse(&src.replace("cx q[0], q;", "")).unwrap();
        assert_eq!(
            ok.ops()[0].angle(),
            Some(Angle::Value(-(PI + 2.0 * PI) / 3.0 * 2.0))
        );
        assert_eq!(ok.ops()[1].angle(), Some(Angle::Value(2.0 * PI - 0.15)));
        assert_eq!(ok.ops().len(), 2 + 3 + 3);
        assert_eq!(ok.ops()[7], Op::Measure { qubit: 2, clbit: 2 });
    }

    #[test]
    fn delays_take_literal_durations_on_each_listed_qubit() {
        use qcore_ir::{Duration, TimeUnit};
        let src = "OPENQASM 3.0;\nqubit[2] q;\nqubit[1] r;\n\
                   delay[100.0ns] q[0];\ndelay[20dt] q, r;\ndelay[1.5µs];\n\
                   delay[2e-3s] r[0];\ndelay[0us] q[1];";
        let c = parse(src).unwrap();
        let delay = |qubit, value, unit| Op::Delay {
            qubit,
            duration: Duration::new(value, unit),
        };
        assert_eq!(
            c.ops(),
            [
                delay(0, 100.0, TimeUnit::Ns),
                delay(0, 20.0, TimeUnit::Dt),
                delay(1, 20.0, TimeUnit::Dt),
                delay(2, 20.0, TimeUnit::Dt),
                delay(0, 1.5, TimeUnit::Us),
                delay(1, 1.5, TimeUnit::Us),
                delay(2, 1.5, TimeUnit::Us),
                delay(2, 2e-3, TimeUnit::S),
                delay(1, 0.0, TimeUnit::Us),
            ]
        );
        let text = to_qasm3(&c).unwrap();
        assert!(
            text.contains("delay[100.0ns] q[0];\ndelay[20dt] q[0];"),
            "{text}"
        );
        assert_eq!(parse(&text).unwrap(), c);

        for (body, needle) in [
            ("delay[100ps] q[0];", "unknown duration unit `ps`"),
            ("delay[d] q[0];", "duration literal"),
            ("delay[2.5dt] q[0];", "integer in dt"),
            ("delay[10ns] q[0], q;", "listed twice"),
            ("duration d = 10ns;", "`duration` is not supported"),
            ("stretch s;", "`stretch` is not supported"),
        ] {
            let e = parse(&format!("qubit[2] q;\n{body}")).unwrap_err();
            assert_eq!(e.line, 2, "{body} → {e}");
            assert!(e.message.contains(needle), "{body} → {e}");
        }
    }

    #[test]
    fn rejects_everything_outside_the_subset_with_positions() {
        let cases = [
            ("OPENQASM 2.0;", 1, "only OpenQASM 3"),
            (
                "qubit[1] q;\ninclude \"qelib1.inc\";",
                2,
                "only stdgates.inc",
            ),
            ("qubit[1] q;\nu4(0, pi) q[0];", 2, "unknown gate"),
            (
                "qubit[1] q;\nrz(theta) q[0];",
                2,
                "unknown parameter or constant `theta`",
            ),
            (
                "qubit[1] q;\nfloat[32] x = 0.5;",
                2,
                "the only float width is 64",
            ),
            ("qubit[1] q;\nx q[1];", 2, "out of range"),
            ("qubit[1] q;\nx r[0];", 2, "undeclared register"),
            ("qubit[1] q;\nrz(1/0) q[0];", 2, "division by zero"),
            ("qubit[1] q;\nrx q[0];", 2, "takes 1 parameter"),
            ("qubit[2] q;\ncx q[0];", 2, "acts on 2 qubit"),
            ("qubit[2] q; bit[1] c;\nmeasure q -> c;", 2, "as many bits"),
            ("qubit[1] q;\nqubit[1] q;", 2, "already declared"),
            ("qubit[1] q;\nx q[0]", 2, "expected `;`"),
            ("qubit[1] q;\nOPENQASM 3;", 2, "first statement"),
        ];
        for (src, line, needle) in cases {
            let e = parse(src).unwrap_err();
            assert_eq!(e.line, line, "{src:?} → {e}");
            assert!(e.message.contains(needle), "{src:?} → {e}");
        }
    }

    #[test]
    fn export_round_trips_and_reports_unsupported_ops() {
        let mut c = Circuit::new(3, 2);
        c.h(0)
            .unwrap()
            .rx(0.1 + 0.2, 1)
            .unwrap()
            .cp(-1e-7, 0, 2)
            .unwrap();
        c.p(PI, 1)
            .unwrap()
            .swap(0, 1)
            .unwrap()
            .barrier()
            .unwrap()
            .reset(2)
            .unwrap();
        c.measure(0, 1).unwrap().measure(1, 0).unwrap();
        let text = to_qasm3(&c).unwrap();
        assert_eq!(parse(&text).unwrap(), c);

        let mut big = Circuit::new(4, 0);
        big.mcz(&[2, 0, 3])
            .unwrap()
            .mcp(-0.25, &[0, 1, 2, 3])
            .unwrap();
        let text = to_qasm3(&big).unwrap();
        assert!(
            text.contains("ctrl(2) @ p(3.141592653589793) q[2], q[0], q[3];"),
            "{text}"
        );
        assert!(text.contains("ctrl(3) @ p(-0.25) q[0], q[1], q[2], q[3];"));
        assert_eq!(parse(&text).unwrap(), big);
    }

    #[test]
    fn unbound_circuits_export_input_declarations() {
        let mut c = Circuit::new(2, 0);
        c.rz(Angle::param(2), 0)
            .unwrap()
            .rx(Angle::param(0).scaled(-0.5), 1)
            .unwrap()
            .cp(Angle::param(2).scaled(3.0), 0, 1)
            .unwrap();
        c.mcp(Angle::param(0).scaled(1e-300), &[0, 1]).unwrap();
        let text = to_qasm3(&c).unwrap();
        // Unused index 1 is declared too, so indices survive the round trip.
        assert!(text.contains(
            "input float[64] p0;\ninput float[64] p1;\ninput float[64] p2;\nqubit[2] q;\n"
        ));
        assert!(text.contains("rz(p2) q[0];\nrx(-0.5*p0) q[1];\ncp(3.0*p2) q[0], q[1];"));
        let back = parse(&text).unwrap();
        assert_eq!(back, c);
        assert_eq!(back.num_params(), 3);
    }

    #[test]
    fn inputs_become_parameters_in_declaration_order() {
        let src = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] theta;\n\
                   input float[64] _v_0_;\ninput float γ;\nqubit[2] q;\n\
                   rz(γ) q[0];\nrx(2*theta) q[1];\ncp(-theta/2) q[0], q[1];\n\
                   p((-0.5)*_v_0_) q[1];\nry(theta*3 - theta + 0) q[0];\nrz(pi/2) q[1];\n";
        let c = parse(src).unwrap();
        let angles: Vec<Angle> = c.ops().iter().filter_map(Op::angle).collect();
        let param = |index, coeff| Angle::Param { index, coeff };
        assert_eq!(
            angles,
            vec![
                param(2, 1.0),
                param(0, 2.0),
                param(0, -0.5),
                param(1, -0.5),
                param(0, 2.0),
                Angle::Value(PI / 2.0),
            ]
        );
        assert_eq!(c.num_params(), 3);

        let cases = [
            (
                "input float[64] w;\nqubit q;\nrz(w*w) q;",
                3,
                5,
                "constant multiple",
            ),
            (
                "input float[64] w;\nqubit q;\nrz(1/w) q;",
                3,
                5,
                "constant multiple",
            ),
            ("input int[64] w;", 1, 7, "only `input float[64]`"),
            ("input float[32] w;", 1, 7, "only `input float[64]`"),
            (
                "input float[64] w;\ninput float[64] w;",
                2,
                17,
                "already declared",
            ),
            ("input float[64] pi;", 1, 17, "already declared"),
            ("input float[64] t;", 1, 17, "already declared"),
            ("qubit[1] q;\ninput float[64] q;", 2, 17, "already declared"),
        ];
        for (src, line, col, needle) in cases {
            let e = parse(src).unwrap_err();
            assert_eq!((e.line, e.col), (line, col), "{src:?} → {e}");
            assert!(e.message.contains(needle), "{src:?} → {e}");
        }
    }

    #[test]
    fn affine_angles_lower_to_one_gate_per_term() {
        let src = "input float[64] a;\ninput float[64] b;\nqubit[2] q;\n\
                   rz(2*a - pi/4) q[0];\nrx(a + b - a/2) q[1];\np(1 + 0*a - 1) q[0];\n\
                   gate g(x) t { ry(x + 1) t; }\ng(-b) q[1];\nry(a - a + 0) q[0];\n";
        let c = parse(src).unwrap();
        let param = |index, coeff| Angle::Param { index, coeff };
        let angles: Vec<Angle> = c.ops().iter().filter_map(Op::angle).collect();
        assert_eq!(
            angles,
            vec![
                param(0, 2.0),
                Angle::Value(-PI / 4.0),
                param(0, 0.5),
                param(1, 1.0),
                param(0, 0.0),
                param(1, -1.0),
                Angle::Value(1.0),
                param(0, 0.0),
            ]
        );
        // A purely constant form stays a single op, zero included.
        let c = parse("qubit q;\nrz(1 - 1) q;").unwrap();
        assert_eq!(c.ops().len(), 1);
    }

    #[test]
    fn inv_reverses_and_inverts() {
        let c = parse(
            "qubit[2] q;\ninv @ s q[0];\ninv @ tdg q[0];\ninv @ rz(pi/3) q[1];\n\
                       gate g a, b { h a; t a; cx a, b; cp(0.5) b, a; }\ninv @ g q[0], q[1];",
        )
        .unwrap();
        let g = |gate, target| Op::Gate { gate, target };
        assert_eq!(
            c.ops(),
            &[
                g(Gate::Sdg, 0),
                g(Gate::T, 0),
                g(Gate::Rz(Angle::Value(-PI / 3.0)), 1),
                Op::Mcp {
                    qubits: vec![1, 0],
                    lambda: Angle::Value(-0.5)
                },
                Op::Cx {
                    control: 0,
                    target: 1
                },
                g(Gate::Tdg, 0),
                g(Gate::H, 0),
            ]
        );
    }

    #[test]
    fn inv_negates_parameter_coefficients() {
        let c = parse("input float[64] w;\nqubit q;\ninv @ rx(2*w + 1) q;").unwrap();
        let angles: Vec<Angle> = c.ops().iter().filter_map(Op::angle).collect();
        // The sum's terms are reversed and each negated.
        assert_eq!(
            angles,
            vec![
                Angle::Value(-1.0),
                Angle::Param {
                    index: 0,
                    coeff: -2.0
                }
            ]
        );
    }

    #[test]
    fn pow_repeats_and_negative_powers_invert() {
        let c = parse(
            "qubit[2] q;\npow(3) @ s q[0];\npow(-2) @ t q[1];\npow(0) @ x q[0];\n\
                       pow(2) @ inv @ pow(-1) @ h q[0];",
        )
        .unwrap();
        let g = |gate, target| Op::Gate { gate, target };
        let mut want = vec![g(Gate::S, 0); 3];
        want.extend([g(Gate::Tdg, 1), g(Gate::Tdg, 1)]);
        want.extend([g(Gate::H, 0), g(Gate::H, 0)]);
        assert_eq!(c.ops(), &want[..]);
    }

    #[test]
    fn negctrl_wraps_negated_controls_in_x() {
        let c = parse(
            "qubit[3] q;\nctrl @ negctrl @ p(0.5) q[0], q[1], q[2];\n\
                       negctrl @ x q[0], q[1];",
        )
        .unwrap();
        let x = |target| Op::Gate {
            gate: Gate::X,
            target,
        };
        assert_eq!(
            c.ops(),
            &[
                x(1),
                Op::Mcp {
                    qubits: vec![0, 1, 2],
                    lambda: Angle::Value(0.5)
                },
                x(1),
                x(0),
                Op::Cx {
                    control: 0,
                    target: 1
                },
                x(0),
            ]
        );
    }

    #[test]
    fn modifiers_broadcast_over_registers() {
        let c = parse("qubit[2] a;\nqubit[2] b;\nnegctrl @ z a, b;").unwrap();
        assert_eq!(c.ops().len(), 6);
        assert_eq!(parse(&to_qasm3(&c).unwrap()).unwrap(), c);
    }

    #[test]
    fn gate_definitions_are_inlined_at_each_call() {
        // Shape of `qiskit.qasm3.dumps` for custom gates, plus nesting and broadcast.
        // The gate parameter `b` shadows the input `b` inside `pair`.
        let src = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\ninput float[64] b;\n\
                   gate bell _gate_q_0, _gate_q_1 {\n  h _gate_q_0;\n  cx _gate_q_0, _gate_q_1;\n}\n\
                   gate pair(b, c) x, y {\n  ry(b) x;\n  bell y, x;\n  rz(c/2 * b) y;\n}\n\
                   qubit[2] q;\nqubit[2] r;\npair(-b, 0.5) q[1], r[0];\nbell q, r;\n";
        let c = parse(src).unwrap();
        let g = |gate, target| Op::Gate { gate, target };
        let minus_b = Angle::param(0).scaled(-1.0);
        assert_eq!(
            c.ops(),
            &[
                g(Gate::Ry(minus_b), 1),
                g(Gate::H, 2),
                Op::Cx {
                    control: 2,
                    target: 1
                },
                g(Gate::Rz(minus_b.scaled(0.25)), 2),
                // `bell q, r` broadcasts: bell(q[0], r[0]), then bell(q[1], r[1]).
                g(Gate::H, 0),
                Op::Cx {
                    control: 0,
                    target: 2
                },
                g(Gate::H, 1),
                Op::Cx {
                    control: 1,
                    target: 3
                },
            ]
        );
    }

    #[test]
    fn gate_definition_errors_have_positions() {
        let cases = [
            // A body sees only gates defined before it, so recursion is impossible.
            (
                "qubit q;\ngate g a { g a; }\ng q;",
                2,
                12,
                "not a gate call",
            ),
            (
                "qubit q;\ngate f a { g a; }\ngate g a { x a; }\nf q;",
                2,
                12,
                "not a gate call",
            ),
            // Globals other than constants are invisible in a body.
            (
                "input float[64] w;\nqubit q;\ngate g a { rz(w) a; }\ng q;",
                3,
                15,
                "unknown name `w`",
            ),
            (
                "qubit q;\ngate g a { rz(pi) b; }\ng q;",
                2,
                19,
                "qubit argument",
            ),
            (
                "qubit q;\nbit c;\ngate g a { measure a -> c; }\ng q;",
                3,
                12,
                "not a gate call",
            ),
            (
                "qubit[2] q;\ngate g a, b { cx a, b; }\ng q[1], q[1];",
                3,
                1,
                "used twice",
            ),
            // An invalid op from a body is reported at the outermost call.
            (
                "qubit[2] q;\ngate g a, b { cx a, a; }\ngate f a, b { g a, b; }\nf q[0], q[1];",
                4,
                1,
                "used twice",
            ),
            (
                "qubit[2] q;\ngate g a, b { cx a, b; }\ngate f a, b { g a, a; }\nf q[0], q[1];",
                3,
                15,
                "used twice in one gate call",
            ),
            (
                "qubit q;\ngate g(w) a { rz(w) a; }\ng q;",
                3,
                1,
                "takes 1 parameter",
            ),
            (
                "qubit q;\ngate g a, b { x a; }\ng q;",
                3,
                1,
                "acts on 2 qubit",
            ),
            ("qubit q;\ngate g(w, w) a { x a; }", 2, 11, "used twice"),
            ("qubit q;\ngate g a { x a;", 2, 10, "unterminated"),
            ("qubit q;\ngate x a { y a; }", 2, 6, "already defined"),
            ("qubit q;\ngate q a { y a; }", 2, 6, "already defined"),
            (
                "qubit q;\ngate g a { y a; }\ngate g a { y a; }",
                3,
                6,
                "already defined",
            ),
        ];
        for (src, line, col, needle) in cases {
            let e = parse(src).unwrap_err();
            assert!(e.message.contains(needle), "{src:?} → {e}");
            assert_eq!((e.line, e.col), (line, col), "{src:?} → {e}");
        }
    }

    #[test]
    fn ctrl_modifiers_map_to_controlled_ops() {
        let src = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[4] q;\n\
                   ctrl(3) @ p(pi) q[0], q[1], q[2], q[3];\nctrl @ phase(0.5) q[2], q[1];\n\
                   ctrl @ ctrl @ cp(-0.25) q[3], q[0], q[1], q[2];\nctrl @ z q[1], q[3];\n\
                   ctrl(2) @ z q[0], q[1], q[2];\nctrl @ cz q[0], q[1], q[3];\nctrl @ x q[2], q[0];\n\
                   ctrl(1 + 1) @ p(0.125) q[1], q[2], q[3];\n";
        let c = parse(src).unwrap();
        let mcp = |qubits: &[usize], lambda: f64| Op::Mcp {
            qubits: qubits.to_vec(),
            lambda: Angle::Value(lambda),
        };
        assert_eq!(
            c.ops(),
            &[
                mcp(&[0, 1, 2, 3], PI),
                mcp(&[2, 1], 0.5),
                mcp(&[3, 0, 1, 2], -0.25),
                Op::Cz { a: 1, b: 3 },
                mcp(&[0, 1, 2], PI),
                mcp(&[0, 1, 3], PI),
                Op::Cx {
                    control: 2,
                    target: 0
                },
                mcp(&[1, 2, 3], 0.125),
            ]
        );
        // Q-Core's export of the same circuit parses back to it.
        assert_eq!(parse(&to_qasm3(&c).unwrap()).unwrap(), c);

        let cases = [
            (
                "qubit[2] q;\nctrl @ u4(0, 0, 0) q[0], q[1];",
                2,
                8,
                "unknown gate `u4`",
            ),
            (
                "qubit[3] q;\nctrl @ id q[0], q[0];",
                2,
                1,
                "used twice in one gate call",
            ),
            (
                "qubit[2] q;\nnegctrl(0) @ z q[0], q[1];",
                2,
                9,
                "positive integer",
            ),
            ("qubit q;\npow(0.5) @ s q;", 2, 5, "constant integer"),
            (
                "input float[64] w;\nqubit q;\npow(w) @ s q;",
                3,
                5,
                "constant integer",
            ),
            ("qubit q;\npow(2000000) @ s q;", 2, 5, "constant integer"),
            (
                "qubit q;\npow(1024) @ pow(1024) @ pow(4) @ s q;",
                2,
                29,
                "net power",
            ),
            ("qubit q;\ninv s q;", 2, 5, "expected `@`"),
            (
                "qubit[2] q;\nctrl(0) @ z q[0], q[1];",
                2,
                6,
                "positive integer",
            ),
            (
                "qubit[2] q;\nctrl(1.5) @ z q[0], q[1];",
                2,
                6,
                "positive integer",
            ),
            (
                "input float[64] w;\nqubit[2] q;\nctrl(w) @ z q[0], q[1];",
                3,
                6,
                "positive integer",
            ),
            ("qubit[2] q;\nctrl z q[0], q[1];", 2, 6, "expected `@`"),
            (
                "qubit[3] q;\nctrl(2) @ z q[0], q[1];",
                2,
                1,
                "acts on 3 qubit",
            ),
            ("qubit[2] q;\nctrl @ p(1) q[0], q[0];", 2, 1, "used twice"),
            (
                "qubit[2] q;\nctrl @ foo q[0], q[1];",
                2,
                8,
                "unknown gate `foo`",
            ),
        ];
        for (src, line, col, needle) in cases {
            let e = parse(src).unwrap_err();
            assert!(e.message.contains(needle), "{src:?} → {e}");
            assert_eq!((e.line, e.col), (line, col), "{src:?} → {e}");
        }
    }

    #[test]
    fn physical_qubits_as_emitted_for_laid_out_circuits() {
        // Shape of `qiskit.qasm3.dumps` after a transpile that applied a layout.
        let src = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[1] c;\n\
                   rx(-pi/2) $3;\ncp(-pi) $0, $3;\ncx $1, $0;\nc[0] = measure $3;\n";
        let c = parse(src).unwrap();
        assert_eq!((c.num_qubits(), c.num_clbits()), (4, 1));
        assert_eq!(
            c.ops()[1],
            Op::Mcp {
                qubits: vec![0, 3],
                lambda: Angle::Value(-PI)
            }
        );
        assert_eq!(c.ops()[3], Op::Measure { qubit: 3, clbit: 0 });

        let mixed = parse("qubit[2] q;\nx $0;").unwrap_err();
        assert!(mixed.message.contains("cannot mix"), "{mixed}");
        let mixed = parse("x $0;\nqubit[2] q;").unwrap_err();
        assert!(mixed.message.contains("cannot mix"), "{mixed}");
        let as_bit = parse("bit[1] c;\nc[0] = measure $0;\nmeasure $0 -> $1;").unwrap_err();
        assert!(
            as_bit.message.contains("where a bit is expected"),
            "{as_bit}"
        );
        assert!(parse("x $;")
            .unwrap_err()
            .message
            .contains("physical qubit"));
        assert!(parse("x $99999999;")
            .unwrap_err()
            .message
            .contains("too large"));
    }
}
