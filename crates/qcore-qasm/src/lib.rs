//! OpenQASM 3 subset parser and exporter for Q-Core circuits.
//!
//! The subset is what `qiskit.qasm3.dumps` emits for Q-Core's gate set:
//! `OPENQASM 3[.x];`, `include "stdgates.inc";`, `qubit`/`bit` and `qreg`/`creg`
//! declarations (laid out in declaration order) or physical qubits `$k`, the gates
//! `id x y z h s sdg t tdg rx ry rz p cx cz swap cp`, both `measure` forms,
//! `reset`, `barrier`, and register broadcast. Angles are constant expressions
//! over numbers, `pi`, `tau`, `euler`, `+ - * /` and parentheses. Everything
//! else (custom gates, control flow, parameters, modifiers) is rejected with a
//! line and column.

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

impl ExportError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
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
    fn rejects_everything_outside_the_subset_with_positions() {
        let cases = [
            ("OPENQASM 2.0;", 1, "only OpenQASM 3"),
            (
                "qubit[1] q;\ninclude \"qelib1.inc\";",
                2,
                "only stdgates.inc",
            ),
            ("qubit[1] q;\nsx q[0];", 2, "unknown gate"),
            (
                "qubit[1] q;\ngate g a { x a; }",
                2,
                "`gate` is not supported",
            ),
            (
                "qubit[1] q;\ninput float[64] t;",
                2,
                "`input` is not supported",
            ),
            (
                "qubit[1] q;\nrz(theta) q[0];",
                2,
                "unknown constant `theta`",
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

        let mut big = Circuit::new(3, 0);
        big.mcz(&[0, 1, 2]).unwrap();
        assert!(to_qasm3(&big).unwrap_err().message.contains("3 qubits"));

        let mut unbound = Circuit::new(1, 0);
        unbound.rz(Angle::param(0), 0).unwrap();
        assert!(to_qasm3(&unbound).unwrap_err().message.contains("unbound"));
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
