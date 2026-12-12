//! `if` / `else` in the OpenQASM 3 subset (M11, `docs/dynamic-circuits.md` D6).

use qcore_ir::{Condition, Gate, Op};
use qcore_qasm::parse;

const HEAD: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

/// The ops of `body` after a header declaring `qubit[2] q; bit[2] c; bit[3] d;`.
fn ops(body: &str) -> Vec<Op> {
    let src = format!("{HEAD}qubit[2] q;\nbit[2] c;\nbit[3] d;\n{body}");
    parse(&src)
        .unwrap_or_else(|e| panic!("{body}: {e}"))
        .ops()
        .to_vec()
}

fn block(condition: Condition, then_ops: Vec<Op>, else_ops: Vec<Op>) -> Op {
    Op::IfElse {
        condition,
        then_ops,
        else_ops,
    }
}

fn error(body: &str) -> String {
    let src = format!("{HEAD}qubit[2] q;\nbit[2] c;\nbit[3] d;\n{body}");
    parse(&src).map(|_| ()).unwrap_err().message
}

#[test]
fn bit_conditions() {
    let then = |c| vec![block(c, vec![x(0)], vec![])];
    assert_eq!(ops("if (c[1]) x q[0];"), then(Condition::bit(1, true)));
    assert_eq!(
        ops("if (!c[1]) { x q[0]; }"),
        then(Condition::bit(1, false))
    );
    assert_eq!(ops("if (c[0] == 1) x q[0];"), then(Condition::bit(0, true)));
    assert_eq!(
        ops("if (c[0] == false) x q[0];"),
        then(Condition::bit(0, false))
    );
    // `d` starts at clbit 2.
    assert_eq!(
        ops("if (d[2] == true) x q[0];"),
        then(Condition::bit(4, true))
    );
}

#[test]
fn register_conditions_are_little_endian() {
    // d == 6: d[0] = 0, d[1] = 1, d[2] = 1 on clbits 2, 3, 4.
    assert_eq!(
        ops("if (d == 6) { x q[1]; }"),
        vec![block(
            Condition::register(vec![2, 3, 4], 6),
            vec![x(1)],
            vec![]
        )]
    );
    // Terms joined by `&&` (in parentheses or not) become one condition, in order.
    assert_eq!(
        ops("if ((c[1] == 1) && !d[0] && c[0]) x q[0];"),
        vec![block(
            Condition::register(vec![1, 2, 0], 0b101),
            vec![x(0)],
            vec![]
        )]
    );
    // A clbit named twice with the same value counts once.
    assert_eq!(
        ops("if (c[1] && c == 2) x q[0];"),
        vec![block(
            Condition::register(vec![1, 0], 0b01),
            vec![x(0)],
            vec![]
        )]
    );
}

#[test]
fn bodies_else_and_nesting() {
    let got = ops(
        "c[0] = measure q[0];\n\
         if (c[0]) {\n  x q[1];\n  c[1] = measure q[1];\n  if (c[1]) { reset q[0]; }\n} else if (d == 0) x q[0];\n\
         else { barrier q; delay[10ns] q[1]; }\n",
    );
    let inner = block(
        Condition::bit(1, true),
        vec![Op::Reset { qubit: 0 }],
        vec![],
    );
    let delay = parse(&format!("{HEAD}qubit[2] q;\ndelay[10ns] q[1];"))
        .unwrap()
        .ops()[0]
        .clone();
    let else_if = block(
        Condition::register(vec![2, 3, 4], 0),
        vec![x(0)],
        vec![Op::Barrier, delay],
    );
    assert_eq!(
        got,
        vec![
            Op::Measure { qubit: 0, clbit: 0 },
            block(
                Condition::bit(0, true),
                vec![x(1), Op::Measure { qubit: 1, clbit: 1 }, inner],
                vec![else_if],
            ),
        ]
    );
    // Gates are lowered inside bodies as anywhere else; an empty block is kept.
    assert_eq!(
        ops("if (c[0]) { cx q[0], q[1]; } if (c[1]) { }"),
        vec![
            block(
                Condition::bit(0, true),
                vec![Op::Cx {
                    control: 0,
                    target: 1
                }],
                vec![]
            ),
            block(Condition::bit(1, true), vec![], vec![]),
        ]
    );
}

#[test]
fn malformed_conditions_and_bodies_are_errors() {
    for (body, want) in [
        ("if (c == 4) x q[0];", "does not fit in 2 bits"),
        ("if (c[0] == 2) x q[0];", "does not fit in 1 bits"),
        ("if (c) x q[0];", "compare a register with an integer"),
        ("if (c[0] && !c[0]) x q[0];", "both 0 and 1"),
        ("if (q[0]) x q[0];", "is not a bit register"),
        ("if (c[5]) x q[0];", "out of range"),
        (
            "if (c[0] == maybe) x q[0];",
            "expected a non-negative integer",
        ),
        (
            "if (c[0]) { bit e; }",
            "not allowed inside an `if`, loop or `switch` body",
        ),
        ("if (c[0]) { x q[0];", "unclosed `{`"),
        ("else x q[0];", "`else` without a preceding `if`"),
        ("if c[0] x q[0];", "expected `(`"),
        ("gate g a { if (c[0]) x a; }\ng q[0];", "not a gate call"),
    ] {
        let e = error(body);
        assert!(e.contains(want), "{body}: {e}");
    }
}
