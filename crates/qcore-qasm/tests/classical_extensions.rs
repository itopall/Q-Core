//! Float variables, unary minus, bit access and loop-variable angles in the OpenQASM 3
//! subset (M21, `docs/classical-extensions.md` D4): what `parse` reads, what it
//! refuses, and what `to_qasm3` writes back.

use qcore_ir::{
    Angle, BinaryOp, Circuit, ClassicalType, Expr, Gate, LoopRange, Op, Target, UnaryOp, Var,
};
use qcore_qasm::{parse, to_qasm3};

const HEAD: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n";
const REGS: &str = "bit[2] c;\nqubit[2] q;\n";

fn circuit(body: &str) -> Circuit {
    parse(&format!("{HEAD}{REGS}{body}")).unwrap_or_else(|e| panic!("{body}: {e}"))
}

fn error(body: &str) -> String {
    parse(&format!("{HEAD}{REGS}{body}"))
        .map(|_| ())
        .unwrap_err()
        .message
}

fn v(index: u32) -> Expr {
    Expr::var(Var(index))
}

fn x0() -> Op {
    Op::Gate {
        gate: Gate::X,
        target: 0,
    }
}

/// The value stored by the only op of `body` (after `float[64] f; uint[4] u;`).
fn stored(body: &str) -> Expr {
    let c = circuit(&format!("float[64] f;\nuint[4] u;\nx q[0];\n{body}"));
    match &c.ops()[1] {
        Op::Store { value, .. } => value.clone(),
        other => panic!("{body}: {other:?}"),
    }
}

#[test]
fn float_declarations_and_initial_values() {
    let c = circuit("float[64] a = 1.5;\nfloat[64] b;\nb = -2.5e-07;\n");
    let decls = c.vars();
    assert_eq!(decls[0].ty, ClassicalType::Float);
    assert_eq!(f64::from_bits(decls[0].init), 1.5);
    // Qiskit's two-line form with a negative literal sets the initial value.
    assert_eq!(f64::from_bits(decls[1].init), -2.5e-7);
    // An integer is a `uint`: it is no float initial value, and the store refuses it.
    assert!(error("float[64] d;\nd = 3;\n").contains("does not fit a float[64] target"));
}

#[test]
fn float_expressions_read_as_written() {
    let f = || v(0);
    assert_eq!(stored("f = 1e-05;"), Expr::float(1e-5));
    assert_eq!(stored("f = 1e+20;"), Expr::float(1e20));
    assert_eq!(stored("f = .5;"), Expr::float(0.5));
    assert_eq!(stored("f = -f;"), Expr::unary(UnaryOp::Negate, f()));
    assert_eq!(
        stored("f = -(f + 1.0);"),
        Expr::unary(
            UnaryOp::Negate,
            Expr::binary(BinaryOp::Add, f(), Expr::float(1.0))
        )
    );
    // `-1.0 / f` divides the literal −1.0; unary minus binds tighter than `/`.
    assert_eq!(
        stored("f = -1.0 / f;"),
        Expr::binary(BinaryOp::Div, Expr::float(-1.0), f())
    );
    assert_eq!(
        stored("f = float[64](u) * 0.5;"),
        Expr::binary(
            BinaryOp::Mul,
            Expr::cast(ClassicalType::Float, v(1)),
            Expr::float(0.5)
        )
    );
    assert_eq!(
        stored("u = uint[4](f);"),
        Expr::cast(ClassicalType::Uint(4), f())
    );
    // A float condition reads through a comparison.
    let c = circuit("float[64] f = 0.5;\nif (f > 0.25) { x q[0]; }\n");
    assert_eq!(
        c.ops()[0],
        Op::IfElse {
            condition: qcore_ir::Condition::expr(Expr::binary(
                BinaryOp::Gt,
                f(),
                Expr::float(0.25)
            )),
            then_ops: vec![x0()],
            else_ops: vec![],
        }
    );
}

#[test]
fn bits_of_variables_and_registers() {
    let u = || v(1);
    let k = || Expr::cast(ClassicalType::Uint(1), Expr::clbit(1));
    assert_eq!(stored("c[0] = u[2];"), Expr::index(u(), Expr::uint(2)));
    assert_eq!(stored("c[0] = u[u];"), Expr::index(u(), u()));
    // `c[1]` is the clbit; a computed index reads the register's bit.
    assert_eq!(stored("c[0] = c[1];"), Expr::clbit(1));
    assert_eq!(
        stored("c[0] = c[uint[1](c[1])];"),
        Expr::index(Expr::register(vec![0, 1]), k())
    );
    let c = circuit("uint[4] u;\nx q[0];\nu[3] = true;\nu[u] = c[0];\n");
    assert_eq!(
        c.ops()[1],
        Op::Store {
            target: Target::Index(Var(0), Expr::uint(3)),
            value: Expr::bool(true),
        }
    );
    assert_eq!(
        c.ops()[2],
        Op::Store {
            target: Target::Index(Var(0), v(0)),
            value: Expr::clbit(0),
        }
    );
}

#[test]
fn loop_variables_in_gate_angles() {
    let c = circuit(
        "input float[64] th;\nfor int i in [0:1] {\n  for int j in [4:-2:0] {\n    \
         rz(th + 0.5*i - j/4 + 1) q[0];\n    cp(-j) q[0], q[1];\n  }\n}\n",
    );
    let Op::For { range, body } = &c.ops()[0] else {
        panic!("a for loop")
    };
    assert_eq!(*range, LoopRange::new(0, 2));
    let Op::For { range, body } = &body[0] else {
        panic!("a nested loop")
    };
    assert_eq!(
        *range,
        LoopRange {
            start: 4,
            stop: -1,
            step: -2
        }
    );
    let rz = |a| Op::Gate {
        gate: Gate::Rz(a),
        target: 0,
    };
    // One gate per term, in order; the constant joins the first loop term.
    assert_eq!(
        body[..3],
        [
            rz(Angle::param(0)),
            rz(Angle::Loop {
                up: 1,
                coeff: 0.5,
                offset: 1.0
            }),
            rz(Angle::Loop {
                up: 0,
                coeff: -0.25,
                offset: 0.0
            }),
        ]
    );
    assert_eq!(
        body[3],
        Op::Mcp {
            qubits: vec![0, 1],
            lambda: Angle::Loop {
                up: 0,
                coeff: -1.0,
                offset: 0.0
            }
        }
    );
    // `U` takes one form per slot; a controlled rotation scales the loop term.
    let c = circuit("for int i in [0:1] { U(i, 0, 0) q[0]; crz(2*i) q[0], q[1]; }\n");
    let Op::For { body, .. } = &c.ops()[0] else {
        panic!("a for loop")
    };
    assert_eq!(
        body[0],
        Op::Gate {
            gate: Gate::Ry(Angle::loop_var(1.0)),
            target: 0
        }
    );
    assert!(body[1..]
        .iter()
        .all(|op| matches!(op.angle(), Some(Angle::Loop { up: 0, .. }) | None)));
    // A loop variable shadows an outer one of the same name.
    let c = circuit("for int i in [0:1] { for int i in [0:1] { rx(i) q[0]; } }\n");
    let Op::For { body, .. } = &c.ops()[0] else {
        panic!("a for loop")
    };
    let Op::For { body, .. } = &body[0] else {
        panic!("a nested loop")
    };
    assert_eq!(body[0].angle(), Some(Angle::loop_var(1.0)));
}

#[test]
fn refusals_name_what_is_wrong() {
    for (body, want) in [
        ("float f;", "write a float as `float[64]`"),
        ("float[32] f;", "the only float width is 64"),
        ("float[64] f = 1e999;", "must be finite"),
        ("float[64] f = nan;", "not a declared variable"),
        ("float[64] f = 1.0;\nry(inf) q[0];", "finite"),
        ("uint[4] u;\nu = -u;", "only a float can be negated"),
        ("float[64] f;\nuint[4] u = f;", "without a cast"),
        ("float[64] f;\nf = f + 1;", "float"),
        ("float[64] f;\nf = f & 1.0;", "float"),
        ("float[64] f;\nif (f) { x q[0]; }", "float"),
        ("uint[3] u;\nc[0] = u[3];", "index 3 out of range"),
        ("bool b;\nc[0] = b[0];", "bool"),
        ("uint[3] u;\nu[0] = 2;", "without a cast"),
        (
            "for int i in [0:1] { x q[i]; }",
            "can be used only in gate angles",
        ),
        (
            "uint[3] u;\nfor int i in [0:1] { u = i; }",
            "can be used only in gate angles",
        ),
        (
            "for int i in [0:1] { pow(i) @ x q[0]; }",
            "can be used only in gate angles",
        ),
        (
            "input float[64] th;\nfor int i in [0:1] { rx(i*th) q[0]; }",
            "constant multiples of `input` parameters and `for` loop variables",
        ),
        ("for int _ in [0:1] { rx(_) q[0]; }", "unknown parameter"),
        ("rx(i) q[0];", "unknown parameter"),
        (
            "gate g q { rx(i) q; }\nfor int i in [0:1] { g q[0]; }",
            "unknown name `i`",
        ),
    ] {
        let message = error(body);
        assert!(message.contains(want), "{body}: {message}");
    }
}

/// `to_qasm3` writes a float literal as Python's `repr`, as Qiskit does.
#[test]
fn export_writes_floats_as_python_does() {
    for (value, text) in [
        (1.5, "1.5"),
        (0.0001, "0.0001"),
        (1e-5, "1e-05"),
        (1e16, "1e+16"),
        (1e15, "1000000000000000.0"),
        (1234567890123456.7, "1234567890123456.8"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (-0.0, "-0.0"),
        (0.0, "0.0"),
        (0.1 + 0.2, "0.30000000000000004"),
        (2.5e-300, "2.5e-300"),
        (1e22, "1e+22"),
        (-1.5e-7, "-1.5e-07"),
        (123.456, "123.456"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        let mut c = Circuit::new(1, 0);
        c.declare_float_var("f", value).unwrap();
        let written = to_qasm3(&c).unwrap();
        assert!(
            written.contains(&format!("float[64] f;\nf = {text};\n")),
            "{value:e}: {written}"
        );
        let again = parse(&written).unwrap();
        assert_eq!(again.vars()[0].init, value.to_bits(), "{text}");
    }
}

#[test]
fn inf_reads_as_an_infinite_float_literal() {
    // As `qasm3.dumps` writes `expr.lift(float("inf"))` and its negation.
    let body = "float[64] a;\nfloat[64] b;\na = inf;\nb = -inf;\na = a + -inf;\n\
                if (b < inf) {\n  x q[0];\n}\n";
    let c = circuit(body);
    assert_eq!(f64::from_bits(c.vars()[0].init), f64::INFINITY);
    assert_eq!(f64::from_bits(c.vars()[1].init), f64::NEG_INFINITY);
    assert_eq!(
        c.ops()[0],
        Op::Store {
            target: Target::Var(Var(0)),
            value: Expr::binary(BinaryOp::Add, v(0), Expr::float(f64::NEG_INFINITY)),
        }
    );
    let Op::IfElse { condition, .. } = &c.ops()[1] else {
        panic!("an if: {:?}", c.ops()[1]);
    };
    assert_eq!(
        *condition,
        qcore_ir::Condition::Expr(Expr::binary(BinaryOp::Lt, v(1), Expr::float(f64::INFINITY)))
    );
    let text = to_qasm3(&c).unwrap();
    assert!(text.ends_with(&format!("qubit[2] q;\n{body}")), "{text}");
    assert_eq!(parse(&text).unwrap(), c);
    // `inf` is a literal only where a float is: a variable cannot take its name.
    assert!(error("float[64] inf;").contains("inf"));
}

#[test]
fn programs_round_trip_through_to_qasm3() {
    for body in [
        "float[64] f;\nuint[4] u;\nf = 0.5;\nx q[0];\nf = -f / 3.0 + float[64](u) * 1e-05;\n\
         if (-f < -0.5 && !bool(f)) {\n  x q[1];\n}\nu = uint[4](f * f);\n",
        "uint[4] u;\nu = 5;\nx q[0];\nu[u] = !u[0];\nc[0] = u[uint[2](c) + 1];\nc[1] = c[u];\n",
        "for int i in [0:3] {\n  for int j in [5:-2:1] {\n    rx(0.5 + 2.0*i) q[0];\n    \
         ctrl(1) @ p(-0.25*j) q[0], q[1];\n    ry(i) q[1];\n  }\n  rz(1.5) q[0];\n}\n",
    ] {
        let c = circuit(body);
        let text = to_qasm3(&c).unwrap_or_else(|e| panic!("{body}: {e}"));
        let again = parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert_eq!(again, c, "{text}");
        assert_eq!(to_qasm3(&again).unwrap(), text);
    }
}

#[test]
fn export_refuses_what_it_cannot_name() {
    // A variable named like a loop variable the export writes.
    let mut c = Circuit::new(1, 0);
    c.declare_var("_loop_i_0", ClassicalType::Bool, 0).unwrap();
    assert!(to_qasm3(&c).unwrap_err().message.contains("_loop_i_0"));
    // An index into a value other than a variable or the register `c`.
    let mut c = Circuit::new(1, 2);
    let u = c.declare_var("u", ClassicalType::Uint(4), 0).unwrap();
    c.push(Op::Store {
        target: Target::Clbit(0),
        value: Expr::index(
            Expr::binary(BinaryOp::Add, Expr::var(u), Expr::uint(1)),
            Expr::uint(0),
        ),
    })
    .unwrap();
    assert!(to_qasm3(&c).unwrap_err().message.contains("an index into"));
}
