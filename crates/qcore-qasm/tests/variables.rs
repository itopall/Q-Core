//! Classical variables and expressions in the OpenQASM 3 subset (M15, `docs/classical-variables.md`
//! D4): declarations, assignments, the expression grammar and its precedence, expression
//! conditions and `switch` values, the refusals, and `to_qasm3`.

use proptest::prelude::*;
use qcore_ir::{
    BinaryOp::{self, *},
    Circuit, ClassicalType, Condition, Expr, Gate, Op, Target, UnaryOp, Value, Var, VarDecl,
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

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

fn bin(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::binary(op, a, b)
}

fn n(value: u64) -> Expr {
    Expr::uint(value)
}

fn v(index: u32) -> Expr {
    Expr::var(Var(index))
}

fn store(index: u32, value: Expr) -> Op {
    Op::Store {
        target: Target::Var(Var(index)),
        value,
    }
}

/// The ops of `uint[8] a; uint[8] b; uint[8] d; bool f; bool g;` followed by `body`.
fn ops(body: &str) -> Vec<Op> {
    circuit(&format!(
        "uint[8] a;\nuint[8] b;\nuint[8] d;\nbool f;\nbool g;\n{body}"
    ))
    .ops()
    .to_vec()
}

#[test]
fn declarations_and_initial_values() {
    let c = circuit(
        "bool f;\nuint[4] u = 9;\nuint[3] w;\nbool g = true;\nuint[8] sum;\nf = true;\nw = 5;\nsum = 200;\n",
    );
    let decl = |name: &str, ty, init| VarDecl {
        name: name.into(),
        ty,
        init,
    };
    assert_eq!(
        c.vars(),
        [
            decl("f", ClassicalType::Bool, 1),
            decl("u", ClassicalType::Uint(4), 9),
            decl("w", ClassicalType::Uint(3), 5),
            decl("g", ClassicalType::Bool, 1),
            decl("sum", ClassicalType::Uint(8), 200),
        ]
    );
    // Initial values are not ops.
    assert!(c.ops().is_empty());
}

#[test]
fn an_assignment_after_the_first_op_is_a_store() {
    let c = circuit("uint[3] w;\nx q[0];\nw = 5;\nuint[3] zz = w + 1;\nw = 2;\n");
    assert_eq!(c.vars()[0].init, 0);
    assert_eq!(
        c.ops(),
        [
            x(0),
            store(0, n(5)),
            // A non-literal initialiser is a store at the declaration.
            store(1, bin(Add, v(0), n(1))),
            store(0, n(2)),
        ]
    );
    // A second assignment in the leading declarations is a store, not a second initial value.
    let c = circuit("uint[3] w;\nw = 1;\nw = 2;\n");
    assert_eq!(c.vars()[0].init, 1);
    assert_eq!(c.ops(), [store(0, n(2))]);
}

#[test]
fn precedence_follows_openqasm() {
    let (a, b, d) = (v(0), v(1), v(2));
    // `||` < `&&` < `|` < `^` < `&` < `==` < `<` < `<<` < `+` < `*`, each pair checked
    // with operands the typing accepts.
    let bool_store = |value| Op::Store {
        target: Target::Var(Var(3)),
        value,
    };
    let (f, g) = (v(3), v(4));
    assert_eq!(
        ops("f = a < b || b == d && a != d;")[0],
        bool_store(bin(
            LogicOr,
            bin(Lt, a.clone(), b.clone()),
            bin(
                LogicAnd,
                bin(Eq, b.clone(), d.clone()),
                bin(Ne, a.clone(), d.clone())
            )
        ))
    );
    assert_eq!(
        ops("f = f || g && f;")[0],
        bool_store(bin(LogicOr, f.clone(), bin(LogicAnd, g.clone(), f.clone())))
    );
    assert_eq!(
        ops("a = a | b ^ d & a;")[0],
        store(
            0,
            bin(
                BitOr,
                a.clone(),
                bin(BitXor, b.clone(), bin(BitAnd, d.clone(), a.clone()))
            )
        )
    );
    assert_eq!(
        ops("f = f & g == f;")[0],
        bool_store(bin(BitAnd, f.clone(), bin(Eq, g.clone(), f.clone())))
    );
    assert_eq!(
        ops("f = a < b == g;")[0],
        bool_store(bin(Eq, bin(Lt, a.clone(), b.clone()), g.clone()))
    );
    assert_eq!(
        ops("f = a << 1 < b;")[0],
        bool_store(bin(Lt, bin(Shl, a.clone(), n(1)), b.clone()))
    );
    assert_eq!(
        ops("a = b << 1 + d * 2;")[0],
        store(
            0,
            bin(Shl, b.clone(), bin(Add, n(1), bin(Mul, d.clone(), n(2))))
        )
    );
    // Left-associative, and parentheses override.
    assert_eq!(
        ops("a = a - b - d;")[0],
        store(0, bin(Sub, bin(Sub, a.clone(), b.clone()), d.clone()))
    );
    assert_eq!(
        ops("a = a - (b - d);")[0],
        store(0, bin(Sub, a.clone(), bin(Sub, b.clone(), d.clone())))
    );
    assert_eq!(
        ops("a = a / b * d;")[0],
        store(0, bin(Mul, bin(Div, a.clone(), b.clone()), d.clone()))
    );
    assert_eq!(
        ops("a = (a | b) & d;")[0],
        store(0, bin(BitAnd, bin(BitOr, a.clone(), b.clone()), d.clone()))
    );
    // Unary operators bind tighter than every binary one.
    assert_eq!(
        ops("a = ~a + 1;")[0],
        store(0, bin(Add, Expr::unary(UnaryOp::BitNot, a.clone()), n(1)))
    );
    assert_eq!(
        ops("f = !f && g;")[0],
        Op::Store {
            target: Target::Var(Var(3)),
            value: bin(LogicAnd, Expr::unary(UnaryOp::LogicNot, v(3)), v(4)),
        }
    );
    assert_eq!(
        ops("f = !!g;")[0],
        Op::Store {
            target: Target::Var(Var(3)),
            value: Expr::unary(UnaryOp::LogicNot, Expr::unary(UnaryOp::LogicNot, v(4))),
        }
    );
}

#[test]
fn literals_casts_and_reads() {
    let c =
        circuit("uint[8] a = 0xFF;\nuint[8] b = 0b101;\nuint[64] big = 18446744073709551615;\n");
    let inits: Vec<u64> = c.vars().iter().map(|d| d.init).collect();
    assert_eq!(inits, [255, 5, u64::MAX]);
    let c = circuit("uint[8] a;\nuint[2] tt;\nbool f;\nx q[0];\nf = bool(a);\ntt = uint[2](a);\na = uint[8](f);\nf = c[1] && true;\ntt = c;\n");
    assert_eq!(
        c.ops(),
        [
            x(0),
            Op::Store {
                target: Target::Var(Var(2)),
                value: Expr::cast(ClassicalType::Bool, v(0)),
            },
            store(1, Expr::cast(ClassicalType::Uint(2), v(0))),
            store(0, Expr::cast(ClassicalType::Uint(8), v(2))),
            Op::Store {
                target: Target::Var(Var(2)),
                value: bin(LogicAnd, Expr::clbit(1), Expr::bool(true)),
            },
            store(1, Expr::register(vec![0, 1])),
        ]
    );
}

#[test]
fn stores_into_clbits_and_registers() {
    let c = circuit("bit[1] out;\nuint[2] d;\nx q[0];\nc[1] = c[0] && !c[1];\nc = d ^ 3;\nout = 1;\nout[0] = false;\n");
    assert_eq!(
        c.ops(),
        [
            x(0),
            Op::Store {
                target: Target::Clbit(1),
                value: bin(
                    LogicAnd,
                    Expr::clbit(0),
                    Expr::unary(UnaryOp::LogicNot, Expr::clbit(1))
                ),
            },
            Op::Store {
                target: Target::Register(vec![0, 1]),
                value: bin(BitXor, v(0), n(3)),
            },
            Op::Store {
                target: Target::Register(vec![2]),
                value: n(1),
            },
            Op::Store {
                target: Target::Clbit(2),
                value: Expr::bool(false),
            },
        ]
    );
}

#[test]
fn conditions_and_switch_values() {
    // The M11 forms stay register conditions.
    let o = ops("if (c[0] && !c[1]) x q[0];\nif (c == 2) x q[0];\nif (!c[0]) x q[1];");
    assert!(o.iter().all(|op| matches!(
        op,
        Op::IfElse {
            condition: Condition::Register { .. },
            ..
        }
    )));
    // Anything else is an expression, `!(c == 2)` and `c[0] == c[1]` included.
    let o = ops("if (a < 3) x q[0];\nif (!(c == 2)) x q[0];\nif (c[0] == c[1]) x q[1];\nwhile (f || g) { x q[0]; }");
    let want = [
        bin(Lt, v(0), n(3)),
        Expr::unary(UnaryOp::LogicNot, bin(Eq, Expr::register(vec![0, 1]), n(2))),
        bin(Eq, Expr::clbit(0), Expr::clbit(1)),
        bin(LogicOr, v(3), v(4)),
    ];
    for (op, want) in o.iter().zip(want) {
        match op {
            Op::IfElse {
                condition: Condition::Expr(e),
                ..
            }
            | Op::While {
                condition: Condition::Expr(e),
                ..
            } => assert_eq!(*e, want),
            other => panic!("{other:?}"),
        }
    }
    // `switch` reads a register, a clbit, a variable or an expression.
    let o = ops("int sw;\nint sw1;\nint sw2;\nsw = c;\nswitch (sw) { case 1 { x q[0]; } default { } }\nsw1 = d;\nswitch (sw1) { case 1 { x q[0]; } default { } }\nsw2 = a + 1;\nswitch (sw2) { case 1 { x q[0]; } default { } }");
    let values: Vec<Value> = o
        .iter()
        .filter_map(|op| match op {
            Op::Switch { value, .. } => Some(value.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        values,
        [
            Value::Register(vec![0, 1]),
            Value::Expr(v(2)),
            Value::Expr(bin(Add, v(0), n(1)))
        ]
    );
}

#[test]
fn contradictory_register_conditions_stay_errors() {
    assert!(error("if (c[0] && !c[0]) x q[0];").contains("both 0 and 1"));
    assert!(error("if (c == 4) x q[0];").contains("does not fit in 2 bits"));
}

#[test]
fn refusals_name_what_is_wrong() {
    for (body, want) in [
        ("input uint[4] k;", "only `input float[64]`"),
        ("uint u;", "write the width of a `uint` as `uint[n]`"),
        ("uint[0] u;", "the width must be 1 to 64"),
        ("uint[65] u;", "the width must be 1 to 64"),
        ("bool c;", "already declared"),
        ("uint[2] q;", "already declared"),
        ("uint[2] u;\nbool u;", "already declared"),
        ("uint[2] u = u;", "not a declared variable"),
        ("while (c[0]) { bool b; }", "not allowed inside"),
        ("uint[3] u;\nu = -1;", "only a float can be negated"),
        (
            "uint[3] u;\nu = 1.5;",
            "does not fit a uint[3] target without a cast",
        ),
        ("uint[3] u;\nu = 18446744073709551616;", "fits 64 bits"),
        ("uint[3] u;\nu = w;", "not a declared variable"),
        ("uint[3] u;\nu = q;", "is not a bit register"),
        ("uint[3] u;\nu = c[2];", "out of range"),
        ("uint[3] u;\nu = c[0:1];", "expected `]`"),
        ("uint[3] u;\nu = bool(u) + ;", "expected an expression"),
        ("uint[3] u;\nu = uint[0](c);", "the width must be 1 to 64"),
        ("uint[3] u;\nu += 1;", "expected `=`"),
        ("uint[3] u;\nu = 1", "expected `;`"),
        ("bool b = 1;", "does not fit a bool target"),
        ("uint[2] u = 5;", "does not fit"),
        ("uint[2] u;\nx q[0];\nu = c[0];", "does not fit"),
        ("uint[2] u;\nif (u) x q[0];", "must be a bool"),
        ("uint[2] u;\nx q[0];\nu = u < u;", "does not fit"),
        ("bool b;\nx q[0];\nb = b + b;", "two uint operands"),
        ("uint[2] u;\nx q[0];\nu = u + 99999;", "wider"),
        ("c[0] = 1.5;", "does not fit a bool target without a cast"),
        ("c[0] = nothing;", "not a declared variable"),
    ] {
        let e = error(body);
        assert!(e.contains(want), "{body}: {e}");
    }
    // A register wider than 64 bits has no expression type.
    let e = parse(&format!("{HEAD}bit[65] big;\nuint[3] u;\nu = big;\n"))
        .unwrap_err()
        .message;
    assert!(e.contains("more than 64 bits"), "{e}");
    // A name is also taken by a gate or constant.
    assert!(error("uint[2] h;").contains("already declared"));
    assert!(error("uint[2] pi;").contains("already declared"));
}

#[test]
fn a_program_runs_as_written() {
    // Three flips of one qubit leave it set; the counter is not part of the counts.
    let c = circuit(
        "uint[3] n;\nn = 0;\nwhile (n < 3) {\n  x q[0];\n  n = n + 1;\n}\nc[0] = measure q[0];\nc[1] = n == 3;\n",
    );
    let counts = qcore_rt::run(&c, 32, 5).unwrap();
    assert_eq!(counts.get("11"), 32);
}

fn written(body: &str) -> String {
    to_qasm3(&parse(&format!("{HEAD}{body}")).unwrap()).unwrap()
}

#[test]
fn export_layout_follows_qiskit() {
    let text = written(
        "bit[2] c;\nint sw;\nqubit[2] q;\nuint[3] n;\nbool f;\nuint[3] m;\nn = 5;\nf = true;\nx q[0];\nwhile (n < 3 && !c[0]) {\n  n = n + 1;\n}\nc[1] = f && c[0];\nm = n * 2 + 1;\nsw = n;\nswitch (sw) { case 1 { x q[1]; } default { } }\n",
    );
    assert_eq!(
        text,
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[2] c;\nint switch_dummy;\nqubit[2] q;\nuint[3] n;\nbool f;\nuint[3] m;\nn = 5;\nf = true;\nm = 0;\nx q[0];\nwhile (n < 3 && !c[0]) {\n  n = n + 1;\n}\nc[1] = f && c[0];\nm = n * 2 + 1;\nswitch_dummy = n;\nswitch (switch_dummy) {\n  case 1 {\n    x q[1];\n  }\n  default {\n  }\n}\n"
    );
}

#[test]
fn export_parenthesises_only_where_needed() {
    let c = circuit("uint[8] a;\nuint[8] b;\nbool f;\nx q[0];\nf = (a | b) == 3 || a < b << 1;\na = a - (b - a);\nb = ~(a + b) & (a ^ 1);\nf = !(a == b) && !f;\nf = bool(a & b) == !f;\na = uint[8](f) + uint[8](c[0]);\n");
    let text = to_qasm3(&c).unwrap();
    for line in [
        "f = (a | b) == 3 || a < b << 1;",
        "a = a - (b - a);",
        "b = ~(a + b) & (a ^ 1);",
        "f = !(a == b) && !f;",
        "f = bool(a & b) == !f;",
        "a = uint[8](f) + uint[8](c[0]);",
    ] {
        assert!(text.contains(line), "{line} missing from\n{text}");
    }
    assert_eq!(parse(&text).unwrap().ops(), c.ops());
}

#[test]
fn export_writes_a_wide_literal_with_its_type() {
    let mut c = Circuit::new(1, 1);
    let a = c.declare_var("a", ClassicalType::Uint(8), 0).unwrap();
    c.store(Target::Var(a), bin(Add, Expr::var(a), Expr::uint_of(4, 1)))
        .unwrap();
    let text = to_qasm3(&c).unwrap();
    assert!(text.contains("a = a + uint[4](1);"), "{text}");
    let back = parse(&text).unwrap();
    // The cast keeps the width the literal had.
    assert_eq!(
        back.ops(),
        [store(
            0,
            bin(Add, v(0), Expr::cast(ClassicalType::Uint(4), n(1)))
        )]
    );
}

#[test]
fn export_refuses_what_it_cannot_name() {
    let refused = |build: &dyn Fn(&mut Circuit)| {
        let mut c = Circuit::new(1, 3);
        build(&mut c);
        to_qasm3(&c).unwrap_err().message
    };
    // A register whose clbits are not consecutive in order has no declaration.
    for clbits in [vec![0, 2], vec![1, 0]] {
        let e = refused(&|c| {
            c.store(Target::Register(clbits.clone()), Expr::uint(1))
                .unwrap();
        });
        assert!(e.contains("not consecutive"), "{clbits:?}: {e}");
    }
    // Two registers that overlap, or one beside the whole register, cannot both be
    // declared.
    for (first, second) in [(vec![0, 1], vec![1, 2]), (vec![0, 1], vec![0, 1, 2])] {
        let e = refused(&|c| {
            let a = c.declare_var("a", ClassicalType::Uint(3), 0).unwrap();
            c.store(Target::Var(a), Expr::register(first.clone()))
                .unwrap();
            c.store(Target::Var(a), Expr::register(second.clone()))
                .unwrap();
        });
        assert!(e.contains("overlap"), "{first:?} {second:?}: {e}");
    }
    // A variable named like a register the split export declares.
    let e = refused(&|c| {
        let a = c.declare_var("c1", ClassicalType::Uint(2), 0).unwrap();
        c.store(Target::Var(a), Expr::register(vec![1, 2])).unwrap();
    });
    assert!(e.contains("c1"), "{e}");
    // A contradiction `parse` would refuse.
    let e = refused(&|c| {
        let cond = bin(
            LogicAnd,
            Expr::clbit(0),
            Expr::unary(UnaryOp::LogicNot, Expr::clbit(0)),
        );
        c.push(Op::IfElse {
            condition: Condition::expr(cond),
            then_ops: vec![],
            else_ops: vec![],
        })
        .unwrap();
    });
    assert!(e.contains("both 0 and 1"), "{e}");
    // Names the program or the grammar uses.
    for name in [
        "c",
        "q",
        "p0",
        "h",
        "pi",
        "uint",
        "switch_dummy",
        "bad name",
        "9a",
        "if",
    ] {
        let e = refused(&|c| {
            c.declare_var(name, ClassicalType::Bool, 0).unwrap();
        });
        assert!(e.contains("cannot be written"), "{name}: {e}");
    }
}

#[test]
fn export_names_each_register_read_when_there_are_several() {
    // Stores and reads of registers other than the whole: the clbits split into
    // consecutive registers `c0`, `c1`, … at both ends of every register read.
    let mut c = Circuit::new(2, 4);
    let a = c.declare_var("a", ClassicalType::Uint(2), 0).unwrap();
    c.measure(0, 0).unwrap().measure(1, 3).unwrap();
    c.store(Target::Register(vec![0]), Expr::uint(1)).unwrap();
    c.store(Target::Var(a), Expr::register(vec![1, 2])).unwrap();
    c.store(
        Target::Clbit(2),
        Expr::index(Expr::register(vec![1, 2]), Expr::var(a)),
    )
    .unwrap();
    c.push(Op::IfElse {
        condition: Condition::register(vec![1, 2], 2),
        then_ops: vec![x(0)],
        else_ops: vec![],
    })
    .unwrap();
    c.push(Op::IfElse {
        condition: Condition::register(vec![0, 3], 1),
        then_ops: vec![x(1)],
        else_ops: vec![],
    })
    .unwrap();
    let text = to_qasm3(&c).unwrap();
    assert_eq!(
        text,
        "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[1] c0;\nbit[2] c1;\nbit[1] c2;\n\
         qubit[2] q;\nuint[2] a;\na = 0;\nc0[0] = measure q[0];\nc2[0] = measure q[1];\n\
         c0 = 1;\na = c1;\nc1[1] = c1[a];\nif (c1 == 2) {\n  x q[0];\n}\n\
         if (c0[0] && !c2[0]) {\n  x q[1];\n}\n"
    );
    let back = parse(&text).unwrap();
    assert_eq!(back, c, "{text}");
    assert_eq!(to_qasm3(&back).unwrap(), text);
}

#[test]
fn qiskit_text_with_several_registers_round_trips() {
    // As `qasm3.dumps` writes a circuit with registers `c`, `k` and `out` that reads
    // `c` and `k` whole (the `index_reads` fixture case).
    let text = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[3] c;\nbit[1] k;\nbit[1] out;\n\
                qubit[2] q;\nuint[3] u;\nu = 0;\nk[0] = measure q[1];\nu = c;\n\
                switch_dummy = 0;\nif (c[uint[2](k) + 1]) {\n  x q[0];\n}\nout[0] = u[2];\n";
    let text = text.replace("switch_dummy = 0;\n", "");
    let c = parse(&text).unwrap();
    let written = to_qasm3(&c).unwrap();
    assert!(
        written.contains("bit[3] c0;\nbit[1] c1;\nbit[1] c2;\n")
            && written.contains("u = c0;\n")
            && written.contains("if (c0[uint[2](c1) + 1]) {\n")
            && written.contains("c2[0] = u[2];\n"),
        "{written}"
    );
    let again = parse(&written).unwrap();
    assert_eq!(again, c);
    assert_eq!(to_qasm3(&again).unwrap(), written);
}

// ---------------------------------------------------------------- round trips

/// A `uint[4]` expression over `a`, `b`, the whole 4-bit register and small literals.
fn uint_expr() -> BoxedStrategy<Expr> {
    let leaf = prop_oneof![
        Just(Expr::var(Var(0))),
        Just(Expr::var(Var(1))),
        Just(Expr::register(vec![0, 1, 2, 3])),
        (0u64..16).prop_map(Expr::uint),
    ];
    leaf.prop_recursive(4, 24, 2, |inner| {
        let arith = prop_oneof![
            Just(Add),
            Just(Sub),
            Just(Mul),
            Just(Div),
            Just(Shl),
            Just(Shr),
            Just(BitAnd),
            Just(BitOr),
            Just(BitXor),
        ];
        prop_oneof![
            (arith, inner.clone(), inner.clone()).prop_map(|(op, a, b)| {
                // A shift keeps its left operand's type, so keep that a variable.
                let a = if matches!(op, Shl | Shr) {
                    Expr::var(Var(0))
                } else {
                    a
                };
                bin(op, a, b)
            }),
            inner.clone().prop_map(|a| Expr::unary(UnaryOp::BitNot, a)),
            bool_expr(inner).prop_map(|b| Expr::cast(ClassicalType::Uint(4), b)),
        ]
    })
    .boxed()
}

/// A `bool` expression over comparisons of `uint_expr`s, single clbits and `f`.
fn bool_expr(uint: BoxedStrategy<Expr>) -> BoxedStrategy<Expr> {
    let leaf = prop_oneof![
        Just(Expr::var(Var(2))),
        (0usize..4).prop_map(Expr::clbit),
        any::<bool>().prop_map(Expr::bool),
    ];
    let compare = prop_oneof![Just(Lt), Just(Le), Just(Gt), Just(Ge), Just(Eq), Just(Ne)];
    let leaf = prop_oneof![
        leaf,
        (compare, uint.clone(), uint.clone()).prop_map(|(op, a, b)| bin(op, a, b)),
        uint.prop_map(|u| Expr::cast(ClassicalType::Bool, u)),
    ];
    leaf.prop_recursive(3, 12, 2, |inner| {
        let logic = prop_oneof![
            Just(LogicAnd),
            Just(LogicOr),
            Just(BitAnd),
            Just(BitOr),
            Just(BitXor),
            Just(Eq),
            Just(Ne)
        ];
        prop_oneof![
            (logic, inner.clone(), inner.clone()).prop_map(|(op, a, b)| bin(op, a, b)),
            inner.prop_map(|a| Expr::unary(UnaryOp::LogicNot, a)),
        ]
    })
    .boxed()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// `to_qasm3` then `parse` gives back the same stores: the minimal parentheses it
    /// writes read as the tree it started from.
    #[test]
    fn expressions_round_trip(value in uint_expr(), flag in bool_expr(uint_expr())) {
        let mut c = Circuit::new(1, 4);
        let a = c.declare_var("a", ClassicalType::Uint(4), 3).unwrap();
        c.declare_var("b", ClassicalType::Uint(4), 9).unwrap();
        let f = c.declare_var("f", ClassicalType::Bool, 0).unwrap();
        c.x(0).unwrap();
        // The generator only builds well-typed trees; skip any the IR still refuses.
        prop_assume!(c.store(Target::Var(a), value).is_ok());
        prop_assume!(c.store(Target::Var(f), flag).is_ok());
        let text = to_qasm3(&c).unwrap();
        let back = parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        prop_assert_eq!(back.ops(), c.ops(), "{}", text);
        prop_assert_eq!(back.vars(), c.vars());
        prop_assert_eq!(to_qasm3(&back).unwrap(), text);
    }
}
