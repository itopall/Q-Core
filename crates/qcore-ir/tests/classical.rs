//! M15 IR: typing, value rules and validation of classical variables and expressions
//! (`docs/classical-variables.md` D1, D2).

use qcore_ir::{
    BinaryOp::*, Case, Circuit, ClassicalType, Condition, Env, EvalError, Expr, IrError, Op,
    Target, UnaryOp, Value, Var,
};

const U1: ClassicalType = ClassicalType::Uint(1);
const U4: ClassicalType = ClassicalType::Uint(4);
const U8: ClassicalType = ClassicalType::Uint(8);
const U64: ClassicalType = ClassicalType::Uint(64);
const B: ClassicalType = ClassicalType::Bool;

fn bin(op: qcore_ir::BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::binary(op, a, b)
}

fn lit(width: u8, value: u64) -> Expr {
    Expr::uint_of(width, value)
}

/// A circuit with 3 clbits and the variables `a4 = 15`, `b4 = 1`, `u8v = 200`, `f = true`.
fn circuit() -> (Circuit, Var, Var, Var, Var) {
    let mut c = Circuit::new(2, 3);
    let a4 = c.declare_var("a4", U4, 15).unwrap();
    let b4 = c.declare_var("b4", U4, 1).unwrap();
    let w8 = c.declare_var("w8", U8, 200).unwrap();
    let f = c.declare_var("f", B, 1).unwrap();
    (c, a4, b4, w8, f)
}

fn ty(c: &Circuit, e: &Expr) -> Result<ClassicalType, IrError> {
    e.ty(c.num_clbits(), c.vars())
}

/// The value of a closed expression (literals only).
fn ev(e: &Expr) -> Result<u64, EvalError> {
    e.eval(&Env::register_only(&[]))
}

// ---------------------------------------------------------------- typing

#[test]
fn types_follow_qiskit() {
    let (c, a4, _, w8, f) = circuit();
    let v = |x: Var| Expr::var(x);
    let cases: Vec<(Expr, ClassicalType)> = vec![
        (Expr::bool(true), B),
        (Expr::uint(0), U1),
        (Expr::uint(3), ClassicalType::Uint(2)),
        (Expr::uint(255), U8),
        (Expr::uint(u64::MAX), U64),
        (Expr::clbit(1), B),
        (Expr::register(vec![2, 0]), ClassicalType::Uint(2)),
        (v(a4), U4),
        // The narrower Uint operand widens.
        (bin(Add, v(a4), v(w8)), U8),
        (bin(Mul, v(w8), v(a4)), U8),
        (bin(BitXor, v(a4), v(w8)), U8),
        // A shift keeps the left operand's type, whatever the amount's.
        (bin(Shl, v(a4), v(w8)), U4),
        (bin(Shr, v(w8), v(a4)), U8),
        // Comparisons give Bool; so do the logical operators on any operand.
        (bin(Lt, v(a4), v(w8)), B),
        (bin(Eq, v(f), Expr::clbit(0)), B),
        (bin(Ne, v(a4), lit(2, 3)), B),
        (bin(LogicAnd, v(a4), v(f)), B),
        (bin(LogicOr, v(w8), Expr::clbit(0)), B),
        (Expr::unary(UnaryOp::LogicNot, v(a4)), B),
        (Expr::unary(UnaryOp::BitNot, v(a4)), U4),
        (Expr::unary(UnaryOp::BitNot, v(f)), B),
        (bin(BitAnd, v(f), Expr::clbit(2)), B),
        // Casts.
        (Expr::cast(U4, v(w8)), U4),
        (Expr::cast(U64, v(a4)), U64),
        (Expr::cast(B, v(a4)), B),
        (Expr::cast(U1, v(f)), U1),
    ];
    for (e, want) in cases {
        assert_eq!(ty(&c, &e), Ok(want), "{e:?}");
    }
}

fn is_expr_type_error(r: Result<ClassicalType, IrError>) -> bool {
    matches!(r, Err(IrError::ExprType(_)))
}

#[test]
fn typing_refuses_what_qiskit_refuses() {
    let (c, a4, _, w8, f) = circuit();
    let v = |x: Var| Expr::var(x);
    let refused = vec![
        // BIT_* never mix a Bool and a Uint.
        bin(BitAnd, v(f), v(a4)),
        bin(BitOr, v(a4), Expr::clbit(0)),
        bin(BitXor, Expr::clbit(0), v(a4)),
        // Equality takes two of a kind.
        bin(Eq, v(f), v(a4)),
        // Ordering refuses Bool.
        bin(Lt, v(f), v(f)),
        bin(Ge, Expr::clbit(0), Expr::clbit(1)),
        bin(Gt, v(a4), v(f)),
        // Arithmetic and shifts refuse Bool.
        bin(Add, v(f), v(a4)),
        bin(Div, v(a4), v(f)),
        bin(Shl, v(f), lit(1, 1)),
        bin(Shr, v(a4), v(f)),
        // A literal wider than the other operand is refused.
        bin(Add, v(a4), lit(8, 3)),
        bin(Lt, lit(8, 3), v(a4)),
        // A literal that does not fit its own type.
        lit(2, 4),
        Expr::Literal { ty: B, value: 2 },
        // Types out of range.
        lit(0, 0),
        lit(65, 0),
        Expr::cast(ClassicalType::Uint(0), v(a4)),
        Expr::cast(ClassicalType::Uint(65), v(a4)),
    ];
    for e in refused {
        assert!(is_expr_type_error(ty(&c, &e)), "{e:?}");
    }
    // A literal no wider than the other operand is fine, narrower or equal.
    assert_eq!(ty(&c, &bin(Add, v(w8), lit(4, 3))), Ok(U8));
    assert_eq!(ty(&c, &bin(Add, v(a4), lit(4, 3))), Ok(U4));
    // Two literals widen to the wider one.
    assert_eq!(ty(&c, &bin(Add, lit(8, 3), lit(2, 1))), Ok(U8));
}

#[test]
fn typing_checks_operands_and_names() {
    let (c, a4, _, _, _) = circuit();
    assert_eq!(
        ty(&c, &Expr::var(Var(9))),
        Err(IrError::UnknownVar { var: 9 })
    );
    assert_eq!(
        ty(&c, &Expr::clbit(3)),
        Err(IrError::ClbitOutOfRange {
            clbit: 3,
            num_clbits: 3
        })
    );
    assert_eq!(
        ty(&c, &Expr::register(vec![])),
        Err(IrError::EmptyCondition)
    );
    assert_eq!(
        ty(&c, &Expr::register(vec![1, 1])),
        Err(IrError::DuplicateClbit { clbit: 1 })
    );
    assert_eq!(
        ty(&c, &Expr::register((0..65).collect())),
        Err(IrError::ConditionTooWide { len: 65 })
    );
    // An error inside a nested operand is reported.
    let nested = bin(
        Add,
        Expr::var(a4),
        Expr::unary(UnaryOp::BitNot, Expr::var(Var(7))),
    );
    assert_eq!(ty(&c, &nested), Err(IrError::UnknownVar { var: 7 }));
}

// ---------------------------------------------------------------- values

fn u(width: u8, value: u64) -> Expr {
    lit(width, value)
}

#[test]
fn width_4_values() {
    let t = |e: Expr, want: u64| assert_eq!(ev(&e), Ok(want), "{e:?}");
    t(bin(Add, u(4, 15), u(4, 3)), 2);
    t(bin(Sub, u(4, 1), u(4, 3)), 14);
    t(bin(Mul, u(4, 9), u(4, 3)), 11);
    t(bin(Shl, u(4, 9), u(1, 1)), 2);
    t(bin(Shr, u(4, 9), u(1, 1)), 4);
    t(bin(Shl, u(4, 9), u(4, 4)), 0);
    t(bin(Shr, u(4, 9), u(4, 4)), 0);
    t(bin(Shr, u(4, 9), u(8, 200)), 0);
    t(bin(Div, u(4, 9), u(4, 2)), 4);
    t(bin(Div, u(4, 15), u(4, 4)), 3);
    t(bin(Div, u(4, 3), u(4, 9)), 0);
    t(Expr::unary(UnaryOp::BitNot, u(4, 9)), 6);
    t(bin(BitXor, u(4, 15), u(4, 9)), 6);
    t(bin(BitAnd, u(4, 15), u(4, 9)), 9);
    t(bin(BitOr, u(4, 1), u(4, 6)), 7);
    // Comparisons are unsigned: 15 is the largest, not -1.
    t(bin(Gt, u(4, 15), u(4, 1)), 1);
    t(bin(Lt, u(4, 15), u(4, 1)), 0);
    t(bin(Le, u(4, 9), u(4, 9)), 1);
    t(bin(Ge, u(4, 1), u(4, 2)), 0);
    t(bin(Eq, u(4, 9), u(4, 9)), 1);
    t(bin(Ne, u(4, 9), u(4, 9)), 0);
    // Casts: narrowing keeps the low bits.
    t(Expr::cast(U4, u(8, 200)), 8);
    t(Expr::cast(B, u(4, 9)), 1);
    t(Expr::cast(B, u(4, 0)), 0);
    // Non-zero means true, whatever the low bit is.
    t(Expr::cast(B, u(4, 8)), 1);
    t(Expr::cast(B, u(8, 200)), 1);
    t(Expr::cast(U4, Expr::bool(true)), 1);
    t(Expr::cast(U8, u(4, 15)), 15);
}

#[test]
fn width_1_values() {
    let t = |e: Expr, want: u64| assert_eq!(ev(&e), Ok(want), "{e:?}");
    t(bin(Add, u(1, 1), u(1, 1)), 0);
    t(bin(Sub, u(1, 0), u(1, 1)), 1);
    t(bin(Mul, u(1, 1), u(1, 1)), 1);
    t(bin(Shl, u(1, 1), u(1, 1)), 0);
    t(bin(Shr, u(1, 1), u(1, 1)), 0);
    t(Expr::unary(UnaryOp::BitNot, u(1, 1)), 0);
    t(Expr::unary(UnaryOp::BitNot, u(1, 0)), 1);
    t(bin(Div, u(1, 1), u(1, 1)), 1);
}

#[test]
fn width_64_values() {
    let t = |e: Expr, want: u64| assert_eq!(ev(&e), Ok(want), "{e:?}");
    let max = u64::MAX;
    t(bin(Add, u(64, max), u(1, 1)), 0);
    t(bin(Sub, u(64, 0), u(1, 1)), max);
    t(bin(Mul, u(64, max), u(2, 2)), max - 1);
    t(bin(Shl, u(64, 1 << 63), u(1, 1)), 0);
    t(bin(Shl, u(64, 1), u(6, 63)), 1 << 63);
    t(bin(Shr, u(64, max), u(6, 63)), 1);
    t(bin(Shr, u(64, max), u(7, 64)), 0);
    t(bin(Div, u(64, max), u(2, 2)), max / 2);
    t(Expr::unary(UnaryOp::BitNot, u(64, 0)), max);
    t(bin(Gt, u(64, max), u(64, 1)), 1);
    // Unsigned: the all-ones value is the largest, not -1.
    t(bin(Lt, u(64, max), u(64, 1)), 0);
    t(bin(Lt, u(64, 1), u(64, max)), 1);
    t(bin(Le, u(64, max), u(64, 1)), 0);
    t(bin(Ge, u(64, 1), u(64, max)), 0);
    t(bin(Gt, u(64, 1), u(64, max)), 0);
    t(Expr::cast(U8, u(64, 0x1234)), 0x34);
}

#[test]
fn mixed_widths_widen_before_wrapping() {
    let t = |e: Expr, want: u64| assert_eq!(ev(&e), Ok(want), "{e:?}");
    t(bin(Add, u(4, 15), u(8, 200)), 215);
    t(bin(Add, u(8, 200), u(8, 100)), 44);
    t(bin(Sub, u(4, 1), u(8, 3)), 254);
    t(bin(Lt, u(4, 9), u(8, 200)), 1);
    t(bin(BitAnd, u(8, 0xff), u(4, 9)), 9);
}

#[test]
fn division_by_zero_is_an_error_and_logic_short_circuits() {
    assert_eq!(
        ev(&bin(Div, u(4, 9), u(4, 0))),
        Err(EvalError::DivisionByZero)
    );
    // An error inside an operand propagates through an enclosing operator.
    assert_eq!(
        ev(&bin(Add, u(4, 1), bin(Div, u(4, 9), u(4, 0)))),
        Err(EvalError::DivisionByZero)
    );
    // `d != 0 && 9 / d > 1`: the guard stops the division when it is false.
    let guarded = |d: u64| {
        bin(
            LogicAnd,
            bin(Ne, u(4, d), u(4, 0)),
            bin(Gt, bin(Div, u(4, 9), u(4, d)), u(1, 1)),
        )
    };
    assert_eq!(ev(&guarded(0)), Ok(0));
    assert_eq!(ev(&guarded(2)), Ok(1));
    assert_eq!(ev(&guarded(9)), Ok(0));
    let or = bin(LogicOr, Expr::bool(true), bin(Div, u(4, 1), u(4, 0)));
    assert_eq!(ev(&or), Ok(1));
    // The right operand still runs when the left does not decide.
    let or = bin(LogicOr, Expr::bool(false), bin(Div, u(4, 1), u(4, 0)));
    assert_eq!(ev(&or), Err(EvalError::DivisionByZero));
}

#[test]
fn logical_operators_read_a_uint_as_non_zero() {
    let t = |e: Expr, want: u64| assert_eq!(ev(&e), Ok(want), "{e:?}");
    t(Expr::unary(UnaryOp::LogicNot, u(4, 0)), 1);
    t(Expr::unary(UnaryOp::LogicNot, u(4, 9)), 0);
    t(bin(LogicAnd, u(4, 9), u(8, 200)), 1);
    t(bin(LogicAnd, u(4, 9), u(8, 0)), 0);
    t(bin(LogicOr, u(4, 0), u(8, 0)), 0);
    t(bin(LogicOr, u(4, 0), u(8, 3)), 1);
    // BitNot on a Bool stays a Bool.
    t(Expr::unary(UnaryOp::BitNot, Expr::bool(true)), 0);
    t(bin(BitXor, Expr::bool(true), Expr::bool(true)), 0);
}

#[test]
fn reads_come_from_the_register_and_the_variables() {
    let (c, a4, _, w8, f) = circuit();
    let register = [true, false, true];
    let values = [15, 1, 200, 1];
    let env = Env {
        register: &register,
        decls: c.vars(),
        values: &values,
    };
    let t = |e: Expr, want: u64| assert_eq!(e.eval(&env), Ok(want), "{e:?}");
    t(Expr::clbit(0), 1);
    t(Expr::clbit(1), 0);
    // Bit `i` of a register is `clbits[i]`.
    t(Expr::register(vec![0, 1, 2]), 0b101);
    t(Expr::register(vec![2, 1]), 0b01);
    t(Expr::register(vec![1, 2]), 0b10);
    t(Expr::var(a4), 15);
    t(Expr::var(w8), 200);
    t(Expr::var(f), 1);
    t(bin(Add, Expr::var(a4), Expr::var(w8)), 215);
    t(bin(Eq, Expr::register(vec![0, 1, 2]), lit(3, 5)), 1);
}

// ---------------------------------------------------------------- variables

#[test]
fn declare_var_checks_names_and_values() {
    let mut c = Circuit::new(1, 1);
    assert_eq!(c.declare_var("n", U4, 15), Ok(Var(0)));
    assert_eq!(c.declare_var("flag", B, 0), Ok(Var(1)));
    assert_eq!(
        c.declare_var("n", U8, 0),
        Err(IrError::DuplicateVar { name: "n".into() })
    );
    assert_eq!(
        c.declare_var("m", U4, 16),
        Err(IrError::InitOutOfRange {
            name: "m".into(),
            init: 16
        })
    );
    assert_eq!(
        c.declare_var("m", B, 2),
        Err(IrError::InitOutOfRange {
            name: "m".into(),
            init: 2
        })
    );
    for bad in [ClassicalType::Uint(0), ClassicalType::Uint(65)] {
        assert!(matches!(
            c.declare_var("w", bad, 0),
            Err(IrError::InitOutOfRange { .. })
        ));
    }
    assert_eq!(c.declare_var("full", U64, u64::MAX), Ok(Var(2)));
    // Failed declarations leave the table unchanged.
    let names: Vec<_> = c.vars().iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names, ["n", "flag", "full"]);
    assert_eq!(c.vars()[0].init, 15);
    assert_eq!(c.vars()[0].ty, U4);
}

#[test]
fn variables_survive_empty_like_and_bind() {
    let mut c = Circuit::new(1, 1);
    let n = c.declare_var("n", U4, 3).unwrap();
    c.rx(qcore_ir::Angle::param(0), 0).unwrap();
    c.store(Target::Var(n), Expr::uint(1)).unwrap();
    assert_eq!(c.empty_like().vars(), c.vars());
    let bound = c.bind(&[0.5]).unwrap();
    assert_eq!(bound.vars(), c.vars());
    assert_eq!(bound.ops().len(), 2);
    // The empty copy accepts ops that name the variable.
    let mut e = c.empty_like();
    e.store(Target::Var(n), Expr::uint(2)).unwrap();
}

// ---------------------------------------------------------------- store

fn store_error(c: &mut Circuit, target: Target, value: Expr) -> Option<IrError> {
    c.store(target, value).err()
}

#[test]
fn store_accepts_a_value_that_needs_no_cast() {
    let (mut c, a4, _, w8, f) = circuit();
    // A variable takes its own type, and a narrower Uint.
    c.store(Target::Var(a4), Expr::var(a4)).unwrap();
    c.store(Target::Var(w8), Expr::var(a4)).unwrap();
    c.store(Target::Var(a4), lit(2, 3)).unwrap();
    c.store(Target::Var(f), Expr::clbit(1)).unwrap();
    c.store(Target::Var(f), bin(Lt, Expr::var(a4), Expr::var(w8)))
        .unwrap();
    // A clbit takes a Bool; a register takes a Uint no wider than it.
    c.store(Target::Clbit(2), Expr::var(f)).unwrap();
    c.store(Target::Register(vec![0, 1]), lit(2, 3)).unwrap();
    c.store(Target::Register(vec![0, 1, 2]), lit(2, 3)).unwrap();
    c.store(Target::Register(vec![2, 0]), Expr::register(vec![1, 0]))
        .unwrap();
    assert_eq!(c.ops().len(), 9);
}

#[test]
fn store_refuses_a_value_that_needs_a_cast() {
    let (mut c, a4, _, w8, f) = circuit();
    let wide_into_narrow = store_error(&mut c, Target::Var(a4), Expr::var(w8));
    assert!(matches!(wide_into_narrow, Some(IrError::StoreType(_))));
    let uint_into_bool = store_error(&mut c, Target::Var(f), Expr::var(a4));
    assert!(matches!(uint_into_bool, Some(IrError::StoreType(_))));
    let bool_into_uint = store_error(&mut c, Target::Var(a4), Expr::var(f));
    assert!(matches!(bool_into_uint, Some(IrError::StoreType(_))));
    let into_clbit = store_error(&mut c, Target::Clbit(0), lit(1, 1));
    assert!(matches!(into_clbit, Some(IrError::StoreType(_))));
    // A register of 2 bits cannot take a Uint(4); the same value cast to Uint(2) is fine.
    let too_wide = store_error(&mut c, Target::Register(vec![0, 1]), Expr::var(a4));
    assert!(matches!(too_wide, Some(IrError::StoreType(_))));
    c.store(
        Target::Register(vec![0, 1]),
        Expr::cast(ClassicalType::Uint(2), Expr::var(a4)),
    )
    .unwrap();
    // A literal that does not fit its own type is an expression error.
    let literal = store_error(&mut c, Target::Var(a4), lit(2, 7));
    assert!(matches!(literal, Some(IrError::ExprType(_))));
    // Refused stores leave the circuit unchanged.
    assert_eq!(c.ops().len(), 1);
}

#[test]
fn store_checks_its_target() {
    let (mut c, _, _, _, _) = circuit();
    assert_eq!(
        store_error(&mut c, Target::Var(Var(9)), Expr::bool(true)),
        Some(IrError::UnknownVar { var: 9 })
    );
    assert_eq!(
        store_error(&mut c, Target::Clbit(3), Expr::bool(true)),
        Some(IrError::ClbitOutOfRange {
            clbit: 3,
            num_clbits: 3
        })
    );
    assert_eq!(
        store_error(&mut c, Target::Register(vec![1, 1]), lit(2, 0)),
        Some(IrError::DuplicateClbit { clbit: 1 })
    );
    assert_eq!(
        store_error(&mut c, Target::Register(vec![]), lit(1, 0)),
        Some(IrError::EmptyCondition)
    );
    assert_eq!(
        store_error(&mut c, Target::Clbit(0), Expr::var(Var(9))),
        Some(IrError::UnknownVar { var: 9 })
    );
}

#[test]
fn store_is_a_classical_op() {
    let (mut c, a4, _, _, _) = circuit();
    c.store(Target::Var(a4), lit(1, 1)).unwrap();
    let op = &c.ops()[0];
    assert!(op.qubits().is_empty());
    assert!(op.is_non_unitary());
    assert!(!op.is_block());
    // It reads the register like a condition: terminal sampling is off, readout applies.
    assert!(op.is_control_flow());
    assert!(c.has_non_unitary());
    assert!(c.has_conditions());
    assert!(!c.has_loops());
    assert!(op.bodies().is_empty());
    assert_eq!(op.angle(), None);
}

#[test]
fn a_store_is_checked_inside_blocks() {
    let (mut c, a4, _, w8, _) = circuit();
    let bad = Op::Store {
        target: Target::Var(a4),
        value: Expr::var(w8),
    };
    let good = Op::Store {
        target: Target::Var(a4),
        value: lit(1, 1),
    };
    let cond = || Condition::bit(0, true);
    assert!(matches!(
        c.if_else(cond(), vec![bad.clone()], vec![]),
        Err(IrError::StoreType(_))
    ));
    assert!(matches!(
        c.while_loop(cond(), vec![good.clone(), bad.clone()]),
        Err(IrError::StoreType(_))
    ));
    assert!(matches!(
        c.for_loop(qcore_ir::LoopRange::new(0, 2), vec![bad]),
        Err(IrError::StoreType(_))
    ));
    c.if_else(cond(), vec![good.clone()], vec![good]).unwrap();
    assert_eq!(c.ops().len(), 1);
}

// ---------------------------------------------------------------- conditions

#[test]
fn an_expression_condition_must_be_a_bool() {
    let (mut c, a4, _, _, f) = circuit();
    let body = || vec![Op::Barrier];
    c.if_else(
        Condition::expr(bin(Lt, Expr::var(a4), lit(2, 3))),
        body(),
        vec![],
    )
    .unwrap();
    c.while_loop(Condition::expr(Expr::var(f)), vec![Op::Break])
        .unwrap();
    c.if_else(Condition::expr(Expr::clbit(1)), body(), vec![])
        .unwrap();
    // A Uint reads as non-zero only through an explicit cast.
    let uint = Condition::expr(Expr::var(a4));
    assert!(matches!(
        c.if_else(uint.clone(), body(), vec![]),
        Err(IrError::StoreType(_))
    ));
    assert!(matches!(
        c.while_loop(uint, body()),
        Err(IrError::StoreType(_))
    ));
    c.if_else(
        Condition::expr(Expr::cast(B, Expr::var(a4))),
        body(),
        vec![],
    )
    .unwrap();
    assert_eq!(
        c.if_else(Condition::expr(Expr::var(Var(5))), body(), vec![])
            .err(),
        Some(IrError::UnknownVar { var: 5 })
    );
    assert!(matches!(
        c.if_else(
            Condition::expr(bin(Eq, Expr::var(f), Expr::var(a4))),
            body(),
            vec![]
        ),
        Err(IrError::ExprType(_))
    ));
}

#[test]
fn register_conditions_keep_their_rules() {
    let (mut c, _, _, _, _) = circuit();
    let body = || vec![Op::Barrier];
    c.if_else(Condition::register(vec![0, 2], 3), body(), vec![])
        .unwrap();
    assert_eq!(
        c.if_else(Condition::register(vec![0, 2], 4), body(), vec![])
            .err(),
        Some(IrError::ConditionValueOutOfRange { value: 4, len: 2 })
    );
    assert_eq!(
        c.if_else(Condition::register(vec![], 0), body(), vec![])
            .err(),
        Some(IrError::EmptyCondition)
    );
    assert_eq!(
        c.if_else(Condition::register(vec![1, 1], 0), body(), vec![])
            .err(),
        Some(IrError::DuplicateClbit { clbit: 1 })
    );
    assert_eq!(
        c.if_else(Condition::bit(3, true), body(), vec![]).err(),
        Some(IrError::ClbitOutOfRange {
            clbit: 3,
            num_clbits: 3
        })
    );
}

#[test]
fn conditions_evaluate_on_the_classical_state() {
    let (c, a4, b4, _, f) = circuit();
    let register = [true, false, true];
    let values = [15, 1, 200, 1];
    let env = Env {
        register: &register,
        decls: c.vars(),
        values: &values,
    };
    let holds = |cond: Condition| cond.eval(&env).unwrap();
    assert!(holds(Condition::bit(0, true)));
    assert!(!holds(Condition::bit(0, false)));
    assert!(holds(Condition::register(vec![0, 2], 0b11)));
    assert!(holds(Condition::register(vec![2, 1], 0b01)));
    assert!(holds(Condition::expr(Expr::var(f))));
    assert!(holds(Condition::expr(bin(
        Gt,
        Expr::var(a4),
        Expr::var(b4)
    ))));
    assert!(!holds(Condition::expr(bin(
        Eq,
        Expr::var(a4),
        Expr::var(b4)
    ))));
    assert!(holds(Condition::expr(bin(
        LogicAnd,
        Expr::clbit(0),
        Expr::unary(UnaryOp::LogicNot, Expr::clbit(1))
    ))));
    let div = Condition::expr(Expr::cast(
        B,
        bin(Div, Expr::var(a4), bin(Sub, Expr::var(b4), Expr::var(b4))),
    ));
    assert_eq!(div.eval(&env), Err(EvalError::DivisionByZero));
}

// ---------------------------------------------------------------- switch

#[test]
fn a_switch_on_an_expression_checks_its_case_values() {
    let (mut c, a4, _, _, f) = circuit();
    let case = |v: u64| Case::new(vec![v], vec![Op::Barrier]);
    // A Uint(4) value takes case values up to 15.
    c.switch_on(Value::Expr(Expr::var(a4)), vec![case(0), case(15)], vec![])
        .unwrap();
    assert_eq!(
        c.switch_on(Value::Expr(Expr::var(a4)), vec![case(16)], vec![])
            .err(),
        Some(IrError::CaseValueOutOfRange { value: 16, len: 4 })
    );
    assert_eq!(
        c.switch_on(Value::Expr(Expr::var(a4)), vec![case(3), case(3)], vec![])
            .err(),
        Some(IrError::DuplicateCaseValue { value: 3 })
    );
    // A Bool value is one bit: the cases 0 and 1.
    c.switch_on(Value::Expr(Expr::var(f)), vec![case(0), case(1)], vec![])
        .unwrap();
    assert_eq!(
        c.switch_on(Value::Expr(Expr::var(f)), vec![case(2)], vec![])
            .err(),
        Some(IrError::CaseValueOutOfRange { value: 2, len: 1 })
    );
    assert_eq!(
        c.switch_on(Value::Expr(Expr::var(Var(8))), vec![], vec![])
            .err(),
        Some(IrError::UnknownVar { var: 8 })
    );
    assert!(matches!(
        c.switch_on(
            Value::Expr(bin(Add, Expr::var(f), Expr::var(a4))),
            vec![],
            vec![]
        ),
        Err(IrError::ExprType(_))
    ));
}

#[test]
fn a_register_switch_is_unchanged() {
    let (mut c, _, _, _, _) = circuit();
    c.switch(
        vec![0, 1],
        vec![Case::new(vec![0, 3], vec![Op::Barrier])],
        vec![],
    )
    .unwrap();
    assert_eq!(
        c.switch(vec![0, 1], vec![Case::new(vec![4], vec![])], vec![])
            .err(),
        Some(IrError::CaseValueOutOfRange { value: 4, len: 2 })
    );
    assert_eq!(
        c.switch(vec![], vec![], vec![]).err(),
        Some(IrError::EmptyCondition)
    );
    let Op::Switch { value, .. } = &c.ops()[0] else {
        panic!("a switch")
    };
    assert_eq!(value, &Value::Register(vec![0, 1]));
    let register = [true, true, false];
    let env = Env::register_only(&register);
    assert_eq!(value.eval(&env), Ok(3));
    assert_eq!(Value::Expr(lit(4, 9)).eval(&env), Ok(9));
}

#[test]
fn variables_are_circuit_wide_inside_every_block() {
    let (mut c, a4, _, _, _) = circuit();
    let reads_a4 = Op::IfElse {
        condition: Condition::expr(bin(Eq, Expr::var(a4), lit(4, 15))),
        then_ops: vec![Op::Store {
            target: Target::Var(a4),
            value: lit(1, 0),
        }],
        else_ops: vec![],
    };
    let unknown = Op::Store {
        target: Target::Var(Var(4)),
        value: lit(1, 0),
    };
    c.while_loop(Condition::bit(0, true), vec![reads_a4.clone(), Op::Break])
        .unwrap();
    c.switch(
        vec![0],
        vec![Case::new(vec![0], vec![reads_a4])],
        vec![unknown.clone()],
    )
    .unwrap_err();
    assert_eq!(
        c.if_else(Condition::bit(0, true), vec![], vec![unknown])
            .err(),
        Some(IrError::UnknownVar { var: 4 })
    );
}
