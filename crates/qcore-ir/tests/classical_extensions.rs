//! M21 IR: typing and value rules of `Float`, `Negate` and `Index`
//! (`docs/classical-extensions.md` D1, D2).

use qcore_ir::{
    BinaryOp::{self, *},
    Case, Circuit, ClassicalType, Condition, Env, EvalError, Expr, IrError, Op, Target, UnaryOp,
    Value, Var, VarDecl,
};

const F: ClassicalType = ClassicalType::Float;
const B: ClassicalType = ClassicalType::Bool;
const U4: ClassicalType = ClassicalType::Uint(4);

fn bin(op: BinaryOp, a: Expr, b: Expr) -> Expr {
    Expr::binary(op, a, b)
}

fn neg(e: Expr) -> Expr {
    Expr::unary(UnaryOp::Negate, e)
}

fn f(v: f64) -> Expr {
    Expr::float(v)
}

/// A circuit with 3 clbits and `x = 1.5` (float), `u = 5` (uint[4]), `b = true`.
fn circuit() -> (Circuit, Var, Var, Var) {
    let mut c = Circuit::new(1, 3);
    let x = c.declare_float_var("x", 1.5).unwrap();
    let u = c.declare_var("u", U4, 5).unwrap();
    let b = c.declare_var("b", B, 1).unwrap();
    (c, x, u, b)
}

fn ty(c: &Circuit, e: &Expr) -> Result<ClassicalType, IrError> {
    e.ty(c.num_clbits(), c.vars())
}

/// The value of a closed expression (literals only).
fn ev(e: &Expr) -> Result<u64, EvalError> {
    e.eval(&Env::register_only(&[]))
}

fn evf(e: &Expr) -> f64 {
    f64::from_bits(ev(e).unwrap())
}

fn refused(r: Result<ClassicalType, IrError>) -> bool {
    matches!(r, Err(IrError::ExprType(_)))
}

// ---------------------------------------------------------------- typing

#[test]
fn float_typing_follows_qiskit() {
    let (c, x, u, b) = circuit();
    let (x, u, b) = (Expr::var(x), Expr::var(u), Expr::var(b));
    for op in [Add, Sub, Mul, Div] {
        assert_eq!(ty(&c, &bin(op, x.clone(), f(2.0))), Ok(F), "{op:?}");
    }
    for op in [Eq, Ne, Lt, Le, Gt, Ge] {
        assert_eq!(ty(&c, &bin(op, x.clone(), f(2.0))), Ok(B), "{op:?}");
    }
    assert_eq!(ty(&c, &neg(x.clone())), Ok(F));
    // Casts in every direction Qiskit allows.
    assert_eq!(ty(&c, &Expr::cast(F, u.clone())), Ok(F));
    assert_eq!(ty(&c, &Expr::cast(F, b.clone())), Ok(F));
    assert_eq!(ty(&c, &Expr::cast(U4, x.clone())), Ok(U4));
    assert_eq!(ty(&c, &Expr::cast(B, x.clone())), Ok(B));
    // Refused: mixing kinds without a cast, bit, shift and logical operators on a
    // float, negating a uint or a bool.
    for op in [Add, Sub, Mul, Div, Eq, Ne, Lt, Ge] {
        assert!(refused(ty(&c, &bin(op, x.clone(), u.clone()))), "{op:?}");
        assert!(refused(ty(&c, &bin(op, u.clone(), x.clone()))), "{op:?}");
        assert!(
            refused(ty(&c, &bin(op, x.clone(), Expr::uint(1)))),
            "{op:?}"
        );
    }
    for op in [BitAnd, BitOr, BitXor, LogicAnd, LogicOr, Shl, Shr] {
        assert!(refused(ty(&c, &bin(op, x.clone(), f(1.0)))), "{op:?}");
    }
    assert!(refused(ty(&c, &bin(LogicAnd, b.clone(), x.clone()))));
    assert!(refused(ty(&c, &Expr::unary(UnaryOp::BitNot, x.clone()))));
    assert!(refused(ty(&c, &Expr::unary(UnaryOp::LogicNot, x.clone()))));
    assert!(refused(ty(&c, &neg(u.clone()))));
    assert!(refused(ty(&c, &neg(b))));
    assert!(refused(ty(&c, &neg(Expr::uint(3)))));
}

#[test]
fn float_literals_and_initial_values_may_be_infinite_but_not_nan() {
    let (c, ..) = circuit();
    // A NaN payload of either sign is refused: OpenQASM (and Qiskit) has no literal for it.
    for v in [f64::NAN, -f64::NAN] {
        assert!(refused(ty(&c, &f(v))), "{v}");
        let mut d = Circuit::new(1, 0);
        assert!(matches!(
            d.declare_float_var("v", v),
            Err(IrError::InitOutOfRange { .. })
        ));
    }
    // Qiskit writes an infinite value as `inf` / `-inf`, so both are literals.
    for v in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(ty(&c, &f(v)), Ok(F), "{v}");
        let mut d = Circuit::new(1, 0);
        let var = d.declare_float_var("v", v).unwrap();
        assert_eq!(d.vars()[var.0 as usize].init, v.to_bits());
    }
    assert_eq!(ty(&c, &f(-0.0)), Ok(F));
    assert_eq!(ty(&c, &f(5e-324)), Ok(F));
    let mut d = Circuit::new(1, 0);
    let v = d.declare_float_var("v", -2.5).unwrap();
    assert_eq!(
        d.vars()[v.0 as usize],
        VarDecl {
            name: "v".into(),
            ty: F,
            init: (-2.5f64).to_bits()
        }
    );
}

#[test]
fn stores_conditions_and_switches_keep_floats_apart() {
    let (mut c, x, u, _) = circuit();
    // A float stores into a float only; a float condition or switch needs a cast.
    assert!(c
        .push(Op::Store {
            target: Target::Var(x),
            value: neg(Expr::var(x))
        })
        .is_ok());
    for (target, value) in [
        (Target::Var(u), Expr::var(x)),
        (Target::Var(x), Expr::var(u)),
        (Target::Clbit(0), Expr::var(x)),
    ] {
        assert!(matches!(
            c.push(Op::Store { target, value }),
            Err(IrError::StoreType(_))
        ));
    }
    assert!(matches!(
        c.if_else(Condition::expr(Expr::var(x)), vec![], vec![]),
        Err(IrError::StoreType(_))
    ));
    assert!(c
        .if_else(Condition::expr(Expr::cast(B, Expr::var(x))), vec![], vec![])
        .is_ok());
    let switch = |value| Op::Switch {
        value,
        cases: vec![Case {
            values: vec![1],
            body: vec![],
        }],
        default: vec![],
    };
    assert!(matches!(
        c.push(switch(Value::Expr(Expr::var(x)))),
        Err(IrError::ExprType(_))
    ));
    assert!(c
        .push(switch(Value::Expr(Expr::cast(U4, Expr::var(x)))))
        .is_ok());
}

#[test]
fn index_typing() {
    let (mut c, x, u, b) = circuit();
    let reg = Expr::register(vec![0, 1, 2]);
    assert_eq!(ty(&c, &Expr::index(reg.clone(), Expr::uint(2))), Ok(B));
    assert_eq!(
        ty(&c, &Expr::index(Expr::var(u), Expr::register(vec![0, 1]))),
        Ok(B)
    );
    // Any uint value may be indexed, e.g. a sum.
    assert_eq!(
        ty(
            &c,
            &Expr::index(bin(Add, Expr::var(u), Expr::uint(1)), Expr::uint(3))
        ),
        Ok(B)
    );
    // A bool or float target, a bool or float index are refused.
    assert!(refused(ty(&c, &Expr::index(Expr::var(b), Expr::uint(0)))));
    assert!(refused(ty(&c, &Expr::index(Expr::var(x), Expr::uint(0)))));
    assert!(refused(ty(&c, &Expr::index(reg.clone(), Expr::bool(true)))));
    assert!(refused(ty(&c, &Expr::index(reg.clone(), f(0.0)))));
    // A literal index at or past the width is refused; a computed one is left to the run.
    assert_eq!(
        ty(&c, &Expr::index(reg.clone(), Expr::uint(3))),
        Err(IrError::IndexOutOfRange { index: 3, width: 3 })
    );
    assert_eq!(
        ty(&c, &Expr::index(Expr::var(u), Expr::uint(7))),
        Err(IrError::IndexOutOfRange { index: 7, width: 4 })
    );
    assert_eq!(ty(&c, &Expr::index(reg, Expr::register(vec![0, 1]))), Ok(B));
    // `Target::Index` writes one bit of a uint variable, a bool.
    let store = |target, value| Op::Store { target, value };
    assert!(c
        .push(store(Target::Index(u, Expr::uint(3)), Expr::bool(true)))
        .is_ok());
    assert!(c
        .push(store(Target::Index(u, Expr::var(u)), Expr::clbit(0)))
        .is_ok());
    assert!(matches!(
        c.push(store(Target::Index(u, Expr::uint(4)), Expr::bool(true))),
        Err(IrError::IndexOutOfRange { index: 4, width: 4 })
    ));
    assert!(matches!(
        c.push(store(Target::Index(u, Expr::uint(0)), Expr::var(u))),
        Err(IrError::StoreType(_))
    ));
    for var in [b, x] {
        assert!(matches!(
            c.push(store(Target::Index(var, Expr::uint(0)), Expr::bool(true))),
            Err(IrError::ExprType(_))
        ));
    }
}

// ---------------------------------------------------------------- values

#[test]
fn float_arithmetic_is_ieee_binary64() {
    assert_eq!(evf(&bin(Add, f(0.1), f(0.2))), 0.1 + 0.2);
    assert_ne!(evf(&bin(Add, f(0.1), f(0.2))), 0.3);
    assert_eq!(evf(&bin(Mul, bin(Div, f(1.0), f(3.0)), f(3.0))), 1.0);
    assert_eq!(evf(&bin(Sub, f(0.2), f(0.1))), 0.1);
    // Division by zero gives ±inf or NaN, not an error.
    assert_eq!(evf(&bin(Div, f(1.0), f(0.0))), f64::INFINITY);
    assert_eq!(evf(&bin(Div, f(-1.0), f(0.0))), f64::NEG_INFINITY);
    assert_eq!(evf(&bin(Div, f(1.0), f(-0.0))), f64::NEG_INFINITY);
    assert!(evf(&bin(Div, f(0.0), f(0.0))).is_nan());
    // Overflow and underflow, subnormals.
    assert_eq!(evf(&bin(Mul, f(1e308), f(10.0))), f64::INFINITY);
    assert_eq!(evf(&bin(Div, f(1e-320), f(1e10))), 0.0);
    let sub = evf(&bin(Mul, f(2.5e-300), f(1e-10)));
    assert!(sub > 0.0 && !sub.is_normal());
    // Negation flips the sign bit, of zero too.
    assert_eq!(ev(&neg(f(0.0))).unwrap(), (-0.0f64).to_bits());
    assert_eq!(evf(&neg(f(-2.5))), 2.5);
    assert_eq!(ev(&bin(Eq, neg(f(0.0)), f(0.0))), Ok(1));
}

#[test]
fn float_comparisons_follow_ieee_with_nan() {
    let nan = || bin(Div, f(0.0), f(0.0));
    for op in [Eq, Lt, Le, Gt, Ge] {
        assert_eq!(ev(&bin(op, nan(), f(1.0))), Ok(0), "{op:?}");
        assert_eq!(ev(&bin(op, nan(), nan())), Ok(0), "{op:?}");
    }
    assert_eq!(ev(&bin(Ne, nan(), nan())), Ok(1));
    assert_eq!(ev(&bin(Lt, f(-1.0), f(0.5))), Ok(1));
    assert_eq!(ev(&bin(Ge, f(0.5), f(0.5))), Ok(1));
}

#[test]
fn casts_at_the_edges() {
    let to = |ty, e| Expr::cast(ty, e);
    // uint/bool → float rounds to nearest; 2^53 + 1 is not representable.
    assert_eq!(
        evf(&to(F, Expr::uint_of(54, (1 << 53) + 1))),
        9_007_199_254_740_992.0
    );
    assert_eq!(
        evf(&to(F, Expr::uint(u64::MAX))),
        18_446_744_073_709_551_616.0
    );
    assert_eq!(evf(&to(F, Expr::bool(true))), 1.0);
    // float → bool is x != 0.0: NaN is true, -0.0 false.
    assert_eq!(ev(&to(B, bin(Div, f(0.0), f(0.0)))), Ok(1));
    assert_eq!(ev(&to(B, f(-0.0))), Ok(0));
    assert_eq!(ev(&to(B, f(5e-324))), Ok(1));
    // float → uint truncates toward zero and must fit.
    assert_eq!(ev(&to(U4, f(2.9))), Ok(2));
    assert_eq!(ev(&to(U4, f(15.99))), Ok(15));
    assert_eq!(ev(&to(U4, f(-0.5))), Ok(0));
    assert_eq!(ev(&to(U4, f(-0.0))), Ok(0));
    let out = |v: f64, to| EvalError::CastOutOfRange {
        bits: v.to_bits(),
        to,
    };
    assert_eq!(ev(&to(U4, f(16.0))), Err(out(16.0, U4)));
    assert_eq!(ev(&to(U4, f(-1.0))), Err(out(-1.0, U4)));
    let inf = bin(Div, f(1.0), f(0.0));
    assert_eq!(ev(&to(U4, inf)), Err(out(f64::INFINITY, U4)));
    assert!(matches!(
        ev(&to(U4, bin(Div, f(0.0), f(0.0)))),
        Err(EvalError::CastOutOfRange { .. })
    ));
    // The 64-bit limit: 2^64 does not fit, the largest float below it does.
    let u64t = ClassicalType::Uint(64);
    assert_eq!(
        ev(&to(u64t, f(18_446_744_073_709_551_616.0))),
        Err(out(18_446_744_073_709_551_616.0, u64t))
    );
    let below = f64::from_bits(18_446_744_073_709_551_616.0f64.to_bits() - 1);
    assert_eq!(ev(&to(u64t, f(below))), Ok(below as u64));
    assert_eq!(ev(&to(ClassicalType::Uint(1), f(1.0))), Ok(1));
}

#[test]
fn index_reads_bits_from_the_least_significant() {
    // 0b0110 = 6: bits 1 and 2 set.
    let six = Expr::uint_of(4, 6);
    let bits: Vec<u64> = (0..4)
        .map(|k| ev(&Expr::index(six.clone(), Expr::uint(k))).unwrap())
        .collect();
    assert_eq!(bits, [0, 1, 1, 0]);
    // A register's bit k is clbits[k].
    let register = [true, false, true];
    let env = Env::register_only(&register);
    let reg = Expr::register(vec![2, 1, 0]);
    let read = |k| Expr::index(reg.clone(), Expr::uint(k)).eval(&env).unwrap();
    assert_eq!([read(0), read(1), read(2)], [1, 0, 1]);
    let reg = Expr::register(vec![1, 2, 0]);
    assert_eq!(Expr::index(reg, Expr::uint(0)).eval(&env), Ok(0));
    // A computed index past the width fails the evaluation.
    let past = Expr::index(six, bin(Add, Expr::uint_of(3, 3), Expr::uint(1)));
    assert_eq!(
        ev(&past),
        Err(EvalError::IndexOutOfRange { index: 4, width: 4 })
    );
}

#[test]
fn an_index_store_sets_one_bit_and_keeps_the_others() {
    let decls = [
        VarDecl {
            name: "u".into(),
            ty: U4,
            init: 0,
        },
        VarDecl {
            name: "k".into(),
            ty: ClassicalType::Uint(3),
            init: 0,
        },
    ];
    let mut register = [false];
    let mut values = [0b1010, 2];
    let u = Var(0);
    let k = Expr::var(Var(1));
    // u[k] = true with k = 2: 0b1010 → 0b1110.
    Target::Index(u, k.clone())
        .write(1, &mut register, &decls, &mut values)
        .unwrap();
    assert_eq!(values, [0b1110, 2]);
    // u[3] = false: 0b1110 → 0b0110.
    Target::Index(u, Expr::uint(3))
        .write(0, &mut register, &decls, &mut values)
        .unwrap();
    assert_eq!(values, [0b0110, 2]);
    // u[k] with k = 4 is past the width: an error, nothing written.
    values[1] = 4;
    assert_eq!(
        Target::Index(u, k).write(1, &mut register, &decls, &mut values),
        Err(EvalError::IndexOutOfRange { index: 4, width: 4 })
    );
    assert_eq!(values, [0b0110, 4]);
}
