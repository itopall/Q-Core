//! Shared classical state on `Session`: circuit matching (D2) and state access
//! (D1, D3) across all four session engines.

use qcore_ir::{
    BinaryOp::*, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target, Var, VarDecl,
};
use qcore_rt::Session;
use qcore_sim::SimError;

const U2: ClassicalType = ClassicalType::Uint(2);
const U3: ClassicalType = ClassicalType::Uint(3);

fn engines(n: usize, seed: u64) -> Vec<Session> {
    vec![
        Session::new(n, seed).unwrap(),
        Session::with_density_matrix(n, seed, Default::default(), None).unwrap(),
        Session::with_mps(n, seed, Default::default(), None).unwrap(),
        Session::with_stabilizer(n, seed, None).unwrap(),
    ]
}

fn decl(name: &str, ty: ClassicalType, init: u64) -> VarDecl {
    VarDecl {
        name: name.to_string(),
        ty,
        init,
    }
}

fn standard_decls() -> Vec<VarDecl> {
    vec![decl("a", U3, 0), decl("b", ClassicalType::Bool, 0)]
}

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

/// Matching circuits are accepted: fewer clbits with no vars, a prefix of the
/// session's variable declarations, the exact declarations, and no clbits or vars.
#[test]
fn matching_circuits_are_accepted() {
    let decls = standard_decls();
    for mut s in engines(1, 7) {
        s.share_classical(3, &decls).unwrap();

        // Fewer clbits (1) and no variables.
        let mut fewer = Circuit::new(1, 1);
        fewer.x(0).unwrap().measure(0, 0).unwrap();
        assert_eq!(s.apply(&fewer).unwrap(), [true]);
        assert_eq!(s.register(), [true, false, false]);

        // Prefix of the variable declarations (only `a`).
        let mut prefix = Circuit::new(1, 2);
        prefix.declare_var("a", U3, 0).unwrap();
        prefix.measure(0, 1).unwrap();
        assert_eq!(s.apply(&prefix).unwrap(), [true, true]);
        assert_eq!(s.register(), [true, true, false]);

        // Exact declarations matching the session.
        let mut exact = Circuit::new(1, 3);
        exact.declare_var("a", U3, 0).unwrap();
        exact.declare_var("b", ClassicalType::Bool, 0).unwrap();
        exact.x(0).unwrap().measure(0, 2).unwrap();
        assert_eq!(s.apply(&exact).unwrap(), [true, true, false]);
        assert_eq!(s.register(), [true, true, false]);

        // No clbits and no variables (purely unitary).
        let mut empty = Circuit::new(1, 0);
        empty.x(0).unwrap();
        assert_eq!(s.apply(&empty).unwrap(), Vec::<bool>::new());
        assert_eq!(s.register(), [true, true, false]);
    }
}

/// Mismatched circuits return `ClassicalStateMismatch` and leave the register,
/// quantum state and RNG untouched: too many clbits, wrong var name, wrong type,
/// wrong initial value, swapped order, and extra vars beyond the session's.
#[test]
fn mismatched_circuits_are_rejected_without_side_effects() {
    let decls = standard_decls();
    let flip_and_measure = |clbits: usize, vars: &[(&str, ClassicalType, u64)]| {
        let mut c = Circuit::new(2, clbits);
        for &(name, ty, init) in vars {
            c.declare_var(name, ty, init).unwrap();
        }
        c.x(0).unwrap().measure(0, 0).unwrap();
        c
    };

    let rejected = [
        // Too many clbits (4 > 3).
        flip_and_measure(4, &[]),
        // Different variable name.
        flip_and_measure(1, &[("c", U3, 0)]),
        // Different variable type.
        flip_and_measure(1, &[("a", U2, 0)]),
        // Different initial value.
        flip_and_measure(1, &[("a", U3, 1)]),
        // Variables in swapped order.
        flip_and_measure(1, &[("b", ClassicalType::Bool, 0), ("a", U3, 0)]),
        // Extra variable beyond the session's declarations.
        flip_and_measure(
            1,
            &[
                ("a", U3, 0),
                ("b", ClassicalType::Bool, 0),
                ("c", ClassicalType::Bool, 0),
            ],
        ),
    ];

    // Put qubit 1 in |+> so `sample(16)` draws from the RNG on every engine,
    // while qubit 0 stays in |0>.
    let mut prep = Circuit::new(2, 0);
    prep.h(1).unwrap();

    for mut s in engines(2, 13) {
        s.share_classical(3, &decls).unwrap();
        s.set_register(&[false, true, false]).unwrap();
        s.apply(&prep).unwrap();

        for bad in &rejected {
            let mut before = s.clone();
            assert_eq!(s.apply(bad), Err(SimError::ClassicalStateMismatch));
            assert_eq!(s.register(), [false, true, false]);
            assert_eq!(s.probability(0).unwrap(), 0.0);
            assert_eq!(s.sample(16).unwrap(), before.sample(16).unwrap());
        }
    }
}

/// Accessors round-trip register bits and variable values, `share_classical_of`
/// adopts a template's clbits and vars, and `circuit()` mirrors the shared state
/// (or has 0 clbits when no state is shared).
#[test]
fn shared_state_accessors_round_trip() {
    let mut template = Circuit::new(3, 2);
    let a = template.declare_var("a", U3, 1).unwrap();
    let b = template.declare_var("b", ClassicalType::Bool, 0).unwrap();
    template.x(0).unwrap().measure(0, 0).unwrap();

    for mut s in engines(2, 19) {
        // Without shared state, `circuit()` has 0 clbits, no vars and no ops.
        let unshared = s.circuit();
        assert_eq!(unshared.num_qubits(), 2);
        assert_eq!(unshared.num_clbits(), 0);
        assert!(unshared.vars().is_empty());
        assert!(unshared.ops().is_empty());
        assert!(s.register().is_empty());

        // `share_classical_of` copies clbit count and variable declarations only.
        s.share_classical_of(&template).unwrap();
        assert_eq!(s.register(), [false, false]);
        assert_eq!(s.value(a).unwrap(), 1);
        assert_eq!(s.value(b).unwrap(), 0);

        // `set_register` / `register` and `set_value` / `value` round-trip.
        s.set_register(&[true, false]).unwrap();
        assert_eq!(s.register(), [true, false]);
        s.set_value(a, 5).unwrap();
        s.set_value(b, 1).unwrap();
        assert_eq!(s.value(a).unwrap(), 5);
        assert_eq!(s.value(b).unwrap(), 1);

        // `circuit()` matches the session's qubits, clbits and vars with no ops.
        let c = s.circuit();
        assert_eq!(c.num_qubits(), 2);
        assert_eq!(c.num_clbits(), template.num_clbits());
        assert_eq!(c.vars(), template.vars());
        assert!(c.ops().is_empty());
    }
}

/// Accessor and setup errors return the exact `SimError` variant and leave the
/// existing shared state unchanged.
#[test]
fn accessor_errors_leave_shared_state_unchanged() {
    let decls = vec![decl("n", U2, 1), decl("flag", ClassicalType::Bool, 0)];
    let n = Var(0);
    let flag = Var(1);

    for mut s in engines(1, 23) {
        s.share_classical(2, &decls).unwrap();
        s.set_register(&[true, false]).unwrap();
        s.set_value(n, 2).unwrap();
        s.set_value(flag, 1).unwrap();

        // `set_register` with wrong length.
        assert_eq!(
            s.set_register(&[true]),
            Err(SimError::ClassicalStateMismatch)
        );
        assert_eq!(
            s.set_register(&[true, false, true]),
            Err(SimError::ClassicalStateMismatch)
        );
        assert_eq!(s.register(), [true, false]);

        // `set_value` with out-of-range values.
        assert_eq!(
            s.set_value(n, 4),
            Err(SimError::ValueOutOfRange { value: 4, ty: U2 })
        );
        assert_eq!(s.value(n).unwrap(), 2);
        assert_eq!(
            s.set_value(flag, 2),
            Err(SimError::ValueOutOfRange {
                value: 2,
                ty: ClassicalType::Bool,
            })
        );
        assert_eq!(s.value(flag).unwrap(), 1);

        // Unknown variable id.
        assert_eq!(s.value(Var(9)), Err(SimError::ClassicalStateMismatch));
        assert_eq!(
            s.set_value(Var(9), 0),
            Err(SimError::ClassicalStateMismatch)
        );

        // `share_classical` with duplicate names keeps previous shared state.
        let dup = vec![decl("x", U2, 0), decl("x", ClassicalType::Bool, 0)];
        assert_eq!(
            s.share_classical(1, &dup),
            Err(SimError::ClassicalStateMismatch)
        );
        assert_eq!(s.register(), [true, false]);
        assert_eq!(s.value(n).unwrap(), 2);
        assert_eq!(s.value(flag).unwrap(), 1);

        // `share_classical` with out-of-range init keeps previous shared state.
        let bad_init = vec![decl("x", U2, 4)];
        assert_eq!(
            s.share_classical(1, &bad_init),
            Err(SimError::ValueOutOfRange { value: 4, ty: U2 })
        );
        assert_eq!(s.register(), [true, false]);
        assert_eq!(s.value(n).unwrap(), 2);
        assert_eq!(s.value(flag).unwrap(), 1);
    }
}

/// Register bits written by `set_register` and variable values written by
/// `set_value` are visible to conditions in the next `apply` call.
#[test]
fn register_and_variable_writes_are_visible_to_next_call() {
    // Branch on c0: `if c0 { x(0) }; measure(0, 1)`.
    let mut reg_circuit = Circuit::new(1, 2);
    reg_circuit
        .push(Op::IfElse {
            condition: Condition::bit(0, true),
            then_ops: vec![x(0)],
            else_ops: vec![],
        })
        .unwrap();
    reg_circuit.measure(0, 1).unwrap();

    for mut s in engines(1, 29) {
        s.share_classical(2, &[]).unwrap();
        s.set_register(&[true, false]).unwrap();
        assert_eq!(s.apply(&reg_circuit).unwrap(), [true, true]);
        assert_eq!(s.register(), [true, true]);
    }

    // Branch on variable `n`: `if n == 2 { x(0) }; measure(0, 0)`.
    let mut var_circuit = Circuit::new(1, 1);
    let n = var_circuit.declare_var("n", U2, 0).unwrap();
    var_circuit
        .push(Op::IfElse {
            condition: Condition::expr(Expr::binary(Eq, Expr::var(n), Expr::uint(2))),
            then_ops: vec![x(0)],
            else_ops: vec![],
        })
        .unwrap();
    var_circuit.measure(0, 0).unwrap();

    for mut s in engines(1, 31) {
        s.share_classical_of(&var_circuit).unwrap();
        s.set_value(n, 2).unwrap();
        assert_eq!(s.apply(&var_circuit).unwrap(), [true]);
        assert_eq!(s.register(), [true]);
        assert_eq!(s.value(n).unwrap(), 2);
    }
}

/// Cloning a session copies its shared classical state: applying a measuring
/// circuit or calling `set_value` on one session does not affect the other.
#[test]
fn cloned_shared_session_diverges_independently() {
    let decls = vec![decl("n", U3, 0)];
    let n = Var(0);
    let mut flip_measure = Circuit::new(1, 2);
    flip_measure.x(0).unwrap().measure(0, 0).unwrap();

    for mut original in engines(1, 37) {
        original.share_classical(2, &decls).unwrap();
        let mut cloned = original.clone();

        assert_eq!(cloned.apply(&flip_measure).unwrap(), [true, false]);
        assert_eq!(original.register(), [false, false]);
        assert_eq!(cloned.register(), [true, false]);

        cloned.set_value(n, 5).unwrap();
        assert_eq!(original.value(n).unwrap(), 0);
        assert_eq!(cloned.value(n).unwrap(), 5);

        original.set_value(n, 3).unwrap();
        assert_eq!(original.value(n).unwrap(), 3);
        assert_eq!(cloned.value(n).unwrap(), 5);
    }
}

/// `apply_on` shares the session's classical register and variables across
/// narrower mapped circuits and plain `apply`, while leaving qubit mapping
/// intact and `measure` separate from the shared register.
#[test]
fn apply_on_reads_and_writes_shared_state() {
    let mut template = Circuit::new(1, 2);
    let k = template.declare_var("k", U2, 0).unwrap();

    // First call (mapped to qubit 2): flip, measure into c0, store k = 2.
    let mut first = Circuit::new(1, 2);
    let k_first = first.declare_var("k", U2, 0).unwrap();
    first
        .x(0)
        .unwrap()
        .measure(0, 0)
        .unwrap()
        .store(Target::Var(k_first), Expr::uint(2))
        .unwrap();

    // Second call (mapped to qubit 1): both conditions hold, so the two X
    // gates cancel; measure into c1 (0), then store k = 3.
    let mut second = Circuit::new(1, 2);
    let k_second = second.declare_var("k", U2, 0).unwrap();
    second
        .push(Op::IfElse {
            condition: Condition::bit(0, true),
            then_ops: vec![x(0)],
            else_ops: vec![],
        })
        .unwrap();
    second
        .push(Op::IfElse {
            condition: Condition::expr(Expr::binary(Eq, Expr::var(k_second), Expr::uint(2))),
            then_ops: vec![x(0)],
            else_ops: vec![],
        })
        .unwrap();
    second
        .measure(0, 1)
        .unwrap()
        .store(Target::Var(k_second), Expr::uint(3))
        .unwrap();

    // Third call (plain `apply` on all 3 qubits): reads k == 3, flips qubit 0,
    // measures into c1.
    let mut third = Circuit::new(3, 2);
    let k_third = third.declare_var("k", U2, 0).unwrap();
    third
        .push(Op::IfElse {
            condition: Condition::expr(Expr::binary(Eq, Expr::var(k_third), Expr::uint(3))),
            then_ops: vec![x(0)],
            else_ops: vec![],
        })
        .unwrap();
    third.measure(0, 1).unwrap();

    for mut s in engines(3, 41) {
        s.share_classical_of(&template).unwrap();

        assert_eq!(s.apply_on(&first, &[2]).unwrap(), [true, false]);
        assert_eq!(s.register(), [true, false]);
        assert_eq!(s.value(k).unwrap(), 2);

        assert_eq!(s.apply_on(&second, &[1]).unwrap(), [true, false]);
        assert_eq!(s.register(), [true, false]);
        assert_eq!(s.value(k).unwrap(), 3);

        assert_eq!(s.apply(&third).unwrap(), [true, true]);
        assert_eq!(s.register(), [true, true]);
        assert_eq!(s.value(k).unwrap(), 3);

        // Qubit 2 was flipped once by the first call; `measure` leaves the
        // shared register untouched.
        assert!(s.measure(2).unwrap());
        assert_eq!(s.register(), [true, true]);
        assert_eq!(s.value(k).unwrap(), 3);
    }
}

/// M21 (`docs/classical-extensions.md` D3): a shared `Float` variable reads and writes
/// as an `f64` (NaN and infinities included), keeps its bit pattern through `value`,
/// and steers a later call; the `f64` accessors refuse a variable that is not a float.
#[test]
fn shared_float_variables_read_and_write_as_f64() {
    let mut template = Circuit::new(1, 1);
    let a = template.declare_var("a", U3, 0).unwrap();
    let x = template.declare_float_var("x", 0.5).unwrap();
    for mut s in engines(1, 7) {
        s.share_classical_of(&template).unwrap();
        assert_eq!(s.value_f64(x).unwrap(), 0.5);
        assert_eq!(s.value(x).unwrap(), 0.5f64.to_bits());
        for v in [-0.0, f64::INFINITY, 1e-310] {
            s.set_value_f64(x, v).unwrap();
            assert_eq!(s.value(x).unwrap(), v.to_bits());
        }
        s.set_value_f64(x, f64::NAN).unwrap();
        assert!(s.value_f64(x).unwrap().is_nan());
        assert_eq!(s.value_f64(a), Err(SimError::ClassicalStateMismatch));
        assert_eq!(
            s.set_value_f64(a, 1.0),
            Err(SimError::ClassicalStateMismatch)
        );
        assert_eq!(s.value(a).unwrap(), 0);

        // x = -x, then `x(0)` when x < -1.5 and bit 1 of `a` is set.
        s.set_value_f64(x, 2.0).unwrap();
        s.set_value(a, 0b010).unwrap();
        let mut c = s.circuit();
        c.push(Op::Store {
            target: Target::Var(x),
            value: Expr::unary(qcore_ir::UnaryOp::Negate, Expr::var(x)),
        })
        .unwrap();
        c.push(Op::IfElse {
            condition: Condition::expr(Expr::binary(
                LogicAnd,
                Expr::binary(Lt, Expr::var(x), Expr::float(-1.5)),
                Expr::index(Expr::var(a), Expr::uint(1)),
            )),
            then_ops: vec![x_gate()],
            else_ops: vec![],
        })
        .unwrap();
        c.measure(0, 0).unwrap();
        assert_eq!(s.apply(&c).unwrap(), [true]);
        assert_eq!(s.value_f64(x).unwrap(), -2.0);
    }
}

fn x_gate() -> Op {
    Op::Gate {
        gate: Gate::X,
        target: 0,
    }
}
