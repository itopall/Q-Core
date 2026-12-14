//! Classical variables (M15) through the runtime: `Session::apply` and `apply_on`
//! (variables are not shared across calls), `run_auto`, and the per-shot memory, which
//! holds the clbit register only.

use qcore_ir::{BinaryOp::*, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target};
use qcore_rt::{run_auto, run_memory_on, run_on, Session};
use qcore_sim::{
    Backend, DensityMatrixBackend, MpsBackend, SimError, StabilizerBackend, StateVectorBackend,
};

const U2: ClassicalType = ClassicalType::Uint(2);

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

/// `reset q; n += 1; if n == 1 { x q }; measure q -> c0; c1 = (n == 1)`, with `n`
/// starting at 0: every run, and every `apply`, gives `[true, true]`.
fn once(num_qubits: usize, q: usize) -> Circuit {
    let mut c = Circuit::new(num_qubits, 2);
    let n = c.declare_var("n", U2, 0).unwrap();
    c.reset(q).unwrap();
    c.store(
        Target::Var(n),
        Expr::binary(Add, Expr::var(n), Expr::uint(1)),
    )
    .unwrap();
    c.push(Op::IfElse {
        condition: Condition::expr(Expr::binary(Eq, Expr::var(n), Expr::uint(1))),
        then_ops: vec![x(q)],
        else_ops: vec![],
    })
    .unwrap();
    c.measure(q, 0).unwrap();
    c.store(
        Target::Clbit(1),
        Expr::binary(Eq, Expr::var(n), Expr::uint(1)),
    )
    .unwrap();
    c
}

#[test]
fn a_session_resets_variables_on_every_apply() {
    let c = once(1, 0);
    for session in [
        Session::new(1, 1),
        Session::with_stabilizer(1, 1, None),
        Session::with_density_matrix(1, 1, Default::default(), None),
    ] {
        let mut s = session.unwrap();
        for _ in 0..3 {
            // A variable that survived the call would read n = 2, 3, ... here.
            assert_eq!(s.apply(&c).unwrap(), [true, true]);
        }
    }
}

#[test]
fn apply_on_carries_the_variables_to_the_mapped_circuit() {
    let c = once(1, 0);
    let mut s = Session::new(3, 5).unwrap();
    assert_eq!(s.apply_on(&c, &[2]).unwrap(), [true, true]);
    assert_eq!(s.apply_on(&c, &[1]).unwrap(), [true, true]);
    // The qubit it ran on holds the result; the others were not touched.
    assert!(s.measure(1).unwrap());
    assert!(s.measure(2).unwrap());
    assert!(!s.measure(0).unwrap());
}

#[test]
fn run_auto_runs_circuits_with_variables() {
    let c = once(1, 0);
    let run = run_auto(&c, 20, 4, None).unwrap();
    assert_eq!(run.counts.get("11"), 20);
}

#[test]
fn the_memory_holds_the_clbit_register_only() {
    let c = once(1, 0);
    let backends: Vec<Box<dyn Backend>> = vec![
        Box::new(StateVectorBackend::default()),
        Box::new(MpsBackend::default()),
        Box::new(DensityMatrixBackend::default()),
        Box::new(StabilizerBackend::default()),
    ];
    for b in &backends {
        let memory = run_memory_on(b.as_ref(), &c, 5, 9).unwrap();
        assert_eq!(memory.num_clbits(), 2);
        assert_eq!(memory.shots(), 5);
        for shot in 0..5 {
            assert_eq!(memory.shot(shot), Some(&[true, true][..]));
        }
        let counts = run_on(b.as_ref(), &c, 5, 9).unwrap();
        assert_eq!(counts.get("11"), 5);
    }
}

#[test]
fn a_session_reports_a_zero_divisor_and_stays_usable() {
    let mut bad = Circuit::new(1, 1);
    let n = bad.declare_var("n", U2, 1).unwrap();
    bad.store(
        Target::Var(n),
        Expr::binary(
            Div,
            Expr::var(n),
            Expr::binary(Sub, Expr::var(n), Expr::var(n)),
        ),
    )
    .unwrap();
    let mut s = Session::new(1, 1).unwrap();
    assert_eq!(s.apply(&bad).unwrap_err(), SimError::DivisionByZero);
    let mut ok = Circuit::new(1, 1);
    ok.x(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(s.apply(&ok).unwrap(), [true]);
}
