//! Until the execution slice of M15 lands, a run that meets a `Store` or an expression
//! fails with an error on every backend, instead of running the block wrongly.

use qcore_ir::{Circuit, ClassicalType, Condition, Expr, Gate, Op, Target, Value};
use qcore_rt::{run, run_on};
use qcore_sim::{
    Backend, DensityMatrixBackend, MpsBackend, SimError, StabilizerBackend, StateVectorBackend,
};

fn with_store() -> Circuit {
    let mut c = Circuit::new(1, 1);
    let flag = c.declare_var("flag", ClassicalType::Bool, 0).unwrap();
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.store(Target::Var(flag), Expr::clbit(0)).unwrap();
    c
}

fn with_expr_condition() -> Circuit {
    let mut c = Circuit::new(1, 1);
    c.h(0).unwrap().measure(0, 0).unwrap();
    let body = vec![Op::Gate {
        gate: Gate::X,
        target: 0,
    }];
    c.if_else(Condition::expr(Expr::clbit(0)), body, vec![])
        .unwrap();
    c
}

fn with_expr_switch() -> Circuit {
    let mut c = Circuit::new(1, 1);
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.switch_on(Value::Expr(Expr::clbit(0)), vec![], vec![])
        .unwrap();
    c
}

#[test]
fn every_backend_refuses_classical_variables_for_now() {
    let backends: Vec<(&str, Box<dyn Backend>)> = vec![
        ("statevector", Box::new(StateVectorBackend::default())),
        ("density", Box::new(DensityMatrixBackend::default())),
        ("mps", Box::new(MpsBackend::default())),
        ("stabilizer", Box::new(StabilizerBackend::default())),
    ];
    for (name, backend) in &backends {
        for (what, circuit) in [
            ("store", with_store()),
            ("expression condition", with_expr_condition()),
            ("expression switch", with_expr_switch()),
        ] {
            assert_eq!(
                run_on(backend.as_ref(), &circuit, 4, 1).err(),
                Some(SimError::UnsupportedClassical),
                "{name}: {what}"
            );
        }
    }
    assert_eq!(
        run(&with_store(), 4, 1).err(),
        Some(SimError::UnsupportedClassical)
    );
}

#[test]
fn circuits_without_variables_still_run() {
    let mut c = Circuit::new(1, 1);
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.if_else(Condition::bit(0, true), vec![Op::Barrier], vec![])
        .unwrap();
    assert_eq!(run(&c, 10, 3).unwrap().shots(), 10);
}
