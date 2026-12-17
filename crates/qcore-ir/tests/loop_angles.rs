//! M21 IR: `Angle::Loop`, a `for` loop's value in a gate angle
//! (`docs/classical-extensions.md` D1, D2).

use qcore_ir::{Angle, Circuit, Condition, Gate, IrError, LoopRange, Op};

fn lv(up: u8, coeff: f64, offset: f64) -> Angle {
    Angle::Loop { up, coeff, offset }
}

fn rz(angle: Angle) -> Op {
    Op::Gate {
        gate: Gate::Rz(angle),
        target: 0,
    }
}

fn for_(body: Vec<Op>) -> Op {
    Op::For {
        range: LoopRange::new(0, 2),
        body,
    }
}

fn while_(body: Vec<Op>) -> Op {
    Op::While {
        condition: Condition::bit(0, false),
        body,
    }
}

fn push(op: Op) -> Result<(), IrError> {
    Circuit::new(2, 1).push(op).map(|_| ())
}

fn out_of_scope(up: u8) -> Result<(), IrError> {
    Err(IrError::LoopVarOutOfScope { up })
}

#[test]
fn a_loop_angle_needs_a_for_loop_that_far_out() {
    // At the top level, in a `while` or an `if`: no `for` encloses it.
    assert_eq!(push(rz(lv(0, 1.0, 0.0))), out_of_scope(0));
    assert_eq!(push(while_(vec![rz(lv(0, 1.0, 0.0))])), out_of_scope(0));
    let if_op = |body| Op::IfElse {
        condition: Condition::bit(0, true),
        then_ops: body,
        else_ops: vec![],
    };
    assert_eq!(push(if_op(vec![rz(lv(0, 1.0, 0.0))])), out_of_scope(0));
    // One `for`: `up` 0 only, also through an `if` or a `while` inside it.
    assert_eq!(push(for_(vec![rz(lv(0, 1.0, 0.0))])), Ok(()));
    assert_eq!(push(for_(vec![rz(lv(1, 1.0, 0.0))])), out_of_scope(1));
    assert_eq!(push(for_(vec![if_op(vec![rz(lv(0, 1.0, 0.0))])])), Ok(()));
    assert_eq!(push(for_(vec![while_(vec![rz(lv(0, 1.0, 0.0))])])), Ok(()));
    assert_eq!(
        push(for_(vec![while_(vec![rz(lv(1, 1.0, 0.0))])])),
        out_of_scope(1)
    );
    // Two nested `for`s: `up` 0 and 1; an `mcp` angle is checked the same way.
    let mcp = |lambda| Op::Mcp {
        qubits: vec![0, 1],
        lambda,
    };
    assert_eq!(push(for_(vec![for_(vec![mcp(lv(1, 1.0, 0.0))])])), Ok(()));
    assert_eq!(
        push(for_(vec![for_(vec![mcp(lv(2, 1.0, 0.0))])])),
        out_of_scope(2)
    );
    assert_eq!(push(for_(vec![mcp(lv(255, 1.0, 0.0))])), out_of_scope(255));
}

#[test]
fn a_loop_body_takes_any_loop_angle_and_is_checked_again_in_its_loop() {
    // The `for` a body is built for is not known yet: any `up` passes at its top level,
    // and a nested `for` adds one level as usual.
    let mut body = Circuit::loop_body(2, 1);
    body.push(rz(lv(1, 1.0, 0.0))).unwrap();
    body.push(for_(vec![rz(lv(3, 1.0, 0.0))])).unwrap();
    // In a circuit, the body's ops are checked against the loops that hold them.
    let mut c = Circuit::new(2, 1);
    assert_eq!(
        c.for_loop(LoopRange::new(0, 3), body.ops().to_vec())
            .map(|_| ()),
        out_of_scope(1)
    );
    assert_eq!(
        c.for_loop(
            LoopRange::new(0, 3),
            vec![for_(vec![for_(body.ops().to_vec())])]
        )
        .map(|_| ()),
        Ok(())
    );
}

#[test]
fn loop_angles_must_be_finite_and_are_not_parameters() {
    for (coeff, offset) in [
        (f64::NAN, 0.0),
        (1.0, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0),
    ] {
        assert_eq!(
            push(for_(vec![rz(lv(0, coeff, offset))])),
            Err(IrError::NonFiniteAngle)
        );
    }
    let mut c = Circuit::new(1, 0);
    c.for_loop(
        LoopRange::new(0, 2),
        vec![rz(lv(0, 0.5, 0.25)), rz(Angle::param(1))],
    )
    .unwrap();
    // A loop angle needs no parameter and `bind` leaves it to the run.
    assert_eq!(c.num_params(), 2);
    let bound = c.bind(&[0.1, 0.2]).unwrap();
    let Op::For { body, .. } = &bound.ops()[0] else {
        panic!("a for loop")
    };
    assert_eq!(body[0], rz(lv(0, 0.5, 0.25)));
    assert_eq!(body[1], rz(Angle::Value(0.2)));
    assert_eq!(lv(0, 0.5, 0.25).value(), None);
    // `scaled` scales the coefficient and the offset.
    assert_eq!(lv(2, 0.5, 0.25).scaled(-2.0), lv(2, -1.0, -0.5));
    assert_eq!(Angle::loop_var(0.3), lv(0, 0.3, 0.0));
}

#[test]
fn binding_is_one_multiply_then_one_add() {
    // 0.1 + 0.3 × 3 rounds after the product and again after the sum: no fused
    // multiply-add, whose single rounding gives a different last bit here.
    let want = 0.1 + 0.3 * 3.0;
    assert_ne!(want, 0.3f64.mul_add(3.0, 0.1));
    assert_eq!(
        lv(4, 0.3, 0.1).bind_loop(|up| {
            assert_eq!(up, 4);
            3
        }),
        Angle::Value(want)
    );
    assert_eq!(lv(0, -0.25, 0.0).bind_loop(|_| -8), Angle::Value(2.0));
    assert_eq!(Angle::Value(1.5).bind_loop(|_| 7), Angle::Value(1.5));
    assert_eq!(Angle::param(0).bind_loop(|_| 7), Angle::param(0));
    // On ops: rotations and `mcp` get their angle bound, other ops stay as they are.
    let mcp = Op::Mcp {
        qubits: vec![0, 2],
        lambda: lv(0, 2.0, 1.0),
    };
    assert_eq!(
        mcp.bind_loop_angle(3),
        Op::Mcp {
            qubits: vec![0, 2],
            lambda: Angle::Value(7.0)
        }
    );
    assert_eq!(
        rz(lv(1, -1.0, 0.0)).bind_loop_angle(5),
        rz(Angle::Value(-5.0))
    );
    let h = Op::Gate {
        gate: Gate::H,
        target: 1,
    };
    assert_eq!(h.bind_loop_angle(5), h);
}
