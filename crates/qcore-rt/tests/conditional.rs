//! Conditional blocks through the runtime: `run_auto` and sessions (M11).

use qcore_ir::{Circuit, Condition, Gate, Op};
use qcore_rt::{run_auto, run_on, Method, Session};
use qcore_sim::{Backend, MpsBackend, StabilizerBackend, StateVectorBackend};

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

/// `h q0`, measure it, and on 1 flip the rest of the line with CX steps conditioned on
/// the same bit; `ry` keeps it off the stabilizer when `clifford` is false.
fn fan_out(n: usize, clifford: bool) -> Circuit {
    let mut c = Circuit::new(n, n);
    c.h(0).unwrap().measure(0, 0).unwrap();
    if !clifford {
        c.ry(0.4, 1).unwrap();
    }
    let body: Vec<Op> = (1..n).map(x).collect();
    c.if_else(Condition::bit(0, true), body, vec![]).unwrap();
    for q in 1..n {
        c.measure(q, q).unwrap();
    }
    c
}

#[test]
fn run_auto_counts_equal_an_explicit_run_with_the_reported_method() {
    let cases: [(Circuit, Method, Box<dyn Backend>); 3] = [
        (
            fan_out(4, true),
            Method::Stabilizer,
            Box::new(StabilizerBackend::default()),
        ),
        (
            fan_out(4, false),
            Method::StateVector,
            Box::new(StateVectorBackend::default()),
        ),
        (
            fan_out(22, false),
            Method::Mps,
            Box::new(MpsBackend::default()),
        ),
    ];
    for (c, method, backend) in cases {
        let auto = run_auto(&c, 300, 5, None).unwrap();
        assert_eq!(auto.method, method);
        assert_eq!(auto.counts, run_on(backend.as_ref(), &c, 300, 5).unwrap());
        // The block runs exactly when q0 reads 1, so the highest clbit (written first in
        // the bitstring) equals clbit 0 (written last).
        for (bits, _) in auto.counts.iter() {
            assert_eq!(bits.chars().next(), bits.chars().last(), "{bits}");
        }
    }
}

#[test]
fn apply_on_moves_the_qubits_inside_blocks() {
    let mut c = Circuit::new(2, 2);
    c.x(0).unwrap().measure(0, 0).unwrap();
    c.if_else(Condition::bit(0, true), vec![x(1)], vec![x(0)])
        .unwrap();
    c.measure(1, 1).unwrap();
    let mut s = Session::new(4, 0).unwrap();
    assert_eq!(s.apply_on(&c, &[3, 1]).unwrap(), vec![true, true]);
    // Session qubits 3 and 1 are 1: basis state 0b1010.
    let amps = s.amplitudes().unwrap();
    assert!((amps[0b1010].norm() - 1.0).abs() < 1e-12);
}

#[test]
fn each_apply_reads_its_own_register() {
    let mut set = Circuit::new(1, 1);
    set.x(0).unwrap().measure(0, 0).unwrap();
    // A later circuit's clbit 0 starts at 0, whatever an earlier apply measured.
    let mut flip_if_set = Circuit::new(1, 1);
    flip_if_set
        .if_else(Condition::bit(0, true), vec![x(0)], vec![])
        .unwrap();
    let mut s = Session::new(1, 0).unwrap();
    assert_eq!(s.apply(&set).unwrap(), vec![true]);
    assert_eq!(s.apply(&flip_if_set).unwrap(), vec![false]);
    assert!(s.measure(0).unwrap(), "the block did not run");
}
