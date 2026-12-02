//! `parse(to_qasm3(c)) == c` for random circuits in the exportable op set.

use proptest::prelude::*;
use qcore_ir::{Angle, Circuit, Gate, Op};
use qcore_qasm::{parse, to_qasm3};

/// Any finite f64, including tiny, huge, negative and zero values.
fn number() -> impl Strategy<Value = f64> {
    prop_oneof![
        prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO,
        -10.0f64..10.0,
    ]
}

/// A number, or any finite multiple of one of four parameters (exported as `input`s).
fn angle() -> impl Strategy<Value = Angle> {
    prop_oneof![
        number().prop_map(Angle::Value),
        (0usize..4, number()).prop_map(|(index, coeff)| Angle::Param { index, coeff }),
    ]
}

fn op(n: usize, clbits: usize) -> impl Strategy<Value = Op> {
    let gate = prop_oneof![
        Just(Gate::I),
        Just(Gate::X),
        Just(Gate::Y),
        Just(Gate::Z),
        Just(Gate::H),
        Just(Gate::S),
        Just(Gate::Sdg),
        Just(Gate::T),
        Just(Gate::Tdg),
        angle().prop_map(Gate::Rx),
        angle().prop_map(Gate::Ry),
        angle().prop_map(Gate::Rz),
        angle().prop_map(Gate::Phase),
    ];
    let single = (gate, 0..n).prop_map(|(gate, target)| Op::Gate { gate, target });
    let pair = (0..n, 0..n, angle())
        .prop_filter("distinct qubits", |(a, b, _)| a != b)
        .prop_flat_map(|(a, b, lambda)| {
            prop_oneof![
                Just(Op::Cx {
                    control: a,
                    target: b
                }),
                Just(Op::Cz { a, b }),
                Just(Op::Swap { a, b }),
                // Two-qubit Mcp is `cp`; one-qubit Mcp would come back as `p` (a Gate).
                Just(Op::Mcp {
                    qubits: vec![a, b],
                    lambda
                }),
            ]
        });
    // Two or more distinct qubits in any order: `cp`, or `ctrl(n) @ p` from three on.
    let multi = (
        Just((0..n).collect::<Vec<_>>()).prop_shuffle(),
        2..=n,
        angle(),
    )
        .prop_map(|(order, k, lambda)| Op::Mcp {
            qubits: order[..k].to_vec(),
            lambda,
        });
    let other = prop_oneof![
        (0..n, 0..clbits).prop_map(|(qubit, clbit)| Op::Measure { qubit, clbit }),
        (0..n).prop_map(|qubit| Op::Reset { qubit }),
        Just(Op::Barrier),
    ];
    prop_oneof![4 => single, 2 => pair, 1 => multi, 1 => other]
}

fn circuit() -> impl Strategy<Value = Circuit> {
    (2usize..=6, 1usize..=4).prop_flat_map(|(n, clbits)| {
        prop::collection::vec(op(n, clbits), 0..40).prop_map(move |ops| {
            let mut c = Circuit::new(n, clbits);
            for op in ops {
                c.push(op).unwrap();
            }
            c
        })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn export_then_parse_is_identity(c in circuit()) {
        let text = to_qasm3(&c).unwrap();
        let back = parse(&text).map_err(|e| TestCaseError::fail(format!("{e}\n{text}")))?;
        prop_assert_eq!(back, c);
    }
}
