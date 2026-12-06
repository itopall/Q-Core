//! `parse(to_qasm3(c)) == c` for random circuits in the exportable op set, conditional
//! blocks (nested, every condition form) included.

use proptest::prelude::*;
use qcore_ir::{Angle, Circuit, Condition, Duration, Gate, Op, TimeUnit};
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

/// A valid delay duration: any non-negative finite value in seconds-based units, an
/// integer number of `dt`.
fn duration() -> impl Strategy<Value = Duration> {
    let unit = prop_oneof![
        Just(TimeUnit::Ns),
        Just(TimeUnit::Us),
        Just(TimeUnit::Ms),
        Just(TimeUnit::S),
    ];
    prop_oneof![
        (number(), unit).prop_map(|(v, unit)| Duration::new(v.abs(), unit)),
        (0u64..1 << 40).prop_map(|v| Duration::new(v as f64, TimeUnit::Dt)),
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
        (0..n, duration()).prop_map(|(qubit, duration)| Op::Delay { qubit, duration }),
    ];
    let leaf = prop_oneof![4 => single, 2 => pair, 1 => multi, 1 => other];
    // Conditional blocks around any ops, nested up to three levels: one clbit, the
    // whole register in order, or any other subset in any order.
    leaf.prop_recursive(3, 48, 4, move |inner| {
        let condition = (
            Just((0..clbits).collect::<Vec<_>>()).prop_shuffle(),
            1..=clbits,
            any::<u64>(),
            any::<bool>(),
        )
            .prop_map(move |(order, k, value, whole)| {
                let clbits_used: Vec<usize> = if whole {
                    (0..clbits).collect()
                } else {
                    order[..k].to_vec()
                };
                let len = clbits_used.len();
                Condition::register(clbits_used, value & ((1u64 << len) - 1))
            });
        (
            condition,
            prop::collection::vec(inner.clone(), 0..4),
            prop::collection::vec(inner, 0..3),
        )
            .prop_map(|(condition, then_ops, else_ops)| Op::IfElse {
                condition,
                then_ops,
                else_ops,
            })
    })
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
