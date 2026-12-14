//! Parsing `while`, `for`, `switch`, `break` and `continue` (M12, `docs/control-flow.md`
//! D6): the ops they become and the programs they refuse.

use qcore_ir::{Case, Circuit, Condition, Gate, LoopRange, Op};
use qcore_qasm::parse;

const HEAD: &str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nbit[2] c;\nqubit[2] q;\n";

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

fn ops(body: &str) -> Vec<Op> {
    parse(&format!("{HEAD}{body}"))
        .unwrap_or_else(|e| panic!("{body}: {e}"))
        .ops()
        .to_vec()
}

fn error(body: &str) -> String {
    match parse(&format!("{HEAD}{body}")) {
        Ok(_) => panic!("{body}: parsed"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn loops_and_jumps_become_their_ops() {
    assert_eq!(
        ops("while (c[0]) { x q[0]; if (!c[1]) { break; } continue; }"),
        [Op::While {
            condition: Condition::bit(0, true),
            body: vec![
                x(0),
                Op::IfElse {
                    condition: Condition::bit(1, false),
                    then_ops: vec![Op::Break],
                    else_ops: vec![],
                },
                Op::Continue,
            ],
        }]
    );
    assert_eq!(
        ops("while (c == 2) x q[1];"),
        [Op::While {
            condition: Condition::register(vec![0, 1], 2),
            body: vec![x(1)],
        }]
    );
    let ranges = [
        ("[0:2]", LoopRange::new(0, 3)),
        (
            "[0:2:5]",
            LoopRange {
                start: 0,
                stop: 6,
                step: 2,
            },
        ),
        (
            "[3:-1:1]",
            LoopRange {
                start: 3,
                stop: 0,
                step: -1,
            },
        ),
        ("[-2:0]", LoopRange::new(-2, 1)),
        ("[4:1]", LoopRange::new(4, 2)),
    ];
    for (text, range) in ranges {
        let parsed = ops(&format!("for int _ in {text} {{ x q[0]; }}"));
        assert_eq!(
            parsed,
            [Op::For {
                range,
                body: vec![x(0)]
            }],
            "{text}"
        );
    }
    assert_eq!(
        LoopRange {
            start: 3,
            stop: 0,
            step: -1
        }
        .len(),
        3
    );
    assert_eq!(LoopRange::new(4, 2).len(), 0);
    // `int[32]` and nested loops.
    assert_eq!(
        ops("for int[32] i in [0:1] { while (c[0]) { break; } }"),
        [Op::For {
            range: LoopRange::new(0, 2),
            body: vec![Op::While {
                condition: Condition::bit(0, true),
                body: vec![Op::Break],
            }],
        }]
    );
}

#[test]
fn switch_reads_the_register_assigned_before_it() {
    let src = "int switch_dummy;\n\
               c[0] = measure q[0];\n\
               switch_dummy = c;\n\
               switch (switch_dummy) {\n  case 0 {\n    x q[0];\n  }\n  case 1, 2 {\n  }\n  default {\n    x q[1];\n  }\n}\n";
    let parsed = ops(src);
    assert_eq!(
        parsed[1],
        Op::Switch {
            value: qcore_ir::Value::Register(vec![0, 1]),
            cases: vec![
                Case::new(vec![0], vec![x(0)]),
                Case::new(vec![1, 2], vec![])
            ],
            default: vec![x(1)],
        }
    );
    // One clbit, no default, inside a loop with a jump in a case.
    assert_eq!(
        ops("int sw;\nfor int _ in [0:1] { sw = c[1]; switch (sw) { case 1 { break; } } }"),
        [Op::For {
            range: LoopRange::new(0, 2),
            body: vec![Op::Switch {
                value: qcore_ir::Value::Register(vec![1]),
                cases: vec![Case::new(vec![1], vec![Op::Break])],
                default: vec![],
            }],
        }]
    );
    // Two switches may reuse one `int`.
    let twice = ops("int sw;\nsw = c;\nswitch (sw) { case 3 { } }\nsw = c[0];\nswitch (sw) { }\n");
    assert_eq!(twice.len(), 2);
}

#[test]
fn programs_outside_the_subset_are_refused() {
    for (body, want) in [
        (
            "for int i in [0:2] { rx(0.3*i) q[0]; }",
            "loop variable `i` cannot be used",
        ),
        (
            "for int i in [0:1] { x q[i]; }",
            "loop variable `i` cannot be used",
        ),
        ("for int i in {0, 1} { x q[0]; }", "over a set"),
        ("for int _ in [0:0:3] { x q[0]; }", "step cannot be 0"),
        ("for float _ in [0:2] { x q[0]; }", "must be an `int`"),
        ("for int _ of [0:2] { x q[0]; }", "expected `in`"),
        ("break;", "`break` outside a loop"),
        ("if (c[0]) { continue; }", "`continue` outside a loop"),
        ("switch (c) { case 0 { } }", "reads an `int` assigned"),
        (
            "int sw;\nsw = c;\nx q[0];",
            "may only be assigned right before `switch (sw)`",
        ),
        (
            "int sw;\nint tw;\nsw = c;\nswitch (tw) { }",
            "must read `sw`",
        ),
        (
            "int sw = 1;",
            "takes its value only from the assignment right before",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { case 0: { x q[0]; } break; }",
            "C-style",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { default { } case 1 { } }",
            "`default` must be the last",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { case 1 x q[0]; }",
            "expected `{` after `case`",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { case 4 { } }",
            "does not fit in 2 clbits",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { case 1 { } case 1 { } }",
            "switch value 1 listed in more than one case",
        ),
        (
            "int sw;\nsw = c;\nswitch (sw) { case 1 { }",
            "unclosed `{` of a `switch`",
        ),
        (
            "while (c[0]) { int sw; }",
            "not allowed inside an `if`, loop or `switch` body",
        ),
        ("int c;", "already declared"),
        (
            "for int _ in [0:4294967296] { }",
            "at most 4294967296 values",
        ),
    ] {
        let e = error(body);
        assert!(e.contains(want), "{body}: {e}");
    }
}

#[test]
fn parsed_control_flow_runs() {
    // A repeat-until-success loop parsed from text ends with its condition false.
    let c: Circuit = parse(&format!(
        "{HEAD}c[0] = measure q[0];\nwhile (!c[0]) {{\n  h q[0];\n  c[0] = measure q[0];\n}}\n"
    ))
    .unwrap();
    let counts = qcore_rt::run(&c, 64, 3).unwrap();
    assert_eq!(counts.get("01"), 64);
}
