//! Exporting `while`, `for`, `switch`, `break` and `continue` (M12, `docs/control-flow.md` D6)
//! to Qiskit's OpenQASM 3 format and round-tripping through [`qcore_qasm::parse`].

use qcore_ir::{Case, Circuit, Condition, Gate, LoopRange, Op};
use qcore_qasm::{parse, to_qasm3};
use serde_json::Value;

fn load_fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/aer/m12_control_flow.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}

fn x(target: usize) -> Op {
    Op::Gate {
        gate: Gate::X,
        target,
    }
}

fn h(target: usize) -> Op {
    Op::Gate {
        gate: Gate::H,
        target,
    }
}

#[test]
fn aer_control_flow_fixture_round_trips() {
    let fixture = load_fixture();
    let cases = fixture["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 11);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let qasm = case["qasm"].as_str().expect("case qasm");
        let parsed = parse(qasm).unwrap_or_else(|e| panic!("{name}: parse failed: {e}"));
        let exported = to_qasm3(&parsed).unwrap_or_else(|e| panic!("{name}: export failed: {e}"));
        let reparsed = parse(&exported).unwrap_or_else(|e| panic!("{name}: reparse failed: {e}"));
        assert_eq!(reparsed, parsed, "{name}: round-trip mismatch\n{exported}");
    }
}

#[test]
fn while_export_golden() {
    let mut c = Circuit::new(2, 2);
    c.while_loop(
        Condition::bit(0, true),
        vec![h(0), Op::Measure { qubit: 0, clbit: 0 }],
    )
    .unwrap();
    c.while_loop(Condition::register(vec![0, 1], 2), vec![x(1)])
        .unwrap();

    let exported = to_qasm3(&c).unwrap();
    let expected = "\
OPENQASM 3.0;
include \"stdgates.inc\";
bit[2] c;
qubit[2] q;
while (c[0]) {
  h q[0];
  c[0] = measure q[0];
}
while (c == 2) {
  x q[1];
}
";
    assert_eq!(exported, expected);
    assert_eq!(parse(&exported).unwrap(), c);
}

#[test]
fn for_ranges_break_and_continue_golden() {
    let mut c = Circuit::new(1, 1);
    // Step 1: [0:2]
    c.for_loop(LoopRange::new(0, 3), vec![x(0)]).unwrap();
    // Step 2: [0:2:5]
    c.for_loop(
        LoopRange {
            start: 0,
            stop: 6,
            step: 2,
        },
        vec![
            Op::IfElse {
                condition: Condition::bit(0, false),
                then_ops: vec![Op::Continue],
                else_ops: vec![Op::Break],
            },
            h(0),
        ],
    )
    .unwrap();
    // Negative step: [3:-1:1]
    c.for_loop(
        LoopRange {
            start: 3,
            stop: 0,
            step: -1,
        },
        vec![h(0)],
    )
    .unwrap();
    // Empty range: [0:-1]
    c.for_loop(LoopRange::new(0, 0), vec![x(0)]).unwrap();

    let exported = to_qasm3(&c).unwrap();
    let expected = "\
OPENQASM 3.0;
include \"stdgates.inc\";
bit[1] c;
qubit[1] q;
for int _ in [0:2] {
  x q[0];
}
for int _ in [0:2:5] {
  if (!c[0]) {
    continue;
  } else {
    break;
  }
  h q[0];
}
for int _ in [3:-1:1] {
  h q[0];
}
for int _ in [0:-1] {
  x q[0];
}
";
    assert_eq!(exported, expected);
    assert_eq!(parse(&exported).unwrap(), c);
}

#[test]
fn for_range_end_overflow_is_export_error() {
    let mut low = Circuit::new(1, 0);
    low.for_loop(
        LoopRange {
            start: i64::MIN,
            stop: i64::MIN,
            step: 1,
        },
        vec![],
    )
    .unwrap();
    assert!(to_qasm3(&low).is_err());

    let mut high = Circuit::new(1, 0);
    high.for_loop(
        LoopRange {
            start: i64::MAX,
            stop: i64::MAX,
            step: -1,
        },
        vec![],
    )
    .unwrap();
    assert!(to_qasm3(&high).is_err());
}

#[test]
fn single_switch_golden() {
    let mut c = Circuit::new(2, 2);
    c.switch(
        vec![0, 1],
        vec![
            Case::new(vec![0], vec![x(0)]),
            Case::new(vec![1, 2], vec![h(1)]),
        ],
        vec![],
    )
    .unwrap();

    let exported = to_qasm3(&c).unwrap();
    let expected = "\
OPENQASM 3.0;
include \"stdgates.inc\";
bit[2] c;
int switch_dummy;
qubit[2] q;
switch_dummy = c;
switch (switch_dummy) {
  case 0 {
    x q[0];
  }
  case 1, 2 {
    h q[1];
  }
  default {
  }
}
";
    assert_eq!(exported, expected);
    assert_eq!(parse(&exported).unwrap(), c);
}

#[test]
fn two_switches_and_single_clbit_switch_golden() {
    let mut c = Circuit::new(2, 2);
    c.switch(
        vec![0, 1],
        vec![Case::new(
            vec![1],
            vec![Op::Switch {
                value: qcore_ir::Value::Register(vec![1]),
                cases: vec![Case::new(vec![1], vec![x(1)])],
                default: vec![h(0)],
            }],
        )],
        vec![],
    )
    .unwrap();

    let exported = to_qasm3(&c).unwrap();
    let expected = "\
OPENQASM 3.0;
include \"stdgates.inc\";
bit[2] c;
int switch_dummy;
int switch_dummy_1;
qubit[2] q;
switch_dummy = c;
switch (switch_dummy) {
  case 1 {
    switch_dummy_1 = c[1];
    switch (switch_dummy_1) {
      case 1 {
        x q[1];
      }
      default {
        h q[0];
      }
    }
  }
  default {
  }
}
";
    assert_eq!(exported, expected);
    assert_eq!(parse(&exported).unwrap(), c);
}

#[test]
fn switch_with_unsupported_clbit_list_is_export_error() {
    let mut subset = Circuit::new(1, 3);
    subset
        .switch(vec![0, 2], vec![Case::new(vec![1], vec![x(0)])], vec![])
        .unwrap();
    let err = to_qasm3(&subset).unwrap_err();
    assert!(err.message.contains("not consecutive"), "{err}");

    let mut reversed = Circuit::new(1, 2);
    reversed
        .switch(vec![1, 0], vec![Case::new(vec![1], vec![x(0)])], vec![])
        .unwrap();
    assert!(to_qasm3(&reversed).is_err());
}

#[test]
fn switch_on_one_of_several_registers_names_it() {
    let mut c = Circuit::new(1, 3);
    c.switch(vec![1, 2], vec![Case::new(vec![1], vec![x(0)])], vec![])
        .unwrap();
    let text = to_qasm3(&c).unwrap();
    assert!(
        text.contains("bit[1] c0;\nbit[2] c1;\nint switch_dummy;\n")
            && text.contains("switch_dummy = c1;\nswitch (switch_dummy) {\n"),
        "{text}"
    );
    assert_eq!(parse(&text).unwrap(), c);
}

#[test]
fn switch_decoder_matches_qiskit_fixture_except_register_name() {
    let fixture = load_fixture();
    let cases = fixture["cases"].as_array().expect("cases array");
    let decoder = cases
        .iter()
        .find(|c| c["name"].as_str() == Some("switch_decoder"))
        .expect("switch_decoder case");
    let qasm = decoder["qasm"].as_str().expect("qasm");
    let exported = to_qasm3(&parse(qasm).unwrap()).unwrap();

    // `Circuit` does not retain classical register names; `to_qasm3` always names
    // the classical register `c`, whereas the Qiskit fixture named it `syn`.
    // Every other line (header order, `int switch_dummy;`, formatting, `default`)
    // matches Qiskit's output verbatim.
    assert_eq!(exported, qasm.replace("syn", "c"));
}

#[test]
fn a_case_without_values_is_left_out() {
    let mut c = Circuit::new(1, 1);
    c.switch(
        vec![0],
        vec![
            Case::new(vec![], vec![Op::Reset { qubit: 0 }]),
            Case::new(vec![1], vec![]),
        ],
        vec![],
    )
    .unwrap();
    let text = to_qasm3(&c).unwrap();
    assert!(!text.contains("reset"), "{text}");
    assert!(text.contains("case 1 {"), "{text}");
    parse(&text).unwrap();
}
