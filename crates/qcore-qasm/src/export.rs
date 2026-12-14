//! Writes a Q-Core circuit as OpenQASM 3 using `stdgates.inc` names.

use crate::ExportError;
use qcore_ir::{Angle, Circuit, Condition, Duration, Gate, LoopRange, Op, TimeUnit, Value};
use std::fmt::Write;

/// An angle as an expression: a number, or a multiple of the `input` parameter `p<index>`.
fn number(angle: Angle) -> String {
    // `{:?}` is the shortest representation that parses back to the same f64.
    match angle {
        Angle::Value(v) => format!("{v:?}"),
        Angle::Param { index, coeff: 1.0 } => format!("p{index}"),
        Angle::Param { index, coeff } => format!("{coeff:?}*p{index}"),
    }
}

/// A duration literal such as `100.0ns` or `20dt` (an integer, as Qiskit writes it),
/// which parses back to the same value.
fn duration(d: Duration) -> String {
    match d.unit {
        TimeUnit::Dt if d.value < 1e15 => format!("{}dt", d.value as u64),
        // `abs` only turns -0.0 into 0.0, which the parser cannot read back otherwise.
        unit => format!("{:?}{}", d.value.abs(), unit.name()),
    }
}

fn gate_text(gate: Gate) -> String {
    let with = |name: &str, a: Angle| format!("{name}({})", number(a));
    match gate {
        Gate::I => "id".into(),
        Gate::X => "x".into(),
        Gate::Y => "y".into(),
        Gate::Z => "z".into(),
        Gate::H => "h".into(),
        Gate::S => "s".into(),
        Gate::Sdg => "sdg".into(),
        Gate::T => "t".into(),
        Gate::Tdg => "tdg".into(),
        Gate::Rx(a) => with("rx", a),
        Gate::Ry(a) => with("ry", a),
        Gate::Rz(a) => with("rz", a),
        Gate::Phase(a) => with("p", a),
    }
}

/// OpenQASM 3 text for `circuit`, with one register `q` and one register `c`.
///
/// Parameter `k` of an unbound circuit is declared as `input float[64] pk;` (every
/// index below `num_params`, in order, so `parse` gives back the same indices), and a
/// parameterised angle is written `coeff*pk`. Multi-controlled phases on three or more
/// qubits are written `ctrl(n) @ p(λ)`. A conditional block is written as Qiskit
/// writes one: `if (c[i]) {` / `if (!c[i]) {` on one clbit, `if (c == k) {` on the
/// whole register in order, and an `&&` of bit terms otherwise; bodies are braced and
/// indented, and `} else {` appears only for a non-empty else body.
///
/// Classical control flow (M12, `docs/control-flow.md` D6) follows Qiskit's default
/// `qasm3.dumps` layout:
/// - `while (<cond>) { … }` uses the same condition syntax as `if`;
/// - `for int _ in [a:b] { … }` (step 1) or `[a:s:b]` (other steps), with inclusive
///   end `b = stop - signum(step)`;
/// - `break;` and `continue;`;
/// - each `switch` (in op order across the whole circuit, nested bodies included)
///   declares `int switch_dummy;`, `int switch_dummy_1;`, … after `bit[..] c;` and
///   before `qubit[..] q;`, then assigns `<name> = c;` (whole register `0..num_clbits`)
///   or `<name> = c[i];` (single clbit) right before `switch (<name>) { case … { … } default { … } }`.
///
/// Returns an [`ExportError`] if a `for` range end overflows `i64` or if a `switch`
/// reads clbits other than the whole register in order or a single clbit.
pub fn to_qasm3(circuit: &Circuit) -> Result<String, ExportError> {
    let mut switch_count = 0usize;
    circuit.visit_ops(&mut |op| {
        if matches!(op, Op::Switch { .. }) {
            switch_count += 1;
        }
    });
    let mut out = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    // Writing to a String cannot fail.
    for k in 0..circuit.num_params() {
        let _ = writeln!(out, "input float[64] p{k};");
    }
    if circuit.num_clbits() > 0 {
        let _ = writeln!(out, "bit[{}] c;", circuit.num_clbits());
    }
    for index in 0..switch_count {
        let _ = writeln!(out, "int {};", switch_name(index));
    }
    if circuit.num_qubits() > 0 {
        let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits());
    }
    let mut next_switch = 0usize;
    write_ops(&mut out, circuit, circuit.ops(), 0, &mut next_switch)?;
    Ok(out)
}

fn switch_name(index: usize) -> String {
    if index == 0 {
        "switch_dummy".into()
    } else {
        format!("switch_dummy_{index}")
    }
}

fn for_range_text(range: LoopRange) -> Result<String, ExportError> {
    if range.step == 0 {
        return Err(ExportError {
            message: "a `for` loop range step cannot be 0".into(),
        });
    }
    let end = range
        .stop
        .checked_sub(range.step.signum())
        .ok_or_else(|| ExportError {
            message: "the `for` loop range end overflows i64".into(),
        })?;
    if range.step == 1 {
        Ok(format!("[{}:{end}]", range.start))
    } else {
        Ok(format!("[{}:{}:{end}]", range.start, range.step))
    }
}

fn switch_target(clbits: &[usize], num_clbits: usize) -> Result<String, ExportError> {
    if !clbits.is_empty() && clbits.iter().copied().eq(0..num_clbits) {
        Ok("c".into())
    } else if let [clbit] = *clbits {
        Ok(format!("c[{clbit}]"))
    } else {
        Err(ExportError {
            message: "a switch must read the whole register or one clbit to be exported".into(),
        })
    }
}

/// Writes `ops` at nesting `depth` (two spaces per level).
fn write_ops(
    out: &mut String,
    circuit: &Circuit,
    ops: &[Op],
    depth: usize,
    next_switch: &mut usize,
) -> Result<(), ExportError> {
    let indent = "  ".repeat(depth);
    let list = |qubits: &[usize]| {
        qubits
            .iter()
            .map(|q| format!("q[{q}]"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for op in ops {
        let line = match *op {
            Op::Gate { gate, target } => format!("{} q[{target}];", gate_text(gate)),
            Op::Cx { control, target } => format!("cx q[{control}], q[{target}];"),
            Op::Cz { a, b } => format!("cz q[{a}], q[{b}];"),
            Op::Swap { a, b } => format!("swap q[{a}], q[{b}];"),
            Op::Mcp { ref qubits, lambda } => match qubits.len() {
                1 => format!("p({}) {};", number(lambda), list(qubits)),
                2 => format!("cp({}) {};", number(lambda), list(qubits)),
                n => format!("ctrl({}) @ p({}) {};", n - 1, number(lambda), list(qubits)),
            },
            Op::Measure { qubit, clbit } => format!("c[{clbit}] = measure q[{qubit}];"),
            Op::Reset { qubit } => format!("reset q[{qubit}];"),
            Op::Delay { qubit, duration: d } => format!("delay[{}] q[{qubit}];", duration(d)),
            Op::Barrier if circuit.num_qubits() > 0 => "barrier q;".into(),
            Op::Barrier => "barrier;".into(),
            Op::IfElse {
                ref condition,
                ref then_ops,
                ref else_ops,
            } => {
                let _ = writeln!(
                    out,
                    "{indent}if ({}) {{",
                    condition_text(condition, circuit.num_clbits())?
                );
                write_ops(out, circuit, then_ops, depth + 1, next_switch)?;
                if !else_ops.is_empty() {
                    let _ = writeln!(out, "{indent}}} else {{");
                    write_ops(out, circuit, else_ops, depth + 1, next_switch)?;
                }
                "}".into()
            }
            Op::While {
                ref condition,
                ref body,
            } => {
                let _ = writeln!(
                    out,
                    "{indent}while ({}) {{",
                    condition_text(condition, circuit.num_clbits())?
                );
                write_ops(out, circuit, body, depth + 1, next_switch)?;
                "}".into()
            }
            Op::For { range, ref body } => {
                let _ = writeln!(out, "{indent}for int _ in {} {{", for_range_text(range)?);
                write_ops(out, circuit, body, depth + 1, next_switch)?;
                "}".into()
            }
            Op::Store { .. } => {
                return Err(ExportError {
                    message: "classical variables and expressions are not exported yet".into(),
                })
            }
            Op::Switch {
                ref value,
                ref cases,
                ref default,
            } => {
                let Value::Register(clbits) = value else {
                    return Err(ExportError {
                        message: "classical variables and expressions are not exported yet".into(),
                    });
                };
                let target = switch_target(clbits, circuit.num_clbits())?;
                let name = switch_name(*next_switch);
                *next_switch += 1;
                let _ = writeln!(out, "{indent}{name} = {target};");
                let _ = writeln!(out, "{indent}switch ({name}) {{");
                let case_indent = "  ".repeat(depth + 1);
                // A case without values never runs, and OpenQASM has no form for it.
                for case in cases.iter().filter(|c| !c.values.is_empty()) {
                    let values = case
                        .values
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(out, "{case_indent}case {values} {{");
                    write_ops(out, circuit, &case.body, depth + 2, next_switch)?;
                    let _ = writeln!(out, "{case_indent}}}");
                }
                let _ = writeln!(out, "{case_indent}default {{");
                write_ops(out, circuit, default, depth + 2, next_switch)?;
                let _ = writeln!(out, "{case_indent}}}");
                "}".into()
            }
            Op::Break => "break;".into(),
            Op::Continue => "continue;".into(),
        };
        out.push_str(&indent);
        out.push_str(&line);
        out.push('\n');
    }
    Ok(())
}

/// A condition on register `c` of `num_clbits` bits, in the form `parse` reads back as
/// the same [`Condition`].
fn condition_text(condition: &Condition, num_clbits: usize) -> Result<String, ExportError> {
    let Condition::Register { clbits, value } = condition else {
        return Err(ExportError {
            message: "classical variables and expressions are not exported yet".into(),
        });
    };
    let bit = |k: usize| value >> k & 1 == 1;
    let term = |k: usize, clbit: usize| {
        if bit(k) {
            format!("c[{clbit}]")
        } else {
            format!("!c[{clbit}]")
        }
    };
    Ok(match clbits[..] {
        [clbit] => term(0, clbit),
        ref clbits if num_clbits > 1 && clbits.iter().copied().eq(0..num_clbits) => {
            format!("c == {value}")
        }
        ref clbits => clbits
            .iter()
            .enumerate()
            .map(|(k, &clbit)| term(k, clbit))
            .collect::<Vec<_>>()
            .join(" && "),
    })
}
