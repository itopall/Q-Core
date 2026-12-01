//! Writes a Q-Core circuit as OpenQASM 3 using `stdgates.inc` names.

use crate::ExportError;
use qcore_ir::{Angle, Circuit, Gate, Op};
use std::fmt::Write;

fn number(angle: Angle) -> Result<String, ExportError> {
    // `{:?}` is the shortest representation that parses back to the same f64.
    angle
        .value()
        .map(|v| format!("{v:?}"))
        .ok_or_else(|| ExportError::new("circuit has unbound parameters; bind them first"))
}

fn gate_text(gate: Gate) -> Result<String, ExportError> {
    let with = |name: &str, a: Angle| number(a).map(|v| format!("{name}({v})"));
    Ok(match gate {
        Gate::I => "id".into(),
        Gate::X => "x".into(),
        Gate::Y => "y".into(),
        Gate::Z => "z".into(),
        Gate::H => "h".into(),
        Gate::S => "s".into(),
        Gate::Sdg => "sdg".into(),
        Gate::T => "t".into(),
        Gate::Tdg => "tdg".into(),
        Gate::Rx(a) => with("rx", a)?,
        Gate::Ry(a) => with("ry", a)?,
        Gate::Rz(a) => with("rz", a)?,
        Gate::Phase(a) => with("p", a)?,
    })
}

/// OpenQASM 3 text for `circuit`, with one register `q` and one register `c`.
///
/// Fails on unbound parameters and on multi-controlled phases over more than two
/// qubits, which `stdgates.inc` cannot express.
pub fn to_qasm3(circuit: &Circuit) -> Result<String, ExportError> {
    let mut out = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    // Writing to a String cannot fail.
    if circuit.num_clbits() > 0 {
        let _ = writeln!(out, "bit[{}] c;", circuit.num_clbits());
    }
    if circuit.num_qubits() > 0 {
        let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits());
    }
    for op in circuit.ops() {
        let line = match *op {
            Op::Gate { gate, target } => format!("{} q[{target}];", gate_text(gate)?),
            Op::Cx { control, target } => format!("cx q[{control}], q[{target}];"),
            Op::Cz { a, b } => format!("cz q[{a}], q[{b}];"),
            Op::Swap { a, b } => format!("swap q[{a}], q[{b}];"),
            Op::Mcp { ref qubits, lambda } => match qubits[..] {
                [a] => format!("p({}) q[{a}];", number(lambda)?),
                [a, b] => format!("cp({}) q[{a}], q[{b}];", number(lambda)?),
                _ => {
                    return Err(ExportError::new(format!(
                        "multi-controlled phase on {} qubits has no stdgates.inc equivalent",
                        qubits.len()
                    )))
                }
            },
            Op::Measure { qubit, clbit } => format!("c[{clbit}] = measure q[{qubit}];"),
            Op::Reset { qubit } => format!("reset q[{qubit}];"),
            Op::Barrier if circuit.num_qubits() > 0 => "barrier q;".into(),
            Op::Barrier => "barrier;".into(),
        };
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}
