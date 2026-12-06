//! Writes a Q-Core circuit as OpenQASM 3 using `stdgates.inc` names.

use crate::ExportError;
use qcore_ir::{Angle, Circuit, Duration, Gate, Op, TimeUnit};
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
/// qubits are written `ctrl(n) @ p(λ)`.
///
/// Every circuit Q-Core can build is exportable except conditional blocks
/// ([`Op::IfElse`]), which return an error until the exporter writes `if`.
pub fn to_qasm3(circuit: &Circuit) -> Result<String, ExportError> {
    let mut out = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    // Writing to a String cannot fail.
    for k in 0..circuit.num_params() {
        let _ = writeln!(out, "input float[64] p{k};");
    }
    if circuit.num_clbits() > 0 {
        let _ = writeln!(out, "bit[{}] c;", circuit.num_clbits());
    }
    if circuit.num_qubits() > 0 {
        let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits());
    }
    let list = |qubits: &[usize]| {
        qubits
            .iter()
            .map(|q| format!("q[{q}]"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for op in circuit.ops() {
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
            Op::IfElse { .. } => {
                return Err(ExportError {
                    message: "conditional blocks cannot be exported yet (#153)".into(),
                })
            }
        };
        out.push_str(&line);
        out.push('\n');
    }
    Ok(out)
}
