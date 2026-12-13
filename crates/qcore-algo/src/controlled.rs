//! Exactly controlled circuits (`docs/variational.md`, D5).
//!
//! Every unitary op becomes its controlled form with no global-phase error, so the
//! controlled circuit acts as `|0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ U` for the circuit's unitary `U`:
//!
//! - `X` → `Cx`; `Y` → `sdg`, `Cx`, `s` (`S X S† = Y`); `Z` → `Cz`;
//! - `S`, `Sdg`, `T`, `Tdg`, `Phase(λ)` → `Mcp([c, t], π/2, −π/2, π/4, −π/4, λ)`;
//! - `Rz(θ)` → `Rz(θ/2)`, `Cx`, `Rz(−θ/2)`, `Cx`;
//! - `Rx(θ)` → that pattern inside `h … h`; `Ry(θ)` → inside `sdg, h … h, s`
//!   (`Ry = (S H) Rz (S H)†`);
//! - `H` → `Cz`, then the controlled `Ry(π/2)` (`H = Ry(π/2)·Z` exactly);
//! - `Cx(a, b)` → `h b`, `Mcp([c, a, b], π)`, `h b`; `Cz(a, b)` → `Mcp([c, a, b], π)`;
//!   `Mcp` gains the control;
//! - `Swap(a, b)` → `Cx(b, a)`, controlled `Cx(a, b)`, `Cx(b, a)` (Fredkin);
//! - `I`, `Barrier` and `Delay` are copied unchanged.
//!
//! Measurements, resets and control flow have no controlled form
//! ([`AlgoError::NotControllable`]). Parametric angles stay parametric.

use crate::AlgoError;
use qcore_ir::{Angle, Circuit, Gate, Op, Qubit};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// `circuit` controlled by one extra qubit. As Qiskit's `QuantumCircuit.control()`, the
/// control is qubit 0 and circuit qubit `q` becomes qubit `q + 1`; the classical bits are
/// kept.
///
/// Fails with [`AlgoError::NotControllable`] for a measurement, reset or control-flow
/// op.
pub fn controlled(circuit: &Circuit) -> Result<Circuit, AlgoError> {
    let n = circuit.num_qubits();
    let mut c = Circuit::new(n + 1, circuit.num_clbits());
    append_controlled(&mut c, circuit, 0, &(1..=n).collect::<Vec<_>>())?;
    Ok(c)
}

/// Appends `unitary` controlled by `control`, with unitary qubit `q` on `targets[q]`.
///
/// Fails with [`AlgoError::RegisterMismatch`] when `targets` has a length other than the
/// unitary's width, [`AlgoError::NotControllable`] for a measurement, reset or
/// control-flow op, and [`AlgoError::Ir`] for an invalid qubit (out of range, or the
/// control among `targets`).
pub fn append_controlled(
    c: &mut Circuit,
    unitary: &Circuit,
    control: Qubit,
    targets: &[Qubit],
) -> Result<(), AlgoError> {
    if targets.len() != unitary.num_qubits() {
        return Err(AlgoError::RegisterMismatch {
            expected: unitary.num_qubits(),
            got: targets.len(),
        });
    }
    let ctrl = control;
    for (index, op) in unitary.ops().iter().enumerate() {
        match *op {
            Op::Gate { gate, target } => append_controlled_gate(c, gate, ctrl, targets[target])?,
            Op::Cx { control, target } => {
                append_ccx(c, ctrl, targets[control], targets[target])?;
            }
            Op::Cz { a, b } => {
                c.mcp(PI, &[ctrl, targets[a], targets[b]])?;
            }
            Op::Swap { a, b } => {
                let (a, b) = (targets[a], targets[b]);
                c.cx(b, a)?;
                append_ccx(c, ctrl, a, b)?;
                c.cx(b, a)?;
            }
            Op::Mcp { ref qubits, lambda } => {
                let mut qs = Vec::with_capacity(qubits.len() + 1);
                qs.push(ctrl);
                qs.extend(qubits.iter().map(|&q| targets[q]));
                c.mcp(lambda, &qs)?;
            }
            Op::Barrier => {
                c.barrier()?;
            }
            Op::Delay { qubit, duration } => {
                c.push(Op::Delay {
                    qubit: targets[qubit],
                    duration,
                })?;
            }
            _ => return Err(AlgoError::NotControllable { index }),
        }
    }
    Ok(())
}

/// The controlled form of one single-qubit gate on `t`.
fn append_controlled_gate(
    c: &mut Circuit,
    gate: Gate,
    ctrl: Qubit,
    t: Qubit,
) -> Result<(), AlgoError> {
    match gate {
        Gate::I => {
            c.id(t)?;
        }
        Gate::X => {
            c.cx(ctrl, t)?;
        }
        Gate::Y => {
            c.gate(Gate::Sdg, t)?;
            c.cx(ctrl, t)?;
            c.s(t)?;
        }
        Gate::Z => {
            c.cz(ctrl, t)?;
        }
        Gate::S => {
            c.cp(FRAC_PI_2, ctrl, t)?;
        }
        Gate::Sdg => {
            c.cp(-FRAC_PI_2, ctrl, t)?;
        }
        Gate::T => {
            c.cp(FRAC_PI_4, ctrl, t)?;
        }
        Gate::Tdg => {
            c.cp(-FRAC_PI_4, ctrl, t)?;
        }
        Gate::Phase(lambda) => {
            c.cp(lambda, ctrl, t)?;
        }
        Gate::Rz(theta) => append_crz(c, theta, ctrl, t)?,
        Gate::Rx(theta) => {
            c.h(t)?;
            append_crz(c, theta, ctrl, t)?;
            c.h(t)?;
        }
        Gate::Ry(theta) => append_cry(c, theta, ctrl, t)?,
        Gate::H => {
            c.cz(ctrl, t)?;
            append_cry(c, Angle::Value(FRAC_PI_2), ctrl, t)?;
        }
    }
    Ok(())
}

/// Controlled `Rz(θ)`: `Rz(θ/2)`, `Cx`, `Rz(−θ/2)`, `Cx` on `t` (the two halves cancel
/// when the control is 0).
pub(crate) fn append_crz(
    c: &mut Circuit,
    theta: Angle,
    ctrl: Qubit,
    t: Qubit,
) -> Result<(), AlgoError> {
    c.rz(theta.scaled(0.5), t)?;
    c.cx(ctrl, t)?;
    c.rz(theta.scaled(-0.5), t)?;
    c.cx(ctrl, t)?;
    Ok(())
}

/// Controlled `Ry(θ)` as the controlled `Rz(θ)` in the basis `S H`.
fn append_cry(c: &mut Circuit, theta: Angle, ctrl: Qubit, t: Qubit) -> Result<(), AlgoError> {
    c.gate(Gate::Sdg, t)?;
    c.h(t)?;
    append_crz(c, theta, ctrl, t)?;
    c.h(t)?;
    c.s(t)?;
    Ok(())
}

/// Toffoli: `h t`, `Mcp([c1, c2, t], π)`, `h t`.
fn append_ccx(c: &mut Circuit, c1: Qubit, c2: Qubit, t: Qubit) -> Result<(), AlgoError> {
    c.h(t)?;
    c.mcp(PI, &[c1, c2, t])?;
    c.h(t)?;
    Ok(())
}
