//! Trotter circuits for `e^{-iHt}`, `H = Σ_k c_k P_k` an [`Observable`]
//! (`docs/variational.md`, D4), matching Qiskit's `PauliEvolutionGate` with
//! `LieTrotter` / `SuzukiTrotter(order=2)` up to the global phase of identity terms.
//!
//! With `r` steps and the terms in the observable's order (the first is applied first):
//!
//! - first order: `(Π_k e^{-i c_k P_k t/r})^r`;
//! - second order: `(Π_{k<K} e^{-i c_k P_k t/2r} · e^{-i c_K P_K t/r} ·
//!   Π_{k<K, reversed} e^{-i c_k P_k t/2r})^r`, `K` the last term;
//! - Suzuki order `2k ≥ 4` (`docs/variational-extensions.md`, D5): `S_{2k}(t/r)^r` with
//!   `S_{2k}(τ) = S_{2k−2}(u τ)² · S_{2k−2}((1 − 4u) τ) · S_{2k−2}(u τ)²`,
//!   `u = 1/(4 − 4^{1/(2k−1)})`, down to the second-order step `S_2`. Adjacent half
//!   steps are not merged, so the circuit matches Qiskit's `SuzukiTrotter` rotation for
//!   rotation.
//!
//! Identity terms only contribute the global phase `e^{-i c_I t}`, which the IR does not
//! hold: [`trotter`] leaves them out, and [`append_trotter`] with a control applies them
//! as `Phase(−c_I·t)` on the control. Dropping them does not change the product, since
//! they commute with every term.
//!
//! `e^{-iθP}` is built exactly: a basis change on each qubit where `P` is not `I`
//! (`X`: `h`; `Y`: `sdg`, `h`; `Z`: nothing), a CX chain into the highest of those qubits,
//! `Rz(2θ)` on it (controlled when a control is given), then the chain and the basis
//! change undone.

use crate::controlled::append_crz;
use crate::AlgoError;
use qcore_ir::{Angle, Circuit, Observable, PauliString, Qubit};

/// The order of a Trotter product formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrotterOrder {
    /// Lie–Trotter: each step applies the terms once, in order.
    First,
    /// Second-order Suzuki: each step applies half steps of every term but the last,
    /// the last term's full step, then the half steps in reverse order.
    Second,
    /// Suzuki's recursion of the given even order `k` (`4 ≤ k ≤` [`MAX_SUZUKI_ORDER`])
    /// over the second-order step: `5^{k/2−1}` second-order blocks per step.
    Suzuki(usize),
}

/// The highest order [`TrotterOrder::Suzuki`] accepts (3125 second-order blocks per
/// step).
pub const MAX_SUZUKI_ORDER: usize = 12;

impl TrotterOrder {
    /// The weights `w` of the second-order blocks one step applies, in order: the step is
    /// `Π S_2(w τ)` (one weight of 1 for [`TrotterOrder::Second`], none for
    /// [`TrotterOrder::First`]).
    ///
    /// Fails with [`AlgoError::InvalidTrotterOrder`] for a Suzuki order that is odd,
    /// below 4 or above [`MAX_SUZUKI_ORDER`].
    fn second_order_weights(self) -> Result<Vec<f64>, AlgoError> {
        match self {
            TrotterOrder::First => Ok(Vec::new()),
            TrotterOrder::Second => Ok(vec![1.0]),
            TrotterOrder::Suzuki(k) => {
                if !(4..=MAX_SUZUKI_ORDER).contains(&k) || !k.is_multiple_of(2) {
                    return Err(AlgoError::InvalidTrotterOrder { order: k });
                }
                let mut weights = vec![1.0];
                for order in (4..=k).step_by(2) {
                    let u = 1.0 / (4.0 - 4f64.powf(1.0 / (order as f64 - 1.0)));
                    let middle = 1.0 - 4.0 * u;
                    let mut next = Vec::with_capacity(5 * weights.len());
                    for factor in [u, u, middle, u, u] {
                        next.extend(weights.iter().map(|w| factor * w));
                    }
                    weights = next;
                }
                Ok(weights)
            }
        }
    }
}

/// A circuit for the Trotter approximation of `e^{-i H time}` on the observable's
/// qubits (no classical bits), with `steps` steps of the given `order`. Identity terms
/// are left out, so the state equals Qiskit's `PauliEvolutionGate` times `e^{+i c_I t}`.
///
/// `time` may be a parameter: every rotation angle is `time` scaled by a constant, so a
/// gradient with respect to the time works.
///
/// Fails with [`AlgoError::ZeroSteps`] when `steps` is 0 and
/// [`AlgoError::InvalidTrotterOrder`] for an unsupported Suzuki order.
pub fn trotter(
    observable: &Observable,
    time: impl Into<Angle>,
    steps: usize,
    order: TrotterOrder,
) -> Result<Circuit, AlgoError> {
    let n = observable.num_qubits();
    let mut c = Circuit::new(n, 0);
    append_trotter(
        &mut c,
        &(0..n).collect::<Vec<_>>(),
        observable,
        time,
        steps,
        order,
        None,
    )?;
    Ok(c)
}

/// Appends the Trotter circuit of [`trotter`] on `qubits` (`qubits[i]` is the
/// observable's qubit `i`). With `control`, every rotation is controlled by that qubit
/// and the identity terms are applied as `Phase(−c_I·time)` on it, so the result is the
/// exactly controlled product formula, global phase included.
///
/// Fails with [`AlgoError::ZeroSteps`] when `steps` is 0,
/// [`AlgoError::InvalidTrotterOrder`] for an unsupported Suzuki order,
/// [`AlgoError::RegisterMismatch`] when `qubits` has a length other than the
/// observable's width, and [`AlgoError::Ir`] for an invalid qubit (out of range, or the
/// control among `qubits`).
pub fn append_trotter(
    c: &mut Circuit,
    qubits: &[Qubit],
    observable: &Observable,
    time: impl Into<Angle>,
    steps: usize,
    order: TrotterOrder,
    control: Option<Qubit>,
) -> Result<(), AlgoError> {
    if steps == 0 {
        return Err(AlgoError::ZeroSteps);
    }
    if qubits.len() != observable.num_qubits() {
        return Err(AlgoError::RegisterMismatch {
            expected: observable.num_qubits(),
            got: qubits.len(),
        });
    }
    let time = time.into();
    let mut identity = 0.0;
    let mut terms: Vec<(f64, &PauliString)> = Vec::new();
    for (coeff, pauli) in observable.terms() {
        if pauli.x_mask() == 0 && pauli.z_mask() == 0 {
            identity += coeff;
        } else {
            terms.push((*coeff, pauli));
        }
    }
    let weights = order.second_order_weights()?;
    let r = steps as f64;
    for _ in 0..steps {
        match order {
            TrotterOrder::First => {
                for &(coeff, pauli) in &terms {
                    append_pauli_rotation(c, qubits, pauli, time.scaled(2.0 * coeff / r), control)?;
                }
            }
            TrotterOrder::Second | TrotterOrder::Suzuki(_) => {
                for &w in &weights {
                    append_second_order_step(c, qubits, &terms, time, w, r, control)?;
                }
            }
        }
    }
    if let Some(ctrl) = control {
        if identity != 0.0 {
            c.p(time.scaled(-identity), ctrl)?;
        }
    }
    Ok(())
}

/// Appends the second-order step `S_2(w t / r)`: half steps of every term but the last,
/// the last term's full step, then the half steps in reverse order. With `w = 1` the
/// angles are those of [`TrotterOrder::Second`] bit for bit.
fn append_second_order_step(
    c: &mut Circuit,
    qubits: &[Qubit],
    terms: &[(f64, &PauliString)],
    time: Angle,
    w: f64,
    r: f64,
    control: Option<Qubit>,
) -> Result<(), AlgoError> {
    if let Some((&(last_coeff, last), outer)) = terms.split_last() {
        for &(coeff, pauli) in outer {
            append_pauli_rotation(c, qubits, pauli, time.scaled(coeff * w / r), control)?;
        }
        append_pauli_rotation(
            c,
            qubits,
            last,
            time.scaled(2.0 * last_coeff * w / r),
            control,
        )?;
        for &(coeff, pauli) in outer.iter().rev() {
            append_pauli_rotation(c, qubits, pauli, time.scaled(coeff * w / r), control)?;
        }
    }
    Ok(())
}

/// Appends `e^{-i (angle/2) P}`, i.e. `Rz(angle)` conjugated into the basis of `P`, on
/// `qubits` (controlled by `control` when given). `P` must not be the identity.
fn append_pauli_rotation(
    c: &mut Circuit,
    qubits: &[Qubit],
    pauli: &PauliString,
    angle: Angle,
    control: Option<Qubit>,
) -> Result<(), AlgoError> {
    let (x, z) = (pauli.x_mask(), pauli.z_mask());
    // (qubit, has X part, has Z part) for every non-identity letter, lowest qubit first.
    let support: Vec<(Qubit, bool, bool)> = (0..qubits.len())
        .filter_map(|i| {
            let (xi, zi) = ((x >> i) & 1 == 1, (z >> i) & 1 == 1);
            (xi || zi).then_some((qubits[i], xi, zi))
        })
        .collect();
    for &(q, xi, zi) in &support {
        match (xi, zi) {
            (true, false) => {
                c.h(q)?;
            }
            (true, true) => {
                c.gate(qcore_ir::Gate::Sdg, q)?;
                c.h(q)?;
            }
            _ => {}
        }
    }
    for w in support.windows(2) {
        c.cx(w[0].0, w[1].0)?;
    }
    let target = support
        .last()
        .expect("identity terms are filtered out before this call")
        .0;
    match control {
        None => {
            c.rz(angle, target)?;
        }
        Some(ctrl) => append_crz(c, angle, ctrl, target)?,
    }
    for w in support.windows(2).rev() {
        c.cx(w[0].0, w[1].0)?;
    }
    for &(q, xi, zi) in support.iter().rev() {
        match (xi, zi) {
            (true, false) => {
                c.h(q)?;
            }
            (true, true) => {
                c.h(q)?;
                c.s(q)?;
            }
            _ => {}
        }
    }
    Ok(())
}
