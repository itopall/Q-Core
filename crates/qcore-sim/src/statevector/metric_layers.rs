//! Layers of commuting generators and the block-diagonal and diagonal parts of the
//! metric tensor (`docs/shot-based-metrics.md`, D1 and D3).
//!
//! Determinism: as in [`StateVector::metric_tensor`], ops are applied one at a time and
//! every sum is sequential in basis order.

use super::second_order::{occurrences, symmetrise, to_parameters};
use super::{SimOptions, StateVector};
use crate::SimError;
use qcore_ir::{Angle, Circuit, Gate, Op, Qubit};
use std::ops::Range;

/// The value one measurement shot gives of the generator of a parametric gate, after
/// the basis change of its [`MetricLayer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generator {
    qubits: Vec<Qubit>,
    /// `Rx`, `Ry`, `Rz` (`±1/2`); otherwise `Phase` and `Mcp` (`−1` or `0`).
    rotation: bool,
}

impl Generator {
    /// The value for the outcome where `bit(q)` is qubit `q`'s measured bit.
    pub fn value(&self, bit: impl Fn(Qubit) -> bool) -> f64 {
        let all_ones = self.qubits.iter().all(|&q| bit(q));
        match (self.rotation, all_ones) {
            (true, false) => 0.5,
            (true, true) => -0.5,
            (false, false) => 0.0,
            // `Phase(θ) = e^{iθΠ}`, while the rotations are `e^{−iθP/2}`.
            (false, true) => -1.0,
        }
    }
}

/// A maximal run of consecutive parametric ops whose generators are read in one product
/// basis.
#[derive(Clone, Debug)]
pub struct MetricLayer {
    /// The positions of the layer's ops in the circuit.
    pub ops: Range<usize>,
    /// The basis change after the ops before the layer: `H` on an `X` qubit, `Sdg` and
    /// `H` on a `Y` qubit.
    pub rotations: Vec<Op>,
    /// One per op of the layer, in op order.
    pub generators: Vec<Generator>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Basis {
    X,
    Y,
    Z,
}

/// The [`MetricLayer`]s of `circuit`, in op order. Any op without a parameter ends a
/// layer, and nothing is reordered. The generators of all layers, in order, are the
/// parametric top-level ops of the circuit.
pub fn metric_layers(circuit: &Circuit) -> Vec<MetricLayer> {
    let mut layers: Vec<MetricLayer> = Vec::new();
    let mut basis: Vec<Option<Basis>> = vec![None; circuit.num_qubits()];
    let mut open = false;
    for (pos, op) in circuit.ops().iter().enumerate() {
        let parametric = matches!(op.angle(), Some(Angle::Param { .. }));
        let (qubits, needed, rotation) = match op {
            Op::Gate { gate, target } if parametric => {
                let (needed, rotation) = match gate {
                    Gate::Rx(_) => (Basis::X, true),
                    Gate::Ry(_) => (Basis::Y, true),
                    Gate::Rz(_) => (Basis::Z, true),
                    // The only other gate with an angle is `Phase`.
                    _ => (Basis::Z, false),
                };
                (vec![*target], needed, rotation)
            }
            Op::Mcp { qubits, .. } if parametric => (qubits.to_vec(), Basis::Z, false),
            _ => {
                open = false;
                continue;
            }
        };
        let conflict = qubits
            .iter()
            .any(|&q| basis[q].is_some_and(|b| b != needed));
        if !open || conflict {
            basis.fill(None);
            layers.push(MetricLayer {
                ops: pos..pos,
                rotations: Vec::new(),
                generators: Vec::new(),
            });
            open = true;
        }
        // A layer was pushed above or is still open from an earlier op.
        let layer = layers.last_mut().expect("an open layer");
        for &q in &qubits {
            if basis[q].is_none() {
                basis[q] = Some(needed);
                let gates: &[Gate] = match needed {
                    Basis::X => &[Gate::H],
                    Basis::Y => &[Gate::Sdg, Gate::H],
                    Basis::Z => &[],
                };
                layer
                    .rotations
                    .extend(gates.iter().map(|&gate| Op::Gate { gate, target: q }));
            }
        }
        layer.ops.end = pos + 1;
        layer.generators.push(Generator { qubits, rotation });
    }
    layers
}

/// The chain rule from a matrix over the parametric top-level ops of `circuit` (row-major,
/// in op order) to the parameters (row-major `num_params × num_params`), symmetrised.
pub fn occurrence_metric_to_parameters(circuit: &Circuit, per_occurrence: &[f64]) -> Vec<f64> {
    let num_params = circuit.num_params();
    let mut metric = to_parameters(per_occurrence, &occurrences(circuit), num_params);
    symmetrise(&mut metric, num_params);
    metric
}

impl StateVector {
    /// The part of [`StateVector::metric_tensor`] that keeps the occurrence pairs within
    /// one [`MetricLayer`], or only the pairs `j = k` when `diagonal`: per layer the
    /// covariances of the generators on the state before it, then the chain rule.
    ///
    /// Cost: one forward pass plus, per layer, a rotated copy. Fails as
    /// [`StateVector::metric_tensor`] does.
    pub fn metric_tensor_layers(
        circuit: &Circuit,
        values: &[f64],
        diagonal: bool,
        options: SimOptions,
    ) -> Result<Vec<f64>, SimError> {
        if circuit.has_non_unitary() {
            return Err(SimError::NonUnitaryCircuit);
        }
        let bound = circuit.bind(values).map_err(SimError::InvalidParameters)?;
        let ops = bound.ops();
        let m = occurrences(circuit).len();
        let mut per_occ = vec![0.0; m * m];
        let mut main = StateVector::zero_with(circuit.num_qubits(), options)?;
        let mut rotated = main.clone();
        let (mut applied, mut first) = (0, 0);
        for layer in metric_layers(circuit) {
            for op in &ops[applied..layer.ops.start] {
                main.apply_unitary_op(op, false)?;
            }
            applied = layer.ops.start;
            rotated.amps.copy_from_slice(&main.amps);
            for op in &layer.rotations {
                rotated.apply_unitary_op(op, false)?;
            }
            let probabilities = rotated.probabilities();
            let len = layer.generators.len();
            let value = |j: usize, i: usize| layer.generators[j].value(|q| (i >> q) & 1 == 1);
            let mean: Vec<f64> = (0..len)
                .map(|j| {
                    let mut sum = 0.0;
                    for (i, p) in probabilities.iter().enumerate() {
                        sum += p * value(j, i);
                    }
                    sum
                })
                .collect();
            for j in 0..len {
                let last = if diagonal { j + 1 } else { len };
                for k in j..last {
                    let mut g = 0.0;
                    for (i, p) in probabilities.iter().enumerate() {
                        g += p * (value(j, i) - mean[j]) * (value(k, i) - mean[k]);
                    }
                    per_occ[(first + j) * m + first + k] = g;
                    per_occ[(first + k) * m + first + j] = g;
                }
            }
            first += len;
        }
        Ok(occurrence_metric_to_parameters(circuit, &per_occ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_of_a_mixed_circuit() {
        let p = Angle::param(0);
        let mut c = Circuit::new(3, 0);
        c.rx(p, 0).unwrap().ry(p, 1).unwrap().rz(p, 2).unwrap();
        // Another basis on qubit 0 starts a layer; `Phase` and `Mcp` share `Z`.
        c.gate(Gate::Phase(p), 0).unwrap();
        c.mcp(p, &[0, 2]).unwrap();
        c.cx(0, 1).unwrap();
        c.ry(p, 0).unwrap();
        // A constant angle ends the run.
        c.rz(0.3, 1).unwrap();
        c.ry(p, 0).unwrap();
        let layers = metric_layers(&c);
        let ranges: Vec<_> = layers.iter().map(|l| l.ops.clone()).collect();
        assert_eq!(ranges, [0..3, 3..5, 6..7, 8..9]);
        let gate = |gate, target| Op::Gate { gate, target };
        assert_eq!(
            layers[0].rotations,
            [gate(Gate::H, 0), gate(Gate::Sdg, 1), gate(Gate::H, 1)]
        );
        assert!(layers[1].rotations.is_empty());
        assert_eq!(layers[1].generators[0].value(|_| true), -1.0);
        assert_eq!(layers[1].generators[1].value(|q| q == 0), 0.0);
        assert_eq!(layers[0].generators[0].value(|_| false), 0.5);
    }
}
