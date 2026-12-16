//! Exact binary-tree state preparation for discrete probability distributions.

use qcore_ir::{Circuit, Qubit};

use crate::DirectorError;

/// Maximum number of qubits supported by [`prepare_distribution`] (16 outcomes).
pub const MAX_DISTRIBUTION_QUBITS: usize = 4;

const MAX_DISTRIBUTION_LEN: usize = 1 << MAX_DISTRIBUTION_QUBITS;

/// Returns the number of qubits needed to encode `len` outcomes:
/// `ceil(log2(len))`, and at least `1`.
pub fn distribution_qubits(len: usize) -> usize {
    if len <= 2 {
        1
    } else {
        (usize::BITS - (len - 1).leading_zeros()) as usize
    }
}

/// Validates `weights` as a discrete distribution and returns the largest weight.
pub(crate) fn validate_weights(weights: &[f64]) -> Result<f64, DirectorError> {
    if weights.is_empty() {
        return Err(DirectorError::EmptyWeights);
    }
    if weights.len() > MAX_DISTRIBUTION_LEN {
        return Err(DirectorError::TooManyWeights {
            len: weights.len(),
            max: MAX_DISTRIBUTION_LEN,
        });
    }

    let mut max_weight = 0.0_f64;
    for (index, &value) in weights.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(DirectorError::InvalidWeight { index, value });
        }
        if value > max_weight {
            max_weight = value;
        }
    }
    if max_weight == 0.0 {
        return Err(DirectorError::ZeroTotalWeight);
    }
    Ok(max_weight)
}

/// Appends the binary-tree state preparation for `weights` onto `circuit`
/// starting at qubit `offset`.
pub(crate) fn append_distribution(
    circuit: &mut Circuit,
    offset: Qubit,
    weights: &[f64],
) -> Result<(), DirectorError> {
    let max_weight = validate_weights(weights)?;
    let num_qubits = distribution_qubits(weights.len());
    let num_outcomes = 1usize << num_qubits;

    // Rescale by `max_weight` first so extreme finite weights cannot overflow
    // or underflow the sum.
    let mut probs = vec![0.0_f64; num_outcomes];
    let mut total = 0.0_f64;
    for (dst, &w) in probs.iter_mut().zip(weights) {
        let scaled = w / max_weight;
        *dst = scaled;
        total += scaled;
    }
    for p in &mut probs[..weights.len()] {
        *p /= total;
    }

    // Prepare from the highest qubit down to qubit 0. At qubit `m`, each value
    // `v` of the higher qubits `m+1..num_qubits` splits its probability mass
    // between bit `m = 0` (`p0`) and bit `m = 1` (`p1`).
    for m in (0..num_qubits).rev() {
        let controls: Vec<Qubit> = ((m + 1)..num_qubits).map(|q| offset + q).collect();
        let num_branches = 1usize << controls.len();
        let stride = 1usize << m;
        let mut angles = Vec::with_capacity(num_branches);

        for v in 0..num_branches {
            let base0 = v << (m + 1);
            let base1 = base0 | stride;
            let p0: f64 = probs[base0..base0 + stride].iter().sum();
            let p1: f64 = probs[base1..base1 + stride].iter().sum();
            let theta = if p0 + p1 == 0.0 {
                0.0
            } else {
                2.0 * p1.sqrt().atan2(p0.sqrt())
            };
            angles.push(theta);
        }

        apply_uc_ry(circuit, &controls, offset + m, &angles)?;
    }

    Ok(())
}

/// Builds a circuit that prepares a real-amplitude state whose outcome
/// probabilities match `weights / sum(weights)`.
///
/// The returned circuit has `k = distribution_qubits(weights.len())` qubits, no
/// classical bits, and uses only `Ry` and `CX` gates. Outcome indices follow
/// Q-Core's little-endian ordering (qubit `q` is bit `q`); outcomes at indices
/// `weights.len()..2^k` receive probability `0`. A single positive weight
/// yields a 1-qubit circuit with no gates.
///
/// Uses binary-tree preparation from the highest qubit `k - 1` down to `0`,
/// decomposing each level's uniformly controlled `Ry` recursively into `Ry` and
/// `CX` gates.
pub fn prepare_distribution(weights: &[f64]) -> Result<Circuit, DirectorError> {
    let _ = validate_weights(weights)?;
    let num_qubits = distribution_qubits(weights.len());
    let mut circuit = Circuit::new(num_qubits, 0);
    append_distribution(&mut circuit, 0, weights)?;
    Ok(circuit)
}

/// Applies a uniformly controlled `Ry` rotation on `target` controlled by
/// `controls`, where bit `j` of the angle index is the state of `controls[j]`.
///
/// Recurses on the highest control `c_high = controls[controls.len() - 1]` with
/// circuit order `UC(a), CX(c_high, target), UC(b), CX(c_high, target)` where
/// `a_j = (th_j + th_{j + half}) / 2` and `b_j = (th_j - th_{j + half}) / 2`.
/// Because `X · Ry(phi) · X = Ry(-phi)`, control `0` accumulates `a + b = th_j`
/// and control `1` accumulates `a - b = th_{j + half}`.
pub(crate) fn apply_uc_ry(
    circuit: &mut Circuit,
    controls: &[Qubit],
    target: Qubit,
    angles: &[f64],
) -> Result<(), DirectorError> {
    if angles.iter().all(|&a| a == 0.0) {
        return Ok(());
    }

    let Some((&c_high, rest)) = controls.split_last() else {
        let theta = angles[0];
        if theta != 0.0 {
            circuit.ry(theta, target)?;
        }
        return Ok(());
    };

    let half = angles.len() / 2;
    let mut a_angles = Vec::with_capacity(half);
    let mut b_angles = Vec::with_capacity(half);
    for j in 0..half {
        let th0 = angles[j];
        let th1 = angles[j + half];
        a_angles.push(0.5 * (th0 + th1));
        b_angles.push(0.5 * (th0 - th1));
    }

    apply_uc_ry(circuit, rest, target, &a_angles)?;
    if !b_angles.iter().all(|&b| b == 0.0) {
        circuit.cx(c_high, target)?;
        apply_uc_ry(circuit, rest, target, &b_angles)?;
        circuit.cx(c_high, target)?;
    }

    Ok(())
}

/// Appends a controlled `Ry(theta)` on `target` controlled by `control`,
/// decomposed as `Ry(theta/2), CX(control, target), Ry(-theta/2), CX(control, target)`.
///
/// Leaves `target` unchanged when `control` is `|0⟩` and applies `Ry(theta)`
/// when `control` is `|1⟩`. Emits no gates when `theta == 0.0`.
pub(crate) fn append_controlled_ry(
    circuit: &mut Circuit,
    control: Qubit,
    target: Qubit,
    theta: f64,
) -> Result<(), DirectorError> {
    if theta == 0.0 {
        return Ok(());
    }
    let half = 0.5 * theta;
    circuit.ry(half, target)?;
    circuit.cx(control, target)?;
    circuit.ry(-half, target)?;
    circuit.cx(control, target)?;
    Ok(())
}
