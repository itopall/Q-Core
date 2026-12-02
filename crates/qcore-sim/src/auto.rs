//! The rule behind the opt-in automatic backend choice (`qcore_rt::run_auto`, Python
//! `method="auto"`). Thresholds are measured in `docs/benchmarks/auto-backend.md`.
//!
//! 1. Stabilizer, when every op is Clifford and the noise model has no Kraus channel.
//! 2. State vector, up to [`STATEVECTOR_ONLY_QUBITS`] qubits.
//! 3. Up to the default state-vector limit: MPS capped at [`auto_bond_cap`] with
//!    `fail_on_truncation`, then the state vector if the cap binds.
//! 4. Above it: MPS with default options.
//!
//! The rule looks at the circuit and the noise model only, so it is deterministic.

use crate::noise::NoiseModel;
use crate::{stabilizer, Backend, StabilizerBackend, StateVectorBackend};
use qcore_ir::Circuit;
use std::fmt;

/// Up to this many qubits the state vector runs without trying MPS first: it takes
/// about 0.1 s or less there, and a stopped MPS trial can cost several times that.
pub const STATEVECTOR_ONLY_QUBITS: usize = 20;

/// A backend the automatic choice can report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Method {
    Stabilizer,
    StateVector,
    Mps,
}

impl Method {
    /// The name Python's `method=` takes for this backend.
    pub fn as_str(self) -> &'static str {
        match self {
            Method::Stabilizer => "stabilizer",
            Method::StateVector => "statevector",
            Method::Mps => "mps",
        }
    }
}

impl fmt::Display for Method {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What to run, decided before any simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Stabilizer,
    StateVector,
    /// MPS with `max_bond` and `fail_on_truncation`; the state vector if the cap binds.
    CappedMps {
        max_bond: usize,
    },
    /// MPS with default options.
    Mps,
}

/// The bond-dimension cap of the MPS trial on `n` qubits: `2^(⌊n/2⌋ − 5)`, where MPS
/// and the state vector took about the same time on the brickwork sweep.
pub fn auto_bond_cap(n: usize) -> usize {
    1usize << (n / 2).saturating_sub(5)
}

/// True when the stabilizer backend can run `circuit` under `noise`: every op is
/// Clifford, the noise has no Kraus channel and the qubits fit.
pub fn fits_stabilizer(circuit: &Circuit, noise: Option<&NoiseModel>) -> bool {
    circuit.num_qubits() <= StabilizerBackend::default().capabilities().max_qubits
        && !noise.is_some_and(NoiseModel::has_kraus)
        && stabilizer::is_clifford(circuit)
}

/// The plan for `circuit` under `noise`.
pub fn plan(circuit: &Circuit, noise: Option<&NoiseModel>) -> Plan {
    let n = circuit.num_qubits();
    if fits_stabilizer(circuit, noise) {
        Plan::Stabilizer
    } else if n <= STATEVECTOR_ONLY_QUBITS {
        Plan::StateVector
    } else if n <= StateVectorBackend::default().capabilities().max_qubits {
        Plan::CappedMps {
            max_bond: auto_bond_cap(n),
        }
    } else {
        Plan::Mps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KrausChannel, PauliChannel};

    fn line(n: usize) -> Circuit {
        let mut c = Circuit::new(n, 0);
        c.h(0).unwrap();
        for q in 0..n - 1 {
            c.cx(q, q + 1).unwrap();
        }
        c
    }

    fn with_t(n: usize) -> Circuit {
        let mut c = line(n);
        c.t(0).unwrap();
        c
    }

    #[test]
    fn cap_doubles_every_two_qubits() {
        let caps: Vec<usize> = [20, 21, 22, 23, 24, 26, 30]
            .iter()
            .map(|&n| auto_bond_cap(n))
            .collect();
        assert_eq!(caps, [32, 32, 64, 64, 128, 256, 1024]);
        assert_eq!(auto_bond_cap(0), 1);
    }

    #[test]
    fn clifford_goes_to_the_stabilizer_unless_noise_has_kraus() {
        assert_eq!(plan(&line(3), None), Plan::Stabilizer);
        assert_eq!(plan(&line(200), None), Plan::Stabilizer);
        let pauli = NoiseModel::new()
            .with_one_qubit_error(PauliChannel::bit_flip(0.1).unwrap())
            .unwrap();
        assert_eq!(plan(&line(3), Some(&pauli)), Plan::Stabilizer);
        let kraus =
            NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap());
        assert_eq!(plan(&line(3), Some(&kraus)), Plan::StateVector);
        assert_eq!(plan(&line(200), Some(&kraus)), Plan::Mps);
    }

    #[test]
    fn non_clifford_by_size() {
        assert_eq!(plan(&with_t(20), None), Plan::StateVector);
        assert_eq!(plan(&with_t(21), None), Plan::CappedMps { max_bond: 32 });
        assert_eq!(plan(&with_t(24), None), Plan::CappedMps { max_bond: 128 });
        assert_eq!(plan(&with_t(25), None), Plan::Mps);
    }

    #[test]
    fn unbound_parameters_are_not_clifford() {
        let mut c = Circuit::new(2, 0);
        c.rz(qcore_ir::Angle::param(0), 0).unwrap();
        assert_eq!(plan(&c, None), Plan::StateVector);
    }
}
