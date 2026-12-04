//! The rule behind the opt-in automatic backend choice (`qcore_rt::run_auto`, Python
//! `method="auto"`). Thresholds are measured in `docs/benchmarks/auto-backend.md`.
//!
//! 1. Stabilizer, when every op is Clifford and the noise model has no Kraus channel.
//! 2. State vector, up to [`STATEVECTOR_ONLY_QUBITS`] qubits.
//! 3. Up to the default state-vector limit: MPS capped at [`auto_bond_cap`] with
//!    `fail_on_truncation` ([`run_capped_mps`]), then the state vector if the cap
//!    binds. Under gate errors, a cap that first binds after the first shot keeps
//!    the shots run so far: that shot and the rest run at [`raised_cap`], unless they
//!    bind there or the shots cost more than [`RAISED_MEAN_COST`] each (#127).
//! 4. Above it: MPS with default options.
//!
//! The rule looks at the circuit and the noise model only, so it is deterministic.

use crate::noise::NoiseModel;
use crate::{
    stabilizer, Backend, MpsBackend, MpsOptions, SeededRng, SimError, StabilizerBackend,
    StateVectorBackend, TruncationReport,
};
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
    /// MPS with `max_bond` and `fail_on_truncation` ([`run_capped_mps`]); the state
    /// vector if the cap binds.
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

/// The cap a late bind raises to: 1.5 × `cap` (#127). Late binds under gate noise
/// measured at most 1.25 × the cap (`docs/benchmarks/auto-backend.md`, "Late binds"),
/// while shots that need twice the cap cost far more than a state-vector shot at
/// n = 24 (1.86× the old fallback with a raise to twice the cap).
pub fn raised_cap(cap: usize) -> usize {
    cap.saturating_add(cap / 2)
}

/// The largest mean cost per shot, in shots at the cap, that the MPS run may reach once
/// the cap is raised (#127). A shot of bond dimension χ counts as `(χ / cap)³` shots at
/// the cap, and a shot near the cap measured 0.16–0.52 of a noisy state-vector shot at
/// n = 21–24, so above a mean of 2 MPS can lose.
pub const RAISED_MEAN_COST: u128 = 2;

/// The capped MPS trial of [`Plan::CappedMps`]: runs `shots` shots of `circuit` on
/// MPS with `max_bond` and `fail_on_truncation`, recording each finished shot, and
/// returns the truncation report, or `None` when the cap bound and the state vector
/// should run instead (the shots recorded so far are then not the result).
///
/// Under gate errors, where both MPS and the state vector run the circuit once per
/// shot, a cap that first binds at a later shot than the first keeps the earlier
/// shots: that shot reruns from its own generator state at [`raised_cap`], and so do
/// the remaining shots. That returns `None` too on a bind at the first shot or at the
/// raised cap, or once `Σ (χ / max_bond)³` over the shots so far, with χ each shot's
/// bond dimension, exceeds [`RAISED_MEAN_COST`] times their number. Without gate
/// errors any bind returns `None`: the gates run once for all shots, or (mid-circuit
/// measurement) the state vector shares work across shots in its outcome tree, which
/// per-shot MPS does not (#127). A cap that never binds
/// keeps the same singular values as no cap, so in every `Some` case the shots and
/// the report equal those of `MpsBackend::default()` (with `noise`) from the same
/// generator state.
pub fn run_capped_mps(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    max_bond: usize,
    shots: usize,
    rng: &mut SeededRng,
    record: &mut dyn FnMut(&[bool]),
) -> Result<Option<TruncationReport>, SimError> {
    let capped = |cap: usize| {
        let backend = MpsBackend::default().with_options(MpsOptions {
            max_bond: Some(cap),
            fail_on_truncation: true,
            ..MpsOptions::default()
        });
        match noise {
            Some(m) => backend.with_noise(m.clone()),
            None => backend,
        }
    };
    let bound = |result: Result<TruncationReport, SimError>| match result {
        Ok(report) => Ok(Some(report)),
        Err(SimError::TruncationRequired { .. }) => Ok(None),
        Err(e) => Err(e),
    };
    let first = capped(max_bond);
    if !noise.is_some_and(NoiseModel::has_gate_errors) {
        return bound(first.run_shots_with_report(circuit, shots, rng, record));
    }
    // Gate errors: one shot is one `shot` call, as in `run_shots_with_report`.
    let raised = capped(raised_cap(max_bond));
    let mut backend = &first;
    let mut at_first_cap = true;
    let mut report = TruncationReport::exact();
    let mut shot = 0;
    // Σ χ³ over the shots so far, against RAISED_MEAN_COST · cap³ per shot.
    let cube = |chi: usize| (chi as u128).pow(3);
    let mut cost = 0u128;
    while shot < shots {
        let before = rng.clone();
        match backend.shot(circuit, rng) {
            Ok((clbits, r)) => {
                shot += 1;
                cost += cube(r.max_bond);
                let budget = RAISED_MEAN_COST * cube(max_bond) * shot as u128;
                if cost > budget {
                    return Ok(None);
                }
                report.worst(&r);
                record(&clbits);
            }
            Err(SimError::TruncationRequired { .. }) if shot > 0 && at_first_cap => {
                // Up to here the cap changed nothing; redo this shot at the raised cap.
                *rng = before;
                backend = &raised;
                at_first_cap = false;
            }
            Err(SimError::TruncationRequired { .. }) => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KrausChannel, PauliChannel};
    use std::f64::consts::PI;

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

    /// Qubit 0 is measured in superposition; on outcome 1 a brickwork of `cz` (as
    /// `mcp` controlled by qubit 0) entangles the other qubits up to χ = 8, on
    /// outcome 0 they stay a product state.
    fn switched(n: usize) -> Circuit {
        switched_at(n, PI / 2.0)
    }

    /// As [`switched`], with outcome 1 drawn with probability `sin²(theta / 2)`.
    fn switched_at(n: usize, theta: f64) -> Circuit {
        let mut c = Circuit::new(n, n + 1);
        c.ry(theta, 0).unwrap();
        c.measure(0, n).unwrap();
        for q in 1..n {
            c.h(q).unwrap();
        }
        for layer in 0..5 {
            for q in (1 + layer % 2..n - 1).step_by(2) {
                c.mcp(PI, &[0, q, q + 1]).unwrap();
            }
            for q in 1..n {
                c.ry(0.7, q).unwrap();
            }
        }
        for q in 0..n {
            c.measure(q, q).unwrap();
        }
        c
    }

    fn noisy_ising(n: usize, steps: usize) -> Circuit {
        let mut c = Circuit::new(n, n);
        for _ in 0..steps {
            for q in 0..n - 1 {
                c.rzz(0.6, q, q + 1).unwrap();
            }
            for q in 0..n {
                c.rx(0.5, q).unwrap();
            }
        }
        c.measure_all().unwrap();
        c
    }

    fn depolarizing() -> NoiseModel {
        NoiseModel::new()
            .with_one_qubit_error(PauliChannel::depolarizing(1, 0.02).unwrap())
            .unwrap()
            .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
            .unwrap()
    }

    type Shots = Vec<Vec<bool>>;

    fn trial(
        c: &Circuit,
        noise: Option<&NoiseModel>,
        cap: usize,
        shots: usize,
        seed: u64,
    ) -> Option<(Shots, TruncationReport)> {
        let mut out = Vec::new();
        let mut rng = SeededRng::new(seed);
        run_capped_mps(c, noise, cap, shots, &mut rng, &mut |b| {
            out.push(b.to_vec())
        })
        .unwrap()
        .map(|report| (out, report))
    }

    fn explicit(
        c: &Circuit,
        noise: Option<&NoiseModel>,
        shots: usize,
        seed: u64,
    ) -> (Shots, TruncationReport) {
        let backend = match noise {
            Some(m) => MpsBackend::default().with_noise(m.clone()),
            None => MpsBackend::default(),
        };
        let mut out = Vec::new();
        let report = backend
            .run_shots_with_report(c, shots, &mut SeededRng::new(seed), &mut |b| {
                out.push(b.to_vec())
            })
            .unwrap();
        (out, report)
    }

    /// Gate errors too rare to occur in a test, so that a shot's χ follows its
    /// measurement outcome alone while MPS still runs per shot with error draws.
    fn rare_errors() -> NoiseModel {
        NoiseModel::new()
            .with_one_qubit_error(PauliChannel::bit_flip(1e-12).unwrap())
            .unwrap()
    }

    /// Each shot's χ on uncapped MPS, from `seed`.
    fn chis(c: &Circuit, noise: Option<&NoiseModel>, shots: usize, seed: u64) -> Vec<usize> {
        let backend = match noise {
            Some(m) => MpsBackend::default().with_noise(m.clone()),
            None => MpsBackend::default(),
        };
        let mut rng = SeededRng::new(seed);
        (0..shots)
            .map(|_| {
                let (_, report) = backend.shot(c, &mut rng).unwrap();
                report.max_bond
            })
            .collect()
    }

    /// The first seed whose shots satisfy `premise`.
    fn seed_where(
        c: &Circuit,
        noise: Option<&NoiseModel>,
        premise: impl Fn(&[usize]) -> bool,
    ) -> u64 {
        (0..512)
            .find(|&seed| premise(&chis(c, noise, 12, seed)))
            .expect("some seed satisfies the premise")
    }

    /// The rule on each shot's uncapped χ: the shots stay on MPS when the first fits
    /// `cap`, none needs more than the raised cap, and the mean cost stays in bounds.
    fn keeps(chis: &[usize], cap: usize) -> bool {
        chis[0] <= cap && within_share(chis, cap)
    }

    /// No shot needs more than the raised cap, and the mean cost stays in bounds.
    fn within_share(chis: &[usize], cap: usize) -> bool {
        let cube = |chi: usize| (chi as u128).pow(3);
        let mut cost = 0;
        chis.iter().enumerate().all(|(k, &chi)| {
            cost += cube(chi);
            chi <= raised_cap(cap) && cost <= RAISED_MEAN_COST * cube(cap) * (k + 1) as u128
        })
    }

    fn raised(chis: &[usize], cap: usize) -> bool {
        chis.iter().any(|&chi| chi > cap)
    }

    #[test]
    fn under_gate_errors_a_late_bind_keeps_the_shots_and_raises_the_cap() {
        let noise = rare_errors();
        let c = switched(7);
        let seed = seed_where(&c, Some(&noise), |chis| keeps(chis, 6) && raised(chis, 6));
        let (shots, report) =
            trial(&c, Some(&noise), 6, 12, seed).expect("χ = 8 fits the raised cap of 9");
        assert_eq!((shots, report), explicit(&c, Some(&noise), 12, seed));
        assert_eq!(report.max_bond, 8);

        // A raise at the second shot: (8/6)³ ≈ 2.4 plus shot 0 stays below 2 × 2.
        let second = seed_where(&c, Some(&noise), |chis| {
            chis[0] == 1 && chis[1] == 8 && keeps(chis, 6)
        });
        let (shots, _) = trial(&c, Some(&noise), 6, 12, second).expect("mean cost < 2");
        assert_eq!(shots, explicit(&c, Some(&noise), 12, second).0);

        // Depolarizing errors: χ varies from shot to shot around the cap of 15.
        let noise = depolarizing();
        let c = noisy_ising(8, 6);
        let seed = seed_where(&c, Some(&noise), |chis| keeps(chis, 15) && raised(chis, 15));
        let (shots, report) =
            trial(&c, Some(&noise), 15, 12, seed).expect("χ ≤ 22 fits the raised cap");
        assert_eq!((shots, report), explicit(&c, Some(&noise), 12, seed));
        assert!(report.max_bond > 15);

        // Many shots just above the cap (χ = 15–16 at a cap of 14) cost little more
        // than shots at the cap, so the run stays on MPS.
        let seed = seed_where(&c, Some(&noise), |chis| {
            keeps(chis, 14) && chis.iter().filter(|&&chi| chi > 14).count() > chis.len() / 2
        });
        let (shots, report) = trial(&c, Some(&noise), 14, 12, seed).expect("mean cost < 2");
        assert_eq!((shots, report), explicit(&c, Some(&noise), 12, seed));
    }

    #[test]
    fn a_first_shot_bind_a_bind_at_the_raised_cap_or_costly_shots_fall_back() {
        let noise = rare_errors();
        let c = switched(7);
        // Outcome 1 at the first shot and rarely after: a raise there would keep them.
        // Outcome 1 at the first shot; at a cap of 7 a raise there ((8/7)³ ≈ 1.5) would
        // keep every shot.
        let first = seed_where(&c, Some(&noise), |chis| {
            chis[0] == 8 && within_share(chis, 7)
        });
        assert_eq!(trial(&c, Some(&noise), 7, 12, first), None);
        // χ = 8 on one shot only: above the raised cap of 6 (1.5 × 4), though a raise
        // to twice the cap would keep it within the mean cost.
        let rare = switched_at(7, 0.6);
        let seed = seed_where(&rare, Some(&noise), |chis| {
            chis[0] == 1 && chis.iter().filter(|&&chi| chi == 8).count() == 1
        });
        assert_eq!(raised_cap(4), 6);
        assert_eq!(trial(&rare, Some(&noise), 4, 12, seed), None);
        // Every shot fits the raised cap of 9, but outcome 1 ((8/6)³ ≈ 2.4 shots at the
        // cap each) comes often enough to push the mean cost above 2.
        let costly = seed_where(&c, Some(&noise), |chis| {
            chis[0] == 1 && chis.iter().all(|&chi| chi <= 9) && !within_share(chis, 6)
        });
        assert_eq!(trial(&c, Some(&noise), 6, 12, costly), None);
    }

    #[test]
    fn without_gate_errors_any_bind_falls_back() {
        // Mid-circuit measurement: the state vector shares work across shots.
        let c = switched(7);
        let seed = seed_where(&c, None, |chis| keeps(chis, 6) && raised(chis, 6));
        assert_eq!(trial(&c, None, 6, 12, seed), None);
        let (shots, report) = trial(&c, None, 8, 12, seed).unwrap();
        assert_eq!((shots, report), explicit(&c, None, 12, seed));
        // Terminal measurements: the gates run once for all shots.
        let c = noisy_ising(8, 6);
        let chi = explicit(&c, None, 1, 0).1.max_bond;
        assert_eq!(chi, 14);
        assert_eq!(trial(&c, None, chi - 1, 10, 0), None);
        let (shots, report) = trial(&c, None, chi, 10, 0).unwrap();
        assert_eq!((shots, report), explicit(&c, None, 10, 0));
    }

    #[test]
    fn zero_shots_report_an_exact_run() {
        let c = switched(7);
        let (shots, report) = trial(&c, None, 1, 0, 0).unwrap();
        assert!(shots.is_empty());
        assert_eq!(report, explicit(&c, None, 0, 0).1);
    }

    #[test]
    fn unbound_parameters_are_not_clifford() {
        let mut c = Circuit::new(2, 0);
        c.rz(qcore_ir::Angle::param(0), 0).unwrap();
        assert_eq!(plan(&c, None), Plan::StateVector);
    }
}
