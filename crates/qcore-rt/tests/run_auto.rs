//! `run_auto` on the benchmark families of `docs/benchmarks/auto-backend.md`: the
//! chosen backend, and counts equal to an explicit run on it with the same seed.

use qcore_ir::Circuit;
use qcore_rt::{run, run_auto, run_auto_memory, run_mps, run_on, Method};
use qcore_sim::{
    KrausChannel, MpsBackend, NoiseModel, PauliChannel, StabilizerBackend, StateVectorBackend,
};
use std::f64::consts::PI;

fn measured(mut c: Circuit) -> Circuit {
    c.measure_all().unwrap();
    c
}

fn new(n: usize) -> Circuit {
    Circuit::new(n, n)
}

fn ghz(n: usize) -> Circuit {
    let mut c = new(n);
    c.h(0).unwrap();
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
    }
    measured(c)
}

/// GHZ with a non-Clifford first rotation, so the stabilizer cannot take it.
fn tilted_ghz(n: usize) -> Circuit {
    let mut c = new(n);
    c.ry(0.3, 0).unwrap();
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
    }
    measured(c)
}

fn ising(n: usize, steps: usize) -> Circuit {
    let mut c = new(n);
    for _ in 0..steps {
        for q in 0..n - 1 {
            c.rzz(0.2, q, q + 1).unwrap();
        }
        for q in 0..n {
            c.rx(0.2, q).unwrap();
        }
    }
    measured(c)
}

fn qaoa_ring(n: usize) -> Circuit {
    let mut c = new(n);
    for q in 0..n {
        c.h(q).unwrap();
    }
    for q in 0..n {
        c.rzz(0.7, q, (q + 1) % n).unwrap();
    }
    for q in 0..n {
        c.rx(0.6, q).unwrap();
    }
    measured(c)
}

/// The benchmark QFT: its bond dimension reaches 2^(n/2), far above the cap.
fn qft(n: usize) -> Circuit {
    let mut c = new(n);
    for q in 0..n {
        c.ry(0.1 + 0.05 * q as f64, q).unwrap();
    }
    for j in (0..n).rev() {
        c.h(j).unwrap();
        for k in (0..j).rev() {
            c.cp(PI / f64::from(1u32 << (j - k)), k, j).unwrap();
        }
    }
    for q in 0..n / 2 {
        c.swap(q, n - 1 - q).unwrap();
    }
    measured(c)
}

fn amplitude_damping() -> NoiseModel {
    NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.05).unwrap())
}

fn bit_flip() -> NoiseModel {
    NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(0.05).unwrap())
        .unwrap()
}

#[test]
fn clifford_runs_on_the_stabilizer() {
    for (c, noise) in [
        (ghz(5), None),
        (ghz(300), None),
        (ghz(40), Some(bit_flip())),
    ] {
        let auto = run_auto(&c, 200, 3, noise.as_ref()).unwrap();
        assert_eq!(auto.method, Method::Stabilizer);
        assert_eq!(auto.report, None);
        let backend = match noise {
            Some(m) => StabilizerBackend::default().with_noise(m),
            None => StabilizerBackend::default(),
        };
        assert_eq!(auto.counts, run_on(&backend, &c, 200, 3).unwrap());
    }
}

#[test]
fn kraus_noise_never_runs_on_the_stabilizer() {
    let noise = amplitude_damping();
    let small = run_auto(&ghz(4), 300, 8, Some(&noise)).unwrap();
    assert_eq!(small.method, Method::StateVector);
    let backend = StateVectorBackend::default().with_noise(noise.clone());
    assert_eq!(small.counts, run_on(&backend, &ghz(4), 300, 8).unwrap());

    let large = run_auto(&ghz(40), 20, 8, Some(&noise)).unwrap();
    assert_eq!(large.method, Method::Mps);
}

#[test]
fn small_circuits_run_on_the_state_vector() {
    let c = tilted_ghz(20);
    let auto = run_auto(&c, 500, 1, None).unwrap();
    assert_eq!(auto.method, Method::StateVector);
    assert_eq!(auto.counts, run(&c, 500, 1).unwrap());
}

#[test]
fn low_entanglement_families_at_24_qubits_run_on_mps() {
    for c in [tilted_ghz(24), ising(24, 10), qaoa_ring(24)] {
        let auto = run_auto(&c, 400, 9, None).unwrap();
        assert_eq!(auto.method, Method::Mps);
        let (counts, report) = run_mps(&MpsBackend::default(), &c, 400, 9).unwrap();
        assert_eq!(auto.counts, counts);
        assert_eq!(auto.report, Some(report));
    }
}

#[test]
fn above_the_state_vector_limit_mps_runs_uncapped() {
    let c = tilted_ghz(200);
    let auto = run_auto(&c, 100, 2, None).unwrap();
    assert_eq!(auto.method, Method::Mps);
    assert_eq!(auto.report.map(|r| r.max_bond), Some(2));
}

#[test]
fn qft_falls_back_to_the_state_vector() {
    let c = qft(21);
    let auto = run_auto(&c, 300, 4, None).unwrap();
    assert_eq!(auto.method, Method::StateVector);
    assert_eq!(auto.report, None);
    assert_eq!(auto.counts, run(&c, 300, 4).unwrap());
}

/// Qubit 0 is measured in superposition; on outcome 1 `layers` layers of a `cz`
/// brickwork (as `mcp` controlled by qubit 0) entangle qubits 1–16 (χ = 32 after 9
/// layers, 64 after 11), on outcome 0 they stay a product state.
fn switched(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, n + 1);
    c.h(0).unwrap();
    c.measure(0, n).unwrap();
    for q in 1..n {
        c.h(q).unwrap();
    }
    for layer in 0..layers {
        for q in (1 + layer % 2..16).step_by(2) {
            c.mcp(PI, &[0, q, q + 1]).unwrap();
        }
        for q in 1..=16 {
            c.ry(0.7, q).unwrap();
        }
    }
    measured_into_first(c)
}

fn measured_into_first(mut c: Circuit) -> Circuit {
    for q in 0..c.num_qubits() {
        c.measure(q, q).unwrap();
    }
    c
}

/// Bit flips too rare to occur: MPS and the state vector run per shot.
fn rare_bit_flips() -> NoiseModel {
    NoiseModel::new()
        .with_one_qubit_error(PauliChannel::bit_flip(1e-12).unwrap())
        .unwrap()
}

#[test]
fn under_gate_noise_mps_runs_per_shot_within_the_cap() {
    let noise = rare_bit_flips();
    let c = switched(21, 9);
    let auto = run_auto(&c, 4, 2, Some(&noise)).unwrap();
    assert_eq!(auto.method, Method::Mps);
    let backend = MpsBackend::default().with_noise(noise.clone());
    let (counts, report) = run_mps(&backend, &c, 4, 2).unwrap();
    assert_eq!(report.max_bond, 32);
    assert_eq!(auto.counts, counts);
    assert_eq!(auto.report, Some(report));
    let memory = run_auto_memory(&c, 4, 2, Some(&noise)).unwrap();
    assert_eq!(memory.method, Method::Mps);
    assert_eq!(memory.memory.counts(), counts);
    // Seed 2 draws outcome 1 at the last shot, which reaches χ = 32, the cap.
    let outcomes: Vec<bool> = memory.memory.iter().map(|shot| shot[21]).collect();
    assert_eq!(outcomes, [false, false, false, true]);
}

#[test]
fn under_gate_noise_a_late_bind_beyond_the_raised_cap_falls_back() {
    // Seed 2: the cap (32 at n = 21) first binds at the second shot; that shot reruns
    // at the raised cap of 48, which χ = 64 exceeds, so the state vector runs (#127).
    let noise = rare_bit_flips();
    let c = switched(21, 11);
    let auto = run_auto(&c, 4, 2, Some(&noise)).unwrap();
    assert_eq!(auto.method, Method::StateVector);
    assert_eq!(auto.report, None);
    let backend = StateVectorBackend::default().with_noise(noise);
    assert_eq!(auto.counts, run_on(&backend, &c, 4, 2).unwrap());
}

#[test]
fn explicit_methods_are_unchanged() {
    // `run` stays on the state vector, whatever `run_auto` would pick.
    let c = ghz(6);
    let sv = run_on(&StateVectorBackend::default(), &c, 200, 5).unwrap();
    assert_eq!(run(&c, 200, 5).unwrap(), sv);
    assert_eq!(
        run_auto(&c, 200, 5, None).unwrap().method,
        Method::Stabilizer
    );
}

#[test]
fn errors_propagate() {
    let mut c = new(2);
    c.rz(qcore_ir::Angle::param(0), 0).unwrap();
    assert!(run_auto(&measured(c), 10, 0, None).is_err());
}

#[test]
fn method_names_match_python() {
    let names: Vec<&str> = [Method::Stabilizer, Method::StateVector, Method::Mps]
        .iter()
        .map(|m| m.as_str())
        .collect();
    assert_eq!(names, ["stabilizer", "statevector", "mps"]);
}
