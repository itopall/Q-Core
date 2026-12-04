//! The identity gate `id` (#115) is the idle-noise hook: noiseless it changes nothing
//! on every backend and session; a rule that names `"id"` strikes it, and only it, even
//! between gates that fusion would merge.

use qcore_ir::Circuit;
use qcore_rt::Session;
use qcore_sim::{MpsOptions, NoiseModel, PauliChannel, SimOptions};

/// `X · id · X` on qubit 0, then a measurement: 0 without errors, 1 when the `id`
/// takes a bit flip.
fn circuit() -> Circuit {
    let mut c = Circuit::new(1, 1);
    c.x(0).unwrap().id(0).unwrap().x(0).unwrap();
    c.measure(0, 0).unwrap();
    c
}

fn model(gate: &str, p: f64) -> NoiseModel {
    NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(p).unwrap(), &[gate], None)
        .unwrap()
}

fn sessions(noise: &NoiseModel) -> Vec<(&'static str, Session)> {
    let exact = MpsOptions {
        truncation_threshold: 0.0,
        ..MpsOptions::default()
    };
    vec![
        (
            "statevector",
            Session::with_noise(1, 5, SimOptions::default(), noise.clone()).unwrap(),
        ),
        (
            "mps",
            Session::with_mps(1, 5, exact, Some(noise.clone())).unwrap(),
        ),
        (
            "density matrix",
            Session::with_density_matrix(1, 5, SimOptions::default(), Some(noise.clone())).unwrap(),
        ),
        (
            "stabilizer",
            Session::with_stabilizer(1, 5, Some(noise.clone())).unwrap(),
        ),
    ]
}

#[test]
fn a_rule_on_id_flips_it_on_every_backend() {
    for (name, mut s) in sessions(&model("id", 1.0)) {
        assert_eq!(s.apply(&circuit()).unwrap(), vec![true], "{name}");
    }
}

#[test]
fn rules_on_other_gates_leave_id_alone() {
    for (name, mut s) in sessions(&model("h", 1.0)) {
        assert_eq!(s.apply(&circuit()).unwrap(), vec![false], "{name}");
    }
}

#[test]
fn id_without_a_rule_is_the_identity() {
    for (name, mut s) in sessions(&NoiseModel::new()) {
        assert_eq!(s.apply(&circuit()).unwrap(), vec![false], "{name}");
    }
}
