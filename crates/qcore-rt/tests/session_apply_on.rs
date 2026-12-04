//! `Session::apply_on`: a narrower circuit applied to chosen qubits gives bitwise the
//! outcomes and peeks of the equivalent full-width circuit on every backend, noise
//! rules name session qubits, and a bad qubit map is an error that leaves the session
//! as it was.

use qcore_ir::{Circuit, TimeUnit};
use qcore_rt::Session;
use qcore_sim::{MpsOptions, NoiseModel, PauliChannel, ReadoutError, SimError, SimOptions};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
enum Method {
    StateVector,
    Mps,
    DensityMatrix,
    Stabilizer,
}

const ALL: [Method; 4] = [
    Method::StateVector,
    Method::Mps,
    Method::DensityMatrix,
    Method::Stabilizer,
];

fn session(method: Method, n: usize, seed: u64, noise: Option<NoiseModel>) -> Session {
    let exact = MpsOptions {
        truncation_threshold: 0.0,
        ..MpsOptions::default()
    };
    match (method, noise) {
        (Method::StateVector, None) => Session::new(n, seed),
        (Method::StateVector, Some(noise)) => {
            Session::with_noise(n, seed, SimOptions::default(), noise)
        }
        (Method::Mps, noise) => Session::with_mps(n, seed, exact, noise),
        (Method::DensityMatrix, noise) => {
            Session::with_density_matrix(n, seed, SimOptions::default(), noise)
        }
        (Method::Stabilizer, noise) => Session::with_stabilizer(n, seed, noise),
    }
    .unwrap()
}

/// Gates on `q[0..3]`, Clifford only when `clifford`; built once on a 3-qubit circuit
/// with `q = [0, 1, 2]` and once on the full register with the map, so the full-width
/// circuit does not come from the code under test.
fn unitary(c: &mut Circuit, q: &[usize], clifford: bool) {
    let angle = if clifford { PI / 2.0 } else { 0.37 };
    c.h(q[0]).unwrap().s(q[1]).unwrap().cx(q[0], q[2]).unwrap();
    c.rz(angle, q[2]).unwrap().cz(q[2], q[1]).unwrap();
    c.swap(q[1], q[0]).unwrap().y(q[2]).unwrap();
    c.cp(if clifford { PI } else { 0.81 }, q[0], q[1]).unwrap();
    if clifford {
        c.mcz(&[q[2], q[0]]).unwrap();
    } else {
        c.mcz(&[q[2], q[0], q[1]]).unwrap();
    }
    c.barrier().unwrap();
    c.delay(30.0, TimeUnit::Ns, q[1]).unwrap();
    c.h(q[1]).unwrap().x(q[2]).unwrap();
}

/// Measures and resets on `q[0..3]` into clbits `0..3` (clbit 3 is never written).
fn readout(c: &mut Circuit, q: &[usize]) {
    c.measure(q[1], 0).unwrap().h(q[1]).unwrap();
    c.reset(q[2])
        .unwrap()
        .h(q[2])
        .unwrap()
        .cx(q[2], q[0])
        .unwrap();
    c.measure(q[0], 2).unwrap().measure(q[2], 1).unwrap();
}

fn narrow(build: impl Fn(&mut Circuit, &[usize]), clbits: usize) -> Circuit {
    let mut c = Circuit::new(3, clbits);
    build(&mut c, &[0, 1, 2]);
    c
}

fn wide(build: impl Fn(&mut Circuit, &[usize]), n: usize, map: &[usize], clbits: usize) -> Circuit {
    let mut c = Circuit::new(n, clbits);
    build(&mut c, map);
    c
}

/// Noise whose rules name session qubits 2, 4 and 5 (Pauli only, so the stabilizer
/// session takes it).
fn noise() -> NoiseModel {
    NoiseModel::new()
        .with_gate_error(
            PauliChannel::bit_flip(0.2).unwrap(),
            &["h", "x", "y", "s"],
            Some(&[5]),
        )
        .unwrap()
        .with_gate_error(
            PauliChannel::depolarizing(2, 0.1).unwrap(),
            &["cx", "cz", "swap"],
            Some(&[2, 4]),
        )
        .unwrap()
        .with_gate_error(
            PauliChannel::bit_flip(0.15).unwrap(),
            &["reset"],
            Some(&[5]),
        )
        .unwrap()
        .with_gate_error(PauliChannel::bit_flip(0.1).unwrap(), &["delay"], Some(&[2]))
        .unwrap()
        .with_readout_error_on(4, ReadoutError::new(0.2, 0.1).unwrap())
}

const N: usize = 6;
/// No circuit qubit keeps its index, so an op left unmapped lands elsewhere.
const MAP: [usize; 3] = [4, 2, 5];

/// Many rounds of the narrow circuits through `apply_on` and of their full-width
/// equivalents through `apply`: same bits, same peeks, same later draws.
fn assert_mapped_matches_full_width(method: Method, model: Option<NoiseModel>) {
    let clifford = matches!(method, Method::Stabilizer);
    let gates = |c: &mut Circuit, q: &[usize]| unitary(c, q, clifford);
    let (narrow_u, narrow_r) = (narrow(gates, 0), narrow(readout, 4));
    let (wide_u, wide_r) = (wide(gates, N, &MAP, 0), wide(readout, N, &MAP, 4));
    for seed in 0..8 {
        let mut mapped = session(method, N, seed, model.clone());
        let mut full = session(method, N, seed, model.clone());
        for round in 0..12 {
            assert_eq!(
                mapped.apply_on(&narrow_u, &MAP).unwrap(),
                full.apply(&wide_u).unwrap()
            );
            let bits = mapped.apply_on(&narrow_r, &MAP).unwrap();
            assert_eq!(bits.len(), 4);
            assert!(!bits[3], "an unwritten clbit is reported as false");
            assert_eq!(
                bits,
                full.apply(&wide_r).unwrap(),
                "{method:?} seed {seed} round {round}"
            );
            if round % 4 == 3 {
                assert_eq!(
                    mapped.probabilities().unwrap(),
                    full.probabilities().unwrap()
                );
            }
        }
        assert_eq!(
            mapped.probabilities().unwrap(),
            full.probabilities().unwrap()
        );
        assert_eq!(mapped.sample(64).unwrap(), full.sample(64).unwrap());
        assert_eq!(mapped.measure(5).unwrap(), full.measure(5).unwrap());
    }
}

#[test]
fn mapped_apply_matches_the_full_width_circuit_bitwise() {
    for method in ALL {
        assert_mapped_matches_full_width(method, None);
    }
}

#[test]
fn mapped_apply_matches_the_full_width_circuit_bitwise_under_noise() {
    for method in ALL {
        assert_mapped_matches_full_width(method, Some(noise()));
    }
}

#[test]
fn noise_rules_name_session_qubits() {
    // A certain bit flip after `x` on session qubit 3 only, and a certain readout flip
    // on session qubit 0 only: the circuit's own qubit numbers must not match them.
    let model = NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(1.0).unwrap(), &["x"], Some(&[3]))
        .unwrap()
        .with_readout_error_on(0, ReadoutError::new(1.0, 0.0).unwrap());
    let mut flip = Circuit::new(2, 2);
    flip.x(0).unwrap().x(1).unwrap();
    flip.measure(0, 0).unwrap().measure(1, 1).unwrap();
    for method in ALL {
        let mut s = session(method, 4, 7, Some(model.clone()));
        // Circuit qubit 0 → session 3 (x undone by the error), 1 → session 0 (x stays,
        // and its readout of 1 stays 1).
        assert_eq!(
            s.apply_on(&flip, &[3, 0]).unwrap(),
            vec![false, true],
            "{method:?}"
        );
        assert_eq!(s.probability(3).unwrap(), 0.0, "{method:?}");
        assert_eq!(s.probability(0).unwrap(), 1.0, "{method:?}");
        // Session qubit 2 has no rule: x stays, but session qubit 0's readout reports
        // its 0 as 1.
        s.reset(0).unwrap();
        assert_eq!(
            s.apply_on(&flip, &[2, 0]).unwrap(),
            vec![true, true],
            "{method:?}"
        );
    }
}

#[test]
fn a_bad_qubit_map_is_an_error_and_changes_nothing() {
    let mut c = Circuit::new(2, 1);
    c.h(0).unwrap().cx(0, 1).unwrap().measure(1, 0).unwrap();
    let mut t = Circuit::new(1, 0);
    t.t(0).unwrap();
    for method in ALL {
        let mut s = session(method, 4, 3, Some(noise_small()));
        let mut fresh = session(method, 4, 3, Some(noise_small()));
        let mut h = Circuit::new(1, 0);
        h.h(0).unwrap();
        s.apply_on(&h, &[2]).unwrap();
        fresh.apply_on(&h, &[2]).unwrap();
        assert_eq!(
            s.apply_on(&c, &[1]),
            Err(SimError::QubitMapSizeMismatch {
                circuit: 2,
                qubits: 1
            })
        );
        assert_eq!(
            s.apply_on(&c, &[1, 2, 3]),
            Err(SimError::QubitMapSizeMismatch {
                circuit: 2,
                qubits: 3
            })
        );
        assert_eq!(
            s.apply_on(&c, &[2, 2]),
            Err(SimError::DuplicateQubit { qubit: 2 })
        );
        assert_eq!(
            s.apply_on(&c, &[0, 4]),
            Err(SimError::QubitOutOfRange {
                qubit: 4,
                num_qubits: 4
            })
        );
        let mut param = Circuit::new(1, 0);
        param.rz(qcore_ir::Angle::param(0), 0).unwrap();
        assert_eq!(
            s.apply_on(&param, &[1]),
            Err(SimError::UnboundParameters { count: 1 })
        );
        if matches!(method, Method::Stabilizer) {
            assert_eq!(
                s.apply_on(&t, &[1]),
                Err(SimError::NotClifford { index: 0 })
            );
        }
        // Nothing was queued and nothing drawn: the session goes on like a fresh one.
        for _ in 0..10 {
            assert_eq!(
                s.apply_on(&c, &[2, 0]).unwrap(),
                fresh.apply_on(&c, &[2, 0]).unwrap()
            );
        }
        assert_eq!(s.probabilities().unwrap(), fresh.probabilities().unwrap());
    }
}

fn noise_small() -> NoiseModel {
    NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(0.3).unwrap(), &["h"], None)
        .unwrap()
}

#[test]
fn an_identity_map_equals_apply_and_a_permutation_moves_qubits() {
    let mut c = Circuit::new(3, 3);
    c.x(0).unwrap().h(1).unwrap().cx(1, 2).unwrap();
    c.measure(0, 0)
        .unwrap()
        .measure(1, 1)
        .unwrap()
        .measure(2, 2)
        .unwrap();
    for method in ALL {
        let mut a = session(method, 3, 9, None);
        let mut b = session(method, 3, 9, None);
        for _ in 0..10 {
            assert_eq!(a.apply_on(&c, &[0, 1, 2]).unwrap(), b.apply(&c).unwrap());
        }
        let mut s = session(method, 3, 1, None);
        s.reset(0).unwrap();
        let mut x = Circuit::new(3, 0);
        x.x(0).unwrap();
        s.apply_on(&x, &[2, 0, 1]).unwrap();
        assert_eq!(s.probability(2).unwrap(), 1.0, "{method:?}");
        assert_eq!(s.probability(0).unwrap(), 0.0, "{method:?}");
    }
}

#[test]
fn a_one_gate_fix_on_a_large_stabilizer_session() {
    let n = 5_000;
    let mut s = Session::with_stabilizer(n, 0, None).unwrap();
    let mut x = Circuit::new(1, 1);
    x.x(0).unwrap().measure(0, 0).unwrap();
    assert_eq!(s.apply_on(&x, &[n - 1]).unwrap(), vec![true]);
    assert_eq!(s.probability(n - 1).unwrap(), 1.0);
    assert_eq!(s.probability(n - 2).unwrap(), 0.0);
}
