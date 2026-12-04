//! `run_memory_on` / `run_auto_memory`: the same shots as `run_on` / `run_auto`, kept
//! per shot in clbit order and in draw order.

use qcore_ir::Circuit;
use qcore_rt::{run_auto, run_auto_memory, run_memory_on, run_on, Counts, Memory, Method};
use qcore_sim::{
    Backend, DensityMatrixBackend, MpsBackend, NoiseModel, PauliChannel, RandomSource,
    ReadoutError, SeededRng, StabilizerBackend, StateVectorBackend,
};

fn noise() -> NoiseModel {
    NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(0.2).unwrap(), &["h", "x"], None)
        .unwrap()
        .with_gate_error(PauliChannel::depolarizing(2, 0.1).unwrap(), &["cx"], None)
        .unwrap()
        .with_readout_error(ReadoutError::new(0.1, 0.05).unwrap())
}

fn backends(noise: Option<&NoiseModel>) -> Vec<(&'static str, Box<dyn Backend>)> {
    let sv = StateVectorBackend::default();
    let stab = StabilizerBackend::default();
    let mps = MpsBackend::default();
    let dm = DensityMatrixBackend::default();
    match noise {
        None => vec![
            ("statevector", Box::new(sv)),
            ("stabilizer", Box::new(stab)),
            ("mps", Box::new(mps)),
            ("density_matrix", Box::new(dm)),
        ],
        Some(m) => vec![
            ("statevector", Box::new(sv.with_noise(m.clone()))),
            ("stabilizer", Box::new(stab.with_noise(m.clone()))),
            ("mps", Box::new(mps.with_noise(m.clone()))),
            ("density_matrix", Box::new(dm.with_noise(m.clone()))),
        ],
    }
}

/// Clifford, uneven clbit use (clbit 1 is written twice, clbit 3 never), terminal
/// measurements only.
fn terminal() -> Circuit {
    let mut c = Circuit::new(3, 4);
    c.h(0).unwrap().cx(0, 1).unwrap().x(2).unwrap();
    c.measure(0, 0)
        .unwrap()
        .measure(1, 1)
        .unwrap()
        .measure(2, 2)
        .unwrap();
    c
}

/// Mid-circuit measurement, reset and a later measurement into the same clbit.
fn mid_circuit() -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.h(0).unwrap().cx(0, 1).unwrap().measure(1, 0).unwrap();
    c.reset(1).unwrap().h(1).unwrap().cx(1, 2).unwrap();
    c.measure(0, 1)
        .unwrap()
        .measure(2, 2)
        .unwrap()
        .measure(1, 0)
        .unwrap();
    c
}

/// Rows as bitstrings with clbit 0 first, for readable failures.
fn rows(m: &Memory) -> Vec<String> {
    m.iter()
        .map(|r| r.iter().map(|&b| if b { '1' } else { '0' }).collect())
        .collect()
}

#[test]
fn memory_has_the_counts_of_run_on_every_backend() {
    for model in [None, Some(noise())] {
        for circuit in [terminal(), mid_circuit()] {
            for (name, backend) in backends(model.as_ref()) {
                for seed in [0, 7, 12345] {
                    let counts = run_on(backend.as_ref(), &circuit, 400, seed).unwrap();
                    let memory = run_memory_on(backend.as_ref(), &circuit, 400, seed).unwrap();
                    assert_eq!(memory.shots(), 400, "{name}");
                    assert_eq!(memory.num_clbits(), circuit.num_clbits(), "{name}");
                    assert_eq!(memory.as_slice().len(), 400 * circuit.num_clbits());
                    assert_eq!(memory.counts(), counts, "{name}, seed {seed}, {model:?}");
                    assert!(
                        counts.len() > 1,
                        "{name}: the check needs more than one outcome"
                    );
                }
            }
        }
    }
}

#[test]
fn rows_are_in_clbit_order() {
    // Clbit 2 is always 1 (x on qubit 2), clbit 3 never written; counts keys put the
    // highest clbit first, rows put clbit 0 first.
    for (name, backend) in backends(None) {
        let memory = run_memory_on(backend.as_ref(), &terminal(), 50, 3).unwrap();
        for row in memory.iter() {
            assert_eq!(row.len(), 4);
            assert!(row[2] && !row[3], "{name}: {row:?}");
            assert_eq!(row[0], row[1], "{name}: Bell pair");
        }
    }
}

/// With mid-circuit measurement every backend draws as if each shot ran alone on one
/// stream (decision 5), so `run_shot` called shot after shot is an independent reference
/// for the row order.
#[test]
fn rows_follow_the_draw_order_with_mid_circuit_measurement() {
    for model in [None, Some(noise())] {
        for (name, backend) in backends(model.as_ref()) {
            let memory = run_memory_on(backend.as_ref(), &mid_circuit(), 200, 99).unwrap();
            let mut rng = SeededRng::new(99);
            let expected: Vec<String> = (0..200)
                .map(|_| {
                    let r = backend.run_shot(&mid_circuit(), &mut rng).unwrap();
                    r.iter().map(|&b| if b { '1' } else { '0' }).collect()
                })
                .collect();
            assert_eq!(rows(&memory), expected, "{name}, {model:?}");
        }
    }
}

/// Terminal sampling on the state vector takes one draw per shot (scaled by the norm)
/// and maps it through the cumulative probabilities; on a uniform 3-qubit state the
/// outcome of shot `s` is `⌊8 r_s⌋` of the `s`-th draw.
#[test]
fn rows_follow_the_draw_order_with_terminal_sampling() {
    let mut c = Circuit::new(3, 3);
    c.h(0)
        .unwrap()
        .h(1)
        .unwrap()
        .h(2)
        .unwrap()
        .measure_all()
        .unwrap();
    let memory = run_memory_on(&StateVectorBackend::default(), &c, 300, 5).unwrap();
    let mut rng = SeededRng::new(5);
    for (s, row) in memory.iter().enumerate() {
        let index = (rng.next_f64() * 8.0) as usize;
        let expected: Vec<bool> = (0..3).map(|q| index >> q & 1 == 1).collect();
        assert_eq!(row, expected.as_slice(), "shot {s}");
    }
}

#[test]
fn shot_accessors_agree() {
    let memory = run_memory_on(&StateVectorBackend::default(), &mid_circuit(), 10, 1).unwrap();
    for (s, row) in memory.iter().enumerate() {
        assert_eq!(memory.shot(s), Some(row));
        assert_eq!(&memory.as_slice()[3 * s..3 * s + 3], row);
    }
    assert_eq!(memory.shot(10), None);
}

#[test]
fn zero_shots_and_zero_clbits() {
    let none = run_memory_on(&StateVectorBackend::default(), &terminal(), 0, 0).unwrap();
    assert_eq!((none.shots(), none.num_clbits()), (0, 4));
    assert_eq!(none.iter().count(), 0);
    assert_eq!(none.counts(), Counts::default());

    let mut c = Circuit::new(1, 0);
    c.h(0).unwrap();
    let empty = run_memory_on(&StateVectorBackend::default(), &c, 5, 0).unwrap();
    assert_eq!((empty.shots(), empty.num_clbits()), (5, 0));
    assert_eq!(empty.iter().filter(|r| r.is_empty()).count(), 5);
    assert_eq!(
        empty.counts(),
        run_on(&StateVectorBackend::default(), &c, 5, 0).unwrap()
    );
}

#[test]
fn auto_memory_picks_the_same_backend_and_shots_as_run_auto() {
    let mut rotated = mid_circuit();
    rotated.rx(0.3, 2).unwrap().measure(2, 2).unwrap();
    // Clifford → stabilizer; non-Clifford small → state vector; wide non-Clifford → MPS.
    let mut wide = Circuit::new(30, 2);
    wide.h(0).unwrap().rx(0.4, 29).unwrap().cx(0, 1).unwrap();
    wide.measure(1, 0).unwrap().measure(29, 1).unwrap();
    for (circuit, method) in [
        (terminal(), Method::Stabilizer),
        (rotated, Method::StateVector),
        (wide, Method::Mps),
    ] {
        for model in [None, Some(noise())] {
            let counts = run_auto(&circuit, 300, 11, model.as_ref()).unwrap();
            let memory = run_auto_memory(&circuit, 300, 11, model.as_ref()).unwrap();
            assert_eq!(counts.method, method);
            assert_eq!(memory.method, method);
            assert_eq!(memory.report, counts.report);
            assert_eq!(
                memory.memory.counts(),
                counts.counts,
                "{method:?}, {model:?}"
            );
        }
    }
}
