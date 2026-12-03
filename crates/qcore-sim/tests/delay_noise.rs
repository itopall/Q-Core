//! `delay` ops and idle noise (#98): a delay without errors is the identity on every
//! backend, bitwise and draw for draw; errors attach to it by the name `delay`, and
//! thermal relaxation over its duration follows them (Aer's `RelaxationNoisePass`).

use qcore_ir::{Circuit, Op, TimeUnit};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, MpsBackend, NoiseError, NoiseModel, PauliChannel,
    SeededRng, SimError, SimOptions, StabilizerBackend, StateVector, StateVectorBackend,
};

fn shots(backend: &dyn Backend, c: &Circuit, n: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut out = Vec::with_capacity(n);
    let mut rng = SeededRng::new(seed);
    backend
        .run_shots(c, n, &mut rng, &mut |bits| out.push(bits.to_vec()))
        .unwrap();
    out
}

/// `c` with a delay before and after every op, on every qubit the op touches, in
/// several units (one of length zero).
fn with_delays(c: &Circuit) -> Circuit {
    let units = [TimeUnit::Ns, TimeUnit::Dt, TimeUnit::Us, TimeUnit::S];
    let mut out = Circuit::new(c.num_qubits(), c.num_clbits());
    for (i, op) in c.ops().iter().enumerate() {
        for q in op.qubits() {
            out.delay((i % 3) as f64 * 10.0, units[i % 4], q).unwrap();
        }
        out.push(op.clone()).unwrap();
        for q in op.qubits() {
            out.delay(7.0, units[(i + 1) % 4], q).unwrap();
        }
    }
    out
}

fn unitary(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.h(q).unwrap().ry(0.3 + q as f64, q).unwrap();
    }
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap().rz(0.7, q + 1).unwrap();
    }
    c.mcp(0.4, &[0, 1, 2])
        .unwrap()
        .t(0)
        .unwrap()
        .swap(0, n - 1)
        .unwrap();
    c
}

fn measured(c: &Circuit) -> Circuit {
    let mut m = Circuit::new(c.num_qubits(), c.num_qubits());
    for op in c.ops() {
        m.push(op.clone()).unwrap();
    }
    m.measure_all().unwrap();
    m
}

#[test]
fn noiseless_delays_change_nothing_bitwise() {
    let plain = unitary(5);
    let delayed = with_delays(&plain);
    let fused = SimOptions::default();
    let unfused = SimOptions {
        fuse: false,
        ..SimOptions::default()
    };
    for options in [fused, unfused] {
        let a = StateVector::from_circuit_with(&plain, options).unwrap();
        let b = StateVector::from_circuit_with(&delayed, options).unwrap();
        assert!(a
            .amplitudes()
            .iter()
            .zip(b.amplitudes())
            .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()));
        let p = DensityMatrix::from_circuit_with(&plain, None, options)
            .unwrap()
            .probabilities();
        let q = DensityMatrix::from_circuit_with(&delayed, None, options)
            .unwrap()
            .probabilities();
        assert!(p.iter().zip(&q).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    // Counts per seed, with mid-circuit measurement, reset and a delay after the last
    // measurement too.
    let mut mid = measured(&plain);
    mid.reset(2).unwrap().h(2).unwrap().measure(2, 2).unwrap();
    let mut mid_delayed = with_delays(&mid);
    mid_delayed.delay(5.0, TimeUnit::Us, 0).unwrap();
    // A model with gate errors but none on `delay`: delays still add nothing.
    let gate_noise = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.05).unwrap())
        .unwrap();
    let backends: [(&str, Box<dyn Backend>); 5] = [
        ("statevector", Box::new(StateVectorBackend::default())),
        (
            "noisy statevector",
            Box::new(StateVectorBackend::default().with_noise(gate_noise.clone())),
        ),
        ("mps", Box::new(MpsBackend::default())),
        (
            "noisy mps",
            Box::new(MpsBackend::default().with_noise(gate_noise.clone())),
        ),
        (
            "noisy density matrix",
            Box::new(DensityMatrixBackend::default().with_noise(gate_noise)),
        ),
    ];
    for (label, backend) in &backends {
        for (a, b) in [
            (measured(&plain), measured(&delayed)),
            (mid.clone(), mid_delayed.clone()),
        ] {
            assert_eq!(
                shots(backend.as_ref(), &a, 300, 11),
                shots(backend.as_ref(), &b, 300, 11),
                "{label}"
            );
        }
    }
    // The stabilizer, on a Clifford circuit.
    let mut clifford = Circuit::new(3, 3);
    clifford
        .h(0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .s(2)
        .unwrap()
        .h(2)
        .unwrap();
    clifford.measure_all().unwrap();
    let stabilizer = StabilizerBackend::default();
    assert_eq!(
        shots(&stabilizer, &clifford, 300, 5),
        shots(&stabilizer, &with_delays(&clifford), 300, 5)
    );
}

/// P(1) after X then a delay of `value` `unit`, on the density matrix.
fn excited_after_delay(model: &NoiseModel, value: f64, unit: TimeUnit) -> Result<f64, SimError> {
    let mut c = Circuit::new(1, 0);
    c.x(0).unwrap().delay(value, unit, 0).unwrap();
    Ok(
        DensityMatrix::from_circuit_with(&c, Some(model), SimOptions::default())?.probabilities()
            [1],
    )
}

#[test]
fn relaxation_follows_the_duration_analytically() {
    let (t1, t2) = (50e-6, 40e-6);
    let model = NoiseModel::new()
        .with_delay_relaxation(t1, t2, 0.0, None)
        .unwrap()
        .with_dt(0.5e-9)
        .unwrap();
    for (value, unit, seconds) in [
        (1.0, TimeUnit::Us, 1e-6),
        (2000.0, TimeUnit::Ns, 2e-6),
        (0.03, TimeUnit::Ms, 30e-6),
        (1e-4, TimeUnit::S, 1e-4),
        (8000.0, TimeUnit::Dt, 4e-6),
        (0.0, TimeUnit::Us, 0.0),
    ] {
        let p = excited_after_delay(&model, value, unit).unwrap();
        let expected = (-seconds / t1).exp();
        assert!(
            (p - expected).abs() < 1e-12,
            "{value} {unit:?}: {p} vs {expected}"
        );
    }
    // Coherences decay by e^{-t/T2}: after H and the delay ρ01 = e^{-t/T2}/2, and the
    // second H gives P(0) = 1/2 + Re ρ01 whatever the populations.
    let mut c = Circuit::new(1, 0);
    c.h(0)
        .unwrap()
        .delay(10.0, TimeUnit::Us, 0)
        .unwrap()
        .h(0)
        .unwrap();
    let p0 = DensityMatrix::from_circuit_with(&c, Some(&model), SimOptions::default())
        .unwrap()
        .probabilities()[0];
    let expected = 0.5 + 0.5 * (-10e-6 / t2).exp();
    assert!((p0 - expected).abs() < 1e-12, "{p0} vs {expected}");
    // Towards the equilibrium (1 − p1, p1).
    let warm = NoiseModel::new()
        .with_delay_relaxation(t1, t2, 0.2, None)
        .unwrap();
    let p = excited_after_delay(&warm, 1.0, TimeUnit::Us).unwrap();
    let decay = (-1e-6 / t1).exp();
    assert!((p - (0.2 + 0.8 * decay)).abs() < 1e-12);
}

#[test]
fn the_last_call_covering_a_qubit_wins_and_named_errors_act_first() {
    let model = NoiseModel::new()
        .with_delay_relaxation(1e-6, 1e-6, 0.0, None)
        .unwrap()
        .with_delay_relaxation(2e-6, 2e-6, 0.0, Some(&[1]))
        .unwrap();
    let mut c = Circuit::new(2, 0);
    c.x(0)
        .unwrap()
        .x(1)
        .unwrap()
        .delay(1.0, TimeUnit::Us, 0)
        .unwrap()
        .delay(1.0, TimeUnit::Us, 1)
        .unwrap();
    let p = DensityMatrix::from_circuit_with(&c, Some(&model), SimOptions::default())
        .unwrap()
        .probabilities();
    let (e1, e2) = ((-1.0f64).exp(), (-0.5f64).exp());
    assert!((p[3] - e1 * e2).abs() < 1e-12, "{p:?}");
    // X on `delay` first, then relaxation (Aer's order): from |0⟩ the X makes |1⟩, which
    // then decays; relaxation first would leave |1⟩ with certainty.
    let flipped = model
        .with_gate_error(PauliChannel::new(&[("X", 1.0)]).unwrap(), &["delay"], None)
        .unwrap();
    let mut d = Circuit::new(1, 0);
    d.delay(1.0, TimeUnit::Us, 0).unwrap();
    let p1 = DensityMatrix::from_circuit_with(&d, Some(&flipped), SimOptions::default())
        .unwrap()
        .probabilities()[1];
    assert!((p1 - e1).abs() < 1e-12, "{p1}");
}

#[test]
fn delay_errors_and_relaxation_are_checked() {
    let m = NoiseModel::new();
    assert!(matches!(
        m.clone().with_delay_relaxation(1e-6, 3e-6, 0.0, None),
        Err(NoiseError::InvalidRelaxationTimes { .. })
    ));
    assert!(matches!(
        m.clone().with_delay_relaxation(1e-6, 1e-6, 1.5, None),
        Err(NoiseError::InvalidProbability { .. })
    ));
    assert!(matches!(
        m.clone()
            .with_delay_relaxation(1e-6, 1e-6, 0.0, Some(&[0, 0])),
        Err(NoiseError::InvalidQubits { .. })
    ));
    for dt in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            m.clone().with_dt(dt),
            Err(NoiseError::InvalidDt { .. })
        ));
    }
    // `delay` takes one-qubit errors only.
    assert!(matches!(
        m.clone().with_gate_error(
            PauliChannel::depolarizing(2, 0.1).unwrap(),
            &["delay"],
            None
        ),
        Err(NoiseError::WrongChannelSize {
            expected: 1,
            found: 2
        })
    ));
    // A delay in dt with relaxation but no dt is an error on every backend.
    let relax = m.with_delay_relaxation(1e-6, 1e-6, 0.0, None).unwrap();
    assert_eq!(
        excited_after_delay(&relax, 10.0, TimeUnit::Dt),
        Err(SimError::MissingDt)
    );
    let mut c = Circuit::new(1, 1);
    c.x(0)
        .unwrap()
        .delay(10.0, TimeUnit::Dt, 0)
        .unwrap()
        .measure(0, 0)
        .unwrap();
    let backends: [Box<dyn Backend>; 3] = [
        Box::new(StateVectorBackend::default().with_noise(relax.clone())),
        Box::new(MpsBackend::default().with_noise(relax.clone())),
        Box::new(DensityMatrixBackend::default().with_noise(relax.clone())),
    ];
    for b in &backends {
        let mut rng = SeededRng::new(1);
        assert_eq!(
            b.run_shots(&c, 10, &mut rng, &mut |_| {}),
            Err(SimError::MissingDt),
            "{}",
            b.name()
        );
    }
    // Relaxation is a Kraus channel, which the stabilizer does not take.
    let mut rng = SeededRng::new(1);
    assert_eq!(
        StabilizerBackend::default()
            .with_noise(relax)
            .run_shots(&c, 1, &mut rng, &mut |_| {}),
        Err(SimError::UnsupportedNoise)
    );
}

#[test]
fn rules_without_names_and_slots_leave_delays_alone() {
    let x = PauliChannel::new(&[("X", 1.0)]).unwrap();
    let model = NoiseModel::new()
        .with_one_qubit_error(x.clone())
        .unwrap()
        .with_gate_error(x.clone(), &[], None)
        .unwrap();
    // Two X slots/rules per gate cancel; the delay takes neither.
    let mut c = Circuit::new(1, 1);
    c.delay(3.0, TimeUnit::Us, 0)
        .unwrap()
        .measure(0, 0)
        .unwrap();
    for b in [
        Box::new(StateVectorBackend::default().with_noise(model.clone())) as Box<dyn Backend>,
        Box::new(DensityMatrixBackend::default().with_noise(model)),
    ] {
        assert!(
            shots(b.as_ref(), &c, 20, 3).iter().all(|s| !s[0]),
            "{}",
            b.name()
        );
    }
    // An error named `delay` after the last measurement changes nothing recorded.
    let flip = NoiseModel::new()
        .with_gate_error(x, &["delay"], None)
        .unwrap();
    let mut after = Circuit::new(1, 1);
    after
        .measure(0, 0)
        .unwrap()
        .delay(1.0, TimeUnit::Us, 0)
        .unwrap();
    let mut before = Circuit::new(1, 1);
    before
        .delay(1.0, TimeUnit::Us, 0)
        .unwrap()
        .measure(0, 0)
        .unwrap();
    for b in [
        Box::new(StateVectorBackend::default().with_noise(flip.clone())) as Box<dyn Backend>,
        Box::new(MpsBackend::default().with_noise(flip.clone())),
        Box::new(DensityMatrixBackend::default().with_noise(flip.clone())),
        Box::new(StabilizerBackend::default().with_noise(flip.clone())),
    ] {
        assert!(
            shots(b.as_ref(), &after, 20, 3).iter().all(|s| !s[0]),
            "{}",
            b.name()
        );
        assert!(
            shots(b.as_ref(), &before, 20, 3).iter().all(|s| s[0]),
            "{}",
            b.name()
        );
    }
}

#[test]
fn noisy_delays_are_reproducible_per_seed_and_thread_count() {
    let model = NoiseModel::new()
        .with_gate_error(PauliChannel::new(&[("Z", 0.2)]).unwrap(), &["delay"], None)
        .unwrap()
        .with_delay_relaxation(3e-6, 2e-6, 0.05, None)
        .unwrap()
        .with_dt(1e-9)
        .unwrap();
    // Parallel kernels from one qubit on, so threads run on this small register.
    let c = measured(&with_delays(&unitary(8)));
    let serial = SimOptions {
        parallel_min_qubits: usize::MAX,
        ..SimOptions::default()
    };
    let parallel = SimOptions {
        parallel_min_qubits: 1,
        ..SimOptions::default()
    };
    let run = |options| {
        shots(
            &StateVectorBackend::default()
                .with_options(options)
                .with_noise(model.clone()),
            &c,
            100,
            42,
        )
    };
    let first = run(serial);
    assert_eq!(first, run(serial));
    assert_eq!(first, run(parallel));
    let small = measured(&with_delays(&unitary(5)));
    let dm = |options| {
        shots(
            &DensityMatrixBackend::default()
                .with_options(options)
                .with_noise(model.clone()),
            &small,
            200,
            7,
        )
    };
    assert_eq!(dm(serial), dm(parallel));
    let mps = MpsBackend::default().with_noise(model.clone());
    assert_eq!(shots(&mps, &small, 200, 7), shots(&mps, &small, 200, 7));
}

#[test]
fn delay_ops_report_their_name_to_rules_on_their_qubit() {
    // A local rule on qubit 1 replaces the all-qubit rule there.
    let model = NoiseModel::new()
        .with_gate_error(PauliChannel::new(&[("X", 1.0)]).unwrap(), &["delay"], None)
        .unwrap()
        .with_gate_error(
            PauliChannel::new(&[("Z", 1.0)]).unwrap(),
            &["delay"],
            Some(&[1]),
        )
        .unwrap();
    let mut c = Circuit::new(2, 2);
    c.delay(1.0, TimeUnit::Ns, 0)
        .unwrap()
        .delay(1.0, TimeUnit::Ns, 1)
        .unwrap();
    c.measure_all().unwrap();
    let b = StateVectorBackend::default().with_noise(model);
    assert!(shots(&b, &c, 10, 1).iter().all(|s| s[0] && !s[1]));
    assert!(matches!(c.ops()[0], Op::Delay { qubit: 0, .. }));
}
