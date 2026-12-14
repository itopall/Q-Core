//! Conditional blocks (M11, `docs/dynamic-circuits.md`) and loops and switches (M12,
//! `docs/control-flow.md`): analytic results on every backend, readout and gate errors around conditions, path equivalence (a conditioned
//! run is bitwise the straight-line circuit of its path), and independence from the
//! execution options.

use num_complex::Complex64;
use qcore_ir::{Angle, Case, Circuit, Condition, Gate, LoopRange, Op};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, MpsState, NoiseModel,
    PauliChannel, RandomSource, ReadoutError, SeededRng, SimError, SimOptions, StabilizerBackend,
    StateVector, StateVectorBackend, DEFAULT_MAX_WHILE_ITERATIONS,
};
use std::f64::consts::FRAC_PI_2;

fn gate(gate: Gate, target: usize) -> Op {
    Op::Gate { gate, target }
}

fn x(target: usize) -> Op {
    gate(Gate::X, target)
}

/// Every backend that runs any gate, plus the stabilizer backend when `clifford`.
fn backends(clifford: bool, noise: Option<&NoiseModel>) -> Vec<(&'static str, Box<dyn Backend>)> {
    let with = |b: StateVectorBackend| match noise {
        Some(m) => b.with_noise(m.clone()),
        None => b,
    };
    let mut out: Vec<(&'static str, Box<dyn Backend>)> = vec![
        ("statevector", Box::new(with(StateVectorBackend::default()))),
        (
            "statevector plain",
            Box::new(with(
                StateVectorBackend::default().with_options(SimOptions::PLAIN),
            )),
        ),
        (
            "mps",
            Box::new(match noise {
                Some(m) => MpsBackend::default().with_noise(m.clone()),
                None => MpsBackend::default(),
            }),
        ),
        (
            "density_matrix",
            Box::new(match noise {
                Some(m) => DensityMatrixBackend::default().with_noise(m.clone()),
                None => DensityMatrixBackend::default(),
            }),
        ),
    ];
    if clifford && !noise.is_some_and(NoiseModel::has_kraus) {
        out.push((
            "stabilizer",
            Box::new(match noise {
                Some(m) => StabilizerBackend::default().with_noise(m.clone()),
                None => StabilizerBackend::default(),
            }),
        ));
    }
    out
}

/// Every shot of `c` on every backend, through `run_shots` and through `run_shot`.
fn all_shots(
    c: &Circuit,
    clifford: bool,
    noise: Option<&NoiseModel>,
    shots: usize,
) -> Vec<(String, Vec<Vec<bool>>)> {
    let mut out = Vec::new();
    for (name, b) in backends(clifford, noise) {
        let mut batch = Vec::new();
        b.run_shots(c, shots, &mut SeededRng::new(11), &mut |bits| {
            batch.push(bits.to_vec())
        })
        .unwrap();
        out.push((format!("{name} run_shots"), batch));
        let mut rng = SeededRng::new(12);
        let single = (0..shots)
            .map(|_| b.run_shot(c, &mut rng).unwrap())
            .collect();
        out.push((format!("{name} run_shot"), single));
    }
    out
}

/// Teleports `ry(a) rz(b)|0⟩` from q0 to q2 with conditioned corrections; without
/// `measure_out` it stops there, with it the preparation is undone on q2 and q2 is
/// measured into clbit 2.
fn teleport(a: f64, b: f64, measure_out: bool) -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.ry(a, 0).unwrap().rz(b, 0).unwrap();
    c.h(1)
        .unwrap()
        .cx(1, 2)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .h(0)
        .unwrap();
    c.measure(0, 0).unwrap().measure(1, 1).unwrap();
    c.if_else(Condition::bit(1, true), vec![x(2)], vec![])
        .unwrap();
    c.if_else(Condition::bit(0, true), vec![gate(Gate::Z, 2)], vec![])
        .unwrap();
    if measure_out {
        c.rz(-b, 2)
            .unwrap()
            .ry(-a, 2)
            .unwrap()
            .measure(2, 2)
            .unwrap();
    }
    c
}

#[test]
fn teleportation_moves_the_state_on_every_shot() {
    // Fidelity per shot: after the corrections q2 holds the input state exactly.
    for (i, (a, b)) in [(1.1, 0.7), (2.3, -0.4), (0.2, 3.0)]
        .into_iter()
        .enumerate()
    {
        let c = teleport(a, b, false);
        let want = [
            Complex64::from_polar((a / 2.0).cos(), -b / 2.0),
            Complex64::from_polar((a / 2.0).sin(), b / 2.0),
        ];
        let mut rng = SeededRng::new(i as u64);
        for _ in 0..40 {
            let mut sv = StateVector::zero(3).unwrap();
            let bits = sv.run_circuit(&c, &mut rng).unwrap();
            let base = usize::from(bits[0]) | usize::from(bits[1]) << 1;
            let got = [sv.amplitudes()[base], sv.amplitudes()[base | 4]];
            let overlap = want[0].conj() * got[0] + want[1].conj() * got[1];
            assert!((overlap.norm() - 1.0).abs() < 1e-12, "{bits:?}: {got:?}");
            let mut mps = MpsState::zero(3);
            mps.run_circuit(&c, &mut rng).unwrap();
            let amps = mps.amplitudes().unwrap();
            let norm: f64 = amps.iter().map(Complex64::norm_sqr).sum();
            assert!((norm - 1.0).abs() < 1e-12);
        }
    }
    // Undoing the preparation on q2 gives 0 on every shot of every backend, including
    // Clifford inputs on the stabilizer backend.
    for (a, b, clifford) in [(1.1, 0.7, false), (FRAC_PI_2, FRAC_PI_2, true)] {
        for (name, shots) in all_shots(&teleport(a, b, true), clifford, None, 200) {
            assert!(shots.iter().all(|s| !s[2]), "{name}");
            // Both corrections are exercised.
            for bit in 0..2 {
                assert!(
                    shots.iter().any(|s| s[bit]) && shots.iter().any(|s| !s[bit]),
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn density_matrix_teleportation_is_exact_per_shot() {
    let (a, b) = (1.1, 0.7);
    let c = teleport(a, b, true);
    let mut rng = SeededRng::new(3);
    for _ in 0..20 {
        let mut dm = DensityMatrix::zero(3).unwrap();
        dm.run_circuit(&c, &mut rng).unwrap();
        // P(q2 = 1) after undoing the preparation.
        assert!(dm.probability(2) < 1e-12);
    }
}

#[test]
fn unwritten_clbits_read_zero_and_registers_compare_little_endian() {
    let mut c = Circuit::new(2, 3);
    // c2 c1 never written: c[1..=2] == 0 holds, == 2 does not.
    c.if_else(Condition::register(vec![1, 2], 0), vec![x(0)], vec![])
        .unwrap();
    c.if_else(Condition::register(vec![1, 2], 2), vec![x(1)], vec![])
        .unwrap();
    c.measure(0, 0).unwrap();
    // c0 = 1 now: the register (c0, c2) = 0b01 selects then, (c2, c0) = 0b01 does not.
    c.if_else(Condition::register(vec![0, 2], 1), vec![x(1)], vec![x(0)])
        .unwrap();
    c.if_else(Condition::register(vec![2, 0], 1), vec![x(0)], vec![])
        .unwrap();
    c.measure(1, 1).unwrap().measure(0, 2).unwrap();
    for (name, shots) in all_shots(&c, true, None, 20) {
        assert!(
            shots.iter().all(|s| s == &[true, true, true]),
            "{name}: {:?}",
            shots[0]
        );
    }
}

#[test]
fn a_body_that_measures_its_own_condition_runs_to_its_end() {
    let mut c = Circuit::new(3, 2);
    c.x(0).unwrap().measure(0, 0).unwrap();
    // The body overwrites c0 with 0 first; the block still runs `x q2` (a condition
    // per op would not).
    c.if_else(
        Condition::bit(0, true),
        vec![Op::Measure { qubit: 1, clbit: 0 }, x(2)],
        vec![],
    )
    .unwrap();
    c.measure(2, 1).unwrap();
    for (name, shots) in all_shots(&c, true, None, 20) {
        assert!(shots.iter().all(|s| s == &[false, true]), "{name}");
    }
}

#[test]
fn nested_blocks_follow_their_conditions() {
    let mut c = Circuit::new(3, 3);
    c.x(0).unwrap().measure(0, 0).unwrap();
    c.h(1).unwrap().measure(1, 1).unwrap();
    c.if_else(
        Condition::bit(0, true),
        vec![Op::IfElse {
            condition: Condition::bit(1, true),
            then_ops: vec![x(2)],
            else_ops: vec![],
        }],
        vec![x(2), x(2), x(2)],
    )
    .unwrap();
    c.measure(2, 2).unwrap();
    for (name, shots) in all_shots(&c, true, None, 200) {
        assert!(shots.iter().all(|s| s[0] && s[2] == s[1]), "{name}");
        assert!(
            shots.iter().any(|s| s[1]) && shots.iter().any(|s| !s[1]),
            "{name}"
        );
    }
}

#[test]
fn conditions_read_the_misread_bit() {
    // Qubit 0 is |0⟩ and always read as 1, so the block runs on every shot; qubit 1
    // has no readout error.
    let noise = NoiseModel::new().with_readout_error_on(0, ReadoutError::new(1.0, 0.0).unwrap());
    let mut c = Circuit::new(2, 2);
    c.measure(0, 0).unwrap();
    c.if_else(Condition::bit(0, true), vec![x(1)], vec![])
        .unwrap();
    c.measure(1, 1).unwrap();
    for (name, shots) in all_shots(&c, true, Some(&noise), 50) {
        assert!(shots.iter().all(|s| s == &[true, true]), "{name}");
    }
    // A partial readout error flips some shots only, and the condition follows the
    // bit as read: c1 always equals c0.
    let partial = NoiseModel::new().with_readout_error_on(0, ReadoutError::new(0.3, 0.0).unwrap());
    for (name, shots) in all_shots(&c, true, Some(&partial), 400) {
        assert!(shots.iter().all(|s| s[0] == s[1]), "{name}");
        assert!(
            shots.iter().any(|s| s[0]) && shots.iter().any(|s| !s[0]),
            "{name}"
        );
    }
}

#[test]
fn errors_on_a_body_that_does_not_run_do_not_apply() {
    // Every `h` is followed by a certain bit flip; the `h` sits in the body not taken.
    let flip = NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(1.0).unwrap(), &["h"], None)
        .unwrap();
    // The same with a Kraus channel, so the state vector runs its Kraus trajectory.
    let kraus = flip
        .clone()
        .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.0).unwrap());
    let mut c = Circuit::new(1, 2);
    c.if_else(Condition::bit(1, true), vec![gate(Gate::H, 0)], vec![])
        .unwrap();
    c.measure(0, 0).unwrap();
    for noise in [&flip, &kraus] {
        for (name, shots) in all_shots(&c, true, Some(noise), 50) {
            assert!(shots.iter().all(|s| !s[0]), "{name}");
        }
    }
    // When the body runs, its error does: h then X gives a uniform bit, never stuck.
    let mut taken = Circuit::new(1, 2);
    taken
        .if_else(Condition::bit(1, false), vec![gate(Gate::H, 0)], vec![])
        .unwrap();
    taken.measure(0, 0).unwrap();
    for noise in [&flip, &kraus] {
        for (name, shots) in all_shots(&taken, true, Some(noise), 200) {
            assert!(
                shots.iter().any(|s| s[0]) && shots.iter().any(|s| !s[0]),
                "{name}"
            );
        }
    }
}

#[test]
fn stabilizer_checks_both_bodies_before_running() {
    let mut c = Circuit::new(2, 1);
    c.h(0).unwrap().measure(0, 0).unwrap();
    c.if_else(Condition::bit(0, true), vec![], vec![gate(Gate::T, 1)])
        .unwrap();
    let err = StabilizerBackend::default()
        .run_shots(&c, 10, &mut SeededRng::new(0), &mut |_| {
            panic!("no shot runs")
        })
        .unwrap_err();
    assert_eq!(err, qcore_sim::SimError::NotClifford { index: 2 });
}

#[test]
fn unitary_only_entry_points_refuse_conditional_blocks() {
    let mut c = Circuit::new(1, 1);
    c.if_else(Condition::bit(0, false), vec![x(0)], vec![])
        .unwrap();
    assert!(StateVector::from_circuit(&c).is_err());
    assert!(DensityMatrix::from_circuit(&c).is_err());
}

// ------------------------------------------------------------------ equivalence

/// A random conditioned circuit whose measurements each write a fresh clbit, so the
/// final register gives every outcome and hence the path.
fn random_path_circuit(seed: u64, clifford: bool) -> Circuit {
    struct Gen {
        rng: SeededRng,
        n: usize,
        m: usize,
        next_clbit: usize,
        clifford: bool,
    }
    impl Gen {
        fn pick(&mut self, k: usize) -> usize {
            (self.rng.next_f64() * k as f64) as usize
        }
        fn ops(&mut self, len: usize, depth: usize) -> Vec<Op> {
            let mut out = Vec::new();
            for _ in 0..len {
                let q = self.pick(self.n);
                let other = (q + 1 + self.pick(self.n - 1)) % self.n;
                let angle = Angle::Value(0.1 + self.pick(60) as f64 * 0.1);
                let kinds = if depth < 3 { 11 } else { 10 };
                out.push(match self.pick(kinds) {
                    0 => gate(Gate::H, q),
                    1 => gate(Gate::S, q),
                    2 => Op::Cx {
                        control: q,
                        target: other,
                    },
                    3 => Op::Cz { a: q, b: other },
                    4 if !self.clifford => gate(Gate::Ry(angle), q),
                    5 if !self.clifford => Op::Mcp {
                        qubits: vec![q, other],
                        lambda: angle,
                    },
                    6 if self.next_clbit < self.m => {
                        self.next_clbit += 1;
                        Op::Measure {
                            qubit: q,
                            clbit: self.next_clbit - 1,
                        }
                    }
                    7 => Op::Reset { qubit: q },
                    8 => Op::Swap { a: q, b: other },
                    10 => {
                        let c0 = self.pick(self.m);
                        let c1 = (c0 + 1 + self.pick(self.m - 1)) % self.m;
                        let clbits = if self.pick(2) == 0 {
                            vec![c0]
                        } else {
                            vec![c0, c1]
                        };
                        let value = self.pick(1 << clbits.len()) as u64;
                        let (t, e) = (1 + self.pick(5), self.pick(4));
                        Op::IfElse {
                            condition: Condition::register(clbits, value),
                            then_ops: self.ops(t, depth + 1),
                            else_ops: self.ops(e, depth + 1),
                        }
                    }
                    _ => gate(Gate::X, q),
                });
            }
            out
        }
    }
    let mut rng = SeededRng::new(seed);
    let n = 5 + (rng.next_f64() * 3.0) as usize;
    let mut g = Gen {
        rng,
        n,
        m: 14,
        next_clbit: 0,
        clifford,
    };
    let len = 15 + g.pick(30);
    let ops = g.ops(len, 0);
    let mut c = Circuit::new(n, 14);
    for op in ops {
        c.push(op).unwrap();
    }
    c
}

/// The straight-line circuit of the path a run took, from its final register (every
/// clbit written at most once; unwritten clbits read 0).
fn path(c: &Circuit, bits: &[bool]) -> Circuit {
    fn walk(ops: &[Op], bits: &[bool], reg: &mut Vec<bool>, out: &mut Circuit) {
        for op in ops {
            match op {
                Op::IfElse {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    let body = if condition.eval(&qcore_ir::Env::register_only(reg)).unwrap() {
                        then_ops
                    } else {
                        else_ops
                    };
                    walk(body, bits, reg, out);
                }
                Op::Measure { clbit, .. } => {
                    reg[*clbit] = bits[*clbit];
                    out.push(op.clone()).unwrap();
                }
                _ => {
                    out.push(op.clone()).unwrap();
                }
            }
        }
    }
    let mut out = Circuit::new(c.num_qubits(), c.num_clbits());
    walk(c.ops(), bits, &mut vec![false; c.num_clbits()], &mut out);
    out
}

const FORCED_PARALLEL: SimOptions = SimOptions {
    fuse: true,
    fuse_two_qubit: true,
    parallel_min_qubits: 0,
    simd: true,
    block_qubits: 0,
    remap_min_qubits: usize::MAX,
    max_while_iterations: qcore_sim::DEFAULT_MAX_WHILE_ITERATIONS,
};

/// Fused, with and without threads, blocking and remapping (results must agree bitwise).
const EQUIVALENT: [SimOptions; 4] = [
    SimOptions {
        parallel_min_qubits: usize::MAX,
        ..FORCED_PARALLEL
    },
    FORCED_PARALLEL,
    SimOptions {
        block_qubits: 3,
        remap_min_qubits: 0,
        ..FORCED_PARALLEL
    },
    SimOptions {
        block_qubits: 3,
        ..FORCED_PARALLEL
    },
];

#[test]
fn a_conditioned_run_is_its_path_run_as_a_plain_circuit() {
    let mut paths_seen = std::collections::HashSet::new();
    for seed in 0..120 {
        let c = random_path_circuit(seed, false);
        for options in EQUIVALENT
            .into_iter()
            .chain([SimOptions::PLAIN, SimOptions::default()])
        {
            let mut sv = StateVector::zero_with(c.num_qubits(), options).unwrap();
            let bits = sv.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
            let straight = path(&c, &bits);
            assert!(!straight.has_conditions());
            paths_seen.insert(format!("{seed}:{bits:?}"));
            let mut want = StateVector::zero_with(c.num_qubits(), options).unwrap();
            let want_bits = want
                .run_circuit(&straight, &mut SeededRng::new(seed))
                .unwrap();
            assert_eq!(bits, want_bits, "seed {seed}");
            assert_eq!(
                sv.amplitudes(),
                want.amplitudes(),
                "seed {seed}, {options:?}"
            );
        }
        let mut dm = DensityMatrix::zero(c.num_qubits()).unwrap();
        let bits = dm.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
        let mut want = DensityMatrix::zero(c.num_qubits()).unwrap();
        assert_eq!(
            want.run_circuit(&path(&c, &bits), &mut SeededRng::new(seed))
                .unwrap(),
            bits
        );
        assert_eq!(dm.matrix(), want.matrix(), "seed {seed}");
        let mut mps = MpsState::zero(c.num_qubits());
        let bits = mps.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
        let mut want = MpsState::zero(c.num_qubits());
        assert_eq!(
            want.run_circuit(&path(&c, &bits), &mut SeededRng::new(seed))
                .unwrap(),
            bits
        );
        assert_eq!(
            mps.amplitudes().unwrap(),
            want.amplitudes().unwrap(),
            "seed {seed}"
        );
    }
    assert!(paths_seen.len() > 100);
}

#[test]
fn stabilizer_conditioned_runs_follow_their_paths() {
    for seed in 0..120 {
        let c = random_path_circuit(seed, true);
        let b = StabilizerBackend::default();
        let bits = b.run_shot(&c, &mut SeededRng::new(seed)).unwrap();
        assert_eq!(
            b.run_shot(&path(&c, &bits), &mut SeededRng::new(seed))
                .unwrap(),
            bits
        );
    }
}

#[test]
fn conditioned_runs_do_not_depend_on_threads_blocking_or_remapping() {
    for seed in 0..120 {
        let c = random_path_circuit(seed, false);
        let runs: Vec<(Vec<bool>, Vec<Complex64>)> = EQUIVALENT
            .into_iter()
            .map(|options| {
                let mut sv = StateVector::zero_with(c.num_qubits(), options).unwrap();
                let bits = sv.run_circuit(&c, &mut SeededRng::new(seed)).unwrap();
                (bits, sv.amplitudes().to_vec())
            })
            .collect();
        for r in &runs[1..] {
            assert_eq!(r, &runs[0], "seed {seed}");
        }
        let shots = |options: SimOptions| {
            let mut out = Vec::new();
            StateVectorBackend::default()
                .with_options(options)
                .run_shots(&c, 64, &mut SeededRng::new(seed), &mut |b| {
                    out.push(b.to_vec())
                })
                .unwrap();
            out
        };
        let first = shots(EQUIVALENT[0]);
        for options in &EQUIVALENT[1..] {
            assert_eq!(shots(*options), first, "seed {seed}");
        }
    }
}

// ------------------------------------------------------------------ outcome_average

#[test]
fn outcome_average_without_measurements_is_the_final_state() {
    let noise = NoiseModel::new()
        .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap())
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
        .unwrap();
    for seed in 0..20 {
        // The unitary part of a random circuit (no measurement, reset or block).
        let mut c = Circuit::new(5, 0);
        let mut rng = SeededRng::new(seed);
        for _ in 0..30 {
            let q = (rng.next_f64() * 5.0) as usize;
            let other = (q + 1 + (rng.next_f64() * 4.0) as usize) % 5;
            match (rng.next_f64() * 3.0) as usize {
                0 => c.h(q),
                1 => c.ry(rng.next_f64() * 3.0, q),
                _ => c.cx(q, other),
            }
            .unwrap();
        }
        for noise in [None, Some(&noise)] {
            let mut avg = DensityMatrix::outcome_average(&c, noise, SimOptions::default()).unwrap();
            let mut want =
                DensityMatrix::from_circuit_with(&c, noise, SimOptions::default()).unwrap();
            assert_eq!(avg.paths, 1);
            assert_eq!(avg.registers, vec![(vec![], 1.0)]);
            assert_eq!(avg.rho.matrix(), want.matrix(), "seed {seed}");
        }
    }
}

#[test]
fn outcome_average_does_not_depend_on_threads_blocking_or_remapping() {
    let noise = NoiseModel::new()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
        .unwrap()
        .with_readout_error(ReadoutError::new(0.05, 0.1).unwrap());
    // Circuits with at most three measurements keep the paths (with readout flips) few.
    let measures = |c: &Circuit| {
        let mut n = 0;
        c.visit_ops(&mut |op| n += usize::from(matches!(op, Op::Measure { .. })));
        n
    };
    let small = (0..400)
        .map(|seed| (seed, random_path_circuit(seed, false)))
        .filter(|(_, c)| (2..=3).contains(&measures(c)) && c.has_conditions())
        .take(10);
    for (seed, c) in small {
        let mut runs: Vec<_> = EQUIVALENT
            .into_iter()
            .map(|options| DensityMatrix::outcome_average(&c, Some(&noise), options).unwrap())
            .collect();
        let want_rho = runs[0].rho.matrix().to_vec();
        let want_registers = runs[0].registers.clone();
        let total: f64 = want_registers.iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-12, "seed {seed}: total {total}");
        for run in &mut runs[1..] {
            assert_eq!(run.registers, want_registers, "seed {seed}");
            assert_eq!(run.rho.matrix(), &want_rho[..], "seed {seed}");
        }
        // The plain kernels round differently, within 1e-12.
        let mut plain =
            DensityMatrix::outcome_average(&c, Some(&noise), SimOptions::PLAIN).unwrap();
        let d = plain
            .rho
            .matrix()
            .iter()
            .zip(&want_rho)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(d < 1e-12, "seed {seed}: {d:e}");
    }
}

#[test]
fn outcome_average_is_exact_on_small_cases() {
    // |+⟩ measured with readout P(1|0) = 0.1, P(0|1) = 0.2, no condition: the
    // end-of-shot draws of the shot backends have the same distribution.
    let mut plus = Circuit::new(1, 1);
    plus.h(0).unwrap().measure(0, 0).unwrap();
    let readout = NoiseModel::new().with_readout_error(ReadoutError::new(0.1, 0.2).unwrap());
    let avg = DensityMatrix::outcome_average(&plus, Some(&readout), SimOptions::default()).unwrap();
    assert_eq!(avg.paths, 4);
    let p1 = avg.registers.iter().find(|(b, _)| b[0]).unwrap().1;
    assert!((p1 - (0.5 * 0.8 + 0.5 * 0.1)).abs() < 1e-15, "{p1}");
    // Deterministic outcomes take one path: x, measure, a block that undoes it.
    let mut fixed = Circuit::new(2, 2);
    fixed.x(0).unwrap().measure(0, 0).unwrap();
    fixed
        .if_else(Condition::bit(0, true), vec![x(0), x(1)], vec![])
        .unwrap();
    fixed.measure(0, 1).unwrap();
    let mut avg = DensityMatrix::outcome_average(&fixed, None, SimOptions::default()).unwrap();
    assert_eq!(avg.paths, 1);
    assert_eq!(avg.registers, vec![(vec![true, false], 1.0)]);
    assert!((avg.rho.probabilities()[0b10] - 1.0).abs() < 1e-15);
    // Teleportation: the averaged state of q2 is the input state.
    let (a, b) = (1.1, 0.7);
    let mut avg =
        DensityMatrix::outcome_average(&teleport(a, b, true), None, SimOptions::default()).unwrap();
    assert_eq!(avg.paths, 4);
    assert!(avg.rho.probability(2) < 1e-14);
    for (_, p) in &avg.registers {
        assert!((p - 0.25).abs() < 1e-14);
    }
}

#[test]
fn outcome_average_stops_at_its_path_limit() {
    let mut c = Circuit::new(6, 6);
    for q in 0..6 {
        c.h(q).unwrap().measure(q, q).unwrap();
    }
    let err =
        DensityMatrix::outcome_average_with_limit(&c, None, SimOptions::default(), 63).unwrap_err();
    assert_eq!(err, qcore_sim::SimError::TooManyBranches { max: 63 });
    let avg =
        DensityMatrix::outcome_average_with_limit(&c, None, SimOptions::default(), 64).unwrap();
    assert_eq!((avg.paths, avg.registers.len()), (64, 64));
}

// ------------------------------------------------------------ loops and switches

/// The final bits of every shot of `c` agree on every backend; returns them.
fn deterministic(c: &Circuit, clifford: bool, noise: Option<&NoiseModel>) -> Vec<bool> {
    let runs = all_shots(c, clifford, noise, 8);
    let want = runs[0].1[0].clone();
    for (name, shots) in &runs {
        for bits in shots {
            assert_eq!(bits, &want, "{name}");
        }
    }
    want
}

fn measure_all(c: &mut Circuit) {
    for q in 0..c.num_qubits() {
        c.measure(q, q).unwrap();
    }
}

#[test]
fn repeat_until_success_while_ends_with_its_condition_false() {
    // while (c0 == 0) { h q0; measure q0 -> c0 }: every shot ends with c0 = 1.
    let mut c = Circuit::new(2, 2);
    c.while_loop(
        Condition::bit(0, false),
        vec![
            gate(Gate::H, 0),
            Op::Reset { qubit: 0 },
            gate(Gate::H, 0),
            Op::Measure { qubit: 0, clbit: 0 },
        ],
    )
    .unwrap();
    c.measure(1, 1).unwrap();
    assert_eq!(deterministic(&c, true, None), [true, false]);
}

#[test]
fn for_loops_run_their_range_length() {
    let cases = [
        (LoopRange::new(0, 0), false),
        (LoopRange::new(0, 1), true),
        (LoopRange::new(0, 2), false),
        (LoopRange::new(2, 7), true),
        (LoopRange::new(5, 2), false),
        (
            LoopRange {
                start: 3,
                stop: 0,
                step: -1,
            },
            true,
        ),
        (
            LoopRange {
                start: 0,
                stop: 6,
                step: 2,
            },
            true,
        ),
    ];
    for (range, odd) in cases {
        let mut c = Circuit::new(1, 1);
        c.for_loop(range, vec![x(0)]).unwrap();
        measure_all(&mut c);
        assert_eq!(deterministic(&c, true, None), [odd], "{range:?}");
    }
}

#[test]
fn switch_runs_the_first_matching_case_or_default() {
    for (prepared, want) in [(0, 2), (1, 3), (2, 3), (3, 4)] {
        let mut c = Circuit::new(5, 5);
        for q in 0..2 {
            if prepared >> q & 1 == 1 {
                c.x(q).unwrap();
            }
            c.measure(q, q).unwrap();
        }
        c.switch(
            vec![0, 1],
            vec![
                Case::new(vec![0], vec![x(2)]),
                Case::new(vec![1, 2], vec![x(3)]),
            ],
            vec![x(4)],
        )
        .unwrap();
        for q in 2..5 {
            c.measure(q, q).unwrap();
        }
        let bits = deterministic(&c, true, None);
        for (q, &bit) in bits.iter().enumerate().skip(2) {
            assert_eq!(bit, q == want, "value {prepared}, qubit {q}");
        }
    }
}

#[test]
fn break_and_continue_leave_the_innermost_loop_through_nested_blocks() {
    // for 0..3 { x q0; if (!c0) { continue }; x q1 }: q1 never flips.
    let mut c = Circuit::new(3, 3);
    c.for_loop(
        LoopRange::new(0, 3),
        vec![
            x(0),
            Op::IfElse {
                condition: Condition::bit(0, false),
                then_ops: vec![Op::Continue],
                else_ops: vec![],
            },
            x(1),
        ],
    )
    .unwrap();
    // for 0..4 { x q2; switch (c1) { case 0 { break } } }: one iteration.
    c.for_loop(
        LoopRange::new(0, 4),
        vec![
            x(2),
            Op::Switch {
                value: qcore_ir::Value::Register(vec![1]),
                cases: vec![Case::new(vec![0], vec![Op::Break])],
                default: vec![],
            },
        ],
    )
    .unwrap();
    measure_all(&mut c);
    assert_eq!(deterministic(&c, true, None), [true, false, true]);

    // for 0..3 { for 0..5 { x q1; break }; x q0 }: break leaves the inner loop only.
    let mut c = Circuit::new(2, 2);
    c.for_loop(
        LoopRange::new(0, 3),
        vec![
            Op::For {
                range: LoopRange::new(0, 5),
                body: vec![x(1), Op::Break],
            },
            x(0),
        ],
    )
    .unwrap();
    measure_all(&mut c);
    assert_eq!(deterministic(&c, true, None), [true, true]);

    // while (!c0) { x q0; break }: break ends a while whose condition still holds.
    let mut c = Circuit::new(1, 1);
    c.while_loop(Condition::bit(0, false), vec![x(0), Op::Break])
        .unwrap();
    measure_all(&mut c);
    assert_eq!(deterministic(&c, true, None), [true]);
}

/// Control flow that reads the register right after a body closes — the enclosing
/// `while` check, the block, switch or store after a block, the first op of a `for`
/// body's next iteration, the op after a `break`, the check after a `continue` — reads
/// the measurements before it. A Kraus model that never fires (amplitude damping on
/// `h`, which these circuits do not use) runs them through the state vector's
/// trajectory path, which holds measurements back until the register is read.
#[test]
fn reads_right_after_a_body_closes_see_the_measurements_before_them() {
    use qcore_ir::{BinaryOp, ClassicalType, Expr, Target};
    let idle = NoiseModel::new()
        .with_gate_error(KrausChannel::amplitude_damping(0.05).unwrap(), &["h"], None)
        .unwrap();
    let measure = |qubit, clbit| Op::Measure { qubit, clbit };
    let if_c0_x_q1 = || Op::IfElse {
        condition: Condition::bit(0, true),
        then_ops: vec![x(1)],
        else_ops: vec![],
    };
    // `x q0; if (c1) {} else { measure q0 -> c0 }`: c0 is written inside a block.
    let measured_in_a_block = || {
        let mut c = Circuit::new(2, 2);
        c.x(0).unwrap();
        c.if_else(Condition::bit(1, true), vec![], vec![measure(0, 0)])
            .unwrap();
        c
    };
    let mut cases = Vec::new();

    // x q0; while (c0 == 0) { if (c1) {} else { n = n + 1; measure q0 -> c0 } }
    let mut c = Circuit::new(2, 2);
    let n = c.declare_var("n", ClassicalType::Uint(4), 0).unwrap();
    c.x(0).unwrap();
    c.while_loop(
        Condition::bit(0, false),
        vec![Op::IfElse {
            condition: Condition::bit(1, true),
            then_ops: vec![],
            else_ops: vec![
                Op::Store {
                    target: Target::Var(n),
                    value: Expr::binary(BinaryOp::Add, Expr::var(n), Expr::uint(1)),
                },
                measure(0, 0),
            ],
        }],
    )
    .unwrap();
    cases.push(("while check after a nested block", c, [true, false]));

    // ...; if (c0) { x q1 }; measure q1 -> c1
    let mut c = measured_in_a_block();
    c.push(if_c0_x_q1()).unwrap();
    c.measure(1, 1).unwrap();
    cases.push(("block after a block", c, [true, true]));

    // ...; switch (c0) { case 1 { x q1 } }; measure q1 -> c1
    let mut c = measured_in_a_block();
    c.switch(vec![0], vec![Case::new(vec![1], vec![x(1)])], vec![])
        .unwrap();
    c.measure(1, 1).unwrap();
    cases.push(("switch after a block", c, [true, true]));

    // ...; c1 = c0
    let mut c = measured_in_a_block();
    c.store(Target::Clbit(1), Expr::clbit(0)).unwrap();
    cases.push(("store after a block", c, [true, true]));

    // x q0; for 0..2 { if (c0) { x q1 }; measure q0 -> c0 }; measure q1 -> c1
    let mut c = Circuit::new(2, 2);
    c.x(0).unwrap();
    c.for_loop(LoopRange::new(0, 2), vec![if_c0_x_q1(), measure(0, 0)])
        .unwrap();
    c.measure(1, 1).unwrap();
    cases.push(("next for iteration", c, [true, true]));

    // x q0; while (c1 == 0) { measure q0 -> c0; break }; if (c0) { x q1 }; measure q1 -> c1
    let mut c = Circuit::new(2, 2);
    c.x(0).unwrap();
    c.while_loop(Condition::bit(1, false), vec![measure(0, 0), Op::Break])
        .unwrap();
    c.push(if_c0_x_q1()).unwrap();
    c.measure(1, 1).unwrap();
    cases.push(("block after a break", c, [true, true]));

    // x q0; while (c0 == 0) { measure q0 -> c0; continue }
    let mut c = Circuit::new(2, 2);
    c.x(0).unwrap();
    c.while_loop(Condition::bit(0, false), vec![measure(0, 0), Op::Continue])
        .unwrap();
    cases.push(("while check after a continue", c, [true, false]));

    for (name, c, want) in cases {
        assert_eq!(deterministic(&c, true, None), want, "{name}, noiseless");
        assert_eq!(
            deterministic(&c, true, Some(&idle)),
            want,
            "{name}, trajectory"
        );
    }
}

#[test]
fn a_while_that_never_ends_fails_at_its_limit() {
    let mut c = Circuit::new(1, 1);
    c.while_loop(Condition::bit(0, false), vec![Op::Barrier])
        .unwrap();
    c.measure(0, 0).unwrap();
    for (name, b) in backends(true, None) {
        let err = b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err();
        assert_eq!(
            err,
            SimError::LoopLimit {
                max: DEFAULT_MAX_WHILE_ITERATIONS
            },
            "{name}"
        );
    }
    let options = SimOptions {
        max_while_iterations: 10,
        ..SimOptions::default()
    };
    let b = StateVectorBackend::default().with_options(options);
    assert_eq!(
        b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
        SimError::LoopLimit { max: 10 }
    );
    let b = DensityMatrixBackend::default().with_options(options);
    assert_eq!(
        b.run_shot(&c, &mut SeededRng::new(1)).unwrap_err(),
        SimError::LoopLimit { max: 10 }
    );

    // The limit counts one entry: re-entering the loop starts from zero.
    let mut c = Circuit::new(2, 2);
    c.for_loop(
        LoopRange::new(0, 3),
        vec![
            Op::Reset { qubit: 0 },
            Op::Measure { qubit: 0, clbit: 0 },
            Op::While {
                condition: Condition::bit(0, false),
                body: vec![x(1), gate(Gate::X, 0), Op::Measure { qubit: 0, clbit: 0 }],
            },
        ],
    )
    .unwrap();
    let options = SimOptions {
        max_while_iterations: 1,
        ..SimOptions::default()
    };
    let b = StateVectorBackend::default().with_options(options);
    let bits = b.run_shot(&c, &mut SeededRng::new(1)).unwrap();
    assert_eq!(bits, [true, false]);
}

/// Gate errors on a loop are drawn while it runs, once per op each iteration runs, on
/// every backend (the state vector's Kraus trajectory included).
#[test]
fn gate_errors_inside_loops_apply_once_per_iteration() {
    // Every `x` is followed by a certain bit flip: the identity per iteration.
    let flip = NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(1.0).unwrap(), &["x"], None)
        .unwrap();
    let kraus = flip
        .clone()
        .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.0).unwrap());
    // for 0..3 { x q0 }; for 0..4 { x q1; if (c0) { break } } with c0 unset: q1 sees
    // four x's and four flips; a missing or extra draw would leave a 1.
    let mut c = Circuit::new(2, 2);
    c.for_loop(LoopRange::new(0, 3), vec![x(0)]).unwrap();
    c.for_loop(
        LoopRange::new(0, 4),
        vec![
            x(1),
            Op::IfElse {
                condition: Condition::bit(0, true),
                then_ops: vec![Op::Break],
                else_ops: vec![],
            },
        ],
    )
    .unwrap();
    measure_all(&mut c);
    for noise in [&flip, &kraus] {
        let clifford = !noise.has_kraus();
        assert_eq!(deterministic(&c, clifford, Some(noise)), [false, false]);
    }
    // An `h` without errors in a loop of 3 leaves a uniform bit: errors are not drawn
    // for ops the model does not name.
    let mut h = Circuit::new(1, 1);
    h.for_loop(LoopRange::new(0, 3), vec![gate(Gate::H, 0)])
        .unwrap();
    h.measure(0, 0).unwrap();
    for (name, shots) in all_shots(&h, true, Some(&flip), 200) {
        assert!(
            shots.iter().any(|s| s[0]) && shots.iter().any(|s| !s[0]),
            "{name}"
        );
    }
}

#[test]
fn loop_runs_do_not_depend_on_threads_blocking_or_remapping() {
    // A repeat-until-success on 7 qubits with entangling noise-free gates.
    let mut c = Circuit::new(7, 2);
    for q in 0..7 {
        c.h(q).unwrap();
    }
    c.while_loop(
        Condition::bit(0, false),
        vec![
            Op::Cx {
                control: 2,
                target: 3,
            },
            gate(Gate::Ry(Angle::from(0.7)), 4),
            Op::Measure { qubit: 5, clbit: 1 },
            Op::Switch {
                value: qcore_ir::Value::Register(vec![1]),
                cases: vec![Case::new(vec![1], vec![gate(Gate::T, 6)])],
                default: vec![gate(Gate::Rx(Angle::from(1.1)), 5)],
            },
            gate(Gate::H, 0),
            Op::Measure { qubit: 0, clbit: 0 },
        ],
    )
    .unwrap();
    c.for_loop(LoopRange::new(0, 2), vec![gate(Gate::H, 1)])
        .unwrap();
    let mut want = None;
    for options in EQUIVALENT {
        let b = StateVectorBackend::default().with_options(options);
        let mut bits = Vec::new();
        b.run_shots(&c, 40, &mut SeededRng::new(5), &mut |s| {
            bits.push(s.to_vec())
        })
        .unwrap();
        let mut rng = SeededRng::new(6);
        let mut sv = StateVector::zero_with(7, options).unwrap();
        let single = sv.run_circuit(&c, &mut rng).unwrap();
        match &want {
            None => want = Some((bits, single, sv.amplitudes().to_vec())),
            Some((b0, s0, a0)) => {
                assert_eq!(&bits, b0, "{options:?}");
                assert_eq!(&single, s0, "{options:?}");
                assert_eq!(sv.amplitudes(), &a0[..], "{options:?}");
            }
        }
    }
}

/// `while (!c0) { h q0; measure q0 -> c0 }` from |0⟩: round `k` ends the loop with
/// probability 2^-k. Paths stop where both branches fall to 2^-50 ≤ 1e-15, so 49 paths
/// are walked and 2^-49 is dropped, exactly.
#[test]
fn outcome_average_drops_negligible_while_paths() {
    let mut c = Circuit::new(1, 1);
    c.while_loop(
        Condition::bit(0, false),
        vec![
            Op::Reset { qubit: 0 },
            gate(Gate::H, 0),
            Op::Measure { qubit: 0, clbit: 0 },
        ],
    )
    .unwrap();
    for options in [SimOptions::default(), SimOptions::PLAIN] {
        let avg = DensityMatrix::outcome_average(&c, None, options).unwrap();
        assert_eq!(avg.paths, 49);
        assert_eq!(avg.dropped, 2f64.powi(-49));
        assert_eq!(avg.registers.len(), 1);
        assert_eq!(avg.registers[0].0, [true]);
        assert!((avg.registers[0].1 + avg.dropped - 1.0).abs() < 1e-15);
    }
    // The same rounds unrolled by a `for` (no `while`) drop nothing.
    let mut f = Circuit::new(1, 1);
    f.for_loop(
        LoopRange::new(0, 3),
        vec![Op::IfElse {
            condition: Condition::bit(0, false),
            then_ops: vec![gate(Gate::H, 0), Op::Measure { qubit: 0, clbit: 0 }],
            else_ops: vec![],
        }],
    )
    .unwrap();
    let avg = DensityMatrix::outcome_average(&f, None, SimOptions::default()).unwrap();
    assert_eq!(avg.dropped, 0.0);
    assert_eq!(avg.paths, 4);
}

/// A body built on its own with `Circuit::loop_body` holds jumps at its top level; in a
/// loop they act as usual, run on its own they fail the run instead of panicking.
#[test]
fn loop_body_circuits_hold_jumps_until_placed_in_a_loop() {
    let mut body = Circuit::loop_body(1, 1);
    body.x(0).unwrap();
    body.push(Op::Break).unwrap();
    assert!(body.is_loop_body());
    assert!(Circuit::new(1, 1).push(Op::Break).is_err());

    let mut c = Circuit::new(1, 1);
    c.for_loop(LoopRange::new(0, 4), body.ops().to_vec())
        .unwrap();
    c.measure(0, 0).unwrap();
    assert_eq!(deterministic(&c, true, None), [true]);

    for jump in [Op::Break, Op::Continue] {
        let mut alone = Circuit::loop_body(1, 1);
        alone.push(jump).unwrap();
        alone.measure(0, 0).unwrap();
        for (name, b) in backends(true, None) {
            assert_eq!(
                b.run_shot(&alone, &mut SeededRng::new(1)).unwrap_err(),
                SimError::JumpOutsideLoop,
                "{name}"
            );
            // The batched path too (terminal sampling must not take a jump for a gate).
            let err = b
                .run_shots(&alone, 10, &mut SeededRng::new(1), &mut |_| {})
                .unwrap_err();
            assert_eq!(err, SimError::JumpOutsideLoop, "{name} run_shots");
        }
        assert_eq!(
            DensityMatrix::outcome_average(&alone, None, SimOptions::default()).unwrap_err(),
            SimError::JumpOutsideLoop
        );
        // With gate errors drawn up front, and on the Kraus trajectory.
        let flip = NoiseModel::new()
            .with_gate_error(PauliChannel::bit_flip(0.5).unwrap(), &["x"], None)
            .unwrap();
        let kraus = flip
            .clone()
            .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap());
        for noise in [&flip, &kraus] {
            for (name, b) in backends(!noise.has_kraus(), Some(noise)) {
                assert_eq!(
                    b.run_shot(&alone, &mut SeededRng::new(1)).unwrap_err(),
                    SimError::JumpOutsideLoop,
                    "{name} with noise"
                );
            }
        }
    }
}
