//! Measurements behind the thresholds of `method="auto"` (#69, results in
//! `docs/benchmarks/auto-backend.md`).
//!
//!     cargo run --release -p qcore-sim --example auto_bench [cutover|chi|probe]
//!     cargo run --release -p qcore-sim --example auto_bench shots [SHOTS]
//!     cargo run --release -p qcore-sim --example auto_bench waste [SHOTS] [N,N,...] [REPS] [WORD,...]
//!     cargo run --release -p qcore-sim --example auto_bench keep [SHOTS] [N,N,...] [REPS]
//!
//! Each cell is the median of 3 runs after one warm-up, as in `mps_bench`. The state
//! vector uses its default options (all cores); the MPS backend is sequential.

use qcore_ir::{Circuit, Op};
use qcore_sim::{
    auto, Backend, KrausChannel, MpsBackend, MpsOptions, MpsState, NoiseModel, PauliChannel,
    RandomSource, SeededRng, SimError, StateVector, StateVectorBackend,
};
use std::f64::consts::PI;
use std::time::Instant;

fn ghz(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    c.h(0).unwrap();
    for q in 0..n - 1 {
        c.cx(q, q + 1).unwrap();
    }
    c
}

fn brickwork(n: usize, depth: usize) -> Circuit {
    let mut rng = SeededRng::new(7 + n as u64);
    let mut c = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            c.ry(rng.next_f64() * PI, q).unwrap();
            c.rz(rng.next_f64() * PI, q).unwrap();
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.cz(q, q + 1).unwrap();
        }
    }
    c
}

fn ising(n: usize, steps: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..steps {
        for q in 0..n - 1 {
            c.rzz(0.2, q, q + 1).unwrap();
        }
        for q in 0..n {
            c.rx(0.2, q).unwrap();
        }
    }
    c
}

fn qaoa_ring(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.h(q).unwrap();
    }
    for q in 0..n {
        c.rzz(0.7, q, (q + 1) % n).unwrap();
    }
    for q in 0..n {
        c.rx(0.6, q).unwrap();
    }
    c
}

fn qft(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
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
    c
}

/// log2 of the structural bound on the largest bond: per cut, the sum of log2 of the
/// operator Schmidt ranks of the two-qubit gates crossing it (1 for diagonal gates
/// and `cx`, 2 for `swap`), capped by `min(k, n − k)`. Bench-local; the runtime has
/// its own.
fn log2_bound(c: &Circuit) -> u32 {
    let n = c.num_qubits();
    let mut cross = vec![0u32; n.saturating_sub(1)];
    for op in c.ops() {
        let qs = op.qubits();
        let bits = match op {
            Op::Cx { .. } | Op::Cz { .. } | Op::Mcp { .. } => 1,
            Op::Swap { .. } => 2,
            _ => continue,
        };
        let (lo, hi) = match (qs.iter().min(), qs.iter().max()) {
            (Some(&lo), Some(&hi)) => (lo, hi),
            _ => continue,
        };
        for x in &mut cross[lo..hi] {
            *x += bits;
        }
    }
    cross
        .iter()
        .enumerate()
        .map(|(k, &x)| x.min((k + 1).min(n - k - 1) as u32))
        .max()
        .unwrap_or(0)
}

fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut t: Vec<f64> = (0..3)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[1]
}

fn sv_ms(c: &Circuit) -> f64 {
    median_ms(|| {
        StateVector::from_circuit(c).unwrap();
    })
}

fn mps_ms(c: &Circuit, options: MpsOptions) -> (f64, usize) {
    let mut chi = 0;
    let t = median_ms(|| {
        let mut st = MpsState::zero_with(c.num_qubits(), options).unwrap();
        st.run_circuit(c, &mut SeededRng::new(0)).unwrap();
        chi = st.report().max_bond;
    });
    (t, chi)
}

fn cutover() {
    println!("| circuit | n | SV (ms) | MPS (ms) | MPS / SV | max χ | bound χ |");
    println!("|---|---|---|---|---|---|---|");
    type Build = Box<dyn Fn(usize) -> Circuit>;
    let families: Vec<(&str, Build)> = vec![
        ("ghz", Box::new(ghz)),
        ("brickwork-d8", Box::new(|n| brickwork(n, 8))),
        ("ising-10", Box::new(|n| ising(n, 10))),
        ("qaoa-ring-p1", Box::new(qaoa_ring)),
        ("qft", Box::new(qft)),
    ];
    for (name, build) in families {
        for n in (6..=22).step_by(2) {
            let c = build(n);
            if name == "qft" && n > 16 {
                break;
            }
            let sv = sv_ms(&c);
            let (mps, chi) = mps_ms(&c, MpsOptions::default());
            println!(
                "| {name} | {n} | {sv:.3} | {mps:.3} | {:.3}× | {chi} | 2^{} |",
                mps / sv,
                log2_bound(&c)
            );
        }
    }
}

fn chi_sweep() {
    println!("| n | depth | SV (ms) | MPS (ms) | MPS / SV | max χ | bound χ |");
    println!("|---|---|---|---|---|---|---|");
    for n in [16, 20, 22, 24, 26] {
        for depth in (2..=20).step_by(2) {
            let c = brickwork(n, depth);
            let sv = sv_ms(&c);
            let (mps, chi) = mps_ms(&c, MpsOptions::default());
            println!(
                "| {n} | {depth} | {sv:.2} | {mps:.2} | {:.3}× | {chi} | 2^{} |",
                mps / sv,
                log2_bound(&c)
            );
            if mps > 20.0 * sv && chi >= 1 << (n / 2).min(8) {
                break;
            }
        }
    }
}

/// Cost of a capped trial run (`max_bond = cap`, `fail_on_truncation`) that fails,
/// against the full state-vector run.
fn probe() {
    println!("| circuit | n | cap | SV (ms) | trial (ms) | trial / SV | outcome |");
    println!("|---|---|---|---|---|---|---|");
    let mut cases: Vec<(&str, Circuit)> = Vec::new();
    for n in [18, 20, 22, 24, 26] {
        if n <= 24 {
            cases.push(("qft", qft(n)));
        }
        cases.push(("brickwork-d12", brickwork(n, 12)));
        cases.push(("brickwork-d16", brickwork(n, 16)));
        cases.push(("ising-10", ising(n, 10)));
    }
    for (name, c) in cases {
        let n = c.num_qubits();
        let sv = sv_ms(&c);
        // Candidate rule: chi_auto(n) = 2^(n/2 - 5), and half and twice that.
        let mid = 1usize << (n / 2 - 5);
        for cap in [mid / 2, mid, 2 * mid] {
            let options = MpsOptions {
                max_bond: Some(cap),
                fail_on_truncation: true,
                ..MpsOptions::default()
            };
            let mut outcome = String::new();
            let t = median_ms(|| {
                let mut st = MpsState::zero_with(n, options).unwrap();
                outcome = match st.run_circuit(&c, &mut SeededRng::new(0)) {
                    Ok(_) => format!("ran, max χ {}", st.report().max_bond),
                    Err(SimError::TruncationRequired { .. }) => "cap reached".into(),
                    Err(e) => format!("{e}"),
                };
            });
            println!(
                "| {name} | {n} | {cap} | {sv:.2} | {t:.2} | {:.3}× | {outcome} |",
                t / sv
            );
        }
    }
}

/// Per-shot χ of capped MPS trajectories under noise or mid-circuit measurement (#127),
/// on Ising circuits whose noiseless χ lies near the cap: the first shot whose
/// trajectory needs more than the cap, and the MPS time spent until then.
fn shots() {
    let args: Vec<String> = std::env::args().collect();
    let shots: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let depol = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 1e-3).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 1e-2).unwrap())
        .unwrap();
    let damping =
        NoiseModel::new().with_one_qubit_kraus(KrausChannel::amplitude_damping(0.01).unwrap());
    println!("| circuit | n | cap | noiseless χ | binds at shot | worst χ before | MPS until stop (ms) | per shot (ms) |");
    println!("|---|---|---|---|---|---|---|---|");
    for n in [21, 22] {
        let cap = 1usize << (n / 2 - 5);
        for steps in (16..=44).step_by(2) {
            let (_, chi) = mps_ms(&ising(n, steps), MpsOptions::default());
            if chi * 2 < cap || chi > 2 * cap {
                continue;
            }
            let cases: [(&str, Circuit, Option<&NoiseModel>); 3] = [
                ("depolarizing", measured(ising(n, steps)), Some(&depol)),
                ("damping", measured(ising(n, steps)), Some(&damping)),
                ("mid-measure", mid_measured(ising(n, steps), steps), None),
            ];
            for (kind, c, noise) in cases {
                let options = MpsOptions {
                    max_bond: Some(cap),
                    fail_on_truncation: true,
                    ..MpsOptions::default()
                };
                let mut mps = MpsBackend::default().with_options(options);
                if let Some(m) = noise {
                    mps = mps.with_noise(m.clone());
                }
                let mut rng = SeededRng::new(0);
                let mut bound = None;
                let mut worst = 0;
                let start = Instant::now();
                for k in 0..shots {
                    match mps.run_shots_with_report(&c, 1, &mut rng, &mut |_| {}) {
                        Ok(r) => worst = worst.max(r.max_bond),
                        Err(SimError::TruncationRequired { .. }) => {
                            bound = Some(k);
                            break;
                        }
                        Err(e) => panic!("{e}"),
                    }
                }
                let t = start.elapsed().as_secs_f64() * 1e3;
                let done = bound.map_or(shots, |k| k + 1);
                let at = bound.map_or("never".to_string(), |k| k.to_string());
                println!(
                    "| ising-{steps}+{kind} | {n} | {cap} | {chi} | {at} | {worst} | {t:.0} | {:.1} |",
                    t / done as f64
                );
            }
        }
    }
}

/// Before and after #127 on circuits that MPS runs once per shot: the old trial (stop
/// at the first bind, then the state vector) against `auto::run_capped_mps` (a bind
/// after the first shot raises the cap to twice its value), with the same seed.
fn waste() {
    let args: Vec<String> = std::env::args().collect();
    let shots: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let ns: Vec<usize> = match args.get(3) {
        Some(list) => list.split(',').map(|n| n.parse().unwrap()).collect(),
        None => vec![21, 22, 23, 24],
    };
    let reps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    // Only the rows whose name contains every comma-separated word of the filter.
    let filter: Vec<String> = args
        .get(5)
        .map(|f| f.split(',').map(str::to_owned).collect())
        .unwrap_or_default();
    let depol = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 1e-3).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 1e-2).unwrap())
        .unwrap();
    println!("| circuit | n | cap | noiseless χ | old: stop at shot | old: MPS lost (ms) | old total (ms) | new: method, max χ | new total (ms) | new / old | load |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    for n in ns {
        let cap = 1usize << (n / 2 - 5);
        let chi = |c: &Circuit| {
            let mut st = MpsState::zero_with(n, MpsOptions::default()).unwrap();
            st.run_circuit(c, &mut SeededRng::new(0)).unwrap();
            st.report().max_bond
        };
        // The deepest Ising circuit whose noiseless χ fits the cap, and the next one.
        let mut near = 10;
        while chi(&ising(n, near + 1)) <= cap {
            near += 1;
        }
        let layers = 2 * (2 * cap).trailing_zeros() as usize - 1;
        let cases: Vec<(String, Circuit, Option<&NoiseModel>)> = vec![
            (
                format!("ising-{near}+depolarizing"),
                measured(ising(n, near)),
                Some(&depol),
            ),
            (
                format!("ising-{}+depolarizing", near + 1),
                measured(ising(n, near + 1)),
                Some(&depol),
            ),
            (
                format!("switched-{layers}+depolarizing"),
                switched(n, layers),
                Some(&depol),
            ),
            (
                format!("ising-{near}+mid-measure"),
                mid_measured(ising(n, near), near),
                None,
            ),
            (
                format!("switched-{layers}+mid-measure"),
                switched(n, layers),
                None,
            ),
        ];
        for (name, c, noise) in cases {
            if !filter.iter().all(|word| name.contains(word.as_str())) {
                continue;
            }
            let unitary = {
                let mut u = Circuit::new(n, 0);
                for op in c.ops().iter().filter(|op| !op.is_non_unitary()) {
                    u.push(op.clone()).unwrap();
                }
                u
            };
            let noiseless = chi(&unitary);
            // Old rule: one capped run, the state vector from the seed on a bind.
            let mut old = MpsBackend::default().with_options(MpsOptions {
                max_bond: Some(cap),
                fail_on_truncation: true,
                ..MpsOptions::default()
            });
            if let Some(m) = noise {
                old = old.with_noise(m.clone());
            }
            // Interleaved repetitions: old, new, then one state-vector sample that both
            // sides add when they fall back.
            let load_start = load_average();
            let (mut olds, mut news, mut ratios, mut losts) = (vec![], vec![], vec![], vec![]);
            let (mut stop, mut new_method) = (String::new(), String::new());
            for _ in 0..reps {
                let mut done = 0;
                let start = Instant::now();
                let old_bound = matches!(
                    old.run_shots_with_report(&c, shots, &mut SeededRng::new(0), &mut |_| {
                        done += 1
                    }),
                    Err(SimError::TruncationRequired { .. })
                );
                let old_trial = start.elapsed().as_secs_f64() * 1e3;
                let start = Instant::now();
                let new = auto::run_capped_mps(
                    &c,
                    noise,
                    cap,
                    shots,
                    &mut SeededRng::new(0),
                    &mut |_| {},
                )
                .unwrap();
                let new_trial = start.elapsed().as_secs_f64() * 1e3;
                let sv = if old_bound || new.is_none() {
                    sv_time(&c, noise, shots)
                } else {
                    0.0
                };
                let old_total = old_trial + if old_bound { sv } else { 0.0 };
                let new_total = match new {
                    Some(r) => {
                        new_method = format!("mps, {}", r.max_bond);
                        new_trial
                    }
                    None => {
                        new_method = "statevector".to_string();
                        new_trial + sv
                    }
                };
                stop = if old_bound {
                    done.to_string()
                } else {
                    "—".to_string()
                };
                losts.push(if old_bound { old_trial } else { 0.0 });
                olds.push(old_total);
                news.push(new_total);
                ratios.push(new_total / old_total);
            }
            let load_end = load_average();
            let spread = |v: &mut Vec<f64>, digits: usize| {
                v.sort_by(f64::total_cmp);
                format!(
                    "{:.*} [{:.*}–{:.*}]",
                    digits,
                    v[v.len() / 2],
                    digits,
                    v[0],
                    digits,
                    v[v.len() - 1]
                )
            };
            println!(
                "| {name} | {n} | {cap} | {noiseless} | {stop} | {} | {} | {new_method} | {} | {}× | {load_start}–{load_end} |",
                spread(&mut losts, 0),
                spread(&mut olds, 0),
                spread(&mut news, 0),
                spread(&mut ratios, 2),
            );
        }
    }
}

/// Mid-circuit measurement without gate noise, cap binding after the first shot: the
/// state vector from the seed for all shots (the rule) against keeping the k MPS shots
/// and running the other shots on the state vector from the generator state at the
/// bind (the variant), plus the rule again as a same-code control. The capped MPS time
/// is spent on both sides and left out. Also checks whether the kept MPS shots equal
/// the state vector's first k shots (then the variant gives the rule's counts).
fn keep() {
    let args: Vec<String> = std::env::args().collect();
    let shots: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let ns: Vec<usize> = match args.get(3) {
        Some(list) => list.split(',').map(|n| n.parse().unwrap()).collect(),
        None => vec![21, 22, 23],
    };
    let reps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    println!("| circuit | n | cap | shots | binds at shot | MPS before bind (ms) | rule: SV all shots (ms) | variant: SV rest (ms) | control: SV all shots (ms) | variant / rule | control / rule | kept shots equal SV | load |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for n in ns {
        let cap = 1usize << (n / 2 - 5);
        let chi = |c: &Circuit| {
            let mut st = MpsState::zero_with(n, MpsOptions::default()).unwrap();
            st.run_circuit(c, &mut SeededRng::new(0)).unwrap();
            st.report().max_bond
        };
        let mut near = 10;
        while chi(&ising(n, near + 1)) <= cap {
            near += 1;
        }
        let layers = 2 * (2 * cap).trailing_zeros() as usize - 1;
        let mut cases: Vec<(String, Circuit)> = (0..4)
            .map(|d| {
                let steps = near + d;
                (
                    format!("ising-{steps}+mid-measure"),
                    mid_measured(ising(n, steps), steps),
                )
            })
            .collect();
        cases.push((
            format!("switched-{layers}+mid-measure"),
            switched(n, layers),
        ));
        let capped = MpsBackend::default().with_options(MpsOptions {
            max_bond: Some(cap),
            fail_on_truncation: true,
            ..MpsOptions::default()
        });
        let sv = StateVectorBackend::default();
        for (name, c) in cases {
            // The capped MPS run, one shot at a time, keeping the generator at the bind.
            let mut rng = SeededRng::new(0);
            let mut kept: Vec<Vec<bool>> = Vec::new();
            let start = Instant::now();
            let at_bind = loop {
                if kept.len() == shots {
                    break None;
                }
                let before = rng.clone();
                match capped.run_shot(&c, &mut rng) {
                    Ok(bits) => kept.push(bits),
                    Err(SimError::TruncationRequired { .. }) => break Some(before),
                    Err(e) => panic!("{e}"),
                }
            };
            let mps_ms = start.elapsed().as_secs_f64() * 1e3;
            let Some(at_bind) = at_bind else {
                println!("| {name} | {n} | {cap} | {shots} | never | {mps_ms:.0} | | | | | | | |");
                continue;
            };
            let k = kept.len();
            if k == 0 {
                println!("| {name} | {n} | {cap} | {shots} | 0 | {mps_ms:.0} | | | | | | | |");
                continue;
            }
            // Equality: the state vector's shots from the seed against kept + rest.
            let mut all = Vec::new();
            sv.run_shots(&c, shots, &mut SeededRng::new(0), &mut |b| {
                all.push(b.to_vec())
            })
            .unwrap();
            let mut hybrid = kept.clone();
            sv.run_shots(&c, shots - k, &mut at_bind.clone(), &mut |b| {
                hybrid.push(b.to_vec())
            })
            .unwrap();
            let equal = if all == hybrid { "yes" } else { "NO" };
            let load_start = load_average();
            let time = |count: usize, from: &SeededRng| {
                let start = Instant::now();
                sv.run_shots(&c, count, &mut from.clone(), &mut |_| {})
                    .unwrap();
                start.elapsed().as_secs_f64() * 1e3
            };
            let seed = SeededRng::new(0);
            let (mut rule, mut variant, mut control) = (vec![], vec![], vec![]);
            let (mut vr, mut cr) = (vec![], vec![]);
            for rep in 0..reps {
                // Alternate which side runs first.
                let (r, v) = if rep % 2 == 0 {
                    let r = time(shots, &seed);
                    (r, time(shots - k, &at_bind))
                } else {
                    let v = time(shots - k, &at_bind);
                    (time(shots, &seed), v)
                };
                let ctl = time(shots, &seed);
                vr.push(v / r);
                cr.push(ctl / r);
                rule.push(r);
                variant.push(v);
                control.push(ctl);
            }
            let load_end = load_average();
            let spread = |v: &mut Vec<f64>, digits: usize| {
                v.sort_by(f64::total_cmp);
                format!(
                    "{:.*} [{:.*}–{:.*}]",
                    digits,
                    v[v.len() / 2],
                    digits,
                    v[0],
                    digits,
                    v[v.len() - 1]
                )
            };
            println!(
                "| {name} | {n} | {cap} | {shots} | {k} | {mps_ms:.0} | {} | {} | {} | {} | {} | {equal} | {load_start}–{load_end} |",
                spread(&mut rule, 0),
                spread(&mut variant, 0),
                spread(&mut control, 0),
                spread(&mut vr, 2),
                spread(&mut cr, 2),
            );
        }
    }
}

/// The one-minute load average, from `/proc/loadavg` ("?" where it cannot be read).
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(str::to_owned))
        .unwrap_or_else(|| "?".into())
}

/// State-vector time for `shots` shots: noisy circuits rerun per shot, so 4 shots are
/// timed and scaled; mid-circuit measurement runs all shots in the outcome tree.
fn sv_time(c: &Circuit, noise: Option<&NoiseModel>, shots: usize) -> f64 {
    let (backend, timed) = match noise {
        Some(m) => (
            StateVectorBackend::default().with_noise(m.clone()),
            shots.min(4),
        ),
        None => (StateVectorBackend::default(), shots),
    };
    let start = Instant::now();
    backend
        .run_shots(c, timed, &mut SeededRng::new(0), &mut |_| {})
        .unwrap();
    start.elapsed().as_secs_f64() * 1e3 * shots as f64 / timed.max(1) as f64
}

/// Qubit 0 is measured in superposition; on outcome 1 a brickwork of `cz` (as `mcp`
/// controlled by qubit 0) with `ry` layers entangles the others, on outcome 0 they stay
/// a product state: the bond dimension of a shot depends on one measurement.
fn switched(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, n + 1);
    c.h(0).unwrap();
    c.measure(0, n).unwrap();
    for q in 1..n {
        c.h(q).unwrap();
    }
    for layer in 0..layers {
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

fn measured(mut c: Circuit) -> Circuit {
    let n = c.num_qubits();
    let mut m = Circuit::new(n, n);
    for op in c.ops() {
        m.push(op.clone()).unwrap();
    }
    m.measure_all().unwrap();
    c = m;
    c
}

/// `c` with every fourth qubit measured halfway through and everything measured at
/// the end.
fn mid_measured(c: Circuit, steps: usize) -> Circuit {
    let n = c.num_qubits();
    let ops = c.ops();
    let half = ops.len() / steps * (steps / 2);
    let mut m = Circuit::new(n, n + n.div_ceil(4));
    for op in &ops[..half] {
        m.push(op.clone()).unwrap();
    }
    for (k, q) in (0..n).step_by(4).enumerate() {
        m.measure(q, n + k).unwrap();
    }
    for op in &ops[half..] {
        m.push(op.clone()).unwrap();
    }
    for q in 0..n {
        m.measure(q, q).unwrap();
    }
    m
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("shots") => shots(),
        Some("waste") => waste(),
        Some("keep") => keep(),
        Some("cutover") => cutover(),
        Some("chi") => chi_sweep(),
        Some("probe") => probe(),
        _ => {
            cutover();
            chi_sweep();
            probe();
        }
    }
}
