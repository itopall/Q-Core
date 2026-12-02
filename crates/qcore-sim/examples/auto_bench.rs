//! Measurements behind the thresholds of `method="auto"` (#69, results in
//! `docs/benchmarks/auto-backend.md`).
//!
//!     cargo run --release -p qcore-sim --example auto_bench [cutover|chi|probe]
//!
//! Each cell is the median of 3 runs after one warm-up, as in `mps_bench`. The state
//! vector uses its default options (all cores); the MPS backend is sequential.

use qcore_ir::{Circuit, Op};
use qcore_sim::{MpsOptions, MpsState, RandomSource, SeededRng, SimError, StateVector};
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

fn main() {
    match std::env::args().nth(1).as_deref() {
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
