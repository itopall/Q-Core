//! Wall-clock timings of the MPS backend against the state vector on the circuit
//! families of `tools/mps_model.py` (results in `docs/benchmarks/mps-backend.md`).
//!
//!     cargo run --release -p qcore-sim --example mps_bench
//!
//! Each cell is the median of 3 runs after one warm-up. The state vector uses its
//! default options (all cores); the MPS backend is sequential by design.

use qcore_ir::Circuit;
use qcore_sim::{MpsOptions, MpsState, RandomSource, SeededRng, StateVector};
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

fn brickwork(depth: usize) -> impl Fn(usize) -> Circuit {
    move |n| {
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
}

fn ising(steps: usize) -> impl Fn(usize) -> Circuit {
    move |n| {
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

/// The benchmark QFT: ry on every qubit, then H and controlled phases, then the
/// reversing swaps.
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

type Family = (
    &'static str,
    Box<dyn Fn(usize) -> Circuit>,
    Vec<usize>,
    MpsOptions,
);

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

fn bytes(x: f64) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut x = x;
    for u in units {
        if x < 1024.0 {
            return format!("{x:.0} {u}");
        }
        x /= 1024.0;
    }
    format!("2^{:.0} B", (x * 1024f64.powi(5)).log2())
}

fn main() {
    let loose = MpsOptions {
        truncation_threshold: 1e-10,
        ..MpsOptions::default()
    };
    let families: Vec<Family> = vec![
        (
            "ghz",
            Box::new(ghz),
            vec![24, 26, 1000],
            MpsOptions::default(),
        ),
        (
            "brickwork-d8",
            Box::new(brickwork(8)),
            vec![20, 24, 26, 64, 128],
            MpsOptions::default(),
        ),
        (
            "ising-10",
            Box::new(ising(10)),
            vec![20, 24, 26, 64, 128],
            MpsOptions::default(),
        ),
        (
            "qaoa-ring-p1",
            Box::new(qaoa_ring),
            vec![20, 24, 26, 64, 128],
            MpsOptions::default(),
        ),
        ("qft", Box::new(qft), vec![12, 16], MpsOptions::default()),
        ("qft (1e-10)", Box::new(qft), vec![16, 20, 24, 32], loose),
    ];
    println!("| circuit | n | state vector (ms) | MPS (ms) | MPS / SV | max χ | MPS memory | discarded weight |");
    println!("|---|---|---|---|---|---|---|---|");
    for (name, build, ns, options) in families {
        for n in ns {
            let c = build(n);
            let sv = (n <= 26).then(|| {
                median_ms(|| {
                    StateVector::from_circuit(&c).unwrap();
                })
            });
            let mut last = None;
            let mps = median_ms(|| {
                let mut st = MpsState::zero_with(n, options).unwrap();
                st.run_circuit(&c, &mut SeededRng::new(0)).unwrap();
                last = Some(st);
            });
            let st = last.expect("ran at least once");
            let r = st.report();
            let (sv_s, ratio) = match sv {
                Some(t) => (format!("{t:.1}"), format!("{:.3}×", mps / t)),
                None => (
                    format!("— ({})", bytes(16.0 * 2f64.powi(n as i32))),
                    "—".into(),
                ),
            };
            println!(
                "| {name} | {n} | {sv_s} | {mps:.2} | {ratio} | {} | {} | {:.1e} |",
                r.max_bond,
                bytes(st.memory_bytes() as f64),
                r.discarded_weight
            );
        }
    }
}
