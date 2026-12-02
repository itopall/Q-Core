//! Many-shot measure-all on the stabilizer backend: measuring a copy of the tableau for
//! every shot (the path before #72) against the measurement plan `run_shots` uses now
//! (results in `docs/benchmarks/stabilizer-measure-all.md`).
//!
//!     cargo run --release -p qcore-sim --example stabilizer_bench
//!
//! The circuit is 10·n random H, S and CX gates on n qubits, then `measure_all`. Both
//! paths are single-threaded. Each cell is the median of 3 runs.

use qcore_ir::Circuit;
use qcore_sim::{Backend, RandomSource, SeededRng, StabilizerBackend, StabilizerState};
use std::time::Instant;

fn random_clifford(n: usize) -> Circuit {
    let mut rng = SeededRng::new(n as u64);
    let mut pick = |k: usize| (rng.next_f64() * k as f64) as usize;
    let mut c = Circuit::new(n, n);
    for _ in 0..10 * n {
        let q = pick(n);
        match pick(3) {
            0 => c.h(q),
            1 => c.s(q),
            _ => c.cx(q, (q + 1 + pick(n - 1)) % n),
        }
        .unwrap();
    }
    c
}

fn median(mut f: impl FnMut() -> f64) -> f64 {
    let mut t: Vec<f64> = (0..3).map(|_| f()).collect();
    t.sort_by(f64::total_cmp);
    t[1]
}

fn secs(f: impl FnOnce()) -> f64 {
    let start = Instant::now();
    f();
    start.elapsed().as_secs_f64()
}

fn main() {
    let backend = StabilizerBackend::default();
    println!("| n | gates | old per shot | new: gates + plan (1 shot) | new per extra shot | 1000 shots old (est.) | 1000 shots new |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for n in [100, 1000, 5000] {
        let gates = random_clifford(n);
        let mut measured = gates.clone();
        measured.measure_all().unwrap();
        let mut prepared = StabilizerState::zero(n);
        let t_gates = median(|| {
            secs(|| {
                let mut s = StabilizerState::zero(n);
                s.run_circuit(&gates, &mut SeededRng::new(0)).unwrap();
                prepared = s;
            })
        });
        let old_shot = median(|| {
            secs(|| {
                let mut rng = SeededRng::new(1);
                let mut copy = prepared.clone();
                for q in 0..n {
                    std::hint::black_box(copy.measure(q, &mut rng));
                }
            })
        });
        let run = |shots: usize| {
            median(|| {
                secs(|| {
                    backend
                        .run_shots(&measured, shots, &mut SeededRng::new(1), &mut |b| {
                            std::hint::black_box(b);
                        })
                        .unwrap()
                })
            })
        };
        let one = run(1);
        let thousand = run(1000);
        let extra = (thousand - one) / 999.0;
        println!(
            "| {n} | {:.3} s | {:.3} ms | {:.3} s | {:.1} µs | {:.1} s | {:.3} s |",
            t_gates,
            old_shot * 1e3,
            one,
            extra * 1e6,
            t_gates + 1000.0 * old_shot,
            thousand
        );
    }
}
