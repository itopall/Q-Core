//! Many-shot runs of circuits with mid-circuit measurement or reset through
//! `Backend::run_shots` (results in `docs/benchmarks/branch-sharing.md`). Each row
//! prints the time and a digest of every shot's bits, so runs of two builds can be
//! compared for speed and for identical bits per seed.
//!
//!     cargo run --release -p qcore-sim --example branch_bench
//!
//! Families:
//! - `teleport`: a random depth-20 layer on n qubits, then a teleportation-style
//!   step that measures two qubits mid-circuit and keeps using them (4 branches);
//! - `syndrome`: a distance-d repetition code (d data qubits, d − 1 ancillas)
//!   prepared in a GHZ state, `rounds` rounds of parity checks with measure and
//!   reset, then the data measured (syndromes are deterministic without noise);
//! - `meas-reset`: a random depth-20 layer on n qubits, then `rounds` rounds of a
//!   rotation, measure and reset on qubit 0 (random outcomes, up to 2^rounds
//!   branches).
//!
//! Each cell is the median of 3 runs on all cores (`SimOptions::default()`).

use qcore_ir::Circuit;
use qcore_sim::{
    Backend, DensityMatrixBackend, RandomSource, SeededRng, StabilizerBackend, StateVectorBackend,
};
use std::time::Instant;

fn random_layer(c: &mut Circuit, n: usize, depth: usize, seed: u64) {
    let mut rng = SeededRng::new(seed);
    for _ in 0..depth {
        for q in 0..n {
            c.ry(rng.next_f64() * 3.0, q).unwrap();
            c.rz(rng.next_f64() * 3.0, q).unwrap();
        }
        for q in 0..n - 1 {
            c.cx(q, q + 1).unwrap();
        }
    }
}

fn teleport(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n + 2);
    random_layer(&mut c, n, 20, n as u64);
    c.cx(0, 1).unwrap().h(0).unwrap();
    c.measure(0, n).unwrap().measure(1, n + 1).unwrap();
    c.cx(1, 2).unwrap().h(0).unwrap().cx(0, 2).unwrap();
    for q in 0..n {
        c.measure(q, q).unwrap();
    }
    c
}

fn syndrome(d: usize, rounds: usize) -> Circuit {
    let n = 2 * d - 1;
    let mut c = Circuit::new(n, rounds * (d - 1) + d);
    c.h(0).unwrap();
    for q in 0..d - 1 {
        c.cx(q, q + 1).unwrap();
    }
    let mut clbit = 0;
    for _ in 0..rounds {
        for a in 0..d - 1 {
            c.cx(a, d + a).unwrap().cx(a + 1, d + a).unwrap();
        }
        for a in 0..d - 1 {
            c.measure(d + a, clbit).unwrap().reset(d + a).unwrap();
            clbit += 1;
        }
    }
    for q in 0..d {
        c.measure(q, clbit + q).unwrap();
    }
    c
}

fn meas_reset(n: usize, rounds: usize) -> Circuit {
    let mut c = Circuit::new(n, rounds + n);
    random_layer(&mut c, n, 20, 7 + n as u64);
    for r in 0..rounds {
        c.ry(0.3 + 0.2 * r as f64, 0).unwrap().cx(0, 1).unwrap();
        c.measure(0, r).unwrap().reset(0).unwrap();
    }
    for q in 0..n {
        c.measure(q, rounds + q).unwrap();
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

/// `run_shots` time (ms) and an FNV-1a digest of every shot's bits in order.
fn measure(backend: &dyn Backend, c: &Circuit, shots: usize) -> (f64, u64) {
    let mut h = 0;
    let t = median(|| {
        h = 0xcbf2_9ce4_8422_2325u64;
        secs(|| {
            backend
                .run_shots(c, shots, &mut SeededRng::new(1), &mut |bits| {
                    for &b in bits.iter().chain([&true, &false]) {
                        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                    }
                })
                .unwrap();
        })
    });
    (t * 1e3, h)
}

fn row(backend: &dyn Backend, family: &str, size: &str, c: &Circuit, shots: usize) {
    let (ms, digest) = measure(backend, c, shots);
    println!(
        "| {} | {family} | {size} | {shots} | {ms:.1} | `{digest:016x}` |",
        backend.name()
    );
}

fn main() {
    println!("| backend | family | size | shots | run_shots (ms) | bits digest |");
    println!("|---|---|---|---:|---:|---|");
    let sv = StateVectorBackend::default();
    for (n, shots) in [(12, 1000), (16, 1000), (20, 100)] {
        row(&sv, "teleport", &format!("n={n}"), &teleport(n), shots);
    }
    for (n, rounds, shots) in [(12, 4, 1000), (16, 4, 1000), (16, 10, 1000), (20, 4, 100)] {
        let size = format!("n={n}, rounds={rounds}");
        row(&sv, "meas-reset", &size, &meas_reset(n, rounds), shots);
    }
    for (d, rounds, shots) in [(5, 5, 1000), (8, 5, 1000), (10, 3, 100)] {
        let size = format!("d={d} (n={}), rounds={rounds}", 2 * d - 1);
        row(&sv, "syndrome", &size, &syndrome(d, rounds), shots);
    }
    let stab = StabilizerBackend::default();
    for (d, rounds, shots) in [(25, 10, 1000), (100, 10, 1000), (500, 5, 100)] {
        let size = format!("d={d} (n={}), rounds={rounds}", 2 * d - 1);
        row(&stab, "syndrome", &size, &syndrome(d, rounds), shots);
    }
    let dm = DensityMatrixBackend::default();
    for (n, shots) in [(6, 1000), (9, 1000)] {
        row(&dm, "teleport", &format!("n={n}"), &teleport(n), shots);
    }
    for (n, rounds, shots) in [(6, 4, 1000), (9, 4, 1000)] {
        let size = format!("n={n}, rounds={rounds}");
        row(&dm, "meas-reset", &size, &meas_reset(n, rounds), shots);
    }
}
