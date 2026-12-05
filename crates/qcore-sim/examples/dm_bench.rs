//! Timings of the built DensityMatrix backend (M8), noiseless against noisy, on the
//! circuits of the M8 design prototype (`docs/benchmarks/density-matrix-model.md`).
//! Results in `docs/benchmarks/density-matrix-noise.md`.
//!
//!     cargo run --release -p qcore-sim --example dm_bench [n ...]
//!
//! `QCORE_DM_SIMD=0` turns the AVX2 build off, `QCORE_DM_FUSE=0` gate fusion (and
//! with it the folding of noisy gates); `RAYON_NUM_THREADS` sets the threads.
//! Each cell is the median of 3 runs after one warm-up, in milliseconds, from
//! |0⟩⟨0| (the allocation is included). Noise models:
//!
//! - `dep`: depolarizing p = 0.01 after every one- and two-qubit gate (a two-qubit
//!   Pauli channel, 64 of 256 superoperator entries nonzero);
//! - `t1t2`: thermal relaxation (T1 = 50, T2 = 70, t = 1) after every one-qubit
//!   gate, and the product of two of them after every two-qubit gate (a dense
//!   two-qubit Kraus channel built with `TwoQubitKrausChannel::product`).

use qcore_ir::{Angle, Circuit, Gate, Op};
use qcore_sim::{
    DensityMatrix, KrausChannel, NoiseModel, PauliChannel, RandomSource, SeededRng, SimOptions,
    TwoQubitKrausChannel,
};
use std::f64::consts::PI;
use std::time::Instant;

/// The prototype's `random_d20`: 20 layers of random pairs, each a two-qubit gate
/// (cx, cz, cp) or two random one-qubit gates.
fn random_d20(n: usize) -> Circuit {
    let mut rng = SeededRng::new(1000 + n as u64);
    let pick = |k: usize, rng: &mut SeededRng| (rng.next_f64() * k as f64) as usize;
    let mut c = Circuit::new(n, 0);
    for _ in 0..20 {
        let mut qs: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            qs.swap(i, pick(i + 1, &mut rng));
        }
        for pair in qs.chunks(2) {
            let theta = (rng.next_f64() - 0.5) * 4.0 * PI;
            if pair.len() == 2 && pick(2, &mut rng) == 0 {
                let (a, b) = (pair[0], pair[1]);
                match pick(3, &mut rng) {
                    0 => c.cx(a, b),
                    1 => c.cz(a, b),
                    _ => c.cp(theta, a, b),
                }
                .unwrap();
            } else {
                for &q in pair {
                    let g = match pick(8, &mut rng) {
                        0 => Gate::H,
                        1 => Gate::S,
                        2 => Gate::T,
                        3 => Gate::X,
                        4 => Gate::Rx(Angle::Value(theta)),
                        5 => Gate::Ry(Angle::Value(theta)),
                        6 => Gate::Rz(Angle::Value(theta)),
                        _ => Gate::Sdg,
                    };
                    c.push(Op::Gate { gate: g, target: q }).unwrap();
                }
            }
        }
    }
    c
}

/// The benchmark QFT of `examples/mps_bench.rs`.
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

fn models() -> Vec<(&'static str, Option<NoiseModel>)> {
    let dep = NoiseModel::new()
        .with_one_qubit_error(PauliChannel::depolarizing(1, 0.01).unwrap())
        .unwrap()
        .with_two_qubit_error(PauliChannel::depolarizing(2, 0.01).unwrap())
        .unwrap();
    let tr = KrausChannel::thermal_relaxation(50.0, 70.0, 1.0).unwrap();
    let t1t2 = NoiseModel::new()
        .with_one_qubit_kraus(tr.clone())
        .with_gate_error(TwoQubitKrausChannel::product(&tr, &tr), &[], None)
        .unwrap();
    vec![("none", None), ("dep", Some(dep)), ("t1t2", Some(t1t2))]
}

fn median_ms(c: &Circuit, noise: Option<&NoiseModel>, options: SimOptions) -> f64 {
    let run = || {
        let t = Instant::now();
        let dm = DensityMatrix::from_circuit_with(c, noise, options).unwrap();
        std::hint::black_box(&dm);
        t.elapsed().as_secs_f64() * 1e3
    };
    run();
    let mut times: Vec<f64> = (0..3).map(|_| run()).collect();
    times.sort_by(f64::total_cmp);
    times[1]
}

/// FNV-1a over the bits of ρ: equal hashes from two builds mean bitwise-equal states.
fn rho_hash(c: &Circuit, noise: Option<&NoiseModel>, options: SimOptions) -> u64 {
    let mut dm = DensityMatrix::from_circuit_with(c, noise, options).unwrap();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in dm.matrix() {
        for w in [x.re.to_bits(), x.im.to_bits()] {
            h ^= w;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // `dm_bench hash [n ...]`: the hash of ρ for every circuit, n and noise model.
    let hash = args.first().is_some_and(|a| a == "hash");
    if hash {
        args.remove(0);
    }
    let ns: Vec<usize> = args
        .iter()
        .map(|a| a.parse().expect("qubit counts"))
        .collect();
    let ns = if ns.is_empty() {
        vec![8, 9, 10, 11, 12]
    } else {
        ns
    };
    let options = SimOptions {
        simd: std::env::var("QCORE_DM_SIMD").map_or(true, |v| v != "0"),
        fuse: std::env::var("QCORE_DM_FUSE").map_or(true, |v| v != "0"),
        ..SimOptions::default()
    };
    let models = models();
    if hash {
        for (name, build) in [
            ("random-d20", random_d20 as fn(usize) -> Circuit),
            ("qft", qft),
        ] {
            for &n in &ns {
                for (model, noise) in &models {
                    let h = rho_hash(&build(n), noise.as_ref(), options);
                    println!("{name} n={n} {model} {h:016x}");
                }
            }
        }
        return;
    }
    println!("| circuit | n | gates (1q/2q) | none | dep | t1t2 | dep/none | t1t2/none |");
    println!("|---|---|---|---|---|---|---|---|");
    for (name, build) in [
        ("random-d20", random_d20 as fn(usize) -> Circuit),
        ("qft", qft),
    ] {
        for &n in &ns {
            let c = build(n);
            let two = c.ops().iter().filter(|op| op.qubits().len() == 2).count();
            let ms: Vec<f64> = models
                .iter()
                .map(|(_, m)| median_ms(&c, m.as_ref(), options))
                .collect();
            println!(
                "| {name} | {n} | {}/{two} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} |",
                c.ops().len() - two,
                ms[0],
                ms[1],
                ms[2],
                ms[1] / ms[0],
                ms[2] / ms[0]
            );
        }
    }
}
