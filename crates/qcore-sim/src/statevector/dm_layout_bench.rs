//! M8 design evidence: cost of the density-matrix layouts on 8–13 qubits
//! (`docs/benchmarks/density-matrix-model.md`). Not part of the library.
//!
//! ρ is stored as a 2n-qubit vector, row index in the low n bits and column index in
//! the high n bits, so `vec(ρ)[r + 2^n·c] = ρ[r][c]` and `UρU†` is `U` on the row
//! qubits and `U*` on the column qubits. The variants differ in how a gate (and a
//! gate error) becomes passes over that vector:
//!
//! - `rowcol`: the gate on the rows and its conjugate on the columns, as a 2n-qubit
//!   circuit through `run_ops`, so fusion, SIMD, blocking and remapping all apply.
//! - `super1`: a one-qubit gate as one 4×4 superoperator `U ⊗ U*` on `(q, q+n)`
//!   through the existing two-qubit kernel (consecutive one-qubit gates on a qubit
//!   multiplied first); a two-qubit gate as a row pass and a column pass.
//! - `super2`: as `super1`, but a two-qubit gate as one 16×16 superoperator on
//!   `(a, b, a+n, b+n)` (a scalar, unblocked prototype kernel).
//!
//! The noisy columns add a depolarizing error after every gate. `+chan` keeps the
//! unitary passes of `rowcol` and adds one superoperator pass per error (4×4 or
//! 16×16); `composed` folds gate and error into a single superoperator pass.
//!
//!     cargo test --release -p qcore-sim dm_layout -- --ignored --nocapture

use super::StateVector;
use crate::blocking::Kernel;
use crate::gates::{self, Mat2};
use crate::kernels::Mat4;
use crate::rng::{RandomSource, SeededRng};
use crate::statevector::SimOptions;
use num_complex::Complex64 as C;
use qcore_ir::{Angle, Circuit, Gate, Op};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::time::Instant;

type Mat16 = [[C; 16]; 16];
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

// ---------- circuits ----------

/// 20 layers; each pairs the qubits at random and gives every pair either a random
/// two-qubit gate (cx, cz, cp) or a random one-qubit gate on each side, like Qiskit's
/// `random_circuit(n, 20, max_operands=2)` used by `tools/bench_vs_aer.py`.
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

// ---------- conjugation and superoperators ----------

fn neg(a: Angle) -> Angle {
    match a {
        Angle::Value(v) => Angle::Value(-v),
        p => p.scaled(-1.0),
    }
}

/// The op on the column qubits: shifted by `n`, matrix complex-conjugated (exactly,
/// no global phase). The benchmark circuits contain no `Y`, whose conjugate is `−Y`.
fn conj_op(op: &Op, n: usize) -> Op {
    match *op {
        Op::Gate { gate, target } => {
            let g = match gate {
                Gate::S => Gate::Sdg,
                Gate::Sdg => Gate::S,
                Gate::T => Gate::Tdg,
                Gate::Tdg => Gate::T,
                Gate::Rx(a) => Gate::Rx(neg(a)),
                Gate::Rz(a) => Gate::Rz(neg(a)),
                Gate::Phase(a) => Gate::Phase(neg(a)),
                Gate::Y => panic!("no Y in the benchmark circuits"),
                g => g,
            };
            Op::Gate {
                gate: g,
                target: target + n,
            }
        }
        Op::Cx { control, target } => Op::Cx {
            control: control + n,
            target: target + n,
        },
        Op::Cz { a, b } => Op::Cz { a: a + n, b: b + n },
        Op::Swap { a, b } => Op::Swap { a: a + n, b: b + n },
        Op::Mcp { ref qubits, lambda } => Op::Mcp {
            qubits: qubits.iter().map(|q| q + n).collect(),
            lambda: neg(lambda),
        },
        ref other => other.clone(),
    }
}

fn mat2_mul(a: &Mat2, b: &Mat2) -> Mat2 {
    let mut r = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    r
}

/// `Σ K ⊗ K*` in the basis `k = r + 2·c` (row bit, column bit).
fn super4(kraus: &[Mat2]) -> Mat4 {
    let mut s = [[ZERO; 4]; 4];
    for k in kraus {
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] += k[i & 1][j & 1] * k[i >> 1][j >> 1].conj();
            }
        }
    }
    s
}

/// `Σ K ⊗ K*` in the basis `k = kr + 4·kc` on `(a, b, a+n, b+n)`.
fn super16(kraus: &[Mat4]) -> Mat16 {
    let mut s = [[ZERO; 16]; 16];
    for k in kraus {
        for i in 0..16 {
            for j in 0..16 {
                s[i][j] += k[i & 3][j & 3] * k[i >> 2][j >> 2].conj();
            }
        }
    }
    s
}

fn mul4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut r = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn mul16(a: &Mat16, b: &Mat16) -> Mat16 {
    let mut r = [[ZERO; 16]; 16];
    for i in 0..16 {
        for j in 0..16 {
            r[i][j] = (0..16).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

fn paulis() -> [Mat2; 4] {
    let i = C::new(0.0, 1.0);
    [
        [[ONE, ZERO], [ZERO, ONE]],
        [[ZERO, ONE], [ONE, ZERO]],
        [[ZERO, -i], [i, ZERO]],
        [[ONE, ZERO], [ZERO, -ONE]],
    ]
}

/// Qiskit's `depolarizing_error(p, 1)` as Kraus operators.
fn depol1(p: f64) -> Vec<Mat2> {
    paulis()
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let w = if k == 0 { 1.0 - 3.0 * p / 4.0 } else { p / 4.0 };
            m.map(|row| row.map(|x| x * w.sqrt()))
        })
        .collect()
}

/// Qiskit's `depolarizing_error(p, 2)`: P_b ⊗ P_a, basis `bit(a) + 2·bit(b)`.
fn depol2(p: f64) -> Vec<Mat4> {
    let ps = paulis();
    let mut out = Vec::new();
    for (ka, pa) in ps.iter().enumerate() {
        for (kb, pb) in ps.iter().enumerate() {
            let w = if ka == 0 && kb == 0 {
                1.0 - 15.0 * p / 16.0
            } else {
                p / 16.0
            };
            let mut m = [[ZERO; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    m[i][j] = pa[i & 1][j & 1] * pb[i >> 1][j >> 1] * w.sqrt();
                }
            }
            out.push(m);
        }
    }
    out
}

/// The 4×4 matrix of a two-qubit op in the basis `bit(a) + 2·bit(b)`, with its qubits.
fn op_matrix4(op: &Op) -> (usize, usize, Mat4) {
    let n = 2 + op.qubits().iter().copied().max().unwrap();
    let qs = op.qubits();
    let (a, b) = (qs[0], qs[1]);
    let m = crate::fusion::two_qubit_matrix(op, a, b)
        .unwrap_or_else(|| panic!("two-qubit op expected, got {op:?} on {n}"));
    (a, b, m)
}

// ---------- the prototype 16×16 kernel ----------

/// Applies `m` on qubits `qs` (basis `Σ bit(qs[j]) << j`), scalar, one pass.
fn apply_16(amps: &mut [C], qs: [usize; 4], m: &Mat16, parallel: bool) {
    let mut sorted = qs;
    sorted.sort_unstable();
    let [a, b, c, d] = sorted;
    // For basis index k (in `qs` order): which of the 4 slices (bits c, d) and which
    // offset inside it (bits a, b).
    let mut slice = [0usize; 16];
    let mut off = [0usize; 16];
    for k in 0..16 {
        for (j, &q) in qs.iter().enumerate() {
            if k >> j & 1 == 1 {
                if q == c {
                    slice[k] |= 1;
                } else if q == d {
                    slice[k] |= 2;
                } else {
                    off[k] |= 1 << q;
                }
            }
        }
    }
    let skip = (1usize << a) | (1usize << b);
    // Nonzero entries per row: a Pauli channel's superoperator has 64 of 256.
    let nz: Vec<Vec<(usize, C)>> = m
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, x)| x.norm_sqr() != 0.0)
                .map(|(l, &x)| (l, x))
                .collect()
        })
        .collect();
    let quad = |x0: &mut [C], x1: &mut [C], x2: &mut [C], x3: &mut [C]| {
        let xs = [x0, x1, x2, x3];
        for j in 0..xs[0].len() {
            if j & skip != 0 {
                continue;
            }
            let v: [C; 16] = std::array::from_fn(|k| xs[slice[k]][j + off[k]]);
            for k in 0..16 {
                let mut acc = ZERO;
                for &(l, x) in &nz[k] {
                    acc += x * v[l];
                }
                // SAFETY-free: each (slice, index) is written by exactly one k.
                let s = slice[k];
                let idx = j + off[k];
                match s {
                    0 => xs[0][idx] = acc,
                    1 => xs[1][idx] = acc,
                    2 => xs[2][idx] = acc,
                    _ => xs[3][idx] = acc,
                }
            }
        }
    };
    let (bc, bd) = (1usize << c, 1usize << d);
    let body = |chunk: &mut [C]| {
        let (lo, hi) = chunk.split_at_mut(bd);
        let pairs = lo.chunks_mut(2 * bc).zip(hi.chunks_mut(2 * bc));
        for (s0, s1) in pairs {
            let (x0, x1) = s0.split_at_mut(bc);
            let (x2, x3) = s1.split_at_mut(bc);
            quad(x0, x1, x2, x3);
        }
    };
    if parallel {
        amps.par_chunks_mut(2 * bd).for_each(|chunk| {
            let (lo, hi) = chunk.split_at_mut(bd);
            lo.par_chunks_mut(2 * bc)
                .zip(hi.par_chunks_mut(2 * bc))
                .with_min_len(64)
                .for_each(|(s0, s1)| {
                    let (x0, x1) = s0.split_at_mut(bc);
                    let (x2, x3) = s1.split_at_mut(bc);
                    quad(x0, x1, x2, x3);
                });
        });
    } else {
        amps.chunks_mut(2 * bd).for_each(body);
    }
}

// ---------- variants ----------

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    RowCol,
    Super1,
    Super2,
}

#[derive(Clone, Copy, PartialEq)]
enum Noise {
    None,
    /// Error as its own superoperator pass after the gate's unitary passes.
    Separate(f64),
    /// Gate and error folded into one superoperator pass.
    Composed(f64),
}

fn rowcol_circuit(c: &Circuit) -> Circuit {
    let n = c.num_qubits();
    let mut out = Circuit::new(2 * n, 0);
    for op in c.ops() {
        out.push(op.clone()).unwrap();
        out.push(conj_op(op, n)).unwrap();
    }
    out
}

/// Runs `c` on |0⟩⟨0| and returns ρ as a 2n-qubit vector.
fn run(c: &Circuit, v: Variant, noise: Noise) -> StateVector {
    let n = c.num_qubits();
    let mut sv = StateVector::zero_with(2 * n, SimOptions::default()).unwrap();
    if v == Variant::RowCol && noise == Noise::None {
        sv.run_ops(&rowcol_circuit(c), &mut SeededRng::new(0), &mut [])
            .unwrap();
        return sv;
    }
    let p = match noise {
        Noise::None => None,
        Noise::Separate(p) | Noise::Composed(p) => Some(p),
    };
    let (d1, d2) = match p {
        Some(p) => (Some(super4(&depol1(p))), Some(super16(&depol2(p)))),
        None => (None, None),
    };
    let composed = matches!(noise, Noise::Composed(_));
    // Pending one-qubit products per qubit (super1/super2 without noise only).
    let mut pending: Vec<Option<Mat2>> = vec![None; n];
    let flush = |sv: &mut StateVector, q: usize, m: Mat2| {
        let s = super4(&[m]);
        sv.emit(Kernel::Mat4 {
            q0: q,
            q1: q + n,
            m: s,
        });
    };
    for op in c.ops() {
        let qs = op.qubits();
        if let Op::Gate { gate, target } = *op {
            let u = gates::matrix(gate).unwrap();
            match (v, p) {
                (Variant::RowCol, Some(_)) => {
                    let s = super4(&[u]);
                    // Row pass and column pass, then the error pass.
                    let _ = s;
                    let rk = Kernel::from_op(op).unwrap().unwrap();
                    let ck = Kernel::from_op(&conj_op(op, n)).unwrap().unwrap();
                    sv.emit(rk);
                    sv.emit(ck);
                    sv.emit(Kernel::Mat4 {
                        q0: target,
                        q1: target + n,
                        m: d1.unwrap(),
                    });
                }
                (_, Some(_)) => {
                    let s = super4(&[u]);
                    let m = if composed {
                        mul4(&d1.unwrap(), &s)
                    } else {
                        s
                    };
                    sv.emit(Kernel::Mat4 {
                        q0: target,
                        q1: target + n,
                        m,
                    });
                    if !composed {
                        sv.emit(Kernel::Mat4 {
                            q0: target,
                            q1: target + n,
                            m: d1.unwrap(),
                        });
                    }
                }
                (_, None) => {
                    let prev = pending[target].take();
                    pending[target] = Some(match prev {
                        Some(pm) => mat2_mul(&u, &pm),
                        None => u,
                    });
                }
            }
            continue;
        }
        for &q in &qs {
            if let Some(m) = pending[q].take() {
                flush(&mut sv, q, m);
            }
        }
        let use16 = v == Variant::Super2 || composed;
        if use16 {
            let (a, b, u) = op_matrix4(op);
            let mut s = super16(&[u]);
            if composed {
                s = mul16(&d2.unwrap(), &s);
            }
            sv.flush_run();
            let e = sv.exec();
            apply_16(&mut sv.amps, [a, b, a + n, b + n], &s, e.parallel);
            if p.is_some() && !composed {
                apply_16(&mut sv.amps, [a, b, a + n, b + n], &d2.unwrap(), e.parallel);
            }
        } else {
            sv.emit(Kernel::from_op(op).unwrap().unwrap());
            sv.emit(Kernel::from_op(&conj_op(op, n)).unwrap().unwrap());
            if p.is_some() {
                let (a, b, _) = op_matrix4(op);
                sv.flush_run();
                let e = sv.exec();
                apply_16(&mut sv.amps, [a, b, a + n, b + n], &d2.unwrap(), e.parallel);
            }
        }
    }
    for (q, m) in pending.into_iter().enumerate() {
        if let Some(m) = m {
            flush(&mut sv, q, m);
        }
    }
    sv.flush_run();
    sv
}

fn rho_dist(a: &StateVector, b: &StateVector) -> f64 {
    a.amps
        .iter()
        .zip(&b.amps)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

/// Fastest of 5 runs after one warm-up: the machine is shared, and the minimum is
/// the least disturbed run.
fn min_ms(mut f: impl FnMut()) -> f64 {
    f();
    (0..5)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// The variants agree with each other and with |ψ⟩⟨ψ| (noiseless), and the noisy ones
/// agree and keep trace 1. Run before timing so the timings measure correct code.
#[test]
fn dm_layout_variants_agree() {
    for build in [random_d20 as fn(usize) -> Circuit, qft] {
        let n = 5;
        let c = build(n);
        let psi = StateVector::from_circuit(&c).unwrap();
        let dim = 1usize << n;
        let reference: Vec<C> = (0..dim * dim)
            .map(|i| psi.amps[i % dim] * psi.amps[i / dim].conj())
            .collect();
        for v in [Variant::RowCol, Variant::Super1, Variant::Super2] {
            let rho = run(&c, v, Noise::None);
            let err = rho
                .amps
                .iter()
                .zip(&reference)
                .map(|(x, y)| (x - y).norm())
                .fold(0.0, f64::max);
            assert!(err < 1e-12, "noiseless variant differs by {err}");
        }
        let a = run(&c, Variant::RowCol, Noise::Separate(0.01));
        for (v, nz) in [
            (Variant::Super1, Noise::Separate(0.01)),
            (Variant::Super1, Noise::Composed(0.01)),
        ] {
            let b = run(&c, v, nz);
            assert!(rho_dist(&a, &b) < 1e-12);
        }
        let tr: C = (0..dim).map(|i| a.amps[i + dim * i]).sum();
        assert!((tr - ONE).norm() < 1e-12, "trace {tr}");
        // Mixed: purity below 1.
        let purity: f64 = a.amps.iter().map(|x| x.norm_sqr()).sum();
        assert!(purity < 0.99, "purity {purity}");
    }
}

#[test]
#[ignore = "timing run for the M8 design record"]
fn dm_layout_timings() {
    let ns: Vec<usize> = std::env::var("DM_NS")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|_| (8..=13).collect());
    println!("| circuit | n | gates (1q/2q) | rowcol | super1 | super2 | noisy rowcol+chan | noisy composed |");
    println!("|---|---|---|---|---|---|---|---|");
    for (name, build) in [
        ("random-d20", random_d20 as fn(usize) -> Circuit),
        ("qft", qft),
    ] {
        for &n in &ns {
            let c = build(n);
            let two = c.ops().iter().filter(|o| o.qubits().len() == 2).count();
            let one = c.ops().len() - two;
            let t = |v, nz| min_ms(|| drop(run(&c, v, nz)));
            let r = t(Variant::RowCol, Noise::None);
            let s1 = t(Variant::Super1, Noise::None);
            let s2 = t(Variant::Super2, Noise::None);
            let ns_ = t(Variant::RowCol, Noise::Separate(0.01));
            let nc = t(Variant::Super1, Noise::Composed(0.01));
            println!(
                "| {name} | {n} | {one}/{two} | {r:.1} | {s1:.1} | {s2:.1} | {ns_:.1} | {nc:.1} |"
            );
        }
    }
}
