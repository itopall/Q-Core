//! Analytic tests for Trotter evolution, controlled circuits and phase estimation
//! (`docs/variational.md`, D4–D5, #185).

use num_complex::Complex64;
use qcore_algo::{
    append_controlled, append_trotter, controlled, phase_estimation, phase_estimation_powers,
    phase_from_bits, trotter, AlgoError, TrotterOrder,
};
use qcore_ir::{Angle, Circuit, Gate, Observable};
use qcore_sim::StateVector;
use std::f64::consts::PI;

const TOL: f64 = 1e-12;

/// Computes the full `2^n × 2^n` unitary matrix of `circuit` (column-major: `m[col][row]`),
/// by preparing each computational basis state `|col⟩` with `X` gates and running `circuit`.
fn circuit_unitary(circuit: &Circuit) -> Vec<Vec<Complex64>> {
    let n = circuit.num_qubits();
    let dim = 1usize << n;
    let mut cols = Vec::with_capacity(dim);
    for col in 0..dim {
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            if (col >> q) & 1 == 1 {
                c.x(q).unwrap();
            }
        }
        for op in circuit.ops() {
            c.push(op.clone()).unwrap();
        }
        let sv = StateVector::from_circuit(&c).unwrap();
        cols.push(sv.amplitudes().to_vec());
    }
    cols
}

/// Builds `|0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ U` where qubit 0 (bit 0 of the basis index) is the control
/// and qubits `1..=n` hold `U`.
fn expected_controlled_unitary(u: &[Vec<Complex64>]) -> Vec<Vec<Complex64>> {
    let dim_u = u.len();
    let dim = dim_u * 2;
    let mut cols = vec![vec![Complex64::new(0.0, 0.0); dim]; dim];
    for (col, col_vec) in cols.iter_mut().enumerate() {
        if col & 1 == 0 {
            col_vec[col] = Complex64::new(1.0, 0.0);
        } else {
            let t_col = col >> 1;
            for (t_row, &entry) in u[t_col].iter().enumerate() {
                let row = (t_row << 1) | 1;
                col_vec[row] = entry;
            }
        }
    }
    cols
}

fn max_matrix_diff(a: &[Vec<Complex64>], b: &[Vec<Complex64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(ca, cb)| ca.iter().zip(cb))
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

fn assert_controlled_matches_block_matrix(label: &str, u_circuit: &Circuit) {
    let ctrl_circuit = controlled(u_circuit).unwrap();
    let got = circuit_unitary(&ctrl_circuit);
    let expected = expected_controlled_unitary(&circuit_unitary(u_circuit));
    let diff = max_matrix_diff(&got, &expected);
    assert!(
        diff < TOL,
        "{label}: controlled unitary differs from |0⟩⟨0|⊗I + |1⟩⟨1|⊗U by {diff:e}"
    );
}

/// Exact `H |v⟩` for a small observable `H` (qubit 0 is bit 0 of the basis index).
fn apply_observable(obs: &Observable, v: &[Complex64]) -> Vec<Complex64> {
    let n = obs.num_qubits();
    let dim = 1usize << n;
    assert_eq!(v.len(), dim);
    let mut out = vec![Complex64::new(0.0, 0.0); dim];
    for &(coeff, ref pauli) in obs.terms() {
        let xm = pauli.x_mask() as usize;
        let zm = pauli.z_mask() as usize;
        for (col, &amp) in v.iter().enumerate() {
            if amp == Complex64::new(0.0, 0.0) {
                continue;
            }
            let row = col ^ xm;
            let mut phase = Complex64::new(coeff, 0.0);
            for q in 0..n {
                let x = (xm >> q) & 1 == 1;
                let z = (zm >> q) & 1 == 1;
                let b = (col >> q) & 1;
                match (x, z) {
                    (true, true) => {
                        phase *= Complex64::new(0.0, if b == 0 { 1.0 } else { -1.0 });
                    }
                    (false, true) if b == 1 => {
                        phase = -phase;
                    }
                    _ => {}
                }
            }
            out[row] += phase * amp;
        }
    }
    out
}

/// Computes `e^{-i t H} |ψ⟩` via Taylor series to machine precision.
fn exact_time_evolution(obs: &Observable, t: f64, initial: &[Complex64]) -> Vec<Complex64> {
    let mut result = initial.to_vec();
    let mut term = initial.to_vec();
    let neg_i_t = Complex64::new(0.0, -t);
    for k in 1..=80 {
        let next = apply_observable(obs, &term);
        let scale = neg_i_t / (k as f64);
        let mut term_norm_sq = 0.0;
        for (slot, (r, n_val)) in term.iter_mut().zip(result.iter_mut().zip(next)) {
            let v = n_val * scale;
            *slot = v;
            *r += v;
            term_norm_sq += v.norm_sqr();
        }
        if term_norm_sq < 1e-32 {
            break;
        }
    }
    result
}

fn state_distance(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// Controlled circuits
// ---------------------------------------------------------------------------

#[test]
fn controlled_single_qubit_gates_exact_unitary() {
    let fixed_gates: &[(&str, Gate)] = &[
        ("I", Gate::I),
        ("X", Gate::X),
        ("Y", Gate::Y),
        ("Z", Gate::Z),
        ("H", Gate::H),
        ("S", Gate::S),
        ("Sdg", Gate::Sdg),
        ("T", Gate::T),
        ("Tdg", Gate::Tdg),
    ];
    for &(name, gate) in fixed_gates {
        let mut u = Circuit::new(1, 0);
        u.gate(gate, 0).unwrap();
        assert_controlled_matches_block_matrix(name, &u);
    }

    let angles = [-2.3, -0.7, 0.0, 0.45, 1.9, PI];
    for &theta in &angles {
        for (name, gate) in [
            ("Rx", Gate::Rx(Angle::Value(theta))),
            ("Ry", Gate::Ry(Angle::Value(theta))),
            ("Rz", Gate::Rz(Angle::Value(theta))),
            ("Phase", Gate::Phase(Angle::Value(theta))),
        ] {
            let mut u = Circuit::new(1, 0);
            u.gate(gate, 0).unwrap();
            assert_controlled_matches_block_matrix(&format!("{name}({theta})"), &u);
        }
    }
}

#[test]
fn controlled_multi_qubit_gates_exact_unitary() {
    let mut cx = Circuit::new(2, 0);
    cx.cx(0, 1).unwrap();
    assert_controlled_matches_block_matrix("Cx(0,1)", &cx);

    let mut cx_rev = Circuit::new(2, 0);
    cx_rev.cx(1, 0).unwrap();
    assert_controlled_matches_block_matrix("Cx(1,0)", &cx_rev);

    let mut cz = Circuit::new(2, 0);
    cz.cz(0, 1).unwrap();
    assert_controlled_matches_block_matrix("Cz(0,1)", &cz);

    let mut swap = Circuit::new(2, 0);
    swap.swap(0, 1).unwrap();
    assert_controlled_matches_block_matrix("Swap(0,1)", &swap);

    for &lambda in &[-1.3, 0.85, PI] {
        let mut mcp2 = Circuit::new(2, 0);
        mcp2.mcp(lambda, &[0, 1]).unwrap();
        assert_controlled_matches_block_matrix(&format!("Mcp2({lambda})"), &mcp2);

        let mut mcp3 = Circuit::new(3, 0);
        mcp3.mcp(lambda, &[0, 1, 2]).unwrap();
        assert_controlled_matches_block_matrix(&format!("Mcp3({lambda})"), &mcp3);
    }
}

#[test]
fn controlled_parametric_multi_gate_circuit_matches_block_matrix() {
    let mut u = Circuit::new(2, 0);
    u.h(0)
        .unwrap()
        .ry(Angle::param(0), 1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .rz(
            Angle::Param {
                index: 0,
                coeff: -0.5,
            },
            0,
        )
        .unwrap()
        .p(Angle::param(1), 1)
        .unwrap()
        .swap(0, 1)
        .unwrap()
        .t(0)
        .unwrap();

    let ctrl_param = controlled(&u).unwrap();
    let values = [0.73, -1.15];
    let bound_u = u.bind(&values).unwrap();
    let bound_ctrl = ctrl_param.bind(&values).unwrap();

    let got = circuit_unitary(&bound_ctrl);
    let expected = expected_controlled_unitary(&circuit_unitary(&bound_u));
    let diff = max_matrix_diff(&got, &expected);
    assert!(
        diff < TOL,
        "controlled parametric circuit diff {diff:e} >= {TOL:e}"
    );
}

#[test]
fn controlled_error_cases() {
    let mut measured = Circuit::new(2, 1);
    measured
        .h(0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .measure(0, 0)
        .unwrap();
    assert_eq!(
        controlled(&measured),
        Err(AlgoError::NotControllable { index: 2 })
    );

    let mut u = Circuit::new(2, 0);
    u.cx(0, 1).unwrap();
    let mut dst = Circuit::new(4, 0);
    assert_eq!(
        append_controlled(&mut dst, &u, 0, &[1]),
        Err(AlgoError::RegisterMismatch {
            expected: 2,
            got: 1,
        })
    );
}

// ---------------------------------------------------------------------------
// Trotter evolution
// ---------------------------------------------------------------------------

#[test]
fn trotter_commuting_hamiltonian_single_step_is_exact() {
    let c_zz = 0.6;
    let c_zi = -0.35;
    let c_iz = 0.8;
    let c_ii = 0.5;
    let t = 0.9;
    let obs =
        Observable::from_labels(&[("ZZ", c_zz), ("ZI", c_zi), ("IZ", c_iz), ("II", c_ii)]).unwrap();

    // Diagonal exact exponential e^{-i H t} on 2 qubits (qubit 0 is bit 0, rightmost letter).
    let mut exact = vec![vec![Complex64::new(0.0, 0.0); 4]; 4];
    for (idx, col) in exact.iter_mut().enumerate() {
        let z0 = if idx & 1 == 0 { 1.0 } else { -1.0 };
        let z1 = if (idx >> 1) & 1 == 0 { 1.0 } else { -1.0 };
        let energy = c_zz * z0 * z1 + c_zi * z1 + c_iz * z0 + c_ii;
        col[idx] = Complex64::from_polar(1.0, -energy * t);
    }

    let id_phase = Complex64::from_polar(1.0, -c_ii * t);
    for order in [TrotterOrder::First, TrotterOrder::Second] {
        let circuit = trotter(&obs, t, 1, order).unwrap();
        let mut got = circuit_unitary(&circuit);
        for col in &mut got {
            for entry in col {
                *entry *= id_phase;
            }
        }
        let diff = max_matrix_diff(&got, &exact);
        assert!(
            diff < TOL,
            "commuting Trotter ({order:?}, steps=1) diff {diff:e} >= {TOL:e}"
        );
    }
}

#[test]
fn trotter_non_commuting_convergence_orders() {
    let obs = Observable::from_labels(&[("XX", 1.0), ("ZI", 0.7), ("IY", -0.4)]).unwrap();
    let t = 0.8;

    let mut prep = Circuit::new(2, 0);
    prep.ry(0.7, 0)
        .unwrap()
        .h(1)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .rz(-0.5, 1)
        .unwrap();
    let init = StateVector::from_circuit(&prep).unwrap();
    let exact = exact_time_evolution(&obs, t, init.amplitudes());

    let run_trotter = |steps: usize, order: TrotterOrder| -> f64 {
        let mut c = prep.clone();
        append_trotter(&mut c, &[0, 1], &obs, t, steps, order, None).unwrap();
        let sv = StateVector::from_circuit(&c).unwrap();
        state_distance(sv.amplitudes(), &exact)
    };

    let err1_10 = run_trotter(10, TrotterOrder::First);
    let err1_20 = run_trotter(20, TrotterOrder::First);
    let ratio1 = err1_10 / err1_20;
    assert!(
        (1.6..=2.4).contains(&ratio1),
        "first-order ratio err(10)/err(20) = {ratio1} (err10={err1_10:e}, err20={err1_20:e}), expected in [1.6, 2.4]"
    );

    let err2_10 = run_trotter(10, TrotterOrder::Second);
    let err2_20 = run_trotter(20, TrotterOrder::Second);
    let ratio2 = err2_10 / err2_20;
    assert!(
        (3.2..=4.8).contains(&ratio2),
        "second-order ratio err(10)/err(20) = {ratio2} (err10={err2_10:e}, err20={err2_20:e}), expected in [3.2, 4.8]"
    );
}

#[test]
fn append_trotter_controlled_matches_controlled_trotter_plus_identity_phase() {
    let c_id = 0.7;
    let t = 0.65;
    let obs =
        Observable::from_labels(&[("XX", 0.5), ("ZI", 0.3), ("IY", -0.2), ("II", c_id)]).unwrap();

    let mut direct = Circuit::new(3, 0);
    append_trotter(
        &mut direct,
        &[1, 2],
        &obs,
        t,
        2,
        TrotterOrder::Second,
        Some(0),
    )
    .unwrap();
    let u_direct = circuit_unitary(&direct);

    let base = trotter(&obs, t, 2, TrotterOrder::Second).unwrap();
    let mut without_id = Circuit::new(3, 0);
    append_controlled(&mut without_id, &base, 0, &[1, 2]).unwrap();
    let u_without_id = circuit_unitary(&without_id);

    let mut with_id = without_id.clone();
    with_id.p(-c_id * t, 0).unwrap();
    let u_with_id = circuit_unitary(&with_id);

    let diff_with = max_matrix_diff(&u_direct, &u_with_id);
    assert!(
        diff_with < TOL,
        "controlled append_trotter vs append_controlled+Phase(-c_I*t): diff {diff_with:e} >= {TOL:e}"
    );

    let diff_without = max_matrix_diff(&u_direct, &u_without_id);
    assert!(
        diff_without > 1e-3,
        "omitting identity phase should visibly change the controlled unitary, got diff {diff_without:e}"
    );
}

#[test]
fn trotter_error_cases() {
    let obs = Observable::from_labels(&[("ZZ", 1.0)]).unwrap();
    assert_eq!(
        trotter(&obs, 0.5, 0, TrotterOrder::First),
        Err(AlgoError::ZeroSteps)
    );

    let mut c = Circuit::new(3, 0);
    assert_eq!(
        append_trotter(&mut c, &[0, 1], &obs, 0.5, 0, TrotterOrder::Second, None),
        Err(AlgoError::ZeroSteps)
    );
    assert_eq!(
        append_trotter(&mut c, &[0], &obs, 0.5, 1, TrotterOrder::First, None),
        Err(AlgoError::RegisterMismatch {
            expected: 2,
            got: 1,
        })
    );
}

// ---------------------------------------------------------------------------
// Phase estimation
// ---------------------------------------------------------------------------

#[test]
fn phase_estimation_exact_phases_round_trip() {
    let m = 3;
    let denom = 1usize << m;
    let mask = denom - 1;

    for k in 0..denom {
        let phase = k as f64 / denom as f64;
        let mut u = Circuit::new(1, 0);
        u.p(2.0 * PI * phase, 0).unwrap();

        let qpe = phase_estimation(m, &u).unwrap();
        let mut full = Circuit::new(m + 1, m);
        full.x(m).unwrap();
        for op in qpe.ops() {
            full.push(op.clone()).unwrap();
        }

        let sv = StateVector::from_circuit(&full).unwrap();
        let mut marginals = vec![0.0; denom];
        for (idx, a) in sv.amplitudes().iter().enumerate() {
            marginals[idx & mask] += a.norm_sqr();
        }

        let peaks: Vec<(usize, f64)> = marginals
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.5)
            .map(|(i, &p)| (i, p))
            .collect();
        assert_eq!(
            peaks.len(),
            1,
            "k={k}: expected exactly one peak, got {peaks:?}"
        );
        let (outcome, prob) = peaks[0];
        assert!(
            (prob - 1.0).abs() < TOL,
            "k={k}: peak probability {prob} not within {TOL:e} of 1"
        );
        for (i, &p) in marginals.iter().enumerate() {
            if i != outcome {
                assert!(p < TOL, "k={k}: non-peak outcome {i} has probability {p:e}");
            }
        }

        let decoded = phase_from_bits(outcome as u64, m).unwrap();
        assert!(
            (decoded - phase).abs() < TOL,
            "k={k}: phase_from_bits({outcome:#b}, {m}) = {decoded}, expected {phase}"
        );
    }

    assert_eq!(phase_from_bits(0b110, 3).unwrap(), 0.375);
}

#[test]
fn phase_estimation_powers_matches_phase_estimation() {
    let m = 3;
    let mut u = Circuit::new(2, 0);
    u.rz(0.7, 0)
        .unwrap()
        .cx(0, 1)
        .unwrap()
        .p(1.1, 1)
        .unwrap()
        .cx(0, 1)
        .unwrap();

    let mut powers = Vec::with_capacity(m);
    for j in 0..m {
        let mut p = Circuit::new(2, 0);
        for _ in 0..(1usize << j) {
            for op in u.ops() {
                p.push(op.clone()).unwrap();
            }
        }
        powers.push(p);
    }

    let qpe_direct = phase_estimation(m, &u).unwrap();
    let qpe_powers = phase_estimation_powers(m, &powers).unwrap();

    let run_with_prep = |qpe: &Circuit| -> StateVector {
        let mut full = Circuit::new(m + 2, m);
        full.ry(0.8, m).unwrap().h(m + 1).unwrap();
        for op in qpe.ops() {
            full.push(op.clone()).unwrap();
        }
        StateVector::from_circuit(&full).unwrap()
    };

    let sv_direct = run_with_prep(&qpe_direct);
    let sv_powers = run_with_prep(&qpe_powers);
    let dist = state_distance(sv_direct.amplitudes(), sv_powers.amplitudes());
    assert!(
        dist < TOL,
        "phase_estimation_powers vs phase_estimation distance {dist:e} >= {TOL:e}"
    );
}

#[test]
fn phase_estimation_error_cases() {
    let mut u1 = Circuit::new(1, 0);
    u1.p(0.5, 0).unwrap();
    let mut u2 = Circuit::new(2, 0);
    u2.cx(0, 1).unwrap();

    assert_eq!(
        phase_estimation(0, &u1),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
    assert_eq!(
        phase_estimation_powers(0, &[]),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );
    assert_eq!(
        phase_from_bits(0, 0),
        Err(AlgoError::InvalidRegisterSize { n: 0 })
    );

    assert_eq!(
        phase_estimation_powers(3, &[u1.clone(), u1.clone()]),
        Err(AlgoError::RegisterMismatch {
            expected: 3,
            got: 2,
        })
    );
    assert_eq!(
        phase_estimation_powers(2, &[u1, u2]),
        Err(AlgoError::RegisterMismatch {
            expected: 1,
            got: 2,
        })
    );

    assert_eq!(
        phase_from_bits(8, 3),
        Err(AlgoError::MaskOutOfRange { mask: 8, n: 3 })
    );
}
