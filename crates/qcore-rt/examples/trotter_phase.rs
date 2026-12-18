//! Trotter circuits for `e^{-iHt}` and phase estimation of an evolution built from them:
//! the error of each product-formula order, then the same eigenphase read by canonical
//! and by iterative phase estimation.
//!
//! `cargo run -p qcore-rt --example trotter_phase`

use qcore_algo::{
    iterative_phase_estimation, phase_estimation, phase_estimation_powers, phase_from_bits,
    trotter, TrotterOrder,
};
use qcore_ir::{Circuit, Observable};
use std::f64::consts::TAU;

/// The most frequent outcome of `circuit` after measuring evaluation qubits `0..bits`
/// (`measure` is false for a circuit that measures itself), and the phase it stands for.
fn read_phase(
    mut circuit: Circuit,
    bits: usize,
    measure: bool,
) -> Result<(String, usize, f64), Box<dyn std::error::Error>> {
    if measure {
        for j in 0..bits {
            circuit.measure(j, j)?;
        }
    }
    let counts = qcore_rt::run(&circuit, 200, 1)?;
    let (key, hits) = counts
        .iter()
        .max_by_key(|&(_, hits)| hits)
        .map(|(key, hits)| (key.to_string(), hits))
        .ok_or("no counts")?;
    let phase = phase_from_bits(u64::from_str_radix(&key, 2)?, bits)?;
    Ok((key, hits, phase))
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    // H = ZZ + 0.5 (XI + IX): the terms do not commute, so a product formula has an
    // error. The reference is the order-4 formula with 256 steps, converged far below
    // the errors shown. The observable is <XI> after evolving |00> for time 1.
    let h = Observable::from_labels(&[("ZZ", 1.0), ("XI", 0.5), ("IX", 0.5)])?;
    let probe = Observable::from_labels(&[("XI", 1.0)])?;
    let measured = |steps: usize, order: TrotterOrder| -> Result<f64, Box<dyn std::error::Error>> {
        Ok(qcore_rt::expectation(
            &trotter(&h, 1.0, steps, order)?,
            &probe,
        )?)
    };
    let reference = measured(256, TrotterOrder::Suzuki(4))?;
    for (name, order) in [
        ("Lie-Trotter", TrotterOrder::First),
        ("second order", TrotterOrder::Second),
        ("Suzuki 4", TrotterOrder::Suzuki(4)),
    ] {
        let error = (measured(4, order)? - reference).abs();
        println!("{name:12}, 4 steps: error {error:.2e}");
    }
    // Suzuki orders are even, from 4 to 12; anything else is an error, not a panic.
    assert!(trotter(&h, 1.0, 4, TrotterOrder::Suzuki(3)).is_err());

    // U = e^{-iHt} for H = 0.25 Z + 0.125 Z, whose terms commute (a product formula is
    // exact). The target starts in |00> where H = 0.375; with t = 2 pi the phase is
    // 1 - 3/8 = 5/8, exact in 3 evaluation bits.
    let m = 3;
    let diagonal = Observable::from_labels(&[("ZI", 0.125), ("IZ", 0.25)])?;
    let unitary = trotter(&diagonal, TAU, 1, TrotterOrder::Second)?;
    let (key, hits, phase) = read_phase(phase_estimation(m, &unitary)?, m, true)?;
    println!("phase_estimation:        {key} x{hits} -> {phase}");
    assert_eq!(key, "101");
    assert!((phase - 0.625).abs() < 1e-12);

    // With the powers U^(2^j) given, each is applied once; the iterative form reads the
    // same bits through one ancilla and measures itself.
    let powers = (0..m)
        .map(|j| trotter(&diagonal, TAU * (1u64 << j) as f64, 1, TrotterOrder::Second))
        .collect::<Result<Vec<_>, _>>()?;
    let (key, hits, phase) = read_phase(phase_estimation_powers(m, &powers)?, m, true)?;
    println!("phase_estimation_powers: {key} x{hits} -> {phase}");
    assert!((phase - 0.625).abs() < 1e-12);
    let iterative = iterative_phase_estimation(m, &powers)?;
    println!(
        "the iterative circuit has {} qubits instead of {}",
        iterative.num_qubits(),
        m + 2
    );
    let (key, hits, phase) = read_phase(iterative, m, false)?;
    println!("iterative:               {key} x{hits} -> {phase}");
    assert!((phase - 0.625).abs() < 1e-12);
    Ok(())
}
