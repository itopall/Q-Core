//! Shor's algorithm with one control qubit: order finding read bit by bit, then the
//! factors. The circuit for 143 has 9 qubits, where the version with a full evaluation
//! register needs 24.
//!
//! `cargo run -p qcore-rt --example shor_one_control`

use qcore_algo::{
    default_evaluation_qubits, factors_from_order, iterative_order_finding, order_finding,
    order_from_bits,
};
use qcore_ir::Circuit;
use qcore_sim::{Backend, SeededRng, StateVectorBackend};

/// The register values of `shots` runs, bit `j` from clbit `j`.
fn outcomes(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
    let mut values = Vec::new();
    let mut rng = SeededRng::new(seed);
    StateVectorBackend::default().run_shots(circuit, shots, &mut rng, &mut |bits| {
        let value = bits.iter().rev().fold(0, |acc, &b| acc << 1 | u64::from(b));
        values.push(value);
    })?;
    Ok(values)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (n, a) in [(35, 2), (143, 2)] {
        let m = default_evaluation_qubits(n);
        let circuit = iterative_order_finding(a, n, m)?;
        let full = order_finding(a, n, m)?.num_qubits();
        println!(
            "n = {n}, a = {a}: {} qubits instead of {full}",
            circuit.num_qubits()
        );
        for value in outcomes(&circuit, 3, 7)? {
            let order = order_from_bits(value, m, a, n)?;
            let factors = match order {
                Some(r) => factors_from_order(a, r, n)?,
                None => None,
            };
            println!("  measured {value:>5}: order {order:?}, factors {factors:?}");
        }
    }
    Ok(())
}
