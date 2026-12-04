//! Build a Bell circuit, sample it, and compute an exact expectation value.
//!
//! `cargo run -p qcore-rt --example bell`

use qcore_ir::{Circuit, Observable};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bell = Circuit::new(2, 2);
    bell.h(0)?.cx(0, 1)?.measure_all()?;

    let counts = qcore_rt::run(&bell, 1000, 1)?;
    for (bits, k) in counts.iter() {
        println!("{bits}: {k}"); // highest clbit first, as in Python
    }
    assert_eq!(counts.get("00") + counts.get("11"), 1000);
    assert_eq!(counts, qcore_rt::run(&bell, 1000, 1)?); // same seed, same counts

    let mut pair = Circuit::new(2, 0);
    pair.h(0)?.cx(0, 1)?;
    let zz = qcore_rt::expectation(&pair, &Observable::from_labels(&[("ZZ", 1.0)])?)?;
    println!("<ZZ> = {zz}");
    assert!((zz - 1.0).abs() < 1e-12);
    Ok(())
}
