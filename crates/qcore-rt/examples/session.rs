//! An interactive session: apply, peek without collapsing, then measure.
//!
//! `cargo run -p qcore-rt --example session`

use qcore_ir::Circuit;
use qcore_rt::Session;

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = Session::new(2, 7)?;
    let mut bell = Circuit::new(2, 0);
    bell.h(0)?.cx(0, 1)?;
    session.apply(&bell)?;

    let p = session.probabilities()?; // a peek: nothing collapses
    println!("probabilities: {p:?}");
    assert!((p[0] - 0.5).abs() < 1e-12 && (p[3] - 0.5).abs() < 1e-12);

    let a = session.measure(0)?; // collapses
    let b = session.measure(1)?;
    println!("measured {} and {}", u8::from(a), u8::from(b));
    assert_eq!(a, b); // the partner always agrees
    Ok(())
}
