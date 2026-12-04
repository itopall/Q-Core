//! Parse OpenQASM 3, run it, and export it back.
//!
//! `cargo run -p qcore-qasm --example qasm`

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = r#"
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[2] q;
        bit[2] c;
        h q[0];
        cx q[0], q[1];
        c = measure q;
    "#;
    let circuit = qcore_qasm::parse(source)?;
    let counts = qcore_rt::run(&circuit, 100, 1)?;
    assert_eq!(counts.get("00") + counts.get("11"), 100);

    let text = qcore_qasm::to_qasm3(&circuit)?;
    println!("{text}");
    assert_eq!(qcore_qasm::parse(&text)?, circuit); // the round trip is exact
    Ok(())
}
