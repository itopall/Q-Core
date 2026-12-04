//! Runs the examples in `examples/`, so the user guide that shows them stays correct.

#[path = "../examples/qasm.rs"]
mod qasm;

#[test]
fn qasm_example_runs() {
    qasm::main().unwrap();
}
