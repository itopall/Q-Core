//! Runs the examples in `examples/`, so the user guide that shows them stays correct.

#[path = "../examples/backends_and_noise.rs"]
mod backends_and_noise;
#[path = "../examples/bell.rs"]
mod bell;
#[path = "../examples/session.rs"]
mod session;

#[test]
fn bell_example_runs() {
    bell::main().unwrap();
}

#[test]
fn backends_and_noise_example_runs() {
    backends_and_noise::main().unwrap();
}

#[test]
fn session_example_runs() {
    session::main().unwrap();
}
