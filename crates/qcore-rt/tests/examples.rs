//! Runs the examples in `examples/`, so the user guide that shows them stays correct.

#[path = "../examples/backends_and_noise.rs"]
mod backends_and_noise;
#[path = "../examples/bell.rs"]
mod bell;
#[path = "../examples/session.rs"]
mod session;
#[path = "../examples/vqe.rs"]
mod vqe;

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

#[test]
fn vqe_example_reaches_the_ground_energy() {
    vqe::main().unwrap();
    let exact = -std::f64::consts::SQRT_2;
    let (energy, iterations) = vqe::minimize_exact().unwrap();
    assert!((energy - exact).abs() < 1e-6);
    assert!(iterations < 100, "{iterations}");
    let run = vqe::minimize_shots(4000).unwrap();
    assert!((run.estimate - run.exact).abs() <= 5.0 * run.std_error);
    assert!(run.exact < -1.3, "{}", run.exact);
}
