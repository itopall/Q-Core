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
    // The descent converges: more steps only get closer to −√2.
    let exact = -std::f64::consts::SQRT_2;
    let early = vqe::minimize(100).unwrap();
    let late = vqe::minimize(300).unwrap();
    assert!((late - exact).abs() < 1e-6);
    assert!((late - exact).abs() < (early - exact).abs());
}
