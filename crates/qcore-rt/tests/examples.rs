//! Runs the examples in `examples/`, so the user guide that shows them stays correct.

#[path = "../examples/backends_and_noise.rs"]
mod backends_and_noise;
#[path = "../examples/bell.rs"]
mod bell;
#[path = "../examples/natural_gradient.rs"]
mod natural_gradient;
#[path = "../examples/session.rs"]
mod session;
#[path = "../examples/shor_one_control.rs"]
mod shor_one_control;
#[path = "../examples/shot_aware.rs"]
mod shot_aware;
#[path = "../examples/trotter_phase.rs"]
mod trotter_phase;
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
    let (energy, iterations) = vqe::minimize_newton().unwrap();
    assert!((energy - exact).abs() < 1e-6, "{energy}");
    assert!(iterations < 100, "{iterations}");
    for run in [
        vqe::minimize_newton_cg,
        vqe::minimize_trust_ncg,
        vqe::minimize_bounded,
    ] {
        let (energy, iterations) = run().unwrap();
        assert!((energy - exact).abs() < 1e-6, "{energy}");
        assert!(iterations < 100, "{iterations}");
    }
    let constrained = vqe::minimize_constrained().unwrap();
    assert!(
        (constrained.value + 1.375).abs() < 1e-6,
        "{}",
        constrained.value
    );
    assert!(constrained.converged);
    assert!(constrained.max_violation.unwrap() <= 2e-4);
    let cma_es = vqe::minimize_cma_es().unwrap();
    assert!((cma_es.value - exact).abs() < 1e-6, "{}", cma_es.value);
    assert!(cma_es.converged);
    for run in [
        vqe::minimize_shots,
        vqe::minimize_shots_calibrated,
        vqe::minimize_shots_cma_es,
    ] {
        let run = run(4000).unwrap();
        assert!((run.estimate - run.exact).abs() <= 5.0 * run.std_error);
        assert!(run.exact < -1.3, "{}", run.exact);
    }
}

#[test]
fn natural_gradient_example_needs_fewer_steps() {
    natural_gradient::main().unwrap();
    let ground = -std::f64::consts::SQRT_2;
    let (plain, e_plain) = natural_gradient::descend(false).unwrap();
    let (natural, e_natural) = natural_gradient::descend(true).unwrap();
    for e in [e_plain, e_natural] {
        assert!(
            e - ground < natural_gradient::TOLERANCE && e >= ground - 1e-12,
            "{e}"
        );
    }
    // Measured: 353 and 78 steps.
    assert!(natural * 3 < plain, "natural {natural}, plain {plain}");
}

#[test]
fn trotter_phase_example_runs() {
    trotter_phase::main().unwrap();
}

#[test]
fn shor_one_control_example_runs() {
    shor_one_control::main().unwrap();
}

#[test]
fn shot_aware_example_reaches_the_ground_energy() {
    shot_aware::main().unwrap();
    for allocation in [qcore_rt::Allocation::Equal, qcore_rt::Allocation::Sampled] {
        let (gap, shots) = shot_aware::icans(allocation).unwrap();
        assert!(gap < 1e-2, "{allocation:?}: {gap}");
        assert!(shots > 0);
    }
    assert!(shot_aware::qn_spsa().unwrap() < 1e-3);
}
