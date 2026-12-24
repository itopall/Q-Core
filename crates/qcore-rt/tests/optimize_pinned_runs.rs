//! Every optimizer that existed before `Cobyla` keeps its results bit for bit
//! (`docs/cobyla-constraints.md`, "Unchanged"). The fingerprints were taken from the
//! commit before `Cobyla` (80f3a1a), and `Cobyla`'s own from the commit before `CmaEs`
//! (86a9fb0; `docs/cma-es.md`, "Unchanged"). The cost uses only `+ − × ÷`, and SPSA's gain
//! exponents are 1, so no fingerprint depends on the platform's math library.

use qcore_rt::optimize::{
    Adam, Bounds, Cobyla, Constraints, Evaluation, GradientDescent, Icans, Lbfgs, LbfgsB,
    LineSearch, NelderMead, Newton, NewtonCg, OptimizeResult, Optimizer, QnSpsa, Qng, Request,
    Spsa, TrustNcg,
};
use std::convert::Infallible;

const START: [f64; 2] = [-1.2, 1.0];

/// Rosenbrock's function with every part any optimizer reads.
fn cost(x: &[f64], _: &Request) -> Result<Evaluation, Infallible> {
    let (a, b) = (x[0], x[1]);
    let c = b - a * a;
    let value = (1.0 - a) * (1.0 - a) + 100.0 * (c * c);
    let gradient = vec![-2.0 * (1.0 - a) - 400.0 * a * c, 200.0 * c];
    let hessian = vec![
        2.0 - 400.0 * b + 1200.0 * a * a,
        -400.0 * a,
        -400.0 * a,
        200.0,
    ];
    let mut e = Evaluation::with_hessian(value, gradient, hessian)
        .with_shots(10)
        .with_std_errors(Some(0.1), Some(vec![0.5, 0.25]));
    e.metric = Some(vec![2.0 + a * a, 0.5, 0.5, 1.0]);
    Ok(e)
}

/// FNV-1a over every field of the result but `max_violation`.
fn fingerprint(r: &OptimizeResult) -> u64 {
    let mut words: Vec<u64> = r.x.iter().map(|v| v.to_bits()).collect();
    words.push(r.value.to_bits());
    words.extend([r.iterations as u64, r.evaluations as u64]);
    words.push(u64::from(r.converged));
    words.extend(format!("{:?}", r.reason).bytes().map(u64::from));
    words.push(r.shots.unwrap_or(u64::MAX));
    for s in &r.history {
        words.extend([s.iteration as u64, s.value.to_bits()]);
        words.push(s.gradient_norm.map_or(u64::MAX, f64::to_bits));
        words.push(s.shots.unwrap_or(u64::MAX));
    }
    words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, byte| {
            (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

fn run<O: Optimizer>(optimizer: &O) -> OptimizeResult {
    optimizer
        .minimize_requested(&mut cost, &START)
        .expect("run succeeds")
}

#[test]
fn existing_optimizers_give_the_same_results_bit_for_bit() {
    let bounds = Bounds::new(&[(Some(-2.0), Some(0.75)), (None, Some(2.0))]).unwrap();
    let spsa = Spsa {
        a: 1e-3,
        alpha: 1.0,
        gamma: 1.0,
        max_iterations: 50,
        seed: 7,
        ..Spsa::default()
    };
    let qn_spsa = QnSpsa {
        a: 1e-3,
        alpha: 1.0,
        gamma: 1.0,
        max_iterations: 50,
        seed: 7,
        ..QnSpsa::default()
    };
    let mut fidelity = |x: &[f64], y: &[f64]| -> Result<f64, Infallible> {
        let (a, b) = (x[0] - y[0], x[1] - y[1]);
        Ok(1.0 / (1.0 + a * a + 0.5 * a * b + b * b))
    };
    let runs: Vec<(&str, OptimizeResult, u64)> = vec![
        (
            "gradient descent",
            run(&GradientDescent {
                learning_rate: 1e-3,
                max_iterations: 100,
                ..GradientDescent::default()
            }),
            0x097a_5a3e_45a6_0f65,
        ),
        (
            "adam",
            run(&Adam {
                max_iterations: 100,
                ..Adam::default()
            }),
            0xc66c_1265_8228_3528,
        ),
        (
            "lbfgs, armijo",
            run(&Lbfgs::default()),
            0x1d4a_2104_3b44_2a19,
        ),
        (
            "lbfgs, strong wolfe",
            run(&Lbfgs {
                line_search: LineSearch::StrongWolfe,
                ..Lbfgs::default()
            }),
            0x962e_7899_6303_8bfc,
        ),
        ("spsa", run(&spsa), 0xb62f_770a_9775_1099),
        (
            "nelder-mead",
            run(&NelderMead::default()),
            0x4dc4_846a_7b07_567e,
        ),
        (
            "nelder-mead, bounds",
            run(&NelderMead {
                bounds: Some(bounds.clone()),
                ..NelderMead::default()
            }),
            0x6202_8a87_f992_76af,
        ),
        (
            "qng",
            run(&Qng {
                learning_rate: 1.0,
                backtracking: true,
                max_iterations: 100,
                ..Qng::default()
            }),
            0xec6d_f9fc_3111_a939,
        ),
        ("newton", run(&Newton::default()), 0x7d58_c18e_cffa_26f9),
        (
            "newton-cg",
            run(&NewtonCg::default()),
            0xde67_64b7_5821_1d90,
        ),
        (
            "trust-ncg",
            run(&TrustNcg::default()),
            0x352f_05a6_c4a9_9124,
        ),
        ("l-bfgs-b", run(&LbfgsB::default()), 0xc398_fe83_3331_8ddb),
        (
            "l-bfgs-b, bounds",
            run(&LbfgsB {
                bounds: Some(bounds),
                ..LbfgsB::default()
            }),
            0x6a8e_b259_2593_6a67,
        ),
        (
            "icans",
            run(&Icans {
                learning_rate: 1e-3,
                lipschitz: Some(1000.0),
                max_iterations: 50,
                ..Icans::default()
            }),
            0x425f_b182_6427_28b3,
        ),
        (
            "qn-spsa",
            qn_spsa
                .minimize_with_fidelity_requested(&mut cost, &mut fidelity, &START)
                .expect("run succeeds"),
            0x65f0_4e9a_a79f_517a,
        ),
    ];
    for (name, result, expected) in &runs {
        let got = fingerprint(result);
        assert_eq!(got, *expected, "{name}: {got:#018x}, {result:?}");
        assert_eq!(result.max_violation, None, "{name}");
    }
}

#[test]
fn cobyla_gives_the_same_results_bit_for_bit() {
    let constrained = Cobyla {
        initial_radius: 0.5,
        constraints: Some(
            Constraints::new().at_least_zero(|x| vec![1.5 - (x[0] * x[0] + x[1] * x[1])]),
        ),
        bounds: Some(Bounds::new(&[(Some(-2.0), Some(0.75)), (None, Some(2.0))]).unwrap()),
        ..Cobyla::default()
    };
    for (name, optimizer, expected) in [
        ("cobyla", Cobyla::default(), 0x2307_83ef_f1e8_9d7d),
        ("cobyla, constraints", constrained, 0xf0e0_c96b_0b34_324a),
    ] {
        let result = run(&optimizer);
        let got = fingerprint(&result);
        assert_eq!(got, expected, "{name}: {got:#018x}, {result:?}");
    }
}
