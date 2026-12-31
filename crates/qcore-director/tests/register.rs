//! `register` on both engines a game uses. The bindings' parity tests cover it further.

use qcore_director::register::{correlation, link, odds, prepare, wave, RegisterError};
use qcore_director::DirectorError;
use qcore_rt::Session;
use qcore_sim::{SimError, SimOptions};

fn engines(num_qubits: usize) -> [Session; 2] {
    [
        Session::new(num_qubits, 7).unwrap(),
        Session::with_density_matrix(num_qubits, 7, SimOptions::default(), None).unwrap(),
    ]
}

fn close(got: f64, want: f64) {
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
}

#[test]
fn odds_reads_what_prepare_sets() {
    for mut s in engines(4) {
        prepare(&mut s, &[3, 1], &[5.0, 3.0, 2.0]).unwrap();
        for (got, want) in odds(&mut s, &[3, 1])
            .unwrap()
            .iter()
            .zip([0.5, 0.3, 0.2, 0.0])
        {
            close(*got, want);
        }
        // The same outcomes with the two qubits in the other order.
        for (got, want) in odds(&mut s, &[1, 3])
            .unwrap()
            .iter()
            .zip([0.5, 0.2, 0.3, 0.0])
        {
            close(*got, want);
        }
    }
}

#[test]
fn a_link_keeps_the_first_qubit_and_part_of_its_wave() {
    for agreement in [0.0, 0.15, 0.5, 0.85, 1.0] {
        for mut s in engines(2) {
            prepare(&mut s, &[1], &[0.7, 0.3]).unwrap();
            link(&mut s, 1, 0, agreement).unwrap();
            let joint = odds(&mut s, &[1, 0]).unwrap();
            close(joint[0] + joint[3], agreement);
            close(s.probability(1).unwrap(), 0.3);
            let kept = 2.0 * (agreement * (1.0 - agreement)).sqrt();
            let (x, y) = wave(&mut s, &[1]).unwrap();
            close(x, 2.0 * 0.21f64.sqrt() * kept);
            close(y, 0.0);
            let sign = (2.0 * agreement - 1.0).signum();
            let link = correlation(&mut s, 1, 0).unwrap();
            if agreement == 0.5 {
                close(link, 0.0);
            } else {
                assert!(link * sign > 0.0, "{agreement}: {link}");
            }
        }
    }
}

#[test]
fn refusals_name_their_reason() {
    let mut s = Session::new(2, 7).unwrap();
    prepare(&mut s, &[1], &[1.0, 1.0]).unwrap();
    let out_of_range = RegisterError::QubitOutOfRange {
        qubit: 2,
        num_qubits: 2,
    };
    let repeated = RegisterError::RepeatedQubit { qubit: 0 };
    assert_eq!(odds(&mut s, &[]), Err(RegisterError::NoQubits));
    assert_eq!(wave(&mut s, &[]), Err(RegisterError::NoQubits));
    assert_eq!(odds(&mut s, &[2]), Err(out_of_range.clone()));
    assert_eq!(wave(&mut s, &[0, 0]), Err(repeated.clone()));
    assert_eq!(correlation(&mut s, 0, 0), Err(repeated));
    assert_eq!(link(&mut s, 0, 2, 0.5), Err(out_of_range));
    assert_eq!(
        link(&mut s, 0, 1, 1.5),
        Err(RegisterError::InvalidAgreement { value: 1.5 })
    );
    for refused in [
        link(&mut s, 0, 1, 0.5),
        prepare(&mut s, &[0, 1], &[1.0, 1.0]),
    ] {
        let error = refused.unwrap_err();
        assert!(matches!(error, RegisterError::QubitInUse { qubit: 1, .. }));
        assert!(error.to_string().contains("reset it first"));
    }
    assert_eq!(
        prepare(&mut s, &[0], &[1.0, 1.0, 1.0]),
        Err(RegisterError::TooFewQubits {
            weights: 3,
            needed: 2,
            given: 1
        })
    );
    assert_eq!(
        prepare(&mut s, &[0], &[]),
        Err(RegisterError::Weights(DirectorError::EmptyWeights))
    );
    assert_eq!(
        RegisterError::from(SimError::MixedState),
        RegisterError::Sim(SimError::MixedState)
    );
    close(s.probability(1).unwrap(), 0.5);
}

mod rotate_if {
    use num_complex::Complex64;
    use qcore_director::register::{rotate_if, RegisterError, Rotation};
    use qcore_ir::Circuit;
    use qcore_rt::Session;

    const N: usize = 4;

    /// A state with every amplitude different, so that a wrong phase or a wrong case
    /// shows.
    fn state() -> Session {
        let mut s = Session::new(N, 7).unwrap();
        let mut c = Circuit::new(N, 0);
        for q in 0..N {
            c.ry(0.3 + 0.4 * q as f64, q).unwrap();
            c.rz(0.2 + 0.7 * q as f64, q).unwrap();
        }
        c.cx(0, 1)
            .unwrap()
            .cx(2, 3)
            .unwrap()
            .ry(0.9, 1)
            .unwrap()
            .cx(1, 2)
            .unwrap();
        s.apply(&c).unwrap();
        s
    }

    fn matrix(rotation: Rotation, t: f64) -> [[Complex64; 2]; 2] {
        let (c, s) = ((t / 2.0).cos(), (t / 2.0).sin());
        let i = Complex64::i();
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        match rotation {
            Rotation::X => [[one * c, -i * s], [-i * s, one * c]],
            Rotation::Y => [[one * c, -one * s], [one * s, one * c]],
            Rotation::Z => [[(-i * t / 2.0).exp(), zero], [zero, (i * t / 2.0).exp()]],
            Rotation::Phase => [[one, zero], [zero, (i * t).exp()]],
        }
    }

    /// The turn applied by hand where every control is 1.
    fn expected(
        before: &[Complex64],
        rotation: Rotation,
        controls: &[usize],
        target: usize,
        t: f64,
    ) -> Vec<Complex64> {
        let m = matrix(rotation, t);
        let mut after = before.to_vec();
        for k in 0..before.len() {
            if k >> target & 1 == 1 || controls.iter().any(|&c| k >> c & 1 == 0) {
                continue;
            }
            let (a, b) = (before[k], before[k | 1 << target]);
            after[k] = m[0][0] * a + m[0][1] * b;
            after[k | 1 << target] = m[1][0] * a + m[1][1] * b;
        }
        after
    }

    #[test]
    fn turns_the_target_only_where_every_control_is_1() {
        let cases: [(&[usize], usize); 4] = [(&[0], 1), (&[3], 0), (&[0, 2], 1), (&[1, 2, 3], 0)];
        for rotation in [Rotation::X, Rotation::Y, Rotation::Z, Rotation::Phase] {
            for (controls, target) in cases {
                for t in [0.0, 0.8, -2.1, std::f64::consts::PI, 5.0] {
                    let mut s = state();
                    let before = s.amplitudes().unwrap().to_vec();
                    rotate_if(&mut s, rotation, controls, target, t).unwrap();
                    let want = expected(&before, rotation, controls, target, t);
                    for (k, (got, want)) in s.amplitudes().unwrap().iter().zip(&want).enumerate() {
                        assert!(
                            (got - want).norm() < 1e-12,
                            "{rotation:?} {controls:?} -> {target} by {t}: amplitude {k}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn names_and_a_toffoli() {
        assert_eq!(Rotation::from_name("RY"), Some(Rotation::Y));
        assert_eq!(Rotation::from_name("P"), Some(Rotation::Phase));
        assert_eq!(Rotation::from_name("H"), None);
        // H · CCZ · H on the target is a Toffoli: |110⟩ goes to |111⟩.
        let mut s = Session::new(3, 1).unwrap();
        let mut c = Circuit::new(3, 0);
        c.x(0).unwrap().x(1).unwrap().h(2).unwrap();
        s.apply(&c).unwrap();
        rotate_if(&mut s, Rotation::Phase, &[0, 1], 2, std::f64::consts::PI).unwrap();
        let mut h = Circuit::new(3, 0);
        h.h(2).unwrap();
        s.apply(&h).unwrap();
        assert!((s.probabilities().unwrap()[0b111] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn refusals_leave_the_state() {
        let mut s = state();
        let before = s.amplitudes().unwrap().to_vec();
        let out_of_range = RegisterError::QubitOutOfRange {
            qubit: N,
            num_qubits: N,
        };
        let refusals = [
            (
                rotate_if(&mut s, Rotation::Y, &[], 1, 0.5),
                RegisterError::NoQubits,
            ),
            (
                rotate_if(&mut s, Rotation::Y, &[1], 1, 0.5),
                RegisterError::RepeatedQubit { qubit: 1 },
            ),
            (
                rotate_if(&mut s, Rotation::Y, &[0, 0], 1, 0.5),
                RegisterError::RepeatedQubit { qubit: 0 },
            ),
            (
                rotate_if(&mut s, Rotation::Y, &[0], N, 0.5),
                out_of_range.clone(),
            ),
            (rotate_if(&mut s, Rotation::Y, &[N], 0, 0.5), out_of_range),
        ];
        for (got, want) in refusals {
            assert_eq!(got, Err(want));
        }
        assert!(matches!(
            rotate_if(&mut s, Rotation::X, &[0], 1, f64::NAN),
            Err(RegisterError::InvalidAngle { .. })
        ));
        assert_eq!(
            rotate_if(&mut s, Rotation::Z, &[0], 1, f64::INFINITY),
            Err(RegisterError::InvalidAngle {
                value: f64::INFINITY
            })
        );
        assert_eq!(s.amplitudes().unwrap(), before.as_slice());
    }

    #[test]
    fn works_on_a_density_matrix() {
        let mut pure = Session::new(N, 7).unwrap();
        let mut mixed =
            Session::with_density_matrix(N, 7, qcore_sim::SimOptions::default(), None).unwrap();
        let mut c = Circuit::new(N, 0);
        c.h(0).unwrap().ry(1.1, 2).unwrap();
        pure.apply(&c).unwrap();
        mixed.apply(&c).unwrap();
        for s in [&mut pure, &mut mixed] {
            rotate_if(s, Rotation::Y, &[0], 2, 1.3).unwrap();
            rotate_if(s, Rotation::X, &[0, 2], 3, 0.7).unwrap();
        }
        let (p, m) = (
            pure.probabilities().unwrap(),
            mixed.probabilities().unwrap(),
        );
        assert!(p.iter().zip(&m).all(|(a, b)| (a - b).abs() < 1e-12));
    }
}

mod entanglement {
    use qcore_director::register::{
        entanglement, entanglement_with_rest, rotate_if, RegisterError, Rotation,
    };
    use qcore_ir::Circuit;
    use qcore_rt::Session;
    use qcore_sim::SimOptions;

    fn close(got: f64, want: f64, what: &str) {
        // Square roots of eigenvalues near zero cost about half the digits.
        assert!((got - want).abs() < 1e-7, "{what}: {got} vs {want}");
    }

    fn pure(n: usize, build: impl Fn(&mut Circuit)) -> Session {
        let mut s = Session::new(n, 3).unwrap();
        let mut c = Circuit::new(n, 0);
        build(&mut c);
        s.apply(&c).unwrap();
        s
    }

    fn mixed(n: usize, build: impl Fn(&mut Circuit)) -> Session {
        let mut s = Session::with_density_matrix(n, 3, SimOptions::default(), None).unwrap();
        let mut c = Circuit::new(n, 0);
        build(&mut c);
        s.apply(&c).unwrap();
        s
    }

    #[test]
    fn a_bell_pair_is_fully_entangled_in_any_basis() {
        for turn in [0.0, 0.7, 2.0] {
            let build = |c: &mut Circuit| {
                c.h(0).unwrap().cx(0, 1).unwrap();
                c.ry(turn, 0).unwrap().rz(0.3 * turn, 1).unwrap();
            };
            for mut s in [pure(2, build), mixed(2, build)] {
                close(entanglement(&mut s, 0, 1).unwrap(), 1.0, "Bell");
                close(entanglement(&mut s, 1, 0).unwrap(), 1.0, "Bell, swapped");
            }
            let mut s = pure(2, build);
            close(
                entanglement_with_rest(&mut s, 0).unwrap(),
                1.0,
                "Bell with rest",
            );
        }
    }

    #[test]
    fn product_states_and_classical_agreement_give_zero() {
        let mut s = pure(3, |c| {
            c.ry(0.4, 0).unwrap().ry(1.3, 1).unwrap().h(2).unwrap();
        });
        close(entanglement(&mut s, 0, 1).unwrap(), 0.0, "product");
        close(
            entanglement_with_rest(&mut s, 2).unwrap(),
            0.0,
            "product with rest",
        );
        // Agreeing outcomes without entanglement: an even mix of |00⟩ and |11⟩.
        let mut s = mixed(2, |c| {
            c.h(0).unwrap().cx(0, 1).unwrap();
        });
        s.depolarize(0, 1.0).unwrap();
        close(entanglement(&mut s, 0, 1).unwrap(), 0.0, "forgotten Bell");
    }

    #[test]
    fn pure_pairs_follow_two_times_ad_minus_bc() {
        // cos(θ/2)|00⟩ + sin(θ/2)|11⟩ has concurrence sin θ.
        for theta in [0.2, 0.9, std::f64::consts::FRAC_PI_2, 2.5] {
            let mut s = pure(2, |c| {
                c.ry(theta, 0).unwrap().cx(0, 1).unwrap();
            });
            close(
                entanglement(&mut s, 0, 1).unwrap(),
                theta.sin(),
                "partial pair",
            );
            close(
                entanglement_with_rest(&mut s, 1).unwrap(),
                theta.sin(),
                "partial with rest",
            );
        }
    }

    #[test]
    fn three_parts_ghz_and_w() {
        // GHZ: no pair holds the link, but each qubit is fully tied to the rest.
        let mut ghz = pure(3, |c| {
            c.h(0).unwrap().cx(0, 1).unwrap().cx(1, 2).unwrap();
        });
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            close(entanglement(&mut ghz, a, b).unwrap(), 0.0, "GHZ pair");
        }
        for q in 0..3 {
            close(
                entanglement_with_rest(&mut ghz, q).unwrap(),
                1.0,
                "GHZ with rest",
            );
        }
        // W = (|001⟩ + |010⟩ + |100⟩)/√3: every pair 2/3, each qubit 2√2/3 with the rest.
        let mut w = Session::new(3, 1).unwrap();
        qcore_director::register::prepare(&mut w, &[0, 1, 2], &[0.0, 1.0, 1.0, 0.0, 1.0]).unwrap();
        for (a, b) in [(0, 1), (1, 2), (0, 2)] {
            close(entanglement(&mut w, a, b).unwrap(), 2.0 / 3.0, "W pair");
        }
        for q in 0..3 {
            close(
                entanglement_with_rest(&mut w, q).unwrap(),
                2.0 * 2f64.sqrt() / 3.0,
                "W with rest",
            );
        }
    }

    #[test]
    fn noise_wears_entanglement_down_as_werner_states_do() {
        // Forgetting a share `x` of one qubit of a Bell pair gives the Werner state with
        // p = 1 − x, whose concurrence is max(0, (3p − 1) / 2).
        for x in [0.0, 0.2, 0.5, 2.0 / 3.0, 0.9] {
            let mut s = mixed(3, |c| {
                c.h(0).unwrap().cx(0, 2).unwrap().h(1).unwrap();
            });
            s.depolarize(0, x).unwrap();
            let p = 1.0 - x;
            close(
                entanglement(&mut s, 0, 2).unwrap(),
                ((3.0 * p - 1.0) / 2.0).max(0.0),
                "Werner",
            );
            close(entanglement(&mut s, 0, 1).unwrap(), 0.0, "unrelated");
        }
    }

    #[test]
    fn a_controlled_turn_entangles_and_two_cancel() {
        let mut s = pure(2, |c| {
            c.h(0).unwrap();
        });
        rotate_if(&mut s, Rotation::Y, &[0], 1, 1.0).unwrap();
        let once = entanglement(&mut s, 0, 1).unwrap();
        assert!(once > 0.1, "{once}");
        rotate_if(&mut s, Rotation::Y, &[0], 1, -1.0).unwrap();
        close(entanglement(&mut s, 0, 1).unwrap(), 0.0, "undone");
    }

    #[test]
    fn refusals() {
        let mut s = pure(2, |c| {
            c.h(0).unwrap();
        });
        assert_eq!(
            entanglement(&mut s, 0, 0),
            Err(RegisterError::RepeatedQubit { qubit: 0 })
        );
        assert_eq!(
            entanglement(&mut s, 0, 2),
            Err(RegisterError::QubitOutOfRange {
                qubit: 2,
                num_qubits: 2
            })
        );
        assert!(entanglement_with_rest(&mut s, 2).is_err());
        let mut m = mixed(2, |c| {
            c.h(0).unwrap();
        });
        let error = entanglement_with_rest(&mut m, 0).unwrap_err();
        assert_eq!(error, RegisterError::NeedsPureState);
        assert!(error.to_string().contains("pure session"));
    }
}
