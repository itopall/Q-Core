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
