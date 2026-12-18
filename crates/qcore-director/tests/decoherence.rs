//! Decoherence on intent decisions (M26, `docs/game-noise.md` D5 and D7).

use qcore_director::{
    decide_intent, decide_intent_with_decoherence, decide_pack, decide_pack_with_decoherence,
    event_pattern, intent_circuit, intent_circuit_with_decoherence, intent_distribution,
    intent_distribution_with_decoherence, pack_distribution, pack_distribution_with_decoherence,
    Director, DirectorError, Disposition, Event, EventKind, Intent, ReplayError, INTENT_QUBITS,
};
use qcore_rt::Session;

const STRENGTHS: [f64; 3] = [0.25, 0.5, 1.0];

fn scout() -> (Disposition, Vec<Event>) {
    (
        Disposition::new([0.4, 0.3, 0.2, 0.1]).unwrap(),
        vec![
            Event::new(EventKind::NoiseHeard, 0.8).unwrap(),
            Event::new(EventKind::AllyDown, 0.5).unwrap(),
        ],
    )
}

fn trio() -> (Vec<Disposition>, Vec<Vec<Event>>) {
    let (disp, events) = scout();
    (
        vec![
            disp,
            Disposition::default(),
            Disposition::new([0.1, 0.2, 0.6, 0.1]).unwrap(),
        ],
        vec![
            events,
            vec![Event::new(EventKind::Damaged, 0.7).unwrap()],
            vec![Event::new(EventKind::PlayerNear, 0.9).unwrap()],
        ],
    )
}

/// Intent distribution from the disposition and events by dense `Ry`
/// rotations, sharing no code with the crate.
fn closed_form_intent(weights: [f64; 4], events: &[Event]) -> [f64; 4] {
    let sum: f64 = weights.iter().sum();
    let mut amps = weights.map(|w| (w / sum).sqrt());
    for event in events {
        for &(qubit, angle) in event_pattern(event.kind) {
            let theta = angle * event.magnitude;
            let (c, s) = ((0.5 * theta).cos(), (0.5 * theta).sin());
            let bit = 1usize << qubit;
            for i in 0..4 {
                if i & bit == 0 {
                    let (a0, a1) = (amps[i], amps[i | bit]);
                    amps[i] = c * a0 - s * a1;
                    amps[i | bit] = s * a0 + c * a1;
                }
            }
        }
    }
    amps.map(|a| a * a)
}

/// The depolarizing channel's measured distribution, `(1 - d) * P + d / 4`.
fn depolarized(p: [f64; 4], d: f64) -> [f64; 4] {
    p.map(|x| (1.0 - d) * x + d / 4.0)
}

/// Closed form of the copying coupling over the members' own distributions.
fn closed_form_pack(own: &[[f64; 4]], strength: f64) -> Vec<f64> {
    let members = own.len();
    (0..1usize << (INTENT_QUBITS * members))
        .map(|idx| {
            let leader = idx & 0b11;
            let mut p = own[0][leader];
            for (member, dist) in own.iter().enumerate().skip(1) {
                let f = (idx >> (INTENT_QUBITS * member)) & 0b11;
                let copy = if f == leader { strength } else { 0.0 };
                p *= (1.0 - strength) * dist[f] + copy;
            }
            p
        })
        .collect()
}

fn assert_close(got: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{ctx}: index {i} got {g}, expected {e}"
        );
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn probabilities_of(circuit: &qcore_ir::Circuit) -> Vec<f64> {
    let mut session = Session::new(circuit.num_qubits(), 0).unwrap();
    session.apply(circuit).unwrap();
    session.probabilities().unwrap()
}

#[test]
fn zero_decoherence_keeps_the_recorded_results_bit_for_bit() {
    // Recorded with qcore-director 0.17.0 at origin/main bb70155, before decoherence.
    use Intent::{Ambush as A, Chase as C, Flee as F, Patrol as P};
    const SINGLE: [Intent; 16] = [C, F, F, F, C, C, P, F, A, C, F, F, A, C, P, C];
    const PACK: [[Intent; 3]; 12] = [
        [C, C, A],
        [F, F, C],
        [F, F, F],
        [A, A, F],
        [P, P, A],
        [C, F, C],
        [F, F, C],
        [A, F, A],
        [A, A, A],
        [F, F, F],
        [P, P, P],
        [A, A, A],
    ];
    const INTENT_BITS: [u64; 4] = [
        4594759748646937434,
        4598438629054318113,
        4598473133908420130,
        4599321631122260507,
    ];
    const PACK_BITS_HEAD: [u64; 8] = [
        4589862132578641563,
        4559444725815858607,
        4559490366686078190,
        4560612705911280055,
        4560319484182154971,
        4568392713513833387,
        4540509048441374396,
        4541460518914977533,
    ];

    let (disp, events) = scout();
    let (disps, evs) = trio();

    // The zero-strength circuit is today's circuit, op for op.
    assert_eq!(
        intent_circuit_with_decoherence(&disp, &events, 0.0)
            .unwrap()
            .ops(),
        intent_circuit(&disp, &events).unwrap().ops()
    );
    assert_eq!(
        bits(&intent_distribution_with_decoherence(&disp, &events, 0.0).unwrap()),
        INTENT_BITS
    );
    assert_eq!(
        bits(&intent_distribution(&disp, &events).unwrap()),
        INTENT_BITS
    );

    for (counter, &expected) in SINGLE.iter().enumerate() {
        let c = counter as u64;
        assert_eq!(
            decide_intent(2026, "enemy:pinned", c, &disp, &events).unwrap(),
            expected
        );
        assert_eq!(
            decide_intent_with_decoherence(2026, "enemy:pinned", c, &disp, &events, 0.0).unwrap(),
            expected,
            "counter {counter}"
        );
    }

    for strength in [0.0, 0.6, 1.0] {
        let plain = pack_distribution(&disps, &evs, strength).unwrap();
        let zero = pack_distribution_with_decoherence(&disps, &evs, &[0.0; 3], strength).unwrap();
        assert_eq!(bits(&zero), bits(&plain), "strength {strength}");
    }
    let zero = pack_distribution_with_decoherence(&disps, &evs, &[0.0, -0.0, 0.0], 0.6).unwrap();
    assert_eq!(bits(&zero[..8]), PACK_BITS_HEAD);

    for (counter, expected) in PACK.iter().enumerate() {
        let c = counter as u64;
        assert_eq!(
            decide_pack(2026, "pack:pinned", c, &disps, &evs, 0.6).unwrap(),
            expected.to_vec()
        );
        assert_eq!(
            decide_pack_with_decoherence(2026, "pack:pinned", c, &disps, &evs, &[0.0; 3], 0.6)
                .unwrap(),
            expected.to_vec(),
            "counter {counter}"
        );
    }

    // A director whose keys are set to 0 decides exactly as one that never set them.
    let mut plain = Director::new(2026);
    let mut zeroed = Director::new(2026);
    for (i, key) in ["a", "b", "c"].iter().enumerate() {
        plain.set_disposition(key, disps[i]).unwrap();
        zeroed.set_disposition(key, disps[i]).unwrap();
        zeroed.set_decoherence(key, 0.0).unwrap();
    }
    for turn in 0..20 {
        for (i, key) in ["a", "b", "c"].iter().enumerate() {
            for &event in &evs[i] {
                plain.push_event(key, event).unwrap();
                zeroed.push_event(key, event).unwrap();
            }
        }
        assert_eq!(
            plain.intent_distribution("a").unwrap().map(f64::to_bits),
            zeroed.intent_distribution("a").unwrap().map(f64::to_bits)
        );
        if turn % 2 == 0 {
            assert_eq!(plain.decide("a").unwrap(), zeroed.decide("a").unwrap());
        }
        assert_eq!(
            plain.decide_pack("pack", &["a", "b", "c"], 0.6).unwrap(),
            zeroed.decide_pack("pack", &["a", "b", "c"], 0.6).unwrap()
        );
    }
}

#[test]
fn decohered_intent_distribution_matches_the_analytic_mixture() {
    let cases = [
        (Disposition::default(), vec![]),
        scout(),
        (
            Disposition::new([0.0, 0.0, 1.0, 0.0]).unwrap(),
            vec![Event::new(EventKind::PlayerNear, 2.0).unwrap()],
        ),
    ];
    for (disp, events) in &cases {
        let p = closed_form_intent(*disp.weights(), events);
        for d in STRENGTHS {
            let expected = depolarized(p, d);
            let got = intent_distribution_with_decoherence(disp, events, d).unwrap();
            assert_close(&got, &expected, 1e-12, &format!("distribution d={d}"));

            // The decision draws from exactly this distribution.
            let circuit = intent_circuit_with_decoherence(disp, events, d).unwrap();
            assert_eq!(circuit.num_qubits(), INTENT_QUBITS);
            assert_close(
                &probabilities_of(&circuit),
                &expected,
                1e-12,
                &format!("prepared d={d}"),
            );
        }
    }

    // At full strength the intent ignores disposition and events.
    let (disp, events) = scout();
    assert_eq!(
        intent_distribution_with_decoherence(&disp, &events, 1.0).unwrap(),
        [0.25; 4]
    );

    // The director returns the distribution its decision draws from.
    let mut dir = Director::new(5);
    dir.set_disposition("orc", disp).unwrap();
    for &event in &events {
        dir.push_event("orc", event).unwrap();
    }
    assert_eq!(dir.decoherence("orc"), 0.0);
    dir.set_decoherence("orc", 0.5).unwrap();
    assert_eq!(dir.decoherence("orc"), 0.5);
    assert_close(
        &dir.intent_distribution("orc").unwrap(),
        &depolarized(closed_form_intent(*disp.weights(), &events), 0.5),
        1e-12,
        "director",
    );
}

#[test]
fn decohered_pack_distribution_matches_the_analytic_coupling() {
    let (disps, evs) = trio();
    let own: Vec<[f64; 4]> = disps
        .iter()
        .zip(&evs)
        .map(|(d, e)| closed_form_intent(*d.weights(), e))
        .collect();
    let mut decoherence_sets: Vec<[f64; 3]> = STRENGTHS.iter().map(|&d| [d; 3]).collect();
    decoherence_sets.extend([[0.25, 0.0, 1.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.0]]);

    for ds in &decoherence_sets {
        let mixed: Vec<[f64; 4]> = own
            .iter()
            .zip(ds)
            .map(|(&p, &d)| depolarized(p, d))
            .collect();
        for strength in [0.0, 0.4, 0.6, 1.0] {
            let got = pack_distribution_with_decoherence(&disps, &evs, ds, strength).unwrap();
            assert_close(
                &got,
                &closed_form_pack(&mixed, strength),
                1e-12,
                &format!("decoherences {ds:?} strength {strength}"),
            );
        }
    }

    // A one-member pack is a single decision at every coupling strength.
    let (disp, events) = scout();
    for d in STRENGTHS {
        for counter in 0..32 {
            let solo =
                decide_intent_with_decoherence(9, "solo", counter, &disp, &events, d).unwrap();
            for strength in [0.0, 0.7] {
                let pack = decide_pack_with_decoherence(
                    9,
                    "solo",
                    counter,
                    &[disp],
                    std::slice::from_ref(&events),
                    &[d],
                    strength,
                )
                .unwrap();
                assert_eq!(pack, vec![solo], "d={d} counter={counter}");
            }
        }
    }
}

#[test]
fn decohered_decisions_follow_the_mixture_within_five_sigma() {
    let disp = Disposition::new([0.9, 0.05, 0.03, 0.02]).unwrap();
    let events = [Event::new(EventKind::PlayerNear, 1.0).unwrap()];
    let d = 0.5;
    let exact = intent_distribution_with_decoherence(&disp, &events, d).unwrap();
    const N: usize = 20_000;
    let mut counts = [0usize; 4];
    for counter in 0..N as u64 {
        let intent =
            decide_intent_with_decoherence(77, "enemy:storm", counter, &disp, &events, d).unwrap();
        counts[intent.index()] += 1;
    }
    for i in 0..4 {
        let freq = counts[i] as f64 / N as f64;
        let sigma = (exact[i] * (1.0 - exact[i]) / N as f64).sqrt();
        assert!(
            (freq - exact[i]).abs() <= 5.0 * sigma,
            "intent {i}: frequency {freq}, exact {}",
            exact[i]
        );
    }
}

/// Runs a director script with decoherence, singles and packs; returns its log.
fn storm_run(run_seed: u64) -> String {
    let (disps, evs) = trio();
    let mut dir = Director::new(run_seed);
    for (i, key) in ["guard_a", "guard_b", "brute"].iter().enumerate() {
        dir.set_disposition(key, disps[i]).unwrap();
    }
    dir.set_decoherence("guard_a", 0.4).unwrap();
    dir.set_decoherence("brute", 1.0).unwrap();
    for turn in 0..12 {
        for (i, key) in ["guard_a", "guard_b", "brute"].iter().enumerate() {
            for &event in &evs[i] {
                dir.push_event(key, event).unwrap();
            }
        }
        if turn == 6 {
            dir.set_decoherence("guard_b", 0.25).unwrap();
            dir.set_decoherence("brute", 0.0).unwrap();
        }
        dir.decide("guard_a").unwrap();
        dir.decide("brute").unwrap();
        dir.decide_pack("pack", &["guard_a", "guard_b", "brute"], 0.6)
            .unwrap();
        dir.decide_pack("pair", &["guard_b", "guard_a"], 0.0)
            .unwrap();
    }
    dir.log()
}

#[test]
fn decisions_do_not_depend_on_the_thread_count() {
    let serial = storm_run(31);
    for threads in [1, 2, 8] {
        let pooled = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| storm_run(31));
        assert_eq!(pooled, serial, "{threads} threads");
    }
    // Several directors deciding at once on separate threads agree with a lone run.
    let logs: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4).map(|_| scope.spawn(|| storm_run(31))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for log in logs {
        assert_eq!(log, serial);
    }
}

#[test]
fn a_log_with_decoherence_replays_and_round_trips() {
    let text = storm_run(2026);
    assert!(text.contains("\ndecoherence guard_a 0.4\n"));
    assert!(text.contains("\ndecoherence brute 0\n"));
    let report = Director::replay(&text).expect("log with decoherence must replay");
    assert_eq!(report.lines, text.lines().count());
    assert_eq!(report.decisions, 12 * 4);
    let (dir, _) = Director::from_log(&text).unwrap();
    assert_eq!(dir.log(), text);
    assert_eq!(dir.decoherence("guard_a"), 0.4);
    assert_eq!(dir.decoherence("guard_b"), 0.25);
    assert_eq!(dir.decoherence("brute"), 0.0);
}

fn first_line_index(text: &str, prefix: &str) -> usize {
    text.lines()
        .position(|line| line.starts_with(prefix))
        .expect("line present")
}

fn replace_line(text: &str, index: usize, new_line: &str) -> String {
    let mut lines: Vec<&str> = text.lines().collect();
    lines[index] = new_line;
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

#[test]
fn a_tampered_decoherence_line_or_decision_is_rejected_at_its_line() {
    let text = storm_run(2026);
    let idx = first_line_index(&text, "decoherence guard_a ");
    let line = idx + 1;

    for (bad, expected) in [
        (
            "decoherence guard_a 1.5",
            ReplayError::Director {
                line,
                error: DirectorError::InvalidDecoherence { value: 1.5 },
            },
        ),
        (
            "decoherence guard_a -0.25",
            ReplayError::Director {
                line,
                error: DirectorError::InvalidDecoherence { value: -0.25 },
            },
        ),
        (
            "decoherence guard#a 0.4",
            ReplayError::Director {
                line,
                error: DirectorError::InvalidKey {
                    key: "guard#a".to_owned(),
                },
            },
        ),
    ] {
        assert_eq!(
            Director::replay(&replace_line(&text, idx, bad)),
            Err(expected),
            "{bad}"
        );
    }
    for bad in [
        "decoherence guard_a NaN",
        "decoherence guard_a inf",
        "decoherence guard_a abc",
        "decoherence guard_a",
        "decoherence guard_a 0.4 extra",
    ] {
        match Director::replay(&replace_line(&text, idx, bad)) {
            Err(ReplayError::Malformed { line: l, .. }) => assert_eq!(l, line, "{bad}"),
            other => panic!("{bad}: expected Malformed at line {line}, got {other:?}"),
        }
    }

    // An in-range tampered strength replays until the first decision it
    // changes, and is rejected there. Locate that decision independently by
    // replaying ever longer prefixes of the tampered log.
    let tampered = replace_line(&text, idx, "decoherence guard_a 0");
    let honest: Vec<&str> = text.lines().collect();
    let tampered_lines: Vec<&str> = tampered.lines().collect();
    let end = ((idx + 1)..tampered_lines.len())
        .find(|&end| {
            let mut prefix = tampered_lines[..=end].join("\n");
            prefix.push('\n');
            Director::replay(&prefix).is_err()
        })
        .expect("strength 0.4 to 0 must change at least one decision");
    let kind = honest[end].split(' ').next().unwrap();
    assert!(matches!(kind, "decide" | "pack"), "{}", honest[end]);
    match Director::replay(&tampered) {
        Err(ReplayError::Mismatch { line: l, .. }) => assert_eq!(l, end + 1),
        other => panic!("expected Mismatch at line {}, got {other:?}", end + 1),
    }

    // A tampered decision after decoherence is rejected at that decision.
    let d_idx = first_line_index(&text, "decide brute ");
    let (head, logged) = honest[d_idx].rsplit_once(' ').unwrap();
    let other = if logged == "Patrol" {
        "Chase"
    } else {
        "Patrol"
    };
    let fake = format!("{head} {other}");
    match Director::replay(&replace_line(&text, d_idx, &fake)) {
        Err(ReplayError::Mismatch { line: l, .. }) => assert_eq!(l, d_idx + 1),
        other => panic!("expected Mismatch at line {}, got {other:?}", d_idx + 1),
    }
}

#[test]
fn regrouping_keeps_a_log_with_decoherence_valid() {
    let mut dir = Director::new(4242);
    let d_a = Disposition::new([0.6, 0.2, 0.1, 0.1]).unwrap();
    let d_b = Disposition::new([0.1, 0.5, 0.3, 0.1]).unwrap();
    dir.set_disposition("alpha", d_a).unwrap();
    dir.set_decoherence("beta", 0.5).unwrap();
    dir.set_disposition("beta", d_b).unwrap();
    dir.set_decoherence("alpha", 0.3).unwrap();
    for turn in 0..8 {
        dir.push_event("alpha", Event::new(EventKind::PlayerNear, 0.9).unwrap())
            .unwrap();
        dir.decide("beta").unwrap();
        if turn == 3 {
            dir.set_decoherence("alpha", 0.9).unwrap();
        }
        dir.decide("alpha").unwrap();
        dir.push_event("beta", Event::new(EventKind::Damaged, 0.6).unwrap())
            .unwrap();
    }
    let interleaved = dir.log();
    let report = Director::replay(&interleaved).unwrap();

    let lines: Vec<&str> = interleaved.lines().collect();
    let mut regrouped: Vec<&str> = lines[..3].to_vec();
    for key in ["beta", "alpha"] {
        regrouped.extend(
            lines[3..]
                .iter()
                .filter(|line| line.split(' ').nth(1) == Some(key)),
        );
    }
    let mut text = regrouped.join("\n");
    text.push('\n');
    assert_ne!(text, interleaved);
    assert_eq!(Director::replay(&text), Ok(report));
}

#[test]
fn invalid_decoherence_is_an_error_and_changes_nothing() {
    let mut dir = Director::new(1);
    dir.set_decoherence("orc", 0.3).unwrap();
    let before = dir.log();
    for bad in [
        -0.1,
        1.000_000_1,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        match dir.set_decoherence("orc", bad) {
            Err(DirectorError::InvalidDecoherence { value }) => {
                assert!(value.to_bits() == bad.to_bits(), "{bad}")
            }
            other => panic!("{bad}: {other:?}"),
        }
    }
    assert_eq!(
        dir.set_decoherence("bad key", 0.5),
        Err(DirectorError::InvalidKey {
            key: "bad key".to_owned()
        })
    );
    assert_eq!(dir.log(), before);
    assert_eq!(dir.decoherence("orc"), 0.3);

    // Negative zero is zero: accepted, logged and replayed as `-0`.
    dir.set_decoherence("elf", -0.0).unwrap();
    assert!(dir.log().ends_with("decoherence elf -0\n"));
    assert!(Director::replay(&dir.log()).is_ok());

    let (disp, events) = scout();
    let (disps, evs) = trio();
    for bad in [-0.5, 2.0, f64::NAN] {
        assert!(matches!(
            intent_distribution_with_decoherence(&disp, &events, bad),
            Err(DirectorError::InvalidDecoherence { .. })
        ));
        assert!(matches!(
            intent_circuit_with_decoherence(&disp, &events, bad),
            Err(DirectorError::InvalidDecoherence { .. })
        ));
        assert!(matches!(
            decide_intent_with_decoherence(1, "k", 0, &disp, &events, bad),
            Err(DirectorError::InvalidDecoherence { .. })
        ));
        assert!(matches!(
            pack_distribution_with_decoherence(&disps, &evs, &[0.0, bad, 0.0], 0.5),
            Err(DirectorError::InvalidDecoherence { .. })
        ));
    }
    assert_eq!(
        decide_pack_with_decoherence(1, "p", 0, &disps, &evs, &[0.1, 0.2], 0.5),
        Err(DirectorError::DecoherenceLengthMismatch {
            dispositions: 3,
            decoherences: 2
        })
    );
    // Pack inputs are checked before the strengths, as for packs without decoherence.
    assert_eq!(
        pack_distribution_with_decoherence(&disps, &evs[..2], &[0.1; 3], 0.5),
        Err(DirectorError::PackLengthMismatch {
            dispositions: 3,
            events: 2
        })
    );
}
