use std::error::Error;

use qcore_director::{
    decide_intent, decide_pack, event_pattern, intent_circuit, intent_distribution, pack_circuit,
    pack_distribution, DirectorError, Disposition, Event, EventKind, Intent, INTENT_QUBITS,
    MAX_EVENT_MAGNITUDE, MAX_PACK_MEMBERS,
};
use qcore_ir::{Gate, Op};
use qcore_sim::SimError;

fn apply_ry_to_state(amps: &mut [f64], qubit: usize, theta: f64) {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    let bit = 1usize << qubit;
    for i in 0..amps.len() {
        if (i & bit) == 0 {
            let j = i | bit;
            let a0 = amps[i];
            let a1 = amps[j];
            amps[i] = c * a0 - s * a1;
            amps[j] = s * a0 + c * a1;
        }
    }
}

fn closed_form_intent_amplitudes(weights: [f64; 4], events: &[Event]) -> [f64; 4] {
    let sum: f64 = weights.iter().sum();
    let mut amps = weights.map(|w| (w / sum).sqrt());
    for event in events {
        for &(qubit, angle) in event_pattern(event.kind) {
            apply_ry_to_state(&mut amps, qubit, angle * event.magnitude);
        }
    }
    amps
}

fn closed_form_intent_distribution(weights: [f64; 4], events: &[Event]) -> [f64; 4] {
    let amps = closed_form_intent_amplitudes(weights, events);
    amps.map(|a| a * a)
}

/// Closed form of the copy-mixture coupling: the leader draws from its own
/// distribution and each follower `j` draws from
/// `(1 - strength) * P_j + strength * [f == l]` given the leader's intent `l`.
fn closed_form_pack(own: &[[f64; 4]], strength: f64) -> Vec<f64> {
    let members = own.len();
    let mut probs = vec![0.0_f64; 1 << (INTENT_QUBITS * members)];
    for (idx, slot) in probs.iter_mut().enumerate() {
        let leader = idx & 0b11;
        let mut p = own[0][leader];
        for (member, dist) in own.iter().enumerate().skip(1) {
            let f = (idx >> (INTENT_QUBITS * member)) & 0b11;
            let copy = if f == leader { strength } else { 0.0 };
            p *= (1.0 - strength) * dist[f] + copy;
        }
        *slot = p;
    }
    probs
}

fn all_agree(probs: &[f64], members: usize) -> f64 {
    (0..4usize)
        .map(|intent| {
            let idx = (0..members).fold(0, |acc, m| acc | (intent << (INTENT_QUBITS * m)));
            probs[idx]
        })
        .sum()
}

fn assert_probs_close(got: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() < tol,
            "{ctx}: index {i} got {g}, expected {e}, diff {}",
            (g - e).abs()
        );
    }
}

#[test]
fn intent_and_event_kind_conversions() {
    let intents = [
        (0, Intent::Patrol),
        (1, Intent::Chase),
        (2, Intent::Flee),
        (3, Intent::Ambush),
    ];
    for (idx, intent) in intents {
        assert_eq!(intent.index(), idx);
        assert_eq!(Intent::from_index(idx), Some(intent));
    }
    assert_eq!(Intent::from_index(4), None);
    assert_eq!(Intent::from_index(usize::MAX), None);

    let kinds = [
        ("NoiseHeard", EventKind::NoiseHeard),
        ("PlayerNear", EventKind::PlayerNear),
        ("Damaged", EventKind::Damaged),
        ("AllyDown", EventKind::AllyDown),
        ("PlayerGone", EventKind::PlayerGone),
    ];
    for (name, kind) in kinds {
        assert_eq!(kind.as_str(), name);
        assert_eq!(kind.to_string(), name);
        assert_eq!(name.parse::<EventKind>(), Ok(kind));
    }
    assert_eq!(
        "Unknown".parse::<EventKind>(),
        Err(DirectorError::UnknownEventKind {
            name: "Unknown".to_owned(),
        })
    );
    assert_eq!(
        "noiseheard".parse::<EventKind>(),
        Err(DirectorError::UnknownEventKind {
            name: "noiseheard".to_owned(),
        })
    );
}

#[test]
fn event_pattern_invariants_and_pinned_closed_form() {
    // All event angles stay within |angle| <= 1.2 and target qubits 0 or 1.
    let all_kinds = [
        EventKind::NoiseHeard,
        EventKind::PlayerNear,
        EventKind::Damaged,
        EventKind::AllyDown,
        EventKind::PlayerGone,
    ];
    for kind in all_kinds {
        let pattern = event_pattern(kind);
        assert!(
            !pattern.is_empty(),
            "{kind} must have at least one rotation"
        );
        for &(qubit, angle) in pattern {
            assert!(qubit < INTENT_QUBITS, "{kind} qubit {qubit} out of range");
            assert!(
                angle.is_finite() && angle.abs() <= 1.2,
                "{kind} angle {angle} exceeds bound 1.2"
            );
        }
    }

    // PlayerGone is the exact inverse of PlayerNear (same qubits, opposite angles).
    let near = event_pattern(EventKind::PlayerNear);
    let gone = event_pattern(EventKind::PlayerGone);
    assert_eq!(near.len(), gone.len());
    for (&(qn, an), &(qg, ag)) in near.iter().zip(gone) {
        assert_eq!(qn, qg);
        assert!((an + ag).abs() < 1e-15);
    }

    // Independent pinned-angle closed-form check for each event kind so that
    // mutating any single angle in the event table fails this test.
    let pinned_angles: [(EventKind, &[(usize, f64)]); 5] = [
        (EventKind::NoiseHeard, &[(0, 0.45), (1, 0.25)]),
        (EventKind::PlayerNear, &[(0, 0.90), (1, -0.35)]),
        (EventKind::Damaged, &[(0, -0.50), (1, 0.90)]),
        (EventKind::AllyDown, &[(1, 0.75)]),
        (EventKind::PlayerGone, &[(0, -0.90), (1, 0.35)]),
    ];
    let default_disp = Disposition::default();
    let base_w = *default_disp.weights();
    for (kind, expected_rotations) in pinned_angles {
        let event = Event::new(kind, 1.0).expect("valid event");
        let got = intent_distribution(&default_disp, &[event]).expect("distribution");

        let sum: f64 = base_w.iter().sum();
        let mut amps = base_w.map(|w| (w / sum).sqrt());
        for &(q, theta) in expected_rotations {
            apply_ry_to_state(&mut amps, q, theta);
        }
        let expected = amps.map(|a| a * a);
        assert_probs_close(&got, &expected, 1e-12, kind.as_str());
    }
}

#[test]
fn intent_distribution_matches_independent_closed_form() {
    let dispositions = [
        Disposition::default(),
        Disposition::new([1.0, 2.0, 3.0, 4.0]).expect("valid"),
        Disposition::new([0.0, 5.0, 1.0, 2.0]).expect("valid"),
        Disposition::new([0.8, 0.05, 0.1, 0.05]).expect("valid"),
    ];

    let event_lists: [Vec<Event>; 6] = [
        vec![],
        vec![Event::new(EventKind::NoiseHeard, 0.0).expect("valid")],
        vec![Event::new(EventKind::PlayerNear, 1.0).expect("valid")],
        vec![
            Event::new(EventKind::NoiseHeard, 0.75).expect("valid"),
            Event::new(EventKind::Damaged, 1.4).expect("valid"),
        ],
        vec![
            Event::new(EventKind::AllyDown, 0.6).expect("valid"),
            Event::new(EventKind::PlayerNear, 1.8).expect("valid"),
            Event::new(EventKind::Damaged, 0.4).expect("valid"),
        ],
        vec![
            Event::new(EventKind::NoiseHeard, MAX_EVENT_MAGNITUDE).expect("valid"),
            Event::new(EventKind::PlayerGone, 2.25).expect("valid"),
        ],
    ];

    for (d_idx, disp) in dispositions.iter().enumerate() {
        for (e_idx, events) in event_lists.iter().enumerate() {
            let circuit = intent_circuit(disp, events).expect("circuit");
            assert_eq!(circuit.num_qubits(), INTENT_QUBITS);
            assert_eq!(circuit.num_clbits(), 0);
            for op in circuit.ops() {
                assert!(
                    matches!(
                        op,
                        Op::Gate {
                            gate: Gate::Ry(_),
                            ..
                        } | Op::Cx { .. }
                    ),
                    "unexpected op in intent circuit: {op:?}"
                );
            }

            let got = intent_distribution(disp, events).expect("distribution");
            let expected = closed_form_intent_distribution(*disp.weights(), events);
            assert_probs_close(
                &got,
                &expected,
                1e-12,
                &format!("disp={d_idx}, events={e_idx}"),
            );
        }
    }
}

#[test]
fn intent_no_events_cancellation_and_commutativity() {
    let dispositions = [
        Disposition::default(),
        Disposition::new([2.0, 5.0, 1.0, 3.0]).expect("valid"),
        Disposition::new([0.1, 0.2, 0.3, 0.4]).expect("valid"),
    ];

    // No events returns the normalized weights.
    for disp in dispositions {
        let got = intent_distribution(&disp, &[]).expect("distribution");
        let w = *disp.weights();
        let sum: f64 = w.iter().sum();
        let expected = w.map(|x| x / sum);
        assert_probs_close(&got, &expected, 1e-12, "no events");
    }

    // PlayerNear(m) followed by PlayerGone(m) restores base distribution.
    for disp in dispositions {
        let base = intent_distribution(&disp, &[]).expect("base");
        for m in [0.0, 0.35, 1.0, 2.5, MAX_EVENT_MAGNITUDE] {
            let events = [
                Event::new(EventKind::PlayerNear, m).expect("valid"),
                Event::new(EventKind::PlayerGone, m).expect("valid"),
            ];
            let got = intent_distribution(&disp, &events).expect("cancelled");
            assert_probs_close(&got, &base, 1e-12, &format!("cancel m={m}"));
        }
    }

    // Shuffling an event list leaves the distribution unchanged (all events commute).
    let disp = Disposition::new([0.4, 0.25, 0.2, 0.15]).expect("valid");
    let e0 = Event::new(EventKind::NoiseHeard, 0.7).expect("valid");
    let e1 = Event::new(EventKind::PlayerNear, 1.3).expect("valid");
    let e2 = Event::new(EventKind::Damaged, 0.9).expect("valid");
    let e3 = Event::new(EventKind::AllyDown, 1.1).expect("valid");
    let e4 = Event::new(EventKind::PlayerGone, 0.5).expect("valid");

    let reference = intent_distribution(&disp, &[e0, e1, e2, e3, e4]).expect("ref");
    let permutations = [
        [e4, e3, e2, e1, e0],
        [e2, e0, e4, e1, e3],
        [e1, e3, e0, e4, e2],
        [e3, e2, e1, e4, e0],
    ];
    for (p_idx, perm) in permutations.iter().enumerate() {
        let got = intent_distribution(&disp, perm).expect("perm");
        assert_probs_close(&got, &reference, 1e-12, &format!("permutation {p_idx}"));
    }
}

#[test]
fn event_acceptance_directions_on_default_disposition() {
    let disp = Disposition::default();
    assert_eq!(*disp.weights(), [0.55, 0.15, 0.15, 0.15]);

    let base = intent_distribution(&disp, &[]).expect("base");
    let noise = intent_distribution(&disp, &[Event::new(EventKind::NoiseHeard, 1.0).unwrap()])
        .expect("noise");
    let near = intent_distribution(&disp, &[Event::new(EventKind::PlayerNear, 1.0).unwrap()])
        .expect("near");
    let damaged =
        intent_distribution(&disp, &[Event::new(EventKind::Damaged, 1.0).unwrap()]).expect("dmg");
    let ally_down =
        intent_distribution(&disp, &[Event::new(EventKind::AllyDown, 1.0).unwrap()]).expect("ally");
    let near_then_gone = intent_distribution(
        &disp,
        &[
            Event::new(EventKind::PlayerNear, 1.0).unwrap(),
            Event::new(EventKind::PlayerGone, 1.0).unwrap(),
        ],
    )
    .expect("near+gone");

    let p = Intent::Patrol.index();
    let c = Intent::Chase.index();
    let f = Intent::Flee.index();
    let a = Intent::Ambush.index();

    // NoiseHeard: P(Patrol) decreases and P(Chase) + P(Ambush) increases.
    assert!(noise[p] < base[p], "NoiseHeard must decrease P(Patrol)");
    assert!(
        noise[c] + noise[a] > base[c] + base[a],
        "NoiseHeard must increase P(Chase) + P(Ambush)"
    );

    // PlayerNear: P(Chase) increases, P(Patrol) decreases, and P(Chase) > after NoiseHeard(1.0).
    assert!(near[c] > base[c], "PlayerNear must increase P(Chase)");
    assert!(near[p] < base[p], "PlayerNear must decrease P(Patrol)");
    assert!(
        near[c] > noise[c],
        "PlayerNear must increase P(Chase) more than NoiseHeard"
    );

    // Damaged: P(Flee) increases and P(Chase) decreases.
    assert!(damaged[f] > base[f], "Damaged must increase P(Flee)");
    assert!(damaged[c] < base[c], "Damaged must decrease P(Chase)");

    // AllyDown: P(Flee) + P(Ambush) increases.
    assert!(
        ally_down[f] + ally_down[a] > base[f] + base[a],
        "AllyDown must increase P(Flee) + P(Ambush)"
    );

    // PlayerGone: inverse of PlayerNear.
    assert_probs_close(&near_then_gone, &base, 1e-12, "PlayerGone inverse");
}

#[test]
fn pack_distribution_matches_closed_form_across_strengths() {
    let dispositions = [
        Disposition::new([0.5, 0.25, 0.15, 0.10]).expect("valid"),
        Disposition::new([0.2, 0.4, 0.3, 0.1]).expect("valid"),
        Disposition::new([0.1, 0.1, 0.5, 0.3]).expect("valid"),
    ];
    let events = vec![
        vec![Event::new(EventKind::PlayerNear, 0.8).expect("valid")],
        vec![Event::new(EventKind::NoiseHeard, 0.6).expect("valid")],
        vec![Event::new(EventKind::Damaged, 0.5).expect("valid")],
    ];
    let own: Vec<[f64; 4]> = dispositions
        .iter()
        .zip(&events)
        .map(|(d, e)| intent_distribution(d, e).expect("member dist"))
        .collect();

    for members in 1..=3 {
        for strength in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let got = pack_distribution(&dispositions[..members], &events[..members], strength)
                .expect("pack distribution");
            let expected = closed_form_pack(&own[..members], strength);
            assert_probs_close(
                &got,
                &expected,
                1e-12,
                &format!("pack members={members} strength={strength}"),
            );
        }
    }

    // Strength 0 is the product of the members' own distributions.
    let got_s0 = pack_distribution(&dispositions, &events, 0.0).expect("pack s=0");
    for (idx, &got) in got_s0.iter().enumerate() {
        let expected = own[0][idx & 0b11] * own[1][(idx >> 2) & 0b11] * own[2][(idx >> 4) & 0b11];
        assert!((got - expected).abs() < 1e-12, "s=0 idx={idx}");
    }

    // Strength 1: every follower copies the leader, whose own distribution is kept.
    let got_s1 = pack_distribution(&dispositions, &events, 1.0).expect("pack s=1");
    assert!((all_agree(&got_s1, 3) - 1.0).abs() < 1e-12);
    for (intent, &p) in own[0].iter().enumerate() {
        let idx = intent | (intent << 2) | (intent << 4);
        assert!((got_s1[idx] - p).abs() < 1e-12, "s=1 intent={intent}");
    }
}

#[test]
fn pack_agreement_rises_monotonically_with_strength() {
    let disposition = Disposition::new([0.55, 0.25, 0.05, 0.15]).expect("valid");
    let near = Event::new(EventKind::PlayerNear, 0.9).expect("valid");
    for member_events in [vec![], vec![near]] {
        let own = intent_distribution(&disposition, &member_events).expect("own dist");
        for members in 2..=MAX_PACK_MEMBERS {
            let dispositions = vec![disposition; members];
            let events = vec![member_events.clone(); members];
            let mut previous = 0.0;
            for step in 0..=20 {
                let strength = f64::from(step) / 20.0;
                let probs =
                    pack_distribution(&dispositions, &events, strength).expect("pack distribution");
                let agree = all_agree(&probs, members);
                assert!(
                    agree > previous,
                    "members={members} strength={strength}: agreement {agree} did not rise above {previous}"
                );
                previous = agree;

                // Members with the same disposition and events keep their own mix.
                for member in 1..members {
                    let mut marginal = [0.0_f64; 4];
                    for (idx, &p) in probs.iter().enumerate() {
                        marginal[(idx >> (INTENT_QUBITS * member)) & 0b11] += p;
                    }
                    assert_probs_close(
                        &marginal,
                        &own,
                        1e-12,
                        &format!("marginal members={members} member={member} strength={strength}"),
                    );
                }
            }
            assert!(
                (previous - 1.0).abs() < 1e-12,
                "members={members}: s=1 must agree"
            );
        }
    }

    // Three guards that see the player, the case play-tested in M20.
    let dispositions = vec![disposition; 3];
    let events = vec![vec![near]; 3];
    let agree = |s: f64| all_agree(&pack_distribution(&dispositions, &events, s).unwrap(), 3);
    assert!((agree(0.0) - 0.3013).abs() < 1e-4);
    assert!((agree(0.5) - 0.5762).abs() < 1e-4);
    assert!((agree(0.8) - 0.8126).abs() < 1e-4);
}

#[test]
fn pack_of_four_members_runs_and_matches_closed_form() {
    assert_eq!(MAX_PACK_MEMBERS, 4);
    let dispositions = [
        Disposition::default(),
        Disposition::new([0.2, 0.5, 0.2, 0.1]).expect("valid"),
        Disposition::new([0.1, 0.2, 0.6, 0.1]).expect("valid"),
        Disposition::new([0.25, 0.25, 0.25, 0.25]).expect("valid"),
    ];
    let events = vec![
        vec![Event::new(EventKind::PlayerNear, 0.9).expect("valid")],
        vec![Event::new(EventKind::NoiseHeard, 0.4).expect("valid")],
        vec![Event::new(EventKind::Damaged, 0.7).expect("valid")],
        vec![Event::new(EventKind::AllyDown, 0.5).expect("valid")],
    ];

    let circuit = pack_circuit(&dispositions, &events, 0.6).expect("4-member pack circuit");
    assert_eq!(circuit.num_qubits(), 8);
    assert_eq!(circuit.num_clbits(), 0);

    let own: Vec<[f64; 4]> = dispositions
        .iter()
        .zip(&events)
        .map(|(d, e)| intent_distribution(d, e).expect("member dist"))
        .collect();
    for strength in [0.0, 0.6, 1.0] {
        let probs = pack_distribution(&dispositions, &events, strength).expect("4-member dist");
        assert_eq!(probs.len(), 256);
        let total: f64 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "probabilities must sum to 1");
        assert_probs_close(
            &probs,
            &closed_form_pack(&own, strength),
            1e-12,
            &format!("4-member strength={strength}"),
        );
    }

    let decided =
        decide_pack(2026, "pack:squad-4", 7, &dispositions, &events, 0.6).expect("decide 4-pack");
    assert_eq!(decided.len(), 4);
}

#[test]
fn strength_zero_pack_decisions_match_earlier_versions() {
    // Recorded with qcore-director 0.14.0 before the copy-mixture coupling
    // (origin/main 3be1547): strength 0 must keep giving the same decisions.
    const RECORDED: [[Intent; 3]; 16] = {
        use Intent::{Ambush as A, Chase as C, Flee as F, Patrol as P};
        [
            [C, P, F],
            [F, F, C],
            [F, P, F],
            [A, F, F],
            [P, P, A],
            [C, F, A],
            [F, F, A],
            [C, F, C],
            [A, F, C],
            [P, F, F],
            [P, P, A],
            [C, P, C],
            [A, F, C],
            [P, A, C],
            [A, A, A],
            [P, F, A],
        ]
    };
    let dispositions = [
        Disposition::new([0.4, 0.3, 0.2, 0.1]).expect("valid"),
        Disposition::default(),
        Disposition::new([0.1, 0.2, 0.6, 0.1]).expect("valid"),
    ];
    let events = vec![
        vec![Event::new(EventKind::NoiseHeard, 0.8).expect("valid")],
        vec![Event::new(EventKind::Damaged, 0.7).expect("valid")],
        vec![
            Event::new(EventKind::PlayerNear, 0.9).expect("valid"),
            Event::new(EventKind::AllyDown, 0.5).expect("valid"),
        ],
    ];
    // The strength-0 circuit is exactly the members' own intent circuits, side by side.
    let mut expected_ops = Vec::new();
    for (member, (d, e)) in dispositions.iter().zip(&events).enumerate() {
        let offset = INTENT_QUBITS * member;
        for op in intent_circuit(d, e).expect("intent circuit").ops() {
            expected_ops.push(match *op {
                Op::Gate { gate, target } => Op::Gate {
                    gate,
                    target: target + offset,
                },
                Op::Cx { control, target } => Op::Cx {
                    control: control + offset,
                    target: target + offset,
                },
                ref other => panic!("unexpected intent op {other:?}"),
            });
        }
    }
    let circuit = pack_circuit(&dispositions, &events, 0.0).expect("pack circuit");
    assert_eq!(circuit.ops(), expected_ops.as_slice());

    for (counter, expected) in RECORDED.iter().enumerate() {
        let got = decide_pack(
            2026,
            "pack:pinned",
            counter as u64,
            &dispositions,
            &events,
            0.0,
        )
        .expect("decide pack");
        assert_eq!(got, expected.to_vec(), "counter {counter}");
    }
}

#[test]
fn decide_pack_frequencies_within_five_sigma() {
    let disposition = Disposition::new([0.55, 0.25, 0.05, 0.15]).expect("valid");
    let near = Event::new(EventKind::PlayerNear, 0.9).expect("valid");
    let dispositions = vec![disposition; 3];
    let events = vec![vec![near]; 3];
    let exact = all_agree(
        &pack_distribution(&dispositions, &events, 0.5).expect("exact"),
        3,
    );

    const N: u64 = 20_000;
    let agreed = (0..N)
        .filter(|&counter| {
            let intents = decide_pack(7, "pack:stats", counter, &dispositions, &events, 0.5)
                .expect("decide pack");
            intents.iter().all(|&i| i == intents[0])
        })
        .count();
    let freq = agreed as f64 / N as f64;
    let sigma = (exact * (1.0 - exact) / N as f64).sqrt();
    assert!(
        (freq - exact).abs() <= 5.0 * sigma,
        "observed agreement {freq} differs from exact {exact} by more than 5 sigma"
    );
}

#[test]
fn decide_intent_and_decide_pack_determinism_and_order_independence() {
    let disp = Disposition::new([0.4, 0.3, 0.2, 0.1]).expect("valid");
    let events = vec![
        Event::new(EventKind::NoiseHeard, 0.8).expect("valid"),
        Event::new(EventKind::AllyDown, 0.5).expect("valid"),
    ];

    // Equal inputs produce equal intents.
    let first = decide_intent(42, "enemy:scout-1", 3, &disp, &events).expect("decide");
    let second = decide_intent(42, "enemy:scout-1", 3, &disp, &events).expect("decide");
    assert_eq!(first, second);

    // 1-member pack at strength 0 matches decide_intent identically.
    let solo_pack = decide_pack(
        42,
        "enemy:scout-1",
        3,
        &[disp],
        std::slice::from_ref(&events),
        0.0,
    )
    .expect("solo pack");
    assert_eq!(solo_pack, vec![first]);

    // A 1-member pack has no follower, so every strength matches decide_intent.
    for strength in [0.3, 1.0] {
        let solo = decide_pack(
            42,
            "enemy:scout-1",
            3,
            &[disp],
            std::slice::from_ref(&events),
            strength,
        )
        .expect("solo pack");
        assert_eq!(solo, vec![first], "solo pack strength={strength}");
    }

    // Deciding 100 keys forward and in reverse order gives identical results.
    let keys: Vec<String> = (0..100).map(|i| format!("enemy:unit-{i}")).collect();
    let forward: Vec<Intent> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| decide_intent(9001, k, i as u64, &disp, &events).expect("forward"))
        .collect();
    let mut reverse = vec![Intent::Patrol; 100];
    for (i, k) in keys.iter().enumerate().rev() {
        reverse[i] = decide_intent(9001, k, i as u64, &disp, &events).expect("reverse");
    }
    assert_eq!(forward, reverse);

    // Same forward vs reverse order check for decide_pack.
    let pack_disps = [disp, Disposition::default()];
    let pack_events = vec![events, vec![Event::new(EventKind::Damaged, 0.7).unwrap()]];
    let pack_keys: Vec<String> = (0..100).map(|i| format!("pack:alpha-{i}")).collect();
    let pack_forward: Vec<Vec<Intent>> = pack_keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            decide_pack(777, k, i as u64, &pack_disps, &pack_events, 0.65).expect("pack forward")
        })
        .collect();
    let mut pack_reverse: Vec<Vec<Intent>> = vec![Vec::new(); 100];
    for (i, k) in pack_keys.iter().enumerate().rev() {
        pack_reverse[i] =
            decide_pack(777, k, i as u64, &pack_disps, &pack_events, 0.65).expect("pack reverse");
    }
    assert_eq!(pack_forward, pack_reverse);
}

#[test]
fn decide_intent_frequencies_within_five_sigma() {
    let disp = Disposition::default();
    let events = [Event::new(EventKind::NoiseHeard, 1.0).expect("valid")];
    let exact = intent_distribution(&disp, &events).expect("exact dist");

    const N: usize = 20_000;
    let mut counts = [0usize; 4];
    for counter in 0..N as u64 {
        let intent = decide_intent(12345, "enemy:stats", counter, &disp, &events).expect("decide");
        counts[intent.index()] += 1;
    }

    for i in 0..4 {
        let p = exact[i];
        let freq = counts[i] as f64 / N as f64;
        let sigma = (p * (1.0 - p) / N as f64).sqrt();
        assert!(
            (freq - p).abs() <= 5.0 * sigma,
            "intent {i}: observed freq {freq} differs from exact {p} by more than 5 sigma ({})",
            5.0 * sigma
        );
    }
}

#[test]
fn intent_and_pack_error_cases() {
    // Disposition validation errors.
    assert_eq!(
        Disposition::new([-0.1, 1.0, 0.0, 0.0]),
        Err(DirectorError::InvalidWeight {
            index: 0,
            value: -0.1,
        })
    );
    assert_eq!(
        Disposition::new([0.0, 0.0, 0.0, 0.0]),
        Err(DirectorError::ZeroTotalWeight)
    );
    assert!(matches!(
        Disposition::new([f64::NAN, 1.0, 0.0, 0.0]),
        Err(DirectorError::InvalidWeight { index: 0, value }) if value.is_nan()
    ));
    assert_eq!(
        Disposition::new([1.0, f64::INFINITY, 0.0, 0.0]),
        Err(DirectorError::InvalidWeight {
            index: 1,
            value: f64::INFINITY,
        })
    );

    // Event magnitude errors (both via Event::new and struct literal passed to intent_circuit).
    let disp = Disposition::default();
    for bad in [-0.001, 4.001, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            Event::new(EventKind::NoiseHeard, bad),
            Err(DirectorError::InvalidMagnitude { value: bad })
        );
        let raw = Event {
            kind: EventKind::NoiseHeard,
            magnitude: bad,
        };
        assert_eq!(
            intent_circuit(&disp, &[raw]),
            Err(DirectorError::InvalidMagnitude { value: bad })
        );
    }
    assert!(matches!(
        Event::new(EventKind::Damaged, f64::NAN),
        Err(DirectorError::InvalidMagnitude { value }) if value.is_nan()
    ));
    assert!(matches!(
        intent_distribution(
            &disp,
            &[Event {
                kind: EventKind::Damaged,
                magnitude: f64::NAN,
            }]
        ),
        Err(DirectorError::InvalidMagnitude { value }) if value.is_nan()
    ));

    // Pack size and length mismatch errors.
    assert_eq!(pack_circuit(&[], &[], 0.5), Err(DirectorError::EmptyPack));
    let five_d = vec![disp; 5];
    let five_e = vec![Vec::new(); 5];
    assert_eq!(
        pack_distribution(&five_d, &five_e, 0.5),
        Err(DirectorError::TooManyPackMembers {
            len: 5,
            max: MAX_PACK_MEMBERS,
        })
    );
    assert_eq!(
        pack_circuit(&[disp, disp], &[vec![]], 0.5),
        Err(DirectorError::PackLengthMismatch {
            dispositions: 2,
            events: 1,
        })
    );

    // Pack strength errors.
    for bad_s in [-0.01, 1.01, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            decide_pack(1, "pack", 0, &[disp, disp], &[vec![], vec![]], bad_s),
            Err(DirectorError::InvalidStrength { value: bad_s })
        );
    }
    assert!(matches!(
        pack_circuit(&[disp, disp], &[vec![], vec![]], f64::NAN),
        Err(DirectorError::InvalidStrength { value }) if value.is_nan()
    ));

    // Bad magnitude inside a pack member's event list.
    assert_eq!(
        pack_distribution(
            &[disp, disp],
            &[
                vec![],
                vec![Event {
                    kind: EventKind::AllyDown,
                    magnitude: 5.0,
                }],
            ],
            0.5
        ),
        Err(DirectorError::InvalidMagnitude { value: 5.0 })
    );

    // Display and Error::source coverage for new variants.
    let errs = [
        DirectorError::UnknownEventKind {
            name: "Foo".to_owned(),
        },
        DirectorError::InvalidMagnitude { value: 9.0 },
        DirectorError::InvalidStrength { value: 2.0 },
        DirectorError::EmptyPack,
        DirectorError::TooManyPackMembers { len: 5, max: 4 },
        DirectorError::PackLengthMismatch {
            dispositions: 2,
            events: 1,
        },
    ];
    for err in errs {
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
    }
    let sim_err: DirectorError = SimError::NonUnitaryCircuit.into();
    assert!(!sim_err.to_string().is_empty());
    assert!(sim_err.source().is_some());
}
