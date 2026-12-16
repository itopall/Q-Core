use std::error::Error;
use std::str::FromStr;

use qcore_director::{
    decide_intent, decide_pack, generate_world, roll_loot, Director, DirectorError, Disposition,
    Event, EventKind, Factor, Intent, Link, LootItem, LootTable, ReplayError, ReplayReport,
    WorldSpec,
};

const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

fn header_prefix(seed: u64) -> String {
    format!("qcore-director-log 1\nversion {CURRENT_VERSION}\nseed {seed}\n")
}

fn make_factor(name: &str, prior: f64) -> Factor {
    Factor {
        name: name.to_owned(),
        prior,
    }
}

fn make_loot_table(weights: &[f64]) -> LootTable {
    let items = weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| LootItem {
            name: format!("loot_{i}"),
            weight,
        })
        .collect();
    LootTable::new(items).expect("valid test loot table")
}

#[test]
fn mixed_run_replays_and_roundtrips_log_exactly() {
    let mut dir = Director::new(2026);
    assert_eq!(dir.run_seed(), 2026);

    let aggressive = Disposition::new([0.1, 0.6, 0.1, 0.2]).unwrap();
    let cautious = Disposition::new([0.4, 0.1, 0.4, 0.1]).unwrap();
    let ambusher = Disposition::new([0.2, 0.2, 0.1, 0.5]).unwrap();

    dir.set_disposition("goblin_a", aggressive).unwrap();
    dir.set_disposition("goblin_b", cautious).unwrap();
    dir.set_disposition("stalker", ambusher).unwrap();

    // 10 intent decisions across several keys (including one with default disposition)
    dir.push_event("goblin_a", Event::new(EventKind::NoiseHeard, 0.5).unwrap())
        .unwrap();
    dir.push_event("goblin_a", Event::new(EventKind::PlayerNear, 1.2).unwrap())
        .unwrap();
    dir.decide("goblin_a").unwrap(); // 1
    dir.decide("goblin_a").unwrap(); // 2

    dir.push_event("goblin_b", Event::new(EventKind::Damaged, 0.8).unwrap())
        .unwrap();
    dir.decide("goblin_b").unwrap(); // 3
    dir.push_event("goblin_b", Event::new(EventKind::AllyDown, 1.0).unwrap())
        .unwrap();
    dir.decide("goblin_b").unwrap(); // 4

    dir.push_event("stalker", Event::new(EventKind::PlayerNear, 0.6).unwrap())
        .unwrap();
    dir.push_event("stalker", Event::new(EventKind::PlayerGone, 0.6).unwrap())
        .unwrap();
    dir.decide("stalker").unwrap(); // 5
    dir.decide("stalker").unwrap(); // 6

    dir.decide("guard_default").unwrap(); // 7
    dir.push_event(
        "guard_default",
        Event::new(EventKind::NoiseHeard, 0.9).unwrap(),
    )
    .unwrap();
    dir.decide("guard_default").unwrap(); // 8

    dir.decide("goblin_a").unwrap(); // 9
    dir.decide("stalker").unwrap(); // 10

    // 2 packs
    dir.push_event("goblin_a", Event::new(EventKind::PlayerNear, 0.7).unwrap())
        .unwrap();
    dir.push_event("goblin_b", Event::new(EventKind::NoiseHeard, 0.4).unwrap())
        .unwrap();
    dir.decide_pack("pack_alpha", &["goblin_a", "goblin_b"], 0.75)
        .unwrap(); // 11

    dir.push_event("stalker", Event::new(EventKind::Damaged, 0.3).unwrap())
        .unwrap();
    dir.decide_pack("pack_alpha", &["goblin_a", "goblin_b", "stalker"], 0.25)
        .unwrap(); // 12

    // 2 worlds: one with links, one without links (`l=-`)
    let world_linked = WorldSpec::new(
        vec![
            make_factor("storm", 0.3),
            make_factor("richness", 0.45),
            make_factor("traps", 0.25),
        ],
        vec![
            Link {
                from: 0,
                to: 2,
                strength: 0.4,
            },
            Link {
                from: 1,
                to: 2,
                strength: -0.2,
            },
        ],
    )
    .unwrap();
    dir.generate_world("world_floor_1", &world_linked).unwrap(); // 13

    let world_plain = WorldSpec::new(
        vec![make_factor("fog", 0.5), make_factor("ambush_zone", 0.2)],
        vec![],
    )
    .unwrap();
    dir.generate_world("world_floor_2", &world_plain).unwrap(); // 14

    // 5 loot rolls at different luck values and table sizes
    let sample_table = LootTable::sample();
    let binary_table = make_loot_table(&[0.7, 0.3]);
    let big_table = make_loot_table(&[0.30, 0.20, 0.15, 0.12, 0.10, 0.07, 0.04, 0.02]);

    dir.roll_loot("chest_1", &sample_table, -1.0).unwrap(); // 15
    dir.roll_loot("chest_1", &sample_table, -0.35).unwrap(); // 16
    dir.roll_loot("chest_2", &binary_table, 0.0).unwrap(); // 17
    dir.roll_loot("chest_2", &big_table, 0.45).unwrap(); // 18
    dir.roll_loot("chest_boss", &sample_table, 1.0).unwrap(); // 19

    let original_log = dir.log();
    assert!(original_log.ends_with('\n'));
    assert!(!original_log.ends_with("\n\n"));

    let expected_lines = original_log.lines().count();
    let report = Director::replay(&original_log).expect("mixed run must replay ok");
    assert_eq!(
        report,
        ReplayReport {
            lines: expected_lines,
            decisions: 19,
        }
    );

    let (replayed_dir, report2) = Director::from_log(&original_log).expect("from_log must succeed");
    assert_eq!(report2, report);
    assert_eq!(replayed_dir.run_seed(), 2026);
    assert_eq!(replayed_dir.log(), original_log);
}

#[test]
fn empty_director_header_only_log_replays_with_zero_decisions() {
    let dir = Director::new(77);
    let log = dir.log();
    assert_eq!(log, header_prefix(77));

    let (replayed, report) = Director::from_log(&log).expect("canonical header-only log is valid");
    assert_eq!(
        report,
        ReplayReport {
            lines: 3,
            decisions: 0,
        }
    );
    assert_eq!(replayed.log(), log);
}

#[test]
fn awkward_floats_survive_log_and_replay_bit_for_bit() {
    let subnormal_min = f64::from_bits(1);
    let subnormal_mid = f64::from_bits(0x0000_0000_0000_1234);
    let classic_sum = 0.1_f64 + 0.2_f64; // 0.30000000000000004
    assert_eq!(classic_sum, 0.30000000000000004);

    let disp1_weights = [0.1, 1e-300, 1e300, f64::MIN_POSITIVE];
    let disp2_weights = [subnormal_min, subnormal_mid, classic_sum, 1.0];
    let event_mags = [0.1, 1e-300, f64::MIN_POSITIVE, subnormal_min, classic_sum];
    let pack_strengths = [0.1, 1e-300, f64::MIN_POSITIVE, subnormal_min, classic_sum];
    let world_priors = [0.1, 1e-300, f64::MIN_POSITIVE, subnormal_min, classic_sum];
    let link_strengths = [-classic_sum, -1e-300, -f64::MIN_POSITIVE, -subnormal_min];
    let loot_weights = [1e300, 1e-300, f64::MIN_POSITIVE, subnormal_min];
    let loot_lucks = [
        0.1,
        -classic_sum,
        1e-300,
        -f64::MIN_POSITIVE,
        subnormal_min,
        -subnormal_mid,
    ];

    let mut dir = Director::new(999);
    dir.set_disposition("e1", Disposition::new(disp1_weights).unwrap())
        .unwrap();
    dir.set_disposition("e2", Disposition::new(disp2_weights).unwrap())
        .unwrap();

    for &mag in &event_mags {
        dir.push_event("e1", Event::new(EventKind::NoiseHeard, mag).unwrap())
            .unwrap();
    }
    dir.decide("e1").unwrap();

    for &strength in &pack_strengths {
        dir.decide_pack("p_float", &["e1", "e2"], strength).unwrap();
    }

    let spec = WorldSpec::new(
        world_priors
            .iter()
            .enumerate()
            .map(|(i, &prior)| make_factor(&format!("f{i}"), prior))
            .collect(),
        link_strengths
            .iter()
            .enumerate()
            .map(|(i, &strength)| Link {
                from: i,
                to: i + 1,
                strength,
            })
            .collect(),
    )
    .unwrap();
    dir.generate_world("w_float", &spec).unwrap();

    let loot_table = make_loot_table(&loot_weights);
    for &luck in &loot_lucks {
        dir.roll_loot("l_float", &loot_table, luck).unwrap();
    }

    let original_log = dir.log();
    let (replayed, report) =
        Director::from_log(&original_log).expect("awkward floats must replay cleanly");
    assert_eq!(replayed.log(), original_log);
    assert_eq!(
        report.decisions,
        1 + pack_strengths.len() + 1 + loot_lucks.len()
    );

    // Parse every float back from the replayed log and compare `to_bits()`.
    let replayed_log = replayed.log();
    let lines: Vec<&str> = replayed_log.lines().collect();

    let parse_f64 = |s: &str| s.parse::<f64>().expect("valid float in log");

    // Line 4 & 5 (indices 3 & 4): dispositions
    let d1_parts: Vec<&str> = lines[3].split(' ').collect();
    for i in 0..4 {
        assert_eq!(
            parse_f64(d1_parts[2 + i]).to_bits(),
            disp1_weights[i].to_bits()
        );
    }
    let d2_parts: Vec<&str> = lines[4].split(' ').collect();
    for i in 0..4 {
        assert_eq!(
            parse_f64(d2_parts[2 + i]).to_bits(),
            disp2_weights[i].to_bits()
        );
    }

    // Events (indices 5..10)
    for (i, &expected_mag) in event_mags.iter().enumerate() {
        let parts: Vec<&str> = lines[5 + i].split(' ').collect();
        assert_eq!(parts[0], "event");
        assert_eq!(parse_f64(parts[3]).to_bits(), expected_mag.to_bits());
    }

    // Packs (after decide at index 10 -> indices 11..16)
    for (i, &expected_strength) in pack_strengths.iter().enumerate() {
        let parts: Vec<&str> = lines[11 + i].split(' ').collect();
        assert_eq!(parts[0], "pack");
        assert_eq!(parse_f64(parts[3]).to_bits(), expected_strength.to_bits());
    }

    // World (index 16)
    let w_parts: Vec<&str> = lines[16].split(' ').collect();
    assert_eq!(w_parts[0], "world");
    let logged_priors: Vec<f64> = w_parts[2]
        .strip_prefix("f=")
        .unwrap()
        .split(',')
        .map(|entry| parse_f64(entry.split_once(':').unwrap().1))
        .collect();
    for (got, expected) in logged_priors.iter().zip(&world_priors) {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    let logged_links: Vec<f64> = w_parts[3]
        .strip_prefix("l=")
        .unwrap()
        .split(',')
        .map(|entry| parse_f64(entry.split_once(':').unwrap().1))
        .collect();
    for (got, expected) in logged_links.iter().zip(&link_strengths) {
        assert_eq!(got.to_bits(), expected.to_bits());
    }

    // Loot rolls (indices 17..23)
    for (i, &expected_luck) in loot_lucks.iter().enumerate() {
        let parts: Vec<&str> = lines[17 + i].split(' ').collect();
        assert_eq!(parts[0], "loot");
        assert_eq!(parse_f64(parts[3]).to_bits(), expected_luck.to_bits());
        let logged_weights: Vec<f64> = parts[4].split(',').map(parse_f64).collect();
        for (got, expected) in logged_weights.iter().zip(&loot_weights) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn tampering_is_caught_with_exact_one_based_line_numbers() {
    // 1. Build a small mixed log for targeted edits.
    let mut dir = Director::new(12345);
    let disp = Disposition::default();
    dir.set_disposition("enemy", disp).unwrap(); // line 4
    let intent0 = dir.decide("enemy").unwrap(); // line 5
    let table = LootTable::sample();
    let loot0 = dir.roll_loot("chest", &table, 0.25).unwrap(); // line 6
    let spec = WorldSpec::new(
        vec![make_factor("storm", 0.5), make_factor("richness", 0.5)],
        vec![Link {
            from: 0,
            to: 1,
            strength: 0.3,
        }],
    )
    .unwrap();
    let world0 = dir.generate_world("world", &spec).unwrap(); // line 7
    let pack0 = dir.decide_pack("pack1", &["enemy", "ally"], 0.6).unwrap(); // line 8

    let base_log = dir.log();
    assert!(Director::replay(&base_log).is_ok());

    let replace_line = |log: &str, one_based: usize, new_line: &str| -> String {
        let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
        lines[one_based - 1] = new_line.to_owned();
        let mut out = lines.join("\n");
        out.push('\n');
        out
    };

    // (a) Tamper with `decide` intent on line 5
    let other_intent = match intent0 {
        Intent::Patrol => Intent::Chase,
        _ => Intent::Patrol,
    };
    let tampered_decide = replace_line(&base_log, 5, &format!("decide enemy 0 {other_intent}"));
    assert_eq!(
        Director::replay(&tampered_decide),
        Err(ReplayError::Mismatch {
            line: 5,
            logged: other_intent.as_str().to_owned(),
            replayed: intent0.as_str().to_owned(),
        })
    );

    // (b) Tamper with `loot` index on line 6
    let other_loot = (loot0 + 1) % table.items().len();
    let line6_prefix = base_log.lines().nth(5).unwrap().rsplit_once(' ').unwrap().0;
    let tampered_loot = replace_line(&base_log, 6, &format!("{line6_prefix} {other_loot}"));
    assert_eq!(
        Director::replay(&tampered_loot),
        Err(ReplayError::Mismatch {
            line: 6,
            logged: other_loot.to_string(),
            replayed: loot0.to_string(),
        })
    );

    // (c) Flip a bit in `world` result on line 7
    let orig_bits: String = world0
        .values()
        .iter()
        .map(|&b| if b { '1' } else { '0' })
        .collect();
    let mut flipped_chars: Vec<char> = orig_bits.chars().collect();
    flipped_chars[0] = if flipped_chars[0] == '0' { '1' } else { '0' };
    let flipped_bits: String = flipped_chars.into_iter().collect();
    let line7_prefix = base_log.lines().nth(6).unwrap().rsplit_once(' ').unwrap().0;
    let tampered_world = replace_line(&base_log, 7, &format!("{line7_prefix} {flipped_bits}"));
    assert_eq!(
        Director::replay(&tampered_world),
        Err(ReplayError::Mismatch {
            line: 7,
            logged: flipped_bits,
            replayed: orig_bits,
        })
    );

    // (d) Tamper with `pack` intent on line 8
    let other_pack_first = match pack0[0] {
        Intent::Ambush => Intent::Flee,
        _ => Intent::Ambush,
    };
    let line8_prefix = base_log.lines().nth(7).unwrap().rsplit_once(' ').unwrap().0;
    let tampered_pack = replace_line(
        &base_log,
        8,
        &format!("{line8_prefix} {other_pack_first},{}", pack0[1]),
    );
    assert_eq!(
        Director::replay(&tampered_pack),
        Err(ReplayError::Mismatch {
            line: 8,
            logged: format!("{other_pack_first},{}", pack0[1]),
            replayed: format!("{},{}", pack0[0], pack0[1]),
        })
    );

    // (e) Change seed in header (line 3) to one verified to change line 5's decision
    let alt_seed = (1u64..1000)
        .find(|&s| s != 12345 && decide_intent(s, "enemy", 0, &disp, &[]).unwrap() != intent0)
        .expect("a nearby seed must change the first decision");
    let alt_intent = decide_intent(alt_seed, "enemy", 0, &disp, &[]).unwrap();
    let tampered_seed = replace_line(&base_log, 3, &format!("seed {alt_seed}"));
    assert_eq!(
        Director::replay(&tampered_seed),
        Err(ReplayError::Mismatch {
            line: 5,
            logged: intent0.as_str().to_owned(),
            replayed: alt_intent.as_str().to_owned(),
        })
    );

    // (f) Change version line (line 2) -> VersionMismatch
    let tampered_version = replace_line(&base_log, 2, "version 0.0.0-tampered");
    assert_eq!(
        Director::replay(&tampered_version),
        Err(ReplayError::VersionMismatch {
            logged: "0.0.0-tampered".to_owned(),
            current: CURRENT_VERSION.to_owned(),
        })
    );

    // (g) Change format version (line 1) -> UnsupportedFormat
    let tampered_format = replace_line(&base_log, 1, "qcore-director-log 99");
    assert_eq!(
        Director::replay(&tampered_format),
        Err(ReplayError::UnsupportedFormat {
            found: "99".to_owned(),
        })
    );

    // (h) Raise a `decide` counter on line 5 -> CounterMismatch
    let tampered_counter = replace_line(&base_log, 5, &format!("decide enemy 1 {intent0}"));
    assert_eq!(
        Director::replay(&tampered_counter),
        Err(ReplayError::CounterMismatch {
            line: 5,
            logged: 1,
            expected: 0,
        })
    );

    // (i) Delete an `event` line that provably changed the outcome -> Mismatch
    let strong_event = Event::new(EventKind::PlayerNear, 1.5).unwrap();
    let event_seed = (0u64..500)
        .find(|&s| {
            let without = decide_intent(s, "scout", 0, &disp, &[]).unwrap();
            let with = decide_intent(s, "scout", 0, &disp, &[strong_event]).unwrap();
            without != with
        })
        .expect("must find a seed where PlayerNear(1.5) changes the decision");
    let expected_without = decide_intent(event_seed, "scout", 0, &disp, &[]).unwrap();
    let expected_with = decide_intent(event_seed, "scout", 0, &disp, &[strong_event]).unwrap();
    assert_ne!(expected_without, expected_with);

    let mut ev_dir = Director::new(event_seed);
    ev_dir.push_event("scout", strong_event).unwrap(); // line 4
    let decided = ev_dir.decide("scout").unwrap(); // line 5
    assert_eq!(decided, expected_with);

    let full_ev_log = ev_dir.log();
    assert!(Director::replay(&full_ev_log).is_ok());

    // Delete line 4 (`event scout PlayerNear 1.5`); `decide` moves to line 4.
    let without_event_log: String = full_ev_log
        .lines()
        .enumerate()
        .filter(|&(i, _)| i != 3)
        .map(|(_, l)| format!("{l}\n"))
        .collect();
    assert_eq!(
        Director::replay(&without_event_log),
        Err(ReplayError::Mismatch {
            line: 4,
            logged: expected_with.as_str().to_owned(),
            replayed: expected_without.as_str().to_owned(),
        })
    );
}

#[test]
fn regrouping_independent_keys_preserves_valid_replay() {
    let mut dir = Director::new(4242);

    let d_a = Disposition::new([0.6, 0.2, 0.1, 0.1]).unwrap();
    let d_b = Disposition::new([0.1, 0.5, 0.3, 0.1]).unwrap();
    let d_c = Disposition::new([0.2, 0.1, 0.2, 0.5]).unwrap();

    // Interleave three independent keys across several turns.
    dir.set_disposition("alpha", d_a).unwrap();
    dir.set_disposition("beta", d_b).unwrap();
    dir.set_disposition("gamma", d_c).unwrap();

    dir.push_event("alpha", Event::new(EventKind::PlayerNear, 0.9).unwrap())
        .unwrap();
    dir.push_event("gamma", Event::new(EventKind::Damaged, 1.1).unwrap())
        .unwrap();
    dir.decide("beta").unwrap();
    dir.decide("alpha").unwrap();

    dir.push_event("beta", Event::new(EventKind::NoiseHeard, 0.6).unwrap())
        .unwrap();
    dir.decide("gamma").unwrap();
    dir.decide("alpha").unwrap();
    dir.decide("beta").unwrap();

    dir.push_event("gamma", Event::new(EventKind::AllyDown, 0.8).unwrap())
        .unwrap();
    dir.decide("gamma").unwrap();
    dir.decide("beta").unwrap();
    dir.decide("alpha").unwrap();
    dir.decide("gamma").unwrap();

    let interleaved = dir.log();
    let report_interleaved = Director::replay(&interleaved).expect("interleaved log must replay");
    assert_eq!(report_interleaved.decisions, 9);

    // Regroup all body lines by key (gamma, then alpha, then beta), preserving each key's order.
    let all_lines: Vec<&str> = interleaved.lines().collect();
    let header = &all_lines[..3];
    let body = &all_lines[3..];

    fn key_of(line: &str) -> &str {
        line.split(' ').nth(1).unwrap()
    }
    let mut regrouped_lines: Vec<&str> = header.to_vec();
    for target in ["gamma", "alpha", "beta"] {
        for &line in body {
            if key_of(line) == target {
                regrouped_lines.push(line);
            }
        }
    }
    let mut regrouped = regrouped_lines.join("\n");
    regrouped.push('\n');

    assert_ne!(regrouped, interleaved);
    let report_regrouped = Director::replay(&regrouped).expect("regrouped log must also replay ok");
    assert_eq!(report_regrouped, report_interleaved);
}

#[test]
fn malformed_inputs_return_errors_without_panicking() {
    let prefix = header_prefix(1);
    let cases: Vec<(&str, String)> = vec![
        ("empty text", String::new()),
        ("single newline", "\n".to_owned()),
        ("format header only", "qcore-director-log 1\n".to_owned()),
        (
            "header without seed",
            format!("qcore-director-log 1\nversion {CURRENT_VERSION}\n"),
        ),
        (
            "missing format version",
            format!("qcore-director-log\nversion {CURRENT_VERSION}\nseed 1\n"),
        ),
        (
            "unknown format header",
            format!("something-else 1\nversion {CURRENT_VERSION}\nseed 1\n"),
        ),
        (
            "bad version line",
            "qcore-director-log 1\nver 0.14.0\nseed 1\n".to_owned(),
        ),
        (
            "non-numeric seed",
            format!("qcore-director-log 1\nversion {CURRENT_VERSION}\nseed not_a_number\n"),
        ),
        (
            "blank line in body",
            format!("{prefix}\ndecide e 0 Patrol\n"),
        ),
        ("trailing blank line", format!("{prefix}\n")),
        ("unknown line kind", format!("{prefix}teleport e 0\n")),
        ("missing field decide", format!("{prefix}decide e 0\n")),
        (
            "extra field decide",
            format!("{prefix}decide e 0 Patrol extra\n"),
        ),
        (
            "missing field disposition",
            format!("{prefix}disposition e 1 1 1\n"),
        ),
        (
            "missing field event",
            format!("{prefix}event e PlayerNear\n"),
        ),
        (
            "missing field pack",
            format!("{prefix}pack p 0 0.5 e1,e2\n"),
        ),
        (
            "missing field world",
            format!("{prefix}world w f=a:0.5 l=-\n"),
        ),
        ("missing field loot", format!("{prefix}loot c 0 0.5 1,1\n")),
        (
            "non-numeric counter",
            format!("{prefix}decide e abc Patrol\n"),
        ),
        (
            "non-numeric weight",
            format!("{prefix}disposition e 1 nope 1 1\n"),
        ),
        (
            "non-numeric loot index",
            format!("{prefix}loot c 0 0.5 1,1 two\n"),
        ),
        ("NaN magnitude", format!("{prefix}event e PlayerNear NaN\n")),
        ("inf magnitude", format!("{prefix}event e PlayerNear inf\n")),
        ("-inf weight", format!("{prefix}disposition e -inf 1 1 1\n")),
        (
            "NaN pack strength",
            format!("{prefix}pack p 0 NaN a Patrol\n"),
        ),
        (
            "NaN world prior",
            format!("{prefix}world w f=a:NaN l=- 0\n"),
        ),
        ("NaN loot luck", format!("{prefix}loot c 0 NaN 1,1 0\n")),
        ("unknown event kind", format!("{prefix}event e Dance 0.5\n")),
        ("unknown intent", format!("{prefix}decide e 0 Sleep\n")),
        (
            "invalid key with hash",
            format!("{prefix}decide bad#key 0 Patrol\n"),
        ),
        (
            "invalid key with comma",
            format!("{prefix}event bad,key PlayerNear 0.5\n"),
        ),
        (
            "invalid key double space",
            format!("{prefix}decide  0 Patrol\n"),
        ),
        (
            "invalid world factor name",
            format!("{prefix}world w f=bad>name:0.5 l=- 0\n"),
        ),
        (
            "bad world prefix",
            format!("{prefix}world w x=a:0.5 l=- 0\n"),
        ),
        (
            "bad world links prefix",
            format!("{prefix}world w f=a:0.5 x=- 0\n"),
        ),
        (
            "bad world link syntax",
            format!("{prefix}world w f=a:0.5,b:0.5 l=0-1:0.2 00\n"),
        ),
        (
            "bad world bits char",
            format!("{prefix}world w f=a:0.5 l=- 2\n"),
        ),
        (
            "bad world bits len",
            format!("{prefix}world w f=a:0.5 l=- 01\n"),
        ),
        (
            "pack member intent mismatch",
            format!("{prefix}pack p 0 0.5 a,b Patrol\n"),
        ),
        (
            "truncated last line",
            format!("{prefix}decide goblin 0 Pat"),
        ),
        ("truncated utf8", format!("{prefix}world w f=a:0.5 l=- 🔥")),
        ("arbitrary utf8 garbage", "🔥\n🚀\n✨\n💥\n".to_owned()),
    ];

    for (label, text) in &cases {
        let res = Director::replay(text);
        assert!(
            res.is_err(),
            "case {label:?} unexpectedly succeeded: {res:?}"
        );
        // Verify Display never panics on any error.
        let err = res.unwrap_err();
        assert!(!err.to_string().is_empty(), "empty Display for {label:?}");
    }

    assert_eq!(Director::replay(""), Err(ReplayError::MissingHeader));
    assert_eq!(
        Director::replay("qcore-director-log 1\n"),
        Err(ReplayError::MissingHeader)
    );
    assert_eq!(
        Director::replay(&format!(
            "qcore-director-log 1\nversion {CURRENT_VERSION}\n"
        )),
        Err(ReplayError::MissingHeader)
    );
    assert!(matches!(
        Director::replay(&format!("{prefix}decide bad#key 0 Patrol\n")),
        Err(ReplayError::Director {
            line: 4,
            error: DirectorError::InvalidKey { .. }
        })
    ));
}

#[test]
fn determinism_and_double_replay_equality() {
    let run_once = || {
        let mut d = Director::new(8888);
        d.set_disposition("k1", Disposition::new([0.2, 0.3, 0.25, 0.25]).unwrap())
            .unwrap();
        d.push_event("k1", Event::new(EventKind::NoiseHeard, 0.7).unwrap())
            .unwrap();
        let i1 = d.decide("k1").unwrap();
        let i2 = d.decide("k1").unwrap();
        let pack = d.decide_pack("p1", &["k1", "k2"], 0.5).unwrap();
        let spec = WorldSpec::new(vec![make_factor("storm", 0.4)], vec![]).unwrap();
        let world = d.generate_world("w1", &spec).unwrap();
        let loot = d.roll_loot("c1", &LootTable::sample(), 0.3).unwrap();
        (d.log(), i1, i2, pack, world, loot)
    };

    let first = run_once();
    let second = run_once();
    assert_eq!(first, second);

    let (replayed1, report1) = Director::from_log(&first.0).unwrap();
    let (replayed2, report2) = Director::from_log(&first.0).unwrap();
    assert_eq!(report1, report2);
    assert_eq!(replayed1.log(), first.0);
    assert_eq!(replayed2.log(), first.0);
}

#[test]
fn decide_drains_events_and_counters_are_per_key_and_shared_across_call_kinds() {
    let disp = Disposition::default();
    let big_event = Event::new(EventKind::PlayerNear, 1.5).unwrap();

    // Find a seed where counter 1 differs with vs without the event so draining is proven.
    let seed = (0u64..1000)
        .find(|&s| {
            let without = decide_intent(s, "k1", 1, &disp, &[]).unwrap();
            let with = decide_intent(s, "k1", 1, &disp, &[big_event]).unwrap();
            without != with
        })
        .expect("must find a seed where leftover event would change counter-1 decision");

    let mut dir = Director::new(seed);
    dir.push_event("k1", big_event).unwrap();
    let first = dir.decide("k1").unwrap();
    assert_eq!(
        first,
        decide_intent(seed, "k1", 0, &disp, &[big_event]).unwrap()
    );

    // Second decide on k1 must use counter 1 and NO pending events.
    let second = dir.decide("k1").unwrap();
    let direct_no_events = decide_intent(seed, "k1", 1, &disp, &[]).unwrap();
    let direct_with_events = decide_intent(seed, "k1", 1, &disp, &[big_event]).unwrap();
    assert_eq!(second, direct_no_events);
    assert_ne!(second, direct_with_events);

    // Independent key k2 starts at counter 0.
    let k2_first = dir.decide("k2").unwrap();
    assert_eq!(k2_first, decide_intent(seed, "k2", 0, &disp, &[]).unwrap());

    // `generate_world` does not touch k1's counter (currently 2).
    let spec = WorldSpec::new(vec![make_factor("fog", 0.5)], vec![]).unwrap();
    let world = dir.generate_world("k1", &spec).unwrap();
    assert_eq!(world, generate_world(seed, "k1", &spec).unwrap());

    // Shared counter map: `roll_loot` on "k1" uses counter 2 and advances to 3.
    let table = LootTable::sample();
    let loot = dir.roll_loot("k1", &table, 0.2).unwrap();
    assert_eq!(loot, roll_loot(seed, "k1", 2, &table, 0.2).unwrap());

    // Next `decide` on "k1" uses counter 3.
    let k1_third = dir.decide("k1").unwrap();
    assert_eq!(k1_third, decide_intent(seed, "k1", 3, &disp, &[]).unwrap());

    // `decide_pack` drains member events and advances pack counter only.
    dir.push_event("k2", big_event).unwrap();
    let pack_out = dir.decide_pack("p_shared", &["k2"], 0.0).unwrap();
    assert_eq!(
        pack_out,
        decide_pack(seed, "p_shared", 0, &[disp], &[vec![big_event]], 0.0).unwrap()
    );
    // k2's counter is still 1 (not advanced by pack), and its event was drained.
    let k2_second = dir.decide("k2").unwrap();
    assert_eq!(k2_second, decide_intent(seed, "k2", 1, &disp, &[]).unwrap());

    assert!(Director::replay(&dir.log()).is_ok());
}

#[test]
fn director_validates_keys_factor_names_and_non_finite_inputs_atomically() {
    let mut dir = Director::new(55);
    let baseline = dir.log();

    for bad_key in ["", "a b", "a\tb", "a\nb", "a,b", "a#b"] {
        assert_eq!(
            dir.set_disposition(bad_key, Disposition::default()),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        assert_eq!(
            dir.push_event(bad_key, Event::new(EventKind::NoiseHeard, 0.5).unwrap()),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        assert_eq!(
            dir.decide(bad_key),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        assert_eq!(
            dir.decide_pack(bad_key, &["valid"], 0.5),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        assert_eq!(
            dir.decide_pack("valid_pack", &[bad_key], 0.5),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        assert_eq!(
            dir.roll_loot(bad_key, &LootTable::sample(), 0.0),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
        let valid_spec = WorldSpec::new(vec![make_factor("storm", 0.5)], vec![]).unwrap();
        assert_eq!(
            dir.generate_world(bad_key, &valid_spec),
            Err(DirectorError::InvalidKey {
                key: bad_key.to_owned(),
            })
        );
    }

    // Factor names holding whitespace, `,`, `:`, `=` or `>` are rejected with InvalidKey.
    for bad_factor in ["a b", "a,b", "a:b", "a=b", "a>b", "a\tb"] {
        let spec = WorldSpec::new(vec![make_factor(bad_factor, 0.5)], vec![]).unwrap();
        assert_eq!(
            dir.generate_world("world_ok", &spec),
            Err(DirectorError::InvalidKey {
                key: bad_factor.to_owned(),
            })
        );
    }

    // Direct Event struct construction with non-finite magnitude is rejected.
    let nan_event = Event {
        kind: EventKind::Damaged,
        magnitude: f64::NAN,
    };
    assert!(matches!(
        dir.push_event("ok_key", nan_event),
        Err(DirectorError::InvalidMagnitude { .. })
    ));

    // None of the rejected calls mutated the log.
    assert_eq!(dir.log(), baseline);

    // Intent Display / FromStr round trip and error source checks.
    for intent in [Intent::Patrol, Intent::Chase, Intent::Flee, Intent::Ambush] {
        assert_eq!(Intent::from_str(&intent.to_string()), Ok(intent));
    }
    assert_eq!(
        Intent::from_str("Hide"),
        Err(DirectorError::UnknownIntent {
            name: "Hide".to_owned(),
        })
    );

    let wrapped = ReplayError::Director {
        line: 4,
        error: DirectorError::InvalidKey {
            key: "a#b".to_owned(),
        },
    };
    assert!(wrapped.source().is_some());
    assert!(ReplayError::MissingHeader.source().is_none());
}

#[test]
fn pack_counter_advances_and_matches_direct_calls() {
    let seed = 77;
    let mut dir = Director::new(seed);
    let members = ["a", "b"];
    let first = dir.decide_pack("pack", &members, 0.6).unwrap();
    let second = dir.decide_pack("pack", &members, 0.6).unwrap();
    let defaults = [Disposition::default(), Disposition::default()];
    let none: Vec<Vec<Event>> = vec![Vec::new(), Vec::new()];
    assert_eq!(
        first,
        decide_pack(seed, "pack", 0, &defaults, &none, 0.6).unwrap()
    );
    assert_eq!(
        second,
        decide_pack(seed, "pack", 1, &defaults, &none, 0.6).unwrap()
    );
    let log = dir.log();
    assert!(
        log.lines().any(|l| l.starts_with("pack pack 1 ")),
        "second pack line must carry counter 1:\n{log}"
    );
    assert!(Director::replay(&log).is_ok());
}

#[test]
fn disposition_accessor_returns_default_then_set_value() {
    let mut dir = Director::new(11);
    assert_eq!(dir.disposition("goblin"), Disposition::default());

    let custom = Disposition::new([0.1, 0.5, 0.2, 0.2]).unwrap();
    dir.set_disposition("goblin", custom).unwrap();
    let log_before = dir.log();
    assert_eq!(dir.disposition("goblin"), custom);
    assert_eq!(dir.disposition("other"), Disposition::default());
    assert_eq!(dir.log(), log_before);
}

#[test]
fn pending_events_accessor_tracks_pushes_and_drains() {
    let mut dir = Director::new(12);
    assert!(dir.pending_events("scout").is_empty());

    let e1 = Event::new(EventKind::NoiseHeard, 0.5).unwrap();
    let e2 = Event::new(EventKind::PlayerNear, 1.0).unwrap();
    dir.push_event("scout", e1).unwrap();
    dir.push_event("scout", e2).unwrap();
    assert_eq!(dir.pending_events("scout"), &[e1, e2]);
    assert!(dir.pending_events("other").is_empty());

    dir.decide("scout").unwrap();
    assert!(dir.pending_events("scout").is_empty());
}

#[test]
fn intent_distribution_accessor_matches_free_function_and_validates_key() {
    let mut dir = Director::new(13);
    let custom = Disposition::new([0.2, 0.4, 0.3, 0.1]).unwrap();
    let ev = Event::new(EventKind::PlayerNear, 0.8).unwrap();

    dir.set_disposition("guard", custom).unwrap();
    dir.push_event("guard", ev).unwrap();
    let log_before = dir.log();

    let actual = dir.intent_distribution("guard").unwrap();
    let expected = qcore_director::intent_distribution(&custom, &[ev]).unwrap();
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert_eq!(a.to_bits(), e.to_bits());
    }
    // Calling intent_distribution must not drain events or mutate the log.
    assert_eq!(dir.pending_events("guard"), &[ev]);
    assert_eq!(dir.log(), log_before);

    // Invalid keys are rejected.
    assert_eq!(
        dir.intent_distribution("bad key"),
        Err(DirectorError::InvalidKey {
            key: "bad key".to_owned(),
        })
    );
}
