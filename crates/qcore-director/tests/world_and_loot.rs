use std::error::Error;
use std::f64::consts::PI;

use qcore_director::{
    generate_world, loot_circuit, loot_distribution, luck_with_world, roll_loot, strength_for,
    world_circuit, world_distribution, DirectorError, Factor, Link, LootItem, LootTable, WorldSpec,
    LOOT_ANGLE, MAX_WORLD_FACTORS,
};
use qcore_ir::{Gate, Op};

/// Pinned independently from `qcore_director::LOOT_ANGLE` so mutating the
/// circuit rotation scale is caught by the closed-form loot tests.
const PINNED_LOOT_ANGLE: f64 = 0.6;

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

fn apply_cry_to_state(amps: &mut [f64], control: usize, target: usize, theta: f64) {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    let c_bit = 1usize << control;
    let t_bit = 1usize << target;
    for i in 0..amps.len() {
        if (i & c_bit) != 0 && (i & t_bit) == 0 {
            let j = i | t_bit;
            let a0 = amps[i];
            let a1 = amps[j];
            amps[i] = c * a0 - s * a1;
            amps[j] = s * a0 + c * a1;
        }
    }
}

fn closed_form_world_distribution(spec: &WorldSpec) -> Vec<f64> {
    let n = spec.factors().len();
    let mut amps = vec![0.0_f64; 1usize << n];
    amps[0] = 1.0;

    for (q, factor) in spec.factors().iter().enumerate() {
        let theta = 2.0 * factor.prior.sqrt().asin();
        if theta != 0.0 {
            apply_ry_to_state(&mut amps, q, theta);
        }
    }
    for link in spec.links() {
        if link.strength != 0.0 {
            apply_cry_to_state(&mut amps, link.from, link.to, link.strength * PI);
        }
    }

    amps.into_iter().map(|a| a * a).collect()
}

fn closed_form_loot_distribution(weights: &[f64], luck: f64) -> Vec<f64> {
    let sum: f64 = weights.iter().sum();
    let mut amps: Vec<f64> = weights.iter().map(|w| (w / sum).sqrt()).collect();
    let num_qubits = weights.len().trailing_zeros() as usize;
    if luck != 0.0 {
        let theta = PINNED_LOOT_ANGLE * luck;
        for q in 0..num_qubits {
            apply_ry_to_state(&mut amps, q, theta);
        }
    }
    amps.into_iter().map(|a| a * a).collect()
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

fn make_factor(name: &str, prior: f64) -> Factor {
    Factor {
        name: name.to_owned(),
        prior,
    }
}

fn make_item(name: &str, weight: f64) -> LootItem {
    LootItem {
        name: name.to_owned(),
        weight,
    }
}

#[test]
fn world_distribution_matches_independent_closed_form() {
    // 1-factor specs including boundary priors 0 and 1.
    for (label, prior) in [("1f-zero", 0.0), ("1f-mid", 0.37), ("1f-one", 1.0)] {
        let spec = WorldSpec::new(vec![make_factor("storm", prior)], vec![]).expect("valid 1f");
        let circuit = world_circuit(&spec).expect("circuit");
        assert_eq!(circuit.num_qubits(), 1);
        assert_eq!(circuit.num_clbits(), 0);
        if prior == 0.0 {
            assert!(circuit.ops().is_empty(), "prior 0 must emit no gates");
        }
        let got = world_distribution(&spec).expect("dist");
        let expected = closed_form_world_distribution(&spec);
        assert_probs_close(&got, &expected, 1e-12, label);
    }

    // 2-factor specs with positive and negative links.
    for (label, strength) in [("2f-pos", 0.45), ("2f-neg", -0.35)] {
        let spec = WorldSpec::new(
            vec![make_factor("storm", 0.4), make_factor("flood", 0.25)],
            vec![Link {
                from: 0,
                to: 1,
                strength,
            }],
        )
        .expect("valid 2f");
        let got = world_distribution(&spec).expect("dist");
        let expected = closed_form_world_distribution(&spec);
        assert_probs_close(&got, &expected, 1e-12, label);
    }

    // 3-factor spec: two links into the same target (qubit 0) including from > to.
    let spec3 = WorldSpec::new(
        vec![
            make_factor("richness", 0.2),
            make_factor("storm", 0.55),
            make_factor("traps", 0.35),
        ],
        vec![
            Link {
                from: 2,
                to: 0,
                strength: 0.4,
            },
            Link {
                from: 1,
                to: 0,
                strength: -0.25,
            },
            Link {
                from: 2,
                to: 1,
                strength: 0.3,
            },
        ],
    )
    .expect("valid 3f");
    let circuit3 = world_circuit(&spec3).expect("circuit3");
    assert_eq!(circuit3.num_qubits(), 3);
    assert_eq!(circuit3.num_clbits(), 0);
    for op in circuit3.ops() {
        assert!(
            matches!(
                op,
                Op::Gate {
                    gate: Gate::Ry(_),
                    ..
                } | Op::Cx { .. }
            ),
            "unexpected op in world circuit: {op:?}"
        );
    }
    let got3 = world_distribution(&spec3).expect("dist3");
    let expected3 = closed_form_world_distribution(&spec3);
    assert_probs_close(&got3, &expected3, 1e-12, "3f multi-link from>to");

    // 5-factor spec with chains, shared target, from > to, negative and zero-strength links.
    let spec5 = WorldSpec::new(
        vec![
            make_factor("storm", 0.3),
            make_factor("patrols", 0.5),
            make_factor("traps", 0.2),
            make_factor("richness", 0.4),
            make_factor("fog", 0.65),
        ],
        vec![
            Link {
                from: 0,
                to: 1,
                strength: 0.35,
            },
            Link {
                from: 4,
                to: 1,
                strength: -0.2,
            },
            Link {
                from: 3,
                to: 2,
                strength: 0.5,
            },
            Link {
                from: 1,
                to: 2,
                strength: 0.15,
            },
            Link {
                from: 4,
                to: 0,
                strength: -0.4,
            },
            Link {
                from: 2,
                to: 3,
                strength: 0.0,
            },
        ],
    )
    .expect("valid 5f");
    let got5 = world_distribution(&spec5).expect("dist5");
    let expected5 = closed_form_world_distribution(&spec5);
    assert_probs_close(&got5, &expected5, 1e-12, "5f multi-link");
}

#[test]
fn world_conditional_probabilities_strength_for_and_zero_strength() {
    // Conditional probabilities of a linked pair match sin^2((theta_to + strength * pi) / 2).
    let cases = [
        (0.4, 0.2, 0.35),
        (0.65, 0.8, -0.5),
        (0.3, 0.5, 0.25),
        (0.5, 0.1, 0.9),
    ];
    for (p_from, p_to, strength) in cases {
        let spec = WorldSpec::new(
            vec![make_factor("from", p_from), make_factor("to", p_to)],
            vec![Link {
                from: 0,
                to: 1,
                strength,
            }],
        )
        .expect("valid pair");
        let dist = world_distribution(&spec).expect("dist");

        // Index bit 0 is `from`, bit 1 is `to`.
        let p_from_1 = dist[0b01] + dist[0b11];
        let p_from_0 = dist[0b00] + dist[0b10];
        let p_to_given_from_1 = dist[0b11] / p_from_1;
        let p_to_given_from_0 = dist[0b10] / p_from_0;

        let theta_to = 2.0 * p_to.sqrt().asin();
        let expected_on = ((theta_to + strength * PI) * 0.5).sin().powi(2);

        assert!(
            (p_to_given_from_1 - expected_on).abs() < 1e-12,
            "pair ({p_from}, {p_to}, {strength}): P(to=1|from=1) got {p_to_given_from_1}, expected {expected_on}"
        );
        assert!(
            (p_to_given_from_0 - p_to).abs() < 1e-12,
            "pair ({p_from}, {p_to}, {strength}): P(to=1|from=0) got {p_to_given_from_0}, expected {p_to}"
        );
    }

    // strength_for round-trips across interior and boundary conditional probabilities.
    let round_trip_cases = [
        (0.2, 0.75),
        (0.8, 0.15),
        (0.5, 0.5),
        (0.0, 1.0),
        (1.0, 0.0),
        (0.25, 0.0),
        (0.25, 1.0),
        (0.0, 0.4),
        (1.0, 0.6),
    ];
    for (prior_to, p_if_on) in round_trip_cases {
        let s = strength_for(prior_to, p_if_on).expect("valid strength_for");
        assert!(
            (-1.0..=1.0).contains(&s),
            "strength_for({prior_to}, {p_if_on}) = {s} out of [-1, 1]"
        );

        let spec = WorldSpec::new(
            vec![make_factor("src", 0.5), make_factor("dst", prior_to)],
            vec![Link {
                from: 0,
                to: 1,
                strength: s,
            }],
        )
        .expect("valid round-trip spec");
        let dist = world_distribution(&spec).expect("dist");
        let p_src_1 = dist[0b01] + dist[0b11];
        let got = dist[0b11] / p_src_1;
        assert!(
            (got - p_if_on).abs() < 1e-12,
            "round-trip ({prior_to}, {p_if_on}): got {got}, diff {}",
            (got - p_if_on).abs()
        );
    }

    // Strength 0 gives the exact product of priors and emits no link gates.
    let priors = [0.2, 0.65, 0.4];
    let spec_zero = WorldSpec::new(
        vec![
            make_factor("a", priors[0]),
            make_factor("b", priors[1]),
            make_factor("c", priors[2]),
        ],
        vec![
            Link {
                from: 0,
                to: 1,
                strength: 0.0,
            },
            Link {
                from: 2,
                to: 0,
                strength: 0.0,
            },
        ],
    )
    .expect("valid zero-strength spec");
    let circuit_zero = world_circuit(&spec_zero).expect("circuit");
    assert_eq!(
        circuit_zero.ops().len(),
        3,
        "strength-0 links must be skipped"
    );

    let dist_zero = world_distribution(&spec_zero).expect("dist");
    let mut expected_product = vec![0.0_f64; 8];
    for (idx, slot) in expected_product.iter_mut().enumerate() {
        let mut p = 1.0;
        for (bit, &prior) in priors.iter().enumerate() {
            p *= if ((idx >> bit) & 1) == 1 {
                prior
            } else {
                1.0 - prior
            };
        }
        *slot = p;
    }
    assert_probs_close(&dist_zero, &expected_product, 1e-12, "strength 0 product");
}

#[test]
fn loot_distribution_matches_independent_closed_form_and_luck_zero() {
    assert_eq!(LOOT_ANGLE, PINNED_LOOT_ANGLE);

    let table2 = LootTable::new(vec![make_item("scrap", 3.0), make_item("relic", 1.0)])
        .expect("2-item table");
    let table4 = LootTable::sample();
    let table8 = LootTable::new(
        [40.0, 22.0, 14.0, 9.0, 6.0, 4.5, 3.0, 1.5]
            .into_iter()
            .enumerate()
            .map(|(i, w)| make_item(&format!("tier-{i}"), w))
            .collect(),
    )
    .expect("8-item table");
    let table16 = LootTable::new(
        (0..16)
            .map(|i| {
                let w = 16.0 / (i as f64 + 1.0);
                make_item(&format!("item-{i}"), w)
            })
            .collect(),
    )
    .expect("16-item table");

    let tables = [
        ("2-item", &table2),
        ("sample-4", &table4),
        ("8-item", &table8),
        ("16-item", &table16),
    ];
    let lucks = [-1.0, -0.3, 0.0, 0.7, 1.0];

    for (name, table) in tables {
        let weights: Vec<f64> = table.items().iter().map(|i| i.weight).collect();
        let sum: f64 = weights.iter().sum();
        let normalized: Vec<f64> = weights.iter().map(|w| w / sum).collect();

        // Luck 0 matches normalized weights within 1e-12.
        let dist0 = loot_distribution(table, 0.0).expect("luck 0 dist");
        assert_probs_close(&dist0, &normalized, 1e-12, &format!("{name} luck=0"));

        for luck in lucks {
            let circuit = loot_circuit(table, luck).expect("loot circuit");
            assert_eq!(
                circuit.num_qubits(),
                weights.len().trailing_zeros() as usize
            );
            assert_eq!(circuit.num_clbits(), 0);
            let got = loot_distribution(table, luck).expect("loot dist");
            let expected = closed_form_loot_distribution(&weights, luck);
            assert_probs_close(&got, &expected, 1e-12, &format!("{name} luck={luck}"));
        }
    }
}

#[test]
fn loot_sample_table_luck_direction_and_luck_with_world() {
    let sample = LootTable::sample();
    let names: Vec<&str> = sample.items().iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, ["common", "uncommon", "rare", "legendary"]);

    let base = loot_distribution(&sample, 0.0).expect("luck 0");
    let base_leg = base[3];
    assert!((base_leg - 0.05).abs() < 1e-12);

    // Positive luck raises P(legendary) and negative luck lowers it for |luck| up to 1.
    let mut prev_leg = -1.0_f64;
    for luck in [
        -1.0, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0,
    ] {
        let dist = loot_distribution(&sample, luck).expect("dist");
        let p_leg = dist[3];
        if luck < 0.0 {
            assert!(
                p_leg < base_leg,
                "negative luck {luck} must lower P(legendary): got {p_leg} vs base {base_leg}"
            );
        } else if luck > 0.0 {
            assert!(
                p_leg > base_leg,
                "positive luck {luck} must raise P(legendary): got {p_leg} vs base {base_leg}"
            );
        }
        assert!(
            p_leg > prev_leg,
            "P(legendary) must increase strictly with luck at {luck}: {p_leg} <= {prev_leg}"
        );
        prev_leg = p_leg;
    }

    // luck_with_world adjusts when factor is on, preserves when off, and clamps to [-1, 1].
    let det_spec = WorldSpec::new(
        vec![make_factor("richness", 1.0), make_factor("drought", 0.0)],
        vec![],
    )
    .expect("deterministic world spec");
    let world = generate_world(7, "world:det", &det_spec).expect("world");
    assert_eq!(world.get("richness"), Some(true));
    assert_eq!(world.get("drought"), Some(false));
    assert_eq!(world.values(), &[true, false]);
    assert_eq!(world.get("missing"), None);

    assert!((luck_with_world(0.3, &world, "richness", 0.4).expect("on") - 0.7).abs() < 1e-12);
    assert!((luck_with_world(0.3, &world, "drought", 0.4).expect("off") - 0.3).abs() < 1e-12);
    assert_eq!(
        luck_with_world(0.8, &world, "richness", 0.5).expect("clamp high"),
        1.0
    );
    assert_eq!(
        luck_with_world(-0.7, &world, "richness", -0.6).expect("clamp low"),
        -1.0
    );
}

#[test]
fn world_and_loot_error_cases() {
    // Empty world and too many factors.
    assert_eq!(
        WorldSpec::new(vec![], vec![]),
        Err(DirectorError::EmptyWorld)
    );
    let too_many: Vec<Factor> = (0..=MAX_WORLD_FACTORS)
        .map(|i| make_factor(&format!("f{i}"), 0.5))
        .collect();
    assert_eq!(
        WorldSpec::new(too_many, vec![]),
        Err(DirectorError::TooManyFactors {
            len: MAX_WORLD_FACTORS + 1,
            max: MAX_WORLD_FACTORS,
        })
    );

    // Empty and duplicate factor names.
    assert_eq!(
        WorldSpec::new(vec![make_factor("ok", 0.5), make_factor("", 0.5)], vec![]),
        Err(DirectorError::EmptyFactorName { index: 1 })
    );
    assert_eq!(
        WorldSpec::new(
            vec![make_factor("storm", 0.3), make_factor("storm", 0.7)],
            vec![]
        ),
        Err(DirectorError::DuplicateFactorName {
            name: "storm".to_owned(),
        })
    );

    // Invalid priors in WorldSpec::new and strength_for.
    for bad in [-0.01, 1.01, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            WorldSpec::new(vec![make_factor("storm", bad)], vec![]),
            Err(DirectorError::InvalidPrior { value: bad })
        );
        assert_eq!(
            strength_for(bad, 0.5),
            Err(DirectorError::InvalidPrior { value: bad })
        );
        assert_eq!(
            strength_for(0.5, bad),
            Err(DirectorError::UnreachableConditionalProbability { value: bad })
        );
    }
    assert!(matches!(
        WorldSpec::new(vec![make_factor("storm", f64::NAN)], vec![]),
        Err(DirectorError::InvalidPrior { value }) if value.is_nan()
    ));
    assert!(matches!(
        strength_for(f64::NAN, 0.5),
        Err(DirectorError::InvalidPrior { value }) if value.is_nan()
    ));
    assert!(matches!(
        strength_for(0.5, f64::NAN),
        Err(DirectorError::UnreachableConditionalProbability { value }) if value.is_nan()
    ));

    // Link out of range, self-link, invalid link strength.
    let two_factors = || vec![make_factor("a", 0.5), make_factor("b", 0.5)];
    assert_eq!(
        WorldSpec::new(
            two_factors(),
            vec![Link {
                from: 2,
                to: 0,
                strength: 0.2,
            }]
        ),
        Err(DirectorError::LinkIndexOutOfRange {
            link: 0,
            index: 2,
            len: 2,
        })
    );
    assert_eq!(
        WorldSpec::new(
            two_factors(),
            vec![Link {
                from: 0,
                to: 5,
                strength: 0.2,
            }]
        ),
        Err(DirectorError::LinkIndexOutOfRange {
            link: 0,
            index: 5,
            len: 2,
        })
    );
    assert_eq!(
        WorldSpec::new(
            two_factors(),
            vec![Link {
                from: 1,
                to: 1,
                strength: 0.2,
            }]
        ),
        Err(DirectorError::SelfLink { link: 0, factor: 1 })
    );
    for bad_s in [-1.01, 1.01, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            WorldSpec::new(
                two_factors(),
                vec![Link {
                    from: 0,
                    to: 1,
                    strength: bad_s,
                }]
            ),
            Err(DirectorError::InvalidLinkStrength { value: bad_s })
        );
    }
    assert!(matches!(
        WorldSpec::new(
            two_factors(),
            vec![Link {
                from: 0,
                to: 1,
                strength: f64::NAN,
            }]
        ),
        Err(DirectorError::InvalidLinkStrength { value }) if value.is_nan()
    ));

    // Unknown factor in World::get and luck_with_world.
    let spec = WorldSpec::new(two_factors(), vec![]).expect("valid");
    let world = generate_world(1, "w", &spec).expect("world");
    assert_eq!(world.get("unknown"), None);
    assert_eq!(
        luck_with_world(0.2, &world, "unknown", 0.3),
        Err(DirectorError::UnknownFactor {
            name: "unknown".to_owned(),
        })
    );

    // Loot table size validation (including 3 items).
    for bad_len in [0usize, 1, 3, 5, 6, 7, 9, 15, 17, 32] {
        let items: Vec<LootItem> = (0..bad_len)
            .map(|i| make_item(&format!("item-{i}"), 1.0))
            .collect();
        assert_eq!(
            LootTable::new(items),
            Err(DirectorError::InvalidLootTableSize { len: bad_len })
        );
    }

    // Loot table weight validation.
    assert_eq!(
        LootTable::new(vec![make_item("a", -0.5), make_item("b", 1.0)]),
        Err(DirectorError::InvalidWeight {
            index: 0,
            value: -0.5,
        })
    );
    assert!(matches!(
        LootTable::new(vec![make_item("a", 1.0), make_item("b", f64::NAN)]),
        Err(DirectorError::InvalidWeight { index: 1, value }) if value.is_nan()
    ));
    assert_eq!(
        LootTable::new(vec![make_item("a", 0.0), make_item("b", 0.0)]),
        Err(DirectorError::ZeroTotalWeight)
    );

    // Invalid luck in loot_circuit, loot_distribution, roll_loot and luck_with_world.
    let sample = LootTable::sample();
    for bad_luck in [-1.01, 1.01, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            loot_circuit(&sample, bad_luck),
            Err(DirectorError::InvalidLuck { value: bad_luck })
        );
        assert_eq!(
            loot_distribution(&sample, bad_luck),
            Err(DirectorError::InvalidLuck { value: bad_luck })
        );
        assert_eq!(
            roll_loot(1, "loot", 0, &sample, bad_luck),
            Err(DirectorError::InvalidLuck { value: bad_luck })
        );
        assert_eq!(
            luck_with_world(bad_luck, &world, "a", 0.1),
            Err(DirectorError::InvalidLuck { value: bad_luck })
        );
    }
    assert!(matches!(
        loot_circuit(&sample, f64::NAN),
        Err(DirectorError::InvalidLuck { value }) if value.is_nan()
    ));
    assert!(matches!(
        luck_with_world(0.2, &world, "a", f64::NAN),
        Err(DirectorError::InvalidLuck { value }) if value.is_nan()
    ));
    assert_eq!(
        luck_with_world(0.2, &world, "a", f64::INFINITY),
        Err(DirectorError::InvalidLuck {
            value: f64::INFINITY,
        })
    );

    // Display and Error::source coverage for every new DirectorError variant.
    let errs = [
        DirectorError::EmptyWorld,
        DirectorError::TooManyFactors { len: 17, max: 16 },
        DirectorError::EmptyFactorName { index: 0 },
        DirectorError::DuplicateFactorName {
            name: "storm".to_owned(),
        },
        DirectorError::InvalidPrior { value: 1.5 },
        DirectorError::LinkIndexOutOfRange {
            link: 0,
            index: 3,
            len: 2,
        },
        DirectorError::SelfLink { link: 0, factor: 1 },
        DirectorError::InvalidLinkStrength { value: 2.0 },
        DirectorError::UnknownFactor {
            name: "missing".to_owned(),
        },
        DirectorError::UnreachableConditionalProbability { value: -0.2 },
        DirectorError::InvalidLootTableSize { len: 3 },
        DirectorError::InvalidLuck { value: 1.5 },
    ];
    for err in errs {
        assert!(!err.to_string().is_empty());
        assert!(err.source().is_none());
    }
}

#[test]
fn world_and_loot_determinism_order_independence_and_max_size() {
    let spec = WorldSpec::new(
        vec![
            make_factor("storm", 0.35),
            make_factor("patrols", 0.5),
            make_factor("richness", 0.25),
        ],
        vec![
            Link {
                from: 0,
                to: 1,
                strength: 0.4,
            },
            Link {
                from: 2,
                to: 0,
                strength: -0.3,
            },
        ],
    )
    .expect("valid spec");
    let sample = LootTable::sample();

    // Equal inputs produce identical worlds and loot rolls.
    let w1 = generate_world(2026, "world:region-7", &spec).expect("w1");
    let w2 = generate_world(2026, "world:region-7", &spec).expect("w2");
    assert_eq!(w1, w2);

    let l1 = roll_loot(2026, "loot:chest-3", 9, &sample, 0.45).expect("l1");
    let l2 = roll_loot(2026, "loot:chest-3", 9, &sample, 0.45).expect("l2");
    assert_eq!(l1, l2);

    // 100 keys evaluated forward and reversed give identical results for world and loot.
    let keys: Vec<String> = (0..100).map(|i| format!("region:{i}")).collect();
    let world_fwd: Vec<_> = keys
        .iter()
        .map(|k| generate_world(4242, k, &spec).expect("world fwd"))
        .collect();
    let mut world_rev = Vec::with_capacity(100);
    for k in keys.iter().rev() {
        world_rev.push(generate_world(4242, k, &spec).expect("world rev"));
    }
    world_rev.reverse();
    assert_eq!(world_fwd, world_rev);

    let loot_fwd: Vec<usize> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| roll_loot(4242, k, i as u64, &sample, 0.35).expect("loot fwd"))
        .collect();
    let mut loot_rev = vec![0usize; 100];
    for (i, k) in keys.iter().enumerate().rev() {
        loot_rev[i] = roll_loot(4242, k, i as u64, &sample, 0.35).expect("loot rev");
    }
    assert_eq!(loot_fwd, loot_rev);

    // Maximum world size (16 factors) constructs and generates cleanly.
    let max_factors: Vec<Factor> = (0..MAX_WORLD_FACTORS)
        .map(|i| make_factor(&format!("f{i}"), 0.25 + 0.02 * i as f64))
        .collect();
    let max_spec = WorldSpec::new(
        max_factors,
        vec![Link {
            from: 0,
            to: MAX_WORLD_FACTORS - 1,
            strength: 0.3,
        }],
    )
    .expect("16-factor spec");
    let max_world = generate_world(99, "world:max", &max_spec).expect("16-factor world");
    assert_eq!(max_world.values().len(), MAX_WORLD_FACTORS);
}

#[test]
fn roll_loot_and_world_frequencies_within_five_sigma() {
    const N: usize = 20_000;

    // 20,000 counters for roll_loot on LootTable::sample() at luck = 0.5.
    let sample = LootTable::sample();
    let luck = 0.5;
    let exact_loot = loot_distribution(&sample, luck).expect("exact loot dist");
    let mut loot_counts = vec![0usize; sample.items().len()];
    for counter in 0..N as u64 {
        let idx = roll_loot(31415, "loot:stats", counter, &sample, luck).expect("roll");
        loot_counts[idx] += 1;
    }
    for (i, &p) in exact_loot.iter().enumerate() {
        let freq = loot_counts[i] as f64 / N as f64;
        let sigma = (p * (1.0 - p) / N as f64).sqrt();
        assert!(
            (freq - p).abs() <= 5.0 * sigma,
            "loot item {i}: observed freq {freq} differs from exact {p} by more than 5 sigma ({})",
            5.0 * sigma
        );
    }

    // 20,000 keys for generate_world: frequency of factor 1 ("richness") being on
    // matches its exact marginal probability from world_distribution within 5 sigma.
    let spec = WorldSpec::new(
        vec![
            make_factor("storm", 0.45),
            make_factor("richness", 0.3),
            make_factor("traps", 0.55),
        ],
        vec![
            Link {
                from: 0,
                to: 1,
                strength: 0.35,
            },
            Link {
                from: 2,
                to: 1,
                strength: -0.2,
            },
        ],
    )
    .expect("valid world spec");
    let exact_world = world_distribution(&spec).expect("exact world dist");
    let expected_marginal: f64 = exact_world
        .iter()
        .enumerate()
        .filter(|&(idx, _)| ((idx >> 1) & 1) == 1)
        .map(|(_, &p)| p)
        .sum();

    let mut on_count = 0usize;
    for i in 0..N {
        let key = format!("world:sample-{i}");
        let world = generate_world(27182, &key, &spec).expect("world");
        if world.get("richness").expect("factor exists") {
            on_count += 1;
        }
    }
    let observed = on_count as f64 / N as f64;
    let sigma = (expected_marginal * (1.0 - expected_marginal) / N as f64).sqrt();
    assert!(
        (observed - expected_marginal).abs() <= 5.0 * sigma,
        "world marginal: observed freq {observed} differs from exact {expected_marginal} by more than 5 sigma ({})",
        5.0 * sigma
    );
}
