//! Runs the examples in `examples/`, so the user guide that shows them stays correct.

#[path = "../examples/director.rs"]
mod director;

use qcore_director::{
    luck_with_world, strength_for, Director, Disposition, Event, EventKind, Factor, Intent, Link,
    LootTable, ReplayError, ReplayReport, WorldSpec,
};

#[test]
fn director_example_runs() {
    director::main().unwrap();
}

#[test]
fn director_example_facts_match_guide() {
    let mut dir = Director::new(42);
    dir.set_disposition("goblin", Disposition::new([0.1, 0.5, 0.2, 0.2]).unwrap())
        .unwrap();
    dir.push_event("goblin", Event::new(EventKind::PlayerNear, 0.8).unwrap())
        .unwrap();
    let intent = dir.decide("goblin").unwrap();
    assert_eq!(intent, Intent::Chase);

    let pack = dir
        .decide_pack("pack_1", &["goblin", "scout"], 0.7)
        .unwrap();
    assert_eq!(pack, vec![Intent::Chase, Intent::Chase]);

    let link_strength = strength_for(0.25, 0.75).unwrap();
    let spec = WorldSpec::new(
        vec![
            Factor {
                name: "storm".into(),
                prior: 0.8,
            },
            Factor {
                name: "richness".into(),
                prior: 0.25,
            },
        ],
        vec![Link {
            from: 0,
            to: 1,
            strength: link_strength,
        }],
    )
    .unwrap();
    let world = dir.generate_world("world_1", &spec).unwrap();

    let table = LootTable::sample();
    let luck = luck_with_world(0.2, &world, "richness", 0.4).unwrap();
    let _idx = dir.roll_loot("chest_1", &table, luck).unwrap();

    let log = dir.log();
    let report = Director::replay(&log).unwrap();
    assert_eq!(
        report,
        ReplayReport {
            lines: 9,
            decisions: 4,
        }
    );

    let tampered = log.replacen("decide goblin 0 Chase", "decide goblin 0 Patrol", 1);
    assert_ne!(tampered, log);
    let err = Director::replay(&tampered).unwrap_err();
    assert_eq!(
        err,
        ReplayError::Mismatch {
            line: 6,
            logged: "Patrol".into(),
            replayed: "Chase".into(),
        }
    );
}
