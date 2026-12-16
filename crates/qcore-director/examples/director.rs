//! Run the quantum director: enemy intent, a correlated pack, a world,
//! luck-adjusted loot, and log replay with tamper detection.
//!
//! `cargo run -p qcore-director --example director`

use qcore_director::{
    luck_with_world, strength_for, Director, Disposition, Event, EventKind, Factor, Link,
    LootTable, ReplayError, WorldSpec,
};

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dir = Director::new(42);

    // Single-enemy intent: base disposition nudged by a PlayerNear event.
    dir.set_disposition("goblin", Disposition::new([0.1, 0.5, 0.2, 0.2])?)?;
    dir.push_event("goblin", Event::new(EventKind::PlayerNear, 0.8)?)?;
    let intent = dir.decide("goblin")?;
    println!("goblin intent: {intent}");

    // Correlated two-member pack.
    let pack = dir.decide_pack("pack_1", &["goblin", "scout"], 0.7)?;
    println!("pack intents: {pack:?}");

    // Two-factor world: a storm lifts richness from 0.25 to 0.75.
    let link_strength = strength_for(0.25, 0.75)?;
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
    )?;
    let world = dir.generate_world("world_1", &spec)?;
    println!(
        "world: storm={}, richness={}",
        world.get("storm").expect("storm is in spec"),
        world.get("richness").expect("richness is in spec"),
    );

    // Loot roll with world richness folded into luck.
    let table = LootTable::sample();
    let luck = luck_with_world(0.2, &world, "richness", 0.4)?;
    let idx = dir.roll_loot("chest_1", &table, luck)?;
    println!("loot: {} (luck {luck:.1})", table.items()[idx].name);

    // Replay verifies every counter and outcome; tampering reports the line.
    let log = dir.log();
    print!("\n{log}\n");

    let report = Director::replay(&log)?;
    println!(
        "replay ok: {} lines, {} decisions",
        report.lines, report.decisions
    );

    let tampered = log.replacen("decide goblin 0 Chase", "decide goblin 0 Patrol", 1);
    match Director::replay(&tampered) {
        Err(ReplayError::Mismatch {
            line,
            logged,
            replayed,
        }) => {
            println!("tampered rejected at line {line}: logged {logged}, replayed {replayed}");
        }
        other => return Err(format!("expected mismatch on tampered log, got {other:?}").into()),
    }

    Ok(())
}
