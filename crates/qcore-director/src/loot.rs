//! Loot tables, luck-rotated loot circuits, exact distributions and sampling.

use qcore_ir::Circuit;
use qcore_rt::Session;

use crate::prep::{prepare_distribution, validate_weights};
use crate::world::World;
use crate::{stream_seed, DirectorError};

/// Per-qubit `Ry` rotation scale applied at unit luck (`luck = 1.0`).
///
/// Applied with a positive sign (`Ry(+LOOT_ANGLE * luck)`) on every register
/// qubit so that, under the convention that index `0` is most common and the
/// highest index is rarest, positive luck shifts amplitude toward higher
/// indices (raising `P(legendary)` on [`LootTable::sample`]) and negative luck
/// shifts amplitude toward lower indices (lowering `P(legendary)`).
pub const LOOT_ANGLE: f64 = 0.6;

/// One entry in a [`LootTable`].
#[derive(Clone, Debug, PartialEq)]
pub struct LootItem {
    pub name: String,
    pub weight: f64,
}

/// Validated loot table with `2`, `4`, `8` or `16` items.
///
/// Convention: items are ordered from the most common (index `0`) to the rarest
/// (last index), so that positive luck rotates amplitude toward rarer outcomes.
/// Only power-of-two table sizes (`2`, `4`, `8`, `16`) are accepted because
/// applying `Ry` luck rotations to a padded register would leak probability
/// mass into unused padding outcomes.
#[derive(Clone, Debug, PartialEq)]
pub struct LootTable {
    items: Vec<LootItem>,
}

impl LootTable {
    /// Constructs and validates a [`LootTable`].
    ///
    /// Requires `items.len()` to be `2`, `4`, `8` or `16`, and validates item
    /// weights like [`prepare_distribution`] (finite, non-negative, not all
    /// zero).
    pub fn new(items: Vec<LootItem>) -> Result<Self, DirectorError> {
        if !matches!(items.len(), 2 | 4 | 8 | 16) {
            return Err(DirectorError::InvalidLootTableSize { len: items.len() });
        }
        let weights: Vec<f64> = items.iter().map(|item| item.weight).collect();
        let _ = validate_weights(&weights)?;
        Ok(LootTable { items })
    }

    /// Returns a four-item reference table weighted `[0.55, 0.25, 0.15, 0.05]`
    /// named `"common"`, `"uncommon"`, `"rare"` and `"legendary"`.
    pub fn sample() -> Self {
        LootTable {
            items: vec![
                LootItem {
                    name: "common".to_owned(),
                    weight: 0.55,
                },
                LootItem {
                    name: "uncommon".to_owned(),
                    weight: 0.25,
                },
                LootItem {
                    name: "rare".to_owned(),
                    weight: 0.15,
                },
                LootItem {
                    name: "legendary".to_owned(),
                    weight: 0.05,
                },
            ],
        }
    }

    /// Returns the items in rarity order (index `0` most common, last rarest).
    pub fn items(&self) -> &[LootItem] {
        &self.items
    }
}

fn validate_luck(luck: f64) -> Result<(), DirectorError> {
    if !luck.is_finite() || !(-1.0..=1.0).contains(&luck) {
        return Err(DirectorError::InvalidLuck { value: luck });
    }
    Ok(())
}

/// Builds the loot circuit for `table` at `luck` (`-1.0..=1.0`).
///
/// Prepares the table weights with [`prepare_distribution`] and, when
/// `luck != 0.0`, applies `Ry(+LOOT_ANGLE * luck)` to every register qubit.
pub fn loot_circuit(table: &LootTable, luck: f64) -> Result<Circuit, DirectorError> {
    validate_luck(luck)?;
    let weights: Vec<f64> = table.items.iter().map(|item| item.weight).collect();
    let mut circuit = prepare_distribution(&weights)?;
    if luck != 0.0 {
        let theta = LOOT_ANGLE * luck;
        for qubit in 0..circuit.num_qubits() {
            circuit.ry(theta, qubit)?;
        }
    }
    Ok(circuit)
}

/// Computes the exact item probability distribution for `table` at `luck`.
pub fn loot_distribution(table: &LootTable, luck: f64) -> Result<Vec<f64>, DirectorError> {
    let circuit = loot_circuit(table, luck)?;
    let mut session = Session::new(circuit.num_qubits(), 0)?;
    session.apply(&circuit)?;
    Ok(session.probabilities()?)
}

/// Purely samples a loot item index in `0..table.items().len()` for stream
/// `(run_seed, key, counter)`.
///
/// Builds a fresh [`Session`] seeded with `stream_seed(run_seed, &format!("{key}#{counter}"))`,
/// applies [`loot_circuit`], and measures the register qubits in ascending
/// order.
pub fn roll_loot(
    run_seed: u64,
    key: &str,
    counter: u64,
    table: &LootTable,
    luck: f64,
) -> Result<usize, DirectorError> {
    let circuit = loot_circuit(table, luck)?;
    let num_qubits = circuit.num_qubits();
    let seed = stream_seed(run_seed, &format!("{key}#{counter}"));
    let mut session = Session::new(num_qubits, seed)?;
    session.apply(&circuit)?;

    let mut index = 0usize;
    for qubit in 0..num_qubits {
        let bit = usize::from(session.measure(qubit)?);
        index |= bit << qubit;
    }
    Ok(index)
}

/// Adjusts `luck` by `bonus` when `factor` is active in `world`, clamping the
/// result to `-1.0..=1.0`.
///
/// Returns [`DirectorError::UnknownFactor`] if `world` has no factor named
/// `factor`, or [`DirectorError::InvalidLuck`] if `luck` is outside `-1.0..=1.0`
/// or `bonus` is non-finite.
pub fn luck_with_world(
    luck: f64,
    world: &World,
    factor: &str,
    bonus: f64,
) -> Result<f64, DirectorError> {
    validate_luck(luck)?;
    if !bonus.is_finite() {
        return Err(DirectorError::InvalidLuck { value: bonus });
    }
    let active = world
        .get(factor)
        .ok_or_else(|| DirectorError::UnknownFactor {
            name: factor.to_owned(),
        })?;
    let adjusted = if active { luck + bonus } else { luck };
    Ok(adjusted.clamp(-1.0, 1.0))
}
