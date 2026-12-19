//! Stateful [`Director`] combining keyed dispositions, events, counters and a
//! versioned replay log.

use std::collections::HashMap;

use crate::intent::validate_decoherence;
use crate::log::{
    format_decide, format_decoherence, format_disposition, format_event, format_header,
    format_loot, format_pack, format_world, replay_log, validate_factor_name, validate_key,
    ReplayError, ReplayReport,
};
use crate::{
    decide_intent_with_decoherence, decide_pack_with_decoherence, generate_world, roll_loot,
    DirectorError, Disposition, Event, Intent, LootTable, World, WorldSpec,
};

/// Stateful quantum game director that tracks per-key dispositions,
/// decoherence strengths, pending events, decision counters and a versioned
/// text replay log.
///
/// Every call that changes state or makes a decision appends one line to the
/// internal log. The log format is versioned (`qcore-director-log 1` plus the
/// crate's `CARGO_PKG_VERSION`), because outcomes are guaranteed reproducible
/// only for the Q-Core version that wrote the log.
///
/// Stream seeds are keyed independently (design D1), so lines belonging to
/// independent keys may be regrouped in any order as long as each key's own
/// lines preserve their relative order. A `pack` line depends on the earlier
/// `disposition`, `decoherence` and `event` lines of its member keys, because
/// it reads those members' state and drains their pending events.
#[derive(Clone, Debug)]
pub struct Director {
    run_seed: u64,
    dispositions: HashMap<String, Disposition>,
    decoherences: HashMap<String, f64>,
    pending_events: HashMap<String, Vec<Event>>,
    counters: HashMap<String, u64>,
    lines: Vec<String>,
}

impl Director {
    /// Creates a new director for `run_seed`, initialising the replay log with
    /// the three header lines (`qcore-director-log 1`, `version`, `seed`).
    pub fn new(run_seed: u64) -> Self {
        Director {
            run_seed,
            dispositions: HashMap::new(),
            decoherences: HashMap::new(),
            pending_events: HashMap::new(),
            counters: HashMap::new(),
            lines: format_header(run_seed),
        }
    }

    /// Returns the run seed this director was created with.
    pub fn run_seed(&self) -> u64 {
        self.run_seed
    }

    /// Returns the replay log as lines joined with `\n` and one trailing `\n`.
    pub fn log(&self) -> String {
        let mut out = self.lines.join("\n");
        out.push('\n');
        out
    }

    /// Returns the current decision counter for `key` (`0` if unset).
    pub(crate) fn counter(&self, key: &str) -> u64 {
        self.counters.get(key).copied().unwrap_or(0)
    }

    /// Returns the current [`Disposition`] for `key`, or [`Disposition::default()`] when unset.
    pub fn disposition(&self, key: &str) -> Disposition {
        self.dispositions.get(key).copied().unwrap_or_default()
    }

    /// Returns the decoherence strength for `key` (`0.0` when unset).
    pub fn decoherence(&self, key: &str) -> f64 {
        self.decoherences.get(key).copied().unwrap_or(0.0)
    }

    /// Returns the pending [`Event`]s queued for `key` since its last decision.
    pub fn pending_events(&self, key: &str) -> &[Event] {
        self.pending_events
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Computes the exact intent probability distribution
    /// `[Patrol, Chase, Flee, Ambush]` that [`decide`](Director::decide) draws
    /// from for `key`: its current disposition and pending events, mixed by
    /// its decoherence strength `d` into `(1 - d) * P + d / 4`. Drains no
    /// events and writes nothing to the log.
    pub fn intent_distribution(&self, key: &str) -> Result<[f64; 4], DirectorError> {
        validate_key(key)?;
        crate::intent_distribution_with_decoherence(
            &self.disposition(key),
            self.pending_events(key),
            self.decoherence(key),
        )
    }

    /// Sets the base [`Disposition`] for `key` and appends a `disposition` line
    /// to the log.
    ///
    /// A key is valid when it is non-empty and contains no whitespace, `,` or
    /// `#`; otherwise returns [`DirectorError::InvalidKey`] without mutating
    /// state.
    pub fn set_disposition(
        &mut self,
        key: &str,
        disposition: Disposition,
    ) -> Result<(), DirectorError> {
        validate_key(key)?;
        self.dispositions.insert(key.to_owned(), disposition);
        self.lines.push(format_disposition(key, &disposition));
        Ok(())
    }

    /// Sets the decoherence strength `d` for `key` and appends a `decoherence`
    /// line to the log.
    ///
    /// The strength persists for the key, like its disposition: every later
    /// decision of `key`, alone or as a pack member, passes its intent
    /// register through a two-qubit depolarizing channel of strength `d`
    /// before it is measured. `0.0` (the default) keeps the decision path
    /// without decoherence. Returns [`DirectorError::InvalidKey`] or
    /// [`DirectorError::InvalidDecoherence`] (not finite or outside
    /// `0.0..=1.0`) without mutating state.
    pub fn set_decoherence(&mut self, key: &str, decoherence: f64) -> Result<(), DirectorError> {
        validate_key(key)?;
        validate_decoherence(decoherence)?;
        self.decoherences.insert(key.to_owned(), decoherence);
        self.lines.push(format_decoherence(key, decoherence));
        Ok(())
    }

    /// Appends `event` to `key`'s pending event list and logs an `event` line.
    ///
    /// Validates both `key` and `event.magnitude` (rejecting non-finite values
    /// or magnitudes outside `0.0..=MAX_EVENT_MAGNITUDE`) before mutating
    /// state.
    pub fn push_event(&mut self, key: &str, event: Event) -> Result<(), DirectorError> {
        validate_key(key)?;
        let validated = Event::new(event.kind, event.magnitude)?;
        self.pending_events
            .entry(key.to_owned())
            .or_default()
            .push(validated);
        self.lines.push(format_event(key, validated));
        Ok(())
    }

    /// Samples an [`Intent`] for `key` using its current [`Disposition`]
    /// (or [`Disposition::default()`] when unset), decoherence strength,
    /// pending events and decision counter.
    ///
    /// On success, drains `key`'s pending events, advances `key`'s counter by
    /// one and appends a `decide` line to the log.
    pub fn decide(&mut self, key: &str) -> Result<Intent, DirectorError> {
        validate_key(key)?;
        let counter = self.counter(key);
        let next_counter =
            counter
                .checked_add(1)
                .ok_or_else(|| DirectorError::CounterOverflow {
                    key: key.to_owned(),
                })?;
        let disposition = self.dispositions.get(key).copied().unwrap_or_default();
        let pending = self
            .pending_events
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let intent = decide_intent_with_decoherence(
            self.run_seed,
            key,
            counter,
            &disposition,
            pending,
            self.decoherence(key),
        )?;

        if let Some(events) = self.pending_events.get_mut(key) {
            events.clear();
        }
        self.counters.insert(key.to_owned(), next_counter);
        self.lines.push(format_decide(key, counter, intent));
        Ok(intent)
    }

    /// Samples correlated [`Intent`]s for `member_keys` using `pack_key`'s
    /// counter and coupling `strength`.
    ///
    /// Reads each member's current [`Disposition`] (default when unset),
    /// decoherence strength and pending events. On success, drains every member's pending events,
    /// advances `pack_key`'s counter by one (leaving member counters
    /// untouched) and appends a `pack` line to the log.
    pub fn decide_pack(
        &mut self,
        pack_key: &str,
        member_keys: &[&str],
        strength: f64,
    ) -> Result<Vec<Intent>, DirectorError> {
        validate_key(pack_key)?;
        for &member in member_keys {
            validate_key(member)?;
        }

        let counter = self.counter(pack_key);
        let next_counter =
            counter
                .checked_add(1)
                .ok_or_else(|| DirectorError::CounterOverflow {
                    key: pack_key.to_owned(),
                })?;

        let dispositions: Vec<Disposition> = member_keys
            .iter()
            .map(|&member| self.dispositions.get(member).copied().unwrap_or_default())
            .collect();
        let events: Vec<Vec<Event>> = member_keys
            .iter()
            .map(|&member| self.pending_events.get(member).cloned().unwrap_or_default())
            .collect();

        let decoherences: Vec<f64> = member_keys
            .iter()
            .map(|&member| self.decoherence(member))
            .collect();

        let intents = decide_pack_with_decoherence(
            self.run_seed,
            pack_key,
            counter,
            &dispositions,
            &events,
            &decoherences,
            strength,
        )?;

        for &member in member_keys {
            if let Some(pending) = self.pending_events.get_mut(member) {
                pending.clear();
            }
        }
        self.counters.insert(pack_key.to_owned(), next_counter);
        self.lines.push(format_pack(
            pack_key,
            counter,
            strength,
            member_keys,
            &intents,
        ));
        Ok(intents)
    }

    /// Generates a [`World`] from `spec` using `(run_seed, key)` directly (with
    /// no counter; counters are not read or modified) and appends a `world`
    /// line to the log.
    ///
    /// Both `key` and every factor name in `spec` are validated so they cannot
    /// collide with log delimiters (factor names must hold no whitespace, `,`,
    /// `:`, `=` or `>`).
    pub fn generate_world(&mut self, key: &str, spec: &WorldSpec) -> Result<World, DirectorError> {
        validate_key(key)?;
        for factor in spec.factors() {
            validate_factor_name(&factor.name)?;
        }

        let world = generate_world(self.run_seed, key, spec)?;
        self.lines.push(format_world(key, spec, &world));
        Ok(world)
    }

    /// Rolls an item index from `table` at `luck` using `key`'s counter,
    /// advances `key`'s counter by one and appends a `loot` line to the log.
    ///
    /// Item names are omitted from the log because they do not affect the
    /// sampled index; replay reconstructs the table with placeholder names
    /// `item0`, `item1`, …
    pub fn roll_loot(
        &mut self,
        key: &str,
        table: &LootTable,
        luck: f64,
    ) -> Result<usize, DirectorError> {
        validate_key(key)?;
        let counter = self.counter(key);
        let next_counter =
            counter
                .checked_add(1)
                .ok_or_else(|| DirectorError::CounterOverflow {
                    key: key.to_owned(),
                })?;

        let index = roll_loot(self.run_seed, key, counter, table, luck)?;
        self.counters.insert(key.to_owned(), next_counter);
        self.lines
            .push(format_loot(key, counter, luck, table, index));
        Ok(index)
    }

    /// Replays a versioned director log and verifies every counter and
    /// decision outcome.
    ///
    /// The log format is versioned (`qcore-director-log 1`, matching crate
    /// `version`, and `seed`). A `pack` line depends on the earlier
    /// `disposition`, `decoherence` and `event` lines of its member keys;
    /// lines of independent keys may be regrouped in any order as long as each
    /// key's own lines keep their order.
    ///
    /// Never panics on arbitrary UTF-8 input.
    pub fn replay(text: &str) -> Result<ReplayReport, ReplayError> {
        replay_log(text).map(|(_, report)| report)
    }

    /// Replays a versioned director log like [`Director::replay`], returning
    /// both the reconstructed [`Director`] (whose [`log`](Director::log)
    /// matches `text` on canonical logs) and the [`ReplayReport`].
    ///
    /// The log format is versioned (`qcore-director-log 1`, matching crate
    /// `version`, and `seed`). A `pack` line depends on the earlier
    /// `disposition`, `decoherence` and `event` lines of its member keys;
    /// lines of independent keys may be regrouped in any order as long as each
    /// key's own lines keep their order.
    ///
    /// Never panics on arbitrary UTF-8 input.
    pub fn from_log(text: &str) -> Result<(Self, ReplayReport), ReplayError> {
        replay_log(text)
    }
}
