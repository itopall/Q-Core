//! Line-based text log formatting and replay verification for [`Director`].
//!
//! # Log format (version 1)
//!
//! Every log is a UTF-8 sequence of `\n`-terminated lines (no blank lines):
//!
//! - Line 1: `qcore-director-log 1` (versioned format header)
//! - Line 2: `version <crate-version>` (results are guaranteed reproducible only
//!   for the Q-Core version that wrote the log)
//! - Line 3: `seed <run_seed>`
//! - Body lines:
//!   - `disposition <key> <w0> <w1> <w2> <w3>`
//!   - `decoherence <key> <d>`
//!   - `event <key> <EventKind> <magnitude>`
//!   - `decide <key> <counter> <Intent>`
//!   - `pack <pack_key> <counter> <strength> <member1,member2,...> <Intent1,Intent2,...>`
//!   - `world <key> f=<name>:<prior>,... l=<from>><to>:<strength>,... <bits>` (or `l=-` when there are no links)
//!   - `loot <key> <counter> <luck> <w0,w1,...> <index>`
//!
//! Floats are formatted with Rust's [`Display`](fmt::Display) (the shortest
//! decimal string that parses back to the exact same `f64` bits) and read back
//! with `str::parse::<f64>`, rejecting non-finite values.
//!
//! # Stream independence and regrouping
//!
//! Because stream seeds are keyed independently (design D1), lines belonging to
//! independent keys may be regrouped or reordered arbitrarily as long as each
//! key's own lines keep their relative order. A `pack` line is the one
//! cross-key dependency: it reads the state of its member keys and drains their
//! pending events, so a `pack` line depends on the earlier `disposition`,
//! `decoherence` and `event` lines of its member keys.
//!
//! The `decoherence` line was added after the format's first release without a
//! new format version: every earlier log still parses and replays, and a build
//! that predates the line rejects a log holding one at that line.

use std::fmt;
use std::str::FromStr;

use crate::{
    Director, DirectorError, Disposition, Event, EventKind, Factor, Intent, Link, LootItem,
    LootTable, World, WorldSpec,
};

pub(crate) const LOG_FORMAT_HEADER: &str = "qcore-director-log";
pub(crate) const LOG_FORMAT_VERSION: &str = "1";
pub(crate) const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Summary returned by [`Director::replay`] and [`Director::from_log`] when
/// every line in a log parses cleanly and reproduces the logged results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Total number of log lines verified, including the three header lines.
    pub lines: usize,
    /// Number of decision lines (`decide`, `pack`, `world`, `loot`) compared.
    pub decisions: usize,
}

/// Errors raised while parsing or verifying a [`Director`] replay log.
///
/// Line numbers are 1-based over the entire log text, including the three-line
/// header.
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayError {
    /// The log ended before the three-line header (`qcore-director-log`,
    /// `version`, `seed`) was complete.
    MissingHeader,
    /// The log header declared an unrecognised format or format version.
    UnsupportedFormat { found: String },
    /// The log was written by a different `qcore-director` version than the
    /// current crate.
    ///
    /// Results are guaranteed reproducible only for the Q-Core version that
    /// wrote the log.
    VersionMismatch { logged: String, current: String },
    /// A log line was blank, truncated or syntactically invalid.
    Malformed { line: usize, reason: String },
    /// A decision line's logged counter did not match the director's expected
    /// counter for that key.
    CounterMismatch {
        line: usize,
        logged: u64,
        expected: u64,
    },
    /// Replaying a decision line produced a different outcome than the logged
    /// result.
    Mismatch {
        line: usize,
        logged: String,
        replayed: String,
    },
    /// A [`Director`] operation rejected the line's domain inputs.
    Director { line: usize, error: DirectorError },
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::MissingHeader => {
                write!(f, "replay log is missing its three-line header")
            }
            ReplayError::UnsupportedFormat { found } => {
                write!(f, "unsupported replay log format {found:?}")
            }
            ReplayError::VersionMismatch { logged, current } => {
                write!(
                    f,
                    "replay log version {logged:?} does not match current version {current:?}"
                )
            }
            ReplayError::Malformed { line, reason } => {
                write!(f, "line {line}: malformed log line: {reason}")
            }
            ReplayError::CounterMismatch {
                line,
                logged,
                expected,
            } => {
                write!(
                    f,
                    "line {line}: counter mismatch (logged {logged}, expected {expected})"
                )
            }
            ReplayError::Mismatch {
                line,
                logged,
                replayed,
            } => {
                write!(
                    f,
                    "line {line}: result mismatch (logged {logged:?}, replayed {replayed:?})"
                )
            }
            ReplayError::Director { line, error } => {
                write!(f, "line {line}: director error: {error}")
            }
        }
    }
}

impl std::error::Error for ReplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            ReplayError::Director { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Validates a director stream or pack key: non-empty and containing no
/// whitespace, `,` or `#`.
pub(crate) fn validate_key(key: &str) -> Result<(), DirectorError> {
    if key.is_empty()
        || key
            .chars()
            .any(|c| c.is_whitespace() || c == ',' || c == '#')
    {
        return Err(DirectorError::InvalidKey {
            key: key.to_owned(),
        });
    }
    Ok(())
}

/// Validates a world factor name for logging: non-empty and containing no
/// whitespace, `,`, `:`, `=` or `>`.
pub(crate) fn validate_factor_name(name: &str) -> Result<(), DirectorError> {
    if name.is_empty()
        || name
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, ',' | ':' | '=' | '>'))
    {
        return Err(DirectorError::InvalidKey {
            key: name.to_owned(),
        });
    }
    Ok(())
}

pub(crate) fn format_header(run_seed: u64) -> Vec<String> {
    vec![
        format!("{LOG_FORMAT_HEADER} {LOG_FORMAT_VERSION}"),
        format!("version {CRATE_VERSION}"),
        format!("seed {run_seed}"),
    ]
}

pub(crate) fn format_disposition(key: &str, disposition: &Disposition) -> String {
    let [w0, w1, w2, w3] = *disposition.weights();
    format!("disposition {key} {w0} {w1} {w2} {w3}")
}

pub(crate) fn format_decoherence(key: &str, decoherence: f64) -> String {
    format!("decoherence {key} {decoherence}")
}

pub(crate) fn format_event(key: &str, event: Event) -> String {
    format!("event {key} {} {}", event.kind, event.magnitude)
}

pub(crate) fn format_decide(key: &str, counter: u64, intent: Intent) -> String {
    format!("decide {key} {counter} {intent}")
}

pub(crate) fn format_intents(intents: &[Intent]) -> String {
    intents
        .iter()
        .map(|intent| intent.as_str())
        .collect::<Vec<_>>()
        .join(",")
}

pub(crate) fn format_pack(
    pack_key: &str,
    counter: u64,
    strength: f64,
    member_keys: &[&str],
    intents: &[Intent],
) -> String {
    let members = member_keys.join(",");
    let results = format_intents(intents);
    format!("pack {pack_key} {counter} {strength} {members} {results}")
}

pub(crate) fn format_bits(values: &[bool]) -> String {
    values.iter().map(|&b| if b { '1' } else { '0' }).collect()
}

pub(crate) fn format_world(key: &str, spec: &WorldSpec, world: &World) -> String {
    let factors = spec
        .factors()
        .iter()
        .map(|f| format!("{}:{}", f.name, f.prior))
        .collect::<Vec<_>>()
        .join(",");
    let links = if spec.links().is_empty() {
        "-".to_owned()
    } else {
        spec.links()
            .iter()
            .map(|l| format!("{}>{}:{}", l.from, l.to, l.strength))
            .collect::<Vec<_>>()
            .join(",")
    };
    let bits = format_bits(world.values());
    format!("world {key} f={factors} l={links} {bits}")
}

pub(crate) fn format_loot(
    key: &str,
    counter: u64,
    luck: f64,
    table: &LootTable,
    index: usize,
) -> String {
    let weights = table
        .items()
        .iter()
        .map(|item| item.weight.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("loot {key} {counter} {luck} {weights} {index}")
}

fn malformed(line: usize, reason: impl Into<String>) -> ReplayError {
    ReplayError::Malformed {
        line,
        reason: reason.into(),
    }
}

fn parse_finite_f64(token: &str, line: usize, field: &str) -> Result<f64, ReplayError> {
    let value = token
        .parse::<f64>()
        .map_err(|_| malformed(line, format!("invalid float for {field}: {token:?}")))?;
    if !value.is_finite() {
        return Err(malformed(
            line,
            format!("non-finite float for {field}: {token:?}"),
        ));
    }
    Ok(value)
}

fn parse_u64(token: &str, line: usize, field: &str) -> Result<u64, ReplayError> {
    token
        .parse::<u64>()
        .map_err(|_| malformed(line, format!("invalid integer for {field}: {token:?}")))
}

fn parse_usize(token: &str, line: usize, field: &str) -> Result<usize, ReplayError> {
    token
        .parse::<usize>()
        .map_err(|_| malformed(line, format!("invalid index for {field}: {token:?}")))
}

fn parse_intent(token: &str, line: usize) -> Result<Intent, ReplayError> {
    Intent::from_str(token).map_err(|_| malformed(line, format!("unknown intent {token:?}")))
}

fn parse_header<'a>(
    lines: &mut impl Iterator<Item = (usize, &'a str)>,
) -> Result<u64, ReplayError> {
    let Some((_, line1)) = lines.next() else {
        return Err(ReplayError::MissingHeader);
    };
    if line1.is_empty() {
        return Err(malformed(1, "blank line"));
    }
    let expected_header = format!("{LOG_FORMAT_HEADER} {LOG_FORMAT_VERSION}");
    if line1 != expected_header {
        let prefix = format!("{LOG_FORMAT_HEADER} ");
        if let Some(rest) = line1.strip_prefix(&prefix) {
            if !rest.is_empty() && !rest.chars().any(char::is_whitespace) {
                return Err(ReplayError::UnsupportedFormat {
                    found: rest.to_owned(),
                });
            }
            return Err(malformed(1, format!("malformed format header {line1:?}")));
        }
        if line1 == LOG_FORMAT_HEADER {
            return Err(malformed(1, "missing format version in header"));
        }
        return Err(ReplayError::UnsupportedFormat {
            found: line1.to_owned(),
        });
    }

    let Some((_, line2)) = lines.next() else {
        return Err(ReplayError::MissingHeader);
    };
    if line2.is_empty() {
        return Err(malformed(2, "blank line"));
    }
    let parts2: Vec<&str> = line2.split(' ').collect();
    if parts2.len() != 2
        || parts2[0] != "version"
        || parts2[1].is_empty()
        || parts2[1].chars().any(char::is_whitespace)
    {
        return Err(malformed(
            2,
            format!("expected 'version <crate-version>', got {line2:?}"),
        ));
    }
    if parts2[1] != CRATE_VERSION {
        return Err(ReplayError::VersionMismatch {
            logged: parts2[1].to_owned(),
            current: CRATE_VERSION.to_owned(),
        });
    }

    let Some((_, line3)) = lines.next() else {
        return Err(ReplayError::MissingHeader);
    };
    if line3.is_empty() {
        return Err(malformed(3, "blank line"));
    }
    let parts3: Vec<&str> = line3.split(' ').collect();
    if parts3.len() != 2 || parts3[0] != "seed" {
        return Err(malformed(
            3,
            format!("expected 'seed <u64>', got {line3:?}"),
        ));
    }
    parse_u64(parts3[1], 3, "seed")
}

fn parse_world_factors(token: &str, line: usize) -> Result<Vec<Factor>, ReplayError> {
    let body = token.strip_prefix("f=").ok_or_else(|| {
        malformed(
            line,
            format!("expected 'f=...' factors field, got {token:?}"),
        )
    })?;
    if body.is_empty() {
        return Err(malformed(line, "empty factors list"));
    }
    let mut factors = Vec::new();
    for entry in body.split(',') {
        let Some((name, prior_str)) = entry.split_once(':') else {
            return Err(malformed(
                line,
                format!("expected '<name>:<prior>' factor entry, got {entry:?}"),
            ));
        };
        if prior_str.contains(':') {
            return Err(malformed(
                line,
                format!("unexpected ':' in factor entry {entry:?}"),
            ));
        }
        validate_factor_name(name).map_err(|error| ReplayError::Director { line, error })?;
        let prior = parse_finite_f64(prior_str, line, "prior")?;
        factors.push(Factor {
            name: name.to_owned(),
            prior,
        });
    }
    Ok(factors)
}

fn parse_world_links(token: &str, line: usize) -> Result<Vec<Link>, ReplayError> {
    let body = token
        .strip_prefix("l=")
        .ok_or_else(|| malformed(line, format!("expected 'l=...' links field, got {token:?}")))?;
    if body == "-" {
        return Ok(Vec::new());
    }
    if body.is_empty() {
        return Err(malformed(
            line,
            "empty links list (expected 'l=-' for none)",
        ));
    }
    let mut links = Vec::new();
    for entry in body.split(',') {
        let Some((pair, strength_str)) = entry.split_once(':') else {
            return Err(malformed(
                line,
                format!("expected '<from>><to>:<strength>' link entry, got {entry:?}"),
            ));
        };
        if strength_str.contains(':') {
            return Err(malformed(
                line,
                format!("unexpected ':' in link entry {entry:?}"),
            ));
        }
        let Some((from_str, to_str)) = pair.split_once('>') else {
            return Err(malformed(
                line,
                format!("expected '<from>><to>' in link entry {entry:?}"),
            ));
        };
        if to_str.contains('>') {
            return Err(malformed(
                line,
                format!("unexpected '>' in link entry {entry:?}"),
            ));
        }
        let from = parse_usize(from_str, line, "link from")?;
        let to = parse_usize(to_str, line, "link to")?;
        let strength = parse_finite_f64(strength_str, line, "link strength")?;
        links.push(Link { from, to, strength });
    }
    Ok(links)
}

fn parse_world_bits(
    token: &str,
    expected_len: usize,
    line: usize,
) -> Result<Vec<bool>, ReplayError> {
    if token.len() != expected_len {
        return Err(malformed(
            line,
            format!(
                "world bitstring length ({}) does not match factor count ({expected_len})",
                token.len()
            ),
        ));
    }
    let mut bits = Vec::with_capacity(expected_len);
    for ch in token.chars() {
        match ch {
            '0' => bits.push(false),
            '1' => bits.push(true),
            _ => {
                return Err(malformed(
                    line,
                    format!("invalid character {ch:?} in world bitstring {token:?}"),
                ));
            }
        }
    }
    Ok(bits)
}

/// Parses and replays `text` from scratch, returning both the reconstructed
/// [`Director`] and its [`ReplayReport`].
pub(crate) fn replay_log(text: &str) -> Result<(Director, ReplayReport), ReplayError> {
    let mut lines_iter = text.lines().enumerate();
    let run_seed = parse_header(&mut lines_iter)?;
    let mut director = Director::new(run_seed);
    let mut line_count = 3usize;
    let mut decisions = 0usize;

    for (idx, raw_line) in lines_iter {
        let line = idx + 1;
        line_count += 1;

        if raw_line.is_empty() {
            return Err(malformed(line, "blank line"));
        }

        let parts: Vec<&str> = raw_line.split(' ').collect();
        match parts[0] {
            "disposition" => {
                if parts.len() != 6 {
                    return Err(malformed(
                        line,
                        format!("expected 6 fields for disposition, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let w0 = parse_finite_f64(parts[2], line, "weight 0")?;
                let w1 = parse_finite_f64(parts[3], line, "weight 1")?;
                let w2 = parse_finite_f64(parts[4], line, "weight 2")?;
                let w3 = parse_finite_f64(parts[5], line, "weight 3")?;
                let disposition = Disposition::new([w0, w1, w2, w3])
                    .map_err(|error| ReplayError::Director { line, error })?;
                director
                    .set_disposition(key, disposition)
                    .map_err(|error| ReplayError::Director { line, error })?;
            }
            "decoherence" => {
                if parts.len() != 3 {
                    return Err(malformed(
                        line,
                        format!("expected 3 fields for decoherence, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let decoherence = parse_finite_f64(parts[2], line, "decoherence")?;
                director
                    .set_decoherence(key, decoherence)
                    .map_err(|error| ReplayError::Director { line, error })?;
            }
            "event" => {
                if parts.len() != 4 {
                    return Err(malformed(
                        line,
                        format!("expected 4 fields for event, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let kind = EventKind::from_str(parts[2])
                    .map_err(|_| malformed(line, format!("unknown event kind {:?}", parts[2])))?;
                let magnitude = parse_finite_f64(parts[3], line, "magnitude")?;
                let event = Event::new(kind, magnitude)
                    .map_err(|error| ReplayError::Director { line, error })?;
                director
                    .push_event(key, event)
                    .map_err(|error| ReplayError::Director { line, error })?;
            }
            "decide" => {
                if parts.len() != 4 {
                    return Err(malformed(
                        line,
                        format!("expected 4 fields for decide, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let logged_counter = parse_u64(parts[2], line, "counter")?;
                let logged_intent = parse_intent(parts[3], line)?;
                validate_key(key).map_err(|error| ReplayError::Director { line, error })?;

                let expected_counter = director.counter(key);
                if logged_counter != expected_counter {
                    return Err(ReplayError::CounterMismatch {
                        line,
                        logged: logged_counter,
                        expected: expected_counter,
                    });
                }

                let replayed = director
                    .decide(key)
                    .map_err(|error| ReplayError::Director { line, error })?;
                if replayed != logged_intent {
                    return Err(ReplayError::Mismatch {
                        line,
                        logged: logged_intent.as_str().to_owned(),
                        replayed: replayed.as_str().to_owned(),
                    });
                }
                decisions += 1;
            }
            "pack" => {
                if parts.len() != 6 {
                    return Err(malformed(
                        line,
                        format!("expected 6 fields for pack, got {}", parts.len()),
                    ));
                }
                let pack_key = parts[1];
                let logged_counter = parse_u64(parts[2], line, "counter")?;
                let strength = parse_finite_f64(parts[3], line, "strength")?;
                if parts[4].is_empty() {
                    return Err(malformed(line, "empty pack member list"));
                }
                let member_keys: Vec<&str> = parts[4].split(',').collect();
                if parts[5].is_empty() {
                    return Err(malformed(line, "empty pack intents list"));
                }
                let mut logged_intents = Vec::with_capacity(member_keys.len());
                for token in parts[5].split(',') {
                    logged_intents.push(parse_intent(token, line)?);
                }
                if logged_intents.len() != member_keys.len() {
                    return Err(malformed(
                        line,
                        format!(
                            "pack intent count ({}) does not match member count ({})",
                            logged_intents.len(),
                            member_keys.len()
                        ),
                    ));
                }
                validate_key(pack_key).map_err(|error| ReplayError::Director { line, error })?;
                for &member in &member_keys {
                    validate_key(member).map_err(|error| ReplayError::Director { line, error })?;
                }

                let expected_counter = director.counter(pack_key);
                if logged_counter != expected_counter {
                    return Err(ReplayError::CounterMismatch {
                        line,
                        logged: logged_counter,
                        expected: expected_counter,
                    });
                }

                let replayed = director
                    .decide_pack(pack_key, &member_keys, strength)
                    .map_err(|error| ReplayError::Director { line, error })?;
                if replayed != logged_intents {
                    return Err(ReplayError::Mismatch {
                        line,
                        logged: format_intents(&logged_intents),
                        replayed: format_intents(&replayed),
                    });
                }
                decisions += 1;
            }
            "world" => {
                if parts.len() != 5 {
                    return Err(malformed(
                        line,
                        format!("expected 5 fields for world, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let factors = parse_world_factors(parts[2], line)?;
                let links = parse_world_links(parts[3], line)?;
                let logged_bits = parse_world_bits(parts[4], factors.len(), line)?;
                validate_key(key).map_err(|error| ReplayError::Director { line, error })?;

                let spec = WorldSpec::new(factors, links)
                    .map_err(|error| ReplayError::Director { line, error })?;
                let world = director
                    .generate_world(key, &spec)
                    .map_err(|error| ReplayError::Director { line, error })?;
                if world.values() != logged_bits.as_slice() {
                    return Err(ReplayError::Mismatch {
                        line,
                        logged: parts[4].to_owned(),
                        replayed: format_bits(world.values()),
                    });
                }
                decisions += 1;
            }
            "loot" => {
                if parts.len() != 6 {
                    return Err(malformed(
                        line,
                        format!("expected 6 fields for loot, got {}", parts.len()),
                    ));
                }
                let key = parts[1];
                let logged_counter = parse_u64(parts[2], line, "counter")?;
                let luck = parse_finite_f64(parts[3], line, "luck")?;
                if parts[4].is_empty() {
                    return Err(malformed(line, "empty loot weights list"));
                }
                let mut items = Vec::new();
                for (i, weight_str) in parts[4].split(',').enumerate() {
                    let weight = parse_finite_f64(weight_str, line, "loot weight")?;
                    items.push(LootItem {
                        name: format!("item{i}"),
                        weight,
                    });
                }
                let logged_index = parse_usize(parts[5], line, "loot index")?;
                validate_key(key).map_err(|error| ReplayError::Director { line, error })?;

                let expected_counter = director.counter(key);
                if logged_counter != expected_counter {
                    return Err(ReplayError::CounterMismatch {
                        line,
                        logged: logged_counter,
                        expected: expected_counter,
                    });
                }

                let table =
                    LootTable::new(items).map_err(|error| ReplayError::Director { line, error })?;
                let replayed = director
                    .roll_loot(key, &table, luck)
                    .map_err(|error| ReplayError::Director { line, error })?;
                if replayed != logged_index {
                    return Err(ReplayError::Mismatch {
                        line,
                        logged: logged_index.to_string(),
                        replayed: replayed.to_string(),
                    });
                }
                decisions += 1;
            }
            other => {
                return Err(malformed(line, format!("unknown log line kind {other:?}")));
            }
        }
    }

    Ok((
        director,
        ReplayReport {
            lines: line_count,
            decisions,
        },
    ))
}
