//! The exported `Director` functions and replay (`docs/c-abi.md`, D3).

use std::ffi::c_char;

use qcore_director::{
    stream_seed, Director, Disposition, Event, EventKind, Factor, Intent, Link, LootItem,
    LootTable, WorldSpec, MAX_DISTRIBUTION_QUBITS, MAX_PACK_MEMBERS, MAX_WORLD_FACTORS,
};

use crate::guard::{self, Guarded};
use crate::raw::{self, ArrayOut, Out, Text, TextOut};
use crate::status::{replay_failure, Failure, QCORE_INVALID_ARGUMENT};

/// Patrol. The intent codes are also the order of weights and of the intent distribution.
pub const QCORE_INTENT_PATROL: i32 = 0;
/// Chase the player.
pub const QCORE_INTENT_CHASE: i32 = 1;
/// Flee from the player.
pub const QCORE_INTENT_FLEE: i32 = 2;
/// Wait in ambush.
pub const QCORE_INTENT_AMBUSH: i32 = 3;

/// The enemy heard a noise.
pub const QCORE_EVENT_NOISE_HEARD: i32 = 0;
/// The player came near.
pub const QCORE_EVENT_PLAYER_NEAR: i32 = 1;
/// The enemy took damage.
pub const QCORE_EVENT_DAMAGED: i32 = 2;
/// An ally went down.
pub const QCORE_EVENT_ALLY_DOWN: i32 = 3;
/// The player left; undoes `QCORE_EVENT_PLAYER_NEAR` of the same magnitude.
pub const QCORE_EVENT_PLAYER_GONE: i32 = 4;

const INTENTS: usize = 4;
const MAX_LOOT_ITEMS: usize = 1 << MAX_DISTRIBUTION_QUBITS;
/// Rust has no limit on links; this is the longest list that can exist.
const MAX_LINKS: usize = isize::MAX as usize / size_of::<Link>();

/// A game director: decisions, world and loot from one run seed, with a replay log.
pub struct QcoreDirector {
    state: Guarded<Director>,
}

// A handle may move between threads (the header says so).
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<QcoreDirector>();
};

fn intent_code(intent: Intent) -> i32 {
    // At most 3, so the cast keeps the value.
    intent.index() as i32
}

fn event_kind(code: i32) -> Result<EventKind, Failure> {
    Ok(match code {
        QCORE_EVENT_NOISE_HEARD => EventKind::NoiseHeard,
        QCORE_EVENT_PLAYER_NEAR => EventKind::PlayerNear,
        QCORE_EVENT_DAMAGED => EventKind::Damaged,
        QCORE_EVENT_ALLY_DOWN => EventKind::AllyDown,
        QCORE_EVENT_PLAYER_GONE => EventKind::PlayerGone,
        _ => {
            return Err(Failure::new(
                QCORE_INVALID_ARGUMENT,
                format!("unknown event code {code}"),
            ))
        }
    })
}

/// Creates a director for `run_seed` and writes its handle to `out`, or NULL on failure.
/// Free it with `qcore_director_free`.
///
/// # Safety
///
/// `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_new(run_seed: u64, out: *mut *mut QcoreDirector) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        out.set(raw::into_handle(QcoreDirector {
            state: Guarded::new(Director::new(run_seed)),
        }));
        Ok(())
    })
}

/// Frees a director. NULL is ignored.
///
/// # Safety
///
/// `director` must be NULL or a live handle from a function that creates directors,
/// and must not be used again.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_free(director: *mut QcoreDirector) {
    guard::run_unrecorded(|| {
        // SAFETY: this function's contract is `free_handle`'s.
        unsafe { raw::free_handle(director) };
        Ok(())
    });
}

/// Writes the run seed the director was created with to `out`.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_run_seed(
    director: *mut QcoreDirector,
    out: *mut u64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (director, out) =
            unsafe { (raw::handle(director, "director")?, Out::new(out, "out")?) };
        director.state.with(|d| {
            out.set(d.run_seed());
            Ok(())
        })
    })
}

/// Writes the seed of the stream `key` under this run seed, for the game's own random
/// choices. Any text is a valid stream key here. The log gets no line.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_stream_seed(
    director: *mut QcoreDirector,
    key: *const c_char,
    out: *mut u64,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                Out::new(out, "out")?,
            )
        };
        director.state.with(|d| {
            out.set(stream_seed(d.run_seed(), key.utf8()?));
            Ok(())
        })
    })
}

/// Sets the base intent weights of `key`: 4 weights in the order of the `QCORE_INTENT_`
/// codes, finite, not negative and not all zero.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `weights` must be valid for `num_weights` reads.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_set_disposition(
    director: *mut QcoreDirector,
    key: *const c_char,
    weights: *const f64,
    num_weights: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, weights) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                raw::input(weights, num_weights, INTENTS, "weights")?,
            )
        };
        let weights: [f64; INTENTS] = weights.try_into().map_err(|_| {
            Failure::new(
                QCORE_INVALID_ARGUMENT,
                format!("weights takes {INTENTS} elements, got {num_weights}"),
            )
        })?;
        director
            .state
            .with(|d| Ok(d.set_disposition(key.utf8()?, Disposition::new(weights)?)?))
    })
}

/// Sets the decoherence strength of `key`, 0 to 1: the later decisions of `key`, alone or
/// in a pack, mix its intent distribution with a uniform one by this much.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_set_decoherence(
    director: *mut QcoreDirector,
    key: *const c_char,
    strength: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (director, key) =
            unsafe { (raw::handle(director, "director")?, Text::new(key, "key")?) };
        director
            .state
            .with(|d| Ok(d.set_decoherence(key.utf8()?, strength)?))
    })
}

/// Writes the decoherence strength of `key`, 0 when none was set.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_decoherence(
    director: *mut QcoreDirector,
    key: *const c_char,
    out: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                Out::new(out, "out")?,
            )
        };
        director.state.with(|d| {
            out.set(d.decoherence(key.utf8()?));
            Ok(())
        })
    })
}

/// Queues an event, a `QCORE_EVENT_` code with a magnitude of 0 to 4, for the next
/// decision of `key`.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_push_event(
    director: *mut QcoreDirector,
    key: *const c_char,
    kind: i32,
    magnitude: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (director, key) =
            unsafe { (raw::handle(director, "director")?, Text::new(key, "key")?) };
        director.state.with(|d| {
            let key = key.utf8()?;
            Ok(d.push_event(key, Event::new(event_kind(kind)?, magnitude)?)?)
        })
    })
}

/// Writes the 4 exact probabilities `qcore_director_decide` would draw from for `key` now,
/// in the order of the `QCORE_INTENT_` codes. Uses up no event and no decision.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `out` must be valid for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_intent_distribution(
    director: *mut QcoreDirector,
    key: *const c_char,
    out: *mut f64,
    cap: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                ArrayOut::fixed(out, cap, "out")?,
            )
        };
        director.state.with(|d| {
            let key = key.utf8()?;
            out.reserve(INTENTS)?;
            out.fill(d.intent_distribution(key)?.into_iter());
            Ok(())
        })
    })
}

/// Decides the next intent of `key`, writes its `QCORE_INTENT_` code to `out` and uses up
/// the events queued for `key`.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_decide(
    director: *mut QcoreDirector,
    key: *const c_char,
    out: *mut i32,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                Out::new(out, "out")?,
            )
        };
        director.state.with(|d| {
            out.set(intent_code(d.decide(key.utf8()?)?));
            Ok(())
        })
    })
}

/// Decides the intents of 1 to 4 pack members together, writes one `QCORE_INTENT_` code
/// per member to `out` and uses up the events queued for them. The first member leads:
/// each other member copies its intent with probability `strength`, 0 to 1.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `pack_key` must be
/// NULL or NUL-terminated; `member_keys` must be valid for `num_members` reads, each NULL
/// or NUL-terminated; `out` must be valid for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_decide_pack(
    director: *mut QcoreDirector,
    pack_key: *const c_char,
    member_keys: *const *const c_char,
    num_members: usize,
    strength: f64,
    out: *mut i32,
    cap: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, pack_key, members, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(pack_key, "pack_key")?,
                Text::array(member_keys, num_members, MAX_PACK_MEMBERS, "member_keys")?,
                ArrayOut::fixed(out, cap, "out")?,
            )
        };
        director.state.with(|d| {
            let pack_key = pack_key.utf8()?;
            let members = members
                .iter()
                .map(Text::utf8)
                .collect::<Result<Vec<_>, _>>()?;
            // Before the decision: a refused call must not use it up.
            out.reserve(members.len())?;
            let intents = d.decide_pack(pack_key, &members, strength)?;
            out.fill(intents.into_iter().map(intent_code));
            Ok(())
        })
    })
}

/// Generates the world `key`: writes 0 or 1 to `out` for each of 1 to 16 factors.
///
/// Factor `i` has the name `names[i]` and is 1 with probability `priors[i]` before the
/// links. A name is not empty, is used once and holds no whitespace, ',', ':', '=' or
/// '>'. Link `j` turns factor `link_to[j]` by `link_strength[j]`, -1 to 1, when factor
/// `link_from[j]` is 1. The three link arrays may be NULL when `num_links` is 0.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `names` and `priors` must be valid for `num_factors` reads, each
/// name NULL or NUL-terminated; the link arrays must be valid for `num_links` reads;
/// `out` must be valid for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_generate_world(
    director: *mut QcoreDirector,
    key: *const c_char,
    names: *const *const c_char,
    priors: *const f64,
    num_factors: usize,
    link_from: *const u32,
    link_to: *const u32,
    link_strength: *const f64,
    num_links: usize,
    out: *mut u8,
    cap: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, names, priors, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                Text::array(names, num_factors, MAX_WORLD_FACTORS, "names")?,
                raw::input(priors, num_factors, MAX_WORLD_FACTORS, "priors")?,
                ArrayOut::fixed(out, cap, "out")?,
            )
        };
        // SAFETY: the link arrays are as this function's contract says.
        let (from, to, strength) = unsafe {
            (
                raw::optional_input(link_from, num_links, MAX_LINKS, "link_from")?,
                raw::optional_input(link_to, num_links, MAX_LINKS, "link_to")?,
                raw::optional_input(link_strength, num_links, MAX_LINKS, "link_strength")?,
            )
        };
        director.state.with(|d| {
            let key = key.utf8()?;
            let factors = names
                .iter()
                .zip(priors)
                .map(|(name, &prior)| {
                    let name = name.utf8()?.to_owned();
                    Ok(Factor { name, prior })
                })
                .collect::<Result<Vec<_>, Failure>>()?;
            // Before the call: a refused one must not write a log line.
            out.reserve(factors.len())?;
            let links = from
                .iter()
                .zip(to)
                .zip(strength)
                .map(|((&from, &to), &strength)| Link {
                    from: from as usize,
                    to: to as usize,
                    strength,
                })
                .collect();
            let world = d.generate_world(key, &WorldSpec::new(factors, links)?)?;
            out.fill(world.values().iter().map(|&value| u8::from(value)));
            Ok(())
        })
    })
}

/// Rolls an item from a loot table and writes its index to `out`.
///
/// The table has 2, 4, 8 or 16 weights, from the most common item to the rarest: finite,
/// not negative and not all zero. A positive `luck`, up to 1, favours the later items; a
/// negative one, down to -1, the earlier.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `key` must be NULL
/// or NUL-terminated; `weights` must be valid for `num_weights` reads; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_roll_loot(
    director: *mut QcoreDirector,
    key: *const c_char,
    weights: *const f64,
    num_weights: usize,
    luck: f64,
    out: *mut u32,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, key, weights, out) = unsafe {
            (
                raw::handle(director, "director")?,
                Text::new(key, "key")?,
                raw::input(weights, num_weights, MAX_LOOT_ITEMS, "weights")?,
                Out::new(out, "out")?,
            )
        };
        director.state.with(|d| {
            let key = key.utf8()?;
            // The names change neither the roll nor the log.
            let items = weights.iter().map(|&weight| LootItem {
                name: String::new(),
                weight,
            });
            let index = d.roll_loot(key, &LootTable::new(items.collect())?, luck)?;
            // Below 16, so the cast keeps the value.
            out.set(index as u32);
            Ok(())
        })
    })
}

/// Writes the replay log as NUL-terminated text.
///
/// Sizes work as in `qcore_version`; the log grows with every call that adds a line. Keep
/// `needed` with the text and pass it to `qcore_director_replay`.
///
/// # Safety
///
/// `director` must be NULL or a live handle no other thread is using; `buf` must be valid
/// for `cap` bytes of writes, or NULL with `cap` 0; `needed` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_log(
    director: *mut QcoreDirector,
    buf: *mut c_char,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (director, out) = unsafe {
            (
                raw::handle(director, "director")?,
                TextOut::new(buf, cap, needed)?,
            )
        };
        director.state.with(|d| out.put(&d.log()))
    })
}

/// Replays a log of `len` bytes, without a terminating NUL, and checks every result in it.
///
/// On success writes the number of lines and of decisions, and 0 to `error_line`. When the
/// log is refused, returns `QCORE_REPLAY_FORMAT`, `QCORE_REPLAY_VERSION`,
/// `QCORE_REPLAY_MISMATCH` or `QCORE_INVALID_UTF8`, writes the line of the error, counted
/// from 1, to `error_line`, or 0 when it has none, and leaves the other two unchanged.
///
/// # Safety
///
/// `text` must be valid for `len` reads; `lines`, `decisions` and `error_line` must each be
/// valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_replay(
    text: *const c_char,
    len: usize,
    lines: *mut u64,
    decisions: *mut u64,
    error_line: *mut u64,
) -> i32 {
    guard::run(|| {
        // SAFETY: all pointers are as this function's contract says.
        let (text, lines, decisions, error_line) = unsafe {
            (
                Text::with_len(text, len, "text")?,
                Out::new(lines, "lines")?,
                Out::new(decisions, "decisions")?,
                Out::new(error_line, "error_line")?,
            )
        };
        let result = text
            .utf8()
            .map_err(|failure| (failure, 0))
            .and_then(|text| Director::replay(text).map_err(|e| replay_failure(&e)));
        match result {
            Ok(report) => {
                lines.set(report.lines as u64);
                decisions.set(report.decisions as u64);
                error_line.set(0);
                Ok(())
            }
            Err((failure, line)) => {
                error_line.set(line);
                Err(failure)
            }
        }
    })
}

/// Creates a director continued from its log of `len` bytes, checking every result in it,
/// and writes its handle to `out`, or NULL on failure. `error_line` and the refusals are
/// those of `qcore_director_replay`: a log of another Q-Core version is refused. Free it
/// with `qcore_director_free`.
///
/// # Safety
///
/// `text` must be valid for `len` reads; `out` and `error_line` must each be valid for one
/// write.
#[no_mangle]
pub unsafe extern "C" fn qcore_director_from_log(
    text: *const c_char,
    len: usize,
    out: *mut *mut QcoreDirector,
    error_line: *mut u64,
) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        // SAFETY: both pointers are as this function's contract says.
        let (text, error_line) = unsafe {
            (
                Text::with_len(text, len, "text")?,
                Out::new(error_line, "error_line")?,
            )
        };
        let result = text
            .utf8()
            .map_err(|failure| (failure, 0))
            .and_then(|text| Director::from_log(text).map_err(|e| replay_failure(&e)));
        match result {
            Ok((director, _)) => {
                error_line.set(0);
                out.set(raw::into_handle(QcoreDirector {
                    state: Guarded::new(director),
                }));
                Ok(())
            }
            Err((failure, line)) => {
                error_line.set(line);
                Err(failure)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::{QCORE_NULL_POINTER, QCORE_OK, QCORE_PANIC, QCORE_POISONED};
    use std::ptr::{null, null_mut};

    /// Exhaustive, so a new event kind does not compile until it has a code.
    fn event_code(kind: EventKind) -> i32 {
        match kind {
            EventKind::NoiseHeard => QCORE_EVENT_NOISE_HEARD,
            EventKind::PlayerNear => QCORE_EVENT_PLAYER_NEAR,
            EventKind::Damaged => QCORE_EVENT_DAMAGED,
            EventKind::AllyDown => QCORE_EVENT_ALLY_DOWN,
            EventKind::PlayerGone => QCORE_EVENT_PLAYER_GONE,
        }
    }

    #[test]
    fn event_and_intent_codes_are_the_documented_ones() {
        let kinds = [
            "NoiseHeard",
            "PlayerNear",
            "Damaged",
            "AllyDown",
            "PlayerGone",
        ];
        for (code, name) in (0..).zip(kinds) {
            let kind = event_kind(code).unwrap();
            assert_eq!((kind.as_str(), event_code(kind)), (name, code));
        }
        for code in [-1, 5, i32::MIN, i32::MAX] {
            assert_eq!(event_kind(code).unwrap_err().status, QCORE_INVALID_ARGUMENT);
        }
        let intents = [
            (Intent::Patrol, QCORE_INTENT_PATROL),
            (Intent::Chase, QCORE_INTENT_CHASE),
            (Intent::Flee, QCORE_INTENT_FLEE),
            (Intent::Ambush, QCORE_INTENT_AMBUSH),
        ];
        for (index, (intent, code)) in (0..).zip(intents) {
            assert_eq!((code, intent_code(intent)), (index, index));
        }
    }

    #[test]
    fn a_panic_poisons_only_its_own_director() {
        let (mut broken, mut healthy) = (null_mut(), null_mut());
        // SAFETY: both outputs are live locals.
        unsafe {
            assert_eq!(qcore_director_new(1, &mut broken), QCORE_OK);
            assert_eq!(qcore_director_new(1, &mut healthy), QCORE_OK);
        }
        let status = guard::run(|| {
            // SAFETY: `broken` is live and used only here.
            let director = unsafe { raw::handle(broken, "director") }?;
            director.state.with(|_| panic!("forced"))
        });
        assert_eq!(status, QCORE_PANIC);

        let (d, key) = (broken, c"k".as_ptr());
        // Not UTF-8: the poisoned handle is reported first.
        let bad = c"\xff".as_ptr();
        let (mut seed, mut x, mut needed) = (0u64, [0f64; 4], 0usize);
        let (mut intent, mut item, mut bit) = (0i32, 0u32, 0u8);
        // SAFETY: both handles are live until freed below, every other pointer is to a
        // live local or a literal with at least the size given.
        unsafe {
            let statuses = [
                qcore_director_run_seed(d, &mut seed),
                qcore_director_stream_seed(d, bad, &mut seed),
                qcore_director_set_disposition(d, bad, x.as_ptr(), 4),
                qcore_director_set_decoherence(d, bad, 0.0),
                qcore_director_decoherence(d, bad, x.as_mut_ptr()),
                qcore_director_push_event(d, bad, 0, 0.0),
                qcore_director_intent_distribution(d, bad, x.as_mut_ptr(), 4),
                qcore_director_decide(d, bad, &mut intent),
                qcore_director_decide_pack(d, bad, &key, 1, 0.0, &mut intent, 0),
                qcore_director_generate_world(
                    d,
                    bad,
                    &key,
                    &0.5,
                    1,
                    null(),
                    null(),
                    null(),
                    0,
                    &mut bit,
                    0,
                ),
                qcore_director_roll_loot(d, bad, [1.0, 1.0].as_ptr(), 2, 0.0, &mut item),
                qcore_director_log(d, null_mut(), 0, &mut needed),
            ];
            assert_eq!(statuses, [QCORE_POISONED; 12]);
            // A NULL argument is reported before the poisoned handle.
            assert_eq!(
                qcore_director_decide(d, null(), &mut intent),
                QCORE_NULL_POINTER
            );
            assert_eq!(qcore_director_decide(healthy, key, &mut intent), QCORE_OK);
            qcore_director_free(broken);
            qcore_director_free(healthy);
        }
    }
}
