//! Arguments the C functions must refuse, and the last error.

use std::ffi::{c_char, CStr};
use std::ptr::{null, null_mut};

use qcore_c::*;

fn last_error() -> String {
    let mut buf = [0 as c_char; 256];
    let mut needed = 0;
    // SAFETY: the buffer and `needed` are live locals, and the text ends with a NUL.
    unsafe {
        let status = qcore_last_error(buf.as_mut_ptr(), buf.len(), &mut needed);
        assert_eq!(status, QCORE_OK);
        let text = CStr::from_ptr(buf.as_ptr()).to_str().unwrap();
        assert_eq!(text.len(), needed);
        text.to_owned()
    }
}

fn new_session(num_qubits: u32) -> *mut QcoreSession {
    let mut session = null_mut();
    // SAFETY: `session` is a live local.
    let status = unsafe { qcore_session_new(num_qubits, 7, &mut session) };
    assert_eq!(status, QCORE_OK);
    assert!(!session.is_null());
    session
}

#[test]
fn a_null_session_is_refused_by_every_function() {
    let (mut n, mut bit, mut p, mut needed) = (0u32, 0u8, 0f64, 0usize);
    let s = null_mut();
    // SAFETY: the functions accept a NULL session, and every output is a live local.
    let statuses = unsafe {
        [
            qcore_session_num_qubits(s, &mut n),
            qcore_session_apply_gate(s, QCORE_GATE_H, &0, 1),
            qcore_session_measure(s, 0, &mut bit),
            qcore_session_reset(s, 0),
            qcore_session_probability(s, 0, &mut p),
            qcore_session_probabilities(s, &mut p, 1, &mut needed),
            qcore_session_amplitudes(s, &mut p, 1, &mut needed),
            qcore_session_rotate(s, QCORE_ROTATION_RX, 0, 1.0),
            qcore_session_prepare(s, &0, 1, &1.0, 1),
            qcore_session_link(s, 0, 1, 1.0),
            qcore_session_fade(s, 0, 1.0),
            qcore_session_odds(s, &0, 1, [0f64; 2].as_mut_ptr(), 2),
            qcore_session_correlation(s, 0, 1, &mut p),
            qcore_session_wave(s, &0, 1, &mut p, &mut { 0.0 }),
            qcore_session_fork(s, 1, &mut null_mut()),
            qcore_session_save(s, &mut bit, 1, &mut needed),
        ]
    };
    assert_eq!(statuses, [QCORE_NULL_POINTER; 16]);
    assert_eq!(last_error(), "session is NULL");
}

#[test]
fn null_outputs_are_refused() {
    let s = new_session(1);
    let mut needed = 0;
    // SAFETY: `s` is live until freed; NULL outputs are what the functions check for.
    unsafe {
        assert_eq!(qcore_session_new(1, 0, null_mut()), QCORE_NULL_POINTER);
        assert_eq!(qcore_session_num_qubits(s, null_mut()), QCORE_NULL_POINTER);
        assert_eq!(qcore_session_measure(s, 0, null_mut()), QCORE_NULL_POINTER);
        assert_eq!(
            qcore_session_probability(s, 0, null_mut()),
            QCORE_NULL_POINTER
        );
        assert_eq!(
            qcore_session_apply_gate(s, QCORE_GATE_H, null(), 1),
            QCORE_NULL_POINTER
        );
        for peek in [qcore_session_probabilities, qcore_session_amplitudes] {
            assert_eq!(peek(s, null_mut(), 4, &mut needed), QCORE_NULL_POINTER);
            assert_eq!(peek(s, null_mut(), 0, null_mut()), QCORE_NULL_POINTER);
        }
        for text in [qcore_version, qcore_last_error] {
            assert_eq!(text(null_mut(), 4, &mut needed), QCORE_NULL_POINTER);
            assert_eq!(text(null_mut(), 0, null_mut()), QCORE_NULL_POINTER);
        }
        qcore_session_free(s);
        qcore_session_free(null_mut());
    }
}

#[test]
fn misaligned_pointers_are_refused() {
    let s = new_session(1);
    let mut space = [0u64; 2];
    let odd = space.as_mut_ptr().cast::<u8>().wrapping_add(1);
    // SAFETY: `s` is live until freed; the odd pointers stay inside `space`, and the
    // functions refuse them before any access.
    unsafe {
        assert_eq!(
            qcore_session_probability(s, 0, odd.cast()),
            QCORE_INVALID_ARGUMENT
        );
        assert_eq!(last_error(), "out is not aligned");
        assert_eq!(
            qcore_session_apply_gate(s, QCORE_GATE_H, odd.cast(), 1),
            QCORE_INVALID_ARGUMENT
        );
        qcore_session_free(s);
    }
}

#[test]
fn the_qubit_limit_is_the_documented_one() {
    let mut session = std::ptr::dangling_mut();
    for n in [QCORE_MAX_QUBITS + 1, 31, u32::MAX] {
        // SAFETY: `session` is a live local.
        let status = unsafe { qcore_session_new(n, 0, &mut session) };
        assert_eq!(status, QCORE_TOO_MANY_QUBITS);
        assert!(session.is_null(), "a failed new writes NULL");
    }
    assert!(last_error().contains("at most 20"));
    for n in [0, QCORE_MAX_QUBITS] {
        let s = new_session(n);
        // SAFETY: `s` is live and not used again.
        unsafe { qcore_session_free(s) };
    }
}

#[test]
fn gates_take_known_codes_and_the_right_number_of_qubits() {
    let s = new_session(3);
    let apply = |gate: i32, qubits: &[u32]| {
        // SAFETY: `s` is live until freed below; the slice gives a valid pointer.
        unsafe { qcore_session_apply_gate(s, gate, qubits.as_ptr(), qubits.len()) }
    };
    for gate in QCORE_GATE_H..=QCORE_GATE_T {
        assert_eq!(apply(gate, &[2]), QCORE_OK);
        assert_eq!(apply(gate, &[0, 1]), QCORE_INVALID_ARGUMENT);
    }
    for gate in QCORE_GATE_Y..=QCORE_GATE_TDG {
        assert_eq!(apply(gate, &[2]), QCORE_OK);
        assert_eq!(apply(gate, &[0, 1]), QCORE_INVALID_ARGUMENT);
    }
    for gate in [QCORE_GATE_CX, QCORE_GATE_CZ, QCORE_GATE_SWAP] {
        assert_eq!(apply(gate, &[0, 2]), QCORE_OK);
        assert_eq!(apply(gate, &[0]), QCORE_INVALID_ARGUMENT);
        assert_eq!(apply(gate, &[1, 1]), QCORE_INVALID_ARGUMENT);
        assert_eq!(apply(gate, &[0, 3]), QCORE_INVALID_ARGUMENT);
    }
    assert_eq!(apply(QCORE_GATE_H, &[]), QCORE_INVALID_ARGUMENT);
    assert_eq!(apply(QCORE_GATE_CX, &[0, 1, 2]), QCORE_INVALID_ARGUMENT);
    for gate in [-1, 11, i32::MIN, i32::MAX] {
        assert_eq!(apply(gate, &[0]), QCORE_INVALID_ARGUMENT);
        assert_eq!(last_error(), format!("unknown gate code {gate}"));
    }
    // SAFETY: `s` is live and not used again.
    unsafe { qcore_session_free(s) };
}

#[test]
fn qubits_in_use_get_no_odds_and_no_link() {
    let s = new_session(3);
    // SAFETY: `s` is live until freed; every other pointer is to a live local.
    unsafe {
        assert_eq!(qcore_session_apply_gate(s, QCORE_GATE_H, &1, 1), QCORE_OK);
        let prepare = |qubits: &[u32], weights: &[f64]| {
            let (q, w) = (qubits.as_ptr(), weights.as_ptr());
            qcore_session_prepare(s, q, qubits.len(), w, weights.len())
        };
        assert_eq!(prepare(&[1], &[1.0, 1.0]), QCORE_INVALID_ARGUMENT);
        assert!(last_error().contains("reset it first"));
        assert_eq!(qcore_session_link(s, 0, 1, 0.5), QCORE_INVALID_ARGUMENT);
        for bad in [-0.1, 1.1, f64::NAN] {
            assert_eq!(qcore_session_link(s, 0, 2, bad), QCORE_INVALID_ARGUMENT);
        }
        // Counts and weights.
        for weights in [&[][..], &[0.0], &[-1.0], &[1.0; 3], &[1.0; 17]] {
            assert_eq!(prepare(&[0], weights), QCORE_INVALID_ARGUMENT);
        }
        let mut p = 0f64;
        assert_eq!(qcore_session_probability(s, 1, &mut p), QCORE_OK);
        assert!((p - 0.5).abs() < 1e-12);
        assert_eq!(prepare(&[0, 2], &[1.0, 2.0, 3.0]), QCORE_OK);
        qcore_session_free(s);
    }
}

#[test]
fn mixed_sessions_fade_and_have_no_amplitudes() {
    let mut s = std::ptr::dangling_mut();
    let (mut p, mut needed) = ([0f64; 4], 0usize);
    // SAFETY: `s` is live from the second `new_mixed` until freed; the outputs are locals.
    unsafe {
        let too_many = qcore_session_new_mixed(QCORE_MAX_MIXED_QUBITS + 1, 0, &mut s);
        assert_eq!(too_many, QCORE_TOO_MANY_QUBITS);
        assert!(s.is_null(), "a failed new writes NULL");
        let status = qcore_session_new_mixed(QCORE_MAX_MIXED_QUBITS, 0, &mut s);
        assert_eq!(status, QCORE_OK);
        qcore_session_free(s);

        assert_eq!(qcore_session_new_mixed(1, 0, &mut s), QCORE_OK);
        for bad in [-0.1, 1.1, f64::NAN] {
            assert_eq!(qcore_session_fade(s, 0, bad), QCORE_INVALID_ARGUMENT);
        }
        assert_eq!(qcore_session_fade(s, 0, 0.5), QCORE_OK);
        assert_eq!(qcore_session_probability(s, 0, p.as_mut_ptr()), QCORE_OK);
        assert!((p[0] - 0.25).abs() < 1e-12);
        let status = qcore_session_amplitudes(s, p.as_mut_ptr(), 4, &mut needed);
        assert_eq!(status, QCORE_ENGINE_ERROR);
        qcore_session_free(s);
    }
    let pure = new_session(1);
    // SAFETY: `pure` is live until freed.
    unsafe {
        assert_eq!(qcore_session_fade(pure, 0, 0.5), QCORE_ENGINE_ERROR);
        qcore_session_free(pure);
    }
}

#[test]
fn damaged_and_oversized_saves_are_refused() {
    let s = new_session(2);
    let (mut bytes, mut needed) = (vec![0u8; 116], 0usize);
    let restore = |bytes: &[u8]| {
        let mut out = std::ptr::dangling_mut();
        // SAFETY: the slice gives a valid pointer, `out` is a live local and a handle that
        // comes back is freed once.
        unsafe {
            let status = qcore_session_restore(bytes.as_ptr(), bytes.len(), &mut out);
            assert_eq!(
                out.is_null(),
                status != QCORE_OK,
                "a failed restore writes NULL"
            );
            if status == QCORE_OK {
                qcore_session_free(out);
            }
            status
        }
    };
    // SAFETY: `s` is live until freed; `bytes` has room for `len` bytes.
    unsafe {
        let status = qcore_session_save(s, bytes.as_mut_ptr(), bytes.len(), &mut needed);
        assert_eq!((status, needed), (QCORE_OK, 116));
        qcore_session_free(s);
    }
    assert_eq!(restore(&bytes), QCORE_OK);
    assert_eq!(restore(&[]), QCORE_SAVE_FORMAT);
    assert_eq!(restore(&bytes[..115]), QCORE_SAVE_FORMAT);
    for at in [0, 8, 10, 11, 12, 60, 115] {
        let mut damaged = bytes.clone();
        damaged[at] ^= 1;
        assert_eq!(restore(&damaged), QCORE_SAVE_FORMAT, "byte {at}");
    }
    // The Rust API makes larger sessions than this library.
    for n in [QCORE_MAX_QUBITS, QCORE_MAX_QUBITS + 1] {
        let save = qcore_rt::Session::new(n as usize, 1)
            .unwrap()
            .save()
            .unwrap();
        let fits = n == QCORE_MAX_QUBITS;
        let expected = if fits {
            QCORE_OK
        } else {
            QCORE_TOO_MANY_QUBITS
        };
        assert_eq!(restore(&save), expected);
    }
    let mut out = null_mut();
    // SAFETY: NULL arguments are what the function checks for.
    unsafe {
        assert_eq!(
            qcore_session_restore(null(), 0, &mut out),
            QCORE_NULL_POINTER
        );
        assert_eq!(
            qcore_session_restore(bytes.as_ptr(), 1, null_mut()),
            QCORE_NULL_POINTER
        );
    }
}

#[test]
fn a_director_continues_only_from_a_log_that_reproduces() {
    let d = new_director();
    // SAFETY: `d` is live until freed; the key is a literal and the output a local.
    unsafe {
        let mut intent = 0;
        assert_eq!(
            qcore_director_decide(d, c"k".as_ptr(), &mut intent),
            QCORE_OK
        );
    }
    let text = log(d);
    // SAFETY: `d` is live and not used again.
    unsafe { qcore_director_free(d) };
    let from_log = |text: &[u8]| {
        let (mut out, mut line) = (std::ptr::dangling_mut(), 777);
        // SAFETY: the slice gives a valid pointer, the outputs are live locals and a handle
        // that comes back is freed once.
        unsafe {
            let status =
                qcore_director_from_log(text.as_ptr().cast(), text.len(), &mut out, &mut line);
            assert_eq!(out.is_null(), status != QCORE_OK);
            if status == QCORE_OK {
                qcore_director_free(out);
            }
            (status, line)
        }
    };
    assert_eq!(from_log(text.as_bytes()), (QCORE_OK, 0));
    let last = text.lines().count() as u64;
    let counter = text.replace("decide k 0", "decide k 1");
    assert_ne!(counter, text);
    assert_eq!(from_log(counter.as_bytes()), (QCORE_REPLAY_MISMATCH, last));
    assert_eq!(from_log(b""), (QCORE_REPLAY_FORMAT, 0));
    assert_eq!(from_log(b"\xff"), (QCORE_INVALID_UTF8, 0));
    let version = text.replace(env!("CARGO_PKG_VERSION"), "0.0.1");
    assert_eq!(from_log(version.as_bytes()), (QCORE_REPLAY_VERSION, 0));
}

#[test]
fn text_needs_room_for_the_nul() {
    let version = env!("CARGO_PKG_VERSION");
    let mut buf = [b'x' as c_char; 32];
    let mut needed = 0;
    // SAFETY: every pointer is to a live local with at least the capacity given.
    unsafe {
        assert_eq!(
            qcore_version(null_mut(), 0, &mut needed),
            QCORE_BUFFER_TOO_SMALL
        );
        assert_eq!(needed, version.len());
        assert_eq!(
            qcore_version(buf.as_mut_ptr(), needed, &mut needed),
            QCORE_BUFFER_TOO_SMALL
        );
        assert_eq!(buf[0], b'x' as c_char, "a refused call writes no text");
        assert_eq!(
            qcore_version(buf.as_mut_ptr(), needed + 1, &mut needed),
            QCORE_OK
        );
        assert_eq!(CStr::from_ptr(buf.as_ptr()).to_str(), Ok(version));
        assert_eq!(buf[needed + 1], b'x' as c_char, "nothing past the NUL");
    }
}

#[test]
fn the_last_error_is_per_thread_and_survives_success_and_its_own_calls() {
    assert_eq!(last_error(), "", "a new thread starts with no message");
    let mut n = 0;
    let mut needed = 0;
    // SAFETY: a NULL session is refused, and `n` is a live local.
    let status = unsafe { qcore_session_num_qubits(null_mut(), &mut n) };
    assert_eq!(status, QCORE_NULL_POINTER);
    // SAFETY: `s` is live and freed once.
    unsafe { qcore_session_free(new_session(1)) };
    // SAFETY: NULL with capacity 0 asks for the size.
    let status = unsafe { qcore_last_error(null_mut(), 0, &mut needed) };
    assert_eq!(status, QCORE_BUFFER_TOO_SMALL);
    assert_eq!(needed, "session is NULL".len());
    assert_eq!(last_error(), "session is NULL");
    assert_eq!(std::thread::spawn(last_error).join().unwrap(), "");
}

/// The status of every director function that takes keys, once for each place a key or a
/// name goes. All other arguments are valid.
fn keyed_calls(d: *mut QcoreDirector, key: *const c_char) -> Vec<(&'static str, i32)> {
    let (mut seed, mut p, mut intents) = (0u64, [0f64; 4], [0i32; 4]);
    let (mut item, mut bits, weights) = (0u32, [0u8; 4], [1.0; 4]);
    let good = c"m".as_ptr();
    let keys = [good, key];
    let (from, to, strength) = (null(), null(), null());
    let w = weights.as_ptr();
    // SAFETY: the tests pass NULL or a live director, and NULL or NUL-terminated text;
    // everything else is a live local with the size given.
    unsafe {
        let mut world = |key, names: &[*const c_char]| {
            let out = bits.as_mut_ptr();
            qcore_director_generate_world(
                d,
                key,
                names.as_ptr(),
                w,
                2,
                from,
                to,
                strength,
                0,
                out,
                2,
            )
        };
        let world_statuses = [world(key, &[good, c"n".as_ptr()]), world(good, &keys)];
        let out = intents.as_mut_ptr();
        vec![
            ("stream_seed", qcore_director_stream_seed(d, key, &mut seed)),
            (
                "set_disposition",
                qcore_director_set_disposition(d, key, w, 4),
            ),
            (
                "set_decoherence",
                qcore_director_set_decoherence(d, key, 0.5),
            ),
            ("decoherence", qcore_director_decoherence(d, key, &mut p[0])),
            (
                "push_event",
                qcore_director_push_event(d, key, QCORE_EVENT_DAMAGED, 1.0),
            ),
            (
                "intent_distribution",
                qcore_director_intent_distribution(d, key, p.as_mut_ptr(), 4),
            ),
            ("decide", qcore_director_decide(d, key, out)),
            (
                "roll_loot",
                qcore_director_roll_loot(d, key, w, 4, 0.0, &mut item),
            ),
            ("generate_world", world_statuses[0]),
            ("names", world_statuses[1]),
            (
                "pack_key",
                qcore_director_decide_pack(d, key, &good, 1, 0.5, out, 1),
            ),
            (
                "member_keys",
                qcore_director_decide_pack(d, good, keys.as_ptr(), 2, 0.5, out, 2),
            ),
        ]
    }
}

fn new_director() -> *mut QcoreDirector {
    let mut director = null_mut();
    // SAFETY: `director` is a live local.
    assert_eq!(unsafe { qcore_director_new(7, &mut director) }, QCORE_OK);
    assert!(!director.is_null());
    director
}

fn log(d: *mut QcoreDirector) -> String {
    let mut buf = vec![0u8; 4096];
    let mut needed = 0;
    // SAFETY: `d` is live, and the buffer has the capacity given.
    let status = unsafe { qcore_director_log(d, buf.as_mut_ptr().cast(), buf.len(), &mut needed) };
    assert_eq!(status, QCORE_OK);
    buf.truncate(needed);
    String::from_utf8(buf).unwrap()
}

/// Runs `calls` on a director with a queued event and checks that they change nothing: the
/// log stays, and so does the next decision with its event and its counter.
fn assert_changes_nothing(calls: impl FnOnce(*mut QcoreDirector)) {
    let (d, twin) = (new_director(), new_director());
    let mut intents = [9i32; 2];
    let key = c"m".as_ptr();
    // SAFETY: both directors are live until freed; the outputs are live locals.
    unsafe {
        for d in [d, twin] {
            assert_eq!(qcore_director_push_event(d, key, 1, 2.0), QCORE_OK);
        }
        calls(d);
        assert_eq!(log(d), log(twin));
        for (d, intent) in [d, twin].into_iter().zip(&mut intents) {
            let pack = qcore_director_decide_pack(d, key, &key, 1, 0.5, intent, 1);
            assert_eq!(pack, QCORE_OK);
        }
        assert_eq!(intents[0], intents[1]);
        assert_eq!(log(d), log(twin));
        qcore_director_free(d);
        qcore_director_free(twin);
    }
}

#[test]
fn a_null_director_is_refused_by_every_function() {
    let d = null_mut();
    for (name, status) in keyed_calls(d, c"k".as_ptr()) {
        assert_eq!(status, QCORE_NULL_POINTER, "{name}");
    }
    assert_eq!(last_error(), "director is NULL");
    let (mut seed, mut needed) = (0u64, 0usize);
    // SAFETY: the functions accept a NULL director; the outputs are live locals.
    unsafe {
        assert_eq!(qcore_director_run_seed(d, &mut seed), QCORE_NULL_POINTER);
        assert_eq!(
            qcore_director_log(d, null_mut(), 0, &mut needed),
            QCORE_NULL_POINTER
        );
        qcore_director_free(d);
    }
}

#[test]
fn null_and_invalid_keys_are_refused_everywhere() {
    assert_changes_nothing(|d| {
        for (name, status) in keyed_calls(d, null()) {
            assert_eq!(status, QCORE_NULL_POINTER, "{name}");
        }
        assert_eq!(last_error(), "member_keys[1] is NULL");
        for (name, status) in keyed_calls(d, c"a\xff".as_ptr()) {
            assert_eq!(status, QCORE_INVALID_UTF8, "{name}");
        }
        assert!(last_error().starts_with("member_keys[1] is not valid UTF-8"));
        for key in [c"", c"a b", c"a,b"] {
            for (name, status) in keyed_calls(d, key.as_ptr()) {
                // These two only look a key up: any text will do, as in Rust.
                let any_text = ["stream_seed", "decoherence"].contains(&name);
                let expected = if any_text {
                    QCORE_OK
                } else {
                    QCORE_INVALID_ARGUMENT
                };
                assert_eq!(status, expected, "{name} {key:?}");
            }
        }
    });
}

#[test]
fn null_director_arguments_are_refused() {
    let k = c"m".as_ptr();
    let (w, mut intents, mut bits) = ([1.0; 4], [0i32; 4], [0u8; 4]);
    let (mut item, mut needed) = (0u32, 0usize);
    let index = [0u32, 1];
    let names = [k, c"n".as_ptr()];
    // SAFETY: NULL pointers are what the functions check for; all others are to live
    // locals with the size given, and the closure gets a live director.
    assert_changes_nothing(|d| unsafe {
        let null_f64 = null::<f64>();
        let statuses = [
            qcore_director_new(1, null_mut()),
            qcore_director_run_seed(d, null_mut()),
            qcore_director_stream_seed(d, k, null_mut()),
            qcore_director_set_disposition(d, k, null(), 4),
            qcore_director_decoherence(d, k, null_mut()),
            qcore_director_intent_distribution(d, k, null_mut(), 4),
            // The size is fixed, so this is no question for it.
            qcore_director_intent_distribution(d, k, null_mut(), 0),
            qcore_director_decide(d, k, null_mut()),
            qcore_director_decide_pack(d, k, null(), 1, 0.5, intents.as_mut_ptr(), 1),
            qcore_director_decide_pack(d, k, &k, 1, 0.5, null_mut(), 1),
            qcore_director_roll_loot(d, k, null(), 4, 0.0, &mut item),
            qcore_director_roll_loot(d, k, w.as_ptr(), 4, 0.0, null_mut()),
            qcore_director_log(d, null_mut(), 8, &mut needed),
            qcore_director_log(d, null_mut(), 0, null_mut()),
        ];
        assert_eq!(statuses, [QCORE_NULL_POINTER; 14]);

        let (n, i, w) = (names.as_ptr(), index.as_ptr(), w.as_ptr());
        let out = bits.as_mut_ptr();
        for (names, priors, from, to, strength, out) in [
            (null(), w, i, i, w, out),
            (n, null_f64, i, i, w, out),
            (n, w, null(), i, w, out),
            (n, w, i, null(), w, out),
            (n, w, i, i, null_f64, out),
            (n, w, i, i, w, null_mut()),
        ] {
            let status = qcore_director_generate_world(
                d, k, names, priors, 2, from, to, strength, 1, out, 2,
            );
            assert_eq!(status, QCORE_NULL_POINTER, "{}", last_error());
        }
    });
}

#[test]
fn director_counts_codes_and_ranges_are_checked() {
    let k = c"m".as_ptr();
    let names: Vec<_> = (0..17)
        .map(|i| std::ffi::CString::new(format!("n{i}")).unwrap())
        .collect();
    let names: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
    let (names, w) = (names.as_ptr(), [1.0; 17]);
    let (mut intents, mut item, mut bits) = ([0i32; 5], 0u32, [0u8; 17]);
    let (intents, bits, w) = (intents.as_mut_ptr(), bits.as_mut_ptr(), w.as_ptr());
    // SAFETY: every pointer is to a live local with at least the size given, except for
    // counts above the limits, which the functions refuse before any access.
    assert_changes_nothing(|d| unsafe {
        let refused = |status| assert_eq!(status, QCORE_INVALID_ARGUMENT);
        for count in [0, 3, 5, usize::MAX] {
            refused(qcore_director_set_disposition(d, k, w, count));
        }
        for count in [0, 5, usize::MAX] {
            refused(qcore_director_decide_pack(
                d, k, names, count, 0.5, intents, 5,
            ));
        }
        for count in [0, 1, 3, 15, 17, usize::MAX] {
            refused(qcore_director_roll_loot(d, k, w, count, 0.0, &mut item));
        }
        let world = |factors, from: u32, to: u32, strength: f64, links| {
            let (from, to, strength) = (&from, &to, &strength);
            qcore_director_generate_world(
                d, k, names, w, factors, from, to, strength, links, bits, 17,
            )
        };
        for count in [0, 17, usize::MAX] {
            refused(world(count, 0, 1, 0.5, 0));
        }
        refused(world(2, 0, 1, 0.5, usize::MAX));
        refused(world(2, 0, 1, 0.5, isize::MAX as usize / 8));
        refused(world(2, 0, 2, 0.5, 1));
        refused(world(2, u32::MAX, 1, 0.5, 1));
        refused(world(2, 1, 1, 0.5, 1));
        refused(world(2, 0, 1, 1.5, 1));
        for code in [-1, 5, i32::MIN, i32::MAX] {
            refused(qcore_director_push_event(d, k, code, 1.0));
            assert_eq!(last_error(), format!("unknown event code {code}"));
        }
        for bad in [-1.5, 4.5, f64::NAN, f64::INFINITY] {
            refused(qcore_director_push_event(d, k, QCORE_EVENT_DAMAGED, bad));
            refused(qcore_director_set_decoherence(d, k, bad));
            refused(qcore_director_decide_pack(d, k, names, 2, bad, intents, 5));
            refused(qcore_director_roll_loot(d, k, w, 4, bad, &mut item));
            refused(qcore_director_set_disposition(
                d,
                k,
                [bad.min(-1.0); 4].as_ptr(),
                4,
            ));
        }
    });
}

#[test]
fn director_buffers_one_element_short_are_refused_and_not_written() {
    let k = c"m".as_ptr();
    let names = [k, c"n".as_ptr(), c"o".as_ptr()];
    let (mut p, mut intents, mut bits) = ([9f64; 4], [9i32; 3], [9u8; 3]);
    // SAFETY: every pointer is to a live local with at least the size given.
    assert_changes_nothing(|d| unsafe {
        let (names, w) = (names.as_ptr(), [0.5; 3]);
        let mut text = vec![b'x'; 4096];
        let (buf, mut needed) = (text.as_mut_ptr().cast::<c_char>(), 0);
        let statuses = [
            qcore_director_intent_distribution(d, k, p.as_mut_ptr(), 3),
            qcore_director_decide_pack(d, k, names, 3, 0.5, intents.as_mut_ptr(), 2),
            qcore_director_generate_world(
                d,
                k,
                names,
                w.as_ptr(),
                3,
                null(),
                null(),
                null(),
                0,
                bits.as_mut_ptr(),
                2,
            ),
            qcore_director_log(d, null_mut(), 0, &mut needed),
            // Room for the text but not for its NUL.
            qcore_director_log(d, buf, log(d).len(), &mut needed),
        ];
        assert_eq!(statuses, [QCORE_BUFFER_TOO_SMALL; 5]);
        assert_eq!(needed, log(d).len());
        assert!(text.iter().all(|&byte| byte == b'x'));
    });
    assert_eq!((p, intents, bits), ([9.0; 4], [9; 3], [9; 3]));
}

#[test]
fn misaligned_director_pointers_are_refused() {
    let k = c"m".as_ptr();
    let mut space = [0u64; 8];
    let odd = space.as_mut_ptr().cast::<u8>().wrapping_add(1);
    let mut intent = 0;
    // SAFETY: the odd pointers stay inside `space` and are refused before any access.
    assert_changes_nothing(|d| unsafe {
        let statuses = [
            qcore_director_set_disposition(d, k, odd.cast(), 4),
            qcore_director_intent_distribution(d, k, odd.cast(), 4),
            qcore_director_decide(d, k, odd.cast()),
            qcore_director_decide_pack(d, k, odd.cast(), 1, 0.5, &mut intent, 1),
        ];
        assert_eq!(statuses, [QCORE_INVALID_ARGUMENT; 4]);
        assert_eq!(last_error(), "member_keys is not aligned");
    });
}

#[test]
fn replay_refuses_null_pointers_and_impossible_lengths() {
    let text = c"x".as_ptr();
    let (mut a, mut b, mut c) = (1u64, 2u64, 3u64);
    // SAFETY: NULL pointers and lengths no memory has are refused before any access; the
    // rest are live locals.
    unsafe {
        let statuses = [
            qcore_director_replay(null(), 0, &mut a, &mut b, &mut c),
            qcore_director_replay(null(), 1, &mut a, &mut b, &mut c),
            qcore_director_replay(text, 1, null_mut(), &mut b, &mut c),
            qcore_director_replay(text, 1, &mut a, null_mut(), &mut c),
            qcore_director_replay(text, 1, &mut a, &mut b, null_mut()),
        ];
        assert_eq!(statuses, [QCORE_NULL_POINTER; 5]);
        let status = qcore_director_replay(text, usize::MAX, &mut a, &mut b, &mut c);
        assert_eq!(status, QCORE_INVALID_ARGUMENT);
    }
    assert_eq!((a, b, c), (1, 2, 3));
}
