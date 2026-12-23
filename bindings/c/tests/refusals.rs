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
        ]
    };
    assert_eq!(statuses, [QCORE_NULL_POINTER; 7]);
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
    for gate in [QCORE_GATE_CX, QCORE_GATE_CZ] {
        assert_eq!(apply(gate, &[0, 2]), QCORE_OK);
        assert_eq!(apply(gate, &[0]), QCORE_INVALID_ARGUMENT);
        assert_eq!(apply(gate, &[1, 1]), QCORE_INVALID_ARGUMENT);
        assert_eq!(apply(gate, &[0, 3]), QCORE_INVALID_ARGUMENT);
    }
    assert_eq!(apply(QCORE_GATE_H, &[]), QCORE_INVALID_ARGUMENT);
    assert_eq!(apply(QCORE_GATE_CX, &[0, 1, 2]), QCORE_INVALID_ARGUMENT);
    for gate in [-1, 7, i32::MIN, i32::MAX] {
        assert_eq!(apply(gate, &[0]), QCORE_INVALID_ARGUMENT);
        assert_eq!(last_error(), format!("unknown gate code {gate}"));
    }
    // SAFETY: `s` is live and not used again.
    unsafe { qcore_session_free(s) };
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
