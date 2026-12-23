//! The exported `Session` functions (`docs/c-abi.md`, D3).

use qcore_ir::Circuit;
use qcore_rt::Session;

use crate::guard::{self, Guarded};
use crate::raw::{self, ArrayOut, Out};
use crate::status::{Failure, QCORE_INVALID_ARGUMENT, QCORE_TOO_MANY_QUBITS};

/// Most qubits a session takes: a 16 MiB state. A larger one could fail to allocate,
/// which would end the process.
pub const QCORE_MAX_QUBITS: u32 = 20;

/// Hadamard.
pub const QCORE_GATE_H: i32 = 0;
/// Pauli X.
pub const QCORE_GATE_X: i32 = 1;
/// Pauli Z.
pub const QCORE_GATE_Z: i32 = 2;
/// Phase gate, the square root of Z.
pub const QCORE_GATE_S: i32 = 3;
/// T gate, the square root of S.
pub const QCORE_GATE_T: i32 = 4;
/// Controlled X on (control, target).
pub const QCORE_GATE_CX: i32 = 5;
/// Controlled Z on (control, target).
pub const QCORE_GATE_CZ: i32 = 6;

/// A live quantum state with its own random generator.
pub struct QcoreSession {
    state: Guarded<Session>,
}

// A handle may move between threads (the header says so).
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<QcoreSession>();
};

/// Creates a session on `num_qubits` qubits in the all-zeros state and writes its handle
/// to `out`, or NULL on failure. Free it with `qcore_session_free`.
///
/// # Safety
///
/// `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_new(
    num_qubits: u32,
    seed: u64,
    out: *mut *mut QcoreSession,
) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        if num_qubits > QCORE_MAX_QUBITS {
            return Err(Failure::new(
                QCORE_TOO_MANY_QUBITS,
                format!("{num_qubits} qubits requested, at most {QCORE_MAX_QUBITS} supported"),
            ));
        }
        let session = Session::new(num_qubits as usize, seed)?;
        out.set(raw::into_handle(QcoreSession {
            state: Guarded::new(session),
        }));
        Ok(())
    })
}

/// Frees a session. NULL is ignored.
///
/// # Safety
///
/// `session` must be NULL or a live handle from `qcore_session_new`, and must not be used
/// again.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_free(session: *mut QcoreSession) {
    guard::run_unrecorded(|| {
        // SAFETY: this function's contract is `free_handle`'s.
        unsafe { raw::free_handle(session) };
        Ok(())
    });
}

/// Writes the number of qubits to `out`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_num_qubits(
    session: *mut QcoreSession,
    out: *mut u32,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            // At most QCORE_MAX_QUBITS, so the cast keeps the value.
            out.set(s.num_qubits() as u32);
            Ok(())
        })
    })
}

/// Applies one gate, a `QCORE_GATE_` code, to `qubits`: one qubit, or (control, target)
/// for `QCORE_GATE_CX` and `QCORE_GATE_CZ`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `qubits` must be
/// valid for `num_qubits` reads.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_apply_gate(
    session: *mut QcoreSession,
    gate: i32,
    qubits: *const u32,
    num_qubits: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `qubits` is valid for `num_qubits` reads by this function's contract.
        let qubits = unsafe { raw::input(qubits, num_qubits, 2, "qubits") }?;
        session.state.with(|s| {
            s.apply(&gate_circuit(s.num_qubits(), gate, qubits)?)?;
            Ok(())
        })
    })
}

fn gate_circuit(width: usize, gate: i32, qubits: &[u32]) -> Result<Circuit, Failure> {
    let mut circuit = Circuit::new(width, 0);
    match (gate, qubits) {
        (QCORE_GATE_H, &[q]) => circuit.h(q as usize)?,
        (QCORE_GATE_X, &[q]) => circuit.x(q as usize)?,
        (QCORE_GATE_Z, &[q]) => circuit.z(q as usize)?,
        (QCORE_GATE_S, &[q]) => circuit.s(q as usize)?,
        (QCORE_GATE_T, &[q]) => circuit.t(q as usize)?,
        (QCORE_GATE_CX, &[control, target]) => circuit.cx(control as usize, target as usize)?,
        (QCORE_GATE_CZ, &[control, target]) => circuit.cz(control as usize, target as usize)?,
        (QCORE_GATE_H..=QCORE_GATE_CZ, _) => {
            return Err(Failure::new(
                QCORE_INVALID_ARGUMENT,
                format!("gate {gate} does not act on {} qubit(s)", qubits.len()),
            ))
        }
        _ => {
            return Err(Failure::new(
                QCORE_INVALID_ARGUMENT,
                format!("unknown gate code {gate}"),
            ))
        }
    };
    Ok(circuit)
}

/// Measures `qubit` in the Z basis, collapsing the state, and writes 0 or 1 to `out`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_measure(
    session: *mut QcoreSession,
    qubit: u32,
    out: *mut u8,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            out.set(u8::from(s.measure(qubit as usize)?));
            Ok(())
        })
    })
}

/// Resets `qubit` to 0: measures it, and flips it when the outcome is 1.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_reset(session: *mut QcoreSession, qubit: u32) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        session.state.with(|s| Ok(s.reset(qubit as usize)?))
    })
}

/// Writes the exact probability that measuring `qubit` gives 1, without collapsing.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_probability(
    session: *mut QcoreSession,
    qubit: u32,
    out: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            out.set(s.probability(qubit as usize)?);
            Ok(())
        })
    })
}

/// Writes the exact probability of every basis state, `2^n` doubles, without collapsing.
///
/// `needed` always receives `2^n`. A NULL `out` with `cap` 0 asks for the size only and
/// returns `QCORE_BUFFER_TOO_SMALL`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for `cap` writes, or NULL with `cap` 0; `needed` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_probabilities(
    session: *mut QcoreSession,
    out: *mut f64,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `out` and `needed` are as this function's contract says.
        let out = unsafe { ArrayOut::new(out, cap, needed, "out") }?;
        session.state.with(|s| {
            // Before the peek: it would run the queued gates, and a refused call must
            // leave the session as it was.
            out.reserve(1 << s.num_qubits())?;
            out.fill(s.probabilities()?.into_iter());
            Ok(())
        })
    })
}

/// Writes the amplitudes as interleaved (re, im) pairs, `2 * 2^n` doubles, without
/// collapsing.
///
/// `needed` always receives `2 * 2^n`; sizes work as in `qcore_session_probabilities`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for `cap` writes, or NULL with `cap` 0; `needed` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_amplitudes(
    session: *mut QcoreSession,
    out: *mut f64,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `out` and `needed` are as this function's contract says.
        let out = unsafe { ArrayOut::new(out, cap, needed, "out") }?;
        session.state.with(|s| {
            // Before the peek, as in `qcore_session_probabilities`.
            out.reserve(2 << s.num_qubits())?;
            out.fill(s.amplitudes()?.iter().flat_map(|a| [a.re, a.im]));
            Ok(())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::{QCORE_OK, QCORE_PANIC, QCORE_POISONED};
    use std::ptr::null_mut;

    fn new_session() -> *mut QcoreSession {
        let mut session = null_mut();
        // SAFETY: `session` is a live local.
        assert_eq!(unsafe { qcore_session_new(2, 1, &mut session) }, QCORE_OK);
        session
    }

    #[test]
    fn a_panic_poisons_only_its_own_handle() {
        let (broken, healthy) = (new_session(), new_session());
        let status = guard::run(|| {
            // SAFETY: `broken` is live and used only here.
            let session = unsafe { raw::handle(broken, "session") }?;
            session.state.with(|_| panic!("forced"))
        });
        assert_eq!(status, QCORE_PANIC);
        assert_eq!(crate::status::last_message(), "Q-Core panicked: forced");

        let (mut bit, mut n, mut p, mut needed) = (0u8, 0u32, 0f64, 0usize);
        // SAFETY: both handles are live until freed below, and every output is a local.
        unsafe {
            assert_eq!(qcore_session_measure(broken, 0, &mut bit), QCORE_POISONED);
            assert_eq!(qcore_session_num_qubits(broken, &mut n), QCORE_POISONED);
            assert_eq!(qcore_session_reset(broken, 0), QCORE_POISONED);
            assert_eq!(qcore_session_probability(broken, 0, &mut p), QCORE_POISONED);
            assert_eq!(
                qcore_session_apply_gate(broken, QCORE_GATE_H, &0, 1),
                QCORE_POISONED
            );
            for peek in [qcore_session_probabilities, qcore_session_amplitudes] {
                assert_eq!(peek(broken, null_mut(), 0, &mut needed), QCORE_POISONED);
            }
            assert_eq!(qcore_session_measure(healthy, 0, &mut bit), QCORE_OK);
            qcore_session_free(broken);
            qcore_session_free(healthy);
        }
    }

    #[test]
    fn a_panic_outside_a_handle_is_a_status() {
        assert_eq!(guard::run(|| panic!("{}", "formatted")), QCORE_PANIC);
        assert_eq!(crate::status::last_message(), "Q-Core panicked: formatted");
        let odd = guard::run(|| std::panic::panic_any(7));
        assert_eq!(odd, QCORE_PANIC);
    }
}
