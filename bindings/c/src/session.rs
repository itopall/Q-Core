//! The exported `Session` functions (`docs/c-abi.md`, D3).

use qcore_director::register::{self, Rotation, MAX_MIXED_QUBITS};
use qcore_director::MAX_DISTRIBUTION_QUBITS;
use qcore_ir::{Circuit, Gate};
use qcore_rt::Session;
use qcore_sim::SimOptions;

use crate::guard::{self, Guarded};
use crate::raw::{self, ArrayOut, Out};
use crate::status::{Failure, QCORE_INVALID_ARGUMENT, QCORE_TOO_MANY_QUBITS};

/// Most qubits a session takes: a 16 MiB state. A larger one could fail to allocate,
/// which would end the process.
pub const QCORE_MAX_QUBITS: u32 = 20;

/// Most qubits a mixed session takes: a 16 MiB state.
pub const QCORE_MAX_MIXED_QUBITS: u32 = 10;
const _: () = assert!(QCORE_MAX_MIXED_QUBITS as usize == MAX_MIXED_QUBITS);

/// Bytes of the largest save: a session of `QCORE_MAX_QUBITS`, or a mixed one of
/// `QCORE_MAX_MIXED_QUBITS`.
const MAX_SAVE: usize = (16 << QCORE_MAX_QUBITS) + 52;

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
/// Pauli Y.
pub const QCORE_GATE_Y: i32 = 7;
/// Undoes `QCORE_GATE_S`.
pub const QCORE_GATE_SDG: i32 = 8;
/// Undoes `QCORE_GATE_T`.
pub const QCORE_GATE_TDG: i32 = 9;
/// Swaps two qubits.
pub const QCORE_GATE_SWAP: i32 = 10;

/// Rotation about X.
pub const QCORE_ROTATION_RX: i32 = 0;
/// Rotation about Y: changes the odds, sin²(angle / 2) for 1 from 0.
pub const QCORE_ROTATION_RY: i32 = 1;
/// Rotation about Z.
pub const QCORE_ROTATION_RZ: i32 = 2;
/// Phase: turns the wave by the angle and changes no odds.
pub const QCORE_ROTATION_P: i32 = 3;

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

/// Creates a mixed session, whose qubits `qcore_session_fade` can make less certain, on at
/// most `QCORE_MAX_MIXED_QUBITS` qubits. It has no amplitudes; every other function works
/// on it. Free it with `qcore_session_free`.
///
/// # Safety
///
/// `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_new_mixed(
    num_qubits: u32,
    seed: u64,
    out: *mut *mut QcoreSession,
) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        if num_qubits > QCORE_MAX_MIXED_QUBITS {
            return Err(Failure::new(
                QCORE_TOO_MANY_QUBITS,
                format!(
                    "{num_qubits} qubits requested, a mixed session has at most \
                     {QCORE_MAX_MIXED_QUBITS}"
                ),
            ));
        }
        let options = SimOptions::default();
        let session = Session::with_density_matrix(num_qubits as usize, seed, options, None)?;
        out.set(raw::into_handle(QcoreSession {
            state: Guarded::new(session),
        }));
        Ok(())
    })
}

/// Creates a copy of `session` to look ahead with: acting on it changes nothing in the
/// original. It draws from a generator of its own, started at `seed`, so its measurements
/// do not give away the original's. Free it with `qcore_session_free`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_fork(
    session: *mut QcoreSession,
    seed: u64,
    out: *mut *mut QcoreSession,
) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        session.state.with(|s| {
            out.set(raw::into_handle(QcoreSession {
                state: Guarded::new(s.fork(seed)),
            }));
            Ok(())
        })
    })
}

/// Writes the session's state and generator as bytes for `qcore_session_restore`:
/// `16 * 2^n + 52` of them, or `16 * 4^n + 52` for a mixed session.
///
/// `needed` always receives the number; sizes work as in `qcore_session_probabilities`.
/// Repeating a call after a restore gives the same outcome, so loading a save again does
/// not turn the luck. A save loads in later Q-Core versions and in the other bindings.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for `cap` writes, or NULL with `cap` 0; `needed` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_save(
    session: *mut QcoreSession,
    out: *mut u8,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `out` and `needed` are as this function's contract says.
        let out = unsafe { ArrayOut::new(out, cap, needed, "out") }?;
        session.state.with(|s| {
            // Before the save runs the queued gates, as in `qcore_session_probabilities`.
            out.reserve(s.save_len()?)?;
            out.fill(s.save()?.into_iter());
            Ok(())
        })
    })
}

/// Creates a session from the `len` bytes of `qcore_session_save` and writes its handle to
/// `out`, or NULL on failure. Damaged bytes give `QCORE_SAVE_FORMAT`; a save of a session
/// larger than this library makes gives `QCORE_TOO_MANY_QUBITS`. Free it with
/// `qcore_session_free`.
///
/// # Safety
///
/// `bytes` must be valid for `len` reads; `out` must be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_restore(
    bytes: *const u8,
    len: usize,
    out: *mut *mut QcoreSession,
) -> i32 {
    guard::run(|| {
        // SAFETY: `out` is valid for one write by this function's contract.
        let out = unsafe { Out::new(out, "out") }?;
        out.set(std::ptr::null_mut());
        // SAFETY: `bytes` is valid for `len` reads by this function's contract.
        let bytes = unsafe { raw::bytes(bytes, len, "bytes") }?;
        if len > MAX_SAVE {
            return Err(Failure::new(
                QCORE_TOO_MANY_QUBITS,
                format!("a save has at most {MAX_SAVE} bytes here, got {len}"),
            ));
        }
        let session = Session::restore(bytes)?;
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
/// `session` must be NULL or a live handle from a function that creates sessions, and must
/// not be used again.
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
/// for `QCORE_GATE_CX` and `QCORE_GATE_CZ`, or the two qubits of `QCORE_GATE_SWAP`.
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
        (QCORE_GATE_Y, &[q]) => circuit.y(q as usize)?,
        (QCORE_GATE_SDG, &[q]) => circuit.gate(Gate::Sdg, q as usize)?,
        (QCORE_GATE_TDG, &[q]) => circuit.gate(Gate::Tdg, q as usize)?,
        (QCORE_GATE_SWAP, &[a, b]) => circuit.swap(a as usize, b as usize)?,
        (QCORE_GATE_H..=QCORE_GATE_SWAP, _) => {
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

/// Applies a rotation, a `QCORE_ROTATION_` code, to `qubit`, with `angle` in radians and
/// Qiskit's conventions.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_rotate(
    session: *mut QcoreSession,
    rotation: i32,
    qubit: u32,
    angle: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        session.state.with(|s| {
            let (mut circuit, qubit) = (Circuit::new(s.num_qubits(), 0), qubit as usize);
            match rotation {
                QCORE_ROTATION_RX => circuit.rx(angle, qubit)?,
                QCORE_ROTATION_RY => circuit.ry(angle, qubit)?,
                QCORE_ROTATION_RZ => circuit.rz(angle, qubit)?,
                QCORE_ROTATION_P => circuit.p(angle, qubit)?,
                _ => {
                    return Err(Failure::new(
                        QCORE_INVALID_ARGUMENT,
                        format!("unknown rotation code {rotation}"),
                    ))
                }
            };
            s.apply(&circuit)?;
            Ok(())
        })
    })
}

/// Turns `qubit` by `angle` radians with a rotation, a `QCORE_ROTATION_` code, only where
/// every one of the `num_controls` qubits in `controls` is 1; elsewhere nothing changes.
/// One control gives CRX, CRY, CRZ or CP. `QCORE_ROTATION_P` by pi on two controls is CCZ,
/// and between two `QCORE_GATE_H` on `qubit` a Toffoli. A refused call leaves the session
/// as it was.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `controls` must be
/// valid for `num_controls` reads.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_rotate_if(
    session: *mut QcoreSession,
    rotation: i32,
    controls: *const u32,
    num_controls: usize,
    qubit: u32,
    angle: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `controls` is valid for `num_controls` reads by this function's contract.
        let controls = unsafe { qubit_list(controls, num_controls) }?;
        let rotation = match rotation {
            QCORE_ROTATION_RX => Rotation::X,
            QCORE_ROTATION_RY => Rotation::Y,
            QCORE_ROTATION_RZ => Rotation::Z,
            QCORE_ROTATION_P => Rotation::Phase,
            _ => {
                return Err(Failure::new(
                    QCORE_INVALID_ARGUMENT,
                    format!("unknown rotation code {rotation}"),
                ))
            }
        };
        session.state.with(|s| {
            Ok(register::rotate_if(
                s,
                rotation,
                &controls,
                qubit as usize,
                angle,
            )?)
        })
    })
}

/// Gives `qubits`, which must be in state 0, the odds `weights[i] / sum` for outcome `i`,
/// where bit `j` of `i` is `qubits[j]`. Takes 1 to 16 weights; weights left out are zero.
///
/// Reset the qubits first. A call refused because one of them is in use has read the
/// state, which counts as a call.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `qubits` must be
/// valid for `num_qubits` reads and `weights` for `num_weights` reads.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_prepare(
    session: *mut QcoreSession,
    qubits: *const u32,
    num_qubits: usize,
    weights: *const f64,
    num_weights: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `qubits` is valid for `num_qubits` reads by this function's contract.
        let qubits = unsafe { qubit_list(qubits, num_qubits) }?;
        // SAFETY: `weights` is valid for `num_weights` reads by this function's contract.
        let weights = unsafe {
            raw::input(
                weights,
                num_weights,
                1 << MAX_DISTRIBUTION_QUBITS,
                "weights",
            )
        }?;
        session
            .state
            .with(|s| Ok(register::prepare(s, &qubits, weights)?))
    })
}

/// Links `b`, which must be in state 0, to `a`: measuring both gives the same outcome in the
/// share `agreement` of cases, from 0 to 1, whatever the odds of `a`, which stay. 1 links
/// them fully, 0 makes them always differ, and 0.5 leaves them unlinked. Refusals count as
/// in `qcore_session_prepare`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_link(
    session: *mut QcoreSession,
    a: u32,
    b: u32,
    agreement: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        session
            .state
            .with(|s| Ok(register::link(s, a as usize, b as usize, agreement)?))
    })
}

/// Makes `qubit` less certain by `amount` in [0, 1]: its odds move towards 50 % and its
/// links weaken; 1 forgets it. The odds of the other qubits stay, and no random draw is
/// used. Needs a session from `qcore_session_new_mixed`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_fade(
    session: *mut QcoreSession,
    qubit: u32,
    amount: f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        session
            .state
            .with(|s| Ok(s.depolarize(qubit as usize, amount)?))
    })
}

/// A list of qubits as the engine counts them.
///
/// # Safety
///
/// `qubits` must be valid for `num_qubits` reads.
unsafe fn qubit_list(qubits: *const u32, num_qubits: usize) -> Result<Vec<usize>, Failure> {
    // SAFETY: `qubits` is valid for `num_qubits` reads by this function's contract.
    let qubits = unsafe { raw::input(qubits, num_qubits, QCORE_MAX_QUBITS as usize, "qubits") }?;
    Ok(qubits.iter().map(|&q| q as usize).collect())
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

/// Writes the exact odds of the `2^k` outcomes on `k` qubits, without collapsing: entry `i`
/// is the probability of outcome `i`, where bit `j` of `i` is `qubits[j]`, as in
/// `qcore_session_prepare`. `cap` must be at least `2^num_qubits`.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `qubits` must be
/// valid for `num_qubits` reads and `out` for `cap` writes.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_odds(
    session: *mut QcoreSession,
    qubits: *const u32,
    num_qubits: usize,
    out: *mut f64,
    cap: usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle is as this function's contract says.
        let session = unsafe { raw::handle(session, "session") }?;
        // SAFETY: `qubits` is valid for `num_qubits` reads by this function's contract.
        let qubits = unsafe { qubit_list(qubits, num_qubits) }?;
        // SAFETY: `out` is valid for `cap` writes by this function's contract.
        let out = unsafe { ArrayOut::fixed(out, cap, "out") }?;
        session.state.with(|s| {
            // Before the peek, as in `qcore_session_probabilities`.
            out.reserve(1 << qubits.len())?;
            out.fill(register::odds(s, &qubits)?.into_iter());
            Ok(())
        })
    })
}

/// Writes the correlation of the outcomes of `a` and `b`, without collapsing: 1 if they
/// always agree, -1 if they always differ, 0 if one tells nothing about the other or either
/// is certain.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_correlation(
    session: *mut QcoreSession,
    a: u32,
    b: u32,
    out: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            out.set(register::correlation(s, a as usize, b as usize)?);
            Ok(())
        })
    })
}

/// Writes how entangled `a` and `b` are with each other, without collapsing: 0 not at all,
/// 1 fully, as in a Bell pair, in any basis. Counts only what the two share with each other,
/// so each pair of a three-qubit GHZ state gives 0; on a mixed session it is what survives
/// the noise.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_entanglement(
    session: *mut QcoreSession,
    a: u32,
    b: u32,
    out: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            out.set(register::entanglement(s, a as usize, b as usize)?);
            Ok(())
        })
    })
}

/// Writes how entangled `qubit` is with all the other qubits together, without collapsing:
/// 0 when it stands alone, 1 when its own odds are 50 % but the whole is certain. A mixed
/// session returns `QCORE_ENGINE_ERROR`, since there noise and entanglement look alike.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `out` must be valid
/// for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_entanglement_with_rest(
    session: *mut QcoreSession,
    qubit: u32,
    out: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: both pointers are as this function's contract says.
        let (session, out) = unsafe { (raw::handle(session, "session")?, Out::new(out, "out")?) };
        session.state.with(|s| {
            out.set(register::entanglement_with_rest(s, qubit as usize)?);
            Ok(())
        })
    })
}

/// Writes how the way in which `qubits[0]` is 1 stands to the way in which it is 0, without
/// collapsing. The length of (x, y) is how strongly the two ways interfere, from 0 to 1;
/// its angle, `atan2(y, x)`, is how far the way of 1 is ahead: 0 adds up, pi cancels.
///
/// Several qubits are read as one linked thing whose two ways differ on every one of them.
/// `(1 + x) / 2` is the probability of 0 once the ways meet: `QCORE_GATE_H` on a single
/// qubit.
///
/// # Safety
///
/// `session` must be NULL or a live handle no other thread is using; `qubits` must be
/// valid for `num_qubits` reads; `x` and `y` must each be valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_session_wave(
    session: *mut QcoreSession,
    qubits: *const u32,
    num_qubits: usize,
    x: *mut f64,
    y: *mut f64,
) -> i32 {
    guard::run(|| {
        // SAFETY: the handle and both outputs are as this function's contract says.
        let (session, x, y) = unsafe {
            (
                raw::handle(session, "session")?,
                Out::new(x, "x")?,
                Out::new(y, "y")?,
            )
        };
        // SAFETY: `qubits` is valid for `num_qubits` reads by this function's contract.
        let qubits = unsafe { qubit_list(qubits, num_qubits) }?;
        session.state.with(|s| {
            let wave = register::wave(s, &qubits)?;
            x.set(wave.0);
            y.set(wave.1);
            Ok(())
        })
    })
}

/// Writes the amplitudes as interleaved (re, im) pairs, `2 * 2^n` doubles, without
/// collapsing.
///
/// `needed` always receives `2 * 2^n`; sizes work as in `qcore_session_probabilities`. A
/// mixed session has no amplitudes and gives `QCORE_ENGINE_ERROR`.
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
            let (mut copy, q) = (null_mut(), [0u32]);
            assert_eq!(
                [
                    qcore_session_rotate(broken, QCORE_ROTATION_RY, 0, 1.0),
                    qcore_session_prepare(broken, q.as_ptr(), 1, &1.0, 1),
                    qcore_session_link(broken, 0, 1, 1.0),
                    qcore_session_fade(broken, 0, 1.0),
                    qcore_session_odds(broken, q.as_ptr(), 1, &mut p, 1),
                    qcore_session_correlation(broken, 0, 1, &mut p),
                    qcore_session_wave(broken, q.as_ptr(), 1, &mut p, &mut { 0.0 }),
                    qcore_session_fork(broken, 1, &mut copy),
                    qcore_session_save(broken, null_mut(), 0, &mut needed),
                ],
                [QCORE_POISONED; 9]
            );
            assert!(copy.is_null());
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
