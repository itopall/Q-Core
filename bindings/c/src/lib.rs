//! C ABI for Q-Core (`docs/c-abi.md`). The committed header, `include/qcore.h`, is
//! generated from this source by `cbindgen`.
//!
//! Pointers become references only in `raw`; `status` and `guard` hold no `unsafe`.

#[cfg(panic = "abort")]
compile_error!("qcore-c catches panics at the C boundary and needs panic = \"unwind\"");

mod director;
mod guard;
mod raw;
mod session;
mod status;

pub use director::*;
pub use session::*;
pub use status::*;

use raw::TextOut;

/// Version of this ABI. It goes up when a function, a code or a rule changes; adding one
/// leaves it as it is.
pub const QCORE_ABI_VERSION: u32 = 1;

/// Returns the `QCORE_ABI_VERSION` the library was built with. Compare it with the
/// header's before any other call and stop when they differ.
#[no_mangle]
pub extern "C" fn qcore_abi_version() -> u32 {
    QCORE_ABI_VERSION
}

/// Writes the Q-Core version, such as `0.20.0`, as NUL-terminated text.
///
/// `needed` always receives the length without the NUL, so `cap` must be at least
/// `needed + 1`. A NULL `buf` with `cap` 0 asks for the length only and returns
/// `QCORE_BUFFER_TOO_SMALL`.
///
/// # Safety
///
/// `buf` must be valid for `cap` bytes of writes, or NULL with `cap` 0; `needed` must be
/// valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_version(
    buf: *mut std::ffi::c_char,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run(|| {
        // SAFETY: the caller keeps this function's contract, which is `TextOut::new`'s.
        let out = unsafe { TextOut::new(buf, cap, needed) }?;
        out.put(env!("CARGO_PKG_VERSION"))
    })
}

/// Writes the message of the last failed call on this thread as NUL-terminated text;
/// empty when none has failed.
///
/// Sizes work as in `qcore_version`. A successful call does not clear the message, and
/// this function never changes it.
///
/// # Safety
///
/// `buf` must be valid for `cap` bytes of writes, or NULL with `cap` 0; `needed` must be
/// valid for one write.
#[no_mangle]
pub unsafe extern "C" fn qcore_last_error(
    buf: *mut std::ffi::c_char,
    cap: usize,
    needed: *mut usize,
) -> i32 {
    guard::run_unrecorded(|| {
        // SAFETY: the caller keeps this function's contract, which is `TextOut::new`'s.
        let out = unsafe { TextOut::new(buf, cap, needed) }?;
        out.put(&status::last_message())
    })
}
