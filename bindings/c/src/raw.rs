//! The caller's pointers. Every pointer is checked and wrapped here, once; the rest of
//! the crate works with the safe wrappers.
//!
//! Output memory is never turned into a Rust reference: it may be uninitialised.

use std::ffi::c_char;

use crate::status::{Failure, QCORE_BUFFER_TOO_SMALL, QCORE_INVALID_ARGUMENT, QCORE_NULL_POINTER};

fn check<T>(pointer: *const T, name: &str) -> Result<(), Failure> {
    if pointer.is_null() {
        return Err(Failure::new(QCORE_NULL_POINTER, format!("{name} is NULL")));
    }
    if !pointer.is_aligned() {
        return Err(Failure::new(
            QCORE_INVALID_ARGUMENT,
            format!("{name} is not aligned"),
        ));
    }
    Ok(())
}

fn too_small(needed: usize, cap: usize) -> Failure {
    Failure::new(
        QCORE_BUFFER_TOO_SMALL,
        format!("the output needs room for {needed} elements, the buffer has {cap}"),
    )
}

/// The object behind a handle.
///
/// # Safety
///
/// A `pointer` that is not NULL must come from [`into_handle`] and must not be freed or
/// used by another call for as long as the result lives.
pub(crate) unsafe fn handle<'a, T>(pointer: *mut T, name: &str) -> Result<&'a mut T, Failure> {
    check(pointer, name)?;
    // SAFETY: not NULL and aligned (checked); live and unshared by this function's
    // contract.
    Ok(unsafe { &mut *pointer })
}

/// Moves `value` to the heap and gives its ownership to the caller.
pub(crate) fn into_handle<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

/// Drops the object behind a handle; NULL is ignored.
///
/// # Safety
///
/// A `pointer` that is not NULL must come from [`into_handle`] and must not be used
/// again.
pub(crate) unsafe fn free_handle<T>(pointer: *mut T) {
    if !pointer.is_null() {
        // SAFETY: made by `Box::into_raw` and given up by this function's contract.
        drop(unsafe { Box::from_raw(pointer) });
    }
}

/// An input array of 1 to `max` elements.
///
/// # Safety
///
/// `pointer` must be valid for `len` reads and unchanged for as long as the result lives.
pub(crate) unsafe fn input<'a, T>(
    pointer: *const T,
    len: usize,
    max: usize,
    name: &str,
) -> Result<&'a [T], Failure> {
    check(pointer, name)?;
    if len == 0 || len > max {
        return Err(Failure::new(
            QCORE_INVALID_ARGUMENT,
            format!("{name} takes 1 to {max} elements, got {len}"),
        ));
    }
    // SAFETY: not NULL and aligned (checked), valid for `len` reads by this function's
    // contract; `len <= max`, and callers pass a small constant, so the size fits `isize`.
    Ok(unsafe { std::slice::from_raw_parts(pointer, len) })
}

/// One output value.
pub(crate) struct Out<T> {
    pointer: *mut T,
}

impl<T: Copy> Out<T> {
    /// # Safety
    ///
    /// `pointer` must be valid for one write for as long as the result lives.
    pub(crate) unsafe fn new(pointer: *mut T, name: &str) -> Result<Self, Failure> {
        check(pointer, name)?;
        Ok(Out { pointer })
    }

    pub(crate) fn set(&self, value: T) {
        // SAFETY: not NULL and aligned (checked in `new`), valid by `new`'s contract.
        unsafe { self.pointer.write(value) }
    }
}

/// An output array with a capacity, and where to write the size it needs.
pub(crate) struct ArrayOut<T> {
    pointer: *mut T,
    cap: usize,
    needed: Out<usize>,
}

impl<T: Copy> ArrayOut<T> {
    /// # Safety
    ///
    /// `pointer` must be valid for `cap` writes, or NULL with `cap` 0, and `needed` for
    /// one write, for as long as the result lives.
    pub(crate) unsafe fn new(
        pointer: *mut T,
        cap: usize,
        needed: *mut usize,
        name: &str,
    ) -> Result<Self, Failure> {
        // SAFETY: `needed` is valid for one write by this function's contract.
        let needed = unsafe { Out::new(needed, "needed") }?;
        if cap > 0 {
            check(pointer, name)?;
        }
        Ok(ArrayOut {
            pointer,
            cap,
            needed,
        })
    }

    /// Reports that the result has `needed` elements and refuses a buffer that is too
    /// small. Call it before the work that produces the result.
    pub(crate) fn reserve(&self, needed: usize) -> Result<(), Failure> {
        self.needed.set(needed);
        if self.cap < needed {
            return Err(too_small(needed, self.cap));
        }
        Ok(())
    }

    /// Writes `values` from the start of the array, never past its capacity.
    pub(crate) fn fill(&self, values: impl Iterator<Item = T>) {
        for (i, value) in values.take(self.cap).enumerate() {
            // SAFETY: `i < cap`, so `new` checked the pointer, and it is valid for `cap`
            // writes by `new`'s contract.
            unsafe { self.pointer.add(i).write(value) }
        }
    }
}

/// An output buffer for NUL-terminated text.
pub(crate) struct TextOut {
    bytes: ArrayOut<u8>,
}

impl TextOut {
    /// # Safety
    ///
    /// As for [`ArrayOut::new`].
    pub(crate) unsafe fn new(
        buf: *mut c_char,
        cap: usize,
        needed: *mut usize,
    ) -> Result<Self, Failure> {
        // SAFETY: the same contract; `c_char` and `u8` have the same size and alignment.
        let bytes = unsafe { ArrayOut::new(buf.cast::<u8>(), cap, needed, "buf") }?;
        Ok(TextOut { bytes })
    }

    /// Reports the length of `text` without the NUL, then writes both if they fit.
    pub(crate) fn put(&self, text: &str) -> Result<(), Failure> {
        self.bytes.needed.set(text.len());
        if self.bytes.cap <= text.len() {
            return Err(too_small(text.len() + 1, self.bytes.cap));
        }
        self.bytes.fill(text.bytes().chain([0]));
        Ok(())
    }
}
