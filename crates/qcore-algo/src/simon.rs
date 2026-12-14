//! Simon's algorithm: find the hidden string `s` of a two-to-one function with
//! `f(x) = f(x ⊕ s)`.
//!
//! Layout: input qubits `0..n`, output qubits `n..2n`, and `n` classical bits for the
//! input register. The circuit carries no measurement. The input register ends uniform
//! on `{y : y·s = 0 mod 2}`; [`simon_recover`] turns `n − 1` independent samples into `s`.

use crate::error::check_mask;
use crate::{check_register, AlgoError};
use qcore_ir::Circuit;

/// Simon circuit for the hidden string `secret` (non-zero): inputs `0..n`, outputs
/// `n..2n`, `n` clbits for the input register.
///
/// The oracle is `f(x) = x ⊕ x_j·s` with `j` the lowest set bit of `s`, built without an
/// ancilla: copy `x` into the outputs, then `Cx(j, n+i)` for every set bit `i` of `s`.
pub fn simon(n: usize, secret: u64) -> Result<Circuit, AlgoError> {
    check_register(n)?;
    check_mask(secret, n)?;
    if secret == 0 {
        return Err(AlgoError::ZeroSecret);
    }
    let j = secret.trailing_zeros() as usize;
    let mut c = Circuit::new(2 * n, n);
    for q in 0..n {
        c.h(q)?;
    }
    for q in 0..n {
        c.cx(q, n + q)?;
    }
    for i in (0..n).filter(|i| secret >> i & 1 == 1) {
        c.cx(j, n + i)?;
    }
    for q in 0..n {
        c.h(q)?;
    }
    Ok(c)
}

/// The lowest set bit of a non-zero `v`, as a mask.
fn lowest_bit(v: u64) -> u64 {
    1 << v.trailing_zeros()
}

/// The non-zero string orthogonal (mod 2) to every sample, if the samples determine it.
///
/// Gaussian elimination over GF(2): returns `None` when the samples span fewer than
/// `n − 1` dimensions (several strings fit) or all `n` (only `0` fits).
pub fn simon_recover(n: usize, samples: &[u64]) -> Result<Option<u64>, AlgoError> {
    check_register(n)?;
    for &s in samples {
        check_mask(s, n)?;
    }
    // Reduced row echelon form; each row's pivot is its lowest set bit, and no other row
    // has that bit set.
    let mut rows: Vec<u64> = Vec::new();
    for &sample in samples {
        let mut v = sample;
        for &r in &rows {
            if v & lowest_bit(r) != 0 {
                v ^= r;
            }
        }
        if v == 0 {
            continue;
        }
        let pivot = lowest_bit(v);
        for r in rows.iter_mut().filter(|r| **r & pivot != 0) {
            *r ^= v;
        }
        rows.push(v);
    }
    if rows.len() + 1 != n {
        return Ok(None);
    }
    let pivots = rows.iter().fold(0u64, |m, r| m | lowest_bit(*r));
    let free = (!pivots).trailing_zeros() as usize;
    let mut s = 1u64 << free;
    for &r in &rows {
        if r >> free & 1 == 1 {
            s |= lowest_bit(r);
        }
    }
    Ok(Some(s))
}
