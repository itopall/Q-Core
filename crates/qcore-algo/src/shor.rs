//! Order finding and Shor's algorithm (`docs/algorithms.md`, D3).
//!
//! [`order_finding`] is phase estimation of the modular multiplication `|y⟩ → |a·y mod n⟩`
//! on a target register that starts in `|1⟩`. [`modular_multiplier`] builds that
//! permutation from existing IR ops only (`h`, `Mcp(π)`, `x`), so
//! [`crate::append_controlled`] controls it exactly and every backend applies it
//! unchanged. The classical post-processing is [`order_from_bits`] and
//! [`factors_from_order`]; choosing `a` and retrying belong to the caller.
//!
//! [`iterative_order_finding`] reads the same bits through one control qubit that is
//! measured and reset, so the circuit needs `⌈log₂ n⌉ + 1` qubits instead of
//! `m + ⌈log₂ n⌉`.

use crate::phase::{
    iterative_phase_estimation_from, phase_estimation_powers_from, phase_from_bits,
};
use crate::{check_register, AlgoError};
use qcore_ir::Circuit;
use std::f64::consts::PI;

/// Largest multiple `j·q` of a convergent denominator `q` that [`order_from_bits`] tries
/// as the order.
pub const MAX_ORDER_MULTIPLE: u64 = 8;

/// Moduli must stay below `2^32` so every product fits in `u128` with room to spare.
const MAX_MODULUS: u64 = 1 << 32;

fn check_modulus(n: u64) -> Result<(), AlgoError> {
    if !(3..MAX_MODULUS).contains(&n) {
        return Err(AlgoError::InvalidModulus { n });
    }
    Ok(())
}

/// Checks `1 < a < n` and `gcd(a, n) = 1`.
fn check_base(a: u64, n: u64) -> Result<(), AlgoError> {
    if a <= 1 || a >= n {
        return Err(AlgoError::InvalidBase { a, n });
    }
    if gcd(a, n) != 1 {
        return Err(AlgoError::NotCoprime { a, n });
    }
    Ok(())
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn pow_mod(base: u64, mut exp: u64, n: u64) -> u64 {
    let n = n as u128;
    let mut result = 1u128 % n;
    let mut b = base as u128 % n;
    while exp > 0 {
        if exp & 1 == 1 {
            result = result * b % n;
        }
        b = b * b % n;
        exp >>= 1;
    }
    result as u64
}

/// `⌈log₂ n⌉` for `n ≥ 1` (0 for `n ≤ 1`).
fn ceil_log2(n: u64) -> usize {
    if n <= 1 {
        0
    } else {
        (64 - (n - 1).leading_zeros()) as usize
    }
}

/// `2⌈log₂ n⌉`, the evaluation size that guarantees the continued-fraction step.
///
/// With `m = 2⌈log₂ n⌉` the circuit has 12 qubits for `n = 15`, 15 for `n = 21` and 18
/// for `n = 35`.
pub fn default_evaluation_qubits(n: u64) -> usize {
    2 * ceil_log2(n)
}

/// Circuit for the permutation `|y⟩ → |c·y mod n⟩` (identity for `y ≥ n`) on
/// `⌈log₂ n⌉` qubits.
///
/// Each cycle of `y → c·y mod n` is a product of adjacent transpositions, and a
/// transposition `(u v)` at Hamming distance `d` is a Gray-code path of `2d − 1`
/// multi-controlled X gates (X-conjugated on the zero controls), each written as `h`,
/// `Mcp(π)`, `h`.
///
/// Fails with [`AlgoError::InvalidModulus`] unless `3 ≤ n < 2^32`,
/// [`AlgoError::InvalidBase`] unless `1 ≤ c < n`, and [`AlgoError::NotCoprime`] when
/// `gcd(c, n) ≠ 1`.
pub fn modular_multiplier(c: u64, n: u64) -> Result<Circuit, AlgoError> {
    check_modulus(n)?;
    if c == 0 || c >= n {
        return Err(AlgoError::InvalidBase { a: c, n });
    }
    if gcd(c, n) != 1 {
        return Err(AlgoError::NotCoprime { a: c, n });
    }
    let t = ceil_log2(n);
    let mut circuit = Circuit::new(t, 0);
    let mut seen = vec![false; n as usize];
    for start in 0..n {
        if seen[start as usize] {
            continue;
        }
        let mut cycle = vec![start];
        seen[start as usize] = true;
        let mut y = (start as u128 * c as u128 % n as u128) as u64;
        while y != start {
            seen[y as usize] = true;
            cycle.push(y);
            y = (y as u128 * c as u128 % n as u128) as u64;
        }
        // Applying (c_{k-2} c_{k-1}), …, (c_0 c_1) in this order sends c_i to c_{i+1}.
        for i in (0..cycle.len().saturating_sub(1)).rev() {
            append_transposition(&mut circuit, t, cycle[i], cycle[i + 1])?;
        }
    }
    Ok(circuit)
}

/// Appends the transposition of the basis states `u ≠ v`: the Gray path
/// `s_1 … s_{d−1} s_d s_{d−1} … s_1`, where `s_i` swaps `w_{i−1}` and `w_i` and `w` flips
/// the differing bits one at a time.
fn append_transposition(c: &mut Circuit, t: usize, u: u64, v: u64) -> Result<(), AlgoError> {
    let bits: Vec<usize> = (0..t).filter(|&b| (u ^ v) >> b & 1 == 1).collect();
    let mut path = vec![u];
    for &b in &bits {
        let last = *path.last().expect("path starts with u");
        path.push(last ^ (1 << b));
    }
    let d = bits.len();
    let order = (0..d).chain((0..d.saturating_sub(1)).rev());
    for i in order {
        append_flip(c, t, bits[i], path[i])?;
    }
    Ok(())
}

/// Swaps `w` and `w ^ (1 << bit)`: X on `bit`, controlled on the other bits of `w`.
fn append_flip(c: &mut Circuit, t: usize, bit: usize, w: u64) -> Result<(), AlgoError> {
    let zeros: Vec<usize> = (0..t).filter(|&q| q != bit && w >> q & 1 == 0).collect();
    let mut qubits: Vec<usize> = (0..t).filter(|&q| q != bit).collect();
    qubits.push(bit);
    for &q in &zeros {
        c.x(q)?;
    }
    c.h(bit)?;
    c.mcp(PI, &qubits)?;
    c.h(bit)?;
    for &q in &zeros {
        c.x(q)?;
    }
    Ok(())
}

/// Order finding for `a` modulo `n` with `m` evaluation qubits: qubits `0..m` evaluate,
/// qubits `m..m + ⌈log₂ n⌉` hold the target register, which starts in `|1⟩`; `m`
/// classical bits are for the evaluation register (no measurement is included).
///
/// `powers[j]` is [`modular_multiplier`]`(a^(2^j) mod n, n)`, with the power computed
/// classically, so the circuit has `m` controlled blocks.
///
/// Fails with [`AlgoError::InvalidModulus`] unless `3 ≤ n < 2^32`,
/// [`AlgoError::InvalidBase`] unless `1 < a < n`, [`AlgoError::NotCoprime`] when
/// `gcd(a, n) ≠ 1`, and [`AlgoError::InvalidRegisterSize`] when `m` is 0 or above 63.
pub fn order_finding(a: u64, n: u64, m: usize) -> Result<Circuit, AlgoError> {
    let (prep, powers) = order_finding_parts(a, n, m)?;
    phase_estimation_powers_from(m, &prep, &powers)
}

/// Order finding for `a` modulo `n` with one control qubit, read `m` times: qubit 0 is
/// the control, qubits `1..1 + ⌈log₂ n⌉` hold the target register, which starts in `|1⟩`,
/// and the circuit has `m` classical bits.
///
/// This is [`iterative_phase_estimation_from`] with the controlled powers of
/// [`order_finding`]: each round prepares the control, applies one controlled power,
/// corrects the phase with the bits already measured, then measures the control and
/// resets it. Clbit `j` holds what evaluation qubit `j` of [`order_finding`] would hold,
/// with the same probabilities, so [`order_from_bits`] decodes both. The measurements are
/// part of the circuit; a backend runs it shot by shot.
///
/// With `m =` [`default_evaluation_qubits`]`(n)` the circuit has 5 qubits for `n = 15`,
/// 7 for `n = 35` and 9 for `n = 143`, where [`order_finding`] needs 12, 18 and 24.
///
/// Fails like [`order_finding`].
pub fn iterative_order_finding(a: u64, n: u64, m: usize) -> Result<Circuit, AlgoError> {
    let (prep, powers) = order_finding_parts(a, n, m)?;
    iterative_phase_estimation_from(m, &prep, &powers)
}

/// The preparation of `|1⟩` on the target register and the `m` multipliers by
/// `a^(2^j) mod n`, after checking the arguments.
fn order_finding_parts(a: u64, n: u64, m: usize) -> Result<(Circuit, Vec<Circuit>), AlgoError> {
    check_modulus(n)?;
    check_base(a, n)?;
    check_register(m)?;
    let t = ceil_log2(n);
    let mut prep = Circuit::new(t, 0);
    prep.x(0)?;
    let mut powers = Vec::with_capacity(m);
    let mut power = a;
    for _ in 0..m {
        powers.push(modular_multiplier(power, n)?);
        power = (power as u128 * power as u128 % n as u128) as u64;
    }
    Ok((prep, powers))
}

/// The order `r` (`a^r ≡ 1 mod n`) suggested by one measurement, if any.
///
/// `bits` is the evaluation register as [`phase_from_bits`] reads it, or the classical
/// register of [`iterative_order_finding`]. The convergents
/// `p/q` (`p ≥ 1`, `q < n`) of the phase `k / 2^m` give candidates `q` and its multiples
/// `j·q` for `j ≤` [`MAX_ORDER_MULTIPLE`]; the answer is the smallest candidate below `n`
/// with `a^candidate ≡ 1 mod n`.
///
/// Fails like [`order_finding`] for `a` and `n`, with [`AlgoError::InvalidRegisterSize`]
/// when `m` is 0 or above 63, and with [`AlgoError::MaskOutOfRange`] when `bits` does not
/// fit in `m` bits.
pub fn order_from_bits(bits: u64, m: usize, a: u64, n: u64) -> Result<Option<u64>, AlgoError> {
    check_modulus(n)?;
    check_base(a, n)?;
    phase_from_bits(bits, m)?;
    let k = bits.reverse_bits() >> (64 - m);
    let mut best: Option<u64> = None;
    for q in convergent_denominators(k as u128, 1u128 << m, n as u128) {
        for j in 1..=MAX_ORDER_MULTIPLE {
            let r = q * j;
            if r >= n {
                break;
            }
            if pow_mod(a, r, n) == 1 && best.is_none_or(|b| r < b) {
                best = Some(r);
            }
        }
    }
    Ok(best)
}

/// Denominators `q < limit` of the continued-fraction convergents `p/q` of `num/den`
/// with `p ≥ 1`.
fn convergent_denominators(mut num: u128, mut den: u128, limit: u128) -> Vec<u64> {
    let (mut h_prev, mut h) = (0u128, 1u128);
    let (mut q_prev, mut q) = (1u128, 0u128);
    let mut out = Vec::new();
    while den != 0 {
        let a = num / den;
        (num, den) = (den, num % den);
        (h_prev, h) = (h, a * h + h_prev);
        (q_prev, q) = (q, a * q + q_prev);
        if q >= limit {
            break;
        }
        if h >= 1 && q >= 1 {
            out.push(q as u64);
        }
    }
    out
}

/// Non-trivial factors from an order, if the standard conditions hold: `r` even,
/// `a^r ≡ 1` and `a^{r/2} ≢ −1 mod n`, and both `gcd(a^{r/2} ± 1, n)` non-trivial. The two
/// are returned in ascending order; for a product of two primes they are the factors.
///
/// Fails like [`order_finding`] for `a` and `n`.
pub fn factors_from_order(a: u64, r: u64, n: u64) -> Result<Option<(u64, u64)>, AlgoError> {
    check_modulus(n)?;
    check_base(a, n)?;
    if r == 0 || !r.is_multiple_of(2) || pow_mod(a, r, n) != 1 {
        return Ok(None);
    }
    let x = pow_mod(a, r / 2, n);
    if x == n - 1 {
        return Ok(None);
    }
    let g1 = gcd(x + n - 1, n);
    let g2 = gcd(x + 1, n);
    if g1 == 1 || g1 == n || g2 == 1 || g2 == n {
        return Ok(None);
    }
    Ok(Some((g1.min(g2), g1.max(g2))))
}
