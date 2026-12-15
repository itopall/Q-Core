//! Pure, keyed stream-seed derivation built on [`qcore_sim::SeededRng`].

use qcore_sim::SeededRng;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const MIX_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Derives an independent stream seed from `run_seed` and `key`.
///
/// This is a pure function of its two inputs: it keeps no global state and does
/// not depend on call order or on how many other streams exist.
///
/// Exact derivation (changing any step changes every replay):
/// 1. Hash `key.as_bytes()` with 64-bit FNV-1a using offset basis
///    `0xcbf29ce484222325` and prime `0x100000001b3` (for each byte, XOR the
///    zero-extended byte into the hash, then multiply wrapping by the prime).
/// 2. Mix `run_seed` with the hash:
///    `mixed = (run_seed ^ hash.rotate_left(32)).wrapping_add(hash.wrapping_mul(0x9e3779b97f4a7c15))`.
/// 3. Seed [`SeededRng::new(mixed)`](SeededRng::new) and return its first
///    [`SeededRng::next_u64`] value.
pub fn stream_seed(run_seed: u64, key: &str) -> u64 {
    let hash = fnv1a_64(key.as_bytes());
    let mixed = (run_seed ^ hash.rotate_left(32)).wrapping_add(hash.wrapping_mul(MIX_MULTIPLIER));
    SeededRng::new(mixed).next_u64()
}
