//! WebAssembly module for Q-Core (`docs/webassembly.md`): the interactive [`Session`] and
//! the quantum [`Director`] as JavaScript classes.
//!
//! Every argument arrives as a [`JsValue`] and is checked in `input`. With typed
//! parameters JavaScript would convert silently: `-1` would become qubit 4294967295,
//! `null` a magnitude of 0 and `2n ** 64n` the seed 0.

#![forbid(unsafe_code)]

mod director;
mod error;
mod input;
mod session;

pub use director::Director;
pub use session::Session;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &str = r#"
export type Gate = "H" | "X" | "Y" | "Z" | "S" | "SDG" | "T" | "TDG" | "CX" | "CZ" | "SWAP";
export type Rotation = "RX" | "RY" | "RZ" | "P";
export interface Wave { x: number; y: number; }
export type EventKind = "NoiseHeard" | "PlayerNear" | "Damaged" | "AllyDown" | "PlayerGone";
export type Intent = "Patrol" | "Chase" | "Flee" | "Ambush";
export interface Factor { name: string; prior: number; }
export interface Link { from: number; to: number; strength: number; }
export interface ReplayReport { lines: number; decisions: number; }
/** What a refused call throws. `line` (from 1) is set when a replay log has a bad line. */
export interface QcoreError extends Error {
    code: "QCORE_INVALID_ARGUMENT" | "QCORE_TOO_MANY_QUBITS" | "QCORE_ENGINE_ERROR"
        | "QCORE_REPLAY_FORMAT" | "QCORE_REPLAY_VERSION" | "QCORE_REPLAY_MISMATCH"
        | "QCORE_SAVE_FORMAT";
    line?: number;
}
"#;

/// The Q-Core version, such as `0.22.0`.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}
