//! Godot 4 GDExtension exposing Q-Core's interactive `Session` and circuit
//! puzzle to GDScript.
//!
//! All simulation and puzzle logic lives in [`core`] (plain Rust, no Godot
//! types); this module only converts between Godot types and [`core`].

pub mod core;

use godot::prelude::*;

use crate::core::{seed_from_i64, PuzzleCore, SessionCore};

struct QCoreExtension;

#[gdextension]
unsafe impl ExtensionLibrary for QCoreExtension {}

/// Converts a non-negative Godot `int` (`i64`) into `usize`, returning an
/// informative error string on negative values or overflow.
fn non_negative_usize(name: &str, value: i64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{name} must be non-negative, got {value}"))
}

/// Converts a `PackedInt64Array` of qubit indices into `Vec<usize>`.
fn qubits_from_packed(qubits: &PackedInt64Array) -> Result<Vec<usize>, String> {
    qubits
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, &q)| non_negative_usize(&format!("qubits[{i}]"), q))
        .collect()
}

/// Builds an empty `VarDictionary` indicating a command succeeded with no error.
fn ok_dict() -> VarDictionary {
    VarDictionary::new()
}

/// Logs `message` to Godot's error console and returns `{"error": message}`.
fn error_dict(context: &str, message: &str) -> VarDictionary {
    godot_error!("{context}: {message}");
    let mut dict = VarDictionary::new();
    dict.set("error", message);
    dict
}

/// Thin GDScript wrapper over a Q-Core [`qcore_rt::Session`].
///
/// Construct with [`QCoreSession::create`]; on failure `create` logs an error
/// and returns `null`. Seeds are accepted as signed 64-bit integers and
/// converted to `u64` by bit pattern.
#[derive(GodotClass)]
#[class(no_init, base=RefCounted)]
pub struct QCoreSession {
    base: Base<RefCounted>,
    core: SessionCore,
}

#[godot_api]
impl QCoreSession {
    /// Creates a session on `num_qubits` qubits in `|0...0⟩` with RNG `seed`
    /// (converted to `u64` by bit pattern).
    ///
    /// Returns `null` and prints an error via `godot_error!` on failure.
    #[func]
    pub fn create(num_qubits: i64, #[opt(default = 0)] seed: i64) -> Option<Gd<Self>> {
        let num_qubits = match non_negative_usize("num_qubits", num_qubits) {
            Ok(n) => n,
            Err(err) => {
                godot_error!("QCoreSession.create: {err}");
                return None;
            }
        };
        let core = match SessionCore::new(num_qubits, seed_from_i64(seed)) {
            Ok(core) => core,
            Err(err) => {
                godot_error!("QCoreSession.create: {err}");
                return None;
            }
        };
        Some(Gd::from_init_fn(|base| Self { base, core }))
    }

    /// Number of qubits in this session.
    #[func]
    pub fn num_qubits(&self) -> i64 {
        i64::try_from(self.core.num_qubits()).expect("session qubit count fits in i64")
    }

    /// Applies a gate (`H`, `X`, `Z`, `S`, `T`, `CX`, `CZ`) to `qubits`.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn apply_gate(&mut self, name: GString, qubits: PackedInt64Array) -> VarDictionary {
        let qubits = match qubits_from_packed(&qubits) {
            Ok(qs) => qs,
            Err(err) => return error_dict("QCoreSession.apply_gate", &err),
        };
        let name_str = name.to_string();
        match self.core.apply_gate(&name_str, &qubits) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.apply_gate", &err),
        }
    }

    /// Measures `qubit` in the computational basis, collapsing the state.
    ///
    /// Returns `false` and logs an error on an invalid qubit index.
    #[func]
    pub fn measure(&mut self, qubit: i64) -> bool {
        let qubit = match non_negative_usize("qubit", qubit) {
            Ok(q) => q,
            Err(err) => {
                godot_error!("QCoreSession.measure: {err}");
                return false;
            }
        };
        match self.core.measure(qubit) {
            Ok(outcome) => outcome,
            Err(err) => {
                godot_error!("QCoreSession.measure: {err}");
                false
            }
        }
    }

    /// Resets `qubit` to `|0⟩`.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn reset(&mut self, qubit: i64) -> VarDictionary {
        let qubit = match non_negative_usize("qubit", qubit) {
            Ok(q) => q,
            Err(err) => return error_dict("QCoreSession.reset", &err),
        };
        match self.core.reset(qubit) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.reset", &err),
        }
    }

    /// Exact probability of each basis state (qubit `q` is bit `q` of the
    /// index), without collapsing the state.
    ///
    /// Returns an empty `PackedFloat64Array` and logs an error on failure.
    #[func]
    pub fn probabilities(&mut self) -> PackedFloat64Array {
        match self.core.probabilities() {
            Ok(probs) => PackedFloat64Array::from(probs.as_slice()),
            Err(err) => {
                godot_error!("QCoreSession.probabilities: {err}");
                PackedFloat64Array::new()
            }
        }
    }

    /// Exact probability that measuring `qubit` yields `1`, without collapsing
    /// the state.
    ///
    /// Returns `-1.0` and logs an error on failure.
    #[func]
    pub fn probability(&mut self, qubit: i64) -> f64 {
        let qubit = match non_negative_usize("qubit", qubit) {
            Ok(q) => q,
            Err(err) => {
                godot_error!("QCoreSession.probability: {err}");
                return -1.0;
            }
        };
        match self.core.probability(qubit) {
            Ok(p) => p,
            Err(err) => {
                godot_error!("QCoreSession.probability: {err}");
                -1.0
            }
        }
    }

    /// Current state amplitudes as interleaved `(re, im)` pairs, indexed with
    /// qubit `q` as bit `q`, without collapsing the state.
    ///
    /// Returns an empty `PackedFloat64Array` and logs an error on failure.
    #[func]
    pub fn amplitudes(&mut self) -> PackedFloat64Array {
        match self.core.amplitudes() {
            Ok(amps) => PackedFloat64Array::from(amps.as_slice()),
            Err(err) => {
                godot_error!("QCoreSession.amplitudes: {err}");
                PackedFloat64Array::new()
            }
        }
    }
}

/// Thin GDScript wrapper over `qcore_game`'s circuit puzzle levels and board.
///
/// Can be constructed with `QCorePuzzle.create()` or `QCorePuzzle.new()`, and
/// starts on level `0` (*Flip*).
#[derive(GodotClass)]
#[class(base=RefCounted)]
pub struct QCorePuzzle {
    base: Base<RefCounted>,
    core: PuzzleCore,
}

#[godot_api]
impl IRefCounted for QCorePuzzle {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            core: PuzzleCore::new(),
        }
    }
}

#[godot_api]
impl QCorePuzzle {
    /// Creates a new puzzle instance initialized on level `0`.
    #[func]
    pub fn create() -> Option<Gd<Self>> {
        Some(Self::new_gd())
    }

    /// Number of built-in levels.
    #[func]
    pub fn level_count(&self) -> i64 {
        i64::try_from(self.core.level_count()).expect("level count fits in i64")
    }

    /// Loads level `index` with a fresh empty board.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn load_level(&mut self, index: i64) -> VarDictionary {
        let index = match non_negative_usize("level index", index) {
            Ok(i) => i,
            Err(err) => return error_dict("QCorePuzzle.load_level", &err),
        };
        match self.core.load_level(index) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCorePuzzle.load_level", &err),
        }
    }

    /// Returns metadata for the currently loaded level as a `Dictionary` with
    /// keys `index`, `id`, `name`, `qubits`, `columns`, `allowed_gates`,
    /// `target`, `budget`, and `tolerance`.
    #[func]
    pub fn level_info(&self) -> VarDictionary {
        let info = self.core.level_info();
        let allowed_gates: PackedStringArray = info
            .allowed_gates
            .iter()
            .map(|s| GString::from(s.as_str()))
            .collect();
        let target = PackedFloat64Array::from(info.target.as_slice());

        let mut dict = VarDictionary::new();
        dict.set(
            "index",
            i64::try_from(info.index).expect("level index fits in i64"),
        );
        dict.set("id", info.id.as_str());
        dict.set("name", info.name.as_str());
        dict.set(
            "qubits",
            i64::try_from(info.num_qubits).expect("qubit count fits in i64"),
        );
        dict.set(
            "columns",
            i64::try_from(info.num_columns).expect("column count fits in i64"),
        );
        dict.set("allowed_gates", &allowed_gates);
        dict.set("target", &target);
        dict.set(
            "budget",
            i64::try_from(info.gate_budget).expect("gate budget fits in i64"),
        );
        dict.set("tolerance", info.tolerance);
        dict
    }

    /// Places `gate_name` at `(column, qubit)`.
    ///
    /// Pass `partner_qubit = -1` (or omit it) for single-qubit gates, and a
    /// non-negative target qubit index for two-qubit gates (`CX`, `CZ`).
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn place(
        &mut self,
        column: i64,
        qubit: i64,
        gate_name: GString,
        #[opt(default = -1)] partner_qubit: i64,
    ) -> VarDictionary {
        let column = match non_negative_usize("column", column) {
            Ok(c) => c,
            Err(err) => return error_dict("QCorePuzzle.place", &err),
        };
        let qubit = match non_negative_usize("qubit", qubit) {
            Ok(q) => q,
            Err(err) => return error_dict("QCorePuzzle.place", &err),
        };
        let partner = if partner_qubit == -1 {
            None
        } else {
            match non_negative_usize("partner_qubit", partner_qubit) {
                Ok(p) => Some(p),
                Err(_) => {
                    return error_dict(
                        "QCorePuzzle.place",
                        &format!(
                            "partner_qubit must be -1 (none) or non-negative, got {partner_qubit}"
                        ),
                    );
                }
            }
        };
        let gate_str = gate_name.to_string();
        match self.core.place(column, qubit, &gate_str, partner) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCorePuzzle.place", &err),
        }
    }

    /// Clears the slot at `(column, qubit)` (and its partner slot for a
    /// two-qubit gate).
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn clear(&mut self, column: i64, qubit: i64) -> VarDictionary {
        let column = match non_negative_usize("column", column) {
            Ok(c) => c,
            Err(err) => return error_dict("QCorePuzzle.clear", &err),
        };
        let qubit = match non_negative_usize("qubit", qubit) {
            Ok(q) => q,
            Err(err) => return error_dict("QCorePuzzle.clear", &err),
        };
        match self.core.clear(column, qubit) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCorePuzzle.clear", &err),
        }
    }

    /// Evaluates the current board against the loaded level using exact
    /// state-vector probabilities.
    ///
    /// Returns `{"probabilities": PackedFloat64Array, "distance": float, "solved": bool}`
    /// on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn evaluate(&self) -> VarDictionary {
        match self.core.evaluate() {
            Ok(eval) => {
                let mut dict = VarDictionary::new();
                let probabilities = PackedFloat64Array::from(eval.probabilities.as_slice());
                dict.set("probabilities", &probabilities);
                dict.set("distance", eval.max_diff);
                dict.set("solved", eval.solved);
                dict
            }
            Err(err) => error_dict("QCorePuzzle.evaluate", &err),
        }
    }

    /// Runs the placed circuit on a fresh session seeded with `seed` (converted
    /// to `u64` by bit pattern) and returns the measured basis-state outcome
    /// index (qubit `q` is bit `q`).
    ///
    /// Returns `-1` and logs an error on failure.
    #[func]
    pub fn measure(&self, #[opt(default = 0)] seed: i64) -> i64 {
        match self.core.measure(seed_from_i64(seed)) {
            Ok(outcome) => i64::try_from(outcome).expect("puzzle outcome index fits in i64"),
            Err(err) => {
                godot_error!("QCorePuzzle.measure: {err}");
                -1
            }
        }
    }
}
