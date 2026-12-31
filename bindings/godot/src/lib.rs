//! Godot 4 GDExtension exposing Q-Core's interactive `Session`, circuit
//! puzzle and stateful `Director` to GDScript.
//!
//! All simulation, puzzle and director logic lives in [`core`] (plain Rust, no
//! Godot types); this module only converts between Godot types and [`core`].

pub mod core;

use godot::prelude::*;

use crate::core::{seed_from_i64, seed_to_i64, DirectorCore, PuzzleCore, SessionCore};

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

/// Converts a `PackedStringArray` into `Vec<String>`.
fn strings_from_packed(values: &PackedStringArray) -> Vec<String> {
    values.as_slice().iter().map(ToString::to_string).collect()
}

/// Extracts a string from a `Variant` (accepting `String` or `StringName`).
fn variant_to_string(label: &str, value: &Variant) -> Result<String, String> {
    match value.get_type() {
        VariantType::STRING | VariantType::STRING_NAME => value
            .try_to::<GString>()
            .map(|s| s.to_string())
            .map_err(|_| format!("{label} must be a String")),
        other => Err(format!("{label} must be a String, got {other:?}")),
    }
}

/// Extracts an `f64` from a `Variant` (accepting Godot `float` or `int`).
fn variant_to_f64(label: &str, value: &Variant) -> Result<f64, String> {
    match value.get_type() {
        VariantType::FLOAT => value
            .try_to::<f64>()
            .map_err(|_| format!("{label} must be a float")),
        VariantType::INT => value
            .try_to::<i64>()
            .map(|n| n as f64)
            .map_err(|_| format!("{label} must be a float")),
        other => Err(format!("{label} must be a float, got {other:?}")),
    }
}

/// Extracts a non-negative `usize` from an integer `Variant`.
fn variant_to_usize(label: &str, value: &Variant) -> Result<usize, String> {
    match value.get_type() {
        VariantType::INT => {
            let n = value
                .try_to::<i64>()
                .map_err(|_| format!("{label} must be an int"))?;
            non_negative_usize(label, n)
        }
        other => Err(format!("{label} must be an int, got {other:?}")),
    }
}

/// Parses a GDScript `Array` of `{"name": String, "prior": float}` dictionaries
/// into `(String, f64)` pairs.
fn factors_from_array(factors: &VarArray) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::with_capacity(factors.len());
    for (i, item) in factors.iter_shared().enumerate() {
        let dict = item
            .try_to::<VarDictionary>()
            .map_err(|_| format!("factors[{i}] must be a Dictionary"))?;
        let name_val = dict
            .get("name")
            .ok_or_else(|| format!("factors[{i}] is missing required key \"name\""))?;
        let prior_val = dict
            .get("prior")
            .ok_or_else(|| format!("factors[{i}] is missing required key \"prior\""))?;
        let name = variant_to_string(&format!("factors[{i}].name"), &name_val)?;
        let prior = variant_to_f64(&format!("factors[{i}].prior"), &prior_val)?;
        out.push((name, prior));
    }
    Ok(out)
}

/// Parses a GDScript `Array` of `{"from": int, "to": int, "strength": float}`
/// dictionaries into `(usize, usize, f64)` triples.
fn links_from_array(links: &VarArray) -> Result<Vec<(usize, usize, f64)>, String> {
    let mut out = Vec::with_capacity(links.len());
    for (i, item) in links.iter_shared().enumerate() {
        let dict = item
            .try_to::<VarDictionary>()
            .map_err(|_| format!("links[{i}] must be a Dictionary"))?;
        let from_val = dict
            .get("from")
            .ok_or_else(|| format!("links[{i}] is missing required key \"from\""))?;
        let to_val = dict
            .get("to")
            .ok_or_else(|| format!("links[{i}] is missing required key \"to\""))?;
        let strength_val = dict
            .get("strength")
            .ok_or_else(|| format!("links[{i}] is missing required key \"strength\""))?;
        let from = variant_to_usize(&format!("links[{i}].from"), &from_val)?;
        let to = variant_to_usize(&format!("links[{i}].to"), &to_val)?;
        let strength = variant_to_f64(&format!("links[{i}].strength"), &strength_val)?;
        out.push((from, to, strength));
    }
    Ok(out)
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

    /// Creates a session whose qubits can `fade`, on at most 10 qubits in `|0...0⟩`,
    /// with RNG `seed`. It keeps a density matrix, so `amplitudes` is refused.
    ///
    /// Returns `null` and logs an error on failure.
    #[func]
    pub fn create_mixed(num_qubits: i64, #[opt(default = 0)] seed: i64) -> Option<Gd<Self>> {
        let result = non_negative_usize("num_qubits", num_qubits)
            .and_then(|n| SessionCore::new_mixed(n, seed_from_i64(seed)));
        match result {
            Ok(core) => Some(Gd::from_init_fn(|base| Self { base, core })),
            Err(err) => {
                godot_error!("QCoreSession.create_mixed: {err}");
                None
            }
        }
    }

    /// The session as bytes, for `QCoreSession.restore`: its state and its generator,
    /// so repeating an action after a restore gives the same outcome.
    ///
    /// Returns an empty `PackedByteArray` and logs an error on failure.
    #[func]
    pub fn save(&mut self) -> PackedByteArray {
        match self.core.save() {
            Ok(bytes) => PackedByteArray::from(bytes.as_slice()),
            Err(err) => {
                godot_error!("QCoreSession.save: {err}");
                PackedByteArray::new()
            }
        }
    }

    /// A session continued from the bytes of `save`.
    ///
    /// Returns `null` and logs an error if the bytes are damaged or are no save.
    #[func]
    pub fn restore(bytes: PackedByteArray) -> Option<Gd<Self>> {
        match SessionCore::restore(bytes.as_slice()) {
            Ok(core) => Some(Gd::from_init_fn(|base| Self { base, core })),
            Err(err) => {
                godot_error!("QCoreSession.restore: {err}");
                None
            }
        }
    }

    /// Number of qubits in this session.
    #[func]
    pub fn num_qubits(&self) -> i64 {
        i64::try_from(self.core.num_qubits()).expect("session qubit count fits in i64")
    }

    /// Whether the session was made with `create_mixed`. Such a session can `fade`, and has
    /// no `amplitudes` or `entanglement_with_rest`.
    #[func]
    pub fn is_mixed(&self) -> bool {
        self.core.is_mixed()
    }

    /// A copy of the session to look ahead with: acting on it changes nothing here.
    ///
    /// The copy draws from a generator of its own, started at `seed`, so measuring it
    /// does not give away what this session will measure.
    #[func]
    pub fn fork(&self, seed: i64) -> Gd<Self> {
        let core = self.core.fork(seed_from_i64(seed));
        Gd::from_init_fn(|base| Self { base, core })
    }

    /// Applies a gate (`H`, `X`, `Y`, `Z`, `S`, `SDG`, `T`, `TDG`, `CX`, `CZ`,
    /// `SWAP`) to `qubits`.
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

    /// Applies `RX`, `RY`, `RZ` or `P` to `qubit`, with `angle` in radians.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn rotate(&mut self, name: GString, qubit: i64, angle: f64) -> VarDictionary {
        let result = non_negative_usize("qubit", qubit)
            .and_then(|q| self.core.rotate(&name.to_string(), q, angle));
        match result {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.rotate", &err),
        }
    }

    /// Turns `qubit` by `angle` radians with `RX`, `RY`, `RZ` or `P` only where every qubit
    /// in `controls` is 1; elsewhere nothing changes. One control gives a controlled
    /// rotation (`CRY` and so on); `P` by `PI` on two controls is `CCZ`.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure; a refused call leaves the
    /// session as it was.
    #[func]
    pub fn rotate_if(
        &mut self,
        name: GString,
        controls: PackedInt64Array,
        qubit: i64,
        angle: f64,
    ) -> VarDictionary {
        let result = qubits_from_packed(&controls).and_then(|cs| {
            non_negative_usize("qubit", qubit)
                .and_then(|q| self.core.rotate_if(&name.to_string(), &cs, q, angle))
        });
        match result {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.rotate_if", &err),
        }
    }

    /// Gives `qubits`, which must be in `|0⟩`, the odds `weights[i] / sum(weights)`
    /// for outcome `i`, where bit `j` of `i` is `qubits[j]`. Weights left out are zero.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn prepare(
        &mut self,
        qubits: PackedInt64Array,
        weights: PackedFloat64Array,
    ) -> VarDictionary {
        let result =
            qubits_from_packed(&qubits).and_then(|qs| self.core.prepare(&qs, weights.as_slice()));
        match result {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.prepare", &err),
        }
    }

    /// Correlation of the outcomes of measuring `a` and `b`, without collapsing the
    /// state: `1` if they always agree, `-1` if they always differ, `0` if one tells
    /// nothing about the other or either is already certain. Entangled qubits can show
    /// `0` too, for example after `CZ` on two qubits that got `H`.
    ///
    /// Returns `NAN` and logs an error on failure.
    #[func]
    pub fn correlation(&mut self, a: i64, b: i64) -> f64 {
        let result = non_negative_usize("a", a)
            .and_then(|a| Ok((a, non_negative_usize("b", b)?)))
            .and_then(|(a, b)| self.core.correlation(a, b));
        match result {
            Ok(value) => value,
            Err(err) => {
                godot_error!("QCoreSession.correlation: {err}");
                f64::NAN
            }
        }
    }

    /// How entangled `a` and `b` are with each other, without collapsing the state: `0`
    /// not at all, `1` fully, as in a Bell pair, in any basis. Unlike `correlation`, two
    /// qubits that only agree by chance give `0`. Counts only what the two share with each
    /// other, so each pair of a three-qubit GHZ state gives `0`; on a mixed session it is
    /// what survives the noise.
    ///
    /// Returns `NAN` and logs an error on failure.
    #[func]
    pub fn entanglement(&mut self, a: i64, b: i64) -> f64 {
        let result = non_negative_usize("a", a)
            .and_then(|a| Ok((a, non_negative_usize("b", b)?)))
            .and_then(|(a, b)| self.core.entanglement(a, b));
        match result {
            Ok(value) => value,
            Err(err) => {
                godot_error!("QCoreSession.entanglement: {err}");
                f64::NAN
            }
        }
    }

    /// How entangled `qubit` is with all the other qubits together, without collapsing the
    /// state: `0` when it stands alone, `1` when its own odds are 50 % but the whole is
    /// certain. Needs a pure session.
    ///
    /// Returns `NAN` and logs an error on failure.
    #[func]
    pub fn entanglement_with_rest(&mut self, qubit: i64) -> f64 {
        let result =
            non_negative_usize("qubit", qubit).and_then(|q| self.core.entanglement_with_rest(q));
        match result {
            Ok(value) => value,
            Err(err) => {
                godot_error!("QCoreSession.entanglement_with_rest: {err}");
                f64::NAN
            }
        }
    }

    /// How the way in which `qubits[0]` is `1` stands to the way in which it is `0`,
    /// without collapsing the state.
    ///
    /// `length()` is how strongly the two ways interfere, from `0` to `1`; `angle()` is
    /// how far the `1` way is ahead of the `0` way, in radians: `0` adds up, `PI` cancels.
    /// Several qubits are read as one linked thing whose two ways differ on every one of
    /// them. `(1 + x) / 2` is the probability of `0` once the ways meet (`H` on a
    /// single qubit). A `Vector2` holds about seven digits.
    ///
    /// Returns `Vector2(NAN, NAN)` and logs an error on failure.
    #[func]
    pub fn wave(&mut self, qubits: PackedInt64Array) -> Vector2 {
        match qubits_from_packed(&qubits).and_then(|qs| self.core.wave(&qs)) {
            Ok((x, y)) => Vector2::new(x as real, y as real),
            Err(err) => {
                godot_error!("QCoreSession.wave: {err}");
                Vector2::new(real::NAN, real::NAN)
            }
        }
    }

    /// Links `b`, which must be in `|0⟩`, to `a`: measuring both gives the same outcome
    /// in the share `agreement` of cases, whatever the odds of `a`, which stay. `1` links
    /// them fully, `0` makes them always differ, and `0.5` leaves them unlinked.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn link(&mut self, a: i64, b: i64, agreement: f64) -> VarDictionary {
        let result = non_negative_usize("a", a)
            .and_then(|a| Ok((a, non_negative_usize("b", b)?)))
            .and_then(|(a, b)| self.core.link(a, b, agreement));
        match result {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.link", &err),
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

    /// Makes `qubit` less certain by `amount` in `[0, 1]`: its odds move towards 50 %
    /// and its links to other qubits weaken; `1` forgets it. The odds of the other
    /// qubits stay, and no random draw is used. Needs a session made with `create_mixed`.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn fade(&mut self, qubit: i64, amount: f64) -> VarDictionary {
        let result = non_negative_usize("qubit", qubit).and_then(|q| self.core.fade(q, amount));
        match result {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreSession.fade", &err),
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

    /// Exact probabilities of the `2^k` outcomes on `qubits`, without
    /// collapsing the state: entry `i` is the probability of outcome `i`,
    /// where bit `j` of `i` is `qubits[j]` (the same order as `prepare`).
    ///
    /// Returns an empty `PackedFloat64Array` and logs an error on failure.
    #[func]
    pub fn odds(&mut self, qubits: PackedInt64Array) -> PackedFloat64Array {
        let result = qubits_from_packed(&qubits).and_then(|qs| self.core.odds(&qs));
        match result {
            Ok(probs) => PackedFloat64Array::from(probs.as_slice()),
            Err(err) => {
                godot_error!("QCoreSession.odds: {err}");
                PackedFloat64Array::new()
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

    /// The campaign's chapters in play order, as an `Array` of dictionaries
    /// `{"name": String, "levels": PackedStringArray, "indices": PackedInt64Array}`:
    /// each chapter's level ids and their indices for `load_level`, in play order.
    ///
    /// Returns an empty `Array` and logs an error on failure.
    #[func]
    pub fn chapters(&self) -> VarArray {
        let chapters = match self.core.chapters() {
            Ok(chapters) => chapters,
            Err(err) => {
                godot_error!("QCorePuzzle.chapters: {err}");
                return VarArray::new();
            }
        };
        let mut out = VarArray::new();
        for chapter in chapters {
            let ids: PackedStringArray = chapter
                .level_ids
                .iter()
                .map(|id| GString::from(id.as_str()))
                .collect();
            let indices: PackedInt64Array = chapter
                .level_indices
                .iter()
                .map(|&i| i64::try_from(i).expect("level index fits in i64"))
                .collect();
            let mut dict = VarDictionary::new();
            dict.set("name", chapter.name.as_str());
            dict.set("levels", &ids);
            dict.set("indices", &indices);
            out.push(&dict.to_variant());
        }
        out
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
    /// `target`, `budget`, `tolerance`, `chapter` (the chapter's name), and
    /// `noise` (`{}` for a noiseless level, `{"one_qubit": float, "two_qubit": float}`
    /// for a noisy one: the depolarizing probability after every gate of that size).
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
        dict.set("chapter", info.chapter.as_str());
        let mut noise = VarDictionary::new();
        if let Some(level_noise) = info.noise {
            noise.set("one_qubit", level_noise.one_qubit);
            noise.set("two_qubit", level_noise.two_qubit);
        }
        dict.set("noise", &noise);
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
    /// probabilities: the state vector on a noiseless level, the density matrix
    /// with the level's gate errors on a noisy one.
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
    /// index (qubit `q` is bit `q`). On a noisy level the session is the
    /// level's density matrix with its gate errors; the same seed gives the
    /// same outcome.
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

/// Thin GDScript wrapper over Q-Core's stateful [`qcore_director::Director`].
///
/// Construct with [`QCoreDirector::create`]; seeds are accepted as signed
/// 64-bit integers and converted to `u64` by bit pattern. No method panics
/// across the FFI boundary.
#[derive(GodotClass)]
#[class(no_init, base=RefCounted)]
pub struct QCoreDirector {
    base: Base<RefCounted>,
    core: DirectorCore,
}

#[godot_api]
impl QCoreDirector {
    /// Creates a new director for `seed` (converted to `u64` by bit pattern).
    #[func]
    pub fn create(#[opt(default = 0)] seed: i64) -> Option<Gd<Self>> {
        let core = DirectorCore::new(seed_from_i64(seed));
        Some(Gd::from_init_fn(|base| Self { base, core }))
    }

    /// A director continued from the text of `log`, once every counter and outcome in
    /// it is verified. A log of another Q-Core version is refused.
    ///
    /// Returns `null` and logs an error on failure; `replay` reports the line.
    #[func]
    pub fn from_log(text: GString) -> Option<Gd<Self>> {
        match DirectorCore::from_log(&text.to_string()) {
            Ok(core) => Some(Gd::from_init_fn(|base| Self { base, core })),
            Err(failure) => {
                godot_error!("QCoreDirector.from_log: {}", failure.message);
                None
            }
        }
    }

    /// Run seed this director was created with (the exact 64-bit pattern
    /// passed to `create`).
    #[func]
    pub fn run_seed(&self) -> i64 {
        seed_to_i64(self.core.run_seed())
    }

    /// Returns the versioned replay log as `\n`-terminated lines.
    #[func]
    pub fn log(&self) -> GString {
        GString::from(self.core.log().as_str())
    }

    /// Seed of stream `key` for this director's run seed (the exact 64-bit
    /// pattern as an `int`). Read-only: it writes no log line and changes no
    /// decision. Use it to seed game-side generators such as a map.
    #[func]
    pub fn stream_seed(&self, key: GString) -> i64 {
        seed_to_i64(self.core.stream_seed(&key.to_string()))
    }

    /// Sets the base intent weights `[Patrol, Chase, Flee, Ambush]` for `key`.
    ///
    /// Expects a `PackedFloat64Array` of length `4`. Returns `{}` on success,
    /// or `{"error": "..."}` on failure.
    #[func]
    pub fn set_disposition(&mut self, key: GString, weights: PackedFloat64Array) -> VarDictionary {
        let slice = weights.as_slice();
        if slice.len() != 4 {
            return error_dict(
                "QCoreDirector.set_disposition",
                &format!(
                    "disposition expects 4 weights [Patrol, Chase, Flee, Ambush], got {}",
                    slice.len()
                ),
            );
        }
        let arr = [slice[0], slice[1], slice[2], slice[3]];
        let key_str = key.to_string();
        match self.core.set_disposition(&key_str, arr) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreDirector.set_disposition", &err),
        }
    }

    /// Sets the decoherence strength `d` for `key`, a float in `0.0..=1.0`:
    /// every later decision of `key`, alone or in a pack, draws from
    /// `(1 - d) * P + d / 4`, so at `1.0` the intent ignores disposition and
    /// events. `0.0` (the default) keeps decisions unchanged. Persistent per
    /// key and logged for replay.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn set_decoherence(&mut self, key: GString, decoherence: f64) -> VarDictionary {
        match self.core.set_decoherence(&key.to_string(), decoherence) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreDirector.set_decoherence", &err),
        }
    }

    /// Decoherence strength for `key` (`0.0` when unset). Read-only.
    #[func]
    pub fn decoherence(&self, key: GString) -> f64 {
        self.core.decoherence(&key.to_string())
    }

    /// Pushes an event named `kind` (`NoiseHeard`, `PlayerNear`, `Damaged`,
    /// `AllyDown` or `PlayerGone`) with `magnitude` onto `key`'s pending queue.
    ///
    /// Returns `{}` on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn push_event(&mut self, key: GString, kind: GString, magnitude: f64) -> VarDictionary {
        let key_str = key.to_string();
        let kind_str = kind.to_string();
        match self.core.push_event(&key_str, &kind_str, magnitude) {
            Ok(()) => ok_dict(),
            Err(err) => error_dict("QCoreDirector.push_event", &err),
        }
    }

    /// Exact intent probabilities `[Patrol, Chase, Flee, Ambush]` that a
    /// decision of `key` draws from (its disposition and pending events,
    /// mixed by its decoherence strength), without draining events or
    /// modifying the log.
    ///
    /// Returns an empty `PackedFloat64Array` and logs an error on failure.
    #[func]
    pub fn intent_distribution(&self, key: GString) -> PackedFloat64Array {
        let key_str = key.to_string();
        match self.core.intent_distribution(&key_str) {
            Ok(probs) => PackedFloat64Array::from(probs.as_slice()),
            Err(err) => {
                godot_error!("QCoreDirector.intent_distribution: {err}");
                PackedFloat64Array::new()
            }
        }
    }

    /// Samples an intent for `key`, returning its canonical name (`"Patrol"`,
    /// `"Chase"`, `"Flee"` or `"Ambush"`).
    ///
    /// Returns an empty `String` and logs an error on failure.
    #[func]
    pub fn decide(&mut self, key: GString) -> GString {
        let key_str = key.to_string();
        match self.core.decide(&key_str) {
            Ok(intent) => GString::from(intent.as_str()),
            Err(err) => {
                godot_error!("QCoreDirector.decide: {err}");
                GString::new()
            }
        }
    }

    /// Samples correlated intents for `member_keys` under `pack_key` at
    /// coupling `strength`, returning one canonical intent name per member.
    ///
    /// Returns an empty `PackedStringArray` and logs an error on failure.
    #[func]
    pub fn decide_pack(
        &mut self,
        pack_key: GString,
        member_keys: PackedStringArray,
        strength: f64,
    ) -> PackedStringArray {
        let pack_str = pack_key.to_string();
        let members = strings_from_packed(&member_keys);
        match self.core.decide_pack(&pack_str, &members, strength) {
            Ok(intents) => intents
                .iter()
                .map(|intent| GString::from(intent.as_str()))
                .collect(),
            Err(err) => {
                godot_error!("QCoreDirector.decide_pack: {err}");
                PackedStringArray::new()
            }
        }
    }

    /// Generates a world under stream `key` from `factors` (an `Array` of
    /// `{"name": String, "prior": float}` dictionaries) and `links` (an `Array`
    /// of `{"from": int, "to": int, "strength": float}` dictionaries).
    ///
    /// Returns a `Dictionary` mapping each factor name to its realised `bool`
    /// value on success, or `{"error": "..."}` on failure.
    #[func]
    pub fn generate_world(
        &mut self,
        key: GString,
        factors: VarArray,
        links: VarArray,
    ) -> VarDictionary {
        let parsed_factors = match factors_from_array(&factors) {
            Ok(f) => f,
            Err(err) => return error_dict("QCoreDirector.generate_world", &err),
        };
        let parsed_links = match links_from_array(&links) {
            Ok(l) => l,
            Err(err) => return error_dict("QCoreDirector.generate_world", &err),
        };
        let key_str = key.to_string();
        match self
            .core
            .generate_world(&key_str, &parsed_factors, &parsed_links)
        {
            Ok(world) => {
                let mut dict = VarDictionary::new();
                for (name, active) in world {
                    dict.set(name.as_str(), active);
                }
                dict
            }
            Err(err) => error_dict("QCoreDirector.generate_world", &err),
        }
    }

    /// Rolls one item from a loot table given parallel `names` and `weights`
    /// at `luck` under stream `key`.
    ///
    /// Returns `{"index": int, "name": String}` on success, or
    /// `{"error": "..."}` on failure.
    #[func]
    pub fn roll_loot(
        &mut self,
        key: GString,
        names: PackedStringArray,
        weights: PackedFloat64Array,
        luck: f64,
    ) -> VarDictionary {
        let key_str = key.to_string();
        let name_list = strings_from_packed(&names);
        match self
            .core
            .roll_loot(&key_str, &name_list, weights.as_slice(), luck)
        {
            Ok((index, name)) => {
                let mut dict = VarDictionary::new();
                dict.set(
                    "index",
                    i64::try_from(index).expect("loot index fits in i64"),
                );
                dict.set("name", name.as_str());
                dict
            }
            Err(err) => error_dict("QCoreDirector.roll_loot", &err),
        }
    }

    /// Replays a versioned director log and verifies every counter and outcome.
    ///
    /// Returns `{"lines": int, "decisions": int}` on success, or
    /// `{"error": String}` (plus `"line": int` when the error pinpoints a
    /// 1-based line number) on failure.
    #[func]
    pub fn replay(text: GString) -> VarDictionary {
        let text_str = text.to_string();
        match DirectorCore::replay(&text_str) {
            Ok(info) => {
                let mut dict = VarDictionary::new();
                dict.set(
                    "lines",
                    i64::try_from(info.lines).expect("log line count fits in i64"),
                );
                dict.set(
                    "decisions",
                    i64::try_from(info.decisions).expect("decision count fits in i64"),
                );
                dict
            }
            Err(failure) => {
                godot_error!("QCoreDirector.replay: {}", failure.message);
                let mut dict = VarDictionary::new();
                dict.set("error", failure.message.as_str());
                if let Some(line) = failure.line {
                    dict.set(
                        "line",
                        i64::try_from(line).expect("log line number fits in i64"),
                    );
                }
                dict
            }
        }
    }
}
