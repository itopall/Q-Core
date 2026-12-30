//! Plain-Rust wrappers around `qcore-rt`, `qcore-game` and `qcore-director` with
//! no Godot types.
//!
//! Splitting simulation, puzzle and director logic into this module lets
//! `cargo test` verify bit-for-bit parity with `qcore_rt::Session`,
//! `qcore_director::Director` and full puzzle coverage without a Godot editor
//! or runtime.

use std::str::FromStr;

use qcore_director::{
    distribution_qubits, prepare_distribution, Director, Disposition, Event, EventKind, Factor,
    Link, LootItem, LootTable, ReplayError, WorldSpec,
};
use qcore_game::{chapters, evaluate, levels, Board, GameError, Gate, Level, Placement};
use qcore_ir::{Circuit, Gate as IrGate, IrError};
use qcore_rt::Session;
use qcore_sim::{SimError, SimOptions};

pub use qcore_game::{Evaluation, LevelNoise};

/// Converts a GDScript signed 64-bit integer seed into a Q-Core `u64` seed by
/// preserving its exact bit pattern.
pub const fn seed_from_i64(seed: i64) -> u64 {
    seed as u64
}

/// Converts a Q-Core `u64` seed into a GDScript signed 64-bit integer by
/// preserving its exact bit pattern.
pub const fn seed_to_i64(seed: u64) -> i64 {
    seed as i64
}

/// Largest probability of `1` at which [`SessionCore::prepare`] and [`SessionCore::link`]
/// take a qubit to be in `|0⟩`, and smallest variance factor `p·(1 − p)` at which
/// [`SessionCore::correlation`] takes an outcome to be uncertain.
const CERTAIN: f64 = 1e-12;

/// Largest session [`SessionCore::new_mixed`] makes: 16 MiB. The kernel's own limit of 14
/// qubits needs 4 GiB.
pub const MAX_MIXED_QUBITS: usize = 10;

/// Godot-free wrapper over [`qcore_rt::Session`] exposing gates by name, odds,
/// measurements and peeks with `String` errors.
#[derive(Clone, Debug)]
pub struct SessionCore {
    inner: Session,
}

impl SessionCore {
    /// Creates a new state-vector session in `|0...0⟩` on `num_qubits` qubits
    /// with the given RNG `seed`.
    pub fn new(num_qubits: usize, seed: u64) -> Result<Self, String> {
        let inner = Session::new(num_qubits, seed).map_err(|e: SimError| e.to_string())?;
        Ok(Self { inner })
    }

    /// Creates a density-matrix session in `|0...0⟩`, on which [`SessionCore::fade`]
    /// works, on at most [`MAX_MIXED_QUBITS`] qubits.
    pub fn new_mixed(num_qubits: usize, seed: u64) -> Result<Self, String> {
        if num_qubits > MAX_MIXED_QUBITS {
            return Err(format!(
                "{num_qubits} qubits requested, a mixed session has at most {MAX_MIXED_QUBITS}"
            ));
        }
        let inner = Session::with_density_matrix(num_qubits, seed, SimOptions::default(), None)
            .map_err(|e: SimError| e.to_string())?;
        Ok(Self { inner })
    }

    /// Number of qubits in this session.
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// A copy whose later measurements draw from a generator of its own, started
    /// at `seed`; nothing done to one session affects the other.
    pub fn fork(&self, seed: u64) -> Self {
        Self {
            inner: self.inner.fork(seed),
        }
    }

    /// The session as bytes, for [`SessionCore::restore`].
    pub fn save(&mut self) -> Result<Vec<u8>, String> {
        self.inner.save().map_err(|e| e.to_string())
    }

    /// A session continued from the bytes of [`SessionCore::save`].
    pub fn restore(bytes: &[u8]) -> Result<Self, String> {
        let inner = Session::restore(bytes).map_err(|e| e.to_string())?;
        Ok(Self { inner })
    }

    /// Applies one gate without an angle (`H`, `X`, `Y`, `Z`, `S`, `SDG`, `T`,
    /// `TDG`, `CX`, `CZ`, `SWAP`) to `qubits`.
    pub fn apply_gate(&mut self, name: &str, qubits: &[usize]) -> Result<(), String> {
        let expected = match name {
            "H" | "X" | "Y" | "Z" | "S" | "SDG" | "T" | "TDG" => 1,
            "CX" | "CZ" | "SWAP" => 2,
            _ => {
                return Err(format!(
                    "unknown gate {name:?}: expected H, X, Y, Z, S, SDG, T, TDG, CX, CZ or SWAP"
                ))
            }
        };
        if qubits.len() != expected {
            return Err(format!(
                "gate {name} expects {expected} qubit(s), got {}",
                qubits.len()
            ));
        }
        self.apply_one(|c| match name {
            "H" => c.h(qubits[0]),
            "X" => c.x(qubits[0]),
            "Y" => c.y(qubits[0]),
            "Z" => c.z(qubits[0]),
            "S" => c.s(qubits[0]),
            "SDG" => c.gate(IrGate::Sdg, qubits[0]),
            "T" => c.t(qubits[0]),
            "TDG" => c.gate(IrGate::Tdg, qubits[0]),
            "CX" => c.cx(qubits[0], qubits[1]),
            "CZ" => c.cz(qubits[0], qubits[1]),
            "SWAP" => c.swap(qubits[0], qubits[1]),
            _ => unreachable!("the name was checked above"),
        })
    }

    /// Applies a gate with an angle in radians (`RX`, `RY`, `RZ`, `P`) to `qubit`,
    /// with Qiskit's conventions.
    pub fn rotate(&mut self, name: &str, qubit: usize, angle: f64) -> Result<(), String> {
        if !matches!(name, "RX" | "RY" | "RZ" | "P") {
            return Err(format!(
                "unknown rotation {name:?}: expected RX, RY, RZ or P"
            ));
        }
        self.apply_one(|c| match name {
            "RX" => c.rx(angle, qubit),
            "RY" => c.ry(angle, qubit),
            "RZ" => c.rz(angle, qubit),
            "P" => c.p(angle, qubit),
            _ => unreachable!("the name was checked above"),
        })
    }

    /// Checks that every qubit in `qubits` is in range and listed at most once.
    fn check_qubits(&self, qubits: &[usize]) -> Result<(), String> {
        let num_qubits = self.num_qubits();
        for (i, &q) in qubits.iter().enumerate() {
            if q >= num_qubits {
                return Err(format!(
                    "qubit {q} is out of range for {num_qubits} qubit(s)"
                ));
            }
            if qubits[..i].contains(&q) {
                return Err(format!("qubit {q} is listed twice"));
            }
        }
        Ok(())
    }

    /// Gives `qubits`, which must be in `|0⟩`, the odds `weights[i] / sum(weights)`
    /// for outcome `i`, where bit `j` of `i` is `qubits[j]`. Weights left out are zero.
    ///
    /// On an error the odds of every outcome stay as they were.
    pub fn prepare(&mut self, qubits: &[usize], weights: &[f64]) -> Result<(), String> {
        self.check_qubits(qubits)?;
        let circuit = prepare_distribution(weights).map_err(|e| e.to_string())?;
        let used = distribution_qubits(weights.len());
        if used > qubits.len() {
            return Err(format!(
                "{} weights need {used} qubit(s), got {}",
                weights.len(),
                qubits.len()
            ));
        }
        for &q in qubits {
            self.check_fresh(q)?;
        }
        self.inner
            .apply_on(&circuit, &qubits[..used])
            .map_err(|e: SimError| e.to_string())?;
        Ok(())
    }

    /// Correlation of the outcomes of measuring `a` and `b`, without collapsing the
    /// state: `1` if they always agree, `-1` if they always differ, `0` if one tells
    /// nothing about the other or either is already certain.
    pub fn correlation(&mut self, a: usize, b: usize) -> Result<f64, String> {
        if a == b {
            return Err(format!(
                "correlation needs two different qubits, got {a} twice"
            ));
        }
        let (pa, pb) = (self.probability(a)?, self.probability(b)?);
        let (va, vb) = (pa * (1.0 - pa), pb * (1.0 - pb));
        if va <= CERTAIN || vb <= CERTAIN {
            return Ok(0.0);
        }
        let zz = self
            .inner
            .expectation_sparse(&[("ZZ", &[a, b], 1.0)])
            .map_err(|e: SimError| e.to_string())?;
        let covariance = zz - (1.0 - 2.0 * pa) * (1.0 - 2.0 * pb);
        Ok((covariance / (4.0 * (va * vb).sqrt())).clamp(-1.0, 1.0))
    }

    /// How the way in which `qubits[0]` is `1` stands to the way in which it is `0`,
    /// without collapsing the state: `(⟨X…X⟩, ⟨YX…X⟩)` on `qubits`.
    ///
    /// The length is how strongly the two ways interfere, from `0` to `1`, and the angle
    /// is the phase of the `1` way ahead of the `0` way. Several qubits are read as one
    /// linked thing whose two ways differ on every one of them. For a single qubit,
    /// `(1 + x) / 2` is the probability of `0` after an `H`.
    pub fn wave(&mut self, qubits: &[usize]) -> Result<(f64, f64), String> {
        if qubits.is_empty() {
            return Err("wave needs at least one qubit".into());
        }
        self.check_qubits(qubits)?;
        let along = "X".repeat(qubits.len());
        let across = format!("Y{}", &along[1..]);
        let mut read = |letters: &str| {
            self.inner
                .expectation_sparse(&[(letters, qubits, 1.0)])
                .map_err(|e: SimError| e.to_string())
        };
        Ok((read(&along)?, read(&across)?))
    }

    /// Links `b`, which must be in `|0⟩`, to `a`: measuring both gives the same outcome
    /// with probability `agreement` in `[0, 1]`, whatever the odds of `a`, which stay.
    /// `1` links them fully, `0` makes them always differ, and `0.5` leaves them unlinked.
    ///
    /// `b` turns before the `CX`, not after it: turned afterwards, `b` would keep a full
    /// record of `a` at every `agreement`, and `a` could no longer interfere.
    ///
    /// On an error the odds of every outcome stay as they were.
    pub fn link(&mut self, a: usize, b: usize, agreement: f64) -> Result<(), String> {
        self.check_qubits(&[a, b])?;
        if !(0.0..=1.0).contains(&agreement) {
            return Err(format!("agreement must be in [0, 1], got {agreement}"));
        }
        self.check_fresh(b)?;
        // cos² of half the angle is `agreement`; `atan2` keeps it accurate at both ends.
        let angle = 2.0 * (1.0 - agreement).sqrt().atan2(agreement.sqrt());
        self.apply_one(|c| c.ry(angle, b)?.cx(a, b))
    }

    /// Checks that `qubit` is in `|0⟩`.
    fn check_fresh(&mut self, qubit: usize) -> Result<(), String> {
        let p = self.probability(qubit)?;
        if p > CERTAIN {
            return Err(format!(
                "qubit {qubit} is not in |0⟩ (its probability of 1 is {p}): reset it first"
            ));
        }
        Ok(())
    }

    /// Applies the gates that `push` adds to an empty circuit of this width.
    fn apply_one(
        &mut self,
        push: impl FnOnce(&mut Circuit) -> Result<&mut Circuit, IrError>,
    ) -> Result<(), String> {
        let mut circuit = Circuit::new(self.inner.num_qubits(), 0);
        push(&mut circuit).map_err(|e| e.to_string())?;
        self.inner
            .apply(&circuit)
            .map_err(|e: SimError| e.to_string())?;
        Ok(())
    }

    /// Measures `qubit` in the computational basis, collapsing the state.
    pub fn measure(&mut self, qubit: usize) -> Result<bool, String> {
        self.inner
            .measure(qubit)
            .map_err(|e: SimError| e.to_string())
    }

    /// Resets `qubit` to `|0⟩`.
    pub fn reset(&mut self, qubit: usize) -> Result<(), String> {
        self.inner.reset(qubit).map_err(|e: SimError| e.to_string())
    }

    /// Depolarizes `qubit` by `amount` in `[0, 1]`: its odds move towards 50 % and its
    /// links weaken, and 1 forgets it. Takes no random draw. Needs a session made with
    /// [`SessionCore::new_mixed`].
    pub fn fade(&mut self, qubit: usize, amount: f64) -> Result<(), String> {
        self.inner.depolarize(qubit, amount).map_err(|e| match e {
            SimError::NeedsDensityMatrix => "only a session made with create_mixed fades".into(),
            SimError::InvalidProbability => format!("amount must be in [0, 1], got {amount}"),
            e => e.to_string(),
        })
    }

    /// Exact probability of each computational basis state (qubit `q` is bit
    /// `q` of the index), without collapsing the state.
    pub fn probabilities(&mut self) -> Result<Vec<f64>, String> {
        self.inner
            .probabilities()
            .map_err(|e: SimError| e.to_string())
    }

    /// Exact probability that measuring `qubit` yields `1`, without collapsing
    /// the state.
    pub fn probability(&mut self, qubit: usize) -> Result<f64, String> {
        self.inner
            .probability(qubit)
            .map_err(|e: SimError| e.to_string())
    }

    /// Exact probabilities of the `2^k` outcomes on `qubits`, without
    /// collapsing the state: entry `i` is the probability of outcome `i`,
    /// where bit `j` of `i` is `qubits[j]` (the same order as
    /// [`SessionCore::prepare`]).
    pub fn odds(&mut self, qubits: &[usize]) -> Result<Vec<f64>, String> {
        if qubits.is_empty() {
            return Err("odds needs at least one qubit".into());
        }
        self.check_qubits(qubits)?;
        let probs = self.probabilities()?;
        let mut out = vec![0.0; 1usize << qubits.len()];
        for (basis, p) in probs.into_iter().enumerate() {
            let mut outcome = 0usize;
            for (bit, &q) in qubits.iter().enumerate() {
                outcome |= ((basis >> q) & 1) << bit;
            }
            out[outcome] += p;
        }
        Ok(out)
    }

    /// State amplitudes as interleaved `(re, im)` pairs, indexed with qubit
    /// `q` as bit `q`, without collapsing the state.
    pub fn amplitudes(&mut self) -> Result<Vec<f64>, String> {
        let amps = self
            .inner
            .amplitudes()
            .map_err(|e: SimError| e.to_string())?;
        let mut flat = Vec::with_capacity(amps.len() * 2);
        for a in amps {
            flat.push(a.re);
            flat.push(a.im);
        }
        Ok(flat)
    }
}

/// Metadata describing the currently loaded puzzle level.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelInfo {
    /// Zero-based index of this level in the built-in level list.
    pub index: usize,
    /// Stable machine identifier (e.g., `"flip"`).
    pub id: String,
    /// Human-readable level name (e.g., `"Flip"`).
    pub name: String,
    /// Number of qubits on the board.
    pub num_qubits: usize,
    /// Number of columns on the board.
    pub num_columns: usize,
    /// Maximum number of gates the player may place.
    pub gate_budget: usize,
    /// Canonical names of the gates allowed in this level.
    pub allowed_gates: Vec<String>,
    /// Target probability distribution indexed with qubit `q` as bit `q`.
    pub target: Vec<f64>,
    /// Maximum allowed absolute difference from `target` to solve the level.
    pub tolerance: f64,
    /// Name of the chapter that lists this level (empty if none does).
    pub chapter: String,
    /// Gate errors of a noisy level, or `None` for a noiseless one.
    pub noise: Option<LevelNoise>,
}

/// One chapter of the campaign, with its levels in play order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterInfo {
    /// Human-readable chapter name (e.g., `"Basics"`).
    pub name: String,
    /// Ids of the chapter's levels, in play order.
    pub level_ids: Vec<String>,
    /// Indices of the same levels in the built-in level list, in play order.
    pub level_indices: Vec<usize>,
}

/// Godot-free wrapper over `qcore_game` managing the built-in puzzle levels
/// and the player's current board.
#[derive(Clone, Debug)]
pub struct PuzzleCore {
    levels: Vec<Level>,
    current_index: usize,
    board: Board,
}

impl PuzzleCore {
    /// Creates a new puzzle controller initialized on the first built-in level.
    pub fn new() -> Self {
        let built_in = levels();
        let board =
            Board::for_level(&built_in[0]).expect("built-in level 0 has valid board dimensions");
        Self {
            levels: built_in,
            current_index: 0,
            board,
        }
    }

    /// Number of built-in levels.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// The campaign's chapters from [`qcore_game::chapters`], each with its level
    /// ids and their indices in the built-in level list.
    ///
    /// Fails if a chapter names a level id that is not built in.
    pub fn chapters(&self) -> Result<Vec<ChapterInfo>, String> {
        chapters()
            .into_iter()
            .map(|chapter| {
                let level_indices = chapter
                    .levels
                    .iter()
                    .map(|id| {
                        self.levels
                            .iter()
                            .position(|level| &level.id == id)
                            .ok_or_else(|| {
                                format!("chapter {} names unknown level {id}", chapter.name)
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(ChapterInfo {
                    name: chapter.name,
                    level_ids: chapter.levels,
                    level_indices,
                })
            })
            .collect()
    }

    /// Loads level `index` with a fresh empty board.
    ///
    /// On error, the currently loaded level and board remain unchanged.
    pub fn load_level(&mut self, index: usize) -> Result<(), String> {
        let level = self.levels.get(index).ok_or_else(|| {
            format!(
                "level index {index} out of range (0..{})",
                self.levels.len()
            )
        })?;
        let board = Board::for_level(level).map_err(|e| e.to_string())?;
        self.current_index = index;
        self.board = board;
        Ok(())
    }

    /// Returns metadata for the currently loaded level.
    pub fn level_info(&self) -> LevelInfo {
        let level = &self.levels[self.current_index];
        LevelInfo {
            index: self.current_index,
            id: level.id.clone(),
            name: level.name.clone(),
            num_qubits: level.num_qubits,
            num_columns: level.num_columns,
            gate_budget: level.gate_budget,
            allowed_gates: level
                .allowed_gates
                .iter()
                .map(|g| g.as_str().to_owned())
                .collect(),
            target: level.target.clone(),
            tolerance: level.tolerance,
            chapter: chapters()
                .into_iter()
                .find(|chapter| chapter.levels.contains(&level.id))
                .map(|chapter| chapter.name)
                .unwrap_or_default(),
            noise: level.noise,
        }
    }

    /// Places a gate named `gate_name` at `(column, qubit)`, with an optional
    /// `partner` qubit for two-qubit gates (`CX`, `CZ`).
    pub fn place(
        &mut self,
        column: usize,
        qubit: usize,
        gate_name: &str,
        partner: Option<usize>,
    ) -> Result<(), String> {
        let gate: Gate = gate_name.parse().map_err(|e: GameError| e.to_string())?;
        let placement = Placement {
            column,
            gate,
            qubit,
            partner,
        };
        self.board.place(placement).map_err(|e| e.to_string())
    }

    /// Clears the slot at `(column, qubit)`. If it holds either end of a
    /// two-qubit gate, both ends are cleared.
    pub fn clear(&mut self, column: usize, qubit: usize) -> Result<(), String> {
        self.board.clear(column, qubit).map_err(|e| e.to_string())
    }

    /// Evaluates the current board against the loaded level using exact
    /// probabilities: the state vector on a noiseless level, the density matrix
    /// with the level's gate errors on a noisy one.
    pub fn evaluate(&self) -> Result<Evaluation, String> {
        evaluate(&self.board, &self.levels[self.current_index]).map_err(|e| e.to_string())
    }

    /// Runs the placed circuit on a fresh session seeded with `seed`, measures
    /// every qubit in ascending order (`0..num_qubits`), and returns the
    /// outcome index (qubit `q` is bit `q`).
    ///
    /// The session is the level's own ([`Level::session`]): the state vector on
    /// a noiseless level, the density matrix with the level's gate errors on a
    /// noisy one, so a noisy outcome can show the noise. The same seed gives the
    /// same outcome.
    pub fn measure(&self, seed: u64) -> Result<usize, String> {
        let circuit = self.board.to_circuit().map_err(|e| e.to_string())?;
        let num_qubits = self.board.num_qubits();
        let mut session = self.levels[self.current_index]
            .session(seed)
            .map_err(|e| e.to_string())?;
        session
            .apply(&circuit)
            .map_err(|e: SimError| e.to_string())?;
        let mut outcome = 0usize;
        for q in 0..num_qubits {
            if session.measure(q).map_err(|e: SimError| e.to_string())? {
                outcome |= 1usize << q;
            }
        }
        Ok(outcome)
    }
}

impl Default for PuzzleCore {
    fn default() -> Self {
        Self::new()
    }
}

const VALID_EVENT_KINDS: &str = "NoiseHeard, PlayerNear, Damaged, AllyDown, PlayerGone";

/// Summary returned by [`DirectorCore::replay`] when every line parses cleanly
/// and reproduces its logged outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayInfo {
    /// Total number of log lines verified, including the three header lines.
    pub lines: usize,
    /// Number of decision lines (`decide`, `pack`, `world`, `loot`) compared.
    pub decisions: usize,
}

/// Error returned by [`DirectorCore::replay`], carrying a 1-based line number
/// when the underlying [`ReplayError`] pinpoints a specific line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayFailure {
    /// 1-based line number where verification failed, if known.
    pub line: Option<usize>,
    /// Human-readable error message (`ReplayError`'s `Display`).
    pub message: String,
}

/// Godot-free wrapper over [`qcore_director::Director`] exposing keyed enemy
/// intent, pack correlation, world generation, loot rolls and log replay with
/// `String` errors.
#[derive(Clone, Debug)]
pub struct DirectorCore {
    inner: Director,
}

impl DirectorCore {
    /// Creates a new director for `run_seed`.
    pub fn new(run_seed: u64) -> Self {
        Self {
            inner: Director::new(run_seed),
        }
    }

    /// A director continued from a log, once every counter and outcome in it is
    /// verified; its [`log`](Self::log) goes on from there.
    pub fn from_log(text: &str) -> Result<Self, ReplayFailure> {
        Director::from_log(text)
            .map(|(inner, _)| Self { inner })
            .map_err(ReplayFailure::from)
    }

    /// Returns the run seed this director was created with.
    pub fn run_seed(&self) -> u64 {
        self.inner.run_seed()
    }

    /// Returns the versioned replay log as `\n`-terminated lines.
    pub fn log(&self) -> String {
        self.inner.log()
    }

    /// Returns the seed of stream `key` for this director's run seed
    /// ([`qcore_director::stream_seed`]); read-only, it writes no log line.
    pub fn stream_seed(&self, key: &str) -> u64 {
        qcore_director::stream_seed(self.inner.run_seed(), key)
    }

    /// Sets the base intent weights `[Patrol, Chase, Flee, Ambush]` for `key`.
    pub fn set_disposition(&mut self, key: &str, weights: [f64; 4]) -> Result<(), String> {
        let disposition = Disposition::new(weights).map_err(|e| e.to_string())?;
        self.inner
            .set_disposition(key, disposition)
            .map_err(|e| e.to_string())
    }

    /// Sets the decoherence strength `d` in `0.0..=1.0` for `key`: every later
    /// decision of `key`, alone or in a pack, draws from
    /// `(1 - d) * P + d / 4`. `0.0` (the default) keeps decisions unchanged.
    pub fn set_decoherence(&mut self, key: &str, decoherence: f64) -> Result<(), String> {
        self.inner
            .set_decoherence(key, decoherence)
            .map_err(|e| e.to_string())
    }

    /// Returns the decoherence strength for `key` (`0.0` when unset).
    pub fn decoherence(&self, key: &str) -> f64 {
        self.inner.decoherence(key)
    }

    /// Pushes an event named `kind` (`NoiseHeard`, `PlayerNear`, `Damaged`,
    /// `AllyDown` or `PlayerGone`) with `magnitude` onto `key`'s pending queue.
    pub fn push_event(&mut self, key: &str, kind: &str, magnitude: f64) -> Result<(), String> {
        let parsed_kind = EventKind::from_str(kind).map_err(|_| {
            format!("unknown event kind {kind:?}; valid kinds are: {VALID_EVENT_KINDS}")
        })?;
        let event = Event::new(parsed_kind, magnitude).map_err(|e| e.to_string())?;
        self.inner.push_event(key, event).map_err(|e| e.to_string())
    }

    /// Returns the exact intent probability distribution
    /// `[Patrol, Chase, Flee, Ambush]` that a decision of `key` draws from (its
    /// disposition and pending events, mixed by its decoherence strength),
    /// without draining events or appending to the log.
    pub fn intent_distribution(&self, key: &str) -> Result<Vec<f64>, String> {
        self.inner
            .intent_distribution(key)
            .map(|probs| probs.to_vec())
            .map_err(|e| e.to_string())
    }

    /// Samples an intent for `key`, returning its canonical name (`"Patrol"`,
    /// `"Chase"`, `"Flee"` or `"Ambush"`).
    pub fn decide(&mut self, key: &str) -> Result<String, String> {
        self.inner
            .decide(key)
            .map(|intent| intent.as_str().to_owned())
            .map_err(|e| e.to_string())
    }

    /// Samples correlated intents for `member_keys` under `pack_key` at
    /// coupling `strength`, returning one canonical intent name per member.
    pub fn decide_pack(
        &mut self,
        pack_key: &str,
        member_keys: &[String],
        strength: f64,
    ) -> Result<Vec<String>, String> {
        let members: Vec<&str> = member_keys.iter().map(String::as_str).collect();
        self.inner
            .decide_pack(pack_key, &members, strength)
            .map(|intents| {
                intents
                    .into_iter()
                    .map(|intent| intent.as_str().to_owned())
                    .collect()
            })
            .map_err(|e| e.to_string())
    }

    /// Generates a world from `factors` `(name, prior)` and `links`
    /// `(from, to, strength)` under stream `key`, returning `(name, active)`
    /// pairs in factor specification order.
    pub fn generate_world(
        &mut self,
        key: &str,
        factors: &[(String, f64)],
        links: &[(usize, usize, f64)],
    ) -> Result<Vec<(String, bool)>, String> {
        let spec_factors: Vec<Factor> = factors
            .iter()
            .map(|(name, prior)| Factor {
                name: name.clone(),
                prior: *prior,
            })
            .collect();
        let spec_links: Vec<Link> = links
            .iter()
            .map(|&(from, to, strength)| Link { from, to, strength })
            .collect();
        let spec = WorldSpec::new(spec_factors, spec_links).map_err(|e| e.to_string())?;
        let world = self
            .inner
            .generate_world(key, &spec)
            .map_err(|e| e.to_string())?;
        Ok(world
            .names()
            .iter()
            .cloned()
            .zip(world.values().iter().copied())
            .collect())
    }

    /// Rolls one item from the loot table described by parallel `names` and
    /// `weights` at `luck` under stream `key`, returning `(index, name)`.
    pub fn roll_loot(
        &mut self,
        key: &str,
        names: &[String],
        weights: &[f64],
        luck: f64,
    ) -> Result<(usize, String), String> {
        if names.len() != weights.len() {
            return Err(format!(
                "loot names length ({}) does not match weights length ({})",
                names.len(),
                weights.len()
            ));
        }
        let items: Vec<LootItem> = names
            .iter()
            .zip(weights.iter())
            .map(|(name, &weight)| LootItem {
                name: name.clone(),
                weight,
            })
            .collect();
        let table = LootTable::new(items).map_err(|e| e.to_string())?;
        let index = self
            .inner
            .roll_loot(key, &table, luck)
            .map_err(|e| e.to_string())?;
        Ok((index, names[index].clone()))
    }

    /// Replays a versioned director log and verifies every counter and outcome.
    pub fn replay(text: &str) -> Result<ReplayInfo, ReplayFailure> {
        Director::replay(text)
            .map(|report| ReplayInfo {
                lines: report.lines,
                decisions: report.decisions,
            })
            .map_err(ReplayFailure::from)
    }
}

impl From<ReplayError> for ReplayFailure {
    fn from(err: ReplayError) -> Self {
        let line = match &err {
            ReplayError::MissingHeader
            | ReplayError::UnsupportedFormat { .. }
            | ReplayError::VersionMismatch { .. } => None,
            ReplayError::Malformed { line, .. }
            | ReplayError::CounterMismatch { line, .. }
            | ReplayError::Mismatch { line, .. }
            | ReplayError::Director { line, .. } => Some(*line),
        };
        ReplayFailure {
            line,
            message: err.to_string(),
        }
    }
}
