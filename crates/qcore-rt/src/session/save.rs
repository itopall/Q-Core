//! Saving a session to bytes and restoring it (`docs/game-session.md`, D3).
//!
//! Layout, all numbers little-endian:
//!
//! | Bytes | Content |
//! |---|---|
//! | 8 | the tag `QCORESES` |
//! | 2 | the format version, 1 |
//! | 1 | the engine: 0 for a state vector, 1 for a density matrix |
//! | 1 | the number of qubits `n` |
//! | 32 | the generator's four words |
//! | 16 · 2^n or 16 · 4^n | the amplitudes, or ρ row by row, each entry as two doubles |
//! | 8 | FNV-1a (64 bits) over everything before it |

use std::fmt;

use num_complex::Complex64;
use qcore_ir::Circuit;
use qcore_sim::{DensityMatrix, SeededRng, SimError, SimOptions, StateVector};

use super::{Engine, Session};

const TAG: &[u8; 8] = b"QCORESES";
const VERSION: u16 = 1;
const STATE_VECTOR: u8 = 0;
const DENSITY_MATRIX: u8 = 1;
/// Tag, version, engine, qubits and generator.
const HEADER: usize = 8 + 2 + 1 + 1 + 32;
const CHECKSUM: usize = 8;

/// Why a session could not be saved or restored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveError {
    /// The session has a part the format does not hold: a noise model, a shared
    /// classical state, or an MPS or stabilizer engine.
    Unsupported { part: &'static str },
    /// The bytes do not start with the tag of a saved session.
    NotASave,
    /// The bytes were written in a format this version does not know.
    UnknownVersion { version: u16 },
    /// The engine byte names no engine.
    UnknownEngine { engine: u8 },
    /// The bytes are not as many as the header calls for.
    WrongLength { expected: u64, found: u64 },
    /// The checksum does not match: the bytes were damaged.
    Damaged,
    /// The checksum matches, but the content is no valid state or generator.
    InvalidState,
    /// The state could not be read or built, for example because it has too many qubits.
    Sim(SimError),
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::Unsupported { part } => write!(f, "a session with {part} cannot be saved"),
            SaveError::NotASave => write!(f, "the bytes are not a saved session"),
            SaveError::UnknownVersion { version } => write!(
                f,
                "the session was saved in format {version}, this version reads format {VERSION}"
            ),
            SaveError::UnknownEngine { engine } => {
                write!(f, "the saved session names the unknown engine {engine}")
            }
            SaveError::WrongLength { expected, found } => write!(
                f,
                "the saved session should have {expected} bytes, found {found}"
            ),
            SaveError::Damaged => write!(f, "the saved session is damaged: wrong checksum"),
            SaveError::InvalidState => write!(f, "the saved session holds no valid state"),
            SaveError::Sim(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SaveError {}

impl From<SimError> for SaveError {
    fn from(e: SimError) -> Self {
        match e {
            SimError::InvalidState => SaveError::InvalidState,
            e => SaveError::Sim(e),
        }
    }
}

impl Session {
    /// The number of bytes [`Session::save`] returns, without running the queued gates.
    /// Fails for the sessions `save` refuses.
    pub fn save_len(&self) -> Result<usize, SaveError> {
        let unsupported = |part| Err(SaveError::Unsupported { part });
        if self.noise.is_some() {
            return unsupported("a noise model");
        }
        if self.shared.is_some() {
            return unsupported("a shared classical state");
        }
        let exponent = match self.state {
            Engine::StateVector(_) => self.num_qubits(),
            Engine::DensityMatrix(_) => 2 * self.num_qubits(),
            Engine::Mps(_) => return unsupported("a matrix-product state"),
            Engine::Stabilizer(_) => return unsupported("a stabilizer state"),
        };
        Ok(HEADER + (16 << exponent) + CHECKSUM)
    }

    /// The session as bytes, for [`Session::restore`]: the state itself and the
    /// generator, not the calls that led to them.
    ///
    /// From this call on, the session and a restored one give the same bits for the same
    /// calls, on one build. Queued gates run first, as for a peek, which can change later
    /// amplitudes by rounding. The execution options are not saved.
    ///
    /// Sessions with a noise model or a shared classical state and MPS and stabilizer
    /// sessions return [`SaveError::Unsupported`] and stay as they were. The checksum
    /// finds damage; it does not stop a person from writing a save by hand.
    pub fn save(&mut self) -> Result<Vec<u8>, SaveError> {
        let len = self.save_len()?;
        self.flush()?;
        let num_qubits = self.num_qubits() as u8; // at most 30
        let rng = self.rng.state();
        let (engine, values) = match &mut self.state {
            Engine::StateVector(sv) => (STATE_VECTOR, sv.amplitudes()),
            Engine::DensityMatrix(dm) => (DENSITY_MATRIX, dm.matrix()),
            Engine::Mps(_) | Engine::Stabilizer(_) => unreachable!("refused above"),
        };
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(TAG);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.push(engine);
        out.push(num_qubits);
        for word in rng {
            out.extend_from_slice(&word.to_le_bytes());
        }
        for z in values {
            out.extend_from_slice(&z.re.to_le_bytes());
            out.extend_from_slice(&z.im.to_le_bytes());
        }
        let sum = fnv1a(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        Ok(out)
    }

    /// A session continued from the bytes of [`Session::save`], with default options.
    pub fn restore(bytes: &[u8]) -> Result<Self, SaveError> {
        Self::restore_with(bytes, SimOptions::default())
    }

    /// [`Session::restore`] with explicit execution options. Any bytes are safe to pass:
    /// nothing is allocated for the state before the length and the checksum are right.
    pub fn restore_with(bytes: &[u8], options: SimOptions) -> Result<Self, SaveError> {
        if !bytes.starts_with(TAG) {
            return Err(SaveError::NotASave);
        }
        let too_short = SaveError::WrongLength {
            expected: (HEADER + CHECKSUM) as u64,
            found: bytes.len() as u64,
        };
        if bytes.len() < HEADER + CHECKSUM {
            return Err(too_short);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != VERSION {
            return Err(SaveError::UnknownVersion { version });
        }
        let (engine, num_qubits) = (bytes[10], usize::from(bytes[11]));
        let (max, exponent) = match engine {
            STATE_VECTOR => (StateVector::HARD_MAX_QUBITS, num_qubits),
            DENSITY_MATRIX => (DensityMatrix::HARD_MAX_QUBITS, 2 * num_qubits),
            _ => return Err(SaveError::UnknownEngine { engine }),
        };
        if num_qubits > max {
            return Err(SaveError::Sim(SimError::TooManyQubits {
                requested: num_qubits,
                max,
            }));
        }
        let expected = (HEADER + CHECKSUM) as u64 + (16u64 << exponent);
        if bytes.len() as u64 != expected {
            return Err(SaveError::WrongLength {
                expected,
                found: bytes.len() as u64,
            });
        }
        let (content, sum) = bytes.split_at(bytes.len() - CHECKSUM);
        if fnv1a(content) != word(sum) {
            return Err(SaveError::Damaged);
        }
        let rng = [12, 20, 28, 36].map(|at| word(&content[at..]));
        let rng = SeededRng::from_state(rng).ok_or(SaveError::InvalidState)?;
        let values: Vec<Complex64> = content[HEADER..]
            .as_chunks::<16>()
            .0
            .iter()
            .map(|z| Complex64::new(f64::from_bits(word(&z[..8])), f64::from_bits(word(&z[8..]))))
            .collect();
        let state = if engine == STATE_VECTOR {
            Engine::StateVector(StateVector::from_amplitudes_with(values, options)?)
        } else {
            Engine::DensityMatrix(DensityMatrix::from_matrix_with(values, options)?)
        };
        Ok(Session {
            state,
            pending: Circuit::new(num_qubits, 0),
            rng,
            noise: None,
            shared: None,
            dense: Vec::new(),
        })
    }
}

/// The little-endian word in the first eight bytes of `bytes`.
fn word(bytes: &[u8]) -> u64 {
    let mut w = [0; 8];
    w.copy_from_slice(&bytes[..8]);
    u64::from_le_bytes(w)
}

/// FNV-1a, 64 bits: every change of a single byte changes the sum.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
