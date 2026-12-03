"""Type stubs for the `qcore` extension module (built from `src/lib.rs`).

Keep in step with `src/lib.rs`: `tests/test_qcore.py` checks that every public name,
method and parameter here exists at runtime and the other way round.
"""

from typing import Literal, Optional, Sequence, Union, final

import numpy as np
from numpy.typing import NDArray

_Angle = Union[float, "Param"]
"""A rotation angle: a number, or a `Param` bound later with `Circuit.bind`."""

_PauliTerms = list[tuple[str, float]]
"""An observable as `(label, coefficient)` pairs; the rightmost label character is qubit 0."""

_Edge = tuple[int, int, float]
"""A weighted graph edge `(i, j, w)`."""

_TruncationReport = dict[str, Union[float, int]]
"""MPS truncation: `discarded_weight`, `fidelity_lower_bound` (floats), `max_bond`,
`truncations` (ints)."""

_Estimate = dict[str, Union[float, int]]
"""A shot-based estimate: `value`, `std_error` (floats), `groups`, `shots` (ints)."""

@final
class Param:
    """A circuit parameter: the angle `coeff × values[index]` once bound."""

    @property
    def index(self) -> int: ...
    @property
    def coeff(self) -> float: ...
    def __new__(cls, index: int, coeff: float = 1.0) -> Param: ...
    def __mul__(self, k: float) -> Param: ...
    def __rmul__(self, k: float) -> Param: ...
    def __neg__(self) -> Param: ...

@final
class Circuit:
    """A quantum circuit on `num_qubits` qubits and `num_clbits` classical bits."""

    def __new__(cls, num_qubits: int, num_clbits: int = 0) -> Circuit: ...
    @property
    def num_qubits(self) -> int: ...
    @property
    def num_clbits(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    def __len__(self) -> int: ...
    def x(self, q: int) -> None: ...
    def y(self, q: int) -> None: ...
    def z(self, q: int) -> None: ...
    def h(self, q: int) -> None: ...
    def s(self, q: int) -> None: ...
    def sdg(self, q: int) -> None: ...
    def t(self, q: int) -> None: ...
    def tdg(self, q: int) -> None: ...
    def rx(self, theta: _Angle, q: int) -> None: ...
    def ry(self, theta: _Angle, q: int) -> None: ...
    def rz(self, theta: _Angle, q: int) -> None: ...
    def p(self, lam: _Angle, q: int) -> None: ...
    def cx(self, control: int, target: int) -> None: ...
    def cz(self, a: int, b: int) -> None: ...
    def swap(self, a: int, b: int) -> None: ...
    def rzz(self, theta: _Angle, a: int, b: int) -> None: ...
    def cp(self, lam: _Angle, a: int, b: int) -> None: ...
    def mcz(self, qubits: list[int]) -> None: ...
    def measure(self, qubit: int, clbit: int) -> None: ...
    def measure_all(self) -> None: ...
    def reset(self, q: int) -> None: ...
    def delay(self, duration: float, q: int, unit: str = "dt") -> None:
        """Waits `duration` in `unit` (`"dt"`, `"ns"`, `"us"`, `"ms"`, `"s"`; an integer
        for `"dt"`) on qubit `q`: the identity unless a noise model attaches errors to
        `"delay"` or relaxation over its duration."""
    def bind(self, values: list[float]) -> Circuit:
        """A new circuit with every `Param(i)` replaced by `values[i]`."""
    def to_qasm3(self) -> str:
        """OpenQASM 3 text (`stdgates.inc` names, registers `q` and `c`)."""

@final
class NoiseModel:
    """Gate and readout errors for `run(..., noise=model)` and `Session(..., noise=model)`.

    Every `add_*` call adds an error, as Aer's `add_all_qubit_quantum_error` /
    `add_quantum_error`: without `gates` to every unitary gate of the error's size
    (`mcphase` for three or more qubits), with `gates` (Aer's names, plus `"measure"`,
    `"reset"` and `"delay"`) to those, with `qubits` only on exactly those qubits, in
    order. A `delay` takes errors only when named.
    Errors on the same op compose in call order; errors with `qubits` replace, there,
    the errors without. An error on `measure` acts before the measurement; ideal errors
    are ignored, as in Aer.
    """

    def __new__(cls) -> NoiseModel: ...
    def add_depolarizing(
        self,
        p: float,
        num_qubits: int = 1,
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None: ...
    def add_pauli(
        self,
        terms: list[tuple[str, float]],
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None: ...
    def add_amplitude_damping(
        self, gamma: float, gates: Optional[list[str]] = None, qubits: Optional[list[int]] = None
    ) -> None: ...
    def add_phase_damping(
        self, lam: float, gates: Optional[list[str]] = None, qubits: Optional[list[int]] = None
    ) -> None: ...
    def add_thermal_relaxation(
        self,
        t1: float,
        t2: float,
        time: float,
        excited_state_population: float = 0.0,
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None: ...
    def add_kraus(
        self,
        ops: Sequence[Union[NDArray[np.complex128], Sequence[Sequence[complex]]]],
        gates: Optional[list[str]] = None,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """2x2 operators for a one-qubit error, 4x4 (index `x0 + 2*x1`, `x0` the gate's
        first qubit, as Qiskit's `kraus_error`) for a two-qubit one."""
    def add_delay_relaxation(
        self,
        t1: float,
        t2: float,
        excited_state_population: float = 0.0,
        qubits: Optional[list[int]] = None,
    ) -> None:
        """Thermal relaxation after every `delay` over its duration (`t1`, `t2` in
        seconds), as Aer's `RelaxationNoisePass`; after the errors named `"delay"`. A
        later call replaces an earlier one on the qubits they share."""
    def set_dt(self, dt: float) -> None:
        """Seconds per `dt` sample, for delays measured in `dt`."""
    def add_readout(
        self, p1_given_0: float, p0_given_1: float, qubits: Optional[list[int]] = None
    ) -> None:
        """On every qubit, or with `qubits=[q]` on qubit `q` only (replacing the
        all-qubit error there); correlated readout errors are not supported."""

@final
class Session:
    """A live quantum state driven step by step (for games and interactive programs).

    With `noise`, every gate gets the model's error and readout errors flip the
    reported bits (not the state); peeks show the current noisy trajectory.

    With `method="mps"` the state is a matrix-product state (hundreds of qubits while
    entanglement stays low); `probabilities` and `statevector` then need at most 30
    qubits and `sample` at most 64.

    With `method="density_matrix"` (at most 14 qubits) the state is the density matrix:
    gate errors are exact channels, `reset` is a channel, `measure` projects, peeks
    show ρ and `statevector` raises `ValueError`.
    """

    def __new__(
        cls,
        num_qubits: int,
        seed: int = 0,
        noise: Optional[NoiseModel] = None,
        method: Literal["statevector", "mps", "density_matrix"] = "statevector",
        max_bond: Optional[int] = None,
        truncation_threshold: Optional[float] = None,
    ) -> Session: ...
    @property
    def num_qubits(self) -> int: ...
    def apply(self, circuit: Circuit) -> list[bool]:
        """Applies a bound circuit on the session's qubits; returns its classical bits."""
    def measure(self, qubit: int) -> bool:
        """Measures `qubit` (collapses the state); returns the outcome."""
    def reset(self, qubit: int) -> None: ...
    def probabilities(self) -> NDArray[np.float64]:
        """Probability of each basis state, shape `(2**num_qubits,)`."""
    def statevector(self) -> NDArray[np.complex128]:
        """The current amplitudes, shape `(2**num_qubits,)`; `ValueError` on a
        density-matrix session."""
    def density_matrix(self) -> NDArray[np.complex128]:
        """ρ (or |ψ⟩⟨ψ|), shape `(2**num_qubits, 2**num_qubits)`; at most 14 qubits."""
    def probability(self, qubit: int) -> float: ...
    def expectation(self, terms: _PauliTerms) -> float: ...
    def sample(self, shots: int) -> NDArray[np.int64]:
        """`shots` basis-state indices, shape `(shots,)`; the state does not collapse."""
    def truncation(self) -> Optional[_TruncationReport]:
        """How much truncation an MPS session has needed; `None` for a state vector."""

def statevector(
    circuit: Circuit,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> NDArray[np.complex128]:
    """Final state vector of a bound circuit, shape `(2**num_qubits,)`."""

def density_matrix(
    circuit: Circuit,
    noise: Optional[NoiseModel] = None,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> NDArray[np.complex128]:
    """Density matrix of a bound circuit without measurements, with `noise`'s gate
    errors applied exactly, shape `(2**num_qubits, 2**num_qubits)`; at most 14 qubits."""

def run(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix", "auto"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
) -> dict[str, int]:
    """Counts per bitstring, highest clbit first."""

def run_auto(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
) -> tuple[dict[str, int], Literal["stabilizer", "statevector", "mps"]]:
    """Counts as `run(..., method="auto")`, and the method that produced them."""

def run_mps(
    circuit: Circuit,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
) -> tuple[dict[str, int], _TruncationReport]:
    """Counts as `run(..., method="mps")`, and the worst truncation over the shots."""

def expectation(
    circuit: Circuit,
    terms: _PauliTerms,
    fuse: bool = True,
    fuse_two_qubit: bool = True,
    parallel: bool = True,
    simd: bool = True,
    block_qubits: Optional[int] = None,
    remap: bool = True,
) -> float:
    """Exact `<ψ|O|ψ>` with `O = Σ coeff · Pauli(label)`."""

def estimate(
    circuit: Circuit,
    terms: _PauliTerms,
    shots: int,
    seed: int = 0,
    noise: Optional[NoiseModel] = None,
    method: Literal["statevector", "stabilizer", "mps", "density_matrix"] = "statevector",
    max_bond: Optional[int] = None,
    truncation_threshold: Optional[float] = None,
) -> _Estimate:
    """Shot-based `<ψ|O|ψ>`: `shots` shots per qubit-wise commuting group of terms, with
    the standard error from the sample variances; reproducible per `seed`."""

def qaoa_maxcut(n: int, edges: list[_Edge], reps: int) -> Circuit:
    """QAOA MaxCut ansatz; parameters are `[γ_0..γ_{p-1}, β_0..β_{p-1}]`."""

def maxcut_observable(n: int, edges: list[_Edge]) -> _PauliTerms:
    """The cut-value observable `Σ w/2 (I − Z_i Z_j)` as `(label, coeff)` pairs."""

def from_qasm3(text: str) -> Circuit:
    """Parses OpenQASM 3 in Q-Core's subset."""
