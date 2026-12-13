//! Python module `qcore`: build circuits, bind parameters, simulate, sample and
//! compute expectation values from Python.
//!
//! Observables cross the boundary as lists of terms: dense `(label, coefficient)`
//! pairs with Qiskit label order (rightmost character is qubit 0), or sparse
//! `(letters, qubits, coefficient)` triples whose `k`-th letter acts on `qubits[k]`
//! (Qiskit's `SparsePauliOp.from_sparse_list` order). Amplitudes, probabilities
//! and sampled indices come back as one-dimensional NumPy arrays (`complex128`,
//! `float64`, `int64`); density matrices as `(2**n, 2**n)` `complex128` arrays.

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use qcore_ir::{
    Angle, Case, Circuit, Condition, Gate, IrError, LoopRange, Observable, Op, TimeUnit,
};
use qcore_rt::optimize::{
    Adam, Evaluation, GradientDescent, Lbfgs, OptimizeError, Optimizer, Spsa, StopReason,
};
use qcore_sim::{
    Backend, DensityMatrix, DensityMatrixBackend, KrausChannel, MpsBackend, MpsOptions, NoiseModel,
    PauliChannel, QuantumError, ReadoutError, SimOptions, StabilizerBackend, StateVector,
    StateVectorBackend, TruncationReport, TwoQubitKrausChannel,
};
use std::collections::BTreeMap;
use std::fmt::Display;

fn value_error(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A circuit parameter: the angle `coeff × values[index]` once bound.
#[pyclass(name = "Param", module = "qcore", frozen)]
#[derive(Clone, Copy)]
struct PyParam {
    /// The parameter's position in the `values` list given to `Circuit.bind`.
    #[pyo3(get)]
    index: usize,
    /// The factor that multiplies the bound value.
    #[pyo3(get)]
    coeff: f64,
}

#[pymethods]
impl PyParam {
    #[new]
    #[pyo3(signature = (index, coeff = 1.0))]
    fn new(index: usize, coeff: f64) -> Self {
        Self { index, coeff }
    }

    fn __mul__(&self, k: f64) -> Self {
        Self {
            index: self.index,
            coeff: self.coeff * k,
        }
    }

    fn __rmul__(&self, k: f64) -> Self {
        self.__mul__(k)
    }

    fn __neg__(&self) -> Self {
        self.__mul__(-1.0)
    }

    fn __repr__(&self) -> String {
        format!("Param({}, coeff={})", self.index, self.coeff)
    }
}

/// Accepts a float or a `Param`.
fn to_angle(obj: &Bound<'_, PyAny>) -> PyResult<Angle> {
    if let Ok(p) = obj.extract::<PyRef<'_, PyParam>>() {
        return Ok(Angle::Param {
            index: p.index,
            coeff: p.coeff,
        });
    }
    obj.extract::<f64>()
        .map(Angle::Value)
        .map_err(|_| value_error("angle must be a float or a qcore.Param"))
}

/// Accepts `(clbit, value)` (`value` a bool, or 0 or 1) or `(clbits, value)` with an
/// integer `value` whose bit `k` is compared with `clbits[k]`.
fn to_condition(obj: &Bound<'_, PyAny>) -> PyResult<Condition> {
    let shape = "condition must be (clbit, value) or ([clbits], value)";
    let (target, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
        obj.extract().map_err(|_| value_error(shape))?;
    let value = value
        .extract::<u64>()
        .map_err(|_| value_error("condition value must be a bool or a non-negative int"))?;
    if let Ok(clbit) = target.extract::<usize>() {
        if value > 1 {
            return Err(value_error(format!(
                "a one-clbit condition compares with 0 or 1, got {value}"
            )));
        }
        return Ok(Condition::bit(clbit, value == 1));
    }
    let clbits = target
        .extract::<Vec<usize>>()
        .map_err(|_| value_error(shape))?;
    Ok(Condition::register(clbits, value))
}

/// Accepts a Python `range` or a `(start, stop, step)` tuple.
fn to_loop_range(obj: &Bound<'_, PyAny>) -> PyResult<LoopRange> {
    let shape = "range must be a Python range or a (start, stop, step) tuple";
    let range_type = obj.py().import("builtins")?.getattr("range")?;
    if obj.is_instance(&range_type)? {
        let start = obj
            .getattr("start")?
            .extract::<i64>()
            .map_err(|_| value_error("range start does not fit in a 64-bit signed integer"))?;
        let stop = obj
            .getattr("stop")?
            .extract::<i64>()
            .map_err(|_| value_error("range stop does not fit in a 64-bit signed integer"))?;
        let step = obj
            .getattr("step")?
            .extract::<i64>()
            .map_err(|_| value_error("range step does not fit in a 64-bit signed integer"))?;
        return Ok(LoopRange { start, stop, step });
    }
    let (start, stop, step): (i64, i64, i64) = obj.extract().map_err(|_| value_error(shape))?;
    Ok(LoopRange { start, stop, step })
}

/// A quantum circuit on `num_qubits` qubits and `num_clbits` classical bits.
#[pyclass(name = "Circuit", module = "qcore")]
#[derive(Clone)]
struct PyCircuit {
    inner: Circuit,
}

impl PyCircuit {
    /// Runs one builder call and maps its error to `ValueError`.
    fn apply(
        &mut self,
        f: impl for<'a> FnOnce(&'a mut Circuit) -> Result<&'a mut Circuit, IrError>,
    ) -> PyResult<()> {
        f(&mut self.inner).map(|_| ()).map_err(value_error)
    }

    /// Ensures a block body has the same qubit and clbit counts as this circuit.
    fn check_body(&self, body: &PyCircuit) -> PyResult<()> {
        let (n, m) = (self.inner.num_qubits(), self.inner.num_clbits());
        if (body.inner.num_qubits(), body.inner.num_clbits()) != (n, m) {
            return Err(value_error(format!(
                "a body needs this circuit's {n} qubits and {m} clbits, got {} and {}",
                body.inner.num_qubits(),
                body.inner.num_clbits()
            )));
        }
        Ok(())
    }
}

#[pymethods]
impl PyCircuit {
    #[new]
    #[pyo3(signature = (num_qubits, num_clbits = 0))]
    fn new(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            inner: Circuit::new(num_qubits, num_clbits),
        }
    }

    /// An empty circuit meant as the body of a `while_loop` or `for_loop`: its top level
    /// counts as inside a loop, so `break_loop` and `continue_loop` are accepted there.
    /// Running it on its own with a top-level jump raises `ValueError`.
    #[staticmethod]
    #[pyo3(signature = (num_qubits, num_clbits = 0))]
    fn loop_body(num_qubits: usize, num_clbits: usize) -> Self {
        Self {
            inner: Circuit::loop_body(num_qubits, num_clbits),
        }
    }

    /// True for a circuit made with `Circuit.loop_body`.
    #[getter]
    fn is_loop_body(&self) -> bool {
        self.inner.is_loop_body()
    }

    /// The number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// The number of classical bits.
    #[getter]
    fn num_clbits(&self) -> usize {
        self.inner.num_clbits()
    }

    /// The number of parameters: one more than the largest `Param` index used, or 0
    /// for a fully numeric circuit.
    #[getter]
    fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    fn __len__(&self) -> usize {
        self.inner.ops().len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Circuit(num_qubits={}, num_clbits={}, num_params={}, ops={})",
            self.inner.num_qubits(),
            self.inner.num_clbits(),
            self.inner.num_params(),
            self.inner.ops().len()
        )
    }

    /// The identity on qubit `q`: it changes no state, but a noise rule naming `"id"` adds
    /// its errors there (the idle-noise hook).
    fn id(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.id(q))
    }

    /// Pauli X (bit flip) on qubit `q`.
    fn x(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.x(q))
    }

    /// Pauli Y on qubit `q`.
    fn y(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.y(q))
    }

    /// Pauli Z (phase flip) on qubit `q`.
    fn z(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.z(q))
    }

    /// Hadamard on qubit `q`.
    fn h(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.h(q))
    }

    /// S gate, `diag(1, i)`, on qubit `q`.
    fn s(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.s(q))
    }

    /// Inverse of `s`, `diag(1, -i)`, on qubit `q`.
    fn sdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Sdg, q))
    }

    /// T gate, `diag(1, e^{iπ/4})`, on qubit `q`.
    fn t(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.t(q))
    }

    /// Inverse of `t`, `diag(1, e^{-iπ/4})`, on qubit `q`.
    fn tdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Tdg, q))
    }

    /// Rotation `exp(-iθX/2)` by `theta` (a number or a `Param`) on qubit `q`.
    fn rx(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rx(a, q))
    }

    /// Rotation `exp(-iθY/2)` by `theta` (a number or a `Param`) on qubit `q`.
    fn ry(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.ry(a, q))
    }

    /// Rotation `Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})` by `theta` (a number or a `Param`)
    /// on qubit `q`.
    fn rz(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rz(a, q))
    }

    /// Phase gate `diag(1, e^{iλ})` with angle `lam` (a number or a `Param`) on qubit `q`.
    fn p(&mut self, lam: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(lam)?;
        self.apply(|c| c.p(a, q))
    }

    /// Controlled-X (CNOT) with `control` and `target` qubits.
    fn cx(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.apply(|c| c.cx(control, target))
    }

    /// Controlled-Z on qubits `a` and `b` (symmetric).
    fn cz(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.cz(a, b))
    }

    /// Swaps qubits `a` and `b`.
    fn swap(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.swap(a, b))
    }

    /// Two-qubit rotation `exp(-iθ Z⊗Z/2)` by `theta` (a number or a `Param`) on qubits
    /// `a` and `b`.
    fn rzz(&mut self, theta: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(theta)?;
        self.apply(|c| c.rzz(angle, a, b))
    }

    /// Controlled phase: multiplies the `|11⟩` amplitude of qubits `a` and `b` by `e^{iλ}`,
    /// with `lam` a number or a `Param`.
    fn cp(&mut self, lam: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(lam)?;
        self.apply(|c| c.cp(angle, a, b))
    }

    /// Multi-controlled Z: flips the sign of the amplitudes where every qubit in
    /// `qubits` is 1.
    fn mcz(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        self.apply(|c| c.mcz(&qubits))
    }

    /// Measures `qubit` into classical bit `clbit`.
    fn measure(&mut self, qubit: usize, clbit: usize) -> PyResult<()> {
        self.apply(|c| c.measure(qubit, clbit))
    }

    /// Measures every qubit `i` into classical bit `i`; the circuit needs at least as many
    /// classical bits as qubits.
    fn measure_all(&mut self) -> PyResult<()> {
        self.apply(|c| c.measure_all())
    }

    /// Resets qubit `q` to |0⟩ (a mid-circuit operation, not a unitary).
    fn reset(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.reset(q))
    }

    /// Waits `duration` in `unit` (`"dt"`, `"ns"`, `"us"`, `"ms"` or `"s"`; an integer for
    /// `"dt"`) on qubit `q`, as Qiskit's `delay`: the identity unless a noise model
    /// attaches errors to `"delay"` or relaxation over its duration.
    #[pyo3(signature = (duration, q, unit = "dt"))]
    fn delay(&mut self, duration: f64, q: usize, unit: &str) -> PyResult<()> {
        let unit = TimeUnit::from_name(unit).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown delay unit {unit:?}: use dt, ns, us, ms or s"
            ))
        })?;
        self.apply(|c| c.delay(duration, unit, q))
    }

    /// Runs `then_body` when `condition` holds on the classical bits at this point, else
    /// `else_body` (if given). `condition` is `(clbit, value)` with `value` a bool (or 0
    /// or 1), or `(clbits, value)` with an int whose bit `k` is compared with
    /// `clbits[k]`, as Qiskit's `if_test`. The bodies are circuits with this circuit's
    /// qubit and clbit counts; their `Param`s share this circuit's indices, and they may
    /// measure and hold further blocks. A clbit never measured reads 0. In a circuit
    /// with blocks, readout errors act when each bit is measured, so a condition reads
    /// the bit as read.
    #[pyo3(signature = (condition, then_body, else_body = None))]
    fn if_else(
        &mut self,
        condition: &Bound<'_, PyAny>,
        then_body: &PyCircuit,
        else_body: Option<&PyCircuit>,
    ) -> PyResult<()> {
        let condition = to_condition(condition)?;
        for body in std::iter::once(then_body).chain(else_body) {
            self.check_body(body)?;
        }
        let then_ops = then_body.inner.ops().to_vec();
        let else_ops = else_body.map_or_else(Vec::new, |b| b.inner.ops().to_vec());
        self.apply(|c| c.if_else(condition, then_ops, else_ops))
    }

    /// Runs `body` while `condition` holds on the classical bits, checking it before
    /// every iteration. `condition` is as in `if_else`; `body` has this circuit's qubit
    /// and clbit counts and may hold `break_loop` and `continue_loop` (build it with
    /// `Circuit.loop_body`). A run raises `ValueError` if one loop entry exceeds the
    /// simulator's iteration limit.
    fn while_loop(&mut self, condition: &Bound<'_, PyAny>, body: &PyCircuit) -> PyResult<()> {
        let condition = to_condition(condition)?;
        self.check_body(body)?;
        self.apply(|c| c.while_loop(condition, body.inner.ops().to_vec()))
    }

    /// Runs `body` once per value of `range` (a Python `range` or a `(start, stop, step)`
    /// tuple; the loop variable is not available inside `body`). `body` has this circuit's
    /// qubit and clbit counts and may hold `break_loop` and `continue_loop` (build it with
    /// `Circuit.loop_body`).
    fn for_loop(&mut self, range: &Bound<'_, PyAny>, body: &PyCircuit) -> PyResult<()> {
        let range = to_loop_range(range)?;
        self.check_body(body)?;
        self.apply(|c| c.for_loop(range, body.inner.ops().to_vec()))
    }

    /// Reads the register `clbits` (bit `k` of the value is `clbits[k]`) and runs the
    /// first `(values, body)` in `cases` whose `values` list contains that value, else
    /// `default` (if given). Every body has this circuit's qubit and clbit counts.
    #[pyo3(signature = (clbits, cases, default = None))]
    fn switch(
        &mut self,
        clbits: Vec<usize>,
        cases: Vec<(Vec<u64>, PyRef<'_, PyCircuit>)>,
        default: Option<&PyCircuit>,
    ) -> PyResult<()> {
        for (_, body) in &cases {
            self.check_body(body)?;
        }
        if let Some(d) = default {
            self.check_body(d)?;
        }
        let cases = cases
            .into_iter()
            .map(|(values, body)| Case::new(values, body.inner.ops().to_vec()))
            .collect();
        let default_ops = default.map_or_else(Vec::new, |b| b.inner.ops().to_vec());
        self.apply(|c| c.switch(clbits, cases, default_ops))
    }

    /// Leaves the innermost enclosing `while_loop` or `for_loop`. Valid only inside a
    /// circuit built with `Circuit.loop_body` (otherwise raises `ValueError`).
    fn break_loop(&mut self) -> PyResult<()> {
        self.apply(|c| c.push(Op::Break))
    }

    /// Ends the current iteration of the innermost enclosing `while_loop` or `for_loop`.
    /// Valid only inside a circuit built with `Circuit.loop_body` (otherwise raises
    /// `ValueError`).
    fn continue_loop(&mut self) -> PyResult<()> {
        self.apply(|c| c.push(Op::Continue))
    }

    /// A new circuit with every `Param(i)` replaced by `values[i]`.
    fn bind(&self, values: Vec<f64>) -> PyResult<Self> {
        self.inner
            .bind(&values)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// OpenQASM 3 text (`stdgates.inc` names, registers `q` and `c`).
    fn to_qasm3(&self) -> PyResult<String> {
        qcore_qasm::to_qasm3(&self.inner).map_err(value_error)
    }
}

/// Parses OpenQASM 3 in Q-Core's subset, e.g. the output of `qiskit.qasm3.dumps`.
#[pyfunction]
fn from_qasm3(text: &str) -> PyResult<PyCircuit> {
    qcore_qasm::parse(text)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Execution switches shared by `statevector` and `expectation`.
///
/// `fuse` merges consecutive single-qubit gates; with it, `fuse_two_qubit` also merges
/// gates on the same pair of qubits; `parallel` allows multi-threaded kernels on large
/// registers (thread count via `RAYON_NUM_THREADS`); `simd` allows the AVX2 build of
/// the arithmetic loops; `block_qubits` sets the cache-blocking chunk size; `remap`
/// lets blocking move high qubits into the chunk with swap passes on large registers
/// (results are bit-identical for every value of `simd`, `block_qubits` and `remap`).
#[derive(Clone, Copy)]
struct Switches {
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    /// `None`: the default chunk size; `Some(0)`: no cache blocking.
    block_qubits: Option<usize>,
    remap: bool,
}

fn sim_options(s: Switches) -> SimOptions {
    SimOptions {
        fuse: s.fuse,
        fuse_two_qubit: s.fuse_two_qubit,
        parallel_min_qubits: if s.parallel {
            SimOptions::default().parallel_min_qubits
        } else {
            usize::MAX
        },
        simd: s.simd,
        block_qubits: s.block_qubits.unwrap_or(SimOptions::default().block_qubits),
        remap_min_qubits: if s.remap {
            SimOptions::default().remap_min_qubits
        } else {
            usize::MAX
        },
        ..SimOptions::default()
    }
}

fn simulate(circuit: &PyCircuit, s: Switches) -> PyResult<StateVector> {
    StateVector::from_circuit_with(&circuit.inner, sim_options(s)).map_err(value_error)
}

/// A row-major `dim × dim` matrix as a 2-D NumPy array.
fn square<'py>(py: Python<'py>, m: &[Complex64]) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    // `m` has 4^n entries, so its square root is exact.
    let dim = 1usize << (m.len().trailing_zeros() / 2);
    PyArray1::from_slice(py, m).reshape([dim, dim])
}

/// Density matrix of a bound circuit without measurements (resets are channels), as a
/// `(2**n, 2**n)` `complex128` array: `rho[r, c]` with qubit 0 = bit 0 of `r` and
/// `c`. With `noise`, every gate error is applied exactly as a channel (no
/// trajectories); readout errors do not change ρ. At most 14 qubits (4 GiB).
#[pyfunction]
#[pyo3(signature = (circuit, noise = None, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn density_matrix<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    noise: Option<&PyNoiseModel>,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    let mut dm =
        DensityMatrix::from_circuit_with(&circuit.inner, noise.map(|n| &n.inner), sim_options(s))
            .map_err(value_error)?;
    square(py, dm.matrix())
}

/// `outcome_average`'s result: the averaged ρ, the register probabilities, and the
/// probability mass dropped inside `while_loop` branches.
type OutcomeAverage<'py> = (Bound<'py, PyArray2<Complex64>>, BTreeMap<String, f64>, f64);

/// The exact output of a bound circuit with measurements, control flow and optional
/// `noise`, without sampling: `(rho, probabilities, dropped)`, where `rho` is the
/// density matrix averaged over every outcome (`(2**n, 2**n)` `complex128`, as
/// `density_matrix`), `probabilities` maps each final classical register (a bitstring,
/// highest clbit first, as `run`'s counts) to its probability, and `dropped` is the
/// total probability of paths dropped inside `while_loop` (0.0 without `while_loop`).
/// Gate errors act as channels and readout errors as branches. Walks every outcome
/// path: at most 14 qubits and `max_branches` paths (default 65 536), else `ValueError`.
#[pyfunction]
#[pyo3(signature = (circuit, noise = None, max_branches = None))]
fn outcome_average<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    noise: Option<&PyNoiseModel>,
    max_branches: Option<usize>,
) -> PyResult<OutcomeAverage<'py>> {
    let avg = DensityMatrix::outcome_average_with_limit(
        &circuit.inner,
        noise.map(|n| &n.inner),
        SimOptions::default(),
        max_branches.unwrap_or(DensityMatrix::DEFAULT_MAX_BRANCHES),
    )
    .map_err(value_error)?;
    let probabilities = avg
        .registers
        .iter()
        .map(|(bits, p)| {
            (
                bits.iter()
                    .rev()
                    .map(|&b| if b { '1' } else { '0' })
                    .collect(),
                *p,
            )
        })
        .collect();
    let mut rho = avg.rho;
    Ok((square(py, rho.matrix())?, probabilities, avg.dropped))
}

/// Final state vector of a bound circuit without measurements (qubit 0 = bit 0 of the
/// index), shape `(2**num_qubits,)`.
#[pyfunction]
#[pyo3(signature = (circuit, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn statevector<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    Ok(PyArray1::from_slice(py, simulate(circuit, s)?.amplitudes()))
}

/// MPS truncation options from Python's keyword arguments (Aer's defaults when unset).
fn mps_options(max_bond: Option<usize>, truncation_threshold: Option<f64>) -> MpsOptions {
    let default = MpsOptions::default();
    MpsOptions {
        max_bond,
        truncation_threshold: truncation_threshold.unwrap_or(default.truncation_threshold),
        ..default
    }
}

/// Rejects MPS-only keyword arguments for other methods, so they never pass silently.
fn check_mps_only(
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<()> {
    if method != "mps" && (max_bond.is_some() || truncation_threshold.is_some()) {
        return Err(PyValueError::new_err(
            "max_bond and truncation_threshold apply only to method=\"mps\"",
        ));
    }
    Ok(())
}

fn mps_backend(
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> MpsBackend {
    let b = MpsBackend::default().with_options(mps_options(max_bond, truncation_threshold));
    match noise {
        Some(n) => b.with_noise(n.inner.clone()),
        None => b,
    }
}

/// A truncation report as a dict with the fields of `qcore_sim::TruncationReport`.
fn report_dict<'py>(py: Python<'py>, r: &TruncationReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("discarded_weight", r.discarded_weight)?;
    d.set_item("fidelity_lower_bound", r.fidelity_lower_bound)?;
    d.set_item("max_bond", r.max_bond)?;
    d.set_item("truncations", r.truncations)?;
    Ok(d)
}

/// The backend `method` names, with `noise` attached.
fn backend_for(
    method: &str,
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<Box<dyn Backend>> {
    check_mps_only(method, max_bond, truncation_threshold)?;
    Ok(match method {
        "mps" => Box::new(mps_backend(noise, max_bond, truncation_threshold)),
        "statevector" => {
            let b = StateVectorBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        "stabilizer" => {
            let b = StabilizerBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        "density_matrix" => {
            let b = DensityMatrixBackend::default();
            Box::new(match noise {
                Some(n) => b.with_noise(n.inner.clone()),
                None => b,
            })
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method {other:?}: use \"statevector\", \"stabilizer\", \"mps\" or \"density_matrix\""
            )))
        }
    })
}

/// Samples `shots` runs; keys are bitstrings with the highest clbit first. With
/// `noise`, each shot samples its gate and readout errors (quantum trajectories).
/// `method` is `"statevector"` (any circuit, up to 24 qubits), `"stabilizer"`
/// (Clifford circuits, up to 10 000 qubits; Pauli and readout noise only), `"mps"`
/// (any circuit, up to 1024 qubits, fast while entanglement stays low; `max_bond` and
/// `truncation_threshold` set its truncation, see `run_mps`), `"density_matrix"`
/// (any circuit, up to 12 qubits; gate errors applied exactly as channels, terminal
/// measurements sampled once from ρ) or `"auto"` (the stabilizer, the state vector or
/// MPS, chosen from the circuit and the noise, see `run_auto`; never the density
/// matrix).
///
/// With `memory=True` it returns `(counts, bits)` instead: the same counts, and every
/// shot's register as a `(shots, num_clbits)` `uint8` array whose row `s` is shot `s`
/// in the order it was drawn and whose column `i` is clbit `i` (not reversed as in the
/// keys). A clbit no measurement wrote reads 0. The shots are the ones the counts tally,
/// so the same seed gives the same counts with or without `memory`.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, memory = false))]
#[allow(clippy::too_many_arguments)] // mirrors the Python keyword arguments
fn run<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    memory: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if !memory {
        let counts = if method == "auto" {
            check_mps_only(method, max_bond, truncation_threshold)?;
            run_auto(circuit, shots, seed, noise)?.0
        } else {
            let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
            let counts = qcore_rt::run_on(backend.as_ref(), &circuit.inner, shots, seed)
                .map_err(value_error)?;
            counts_dict(&counts)
        };
        return Ok(counts.into_pyobject(py)?.into_any());
    }
    let mem = if method == "auto" {
        check_mps_only(method, max_bond, truncation_threshold)?;
        qcore_rt::run_auto_memory(&circuit.inner, shots, seed, noise.map(|n| &n.inner))
            .map_err(value_error)?
            .memory
    } else {
        let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
        qcore_rt::run_memory_on(backend.as_ref(), &circuit.inner, shots, seed)
            .map_err(value_error)?
    };
    let bits: Vec<u8> = mem.as_slice().iter().map(|&b| u8::from(b)).collect();
    let bits = bits
        .into_pyarray(py)
        .reshape([mem.shots(), mem.num_clbits()])?;
    Ok((counts_dict(&mem.counts()), bits)
        .into_pyobject(py)?
        .into_any())
}

fn counts_dict(counts: &qcore_rt::Counts) -> BTreeMap<String, usize> {
    counts.iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

/// As `run(..., method="auto")`, and also returns the method that produced the counts
/// (`"stabilizer"`, `"statevector"` or `"mps"`). Running with that method and the same
/// seed and noise gives the same counts.
///
/// The choice: the stabilizer when every gate is Clifford and the noise has no Kraus
/// channel; the state vector up to 20 qubits; up to 24 qubits, MPS with its bond
/// dimension capped at `2 ** (n // 2 - 5)`, or the state vector if the cap is reached
/// (with gate noise, a cap first reached after the first shot is raised to 1.5 times
/// its value instead, as long as the shots stay cheaper than the state vector); above 24
/// qubits, MPS. A later Q-Core version may choose differently.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None))]
fn run_auto(
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
) -> PyResult<(BTreeMap<String, usize>, &'static str)> {
    let r = qcore_rt::run_auto(&circuit.inner, shots, seed, noise.map(|n| &n.inner))
        .map_err(value_error)?;
    let counts = r.counts.iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Ok((counts, r.method.as_str()))
}

/// As `run(..., method="mps")`, and also returns how much truncation the run needed:
/// a dict with `discarded_weight` (summed over cuts), `fidelity_lower_bound`,
/// `max_bond` (largest bond dimension reached) and `truncations` (cuts that dropped
/// anything), each the worst over the shots.
///
/// Truncation follows Aer: after each split, singular values are dropped while their
/// squared sum stays within `truncation_threshold` (default 1e-16) of the split's
/// weight, then at most `max_bond` (default: no cap) are kept.
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None, max_bond = None, truncation_threshold = None))]
fn run_mps<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
) -> PyResult<(BTreeMap<String, usize>, Bound<'py, PyDict>)> {
    let backend = mps_backend(noise, max_bond, truncation_threshold);
    let (counts, report) =
        qcore_rt::run_mps(&backend, &circuit.inner, shots, seed).map_err(value_error)?;
    let counts = counts.iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Ok((counts, report_dict(py, &report)?))
}

/// Gate and readout errors for `run(..., noise=model)` and `Session(..., noise=model)`.
///
/// Every `add_*` call adds an error, as Aer's `add_all_qubit_quantum_error` /
/// `add_quantum_error`: without `gates` to every unitary gate with as many qubits as the
/// error (`cx`, `cz`, `swap`, `cp` for two; `mcphase`, a multi-controlled phase, for
/// three or more), with `gates` (Aer's names, e.g. `["h", "rz"]`, plus `"measure"`,
/// `"reset"` and `"delay"`) to those, and with `qubits` only where the op acts on exactly
/// those qubits, in order. A `delay` takes errors only when named, and thermal
/// relaxation over its duration from `add_delay_relaxation`. Errors on the same op compose in call order; errors with `qubits`
/// replace, on those qubits, the errors without. An error on `measure` acts before the
/// measurement. Ideal errors are ignored, as in Aer. Labels follow Qiskit: the rightmost
/// character acts on the gate's first qubit. A readout error flips measured bits, on
/// every qubit or on the qubits given.
#[pyclass(name = "NoiseModel", module = "qcore")]
#[derive(Clone, Default)]
struct PyNoiseModel {
    inner: NoiseModel,
}

impl PyNoiseModel {
    /// Adds `error` as a rule (no `gates`: every gate of its size; no `qubits`: any
    /// qubits), so calls compose in call order as in Aer.
    fn add(
        &mut self,
        error: QuantumError,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let names: Vec<&str> = gates.iter().flatten().map(String::as_str).collect();
        self.inner = self
            .inner
            .clone()
            .with_gate_error(error, &names, qubits.as_deref())
            .map_err(value_error)?;
        Ok(())
    }
}

/// A Kraus operator from nested rows (2×2 or 4×4).
fn kraus_matrix<const N: usize>(rows: &[Vec<Complex64>]) -> PyResult<[[Complex64; N]; N]> {
    let mut m = [[Complex64::new(0.0, 0.0); N]; N];
    if rows.len() != N || rows.iter().any(|r| r.len() != N) {
        return Err(PyValueError::new_err(
            "Kraus operators must all be 2x2 or all 4x4",
        ));
    }
    for (r, row) in rows.iter().enumerate() {
        m[r].copy_from_slice(row);
    }
    Ok(m)
}

#[pymethods]
impl PyNoiseModel {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Depolarizing error with probability `p` (Qiskit's convention) on `num_qubits`
    /// (1 to 8) qubits, after every gate of that size or the `gates` / `qubits` named.
    #[pyo3(signature = (p, num_qubits = 1, gates = None, qubits = None))]
    fn add_depolarizing(
        &mut self,
        p: f64,
        num_qubits: usize,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let c = PauliChannel::depolarizing(num_qubits, p).map_err(value_error)?;
        self.add(c.into(), gates, qubits)
    }

    /// Pauli error from `[(label, probability), ...]` (e.g. `[("X", 0.01), ("Z", 0.02)]`)
    /// after every gate on as many qubits as the labels have characters, or after the
    /// `gates` / `qubits` a rule names.
    #[pyo3(signature = (terms, gates = None, qubits = None))]
    fn add_pauli(
        &mut self,
        terms: Vec<(String, f64)>,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, p)| (l.as_str(), *p)).collect();
        let c = PauliChannel::new(&refs).map_err(value_error)?;
        self.add(c.into(), gates, qubits)
    }

    /// Amplitude damping (T1 decay) with probability `gamma` after every one-qubit gate,
    /// or after the `gates` / `qubits` a rule names.
    #[pyo3(signature = (gamma, gates = None, qubits = None))]
    fn add_amplitude_damping(
        &mut self,
        gamma: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::amplitude_damping(gamma).map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// Phase damping (pure dephasing) with parameter `lam` after every one-qubit gate, or
    /// after the `gates` / `qubits` a rule names.
    #[pyo3(signature = (lam, gates = None, qubits = None))]
    fn add_phase_damping(
        &mut self,
        lam: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::phase_damping(lam).map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// Thermal relaxation over `time` with times `t1`, `t2` (same unit, `t2 <= 2*t1`)
    /// towards an excited-state population `excited_state_population`, after every
    /// one-qubit gate or the `gates` / `qubits` a rule names, as Qiskit's
    /// `thermal_relaxation_error`.
    #[pyo3(signature = (t1, t2, time, excited_state_population = 0.0, gates = None, qubits = None))]
    fn add_thermal_relaxation(
        &mut self,
        t1: f64,
        t2: f64,
        time: f64,
        excited_state_population: f64,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let k = KrausChannel::thermal_relaxation_with_excited_population(
            t1,
            t2,
            time,
            excited_state_population,
        )
        .map_err(value_error)?;
        self.add(k.into(), gates, qubits)
    }

    /// A Kraus channel from its operators: 2×2 for a one-qubit error, 4×4 for a
    /// two-qubit one (index `x0 + 2*x1`, `x0` the gate's first qubit, as Qiskit's
    /// `kraus_error`). Without `gates` / `qubits`, a one-qubit channel follows every
    /// one-qubit gate and a two-qubit channel every two-qubit gate.
    #[pyo3(signature = (ops, gates = None, qubits = None))]
    fn add_kraus(
        &mut self,
        ops: Vec<Vec<Vec<Complex64>>>,
        gates: Option<Vec<String>>,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let error: QuantumError = match ops.first().map(Vec::len) {
            Some(2) => KrausChannel::new(
                ops.iter()
                    .map(|k| kraus_matrix::<2>(k))
                    .collect::<PyResult<_>>()?,
            )
            .map_err(value_error)?
            .into(),
            Some(4) => TwoQubitKrausChannel::new(
                ops.iter()
                    .map(|k| kraus_matrix::<4>(k))
                    .collect::<PyResult<_>>()?,
            )
            .map_err(value_error)?
            .into(),
            _ => {
                return Err(PyValueError::new_err(
                    "Kraus operators must all be 2x2 or all 4x4",
                ))
            }
        };
        self.add(error, gates, qubits)
    }

    /// Thermal relaxation after every `delay` on `qubits` (all qubits when `None`) over
    /// the delay's duration, with `t1`, `t2` in seconds (`t2 <= 2*t1`), as Aer's
    /// `RelaxationNoisePass` on `Delay` (what `NoiseModel.from_backend` installs). It
    /// acts after the errors added with `gates=["delay"]`; a later call replaces an
    /// earlier one on the qubits they share. Delays in `dt` need `set_dt`.
    #[pyo3(signature = (t1, t2, excited_state_population = 0.0, qubits = None))]
    fn add_delay_relaxation(
        &mut self,
        t1: f64,
        t2: f64,
        excited_state_population: f64,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        self.inner = self
            .inner
            .clone()
            .with_delay_relaxation(t1, t2, excited_state_population, qubits.as_deref())
            .map_err(value_error)?;
        Ok(())
    }

    /// The duration of one `dt` sample in seconds, for delays measured in `dt`.
    fn set_dt(&mut self, dt: f64) -> PyResult<()> {
        self.inner = self.inner.clone().with_dt(dt).map_err(value_error)?;
        Ok(())
    }

    /// Readout error: a true 0 is recorded as 1 with `p1_given_0`, a true 1 as 0 with
    /// `p0_given_1`. Without `qubits` on every qubit (replacing an earlier all-qubit
    /// error); with `qubits=[q]` on qubit `q` only, replacing the all-qubit error there,
    /// as Aer's `add_readout_error(e, [q])`. Correlated (multi-qubit) readout errors are
    /// not supported.
    #[pyo3(signature = (p1_given_0, p0_given_1, qubits = None))]
    fn add_readout(
        &mut self,
        p1_given_0: f64,
        p0_given_1: f64,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let error = ReadoutError::new(p1_given_0, p0_given_1).map_err(value_error)?;
        self.inner = match qubits.as_deref() {
            None => self.inner.clone().with_readout_error(error),
            Some(&[q]) => self.inner.clone().with_readout_error_on(q, error),
            Some(qs) => {
                return Err(PyValueError::new_err(format!(
                    "readout error qubits {qs:?}: give one qubit (correlated readout errors are not supported)"
                )))
            }
        };
        Ok(())
    }
}

/// One observable term from Python: a dense `(label, coeff)` pair or a sparse
/// `(letters, qubits, coeff)` triple.
#[derive(FromPyObject)]
enum PyTerm {
    Sparse(String, Vec<i64>, f64),
    Dense(String, f64),
}

/// The terms as dense `(label, coeff)` pairs on `num_qubits` qubits: dense labels pass
/// through unchanged (their checks come later), sparse terms are expanded with
/// `qcore_ir::sparse_label`.
fn dense_terms(num_qubits: usize, terms: Vec<PyTerm>) -> PyResult<Vec<(String, f64)>> {
    terms
        .into_iter()
        .map(|term| match term {
            PyTerm::Dense(label, coeff) => Ok((label, coeff)),
            PyTerm::Sparse(letters, qubits, coeff) => {
                let qubits = qubits
                    .into_iter()
                    .map(|q| {
                        usize::try_from(q).map_err(|_| {
                            PyValueError::new_err(format!(
                                "qubit {q} in a sparse Pauli term is negative"
                            ))
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                qcore_ir::sparse_label(num_qubits, &letters, &qubits)
                    .map(|label| (label, coeff))
                    .map_err(value_error)
            }
        })
        .collect()
}

fn observable(num_qubits: usize, terms: Vec<PyTerm>) -> PyResult<Observable> {
    let terms = dense_terms(num_qubits, terms)?;
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    Observable::from_labels(&refs).map_err(value_error)
}

/// Exact `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense `(label, coeff)` or
/// sparse `(letters, qubits, coeff)`.
#[pyfunction]
#[pyo3(signature = (circuit, terms, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn expectation(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<f64> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let s = Switches {
        fuse,
        fuse_two_qubit,
        parallel,
        simd,
        block_qubits,
        remap,
    };
    simulate(circuit, s)?.expectation(&obs).map_err(value_error)
}

fn estimate_options(allocation: &str, grouping: &str) -> PyResult<qcore_rt::EstimateOptions> {
    Ok(qcore_rt::EstimateOptions {
        allocation: match allocation {
            "equal" => qcore_rt::Allocation::Equal,
            "weighted" => qcore_rt::Allocation::Weighted,
            "variance" => qcore_rt::Allocation::Variance,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown allocation {other:?}; expected \"equal\", \"weighted\" or \"variance\""
                )))
            }
        },
        grouping: match grouping {
            "term_order" => qcore_rt::Grouping::TermOrder,
            "largest_first" => qcore_rt::Grouping::LargestFirst,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown grouping {other:?}; expected \"term_order\" or \"largest_first\""
                )))
            }
        },
    })
}

/// Shot-based estimate of `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli`, the terms dense
/// `(label, coeff)` or sparse `(letters, qubits, coeff)`.
///
/// The terms are split into qubit-wise commuting groups (greedy, in term order, or by
/// decreasing `|coeff|` with `grouping="largest_first"`); each group runs the circuit
/// followed by a basis change (`h` for X, `sdg` then `h` for Y) and a measurement of
/// its qubits. With `allocation="equal"` (the default) every group runs `shots` shots.
/// With `"weighted"` or `"variance"`, `shots` is the total, at least 2 per group, split
/// in proportion to each group's `Σ |coeff|` or to its standard deviation from a pilot
/// round (a tenth of the shots, at least 2 per group). Returns a dict with `value`,
/// `std_error` (from the per-group sample variances), `groups`, `shots` (as given) and
/// `group_shots` (the shots each group ran). With `noise`, the basis-change gates get
/// gate errors and the measured bits readout errors. `method`, `max_bond` and
/// `truncation_threshold` are as in `run`. The circuit must have no measurement or
/// reset; `shots` must be at least 2.
#[pyfunction]
#[pyo3(signature = (circuit, terms, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, allocation = "equal", grouping = "term_order"))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn estimate<'py>(
    py: Python<'py>,
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    allocation: &str,
    grouping: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let options = estimate_options(allocation, grouping)?;
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
    let e = qcore_rt::estimate_with_options(
        backend.as_ref(),
        &circuit.inner,
        &obs,
        shots,
        seed,
        options,
    )
    .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("value", e.value)?;
    d.set_item("std_error", e.std_error)?;
    d.set_item("groups", e.groups)?;
    d.set_item("shots", e.shots)?;
    d.set_item("group_shots", e.group_shots)?;
    Ok(d)
}

/// Exact `⟨O⟩` and its gradient with respect to the circuit's parameters by adjoint
/// differentiation, returning `(value, gradient)`.
///
/// Parameter `i` takes `values[i]` (`len(values)` must equal `circuit.num_params`); a
/// parameter used nowhere gets 0. `terms` are dense `(label, coeff)` or sparse
/// `(letters, qubits, coeff)`, as in `expectation`. The circuit must have no
/// measurement, reset or control flow.
#[pyfunction]
fn gradient(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
) -> PyResult<(f64, Vec<f64>)> {
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let g = qcore_rt::gradient(&circuit.inner, &obs, &values).map_err(value_error)?;
    Ok((g.value, g.gradient))
}

/// Shot-based gradient of `⟨O⟩` by the parameter-shift rule, returning
/// `(gradient, std_errors)`.
///
/// Each occurrence `θ_j = coeff_j · values[i]` of a parameter in `circuit` is shifted by
/// `±π/2` and estimated with `shots` shots, adding `coeff_j · (E₊ − E₋) / 2` to
/// component `i`. The seeds of the runs come from one seeded stream (from `seed`) in
/// occurrence order (`+` before `−`), so the same seed and options give the same
/// gradient. Cost: `2 × occurrences` estimates, each measuring every qubit-wise
/// commuting group of the observable. `terms`, `noise`, `method`, `max_bond`,
/// `truncation_threshold`, `allocation` and `grouping` are as in `estimate`; the circuit
/// must have no measurement, reset or control flow.
#[pyfunction]
#[pyo3(signature = (circuit, terms, values, shots, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None, allocation = "equal", grouping = "term_order"))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn parameter_shift(
    circuit: &PyCircuit,
    terms: Vec<PyTerm>,
    values: Vec<f64>,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
    max_bond: Option<usize>,
    truncation_threshold: Option<f64>,
    allocation: &str,
    grouping: &str,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let options = estimate_options(allocation, grouping)?;
    let obs = observable(circuit.inner.num_qubits(), terms)?;
    let backend = backend_for(method, noise, max_bond, truncation_threshold)?;
    let g = qcore_rt::parameter_shift(
        backend.as_ref(),
        &circuit.inner,
        &obs,
        &values,
        shots,
        seed,
        options,
    )
    .map_err(value_error)?;
    Ok((g.gradient, g.std_errors))
}

/// The outcome of `minimize`: `x` (a NumPy array), `value`, `iterations`,
/// `evaluations`, `converged`, `reason` and `history`.
#[pyclass(name = "OptimizeResult", module = "qcore", frozen)]
struct PyOptimizeResult {
    x: Vec<f64>,
    /// The cost at `x`.
    #[pyo3(get)]
    value: f64,
    /// Steps taken.
    #[pyo3(get)]
    iterations: usize,
    /// Calls of the cost function.
    #[pyo3(get)]
    evaluations: usize,
    /// `True` when the run stopped on a tolerance (never for SPSA).
    #[pyo3(get)]
    converged: bool,
    /// `"gradient_tolerance"`, `"value_tolerance"` or `"max_iterations"`.
    #[pyo3(get)]
    reason: &'static str,
    history: Vec<(usize, f64, Option<f64>)>,
}

#[pymethods]
impl PyOptimizeResult {
    /// The final parameters, as a one-dimensional `float64` array.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.x)
    }

    /// One `(iteration, value, gradient_norm)` per iteration, the start included;
    /// `gradient_norm` is the max-norm of the gradient, `None` for SPSA.
    #[getter]
    fn history(&self) -> Vec<(usize, f64, Option<f64>)> {
        self.history.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizeResult(value={}, iterations={}, evaluations={}, converged={}, reason={:?})",
            self.value, self.iterations, self.evaluations, self.converged, self.reason
        )
    }
}

fn option_number(key: &str, v: &Bound<'_, PyAny>) -> PyResult<f64> {
    v.extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("option `{key}` must be a number")))
}

fn option_count(key: &str, v: &Bound<'_, PyAny>) -> PyResult<usize> {
    v.extract::<usize>().map_err(|_| {
        PyValueError::new_err(format!("option `{key}` must be a non-negative integer"))
    })
}

enum AnyOptimizer {
    GradientDescent(GradientDescent),
    Adam(Adam),
    Lbfgs(Lbfgs),
    Spsa(Spsa),
}

fn optimizer_for(method: &str, options: Option<&Bound<'_, PyDict>>) -> PyResult<AnyOptimizer> {
    let unknown = |key: &str, names: &str| {
        PyValueError::new_err(format!(
            "unknown option `{key}` for method \"{method}\"; expected one of {names}"
        ))
    };
    let items: Vec<(String, Bound<'_, PyAny>)> = match options {
        Some(d) => d
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v)))
            .collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    match method {
        "gradient_descent" => {
            let mut o = GradientDescent::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "momentum" => o.momentum = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, momentum, max_iterations, gradient_tolerance, value_tolerance",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::GradientDescent(o))
        }
        "adam" => {
            let mut o = Adam::default();
            for (k, v) in &items {
                match k.as_str() {
                    "learning_rate" => o.learning_rate = option_number(k, v)?,
                    "beta1" => o.beta1 = option_number(k, v)?,
                    "beta2" => o.beta2 = option_number(k, v)?,
                    "epsilon" => o.epsilon = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    _ => {
                        return Err(unknown(
                            k,
                            "learning_rate, beta1, beta2, epsilon, max_iterations, gradient_tolerance, value_tolerance",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Adam(o))
        }
        "lbfgs" => {
            let mut o = Lbfgs::default();
            for (k, v) in &items {
                match k.as_str() {
                    "memory" => o.memory = option_count(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "gradient_tolerance" => o.gradient_tolerance = option_number(k, v)?,
                    "value_tolerance" => o.value_tolerance = option_number(k, v)?,
                    "max_line_search_steps" => o.max_line_search_steps = option_count(k, v)?,
                    _ => {
                        return Err(unknown(
                            k,
                            "memory, max_iterations, gradient_tolerance, value_tolerance, max_line_search_steps",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Lbfgs(o))
        }
        "spsa" => {
            let mut o = Spsa::default();
            for (k, v) in &items {
                match k.as_str() {
                    "a" => o.a = option_number(k, v)?,
                    "c" => o.c = option_number(k, v)?,
                    "big_a" => o.big_a = option_number(k, v)?,
                    "alpha" => o.alpha = option_number(k, v)?,
                    "gamma" => o.gamma = option_number(k, v)?,
                    "max_iterations" => o.max_iterations = option_count(k, v)?,
                    "seed" => {
                        o.seed = v.extract::<u64>().map_err(|_| {
                            PyValueError::new_err("option `seed` must be a non-negative integer")
                        })?
                    }
                    _ => {
                        return Err(unknown(
                            k,
                            "a, c, big_a, alpha, gamma, max_iterations, seed",
                        ))
                    }
                }
            }
            Ok(AnyOptimizer::Spsa(o))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown method \"{other}\"; expected \"gradient_descent\", \"adam\", \"lbfgs\" or \"spsa\""
        ))),
    }
}

/// Minimizes `fun` from `x0` and returns an `OptimizeResult`.
///
/// `fun(x)` takes a list of floats and returns a float, or with `jac=True` a
/// `(value, gradient)` pair, so `lambda x: qcore.gradient(circuit, terms, x)` is a valid
/// `fun`. `method` is `"gradient_descent"` (with `momentum`), `"adam"`, `"lbfgs"` or
/// `"spsa"`; `jac` defaults to `True` for every method but `"spsa"`, which never reads a
/// gradient. The options are the keyword names of the method (`learning_rate`,
/// `momentum`, `beta1`, `beta2`, `epsilon`, `memory`, `max_line_search_steps`, `a`, `c`,
/// `big_a`, `alpha`, `gamma`, `seed`, and for all `max_iterations`, `gradient_tolerance`
/// and `value_tolerance` except SPSA's); an unknown method or option is a `ValueError`,
/// and an exception in `fun` propagates unchanged. A run is deterministic: the same
/// `fun`, `x0` and options give the same result, and SPSA's only randomness is `seed`.
#[pyfunction]
#[pyo3(signature = (fun, x0, method = "lbfgs", jac = None, **options))]
fn minimize(
    fun: &Bound<'_, PyAny>,
    x0: Vec<f64>,
    method: &str,
    jac: Option<bool>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyOptimizeResult> {
    let py = fun.py();
    let optimizer = optimizer_for(method, options)?;
    let jac = jac.unwrap_or(method != "spsa");
    let mut cost = |x: &[f64]| -> PyResult<Evaluation> {
        let out = fun.call1((PyList::new(py, x)?,))?;
        if jac {
            let (value, gradient): (f64, Vec<f64>) = out.extract().map_err(|_| {
                PyValueError::new_err("with jac=True, fun must return (value, gradient)")
            })?;
            Ok(Evaluation::with_gradient(value, gradient))
        } else {
            let value: f64 = out
                .extract()
                .map_err(|_| PyValueError::new_err("with jac=False, fun must return a float"))?;
            Ok(Evaluation::value_only(value))
        }
    };
    let result = match &optimizer {
        AnyOptimizer::GradientDescent(o) => o.minimize(&mut cost, &x0),
        AnyOptimizer::Adam(o) => o.minimize(&mut cost, &x0),
        AnyOptimizer::Lbfgs(o) => o.minimize(&mut cost, &x0),
        AnyOptimizer::Spsa(o) => o.minimize(&mut cost, &x0),
    }
    .map_err(|e| match e {
        OptimizeError::Cost(e) => e,
        other => PyValueError::new_err(other.to_string()),
    })?;
    Ok(PyOptimizeResult {
        x: result.x,
        value: result.value,
        iterations: result.iterations,
        evaluations: result.evaluations,
        converged: result.converged,
        reason: match result.reason {
            StopReason::GradientTolerance => "gradient_tolerance",
            StopReason::ValueTolerance => "value_tolerance",
            StopReason::MaxIterations => "max_iterations",
        },
        history: result
            .history
            .into_iter()
            .map(|s| (s.iteration, s.value, s.gradient_norm))
            .collect(),
    })
}

/// Trotter circuit for `e^{-i H time}` on `num_qubits` qubits with `steps` steps of
/// `order` (1 for Lie–Trotter, 2 for second-order Suzuki).
///
/// `terms` are dense `(label, coeff)` or sparse `(letters, qubits, coeff)`, as in
/// `expectation`, taken in order; `time` is a float or a `Param`. Identity terms are
/// left out, so the state equals Qiskit's `PauliEvolutionGate` times `e^{+i c_I t}`.
#[pyfunction]
#[pyo3(signature = (terms, num_qubits, time, steps = 1, order = 1))]
fn trotter(
    terms: Vec<PyTerm>,
    num_qubits: usize,
    time: &Bound<'_, PyAny>,
    steps: usize,
    order: usize,
) -> PyResult<PyCircuit> {
    let obs = observable(num_qubits, terms)?;
    if obs.num_qubits() != num_qubits {
        return Err(PyValueError::new_err(format!(
            "observable has {} qubits, expected {num_qubits}",
            obs.num_qubits()
        )));
    }
    let time = to_angle(time)?;
    let order = match order {
        1 => qcore_algo::TrotterOrder::First,
        2 => qcore_algo::TrotterOrder::Second,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown Trotter order {other}; expected 1 or 2"
            )))
        }
    };
    qcore_algo::trotter(&obs, time, steps, order)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Controlled form of `circuit` with one extra control qubit: control is qubit 0 and
/// circuit qubit `q` becomes qubit `q + 1` (as Qiskit's `QuantumCircuit.control()`).
///
/// Parametric angles stay parametric; measurements, resets and control flow raise
/// `ValueError`.
#[pyfunction]
fn controlled(circuit: &PyCircuit) -> PyResult<PyCircuit> {
    qcore_algo::controlled(&circuit.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Quantum phase-estimation circuit for `unitary` with `num_evaluation` evaluation
/// qubits.
///
/// Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
/// with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
/// measurement included. Uses Qiskit's bit order (evaluation qubit 0 is the most
/// significant bit of the phase, so count keys equal Qiskit's); decode an outcome with
/// `phase_from_bits`.
#[pyfunction]
fn phase_estimation(num_evaluation: usize, unitary: &PyCircuit) -> PyResult<PyCircuit> {
    qcore_algo::phase_estimation(num_evaluation, &unitary.inner)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Quantum phase-estimation circuit with caller-supplied powers `powers[j] = U^{2^j}`.
///
/// Evaluation qubits come first (`0..num_evaluation`), followed by the target register,
/// with `num_evaluation` classical bits (clbit `j` for evaluation qubit `j`) and no
/// measurement included. Uses Qiskit's bit order (count keys equal Qiskit's); decode an
/// outcome with `phase_from_bits`.
#[pyfunction]
fn phase_estimation_powers(
    num_evaluation: usize,
    powers: Vec<PyRef<'_, PyCircuit>>,
) -> PyResult<PyCircuit> {
    let powers: Vec<Circuit> = powers.iter().map(|c| c.inner.clone()).collect();
    qcore_algo::phase_estimation_powers(num_evaluation, &powers)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// Decodes an evaluation register value `bits` into the phase `k / 2**num_evaluation`.
///
/// `bits` is the evaluation register value (bit `j` is clbit `j`, i.e. evaluation
/// qubit `j`), in Qiskit's bit order: for example `int("110", 2)` gives `0.375` for 3
/// evaluation qubits.
#[pyfunction]
fn phase_from_bits(bits: u64, num_evaluation: usize) -> PyResult<f64> {
    qcore_algo::phase_from_bits(bits, num_evaluation).map_err(value_error)
}

/// QAOA MaxCut ansatz; parameters are `[γ_0..γ_{p-1}, β_0..β_{p-1}]`.
#[pyfunction]
fn qaoa_maxcut(n: usize, edges: Vec<(usize, usize, f64)>, reps: usize) -> PyResult<PyCircuit> {
    qcore_algo::qaoa_maxcut(n, &edges, reps)
        .map(|inner| PyCircuit { inner })
        .map_err(value_error)
}

/// The cut-value observable `Σ w/2 (I − Z_i Z_j)` as `(label, coeff)` pairs.
#[pyfunction]
fn maxcut_observable(n: usize, edges: Vec<(usize, usize, f64)>) -> PyResult<Vec<(String, f64)>> {
    let obs = qcore_algo::maxcut_observable(n, &edges).map_err(value_error)?;
    Ok(obs.terms().iter().map(|(c, p)| (p.label(), *c)).collect())
}

/// A live quantum state driven step by step (for games and interactive programs).
///
/// `apply(circuit)` queues a unitary circuit, or runs a circuit with measurements at
/// once and returns its classical bits; `measure` and `reset` collapse the state;
/// `probabilities`, `statevector`, `probability`, `expectation`, `expectation_values`
/// and `sample` peek without collapsing. The same `seed` and the same calls give the same outcomes.
///
/// With `noise`, the session is one noisy trajectory: every gate it runs gets the
/// model's error, and readout errors flip the bits `measure` and `apply` report (not
/// the state). Peeks show the trajectory's current state.
///
/// With `method="mps"` the state is a matrix-product state: sessions of hundreds of
/// qubits work while entanglement stays low. `expectation` and `expectation_values` take
/// observables of any width (sparse terms save writing full-width labels);
/// `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64, and
/// `truncation()` reports how far truncation (`max_bond`, `truncation_threshold`, as in
/// `run_mps`) moved the state.
///
/// With `method="density_matrix"` (at most 14 qubits) the state is the density matrix
/// ρ, the exact average over noisy trajectories: gate errors are channels and draw
/// nothing, `measure` draws an outcome and projects ρ, `reset` is a channel, peeks
/// show ρ (`expectation` is `Tr(ρO)`), `density_matrix()` returns it, and
/// `statevector()` raises `ValueError` (a mixed state has no amplitudes).
///
/// With `method="stabilizer"` (at most 10 000 qubits) the state is a stabilizer
/// tableau: `apply` raises `ValueError` for a circuit that is not Clifford (the
/// session is unchanged), and `noise` may hold Pauli and readout errors only.
/// `probability`, `expectation` and `expectation_values` are exact at any size (sparse
/// terms such as `("ZZ", [1, 2], 1.0)` save writing full-width labels);
/// `probabilities` and `statevector` need at most 30 qubits, `sample` at most 64. A
/// tableau has no global phase, so `statevector()` makes the nonzero amplitude with the
/// smallest index real and positive.
#[pyclass(name = "Session", module = "qcore")]
struct PySession {
    inner: qcore_rt::Session,
}

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (num_qubits, seed = 0, noise = None, method = "statevector", max_bond = None, truncation_threshold = None))]
    fn new(
        num_qubits: usize,
        seed: u64,
        noise: Option<&PyNoiseModel>,
        method: &str,
        max_bond: Option<usize>,
        truncation_threshold: Option<f64>,
    ) -> PyResult<Self> {
        check_mps_only(method, max_bond, truncation_threshold)?;
        let noise = noise.map(|n| n.inner.clone());
        match (method, noise) {
            ("statevector", Some(n)) => {
                qcore_rt::Session::with_noise(num_qubits, seed, SimOptions::default(), n)
            }
            ("statevector", None) => qcore_rt::Session::new(num_qubits, seed),
            ("mps", noise) => qcore_rt::Session::with_mps(
                num_qubits,
                seed,
                mps_options(max_bond, truncation_threshold),
                noise,
            ),
            ("density_matrix", noise) => qcore_rt::Session::with_density_matrix(
                num_qubits,
                seed,
                SimOptions::default(),
                noise,
            ),
            ("stabilizer", noise) => qcore_rt::Session::with_stabilizer(num_qubits, seed, noise),
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "unknown method {other:?}: use \"statevector\", \"stabilizer\", \"mps\" or \"density_matrix\""
                )))
            }
        }
        .map(|inner| PySession { inner })
        .map_err(value_error)
    }

    /// For an MPS session, how much truncation the state has needed so far (a dict as
    /// returned by `run_mps`); `None` for the other methods.
    fn truncation<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.inner.truncation().map_err(value_error)? {
            Some(r) => Ok(Some(report_dict(py, &r)?)),
            None => Ok(None),
        }
    }

    /// The number of qubits.
    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies a bound circuit on the session's qubits; returns its classical bits
    /// (`False` where nothing measured into them).
    ///
    /// With `qubits`, the circuit may be narrower than the session: its qubit `i` acts
    /// on session qubit `qubits[i]` (distinct, one per circuit qubit), and noise rules
    /// name session qubits.
    #[pyo3(signature = (circuit, qubits = None))]
    fn apply(&mut self, circuit: &PyCircuit, qubits: Option<Vec<usize>>) -> PyResult<Vec<bool>> {
        match qubits {
            None => self.inner.apply(&circuit.inner),
            Some(qubits) => self.inner.apply_on(&circuit.inner, &qubits),
        }
        .map_err(value_error)
    }

    /// Measures `qubit` (collapses the state); returns the outcome.
    fn measure(&mut self, qubit: usize) -> PyResult<bool> {
        self.inner.measure(qubit).map_err(value_error)
    }

    /// Resets `qubit` to |0⟩.
    fn reset(&mut self, qubit: usize) -> PyResult<()> {
        self.inner.reset(qubit).map_err(value_error)
    }

    /// Probability of each basis state (qubit 0 = bit 0 of the index), shape
    /// `(2**num_qubits,)`.
    fn probabilities<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = self.inner.probabilities().map_err(value_error)?;
        Ok(p.into_pyarray(py))
    }

    /// The current amplitudes (qubit 0 = bit 0 of the index), shape `(2**num_qubits,)`;
    /// `ValueError` on a density-matrix session.
    fn statevector<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
        let a = self.inner.amplitudes().map_err(value_error)?;
        Ok(PyArray1::from_slice(py, a))
    }

    /// The density matrix as a `(2**n, 2**n)` array: ρ on a density-matrix session,
    /// |ψ⟩⟨ψ| otherwise. At most 14 qubits.
    fn density_matrix<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let m = self.inner.density_matrix().map_err(value_error)?;
        square(py, m)
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability(&mut self, qubit: usize) -> PyResult<f64> {
        self.inner.probability(qubit).map_err(value_error)
    }

    /// Exact `⟨ψ|O|ψ⟩` (`Tr(ρO)` on a density matrix) with `O = Σ coeff · Pauli`, the
    /// terms dense `(label, coeff)` or sparse `(letters, qubits, coeff)`: `("ZZ", [1, 2],
    /// 1.0)` is Z on qubits 1 and 2 at any session width.
    fn expectation(&mut self, terms: Vec<PyTerm>) -> PyResult<f64> {
        let terms = dense_terms(self.inner.num_qubits(), terms)?;
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
        self.inner.expectation_labels(&refs).map_err(value_error)
    }

    /// One exact value per term, `coeff · ⟨ψ|P|ψ⟩` (`Tr(ρP)` on a density matrix), in
    /// term order: `expectation` of each term alone, so they sum to `expectation(terms)`
    /// up to rounding. An empty list gives an empty list.
    fn expectation_values(&mut self, terms: Vec<PyTerm>) -> PyResult<Vec<f64>> {
        let terms = dense_terms(self.inner.num_qubits(), terms)?;
        terms
            .iter()
            .map(|(label, coeff)| {
                self.inner
                    .expectation_labels(&[(label.as_str(), *coeff)])
                    .map_err(value_error)
            })
            .collect()
    }

    /// Draws `shots` basis-state indices, shape `(shots,)`, without collapsing the state.
    ///
    /// Signed (`int64`) so the result works directly with `np.bincount` and indexing.
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let indices = self.inner.sample(shots).map_err(value_error)?;
        let signed = indices
            .into_iter()
            .map(|i| i64::try_from(i).map_err(value_error))
            .collect::<PyResult<Vec<i64>>>()?;
        Ok(signed.into_pyarray(py))
    }
}

#[pymodule]
fn qcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCircuit>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PyNoiseModel>()?;
    m.add_class::<PyParam>()?;
    m.add_class::<PyOptimizeResult>()?;
    m.add_function(wrap_pyfunction!(statevector, m)?)?;
    m.add_function(wrap_pyfunction!(density_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(outcome_average, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_mps, m)?)?;
    m.add_function(wrap_pyfunction!(run_auto, m)?)?;
    m.add_function(wrap_pyfunction!(expectation, m)?)?;
    m.add_function(wrap_pyfunction!(estimate, m)?)?;
    m.add_function(wrap_pyfunction!(gradient, m)?)?;
    m.add_function(wrap_pyfunction!(parameter_shift, m)?)?;
    m.add_function(wrap_pyfunction!(minimize, m)?)?;
    m.add_function(wrap_pyfunction!(trotter, m)?)?;
    m.add_function(wrap_pyfunction!(controlled, m)?)?;
    m.add_function(wrap_pyfunction!(phase_estimation, m)?)?;
    m.add_function(wrap_pyfunction!(phase_estimation_powers, m)?)?;
    m.add_function(wrap_pyfunction!(phase_from_bits, m)?)?;
    m.add_function(wrap_pyfunction!(qaoa_maxcut, m)?)?;
    m.add_function(wrap_pyfunction!(maxcut_observable, m)?)?;
    m.add_function(wrap_pyfunction!(from_qasm3, m)?)?;
    Ok(())
}
