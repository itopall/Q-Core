//! Python module `qcore`: build circuits, bind parameters, simulate, sample and
//! compute expectation values from Python.
//!
//! Observables cross the boundary as lists of `(label, coefficient)` pairs with
//! Qiskit label order (rightmost character is qubit 0). Amplitudes, probabilities
//! and sampled indices come back as one-dimensional NumPy arrays (`complex128`,
//! `float64`, `int64`).

use num_complex::Complex64;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use qcore_ir::{Angle, Circuit, Gate, IrError, Observable};
use qcore_sim::{
    Backend, KrausChannel, NoiseModel, PauliChannel, ReadoutError, SimOptions, StabilizerBackend,
    StateVector, StateVectorBackend,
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
    #[pyo3(get)]
    index: usize,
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

    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    #[getter]
    fn num_clbits(&self) -> usize {
        self.inner.num_clbits()
    }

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

    fn x(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.x(q))
    }

    fn y(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.y(q))
    }

    fn z(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.z(q))
    }

    fn h(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.h(q))
    }

    fn s(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.s(q))
    }

    fn sdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Sdg, q))
    }

    fn t(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.t(q))
    }

    fn tdg(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.gate(Gate::Tdg, q))
    }

    fn rx(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rx(a, q))
    }

    fn ry(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.ry(a, q))
    }

    fn rz(&mut self, theta: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(theta)?;
        self.apply(|c| c.rz(a, q))
    }

    fn p(&mut self, lam: &Bound<'_, PyAny>, q: usize) -> PyResult<()> {
        let a = to_angle(lam)?;
        self.apply(|c| c.p(a, q))
    }

    fn cx(&mut self, control: usize, target: usize) -> PyResult<()> {
        self.apply(|c| c.cx(control, target))
    }

    fn cz(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.cz(a, b))
    }

    fn swap(&mut self, a: usize, b: usize) -> PyResult<()> {
        self.apply(|c| c.swap(a, b))
    }

    fn rzz(&mut self, theta: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(theta)?;
        self.apply(|c| c.rzz(angle, a, b))
    }

    fn cp(&mut self, lam: &Bound<'_, PyAny>, a: usize, b: usize) -> PyResult<()> {
        let angle = to_angle(lam)?;
        self.apply(|c| c.cp(angle, a, b))
    }

    fn mcz(&mut self, qubits: Vec<usize>) -> PyResult<()> {
        self.apply(|c| c.mcz(&qubits))
    }

    fn measure(&mut self, qubit: usize, clbit: usize) -> PyResult<()> {
        self.apply(|c| c.measure(qubit, clbit))
    }

    fn measure_all(&mut self) -> PyResult<()> {
        self.apply(|c| c.measure_all())
    }

    fn reset(&mut self, q: usize) -> PyResult<()> {
        self.apply(|c| c.reset(q))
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

fn simulate(circuit: &PyCircuit, s: Switches) -> PyResult<StateVector> {
    let options = SimOptions {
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
    };
    StateVector::from_circuit_with(&circuit.inner, options).map_err(value_error)
}

/// Final state vector of a bound circuit without measurements (qubit 0 = bit 0 of the index).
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

/// Samples `shots` runs; keys are bitstrings with the highest clbit first. With
/// `noise`, each shot samples its gate and readout errors (quantum trajectories).
/// `method` is `"statevector"` (any circuit, up to 24 qubits) or `"stabilizer"`
/// (Clifford circuits, up to 10 000 qubits; Pauli and readout noise only).
#[pyfunction]
#[pyo3(signature = (circuit, shots, seed = 0, noise = None, method = "statevector"))]
fn run(
    circuit: &PyCircuit,
    shots: usize,
    seed: u64,
    noise: Option<&PyNoiseModel>,
    method: &str,
) -> PyResult<BTreeMap<String, usize>> {
    let backend: Box<dyn Backend> = match method {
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
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method {other:?}: use \"statevector\" or \"stabilizer\""
            )))
        }
    };
    let counts =
        qcore_rt::run_on(backend.as_ref(), &circuit.inner, shots, seed).map_err(value_error)?;
    Ok(counts.iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

/// Gate and readout errors for `run(..., noise=model)`.
///
/// One channel follows every one-qubit gate (Pauli, or amplitude damping / phase damping
/// / thermal relaxation) and one Pauli channel every two-qubit gate (`cx`, `cz`,
/// `swap`, `cp`); a readout error flips measured bits. Labels follow Qiskit: the
/// rightmost character acts on the gate's first qubit. Setting a one-qubit error
/// replaces the previous one.
#[pyclass(name = "NoiseModel", module = "qcore")]
#[derive(Clone, Default)]
struct PyNoiseModel {
    inner: NoiseModel,
}

impl PyNoiseModel {
    fn set_channel(&mut self, channel: PauliChannel) -> PyResult<()> {
        let model = self.inner.clone();
        self.inner = match channel.num_qubits() {
            1 => model.with_one_qubit_error(channel),
            _ => model.with_two_qubit_error(channel),
        }
        .map_err(value_error)?;
        Ok(())
    }
}

#[pymethods]
impl PyNoiseModel {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Depolarizing error with probability `p` (Qiskit's convention) after every gate on
    /// `num_qubits` (1 or 2) qubits.
    #[pyo3(signature = (p, num_qubits = 1))]
    fn add_depolarizing(&mut self, p: f64, num_qubits: usize) -> PyResult<()> {
        self.set_channel(PauliChannel::depolarizing(num_qubits, p).map_err(value_error)?)
    }

    /// Pauli error from `[(label, probability), ...]` (e.g. `[("X", 0.01), ("Z", 0.02)]`)
    /// after every gate on as many qubits as the labels have characters.
    fn add_pauli(&mut self, terms: Vec<(String, f64)>) -> PyResult<()> {
        let refs: Vec<(&str, f64)> = terms.iter().map(|(l, p)| (l.as_str(), *p)).collect();
        self.set_channel(PauliChannel::new(&refs).map_err(value_error)?)
    }

    /// Amplitude damping (T1 decay) with probability `gamma` after every one-qubit gate.
    fn add_amplitude_damping(&mut self, gamma: f64) -> PyResult<()> {
        let channel = KrausChannel::amplitude_damping(gamma).map_err(value_error)?;
        self.inner = self.inner.clone().with_one_qubit_kraus(channel);
        Ok(())
    }

    /// Phase damping (pure dephasing) with parameter `lam` after every one-qubit gate.
    fn add_phase_damping(&mut self, lam: f64) -> PyResult<()> {
        let channel = KrausChannel::phase_damping(lam).map_err(value_error)?;
        self.inner = self.inner.clone().with_one_qubit_kraus(channel);
        Ok(())
    }

    /// Thermal relaxation over `time` with times `t1`, `t2` (same unit, `t2 <= 2*t1`)
    /// after every one-qubit gate, as Qiskit's `thermal_relaxation_error`.
    fn add_thermal_relaxation(&mut self, t1: f64, t2: f64, time: f64) -> PyResult<()> {
        let channel = KrausChannel::thermal_relaxation(t1, t2, time).map_err(value_error)?;
        self.inner = self.inner.clone().with_one_qubit_kraus(channel);
        Ok(())
    }

    /// Readout error: a true 0 is recorded as 1 with `p1_given_0`, a true 1 as 0 with
    /// `p0_given_1`.
    fn add_readout(&mut self, p1_given_0: f64, p0_given_1: f64) -> PyResult<()> {
        let error = ReadoutError::new(p1_given_0, p0_given_1).map_err(value_error)?;
        self.inner = self.inner.clone().with_readout_error(error);
        Ok(())
    }
}

fn observable(terms: &[(String, f64)]) -> PyResult<Observable> {
    let refs: Vec<(&str, f64)> = terms.iter().map(|(l, c)| (l.as_str(), *c)).collect();
    Observable::from_labels(&refs).map_err(value_error)
}

/// Exact `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli(label)`.
#[pyfunction]
#[pyo3(signature = (circuit, terms, fuse = true, fuse_two_qubit = true, parallel = true, simd = true, block_qubits = None, remap = true))]
// One argument per Python keyword argument; a struct would change the Python API.
#[allow(clippy::too_many_arguments)]
fn expectation(
    circuit: &PyCircuit,
    terms: Vec<(String, f64)>,
    fuse: bool,
    fuse_two_qubit: bool,
    parallel: bool,
    simd: bool,
    block_qubits: Option<usize>,
    remap: bool,
) -> PyResult<f64> {
    let obs = observable(&terms)?;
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
/// `probabilities`, `statevector`, `probability`, `expectation` and `sample` peek
/// without collapsing. The same `seed` and the same calls give the same outcomes.
///
/// With `noise`, the session is one noisy trajectory: every gate it runs gets the
/// model's error, and readout errors flip the bits `measure` and `apply` report (not
/// the state). Peeks show the trajectory's current state.
#[pyclass(name = "Session", module = "qcore")]
struct PySession {
    inner: qcore_rt::Session,
}

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (num_qubits, seed = 0, noise = None))]
    fn new(num_qubits: usize, seed: u64, noise: Option<&PyNoiseModel>) -> PyResult<Self> {
        match noise {
            Some(n) => qcore_rt::Session::with_noise(
                num_qubits,
                seed,
                SimOptions::default(),
                n.inner.clone(),
            ),
            None => qcore_rt::Session::new(num_qubits, seed),
        }
        .map(|inner| PySession { inner })
        .map_err(value_error)
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies a bound circuit on the session's qubits; returns its classical bits.
    fn apply(&mut self, circuit: &PyCircuit) -> PyResult<Vec<bool>> {
        self.inner.apply(&circuit.inner).map_err(value_error)
    }

    /// Measures `qubit` (collapses the state); returns the outcome.
    fn measure(&mut self, qubit: usize) -> PyResult<bool> {
        self.inner.measure(qubit).map_err(value_error)
    }

    /// Resets `qubit` to |0⟩.
    fn reset(&mut self, qubit: usize) -> PyResult<()> {
        self.inner.reset(qubit).map_err(value_error)
    }

    /// Probability of each basis state (qubit 0 = bit 0 of the index).
    fn probabilities<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = self.inner.probabilities().map_err(value_error)?;
        Ok(p.into_pyarray(py))
    }

    /// The current amplitudes (qubit 0 = bit 0 of the index).
    fn statevector<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
        let a = self.inner.amplitudes().map_err(value_error)?;
        Ok(PyArray1::from_slice(py, a))
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability(&mut self, qubit: usize) -> PyResult<f64> {
        self.inner.probability(qubit).map_err(value_error)
    }

    /// Exact `⟨ψ|O|ψ⟩` with `O = Σ coeff · Pauli(label)`.
    fn expectation(&mut self, terms: Vec<(String, f64)>) -> PyResult<f64> {
        let obs = observable(&terms)?;
        self.inner.expectation(&obs).map_err(value_error)
    }

    /// Draws `shots` basis-state indices without collapsing the state.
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
    m.add_function(wrap_pyfunction!(statevector, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(expectation, m)?)?;
    m.add_function(wrap_pyfunction!(qaoa_maxcut, m)?)?;
    m.add_function(wrap_pyfunction!(maxcut_observable, m)?)?;
    m.add_function(wrap_pyfunction!(from_qasm3, m)?)?;
    Ok(())
}
