use qcore_ir::Circuit;
use qcore_sim::SimError;
use wasm_bindgen::prelude::*;

use crate::error::Failure;
use crate::input;

/// Largest register of a [`Session`]: a state of 16 MiB. One Rust allocation must stay
/// below 2 GiB here, and a failed one traps, so the engine's own limit of 30 is too high.
pub const MAX_QUBITS: usize = 20;

/// A quantum register that gates and measurements change step by step.
///
/// Call `free()` when done with it.
#[wasm_bindgen]
pub struct Session {
    inner: qcore_rt::Session,
}

#[wasm_bindgen]
impl Session {
    /// Starts `numQubits` qubits, at most 20, in the state 0. `seed` is a `BigInt` from 0
    /// to 2^64 - 1.
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(js_name = numQubits, unchecked_param_type = "number")] num_qubits: JsValue,
        #[wasm_bindgen(unchecked_param_type = "bigint")] seed: JsValue,
    ) -> Result<Session, Failure> {
        let num_qubits = input::index(&num_qubits, "numQubits")?;
        let seed = input::seed(seed, "seed")?;
        if num_qubits > MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: MAX_QUBITS,
            }
            .into());
        }
        Ok(Session {
            inner: qcore_rt::Session::new(num_qubits, seed)?,
        })
    }

    #[wasm_bindgen(getter, js_name = numQubits)]
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies one gate to `qubits`: one qubit, or `[control, target]` for `"CX"` and
    /// `"CZ"`.
    #[wasm_bindgen(js_name = applyGate)]
    pub fn apply_gate(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Gate")] gate: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[]")] qubits: JsValue,
    ) -> Result<(), Failure> {
        let gate = input::text(&gate, "gate")?;
        let qubits = input::array(&qubits, "qubits")?
            .iter()
            .map(|q| input::index(q, "qubit"))
            .collect::<Result<Vec<_>, _>>()?;
        let circuit = gate_circuit(self.inner.num_qubits(), &gate, &qubits)?;
        self.inner.apply(&circuit)?;
        Ok(())
    }

    /// Measures `qubit`, collapsing the state.
    #[wasm_bindgen(unchecked_return_type = "0 | 1")]
    pub fn measure(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
    ) -> Result<u8, Failure> {
        let qubit = input::index(&qubit, "qubit")?;
        Ok(u8::from(self.inner.measure(qubit)?))
    }

    /// Resets `qubit` to 0: measures it, and flips it when the outcome is 1.
    pub fn reset(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
    ) -> Result<(), Failure> {
        let qubit = input::index(&qubit, "qubit")?;
        Ok(self.inner.reset(qubit)?)
    }

    /// The exact probability that measuring `qubit` gives 1, without collapsing.
    pub fn probability(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
    ) -> Result<f64, Failure> {
        let qubit = input::index(&qubit, "qubit")?;
        Ok(self.inner.probability(qubit)?)
    }

    /// The exact probability of every outcome, 2^n numbers. Qubit `q` is bit `q` of the
    /// index.
    pub fn probabilities(&mut self) -> Result<Vec<f64>, Failure> {
        Ok(self.inner.probabilities()?)
    }

    /// The amplitudes as real and imaginary parts in turn, 2 * 2^n numbers.
    pub fn amplitudes(&mut self) -> Result<Vec<f64>, Failure> {
        let amplitudes = self.inner.amplitudes()?;
        Ok(amplitudes.iter().flat_map(|a| [a.re, a.im]).collect())
    }
}

fn gate_circuit(width: usize, gate: &str, qubits: &[usize]) -> Result<Circuit, Failure> {
    let mut circuit = Circuit::new(width, 0);
    match (gate, qubits) {
        ("H", &[q]) => circuit.h(q)?,
        ("X", &[q]) => circuit.x(q)?,
        ("Z", &[q]) => circuit.z(q)?,
        ("S", &[q]) => circuit.s(q)?,
        ("T", &[q]) => circuit.t(q)?,
        ("CX", &[control, target]) => circuit.cx(control, target)?,
        ("CZ", &[control, target]) => circuit.cz(control, target)?,
        ("H" | "X" | "Z" | "S" | "T" | "CX" | "CZ", _) => {
            return Err(Failure::argument(format!(
                "gate {gate} does not act on {} qubit(s)",
                qubits.len()
            )))
        }
        _ => return Err(Failure::argument(format!("unknown gate {gate:?}"))),
    };
    Ok(circuit)
}
