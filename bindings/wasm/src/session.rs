use js_sys::{Object, Reflect};
use qcore_director::register::{self, Rotation, MAX_MIXED_QUBITS};
use qcore_ir::{Circuit, Gate};
use qcore_sim::{SimError, SimOptions};
use wasm_bindgen::prelude::*;

use crate::error::Failure;
use crate::input;

/// Largest register of a [`Session`]: a state of 16 MiB. One Rust allocation must stay
/// below 2 GiB here, and a failed one traps, so the engine's own limit of 30 is too high.
pub const MAX_QUBITS: usize = 20;

/// Bytes of the largest save: a session of [`MAX_QUBITS`], or a mixed one of
/// [`MAX_MIXED_QUBITS`].
const MAX_SAVE: usize = (16 << MAX_QUBITS) + 52;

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

    /// Starts a mixed session, whose qubits can `fade`, on at most 10 qubits. It has no
    /// amplitudes; everything else works on it.
    pub fn mixed(
        #[wasm_bindgen(js_name = numQubits, unchecked_param_type = "number")] num_qubits: JsValue,
        #[wasm_bindgen(unchecked_param_type = "bigint")] seed: JsValue,
    ) -> Result<Session, Failure> {
        let num_qubits = input::index(&num_qubits, "numQubits")?;
        let seed = input::seed(seed, "seed")?;
        if num_qubits > MAX_MIXED_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: num_qubits,
                max: MAX_MIXED_QUBITS,
            }
            .into());
        }
        let options = SimOptions::default();
        Ok(Session {
            inner: qcore_rt::Session::with_density_matrix(num_qubits, seed, options, None)?,
        })
    }

    /// Continues a session from the bytes of `save`. Throws `QCORE_SAVE_FORMAT` when they
    /// are damaged.
    pub fn restore(
        #[wasm_bindgen(unchecked_param_type = "Uint8Array")] bytes: JsValue,
    ) -> Result<Session, Failure> {
        let bytes = input::bytes(&bytes, MAX_SAVE, "bytes")?;
        Ok(Session {
            inner: qcore_rt::Session::restore(&bytes)?,
        })
    }

    /// The state and the generator as bytes: 16 * 2^n + 52 of them, or 16 * 4^n + 52 for a
    /// mixed session. Repeating a call after `restore` gives the same outcome. A save
    /// loads in later Q-Core versions and in the other bindings.
    pub fn save(&mut self) -> Result<Vec<u8>, Failure> {
        Ok(self.inner.save()?)
    }

    /// A copy to look ahead with: acting on it changes nothing here. It draws from a
    /// generator of its own, started at `seed`, so its measurements do not give away this
    /// session's.
    pub fn fork(
        &self,
        #[wasm_bindgen(unchecked_param_type = "bigint")] seed: JsValue,
    ) -> Result<Session, Failure> {
        let seed = input::seed(seed, "seed")?;
        Ok(Session {
            inner: self.inner.fork(seed),
        })
    }

    #[wasm_bindgen(getter, js_name = numQubits)]
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits()
    }

    /// Applies one gate to `qubits`: one qubit, `[control, target]` for `"CX"` and `"CZ"`,
    /// or two qubits for `"SWAP"`.
    #[wasm_bindgen(js_name = applyGate)]
    pub fn apply_gate(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Gate")] gate: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[]")] qubits: JsValue,
    ) -> Result<(), Failure> {
        let gate = input::text(&gate, "gate")?;
        let qubits = input::qubits(&qubits, "qubits")?;
        let circuit = gate_circuit(self.inner.num_qubits(), &gate, &qubits)?;
        self.inner.apply(&circuit)?;
        Ok(())
    }

    /// Applies a rotation to `qubit`, with `angle` in radians.
    pub fn rotate(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Rotation")] rotation: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] angle: JsValue,
    ) -> Result<(), Failure> {
        let rotation = input::text(&rotation, "rotation")?;
        let qubit = input::index(&qubit, "qubit")?;
        let angle = input::number(&angle, "angle")?;
        let mut circuit = Circuit::new(self.inner.num_qubits(), 0);
        match rotation.as_str() {
            "RX" => circuit.rx(angle, qubit)?,
            "RY" => circuit.ry(angle, qubit)?,
            "RZ" => circuit.rz(angle, qubit)?,
            "P" => circuit.p(angle, qubit)?,
            _ => return Err(Failure::argument(format!("unknown rotation {rotation:?}"))),
        };
        self.inner.apply(&circuit)?;
        Ok(())
    }

    /// Turns `qubit` by `angle` radians only where every qubit in `controls` is 1; elsewhere
    /// nothing changes. One control gives CRX, CRY, CRZ or CP; `"P"` by pi on two controls is
    /// CCZ. A refused call leaves the session as it was.
    #[wasm_bindgen(js_name = rotateIf)]
    pub fn rotate_if(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Rotation")] rotation: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[]")] controls: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] angle: JsValue,
    ) -> Result<(), Failure> {
        let name = input::text(&rotation, "rotation")?;
        let rotation = Rotation::from_name(&name)
            .ok_or_else(|| Failure::argument(format!("unknown rotation {name:?}")))?;
        let controls = input::qubits(&controls, "controls")?;
        let qubit = input::index(&qubit, "qubit")?;
        let angle = input::number(&angle, "angle")?;
        Ok(register::rotate_if(
            &mut self.inner,
            rotation,
            &controls,
            qubit,
            angle,
        )?)
    }

    /// Gives `qubits`, which must be in the state 0, the odds `weights[i] / sum` for outcome
    /// `i`, where bit `j` of `i` is `qubits[j]`. At most 16 weights; weights left out are
    /// zero. Reset the qubits first.
    pub fn prepare(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number[]")] qubits: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number[] | Float64Array")] weights: JsValue,
    ) -> Result<(), Failure> {
        let qubits = input::qubits(&qubits, "qubits")?;
        let weights = input::numbers(&weights, "weights")?;
        Ok(register::prepare(&mut self.inner, &qubits, &weights)?)
    }

    /// Links `b`, which must be in the state 0, to `a`: measuring both gives the same outcome
    /// in the share `agreement` of cases, from 0 to 1, whatever the odds of `a`, which stay.
    /// 1 links them fully, 0 makes them always differ, and 0.5 leaves them unlinked.
    pub fn link(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] agreement: JsValue,
    ) -> Result<(), Failure> {
        let (a, b) = (input::index(&a, "a")?, input::index(&b, "b")?);
        let agreement = input::number(&agreement, "agreement")?;
        Ok(register::link(&mut self.inner, a, b, agreement)?)
    }

    /// Makes `qubit` less certain by `amount` in [0, 1]: its odds move towards 50 % and its
    /// links weaken; 1 forgets it. The odds of the other qubits stay, and no random draw is
    /// used. Needs a session made with `Session.mixed`.
    pub fn fade(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] amount: JsValue,
    ) -> Result<(), Failure> {
        let qubit = input::index(&qubit, "qubit")?;
        let amount = input::number(&amount, "amount")?;
        Ok(self.inner.depolarize(qubit, amount)?)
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

    /// The exact odds of the 2^k outcomes on `k` qubits, in the order of `prepare`, without
    /// collapsing.
    pub fn odds(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number[]")] qubits: JsValue,
    ) -> Result<Vec<f64>, Failure> {
        let qubits = input::qubits(&qubits, "qubits")?;
        Ok(register::odds(&mut self.inner, &qubits)?)
    }

    /// The correlation of the outcomes of `a` and `b`, without collapsing: 1 if they always
    /// agree, -1 if they always differ, 0 if one tells nothing about the other or either is
    /// certain.
    pub fn correlation(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: JsValue,
    ) -> Result<f64, Failure> {
        let (a, b) = (input::index(&a, "a")?, input::index(&b, "b")?);
        Ok(register::correlation(&mut self.inner, a, b)?)
    }

    /// How entangled `a` and `b` are with each other, without collapsing: 0 not at all, 1
    /// fully, as in a Bell pair, in any basis. Counts only what the two share with each
    /// other, so each pair of a three-qubit GHZ state gives 0.
    pub fn entanglement(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] a: JsValue,
        #[wasm_bindgen(unchecked_param_type = "number")] b: JsValue,
    ) -> Result<f64, Failure> {
        let (a, b) = (input::index(&a, "a")?, input::index(&b, "b")?);
        Ok(register::entanglement(&mut self.inner, a, b)?)
    }

    /// How entangled `qubit` is with all the other qubits together, without collapsing: 0
    /// when it stands alone, 1 when its own odds are 50 % but the whole is certain. A mixed
    /// session throws `QCORE_ENGINE_ERROR`.
    #[wasm_bindgen(js_name = entanglementWithRest)]
    pub fn entanglement_with_rest(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] qubit: JsValue,
    ) -> Result<f64, Failure> {
        let qubit = input::index(&qubit, "qubit")?;
        Ok(register::entanglement_with_rest(&mut self.inner, qubit)?)
    }

    /// How the way in which `qubits[0]` is 1 stands to the way in which it is 0, without
    /// collapsing. `Math.hypot(x, y)` is how strongly the two ways interfere, from 0 to 1;
    /// `Math.atan2(y, x)` is how far the way of 1 is ahead: 0 adds up, `Math.PI` cancels.
    ///
    /// Several qubits are read as one linked thing whose two ways differ on every one of
    /// them. `(1 + x) / 2` is the probability of 0 once the ways meet: `"H"` on a single
    /// qubit.
    #[wasm_bindgen(unchecked_return_type = "Wave")]
    pub fn wave(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number[]")] qubits: JsValue,
    ) -> Result<Object, Failure> {
        let qubits = input::qubits(&qubits, "qubits")?;
        let (x, y) = register::wave(&mut self.inner, &qubits)?;
        let object = Object::new();
        for (name, value) in [("x", x), ("y", y)] {
            // Setting a property of a fresh object cannot fail.
            let _ = Reflect::set(&object, &name.into(), &value.into());
        }
        Ok(object)
    }

    /// The amplitudes as real and imaginary parts in turn, 2 * 2^n numbers. A mixed session
    /// has none and throws.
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
        ("Y", &[q]) => circuit.y(q)?,
        ("SDG", &[q]) => circuit.gate(Gate::Sdg, q)?,
        ("TDG", &[q]) => circuit.gate(Gate::Tdg, q)?,
        ("SWAP", &[a, b]) => circuit.swap(a, b)?,
        ("H" | "X" | "Y" | "Z" | "S" | "SDG" | "T" | "TDG" | "CX" | "CZ" | "SWAP", _) => {
            return Err(Failure::argument(format!(
                "gate {gate} does not act on {} qubit(s)",
                qubits.len()
            )))
        }
        _ => return Err(Failure::argument(format!("unknown gate {gate:?}"))),
    };
    Ok(circuit)
}
