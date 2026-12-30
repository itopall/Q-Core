//! Checks for arguments from JavaScript. Nothing here converts one type to another.

use js_sys::{Array, Float64Array, Reflect, Uint8Array};
use wasm_bindgen::{JsCast, JsValue};

use crate::error::{Code, Failure};

/// Largest integer a JavaScript number holds exactly, 2^53 - 1.
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// A seed: a `BigInt` from 0 to 2^64 - 1.
pub(crate) fn seed(value: JsValue, name: &str) -> Result<u64, Failure> {
    if !value.is_bigint() {
        return Err(Failure::argument(format!("{name} must be a BigInt")));
    }
    u64::try_from(value)
        .map_err(|_| Failure::argument(format!("{name} must be between 0n and 2n ** 64n - 1n")))
}

pub(crate) fn number(value: &JsValue, name: &str) -> Result<f64, Failure> {
    value
        .as_f64()
        .ok_or_else(|| Failure::argument(format!("{name} must be a number")))
}

/// A whole number from 0. One too large for `usize` becomes `usize::MAX`, which every
/// caller's range check refuses.
pub(crate) fn index(value: &JsValue, name: &str) -> Result<usize, Failure> {
    let x = number(value, name)?;
    if x.fract() != 0.0 || !(0.0..=MAX_SAFE_INTEGER).contains(&x) {
        return Err(Failure::argument(format!(
            "{name} must be a whole number from 0, got {x}"
        )));
    }
    Ok(usize::try_from(x as u64).unwrap_or(usize::MAX))
}

pub(crate) fn text(value: &JsValue, name: &str) -> Result<String, Failure> {
    value
        .as_string()
        .ok_or_else(|| Failure::argument(format!("{name} must be a string")))
}

pub(crate) fn array(value: &JsValue, name: &str) -> Result<Vec<JsValue>, Failure> {
    match value.dyn_ref::<Array>() {
        Some(array) => Ok(array.iter().collect()),
        None => Err(Failure::argument(format!("{name} must be an array"))),
    }
}

/// Numbers in an array or a `Float64Array`.
pub(crate) fn numbers(value: &JsValue, name: &str) -> Result<Vec<f64>, Failure> {
    if let Some(typed) = value.dyn_ref::<Float64Array>() {
        return Ok(typed.to_vec());
    }
    array(value, name)?
        .iter()
        .enumerate()
        .map(|(i, x)| number(x, &format!("{name}[{i}]")))
        .collect()
}

/// Qubit numbers in an array.
pub(crate) fn qubits(value: &JsValue, name: &str) -> Result<Vec<usize>, Failure> {
    array(value, name)?
        .iter()
        .map(|q| index(q, "qubit"))
        .collect()
}

/// A `Uint8Array` of at most `max` bytes, checked before they are copied.
pub(crate) fn bytes(value: &JsValue, max: usize, name: &str) -> Result<Vec<u8>, Failure> {
    let typed = value
        .dyn_ref::<Uint8Array>()
        .ok_or_else(|| Failure::argument(format!("{name} must be a Uint8Array")))?;
    let len = typed.length() as usize;
    if len > max {
        return Err(Failure::new(
            Code::TooManyQubits,
            format!("a save has at most {max} bytes here, got {len}"),
        ));
    }
    Ok(typed.to_vec())
}

/// The property `field` of an object.
pub(crate) fn field(object: &JsValue, name: &str, field: &str) -> Result<JsValue, Failure> {
    Reflect::get(object, &field.into())
        .map_err(|_| Failure::argument(format!("{name} must be an object with {field:?}")))
}
