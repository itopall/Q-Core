//! Correlated world-factor models, circuits, exact distributions and sampling.

use std::collections::HashSet;
use std::f64::consts::PI;

use qcore_ir::Circuit;
use qcore_rt::Session;

use crate::prep::append_controlled_ry;
use crate::{stream_seed, DirectorError};

/// Maximum number of factors supported in a single [`WorldSpec`] (16 qubits).
pub const MAX_WORLD_FACTORS: usize = 16;

/// A named boolean world factor with a prior probability in `0.0..=1.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct Factor {
    pub name: String,
    pub prior: f64,
}

/// A directed correlation link rotating factor `to` when factor `from` is `|1⟩`.
///
/// `strength` must be finite and in `-1.0..=1.0`, corresponding to a controlled
/// `Ry(strength * pi)` rotation on qubit `to` controlled by qubit `from`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub from: usize,
    pub to: usize,
    pub strength: f64,
}

/// Validated specification of world factors and directed correlation links.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldSpec {
    factors: Vec<Factor>,
    links: Vec<Link>,
}

impl WorldSpec {
    /// Constructs and validates a [`WorldSpec`].
    ///
    /// Validation rules:
    /// - `1..=MAX_WORLD_FACTORS` factors.
    /// - Factor names are non-empty and unique.
    /// - Each factor prior is finite and in `0.0..=1.0`.
    /// - Every link's `from` and `to` indices are `< factors.len()`, with `from != to`.
    /// - Every link's `strength` is finite and in `-1.0..=1.0`.
    pub fn new(factors: Vec<Factor>, links: Vec<Link>) -> Result<Self, DirectorError> {
        if factors.is_empty() {
            return Err(DirectorError::EmptyWorld);
        }
        if factors.len() > MAX_WORLD_FACTORS {
            return Err(DirectorError::TooManyFactors {
                len: factors.len(),
                max: MAX_WORLD_FACTORS,
            });
        }

        let mut seen = HashSet::with_capacity(factors.len());
        for (index, factor) in factors.iter().enumerate() {
            if factor.name.is_empty() {
                return Err(DirectorError::EmptyFactorName { index });
            }
            if !seen.insert(factor.name.as_str()) {
                return Err(DirectorError::DuplicateFactorName {
                    name: factor.name.clone(),
                });
            }
            if !factor.prior.is_finite() || !(0.0..=1.0).contains(&factor.prior) {
                return Err(DirectorError::InvalidPrior {
                    value: factor.prior,
                });
            }
        }

        let len = factors.len();
        for (link_idx, link) in links.iter().enumerate() {
            if link.from >= len {
                return Err(DirectorError::LinkIndexOutOfRange {
                    link: link_idx,
                    index: link.from,
                    len,
                });
            }
            if link.to >= len {
                return Err(DirectorError::LinkIndexOutOfRange {
                    link: link_idx,
                    index: link.to,
                    len,
                });
            }
            if link.from == link.to {
                return Err(DirectorError::SelfLink {
                    link: link_idx,
                    factor: link.from,
                });
            }
            if !link.strength.is_finite() || !(-1.0..=1.0).contains(&link.strength) {
                return Err(DirectorError::InvalidLinkStrength {
                    value: link.strength,
                });
            }
        }

        Ok(WorldSpec { factors, links })
    }

    /// Returns the world factors in specification order (factor `i` is qubit `i`).
    pub fn factors(&self) -> &[Factor] {
        &self.factors
    }

    /// Returns the directed correlation links in application order.
    pub fn links(&self) -> &[Link] {
        &self.links
    }
}

/// Realised boolean values for every factor in a generated world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct World {
    names: Vec<String>,
    values: Vec<bool>,
}

impl World {
    /// Looks up the realised value of the factor named `name`, or `None` if absent.
    pub fn get(&self, name: &str) -> Option<bool> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| self.values[i])
    }

    /// Returns the realised factor values in specification order.
    pub fn values(&self) -> &[bool] {
        &self.values
    }

    /// Returns the factor names in specification order.
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// Computes the link strength in `-1.0..=1.0` that yields
/// `P(to = 1 | from = 1) = p_if_on` for a target factor with prior `prior_to`.
///
/// Formula: `(2 * asin(sqrt(p_if_on)) - 2 * asin(sqrt(prior_to))) / pi`.
///
/// When `to` has no other incoming link, a single link with this strength gives
/// `P(to = 1 | from = 1) = sin^2(theta_to / 2 + strength * pi / 2) = p_if_on`
/// exactly (where `theta_to = 2 * asin(sqrt(prior_to))`). When several links
/// target the same factor, their controlled `Ry` rotations commute on the target
/// and add their angles for every active source.
pub fn strength_for(prior_to: f64, p_if_on: f64) -> Result<f64, DirectorError> {
    if !prior_to.is_finite() || !(0.0..=1.0).contains(&prior_to) {
        return Err(DirectorError::InvalidPrior { value: prior_to });
    }
    if !p_if_on.is_finite() || !(0.0..=1.0).contains(&p_if_on) {
        return Err(DirectorError::UnreachableConditionalProbability { value: p_if_on });
    }
    let theta_to = 2.0 * prior_to.sqrt().asin();
    let theta_if_on = 2.0 * p_if_on.sqrt().asin();
    Ok((theta_if_on - theta_to) / PI)
}

/// Builds the `n`-qubit circuit for `spec` (factor `i` is qubit `i`, bit `i` of
/// an outcome index).
///
/// Applies `Ry(2 * asin(sqrt(prior)))` to each factor qubit (skipping zero
/// angles), followed by each link in listed order as a controlled
/// `Ry(strength * pi)` on `link.to` controlled by `link.from` (skipping links
/// with `strength == 0.0`).
pub fn world_circuit(spec: &WorldSpec) -> Result<Circuit, DirectorError> {
    let mut circuit = Circuit::new(spec.factors.len(), 0);

    for (qubit, factor) in spec.factors.iter().enumerate() {
        let theta = 2.0 * factor.prior.sqrt().asin();
        if theta != 0.0 {
            circuit.ry(theta, qubit)?;
        }
    }

    for link in &spec.links {
        if link.strength != 0.0 {
            append_controlled_ry(&mut circuit, link.from, link.to, link.strength * PI)?;
        }
    }

    Ok(circuit)
}

/// Computes the exact joint probability distribution over all `2^n` factor
/// assignments of `spec`, with factor `i` at bit `i` of each outcome index.
pub fn world_distribution(spec: &WorldSpec) -> Result<Vec<f64>, DirectorError> {
    let circuit = world_circuit(spec)?;
    let mut session = Session::new(spec.factors.len(), 0)?;
    session.apply(&circuit)?;
    Ok(session.probabilities()?)
}

/// Purely samples a [`World`] from `spec` using a fresh [`Session`] seeded with
/// `stream_seed(run_seed, key)`.
///
/// Applies [`world_circuit`] and measures qubits `0..n` in ascending order.
pub fn generate_world(run_seed: u64, key: &str, spec: &WorldSpec) -> Result<World, DirectorError> {
    let circuit = world_circuit(spec)?;
    let n = spec.factors.len();
    let seed = stream_seed(run_seed, key);
    let mut session = Session::new(n, seed)?;
    session.apply(&circuit)?;

    let mut values = Vec::with_capacity(n);
    for qubit in 0..n {
        values.push(session.measure(qubit)?);
    }

    let names = spec.factors.iter().map(|f| f.name.clone()).collect();
    Ok(World { names, values })
}
