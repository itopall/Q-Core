//! Shot sharing for circuits with mid-circuit measurement or reset (#100).
//!
//! Without gate-error draws, one shot is a walk down a binary tree: the ops between
//! two measurements are deterministic, and each measurement draws one number from the
//! generator and compares it with the outcome probabilities of the state it reached.
//! [`run_tree`] keeps that tree across shots. A node holds the outcome probabilities at
//! one measurement point (and, within a memory budget, the state there); a shot draws
//! exactly as the per-shot path does, follows the nodes it finds, and simulates only
//! from where its path leaves the tree. Every state is computed by the same kernels in
//! the same order as on the per-shot path, so the bits per seed are identical.

use crate::{RandomSource, SimError};

/// Memory for the outcome tree of one `run_shots` call: stored states and nodes.
/// Beyond it, a shot replays from the deepest stored state on its path, or runs on
/// without extending the tree; results never depend on it.
pub(crate) const TREE_BUDGET_BYTES: usize = 1 << 30;

/// What a walker reached: a measurement point or the end of the circuit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Point {
    /// A random outcome: one draw `r`, outcome 1 when `r · (p0 + p1) < p1`.
    Draw {
        p0: f64,
        p1: f64,
    },
    /// An outcome fixed by the state; no draw.
    Fixed(bool),
    End,
}

/// The outcome of a draw at probabilities `p0`, `p1` (one `rng` draw). Scaling `r` by
/// the total keeps the choice valid even if rounding drifted the norm.
pub(crate) fn draw(rng: &mut dyn RandomSource, p0: f64, p1: f64) -> bool {
    rng.next_f64() * (p0 + p1) < p1
}

/// A state plus its position in a circuit, stopped at a measurement point.
pub(crate) trait Walker: Clone {
    /// Runs ops up to the next measurement point (its probabilities computed, its
    /// outcome not yet applied) or to the end of the circuit.
    fn advance(&mut self) -> Result<Point, SimError>;
    /// Applies `outcome` at the point the last `advance` stopped at.
    fn resolve(&mut self, outcome: bool);
    /// The classical register so far.
    fn clbits(&self) -> &[bool];
    /// Bytes a stored copy of this walker takes.
    fn bytes(&self) -> usize;
    /// Whether the last `advance` ran any op besides the measurement it stopped at;
    /// only such points are worth a stored state.
    fn worked(&self) -> bool;
}

const NONE: usize = usize::MAX;

struct Node<W> {
    point: Point,
    parent: usize,
    /// Outcome on the edge from the parent.
    edge: bool,
    children: [usize; 2],
    /// The walker stopped at this node's point, if stored.
    state: Option<W>,
    /// The register at an `End` node.
    clbits: Box<[bool]>,
}

struct Tree<'f, W> {
    fresh: &'f dyn Fn() -> Result<W, SimError>,
    nodes: Vec<Node<W>>,
    used: usize,
    budget: usize,
}

impl<W: Walker> Tree<'_, W> {
    fn node_bytes(point: Point, w: &W) -> usize {
        std::mem::size_of::<Node<W>>()
            + if point == Point::End {
                w.clbits().len()
            } else {
                0
            }
    }

    /// Adds a node for `w` (stopped at `point`) below `parent`, storing `w` when it is
    /// worth it and fits. Returns the node and `w` back when it was not stored, or
    /// `None` when the node itself does not fit.
    fn push(
        &mut self,
        parent: usize,
        edge: bool,
        point: Point,
        w: W,
    ) -> (Option<usize>, Option<W>) {
        let size = Self::node_bytes(point, &w);
        if self.used + size > self.budget {
            return (None, Some(w));
        }
        self.used += size;
        let id = self.nodes.len();
        let clbits = if point == Point::End {
            w.clbits().into()
        } else {
            Box::default()
        };
        let (state, back) =
            if point != Point::End && w.worked() && self.used + w.bytes() <= self.budget {
                self.used += w.bytes();
                (Some(w), None)
            } else {
                (None, Some(w))
            };
        self.nodes.push(Node {
            point,
            parent,
            edge,
            children: [NONE, NONE],
            state,
            clbits,
        });
        if parent != NONE {
            self.nodes[parent].children[usize::from(edge)] = id;
        }
        (Some(id), back)
    }

    /// A walker stopped at `id`'s point: a copy of the deepest stored state on its
    /// path (or a fresh walker), advanced along the path's outcomes.
    fn materialize(&self, id: usize) -> Result<W, SimError> {
        let mut edges = Vec::new();
        let mut at = id;
        let mut w = loop {
            if let Some(s) = &self.nodes[at].state {
                break s.clone();
            }
            if at == 0 {
                let mut w = (self.fresh)()?;
                w.advance()?;
                break w;
            }
            edges.push(self.nodes[at].edge);
            at = self.nodes[at].parent;
        };
        for &edge in edges.iter().rev() {
            w.resolve(edge);
            w.advance()?;
        }
        Ok(w)
    }
}

/// Runs `shots` shots of the walkers `fresh` creates, passing each register through
/// `finish` (readout errors, which may draw) and then to `record`. Draws exactly as
/// running each shot on its own walker would: per shot, the measurement draws in order,
/// then `finish`'s.
pub(crate) fn run_tree<W: Walker>(
    fresh: &dyn Fn() -> Result<W, SimError>,
    shots: usize,
    budget: usize,
    rng: &mut dyn RandomSource,
    finish: &mut dyn FnMut(&mut [bool], &mut dyn RandomSource),
    record: &mut dyn FnMut(&[bool]),
) -> Result<(), SimError> {
    if shots == 0 {
        return Ok(());
    }
    let mut tree = Tree {
        fresh,
        nodes: Vec::new(),
        used: 0,
        budget,
    };
    let mut out = Vec::new();
    let mut emit = |bits: &[bool], rng: &mut dyn RandomSource| {
        out.clear();
        out.extend_from_slice(bits);
        finish(&mut out, rng);
        record(&out);
    };
    // The root: the walker at the first measurement point.
    let mut w = fresh()?;
    let point = w.advance()?;
    let (root, mut first) = tree.push(NONE, false, point, w);
    let Some(root) = root else {
        // Not even one node fits: every shot runs on its own.
        let mut w = first.take();
        for _ in 0..shots {
            let mut w = match w.take() {
                Some(w) => w,
                None => {
                    let mut w = fresh()?;
                    w.advance()?;
                    w
                }
            };
            let point = continue_alone(&mut w, point, rng)?;
            debug_assert_eq!(point, Point::End);
            emit(w.clbits(), rng);
        }
        return Ok(());
    };
    // A walker at hand and the node it is stopped at.
    let mut work = first.map(|w| (root, w));
    for _ in 0..shots {
        let mut cur = root;
        loop {
            let outcome = match tree.nodes[cur].point {
                Point::End => {
                    emit(&tree.nodes[cur].clbits, rng);
                    break;
                }
                Point::Draw { p0, p1 } => draw(rng, p0, p1),
                Point::Fixed(bit) => bit,
            };
            let child = tree.nodes[cur].children[usize::from(outcome)];
            if child != NONE {
                cur = child;
                continue;
            }
            let mut w = match work.take() {
                Some((at, w)) if at == cur => w,
                _ => tree.materialize(cur)?,
            };
            w.resolve(outcome);
            let point = w.advance()?;
            match tree.push(cur, outcome, point, w) {
                (Some(id), back) => {
                    cur = id;
                    work = back.map(|w| (id, w));
                }
                (None, back) => {
                    let mut w = back.expect("a node that does not fit returns its walker");
                    continue_alone(&mut w, point, rng)?;
                    emit(w.clbits(), rng);
                    break;
                }
            }
        }
    }
    Ok(())
}

/// Runs `w`, stopped at `point`, to the end of the circuit, drawing as it goes.
fn continue_alone<W: Walker>(
    w: &mut W,
    mut point: Point,
    rng: &mut dyn RandomSource,
) -> Result<Point, SimError> {
    loop {
        let outcome = match point {
            Point::End => return Ok(point),
            Point::Draw { p0, p1 } => draw(rng, p0, p1),
            Point::Fixed(bit) => bit,
        };
        w.resolve(outcome);
        point = w.advance()?;
    }
}

#[cfg(test)]
mod tests {
    use crate::noise::{KrausChannel, NoiseModel, PauliChannel, ReadoutError};
    use crate::{
        Backend, DensityMatrixBackend, RandomSource, SeededRng, SimOptions, StabilizerBackend,
        StateVectorBackend,
    };
    use qcore_ir::{Circuit, Condition, Gate, Op, TimeUnit};

    /// A random circuit on 2–5 qubits with measurements, resets and delays anywhere.
    fn random_circuit(seed: u64, clifford: bool) -> Circuit {
        let mut rng = SeededRng::new(seed);
        let mut pick = |k: usize| (rng.next_f64() * k as f64) as usize;
        let n = 2 + pick(4);
        let mut c = Circuit::new(n, n + 3);
        for _ in 0..6 + pick(30) {
            let q = pick(n);
            let other = (q + 1 + pick(n - 1)) % n;
            let angle = 0.1 + pick(30) as f64 * 0.1;
            let k = pick(if clifford { 8 } else { 10 });
            match if clifford && k == 7 { 9 } else { k } {
                0 => c.h(q),
                1 => c.s(q),
                2 => c.cx(q, other),
                3 => c.cz(q, other),
                4 => c.measure(q, pick(n + 3)),
                5 => c.reset(q),
                6 => c.x(q),
                7 => c.ry(angle, q),
                8 => c.rx(angle, q),
                _ => c.delay(angle, TimeUnit::Us, q),
            }
            .unwrap();
        }
        for q in 0..n {
            c.measure(q, q).unwrap();
        }
        c
    }

    /// A random circuit on 2–5 qubits with measurements, resets and conditional blocks
    /// (nested, with measurements in their bodies) anywhere.
    fn random_conditioned(seed: u64, clifford: bool) -> Circuit {
        let mut rng = SeededRng::new(seed ^ 0x5eed);
        let mut pick = |k: usize| (rng.next_f64() * k as f64) as usize;
        let n = 2 + pick(4);
        let m = n + 3;
        fn ops(
            pick: &mut dyn FnMut(usize) -> usize,
            n: usize,
            m: usize,
            len: usize,
            depth: usize,
            clifford: bool,
        ) -> Vec<Op> {
            (0..len)
                .map(|_| {
                    let q = pick(n);
                    let other = (q + 1 + pick(n - 1)) % n;
                    let one = |gate| Op::Gate { gate, target: q };
                    match pick(if depth < 2 { 9 } else { 8 }) {
                        0 => one(Gate::H),
                        1 => one(Gate::S),
                        2 => Op::Cx {
                            control: q,
                            target: other,
                        },
                        3 => Op::Measure {
                            qubit: q,
                            clbit: pick(m),
                        },
                        4 => Op::Reset { qubit: q },
                        5 => one(Gate::X),
                        6 if !clifford => one(Gate::Ry(qcore_ir::Angle::Value(
                            0.3 + pick(20) as f64 * 0.1,
                        ))),
                        6 | 7 => Op::Cz { a: q, b: other },
                        _ => {
                            let width = 1 + pick(2);
                            let clbits: Vec<usize> =
                                (0..width).map(|i| (pick(m) + i) % m).collect();
                            let clbits = if width == 2 && clbits[0] == clbits[1] {
                                vec![clbits[0]]
                            } else {
                                clbits
                            };
                            let value = pick(1 << clbits.len()) as u64;
                            let then_len = pick(4);
                            let else_len = pick(3);
                            Op::IfElse {
                                condition: Condition::register(clbits, value),
                                then_ops: ops(pick, n, m, then_len, depth + 1, clifford),
                                else_ops: ops(pick, n, m, else_len, depth + 1, clifford),
                            }
                        }
                    }
                })
                .collect()
        }
        let len = 6 + pick(20);
        let mut c = Circuit::new(n, m);
        for op in ops(&mut pick, n, m, len, 0, clifford) {
            c.push(op).unwrap();
        }
        for q in 0..n {
            c.measure(q, q).unwrap();
        }
        c
    }

    /// Both generators for one seed: plain, then with conditional blocks.
    fn circuits(seed: u64, clifford: bool) -> [Circuit; 2] {
        [
            random_circuit(seed, clifford),
            random_conditioned(seed, clifford),
        ]
    }

    /// Budgets: nothing fits, a few nodes and one state, a tight tree, the default.
    fn budgets(state_bytes: usize) -> [usize; 4] {
        let node = 96;
        [
            0,
            3 * node + state_bytes,
            20 * node + 3 * state_bytes,
            super::TREE_BUDGET_BYTES,
        ]
    }

    fn per_shot(backend: &dyn Backend, c: &Circuit, shots: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut rng = SeededRng::new(seed);
        (0..shots)
            .map(|_| backend.run_shot(c, &mut rng).unwrap())
            .collect()
    }

    fn collect(
        run: impl FnOnce(&mut dyn RandomSource, &mut dyn FnMut(&[bool])),
        seed: u64,
    ) -> Vec<Vec<bool>> {
        let mut out = Vec::new();
        run(&mut SeededRng::new(seed), &mut |b| out.push(b.to_vec()));
        out
    }

    fn readout() -> NoiseModel {
        NoiseModel::new().with_readout_error(ReadoutError::new(0.1, 0.2).unwrap())
    }

    #[test]
    fn statevector_tree_gives_the_per_shot_bits_for_every_budget() {
        for (seed, c) in (0..60).flat_map(|seed| circuits(seed, false).map(|c| (seed, c))) {
            let state = 16 << c.num_qubits();
            for options in [SimOptions::default(), SimOptions::PLAIN] {
                for noise in [None, Some(readout())] {
                    let mut b = StateVectorBackend::default().with_options(options);
                    if let Some(m) = noise.clone() {
                        b = b.with_noise(m);
                    }
                    let expected = per_shot(&b, &c, 300, seed);
                    for budget in budgets(state) {
                        let got = collect(
                            |rng, rec| b.run_tree(&c, 300, rng, rec, budget).unwrap(),
                            seed,
                        );
                        assert_eq!(got, expected, "seed {seed}, budget {budget}, {options:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn stabilizer_tree_gives_the_per_shot_bits_for_every_budget() {
        for (seed, c) in (0..60).flat_map(|seed| circuits(seed, true).map(|c| (seed, c))) {
            let n = c.num_qubits();
            let state = 16 * (2 * n + 1) + 2 * n + 1;
            for noise in [None, Some(readout())] {
                let mut b = StabilizerBackend::default();
                if let Some(m) = noise.clone() {
                    b = b.with_noise(m);
                }
                let expected = per_shot(&b, &c, 300, seed);
                for budget in budgets(state) {
                    let got = collect(
                        |rng, rec| b.run_tree(&c, 300, rng, rec, budget).unwrap(),
                        seed,
                    );
                    assert_eq!(got, expected, "seed {seed}, budget {budget}");
                }
            }
        }
    }

    #[test]
    fn density_matrix_tree_gives_the_per_shot_bits_for_every_budget() {
        let noisy = NoiseModel::new()
            .with_one_qubit_kraus(KrausChannel::amplitude_damping(0.1).unwrap())
            .with_two_qubit_error(PauliChannel::depolarizing(2, 0.05).unwrap())
            .unwrap()
            .with_readout_error(ReadoutError::new(0.05, 0.1).unwrap());
        // Idle noise: a Pauli error on every delay, then relaxation over its duration.
        let idle = NoiseModel::new()
            .with_gate_error(PauliChannel::bit_flip(0.05).unwrap(), &["delay"], None)
            .unwrap()
            .with_delay_relaxation(20e-6, 30e-6, 0.0, None)
            .unwrap();
        for (seed, c) in (0..16).flat_map(|seed| circuits(seed, false).map(|c| (seed, c))) {
            let state = 16 << (2 * c.num_qubits());
            for options in [SimOptions::default(), SimOptions::PLAIN] {
                for noise in [None, Some(noisy.clone()), Some(idle.clone())] {
                    let mut b = DensityMatrixBackend::default().with_options(options);
                    if let Some(m) = noise.clone() {
                        b = b.with_noise(m);
                    }
                    let (base, rest) = b.split(&c).unwrap();
                    let mut rng = SeededRng::new(seed);
                    let expected: Vec<Vec<bool>> = (0..120)
                        .map(|_| b.per_shot(&base, &rest, &c, &mut rng).unwrap())
                        .collect();
                    for budget in budgets(state) {
                        let got = collect(
                            |rng, rec| b.run_tree(&base, &rest, &c, 120, rng, rec, budget).unwrap(),
                            seed,
                        );
                        assert_eq!(got, expected, "seed {seed}, budget {budget}, {options:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn zero_shots_record_nothing_and_errors_surface() {
        let mut c = Circuit::new(2, 2);
        c.h(0)
            .unwrap()
            .measure(0, 0)
            .unwrap()
            .h(0)
            .unwrap()
            .measure(0, 1)
            .unwrap();
        let b = StateVectorBackend::default();
        let mut calls = 0;
        b.run_shots(&c, 0, &mut SeededRng::new(1), &mut |_| calls += 1)
            .unwrap();
        assert_eq!(calls, 0);
        let mut not_clifford = Circuit::new(1, 1);
        not_clifford
            .measure(0, 0)
            .unwrap()
            .ry(0.3, 0)
            .unwrap()
            .measure(0, 0)
            .unwrap();
        let err = StabilizerBackend::default()
            .run_shots(&not_clifford, 5, &mut SeededRng::new(1), &mut |_| {
                calls += 1
            })
            .unwrap_err();
        assert_eq!(err, crate::SimError::NotClifford { index: 1 });
        assert_eq!(calls, 0);
    }
}
