//! Stabilizer simulation of Clifford circuits (Aaronson–Gottesman tableau).
//!
//! The state is stored as n destabilizer and n stabilizer generators, plus one scratch
//! row. Each row is a Pauli string with a sign: bit `q` of `x` and `z` gives I, X, Z or Y
//! (both set) on qubit `q`, and `r` set means a minus sign. Bits are packed into `u64`
//! words, so a gate costs O(n) and a measurement O(n²) word operations. Memory is
//! about n²/4 bytes, so thousands of qubits fit where a state vector stops at 30.
//!
//! Only Clifford ops run here: they are compiled to H, S, X, Y, Z, CX, CZ and SWAP steps
//! first, and anything else is rejected with [`SimError::NotClifford`] before the state
//! is touched. Global phases are not tracked; they never change measurement outcomes.

use crate::branch::{self, Point};
use crate::noise::{self, NoiseModel};
use crate::rng::RandomSource;
use crate::{statevector, Backend, Capabilities, SimError, StateVector};
use num_complex::Complex64;
use qcore_ir::{
    Circuit, Condition, Env, Expr, Gate, Observable, Op, Qubit, Target, Value, VarDecl,
};
use std::f64::consts::FRAC_PI_2;

/// One primitive Clifford step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    H(Qubit),
    S(Qubit),
    X(Qubit),
    Y(Qubit),
    Z(Qubit),
    Cx(Qubit, Qubit),
    Cz(Qubit, Qubit),
    Swap(Qubit, Qubit),
    Measure(Qubit, usize),
    Reset(Qubit),
    /// Continue with the next step when condition `cond` of the program holds on the
    /// register, else at step `else_at` (the start of a conditional block).
    If {
        cond: usize,
        else_at: usize,
    },
    /// Continue at step `to` (the end of a then-body, a loop's back edge, a jump).
    Jump(usize),
    /// Entering loop `id`: its counter becomes `count` (a `For`'s iterations) or 0 (a
    /// `While`, whose counter counts its iterations).
    LoopEnter {
        id: usize,
        count: u64,
    },
    /// The top of `For` loop `id`: with no iteration left continue at `exit`, else
    /// take one and run the body.
    ForTest {
        id: usize,
        exit: usize,
    },
    /// The top of `While` loop `id`: when condition `cond` fails continue at `exit`,
    /// else count one more iteration (failing past the limit) and run the body.
    WhileTest {
        id: usize,
        cond: usize,
        exit: usize,
    },
    /// Read the value of switch `id` and continue at its matching body.
    Switch(usize),
    /// Carry out `Program::stores[id]`: evaluate its expression, write its target.
    Store(usize),
    /// Sample and apply the gate errors of `Program::noisy[id]` now (programs compiled
    /// for a noisy circuit with loops, `docs/control-flow.md` D4).
    Noise(usize),
}

/// A switch's jump table: the value read, each case's values and first step, and the
/// first step of `default`.
#[derive(Clone, Debug)]
struct JumpTable {
    value: Value,
    cases: Vec<(Vec<u64>, usize)>,
    default: usize,
}

/// A circuit compiled to steps; the conditions, switch tables and loop count its steps
/// refer to.
#[derive(Clone, Debug, Default)]
struct Program {
    steps: Vec<Step>,
    conditions: Vec<Condition>,
    switches: Vec<JumpTable>,
    stores: Vec<(Target, Expr)>,
    /// The circuit's variables (M15): the cursor holds their values.
    decls: Vec<VarDecl>,
    loops: usize,
    /// With `mark_noise`, every simple op gets a [`Step::Noise`] (before a measurement,
    /// after any other op) whose op is kept in `noisy`.
    mark_noise: bool,
    noisy: Vec<Op>,
}

/// An open loop while compiling: the step a `Continue` jumps to, and the `Break`
/// jumps to patch with its exit.
struct OpenLoop {
    top: usize,
    breaks: Vec<usize>,
}

/// `θ` as a number of quarter turns (0–3), if it is a multiple of π/2.
fn quarter_turns(theta: f64) -> Option<u8> {
    let k = (theta / FRAC_PI_2).round();
    let close = (theta - k * FRAC_PI_2).abs() <= 1e-9 * (1.0 + theta.abs());
    // `k` is an integer-valued float here, so the cast is exact.
    close.then(|| k.rem_euclid(4.0) as u8)
}

/// `S^k` (a phase of k·π/2 up to global phase).
fn s_power(q: Qubit, k: u8, out: &mut Vec<Step>) {
    match k {
        1 => out.push(Step::S(q)),
        2 => out.push(Step::Z(q)),
        3 => out.extend([Step::Z(q), Step::S(q)]),
        _ => {}
    }
}

/// The circuit as primitive Clifford steps, or the index of the first op that is not
/// Clifford (for an op inside a conditional block, the block's index). Both bodies of
/// every block are compiled, so the error does not depend on any outcome. The circuit
/// must be bound.
fn compile(circuit: &Circuit) -> Result<Program, SimError> {
    compile_marked(circuit, false)
}

/// [`compile`], with a [`Step::Noise`] at every simple op when `mark_noise`.
fn compile_marked(circuit: &Circuit, mark_noise: bool) -> Result<Program, SimError> {
    let mut program = Program {
        steps: Vec::with_capacity(circuit.ops().len()),
        decls: circuit.vars().to_vec(),
        mark_noise,
        ..Program::default()
    };
    let mut loops = Vec::new();
    for (index, op) in circuit.ops().iter().enumerate() {
        compile_op(op, index, &mut program, &mut loops)?;
    }
    Ok(program)
}

/// Appends the steps of `body` (inside top-level op `index`).
fn compile_body(
    body: &[Op],
    index: usize,
    program: &mut Program,
    loops: &mut Vec<OpenLoop>,
) -> Result<(), SimError> {
    for op in body {
        compile_op(op, index, program, loops)?;
    }
    Ok(())
}

/// Appends the steps of a loop: `enter`, the test at the top (made by `test` from the
/// exit step), the body, the back edge; `Break`s inside jump to the exit.
fn compile_loop(
    body: &[Op],
    index: usize,
    program: &mut Program,
    loops: &mut Vec<OpenLoop>,
    enter: Step,
    test: impl FnOnce(usize) -> Step,
) -> Result<(), SimError> {
    program.steps.push(enter);
    let top = program.steps.len();
    program.steps.push(Step::Jump(0));
    loops.push(OpenLoop {
        top,
        breaks: Vec::new(),
    });
    compile_body(body, index, program, loops)?;
    program.steps.push(Step::Jump(top));
    let exit = program.steps.len();
    program.steps[top] = test(exit);
    let open = loops.pop().expect("pushed above");
    for at in open.breaks {
        program.steps[at] = Step::Jump(exit);
    }
    Ok(())
}

/// Appends the steps of `op` (top-level op `index`, or inside it) to `program`;
/// `loops` are the loops open around it.
fn compile_op(
    op: &Op,
    index: usize,
    program: &mut Program,
    loops: &mut Vec<OpenLoop>,
) -> Result<(), SimError> {
    match op {
        Op::IfElse {
            condition,
            then_ops,
            else_ops,
        } => {
            let cond = program.conditions.len();
            program.conditions.push(condition.clone());
            let at_if = program.steps.len();
            program.steps.push(Step::Jump(0));
            compile_body(then_ops, index, program, loops)?;
            let at_jump = program.steps.len();
            program.steps.push(Step::Jump(0));
            let else_at = program.steps.len();
            compile_body(else_ops, index, program, loops)?;
            program.steps[at_if] = Step::If { cond, else_at };
            program.steps[at_jump] = Step::Jump(program.steps.len());
            return Ok(());
        }
        Op::While { condition, body } => {
            let id = program.loops;
            program.loops += 1;
            let cond = program.conditions.len();
            program.conditions.push(condition.clone());
            let enter = Step::LoopEnter { id, count: 0 };
            let test = |exit| Step::WhileTest { id, cond, exit };
            return compile_loop(body, index, program, loops, enter, test);
        }
        Op::For { range, body } => {
            let id = program.loops;
            program.loops += 1;
            let enter = Step::LoopEnter {
                id,
                count: range.len(),
            };
            let test = |exit| Step::ForTest { id, exit };
            return compile_loop(body, index, program, loops, enter, test);
        }
        Op::Switch {
            value,
            cases,
            default,
        } => {
            let id = program.switches.len();
            program.switches.push(JumpTable {
                value: value.clone(),
                cases: Vec::new(),
                default: 0,
            });
            program.steps.push(Step::Switch(id));
            let mut ends = Vec::new();
            let mut starts = Vec::new();
            for case in cases {
                starts.push((case.values.clone(), program.steps.len()));
                compile_body(&case.body, index, program, loops)?;
                ends.push(program.steps.len());
                program.steps.push(Step::Jump(0));
            }
            let default_at = program.steps.len();
            compile_body(default, index, program, loops)?;
            let end = program.steps.len();
            for at in ends {
                program.steps[at] = Step::Jump(end);
            }
            program.switches[id].cases = starts;
            program.switches[id].default = default_at;
            return Ok(());
        }
        Op::Store { target, value } => {
            let id = program.stores.len();
            program.stores.push((target.clone(), value.clone()));
            program.steps.push(Step::Store(id));
            return Ok(());
        }
        // A jump with no loop around it only occurs at the top level of a
        // `Circuit::loop_body`.
        Op::Break => {
            let at = program.steps.len();
            program.steps.push(Step::Jump(0));
            loops
                .last_mut()
                .ok_or(SimError::JumpOutsideLoop)?
                .breaks
                .push(at);
            return Ok(());
        }
        Op::Continue => {
            let top = loops.last().ok_or(SimError::JumpOutsideLoop)?.top;
            program.steps.push(Step::Jump(top));
            return Ok(());
        }
        _ => {}
    }
    if program.mark_noise {
        let mark = Step::Noise(program.noisy.len());
        program.noisy.push(op.clone());
        if noise::is_before(op) {
            program.steps.push(mark);
            return compile_simple(op, index, &mut program.steps);
        }
        compile_simple(op, index, &mut program.steps)?;
        program.steps.push(mark);
        return Ok(());
    }
    compile_simple(op, index, &mut program.steps)
}

/// Appends the steps of `op`, which is not a block or jump.
fn compile_simple(op: &Op, index: usize, out: &mut Vec<Step>) -> Result<(), SimError> {
    let not_clifford = SimError::NotClifford { index };
    let quarter = |angle: qcore_ir::Angle| {
        angle
            .value()
            .and_then(quarter_turns)
            .ok_or(SimError::NotClifford { index })
    };
    match *op {
        Op::Gate { gate, target: q } => match gate {
            Gate::I => {}
            Gate::X => out.push(Step::X(q)),
            Gate::Y => out.push(Step::Y(q)),
            Gate::Z => out.push(Step::Z(q)),
            Gate::H => out.push(Step::H(q)),
            Gate::S => out.push(Step::S(q)),
            Gate::Sdg => s_power(q, 3, out),
            Gate::T | Gate::Tdg => return Err(not_clifford),
            Gate::Rz(a) | Gate::Phase(a) => s_power(q, quarter(a)?, out),
            Gate::Rx(a) => {
                // Rx(θ) = H · Rz(θ) · H.
                out.push(Step::H(q));
                s_power(q, quarter(a)?, out);
                out.push(Step::H(q));
            }
            Gate::Ry(a) => {
                // Ry(θ) = S · Rx(θ) · S†: S† first in time.
                s_power(q, 3, out);
                out.push(Step::H(q));
                s_power(q, quarter(a)?, out);
                out.push(Step::H(q));
                out.push(Step::S(q));
            }
        },
        Op::Cx { control, target } => out.push(Step::Cx(control, target)),
        Op::Cz { a, b } => out.push(Step::Cz(a, b)),
        Op::Swap { a, b } => out.push(Step::Swap(a, b)),
        Op::Mcp { ref qubits, lambda } => match (&qubits[..], quarter(lambda)?) {
            (&[q], k) => s_power(q, k, out),
            (_, 0) => {}
            (&[a, b], 2) => out.push(Step::Cz(a, b)),
            _ => return Err(not_clifford),
        },
        Op::Measure { qubit, clbit } => out.push(Step::Measure(qubit, clbit)),
        Op::Reset { qubit } => out.push(Step::Reset(qubit)),
        // A delay is the identity; its errors come from the noise model.
        Op::Delay { .. } | Op::Barrier => {}
        Op::Store { .. } => unreachable!("handled by compile_op"),
        Op::IfElse { .. }
        | Op::While { .. }
        | Op::For { .. }
        | Op::Switch { .. }
        | Op::Break
        | Op::Continue => unreachable!("handled above"),
    }
    Ok(())
}

/// True when every op of `circuit` compiles to Clifford steps (bound angles only).
pub(crate) fn is_clifford(circuit: &Circuit) -> bool {
    compile(circuit).is_ok()
}

/// A stabilizer state on `n` qubits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilizerState {
    n: usize,
    words: usize,
    /// Rows 0..n are destabilizers, n..2n stabilizers, row 2n is scratch.
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<bool>,
}

impl StabilizerState {
    /// |0…0⟩: destabilizer `i` is X on qubit `i`, stabilizer `i` is Z on qubit `i`.
    pub fn zero(num_qubits: usize) -> Self {
        let n = num_qubits;
        let words = n.div_ceil(64).max(1);
        let rows = 2 * n + 1;
        let mut s = StabilizerState {
            n,
            words,
            x: vec![0; rows * words],
            z: vec![0; rows * words],
            r: vec![false; rows],
        };
        for q in 0..n {
            let (w, m) = (q / 64, 1u64 << (q % 64));
            s.x[q * words + w] |= m;
            s.z[(n + q) * words + w] |= m;
        }
        s
    }

    pub fn num_qubits(&self) -> usize {
        self.n
    }

    /// Word index and mask of qubit `q` in `row`.
    fn at(&self, row: usize, q: Qubit) -> (usize, u64) {
        (row * self.words + q / 64, 1u64 << (q % 64))
    }

    fn get(v: &[u64], (i, m): (usize, u64)) -> bool {
        v[i] & m != 0
    }

    fn h(&mut self, q: Qubit) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= xb && zb;
            if xb != zb {
                self.x[at.0] ^= at.1;
                self.z[at.0] ^= at.1;
            }
        }
    }

    fn s(&mut self, q: Qubit) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= xb && zb;
            if xb {
                self.z[at.0] ^= at.1;
            }
        }
    }

    /// X, Y or Z on `q`: flips the sign of rows that anticommute with it.
    fn pauli(&mut self, q: Qubit, px: bool, pz: bool) {
        for row in 0..2 * self.n {
            let at = self.at(row, q);
            let (xb, zb) = (Self::get(&self.x, at), Self::get(&self.z, at));
            self.r[row] ^= (xb && pz) ^ (zb && px);
        }
    }

    fn cx(&mut self, a: Qubit, b: Qubit) {
        for row in 0..2 * self.n {
            let (ia, ib) = (self.at(row, a), self.at(row, b));
            let (xa, za) = (Self::get(&self.x, ia), Self::get(&self.z, ia));
            let (xb, zb) = (Self::get(&self.x, ib), Self::get(&self.z, ib));
            self.r[row] ^= xa && zb && (xb == za);
            if xa {
                self.x[ib.0] ^= ib.1;
            }
            if zb {
                self.z[ia.0] ^= ia.1;
            }
        }
    }

    fn cz(&mut self, a: Qubit, b: Qubit) {
        self.h(b);
        self.cx(a, b);
        self.h(b);
    }

    fn swap(&mut self, a: Qubit, b: Qubit) {
        self.cx(a, b);
        self.cx(b, a);
        self.cx(a, b);
    }

    /// Row `h` ← row `h` · row `i`, with the sign from the product's phase.
    fn rowsum(&mut self, h: usize, i: usize) {
        let w = self.words;
        let mut phase = 2 * i64::from(self.r[h]) + 2 * i64::from(self.r[i]);
        for k in 0..w {
            let (x1, z1) = (self.x[i * w + k], self.z[i * w + k]);
            let (x2, z2) = (self.x[h * w + k], self.z[h * w + k]);
            // Exponent of i in P1·P2 per qubit: +1, −1 or 0 (Aaronson–Gottesman's g).
            let (y1, xo, zo) = (x1 & z1, x1 & !z1, !x1 & z1);
            let plus = (y1 & z2 & !x2) | (xo & z2 & x2) | (zo & x2 & !z2);
            let minus = (y1 & x2 & !z2) | (xo & z2 & !x2) | (zo & x2 & z2);
            phase += i64::from(plus.count_ones()) - i64::from(minus.count_ones());
            self.x[h * w + k] ^= x1;
            self.z[h * w + k] ^= z1;
        }
        self.r[h] = phase.rem_euclid(4) == 2;
    }

    fn clear_row(&mut self, row: usize) {
        let w = self.words;
        self.x[row * w..(row + 1) * w].fill(0);
        self.z[row * w..(row + 1) * w].fill(0);
        self.r[row] = false;
    }

    fn copy_row(&mut self, from: usize, to: usize) {
        let w = self.words;
        self.x.copy_within(from * w..(from + 1) * w, to * w);
        self.z.copy_within(from * w..(from + 1) * w, to * w);
        self.r[to] = self.r[from];
    }

    /// Measures `q` in the Z basis. A random outcome takes one draw from `rng`; a
    /// determined one takes none.
    pub fn measure(&mut self, q: Qubit, rng: &mut dyn RandomSource) -> bool {
        match self.measure_start(q) {
            Ok(p) => {
                let outcome = rng.next_f64() < 0.5;
                self.r[p] = outcome;
                outcome
            }
            Err(bit) => bit,
        }
    }

    /// The part of measuring `q` that does not depend on the outcome. A random outcome
    /// returns `Ok(row)`: the state is updated except for the sign of `row`, which
    /// [`Self::measure`] sets to the drawn outcome. A determined outcome returns
    /// `Err(bit)` and leaves the state unchanged.
    fn measure_start(&mut self, q: Qubit) -> Result<usize, bool> {
        let n = self.n;
        let random = (n..2 * n).find(|&row| Self::get(&self.x, self.at(row, q)));
        if let Some(p) = random {
            for row in 0..2 * n {
                if row != p && Self::get(&self.x, self.at(row, q)) {
                    self.rowsum(row, p);
                }
            }
            self.copy_row(p, p - n);
            self.clear_row(p);
            let at = self.at(p, q);
            self.z[at.0] |= at.1;
            Ok(p)
        } else {
            let scratch = 2 * n;
            self.clear_row(scratch);
            for i in 0..n {
                if Self::get(&self.x, self.at(i, q)) {
                    self.rowsum(scratch, i + n);
                }
            }
            Err(self.r[scratch])
        }
    }

    /// Measures `measurements` (qubit, clbit) in order on a copy of the state with the
    /// outcomes left symbolic, and returns them as an affine map from random bits to
    /// clbits.
    ///
    /// The Pauli bits of every row, and so which measurements are random, do not depend
    /// on earlier outcomes; only the signs do, and each sign is the parity of some of
    /// the random outcomes drawn so far plus a constant (a rowsum XORs two signs and a
    /// constant fixed by the Pauli bits). This keeps that parity as a bit vector
    /// ("form") per stabilizer row next to the constant `r`. Costs about as much as
    /// measuring once.
    ///
    /// Only measurements follow, so a stabilizer with a nonzero form is a product of
    /// the `Z_q` rows earlier random outcomes created and has no X bit. A random
    /// measurement's pivot has an X bit, so its form is zero and the rowsums it causes
    /// leave every form unchanged; destabilizer signs are never read here, so their
    /// forms are not kept.
    fn measure_plan(&self, measurements: &[(Qubit, usize)]) -> MeasurePlan {
        let mut s = self.clone();
        let n = s.n;
        // At most n outcomes are random: each one adds an independent Z stabilizer.
        let fw = measurements.len().min(n).div_ceil(64);
        // Form of stabilizer `i` at `i * fw`, of the scratch row at `n * fw`.
        let mut form = vec![0u64; (n + 1) * fw];
        let mut plan = MeasurePlan {
            random: 0,
            words: fw,
            outcomes: Vec::with_capacity(measurements.len()),
            forms: Vec::new(),
        };
        for &(q, clbit) in measurements {
            let random = (n..2 * n).find(|&row| Self::get(&s.x, s.at(row, q)));
            if let Some(p) = random {
                let pivot = (p - n) * fw..(p - n + 1) * fw;
                debug_assert!(
                    form[pivot.clone()].iter().all(|&w| w == 0),
                    "a stabilizer with an X bit has a zero form"
                );
                for row in 0..2 * n {
                    if row != p && Self::get(&s.x, s.at(row, q)) {
                        s.rowsum(row, p);
                    }
                }
                s.copy_row(p, p - n);
                s.clear_row(p);
                let at = s.at(p, q);
                s.z[at.0] |= at.1;
                let j = plan.random;
                form[pivot.start + j / 64] |= 1 << (j % 64);
                plan.random += 1;
                plan.outcomes.push((clbit, Outcome::Random(j)));
            } else {
                let scratch = 2 * n;
                s.clear_row(scratch);
                let (stabs, acc) = form.split_at_mut(n * fw);
                acc.fill(0);
                for i in 0..n {
                    if Self::get(&s.x, s.at(i, q)) {
                        s.rowsum(scratch, i + n);
                        for (a, b) in acc.iter_mut().zip(&stabs[i * fw..(i + 1) * fw]) {
                            *a ^= b;
                        }
                    }
                }
                let f = &form[n * fw..(n + 1) * fw];
                let parity = f.iter().any(|&w| w != 0).then(|| {
                    plan.forms.extend_from_slice(f);
                    plan.forms.len() / fw - 1
                });
                let outcome = Outcome::Fixed {
                    constant: s.r[scratch],
                    parity,
                };
                plan.outcomes.push((clbit, outcome));
            }
        }
        plan
    }

    /// Exact `⟨ψ|P|ψ⟩` (+1, −1 or 0) of a Pauli string given as a label in Qiskit order
    /// (one of `IXYZ` per qubit, the rightmost character on qubit 0); `None` when the
    /// label's length differs from the qubit count or it has another character.
    pub fn expectation(&mut self, label: &str) -> Option<i8> {
        let (n, w) = (self.n, self.words);
        if label.chars().count() != n {
            return None;
        }
        let (mut px, mut pz) = (vec![0u64; w], vec![0u64; w]);
        for (q, ch) in label.chars().rev().enumerate() {
            let (bx, bz) = match ch {
                'I' => (false, false),
                'X' => (true, false),
                'Y' => (true, true),
                'Z' => (false, true),
                _ => return None,
            };
            px[q / 64] |= u64::from(bx) << (q % 64);
            pz[q / 64] |= u64::from(bz) << (q % 64);
        }
        Some(self.pauli_expectation(&px, &pz))
    }

    /// Exact `⟨ψ|O|ψ⟩` of an observable on the state's qubits (at most 64, the
    /// `PauliString` limit): each term is +1, −1 or 0 times its coefficient, summed in
    /// term order.
    pub fn expectation_of(&mut self, observable: &Observable) -> Result<f64, SimError> {
        if observable.num_qubits() != self.n {
            return Err(SimError::ObservableSizeMismatch {
                state: self.n,
                observable: observable.num_qubits(),
            });
        }
        let w = self.words;
        let mut total = 0.0;
        for (coeff, pauli) in observable.terms() {
            // At most 64 qubits, so the masks are the first (and only) word.
            let (mut px, mut pz) = (vec![0u64; w], vec![0u64; w]);
            px[0] = pauli.x_mask();
            pz[0] = pauli.z_mask();
            total += coeff * f64::from(self.pauli_expectation(&px, &pz));
        }
        Ok(total)
    }

    /// `⟨ψ|P|ψ⟩` (+1, −1 or 0) of the Pauli with X bits `px` and Z bits `pz` (Y sets
    /// both), `words` words each. Uses only the scratch row.
    fn pauli_expectation(&mut self, px: &[u64], pz: &[u64]) -> i8 {
        let (n, w) = (self.n, self.words);
        let anticommutes = |s: &Self, row: usize| {
            (0..w)
                .map(|k| {
                    (s.x[row * w + k] & pz[k]).count_ones()
                        + (s.z[row * w + k] & px[k]).count_ones()
                })
                .sum::<u32>()
                % 2
                == 1
        };
        if (n..2 * n).any(|row| anticommutes(self, row)) {
            return 0;
        }
        // P is ± a product of stabilizers: those whose destabilizer anticommutes with P.
        let scratch = 2 * n;
        self.clear_row(scratch);
        for i in 0..n {
            if anticommutes(self, i) {
                self.rowsum(scratch, i + n);
            }
        }
        debug_assert!(
            self.x[scratch * w..(scratch + 1) * w] == px[..]
                && self.z[scratch * w..(scratch + 1) * w] == pz[..],
            "a Pauli commuting with every stabilizer is in the stabilizer group"
        );
        if self.r[scratch] {
            -1
        } else {
            1
        }
    }

    /// Probability that measuring `q` gives 1: 0, ½ or 1, from `⟨Z_q⟩`, without
    /// collapsing the state or drawing.
    pub fn probability(&mut self, q: Qubit) -> Result<f64, SimError> {
        if q >= self.n {
            return Err(SimError::QubitOutOfRange {
                qubit: q,
                num_qubits: self.n,
            });
        }
        let w = self.words;
        let px = vec![0u64; w];
        let mut pz = vec![0u64; w];
        pz[q / 64] |= 1 << (q % 64);
        Ok((1.0 - f64::from(self.pauli_expectation(&px, &pz))) / 2.0)
    }

    /// The basis states with nonzero amplitude, as `x0 ⊕ span(a_1 … a_k)`: a basis
    /// state `x0` of the support and k stabilizers `(a, b, sign)` with independent X
    /// parts `a`, Z parts `b` and sign bit, k ≥ 0. Needs n ≤ 64 (one word per row).
    ///
    /// The support is a coset of the span of the stabilizer group's X parts, and each
    /// stabilizer `g` maps the amplitude at `y` to the one at `y ⊕ a`. Costs O(n³/64).
    fn support(&self) -> (u64, Vec<(u64, u64, bool)>) {
        debug_assert!(self.n <= 64, "one word per row");
        let n = self.n;
        // A basis state with nonzero amplitude: measure every qubit, taking 0 for each
        // random outcome.
        let mut probe = self.clone();
        let mut x0 = 0u64;
        for q in 0..n {
            let bit = match probe.measure_start(q) {
                Ok(row) => {
                    probe.r[row] = false;
                    false
                }
                Err(bit) => bit,
            };
            x0 |= u64::from(bit) << q;
        }
        // Gaussian elimination of the stabilizers on their X parts.
        let mut s = self.clone();
        let mut pivots: Vec<usize> = Vec::new();
        for q in 0..n {
            let has_x = |s: &Self, row: usize| s.x[row] >> q & 1 == 1;
            let Some(pivot) = (n..2 * n).find(|&row| !pivots.contains(&row) && has_x(&s, row))
            else {
                continue;
            };
            for row in n..2 * n {
                if row != pivot && has_x(&s, row) {
                    s.rowsum(row, pivot);
                }
            }
            pivots.push(pivot);
        }
        let gens = pivots
            .into_iter()
            .map(|row| (s.x[row], s.z[row], s.r[row]))
            .collect();
        (x0, gens)
    }

    /// Calls `visit(index, phase)` once for every basis state with nonzero amplitude,
    /// where the amplitude is `i^phase · 2^(−k/2)` up to one global phase shared by all
    /// (k = the number of generators). Gray-code order from `x0`.
    fn walk_support(x0: u64, gens: &[(u64, u64, bool)], mut visit: impl FnMut(u64, u8)) {
        let (mut y, mut phase) = (x0, 0u8);
        visit(y, phase);
        for i in 1..1u64 << gens.len() {
            let (a, b, sign) = gens[i.trailing_zeros() as usize];
            // g = (−1)^sign · i^{|a∧b|} X^a Z^b fixes ψ, so ψ(y ⊕ a) = g's factor at y · ψ(y).
            let factor = 2 * u32::from(sign) + (a & b).count_ones() + 2 * (b & y).count_ones();
            // `factor % 4` is below 4, so the cast is exact.
            phase = (phase + (factor % 4) as u8) % 4;
            y ^= a;
            visit(y, phase);
        }
    }

    /// The probability of each basis state (qubit `q` is bit `q` of the index), without
    /// drawing: 2^−k on the 2^k basis states of the support. Needs n ≤ 30.
    pub fn probabilities(&self) -> Result<Vec<f64>, SimError> {
        let n = self.dense_size()?;
        let (x0, gens) = self.support();
        let k = i32::try_from(gens.len()).expect("at most n ≤ 30 generators");
        let p = 0.5f64.powi(k);
        let mut probs = vec![0.0; 1 << n];
        // Indices are below 2^n ≤ 2^30, so they fit in usize.
        Self::walk_support(x0, &gens, |y, _| probs[y as usize] = p);
        Ok(probs)
    }

    /// The amplitudes (qubit `q` is bit `q` of the index), without drawing. A tableau
    /// does not track the global phase, so it is fixed here: the nonzero amplitude
    /// with the smallest index is real and positive. Needs n ≤ 30.
    pub fn amplitudes(&self) -> Result<Vec<Complex64>, SimError> {
        let n = self.dense_size()?;
        let (x0, gens) = self.support();
        let k = i32::try_from(gens.len()).expect("at most n ≤ 30 generators");
        let mut first = (u64::MAX, 0u8);
        Self::walk_support(x0, &gens, |y, phase| {
            if y < first.0 {
                first = (y, phase);
            }
        });
        let magnitude = 0.5f64.powi(k).sqrt();
        let units = [
            Complex64::new(magnitude, 0.0),
            Complex64::new(0.0, magnitude),
            Complex64::new(-magnitude, 0.0),
            Complex64::new(0.0, -magnitude),
        ];
        let mut amps = vec![Complex64::new(0.0, 0.0); 1 << n];
        Self::walk_support(x0, &gens, |y, phase| {
            amps[y as usize] = units[usize::from((phase + 4 - first.1) % 4)];
        });
        Ok(amps)
    }

    /// The qubit count when a 2^n-entry peek fits ([`StateVector::HARD_MAX_QUBITS`]).
    fn dense_size(&self) -> Result<usize, SimError> {
        if self.n > StateVector::HARD_MAX_QUBITS {
            return Err(SimError::TooManyQubits {
                requested: self.n,
                max: StateVector::HARD_MAX_QUBITS,
            });
        }
        Ok(self.n)
    }

    /// Draws `shots` outcomes of measuring every qubit (entry `q` of each is qubit
    /// `q`) without collapsing the state: per shot, one `next_f64() < 0.5` draw for
    /// each qubit whose outcome is random given the ones before it, in qubit order —
    /// the draws of measuring a copy qubit by qubit.
    pub fn sample(&self, shots: usize, rng: &mut dyn RandomSource) -> Vec<Vec<bool>> {
        let all: Vec<(Qubit, usize)> = (0..self.n).map(|q| (q, q)).collect();
        let plan = self.measure_plan(&all);
        let mut bits = Vec::new();
        (0..shots)
            .map(|_| {
                let mut clbits = vec![false; self.n];
                plan.sample(rng, &mut bits, &mut clbits);
                clbits
            })
            .collect()
    }

    /// Fails with [`SimError::NotClifford`] (the index of the first op that is not
    /// Clifford) unless every op of the bound `circuit` runs on a tableau.
    pub fn check_clifford(circuit: &Circuit) -> Result<(), SimError> {
        compile(circuit).map(|_| ())
    }

    /// [`StabilizerState::run_circuit`] with the Pauli gate errors and readout errors of
    /// `noise`, drawn from `rng` exactly as one shot of a noisy [`StabilizerBackend`]
    /// draws them: one draw per noisy op in op order, then the run's own draws, then one
    /// per measured clbit with a readout error. Readout errors change the returned bits,
    /// never the state. Fails without touching the state or drawing when an op is not
    /// Clifford or the model has Kraus channels ([`SimError::UnsupportedNoise`]).
    pub fn run_circuit_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_with_noise_carrying(
            circuit,
            noise,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`StabilizerState::run_circuit_with_noise`] on a classical state carried from
    /// earlier runs, as [`crate::StateVector::run_circuit_with_noise_carrying`]: the
    /// register starts as `clbits` and the variables as `values`, both hold the end of
    /// the run, and readout errors touch only the clbits the circuit measures.
    pub fn run_circuit_with_noise_carrying(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.n {
            return Err(SimError::CircuitSizeMismatch {
                state: self.n,
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        if noise.has_kraus() {
            return Err(SimError::UnsupportedNoise);
        }
        // Compile the circuit itself first, so errors name its own op indices.
        let mut program = compile(circuit)?;
        crate::check_classical(circuit, clbits, values)?;
        let mut gate_noise = None;
        if noise.has_gate_errors() {
            if circuit.has_loops() {
                // A loop's draws depend on its path: sample each op's errors when it runs.
                program = compile_marked(circuit, true)?;
                gate_noise = Some(noise);
            } else {
                program = compile(&noise.sample_errors(circuit, rng)?)?;
            }
        }
        let readout = circuit.has_conditions().then_some(noise);
        self.run(&program, rng, clbits, values, readout, gate_noise)?;
        noise.misread(clbits, &noise::measured_clbits(circuit), rng);
        Ok(())
    }

    /// Runs a bound Clifford `circuit` on the same number of qubits, continuing from
    /// the current state, and returns its classical register. Fails without touching
    /// the state if an op is not Clifford.
    pub fn run_circuit(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        let mut clbits = vec![false; circuit.num_clbits()];
        self.run_circuit_carrying(
            circuit,
            rng,
            &mut clbits,
            &mut crate::initial_values(circuit),
        )?;
        Ok(clbits)
    }

    /// [`StabilizerState::run_circuit`] on a carried classical state, as
    /// [`crate::StateVector::run_circuit_carrying`].
    pub fn run_circuit_carrying(
        &mut self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError> {
        if circuit.num_qubits() != self.n {
            return Err(SimError::CircuitSizeMismatch {
                state: self.n,
                circuit: circuit.num_qubits(),
            });
        }
        statevector::check_bound(circuit)?;
        let program = compile(circuit)?;
        crate::check_classical(circuit, clbits, values)?;
        self.run(&program, rng, clbits, values, None, None)
    }

    /// Runs `program`; its variables start as `values` (one per `Program::decls`) and
    /// hold their final values at the end.
    fn run(
        &mut self,
        program: &Program,
        rng: &mut dyn RandomSource,
        clbits: &mut [bool],
        values: &mut [u64],
        readout: Option<&NoiseModel>,
        gate_noise: Option<&NoiseModel>,
    ) -> Result<(), SimError> {
        let mut cursor = Cursor::new(program, readout);
        cursor.gate_noise = gate_noise;
        cursor.values.copy_from_slice(values);
        loop {
            let outcome = match cursor.advance(self, clbits, Some(&mut *rng))? {
                Point::End => {
                    values.copy_from_slice(&cursor.values);
                    return Ok(());
                }
                // `r · (0.5 + 0.5) < 0.5` is `r < 0.5`, the draw of `measure`.
                Point::Draw { p0, p1 } => branch::draw(rng, p0, p1),
                Point::Fixed(bit) => bit,
            };
            cursor.resolve(self, outcome, clbits);
        }
    }

    fn apply(&mut self, step: Step) {
        match step {
            Step::H(q) => self.h(q),
            Step::S(q) => self.s(q),
            Step::X(q) => self.pauli(q, true, false),
            Step::Y(q) => self.pauli(q, true, true),
            Step::Z(q) => self.pauli(q, false, true),
            Step::Cx(a, b) => self.cx(a, b),
            Step::Cz(a, b) => self.cz(a, b),
            Step::Swap(a, b) => self.swap(a, b),
            Step::Measure(..)
            | Step::Reset(..)
            | Step::If { .. }
            | Step::Jump(_)
            | Step::LoopEnter { .. }
            | Step::ForTest { .. }
            | Step::WhileTest { .. }
            | Step::Switch(_)
            | Step::Store(_)
            | Step::Noise(_) => unreachable!("handled by the cursor"),
        }
    }
}

/// A position in a compiled circuit, stopped at measurements and resets so their
/// outcome can be drawn or taken from an outcome tree.
#[derive(Clone)]
struct Cursor<'s> {
    program: &'s Program,
    next: usize,
    /// The step stopped at, and the row whose sign a random outcome sets.
    pending: Option<(Step, Option<usize>)>,
    /// Readout errors drawn at each measurement (circuits with conditional blocks,
    /// D3 of `docs/dynamic-circuits.md`), and the flip still to draw / being drawn.
    readout: Option<&'s NoiseModel>,
    flip: Option<(usize, f64)>,
    flipping: Option<usize>,
    worked: bool,
    /// Per loop: a `For`'s iterations left, a `While`'s iterations in this entry.
    counters: Vec<u64>,
    /// The model whose errors [`Step::Noise`] samples (runs given an RNG only).
    gate_noise: Option<&'s NoiseModel>,
    /// The variables' values (`Program::decls`), a function of the path taken.
    values: Vec<u64>,
}

impl<'s> Cursor<'s> {
    fn new(program: &'s Program, readout: Option<&'s NoiseModel>) -> Self {
        Cursor {
            program,
            next: 0,
            pending: None,
            readout,
            flip: None,
            flipping: None,
            worked: false,
            counters: vec![0; program.loops],
            gate_noise: None,
            values: program.decls.iter().map(|d| d.init).collect(),
        }
    }

    fn env<'a>(&'a self, register: &'a [bool]) -> Env<'a> {
        Env {
            register,
            decls: &self.program.decls,
            values: &self.values,
        }
    }

    /// Runs steps up to the next measurement or reset; conditions, `while` checks and
    /// switches read `register`. Stabilizer runs take no `SimOptions`: a `While` entry
    /// fails past [`crate::DEFAULT_MAX_WHILE_ITERATIONS`] iterations.
    fn advance(
        &mut self,
        state: &mut StabilizerState,
        register: &mut [bool],
        mut rng: Option<&mut dyn RandomSource>,
    ) -> Result<Point, SimError> {
        debug_assert!(self.pending.is_none(), "resolve the last point first");
        debug_assert!(self.flipping.is_none(), "resolve the last point first");
        self.worked = false;
        if let Some((clbit, p)) = self.flip.take() {
            self.flipping = Some(clbit);
            return Ok(Point::Draw { p0: 1.0 - p, p1: p });
        }
        while let Some(&step) = self.program.steps.get(self.next) {
            self.next += 1;
            let q = match step {
                Step::Measure(q, _) | Step::Reset(q) => q,
                Step::If { cond, else_at } => {
                    if !self.program.conditions[cond].eval(&self.env(register))? {
                        self.next = else_at;
                    }
                    continue;
                }
                Step::Jump(to) => {
                    self.next = to;
                    continue;
                }
                Step::LoopEnter { id, count } => {
                    self.counters[id] = count;
                    continue;
                }
                Step::ForTest { id, exit } => {
                    if self.counters[id] == 0 {
                        self.next = exit;
                    } else {
                        self.counters[id] -= 1;
                    }
                    continue;
                }
                Step::WhileTest { id, cond, exit } => {
                    if !self.program.conditions[cond].eval(&self.env(register))? {
                        self.next = exit;
                    } else if self.counters[id] >= crate::DEFAULT_MAX_WHILE_ITERATIONS {
                        return Err(SimError::LoopLimit {
                            max: crate::DEFAULT_MAX_WHILE_ITERATIONS,
                        });
                    } else {
                        self.counters[id] += 1;
                    }
                    continue;
                }
                Step::Noise(id) => {
                    let (Some(model), Some(rng)) = (self.gate_noise, rng.as_deref_mut()) else {
                        debug_assert!(false, "noise marks need a model and an RNG");
                        continue;
                    };
                    for error in model.pauli_errors(&self.program.noisy[id], rng)? {
                        if let Op::Gate { gate, target } = error {
                            self.worked = true;
                            state.apply(match gate {
                                Gate::X => Step::X(target),
                                Gate::Y => Step::Y(target),
                                Gate::Z => Step::Z(target),
                                _ => continue,
                            });
                        }
                    }
                    continue;
                }
                Step::Store(id) => {
                    let (target, expr) = &self.program.stores[id];
                    let v = expr.eval(&self.env(register))?;
                    match target {
                        Target::Var(var) => self.values[var.0 as usize] = v,
                        Target::Clbit(c) => register[*c] = v != 0,
                        Target::Register(clbits) => {
                            for (i, &c) in clbits.iter().enumerate() {
                                register[c] = v >> i & 1 == 1;
                            }
                        }
                    }
                    continue;
                }
                Step::Switch(id) => {
                    let table = &self.program.switches[id];
                    let value = table.value.eval(&self.env(register))?;
                    self.next = table
                        .cases
                        .iter()
                        .find(|(values, _)| values.contains(&value))
                        .map_or(table.default, |&(_, at)| at);
                    continue;
                }
                _ => {
                    self.worked = true;
                    state.apply(step);
                    continue;
                }
            };
            return Ok(match state.measure_start(q) {
                Ok(row) => {
                    self.pending = Some((step, Some(row)));
                    Point::Draw { p0: 0.5, p1: 0.5 }
                }
                Err(bit) => {
                    self.pending = Some((step, None));
                    Point::Fixed(bit)
                }
            });
        }
        Ok(Point::End)
    }

    fn resolve(&mut self, state: &mut StabilizerState, outcome: bool, clbits: &mut [bool]) {
        if let Some(clbit) = self.flipping.take() {
            if outcome {
                clbits[clbit] = !clbits[clbit];
            }
            return;
        }
        let Some((step, row)) = self.pending.take() else {
            debug_assert!(false, "resolve called without a pending point");
            return;
        };
        if let Some(row) = row {
            state.r[row] = outcome;
        }
        match step {
            Step::Measure(q, clbit) => {
                clbits[clbit] = outcome;
                self.flip = self
                    .readout
                    .and_then(|m| m.flip_probability(q, outcome))
                    .map(|p| (clbit, p));
            }
            Step::Reset(q) if outcome => state.pauli(q, true, false),
            _ => {}
        }
    }
}

/// A tableau and its cursor, for the outcome tree of
/// [`StabilizerBackend::run_shots`].
#[derive(Clone)]
struct Walker<'s> {
    state: StabilizerState,
    cursor: Cursor<'s>,
    clbits: Vec<bool>,
}

impl branch::Walker for Walker<'_> {
    fn advance(&mut self) -> Result<Point, SimError> {
        // Outcome trees run only circuits without gate errors: no noise marks.
        self.cursor.advance(&mut self.state, &mut self.clbits, None)
    }

    fn resolve(&mut self, outcome: bool) {
        self.cursor
            .resolve(&mut self.state, outcome, &mut self.clbits);
    }

    fn clbits(&self) -> &[bool] {
        &self.clbits
    }

    fn bytes(&self) -> usize {
        8 * (self.state.x.len() + self.state.z.len()) + self.state.r.len()
    }

    fn worked(&self) -> bool {
        self.cursor.worked
    }
}

/// How one terminal measurement's outcome is formed from a shot's random bits.
#[derive(Clone, Copy, Debug)]
enum Outcome {
    /// Random bit `j` itself.
    Random(usize),
    /// `constant`, XOR the parity of the random bits in form `parity` if any.
    Fixed {
        constant: bool,
        parity: Option<usize>,
    },
}

/// Terminal measurements of a fixed stabilizer state as an affine map over GF(2) from
/// the shot's random bits to its clbits ([`StabilizerState::measure_plan`]).
#[derive(Clone, Debug)]
struct MeasurePlan {
    /// Random bits per shot.
    random: usize,
    /// `u64` words per form.
    words: usize,
    /// Per measurement, in circuit order: its clbit and how its outcome is formed.
    outcomes: Vec<(usize, Outcome)>,
    /// Parity masks over the random bits, `words` words each.
    forms: Vec<u64>,
}

impl MeasurePlan {
    /// One shot: draws the random bits in measurement order, one `next_f64() < 0.5` each
    /// as [`StabilizerState::measure`] does, then writes every measured clbit. `bits`
    /// is scratch space reused across shots. O(m · r / 64) for m measurements and r
    /// random bits, against O(m · n² / 64) for measuring the tableau.
    fn sample(&self, rng: &mut dyn RandomSource, bits: &mut Vec<u64>, clbits: &mut [bool]) {
        bits.clear();
        bits.resize(self.words, 0);
        for j in 0..self.random {
            if rng.next_f64() < 0.5 {
                bits[j / 64] |= 1 << (j % 64);
            }
        }
        for &(clbit, outcome) in &self.outcomes {
            clbits[clbit] = match outcome {
                Outcome::Random(j) => bits[j / 64] >> (j % 64) & 1 == 1,
                Outcome::Fixed { constant, parity } => {
                    let odd = parity.is_some_and(|f| {
                        let form = &self.forms[f * self.words..(f + 1) * self.words];
                        form.iter()
                            .zip(bits.iter())
                            .map(|(a, b)| (a & b).count_ones())
                            .sum::<u32>()
                            % 2
                            == 1
                    });
                    constant ^ odd
                }
            };
        }
    }
}

/// Backend for Clifford circuits on up to `max_qubits` qubits (default 10 000, about
/// 25 MiB of tableau), with Pauli gate errors and readout errors from a [`NoiseModel`].
#[derive(Clone, Debug)]
pub struct StabilizerBackend {
    max_qubits: usize,
    noise: Option<NoiseModel>,
}

impl StabilizerBackend {
    /// The default qubit cap (about 25 MiB of tableau), also the cap of a stabilizer
    /// `Session`.
    pub const DEFAULT_MAX_QUBITS: usize = 10_000;

    pub fn with_max_qubits(max_qubits: usize) -> Self {
        StabilizerBackend {
            max_qubits,
            noise: None,
        }
    }

    /// The same backend with Pauli gate errors and readout errors. Kraus channels are not
    /// Clifford; circuits run with them fail with [`SimError::UnsupportedNoise`].
    pub fn with_noise(mut self, noise: NoiseModel) -> Self {
        self.noise = Some(noise);
        self
    }

    fn check(&self, circuit: &Circuit) -> Result<(), SimError> {
        if circuit.num_qubits() > self.max_qubits {
            return Err(SimError::TooManyQubits {
                requested: circuit.num_qubits(),
                max: self.max_qubits,
            });
        }
        statevector::check_bound(circuit)?;
        if self.noise.as_ref().is_some_and(NoiseModel::has_kraus) {
            return Err(SimError::UnsupportedNoise);
        }
        Ok(())
    }

    fn gate_noise(&self) -> bool {
        self.noise.as_ref().is_some_and(NoiseModel::has_gate_errors)
    }

    /// Shots of a circuit without gate errors through an outcome tree of at most
    /// `budget` bytes; the same bits as [`Backend::run_shot`] per shot.
    pub(crate) fn run_tree(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
        budget: usize,
    ) -> Result<(), SimError> {
        if shots == 0 {
            return Ok(());
        }
        self.check(circuit)?;
        let program = compile(circuit)?;
        let measured = noise::measured_clbits(circuit);
        let readout = self.noise.as_ref().filter(|_| circuit.has_conditions());
        let fresh = || {
            Ok(Walker {
                state: StabilizerState::zero(circuit.num_qubits()),
                cursor: Cursor::new(&program, readout),
                clbits: vec![false; circuit.num_clbits()],
            })
        };
        let mut finish = |clbits: &mut [bool], rng: &mut dyn RandomSource| {
            if let Some(noise) = &self.noise {
                noise.misread(clbits, &measured, rng);
            }
        };
        branch::run_tree(&fresh, shots, budget, rng, &mut finish, record)
    }
}

impl Default for StabilizerBackend {
    fn default() -> Self {
        Self::with_max_qubits(Self::DEFAULT_MAX_QUBITS)
    }
}

impl Backend for StabilizerBackend {
    fn name(&self) -> &str {
        "stabilizer"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_qubits: self.max_qubits,
            mid_circuit_measurement: true,
            noise: true,
        }
    }

    fn run_shot(
        &self,
        circuit: &Circuit,
        rng: &mut dyn RandomSource,
    ) -> Result<Vec<bool>, SimError> {
        self.check(circuit)?;
        let mut state = StabilizerState::zero(circuit.num_qubits());
        match &self.noise {
            Some(noise) => state.run_circuit_with_noise(circuit, noise, rng),
            None => state.run_circuit(circuit, rng),
        }
    }

    /// With terminal measurements and no gate errors, runs the gates once, measures the
    /// resulting state once symbolically ([`MeasurePlan`]) and evaluates that plan for
    /// every shot; otherwise runs shot by shot. Both give the same bits for the same
    /// seed as measuring a copy of the state for every shot.
    fn run_shots(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut dyn RandomSource,
        record: &mut dyn FnMut(&[bool]),
    ) -> Result<(), SimError> {
        let terminal = if self.gate_noise() {
            None
        } else {
            crate::terminal_measurements(circuit)
        };
        let Some(measurements) = terminal else {
            if self.gate_noise() {
                for _ in 0..shots {
                    record(&self.run_shot(circuit, rng)?);
                }
                return Ok(());
            }
            return self.run_tree(circuit, shots, rng, record, branch::TREE_BUDGET_BYTES);
        };
        if shots == 0 {
            return Ok(());
        }
        self.check(circuit)?;
        // Terminal measurements: no conditional block, so the program is straight-line.
        let gates = Program {
            steps: compile(circuit)?
                .steps
                .into_iter()
                .filter(|s| !matches!(s, Step::Measure(..)))
                .collect(),
            ..Program::default()
        };
        let mut prepared = StabilizerState::zero(circuit.num_qubits());
        prepared.run(&gates, rng, &mut [], &mut [], None, None)?;
        let plan = prepared.measure_plan(&measurements);
        let measured = noise::measured_clbits(circuit);
        let mut clbits = vec![false; circuit.num_clbits()];
        let mut bits = Vec::new();
        for _ in 0..shots {
            plan.sample(rng, &mut bits, &mut clbits);
            if let Some(noise) = &self.noise {
                noise.misread(&mut clbits, &measured, rng);
            }
            record(&clbits);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ReadoutError, SeededRng};

    fn pick(rng: &mut SeededRng, k: usize) -> usize {
        // `next_f64` is in [0, 1), so the product is below `k`.
        (rng.next_f64() * k as f64) as usize
    }

    /// A random Clifford state on `n` qubits from `4n` H, S, X/Y/Z and CX steps.
    fn random_state(n: usize, rng: &mut SeededRng) -> StabilizerState {
        let mut s = StabilizerState::zero(n);
        for _ in 0..4 * n {
            let q = pick(rng, n);
            match pick(rng, 6) {
                0 => s.h(q),
                1 => s.s(q),
                2 => s.pauli(q, true, false),
                3 => s.pauli(q, true, true),
                4 => s.pauli(q, false, true),
                _ if n > 1 => s.cx(q, (q + 1 + pick(rng, n - 1)) % n),
                _ => s.h(q),
            }
        }
        s
    }

    /// Every qubit once in a shuffled order, then `n / 3` repeats, on random clbits
    /// (some written twice).
    fn random_measurements(n: usize, rng: &mut SeededRng) -> Vec<(Qubit, usize)> {
        let mut qubits: Vec<Qubit> = (0..n).collect();
        for i in (1..n).rev() {
            qubits.swap(i, pick(rng, i + 1));
        }
        for _ in 0..n / 3 {
            qubits.push(pick(rng, n));
        }
        qubits.into_iter().map(|q| (q, pick(rng, n + 2))).collect()
    }

    #[test]
    fn plan_gives_the_same_bits_and_draws_as_measuring_a_copy() {
        let mut gen = SeededRng::new(31);
        for n in [1, 2, 3, 7, 63, 64, 65, 130] {
            for case in 0..3 {
                let state = random_state(n, &mut gen);
                let measurements = random_measurements(n, &mut gen);
                let plan = state.measure_plan(&measurements);
                let seed = 1000 + case;
                let (mut old_rng, mut new_rng) = (SeededRng::new(seed), SeededRng::new(seed));
                let (mut old, mut new) = (vec![false; n + 2], vec![false; n + 2]);
                let mut bits = Vec::new();
                for shot in 0..40 {
                    let mut copy = state.clone();
                    for &(q, c) in &measurements {
                        old[c] = copy.measure(q, &mut old_rng);
                    }
                    plan.sample(&mut new_rng, &mut bits, &mut new);
                    assert_eq!(old, new, "n = {n}, case {case}, shot {shot}");
                }
                assert_eq!(
                    old_rng.next_f64(),
                    new_rng.next_f64(),
                    "n = {n}, case {case}: same number of draws"
                );
            }
        }
    }

    #[test]
    fn backend_shots_match_the_per_shot_path_with_readout_noise() {
        let n = 70;
        let mut gen = SeededRng::new(5);
        let mut c = Circuit::new(n, n + 1);
        for _ in 0..6 * n {
            let q = pick(&mut gen, n);
            match pick(&mut gen, 3) {
                0 => c.h(q),
                1 => c.s(q),
                _ => c.cx(q, (q + 1 + pick(&mut gen, n - 1)) % n),
            }
            .unwrap();
        }
        for (q, clbit) in random_measurements(n, &mut gen) {
            c.measure(q, clbit.min(n)).unwrap();
        }
        let noise = NoiseModel::new().with_readout_error(ReadoutError::new(0.1, 0.2).unwrap());
        let backend = StabilizerBackend::default().with_noise(noise.clone());
        let mut fast = Vec::new();
        let mut rng = SeededRng::new(77);
        backend
            .run_shots(&c, 60, &mut rng, &mut |b| fast.push(b.to_vec()))
            .unwrap();
        // Reference: prepare once, then measure a fresh copy for every shot.
        let gates = Program {
            steps: compile(&c)
                .unwrap()
                .steps
                .into_iter()
                .filter(|s| !matches!(s, Step::Measure(..)))
                .collect(),
            ..Program::default()
        };
        let mut want_rng = SeededRng::new(77);
        let mut prepared = StabilizerState::zero(n);
        prepared
            .run(&gates, &mut want_rng, &mut [], &mut [], None, None)
            .unwrap();
        let measurements = crate::terminal_measurements(&c).unwrap();
        let measured = noise::measured_clbits(&c);
        let mut clbits = vec![false; n + 1];
        for (shot, got) in fast.iter().enumerate() {
            let mut copy = prepared.clone();
            for &(q, cb) in &measurements {
                clbits[cb] = copy.measure(q, &mut want_rng);
            }
            noise.misread(&mut clbits, &measured, &mut want_rng);
            assert_eq!(got, &clbits, "shot {shot}");
        }
        assert_eq!(rng.next_f64(), want_rng.next_f64(), "same number of draws");
    }
}
