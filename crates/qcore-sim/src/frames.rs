//! Program order through control flow: conditional blocks (M11,
//! `docs/dynamic-circuits.md`), loops, switches and loop jumps (M12,
//! `docs/control-flow.md`).

use crate::SimError;
use qcore_ir::{Angle, Condition, Env, Op, Target, VarDecl};
use std::borrow::Cow;

/// What an open body is, and what happens at its end.
#[derive(Clone, Debug)]
enum Kind<'c> {
    /// The circuit's own ops, or a body an `IfElse` or `Switch` selected: closes.
    Body,
    /// A `For` body: `left` iterations still to run after the current one, whose loop
    /// value is `value`; the next one's is `value + step`.
    For { left: u64, value: i64, step: i64 },
    /// A `While` body: its condition is checked again; `iterations` counts the
    /// iterations of this entry so far.
    While {
        condition: &'c Condition,
        iterations: u64,
    },
}

/// One open body: its ops, the index of the next op, its kind.
#[derive(Clone, Debug)]
struct Frame<'c> {
    ops: &'c [Op],
    next: usize,
    kind: Kind<'c>,
}

/// A position in a circuit's ops that steps into the bodies control flow selects.
///
/// [`Frames::next`] never returns a block op, `Break` or `Continue`: a block is
/// replaced, when it is reached, by the body its condition, loop or register value
/// selects at that point, and the jumps move the position. A cursor that takes its ops
/// from here runs exactly the ops of the path, in order, so a control-flow run applies
/// the same kernels as the straight-line circuit of that path.
#[derive(Clone, Debug)]
pub(crate) struct Frames<'c> {
    /// The open bodies, the circuit's ops at the bottom.
    stack: Vec<Frame<'c>>,
    /// The most iterations one entry of a `While` may run.
    max_while_iterations: u64,
    /// The circuit's variable declarations, and their current values: the classical
    /// state beside the clbit register (M15). A value is a function of the path taken,
    /// so a cursor cloned at a branch carries its own.
    decls: &'c [VarDecl],
    values: Vec<u64>,
}

impl<'c> Frames<'c> {
    /// A cursor at the start of `ops`; every variable of `decls` holds its initial value.
    #[cfg(test)]
    pub(crate) fn new(ops: &'c [Op], max_while_iterations: u64, decls: &'c [VarDecl]) -> Self {
        Self::with_values(
            ops,
            max_while_iterations,
            decls,
            decls.iter().map(|d| d.init).collect(),
        )
    }

    /// A cursor at the start of `ops` whose variables hold `values` (one per entry of
    /// `decls`, each fitting its type): the values a session carries from earlier calls
    /// (`docs/session-state.md`, D4).
    pub(crate) fn with_values(
        ops: &'c [Op],
        max_while_iterations: u64,
        decls: &'c [VarDecl],
        values: Vec<u64>,
    ) -> Self {
        debug_assert_eq!(values.len(), decls.len(), "one value per declaration");
        Frames {
            decls,
            values,
            stack: vec![Frame {
                ops,
                next: 0,
                kind: Kind::Body,
            }],
            max_while_iterations,
        }
    }

    /// The variables' current values, in declaration order.
    pub(crate) fn values(&self) -> &[u64] {
        &self.values
    }

    /// True when the position is inside the body of a `While`, at any depth.
    pub(crate) fn in_while(&self) -> bool {
        self.stack
            .iter()
            .any(|f| matches!(f.kind, Kind::While { .. }))
    }

    /// The next op of the path, evaluating each condition and switch on `register` and
    /// the variables when its block is reached and carrying out each `Store` (which may
    /// write `register`); `None` at the end of the circuit. Fails when a
    /// `While` entry would start more than `max_while_iterations` iterations.
    pub(crate) fn next(&mut self, register: &mut [bool]) -> Result<Option<Cow<'c, Op>>, SimError> {
        self.next_with(register, |_| Ok(()))
    }

    /// [`Self::next`], calling `before_read` with `register` right before each
    /// evaluation that reads it: an `IfElse` or `While` condition (a `while` check at
    /// the end of its body included), a `Switch` value or a `Store` value. One call of
    /// `next` may evaluate several (a body that closes, then the check or block after
    /// it). A caller that holds measurements back runs them in `before_read`, so every
    /// read sees them; an error from `before_read` is returned before the evaluation.
    pub(crate) fn next_with(
        &mut self,
        register: &mut [bool],
        mut before_read: impl FnMut(&mut [bool]) -> Result<(), SimError>,
    ) -> Result<Option<Cow<'c, Op>>, SimError> {
        loop {
            let Some(top) = self.stack.last_mut() else {
                return Ok(None);
            };
            let ops: &'c [Op] = top.ops;
            let Some(op) = ops.get(top.next) else {
                if matches!(top.kind, Kind::While { .. }) {
                    before_read(register)?;
                }
                self.end_of_body(register)?;
                continue;
            };
            top.next += 1;
            match op {
                Op::IfElse {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    before_read(register)?;
                    let body = if self.holds(condition, register)? {
                        then_ops
                    } else {
                        else_ops
                    };
                    self.open(body, Kind::Body);
                }
                Op::While { condition, body } => {
                    before_read(register)?;
                    if self.holds(condition, register)? {
                        self.check_iterations(1)?;
                        self.open(
                            body,
                            Kind::While {
                                condition,
                                iterations: 1,
                            },
                        );
                    }
                }
                Op::For { range, body } => {
                    let len = range.len();
                    if len > 0 {
                        self.open(
                            body,
                            Kind::For {
                                left: len - 1,
                                value: range.start,
                                step: range.step,
                            },
                        );
                    }
                }
                Op::Switch {
                    value,
                    cases,
                    default,
                } => {
                    before_read(register)?;
                    let value = value.eval(&self.env(register))?;
                    let body = cases
                        .iter()
                        .find(|c| c.values.contains(&value))
                        .map_or(default.as_slice(), |c| c.body.as_slice());
                    self.open(body, Kind::Body);
                }
                Op::Store { target, value } => {
                    before_read(register)?;
                    let v = value.eval(&self.env(register))?;
                    match target {
                        Target::Var(var) => self.values[var.0 as usize] = v,
                        Target::Clbit(c) => register[*c] = v != 0,
                        Target::Register(clbits) => {
                            for (i, &c) in clbits.iter().enumerate() {
                                register[c] = v >> i & 1 == 1;
                            }
                        }
                    }
                }
                Op::Break => {
                    self.unwind_to_loop()?;
                    self.stack.pop();
                }
                Op::Continue => {
                    self.unwind_to_loop()?;
                    if let Some(top) = self.stack.last_mut() {
                        top.next = top.ops.len();
                    }
                }
                _ => return self.bind_loop_angle(op).map(Some),
            }
        }
    }

    /// `op` as it runs here: a gate whose angle is an [`Angle::Loop`] becomes a copy with
    /// the angle bound to the value of its `For` (`docs/classical-extensions.md`, D3), so
    /// what follows sees numeric gates only; every other op is handed out as it is.
    fn bind_loop_angle(&self, op: &'c Op) -> Result<Cow<'c, Op>, SimError> {
        let Some(Angle::Loop { up, .. }) = op.angle() else {
            return Ok(Cow::Borrowed(op));
        };
        let value = self
            .stack
            .iter()
            .rev()
            .filter_map(|f| match f.kind {
                Kind::For { value, .. } => Some(value),
                _ => None,
            })
            .nth(usize::from(up))
            .ok_or(SimError::LoopVarOutOfScope { up })?;
        Ok(Cow::Owned(op.bind_loop_angle(value)))
    }

    fn env<'a>(&'a self, register: &'a [bool]) -> Env<'a> {
        Env {
            register,
            decls: self.decls,
            values: &self.values,
        }
    }

    fn holds(&self, condition: &Condition, register: &[bool]) -> Result<bool, SimError> {
        Ok(condition.eval(&self.env(register))?)
    }

    fn open(&mut self, ops: &'c [Op], kind: Kind<'c>) {
        self.stack.push(Frame { ops, next: 0, kind });
    }

    fn check_iterations(&self, iterations: u64) -> Result<(), SimError> {
        if iterations > self.max_while_iterations {
            return Err(SimError::LoopLimit {
                max: self.max_while_iterations,
            });
        }
        Ok(())
    }

    /// The top body has run its last op: a `For` with iterations left and a `While`
    /// whose condition holds start again, every other body closes.
    fn end_of_body(&mut self, register: &[bool]) -> Result<(), SimError> {
        let top = self.stack.last().expect("called with an open body");
        let again = match top.kind {
            Kind::While { condition, .. } => Some(self.holds(condition, register)?),
            _ => None,
        };
        let top = self.stack.last_mut().expect("called with an open body");
        match top.kind {
            Kind::For { left, value, step } if left > 0 => {
                // Still inside the range: `value + step` is its next value, an `i64`.
                top.kind = Kind::For {
                    left: left - 1,
                    value: value + step,
                    step,
                };
                top.next = 0;
            }
            Kind::While {
                condition,
                iterations,
            } if again == Some(true) => {
                self.check_iterations(iterations + 1)?;
                let top = self.stack.last_mut().expect("still open");
                top.kind = Kind::While {
                    condition,
                    iterations: iterations + 1,
                };
                top.next = 0;
            }
            _ => {
                self.stack.pop();
            }
        }
        Ok(())
    }

    /// Closes the bodies above the innermost loop (`Circuit::push` checked that a jump
    /// sits inside one).
    /// Pops the body frames above the innermost loop. A jump with no loop around it
    /// (only possible at the top level of a [`qcore_ir::Circuit::loop_body`]) fails.
    fn unwind_to_loop(&mut self) -> Result<(), SimError> {
        while matches!(self.stack.last().map(|f| &f.kind), Some(Kind::Body)) {
            self.stack.pop();
        }
        if self.stack.is_empty() {
            return Err(SimError::JumpOutsideLoop);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qcore_ir::{Circuit, Condition, Gate};

    fn x(target: usize) -> Op {
        Op::Gate {
            gate: Gate::X,
            target,
        }
    }

    #[test]
    fn frames_follow_the_selected_bodies() {
        let mut c = Circuit::new(3, 2);
        c.h(0).unwrap();
        c.if_else(
            Condition::bit(0, true),
            vec![
                x(1),
                Op::IfElse {
                    condition: Condition::register(vec![0, 1], 0b01),
                    then_ops: vec![x(2)],
                    else_ops: vec![],
                },
            ],
            vec![x(0)],
        )
        .unwrap();
        c.if_else(Condition::bit(1, true), vec![], vec![]).unwrap();
        c.h(2).unwrap();
        let path = |register: &[bool]| {
            let mut register = register.to_vec();
            let mut f = Frames::new(c.ops(), u64::MAX, c.vars());
            let mut out = Vec::new();
            while let Some(op) = f.next(&mut register).unwrap() {
                out.push(op.into_owned());
            }
            out
        };
        let h = |q| Op::Gate {
            gate: Gate::H,
            target: q,
        };
        assert_eq!(path(&[true, false]), vec![h(0), x(1), x(2), h(2)]);
        assert_eq!(path(&[true, true]), vec![h(0), x(1), h(2)]);
        assert_eq!(path(&[false, true]), vec![h(0), x(0), h(2)]);
    }

    use qcore_ir::{BinaryOp, Case, ClassicalType, Expr, Target, Value};

    fn h(q: usize) -> Op {
        Op::Gate {
            gate: Gate::H,
            target: q,
        }
    }

    fn run(c: &Circuit, register: &mut [bool]) -> Result<Vec<Op>, SimError> {
        let mut f = Frames::new(c.ops(), 100, c.vars());
        let mut out = Vec::new();
        while let Some(op) = f.next(register)? {
            out.push(op.into_owned());
        }
        Ok(out)
    }

    #[test]
    fn variables_steer_loops_stores_and_switches() {
        let u3 = ClassicalType::Uint(3);
        let mut c = Circuit::new(1, 2);
        let n = c.declare_var("n", u3, 0).unwrap();
        let add = |e: Expr| Expr::binary(BinaryOp::Add, e, Expr::uint(1));
        let lt3 = Expr::binary(BinaryOp::Lt, Expr::var(n), Expr::uint(3));
        c.while_loop(
            Condition::expr(lt3),
            vec![
                x(0),
                Op::Store {
                    target: Target::Var(n),
                    value: add(Expr::var(n)),
                },
            ],
        )
        .unwrap();
        // 3 into a two-bit register through a cast: both clbits become 1.
        c.store(
            Target::Register(vec![0, 1]),
            Expr::cast(ClassicalType::Uint(2), Expr::var(n)),
        )
        .unwrap();
        c.switch_on(
            Value::Register(vec![0, 1]),
            vec![Case::new(vec![3], vec![h(0)])],
            vec![x(0)],
        )
        .unwrap();
        // A store into one clbit, read back by an expression condition.
        c.store(Target::Clbit(0), Expr::bool(false)).unwrap();
        c.if_else(
            Condition::expr(Expr::binary(
                BinaryOp::LogicAnd,
                Expr::clbit(1),
                Expr::unary(qcore_ir::UnaryOp::LogicNot, Expr::clbit(0)),
            )),
            vec![h(0)],
            vec![x(0)],
        )
        .unwrap();
        let mut register = [false, false];
        let path = run(&c, &mut register).unwrap();
        assert_eq!(path, vec![x(0), x(0), x(0), h(0), h(0)]);
        assert_eq!(register, [false, true]);
    }

    #[test]
    fn a_zero_divisor_fails_the_run() {
        let mut c = Circuit::new(1, 1);
        let u = ClassicalType::Uint(4);
        let n = c.declare_var("n", u, 5).unwrap();
        c.store(
            Target::Var(n),
            Expr::binary(
                BinaryOp::Div,
                Expr::var(n),
                Expr::binary(BinaryOp::Sub, Expr::var(n), Expr::var(n)),
            ),
        )
        .unwrap();
        assert_eq!(run(&c, &mut [false]).err(), Some(SimError::DivisionByZero));
    }

    #[test]
    fn variables_start_from_their_initial_values_in_every_cursor() {
        let mut c = Circuit::new(1, 1);
        let n = c.declare_var("n", ClassicalType::Uint(2), 2).unwrap();
        c.if_else(
            Condition::expr(Expr::binary(BinaryOp::Eq, Expr::var(n), Expr::uint(2))),
            vec![h(0)],
            vec![x(0)],
        )
        .unwrap();
        // The state belongs to the cursor: a clone carries its own copy.
        let mut a = Frames::new(c.ops(), 10, c.vars());
        let b = a.clone();
        assert_eq!(a.next(&mut [false]).unwrap(), Some(Cow::Borrowed(&h(0))));
        let mut b = b;
        assert_eq!(b.next(&mut [false]).unwrap(), Some(Cow::Borrowed(&h(0))));
    }
}
