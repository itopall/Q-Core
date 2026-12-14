//! Program order through control flow: conditional blocks (M11,
//! `docs/dynamic-circuits.md`), loops, switches and loop jumps (M12,
//! `docs/control-flow.md`).

use crate::SimError;
use qcore_ir::{Condition, Env, EvalError, Op, Value};

/// Evaluates `condition` on the register; an expression condition is not executed yet.
pub(crate) fn holds(condition: &Condition, register: &[bool]) -> Result<bool, SimError> {
    match condition {
        Condition::Register { .. } => condition
            .eval(&Env::register_only(register))
            .map_err(|EvalError::DivisionByZero| SimError::DivisionByZero),
        Condition::Expr(_) => Err(SimError::UnsupportedClassical),
    }
}

/// What an open body is, and what happens at its end.
#[derive(Clone, Debug)]
enum Kind<'c> {
    /// The circuit's own ops, or a body an `IfElse` or `Switch` selected: closes.
    Body,
    /// A `For` body with this many iterations still to run after the current one.
    For(u64),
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
}

impl<'c> Frames<'c> {
    pub(crate) fn new(ops: &'c [Op], max_while_iterations: u64) -> Self {
        Frames {
            stack: vec![Frame {
                ops,
                next: 0,
                kind: Kind::Body,
            }],
            max_while_iterations,
        }
    }

    /// True when the position is inside the body of a `While`, at any depth.
    pub(crate) fn in_while(&self) -> bool {
        self.stack
            .iter()
            .any(|f| matches!(f.kind, Kind::While { .. }))
    }

    /// True when the next call of [`Frames::next`] reads the register first: the next
    /// op is an `IfElse`, `While` or `Switch`, or a `While` body ends. A caller that
    /// queues measurements runs them before such a call.
    pub(crate) fn reads_register(&self) -> bool {
        let Some(top) = self.stack.last() else {
            return false;
        };
        match top.ops.get(top.next) {
            Some(op) => matches!(op, Op::IfElse { .. } | Op::While { .. } | Op::Switch { .. }),
            None => matches!(top.kind, Kind::While { .. }),
        }
    }

    /// The next op of the path, evaluating each condition and switch on `register`
    /// when its block is reached; `None` at the end of the circuit. Fails when a
    /// `While` entry would start more than `max_while_iterations` iterations.
    pub(crate) fn next(&mut self, register: &[bool]) -> Result<Option<&'c Op>, SimError> {
        loop {
            let Some(top) = self.stack.last_mut() else {
                return Ok(None);
            };
            let ops: &'c [Op] = top.ops;
            let Some(op) = ops.get(top.next) else {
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
                    let body = if holds(condition, register)? {
                        then_ops
                    } else {
                        else_ops
                    };
                    self.open(body, Kind::Body);
                }
                Op::While { condition, body } => {
                    if holds(condition, register)? {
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
                        self.open(body, Kind::For(len - 1));
                    }
                }
                Op::Switch {
                    value,
                    cases,
                    default,
                } => {
                    let Value::Register(clbits) = value else {
                        return Err(SimError::UnsupportedClassical);
                    };
                    let value = qcore_ir::register_value(clbits, register);
                    let body = cases
                        .iter()
                        .find(|c| c.values.contains(&value))
                        .map_or(default.as_slice(), |c| c.body.as_slice());
                    self.open(body, Kind::Body);
                }
                Op::Store { .. } => return Err(SimError::UnsupportedClassical),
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
                _ => return Ok(Some(op)),
            }
        }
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
        let top = self.stack.last_mut().expect("called with an open body");
        match top.kind {
            Kind::For(left) if left > 0 => {
                top.kind = Kind::For(left - 1);
                top.next = 0;
            }
            Kind::While {
                condition,
                iterations,
            } if holds(condition, register)? => {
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
            let mut f = Frames::new(c.ops(), u64::MAX);
            let mut out = Vec::new();
            while let Some(op) = f.next(register).unwrap() {
                out.push(op.clone());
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
}
