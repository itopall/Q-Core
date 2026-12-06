//! Program order through conditional blocks (M11, `docs/dynamic-circuits.md`).

use qcore_ir::Op;

/// A position in a circuit's ops that steps into the body an [`Op::IfElse`] selects.
///
/// [`Frames::next`] never returns an `IfElse`: a block is replaced, when it is reached,
/// by the body its condition selects on the register at that point. A cursor that
/// takes its ops from here runs exactly the ops of the path, in order, so a
/// conditioned run applies the same kernels as the straight-line circuit of that path.
#[derive(Clone, Debug)]
pub(crate) struct Frames<'c> {
    /// `(ops, index of the next op)` per open body, the circuit's ops at the bottom.
    stack: Vec<(&'c [Op], usize)>,
}

impl<'c> Frames<'c> {
    pub(crate) fn new(ops: &'c [Op]) -> Self {
        Frames {
            stack: vec![(ops, 0)],
        }
    }

    /// The next op of the path, evaluating each condition on `register` when its block
    /// is reached; `None` at the end of the circuit.
    pub(crate) fn next(&mut self, register: &[bool]) -> Option<&'c Op> {
        loop {
            let (ops, next) = self.stack.last_mut()?;
            let ops: &'c [Op] = ops;
            let Some(op) = ops.get(*next) else {
                self.stack.pop();
                continue;
            };
            *next += 1;
            if let Op::IfElse {
                condition,
                then_ops,
                else_ops,
            } = op
            {
                let body = if condition.holds(register) {
                    then_ops
                } else {
                    else_ops
                };
                self.stack.push((body, 0));
                continue;
            }
            return Some(op);
        }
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
            let mut f = Frames::new(c.ops());
            let mut out = Vec::new();
            while let Some(op) = f.next(register) {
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
