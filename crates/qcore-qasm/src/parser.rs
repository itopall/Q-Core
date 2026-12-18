//! Recursive-descent parser for the supported OpenQASM 3 subset.

use crate::lexer::{lex, Tok, Token};
use crate::ParseError;
use qcore_ir::{
    Angle, BinaryOp, Case, Circuit, ClassicalType, Condition, Duration, Expr, Gate, LoopRange, Op,
    Target, TimeUnit, UnaryOp, Value, Var,
};
use std::f64::consts::{E, FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// `(parameters, qubits)` of every supported gate from `stdgates.inc`, plus the
/// built-in `U`; the qubit count includes a gate's own controls.
fn gate_arity(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "id" | "x" | "y" | "z" | "h" | "s" | "sdg" | "t" | "tdg" | "sx" => (0, 1),
        "rx" | "ry" | "rz" | "p" | "phase" | "u1" => (1, 1),
        "u2" => (2, 1),
        "U" | "u3" => (3, 1),
        "cx" | "CX" | "cy" | "cz" | "ch" | "swap" => (0, 2),
        "cp" | "cphase" | "crx" | "cry" | "crz" => (1, 2),
        "cu" => (4, 2),
        "ccx" | "cswap" => (0, 3),
        _ => return None,
    })
}

/// A standard gate as `(base gate, own controls)`: `ccx` is `x` with two controls.
/// `cu` keeps its name, since its fourth parameter is a phase on its control.
fn split_controls(name: &str) -> (&str, usize) {
    match name {
        "cx" | "CX" => ("x", 1),
        "cy" => ("y", 1),
        "cz" => ("z", 1),
        "ch" => ("h", 1),
        "cp" | "cphase" => ("p", 1),
        "crx" => ("rx", 1),
        "cry" => ("ry", 1),
        "crz" => ("rz", 1),
        "ccx" => ("x", 2),
        "cswap" => ("swap", 1),
        "cu" => ("cu", 1),
        _ => (name, 0),
    }
}

/// OpenQASM features outside the subset, named in the error message.
const UNSUPPORTED: &[&str] = &[
    "def", "defcal", "cal", "output", "const", "let", "angle", "duration", "stretch", "box",
    "gphase", "opaque", "return", "extern",
];

/// Gate modifiers.
const MODIFIERS: &[&str] = &["ctrl", "negctrl", "inv", "pow"];

/// Built-in constants, which cannot be redeclared.
/// Built-in constants. `inf` is the infinite float Qiskit writes for `float("inf")`; in an
/// angle it reads as a number like the others, so the angle is refused as not finite.
const CONSTANTS: &[&str] = &["pi", "π", "tau", "τ", "euler", "ℇ", "inf"];

const NOT_LINEAR: &str =
    "angle must be a constant or a sum of constant multiples of `input` parameters and `for` loop variables";

/// Largest `|k|` accepted by `pow(k) @`.
const MAX_POW: i64 = 1 << 20;

/// Largest number of ops one modified call may expand to.
const MAX_EXPANSION: usize = 1 << 22;

/// What one term of an angle expression multiplies: an `input` parameter, or the
/// variable of the `for` loop `up` levels out from the statement being read.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Term {
    Param(usize),
    Loop(u8),
}

/// The value of an angle expression: an affine form `constant + Σ coeff·term` over
/// `input` parameters and `for` loop variables. A bare `Angle` holds only one of those
/// terms, but rotations and phases add (`Rz(a + b) = Rz(a)·Rz(b)`), so a form lowers to
/// one gate per term (`docs/classical-extensions.md` D1).
#[derive(Clone, Debug, PartialEq)]
struct Val {
    terms: Vec<(Term, f64)>,
    constant: f64,
}

impl Val {
    fn num(constant: f64) -> Val {
        Val {
            terms: Vec::new(),
            constant,
        }
    }

    fn term(term: Term) -> Val {
        Val {
            terms: vec![(term, 1.0)],
            constant: 0.0,
        }
    }

    fn is_const(&self) -> bool {
        self.terms.is_empty()
    }

    fn scale(mut self, k: f64) -> Val {
        for t in &mut self.terms {
            t.1 *= k;
        }
        self.constant *= k;
        self
    }

    fn neg(mut self) -> Val {
        for t in &mut self.terms {
            t.1 = -t.1;
        }
        self.constant = -self.constant;
        self
    }

    fn add(mut self, other: Val) -> Val {
        for (term, coeff) in other.terms {
            match self.terms.iter_mut().find(|t| t.0 == term) {
                Some(t) => t.1 += coeff,
                None => self.terms.push((term, coeff)),
            }
        }
        self.constant += other.constant;
        self
    }

    /// The angles whose sum is this value: one per term, in order. The constant joins
    /// the first loop term as its offset; without one it is a last angle of its own
    /// (left out when it is zero and a term exists).
    fn angles(&self) -> Vec<Angle> {
        let mut constant = Some(self.constant);
        let mut out: Vec<Angle> = self
            .terms
            .iter()
            .map(|&(term, coeff)| match term {
                Term::Param(index) => Angle::Param { index, coeff },
                Term::Loop(up) => Angle::Loop {
                    up,
                    coeff,
                    offset: constant.take().unwrap_or(0.0),
                },
            })
            .collect();
        if let Some(c) = constant {
            if out.is_empty() || c != 0.0 {
                out.push(Angle::Value(c));
            }
        }
        out
    }
}

impl Val {
    /// True for the constant zero, a phase that can be left out.
    fn is_zero(&self) -> bool {
        self.is_const() && self.constant == 0.0
    }
}

/// A phase `e^{iλ}` on the state where every qubit of `q` is 1, one op per term of
/// `lambda`; one qubit is a `Phase` gate.
fn mcp(q: &[usize], lambda: &Val) -> Vec<Op> {
    lambda.angles().into_iter().map(|a| mcp_op(q, a)).collect()
}

fn mcp_op(q: &[usize], lambda: Angle) -> Op {
    match *q {
        [target] => Op::Gate {
            gate: Gate::Phase(lambda),
            target,
        },
        _ => Op::Mcp {
            qubits: q.to_vec(),
            lambda,
        },
    }
}

/// The ops of the uncontrolled base gate `name` on `q`; a parameter that is an affine
/// form gives one op per term.
fn base_ops(name: &str, params: &[Val], q: &[usize]) -> Vec<Op> {
    let gate = |g: Gate| Op::Gate {
        gate: g,
        target: q[0],
    };
    let rotation = |f: fn(Angle) -> Gate, v: &Val| -> Vec<Op> {
        v.angles().into_iter().map(|a| gate(f(a))).collect()
    };
    match name {
        "id" => vec![gate(Gate::I)],
        "x" => vec![gate(Gate::X)],
        "y" => vec![gate(Gate::Y)],
        "z" => vec![gate(Gate::Z)],
        "h" => vec![gate(Gate::H)],
        "s" => vec![gate(Gate::S)],
        "sdg" => vec![gate(Gate::Sdg)],
        "t" => vec![gate(Gate::T)],
        "tdg" => vec![gate(Gate::Tdg)],
        // √X = H·S·H exactly, global phase included.
        "sx" => vec![gate(Gate::H), gate(Gate::S), gate(Gate::H)],
        "rx" => rotation(Gate::Rx, &params[0]),
        "ry" => rotation(Gate::Ry, &params[0]),
        "rz" => rotation(Gate::Rz, &params[0]),
        "p" | "phase" | "u1" => rotation(Gate::Phase, &params[0]),
        // Qiskit's `u2(φ, λ) = U(π/2, φ, λ)`; its `u3` is `U`. (The spec's `u2`/`u3` in
        // `stdgates.inc` add a `gphase`, which Qiskit's own definitions do not.)
        "u2" => base_ops(
            "U",
            &[Val::num(FRAC_PI_2), params[0].clone(), params[1].clone()],
            q,
        ),
        // U(θ, φ, λ) = P(φ)·Ry(θ)·P(λ) exactly; zero phases are left out.
        "U" | "u3" => {
            let mut ops = Vec::new();
            if !params[2].is_zero() {
                ops.extend(rotation(Gate::Phase, &params[2]));
            }
            ops.extend(rotation(Gate::Ry, &params[0]));
            if !params[1].is_zero() {
                ops.extend(rotation(Gate::Phase, &params[1]));
            }
            ops
        }
        // Only names accepted by `gate_arity` and split by `split_controls` reach here.
        _ => vec![Op::Swap { a: q[0], b: q[1] }],
    }
}

/// The ops for a call of the standard gate `name` whose first `controls` qubits
/// (modifier controls, then the gate's own) control the rest.
fn standard_ops(name: &str, controls: usize, params: &[Val], q: &[usize]) -> Vec<Op> {
    let (c, targets) = q.split_at(controls);
    let (base, _) = split_controls(name);
    let all = |t: usize| -> Vec<usize> { c.iter().copied().chain([t]).collect() };
    match base {
        // cu(θ, φ, λ, γ) is a phase γ on the control plus a controlled U.
        "cu" => {
            let mut ops = if params[3].is_zero() {
                Vec::new()
            } else {
                mcp(c, &params[3])
            };
            for op in base_ops("U", &params[..3], targets) {
                ops.extend(controlled(op, c).unwrap_or_default());
            }
            ops
        }
        "sx" if !c.is_empty() => {
            let h = Op::Gate {
                gate: Gate::H,
                target: targets[0],
            };
            let mut ops = vec![h.clone()];
            ops.extend(mcp(&all(targets[0]), &Val::num(FRAC_PI_2)));
            ops.push(h);
            ops
        }
        _ => {
            let ops = base_ops(base, params, targets);
            if c.is_empty() {
                return ops;
            }
            // Base ops are gates, swaps and phases, all of which can be controlled.
            ops.into_iter()
                .flat_map(|op| controlled(op, c).unwrap_or_default())
                .collect()
        }
    }
}

/// `op` controlled on every qubit of `c` (not empty), in existing ops: each one-qubit
/// gate is written `U = V·diag(e^{ia}, e^{ib})·V†`, so the controlled gate is
/// `V · Mcp(c, a) · Mcp(c + target, b) · V†` on the target; one control keeps `Cx`/`Cz`.
/// `None` for measure, reset and barrier.
fn controlled(op: Op, c: &[usize]) -> Option<Vec<Op>> {
    let with = |q: &[usize]| -> Vec<usize> { c.iter().chain(q).copied().collect() };
    let one = |gate: Gate, target: usize| Op::Gate { gate, target };
    // Controlled Z and X on `t`.
    let cz = |t: usize| match *c {
        [a] => Op::Cz { a, b: t },
        _ => mcp_op(&with(&[t]), Angle::Value(PI)),
    };
    let cx = |t: usize| match *c {
        [control] => vec![Op::Cx { control, target: t }],
        _ => vec![one(Gate::H, t), cz(t), one(Gate::H, t)],
    };
    // Rz(θ) = diag(e^{-iθ/2}, e^{iθ/2}).
    let crz = |a: Angle, t: usize| vec![mcp_op(c, a.scaled(-0.5)), mcp_op(&with(&[t]), a)];
    let around = |before: Vec<Op>, middle: Vec<Op>, after: Vec<Op>| -> Vec<Op> {
        before.into_iter().chain(middle).chain(after).collect()
    };
    Some(match op {
        Op::Gate { gate, target: t } => match gate {
            Gate::I => Vec::new(),
            Gate::X => cx(t),
            // Y = S·X·S†.
            Gate::Y => around(vec![one(Gate::Sdg, t)], cx(t), vec![one(Gate::S, t)]),
            Gate::Z => vec![cz(t)],
            // H = Ry(π/4)·Z·Ry(-π/4).
            Gate::H => vec![
                one(Gate::Ry(Angle::Value(-FRAC_PI_4)), t),
                cz(t),
                one(Gate::Ry(Angle::Value(FRAC_PI_4)), t),
            ],
            Gate::S => vec![mcp_op(&with(&[t]), Angle::Value(FRAC_PI_2))],
            Gate::Sdg => vec![mcp_op(&with(&[t]), Angle::Value(-FRAC_PI_2))],
            Gate::T => vec![mcp_op(&with(&[t]), Angle::Value(FRAC_PI_4))],
            Gate::Tdg => vec![mcp_op(&with(&[t]), Angle::Value(-FRAC_PI_4))],
            Gate::Phase(a) => vec![mcp_op(&with(&[t]), a)],
            Gate::Rz(a) => crz(a, t),
            // Rx = H·Rz·H.
            Gate::Rx(a) => around(vec![one(Gate::H, t)], crz(a, t), vec![one(Gate::H, t)]),
            // Ry = (S·H)·Rz·(S·H)†.
            Gate::Ry(a) => around(
                vec![one(Gate::Sdg, t), one(Gate::H, t)],
                crz(a, t),
                vec![one(Gate::H, t), one(Gate::S, t)],
            ),
        },
        Op::Cx { control, target } => controlled(one(Gate::X, target), &with(&[control]))?,
        Op::Cz { a, b } => vec![mcp_op(&with(&[a, b]), Angle::Value(PI))],
        // SWAP = CX(b→a)·CX(a→b)·CX(b→a); only the middle one needs the controls.
        Op::Swap { a, b } => around(
            vec![Op::Cx {
                control: b,
                target: a,
            }],
            controlled(
                Op::Cx {
                    control: a,
                    target: b,
                },
                c,
            )?,
            vec![Op::Cx {
                control: b,
                target: a,
            }],
        ),
        Op::Mcp { qubits, lambda } => vec![mcp_op(&with(&qubits), lambda)],
        Op::Measure { .. }
        | Op::Reset { .. }
        | Op::Delay { .. }
        | Op::Barrier
        | Op::Store { .. }
        | Op::IfElse { .. }
        | Op::While { .. }
        | Op::For { .. }
        | Op::Switch { .. }
        | Op::Break
        | Op::Continue => return None,
    })
}

/// The inverse of one lowered op: self-inverse gates stay, `s`/`t` swap with their
/// adjoints, angles change sign.
fn invert(op: Op) -> Option<Op> {
    Some(match op {
        Op::Gate { gate, target } => Op::Gate {
            gate: match gate {
                Gate::S => Gate::Sdg,
                Gate::Sdg => Gate::S,
                Gate::T => Gate::Tdg,
                Gate::Tdg => Gate::T,
                Gate::Rx(a) => Gate::Rx(a.scaled(-1.0)),
                Gate::Ry(a) => Gate::Ry(a.scaled(-1.0)),
                Gate::Rz(a) => Gate::Rz(a.scaled(-1.0)),
                Gate::Phase(a) => Gate::Phase(a.scaled(-1.0)),
                g @ (Gate::I | Gate::X | Gate::Y | Gate::Z | Gate::H) => g,
            },
            target,
        },
        Op::Mcp { qubits, lambda } => Op::Mcp {
            qubits,
            lambda: lambda.scaled(-1.0),
        },
        op @ (Op::Cx { .. } | Op::Cz { .. } | Op::Swap { .. }) => op,
        _ => return None,
    })
}

/// The modifiers in front of one gate call.
struct Mods {
    /// One entry per control qubit, in operand order; true for `negctrl`.
    controls: Vec<bool>,
    /// Net power: `inv @` negates it, `pow(k) @` multiplies it by `k`.
    exponent: i64,
}

impl Mods {
    fn none() -> Mods {
        Mods {
            controls: Vec::new(),
            exponent: 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Qubit,
    Bit,
}

struct Register {
    name: String,
    kind: Kind,
    start: usize,
    size: usize,
}

/// A resolved operand: one index, or a whole register to broadcast over.
struct Operand {
    indices: Vec<usize>,
    broadcast: bool,
}

/// A `gate` definition, inlined at every call.
struct GateDef {
    name: String,
    params: Vec<String>,
    qubits: Vec<String>,
    /// The tokens between the braces, followed by an end-of-input token.
    body: Vec<Token>,
}

/// The names visible while one gate body is expanded.
struct Frame {
    params: Vec<(String, Val)>,
    qubits: Vec<(String, usize)>,
    /// Gates defined before this one; a body cannot call itself or later gates.
    visible: usize,
}

/// A declared `bool` or `uint[n]` variable; its index is its [`Var`] id.
struct VarInfo {
    name: String,
    ty: ClassicalType,
    init: u64,
    /// True once a declaration or a preamble assignment gave `init` its value.
    initialized: bool,
}

/// The binary operators by precedence, loosest first (OpenQASM 3's table; every level
/// is left-associative).
const LEVELS: &[&[(&str, BinaryOp)]] = &[
    &[("||", BinaryOp::LogicOr)],
    &[("&&", BinaryOp::LogicAnd)],
    &[("|", BinaryOp::BitOr)],
    &[("^", BinaryOp::BitXor)],
    &[("&", BinaryOp::BitAnd)],
    &[("==", BinaryOp::Eq), ("!=", BinaryOp::Ne)],
    &[
        ("<", BinaryOp::Lt),
        ("<=", BinaryOp::Le),
        (">", BinaryOp::Gt),
        (">=", BinaryOp::Ge),
    ],
    &[("<<", BinaryOp::Shl), (">>", BinaryOp::Shr)],
    &[("+", BinaryOp::Add), ("-", BinaryOp::Sub)],
    &[("*", BinaryOp::Mul), ("/", BinaryOp::Div)],
];

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    registers: Vec<Register>,
    num_qubits: usize,
    num_clbits: usize,
    /// True once a physical qubit `$n` has been used.
    physical: bool,
    /// `input` parameter names; the position is the parameter index.
    inputs: Vec<String>,
    gates: Vec<GateDef>,
    /// One frame per gate body being expanded, outermost first.
    frames: Vec<Frame>,
    /// Position of the outermost gate call being expanded.
    site: (usize, usize),
    /// Ops with the position of the statement that produced them.
    ops: Vec<(Op, usize, usize)>,
    /// How many block bodies (`if`, `else`, loop, `case`) enclose the statement.
    block_depth: usize,
    /// How many loops enclose the statement (`break` / `continue` need one).
    loop_depth: usize,
    /// The variables of the enclosing `for` loops, which a body may not use.
    loop_vars: Vec<String>,
    /// `int` names declared for `switch` (`int x;` … `x = c;` `switch (x)`).
    ints: Vec<String>,
    /// The `bool` and `uint[n]` variables, in declaration order.
    vars: Vec<VarInfo>,
    /// Set when the register-condition reader rejects a condition for what it says
    /// rather than for its shape (see [`Parser::guard`]).
    semantic_error: bool,
}

/// Largest accepted physical qubit index; far above anything a state vector can hold.
const MAX_PHYSICAL: usize = 1 << 20;

impl Parser {
    fn peek(&self) -> &Token {
        &self.toks[self.pos]
    }

    fn next(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if t.tok != Tok::Eof {
            self.pos += 1;
        }
        t
    }

    fn err<T>(&self, t: &Token, msg: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError::new(t.line, t.col, msg))
    }

    fn is_sym(&self, s: &str) -> bool {
        matches!(self.peek().tok, Tok::Sym(x) if x == s)
    }

    fn expect_sym(&mut self, s: &'static str) -> Result<(), ParseError> {
        let t = self.next();
        if t.tok == Tok::Sym(s) {
            Ok(())
        } else {
            self.err(&t, format!("expected `{s}`, found {}", describe(&t.tok)))
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Token), ParseError> {
        let t = self.next();
        match &t.tok {
            Tok::Ident(s) => Ok((s.clone(), t.clone())),
            other => self.err(&t, format!("expected a name, found {}", describe(other))),
        }
    }

    fn expect_index(&mut self) -> Result<usize, ParseError> {
        let t = self.next();
        self.refuse_loop_var(&t)?;
        match t.tok {
            Tok::Num(v) if v >= 0.0 && v.fract() == 0.0 && v < 1e15 => Ok(v as usize),
            ref other => self.err(
                &t,
                format!("expected a non-negative integer, found {}", describe(other)),
            ),
        }
    }

    /// How many `for` loops out the loop whose variable `t` names sits (0 the
    /// innermost), when `t` names one outside a gate body; `_` names none.
    fn loop_var_up(&self, t: &Token) -> Option<u8> {
        match &t.tok {
            Tok::Ident(name) if self.frames.is_empty() && name != "_" => {
                let at = self.loop_vars.iter().rposition(|v| v == name)?;
                // `MAX_NESTING` bounds the loops, far below 256.
                u8::try_from(self.loop_vars.len() - 1 - at).ok()
            }
            _ => None,
        }
    }

    /// An error when `t` names the variable of an enclosing `for` loop outside a gate
    /// angle (`docs/classical-extensions.md` D4: the loop variable reaches gate angles
    /// only).
    fn refuse_loop_var(&self, t: &Token) -> Result<(), ParseError> {
        match &t.tok {
            Tok::Ident(name) if self.loop_var_up(t).is_some() => self.err(
                t,
                format!(
                    "the `for` loop variable `{name}` can be used only in gate angles, not in a qubit index, a range, `pow` or a classical expression"
                ),
            ),
            _ => Ok(()),
        }
    }

    /// Refuses a loop variable among the tokens up to the `)` that closes the
    /// parenthesis just read, where an angle-style expression must stay constant.
    fn refuse_loop_vars_in_parentheses(&self) -> Result<(), ParseError> {
        let mut depth = 0usize;
        for t in &self.toks[self.pos..] {
            match t.tok {
                Tok::Sym("(") => depth += 1,
                Tok::Sym(")") if depth == 0 => break,
                Tok::Sym(")") => depth -= 1,
                Tok::Eof => break,
                _ => self.refuse_loop_var(t)?,
            }
        }
        Ok(())
    }

    /// An integer literal, optionally negative, that fits in an `i64`.
    fn int_literal(&mut self) -> Result<i64, ParseError> {
        let negative = self.is_sym("-");
        if negative {
            self.next();
        }
        let t = self.next();
        self.refuse_loop_var(&t)?;
        match t.tok {
            Tok::Num(v) if v.fract() == 0.0 && v < 9.2e18 => {
                Ok(if negative { -(v as i64) } else { v as i64 })
            }
            ref other => self.err(
                &t,
                format!("expected an integer, found {}", describe(other)),
            ),
        }
    }

    /// `delay[<number><unit>] <qubits>;`: one delay on each listed qubit (every qubit
    /// declared so far when none is listed). The duration is a literal; `duration` and
    /// `stretch` values are not supported.
    fn delay(&mut self, at: &Token) -> Result<(), ParseError> {
        self.next();
        self.expect_sym("[")?;
        let t = self.next();
        let Tok::Num(value) = t.tok else {
            return self.err(
                &t,
                format!(
                    "delay takes a duration literal such as `100ns`, found {}",
                    describe(&t.tok)
                ),
            );
        };
        let (unit, ut) = self.expect_ident()?;
        let Some(unit) = TimeUnit::from_name(&unit) else {
            return self.err(
                &ut,
                format!("unknown duration unit `{unit}`: use dt, ns, us, µs, ms or s"),
            );
        };
        self.expect_sym("]")?;
        let qubits: Vec<usize> = if self.is_sym(";") {
            (0..self.num_qubits).collect()
        } else {
            self.operand_list(Kind::Qubit)?
                .into_iter()
                .flat_map(|o| o.indices)
                .collect()
        };
        self.expect_sym(";")?;
        if let Some(i) = (1..qubits.len()).find(|&i| qubits[..i].contains(&qubits[i])) {
            return self.err(at, format!("qubit {} listed twice in one delay", qubits[i]));
        }
        let duration = Duration::new(value, unit);
        for qubit in qubits {
            self.ops
                .push((Op::Delay { qubit, duration }, at.line, at.col));
        }
        Ok(())
    }

    /// A comma-separated list of names, at least one.
    fn ident_list(&mut self) -> Result<Vec<(String, Token)>, ParseError> {
        let mut list = vec![self.expect_ident()?];
        while self.is_sym(",") {
            self.next();
            list.push(self.expect_ident()?);
        }
        Ok(list)
    }

    /// Where an op produced now is reported: the statement, or the outermost gate call.
    fn position(&self, t: &Token) -> (usize, usize) {
        if self.frames.is_empty() {
            (t.line, t.col)
        } else {
            self.site
        }
    }

    fn push_op(&mut self, op: Op, at: &Token) {
        let (line, col) = self.position(at);
        self.ops.push((op, line, col));
    }

    /// Index of the custom gate `name` visible here.
    fn find_gate(&self, name: &str) -> Option<usize> {
        let visible = self.frames.last().map_or(self.gates.len(), |f| f.visible);
        self.gates[..visible].iter().position(|g| g.name == name)
    }

    // ---------------------------------------------------------------- expressions

    fn expr(&mut self) -> Result<Val, ParseError> {
        let mut v = self.term()?;
        while self.is_sym("+") || self.is_sym("-") {
            let sub = self.next().tok == Tok::Sym("-");
            let rhs = self.term()?;
            v = v.add(if sub { rhs.neg() } else { rhs });
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<Val, ParseError> {
        let mut v = self.unary()?;
        loop {
            if self.is_sym("*") {
                let t = self.next();
                let rhs = self.unary()?;
                v = match (v.is_const(), rhs.is_const()) {
                    (_, true) => v.scale(rhs.constant),
                    (true, false) => rhs.scale(v.constant),
                    (false, false) => return self.err(&t, NOT_LINEAR),
                };
            } else if self.is_sym("/") {
                let t = self.next();
                let d = self.unary()?;
                if !d.is_const() {
                    return self.err(&t, NOT_LINEAR);
                }
                if d.constant == 0.0 {
                    return self.err(&t, "division by zero");
                }
                v = if v.is_const() {
                    Val::num(v.constant / d.constant)
                } else {
                    // Divide each term, not multiply by 1/d: matches `coeff / d`.
                    for t in &mut v.terms {
                        t.1 /= d.constant;
                    }
                    v.constant /= d.constant;
                    v
                };
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Result<Val, ParseError> {
        if self.is_sym("-") {
            self.next();
            return Ok(self.unary()?.neg());
        }
        if self.is_sym("+") {
            self.next();
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Val, ParseError> {
        let t = self.next();
        if let Some(up) = self.loop_var_up(&t) {
            return Ok(Val::term(Term::Loop(up)));
        }
        match &t.tok {
            Tok::Num(v) => Ok(Val::num(*v)),
            Tok::Ident(name) => {
                if let Some(frame) = self.frames.last() {
                    if let Some((_, v)) = frame.params.iter().find(|(n, _)| n == name) {
                        return Ok(v.clone());
                    }
                } else if let Some(index) = self.inputs.iter().position(|n| n == name) {
                    return Ok(Val::term(Term::Param(index)));
                }
                match name.as_str() {
                    "pi" | "π" => Ok(Val::num(PI)),
                    "tau" | "τ" => Ok(Val::num(TAU)),
                    "euler" | "ℇ" => Ok(Val::num(E)),
                    "inf" => Ok(Val::num(f64::INFINITY)),
                    _ if !self.frames.is_empty() => self.err(
                        &t,
                        format!("unknown name `{name}` (a gate body sees only its own parameters)"),
                    ),
                    _ => self.err(&t, format!("unknown parameter or constant `{name}`")),
                }
            }
            Tok::Sym("(") => {
                let v = self.expr()?;
                self.expect_sym(")")?;
                Ok(v)
            }
            other => self.err(&t, format!("expected a number, found {}", describe(other))),
        }
    }

    /// `( expr, ... )` if present, else no parameters.
    fn call_params(&mut self) -> Result<Vec<Val>, ParseError> {
        let mut params = Vec::new();
        if self.is_sym("(") {
            self.next();
            if !self.is_sym(")") {
                params.push(self.expr()?);
                while self.is_sym(",") {
                    self.next();
                    params.push(self.expr()?);
                }
            }
            self.expect_sym(")")?;
        }
        Ok(params)
    }

    // ---------------------------------------------------------------- operands

    fn operand(&mut self, kind: Kind) -> Result<Operand, ParseError> {
        if let Some(frame) = self.frames.last() {
            // Inside a gate body the operands are the gate's qubit arguments.
            let t = self.peek().clone();
            if let Tok::Ident(name) = &t.tok {
                if let Some(&(_, q)) = frame.qubits.iter().find(|(n, _)| n == name) {
                    self.next();
                    return Ok(Operand {
                        indices: vec![q],
                        broadcast: false,
                    });
                }
            }
            return self.err(
                &t,
                format!(
                    "expected a qubit argument of the gate, found {}",
                    describe(&t.tok)
                ),
            );
        }
        if let Tok::Physical(n) = self.peek().tok {
            let t = self.next();
            if kind != Kind::Qubit {
                return self.err(
                    &t,
                    format!("physical qubit `${n}` used where a bit is expected"),
                );
            }
            if self.registers.iter().any(|r| r.kind == Kind::Qubit) {
                return self.err(
                    &t,
                    "cannot mix physical qubits with declared qubit registers",
                );
            }
            if n > MAX_PHYSICAL {
                return self.err(&t, format!("physical qubit index {n} is too large"));
            }
            self.physical = true;
            self.num_qubits = self.num_qubits.max(n + 1);
            return Ok(Operand {
                indices: vec![n],
                broadcast: false,
            });
        }
        let (name, t) = self.expect_ident()?;
        let reg = match self.registers.iter().find(|r| r.name == name) {
            Some(r) => r,
            None => return self.err(&t, format!("undeclared register `{name}`")),
        };
        if reg.kind != kind {
            let want = if kind == Kind::Qubit { "qubit" } else { "bit" };
            return self.err(&t, format!("`{name}` is not a {want} register"));
        }
        let (start, size) = (reg.start, reg.size);
        if self.is_sym("[") {
            self.next();
            let it = self.peek().clone();
            let i = self.expect_index()?;
            self.expect_sym("]")?;
            if i >= size {
                return self.err(&it, format!("index {i} out of range for `{name}[{size}]`"));
            }
            Ok(Operand {
                indices: vec![start + i],
                broadcast: false,
            })
        } else {
            Ok(Operand {
                indices: (start..start + size).collect(),
                broadcast: true,
            })
        }
    }

    fn operand_list(&mut self, kind: Kind) -> Result<Vec<Operand>, ParseError> {
        let mut list = vec![self.operand(kind)?];
        while self.is_sym(",") {
            self.next();
            list.push(self.operand(kind)?);
        }
        Ok(list)
    }

    /// Expands broadcast operands into one index tuple per application.
    fn broadcast(&self, at: &Token, operands: &[Operand]) -> Result<Vec<Vec<usize>>, ParseError> {
        let sizes: Vec<usize> = operands
            .iter()
            .filter(|o| o.broadcast)
            .map(|o| o.indices.len())
            .collect();
        let n = match sizes.first() {
            None => 1,
            Some(&n) if sizes.iter().all(|&s| s == n) => n,
            Some(_) => return self.err(at, "broadcast registers have different sizes"),
        };
        Ok((0..n)
            .map(|k| {
                operands
                    .iter()
                    .map(|o| {
                        if o.broadcast {
                            o.indices[k]
                        } else {
                            o.indices[0]
                        }
                    })
                    .collect()
            })
            .collect())
    }

    // ---------------------------------------------------------------- statements

    /// True when `name` is already taken by a register, parameter, gate or constant.
    fn name_taken(&self, name: &str) -> bool {
        self.registers.iter().any(|r| r.name == name)
            || self.inputs.iter().any(|n| n == name)
            || self.gates.iter().any(|g| g.name == name)
            || gate_arity(name).is_some()
            || CONSTANTS.contains(&name)
            || self.ints.iter().any(|n| n == name)
            || self.var_index(name).is_some()
    }

    fn is_bit_register(&self, name: &str) -> bool {
        self.registers
            .iter()
            .any(|r| r.name == name && r.kind == Kind::Bit)
    }

    fn var_index(&self, name: &str) -> Option<usize> {
        self.vars.iter().position(|v| v.name == name)
    }

    fn declare(
        &mut self,
        at: &Token,
        name: String,
        kind: Kind,
        size: usize,
    ) -> Result<(), ParseError> {
        if self.name_taken(&name) {
            return self.err(at, format!("`{name}` is already declared"));
        }
        if kind == Kind::Qubit && self.physical {
            return self.err(
                at,
                "cannot mix physical qubits with declared qubit registers",
            );
        }
        let counter = match kind {
            Kind::Qubit => &mut self.num_qubits,
            Kind::Bit => &mut self.num_clbits,
        };
        let start = *counter;
        *counter += size;
        self.registers.push(Register {
            name,
            kind,
            start,
            size,
        });
        Ok(())
    }

    fn statement(&mut self, first: bool) -> Result<(), ParseError> {
        let t = self.peek().clone();
        let word = match &t.tok {
            Tok::Ident(w) => w.clone(),
            other => {
                return self.err(
                    &t,
                    format!("expected a statement, found {}", describe(other)),
                )
            }
        };
        const DECLARATIONS: &[&str] = &[
            "OPENQASM", "include", "qubit", "bit", "qreg", "creg", "input", "gate", "int", "bool",
            "uint", "float",
        ];
        if self.block_depth > 0 && DECLARATIONS.contains(&word.as_str()) {
            return self.err(
                &t,
                format!("`{word}` is not allowed inside an `if`, loop or `switch` body"),
            );
        }
        match word.as_str() {
            "OPENQASM" => {
                self.next();
                if !first {
                    return self.err(&t, "`OPENQASM` must be the first statement");
                }
                let vt = self.next();
                match vt.tok {
                    Tok::Num(v) if (3.0..4.0).contains(&v) => {}
                    _ => return self.err(&vt, "only OpenQASM 3 is supported"),
                }
                self.expect_sym(";")
            }
            "include" => {
                self.next();
                let ft = self.next();
                match &ft.tok {
                    Tok::Str(f) if f == "stdgates.inc" => self.expect_sym(";"),
                    Tok::Str(f) => self.err(&ft, format!("cannot include `{f}`; only stdgates.inc")),
                    other => self.err(&ft, format!("expected a file name, found {}", describe(other))),
                }
            }
            "qubit" | "bit" => {
                self.next();
                let kind = if word == "qubit" { Kind::Qubit } else { Kind::Bit };
                let size = if self.is_sym("[") {
                    self.next();
                    let n = self.expect_index()?;
                    self.expect_sym("]")?;
                    n
                } else {
                    1
                };
                let (name, nt) = self.expect_ident()?;
                self.expect_sym(";")?;
                self.declare(&nt, name, kind, size)
            }
            "qreg" | "creg" => {
                self.next();
                let kind = if word == "qreg" { Kind::Qubit } else { Kind::Bit };
                let (name, nt) = self.expect_ident()?;
                self.expect_sym("[")?;
                let n = self.expect_index()?;
                self.expect_sym("]")?;
                self.expect_sym(";")?;
                self.declare(&nt, name, kind, n)
            }
            "input" => self.input_declaration(),
            "gate" => self.gate_definition(),
            "measure" => {
                self.next();
                let q = self.operand(Kind::Qubit)?;
                self.expect_sym("->")?;
                let c = self.operand(Kind::Bit)?;
                self.expect_sym(";")?;
                self.push_measures(&t, q, c)
            }
            "reset" => {
                self.next();
                let operands = self.operand_list(Kind::Qubit)?;
                self.expect_sym(";")?;
                for tuple in self.broadcast(&t, &operands)? {
                    for qubit in tuple {
                        self.ops.push((Op::Reset { qubit }, t.line, t.col));
                    }
                }
                Ok(())
            }
            "delay" => self.delay(&t),
            "if" => self.if_statement(&t),
            "else" => self.err(&t, "`else` without a preceding `if`"),
            "while" => self.while_statement(&t),
            "for" => self.for_statement(&t),
            "switch" => self.err(
                &t,
                "a `switch` reads an `int` assigned from a register, a clbit or an expression right before it (`int x;` … `x = c;` `switch (x) { … }`), as Qiskit writes it",
            ),
            "break" | "continue" => {
                self.next();
                self.expect_sym(";")?;
                if self.loop_depth == 0 {
                    return self.err(&t, format!("`{word}` outside a loop"));
                }
                let op = if word == "break" {
                    Op::Break
                } else {
                    Op::Continue
                };
                self.ops.push((op, t.line, t.col));
                Ok(())
            }
            "int" => self.int_declaration(),
            "bool" | "uint" | "float" => self.var_declaration(),
            _ if self.ints.contains(&word) => self.switch_statement(&t),
            _ if self.var_index(&word).is_some() => self.assignment(&t),
            "barrier" => {
                self.next();
                if !self.is_sym(";") {
                    self.operand_list(Kind::Qubit)?;
                }
                self.expect_sym(";")?;
                self.ops.push((Op::Barrier, t.line, t.col));
                Ok(())
            }
            w if MODIFIERS.contains(&w) => self.modified_call(&t),
            w if UNSUPPORTED.contains(&w) => {
                self.err(&t, format!("OpenQASM feature `{w}` is not supported by Q-Core"))
            }
            w if gate_arity(w).is_some() || self.find_gate(w).is_some() => {
                self.gate_call(&t, Mods::none())
            }
            _ if self.registers.iter().any(|r| r.name == word && r.kind == Kind::Bit) => {
                // `c[i] = measure q[j];`, or a classical store `c[i] = expr;` / `c = expr;`.
                let c = self.operand(Kind::Bit)?;
                self.expect_sym("=")?;
                if matches!(&self.peek().tok, Tok::Ident(w) if w == "measure") {
                    self.next();
                    let q = self.operand(Kind::Qubit)?;
                    self.expect_sym(";")?;
                    return self.push_measures(&t, q, c);
                }
                let value = self.expression()?;
                self.expect_sym(";")?;
                let target = if c.broadcast {
                    if c.indices.len() > 64 {
                        return self.err(&t, "a store may write at most 64 clbits");
                    }
                    Target::Register(c.indices)
                } else {
                    Target::Clbit(c.indices[0])
                };
                self.ops.push((Op::Store { target, value }, t.line, t.col));
                Ok(())
            }
            _ => self.err(&t, format!("unknown gate or statement `{word}` (supported gates: the standard gates of stdgates.inc, `U`, and gates defined with `gate`)")),
        }
    }

    /// `if (condition) body [else body]`, a body being one statement or a `{ … }` block of
    /// statements (no declarations), nested `if`s included.
    fn if_statement(&mut self, at: &Token) -> Result<(), ParseError> {
        self.next();
        self.expect_sym("(")?;
        let condition = self.guard()?;
        self.expect_sym(")")?;
        let then_ops = self.block_body()?;
        let else_ops = if matches!(&self.peek().tok, Tok::Ident(w) if w == "else") {
            self.next();
            self.block_body()?
        } else {
            Vec::new()
        };
        self.ops.push((
            Op::IfElse {
                condition,
                then_ops,
                else_ops,
            },
            at.line,
            at.col,
        ));
        Ok(())
    }

    /// `while (condition) body`.
    fn while_statement(&mut self, at: &Token) -> Result<(), ParseError> {
        self.next();
        self.expect_sym("(")?;
        let condition = self.guard()?;
        self.expect_sym(")")?;
        self.loop_depth += 1;
        let body = self.block_body();
        self.loop_depth -= 1;
        let body = body?;
        self.ops
            .push((Op::While { condition, body }, at.line, at.col));
        Ok(())
    }

    /// `for int name in [a:b] body` or `for int name in [a:s:b] body`, the end inclusive
    /// as Qiskit writes it (`[0:2]` is `range(3)`). The body may not use `name`.
    fn for_statement(&mut self, at: &Token) -> Result<(), ParseError> {
        self.next();
        let (ty, tt) = self.expect_ident()?;
        if ty != "int" {
            return self.err(
                &tt,
                format!("a `for` loop variable must be an `int`, found `{ty}`"),
            );
        }
        if self.is_sym("[") {
            self.next();
            self.expect_index()?;
            self.expect_sym("]")?;
        }
        let (var, _) = self.expect_ident()?;
        let (kw, kt) = self.expect_ident()?;
        if kw != "in" {
            return self.err(&kt, format!("expected `in`, found `{kw}`"));
        }
        let open = self.peek().clone();
        if self.is_sym("{") {
            return self.err(
                &open,
                "a `for` over a set `{…}` is not supported; use a range `[a:b]` or `[a:step:b]`",
            );
        }
        self.expect_sym("[")?;
        let start = self.int_literal()?;
        self.expect_sym(":")?;
        let second = self.int_literal()?;
        let (step, end) = if self.is_sym(":") {
            self.next();
            (second, self.int_literal()?)
        } else {
            (1, second)
        };
        self.expect_sym("]")?;
        if step == 0 {
            return self.err(&open, "a range step cannot be 0");
        }
        let Some(stop) = end.checked_add(step.signum()) else {
            return self.err(&open, "the range end is out of range");
        };
        let range = LoopRange { start, stop, step };
        self.loop_vars.push(var);
        self.loop_depth += 1;
        let body = self.block_body();
        self.loop_depth -= 1;
        self.loop_vars.pop();
        let body = body?;
        self.ops.push((Op::For { range, body }, at.line, at.col));
        Ok(())
    }

    /// `int name;` (or `int[n] name;`): a name a `switch` will read, as Qiskit declares it.
    fn int_declaration(&mut self) -> Result<(), ParseError> {
        self.next();
        if self.is_sym("[") {
            self.next();
            self.expect_index()?;
            self.expect_sym("]")?;
        }
        let (name, nt) = self.expect_ident()?;
        if self.is_sym("=") {
            let t = self.peek().clone();
            return self.err(
                &t,
                "an `int` takes its value only from the assignment right before a `switch`",
            );
        }
        self.expect_sym(";")?;
        if self.name_taken(&name) {
            return self.err(&nt, format!("`{name}` is already declared"));
        }
        self.ints.push(name);
        Ok(())
    }

    /// `x = c; switch (x) { case v, … { … } … default { … } }`, where `x` is a declared
    /// `int` and `c` a bit register or one clbit: the switch reads the value of `c`.
    fn switch_statement(&mut self, at: &Token) -> Result<(), ParseError> {
        let (name, _) = self.expect_ident()?;
        self.expect_sym("=")?;
        let value = self.switch_value(at)?;
        self.expect_sym(";")?;
        let st = self.next();
        if !matches!(&st.tok, Tok::Ident(w) if w == "switch") {
            return self.err(
                &st,
                format!("`{name}` may only be assigned right before `switch ({name})`"),
            );
        }
        self.expect_sym("(")?;
        let (target, tt) = self.expect_ident()?;
        if target != name {
            return self.err(
                &tt,
                format!("this `switch` must read `{name}`, assigned just before it"),
            );
        }
        self.expect_sym(")")?;
        let open = self.peek().clone();
        self.expect_sym("{")?;
        let mut cases = Vec::new();
        let mut default = None;
        loop {
            let ct = self.next();
            match &ct.tok {
                Tok::Sym("}") => break,
                Tok::Ident(w) if w == "case" || w == "default" => {
                    if default.is_some() {
                        return self.err(&ct, "`default` must be the last branch of a `switch`");
                    }
                    let mut values = Vec::new();
                    if w == "case" {
                        values.push(self.case_value()?);
                        while self.is_sym(",") {
                            self.next();
                            values.push(self.case_value()?);
                        }
                    }
                    if self.is_sym(":") {
                        let t = self.peek().clone();
                        return self.err(
                            &t,
                            "the C-style `case v: { … } break;` form is not supported; write `case v { … }`",
                        );
                    }
                    if !self.is_sym("{") {
                        let t = self.peek().clone();
                        return self.err(
                            &t,
                            format!("expected `{{` after `{w}`, found {}", describe(&t.tok)),
                        );
                    }
                    let body = self.block_body()?;
                    if w == "case" {
                        cases.push(Case::new(values, body));
                    } else {
                        default = Some(body);
                    }
                }
                Tok::Eof => return self.err(&open, "unclosed `{` of a `switch`"),
                other => {
                    return self.err(
                        &ct,
                        format!(
                            "expected `case`, `default` or `}}`, found {}",
                            describe(other)
                        ),
                    )
                }
            }
        }
        self.ops.push((
            Op::Switch {
                value,
                cases,
                default: default.unwrap_or_default(),
            },
            at.line,
            at.col,
        ));
        Ok(())
    }

    /// One `case` value: a non-negative integer literal.
    fn case_value(&mut self) -> Result<u64, ParseError> {
        let t = self.next();
        match t.tok {
            Tok::Num(v) if v >= 0.0 && v.fract() == 0.0 && v < 1.8e19 => Ok(v as u64),
            ref other => self.err(
                &t,
                format!(
                    "expected a non-negative integer case value, found {}",
                    describe(other)
                ),
            ),
        }
    }

    /// The ops of one block body (`if`, `else`, loop or `case`): one statement or a
    /// `{ … }` block of statements without declarations.
    fn block_body(&mut self) -> Result<Vec<Op>, ParseError> {
        let outer = std::mem::take(&mut self.ops);
        self.block_depth += 1;
        let parsed = self.block_statements();
        self.block_depth -= 1;
        let body = std::mem::replace(&mut self.ops, outer);
        parsed?;
        Ok(body.into_iter().map(|(op, _, _)| op).collect())
    }

    fn block_statements(&mut self) -> Result<(), ParseError> {
        if !self.is_sym("{") {
            return self.statement(false);
        }
        let open = self.next();
        while !self.is_sym("}") {
            if self.peek().tok == Tok::Eof {
                return self.err(&open, "unclosed `{` of a block body");
            }
            self.statement(false)?;
        }
        self.next();
        Ok(())
    }

    /// A condition: one term, or terms joined by `&&`, as one [`Condition`] on the
    /// clbits the terms name.
    fn condition(&mut self) -> Result<Condition, ParseError> {
        let at = self.peek().clone();
        let mut bits = self.condition_term()?;
        while self.is_sym("&&") {
            self.next();
            bits.extend(self.condition_term()?);
        }
        let mut clbits: Vec<usize> = Vec::new();
        let mut value = 0u64;
        for (clbit, bit) in bits {
            match clbits.iter().position(|&c| c == clbit) {
                Some(k) if (value >> k & 1 == 1) == bit => {}
                Some(_) => {
                    return self.meaning_err(
                        &at,
                        format!("the condition requires clbit {clbit} to be both 0 and 1"),
                    )
                }
                None => {
                    if clbits.len() == 64 {
                        return self.meaning_err(&at, "a condition may name at most 64 clbits");
                    }
                    value |= u64::from(bit) << clbits.len();
                    clbits.push(clbit);
                }
            }
        }
        Ok(Condition::register(clbits, value))
    }

    /// One term of a condition, as `(clbit, required value)` pairs: `(cond)`, `!b`, `b`,
    /// `b == 0|1|true|false`, or `reg == integer` (bit `k` of the integer is `reg[k]`).
    fn condition_term(&mut self) -> Result<Vec<(usize, bool)>, ParseError> {
        if self.is_sym("(") {
            self.next();
            let inner = self.condition()?;
            self.expect_sym(")")?;
            let Condition::Register { clbits, value } = inner else {
                unreachable!("`condition` builds register conditions");
            };
            return Ok(clbits
                .iter()
                .enumerate()
                .map(|(k, &c)| (c, value >> k & 1 == 1))
                .collect());
        }
        let negated = self.is_sym("!");
        if negated {
            self.next();
        }
        let at = self.peek().clone();
        let operand = self.operand(Kind::Bit)?;
        let clbits = operand.indices;
        if !negated && self.is_sym("==") {
            self.next();
            let vt = self.next();
            let value = match &vt.tok {
                Tok::Num(v) if *v >= 0.0 && v.fract() == 0.0 && *v < 1.8e19 => *v as u64,
                Tok::Ident(w) if w == "true" => 1,
                Tok::Ident(w) if w == "false" => 0,
                other => {
                    return self.err(
                        &vt,
                        format!(
                            "expected a non-negative integer or `true`/`false`, found {}",
                            describe(other)
                        ),
                    )
                }
            };
            if clbits.len() < 64 && value >> clbits.len() != 0 {
                return self.meaning_err(
                    &vt,
                    format!("{value} does not fit in {} bits", clbits.len()),
                );
            }
            return Ok(clbits
                .iter()
                .enumerate()
                .map(|(k, &c)| (c, value >> k & 1 == 1))
                .collect());
        }
        if clbits.len() != 1 {
            return self.meaning_err(
                &at,
                "compare a register with an integer (`reg == k`); only a single bit is a condition by itself",
            );
        }
        Ok(vec![(clbits[0], !negated)])
    }

    /// The condition of an `if` or `while`, after its `(`: the M11 forms (bits, a register
    /// compared with an integer, joined by `&&`) stay a register [`Condition`]; anything
    /// else is an expression.
    ///
    /// A condition that looks like an M11 form is read as one; when that reading fails on
    /// its shape (such as `!(c == 3)`), the expression reader gets it, and when both
    /// fail the M11 message is the one reported. A condition the M11 reader rejects for
    /// its meaning (`c[0] && !c[0]`, a value too wide for the register) stays an error.
    fn guard(&mut self) -> Result<Condition, ParseError> {
        let mut register_error = None;
        if self.register_condition_ahead() {
            let start = self.pos;
            self.semantic_error = false;
            match self.condition() {
                Ok(condition) if self.is_sym(")") => return Ok(condition),
                Err(e) if self.semantic_error => return Err(e),
                Err(e) => register_error = Some(e),
                Ok(_) => {}
            }
            self.pos = start;
        }
        match self.expression() {
            Ok(e) => Ok(Condition::expr(e)),
            Err(e) => Err(register_error.unwrap_or(e)),
        }
    }

    /// An error about what a register condition says, which the expression reader must
    /// not second-guess.
    fn meaning_err<T>(&mut self, at: &Token, msg: impl Into<String>) -> Result<T, ParseError> {
        self.semantic_error = true;
        self.err(at, msg)
    }

    /// True when every token up to the closing `)` belongs to the M11 condition forms.
    fn register_condition_ahead(&self) -> bool {
        let mut depth = 0usize;
        let mut k = self.pos;
        loop {
            match &self.toks[k].tok {
                Tok::Sym("(") => depth += 1,
                Tok::Sym(")") => {
                    if depth == 0 {
                        return true;
                    }
                    depth -= 1;
                }
                Tok::Sym("!" | "&&" | "[" | "]") | Tok::Num(_) => {}
                Tok::Sym("==") => {
                    match &self.toks[k + 1].tok {
                        Tok::Num(_) => {}
                        Tok::Ident(w) if w == "true" || w == "false" => {}
                        // A name the program declares is an expression operand; any
                        // other name is the M11 form's mistake to report.
                        Tok::Ident(w) if self.var_index(w).is_some() || self.is_bit_register(w) => {
                            return false
                        }
                        Tok::Ident(_) => {}
                        _ => return false,
                    }
                    // Skip the operand just checked.
                    k += 1;
                }
                Tok::Ident(w) => {
                    if !(w == "true" || w == "false" || self.is_bit_register(w)) {
                        return false;
                    }
                }
                _ => return false,
            }
            k += 1;
        }
    }

    /// What a `switch` reads, after `x =`: a bit register or one clbit (as Qiskit writes
    /// them), otherwise an expression.
    fn switch_value(&mut self, at: &Token) -> Result<Value, ParseError> {
        let start = self.pos;
        let names_bits = matches!(&self.peek().tok, Tok::Ident(w)
            if self.registers.iter().any(|r| r.name == *w && r.kind == Kind::Bit));
        if names_bits {
            if let Ok(operand) = self.operand(Kind::Bit) {
                if self.is_sym(";") {
                    if operand.indices.len() > 64 {
                        return self.err(at, "a `switch` may read at most 64 clbits");
                    }
                    return Ok(Value::Register(operand.indices));
                }
            }
            self.pos = start;
        }
        Ok(Value::Expr(self.expression()?))
    }

    /// `bool name [= expr];` or `uint[n] name [= expr];` (a variable lives for the whole
    /// circuit, so it is declared at the top level).
    fn var_declaration(&mut self) -> Result<(), ParseError> {
        let kw = self.next();
        let ty = if matches!(&kw.tok, Tok::Ident(w) if w == "bool") {
            ClassicalType::Bool
        } else if matches!(&kw.tok, Tok::Ident(w) if w == "float") {
            self.float_width(&kw)?;
            ClassicalType::Float
        } else {
            if !self.is_sym("[") {
                return self.err(&kw, "write the width of a `uint` as `uint[n]`");
            }
            self.next();
            let wt = self.peek().clone();
            let n = self.expect_index()?;
            self.expect_sym("]")?;
            if !(1..=64).contains(&n) {
                return self.err(&wt, format!("`uint[{n}]`: the width must be 1 to 64"));
            }
            ClassicalType::Uint(n as u8)
        };
        let (name, nt) = self.expect_ident()?;
        if self.name_taken(&name) {
            return self.err(&nt, format!("`{name}` is already declared"));
        }
        let init = if self.is_sym("=") {
            self.next();
            // The name is not visible to its own initialiser.
            Some(self.expression()?)
        } else {
            None
        };
        self.expect_sym(";")?;
        let var = self.vars.len();
        self.vars.push(VarInfo {
            name,
            ty,
            init: 0,
            initialized: false,
        });
        if let Some(value) = init {
            self.assign_var(&kw, var, value, true);
        }
        Ok(())
    }

    /// The `[64]` after `float`: the only width Q-Core's `float` has.
    fn float_width(&mut self, kw: &Token) -> Result<(), ParseError> {
        if !self.is_sym("[") {
            return self.err(kw, "write a float as `float[64]`, its only width here");
        }
        self.next();
        let wt = self.peek().clone();
        let n = self.expect_index()?;
        self.expect_sym("]")?;
        if n != 64 {
            return self.err(&wt, format!("`float[{n}]`: the only float width is 64"));
        }
        Ok(())
    }

    /// `name = expr;` for a declared variable, or `name[k] = expr;` for one bit of a
    /// `uint` variable.
    fn assignment(&mut self, at: &Token) -> Result<(), ParseError> {
        let (name, nt) = self.expect_ident()?;
        let Some(var) = self.var_index(&name) else {
            return self.err(&nt, format!("`{name}` is not a variable"));
        };
        let index = if self.is_sym("[") {
            self.next();
            let k = self.expression()?;
            self.expect_sym("]")?;
            Some(k)
        } else {
            None
        };
        self.expect_sym("=")?;
        let value = self.expression()?;
        self.expect_sym(";")?;
        match index {
            Some(k) => {
                let target = Target::Index(Var(var as u32), k);
                self.ops
                    .push((Op::Store { target, value }, at.line, at.col));
            }
            None => self.assign_var(at, var, value, false),
        }
        Ok(())
    }

    /// A literal that `var` takes as its initial value (right at its declaration, or in
    /// the leading declarations before the first op, as Qiskit writes `u = 3;`) sets
    /// `init`; every other assignment is an [`Op::Store`].
    fn assign_var(&mut self, at: &Token, var: usize, value: Expr, declaring: bool) {
        let info = &mut self.vars[var];
        if let Expr::Literal { ty, value: v } = &value {
            let fits = match (info.ty, *ty) {
                (ClassicalType::Bool, ClassicalType::Bool) => true,
                (ClassicalType::Float, ClassicalType::Float) => true,
                (ClassicalType::Uint(n), ClassicalType::Uint(m)) => m <= n,
                _ => false,
            };
            let leading = self.block_depth == 0 && self.ops.is_empty() && !info.initialized;
            if fits && (declaring || leading) {
                info.init = *v;
                info.initialized = true;
                return;
            }
        }
        let target = Target::Var(Var(var as u32));
        self.ops
            .push((Op::Store { target, value }, at.line, at.col));
    }

    /// An expression with OpenQASM 3's precedence over clbits, registers, variables,
    /// integer and float literals.
    fn expression(&mut self) -> Result<Expr, ParseError> {
        self.binary_expression(0)
    }

    fn binary_expression(&mut self, level: usize) -> Result<Expr, ParseError> {
        if level == LEVELS.len() {
            return self.unary_expression();
        }
        let mut lhs = self.binary_expression(level + 1)?;
        loop {
            let op = match self.peek().tok {
                Tok::Sym(s) => LEVELS[level].iter().find(|(name, _)| *name == s),
                _ => None,
            };
            let Some(&(_, op)) = op else {
                return Ok(lhs);
            };
            self.next();
            let rhs = self.binary_expression(level + 1)?;
            lhs = Expr::binary(op, lhs, rhs);
        }
    }

    fn unary_expression(&mut self) -> Result<Expr, ParseError> {
        let t = self.peek().clone();
        match t.tok {
            Tok::Sym("!") => {
                self.next();
                Ok(Expr::unary(UnaryOp::LogicNot, self.unary_expression()?))
            }
            Tok::Sym("~") => {
                self.next();
                Ok(Expr::unary(UnaryOp::BitNot, self.unary_expression()?))
            }
            Tok::Sym("-") => {
                self.next();
                // `-1.5` is the literal −1.5, as Qiskit writes a negative float value; any
                // other operand is negated by `Negate`, which takes a float only.
                Ok(match self.unary_expression()? {
                    Expr::Literal {
                        ty: ClassicalType::Float,
                        value,
                    } => Expr::float(-f64::from_bits(value)),
                    operand => Expr::unary(UnaryOp::Negate, operand),
                })
            }
            _ => self.primary_expression(),
        }
    }

    fn primary_expression(&mut self) -> Result<Expr, ParseError> {
        let t = self.next();
        self.refuse_loop_var(&t)?;
        match &t.tok {
            Tok::Sym("(") => {
                let inner = self.expression()?;
                self.expect_sym(")")?;
                Ok(inner)
            }
            Tok::Num(v) => match t.int {
                Some(v) => Ok(Expr::uint(v)),
                None if t.integer => self.err(&t, "expected an integer that fits 64 bits"),
                None if v.is_finite() => Ok(Expr::float(*v)),
                None => self.err(&t, "a float literal must be finite"),
            },
            Tok::Ident(w) if w == "float" => {
                self.float_width(&t)?;
                self.expect_sym("(")?;
                let inner = self.expression()?;
                self.expect_sym(")")?;
                Ok(Expr::cast(ClassicalType::Float, inner))
            }
            Tok::Ident(w) if w == "true" || w == "false" => Ok(Expr::bool(w == "true")),
            Tok::Ident(w) if w == "inf" => Ok(Expr::float(f64::INFINITY)),
            Tok::Ident(w) if w == "bool" => {
                self.expect_sym("(")?;
                let inner = self.expression()?;
                self.expect_sym(")")?;
                Ok(Expr::cast(ClassicalType::Bool, inner))
            }
            Tok::Ident(w) if w == "uint" => {
                self.expect_sym("[")?;
                let wt = self.peek().clone();
                let n = self.expect_index()?;
                self.expect_sym("]")?;
                if !(1..=64).contains(&n) {
                    return self.err(&wt, format!("`uint[{n}]`: the width must be 1 to 64"));
                }
                self.expect_sym("(")?;
                let inner = self.expression()?;
                self.expect_sym(")")?;
                Ok(Expr::cast(ClassicalType::Uint(n as u8), inner))
            }
            Tok::Ident(name) => self.named_value(&t, name),
            other => self.err(
                &t,
                format!("expected an expression, found {}", describe(other)),
            ),
        }
    }

    /// A variable, a clbit `c[i]` or a whole bit register `c` read in an expression;
    /// `v[k]` of a variable and `c[k]` with a computed `k` read one bit (`Index`).
    fn named_value(&mut self, at: &Token, name: &str) -> Result<Expr, ParseError> {
        if let Some(var) = self.var_index(name) {
            let var = Expr::var(Var(var as u32));
            return Ok(if self.is_sym("[") {
                self.next();
                let k = self.expression()?;
                self.expect_sym("]")?;
                Expr::index(var, k)
            } else {
                var
            });
        }
        let register = self
            .registers
            .iter()
            .find(|r| r.name == name && r.kind == Kind::Bit)
            .map(|r| (r.start, r.size));
        let Some((start, size)) = register else {
            let message = if self.registers.iter().any(|r| r.name == name) {
                format!("`{name}` is not a bit register")
            } else {
                format!("`{name}` is not a declared variable or bit register")
            };
            return self.err(at, message);
        };
        // `c[3]` is the clbit; `c[k]` with any other index reads the register's bit `k`.
        let constant_index = matches!(
            (self.toks.get(self.pos + 1), self.toks.get(self.pos + 2)),
            (
                Some(Token {
                    tok: Tok::Num(_),
                    ..
                }),
                Some(Token {
                    tok: Tok::Sym("]"),
                    ..
                })
            )
        );
        if self.is_sym("[") && !constant_index {
            self.next();
            let k = self.expression()?;
            self.expect_sym("]")?;
            if size > 64 {
                return self.err(
                    at,
                    format!("`{name}` has more than 64 bits; an expression reads at most 64"),
                );
            }
            Ok(Expr::index(
                Expr::register((start..start + size).collect()),
                k,
            ))
        } else if self.is_sym("[") {
            self.next();
            let it = self.peek().clone();
            let i = self.expect_index()?;
            self.expect_sym("]")?;
            if i >= size {
                return self.err(&it, format!("index {i} out of range for `{name}[{size}]`"));
            }
            Ok(Expr::clbit(start + i))
        } else if size > 64 {
            self.err(
                at,
                format!("`{name}` has more than 64 bits; an expression reads at most 64"),
            )
        } else {
            Ok(Expr::register((start..start + size).collect()))
        }
    }

    /// A statement inside a gate body: only (modified) gate calls.
    fn body_statement(&mut self) -> Result<(), ParseError> {
        let t = self.peek().clone();
        match &t.tok {
            Tok::Ident(w) if MODIFIERS.contains(&w.as_str()) => self.modified_call(&t),
            Tok::Ident(w) if gate_arity(w).is_some() || self.find_gate(w).is_some() => {
                self.gate_call(&t, Mods::none())
            }
            Tok::Ident(w) => self.err(
                &t,
                format!("`{w}` is not a gate call; a gate body may contain only gate calls defined before this gate"),
            ),
            other => self.err(
                &t,
                format!("expected a gate call, found {}", describe(other)),
            ),
        }
    }

    /// `input float[64] name;` declares the next parameter index.
    fn input_declaration(&mut self) -> Result<(), ParseError> {
        self.next();
        let (ty, tt) = self.expect_ident()?;
        let width_ok = if self.is_sym("[") {
            self.next();
            let w = self.expect_index()?;
            self.expect_sym("]")?;
            w == 64
        } else {
            true
        };
        if ty != "float" || !width_ok {
            return self.err(&tt, "only `input float[64]` parameters are supported");
        }
        let (name, nt) = self.expect_ident()?;
        self.expect_sym(";")?;
        if self.name_taken(&name) {
            return self.err(&nt, format!("`{name}` is already declared"));
        }
        self.inputs.push(name);
        Ok(())
    }

    /// `gate name(params) qubits { body }`; the body is parsed when the gate is called.
    fn gate_definition(&mut self) -> Result<(), ParseError> {
        self.next();
        let (name, nt) = self.expect_ident()?;
        if self.name_taken(&name) || MODIFIERS.contains(&name.as_str()) {
            return self.err(&nt, format!("`{name}` is already defined"));
        }
        let mut params = Vec::new();
        if self.is_sym("(") {
            self.next();
            if !self.is_sym(")") {
                params = self.ident_list()?;
            }
            self.expect_sym(")")?;
        }
        let qubits = self.ident_list()?;
        for (k, (n, t)) in params.iter().chain(&qubits).enumerate() {
            if params.iter().chain(&qubits).take(k).any(|(m, _)| m == n) {
                return self.err(
                    t,
                    format!("`{n}` is used twice in the definition of `{name}`"),
                );
            }
        }
        let open = self.peek().clone();
        self.expect_sym("{")?;
        let start = self.pos;
        let mut depth = 1;
        loop {
            let t = self.next();
            match t.tok {
                Tok::Sym("{") => depth += 1,
                Tok::Sym("}") => {
                    depth -= 1;
                    if depth == 0 {
                        let mut body = self.toks[start..self.pos - 1].to_vec();
                        body.push(Token { tok: Tok::Eof, ..t });
                        self.gates.push(GateDef {
                            name,
                            params: params.into_iter().map(|(n, _)| n).collect(),
                            qubits: qubits.into_iter().map(|(n, _)| n).collect(),
                            body,
                        });
                        return Ok(());
                    }
                }
                Tok::Eof => return self.err(&open, format!("unterminated body of gate `{name}`")),
                _ => {}
            }
        }
    }

    /// `ctrl @ negctrl(n) @ inv @ pow(k) @ ... name(params) qubits;`
    fn modified_call(&mut self, at: &Token) -> Result<(), ParseError> {
        let mut mods = Mods::none();
        loop {
            let t = self.peek().clone();
            let Tok::Ident(w) = &t.tok else {
                return self.gate_call(at, mods);
            };
            match w.as_str() {
                "ctrl" | "negctrl" => {
                    self.next();
                    let mut n = 1;
                    if self.is_sym("(") {
                        self.next();
                        let vt = self.peek().clone();
                        let v = self.expr()?;
                        if !(v.is_const()
                            && v.constant >= 1.0
                            && v.constant.fract() == 0.0
                            && v.constant <= MAX_PHYSICAL as f64)
                        {
                            return self.err(
                                &vt,
                                format!("the `{w}` count must be a constant positive integer"),
                            );
                        }
                        n = v.constant as usize;
                        self.expect_sym(")")?;
                    }
                    self.expect_sym("@")?;
                    mods.controls.extend(std::iter::repeat_n(w == "negctrl", n));
                }
                "inv" => {
                    self.next();
                    self.expect_sym("@")?;
                    mods.exponent = -mods.exponent;
                }
                "pow" => {
                    self.next();
                    self.expect_sym("(")?;
                    let vt = self.peek().clone();
                    self.refuse_loop_vars_in_parentheses()?;
                    let v = self.expr()?;
                    if !(v.is_const()
                        && v.constant.fract() == 0.0
                        && v.constant.abs() <= MAX_POW as f64)
                    {
                        return self.err(
                            &vt,
                            format!("the `pow` exponent must be a constant integer of at most {MAX_POW} in size"),
                        );
                    }
                    self.expect_sym(")")?;
                    self.expect_sym("@")?;
                    mods.exponent *= v.constant as i64;
                    if mods.exponent.abs() > MAX_POW {
                        return self.err(&vt, format!("the net power exceeds {MAX_POW}"));
                    }
                }
                _ => return self.gate_call(at, mods),
            }
        }
    }

    fn push_measures(&mut self, at: &Token, q: Operand, c: Operand) -> Result<(), ParseError> {
        if q.indices.len() != c.indices.len() {
            return self.err(at, "measure needs as many bits as qubits");
        }
        for (&qubit, &clbit) in q.indices.iter().zip(&c.indices) {
            self.ops
                .push((Op::Measure { qubit, clbit }, at.line, at.col));
        }
        Ok(())
    }

    /// A call of a standard or defined gate, with the modifiers in front of it.
    fn gate_call(&mut self, at: &Token, mods: Mods) -> Result<(), ParseError> {
        let controls = mods.controls.len();
        let (name, nt) = self.expect_ident()?;
        let custom = self.find_gate(&name);
        let (num_params, num_qubits) = match (gate_arity(&name), custom) {
            (Some(arity), _) => arity,
            (None, Some(g)) => (self.gates[g].params.len(), self.gates[g].qubits.len()),
            (None, None) => return self.err(&nt, format!("unknown gate `{name}`")),
        };
        let params = self.call_params()?;
        if params.len() != num_params {
            return self.err(
                at,
                format!(
                    "`{name}` takes {num_params} parameter(s), got {}",
                    params.len()
                ),
            );
        }
        let operands = self.operand_list(Kind::Qubit)?;
        if operands.len() != controls + num_qubits {
            return self.err(
                at,
                format!(
                    "`{name}` acts on {} qubit(s), got {}",
                    controls + num_qubits,
                    operands.len()
                ),
            );
        }
        self.expect_sym(";")?;
        for tuple in self.broadcast(at, &operands)? {
            // A lowered call may leave a qubit untouched (`ctrl @ id`, a control on a
            // gate whose body skips a qubit), so `Circuit::push` would not see a repeat.
            // A repeat in a standard call inside a body is reported at the outermost
            // call, like any invalid op a body produces.
            if let Some(q) = repeated(&tuple) {
                let (line, col) = match custom {
                    Some(_) => (at.line, at.col),
                    None => self.position(at),
                };
                return Err(ParseError::new(
                    line,
                    col,
                    format!("qubit {q} used twice in one gate call"),
                ));
            }
            let start = self.ops.len();
            match custom {
                Some(g) => {
                    self.expand(at, g, &params, &tuple[controls..])?;
                    if controls > 0 {
                        self.control_since(at, start, &tuple[..controls])?;
                    }
                }
                None => {
                    let own = split_controls(&name).1;
                    for op in standard_ops(&name, controls + own, &params, &tuple) {
                        self.push_op(op, at);
                    }
                }
            }
            if mods.exponent != 1 || mods.controls.contains(&true) {
                self.apply_modifiers(at, start, &mods, &tuple)?;
            }
        }
        Ok(())
    }

    /// Controls the ops pushed since `start` (one call of a defined gate) on `c`, the
    /// qubits of the `ctrl`/`negctrl` modifiers.
    fn control_since(&mut self, at: &Token, start: usize, c: &[usize]) -> Result<(), ParseError> {
        let body: Vec<(Op, usize, usize)> = self.ops.drain(start..).collect();
        for (op, line, col) in body {
            match controlled(op, c) {
                Some(ops) => self.ops.extend(ops.into_iter().map(|op| (op, line, col))),
                None => return self.err(at, "this operation cannot be controlled"),
            }
        }
        if self.ops.len() - start > MAX_EXPANSION {
            return self.err(at, "the modified gate expands to too many operations");
        }
        Ok(())
    }

    /// Rewrites the ops pushed since `start` (one call of the gate) for `inv`/`pow`
    /// (inverse, then repeat) and `negctrl` (X on each negated control around it all).
    fn apply_modifiers(
        &mut self,
        at: &Token,
        start: usize,
        mods: &Mods,
        tuple: &[usize],
    ) -> Result<(), ParseError> {
        let body: Vec<(Op, usize, usize)> = self.ops.drain(start..).collect();
        let times = mods.exponent.unsigned_abs() as usize;
        if times == 0 {
            // pow(0) is the identity; the qubits were still checked as operands.
            return Ok(());
        }
        if body.len().saturating_mul(times) > MAX_EXPANSION {
            return self.err(at, "the modified gate expands to too many operations");
        }
        let body = if mods.exponent < 0 {
            let mut inverted = Vec::with_capacity(body.len());
            for (op, line, col) in body.into_iter().rev() {
                match invert(op) {
                    Some(op) => inverted.push((op, line, col)),
                    None => return self.err(at, "this operation cannot be inverted"),
                }
            }
            inverted
        } else {
            body
        };
        let flips: Vec<usize> = mods
            .controls
            .iter()
            .zip(tuple)
            .filter_map(|(&negated, &q)| negated.then_some(q))
            .collect();
        let x = |target| Op::Gate {
            gate: Gate::X,
            target,
        };
        for &q in &flips {
            self.push_op(x(q), at);
        }
        for _ in 0..times {
            self.ops.extend(body.iter().cloned());
        }
        for &q in &flips {
            self.push_op(x(q), at);
        }
        Ok(())
    }

    /// Inlines the body of gate `g` with its parameters and qubits bound.
    fn expand(
        &mut self,
        at: &Token,
        g: usize,
        params: &[Val],
        qubits: &[usize],
    ) -> Result<(), ParseError> {
        if self.frames.is_empty() {
            self.site = (at.line, at.col);
        }
        let def = &self.gates[g];
        let frame = Frame {
            params: def
                .params
                .iter()
                .cloned()
                .zip(params.iter().cloned())
                .collect(),
            qubits: def
                .qubits
                .iter()
                .cloned()
                .zip(qubits.iter().copied())
                .collect(),
            visible: g,
        };
        let body = def.body.clone();
        let toks = std::mem::replace(&mut self.toks, body);
        let pos = std::mem::replace(&mut self.pos, 0);
        self.frames.push(frame);
        // On error the parse is abandoned, so the saved state need not be restored.
        while self.peek().tok != Tok::Eof {
            self.body_statement()?;
        }
        self.frames.pop();
        self.toks = toks;
        self.pos = pos;
        Ok(())
    }
}

/// The first qubit that appears twice in `qubits`.
fn repeated(qubits: &[usize]) -> Option<usize> {
    qubits
        .iter()
        .enumerate()
        .find_map(|(k, &q)| qubits[..k].contains(&q).then_some(q))
}

fn describe(tok: &Tok) -> String {
    match tok {
        Tok::Ident(s) => format!("`{s}`"),
        Tok::Num(v) => format!("number {v}"),
        Tok::Str(s) => format!("string \"{s}\""),
        Tok::Sym(s) => format!("`{s}`"),
        Tok::Physical(n) => format!("`${n}`"),
        Tok::Eof => "end of input".into(),
    }
}

/// True for a name the exporter's own layout or the parser's grammar already uses, which a
/// declared variable must not take (`to_qasm3` refuses such a variable).
pub(crate) fn is_reserved(name: &str) -> bool {
    const WORDS: &[&str] = &[
        "OPENQASM", "include", "qubit", "bit", "qreg", "creg", "input", "gate", "int", "bool",
        "uint", "true", "false", "measure", "reset", "delay", "barrier", "if", "else", "while",
        "for", "switch", "case", "default", "break", "continue", "in", "c", "q", "float",
    ];
    let numbered = |prefix: &str| {
        name.strip_prefix(prefix)
            .is_some_and(|rest| rest.chars().all(|d| d.is_ascii_digit()))
    };
    WORDS.contains(&name)
        || gate_arity(name).is_some()
        || CONSTANTS.contains(&name)
        || MODIFIERS.contains(&name)
        || UNSUPPORTED.contains(&name)
        || numbered("p")
        || numbered("_loop_i_")
        || name == "switch_dummy"
        || name
            .strip_prefix("switch_dummy_")
            .is_some_and(|rest| rest.chars().all(|d| d.is_ascii_digit()))
}

/// Parses an OpenQASM 3 program in Q-Core's subset into a circuit.
///
/// Registers are laid out in declaration order: the first declared qubit is qubit 0.
/// A program may instead address physical qubits `$k` (as Qiskit does for laid-out
/// circuits); `$k` is qubit `k` and the circuit has `max k + 1` qubits.
///
/// `input float[64]` parameters become `Angle::Param` indices in declaration order,
/// so the result is a template to `bind`. `if (condition) … else …` becomes an
/// [`Op::IfElse`]; a condition is a bit (`c[i]`, `!c[i]`, `c[i] == 1`), a register
/// compared with an integer (`c == 5`), or such terms joined by `&&`. `while (cond)`
/// becomes [`Op::While`]; `for int _ in [a:b]` (or `[a:s:b]`, end inclusive) an
/// [`Op::For`] whose body may not use the loop variable; `break;` / `continue;` the
/// jumps; and `int x;` … `x = c;` `switch (x) { case v, … { … } default { … } }`
/// (the assignment right before the `switch`, as Qiskit writes it) an [`Op::Switch`]
/// reading `c`, or any classical expression assigned there. `bool` / `uint[n]`
/// variables become declarations with an initial value (a literal assigned in the
/// leading declarations, as Qiskit writes it) and [`Op::Store`]s; a condition that is
/// not one of the forms above is an expression ([`Condition::Expr`]). `gate` definitions are inlined at every
/// call; a body's statements are checked when it is called, and an invalid op it
/// produces (such as a repeated qubit) is reported at the outermost call.
pub fn parse(src: &str) -> Result<Circuit, ParseError> {
    let mut p = Parser {
        toks: lex(src)?,
        pos: 0,
        registers: Vec::new(),
        num_qubits: 0,
        num_clbits: 0,
        physical: false,
        inputs: Vec::new(),
        gates: Vec::new(),
        frames: Vec::new(),
        site: (0, 0),
        ops: Vec::new(),
        block_depth: 0,
        loop_depth: 0,
        loop_vars: Vec::new(),
        ints: Vec::new(),
        vars: Vec::new(),
        semantic_error: false,
    };
    let mut first = true;
    while p.peek().tok != Tok::Eof {
        p.statement(first)?;
        first = false;
    }
    let mut circuit = Circuit::new(p.num_qubits, p.num_clbits);
    for v in &p.vars {
        circuit
            .declare_var(v.name.clone(), v.ty, v.init)
            .map_err(|e| ParseError::new(1, 1, e.to_string()))?;
    }
    for (op, line, col) in p.ops {
        circuit
            .push(op)
            .map_err(|e| ParseError::new(line, col, e.to_string()))?;
    }
    Ok(circuit)
}
