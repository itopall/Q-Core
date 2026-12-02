//! Recursive-descent parser for the supported OpenQASM 3 subset.

use crate::lexer::{lex, Tok, Token};
use crate::ParseError;
use qcore_ir::{Angle, Circuit, Gate, Op};
use std::f64::consts::{E, PI, TAU};

/// `(parameters, qubits)` of every supported gate from `stdgates.inc`.
fn gate_arity(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "id" | "x" | "y" | "z" | "h" | "s" | "sdg" | "t" | "tdg" => (0, 1),
        "rx" | "ry" | "rz" | "p" | "phase" => (1, 1),
        "cx" | "CX" | "cz" | "swap" => (0, 2),
        "cp" | "cphase" => (1, 2),
        _ => return None,
    })
}

/// OpenQASM features outside the subset, named in the error message.
const UNSUPPORTED: &[&str] = &[
    "def", "defcal", "cal", "if", "else", "for", "while", "switch", "output", "const", "let",
    "float", "int", "uint", "angle", "bool", "duration", "stretch", "delay", "box", "gphase", "U",
    "opaque", "return", "extern",
];

/// Gate modifiers.
const MODIFIERS: &[&str] = &["ctrl", "negctrl", "inv", "pow"];

/// Built-in constants, which cannot be redeclared.
const CONSTANTS: &[&str] = &["pi", "π", "tau", "τ", "euler", "ℇ"];

const NOT_LINEAR: &str =
    "angle must be a constant or a sum of constant multiples of `input` parameters";

const CTRL_GATES: &str =
    "`ctrl @` and `negctrl @` are supported only on p, phase, cp, cphase, z, cz, and on x with one control";

/// Largest `|k|` accepted by `pow(k) @`.
const MAX_POW: i64 = 1 << 20;

/// Largest number of ops one modified call may expand to.
const MAX_EXPANSION: usize = 1 << 22;

/// The value of an angle expression: an affine form `constant + Σ coeff·params[index]`.
/// A bare `Angle` holds only one of those terms, but rotations and phases add
/// (`Rz(a + b) = Rz(a)·Rz(b)`), so a form lowers to one gate per term.
#[derive(Clone, Debug, PartialEq)]
struct Val {
    terms: Vec<(usize, f64)>,
    constant: f64,
}

impl Val {
    fn num(constant: f64) -> Val {
        Val {
            terms: Vec::new(),
            constant,
        }
    }

    fn param(index: usize) -> Val {
        Val {
            terms: vec![(index, 1.0)],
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
        for (index, coeff) in other.terms {
            match self.terms.iter_mut().find(|t| t.0 == index) {
                Some(t) => t.1 += coeff,
                None => self.terms.push((index, coeff)),
            }
        }
        self.constant += other.constant;
        self
    }

    /// The angles whose sum is this value: one per parameter term, then the constant
    /// (left out when it is zero and a term exists).
    fn angles(&self) -> Vec<Angle> {
        let mut out: Vec<Angle> = self
            .terms
            .iter()
            .map(|&(index, coeff)| Angle::Param { index, coeff })
            .collect();
        if out.is_empty() || self.constant != 0.0 {
            out.push(Angle::Value(self.constant));
        }
        out
    }
}

/// The ops for one call of the standard gate `name`; a parameter that is an affine
/// form gives one op per term.
fn build_op(name: &str, params: &[Val], q: &[usize]) -> Vec<Op> {
    let gate = |g: Gate| Op::Gate {
        gate: g,
        target: q[0],
    };
    let single = |g: Gate| vec![gate(g)];
    let rotation = |f: fn(Angle) -> Gate| -> Vec<Op> {
        params[0].angles().into_iter().map(|a| gate(f(a))).collect()
    };
    match name {
        "id" => single(Gate::I),
        "x" => single(Gate::X),
        "y" => single(Gate::Y),
        "z" => single(Gate::Z),
        "h" => single(Gate::H),
        "s" => single(Gate::S),
        "sdg" => single(Gate::Sdg),
        "t" => single(Gate::T),
        "tdg" => single(Gate::Tdg),
        "rx" => rotation(Gate::Rx),
        "ry" => rotation(Gate::Ry),
        "rz" => rotation(Gate::Rz),
        "p" | "phase" => rotation(Gate::Phase),
        "cx" | "CX" => vec![Op::Cx {
            control: q[0],
            target: q[1],
        }],
        "cz" => vec![Op::Cz { a: q[0], b: q[1] }],
        "swap" => vec![Op::Swap { a: q[0], b: q[1] }],
        // Only names accepted by `gate_arity` reach here; the last one is cp/cphase.
        _ => mcp(q, &params[0]),
    }
}

/// A phase on the state where every qubit of `q` is 1, one op per term of `lambda`.
fn mcp(q: &[usize], lambda: &Val) -> Vec<Op> {
    lambda
        .angles()
        .into_iter()
        .map(|a| Op::Mcp {
            qubits: q.to_vec(),
            lambda: a,
        })
        .collect()
}

/// True when `ctrl @` with `controls` controls on the standard gate `name` is an op
/// Q-Core has.
fn controllable(name: &str, controls: usize) -> bool {
    match name {
        "p" | "phase" | "cp" | "cphase" | "z" | "cz" => true,
        "x" => controls == 1,
        _ => false,
    }
}

/// The ops for `ctrl(n) @ name(params) q...`; `name` passed `controllable`.
fn build_controlled(name: &str, controls: usize, params: &[Val], q: &[usize]) -> Vec<Op> {
    match name {
        "x" => vec![Op::Cx {
            control: q[0],
            target: q[1],
        }],
        "z" if controls == 1 => vec![Op::Cz { a: q[0], b: q[1] }],
        "z" | "cz" => mcp(q, &Val::num(PI)),
        // p, phase, cp, cphase: a phase on the state where every qubit is 1.
        _ => mcp(q, &params[0]),
    }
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
        match t.tok {
            Tok::Num(v) if v >= 0.0 && v.fract() == 0.0 && v < 1e15 => Ok(v as usize),
            ref other => self.err(
                &t,
                format!("expected a non-negative integer, found {}", describe(other)),
            ),
        }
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
        match &t.tok {
            Tok::Num(v) => Ok(Val::num(*v)),
            Tok::Ident(name) => {
                if let Some(frame) = self.frames.last() {
                    if let Some((_, v)) = frame.params.iter().find(|(n, _)| n == name) {
                        return Ok(v.clone());
                    }
                } else if let Some(index) = self.inputs.iter().position(|n| n == name) {
                    return Ok(Val::param(index));
                }
                match name.as_str() {
                    "pi" | "π" => Ok(Val::num(PI)),
                    "tau" | "τ" => Ok(Val::num(TAU)),
                    "euler" | "ℇ" => Ok(Val::num(E)),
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
                // `c[i] = measure q[j];`
                let c = self.operand(Kind::Bit)?;
                self.expect_sym("=")?;
                let (m, mt) = self.expect_ident()?;
                if m != "measure" {
                    return self.err(&mt, "only `measure` may be assigned to bits");
                }
                let q = self.operand(Kind::Qubit)?;
                self.expect_sym(";")?;
                self.push_measures(&t, q, c)
            }
            _ => self.err(&t, format!("unknown gate or statement `{word}` (supported gates: id x y z h s sdg t tdg rx ry rz p cx cz swap cp, and gates defined with `gate`)")),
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
        if controls > 0 && (custom.is_some() || !controllable(&name, controls)) {
            return self.err(&nt, CTRL_GATES);
        }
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
            let start = self.ops.len();
            match custom {
                Some(g) => self.expand(at, g, &params, &tuple)?,
                None => {
                    let ops = if controls > 0 {
                        build_controlled(&name, controls, &params, &tuple)
                    } else {
                        build_op(&name, &params, &tuple)
                    };
                    for op in ops {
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
        if let Some(q) = qubits
            .iter()
            .enumerate()
            .find_map(|(k, q)| qubits[..k].contains(q).then_some(q))
        {
            return self.err(at, format!("qubit {q} used twice in one gate call"));
        }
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

/// Parses an OpenQASM 3 program in Q-Core's subset into a circuit.
///
/// Registers are laid out in declaration order: the first declared qubit is qubit 0.
/// A program may instead address physical qubits `$k` (as Qiskit does for laid-out
/// circuits); `$k` is qubit `k` and the circuit has `max k + 1` qubits.
///
/// `input float[64]` parameters become `Angle::Param` indices in declaration order,
/// so the result is a template to `bind`. `gate` definitions are inlined at every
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
    };
    let mut first = true;
    while p.peek().tok != Tok::Eof {
        p.statement(first)?;
        first = false;
    }
    let mut circuit = Circuit::new(p.num_qubits, p.num_clbits);
    for (op, line, col) in p.ops {
        circuit
            .push(op)
            .map_err(|e| ParseError::new(line, col, e.to_string()))?;
    }
    Ok(circuit)
}
