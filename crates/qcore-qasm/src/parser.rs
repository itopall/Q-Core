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
    "gate", "def", "defcal", "cal", "if", "else", "for", "while", "switch", "input", "output",
    "const", "let", "float", "int", "uint", "angle", "bool", "duration", "stretch", "delay", "box",
    "ctrl", "negctrl", "inv", "pow", "gphase", "U", "opaque", "return", "extern",
];

fn build_op(name: &str, params: &[f64], q: &[usize]) -> Op {
    let gate = |g: Gate| Op::Gate {
        gate: g,
        target: q[0],
    };
    let angle = || Angle::Value(params[0]);
    match name {
        "id" => gate(Gate::I),
        "x" => gate(Gate::X),
        "y" => gate(Gate::Y),
        "z" => gate(Gate::Z),
        "h" => gate(Gate::H),
        "s" => gate(Gate::S),
        "sdg" => gate(Gate::Sdg),
        "t" => gate(Gate::T),
        "tdg" => gate(Gate::Tdg),
        "rx" => gate(Gate::Rx(angle())),
        "ry" => gate(Gate::Ry(angle())),
        "rz" => gate(Gate::Rz(angle())),
        "p" | "phase" => gate(Gate::Phase(angle())),
        "cx" | "CX" => Op::Cx {
            control: q[0],
            target: q[1],
        },
        "cz" => Op::Cz { a: q[0], b: q[1] },
        "swap" => Op::Swap { a: q[0], b: q[1] },
        // Only names accepted by `gate_arity` reach here; the last one is cp/cphase.
        _ => Op::Mcp {
            qubits: vec![q[0], q[1]],
            lambda: angle(),
        },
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

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    registers: Vec<Register>,
    num_qubits: usize,
    num_clbits: usize,
    /// True once a physical qubit `$n` has been used.
    physical: bool,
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

    // ---------------------------------------------------------------- expressions

    fn expr(&mut self) -> Result<f64, ParseError> {
        let mut v = self.term()?;
        loop {
            if self.is_sym("+") {
                self.next();
                v += self.term()?;
            } else if self.is_sym("-") {
                self.next();
                v -= self.term()?;
            } else {
                return Ok(v);
            }
        }
    }

    fn term(&mut self) -> Result<f64, ParseError> {
        let mut v = self.unary()?;
        loop {
            if self.is_sym("*") {
                self.next();
                v *= self.unary()?;
            } else if self.is_sym("/") {
                let t = self.next();
                let d = self.unary()?;
                if d == 0.0 {
                    return self.err(&t, "division by zero");
                }
                v /= d;
            } else {
                return Ok(v);
            }
        }
    }

    fn unary(&mut self) -> Result<f64, ParseError> {
        if self.is_sym("-") {
            self.next();
            return Ok(-self.unary()?);
        }
        if self.is_sym("+") {
            self.next();
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<f64, ParseError> {
        let t = self.next();
        match &t.tok {
            Tok::Num(v) => Ok(*v),
            Tok::Ident(name) => match name.as_str() {
                "pi" | "π" => Ok(PI),
                "tau" | "τ" => Ok(TAU),
                "euler" | "ℇ" => Ok(E),
                _ => self.err(
                    &t,
                    format!("unknown constant `{name}` (parameters are not supported)"),
                ),
            },
            Tok::Sym("(") => {
                let v = self.expr()?;
                self.expect_sym(")")?;
                Ok(v)
            }
            other => self.err(&t, format!("expected a number, found {}", describe(other))),
        }
    }

    // ---------------------------------------------------------------- operands

    fn operand(&mut self, kind: Kind) -> Result<Operand, ParseError> {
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

    fn declare(
        &mut self,
        at: &Token,
        name: String,
        kind: Kind,
        size: usize,
    ) -> Result<(), ParseError> {
        if self.registers.iter().any(|r| r.name == name) {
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
            w if UNSUPPORTED.contains(&w) => {
                self.err(&t, format!("OpenQASM feature `{w}` is not supported by Q-Core"))
            }
            w if gate_arity(w).is_some() => self.gate_call(&t, &word),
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
            _ => self.err(&t, format!("unknown gate or statement `{word}` (supported gates: id x y z h s sdg t tdg rx ry rz p cx cz swap cp)")),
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

    fn gate_call(&mut self, at: &Token, name: &str) -> Result<(), ParseError> {
        self.next();
        let (num_params, num_qubits) = gate_arity(name).expect("caller checked the gate name");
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
        if operands.len() != num_qubits {
            return self.err(
                at,
                format!(
                    "`{name}` acts on {num_qubits} qubit(s), got {}",
                    operands.len()
                ),
            );
        }
        self.expect_sym(";")?;
        for tuple in self.broadcast(at, &operands)? {
            self.ops
                .push((build_op(name, &params, &tuple), at.line, at.col));
        }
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
pub fn parse(src: &str) -> Result<Circuit, ParseError> {
    let mut p = Parser {
        toks: lex(src)?,
        pos: 0,
        registers: Vec::new(),
        num_qubits: 0,
        num_clbits: 0,
        physical: false,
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
