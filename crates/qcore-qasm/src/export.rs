//! Writes a Q-Core circuit as OpenQASM 3 using `stdgates.inc` names.

use crate::ExportError;
use qcore_ir::{
    Angle, BinaryOp, Circuit, ClassicalType, Condition, Duration, Expr, Gate, LoopRange, Op,
    Target, TimeUnit, UnaryOp, Value,
};
use std::fmt::Write;

/// The name `to_qasm3` gives the variable of a `for` loop that `fors` loops enclose (0
/// the outermost) when gate angles in its body read it.
fn loop_name(fors: usize) -> String {
    format!("_loop_i_{fors}")
}

/// An angle as an expression: a number, a multiple of the `input` parameter `p<index>`,
/// or `offset + coeff*_loop_i_<d>` for a loop angle under `fors` enclosing loops.
fn number(angle: Angle, fors: usize) -> String {
    // `{:?}` is the shortest representation that parses back to the same f64.
    match angle {
        Angle::Value(v) => format!("{v:?}"),
        Angle::Param { index, coeff: 1.0 } => format!("p{index}"),
        Angle::Param { index, coeff } => format!("{coeff:?}*p{index}"),
        Angle::Loop { up, coeff, offset } => {
            // `push` checked that `up` loops enclose the gate.
            let name = loop_name(fors - 1 - usize::from(up));
            let term = if coeff == 1.0 {
                name
            } else {
                format!("{coeff:?}*{name}")
            };
            if offset == 0.0 {
                term
            } else {
                format!("{offset:?} + {term}")
            }
        }
    }
}

/// A duration literal such as `100.0ns` or `20dt` (an integer, as Qiskit writes it),
/// which parses back to the same value.
fn duration(d: Duration) -> String {
    match d.unit {
        TimeUnit::Dt if d.value < 1e15 => format!("{}dt", d.value as u64),
        // `abs` only turns -0.0 into 0.0, which the parser cannot read back otherwise.
        unit => format!("{:?}{}", d.value.abs(), unit.name()),
    }
}

fn gate_text(gate: Gate, fors: usize) -> String {
    let with = |name: &str, a: Angle| format!("{name}({})", number(a, fors));
    match gate {
        Gate::I => "id".into(),
        Gate::X => "x".into(),
        Gate::Y => "y".into(),
        Gate::Z => "z".into(),
        Gate::H => "h".into(),
        Gate::S => "s".into(),
        Gate::Sdg => "sdg".into(),
        Gate::T => "t".into(),
        Gate::Tdg => "tdg".into(),
        Gate::Rx(a) => with("rx", a),
        Gate::Ry(a) => with("ry", a),
        Gate::Rz(a) => with("rz", a),
        Gate::Phase(a) => with("p", a),
    }
}

/// OpenQASM 3 text for `circuit`, with one register `q` and one register `c`.
///
/// When an expression, a store or a `switch` reads a register other than the whole `c`
/// (a parsed program with several registers that reads one of them whole), the clbits
/// are declared instead as consecutive registers `bit[n0] c0; bit[n1] c1; …`, split at
/// both ends of every register read, and each clbit is written as a bit of its register
/// (`c1[0]`); a register condition on exactly one of them is written `c1 == k`.
///
/// Parameter `k` of an unbound circuit is declared as `input float[64] pk;` (every
/// index below `num_params`, in order, so `parse` gives back the same indices), and a
/// parameterised angle is written `coeff*pk`. Multi-controlled phases on three or more
/// qubits are written `ctrl(n) @ p(λ)`. A conditional block is written as Qiskit
/// writes one: `if (c[i]) {` / `if (!c[i]) {` on one clbit, `if (c == k) {` on the
/// whole register in order, and an `&&` of bit terms otherwise; bodies are braced and
/// indented, and `} else {` appears only for a non-empty else body.
///
/// Classical control flow (M12, `docs/control-flow.md` D6) follows Qiskit's default
/// `qasm3.dumps` layout:
/// - `while (<cond>) { … }` uses the same condition syntax as `if`;
/// - `for int _ in [a:b] { … }` (step 1) or `[a:s:b]` (other steps), with inclusive
///   end `b = stop - signum(step)`;
/// - `break;` and `continue;`;
/// - each `switch` (in op order across the whole circuit, nested bodies included)
///   declares `int switch_dummy;`, `int switch_dummy_1;`, … after `bit[..] c;` and
///   before `qubit[..] q;`, then assigns `<name> = c;` (whole register `0..num_clbits`)
///   or `<name> = c[i];` (single clbit) right before `switch (<name>) { case … { … } default { … } }`.
///
/// Classical variables and expressions (M15, `docs/classical-variables.md` D4):
/// `bool name;` / `uint[n] name;` for every variable, then `name = init;` for every
/// initial value (as Qiskit writes them, after `qubit[..] q;`); a `Store` is
/// `target = expr;` with the target a variable, `c[i]` or the whole register `c`;
/// expressions are written with OpenQASM 3's precedence and the fewest parentheses,
/// literals as decimal integers, casts as `bool(e)` and `uint[n](e)`; a `switch` on an
/// expression assigns it to its `int switch_dummy` as it assigns a register.
///
/// Returns an [`ExportError`] if a `for` range end overflows `i64`, if a `switch`
/// or an expression or store reads or writes a register whose clbits are not consecutive
/// in order or that overlaps another register read (OpenQASM here has no name for it),
/// if a condition requires one clbit to be both 0
/// and 1 (it would read back as an error), or if a variable's name is not a plain
/// identifier or is one the program already uses (`c`, `q`, `p<k>`, a split register
/// `c<k>`, a gate or keyword).
pub fn to_qasm3(circuit: &Circuit) -> Result<String, ExportError> {
    let mut switch_count = 0usize;
    circuit.visit_ops(&mut |op| {
        if matches!(op, Op::Switch { .. }) {
            switch_count += 1;
        }
    });
    let names = Names::new(circuit)?;
    let mut out = String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    // Writing to a String cannot fail.
    for k in 0..circuit.num_params() {
        let _ = writeln!(out, "input float[64] p{k};");
    }
    if circuit.num_clbits() > 0 {
        for (index, &(_, len)) in names.registers.iter().enumerate() {
            let _ = writeln!(out, "bit[{len}] {};", names.name(index));
        }
    }
    for index in 0..switch_count {
        let _ = writeln!(out, "int {};", switch_name(index));
    }
    if circuit.num_qubits() > 0 {
        let _ = writeln!(out, "qubit[{}] q;", circuit.num_qubits());
    }
    // Variables as Qiskit writes them: every declaration, then every initial value.
    for decl in circuit.vars() {
        let name = &decl.name;
        let valid = name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            && !name.starts_with(|ch: char| ch.is_ascii_digit())
            && !name.is_empty();
        if !valid || crate::parser::is_reserved(name) || names.declares(name) {
            return Err(ExportError {
                message: format!("the variable name `{name}` cannot be written as an OpenQASM 3 identifier of this program"),
            });
        }
        match decl.ty {
            ClassicalType::Bool => {
                let _ = writeln!(out, "bool {name};");
            }
            ClassicalType::Uint(n) => {
                let _ = writeln!(out, "uint[{n}] {name};");
            }
            ClassicalType::Float => {
                let _ = writeln!(out, "float[64] {name};");
            }
        }
    }
    for decl in circuit.vars() {
        let init = match decl.ty {
            ClassicalType::Bool => (decl.init != 0).to_string(),
            ClassicalType::Uint(_) => decl.init.to_string(),
            ClassicalType::Float => python_float(f64::from_bits(decl.init)),
        };
        let _ = writeln!(out, "{} = {init};", decl.name);
    }
    let mut next_switch = 0usize;
    let cx = Cx { circuit, names };
    write_ops(&mut out, &cx, circuit.ops(), 0, 0, &mut next_switch)?;
    Ok(out)
}

/// The circuit being written and the names of its clbits.
struct Cx<'a> {
    circuit: &'a Circuit,
    names: Names,
}

/// How `to_qasm3` names the clbits. One register `c` holds them all, unless an
/// expression, a store or a `switch` reads a register other than the whole `c` (as a
/// parsed program with several registers does when it reads one of them whole). Then
/// the clbits are split into consecutive registers `c0`, `c1`, … at both ends of every
/// register read, so each register read is one of them.
struct Names {
    /// `(first clbit, length)` of each declared register, in clbit order.
    registers: Vec<(usize, usize)>,
    split: bool,
}

impl Names {
    fn new(circuit: &Circuit) -> Result<Self, ExportError> {
        let num_clbits = circuit.num_clbits();
        let mut reads: Vec<Vec<usize>> = Vec::new();
        circuit.visit_ops(&mut |op| register_reads(op, &mut reads));
        let mut cuts = vec![0, num_clbits];
        let mut split = false;
        for clbits in &reads {
            if clbits.iter().copied().eq(0..num_clbits) {
                continue;
            }
            let Some(&first) = clbits.first() else {
                return Err(ExportError {
                    message: "a register of no clbits cannot be exported".into(),
                });
            };
            if !clbits.iter().copied().eq(first..first + clbits.len()) {
                return Err(ExportError {
                    message: format!(
                        "the register of clbits {clbits:?} is not consecutive in order, so \
                         OpenQASM here has no name for it"
                    ),
                });
            }
            split = true;
            cuts.extend([first, first + clbits.len()]);
        }
        if !split {
            return Ok(Self {
                registers: vec![(0, num_clbits)],
                split,
            });
        }
        cuts.sort_unstable();
        cuts.dedup();
        let names = Self {
            registers: cuts.windows(2).map(|w| (w[0], w[1] - w[0])).collect(),
            split,
        };
        if let Some(clbits) = reads.iter().find(|c| names.register(c).is_none()) {
            return Err(ExportError {
                message: format!(
                    "the register of clbits {clbits:?} overlaps another register read, so \
                     OpenQASM here cannot declare both"
                ),
            });
        }
        Ok(names)
    }

    /// The name of declared register `index`.
    fn name(&self, index: usize) -> String {
        if self.split {
            format!("c{index}")
        } else {
            "c".into()
        }
    }

    /// True when `name` is one of the split registers' names.
    fn declares(&self, name: &str) -> bool {
        self.split && (0..self.registers.len()).any(|index| self.name(index) == name)
    }

    /// `clbit` as a bit of its register.
    fn bit(&self, clbit: usize) -> String {
        let index = self
            .registers
            .iter()
            .rposition(|&(first, _)| first <= clbit)
            .unwrap_or(0);
        format!("{}[{}]", self.name(index), clbit - self.registers[index].0)
    }

    /// The name of the declared register whose clbits are exactly `clbits` in order.
    fn register(&self, clbits: &[usize]) -> Option<String> {
        let first = *clbits.first()?;
        self.registers
            .iter()
            .position(|&(start, len)| {
                start == first && clbits.iter().copied().eq(start..start + len)
            })
            .map(|index| self.name(index))
    }

    fn register_text(&self, clbits: &[usize]) -> Result<String, ExportError> {
        self.register(clbits).ok_or_else(|| ExportError {
            message: format!("the register of clbits {clbits:?} has no name in the export"),
        })
    }

    /// The value a `switch` on `clbits` assigns: a register or one clbit.
    fn switch_target(&self, clbits: &[usize]) -> Result<String, ExportError> {
        match (self.register(clbits), clbits) {
            (Some(name), _) => Ok(name),
            (None, &[clbit]) => Ok(self.bit(clbit)),
            (None, _) => self.register_text(clbits),
        }
    }
}

/// Collects into `reads` every register `op` reads or writes whole: a `Store` target or
/// value, a `switch` on several clbits, or an expression condition (an M11 register
/// condition is written bit by bit when no register has its clbits).
fn register_reads(op: &Op, reads: &mut Vec<Vec<usize>>) {
    fn expr(e: &Expr, reads: &mut Vec<Vec<usize>>) {
        match e {
            Expr::Register(clbits) => reads.push(clbits.clone()),
            Expr::Unary(_, a) | Expr::Cast(_, a) => expr(a, reads),
            Expr::Binary(_, a, b) | Expr::Index(a, b) => {
                expr(a, reads);
                expr(b, reads);
            }
            Expr::Literal { .. } | Expr::Clbit(_) | Expr::Var(_) => {}
        }
    }
    match op {
        Op::Store { target, value } => {
            match target {
                Target::Register(clbits) => reads.push(clbits.clone()),
                Target::Index(_, k) => expr(k, reads),
                Target::Var(_) | Target::Clbit(_) => {}
            }
            expr(value, reads);
        }
        Op::Switch { value, .. } => match value {
            Value::Register(clbits) if clbits.len() > 1 => reads.push(clbits.clone()),
            Value::Register(_) => {}
            Value::Expr(e) => expr(e, reads),
        },
        Op::IfElse {
            condition: Condition::Expr(e),
            ..
        }
        | Op::While {
            condition: Condition::Expr(e),
            ..
        } => expr(e, reads),
        _ => {}
    }
}

fn switch_name(index: usize) -> String {
    if index == 0 {
        "switch_dummy".into()
    } else {
        format!("switch_dummy_{index}")
    }
}

fn for_range_text(range: LoopRange) -> Result<String, ExportError> {
    if range.step == 0 {
        return Err(ExportError {
            message: "a `for` loop range step cannot be 0".into(),
        });
    }
    let end = range
        .stop
        .checked_sub(range.step.signum())
        .ok_or_else(|| ExportError {
            message: "the `for` loop range end overflows i64".into(),
        })?;
    if range.step == 1 {
        Ok(format!("[{}:{end}]", range.start))
    } else {
        Ok(format!("[{}:{}:{end}]", range.start, range.step))
    }
}

/// Writes `ops` at nesting `depth` (two spaces per level), `fors` `for` loops enclosing
/// them.
fn write_ops(
    out: &mut String,
    cx: &Cx,
    ops: &[Op],
    depth: usize,
    fors: usize,
    next_switch: &mut usize,
) -> Result<(), ExportError> {
    let circuit = cx.circuit;
    let indent = "  ".repeat(depth);
    let list = |qubits: &[usize]| {
        qubits
            .iter()
            .map(|q| format!("q[{q}]"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    for op in ops {
        let line = match *op {
            Op::Gate { gate, target } => format!("{} q[{target}];", gate_text(gate, fors)),
            Op::Cx { control, target } => format!("cx q[{control}], q[{target}];"),
            Op::Cz { a, b } => format!("cz q[{a}], q[{b}];"),
            Op::Swap { a, b } => format!("swap q[{a}], q[{b}];"),
            Op::Mcp { ref qubits, lambda } => match qubits.len() {
                1 => format!("p({}) {};", number(lambda, fors), list(qubits)),
                2 => format!("cp({}) {};", number(lambda, fors), list(qubits)),
                n => format!(
                    "ctrl({}) @ p({}) {};",
                    n - 1,
                    number(lambda, fors),
                    list(qubits)
                ),
            },
            Op::Measure { qubit, clbit } => {
                format!("{} = measure q[{qubit}];", cx.names.bit(clbit))
            }
            Op::Reset { qubit } => format!("reset q[{qubit}];"),
            Op::Delay { qubit, duration: d } => format!("delay[{}] q[{qubit}];", duration(d)),
            Op::Barrier if circuit.num_qubits() > 0 => "barrier q;".into(),
            Op::Barrier => "barrier;".into(),
            Op::IfElse {
                ref condition,
                ref then_ops,
                ref else_ops,
            } => {
                let _ = writeln!(out, "{indent}if ({}) {{", condition_text(condition, cx)?);
                write_ops(out, cx, then_ops, depth + 1, fors, next_switch)?;
                if !else_ops.is_empty() {
                    let _ = writeln!(out, "{indent}}} else {{");
                    write_ops(out, cx, else_ops, depth + 1, fors, next_switch)?;
                }
                "}".into()
            }
            Op::While {
                ref condition,
                ref body,
            } => {
                let _ = writeln!(out, "{indent}while ({}) {{", condition_text(condition, cx)?);
                write_ops(out, cx, body, depth + 1, fors, next_switch)?;
                "}".into()
            }
            Op::For { range, ref body } => {
                let name = if reads_loop_value(body, 0) {
                    loop_name(fors)
                } else {
                    "_".into()
                };
                let _ = writeln!(
                    out,
                    "{indent}for int {name} in {} {{",
                    for_range_text(range)?
                );
                write_ops(out, cx, body, depth + 1, fors + 1, next_switch)?;
                "}".into()
            }
            Op::Store {
                ref target,
                ref value,
            } => {
                let target = match target {
                    Target::Var(v) => circuit.vars()[v.0 as usize].name.clone(),
                    Target::Clbit(c) => cx.names.bit(*c),
                    Target::Register(clbits) => cx.names.register_text(clbits)?,
                    Target::Index(v, k) => format!(
                        "{}[{}]",
                        circuit.vars()[v.0 as usize].name,
                        expr_text(k, cx, 0)?
                    ),
                };
                format!("{target} = {};", expr_text(value, cx, 0)?)
            }
            Op::Switch {
                ref value,
                ref cases,
                ref default,
            } => {
                let target = match value {
                    Value::Register(clbits) => cx.names.switch_target(clbits)?,
                    Value::Expr(e) => expr_text(e, cx, 0)?,
                };
                let name = switch_name(*next_switch);
                *next_switch += 1;
                let _ = writeln!(out, "{indent}{name} = {target};");
                let _ = writeln!(out, "{indent}switch ({name}) {{");
                let case_indent = "  ".repeat(depth + 1);
                // A case without values never runs, and OpenQASM has no form for it.
                for case in cases.iter().filter(|c| !c.values.is_empty()) {
                    let values = case
                        .values
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = writeln!(out, "{case_indent}case {values} {{");
                    write_ops(out, cx, &case.body, depth + 2, fors, next_switch)?;
                    let _ = writeln!(out, "{case_indent}}}");
                }
                let _ = writeln!(out, "{case_indent}default {{");
                write_ops(out, cx, default, depth + 2, fors, next_switch)?;
                let _ = writeln!(out, "{case_indent}}}");
                "}".into()
            }
            Op::Break => "break;".into(),
            Op::Continue => "continue;".into(),
        };
        out.push_str(&indent);
        out.push_str(&line);
        out.push('\n');
    }
    Ok(())
}

/// Binding strength of an operator, loosest first (the parser's `LEVELS`).
fn precedence(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::LogicOr => 1,
        BinaryOp::LogicAnd => 2,
        BinaryOp::BitOr => 3,
        BinaryOp::BitXor => 4,
        BinaryOp::BitAnd => 5,
        BinaryOp::Eq | BinaryOp::Ne => 6,
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => 7,
        BinaryOp::Shl | BinaryOp::Shr => 8,
        BinaryOp::Add | BinaryOp::Sub => 9,
        BinaryOp::Mul | BinaryOp::Div => 10,
    }
}

fn operator(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::LogicOr => "||",
        BinaryOp::LogicAnd => "&&",
        BinaryOp::BitOr => "|",
        BinaryOp::BitXor => "^",
        BinaryOp::BitAnd => "&",
        BinaryOp::Eq => "==",
        BinaryOp::Ne => "!=",
        BinaryOp::Lt => "<",
        BinaryOp::Le => "<=",
        BinaryOp::Gt => ">",
        BinaryOp::Ge => ">=",
        BinaryOp::Shl => "<<",
        BinaryOp::Shr => ">>",
        BinaryOp::Add => "+",
        BinaryOp::Sub => "-",
        BinaryOp::Mul => "*",
        BinaryOp::Div => "/",
    }
}

/// Strength of a unary operator, above every binary one.
const UNARY: u8 = 11;

/// `expr` in OpenQASM 3, parenthesised only where a parent binding at least `min`
/// requires it (every binary level is left-associative, so a right operand of the
/// same level is parenthesised).
fn expr_text(expr: &Expr, cx: &Cx, min: u8) -> Result<String, ExportError> {
    let circuit = cx.circuit;
    Ok(match expr {
        Expr::Literal {
            ty: ClassicalType::Bool,
            value,
        } => (*value != 0).to_string(),
        Expr::Literal {
            ty: ClassicalType::Uint(width),
            value,
        } => {
            // The parser reads a bare integer as the narrowest `uint`; a wider literal
            // keeps its type through a cast.
            let narrowest = (64 - value.leading_zeros()).max(1);
            if u32::from(*width) == narrowest {
                value.to_string()
            } else {
                format!("uint[{width}]({value})")
            }
        }
        Expr::Clbit(c) => cx.names.bit(*c),
        Expr::Register(clbits) => cx.names.register_text(clbits)?,
        Expr::Var(v) => circuit.vars()[v.0 as usize].name.clone(),
        Expr::Unary(op, operand) => {
            let sign = match op {
                UnaryOp::BitNot => "~",
                UnaryOp::LogicNot => "!",
                UnaryOp::Negate => "-",
            };
            format!("{sign}{}", expr_text(operand, cx, UNARY)?)
        }
        Expr::Binary(op, lhs, rhs) => {
            let level = precedence(*op);
            let text = format!(
                "{} {} {}",
                expr_text(lhs, cx, level)?,
                operator(*op),
                expr_text(rhs, cx, level + 1)?
            );
            if level < min {
                format!("({text})")
            } else {
                text
            }
        }
        Expr::Cast(ClassicalType::Bool, operand) => {
            format!("bool({})", expr_text(operand, cx, 0)?)
        }
        Expr::Cast(ClassicalType::Uint(n), operand) => {
            format!("uint[{n}]({})", expr_text(operand, cx, 0)?)
        }
        Expr::Literal {
            ty: ClassicalType::Float,
            value,
        } => python_float(f64::from_bits(*value)),
        Expr::Cast(ClassicalType::Float, operand) => {
            format!("float[64]({})", expr_text(operand, cx, 0)?)
        }
        Expr::Index(target, k) => {
            let target = match &**target {
                Expr::Var(v) => circuit.vars()[v.0 as usize].name.clone(),
                Expr::Register(clbits) => cx.names.register_text(clbits)?,
                _ => {
                    return Err(ExportError {
                        message: "an index into a value other than a variable or a register \
                                  cannot be exported"
                            .into(),
                    })
                }
            };
            format!("{target}[{}]", expr_text(k, cx, 0)?)
        }
    })
}

/// True when a gate angle in `body` reads the value of the loop `up` levels out from it
/// (0 the loop whose body it is).
fn reads_loop_value(body: &[Op], up: u8) -> bool {
    body.iter().any(|op| match op {
        Op::For { body, .. } => up < u8::MAX && reads_loop_value(body, up + 1),
        _ if op.is_block() => op.bodies().into_iter().any(|b| reads_loop_value(b, up)),
        _ => matches!(op.angle(), Some(Angle::Loop { up: u, .. }) if u == up),
    })
}

/// `x` as Python's `repr` writes it, which is how Qiskit's `qasm3.dumps` writes a float
/// literal: the shortest digits that read back as `x`, positional from 1e-4 up to 1e16
/// (with `.0` on a whole number), else in exponent form with a sign and at least two
/// exponent digits (`1e-05`, `2.5e+20`); `inf` / `-inf` for an infinity. The IR refuses a
/// NaN literal or initial value, so none reaches here.
fn python_float(x: f64) -> String {
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.into();
    }
    // `{:e}` writes the shortest round-tripping digits as `d.ddde<exp>`.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("`{:e}` writes an exponent");
    let exp: i32 = exp.parse().expect("`{:e}` writes an integer exponent");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let body = if (-4..16).contains(&exp) {
        if exp >= 0 {
            let whole = exp as usize + 1;
            if digits.len() <= whole {
                format!("{digits}{}.0", "0".repeat(whole - digits.len()))
            } else {
                format!("{}.{}", &digits[..whole], &digits[whole..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exp - 1) as usize))
        }
    } else {
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{mantissa}e{exp_sign}{:02}", exp.abs())
    };
    format!("{sign}{body}")
}

/// The `(clbit, required value)` pairs of an expression made only of the M11 condition
/// forms (`c[i]`, `!c[i]`, `c == k`, joined by `&&`), which `parse` reads back as a
/// register condition; `None` for any other expression.
fn register_terms(expr: &Expr, num_clbits: usize) -> Option<Vec<(usize, bool)>> {
    match expr {
        Expr::Clbit(c) => Some(vec![(*c, true)]),
        Expr::Unary(UnaryOp::LogicNot, inner) => match **inner {
            Expr::Clbit(c) => Some(vec![(c, false)]),
            _ => None,
        },
        Expr::Binary(BinaryOp::Eq, lhs, rhs) => match (&**lhs, &**rhs) {
            (Expr::Register(clbits), Expr::Literal { value, .. })
                if clbits.iter().copied().eq(0..num_clbits) =>
            {
                Some(
                    clbits
                        .iter()
                        .enumerate()
                        .map(|(k, &c)| (c, value >> k & 1 == 1))
                        .collect(),
                )
            }
            _ => None,
        },
        Expr::Binary(BinaryOp::LogicAnd, lhs, rhs) => {
            let mut terms = register_terms(lhs, num_clbits)?;
            terms.extend(register_terms(rhs, num_clbits)?);
            Some(terms)
        }
        _ => None,
    }
}

/// A condition on register `c` of the circuit's clbits, in the form `parse` reads back
/// as the same [`Condition`] (an expression condition as the same expression, or, when
/// it is made of M11 forms only, as the equivalent register condition).
fn condition_text(condition: &Condition, cx: &Cx) -> Result<String, ExportError> {
    let num_clbits = cx.circuit.num_clbits();
    let (clbits, value) = match condition {
        Condition::Register { clbits, value } => (clbits, value),
        Condition::Expr(expr) => {
            if let Some(terms) = register_terms(expr, num_clbits) {
                let mut seen: Vec<(usize, bool)> = Vec::new();
                for (clbit, bit) in terms {
                    match seen.iter().find(|(c, _)| *c == clbit) {
                        Some(&(_, other)) if other != bit => {
                            return Err(ExportError {
                                message: format!(
                                    "the condition requires clbit {clbit} to be both 0 and 1, which OpenQASM here reads as an error"
                                ),
                            })
                        }
                        _ => seen.push((clbit, bit)),
                    }
                }
            }
            return expr_text(expr, cx, 0);
        }
    };
    let bit = |k: usize| value >> k & 1 == 1;
    let term = |k: usize, clbit: usize| {
        if bit(k) {
            cx.names.bit(clbit)
        } else {
            format!("!{}", cx.names.bit(clbit))
        }
    };
    Ok(match clbits[..] {
        [clbit] => term(0, clbit),
        ref clbits if clbits.len() > 1 && cx.names.register(clbits).is_some() => {
            let name = cx.names.register(clbits).expect("checked by the guard");
            format!("{name} == {value}")
        }
        ref clbits => clbits
            .iter()
            .enumerate()
            .map(|(k, &clbit)| term(k, clbit))
            .collect::<Vec<_>>()
            .join(" && "),
    })
}
