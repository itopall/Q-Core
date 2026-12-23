//! Compiles C and C++ programs against the committed header, links them with the shared
//! library, and compares their output with the Rust API bit for bit.
//!
//! Needs a C and a C++ compiler (`CC` and `CXX`, else `cc` and `c++`); without them the
//! tests fail.

use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use qcore_ir::Circuit;
use qcore_rt::Session;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const TMP: &str = env!("CARGO_TARGET_TMPDIR");

fn run(command: &mut Command) -> Output {
    command
        .output()
        .unwrap_or_else(|e| panic!("cannot run {command:?}: {e}"))
}

fn run_ok(command: &mut Command) -> String {
    let output = run(command);
    assert!(
        output.status.success(),
        "{command:?}: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("the programs print ASCII")
}

/// Builds the shared library and returns its directory. `cargo test` alone does not put
/// it at a fixed path.
fn library_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let target = Path::new(TMP).join("shared-library");
        run_ok(
            Command::new(env!("CARGO"))
                .args(["build", "--lib", "--manifest-path"])
                .arg(Path::new(ROOT).join("Cargo.toml"))
                .arg("--target-dir")
                .arg(&target),
        );
        target.join("debug")
    })
}

fn compile(variable: &str, default: &str, source: &str, flags: &[&str], name: &str) -> PathBuf {
    let lib = library_dir();
    let program = Path::new(TMP).join(name);
    run_ok(
        Command::new(std::env::var_os(variable).unwrap_or_else(|| default.into()))
            .args(["-Wall", "-Wextra", "-Werror", "-pedantic"])
            .args(flags)
            .arg("-I")
            .arg(Path::new(ROOT).join("include"))
            .arg(Path::new(ROOT).join("tests").join(source))
            .arg("-L")
            .arg(lib)
            .arg("-lqcore_c")
            .arg(format!("-Wl,-rpath,{}", lib.display()))
            .arg("-o")
            .arg(&program),
    );
    program
}

fn assert_same(actual: &str, expected: &str) {
    for (i, (a, e)) in actual.lines().zip(expected.lines()).enumerate() {
        assert_eq!(a, e, "line {}", i + 1);
    }
    assert_eq!(actual.lines().count(), expected.lines().count());
}

/// The script of `parity.c` on the Rust API.
fn expected() -> String {
    let mut out = format!("version {} 1\n", env!("CARGO_PKG_VERSION"));
    let hex = |out: &mut String, name: &str, value: f64| {
        writeln!(out, "{name} {:016x}", value.to_bits()).unwrap();
    };
    for n in [1usize, 3, 17] {
        let mut session = Session::new(n, 0xF234_5678_9ABC_DEF0 + n as u64).unwrap();
        writeln!(out, "qubits {n}").unwrap();
        for i in 0..90usize {
            let a = (5 * i + 1) % n;
            let mut c = Circuit::new(n, 0);
            let gate = if i % 3 == 0 { 0 } else { i % 7 };
            if gate < 5 || n > 1 {
                let b = if n > 1 { (a + 1 + i % (n - 1)) % n } else { 0 };
                match gate {
                    0 => c.h(a),
                    1 => c.x(a),
                    2 => c.z(a),
                    3 => c.s(a),
                    4 => c.t(a),
                    5 => c.cx(a, b),
                    _ => c.cz(a, b),
                }
                .unwrap();
                session.apply(&c).unwrap();
            }
            if i % 11 == 10 {
                hex(&mut out, "p", session.probability(a).unwrap());
            }
            if i % 29 == 28 {
                let bit = u8::from(session.measure(a).unwrap());
                writeln!(out, "bit {bit}").unwrap();
            }
            if i % 41 == 40 {
                session.reset(a).unwrap();
            }
        }
        for p in session.probabilities().unwrap() {
            hex(&mut out, "prob", p);
        }
        for a in session.amplitudes().unwrap() {
            hex(&mut out, "amp", a.re);
            hex(&mut out, "amp", a.im);
        }
        for q in 0..n {
            let bit = u8::from(session.measure(q).unwrap());
            writeln!(out, "bit {bit}").unwrap();
        }
    }
    out
}

#[test]
fn the_c_program_gives_the_bits_of_the_rust_api() {
    let program = compile("CC", "cc", "parity.c", &["-std=c11"], "parity");
    let expected = expected();
    assert_same(&run_ok(Command::new(&program).arg("plain")), &expected);
    // Refused calls in between change nothing.
    assert_same(&run_ok(Command::new(&program).arg("refused")), &expected);
}

#[test]
fn the_header_compiles_as_cpp() {
    let program = compile("CXX", "c++", "header.cpp", &["-std=c++11"], "header-cpp");
    run_ok(&mut Command::new(program));
}

/// Finds leaks and errors in the caller's memory; the Rust library is not instrumented.
#[cfg(target_os = "linux")]
#[test]
fn the_c_program_is_clean_under_address_sanitizer() {
    let flags = ["-std=c11", "-g", "-fsanitize=address"];
    let program = compile("CC", "cc", "parity.c", &flags, "parity-asan");
    run_ok(Command::new(&program).arg("refused"));

    let leak = run(Command::new(&program).arg("leak"));
    let report = String::from_utf8_lossy(&leak.stderr);
    assert!(!leak.status.success(), "a missing free must be reported");
    assert!(report.contains("LeakSanitizer"), "{report}");
}
