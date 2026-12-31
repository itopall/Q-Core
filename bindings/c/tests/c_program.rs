//! Compiles C and C++ programs against the committed header, links them with the shared
//! library, and compares their output with the Rust API bit for bit.
//!
//! Needs a C and a C++ compiler (`CC` and `CXX`, else `cc` and `c++`); without them the
//! tests fail.

use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use qcore_c::*;
use qcore_director::register::{self, Rotation};
use qcore_director::{
    stream_seed, Director, Disposition, Event, EventKind, Factor, Link, LootItem, LootTable,
    ReplayError, WorldSpec,
};
use qcore_ir::{Circuit, Gate};
use qcore_rt::Session;
use qcore_sim::SimOptions;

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

/// Compiles `source`, a path relative to this crate, and links it with the library.
fn compile(variable: &str, default: &str, source: &str, flags: &[&str], name: &str) -> PathBuf {
    let lib = library_dir();
    let program = Path::new(TMP).join(name);
    run_ok(
        Command::new(std::env::var_os(variable).unwrap_or_else(|| default.into()))
            .args(["-Wall", "-Wextra", "-Werror", "-pedantic"])
            .args(flags)
            .arg("-I")
            .arg(Path::new(ROOT).join("include"))
            .arg(Path::new(ROOT).join(source))
            .arg("-L")
            .arg(lib)
            .arg("-lqcore_c")
            .arg(format!("-Wl,-rpath,{}", lib.display()))
            // Without this, `LD_LIBRARY_PATH`, which `cargo test` points at `target/debug`,
            // wins over the rpath and can load a stale library.
            .arg("-Wl,--disable-new-dtags")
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

fn parity_program() -> &'static Path {
    static PROGRAM: OnceLock<PathBuf> = OnceLock::new();
    PROGRAM.get_or_init(|| compile("CC", "cc", "tests/parity.c", &["-std=c11"], "parity"))
}

fn hex(out: &mut String, name: &str, value: f64) {
    writeln!(out, "{name} {:016x}", value.to_bits()).unwrap();
}

/// The script of `parity.c` on the Rust API.
fn expected() -> String {
    let mut out = format!("version {} 1\n", env!("CARGO_PKG_VERSION"));
    session_script(&mut out);
    game_script(&mut out, false);
    game_script(&mut out, true);
    let log = director_script(&mut out);
    let (mut continued, _) = Director::from_log(&log).unwrap();
    let next = continued.decide(KEYS[0]).unwrap().index();
    writeln!(out, "continued 1\nnext {next}").unwrap();
    writeln!(out, "log 1").unwrap();
    out + &log
}

fn session_script(out: &mut String) {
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
                hex(out, "p", session.probability(a).unwrap());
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
            hex(out, "prob", p);
        }
        for a in session.amplitudes().unwrap() {
            hex(out, "amp", a.re);
            hex(out, "amp", a.im);
        }
        for q in 0..n {
            let bit = u8::from(session.measure(q).unwrap());
            writeln!(out, "bit {bit}").unwrap();
        }
    }
}

fn game_reads(out: &mut String, session: &mut Session) {
    for p in register::odds(session, &[2, 0]).unwrap() {
        hex(out, "odds", p);
    }
    let correlation = register::correlation(session, 0, 3).unwrap();
    hex(out, "correlation", correlation);
    for a in 0..2 {
        hex(
            out,
            "entanglement",
            register::entanglement(session, a, 3 - a).unwrap(),
        );
    }
    for k in 1..=3 {
        let (x, y) = register::wave(session, &[0, 3, 1][..k]).unwrap();
        hex(out, "x", x);
        hex(out, "y", y);
    }
}

/// `run_game` of `parity.c`.
fn game_script(out: &mut String, mixed: bool) {
    for seed in 0..16 {
        let mut session = if mixed {
            Session::with_density_matrix(4, seed, SimOptions::default(), None).unwrap()
        } else {
            Session::new(4, seed).unwrap()
        };
        register::prepare(&mut session, &[2, 0], &[5.0, 3.0, 2.0]).unwrap();
        register::link(&mut session, 0, 3, 0.85).unwrap();
        register::link(&mut session, 0, 1, 1.0).unwrap();
        type Push = fn(&mut Circuit);
        let steps: [Push; 8] = [
            |c| _ = c.rx(0.3, 0).unwrap(),
            |c| _ = c.ry(0.6, 1).unwrap(),
            |c| _ = c.rz(0.3 * 3.0, 2).unwrap(),
            |c| _ = c.p(1.2, 3).unwrap(),
            |c| _ = c.y(1).unwrap(),
            |c| _ = c.gate(Gate::Sdg, 1).unwrap(),
            |c| _ = c.gate(Gate::Tdg, 1).unwrap(),
            |c| _ = c.swap(1, 2).unwrap(),
        ];
        for push in steps {
            let mut circuit = Circuit::new(4, 0);
            push(&mut circuit);
            session.apply(&circuit).unwrap();
        }
        register::rotate_if(&mut session, Rotation::Y, &[0], 2, 0.7).unwrap();
        register::rotate_if(&mut session, Rotation::X, &[1, 3], 2, 1.9).unwrap();
        if mixed {
            session.depolarize(3, 0.25).unwrap();
        } else {
            let rest = register::entanglement_with_rest(&mut session, 2).unwrap();
            hex(out, "rest", rest);
        }
        game_reads(out, &mut session);
        let mut fork = session.fork(seed + 100);
        for q in 0..4 {
            writeln!(out, "fork {}", u8::from(fork.measure(q).unwrap())).unwrap();
        }
        let bytes = session.save().unwrap();
        write!(out, "save").unwrap();
        for byte in &bytes {
            write!(out, " {byte:02x}").unwrap();
        }
        writeln!(out).unwrap();
        game_reads(out, &mut session);
        for q in 0..4 {
            writeln!(out, "restored {}", u8::from(session.measure(q).unwrap())).unwrap();
        }
    }
}

const KEYS: [&str; 4] = ["goblin", "orc", "şaman", "imp"];

/// Returns the log.
fn director_script(out: &mut String) -> String {
    let kinds = [
        EventKind::NoiseHeard,
        EventKind::PlayerNear,
        EventKind::Damaged,
        EventKind::AllyDown,
        EventKind::PlayerGone,
    ];
    let mut d = Director::new(0xF234_5678_9ABC_DEF0);
    writeln!(out, "seed {:016x}", d.run_seed()).unwrap();
    for key in ["map:f1", "", "a b", "şaman"] {
        writeln!(out, "stream {:016x}", stream_seed(d.run_seed(), key)).unwrap();
    }
    for i in 0..120usize {
        let key = KEYS[i % 4];
        if i % 7 == 3 {
            let weights = [0, 1, 2, 3].map(|j| ((i + 3 * j) % 5) as f64 / 7.0);
            d.set_disposition(key, Disposition::new(weights).unwrap())
                .unwrap();
        }
        if i % 9 == 4 {
            d.set_decoherence(key, (i % 5) as f64 / 4.0).unwrap();
        }
        hex(out, "decoherence", d.decoherence(key));
        let event = Event::new(kinds[i % 5], (i % 13) as f64 / 3.0).unwrap();
        d.push_event(key, event).unwrap();
        if i % 3 == 0 {
            for p in d.intent_distribution(key).unwrap() {
                hex(out, "intent", p);
            }
        }
        if i % 2 == 1 {
            writeln!(out, "decide {}", d.decide(key).unwrap().index()).unwrap();
        }
        if i % 5 == 2 {
            let members: Vec<&str> = (0..1 + i / 5 % 4).map(|j| KEYS[(i + 3 * j) % 4]).collect();
            let strength = (i % 3) as f64 / 2.0;
            for intent in d.decide_pack("pack", &members, strength).unwrap() {
                writeln!(out, "member {}", intent.index()).unwrap();
            }
        }
        if i % 24 == 3 || i % 24 == 15 {
            let world = d.generate_world(key, &world_spec(i % 24 == 3)).unwrap();
            write!(out, "world").unwrap();
            for &value in world.values() {
                write!(out, " {}", u8::from(value)).unwrap();
            }
            writeln!(out).unwrap();
        }
        if i % 4 == 2 {
            let items = (0..2usize << (i / 4 % 4)).map(|j| LootItem {
                name: format!("item{j}"),
                weight: 1.0 / (j + 1) as f64,
            });
            let table = LootTable::new(items.collect()).unwrap();
            let luck = ((i % 5) as f64 - 2.0) / 2.0;
            writeln!(out, "loot {}", d.roll_loot(key, &table, luck).unwrap()).unwrap();
        }
    }
    d.log()
}

fn world_spec(linked: bool) -> WorldSpec {
    let factors = (0..if linked { 4 } else { 16 }).map(|i| Factor {
        name: match i {
            0 => "storm".into(),
            1 => "fog".into(),
            2 => "ışık".into(),
            3 => "traps".into(),
            _ => format!("f{i}"),
        },
        prior: (i + 1) as f64 / 17.0,
    });
    let links = [(0, 1, 0.5), (2, 1, -0.75), (1, 3, 1.0)].map(|(from, to, strength)| Link {
        from,
        to,
        strength,
    });
    let links = if linked { links.to_vec() } else { vec![] };
    WorldSpec::new(factors.collect(), links).unwrap()
}

#[test]
fn the_c_program_gives_the_bits_of_the_rust_api() {
    let expected = expected();
    assert_same(
        &run_ok(Command::new(parity_program()).arg("plain")),
        &expected,
    );
    // Refused calls in between change nothing.
    assert_same(
        &run_ok(Command::new(parity_program()).arg("refused")),
        &expected,
    );
}

#[test]
fn rust_replays_the_log_the_c_program_wrote() {
    let output = run_ok(Command::new(parity_program()).arg("plain"));
    let (_, log) = output.split_once("\nlog 1\n").expect("the log comes last");
    let report = Director::replay(log).unwrap();
    assert_eq!(report.lines, log.lines().count());
    // 60 single decisions, 24 packs, 10 worlds and 30 loot rolls.
    assert_eq!(report.decisions, 124);
}

/// What `parity replay` prints for `log`: status, lines, decisions, error line; message.
fn c_replay(name: &str, log: &[u8]) -> (Vec<u64>, String) {
    let path = Path::new(TMP).join(format!("replay-{name}.log"));
    std::fs::write(&path, log).unwrap();
    let output = run_ok(Command::new(parity_program()).arg("replay").arg(path));
    let (numbers, message) = output.split_once('\n').unwrap();
    let numbers = numbers.split(' ').map(|n| n.parse().unwrap()).collect();
    (numbers, message.trim_end().to_owned())
}

/// `parity replay` starts every output at this value.
const UNTOUCHED: u64 = 777;

#[test]
fn c_replays_a_log_rust_wrote() {
    let log = director_script(&mut String::new());
    let lines = log.lines().count() as u64;
    let expected = (vec![0, lines, 124, 0], String::new());
    assert_eq!(c_replay("valid", log.as_bytes()), expected);
}

#[test]
fn c_replays_a_log_past_a_nul() {
    let mut d = Director::new(5);
    d.decide("a\0b").unwrap();
    d.decide("c").unwrap();
    let expected = (vec![0, 5, 2, 0], String::new());
    assert_eq!(c_replay("nul", d.log().as_bytes()), expected);
}

#[test]
fn c_refuses_the_logs_rust_refuses() {
    let mut d = Director::new(5);
    d.push_event("k", Event::new(EventKind::Damaged, 1.0).unwrap())
        .unwrap();
    let intent = d.decide("k").unwrap();
    let other = if intent.as_str() == "Flee" {
        "Chase"
    } else {
        "Flee"
    };
    let log = d.log();
    let version = format!("version {}", env!("CARGO_PKG_VERSION"));
    let decide = format!("decide k 0 {intent}");
    let change = |from: &str, to: &str| {
        assert_eq!(log.matches(from).count(), 1);
        log.replace(from, to)
    };
    for (name, text, status, line) in [
        (
            "result",
            change(&decide, &format!("decide k 0 {other}")),
            QCORE_REPLAY_MISMATCH,
            5,
        ),
        (
            "counter",
            change("decide k 0", "decide k 1"),
            QCORE_REPLAY_MISMATCH,
            5,
        ),
        (
            "rejected",
            change("Damaged 1", "Damaged 9"),
            QCORE_REPLAY_MISMATCH,
            4,
        ),
        (
            "malformed",
            change("Damaged 1", "Damaged"),
            QCORE_REPLAY_FORMAT,
            4,
        ),
        (
            "version",
            change(&version, "version 0.0.1"),
            QCORE_REPLAY_VERSION,
            0,
        ),
        (
            "format",
            change("director-log 1", "director-log 2"),
            QCORE_REPLAY_FORMAT,
            0,
        ),
        (
            "header",
            format!("qcore-director-log 1\n{version}\n"),
            QCORE_REPLAY_FORMAT,
            0,
        ),
        ("empty", String::new(), QCORE_REPLAY_FORMAT, 0),
    ] {
        let error = Director::replay(&text).unwrap_err();
        let rust_line = match error {
            ReplayError::Malformed { line, .. }
            | ReplayError::CounterMismatch { line, .. }
            | ReplayError::Mismatch { line, .. }
            | ReplayError::Director { line, .. } => line,
            _ => 0,
        };
        assert_eq!(rust_line, line, "{name}");
        let numbers = vec![status as u64, UNTOUCHED, UNTOUCHED, line as u64];
        let expected = (numbers, error.to_string());
        assert_eq!(c_replay(name, text.as_bytes()), expected, "{name}");
    }

    let (numbers, message) = c_replay("utf8", &[log.as_bytes(), b"\xff"].concat());
    let status = QCORE_INVALID_UTF8 as u64;
    assert_eq!(numbers, [status, UNTOUCHED, UNTOUCHED, 0]);
    assert!(message.starts_with("text is not valid UTF-8"), "{message}");
}

#[test]
fn the_header_compiles_as_cpp() {
    let program = compile(
        "CXX",
        "c++",
        "tests/header.cpp",
        &["-std=c++11"],
        "header-cpp",
    );
    run_ok(&mut Command::new(program));
}

/// Source, relative to this crate, and program name.
const EXAMPLES: [(&str, &str); 3] = [
    ("../../examples/c-director/director.c", "example-director"),
    ("examples/session.c", "example-session"),
    ("examples/two_ways.c", "example-two-ways"),
];

/// The documentation shows each program with the output in its `.expected.txt` file
/// (`tools/sync_guide.py`).
#[test]
fn the_examples_print_what_the_documentation_shows() {
    for (source, name) in EXAMPLES {
        let expected = Path::new(ROOT).join(source).with_extension("expected.txt");
        let expected = std::fs::read_to_string(&expected)
            .unwrap_or_else(|e| panic!("{}: {e}", expected.display()));
        let program = compile("CC", "cc", source, &["-std=c11"], name);
        for _ in 0..2 {
            assert_eq!(run_ok(&mut Command::new(&program)), expected, "{source}");
        }
    }
}

/// Fails when an example leaves out a `free`.
#[cfg(target_os = "linux")]
#[test]
fn the_examples_are_clean_under_address_sanitizer() {
    for (source, name) in EXAMPLES {
        let example = format!("-DEXAMPLE=\"{}\"", Path::new(ROOT).join(source).display());
        let flags = ["-std=c11", "-g", "-pthread", "-fsanitize=address", &example];
        let name = format!("{name}-asan");
        let program = compile("CC", "cc", "tests/example_leaks.c", &flags, &name);
        run_ok(&mut Command::new(&program));
    }
}

/// Finds leaks and errors in the caller's memory; the Rust library is not instrumented.
#[cfg(target_os = "linux")]
#[test]
fn the_c_program_is_clean_under_address_sanitizer() {
    let flags = ["-std=c11", "-g", "-fsanitize=address"];
    let program = compile("CC", "cc", "tests/parity.c", &flags, "parity-asan");
    run_ok(Command::new(&program).arg("refused"));

    for mode in ["leak-session", "leak-director"] {
        let leak = run(Command::new(&program).arg(mode));
        let report = String::from_utf8_lossy(&leak.stderr);
        assert!(
            !leak.status.success(),
            "{mode}: a missing free must be reported"
        );
        assert!(report.contains("LeakSanitizer"), "{report}");
    }
}
