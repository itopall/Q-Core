//! Builds the JavaScript package as a page would use it, runs it in Node and compares it
//! with the Rust API.
//!
//! Needs the `wasm32-unknown-unknown` target, the `wasm-bindgen` tool in the version of
//! `Cargo.toml` (`WASM_BINDGEN`, else `wasm-bindgen`) and Node 20 or newer (`NODE`, else
//! `node`); without them the tests fail.

use std::ffi::OsString;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use qcore_director::register::{self, Rotation};
use qcore_director::{
    stream_seed, Director, Disposition, Event, EventKind, Factor, Link, LootItem, LootTable,
    WorldSpec,
};
use qcore_ir::{Circuit, Gate};
use qcore_rt::Session;
use qcore_sim::SimOptions;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const TMP: &str = env!("CARGO_TARGET_TMPDIR");

fn tool(variable: &str, default: &str) -> OsString {
    std::env::var_os(variable).unwrap_or_else(|| default.into())
}

fn run_ok(command: &mut Command) -> String {
    let output = command
        .output()
        .unwrap_or_else(|e| panic!("cannot run {command:?}: {e}"));
    assert!(
        output.status.success(),
        "{command:?}: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("the scripts print UTF-8")
}

/// The package directory, built once.
fn package() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let target = Path::new(TMP).join("module");
        run_ok(
            Command::new(env!("CARGO"))
                .args(["build", "--release", "--lib", "--locked"])
                .args(["--target", "wasm32-unknown-unknown", "--manifest-path"])
                .arg(Path::new(ROOT).join("Cargo.toml"))
                .arg("--target-dir")
                .arg(&target),
        );
        let package = Path::new(TMP).join("pkg");
        run_ok(
            Command::new(tool("WASM_BINDGEN", "wasm-bindgen"))
                .args(["--target", "web", "--out-dir"])
                .arg(&package)
                .arg(target.join("wasm32-unknown-unknown/release/qcore_wasm.wasm")),
        );
        // Tells Node that the generated `.js` file is a module; a page needs no such file.
        std::fs::write(package.join("package.json"), r#"{"type":"module"}"#).unwrap();
        package
    })
}

fn node(script: &str) -> Command {
    let mut command = Command::new(tool("NODE", "node"));
    command
        .arg(Path::new(ROOT).join("tests").join(script))
        .arg(package());
    command
}

fn float(out: &mut String, name: &str, value: f64) {
    writeln!(out, "f {name} {:016x}", value.to_bits()).unwrap();
}

fn floats(out: &mut String, name: &str, values: impl IntoIterator<Item = f64>) {
    for (i, value) in values.into_iter().enumerate() {
        float(out, &format!("{name}{i}"), value);
    }
}

/// The session part of `parity.mjs`.
fn sessions(out: &mut String) {
    for n in [1usize, 3, 17] {
        let mut session = Session::new(n, 0xf234_5678_9abc_def1).unwrap();
        writeln!(out, "qubits {n}").unwrap();
        for i in 0..90usize {
            let a = (5 * i + 1) % n;
            let mut c = Circuit::new(n, 0);
            let b = if n > 1 { (a + 1 + i % (n - 1)) % n } else { 0 };
            match if i % 3 == 0 { 0 } else { i % 7 } {
                0 => c.h(a).unwrap(),
                1 => c.x(a).unwrap(),
                2 => c.z(a).unwrap(),
                3 => c.s(a).unwrap(),
                4 => c.t(a).unwrap(),
                5 if n > 1 => c.cx(a, b).unwrap(),
                6 if n > 1 => c.cz(a, b).unwrap(),
                _ => &mut c,
            };
            if !c.ops().is_empty() {
                session.apply(&c).unwrap();
            }
            if i % 11 == 10 {
                float(out, "p", session.probability(a).unwrap());
            }
            if i % 29 == 28 {
                writeln!(out, "measured {}", u8::from(session.measure(a).unwrap())).unwrap();
            }
            if i % 31 == 30 {
                session.reset(a).unwrap();
            }
        }
        if n < 10 {
            floats(out, "probability", session.probabilities().unwrap());
            let amplitudes = session.amplitudes().unwrap();
            floats(
                out,
                "amplitude",
                amplitudes.iter().flat_map(|a| [a.re, a.im]),
            );
        }
        for q in 0..n {
            writeln!(out, "measured {}", u8::from(session.measure(q).unwrap())).unwrap();
        }
    }
    for seed in 0..64 {
        let mut session = Session::new(2, seed).unwrap();
        let mut c = Circuit::new(2, 0);
        c.h(0).unwrap().cx(0, 1).unwrap();
        session.apply(&c).unwrap();
        let bits = [0, 1].map(|q| u8::from(session.measure(q).unwrap()));
        writeln!(out, "bell {}{}", bits[0], bits[1]).unwrap();
    }
}

fn reads(out: &mut String, session: &mut Session) {
    floats(out, "odds", register::odds(session, &[2, 0]).unwrap());
    let correlation = register::correlation(session, 0, 3).unwrap();
    float(out, "correlation", correlation);
    for a in 0..2 {
        float(
            out,
            "entanglement",
            register::entanglement(session, a, 3 - a).unwrap(),
        );
    }
    for k in 1..=3 {
        let (x, y) = register::wave(session, &[0, 3, 1][..k]).unwrap();
        float(out, "x", x);
        float(out, "y", y);
    }
}

/// `games` of `parity.mjs`.
fn games(out: &mut String) {
    for mixed in [false, true] {
        for seed in 0..16 {
            let mut session = if mixed {
                Session::with_density_matrix(4, seed, SimOptions::default(), None).unwrap()
            } else {
                Session::new(4, seed).unwrap()
            };
            register::prepare(&mut session, &[2, 0], &[5.0, 3.0, 2.0]).unwrap();
            register::link(&mut session, 0, 3, 0.85).unwrap();
            register::link(&mut session, 0, 1, 1.0).unwrap();
            let mut c = Circuit::new(4, 0);
            c.rx(0.3, 0).unwrap().ry(0.6, 1).unwrap();
            c.rz(0.3 * 3.0, 2).unwrap().p(1.2, 3).unwrap();
            c.y(1).unwrap();
            c.gate(Gate::Sdg, 1).unwrap().gate(Gate::Tdg, 1).unwrap();
            c.swap(1, 2).unwrap();
            session.apply(&c).unwrap();
            register::rotate_if(&mut session, Rotation::Y, &[0], 2, 0.7).unwrap();
            register::rotate_if(&mut session, Rotation::X, &[1, 3], 2, 1.9).unwrap();
            if mixed {
                session.depolarize(3, 0.25).unwrap();
            } else {
                let amplitudes = session.amplitudes().unwrap();
                floats(
                    out,
                    "amplitude",
                    amplitudes.iter().flat_map(|a| [a.re, a.im]),
                );
                let rest = register::entanglement_with_rest(&mut session, 2).unwrap();
                float(out, "rest", rest);
            }
            reads(out, &mut session);
            let mut fork = session.fork(seed + 100);
            writeln!(out, "save {}", session.save().unwrap().len()).unwrap();
            reads(out, &mut session);
            for q in 0..4 {
                let fork = u8::from(fork.measure(q).unwrap());
                let own = u8::from(session.measure(q).unwrap());
                writeln!(out, "measured {fork} {own} {own}").unwrap();
            }
        }
    }
}

/// `saves` of `parity.mjs`: goes on from `save` and draws.
fn after_save(out: &mut String, save: &[u8]) {
    let mut session = Session::restore(save).unwrap();
    for i in 0..24 {
        let mut c = Circuit::new(3, 0);
        c.h(i % 3).unwrap();
        session.apply(&c).unwrap();
        let bit = u8::from(session.measure(i % 3).unwrap());
        writeln!(out, "native save {bit}").unwrap();
    }
}

/// The director part of `parity.mjs`; returns the log.
fn director(out: &mut String) -> String {
    const KINDS: [EventKind; 5] = [
        EventKind::NoiseHeard,
        EventKind::PlayerNear,
        EventKind::Damaged,
        EventKind::AllyDown,
        EventKind::PlayerGone,
    ];
    let seed = (1 << 53) + 1;
    let mut d = Director::new(seed);
    writeln!(
        out,
        "seed {seed} {} {}",
        stream_seed(seed, "map:f0"),
        stream_seed(seed, "map:ğ")
    )
    .unwrap();
    let factors = [
        ("dark", 0.3),
        ("alarm", 0.25),
        ("crowded", 0.35),
        ("__proto__", 0.5),
    ]
    .map(|(name, prior)| Factor {
        name: name.to_owned(),
        prior,
    });
    let link = |from, to, strength| Link { from, to, strength };
    let links = vec![link(1, 2, 0.6), link(0, 3, -0.4)];
    for floor in 0..12usize {
        for (key, links) in [
            (format!("linked:f{floor}"), links.clone()),
            (format!("free:f{floor}"), vec![]),
        ] {
            let spec = WorldSpec::new(factors.to_vec(), links).unwrap();
            let world = d.generate_world(&key, &spec).unwrap();
            write!(out, "{key}").unwrap();
            for (name, on) in world.names().iter().zip(world.values()) {
                write!(out, " {name}={on}").unwrap();
            }
            out.push('\n');
        }
        let members: Vec<String> = (0..4).map(|i| format!("f{floor}:e{i}")).collect();
        for (i, key) in members.iter().enumerate() {
            let weights = if i % 2 == 0 {
                [0.55, 0.25, 0.05, 0.15]
            } else {
                [1.0, 2.0, 3.0, 4.0]
            };
            d.set_disposition(key, Disposition::new(weights).unwrap())
                .unwrap();
            if i == 3 {
                d.set_decoherence(key, 0.4).unwrap();
            }
            float(out, "decoherence", d.decoherence(key));
            for turn in 0..5usize {
                let magnitude = 0.3 + 0.25 * turn as f64;
                let event = Event::new(KINDS[(turn + i) % 5], magnitude).unwrap();
                d.push_event(key, event).unwrap();
                floats(out, "intent", d.intent_distribution(key).unwrap());
                writeln!(out, "{key} {}", d.decide(key).unwrap()).unwrap();
            }
            let event = Event::new(KINDS[(floor + i) % 5], 0.9).unwrap();
            d.push_event(key, event).unwrap();
        }
        let members: Vec<&str> = members.iter().map(String::as_str).collect();
        for size in 1..=4 {
            write!(out, "pack").unwrap();
            for intent in d
                .decide_pack(&format!("f{floor}:pack"), &members[..size], 0.7)
                .unwrap()
            {
                write!(out, " {intent}").unwrap();
            }
            out.push('\n');
        }
        for size in [2usize, 4, 8, 16] {
            let items = (0..size).map(|i| LootItem {
                name: String::new(),
                weight: (size - i) as f64,
            });
            let table = LootTable::new(items.collect()).unwrap();
            let luck = 0.1 * (floor as f64 - 5.0);
            let index = d.roll_loot(&format!("loot:f{floor}"), &table, luck);
            writeln!(out, "loot {}", index.unwrap()).unwrap();
        }
    }
    d.log()
}

/// Equal text, except that doubles may differ by 1e-12 (`docs/webassembly.md` D5).
fn assert_same(actual: &str, expected: &str) {
    let split = |line: &str| -> Option<(String, f64)> {
        let (name, bits) = line.strip_prefix("f ")?.rsplit_once(' ')?;
        let bits = u64::from_str_radix(bits, 16).ok()?;
        Some((name.to_owned(), f64::from_bits(bits)))
    };
    for (i, (a, e)) in actual.lines().zip(expected.lines()).enumerate() {
        match (split(a), split(e)) {
            (Some((a_name, a)), Some((e_name, e))) => assert!(
                a_name == e_name && (a - e).abs() <= 1e-12,
                "line {}: {a_name} {a}, expected {e_name} {e}",
                i + 1
            ),
            _ => assert_eq!(a, e, "line {}", i + 1),
        }
    }
    assert_eq!(actual.lines().count(), expected.lines().count());
}

#[test]
fn results_and_logs_equal_the_rust_api() {
    let mut expected = format!("version {}\n", env!("CARGO_PKG_VERSION"));
    sessions(&mut expected);
    games(&mut expected);
    let mut session = Session::new(3, 77).unwrap();
    register::prepare(&mut session, &[0, 1], &[5.0, 3.0, 2.0]).unwrap();
    register::link(&mut session, 0, 2, 0.85).unwrap();
    session.measure(1).unwrap();
    let save = session.save().unwrap();
    after_save(&mut expected, &save);
    let log = director(&mut expected);
    let report = Director::replay(&log).unwrap();
    writeln!(expected, "replay {} {}", report.lines, report.decisions).unwrap();
    let (mut continued, _) = Director::from_log(&log).unwrap();
    let next = continued.decide("f0:e0").unwrap();
    writeln!(expected, "continued true {next}").unwrap();

    let native = Path::new(TMP).join("native.log");
    let own = Path::new(TMP).join("node.log");
    std::fs::write(&native, &log).unwrap();
    let native_save = Path::new(TMP).join("native.save");
    let own_save = Path::new(TMP).join("node.save");
    std::fs::write(&native_save, &save).unwrap();
    let mut command = node("parity.mjs");
    command.args([&native, &own, &native_save, &own_save]);
    let actual = run_ok(&mut command);
    assert_same(&actual, &expected);

    let own = std::fs::read_to_string(&own).unwrap();
    assert_eq!(own, log);
    assert_eq!(Director::replay(&own).unwrap(), report);
    // The module wrote back the save it was given, bit for bit.
    assert_eq!(std::fs::read(&own_save).unwrap(), save);
}

/// The examples, copied beside the package as their import expects, print what the guide
/// shows.
#[test]
fn the_examples_print_their_expected_output() {
    let root = Path::new(ROOT).join("examples");
    let directory = Path::new(TMP).join("examples");
    package();
    std::fs::create_dir_all(&directory).unwrap();
    for name in ["director", "session"] {
        let script = directory.join(name).with_extension("mjs");
        std::fs::copy(root.join(name).with_extension("mjs"), &script).unwrap();
        let expected = root.join(name).with_extension("expected.txt");
        let expected = std::fs::read_to_string(expected).unwrap();
        let printed = run_ok(Command::new(tool("NODE", "node")).arg(script));
        assert_eq!(printed, expected, "{name}");
    }
}

#[test]
fn refused_calls_have_their_code_and_change_nothing() {
    assert_eq!(run_ok(&mut node("refusals.mjs")), "refusals ok\n");
}
