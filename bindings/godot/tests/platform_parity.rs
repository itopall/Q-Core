//! One script with committed results, run on every platform (`docs/game-session.md` D7).
//!
//! Outcomes and director logs must be equal everywhere. Lines that start with `~` hold
//! numbers and agree within 1e-12, since the bits of `sin` and `cos` may differ between
//! platforms. The saves were written on Linux; `examples/godot-puzzle/tests/headless_check.gd`
//! loads the same files in Godot.
//!
//! Rewrite the files on Linux, only after a change that is meant to alter them:
//! `cargo test --manifest-path bindings/godot/Cargo.toml --test platform_parity -- --ignored`

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use qcore_godot::core::{DirectorCore, SessionCore};

const TOLERANCE: f64 = 1e-12;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn expected_path() -> PathBuf {
    root().join("tests/data/platform_parity.expected.txt")
}

fn save_path(name: &str) -> PathBuf {
    root()
        .join("../../examples/godot-puzzle/tests")
        .join(format!("{name}.save"))
}

fn numbers(out: &mut String, label: &str, values: &[f64]) {
    write!(out, "~{label}").unwrap();
    for value in values {
        write!(out, " {value:?}").unwrap();
    }
    out.push('\n');
}

/// Every rotation, `prepare` and all gates on three qubits, with measurements in between.
fn pure_session() -> SessionCore {
    let mut session = SessionCore::new(3, 2026).unwrap();
    session.prepare(&[2, 0], &[5.0, 3.0, 2.0]).unwrap();
    for (i, name) in ["RX", "RY", "RZ", "P"].into_iter().enumerate() {
        session.rotate(name, i % 3, 0.7 + 0.45 * i as f64).unwrap();
    }
    for name in ["H", "X", "Y", "Z", "S", "SDG", "T", "TDG"] {
        session.apply_gate(name, &[1]).unwrap();
    }
    session.apply_gate("H", &[2]).unwrap();
    session.apply_gate("CX", &[0, 1]).unwrap();
    session.apply_gate("CZ", &[1, 2]).unwrap();
    session.apply_gate("SWAP", &[0, 2]).unwrap();
    session.rotate("RY", 1, 1.1).unwrap();
    session
}

/// Two linked qubits that faded, and a third in even odds.
fn mixed_session() -> SessionCore {
    let mut session = SessionCore::new_mixed(3, 77).unwrap();
    session.prepare(&[0], &[7.0, 3.0]).unwrap();
    session.apply_gate("CX", &[0, 1]).unwrap();
    session.apply_gate("H", &[2]).unwrap();
    session.fade(0, 0.5).unwrap();
    session.rotate("RX", 1, 0.9).unwrap();
    session
}

/// Turns the session on, measures every qubit and repeats: 24 outcomes.
fn play_on(session: &mut SessionCore, out: &mut String, label: &str) {
    write!(out, "{label} outcomes ").unwrap();
    let mut odds = Vec::new();
    for round in 0..8 {
        for qubit in 0..3 {
            session
                .rotate("RY", qubit, 0.6 + 0.3 * (round + qubit) as f64)
                .unwrap();
            session.apply_gate("CX", &[qubit, (qubit + 1) % 3]).unwrap();
        }
        for qubit in 0..3 {
            odds.push(session.probability(qubit).unwrap());
            out.push(if session.measure(qubit).unwrap() {
                '1'
            } else {
                '0'
            });
        }
    }
    out.push('\n');
    numbers(out, &format!("{label} odds"), &odds);
}

fn director(out: &mut String) {
    let mut director = DirectorCore::new(2026);
    let keys = ["guard".to_owned(), "scout".to_owned(), "brute".to_owned()];
    let events = [
        "NoiseHeard",
        "PlayerNear",
        "Damaged",
        "AllyDown",
        "PlayerGone",
    ];
    for (i, key) in keys.iter().enumerate() {
        let lean = 0.1 * i as f64;
        director
            .set_disposition(key, [0.4 - lean, 0.3, 0.1 + lean, 0.2])
            .unwrap();
    }
    director.set_decoherence("scout", 0.35).unwrap();
    let factors = [("storm".to_owned(), 0.6), ("rich".to_owned(), 0.25)];
    let names = ["common", "uncommon", "rare", "legendary"].map(str::to_owned);
    for turn in 0..12 {
        for (i, key) in keys.iter().enumerate() {
            let magnitude = 0.15 * (1 + (turn + i) % 6) as f64;
            director
                .push_event(key, events[(turn + i) % events.len()], magnitude)
                .unwrap();
            let odds = director.intent_distribution(key).unwrap();
            numbers(out, &format!("intent {turn} {key}"), &odds);
        }
        director.decide(&keys[turn % 3]).unwrap();
        director.decide_pack("pack", &keys, 0.7).unwrap();
        director
            .generate_world(&format!("world{turn}"), &factors, &[(0, 1, 0.35)])
            .unwrap();
        director
            .roll_loot("chest", &names, &[0.55, 0.25, 0.15, 0.05], 0.2)
            .unwrap();
    }
    // The header names the Q-Core version, which every release changes.
    for line in director.log().lines() {
        if !line.starts_with("version ") {
            writeln!(out, "log {line}").unwrap();
        }
    }
}

fn transcript() -> String {
    let mut out = String::new();
    let mut pure = pure_session();
    numbers(&mut out, "pure amplitudes", &pure.amplitudes().unwrap());
    let links = [(0, 1), (1, 2), (0, 2)].map(|(a, b)| pure.correlation(a, b).unwrap());
    numbers(&mut out, "pure links", &links);
    play_on(&mut pure, &mut out, "pure");
    let mut mixed = mixed_session();
    numbers(
        &mut out,
        "mixed probabilities",
        &mixed.probabilities().unwrap(),
    );
    play_on(&mut mixed, &mut out, "mixed");
    director(&mut out);
    out
}

fn assert_same(actual: &str, expected: &str) {
    assert_eq!(actual.lines().count(), expected.lines().count());
    for (a, e) in actual.lines().zip(expected.lines()) {
        if !e.starts_with('~') {
            assert_eq!(a, e);
            continue;
        }
        let (a, e): (Vec<_>, Vec<_>) = (a.split(' ').collect(), e.split(' ').collect());
        assert_eq!(a.len(), e.len(), "{e:?}");
        for (x, y) in a.iter().zip(&e) {
            match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(x), Ok(y)) => assert!((x - y).abs() <= TOLERANCE, "{x} and {y} in {e:?}"),
                _ => assert_eq!(x, y),
            }
        }
    }
}

#[test]
fn the_script_gives_the_committed_results() {
    let expected = fs::read_to_string(expected_path()).unwrap();
    assert_same(&transcript(), &expected);
}

#[test]
fn saves_written_on_linux_continue_here() {
    for (name, mut played) in [
        ("linux-pure", pure_session()),
        ("linux-mixed", mixed_session()),
    ] {
        let bytes = fs::read(save_path(name)).unwrap();
        let mut restored = SessionCore::restore(&bytes).unwrap();
        // The state itself is stored, so it comes back bit for bit on any platform.
        assert_eq!(restored.save().unwrap(), bytes, "{name}");
        let (mut from_save, mut from_script) = (String::new(), String::new());
        play_on(&mut restored, &mut from_save, name);
        play_on(&mut played, &mut from_script, name);
        assert_same(&from_save, &from_script);
    }
}

// The saves must come from Linux.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "rewrites the committed files"]
fn write_the_committed_files() {
    fs::write(expected_path(), transcript()).unwrap();
    fs::write(save_path("linux-pure"), pure_session().save().unwrap()).unwrap();
    fs::write(save_path("linux-mixed"), mixed_session().save().unwrap()).unwrap();
}
