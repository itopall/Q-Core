//! The M26 campaign (`docs/game-noise.md`, D1–D3): the new levels, chapters and the
//! noisy win check, checked against an independent dense density-matrix reference.

use std::collections::HashSet;

use qcore_game::{
    chapters, evaluate, levels, Board, GameError, Gate, Level, LevelNoise, Placement,
};
use qcore_rt::Session;

const ANALYTIC: f64 = 1e-12;

fn level(id: &str) -> Level {
    levels()
        .into_iter()
        .find(|level| level.id == id)
        .unwrap_or_else(|| panic!("level {id} exists"))
}

fn board_with(level: &Level, placements: &[Placement]) -> Board {
    let mut board = level.board().expect("level board");
    for &placement in placements {
        board.place(placement).expect("placement fits the level");
    }
    board
}

/// H, CX(0, 1), then Z, Z on qubit 0: a Bell pair without noise, two gates longer.
fn fragile_bell_loser() -> Vec<Placement> {
    vec![
        Placement::single(0, Gate::H, 0),
        Placement::two_qubit(1, Gate::CX, 0, 1),
        Placement::single(2, Gate::Z, 0),
        Placement::single(3, Gate::Z, 0),
    ]
}

/// A GHZ state whose first CX is built from H, CZ, H: two gates longer.
fn fragile_ghz_loser() -> Vec<Placement> {
    vec![
        Placement::single(0, Gate::H, 0),
        Placement::single(0, Gate::H, 1),
        Placement::two_qubit(1, Gate::CZ, 0, 1),
        Placement::single(2, Gate::H, 1),
        Placement::two_qubit(3, Gate::CX, 1, 2),
    ]
}

// ---------------------------------------------------------------------------
// An independent dense density-matrix reference: full 2^n × 2^n matrices, gates
// as U ρ U†, depolarizing as an explicit Pauli sum. No code shared with qcore-sim.

#[derive(Clone, Copy, Debug, PartialEq)]
struct C(f64, f64);

impl C {
    const ZERO: C = C(0.0, 0.0);
    const ONE: C = C(1.0, 0.0);
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn conj(self) -> C {
        C(self.0, -self.1)
    }
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
}

type Mat = Vec<Vec<C>>;

fn identity(d: usize) -> Mat {
    (0..d)
        .map(|i| {
            (0..d)
                .map(|j| if i == j { C::ONE } else { C::ZERO })
                .collect()
        })
        .collect()
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let d = a.len();
    (0..d)
        .map(|i| {
            (0..d)
                .map(|j| (0..d).fold(C::ZERO, |acc, k| acc.add(a[i][k].mul(b[k][j]))))
                .collect()
        })
        .collect()
}

fn dagger(a: &Mat) -> Mat {
    let d = a.len();
    (0..d)
        .map(|i| (0..d).map(|j| a[j][i].conj()).collect())
        .collect()
}

/// `u` (indexed by the local bits of `qubits`, the first qubit as the low bit)
/// acting on `qubits` of an `n`-qubit register.
fn embed(n: usize, qubits: &[usize], u: &[Vec<C>]) -> Mat {
    let d = 1 << n;
    let local = |i: usize| {
        qubits
            .iter()
            .enumerate()
            .fold(0, |acc, (k, &q)| acc | (((i >> q) & 1) << k))
    };
    let mask = qubits.iter().fold(0, |acc, &q| acc | (1 << q));
    (0..d)
        .map(|i| {
            (0..d)
                .map(|j| {
                    if i & !mask == j & !mask {
                        u[local(i)][local(j)]
                    } else {
                        C::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

fn gate_matrix(gate: Gate) -> Vec<Vec<C>> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let r = |re: f64| C(re, 0.0);
    match gate {
        Gate::H => vec![vec![r(s), r(s)], vec![r(s), r(-s)]],
        Gate::X => vec![vec![r(0.0), r(1.0)], vec![r(1.0), r(0.0)]],
        Gate::Z => vec![vec![r(1.0), r(0.0)], vec![r(0.0), r(-1.0)]],
        Gate::S => vec![vec![r(1.0), r(0.0)], vec![r(0.0), C(0.0, 1.0)]],
        Gate::T => vec![vec![r(1.0), r(0.0)], vec![r(0.0), C(s, s)]],
        // Local index = control bit + 2 · target bit.
        Gate::CX => {
            let mut m = vec![vec![C::ZERO; 4]; 4];
            m[0][0] = C::ONE;
            m[3][1] = C::ONE;
            m[2][2] = C::ONE;
            m[1][3] = C::ONE;
            m
        }
        Gate::CZ => {
            let mut m = vec![vec![C::ZERO; 4]; 4];
            m[0][0] = C::ONE;
            m[1][1] = C::ONE;
            m[2][2] = C::ONE;
            m[3][3] = C(-1.0, 0.0);
            m
        }
    }
}

fn pauli(index: usize) -> Vec<Vec<C>> {
    let r = |re: f64| C(re, 0.0);
    match index {
        0 => vec![vec![r(1.0), r(0.0)], vec![r(0.0), r(1.0)]],
        1 => vec![vec![r(0.0), r(1.0)], vec![r(1.0), r(0.0)]],
        2 => vec![vec![r(0.0), C(0.0, -1.0)], vec![C(0.0, 1.0), r(0.0)]],
        _ => vec![vec![r(1.0), r(0.0)], vec![r(0.0), r(-1.0)]],
    }
}

/// Qiskit's depolarizing channel on `qubits`: each of the 4^k − 1 non-identity
/// Paulis with probability p / 4^k, the identity with the rest.
fn depolarize(n: usize, rho: &Mat, qubits: &[usize], p: f64) -> Mat {
    let k = qubits.len();
    let dim = 4usize.pow(k as u32);
    let each = p / dim as f64;
    let keep = 1.0 - each * (dim - 1) as f64;
    let mut out: Mat = rho
        .iter()
        .map(|row| row.iter().map(|z| z.scale(keep)).collect())
        .collect();
    for label in 1..dim {
        let mut op = identity(1 << n);
        for (slot, &q) in qubits.iter().enumerate() {
            op = matmul(&op, &embed(n, &[q], &pauli((label >> (2 * slot)) & 3)));
        }
        let term = matmul(&matmul(&op, rho), &dagger(&op));
        for (row, term_row) in out.iter_mut().zip(&term) {
            for (z, t) in row.iter_mut().zip(term_row) {
                *z = z.add(t.scale(each));
            }
        }
    }
    out
}

/// Outcome probabilities of `placements` on `n` qubits, column by column, with the
/// depolarizing error of `noise` after every gate.
fn dense_probabilities(n: usize, placements: &[Placement], noise: LevelNoise) -> Vec<f64> {
    let d = 1 << n;
    let mut rho = vec![vec![C::ZERO; d]; d];
    rho[0][0] = C::ONE;
    let mut ordered = placements.to_vec();
    ordered.sort_by_key(|p| (p.column, p.qubit));
    for placement in ordered {
        let (qubits, p) = match placement.partner {
            None => (vec![placement.qubit], noise.one_qubit),
            Some(target) => (vec![placement.qubit, target], noise.two_qubit),
        };
        let u = embed(n, &qubits, &gate_matrix(placement.gate));
        rho = matmul(&matmul(&u, &rho), &dagger(&u));
        rho = depolarize(n, &rho, &qubits, p);
    }
    (0..d).map(|i| rho[i][i].0).collect()
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol, "{what}: outcome {i}: {a} vs {e}");
    }
}

// ---------------------------------------------------------------------------

#[test]
fn campaign_has_twelve_levels_with_the_m18_four_first() {
    let all = levels();
    assert_eq!(all.len(), 12);
    let ids: Vec<&str> = all.iter().map(|level| level.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "flip",
            "coin",
            "bell",
            "interference",
            "two-coins",
            "anti-bell",
            "ghz",
            "half-turns",
            "eighth-turns",
            "kickback",
            "fragile-bell",
            "fragile-ghz",
        ]
    );
    let unique: HashSet<&str> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len());
    let noisy: Vec<&str> = all
        .iter()
        .filter(|level| level.noise.is_some())
        .map(|level| level.id.as_str())
        .collect();
    assert_eq!(noisy, ["fragile-bell", "fragile-ghz"]);
}

#[test]
fn every_reference_solution_solves_and_noiseless_targets_are_exact() {
    for level in levels() {
        let board = level.solved_board().expect("reference solution places");
        assert!(
            board.gate_count() <= level.gate_budget,
            "{}: solution within budget",
            level.id
        );
        let eval = evaluate(&board, &level).expect("reference solution evaluates");
        assert!(eval.solved, "{}: max_diff {}", level.id, eval.max_diff);
        if level.noise.is_none() {
            assert_close(&eval.probabilities, &level.target, ANALYTIC, &level.id);
        }
        let total: f64 = level.target.iter().sum();
        assert!(
            (total - 1.0).abs() <= ANALYTIC,
            "{}: target sums to 1",
            level.id
        );
    }
}

#[test]
fn the_m18_levels_evaluate_on_the_state_vector_bit_for_bit() {
    for level in levels().into_iter().take(4) {
        assert!(level.noise.is_none());
        let board = level.solved_board().expect("reference solution places");
        let eval = evaluate(&board, &level).expect("evaluates");

        let mut session = Session::new(level.num_qubits, 0).expect("session");
        session
            .apply(&board.to_circuit().expect("circuit"))
            .expect("apply");
        let direct = session.probabilities().expect("probabilities");
        let max_diff = direct
            .iter()
            .zip(&level.target)
            .map(|(p, t)| (p - t).abs())
            .fold(0.0_f64, f64::max);

        assert_eq!(eval.probabilities, direct, "{}", level.id);
        assert_eq!(eval.max_diff.to_bits(), max_diff.to_bits(), "{}", level.id);
    }
}

#[test]
fn noisy_probabilities_match_the_dense_reference() {
    for (id, loser) in [
        ("fragile-bell", fragile_bell_loser()),
        ("fragile-ghz", fragile_ghz_loser()),
    ] {
        let level = level(id);
        let noise = level.noise.expect("noisy level");
        for (what, placements) in [("reference", level.solution.clone()), ("loser", loser)] {
            let eval = evaluate(&board_with(&level, &placements), &level).expect("evaluates");
            let dense = dense_probabilities(level.num_qubits, &placements, noise);
            assert_close(
                &eval.probabilities,
                &dense,
                ANALYTIC,
                &format!("{id} {what}"),
            );
        }
    }
}

#[test]
fn fragile_bell_matches_its_closed_form() {
    let level = level("fragile-bell");
    let noise = level.noise.expect("noisy level");
    let p = noise.two_qubit;
    let eval = evaluate(&level.solved_board().expect("places"), &level).expect("evaluates");
    let closed: Vec<f64> = [0.5, 0.0, 0.0, 0.5]
        .iter()
        .map(|t| (1.0 - p) * t + p / 4.0)
        .collect();
    assert_close(&eval.probabilities, &closed, ANALYTIC, "fragile-bell");
    assert!((eval.max_diff - p / 4.0).abs() <= ANALYTIC);
}

#[test]
fn on_noisy_levels_the_longer_ideal_circuit_loses_only_to_noise() {
    for (id, loser) in [
        ("fragile-bell", fragile_bell_loser()),
        ("fragile-ghz", fragile_ghz_loser()),
    ] {
        let level = level(id);
        let board = board_with(&level, &loser);
        let noisy = evaluate(&board, &level).expect("evaluates");
        assert!(!noisy.solved, "{id}: loser max_diff {}", noisy.max_diff);

        let mut ideal = level.clone();
        ideal.noise = None;
        let clean = evaluate(&board, &ideal).expect("evaluates");
        assert!(
            clean.max_diff <= ANALYTIC,
            "{id}: loser is right without noise"
        );

        let reference = evaluate(&level.solved_board().expect("places"), &level).expect("ok");
        assert!(reference.solved);
        // Both sides keep a margin of at least 0.005 to the tolerance.
        assert!(
            level.tolerance - reference.max_diff >= 0.005,
            "{id}: win margin"
        );
        assert!(
            noisy.max_diff - level.tolerance >= 0.005,
            "{id}: loss margin"
        );
    }
}

#[test]
fn noisy_evaluation_is_repeatable_bit_for_bit() {
    let level = level("fragile-ghz");
    let board = board_with(&level, &fragile_ghz_loser());
    let first = evaluate(&board, &level).expect("evaluates");
    let second = evaluate(&board, &level).expect("evaluates");
    assert_eq!(first.probabilities, second.probabilities);
    assert_eq!(first.max_diff.to_bits(), second.max_diff.to_bits());
}

#[test]
fn invalid_noise_is_an_invalid_level() {
    let base = level("fragile-bell");
    let board = base.solved_board().expect("places");
    for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        for noise in [
            LevelNoise {
                one_qubit: bad,
                two_qubit: 0.1,
            },
            LevelNoise {
                one_qubit: 0.1,
                two_qubit: bad,
            },
        ] {
            let mut level = base.clone();
            level.noise = Some(noise);
            assert!(
                matches!(
                    evaluate(&board, &level),
                    Err(GameError::InvalidLevel { .. })
                ),
                "{noise:?}"
            );
        }
    }
    let mut edge = base.clone();
    edge.noise = Some(LevelNoise {
        one_qubit: 0.0,
        two_qubit: 1.0,
    });
    assert!(evaluate(&board, &edge).is_ok());
}

#[test]
fn chapters_list_every_level_once() {
    let ids: HashSet<String> = levels().into_iter().map(|level| level.id).collect();
    let mut seen = HashSet::new();
    let all = chapters();
    let names: Vec<&str> = all.iter().map(|chapter| chapter.name.as_str()).collect();
    assert_eq!(names, ["Basics", "Entanglement", "Interference", "Noise"]);
    for chapter in &all {
        for id in &chapter.levels {
            assert!(ids.contains(id), "{id} is a level");
            assert!(seen.insert(id.clone()), "{id} listed once");
        }
    }
    assert_eq!(seen, ids);
}

#[test]
#[ignore = "prints the noisy levels' figures used to choose their tolerances"]
fn print_noisy_level_figures() {
    for (id, loser) in [
        ("fragile-bell", fragile_bell_loser()),
        ("fragile-ghz", fragile_ghz_loser()),
    ] {
        let level = level(id);
        let win = evaluate(&level.solved_board().expect("places"), &level).expect("ok");
        let loss = evaluate(&board_with(&level, &loser), &level).expect("ok");
        println!("{id}: reference {} loser {}", win.max_diff, loss.max_diff);
    }
}
