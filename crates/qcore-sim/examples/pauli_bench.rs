//! Timings and errors of Pauli propagation for `docs/benchmarks/pauli-propagation.md`:
//! `cargo run --release -p qcore-sim --example pauli_bench -- <circuit> <number> [cut-off …]`.

use qcore_ir::{sparse_label, Circuit, Observable, Op};
use qcore_sim::pauli_prop::propagate;
use qcore_sim::{MpsState, PauliPropagationOptions, SeededRng, StateVector};
use std::collections::BTreeSet;
use std::time::Instant;

/// The 144 couplings of IBM's 127-qubit heavy-hexagon processors: seven rows joined by
/// single qubits.
fn heavy_hex_127() -> Vec<(usize, usize)> {
    let rows = [
        (0, 14),
        (18, 15),
        (37, 15),
        (56, 15),
        (75, 15),
        (94, 15),
        (113, 14),
    ];
    let mut edges = Vec::new();
    for (first, len) in rows {
        edges.extend((first..first + len - 1).map(|q| (q, q + 1)));
    }
    let bridges = [
        (14, [0, 4, 8, 12], 18),
        (33, [20, 24, 28, 32], 19),
        (52, [37, 41, 45, 49], 19),
        (71, [58, 62, 66, 70], 19),
        (90, [75, 79, 83, 87], 19),
        (109, [96, 100, 104, 108], 18),
    ];
    for (first, tops, down) in bridges {
        for (k, top) in tops.into_iter().enumerate() {
            edges.push((top, first + k));
            edges.push((first + k, top + down));
        }
    }
    edges
}

/// The kicked Ising circuit of Kim et al., Nature 618, 500 (2023): per step `Rx(θ)` on
/// every qubit, then `Rzz(−π/2)` on every coupling. The last `Rzz` layer is left out: it
/// commutes with the measured Z, and without it the light cone is one step narrower.
fn kicked_ising(steps: usize, theta: f64) -> Circuit {
    let mut c = Circuit::new(127, 0);
    let edges = heavy_hex_127();
    for step in 0..steps {
        if step > 0 {
            for &(a, b) in &edges {
                c.rzz(-std::f64::consts::FRAC_PI_2, a, b).unwrap();
            }
        }
        for q in 0..127 {
            c.rx(theta, q).unwrap();
        }
    }
    c
}

/// A Trotter circuit of the Ising chain `Σ ZZ + hx Σ X + hz Σ Z`.
fn ising_chain(n: usize, steps: usize, dt: f64, hx: f64, hz: f64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for _ in 0..steps {
        for q in 0..n - 1 {
            c.rzz(2.0 * dt, q, q + 1).unwrap();
        }
        for q in 0..n {
            c.rx(2.0 * dt * hx, q).unwrap();
            if hz != 0.0 {
                c.rz(2.0 * dt * hz, q).unwrap();
            }
        }
    }
    c
}

/// Layers of generic `Ry`, `Rz` on every qubit and CX on alternating neighbours: nothing
/// here favours the method.
fn brickwork(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.ry(0.9 + 0.01 * (q + layer) as f64, q).unwrap();
            c.rz(1.1 + 0.02 * (q + 2 * layer) as f64, q).unwrap();
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.cx(q, q + 1).unwrap();
        }
    }
    c
}

/// The couplings of `c`: every pair a CX joins.
fn couplings(c: &Circuit) -> BTreeSet<(usize, usize)> {
    let pairs = c.ops().iter().filter(|op| op.qubits().len() == 2);
    pairs.map(|op| (op.qubits()[0], op.qubits()[1])).collect()
}

/// The value from an independent method and its name: the state vector on the qubits
/// within `radius` couplings of the observable when they are at most 24, else the
/// matrix-product state for a chain (its fidelity bound is printed), else nothing.
/// `radius` must be the number of coupling layers, so that no other qubit can matter.
fn reference(
    c: &Circuit,
    radius: usize,
    chain: bool,
    letter: &str,
    qubit: usize,
) -> Option<(f64, String)> {
    let couplings = couplings(c);
    let mut cone = BTreeSet::from([qubit]);
    for _ in 0..radius.min(c.num_qubits()) {
        let reached = couplings
            .iter()
            .filter(|(a, b)| cone.contains(a) || cone.contains(b));
        let reached: Vec<usize> = reached.flat_map(|&(a, b)| [a, b]).collect();
        cone.extend(reached);
    }
    if cone.len() <= 24 {
        let place = |q: usize| cone.iter().position(|&c| c == q).expect("in the cone");
        let mut small = Circuit::new(cone.len(), 0);
        for op in c.ops() {
            if !op.qubits().iter().all(|q| cone.contains(q)) {
                continue;
            }
            match *op {
                Op::Gate { gate, target } => small.gate(gate, place(target)),
                Op::Cx { control, target } => small.cx(place(control), place(target)),
                _ => unreachable!("the benchmark circuits hold no other op"),
            }
            .unwrap();
        }
        let o = Observable::from_sparse(cone.len(), &[(letter, &[place(qubit)], 1.0)]).unwrap();
        let value = StateVector::from_circuit(&small).unwrap().expectation(&o);
        return Some((
            value.unwrap(),
            format!("state vector, {} qubits", cone.len()),
        ));
    }
    if !chain {
        return None;
    }
    let mut mps = MpsState::zero(c.num_qubits());
    mps.run_circuit(c, &mut SeededRng::new(0)).unwrap();
    let report = mps.report();
    let label = sparse_label(c.num_qubits(), letter, &[qubit]).unwrap();
    let name = format!(
        "MPS, bond {}, infidelity below {:.0e}",
        report.max_bond,
        1.0 - report.fidelity_lower_bound
    );
    Some((mps.expectation_label(&label).unwrap(), name))
}

fn main() {
    let usage = "<circuit> <number> [cut-off ...]";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [kind, value, cuts @ ..] = &args[..] else {
        panic!("{usage}");
    };
    let value: f64 = value.parse().expect(usage);
    let layers = value as usize;
    // Circuit, its coupling layers, the measured letter and qubit.
    let (circuit, radius, letter, qubit) = match kind.as_str() {
        "kicked5" => (kicked_ising(5, value), 4, "Z", 62),
        "kicked20" => (kicked_ising(20, value), 19, "Z", 62),
        "free" => (ising_chain(200, layers, 0.1, 1.0, 0.0), layers, "X", 100),
        "mixed" => (ising_chain(200, layers, 0.1, 0.9, 0.5), layers, "Z", 100),
        "brick" => (brickwork(128, layers), layers, "Z", 64),
        _ => panic!("unknown circuit {kind}"),
    };
    let start = Instant::now();
    let chain = !kind.starts_with("kicked");
    let reference = reference(&circuit, radius, chain, letter, qubit);
    if let Some((value, name)) = &reference {
        let seconds = start.elapsed().as_secs_f64();
        println!("reference {value:.10} ({name}, {seconds:.2} s)");
    }
    let label = sparse_label(circuit.num_qubits(), letter, &[qubit]).unwrap();
    println!("| cut-off | value | error | bound | peak strings | rotations | seconds |");
    for cut in cuts {
        let options = PauliPropagationOptions {
            min_coeff: cut.parse().expect(usage),
            ..PauliPropagationOptions::default()
        };
        let start = Instant::now();
        let p = propagate(&circuit, &[(&label, 1.0)], options).unwrap();
        let seconds = start.elapsed().as_secs_f64();
        let error = reference.as_ref().map_or("?".into(), |(value, _)| {
            format!("{:.1e}", (p.value - value).abs())
        });
        println!(
            "| {cut} | {:.8} | {error} | {:.1e} | {} | {} | {seconds:.2} |",
            p.value, p.error_bound, p.peak_terms, p.rotations,
        );
    }
}
