# Pauli propagation: accuracy and speed (#549)

Design: [`docs/pauli-propagation.md`](../pauli-propagation.md). Every number comes from

```bash
cargo run --release -p qcore-sim --example pauli_bench -- <circuit> <number> [cut-off ...]
```

on a cloud machine with 4 cores of an Intel Xeon at 2.1 GHz, Linux, Rust 1.100.1, `max_terms`
at its default of 2^20. One run per row; times are wall clock. "Error" is the distance from
an independent value: the state vector on the qubits that can reach the observable, or the
MPS backend where they are more than 24. "?" means that there is no such value.

## Where the answer is known

**Kicked Ising, 127 qubits, 5 steps** (`kicked5 0.7`): `Rx(0.7)` on every qubit and
`Rzz(−π/2)` on the 144 couplings of IBM's heavy-hexagon layout, the circuit of Kim et al.,
Nature 618, 500 (2023); `⟨Z_62⟩` = 0.6387089455 (state vector, 19 qubits).

| cut-off | value | error | bound | peak strings | seconds |
|---|---|---|---|---|---|
| 1e-2 | 0.61644883 | 2.2e-2 | 4.7 | 419 | < 0.01 |
| 1e-3 | 0.61848092 | 2.0e-2 | 1.2 | 2 773 | < 0.01 |
| 1e-4 | 0.64001606 | 1.3e-3 | 1.8e-2 | 2 774 | < 0.01 |
| 1e-5 | 0.63870895 | 9.5e-15 | 0 | 2 774 | < 0.01 |

**Ising chain, 200 qubits, no longitudinal field** (`free 20`): 20 Trotter steps of 0.1;
`⟨X_100⟩` = 0.4848905 (MPS, bond 24, 0.85 s). The strings grow only quadratically here, so no
cut is needed.

| cut-off | value | error | bound | peak strings | seconds |
|---|---|---|---|---|---|
| 1e-3 | 0.48179989 | 3.1e-3 | 2.7e-1 | 226 | 0.01 |
| 1e-4 | 0.48468824 | 2.0e-4 | 2.8e-2 | 313 | 0.01 |
| 1e-6 | 0.48488840 | 2.1e-6 | 3.4e-4 | 480 | 0.02 |
| 0 | 0.48489050 | 7.2e-9 (the MPS cut) | 0 | 2 848 | 0.03 |

**Ising chain, 200 qubits, with a longitudinal field** (`mixed`): `⟨Z_100⟩` after 10 steps is
0.7153290481 (state vector, 21 qubits), after 20 steps 0.7533227 (MPS, bond 22, 0.63 s).

| steps | cut-off | value | error | bound | peak strings | seconds |
|---|---|---|---|---|---|---|
| 10 | 1e-3 | 0.69744586 | 1.8e-2 | 6.0e-1 | 311 | 0.01 |
| 10 | 1e-4 | 0.71216960 | 3.2e-3 | 1.8e-1 | 996 | 0.01 |
| 10 | 1e-6 | 0.71527080 | 5.8e-5 | 1.2e-2 | 7 470 | 0.04 |
| 10 | 1e-8 | 0.71532778 | 1.3e-6 | 6.1e-4 | 40 772 | 0.16 |
| 20 | 1e-3 | 0.71569382 | 3.8e-2 | 2.7e1 | 5 890 | 0.06 |
| 20 | 1e-4 | 0.75527050 | 1.9e-3 | 1.4e1 | 39 157 | 0.27 |
| 20 | 1e-5 | 0.75414788 | 8.3e-4 | 6.1 | 184 537 | 0.91 |

**Brickwork, 128 qubits** (`brick`): layers of generic `Ry` and `Rz` on every qubit and CX on
neighbours, nothing that favours the method; `⟨Z_64⟩` = 0.1423081810 after 6 layers and
0.2095649260 after 10 (state vector, 13 and 21 qubits).

| layers | cut-off | value | error | bound | peak strings | seconds |
|---|---|---|---|---|---|---|
| 6 | 1e-2 | 0.12112357 | 2.1e-2 | 4.2 | 244 | < 0.01 |
| 6 | 1e-4 | 0.14247976 | 1.7e-4 | 2.7e-1 | 3 249 | 0.01 |
| 6 | 1e-6 | 0.14231150 | 3.3e-6 | 7.1e-3 | 12 665 | 0.02 |
| 6 | 0 | 0.14230818 | 5.3e-16 | 0 | 524 534 | 0.19 |
| 10 | 1e-3 | 0.21034912 | 7.8e-4 | 1.3e1 | 4 946 | 0.02 |
| 10 | 1e-5 | 0.20954996 | 1.5e-5 | 4.7 | 206 443 | 0.37 |

## Where it is not

**Kicked Ising, 127 qubits, 20 steps** (`kicked20`), 2 540 rotations:

| θ | cut-off | value | bound | peak strings | seconds |
|---|---|---|---|---|---|
| 0.2 | 1e-3 | 0.97818726 | 1.3 | 150 | < 0.01 |
| 0.2 | 1e-4 | 0.97821806 | 1.8 | 1 873 | 0.01 |
| 0.2 | 1e-5 | 0.97890801 | 1.6 | 17 217 | 0.07 |
| 0.2 | 1e-6 | 0.97862516 | 1.6 | 183 398 | 0.48 |
| 0.7 | 1e-2 | 0.47472143 | 8.1e1 | 499 | 0.01 |
| 0.7 | 1e-3 | 0.38285506 | 7.5e2 | 18 711 | 0.13 |
| 0.7 | 1e-4 | 0.20837094 | 6.4e3 | 1 048 576 (the limit) | 6.96 |

At θ = 0.2 the values stay within 0.001 of each other, but the bound does not confirm it. At
θ = 0.7 the value still moves by a factor of two between cuts: this circuit is out of reach at
these settings, and the bound says so.

## Speed

`kicked20 0.7 2e-4` (peak 313 839 strings) takes 5.2 s on one thread, 2.7 s on two and 1.8 s on
four, with the same bits. A run that sits at the default `max_terms` for most of the circuit,
`kicked20 0.7 1e-6`, took 17 s; `kicked20 0.7 1e-4` reached 151 MiB of memory for the whole
process.

## What to take from this

- **It works** when few rotations reach the observable or their angles are small: shallow
  circuits on any layout, near-Clifford circuits, short time evolution. Width costs almost
  nothing.
- **It does not** when many large rotations sit inside the light cone. The number of strings
  then grows exponentially with depth, and cutting makes the value a guess.
- **On a line, try MPS too.** The interacting chain at 20 steps took it 0.63 s with an
  infidelity below 3e-10, where the bound here says nothing; the chain without a longitudinal
  field was exact and faster here. Two-dimensional layouts, where the bond dimension
  explodes, are where Pauli propagation has no rival in Q-Core.
- **The bound is safe and loose.** In these tables it is 14 to 310 000 times the real error.
