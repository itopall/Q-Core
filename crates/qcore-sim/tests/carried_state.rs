//! The engine entries that run on a carried classical state (M16,
//! `docs/session-state.md`, D4): `run_circuit_carrying` and
//! `run_circuit_with_noise_carrying` on every engine check the state they are given
//! before anything runs, write the register and values back, and are `run_circuit` /
//! `run_circuit_with_noise` when given a zero register and the initial values.

use qcore_ir::{BinaryOp::*, Circuit, ClassicalType, Condition, Expr, Gate, Op, Target};
use qcore_sim::{
    DensityMatrix, MpsState, NoiseModel, PauliChannel, RandomSource, ReadoutError, SeededRng,
    SimError, StabilizerState, StateVector,
};

const U2: ClassicalType = ClassicalType::Uint(2);

/// `if c1 { x q0 }; measure q0 -> c0; n += 1; if n == 3 { x q1 }`, with `n: uint[2]`.
fn circuit() -> Circuit {
    let mut c = Circuit::new(2, 2);
    let n = c.declare_var("n", U2, 0).unwrap();
    let x = |target| Op::Gate {
        gate: Gate::X,
        target,
    };
    c.h(1).unwrap();
    c.if_else(Condition::bit(1, true), vec![x(0)], vec![])
        .unwrap();
    c.measure(0, 0).unwrap();
    c.store(
        Target::Var(n),
        Expr::binary(Add, Expr::var(n), Expr::uint(1)),
    )
    .unwrap();
    c.if_else(
        Condition::expr(Expr::binary(Eq, Expr::var(n), Expr::uint(3))),
        vec![x(1)],
        vec![],
    )
    .unwrap();
    c
}

fn noise() -> NoiseModel {
    NoiseModel::new()
        .with_gate_error(PauliChannel::bit_flip(0.2).unwrap(), &["h", "x"], None)
        .unwrap()
        .with_readout_error(ReadoutError::new(0.1, 0.2).unwrap())
}

/// One engine's state, as the bits of its amplitudes (or density matrix).
trait Engine: Clone {
    fn fresh() -> Self;
    fn carrying(
        &mut self,
        c: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut SeededRng,
        clbits: &mut [bool],
        values: &mut [u64],
    ) -> Result<(), SimError>;
    fn plain(
        &mut self,
        c: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut SeededRng,
    ) -> Result<Vec<bool>, SimError>;
    fn bits(&mut self) -> Vec<(u64, u64)>;
}

macro_rules! engine {
    ($ty:ty, $fresh:expr, $bits:expr) => {
        impl Engine for $ty {
            fn fresh() -> Self {
                $fresh
            }
            fn carrying(
                &mut self,
                c: &Circuit,
                noise: Option<&NoiseModel>,
                rng: &mut SeededRng,
                clbits: &mut [bool],
                values: &mut [u64],
            ) -> Result<(), SimError> {
                match noise {
                    Some(m) => self.run_circuit_with_noise_carrying(c, m, rng, clbits, values),
                    None => self.run_circuit_carrying(c, rng, clbits, values),
                }
            }
            fn plain(
                &mut self,
                c: &Circuit,
                noise: Option<&NoiseModel>,
                rng: &mut SeededRng,
            ) -> Result<Vec<bool>, SimError> {
                match noise {
                    Some(m) => self.run_circuit_with_noise(c, m, rng),
                    None => self.run_circuit(c, rng),
                }
            }
            fn bits(&mut self) -> Vec<(u64, u64)> {
                let f: fn(&mut Self) -> Vec<num_complex::Complex64> = $bits;
                f(self)
                    .iter()
                    .map(|a| (a.re.to_bits(), a.im.to_bits()))
                    .collect()
            }
        }
    };
}

engine!(StateVector, StateVector::zero(2).unwrap(), |s| s
    .amplitudes()
    .to_vec());
engine!(DensityMatrix, DensityMatrix::zero(2).unwrap(), |s| s
    .matrix()
    .to_vec());
engine!(MpsState, MpsState::zero(2), |s| s.amplitudes().unwrap());
engine!(StabilizerState, StabilizerState::zero(2), |s| s
    .amplitudes()
    .unwrap());

fn check<E: Engine>() {
    let c = circuit();
    for noise in [None, Some(noise())] {
        let noise = noise.as_ref();
        for seed in 0..16 {
            // A zero register and the initial values: exactly `run_circuit`.
            let (mut a, mut b) = (E::fresh(), E::fresh());
            let (mut ra, mut rb) = (SeededRng::new(seed), SeededRng::new(seed));
            let want = a.plain(&c, noise, &mut ra).unwrap();
            let (mut clbits, mut values) = (vec![false; 2], vec![0]);
            b.carrying(&c, noise, &mut rb, &mut clbits, &mut values)
                .unwrap();
            assert_eq!(clbits, want);
            assert_eq!(values, [1]);
            assert_eq!(a.bits(), b.bits());
            assert_eq!(ra.next_f64(), rb.next_f64(), "the same draws were taken");

            // A carried register and value: `n` goes 2 -> 3 and flips q1; the
            // carried `c1` is not measured and keeps its value.
            let mut s = E::fresh();
            let (mut clbits, mut values) = (vec![false, true], vec![2]);
            s.carrying(
                &c,
                None,
                &mut SeededRng::new(seed),
                &mut clbits,
                &mut values,
            )
            .unwrap();
            assert_eq!(clbits, [true, true]);
            assert_eq!(values, [3]);
        }
    }
    // Checks before anything runs or draws.
    for noise in [None, Some(noise())] {
        let noise = noise.as_ref();
        let bad: [(Vec<bool>, Vec<u64>, SimError); 3] = [
            (vec![false], vec![0], SimError::ClassicalStateMismatch),
            (vec![false; 2], vec![], SimError::ClassicalStateMismatch),
            (
                vec![false; 2],
                vec![4],
                SimError::ValueOutOfRange { value: 4, ty: U2 },
            ),
        ];
        for (mut clbits, mut values, error) in bad {
            let mut s = E::fresh();
            let before = (s.clone().bits(), clbits.clone(), values.clone());
            let mut rng = SeededRng::new(1);
            assert_eq!(
                s.carrying(&c, noise, &mut rng, &mut clbits, &mut values),
                Err(error)
            );
            assert_eq!((s.bits(), clbits, values), before);
            assert_eq!(
                rng.next_f64(),
                SeededRng::new(1).next_f64(),
                "nothing was drawn"
            );
        }
    }
}

#[test]
fn state_vector_carrying_entries() {
    check::<StateVector>();
}

#[test]
fn density_matrix_carrying_entries() {
    check::<DensityMatrix>();
}

#[test]
fn mps_carrying_entries() {
    check::<MpsState>();
}

#[test]
fn stabilizer_carrying_entries() {
    check::<StabilizerState>();
}
