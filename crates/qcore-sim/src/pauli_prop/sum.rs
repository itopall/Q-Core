//! A weighted sum of distinct Pauli strings that rotates in place.
//!
//! Strings are spread over [`SHARDS`] hash tables by a hash that is linear over XOR:
//! `hash(P ⊕ G) = hash(P) ⊕ hash(G)`. So the partner `iGP` of every string of shard `s` is
//! in shard `s ⊕ shard(G)`, the shards pair up, and pairs can run on different threads
//! without sharing anything. The number of shards is fixed, so the thread count changes
//! neither the arithmetic nor its order.

use super::{Pauli, PauliPropagationOptions, Rotation};
use crate::rng::SeededRng;
use rayon::prelude::*;

const SHARD_BITS: u32 = 6;
const SHARDS: usize = 1 << SHARD_BITS;
/// Sums of at least this many strings use threads.
const PARALLEL_MIN_TERMS: usize = 1 << 13;

/// Histogram bins of [`bin`]: four per power of two.
const BINS: usize = 1 << 13;

/// A bin number that grows with the magnitude `c ≥ 0`: its exponent and two more bits.
fn bin(c: f64) -> usize {
    (c.to_bits() >> 50) as usize
}

#[derive(Clone, Copy)]
struct Term<const W: usize> {
    x: [u64; W],
    z: [u64; W],
    hash: u64,
    /// 0 for a dropped string, which keeps its place until the shard is compacted.
    coeff: f64,
}

fn shard_of(hash: u64) -> usize {
    (hash >> (64 - SHARD_BITS)) as usize
}

/// Whether `t` has an X or Y on a qubit of `closed`, where nothing can remove it any more:
/// its value on |0…0⟩ will be 0.
fn is_dead<const W: usize>(t: &Term<W>, closed: &[u64; W]) -> bool {
    t.x.iter().zip(closed).any(|(x, closed)| x & closed != 0)
}

/// A rotation's generator in fixed-width form, and what the rotation drops.
struct Generator<const W: usize> {
    x: [u64; W],
    z: [u64; W],
    hash: u64,
    ys: u32,
    cos: f64,
    /// `sin θ`, negated for a negative generator.
    sin: f64,
    min_coeff: f64,
    /// The closed qubits after this rotation.
    closed: [u64; W],
}

impl<const W: usize> Generator<W> {
    fn anticommutes(&self, t: &Term<W>) -> bool {
        let mut parity = 0;
        for w in 0..W {
            parity ^= (self.x[w] & t.z[w]) ^ (self.z[w] & t.x[w]);
        }
        parity.count_ones() % 2 == 1
    }

    /// For a `t = P` that anticommutes with `G`: the masks of `Q = ± iGP` and `± sin θ`
    /// with the sign that makes `P → cos θ P + (± sin θ) Q`; then `Q → cos θ Q − (± sin θ) P`.
    fn partner(&self, t: &Term<W>) -> (Term<W>, f64) {
        let mut q = Term {
            x: [0; W],
            z: [0; W],
            hash: self.hash ^ t.hash,
            coeff: 0.0,
        };
        // i^(1 + |Y(G)| + |Y(P)| − |Y(Q)| + 2 |z_G ∧ x_P|), as `Pauli::product`.
        let mut power = 1 + self.ys;
        for w in 0..W {
            q.x[w] = self.x[w] ^ t.x[w];
            q.z[w] = self.z[w] ^ t.z[w];
            power = power
                .wrapping_add((t.x[w] & t.z[w]).count_ones())
                .wrapping_add(2 * (self.z[w] & t.x[w]).count_ones())
                .wrapping_sub((q.x[w] & q.z[w]).count_ones());
        }
        let sin = if power & 2 == 0 { self.sin } else { -self.sin };
        (q, sin)
    }

    /// Whether the new string `q` is worth keeping: a dead one goes at no cost, a small one
    /// is dropped.
    fn keeps(&self, q: &Term<W>, dropped: &mut Dropped) -> bool {
        !is_dead(q, &self.closed) && dropped.cut(q.coeff, self.min_coeff) != 0.0
    }
}

/// What a rotation dropped: `Σ |c|` and how many strings.
#[derive(Clone, Copy, Default)]
struct Dropped {
    norm: f64,
    count: u64,
}

impl Dropped {
    fn merge(&mut self, other: Dropped) {
        self.norm += other.norm;
        self.count += other.count;
    }

    /// `c`, or 0 when it is below `min_coeff`.
    fn cut(&mut self, c: f64, min_coeff: f64) -> f64 {
        if c.abs() >= min_coeff || c == 0.0 {
            return c;
        }
        self.norm += c.abs();
        self.count += 1;
        0.0
    }
}

#[derive(Default)]
struct Shard<const W: usize> {
    terms: Vec<Term<W>>,
    /// Open addressing with linear probing: 0 is empty, otherwise the low half of the hash
    /// (to pass over other strings without reading them) and the term's index plus one.
    slots: Vec<u64>,
    /// Terms with a non-zero coefficient.
    live: usize,
}

impl<const W: usize> Shard<W> {
    fn start(&self, hash: u64) -> usize {
        // The shard number took the top bits; the multiplication brings all bits into play.
        (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (self.slots.len() - 1)
    }

    fn find(&self, t: &Term<W>) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let mut s = self.start(t.hash);
        loop {
            let slot = self.slots[s];
            if slot == 0 {
                return None;
            }
            if slot >> 32 == t.hash & 0xFFFF_FFFF {
                let i = (slot & 0xFFFF_FFFF) as usize - 1;
                if self.terms[i].x == t.x && self.terms[i].z == t.z {
                    return Some(i);
                }
            }
            s = (s + 1) & (self.slots.len() - 1);
        }
    }

    fn link(&mut self, i: usize) {
        let hash = self.terms[i].hash;
        let mut s = self.start(hash);
        while self.slots[s] != 0 {
            s = (s + 1) & (self.slots.len() - 1);
        }
        let place = u32::try_from(i + 1).expect("a shard's strings do not outgrow 2^32");
        self.slots[s] = hash << 32 | u64::from(place);
    }

    /// Appends a string that is not in the shard.
    fn insert(&mut self, t: Term<W>) {
        self.terms.push(t);
        self.live += 1;
        if self.terms.len() * 3 > self.slots.len() * 2 {
            self.rebuild((self.slots.len() * 2).max(16));
        } else {
            self.link(self.terms.len() - 1);
        }
    }

    fn rebuild(&mut self, slots: usize) {
        self.slots.clear();
        self.slots.resize(slots, 0);
        for i in 0..self.terms.len() {
            self.link(i);
        }
    }

    fn set(&mut self, i: usize, coeff: f64) {
        let old = std::mem::replace(&mut self.terms[i].coeff, coeff);
        self.live = self.live + usize::from(coeff != 0.0) - usize::from(old != 0.0);
    }

    /// Removes the strings that can only give 0.
    fn sweep(&mut self, closed: &[u64; W]) {
        for i in 0..self.terms.len() {
            if self.terms[i].coeff != 0.0 && is_dead(&self.terms[i], closed) {
                self.set(i, 0.0);
            }
        }
        self.compact();
    }

    /// `|c|` of every string.
    fn magnitudes(&self) -> impl Iterator<Item = f64> + '_ {
        let all = self.terms.iter().map(|t| t.coeff.abs());
        all.filter(|&c| c != 0.0)
    }

    /// Drops every string with `|c| < limit` and the first `ties` with `|c| == limit`.
    fn drop_up_to(&mut self, limit: f64, mut ties: usize) -> Dropped {
        let mut dropped = Dropped::default();
        for i in 0..self.terms.len() {
            let c = self.terms[i].coeff.abs();
            if c == 0.0 || c > limit || (c == limit && ties == 0) {
                continue;
            }
            ties -= usize::from(c == limit);
            dropped.merge(Dropped { norm: c, count: 1 });
            self.set(i, 0.0);
        }
        self.compact();
        dropped
    }

    /// Removes dropped strings once they are more than half of the shard.
    fn compact(&mut self) {
        if self.terms.len() > 32 && self.live * 2 < self.terms.len() {
            self.terms.retain(|t| t.coeff != 0.0);
            let slots = (self.terms.len() * 2).next_power_of_two().max(16);
            self.rebuild(slots);
        }
    }
}

/// Rotates every pair whose two strings both hash to `a`.
fn rotate_within<const W: usize>(a: &mut Shard<W>, g: &Generator<W>) -> Dropped {
    let mut dropped = Dropped::default();
    // Strings appended below are partners that are already rotated.
    for i in 0..a.terms.len() {
        let p = a.terms[i];
        if !g.anticommutes(&p) {
            continue;
        }
        let (mut q, sin) = g.partner(&p);
        match a.find(&q) {
            // The pair was rotated when the loop was at `j`.
            Some(j) if j < i => {}
            Some(j) => {
                let cq = a.terms[j].coeff;
                a.set(i, dropped.cut(g.cos * p.coeff - sin * cq, g.min_coeff));
                a.set(j, dropped.cut(g.cos * cq + sin * p.coeff, g.min_coeff));
            }
            None if p.coeff == 0.0 => {}
            None => {
                a.set(i, dropped.cut(g.cos * p.coeff, g.min_coeff));
                q.coeff = sin * p.coeff;
                if g.keeps(&q, &mut dropped) {
                    a.insert(q);
                }
            }
        }
    }
    a.compact();
    dropped
}

/// Rotates every pair with one string in `a` and the other in `b`.
fn rotate_between<const W: usize>(a: &mut Shard<W>, b: &mut Shard<W>, g: &Generator<W>) -> Dropped {
    let mut dropped = Dropped::default();
    let mut done = vec![false; b.terms.len()];
    for i in 0..a.terms.len() {
        let p = a.terms[i];
        if !g.anticommutes(&p) {
            continue;
        }
        let (mut q, sin) = g.partner(&p);
        if let Some(j) = b.find(&q) {
            done[j] = true;
            let cq = b.terms[j].coeff;
            a.set(i, dropped.cut(g.cos * p.coeff - sin * cq, g.min_coeff));
            b.set(j, dropped.cut(g.cos * cq + sin * p.coeff, g.min_coeff));
        } else if p.coeff != 0.0 {
            a.set(i, dropped.cut(g.cos * p.coeff, g.min_coeff));
            q.coeff = sin * p.coeff;
            if g.keeps(&q, &mut dropped) {
                b.insert(q);
            }
        }
    }
    // What is left in `b` has no partner in `a`.
    for (i, done) in done.into_iter().enumerate() {
        let p = b.terms[i];
        if done || p.coeff == 0.0 || !g.anticommutes(&p) {
            continue;
        }
        let (mut q, sin) = g.partner(&p);
        b.set(i, dropped.cut(g.cos * p.coeff, g.min_coeff));
        q.coeff = sin * p.coeff;
        if g.keeps(&q, &mut dropped) {
            a.insert(q);
        }
    }
    a.compact();
    b.compact();
    dropped
}

pub(super) struct PauliSum<const W: usize> {
    shards: Vec<Shard<W>>,
    /// One random word per X bit and per Z bit; a string's hash is the XOR of its bits'.
    words: Vec<u64>,
    options: PauliPropagationOptions,
    dropped: Dropped,
    /// Qubits on which no rotation still to come has an X or Y.
    closed: [u64; W],
}

impl<const W: usize> PauliSum<W> {
    pub(super) fn new(options: PauliPropagationOptions) -> Self {
        // A fixed seed: the hash decides the order of the sums, so it must not vary.
        let mut rng = SeededRng::new(0x5051_434F_5245);
        Self {
            shards: (0..SHARDS)
                .map(|_| Shard {
                    terms: Vec::new(),
                    slots: Vec::new(),
                    live: 0,
                })
                .collect(),
            words: (0..128 * W).map(|_| rng.next_u64()).collect(),
            options,
            dropped: Dropped::default(),
            closed: [0; W],
        }
    }

    fn term(&self, p: &Pauli) -> Term<W> {
        let mut t = Term {
            x: [0; W],
            z: [0; W],
            hash: 0,
            coeff: 0.0,
        };
        t.x[..p.x.len()].copy_from_slice(&p.x);
        t.z[..p.z.len()].copy_from_slice(&p.z);
        for (w, mut bits) in t.x.iter().chain(&t.z).copied().enumerate() {
            while bits != 0 {
                t.hash ^= self.words[64 * w + bits.trailing_zeros() as usize];
                bits &= bits - 1;
            }
        }
        t
    }

    /// Adds `c · p`, merging it with an equal string.
    pub(super) fn add(&mut self, p: &Pauli, c: f64) {
        let mut t = self.term(p);
        let c = if p.negative { -c } else { c };
        let shard = &mut self.shards[shard_of(t.hash)];
        if let Some(i) = shard.find(&t) {
            shard.set(i, shard.terms[i].coeff + c);
        } else if c != 0.0 {
            t.coeff = c;
            shard.insert(t);
        }
    }

    /// The number of strings.
    pub(super) fn len(&self) -> usize {
        self.shards.iter().map(|s| s.live).sum()
    }

    fn terms(&self) -> impl Iterator<Item = &Term<W>> {
        self.shards.iter().flat_map(|s| &s.terms)
    }

    /// `Σ |c|`.
    pub(super) fn norm(&self) -> f64 {
        self.terms().fold(0.0, |a, t| a + t.coeff.abs())
    }

    /// `Σ |c|` and the number of the strings dropped so far.
    pub(super) fn dropped(&self) -> (f64, u64) {
        (self.dropped.norm, self.dropped.count)
    }

    /// `Σ c`: once every qubit is closed only strings of I and Z are left, and each has the
    /// value 1 on |0…0⟩.
    pub(super) fn total(&self) -> f64 {
        debug_assert!(self.terms().all(|t| t.coeff == 0.0 || t.x == [0; W]));
        // An empty `sum()` is −0.
        self.terms().map(|t| t.coeff).fold(0.0, |a, c| a + c)
    }

    /// Marks `qubits` as ones on which no later rotation has an X or Y, and removes the
    /// strings that have one there.
    pub(super) fn close(&mut self, qubits: &[u64]) {
        if qubits.iter().all(|&w| w == 0) {
            return;
        }
        for (closed, w) in self.closed.iter_mut().zip(qubits) {
            *closed |= w;
        }
        let closed = self.closed;
        if self.len() >= PARALLEL_MIN_TERMS {
            self.shards.par_iter_mut().for_each(|s| s.sweep(&closed));
        } else {
            self.shards.iter_mut().for_each(|s| s.sweep(&closed));
        }
    }

    /// Conjugates the sum by `r`: `O → R† O R`. No later rotation has an X or Y on `closing`.
    pub(super) fn rotate(&mut self, r: &Rotation, closing: &[u64]) {
        let t = self.term(&r.generator);
        let mut closed = self.closed;
        for (closed, w) in closed.iter_mut().zip(closing) {
            *closed |= w;
        }
        let g = Generator {
            x: t.x,
            z: t.z,
            hash: t.hash,
            ys: super::overlap(&t.x, &t.z),
            cos: r.cos,
            sin: if r.generator.negative { -r.sin } else { r.sin },
            min_coeff: self.options.min_coeff,
            closed,
        };
        let flip = shard_of(g.hash);
        let parallel = self.len() >= PARALLEL_MIN_TERMS;

        let mut shards: Vec<Option<&mut Shard<W>>> = self.shards.iter_mut().map(Some).collect();
        let mut pairs = Vec::with_capacity(SHARDS);
        for s in 0..SHARDS {
            if s <= s ^ flip {
                let a = shards[s].take().expect("each shard is in one pair");
                pairs.push((a, shards[s ^ flip].take()));
            }
        }
        let rotate = |(a, b): (&mut Shard<W>, Option<&mut Shard<W>>)| match b {
            Some(b) => rotate_between(a, b, &g),
            None => rotate_within(a, &g),
        };
        let dropped: Vec<Dropped> = if parallel {
            pairs.into_par_iter().map(rotate).collect()
        } else {
            pairs.into_iter().map(rotate).collect()
        };
        for d in dropped {
            self.dropped.merge(d);
        }
        self.close(closing);
        self.enforce_max_terms();
    }

    /// Drops the smallest coefficients beyond `max_terms`; equal ones go in shard order.
    ///
    /// The limit is the `excess`-th smallest magnitude. In a large sum a histogram finds the
    /// bin it is in, so only that bin's values need selecting.
    fn enforce_max_terms(&mut self) {
        let len = self.len();
        let Some(excess) = len
            .checked_sub(self.options.max_terms)
            .filter(|&excess| excess > 0)
        else {
            return;
        };
        let (limit_bin, below) = if len < PARALLEL_MIN_TERMS {
            (None, 0)
        } else {
            let (bin, below) = self.bin_of_rank(excess);
            (Some(bin), below)
        };
        let in_bin: Vec<Vec<f64>> = self
            .shards
            .par_iter()
            .map(|s| {
                let here = |&c: &f64| limit_bin.is_none_or(|b| bin(c) == b);
                s.magnitudes().filter(here).collect()
            })
            .collect();
        let mut values = in_bin.concat();
        let rank = excess - below;
        let (_, &mut limit, _) = values.select_nth_unstable_by(rank - 1, f64::total_cmp);
        let mut ties = rank - values[..rank].iter().filter(|&&c| c < limit).count();
        let ties: Vec<usize> = in_bin
            .iter()
            .map(|shard| {
                let here = shard.iter().filter(|&&c| c == limit).count().min(ties);
                ties -= here;
                here
            })
            .collect();
        let dropped: Vec<Dropped> = self
            .shards
            .par_iter_mut()
            .zip(ties)
            .map(|(shard, ties)| shard.drop_up_to(limit, ties))
            .collect();
        for d in dropped {
            self.dropped.merge(d);
        }
    }

    /// The bin of the `rank`-th smallest magnitude, and how many are in lower bins.
    fn bin_of_rank(&self, rank: usize) -> (usize, usize) {
        let histograms: Vec<Vec<usize>> = self
            .shards
            .par_iter()
            .map(|shard| {
                let mut counts = vec![0; BINS];
                for c in shard.magnitudes() {
                    counts[bin(c)] += 1;
                }
                counts
            })
            .collect();
        let (mut limit_bin, mut below) = (0, 0);
        loop {
            let count: usize = histograms.iter().map(|h| h[limit_bin]).sum();
            if below + count >= rank {
                return (limit_bin, below);
            }
            below += count;
            limit_bin += 1;
        }
    }
}
