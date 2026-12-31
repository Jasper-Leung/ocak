//! The layers of the flow matching with 8-bit matrices. Same formulas as in `flow`, but the values of a step lie side by
//! side, and each thread takes its steps through as many operations as it can before it has to wait for the others.

use super::flow::{ada, Ada, State, D, HEADS, LANES, TAIL};
use super::int8::{Bytes, Matrix};
use super::ops::{activate_row, Act, HD, ROWS};
use crate::audio::conformer::f32s;
use crate::audio::conv::Grid;
use crate::audio::encoder::has_avx2;
use crate::exec::EngineError;
use crate::text_encoder::Norm;
use ocak_gguf::GgufFile;
use rayon::prelude::*;

const TAPS: usize = 3;
/// Steps that a convolution looks back.
const BACK: usize = TAPS - 1;

pub(super) struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    q_norm: Norm,
    k_norm: Norm,
    out: Matrix,
    c1: Matrix,
    c_norm: Norm,
    c2: Matrix,
    up: Matrix,
    down: Matrix,
    ada: Vec<[Ada; 3]>,
}

/// Buffers of a task.
#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    wide: Vec<f32>,
    bytes: Option<(Bytes, Bytes)>,
    at: Vec<usize>,
}

impl Scratch {
    /// Room for `n` steps.
    fn fit(&mut self, n: usize) {
        if self.at.len() != n {
            self.a.resize(n * D, 0.0);
            self.b.resize(n * D, 0.0);
            self.wide.resize(n * 4 * D, 0.0);
            self.bytes = Some((Bytes::new(D, n), Bytes::new(4 * D, n)));
            self.at = (0..n).collect();
        }
    }
}

#[inline(always)]
fn norm_any(x: &[f32], n: &Norm, y: &mut [f32]) {
    const W: usize = 16;
    let k = 1.0 / x.len() as f32;
    let sum = |f: &dyn Fn(f32) -> f32| {
        let mut acc = [0f32; W];
        for x in x.chunks_exact(W) {
            for (a, v) in acc.iter_mut().zip(x) {
                *a += f(*v);
            }
        }
        acc.iter().sum::<f32>()
    };
    let mean = sum(&|v| v) * k;
    let var = sum(&|v| (v - mean) * (v - mean)) * k;
    let s = 1.0 / (var + n.eps).sqrt();
    for (((y, x), w), b) in y.iter_mut().zip(x).zip(&n.w).zip(&n.b) {
        *y = (x - mean) * s * w + b;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn norm_avx2(x: &[f32], n: &Norm, y: &mut [f32]) {
    norm_any(x, n, y);
}

/// Layer norm of every vector as long as the norm, a multiple of 16.
fn norm_rows(avx2: bool, x: &[f32], n: &Norm, y: &mut [f32]) {
    let d = n.w.len();
    for (x, y) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // Safety: the caller asked `has_avx2`.
            unsafe { norm_avx2(x, n, y) };
            continue;
        }
        norm_any(x, n, y);
    }
    let _ = avx2;
}

fn norm_in_place(avx2: bool, x: &mut [f32], n: &Norm) {
    let d = n.w.len();
    let mut y = [0f32; D];
    for x in x.chunks_exact_mut(d) {
        norm_rows(avx2, x, n, &mut y[..d]);
        x.copy_from_slice(&y[..d]);
    }
}

fn add_gated(x: &mut [f32], y: &[f32], gate: &[f32]) {
    for (x, y) in x.chunks_exact_mut(D).zip(y.chunks_exact(D)) {
        for ((x, y), g) in x.iter_mut().zip(y).zip(gate) {
            *x += g * y;
        }
    }
}

/// Which vectors the taps of a convolution read for step `s`, when those before each lane's first follow all steps.
fn taps(s: usize, n: usize) -> [usize; TAPS] {
    let (lane, i) = (s / n, s % n);
    std::array::from_fn(|k| {
        if i + k >= BACK {
            s + k - BACK
        } else {
            LANES * n + lane * BACK + i + k
        }
    })
}

/// Puts the steps before each lane behind the vectors of `b`, and keeps the last ones of `y` for the next piece.
fn turn_over(y: &[f32], n: usize, b: &mut Bytes, ends: [&mut Grid; LANES]) {
    for (lane, e) in ends.into_iter().enumerate() {
        let mut all = vec![0f32; BACK * D];
        for (t, r) in all.chunks_exact_mut(D).enumerate() {
            r.iter_mut().enumerate().for_each(|(c, v)| *v = e.x[c * BACK + t]);
        }
        b.set(LANES * n + lane * BACK, &all);
        all.extend_from_slice(&y[(lane * n + n.saturating_sub(BACK)) * D..(lane + 1) * n * D]);
        *e = Grid::from_steps(&all[all.len() - BACK * D..], D);
    }
}

impl Layer {
    pub fn load(g: &GgufFile, i: usize, times: &Grid) -> Result<Self, EngineError> {
        Self::make(
            &|name, len| f32s(g, &format!("estimator.blocks.{i}.{name}"), len),
            ada(g, i, times)?,
        )
    }

    /// `of(name, length)` gives the weights.
    fn make(of: &dyn Fn(&str, usize) -> Result<Vec<f32>, EngineError>, ada: Vec<[Ada; 3]>) -> Result<Self, EngineError> {
        let norm = |s: &str, d| {
            Ok::<_, EngineError>(Norm {
                w: of(&format!("{s}.weight"), d)?,
                b: of(&format!("{s}.bias"), d)?,
                eps: 1e-5,
            })
        };
        let matrix = |s: &str, inp: usize, out: usize, taps: usize| {
            let w = of(&format!("{s}.weight"), taps * inp * out)?;
            Ok::<_, EngineError>(Matrix::new(&w, &of(&format!("{s}.bias"), out)?, out, inp, taps))
        };
        Ok(Self {
            q: matrix("attn.to_q", D, D, 1)?,
            k: matrix("attn.to_k", D, D, 1)?,
            v: matrix("attn.to_v", D, D, 1)?,
            q_norm: norm("attn.q_norm", HD)?,
            k_norm: norm("attn.k_norm", HD)?,
            out: matrix("attn.proj", D, D, 1)?,
            c1: matrix("conv.block.1", D, D, TAPS)?,
            c_norm: norm("conv.block.3", D)?,
            c2: matrix("conv.block.6", D, D, TAPS)?,
            up: matrix("mlp.fc1", D, 4 * D, 1)?,
            down: matrix("mlp.fc2", 4 * D, D, 1)?,
            ada,
        })
    }

    /// Queries, keys and values of some steps.
    fn ask(&self, avx2: bool, step: usize, x: &[f32], [q, k, v]: [&mut [f32]; 3], s: &mut Scratch) {
        norm_rows(avx2, x, &self.ada[step][0].norm, &mut s.a);
        let b = &mut s.bytes.as_mut().unwrap().0;
        b.set(0, &s.a);
        self.q.run(b, &s.at, q);
        self.k.run(b, &s.at, k);
        self.v.run(b, &s.at, v);
        norm_in_place(avx2, q, &self.q_norm);
        norm_in_place(avx2, k, &self.k_norm);
    }

    /// The feed-forward network.
    fn feed(&self, avx2: bool, step: usize, x: &mut [f32], s: &mut Scratch) {
        let ada = &self.ada[step][2];
        norm_rows(avx2, x, &ada.norm, &mut s.a);
        let (b, wide) = s.bytes.as_mut().unwrap();
        b.set(0, &s.a);
        self.up.run(b, &s.at, &mut s.wide);
        activate_row(avx2, &mut s.wide, Act::Gelu);
        wide.set(0, &s.wide);
        self.down.run(wide, &s.at, &mut s.b);
        add_gated(x, &s.b, &ada.gate);
    }
}

/// All layers in one step of the flow, `x` is `[step][channel]` with both lanes.
pub(super) fn run(layers: &[Layer], x: &mut [f32], step: usize, state: &mut State, prompt: usize) {
    let avx2 = has_avx2();
    let all = x.len() / D;
    let n = all / LANES;
    let per = all.div_ceil(2 * rayon::current_num_threads()).max(1);
    let new = || vec![0f32; all * D];
    let (mut q, mut k, mut v, mut y) = (new(), new(), new(), new());
    let mut bytes = Bytes::new(D, all + LANES * BACK);
    let mut sums = vec![[0f32; HD]; all * HEADS];

    let size = per * D;
    let ask = |l: &Layer, x: &[f32], out: [&mut [f32]; 3], s: &mut Scratch| {
        s.fit(x.len() / D);
        l.ask(avx2, step, x, out, s);
    };
    x.par_chunks(size)
        .zip(q.par_chunks_mut(size))
        .zip(k.par_chunks_mut(size))
        .zip(v.par_chunks_mut(size))
        .for_each_init(Scratch::default, |s, (((x, q), k), v)| ask(&layers[0], x, [q, k, v], s));
    for (i, l) in layers.iter().enumerate() {
        let at = (step * layers.len() + i) * LANES;
        let past = &mut state.past[at * HEADS..][..LANES * HEADS];
        past.par_iter_mut().enumerate().for_each(|(i, p)| {
            let from = i / HEADS * n;
            p.append_steps(&k[from * D..][..n * D], &v[from * D..][..n * D], i % HEADS);
            p.move_to_front(n);
        });
        sums.par_chunks_mut(n)
            .enumerate()
            .flat_map(|(i, s)| s.par_chunks_mut(2 * ROWS).enumerate().map(move |(j, s)| (i, 2 * ROWS * j, s)))
            .for_each_init(Vec::new, |scores, (i, first, sums)| {
                let (h, from) = (i % HEADS, i / HEADS * n + first);
                for (j, sums) in sums.chunks_mut(ROWS).enumerate() {
                    let ask = |t: usize| &q[(from + j * ROWS + t) * D + h * HD..][..HD];
                    let some: [[f32; HD]; ROWS] = std::array::from_fn(|t| ask(t.min(sums.len() - 1)).try_into().unwrap());
                    past[i].look(avx2, &some[..sums.len()], scores, sums, |_, _| {});
                }
            });
        past.par_iter_mut().for_each(|p| p.trim(prompt, TAIL));

        let ada = &l.ada[step];
        x.par_chunks_mut(size)
            .zip(y.par_chunks_mut(size))
            .zip(bytes.rows(all, per))
            .enumerate()
            .for_each_init(Scratch::default, |s, (j, ((x, y), mut b))| {
                s.fit(x.len() / D);
                for (t, a) in s.a.chunks_exact_mut(D).enumerate() {
                    let t = j * per + t;
                    for (h, a) in a.chunks_exact_mut(HD).enumerate() {
                        a.copy_from_slice(&sums[(t / n * HEADS + h) * n + t % n]);
                    }
                }
                let some = &mut s.bytes.as_mut().unwrap().0;
                some.set(0, &s.a);
                l.out.run(some, &s.at, &mut s.b);
                add_gated(x, &s.b, &ada[0].gate);
                norm_rows(avx2, x, &ada[1].norm, y);
                b.set(y);
            });
        let [a, b] = &mut state.ends[at..][..LANES] else {
            unreachable!("two lanes")
        };
        turn_over(&y, n, &mut bytes, [&mut a.0, &mut b.0]);
        let near = |j: usize, len: usize| -> Vec<usize> { (j * per..j * per + len / D).flat_map(|s| taps(s, n)).collect() };
        // The second convolution reads other vectors than this one, so they get their own place.
        let mut second = Bytes::new(D, all + LANES * BACK);
        y.par_chunks_mut(size)
            .zip(second.rows(all, per))
            .enumerate()
            .for_each(|(j, (y, mut b))| {
                l.c1.run(&bytes, &near(j, y.len()), y);
                norm_in_place(avx2, y, &l.c_norm);
                activate_row(avx2, y, Act::Mish);
                b.set(y);
            });
        turn_over(&y, n, &mut second, [&mut a.1, &mut b.1]);
        x.par_chunks_mut(size)
            .zip(q.par_chunks_mut(size))
            .zip(k.par_chunks_mut(size))
            .zip(v.par_chunks_mut(size))
            .enumerate()
            .for_each_init(Scratch::default, |s, (j, (((x, q), k), v))| {
                s.fit(x.len() / D);
                l.c2.run(&second, &near(j, x.len()), &mut s.b);
                add_gated(x, &s.b, &ada[1].gate);
                l.feed(avx2, step, x, s);
                if let Some(next) = layers.get(i + 1) {
                    ask(next, x, [q, k, v], s);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::super::flow;
    use super::*;

    fn some(n: usize, seed: u32, size: f32) -> Vec<f32> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..n).map(|_| size * (next() + next() + next())).collect()
    }

    /// Made-up layers in 8 bits against the same in floats, for pieces of all kinds of lengths; the number of threads
    /// changes nothing.
    #[test]
    fn layers_are_near_the_float_ones() {
        const LAYERS: usize = 2;
        let of = |i: usize| {
            move |name: &str, len: usize| -> Result<Vec<f32>, EngineError> {
                let seed = name.bytes().fold(i as u32 + 7, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
                Ok(some(len, seed, if name.ends_with("norm.weight") { 1.0 } else { 0.03 }))
            }
        };
        let ada = |i: u32| -> Vec<[Ada; 3]> {
            let one = |j: u32| Ada {
                norm: Norm {
                    w: some(D, 100 + i * 10 + j, 0.3).iter().map(|v| v + 1.0).collect(),
                    b: some(D, 200 + i * 10 + j, 0.1),
                    eps: 1e-6,
                },
                gate: some(D, 300 + i * 10 + j, 0.5),
            };
            vec![[one(0), one(1), one(2)]]
        };
        let fast: Vec<Layer> = (0..LAYERS).map(|i| Layer::make(&of(i), ada(i as u32)).unwrap()).collect();
        let plain: Vec<flow::Layer> = (0..LAYERS).map(|i| flow::Layer::make(&of(i), ada(i as u32)).unwrap()).collect();
        let start = || {
            let slots = LAYERS * LANES;
            State {
                past: (0..slots * HEADS)
                    .map(|i| super::super::ops::Past::from_file(&some(20 * 2 * HD, i as u32, 1.0)))
                    .collect(),
                ends: (0..slots as u32)
                    .map(|i| {
                        let g = |s| Grid::from_steps(&some(BACK * D, s, 1.0), D);
                        (g(i), g(i + 50))
                    })
                    .collect(),
            }
        };
        let speak = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut s = start();
            let pieces = [1usize, 7, 2, 50, 60, 23, 3];
            let out: Vec<Vec<f32>> = pieces
                .iter()
                .map(|n| {
                    let mut x = some(LANES * n * D, *n as u32, 1.0);
                    pool.install(|| run(&fast, &mut x, 0, &mut s, 20));
                    x
                })
                .collect();
            (out, s)
        };
        let (ours, end) = speak(3);
        for threads in [1, 5, 8] {
            assert!(speak(threads).0 == ours, "{threads} threads");
        }
        let mut s = start();
        for y in &ours {
            let n = y.len() / D / LANES;
            let mut x = Grid::from_steps(&some(LANES * n * D, n as u32, 1.0), D);
            for (i, l) in plain.iter().enumerate() {
                let at = i * LANES;
                l.run(
                    &mut x,
                    0,
                    &mut s.past[at * HEADS..][..LANES * HEADS],
                    &mut s.ends[at..][..LANES],
                    20,
                );
            }
            let x = super::super::ops::steps(&x);
            let off: f32 = x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum();
            let all: f32 = x.iter().map(|a| a * a).sum();
            assert!((off / all).sqrt() < 0.02, "{n} steps: {}", (off / all).sqrt());
        }
        assert_eq!(end.len(), s.len());
    }
}
