//! Small parts shared by the stages: convolutions that remember the end of the last piece, activations, attention over
//! remembered keys and values.

use super::bad;
use crate::audio::conformer::f32s;
use crate::audio::conv::{Conv, Grid};
use crate::audio::encoder::{exp_scaled, has_avx2};
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use rayon::prelude::*;

/// A convolution (PyTorch layout) with a bias and `taps` taps; one tap is a matrix product.
pub(super) fn conv(g: &GgufFile, name: &str, inp: usize, out: usize, taps: usize) -> Result<Conv, EngineError> {
    let w = f32s(g, &format!("{name}.weight"), taps * inp * out)?;
    Ok(Conv::new(&w, f32s(g, &format!("{name}.bias"), out)?, out, inp, taps))
}

pub(super) fn linear(g: &GgufFile, name: &str, inp: usize, out: usize) -> Result<Conv, EngineError> {
    conv(g, name, inp, out, 1)
}

/// `b` after `a` in time.
pub(super) fn join(a: &Grid, b: &Grid) -> Grid {
    assert_eq!(a.ch, b.ch);
    let mut y = Grid::new(a.ch, a.len + b.len);
    y.each_row(|c, r| {
        r[..a.len].copy_from_slice(a.row(c));
        r[a.len..].copy_from_slice(b.row(c));
    });
    y
}

/// Steps `from..to`.
pub(super) fn part(x: &Grid, from: usize, to: usize) -> Grid {
    let mut y = Grid::new(x.ch, to - from);
    y.each_row(|c, r| r.copy_from_slice(&x.row(c)[from..to]));
    y
}

/// The values of each step side by side, `[step][channel]`.
pub(super) fn steps(x: &Grid) -> Vec<f32> {
    let mut y = vec![0f32; x.x.len()];
    y.par_chunks_mut(x.ch).enumerate().for_each(|(t, r)| {
        for (c, v) in r.iter_mut().enumerate() {
            *v = x.x[c * x.len + t];
        }
    });
    y
}

/// What the convolutions of a stage keep between two pieces, in the order in which they run.
#[derive(Clone, Default)]
pub(super) struct Memory {
    all: Vec<Grid>,
    at: usize,
    /// Of parts that run side by side.
    children: Vec<Memory>,
    child: usize,
}

impl Memory {
    /// Before each piece.
    pub fn rewind(&mut self) {
        self.at = 0;
        self.child = 0;
        self.children.iter_mut().for_each(Memory::rewind);
    }

    /// Memories of the next `n` parts that run side by side.
    pub fn children(&mut self, n: usize) -> &mut [Memory] {
        if self.child == self.children.len() {
            self.children.extend(vec![Memory::default(); n]);
        }
        self.child += n;
        &mut self.children[self.child - n..self.child]
    }

    /// The next one; `len` zero steps when it is new.
    pub fn next(&mut self, ch: usize, len: usize) -> &mut Grid {
        if self.at == self.all.len() {
            self.all.push(Grid::new(ch, len));
        }
        self.at += 1;
        &mut self.all[self.at - 1]
    }
}

/// A convolution that sees only steps before: as many steps come out as go in, and pieces give what the whole gives.
pub(super) fn causal(c: &Conv, x: &Grid, dilation: usize, m: &mut Memory) -> Grid {
    let reach = (c.taps - 1) * dilation;
    let before = m.next(c.inp, reach);
    let x = join(before, x);
    *before = part(&x, x.len - reach, x.len);
    c.run(&x, 0, dilation)
}

/// `exp(x)` in a form the compiler vectorizes; relative error below 3e-7 for `|x| < 87`.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 87.0);
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (x - n * 0.693_359_4) + n * 2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r / 5040.0))))));
    p * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

#[derive(Clone, Copy)]
pub(super) enum Act {
    /// `x * sigmoid(x)`.
    Swish,
    /// GELU with `tanh`.
    Gelu,
    /// `x * tanh(ln(1 + exp(x)))`.
    Mish,
}

#[inline(always)]
fn activate_any(r: &mut [f32], act: Act) {
    match act {
        Act::Swish => r.iter_mut().for_each(|v| *v /= 1.0 + exp(-*v)),
        Act::Gelu => r.iter_mut().for_each(|v| {
            let y = std::f32::consts::FRAC_2_PI.sqrt() * (*v + 0.044715 * *v * *v * *v);
            *v /= 1.0 + exp(-2.0 * y);
        }),
        Act::Mish => r.iter_mut().for_each(|v| {
            let u = exp(v.min(30.0));
            let s = u * (u + 2.0);
            *v *= s / (s + 2.0);
        }),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn activate_avx2(r: &mut [f32], act: Act) {
    activate_any(r, act);
}

/// `avx2` comes from `has_avx2`.
pub(super) fn activate_row(avx2: bool, r: &mut [f32], act: Act) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // Safety: `has_avx2` checked what the function needs.
        return unsafe { activate_avx2(r, act) };
    }
    let _ = avx2;
    activate_any(r, act);
}

pub(super) fn activate(x: &mut Grid, act: Act) {
    let avx2 = has_avx2();
    x.each_row(|_, r| activate_row(avx2, r, act));
}

/// Channels of a head, keys side by side in memory, and queries that a kernel or a task takes.
pub(super) const HD: usize = 64;
pub(super) const HEADS: usize = 8;
const TILE: usize = 16;
pub(super) const ROWS: usize = 6;
const TASK: usize = 2 * ROWS;

/// Keys and values of one head that later pieces attend to. They stay in their slots, and the slots have no gaps; `order`
/// tells which slot holds which step.
#[derive(Clone)]
pub(super) struct Past {
    /// `[tile of slots][channel][slot]`.
    k: Vec<[f32; TILE]>,
    /// `[slot][channel]`.
    v: Vec<[f32; HD]>,
    order: Vec<usize>,
}

impl Past {
    /// From `[step][keys, then values]`.
    pub fn from_file(x: &[f32]) -> Self {
        let mut p = Self {
            k: Vec::new(),
            v: Vec::new(),
            order: Vec::new(),
        };
        for r in x.chunks_exact(2 * HD) {
            p.push(|c| r[c], |c| r[HD + c]);
        }
        p
    }

    pub fn len(&self) -> usize {
        self.v.len()
    }

    /// The slots, from the first step to the last.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    fn push(&mut self, k: impl Fn(usize) -> f32, v: impl Fn(usize) -> f32) {
        let slot = self.len();
        if slot / TILE * HD == self.k.len() {
            self.k.resize(self.k.len() + HD, [0.0; TILE]);
        }
        for (c, r) in self.k[slot / TILE * HD..].iter_mut().enumerate() {
            r[slot % TILE] = k(c);
        }
        self.v.push(std::array::from_fn(v));
        self.order.push(slot);
    }

    /// Appends head `h` of the steps `from..to` of keys and values `[channel][step]`.
    pub fn append(&mut self, k: &Grid, v: &Grid, h: usize, from: usize, to: usize) {
        for t in from..to {
            self.push(|c| k.x[(h * HD + c) * k.len + t], |c| v.x[(h * HD + c) * v.len + t]);
        }
    }

    /// Appends head `h` of steps `[step][channel]` of all heads.
    pub fn append_steps(&mut self, k: &[f32], v: &[f32], h: usize) {
        for (k, v) in k.chunks_exact(HEADS * HD).zip(v.chunks_exact(HEADS * HD)) {
            let (k, v) = (&k[h * HD..][..HD], &v[h * HD..][..HD]);
            self.push(|c| k[c], |c| v[c]);
        }
    }

    /// Attention of up to 6 queries over what is remembered. `add` changes the scores of a query before the softmax; it
    /// gets the number of the query, and the scores by slot. `avx2` comes from `has_avx2`.
    pub fn look(&self, avx2: bool, q: &[[f32; HD]], scores: &mut Vec<f32>, sums: &mut [[f32; HD]], mut add: impl FnMut(usize, &mut [f32])) {
        assert!(q.len() <= ROWS && sums.len() == q.len());
        let row = self.k.len() / HD * TILE;
        scores.resize(ROWS * row, 0.0);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // Safety: `has_avx2` checked what the function needs.
            unsafe { products_avx2(q, &self.k, scores, row) };
        } else {
            products::<false>(q, &self.k, scores, row);
        }
        #[cfg(not(target_arch = "x86_64"))]
        products::<false>(q, &self.k, scores, row);
        for (t, (sum, s)) in sums.iter_mut().zip(scores.chunks_exact_mut(row)).enumerate() {
            let s = &mut s[..self.len()];
            add(t, s);
            let all = 1.0 / exp_scaled(avx2, s, 1.0 / (HD as f32).sqrt());
            s.iter_mut().for_each(|v| *v *= all);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // Safety: as above.
                *sum = unsafe { weighted_avx2(s, &self.v) };
                continue;
            }
            *sum = weighted::<false>(s, &self.v);
        }
    }

    /// Puts the last `n` steps in front of the others.
    pub fn move_to_front(&mut self, n: usize) {
        self.order.rotate_right(n);
    }

    /// Forgets steps in the middle: the first `head` and the last `tail` stay.
    pub fn trim(&mut self, head: usize, tail: usize) {
        let n = self.len();
        if n <= head + tail {
            return;
        }
        let left = head + tail;
        let mut free: Vec<usize> = self.order.drain(head..n - tail).filter(|s| *s < left).collect();
        for slot in self.order.iter_mut().filter(|s| **s >= left) {
            // As many slots are free below as are in use above.
            let Some(to) = free.pop() else { break };
            for c in 0..HD {
                self.k[to / TILE * HD + c][to % TILE] = self.k[*slot / TILE * HD + c][*slot % TILE];
            }
            self.v[to] = self.v[*slot];
            *slot = to;
        }
        self.v.truncate(left);
        self.k.truncate(left.div_ceil(TILE) * HD);
    }
}

#[inline(always)]
fn add_product<const FMA: bool>(sum: f32, a: f32, b: f32) -> f32 {
    if FMA {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

/// Products of up to `ROWS` queries with all keys, `[query][slot]` with `row` slots per query.
#[inline(always)]
fn products<const FMA: bool>(q: &[[f32; HD]], k: &[[f32; TILE]], out: &mut [f32], row: usize) {
    for (t, k) in k.chunks_exact(HD).enumerate() {
        let mut acc = [[0f32; TILE]; ROWS];
        for (c, k) in k.iter().enumerate() {
            for (a, q) in acc.iter_mut().zip(q) {
                for (a, k) in a.iter_mut().zip(k) {
                    *a = add_product::<FMA>(*a, q[c], *k);
                }
            }
        }
        for (i, a) in acc.iter().enumerate().take(q.len()) {
            out[i * row + t * TILE..][..TILE].copy_from_slice(a);
        }
    }
}

/// Sum of the values with these weights.
#[inline(always)]
fn weighted<const FMA: bool>(w: &[f32], v: &[[f32; HD]]) -> [f32; HD] {
    let mut acc = [0f32; HD];
    for (w, v) in w.iter().zip(v) {
        for (a, v) in acc.iter_mut().zip(v) {
            *a = add_product::<FMA>(*a, *w, *v);
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn products_avx2(q: &[[f32; HD]], k: &[[f32; TILE]], out: &mut [f32], row: usize) {
    products::<true>(q, k, out, row);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn weighted_avx2(w: &[f32], v: &[[f32; HD]]) -> [f32; HD] {
    weighted::<true>(w, v)
}

/// Attention of the queries `q` `[head * channel][query]` over what the heads remember; the sums in the same layout.
/// `past` may hold several times the heads, for lanes that follow one another in `q`. `add` changes the scores of a
/// query before the softmax: it gets the index in `past`, the query, and the scores by slot.
pub(super) fn attend(q: &Grid, past: &[Past], add: impl Fn(usize, usize, &mut [f32]) + Sync) -> Grid {
    let heads = q.ch / HD;
    let n = q.len * heads / past.len();
    let avx2 = has_avx2();
    let mut sums = vec![[0f32; HD]; past.len() * n];
    sums.par_chunks_mut(n)
        .enumerate()
        .flat_map(|(i, s)| s.par_chunks_mut(TASK).enumerate().map(move |(j, s)| (i, j * TASK, s)))
        .for_each(|(i, first, sums)| {
            let (p, h, lane) = (&past[i], i % heads, i / heads);
            let mut scores = Vec::new();
            for (j, sums) in sums.chunks_mut(ROWS).enumerate() {
                let first = first + j * ROWS;
                let mut some = [[0f32; HD]; ROWS];
                for (t, r) in some.iter_mut().enumerate().take(sums.len()) {
                    for (c, v) in r.iter_mut().enumerate() {
                        *v = q.x[(h * HD + c) * q.len + lane * n + first + t];
                    }
                }
                p.look(avx2, &some[..sums.len()], &mut scores, sums, |t, s| add(i, first + t, s));
            }
        });
    let mut y = Grid::new(q.ch, q.len);
    y.each_row(|c, r| {
        for (lane, r) in r.chunks_exact_mut(n).enumerate() {
            let sums = &sums[(lane * heads + c / HD) * n..][..n];
            r.iter_mut().zip(sums).for_each(|(v, s)| *v = s[c % HD]);
        }
    });
    y
}

/// A setting of the file, or its usual value; an error when it is not a usable number.
pub(super) fn setting(g: &GgufFile, key: &str, usual: f32) -> Result<f32, EngineError> {
    let v = g.get_f64(key).map_or(usual, |v| v as f32);
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(bad(format!("odd {key}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(ch: usize, len: usize, k: f32) -> Grid {
        Grid {
            ch,
            len,
            x: (0..ch * len).map(|i| (i as f32 * k).sin()).collect(),
        }
    }

    #[test]
    fn pieces_give_what_the_whole_gives() {
        let c = Conv::new(&wave(1, 5 * 3 * 4, 1.3).x, vec![0.5, -0.5, 1.0, 0.0], 4, 3, 5);
        let x = wave(3, 100, 0.37);
        let whole = causal(&c, &x, 3, &mut Memory::default());
        assert_eq!(whole.len, 100);
        let (mut m, mut at) = (Memory::default(), 0);
        for n in [1, 2, 40, 7, 50] {
            m.rewind();
            let y = causal(&c, &part(&x, at, at + n), 3, &mut m);
            for ch in 0..4 {
                for (a, b) in y.row(ch).iter().zip(&whole.row(ch)[at..]) {
                    assert!((a - b).abs() < 1e-5);
                }
            }
            at += n;
        }
    }

    #[test]
    fn activations_match_their_formulas() {
        let x: Vec<f64> = (-3000..3000).map(|i| i as f64 * 0.013).collect();
        let check = |act: Act, f: &dyn Fn(f64) -> f64| {
            let mut g = Grid {
                ch: 1,
                len: x.len(),
                x: x.iter().map(|v| *v as f32).collect(),
            };
            activate(&mut g, act);
            for (x, y) in x.iter().zip(&g.x) {
                assert!((f(*x) - *y as f64).abs() < 1e-5 * (1.0 + x.abs()), "{x}: {y} {}", f(*x));
            }
        };
        check(Act::Swish, &|x| x / (1.0 + (-x).exp()));
        check(Act::Gelu, &|x| {
            0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
        });
        check(Act::Mish, &|x| x * x.exp().ln_1p().tanh());
    }

    /// Two heads and two lanes, against the formula, also after steps were forgotten.
    #[test]
    fn attention_matches_the_formula() {
        let (n, t) = (9, 45);
        let (q, k, v) = (wave(2 * HD, 2 * n, 0.7), wave(2 * HD, t, 0.31), wave(2 * HD, t, 0.11));
        let mut past: Vec<Past> = (0..4).map(|_| Past::from_file(&[])).collect();
        for (i, p) in past.iter_mut().enumerate() {
            p.append(&k, &v, i % 2, 0, 30);
            if i >= 2 {
                p.trim(4, 13);
            }
            p.append(&k, &v, i % 2, 30, t);
            assert_eq!(p.len(), if i < 2 { t } else { t - 13 });
        }
        let y = attend(&q, &past, |i, q, s| s[past[i].order()[0]] += q as f32);
        for i in 0..4 {
            let (h, lane) = (i % 2, i / 2);
            let steps: Vec<usize> = (0..t).filter(|t| lane == 0 || !(4..17).contains(t)).collect();
            for j in 0..n {
                let s: Vec<f32> = steps
                    .iter()
                    .map(|t| {
                        let p: f32 = (0..HD).map(|c| q.row(h * HD + c)[lane * n + j] * k.row(h * HD + c)[*t]).sum();
                        ((p + if *t == 0 { j as f32 } else { 0.0 }) / 8.0).exp()
                    })
                    .collect();
                let sum: f32 = s.iter().sum();
                for c in 0..HD {
                    let want: f32 = steps.iter().zip(&s).map(|(t, s)| s / sum * v.row(h * HD + c)[*t]).sum();
                    assert!((want - y.row(h * HD + c)[lane * n + j]).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn trimming_keeps_both_ends() {
        let step = |t: usize| (0..2 * HD).map(move |c| (t * 1000 + c) as f32);
        let mut p = Past::from_file(&(0..50).flat_map(step).collect::<Vec<_>>());
        let mut steps: Vec<usize> = (0..50).collect();
        for (head, tail) in [(30, 15), (20, 20), (20, 20), (3, 0), (0, 2)] {
            p.trim(head, tail);
            if steps.len() > head + tail {
                steps.drain(head..steps.len() - tail);
            }
            assert_eq!((p.len(), p.order().len()), (steps.len(), steps.len()));
            for (slot, t) in p.order().iter().zip(&steps) {
                assert_eq!(p.v[*slot][5], (t * 1000 + HD + 5) as f32);
                assert_eq!(p.k[slot / TILE * HD + 7][slot % TILE], (t * 1000 + 7) as f32);
            }
        }
    }
}
