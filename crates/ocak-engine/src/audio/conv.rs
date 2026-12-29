//! One-dimensional convolutions on the CPU for vocoders: long signals with many channels, stored one channel after the
//! other. Matrix products are convolutions with one tap.

use rayon::prelude::*;

/// Channels of a signal: `ch` rows of `len` values.
#[derive(Clone, Default)]
pub(crate) struct Grid {
    pub ch: usize,
    pub len: usize,
    pub x: Vec<f32>,
}

impl Grid {
    pub fn new(ch: usize, len: usize) -> Self {
        Self {
            ch,
            len,
            x: vec![0.0; ch * len],
        }
    }

    /// From one row per step.
    pub fn from_steps(x: &[f32], ch: usize) -> Self {
        let len = x.len() / ch;
        let mut g = Self::new(ch, len);
        for (t, row) in x.chunks_exact(ch).enumerate() {
            for (c, v) in row.iter().enumerate() {
                g.x[c * len + t] = *v;
            }
        }
        g
    }

    pub fn row(&self, c: usize) -> &[f32] {
        &self.x[c * self.len..][..self.len]
    }

    #[cfg(test)]
    pub fn row_mut(&mut self, c: usize) -> &mut [f32] {
        &mut self.x[c * self.len..][..self.len]
    }

    /// Adds the channels of `b`.
    pub fn push(&mut self, b: &Grid) {
        assert_eq!(self.len, b.len);
        self.x.extend_from_slice(&b.x);
        self.ch += b.ch;
    }

    pub fn each_row(&mut self, f: impl Fn(usize, &mut [f32]) + Sync) {
        let len = self.len.max(1);
        self.x.par_chunks_mut(len).enumerate().for_each(|(c, r)| f(c, r));
    }

    pub fn add(&mut self, b: &Grid) {
        assert_eq!((self.ch, self.len), (b.ch, b.len));
        self.each_row(|c, r| r.iter_mut().zip(b.row(c)).for_each(|(a, b)| *a += b));
    }

    pub fn scale(&mut self, s: f32) {
        self.each_row(|_, r| r.iter_mut().for_each(|v| *v *= s));
    }

    pub fn leaky_relu(&mut self, slope: f32) {
        self.each_row(|_, r| r.iter_mut().for_each(|v| *v = if *v < 0.0 { *v * slope } else { *v }));
    }

    /// Every step repeated by its count.
    pub fn repeat(&self, counts: &[usize]) -> Grid {
        assert_eq!(counts.len(), self.len);
        let mut g = Grid::new(self.ch, counts.iter().sum());
        g.each_row(|c, r| {
            let mut at = 0;
            for (v, n) in self.row(c).iter().zip(counts) {
                r[at..at + n].fill(*v);
                at += n;
            }
        });
        g
    }
}

/// Output channels computed together, and steps of each.
const OUT: usize = 6;
const STEPS: usize = 16;
/// Steps per task: with 128 channels their input fits the L2 cache.
const BLOCK: usize = 15 * STEPS;
/// Terms summed in one go: their weights and one tile of their input fit the L1 cache.
const TERMS: usize = 256;

/// Weights of a convolution, ordered for the kernel.
pub(crate) struct Conv {
    pub inp: usize,
    pub out: usize,
    pub taps: usize,
    /// `[out / 6][inp * taps][6]`.
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv {
    /// `w(out, inp, tap)`.
    pub fn from_fn(out: usize, inp: usize, taps: usize, bias: Vec<f32>, w: impl Fn(usize, usize, usize) -> f32) -> Self {
        let terms = inp * taps;
        let mut p = vec![0.0; out.div_ceil(OUT) * terms * OUT];
        for o in 0..out {
            for i in 0..inp {
                for k in 0..taps {
                    p[(o / OUT * terms + i * taps + k) * OUT + o % OUT] = w(o, i, k);
                }
            }
        }
        assert!(bias.is_empty() || bias.len() == out);
        Self {
            inp,
            out,
            taps,
            w: p,
            bias,
        }
    }

    /// From weights as PyTorch stores them, `[out][inp][taps]`.
    pub fn new(w: &[f32], bias: Vec<f32>, out: usize, inp: usize, taps: usize) -> Self {
        assert_eq!(w.len(), out * inp * taps);
        Self::from_fn(out, inp, taps, bias, |o, i, k| w[(o * inp + i) * taps + k])
    }

    pub fn run(&self, x: &Grid, pad: usize, dilation: usize) -> Grid {
        assert_eq!(x.ch, self.inp);
        let reach = (self.taps - 1) * dilation;
        let len = (x.len + 2 * pad).saturating_sub(reach);
        // The kernel makes at least STEPS steps.
        let wide = len.max(STEPS) + reach;
        if wide == x.len {
            return self.sum_terms(&x.x, x.len, self.taps, dilation, len);
        }
        let mut p = vec![0f32; x.ch * wide];
        p.par_chunks_mut(wide).enumerate().for_each(|(c, r)| {
            let n = x.len.min(wide - pad.min(wide));
            r[pad..pad + n].copy_from_slice(&x.row(c)[..n]);
        });
        self.sum_terms(&p, wide, self.taps, dilation, len)
    }

    /// With a stride: the inputs of the taps become channels.
    pub fn run_strided(&self, x: &Grid, stride: usize, pad: usize) -> Grid {
        assert_eq!(x.ch, self.inp);
        let len = (x.len + 2 * pad).checked_sub(self.taps).map_or(0, |n| n / stride + 1);
        let wide = len.max(STEPS);
        let mut g = vec![0f32; self.inp * self.taps * wide];
        g.par_chunks_mut(wide).enumerate().for_each(|(j, r)| {
            let (row, k) = (x.row(j / self.taps), j % self.taps);
            for (t, v) in r[..len].iter_mut().enumerate() {
                *v = (t * stride + k).checked_sub(pad).and_then(|i| row.get(i)).copied().unwrap_or(0.0);
            }
        });
        self.sum_terms(&g, wide, 1, 1, len)
    }

    /// `y[o][t] = bias[o] + sum_ik w[o][i][k] * x[i * row + k * dilation + t]`; the rows of `x` hold at least STEPS such steps.
    fn sum_terms(&self, x: &[f32], row: usize, taps: usize, dilation: usize, len: usize) -> Grid {
        let wide = len.max(STEPS);
        let rows = self.out.next_multiple_of(OUT);
        let terms = self.inp * self.taps;
        let reach = (taps - 1) * dilation;
        // What the kernel relies on.
        assert!(wide + reach <= row && x.len().is_multiple_of(row) && x.len() / row * taps == terms && self.w.len() == rows * terms);
        let mut y = vec![0f32; rows * wide];
        struct Out(*mut f32);
        // Tasks write to separate steps and channels.
        unsafe impl Sync for Out {}
        let out = Out(y.as_mut_ptr());
        let blocks = (wide / BLOCK).max(1);
        let groups = rows / OUT;
        // Channels are split too when there are few steps.
        let per = if blocks >= 2 * rayon::current_num_threads() {
            groups
        } else {
            groups.div_ceil(12).min(16)
        }
        .max(1);
        let parts = groups.div_ceil(per);
        (0..blocks * parts).into_par_iter().for_each(|job| {
            let out = &out;
            let (b, p) = (job / parts, job % parts);
            let from = b * BLOCK;
            let to = if b + 1 == blocks { wide } else { from + BLOCK };
            let near = to - from + reach;
            // The last tile overlaps the one before it.
            let tiles: Vec<usize> = (from..to).step_by(STEPS).map(|t| t.min(to - STEPS)).collect();
            let mut block = Vec::new();
            for first in (0..terms).step_by(TERMS) {
                let some = first..(first + TERMS).min(terms);
                // The input side by side: long rows are a memory page or more apart. With one tap, tile after tile.
                block.clear();
                let (starts, tile): (Vec<usize>, usize) = if taps == 1 {
                    for t in &tiles {
                        for j in some.clone() {
                            block.extend_from_slice(&x[j * row + t..][..STEPS]);
                        }
                    }
                    ((0..some.len()).map(|j| j * STEPS).collect(), some.len() * STEPS)
                } else {
                    let rows = some.start / taps..some.end.div_ceil(taps);
                    for i in rows.clone() {
                        block.extend_from_slice(&x[i * row + from..][..near]);
                    }
                    let at = |j: usize| (j / taps - rows.start) * near + j % taps * dilation;
                    (some.clone().map(at).collect(), 0)
                };
                for g in p * per..((p + 1) * per).min(groups) {
                    let w = &self.w[(g * terms + some.start) * OUT..][..some.len() * OUT];
                    for (i, t) in tiles.iter().enumerate() {
                        let x = if taps == 1 { i * tile } else { t - from };
                        let y = unsafe { out.0.add(g * OUT * wide + t) };
                        let done = from + i * STEPS - t;
                        if done == 0 {
                            unsafe { kernel(w, block.as_ptr().add(x), &starts, y, wide, first > 0) };
                            continue;
                        }
                        // The steps that the tile before made must not get their terms twice.
                        let mut own = [0f32; OUT * STEPS];
                        unsafe { kernel(w, block.as_ptr().add(x), &starts, own.as_mut_ptr(), STEPS, false) };
                        for (o, r) in own.chunks_exact(STEPS).enumerate() {
                            for (s, v) in r.iter().enumerate().skip(done) {
                                unsafe { *y.add(o * wide + s) += v };
                            }
                        }
                    }
                }
            }
        });
        if wide != len {
            for c in 0..self.out {
                y.copy_within(c * wide..c * wide + len, c * len);
            }
        }
        y.truncate(self.out * len);
        let mut g = Grid { ch: self.out, len, x: y };
        if !self.bias.is_empty() {
            g.each_row(|c, r| r.iter_mut().for_each(|v| *v += self.bias[c]));
        }
        g
    }
}

/// `y[o * row + t] = sum_j w[j][o] * x[starts[j] + t]` for 6 channels and 16 steps; `more`: on top of what `y` holds.
unsafe fn kernel(w: &[f32], x: *const f32, starts: &[usize], y: *mut f32, row: usize, more: bool) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return kernel_avx2(w, x, starts, y, row, more);
    }
    let mut acc = [[0f32; STEPS]; OUT];
    if more {
        for (o, a) in acc.iter_mut().enumerate() {
            std::ptr::copy_nonoverlapping(y.add(o * row), a.as_mut_ptr(), STEPS);
        }
    }
    for (w, &s) in w.chunks_exact(OUT).zip(starts) {
        let x = std::slice::from_raw_parts(x.add(s), STEPS);
        for (a, w) in acc.iter_mut().zip(w) {
            for (a, x) in a.iter_mut().zip(x) {
                *a += w * x;
            }
        }
    }
    for (o, a) in acc.iter().enumerate() {
        std::ptr::copy_nonoverlapping(a.as_ptr(), y.add(o * row), STEPS);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2(w: &[f32], x: *const f32, starts: &[usize], y: *mut f32, row: usize, more: bool) {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 2 * OUT];
    if more {
        for o in 0..OUT {
            for j in 0..2 {
                acc[2 * o + j] = _mm256_loadu_ps(y.add(o * row + 8 * j));
            }
        }
    }
    let mut w = w.as_ptr();
    for &s in starts {
        let x = x.add(s);
        let v = [_mm256_loadu_ps(x), _mm256_loadu_ps(x.add(8))];
        for o in 0..OUT {
            let k = _mm256_broadcast_ss(&*w.add(o));
            for j in 0..2 {
                acc[2 * o + j] = _mm256_fmadd_ps(k, v[j], acc[2 * o + j]);
            }
        }
        w = w.add(OUT);
    }
    for o in 0..OUT {
        for j in 0..2 {
            _mm256_storeu_ps(y.add(o * row + 8 * j), acc[2 * o + j]);
        }
    }
}

/// Instance norm of a row, then `* (1 + scale) + shift`.
pub(crate) fn ada_norm(r: &mut [f32], scale: f32, shift: f32) {
    let n = r.len().max(1) as f64;
    let mean = (r.chunks(4096).map(|c| sum(c, |v| v) as f64).sum::<f64>() / n) as f32;
    let var = r.chunks(4096).map(|c| sum(c, |v| (v - mean) * (v - mean)) as f64).sum::<f64>() / n;
    let k = (1.0 + scale) * (1.0 / (var + 1e-5).sqrt()) as f32;
    r.iter_mut().for_each(|v| *v = (*v - mean) * k + shift);
}

#[inline(always)]
fn sum(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut acc = [0f32; 16];
    let c = x.chunks_exact(16);
    let rest: f32 = c.remainder().iter().map(|v| f(*v)).sum();
    for c in c {
        for (a, v) in acc.iter_mut().zip(c) {
            *a += f(*v);
        }
    }
    acc.iter().sum::<f32>() + rest
}

/// The snake activation `x + sin^2(a x) / a`.
pub(crate) fn snake(r: &mut [f32], a: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { snake_avx2(r, a) };
    }
    snake_any(r, a);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn snake_avx2(r: &mut [f32], a: f32) {
    snake_any(r, a);
}

#[inline(always)]
fn snake_any(r: &mut [f32], a: f32) {
    use std::f32::consts::{FRAC_1_PI, PI};
    // The part of pi that f32 cannot hold.
    const PI_LOW: f32 = -8.742_278e-8;
    let inv = 1.0 / a;
    for v in r {
        let y = *v * a;
        // Half turns only change the sign of the sine, which the square drops.
        let n = (y * FRAC_1_PI).round_ties_even();
        let z = (y - n * PI) - n * PI_LOW;
        let q = z * z;
        let s = z * (1.0 + q * (-1.0 / 6.0 + q * (1.0 / 120.0 + q * (-1.0 / 5040.0 + q * (1.0 / 362_880.0 - q / 39_916_800.0)))));
        *v += s * s * inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * k).sin()).collect()
    }

    fn slow(w: &[f32], b: &[f32], x: &Grid, (out, taps): (usize, usize), stride: usize, pad: usize, dil: usize) -> Grid {
        let len = (x.len + 2 * pad - (taps - 1) * dil - 1) / stride + 1;
        let mut y = Grid::new(out, len);
        for o in 0..out {
            for t in 0..len {
                let mut s = b[o];
                for i in 0..x.ch {
                    for k in 0..taps {
                        let at = (t * stride + k * dil).wrapping_sub(pad);
                        s += w[(o * x.ch + i) * taps + k] * x.row(i).get(at).copied().unwrap_or(0.0);
                    }
                }
                y.row_mut(o)[t] = s;
            }
        }
        y
    }

    #[test]
    fn convolutions_match_the_definition() {
        for (inp, out, taps, len, pad, dil) in [
            (3, 5, 3, 700, 1, 1),
            (8, 4, 7, 25, 9, 3),
            (2, 9, 11, 3, 5, 1),
            (5, 70, 1, 500, 0, 1),
            (1, 1, 5, 24, 0, 1),
            (600, 7, 1, 261, 0, 1),
            (300, 7, 3, 253, 2, 2),
        ] {
            let x = Grid {
                ch: inp,
                len,
                x: wave(inp * len, 0.37),
            };
            let (w, b) = (wave(inp * out * taps, 1.3), wave(out, 0.7));
            let c = Conv::new(&w, b.clone(), out, inp, taps);
            let close = |a: &Grid, b: &Grid| {
                assert_eq!((a.ch, a.len), (b.ch, b.len));
                assert!(a.x.iter().zip(&b.x).all(|(a, b)| (a - b).abs() < 1e-3));
            };
            close(&c.run(&x, pad, dil), &slow(&w, &b, &x, (out, taps), 1, pad, dil));
            if len > 2 * taps {
                close(&c.run_strided(&x, 3, pad), &slow(&w, &b, &x, (out, taps), 3, pad, 1));
            }
        }
    }

    #[test]
    fn snake_matches_the_sine() {
        let x: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.013).collect();
        for a in [0.3f32, 1.0, 4.5] {
            let mut y = x.clone();
            snake(&mut y, a);
            for (x, y) in x.iter().zip(&y) {
                let want = *x as f64 + ((*x * a) as f64).sin().powi(2) / a as f64;
                assert!((want - *y as f64).abs() < 1e-5, "{x} {a}: {y} {want}");
            }
        }
    }

    #[test]
    fn ada_norm_gives_the_asked_mean_and_spread() {
        let mut x = wave(10_001, 0.01);
        ada_norm(&mut x, 1.0, 3.0);
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
        assert!((mean - 3.0).abs() < 1e-3 && (var - 4.0).abs() < 1e-2, "{mean} {var}");
    }
}
