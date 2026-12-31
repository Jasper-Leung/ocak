//! Products of 8-bit matrices with 8-bit vectors, many steps at once. The weights are ordered so that no sums across a
//! register are needed, and scaled so that the products of four weights fit 16 bits together: a CPU with AVX2 but without
//! VNNI then multiplies three times for 64 weights, instead of four times as with Q8_0 blocks. Eight weights together were
//! not faster in practice, and the scales that they need made the largest error four times as large.

use crate::audio::encoder::has_avx2;
use rayon::prelude::*;

/// Inputs with a common scale, and outputs side by side in memory.
const BLOCK: usize = 64;
const OUT: usize = 8;
/// Steps that the kernel takes together.
const STEPS: usize = 6;
/// Inputs side by side of each output, registers of weights in a block, and registers whose products are added in 16 bits.
const PAIRS: usize = 4;
const REGS: usize = BLOCK / PAIRS;
const RUN: usize = 2;
/// Inputs are stored as `value + 128`, 1 to 255.
const ZERO: i32 = 128;
/// Largest sum of the positive, or of the negative weights that meet in a 16-bit number.
const FULL: i32 = i16::MAX as i32 / 255;

/// The weights of 8 outputs for 64 inputs.
#[derive(Clone)]
#[repr(C, align(32))]
struct Part {
    /// What `ZERO` adds to each sum.
    zero: [i32; OUT],
    scale: [f32; OUT],
    /// `[four inputs][output][input]`.
    w: [[i8; OUT * PAIRS]; REGS],
}

/// A matrix with a bias, or a convolution over the last steps: then the inputs of its taps follow one another.
pub(super) struct Matrix {
    pub inp: usize,
    pub out: usize,
    pub taps: usize,
    /// `[out / 8][tap][inp / 64]`.
    parts: Vec<Part>,
    bias: Vec<[f32; OUT]>,
}

/// Vectors in 8 bits.
#[derive(Default)]
pub(super) struct Bytes {
    inp: usize,
    q: Vec<u8>,
    /// Scale of each block.
    d: Vec<f32>,
}

/// One vector of `Bytes`, to be written.
pub(super) struct ByteRow<'a>(&'a mut [u8], &'a mut [f32]);

impl Part {
    /// `w(output, input)`.
    fn new(w: impl Fn(usize, usize) -> f32) -> Self {
        let mut p = Self {
            zero: [0; OUT],
            scale: [0.0; OUT],
            w: [[0; OUT * PAIRS]; REGS],
        };
        for o in 0..OUT {
            let row: [f32; BLOCK] = std::array::from_fn(|i| w(o, i));
            // Inputs 0 and 1 of four are added in one 16-bit number, 2 and 3 in another.
            let fullest = |row: &[f32; BLOCK]| {
                let mut most = 0f32;
                for run in row.chunks_exact(RUN * PAIRS) {
                    for half in 0..2 {
                        let some = || run.iter().enumerate().filter(move |(i, _)| i % PAIRS / 2 == half).map(|(_, v)| *v);
                        most = most.max(some().map(|v| v.max(0.0)).sum()).max(some().map(|v| -v.min(0.0)).sum());
                    }
                }
                most
            };
            let largest = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let mut scale = (largest / 127.0).max(fullest(&row) / FULL as f32);
            let mut q = [0f32; BLOCK];
            while scale > 0.0 && scale.is_finite() {
                q = row.map(|v| (v / scale).round_ties_even());
                // Rounding can make a sum a little too large.
                if fullest(&q) <= FULL as f32 && q.iter().all(|v| v.abs() <= 127.0) {
                    break;
                }
                scale *= 1.005;
            }
            p.scale[o] = scale;
            for (i, v) in q.iter().enumerate() {
                p.w[i / PAIRS][o * PAIRS + i % PAIRS] = *v as i8;
                p.zero[o] += *v as i32 * ZERO;
            }
        }
        p
    }
}

impl Matrix {
    /// From weights as PyTorch stores them, `[out][inp][taps]`; `inp` is a multiple of 64.
    pub fn new(w: &[f32], bias: &[f32], out: usize, inp: usize, taps: usize) -> Self {
        assert!(w.len() == out * inp * taps && bias.len() == out && inp.is_multiple_of(BLOCK) && inp * taps > 0);
        let blocks = inp / BLOCK;
        let parts = (0..out.div_ceil(OUT) * taps * blocks)
            .into_par_iter()
            .map(|p| {
                let (group, tap, block) = (p / (taps * blocks), p / blocks % taps, p % blocks);
                Part::new(|o, i| {
                    let o = group * OUT + o;
                    if o < out {
                        w[(o * inp + block * BLOCK + i) * taps + tap]
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let bias = bias
            .chunks(OUT)
            .map(|b| std::array::from_fn(|i| b.get(i).copied().unwrap_or(0.0)))
            .collect();
        Self {
            inp,
            out,
            taps,
            parts,
            bias,
        }
    }

    /// Products with some steps of `x`, `[step][out]`. `at` says which vector of `x` each step has for each tap, `[step][tap]`.
    pub fn run(&self, x: &Bytes, at: &[usize], y: &mut [f32]) {
        let steps = at.len() / self.taps;
        // What the kernel relies on.
        assert!(x.inp == self.inp && at.len() == steps * self.taps && y.len() == steps * self.out);
        assert!(at
            .iter()
            .all(|a| (a + 1) * x.inp <= x.q.len() && (a + 1) * (x.inp / BLOCK) <= x.d.len()));
        let avx2 = has_avx2();
        let per = self.taps * self.inp / BLOCK;
        for first in (0..steps).step_by(STEPS) {
            let n = (steps - first).min(STEPS);
            let at = &at[first * self.taps..][..n * self.taps];
            for (g, bias) in self.bias.iter().enumerate() {
                let parts = &self.parts[g * per..][..per];
                let mut sums = [[0f32; OUT]; STEPS];
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // Safety: `has_avx2` checked what the kernel needs, and the lengths are checked above.
                    unsafe {
                        match n {
                            6 => kernel_avx2::<6>(parts, x, at, bias, &mut sums),
                            5 => kernel_avx2::<5>(parts, x, at, bias, &mut sums),
                            4 => kernel_avx2::<4>(parts, x, at, bias, &mut sums),
                            3 => kernel_avx2::<3>(parts, x, at, bias, &mut sums),
                            2 => kernel_avx2::<2>(parts, x, at, bias, &mut sums),
                            _ => kernel_avx2::<1>(parts, x, at, bias, &mut sums),
                        }
                    }
                } else {
                    kernel(parts, x, at, bias, &mut sums[..n]);
                }
                #[cfg(not(target_arch = "x86_64"))]
                kernel(parts, x, at, bias, &mut sums[..n]);
                let (from, len) = (g * OUT, (self.out - g * OUT).min(OUT));
                for (t, s) in sums[..n].iter().enumerate() {
                    y[(first + t) * self.out + from..][..len].copy_from_slice(&s[..len]);
                }
            }
        }
        let _ = avx2;
    }
}

/// `sums[step][output]` of up to 6 steps.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
fn kernel(parts: &[Part], x: &Bytes, at: &[usize], bias: &[f32; OUT], sums: &mut [[f32; OUT]]) {
    let (blocks, taps) = (x.inp / BLOCK, at.len() / sums.len());
    for (sums, at) in sums.iter_mut().zip(at.chunks_exact(taps)) {
        *sums = *bias;
        for (j, p) in parts.iter().enumerate() {
            let (row, b) = (at[j / blocks], j % blocks);
            let q = &x.q[row * x.inp + b * BLOCK..][..BLOCK];
            let d = x.d[row * blocks + b];
            for (o, s) in sums.iter_mut().enumerate() {
                let sum: i32 = q
                    .iter()
                    .enumerate()
                    .map(|(i, q)| *q as i32 * p.w[i / PAIRS][o * PAIRS + i % PAIRS] as i32)
                    .sum();
                *s += (sum - p.zero[o]) as f32 * (p.scale[o] * d);
            }
        }
    }
}

/// The same with N steps. `x` has to hold the vectors `at`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2<const N: usize>(parts: &[Part], x: &Bytes, at: &[usize], bias: &[f32; OUT], sums: &mut [[f32; OUT]; STEPS]) {
    use std::arch::x86_64::*;
    let (blocks, taps) = (x.inp / BLOCK, at.len() / N);
    let ones = _mm256_set1_epi16(1);
    let mut all = [_mm256_loadu_ps(bias.as_ptr()); N];
    for (tap, parts) in parts.chunks_exact(blocks).enumerate() {
        let q: [*const u8; N] = std::array::from_fn(|t| x.q.as_ptr().add(at[t * taps + tap] * x.inp));
        let d: [*const f32; N] = std::array::from_fn(|t| x.d.as_ptr().add(at[t * taps + tap] * blocks));
        for (b, p) in parts.iter().enumerate() {
            let mut sum = [_mm256_setzero_si256(); N];
            for r in 0..REGS / RUN {
                let mut near = [_mm256_setzero_si256(); N];
                for i in r * RUN..(r + 1) * RUN {
                    let w = _mm256_load_si256(p.w.as_ptr().add(i) as *const __m256i);
                    for t in 0..N {
                        let v = _mm256_set1_epi32((q[t].add(b * BLOCK + i * PAIRS) as *const i32).read_unaligned());
                        near[t] = _mm256_add_epi16(near[t], _mm256_maddubs_epi16(v, w));
                    }
                }
                for t in 0..N {
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(near[t], ones));
                }
            }
            let zero = _mm256_load_si256(p.zero.as_ptr() as *const __m256i);
            let scale = _mm256_load_ps(p.scale.as_ptr());
            for t in 0..N {
                let s = _mm256_cvtepi32_ps(_mm256_sub_epi32(sum[t], zero));
                all[t] = _mm256_fmadd_ps(s, _mm256_mul_ps(scale, _mm256_broadcast_ss(&*d[t].add(b))), all[t]);
            }
        }
    }
    for (s, a) in sums.iter_mut().zip(all) {
        _mm256_storeu_ps(s.as_mut_ptr(), a);
    }
}

impl Bytes {
    /// Room for `n` vectors of `inp` values, a multiple of 64.
    pub fn new(inp: usize, n: usize) -> Self {
        assert!(inp.is_multiple_of(BLOCK) && inp > 0);
        Self {
            inp,
            q: vec![ZERO as u8; inp * n],
            d: vec![0.0; inp / BLOCK * n],
        }
    }

    /// The first `all` vectors, `n` at a time, to be written side by side.
    pub fn rows(&mut self, all: usize, n: usize) -> impl IndexedParallelIterator<Item = ByteRow<'_>> {
        let k = self.inp / BLOCK;
        self.q[..all * self.inp]
            .par_chunks_mut(n * self.inp)
            .zip(self.d[..all * k].par_chunks_mut(n * k))
            .map(|(q, d)| ByteRow(q, d))
    }

    /// Writes the vectors from `at` on.
    pub fn set(&mut self, at: usize, x: &[f32]) {
        let k = self.inp / BLOCK;
        ByteRow(&mut self.q[at * self.inp..][..x.len()], &mut self.d[at * k..][..x.len() / BLOCK]).set(x);
    }
}

#[inline(always)]
fn to_bytes(x: &[f32], q: &mut [u8], d: &mut [f32]) {
    for ((x, q), d) in x.chunks_exact(BLOCK).zip(q.chunks_exact_mut(BLOCK)).zip(d) {
        let mut most = [0f32; 8];
        for x in x.chunks_exact(8) {
            for (m, v) in most.iter_mut().zip(x) {
                *m = if v.abs() > *m { v.abs() } else { *m };
            }
        }
        let most = most.iter().fold(0f32, |a, b| a.max(*b));
        let k = if most > 0.0 { 127.0 / most } else { 0.0 };
        *d = most / 127.0;
        for (q, v) in q.iter_mut().zip(x) {
            // Rounds by dropping the bits after the point; the sum is a number between 1 and 255.
            *q = (v * k + (ZERO as f32 + 0.5)) as i32 as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn to_bytes_avx2(x: &[f32], q: &mut [u8], d: &mut [f32]) {
    to_bytes(x, q, d);
}

impl ByteRow<'_> {
    pub fn set(&mut self, x: &[f32]) {
        assert!(x.len() == self.0.len() && x.len() == self.1.len() * BLOCK);
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // Safety: just checked.
            return unsafe { to_bytes_avx2(x, self.0, self.1) };
        }
        to_bytes(x, self.0, self.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn odd(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (s >> 8) as f32 / (1 << 23) as f32 - 1.0;
                v * v * v
            })
            .collect()
    }

    /// Convolutions and matrices of odd sizes, near the exact product, and the same with and without AVX2.
    #[test]
    fn products_are_near_the_exact_ones() {
        for (inp, out, taps, steps) in [(64, 8, 1, 1), (128, 20, 3, 13), (512, 80, 1, 6), (320, 9, 2, 5)] {
            let (w, bias) = (odd(inp * out * taps, 1), odd(out, 2));
            let m = Matrix::new(&w, &bias, out, inp, taps);
            let n = steps + taps - 1;
            let x = odd(inp * n, 3);
            let mut b = Bytes::new(inp, n);
            b.set(0, &x);
            let at: Vec<usize> = (0..steps).flat_map(|s| s..s + taps).collect();
            let mut y = vec![0f32; steps * out];
            m.run(&b, &at, &mut y);
            let (mut off, mut size) = (0f32, 0f32);
            for s in 0..steps {
                for o in 0..out {
                    let mut want = bias[o];
                    for t in 0..taps {
                        for i in 0..inp {
                            want += w[(o * inp + i) * taps + t] * x[(s + t) * inp + i];
                        }
                    }
                    off += (want - y[s * out + o]).powi(2);
                    size += want * want;
                }
            }
            assert!((off / size).sqrt() < 0.04, "{inp} {out}: {}", (off / size).sqrt());
            let per = taps * inp / BLOCK;
            for s in 0..steps {
                for (g, bias) in m.bias.iter().enumerate() {
                    let mut sums = [[0f32; OUT]];
                    kernel(&m.parts[g * per..][..per], &b, &at[s * taps..][..taps], bias, &mut sums);
                    for (o, v) in sums[0].iter().enumerate().take(out - (g * OUT).min(out)) {
                        assert!((v - y[s * out + g * OUT + o]).abs() < 1e-4);
                    }
                }
            }
        }
    }

    /// The largest weights and inputs that there are: nothing may run over.
    #[test]
    fn full_scale_fits() {
        for sign in [1.0f32, -1.0] {
            for alternate in [false, true] {
                let w: Vec<f32> = (0..64 * 8).map(|i| if alternate && i % 2 == 1 { -sign } else { sign }).collect();
                let m = Matrix::new(&w, &[0.0; 8], 8, 64, 1);
                for x in [1.0f32, -1.0] {
                    let x: Vec<f32> = w[..64].iter().map(|w| w * x).collect();
                    let mut b = Bytes::new(64, 1);
                    b.set(0, &x);
                    let mut y = [0f32; 8];
                    m.run(&b, &[0], &mut y);
                    let want: f32 = w.iter().zip(&x).map(|(w, x)| w * x).sum();
                    assert!(y.iter().all(|y| (y - want).abs() < 0.5), "{y:?} {want}");
                }
            }
        }
        // Zeros, and values that are not numbers, do no harm.
        for v in [0.0, f32::NAN, f32::INFINITY] {
            let m = Matrix::new(&[v; 512], &[1.0; 8], 8, 64, 1);
            let mut b = Bytes::new(64, 1);
            b.set(0, &[v; 64]);
            m.run(&b, &[0], &mut [0f32; 8]);
        }
    }
}
