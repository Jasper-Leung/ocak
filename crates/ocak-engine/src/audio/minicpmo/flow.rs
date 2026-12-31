//! Flow matching: turns noise into a spectrogram in a few steps, guided by the encoder's outline and the voice. A
//! transformer without positions (its convolutions tell the order) estimates the direction of each step twice, with the
//! guidance and without, and the difference is exaggerated.

use super::bad;
use super::flow8;
pub(super) use super::ops::HEADS;
use super::ops::{activate, attend, linear, Act, Past, HD};
use crate::audio::conformer::f32s;
use crate::audio::conv::{Conv, Grid};
use crate::exec::EngineError;
use crate::text_encoder::Norm;
use ocak_gguf::GgufFile;
use rayon::prelude::*;

pub(super) const MELS: usize = super::MELS;
pub(super) const D: usize = 512;
const LAYERS: usize = 16;
/// With and without guidance.
pub(super) const LANES: usize = 2;
const GUIDANCE: f32 = 0.7;
/// The last frames of the voice are never forgotten: so many.
pub(super) const TAIL: usize = 100;
/// Channels of the time signal.
const TIME: usize = 256;

/// Scale and shift of a norm, and what the result is multiplied by.
pub(super) struct Ada {
    pub norm: Norm,
    pub gate: Vec<f32>,
}

pub(super) struct Layer {
    q: Conv,
    k: Conv,
    v: Conv,
    q_norm: Norm,
    k_norm: Norm,
    out: Conv,
    c1: Conv,
    c_norm: Norm,
    c2: Conv,
    up: Conv,
    down: Conv,
    /// Of each step: before the attention, the convolutions and the feed-forward network.
    ada: Vec<[Ada; 3]>,
}

enum Layers {
    Float(Vec<Layer>),
    Int8(Vec<flow8::Layer>),
}

pub(super) struct Flow {
    entry: Conv,
    layers: Layers,
    /// Norm before the last matrix, of each step.
    norms: Vec<Norm>,
    out: Conv,
    /// Times of the steps, and the end.
    times: Vec<f32>,
    prompt: usize,
}

/// The transformer's keys, values and last inputs, for every step and layer and both lanes.
#[derive(Clone)]
pub(super) struct State {
    /// `[step][layer][lane][head]`.
    pub past: Vec<Past>,
    /// `[step][layer][lane]`: the last two inputs of the first and of the second convolution.
    pub ends: Vec<(Grid, Grid)>,
}

impl State {
    /// `cnn` is `[lane][step][layer][frame][channel]`, `att` `[lane][step][layer][head][frame][keys, values]`.
    pub fn from_file(cnn: &[f32], att: &[f32], steps: usize, prompt: usize) -> Self {
        let slots: Vec<(usize, usize)> = (0..steps * LAYERS).flat_map(|s| (0..LANES).map(move |l| (s, l))).collect();
        let ends = slots
            .iter()
            .map(|(s, lane)| {
                let rows = &cnn[(lane * steps * LAYERS + s) * 4 * D..][..4 * D];
                let some = |c: usize| {
                    let x: Vec<f32> = rows.chunks_exact(2 * D).flat_map(|r| &r[c * D..][..D]).copied().collect();
                    Grid::from_steps(&x, D)
                };
                (some(0), some(1))
            })
            .collect();
        let per = prompt * 2 * HD;
        let past = slots
            .par_iter()
            .flat_map_iter(|(s, lane)| (0..HEADS).map(move |h| ((lane * steps * LAYERS + s) * HEADS + h) * per))
            .map(|at| Past::from_file(&att[at..][..per]))
            .collect();
        Self { past, ends }
    }

    /// Values of the arrays `from_file` reads.
    pub fn sizes(steps: usize, prompt: usize) -> (usize, usize) {
        let slots = LANES * steps * LAYERS;
        (slots * 4 * D, slots * HEADS * prompt * 2 * HD)
    }

    /// Frames in the caches.
    pub fn len(&self) -> usize {
        self.past[0].len()
    }
}

fn silu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
}

/// Norm over the channels of each head.
fn norm_heads(x: &mut Grid, n: &Norm) {
    let len = x.len;
    let heads: Vec<Vec<f32>> =
        x.x.par_chunks(HD * len)
            .map(|h| {
                let mut g = Grid {
                    ch: HD,
                    len,
                    x: h.to_vec(),
                };
                n.run(&mut g);
                g.x
            })
            .collect();
    x.x = heads.concat();
}

/// A causal convolution over the lanes, which follow one another in time.
fn lanes(c: &Conv, x: &Grid, ends: [&mut Grid; LANES]) -> Grid {
    let (n, reach) = (x.len / LANES, c.taps - 1);
    let mut wide = Grid::new(x.ch, LANES * (n + reach));
    let ends_now = &ends;
    wide.each_row(|ch, r| {
        for (lane, r) in r.chunks_exact_mut(n + reach).enumerate() {
            r[..reach].copy_from_slice(ends_now[lane].row(ch));
            r[reach..].copy_from_slice(&x.row(ch)[lane * n..][..n]);
        }
    });
    for (lane, e) in ends.into_iter().enumerate() {
        let to = (lane + 1) * (n + reach);
        *e = super::ops::part(&wide, to - reach, to);
    }
    // The steps between the lanes mix both.
    let y = c.run(&wide, 0, 1);
    let mut out = Grid::new(y.ch, LANES * n);
    out.each_row(|ch, r| {
        for (lane, r) in r.chunks_exact_mut(n).enumerate() {
            r.copy_from_slice(&y.row(ch)[lane * (n + reach)..][..n]);
        }
    });
    out
}

/// What layer `i` does to its values in each step: before the attention, the convolutions and the feed-forward network.
pub(super) fn ada(g: &GgufFile, i: usize, times: &Grid) -> Result<Vec<[Ada; 3]>, EngineError> {
    // `[9 * channel][step]`: shift, scale and gate for the attention, the feed-forward network and the convolutions.
    let ada = linear(g, &format!("estimator.blocks.{i}.adaLN_modulation.1"), D, 9 * D)?.run(times, 0, 1);
    let some = |j: usize, t: usize| (0..D).map(|c| ada.row(j * D + c)[t]).collect::<Vec<f32>>();
    let of = |j: usize, t: usize| Ada {
        norm: scaled(some(j, t), some(j + 1, t)),
        gate: some(j + 2, t),
    };
    Ok((0..times.len).map(|t| [of(0, t), of(6, t), of(3, t)]).collect())
}

impl Layer {
    /// `times` holds the time signal of each step.
    fn load(g: &GgufFile, i: usize, times: &Grid) -> Result<Self, EngineError> {
        Self::make(
            &|name, len| f32s(g, &format!("estimator.blocks.{i}.{name}"), len),
            ada(g, i, times)?,
        )
    }

    /// `of(name, length)` gives the weights.
    pub fn make(of: &dyn Fn(&str, usize) -> Result<Vec<f32>, EngineError>, ada: Vec<[Ada; 3]>) -> Result<Self, EngineError> {
        let norm = |s: &str, d| {
            Ok::<_, EngineError>(Norm {
                w: of(&format!("{s}.weight"), d)?,
                b: of(&format!("{s}.bias"), d)?,
                eps: 1e-5,
            })
        };
        let matrix = |s: &str, inp: usize, out: usize, taps: usize| {
            let w = of(&format!("{s}.weight"), taps * inp * out)?;
            Ok::<_, EngineError>(Conv::new(&w, of(&format!("{s}.bias"), out)?, out, inp, taps))
        };
        Ok(Self {
            q: matrix("attn.to_q", D, D, 1)?,
            k: matrix("attn.to_k", D, D, 1)?,
            v: matrix("attn.to_v", D, D, 1)?,
            q_norm: norm("attn.q_norm", HD)?,
            k_norm: norm("attn.k_norm", HD)?,
            out: matrix("attn.proj", D, D, 1)?,
            c1: matrix("conv.block.1", D, D, 3)?,
            c_norm: norm("conv.block.3", D)?,
            c2: matrix("conv.block.6", D, D, 3)?,
            up: matrix("mlp.fc1", D, 4 * D, 1)?,
            down: matrix("mlp.fc2", 4 * D, D, 1)?,
            ada,
        })
    }

    pub fn run(&self, x: &mut Grid, step: usize, past: &mut [Past], ends: &mut [(Grid, Grid)], prompt: usize) {
        let ada = &self.ada[step];
        let with = |x: &mut Grid, a: &Ada, f: &mut dyn FnMut(Grid) -> Grid| {
            let mut y = x.clone();
            a.norm.run(&mut y);
            let y = f(y);
            x.each_row(|c, r| r.iter_mut().zip(y.row(c)).for_each(|(x, y)| *x += a.gate[c] * y));
        };
        let n = x.len / LANES;
        with(x, &ada[0], &mut |y| {
            let (mut q, mut k, v) = (self.q.run(&y, 0, 1), self.k.run(&y, 0, 1), self.v.run(&y, 0, 1));
            norm_heads(&mut q, &self.q_norm);
            norm_heads(&mut k, &self.k_norm);
            past.par_iter_mut().enumerate().for_each(|(i, p)| {
                let from = i / HEADS * n;
                p.append(&k, &v, i % HEADS, from, from + n);
                p.move_to_front(n);
            });
            let y = attend(&q, past, |_, _, _| {});
            // As in training, new frames come first: the older ones are forgotten, but never the last ones of the voice.
            past.par_iter_mut().for_each(|p| p.trim(prompt, TAIL));
            self.out.run(&y, 0, 1)
        });
        let [a, b] = ends else { unreachable!("two lanes") };
        with(x, &ada[1], &mut |y| {
            let mut y = lanes(&self.c1, &y, [&mut a.0, &mut b.0]);
            self.c_norm.run(&mut y);
            activate(&mut y, Act::Mish);
            lanes(&self.c2, &y, [&mut a.1, &mut b.1])
        });
        with(x, &ada[2], &mut |y| {
            let mut y = self.up.run(&y, 0, 1);
            activate(&mut y, Act::Gelu);
            self.down.run(&y, 0, 1)
        });
    }
}

/// A norm whose result is multiplied by `1 + scale` and shifted.
fn scaled(shift: Vec<f32>, scale: Vec<f32>) -> Norm {
    Norm {
        w: scale.iter().map(|s| 1.0 + s).collect(),
        b: shift,
        eps: 1e-6,
    }
}

/// The times of the steps, denser at the start.
fn times(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|i| 1.0 - (i as f32 / steps as f32 * 0.5 * std::f32::consts::PI).cos())
        .collect()
}

impl Flow {
    /// `int8`: the matrices of the layers in 8 bits.
    pub fn load(g: &GgufFile, steps: usize, prompt: usize, int8: bool) -> Result<Self, EngineError> {
        if g.architecture() != Some("flow_matching") {
            return Err(bad("this is not the file of the flow matching"));
        }
        let times = times(steps);
        let half = TIME / 2;
        let mut waves = Grid::new(TIME, steps);
        for c in 0..TIME {
            let f = (-(10000f32.ln()) * (c % half) as f32 / half as f32).exp();
            for (t, time) in times[..steps].iter().enumerate() {
                let a = time * 1000.0 * f;
                waves.x[c * steps + t] = if c < half { a.cos() } else { a.sin() };
            }
        }
        let mut t = linear(g, "estimator.t_embedder.mlp.0", TIME, D)?.run(&waves, 0, 1);
        silu(&mut t.x);
        let mut t = linear(g, "estimator.t_embedder.mlp.2", D, D)?.run(&t, 0, 1);
        silu(&mut t.x);
        let last = linear(g, "estimator.final_layer.adaLN_modulation.1", D, 2 * D)?.run(&t, 0, 1);
        let some = |j: usize, t: usize| (0..D).map(|c| last.row(j * D + c)[t]).collect::<Vec<f32>>();
        Ok(Self {
            entry: linear(g, "estimator.in_proj", 4 * MELS, D)?,
            layers: if int8 {
                Layers::Int8((0..LAYERS).map(|i| flow8::Layer::load(g, i, &t)).collect::<Result<_, _>>()?)
            } else {
                Layers::Float((0..LAYERS).map(|i| Layer::load(g, i, &t)).collect::<Result<_, _>>()?)
            },
            norms: (0..steps).map(|t| scaled(some(0, t), some(1, t))).collect(),
            out: linear(g, "estimator.final_layer.linear", D, MELS)?,
            times,
            prompt,
        })
    }

    /// The frames of the spectrogram that follow those in `s`, `[mel][frame]`. `x` is noise.
    pub fn run(&self, mut x: Grid, outline: &Grid, voice: &[f32], s: &mut State) -> Grid {
        let n = x.len;
        let steps = self.times.len() - 1;
        for step in 0..steps {
            // Noise, outline, voice, and the spectrogram where it is known (here: nowhere); the second lane has only noise.
            let mut y = Grid::new(4 * MELS, LANES * n);
            y.each_row(|c, r| {
                let (a, b) = r.split_at_mut(n);
                match c / MELS {
                    0 => {
                        a.copy_from_slice(x.row(c));
                        b.copy_from_slice(x.row(c));
                    }
                    1 => a.copy_from_slice(outline.row(c - MELS)),
                    2 => a.fill(voice[c - 2 * MELS]),
                    _ => {}
                }
            });
            let mut y = self.entry.run(&y, 0, 1);
            match &self.layers {
                Layers::Float(layers) => {
                    for (i, l) in layers.iter().enumerate() {
                        let at = (step * LAYERS + i) * LANES;
                        l.run(
                            &mut y,
                            step,
                            &mut s.past[at * HEADS..][..LANES * HEADS],
                            &mut s.ends[at..][..LANES],
                            self.prompt,
                        );
                    }
                }
                Layers::Int8(layers) => {
                    let mut x = super::ops::steps(&y);
                    flow8::run(layers, &mut x, step, s, self.prompt);
                    y = Grid::from_steps(&x, D);
                }
            }
            self.norms[step].run(&mut y);
            let y = self.out.run(&y, 0, 1);
            let dt = self.times[step + 1] - self.times[step];
            x.each_row(|c, r| {
                let (with, without) = y.row(c).split_at(n);
                for ((x, a), b) in r.iter_mut().zip(with).zip(without) {
                    *x += dt * ((1.0 + GUIDANCE) * a - GUIDANCE * b);
                }
            });
        }
        x
    }
}

/// Codes to vectors, the voice to the spectrogram's width, and the encoder's output too.
pub(super) struct Ends {
    codes: Vec<f32>,
    voice: Conv,
    outline: Conv,
}

/// Values that describe a voice.
pub(super) const VOICE: usize = 192;

impl Ends {
    pub fn load(g: &GgufFile) -> Result<Self, EngineError> {
        if g.architecture() != Some("flow_extra") {
            return Err(bad("this is not the file with the code vectors"));
        }
        Ok(Self {
            codes: f32s(g, "input_embedding.weight", super::CODES as usize * D)?,
            voice: linear(g, "spk_embed_affine_layer", VOICE, MELS)?,
            outline: linear(g, "encoder_proj", D, MELS)?,
        })
    }

    /// The codes have to be in range.
    pub fn embed(&self, codes: &[u32]) -> Grid {
        let x: Vec<f32> = codes.iter().flat_map(|c| &self.codes[*c as usize * D..][..D]).copied().collect();
        Grid::from_steps(&x, D)
    }

    pub fn voice(&self, v: &[f32]) -> Vec<f32> {
        let size = v.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        let v: Vec<f32> = v.iter().map(|v| v / size).collect();
        self.voice.run(&Grid::from_steps(&v, VOICE), 0, 1).x
    }

    pub fn outline(&self, x: &Grid) -> Grid {
        self.outline.run(x, 0, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_go_from_zero_to_one() {
        let t = times(5);
        assert_eq!((t.len(), t[0]), (6, 0.0));
        assert!((t[5] - 1.0).abs() < 1e-6 && t.windows(2).all(|w| w[0] < w[1]));
        assert!((t[1] - (1.0 - (0.1 * std::f32::consts::PI).cos())).abs() < 1e-6);
    }

    #[test]
    fn lanes_do_not_mix() {
        let w: Vec<f32> = (0..3 * 2 * 2).map(|i| (i as f32).cos()).collect();
        let c = Conv::new(&w, vec![0.1, 0.2], 2, 2, 3);
        let x = Grid {
            ch: 2,
            len: 40,
            x: (0..80).map(|i| (i as f32 * 0.7).sin()).collect(),
        };
        let mut e = [Grid::new(2, 2), Grid::new(2, 2)];
        let [a, b] = &mut e;
        let both = lanes(&c, &x, [a, b]);
        for lane in 0..2 {
            let mut m = super::super::ops::Memory::default();
            let one = super::super::ops::causal(&c, &super::super::ops::part(&x, lane * 20, lane * 20 + 20), 1, &mut m);
            for ch in 0..2 {
                assert!(one
                    .row(ch)
                    .iter()
                    .zip(&both.row(ch)[lane * 20..])
                    .all(|(a, b)| (a - b).abs() < 1e-5));
                assert_eq!(e[lane].row(ch), &x.row(ch)[lane * 20 + 18..lane * 20 + 20]);
            }
        }
    }
}
