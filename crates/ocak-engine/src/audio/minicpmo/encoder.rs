//! Speech codes (25 per second) to the outline of a spectrogram (50 frames per second): conformer layers without
//! convolutions, a step that doubles the rate, and more layers. Every step sees all earlier ones and three codes ahead.

use super::ops::{activate, attend, causal, conv, linear, part, Act, Memory, Past, HD};
use super::{bad, AHEAD};
use crate::audio::conformer::f32s;
use crate::audio::conv::{Conv, Grid};
use crate::exec::EngineError;
use crate::text_encoder::Norm;
use ocak_gguf::GgufFile;
use rayon::prelude::*;

pub(super) const D: usize = 512;
const HEADS: usize = 8;
const LAYERS: usize = 6;
const UP_LAYERS: usize = 4;
/// Frames of the past, besides those of the voice, that the layers see.
const TAIL: usize = 100;

struct Layer {
    n1: Norm,
    q: Conv,
    k: Conv,
    v: Conv,
    out: Conv,
    /// Added to the queries `[head][channel]`: for the products with the keys, and with the distances.
    u: Vec<f32>,
    w: Vec<f32>,
    /// Of each head, the vectors of all distances from `-ahead` on.
    distances: Vec<Conv>,
    ahead: usize,
    n2: Norm,
    up: Conv,
    down: Conv,
}

/// Sines and cosines of the distance of a query from a key, for `-ahead..=behind`.
fn distances(ahead: usize, behind: usize) -> Grid {
    let n = ahead + behind + 1;
    let mut g = Grid::new(D, n);
    g.each_row(|c, r| {
        let step = ((c / 2 * 2) as f32 * -(10000f32.ln() / D as f32)).exp();
        for (i, v) in r.iter_mut().enumerate() {
            let x = (i as f32 - ahead as f32) * step;
            *v = if c % 2 == 0 { x.sin() } else { x.cos() };
        }
    });
    g
}

fn norm(g: &GgufFile, name: &str, eps: f32) -> Result<Norm, EngineError> {
    Norm::load(g, &format!("{name}.weight"), &format!("{name}.bias"), D, eps)
}

impl Layer {
    fn load(g: &GgufFile, name: &str, far: &Grid, ahead: usize) -> Result<Self, EngineError> {
        let n = |s: &str| format!("{name}.{s}");
        let pos = Conv::new(&f32s(g, &n("self_attn.linear_pos.weight"), D * D)?, Vec::new(), D, D, 1).run(far, 0, 1);
        Ok(Self {
            n1: norm(g, &n("norm_mha"), 1e-12)?,
            q: linear(g, &n("self_attn.linear_q"), D, D)?,
            k: linear(g, &n("self_attn.linear_k"), D, D)?,
            v: linear(g, &n("self_attn.linear_v"), D, D)?,
            out: linear(g, &n("self_attn.linear_out"), D, D)?,
            u: f32s(g, &n("self_attn.pos_bias_u"), D)?,
            w: f32s(g, &n("self_attn.pos_bias_v"), D)?,
            distances: (0..HEADS)
                .map(|h| Conv::from_fn(far.len, HD, 1, Vec::new(), |t, c, _| pos.row(h * HD + c)[t]))
                .collect(),
            ahead,
            n2: norm(g, &n("norm_ff"), 1e-12)?,
            up: linear(g, &n("feed_forward.w_1"), D, 4 * D)?,
            down: linear(g, &n("feed_forward.w_2"), 4 * D, D)?,
        })
    }

    fn run(&self, x: &mut Grid, past: &mut [Past]) {
        let mut y = x.clone();
        self.n1.run(&mut y);
        let (q, k, v) = (self.q.run(&y, 0, 1), self.k.run(&y, 0, 1), self.v.run(&y, 0, 1));
        let n = x.len;
        let with = |bias: &[f32]| {
            let mut q = q.clone();
            q.each_row(|c, r| r.iter_mut().for_each(|v| *v += bias[c]));
            q
        };
        let before = past[0].len();
        past.par_iter_mut().enumerate().for_each(|(h, p)| p.append(&k, &v, h, 0, n));
        // `[head][distance][query]`.
        let far = with(&self.w);
        let far: Vec<Grid> = (0..HEADS)
            .into_par_iter()
            .map(|h| self.distances[h].run(&part_channels(&far, h), 0, 1))
            .collect();
        let past = &*past;
        let y = attend(&with(&self.u), past, |h, i, s| {
            for (j, slot) in past[h].order().iter().enumerate() {
                s[*slot] += far[h].x[(before + i + self.ahead - j) * n + i];
            }
        });
        x.add(&self.out.run(&y, 0, 1));
        let mut y = x.clone();
        self.n2.run(&mut y);
        let mut y = self.up.run(&y, 0, 1);
        activate(&mut y, Act::Swish);
        x.add(&self.down.run(&y, 0, 1));
    }
}

fn part_channels(x: &Grid, h: usize) -> Grid {
    Grid {
        ch: HD,
        len: x.len,
        x: x.x[h * HD * x.len..][..HD * x.len].to_vec(),
    }
}

/// A matrix, a norm, and a constant factor in front of the layers.
struct Entry(Conv, Norm);

impl Entry {
    fn load(g: &GgufFile, name: &str) -> Result<Self, EngineError> {
        Ok(Self(
            linear(g, &format!("{name}.out.0"), D, D)?,
            norm(g, &format!("{name}.out.1"), 1e-5)?,
        ))
    }

    fn run(&self, x: &Grid) -> Grid {
        let mut x = self.0.run(x, 0, 1);
        self.1.run(&mut x);
        x.scale((D as f32).sqrt());
        x
    }
}

pub(super) struct Encoder {
    entry: Entry,
    look: (Conv, Conv),
    layers: Vec<Layer>,
    double: Conv,
    up_entry: Entry,
    up_layers: Vec<Layer>,
    norm: Norm,
    prompt: usize,
}

/// What the encoder knows of the codes before.
#[derive(Clone)]
pub(super) struct State {
    mem: Memory,
    /// `[layer][head]`.
    past: Vec<Vec<Past>>,
}

impl State {
    /// The state after the voice's recording: `cnn` holds `[step][channel]` for the last 2 steps before the second and
    /// the last 4 before the third convolution, `att` `[layer][head][frame][keys, values]`; the layers before the
    /// doubling use only the first half of their frames.
    pub fn from_file(cnn: &[f32], att: &[f32], prompt: usize) -> Self {
        let mut mem = Memory::default();
        *mem.next(D, 2) = Grid::from_steps(&cnn[..2 * D], D);
        *mem.next(D, 4) = Grid::from_steps(&cnn[2 * D..], D);
        let per = prompt * 2 * HD;
        let past = (0..LAYERS + UP_LAYERS)
            .map(|l| {
                let used = if l < LAYERS { per / 2 } else { per };
                (0..HEADS).map(|h| Past::from_file(&att[(l * HEADS + h) * per..][..used])).collect()
            })
            .collect();
        Self { mem, past }
    }

    /// Values of the arrays `from_file` reads.
    pub fn sizes(prompt: usize) -> (usize, usize) {
        (6 * D, (LAYERS + UP_LAYERS) * HEADS * prompt * 2 * HD)
    }
}

impl Encoder {
    /// For pieces of up to `most` codes after a voice of `prompt` frames.
    pub fn load(g: &GgufFile, prompt: usize, most: usize) -> Result<Self, EngineError> {
        if g.architecture() != Some("upsample_encoder_v2") {
            return Err(bad("this is not the file of the speech encoder"));
        }
        let layers = |kind: &str, n: usize, rate: usize| {
            let ahead = most * rate - 1;
            let far = distances(ahead, (prompt + TAIL) * rate / 2 + ahead);
            (0..n)
                .map(|i| Layer::load(g, &format!("{kind}.{i}"), &far, ahead))
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Self {
            entry: Entry::load(g, "embed")?,
            look: (
                conv(g, "pre_lookahead_layer.conv1", D, D, AHEAD + 1)?,
                conv(g, "pre_lookahead_layer.conv2", D, D, 3)?,
            ),
            layers: layers("encoders", LAYERS, 1)?,
            double: conv(g, "up_layer.conv", D, D, 5)?,
            up_entry: Entry::load(g, "up_embed")?,
            up_layers: layers("up_encoders", UP_LAYERS, 2)?,
            norm: norm(g, "after_norm", 1e-5)?,
            prompt,
        })
    }

    /// Two frames for each code but the last three, which are only looked at; when they are the `last` ones, for all.
    pub fn run(&self, codes: &Grid, last: bool, s: &mut State) -> Grid {
        s.mem.rewind();
        let mut x = self.entry.run(codes);
        if last {
            x = super::ops::join(&x, &Grid::new(D, AHEAD));
        }
        let mut y = self.look.0.run(&x, 0, 1);
        y.leaky_relu(0.01);
        let mut y = causal(&self.look.1, &y, 1, &mut s.mem);
        y.add(&part(&x, 0, x.len - AHEAD));
        let (first, second) = s.past.split_at_mut(LAYERS);
        for (l, past) in self.layers.iter().zip(first) {
            l.run(&mut y, past);
            past.iter_mut().for_each(|p| p.trim(self.prompt / 2, TAIL / 2));
        }
        let y = causal(&self.double, &y.repeat(&vec![2; y.len]), 1, &mut s.mem);
        let mut y = self.up_entry.run(&y);
        for (l, past) in self.up_layers.iter().zip(second) {
            l.run(&mut y, past);
            past.iter_mut().for_each(|p| p.trim(self.prompt, TAIL));
        }
        self.norm.run(&mut y);
        y
    }
}
