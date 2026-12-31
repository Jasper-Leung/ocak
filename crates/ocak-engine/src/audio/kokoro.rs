//! Kokoro 82M, text to speech. The model file holds the phoneme encoder (PL-BERT, one ALBERT layer used 12 times) and the
//! step from English text to phonemes (a template with dictionaries, `ocak_tok::tts`); its mmproj holds the voices, the
//! prosody predictor and the vocoder (StyleTTS 2 with an iSTFT head). All of it runs on the CPU, faster than real time.
//!
//! Layouts and constants follow llama.cpp's `tools/mtmd/models/kokoro.cpp` (MIT).

use super::conformer::f32s;
use super::conv::{ada_norm, snake, Conv, Grid};
use crate::exec::EngineError;
use crate::text_encoder::{attention, gelu, Attention, Norm};
use ocak_gguf::GgufFile;
use ocak_tok::tts::{TtsDict, TtsTemplate};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::Path;

pub const SAMPLE_RATE: u32 = 24000;
/// Width of the prosody predictor, and of the style of each of the two parts.
const D: usize = 512;
const STYLE: usize = 128;
/// Longest utterance of the phoneme encoder, without the padding at both ends.
const MAX_PHONEMES: usize = 510;
/// 100 seconds: memory grows with the length of an utterance.
const MAX_FRAMES: usize = 4000;
const HARMONICS: usize = 9;
/// Samples per pitch step; a frame has two steps.
const UPS: usize = 300;
const N_FFT: usize = 20;
const HOP: usize = 5;
const BINS: usize = N_FFT / 2 + 1;

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("Kokoro: {}", m.into()))
}

fn conv(g: &GgufFile, name: &str, inp: usize, out: usize) -> Result<Conv, EngineError> {
    let w = format!("{name}.weight");
    let taps = g.tensor(&w).map_or(0, |t| t.ne[0]) as usize;
    if !(1..=32).contains(&taps) {
        return Err(bad(format!("missing or odd {w}")));
    }
    let bias = format!("{name}.bias");
    let bias = if g.tensor(&bias).is_some() {
        f32s(g, &bias, out)?
    } else {
        Vec::new()
    };
    Ok(Conv::new(&f32s(g, &w, taps * inp * out)?, bias, out, inp, taps))
}

fn linear(g: &GgufFile, name: &str, inp: usize, out: usize) -> Result<Conv, EngineError> {
    let w = f32s(g, &format!("{name}.weight"), inp * out)?;
    Ok(Conv::new(&w, f32s(g, &format!("{name}.bias"), out)?, out, inp, 1))
}

/// The phoneme encoder.
struct Bert {
    /// `[token][128]` and `[position][128]`.
    tokens: Vec<f32>,
    positions: Vec<f32>,
    norm: Norm,
    proj: Conv,
    q: Conv,
    k: Conv,
    v: Conv,
    o: Conv,
    n1: Norm,
    up: Conv,
    down: Conv,
    n2: Norm,
}

const BERT_D: usize = 768;
const BERT_IN: usize = 128;
const BERT_HEADS: usize = 12;
const BERT_LAYERS: usize = 12;

impl Bert {
    fn load(g: &GgufFile, n_vocab: usize) -> Result<Self, EngineError> {
        let settings = [
            ("block_count", BERT_LAYERS),
            ("embedding_length", BERT_D),
            ("attention.head_count", BERT_HEADS),
            ("context_length", MAX_PHONEMES + 2),
        ];
        for (k, v) in settings {
            if g.arch_u64(k) != Some(v as u64) {
                return Err(bad(format!("unexpected {k}")));
            }
        }
        let norm = |name: &str, d| Norm::load(g, &format!("{name}.weight"), &format!("{name}.bias"), d, 1e-12);
        // The rows are filled up with zeros to the model width.
        let wide = f32s(g, "token_embd.weight", n_vocab * BERT_D)?;
        let lin = |name: &str, inp, out| linear(g, name, inp, out);
        Ok(Self {
            tokens: wide.chunks_exact(BERT_D).flat_map(|r| &r[..BERT_IN]).copied().collect(),
            positions: f32s(g, "position_embd.weight", (MAX_PHONEMES + 2) * BERT_IN)?,
            norm: norm("token_embd_norm", BERT_IN)?,
            proj: lin("token_embd_proj", BERT_IN, BERT_D)?,
            q: lin("blk.0.attn_q", BERT_D, BERT_D)?,
            k: lin("blk.0.attn_k", BERT_D, BERT_D)?,
            v: lin("blk.0.attn_v", BERT_D, BERT_D)?,
            o: lin("blk.0.attn_output", BERT_D, BERT_D)?,
            n1: norm("blk.0.attn_output_norm", BERT_D)?,
            up: lin("blk.0.ffn_up", BERT_D, 2048)?,
            down: lin("blk.0.ffn_down", 2048, BERT_D)?,
            n2: norm("blk.0.layer_output_norm", BERT_D)?,
        })
    }

    fn run(&self, tokens: &[u32]) -> Grid {
        let mut x = Vec::with_capacity(tokens.len() * BERT_IN);
        for (t, id) in tokens.iter().enumerate() {
            let (a, b) = (&self.tokens[*id as usize * BERT_IN..], &self.positions[t * BERT_IN..]);
            x.extend(a[..BERT_IN].iter().zip(b).map(|(a, b)| a + b));
        }
        let mut x = Grid::from_steps(&x, BERT_IN);
        self.norm.run(&mut x);
        let mut x = self.proj.run(&x, 0, 1);
        for _ in 0..BERT_LAYERS {
            let mut y = {
                let (q, k, v) = (self.q.run(&x, 0, 1), self.k.run(&x, 0, 1), self.v.run(&x, 0, 1));
                self.o.run(&attention(&q, &k, &v, &Attention::plain(q.ch, BERT_HEADS)), 0, 1)
            };
            y.add(&x);
            self.n1.run(&mut y);
            let mut f = self.up.run(&y, 0, 1);
            f.each_row(|_, r| r.iter_mut().for_each(|v| *v = gelu(*v)));
            x = self.down.run(&f, 0, 1);
            x.add(&y);
            self.n2.run(&mut x);
        }
        x
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One direction of an LSTM with 256 cells.
struct Cells {
    inp: Conv,
    /// `[4 * 256][256]`.
    rec: Vec<f32>,
}

const CELLS: usize = D / 2;

impl Cells {
    fn load(g: &GgufFile, name: &str, inp: usize, dir: &str) -> Result<Self, EngineError> {
        let w = f32s(g, &format!("{name}.weight_ih_l0{dir}"), 4 * CELLS * inp)?;
        let bias = f32s(g, &format!("{name}.bias_l0{dir}"), 4 * CELLS)?;
        Ok(Self {
            inp: Conv::new(&w, bias, 4 * CELLS, inp, 1),
            rec: f32s(g, &format!("{name}.weight_hh_l0{dir}"), 4 * CELLS * CELLS)?,
        })
    }

    fn run(&self, x: &Grid, back: bool) -> Grid {
        let gates = self.inp.run(x, 0, 1);
        let mut out = Grid::new(CELLS, x.len);
        let (mut h, mut c) = ([0f32; CELLS], [0f32; CELLS]);
        for s in 0..x.len {
            let t = if back { x.len - 1 - s } else { s };
            let was = h;
            let gate = |j: usize| gates.x[j * x.len + t] + ocak_cpu::ops::dot_f32(&self.rec[j * CELLS..][..CELLS], &was);
            for j in 0..CELLS {
                let (i, f) = (sigmoid(gate(j)), sigmoid(gate(CELLS + j)));
                let (new, o) = (gate(2 * CELLS + j).tanh(), sigmoid(gate(3 * CELLS + j)));
                c[j] = f * c[j] + i * new;
                h[j] = o * c[j].tanh();
                out.x[j * x.len + t] = h[j];
            }
        }
        out
    }
}

struct Lstm(Cells, Cells);

impl Lstm {
    fn load(g: &GgufFile, name: &str, inp: usize) -> Result<Self, EngineError> {
        Ok(Self(Cells::load(g, name, inp, "")?, Cells::load(g, name, inp, "_reverse")?))
    }

    fn run(&self, x: &Grid) -> Grid {
        let (mut a, b) = rayon::join(|| self.0.run(x, false), || self.1.run(x, true));
        a.push(&b);
        a
    }
}

/// Scale and shift of every channel, from the style.
struct Ada {
    /// `[2 * channels][128]`.
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ada {
    fn load(g: &GgufFile, name: &str, ch: usize) -> Result<Self, EngineError> {
        Ok(Self {
            w: f32s(g, &format!("{name}.fc.weight"), 2 * ch * STYLE)?,
            b: f32s(g, &format!("{name}.fc.bias"), 2 * ch)?,
        })
    }

    fn of(&self, style: &[f32]) -> Vec<(f32, f32)> {
        let v = |j: usize| self.b[j] + ocak_cpu::ops::dot_f32(&self.w[j * STYLE..][..STYLE], style);
        let ch = self.b.len() / 2;
        (0..ch).map(|c| (v(c), v(ch + c))).collect()
    }
}

/// A residual block of the prosody predictor and the decoder; `pool` doubles the length.
struct ResBlock {
    n1: Ada,
    c1: Conv,
    n2: Ada,
    c2: Conv,
    /// Weights `[3][ch]` and bias of a transposed depthwise convolution.
    pool: Option<(Vec<f32>, Vec<f32>)>,
    skip: Option<Conv>,
}

/// `a` on the even steps and `b` on the odd ones.
fn interleave(r: &mut [f32], f: impl Fn(usize) -> (f32, f32)) {
    for (t, p) in r.chunks_exact_mut(2).enumerate() {
        (p[0], p[1]) = f(t);
    }
}

impl ResBlock {
    fn load(g: &GgufFile, name: &str, inp: usize, out: usize, doubles: bool) -> Result<Self, EngineError> {
        let n = |s: &str| format!("{name}.{s}");
        let pool = || Ok::<_, EngineError>((f32s(g, &n("pool.weight"), 3 * inp)?, f32s(g, &n("pool.bias"), inp)?));
        Ok(Self {
            n1: Ada::load(g, &n("norm1"), inp)?,
            c1: conv(g, &n("conv1"), inp, out)?,
            n2: Ada::load(g, &n("norm2"), out)?,
            c2: conv(g, &n("conv2"), out, out)?,
            pool: doubles.then(pool).transpose()?,
            skip: (inp != out).then(|| conv(g, &n("conv1x1"), inp, out)).transpose()?,
        })
    }

    fn run(&self, x: &Grid, style: &[f32]) -> Grid {
        let norm = |x: &mut Grid, n: &Ada| {
            let s = n.of(style);
            x.each_row(|c, r| {
                ada_norm(r, s[c].0, s[c].1);
                r.iter_mut().for_each(|v| *v = if *v < 0.0 { *v * 0.2 } else { *v });
            });
        };
        let mut r = x.clone();
        norm(&mut r, &self.n1);
        let mut wide = None;
        if let Some((w, b)) = &self.pool {
            let mut y = Grid::new(x.ch, 2 * x.len);
            y.each_row(|c, o| {
                let (s, w) = (r.row(c), |k: usize| w[k * x.ch + c]);
                let next = |t: usize| s.get(t + 1).copied().unwrap_or(0.0);
                interleave(o, |t| (w(1) * s[t] + b[c], w(2) * s[t] + w(0) * next(t) + b[c]));
            });
            r = y;
            let mut y = Grid::new(x.ch, 2 * x.len);
            y.each_row(|c, o| interleave(o, |t| (x.row(c)[t], x.row(c)[t])));
            wide = Some(y);
        }
        let x = wide.as_ref().unwrap_or(x);
        let mut r = self.c1.run(&r, self.c1.taps / 2, 1);
        norm(&mut r, &self.n2);
        let mut r = self.c2.run(&r, self.c2.taps / 2, 1);
        match &self.skip {
            Some(c) => r.add(&c.run(x, 0, 1)),
            None => r.add(x),
        }
        r.scale(std::f32::consts::FRAC_1_SQRT_2);
        r
    }
}

/// A residual block of the vocoder: three units of two convolutions with snake activations.
struct Unit {
    n1: Ada,
    a1: Vec<f32>,
    c1: Conv,
    n2: Ada,
    a2: Vec<f32>,
    c2: Conv,
}

struct VocoderBlock(Vec<Unit>);

impl VocoderBlock {
    fn load(g: &GgufFile, name: &str, ch: usize) -> Result<Self, EngineError> {
        let unit = |j: usize| {
            let n = |s: &str| format!("{name}.{s}.{j}");
            Ok(Unit {
                n1: Ada::load(g, &n("adain1"), ch)?,
                a1: f32s(g, &n("alpha1"), ch)?,
                c1: conv(g, &n("convs1"), ch, ch)?,
                n2: Ada::load(g, &n("adain2"), ch)?,
                a2: f32s(g, &n("alpha2"), ch)?,
                c2: conv(g, &n("convs2"), ch, ch)?,
            })
        };
        Ok(Self((0..3).map(unit).collect::<Result<_, EngineError>>()?))
    }

    fn run(&self, mut x: Grid, style: &[f32]) -> Grid {
        let norm = |x: &mut Grid, n: &Ada, a: &[f32]| {
            let s = n.of(style);
            x.each_row(|c, r| {
                ada_norm(r, s[c].0, s[c].1);
                snake(r, a[c]);
            });
        };
        for (u, dilation) in self.0.iter().zip([1, 3, 5]) {
            let mut y = x.clone();
            norm(&mut y, &u.n1, &u.a1);
            let mut y = u.c1.run(&y, u.c1.taps / 2 * dilation, dilation);
            norm(&mut y, &u.n2, &u.a2);
            let y = u.c2.run(&y, u.c2.taps / 2, 1);
            x.add(&y);
        }
        x
    }
}

/// A transposed convolution with a kernel of two strides, and what the pitch signal adds after it.
struct Upsample {
    /// One output channel per phase of the stride: `[out * stride]`, 2 taps.
    w: Conv,
    stride: usize,
    bias: Vec<f32>,
    source: Conv,
    source_stride: usize,
    source_block: VocoderBlock,
    blocks: Vec<VocoderBlock>,
}

impl Upsample {
    fn load(g: &GgufFile, i: usize, inp: usize, out: usize, stride: usize) -> Result<Self, EngineError> {
        let n = |s: &str| format!("a.gen.dec.generator.{s}.{i}");
        let taps = 2 * stride;
        let w = f32s(g, &format!("{}.weight", n("ups")), taps * out * inp)?;
        let source = conv(g, &n("noise_convs"), 2 * BINS, out)?;
        Ok(Self {
            // Step `q * stride + p` takes tap `p` of input `q` and tap `p + stride` of input `q - 1`.
            w: Conv::from_fn(out * stride, inp, 2, Vec::new(), |o, i, k| {
                w[(i * out + o / stride) * taps + o % stride + (1 - k) * stride]
            }),
            stride,
            bias: f32s(g, &format!("{}.bias", n("ups")), out)?,
            source_stride: if source.taps > 1 { source.taps / 2 } else { 1 },
            source,
            source_block: VocoderBlock::load(g, &n("noise_res"), out)?,
            blocks: (0..3)
                .map(|j| VocoderBlock::load(g, &format!("a.gen.dec.generator.resblocks.{}", 3 * i + j), out))
                .collect::<Result<_, _>>()?,
        })
    }

    fn run(&self, mut x: Grid, source: &Grid, style: &[f32], last: bool) -> Grid {
        x.leaky_relu(0.1);
        let phases = self.w.run(&x, 1, 1);
        let (s, trim) = (self.stride, self.stride / 2);
        // A mirrored step at the start of the last one makes room for the centre of the first iSTFT frame.
        let extra = last as usize;
        let mut y = Grid::new(self.bias.len(), x.len * s + extra);
        y.each_row(|c, r| {
            for (t, v) in r[extra..].iter_mut().enumerate() {
                let at = t + trim;
                *v = phases.x[(c * s + at % s) * phases.len + at / s] + self.bias[c];
            }
            if last {
                r[0] = r[2];
            }
        });
        let pad = if self.source.taps > 1 { self.source_stride.div_ceil(2) } else { 0 };
        y.add(
            &self
                .source_block
                .run(self.source.run_strided(source, self.source_stride, pad), style),
        );
        let mut sum: Option<Grid> = None;
        for b in &self.blocks {
            let r = b.run(y.clone(), style);
            match &mut sum {
                Some(s) => s.add(&r),
                None => sum = Some(r),
            }
        }
        let mut sum = sum.unwrap_or(y);
        sum.scale(1.0 / 3.0);
        sum
    }
}

struct Decoder {
    f0: Conv,
    energy: Conv,
    encode: ResBlock,
    text: Conv,
    decode: Vec<ResBlock>,
    ups: Vec<Upsample>,
    post: Conv,
    /// Weights of the harmonics in the pitch signal, and its bias.
    harmonics: Vec<f32>,
    bias: f32,
}

/// Everything after the phoneme encoder.
struct Speaker {
    bert: Conv,
    durations: Vec<(Lstm, Ada)>,
    lstm: Lstm,
    bins: Conv,
    shared: Lstm,
    pitch: (Vec<ResBlock>, Conv),
    energy: (Vec<ResBlock>, Conv),
    /// `[token][512]`.
    text_embd: Vec<f32>,
    text_cnn: Vec<(Conv, Norm)>,
    text_lstm: Lstm,
    dec: Decoder,
}

const DURATION_BINS: usize = 50;

impl Speaker {
    fn load(g: &GgufFile, n_vocab: usize) -> Result<Self, EngineError> {
        let with_style = D + STYLE;
        let curve = |c: &str| {
            let n = |i: usize| format!("a.gen.pred.{c}.{i}");
            let blocks = vec![
                ResBlock::load(g, &n(0), D, D, false)?,
                ResBlock::load(g, &n(1), D, 256, true)?,
                ResBlock::load(g, &n(2), 256, 256, false)?,
            ];
            Ok::<_, EngineError>((blocks, conv(g, &format!("a.gen.pred.{c}_proj"), 256, 1)?))
        };
        let duration = |i: usize| {
            let n = |i: usize| format!("a.gen.pred.text_encoder.lstms.{i}");
            Ok((Lstm::load(g, &n(2 * i), with_style)?, Ada::load(g, &n(2 * i + 1), D)?))
        };
        let cnn = |i: usize| {
            let n = |s: &str| format!("a.gen.text.cnn.{i}.{s}");
            Ok((conv(g, &n("0"), D, D)?, Norm::load(g, &n("1.gamma"), &n("1.beta"), D, 1e-5)?))
        };
        // The decoder sees the text again in every block, with the pitch and the energy.
        let wide = 1024 + 64 + 2;
        let decode = |i: usize| {
            let last = i == 3;
            ResBlock::load(g, &format!("a.gen.dec.decode.{i}"), wide, if last { D } else { 1024 }, last)
        };
        let d = |s: &str| format!("a.gen.dec.{s}");
        let dec = Decoder {
            f0: conv(g, &d("F0_conv"), 1, 1)?,
            energy: conv(g, &d("N_conv"), 1, 1)?,
            encode: ResBlock::load(g, &d("encode"), D + 2, 1024, false)?,
            text: conv(g, &d("asr_res.0"), D, 64)?,
            decode: (0..4).map(decode).collect::<Result<_, _>>()?,
            ups: vec![Upsample::load(g, 0, D, 256, 10)?, Upsample::load(g, 1, 256, 128, 6)?],
            post: conv(g, &d("generator.conv_post"), 128, 2 * BINS)?,
            harmonics: f32s(g, &d("generator.m_source.l_linear.weight"), HARMONICS)?,
            bias: f32s(g, &d("generator.m_source.l_linear.bias"), 1)?[0],
        };
        let s = Self {
            bert: linear(g, "a.gen.bert_enc", BERT_D, D)?,
            durations: (0..3).map(duration).collect::<Result<_, EngineError>>()?,
            lstm: Lstm::load(g, "a.gen.pred.lstm", with_style)?,
            bins: linear(g, "a.gen.pred.duration_proj.linear_layer", D, DURATION_BINS)?,
            shared: Lstm::load(g, "a.gen.pred.shared", with_style)?,
            pitch: curve("F0")?,
            energy: curve("N")?,
            text_embd: f32s(g, "a.gen.text.embedding.weight", n_vocab * D)?,
            text_cnn: (0..3).map(cnn).collect::<Result<_, EngineError>>()?,
            text_lstm: Lstm::load(g, "a.gen.text.lstm", D)?,
            dec,
        };
        // The kernels these layers have to have for the lengths to add up.
        let blocks = || s.pitch.0.iter().chain(&s.energy.0).chain(&s.dec.decode).chain([&s.dec.encode]);
        let thirds = blocks().all(|b| b.c1.taps == 3 && b.c2.taps == 3 && b.skip.as_ref().is_none_or(|c| c.taps == 1));
        let ones = [&s.pitch.1, &s.energy.1, &s.dec.text].iter().all(|c| c.taps == 1);
        let odd = s
            .dec
            .ups
            .iter()
            .flat_map(|u| u.blocks.iter().chain([&u.source_block]))
            .flat_map(|b| &b.0);
        let odd = odd
            .flat_map(|u| [&u.c1, &u.c2])
            .chain(s.text_cnn.iter().map(|c| &c.0))
            .all(|c| c.taps % 2 == 1);
        let rest = [&s.dec.f0, &s.dec.energy, &s.dec.post, &s.dec.ups[0].source, &s.dec.ups[1].source];
        if !(thirds && ones && odd && rest.map(|c| c.taps) == [3, 3, 7, 12, 1]) {
            return Err(bad("unexpected kernel sizes"));
        }
        Ok(s)
    }

    /// Speech for the tokens of one utterance; `voice` is a row of the voice's table.
    fn run(&self, bert: &Grid, tokens: &[u32], voice: &[f32], speed: f32, seed: u64) -> Result<Vec<f32>, EngineError> {
        let (decoder_style, style) = voice.split_at(STYLE);
        let with_style = |x: &Grid| {
            let mut x = x.clone();
            for s in style {
                x.x.extend(std::iter::repeat_n(*s, x.len));
            }
            x.ch += STYLE;
            x
        };
        let mut x = with_style(&self.bert.run(bert, 0, 1));
        for (lstm, ada) in &self.durations {
            let mut y = lstm.run(&x);
            let s = ada.of(style);
            let (w, b) = s.iter().map(|s| (1.0 + s.0, s.1)).unzip();
            Norm { w, b, eps: 1e-5 }.run(&mut y);
            x = with_style(&y);
        }
        let bins = self.bins.run(&self.lstm.run(&x), 0, 1);
        let frames: Vec<usize> = (0..x.len)
            .map(|t| {
                let sum: f32 = (0..DURATION_BINS).map(|b| sigmoid(bins.row(b)[t])).sum();
                ((sum / speed).round_ties_even() as usize).max(1)
            })
            .collect();
        let n: usize = frames.iter().sum();
        if n > MAX_FRAMES {
            return Err(bad("the utterance is too long, use shorter sentences or a higher speed"));
        }
        let shared = self.shared.run(&x.repeat(&frames));
        let curve = |(blocks, proj): &(Vec<ResBlock>, Conv)| {
            let y = blocks.iter().fold(shared.clone(), |x, b| b.run(&x, style));
            proj.run(&y, 0, 1)
        };
        let (pitch, energy) = (curve(&self.pitch), curve(&self.energy));

        let steps: Vec<f32> = tokens
            .iter()
            .flat_map(|t| &self.text_embd[*t as usize * D..][..D])
            .copied()
            .collect();
        let mut text = Grid::from_steps(&steps, D);
        for (c, n) in &self.text_cnn {
            text = c.run(&text, c.taps / 2, 1);
            n.run(&mut text);
            text.leaky_relu(0.2);
        }
        let text = self.text_lstm.run(&text).repeat(&frames);
        Ok(self.dec.run(&text, &pitch, &energy, decoder_style, seed))
    }
}

impl Decoder {
    fn run(&self, text: &Grid, pitch: &Grid, energy: &Grid, style: &[f32], seed: u64) -> Vec<f32> {
        let source = self.source(&pitch.x, seed);
        let (f0, energy) = (self.f0.run_strided(pitch, 2, 1), self.energy.run_strided(energy, 2, 1));
        let mut x = text.clone();
        x.push(&f0);
        x.push(&energy);
        let mut x = self.encode.run(&x, style);
        let text = self.text.run(text, 0, 1);
        for b in &self.decode {
            for g in [&text, &f0, &energy] {
                x.push(g);
            }
            x = b.run(&x, style);
        }
        for (i, u) in self.ups.iter().enumerate() {
            x = u.run(x, &source, style, i + 1 == self.ups.len());
        }
        x.leaky_relu(0.01);
        istft(&self.post.run(&x, self.post.taps / 2, 1))
    }

    /// The pitch as harmonics with some noise, then its spectrum: magnitudes and phases, `[22][120 * frames + 1]`.
    fn source(&self, f0: &[f32], seed: u64) -> Grid {
        // Turns made at each step. f64: the phase of a long utterance grows past what f32 resolves.
        let turns: Vec<[f64; HARMONICS]> = f0
            .iter()
            .scan([0f64; HARMONICS], |sum, f| {
                for (h, s) in sum.iter_mut().enumerate() {
                    *s += (*f as f64 * (h + 1) as f64 / SAMPLE_RATE as f64).rem_euclid(1.0) * UPS as f64;
                }
                Some(*sum)
            })
            .collect();
        let mut wav = vec![0f32; f0.len() * UPS];
        wav.par_chunks_mut(UPS).enumerate().for_each(|(i, out)| {
            let mut noise = Noise::new(seed.wrapping_add(i as u64));
            let voiced = f0[i] > 10.0;
            let level = if voiced { 0.003 } else { 0.1 / 3.0 };
            for (j, o) in out.iter_mut().enumerate() {
                let at = (i as f64 + (j as f64 + 0.5) / UPS as f64 - 0.5).max(0.0);
                let a = at as usize;
                let (b, frac) = ((a + 1).min(f0.len() - 1), at - a as f64);
                let mut sum = self.bias;
                for h in 0..HARMONICS {
                    let mut v = level * noise.next();
                    if voiced {
                        let turn = turns[a][h] + (turns[b][h] - turns[a][h]) * frac;
                        v += 0.1 * (turn.fract() as f32 * 2.0 * PI).sin();
                    }
                    sum += self.harmonics[h] * v;
                }
                *o = sum.tanh();
            }
        });
        let n = wav.len() / HOP + 1;
        let (win, cos, sin) = tables();
        let mut steps = vec![0f32; n * 2 * BINS];
        steps.par_chunks_mut(2 * BINS).enumerate().for_each(|(f, out)| {
            let mut frame = [0f32; N_FFT];
            for (i, v) in frame.iter_mut().enumerate() {
                // Mirrored at both ends.
                let at = (f * HOP + i).abs_diff(N_FFT / 2);
                let at = if at < wav.len() { at } else { 2 * (wav.len() - 1) - at };
                *v = wav[at] * win[i];
            }
            for k in 0..BINS {
                let (mut re, mut im) = (0f32, 0f32);
                for (i, v) in frame.iter().enumerate() {
                    re += v * cos[k * i % N_FFT];
                    im -= v * sin[k * i % N_FFT];
                }
                out[k] = (re * re + im * im).sqrt();
                out[BINS + k] = im.atan2(re);
            }
        });
        Grid::from_steps(&steps, 2 * BINS)
    }
}

/// Hann window, cosines and sines of one turn.
fn tables() -> ([f32; N_FFT], [f32; N_FFT], [f32; N_FFT]) {
    let turn = |i: usize| 2.0 * PI * i as f32 / N_FFT as f32;
    (
        std::array::from_fn(|i| 0.5 - 0.5 * turn(i).cos()),
        std::array::from_fn(|i| turn(i).cos()),
        std::array::from_fn(|i| turn(i).sin()),
    )
}

/// Speech from log magnitudes and phases (the sine of the outputs), `[22][frames]`.
fn istft(spec: &Grid) -> Vec<f32> {
    let (win, cos, sin) = tables();
    let mut frames = vec![0f32; spec.len * N_FFT];
    frames.par_chunks_mut(N_FFT).enumerate().for_each(|(f, out)| {
        let bins: [(f32, f32); BINS] = std::array::from_fn(|k| {
            let size = spec.row(k)[f].exp() * if k == 0 || k == N_FFT / 2 { 1.0 } else { 2.0 };
            let phase = spec.row(BINS + k)[f].sin();
            (size * phase.cos(), size * phase.sin())
        });
        for (i, o) in out.iter_mut().enumerate() {
            let sum: f32 = (0..BINS)
                .map(|k| bins[k].0 * cos[k * i % N_FFT] - bins[k].1 * sin[k * i % N_FFT])
                .sum();
            *o = sum / N_FFT as f32 * win[i];
        }
    });
    let n = spec.len.saturating_sub(1) * HOP;
    let mut out = vec![0f32; n + N_FFT];
    let mut weight = vec![0f32; n + N_FFT];
    for (f, frame) in frames.chunks_exact(N_FFT).enumerate() {
        for i in 0..N_FFT {
            out[f * HOP + i] += frame[i];
            weight[f * HOP + i] += win[i] * win[i];
        }
    }
    let half = N_FFT / 2;
    let sample = |i: usize| if weight[i] > 1e-11 { out[i] / weight[i] } else { 0.0 };
    // Samples a broken file made infinite would be loud clicks.
    (half..half + n).map(sample).map(|v| if v.is_finite() { v } else { 0.0 }).collect()
}

/// Normally distributed numbers.
pub(crate) struct Noise {
    state: u64,
    spare: Option<f32>,
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self { state: seed, spare: None }
    }

    /// SplitMix64, as a number in (0, 1].
    pub fn unit(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 40) + 1) as f32 / (1u64 << 24) as f32
    }

    pub fn next(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * self.unit().ln()).sqrt();
        let (s, c) = (2.0 * PI * self.unit()).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

pub struct KokoroEngine {
    g: GgufFile,
    text: Option<TtsTemplate>,
    /// Token of each phoneme.
    symbols: HashMap<char, u32>,
    voices: Vec<String>,
    default_voice: String,
    bert: Bert,
    speaker: Speaker,
}

impl KokoroEngine {
    pub fn load(model: &Path, mmproj: &Path) -> Result<Self, EngineError> {
        let open = |p: &Path| GgufFile::open(p).map_err(|e| EngineError::Gguf(e.to_string()));
        let (m, g) = (open(model)?, open(mmproj)?);
        if m.architecture() != Some("kokoro") || g.get_str("clip.gen.audio.projector_type") != Some("kokoro") {
            return Err(bad("this is not a Kokoro model with its mmproj file"));
        }
        let tokens = m.strings("tokenizer.ggml.tokens").ok_or_else(|| bad("missing phonemes"))?;
        let normal = |i: usize| m.ints("tokenizer.ggml.token_type").and_then(|t| t.get(i)) == Some(&1);
        let mut symbols = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            let mut c = t.chars();
            if let (Some(c), None, true) = (c.next(), c.next(), normal(i)) {
                symbols.insert(c, i as u32);
            }
        }
        let voices: Vec<String> = g
            .tensors
            .iter()
            .filter(|t| t.ne[0] as usize == 2 * STYLE && t.ne[1] >= 1)
            .filter_map(|t| t.name.strip_prefix("voice."))
            .map(str::to_string)
            .collect();
        let default_voice = g
            .get_str("clip.gen.audio.default_voice")
            .filter(|d| voices.iter().any(|v| v == d))
            .or(voices.first().map(|v| v.as_str()))
            .ok_or_else(|| bad("the mmproj file has no voices"))?
            .to_string();
        let text = match m.get_str("tokenizer.chat_template.tts") {
            Some(source) => {
                let mut dicts = HashMap::new();
                for n in m.strings("tokenizer.tts_dicts").into_iter().flatten() {
                    let list = |k: &str| {
                        m.strings(&format!("tokenizer.tts_dict.{n}.{k}"))
                            .ok_or_else(|| bad(format!("missing dictionary {n}")))
                    };
                    dicts.insert(n.clone(), TtsDict::new(list("keys")?, list("values")?).map_err(bad)?);
                }
                Some(TtsTemplate::new(source, dicts).map_err(bad)?)
            }
            None => None,
        };
        Ok(Self {
            bert: Bert::load(&m, tokens.len())?,
            speaker: Speaker::load(&g, tokens.len())?,
            g,
            text,
            symbols,
            voices,
            default_voice,
        })
    }

    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    /// The phonemes the model reads for `text`. Voices of languages other than English take phonemes as they are.
    pub fn phonemes(&mut self, text: &str, voice: &str) -> Result<String, EngineError> {
        match &mut self.text {
            Some(t) => t.render(text, voice, None).map_err(bad),
            None => Ok(text.to_string()),
        }
    }

    /// Speaks phonemes, 24 kHz mono; `each` gets the audio of one utterance at a time and says whether to go on.
    pub fn speak_phonemes(
        &self,
        phonemes: &str,
        voice: &str,
        speed: f32,
        mut each: impl FnMut(Vec<f32>) -> bool,
    ) -> Result<bool, EngineError> {
        let table = self
            .g
            .tensor(&format!("voice.{voice}"))
            .ok_or_else(|| bad(format!("there is no voice `{voice}`")))?;
        let table = self.g.try_tensor_to_f32(table).map_err(|e| EngineError::Gguf(e.to_string()))?;
        let known: Vec<(char, u32)> = phonemes.chars().filter_map(|c| Some((c, *self.symbols.get(&c)?))).collect();
        // Slow speech has more frames per phoneme.
        let max = ((MAX_PHONEMES as f32 * speed.min(1.0)) as usize).max(50);
        let mut rest = &known[..];
        while !rest.is_empty() {
            let (part, after) = rest.split_at(utterance_len(rest, max));
            rest = after;
            while rest.first().is_some_and(|c| c.0 == ' ') {
                rest = &rest[1..];
            }
            // Token 0 pads both ends.
            let tokens: Vec<u32> = std::iter::once(0)
                .chain(part.iter().map(|c| c.1))
                .chain(std::iter::once(0))
                .collect();
            let rows = table.len() / (2 * STYLE);
            let row = &table[(part.len() - 1).min(rows - 1) * 2 * STYLE..][..2 * STYLE];
            let audio = self.speaker.run(&self.bert.run(&tokens), &tokens, row, speed, 0)?;
            if !each(audio) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Where to cut phonemes that are too many for one utterance: after a sentence, else at a weaker break.
fn utterance_len(p: &[(char, u32)], max: usize) -> usize {
    if p.len() <= max {
        return p.len();
    }
    ["!.?…", ":;", ",—", " "]
        .iter()
        .find_map(|b| (2..=max).rev().find(|n| b.contains(p[n - 1].0)))
        .unwrap_or(max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_phonemes_are_cut_after_sentences() {
        let cut = |s: &str, max: usize| utterance_len(&s.chars().map(|c| (c, 1)).collect::<Vec<_>>(), max);
        assert_eq!(cut("ab. cd, ef", 20), 10);
        assert_eq!(cut("ab. cd, ef", 9), 3);
        assert_eq!(cut("abcd, ef gh", 9), 5);
        assert_eq!(cut("abcdefghijk", 9), 9);
    }

    #[test]
    fn a_flat_spectrum_makes_a_flat_signal() {
        let mut g = Grid::new(2 * BINS, 200);
        g.each_row(|c, r| r.fill(if (1..BINS).contains(&c) { -30.0 } else { 0.0 }));
        let y = istft(&g);
        assert_eq!(y.len(), 199 * HOP);
        // Windows add up to 2 and their squares to 1.5 at every sample.
        assert!(y[20..y.len() - 20].iter().all(|v| (v - 2.0 / 1.5 / 20.0).abs() < 1e-6));
    }

    #[test]
    fn noise_is_normal() {
        let mut r = Noise::new(7);
        let x: Vec<f32> = (0..100_000).map(|_| r.next()).collect();
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let var = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.03);
    }
}
