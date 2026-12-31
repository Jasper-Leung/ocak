//! The vocoder (HiFT): a pitch curve from the spectrogram, a buzzing or hissing source signal from the pitch, and
//! convolutions that shape both into the spectrum of the speech. All convolutions look back only, so a piece needs just the
//! ends of the pieces before and gives the same samples as the whole spectrogram at once, eight frames later.

use super::ops::{causal, conv, join, linear, part, setting, Memory};
use super::{bad, MELS, SAMPLES};
use crate::audio::conformer::f32s;
use crate::audio::conv::{snake, Conv, Grid};
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::f32::consts::PI;

/// Frames after the current one that the pitch depends on, and the shaping convolutions.
const PITCH_AHEAD: usize = 3;
const SHAPE_AHEAD: usize = 4;
const N_FFT: usize = 16;
const HOP: usize = 4;
const BINS: usize = N_FFT / 2 + 1;
/// Spectra per frame.
const RATE: usize = SAMPLES / HOP;
const HARMONICS: usize = 9;
/// Channels of the pitch network, and of the first shaping convolution.
const D: usize = 512;
/// Factor, taps, and channels after it, of each step to a higher rate.
const UPS: [(usize, usize, usize); 3] = [(8, 16, 256), (5, 11, 128), (3, 7, 64)];
/// Taps of the residual blocks for the source.
const SOURCE_TAPS: [usize; 3] = [7, 7, 11];
const TAPS: [usize; 3] = [3, 7, 11];
/// Loudest value of a spectrum.
const LOUDEST: f32 = 100.0;

/// Three units of two convolutions with snake activations.
struct Block(Vec<Unit>);

struct Unit {
    a1: Vec<f32>,
    c1: Conv,
    a2: Vec<f32>,
    c2: Conv,
    dilation: usize,
}

impl Block {
    fn load(g: &GgufFile, name: &str, ch: usize, taps: usize) -> Result<Self, EngineError> {
        let unit = |(j, dilation): (usize, usize)| {
            Ok(Unit {
                a1: f32s(g, &format!("{name}.activations1.{j}.alpha"), ch)?,
                c1: conv(g, &format!("{name}.convs1.{j}"), ch, ch, taps)?,
                a2: f32s(g, &format!("{name}.activations2.{j}.alpha"), ch)?,
                c2: conv(g, &format!("{name}.convs2.{j}"), ch, ch, taps)?,
                dilation,
            })
        };
        Ok(Self(
            [1, 3, 5].into_iter().enumerate().map(unit).collect::<Result<_, EngineError>>()?,
        ))
    }

    fn run(&self, mut x: Grid, m: &mut Memory) -> Grid {
        for u in &self.0 {
            let mut y = x.clone();
            y.each_row(|c, r| snake(r, u.a1[c]));
            let mut y = causal(&u.c1, &y, u.dilation, m);
            y.each_row(|c, r| snake(r, u.a2[c]));
            x.add(&causal(&u.c2, &y, 1, m));
        }
        x
    }
}

/// A step to a higher rate.
struct Up {
    /// The convolution after repeating every step `factor` times, as one with an output channel per repetition: taps that
    /// see the same step add up, which leaves three.
    w: Conv,
    factor: usize,
    bias: Vec<f32>,
    /// From the spectra of the source, every `stride`-th.
    source: Conv,
    stride: usize,
    source_block: Block,
    blocks: Vec<Block>,
}

fn merged_taps(w: &[f32], inp: usize, out: usize, taps: usize, factor: usize) -> Conv {
    // Repetition `p` of step `q` sees, with tap `t`, the repeated step `q * factor + p - (taps - 1) + t`.
    const NEAR: usize = 3;
    assert!((taps - 1).div_ceil(factor) < NEAR);
    let mut sums = vec![0f32; out * factor * inp * NEAR];
    for o in 0..out {
        for i in 0..inp {
            for t in 0..taps {
                for p in 0..factor {
                    let k = ((NEAR - 1) * factor + p + t + 1 - taps) / factor;
                    sums[((o * factor + p) * inp + i) * NEAR + k] += w[(o * inp + i) * taps + t];
                }
            }
        }
    }
    Conv::new(&sums, Vec::new(), out * factor, inp, NEAR)
}

impl Up {
    fn load(g: &GgufFile, i: usize, inp: usize) -> Result<Self, EngineError> {
        let (factor, taps, out) = UPS[i];
        let stride: usize = UPS[i + 1..].iter().map(|u| u.0).product();
        let source_taps = if stride == 1 { 1 } else { 2 * stride };
        let w = f32s(g, &format!("ups.{i}.weight"), taps * inp * out)?;
        Ok(Self {
            w: merged_taps(&w, inp, out, taps, factor),
            factor,
            bias: f32s(g, &format!("ups.{i}.bias"), out)?,
            source: conv(g, &format!("source_downs.{i}"), 2 * BINS, out, source_taps)?,
            stride,
            source_block: Block::load(g, &format!("source_resblocks.{i}"), out, SOURCE_TAPS[i])?,
            blocks: (0..3)
                .map(|j| Block::load(g, &format!("resblocks.{}", 3 * i + j), out, TAPS[j]))
                .collect::<Result<_, _>>()?,
        })
    }

    /// `extra`: the start of the signal at the last rate, where one mirrored step makes room for the centre of the first
    /// spectrum.
    fn run(&self, mut x: Grid, spectra: &Grid, extra: bool, m: &mut Memory) -> Grid {
        x.leaky_relu(0.1);
        let phases = causal(&self.w, &x, 1, m);
        let first = extra as usize;
        let mut y = Grid::new(self.bias.len(), x.len * self.factor + first);
        y.each_row(|c, r| {
            for (t, v) in r[first..].iter_mut().enumerate() {
                *v = phases.x[(c * self.factor + t % self.factor) * phases.len + t / self.factor] + self.bias[c];
            }
            if extra {
                r[0] = r[2];
            }
        });
        let waiting = m.next(2 * BINS, self.stride - 1);
        let all = join(waiting, spectra);
        let s = self.source.run_strided(&all, self.stride, 0);
        *waiting = part(&all, s.len * self.stride, all.len);
        let own = m.children(1 + self.blocks.len());
        y.add(&self.source_block.run(s, &mut own[0]));
        // Side by side: each has many short steps that cannot keep all threads busy.
        let some: Vec<Grid> = self
            .blocks
            .par_iter()
            .zip(&mut own[1..])
            .map(|(b, m)| b.run(y.clone(), m))
            .collect();
        let mut sum = Grid::new(y.ch, y.len);
        some.iter().for_each(|b| sum.add(b));
        sum.scale(1.0 / self.blocks.len() as f32);
        sum
    }
}

/// Numbers in [0, 1) that the source hisses with: they depend only on the place in the signal.
#[derive(Clone, Default)]
pub(super) enum Hiss {
    #[default]
    Computed,
    /// `[sample][harmonic]`, for comparisons with another implementation.
    #[cfg(test)]
    Table(std::sync::Arc<Vec<f32>>),
}

impl Hiss {
    fn at(&self, sample: usize, harmonic: usize) -> f32 {
        let i = sample * HARMONICS + harmonic;
        match self {
            Hiss::Computed => {
                // SplitMix64.
                let mut z = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
            }
            #[cfg(test)]
            Hiss::Table(t) => t[i % t.len()],
        }
    }
}

pub(super) struct Vocoder {
    pitch: Vec<Conv>,
    pitch_out: Conv,
    /// Weights of the harmonics in the source, and its bias.
    harmonics: Vec<f32>,
    bias: f32,
    entry: Conv,
    ups: Vec<Up>,
    post: Conv,
    /// Loudness of the harmonics and of the hiss while there is a pitch, and the lowest pitch.
    buzz: f32,
    hiss: f32,
    lowest: f32,
    limit: f32,
}

/// What the vocoder keeps between two pieces.
#[derive(Clone, Default)]
pub(super) struct State {
    pitch: Memory,
    shape: Memory,
    /// Frames whose pitch, or whose shape, needs frames that are not here yet, with those after them.
    pitch_mel: Grid,
    shape_mel: Grid,
    /// Frames with a source signal, and frames that went through the convolutions.
    sourced: usize,
    shaped: usize,
    /// Turns of each harmonic so far.
    turns: [f64; HARMONICS],
    /// Samples of the source from `source_from` on.
    source: Vec<f32>,
    source_from: usize,
    spectra: usize,
    /// Sums of the overlapping frames that are not complete, and their weights.
    sum: Vec<f32>,
    weight: Vec<f32>,
    /// Samples dropped at the start.
    skipped: usize,
    pub noise: Hiss,
    /// Used instead of the network's pitch when it is not empty.
    #[cfg(test)]
    known_pitch: Vec<f32>,
}

fn window() -> [f32; N_FFT] {
    std::array::from_fn(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / N_FFT as f32).cos())
}

fn turn() -> ([f32; N_FFT], [f32; N_FFT]) {
    let at = |i: usize| 2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64;
    (
        std::array::from_fn(|i| at(i).cos() as f32),
        std::array::from_fn(|i| at(i).sin() as f32),
    )
}

impl Vocoder {
    pub fn load(g: &GgufFile) -> Result<Self, EngineError> {
        if g.architecture() != Some("causal_hift") {
            return Err(bad("this is not the file of the vocoder"));
        }
        let set = |k: &str, usual: f32| setting(g, &format!("causal_hift.{k}"), usual);
        if set("lrelu_slope", 0.1)? != 0.1 {
            return Err(bad("unexpected lrelu_slope"));
        }
        let mut ups = Vec::new();
        let mut inp = D;
        for (i, u) in UPS.iter().enumerate() {
            ups.push(Up::load(g, i, inp)?);
            inp = u.2;
        }
        let pitch = |i: usize| {
            let (inp, taps) = if i == 0 { (MELS, PITCH_AHEAD + 1) } else { (D, 3) };
            conv(g, &format!("f0_predictor.condnet.{}", 2 * i), inp, D, taps)
        };
        Ok(Self {
            pitch: (0..5).map(pitch).collect::<Result<_, _>>()?,
            pitch_out: linear(g, "f0_predictor.classifier", D, 1)?,
            harmonics: f32s(g, "m_source.l_linear.weight", HARMONICS)?,
            bias: f32s(g, "m_source.l_linear.bias", 1)?[0],
            entry: conv(g, "conv_pre", MELS, D, SHAPE_AHEAD + 1)?,
            ups,
            post: conv(g, "conv_post", inp, 2 * BINS, 7)?,
            buzz: set("nsf_alpha", 0.1)?,
            hiss: set("nsf_sigma", 0.003)?,
            lowest: set("nsf_voiced_threshold", 10.0)?,
            limit: set("audio_limit", 0.99)?,
        })
    }

    /// The pitch in Hz of the frames that `x` has enough steps for.
    fn pitch(&self, x: &Grid, m: &mut Memory) -> Vec<f32> {
        m.rewind();
        let elu = |mut x: Grid| {
            x.each_row(|_, r| r.iter_mut().for_each(|v| *v = if *v < 0.0 { v.exp_m1() } else { *v }));
            x
        };
        let mut x = elu(self.pitch[0].run(x, 0, 1));
        for c in &self.pitch[1..] {
            x = elu(causal(c, &x, 1, m));
        }
        self.pitch_out.run(&x, 0, 1).x.iter().map(|v| v.abs()).collect()
    }

    /// Appends the source signal of frames with this pitch.
    fn add_source(&self, pitch: &[f32], s: &mut State) {
        let from = s.source.len();
        s.source.resize(from + pitch.len() * SAMPLES, 0.0);
        for (f, out) in pitch.iter().zip(s.source[from..].chunks_exact_mut(SAMPLES)) {
            let voiced = *f > self.lowest;
            let mut tone = self.bias;
            for (h, t) in s.turns.iter_mut().enumerate() {
                let step = (f * (h + 1) as f32 / super::SAMPLE_RATE as f32).rem_euclid(1.0);
                *t = (*t + step as f64 * SAMPLES as f64).rem_euclid(1.0);
                if voiced {
                    let wave = (*t * 2.0 * std::f64::consts::PI).sin() as f32;
                    tone += self.harmonics[h] * self.buzz * wave;
                }
            }
            let hiss = if voiced { self.hiss } else { self.buzz / 3.0 };
            let (first, noise) = (s.sourced * SAMPLES, &s.noise);
            out.par_chunks_mut(120).enumerate().for_each(|(i, out)| {
                for (j, o) in out.iter_mut().enumerate() {
                    let at = first + i * 120 + j;
                    let n: f32 = (0..HARMONICS).map(|h| self.harmonics[h] * noise.at(at, h)).sum();
                    *o = (tone + hiss * n).tanh();
                }
            });
            s.sourced += 1;
        }
    }

    /// The next spectra of the source, up to number `to`: real and imaginary parts, `[18][spectrum]`.
    fn spectra(&self, to: usize, s: &mut State) -> Grid {
        let (win, (cos, sin)) = (window(), turn());
        let end = s.source_from + s.source.len();
        let mut steps = vec![0f32; (to - s.spectra) * 2 * BINS];
        let (from, start, source) = (s.spectra, s.source_from, &s.source);
        steps.par_chunks_mut(2 * BINS).enumerate().for_each(|(i, out)| {
            let mut frame = [0f32; N_FFT];
            for (j, v) in frame.iter_mut().enumerate() {
                // Mirrored at both ends of the signal.
                let at = ((from + i) * HOP + j).abs_diff(N_FFT / 2);
                let at = if at < end { at } else { 2 * (end - 1) - at };
                *v = source[at - start] * win[j];
            }
            for k in 0..BINS {
                for (j, v) in frame.iter().enumerate() {
                    out[k] += v * cos[k * j % N_FFT];
                    out[BINS + k] -= v * sin[k * j % N_FFT];
                }
            }
        });
        s.spectra = to;
        // The next one starts here; the mirrored end needs the samples before it.
        let keep = (to * HOP).saturating_sub(N_FFT).max(start);
        s.source.drain(..(keep - start).min(s.source.len()));
        s.source_from = keep;
        Grid::from_steps(&steps, 2 * BINS)
    }

    /// Adds up the spectra (log sizes, then angles) and gives the samples that are complete; all of them at the `last`.
    fn overlap(&self, x: &Grid, last: bool, s: &mut State) -> Vec<f32> {
        let (win, (cos, sin)) = (window(), turn());
        let mut frames = vec![0f32; x.len * N_FFT];
        frames.par_chunks_mut(N_FFT).enumerate().for_each(|(f, out)| {
            let bins: [(f32, f32); BINS] = std::array::from_fn(|k| {
                let size = x.row(k)[f].exp().min(LOUDEST) * if k == 0 || k == N_FFT / 2 { 1.0 } else { 2.0 };
                let angle = x.row(BINS + k)[f].sin();
                (size * angle.cos(), size * angle.sin())
            });
            for (i, o) in out.iter_mut().enumerate() {
                let sum: f32 = (0..BINS)
                    .map(|k| bins[k].0 * cos[k * i % N_FFT] - bins[k].1 * sin[k * i % N_FFT])
                    .sum();
                *o = sum / N_FFT as f32 * win[i];
            }
        });
        let mut out = Vec::with_capacity(x.len * HOP + N_FFT);
        s.sum.resize(N_FFT, 0.0);
        s.weight.resize(N_FFT, 0.0);
        let give = |s: &mut State, n: usize, out: &mut Vec<f32>| {
            for i in 0..n {
                // The first half window lies before the first sample.
                if s.skipped < N_FFT / 2 {
                    s.skipped += 1;
                } else {
                    out.push((s.sum[i] / s.weight[i]).clamp(-self.limit, self.limit));
                }
            }
            s.sum.drain(..n);
            s.weight.drain(..n);
        };
        for frame in frames.chunks_exact(N_FFT) {
            // Nothing after this frame's start is complete, and everything before is.
            for i in 0..N_FFT {
                s.sum[i] += frame[i];
                s.weight[i] += win[i] * win[i];
            }
            give(s, HOP, &mut out);
            s.sum.resize(N_FFT, 0.0);
            s.weight.resize(N_FFT, 0.0);
        }
        if last {
            // The centre of the last frame is where the speech ends.
            give(s, N_FFT / 2 - HOP, &mut out);
        }
        out
    }

    /// The speech that these frames `[mel][frame]` complete. After the `last` ones everything is out, `SAMPLES` per frame.
    pub fn run(&self, mel: &Grid, last: bool, s: &mut State) -> Result<Vec<f32>, EngineError> {
        for m in [&mut s.pitch_mel, &mut s.shape_mel] {
            m.ch = MELS;
            *m = join(m, mel);
        }
        let ready = |m: &Grid, ahead: usize| if last { m.len } else { m.len.saturating_sub(ahead) };
        let n = ready(&s.pitch_mel, PITCH_AHEAD);
        if n > 0 {
            let x = if last {
                join(&s.pitch_mel, &Grid::new(MELS, PITCH_AHEAD))
            } else {
                s.pitch_mel.clone()
            };
            let pitch = self.pitch(&x, &mut s.pitch);
            #[cfg(test)]
            let pitch = if s.known_pitch.is_empty() {
                pitch
            } else {
                s.known_pitch.drain(..n).collect()
            };
            if pitch.iter().any(|v| !v.is_finite()) {
                return Err(bad("the vocoder's pitch is not a number"));
            }
            self.add_source(&pitch, s);
            s.pitch_mel = part(&s.pitch_mel, n, s.pitch_mel.len);
        }
        // The shape waits for the source too, which has fewer steps ahead of it, so it is never short.
        let n = ready(&s.shape_mel, SHAPE_AHEAD);
        if n == 0 {
            return Ok(Vec::new());
        }
        let x = if last {
            join(&s.shape_mel, &Grid::new(MELS, SHAPE_AHEAD))
        } else {
            s.shape_mel.clone()
        };
        s.shape_mel = part(&s.shape_mel, n, s.shape_mel.len);
        let start = s.shaped == 0;
        s.shaped += n;
        let spectra = self.spectra(s.shaped * RATE + 1, s);
        s.shape.rewind();
        let mut x = self.entry.run(&x, 0, 1);
        for (i, u) in self.ups.iter().enumerate() {
            x = u.run(x, &spectra, start && i + 1 == self.ups.len(), &mut s.shape);
        }
        x.leaky_relu(0.01);
        let x = causal(&self.post, &x, 1, &mut s.shape);
        let out = self.overlap(&x, last, s);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(bad("the vocoder's output is not a number"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vocoder alone, on the reference's spectrogram.
    /// `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files> OCAK_TEST_MINICPMO_T2W=<fixture.gguf>`.
    #[test]
    #[ignore]
    fn vocoder_matches_the_reference() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let f = GgufFile::open(var("OCAK_TEST_MINICPMO_T2W")).unwrap();
        let get = |n: &str| f.try_tensor_to_f32(f.tensor(n).unwrap()).unwrap();
        let g = GgufFile::open(format!("{}/token2wav-gguf/causal_hift.gguf", var("OCAK_TEST_MINICPMO_SPEECH"))).unwrap();
        let v = Vocoder::load(&g).unwrap();
        let pieces = f.get_u64("pieces").unwrap() as usize;
        let mut mel = Grid::new(MELS, 0);
        for i in 0..pieces {
            let x = get(&format!("{i}.mel"));
            let len = x.len() / MELS;
            mel = join(&mel, &Grid { ch: MELS, len, x });
        }
        let pitch = v.pitch(&join(&mel, &Grid::new(MELS, PITCH_AHEAD)), &mut Memory::default());
        let want = get("f0");
        assert_eq!(pitch.len(), want.len());
        let worst = pitch.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let lowest = v.lowest;
        let near = want.iter().map(|v| (v - lowest).abs()).fold(f32::MAX, f32::min);
        println!("pitch differs by at most {worst:.1e} Hz; closest to the voiced limit: {near:.2} Hz");
        let theirs: Vec<f32> = (0..pieces).flat_map(|i| get(&format!("{i}.pcm"))).collect();
        let noise = Hiss::Table(std::sync::Arc::new(get("source_noise")));
        // A pitch that differs a little shifts the waves more and more; with the same pitch only rounding is left.
        for (name, known_pitch, limit) in [("own", Vec::new(), 0.01), ("reference's", want, 1e-4)] {
            let mut s = State {
                noise: noise.clone(),
                known_pitch,
                ..State::default()
            };
            let got = v.run(&mel, true, &mut s).unwrap();
            assert_eq!(got.len(), theirs.len());
            let d: f64 = got.iter().zip(&theirs).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let rel = (d / theirs.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt();
            println!("speech with the {name} pitch: rel {rel:.1e} (SNR {:.0} dB)", -20.0 * rel.log10());
            assert!(rel < limit);
        }
    }
}
