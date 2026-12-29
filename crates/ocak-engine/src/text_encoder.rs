//! Text encoders: BERT-style models that turn a text into an embedding, or a query and a document into a score
//! (rerankers). They run on the CPU. Graph as in llama.cpp's `models/bert.cpp` (MIT).

use crate::audio::conformer::f32s;
use crate::audio::conv::{Conv, Grid};
use crate::engine::EmbedInput;
use crate::exec::EngineError;
use crate::gemma_encoder::{is_gemma_encoder, GemmaEncoder};
use ocak_gguf::GgufFile;
use ocak_tok::Tokenizer;
use rayon::prelude::*;
use std::path::Path;

/// Tokens of the texts that run at the same time: memory grows with them.
const TOGETHER: usize = 16384;
/// Queries of an attention head that run at the same time.
const QUERIES: usize = 1024;
/// The same for attention with a window.
const WINDOW_QUERIES: usize = 240;

pub(crate) fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Unsupported(format!("text encoder: {}", m.into()))
}

/// LayerNorm over the channels of every step.
pub(crate) struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub eps: f32,
}

impl Norm {
    pub fn load(g: &GgufFile, w: &str, b: &str, d: usize, eps: f32) -> Result<Self, EngineError> {
        Ok(Self {
            w: f32s(g, w, d)?,
            b: f32s(g, b, d)?,
            eps,
        })
    }

    pub fn run(&self, x: &mut Grid) {
        let mut mean = vec![0f32; x.len];
        for r in x.x.chunks_exact(x.len) {
            mean.iter_mut().zip(r).for_each(|(m, v)| *m += v);
        }
        let n = 1.0 / x.ch as f32;
        mean.iter_mut().for_each(|m| *m *= n);
        let mut k = vec![0f32; x.len];
        for r in x.x.chunks_exact(x.len) {
            for ((k, v), m) in k.iter_mut().zip(r).zip(&mean) {
                *k += (v - m) * (v - m);
            }
        }
        k.iter_mut().for_each(|k| *k = 1.0 / (*k * n + self.eps).sqrt());
        x.each_row(|c, r| {
            for ((v, m), k) in r.iter_mut().zip(&mean).zip(&k) {
                *v = (*v - m) * k * self.w[c] + self.b[c];
            }
        });
    }
}

pub(crate) fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (std::f32::consts::FRAC_2_PI.sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// How `attention` works: heads of the queries, heads of keys and values (each serves as many query heads), what the
/// scores are multiplied by, and how far a step sees to each side (`None`: everything).
pub(crate) struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub scale: f32,
    pub window: Option<usize>,
}

impl Attention {
    /// Every step sees all steps, and every query head has its keys.
    pub fn plain(width: usize, heads: usize) -> Self {
        Self {
            heads,
            kv_heads: heads,
            scale: 1.0 / ((width / heads) as f32).sqrt(),
            window: None,
        }
    }
}

/// Attention of the steps to one another.
pub(crate) fn attention(q: &Grid, k: &Grid, v: &Grid, how: &Attention) -> Grid {
    let (n, hd, scale) = (q.len, q.ch / how.heads, how.scale);
    // With a window, few queries at a time: only the keys that some of them see are read.
    let (step, sees) = match how.window {
        Some(w) if w < n => (WINDOW_QUERIES, w),
        _ => (QUERIES, n),
    };
    let mut out = Grid::new(q.ch, n);
    out.x.par_chunks_mut(hd * n).enumerate().for_each(|(h, o)| {
        let kv = h * how.kv_heads / how.heads;
        let row = |g: &'_ Grid, c: usize, t: usize| g.x[(kv * hd + c) * n + t];
        let pack = |keys: std::ops::Range<usize>| {
            (
                Conv::from_fn(keys.len(), hd, 1, Vec::new(), |t, c, _| row(k, c, keys.start + t)),
                Conv::from_fn(hd, keys.len(), 1, Vec::new(), |c, t, _| row(v, c, keys.start + t)),
            )
        };
        let all = (sees == n).then(|| pack(0..n));
        for from in (0..n).step_by(step) {
            let len = step.min(n - from);
            let seen = from.saturating_sub(sees)..(from + len).saturating_add(sees).min(n);
            let some;
            let (keys, values) = match &all {
                Some(a) => a,
                None => {
                    some = pack(seen.clone());
                    &some
                }
            };
            let mut part = Grid::new(hd, len);
            for (c, r) in part.x.chunks_exact_mut(len).enumerate() {
                r.copy_from_slice(&q.row(h * hd + c)[from..from + len]);
            }
            // Scores `[key][query]`, then a softmax over the keys.
            let mut s = keys.run(&part, 0, 1);
            if sees < n {
                for (key, r) in s.x.chunks_exact_mut(len).enumerate() {
                    // The queries `key - sees ..= key + sees` see this key.
                    let key = seen.start + key;
                    let first = key.saturating_sub(sees).saturating_sub(from).min(len);
                    let end = (key + sees + 1).saturating_sub(from).min(len);
                    r[..first].fill(f32::NEG_INFINITY);
                    r[end..].fill(f32::NEG_INFINITY);
                }
            }
            let mut max = vec![f32::MIN; len];
            for r in s.x.chunks_exact(len) {
                max.iter_mut().zip(r).for_each(|(m, v)| *m = m.max(*v));
            }
            let mut total = vec![0f32; len];
            for r in s.x.chunks_exact_mut(len) {
                for ((v, m), t) in r.iter_mut().zip(&max).zip(&mut total) {
                    *v = ((*v - m) * scale).exp();
                    *t += *v;
                }
            }
            for r in s.x.chunks_exact_mut(len) {
                r.iter_mut().zip(&total).for_each(|(v, t)| *v /= t);
            }
            let y = values.run(&s, 0, 1);
            for (r, y) in o.chunks_exact_mut(n).zip(y.x.chunks_exact(len)) {
                r[from..from + len].copy_from_slice(y);
            }
        }
    });
    out
}

pub(crate) fn linear(g: &GgufFile, name: &str, inp: usize, out: usize) -> Result<Conv, EngineError> {
    let bias = format!("{name}.bias");
    let bias = if g.tensor(&bias).is_some() {
        f32s(g, &bias, out)?
    } else {
        Vec::new()
    };
    Ok(Conv::new(&f32s(g, &format!("{name}.weight"), inp * out)?, bias, out, inp, 1))
}

struct Layer {
    /// Queries, keys and values: one matrix, or three.
    qkv: Vec<Conv>,
    out: Conv,
    n1: Norm,
    up: Conv,
    /// Nomic's feed-forward network has a gate (SiLU) in place of GELU.
    gate: Option<Conv>,
    down: Conv,
    n2: Norm,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pooling {
    Mean,
    First,
    Last,
}

/// What makes a score of the pooled state.
struct Head {
    dense: Option<Conv>,
    out: Conv,
}

enum Body {
    Bert(Bert),
    Gemma(GemmaEncoder),
}

/// A loaded text encoder.
pub struct TextEncoder {
    file: GgufFile,
    tok: Tokenizer,
    d: usize,
    /// Longest input.
    ctx: usize,
    body: Body,
    pooling: Pooling,
    /// Matrices on the pooled state (`dense_2`, `dense_3`, `output`).
    project: Vec<Conv>,
    head: Option<Head>,
}

struct Bert {
    d: usize,
    heads: usize,
    /// `[position][d]`; empty for models with rotary positions.
    positions: Vec<f32>,
    rope_base: f32,
    /// `[type][d]`: the first text, and the second one of a pair.
    types: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
}

fn size(g: &GgufFile, key: &str, max: usize) -> Result<usize, EngineError> {
    match g.arch_u64(key) {
        Some(v) if v >= 1 && v <= max as u64 => Ok(v as usize),
        v => Err(bad(format!("odd {key}: {v:?}"))),
    }
}

impl Bert {
    /// The model and the longest input.
    fn load(g: &GgufFile, d: usize, rotary: bool) -> Result<(Self, usize), EngineError> {
        let ff = size(g, "feed_forward_length", 65536)?;
        let heads = size(g, "attention.head_count", 256)?;
        let n_layers = size(g, "block_count", 256)?;
        if !d.is_multiple_of(heads) || (rotary && !(d / heads).is_multiple_of(2)) {
            return Err(bad(format!("{heads} heads for a width of {d}")));
        }
        if g.arch_u64("attention.head_count_kv").is_some_and(|k| k != heads as u64) {
            return Err(bad("grouped keys"));
        }
        if g.arch_u64("expert_count").is_some_and(|n| n > 0) {
            return Err(bad("experts"));
        }
        let eps = g.arch_f64("attention.layer_norm_epsilon").unwrap_or(1e-12) as f32;
        let mut ctx = size(g, "context_length", 1 << 20)?;
        let mut positions = Vec::new();
        if !rotary {
            let rows = g.tensor("position_embd.weight").map_or(0, |t| t.ne[1]).min(1 << 20) as usize;
            positions = f32s(g, "position_embd.weight", rows * d)?;
            ctx = ctx.min(rows);
        }
        let types = match g.tensor("token_types.weight") {
            Some(t) => f32s(g, "token_types.weight", (t.ne[1].clamp(1, 16) as usize) * d)?,
            None => Vec::new(),
        };
        let norm = |name: &str| Norm::load(g, &format!("{name}.weight"), &format!("{name}.bias"), d, eps);
        let layer = |i: usize| {
            let n = |s: &str| format!("blk.{i}.{s}");
            let gate = n("ffn_gate");
            Ok(Layer {
                qkv: if g.tensor(&n("attn_qkv.weight")).is_some() {
                    vec![linear(g, &n("attn_qkv"), d, 3 * d)?]
                } else {
                    let one = |s: &str| linear(g, &n(s), d, d);
                    vec![one("attn_q")?, one("attn_k")?, one("attn_v")?]
                },
                out: linear(g, &n("attn_output"), d, d)?,
                n1: norm(&n("attn_output_norm"))?,
                up: linear(g, &n("ffn_up"), d, ff)?,
                gate: rotary.then(|| linear(g, &gate, d, ff)).transpose()?,
                down: linear(g, &n("ffn_down"), ff, d)?,
                n2: norm(&n("layer_output_norm"))?,
            })
        };
        let bert = Self {
            d,
            heads,
            positions,
            rope_base: g.arch_f64("rope.freq_base").unwrap_or(10000.0) as f32,
            types,
            norm: norm("token_embd_norm")?,
            layers: (0..n_layers).into_par_iter().map(layer).collect::<Result<_, EngineError>>()?,
        };
        Ok((bert, ctx))
    }

    /// The last hidden states from the token embeddings, `[step][d]`. `second`: where the second text of a pair starts.
    fn run(&self, mut x: Vec<f32>, second: usize) -> Grid {
        let d = self.d;
        for (t, x) in x.chunks_exact_mut(d).enumerate() {
            let kind = usize::from(t >= second && self.types.len() >= 2 * d);
            let mut add = |table: &[f32], i: usize| {
                if let Some(r) = table.get(i * d..(i + 1) * d) {
                    x.iter_mut().zip(r).for_each(|(x, v)| *x += v);
                }
            };
            add(&self.types, kind);
            add(&self.positions, t);
        }
        let mut x = Grid::from_steps(&x, d);
        self.norm.run(&mut x);
        for l in &self.layers {
            let mut parts: Vec<Grid> = l.qkv.iter().map(|c| c.run(&x, 0, 1)).collect();
            if let [all] = &parts[..] {
                let cut = |g: &[f32]| Grid {
                    ch: d,
                    len: x.len,
                    x: g.to_vec(),
                };
                parts = all.x.chunks_exact(d * x.len).map(cut).collect();
            }
            if self.positions.is_empty() {
                rotate(&mut parts[0], self.d / self.heads, self.rope_base);
                rotate(&mut parts[1], self.d / self.heads, self.rope_base);
            }
            let mut y = l.out.run(
                &attention(&parts[0], &parts[1], &parts[2], &Attention::plain(self.d, self.heads)),
                0,
                1,
            );
            drop(parts);
            y.add(&x);
            l.n1.run(&mut y);
            let mut f = l.up.run(&y, 0, 1);
            match &l.gate {
                Some(gate) => {
                    let gate = gate.run(&y, 0, 1);
                    f.each_row(|c, r| r.iter_mut().zip(gate.row(c)).for_each(|(v, g)| *v *= g / (1.0 + (-g).exp())));
                }
                None => f.each_row(|_, r| r.iter_mut().for_each(|v| *v = gelu(*v))),
            }
            x = l.down.run(&f, 0, 1);
            x.add(&y);
            l.n2.run(&mut x);
        }
        x
    }
}

impl TextEncoder {
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let g = GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?;
        let arch = g.architecture().unwrap_or_default().to_string();
        if !matches!(arch.as_str(), "bert" | "nomic-bert") && !is_gemma_encoder(&arch) {
            return Err(bad(format!("architecture {arch:?}")));
        }
        let d = size(&g, "embedding_length", 16384)?;
        let tok = Tokenizer::from_gguf(&g).map_err(|e| bad(e.to_string()))?;
        let wide = g.tensor("token_embd.weight").ok_or_else(|| bad("no token embeddings"))?;
        if wide.ne[0] != d as u64 || (wide.ne[1] as usize) < tok.n_vocab() || !wide.ty.dequant_supported() {
            return Err(bad(format!("token embeddings {:?} {}", wide.ne, wide.ty.name())));
        }
        let gemma = is_gemma_encoder(&arch);
        let (body, ctx) = if gemma {
            // EmbeddingGemma 2 says 262144, which would need gigabytes and minutes here.
            let ctx = size(&g, "context_length", 1 << 20)?.min(TOGETHER);
            (Body::Gemma(GemmaEncoder::load(&g, d)?), ctx)
        } else {
            let (bert, ctx) = Bert::load(&g, d, arch == "nomic-bert")?;
            (Body::Bert(bert), ctx)
        };
        if ctx < 8 {
            return Err(bad(format!("a context of {ctx} tokens")));
        }
        let head = match g.tensor("cls.output.weight") {
            Some(t) => {
                let labels = t.ne[1].clamp(1, 1024) as usize;
                if g.tensor("cls.weight").is_none() {
                    // Older conversions of BERT rerankers dropped it.
                    eprintln!("ocak: this reranker's file has no `cls.weight`; if its scores are poor, look for a newer conversion");
                }
                if let Some(a) = g.arch_str("classifier.activation") {
                    if a != "tanh" {
                        return Err(bad(format!("classifier activation {a}")));
                    }
                }
                Some(Head {
                    dense: g.tensor("cls.weight").map(|_| linear(&g, "cls", d, d)).transpose()?,
                    out: linear(&g, "cls.output", d, labels)?,
                })
            }
            None => None,
        };
        let pooling = match g.arch_u64("pooling_type") {
            Some(1) => Pooling::Mean,
            Some(2 | 4) => Pooling::First,
            Some(3) => Pooling::Last,
            None | Some(0) if head.is_some() => Pooling::First,
            None | Some(0) => Pooling::Mean,
            Some(p) => return Err(bad(format!("pooling type {p}"))),
        };
        // One after another, each as wide as the one before it puts out.
        let mut project = Vec::new();
        let mut width = d;
        for name in ["dense_2", "dense_3", "output"] {
            if name == "output" && arch != "gemma-embedding2" {
                continue;
            }
            if let Some(t) = g.tensor(&format!("{name}.weight")) {
                let out = t.ne[1].clamp(1, 65536) as usize;
                project.push(linear(&g, name, width, out)?);
                width = out;
            }
        }
        Ok(Self {
            d,
            ctx,
            body,
            pooling,
            project,
            head,
            tok,
            file: g,
        })
    }

    /// Whether the model scores pairs of texts. Others make embeddings.
    pub fn is_reranker(&self) -> bool {
        self.head.is_some()
    }

    /// The most tokens of an input; what is longer is cut.
    pub fn max_tokens(&self) -> usize {
        self.ctx
    }

    /// The embedding of every input, scaled to length 1, and the number of its tokens.
    pub fn embed(&self, inputs: &[EmbedInput]) -> Result<Vec<(Vec<f32>, usize)>, EngineError> {
        if self.is_reranker() {
            return Err(bad("this model scores documents (/v1/rerank) and makes no embeddings"));
        }
        let tokens = |i: &EmbedInput| match i {
            EmbedInput::Text(t) => self.tok.encode_for_encoder(t, None, self.ctx),
            EmbedInput::Tokens(t) => {
                let t = self.tok.cut_tokens(t, self.ctx);
                let n = t.len();
                (t, n)
            }
        };
        let inputs: Vec<_> = inputs.par_iter().map(tokens).collect();
        self.each(&inputs, |x| {
            let mut v = self.pool(x);
            for p in &self.project {
                v = p.run(&Grid::from_steps(&v, p.inp), 0, 1).x;
            }
            crate::engine::normalize(&mut v);
            v
        })
    }

    /// How well every document answers the query, as the model gives it (any number; higher is better), and the number
    /// of tokens read for it.
    pub fn score(&self, query: &str, documents: &[String]) -> Result<Vec<(f32, usize)>, EngineError> {
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| bad("this model makes embeddings and cannot score documents"))?;
        let inputs: Vec<_> = documents
            .par_iter()
            .map(|t| self.tok.encode_for_encoder(query, Some(t), self.ctx))
            .collect();
        self.each(&inputs, |x| {
            let mut x = Grid::from_steps(&self.pool(x), self.d);
            if let Some(c) = &head.dense {
                x = c.run(&x, 0, 1);
                x.x.iter_mut().for_each(|v| *v = v.tanh());
            }
            head.out.run(&x, 0, 1).x[0]
        })
    }

    /// Runs the inputs, some at the same time, and `f` on the last state of each.
    fn each<T: Send>(&self, inputs: &[(Vec<u32>, usize)], f: impl Fn(&Grid) -> T + Sync) -> Result<Vec<(T, usize)>, EngineError> {
        let mut out = Vec::with_capacity(inputs.len());
        let mut rest = inputs;
        while !rest.is_empty() {
            let mut sum = 0;
            let n = rest
                .iter()
                .take_while(|(t, _)| {
                    sum += t.len();
                    sum <= TOGETHER
                })
                .count()
                .max(1);
            let (now, later) = rest.split_at(n);
            let done: Result<Vec<_>, _> = now
                .par_iter()
                .map(|(t, second)| Ok::<_, EngineError>((f(&self.run(t, *second)?), t.len())))
                .collect();
            out.extend(done?);
            rest = later;
        }
        Ok(out)
    }

    fn pool(&self, x: &Grid) -> Vec<f32> {
        (0..x.ch)
            .map(|c| match self.pooling {
                Pooling::Mean => x.row(c).iter().sum::<f32>() / x.len as f32,
                Pooling::First => x.row(c)[0],
                Pooling::Last => x.row(c)[x.len - 1],
            })
            .collect()
    }

    /// The last hidden states. `second`: where the second text of a pair starts.
    fn run(&self, tokens: &[u32], second: usize) -> Result<Grid, EngineError> {
        if tokens.is_empty() {
            return Err(bad("nothing to read"));
        }
        let d = self.d;
        let wide = self.file.tensor("token_embd.weight").ok_or_else(|| bad("no token embeddings"))?;
        let (bytes, row) = (self.file.tensor_data(wide), wide.row_bytes());
        let mut x = vec![0f32; tokens.len() * d];
        for (id, x) in tokens.iter().zip(x.chunks_exact_mut(d)) {
            let at = *id as usize * row;
            let r = bytes.get(at..at + row).ok_or_else(|| bad(format!("token {id}")))?;
            ocak_gguf::quant::dequantize_row(wide.ty, r, x, d);
        }
        Ok(match &self.body {
            Body::Bert(b) => b.run(x, second),
            Body::Gemma(m) => m.run(Grid::from_steps(&x, d)),
        })
    }
}

/// Rotary positions: channel `c` of a head turns with channel `c + half`.
pub(crate) fn rotate(x: &mut Grid, hd: usize, base: f32) {
    let (n, half) = (x.len, hd / 2);
    x.x.par_chunks_mut(hd * n).for_each(|head| {
        let (a, b) = head.split_at_mut(half * n);
        for (c, (a, b)) in a.chunks_exact_mut(n).zip(b.chunks_exact_mut(n)).enumerate() {
            let step = base.powf(-2.0 * c as f32 / hd as f32);
            for (t, (a, b)) in a.iter_mut().zip(b).enumerate() {
                let (sin, cos) = (t as f32 * step).sin_cos();
                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Attention as the formula says, one number at a time.
    fn slow(q: &Grid, k: &Grid, v: &Grid, how: &Attention) -> Grid {
        let (n, hd) = (q.len, q.ch / how.heads);
        let mut out = Grid::new(q.ch, n);
        for h in 0..how.heads {
            let kv = h * how.kv_heads / how.heads;
            for t in 0..n {
                let sees = |u: usize| how.window.is_none_or(|w| u.abs_diff(t) <= w);
                let score = |u: usize| (0..hd).map(|c| q.row(h * hd + c)[t] * k.row(kv * hd + c)[u]).sum::<f32>() * how.scale;
                let e: Vec<f32> = (0..n).map(|u| if sees(u) { score(u).exp() } else { 0.0 }).collect();
                let sum: f32 = e.iter().sum();
                for c in 0..hd {
                    out.x[(h * hd + c) * n + t] = (0..n).map(|u| e[u] / sum * v.row(kv * hd + c)[u]).sum();
                }
            }
        }
        out
    }

    #[test]
    fn attention_with_window_and_shared_keys() {
        let grid = |ch: usize, n: usize, s: usize| {
            let mut g = Grid::new(ch, n);
            let x = |i: usize| ((i * 7919 + s * 104_729) % 2003) as f32 / 1001.0 - 1.0;
            g.x.iter_mut().enumerate().for_each(|(i, v)| *v = x(i));
            g
        };
        for (n, window) in [
            (1, Some(3)),
            (50, None),
            (50, Some(0)),
            (50, Some(7)),
            (50, Some(100)),
            (700, Some(33)),
            (700, Some(400)),
        ] {
            let how = Attention {
                heads: 6,
                kv_heads: 2,
                scale: 0.7,
                window,
            };
            let (q, k, v) = (grid(48, n, 1), grid(16, n, 2), grid(16, n, 3));
            let (a, b) = (attention(&q, &k, &v, &how), slow(&q, &k, &v, &how));
            let far = a.x.iter().zip(&b.x).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(far < 1e-4, "{n} steps, window {window:?}: {far}");
        }
    }
}
