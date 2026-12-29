//! EmbeddingGemma (300M) and EmbeddingGemma 2 on the CPU: Gemma layers in which every token sees the ones before and after
//! it. Graphs as in llama.cpp's `models/gemma-embedding.cpp` and `gemma-embedding2.cpp` (MIT). The text part only: the
//! picture and audio towers of the second one are in a file of their own.

use crate::audio::conformer::f32s;
use crate::audio::conv::{Conv, Grid};
use crate::exec::EngineError;
use crate::text_encoder::{attention, bad, gelu, linear, rotate, Attention};
use ocak_gguf::GgufFile;
use rayon::prelude::*;

pub(crate) fn is_gemma_encoder(arch: &str) -> bool {
    matches!(arch, "gemma-embedding" | "gemma-embedding2")
}

/// EmbeddingGemma 2: `x += norm(down(gelu(gate(x)) * input of this layer))`, then `x *= scale`.
struct PerLayer {
    gate: Conv,
    down: Conv,
    norm: Vec<f32>,
    scale: f32,
}

struct Layer {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    /// How far a token sees to each side.
    window: Option<usize>,
    rope_base: f32,
    norm: Vec<f32>,
    q: Conv,
    k: Conv,
    v: Conv,
    out: Conv,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    up: Conv,
    gate: Conv,
    down: Conv,
    post_ffn_norm: Vec<f32>,
    per_layer: Option<PerLayer>,
}

pub(crate) struct GemmaEncoder {
    d: usize,
    eps: f32,
    second: bool,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    /// The inputs of all layers from the token's embedding, and their norm.
    per_layer: Option<(Conv, Vec<f32>)>,
}

/// RMS norm over every `w.len()` (or `group`) channels of a step.
fn rms_norm(x: &mut Grid, group: usize, w: Option<&[f32]>, eps: f32) {
    let n = x.len;
    x.x.par_chunks_mut(group * n).for_each(|g| {
        let mut k = vec![0f32; n];
        for r in g.chunks_exact(n) {
            k.iter_mut().zip(r).for_each(|(k, v)| *k += v * v);
        }
        k.iter_mut().for_each(|k| *k = 1.0 / (*k / group as f32 + eps).sqrt());
        for (c, r) in g.chunks_exact_mut(n).enumerate() {
            let w = w.map_or(1.0, |w| w[c]);
            r.iter_mut().zip(&k).for_each(|(v, k)| *v *= k * w);
        }
    });
}

impl GemmaEncoder {
    pub fn load(g: &GgufFile, d: usize) -> Result<Self, EngineError> {
        let arch = g.architecture().unwrap_or_default();
        let second = arch == "gemma-embedding2";
        // A number for every layer, or one for all.
        let each = |key: &str, i: usize, max: usize| {
            let v = match g.ints(&format!("{arch}.{key}")) {
                Some(a) => a.get(i).copied().and_then(|v| u64::try_from(v).ok()),
                None => g.arch_u64(key),
            };
            match v {
                Some(v) if v >= 1 && v <= max as u64 => Ok(v as usize),
                v => Err(bad(format!("odd {key}: {v:?}"))),
            }
        };
        let n_layers = each("block_count", 0, 256)?;
        let ff = each("feed_forward_length", 0, 65536)?;
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let sees = each("attention.sliding_window", 0, 1 << 20)? / 2;
        let pattern = g
            .ints(&format!("{arch}.attention.sliding_window_pattern"))
            .filter(|p| p.len() >= n_layers);
        let per_layer = if second {
            Some(each("embedding_length_per_layer_input", 0, 4096)?)
        } else {
            None
        };
        if g.arch_u64("attention.shared_kv_layers").is_some_and(|n| n > 0) {
            return Err(bad("layers that share keys"));
        }
        let layer = |i: usize| {
            let n = |s: &str| format!("blk.{i}.{s}");
            let local = pattern.as_ref().map_or(i % 6 < 5, |p| p[i] != 0);
            let hd = match g.arch_u64("attention.key_length_swa") {
                Some(_) if local => each("attention.key_length_swa", 0, 8192)?,
                _ => each("attention.key_length", 0, 8192)?,
            };
            let heads = each("attention.head_count", i, 256)?;
            let kv_heads = each("attention.head_count_kv", i, 256)?;
            if !heads.is_multiple_of(kv_heads) || !hd.is_multiple_of(2) {
                return Err(bad(format!("{heads} heads with {kv_heads} keys of {hd}")));
            }
            let (global, swa) = (g.arch_f64("rope.freq_base"), g.arch_f64("rope.freq_base_swa"));
            let norm = |s: &str, d: usize| f32s(g, &n(&format!("{s}.weight")), d);
            Ok(Layer {
                heads,
                kv_heads,
                head_dim: hd,
                window: local.then_some(sees),
                rope_base: if local { swa.unwrap_or(1e4) } else { global.unwrap_or(1e6) } as f32,
                norm: norm("attn_norm", d)?,
                q: linear(g, &n("attn_q"), d, heads * hd)?,
                k: linear(g, &n("attn_k"), d, kv_heads * hd)?,
                v: linear(g, &n("attn_v"), d, kv_heads * hd)?,
                out: linear(g, &n("attn_output"), heads * hd, d)?,
                q_norm: norm("attn_q_norm", hd)?,
                k_norm: norm("attn_k_norm", hd)?,
                post_norm: norm("post_attention_norm", d)?,
                ffn_norm: norm("ffn_norm", d)?,
                up: linear(g, &n("ffn_up"), d, ff)?,
                gate: linear(g, &n("ffn_gate"), d, ff)?,
                down: linear(g, &n("ffn_down"), ff, d)?,
                post_ffn_norm: norm("post_ffw_norm", d)?,
                per_layer: per_layer
                    .map(|p| {
                        Ok::<_, EngineError>(PerLayer {
                            gate: linear(g, &n("inp_gate"), d, p)?,
                            down: linear(g, &n("proj"), p, d)?,
                            norm: norm("post_norm", d)?,
                            scale: norm("layer_output_scale", 1)?[0],
                        })
                    })
                    .transpose()?,
            })
        };
        Ok(Self {
            d,
            eps,
            second,
            layers: (0..n_layers).into_par_iter().map(layer).collect::<Result<_, EngineError>>()?,
            out_norm: f32s(g, "output_norm.weight", d)?,
            per_layer: match per_layer {
                Some(p) => Some((
                    linear(g, "per_layer_model_proj", d, p * n_layers)?,
                    f32s(g, "per_layer_proj_norm.weight", p)?,
                )),
                None => None,
            },
        })
    }

    /// The last hidden states from the token embeddings.
    pub fn run(&self, mut x: Grid) -> Grid {
        let eps = self.eps;
        // Of the embeddings as stored: the reference scales them first and takes the scale back afterwards.
        let inputs = self.per_layer.as_ref().map(|(proj, norm)| {
            let mut p = proj.run(&x, 0, 1);
            rms_norm(&mut p, norm.len(), Some(norm), eps);
            p
        });
        x.scale((self.d as f32).sqrt());
        for (i, l) in self.layers.iter().enumerate() {
            let mut n = x.clone();
            rms_norm(&mut n, self.d, Some(&l.norm), eps);
            let (mut q, mut k, mut v) = (l.q.run(&n, 0, 1), l.k.run(&n, 0, 1), l.v.run(&n, 0, 1));
            rms_norm(&mut q, l.head_dim, Some(&l.q_norm), eps);
            rms_norm(&mut k, l.head_dim, Some(&l.k_norm), eps);
            if self.second {
                rms_norm(&mut v, l.head_dim, None, eps);
            }
            rotate(&mut q, l.head_dim, l.rope_base);
            rotate(&mut k, l.head_dim, l.rope_base);
            let how = Attention {
                heads: l.heads,
                kv_heads: l.kv_heads,
                scale: if self.second { 1.0 } else { 1.0 / (l.head_dim as f32).sqrt() },
                window: l.window,
            };
            let mut y = l.out.run(&attention(&q, &k, &v, &how), 0, 1);
            rms_norm(&mut y, self.d, Some(&l.post_norm), eps);
            x.add(&y);
            let mut n = x.clone();
            rms_norm(&mut n, self.d, Some(&l.ffn_norm), eps);
            let (mut f, gate) = (l.up.run(&n, 0, 1), l.gate.run(&n, 0, 1));
            f.each_row(|c, r| r.iter_mut().zip(gate.row(c)).for_each(|(v, g)| *v *= gelu(*g)));
            let mut y = l.down.run(&f, 0, 1);
            rms_norm(&mut y, self.d, Some(&l.post_ffn_norm), eps);
            x.add(&y);
            if let (Some(p), Some(inputs)) = (&l.per_layer, &inputs) {
                let mut y = p.gate.run(&x, 0, 1);
                let first = i * y.ch;
                y.each_row(|c, r| r.iter_mut().zip(inputs.row(first + c)).for_each(|(v, i)| *v = gelu(*v) * i));
                let mut y = p.down.run(&y, 0, 1);
                rms_norm(&mut y, self.d, Some(&p.norm), eps);
                x.add(&y);
                x.scale(p.scale);
            }
        }
        rms_norm(&mut x, self.d, Some(&self.out_norm), eps);
        x
    }
}
