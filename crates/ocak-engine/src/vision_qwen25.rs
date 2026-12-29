//! Qwen2.5-VL vision encoder (`clip` mmproj, projector `qwen2.5vl_merger`), CPU reference version of llama.cpp
//! `tools/mtmd/models/qwen2vl.cpp`:
//!
//! - 14x14 patches without bias or learned positions; the two temporal kernels are summed (a still image repeats its frame).
//! - 32 blocks with RMS norms, 2D "vision" M-RoPE (as Qwen3-VL) and a SwiGLU with biases. Every `n_wa_pattern`-th block
//!   attends over the whole image, the others within windows of 8x8 patches.
//! - A last RMS norm, then the merger (`mm.0`, GELU, `mm.2`) on 2x2 patches.
//!
//! The rows are kept window by window, four patches of a 2x2 group after each other, so a window is a range of rows.

use crate::exec::EngineError;
use crate::nn::gelu_erf;
use crate::vision::{dot, VisionEmbeds};
use crate::vision_gemma::{req_f32, Lin};
use crate::vision_muse::attention_groups;
use ocak_gguf::GgufFile;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

pub(crate) const PATCH: usize = 14;
const TAPS: usize = 3 * PATCH * PATCH;
/// Side of an attention window in 2x2 groups (112 pixels).
const WINDOW: usize = 4;
pub(crate) const ROPE_BASE: f32 = 10000.0;

pub(crate) struct Block {
    pub(crate) ln1: Vec<f32>,
    pub(crate) qkv: [Lin; 3],
    pub(crate) o: Lin,
    pub(crate) ln2: Vec<f32>,
    pub(crate) gate: Lin,
    pub(crate) up: Lin,
    pub(crate) down: Lin,
}

pub struct Qwen25VisionEncoder {
    pub(crate) g: Arc<GgufFile>,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) eps: f32,
    full_every: usize,
    patch_w: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) post_ln: Vec<f32>,
    pub(crate) mm: [Lin; 2],
    mean: [f32; 3],
    std: [f32; 3],
}

/// The rows of an image: where they are in the picture, and the attention windows as `(first row, rows)`.
pub(crate) struct Rows {
    /// (row, column) of every patch.
    pub(crate) at: Vec<(usize, usize)>,
    pub(crate) windows: Vec<(usize, usize)>,
    /// Grid of the 2x2 groups.
    pub(crate) grid: (usize, usize),
}

impl Rows {
    pub(crate) fn new(ph: usize, pw: usize) -> Self {
        let (gh, gw) = (ph / 2, pw / 2);
        let (mut at, mut windows) = (Vec::with_capacity(ph * pw), Vec::new());
        for y0 in (0..gh).step_by(WINDOW) {
            for x0 in (0..gw).step_by(WINDOW) {
                let first = at.len();
                for y in y0..(y0 + WINDOW).min(gh) {
                    for x in x0..(x0 + WINDOW).min(gw) {
                        at.extend([(0, 0), (0, 1), (1, 0), (1, 1)].map(|(dy, dx)| (2 * y + dy, 2 * x + dx)));
                    }
                }
                windows.push((first, at.len() - first));
            }
        }
        Self {
            at,
            windows,
            grid: (gh, gw),
        }
    }

    /// The merged rows (`width` values each) in reading order.
    pub(crate) fn embeds(&self, merged: &[f32], width: usize) -> VisionEmbeds {
        let mut out = vec![Vec::new(); self.at.len() / 4];
        for (row, at) in merged.chunks(width).zip(self.at.iter().step_by(4)) {
            out[at.0 / 2 * self.grid.1 + at.1 / 2] = row.to_vec();
        }
        VisionEmbeds::new(self.grid, out, Vec::new())
    }
}

impl Qwen25VisionEncoder {
    pub fn is_qwen25(g: &GgufFile) -> bool {
        g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")) == Some("qwen2.5vl_merger")
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        let bad = |m: String| EngineError::Unsupported(format!("qwen2.5vl vision: {m}"));
        if !Self::is_qwen25(&g) {
            return Err(bad("not a qwen2.5vl_merger projector".into()));
        }
        let int = |k: &str| g.get_u64(&format!("clip.vision.{k}")).unwrap_or(0) as usize;
        let (n_embd, n_head, n_layer) = (int("embedding_length"), int("attention.head_count"), int("block_count"));
        let full_every = int("n_wa_pattern");
        if n_head == 0
            || n_embd == 0
            || !n_embd.is_multiple_of(n_head)
            || !(n_embd / n_head).is_multiple_of(4)
            || n_layer == 0
            || full_every == 0
            || int("patch_size") != PATCH
            || g.get_u64("clip.vision.spatial_merge_size").is_some_and(|m| m != 2)
        {
            return Err(bad(format!(
                "unsupported geometry (width {n_embd}, {n_head} heads, {n_layer} blocks, patch {}, full attention every {full_every})",
                int("patch_size")
            )));
        }
        let vec = |name: &str, n: usize| -> Result<Vec<f32>, EngineError> {
            let v = req_f32(&g, name)?;
            if v.len() != n {
                return Err(bad(format!("{name} has {} values, expected {n}", v.len())));
            }
            Ok(v)
        };
        let lin = |name: &str, k: usize, m: Option<usize>| -> Result<Lin, EngineError> {
            let l = Lin::load(&g, name, false)?;
            l.check(name, k, m)?;
            Ok(l)
        };
        let mut patch_w = vec("v.patch_embd.weight", n_embd * TAPS)?;
        let second = vec("v.patch_embd.weight.1", n_embd * TAPS)?;
        patch_w.iter_mut().zip(&second).for_each(|(a, b)| *a += b);
        let blocks = (0..n_layer)
            .map(|i| {
                let p = |s: &str| format!("v.blk.{i}.{s}");
                let att = |s: &str| lin(&p(s), n_embd, Some(n_embd));
                let gate = lin(&p("ffn_gate"), n_embd, None)?;
                let ff = gate.out_width();
                Ok(Block {
                    ln1: vec(&p("ln1.weight"), n_embd)?,
                    qkv: [att("attn_q")?, att("attn_k")?, att("attn_v")?],
                    o: att("attn_out")?,
                    ln2: vec(&p("ln2.weight"), n_embd)?,
                    up: lin(&p("ffn_up"), n_embd, Some(ff))?,
                    down: lin(&p("ffn_down"), ff, Some(n_embd))?,
                    gate,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let mm0 = lin("mm.0", 4 * n_embd, None)?;
        let mm2 = lin("mm.2", mm0.out_width(), None)?;
        let three = |k: &str, d: [f32; 3]| match g.floats(&format!("clip.vision.{k}")) {
            Some(v) if v.len() == 3 => [v[0] as f32, v[1] as f32, v[2] as f32],
            _ => d,
        };
        let std = three("image_std", [0.268_629_55, 0.261_302_6, 0.275_777_1]);
        if std.iter().any(|s| *s <= 0.0) {
            return Err(bad("image_std".into()));
        }
        Ok(Self {
            n_embd,
            n_head,
            eps: g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32,
            full_every,
            patch_w,
            blocks,
            post_ln: vec("v.post_ln.weight", n_embd)?,
            mm: [mm0, mm2],
            mean: three("image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]),
            std,
            g,
        })
    }

    /// Decoder width of the produced embeddings.
    pub fn n_out(&self) -> usize {
        self.mm[1].out_width()
    }

    /// Whether block `il` attends over the whole image.
    pub(crate) fn is_global(&self, il: usize) -> bool {
        (il + 1).is_multiple_of(self.full_every)
    }

    pub fn preprocess(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<(Vec<f32>, usize, usize), EngineError> {
        crate::vision::preprocess_bicubic(rgb, w, h, 2 * PATCH, max_tokens, self.mean, self.std)
    }

    /// The rows of a planar `[3][h][w]` image and their patch embeddings.
    pub(crate) fn embed(&self, chw: &[f32], h: usize, w: usize) -> Result<(Rows, Vec<f32>), EngineError> {
        let a = 2 * PATCH;
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(EngineError::Unsupported(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        let rows = Rows::new(h / PATCH, w / PATCH);
        let mut hid = vec![0f32; rows.at.len() * self.n_embd];
        hid.par_chunks_mut(self.n_embd).zip(&rows.at).for_each(|(out, &(py, px))| {
            let mut patch = [0f32; TAPS];
            for (i, line) in patch.chunks_mut(PATCH).enumerate() {
                let (c, y) = (i / PATCH, i % PATCH);
                line.copy_from_slice(&chw[(c * h + py * PATCH + y) * w + px * PATCH..][..PATCH]);
            }
            for (o, k) in out.iter_mut().zip(self.patch_w.chunks(TAPS)) {
                *o = dot(k, &patch);
            }
        });
        Ok((rows, hid))
    }

    fn norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(w.len())
            .zip(x.par_chunks(w.len()))
            .for_each(|(o, x)| ocak_cpu::ops::rms_norm(x, w, o, self.eps));
        out
    }

    /// Encodes a planar `[3][h][w]` image as `preprocess` returns it.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let (rows, mut hid) = self.embed(chw, h, w)?;
        let (n, d, g) = (rows.at.len(), self.n_embd, &self.g);
        let hd = d / self.n_head;
        let (half, quarter) = (hd / 2, hd / 4);
        // Pairs (i, i + half): the first half of them turns with the patch row, the second with the column.
        let turns: Vec<Vec<(f32, f32)>> = rows
            .at
            .iter()
            .map(|&(y, x)| {
                (0..half)
                    .map(|p| {
                        let at = if p < quarter { y } else { x };
                        let (s, c) = (at as f32 * ROPE_BASE.powf(-((p % quarter) as f32) / quarter as f32)).sin_cos();
                        (c, s)
                    })
                    .collect()
            })
            .collect();
        let rope = |x: &mut [f32]| {
            x.par_chunks_mut(d).zip(&turns).for_each(|(row, turn)| {
                for head in row.chunks_mut(hd) {
                    let (lo, hi) = head.split_at_mut(half);
                    for ((a, b), (c, s)) in lo.iter_mut().zip(hi).zip(turn) {
                        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
                    }
                }
            });
        };
        let windows: Vec<Vec<usize>> = rows.windows.iter().map(|&(at, len)| (at..at + len).collect()).collect();
        let all = vec![(0..n).collect::<Vec<usize>>()];
        let add = |x: &mut [f32], y: &[f32]| x.par_iter_mut().zip(y).for_each(|(x, y)| *x += y);
        for (il, b) in self.blocks.iter().enumerate() {
            let xn = self.norm(&hid, &b.ln1);
            let [mut q, mut k, v] = [0, 1, 2].map(|i| b.qkv[i].apply(g, &xn, n));
            rope(&mut q);
            rope(&mut k);
            let groups = if self.is_global(il) { &all } else { &windows };
            let att = attention_groups(&q, &k, &v, n, self.n_head, hd, groups);
            add(&mut hid, &b.o.apply(g, &att, n));
            let xn = self.norm(&hid, &b.ln2);
            let mut f = b.gate.apply(g, &xn, n);
            f.par_iter_mut()
                .zip(b.up.apply(g, &xn, n))
                .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
            add(&mut hid, &b.down.apply(g, &f, n));
        }
        let mut f = self.mm[0].apply(g, &self.norm(&hid, &self.post_ln), n / 4);
        f.par_iter_mut().for_each(|v| *v = gelu_erf(*v));
        Ok(rows.embeds(&self.mm[1].apply(g, &f, n / 4), self.n_out()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_cover_the_picture_window_by_window() {
        // 6 x 5 groups: windows of 4x4, 4x1, 2x4 and 2x1.
        let r = Rows::new(12, 10);
        assert_eq!(r.windows, [(0, 64), (64, 16), (80, 32), (112, 8)]);
        assert_eq!(r.at[..5], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2)]);
        assert_eq!(r.at[64], (0, 8));
        let mut seen = r.at.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 120);
        // The merged rows come back in reading order.
        let merged: Vec<f32> = r.at.iter().step_by(4).map(|&(y, x)| (y / 2 * 5 + x / 2) as f32).collect();
        let e = r.embeds(&merged, 1);
        assert_eq!(e.grid, (6, 5));
        assert!(e.main.iter().enumerate().all(|(i, v)| v[0] == i as f32));
    }
}
