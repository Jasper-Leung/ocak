//! MiniCPM-o 5.5 / MiniCPM-V 4.7 vision encoder (`clip` mmproj, projector types `minicpmo5_5`, `minicpmo5` of OpenBMB's
//! own files and `minicpmv4_7`), CPU reference version of llama.cpp `tools/mtmd/models/minicpmv.cpp` (`minicpmv4_6`):
//!
//! - SigLIP: 14x14 patches (pixels `(x - 0.5) / 0.5`) with a bias, a learned 70x70 position table read at
//!   `floor(70 * i / n)` per axis, 27 LayerNorm blocks with full attention and a tanh-GELU MLP, `post_ln`.
//! - After block 6 the window merger: attention inside every 2x2 patches, then the four rows one after the other through
//!   LayerNorm and a tanh-GELU MLP, plus their mean. A quarter of the rows goes on through the other blocks.
//! - The final merger does the same 2x2 step once more (erf GELU, no mean) into the decoder width: one row per 56x56
//!   pixels.
//!
//! The patches are kept in the order of the two merges (4x4 cell by cell, 2x2 by 2x2 inside), so both read whole runs of
//! rows.
//!
//! A picture of more than 448x448 pixels is an overview plus up to 9 slices of a finer version, with separator tokens
//! between them: `<image>` overview `</image>` `<slice>` .. `</slice>` .. `\n` `<slice>` .. All of it shares one canvas
//! of RoPE positions (OpenBMB's `mrope_canvas.py`): t stays at the group's start, a slice token sits at its place in the
//! whole slice grid, and the overview is stretched over the same area. The whole group, separators included, is one
//! `VisionEmbeds` that stands for the `<image>` token of the prompt; the separators' embeddings come from the decoder.
//!
//! A video is one group too: a frame without slices, `<|audio_start|>` its part of the sound `<|audio_end|>`, the next
//! frame, .. with nothing in between (the reference's omni mode).

use crate::exec::EngineError;
use crate::nn::{gelu_erf, layer_norm};
use crate::vision::{dot, gelu_tanh, Canvas, VisionEmbeds};
use crate::vision_gemma::{req_f32, Lin};
use crate::vision_muse::{attention_groups, Block};
use ocak_gguf::{ArrayValue, GgufFile, Value};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

/// Positions per side of the learned table.
const POS_SIDE: usize = 70;
/// Patches per side of one output token (two 2x2 merges).
pub(crate) const CELL: usize = 4;
/// Most slices of a picture, besides the overview.
const MAX_SLICES: usize = 9;

/// The token that a picture group starts with; it stands for the group in a prompt.
pub const IMAGE_TOKEN: &str = "<image>";
/// `<image>`, `</image>`, `<slice>`, `</slice>` and the newline between slice rows, as in the vocabulary.
const SEPARATORS: [&str; 5] = [IMAGE_TOKEN, "</image>", "<slice>", "</slice>", "\u{10a}"];
/// Around the sound of a video frame. MiniCPM-V's vocabulary has none.
const SOUND_MARKS: [&str; 2] = ["<|audio_start|>", "<|audio_end|>"];

pub(crate) struct Merger {
    pub(crate) ln1: (Vec<f32>, Vec<f32>),
    pub(crate) q: Lin,
    pub(crate) k: Lin,
    pub(crate) v: Lin,
    pub(crate) o: Lin,
    pub(crate) ds_ln: (Vec<f32>, Vec<f32>),
    pub(crate) up: Lin,
    pub(crate) down: Lin,
}

pub struct MiniCpmVisionEncoder {
    pub(crate) g: Arc<GgufFile>,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) eps: f32,
    pub(crate) patch: usize,
    /// Side of a slice in pixels (448); the area is what counts.
    scale: usize,
    max_slices: usize,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    pos: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    /// The window merger runs after this block.
    pub(crate) merge_after: usize,
    pub(crate) merger: Merger,
    pub(crate) post_ln: (Vec<f32>, Vec<f32>),
    pub(crate) mm_ln: (Vec<f32>, Vec<f32>),
    pub(crate) mm_up: Lin,
    pub(crate) mm_down: Lin,
    /// Decoder embeddings of `SEPARATORS`; empty until `set_decoder`.
    separators: Vec<Vec<f32>>,
    /// The same for `SOUND_MARKS`, None when the decoder lacks them.
    sound_marks: Option<[Vec<f32>; 2]>,
}

/// Planar `[3][h][w]` pixels, h, w.
pub(crate) type Tile = (Vec<f32>, usize, usize);

/// One picture ready for the encoder: its tiles, the overview first, then the slices row by row.
pub struct Tiles {
    pub(crate) tiles: Vec<Tile>,
    /// (columns, rows) of the slices, (0, 0) without.
    pub(crate) slices: (usize, usize),
}

fn bad(m: String) -> EngineError {
    EngineError::Unsupported(format!("minicpm vision: {m}"))
}

fn lnorm(g: &GgufFile, base: &str, width: usize) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let n = (req_f32(g, &format!("{base}.weight"))?, req_f32(g, &format!("{base}.bias"))?);
    if n.0.len() != width || n.1.len() != width {
        return Err(bad(format!("{base} has {} values, expected {width}", n.0.len())));
    }
    Ok(n)
}

/// The two layers of an MLP `width -> ? -> out`. OpenBMB's converter names the block MLPs the other way round.
fn mlp(g: &GgufFile, up: &str, down: &str, width: usize, out: usize) -> Result<(Lin, Lin), EngineError> {
    let (mut u, mut d) = (Lin::load(g, up, false)?, Lin::load(g, down, false)?);
    if u.dims().0 != width && d.dims().0 == width {
        std::mem::swap(&mut u, &mut d);
    }
    let ff = u.check(up, width, None)?;
    d.check(down, ff, Some(out))?;
    Ok((u, d))
}

impl MiniCpmVisionEncoder {
    /// Whether a projector type is this encoder's.
    pub fn is_type(ty: Option<&str>) -> bool {
        matches!(ty, Some("minicpmo5_5" | "minicpmo5" | "minicpmv4_7"))
    }

    pub fn is_minicpm(g: &GgufFile) -> bool {
        Self::is_type(g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type")))
    }

    /// Whether a decoder is a MiniCPM one (its architecture is plain Qwen3.5): its vocabulary has the separators.
    pub fn is_decoder(g: &GgufFile) -> bool {
        token_ids(g, SEPARATORS).is_some()
    }

    /// Decoder width of a projector file (OpenBMB's files leave `projection_dim` at 0).
    pub fn out_width(g: &GgufFile) -> Option<usize> {
        g.tensor("mm.down.weight").map(|t| t.n_rows())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let g = Arc::new(GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?);
        if !Self::is_minicpm(&g) {
            return Err(bad("mmproj is not a MiniCPM-o 5.5 / MiniCPM-V 4.7 projector".into()));
        }
        let num = |k: &str| g.get_u64(&format!("clip.vision.{k}")).unwrap_or(0) as usize;
        let (n_embd, n_head, n_layer) = (num("embedding_length"), num("attention.head_count"), num("block_count"));
        let (patch, scale) = (num("patch_size"), num("image_size"));
        let eps = g.get_f64("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        if n_embd == 0
            || n_head == 0
            || !n_embd.is_multiple_of(n_head)
            || n_layer < 2
            || !(1..=64).contains(&patch)
            || !(patch * CELL..=2048).contains(&scale)
        {
            return Err(bad(format!(
                "unsupported geometry (width {n_embd}, {n_head} heads, {n_layer} blocks, patch {patch}, slice {scale})"
            )));
        }
        if g.get_u64("clip.vision.projector.scale_factor").is_some_and(|f| f != CELL as u64) {
            return Err(bad("only the 16x downsampling is supported".into()));
        }
        let merge_after = match g.kv.get("clip.vision.wa_layer_indexes") {
            Some(Value::Array(ArrayValue::Ints(a))) => a.first().and_then(|&v| usize::try_from(v).ok()).unwrap_or(6),
            _ => 6,
        };
        if merge_after + 1 >= n_layer {
            return Err(bad(format!("window merger after block {merge_after} of {n_layer}")));
        }
        let patch_w = req_f32(&g, "v.patch_embd.weight")?;
        let patch_b = req_f32(&g, "v.patch_embd.bias")?;
        let pos = req_f32(&g, "v.position_embd.weight")?;
        if patch_w.len() != n_embd * 3 * patch * patch || patch_b.len() != n_embd || pos.len() != POS_SIDE * POS_SIDE * n_embd {
            return Err(bad("patch or position table size".into()));
        }
        let attn = |p: &str| -> Result<[Lin; 4], EngineError> {
            let l = |n: &str| -> Result<Lin, EngineError> {
                let l = Lin::load(&g, &format!("{p}.{n}"), false)?;
                l.check("attention", n_embd, Some(n_embd))?;
                Ok(l)
            };
            Ok([l("attn_q")?, l("attn_k")?, l("attn_v")?, l("attn_out")?])
        };
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = format!("v.blk.{il}");
            let [q, k, v, o] = attn(&p)?;
            let (up, down) = mlp(&g, &format!("{p}.ffn_up"), &format!("{p}.ffn_down"), n_embd, n_embd)?;
            blocks.push(Block {
                ln1: lnorm(&g, &format!("{p}.ln1"), n_embd)?,
                q,
                k,
                v,
                o,
                ln2: lnorm(&g, &format!("{p}.ln2"), n_embd)?,
                up,
                down,
                ls: None,
            });
        }
        let four = 4 * n_embd;
        let [q, k, v, o] = attn("v.vit_merger")?;
        let (up, down) = mlp(&g, "v.vit_merger.ds_ffn_up", "v.vit_merger.ds_ffn_down", four, n_embd)?;
        let merger = Merger {
            ln1: lnorm(&g, "v.vit_merger.ln1", n_embd)?,
            q,
            k,
            v,
            o,
            ds_ln: lnorm(&g, "v.vit_merger.ds_ln", four)?,
            up,
            down,
        };
        let out = Self::out_width(&g).ok_or_else(|| bad("missing mm.down.weight".into()))?;
        let mm_up = Lin::load(&g, "mm.up", false)?;
        let mm_down = Lin::load(&g, "mm.down", false)?;
        let ff = mm_up.check("mm.up", four, None)?;
        mm_down.check("mm.down", ff, Some(out))?;
        Ok(Self {
            n_embd,
            n_head,
            eps,
            patch,
            scale,
            max_slices: match num("max_slice_nums") {
                0 => MAX_SLICES,
                n => n.min(MAX_SLICES),
            },
            patch_w,
            patch_b,
            pos,
            blocks,
            merge_after,
            merger,
            post_ln: lnorm(&g, "v.post_ln", n_embd)?,
            mm_ln: lnorm(&g, "mm.input_norm", four)?,
            mm_up,
            mm_down,
            separators: Vec::new(),
            sound_marks: None,
            g,
        })
    }

    /// Reads the separators' embeddings from the decoder that the pictures are for.
    pub fn set_decoder(&mut self, g: &GgufFile) -> Result<(), EngineError> {
        let ids = token_ids(g, SEPARATORS).ok_or_else(|| bad("the decoder's vocabulary has no <image> / <slice> tokens".into()))?;
        let t = g
            .tensor("token_embd.weight")
            .ok_or_else(|| bad("the decoder has no token_embd.weight".into()))?;
        if t.n_cols() != self.n_out() || ids.iter().any(|&i| i >= t.n_rows()) {
            return Err(bad(format!(
                "the projector ends in {} values, the decoder's embeddings have {}",
                self.n_out(),
                t.n_cols()
            )));
        }
        let (data, rb, k) = (g.tensor_data(t), t.row_bytes(), t.n_cols());
        let row = |i: usize| {
            let mut row = vec![0f32; k];
            ocak_gguf::quant::dequantize_row(t.ty, &data[i * rb..(i + 1) * rb], &mut row, k);
            row
        };
        self.separators = ids.iter().map(|&i| row(i)).collect();
        self.sound_marks = token_ids(g, SOUND_MARKS)
            .filter(|ids| ids.iter().all(|&i| i < t.n_rows()))
            .map(|ids| ids.map(row));
        Ok(())
    }

    pub fn n_out(&self) -> usize {
        self.mm_down.out_width()
    }

    /// Pixels per side of one output token.
    pub fn align(&self) -> usize {
        self.patch * CELL
    }

    /// The patch grid `(rows, cols)` of a tile, or an error for sizes the encoder does not take.
    pub(crate) fn grid(&self, chw: &[f32], h: usize, w: usize) -> Result<(usize, usize), EngineError> {
        let a = self.align();
        if h == 0 || w == 0 || !h.is_multiple_of(a) || !w.is_multiple_of(a) || chw.len() != 3 * h * w {
            return Err(bad(format!("image {w}x{h}: sides must be multiples of {a}")));
        }
        Ok((h / self.patch, w / self.patch))
    }

    /// Patch embeddings plus positions, `[gh * gw][n_embd]` in merge order.
    pub(crate) fn embed(&self, chw: &[f32], h: usize, w: usize, gh: usize, gw: usize) -> Vec<f32> {
        let (p, d) = (self.patch, self.n_embd);
        let taps = 3 * p * p;
        let order = merge_order(gh, gw);
        let mut hid = vec![0f32; gh * gw * d];
        hid.par_chunks_mut(d).zip(order.par_iter()).for_each(|(o, &(py, px))| {
            let mut pv = vec![0f32; taps];
            for c in 0..3 {
                for ky in 0..p {
                    pv[(c * p + ky) * p..][..p].copy_from_slice(&chw[(c * h + py * p + ky) * w + px * p..][..p]);
                }
            }
            let at = (POS_SIDE * py / gh) * POS_SIDE + POS_SIDE * px / gw;
            let pe = &self.pos[at * d..][..d];
            for (i, v) in o.iter_mut().enumerate() {
                *v = dot(&self.patch_w[i * taps..(i + 1) * taps], &pv) + self.patch_b[i] + pe[i];
            }
        });
        hid
    }

    fn norm(&self, x: &[f32], (w, b): &(Vec<f32>, Vec<f32>)) -> Vec<f32> {
        let d = w.len();
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d)
            .zip(x.par_chunks(d))
            .for_each(|(o, r)| o.copy_from_slice(&layer_norm(r, w, b, self.eps)));
        out
    }

    /// `x += o(attention(ln(x)))`, every token attending to its own group.
    fn attend(&self, hid: &mut [f32], ln: &(Vec<f32>, Vec<f32>), [q, k, v, o]: [&Lin; 4], groups: &[Vec<usize>]) {
        let (d, g) = (self.n_embd, &self.g);
        let n = hid.len() / d;
        let xn = self.norm(hid, ln);
        let (q, k, v) = (q.apply(g, &xn, n), k.apply(g, &xn, n), v.apply(g, &xn, n));
        let att = attention_groups(&q, &k, &v, n, self.n_head, d / self.n_head, groups);
        add(hid, &o.apply(g, &att, n));
    }

    fn run_blocks(&self, hid: &mut [f32], blocks: &[Block]) {
        let n = hid.len() / self.n_embd;
        let all = [(0..n).collect::<Vec<usize>>()];
        for b in blocks {
            self.attend(hid, &b.ln1, [&b.q, &b.k, &b.v, &b.o], &all);
            let mut up = b.up.apply(&self.g, &self.norm(hid, &b.ln2), n);
            up.par_iter_mut().for_each(|u| *u = gelu_tanh(*u));
            add(hid, &b.down.apply(&self.g, &up, n));
        }
    }

    /// One tile (planar, `(x - 0.5) / 0.5`, sides multiples of `align()`): `[rows * cols][n_out]` in raster order.
    pub(crate) fn encode_tile(&self, chw: &[f32], h: usize, w: usize) -> Result<Vec<f32>, EngineError> {
        let (gh, gw) = self.grid(chw, h, w)?;
        let n = gh * gw;
        let mut hid = self.embed(chw, h, w, gh, gw);
        let (first, second) = self.blocks.split_at(self.merge_after + 1);
        self.run_blocks(&mut hid, first);
        let m = &self.merger;
        let windows: Vec<Vec<usize>> = (0..n / 4).map(|i| (4 * i..4 * i + 4).collect()).collect();
        self.attend(&mut hid, &m.ln1, [&m.q, &m.k, &m.v, &m.o], &windows);
        let mut up = m.up.apply(&self.g, &self.norm(&hid, &m.ds_ln), n / 4);
        up.par_iter_mut().for_each(|u| *u = gelu_tanh(*u));
        let mut small = self.mean4(&hid);
        add(&mut small, &m.down.apply(&self.g, &up, n / 4));
        self.run_blocks(&mut small, second);
        let last = self.norm(&small, &self.post_ln);
        let mut up = self.mm_up.apply(&self.g, &self.norm(&last, &self.mm_ln), n / 16);
        up.par_iter_mut().for_each(|u| *u = gelu_erf(*u));
        Ok(self.mm_down.apply(&self.g, &up, n / 16))
    }

    /// The mean of every four rows.
    pub(crate) fn mean4(&self, hid: &[f32]) -> Vec<f32> {
        let d = self.n_embd;
        let mut out = vec![0f32; hid.len() / 4];
        out.par_chunks_mut(d).zip(hid.par_chunks(4 * d)).for_each(|(o, r)| {
            for (i, v) in o.iter_mut().enumerate() {
                *v = (r[i] + r[d + i] + r[2 * d + i] + r[3 * d + i]) * 0.25;
            }
        });
        out
    }

    pub(crate) fn encode_tiles(&self, tiles: &[&Tile]) -> Result<Vec<Vec<f32>>, EngineError> {
        tiles.iter().map(|(chw, h, w)| self.encode_tile(chw, *h, *w)).collect()
    }

    pub fn encode(&self, t: &Tiles) -> Result<VisionEmbeds, EngineError> {
        let rows = self.encode_tiles(&t.tiles.iter().collect::<Vec<_>>())?;
        self.assemble(t, rows)
    }

    /// Puts the encoded tiles and the separators in prompt order, with their places on the canvas.
    pub(crate) fn assemble(&self, t: &Tiles, rows: Vec<Vec<f32>>) -> Result<VisionEmbeds, EngineError> {
        if self.separators.len() != SEPARATORS.len() {
            return Err(bad("no decoder set for the separator tokens".into()));
        }
        let a = self.align();
        let cells = |i: usize| t.tiles.get(i).map_or((0, 0), |(_, h, w)| (h / a, w / a));
        let layout = canvas_layout(cells(0), t.slices, cells(1));
        let e = self.n_out();
        let mut rows: Vec<_> = rows.iter().map(|r| r.chunks(e)).collect();
        let mut main = Vec::with_capacity(layout.rows.len());
        for r in &layout.rows {
            main.push(match *r {
                Row::Separator(s) => self.separators[s].clone(),
                Row::Tile(i) => rows
                    .get_mut(i)
                    .and_then(|r| r.next())
                    .ok_or_else(|| bad("a tile has too few rows".into()))?
                    .to_vec(),
            });
        }
        Ok(VisionEmbeds::new_canvas(layout.size, main, layout.canvas))
    }

    /// Joins the encoded frames of a video and its sound (`audio::minicpmo::listen`, `ROWS_PER_SECOND`) to one group. `times`: when
    /// each frame is, in seconds; the sound from there to the next frame follows it, the last frame gets the rest.
    pub(crate) fn video(
        &self,
        frames: Vec<VisionEmbeds>,
        times: &[f64],
        sound: Option<&VisionEmbeds>,
    ) -> Result<VisionEmbeds, EngineError> {
        if frames.is_empty() || frames.len() != times.len() {
            return Err(bad(format!("{} frames with {} times", frames.len(), times.len())));
        }
        let mut sound = match (sound, &self.sound_marks) {
            (Some(s), Some(marks)) => Some((s.main.as_slice(), marks)),
            _ => None,
        };
        let cuts = sound_cuts(times, sound.map_or(0, |s| s.0.len()));
        let mut main = Vec::new();
        let mut canvases = Vec::with_capacity(frames.len());
        for (f, cut) in frames.into_iter().zip(cuts) {
            let c = f.canvas.ok_or_else(|| bad("a frame without positions".into()))?;
            main.extend(f.main);
            canvases.push((c, cut.len()));
            let Some((rows, marks)) = sound.as_mut().filter(|_| !cut.is_empty()) else {
                continue;
            };
            main.push(marks[0].clone());
            main.extend_from_slice(&rows[cut.clone()]);
            main.push(marks[1].clone());
        }
        Ok(VisionEmbeds::new_canvas((1, main.len()), main, video_canvas(&canvases)))
    }

    /// OpenBMB's `slice_image`: the overview and the slices of a picture, Pillow's bicubic resampling. Fewer slices than
    /// the model would take when the whole group would exceed `max_tokens` rows.
    pub fn tiles(&self, rgb: &[u8], w: usize, h: usize, max_tokens: usize) -> Result<Tiles, EngineError> {
        if w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
            return Err(EngineError::Unsupported("empty or malformed image".into()));
        }
        let plan = (0..=self.max_slices)
            .rev()
            .map(|most| slice_plan(w, h, self.scale, self.align(), most))
            .find(|p| p.grid == (0, 0) || p.rows(self.align()) <= max_tokens)
            .expect("the plan without slices always matches");
        let resize = |(tw, th): (usize, usize)| match (tw, th) == (w, h) {
            true => rgb.to_vec(),
            false => crate::vision_gemma::resize_pillow(rgb, w, h, tw, th, true),
        };
        let (ow, oh) = plan.overview;
        let mut tiles = vec![(planar(&resize(plan.overview), ow, (0, 0), (ow, oh)), oh, ow)];
        let (cols, rows) = plan.grid;
        if cols > 0 {
            let (sw, sh) = plan.slice;
            let fine = resize((sw * cols, sh * rows));
            for r in 0..rows {
                for c in 0..cols {
                    tiles.push((planar(&fine, sw * cols, (c * sw, r * sh), (sw, sh)), sh, sw));
                }
            }
        }
        Ok(Tiles { tiles, slices: plan.grid })
    }
}

/// `x += y`.
fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
}

/// Positions of a video: frames, each with the number of sound rows after it. Sound and its marks count like text.
fn video_canvas(frames: &[(Canvas, usize)]) -> Canvas {
    let (mut at, mut pos) = (Vec::new(), 0i32);
    for (c, sound) in frames {
        at.extend(c.at.iter().map(|p| p.map(|v| pos + v)));
        pos += c.advance as i32;
        if *sound > 0 {
            let n = *sound as i32 + 2;
            at.extend((pos..pos + n).map(|p| [p; 3]));
            pos += n;
        }
    }
    Canvas { at, advance: pos as i64 }
}

/// Which of the `rows` sound rows follow each frame.
fn sound_cuts(times: &[f64], rows: usize) -> Vec<std::ops::Range<usize>> {
    let row = |t: f64| ((t * crate::audio::minicpmo::ROWS_PER_SECOND as f64).round() as usize).min(rows);
    (0..times.len())
        .map(|i| {
            // Sound before the first frame belongs to it.
            let from = if i == 0 { 0 } else { row(times[i]) };
            from..times.get(i + 1).map_or(rows, |&t| row(t)).max(from)
        })
        .collect()
}

/// Vocabulary ids of `names`, None when one is missing.
fn token_ids<const N: usize>(g: &GgufFile, names: [&str; N]) -> Option<[usize; N]> {
    let Some(Value::Array(ArrayValue::Strings(toks))) = g.kv.get("tokenizer.ggml.tokens") else {
        return None;
    };
    let mut ids = [usize::MAX; N];
    for (i, t) in toks.iter().enumerate() {
        if let Some(s) = names.iter().position(|s| s == t) {
            ids[s] = i;
        }
    }
    ids.iter().all(|&i| i != usize::MAX).then_some(ids)
}

/// (row, column) of every patch: 4x4 cells in raster order, their 2x2 windows, the patches of a window.
fn merge_order(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(gh * gw);
    for cy in (0..gh).step_by(4) {
        for cx in (0..gw).step_by(4) {
            for i in 0..16 {
                let (win, p) = (i / 4, i % 4);
                out.push((cy + win / 2 * 2 + p / 2, cx + win % 2 * 2 + p % 2));
            }
        }
    }
    out
}

/// The `(w, h)` part at `(x, y)` of an interleaved RGB picture `stride` pixels wide, planar and normalised.
fn planar(rgb: &[u8], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize)) -> Vec<f32> {
    let mut chw = vec![0f32; 3 * w * h];
    for r in 0..h {
        let src = &rgb[((y + r) * stride + x) * 3..][..w * 3];
        for (i, p) in src.chunks_exact(3).enumerate() {
            for c in 0..3 {
                chw[(c * h + r) * w + i] = p[c] as f32 / 127.5 - 1.0;
            }
        }
    }
    chw
}

/// Sizes in pixels, `(width, height)`.
#[derive(Debug, PartialEq)]
struct Plan {
    overview: (usize, usize),
    /// (columns, rows), (0, 0) without slices.
    grid: (usize, usize),
    slice: (usize, usize),
}

impl Plan {
    /// Rows of the group, separators included.
    fn rows(&self, align: usize) -> usize {
        let cells = |(w, h): (usize, usize)| (w / align) * (h / align);
        let (c, r) = self.grid;
        2 + cells(self.overview) + c * r * (cells(self.slice) + 2) + r.saturating_sub(1)
    }
}

/// OpenBMB's size rules for a `w` x `h` picture with at most `most` slices of about `scale` x `scale` pixels. Very long
/// pictures are shortened as in llama.cpp (the reference lets their area grow without bound).
fn slice_plan(w: usize, h: usize, scale: usize, align: usize, most: usize) -> Plan {
    let round_to = |x: f64, a: usize| ((x / a as f64).round_ties_even() as usize * a).max(a);
    let max_px = scale * scale / 3 * 4 + align * align;
    let best = |w: f64, h: f64, upscale: bool| -> (usize, usize) {
        let (mut w, mut h) = (w, h);
        if w * h > (scale * scale) as f64 || upscale {
            let r = w / h;
            h = (scale as f64 / r.sqrt()).floor();
            w = (h * r).floor();
        }
        let (mut w, mut h) = (round_to(w, align), round_to(h, align));
        if w * h > max_px {
            let (long, short) = if w > h { (&mut w, h) } else { (&mut h, w) };
            *long = (max_px / short / align * align).max(align);
        }
        (w, h)
    };
    let (fw, fh) = (w as f64, h as f64);
    let multiple = ((fw * fh / (scale * scale) as f64).ceil() as usize).min(most);
    if multiple <= 1 {
        return Plan {
            overview: best(fw, fh, true),
            grid: (0, 0),
            slice: (0, 0),
        };
    }
    let log_ratio = (fw / fh).ln();
    let (mut grid, mut err) = ((1, 1), f64::INFINITY);
    for n in [multiple - 1, multiple, multiple + 1] {
        if n == 1 || n > most {
            continue;
        }
        for c in (1..=n).filter(|c| n % c == 0) {
            let e = (log_ratio - (c as f64 / (n / c) as f64).ln()).abs();
            if e < err {
                (grid, err) = ((c, n / c), e);
            }
        }
    }
    let part = |x: f64, n: usize| round_to(x, n) as f64 / n as f64;
    Plan {
        overview: best(fw, fh, false),
        grid,
        slice: best(part(fw, grid.0), part(fh, grid.1), true),
    }
}

#[derive(Debug, PartialEq)]
enum Row {
    /// Index into `SEPARATORS`.
    Separator(usize),
    /// The next row of this tile.
    Tile(usize),
}

struct Layout {
    rows: Vec<Row>,
    /// (rows, columns) of the canvas.
    size: (usize, usize),
    canvas: Canvas,
}

/// The group's rows with their (t, h, w) offsets from the group's start position: `overview` and `slice` are (rows,
/// columns) in tokens, `grid` the (columns, rows) of the slices.
fn canvas_layout(overview: (usize, usize), grid: (usize, usize), slice: (usize, usize)) -> Layout {
    let (cols, lines) = grid;
    let (sh, sw) = slice;
    let sliced = cols * lines > 0;
    let (ch, cw) = if sliced { (lines * sh, cols * sw) } else { overview };
    let mut rows = Vec::new();
    let mut at: Vec<[i32; 3]> = Vec::new();
    let mut push = |r: Row, h: i64, w: i64| {
        rows.push(r);
        at.push([0, h as i32, w as i32]);
    };
    push(Row::Separator(0), -1, -1);
    // `torch.linspace(0, span - 1, n).round()`
    let spread = |i: usize, n: usize, span: usize| match n {
        0 | 1 => 0,
        _ => (i as f64 * (span - 1) as f64 / (n - 1) as f64).round_ties_even() as i64,
    };
    for r in 0..overview.0 {
        for c in 0..overview.1 {
            push(Row::Tile(0), spread(r, overview.0, ch), spread(c, overview.1, cw));
        }
    }
    push(Row::Separator(1), ch as i64, cw as i64);
    for i in 0..cols * lines {
        let (top, left) = (i / cols * sh, i % cols * sw);
        if i > 0 && i % cols == 0 {
            // Just right of the row of slices that ended.
            push(Row::Separator(4), top as i64 - 1, cw as i64);
        }
        push(Row::Separator(2), top as i64, left as i64);
        for r in 0..sh {
            for c in 0..sw {
                push(Row::Tile(i + 1), (top + r) as i64, (left + c) as i64);
            }
        }
        push(Row::Separator(3), (top + sh) as i64 - 1, (left + sw) as i64 - 1);
    }
    Layout {
        rows,
        size: (ch, cw),
        canvas: Canvas {
            at,
            advance: ch.max(cw) as i64 + 1,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes and grids from OpenBMB's `MiniCPMVImageProcessor.slice_image` (version 5.0, 448 pixels, 9 slices).
    #[test]
    fn slices_like_the_reference() {
        let p = |w, h| slice_plan(w, h, 448, 56, 9);
        let plan = |overview, grid, slice| Plan { overview, grid, slice };
        for (w, h, want) in REFERENCE {
            let (o, g, s) = want;
            assert_eq!(p(w, h), plan(o, g, s), "{w}x{h}");
        }
    }

    type Sizes = ((usize, usize), (usize, usize), (usize, usize));
    const REFERENCE: [(usize, usize, Sizes); 12] = [
        (64, 64, ((448, 448), (0, 0), (0, 0))),
        (448, 448, ((448, 448), (0, 0), (0, 0))),
        (500, 300, ((560, 336), (0, 0), (0, 0))),
        (449, 449, ((448, 448), (1, 2), (616, 336))),
        (640, 480, ((504, 392), (2, 1), (392, 560))),
        (1000, 600, ((560, 336), (2, 1), (392, 504))),
        (1920, 1080, ((616, 336), (4, 2), (448, 448))),
        (1080, 1920, ((336, 616), (2, 4), (448, 448))),
        (2480, 3508, ((392, 560), (2, 4), (504, 392))),
        (300, 1200, ((224, 896), (1, 3), (392, 504))),
        (1600, 500, ((784, 224), (3, 1), (448, 448))),
        (4000, 3000, ((504, 392), (3, 3), (504, 392))),
    ];

    #[test]
    fn long_pictures_stay_bounded() {
        for (w, h) in [(1, 16384), (16384, 1), (16384, 40), (1, 1), (4096, 4096)] {
            for most in 0..=9 {
                let p = slice_plan(w, h, 448, 56, most);
                let px = |(w, h): (usize, usize)| w * h;
                let cap = 448 * 448 / 3 * 4 + 56 * 56;
                assert!(px(p.overview) <= cap && px(p.slice) <= cap, "{w}x{h}: {p:?}");
                assert!(p.overview.0 >= 56 && p.overview.1 >= 56 && p.grid.0 * p.grid.1 <= most.max(1));
            }
        }
    }

    #[test]
    fn patches_follow_both_merges() {
        let o = merge_order(4, 8);
        assert_eq!(&o[..6], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        assert_eq!(o[8], (2, 0));
        assert_eq!(o[16], (0, 4));
        let mut s = o.clone();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), 32);
    }

    /// Two rows of two 2x3 slices under a 2x2 overview.
    #[test]
    fn canvas_places_every_token() {
        let l = canvas_layout((2, 2), (2, 2), (2, 3));
        assert_eq!(l.size, (4, 6));
        assert_eq!(l.canvas.advance, 7);
        assert_eq!(l.rows.len(), 1 + 4 + 1 + 4 * 8 + 1);
        let at = |i: usize| (&l.rows[i], l.canvas.at[i]);
        assert_eq!(at(0), (&Row::Separator(0), [0, -1, -1]));
        assert_eq!(
            [l.canvas.at[1], l.canvas.at[2], l.canvas.at[3], l.canvas.at[4]],
            [[0, 0, 0], [0, 0, 5], [0, 3, 0], [0, 3, 5]]
        );
        assert_eq!(at(5), (&Row::Separator(1), [0, 4, 6]));
        assert_eq!(at(6), (&Row::Separator(2), [0, 0, 0]));
        assert_eq!(at(7), (&Row::Tile(1), [0, 0, 0]));
        assert_eq!(at(13), (&Row::Separator(3), [0, 1, 2]));
        assert_eq!(at(14), (&Row::Separator(2), [0, 0, 3]));
        assert_eq!(at(21), (&Row::Separator(3), [0, 1, 5]));
        assert_eq!(at(22), (&Row::Separator(4), [0, 1, 6]));
        assert_eq!(at(23), (&Row::Separator(2), [0, 2, 0]));
        assert_eq!(at(24), (&Row::Tile(3), [0, 2, 0]));
        // Without slices the overview is its own canvas.
        let l = canvas_layout((3, 5), (0, 0), (0, 0));
        assert_eq!((l.size, l.canvas.advance, l.rows.len()), ((3, 5), 6, 17));
        assert_eq!(l.canvas.at[16], [0, 3, 5]);
    }

    /// Against `_compute_canvas_single` of OpenBMB's `mrope_canvas.py`.
    #[test]
    fn video_positions_like_the_reference() {
        let video = |frames: &[((usize, usize), usize)]| {
            let frames: Vec<_> = frames
                .iter()
                .map(|&(grid, sound)| (canvas_layout(grid, (0, 0), (0, 0)).canvas, sound))
                .collect();
            let c = video_canvas(&frames);
            (c.at, c.advance)
        };
        let want = vec![
            [0, -1, -1],
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 2],
            [3, 3, 3],
            [4, 4, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 6, 6],
            [7, 7, 7],
            [7, 7, 8],
            [7, 8, 9],
            [10, 10, 10],
            [11, 11, 11],
            [12, 12, 12],
        ];
        assert_eq!(video(&[((1, 2), 2), ((1, 2), 1)]), (want, 13));
        let want = vec![
            [0, -1, -1],
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 2],
            [3, 2, 2],
            [3, 3, 3],
            [3, 4, 3],
            [3, 5, 4],
        ];
        assert_eq!(video(&[((1, 2), 0), ((2, 1), 0)]), (want, 6));
    }

    /// Frame, its second of sound, next frame: the last one gets what is left, a frame after the end of the sound none.
    #[test]
    fn sound_follows_its_frame() {
        assert_eq!(sound_cuts(&[0.0, 1.0, 2.0], 23), [0..10, 10..20, 20..23]);
        assert_eq!(sound_cuts(&[0.0, 1.0, 2.0], 12), [0..10, 10..12, 12..12]);
        assert_eq!(sound_cuts(&[0.4, 2.5], 60), [0..25, 25..60]);
        assert_eq!(sound_cuts(&[0.0, 1.0], 0), [0..0, 0..0]);
    }

    /// Values of `llama-mtmd-debug -p encode -n 224 --image cb` (llama.cpp, BF16 projector read as `minicpmv4_7`).
    #[test]
    #[ignore = "needs a MiniCPM-o 5.5 mmproj (OCAK_MINICPM_MMPROJ)"]
    fn matches_llamacpp() {
        let Ok(path) = std::env::var("OCAK_MINICPM_MMPROJ") else { return };
        let n = 224;
        let cb: Vec<f32> = (0..3 * n * n)
            .map(|i| if (i % n + i / n % n) % 2 == 1 { 0.0 } else { 1.0 })
            .collect();
        let y = MiniCpmVisionEncoder::load(path).unwrap().encode_tile(&cb, n, n).unwrap();
        let sum: f64 = y.iter().map(|&v| v as f64).sum();
        eprintln!("sum {sum:.4}, first {:?}", &y[..3]);
        assert_eq!(y.len(), 16 * 2048);
        assert!((sum - 94.7928).abs() < 0.5, "sum {sum}");
        for (i, want) in [
            (0, -0.0706),
            (1, 0.0857),
            (2, -0.1171),
            (2047, -0.0861),
            (2048, -0.0381),
            (32767, -0.1290),
        ] {
            assert!((y[i] - want).abs() < 3e-3, "value {i}: {} instead of {want}", y[i]);
        }
    }
}
