//! Neutrino-2's draft head on Vulkan: a transformer of three layers that proposes the next tokens one by one.
//!
//! It attends to the target's states of the context, of which every layer has its own mix ("taps": the target after its
//! first, second and last pass over the core, and its final states). The first step starts from such a mix of the last
//! context token, the others from the state of the step before.
//! After draft-head.patch of https://github.com/danslo/neutrino2-vulkan (MIT licence, Copyright (c) 2026 Daniel Oliveira,
//! Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY.md).
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, Recorder, VkContext, VkError, WType};
use std::sync::Arc;

/// Tokens per answer of the head; it was trained for up to 7.
const DRAFTS: usize = 3;
const MAX_DRAFTS: usize = 7;
/// A draft is only checked while the head's probabilities up to it multiply to this. Checking costs about a sixth of a plain
/// step per token, but the head is surer than it is right.
const SURE: f32 = 0.6;
/// Tokens that `inject` takes at a time.
const CHUNK: usize = 256;
/// Room in the rings besides the window: drafts, and verified tokens that were rejected.
const SLACK: usize = 32;
/// Tokens of a batch whose first states are kept, so that drafting can go on after any of them.
const STATES: usize = MAX_DRAFTS + 1;
const TAPS: usize = 4;
/// Tokens per page of the caches.
const PAGE: usize = 16;

/// Tokens in the ring of a layer that sees `window`.
fn ring(window: usize) -> usize {
    (window + SLACK).next_multiple_of(PAGE)
}

fn backend(e: VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn invalid(what: &str) -> EngineError {
    EngineError::Unsupported(format!("draft head: missing or invalid {what}"))
}

struct Mat {
    buf: Buffer,
    ty: WType,
    k: u32,
    m: u32,
}

impl Mat {
    fn load(c: &Arc<VkContext>, g: &GgufFile, name: &str, k: usize, m: usize) -> Result<Self, EngineError> {
        let t = g
            .tensor(name)
            .filter(|t| t.n_cols() == k && t.n_rows() == m)
            .ok_or_else(|| invalid(name))?;
        let ty = WType::from_ggml(t.ty).map_err(|e| EngineError::Unsupported(e.to_string()))?;
        let buf = c.create_device_buffer(t.n_bytes).map_err(backend)?;
        c.upload(&buf, 0, g.tensor_data(t)).map_err(backend)?;
        Ok(Self {
            buf,
            ty,
            k: k as u32,
            m: m as u32,
        })
    }

    /// `n` rows of `x` (from float `x_off`) times the matrix.
    fn mul(&self, rec: &mut Recorder<'_>, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, n: u32) {
        if n == 1 {
            rec.qmv(self.ty, &self.buf, 0, x, x_off, y, y_off, self.k, self.m);
        } else {
            rec.qmm(self.ty, &self.buf, 0, x, x_off, y, y_off, self.k, self.m, n);
        }
    }
}

fn floats(c: &Arc<VkContext>, g: &GgufFile, name: &str, len: usize) -> Result<Buffer, EngineError> {
    let t = g
        .tensor(name)
        .filter(|t| t.n_elems() as usize == len)
        .ok_or_else(|| invalid(name))?;
    let v = g.tensor_to_f32(t);
    let b = c.create_device_buffer(4 * len as u64).map_err(backend)?;
    c.upload(&b, 0, bytemuck::cast_slice(&v)).map_err(backend)?;
    Ok(b)
}

struct Layer {
    /// Tokens that a token sees, itself included.
    window: usize,
    /// The context: mix of the taps, its norm, keys and values.
    mix: Buffer,
    ctx_norm: Buffer,
    ctx_k: Mat,
    ctx_v: Mat,
    ctx_k_norm: Buffer,
    /// The steps.
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    ffn_norm: Buffer,
    gate: Mat,
    up: Mat,
    down: Mat,
    /// A paged cache of `cap` tokens, which `pages` uses as a ring.
    kv: Buffer,
    pages: Buffer,
    cap: usize,
    /// First context token that is still in them.
    from: usize,
}

struct Shape {
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_vocab: usize,
    eps: f32,
    rope_base: f32,
}

/// Buffers of `inject` for `CHUNK` tokens (the taps for all of a batch).
struct Inject {
    /// [3][cap][n_embd]: the final states come from the caller.
    taps: Buffer,
    cap: usize,
    /// [TAPS][CHUNK][n_embd]
    normed: Buffer,
    /// [layer][CHUNK][n_embd], and keys and values of the same shape
    x: Buffer,
    k: Buffer,
    v: Buffer,
}

/// Buffers of a step.
struct Step {
    embd: Buffer,
    x: Buffer,
    xn: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    y: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    logits: Buffer,
    ids: Buffer,
    /// Probability of each of `ids`.
    probs: Buffer,
}

pub(crate) struct DraftHead {
    ctx: Arc<VkContext>,
    s: Shape,
    layers: Vec<Layer>,
    tok_norm: Buffer,
    tok_bias: Buffer,
    out_norm: Buffer,
    /// Of the state that a step hands to the next one.
    rec_norm: Buffer,
    first_mix: Buffer,
    first_norm: Buffer,
    output: Mat,
    embd: Mat,
    /// Its vocabulary has only the common tokens: their ids in the target's.
    ids: Vec<u32>,
    ones: Buffer,
    /// [STATES][n_embd]
    states: Buffer,
    /// The one of the last context token.
    state: usize,
    inject: Inject,
    step: Step,
    /// Context tokens in the rings end here.
    end: usize,
    drafts: usize,
}

/// Target layers whose inputs are the taps: the passes over the core that start or end there, and the final states.
fn tap_layers(g: &GgufFile) -> Option<Vec<usize>> {
    Some(g.ints("dflash.target_layers")?.iter().map(|&l| l as usize).collect())
}

/// Whether `g` is a draft head for a Neutrino-2 with `n_embd` channels.
pub(crate) fn is_draft_head(g: &GgufFile, n_embd: usize) -> bool {
    g.architecture() == Some("dflash") && g.tensor("rec_norm.weight").is_some() && g.arch_u64("embedding_length") == Some(n_embd as u64)
}

impl DraftHead {
    /// Bytes that `new` takes for batches of `cap` tokens.
    pub fn bytes(g: &GgufFile, cap: usize) -> u64 {
        let n = |k: &str| g.arch_u64(k).unwrap_or(0);
        let page = ocak_vk::kv_page_words(n("attention.head_count_kv") as usize, n("attention.key_length") as usize);
        let windows = 2 * ring(n("attention.sliding_window") as usize) + ring(n("attention.sliding_window_global") as usize);
        let weights: u64 = g.tensors.iter().map(|t| t.n_bytes).sum();
        weights + (4 * windows / PAGE * page) as u64 + 4 * n("embedding_length") * (3 * cap + 16 * CHUNK) as u64
    }

    /// `taps`: the layers of the target that the caller hands to `tap`.
    pub fn new(
        ctx: Arc<VkContext>,
        g: &GgufFile,
        n_embd: usize,
        n_vocab: usize,
        taps: [usize; TAPS],
        cap: usize,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        if !is_draft_head(g, n_embd) || tap_layers(g).as_deref() != Some(&taps[..]) {
            return Err(invalid("target layers"));
        }
        let num = |k: &str| g.arch_u64(k).filter(|&v| v > 0).map(|v| v as usize).ok_or_else(|| invalid(k));
        let output = g.tensor("output.weight").ok_or_else(|| invalid("output.weight"))?;
        let s = Shape {
            n_embd,
            n_ff: num("feed_forward_length")?,
            n_head: num("attention.head_count")?,
            n_kv: num("attention.head_count_kv")?,
            head_dim: num("attention.key_length")?,
            n_vocab: output.n_rows(),
            eps: g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            rope_base: g.arch_f64("rope.freq_base").unwrap_or(1e6) as f32,
        };
        if s.head_dim > 128 || !s.n_head.is_multiple_of(s.n_kv) {
            return Err(invalid("attention"));
        }
        let ids = g
            .tensor("d2t")
            .filter(|t| t.ty == ocak_gguf::GgmlType::I32 && t.n_elems() as usize == s.n_vocab)
            .ok_or_else(|| invalid("d2t"))?;
        let ids: Vec<u32> = g
            .tensor_data(ids)
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if ids.iter().any(|&t| t as usize >= n_vocab) {
            return Err(invalid("d2t"));
        }
        let (small, large) = (num("attention.sliding_window")?, num("attention.sliding_window_global")?);
        let pattern = g
            .ints("dflash.attention.sliding_window_pattern")
            .ok_or_else(|| invalid("sliding_window_pattern"))?;
        let n_layer = num("block_count")?;
        if pattern.len() != n_layer || small.min(large) < CHUNK {
            return Err(invalid("sliding_window"));
        }

        let c = &ctx;
        let mk = |n: usize| c.create_device_buffer(4 * n as u64).map_err(backend);
        let (heads, kv) = (s.n_head * s.head_dim, s.n_kv * s.head_dim);
        let layer = |(i, &swa): (usize, &i64)| {
            let f = |n: &str, len| floats(c, g, &format!("blk.{i}.{n}.weight"), len);
            let m = |n: &str, k, m| Mat::load(c, g, &format!("blk.{i}.{n}.weight"), k, m);
            let window = if swa != 0 { small } else { large };
            let cap = ring(window);
            let pages: Vec<u32> = (0..max_ctx.div_ceil(PAGE) + 2).map(|p| (p % (cap / PAGE)) as u32).collect();
            let table = mk(pages.len())?;
            c.upload(&table, 0, bytemuck::cast_slice(&pages)).map_err(backend)?;
            Ok::<_, EngineError>(Layer {
                window,
                mix: f("ctx_mix", TAPS * n_embd)?,
                ctx_norm: f("ctx_norm", n_embd)?,
                ctx_k: m("attn_k_ctx", n_embd, kv)?,
                ctx_v: m("attn_v_ctx", n_embd, kv)?,
                ctx_k_norm: f("attn_k_ctx_norm", s.head_dim)?,
                attn_norm: f("attn_norm", n_embd)?,
                q: m("attn_q", n_embd, heads)?,
                k: m("attn_k", n_embd, kv)?,
                v: m("attn_v", n_embd, kv)?,
                out: m("attn_output", heads, n_embd)?,
                q_norm: f("attn_q_norm", s.head_dim)?,
                k_norm: f("attn_k_norm", s.head_dim)?,
                ffn_norm: f("ffn_norm", n_embd)?,
                gate: m("ffn_gate", n_embd, s.n_ff)?,
                up: m("ffn_up", n_embd, s.n_ff)?,
                down: m("ffn_down", s.n_ff, n_embd)?,
                kv: mk(cap / PAGE * ocak_vk::kv_page_words(s.n_kv, s.head_dim))?,
                pages: table,
                cap,
                from: 0,
            })
        };
        let layers = pattern.iter().enumerate().map(layer).collect::<Result<Vec<_>, _>>()?;
        let ones = mk(n_embd)?;
        c.upload(&ones, 0, bytemuck::cast_slice(&vec![1f32; n_embd])).map_err(backend)?;
        let drafts = std::env::var("OCAK_NEUTRINO_DRAFTS").ok().and_then(|v| v.parse().ok());
        Ok(Self {
            tok_norm: floats(c, g, "token_embd_norm.weight", n_embd)?,
            tok_bias: floats(c, g, "token_embd_norm.bias", n_embd)?,
            out_norm: floats(c, g, "output_norm.weight", n_embd)?,
            rec_norm: floats(c, g, "rec_norm.weight", n_embd)?,
            first_mix: floats(c, g, "markov_ctx_mix.weight", TAPS * n_embd)?,
            first_norm: floats(c, g, "markov_ctx_norm.weight", n_embd)?,
            output: Mat::load(c, g, "output.weight", n_embd, s.n_vocab)?,
            embd: Mat::load(c, g, "draft_embd.weight", n_embd, s.n_vocab)?,
            ids,
            ones,
            states: mk(STATES * n_embd)?,
            state: 0,
            inject: Inject {
                taps: mk((TAPS - 1) * cap * n_embd)?,
                cap,
                normed: mk(TAPS * CHUNK * n_embd)?,
                x: mk(n_layer * CHUNK * n_embd)?,
                k: mk(n_layer * CHUNK * kv)?,
                v: mk(n_layer * CHUNK * kv)?,
            },
            step: Step {
                embd: mk(n_embd)?,
                x: mk(n_embd)?,
                xn: mk(n_embd)?,
                q: mk(heads)?,
                k: mk(kv)?,
                v: mk(kv)?,
                attn: mk(heads)?,
                y: mk(n_embd)?,
                gate: mk(s.n_ff)?,
                up: mk(s.n_ff)?,
                act: mk(s.n_ff)?,
                logits: mk(s.n_vocab)?,
                ids: mk(MAX_DRAFTS)?,
                probs: mk(MAX_DRAFTS)?,
            },
            end: 0,
            drafts: drafts.unwrap_or(DRAFTS).clamp(1, MAX_DRAFTS),
            layers,
            s,
            ctx,
        })
    }

    /// Tokens per answer.
    pub fn drafts(&self) -> usize {
        self.drafts
    }

    /// Context tokens before the last one that a draft can depend on.
    pub fn reach(&self) -> usize {
        self.layers.iter().map(|l| l.window).max().unwrap_or(0)
    }

    /// Drafting goes on after row `row` of the last batch instead of its end.
    pub fn go_back(&mut self, row: usize) {
        self.end = self.end + row - self.state;
        self.state = row;
    }

    /// The context so far is of another sequence than the next one.
    pub fn forget(&mut self) {
        self.end = 0;
    }

    /// Keeps the target's states `x` of `n` tokens as tap `i` (not the last one).
    pub fn tap(&self, rec: &mut Recorder<'_>, i: usize, x: &Buffer, n: u32) {
        let at = (i * self.inject.cap * self.s.n_embd) as u64;
        rec.copy(x, 0, &self.inject.taps, at, n * self.s.n_embd as u32);
    }

    /// Takes the context tokens from `pos` on, whose taps are there and whose final states are in `last`.
    pub fn record_context(&mut self, rec: &mut Recorder<'_>, last: &Buffer, pos: usize, n: usize) {
        let (s, b) = (&self.s, &self.inject);
        let (ne, hd, nkv) = (s.n_embd as u32, s.head_dim as u32, s.n_kv as u32);
        let kv = s.n_kv * s.head_dim;
        let part = (CHUNK * s.n_embd) as u32;
        let mut off = 0;
        while off < n {
            let r = (n - off).min(CHUNK);
            let rows = r as u32;
            for i in 0..TAPS {
                let (x, at) = if i + 1 < TAPS { (&b.taps, i * b.cap) } else { (last, 0) };
                let at = ((at + off) * s.n_embd) as u64;
                rec.rms_norm_batch(x, at, &self.ones, 0, &b.normed, i as u64 * part as u64, ne, s.eps, rows);
            }
            rec.barrier();
            for (i, l) in self.layers.iter().enumerate() {
                rec.tap_mix(&b.normed, 0, part, &l.mix, &b.x, i as u64 * part as u64, ne, rows);
            }
            let kept = r.min(STATES);
            if off + r == n {
                let first = ((r - kept) * s.n_embd) as u64;
                rec.tap_mix(&b.normed, first, part, &self.first_mix, &self.states, 0, ne, kept as u32);
                self.state = kept - 1;
            }
            rec.barrier();
            for (i, l) in self.layers.iter().enumerate() {
                let at = i as u64 * part as u64;
                rec.rms_norm_batch(&b.x, at, &l.ctx_norm, 0, &b.x, at, ne, s.eps, rows);
            }
            if off + r == n {
                rec.rms_norm_batch(&self.states, 0, &self.first_norm, 0, &self.states, 0, ne, s.eps, kept as u32);
            }
            rec.barrier();
            let kv_at = |i: usize| (i * CHUNK * kv) as u64;
            for (i, l) in self.layers.iter().enumerate() {
                l.ctx_k.mul(rec, &b.x, i as u64 * part as u64, &b.k, kv_at(i), rows);
                l.ctx_v.mul(rec, &b.x, i as u64 * part as u64, &b.v, kv_at(i), rows);
            }
            rec.barrier();
            for (i, l) in self.layers.iter().enumerate() {
                rec.rms_norm_heads_batch(&b.k, kv_at(i), &l.ctx_k_norm, nkv, hd, s.eps, rows);
            }
            rec.barrier();
            for i in 0..self.layers.len() {
                let p = (pos + off) as u32;
                rec.rope_ext_batch(&b.k, 0, &b.k, kv_at(i), &self.ones, false, 0, nkv, hd, hd, p, s.rope_base, 1, rows);
            }
            rec.barrier();
            for (i, l) in self.layers.iter().enumerate() {
                let p = (pos + off) as u32;
                rec.kv_write_batch(&b.k, kv_at(i), &b.v, kv_at(i), &l.kv, 0, &l.pages, 0, p, nkv * hd, hd, rows);
            }
            rec.barrier();
            off += r;
        }
        for l in &mut self.layers {
            if pos > self.end || pos < l.from {
                l.from = pos;
            }
            l.from = l.from.max((pos + n + STATES).saturating_sub(l.cap));
        }
        self.end = pos + n;
    }

    /// The tokens after the one at `pos`, whose embedding in the target is `embd`, as the head guesses them.
    pub fn draft(&self, embd: &[f32], pos: usize, n: usize) -> Result<Vec<u32>, EngineError> {
        let n = n.min(self.drafts);
        if n == 0 || pos != self.end || pos == 0 {
            return Ok(Vec::new());
        }
        let (s, b) = (&self.s, &self.step);
        let (ne, hd, nh, nkv) = (s.n_embd as u32, s.head_dim as u32, s.n_head as u32, s.n_kv as u32);
        let mut rec = self.ctx.try_begin().map_err(backend)?;
        rec.set_defer_barriers(true);
        rec.update(&b.embd, 0, bytemuck::cast_slice(embd));
        rec.barrier();
        for i in 0..n {
            let p = pos + i;
            if i == 0 {
                rec.rms_norm(&b.embd, 0, &self.tok_norm, 0, &b.xn, 0, ne, s.eps);
                rec.copy(&self.states, (self.state * s.n_embd) as u64, &b.x, 0, ne);
            } else {
                rec.embed_id(self.embd.ty, &self.embd.buf, &b.ids, i as u32 - 1, &b.embd, 0, ne);
                rec.rms_norm(&b.x, 0, &self.rec_norm, 0, &b.x, 0, ne, s.eps);
                rec.barrier();
                rec.rms_norm(&b.embd, 0, &self.tok_norm, 0, &b.xn, 0, ne, s.eps);
            }
            rec.barrier();
            rec.add(&b.x, 0, &b.xn, 0, ne);
            rec.barrier();
            rec.add(&b.x, 0, &self.tok_bias, 0, ne);
            rec.barrier();
            for l in &self.layers {
                rec.rms_norm(&b.x, 0, &l.attn_norm, 0, &b.xn, 0, ne, s.eps);
                rec.barrier();
                l.q.mul(&mut rec, &b.xn, 0, &b.q, 0, 1);
                l.k.mul(&mut rec, &b.xn, 0, &b.k, 0, 1);
                l.v.mul(&mut rec, &b.xn, 0, &b.v, 0, 1);
                rec.barrier();
                rec.rms_norm_heads(&b.q, 0, &l.q_norm, nh, hd, s.eps);
                rec.rms_norm_heads(&b.k, 0, &l.k_norm, nkv, hd, s.eps);
                rec.barrier();
                rec.rope_ext_batch(&b.q, 0, &b.k, 0, &self.ones, false, nh, nkv, hd, hd, p as u32, s.rope_base, 1, 1);
                rec.barrier();
                // Also for the next steps; the context takes its place later.
                rec.kv_write(&b.k, 0, &b.v, 0, &l.kv, 0, &l.pages, 0, p as u32, nkv * hd, hd);
                rec.barrier();
                let seen = (p + 1 - l.from).min(l.window) as u32;
                rec.attention_swa(&b.q, 0, &l.kv, 0, &l.pages, 0, &b.attn, 0, nh, nkv, hd, p as u32, seen);
                rec.barrier();
                l.out.mul(&mut rec, &b.attn, 0, &b.y, 0, 1);
                rec.barrier();
                rec.add(&b.x, 0, &b.y, 0, ne);
                rec.barrier();
                rec.rms_norm(&b.x, 0, &l.ffn_norm, 0, &b.xn, 0, ne, s.eps);
                rec.barrier();
                l.gate.mul(&mut rec, &b.xn, 0, &b.gate, 0, 1);
                l.up.mul(&mut rec, &b.xn, 0, &b.up, 0, 1);
                rec.barrier();
                rec.swiglu(&b.gate, 0, &b.up, 0, &b.act, 0, s.n_ff as u32);
                rec.barrier();
                l.down.mul(&mut rec, &b.act, 0, &b.y, 0, 1);
                rec.barrier();
                rec.add(&b.x, 0, &b.y, 0, ne);
                rec.barrier();
            }
            rec.rms_norm(&b.x, 0, &self.out_norm, 0, &b.xn, 0, ne, s.eps);
            rec.barrier();
            self.output.mul(&mut rec, &b.xn, 0, &b.logits, 0, 1);
            rec.barrier();
            rec.argmax_at(&b.logits, 0, &b.ids, i as u32, s.n_vocab as u32);
            rec.top_prob(&b.logits, 0, &b.probs, i as u32, s.n_vocab as u32);
            rec.barrier();
        }
        let (mut best, mut probs) = (vec![0u32; n], vec![0.0f32; n]);
        rec.finish_and_read(&mut [
            (&b.ids, 0, bytemuck::cast_slice_mut(&mut best)),
            (&b.probs, 0, bytemuck::cast_slice_mut(&mut probs)),
        ])
        .map_err(backend)?;
        let mut all = 1.0;
        let sure = probs.iter().take_while(|&&p| {
            all *= p;
            all >= SURE
        });
        best.truncate(sure.count());
        Ok(best.into_iter().map(|i| self.ids[i as usize]).collect())
    }
}
