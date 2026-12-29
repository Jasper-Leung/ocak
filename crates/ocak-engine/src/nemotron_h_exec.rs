//! CPU reference executor and shared configuration for NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`, e.g.
//! Nemotron 3 Nano 30B-A3B).
//!
//! Architecture summary (llama.cpp `src/models/nemotron-h.cpp` + `mamba-base.cpp`): every block is
//! `x += op(rms_norm(x))` with exactly one op per block, read from the per-layer GGUF arrays:
//! - `attention.head_count_kv[i] > 0`: GQA attention without positional encoding and without QK-norm.
//! - `feed_forward_length[i] > 0`: squared-ReLU FFN (no gate matrix), either dense (`ffn_up` / `ffn_down`) or routed
//!   experts (sigmoid router with `exp_probs_b` selection bias, normalized weights times `expert_weights_scale`) plus a
//!   shared expert.
//! - otherwise Mamba2: `ssm_in` -> `z | xBC | dt`, causal conv (+ bias, SiLU) on `xBC`, a selective scan with one scalar
//!   decay per head, `y = (scan + D x) * silu(z)`, RMS norm per group of `d_inner / n_group`, `ssm_out`.
//!
//! IBM Granite 4.0-H (`granitehybrid`, llama.cpp `granite-hybrid.cpp`) runs here too. One of its blocks is two of these: a
//! mixer (Mamba2 or attention) and an FFN, which has a SiLU gate and, with experts, a softmax router. `GraniteScales`
//! go into the weights' scales, the norms and the embedding.

use std::collections::HashMap;
use std::sync::Arc;

use ocak_cpu::{
    gemv::{gemm, gemm_serial},
    ops,
};
use ocak_gguf::{quant::dequantize_row, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::exec::{EngineError, Executor, Out};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NhKind {
    Mamba,
    Attn,
    Ffn,
}

#[derive(Clone, Debug)]
pub struct NemotronHCfg {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub kinds: Vec<NhKind>,
    pub head_count_kv: Vec<usize>,
    pub n_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub exp_scale: f32,
    pub exp_norm: bool,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_head: usize,
    pub ssm_n_group: usize,
    pub eps: f32,
    /// Epsilon of the norm inside a Mamba2 op.
    pub ssm_eps: f32,
    pub n_ctx: usize,
    /// Granite: two ops per block of the file, FFNs with a SiLU gate, softmax router.
    pub granite: bool,
    pub embd_scale: f32,
    /// Extra scale of the queries, on top of `1 / sqrt(head_dim)`.
    pub query_scale: f32,
    pub logit_scale: f32,
}

/// The architectures `NemotronHCfg` reads.
pub fn is_nemotron_h(arch: &str) -> bool {
    arch.starts_with("nemotron_h") || arch == "granitehybrid"
}

impl NemotronHCfg {
    /// Name of tensor `s` of op `i`.
    pub fn tensor_name(&self, i: usize, s: &str) -> String {
        format!("blk.{}.{s}", if self.granite { i / 2 } else { i })
    }

    pub fn norm_name(&self, i: usize) -> String {
        self.tensor_name(
            i,
            if self.granite && i % 2 == 1 {
                "ffn_norm.weight"
            } else {
                "attn_norm.weight"
            },
        )
    }

    /// Op `i` has routed experts.
    pub fn is_moe(&self, g: &GgufFile, i: usize) -> bool {
        self.kinds[i] == NhKind::Ffn && g.tensor(&self.tensor_name(i, "ffn_gate_inp.weight")).is_some()
    }

    /// The final norm, with the logit scale: the head is linear.
    pub fn output_norm(&self, g: &GgufFile) -> Result<Vec<f32>, EngineError> {
        let mut w = req_f32(g, "output_norm.weight")?;
        w.iter_mut().for_each(|v| *v *= self.logit_scale);
        Ok(w)
    }

    /// `weight_scales`, with the attention scale on the queries.
    pub(crate) fn weight_scales(&self, g: &GgufFile) -> Result<HashMap<String, f32>, EngineError> {
        let mut m = weight_scales(g)?;
        if self.query_scale != 1.0 {
            for i in (0..self.n_layer).filter(|&i| self.kinds[i] == NhKind::Attn) {
                *m.entry(self.tensor_name(i, "attn_q.weight")).or_insert(1.0) *= self.query_scale;
            }
        }
        Ok(m)
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self, EngineError> {
        let arch = g
            .architecture()
            .ok_or_else(|| EngineError::Unsupported("nemotron_h: no architecture".into()))?
            .to_string();
        let req = |k: &str| {
            g.arch_u64(k)
                .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing {arch}.{k}")))
        };
        let n_layer = req("block_count")? as usize;
        let n_embd = req("embedding_length")? as usize;
        let n_head = g
            .arch_u64("attention.head_count")
            .or_else(|| {
                g.ints(&format!("{arch}.attention.head_count"))
                    .and_then(|a| a.iter().copied().max().map(|v| v as u64))
            })
            .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing attention.head_count")))? as usize;
        let head_dim = g
            .arch_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head.max(1));
        let n_vocab = g
            .tensor("token_embd.weight")
            .ok_or_else(|| EngineError::Unsupported(format!("{arch}: missing token_embd.weight")))?
            .n_rows();
        let int_arr = |k: &str| -> Vec<usize> {
            if let Some(a) = g.ints(&format!("{arch}.{k}")) {
                a.iter().take(n_layer).map(|&v| v.max(0) as usize).collect()
            } else {
                vec![g.arch_u64(k).map(|v| v as usize).unwrap_or(0); n_layer]
            }
        };
        let mut head_count_kv = int_arr("attention.head_count_kv");
        let mut n_ff = int_arr("feed_forward_length");
        if head_count_kv.len() != n_layer || n_ff.len() != n_layer {
            return Err(EngineError::Unsupported(format!("{arch}: per-layer array length mismatch")));
        }
        let granite = arch == "granitehybrid";
        let n_layer = if granite {
            if g.arch_bool("rope.scaling.finetuned") != Some(false) {
                return Err(EngineError::Unsupported(format!("{arch}: attention with positions")));
            }
            head_count_kv = head_count_kv.iter().flat_map(|&kv| [kv, 0]).collect();
            n_ff = n_ff.iter().flat_map(|&ff| [0, ff]).collect();
            if n_ff.iter().skip(1).step_by(2).any(|&ff| ff == 0) {
                return Err(EngineError::Unsupported(format!("{arch}: missing {arch}.feed_forward_length")));
            }
            2 * n_layer
        } else {
            n_layer
        };
        let kinds: Vec<NhKind> = (0..n_layer)
            .map(|i| {
                if head_count_kv[i] > 0 {
                    NhKind::Attn
                } else if n_ff[i] > 0 {
                    NhKind::Ffn
                } else {
                    NhKind::Mamba
                }
            })
            .collect();
        let n_expert = g.arch_u64("expert_count").unwrap_or(0) as usize;
        // Scalar, or one count per layer (Nemotron 3.5 Bolt: 9 on MoE layers, 0 elsewhere); every MoE layer must agree.
        let n_used = match g.ints(&format!("{arch}.expert_used_count")) {
            Some(a) => {
                let used: Vec<usize> = a.iter().filter(|&&v| v > 0).map(|&v| v as usize).collect();
                if used.windows(2).any(|w| w[0] != w[1]) {
                    return Err(EngineError::Unsupported(format!("{arch}: per-layer expert_used_count differs")));
                }
                used.first().copied().unwrap_or(0)
            }
            None => g.arch_u64("expert_used_count").unwrap_or(0) as usize,
        };
        if n_expert > 512 || n_used > n_expert {
            return Err(EngineError::Unsupported(format!("{arch}: {n_expert} experts / {n_used} used")));
        }
        let n_ff_exp = g.arch_u64("expert_feed_forward_length").map(|v| v as usize).unwrap_or(0);
        let n_ff_shexp = g.arch_u64("expert_shared_feed_forward_length").map(|v| v as usize).unwrap_or(0);
        let exp_scale = g
            .arch_f64("expert_weights_scale")
            .map(|v| v as f32)
            .filter(|&v| v != 0.0)
            .unwrap_or(1.0);
        let exp_norm = g.get_bool(&format!("{arch}.expert_weights_norm")).unwrap_or(false);
        let grouped =
            |k: &str| g.ints(&format!("{arch}.{k}")).is_some_and(|a| a.iter().any(|&v| v > 1)) || g.arch_u64(k).is_some_and(|v| v > 1);
        if grouped("expert_group_count") || grouped("expert_group_used_count") {
            return Err(EngineError::Unsupported(format!("{arch}: grouped expert routing")));
        }
        let ssm_d_conv = req("ssm.conv_kernel")? as usize;
        let ssm_d_inner = req("ssm.inner_size")? as usize;
        let ssm_d_state = req("ssm.state_size")? as usize;
        let ssm_n_head = req("ssm.time_step_rank")? as usize;
        let ssm_n_group = req("ssm.group_count")? as usize;
        if ssm_d_conv < 2
            || ssm_n_head == 0
            || ssm_n_group == 0
            || !ssm_d_inner.is_multiple_of(ssm_n_head)
            || !ssm_d_inner.is_multiple_of(ssm_n_group)
            || !ssm_n_head.is_multiple_of(ssm_n_group)
        {
            return Err(EngineError::Unsupported(format!("{arch}: invalid ssm dimensions")));
        }
        let eps = g.arch_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let n_ctx = g.arch_u64("context_length").unwrap_or(4096) as usize;
        let s = if granite {
            crate::config::GraniteScales::read(g, eps, head_dim)?
        } else {
            crate::config::GraniteScales {
                embd: 1.0,
                eps,
                logit: 1.0,
                query_key: 1.0,
            }
        };
        if granite {
            // The executors size their buffers by the metadata.
            for t in g.tensors.iter().filter(|t| t.name.starts_with("blk.")) {
                let want = match t.name.split('.').nth(2).unwrap_or("") {
                    "ffn_gate" | "ffn_up" | "ffn_gate_exps" | "ffn_up_exps" => [n_embd, n_ff[1]],
                    "ffn_down" | "ffn_down_exps" => [n_ff[1], n_embd],
                    "ffn_gate_shexp" | "ffn_up_shexp" => [n_embd, n_ff_shexp],
                    "ffn_down_shexp" => [n_ff_shexp, n_embd],
                    "ffn_gate_inp" => [n_embd, n_expert],
                    _ => continue,
                };
                let experts = if t.name.contains("_exps.") { n_expert } else { 1 };
                if [t.ne[0], t.ne[1], t.ne[2].max(1)] != [want[0] as u64, want[1] as u64, experts as u64] {
                    return Err(EngineError::Unsupported(format!("{arch}: {} has the shape {:?}", t.name, t.ne)));
                }
            }
            if n_ff.iter().skip(1).step_by(2).any(|&ff| ff != n_ff[1]) {
                return Err(EngineError::Unsupported(format!("{arch}: blocks with different FFN widths")));
            }
        }
        Ok(Self {
            arch,
            n_layer,
            n_embd,
            n_vocab,
            n_head,
            head_dim,
            kinds,
            head_count_kv,
            n_ff,
            n_expert,
            n_used,
            n_ff_exp,
            n_ff_shexp,
            exp_scale,
            exp_norm,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_n_head,
            ssm_n_group,
            eps: s.eps,
            ssm_eps: eps,
            n_ctx,
            granite,
            embd_scale: s.embd,
            query_scale: s.query_key * s.query_key,
            logit_scale: s.logit,
        })
    }

    /// Conv channels of a Mamba2 layer: `x | B | C`.
    #[inline]
    pub fn conv_channels(&self) -> usize {
        self.ssm_d_inner + 2 * self.ssm_n_group * self.ssm_d_state
    }

    /// Width of `ssm_in`'s output: `z | xBC | dt`.
    #[inline]
    pub fn in_proj_width(&self) -> usize {
        self.ssm_d_inner + self.conv_channels() + self.ssm_n_head
    }

    #[inline]
    pub fn ssm_head_dim(&self) -> usize {
        self.ssm_d_inner / self.ssm_n_head
    }

    pub fn n_attn_layers(&self) -> usize {
        self.kinds.iter().filter(|&&k| k == NhKind::Attn).count()
    }

    pub fn n_mamba_layers(&self) -> usize {
        self.kinds.iter().filter(|&&k| k == NhKind::Mamba).count()
    }
}

/// `log(1 + exp(x))` as llama.cpp's `ggml_compute_softplus_f32`.
#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn relu2(x: f32) -> f32 {
    let r = x.max(0.0);
    r * r
}

/// Scalar output scales of matmul weights: `X.scale` (one float) next to `X.weight`, keyed by the weight's name.
/// Per-expert scales are not supported.
pub(crate) fn weight_scales(g: &GgufFile) -> Result<HashMap<String, f32>, EngineError> {
    let mut m = HashMap::new();
    for t in &g.tensors {
        let Some(base) = t.name.strip_suffix(".scale") else { continue };
        let w = format!("{base}.weight");
        if g.tensor(&w).is_none() {
            continue;
        }
        let v = g.tensor_to_f32(t);
        if v.len() != 1 {
            return Err(EngineError::Unsupported(format!("nemotron_h: {} has {} scales", t.name, v.len())));
        }
        m.insert(w, v[0]);
    }
    Ok(m)
}

fn req_t(g: &GgufFile, name: &str) -> Result<TensorInfo, EngineError> {
    g.tensor(name)
        .cloned()
        .ok_or_else(|| EngineError::Unsupported(format!("nemotron_h: missing tensor {name}")))
}

fn req_f32(g: &GgufFile, name: &str) -> Result<Vec<f32>, EngineError> {
    let t = req_t(g, name)?;
    Ok(g.tensor_to_f32(&t))
}

/// Softmax router: the `n_used` largest logits, their weights renormalized.
fn softmax_top(logits: &[f32], n_used: usize, scale: f32) -> (Vec<u32>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(n_used);
    let max = order.first().map_or(0.0, |&e| logits[e]);
    let p: Vec<f32> = order.iter().map(|&e| (logits[e] - max).exp()).collect();
    let sum: f32 = p.iter().sum();
    (
        order.iter().map(|&e| e as u32).collect(),
        p.iter().map(|p| p / sum * scale).collect(),
    )
}

/// Routed experts for the tokens of `x`: `out[t] = sum_k ws[t,k] * down_e(h_e(x[t]))` with `e = ids[t,k]`. `h` is
/// `silu(gate) * up` with a gate, else `relu(up)^2`. Each expert reads its weights once for all of its tokens.
pub(crate) fn routed_experts(
    g: &GgufFile,
    gate: Option<&TensorInfo>,
    [up, down]: [&TensorInfo; 2],
    ids: &[u32],
    ws: &[f32],
    x: &[f32],
    n_used: usize,
) -> Vec<f32> {
    /// Tokens per task: a popular expert's work is shared between threads.
    const TASK: usize = 32;
    let (din, nf, dout) = (up.ne[0] as usize, up.ne[1] as usize, down.ne[1] as usize);
    let n_exp = up.ne[2].max(1) as usize;
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
    for (k, &e) in ids.iter().enumerate() {
        if let Some(u) = uses.get_mut(e as usize) {
            u.push(k);
        }
    }
    let tasks: Vec<(usize, &[usize])> = uses
        .iter()
        .enumerate()
        .flat_map(|(e, u)| u.chunks(TASK).map(move |u| (e, u)))
        .collect();
    let row = |ti: &TensorInfo, e: usize| {
        let d = g.tensor_data(ti);
        let n = d.len() / n_exp;
        &d[e * n..(e + 1) * n]
    };
    let parts: Vec<Vec<f32>> = tasks
        .par_iter()
        .with_max_len(1)
        .map(|&(e, used)| {
            let n = used.len();
            let mut xs = Vec::with_capacity(n * din);
            for &k in used {
                xs.extend_from_slice(&x[k / n_used * din..(k / n_used + 1) * din]);
            }
            let mut h = vec![0.0f32; n * nf];
            gemm_serial(up.ty, row(up, e), &xs, &mut h, din, nf, n);
            if let Some(gate) = gate {
                let (mut gv, mut a) = (vec![0.0f32; n * nf], vec![0.0f32; n * nf]);
                gemm_serial(gate.ty, row(gate, e), &xs, &mut gv, din, nf, n);
                ops::swiglu(&gv, &h, &mut a);
                h = a;
            } else {
                h.iter_mut().for_each(|v| *v = relu2(*v));
            }
            let mut y = vec![0.0f32; n * dout];
            gemm_serial(down.ty, row(down, e), &h, &mut y, nf, dout, n);
            y
        })
        .collect();
    let mut out = vec![0.0f32; ids.len() / n_used * dout];
    for (ys, (_, used)) in parts.iter().zip(&tasks) {
        for (y, &k) in ys.chunks(dout).zip(*used) {
            let t = k / n_used;
            ops::axpy_f32(&mut out[t * dout..(t + 1) * dout], y, ws[k]);
        }
    }
    out
}

#[allow(clippy::large_enum_variant)]
enum CpuOp {
    Mamba {
        ssm_in: TensorInfo,
        /// `[d_conv][channels]`, the oldest token's weights first.
        conv_w: Vec<f32>,
        conv_b: Vec<f32>,
        dt_b: Vec<f32>,
        a: Vec<f32>,
        d: Vec<f32>,
        norm: Vec<f32>,
        ssm_out: TensorInfo,
        idx: usize,
    },
    Attn {
        wq: TensorInfo,
        wk: TensorInfo,
        wv: TensorInfo,
        wo: TensorInfo,
        n_kv: usize,
        idx: usize,
    },
    Dense {
        gate: Option<TensorInfo>,
        up: TensorInfo,
        down: TensorInfo,
    },
    Moe {
        gate_inp: TensorInfo,
        exp_probs_b: Option<Vec<f32>>,
        latent_down: Option<TensorInfo>,
        latent_up: Option<TensorInfo>,
        gate_exps: Option<TensorInfo>,
        up_exps: TensorInfo,
        down_exps: TensorInfo,
        gate_shexp: Option<TensorInfo>,
        up_shexp: Option<TensorInfo>,
        down_shexp: Option<TensorInfo>,
    },
}

struct CpuLayer {
    norm: Vec<f32>,
    op: CpuOp,
}

struct MambaState {
    /// Conv history `[d_conv - 1][channels]`, oldest first.
    conv: Vec<f32>,
    /// Scan state `[n_head][head_dim][d_state]`.
    ssm: Vec<f32>,
}

struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct NemotronHCpuExec {
    g: Arc<GgufFile>,
    cfg: NemotronHCfg,
    max_ctx: usize,
    tok_embd: TensorInfo,
    output_norm: Vec<f32>,
    output: TensorInfo,
    layers: Vec<CpuLayer>,
    mamba: Vec<MambaState>,
    kv: Vec<KvCache>,
    /// Per-tensor output scales (`X.scale` next to `X.weight`, e.g. NVFP4 projections of Nemotron 3.5 Bolt).
    scales: HashMap<String, f32>,
    last_logits: Vec<f32>,
    last_hidden: Vec<f32>,
}

impl NemotronHCpuExec {
    pub fn new(g: Arc<GgufFile>, max_ctx: usize) -> Result<Self, EngineError> {
        let cfg = NemotronHCfg::from_gguf(&g)?;
        let max_ctx = max_ctx.min(cfg.n_ctx).max(1);
        let tok_embd = req_t(&g, "token_embd.weight")?;
        let output = g.tensor("output.weight").cloned().unwrap_or_else(|| tok_embd.clone());
        let output_norm = cfg.output_norm(&g)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let (mut n_mamba, mut n_attn) = (0usize, 0usize);
        for i in 0..cfg.n_layer {
            let p = |s: &str| cfg.tensor_name(i, s);
            let gate = |s: &str| if cfg.granite { req_t(&g, &p(s)).map(Some) } else { Ok(None) };
            let op = match cfg.kinds[i] {
                NhKind::Mamba => {
                    let conv_b = match g.tensor(&p("ssm_conv1d.bias")) {
                        Some(t) => g.tensor_to_f32(t),
                        None => vec![0.0; cfg.conv_channels()],
                    };
                    let (ch, kc) = (cfg.conv_channels(), cfg.ssm_d_conv);
                    let w = req_f32(&g, &p("ssm_conv1d.weight"))?;
                    let op = CpuOp::Mamba {
                        ssm_in: req_t(&g, &p("ssm_in.weight"))?,
                        conv_w: (0..kc * ch).map(|i| w[i % ch * kc + i / ch]).collect(),
                        conv_b,
                        dt_b: req_f32(&g, &p("ssm_dt.bias"))?,
                        a: req_f32(&g, &p("ssm_a"))?,
                        d: req_f32(&g, &p("ssm_d"))?,
                        norm: req_f32(&g, &p("ssm_norm.weight"))?,
                        ssm_out: req_t(&g, &p("ssm_out.weight"))?,
                        idx: n_mamba,
                    };
                    n_mamba += 1;
                    op
                }
                NhKind::Attn => {
                    let op = CpuOp::Attn {
                        wq: req_t(&g, &p("attn_q.weight"))?,
                        wk: req_t(&g, &p("attn_k.weight"))?,
                        wv: req_t(&g, &p("attn_v.weight"))?,
                        wo: req_t(&g, &p("attn_output.weight"))?,
                        n_kv: cfg.head_count_kv[i],
                        idx: n_attn,
                    };
                    n_attn += 1;
                    op
                }
                NhKind::Ffn => {
                    if cfg.is_moe(&g, i) {
                        CpuOp::Moe {
                            gate_inp: req_t(&g, &p("ffn_gate_inp.weight"))?,
                            exp_probs_b: g.tensor(&p("exp_probs_b.bias")).map(|t| g.tensor_to_f32(t)),
                            latent_down: g.tensor(&p("ffn_latent_down.weight")).cloned(),
                            latent_up: g.tensor(&p("ffn_latent_up.weight")).cloned(),
                            gate_exps: gate("ffn_gate_exps.weight")?,
                            up_exps: req_t(&g, &p("ffn_up_exps.weight"))?,
                            down_exps: req_t(&g, &p("ffn_down_exps.weight"))?,
                            gate_shexp: g.tensor(&p("ffn_gate_shexp.weight")).filter(|_| cfg.granite).cloned(),
                            up_shexp: g.tensor(&p("ffn_up_shexp.weight")).cloned(),
                            down_shexp: g.tensor(&p("ffn_down_shexp.weight")).cloned(),
                        }
                    } else {
                        CpuOp::Dense {
                            gate: gate("ffn_gate.weight")?,
                            up: req_t(&g, &p("ffn_up.weight"))?,
                            down: req_t(&g, &p("ffn_down.weight"))?,
                        }
                    }
                }
            };
            layers.push(CpuLayer {
                norm: req_f32(&g, &cfg.norm_name(i))?,
                op,
            });
        }
        let ch = cfg.conv_channels();
        let mamba = (0..n_mamba)
            .map(|_| MambaState {
                conv: vec![0.0; (cfg.ssm_d_conv - 1) * ch],
                ssm: vec![0.0; cfg.ssm_d_inner * cfg.ssm_d_state],
            })
            .collect();
        let kv = cfg
            .kinds
            .iter()
            .zip(&cfg.head_count_kv)
            .filter(|(k, _)| **k == NhKind::Attn)
            .map(|(_, &nkv)| KvCache {
                k: vec![0.0; max_ctx * nkv * cfg.head_dim],
                v: vec![0.0; max_ctx * nkv * cfg.head_dim],
            })
            .collect();
        let scales = cfg.weight_scales(&g)?;
        Ok(Self {
            g,
            scales,
            last_logits: vec![0.0; cfg.n_vocab],
            last_hidden: vec![0.0; cfg.n_embd],
            cfg,
            max_ctx,
            tok_embd,
            output_norm,
            output,
            layers,
            mamba,
            kv,
        })
    }

    /// `ti` times each of the `n` rows of `xs`.
    fn mm(&self, ti: &TensorInfo, xs: &[f32], n: usize) -> Vec<f32> {
        let mut ys = vec![0.0f32; n * ti.n_rows()];
        gemm(ti.ty, self.g.tensor_data(ti), xs, &mut ys, ti.n_cols(), ti.n_rows(), n);
        if let Some(&s) = self.scales.get(&ti.name) {
            ys.iter_mut().for_each(|v| *v *= s);
        }
        ys
    }

    /// A gated or squared-ReLU FFN: `down(silu(gate) * up)` or `down(relu(up)^2)`.
    fn ffn(&self, gate: Option<&TensorInfo>, up: &TensorInfo, down: &TensorInfo, xs: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.mm(up, xs, n);
        if let Some(gate) = gate {
            let gv = self.mm(gate, xs, n);
            let mut a = vec![0.0f32; h.len()];
            ops::swiglu(&gv, &h, &mut a);
            h = a;
        } else {
            h.iter_mut().for_each(|v| *v = relu2(*v));
        }
        self.mm(down, &h, n)
    }

    /// Mamba2 op `li` for `n` consecutive tokens; `cur` holds their normed inputs.
    fn mamba(&mut self, li: usize, cur: &[f32], n: usize) -> Vec<f32> {
        let CpuOp::Mamba {
            ssm_in,
            conv_w,
            conv_b,
            dt_b,
            a,
            d,
            norm,
            ssm_out,
            idx,
        } = &self.layers[li].op
        else {
            unreachable!()
        };
        let c = &self.cfg;
        let (di, ch, nh, ng) = (c.ssm_d_inner, c.conv_channels(), c.ssm_n_head, c.ssm_n_group);
        let (ds, kc, hd, width) = (c.ssm_d_state, c.ssm_d_conv, c.ssm_head_dim(), c.in_proj_width());
        // Per token: `z | xBC | dt`.
        let proj = self.mm(ssm_in, cur, n);
        let st = &mut self.mamba[*idx];

        // Causal conv over the history and these tokens, + bias, SiLU.
        let mut hist = std::mem::take(&mut st.conv);
        for p in proj.chunks(width) {
            hist.extend_from_slice(&p[di..di + ch]);
        }
        let ones = vec![1.0f32; ch];
        let mut xbc = vec![0.0f32; n * ch];
        xbc.par_chunks_mut(ch).enumerate().for_each(|(t, out)| {
            let mut acc = conv_b.clone();
            for tap in 0..kc {
                let (h, w) = (&hist[(t + tap) * ch..(t + tap + 1) * ch], &conv_w[tap * ch..(tap + 1) * ch]);
                for ((a, h), w) in acc.iter_mut().zip(h).zip(w) {
                    *a += h * w;
                }
            }
            ops::swiglu(&acc, &ones, out);
        });
        hist.drain(..n * ch);
        st.conv = hist;

        // The scan, one head after the other so that its state stays in the core's cache. `ys`: `[head][token][head_dim]`.
        let mut ys = vec![0.0f32; n * di];
        ys.par_chunks_mut(n * hd)
            .zip(st.ssm.par_chunks_mut(hd * ds))
            .enumerate()
            .with_min_len(if n == 1 { 8 } else { 1 })
            .for_each(|(h, (ys, state))| {
                let g = h / (nh / ng);
                for (t, y) in ys.chunks_mut(hd).enumerate() {
                    let xbc = &xbc[t * ch..(t + 1) * ch];
                    let (bm, cm) = xbc[di..].split_at(ng * ds);
                    let (bg, cg) = (&bm[g * ds..(g + 1) * ds], &cm[g * ds..(g + 1) * ds]);
                    let dt = softplus(proj[t * width + di + ch + h] + dt_b[h]);
                    let decay = (dt * a[h]).exp();
                    let x = &xbc[h * hd..(h + 1) * hd];
                    for ((y, &x), row) in y.iter_mut().zip(x).zip(state.chunks_mut(ds)) {
                        *y = ops::ssm_scan_row(row, bg, cg, decay, x * dt) + x * d[h];
                    }
                }
            });

        let gs = di / ng;
        let mut normed = vec![0.0f32; n * di];
        normed.par_chunks_mut(di).enumerate().for_each(|(t, out)| {
            let mut y = Vec::with_capacity(di);
            for h in 0..nh {
                y.extend_from_slice(&ys[(h * n + t) * hd..(h * n + t + 1) * hd]);
            }
            let mut gated = vec![0.0f32; di];
            ops::swiglu(&proj[t * width..t * width + di], &y, &mut gated);
            for ((y, w), out) in gated.chunks(gs).zip(norm.chunks(gs)).zip(out.chunks_mut(gs)) {
                ops::rms_norm(y, w, out, c.ssm_eps);
            }
        });
        self.mm(ssm_out, &normed, n)
    }

    /// Attention op `li` without positions for `n` tokens from `pos0` on.
    fn attention(&mut self, li: usize, cur: &[f32], pos0: usize, n: usize) -> Vec<f32> {
        let CpuOp::Attn { wq, wk, wv, wo, n_kv, idx } = &self.layers[li].op else {
            unreachable!()
        };
        let (hd, nh) = (self.cfg.head_dim, self.cfg.n_head);
        let kvd = n_kv * hd;
        let q = self.mm(wq, cur, n);
        let (k, v) = (self.mm(wk, cur, n), self.mm(wv, cur, n));
        let cache = &mut self.kv[*idx];
        cache.k[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&k);
        cache.v[pos0 * kvd..(pos0 + n) * kvd].copy_from_slice(&v);
        let cache = &self.kv[*idx];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / (*n_kv).max(1);
        let mut att = vec![0.0f32; n * nh * hd];
        att.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
            let (t, kh) = (i / nh, i % nh / group);
            let q = &q[i * hd..(i + 1) * hd];
            let at = |p: usize| p * kvd + kh * hd..p * kvd + (kh + 1) * hd;
            let mut sc: Vec<f32> = (0..=pos0 + t).map(|p| ops::dot_f32(q, &cache.k[at(p)]) * scale).collect();
            let max = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
            sc.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f32 = sc.iter().sum();
            for (p, s) in sc.iter().enumerate() {
                ops::axpy_f32(out, &cache.v[at(p)], s / sum);
            }
        });
        self.mm(wo, &att, n)
    }

    /// Op `li` with routed experts (and the shared one) for the `n` rows of `cur`.
    fn moe(&self, li: usize, cur: &[f32], n: usize) -> Vec<f32> {
        let CpuOp::Moe {
            gate_inp,
            exp_probs_b,
            latent_down,
            latent_up,
            gate_exps,
            up_exps,
            down_exps,
            gate_shexp,
            up_shexp,
            down_shexp,
        } = &self.layers[li].op
        else {
            unreachable!()
        };
        let c = &self.cfg;
        let n_exp = gate_inp.n_rows();
        let (mut ids, mut ws) = (Vec::with_capacity(n * c.n_used), Vec::with_capacity(n * c.n_used));
        for logits in self.mm(gate_inp, cur, n).chunks(n_exp) {
            if gate_exps.is_some() {
                let (i, w) = softmax_top(logits, c.n_used, c.exp_scale);
                ids.extend(i);
                ws.extend(w);
                continue;
            }
            let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut order: Vec<(usize, f32)> = (0..n_exp)
                .map(|e| (e, probs[e] + exp_probs_b.as_ref().map_or(0.0, |b| b[e])))
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            order.truncate(c.n_used);
            let sum: f32 = order.iter().map(|&(e, _)| probs[e]).sum();
            let mult = if c.exp_norm { c.exp_scale / (sum + 1e-20) } else { c.exp_scale };
            ids.extend(order.iter().map(|&(e, _)| e as u32));
            ws.extend(order.iter().map(|&(e, _)| probs[e] * mult));
        }
        // Latent MoE (Bolt): the routed experts work in `moe_latent_size` dims between two projections.
        let latent = latent_down.as_ref().map(|ld| self.mm(ld, cur, n));
        let xin = latent.as_deref().unwrap_or(cur);
        let mut out = routed_experts(&self.g, gate_exps.as_ref(), [up_exps, down_exps], &ids, &ws, xin, c.n_used);
        if let Some(lu) = latent_up {
            out = self.mm(lu, &out, n);
        }
        if let (Some(up), Some(down)) = (up_shexp, down_shexp) {
            ops::add(&mut out, &self.ffn(gate_shexp.as_ref(), up, down, cur, n));
        }
        out
    }

    /// Runs `tokens` from `pos0` on through all ops and keeps the last one's hidden state.
    fn run(&mut self, tokens: &[u32], pos0: usize) -> Result<(), EngineError> {
        let (ne, n) = (self.cfg.n_embd, tokens.len());
        if pos0 + n > self.max_ctx {
            return Err(EngineError::Context(format!("pos {} >= max_ctx {}", pos0 + n - 1, self.max_ctx)));
        }
        let mut x = vec![0.0f32; n * ne];
        let data = self.g.tensor_data(&self.tok_embd);
        let rb = self.tok_embd.ty.row_bytes(ne).unwrap_or(0);
        for (x, &tok) in x.chunks_mut(ne).zip(tokens) {
            let r = tok as usize;
            dequantize_row(self.tok_embd.ty, &data[r * rb..(r + 1) * rb], x, ne);
            x.iter_mut().for_each(|v| *v *= self.cfg.embd_scale);
        }
        let mut cur = vec![0.0f32; n * ne];
        for li in 0..self.cfg.n_layer {
            for (x, cur) in x.chunks(ne).zip(cur.chunks_mut(ne)) {
                ops::rms_norm(x, &self.layers[li].norm, cur, self.cfg.eps);
            }
            let upd = match &self.layers[li].op {
                CpuOp::Mamba { .. } => self.mamba(li, &cur, n),
                CpuOp::Attn { .. } => self.attention(li, &cur, pos0, n),
                CpuOp::Dense { gate, up, down } => self.ffn(gate.as_ref(), up, down, &cur, n),
                CpuOp::Moe { .. } => self.moe(li, &cur, n),
            };
            ops::add(&mut x, &upd);
        }
        ops::rms_norm(&x[(n - 1) * ne..], &self.output_norm, &mut self.last_hidden, self.cfg.eps);
        Ok(())
    }
}

impl Executor for NemotronHCpuExec {
    fn name(&self) -> String {
        format!("cpu ({})", self.cfg.arch)
    }

    fn reset_recurrent(&mut self) -> Result<(), EngineError> {
        for st in &mut self.mamba {
            st.conv.fill(0.0);
            st.ssm.fill(0.0);
        }
        Ok(())
    }

    fn forward(&mut self, token: u32, pos: usize, page_table: &[u32], out: Out) -> Result<(), EngineError> {
        self.forward_batch(&[token], pos, page_table, out)
    }

    fn forward_batch(&mut self, tokens: &[u32], pos0: usize, _page_table: &[u32], out: Out) -> Result<(), EngineError> {
        let chunk = match std::env::var_os("OCAK_CPU_NO_BATCH") {
            Some(_) => 1,
            None if self.cfg.n_expert > 0 => 128,
            None => 64,
        };
        for (i, tokens) in tokens.chunks(chunk).enumerate() {
            self.run(tokens, pos0 + i * chunk)?;
        }
        if out.logits {
            let (g, o) = (&self.g, &self.output);
            gemm(
                o.ty,
                g.tensor_data(o),
                &self.last_hidden,
                &mut self.last_logits,
                o.n_cols(),
                o.n_rows(),
                1,
            );
        }
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    fn hidden(&self) -> &[f32] {
        &self.last_hidden
    }
}
