//! The packed weights of Neutrino-2, a compressed Inkling-2-Mini: `inkling2_loop` GGUFs whose experts are
//! trellis-coded (`tb_*`), whose attention has 3 to 5-bit codes (`nf_*`), and whose output table mixes both. The kernels
//! and the layout are in `ocak_cpu::packed`.

pub(crate) mod draft;
pub(crate) mod gpu;

use crate::exec::EngineError;
use ocak_cpu::packed::{self, QuantVec, LANES, NF_BLOCK, TILE};
use ocak_gguf::{quant::dequantize_row, GgmlType, GgufFile, TensorInfo};
use rayon::prelude::*;
use std::sync::Arc;

fn bad(name: &str) -> EngineError {
    EngineError::Unsupported(format!("missing or invalid packed tensor {name}"))
}

fn floats(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, EngineError> {
    let t = g
        .tensor(name)
        .filter(|t| t.n_elems() as usize == len && matches!(t.ty, GgmlType::F32 | GgmlType::F16))
        .ok_or_else(|| bad(name))?;
    let mut out = vec![0f32; len];
    dequantize_row(t.ty, g.tensor_data(t), &mut out, len);
    Ok(out)
}

fn int_tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, EngineError> {
    g.tensor(name).filter(|t| t.ty == GgmlType::I32).ok_or_else(|| bad(name))
}

fn words<'a>(g: &'a GgufFile, name: &str) -> Result<&'a [u32], EngineError> {
    bytemuck::try_cast_slice(g.tensor_data(int_tensor(g, name)?)).map_err(|_| bad(name))
}

/// A table of `len` words, or `None` in a GGUF that is not packed.
fn table(g: &GgufFile, name: &str, len: usize) -> Result<Vec<u32>, EngineError> {
    Ok(words(g, name)?.get(..len).ok_or_else(|| bad(name))?.to_vec())
}

pub(crate) fn is_packed(g: &GgufFile) -> bool {
    g.tensor("trellis_codebook").is_some()
}

/// The rotation of a matrix's input.
pub(crate) struct Rotation {
    pub sign: Vec<f32>,
    pub q: Vec<f32>,
    pub nq: usize,
}

impl Rotation {
    /// `{base}_rot_sign` and `{base}_rot_q`.
    fn load(g: &GgufFile, base: &str, cols: usize) -> Result<Arc<Self>, EngineError> {
        let name = format!("{base}_rot_q");
        let nq = g.tensor(&name).ok_or_else(|| bad(&name))?.n_cols();
        if nq == 0 || nq > 16 || !cols.is_multiple_of(nq) || !(cols / nq).is_power_of_two() {
            return Err(bad(&name));
        }
        Ok(Arc::new(Self {
            sign: floats(g, &format!("{base}_rot_sign"), cols)?,
            q: floats(g, &name, nq * nq)?,
            nq,
        }))
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; x.len()];
        packed::rotate(x, &self.sign, &self.q, self.nq, &mut y);
        y
    }
}

/// A matrix of 3 to 5-bit codes.
pub(crate) struct NfMat {
    pub name: String,
    pub k: usize,
    pub m: usize,
    pub bits: usize,
    pub group: usize,
    pub rot: Arc<Rotation>,
    /// `a` [m, rank] and `b` [rank, k] of a low-rank matrix that is added to this one.
    pub corr: Option<(Vec<f32>, Vec<f32>)>,
}

impl NfMat {
    /// The `k` columns wide matrix with the codes `name`.
    fn load(g: &GgufFile, name: String, k: usize, rot: Arc<Rotation>) -> Result<Self, EngineError> {
        let t = int_tensor(g, &name)?;
        let (nw, groups, blocks) = (t.ne[0] as usize, t.ne[1] as usize, t.ne[2] as usize);
        let size = [(3, 128), (4, 128), (5, 64)]
            .into_iter()
            .find(|&(bits, group)| packed::nf_words(bits, group) == nw && groups * group == k);
        let Some((bits, group)) = size.filter(|_| k.is_multiple_of(NF_BLOCK) && rot.sign.len() == k && blocks > 0) else {
            return Err(bad(&name));
        };
        words(g, &name)?;
        Ok(Self {
            name,
            k,
            m: blocks * LANES,
            bits,
            group,
            rot,
            corr: None,
        })
    }

    fn mul_rotated(&self, g: &GgufFile, table: &[u32], x: &QuantVec) -> Result<Vec<f32>, EngineError> {
        let w = words(g, &self.name)?;
        let mut y = vec![0f32; self.m];
        y.par_chunks_mut(LANES)
            .enumerate()
            .for_each(|(b, out)| packed::nf_rows(table, w, self.bits, self.group, x, b * LANES, out));
        Ok(y)
    }
}

/// The attention matrices of a layer with `rows` rows, in the order q, k, v, output, gate, relative position.
pub(crate) fn attention(g: &GgufFile, layer: usize, n_embd: usize, rows: [usize; 6]) -> Result<[NfMat; 6], EngineError> {
    let n_out = rows[0]; // all heads
    let p = |s: &str| format!("blk.{layer}.attn_{s}");
    let rot_in = Rotation::load(g, &p("q.nf"), n_embd)?;
    let rot_out = Rotation::load(g, &p("output.nf"), n_out)?;
    let load = |s: &str, m: usize| -> Result<NfMat, EngineError> {
        let (k, rot) = if s == "output" { (n_out, &rot_out) } else { (n_embd, &rot_in) };
        let mut mat = NfMat::load(g, p(&format!("{s}.nf_data")), k, Arc::clone(rot))?;
        if mat.m != m {
            return Err(bad(&mat.name));
        }
        let name = p(&format!("{s}.corr_b"));
        if let Some(rank) = g.tensor(&name).map(|t| t.n_rows()) {
            // The GPU applies them to these two.
            if rank == 0 || rank > 256 || !matches!(s, "q" | "output") {
                return Err(bad(&name));
            }
            mat.corr = Some((floats(g, &p(&format!("{s}.corr_a")), rank * mat.m)?, floats(g, &name, rank * k)?));
        }
        Ok(mat)
    };
    let [q, k, v, output, gate, rel] = rows;
    Ok([
        load("q", q)?,
        load("k", k)?,
        load("v", v)?,
        load("output", output)?,
        load("gate", gate)?,
        load("rel", rel)?,
    ])
}

/// Trellis-coded matrices of the same shape: a layer's experts, or the tail of the output table.
pub(crate) struct Trellis {
    pub name: String,
    pub k: usize,
    pub m: usize,
    /// First word and rate of each matrix.
    pub index: Vec<[u32; 2]>,
    /// [matrix][row]
    pub scale: Vec<f32>,
    pub rot: Arc<Rotation>,
}

impl Trellis {
    /// The tensors `{base}_data`, `{base}_index` and `{base}_scale`.
    fn load(g: &GgufFile, base: &str, k: usize, m: usize, n: usize, rot: Arc<Rotation>) -> Result<Self, EngineError> {
        let name = format!("{base}_data");
        let index = table(g, &format!("{base}_index"), 2 * n)?;
        let index: Vec<[u32; 2]> = index.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        let len = words(g, &name)?.len();
        let fits = |&[first, rate]: &[u32; 2]| {
            (4..=8).contains(&rate) && first as usize + m.div_ceil(LANES) * LANES * (k / TILE) * packed::tile_words(rate as usize) <= len
        };
        if k == 0 || !k.is_multiple_of(TILE) || !index.iter().all(fits) || rot.sign.len() != k {
            return Err(bad(&name));
        }
        Ok(Self {
            scale: floats(g, &format!("{base}_scale"), n * m)?,
            name,
            k,
            m,
            index,
            rot,
        })
    }

    fn mul_rotated(&self, g: &GgufFile, states: &[u32], jobs: &[(usize, &QuantVec)]) -> Result<Vec<f32>, EngineError> {
        let w = words(g, &self.name)?;
        let mut y = vec![0f32; jobs.len() * self.m];
        // Every matrix starts a new chunk, also when its rows do not fill the last one.
        let parts: Vec<_> = y
            .chunks_mut(self.m)
            .zip(jobs)
            .flat_map(|(y, &(id, x))| y.chunks_mut(LANES).enumerate().map(move |(b, out)| (id, x, b * LANES, out)))
            .collect();
        parts.into_par_iter().for_each(|(id, x, row, out)| {
            let [first, rate] = self.index[id];
            let scale = &self.scale[id * self.m..(id + 1) * self.m];
            packed::trellis_rows(states, &w[first as usize..], rate as usize, x, scale, row, out);
        });
        Ok(y)
    }

    /// One vector per entry of `ids`, or one for all of them, in `x`; returns `[ids.len()][m]`.
    pub fn mul(&self, g: &GgufFile, states: &[u32], ids: &[usize], x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let xs: Vec<QuantVec> = x.par_chunks(self.k).map(|x| packed::quantize(&self.rot.apply(x), TILE)).collect();
        let jobs: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, &xs[if xs.len() == 1 { 0 } else { i }]))
            .collect();
        self.mul_rotated(g, states, &jobs)
    }
}

/// A layer's gate-up and down experts.
pub(crate) fn experts(g: &GgufFile, layer: usize, n_embd: usize, n_ff: usize, n: usize) -> Result<[Trellis; 2], EngineError> {
    let load = |s: &str, k: usize, m: usize| {
        let base = format!("blk.{layer}.ffn_{s}_exps.tb");
        let rot = Rotation::load(g, &base, k)?;
        Trellis::load(g, &base, k, m, n, rot)
    };
    Ok([load("gate_up", n_embd, 2 * n_ff)?, load("down", n_ff, n_embd)?])
}

/// The output table: rows of 4-bit codes, of 3-bit codes, trellis-coded ones and plain ones.
pub(crate) struct Output {
    pub q4: NfMat,
    pub q3: NfMat,
    pub tail: Trellis,
    pub rest: Vec<f32>,
    /// The row of each token in the four parts together.
    pub pos: Vec<u32>,
}

/// What the packed matrices of a model share, and its output table.
pub(crate) struct Packed {
    pub nf_table: Vec<u32>,
    pub codebook: Vec<u32>,
    pub tail_codebook: Vec<u32>,
    states: Vec<u32>,
    tail_states: Vec<u32>,
    pub output: Output,
}

impl Packed {
    pub fn load(g: &GgufFile, n_embd: usize, n_vocab: usize) -> Result<Self, EngineError> {
        let codebook = table(g, "trellis_codebook", 1024)?;
        let tail_codebook = table(g, "output.nf_tail_codebook", 1024)?;
        let rot = Rotation::load(g, "output.nf", n_embd)?;
        let q4 = NfMat::load(g, "output.nf_q4".into(), n_embd, Arc::clone(&rot))?;
        let q3 = NfMat::load(g, "output.nf_q3".into(), n_embd, Arc::clone(&rot))?;
        let len = |name: &str| g.tensor(name).map(|t| t.n_elems() as usize).ok_or_else(|| bad(name));
        let (tail, rest) = (len("output.nf_tail_scale")?, len("output.rest")?);
        let name = "output.nf_pos";
        let pos = table(g, name, n_vocab)?;
        let rows = q4.m + q3.m + tail + rest / n_embd;
        if pos.iter().any(|&p| p as usize >= rows) {
            return Err(bad(name));
        }
        let tail = {
            // The tail's tensor names have no `_data`.
            let base = "output.nf_tail";
            let index = table(g, "output.nf_tail_index", 2)?;
            let len = words(g, base)?.len();
            let rate = index[1] as usize;
            let need = tail.div_ceil(LANES) * LANES * (n_embd / TILE) * packed::tile_words(rate.clamp(4, 8));
            if !(4..=8).contains(&rate) || tail == 0 || !n_embd.is_multiple_of(TILE) || index[0] as usize + need > len {
                return Err(bad(base));
            }
            Trellis {
                name: base.into(),
                k: n_embd,
                m: tail,
                index: vec![[index[0], index[1]]],
                scale: floats(g, "output.nf_tail_scale", tail)?,
                rot,
            }
        };
        Ok(Self {
            nf_table: table(g, "nf_table", packed::NF_TABLE)?,
            states: packed::expand_codebook(&codebook),
            tail_states: packed::expand_codebook(&tail_codebook),
            codebook,
            tail_codebook,
            output: Output {
                q4,
                q3,
                tail,
                rest: floats(g, "output.rest", rest)?,
                pos,
            },
        })
    }

    /// `m x` on the CPU.
    pub fn mul(&self, g: &GgufFile, m: &NfMat, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let mut y = m.mul_rotated(g, &self.nf_table, &packed::quantize(&m.rot.apply(x), NF_BLOCK))?;
        if let Some((a, b)) = &m.corr {
            let mid: Vec<f32> = b.chunks_exact(m.k).map(|b| ocak_cpu::ops::dot_f32(b, x)).collect();
            y.iter_mut()
                .zip(a.chunks_exact(mid.len()))
                .for_each(|(y, a)| *y += ocak_cpu::ops::dot_f32(a, &mid));
        }
        Ok(y)
    }

    pub fn mul_experts(&self, g: &GgufFile, m: &Trellis, ids: &[usize], x: &[f32]) -> Result<Vec<f32>, EngineError> {
        m.mul(g, &self.states, ids, x)
    }

    /// The logits of all tokens on the CPU.
    pub fn logits(&self, g: &GgufFile, x: &[f32]) -> Result<Vec<f32>, EngineError> {
        let o = &self.output;
        let y = o.q4.rot.apply(x);
        let q = packed::quantize(&y, NF_BLOCK);
        let mut rows = o.q4.mul_rotated(g, &self.nf_table, &q)?;
        rows.extend(o.q3.mul_rotated(g, &self.nf_table, &q)?);
        rows.extend(o.tail.mul_rotated(g, &self.tail_states, &[(0, &packed::quantize(&y, TILE))])?);
        rows.extend(o.rest.chunks_exact(x.len()).map(|r| ocak_cpu::ops::dot_f32(r, x)));
        Ok(o.pos.iter().map(|&p| rows[p as usize]).collect())
    }
}
