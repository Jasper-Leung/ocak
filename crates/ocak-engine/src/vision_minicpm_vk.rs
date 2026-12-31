//! Vulkan version of the MiniCPM vision encoder (`vision_minicpm.rs`). The patch embedding and the window merger's mean
//! run on the CPU, the blocks and both mergers on the GPU. Tiles of one picture run together, a few at a time.

use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma::Lin;
use crate::vision_gemma_vk::{be, up_lin_in, up_vec, GemmaVkEncoder, VLin};
use crate::vision_minicpm::{MiniCpmVisionEncoder, Tile, Tiles, CELL};
use crate::vision_muse_vk::{scratch_alloc, stage_fits, weights_in_host};
use ocak_vk::{Buffer, Recorder, VkContext};
use std::path::Path;
use std::sync::Arc;

/// `bias_act_mode`.
const ACT_GELU_TANH: u32 = 1;
const ACT_GELU_ERF: u32 = 2;
/// Most patches in one run (four 448x448 tiles).
const MAX_RUN: usize = 4096;

type Norm = (Buffer, Buffer);

struct VBlock {
    ln1: Norm,
    qkvo: [VLin; 4],
    ln2: Norm,
    up: VLin,
    down: VLin,
}

impl VBlock {
    fn lins(&self) -> [&VLin; 6] {
        let [q, k, v, o] = &self.qkvo;
        [q, k, v, o, &self.up, &self.down]
    }

    fn twin(&self, ctx: &Arc<VkContext>) -> Result<Self, EngineError> {
        let norm = |n: &Norm| -> Result<Norm, EngineError> {
            let mk = |b: &Buffer| ctx.create_device_buffer(b.size()).map_err(be);
            Ok((mk(&n.0)?, mk(&n.1)?))
        };
        let [q, k, v, o] = &self.qkvo;
        Ok(Self {
            ln1: norm(&self.ln1)?,
            qkvo: [q.twin(ctx)?, k.twin(ctx)?, v.twin(ctx)?, o.twin(ctx)?],
            ln2: norm(&self.ln2)?,
            up: self.up.twin(ctx)?,
            down: self.down.twin(ctx)?,
        })
    }

    fn copy_from(&self, rec: &mut Recorder<'_>, other: &Self) {
        let mut pairs = Vec::new();
        for (to, from) in self.lins().into_iter().zip(other.lins()) {
            to.copy_from(from, &mut pairs);
        }
        for (to, from) in [(&self.ln1, &other.ln1), (&self.ln2, &other.ln2)] {
            pairs.push((&from.0, 0, &to.0, 0, from.0.size()));
            pairs.push((&from.1, 0, &to.1, 0, from.1.size()));
        }
        rec.copy_buf_regions(&pairs);
    }
}

pub struct MiniCpmVkEncoder {
    cpu: MiniCpmVisionEncoder,
    ctx: Arc<VkContext>,
    /// The weights live in host memory the GPU reads over the bus (VRAM was taken by the decoder).
    host: bool,
    blocks: Vec<VBlock>,
    /// With `host`: room in VRAM for one block, which is copied there before it runs. The matmul kernels read the
    /// weights once per few rows, over the bus that is most of the time.
    stage: Option<VBlock>,
    /// The window merger; `ln2` is the norm over four rows.
    merger: VBlock,
    post_ln: Norm,
    mm_ln: Norm,
    mm_up: VLin,
    mm_down: VLin,
    zeros: Buffer,
}

struct Scratch {
    hid: Buffer,
    xn: Buffer,
    qkv: Buffer,
    attn: Buffer,
    o: Buffer,
    act: Buffer,
    /// Only for `GemmaVkEncoder::lin`, which wants one for clamped layers.
    tmp: Buffer,
}

impl MiniCpmVkEncoder {
    pub fn load(mmproj_path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = MiniCpmVisionEncoder::load(mmproj_path)?;
        let hd = cpu.n_embd / cpu.n_head;
        if !matches!(hd, 64 | 72 | 80 | 96) {
            return Err(EngineError::Unsupported(format!("no GPU attention for head_dim {hd}")));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = Arc::clone(&cpu.g);
        let m = &cpu.merger;
        let host = weights_in_host(
            &ctx,
            cpu.blocks.iter().flat_map(|b| [&b.q, &b.k, &b.v, &b.o, &b.up, &b.down]).chain([
                &m.q,
                &m.k,
                &m.v,
                &m.o,
                &m.up,
                &m.down,
                &cpu.mm_up,
                &cpu.mm_down,
            ]),
        );
        let lin = |l: &Lin, pr: bool, pc: bool| up_lin_in(&ctx, &g, &[l], pr, pc, host);
        let ln = |(w, b): &(Vec<f32>, Vec<f32>)| -> Result<Norm, EngineError> { Ok((up_vec(&ctx, w)?, up_vec(&ctx, b)?)) };
        let block = |ln1, qkvo: [&Lin; 4], ln2, up, down| -> Result<VBlock, EngineError> {
            let [q, k, v, o] = qkvo;
            let b = VBlock {
                ln1: ln(ln1)?,
                qkvo: [
                    lin(q, false, false)?,
                    lin(k, false, false)?,
                    lin(v, false, false)?,
                    lin(o, false, false)?,
                ],
                ln2: ln(ln2)?,
                up: lin(up, true, false)?,
                down: lin(down, false, true)?,
            };
            if b.up.m != b.down.k {
                return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
            }
            Ok(b)
        };
        let blocks = cpu
            .blocks
            .iter()
            .map(|b| block(&b.ln1, [&b.q, &b.k, &b.v, &b.o], &b.ln2, &b.up, &b.down))
            .collect::<Result<Vec<_>, _>>()?;
        let same = |b: &VBlock| b.lins().iter().zip(blocks[0].lins()).all(|(a, b)| a.fits(b));
        let stage = match blocks
            .first()
            .filter(|b| host && blocks.iter().all(same) && stage_fits(&ctx, &b.lins()))
        {
            Some(b) => Some(b.twin(&ctx)?),
            None => None,
        };
        let merger = block(&m.ln1, [&m.q, &m.k, &m.v, &m.o], &m.ds_ln, &m.up, &m.down)?;
        let mm_up = lin(&cpu.mm_up, true, false)?;
        let mm_down = lin(&cpu.mm_down, false, true)?;
        if mm_up.m != mm_down.k {
            return Err(EngineError::Unsupported(
                "vision adapter widths do not line up after padding".into(),
            ));
        }
        let widest = blocks.iter().chain([&merger]).map(|b| b.up.m).max().unwrap_or(1).max(mm_up.m);
        Ok(Self {
            post_ln: ln(&cpu.post_ln)?,
            mm_ln: ln(&cpu.mm_ln)?,
            zeros: up_vec(&ctx, &vec![0f32; widest as usize])?,
            host,
            stage,
            blocks,
            merger,
            mm_up,
            mm_down,
            ctx,
            cpu,
        })
    }

    pub fn cpu(&self) -> &MiniCpmVisionEncoder {
        &self.cpu
    }

    pub(crate) fn cpu_mut(&mut self) -> &mut MiniCpmVisionEncoder {
        &mut self.cpu
    }

    /// Same contract as `MiniCpmVisionEncoder::encode`.
    pub fn encode(&self, t: &Tiles) -> Result<VisionEmbeds, EngineError> {
        let rows = self.encode_tiles(&t.tiles.iter().collect::<Vec<_>>())?;
        self.cpu.assemble(t, rows)
    }

    /// `MiniCpmVisionEncoder::encode_tile` of every tile.
    pub(crate) fn encode_tiles(&self, tiles: &[&Tile]) -> Result<Vec<Vec<f32>>, EngineError> {
        let grids = tiles
            .iter()
            .map(|(chw, h, w)| self.cpu.grid(chw, *h, *w))
            .collect::<Result<Vec<_>, _>>()?;
        let e = self.cpu.n_out();
        let mut out = Vec::with_capacity(grids.len());
        let mut from = 0;
        while from < grids.len() {
            let (mut to, mut n) = (from, 0);
            while to < grids.len() && (to == from || n + grids[to].0 * grids[to].1 <= MAX_RUN) {
                n += grids[to].0 * grids[to].1;
                to += 1;
            }
            let mut hid = Vec::with_capacity(n * self.cpu.n_embd);
            let mut sizes = Vec::new();
            for i in from..to {
                let (chw, h, w) = tiles[i];
                let (gh, gw) = grids[i];
                hid.extend(self.cpu.embed(chw, *h, *w, gh, gw));
                sizes.push(gh * gw);
            }
            let flat = self.run(&hid, &sizes)?;
            let mut at = 0;
            for s in sizes {
                let len = s / (CELL * CELL) * e;
                out.push(flat[at..at + len].to_vec());
                at += len;
            }
            from = to;
        }
        Ok(out)
    }

    fn begin(&self) -> Result<Recorder<'_>, EngineError> {
        let mut rec = self.ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        // No int8 activations, as in the Muse encoder: outlier channels leave the rest of their block a few levels.
        rec.set_mmq(false);
        Ok(rec)
    }

    /// `hid += o(attention(ln1(hid)))` over `n` rows, each `(first, count)` of `groups` attending to itself.
    fn attend(&self, rec: &mut Recorder<'_>, b: &VBlock, s: &Scratch, n: u32, groups: impl Iterator<Item = (u32, u32)>) {
        let (d, nh) = (self.cpu.n_embd as u32, self.cpu.n_head as u32);
        let hd = d / nh;
        let nd = n * d;
        rec.layernorm_rows(&s.hid, 0, &b.ln1.0, &b.ln1.1, &s.xn, 0, d, n, self.cpu.eps);
        rec.barrier();
        let [q, k, v, o] = &b.qkvo;
        for (i, l) in [q, k, v].into_iter().enumerate() {
            GemmaVkEncoder::lin(rec, l, &s.xn, 0, &s.tmp, &s.qkv, i as u64 * nd as u64, n);
        }
        for (base, len) in groups {
            rec.attention_bidir_rows(&s.qkv, &s.attn, len, nh, hd, d, 1.0 / (hd as f32).sqrt(), d, nd, 2 * nd, base);
        }
        rec.barrier();
        GemmaVkEncoder::lin(rec, o, &s.attn, 0, &s.tmp, &s.o, 0, n);
        rec.add(&s.hid, 0, &s.o, 0, nd);
        rec.barrier();
    }

    /// `out = down(gelu(up(xn)))` on `n` rows of `xn`.
    fn mlp(&self, rec: &mut Recorder<'_>, (up, down): (&VLin, &VLin), s: &Scratch, act: u32, out: &Buffer, n: u32) {
        rec.qmm(up.ty, &up.w, 0, &s.xn, 0, &s.act, 0, up.k, up.m, n);
        rec.barrier();
        rec.bias_act_mode(&s.act, 0, up.b.as_ref().unwrap_or(&self.zeros), n * up.m, up.m, act);
        rec.barrier();
        GemmaVkEncoder::lin(rec, down, &s.act, 0, &s.tmp, out, 0, n);
    }

    /// `[n][n_embd]` embedded patches of tiles with `sizes` patches each -> `[n / 16][n_out]` (padded columns removed).
    fn run(&self, hid0: &[f32], sizes: &[usize]) -> Result<Vec<f32>, EngineError> {
        let cpu = &self.cpu;
        let (d, eps) = (cpu.n_embd, cpu.eps);
        let n = hid0.len() / d;
        let ctx = &self.ctx;
        // Rows of the widest MLP: the block one on all patches, the mergers' on a quarter and a sixteenth.
        let act = [
            self.blocks.iter().map(|b| b.up.m as usize).max().unwrap_or(0) * n,
            self.merger.up.m as usize * n / 4,
            self.mm_up.m as usize * n / 16,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        // Every buffer is padded past its last row (the tiled matmul kernels read whole tiles).
        const PAD: usize = 256 * 4096;
        let sizes_of = [n * d, n * d, 3 * n * d, n * d, n * d, act, 1];
        let total: u64 = sizes_of.iter().map(|s| (s + PAD) as u64 * 4).sum();
        let alloc = scratch_alloc(ctx, self.host, total, PAD);
        let mk = |i: usize| alloc(sizes_of[i]);
        let s = Scratch {
            hid: mk(0)?,
            xn: mk(1)?,
            qkv: mk(2)?,
            attn: mk(3)?,
            o: mk(4)?,
            act: mk(5)?,
            tmp: mk(6)?,
        };
        ctx.upload(&s.hid, 0, bytemuck::cast_slice(hid0)).map_err(be)?;

        let (first, second) = self.blocks.split_at(cpu.merge_after + 1);
        self.blocks_on(first, &s, sizes, 1)?;
        let nq = n / 4;
        let mut rec = self.begin()?;
        self.attend(&mut rec, &self.merger, &s, n as u32, (0..nq as u32).map(|i| (4 * i, 4)));
        // Four rows in a run are one wide row.
        let ln = &self.merger.ln2;
        rec.layernorm_rows(&s.hid, 0, &ln.0, &ln.1, &s.xn, 0, 4 * d as u32, nq as u32, eps);
        rec.barrier();
        self.mlp(&mut rec, (&self.merger.up, &self.merger.down), &s, ACT_GELU_TANH, &s.o, nq as u32);
        let (mut all, mut small) = (vec![0f32; n * d], vec![0f32; nq * d]);
        rec.finish_and_read(&mut [
            (&s.hid, 0, bytemuck::cast_slice_mut(&mut all)),
            (&s.o, 0, bytemuck::cast_slice_mut(&mut small)),
        ])
        .map_err(be)?;
        small.iter_mut().zip(cpu.mean4(&all)).for_each(|(a, b)| *a += b);
        ctx.upload(&s.hid, 0, bytemuck::cast_slice(&small)).map_err(be)?;

        self.blocks_on(second, &s, sizes, 4)?;
        let ne = (n / 16) as u32;
        let mut rec = self.begin()?;
        rec.layernorm_rows(&s.hid, 0, &self.post_ln.0, &self.post_ln.1, &s.o, 0, d as u32, nq as u32, eps);
        rec.barrier();
        rec.layernorm_rows(&s.o, 0, &self.mm_ln.0, &self.mm_ln.1, &s.xn, 0, 4 * d as u32, ne, eps);
        rec.barrier();
        self.mlp(&mut rec, (&self.mm_up, &self.mm_down), &s, ACT_GELU_ERF, &s.o, ne);
        let mut out = vec![0f32; ne as usize * self.mm_down.m as usize];
        rec.finish_and_read(&mut [(&s.o, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(out)
    }

    /// Runs `blocks` on tiles of `sizes / div` rows, one submit per block (see `vision_muse_vk`).
    fn blocks_on(&self, blocks: &[VBlock], s: &Scratch, sizes: &[usize], div: usize) -> Result<(), EngineError> {
        let d = self.cpu.n_embd as u32;
        let mut tiles = Vec::with_capacity(sizes.len());
        let mut n = 0u32;
        for t in sizes {
            let len = (t / div) as u32;
            tiles.push((n, len));
            n += len;
        }
        for b in blocks {
            let mut rec = self.begin()?;
            let b = match &self.stage {
                Some(s) => {
                    s.copy_from(&mut rec, b);
                    s
                }
                None => b,
            };
            self.attend(&mut rec, b, s, n, tiles.iter().copied());
            rec.layernorm_rows(&s.hid, 0, &b.ln2.0, &b.ln2.1, &s.xn, 0, d, n, self.cpu.eps);
            rec.barrier();
            self.mlp(&mut rec, (&b.up, &b.down), s, ACT_GELU_TANH, &s.o, n);
            rec.add(&s.hid, 0, &s.o, 0, n * d);
            rec.barrier();
            rec.finish_and_wait().map_err(be)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `OCAK_MINICPM_MMPROJ` = the projector.
    #[test]
    #[ignore = "needs a MiniCPM-o 5.5 mmproj (OCAK_MINICPM_MMPROJ) and a GPU"]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(path) = std::env::var("OCAK_MINICPM_MMPROJ") else {
            return;
        };
        let gpu = MiniCpmVkEncoder::load(&path).unwrap();
        let (w, h) = (1000, 700);
        let rgb: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                [
                    (i % w * 7 + i / w * 3) as u8,
                    (i / w) as u8,
                    ((i % w / 40 + i / w / 40) % 2 * 200) as u8,
                ]
            })
            .collect();
        let t = gpu.cpu.tiles(&rgb, w, h, 1000).unwrap();
        assert!(t.tiles.len() > 2);
        let t0 = std::time::Instant::now();
        let a: Vec<Vec<f32>> = t.tiles.iter().map(|(c, h, w)| gpu.cpu.encode_tile(c, *h, *w).unwrap()).collect();
        let t1 = std::time::Instant::now();
        let b = gpu.encode_tiles(&t.tiles.iter().collect::<Vec<_>>()).unwrap();
        eprintln!("{} tiles, CPU {:.2?}, GPU {:.2?}", a.len(), t1 - t0, t1.elapsed());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.len(), y.len());
            let sum = |f: &dyn Fn(f64, f64) -> f64| x.iter().zip(y).map(|(p, q)| f(*p as f64, *q as f64)).sum::<f64>();
            let cos = sum(&|p, q| p * q) / (sum(&|p, _| p * p) * sum(&|_, q| q * q)).sqrt();
            eprintln!("tile {i}: cosine {cos:.7}");
            assert!(cos > 0.9995, "tile {i}: cosine {cos}");
        }
    }
}
