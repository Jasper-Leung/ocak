//! Vulkan version of the Qwen2.5-VL vision encoder (`vision_qwen25.rs`): the patch embedding runs on the CPU, the blocks
//! and the merger on the GPU. A window is a range of rows, so a windowed block runs one attention dispatch per window.

use crate::exec::EngineError;
use crate::vision::VisionEmbeds;
use crate::vision_gemma_vk::{be, up_lin, up_vec, GemmaVkEncoder, VLin, MAX_1D};
use crate::vision_qwen25::{Qwen25VisionEncoder, ROPE_BASE};
use ocak_vk::{Buffer, VkContext};
use std::path::Path;
use std::sync::Arc;

/// Longest patch sequence the GPU encoder accepts.
const MAX_PATCHES: usize = 16384;
/// GELU (erf form) in `bias_act_mode`.
const ACT_GELU_ERF: u32 = 2;

struct VBlock {
    ln1: Buffer,
    /// Fused `[q | k | v]` rows.
    qkv: VLin,
    o: VLin,
    ln2: Buffer,
    gate: VLin,
    up: VLin,
    down: VLin,
}

pub struct Qwen25VkEncoder {
    cpu: Qwen25VisionEncoder,
    ctx: Arc<VkContext>,
    blocks: Vec<VBlock>,
    post_ln: Buffer,
    mm: [VLin; 2],
    zeros: Buffer,
}

impl Qwen25VkEncoder {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let cpu = Qwen25VisionEncoder::load(path)?;
        let hd = cpu.n_embd / cpu.n_head;
        if !matches!(hd, 64 | 72 | 80 | 96) {
            return Err(EngineError::Unsupported(format!(
                "GPU encoder supports head_dim 64, 72, 80 and 96, got {hd}"
            )));
        }
        let ctx = VkContext::new_light().map_err(be)?;
        let g = &cpu.g;
        let blocks = cpu
            .blocks
            .iter()
            .map(|b| {
                let [q, k, v] = &b.qkv;
                Ok(VBlock {
                    ln1: up_vec(&ctx, &b.ln1)?,
                    qkv: up_lin(&ctx, g, &[q, k, v], false, false)?,
                    o: up_lin(&ctx, g, &[&b.o], false, false)?,
                    ln2: up_vec(&ctx, &b.ln2)?,
                    gate: up_lin(&ctx, g, &[&b.gate], true, false)?,
                    up: up_lin(&ctx, g, &[&b.up], true, false)?,
                    down: up_lin(&ctx, g, &[&b.down], false, true)?,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        if blocks.iter().any(|b| b.up.m != b.down.k || b.gate.m != b.up.m) {
            return Err(EngineError::Unsupported("vision FFN widths do not line up after padding".into()));
        }
        let mm = [
            up_lin(&ctx, g, &[&cpu.mm[0]], true, false)?,
            up_lin(&ctx, g, &[&cpu.mm[1]], false, true)?,
        ];
        if mm[0].m != mm[1].k {
            return Err(EngineError::Unsupported("vision merger widths do not line up after padding".into()));
        }
        Ok(Self {
            post_ln: up_vec(&ctx, &cpu.post_ln)?,
            zeros: up_vec(&ctx, &vec![0f32; mm[0].m as usize])?,
            blocks,
            mm,
            cpu,
            ctx,
        })
    }

    pub fn cpu(&self) -> &Qwen25VisionEncoder {
        &self.cpu
    }

    /// Same contract as `Qwen25VisionEncoder::encode`.
    pub fn encode(&self, chw: &[f32], h: usize, w: usize) -> Result<VisionEmbeds, EngineError> {
        let (cpu, ctx) = (&self.cpu, &self.ctx);
        let (rows, hid0) = cpu.embed(chw, h, w)?;
        let (n, d, nh, eps) = (rows.at.len(), cpu.n_embd, cpu.n_head, cpu.eps);
        if n > MAX_PATCHES {
            return Err(EngineError::Unsupported(format!(
                "{n} patches exceed the GPU encoder limit {MAX_PATCHES}"
            )));
        }
        let ffn = self.blocks.iter().map(|b| b.up.m as usize).max().unwrap_or(1);
        // The tiled matmul kernels read whole tiles, so every buffer is padded past its last row.
        const PAD_ELEMS: usize = 256 * 4096;
        let mk = |elems: usize| ctx.create_device_buffer(((elems + PAD_ELEMS) * 4) as u64).map_err(be);
        let [hid, xn, attn, o] = [mk(n * d)?, mk(n * d)?, mk(n * d)?, mk(n * d)?];
        let qkv = mk(3 * n * d)?;
        let [gate, up] = [mk(n * ffn)?, mk(n * ffn)?];
        let merged = mk(n / 4 * self.mm[0].m as usize)?;
        let main = mk(n / 4 * cpu.n_out())?;
        let pos = mk(2 * n)?;
        ctx.upload(&hid, 0, bytemuck::cast_slice(&hid0)).map_err(be)?;
        let at: Vec<u32> = rows.at.iter().flat_map(|&(y, x)| [y as u32, x as u32]).collect();
        ctx.upload(&pos, 0, bytemuck::cast_slice(&at)).map_err(be)?;

        let hd = (d / nh) as u32;
        let (nn, dd, nh) = (n as u32, d as u32, nh as u32);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = ctx.try_begin().map_err(be)?;
        rec.set_defer_barriers(true);
        // None of the weights has a clamp: `lin` does not touch its scratch buffer.
        let tmp = &pos;
        for (il, b) in self.blocks.iter().enumerate() {
            rec.rms_norm_batch(&hid, 0, &b.ln1, 0, &xn, 0, dd, eps, nn);
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.qkv, &xn, 0, tmp, &qkv, 0, nn);
            rec.rope_vision(&qkv, &pos, nn, nh, hd, dd, ROPE_BASE);
            rec.barrier();
            let whole = [(0, n)];
            for &(at, len) in if cpu.is_global(il) { &whole[..] } else { &rows.windows } {
                rec.attention_bidir_rows(&qkv, &attn, len as u32, nh, hd, dd, scale, 3 * dd, dd, 2 * dd, at as u32);
            }
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.o, &attn, 0, tmp, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            rec.rms_norm_batch(&hid, 0, &b.ln2, 0, &xn, 0, dd, eps, nn);
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.gate, &xn, 0, tmp, &gate, 0, nn);
            GemmaVkEncoder::lin(&mut rec, &b.up, &xn, 0, tmp, &up, 0, nn);
            let total = n * b.up.m as usize;
            for i in (0..total).step_by(MAX_1D) {
                let at = i as u64;
                rec.swiglu(&gate, at, &up, at, &gate, at, (total - i).min(MAX_1D) as u32);
            }
            rec.barrier();
            GemmaVkEncoder::lin(&mut rec, &b.down, &gate, 0, tmp, &o, 0, nn);
            rec.add(&hid, 0, &o, 0, nn * dd);
            rec.barrier();
            // One submit per block, see `vision_muse_vk`: also a picture of 2048 patches outlasts the driver's job timeout
            // when a big model has pushed the encoder out of VRAM.
            if il + 1 < self.blocks.len() {
                rec.finish_and_wait().map_err(be)?;
                rec = ctx.try_begin().map_err(be)?;
                rec.set_defer_barriers(true);
            }
        }
        rec.rms_norm_batch(&hid, 0, &self.post_ln, 0, &xn, 0, dd, eps, nn);
        rec.barrier();
        let [m0, m2] = &self.mm;
        rec.qmm(m0.ty, &m0.w, 0, &xn, 0, &merged, 0, m0.k, m0.m, nn / 4);
        rec.barrier();
        rec.bias_act_mode(&merged, 0, m0.b.as_ref().unwrap_or(&self.zeros), nn / 4 * m0.m, m0.m, ACT_GELU_ERF);
        rec.barrier();
        GemmaVkEncoder::lin(&mut rec, m2, &merged, 0, tmp, &main, 0, nn / 4);
        let mut out = vec![0f32; n / 4 * cpu.n_out()];
        rec.finish_and_read(&mut [(&main, 0, bytemuck::cast_slice_mut(&mut out))])
            .map_err(be)?;
        Ok(rows.embeds(&out, cpu.n_out()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU encoder reproduces the CPU encoder on pictures with several, also partial, windows.
    /// `OCAK_QWEN25_MMPROJ` = the projector.
    #[test]
    #[ignore = "needs a Qwen2.5-VL mmproj (OCAK_QWEN25_MMPROJ) and a GPU"]
    fn gpu_encoder_matches_cpu_encoder() {
        let _g = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = Qwen25VkEncoder::load(std::env::var("OCAK_QWEN25_MMPROJ").unwrap()).unwrap();
        for (h, w) in [(56usize, 56usize), (252, 616), (728, 1008)] {
            let chw: Vec<f32> = (0..3 * h * w)
                .map(|i| {
                    let (c, y, x) = (i / (h * w), i / w % h, i % w);
                    ((x * 7 + y * 3 + c * 50) % 255) as f32 / 127.5 - 1.0
                })
                .collect();
            let a = gpu.cpu().encode(&chw, h, w).unwrap();
            let t0 = std::time::Instant::now();
            let b = gpu.encode(&chw, h, w).unwrap();
            let t = t0.elapsed().as_secs_f64();
            let (mut dot, mut nx, mut ny) = (0f64, 0f64, 0f64);
            for (x, y) in a.main.iter().flatten().zip(b.main.iter().flatten()) {
                let (x, y) = (*x as f64, *y as f64);
                (dot, nx, ny) = (dot + x * y, nx + x * x, ny + y * y);
            }
            let cos = dot / (nx * ny).sqrt();
            eprintln!("{w}x{h}: {} tokens, cosine {cos:.6}, GPU {t:.2} s", b.main.len());
            assert_eq!(a.grid, b.grid);
            assert!(cos > 0.999, "{w}x{h}: cosine {cos}");
        }
    }
}
