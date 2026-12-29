//! Products of the packed matrices of Neutrino-2: trellis-coded experts and 3 to 5-bit codes, both stored rotated. The
//! layout is described in `ocak-cpu/src/packed.rs`.
use crate::pipelines::{build_pipeline, PipelineBundle};
use crate::*;

/// The kernels of this file, built on first use: other models do not pay for them at startup.
pub(crate) struct PackedPipelines {
    rot: [PipelineBundle; 4],
    trellis_mv: PipelineBundle,
    /// The entries of a few vectors: most matrices have one or two.
    trellis_m4: PipelineBundle,
    trellis_mm: PipelineBundle,
    /// By code size, from 3 bits.
    nf_mv: [PipelineBundle; 3],
    /// The same for a few vectors.
    nf_m4: [PipelineBundle; 3],
    /// 4 and 5 bits.
    nf_mm: [PipelineBundle; 2],
    gather_rows: PipelineBundle,
    moe_tiles: PipelineBundle,
}

impl PackedPipelines {
    pub(crate) fn destroy(&self, dev: &ash::Device) {
        let all = self.rot.iter().chain(&self.nf_mv).chain(&self.nf_m4).chain(&self.nf_mm);
        for p in all.chain([
            &self.trellis_mv,
            &self.trellis_m4,
            &self.trellis_mm,
            &self.gather_rows,
            &self.moe_tiles,
        ]) {
            unsafe {
                dev.destroy_pipeline(p.pipeline, None);
                dev.destroy_pipeline_layout(p.layout, None);
                dev.destroy_descriptor_set_layout(p.ds_layout, None);
            }
        }
    }
}

/// What the vectors of a rotation are for: length and block with one scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedInput {
    /// Trellis-coded matrices with 2304 columns.
    Trellis2304,
    /// Trellis-coded matrices with 1152 columns.
    Trellis1152,
    /// Codes, 2304 columns.
    Codes2304,
    /// Codes, 3072 columns.
    Codes3072,
}

/// Vectors that a workgroup of the batched kernels takes.
const NV: u32 = 16;
const NF_NV: u32 = 32;
/// Most vectors for the kernels that take 4 at a time.
const FEW: u32 = 8;
/// Smallest number of vectors for them.
const MIN_BATCH: u32 = 2;

impl PackedInput {
    pub fn pick(cols: usize, order_q: usize, trellis: bool) -> Option<Self> {
        match (cols, order_q, trellis) {
            (2304, 9, true) => Some(Self::Trellis2304),
            (1152, 9, true) => Some(Self::Trellis1152),
            (2304, 9, false) => Some(Self::Codes2304),
            (3072, 3, false) => Some(Self::Codes3072),
            _ => None,
        }
    }

    fn cols(self) -> u32 {
        match self {
            Self::Trellis2304 | Self::Codes2304 => 2304,
            Self::Trellis1152 => 1152,
            Self::Codes3072 => 3072,
        }
    }

    /// 32-bit words of a rotated and quantized vector: a header with the scales, then the bytes.
    pub fn words(self) -> u32 {
        let head = if matches!(self, Self::Trellis2304 | Self::Trellis1152) {
            16
        } else {
            32
        };
        head + self.cols() / 4
    }
}

/// The buffers of trellis-coded matrices of one shape.
pub struct TrellisBuffers<'b> {
    pub words: &'b Buffer,
    /// First word and rate of each matrix.
    pub index: &'b Buffer,
    pub scale: &'b Buffer,
    pub codebook: &'b Buffer,
}

impl VkContext {
    /// Builds the kernels for packed matrices; call it before recording any.
    pub fn prepare_packed(&self) -> Result<(), VkError> {
        if self.packed.get().is_some() {
            return Ok(());
        }
        macro_rules! pipe {
            ($name:literal, $bindings:literal, $push:literal) => {
                build_pipeline(
                    &self.device,
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")),
                    $name,
                    $bindings,
                    $push,
                    self.push_desc.is_some(),
                    0,
                    false,
                    ash::vk::PipelineCache::null(),
                )?
            };
        }
        let built = PackedPipelines {
            rot: [
                pipe!("packed_rot_2304t", 4, 12),
                pipe!("packed_rot_1152t", 4, 12),
                pipe!("packed_rot_2304", 4, 12),
                pipe!("packed_rot_3072", 4, 12),
            ],
            trellis_mv: if self.has_int16 {
                pipe!("trellis_mv_i16", 7, 28)
            } else {
                pipe!("trellis_mv", 7, 28)
            },
            trellis_m4: if self.has_int16 {
                pipe!("trellis_m4_i16", 8, 28)
            } else {
                pipe!("trellis_m4", 8, 28)
            },
            trellis_mm: if self.has_int16 {
                pipe!("trellis_mm_i16", 8, 28)
            } else {
                pipe!("trellis_mm", 8, 28)
            },
            nf_mv: [pipe!("nf3_mv", 4, 20), pipe!("nf4_mv", 4, 20), pipe!("nf5_mv", 4, 20)],
            nf_m4: [pipe!("nf3_m4", 4, 20), pipe!("nf4_m4", 4, 20), pipe!("nf5_m4", 4, 20)],
            nf_mm: [pipe!("nf4_mm", 4, 20), pipe!("nf5_mm", 4, 20)],
            gather_rows: pipe!("gather_rows", 3, 28),
            moe_tiles: pipe!("moe_tiles", 2, 12),
        };
        if let Err(built) = self.packed.set(built) {
            built.destroy(&self.device);
        }
        Ok(())
    }

    fn packed_pipelines(&self) -> &PackedPipelines {
        self.packed.get().expect("prepare_packed was not called")
    }
}

impl Recorder<'_> {
    /// Rotates and quantizes `n` consecutive vectors of `x` (from float `x_off`) into `y` (from word `y_off`,
    /// `input.words()` each).
    #[allow(clippy::too_many_arguments)]
    pub fn packed_rot(&mut self, input: PackedInput, x: &Buffer, x_off: u64, sign: &Buffer, q: &Buffer, y: &Buffer, y_off: u64, n: u32) {
        let (pipe, order) = match input {
            PackedInput::Trellis2304 => (0, 256f32),
            PackedInput::Trellis1152 => (1, 128.0),
            PackedInput::Codes2304 => (2, 256.0),
            PackedInput::Codes3072 => (3, 1024.0),
        };
        let pc = [off_u32(x_off), off_u32(y_off), (1.0 / order.sqrt()).to_bits()];
        let pipe = &self.ctx.packed_pipelines().rot[pipe];
        self.dispatch_raw(pipe, &[x.buf, sign.buf, q.buf, y.buf], bytemuck::cast_slice(&pc), n, 1, 1);
    }

    /// Entry `e < n` of `ids` picks a matrix ([m, tiles * 576]) that is multiplied with vector `e / x_div` of `y`; the
    /// result goes to `out[out_off + e * m..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn trellis_mv(
        &mut self,
        w: &TrellisBuffers<'_>,
        ids: &Buffer,
        n: u32,
        y: &Buffer,
        y_off: u64,
        x_div: u32,
        out: &Buffer,
        out_off: u64,
        m: u32,
        tiles: u32,
    ) {
        let pc = [m, tiles, x_div, off_u32(y_off), off_u32(out_off), 0, 0];
        let bufs = [w.words.buf, y.buf, ids.buf, w.index.buf, w.scale.buf, w.codebook.buf, out.buf];
        let pipe = &self.ctx.packed_pipelines().trellis_mv;
        self.dispatch_raw(pipe, &bufs, bytemuck::cast_slice(&pc), m.div_ceil(64), n, 1);
    }

    /// Entries of a tile for a batch with at most `cap` entries per group.
    fn moe_tile(cap: u32) -> u32 {
        if cap <= FEW {
            4
        } else {
            NV
        }
    }

    /// Most tiles that `moe_tiles` lists for `entries` in `n_groups` groups of at most `cap`.
    pub fn max_moe_tiles(cap: u32, entries: u32, n_groups: u32) -> u32 {
        entries.min(entries / Self::moe_tile(cap) + n_groups)
    }

    /// Lists the work of `trellis_mm` for `entries` that `moe_group` sorted into `list`.
    pub fn moe_tiles(&mut self, list: &Buffer, n_groups: u32, cap: u32, entries: u32, tiles: &Buffer) {
        assert!(n_groups <= 512);
        let pc = [n_groups, Self::max_moe_tiles(cap, entries, n_groups), Self::moe_tile(cap)];
        let pipe = &self.ctx.packed_pipelines().moe_tiles;
        self.dispatch_raw(pipe, &[list.buf, tiles.buf], bytemuck::cast_slice(&pc), 1, 1, 1);
    }

    /// `trellis_mv` for the entries that `moe_group` sorted by matrix into `list` (`cap` per matrix) and `moe_tiles` into `work`
    /// (the buffer and its number of tiles).
    #[allow(clippy::too_many_arguments)]
    pub fn trellis_mm(
        &mut self,
        w: &TrellisBuffers<'_>,
        list: &Buffer,
        n_groups: u32,
        cap: u32,
        work: (&Buffer, u32),
        y: &Buffer,
        y_off: u64,
        x_div: u32,
        out: &Buffer,
        out_off: u64,
        m: u32,
        tiles: u32,
    ) {
        let pc = [m, tiles, x_div, off_u32(y_off), off_u32(out_off), n_groups, cap];
        let bufs = [
            w.words.buf,
            y.buf,
            list.buf,
            w.index.buf,
            w.scale.buf,
            w.codebook.buf,
            out.buf,
            work.0.buf,
        ];
        let p = self.ctx.packed_pipelines();
        let pipe = if Self::moe_tile(cap) == 4 { &p.trellis_m4 } else { &p.trellis_mm };
        self.dispatch_raw(pipe, &bufs, bytemuck::cast_slice(&pc), m.div_ceil(64), work.1, 1);
    }

    /// `n` rotated vectors of `y` times a [m, groups * group] matrix of `bits`-wide codes.
    #[allow(clippy::too_many_arguments)]
    pub fn nf_mm(
        &mut self,
        bits: u32,
        w: &Buffer,
        table: &Buffer,
        y: &Buffer,
        y_off: u64,
        n: u32,
        out: &Buffer,
        out_off: u64,
        m: u32,
        groups: u32,
    ) {
        let pc = [m, groups, n, off_u32(y_off), off_u32(out_off)];
        let p = self.ctx.packed_pipelines();
        let (pipe, per) = if (MIN_BATCH..=FEW).contains(&n) {
            (&p.nf_m4[bits as usize - 3], 4)
        } else if n >= MIN_BATCH && bits >= 4 {
            (&p.nf_mm[bits as usize - 4], NF_NV)
        } else {
            (&p.nf_mv[bits as usize - 3], 1)
        };
        let bufs = [w.buf, table.buf, y.buf, out.buf];
        self.dispatch_raw(pipe, &bufs, bytemuck::cast_slice(&pc), m.div_ceil(64), n.div_ceil(per), 1);
    }

    /// `out[r * stride + i] = x[r][pos[i]]` for `i < n`, where `x` holds `rows` rows in parts of the sizes `part`: all rows of
    /// the first part, then those of the second, ...
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(&mut self, pos: &Buffer, x: &Buffer, out: &Buffer, n: u32, rows: u32, stride: u32, part: [u32; 4]) {
        let pc = [n, rows, stride, part[0], part[1], part[2], part[3]];
        let pipe = &self.ctx.packed_pipelines().gather_rows;
        self.dispatch_raw(
            pipe,
            &[pos.buf, x.buf, out.buf],
            bytemuck::cast_slice(&pc),
            n.div_ceil(256),
            rows,
            1,
        );
    }
}
