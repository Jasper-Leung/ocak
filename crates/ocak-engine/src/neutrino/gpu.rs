//! Neutrino-2's packed weights on Vulkan.
use super::{bad, words, NfMat, Packed, Rotation, Trellis};
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use ocak_vk::{Buffer, PackedInput, Recorder, TrellisBuffers, VkContext, VkError, WType};
use std::sync::Arc;

fn backend(e: VkError) -> EngineError {
    EngineError::Backend(e.to_string())
}

fn upload<T: bytemuck::Pod>(c: &Arc<VkContext>, v: &[T]) -> Result<Buffer, EngineError> {
    let bytes = bytemuck::cast_slice(v);
    let b = c.create_device_buffer(bytes.len() as u64).map_err(backend)?;
    c.upload(&b, 0, bytes).map_err(backend)?;
    Ok(b)
}

struct Rot {
    sign: Buffer,
    q: Buffer,
    input: PackedInput,
}

impl Rot {
    fn new(c: &Arc<VkContext>, r: &Rotation, trellis: bool, name: &str) -> Result<Self, EngineError> {
        Ok(Self {
            input: PackedInput::pick(r.sign.len(), r.nq, trellis).ok_or_else(|| bad(name))?,
            sign: upload(c, &r.sign)?,
            q: upload(c, &r.q)?,
        })
    }

    /// `n` vectors of `x` into `y`.
    fn record(&self, rec: &mut Recorder<'_>, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, n: u32) {
        rec.packed_rot(self.input, x, x_off, &self.sign, &self.q, y, y_off, n);
    }
}

/// Rows of a low-rank correction's `a` [m, rank], of its `b` [rank, k], and the rank.
struct Corr {
    a: Buffer,
    b: Buffer,
    rank: u32,
}

struct Nf {
    data: Buffer,
    bits: u32,
    groups: u32,
    k: u32,
    m: u32,
    corr: Option<Corr>,
}

impl Nf {
    fn new(c: &Arc<VkContext>, g: &GgufFile, m: &NfMat) -> Result<Self, EngineError> {
        let corr = match &m.corr {
            Some((a, b)) => Some(Corr {
                a: upload(c, a)?,
                b: upload(c, b)?,
                rank: (b.len() / m.k) as u32,
            }),
            None => None,
        };
        Ok(Self {
            data: upload(c, words(g, &m.name)?)?,
            bits: m.bits as u32,
            groups: (m.k / m.group) as u32,
            k: m.k as u32,
            m: m.m as u32,
            corr,
        })
    }
}

struct Experts {
    words: Buffer,
    index: Buffer,
    scale: Buffer,
    rot: Rot,
    m: u32,
    tiles: u32,
}

impl Experts {
    /// With the tiles in VRAM, or in host memory that the GPU reads.
    fn new(c: &Arc<VkContext>, g: &GgufFile, t: &Trellis, vram: bool) -> Result<Self, EngineError> {
        let data = words(g, &t.name)?;
        let host = || c.create_gtt_buffer_from_slice(bytemuck::cast_slice(data)).map_err(backend);
        let words = if vram { upload(c, data).or_else(|_| host())? } else { host()? };
        Ok(Self {
            words,
            index: upload(c, &t.index)?,
            scale: upload(c, &t.scale)?,
            rot: Rot::new(c, &t.rot, true, &t.name)?,
            m: t.m as u32,
            tiles: (t.k / ocak_cpu::packed::TILE) as u32,
        })
    }

    fn buffers<'b>(&'b self, codebook: &'b Buffer) -> TrellisBuffers<'b> {
        TrellisBuffers {
            words: &self.words,
            index: &self.index,
            scale: &self.scale,
            codebook,
        }
    }
}

/// The matrices of one layer.
pub(crate) struct Layer {
    rot_in: Rot,
    rot_out: Rot,
    /// q, k, v, output, gate, relative position
    mats: [Nf; 6],
    gate_up: Experts,
    down: Experts,
}

impl Layer {
    pub fn new(
        c: &Arc<VkContext>,
        g: &GgufFile,
        mats: [&NfMat; 6],
        [gate_up, down]: &[Trellis; 2],
        vram: bool,
    ) -> Result<Self, EngineError> {
        let nf = |i: usize| Nf::new(c, g, mats[i]);
        Ok(Self {
            rot_in: Rot::new(c, &mats[0].rot, false, &mats[0].name)?,
            rot_out: Rot::new(c, &mats[3].rot, false, &mats[3].name)?,
            mats: [nf(0)?, nf(1)?, nf(2)?, nf(3)?, nf(4)?, nf(5)?],
            gate_up: Experts::new(c, g, gate_up, vram)?,
            down: Experts::new(c, g, down, vram)?,
        })
    }

    /// Bytes of the expert tiles of a layer.
    pub fn expert_bytes(g: &GgufFile, experts: &[Trellis; 2]) -> u64 {
        experts.iter().filter_map(|t| g.tensor(&t.name)).map(|t| t.n_bytes).sum()
    }
}

/// The rotated input vectors of `cap` tokens, and room for the low-rank corrections.
pub(crate) struct Scratch {
    y: Buffer,
    low: Buffer,
    corr: Buffer,
    /// `moe_tiles`' list for a batch.
    tiles: Buffer,
    cap: u32,
}

/// Words per token of the regions of `Scratch::y`: q, k, v, output, gate-up. The down experts' vectors come last.
const REGIONS: [PackedInput; 5] = [
    PackedInput::Codes2304,
    PackedInput::Codes2304,
    PackedInput::Codes2304,
    PackedInput::Codes3072,
    PackedInput::Trellis2304,
];
const MAX_RANK: u32 = 256;
const MAX_ROWS: u32 = 3072;
/// Hidden states that `logits` takes.
pub(crate) const MAX_ROWS_OUT: u32 = 8;

impl Scratch {
    /// Floats that `new` allocates per token.
    pub fn floats_per_token(n_used: usize) -> usize {
        let fixed: u32 = REGIONS.iter().map(|r| r.words()).sum();
        fixed as usize + n_used * PackedInput::Trellis1152.words() as usize + (MAX_RANK + MAX_ROWS) as usize
    }

    pub fn new(c: &Arc<VkContext>, cap: usize, n_used: usize, n_expert: usize) -> Result<Self, EngineError> {
        let tiles = Recorder::max_moe_tiles(cap as u32, (cap * n_used) as u32, n_expert as u32);
        let mk = |n: u32| c.create_device_buffer(n as u64 * cap as u64 * 4).map_err(backend);
        let fixed: u32 = REGIONS.iter().map(|r| r.words()).sum();
        Ok(Self {
            y: mk(fixed + n_used as u32 * PackedInput::Trellis1152.words())?,
            low: mk(MAX_RANK)?,
            corr: mk(MAX_ROWS)?,
            tiles: c.create_device_buffer(tiles as u64 * 4).map_err(backend)?,
            cap: cap as u32,
        })
    }

    fn region(&self, i: usize) -> u64 {
        REGIONS[..i].iter().map(|r| r.words() as u64).sum::<u64>() * self.cap as u64
    }
}

/// `n` rows of `x` times a plain matrix.
#[allow(clippy::too_many_arguments)]
fn plain(rec: &mut Recorder<'_>, w: &Buffer, x: &Buffer, x_off: u64, y: &Buffer, y_off: u64, k: u32, m: u32, n: u32) {
    if n == 1 {
        rec.qmv(WType::F32, w, 0, x, x_off, y, y_off, k, m);
    } else {
        rec.qmm(WType::F32, w, 0, x, x_off, y, y_off, k, m, n);
    }
}

struct Output {
    q4: Nf,
    q3: Nf,
    tail: Experts,
    tail_codebook: Buffer,
    rest: Buffer,
    n_rest: u32,
    pos: Buffer,
    n_vocab: u32,
    rot: Rot,
    /// The logits as the four parts give them.
    rows: Buffer,
    /// One zero: the only matrix of the tail.
    id: Buffer,
    /// `moe_group`'s list for several rows of it.
    list: Buffer,
}

pub(crate) struct GpuPacked {
    table: Buffer,
    codebook: Buffer,
    pub layers: Vec<Layer>,
    out: Output,
    pub one: Scratch,
}

/// The attention inputs in one buffer: q, k and v from float `i * part`.
pub(crate) struct Inputs<'b> {
    pub x: &'b Buffer,
    pub part: u64,
    /// Tokens.
    pub n: u32,
}

impl GpuPacked {
    pub fn new(
        c: &Arc<VkContext>,
        g: &GgufFile,
        p: &Packed,
        layers: Vec<Layer>,
        n_used: usize,
        n_expert: usize,
    ) -> Result<Self, EngineError> {
        c.prepare_packed().map_err(backend)?;
        let o = &p.output;
        let n_embd = o.q4.k;
        let n_rest = o.rest.len() / n_embd;
        let rows = o.q4.m + o.q3.m + o.tail.m + n_rest;
        Ok(Self {
            table: upload(c, &p.nf_table)?,
            codebook: upload(c, &p.codebook)?,
            layers,
            out: Output {
                q4: Nf::new(c, g, &o.q4)?,
                q3: Nf::new(c, g, &o.q3)?,
                tail: Experts::new(c, g, &o.tail, true)?,
                tail_codebook: upload(c, &p.tail_codebook)?,
                rest: upload(c, if n_rest == 0 { &[0f32] } else { &o.rest })?,
                n_rest: n_rest as u32,
                pos: upload(c, &o.pos)?,
                n_vocab: o.pos.len() as u32,
                rot: Rot::new(c, &o.q4.rot, false, &o.q4.name)?,
                rows: c.create_device_buffer(rows as u64 * 4 * MAX_ROWS_OUT as u64).map_err(backend)?,
                id: upload(c, &[0u32])?,
                list: c.create_device_buffer(4 * (1 + MAX_ROWS_OUT as u64)).map_err(backend)?,
            },
            one: Scratch::new(c, 1, n_used, n_expert)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn nf(&self, rec: &mut Recorder<'_>, m: &Nf, s: &Scratch, region: usize, n: u32, out: &Buffer, out_off: u64) {
        rec.nf_mm(m.bits, &m.data, &self.table, &s.y, s.region(region), n, out, out_off, m.m, m.groups);
    }

    /// Rotates the inputs of the q, k, v, gate and relative-position matrices; `project` needs a barrier after it.
    pub fn rotate_inputs(&self, rec: &mut Recorder<'_>, layer: usize, s: &Scratch, i: &Inputs<'_>) {
        let l = &self.layers[layer];
        for j in 0..3 {
            l.rot_in.record(rec, i.x, j as u64 * i.part, &s.y, s.region(j), i.n);
        }
        if let Some(corr) = &l.mats[0].corr {
            plain(rec, &corr.b, i.x, 0, &s.low, 0, l.mats[0].k, corr.rank, i.n);
        }
    }

    /// The products of q, k, v, relative position and gate, to `out` at `offs` (in this order); `correct_q` has to
    /// follow after a barrier.
    pub fn project(&self, rec: &mut Recorder<'_>, layer: usize, s: &Scratch, n: u32, out: &Buffer, offs: [u64; 5]) {
        let [q, k, v, _, gate, rel] = &self.layers[layer].mats;
        for ((m, region), off) in [(q, 0), (k, 1), (v, 2), (rel, 0), (gate, 0)].into_iter().zip(offs) {
            self.nf(rec, m, s, region, n, out, off);
        }
        if let Some(corr) = &q.corr {
            plain(rec, &corr.a, &s.low, 0, &s.corr, 0, corr.rank, q.m, n);
        }
    }

    /// Adds the low-rank part of q; ends with a barrier if there is one.
    pub fn correct_q(&self, rec: &mut Recorder<'_>, layer: usize, s: &Scratch, n: u32, out: &Buffer, off: u64) {
        let q = &self.layers[layer].mats[0];
        if q.corr.is_some() {
            rec.add(out, off, &s.corr, 0, q.m * n);
            rec.barrier();
        }
    }

    /// The attention output matrix, with its barriers.
    pub fn attention_out(&self, rec: &mut Recorder<'_>, layer: usize, s: &Scratch, n: u32, x: &Buffer, out: &Buffer) {
        let l = &self.layers[layer];
        let m = &l.mats[3];
        l.rot_out.record(rec, x, 0, &s.y, s.region(3), n);
        if let Some(corr) = &m.corr {
            plain(rec, &corr.b, x, 0, &s.low, 0, m.k, corr.rank, n);
        }
        rec.barrier();
        self.nf(rec, m, s, 3, n, out, 0);
        if let Some(corr) = &m.corr {
            plain(rec, &corr.a, &s.low, 0, &s.corr, 0, corr.rank, m.m, n);
            rec.barrier();
            rec.add(out, 0, &s.corr, 0, m.m * n);
        }
        rec.barrier();
    }

    /// The gate-up (`down` false: one vector per token) or down experts (one per routed expert) of `n` tokens with
    /// `n_used` experts each. `list` is `moe_group`'s with (experts, entries per expert), for several tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &self,
        rec: &mut Recorder<'_>,
        layer: usize,
        s: &Scratch,
        down: bool,
        x: &Buffer,
        ids: &Buffer,
        list: Option<(&Buffer, u32, u32)>,
        n: u32,
        n_used: u32,
        out: &Buffer,
    ) {
        let l = &self.layers[layer];
        let (e, region, vectors, x_div) = if down {
            (&l.down, 5, n * n_used, 1)
        } else {
            (&l.gate_up, 4, n, n_used)
        };
        let y_off = s.region(region);
        e.rot.record(rec, x, 0, &s.y, y_off, vectors);
        if let (false, Some((list, n_expert, cap))) = (down, list) {
            rec.moe_tiles(list, n_expert, cap, n * n_used, &s.tiles); // the down experts have the same
        }
        rec.barrier();
        let w = e.buffers(&self.codebook);
        match list {
            Some((list, n_expert, cap)) => {
                let work = (&s.tiles, Recorder::max_moe_tiles(cap, n * n_used, n_expert));
                rec.trellis_mm(&w, list, n_expert, cap, work, &s.y, y_off, x_div, out, 0, e.m, e.tiles)
            }
            None => rec.trellis_mv(&w, ids, n * n_used, &s.y, y_off, x_div, out, 0, e.m, e.tiles),
        }
        rec.barrier();
    }

    /// The logits of `n` hidden states (at most `MAX_ROWS_OUT`), `stride` floats apart in `out`, with the barriers. Several
    /// need a batch's scratch buffers.
    pub fn logits(&self, rec: &mut Recorder<'_>, batch: Option<&Scratch>, x: &Buffer, n: u32, out: &Buffer, stride: u32) {
        let (o, s) = (&self.out, batch.unwrap_or(&self.one));
        assert!(n <= s.cap && n <= MAX_ROWS_OUT);
        o.rot.record(rec, x, 0, &s.y, s.region(0), n);
        o.tail.rot.record(rec, x, 0, &s.y, s.region(4), n);
        if n > 1 {
            // All rows are entries of the only matrix.
            let mut list = vec![n];
            list.extend(0..n);
            rec.update(&o.list, 0, bytemuck::cast_slice(&list));
            rec.barrier();
            rec.moe_tiles(&o.list, 1, MAX_ROWS_OUT, n, &s.tiles);
        }
        rec.barrier();
        let part = [o.q4.m, o.q3.m, o.tail.m, o.n_rest];
        let at = |i: usize| part[..i].iter().sum::<u32>() as u64 * n as u64;
        self.nf(rec, &o.q4, s, 0, n, &o.rows, 0);
        self.nf(rec, &o.q3, s, 0, n, &o.rows, at(1));
        let w = o.tail.buffers(&o.tail_codebook);
        let (y, m, tiles) = (s.region(4), o.tail.m, o.tail.tiles);
        if n > 1 {
            let work = (&s.tiles, Recorder::max_moe_tiles(MAX_ROWS_OUT, n, 1));
            rec.trellis_mm(&w, &o.list, 1, MAX_ROWS_OUT, work, &s.y, y, 1, &o.rows, at(2), m, tiles);
        } else {
            rec.trellis_mv(&w, &o.id, 1, &s.y, y, 1, &o.rows, at(2), m, tiles);
        }
        if o.n_rest > 0 {
            plain(rec, &o.rest, x, 0, &o.rows, at(3), o.q4.k, o.n_rest, n);
        }
        rec.barrier();
        rec.gather_rows(&o.pos, &o.rows, out, o.n_vocab, n, stride, part);
        rec.barrier();
    }
}
