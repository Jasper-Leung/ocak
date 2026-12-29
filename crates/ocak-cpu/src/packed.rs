//! Kernels for the packed matrices of Neutrino-2 (`inkling2_loop` GGUFs with `tb_*` / `nf_*` tensors): trellis-coded
//! experts of 1 to 2 bits per weight, and 3 to 5-bit codes with normal-float centroids. The layout is that of
//! <https://github.com/danslo/neutrino2-vulkan> (FORMAT.md, MIT licence).
//!
//! Both are stored rotated: a row is multiplied with `(Q x H)(sign * x)`, `Q` a small dense matrix and `H` the
//! normalized Hadamard matrix. The rotated vector is quantized to int8, as on the GPU.

/// Rows whose words are interleaved.
pub const LANES: usize = 32;
/// Weights of a trellis tile, and the 4-weight steps in it.
pub const TILE: usize = 576;
const STEPS: usize = TILE / 4;

/// `out = (Q x H)(sign * x)`, with `q` of order `nq` and `H` of order `x.len() / nq`, a power of two.
pub fn rotate(x: &[f32], sign: &[f32], q: &[f32], nq: usize, out: &mut [f32]) {
    let n = x.len();
    let nh = n / nq;
    debug_assert!(nh.is_power_of_two() && nq * nh == n);
    let mut t: Vec<f32> = x.iter().zip(sign).map(|(a, s)| a * s).collect();
    let mut len = 1;
    while len < nh {
        for pair in t.chunks_exact_mut(2 * len) {
            let (a, b) = pair.split_at_mut(len);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        len *= 2;
    }
    let norm = 1.0 / (nh as f32).sqrt();
    out.fill(0.0);
    for (i, row) in out.chunks_exact_mut(nh).enumerate() {
        for (k, col) in t.chunks_exact(nh).enumerate() {
            let w = q[i * nq + k] * norm;
            row.iter_mut().zip(col).for_each(|(o, c)| *o += w * c);
        }
    }
}

/// An int8 vector with one scale per `block` values.
pub struct QuantVec {
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
}

pub fn quantize(x: &[f32], block: usize) -> QuantVec {
    let mut values = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len().div_ceil(block));
    for b in x.chunks(block) {
        let peak = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if peak > 0.0 { 127.0 / peak } else { 0.0 };
        scales.push(peak / 127.0);
        values.extend(b.iter().map(|v| (v * inv).round_ties_even() as i8));
    }
    QuantVec { values, scales }
}

/// The 4 weights (int8, first in the low byte) of each of the 65536 trellis states.
pub fn expand_codebook(codebook: &[u32]) -> Vec<u32> {
    (0..1u32 << 16)
        .map(|state| {
            let mut m = state;
            m ^= m >> 8;
            m = (m * 0x88B5) & 0xFFFF;
            m ^= m >> 7;
            m = (m * 0xDB2D) & 0xFFFF;
            m ^= m >> 9;
            let mut w = codebook[(m & 1023) as usize].rotate_right(8 * (m >> 14)).to_le_bytes();
            for (i, w) in w.iter_mut().enumerate() {
                if (m >> (10 + i)) & 1 != 0 {
                    *w = w.wrapping_neg();
                }
            }
            u32::from_le_bytes(w)
        })
        .collect()
}

/// 32-bit words of a tile at `rate` bits per step.
pub const fn tile_words(rate: usize) -> usize {
    (STEPS * rate).div_ceil(32)
}

/// Word and right shift of the state (the 16 bits that end at the step) of each step.
fn step_positions(rate: usize) -> [(u32, u32); STEPS] {
    let lead = if rate % 2 == 1 { 16 } else { 0 };
    std::array::from_fn(|t| {
        let end = lead + (t + 1) * rate;
        let k = (end - 1) / 32;
        (k as u32, (32 * (k + 1) - end) as u32)
    })
}

/// Rows `first_row..first_row + out.len()` (at most `LANES`, `first_row` a multiple of it) of a trellis-coded matrix
/// times `x` (quantized per tile). `words` starts at the matrix, `states` is `expand_codebook`'s table.
pub fn trellis_rows(states: &[u32], words: &[u32], rate: usize, x: &QuantVec, scale: &[f32], first_row: usize, out: &mut [f32]) {
    let (nw, tiles) = (tile_words(rate), x.scales.len());
    let pos = step_positions(rate);
    assert!(states.len() == 1 << 16 && (4..=8).contains(&rate) && out.len() <= LANES && x.values.len() == tiles * TILE);
    let mut acc = [0f32; LANES];
    for (j, xs) in x.values.chunks_exact(TILE).enumerate() {
        let at = (first_row / LANES * tiles + j) * nw * LANES;
        let tile = &words[at..at + nw * LANES];
        let mut sum = [0i32; LANES];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is there; `tile` holds `nw` rows of `LANES` words, every state is below 65536.
            unsafe { trellis_tile_avx2(states, tile, nw, &pos, xs, &mut sum) };
            acc.iter_mut().zip(sum).for_each(|(a, s)| *a += s as f32 * x.scales[j]);
            continue;
        }
        for (lane, sum) in sum.iter_mut().enumerate() {
            for (&(k, s), x4) in pos.iter().zip(xs.chunks_exact(4)) {
                let k = k as usize;
                let prev = tile[if k == 0 { nw - 1 } else { k - 1 } * LANES + lane];
                let bits = (prev as u64) << 32 | tile[k * LANES + lane] as u64;
                let w = states[(bits >> s) as usize & 0xFFFF].to_le_bytes();
                *sum += w.iter().zip(x4).map(|(&w, &x)| w as i8 as i32 * x as i32).sum::<i32>();
            }
        }
        acc.iter_mut().zip(sum).for_each(|(a, s)| *a += s as f32 * x.scales[j]);
    }
    for ((o, a), s) in out.iter_mut().zip(acc).zip(&scale[first_row..]) {
        *o = a * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn trellis_tile_avx2(states: &[u32], tile: &[u32], nw: usize, pos: &[(u32, u32); STEPS], xs: &[i8], sum: &mut [i32; LANES]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let low = _mm256_set1_epi32(0xFFFF);
    for l in (0..LANES).step_by(8) {
        let word = |k: usize| _mm256_loadu_si256(tile.as_ptr().add(k * LANES + l).cast());
        let mut acc = _mm256_setzero_si256();
        let (mut at, mut prev, mut cur) = (0u32, word(nw - 1), word(0));
        for (t, &(k, s)) in pos.iter().enumerate() {
            if k != at {
                (at, prev, cur) = (k, cur, word(k as usize));
            }
            let bits = _mm256_or_si256(
                _mm256_srl_epi32(cur, _mm_cvtsi32_si128(s as i32)),
                _mm256_sll_epi32(prev, _mm_cvtsi32_si128(32 - s as i32)),
            );
            let w = _mm256_i32gather_epi32::<4>(states.as_ptr().cast(), _mm256_and_si256(bits, low));
            acc = _mm256_add_epi32(acc, dot4(w, xs, 4 * t, ones));
        }
        _mm256_storeu_si256(sum.as_mut_ptr().add(l).cast(), acc);
    }
}

/// Per 32-bit lane, the dot product of 4 int8 weights with `xs[at..at + 4]`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot4(w: std::arch::x86_64::__m256i, xs: &[i8], at: usize, ones: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let x = _mm256_set1_epi32(xs.as_ptr().add(at).cast::<i32>().read_unaligned());
    // |x| is at most 127, so a pair of products stays below 2^15.
    _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(w, x)), ones)
}

/// Values of `nf_table`: the int8 centroids of each pair of 3, 4 and 5-bit codes, then a factor (f32) for each size.
pub const NF_TABLE: usize = 64 + 256 + 1024 + 3;
/// Block of the input vector with one scale.
pub const NF_BLOCK: usize = 128;

/// Words that `LANES` rows of a group of `group` columns take: their f16 scales, then the codes.
pub const fn nf_words(bits: usize, group: usize) -> usize {
    LANES / 2 + group * bits
}

/// `LANES` rows from `first_row` of a matrix of `bits`-wide codes times `x` (quantized per `NF_BLOCK`).
pub fn nf_rows(table: &[u32], words: &[u32], bits: usize, group: usize, x: &QuantVec, first_row: usize, out: &mut [f32]) {
    let (pairs, norm) = match bits {
        3 => (&table[..64], table[1344]),
        4 => (&table[64..320], table[1345]),
        5 => (&table[320..1344], table[1346]),
        _ => panic!("{bits}-bit codes"),
    };
    assert!((group == 64 || group == 128) && x.values.len().is_multiple_of(NF_BLOCK) && out.len() <= LANES);
    let (nw, groups) = (nf_words(bits, group), x.values.len() / group);
    let mut acc = [0f32; LANES];
    for (g, xs) in x.values.chunks_exact(group).enumerate() {
        let at = (first_row / LANES * groups + g) * nw;
        let (scales, codes) = words[at..at + nw].split_at(LANES / 2);
        let mut sum = [0i32; LANES];
        nf_group(pairs, codes, bits, xs, &mut sum);
        let xs = x.scales[g * group / NF_BLOCK];
        for (lane, (a, s)) in acc.iter_mut().zip(sum).enumerate() {
            let scale = half::f16::from_bits((scales[lane / 2] >> (16 * (lane % 2))) as u16).to_f32();
            *a += s as f32 * scale * xs;
        }
    }
    let norm = f32::from_bits(norm);
    out.iter_mut().zip(acc).for_each(|(o, a)| *o = a * norm);
}

fn nf_group(pairs: &[u32], codes: &[u32], bits: usize, xs: &[i8], sum: &mut [i32; LANES]) {
    assert!(codes.len() == xs.len() * bits && pairs.len() == 1 << (2 * bits));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is there, and the lengths are checked above.
        return unsafe { nf_group_avx2(pairs, codes, bits, xs, sum) };
    }
    for (lane, sum) in sum.iter_mut().enumerate() {
        for (i, x2) in xs.chunks_exact(2).enumerate() {
            let (k, s) = (2 * i * bits / 32, 2 * i * bits % 32);
            let mut code = codes[k * LANES + lane] >> s;
            if s + 2 * bits > 32 {
                code |= codes[(k + 1) * LANES + lane] << (32 - s);
            }
            let w = pairs[code as usize & (pairs.len() - 1)].to_le_bytes();
            *sum += w[0] as i8 as i32 * x2[0] as i32 + w[1] as i8 as i32 * x2[1] as i32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nf_group_avx2(pairs: &[u32], codes: &[u32], bits: usize, xs: &[i8], sum: &mut [i32; LANES]) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi32(pairs.len() as i32 - 1);
    for l in (0..LANES).step_by(8) {
        let word = |k: usize| _mm256_loadu_si256(codes.as_ptr().add(k * LANES + l).cast());
        let pair = |i: usize| {
            let (k, s) = (2 * i * bits / 32, 2 * i * bits % 32);
            let mut code = _mm256_srl_epi32(word(k), _mm_cvtsi32_si128(s as i32));
            if s + 2 * bits > 32 {
                code = _mm256_or_si256(code, _mm256_sll_epi32(word(k + 1), _mm_cvtsi32_si128(32 - s as i32)));
            }
            _mm256_i32gather_epi32::<4>(pairs.as_ptr().cast(), _mm256_and_si256(code, mask))
        };
        let mut acc = _mm256_setzero_si256();
        for i in 0..xs.len() / 4 {
            // The table's entries have only their two low bytes set.
            let w = _mm256_or_si256(pair(2 * i), _mm256_slli_epi32::<16>(pair(2 * i + 1)));
            acc = _mm256_add_epi32(acc, dot4(w, xs, 4 * i, ones));
        }
        _mm256_storeu_si256(sum.as_mut_ptr().add(l).cast(), acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift
    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    #[test]
    fn rotation_keeps_the_length() {
        let mut r = rng(1);
        let x: Vec<f32> = (0..24).map(|_| (r() % 100) as f32 - 50.0).collect();
        let sign: Vec<f32> = (0..24).map(|_| if r().is_multiple_of(2) { 1.0 } else { -1.0 }).collect();
        // A 3 x 3 rotation.
        let (s, c) = 0.7f32.sin_cos();
        let q = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
        let mut y = vec![0f32; 24];
        rotate(&x, &sign, &q, 3, &mut y);
        let len = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((len(&x) - len(&y)).abs() < 1e-3);
        // The first output of the first block: Q's first row over the block sums.
        let block = |k: usize| (0..8).map(|i| x[k * 8 + i] * sign[k * 8 + i]).sum::<f32>() / 8f32.sqrt();
        assert!((y[0] - (c * block(0) - s * block(1))).abs() < 1e-3);
    }

    /// The tiles as FORMAT.md describes them: a circular bit string, first bit in the highest position.
    #[test]
    fn trellis_matches_the_format() {
        let mut r = rng(2);
        let codebook: Vec<u32> = (0..1024)
            .map(|_| u32::from_le_bytes(std::array::from_fn(|_| ((r() % 255) as i32 - 127) as i8 as u8)))
            .collect();
        let states = expand_codebook(&codebook);
        let (rows, tiles) = (64, 2);
        let x: Vec<f32> = (0..tiles * TILE).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
        let q = quantize(&x, TILE);
        let scale: Vec<f32> = (0..rows).map(|i| 0.5 + i as f32).collect();
        for rate in 4..=8 {
            let (nw, bits) = (tile_words(rate), STEPS * rate);
            let mut words = vec![0u32; rows * tiles * nw];
            let mut want = vec![0f32; rows];
            for row in 0..rows {
                for tile in 0..tiles {
                    let stream: Vec<u32> = (0..bits).map(|_| r() & 1).collect();
                    // An odd rate repeats its last 16 bits in front.
                    let lead = nw * 32 - bits;
                    let padded: Vec<u32> = stream[bits - lead..].iter().chain(&stream).copied().collect();
                    for (k, w) in padded.chunks(32).enumerate() {
                        let at = ((row / LANES * tiles + tile) * nw + k) * LANES + row % LANES;
                        words[at] = w.iter().fold(0, |a, b| a << 1 | b);
                    }
                    let mut sum = 0i32;
                    for t in 0..STEPS {
                        let end = (t + 1) * rate;
                        let state = (0..16).fold(0, |a, i| a << 1 | stream[(end + bits - 16 + i) % bits]);
                        for (i, w) in states[state as usize].to_le_bytes().into_iter().enumerate() {
                            sum += w as i8 as i32 * q.values[tile * TILE + 4 * t + i] as i32;
                        }
                    }
                    want[row] += sum as f32 * q.scales[tile];
                }
                want[row] *= scale[row];
            }
            let mut got = vec![0f32; rows];
            for (b, out) in got.chunks_mut(LANES).enumerate() {
                trellis_rows(&states, &words, rate, &q, &scale, b * LANES, out);
            }
            assert_eq!(got, want, "rate {rate}");
        }
    }

    #[test]
    fn codes_match_the_format() {
        let mut r = rng(3);
        let byte = |v: i32| v as i8 as u8 as u32;
        let mut table = Vec::new();
        for bits in 3..=5u32 {
            let value = |c: u32| byte(c as i32 * 7 - (1 << (bits - 1)) * 7);
            table.extend((0..1u32 << (2 * bits)).map(|p| value(p & ((1 << bits) - 1)) | value(p >> bits) << 8));
        }
        table.extend([1.0f32, 0.5, 0.25].map(f32::to_bits));
        assert_eq!(table.len(), NF_TABLE);
        for (bits, group) in [(3, 128), (4, 128), (5, 64)] {
            let (rows, cols) = (64, 256);
            let x: Vec<f32> = (0..cols).map(|_| (r() % 2001) as f32 / 1000.0 - 1.0).collect();
            let q = quantize(&x, NF_BLOCK);
            let (nw, groups) = (nf_words(bits, group), cols / group);
            let mut words = vec![0u32; rows / LANES * groups * nw];
            let mut want = vec![0f32; rows];
            for (row, want) in want.iter_mut().enumerate() {
                for g in 0..groups {
                    let at = (row / LANES * groups + g) * nw;
                    let scale = half::f16::from_f32(0.25 + (r() % 8) as f32);
                    words[at + row % LANES / 2] |= (scale.to_bits() as u32) << (16 * (row % 2));
                    let mut sum = 0i32;
                    for i in 0..group {
                        let code = r() & ((1 << bits) - 1);
                        for b in 0..bits {
                            let p = i * bits + b;
                            words[at + LANES / 2 + p / 32 * LANES + row % LANES] |= ((code >> b) & 1) << (p % 32);
                        }
                        sum += (code as i32 * 7 - (1 << (bits - 1)) * 7) * q.values[g * group + i] as i32;
                    }
                    *want += sum as f32 * scale.to_f32() * q.scales[g * group / NF_BLOCK];
                }
                *want *= [1.0, 0.5, 0.25][bits - 3];
            }
            let mut got = vec![0f32; rows];
            for (b, out) in got.chunks_mut(LANES).enumerate() {
                nf_rows(&table, &words, bits, group, &q, b * LANES, out);
            }
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{bits} bits: {g} vs {w}");
            }
        }
    }
}
