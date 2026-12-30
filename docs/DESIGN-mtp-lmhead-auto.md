# Runtime Dual-Window MTP Draft LM Head (`OCAK_MTP_LMHEAD_AUTO`)

> Status: on by default since 2026-12-30 (`OCAK_MTP_LMHEAD_AUTO=0` turns it off), validated on `Qwen4-35B-A3B-UD-IQ4_XS` (Vulkan, RX 6700 XT 12 GiB).  
> Correctness: **strictly lossless** — only narrows/switches the MTP draft head's `lm_head` scan; target-model verification always uses the full vocabulary.

## Motivation

Scanning the full `tokenizer.ggml.tokens` metadata of `Qwen4-35B-A3B` (248,320 tokens) shows that scripts are heavily segmented:

| Token Range | ASCII | CJK (`U+4E00..=U+9FFF`) | CJK Punct | Kana | Hangul | Cyrillic | Arabic |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0 .. 90,112)` | ~87k | **0** | 212 | 141 | 215 | 476 | 98 |
| `[90,112 .. 98,304)` | 5,348 | 2,275 | 18 | 11 | 30 | 36 | 4 |
| **`[95,726 .. 148,275)`** | ~0 | **52,549** | 0 | 0 | 0 | 0 | 0 |
| `[148,275 .. 245,760)` | ~28k | ~1,800 | ~60 | ~3,200 | ~6,200 | ~15,000 | ~7,500 |

Common CJK punctuation lives in the ASCII prefix (`”` `828`, `。` `1710`, `…` `1873`, `“` `2005`, `—` `2218`, `，` `3709`, `：` `4960`, `、` `5205`, `！` `6115`, `）` `7313`, `（` `9616`, `？` `10992`).

- A prefix-only draft head (`OCAK_MTP_LMHEAD_K=32768`) achieves 63%–77% acceptance on English/code and math, but drops to **16% (82.6 tok/s)** on pure Simplified Chinese prose.
- Widening the static prefix to `155,200` or full `248,320` multiplies draft `qmv` bandwidth by **1.8–2.4×**, slowing English, math, and mixed outputs.
- Discrete token remapping (`gather`) turns sequential VRAM reads into scattered reads and loses to contiguous scans in practice.

## Design

No extra VRAM, no new shaders, and no per-language builds are required:

1. **Load-time auto-detection (`detect_cjk_draft_window`)**: scans `tokenizer.ggml.tokens` in 1,024-token buckets to locate a dense contiguous CJK block (`density >= 50%`, `>= 16k` tokens), refines `zh_lo`/`zh_hi`, and picks `p1` in `[4096, 8192]` to cover frequent CJK punctuation before `zh_lo`. English-only or interleaved vocabularies return `None`, safely disabling dual-window switching.
2. **Runtime switching with hysteresis**:
   - **ASCII/code mode**: contiguous `[0 .. zh_lo)`, 95,726 tokens in Qwen4 (or `OCAK_MTP_LMHEAD_K`; the benchmarks below used `32768`). See "The default".
   - **CJK mode**: when an accepted token falls inside `[zh_lo .. zh_hi)`, `DraftWindow::hold` is set to `hold` (default `8`) and only decrements on confirmed non-CJK tokens (`h.is_some()`), avoiding oscillation on punctuation or short inline English terms. Two **contiguous** `qmv` calls write `[0 .. p1)` and `[zh_lo .. zh_hi)` back-to-back into `b.logits` (reusing the same `q8_cache` quantization), followed by one `argmax` and index restoration (`Look::token`).
   - **Other scripts**: a moving average counts how many of the reply's tokens lie outside the window that is in use. Above 12 % the draft head reads the whole vocabulary until the average is below 4 % (`WindowMisses`). A reply starts with the whole vocabulary, for about 14 tokens: until then its script is not known.
   - All of this starts again with each reply, to prevent cross-request leakage.
3. **Why not per-language builds?** Even Chinese users mix English and code within a single response (`<think>` blocks and code snippets are predominantly ASCII). Runtime switching handles both seamlessly without maintaining separate binaries.

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OCAK_MTP_LMHEAD_AUTO` | on | `0` disables runtime dual-window switching; a set `OCAK_MTP_LMHEAD_K` does so too, unless this is `1` |
| `OCAK_MTP_LMHEAD_AUTO_MODE` | `dual` | `dual` (`[0..p1) + [zh_lo..zh_hi)`) or `single` (`[zh_lo..zh_hi)`) |
| `OCAK_MTP_LMHEAD_K` | `0` (full) | Prefix length in ASCII/code mode (up to the Chinese block when automatic) |
| `OCAK_MTP_LMHEAD_P1` | auto | Override prefix rows kept in CJK mode |
| `OCAK_MTP_LMHEAD_ZH_LO` | auto | Override CJK block start (inclusive) |
| `OCAK_MTP_LMHEAD_ZH_HI` | auto | Override CJK block end (exclusive) |
| `OCAK_MTP_LMHEAD_HOLD` | `8` | Hysteresis counter in confirmed tokens |

## Benchmarks (RX 6700 XT, `Qwen4-35B-A3B-UD-IQ4_XS`, `mc96 + mk3 + e0.45`)

### Short Prompts (4-prompt suite, `ZH_PURE` with `--no-think`)

| Config | EN_CODE | MATH | ZH_MIX | ZH_PURE | Mean |
|---|---:|---:|---:|---:|---:|
| `off_k32` | `156.4` (63%) | `173.4` (77%) | `127.2` (53%) | `82.6` (16%) | `134.9` |
| `K=155200` (static) | `147.4` (68%) | `148.6` (76%) | `117.5` (58%) | `110.2` (45%) | `130.9` |
| `K=0` (full 248k) | `138.2` (68%) | `143.0` (79%) | `111.6` (52%) | `105.9` (45%) | `124.7` |
| `auto_dual` (`p1=4096, [93120..145000)`) | `155.4` (63%) | `175.4` (77%) | `126.5` (53%) | **`123.5` (54%)** | **`145.1`** |

### Punctuation-Heavy Chinese Calibration (5-prompt suite)

| Config | EN_CODE | MATH | ZH_MIX | ZH_PURE | ZH_NEWS | Mean |
|---|---:|---:|---:|---:|---:|---:|
| `p4_93_145` | `149.7` (66%) | `171.6` (77%) | `126.2` (56%) | `122.4` (48%) | `103.2` (41%) | `134.6` |
| `p4_95_145` | **`156.4`** (63%) | **`172.3`** (77%) | **`126.4`** (53%) | **`122.4`** (54%) | `101.6` (41%) | **`135.8`** |
| `p75_95_145` | `154.1` (63%) | `170.6` (77%) | `125.4` (53%) | `119.6` (**57%**) | **`106.6`** (**46%**) | `135.3` |
| `p75_95_148` | `152.9` (63%) | `170.9` (77%) | `125.9` (53%) | `119.0` (53%) | **`106.8`** (**46%**) | `135.1` |

### Long-Context Agent (`opencode`, ~18k ctx, pure Chinese prose)

- `AUTO` off: `65.3–96.5 tok/s` (`10%–36%` draft acceptance)
- `AUTO` on (last 1,280 tok): **`103.5 tok/s`** mean (`75.9–127.2`), **`52.7%`** draft acceptance (`515/978`)

## Extending to Other Languages

In `Qwen4`, only ASCII and Simplified Chinese form clean contiguous blocks; Japanese (3.6k), Korean (6.8k), Cyrillic (18.6k), and Arabic (8.8k) are interleaved throughout `[148k..246k)`. Recommended paths for multilingual support:

1. **Generalize bucket detection to a list of `(script, lo, hi)` windows** for models whose vocabularies group scripts contiguously.
2. **Interleaved tail fallback**: when recent tokens fall into `[148k..246k)`, switch to `[0..8192) + [148k..246k)` (~106k rows — still 57% smaller than full 248k while staying 100% sequential) or fall back to full vocab with a stricter `EMA_THRESH`.
3. **Offline compact draft sub-table**: instead of scattered runtime gathers, materialize a contiguous 24k–32k `Q4_0`/`Q6_K` slice of frequent target-language rows solely for the MTP draft head (trading ~40–60 MiB VRAM for 100% sequential bandwidth).

## The default

Measured on 2026-12-30 with nothing else set (2 drafts, 400 tokens, greedy, RX 6700 XT), same text in every run. A window of
32,768 tokens gains on stories but loses drafts to names and rare words, so the default reads everything before the
Chinese block:

| UD-IQ4_XS, tok/s (drafts accepted) | code | math | story | JSON |
|---|---:|---:|---:|---:|
| whole vocabulary | 98.7 (86%) | 100.9 (88%) | 83.1 (55%) | 123.9 (95%) |
| first 32,768 | 98.5 (85%) | 104.1 (84%) | 86.9 (55%) | 111.8 (89%) |
| **first 95,726** | **103.6 (86%)** | **106.2 (88%)** | **87.1 (55%)** | **130.2 (95%)** |

The IQ3_XXS file gains 7 to 10 % on code, math and stories and 3 % on German. Chinese gains 6 to 10 % on both. Japanese,
Korean and Russian accept as many drafts as with the whole vocabulary (within 2 points), because they fall back to it.

## Reproduction

```bash
# Baseline (fixed 32k prefix) vs auto dual-window (no hardcoded coordinates):
env OCAK_MTP_DRAFTS=3 OCAK_Q8_INT8_ALL=1 OCAK_QMVQR5=1 OCAK_MOE_DEDUP=gu \
    OCAK_VK_DOWN_SUM=1 OCAK_BF16_V2=1 OCAK_CACHE_ROUTE_BIAS=0.60 \
    OCAK_EXPERT_K_ACTIVE=4 OCAK_EXPERT_K_ACTIVE_MIN_LAYER=4 \
    OCAK_QWEN4_MTP_CACHE=96 OCAK_MTP_EXPERT_K_ACTIVE=3 \
    OCAK_MTP_LMHEAD_K=32768 OCAK_MTP_EMA_THRESH=0.45 \
    OCAK_MTP_LMHEAD_AUTO=1 \
    ./target/release/ocak run --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --max-tokens 600 --temp 0 --no-think \
    --prompt "<pure Chinese prompt>"
```

Expected unit tests (no model file required):

- `cargo test -p ocak-engine --features vulkan --lib detect_cjk_draft_window`
- `cargo test -p ocak-engine --features vulkan --lib map_draft_lmhead_idx`
- `cargo test -p ocak-vk --lib vk_qmv_q8_dedup_64bit_mask_matches_naive`
- `cargo test -p ocak-vk --lib vk_qmv_bf16_v2_matches_qmvm`
- `cargo test -p ocak-vk --lib vk_qmv_id_down_sum_q4k_matches_separate`

### Other models

The code is in `draft_window.rs`. The MTP head of the other models uses it too on Vulkan (`mtp.rs`), if their vocabulary has
such a block of Chinese tokens. Same text in every run, tok/s without and with the window:

| | code | math | story | JSON | Chinese | German | Japanese | Korean | Russian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RVN IQ2_S | 62.0 / 65.9 | 61.8 / 65.9 | 47.3 / 49.2 | 64.5 / 68.4 | 46.0 / 48.6 | 48.2 / 48.3 | 45.7 / 45.7 | 59.3 / 59.3 | 45.8 / 45.8 |
| Ternary Bonsai 27B | 48.9 / 50.8 | 52.6 / 54.6 | 36.2 / 37.0 | 53.5 / 55.6 | 33.3 / 34.3 | 35.9 / 35.9 | 34.5 / 34.6 | 41.7 / 41.6 | 35.3 / 35.3 |

Ornith 35B gains 4-8%, measured before the last two changes for other scripts. Without them (a reply that starts with the
window, one limit instead of two) Japanese, Korean and Russian lost 2-5% on RVN.

### 2 or 3 drafts

With the cheaper draft head, 3 drafts and `OCAK_MTP_EMA_THRESH=0.45` were measured again against 2 and 0.65 (400 tokens,
2 runs): on Swift IQ3_XXS code +3%, math +8%, JSON +6%, the rest equal; on UD-IQ4_XS math +4%, JSON +4%, but stories -6 to
-24% and German -6%. The defaults stay.
