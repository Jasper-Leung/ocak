# Comparison with llama.cpp

End-to-end prompt and decode speed of ocak against llama.cpp on the same GGUF files and the same GPU, without
speculative decoding on either side. The first table was measured on 2026-12-29; the sections below it are older and
say so. Ocak's own current speeds, with its default settings, are in [BENCHMARKS.md](BENCHMARKS.md).

| | |
|---|---|
| **ocak** | master of 2026-12-29 (after v0.21.0), `cargo build --release`, Vulkan backend (`ocak bench`) |
| **llama.cpp** | commit `5b90097` (2026-12-29), `-DGGML_VULKAN=ON`, Release, `llama-bench` |
| GPU / driver | AMD Radeon RX 6700 XT 12 GB (RADV NAVI22), Mesa 26.3.2 |
| Host | Linux 7.3.8 (CachyOS), Ryzen 5 5600, 32 GB RAM, desktop session running |

## Method

- **llama.cpp**: `llama-bench -m <model> -ngl 99 -p 512 -n 128 -r 3`, mean of 3 repetitions. It times `tg128` from an
  empty context, so decode was also run with 512 tokens already in the context (`-d 512`).
- **ocak**: `OCAK_DISABLE_MTP=1 OCAK_PROMPT_LOOKUP=0 ocak bench --filter <model> --prompt-tokens 512
  --decode-tokens 128`, median of 3 runs after a warm-up run. Decode is timed right after the 512-token prompt.
- One model at a time, nothing else on the GPU. Differences below roughly 5% are not meaningful.
- Speeds are tokens per second. `pp512` = a 512-token prompt, `tg128` = 128 generated tokens.

## Results (Vulkan, short context, 2026-12-29)

| Model (file) | Size | pp512 llama.cpp | pp512 ocak | tg128 llama.cpp, empty context | tg128 llama.cpp, after 512 tokens | tg128 ocak, after 512 tokens |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B-Q4_K_M | 1.03 GiB | 5167 | 4704 (-9%) | 260.2 | 243.1 | 246.0 (+1%) |
| minicpm5-2b-abliterated-Q4_K_M | 1.45 GiB | 3598 | 3356 (-7%) | 200.0 | 194.3 | 188.6 (-3%) |
| LFM3-1.7B-AD-Q6_K | 1.48 GiB | 4166 | 4912 (+18%) | 197.1 | 195.5 | 196.9 (+1%) |
| LFM2.5-2.6B-Q4_K_M | 1.56 GiB | 3175 | 3294 (+4%) | 186.6 | 186.1 | 186.6 (+0%) |
| SmolLM3-Q4_K_M | 1.78 GiB | 2613 | 2782 (+6%) | 162.3 | 157.1 | 153.4 (-2%) |
| gemma-3-4b-it-Q4_K_M | 2.32 GiB | 2327 | 2508 (+8%) | 124.3 | 119.9 | 119.3 (-1%) |
| Phi-4-mini-instruct-Q4_K_M | 2.32 GiB | 2185 | 2433 (+11%) | 128.5 | 124.3 | 120.6 (-3%) |
| Qwen3.5-4B-Q4_K_M | 2.55 GiB | 1895 | 2273 (+20%) | 109.4 | 108.3 | 109.5 (+1%) |
| Nanbeige4.3-3B-Q4_K_M | 2.60 GiB | 1164 | 1256 (+8%) | 76.8 | 74.6 | 70.9 (-5%) |
| gemma-4-E4B-it-Q4_K_M | 4.64 GiB | 2917 | 3121 (+7%) | 98.7 | 96.3 | 91.3 (-5%) |
| Qwopus3.5-9B-coder-Exp-Q4_K_M | 5.24 GiB | 1034 | 1187 (+15%) | 64.9 | - | 63.9 (-2%) |
| gemma-4-12b-it-Q4_K_M | 6.63 GiB | 700 | 764 (+9%) | 44.7 | 43.4 | 43.5 (+0%) |
| RVN-IQ2_S-mtp (27B) | 9.14 GiB | 278 | 351 (+26%) | 30.3 | - | 35.2 (+16%) |
| LFM2.5-8B-A1B-Q4_K_M (MoE) | 4.80 GiB | 3649 | 4174 (+14%) | 265.1 | 265.1 | 272.5 (+3%) |
| Mellum-2.1-Q4_K_M (MoE) | 7.52 GiB | 2361 | 3266 (+38%) | 174.4 | 169.3 | 176.6 (+4%) |
| Bienenelfe-Mini-Q4_K_M (MoE) | 7.45 GiB | 5467 | 6384 (+17%) | 283.5 | 268.9 | 257.0 (-4%) |
| MiniCPM5-15B-A2.5B-Q4_K_M (MoE) | 8.49 GiB | 2042 | 2451 (+20%) | 175.6 | 171.5 | 166.8 (-3%) |
| gpt-oss-20b-Q4_K_M (MoE) | 10.83 GiB | 1737 | 2213 (+27%) | 134.9 | 133.0 | 126.7 (-5%) |

Percentages are ocak relative to llama.cpp; for decode, relative to its number after 512 tokens (from an empty context
where that was not measured: Qwopus and RVN).

- **Prompts:** ocak is faster on 16 of 18 models (+4% to +38%). It is behind on the two small dense ones, Qwen3-1.7B (-9%)
  and minicpm5 (-6%).
- **Decode:** within about 5% of llama.cpp on every model, and ahead on RVN (+16%). On the evening of 2026-12-29 the slower ones were
  worked on (Bienenelfe was at -14%, gpt-oss at -12%, MiniCPM5 15B at -7%, see [PERFORMANCE.md](PERFORMANCE.md)). All but
  SmolLM3, Qwopus, Gemma 4 12B, RVN and Mellum were measured again after that; the llama.cpp numbers are from the morning.

### Models larger than the VRAM

Here part of the experts stays in host memory. llama.cpp placed the layers by itself (`-fitt 1024`: leave 1 GiB of VRAM
free), ocak ran with its defaults apart from speculation. Decode after 512 tokens for both.

| Model (file) | Size | pp512 llama.cpp | pp512 ocak | tg128 llama.cpp | tg128 ocak |
|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B-Q4_K_M | 17.28 GiB | 488 | 1022 (2.1x) | 30.4 | 94 (3.1x) |
| gemma-4-26B-A4B-it-qat-UD-Q4_K_XL | 13.27 GiB | 623 | 1469 (2.4x) | 44.5 | 82 (1.8x) |

A hand-tuned `-ncmoe` may do better than the automatic placement; see the Qwen4 section below for such a sweep.

## Speculative decoding (ocak defaults, v0.6.1, 2026-12-08)

llama.cpp was run without speculation; ocak with its default MTP drafter on models that carry a
NextN head. Same prompts as above, Vulkan, `tg128`:

| Model | llama.cpp | ocak, MTP off | ocak, MTP on | MTP acceptance |
|---|---:|---:|---:|---:|
| RVN-IQ2_S-mtp | 28.7 | 34.7 | 67.1 | 84/84 (100%) |
| Ornith-1.5-9B-Q4_K_M | 60.5 | 62.0 | 122.1 | 84/86 (98%) |
| Qwen3.8-27B.i1-Q2_K | 28.8 | 30.7 | 62.9 | 84/84 (100%) |

Speculative decoding is lossless in ocak (greedy output identical with it on or off, checked by
`ci/mtp_lossless.sh`). llama.cpp has its own speculative-decoding modes that were not used here.

## Longer prompts and flash attention (small models, v0.6.1, 2026-12-08)

Measured against llama.cpp `5a09582d`; ocak's prompts have become faster since (see the first table).

llama.cpp was also run with flash attention forced off and on (`-fa 0,1`), at 512 and 2048 prompt
tokens, and decode after a 2048-token context (`-p 0 -n 128 -d 2048`). ocak measured at the same prompt
lengths (its decode figure is taken right after the 2048-token prompt).

| Model | llama.cpp pp512 (fa off / on) | ocak pp512 | llama.cpp pp2048 (fa off / on) | ocak pp2048 | llama.cpp tg128 @ d2048 | ocak tg128 after 2048 |
|---|---:|---:|---:|---:|---:|---:|
| minicpm5 | 3418 / 3441 | 2885 | 3088 / 3000 | 3018 | 170 | 167 |
| LFM3 | 4004 / 4044 | 3886 | 3914 / 3968 | 4670 | 182 | 189 |
| Qwen3.5-4B | 1859 / 1871 | 1948 | 1834 / 1841 | 1890 | 98.4 | 106 |

Flash attention changes llama.cpp's numbers by up to about 3% (minicpm5 pp2048: 3088 off, 3000 on), so the
default (`auto`) used in the main table is not holding it back. The minicpm5 gap closes with prompt length
(-15% at 512 tokens, -2% against flash attention off and level with it on at 2048). On LFM3 ocak goes from
-3% at 512 tokens to +18-19% at 2048, and on Qwen3.5-4B its lead shrinks from +6% to +3%.

## Qwen4-35B-A3B (MoE, experts split between VRAM and host memory, 2026-12-09)

The newest and largest model ocak supports: `Qwen4-35B-A3B-Q4_K_M.gguf` is 33.5 GiB (256 routed experts, 8 + 1
shared, gated DeltaNet + gated attention, 14 GB n-gram embedding table), so on a 12 GB card, with 31 GB of RAM,
both programs must keep most experts in host memory. Measured on 2026-12-09 at ocak `479472c`, with the
desktop idle (0.5 GB of VRAM in use), `pp512` / `tg128` as above.

**llama.cpp setup.** The pinned build (`5a09582d`) knows the `qwen4exp` architecture but rejects this GGUF
(`unknown pre-tokenizer type: 'qwen4'`), so a copy of the same commit was built with one added line that maps
`qwen4` to the `qwen35` pre-tokenizer (the same regex, see
[DESIGN-qwen4exp.md](DESIGN-qwen4exp.md)); speed does not depend on the tokenizer.

```diff
-                    tokenizer_pre == "qwen35") {
+                    tokenizer_pre == "qwen35" ||
+                    tokenizer_pre == "qwen4") {
```

It was run as `llama-bench -m Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -ncmoe N -p 512 -n 128` (2 repetitions, default
6 threads, flash attention `auto`); `-ncmoe N` keeps the experts of the first N layers on the CPU, and N has to be
tuned for the card, so a sweep is shown:

| `-ncmoe` (of 40 layers) | pp512 | tg128 |
|---:|---:|---:|
| 40 | 222 | 17.4 |
| 32 | 312 | 19.8 |
| 28 | 348 | 21.7 |
| 24 | 333 | 23.2 |
| 20 | 423 (322 on a 3-repetition re-run) | 29.9 (26.1) |
| 19 | 129 | 25.7 |
| 18 | 297 | 15.9 |
| 17 | 137 | 24.0 |
| 16 | 134 (131) | 35.5 (33.3) |
| 13 | 122 | 26.2 |
| 11 | 137 | 24.6 |
| 9 | 128 | 24.7 |
| 7 | 149 | 16.0 |

Below about `-ncmoe 20` llama.cpp's numbers become erratic (the card is nearly full and the 36 GB file does not fit
in RAM, so the page cache is under pressure too): prefill falls to 120-150 tok/s while decode keeps its best value
at `-ncmoe 16`. Its best prefill therefore comes from one setting and its best decode from another.

| | pp512 | tg128 |
|---|---:|---:|
| llama.cpp, best prefill (`-ncmoe 20`) | 423 (322-423 over two runs) | 29.9 |
| llama.cpp, best decode (`-ncmoe 16`) | 134 | 35.5 (33.3-35.5) |
| ocak, speculation off (`OCAK_QWEN4_MTP=0`, `OCAK_PROMPT_LOOKUP=0`), median of 3 | 564 | 75.0 |
| ocak, defaults (MTP head on, accepted 63/63 on the bench prompt) | 567 | 75.8 |

ocak places 9-10 layers' experts in VRAM, the rest in host-visible memory behind per-layer VRAM caches (see
[DESIGN-qwen4exp.md](DESIGN-qwen4exp.md)), and needs no tuning. Against llama.cpp's best observed number for each
metric, ocak is at least +33% on prefill and +111% on decode, and it does both at once with a single setting.
Three runs of ocak agreed within 2% on decode (74.8-76.6) and 5% on prefill (561-587) after a warm-up run; the
warm-up matters because the model has to come from the page cache. Not compared: long contexts (see
[PERFORMANCE.md](PERFORMANCE.md) for ocak's own numbers), image input, and llama.cpp with more threads.

### Smaller quantizations of Qwen4 (ocak only)

Qwen4's expert traffic over PCIe is what limits decode, so a file with smaller experts helps twice: more cache slots
and resident layers for the same VRAM, and fewer bytes per cache miss. Unsloth publishes the model in many
quantizations (`unsloth/Qwen4-35B-A3B-GGUF`, Apache-2.0, two-part GGUFs; ocak loads them from the first part). Measured
on 2026-12-09 at ocak `v0.6.4` on the 12 GB RX 6700 XT with the desktop holding about 1.5 GB of VRAM; decode is the
average of three 100-token greedy chats (after a warm-up chat) and prefill is a 2.2k-token prompt, MTP off (`OCAK_QWEN4_MTP=0`), one session.
The `OCAK_QWEN4_VRAM_EXPERTS_MB` rows pin the VRAM given to experts to emulate a smaller card (the dense weights and
KV are not scaled down, so they are a best case for such a card).

| Experts in VRAM | Q4_K_M (33.5 GiB) | UD-IQ4_XS (29.8 GiB) | UD-IQ3_XXS (26.8 GiB) |
|---|---:|---:|---:|
| default budget (decode / prefill, tok/s) | 54 / 612 | 68 / 630 | 71 / 675 |
| pinned to 3000 MB | 26 / 499 | 47 / 641 | 61 / 703 |
| pinned to 1500 MB | 17 / 351 | 24 / 548 | 51 / 683 |

With the MTP head on, IQ4_XS decoded at 63-80 tok/s at `v0.6.4` (73-84 tok/s on story/prose/code and 109 tok/s on counting after the Dec 2026 Qwen4 Vulkan MTP, `qmvqi_iq4_xs`, and wide `qmvq_q8_0` optimizations with adaptive 1-vs-2 drafting) and IQ3_XXS at 79-86 (65-72 at the 3000 MB pin); decode drifted by
about 10% between sessions on the same configuration (IQ4_XS, MTP off: 68, later 64), so compare rows only within
one session. At the 3000 MB pin MTP made IQ4_XS slower (33-36 against 47 with MTP off). IQ3_XXS puts all 40
layers in host memory behind 103-expert caches at the default budget. Quality was only spot-checked, not
benchmarked: a 36k-token needle was found with both files, five short questions were answered correctly, and an agent
task (fix a planted bug, add a function with tests) passed with IQ3_XXS; IQ3_XXS reasons longer on some code prompts.
UD-IQ4_XS is the better default for a 12 GB card (about 25% faster than Q4_K_M at almost the same speed as IQ3_XXS),
UD-IQ3_XXS for 8 GB and below.

## Not compared

- **Xing and Inkling (MoE with experts in host memory)**: the llama.cpp build available for Xing
  (`d1e573195`, `llama-bench -ngl 99 -ncmoe N`) failed to load the Xing GGUF here (the GGUFs used lack the MTP
  tensors its loader expects, see [BENCHMARKS.md](BENCHMARKS.md)), and llama.cpp has no Inkling support. For reference, ocak alone on Xing4.0-29B-A4B-IQ3_XXS: pp512 963 / tg64 49 on Vulkan (re-measured
  2026-12-08), 225 / 24 on HIP (an earlier measurement from [BENCHMARKS.md](BENCHMARKS.md), not repeated here).
- **HIP**: the llama.cpp trees here have no recent HIP `llama-bench` (the HIP build in
  `~/llama.cpp-xing` is from September), so ocak's HIP backend is only benchmarked against its own baseline
  (`ci/bench-baseline-hip.md`).
- **Other quantizations and sizes, long contexts beyond 2048 tokens, multiple concurrent requests,
  and sampled (non-greedy) decoding.**

## Caveats

- One machine and one GPU; llama.cpp at its default settings, ocak at its defaults apart from speculation. A tuned
  llama.cpp build or a quieter machine could move the numbers.
- `ocak bench` times its own synthetic prompt, `llama-bench` its own; both use a prompt of the requested
  length, but the token content differs.

## Reproduce

```bash
# build llama.cpp's benchmark tool (Vulkan)
cd ~/llama.cpp && git checkout 5b90097
cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-vulkan --target llama-bench -j 6
# build ocak
cd ocak && cargo build --release -p ocak-cli
# one model per invocation
LLAMA_BENCH=~/llama.cpp/build-vulkan/bin/llama-bench \
  ci/compare_llamacpp.sh minicpm5 minicpm5-2b-abliterated-Q4_K_M.gguf
```
