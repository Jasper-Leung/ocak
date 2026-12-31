# Speech output of MiniCPM-o 5.5

State of 2026-12-31: the whole way from text tokens with hidden states to 24 kHz audio works on
the CPU and matches the reference in numbers. It is not connected to the main model or the server. On the laptop it was
measured on (Ryzen 5 5500U) it is **slower than real time**: 0.7 s of speech per second of computing. A desktop Ryzen 5 5600 makes 1.3 s, with the first audio after 1.0 s.

## What works

| File in `crates/ocak-engine/src/audio/minicpmo/` | |
| :--- | :--- |
| `tts.rs` | text tokens + hidden states -> speech codes (20 Llama layers on `CpuExec`, drawing of the codes) |
| `encoder.rs`, `flow.rs` | codes -> mel frames (conformer layers, then flow matching in 5 steps with guidance) |
| `vocoder.rs` | mel frames -> audio (causal HiFT) |
| `token2wav.rs` | the last three as a stream: codes in, audio out |
| `speech.rs` | the interface: `SpeechOutput::load(dir)`, `start(sampling)`, then `text(tokens, hidden, last)` and `next_audio()` |
| `ops.rs` | convolutions with a memory, attention over remembered keys and values |

- Files: `token2wav-gguf/` and `tts/MiniCPM-o-5_5-tts-F16.gguf` of `openbmb/MiniCPM-o-5_5-gguf`. The separate projector file
  is not needed: the TTS file contains the same matrices.
- The voice is the ready-made one of `prompt_cache.gguf`.
- Audio comes in pieces of about a second. Nothing is computed twice: every stage keeps what the next piece needs.
- Several speeches can share the models. The same seed gives the same speech.
- Missing, renamed, wrongly sized, cut-off and non-GGUF files, impossible settings, and input that does not fit give errors.

## Compared with the reference

Reference: OpenBMB's PyTorch code (`modeling_minicpmo.py`, `utils.py`, package `minicpmo-utils` 2.0.7), 32-bit, with the same
noise. "Relative" is the size of the difference divided by the size of the signal. Codes for the second half come from
`ref_audio_zh.wav` (150 codes) and `ref_audio_en.wav` (125 codes) through the reference's speech tokenizer.

| Stage | Difference |
| :--- | :--- |
| What the TTS model reads (embedding + projected hidden state) | 2.5e-8 relative |
| TTS hidden states / scores, 78 steps in 3 pieces of text | 3.9e-4 / 2.7e-4 relative; the same best code in 78 of 78 steps |
| the same with a 32-bit KV cache (`OCAK_CPU_KV_F32=1`) | 1.8e-6 / 1.2e-6 relative |
| Probabilities that codes are drawn from | at most 7.0e-4 (2.7e-6 with a 32-bit cache) |
| Encoder | 4 to 7e-7 relative |
| Mel frames, with the reference's encoder output | 3 to 5e-7 relative |
| Pitch, with the reference's mel frames | at most 0.002 Hz |
| Audio, with the reference's mel frames and pitch | 8e-6 and 1e-5 relative (102 and 100 dB) |
| Audio, codes to samples | 1e-3 and 5e-3 relative (58 and 46 dB) |

The last line is larger because the reference computes the pitch in 64 bits: the tiny difference in Hz adds up in the phase
of the source signal. It cannot be heard.

The numbers of the TTS model come from random hidden states. With those the model often stops before the last sentence, and
the reference's own codes do that too. With hidden states of zeros, Whisper base.en wrote down the whole text ("Hello, this
is a short test of the speech output. The weather is nice today.") for 5 of 5 seeds. MiniCPM-o 5.5 itself,
with its audio input, writes down a longer text without a mistake too. Nobody has listened to the audio yet.

To repeat it: `scripts/minicpmo_token2wav_reference.py` and `scripts/minicpmo_tts_reference.py` write the fixtures, then

```bash
OCAK_TEST_MINICPMO_SPEECH=<folder with tts/ and token2wav-gguf/> OCAK_TEST_MINICPMO_T2W=<fixture> \
  OCAK_TEST_MINICPMO_TTS=<fixture> OCAK_TEST_MINICPMO_WAV=out.wav \
  cargo test --release -p ocak-engine --lib -- --include-ignored --nocapture --test-threads 1 minicpmo
```

## Speed

Seconds of audio per second of computing, Ryzen 5 5500U (6 cores, 15 W), warm, runs of 3 to 6 s of audio. The laptop's clock
moves the results by about 15%.

| | |
| :--- | ---: |
| Codes to audio | 1.3 to 1.4 |
| TTS model, F16 (30 to 34 codes/s) | 1.2 to 1.35 |
| Text to audio | 0.6 to 0.7 |
| Text to audio, TTS layers and head as Q8_0 | 0.9 to 0.95 |
| First audio after the text | 1.4 to 1.9 s (Q8_0: 1.3 s) |

Peak memory of the test, with two speeches at the same time: 2.1 GB, including the mapped files.

- The flow matching takes about three quarters of codes to audio. Keeping its keys and values in place, in the layout of the
  kernel, instead of joining and copying them for every step: 1.1 -> 1.3.
- No effect: glibc's `mmap` and `trim` thresholds, 6 instead of 12 threads.
- The Q8_0 file was made for the measurement only. Whisper wrote down the same text for one seed; its numbers were not
  compared with the reference.

## Choices to know about

- 5 flow steps, because `prompt_cache.gguf` holds the state of 5. `config.json` names 10 (`s3_stream_n_timesteps`).
- The noise of the flow and of the source signal is random in the reference and not part of the files. Ours is fixed, so the
  same codes always give the same audio.
- Three codes of silence come before the first word (0.12 s), as in OpenBMB's apps. The eight silent mel frames that the
  PyTorch vocoder puts in front are left out.
- A piece of text gets at most 30 codes per token (75 to 500), as in the reference. When that limit ends a piece, its last code
  is still read; the reference skips it and leaves a gap in the positions.
- When the 4096 positions are full (about 2.5 minutes), the TTS model goes on without what was said before. The reference has no
  rule for this. A test covers the change of context, not how it sounds.

## What is missing

1. **The main model**: its text tokens and hidden states (2048 values, after the last norm), in pieces of about ten tokens.
   Real hidden states were never used, so how the speech sounds with them is open.
2. **The server**: `/v1/audio/speech` or audio in chat replies, stopping in the middle, a limit on speeches at the same time.
3. **Real time on a laptop**: a Q8_0 TTS file (check its numbers first), 8-bit matrices in the flow matching, or the GPU.
4. **Other voices**: needs the speaker model, the speech tokenizer and the state after a recording.
5. Full-duplex conversation.
