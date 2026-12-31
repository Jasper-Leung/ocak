# Third-party code

Parts of Ocak are adapted from other projects. Release packages contain these notices too, together with the licences of
the included Rust crates.

## neutrino2-vulkan

The kernels for Neutrino-2's packed weights (`trellis_mm.comp`, `nf_mm.comp` and `packed_rot.comp` in
`crates/ocak-vk/shaders`, and `crates/ocak-cpu/src/packed.rs`) follow the file format and the shaders of
https://github.com/danslo/neutrino2-vulkan, and so does the draft head
(`crates/ocak-engine/src/neutrino/draft.rs`).

```text
MIT License

Copyright (c) 2026 Daniel Oliveira
Copyright (c) 2023-2026 The ggml authors (llama.cpp, which the patch modifies)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MiniCPM-o (speech output)

The speech output (`crates/ocak-engine/src/audio/minicpmo/`) follows `modeling_minicpmo.py` and `utils.py` of
https://huggingface.co/openbmb/MiniCPM-o-5_5 and the package `minicpmo-utils` (https://pypi.org/project/minicpmo-utils/), both
Copyright 2026 The OpenBMB Team, under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

## llama.cpp (text to speech, text encoders, decision models)

The Kokoro text-to-speech model (`crates/ocak-engine/src/audio/kokoro.rs`) and the text functions of `tts` templates
(`crates/ocak-tok/src/tts.rs`), the text encoders (`crates/ocak-engine/src/text_encoder.rs`) and their tokenizers
(`crates/ocak-tok/src/encoder_vocab.rs`) and the decision prompts (`crates/ocak-engine/src/decision.rs`) follow the implementation in https://github.com/ggml-org/llama.cpp.

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
