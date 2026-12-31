#!/usr/bin/env python3
"""Reference values for the MiniCPM-o 5.5 audio input (`audio/minicpmo/listen.rs`), from PyTorch.

    minicpmo_audio_reference.py MiniCPM-o-5_5-audio-F16.gguf OUT clip.wav ...

Runs Transformers' WhisperFeatureExtractor and WhisperEncoder layers with the weights of the GGUF file, the chunk mask and the
projector of OpenBMB's modeling_minicpmo.py (`get_audio_embedding` with `audio_chunk_length` 1.0). For clip N it writes
OUT/N.pcm (16 kHz mono) and OUT/N.emb, both raw f32. Needs torch, transformers, gguf, soundfile; the clips must be 16 kHz.
"""
import math
import os
import sys

import numpy as np
import soundfile
import torch
from gguf import GGUFReader
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

model, out, clips = sys.argv[1], sys.argv[2], sys.argv[3:]
r = GGUFReader(model)
w = {t.name: torch.from_numpy(np.array(t.data, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)])) for t in r.tensors}
cfg = WhisperConfig(
    d_model=1024, encoder_layers=24, encoder_attention_heads=16, encoder_ffn_dim=4096, num_mel_bins=80, max_source_positions=1500
)
cfg._attn_implementation = "eager"
enc = WhisperEncoder(cfg).eval()
names = {
    "attn_ln": "self_attn_layer_norm", "attn.query": "self_attn.q_proj", "attn.key": "self_attn.k_proj",
    "attn.value": "self_attn.v_proj", "attn.out": "self_attn.out_proj", "mlp_ln": "final_layer_norm", "mlp.0": "fc1", "mlp.2": "fc2",
}
sd = {"embed_positions.weight": w["encoder.positional_embedding"]}
for a, b in (("conv1", "conv1"), ("conv2", "conv2"), ("ln_post", "layer_norm")):
    sd[f"{b}.weight"], sd[f"{b}.bias"] = w[f"encoder.{a}.weight"], w[f"encoder.{a}.bias"].flatten()
for i in range(24):
    for a, b in names.items():
        for s in ("weight", "bias"):
            if f"encoder.blocks.{i}.{a}.{s}" in w:
                sd[f"layers.{i}.{b}.{s}"] = w[f"encoder.blocks.{i}.{a}.{s}"]
enc.load_state_dict(sd)
fe = WhisperFeatureExtractor(feature_size=80)
os.makedirs(out, exist_ok=True)


@torch.inference_mode()
def embed(x):
    f = fe(x, sampling_rate=16000, return_attention_mask=True, padding="max_length", return_tensors="pt")
    mel = f["input_features"][:, :, : int(f["attention_mask"].sum())]
    h = torch.nn.functional.gelu(enc.conv1(mel))
    h = torch.nn.functional.gelu(enc.conv2(h)).permute(0, 2, 1)
    n = h.shape[1]
    h = h + enc.embed_positions.weight[:n]
    ends = (torch.arange(n) // 50 + 1) * 50
    mask = torch.where(torch.arange(n)[None] < ends[:, None], 0.0, float("-inf"))[None, None]
    for layer in enc.layers:
        h = layer(h, mask)
        h = h[0] if isinstance(h, tuple) else h
    h = enc.layer_norm(h)
    p = "audio_projector.linear"
    h = torch.nn.functional.linear(h, w[p + "1.weight"], w[p + "1.bias"]).relu()
    h = torch.nn.functional.linear(h, w[p + "2.weight"], w[p + "2.bias"])
    return torch.nn.functional.avg_pool1d(h.transpose(1, 2), 5, 5).transpose(1, 2)[0].numpy()


for i, c in enumerate(clips):
    x, rate = soundfile.read(c, dtype="float32")
    assert rate == 16000 and x.ndim == 1, c
    e = np.concatenate([embed(x[o : o + 480000]) for o in range(0, len(x), 480000)])
    assert len(e) == math.floor(((math.ceil(len(x) / 160) - 1) // 2 + 1) / 5)
    x.astype("<f4").tofile(f"{out}/{i}.pcm")
    e.astype("<f4").tofile(f"{out}/{i}.emb")
    print(i, c, len(x) / 16000, e.shape, float(np.abs(e).mean()))
