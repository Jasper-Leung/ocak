"""Writes the numbers of the reference code for speech codes -> audio, stage by stage, for the test
`minicpmo::token2wav::tests::matches_the_reference`: the codes of a WAV file from the speech tokenizer, the noise, and for
each piece the encoder's outline, the mel frames and the samples (PyTorch, 32-bit floats).

    python scripts/minicpmo_token2wav_reference.py SRC ASSETS VOICE WAV SECONDS OUT.gguf

SRC: the unpacked `src` folder of the PyPI package minicpmo-utils (2.0.7). ASSETS: the folder token2wav_causal_vocoder of
openbmb/MiniCPM-o-5_5. VOICE: prompt_cache.gguf. Needs torch, torchaudio, onnx, hyperpyyaml, soundfile and gguf.
"""

import pathlib
import sys

import gguf
import numpy as np
import soundfile
import torch
import torchaudio

src, assets, voice, wav, seconds, out = sys.argv[1:]
sys.path.insert(0, src)
import s3tokenizer  # noqa: E402
from stepaudio2.causal_vocoder.bounded_vocoder import BoundedVocoder  # noqa: E402
from stepaudio2.token2wav import Token2wav, _load_config, load_causal_vocoder  # noqa: E402

STEPS, PROMPT, SILENCE = 5, 302, 4218
assets = pathlib.Path(assets)
torch.manual_seed(1234)
w = gguf.GGUFWriter(out, "speech_fixture")

x, rate = soundfile.read(wav, dtype="float32", always_2d=True)
x = torchaudio.functional.resample(torch.from_numpy(x[:, 0].copy()), rate, 16000)[: int(16000 * float(seconds))]
tokenizer = s3tokenizer.load_model(str(assets / "speech_tokenizer_v2_25hz.onnx")).eval()
with torch.inference_mode():
    codes, n = tokenizer.quantize(*s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(x)]))
codes = codes[0, : int(n[0])].tolist()
del tokenizer
w.add_tensor("codes", np.array(codes, dtype=np.int32))

flow = _load_config(assets / "flow.yaml")["flow"].float().eval()
flow.load_state_dict(torch.load(assets / "flow.pt", map_location="cpu", weights_only=True), strict=True)
hift, _, _ = load_causal_vocoder(assets, torch.device("cpu"))
t = {t.name.split(".")[1]: torch.from_numpy(np.array(t.data)) for t in gguf.GGUFReader(voice).tensors}
model = object.__new__(Token2wav)
model.flow = flow
cnn = t["estimator_cnn_cache"].reshape(2, STEPS, 16, 2, 1024).permute(1, 2, 0, 4, 3)
att = t["estimator_att_cache"].reshape(2, STEPS, 16, 8, PROMPT, 128).permute(1, 2, 0, 3, 4, 5)
model.stream_cache = {
    "conformer_cnn_cache": t["conformer_cnn_cache"].reshape(1, 6, 512).transpose(1, 2).contiguous(),
    "conformer_att_cache": t["conformer_att_cache"].reshape(10, 1, 8, PROMPT, 128).clone(),
    "estimator_cnn_cache": cnn.contiguous(),
    "estimator_att_cache": att.contiguous(),
}
speaker = t["spk_cb"].reshape(1, 192)
vocoder = BoundedVocoder(hift)

left = [SILENCE] * 3 + codes
w.add_tensor("flow_noise", flow.decoder.rand_noise[0, :, : PROMPT + 100 + 56].contiguous().numpy())
hiss = torch.rand(1, (len(left) * 2 + 20) * 480, 9)
hift.m_source.l_sin_gen.sine_waves = hiss
w.add_tensor("source_noise", hiss[0].numpy())

seen = {}
flow.encoder_proj.register_forward_hook(lambda m, i, o: seen.__setitem__("outline", o[0].T.contiguous()))
pitch, source = [], vocoder._source
vocoder._source = lambda f0, at: (pitch.append(f0[0].clone()), source(f0, at))[1]
pieces, last, audio = 0, False, []
with torch.inference_mode():
    while not last:
        last = len(left) < 28
        mel, model.stream_cache = flow.inference_chunk(
            torch.tensor([left[:28]]), speaker, model.stream_cache, last, STEPS
        )
        model._trim_estimator_cache(PROMPT)
        model._trim_conformer_cache(PROMPT)
        pcm = vocoder.stream(mel, finalize=last)[0].contiguous().numpy()
        w.add_tensor(f"{pieces}.outline", seen["outline"].numpy())
        w.add_tensor(f"{pieces}.mel", mel[0].contiguous().numpy())
        w.add_tensor(f"{pieces}.pcm", pcm)
        audio.append(pcm)
        pieces += 1
        left = left[25:]
w.add_tensor("f0", torch.cat(pitch).numpy())
w.add_uint32("pieces", pieces)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
soundfile.write(out + ".wav", np.concatenate(audio), 24000)
print(len(codes), "codes,", pieces, "pieces")
