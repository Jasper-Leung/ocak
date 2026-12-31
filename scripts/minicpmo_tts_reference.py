"""Writes the numbers of the reference code for text -> speech codes, for the test
`minicpmo::tts::tests::matches_the_reference`: text in pieces with made-up hidden states, the conditions, and for every step
the hidden state, the logits, the probabilities that are drawn from, and the code (PyTorch, 32-bit floats).

    python scripts/minicpmo_tts_reference.py CODE TTS.gguf TOKENIZER.json TEXT OUT.gguf

CODE: a folder with a package `mcpm` made of the .py files of openbmb/MiniCPM-o-5_5 and an empty __init__.py (config.json
beside it). `|` in TEXT parts the pieces. Needs torch, transformers, pillow and gguf.
"""

import json
import pathlib
import sys

import gguf
import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

code, model, tokenizer, text, out = sys.argv[1:]
sys.path.insert(0, code)
from mcpm.configuration_minicpmo import MiniCPMTTSConfig  # noqa: E402
from mcpm.modeling_minicpmo import MiniCPMTTS  # noqa: E402
from mcpm.utils import TTSSamplingParams, TTSStreamingGenerator, build_half_duplex_tts_embeds, gen_logits  # noqa: E402

torch.manual_seed(7)
torch.set_grad_enabled(False)
config = MiniCPMTTSConfig(**json.loads((pathlib.Path(code) / "config.json").read_text())["tts_config"])
tts = MiniCPMTTS(config, audio_tokenizer=None).float().eval()


def rows_for_pairs_to_halves(w, heads):
    """Back from the order of the GGUF file, where the two parts of a rotated pair are neighbours."""
    return w.reshape(heads, -1, 2, w.shape[1]).transpose(1, 2).reshape(w.shape)


names = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
state = {}
for t in gguf.GGUFReader(model).tensors:
    w = torch.from_numpy(np.array(t.data)).float()
    part = t.name.split(".")
    if part[0] == "blk":
        if part[2] in ("attn_q", "attn_k"):
            w = rows_for_pairs_to_halves(w, config.num_attention_heads)
        state[f"model.layers.{part[1]}.{names[part[2]]}.weight"] = w
    elif t.name == "output_norm.weight":
        state["model.norm.weight"] = w
    elif t.name != "token_embd.weight":
        state[t.name] = w
own = tts.state_dict()
for k in [k for k in own if "parametrizations.weight.original0" in k]:
    # A weight-normed matrix: length and direction.
    w = state.pop(k.split(".parametrizations")[0] + ".weight")
    state[k], state[k.replace("original0", "original1")] = w.norm(dim=1, keepdim=True), w
missing, unexpected = tts.load_state_dict(state, strict=False)
print("missing:", missing, "unexpected:", unexpected)
assert not unexpected and all("embed_tokens" in m for m in missing)


class Main:
    """Stands in for the main model."""


main = Main()
main.tts = tts
words = PreTrainedTokenizerFast(tokenizer_file=tokenizer)
pieces = [words.encode(p, add_special_tokens=False) for p in text.split("|")]
hidden = [torch.randn(len(p), config.llm_dim) * 3 for p in pieces]
p = TTSSamplingParams()
warpers, processors = gen_logits(config.num_audio_tokens, p.top_p, p.top_k, p.repetition_penalty)
eos = torch.tensor([config.num_audio_tokens - 1])
generator = TTSStreamingGenerator(
    model=tts, temperature=p.temperature, eos_token=eos, logits_processors=processors, logits_warpers=warpers
)
seen = {"hidden": [], "logits": [], "probabilities": [], "codes": []}
tts.model.register_forward_hook(lambda m, a, o: seen["hidden"].append(o.last_hidden_state[0, -1].clone()))
tts.head_code[0].register_forward_hook(lambda m, a, o: seen["logits"].append(o[0, -1].clone()))
draw = torch.multinomial


def multinomial(x, num_samples):
    y = draw(x, num_samples)
    seen["probabilities"].append(x[0].clone())
    seen["codes"].append(int(y[0, 0]))
    return y


torch.multinomial = multinomial
w = gguf.GGUFWriter(out, "speech_fixture")
steps, spoken = [], []
for i, (tokens, h) in enumerate(zip(pieces, hidden)):
    x = build_half_duplex_tts_embeds(main, torch.tensor([tokens]), h[None])
    before = len(seen["codes"])
    for codes, _ in generator.generate_with_buffer(condition=x, text_finished=i + 1 == len(pieces)):
        spoken += codes[0].tolist()
    steps.append(len(seen["codes"]) - before)
    w.add_tensor(f"{i}.tokens", np.array(tokens, dtype=np.int32))
    w.add_tensor(f"{i}.hidden", h.contiguous().numpy())
    w.add_tensor(f"{i}.condition", generator.all_conditions[i][0].contiguous().numpy())
print("tokens per piece", [len(p) for p in pieces], "steps", steps, "codes", len(spoken))
w.add_tensor("steps", np.array(steps, dtype=np.int32))
w.add_tensor("codes", np.array(seen["codes"], dtype=np.int32))
w.add_tensor("spoken", np.array(spoken, dtype=np.int32))
for k in ("hidden", "logits", "probabilities"):
    w.add_tensor(k, torch.stack(seen[k]).numpy())
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
