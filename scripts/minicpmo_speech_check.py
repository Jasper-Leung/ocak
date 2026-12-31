"""Longer texts for the speech output, and what a speech recognizer makes of the audio.

    python scripts/minicpmo_speech_check.py tokens TOKENIZER.json OUT.txt
    python scripts/minicpmo_speech_check.py words FOLDER...
    python scripts/minicpmo_speech_check.py sound REFERENCE.wav OTHER.wav...

`tokens` writes the input of the test `minicpmo::speech::tests::reads_longer_texts`, in pieces of ten tokens as the main
model sends them. `words` transcribes the audio that the test wrote and counts wrong words. `sound` compares spectrograms:
small differences in pitch shift the waves against each other, so that samples cannot be compared.
Needs torch, torchaudio, soundfile, transformers.
"""

import pathlib
import re
import sys

TEXTS = {
    "walk": "Last weekend we walked along the river to the old mill. The path was muddy after the rain, but the air was "
    "fresh and quiet. On the way back we stopped at a small bakery and bought warm bread, apple cake and two cups of tea.",
    "battery": "Before you change the battery, switch the device off and remove the cable. Open the cover on the back with a "
    "small screwdriver. Lift the old battery out carefully, put the new one in its place, and close the cover again.",
    "library": "The library opens at nine in the morning and closes at six in the evening. You can borrow up to five books at "
    "the same time and keep them for three weeks. If you need more time, call us or send a short message.",
}

what, *args = sys.argv[1:]
if what == "tokens":
    from transformers import PreTrainedTokenizerFast

    words = PreTrainedTokenizerFast(tokenizer_file=args[0])
    with open(args[1], "w") as f:
        for name, text in TEXTS.items():
            t = [str(i) for i in words.encode(text, add_special_tokens=False)]
            print(name, "|".join(" ".join(t[i : i + 10]) for i in range(0, len(t), 10)), file=f)
    sys.exit()

import soundfile
import torch
import torchaudio


def read(path, rate):
    x, r = soundfile.read(path, dtype="float32")
    return torchaudio.functional.resample(torch.from_numpy(x), r, rate)


def errors(a, b):
    """Fewest words to change, add or remove."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


if what == "words":
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    name = "openai/whisper-base.en"
    prepare = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name)
    digits = {"3": "three", "5": "five", "6": "six", "9": "nine"}

    def plain(s):
        return [digits.get(w, w) for w in re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).split()]

    for folder in args:
        wrong = total = right = files = 0
        for path in sorted(pathlib.Path(folder).glob("*.wav")):
            want = plain(TEXTS[path.stem.rsplit("-", 1)[0]])
            x = prepare(read(path, 16000).numpy(), sampling_rate=16000, return_tensors="pt").input_features
            got = prepare.batch_decode(model.generate(x), skip_special_tokens=True)[0]
            n = errors(want, plain(got))
            wrong, total, files, right = wrong + n, total + len(want), files + 1, right + (n == 0)
            if n:
                print(f"  {folder}/{path.name}: {n} wrong: {got.strip()}")
        print(f"{folder}: {right} of {files} without a mistake, {wrong} of {total} words wrong")
elif what == "sound":
    mel = torchaudio.transforms.MelSpectrogram(24000, 1024, hop_length=240, n_mels=80, power=1)
    of = lambda p: mel(read(p, 24000)).clamp(min=1e-4).log10() * 20
    want = of(args[0])
    loud = want > want.max() - 60
    for p in args[1:]:
        off = (of(p) - want).abs()
        print(f"{p}: {off[loud].mean():.3f} dB apart on average, {off[loud].quantile(0.99):.2f} dB for 99%")
else:
    sys.exit(__doc__)
