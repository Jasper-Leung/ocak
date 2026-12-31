//! Speech codes to audio, piece by piece: `encoder`, `flow`, then `vocoder`.

use super::encoder::{self, Encoder};
use super::flow::{self, Ends, Flow};
use super::vocoder::{self, Vocoder};
use super::{bad, AHEAD, CODES, MELS};
use crate::audio::conformer::f32s;
use crate::audio::conv::Grid;
use crate::audio::kokoro::Noise;
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use std::path::Path;
use std::sync::Arc;

/// Codes turned into sound together: a second.
const PIECE: usize = 25;
/// Codes with which `push_early` starts.
const EARLY: usize = 10;
/// Codes of silence in front of the first word, as the model was trained.
const SILENCE: [u32; 3] = [4218; 3];
/// Longest voice recording in frames, and most steps, that a file may ask for.
const MAX_PROMPT: usize = 3000;
const MAX_STEPS: usize = 16;

/// The state after the voice's recording, where every speech starts.
#[derive(Clone)]
struct State {
    encoder: encoder::State,
    flow: flow::State,
}

pub struct Token2Wav {
    ends: Ends,
    encoder: Encoder,
    flow: Flow,
    vocoder: Vocoder,
    voice: Vec<f32>,
    start: State,
    /// `[mel][frame]`: every piece starts from the part at the place where its frames are in the caches.
    noise: Grid,
}

fn open(dir: &Path, name: &str) -> Result<GgufFile, EngineError> {
    let path = dir.join(name);
    GgufFile::open(&path).map_err(|e| EngineError::Gguf(format!("{}: {e}", path.display())))
}

impl Token2Wav {
    /// From the folder with `encoder.gguf`, `flow_extra.gguf`, `flow_matching.gguf`, `causal_hift.gguf` and
    /// `prompt_cache.gguf` (the voice).
    pub fn load(dir: &Path) -> Result<Self, EngineError> {
        Self::load_as(dir, false)
    }

    /// `int8`: the matrices of the flow matching in 8 bits, made from the same files. Faster, but not as exact.
    pub fn load_as(dir: &Path, int8: bool) -> Result<Self, EngineError> {
        let g = open(dir, "prompt_cache.gguf")?;
        if g.architecture() != Some("t2w_prompt_cache") {
            return Err(bad("this is not the file of a voice"));
        }
        let name = |n: &str| format!("prompt_cache.{n}");
        let shape = g
            .tensor(&name("estimator_att_cache"))
            .map(|t| t.ne)
            .ok_or_else(|| bad("the voice has no estimator_att_cache"))?;
        let per_step = flow::State::sizes(1, 1).1 / 2 / shape[0].max(1) as usize;
        let (prompt, steps) = (shape[1] as usize, shape[2] as usize / per_step.max(1));
        if !(2..=MAX_PROMPT).contains(&prompt) || prompt % 2 != 0 || !(1..=MAX_STEPS).contains(&steps) {
            return Err(bad(format!("a voice of {prompt} frames and {steps} steps is not supported")));
        }
        let read = |n: &str, len: usize| {
            let v = f32s(&g, &name(n), len)?;
            if v.iter().all(|v| v.is_finite()) {
                Ok(v)
            } else {
                Err(bad(format!("the voice's {n} has values that are not numbers")))
            }
        };
        // The voice is the largest of the files: errors in the others come first.
        let ends = Ends::load(&open(dir, "flow_extra.gguf")?)?;
        let vocoder = Vocoder::load(&open(dir, "causal_hift.gguf")?)?;
        let encoder = Encoder::load(&open(dir, "encoder.gguf")?, prompt, PIECE + AHEAD)?;
        let flow = Flow::load(&open(dir, "flow_matching.gguf")?, steps, prompt, int8)?;
        let voice = ends.voice(&read("spk_cb", flow::VOICE)?);
        let start = State {
            encoder: {
                let (cnn, att) = encoder::State::sizes(prompt);
                encoder::State::from_file(&read("conformer_cnn_cache", cnn)?, &read("conformer_att_cache", att)?, prompt)
            },
            flow: {
                let (cnn, att) = flow::State::sizes(steps, prompt);
                flow::State::from_file(
                    &read("estimator_cnn_cache", cnn)?,
                    &read("estimator_att_cache", att)?,
                    steps,
                    prompt,
                )
            },
        };
        let mut noise = Grid::new(MELS, prompt + 100 + 2 * (PIECE + AHEAD));
        let mut r = Noise::new(0);
        noise.x.iter_mut().for_each(|v| *v = r.next());
        Ok(Self {
            ends,
            encoder,
            flow,
            vocoder,
            voice,
            start,
            noise,
        })
    }

    /// The frames `[mel][frame]` of these codes; the last three only help, unless they are the `last` ones.
    fn mel(&self, codes: &[u32], last: bool, s: &mut State) -> Grid {
        let x = self.encoder.run(&self.ends.embed(codes), last, &mut s.encoder);
        let outline = self.ends.outline(&x);
        let at = s.flow.len();
        let noise = super::ops::part(&self.noise, at, at + outline.len);
        self.flow.run(noise, &outline, &self.voice, &mut s.flow)
    }
}

/// One speech.
pub struct Token2WavStream {
    model: Arc<Token2Wav>,
    waiting: Vec<u32>,
    state: State,
    vocoder: vocoder::State,
    ended: bool,
}

impl Token2WavStream {
    pub fn new(model: Arc<Token2Wav>) -> Self {
        Self {
            waiting: SILENCE.to_vec(),
            state: model.start.clone(),
            vocoder: vocoder::State::default(),
            ended: false,
            model,
        }
    }

    /// Takes the next codes and gives the sound that is complete, 24 kHz mono: a second for every 25 codes, a little less at
    /// the start, where three more codes and eight frames have to come first.
    pub fn push(&mut self, codes: &[u32]) -> Result<Vec<f32>, EngineError> {
        if self.ended {
            return Err(bad("this speech has ended"));
        }
        if let Some(c) = codes.iter().find(|c| **c >= CODES) {
            return Err(bad(format!("there is no speech code {c}")));
        }
        self.waiting.extend_from_slice(codes);
        let mut out = Vec::new();
        while self.waiting.len() >= PIECE + AHEAD {
            let piece: Vec<u32> = self.waiting[..PIECE + AHEAD].to_vec();
            self.waiting.drain(..PIECE);
            out.extend(self.piece(&piece, false)?);
        }
        Ok(out)
    }

    /// The sound of what is there, though the usual amount has not come together: for a start without a wait. Needs at least
    /// ten codes, the three of silence at the start included.
    pub fn push_early(&mut self) -> Result<Vec<f32>, EngineError> {
        if self.ended || self.waiting.len() < EARLY {
            return Ok(Vec::new());
        }
        let piece: Vec<u32> = self.waiting[..self.waiting.len().min(PIECE + AHEAD)].to_vec();
        self.waiting.drain(..piece.len() - AHEAD);
        self.piece(&piece, false)
    }

    /// The rest of the sound. Nothing can follow.
    pub fn finish(&mut self) -> Result<Vec<f32>, EngineError> {
        if self.ended {
            return Ok(Vec::new());
        }
        // At least three codes: those that the last piece only looked at.
        let rest = std::mem::take(&mut self.waiting);
        self.piece(&rest, true)
    }

    fn piece(&mut self, codes: &[u32], last: bool) -> Result<Vec<f32>, EngineError> {
        // After an error the state is of no use.
        self.ended = true;
        let mel = self.model.mel(codes, last, &mut self.state);
        let out = self.model.vocoder.run(&mel, last, &mut self.vocoder)?;
        self.ended = last;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::minicpmo::vocoder::Hiss;
    use std::time::Instant;

    /// Largest difference, and the share of the difference in the whole (0: equal).
    fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let max = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let (d, s) = a.iter().zip(b).fold((0f64, 0f64), |(d, s), (a, b)| {
            (d + ((a - b) as f64).powi(2), s + (*b as f64).powi(2))
        });
        (max, (d / s.max(1e-30)).sqrt() as f32)
    }

    /// Damaged copies of the files give errors: `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files>`, or the usual place.
    #[cfg(unix)]
    #[test]
    fn broken_files_give_errors() {
        let dir = std::env::var("OCAK_TEST_MINICPMO_SPEECH")
            .unwrap_or_else(|_| format!("{}/models/minicpmo-speech/gguf", std::env::var("HOME").unwrap_or_default()));
        let dir = Path::new(&dir).join("token2wav-gguf");
        assert!(Token2Wav::load(Path::new("/nonexistent")).is_err());
        if !dir.join("prompt_cache.gguf").exists() {
            eprintln!("skipped: no {}", dir.display());
            return;
        }
        let names = ["prompt_cache", "flow_extra", "encoder", "flow_matching", "causal_hift"];
        let tmp = std::env::temp_dir().join(format!("ocak-token2wav-{}", std::process::id()));
        let link = |broken: usize, change: &dyn Fn(&mut Vec<u8>)| {
            let _ = std::fs::remove_dir_all(&tmp);
            std::fs::create_dir_all(&tmp).unwrap();
            for (i, n) in names.iter().enumerate() {
                let (from, to) = (dir.join(format!("{n}.gguf")), tmp.join(format!("{n}.gguf")));
                if i == broken {
                    // Only the header and the start of the data: what is missing has to be noticed too.
                    use std::io::Read;
                    let mut b = Vec::new();
                    std::fs::File::open(&from).unwrap().take(200_000).read_to_end(&mut b).unwrap();
                    change(&mut b);
                    let f = std::fs::File::create(&to).unwrap();
                    std::io::Write::write_all(&mut &f, &b).unwrap();
                    // The rest reads as zeros and takes no room.
                    f.set_len(std::fs::metadata(&from).unwrap().len()).unwrap();
                } else {
                    std::os::unix::fs::symlink(&from, &to).unwrap();
                }
            }
            let error = Token2Wav::load(&tmp).err();
            assert_eq!(Token2Wav::load_as(&tmp, true).is_err(), error.is_some());
            error
        };
        let swap = |b: &mut Vec<u8>, a: &str, z: &str| {
            assert_eq!(a.len(), z.len());
            let at = b.windows(a.len()).position(|w| w == a.as_bytes()).unwrap();
            b[at..at + a.len()].copy_from_slice(z.as_bytes());
        };
        // A tensor with another name, and another kind of file.
        let tensors = [
            "prompt_cache.spk_cb",
            "input_embedding.weight",
            "encoders.0.norm_mha.weight",
            "estimator.in_proj.weight",
            "conv_pre.weight",
        ];
        for (i, t) in tensors.iter().enumerate() {
            let e = link(i, &|b| swap(b, t, &"x".repeat(t.len()))).expect(t);
            println!("{e}");
        }
        for (i, a) in [
            "t2w_prompt_cache",
            "flow_extra",
            "upsample_encoder_v2",
            "flow_matching",
            "causal_hift",
        ]
        .iter()
        .enumerate()
        {
            assert!(link(i, &|b| swap(b, a, &"y".repeat(a.len()))).is_some(), "{a}");
        }
        // The first size of a tensor.
        for (i, t) in tensors.iter().enumerate() {
            for size in [0u64, 1, 7, 1 << 40, u64::MAX] {
                let e = link(i, &|b| {
                    let at = b.windows(t.len()).position(|w| w == t.as_bytes()).unwrap() + t.len() + 4;
                    b[at..at + 8].copy_from_slice(&size.to_le_bytes());
                });
                assert!(e.is_some(), "{t} {size}");
            }
        }
        // Not GGUF at all, and cut off.
        for i in 0..names.len() {
            assert!(link(i, &|b| b[0] = 0).is_some());
            std::fs::write(tmp.join(format!("{}.gguf", names[i])), b"GGUF").unwrap();
            assert!(Token2Wav::load(&tmp).is_err());
        }
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Every stage against numbers of the PyTorch code (scripts/minicpmo_token2wav_reference.py):
    /// `OCAK_TEST_MINICPMO_SPEECH=<folder of the GGUF files> OCAK_TEST_MINICPMO_T2W=<fixture.gguf>`.
    #[test]
    #[ignore]
    fn matches_the_reference() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let f = GgufFile::open(var("OCAK_TEST_MINICPMO_T2W")).unwrap();
        let get = |n: &str| f.try_tensor_to_f32(f.tensor(n).unwrap()).unwrap();
        let t = Instant::now();
        let int8 = std::env::var_os("OCAK_TEST_MINICPMO_INT8").is_some();
        let dir = Path::new(&var("OCAK_TEST_MINICPMO_SPEECH")).join("token2wav-gguf");
        let mut m = Token2Wav::load_as(&dir, int8).unwrap();
        println!("loaded in {:.2} s", t.elapsed().as_secs_f32());
        // Other noise gives other audio that is just as good: how far apart the two are is a measure for other changes.
        let own_noise = std::env::var_os("OCAK_TEST_MINICPMO_OWN_NOISE").is_some();
        if !own_noise {
            m.noise.x = get("flow_noise");
        }
        let codes: Vec<u32> = f
            .tensor_data(f.tensor("codes").unwrap())
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let hiss = Hiss::Table(Arc::new(get("source_noise")));

        // Each stage on the reference's input to it; the vocoder has its own test.
        let mut codes_left: Vec<u32> = SILENCE.iter().chain(&codes).copied().collect();
        let mut s = m.start.clone();
        let pieces = f.get_u64("pieces").unwrap() as usize;
        for i in 0..pieces {
            let last = i + 1 == pieces;
            let piece = codes_left[..codes_left.len().min(PIECE + AHEAD)].to_vec();
            codes_left.drain(..PIECE.min(piece.len()));
            let outline = m.ends.outline(&m.encoder.run(&m.ends.embed(&piece), last, &mut s.encoder));
            let want = get(&format!("{i}.outline"));
            let a = compare(&outline.x, &want);
            let at = s.flow.len();
            let noise = super::super::ops::part(&m.noise, at, at + outline.len);
            let theirs = Grid { x: want, ..outline };
            let mel = m.flow.run(noise, &theirs, &m.voice, &mut s.flow);
            let b = compare(&mel.x, &get(&format!("{i}.mel")));
            println!(
                "piece {i}: outline max {:.1e} rel {:.1e}; mel max {:.1e} rel {:.1e}",
                a.0, a.1, b.0, b.1
            );
            assert!(a.1 < 1e-4 && (own_noise || b.1 < if int8 { 0.1 } else { 1e-3 }));
        }

        // Everything in a row, as a listener gets it.
        let want: Vec<f32> = (0..pieces).flat_map(|i| get(&format!("{i}.pcm"))).collect();
        let mut stream = Token2WavStream::new(Arc::new(m));
        stream.vocoder.noise = hiss;
        let t = Instant::now();
        let mut got = Vec::new();
        for c in codes.chunks(7) {
            got.extend(stream.push(c).unwrap());
        }
        got.extend(stream.finish().unwrap());
        let (took, long) = (t.elapsed().as_secs_f32(), got.len() as f32 / 24000.0);
        let (max, rel) = compare(&got, &want);
        if let Ok(p) = std::env::var("OCAK_TEST_MINICPMO_WAV") {
            std::fs::write(format!("{p}.reference.wav"), crate::audio::tts::wav(&want)).unwrap();
            std::fs::write(p, crate::audio::tts::wav(&got)).unwrap();
        }
        println!("speech max {max:.1e} rel {rel:.1e} (SNR {:.0} dB)", -20.0 * rel.log10());
        println!("{long:.2} s of audio in {took:.2} s: {:.2} s per second of computing", long / took);
        assert!(rel < 0.01 || int8 || own_noise);
        assert!(stream.push(&[1]).is_err() && stream.finish().unwrap().is_empty());
    }
}
