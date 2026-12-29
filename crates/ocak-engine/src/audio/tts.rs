//! Text to speech: cuts a text into parts, and speaks them with `kokoro`.

use super::kokoro::{KokoroEngine, SAMPLE_RATE};
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use std::path::{Path, PathBuf};

/// Characters spoken in one go: long enough for natural sentences, short enough to hear the first one soon.
const PART: usize = 400;
/// Longest first part when it should be heard soon.
const QUICK: usize = 200;

/// The file with the voices next to a speech model: a Kokoro `mmproj*.gguf` in its folder.
pub fn find_voices(model: &Path) -> Option<PathBuf> {
    let mut found: Vec<_> = std::fs::read_dir(model.parent()?).ok()?.flatten().map(|e| e.path()).collect();
    found.sort();
    found.into_iter().find(|p| {
        let named = p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"));
        named && GgufFile::open(p).is_ok_and(|g| g.get_str("clip.gen.audio.projector_type") == Some("kokoro"))
    })
}

/// The voices of a speech model (using `voices` when given, else the companion `mmproj*.gguf`), the default first,
/// reading only the GGUF header without loading weights.
pub fn list_voices_for(model: &Path, voices: Option<&Path>) -> Result<Vec<String>, EngineError> {
    let found = match voices {
        Some(v) => v.to_path_buf(),
        None => find_voices(model)
            .ok_or_else(|| EngineError::Unsupported("this speech model needs its mmproj file (the voices) in the same folder".into()))?,
    };
    let g = GgufFile::open(&found).map_err(|e| EngineError::Gguf(e.to_string()))?;
    let default = g.get_str("clip.gen.audio.default_voice");
    let mut names: Vec<String> = g
        .tensors
        .iter()
        .filter_map(|t| t.name.strip_prefix("voice.").map(str::to_string))
        .collect();
    names.sort_by_key(|n| Some(n.as_str()) != default);
    Ok(names)
}

/// The voices of a speech model, the default first, without loading it.
pub fn list_voices(model: &Path) -> Vec<String> {
    list_voices_for(model, None).unwrap_or_default()
}

/// A loaded text-to-speech model.
pub struct TtsEngine(KokoroEngine);

impl TtsEngine {
    pub const SAMPLE_RATE: u32 = SAMPLE_RATE;

    pub fn load(model: &Path, voices: Option<&Path>) -> Result<Self, EngineError> {
        let found = match voices {
            Some(v) => v.to_path_buf(),
            None => find_voices(model).ok_or_else(|| {
                EngineError::Unsupported("this speech model needs its mmproj file (the voices) in the same folder".into())
            })?,
        };
        Ok(Self(KokoroEngine::load(model, &found)?))
    }

    pub fn voices(&self) -> &[String] {
        self.0.voices()
    }

    pub fn default_voice(&self) -> &str {
        self.0.default_voice()
    }

    /// The model's name of a voice: `af_heart`, or without the language (`heart`, and so OpenAI's `alloy`, `nova` ..).
    pub fn find_voice(&self, name: &str) -> Option<&str> {
        let name = name.trim().to_ascii_lowercase();
        let voices = || self.voices().iter().map(|v| v.as_str());
        voices()
            .find(|v| *v == name)
            .or_else(|| voices().find(|v| v.split_once('_').is_some_and(|(_, n)| n == name)))
    }

    /// Speaks phonemes in the model's own symbols, like `speak`.
    pub fn speak_phonemes(&self, phonemes: &str, voice: &str, speed: f32, each: impl FnMut(Vec<f32>) -> bool) -> Result<(), EngineError> {
        self.0.speak_phonemes(phonemes, voice, speed, each).map(|_| ())
    }

    /// Speaks a text as 24 kHz mono. `each` gets the audio part by part and says whether to go on. `quick`: a short first
    /// part, for a listener who waits for it.
    pub fn speak(
        &mut self,
        text: &str,
        voice: &str,
        speed: f32,
        quick: bool,
        mut each: impl FnMut(Vec<f32>) -> bool,
    ) -> Result<(), EngineError> {
        let mut parts = parts(text, PART);
        if quick {
            split_first(&mut parts);
        }
        for part in parts {
            let phonemes = self.0.phonemes(&part, voice)?;
            if !self.0.speak_phonemes(&phonemes, voice, speed, &mut each)? {
                break;
            }
        }
        Ok(())
    }
}

/// Cuts a text at empty lines, and longer parts after sentences.
fn parts(text: &str, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut paragraph: Vec<&str> = Vec::new();
    for line in text.lines().chain([""]) {
        if !line.trim().is_empty() {
            paragraph.extend(line.split_whitespace());
            continue;
        }
        let mut words = std::mem::take(&mut paragraph);
        while !words.is_empty() {
            // As many words as fit, then back to the last sentence end, or else a comma.
            let mut size = 0;
            let fit = words
                .iter()
                .take_while(|w| {
                    size += w.chars().count() + 1;
                    size <= max
                })
                .count()
                .max(1);
            let n = if fit == words.len() {
                fit
            } else {
                (1..=fit)
                    .rev()
                    .find(|i| ends_sentence(words[i - 1], words[*i]))
                    .or_else(|| (1..=fit).rev().find(|i| words[i - 1].ends_with([',', ';', ':', '—'])))
                    .unwrap_or(fit)
            };
            let rest = words.split_off(n);
            // Text without spaces (or one endless word) is cut anywhere.
            let part: Vec<char> = words.join(" ").chars().collect();
            out.extend(part.chunks(max).map(|c| c.iter().collect::<String>()));
            words = rest;
        }
    }
    out
}

/// Cuts the first part after its first sentences, when they are short.
fn split_first(parts: &mut Vec<String>) {
    let Some(first) = parts.first() else { return };
    let words: Vec<&str> = first.split(' ').collect();
    let mut size = 0;
    let cut = (1..words.len()).find(|i| {
        size += words[i - 1].chars().count() + 1;
        size >= 30 && ends_sentence(words[i - 1], words[*i])
    });
    if let Some(n) = cut.filter(|_| size <= QUICK) {
        let (a, b) = (words[..n].join(" "), words[n..].join(" "));
        parts.splice(..1, [a, b]);
    }
}

/// Whether a sentence ends between two words. Not after short words with a dot: those can be abbreviations (`Dr. Smith`).
fn ends_sentence(word: &str, next: &str) -> bool {
    let word = word.trim_end_matches(['"', '”', '\'', '’', ')', ']']);
    if next.chars().next().is_some_and(char::is_lowercase) {
        return false;
    }
    match word.strip_suffix('.') {
        Some(w) => !w.contains('.') && w.trim_start_matches(|c: char| !c.is_alphanumeric()).chars().count() > 3,
        None => word.ends_with(['!', '?', '…', '。', '！', '？']),
    }
}

/// Samples as 16-bit little-endian PCM.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

/// The header of a 16-bit mono WAV file. `samples`: None when the length is not known yet (a stream).
pub fn wav_header(samples: Option<usize>) -> [u8; 44] {
    let bytes = samples.map_or(u32::MAX - 36, |n| (n * 2).min(u32::MAX as usize - 36) as u32);
    let mut h = [0u8; 44];
    let mut at = 0;
    let mut put = |b: &[u8]| {
        h[at..at + b.len()].copy_from_slice(b);
        at += b.len();
    };
    put(b"RIFF");
    put(&(bytes + 36).to_le_bytes());
    put(b"WAVEfmt ");
    put(&16u32.to_le_bytes());
    put(&1u16.to_le_bytes());
    put(&1u16.to_le_bytes());
    put(&SAMPLE_RATE.to_le_bytes());
    put(&(SAMPLE_RATE * 2).to_le_bytes());
    put(&2u16.to_le_bytes());
    put(&16u16.to_le_bytes());
    put(b"data");
    put(&bytes.to_le_bytes());
    h
}

/// A WAV file.
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let mut out = wav_header(Some(samples.len())).to_vec();
    out.extend(pcm16(samples));
    out
}

/// MP3, 96 kbit/s mono: hard to tell from the WAV for speech, a quarter of its size.
pub struct Mp3(chelys_mp3::Encoder);

impl Mp3 {
    fn encoder(tag: bool) -> chelys_mp3::Encoder {
        let config = chelys_mp3::Config::new(SAMPLE_RATE, chelys_mp3::ChannelMode::Mono, chelys_mp3::Rate::Constant { kbps: 96 });
        chelys_mp3::Encoder::new(config.info_tag(tag)).expect("24 kHz mono at 96 kbit/s is a valid MP3")
    }

    /// An MP3 that is sent while it is made.
    pub fn stream() -> Self {
        Self(Self::encoder(false))
    }

    /// The bytes that are ready after these samples; the encoder holds some back.
    pub fn push(&mut self, samples: &[f32]) -> Vec<u8> {
        let clean: Vec<f32> = samples
            .iter()
            .map(|v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
            .collect();
        let mut out = Vec::new();
        self.0.encode_interleaved(&clean, &mut out).expect("the samples are finite");
        out
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        self.0.finish(&mut out);
        out
    }

    /// A whole file, with the tag that gives players its exact length.
    pub fn file(samples: &[f32]) -> Vec<u8> {
        let mut mp3 = Self(Self::encoder(true));
        let mut out = mp3.push(samples);
        if let Some(tag) = mp3.0.finish(&mut out).info_tag {
            out[..tag.len()].copy_from_slice(&tag);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp3_decodes_to_the_same_sound() {
        let tone: Vec<f32> = (0..SAMPLE_RATE).map(|i| (i as f32 * 0.115).sin() * 0.5).collect();
        let mut mp3 = Mp3::stream();
        let mut streamed: Vec<u8> = tone.chunks(1000).flat_map(|c| mp3.push(c)).collect();
        streamed.extend(mp3.finish());
        for (what, file) in [("stream", streamed), ("file", Mp3::file(&tone))] {
            // The tone at 440 Hz, read back at 16 kHz.
            let pcm = crate::audio::decode::decode_audio_mono_16k(&file).unwrap();
            assert!((15_900..18_000).contains(&pcm.len()), "{what}: {} samples", pcm.len());
            let mid = &pcm[4000..12_000];
            let loud = (mid.iter().map(|v| v * v).sum::<f32>() / mid.len() as f32).sqrt();
            let turns = mid.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
            assert!(
                (loud - 0.3535).abs() < 0.01 && (218..=222).contains(&turns),
                "{what}: {loud} {turns}"
            );
        }
        let mut odd = Mp3::stream();
        odd.push(&[f32::NAN, f32::INFINITY, 1e9, 0.0]);
        assert!(!odd.finish().is_empty() && !Mp3::file(&[]).is_empty());
    }

    #[test]
    fn texts_are_cut_after_sentences() {
        let t = "One line\nof a paragraph.\n\nThe second. It was Dr. Smith who came, and\nthen left again. Good.";
        assert_eq!(
            parts(t, 400),
            [
                "One line of a paragraph.",
                "The second. It was Dr. Smith who came, and then left again. Good."
            ]
        );
        assert_eq!(
            parts(t, 40),
            [
                "One line of a paragraph.",
                "The second.",
                "It was Dr. Smith who came,",
                "and then left again. Good."
            ]
        );
        assert_eq!(parts(&"語".repeat(25), 10).len(), 3);
        assert!(parts(" \n\n ", 10).is_empty());
        let mut p = parts("Yes. This is the first long sentence. This is the second one.", 400);
        split_first(&mut p);
        assert_eq!(p, ["Yes. This is the first long sentence.", "This is the second one."]);
        assert!(ends_sentence("done.\"", "“Yes"));
        assert!(!ends_sentence("U.S.A.", "The") && !ends_sentence("Dr.", "Who") && !ends_sentence("really?", "he"));
    }

    #[test]
    fn wav_files_have_the_right_lengths() {
        let w = wav(&[0.0, 1.0, -2.0]);
        assert_eq!(w.len(), 50);
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 6);
        assert_eq!(&w[46..50], &[0xFF, 0x7F, 0x01, 0x80]);
        let decoded = crate::audio::decode::decode_audio_mono_16k_hinted(&wav(&vec![0.5; 24000]), Some("wav")).unwrap();
        assert!(decoded.len().abs_diff(16000) < 50);
    }
}
