//! Chat replies that the model speaks itself (MiniCPM-o 5.5), with OpenAI's `modalities` and `audio`. The chat model
//! writes text as always; `ocak_engine::audio::minicpmo::speech` turns its tokens, with the hidden states behind them,
//! into sound on the CPU while the text is still being written.
use crate::AppState;
use base64::Engine as _;
use ocak_engine::audio::minicpmo::speech::SpeechOutput;
use ocak_engine::audio::minicpmo::tts::Sampling;
use ocak_engine::audio::tts::{pcm16, wav, Mp3};
use ocak_gguf::catalog::CatalogEntry;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use tokio::sync::{mpsc, Mutex, Semaphore};

/// Text tokens that the voice gets at once; it was trained on pieces of about this length.
const TOKENS_AT_ONCE: usize = 10;
/// Replies that are spoken at the same time. More would all fall behind real time on most CPUs; they wait instead.
const SPEECHES: usize = 2;
/// Spoken replies whose text is remembered, for clients that send back only the id of the sound.
const REMEMBERED: usize = 512;
/// How long a client can expect that to work, in seconds.
const REMEMBERED_SECS: u64 = 3600;

/// A loaded voice.
pub(crate) struct Voice {
    pub(crate) speech: SpeechOutput,
    fast: bool,
    /// `<tool_call>`: from there on the reply is not meant to be heard.
    tool_call: Option<u32>,
}

pub(crate) struct Voices {
    /// The voice of the model with this id.
    loaded: Mutex<Option<(String, Arc<Voice>)>>,
    seats: Arc<Semaphore>,
    said: StdMutex<VecDeque<(String, String)>>,
}

impl Default for Voices {
    fn default() -> Self {
        Self {
            loaded: Mutex::new(None),
            seats: Arc::new(Semaphore::new(SPEECHES)),
            said: StdMutex::new(VecDeque::new()),
        }
    }
}

impl Voices {
    /// The voice in `dir`, loaded if it is not, in its fast or its normal form. `entry` is the chat model it belongs to.
    pub(crate) async fn get(&self, entry: &CatalogEntry, dir: PathBuf, fast: bool) -> Result<Arc<Voice>, String> {
        let mut slot = self.loaded.lock().await;
        if let Some((_, v)) = slot.as_ref().filter(|(id, v)| *id == entry.id && v.fast == fast) {
            return Ok(Arc::clone(v));
        }
        *slot = None;
        let model = entry.path.clone();
        let voice = tokio::task::spawn_blocking(move || -> Result<Voice, String> {
            let g = ocak_gguf::GgufFile::open(&model).map_err(|e| e.to_string())?;
            let speech = match fast {
                true => SpeechOutput::load_fast(&dir),
                false => SpeechOutput::load(&dir),
            }
            .map_err(|e| e.to_string())?;
            let width = g.arch_u64("embedding_length");
            if width != Some(speech.hidden_size() as u64) {
                return Err(format!(
                    "the voice in {} belongs to another model (width {}, not {})",
                    dir.display(),
                    speech.hidden_size(),
                    width.unwrap_or(0)
                ));
            }
            let tokens = g.strings("tokenizer.ggml.tokens");
            let tool_call = tokens.and_then(|t| t.iter().position(|t| t == "<tool_call>")).map(|i| i as u32);
            Ok(Voice { speech, fast, tool_call })
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("could not load the voice: {e}"))?;
        let voice = Arc::new(voice);
        *slot = Some((entry.id.clone(), Arc::clone(&voice)));
        Ok(voice)
    }

    /// A place among the voices that speak at the same time; None when all are taken.
    pub(crate) fn seat(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        Arc::clone(&self.seats).try_acquire_owned().ok()
    }

    /// Frees the voice, of any model or of `id`. A speech that is going on keeps it until its end.
    pub(crate) async fn drop_loaded(&self, id: Option<&str>) -> bool {
        let mut slot = self.loaded.lock().await;
        let ours = slot.as_ref().is_some_and(|(have, _)| id.is_none_or(|id| id == have));
        if ours {
            *slot = None;
        }
        ours
    }

    /// Notes what the sound `id` says.
    pub(crate) fn remember(&self, id: &str, text: &str) {
        let mut said = self.said.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= REMEMBERED {
            said.pop_front();
        }
        said.push_back((id.to_string(), text.to_string()));
    }

    /// Gives earlier spoken replies their text back: a client may send `{"role": "assistant", "audio": {"id": ...}}`.
    pub(crate) fn fill_in(&self, messages: &mut [Value]) -> Result<(), String> {
        for m in messages.iter_mut().filter(|m| m["role"] == "assistant") {
            let has_text = match &m["content"] {
                Value::Null => false,
                Value::String(s) => !s.is_empty(),
                _ => true,
            };
            let Some(audio) = m.get("audio").filter(|a| a.is_object() && !has_text) else {
                continue;
            };
            let id = audio["id"].as_str().unwrap_or("");
            let said = self.said.lock().unwrap_or_else(|e| e.into_inner());
            let known = said.iter().rev().find(|(have, _)| have == id).map(|(_, t)| t.as_str());
            let Some(text) = audio["transcript"].as_str().or(known) else {
                return Err(format!(
                    "there is no spoken reply with the id `{id}` (any more); send its text as `content`"
                ));
            };
            m["content"] = json!(text);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Format {
    Pcm,
    Wav,
    Mp3,
}

/// Whether `audio.voice` asks for the voice's fast form: "fast" or "normal". Any other name (there is only one voice, and
/// clients send OpenAI's) gets the default, which is normal without `OCAK_VOICE_FAST=1`.
pub(crate) fn fast(audio: Option<&Value>) -> bool {
    let voice = audio.map(|a| &a["voice"]);
    match voice.and_then(|v| v.as_str().or_else(|| v["id"].as_str())) {
        Some("fast") => true,
        Some("normal") => false,
        _ => std::env::var("OCAK_VOICE_FAST").is_ok_and(|v| v == "1"),
    }
}

/// Whether a request wants a spoken reply (`modalities` with "audio"), and its `audio.format`.
pub(crate) fn wanted(modalities: Option<&Value>, audio: Option<&Value>, stream: bool) -> Result<Option<Format>, String> {
    let list = match modalities {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v.as_array().ok_or("`modalities` is not a list")?,
    };
    if let Some(m) = list.iter().find(|m| !matches!(m.as_str(), Some("text" | "audio"))) {
        return Err(format!("`modalities` can be \"text\" and \"audio\", not {m}"));
    }
    if !list.iter().any(|m| m == "audio") {
        return Ok(None);
    }
    let format = match audio.and_then(|a| a.get("format")).filter(|f| !f.is_null()) {
        None if stream => Format::Pcm,
        None => Format::Wav,
        Some(f) => match f.as_str() {
            Some("pcm16" | "pcm") => Format::Pcm,
            Some("wav") => Format::Wav,
            Some("mp3") => Format::Mp3,
            _ => return Err(format!("`audio.format` can be pcm16, wav or mp3, not {f}")),
        },
    };
    if stream && format == Format::Wav {
        return Err("a streamed reply speaks in pcm16 or mp3: set `audio.format`".into());
    }
    Ok(Some(format))
}

/// The sound of one reply.
pub(crate) struct Spoken {
    pub id: String,
    pub expires_at: u64,
    rx: mpsc::Receiver<Result<Vec<f32>, String>>,
    format: Format,
    mp3: Option<Mp3>,
}

impl Spoken {
    /// Starts to speak what comes out of the returned sender's other end. It stops when `Spoken` is dropped.
    pub(crate) fn start(
        st: &Arc<AppState>,
        voice: Arc<Voice>,
        format: Format,
        seed: u64,
    ) -> (Self, std::sync::mpsc::Sender<(u32, Vec<f32>)>) {
        let (tokens, heard) = std::sync::mpsc::channel();
        let (tx, rx) = mpsc::channel(4);
        let st = Arc::clone(st);
        tokio::spawn(async move {
            let seat = tokio::select! {
                s = Arc::clone(&st.voices.seats).acquire_owned() => s,
                _ = tx.closed() => return,
            };
            let _ = tokio::task::spawn_blocking(move || {
                let _seat = seat;
                let send = |audio| !st.batcher.closing() && tx.blocking_send(Ok(audio)).is_ok();
                if let Err(e) = speak(&voice, seed, &heard, send) {
                    tracing::warn!(error = %e, "speaking a reply failed");
                    let _ = tx.blocking_send(Err(e));
                }
            })
            .await;
        });
        let spoken = Self {
            id: format!("audio_{}", uuid::Uuid::new_v4().simple()),
            expires_at: crate::routes::unix_now() + REMEMBERED_SECS,
            rx,
            format,
            mp3: (format == Format::Mp3).then(Mp3::stream),
        };
        (spoken, tokens)
    }

    /// The next piece of a stream, in base64. None at the end.
    pub(crate) async fn next(&mut self) -> Option<Result<String, String>> {
        loop {
            let bytes = match self.rx.recv().await {
                Some(Ok(audio)) => match &mut self.mp3 {
                    Some(m) => m.push(&audio),
                    None => pcm16(&audio),
                },
                Some(Err(e)) => return Some(Err(e)),
                None => self.mp3.take()?.finish(),
            };
            if !bytes.is_empty() {
                return Some(Ok(base64::engine::general_purpose::STANDARD.encode(bytes)));
            }
        }
    }

    /// The whole sound, in base64.
    pub(crate) async fn all(mut self) -> Result<String, String> {
        let mut audio = Vec::new();
        while let Some(part) = self.rx.recv().await {
            audio.extend(part?);
        }
        let format = self.format;
        let encode = move || match format {
            Format::Pcm => pcm16(&audio),
            Format::Wav => wav(&audio),
            Format::Mp3 => {
                let mut m = Mp3::stream();
                let mut out = m.push(&audio);
                out.extend(m.finish());
                out
            }
        };
        let bytes = tokio::task::spawn_blocking(encode).await.map_err(|e| e.to_string())?;
        Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
    }
}

/// Speaks the tokens from `heard` until their sender is gone or `send` returns false.
fn speak(
    voice: &Voice,
    seed: u64,
    heard: &std::sync::mpsc::Receiver<(u32, Vec<f32>)>,
    mut send: impl FnMut(Vec<f32>) -> bool,
) -> Result<(), String> {
    let mut speech = None;
    let mut last = false;
    while !last {
        let (mut tokens, mut hidden) = (Vec::new(), Vec::new());
        while tokens.len() < TOKENS_AT_ONCE && !last {
            match heard.recv() {
                Ok((t, h)) if Some(t) != voice.tool_call => {
                    tokens.push(t);
                    hidden.extend(h);
                }
                _ => last = true,
            }
        }
        if speech.is_none() && tokens.is_empty() {
            return Ok(());
        }
        let sampling = Sampling {
            seed,
            ..Default::default()
        };
        let s = match &mut speech {
            Some(s) => s,
            none => none.insert(voice.speech.start(sampling).map_err(|e| e.to_string())?),
        };
        s.text(&tokens, &hidden, last).map_err(|e| e.to_string())?;
        while let Some(audio) = s.next_audio().map_err(|e| e.to_string())? {
            if !send(audio) {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spoken_replies_are_asked_for_as_at_openai() {
        let w = |m: Value, a: Value, stream| wanted(Some(&m), Some(&a), stream);
        assert_eq!(wanted(None, None, true), Ok(None));
        assert_eq!(w(json!(["text"]), Value::Null, true), Ok(None));
        let both = json!(["text", "audio"]);
        assert_eq!(
            w(both.clone(), json!({"voice": "alloy", "format": "wav"}), false),
            Ok(Some(Format::Wav))
        );
        assert_eq!(
            w(both.clone(), json!({"voice": {"id": "x"}, "format": "pcm16"}), true),
            Ok(Some(Format::Pcm))
        );
        assert_eq!(w(both.clone(), json!({"format": "mp3"}), true), Ok(Some(Format::Mp3)));
        assert_eq!(w(both.clone(), Value::Null, false), Ok(Some(Format::Wav)));
        assert_eq!(w(both.clone(), Value::Null, true), Ok(Some(Format::Pcm)));
        assert!(w(both.clone(), json!({"format": "wav"}), true).is_err());
        assert!(w(both, json!({"format": "opus"}), false).is_err());
        assert!(w(json!(["video"]), Value::Null, false).is_err());
        assert!(w(json!("audio"), Value::Null, false).is_err());
    }

    #[test]
    fn the_fast_voice_is_chosen_by_name() {
        assert!(fast(Some(&json!({"voice": "fast"}))) && fast(Some(&json!({"voice": {"id": "fast"}}))));
        assert!(!fast(Some(&json!({"voice": "normal"}))));
        // Not set in tests.
        assert!(!fast(Some(&json!({"voice": "alloy"}))) && !fast(Some(&json!({}))) && !fast(None));
    }

    #[test]
    fn earlier_spoken_replies_get_their_text_back() {
        let v = Voices::default();
        v.remember("audio_1", "Hello there.");
        let mut msgs = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "audio": {"id": "audio_1"}}),
            json!({"role": "assistant", "content": null, "audio": {"id": "?", "transcript": "Yes."}}),
            json!({"role": "assistant", "content": "Kept.", "audio": {"id": "audio_1"}}),
            json!({"role": "assistant", "content": null, "audio": null, "tool_calls": []}),
        ];
        v.fill_in(&mut msgs).unwrap();
        let text: Vec<&Value> = msgs.iter().map(|m| &m["content"]).collect();
        assert_eq!(
            text,
            [&json!("Hi"), &json!("Hello there."), &json!("Yes."), &json!("Kept."), &Value::Null]
        );
        assert!(v.fill_in(&mut [json!({"role": "assistant", "audio": {"id": "audio_2"}})]).is_err());
        for i in 0..REMEMBERED {
            v.remember(&format!("n{i}"), "x");
        }
        assert!(v.fill_in(&mut [json!({"role": "assistant", "audio": {"id": "audio_1"}})]).is_err());
    }
}
