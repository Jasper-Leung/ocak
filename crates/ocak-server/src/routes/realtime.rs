//! `/v1/realtime`: live conversation over a WebSocket, with the messages of OpenBMB's server for MiniCPM-o (their demo page
//! and apps speak them). The client sends the microphone's sound as it comes, `input.append`; for every second the model
//! hears (and sees, with pictures of a camera in the message) and listens (`response.output.delta`, kind `listen`) or speaks (kinds `text` and `audio`), also while the user talks.
use crate::batch::Conversation;
use crate::state::LiveModel;
use crate::voice::Voice;
use crate::AppState;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use ocak_engine::audio::input::ChatAudioEncoder;
use ocak_engine::audio::minicpmo::tts::Sampling;
use ocak_engine::engine::live::{Live, LiveStep, ROWS_PER_SECOND};
use ocak_engine::vision::VisionEncoder;
use ocak_engine::EngineError;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// Samples per second that the model hears.
const RATE: usize = 16_000;
const VOICE_RATE: usize = 24_000;
/// How far back the encoder listens for each second. The model itself remembers everything.
const HEARD: usize = 8 * RATE;
/// Sound that may wait for the model. More means that it cannot keep up.
const MOST_WAITING: usize = 60 * RATE;
/// With this much sound waiting, pictures are left out until the model has caught up.
const LATE: usize = 2 * RATE;
/// Pictures of a second that the model gets to see.
const MOST_PICTURES: usize = 4;
const MOST_MESSAGE: usize = 16 << 20;
/// A client has to say what it wants within this time.
const START_WAIT: Duration = Duration::from_secs(30);
/// A connection from which nothing comes for this long is given up.
const QUIET_WAIT: Duration = Duration::from_secs(300);
const SYSTEM_PROMPT: &str = "Streaming Omni Conversation.";

#[derive(Deserialize)]
pub(crate) struct Params {
    model: Option<String>,
    mode: Option<String>,
}

pub(crate) async fn realtime(State(st): State<Arc<AppState>>, Query(q): Query<Params>, ws: WebSocketUpgrade) -> Response {
    ws.protocols(["map.realtime", "realtime"])
        .max_message_size(MOST_MESSAGE)
        .on_upgrade(move |socket| serve(st, q, socket))
}

/// Why a conversation ended early: a code for programs, a sentence for people.
struct Refusal(&'static str, String);

impl Refusal {
    fn failed(e: impl ToString) -> Self {
        Self("server_error", e.to_string())
    }
    fn wrong(e: impl ToString) -> Self {
        Self("invalid_request", e.to_string())
    }
}

type Out = mpsc::UnboundedSender<Value>;

async fn serve(st: Arc<AppState>, q: Params, socket: WebSocket) {
    let (mut sink, stream) = socket.split();
    let (out, mut events) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        while let Some(e) = events.recv().await {
            let end = e["type"] == "session.closed";
            if sink.send(Message::Text(e.to_string().into())).await.is_err() {
                return;
            }
            if end {
                break;
            }
        }
        let bye = CloseFrame {
            code: 1000,
            reason: "".into(),
        };
        let _ = sink.send(Message::Close(Some(bye))).await;
    });
    let id = format!("sess_{}", uuid::Uuid::new_v4().simple());
    let reason = match converse(&st, &q, stream, &out, &id).await {
        Ok(reason) => reason,
        Err(Refusal(code, message)) => {
            tracing::warn!(code, message, "live conversation ended");
            let kind = if code == "server_error" { "server_error" } else { "client_error" };
            let _ = out.send(json!({"type": "error", "error": {"code": code, "message": message, "type": kind}}));
            code
        }
    };
    let _ = out.send(json!({"type": "session.closed", "session_id": id, "reason": reason}));
    drop(out);
    // A client that does not read must not keep this task.
    let _ = tokio::time::timeout(Duration::from_secs(10), writer).await;
}

/// The next message as JSON. None: the client is gone.
async fn next(stream: &mut (impl StreamExt<Item = Result<Message, axum::Error>> + Unpin)) -> Result<Option<Value>, Refusal> {
    loop {
        match stream.next().await {
            Some(Ok(Message::Text(t))) => {
                let v: Value = serde_json::from_str(&t).map_err(|e| Refusal("invalid_json", e.to_string()))?;
                return match v["type"].is_string() {
                    true => Ok(Some(v)),
                    false => Err(Refusal("invalid_event", "a message is an object with a `type`".into())),
                };
            }
            Some(Ok(Message::Binary(_))) => return Err(Refusal("invalid_event", "messages are JSON text".into())),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            Some(Ok(Message::Close(_)) | Err(_)) | None => return Ok(None),
        }
    }
}

/// What `session.init` asks for.
#[derive(Debug, PartialEq)]
struct Wish {
    system: String,
    speak: bool,
    fast: bool,
}

fn wish(payload: &Value) -> Result<Wish, String> {
    if !(payload.is_object() || payload.is_null()) {
        return Err("`payload` is not an object".into());
    }
    if payload["fc_duplex"] == true || payload["tools"].as_array().is_some_and(|t| !t.is_empty()) {
        return Err(
            "tools are not supported in live conversations yet: leave `fc_duplex` and `tools` out (OpenBMB's demo: `--disable-fc`)".into(),
        );
    }
    let segments = payload["system"]["segments"].as_array();
    let from_segments = segments.map(|s| s.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"));
    let system = [&payload["system_prompt"], &payload["instructions"], &payload["system"]]
        .iter()
        .find_map(|v| v.as_str().map(str::to_string))
        .or(from_segments)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| SYSTEM_PROMPT.into());
    Ok(Wish {
        system,
        speak: payload["generate_audio"] != false,
        fast: crate::voice::fast(Some(payload)),
    })
}

/// The pictures in an `input.append`: PNG or JPEG files as base64 or `data:` URLs.
fn pictures(input: &Value) -> Result<Vec<Vec<u8>>, String> {
    let list = match &input["video_frames"] {
        Value::Null => return Ok(Vec::new()),
        v => v.as_array().ok_or("`input.video_frames` is not a list")?,
    };
    if list.len() > MOST_PICTURES {
        return Err(format!("`input.video_frames` has {} pictures; {MOST_PICTURES} at most", list.len()));
    }
    let one = |v: &Value| {
        let s = v.as_str().ok_or("`input.video_frames` holds something that is no text")?;
        match s.starts_with("data:") {
            true => crate::vision::data_url_bytes(s),
            false => crate::vision::base64_bytes(s),
        }
    };
    let list: Result<_, String> = list.iter().map(one).collect();
    list.map_err(|e| format!("`input.video_frames`: {e}"))
}

/// The sound in an `input.append`: a WAV file, or 32-bit float samples at 16 kHz.
fn sound(input: &Value) -> Result<Vec<f32>, String> {
    let b64 = input["audio"].as_str().or(input["audio_base64"].as_str());
    let b64 = b64.ok_or("`input.audio` is missing: base64 of 16 kHz mono sound, 32-bit float samples or a WAV file")?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| format!("`input.audio`: {e}"))?;
    if bytes.starts_with(b"RIFF") {
        return crate::vision::decode_audio(&bytes);
    }
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err("`input.audio` holds no 32-bit float samples".into());
    }
    let x: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    match x.iter().all(|v| v.is_finite()) {
        true => Ok(x.iter().map(|v| v.clamp(-1.0, 1.0)).collect()),
        false => Err("`input.audio` has samples that are not numbers".into()),
    }
}

/// A piece of the user's sound, and what the camera saw.
struct Heard {
    samples: Vec<f32>,
    pictures: Vec<Vec<u8>>,
    id: Value,
    /// The model has to listen.
    hold: bool,
}

async fn converse(
    st: &Arc<AppState>,
    q: &Params,
    mut stream: impl StreamExt<Item = Result<Message, axum::Error>> + Unpin + Send + 'static,
    out: &Out,
    id: &str,
) -> Result<&'static str, Refusal> {
    let (sees, needs_sight) = match q.mode.as_deref() {
        None | Some("full_duplex") => (true, false),
        Some("omni") => (true, true),
        Some("audio") => (false, false),
        Some(m) => return Err(Refusal("input_mode_error", format!("`mode` is `audio` or `omni`, not `{m}`"))),
    };
    // One at a time: two would not keep up on the machines this is for.
    let _seat = Arc::clone(&st.live_seat)
        .try_acquire_owned()
        .map_err(|_| Refusal("server_busy", "another live conversation is going on".into()))?;
    let _ = out.send(json!({"type": "session.queue_done"}));
    let first = tokio::time::timeout(START_WAIT, next(&mut stream))
        .await
        .map_err(|_| Refusal("init_timeout", "no `session.init` came".into()))??;
    let Some(first) = first else { return Ok("client_closed") };
    let mut early = None;
    let wish = match first["type"].as_str() {
        Some("session.init") => wish(&first["payload"]).map_err(Refusal::wrong)?,
        Some("input.append") => {
            early = Some(first);
            wish(&Value::Null).map_err(Refusal::wrong)?
        }
        Some("session.close") => return Ok("client_closed"),
        _ => return Err(Refusal::wrong("the first message has to be `session.init`")),
    };
    let model = st.live_model(q.model.as_deref()).map_err(Refusal::wrong)?;
    let mut talk = Talk::start(st, &model, &wish, out).await?;
    if needs_sight {
        talk.open_eye().await?;
    }
    let config = json!({"generate_audio": wish.speak, "sample_rate": VOICE_RATE, "input_sample_rate": RATE, "unit_sec": 1.0});
    let _ = out.send(json!({
        "type": "session.created",
        "session_id": id,
        "mode": "full_duplex",
        "model": {"id": model.entry.id, "profile_id": model.entry.id},
        "session_config": config,
    }));

    let (tx, mut heard) = mpsc::unbounded_channel::<Result<Heard, Refusal>>();
    let waiting = Arc::new(AtomicUsize::new(0));
    let reader = tokio::spawn({
        let waiting = Arc::clone(&waiting);
        async move {
            loop {
                let m = match early.take() {
                    Some(m) => Ok(Ok(Some(m))),
                    None => tokio::time::timeout(QUIET_WAIT, next(&mut stream)).await,
                };
                let m = match m {
                    Ok(Ok(Some(m))) => m,
                    Ok(Ok(None)) => return,
                    Ok(Err(e)) => return drop(tx.send(Err(e))),
                    Err(_) => return drop(tx.send(Err(Refusal("input_timeout", "no sound came for five minutes".into())))),
                };
                let piece = match m["type"].as_str() {
                    Some("input.append") => sound(&m["input"]).map_err(Refusal::wrong).and_then(|samples| {
                        let pictures = pictures(&m["input"]).map_err(Refusal::wrong)?;
                        if !(sees || pictures.is_empty()) {
                            return Err(Refusal("input_mode_error", "`mode=audio` takes no pictures".into()));
                        }
                        let n = samples.len();
                        if waiting.fetch_add(n, Ordering::AcqRel) + n > MOST_WAITING {
                            return Err(Refusal(
                                "too_slow",
                                "more than a minute of sound is waiting: the model cannot keep up".into(),
                            ));
                        }
                        Ok(Heard {
                            samples,
                            pictures,
                            id: m["input"]["input_id"].clone(),
                            hold: m["input"]["force_listen"] == true,
                        })
                    }),
                    Some("session.close") => return,
                    other => Err(Refusal("invalid_event", format!("unknown message `{}`", other.unwrap_or("")))),
                };
                let bad = piece.is_err();
                if tx.send(piece).is_err() || bad {
                    return;
                }
            }
        }
    });
    let r = async {
        let mut ear: Vec<f32> = Vec::new();
        let mut seen: Vec<Vec<u8>> = Vec::new(); // the latest pictures, not shown to the model yet
        let mut new = 0; // samples at the end of `ear` that the model has not heard
        loop {
            let piece = tokio::select! {
                p = heard.recv() => p,
                _ = tokio::time::sleep(Duration::from_millis(500)) => {
                    if st.batcher.closing() {
                        return Ok("server_closing");
                    }
                    continue;
                }
            };
            let Some(piece) = piece else { return Ok("client_closed") };
            let Heard {
                samples,
                pictures,
                id,
                hold,
            } = piece?;
            if !pictures.is_empty() {
                seen = pictures;
            }
            new += samples.len();
            ear.extend(samples);
            while new >= RATE {
                if st.batcher.closing() {
                    return Ok("server_closing");
                }
                let end = ear.len() - new + RATE;
                let mut pictures = std::mem::take(&mut seen);
                if waiting.load(Ordering::Acquire) >= LATE + RATE {
                    pictures.clear();
                }
                talk.step(pictures, &ear[end.saturating_sub(HEARD)..end], &id, hold).await?;
                new -= RATE;
                waiting.fetch_sub(RATE, Ordering::AcqRel);
                // Whole seconds go, so that the encoder's frames stay where they are.
                let old = (ear.len() - new).saturating_sub(HEARD) / RATE * RATE;
                ear.drain(..old);
            }
        }
    }
    .await;
    reader.abort();
    r
}

/// What the voice has to do, in order with what the client is told.
enum Say {
    Event(Value),
    Speech(LiveStep, Value),
}

/// A conversation that goes on.
struct Talk {
    st: Arc<AppState>,
    model: LiveModel,
    ear: Arc<ChatAudioEncoder>,
    /// Loaded with the first picture.
    eye: Option<Arc<VisionEncoder>>,
    live: Option<Live>,
    unit: usize,
    say: std::sync::mpsc::Sender<Say>,
    /// The voice failed.
    failed: Arc<AtomicBool>,
    quiet: Arc<AtomicBool>,
    _going_on: Conversation,
}

impl Drop for Talk {
    fn drop(&mut self) {
        self.quiet.store(true, Ordering::Release);
        if let Some(live) = self.live.take() {
            let close = move |e: &mut ocak_engine::NativeEngine| {
                e.live_close(live);
                Ok(())
            };
            self.st.batcher.submit_step(&self.st, &self.model.entry.id, Box::new(close));
        }
    }
}

impl Talk {
    async fn start(st: &Arc<AppState>, model: &LiveModel, wish: &Wish, out: &Out) -> Result<Self, Refusal> {
        let entry = &model.entry;
        let going_on = st.batcher.conversation();
        let voice = match (&model.voice, wish.speak) {
            (_, false) => None,
            (None, true) => {
                let e =
                    "there is no voice next to this model (folders `tts` and `token2wav-gguf`): send `\"generate_audio\": false` for text";
                return Err(Refusal::wrong(e));
            }
            (Some(dir), true) => {
                let seat = st.voices.seat();
                let seat = seat.ok_or_else(|| Refusal("server_busy", "two other replies are being spoken".into()))?;
                let voice = st.voices.get(entry, dir.clone(), wish.fast).await.map_err(Refusal::failed)?;
                Some((voice, seat))
            }
        };
        st.ensure_native(entry).await.map_err(Refusal::failed)?;
        let ear = st.ensure_audio(entry, &model.audio).await.map_err(Refusal::failed)?;
        let ear = ear.ok_or_else(|| Refusal::wrong("this model takes no audio input"))?;
        if ear.backend_name() == "cpu" {
            tracing::warn!("the audio encoder runs on the CPU: a live conversation will most likely not keep up");
        }
        let system = wish.system.clone();
        let live = on_engine(st, &entry.id, move |e| e.live_open(&system, 0)).await?;
        let (say, todo) = std::sync::mpsc::channel();
        let failed = Arc::new(AtomicBool::new(false));
        let quiet = Arc::new(AtomicBool::new(false));
        tokio::task::spawn_blocking({
            let (out, failed, quiet) = (out.clone(), Arc::clone(&failed), Arc::clone(&quiet));
            move || {
                let (voice, _seat) = voice.unzip();
                if let Err(e) = speak(voice.as_deref(), &todo, &out, &quiet) {
                    tracing::warn!(error = %e, "speaking in a live conversation failed");
                    failed.store(true, Ordering::Release);
                }
            }
        });
        Ok(Self {
            st: Arc::clone(st),
            model: model.clone(),
            ear,
            eye: None,
            live: Some(live),
            unit: 0,
            say,
            failed,
            quiet,
            _going_on: going_on,
        })
    }

    async fn open_eye(&mut self) -> Result<Arc<VisionEncoder>, Refusal> {
        if let Some(e) = &self.eye {
            return Ok(Arc::clone(e));
        }
        let path = self.model.sight.as_ref();
        let path = path.ok_or_else(|| Refusal::wrong("pictures need MiniCPM-o-5_5-vision-F16.gguf next to the model"))?;
        let eye = self.st.ensure_vision(&self.model.entry, path).await.map_err(Refusal::failed)?;
        self.eye = Some(Arc::clone(&eye));
        Ok(eye)
    }

    /// One second: `sound` ends with it, and starts with what was heard before.
    async fn step(&mut self, pictures: Vec<Vec<u8>>, sound: &[f32], input: &Value, hold: bool) -> Result<(), Refusal> {
        if self.failed.load(Ordering::Acquire) {
            return Err(Refusal::failed("the voice failed; see the log of ocakd"));
        }
        let mut t0 = Instant::now();
        let mut sight = None;
        if !pictures.is_empty() {
            let eye = self.open_eye().await?;
            t0 = Instant::now();
            let look = move || {
                let frames = pictures.iter().map(|p| crate::vision::decode_rgb(p).map(crate::video::shrink));
                let frames = frames.collect::<Result<Vec<_>, String>>().map_err(Refusal::wrong)?;
                let times: Vec<f64> = (0..frames.len()).map(|i| i as f64).collect();
                eye.encode_video(&frames, &times, None).map_err(Refusal::failed)
            };
            sight = Some(Arc::new(tokio::task::spawn_blocking(look).await.map_err(Refusal::failed)??));
        }
        let looked = t0.elapsed();
        let (ear, sound) = (Arc::clone(&self.ear), sound.to_vec());
        let rows = tokio::task::spawn_blocking(move || ear.encode(&sound)).await;
        let mut rows = rows.map_err(Refusal::failed)?.map_err(Refusal::failed)?.main;
        let rows = rows.split_off(rows.len().saturating_sub(ROWS_PER_SECOND));
        let encoded = t0.elapsed() - looked;
        let mut live = self.live.take().ok_or_else(|| Refusal::failed("the conversation is over"))?;
        // The conversation comes back also after an error, for its place in the context.
        let done = on_engine(&self.st, &self.model.entry.id, move |e| {
            let r = e.live_step(&mut live, sight, &rows, hold);
            let lost = r.as_ref().is_err_and(|e| e.is_device_lost());
            match (r, lost) {
                (Err(e), true) => Err(e),
                (r, _) => Ok((live, r)),
            }
        });
        let (live, step) = done.await?;
        let positions = live.positions();
        self.live = Some(live);
        let step = step.map_err(Refusal::failed)?;
        self.st
            .tokens_generated_total
            .fetch_add(step.tokens.len() as u64, Ordering::Relaxed);
        if step.forgot {
            tracing::info!(positions, "live conversation: the oldest part was forgotten to make room");
        }
        let ms = |d: Duration| (d.as_secs_f64() * 1e4).round() / 10.0;
        let mut event = json!({
            "type": "response.output.delta",
            "input_id": input,
            "unit_index": self.unit,
            "metrics": {
                "wall_clock_ms": ms(t0.elapsed()),
                "audio_encode_ms": ms(encoded),
                "vision_encode_ms": ms(looked),
                "p_speak": step.p_speak,
                "kv_cache_length": positions,
            },
        });
        self.unit += 1;
        let _ = self.say.send(if step.listens {
            event["kind"] = json!("listen");
            Say::Event(event)
        } else {
            Say::Speech(step, event)
        });
        Ok(())
    }
}

/// Runs `f` on the engine of `model`, between the tokens of other replies.
async fn on_engine<T: Send + 'static>(
    st: &Arc<AppState>,
    model: &str,
    f: impl FnOnce(&mut ocak_engine::NativeEngine) -> Result<T, EngineError> + Send + 'static,
) -> Result<T, Refusal> {
    let (tx, rx) = oneshot::channel::<Result<T, Refusal>>();
    let step = move |e: &mut ocak_engine::NativeEngine| match f(e) {
        Ok(v) => {
            let _ = tx.send(Ok(v));
            Ok(())
        }
        Err(e) => {
            let _ = tx.send(Err(match &e {
                EngineError::Context(m) => Refusal::wrong(m),
                e => Refusal::failed(e),
            }));
            Err(e)
        }
    };
    st.batcher.submit_step(st, model, Box::new(step));
    match rx.await {
        Ok(r) => r,
        Err(_) => Err(Refusal("model_unloaded", "the model was unloaded".into())),
    }
}

/// Tells the client what happened in each second, and speaks what the model says.
fn speak(voice: Option<&Voice>, todo: &std::sync::mpsc::Receiver<Say>, out: &Out, quiet: &AtomicBool) -> Result<(), EngineError> {
    let mut speech = None;
    for (n, say) in todo.iter().enumerate() {
        if quiet.load(Ordering::Acquire) {
            return Ok(());
        }
        let (step, event) = match say {
            Say::Event(e) => {
                let _ = out.send(e);
                continue;
            }
            Say::Speech(s, e) => (s, e),
        };
        if voice.is_none() || !step.text.is_empty() {
            let mut e = event.clone();
            e["kind"] = json!("text");
            e["text"] = json!(step.text);
            e["end_of_turn"] = json!(step.end_of_turn && voice.is_none());
            let _ = out.send(e);
        }
        let Some(voice) = voice else { continue };
        let sampling = || Sampling {
            seed: n as u64 + 1,
            ..Default::default()
        };
        let s = match &mut speech {
            Some(s) => s,
            none => none.insert(voice.speech.start(sampling())?),
        };
        let audio = s.live(&step.tokens, &step.hidden, step.end_of_turn)?;
        if step.end_of_turn {
            speech = None;
        }
        if !audio.is_empty() || step.end_of_turn {
            let bytes: Vec<u8> = audio.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut e = event;
            e["kind"] = json!("audio");
            e["audio"] = json!(base64::engine::general_purpose::STANDARD.encode(bytes));
            e["sample_rate"] = json!(VOICE_RATE);
            e["end_of_turn"] = json!(step.end_of_turn);
            let _ = out.send(e);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_are_described_as_at_openbmb() {
        let plain = wish(&Value::Null).unwrap();
        assert_eq!((plain.system.as_str(), plain.speak), (SYSTEM_PROMPT, true));
        assert_eq!(wish(&json!({"system_prompt": "Be brief."})).unwrap().system, "Be brief.");
        assert_eq!(wish(&json!({"system_prompt": " "})).unwrap().system, SYSTEM_PROMPT);
        let segments = json!({"system": {"segments": [{"kind": "text", "text": "A"}, {"kind": "audio"}, {"text": "B"}]}});
        assert_eq!(wish(&segments).unwrap().system, "A\nB");
        let w = wish(&json!({"instructions": "Hi", "generate_audio": false, "voice": "fast"})).unwrap();
        assert_eq!((w.system.as_str(), w.speak, w.fast), ("Hi", false, true));
        assert!(wish(&json!({"fc_duplex": true})).is_err());
        assert!(wish(&json!({"tools": [{}]})).is_err() && wish(&json!({"tools": []})).is_ok());
        assert!(wish(&json!("x")).is_err());
    }

    #[test]
    fn sound_comes_as_floats_or_wav() {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let floats: Vec<u8> = [0.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(sound(&json!({"audio": b64(&floats)})), Ok(vec![0.5, -1.0]));
        assert_eq!(sound(&json!({"audio_base64": b64(&floats)})), Ok(vec![0.5, -1.0]));
        let wav = ocak_engine::audio::tts::wav(&[0.0; 2400]);
        assert_eq!(sound(&json!({"audio": b64(&wav)})).unwrap().len(), 1600);
        for bad in [
            json!({}),
            json!({"audio": ""}),
            json!({"audio": "?"}),
            json!({"audio": b64(&floats[..5])}),
            json!({"audio": b64(&f32::NAN.to_le_bytes())}),
        ] {
            assert!(sound(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn pictures_come_as_base64_or_data_urls() {
        let of = |v: Value| pictures(&json!({"video_frames": v}));
        assert_eq!(pictures(&json!({})), Ok(vec![]));
        assert_eq!(of(json!([])), Ok(vec![]));
        assert_eq!(
            of(json!(["QUI=", "data:image/png;base64,QUI="])),
            Ok(vec![b"AB".to_vec(), b"AB".to_vec()])
        );
        for bad in [json!("QUI="), json!([1]), json!(["?"]), json!(vec!["QUI="; 5])] {
            assert!(of(bad.clone()).is_err(), "{bad}");
        }
    }
}
