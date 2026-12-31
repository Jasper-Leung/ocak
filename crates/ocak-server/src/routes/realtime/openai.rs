//! What a client of OpenAI's Realtime API sends. The model decides by itself when to speak, so messages about turns
//! (`response.create`, `input_audio_buffer.commit`) change nothing, but a client that sends no silence gets a clock.
use super::{Order, Wish, AGENT_PROMPT, RATE};
use crate::tools::extract_openai_tools;
use base64::Engine as _;
use ocak_engine::engine::live::LiveEvent;
use serde_json::{json, Value};

/// Samples per second of the client's sound.
const SENT_RATE: usize = 24_000;

/// `wish` with the changes of a `session.update`.
pub(super) fn update(wish: &Wish, session: &Value) -> Result<Wish, String> {
    if !session.is_object() {
        return Err("`session` is not an object".into());
    }
    let mut w = wish.clone();
    let (sent, wanted) = (&session["audio"]["input"], &session["audio"]["output"]);
    for f in [
        &sent["format"],
        &wanted["format"],
        &session["input_audio_format"],
        &session["output_audio_format"],
    ] {
        let ok = match f {
            Value::Null => true,
            Value::String(s) => matches!(s.as_str(), "pcm16" | "audio/pcm"),
            f => f["type"] == "audio/pcm" && (f["rate"].is_null() || f["rate"] == SENT_RATE),
        };
        if !ok {
            return Err(format!(
                "the only format for sound is `audio/pcm`, 16 bits at {SENT_RATE} Hz, not {f}"
            ));
        }
    }
    if let Some(s) = session["instructions"].as_str() {
        w.system = match s.trim() {
            "" => AGENT_PROMPT.into(),
            s => format!("{AGENT_PROMPT}\n\n{s}"),
        };
    }
    if let Some(t) = session["tools"].as_array() {
        w.tools = extract_openai_tools(t);
        if w.tools.len() != t.len() {
            return Err("only tools of the type `function`, each with a name, can be used".into());
        }
    }
    if session["tool_choice"] == "none" {
        w.tools.clear();
    }
    let kinds = [&session["output_modalities"], &session["modalities"]]
        .into_iter()
        .find_map(Value::as_array);
    if let Some(k) = kinds {
        w.speak = k.iter().any(|k| k == "audio");
    }
    if let Some(v) = [&wanted["voice"], &session["voice"]].into_iter().find_map(Value::as_str) {
        w.fast = v == "fast";
    }
    Ok(w)
}

/// The session as the client sees it.
pub(super) fn session(id: &str, model: &str, wish: &Wish) -> Value {
    let format = json!({"type": "audio/pcm", "rate": SENT_RATE});
    let tools: Vec<Value> = wish
        .tools
        .iter()
        .map(|t| json!({"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}))
        .collect();
    json!({
        "type": "realtime",
        "object": "realtime.session",
        "id": id,
        "model": model,
        "output_modalities": [if wish.speak { "audio" } else { "text" }],
        "instructions": wish.system.strip_prefix(AGENT_PROMPT).unwrap_or(&wish.system).trim_start(),
        "tools": tools,
        "tool_choice": "auto",
        "audio": {
            "input": {"format": format, "turn_detection": {"type": "semantic_vad", "create_response": true, "interrupt_response": true}},
            "output": {"format": format, "voice": if wish.fast { "fast" } else { "normal" }},
        },
    })
}

/// Reads the messages after `session.update`.
#[derive(Default)]
pub(super) struct Reader {
    sound: Slower,
}

impl Reader {
    /// What `m` means for the conversation, and what the client is told at once.
    pub(super) fn read(&mut self, m: &Value) -> Result<(Vec<Order>, Vec<Value>), String> {
        let nothing = Ok((Vec::new(), Vec::new()));
        match m["type"].as_str().unwrap_or("") {
            "input_audio_buffer.append" => {
                let audio = m["audio"].as_str().ok_or("`audio` is missing: base64 of 16-bit samples")?;
                let bytes = base64::engine::general_purpose::STANDARD.decode(audio);
                let bytes = bytes.map_err(|e| format!("`audio`: {e}"))?;
                if bytes.len() % 2 != 0 {
                    return Err("`audio` does not hold 16-bit samples".into());
                }
                let x = bytes.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0);
                Ok((vec![Order::Sound(self.sound.push(x))], Vec::new()))
            }
            "input_audio_buffer.commit" => {
                let item = format!("item_{}", &uuid::Uuid::new_v4().simple().to_string()[..20]);
                Ok((
                    Vec::new(),
                    vec![json!({"type": "input_audio_buffer.committed", "previous_item_id": null, "item_id": item})],
                ))
            }
            "input_audio_buffer.clear" => Ok((Vec::new(), vec![json!({"type": "input_audio_buffer.cleared"})])),
            "conversation.item.create" => {
                let mut item = m["item"].clone();
                let orders = said(&item)?;
                if !item["id"].is_string() {
                    item["id"] = json!(format!("item_{}", &uuid::Uuid::new_v4().simple().to_string()[..20]));
                }
                (item["object"], item["status"]) = (json!("realtime.item"), json!("completed"));
                let kinds = ["conversation.item.added", "conversation.item.done"];
                let told = kinds.map(|k| json!({"type": k, "previous_item_id": null, "item": item}));
                Ok((orders, told.to_vec()))
            }
            "response.create" => match m["response"]["instructions"].as_str().filter(|s| !s.trim().is_empty()) {
                Some(s) => Ok((vec![Order::Event(LiveEvent::News(s.into()))], Vec::new())),
                None => nothing,
            },
            "response.cancel" | "output_audio_buffer.clear" => Ok((vec![Order::Hush], Vec::new())),
            "conversation.item.truncate" => {
                let mut t = m.clone();
                t["type"] = json!("conversation.item.truncated");
                Ok((vec![Order::Hush], vec![t]))
            }
            other => Err(format!("`{other}` is not supported here")),
        }
    }
}

/// What a new item of the conversation says.
fn said(item: &Value) -> Result<Vec<Order>, String> {
    match item["type"].as_str() {
        Some("function_call_output") => {
            let call = item["call_id"].as_str().ok_or("`item.call_id` is missing")?;
            Ok(vec![Order::Event(LiveEvent::Result {
                call: call.into(),
                content: super::content(&item["output"]),
            })])
        }
        Some("message") => {
            let parts = item["content"].as_array().ok_or("`item.content` is not a list")?;
            let one = |p: &Value| match p["type"].as_str() {
                Some("input_text" | "text" | "output_text") => {
                    let t = p["text"].as_str().ok_or("a text without `text`")?;
                    Ok(Order::Event(LiveEvent::News(t.into())))
                }
                Some("input_image") => {
                    let url = p["image_url"].as_str().ok_or("a picture without `image_url`")?;
                    Ok(Order::Picture(crate::vision::data_url_bytes(url)?))
                }
                other => Err(format!(
                    "`{}` in a message is not supported here; sound goes into `input_audio_buffer.append`",
                    other.unwrap_or("")
                )),
            };
            parts.iter().map(one).collect()
        }
        other => Err(format!("items of the type `{}` are not supported here", other.unwrap_or(""))),
    }
}

/// Sound at 24 kHz in, the same at 16 kHz out, piece by piece.
#[derive(Default)]
struct Slower {
    /// The end of what came: the next samples need it.
    x: Vec<f32>,
    /// Three times the place of the next sample out in `x`, in halves: they are 1.5 samples apart.
    at: usize,
}

impl Slower {
    /// Samples on each side that count for one sample out.
    const REACH: usize = 24;

    fn push(&mut self, new: impl Iterator<Item = f32>) -> Vec<f32> {
        if self.x.is_empty() {
            self.x = vec![0.0; Self::REACH];
            self.at = 2 * Self::REACH;
        }
        self.x.extend(new);
        let mut out = Vec::with_capacity(self.x.len() * RATE / SENT_RATE + 1);
        while self.at / 2 + Self::REACH < self.x.len() {
            let (first, half) = (self.at / 2 + 1 - Self::REACH, self.at % 2);
            let taps = &Self::taps()[half];
            out.push(taps.iter().zip(&self.x[first..]).map(|(a, b)| a * b).sum());
            self.at += 3;
        }
        let old = (self.at / 2).saturating_sub(Self::REACH).min(self.x.len());
        self.x.drain(..old);
        self.at -= 2 * old;
        out
    }

    /// A windowed sinc that stops at 7.4 kHz, for a sample out at a sample in and between two.
    fn taps() -> &'static [[f32; 2 * Self::REACH]; 2] {
        static TAPS: std::sync::OnceLock<[[f32; 48]; 2]> = std::sync::OnceLock::new();
        TAPS.get_or_init(|| {
            use std::f64::consts::PI;
            [0.0, 0.5].map(|half| {
                let cut = 2.0 * 7_400.0 / SENT_RATE as f64;
                let mut t = [0f64; 48];
                for (i, t) in t.iter_mut().enumerate() {
                    let d = i as f64 + 1.0 - Self::REACH as f64 - half;
                    let sinc = if d == 0.0 { 1.0 } else { (PI * d * cut).sin() / (PI * d * cut) };
                    *t = sinc * (0.5 + 0.5 * (PI * d / (Self::REACH as f64 + 0.5)).cos());
                }
                let sum: f64 = t.iter().sum();
                t.map(|v| (v / sum) as f32)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_is_changed_step_by_step() {
        let plain = Wish::agent();
        let w = update(
            &plain,
            &json!({"type": "realtime", "instructions": "Be brief.", "tools": [{"type": "function", "name": "f"}]}),
        );
        let w = w.unwrap();
        assert!(w.system.starts_with(AGENT_PROMPT) && w.system.ends_with("\n\nBe brief.") && w.speak);
        assert_eq!(w.tools.len(), 1);
        let s = session("s", "m", &w);
        assert_eq!((&s["instructions"], &s["tools"][0]["name"]), (&json!("Be brief."), &json!("f")));
        let w = update(&w, &json!({"output_modalities": ["text"], "audio": {"output": {"voice": "fast"}}})).unwrap();
        assert!(!w.speak && w.fast && w.system.ends_with("brief.") && w.tools.len() == 1);
        let pcm = json!({"audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}, "input_audio_format": "pcm16"});
        assert!(update(&w, &pcm).is_ok());
        for bad in [
            json!(1),
            json!({"input_audio_format": "g711_ulaw"}),
            json!({"audio": {"output": {"format": {"type": "audio/pcmu"}}}}),
            json!({"tools": [{"type": "mcp"}]}),
        ] {
            assert!(update(&w, &bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn messages_become_orders() {
        let mut r = Reader::default();
        let result = json!({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "c", "output": "42"}});
        let (orders, told) = r.read(&result).unwrap();
        assert!(matches!(&orders[..], [Order::Event(LiveEvent::Result { call, content })] if call == "c" && content == "42"));
        assert_eq!((told.len(), &told[0]["item"]["type"]), (2, &json!("function_call_output")));
        let parts = json!([{"type": "input_text", "text": "Hi"}, {"type": "input_image", "image_url": "data:image/png;base64,QUI="}]);
        let message = json!({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": parts}});
        let (orders, _) = r.read(&message).unwrap();
        assert!(matches!(&orders[..], [Order::Event(LiveEvent::News(t)), Order::Picture(p)] if t == "Hi" && p == b"AB"));
        assert!(matches!(&r.read(&json!({"type": "response.cancel"})).unwrap().0[..], [Order::Hush]));
        assert!(r.read(&json!({"type": "response.create"})).unwrap().0.is_empty());
        for bad in [
            json!({"type": "input_audio_buffer.append"}),
            json!({"type": "input_audio_buffer.append", "audio": "QUJD"}),
            json!({"type": "conversation.item.create", "item": {"type": "message", "content": [{"type": "input_audio"}]}}),
            json!({"type": "nonsense"}),
        ] {
            assert!(r.read(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn sound_gets_slower_without_seams() {
        let tone = |hz: f64, rate: usize, n: usize| -> Vec<f32> {
            let w = 2.0 * std::f64::consts::PI * hz / rate as f64;
            (0..n).map(|i| (w * i as f64).sin() as f32).collect()
        };
        let whole = |x: &[f32]| Slower::default().push(x.iter().copied());
        let x = tone(1000.0, SENT_RATE, 24_000);
        let y = whole(&x);
        assert!((15_980..=16_000).contains(&y.len()), "{}", y.len());
        let want = tone(1000.0, RATE, y.len());
        let worst = y[40..].iter().zip(&want[40..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 0.01, "{worst}");
        let mut s = Slower::default();
        let pieces: Vec<f32> = [7, 1, 480, 333]
            .iter()
            .cycle()
            .scan(0, |at, n| {
                let from = *at;
                *at += n;
                (from < x.len()).then(|| s.push(x[from..(*at).min(x.len())].iter().copied()))
            })
            .flatten()
            .collect();
        assert_eq!(pieces, y);
        let loud = whole(&tone(10_000.0, SENT_RATE, 24_000));
        assert!(loud[40..].iter().all(|v| v.abs() < 0.02), "above 8 kHz nothing may be left");
    }
}
