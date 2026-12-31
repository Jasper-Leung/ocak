//! What the client of a live conversation is told, in the words that it knows: OpenBMB's messages, without and with tools, or
//! OpenAI's Realtime API.
use base64::Engine as _;
use ocak_engine::engine::live::{LiveEvent, Silent, SilentPiece};
use serde_json::{json, Value};
use std::sync::{Mutex, MutexGuard, PoisonError};
use tokio::sync::mpsc;

pub(super) type Out = mpsc::UnboundedSender<Value>;

/// Samples per second of the voice.
pub(super) const VOICE_RATE: usize = 24_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Dialect {
    /// OpenBMB's, `response.output.delta`.
    Plain,
    /// OpenBMB's with tools (`fc_duplex`).
    Tools,
    /// OpenAI's Realtime API. `beta`: the names that some messages had before it was final.
    OpenAi { beta: bool },
}

/// A second of the conversation: its number, what the client called its sound, and measurements.
#[derive(Clone)]
pub(super) struct Unit {
    pub(super) index: usize,
    pub(super) input: Value,
    pub(super) metrics: Value,
}

/// A finished call.
pub(super) struct Call {
    pub(super) id: String,
    /// The name and the arguments, or what is wrong with it.
    pub(super) call: Result<(String, Value), String>,
    pub(super) wire: String,
}

/// A reply in OpenAI's messages.
struct Reply {
    id: String,
    /// The spoken item and its place, if there is one.
    item: Option<(String, usize)>,
    text: String,
    /// The items by their place; null until they are finished.
    items: Vec<Value>,
}

#[derive(Default)]
struct State {
    /// What the model said in this turn.
    text: String,
    reply: Option<Reply>,
    /// The client does not want to hear the rest of this turn.
    hushed: bool,
}

pub(super) struct Teller {
    out: Out,
    dialect: Dialect,
    voice: bool,
    state: Mutex<State>,
}

fn id(kind: &str) -> String {
    format!("{kind}_{}", &uuid::Uuid::new_v4().simple().to_string()[..20])
}

fn base64(bytes: &[u8]) -> Value {
    json!(base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn floats(audio: &[f32]) -> Value {
    base64(&audio.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
}

impl Teller {
    pub(super) fn new(out: Out, dialect: Dialect, voice: bool) -> Self {
        Self {
            out,
            dialect,
            voice,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A message to a client that may be gone.
    pub(super) fn send(&self, mut m: Value) {
        if let Dialect::OpenAi { beta } = self.dialect {
            if let Some(old) = m["type"].as_str().filter(|_| beta).and_then(before) {
                m["type"] = json!(old);
            }
            m["event_id"] = json!(id("event"));
        }
        let _ = self.out.send(m);
    }

    /// A second begins, in which the model is told `events`.
    pub(super) fn began(&self, unit: &Unit, events: &[LiveEvent]) {
        if self.dialect != Dialect::Tools {
            return;
        }
        let (mut results, mut news) = (Vec::new(), Vec::new());
        for e in events {
            match e {
                LiveEvent::Result { call, content } => {
                    results.push(json!({"type": "tool_result", "tool_call_id": call, "content": content}));
                }
                LiveEvent::News(content) => news.push(json!({"content": content})),
            }
        }
        self.unit(
            unit,
            "response.unit.started",
            json!({"tool_events": results, "standalone_events": news}),
        );
    }

    fn unit(&self, unit: &Unit, kind: &str, mut m: Value) {
        m["type"] = json!(kind);
        m["unit_index"] = json!(unit.index);
        m["input_id"] = unit.input.clone();
        self.send(m);
    }

    pub(super) fn listens(&self, unit: &Unit) {
        match self.dialect {
            Dialect::Plain => self.unit(unit, "response.output.delta", json!({"kind": "listen", "metrics": unit.metrics})),
            Dialect::Tools => self.unit(unit, "response.spoken.end", json!({"reason": "listen", "full_text": ""})),
            Dialect::OpenAi { .. } => {}
        }
    }

    pub(super) fn text(&self, unit: &Unit, text: &str, end_of_turn: bool) {
        let mut s = self.state();
        s.text.push_str(text);
        let last = end_of_turn && !self.voice;
        match self.dialect {
            Dialect::Plain => {
                let m = json!({"kind": "text", "text": text, "end_of_turn": last, "metrics": unit.metrics});
                self.unit(unit, "response.output.delta", m);
            }
            Dialect::Tools => self.unit(unit, "response.spoken.delta", json!({"steps": [{"kind": "text", "text": text}]})),
            Dialect::OpenAi { .. } => {
                if !s.hushed && !text.is_empty() {
                    let kind = if self.voice { "output_audio_transcript" } else { "output_text" };
                    self.spoken(&mut s, kind, json!(text));
                }
                if last {
                    self.finish(&mut s, "completed");
                }
            }
        }
    }

    pub(super) fn audio(&self, unit: &Unit, audio: &[f32], end_of_turn: bool) {
        let mut s = self.state();
        match self.dialect {
            Dialect::Plain => {
                let mut m = json!({"kind": "audio", "sample_rate": VOICE_RATE, "end_of_turn": end_of_turn, "metrics": unit.metrics});
                m["audio"] = floats(audio);
                self.unit(unit, "response.output.delta", m);
            }
            Dialect::Tools => {
                let m = json!({"steps": [], "audio": floats(audio), "sample_rate": VOICE_RATE});
                self.unit(unit, "response.spoken.delta", m);
            }
            Dialect::OpenAi { .. } => {
                if !s.hushed && !audio.is_empty() {
                    let sound = base64(&ocak_engine::audio::tts::pcm16(audio));
                    self.spoken(&mut s, "output_audio", sound);
                }
                if end_of_turn {
                    self.finish(&mut s, "completed");
                }
            }
        }
    }

    /// The model has said what it had to say in this second.
    pub(super) fn spoke(&self, unit: &Unit, reason: &str) {
        let mut s = self.state();
        if self.dialect == Dialect::Tools {
            self.unit(unit, "response.spoken.end", json!({"reason": reason, "full_text": s.text}));
        }
        if reason == "turn_eos" {
            s.text.clear();
        }
    }

    /// A piece of a thought or a call; `call` is the call's id.
    pub(super) fn silent(&self, unit: &Unit, piece: &SilentPiece, call: &str, thought: &str) {
        if self.dialect != Dialect::Tools {
            return;
        }
        let (name, id) = match piece.kind {
            Silent::Think => ("think", json!({})),
            Silent::Call => ("tool_call", json!({"tool_call_id": call})),
        };
        if piece.begins {
            self.unit(unit, &format!("response.{name}.begin"), id.clone());
        }
        if !piece.text.is_empty() {
            let mut m = id.clone();
            m["steps"] = json!([{"kind": "text", "text": piece.text}]);
            self.unit(unit, &format!("response.{name}.delta"), m);
        }
        if piece.ends && piece.kind == Silent::Think {
            self.unit(unit, "response.think.end", json!({"full_text": thought}));
        }
    }

    pub(super) fn called(&self, unit: &Unit, c: &Call) {
        match self.dialect {
            Dialect::Plain => {}
            Dialect::Tools => {
                let mut m = json!({"tool_call_id": c.id, "full_text": c.wire});
                match &c.call {
                    Ok((name, arguments)) => m["call"] = json!({"name": name, "arguments": arguments}),
                    Err(e) => m["error"] = json!(e),
                }
                self.unit(unit, "response.tool_call.done", m);
            }
            Dialect::OpenAi { .. } => {
                // A call that cannot be made is the model's to repair: it is told so.
                let Ok((name, arguments)) = &c.call else { return };
                let mut s = self.state();
                let alone = s.reply.is_none();
                let reply = self.reply(&mut s);
                let index = reply.items.len();
                reply.items.push(Value::Null);
                let (rid, item) = (reply.id.clone(), id("item"));
                let made = |status: &str, arguments: &str| {
                    json!({"id": item, "object": "realtime.item", "type": "function_call", "status": status, "call_id": c.id,
                        "name": name, "arguments": arguments})
                };
                let arguments = arguments.to_string();
                self.send(json!({"type": "response.output_item.added", "response_id": rid, "output_index": index, "item": made("in_progress", "")}));
                self.send(json!({"type": "conversation.item.added", "previous_item_id": null, "item": made("in_progress", "")}));
                let part = json!({"response_id": rid, "item_id": item, "output_index": index, "call_id": c.id});
                let mut m = part.clone();
                (m["type"], m["delta"]) = (json!("response.function_call_arguments.delta"), json!(arguments));
                self.send(m);
                let mut m = part;
                (m["type"], m["name"], m["arguments"]) = (json!("response.function_call_arguments.done"), json!(name), json!(arguments));
                self.send(m);
                let done = made("completed", &arguments);
                self.send(json!({"type": "response.output_item.done", "response_id": rid, "output_index": index, "item": done}));
                self.send(json!({"type": "conversation.item.done", "previous_item_id": null, "item": done}));
                self.reply(&mut s).items[index] = done;
                if alone {
                    self.finish(&mut s, "completed");
                }
            }
        }
    }

    /// The silent part of a second is over: `eos`, `no_action` or `budget_reached`.
    pub(super) fn rests(&self, unit: &Unit, reason: &str) {
        if self.dialect == Dialect::Tools {
            self.unit(unit, "response.non_spoken.end", json!({"reason": reason}));
        }
    }

    pub(super) fn committed(&self, unit: &Unit) {
        if self.dialect == Dialect::Tools {
            self.unit(unit, "response.unit.committed", json!({"metrics": unit.metrics}));
        }
    }

    /// The client has heard enough of what the model is saying.
    pub(super) fn hush(&self) {
        let mut s = self.state();
        if s.reply.is_some() {
            self.finish(&mut s, "cancelled");
            s.hushed = true;
        }
    }

    /// The reply that is going on, or a new one.
    fn reply<'a>(&self, s: &'a mut State) -> &'a mut Reply {
        s.reply.get_or_insert_with(|| {
            let id = id("resp");
            let r = json!({"id": id, "object": "realtime.response", "status": "in_progress", "output": []});
            self.send(json!({"type": "response.created", "response": r}));
            Reply {
                id,
                item: None,
                text: String::new(),
                items: Vec::new(),
            }
        })
    }

    fn part(&self, transcript: &str) -> Value {
        match self.voice {
            true => json!({"type": "output_audio", "transcript": transcript}),
            false => json!({"type": "output_text", "text": transcript}),
        }
    }

    fn spoken(&self, s: &mut State, kind: &str, delta: Value) {
        let reply = self.reply(s);
        let rid = reply.id.clone();
        if reply.item.is_none() {
            let (item, index) = (id("item"), reply.items.len());
            reply.items.push(Value::Null);
            let made = json!({"id": item, "object": "realtime.item", "type": "message", "role": "assistant", "status": "in_progress", "content": []});
            self.send(json!({"type": "response.output_item.added", "response_id": rid, "output_index": index, "item": made}));
            self.send(json!({"type": "conversation.item.added", "previous_item_id": null, "item": made}));
            self.send(
                json!({"type": "response.content_part.added", "response_id": rid, "item_id": item, "output_index": index,
                "content_index": 0, "part": self.part("")}),
            );
            reply.item = Some((item, index));
        }
        if kind != "output_audio" {
            reply.text.push_str(delta.as_str().unwrap_or(""));
        }
        let (item, index) = reply.item.clone().unwrap_or_default();
        self.send(
            json!({"type": format!("response.{kind}.delta"), "response_id": rid, "item_id": item, "output_index": index,
            "content_index": 0, "delta": delta}),
        );
    }

    fn finish(&self, s: &mut State, status: &str) {
        s.hushed = false;
        let Some(mut reply) = s.reply.take() else { return };
        if let Some((item, index)) = reply.item.take() {
            let at =
                |kind: &str| json!({"type": kind, "response_id": reply.id, "item_id": item, "output_index": index, "content_index": 0});
            if self.voice {
                self.send(at("response.output_audio.done"));
                let mut m = at("response.output_audio_transcript.done");
                m["transcript"] = json!(reply.text);
                self.send(m);
            } else {
                let mut m = at("response.output_text.done");
                m["text"] = json!(reply.text);
                self.send(m);
            }
            let mut m = at("response.content_part.done");
            m["part"] = self.part(&reply.text);
            self.send(m);
            let state = if status == "completed" { "completed" } else { "incomplete" };
            let made = json!({"id": item, "object": "realtime.item", "type": "message", "role": "assistant", "status": state,
                "content": [self.part(&reply.text)]});
            self.send(json!({"type": "response.output_item.done", "response_id": reply.id, "output_index": index, "item": made}));
            self.send(json!({"type": "conversation.item.done", "previous_item_id": null, "item": made}));
            reply.items[index] = made;
        }
        let r = json!({"id": reply.id, "object": "realtime.response", "status": status, "output": reply.items, "usage": null});
        self.send(json!({"type": "response.done", "response": r}));
    }
}

/// What a message of OpenAI's was called before the API was final.
fn before(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "response.output_audio.delta" => "response.audio.delta",
        "response.output_audio.done" => "response.audio.done",
        "response.output_audio_transcript.delta" => "response.audio_transcript.delta",
        "response.output_audio_transcript.done" => "response.audio_transcript.done",
        "response.output_text.delta" => "response.text.delta",
        "response.output_text.done" => "response.text.done",
        "conversation.item.added" => "conversation.item.created",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(dialect: Dialect, voice: bool, f: impl FnOnce(&Teller, &Unit)) -> Vec<Value> {
        let (out, mut rx) = mpsc::unbounded_channel();
        let unit = Unit {
            index: 3,
            input: json!("a"),
            metrics: json!({}),
        };
        f(&Teller::new(out, dialect, voice), &unit);
        std::iter::from_fn(|| rx.try_recv().ok()).collect()
    }

    fn kinds(m: &[Value]) -> Vec<&str> {
        m.iter().map(|m| m["type"].as_str().unwrap()).collect()
    }

    fn call(call: Result<(String, Value), String>) -> Call {
        Call {
            id: "call_1".into(),
            call,
            wire: "<function".into(),
        }
    }

    #[test]
    fn openai_gets_whole_replies() {
        let weather = || call(Ok(("weather".into(), json!({"city": "Izmir"}))));
        let m = told(Dialect::OpenAi { beta: false }, true, |t, u| {
            t.began(u, &[]);
            t.listens(u);
            t.text(u, "One ", false);
            t.audio(u, &[0.5; 4], false);
            t.called(u, &weather());
            t.text(u, "moment.", true);
            t.audio(u, &[0.5; 4], true);
            t.spoke(u, "turn_eos");
        });
        assert_eq!(kinds(&m)[..2], ["response.created", "response.output_item.added"]);
        let done = m.last().unwrap();
        assert_eq!(
            (&done["type"], &done["response"]["status"]),
            (&json!("response.done"), &json!("completed"))
        );
        let items = done["response"]["output"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        for m in m.iter().filter(|m| m["type"] == "response.output_item.added") {
            assert_eq!(items[m["output_index"].as_u64().unwrap() as usize]["id"], m["item"]["id"]);
        }
        let speech = items.iter().find(|i| i["type"] == "message").unwrap();
        assert_eq!(speech["content"][0]["transcript"], "One moment.");
        let args = m.iter().find(|m| m["type"] == "response.function_call_arguments.done").unwrap();
        assert_eq!(
            (&args["name"], &args["arguments"]),
            (&json!("weather"), &json!("{\"city\":\"Izmir\"}"))
        );
        assert_eq!(m.iter().filter(|m| m["type"] == "response.created").count(), 1);
        assert!(m.iter().all(|m| m["event_id"].is_string()));

        // Without speech a call is a reply of its own; one that cannot be made is none.
        let m = told(Dialect::OpenAi { beta: false }, true, |t, u| {
            t.called(u, &call(Err("no such tool".into())));
            t.called(u, &weather());
        });
        assert_eq!((kinds(&m)[0], *kinds(&m).last().unwrap()), ("response.created", "response.done"));

        // After `response.cancel` the rest of the turn is not sent, the next one is.
        let m = told(Dialect::OpenAi { beta: true }, false, |t, u| {
            t.text(u, "a", false);
            t.hush();
            t.text(u, "b", false);
            t.text(u, "c", true);
            t.text(u, "d", true);
        });
        let texts: Vec<_> = m
            .iter()
            .filter(|m| m["type"] == "response.text.delta")
            .map(|m| m["delta"].clone())
            .collect();
        assert_eq!(texts, [json!("a"), json!("d")]);
        let ends: Vec<_> = m
            .iter()
            .filter(|m| m["type"] == "response.done")
            .map(|m| m["response"]["status"].clone())
            .collect();
        assert_eq!(ends, [json!("cancelled"), json!("completed")]);
    }

    #[test]
    fn openbmb_gets_every_second() {
        let piece = |begins, text: &str, ends| SilentPiece {
            kind: Silent::Call,
            begins,
            text: text.into(),
            ends,
        };
        let m = told(Dialect::Tools, true, |t, u| {
            let result = LiveEvent::Result {
                call: "call_0".into(),
                content: "42".into(),
            };
            t.began(u, &[result, LiveEvent::News("rain".into())]);
            t.listens(u);
            t.silent(u, &piece(true, "<f", false), "call_1", "");
            t.silent(u, &piece(false, ">", true), "call_1", "");
            t.called(u, &call(Err("no such tool".into())));
            t.rests(u, "eos");
            t.committed(u);
        });
        assert_eq!(
            kinds(&m),
            [
                "response.unit.started",
                "response.spoken.end",
                "response.tool_call.begin",
                "response.tool_call.delta",
                "response.tool_call.delta",
                "response.tool_call.done",
                "response.non_spoken.end",
                "response.unit.committed"
            ]
        );
        assert_eq!(m[0]["tool_events"][0]["tool_call_id"], "call_0");
        assert_eq!((&m[1]["reason"], &m[3]["steps"][0]["text"]), (&json!("listen"), &json!("<f")));
        assert!(m.iter().all(|m| m["unit_index"] == 3 && m["input_id"] == "a"));

        let m = told(Dialect::Plain, true, |t, u| {
            t.began(u, &[]);
            t.text(u, "Hi", true);
            t.audio(u, &[0.0; 2], true);
            t.committed(u);
        });
        assert_eq!(kinds(&m), ["response.output.delta"; 2]);
        assert_eq!((&m[0]["end_of_turn"], &m[1]["end_of_turn"]), (&json!(false), &json!(true)));
    }
}
