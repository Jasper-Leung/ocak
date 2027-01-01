//! OpenAI Responses API (`/v1/responses`) on top of the chat route: the request becomes the chat request that asks the
//! same, the chat reply becomes Responses items and events. Nothing is stored: `input` carries the whole conversation.
use super::{chat_completions, oai_error, unix_now, ChatReq};
use crate::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

/// Fields that mean the same in both APIs.
const SAME_IN_CHAT: [&str; 11] = [
    "model",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "stop",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
];

/// The value of a field that is present and not null.
fn given<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| !x.is_null())
}

fn str_at<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

/// The texts of a list of parts (`output_text`, `summary_text`, `refusal`, ...).
fn part_texts(parts: Option<&Value>) -> Vec<&str> {
    parts
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|p| p.get("text").or_else(|| p.get("refusal")).and_then(Value::as_str))
        .collect()
}

/// A content part in the chat API's form, which bridged servers need too.
fn chat_part(p: &Value) -> Value {
    match str_at(p, "type") {
        "input_text" | "output_text" => json!({ "type": "text", "text": str_at(p, "text") }),
        "input_image" if p.get("image_url").is_some_and(Value::is_string) => {
            json!({ "type": "image_url", "image_url": { "url": p["image_url"] } })
        }
        _ => p.clone(),
    }
}

fn chat_content(content: Option<&Value>) -> Option<Value> {
    match content? {
        Value::String(t) => Some(json!(t)),
        Value::Array(parts) => Some(parts.iter().map(chat_part).collect()),
        _ => None,
    }
}

/// The conversation as chat messages.
#[derive(Default)]
struct Messages {
    list: Vec<Value>,
    /// Reasoning items that wait for the answer they belong to.
    thought: Vec<String>,
}

impl Messages {
    /// The assistant message being put together: the text and the calls of one answer share it.
    fn answer(&mut self) -> &mut Value {
        if self.list.last().is_none_or(|m| m["role"] != "assistant") {
            self.list.push(json!({ "role": "assistant", "content": "" }));
        }
        let m = self.list.last_mut().expect("just pushed");
        if !self.thought.is_empty() {
            let before = m.get("reasoning_content").and_then(Value::as_str).map(str::to_string);
            let all: Vec<String> = before.into_iter().chain(std::mem::take(&mut self.thought)).collect();
            m["reasoning_content"] = json!(all.join("\n\n"));
        }
        m
    }

    fn push(&mut self, m: Value) {
        // Reasoning without an answer (a reply that was cut off) does not belong to the next one.
        self.thought.clear();
        self.list.push(m);
    }

    /// `instructions` and the system messages after it become one: many chat templates take a single system message.
    fn system(&mut self, role: &str, content: Value) {
        let text = match &content {
            Value::Array(parts) if parts.iter().all(|p| p["type"] == "text") => Some(part_texts(Some(&content)).join("\n")),
            v => v.as_str().map(str::to_string),
        };
        if let (Some(t), Some(Value::String(before))) = (
            &text,
            self.list.last_mut().filter(|m| m["role"] == "system").map(|m| &mut m["content"]),
        ) {
            before.push_str("\n\n");
            before.push_str(t);
            return;
        }
        match text {
            Some(t) => self.push(json!({ "role": "system", "content": t })),
            None => self.push(json!({ "role": role, "content": content })),
        }
    }

    fn item(&mut self, it: &Value) -> Result<(), String> {
        match str_at(it, "type") {
            "reasoning" => {
                let full = part_texts(it.get("content"));
                let parts = if full.is_empty() { part_texts(it.get("summary")) } else { full };
                self.thought.extend(parts.into_iter().map(str::to_string));
            }
            "function_call" => {
                let name = str_at(it, "name");
                if name.is_empty() {
                    return Err("a function_call has no name".into());
                }
                let args = match given(it, "arguments") {
                    Some(Value::String(a)) => a.clone(),
                    Some(a) => a.to_string(),
                    None => "{}".into(),
                };
                let call = json!({ "id": str_at(it, "call_id"), "type": "function", "function": { "name": name, "arguments": args } });
                let m = self.answer();
                match m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                    Some(calls) => calls.push(call),
                    None => m["tool_calls"] = json!([call]),
                }
            }
            "function_call_output" => {
                let content = chat_content(it.get("output")).ok_or("a function_call_output's output must be text or a list of parts")?;
                self.push(json!({ "role": "tool", "tool_call_id": str_at(it, "call_id"), "content": content }));
            }
            "" | "message" => {
                let content = chat_content(it.get("content")).ok_or("a message's content must be text or a list of parts")?;
                match str_at(it, "role") {
                    "assistant" => {
                        let text = match it["content"].as_str() {
                            Some(t) => t.to_string(),
                            None => part_texts(it.get("content")).concat(),
                        };
                        let m = self.answer();
                        m["content"] = json!(format!("{}{text}", str_at(m, "content")));
                    }
                    "user" => self.push(json!({ "role": "user", "content": content })),
                    role @ ("system" | "developer") => self.system(role, content),
                    role => return Err(format!("a message with the role '{role}' is not supported")),
                }
            }
            t => return Err(format!("input items of type '{t}' are not supported")),
        }
        Ok(())
    }
}

/// The function tools in the chat API's form. Tools that OpenAI runs itself (web search, ...) are left out: agents send
/// them with every request.
fn chat_tools(tools: &Value) -> Result<Vec<Value>, String> {
    let tools = tools.as_array().ok_or("'tools' must be a list")?;
    tools
        .iter()
        .filter(|t| t["type"] == "function")
        .map(|t| {
            if str_at(t, "name").is_empty() {
                return Err("a function tool has no name".to_string());
            }
            let f: Map<String, Value> = ["name", "description", "parameters", "strict"]
                .iter()
                .filter_map(|k| Some((k.to_string(), given(t, k)?.clone())))
                .collect();
            Ok(json!({ "type": "function", "function": f }))
        })
        .collect()
}

/// The chat request that asks the same as this Responses request.
fn to_chat(b: &Value) -> Result<Value, String> {
    for k in ["previous_response_id", "conversation", "prompt"] {
        if given(b, k).is_some() {
            return Err(format!(
                "'{k}' is not supported: nothing is stored, send the whole conversation in 'input'"
            ));
        }
    }
    if b["background"] == true {
        return Err("'background' is not supported".into());
    }
    let mut msgs = Messages::default();
    match given(b, "instructions") {
        None => {}
        Some(Value::String(t)) if t.is_empty() => {}
        Some(Value::String(t)) => msgs.push(json!({ "role": "system", "content": t })),
        Some(_) => return Err("'instructions' must be text".into()),
    }
    match b.get("input") {
        Some(Value::String(t)) => msgs.push(json!({ "role": "user", "content": t })),
        Some(Value::Array(items)) => items.iter().try_for_each(|it| msgs.item(it))?,
        _ => return Err("'input' must be text or a list of items".into()),
    }
    let mut c = json!({ "messages": msgs.list, "stream_options": { "include_usage": true } });
    for k in SAME_IN_CHAT {
        if let Some(v) = given(b, k) {
            c[k] = v.clone();
        }
    }
    if let Some(n) = given(b, "max_output_tokens") {
        c["max_completion_tokens"] = n.clone();
    }
    if let Some(e) = b.get("reasoning").and_then(|r| given(r, "effort")) {
        c["reasoning_effort"] = e.clone();
    }
    if let Some(tools) = given(b, "tools") {
        c["tools"] = json!(chat_tools(tools)?);
    }
    if let Some(t) = given(b, "tool_choice") {
        // Any other kind goes on as it is: the chat route refuses what it cannot do.
        c["tool_choice"] = if t["type"] == "function" {
            json!({ "type": "function", "function": { "name": t["name"] } })
        } else {
            t.clone()
        };
    }
    if let Some(f) = b.get("text").and_then(|t| given(t, "format")) {
        c["response_format"] = match str_at(f, "type") {
            "json_schema" => {
                let schema = given(f, "schema").ok_or("text.format json_schema needs a schema")?;
                json!({ "type": "json_schema", "json_schema": { "name": str_at(f, "name"), "schema": schema } })
            }
            t @ ("text" | "json_object") => json!({ "type": t }),
            t => return Err(format!("text.format type '{t}' is not supported")),
        };
    }
    Ok(c)
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Reasoning,
    Message,
}

impl Kind {
    fn id_prefix(self) -> &'static str {
        match self {
            Kind::Reasoning => "rs",
            Kind::Message => "msg",
        }
    }

    /// The names of the part events, of the text events and of the part's index.
    fn names(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Kind::Reasoning => ("reasoning_summary_part", "reasoning_summary_text", "summary_index"),
            Kind::Message => ("content_part", "output_text", "content_index"),
        }
    }

    fn part(self, text: &str) -> Value {
        match self {
            Kind::Reasoning => json!({ "type": "summary_text", "text": text }),
            Kind::Message => json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] }),
        }
    }

    fn item(self, id: &str, status: &str, parts: Vec<Value>) -> Value {
        match self {
            Kind::Reasoning => json!({ "type": "reasoning", "id": id, "status": status, "summary": parts }),
            Kind::Message => json!({ "type": "message", "id": id, "status": status, "role": "assistant", "content": parts }),
        }
    }
}

#[derive(Default)]
struct Call {
    id: String,
    name: String,
    args: String,
}

/// Turns the pieces of one answer into Responses items, and the events that announce them.
struct Writer {
    key: String,
    /// The response object without what the answer adds to it.
    head: Value,
    /// Events not sent yet.
    events: Vec<Value>,
    seq: u64,
    done: Vec<Value>,
    open: Option<(Kind, String)>,
    text: String,
}

impl Writer {
    fn new(key: &str, made: u64, model: &str, request: &Value) -> Self {
        let or = |k: &str, default: Value| given(request, k).cloned().unwrap_or(default);
        let head = json!({
            "id": format!("resp_{key}"),
            "object": "response",
            "created_at": made,
            "model": model,
            "instructions": or("instructions", Value::Null),
            "max_output_tokens": or("max_output_tokens", Value::Null),
            "metadata": or("metadata", json!({})),
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "store": false,
            "temperature": or("temperature", Value::Null),
            "tool_choice": or("tool_choice", json!("auto")),
            "tools": or("tools", json!([])),
            "top_p": or("top_p", Value::Null)
        });
        Self {
            key: key.into(),
            head,
            events: Vec::new(),
            seq: 0,
            done: Vec::new(),
            open: None,
            text: String::new(),
        }
    }

    fn event(&mut self, kind: &str, mut fields: Value) {
        fields["type"] = json!(format!("response.{kind}"));
        fields["sequence_number"] = json!(self.seq);
        self.seq += 1;
        self.events.push(fields);
    }

    fn response(&self, status: &str) -> Value {
        let mut r = self.head.clone();
        r["status"] = json!(status);
        r["output"] = json!(self.done);
        for k in ["error", "incomplete_details", "usage"] {
            r[k] = Value::Null;
        }
        r
    }

    fn item_id(&self, prefix: &str) -> String {
        format!("{prefix}_{}_{}", self.key, self.done.len())
    }

    /// An event about the open item's part.
    fn part_event(&mut self, kind: &str, (k, id): (Kind, &str), field: &str, v: Value) {
        let mut e = json!({ "item_id": id, "output_index": self.done.len() });
        e[k.names().2] = json!(0);
        e[field] = v;
        if field != "part" && k == Kind::Message {
            e["logprobs"] = json!([]);
        }
        self.event(kind, e);
    }

    fn item_done(&mut self, item: Value) {
        self.event("output_item.done", json!({ "output_index": self.done.len(), "item": item }));
        self.done.push(item);
    }

    fn start(&mut self) {
        let r = self.response("in_progress");
        self.event("created", json!({ "response": r }));
        self.event("in_progress", json!({ "response": r }));
    }

    fn write(&mut self, k: Kind, t: &str) {
        if t.is_empty() {
            return;
        }
        let (part, text, _) = k.names();
        let id = match self.open.take() {
            Some((open, id)) if open == k => id,
            other => {
                self.open = other;
                self.close("completed");
                let id = self.item_id(k.id_prefix());
                let item = k.item(&id, "in_progress", Vec::new());
                self.event("output_item.added", json!({ "output_index": self.done.len(), "item": item }));
                self.part_event(&format!("{part}.added"), (k, &id), "part", k.part(""));
                id
            }
        };
        self.text.push_str(t);
        self.part_event(&format!("{text}.delta"), (k, &id), "delta", json!(t));
        self.open = Some((k, id));
    }

    /// Ends the item being written, if there is one.
    fn close(&mut self, status: &str) {
        let Some((k, id)) = self.open.take() else { return };
        let full = std::mem::take(&mut self.text);
        let (part, text, _) = k.names();
        self.part_event(&format!("{text}.done"), (k, &id), "text", json!(full));
        self.part_event(&format!("{part}.done"), (k, &id), "part", k.part(&full));
        self.item_done(k.item(&id, status, vec![k.part(&full)]));
    }

    fn call(&mut self, c: &Call, status: &str) {
        self.close("completed");
        let (id, n) = (self.item_id("fc"), self.done.len());
        let call_id = if c.id.is_empty() {
            format!("call_{}_{n}", self.key)
        } else {
            c.id.clone()
        };
        let item = |status: &str, args: &str| json!({ "type": "function_call", "id": id, "call_id": call_id, "name": c.name, "arguments": args, "status": status });
        self.event("output_item.added", json!({ "output_index": n, "item": item("in_progress", "") }));
        self.event(
            "function_call_arguments.delta",
            json!({ "item_id": id, "output_index": n, "delta": c.args }),
        );
        self.event(
            "function_call_arguments.done",
            json!({ "item_id": id, "output_index": n, "name": c.name, "arguments": c.args }),
        );
        self.item_done(item(status, &c.args));
    }

    /// The answer is complete, or cut off by the token limit. Returns the whole response.
    fn finish(&mut self, reason: &str, calls: &BTreeMap<u64, Call>, usage: &Value) -> Value {
        let cut = reason == "length";
        let status = if cut { "incomplete" } else { "completed" };
        if calls.is_empty() {
            self.close(status);
        }
        for c in calls.values() {
            self.call(c, status);
        }
        let mut r = self.response(status);
        if cut {
            r["incomplete_details"] = json!({ "reason": "max_output_tokens" });
        }
        if usage.is_object() {
            let n = |p: &str| usage.pointer(p).and_then(Value::as_u64).unwrap_or(0);
            let (prompt, written) = (n("/prompt_tokens"), n("/completion_tokens"));
            r["usage"] = json!({
                "input_tokens": prompt,
                "input_tokens_details": {
                    "cached_tokens": n("/prompt_tokens_details/cached_tokens"),
                    "cache_write_tokens": 0
                },
                "output_tokens": written,
                // The chat route counts neither these nor the cache writes; the SDKs' types need both fields.
                "output_tokens_details": { "reasoning_tokens": 0 },
                "total_tokens": prompt + written
            });
        }
        self.event(status, json!({ "response": r }));
        r
    }

    fn failed(&mut self, why: &str) {
        self.close("incomplete");
        let mut r = self.response("failed");
        r["error"] = json!({ "code": "server_error", "message": why });
        self.event("failed", json!({ "response": r }));
    }
}

/// Adds the calls of a chat message or of a stream chunk, where the arguments of one call can come in pieces.
fn add_calls(calls: &mut BTreeMap<u64, Call>, message: &Value) {
    for (i, tc) in message["tool_calls"].as_array().into_iter().flatten().enumerate() {
        let c = calls.entry(tc["index"].as_u64().unwrap_or(i as u64)).or_default();
        if c.id.is_empty() {
            c.id = str_at(tc, "id").to_string();
        }
        c.name.push_str(str_at(&tc["function"], "name"));
        c.args.push_str(str_at(&tc["function"], "arguments"));
    }
}

/// A whole chat completion as a response object.
fn whole_response(mut w: Writer, chat: &Value) -> Value {
    let choice = &chat["choices"][0];
    let mut calls = BTreeMap::new();
    w.write(Kind::Reasoning, str_at(&choice["message"], "reasoning_content"));
    w.write(Kind::Message, str_at(&choice["message"], "content"));
    add_calls(&mut calls, &choice["message"]);
    w.finish(str_at(choice, "finish_reason"), &calls, &chat["usage"])
}

/// Sends the events written so far; false when the client is gone.
async fn send(w: &mut Writer, tx: &mpsc::Sender<Value>) -> bool {
    for e in std::mem::take(&mut w.events) {
        if tx.send(e).await.is_err() {
            return false;
        }
    }
    true
}

/// Turns the chat route's SSE stream (our own or a bridged server's) into Responses events.
async fn relay<S, E>(mut chat: S, tx: mpsc::Sender<Value>, mut w: Writer)
where
    S: futures::Stream<Item = Result<Bytes, E>> + Unpin,
{
    w.start();
    if !send(&mut w, &tx).await {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut calls = BTreeMap::new();
    let (mut finish, mut usage) = (None, Value::Null);
    'stream: loop {
        // Returning drops the chat stream, which cancels the request, also while it waits for its turn.
        let chunk = tokio::select! {
            c = chat.next() => c,
            _ = tx.closed() => return,
        };
        let Some(Ok(bytes)) = chunk else { break };
        buf.extend_from_slice(&bytes);
        let whole = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        let lines: Vec<u8> = buf.drain(..whole).collect();
        for line in String::from_utf8_lossy(&lines).lines() {
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                break 'stream;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(e) = given(&v, "error") {
                w.failed(e["message"].as_str().unwrap_or("generation failed"));
                send(&mut w, &tx).await;
                return;
            }
            if let Some(u) = given(&v, "usage") {
                usage = u.clone();
            }
            let choice = &v["choices"][0];
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
            w.write(Kind::Reasoning, str_at(&choice["delta"], "reasoning_content"));
            w.write(Kind::Message, str_at(&choice["delta"], "content"));
            add_calls(&mut calls, &choice["delta"]);
        }
        if !send(&mut w, &tx).await {
            return;
        }
    }
    match finish {
        Some(f) => {
            w.finish(&f, &calls, &usage);
        }
        None => w.failed("the model's reply ended before it was finished"),
    }
    send(&mut w, &tx).await;
}

pub(crate) async fn responses(State(st): State<Arc<AppState>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let chat = to_chat(&body).and_then(|c| serde_json::from_value::<ChatReq>(c).map_err(|e| format!("invalid request: {e}")));
    let req = match chat {
        Ok(r) => r,
        Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
    };
    let stream = req.stream;
    let model = st.find_model(&req.model).map_or_else(|| req.model.clone(), |e| e.id);
    let w = Writer::new(&Uuid::new_v4().simple().to_string(), unix_now(), &model, &body);
    let chat = chat_completions(State(st), headers, crate::body::Body(req)).await;
    if !chat.status().is_success() {
        return chat;
    }
    if stream {
        let (tx, rx) = mpsc::channel(1024);
        tokio::spawn(relay(chat.into_body().into_data_stream(), tx, w));
        let events = ReceiverStream::new(rx).map(|e| Ok::<_, Infallible>(Event::default().event(str_at(&e, "type")).data(e.to_string())));
        return Sse::new(events).keep_alive(KeepAlive::default()).into_response();
    }
    let chat = match axum::body::to_bytes(chat.into_body(), usize::MAX).await {
        Ok(b) => serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    match chat {
        Ok(v) => Json(whole_response(w, &v)).into_response(),
        Err(e) => oai_error(StatusCode::BAD_GATEWAY, format!("bad chat reply: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(b: Value) -> Vec<Value> {
        to_chat(&b).unwrap()["messages"].as_array().unwrap().clone()
    }

    #[test]
    fn a_text_input_becomes_a_chat_request() {
        let c = to_chat(&json!({
            "model": "m", "instructions": "Be brief.", "input": "Hi", "max_output_tokens": 50,
            "reasoning": { "effort": "medium" }, "stream": true, "previous_response_id": null, "text": { "format": null }
        }))
        .unwrap();
        assert_eq!(
            c,
            json!({
                "model": "m", "stream": true, "stream_options": { "include_usage": true }, "max_completion_tokens": 50,
                "reasoning_effort": "medium",
                "messages": [{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "Hi" }]
            })
        );
    }

    #[test]
    fn one_answer_with_reasoning_text_and_calls_is_one_message() {
        let m = messages(json!({ "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "Weather?" }] },
            { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "Need a tool." }] },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Checking." }] },
            { "type": "function_call", "call_id": "c1", "name": "weather", "arguments": "{\"city\":\"Oslo\"}" },
            { "type": "function_call", "call_id": "c2", "name": "time", "arguments": null },
            { "type": "function_call_output", "call_id": "c1", "output": "Rain" }
        ] }));
        assert_eq!(m.len(), 3);
        assert_eq!(m[1]["content"], "Checking.");
        assert_eq!(m[1]["reasoning_content"], "Need a tool.");
        assert_eq!(m[1]["tool_calls"][0]["function"]["name"], "weather");
        assert_eq!(m[1]["tool_calls"][1]["function"]["arguments"], "{}");
        assert_eq!(m[2], json!({ "role": "tool", "tool_call_id": "c1", "content": "Rain" }));
    }

    #[test]
    fn reasoning_of_a_cut_off_reply_does_not_move_to_the_next_answer() {
        let m = messages(json!({ "input": [
            { "role": "user", "content": "A" },
            { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "about A" }] },
            { "role": "user", "content": "B" },
            { "role": "assistant", "content": "b" }
        ] }));
        assert_eq!(m[2], json!({ "role": "assistant", "content": "b" }));
    }

    #[test]
    fn instructions_and_a_developer_message_are_one_system_message() {
        let m = messages(json!({ "instructions": "Be brief.", "input": [
            { "role": "developer", "content": [{ "type": "input_text", "text": "Rules." }] },
            { "role": "user", "content": "Hi" }
        ] }));
        assert_eq!(m[0], json!({ "role": "system", "content": "Be brief.\n\nRules." }));
        assert_eq!(m[1]["role"], "user");
    }

    #[test]
    fn parts_take_the_chat_form() {
        let m = messages(json!({ "input": [{ "role": "user", "content": [
            { "type": "input_text", "text": "What is it?" }, { "type": "input_image", "image_url": "data:x", "detail": "auto" }
        ] }] }));
        assert_eq!(
            m[0]["content"],
            json!([{ "type": "text", "text": "What is it?" }, { "type": "image_url", "image_url": { "url": "data:x" } }])
        );
    }

    #[test]
    fn tools_and_formats_take_the_chat_form() {
        let c = to_chat(&json!({
            "input": "a",
            "tools": [{ "type": "function", "name": "f", "parameters": { "type": "object" }, "strict": true }, { "type": "web_search" }],
            "tool_choice": { "type": "function", "name": "f" },
            "text": { "format": { "type": "json_schema", "name": "x", "schema": { "type": "object" } } }
        }))
        .unwrap();
        let f = json!({ "name": "f", "parameters": { "type": "object" }, "strict": true });
        assert_eq!(c["tools"], json!([{ "type": "function", "function": f }]));
        assert_eq!(c["tool_choice"]["function"]["name"], "f");
        assert_eq!(c["response_format"]["json_schema"]["schema"]["type"], "object");
        // Not read as "auto": the chat route answers 400.
        let c = to_chat(&json!({ "input": "a", "tool_choice": { "type": "web_search" } })).unwrap();
        assert_eq!(c["tool_choice"]["type"], "web_search");
    }

    #[test]
    fn what_cannot_be_done_is_refused() {
        for bad in [
            json!({}),
            json!({ "input": "a", "previous_response_id": "resp_1" }),
            json!({ "input": "a", "prompt": { "id": "pmpt_1" } }),
            json!({ "input": "a", "background": true }),
            json!({ "input": "a", "tools": [{ "type": "function", "function": { "name": "f" } }] }),
            json!({ "input": "a", "text": { "format": { "type": "grammar" } } }),
            json!({ "input": [{ "type": "item_reference", "id": "x" }] }),
            json!({ "input": [{ "role": "tool", "content": "x" }] }),
            json!({ "input": [{ "type": "function_call", "arguments": "{}" }] }),
        ] {
            assert!(to_chat(&bad).is_err(), "{bad}");
        }
    }

    fn writer() -> Writer {
        Writer::new("k", 7, "m", &json!({ "tools": [{ "type": "function", "name": "f" }] }))
    }

    fn sse(v: Value) -> Vec<u8> {
        format!("data: {v}\r\n\r\n").into_bytes()
    }

    fn delta(d: Value) -> Vec<u8> {
        sse(json!({ "choices": [{ "delta": d, "finish_reason": null }] }))
    }

    async fn relayed(chunks: Vec<Vec<u8>>) -> Vec<Value> {
        let (tx, mut rx) = mpsc::channel(128);
        let chat = futures::stream::iter(chunks.into_iter().map(|c| Ok::<_, Infallible>(Bytes::from(c))));
        relay(chat, tx, writer()).await;
        let mut events = Vec::new();
        while let Some(e) = rx.recv().await {
            events.push(e);
        }
        events
    }

    #[tokio::test]
    async fn a_chat_stream_becomes_events_in_order() {
        let mut stream = delta(json!({ "reasoning_content": "hm" }));
        stream.extend(delta(json!({ "content": "При" })));
        stream.extend(delta(json!({ "content": "віт" })));
        // A bridged server sends the arguments of a call in pieces.
        let call = |id: Value, name: Value, args: &str| {
            delta(json!({ "tool_calls": [{ "index": 0, "id": id, "function": { "name": name, "arguments": args } }] }))
        };
        stream.extend(call(json!("call_1"), json!("f"), "{\"a\""));
        stream.extend(call(Value::Null, Value::Null, ":1}"));
        stream.extend(sse(json!({ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }] })));
        stream.extend(sse(json!({ "choices": [], "usage": {
            "prompt_tokens": 10, "completion_tokens": 6, "prompt_tokens_details": { "cached_tokens": 4 } } })));
        stream.extend(b"data: [DONE]\n\n");
        // One byte at a time, so that letters and lines are split too.
        let events = relayed(stream.iter().map(|&b| vec![b]).collect()).await;
        let types: Vec<&str> = events.iter().map(|e| str_at(e, "type").trim_start_matches("response.")).collect();
        assert_eq!(
            types,
            [
                "created",
                "in_progress",
                "output_item.added",
                "reasoning_summary_part.added",
                "reasoning_summary_text.delta",
                "reasoning_summary_text.done",
                "reasoning_summary_part.done",
                "output_item.done",
                "output_item.added",
                "content_part.added",
                "output_text.delta",
                "output_text.delta",
                "output_text.done",
                "content_part.done",
                "output_item.done",
                "output_item.added",
                "function_call_arguments.delta",
                "function_call_arguments.done",
                "output_item.done",
                "completed"
            ]
        );
        assert!(events.iter().enumerate().all(|(i, e)| e["sequence_number"] == i));
        let r = &events.last().unwrap()["response"];
        assert_eq!(r["status"], "completed");
        assert_eq!(r["tools"][0]["name"], "f");
        assert_eq!(r["output"][0]["summary"][0]["text"], "hm");
        assert_eq!(r["output"][1]["content"][0]["text"], "Привіт");
        assert_eq!(r["output"][2]["call_id"], "call_1");
        assert_eq!(r["output"][2]["arguments"], "{\"a\":1}");
        assert_eq!(r["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(r["usage"]["total_tokens"], 16);
    }

    #[tokio::test]
    async fn a_broken_or_failed_stream_ends_with_failed() {
        let text = delta(json!({ "content": "Hi" }));
        let error = sse(json!({ "error": { "message": "out of memory" } }));
        for (chunks, why) in [(vec![text.clone()], "before it was finished"), (vec![text, error], "out of memory")] {
            let events = relayed(chunks).await;
            let last = events.last().unwrap();
            assert_eq!(last["type"], "response.failed");
            assert_eq!(last["response"]["output"][0]["status"], "incomplete");
            assert!(last["response"]["error"]["message"].as_str().unwrap().contains(why), "{last}");
        }
    }

    #[tokio::test]
    async fn a_client_that_leaves_ends_the_chat_stream() {
        // The request waits for its turn: the chat route sends nothing.
        let chat = futures::stream::pending::<Result<Bytes, Infallible>>();
        let (tx, mut rx) = mpsc::channel(128);
        let task = tokio::spawn(relay(chat, tx, writer()));
        assert_eq!(rx.recv().await.unwrap()["type"], "response.created");
        drop(rx);
        let ended = tokio::time::timeout(std::time::Duration::from_secs(5), task).await;
        assert!(ended.is_ok(), "the request goes on without a client");
    }

    #[test]
    fn a_whole_reply_becomes_a_response() {
        let chat = |finish: &str| {
            json!({
                "choices": [{ "message": { "role": "assistant", "content": "Hi!", "reasoning_content": "hm" }, "finish_reason": finish }],
                "usage": { "prompt_tokens": 10, "completion_tokens": 6 }
            })
        };
        let r = whole_response(writer(), &chat("stop"));
        assert_eq!(r["object"], "response");
        assert_eq!(r["status"], "completed");
        assert_eq!(r["output"][0]["type"], "reasoning");
        assert_eq!(r["output"][1]["content"][0]["text"], "Hi!");
        assert_eq!(r["usage"]["output_tokens"], 6);
        let r = whole_response(writer(), &chat("length"));
        assert_eq!(r["status"], "incomplete");
        assert_eq!(r["output"][1]["status"], "incomplete");
        assert_eq!(r["incomplete_details"]["reason"], "max_output_tokens");
    }
}
