//! JSON mode and forced tool calls: mask the tokens that would break the grammar.

use super::*;

/// What a reply is held to.
pub(super) enum Gate {
    Json(JsonGate),
    Call(ocak_tok::CallGrammar),
}

impl Gate {
    pub(super) fn mask_logits(&mut self, tok: &Tokenizer, logits: &mut [f32]) {
        match self {
            Gate::Json(g) => g.mask_logits(tok, logits),
            Gate::Call(g) => g.mask_logits(tok, argmax_f32(logits), logits),
        }
    }

    pub(super) fn observe(&mut self, id: u32, bytes: &[u8]) {
        match self {
            Gate::Json(g) => g.observe(id, bytes),
            Gate::Call(g) => g.observe(id, bytes),
        }
    }
}

impl NativeEngine {
    pub(super) fn reply_gate(&self, req: &GenRequest, prompt: &[u32], in_think: bool) -> Option<Gate> {
        let think = self.think_tokens();
        if let Some(call) = &req.forced_call {
            return Some(Gate::Call(ocak_tok::CallGrammar::new(&self.tokenizer, call, think, in_think)));
        }
        req.json_mode.then(|| {
            Gate::Json(JsonGate::new(
                &self.tokenizer,
                prompt,
                in_think,
                think.and_then(|(_, close)| close.last().copied()),
                req.json_schema.as_deref(),
            ))
        })
    }
}

/// JSON-mode grammar that only starts after the reasoning block: when the prompt ends inside an
/// open `<think>` (templates that open it for the model), the model must be free to think and
/// to emit `</think>`; the JSON constraint applies to the answer after it.
enum JsonG {
    Free(JsonGrammar),
    Schema(ocak_tok::SchemaGrammar),
}

impl JsonG {
    fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        match self {
            JsonG::Free(g) => g.mask_logits(tok, logits),
            JsonG::Schema(g) => g.mask_logits(tok, logits),
        }
    }
    fn feed_byte(&mut self, b: u8) {
        match self {
            JsonG::Free(g) => {
                g.feed_byte(b);
            }
            JsonG::Schema(g) => {
                g.feed_byte(b);
            }
        }
    }
}

pub(super) struct JsonGate {
    g: JsonG,
    /// Last token of the closing tag (`</think>`) while the generation is still before the answer.
    wait_close: Option<u32>,
    /// Nothing is written yet, and the prompt has not opened a reasoning block.
    at_start: bool,
    /// gpt-oss, Inkling: still before the message with the answer.
    channels: Option<Channels>,
}

/// Position in a gpt-oss reply, a series of `<|start|>HEADER<|message|>BODY<|end|>` messages: the reasoning (`analysis`
/// channel) and tool calls (`to=` in the header) come before the answer. The first header has no `<|start|>`.
struct Channels {
    start: u32,
    channel: u32,
    message: u32,
    /// The current header so far, `None` inside a message.
    header: Option<Vec<u8>>,
}

impl Channels {
    /// `None` for other models, and when the prompt already opened the answer.
    fn new(tok: &Tokenizer, prompt: &[u32]) -> Option<Self> {
        // Inkling's messages: `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`.
        if let (Some(start), Some(message)) = (tok.token_id("<|message_model|>"), tok.token_id("<|content_text|>")) {
            return (prompt.last() != Some(&message)).then_some(Self {
                start,
                channel: start,
                message,
                header: Some(Vec::new()),
            });
        }
        tok.token_id("<|return|>")?;
        let message = tok.token_id("<|message|>")?;
        (prompt.last() != Some(&message)).then_some(Self {
            start: tok.token_id("<|start|>")?,
            channel: tok.token_id("<|channel|>")?,
            message,
            header: Some(Vec::new()),
        })
    }

    /// Takes the next token; true when it opened the message with the answer.
    fn observe(&mut self, id: u32, bytes: &[u8]) -> bool {
        if id == self.start {
            self.header = Some(Vec::new());
        } else if id == self.message {
            let Some(h) = self.header.take() else { return false };
            let h = String::from_utf8_lossy(&h);
            return !h.contains("to=") && !h.contains("analysis");
        } else if let Some(h) = &mut self.header {
            h.extend_from_slice(bytes);
        }
        false
    }
}

impl JsonGate {
    pub(super) fn new(
        tok: &Tokenizer,
        prompt: &[u32],
        prompt_in_think: bool,
        think_close: Option<u32>,
        schema: Option<&serde_json::Value>,
    ) -> Self {
        let g = match schema.map(ocak_tok::SchemaGrammar::new) {
            Some(Ok(g)) => JsonG::Schema(g),
            Some(Err(e)) => {
                eprintln!("ocak: json_schema not enforced ({e}); constraining to a JSON object");
                JsonG::Free(JsonGrammar::new_object())
            }
            None => JsonG::Free(JsonGrammar::new_object()),
        };
        Self {
            g,
            wait_close: think_close.filter(|_| prompt_in_think),
            at_start: !prompt_in_think,
            channels: Channels::new(tok, prompt),
        }
    }

    pub(super) fn mask_logits(&mut self, tok: &Tokenizer, logits: &mut [f32]) {
        if let Some(c) = &self.channels {
            // The reply starts with a header. Text without one would never reach the grammar.
            if self.at_start {
                let top = argmax_f32(logits);
                if top != c.channel && top != c.start && !tok.token_bytes(top).trim_ascii_start().starts_with(b"to") {
                    logits.fill(f32::NEG_INFINITY);
                    logits[c.channel as usize] = 0.0;
                }
            }
            return;
        }
        // Gemma 4 opens a reasoning block itself, after a tool result an empty one even with thinking off. Without it the
        // model wrote only whitespace.
        if self.at_start {
            if let (Some(open), Some(close)) = (tok.token_id("<|channel>"), tok.token_id("<channel|>")) {
                if argmax_f32(logits) == open {
                    logits.fill(f32::NEG_INFINITY);
                    logits[open as usize] = 0.0;
                    self.wait_close = Some(close);
                }
            }
        }
        if self.wait_close.is_none() {
            self.g.mask_logits(tok, logits);
        }
    }

    pub(super) fn observe(&mut self, id: u32, bytes: &[u8]) {
        self.at_start = false;
        if let Some(c) = &mut self.channels {
            if c.observe(id, bytes) {
                self.channels = None;
            }
            return;
        }
        match self.wait_close {
            Some(close) => {
                if id == close {
                    self.wait_close = None;
                }
            }
            None => {
                for &b in bytes {
                    self.g.feed_byte(b);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_answer_of_a_channel_reply_is_found() {
        const START: u32 = 1;
        const CHANNEL: u32 = 2;
        const MESSAGE: u32 = 3;
        let feed = |parts: &[(u32, &str)]| {
            let mut c = Channels {
                start: START,
                channel: CHANNEL,
                message: MESSAGE,
                header: Some(Vec::new()),
            };
            parts.iter().position(|(id, text)| c.observe(*id, text.as_bytes()))
        };
        let (ch, msg) = ((CHANNEL, "<|channel|>"), (MESSAGE, "<|message|>"));
        assert_eq!(feed(&[ch, (9, "final"), msg, (9, "{")]), Some(2));
        // Reasoning first; its text may name channels.
        let thinks = [ch, (9, "analysis"), msg, (9, "to final"), (8, "<|end|>")];
        assert_eq!(feed(&thinks), None);
        let answer = [(START, "<|start|>"), (9, "assistant"), ch, (9, "final"), msg];
        assert_eq!(feed(&[&thinks[..], &answer].concat()), Some(9));
        // A tool call is not the answer.
        assert_eq!(feed(&[(9, " to=functions.f"), ch, (9, "commentary json"), msg, (9, "{}")]), None);
    }
}
