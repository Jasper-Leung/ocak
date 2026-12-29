use crate::tokenizer::Tokenizer;

/// How a reply that must be a tool call may start, in the model's own call format.
#[derive(Debug, Clone, PartialEq)]
pub struct ForcedCall {
    /// The openings to choose from, one or more per tool. Tool names are fenced as literal text.
    pub calls: Vec<String>,
    /// For models that write their reasoning as a message: its opening, its end, and what comes before a call after it.
    pub reasoning: Option<[&'static str; 3]>,
}

/// A piece of an opening: a special token, or a byte of text that any token may write.
#[derive(Debug, Clone, PartialEq)]
enum Unit {
    Special(u32),
    Byte(u8),
}

fn units(tok: &Tokenizer, text: &str) -> Vec<Unit> {
    let mut out = Vec::new();
    for id in tok.encode(text, false, true) {
        if tok.is_special(id) {
            out.push(Unit::Special(id));
        } else {
            out.extend(tok.token_bytes_ref(id).iter().map(|&b| Unit::Byte(b)));
        }
    }
    out
}

/// How many units of `rest` the token writes, `None` when it does not fit. It may go on after the last one.
fn step(rest: &[Unit], id: u32, bytes: &[u8]) -> Option<usize> {
    if rest.first() == Some(&Unit::Special(id)) {
        return Some(1);
    }
    if bytes.is_empty() {
        return None;
    }
    let n = rest.len().min(bytes.len());
    let fits = rest.iter().zip(bytes).all(|(u, b)| *u == Unit::Byte(*b));
    fits.then_some(n)
}

enum Phase {
    /// Nothing is written: the model may reason first.
    Start,
    Reasoning,
    Call,
    Done,
}

/// Holds a reply to a tool call: reasoning is free, then only the openings of `ForcedCall` can be written. The rest of
/// the call is free again.
pub struct CallGrammar {
    /// Openings right at the start of the reply, and after reasoning.
    at_start: Vec<Vec<Unit>>,
    after_reasoning: Vec<Vec<Unit>>,
    think_open: Vec<Unit>,
    think_close: Option<u32>,
    phase: Phase,
    /// What is left of each opening that still fits, with whether it opens reasoning.
    live: Vec<(Vec<Unit>, bool)>,
    /// An opening is partly written.
    begun: bool,
    /// The next token may be the line break between reasoning and a call.
    gap: bool,
}

impl CallGrammar {
    /// `think`: the tokens that open and close reasoning in models that do not write it as a message.
    pub fn new(tok: &Tokenizer, call: &ForcedCall, think: Option<(Vec<u32>, Vec<u32>)>, prompt_in_think: bool) -> Self {
        let openings = |before: &str| call.calls.iter().map(|c| units(tok, &format!("{before}{c}"))).collect::<Vec<_>>();
        let (think_open, think_close, before) = match (call.reasoning, think) {
            (Some([open, close, before]), _) => (units(tok, open), tok.token_id(close), before),
            (None, Some((open, close))) => (open.into_iter().map(Unit::Special).collect(), close.first().copied(), ""),
            (None, None) => (Vec::new(), None, ""),
        };
        let mut g = Self {
            at_start: openings(""),
            after_reasoning: openings(before),
            think_open,
            think_close,
            phase: if prompt_in_think { Phase::Reasoning } else { Phase::Start },
            live: Vec::new(),
            begun: false,
            gap: false,
        };
        g.restart();
        g
    }

    fn restart(&mut self) {
        let calls = if matches!(self.phase, Phase::Start) {
            &self.at_start
        } else {
            &self.after_reasoning
        };
        self.live = calls.iter().map(|c| (c.clone(), false)).collect();
        if matches!(self.phase, Phase::Start) && !self.think_open.is_empty() {
            self.live.push((self.think_open.clone(), true));
        }
        self.begun = false;
    }

    /// `top` is the most likely token.
    pub fn mask_logits(&self, tok: &Tokenizer, top: u32, logits: &mut [f32]) {
        match self.phase {
            Phase::Done => return,
            Phase::Reasoning => {
                // The reply cannot end here: where the model wants that, its reasoning does.
                match self.think_close {
                    Some(close) if tok.is_eog(top) => only(logits, |id| id == close),
                    close => tok.eog_ids().filter(|id| Some(*id) != close).for_each(|id| {
                        if let Some(l) = logits.get_mut(id as usize) {
                            *l = f32::NEG_INFINITY;
                        }
                    }),
                }
                return;
            }
            Phase::Start | Phase::Call => {}
        }
        if self.gap && is_blank(tok.token_bytes_ref(top)) {
            return only(logits, |id| id == top);
        }
        // Reasoning only where the model wants it.
        let thinks = self.begun || step(&self.think_open, top, tok.token_bytes_ref(top)).is_some();
        let live: Vec<&[Unit]> = self
            .live
            .iter()
            .filter(|(_, think)| thinks || !think)
            .map(|(u, _)| u.as_slice())
            .collect();
        let mut first = [false; 256];
        for u in &live {
            if let Some(Unit::Byte(b)) = u.first() {
                first[*b as usize] = true;
            }
        }
        only(logits, |id| {
            let bytes = tok.token_bytes_ref(id);
            if live.iter().any(|u| u.first() == Some(&Unit::Special(id))) {
                return true;
            }
            bytes.first().is_some_and(|b| first[*b as usize]) && !tok.is_special(id) && live.iter().any(|u| step(u, id, bytes).is_some())
        });
    }

    pub fn observe(&mut self, id: u32, bytes: &[u8]) {
        match self.phase {
            Phase::Done => return,
            Phase::Reasoning => {
                if Some(id) == self.think_close {
                    self.phase = Phase::Call;
                    self.gap = true;
                    self.restart();
                }
                return;
            }
            Phase::Start | Phase::Call => {}
        }
        self.gap = false;
        self.live.retain_mut(|(u, _)| match step(u, id, bytes) {
            Some(n) => {
                u.drain(..n);
                true
            }
            None => false,
        });
        self.begun = true;
        if self.live.is_empty() {
            // Not chosen here: the text around a forced end of the reasoning.
            self.restart();
        } else if let Some((_, think)) = self.live.iter().find(|(u, _)| u.is_empty()) {
            self.phase = if *think { Phase::Reasoning } else { Phase::Done };
        }
    }
}

fn is_blank(bytes: &[u8]) -> bool {
    !bytes.is_empty() && bytes.iter().all(u8::is_ascii_whitespace)
}

fn only(logits: &mut [f32], allowed: impl Fn(u32) -> bool) {
    for (id, l) in logits.iter_mut().enumerate() {
        if !allowed(id as u32) {
            *l = f32::NEG_INFINITY;
        }
    }
}
