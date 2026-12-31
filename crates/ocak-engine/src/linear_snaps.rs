//! Extra resume points of the live conversation on executors with one linear sequence state (Qwen4, `OCAK_LINEAR_SNAPS`).
//!
//! The KV and indexer caches are indexed by position, so they stay valid up to the first token that changes; only the
//! recurrent state has to be put back. This keeps copies of it from several positions, so that a prompt that changes an
//! old message is evaluated from the last copy before the change instead of from its start.

use std::sync::Arc;

/// Most extra states kept next to the turn-start one: `OCAK_LINEAR_SNAPS` (default 1, the turn-start state alone) less 1.
pub(crate) fn extra_snaps() -> usize {
    let n = std::env::var("OCAK_LINEAR_SNAPS").ok().and_then(|v| v.parse::<usize>().ok());
    n.unwrap_or(1).saturating_sub(1)
}

/// Where the instructions (tools and system message) of a chat prompt end: the start of its first turn that is not the
/// system's, when it begins with one that is. Qwen4's template writes two: its own with the tools, then the chat's.
/// `marker` starts a turn, `system` are the tokens of the role's name.
pub(crate) fn instructions_end(tokens: &[u32], marker: u32, system: &[u32]) -> Option<usize> {
    let mut turns = (0..tokens.len()).filter(|&i| tokens[i] == marker);
    let is_system = |i: usize| !system.is_empty() && tokens[i + 1..].starts_with(system);
    turns.next().filter(|&i| is_system(i))?;
    turns.find(|&i| !is_system(i))
}

/// Which of the boundaries between the chunks of a prompt get a copy of the state. The executor asks at each one, so no
/// chunk is split for it.
#[derive(Debug, Clone)]
pub struct SnapPlan {
    last: usize,
    gap: usize,
    instructions_end: Option<usize>,
}

impl SnapPlan {
    /// Asked after the chunk that ends at `at`, with the next one ending at `next`: whether to copy the state now, and then
    /// whether it is the one of the instructions (the last boundary that is not past their end).
    pub fn wants(&mut self, at: usize, next: usize) -> Option<bool> {
        let pinned = self.instructions_end.is_some_and(|e| at <= e && e < next);
        if !pinned && at - self.last < self.gap {
            return None;
        }
        self.last = at;
        Some(pinned)
    }
}

#[derive(Clone)]
struct Snap {
    at: usize,
    pinned: bool,
    /// Shared between the live sequence and a parked copy of it.
    state: Arc<Vec<u8>>,
}

/// States of the live sequence (or a parked one), in order of position. Each one holds while the executor's caches below its position are
/// those of the same tokens: `keep` has to be called with the point every new prompt resumes from.
#[derive(Clone)]
pub(crate) struct LinearSnaps {
    max: usize,
    /// The sequence up to the last state.
    tokens: Vec<u32>,
    snaps: Vec<Snap>,
}

impl LinearSnaps {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            max,
            tokens: Vec::new(),
            snaps: Vec::new(),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.max > 0
    }

    pub(crate) fn clear(&mut self) {
        self.tokens = Vec::new();
        self.snaps.clear();
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.snaps.is_empty()
    }

    /// Moves the states out, for a sequence that leaves the working caches.
    pub(crate) fn take(&mut self) -> Self {
        let empty = Self::new(self.max);
        std::mem::replace(self, empty)
    }

    /// The same states, not copied, for a parked copy of the sequence's first `len` tokens.
    pub(crate) fn for_parked(&self, len: usize) -> Self {
        let mut s = self.clone();
        s.snaps.retain(|s| s.at <= len);
        s.tokens.truncate(s.snaps.last().map_or(0, |s| s.at));
        s
    }

    /// Position of the last state before the first token of `prompt` that differs, at most `limit`.
    pub(crate) fn resume_at(&self, prompt: &[u32], limit: usize) -> Option<usize> {
        let same = self.common(prompt).min(limit);
        self.snaps.iter().rev().map(|s| s.at).find(|&at| at <= same)
    }

    pub(crate) fn state(&self, at: usize) -> Option<&[u8]> {
        self.snaps.iter().find(|s| s.at == at).map(|s| s.state.as_slice())
    }

    /// `prompt` is about to be evaluated from position `from` on, over the caches there: drops every state past it.
    pub(crate) fn keep(&mut self, prompt: &[u32], from: usize) {
        let same = self.common(prompt).min(from);
        self.snaps.retain(|s| s.at <= same);
        self.tokens.truncate(self.snaps.last().map_or(0, |s| s.at));
    }

    /// Plan for a prompt of `len` tokens evaluated from `from` on, in chunks of `chunk` tokens or more: states spread
    /// evenly over the whole prompt, in the places that the one of the instructions leaves.
    pub(crate) fn plan(&self, from: usize, len: usize, instructions_end: Option<usize>, chunk: usize) -> Option<SnapPlan> {
        if !self.enabled() {
            return None;
        }
        let instructions_end = instructions_end.filter(|&e| e >= from + chunk);
        let pinned = instructions_end.is_some() || self.snaps.iter().any(|s| s.pinned);
        let places = self.max - usize::from(pinned);
        Some(SnapPlan {
            last: from,
            gap: if places == 0 { usize::MAX } else { (len / (places + 1)).max(1) },
            instructions_end,
        })
    }

    /// Keeps the state after `tokens[..at]`, where `tokens` is the sequence in the caches. When there are too many, the one
    /// goes that leaves the smallest gap between its neighbours; the one of the instructions stays.
    pub(crate) fn add(&mut self, tokens: &[u32], at: usize, pinned: bool, state: Vec<u8>) {
        if !self.enabled() || at == 0 || at > tokens.len() {
            return;
        }
        debug_assert!(self.common(tokens) == self.tokens.len().min(tokens.len()));
        if pinned {
            self.snaps.iter_mut().for_each(|s| s.pinned = false);
        }
        let i = self.snaps.partition_point(|s| s.at < at);
        if let Some(s) = self.snaps.get_mut(i).filter(|s| s.at == at) {
            s.pinned |= pinned;
            return;
        }
        let state = Arc::new(state);
        self.snaps.insert(i, Snap { at, pinned, state });
        while self.snaps.len() > self.max {
            let gap = |i: usize| {
                let before = if i == 0 { 0 } else { self.snaps[i - 1].at };
                self.snaps.get(i + 1).map_or(tokens.len(), |s| s.at) - before
            };
            let Some(i) = (0..self.snaps.len()).filter(|&i| !self.snaps[i].pinned).min_by_key(|&i| gap(i)) else {
                break;
            };
            self.snaps.remove(i);
        }
        let last = self.snaps.last().map_or(0, |s| s.at);
        self.tokens = tokens[..last].to_vec();
    }

    fn common(&self, prompt: &[u32]) -> usize {
        self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(s: &LinearSnaps) -> Vec<usize> {
        s.snaps.iter().map(|s| s.at).collect()
    }

    /// The chunk ends of a prompt evaluated from `from` to `len` that `plan` picks.
    fn picked(plan: &mut SnapPlan, from: usize, len: usize, chunk: usize) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        let mut at = from + chunk;
        while at < len {
            if let Some(pinned) = plan.wants(at, (at + chunk).min(len)) {
                out.push((at, pinned));
            }
            at += chunk;
        }
        out
    }

    /// The state after `tokens[..at]`, as a fingerprint of these tokens.
    fn state(tokens: &[u32]) -> Vec<u8> {
        let h = tokens.iter().fold(7u64, |h, &t| h.wrapping_mul(0x0100_0000_01b3) ^ u64::from(t));
        h.to_le_bytes().to_vec()
    }

    #[test]
    fn linear_snaps_of_a_long_prompt_are_spread_over_chunk_ends() {
        let s = LinearSnaps::new(5);
        let mut plan = s.plan(0, 60_000, Some(17_000), 2048).unwrap();
        assert_eq!(
            picked(&mut plan, 0, 60_000, 3072),
            [(12_288, false), (15_360, true), (27_648, false), (39_936, false), (52_224, false)]
        );
        // Without a system message, all the places are spread.
        let mut plan = s.plan(0, 60_000, None, 2048).unwrap();
        assert_eq!(
            picked(&mut plan, 0, 60_000, 2048),
            [10_240, 20_480, 30_720, 40_960, 51_200].map(|p| (p, false))
        );
        // Instructions shorter than a chunk have no boundary, and take no place.
        let mut plan = s.plan(0, 60_000, Some(900), 2048).unwrap();
        assert_eq!(picked(&mut plan, 0, 60_000, 2048).len(), 5);
        // One place: the instructions get it.
        let mut plan = LinearSnaps::new(1).plan(0, 60_000, Some(17_000), 2048).unwrap();
        assert_eq!(picked(&mut plan, 0, 60_000, 2048), [(16_384, true)]);
    }

    #[test]
    fn linear_snaps_are_off_by_default() {
        let mut s = LinearSnaps::new(0);
        assert!(s.plan(0, 60_000, Some(17_000), 2048).is_none());
        s.add(&[1, 2, 3], 2, false, vec![1]);
        assert_eq!(s.resume_at(&[1, 2, 3], 2), None);
        assert!(at(&s).is_empty() && s.tokens.is_empty());
    }

    #[test]
    fn linear_snaps_resume_before_the_first_changed_token_and_drop_the_rest() {
        let live: Vec<u32> = (0..100).collect();
        let mut s = LinearSnaps::new(5);
        for p in [20, 40, 60, 80] {
            s.add(&live, p, p == 20, state(&live[..p]));
        }
        let mut edited = live.clone();
        edited[60] = 999;
        assert_eq!(s.resume_at(&edited, 99), Some(60), "a change right after a state keeps it");
        edited[59] = 999;
        assert_eq!(s.resume_at(&edited, 99), Some(40));
        assert_eq!(s.state(40), Some(&state(&live[..40])[..]));
        assert_eq!(s.resume_at(&live, 79), Some(60), "one token has to be left to evaluate");
        assert_eq!(s.resume_at(&[5], 0), None);
        s.keep(&edited, 40);
        assert_eq!((at(&s), s.tokens.len()), (vec![20, 40], 40));
        assert_eq!(s.resume_at(&live, 99), Some(40), "the states of the old text are gone");
        s.keep(&edited, 0);
        assert!(at(&s).is_empty() && s.tokens.is_empty());
    }

    #[test]
    fn linear_snaps_go_with_a_parked_sequence_and_come_back() {
        let main: Vec<u32> = (0..100).collect();
        let mut live = LinearSnaps::new(5);
        for p in [20, 40, 60, 80] {
            live.add(&main, p, p == 20, state(&main[..p]));
        }
        // A side request: the main sequence is parked, then its caches are overwritten from the start.
        let parked = live.for_parked(100);
        assert!(Arc::ptr_eq(&parked.snaps[0].state, &live.snaps[0].state), "no second copy in RAM");
        let side = [500, 501, 502];
        live.keep(&side, 0);
        live.add(&side, 2, false, state(&side[..2]));
        // The main sequence comes back with all its states, those of the side request are gone.
        live = parked;
        assert_eq!(at(&live), [20, 40, 60, 80]);
        assert_eq!(live.resume_at(&side, 2), None);
        let mut edited = main.clone();
        edited[70] = 999;
        assert_eq!(live.resume_at(&edited, 99), Some(60));
        assert_eq!(live.state(60), Some(&state(&main[..60])[..]));
        // A copy of fewer tokens has the states of those only; one that moves leaves none behind.
        assert_eq!(at(&live.for_parked(59)), [20, 40]);
        let moved = live.take();
        assert!(live.is_empty() && live.enabled() && at(&moved).len() == 4);
    }

    #[test]
    fn linear_snaps_stay_spread_while_a_conversation_grows() {
        // An agent's turns are shorter than a chunk: every state is an earlier turn start.
        let live: Vec<u32> = (0..90_000).collect();
        let mut s = LinearSnaps::new(5);
        s.add(&live[..17_100], 16_384, true, vec![]);
        let mut p = 17_100;
        while p + 1200 <= live.len() {
            let end = p + 1200;
            s.add(&live[..end], p, false, vec![]);
            p = end;
            let k = at(&s);
            assert!(k.len() <= 5 && k[0] == 16_384);
            let widest = k.windows(2).map(|w| w[1] - w[0]).chain([end - k[k.len() - 1]]).max().unwrap();
            // Four free places at best split the rest in five.
            let even = (end - 16_384) / 5;
            assert!(widest <= 2 * even + 1200, "{k:?} up to {end}: {widest} against {even}");
        }
    }

    #[test]
    fn linear_snaps_instructions_state_is_never_thinned_out() {
        let live: Vec<u32> = (0..1000).collect();
        let mut s = LinearSnaps::new(2);
        for p in [100, 110, 500, 700, 900] {
            s.add(&live, p, p == 110, vec![]);
        }
        assert!(at(&s).contains(&110) && at(&s).len() == 2);
        s.add(&live, 300, true, vec![]);
        assert_eq!(s.snaps.iter().filter(|s| s.pinned).map(|s| s.at).collect::<Vec<_>>(), [300]);
    }

    #[test]
    fn linear_snaps_instructions_end_at_the_first_other_turn() {
        let (m, sys) = (1, [7, 8]);
        assert_eq!(instructions_end(&[1, 7, 8, 5, 5, 1, 9, 5, 1, 9], m, &sys), Some(5));
        assert_eq!(instructions_end(&[1, 9, 5, 1, 7, 8, 1], m, &sys), None, "no system message first");
        assert_eq!(instructions_end(&[1, 7, 8, 5], m, &sys), None, "a system turn alone");
        let two = [1, 7, 8, 5, 1, 7, 8, 5, 5, 1, 9, 5, 1, 7, 8, 5, 1, 9];
        assert_eq!(instructions_end(&two, m, &sys), Some(9), "both system turns, not the later one");
        assert_eq!(instructions_end(&two[..9], m, &sys), None, "system turns alone");
        assert_eq!(instructions_end(&[1], m, &sys), None);
        assert_eq!(instructions_end(&[5, 5], m, &sys), None);
    }

    #[test]
    fn linear_snaps_instructions_of_a_qwen4_chat_include_its_system_message() {
        use ocak_tok::{template::JinjaTemplate, ChatMessage};
        // From the GGUF of huggingface.co/unsloth/Qwen4-35B-A3B-GGUF, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda.
        let template = include_str!("../../ocak-tok/tests/templates/Qwen4-35B-A3B.jinja");
        let tools = r#"[{"type": "function", "function": {"name": "read_file", "description": "Reads a file."}}]"#;
        let rules = "Answer briefly. ".repeat(40);
        let chat = [
            ("tool_declare", tools),
            ("system", rules.as_str()),
            ("user", "Hello"),
            ("assistant", "Hi"),
            ("user", "Again"),
        ]
        .map(|(role, text)| ChatMessage::new(role, text));
        let prompt = JinjaTemplate::new(template, "", "").unwrap().render(&chat, true, true).unwrap();
        // Stands in for the tokenizer: a token per character, one for the marker, none for the fences around contents.
        let encode = |s: &str| -> Vec<u32> {
            let s = s.replace("<|im_start|>", "\u{1}").replace(['\u{E000}', '\u{E001}'], "");
            s.chars().map(u32::from).collect()
        };
        let tokens = encode(&prompt);
        let turns: Vec<usize> = (0..tokens.len()).filter(|&i| tokens[i] == 1).collect();
        assert!(tokens[turns[0] + 1..].starts_with(&encode("system\nReasoning effort is set to")));
        assert!(tokens[turns[1] + 1..].starts_with(&encode("system\nAnswer briefly.")));

        let end = instructions_end(&tokens, 1, &encode("system"));
        assert_eq!(end, Some(turns[2]));
        // The state that stays is one inside the chat's system message.
        let mut plan = LinearSnaps::new(5).plan(0, tokens.len(), end, 100).unwrap();
        let picked = picked(&mut plan, 0, tokens.len(), 100);
        let pinned: Vec<usize> = picked.iter().filter(|p| p.1).map(|p| p.0).collect();
        assert_eq!(pinned.len(), 1);
        assert!(turns[1] < pinned[0] && pinned[0] < turns[2], "{pinned:?}, {turns:?}");
    }

    /// Random edits, cuts and growth against a model of the caches: `kv[i]` is the token whose row was last written at `i`.
    /// Every state offered must describe exactly the prompt's tokens, over caches that still hold them.
    #[test]
    fn linear_snaps_only_offer_states_that_match_the_caches() {
        let mut seed = 1u64;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % n
        };
        let mut s = LinearSnaps::new(4);
        let mut kv: Vec<u32> = Vec::new();
        let mut prompt: Vec<u32> = (0..500).collect();
        let mut resumed = 0;
        for step in 0..3000 {
            match rnd(4) {
                0 => {
                    let i = rnd(prompt.len());
                    prompt[i] = 10_000 + step;
                }
                1 if prompt.len() > 200 => prompt.truncate(prompt.len() - rnd(150)),
                _ => prompt.extend((0..rnd(120) as u32).map(|i| step * 1000 + i)),
            }
            if prompt.len() > 3000 {
                prompt.truncate(400);
            }
            let from = s.resume_at(&prompt, prompt.len() - 1).unwrap_or(0);
            if from > 0 {
                resumed += 1;
                assert_eq!(kv[..from], prompt[..from]);
                assert_eq!(s.state(from), Some(&state(&prompt[..from])[..]));
            }
            s.keep(&prompt, from);
            let mut plan = s.plan(from, prompt.len(), Some(90), 32).unwrap();
            // Some requests are given up halfway: their rows are written, their states not kept.
            let stop = if rnd(5) == 0 {
                from + rnd(prompt.len() - from)
            } else {
                prompt.len()
            };
            kv.truncate(from.max(stop));
            kv.resize(kv.len().max(stop), 0);
            kv[from..stop].copy_from_slice(&prompt[from..stop]);
            if stop == prompt.len() {
                for (p, pinned) in picked(&mut plan, from, prompt.len(), 32) {
                    s.add(&prompt, p, pinned, state(&prompt[..p]));
                }
            }
            assert!(s.snaps.len() <= 4 && s.snaps.windows(2).all(|w| w[0].at < w[1].at));
        }
        assert!(resumed > 1000, "{resumed}");
    }
}
