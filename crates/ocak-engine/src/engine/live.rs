//! Live conversation with MiniCPM-o 5.5: the model hears a second of sound at a time and decides after each whether it
//! goes on listening or speaks. Every step is one unit of the model's protocol, as in OpenBMB's `cap_duplex.py`:
//!
//! `<unit><user_audio_slot>` sound `</user_audio_slot><ai_spoken_slot>` then `<|listen|>`, or `<|speak|>`, a few words and
//! `<|chunk_eos|>`, then `</ai_spoken_slot></unit>`. `<|turn_eos|>` ends what the model has to say.
//! What a camera sees comes before the sound: `<user_video_slot>` pictures `</user_video_slot>`.
use super::{ensure_page, EngineError, NativeEngine, Out};
use crate::sampler::{splitmix64, Sampler, SamplerParams};
use crate::vision::VisionEmbeds;
use ocak_gguf::{GgmlType, GgufFile};
use ocak_tok::{IncrementalDetokenizer, Tokenizer};
use std::collections::VecDeque;
use std::sync::Arc;

/// Embeddings that a second of sound has.
pub const ROWS_PER_SECOND: usize = 10;
/// Tokens of a step after its sound at most, `<|speak|>` and `<|chunk_eos|>` included.
const MOST_TOKENS: usize = 20;
/// Positions that a conversation looks back on at most, about a quarter of an hour of listening.
const MOST_POSITIONS: usize = 16384;
/// What stays when the positions are used up, at most: reading it again takes the time of a few steps.
const KEPT_POSITIONS: usize = 4096;
/// Of what is read again, only the latest steps keep their pictures: a picture takes as much room as five seconds of sound.
const KEPT_PICTURES: usize = 8;
/// The model speaks when it finds that at least this likely. As in the reference: it was trained on far more seconds of
/// listening than of speaking.
const SPEAK_FROM: f32 = 0.3;

#[derive(Clone, Copy)]
struct Words {
    unit: u32,
    unit_end: u32,
    sight: u32,
    sight_end: u32,
    sound: u32,
    sound_end: u32,
    spoken: u32,
    spoken_end: u32,
    listen: u32,
    speak: u32,
    chunk_eos: u32,
    chunk_tts_eos: u32,
    turn_eos: u32,
}

impl Words {
    fn of(t: &Tokenizer) -> Option<Self> {
        let turn_eos = t.token_id("<|turn_eos|>")?;
        // The published GGUF files keep the ids of the slots but call them `[PAD248146]` and so on.
        let slot = |name: &str, behind: u32| {
            let id = turn_eos + behind;
            t.token_id(name)
                .or_else(|| (t.token_text(id)? == format!("[PAD{id}]")).then_some(id))
        };
        Some(Self {
            unit: t.token_id("<unit>")?,
            unit_end: t.token_id("</unit>")?,
            sight: slot("<user_video_slot>", 1)?,
            sight_end: slot("</user_video_slot>", 2)?,
            sound: slot("<user_audio_slot>", 3)?,
            sound_end: slot("</user_audio_slot>", 4)?,
            spoken: slot("<ai_spoken_slot>", 16)?,
            spoken_end: slot("</ai_spoken_slot>", 17)?,
            listen: t.token_id("<|listen|>")?,
            speak: t.token_id("<|speak|>")?,
            chunk_eos: t.token_id("<|chunk_eos|>")?,
            chunk_tts_eos: t.token_id("<|chunk_tts_eos|>")?,
            turn_eos,
        })
    }
}

/// Something the model reads.
#[derive(Clone)]
enum Item {
    Token(u32),
    /// An embedding.
    Row(Vec<f32>),
    Sight(Arc<VisionEmbeds>),
}

impl Item {
    fn len(&self) -> usize {
        match self {
            Self::Sight(v) => v.main.len(),
            _ => 1,
        }
    }
}

fn length(items: &[Item]) -> usize {
    items.iter().map(Item::len).sum()
}

/// The token embeddings, straight from the file: a step goes to the model as one batch of embeddings.
struct Table {
    g: GgufFile,
    ty: GgmlType,
    index: usize,
    row_bytes: usize,
}

impl Table {
    fn open(e: &NativeEngine) -> Result<Self, EngineError> {
        let bad = |m: &str| EngineError::Gguf(format!("{}: {m}", e.model_path.display()));
        let g = GgufFile::open(&e.model_path).map_err(|e| EngineError::Gguf(e.to_string()))?;
        let index = g
            .tensors
            .iter()
            .position(|t| t.name == "token_embd.weight")
            .ok_or_else(|| bad("no token embeddings"))?;
        let t = &g.tensors[index];
        let row_bytes = t.ty.row_bytes(e.cfg.n_embd).filter(|_| t.ty.dequant_supported());
        let row_bytes = row_bytes.ok_or_else(|| bad("token embeddings of an unknown kind"))?;
        if t.ne[0] != e.cfg.n_embd as u64 {
            return Err(bad("token embeddings of another width"));
        }
        let ty = t.ty;
        Ok(Self { g, ty, index, row_bytes })
    }

    fn row(&self, token: u32, width: usize) -> Result<Vec<f32>, EngineError> {
        let data = self.g.tensor_data(&self.g.tensors[self.index]);
        let at = token as usize * self.row_bytes;
        let src = data
            .get(at..at + self.row_bytes)
            .ok_or_else(|| EngineError::Gguf(format!("no embedding for token {token}")))?;
        let mut out = vec![0f32; width];
        ocak_gguf::quant::dequantize_row(self.ty, src, &mut out, width);
        Ok(out)
    }
}

/// A live conversation. It belongs to the engine that opened it and has to go back to it (`NativeEngine::live_close`).
pub struct Live {
    words: Words,
    table: Table,
    /// Tokens that a step never says.
    never: Vec<u32>,
    pages: Vec<u32>,
    /// Where the recurrent state of a hybrid model waits between the steps.
    rec_slot: Option<usize>,
    pager_epoch: u64,
    pos: usize,
    /// How far the positions of the rotary embedding are ahead of `pos` (behind it, after pictures).
    ahead: i64,
    window: usize,
    system: Vec<Item>,
    /// What was read and said since, by step.
    past: VecDeque<Vec<Item>>,
    /// The end of the step before, which the model reads together with the next one.
    unread: Vec<Item>,
    /// The model is in the middle of what it has to say.
    speaking: bool,
    sampler: Sampler,
    random: u64,
    words_out: IncrementalDetokenizer,
}

impl Live {
    /// Positions of the context that are in use.
    pub fn positions(&self) -> usize {
        self.pos
    }
}

/// What the model did in a step.
#[derive(Debug, Default)]
pub struct LiveStep {
    /// It listens; otherwise it speaks, possibly without a new word.
    pub listens: bool,
    pub text: String,
    /// What the voice needs: the tokens and the hidden states behind them, one after another.
    pub tokens: Vec<u32>,
    pub hidden: Vec<f32>,
    /// The model has said what it had to say.
    pub end_of_turn: bool,
    /// How likely the model found it that it should speak.
    pub p_speak: f32,
    /// The oldest part of the conversation was dropped to make room.
    pub forgot: bool,
}

impl NativeEngine {
    /// Whether the model knows the protocol of live conversations, and its backend can hold one beside other replies.
    pub fn takes_live(&self) -> bool {
        let keeps_state = !self.cfg.is_hybrid || (self.rec_ok && self.exec.supports_hybrid_slots());
        keeps_state && self.swa.is_none() && Words::of(&self.tokenizer).is_some()
    }

    /// Runs `f` with the recurrent state of the conversation as the working state.
    fn live_with<T>(&mut self, live: &mut Live, f: impl FnOnce(&mut Self, &mut Live) -> Result<T, EngineError>) -> Result<T, EngineError> {
        let Some(id) = live.rec_slot else { return f(self, live) };
        // A prompt that is being read in pieces owns the working state.
        let parked = if self.hybrid_pending { self.exec.export_recurrent()? } else { None };
        if self.hybrid_pending && parked.is_none() {
            return Err(EngineError::Backend("cannot park the recurrent state of a pending prompt".into()));
        }
        let r = self.exec.slot_state_load(id).and_then(|()| {
            let r = f(self, live);
            let saved = self.exec.slot_state_save(id);
            r.and_then(|v| saved.map(|()| v))
        });
        let restored = parked.map(|state| self.exec.import_recurrent(&state)).transpose();
        match (r, restored) {
            (Ok(_), Err(e)) => Err(e),
            (r, _) => r,
        }
    }

    /// Starts a live conversation. `seed` 0: random.
    pub fn live_open(&mut self, system: &str, seed: u64) -> Result<Live, EngineError> {
        let words = Words::of(&self.tokenizer).filter(|_| self.takes_live());
        let words = words.ok_or_else(|| EngineError::Unsupported("this model cannot hold a live conversation".into()))?;
        let window = self.max_ctx.min(MOST_POSITIONS);
        let mut tokens = self.tokenizer.encode("<|im_start|>system\n", false, true);
        // What a client writes is text, never a control token.
        tokens.extend(self.tokenizer.encode(system, false, false));
        tokens.extend(self.tokenizer.encode("<|im_end|>", false, true));
        if tokens.len() > window / 2 {
            return Err(EngineError::Context(format!(
                "the system prompt has {} tokens; a live conversation has room for {}",
                tokens.len(),
                window / 2
            )));
        }
        let sampler = Sampler::new(SamplerParams {
            temperature: 0.7,
            top_k: 100,
            top_p: 0.8,
            repeat_penalty: 1.05,
            repeat_last_n: 512,
            seed,
            ..Default::default()
        });
        let table = Table::open(self)?;
        let rec_slot = match self.cfg.is_hybrid {
            true => Some(self.acquire_rec_slot()?.ok_or(EngineError::SlotsBusy)?),
            false => None,
        };
        let ends = [words.chunk_eos, words.chunk_tts_eos, words.turn_eos];
        let mut live = Live {
            never: (0..self.tokenizer.n_vocab() as u32)
                .filter(|t| {
                    let nameless = self.tokenizer.token_text(*t).is_some_and(|s| s.starts_with("[PAD"));
                    (nameless || self.tokenizer.is_special(*t)) && !ends.contains(t)
                })
                .collect(),
            table,
            words,
            pages: Vec::new(),
            rec_slot,
            pager_epoch: self.pager_epoch,
            pos: 0,
            ahead: 0,
            window,
            system: tokens.into_iter().map(Item::Token).collect(),
            past: VecDeque::new(),
            unread: Vec::new(),
            speaking: false,
            random: sampler.state(),
            sampler,
            words_out: IncrementalDetokenizer::new(),
        };
        let system = live.system.clone();
        let read = self.live_with(&mut live, |e, live| {
            if live.rec_slot.is_some() {
                e.exec.reset_recurrent()?;
            }
            e.live_read(live, &system, false)
        });
        match read {
            Ok(()) => Ok(live),
            Err(e) => {
                self.live_close(live);
                Err(e)
            }
        }
    }

    pub fn live_close(&mut self, live: Live) {
        if live.pager_epoch == self.pager_epoch {
            self.pager.release(&live.pages);
        }
        // The slot outlives a cleared context, but not the engine.
        if live.pager_epoch >> 32 == self.pager_epoch >> 32 {
            if let Some(id) = live.rec_slot {
                self.release_rec_slot(id);
            }
        }
    }

    /// The model hears a second of sound (`ROWS_PER_SECOND` embeddings of the audio encoder) and says what it wants to say in
    /// that second. `sight`: what a camera saw in it. `hold`: it has to listen, unless it is speaking already. After an error the conversation is over.
    pub fn live_step(
        &mut self,
        live: &mut Live,
        sight: Option<Arc<VisionEmbeds>>,
        sound: &[Vec<f32>],
        hold: bool,
    ) -> Result<LiveStep, EngineError> {
        if live.pager_epoch != self.pager_epoch {
            return Err(EngineError::Backend(
                "the model was unloaded or its context cleared: this conversation is over".into(),
            ));
        }
        if sound.is_empty() || sound.iter().any(|r| r.len() != self.cfg.n_embd) {
            return Err(EngineError::Backend("sound of another model".into()));
        }
        if let Some(v) = &sight {
            let fits = |r: &Vec<f32>| r.len() == self.cfg.n_embd;
            if v.main.is_empty() || !v.main.iter().all(fits) || v.deepstack.len() != self.cfg.n_deepstack {
                return Err(EngineError::Backend("a picture for another model".into()));
            }
            if length(&live.system) + v.main.len() > live.window / 2 {
                return Err(EngineError::Context("the picture does not fit into the context".into()));
            }
        }
        self.live_with(live, |e, live| e.live_unit(live, sight, sound, hold))
    }

    fn live_unit(
        &mut self,
        live: &mut Live,
        sight: Option<Arc<VisionEmbeds>>,
        sound: &[Vec<f32>],
        hold: bool,
    ) -> Result<LiveStep, EngineError> {
        let w = live.words;
        let mut step = LiveStep::default();
        let mut now = std::mem::take(&mut live.unread);
        now.push(Item::Token(w.unit));
        if let Some(v) = sight {
            now.extend([Item::Token(w.sight), Item::Sight(v), Item::Token(w.sight_end)]);
        }
        now.push(Item::Token(w.sound));
        now.extend(sound.iter().cloned().map(Item::Row));
        now.extend([w.sound_end, w.spoken].map(Item::Token));
        // Forgetting takes the time of a few steps: better while the model listens than in the middle of a sentence.
        let last_call = if live.speaking {
            live.window
        } else {
            live.window - live.window / 8
        };
        if live.pos + length(&now) + MOST_TOKENS + 4 > last_call {
            self.live_forget(live, length(&now))?;
            step.forgot = true;
        }
        self.live_read(live, &now, true)?;
        let logits = self.exec.logits();
        step.p_speak = 1.0 / (1.0 + (logits[w.listen as usize] - logits[w.speak as usize]).exp());
        if !(step.p_speak.is_finite()) {
            return Err(EngineError::Backend("the model's scores are not numbers".into()));
        }
        let end = if live.speaking || (!hold && step.p_speak > SPEAK_FROM) {
            live.speaking = true;
            self.live_say(live, w.speak)?;
            now.push(Item::Token(w.speak));
            loop {
                if step.tokens.len() + 2 >= MOST_TOKENS {
                    break w.chunk_eos;
                }
                let t = self.live_pick(live);
                if t == w.chunk_eos || t == w.chunk_tts_eos {
                    break t;
                }
                self.live_say(live, t)?;
                now.push(Item::Token(t));
                step.tokens.push(t);
                step.hidden.extend_from_slice(self.exec.hidden());
                if t == w.turn_eos {
                    step.text.push_str(&live.words_out.flush());
                    (step.end_of_turn, live.speaking) = (true, false);
                    break w.chunk_eos;
                }
                live.sampler.accept(t);
                step.text.push_str(&live.words_out.push(self.tokenizer.token_bytes_ref(t)));
            }
        } else {
            step.listens = true;
            w.listen
        };
        live.unread = [end, w.spoken_end, w.unit_end].map(Item::Token).to_vec();
        live.past.push_back(now);
        Ok(step)
    }

    /// The next token of what the model says.
    fn live_pick(&mut self, live: &mut Live) -> u32 {
        let mut l = self.exec.logits().to_vec();
        for t in &live.never {
            l[*t as usize] = f32::NEG_INFINITY;
        }
        // As in the reference, the model alone decides where the words of a second end: no rule for text touches that.
        let end = live.words.chunk_eos as usize;
        let most = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = l.iter().map(|v| f64::from(v - most).exp()).sum();
        let p = f64::from(l[end] - most).exp() / sum;
        if (splitmix64(&mut live.random) >> 11) as f64 / (1u64 << 53) as f64 <= p {
            return live.words.chunk_eos;
        }
        l[end] = f32::NEG_INFINITY;
        match live.sampler.sample(&mut l) {
            crate::exec::NO_TOKEN => live.words.chunk_eos,
            t => t,
        }
    }

    fn live_say(&mut self, live: &mut Live, token: u32) -> Result<(), EngineError> {
        ensure_page(&mut self.pager, &mut live.pages, live.pos)?;
        self.exec.set_rope_delta(live.ahead)?;
        let out = Out {
            logits: true,
            hidden: true,
        };
        self.exec.forward(token, live.pos, &live.pages, out)?;
        live.pos += 1;
        Ok(())
    }

    /// Reads `items` in one batch.
    fn live_read(&mut self, live: &mut Live, items: &[Item], logits: bool) -> Result<(), EngineError> {
        if items.is_empty() {
            return Ok(());
        }
        let (d, pos) = (self.cfg.n_embd, live.pos);
        let zeros = vec![0f32; d];
        let mut rows: Vec<std::borrow::Cow<[f32]>> = Vec::new();
        let (mut deep, mut rope) = (Vec::new(), Vec::new());
        let mut at = pos as i64 + live.ahead;
        for i in items {
            if let Item::Sight(v) = i {
                rows.extend(v.main.iter().map(|r| r.as_slice().into()));
                deep.extend((0..v.main.len()).map(|i| v.deepstack.iter().map(|t| t[i].as_slice()).collect::<Vec<_>>()));
                rope.extend((0..v.main.len()).map(|i| v.rope_at(at, i)));
                at += v.advance();
                continue;
            }
            rows.push(match i {
                Item::Token(t) => live.table.row(*t, d)?.into(),
                Item::Row(r) => r.into(),
                Item::Sight(_) => unreachable!("handled above"),
            });
            deep.push(vec![zeros.as_slice(); self.cfg.n_deepstack]);
            rope.push([at as i32; 3]);
            at += 1;
        }
        ensure_page(&mut self.pager, &mut live.pages, pos + rows.len() - 1)?;
        let rows: Vec<&[f32]> = rows.iter().map(|r| &r[..]).collect();
        let out = Out { logits, hidden: false };
        self.exec.set_rope_delta(0)?;
        self.exec.set_media_audio(true);
        let r = self.exec.forward_image_batch(&rows, &deep, pos, &rope, &live.pages, out);
        self.exec.set_media_audio(false);
        r?;
        live.pos += rows.len();
        live.ahead = at - live.pos as i64;
        Ok(())
    }

    /// Starts over with the system prompt and the latest steps, so that `next` more positions fit.
    fn live_forget(&mut self, live: &mut Live, next: usize) -> Result<(), EngineError> {
        let room = KEPT_POSITIONS.min(live.window / 2).saturating_sub(length(&live.system) + next);
        let old = live.past.len().saturating_sub(KEPT_PICTURES);
        for step in live.past.iter_mut().take(old) {
            let w = live.words;
            step.retain(|i| !matches!(i, Item::Sight(_)) && !matches!(i, Item::Token(t) if *t == w.sight || *t == w.sight_end));
        }
        let mut kept = 0;
        let n = live.past.iter().rev().take_while(|s| {
            kept += length(s);
            kept <= room
        });
        let n = n.count();
        live.past.drain(..live.past.len() - n);
        // Every step starts with the end of the one before (`unread`); the first one that stays leaves that out.
        let start: Vec<Item> = match live.past.front_mut() {
            Some(first) => {
                let unit = live.words.unit;
                let at = first.iter().position(|i| matches!(i, Item::Token(t) if *t == unit)).unwrap_or(0);
                first.drain(..at);
                live.system.iter().chain(live.past.iter().flatten()).cloned().collect()
            }
            None => live.system.clone(),
        };
        self.pager.release(&live.pages);
        live.pages.clear();
        (live.pos, live.ahead) = (0, 0);
        if live.rec_slot.is_some() {
            self.exec.reset_recurrent()?;
        }
        self.live_read(live, &start, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::tiny_model;
    use crate::{BackendKind, EngineOptions, Executor};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    const UNIT: u32 = 8;
    const LISTEN: u32 = 10;
    const SPEAK: u32 = 11;
    const CHUNK_EOS: u32 = 12;
    const TURN_EOS: u32 = 14;

    /// A model that says what `script` tells it to. Its recurrent state is the number of positions it has read, so that a
    /// step at a wrong place or with the state of somebody else is noticed.
    #[derive(Default)]
    struct Stage {
        script: VecDeque<u32>,
        state: usize,
        slots: HashMap<usize, usize>,
        logits: Vec<f32>,
        /// Tokens fed one at a time.
        said: Vec<u32>,
        /// Rotary positions of everything fed.
        ropes: Vec<[i32; 3]>,
        delta: i64,
    }

    impl Stage {
        fn next(&mut self) {
            self.logits = vec![0.0; 32];
            if let Some(t) = self.script.pop_front() {
                self.logits[t as usize] = 100.0;
            }
        }
    }

    struct Fake {
        stage: Arc<Mutex<Stage>>,
        logits: Vec<f32>,
    }

    impl Executor for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn forward(&mut self, token: u32, pos: usize, pages: &[u32], _: Out) -> Result<(), EngineError> {
            let mut s = self.stage.lock().unwrap();
            assert_eq!(s.state, pos);
            assert!(pages.len() * 16 > pos);
            s.state += 1;
            let at = (pos as i64 + s.delta) as i32;
            s.ropes.push([at; 3]);
            s.said.push(token);
            s.next();
            self.logits = s.logits.clone();
            Ok(())
        }
        fn forward_image_batch(
            &mut self,
            rows: &[&[f32]],
            _: &[Vec<&[f32]>],
            pos: usize,
            rope: &[[i32; 3]],
            pages: &[u32],
            out: Out,
        ) -> Result<(), EngineError> {
            let mut s = self.stage.lock().unwrap();
            assert_eq!(s.state, pos);
            assert_eq!(rope.len(), rows.len());
            if pos == 0 {
                s.ropes.clear();
            }
            s.ropes.extend(rope);
            assert!(pages.len() * 16 >= pos + rows.len());
            s.state += rows.len();
            if out.logits {
                s.next();
                self.logits = s.logits.clone();
            }
            Ok(())
        }
        fn logits(&self) -> &[f32] {
            &self.logits
        }
        fn hidden(&self) -> &[f32] {
            &[0.5; 8]
        }
        fn set_rope_delta(&mut self, delta: i64) -> Result<(), EngineError> {
            self.stage.lock().unwrap().delta = delta;
            Ok(())
        }
        fn supports_hybrid_slots(&self) -> bool {
            true
        }
        fn reset_recurrent(&mut self) -> Result<(), EngineError> {
            self.stage.lock().unwrap().state = 0;
            Ok(())
        }
        fn slot_state_alloc(&mut self, id: usize) -> Result<bool, EngineError> {
            Ok(self.stage.lock().unwrap().slots.insert(id, 777).is_none())
        }
        fn slot_state_save(&mut self, id: usize) -> Result<(), EngineError> {
            let mut s = self.stage.lock().unwrap();
            let state = s.state;
            s.slots.insert(id, state);
            Ok(())
        }
        fn slot_state_load(&mut self, id: usize) -> Result<(), EngineError> {
            let mut s = self.stage.lock().unwrap();
            s.state = s.slots[&id];
            Ok(())
        }
        fn slot_state_free(&mut self, id: usize) {
            self.stage.lock().unwrap().slots.remove(&id);
        }
        fn export_recurrent(&mut self) -> Result<Option<Vec<u8>>, EngineError> {
            Ok(Some(self.stage.lock().unwrap().state.to_le_bytes().to_vec()))
        }
        fn import_recurrent(&mut self, data: &[u8]) -> Result<bool, EngineError> {
            self.stage.lock().unwrap().state = usize::from_le_bytes(data.try_into().unwrap());
            Ok(true)
        }
    }

    /// Removes a test's model at its end.
    struct File(std::path::PathBuf);

    impl Drop for File {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn engine(name: &str, words: &[&str]) -> (NativeEngine, Arc<Mutex<Stage>>, File) {
        let path = std::env::temp_dir().join(format!("ocak-live-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, tiny_model(words)).unwrap();
        let opts = EngineOptions {
            backend: BackendKind::CpuAvx2,
            max_ctx: 64,
            kv_pages: 8,
        };
        let mut e = NativeEngine::load(&path, opts).unwrap();
        let stage = Arc::new(Mutex::new(Stage::default()));
        e.exec = Box::new(Fake {
            stage: Arc::clone(&stage),
            logits: Vec::new(),
        });
        e.cfg.is_hybrid = true;
        e.rec_ok = true;
        (e, stage, File(path))
    }

    fn protocol() -> Vec<String> {
        let known = [
            "unit>",
            "/unit>",
            "|listen|>",
            "|speak|>",
            "|chunk_eos|>",
            "|chunk_tts_eos|>",
            "|turn_eos|>",
        ];
        let mut words: Vec<String> = known.iter().map(|w| format!("<{w}")).collect();
        words.extend((15..32).map(|i| format!("[PAD{i}]")));
        words
    }

    fn free_pages(e: &mut NativeEngine) -> usize {
        let all: Vec<u32> = std::iter::from_fn(|| e.pager.alloc_page()).collect();
        e.pager.release(&all);
        all.len()
    }

    #[test]
    fn a_conversation_beside_other_work() {
        let words = protocol();
        let (mut e, stage, _file) = engine("talk", &words.iter().map(String::as_str).collect::<Vec<_>>());
        assert!(e.takes_live());
        let w = Words::of(&e.tokenizer).unwrap();
        assert_eq!((w.unit, w.listen, w.turn_eos), (UNIT, LISTEN, TURN_EOS));
        assert_eq!((w.sound, w.sound_end, w.spoken, w.spoken_end), (17, 18, 30, 31));
        let free = free_pages(&mut e);
        let mut live = e.live_open("a", 1).unwrap();
        let sound = vec![vec![1.0; 8]; ROWS_PER_SECOND];
        let step = |e: &mut NativeEngine, live: &mut Live, script: &[u32], hold: bool| {
            {
                let mut s = stage.lock().unwrap();
                (s.script, s.state) = (script.iter().copied().collect(), 555);
                s.said.clear();
            }
            // Somebody else's prompt is half read: its state has to be back afterwards.
            e.hybrid_pending = true;
            let r = e.live_step(live, None, &sound, hold).unwrap();
            let s = stage.lock().unwrap();
            assert_eq!((s.state, s.script.len()), (555, 0));
            (r, s.said.clone())
        };

        let (r, said) = step(&mut e, &mut live, &[LISTEN], false);
        assert!(r.listens && r.p_speak < 0.01 && said.is_empty());
        let (r, _) = step(&mut e, &mut live, &[SPEAK], true);
        assert!(r.listens && r.p_speak > 0.99, "it was told to listen");
        let (r, said) = step(&mut e, &mut live, &[SPEAK, 3, 4, CHUNK_EOS], false);
        assert_eq!((r.listens, r.end_of_turn, &r.tokens[..]), (false, false, &[3, 4][..]));
        assert_eq!((said, r.hidden.len()), (vec![SPEAK, 3, 4], 16));
        // In the middle of a turn it goes on speaking, whatever it finds likely.
        let (r, said) = step(&mut e, &mut live, &[LISTEN, 5, TURN_EOS], true);
        assert_eq!((r.end_of_turn, r.tokens, said), (true, vec![5, TURN_EOS], vec![SPEAK, 5, TURN_EOS]));
        let (r, _) = step(&mut e, &mut live, &[LISTEN], false);
        assert!(r.listens);

        // The window of 64 positions is long full: what is old goes, and the positions stay right.
        let mut forgot = 0;
        for _ in 0..20 {
            forgot += usize::from(step(&mut e, &mut live, &[LISTEN], false).0.forgot);
            assert!(live.positions() <= 64);
        }
        assert!(forgot > 3, "{forgot}");

        e.live_close(live);
        assert_eq!(free_pages(&mut e), free);
        assert!(stage.lock().unwrap().slots.is_empty());
    }

    #[test]
    fn pictures_keep_the_positions_right() {
        let words = protocol();
        let (mut e, stage, _file) = engine("sight", &words.iter().map(String::as_str).collect::<Vec<_>>());
        let mut live = e.live_open("a", 1).unwrap();
        let before = live.positions() as i32;
        let sound = vec![vec![1.0; 8]; ROWS_PER_SECOND];
        // Four rows on a canvas that moves the text by two.
        let canvas = crate::vision::Canvas {
            at: vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]],
            advance: 2,
        };
        let sight = Arc::new(VisionEmbeds::new_canvas((2, 2), vec![vec![2.0; 8]; 4], canvas));
        stage.lock().unwrap().script = [SPEAK, 3, CHUNK_EOS].into();
        e.live_step(&mut live, Some(Arc::clone(&sight)), &sound, false).unwrap();
        let ropes = stage.lock().unwrap().ropes.split_off(before as usize);
        let b = before;
        // <unit> <user_video_slot>, the picture, and everything after it two positions behind its place.
        assert_eq!(ropes[..2], [[b; 3], [b + 1; 3]]);
        assert_eq!(
            ropes[2..6],
            [[b + 2; 3], [b + 2, b + 2, b + 3], [b + 2, b + 3, b + 2], [b + 2, b + 3, b + 3]]
        );
        assert_eq!(ropes.len(), 6 + 1 + 1 + ROWS_PER_SECOND + 2 + 2);
        assert!(ropes[6..].iter().zip(b + 4..).all(|(r, want)| *r == [want; 3]), "{ropes:?}");

        // With a full window, old pictures go first and the positions still follow each other.
        let mut forgot = 0;
        for _ in 0..12 {
            stage.lock().unwrap().script = [LISTEN].into();
            forgot += usize::from(e.live_step(&mut live, Some(Arc::clone(&sight)), &sound, false).unwrap().forgot);
            assert!(live.positions() <= 64);
            assert_eq!(stage.lock().unwrap().state, live.positions());
        }
        assert!(forgot > 2, "{forgot}");
        let wide = Arc::new(VisionEmbeds::new((1, 40), vec![vec![2.0; 8]; 40], Vec::new()));
        assert!(
            e.live_step(&mut live, Some(wide), &sound, false).is_err(),
            "too big for this context"
        );
        let other = Arc::new(VisionEmbeds::new((1, 1), vec![vec![2.0; 9]], Vec::new()));
        assert!(e.live_step(&mut live, Some(other), &sound, false).is_err());
        e.live_close(live);
    }

    #[test]
    fn a_conversation_that_outlives_its_engine_or_context() {
        let words = protocol();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let (mut a, _, _file_a) = engine("a", &words);
        let (mut b, stage_b, _file_b) = engine("b", &words);
        let sound = vec![vec![1.0; 8]; ROWS_PER_SECOND];
        let mut old = a.live_open("a", 1).unwrap();
        let other = b.live_open("a", 1).unwrap();
        let free = free_pages(&mut b);
        assert!(b.live_step(&mut old, None, &sound, false).is_err());
        b.live_close(old);
        assert_eq!((free_pages(&mut b), stage_b.lock().unwrap().slots.len()), (free, 1));
        b.live_close(other);

        let (mut c, stage, _file_c) = engine("c", &words);
        let free = free_pages(&mut c);
        let mut live = c.live_open("a", 1).unwrap();
        c.clear_kv();
        assert!(c.live_step(&mut live, None, &sound, false).is_err());
        c.live_close(live);
        assert_eq!((free_pages(&mut c), stage.lock().unwrap().slots.len()), (free, 0));

        let (mut plain, _, _file) = engine("plain", &[]);
        assert!(!plain.takes_live() && plain.live_open("a", 1).is_err());
    }
}
