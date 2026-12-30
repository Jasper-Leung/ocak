//! The part of the vocabulary an MTP draft head looks at (`OCAK_MTP_LMHEAD_AUTO`): reading the output matrix takes much of
//! a draft's time, and the vocabularies of Qwen models have their Chinese words in one block after everything common in
//! other languages. The text is the same, because the model still checks every draft against the whole vocabulary. See
//! `docs/DESIGN-mtp-lmhead-auto.md`.

/// Detected contiguous CJK draft-head window from the model's tokenizer vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CjkDraftWindow {
    /// Prefix rows kept in CJK mode for ASCII, digits, whitespace, and frequent CJK punctuation.
    p1: u32,
    /// Start of the dense CJK block (inclusive).
    zh_lo: u32,
    /// End of the dense CJK block (exclusive).
    zh_hi: u32,
}

/// Decodes one GPT-2 byte-level BPE token character to its original byte, if mapped.
fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if (33..=126).contains(&cp) || (161..=172).contains(&cp) || (174..=255).contains(&cp) {
        return Some(cp as u8);
    }
    if !(256..=323).contains(&cp) {
        return None;
    }
    // Walk the unmapped byte values in order (matching GPT-2 `bytes_to_unicode`).
    let mut target = (cp - 256) as usize;
    for b in 0u16..=255 {
        let mapped = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if !mapped {
            if target == 0 {
                return Some(b as u8);
            }
            target -= 1;
        }
    }
    None
}

fn decode_gpt2_token(s: &str) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    for c in s.chars() {
        match gpt2_char_to_byte(c) {
            Some(b) => bytes.push(b),
            None => return s.to_string(),
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn is_cjk_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn is_common_cjk_punct(s: &str) -> bool {
    matches!(s, "，" | "。" | "、" | "：" | "！" | "？" | "（" | "）" | "“" | "”" | "—" | "…")
}

/// Scans a tokenizer vocabulary for a single dense contiguous CJK block (`U+4E00..=U+9FFF`).
/// Returns `None` for English-only or interleaved multilingual vocabularies without a large CJK block.
fn detect_cjk_draft_window(tokens: &[String]) -> Option<CjkDraftWindow> {
    const BUCKET: usize = 1024;
    const MIN_RUN_BUCKETS: usize = 16; // >= 16,384 tokens
    let n_buckets = tokens.len().div_ceil(BUCKET);
    if n_buckets < MIN_RUN_BUCKETS {
        return None;
    }
    let is_cjk_tok: Vec<bool> = tokens.iter().map(|t| decode_gpt2_token(t).chars().any(is_cjk_char)).collect();
    let mut best: Option<(usize, usize)> = None;
    let mut run_start: Option<usize> = None;
    for b in 0..=n_buckets {
        let dense = if b < n_buckets {
            let lo = b * BUCKET;
            let hi = (lo + BUCKET).min(tokens.len());
            let cnt = is_cjk_tok[lo..hi].iter().filter(|&&x| x).count();
            cnt * 2 >= (hi - lo)
        } else {
            false
        };
        match (run_start, dense) {
            (None, true) => run_start = Some(b),
            (Some(st), false) => {
                if b - st >= MIN_RUN_BUCKETS && best.is_none_or(|(bs, be)| b - st > be - bs) {
                    best = Some((st, b));
                }
                run_start = None;
            }
            _ => {}
        }
    }
    let (bs, be) = best?;
    // Refine left boundary up to one bucket earlier so leading high-frequency CJK tokens (e.g. '的') are included.
    let refine_lo = bs.saturating_sub(1) * BUCKET;
    let run_end = (be * BUCKET).min(tokens.len());
    let zh_lo = (refine_lo..run_end).find(|&i| is_cjk_tok[i])?;
    // Extend past the last dense bucket while tokens remain CJK (stop after 32 consecutive non-CJK tokens).
    let refine_hi = ((be + 1) * BUCKET).min(tokens.len());
    let mut last_cjk = (zh_lo..run_end).rev().find(|&i| is_cjk_tok[i])?;
    let mut miss_run = 0usize;
    for (i, &is_zh) in is_cjk_tok.iter().enumerate().take(refine_hi).skip(run_end) {
        if is_zh {
            last_cjk = i;
            miss_run = 0;
        } else {
            miss_run += 1;
            if miss_run >= 32 {
                break;
            }
        }
    }
    let zh_hi = (last_cjk + 1).min(tokens.len());
    if zh_hi <= zh_lo + 4096 {
        return None;
    }
    // Keep prefix rows [0..p1) covering ASCII/digits/newlines plus common CJK punctuation found before `zh_lo`.
    let max_p1 = 8192usize.min(zh_lo);
    let mut p1 = 4096usize.min(zh_lo);
    for (i, t) in tokens.iter().enumerate().take(max_p1) {
        if is_common_cjk_punct(&decode_gpt2_token(t)) {
            p1 = p1.max(i + 1);
        }
    }
    Some(CjkDraftWindow {
        p1: p1.min(max_p1) as u32,
        zh_lo: zh_lo as u32,
        zh_hi: zh_hi as u32,
    })
}

/// How often the reply's tokens lie outside the draft window. A text in another script or with many rare words is
/// drafted from the whole vocabulary: a token that is not looked at costs a draft, which is more than the longer look.
#[derive(Debug)]
struct WindowMisses {
    rate: f32,
    many: bool,
}

impl Default for WindowMisses {
    fn default() -> Self {
        Self {
            rate: Self::START,
            many: true,
        }
    }
}

impl WindowMisses {
    const KEEP: f32 = 0.95;
    /// A reply starts with the whole vocabulary, for about 14 tokens: by then another script shows.
    const START: f32 = 0.08;
    const TOO_MANY: f32 = 0.12;
    /// Below this the window is used again. A text in between would keep changing its mind and lose drafts each time.
    const FEW: f32 = 0.04;

    fn note(&mut self, outside: bool) {
        self.rate = Self::KEEP * self.rate + if outside { 1.0 - Self::KEEP } else { 0.0 };
        self.many = self.rate > if self.many { Self::FEW } else { Self::TOO_MANY };
    }

    fn too_many(&self) -> bool {
        self.many
    }
}

/// The settings from the environment, the finer ones for tuning (see the design document).
#[derive(Clone, Copy)]
struct Settings {
    auto: bool,
    /// `OCAK_MTP_LMHEAD_K`: the first so many tokens (0: not set).
    first: u32,
    /// Chinese replies: also the first tokens, with punctuation and digits.
    dual: bool,
    p1: Option<u32>,
    lo: Option<u32>,
    hi: Option<u32>,
    /// Tokens after the last Chinese one until the window goes back.
    hold: u32,
}

fn settings() -> Settings {
    static V: std::sync::OnceLock<Settings> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let num = |name| std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok());
        let first = num("OCAK_MTP_LMHEAD_K").unwrap_or(0);
        Settings {
            auto: std::env::var("OCAK_MTP_LMHEAD_AUTO").map_or(first == 0, |v| v == "1"),
            first,
            dual: std::env::var("OCAK_MTP_LMHEAD_AUTO_MODE").as_deref() != Ok("single"),
            p1: num("OCAK_MTP_LMHEAD_P1"),
            lo: num("OCAK_MTP_LMHEAD_ZH_LO"),
            hi: num("OCAK_MTP_LMHEAD_ZH_HI"),
            hold: num("OCAK_MTP_LMHEAD_HOLD").unwrap_or(8),
        }
    })
}

/// Which rows of the output matrix one draft reads: the first `p1`, then `p2` more from `lo` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Look {
    p1: u32,
    lo: u32,
    p2: u32,
}

impl Look {
    pub(crate) fn rows(&self) -> u32 {
        self.p1 + self.p2
    }

    /// The matrix products to run: first row, number of rows, and where their logits go.
    pub(crate) fn pieces(&self) -> impl Iterator<Item = (u32, u32, u32)> {
        [(0, self.p1, 0), (self.lo, self.p2, self.p1)].into_iter().filter(|p| p.1 > 0)
    }

    /// The token of logit `i`.
    pub(crate) fn token(&self, i: u32) -> u32 {
        if i < self.p1 {
            i
        } else {
            self.lo + (i - self.p1)
        }
    }
}

/// The state for the reply being written.
#[derive(Debug, Default)]
pub(crate) struct DraftWindow {
    win: Option<CjkDraftWindow>,
    hold: u32,
    misses: WindowMisses,
}

impl DraftWindow {
    /// For a model with these tokens; without a Chinese block it always looks at everything.
    pub(crate) fn new(tokens: Option<&Vec<String>>) -> Self {
        let s = settings();
        let mut win = tokens.filter(|_| s.auto).and_then(|t| detect_cjk_draft_window(t));
        if let (true, Some(lo), Some(hi)) = (s.auto, s.lo, s.hi) {
            win = Some(CjkDraftWindow {
                p1: win.map_or(7500, |w| w.p1),
                zh_lo: lo,
                zh_hi: hi,
            });
        }
        if let (Some(w), Some(p1)) = (&mut win, s.p1) {
            w.p1 = p1;
        }
        Self { win, ..Self::default() }
    }

    /// A new reply.
    pub(crate) fn reset(&mut self) {
        self.hold = 0;
        self.misses = WindowMisses::default();
    }

    /// For the draft after `token`, which is `confirmed` (part of the reply) or a draft itself. `m`: rows of the matrix.
    pub(crate) fn pick(&mut self, token: u32, confirmed: bool, m: u32) -> Look {
        let s = settings();
        let first = |p1: u32| Look { p1, lo: 0, p2: 0 };
        let set = if s.first > 0 { s.first.min(m) } else { m };
        let Some(w) = self.win else { return first(set) };
        let (lo, hi) = (w.zh_lo.min(m), w.zh_hi.min(m));
        // Everything before the Chinese block: only 32768 tokens lose drafts to names and rare words (JSON -11 %).
        let usual = if s.first > 0 { set } else { lo };
        let p1 = if s.dual { w.p1.min(lo) } else { 0 };
        let chinese = (lo..hi).contains(&token);
        if confirmed {
            // The first Chinese token after others is a miss as well, but one that is not repeated. Japanese mixes both.
            let seen = if self.hold > 0 { p1 } else { usual };
            self.misses.note(!chinese && token >= seen);
        }
        if chinese {
            self.hold = s.hold;
        } else if confirmed {
            self.hold = self.hold.saturating_sub(1);
        }
        if self.misses.too_many() {
            first(m)
        } else if self.hold > 0 && hi > lo {
            Look { p1, lo, p2: hi - lo }
        } else {
            first(usual)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_look_gives_back_the_token() {
        let l = Look {
            p1: 7500,
            lo: 95_726,
            p2: 52_549,
        };
        assert_eq!([0, 7499, 7500, 7505].map(|i| l.token(i)), [0, 7499, 95_726, 95_731]);
        assert_eq!(l.pieces().collect::<Vec<_>>(), [(0, 7500, 0), (95_726, 52_549, 7500)]);
        let all = Look { p1: 9, lo: 0, p2: 0 };
        assert_eq!((all.token(8), all.rows(), all.pieces().count()), (8, 9, 1));
    }

    #[test]
    fn the_window_follows_the_reply() {
        let win = CjkDraftWindow {
            p1: 7500,
            zh_lo: 95_000,
            zh_hi: 148_000,
        };
        let mut d = DraftWindow {
            win: Some(win),
            ..Default::default()
        };
        let all = 248_320;
        assert_eq!(d.pick(100, true, all).rows(), all, "the start of a reply");
        (0..20).for_each(|_| _ = d.pick(100, true, all));
        assert_eq!(d.pick(100, true, all).rows(), 95_000);
        assert_eq!(d.pick(100_000, true, all).rows(), 7500 + 53_000);
        assert_eq!(d.pick(100, false, all).rows(), 7500 + 53_000, "a draft does not end it");
        (0..8).for_each(|_| _ = d.pick(100, true, all));
        assert_eq!(d.pick(100, true, all).rows(), 95_000);
        (0..5).for_each(|_| _ = d.pick(200_000, true, all));
        assert_eq!(d.pick(100, true, all).rows(), all);
        d.reset();
        (0..20).for_each(|_| _ = d.pick(100, true, all));
        assert_eq!(d.pick(100, true, all).rows(), 95_000);
        assert_eq!(DraftWindow::default().pick(100, true, all).rows(), all);
    }

    #[test]
    fn detect_cjk_draft_window_handles_segmented_english_and_interleaved_vocabs() {
        // 1) English-only vocabulary -> None
        let en: Vec<String> = (0..32_768).map(|i| format!("tok{i}")).collect();
        assert_eq!(detect_cjk_draft_window(&en), None);

        // 2) Interleaved multilingual vocabulary (density < 50%) -> None
        let mixed: Vec<String> = (0..65_536)
            .map(|i| if i % 4 == 0 { "中".into() } else { format!("w{i}") })
            .collect();
        assert_eq!(detect_cjk_draft_window(&mixed), None);

        // 3) Segmented English + punctuation + dense CJK block + trailing non-CJK
        let mut toks: Vec<String> = (0..30_000).map(|i| format!("e{i}")).collect();
        toks[1710] = "。".into();
        toks[3709] = "，".into();
        toks[6115] = "！".into();
        toks[9800] = "？".into(); // beyond 8192 cap, should not push p1 past 8192
        toks[9990] = "的".into(); // leading CJK token in bucket 9 (just before bucket 10)
        toks.truncate(10_000);
        toks.extend((0..20_000).map(|_| "字".into()));
        toks.extend((0..5_000).map(|i| format!("tail{i}")));
        let win = detect_cjk_draft_window(&toks).expect("expected dense CJK block");
        assert_eq!(win.zh_lo, 9990);
        assert_eq!(win.zh_hi, 30_000);
        assert_eq!(win.p1, 6116);
    }

    #[test]
    fn draft_window_gives_way_to_other_scripts() {
        let misses = |every: usize, n: usize| {
            let mut m = WindowMisses::default();
            (0..n).for_each(|i| m.note(i % every == 0));
            m.too_many()
        };
        // A rare word now and then keeps the window; a text with every third token outside does not, after a few of them.
        assert!(!misses(20, 400) && !misses(50, 400));
        assert!(misses(3, 12) && misses(3, 400));
        // Back to English.
        let mut m = WindowMisses::default();
        (0..100).for_each(|_| m.note(true));
        (0..40).for_each(|_| m.note(false));
        assert!(m.too_many());
        (0..30).for_each(|_| m.note(false));
        assert!(!m.too_many());
    }
}
