//! Tokenizers of text encoders (embedding models and rerankers): BERT's WordPiece, and the unigram model of
//! SentencePiece that XLM-RoBERTa and T5 use. They follow llama.cpp's `llama-vocab.cpp` (MIT).

use rustc_hash::FxHashMap;
use unicode_general_category::{get_general_category, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

/// The space mark in front of the first piece of a word.
const SPACE: &str = "\u{2581}";

/// WordPiece: words are lowered, split at spaces, punctuation and Chinese characters, then cut into the longest pieces.
pub(crate) struct WordPiece {
    pub lowercase: bool,
    pub strip_accents: bool,
    pub unknown: u32,
    /// Bytes of the longest token.
    pub longest: usize,
}

impl WordPiece {
    pub fn encode(&self, text: &str, ids: &FxHashMap<String, u32>, out: &mut Vec<u32>) {
        for word in self.words(text) {
            let word = format!("{SPACE}{word}");
            let start = out.len();
            let mut at = 0;
            while at < word.len() {
                let mut end = word.len().min(at + self.longest);
                let piece = loop {
                    if end <= at {
                        break None;
                    }
                    if let Some(id) = word.get(at..end).and_then(|p| ids.get(p)) {
                        break Some(*id);
                    }
                    end -= 1;
                };
                let Some(id) = piece else {
                    // One part without a token makes the whole word unknown.
                    out.truncate(start);
                    out.push(self.unknown);
                    break;
                };
                out.push(id);
                at = end;
            }
        }
    }

    fn words(&self, text: &str) -> Vec<String> {
        let chars: Box<dyn Iterator<Item = char> + '_> = if self.strip_accents {
            Box::new(text.nfd().filter(|c| get_general_category(*c) != G::NonspacingMark))
        } else {
            Box::new(text.chars())
        };
        let mut words = vec![String::new()];
        for c in chars {
            let class = get_general_category(c);
            if c.is_whitespace() {
                words.push(String::new());
            } else if c == '\u{FFFD}' || matches!(class, G::Control | G::Format | G::PrivateUse) {
                continue;
            } else {
                let alone = stands_alone(c, class);
                if alone {
                    words.push(String::new());
                }
                if let Some(w) = words.last_mut() {
                    if self.lowercase {
                        w.extend(c.to_lowercase());
                    } else {
                        w.push(c);
                    }
                }
                if alone {
                    words.push(String::new());
                }
            }
        }
        words.retain(|w| !w.is_empty());
        words
    }
}

/// Punctuation, ASCII symbols and Chinese characters are words of their own.
fn stands_alone(c: char, class: G) -> bool {
    c.is_ascii_punctuation()
        || matches!(
            class,
            G::ConnectorPunctuation
                | G::DashPunctuation
                | G::OpenPunctuation
                | G::ClosePunctuation
                | G::InitialPunctuation
                | G::FinalPunctuation
                | G::OtherPunctuation
        )
        || matches!(c as u32,
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F
            | 0x2B920..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

/// Unigram: of all ways to cut the text into tokens, the one with the highest sum of scores.
pub(crate) struct Unigram {
    /// Tokens that can be found in text, sorted by their bytes, with what each adds to the sum.
    sorted: Vec<(Box<[u8]>, u32, f64)>,
    /// Tokens the normalizer leaves as they are, longest first.
    user: Vec<Box<[u8]>>,
    unknown: u32,
    unknown_score: f64,
    byte_tokens: Option<Box<[u32; 256]>>,
    map: CharMap,
    space_prefix: bool,
    merge_spaces: bool,
}

/// What a `Unigram` is made from.
pub(crate) struct UnigramParts<'a> {
    pub tokens: &'a [String],
    pub scores: &'a [f32],
    pub types: &'a [i32],
    pub byte_tokens: &'a [Option<u32>; 256],
    pub unknown: u32,
    /// `tokenizer.ggml.precompiled_charsmap`.
    pub map: Vec<u8>,
    pub space_prefix: bool,
    pub merge_spaces: bool,
}

impl Unigram {
    pub fn new(p: UnigramParts) -> Self {
        const NORMAL: i32 = 1;
        const USER: i32 = 4;
        const UNUSED: i32 = 5;
        let mut sorted = Vec::with_capacity(p.tokens.len());
        let mut user = Vec::new();
        let mut lowest = f32::MAX;
        for (id, tok) in p.tokens.iter().enumerate() {
            let ty = p.types.get(id).copied().unwrap_or(NORMAL);
            let score = p.scores.get(id).copied().unwrap_or(0.0);
            if ty == NORMAL {
                lowest = lowest.min(score);
            }
            if tok.is_empty() || !matches!(ty, NORMAL | USER | UNUSED) {
                continue;
            }
            let bytes: Box<[u8]> = tok.as_bytes().into();
            if ty == USER {
                user.push(bytes.clone());
            }
            sorted.push((bytes, id as u32, if ty == USER { 0.0 } else { score as f64 }));
        }
        // Of two tokens with the same text the last one counts.
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        sorted.dedup_by(|b, a| a.0 == b.0);
        user.sort_by_key(|u| std::cmp::Reverse(u.len()));
        let mut byte_tokens = Box::new([0; 256]);
        let all = p.byte_tokens.iter().zip(byte_tokens.iter_mut()).all(|(b, slot)| {
            *slot = b.unwrap_or(0);
            b.is_some()
        });
        Self {
            sorted,
            user,
            unknown: p.unknown,
            unknown_score: (lowest - 10.0) as f64,
            byte_tokens: all.then_some(byte_tokens),
            map: CharMap::new(&p.map),
            space_prefix: p.space_prefix,
            merge_spaces: p.merge_spaces,
        }
    }

    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let text = self.normalize(text.as_bytes());
        #[derive(Clone, Copy)]
        struct Best {
            id: u32,
            from: usize,
            sum: f64,
        }
        let mut best = vec![
            Best {
                id: self.unknown,
                from: 0,
                sum: f64::MIN,
            };
            text.len() + 1
        ];
        best[0].sum = 0.0;
        let mut at = 0;
        while at < text.len() {
            let char_end = at + char_len(&text[at..]);
            let sum = best[at].sum;
            let mut offer = |end: usize, id: u32, score: f64| {
                if sum + score > best[end].sum {
                    best[end] = Best {
                        id,
                        from: at,
                        sum: sum + score,
                    };
                }
            };
            let mut whole_char = false;
            // The tokens that start with the bytes read so far.
            let mut range = &self.sorted[..];
            for (n, b) in text[at..].iter().enumerate() {
                let next = |t: &(Box<[u8]>, u32, f64)| t.0.get(n).copied();
                let from = range.partition_point(|t| next(t) < Some(*b));
                range = &range[from..];
                range = &range[..range.partition_point(|t| next(t) <= Some(*b))];
                let Some(first) = range.first() else { break };
                if first.0.len() == n + 1 {
                    whole_char |= at + n + 1 == char_end;
                    offer(at + n + 1, first.1, first.2);
                }
            }
            if !whole_char {
                offer(char_end, self.unknown, self.unknown_score);
            }
            at = char_end;
        }
        let start = out.len();
        let mut end = text.len();
        let mut after_unknown = false;
        while end > 0 {
            let b = best[end];
            let unknown = b.id == self.unknown;
            match &self.byte_tokens {
                Some(ids) if unknown => out.extend(text[b.from..end].iter().rev().map(|b| ids[*b as usize])),
                // Unknown characters in a row are one token.
                _ if unknown && after_unknown => {}
                _ => out.push(b.id),
            }
            after_unknown = unknown;
            end = b.from;
        }
        out[start..].reverse();
    }

    fn normalize(&self, text: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(text.len() * 2);
        let (mut prefixed, mut in_word) = (false, false);
        let mut at = 0;
        while at < text.len() {
            let rest = &text[at..];
            let user = self.user.iter().find(|u| rest.starts_with(u)).map(|u| u.len());
            let (piece, used) = match user {
                Some(n) => (&rest[..n], n),
                None => self.map.longest(rest).unwrap_or_else(|| {
                    let n = char_len(rest);
                    (&rest[..n], n)
                }),
            };
            for b in piece {
                if *b != b' ' {
                    if !in_word {
                        in_word = true;
                        if (self.space_prefix && !prefixed) || self.merge_spaces {
                            out.extend_from_slice(SPACE.as_bytes());
                            prefixed = true;
                        }
                    }
                    out.push(*b);
                } else {
                    in_word = false;
                    if !self.merge_spaces {
                        out.extend_from_slice(SPACE.as_bytes());
                    }
                }
            }
            at += used;
        }
        out
    }
}

/// Bytes of the character at the start of `text`, at least 1 and at most all of it.
fn char_len(text: &[u8]) -> usize {
    let n = match text[0] {
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xFF => 4,
        _ => 1,
    };
    n.min(text.len())
}

/// Replacements of character sequences (NFKC and more): a double-array trie, and the texts its leaves point to.
#[derive(Default)]
struct CharMap {
    trie: Vec<u32>,
    texts: Vec<u8>,
}

impl CharMap {
    fn new(blob: &[u8]) -> Self {
        let parts = blob.split_first_chunk::<4>().and_then(|(n, rest)| {
            let n = u32::from_le_bytes(*n) as usize;
            (n < rest.len()).then(|| rest.split_at(n))
        });
        let Some((trie, texts)) = parts else { return Self::default() };
        Self {
            trie: trie.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            texts: texts.to_vec(),
        }
    }

    /// The replacement of the longest known sequence at the start of `text`, and that sequence's length.
    fn longest(&self, text: &[u8]) -> Option<(&[u8], usize)> {
        let base = |node: u32| (node >> 10) << ((node & (1 << 9)) >> 6);
        let mut at = base(*self.trie.first()?);
        let mut found = None;
        for (i, b) in text.iter().enumerate() {
            at ^= *b as u32;
            let Some(node) = self.trie.get(at as usize).copied() else { break };
            if *b == 0 || node & (1 << 31 | 0xFF) != *b as u32 {
                break;
            }
            at ^= base(node);
            if node >> 8 & 1 == 1 {
                let value = self.trie.get(at as usize).map(|v| v & !(1 << 31));
                found = value.map(|v| (v as usize, i + 1));
            }
        }
        let (from, len) = found?;
        let texts = self.texts.get(from..)?;
        let end = texts.iter().position(|b| *b == 0)?;
        Some((&texts[..end], len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wordpiece_splits_words_and_takes_the_longest_pieces() {
        let vocab = ["[UNK]", "▁un", "aff", "able", "▁cafe", "▁!", "▁中", "▁文", "▁i"];
        let ids: FxHashMap<String, u32> = vocab.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let mut wp = WordPiece {
            lowercase: true,
            strip_accents: true,
            unknown: 0,
            longest: 8,
        };
        let run = |wp: &WordPiece, t: &str| {
            let mut out = Vec::new();
            wp.encode(t, &ids, &mut out);
            out
        };
        assert_eq!(run(&wp, "UnAffable  Café!\u{200B}中文 İ"), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(run(&wp, "unaffx cafe"), [0, 4]);
        assert_eq!(run(&wp, " \n"), [0u32; 0]);
        wp.strip_accents = false;
        assert_eq!(run(&wp, "Café cafe"), [0, 4]);
    }

    fn unigram(map: Vec<u8>, merge_spaces: bool) -> Unigram {
        let tokens = ["<unk>", "▁", "a", "b", "ab", "▁ab", "abc", "<x_y>"].map(String::from);
        Unigram::new(UnigramParts {
            tokens: &tokens,
            scores: &[0.0, -2.0, -3.0, -3.0, -4.0, -5.0, -20.0, 0.0],
            types: &[2, 1, 1, 1, 1, 1, 1, 4],
            byte_tokens: &[None; 256],
            unknown: 0,
            map,
            space_prefix: true,
            merge_spaces,
        })
    }

    #[test]
    fn unigram_finds_the_best_sum() {
        let u = unigram(Vec::new(), true);
        let run = |u: &Unigram, t: &str| {
            let mut out = Vec::new();
            u.encode(t, &mut out);
            out
        };
        assert_eq!(run(&u, "ab  ba "), [5, 1, 3, 2]);
        // Unknown characters in a row are one token, and `abc` is better than `ab` with an unknown one.
        assert_eq!(run(&u, "çöa"), [1, 0, 2]);
        assert_eq!(run(&u, "abc"), [1, 6]);
        assert_eq!(run(&u, "a<x_y>b"), [1, 2, 7, 3]);
        assert_eq!(run(&unigram(Vec::new(), false), "a  "), [1, 2, 1, 1]);
        assert!(run(&u, "").is_empty());
    }

    #[test]
    fn damaged_character_maps_do_no_harm() {
        let mut seed = 7u32;
        for n in 0..300usize {
            let mut blob: Vec<u8> = (0..n * 3)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (seed >> 16) as u8
                })
                .collect();
            if blob.len() > 8 {
                blob[..4].copy_from_slice(&(n as u32 * 2).to_le_bytes());
            }
            let u = unigram(blob, true);
            u.encode("ab ç 中文 \u{0} fi ½ ab", &mut Vec::new());
        }
    }
}
