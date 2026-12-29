//! Text the model may copy, written the way it would write it: agents show files with numbered lines, and the model
//! writes them back without the numbers, some models as a JSON string. Only guesses come from here, never the answer.
use ocak_tok::Tokenizer;

/// Shorter runs of numbered lines are not worth it.
const LINES: usize = 3;

/// "  12: text", "12|text", "00012| text", "12<tab>text": the number, and what follows it.
fn numbered(line: &str) -> Option<(u64, &str)> {
    let l = line.trim_start_matches(' ');
    let n = l.bytes().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 || n > 7 {
        return None;
    }
    let rest = &l[n..];
    let rest = rest
        .strip_prefix(": ")
        .or_else(|| rest.strip_prefix("| "))
        .or_else(|| rest.strip_prefix('\t'))
        .or_else(|| rest.strip_prefix('\u{2192}'))
        .or_else(|| rest.strip_prefix('|'))
        .or_else(|| (rest == ":").then_some(""))?;
    Some((l[..n].parse().ok()?, rest))
}

/// The runs of numbered lines in `text`, without their numbers.
pub fn files(text: &str) -> Vec<String> {
    let (mut all, mut now, mut lines, mut last) = (vec![], String::new(), 0, 0);
    let mut end = |now: &mut String, lines: &mut usize| {
        if *lines >= LINES {
            all.push(std::mem::take(now));
        }
        now.clear();
        *lines = 0;
    };
    for l in text.lines() {
        match numbered(l) {
            Some((n, rest)) if lines == 0 || n == last + 1 => {
                now.push_str(rest);
                now.push('\n');
                lines += 1;
                last = n;
            }
            Some((n, rest)) => {
                end(&mut now, &mut lines);
                now.push_str(rest);
                now.push('\n');
                lines = 1;
                last = n;
            }
            None => end(&mut now, &mut lines),
        }
    }
    end(&mut now, &mut lines);
    all
}

/// `s` escaped as the inside of a JSON string (without the quotes).
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 32 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// What the model may copy out of one part of a prompt, in tokens.
fn prepared(tk: &Tokenizer, part: &[u32]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let calls_in_json = tk.is_tekken();
    let mut bytes = Vec::new();
    for &t in part {
        bytes.extend_from_slice(tk.token_bytes_ref(t));
    }
    let text = String::from_utf8_lossy(&bytes);
    let files = files(&text);
    for f in &files {
        out.push(tk.encode(f, false, false));
        if calls_in_json {
            out.push(tk.encode(&json_escape(f), false, false));
        }
    }
    if files.is_empty() && calls_in_json && text.contains('\n') {
        out.push(tk.encode(&json_escape(&text), false, false));
    }
    out
}

/// The parts of the last prompt with their texts: a chat that goes on only adds to them.
#[derive(Default)]
pub(crate) struct Sources {
    parts: Vec<(Vec<u32>, Vec<Vec<u32>>)>,
}

impl Sources {
    /// What the model may copy out of the prompt `ids`, in tokens, in the order of the prompt.
    pub(crate) fn of(&mut self, tk: &Tokenizer, ids: &[u32]) -> Vec<Vec<u32>> {
        let mut n = 0;
        for part in ids.split(|&t| !tk.is_plain(t)).filter(|p| p.len() >= 16) {
            if self.parts.get(n).is_none_or(|p| p.0 != part) {
                self.parts.truncate(n);
                self.parts.push((part.to_vec(), prepared(tk, part)));
            }
            n += 1;
        }
        self.parts.truncate(n);
        self.parts.iter().flat_map(|p| p.1.iter().cloned()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_lines_go() {
        let t = "<file>\n1: fn a() {\n2:     b: 5\n3:\n4: }\n</file>\n7: x\n8: y\n";
        assert_eq!(files(t), ["fn a() {\n    b: 5\n\n}\n"]);
        assert_eq!(files("   9\ta\n  10\tb\n  11\tc"), ["a\nb\nc\n"]);
        assert_eq!(files("00001| a\n00002| \n00003| c\n1: x\n2: y\n3: z"), ["a\n\nc\n", "x\ny\nz\n"]);
        assert!(files("3 apples\n4 pears\n5 plums\n1999: a year\n12 : no").is_empty());
        assert_eq!(json_escape("a \"b\"\n\tc\\"), "a \\\"b\\\"\\n\\tc\\\\");
    }
}
