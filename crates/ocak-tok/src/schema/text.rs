//! What a schema says about strings (`pattern`, `format`, lengths) and about the size of numbers.
use super::{ByteSet, Nfa, Res};
use regex_syntax::hir::{Class, ClassUnicode, ClassUnicodeRange, Hir, HirKind, Look};
use regex_syntax::utf8::Utf8Sequences;
use serde_json::Value;

/// Longest `minLength` / `maxLength` that is enforced: every character of such a string is a state of its own.
pub(super) const MAX_LENGTH: u64 = 256;

const DATE: &str = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])";
const TIME: &str = r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,6})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)";

fn format_pattern(name: &str) -> Option<String> {
    Some(match name {
        "date" => format!("^{DATE}$"),
        "time" => format!("^{TIME}$"),
        "date-time" => format!("^{DATE}T{TIME}$"),
        "uuid" => "^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$".into(),
        "email" => r"^[A-Za-z0-9_%+-]+(\.[A-Za-z0-9_%+-]+)*@([A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,24}$".into(),
        "ipv4" => r"^((25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$".into(),
        _ => return None,
    })
}

/// JSON Schema's patterns are those of JavaScript, where `\d`, `\w` and `\s` know no Unicode.
fn ascii_classes(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('d') => out.push_str("[0-9]"),
            Some('D') => out.push_str("[^0-9]"),
            Some('w') => out.push_str("[0-9A-Za-z_]"),
            Some('W') => out.push_str("[^0-9A-Za-z_]"),
            Some('s') => out.push_str(r"[ \t\n\r\x0B\x0C\u{A0}\u{FEFF}]"),
            Some('S') => out.push_str(r"[^ \t\n\r\x0B\x0C\u{A0}\u{FEFF}]"),
            // An escape that only JavaScript needs.
            Some('/') => out.push('/'),
            Some(e) => out.extend(['\\', e]),
            None => out.push('\\'),
        }
    }
    out
}

impl Nfa {
    /// A JSON string with what `schema` asks of it. What cannot be enforced is left out, as it always was.
    pub(super) fn string_as(&mut self, schema: &Value, next: u32) -> Res<u32> {
        let format = schema.get("format").and_then(Value::as_str).and_then(format_pattern);
        let pattern = schema.get("pattern").and_then(Value::as_str).map(str::to_string);
        if let Some(hir) = pattern.or(format).and_then(|p| parse(&p)) {
            let (states, close) = (self.edges.len(), self.lit(b"\"", next)?);
            if let Some(body) = self.pattern(&hir, close)? {
                return self.lit(b"\"", body);
            }
            self.edges.truncate(states);
            self.eps.truncate(states);
        }
        let length = |k: &str| schema.get(k).and_then(Value::as_u64);
        let min = length("minLength").unwrap_or(0).min(MAX_LENGTH);
        let max = length("maxLength").filter(|&m| m <= MAX_LENGTH && m >= min);
        if min == 0 && max.is_none() {
            return self.string(next);
        }
        let close = self.lit(b"\"", next)?;
        let any = any_char();
        let mut at = match max {
            None => self.star(close, &|n, back| n.chars(&any, back))?,
            Some(max) => {
                let mut at = close;
                for _ in min..max {
                    let c = self.chars(&any, at)?;
                    at = self.opt(c, close)?;
                }
                at
            }
        };
        for _ in 0..min {
            at = self.chars(&any, at)?;
        }
        self.lit(b"\"", at)
    }

    /// `(body)*` then `next`.
    fn star(&mut self, next: u32, body: &dyn Fn(&mut Self, u32) -> Res<u32>) -> Res<u32> {
        let hub = self.state()?;
        let b = body(self, hub)?;
        self.eps[hub as usize].extend([b, next]);
        Ok(hub)
    }

    /// One character of `class`, written as in a JSON string.
    fn chars(&mut self, class: &ClassUnicode, next: u32) -> Res<u32> {
        let has = |c: char| class.iter().any(|r| r.start() <= c && c <= r.end());
        let mut alts = Vec::new();
        for (c, short) in [
            ('"', b'"'),
            ('\\', b'\\'),
            ('\n', b'n'),
            ('\r', b'r'),
            ('\t', b't'),
            ('\x08', b'b'),
            ('\x0C', b'f'),
        ] {
            if has(c) {
                alts.push(self.lit(&[b'\\', short], next)?);
            }
        }
        let mut plain = class.clone();
        plain.difference(&ClassUnicode::new([
            ClassUnicodeRange::new('\0', '\x1F'),
            ClassUnicodeRange::new('"', '"'),
            ClassUnicodeRange::new('\\', '\\'),
        ]));
        let mut single = ByteSet::default();
        // Sequences with the same end share its states.
        let mut tails = std::collections::HashMap::new();
        for r in plain.iter() {
            for seq in Utf8Sequences::new(r.start(), r.end()) {
                let bytes = seq.as_slice();
                if let [one] = bytes {
                    single = single.union(ByteSet::range(one.start, one.end));
                    continue;
                }
                let mut at = next;
                for b in bytes[1..].iter().rev() {
                    let key = (b.start, b.end, at);
                    at = match tails.get(&key) {
                        Some(&s) => s,
                        None => {
                            let s = self.set(ByteSet::range(b.start, b.end), at)?;
                            tails.insert(key, s);
                            s
                        }
                    };
                }
                alts.push(self.set(ByteSet::range(bytes[0].start, bytes[0].end), at)?);
            }
        }
        if single.0 != [0; 4] {
            alts.push(self.set(single, next)?);
        }
        self.alt(&alts)
    }

    /// The whole text of a string that `hir` is found in, then `next`; `None` for what an automaton of this kind cannot
    /// check.
    fn pattern(&mut self, hir: &Hir, next: u32) -> Res<Option<u32>> {
        if let HirKind::Alternation(all) = hir.kind() {
            let mut alts = Vec::new();
            for h in all {
                let Some(s) = self.pattern(h, next)? else { return Ok(None) };
                alts.push(s);
            }
            return Ok(Some(self.alt(&alts)?));
        }
        let parts = match hir.kind() {
            HirKind::Concat(parts) => parts.as_slice(),
            _ => std::slice::from_ref(hir),
        };
        let from_start = parts.first().is_some_and(|h| *h.kind() == HirKind::Look(Look::Start));
        let any = any_char();
        // A `$` goes past the characters that may follow without it.
        let mut at = self.star(next, &|n, back| n.chars(&any, back))?;
        for h in parts[usize::from(from_start)..].iter().rev() {
            let Some(s) = self.hir(h, at, next)? else { return Ok(None) };
            at = s;
        }
        if !from_start {
            at = self.star(at, &|n, back| n.chars(&any, back))?;
        }
        Ok(Some(at))
    }

    /// `hir`, then `next`; `end` is the end of the string.
    fn hir(&mut self, hir: &Hir, next: u32, end: u32) -> Res<Option<u32>> {
        Ok(Some(match hir.kind() {
            HirKind::Empty => next,
            HirKind::Look(Look::End) => end,
            HirKind::Look(_) => return Ok(None),
            HirKind::Literal(l) => {
                let Ok(text) = std::str::from_utf8(&l.0) else { return Ok(None) };
                let mut at = next;
                for c in text.chars().rev() {
                    at = self.chars(&ClassUnicode::new([ClassUnicodeRange::new(c, c)]), at)?;
                }
                at
            }
            HirKind::Class(Class::Unicode(c)) if c.iter().next().is_some() => self.chars(c, next)?,
            HirKind::Class(_) => return Ok(None),
            HirKind::Capture(c) => return self.hir(&c.sub, next, end),
            HirKind::Concat(all) => {
                let mut at = next;
                for h in all.iter().rev() {
                    let Some(s) = self.hir(h, at, end)? else { return Ok(None) };
                    at = s;
                }
                at
            }
            HirKind::Alternation(all) => {
                let mut alts = Vec::new();
                for h in all {
                    let Some(s) = self.hir(h, next, end)? else { return Ok(None) };
                    alts.push(s);
                }
                self.alt(&alts)?
            }
            HirKind::Repetition(r) => {
                if u64::from(r.max.unwrap_or(r.min)) > MAX_LENGTH {
                    return Ok(None);
                }
                let mut at = next;
                match r.max {
                    Some(max) => {
                        for _ in r.min..max {
                            let Some(s) = self.hir(&r.sub, at, end)? else { return Ok(None) };
                            at = self.opt(s, next)?;
                        }
                    }
                    None => {
                        let hub = self.state()?;
                        let Some(s) = self.hir(&r.sub, hub, end)? else { return Ok(None) };
                        self.eps[hub as usize].extend([s, next]);
                        at = hub;
                    }
                }
                for _ in 0..r.min {
                    let Some(s) = self.hir(&r.sub, at, end)? else { return Ok(None) };
                    at = s;
                }
                at
            }
        }))
    }

    /// A number between the bounds of `schema`. Those of a `number` are taken to the next whole number outside.
    pub(super) fn number_as(&mut self, schema: &Value, whole: bool, next: u32) -> Res<u32> {
        let (lo, hi) = bounds(schema, whole);
        if lo.is_none() && hi.is_none() {
            return if whole { self.integer(next) } else { self.number(next) };
        }
        if lo.zip(hi).is_some_and(|(l, h)| l > h) {
            return Err("minimum is above maximum".into());
        }
        let mut alts = Vec::new();
        // From zero up, and the negative ones as a minus with the number from zero up.
        if hi.is_none_or(|h| h >= 0) {
            alts.push(self.size(lo.unwrap_or(0).max(0) as u64, hi.map(|h| h as u64), whole, next)?);
        }
        if lo.is_none_or(|l| l < 0) {
            let from = hi.map_or(0, |h| h.min(0).unsigned_abs()).max(u64::from(whole));
            let to = lo.map(i64::unsigned_abs);
            let size = self.size(from, to, whole, next)?;
            alts.push(self.lit(b"-", size)?);
        }
        self.alt(&alts)
    }

    /// A number without a sign.
    fn size(&mut self, lo: u64, hi: Option<u64>, whole: bool, next: u32) -> Res<u32> {
        if whole {
            return self.digits_between(lo, hi, next);
        }
        let digits = self.digits(next)?;
        let dot = self.lit(b".", digits)?;
        let fraction = self.opt(dot, next)?;
        let Some(hi) = hi else {
            return self.digits_between(lo, None, fraction);
        };
        // The largest one has no fraction but zeros.
        let zeros = {
            let hub = self.state()?;
            let zero = ByteSet::of(b"0");
            self.edges[hub as usize].push((zero, hub));
            self.eps[hub as usize].push(next);
            let first = self.set(zero, hub)?;
            let dot = self.lit(b".", first)?;
            self.opt(dot, next)?
        };
        let largest = self.lit(hi.to_string().as_bytes(), zeros)?;
        if lo == hi {
            return Ok(largest);
        }
        let below = self.digits_between(lo, Some(hi - 1), fraction)?;
        self.alt(&[below, largest])
    }

    /// A whole number from `lo` to `hi`, without leading zeros.
    fn digits_between(&mut self, lo: u64, hi: Option<u64>, next: u32) -> Res<u32> {
        let mut alts = Vec::new();
        let first = lo.to_string().len();
        let last = hi.map_or(first, |h| h.to_string().len());
        for n in first..=last {
            let from = if n == first {
                lo.to_string()
            } else {
                format!("1{}", "0".repeat(n - 1))
            };
            let to = match hi {
                Some(h) if n == last => h.to_string(),
                _ => "9".repeat(n),
            };
            alts.push(self.same_length(from.as_bytes(), to.as_bytes(), next)?);
        }
        if hi.is_none() {
            // Every longer one.
            let hub = self.digits(next)?;
            let mut at = hub;
            for _ in 1..first {
                at = self.set(ByteSet::range(b'0', b'9'), at)?;
            }
            alts.push(self.set(ByteSet::range(b'1', b'9'), at)?);
        }
        self.alt(&alts)
    }

    fn same_length(&mut self, lo: &[u8], hi: &[u8], next: u32) -> Res<u32> {
        let (Some(&l), Some(&h)) = (lo.first(), hi.first()) else {
            return Ok(next);
        };
        let (nines, zeros) = (vec![b'9'; lo.len() - 1], vec![b'0'; lo.len() - 1]);
        if lo[1..] == zeros && hi[1..] == nines {
            let mut at = next;
            for _ in 1..lo.len() {
                at = self.set(ByteSet::range(b'0', b'9'), at)?;
            }
            return self.set(ByteSet::range(l, h), at);
        }
        if l == h {
            let rest = self.same_length(&lo[1..], &hi[1..], next)?;
            return self.set(ByteSet::range(l, l), rest);
        }
        let above = self.same_length(&lo[1..], &nines, next)?;
        let below = self.same_length(&zeros, &hi[1..], next)?;
        let mut alts = vec![self.set(ByteSet::range(l, l), above)?, self.set(ByteSet::range(h, h), below)?];
        if l + 1 < h {
            let rest = self.same_length(&zeros, &nines, next)?;
            alts.push(self.set(ByteSet::range(l + 1, h - 1), rest)?);
        }
        self.alt(&alts)
    }
}

fn any_char() -> ClassUnicode {
    ClassUnicode::new([ClassUnicodeRange::new('\0', '\u{10FFFF}')])
}

fn parse(pattern: &str) -> Option<Hir> {
    let mut parser = regex_syntax::ParserBuilder::new().nest_limit(50).build();
    parser.parse(&ascii_classes(pattern)).ok()
}

fn bounds(schema: &Value, whole: bool) -> (Option<i64>, Option<i64>) {
    const MOST: f64 = 1e15;
    let get = |k: &str| schema.get(k).and_then(Value::as_f64).filter(|v| v.abs() <= MOST);
    // Draft 4 has `exclusiveMinimum: true` beside `minimum`.
    let strict = |k: &str| schema.get(k).and_then(Value::as_bool).unwrap_or(false);
    let step = |on: bool| i64::from(on && whole);
    let lo = get("minimum").map(|v| match whole {
        true => v.ceil() as i64 + step(strict("exclusiveMinimum") && v.fract() == 0.0),
        false => v.floor() as i64,
    });
    let hi = get("maximum").map(|v| match whole {
        true => v.floor() as i64 - step(strict("exclusiveMaximum") && v.fract() == 0.0),
        false => v.ceil() as i64,
    });
    let above = get("exclusiveMinimum").map(|v| v.floor() as i64 + step(true));
    let below = get("exclusiveMaximum").map(|v| v.ceil() as i64 - step(true));
    (lo.max(above), [hi, below].into_iter().flatten().min())
}

#[cfg(test)]
mod tests {
    use crate::SchemaGrammar;
    use serde_json::{json, Value};

    fn accepts(schema: &Value, doc: &str) -> bool {
        let mut g = SchemaGrammar::new(schema).unwrap();
        doc.bytes().all(|b| g.feed_byte(b)) && g.is_complete()
    }

    fn check(rest: Value, good: &[&str], bad: &[&str]) {
        let mut schema = json!({"type": "string"});
        schema.as_object_mut().unwrap().extend(rest.as_object().unwrap().clone());
        for g in good {
            assert!(accepts(&schema, g), "{schema} must take {g}");
        }
        for b in bad {
            assert!(!accepts(&schema, b), "{schema} must not take {b}");
        }
    }

    #[test]
    fn strings_keep_to_their_pattern() {
        check(
            json!({"pattern": "^[A-Z]{3}$"}),
            &["\"ABC\""],
            &["\"AB\"", "\"ABCD\"", "\"abc\"", "\"\""],
        );
        check(
            json!({"pattern": r"^(\d+|n/a)$"}),
            &["\"42\"", "\"n/a\""],
            &["\"\"", "\"4a\"", "\"٣\""],
        );
        check(json!({"pattern": "^a$|^b"}), &["\"a\"", "\"b\"", "\"bcd\""], &["\"ab\""]);
        check(json!({"pattern": "cat"}), &["\"cat\"", "\"a cat ş\""], &["\"dog\""]);
        check(json!({"pattern": r"^[\w.-]+$"}), &["\"a_b-c.d\""], &["\"a b\""]);
        check(json!({"pattern": r"^[\w-.]+\/$"}), &["\"a_b-c.d/\""], &["\"a b/\""]);
        check(json!({"pattern": r"^[^\d]$"}), &["\"ş\"", "\"🚀\""], &["\"5\"", "\"ab\""]);
        // What JSON writes with a backslash.
        check(json!({"pattern": r#"^["\\ğ]+$"#}), &[r#""\"\\ğ""#], &["\"g\"", "\"\\n\""]);
        check(json!({"pattern": "^.\n$"}), &[r#""x\n""#], &["\"x\n\""]);
        // Cannot be checked: any string.
        check(json!({"pattern": "(?=a)b"}), &["\"zzz\""], &["1"]);
        check(json!({"pattern": r"a\b"}), &["\"zzz\""], &["1"]);
    }

    #[test]
    fn strings_keep_to_their_format_and_length() {
        check(json!({"format": "date"}), &["\"2027-01-31\""], &["\"2027-13-01\"", "\"soon\""]);
        check(
            json!({"format": "date-time"}),
            &["\"2027-01-31T23:59:00Z\"", "\"2027-01-31T23:59:00.5+03:00\""],
            &["\"2027-01-31\""],
        );
        check(json!({"format": "email"}), &["\"a.b@c-d.org\""], &["\"a.b\"", "\"@c.org\""]);
        check(json!({"format": "ipv4"}), &["\"192.168.0.255\""], &["\"192.168.0.256\""]);
        check(json!({"format": "unknown"}), &["\"x\""], &[]);
        check(
            json!({"minLength": 1}),
            &["\"a\"", "\"ş\"", r#""\n""#, "\"a longer one\""],
            &["\"\""],
        );
        check(
            json!({"minLength": 2, "maxLength": 3}),
            &["\"ab\"", "\"ğüş\""],
            &["\"a\"", "\"abcd\""],
        );
        check(json!({"maxLength": 100000}), &["\"a\"", "\"\""], &[]);
    }

    #[test]
    fn numbers_keep_to_their_bounds() {
        let ranges = [(0, 5), (3, 5), (-3, 12), (7, 1234), (-250, -99), (-5, 0), (100, 100), (98, 1002)];
        for (lo, hi) in ranges {
            let whole = json!({"type": "integer", "minimum": lo, "maximum": hi});
            let above = json!({"type": "integer", "exclusiveMinimum": lo - 1});
            let below = json!({"type": "integer", "maximum": hi});
            let number = json!({"type": "number", "minimum": lo, "maximum": hi});
            for n in -1300..1300 {
                let t = n.to_string();
                let inside = (lo..=hi).contains(&n);
                assert_eq!(accepts(&whole, &t), inside, "{n} in {lo}..={hi}");
                assert_eq!(accepts(&number, &t), inside, "{n} in {lo}..={hi} as a number");
                assert_eq!(accepts(&above, &t), n >= lo, "{n} from {lo}");
                assert_eq!(accepts(&below, &t), n <= hi, "{n} to {hi}");
                let half = f64::from(n) + if n < 0 { -0.5 } else { 0.5 };
                let inside = f64::from(lo) <= half && half <= f64::from(hi);
                assert_eq!(accepts(&number, &half.to_string()), inside, "{half} in {lo}..={hi}");
                assert!(!accepts(&whole, &half.to_string()));
            }
            assert!(!accepts(&whole, "007") && !accepts(&whole, "-"));
        }
        let score = json!({"type": "number", "minimum": 0, "maximum": 1});
        for t in ["0", "0.75", "1", "1.0"] {
            assert!(accepts(&score, t), "{t}");
        }
        for t in ["1.01", "2", "-0.1", "1."] {
            assert!(!accepts(&score, t), "{t}");
        }
        assert!(SchemaGrammar::new(&json!({"type": "integer", "minimum": 3, "maximum": 2})).is_err());
        assert!(accepts(&json!({"type": "number", "minimum": -1e300}), "5e3"));
    }

    /// `OCAK_TEST_GGUF=model.gguf cargo test --release -p ocak-tok --lib masks_match -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn masks_match_a_walk_through_every_token() {
        let path = std::env::var("OCAK_TEST_GGUF").unwrap();
        let tok = crate::Tokenizer::from_gguf(&ocak_gguf::GgufFile::open(&path).unwrap()).unwrap();
        let schema = json!({"type": "object", "required": ["a", "b", "c", "d"], "properties": {
            "a": {"type": "string", "maxLength": 40}, "b": {"type": "string", "pattern": "^[A-Zğ]+-\\d{2}$"},
            "c": {"type": "number", "minimum": 0, "maximum": 12}, "d": {"type": "string"}}});
        let doc = r#"{"a": "The quick brown fox 🦊 and ş \\n", "b": "ABğ-42", "c": 11.5, "d": "x y"}"#;
        let mut g = SchemaGrammar::new(&schema).unwrap();
        let (mut ms, mut worst) = (0.0, 0f64);
        for b in doc.bytes() {
            let mut logits = vec![0f32; tok.n_vocab()];
            let t = std::time::Instant::now();
            g.mask_logits(&tok, &mut logits);
            let took = t.elapsed().as_secs_f64() * 1e3;
            (ms, worst) = (ms + took, worst.max(took));
            for (id, l) in logits.iter().enumerate() {
                let bytes = tok.token_bytes(id as u32);
                let mut h = g.clone();
                let ok = !bytes.is_empty() && bytes.iter().all(|&b| h.feed_byte(b));
                assert_eq!(l.is_finite(), g.allows(&tok, id as u32), "token {id} {bytes:?}");
                assert_eq!(
                    l.is_finite(),
                    if tok.is_eog(id as u32) { g.is_complete() } else { ok },
                    "token {id} {bytes:?}"
                );
            }
            assert!(g.feed_byte(b), "{}", b as char);
        }
        assert!(g.is_complete());
        println!("{:.2} ms a mask, {worst:.1} at most", ms / doc.len() as f64);
    }

    #[test]
    fn maps_and_an_all_of_with_one_schema() {
        let map = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        assert!(accepts(&map, r#"{"a": 1, "b" : 2}"#) && accepts(&map, "{}"));
        assert!(!accepts(&map, r#"{"a": "x"}"#));
        let one = json!({"allOf": [{"$ref": "#/$defs/c"}], "description": "x", "$defs": {"c": {"enum": ["r", "g"]}}});
        assert!(accepts(&one, "\"r\"") && !accepts(&one, "\"b\""));
    }
}
