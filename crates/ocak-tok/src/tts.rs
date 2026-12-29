//! Text for speech models: runs a model's own `tts` template, which turns text into the phonemes the model speaks.
//!
//! The template uses three functions that llama.cpp defines (`docs/tts-norm-patterns.md` there): `tts_norm_scan` and
//! `tts_norm_sub` for a small pattern language, and `tts_dict` for the dictionaries stored in the model file.
use crate::template::on_deep_stack;
use minijinja::value::{Enumerator, Object, ObjectRepr};
use minijinja::{Error, ErrorKind, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type Ranges = &'static [(u32, u32)];

const SPACE: Ranges = &[
    (0x09, 0x0D),
    (0x20, 0x20),
    (0x85, 0x85),
    (0xA0, 0xA0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
];
const PUNCT: Ranges = &[
    (0x21, 0x2F),
    (0x3A, 0x40),
    (0x5B, 0x60),
    (0x7B, 0x7E),
    (0xA1, 0xA9),
    (0xAB, 0xB4),
    (0xB6, 0xB9),
    (0xBB, 0xBF),
    (0xD7, 0xD7),
    (0xF7, 0xF7),
    (0x2010, 0x2027),
    (0x2030, 0x205E),
    (0x20A0, 0x20CF),
    (0x2100, 0x2BFF),
    (0x3001, 0x3003),
    (0x3008, 0x3020),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x30FB, 0x30FB),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE6B),
    (0xFF01, 0xFF0F),
    (0xFF1A, 0xFF20),
    (0xFF3B, 0xFF40),
    (0xFF5B, 0xFF65),
    (0x1F000, 0x1FAFF),
];
const CONTROL: Ranges = &[(0, 0x1F), (0x7F, 0x9F), (0x200B, 0x200F), (0x2060, 0x206F), (0xFEFF, 0xFEFF)];
const HAN: Ranges = &[
    (0x2E80, 0x2FDF),
    (0x3005, 0x3005),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303B),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x323AF),
];

const MAX_REPEAT: usize = 1000;
const MAX_PATTERN: usize = 4096;
/// Groups inside groups; the limit keeps a hostile pattern from using up the stack.
const MAX_DEPTH: usize = 64;

fn within(r: Ranges, c: char) -> bool {
    r.iter().any(|&(a, b)| (a..=b).contains(&(c as u32)))
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '\u{AA}' | '\u{B5}' | '\u{BA}')
        || (c >= '\u{C0}' && !within(SPACE, c) && !within(PUNCT, c) && !within(CONTROL, c))
}

fn in_class(kind: u8, c: char) -> bool {
    match kind {
        b'd' => c.is_ascii_digit(),
        b's' => within(SPACE, c),
        b'p' => within(PUNCT, c),
        b'a' => is_word(c) && !c.is_ascii_digit(),
        b'w' => is_word(c),
        b'u' => c.is_ascii_uppercase(),
        b'l' => c.is_ascii_lowercase(),
        b'h' => within(HAN, c),
        _ => within(CONTROL, c),
    }
}

#[derive(Debug, Default)]
struct Set {
    neg: bool,
    ranges: Vec<(char, char)>,
    classes: Vec<(u8, bool)>,
}

impl Set {
    fn has(&self, c: char, icase: bool) -> bool {
        let test =
            |c: char| self.ranges.iter().any(|&(a, b)| (a..=b).contains(&c)) || self.classes.iter().any(|&(k, n)| in_class(k, c) != n);
        let swapped = if c.is_ascii_uppercase() {
            c.to_ascii_lowercase()
        } else {
            c.to_ascii_uppercase()
        };
        (test(c) || (icase && test(swapped))) != self.neg
    }
}

type Alts = Vec<Vec<Item>>;

#[derive(Debug)]
enum Node {
    Literal(char),
    Set(Set),
    Any,
    Start,
    End,
    Boundary,
    Group(Alts, Option<usize>),
    Ahead(Alts, bool),
    /// One codepoint before this place; `true` = must not match.
    Behind(Box<Node>, bool),
}

#[derive(Debug)]
struct Item {
    node: Node,
    min: usize,
    max: usize,
}

enum Escape {
    Class(u8, bool),
    Boundary,
    Literal(char),
}

struct Parser {
    s: Vec<char>,
    p: usize,
    caps: usize,
    depth: usize,
}

impl Parser {
    fn fail<T>(&self, msg: &str) -> Result<T, String> {
        Err(format!("invalid TTS pattern: {msg} at position {}", self.p))
    }

    fn peek(&self) -> Option<char> {
        self.s.get(self.p).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        let hit = self.peek() == Some(c);
        self.p += hit as usize;
        hit
    }

    fn alts(&mut self) -> Result<Alts, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.fail("too many nested groups");
        }
        let mut alts = vec![self.seq()?];
        while self.eat('|') {
            alts.push(self.seq()?);
        }
        self.depth -= 1;
        Ok(alts)
    }

    fn seq(&mut self) -> Result<Vec<Item>, String> {
        let mut seq = Vec::new();
        while self.peek().is_some_and(|c| c != '|' && c != ')') {
            let node = self.atom()?;
            let (min, max) = self.quantifier(&node)?;
            seq.push(Item { node, min, max });
        }
        Ok(seq)
    }

    fn int(&mut self) -> Result<usize, String> {
        let mut v = None;
        while let Some(d) = self.peek().and_then(|c| c.to_digit(10)) {
            let n = v.unwrap_or(0) * 10 + d as usize;
            if n > MAX_REPEAT {
                return self.fail("repetition count is too large");
            }
            v = Some(n);
            self.p += 1;
        }
        v.map_or_else(|| self.fail("expected number in quantifier"), Ok)
    }

    fn quantifier(&mut self, node: &Node) -> Result<(usize, usize), String> {
        let Some(c) = self.peek().filter(|c| "?*+{".contains(*c)) else {
            return Ok((1, 1));
        };
        if matches!(node, Node::Start | Node::End | Node::Boundary | Node::Ahead(..) | Node::Behind(..)) {
            return self.fail("zero-width assertion cannot be repeated");
        }
        self.p += 1;
        let q = match c {
            '?' => (0, 1),
            '*' => (0, usize::MAX),
            '+' => (1, usize::MAX),
            _ => {
                let min = self.int()?;
                let max = match self.eat(',') {
                    false => min,
                    true if self.peek() == Some('}') => usize::MAX,
                    true => self.int()?,
                };
                if !self.eat('}') {
                    return self.fail("expected '}' to close quantifier");
                }
                if max < min {
                    return self.fail("quantifier max is smaller than min");
                }
                (min, max)
            }
        };
        if self.peek().is_some_and(|c| "?*+{".contains(c)) {
            return self.fail("multiple quantifiers");
        }
        Ok(q)
    }

    fn group(&mut self) -> Result<Node, String> {
        enum Kind {
            Plain(Option<usize>),
            Ahead(bool),
        }
        let kind = if self.eat('?') {
            match self.peek() {
                Some(':') => {
                    self.p += 1;
                    Kind::Plain(None)
                }
                Some(c @ ('=' | '!')) => {
                    self.p += 1;
                    Kind::Ahead(c == '!')
                }
                Some('<') if matches!(self.s.get(self.p + 1), Some('=' | '!')) => {
                    let neg = self.s[self.p + 1] == '!';
                    self.p += 2;
                    if matches!(self.peek(), None | Some(')')) {
                        return self.fail("lookbehind must contain exactly one codepoint matcher");
                    }
                    let atom = self.atom()?;
                    if !matches!(atom, Node::Literal(_) | Node::Set(_) | Node::Any) || !self.eat(')') {
                        return self.fail("lookbehind must contain exactly one codepoint matcher");
                    }
                    return Ok(Node::Behind(Box::new(atom), neg));
                }
                _ => return self.fail("unknown group type"),
            }
        } else {
            self.caps += 1;
            Kind::Plain(Some(self.caps - 1))
        };
        let alts = self.alts()?;
        if !self.eat(')') {
            return self.fail("expected ')' to close group");
        }
        Ok(match kind {
            Kind::Plain(cap) => Node::Group(alts, cap),
            Kind::Ahead(neg) => Node::Ahead(alts, neg),
        })
    }

    fn escape(&mut self, in_set: bool) -> Result<Escape, String> {
        let Some(c) = self.peek() else {
            return self.fail("dangling '%'");
        };
        self.p += 1;
        if "dspawulhc".contains(c.to_ascii_lowercase()) {
            return Ok(Escape::Class(c.to_ascii_lowercase() as u8, c.is_ascii_uppercase()));
        }
        if c == 'b' && !in_set {
            return Ok(Escape::Boundary);
        }
        if c.is_ascii_alphanumeric() {
            self.p -= 1;
            return self.fail(&format!("unknown escape '%{c}'"));
        }
        Ok(Escape::Literal(c))
    }

    fn set(&mut self) -> Result<Node, String> {
        let mut set = Set {
            neg: self.eat('^'),
            ..Set::default()
        };
        loop {
            let Some(c) = self.peek() else {
                return self.fail("unterminated set");
            };
            self.p += 1;
            let lo = match c {
                ']' => break,
                '%' => match self.escape(true)? {
                    Escape::Class(k, n) => {
                        set.classes.push((k, n));
                        continue;
                    }
                    Escape::Literal(c) => c,
                    Escape::Boundary => return self.fail("unknown escape"),
                },
                c => c,
            };
            let mut hi = lo;
            if self.peek() == Some('-') && self.s.get(self.p + 1).is_some_and(|c| *c != ']') {
                self.p += 1;
                hi = self.s[self.p];
                self.p += 1;
                if hi == '%' {
                    let Escape::Literal(c) = self.escape(true)? else {
                        return self.fail("character class cannot be used in a range");
                    };
                    hi = c;
                }
                if hi < lo {
                    return self.fail("invalid range in set");
                }
            }
            set.ranges.push((lo, hi));
        }
        if set.ranges.is_empty() && set.classes.is_empty() {
            return self.fail("empty set");
        }
        Ok(Node::Set(set))
    }

    fn atom(&mut self) -> Result<Node, String> {
        let c = self.s[self.p];
        self.p += 1;
        Ok(match c {
            '(' => self.group()?,
            '[' => self.set()?,
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '%' => match self.escape(false)? {
                Escape::Class(k, n) => Node::Set(Set {
                    classes: vec![(k, n)],
                    ..Set::default()
                }),
                Escape::Boundary => Node::Boundary,
                Escape::Literal(c) => Node::Literal(c),
            },
            '?' | '*' | '+' | '{' => {
                self.p -= 1;
                return self.fail("nothing to repeat");
            }
            ']' | '}' => {
                self.p -= 1;
                return self.fail(&format!("unescaped '{c}', use '%{c}'"));
            }
            c => Node::Literal(c),
        })
    }
}

type Caps = Vec<Option<(usize, usize)>>;

struct Matcher<'a> {
    t: &'a [char],
    icase: bool,
    caps: Caps,
    /// Steps left: nested repeats in a hostile pattern take exponential time.
    steps: usize,
}

impl Matcher<'_> {
    fn alts(&mut self, alts: &Alts, i: usize) -> Option<usize> {
        for seq in alts {
            let saved = (!self.caps.is_empty()).then(|| self.caps.clone());
            if let Some(end) = self.seq(seq, i) {
                return Some(end);
            }
            if let Some(s) = saved {
                self.caps = s;
            }
        }
        None
    }

    fn seq(&mut self, seq: &[Item], mut pos: usize) -> Option<usize> {
        for it in seq {
            let mut count = 0;
            while count < it.max {
                match self.once(&it.node, pos) {
                    None => break,
                    // An empty repetition would go on forever; it counts as all that are needed.
                    Some(e) if e == pos => {
                        count = it.min.max(count + 1);
                        break;
                    }
                    Some(e) => pos = e,
                }
                count += 1;
            }
            if count < it.min {
                return None;
            }
        }
        Some(pos)
    }

    fn once(&mut self, node: &Node, i: usize) -> Option<usize> {
        self.steps = self.steps.checked_sub(1)?;
        let word = |i: Option<usize>| i.and_then(|i| self.t.get(i)).is_some_and(|c| is_word(*c));
        let here = self.t.get(i).copied();
        let at = |ok: bool| ok.then_some(i);
        match node {
            Node::Literal(c) => here.filter(|h| h == c || (self.icase && h.eq_ignore_ascii_case(c))).map(|_| i + 1),
            Node::Set(s) => here.filter(|h| s.has(*h, self.icase)).map(|_| i + 1),
            Node::Any => here.map(|_| i + 1),
            Node::Start => at(i == 0),
            Node::End => at(i == self.t.len()),
            Node::Boundary => at(word(i.checked_sub(1)) != word(Some(i))),
            Node::Group(alts, cap) => {
                let end = self.alts(alts, i)?;
                if let Some(c) = cap {
                    self.caps[*c] = Some((i, end));
                }
                Some(end)
            }
            Node::Ahead(alts, neg) => {
                let saved = self.caps.clone();
                let ok = self.alts(alts, i).is_some();
                self.caps = saved;
                (ok != *neg).then_some(i)
            }
            Node::Behind(n, neg) => {
                let ok = i > 0 && self.once(n, i - 1).is_some();
                (ok != *neg).then_some(i)
            }
        }
    }
}

/// A compiled pattern of the template language.
#[derive(Debug)]
struct Pattern {
    root: Alts,
    caps: usize,
    icase: bool,
}

/// A piece of the text: the rule that matched (None = between matches), its range, and its groups.
struct Segment {
    rule: Option<usize>,
    range: (usize, usize),
    groups: Caps,
}

impl Pattern {
    fn new(src: &str) -> Result<Self, String> {
        if src.len() > MAX_PATTERN {
            return Err(format!("invalid TTS pattern: longer than {MAX_PATTERN} bytes"));
        }
        let icase = src.starts_with("(?i)");
        let mut p = Parser {
            s: src.chars().collect(),
            p: if icase { 4 } else { 0 },
            caps: 0,
            depth: 0,
        };
        let root = p.alts()?;
        if p.peek().is_some() {
            return p.fail("unbalanced ')'");
        }
        Ok(Self { root, caps: p.caps, icase })
    }

    fn match_at(&self, t: &[char], i: usize, steps: &mut usize) -> Option<(usize, Caps)> {
        let mut m = Matcher {
            t,
            icase: self.icase,
            caps: vec![None; self.caps],
            steps: *steps,
        };
        let end = m.alts(&self.root, i);
        *steps = m.steps;
        Some((end?, m.caps))
    }
}

/// Cuts a text into matches and the text between them: at each place the first rule that matches something wins.
fn scan(t: &[char], rules: &[Arc<Pattern>]) -> Result<Vec<Segment>, String> {
    let mut out = Vec::new();
    let between = |a: usize, b: usize| Segment {
        rule: None,
        range: (a, b),
        groups: Vec::new(),
    };
    let mut steps = 20_000_000 + t.len().saturating_mul(1000);
    let (mut i, mut pending) = (0, 0);
    while i < t.len() {
        let hit = rules.iter().enumerate().find_map(|(r, p)| {
            let (end, groups) = p.match_at(t, i, &mut steps)?;
            (end > i).then_some((r, end, groups))
        });
        if steps == 0 {
            return Err("TTS pattern takes too long to match".into());
        }
        let Some((r, end, groups)) = hit else {
            i += 1;
            continue;
        };
        if pending < i {
            out.push(between(pending, i));
        }
        out.push(Segment {
            rule: Some(r),
            range: (i, end),
            groups,
        });
        i = end;
        pending = end;
    }
    if pending < t.len() {
        out.push(between(pending, t.len()));
    }
    Ok(out)
}

/// Compiled patterns by source: a template calls the same few for every word.
#[derive(Default)]
struct Patterns(Mutex<HashMap<String, Arc<Pattern>>>);

impl Patterns {
    fn get(&self, src: &str) -> Result<Arc<Pattern>, Error> {
        let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = m.get(src) {
            return Ok(Arc::clone(p));
        }
        let p = Arc::new(Pattern::new(src).map_err(bad)?);
        // A template can build patterns from the text it reads.
        if m.len() >= 1024 {
            m.clear();
        }
        m.insert(src.to_string(), Arc::clone(&p));
        Ok(p)
    }
}

fn bad(msg: impl Into<std::borrow::Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::InvalidOperation, msg)
}

fn text_of(t: &[char], (a, b): (usize, usize)) -> String {
    t[a..b].iter().collect()
}

/// `[(name, pattern)]` from a string, a dict or a list of pairs.
fn rules_of(rules: &Value) -> Result<Vec<(String, String)>, Error> {
    let wrong = || bad("tts_norm_scan: rules must be a string, a dict or a list of [name, pattern] pairs");
    let text = |v: Value| v.as_str().map(str::to_string).ok_or_else(wrong);
    if let Some(s) = rules.as_str() {
        return Ok(vec![("match".into(), s.into())]);
    }
    let is_map = rules.kind() == minijinja::value::ValueKind::Map;
    rules
        .try_iter()?
        .map(|r| {
            if is_map {
                let pattern = rules.get_item(&r)?;
                return Ok((r.to_string(), text(pattern)?));
            }
            if r.len() != Some(2) {
                return Err(wrong());
            }
            Ok((text(r.get_item_by_index(0)?)?, text(r.get_item_by_index(1)?)?))
        })
        .collect()
}

fn norm_scan(patterns: &Patterns, text: &str, rules: &Value) -> Result<Value, Error> {
    let rules = rules_of(rules)?;
    let compiled = rules.iter().map(|(_, p)| patterns.get(p)).collect::<Result<Vec<_>, _>>()?;
    let t: Vec<char> = text.chars().collect();
    let segments = scan(&t, &compiled).map_err(bad)?;
    Ok(segments
        .into_iter()
        .map(|s| {
            let groups: Vec<String> = s.groups.iter().map(|g| g.map_or(String::new(), |g| text_of(&t, g))).collect();
            minijinja::context! {
                rule => s.rule.map(|r| rules[r].0.as_str()),
                text => text_of(&t, s.range),
                groups => groups,
            }
        })
        .collect())
}

fn norm_sub(patterns: &Patterns, text: &str, pattern: &str, repl: &str) -> Result<String, Error> {
    enum Piece {
        Text(char),
        Group(usize),
    }
    let pattern = patterns.get(pattern)?;
    let mut pieces = Vec::new();
    let mut chars = repl.chars();
    while let Some(c) = chars.next() {
        pieces.push(match c {
            '%' => match chars.next() {
                Some('%') => Piece::Text('%'),
                Some(d @ '0'..='9') if d as usize - '0' as usize <= pattern.caps => Piece::Group(d as usize - '0' as usize),
                _ => return Err(bad("tts_norm_sub: invalid reference in the replacement")),
            },
            c => Piece::Text(c),
        });
    }
    let t: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for s in scan(&t, &[pattern]).map_err(bad)? {
        if s.rule.is_none() {
            out.extend(&t[s.range.0..s.range.1]);
            continue;
        }
        for p in &pieces {
            let range = match p {
                Piece::Text(c) => {
                    out.push(*c);
                    continue;
                }
                Piece::Group(0) => Some(s.range),
                Piece::Group(g) => s.groups[g - 1],
            };
            if let Some((a, b)) = range {
                out.extend(&t[a..b]);
            }
        }
    }
    Ok(out)
}

/// A list that a template can append to, like Python's; minijinja's own lists never change.
#[derive(Debug, Default)]
struct List(Mutex<Vec<Value>>);

impl List {
    fn items(&self) -> std::sync::MutexGuard<'_, Vec<Value>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Object for List {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.items().get(key.as_usize()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.items().len())
    }

    fn call_method(self: &Arc<Self>, _: &mut minijinja::State<'_, '_>, name: &str, args: &[Value]) -> Result<Value, Error> {
        match (name, args) {
            ("append", [v]) => {
                self.items().push(v.clone());
                Ok(Value::from(()))
            }
            _ => Err(ErrorKind::UnknownMethod.into()),
        }
    }
}

/// Makes the empty lists of `namespace(name=[])` growable where the template calls `.name.append(..)`.
fn growable_lists(source: &str) -> String {
    let mut out = source.to_string();
    let names: std::collections::BTreeSet<&str> = source
        .match_indices(".append(")
        .filter_map(|(i, _)| source[..i].rsplit(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).next())
        .filter(|n| !n.is_empty())
        .collect();
    for n in names {
        for before in ["(", " ", ","] {
            out = out.replace(&format!("{before}{n}=[]"), &format!("{before}{n}=growable_list()"));
        }
    }
    out
}

/// A dictionary of the model file: words, and for each a JSON document.
pub struct TtsDict {
    words: HashMap<String, String>,
}

impl TtsDict {
    pub fn new(keys: &[String], values: &[String]) -> Result<Self, String> {
        if keys.len() != values.len() {
            return Err(format!("a speech dictionary has {} words but {} values", keys.len(), values.len()));
        }
        Ok(Self {
            words: keys.iter().cloned().zip(values.iter().cloned()).collect(),
        })
    }
}

/// A model's `tts` template with its dictionaries.
pub struct TtsTemplate {
    env: minijinja::Environment<'static>,
}

impl TtsTemplate {
    pub fn new(source: &str, dicts: HashMap<String, TtsDict>) -> Result<Self, String> {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|e| e.to_string())?,
        );
        env.set_recursion_limit(200);
        let patterns = Arc::new(Patterns::default());
        let p = Arc::clone(&patterns);
        env.add_function("tts_norm_scan", move |text: &str, rules: Value| norm_scan(&p, text, &rules));
        env.add_function("tts_norm_sub", move |text: &str, pattern: &str, repl: &str| {
            norm_sub(&patterns, text, pattern, repl)
        });
        env.add_function("tts_dict", move |name: &str, key: &str| -> Result<Value, Error> {
            let dict = dicts
                .get(name)
                .ok_or_else(|| bad(format!("tts_dict: unknown dictionary '{name}'")))?;
            let Some(doc) = dict.words.get(key) else {
                return Ok(Value::from(()));
            };
            let v: serde_json::Value = serde_json::from_str(doc).map_err(|e| bad(format!("tts_dict: {e}")))?;
            Ok(Value::from(minijinja::value::Serde(v)))
        });
        // minijinja's own `sum` has no `attribute`.
        env.add_filter(
            "sum",
            |v: Value, attribute: Option<Value>, kwargs: minijinja::value::Kwargs| -> Result<Value, Error> {
                let attribute = match kwargs.get::<Option<Value>>("attribute")? {
                    Some(a) => Some(a),
                    None => attribute,
                };
                kwargs.assert_all_used()?;
                let mut total = 0.0f64;
                for x in v.try_iter()? {
                    let x = attribute.as_ref().map_or(Ok(x.clone()), |a| x.get_item(a))?;
                    total += f64::try_from(x)?;
                }
                let whole = total.fract() == 0.0 && total.abs() < 1e15;
                Ok(if whole { Value::from(total as i64) } else { Value::from(total) })
            },
        );
        env.add_function("growable_list", || Value::from_object(List::default()));
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> { Err(bad(msg)) });
        on_deep_stack(|| env.add_template_owned("tts", growable_lists(source)).map_err(|e| e.to_string()))?;
        Ok(Self { env })
    }

    /// The model's input for `text`: phonemes, for the languages the template knows. `voice` picks the accent.
    pub fn render(&mut self, text: &str, voice: &str, language: Option<&str>) -> Result<String, String> {
        // The template comes from an untrusted file: it gets work in proportion to the text.
        let fuel = 20_000_000 + 200_000 * text.chars().count() as u64;
        self.env.set_fuel(Some(fuel));
        let tpl = self.env.get_template("tts").map_err(|e| e.to_string())?;
        let ctx = minijinja::context! {
            messages => [minijinja::context! { role => "user", content => text }],
            voice => voice,
            language => language,
            unk => "",
        };
        on_deep_stack(|| tpl.render(ctx).map_err(|e| format!("{e:#}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(p: &str, t: &str) -> Vec<String> {
        let t: Vec<char> = t.chars().collect();
        let p = Arc::new(Pattern::new(p).unwrap());
        let segs = scan(&t, &[p]).unwrap();
        segs.iter().filter(|s| s.rule.is_some()).map(|s| text_of(&t, s.range)).collect()
    }

    #[test]
    fn patterns_match_like_the_specification() {
        assert_eq!(matches("%d+", "a12 b3"), ["12", "3"]);
        assert_eq!(matches("%d{2}", "12345"), ["12", "34"]);
        // Alternatives and repeats are never tried again.
        assert!(matches("(?:a|ab)c", "abc").is_empty());
        assert_eq!(matches("(?:ab|a)c", "abc"), ["abc"]);
        assert!(matches("%d+0", "100").is_empty());
        assert_eq!(matches("(?i)hello", "Hello HELLO"), ["Hello", "HELLO"]);
        assert_eq!(matches("%bcat%b", "cat concat cat."), ["cat", "cat"]);
        assert_eq!(matches("(?<!%w)%l+(?!%d)", "abc x1 de"), ["abc", "de"]);
        assert_eq!(matches("(?<=%$)%d", "$1 2"), ["1"]);
        assert_eq!(matches("[^%s%p]+", "één, twee"), ["één", "twee"]);
        assert_eq!(matches("[a-c%-]+", "ab-cd"), ["ab-c"]);
        assert_eq!(matches("%h+", "ab漢字c"), ["漢字"]);
        for bad in [
            "(", "a)", "+", "a+?", "%b+", "%q", "]", "[]", "[b-a]", "(?<=ab)", "a{2,1}", "a{1001}", "(?i", "x(?i)", "%", "[a",
        ] {
            assert!(Pattern::new(bad).is_err(), "{bad}");
        }
        assert!(Pattern::new(&"(".repeat(4000)).is_err());
    }

    #[test]
    fn replacements_use_groups() {
        let p = Patterns::default();
        assert_eq!(
            norm_sub(&p, "$5 and $12", "%$(%d+)(x)?", "%1 dollars%2").unwrap(),
            "5 dollars and 12 dollars"
        );
        assert_eq!(norm_sub(&p, "5%", "%%", " %0%%").unwrap(), "5 %%");
        assert!(norm_sub(&p, "a", "a", "%1").is_err());
        assert!(norm_sub(&p, "a", "a", "%").is_err());
    }

    #[test]
    fn templates_reach_the_dictionaries() {
        let dict = TtsDict::new(&["read".into()], &[r#"{"DEFAULT":"ɹˈid","VBD":"ɹˈɛd"}"#.into()]).unwrap();
        let src = "{%- for s in tts_norm_scan(messages[-1].content, {'word': '%a+'}) -%}\
                   {%- if s.rule == 'word' -%}{%- set e = tts_dict('gold', s.text) -%}\
                   {{ e.VBD if e is mapping else '?' }}{%- else -%}{{ s.text }}{%- endif -%}{%- endfor -%}";
        let mut t = TtsTemplate::new(src, HashMap::from([("gold".to_string(), dict)])).unwrap();
        assert_eq!(t.render("read, x", "af_heart", None).unwrap(), "ɹˈɛd, ?");
        assert!(TtsDict::new(&["a".into()], &[]).is_err());
        let mut endless = TtsTemplate::new(
            "{% for i in range(9999) %}{% for i in range(9999) %}{% endfor %}{% endfor %}",
            HashMap::new(),
        )
        .unwrap();
        assert!(endless.render("a", "", None).is_err());
    }

    #[test]
    fn lists_grow() {
        let src = "{%- set n = namespace(a=1, l=[]) -%}{%- for c in 'bab' -%}{%- set _ = n.l.append(c) -%}{%- endfor -%}\
                   {{ n.l | sort | join }} {{ (n.l + ['x'])[-2:] | join }} {{ 'a' in n.l }} {{ n.l | length }}";
        let mut t = TtsTemplate::new(src, HashMap::new()).unwrap();
        assert_eq!(t.render("", "", None).unwrap(), "abb bx True 3");
        let src = "{{ [{'a': 1}, {'a': 2}] | sum(attribute='a') }} {{ [1, 0.5] | sum }}";
        let mut t = TtsTemplate::new(src, HashMap::new()).unwrap();
        assert_eq!(t.render("", "", None).unwrap(), "3 1.5");
    }

    #[test]
    fn slow_patterns_stop() {
        let p = Pattern::new("(?:(?:(?:(?=(?:.*)).*)*)*)*").unwrap();
        let t = vec!['a'; 200_000];
        // Ends either way, without hanging.
        let _ = scan(&t, &[Arc::new(p)]);
    }
}
