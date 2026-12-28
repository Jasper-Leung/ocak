//! Decision models ("System One"): typed questions about a state, answered from the logits of a few label tokens after the
//! prompt, without writing text. Requests, prompts and answers follow llama.cpp's `/v1/systemone` (tools/server/
//! server-decision.cpp, MIT), text only.
use crate::exec::EngineError;
use ocak_gguf::GgufFile;
use ocak_tok::template::{python_json, sorted_json, JinjaTemplate};
use ocak_tok::Tokenizer;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// lev reads a yes/no question from a scale of this many ratings.
const LEV_RATINGS: usize = 9;
const MAX_LABELS: usize = 255;
const MAX_QUESTIONS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    OpenJev,
    Lev,
    Nimble,
    Pplx,
    Lfm2D1,
    Lfm3D1,
    Nemotron,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Choice,
    Score,
    /// Yes or no.
    Noul,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Choice => "choice",
            Kind::Score => "score",
            Kind::Noul => "noul",
        }
    }
}

struct Question {
    id: String,
    kind: Kind,
    instructions: Value,
    /// Key and description.
    options: Vec<(String, Value)>,
}

#[derive(Clone, Copy, PartialEq)]
enum ScoreReadout {
    Mean,
    Median,
    Argmax,
}

pub(crate) struct Request {
    state: Value,
    questions: Vec<Question>,
    score_readout: ScoreReadout,
}

/// One prompt, and for every answer the tokens it can be given with.
pub(crate) struct Prompt {
    pub tokens: Vec<u32>,
    labels: Vec<Vec<u32>>,
}

pub(crate) struct Decision {
    family: Family,
    template: JinjaTemplate,
    /// Labels in order, for the families that name their options the same way every time.
    labels: Vec<(String, u32)>,
    temperatures: HashMap<String, f64>,
    score_bias: HashMap<usize, Vec<f64>>,
    /// Texts of the vocabulary's control tokens, the longest first.
    controls: Vec<String>,
    mask: Option<u32>,
    state_end: Option<u32>,
}

fn bad(m: impl Into<String>) -> EngineError {
    EngineError::Input(m.into())
}

fn broken(m: impl Into<String>) -> EngineError {
    EngineError::Gguf(m.into())
}

fn single(tok: &Tokenizer, text: &str) -> Option<u32> {
    match tok.encode(text, false, false)[..] {
        [t] => Some(t),
        _ => None,
    }
}

fn check_no_media(body: &Value, state: &Value) -> Result<(), EngineError> {
    let given = |key: &str| body.get(key).filter(|v| !v.is_null());
    for key in ["files", "images", "audio", "videos", "assets"] {
        let empty = |v: &Value| v.as_array().is_some_and(Vec::is_empty) || v.as_object().is_some_and(Map::is_empty);
        if given(key).is_some_and(|v| !empty(v)) {
            return Err(EngineError::Unsupported(format!(
                "`{key}`: decisions are made about text only here"
            )));
        }
    }
    let messages = state.get("messages").unwrap_or(state).as_array();
    for part in messages
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("content")?.as_array())
        .flatten()
    {
        if matches!(
            part.get("type").and_then(Value::as_str),
            Some("image_url" | "input_audio" | "video_url")
        ) {
            return Err(EngineError::Unsupported("decisions are made about text only here".into()));
        }
    }
    Ok(())
}

fn check_readout_fields(body: &Value) -> Result<(), EngineError> {
    let given = |key: &str| body.get(key).filter(|v| !v.is_null());
    if given("abstain_below").is_some() {
        return Err(bad("`abstain_below` is not supported"));
    }
    // Accepted for clients of the reference: every question is read alone here.
    if given("set_size").is_some_and(|v| v.as_u64().is_none_or(|n| n == 0)) {
        return Err(bad("`set_size` is a whole number from 1"));
    }
    if let Some(v) = given("score_readout") {
        if !matches!(v.as_str(), Some("mean" | "median" | "argmax")) {
            return Err(bad("`score_readout` is mean, median or argmax"));
        }
    }
    Ok(())
}

/// Family-independent validation of a `/v1/systemone` request, so malformed requests fail before loading a model.
pub fn validate_request(body: &Value) -> Result<(), EngineError> {
    if !body.is_object() {
        return Err(bad("request body must be a JSON object"));
    }
    let state = body.get("state").ok_or_else(|| bad("`state` is missing"))?;
    check_no_media(body, state)?;
    check_readout_fields(body)?;
    let list = body.get("questions").and_then(Value::as_object).filter(|q| !q.is_empty());
    let list = list.ok_or_else(|| bad("`questions` is an object with at least one question"))?;
    if list.len() > MAX_QUESTIONS {
        return Err(bad(format!("at most {MAX_QUESTIONS} questions at once")));
    }
    for (id, q) in list {
        let q = q.as_object().ok_or_else(|| bad(format!("questions.{id}: has to be an object")))?;
        if !q.contains_key("instructions") {
            return Err(bad(format!("questions.{id}: `instructions` is missing")));
        }
        let criteria = q.get("criteria").unwrap_or(&Value::Null);
        match q.get("type").and_then(Value::as_str) {
            Some("choice") => {
                if !criteria.as_object().is_some_and(|c| (1..=MAX_LABELS).contains(&c.len())) {
                    return Err(bad(format!(
                        "questions.{id}: `criteria` is an object with 1 to {MAX_LABELS} option(s)"
                    )));
                }
            }
            Some("score") => {
                if !criteria.as_array().is_some_and(|c| (2..=MAX_LABELS).contains(&c.len())) {
                    return Err(bad(format!("questions.{id}: `criteria` is an array of 2 to {MAX_LABELS} levels")));
                }
            }
            Some("noul") => {
                if !criteria.is_null() && !criteria.is_object() {
                    return Err(bad(format!("questions.{id}: `criteria` is an object")));
                }
            }
            _ => return Err(bad(format!("questions.{id}: `type` is choice, score or noul"))),
        }
    }
    Ok(())
}

impl Decision {
    /// `None` when the model is no decision model.
    pub fn from_gguf(g: &GgufFile, tok: &Tokenizer) -> Result<Option<Self>, EngineError> {
        let Some(name) = g.arch_str("decision.type") else {
            return Ok(None);
        };
        let family = match name {
            "openjev" => Family::OpenJev,
            "lev" => Family::Lev,
            "nimble" => Family::Nimble,
            "pplx-decider" => Family::Pplx,
            "lfm2-d1" => Family::Lfm2D1,
            "lfm3-d1" | "lfm3-d1-omni" => Family::Lfm3D1,
            "nvidia-nemotron-decision" => Family::Nemotron,
            _ => return Err(EngineError::Unsupported(format!("decision models of the type `{name}`"))),
        };
        let windowed = g.arch_u64("attention.sliding_window").is_some_and(|w| w > 0);
        if windowed && g.arch_bool("attention.causal") == Some(false) && family != Family::Lfm3D1 {
            return Err(EngineError::Unsupported("sliding windows that look both ways".into()));
        }
        let source = g
            .get_str("tokenizer.chat_template.systemone")
            .ok_or_else(|| broken("a decision model without a `systemone` template"))?;
        let template = JinjaTemplate::new(source, "", "").map_err(broken)?;

        let letters = |from: char, to: char| (from..=to).map(String::from);
        let pairs = || ('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
        let names: Vec<String> = match family {
            Family::OpenJev => letters('A', 'Z').chain(letters('a', 'z')).collect(),
            Family::Lev | Family::Nimble | Family::Pplx => letters('A', 'Z').chain(pairs()).collect(),
            Family::Nemotron => g
                .strings(&format!("{}.decision.labels", g.architecture().unwrap_or("")))
                .cloned()
                .unwrap_or_default(),
            Family::Lfm2D1 | Family::Lfm3D1 => Vec::new(),
        };
        // A pair of letters that is no token of its own is left out; any other label has to be one.
        let may_miss = matches!(family, Family::Lev | Family::Nimble | Family::Pplx);
        let mut labels: Vec<(String, u32)> = Vec::new();
        for name in names {
            match single(tok, &name) {
                Some(t) if labels.iter().all(|l| l.1 != t) => labels.push((name, t)),
                _ if may_miss => {}
                _ => return Err(broken(format!("the decision label {name:?} is no token of its own"))),
            }
        }
        labels.truncate(MAX_LABELS);
        let least = match family {
            Family::Lfm2D1 | Family::Lfm3D1 => 0,
            Family::Nemotron => 2,
            _ => LEV_RATINGS,
        };
        if labels.len() < least {
            return Err(broken("a decision model without labels"));
        }

        let prefix = format!("{}.decision.", g.architecture().unwrap_or(""));
        let (mut temperatures, mut score_bias) = (HashMap::new(), HashMap::<usize, Vec<f64>>::new());
        for (key, value) in &g.kv {
            let (Some(key), Some(v)) = (key.strip_prefix(&prefix), value.as_f64()) else {
                continue;
            };
            if let Some(name) = key.strip_prefix("temperature.") {
                if !(v > 0.0 && v.is_finite()) {
                    return Err(broken(format!("the decision temperature `{name}` is {v}")));
                }
                temperatures.insert(name.to_string(), v);
            } else if let Some(name) = key.strip_prefix("score_bias.") {
                let at = name
                    .split_once('.')
                    .and_then(|(n, l)| Some((n.parse::<usize>().ok()?, l.parse::<usize>().ok()?)));
                match at {
                    Some((n, level)) if (2..=MAX_LABELS).contains(&n) && level < n && v.is_finite() => {
                        score_bias.entry(n).or_insert_with(|| vec![0.0; n])[level] = v;
                    }
                    _ => return Err(broken(format!("the decision score bias `{name}`"))),
                }
            }
        }

        let token = |key: &str| g.get_u64(key).filter(|&t| (t as usize) < tok.n_vocab()).map(|t| t as u32);
        let mask = token("tokenizer.ggml.mask_token_id");
        if family == Family::Nemotron && mask.is_none() {
            return Err(broken("a Nemotron decision model without a mask token"));
        }
        Ok(Some(Self {
            family,
            template,
            labels,
            temperatures,
            score_bias,
            controls: tok.control_texts(),
            mask,
            state_end: token(&format!("{prefix}state_end_token_id")),
        }))
    }

    pub fn parse(&self, body: &Value) -> Result<Request, EngineError> {
        let nemotron = self.family == Family::Nemotron;
        let lfm3 = self.family == Family::Lfm3D1;
        let state = body.get("state").ok_or_else(|| bad("`state` is missing"))?;
        if state.is_null() && !nemotron && !matches!(self.family, Family::Lfm2D1 | Family::Lfm3D1) {
            return Err(bad("`state` is null"));
        }
        check_no_media(body, state)?;
        let given = |key: &str| body.get(key).filter(|v| !v.is_null());
        for key in ["score_readout", "abstain_below", "set_size"] {
            if given(key).is_some() && !lfm3 {
                return Err(bad(format!("`{key}` is only for lfm3-d1 models")));
            }
        }
        check_readout_fields(body)?;
        let score_readout = match given("score_readout").map(|v| v.as_str()) {
            None if lfm3 => ScoreReadout::Median,
            None | Some(Some("mean")) => ScoreReadout::Mean,
            Some(Some("median")) => ScoreReadout::Median,
            Some(Some("argmax")) => ScoreReadout::Argmax,
            _ => return Err(bad("`score_readout` is mean, median or argmax")),
        };
        let list = body.get("questions").and_then(Value::as_object).filter(|q| !q.is_empty());
        let list = list.ok_or_else(|| bad("`questions` is an object with at least one question"))?;
        if list.len() > MAX_QUESTIONS {
            return Err(bad(format!("at most {MAX_QUESTIONS} questions at once")));
        }
        let questions = list
            .iter()
            .map(|(id, q)| self.question(id, q).map_err(|m| bad(format!("questions.{id}: {m}"))))
            .collect::<Result<_, _>>()?;
        Ok(Request {
            state: state.clone(),
            questions,
            score_readout,
        })
    }

    fn question(&self, id: &str, q: &Value) -> Result<Question, String> {
        let nemotron = self.family == Family::Nemotron;
        let q = q.as_object().ok_or("has to be an object")?;
        if let Some(key) = q.keys().find(|k| !matches!(k.as_str(), "type" | "instructions" | "criteria")) {
            // `"multiple": false` is what a question is anyway.
            let known = matches!(key.as_str(), "multiple" | "range" | "step" | "unit" | "max");
            if nemotron || (known && q[key] != Value::Bool(false)) {
                return Err(format!("`{key}` is not supported"));
            }
        }
        let instructions = q.get("instructions").filter(|v| nemotron || !v.is_null());
        let instructions = instructions.ok_or("`instructions` is missing")?.clone();
        let criteria = q.get("criteria").unwrap_or(&Value::Null);
        let (kind, options) = match q.get("type").and_then(Value::as_str) {
            Some("choice") => {
                let least = if nemotron { 2 } else { 1 };
                let c = criteria.as_object().filter(|c| c.len() >= least);
                let c = c.ok_or(format!("`criteria` is an object with at least {least} option(s)"))?;
                (Kind::Choice, c.iter().map(|(k, d)| (k.clone(), d.clone())).collect::<Vec<_>>())
            }
            Some("score") => {
                let most = if nemotron { self.labels.len() } else { 10 };
                let c = criteria.as_array().filter(|c| (2..=most).contains(&c.len()));
                let c = c.ok_or(format!("`criteria` is an array of 2 to {most} levels"))?;
                (Kind::Score, c.iter().enumerate().map(|(i, d)| (i.to_string(), d.clone())).collect())
            }
            Some("noul") => {
                if !criteria.is_null() && !criteria.is_object() {
                    return Err("`criteria` is an object".into());
                }
                let option = |key: &str, default: &str| {
                    let d = criteria.get(key).cloned();
                    let default = if nemotron { json!(default) } else { Value::Null };
                    (key.to_string(), d.unwrap_or(default))
                };
                let mut o = vec![
                    option("false", "No, the condition does not hold."),
                    option("true", "Yes, the condition holds."),
                ];
                if matches!(self.family, Family::OpenJev | Family::Lfm2D1 | Family::Lfm3D1) {
                    o.reverse();
                }
                (Kind::Noul, o)
            }
            _ => return Err("`type` is choice, score or noul".into()),
        };
        let most = if self.labels.is_empty() { MAX_LABELS } else { self.labels.len() };
        if options.len() > most {
            return Err(format!("{} options, and this model takes at most {most}", options.len()));
        }
        Ok(Question {
            id: id.to_string(),
            kind,
            instructions,
            options,
        })
    }

    /// The prompts of question `i`: one, or two with the options in both orders.
    pub fn prompts(&self, tok: &Tokenizer, r: &Request, i: usize) -> Result<Vec<Prompt>, EngineError> {
        let q = &r.questions[i];
        if self.family == Family::Nemotron {
            return Ok(vec![self.nemotron_prompt(tok, &r.state, q)?]);
        }
        let twice = self.family == Family::Lev && q.kind == Kind::Choice && q.options.len() > 1;
        (0..1 + twice as usize)
            .map(|variant| {
                let (texts, labels): (Vec<String>, Vec<Vec<u32>>) = match self.family {
                    Family::Lfm2D1 | Family::Lfm3D1 => self.d1_labels(tok, q)?.into_iter().unzip(),
                    _ => {
                        let n = if self.family == Family::Lev && q.kind == Kind::Noul {
                            LEV_RATINGS
                        } else {
                            q.options.len()
                        };
                        self.labels[..n].iter().map(|(s, t)| (s.clone(), vec![*t])).unzip()
                    }
                };
                let mut input = json!({
                    "id": q.id,
                    "type": q.kind.name(),
                    "instructions": self.text(&q.instructions),
                    "state": self.input(&r.state),
                    "options": self.options(q, &texts, variant == 1),
                    "images": [],
                });
                if self.family == Family::Nimble {
                    // Its prompt lists all the questions.
                    let texts: Vec<String> = self.labels.iter().map(|l| l.0.clone()).collect();
                    let all = r.questions.iter().map(|q| {
                        json!({
                            "id": self.input(&json!(q.id)),
                            "type": q.kind.name(),
                            "instructions": self.text(&q.instructions),
                            "options": self.options(q, &texts, false),
                        })
                    });
                    input["questions"] = all.collect();
                }
                let text = self.template.render_values(&input).map_err(broken)?;
                Ok(Prompt {
                    tokens: tok.encode(&text, false, true),
                    labels,
                })
            })
            .collect()
    }

    fn options(&self, q: &Question, labels: &[String], reversed: bool) -> Value {
        let n = q.options.len();
        (0..n)
            .map(|i| {
                let (key, description) = &q.options[if reversed { n - 1 - i } else { i }];
                // A choice without a description is written with its key.
                let keep = q.kind == Kind::Choice && !truthy(description);
                let description = if keep || description.is_null() {
                    self.input(description)
                } else {
                    self.text(description)
                };
                let mut o = json!({ "key": self.input(&json!(key)), "description": description });
                if self.family != Family::OpenJev {
                    o["label"] = json!(labels[i]);
                }
                o
            })
            .collect()
    }

    /// An instruction or a description: lfm3-d1 reads those that are not text the way Python prints them.
    fn text(&self, v: &Value) -> Value {
        if self.family == Family::Lfm3D1 && !v.is_string() {
            return self.input(&json!(python_repr(v)));
        }
        self.input(v)
    }

    /// `v` as the model is given it: control tokens spelled in it stay text, and lev knows sorted keys only.
    fn input(&self, v: &Value) -> Value {
        let v = self.defused(v);
        if self.family == Family::Lev {
            sorted_json(&v)
        } else {
            v
        }
    }

    fn defused(&self, v: &Value) -> Value {
        match v {
            Value::String(s) => json!(defuse(&self.controls, s)),
            Value::Array(a) => a.iter().map(|x| self.defused(x)).collect(),
            Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (defuse(&self.controls, k), self.defused(x))).collect()),
            other => other.clone(),
        }
    }

    /// Name and tokens of each option's label, chosen the way d1's `prompt.py` does.
    fn d1_labels(&self, tok: &Tokenizer, q: &Question) -> Result<Vec<(String, Vec<u32>)>, EngineError> {
        let tokens_of = |forms: &[&str]| {
            let mut out: Vec<u32> = Vec::new();
            for t in forms.iter().filter_map(|f| single(tok, f)) {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
            out
        };
        if q.kind != Kind::Choice {
            let label = |(key, _): &(String, Value)| {
                let tokens = match (q.kind, key.as_str()) {
                    (Kind::Score, k) => tokens_of(&[k]),
                    (_, "true") => tokens_of(&["yes", "Yes", "YES"]),
                    _ => tokens_of(&["no", "No", "NO"]),
                };
                if tokens.is_empty() {
                    return Err(broken(format!("the decision label {key:?} is no token of its own")));
                }
                Ok((key.clone(), tokens))
            };
            return q.options.iter().map(label).collect();
        }
        let n = q.options.len();
        let letter = |i: usize| (b'A' + i as u8) as char;
        let letters = q.options.iter().all(|(k, _)| k.len() == 1 && k.as_bytes()[0].is_ascii_alphabetic());
        let code = |i: usize| match (n <= 26 || self.family == Family::Lfm3D1, i) {
            _ if letters => q.options[i].0.clone(),
            (true, 0..26) => letter(i).to_string(),
            (true, _) => format!("{}{}", letter((i - 26) / 26), letter((i - 26) % 26)),
            (false, _) => format!("{i:02}"),
        };
        let spare = || {
            let pairs = (0..26).flat_map(|a| (0..26).map(move |b| (a, b)));
            (0..26)
                .map(|i| letter(i).to_string())
                .chain((0..100).map(|i| format!("{i:02}")))
                .chain((0..26).map(|i| letter(i).to_ascii_lowercase().to_string()))
                .chain((0..200).map(|i| format!("#{i}")))
                .chain(pairs.map(|(a, b)| format!("{}{}", letter(a), letter(b))))
        };
        let mut out: Vec<(String, Vec<u32>)> = Vec::with_capacity(n);
        for i in 0..n {
            let free = |c: &String| single(tok, c).filter(|t| out.iter().all(|(_, g)| g[0] != *t));
            let name = std::iter::once(code(i)).chain(spare()).find(|c| free(c).is_some());
            let name = name.ok_or_else(|| bad(format!("too many options ({n}) for the labels of this model")))?;
            let tokens = tokens_of(&[&name, &format!(" {name}")]);
            out.push((name, tokens));
        }
        Ok(out)
    }

    fn nemotron_prompt(&self, tok: &Tokenizer, state: &Value, q: &Question) -> Result<Prompt, EngineError> {
        let options = q.options.iter().zip(&self.labels);
        let options: Value = options
            .map(|((key, meaning), (code, _))| json!({ "code": code, "label": self.input(&json!(key)), "meaning": self.input(meaning) }))
            .collect();
        // One JSON object, cut in two after the state.
        let mut head = python_json(&json!({ "state": self.input(state) }));
        head.pop();
        let tail = python_json(&json!({ "question": self.input(&q.instructions), "options": options }));
        let tail = format!(", {}", &tail[1..]);
        let part = |name: &str, content: &str| {
            let text = self.template.render_values(&json!({
                "decision_part": name,
                "decision_content": content,
                "messages": [],
                "add_generation_prompt": true,
            }));
            Ok::<_, EngineError>(tok.encode(&text.map_err(broken)?, false, true))
        };
        let tokens = match self.state_end {
            None => part("full", &format!("{head}{tail}"))?,
            Some(end) => {
                let mut t = part("state", &head)?;
                t.push(end);
                t.extend(part("question", &tail)?);
                t
            }
        };
        if tokens.last().copied() != self.mask || tokens.iter().filter(|t| Some(**t) == self.mask).count() != 1 {
            return Err(broken("the decision prompt does not end with its only mask token"));
        }
        Ok(Prompt {
            tokens,
            labels: self.labels[..q.options.len()].iter().map(|l| vec![l.1]).collect(),
        })
    }

    fn temperature(&self, q: &Question) -> f64 {
        let n = q.options.len();
        let size = match (self.family, n) {
            (Family::Lev, ..=8) => "small",
            (Family::Lev, ..=26) => "mid",
            (Family::Lev, _) => "large",
            (_, ..=2) => "2",
            (_, ..=5) => "3_5",
            (_, ..=10) => "6_10",
            _ => "11",
        };
        let name = q.kind.name();
        let t = self
            .temperatures
            .get(&format!("{name}.{size}"))
            .or_else(|| self.temperatures.get(name));
        t.copied().unwrap_or(1.0)
    }

    /// The answer to question `i` from the label scores of its prompts.
    pub fn answer(&self, r: &Request, i: usize, scores: &[Vec<f32>]) -> Result<(String, Value), EngineError> {
        let q = &r.questions[i];
        let n = scores[0].len();
        let temperature = self.temperature(q);
        let bias = self.score_bias.get(&n).filter(|_| q.kind == Kind::Score);
        let mut p = vec![0.0f64; n];
        for (variant, scores) in scores.iter().enumerate() {
            if scores.iter().any(|s| s.is_nan() || *s == f32::INFINITY) {
                return Err(EngineError::Nan);
            }
            let logits: Vec<f64> = scores
                .iter()
                .enumerate()
                .map(|(i, &s)| s as f64 + bias.map_or(0.0, |b| b[i]))
                .collect();
            let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = logits.iter().map(|l| ((l - top) / temperature).exp()).collect();
            let sum: f64 = e.iter().sum();
            for (i, e) in e.iter().enumerate() {
                p[if variant == 0 { i } else { n - 1 - i }] += e / sum;
            }
        }
        p.iter_mut().for_each(|p| *p /= scores.len() as f64);
        let mean = |p: &[f64]| p.iter().enumerate().map(|(i, p)| i as f64 * p).sum::<f64>();
        // The first of equals, as the reference.
        let best = (0..n).rev().max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0);
        let by_key = || Value::Object(q.options.iter().zip(&p).map(|(o, p)| (o.0.clone(), json!(p))).collect());
        let answer = match q.kind {
            Kind::Noul => {
                let yes = if self.family == Family::Lev {
                    mean(&p) / (n - 1) as f64
                } else {
                    q.options.iter().zip(&p).find(|(o, _)| o.0 == "true").map_or(0.0, |(_, p)| *p)
                };
                json!({ "type": "noul", "noul": yes })
            }
            Kind::Choice => {
                let even = 1.0 / n as f64;
                let confidence = match self.family {
                    Family::Lfm3D1 => p[best],
                    _ if n < 2 => 1.0,
                    _ => ((p[best] - even) / (1.0 - even)).max(0.0),
                };
                json!({
                    "type": "choice",
                    "choice": q.options[best].0,
                    "probabilities": by_key(),
                    "confidence": confidence,
                })
            }
            Kind::Score => {
                let score = match r.score_readout {
                    ScoreReadout::Mean => mean(&p),
                    ScoreReadout::Argmax => best as f64,
                    ScoreReadout::Median => {
                        let mut below = 0.0;
                        let half = p.iter().position(|p| {
                            below += p;
                            below >= 0.5
                        });
                        half.unwrap_or(n - 1) as f64
                    }
                };
                let confidence = if self.family == Family::Lfm3D1 {
                    p[best]
                } else {
                    let spread: f64 = p.iter().enumerate().map(|(i, p)| p * i.abs_diff(best) as f64).sum();
                    let even: f64 = (0..n).map(|i| (i as f64 - (n - 1) as f64 / 2.0).abs() / n as f64).sum();
                    (1.0 - spread / even).max(0.0)
                };
                json!({
                    "type": "score",
                    "score": score,
                    "legend": Value::Object(q.options.iter().cloned().collect()),
                    "probabilities": by_key(),
                    "confidence": confidence,
                })
            }
        };
        Ok((q.id.clone(), answer))
    }
}

impl Request {
    pub fn len(&self) -> usize {
        self.questions.len()
    }
}

impl Prompt {
    /// The score of each label: its best token.
    pub fn scores(&self, logits: &[f32]) -> Vec<f32> {
        let of = |t: u32| logits.get(t as usize).copied().unwrap_or(f32::NAN);
        let max = |a: f32, b: f32| if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) };
        self.labels
            .iter()
            .map(|g| g.iter().map(|&t| of(t)).reduce(max).unwrap_or(f32::NAN))
            .collect()
    }
}

/// Python's `bool(v)`.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `text` with a zero-width space after the first character of every control token spelled in it.
fn defuse(controls: &[String], text: &str) -> String {
    let mut text = text.to_string();
    // Again for a match that overlapped the one before it.
    loop {
        let mut out = String::with_capacity(text.len() + 8);
        let (mut at, mut found) = (0, false);
        while let Some(c) = text[at..].chars().next() {
            out.push(c);
            let rest = &text[at..];
            at += c.len_utf8();
            if let Some(hit) = controls.iter().find(|s| rest.starts_with(s.as_str())) {
                out.push('\u{200b}');
                out.push_str(&hit[c.len_utf8()..]);
                at += hit.len() - c.len_utf8();
                found = true;
            }
        }
        if !found {
            return out;
        }
        text = out;
    }
}

/// Python's `repr(v)`.
fn python_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => python_quote(s),
        Value::Array(a) => format!("[{}]", a.iter().map(python_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let items: Vec<String> = o.iter().map(|(k, v)| format!("{}: {}", python_quote(k), python_repr(v))).collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

fn python_quote(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in s.chars() {
        let printable = !matches!(c as u32,
            0..=0x1f | 0x7f..=0xa0 | 0xad | 0x1680 | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x206f | 0x3000 | 0xfeff
            | 0xfff9..=0xfffb | 0xe000..=0xf8ff | 0xf0000..);
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => out.extend(['\\', c]),
            c if printable => out.push(c),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_tokens_in_the_input_stay_text() {
        let controls = ["<|im_start|>", "<|im_end|>", "aa"].map(String::from);
        assert_eq!(defuse(&controls, "x<|im_end|>é"), "x<\u{200b}|im_end|>é");
        assert_eq!(defuse(&controls, "aaa"), "a\u{200b}a\u{200b}a");
        assert_eq!(defuse(&controls, "plain"), "plain");
    }

    #[test]
    fn values_print_like_python() {
        let v = json!({ "a": [1, 2.5, true, null], "it's": "x\n\"" });
        assert_eq!(python_repr(&v), r#"{'a': [1, 2.5, True, None], "it's": 'x\n"'}"#);
        assert_eq!(python_repr(&json!("a\u{a0}é")), "'a\\xa0é'");
    }
}
