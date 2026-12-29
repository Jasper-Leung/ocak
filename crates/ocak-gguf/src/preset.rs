//! Parser for llama.cpp-style `models-preset.ini` (`[*]` defaults + per-model sections).
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Default)]
pub struct Presets {
    pub defaults: BTreeMap<String, String>,
    pub models: BTreeMap<String, BTreeMap<String, String>>,
}

fn before_comment(s: &str) -> &str {
    s.split([';', '#']).next().unwrap_or_default().trim()
}

impl Presets {
    pub fn parse(text: &str) -> Self {
        let mut p = Presets::default();
        let mut cur: Option<String> = None;
        for raw in text.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            // A comment may follow a section header or a value, as in llama.cpp.
            let header = line.strip_prefix('[').and_then(|l| l.split_once(']'));
            if let Some((name, _)) = header.filter(|(_, rest)| before_comment(rest).is_empty()) {
                cur = Some(name.trim().to_string());
                if name.trim() != "*" {
                    p.models.entry(name.trim().to_string()).or_default();
                }
                continue;
            }
            if let (Some(sec), Some((k, v))) = (&cur, line.split_once('=')) {
                let (k, v) = (k.trim().to_string(), before_comment(v).to_string());
                if sec == "*" {
                    p.defaults.insert(k, v);
                } else {
                    p.models.get_mut(sec).unwrap().insert(k, v);
                }
            }
        }
        p
    }

    pub fn load(path: &std::path::Path) -> Self {
        std::fs::read_to_string(path).map(|t| Self::parse(&t)).unwrap_or_default()
    }

    /// One key for a model: its own section first, then `[*]` (no map clone, unlike `resolve`).
    pub fn get(&self, model: &str, key: &str) -> Option<&str> {
        self.models
            .get(model)
            .and_then(|m| m.get(key))
            .or_else(|| self.defaults.get(key))
            .map(String::as_str)
    }

    /// Like `get` for an option with two names: a model's own section wins over `[*]`, whichever name each uses.
    fn get_either(&self, model: &str, long: &str, short: &str) -> Option<&str> {
        [self.models.get(model), Some(&self.defaults)]
            .into_iter()
            .flatten()
            .find_map(|m| m.get(long).or_else(|| m.get(short)))
            .map(String::as_str)
    }

    /// A model's `ctx-size` (or `c`).
    pub fn ctx_size(&self, model: &str) -> Option<&str> {
        self.get_either(model, "ctx-size", "c")
    }

    /// The names in a model's `alias` (or `a`), comma-separated as in llama.cpp: its own section first, then `[*]`.
    pub fn aliases(&self, model: &str) -> BTreeSet<&str> {
        let value = self.get_either(model, "alias", "a");
        let names = value.into_iter().flat_map(|v| v.split(','));
        names.map(str::trim).filter(|a| !a.is_empty()).collect()
    }

    /// Defaults overlaid with the model's own section.
    pub fn resolve(&self, model: &str) -> BTreeMap<String, String> {
        let mut m = self.defaults.clone();
        if let Some(o) = self.models.get(model) {
            m.extend(o.clone());
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strips_inline_comments() {
        let p = Presets::parse(
            "[*] ; all\nc = 4096 # tokens\n[Xing] ; note [1]\ndraft-model = a=b.gguf   ; id or path\nn = 5;x\n[a#1]\nc = 1\n",
        );
        assert_eq!(p.defaults["c"], "4096");
        assert_eq!(p.models["Xing"]["draft-model"], "a=b.gguf");
        assert_eq!(p.models["Xing"]["n"], "5");
        assert_eq!(p.models["a#1"]["c"], "1");
    }
    #[test]
    fn merges_defaults() {
        let p = Presets::parse("version = 1\n[*]\nc = 65536\nfa = 1\n; note\n[Xing]\nc = 131072\nn-cpu-moe = 10\n");
        let r = p.resolve("Xing");
        assert_eq!(r["c"], "131072");
        assert_eq!(r["fa"], "1");
        assert_eq!(r["n-cpu-moe"], "10");
        assert_eq!(p.resolve("other")["c"], "65536");
        assert_eq!(p.get("Xing", "c"), Some("131072"));
        assert_eq!(p.get("Xing", "fa"), Some("1"));
        assert_eq!(p.get("other", "c"), Some("65536"));
        assert_eq!(p.get("other", "n-cpu-moe"), None);
    }
    #[test]
    fn aliases_as_in_llama_cpp() {
        let p = Presets::parse("[*]\nalias = all\n[x]\nalias = mini, MiniCPM5-15B-A2.5B,, mini\na = no\n[y]\na = short\n[z]\nalias =\n");
        let names = |m: &str| p.aliases(m).into_iter().collect::<Vec<_>>();
        assert_eq!(names("x"), ["MiniCPM5-15B-A2.5B", "mini"]);
        assert_eq!(names("y"), ["short"]);
        assert!(names("z").is_empty(), "an empty alias overrides the one in [*]");
        assert_eq!(names("absent"), ["all"]);
    }
    #[test]
    fn ctx_size_has_two_names() {
        let p = Presets::parse("[*]\nctx-size = 8192\n[x]\nc = 4096\n[y]\nctx-size = 65536\nc = 1\n[z]\ntemp = 1\n");
        assert_eq!(p.ctx_size("x"), Some("4096"), "the model's own section wins over [*]");
        assert_eq!(p.ctx_size("y"), Some("65536"));
        assert_eq!(p.ctx_size("z"), Some("8192"));
        assert_eq!(Presets::default().ctx_size("x"), None);
    }
    #[test]
    fn parses_real_preset() {
        let home = std::env::var("HOME").unwrap_or_default();
        let path = std::path::PathBuf::from(home).join("models/models-preset.ini");
        if !path.exists() {
            return;
        }
        let p = Presets::load(&path);
        // Only a preset that actually lists this model (the maintainer's) is checked.
        if p.models.contains_key("Xing4.0-29B-A4B-IQ3_M") {
            assert_eq!(p.resolve("Xing4.0-29B-A4B-IQ3_M")["n-cpu-moe"], "10");
            assert_eq!(p.defaults["sleep-idle-seconds"], "120");
        }
    }
}
