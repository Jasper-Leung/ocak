//! Fill-in-the-middle: the text between a prefix and a suffix, as code models were trained to write it.
use crate::template::literal;
use crate::Tokenizer;

/// Prefix, suffix and middle markers of the models with this training.
const MARKERS: [[&str; 3]; 5] = [
    ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"],
    ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"],
    ["<fim-prefix>", "<fim-suffix>", "<fim-middle>"],
    ["<|code_prefix|>", "<|code_suffix|>", "<|code_middle|>"],
    ["<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"],
];

/// Repository and file markers, for files that are shown before the one to fill in.
const FILES: [[&str; 2]; 2] = [["<|repo_name|>", "<|file_sep|>"], ["<reponame>", "<filename>"]];

/// What a model may write after the middle instead of ending its reply.
const ENDS: [&str; 9] = [
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<fim_pad>",
    "<fim-pad>",
    "<reponame>",
    "<filename>",
    "<|endoftext|>",
    "<|cursor|>",
];

/// The place to fill in.
pub struct Gap<'a> {
    pub prefix: &'a str,
    pub suffix: &'a str,
    /// Other files, as name and text.
    pub files: &'a [(String, String)],
    /// Mellum reads the suffix first, and no repository name.
    pub suffix_first: bool,
}

/// The prompt for `gap` (for `encode` with `parse_special`), and the texts at which the reply ends. `None`: the
/// tokenizer has no markers for this.
pub fn prompt(tok: &Tokenizer, gap: &Gap) -> Option<(String, Vec<String>)> {
    let has = |t: &str| tok.token_id(t).is_some_and(|id| tok.is_special(id));
    let [pre, suf, mid] = MARKERS.into_iter().find(|m| m.iter().all(|t| has(t)))?;
    let files = match FILES.into_iter().find(|m| m.iter().all(|t| has(t))) {
        _ if gap.files.is_empty() => String::new(),
        Some([repo, sep]) => {
            let all = gap.files.iter().map(|(n, t)| format!("{sep}{}", literal(&format!("{n}\n{t}\n"))));
            let repo = match gap.suffix_first {
                true => String::new(),
                false => format!("{repo}{}", literal("myproject\n")),
            };
            format!("{repo}{}{sep}{}", all.collect::<String>(), literal("filename\n"))
        }
        None => gap.files.iter().map(|(_, t)| literal(&format!("{t}\n"))).collect(),
    };
    let (p, s) = (literal(gap.prefix), literal(gap.suffix));
    let text = match gap.suffix_first {
        true => format!("{files}{suf}{s}{pre}{p}{mid}"),
        false => format!("{files}{pre}{p}{suf}{s}{mid}"),
    };
    let ends = ENDS.into_iter().filter(|t| has(t)).map(str::to_string).collect();
    Some((text, ends))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_have_the_markers_and_keep_typed_ones_as_text() {
        let path = std::path::Path::new(&std::env::var("HOME").unwrap_or_default()).join("models/Qwen3-1.7B-Q4_K_M.gguf");
        let Ok(g) = ocak_gguf::GgufFile::open(&path) else {
            return;
        };
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let files = [("a.py".to_string(), "x = 1".to_string())];
        let mut gap = Gap {
            prefix: "a<|fim_middle|>",
            suffix: "b",
            files: &[],
            suffix_first: false,
        };
        let plain = |s: &str| s.replace([crate::tokenizer::LITERAL_OPEN, crate::tokenizer::LITERAL_CLOSE], "");
        let (text, ends) = prompt(&tok, &gap).unwrap();
        assert_eq!(plain(&text), "<|fim_prefix|>a<|fim_middle|><|fim_suffix|>b<|fim_middle|>");
        assert!(ends.iter().any(|e| e == "<|file_sep|>"));
        let mid = tok.token_id("<|fim_middle|>").unwrap();
        assert_eq!(tok.encode(&text, true, true).iter().filter(|&&t| t == mid).count(), 1);
        gap.files = &files;
        let (text, _) = prompt(&tok, &gap).unwrap();
        assert!(plain(&text).starts_with("<|repo_name|>myproject\n<|file_sep|>a.py\nx = 1\n<|file_sep|>filename\n<|fim_prefix|>a"));
        gap.suffix_first = true;
        let (text, _) = prompt(&tok, &gap).unwrap();
        assert!(plain(&text).starts_with("<|file_sep|>a.py\nx = 1\n<|file_sep|>filename\n<|fim_suffix|>b<|fim_prefix|>a"));
    }
}
