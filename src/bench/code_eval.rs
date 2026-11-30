//! Programming tasks of `builtin:code`: the last code block of the answer is checked
//! deterministically, without a judge model.
//!
//! - With an interpreter or a compiler on the PATH (`python3` / `python` for Python 3,
//!   `rustc` for Rust), the code runs with the task's assertions appended, in a fresh
//!   temporary directory, with a strict timeout. Python runs in isolated mode (`-I`: no
//!   `PYTHON*` variables, no user site). This is a separate process, not a sandbox: it
//!   runs with the user's rights. `WEIGHT_SURGEON_CODE_EXEC=0` turns execution off.
//! - Otherwise a structural check stands in: the asked signature, balanced delimiters
//!   outside strings and comments, Python blocks indented under their `:`, and the
//!   patterns the task requires or forbids (edge cases, invariants).
//!
//! The verdict names the checker that decided (`python`, `rustc` or `structural`), so two
//! runs on different machines are never compared without seeing it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde::Deserialize;

use super::extract_answer::strip_end_markers;

/// Turns execution off when set to `0`, `off` or `false`.
pub const CODE_EXEC_ENV: &str = "WEIGHT_SURGEON_CODE_EXEC";
const RUN_TIMEOUT: Duration = Duration::from_secs(10);
const COMPILE_TIMEOUT: Duration = Duration::from_secs(120);
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const DETAIL_CHARS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Python,
    Rust,
}

impl Language {
    fn fences(self) -> &'static [&'static str] {
        match self {
            Self::Python => &["python", "py", "python3"],
            Self::Rust => &["rust", "rs"],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeTask {
    pub language: Language,
    /// Regex the code must match: the signature the prompt asks for.
    pub signature: String,
    /// Python: statements run after the code. Rust: `#[test]` functions, in a module that
    /// sees the code through `use super::*`.
    pub tests: String,
    /// Regexes the code must match (structural check only).
    #[serde(default)]
    pub requires: Vec<String>,
    /// Regexes the code must not match (structural check only).
    #[serde(default)]
    pub forbids: Vec<String>,
    /// A correct solution: checked against `tests` by this crate's tests, never prompted.
    #[serde(default)]
    pub reference: Option<String>,
}

/// The programs that run the code, `None` when absent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Runners {
    pub python: Option<String>,
    pub rustc: Option<String>,
}

impl Runners {
    /// Probed once per process: `python3` then `python` (Python 3 only, which leaves out the
    /// Windows Store stub), and `rustc`.
    pub fn detect() -> &'static Runners {
        static RUNNERS: OnceLock<Runners> = OnceLock::new();
        RUNNERS.get_or_init(|| {
            let off = std::env::var(CODE_EXEC_ENV)
                .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
            if off {
                return Runners::default();
            }
            let found = |programs: &[&str], needle: &str| {
                programs
                    .iter()
                    .find(|p| answers(p, needle))
                    .map(|p| (*p).to_owned())
            };
            Runners {
                python: found(&["python3", "python"], "Python 3."),
                rustc: found(&["rustc"], "rustc "),
            }
        })
    }

    /// What the verdicts of this machine depend on, for the reference cache key.
    pub fn labels(&self) -> Vec<&'static str> {
        [
            self.python.as_ref().map(|_| "python"),
            self.rustc.as_ref().map(|_| "rustc"),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

fn answers(program: &str, needle: &str) -> bool {
    let mut cmd = crate::process::command(program);
    cmd.arg("--version");
    crate::process::run_capture(cmd, PROBE_TIMEOUT)
        .is_ok_and(|(code, out)| code == Some(0) && out.contains(needle))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    pub passed: bool,
    /// `python`, `rustc`, `structural`, or `none` when the answer holds no code.
    pub runner: &'static str,
    /// Why it failed (first error line, broken rule), empty on success.
    pub detail: String,
    pub code: Option<String>,
}

pub fn evaluate(task: &CodeTask, output: &str) -> Verdict {
    evaluate_with(task, output, Runners::detect())
}

pub fn evaluate_with(task: &CodeTask, output: &str, runners: &Runners) -> Verdict {
    let Some(code) = extract_code(output, task) else {
        return Verdict {
            passed: false,
            runner: "none",
            detail: crate::i18n::pick("no code block", "aucun bloc de code").into(),
            code: None,
        };
    };
    let (runner, result) = match (task.language, &runners.python, &runners.rustc) {
        (Language::Python, Some(python), _) => ("python", run_python(python, &code, &task.tests)),
        (Language::Rust, _, Some(rustc)) => ("rustc", run_rust(rustc, &code, &task.tests)),
        _ => ("structural", structural(task, &code)),
    };
    Verdict {
        passed: result.is_ok(),
        runner,
        detail: result.err().unwrap_or_default(),
        code: Some(code),
    }
}

/// The body of each fenced block, with its info string.
fn fenced_blocks(text: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut open: Option<(String, Vec<&str>)> = None;
    for line in text.lines() {
        let trimmed = line.trim_start();
        match (&mut open, trimmed.strip_prefix("```")) {
            (None, Some(info)) => open = Some((info.trim().to_lowercase(), Vec::new())),
            (Some(_), Some(_)) => {
                if let Some((info, body)) = open.take() {
                    blocks.push((info, body.join("\n")));
                }
            }
            (Some((_, body)), None) => body.push(line),
            (None, None) => {}
        }
    }
    blocks
}

/// The last block fenced with the task's language, else the last unlabelled one; without
/// any fence, the whole answer when it holds the signature.
fn extract_code(output: &str, task: &CodeTask) -> Option<String> {
    let output = strip_end_markers(output);
    let blocks = fenced_blocks(output);
    let labelled = blocks
        .iter()
        .rev()
        .find(|(info, _)| task.language.fences().contains(&info.as_str()));
    let unlabelled = || blocks.iter().rev().find(|(info, _)| info.is_empty());
    match labelled.or_else(unlabelled) {
        Some((_, body)) => Some(body.clone()).filter(|b| !b.trim().is_empty()),
        None if blocks.is_empty() => Regex::new(&task.signature)
            .ok()
            .filter(|re| re.is_match(output))
            .map(|_| output.to_owned()),
        None => None,
    }
}

fn last_line(text: &str) -> String {
    let line = text
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    line.chars().take(DETAIL_CHARS).collect()
}

/// A fresh directory under the system temporary folder, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> std::io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let dir = std::env::temp_dir().join(format!(
            "surgeon-code-{}-{}-{nanos}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_in(dir: &Path, program: &str, args: &[&str], timeout: Duration) -> Result<(), String> {
    let mut cmd = crate::process::command(program);
    cmd.args(args).current_dir(dir);
    match crate::process::run_capture(cmd, timeout) {
        Ok((Some(0), _)) => Ok(()),
        Ok((None, _)) => Err(tr!(
            "timeout of {} s exceeded",
            "délai de {} s dépassé",
            timeout.as_secs()
        )),
        Ok((Some(_), out)) => Err(last_line(&out)),
        Err(e) => Err(tr!("{program}: {e}", "{program} : {e}")),
    }
}

fn run_python(python: &str, code: &str, tests: &str) -> Result<(), String> {
    let scratch = Scratch::new().map_err(|e| e.to_string())?;
    let file = scratch.path().join("solution.py");
    std::fs::write(&file, format!("{code}\n\n{tests}\n")).map_err(|e| e.to_string())?;
    run_in(
        scratch.path(),
        python,
        &["-I", "-B", "solution.py"],
        RUN_TIMEOUT,
    )
}

fn run_rust(rustc: &str, code: &str, tests: &str) -> Result<(), String> {
    let scratch = Scratch::new().map_err(|e| e.to_string())?;
    let source = format!(
        "{code}\n\n#[cfg(test)]\nmod surgeon_checks {{\n    #[allow(unused_imports)]\n    use super::*;\n\n{tests}\n}}\n"
    );
    std::fs::write(scratch.path().join("solution.rs"), source).map_err(|e| e.to_string())?;
    let binary = format!("solution{}", std::env::consts::EXE_SUFFIX);
    let compile = [
        "--edition",
        "2021",
        "--test",
        "-A",
        "warnings",
        "-o",
        &binary,
        "solution.rs",
    ];
    run_in(scratch.path(), rustc, &compile, COMPILE_TIMEOUT)
        .map_err(|e| tr!("compilation: {e}", "compilation : {e}"))?;
    let exe = scratch.path().join(&binary);
    run_in(
        scratch.path(),
        &exe.to_string_lossy(),
        &["--test-threads=1", "-q"],
        RUN_TIMEOUT,
    )
}

/// The structural check: every rule of the module docs, the first broken one named.
pub fn structural(task: &CodeTask, code: &str) -> Result<(), String> {
    let matches = |pattern: &str| {
        Regex::new(pattern)
            .map(|re| re.is_match(code))
            .map_err(|e| {
                tr!(
                    "invalid pattern \"{pattern}\": {e}",
                    "motif invalide « {pattern} » : {e}"
                )
            })
    };
    if !matches(&task.signature)? {
        return Err(
            crate::i18n::pick("expected signature missing", "signature attendue absente").into(),
        );
    }
    for pattern in &task.requires {
        if !matches(pattern)? {
            return Err(tr!(
                "required pattern missing: {pattern}",
                "motif requis absent : {pattern}"
            ));
        }
    }
    for pattern in &task.forbids {
        if matches(pattern)? {
            return Err(tr!(
                "forbidden pattern present: {pattern}",
                "motif interdit présent : {pattern}"
            ));
        }
    }
    balanced(code, task.language)?;
    if task.language == Language::Python {
        python_blocks(code)?;
    }
    Ok(())
}

/// Brackets balanced outside strings and comments.
fn balanced(code: &str, language: Language) -> Result<(), String> {
    let chars: Vec<char> = code.chars().collect();
    let mut stack = Vec::new();
    let mut i = 0;
    let at = |i: usize, s: &str| {
        s.chars()
            .enumerate()
            .all(|(k, c)| chars.get(i + k) == Some(&c))
    };
    while i < chars.len() {
        let c = chars[i];
        let python = language == Language::Python;
        if (python && c == '#') || (!python && at(i, "//")) {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if !python && at(i, "/*") {
            i += 2;
            while i < chars.len() && !at(i, "*/") {
                i += 1;
            }
            i += 2;
            continue;
        }
        if python && (at(i, "\"\"\"") || at(i, "'''")) {
            let quote: String = chars[i..i + 3].iter().collect();
            i += 3;
            while i < chars.len() && !at(i, &quote) {
                i += 1;
            }
            if i >= chars.len() {
                return Err(crate::i18n::pick(
                    "unclosed triple-quoted string",
                    "chaîne triple non fermée",
                )
                .into());
            }
            i += 3;
            continue;
        }
        let quote = c == '"' || (python && c == '\'');
        // Rust: 'x' and '\n' are characters, a lone ' opens a lifetime.
        let rust_char = !python
            && c == '\''
            && (chars.get(i + 2) == Some(&'\'')
                || (chars.get(i + 1) == Some(&'\\')
                    && chars[i + 2..].iter().take(8).any(|&q| q == '\'')));
        if quote || rust_char {
            let close = c;
            i += 1;
            while i < chars.len() && chars[i] != close {
                if chars[i] == '\\' {
                    i += 1;
                }
                if python && chars.get(i) == Some(&'\n') {
                    return Err(crate::i18n::pick("unclosed string", "chaîne non fermée").into());
                }
                i += 1;
            }
            if i >= chars.len() {
                return Err(crate::i18n::pick("unclosed string", "chaîne non fermée").into());
            }
            i += 1;
            continue;
        }
        match c {
            '(' | '[' | '{' => stack.push(c),
            ')' | ']' | '}' => {
                let open = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.pop() != Some(open) {
                    return Err(tr!(
                        "delimiter \"{c}\" without an opening",
                        "délimiteur « {c} » sans ouverture"
                    ));
                }
            }
            _ => {}
        }
        i += 1;
    }
    match stack.last() {
        Some(open) => Err(tr!(
            "unclosed delimiter \"{open}\"",
            "délimiteur « {open} » non fermé"
        )),
        None => Ok(()),
    }
}

/// Every line that opens a Python block is followed by a more indented line.
fn python_blocks(code: &str) -> Result<(), String> {
    const OPENERS: [&str; 11] = [
        "def ", "class ", "if ", "elif ", "else", "for ", "while ", "try", "except", "finally",
        "with ",
    ];
    let lines: Vec<&str> = code
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    for (n, line) in lines.iter().enumerate() {
        let body = line.trim();
        let opens = body.ends_with(':') && OPENERS.iter().any(|o| body.starts_with(o));
        if opens
            && lines
                .get(n + 1)
                .is_none_or(|next| indent(next) <= indent(line))
        {
            return Err(tr!(
                "empty block after \"{body}\"",
                "bloc vide après « {body} »"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(language: &str, signature: &str, tests: &str) -> CodeTask {
        serde_json::from_value(serde_json::json!({
            "language": language, "signature": signature, "tests": tests
        }))
        .unwrap()
    }

    fn structural_only(t: &CodeTask, output: &str) -> Verdict {
        evaluate_with(t, output, &Runners::default())
    }

    #[test]
    fn the_last_block_of_the_language_is_the_answer() {
        let t = task("python", r"def\s+add\s*\(", "assert add(1, 2) == 3");
        let output = "First try:\n```python\ndef add(a, b):\n    return a - b\n```\n\
                      Fixed:\n```python\ndef add(a, b):\n    return a + b\n```\n\
                      Usage:\n```bash\npython add.py\n```";
        let v = structural_only(&t, output);
        assert!(v.passed, "{v:?}");
        assert_eq!(v.runner, "structural");
        assert!(v.code.unwrap().contains("a + b"));
        // No fence: the whole answer when it holds the signature.
        assert!(structural_only(&t, "def add(a, b):\n    return a + b").passed);
        let none = structural_only(&t, "Use the + operator.");
        assert_eq!((none.passed, none.runner), (false, "none"));
    }

    #[test]
    fn structural_check_catches_broken_syntax_and_missing_parts() {
        let mut t = task("python", r"def\s+first_unique\s*\(\s*s\s*\)", "");
        t.requires = vec![r"return\s+-1|return\s+None".into()];
        t.forbids = vec![r"\bimport\s+os\b".into()];
        let good = "```python\ndef first_unique(s):\n    # count \"chars\" (and parens\n    seen = {}\n    for c in s:\n        seen[c] = seen.get(c, 0) + 1\n    for i, c in enumerate(s):\n        if seen[c] == 1:\n            return i\n    return -1\n```";
        assert!(structural_only(&t, good).passed);
        for (broken, why) in [
            (good.replace("seen = {}", "seen = {"), "unclosed"),
            (good.replace("return -1", "return 0"), "required pattern"),
            (
                good.replace("def first_unique(s):", "import os\ndef first_unique(s):"),
                "forbidden pattern",
            ),
            (
                good.replace("first_unique(s)", "firstUnique(s)"),
                "signature",
            ),
            (
                good.replace(
                    "        if seen[c] == 1:\n            return i\n",
                    "        if seen[c] == 1:\n",
                ),
                "empty block",
            ),
        ] {
            let v = structural_only(&t, &broken);
            assert!(!v.passed && v.detail.contains(why), "{why}: {v:?}");
        }
    }

    #[test]
    fn rust_strings_chars_lifetimes_and_comments_do_not_unbalance() {
        let t = task("rust", r"fn\s+longest\s*<'a>", "");
        let code = "```rust\n/* a { comment */\nfn longest<'a>(a: &'a str, b: &'a str) -> &'a str {\n    // )\n    let _c = '{';\n    let _e = '\\'';\n    let _s = \"}\\\"\";\n    if a.len() >= b.len() { a } else { b }\n}\n```";
        let v = structural_only(&t, code);
        assert!(v.passed, "{v:?}");
        let v = structural_only(&t, &code.replace("{ a }", "{ a "));
        assert!(!v.passed, "{v:?}");
    }

    #[test]
    fn execution_decides_when_a_runner_is_there() {
        let runners = Runners::detect();
        if let Some(rustc) = &runners.rustc {
            let t = task(
                "rust",
                r"fn\s+double",
                "#[test]\nfn doubles() { assert_eq!(double(21), 42); }",
            );
            let only = Runners {
                python: None,
                rustc: Some(rustc.clone()),
            };
            let v = evaluate_with(
                &t,
                "```rust\nfn double(x: i32) -> i32 { x * 2 }\n```",
                &only,
            );
            assert!(v.passed && v.runner == "rustc", "{v:?}");
            let v = evaluate_with(
                &t,
                "```rust\nfn double(x: i32) -> i32 { x + 2 }\n```",
                &only,
            );
            assert!(!v.passed && v.runner == "rustc", "{v:?}");
            let v = evaluate_with(&t, "```rust\nfn double(x: i32) -> i32 { x * }\n```", &only);
            assert!(v.detail.starts_with("compilation"), "{v:?}");
        }
        if let Some(python) = &runners.python {
            let t = task("python", r"def\s+double", "assert double(21) == 42");
            let only = Runners {
                python: Some(python.clone()),
                rustc: None,
            };
            let v = evaluate_with(
                &t,
                "```python\ndef double(x):\n    return 2 * x\n```",
                &only,
            );
            assert!(v.passed && v.runner == "python", "{v:?}");
            let v = evaluate_with(&t, "```python\ndef double(x):\n    return x\n```", &only);
            assert!(!v.passed && v.detail.contains("AssertionError"), "{v:?}");
            let v = evaluate_with(
                &t,
                "```python\ndef double(x):\n    while True:\n        pass\n```",
                &only,
            );
            assert!(!v.passed && v.detail.contains("timeout"), "{v:?}");
        }
    }
}
