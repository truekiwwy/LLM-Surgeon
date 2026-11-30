//! Instruction-following checks of `builtin:ifeval`, in the spirit of IFEval (Zhou et al.,
//! 2023): every constraint of a prompt is verified by code, without a judge model, and an
//! item counts as correct only when all of them hold (strict prompt-level accuracy).
//!
//! The response is read as generated, end-of-generation markers removed and surrounding
//! whitespace trimmed. Words are runs of letters, digits, `'` or `-`; sentences end with
//! `.`, `!` or `?` followed by whitespace or the end; paragraphs are separated by blank
//! lines; a bullet is a line starting with `-`, `*` or `•` and a space.

use serde::Deserialize;
use serde_json::Value;

use super::markers;

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Constraint {
    /// The letter never appears, in any case.
    ForbiddenLetter {
        letter: char,
    },
    /// None of the words appears (whole words, any case).
    ForbiddenWords {
        words: Vec<String>,
    },
    /// Every word appears (whole words, any case).
    RequiredWords {
        words: Vec<String>,
    },
    /// `word` appears at least `min` times.
    KeywordCount {
        word: String,
        min: usize,
    },
    /// The whole response is a JSON object with exactly these keys; a single code fence
    /// around it is the only text tolerated.
    JsonKeys {
        keys: Vec<String>,
    },
    /// Exactly `count` bullet lines.
    Bullets {
        count: usize,
    },
    /// Exactly `count` paragraphs.
    Paragraphs {
        count: usize,
    },
    /// Exactly `count` non-empty lines.
    Lines {
        count: usize,
    },
    /// Letters, and no lowercase one.
    Uppercase {},
    /// Letters, and no uppercase one.
    Lowercase {},
    Words {
        #[serde(default)]
        min: Option<usize>,
        #[serde(default)]
        max: Option<usize>,
    },
    Sentences {
        #[serde(default)]
        min: Option<usize>,
        #[serde(default)]
        max: Option<usize>,
    },
    /// Starts with `text` (any case).
    StartsWith {
        text: String,
    },
    /// Ends with `text` (any case), trailing whitespace ignored.
    EndsWith {
        text: String,
    },
    NoCommas {},
    /// A title in double angular brackets: `<<title>>`.
    Title {},
    /// Wrapped in double quotes.
    Quoted {},
    /// At least `min` placeholders in square brackets: `[name]`.
    Placeholders {
        min: usize,
    },
}

impl Constraint {
    /// The `type` of the constraint, as written in the dataset.
    pub fn name(&self) -> &'static str {
        match self {
            Self::ForbiddenLetter { .. } => "forbidden_letter",
            Self::ForbiddenWords { .. } => "forbidden_words",
            Self::RequiredWords { .. } => "required_words",
            Self::KeywordCount { .. } => "keyword_count",
            Self::JsonKeys { .. } => "json_keys",
            Self::Bullets { .. } => "bullets",
            Self::Paragraphs { .. } => "paragraphs",
            Self::Lines { .. } => "lines",
            Self::Uppercase {} => "uppercase",
            Self::Lowercase {} => "lowercase",
            Self::Words { .. } => "words",
            Self::Sentences { .. } => "sentences",
            Self::StartsWith { .. } => "starts_with",
            Self::EndsWith { .. } => "ends_with",
            Self::NoCommas {} => "no_commas",
            Self::Title {} => "title",
            Self::Quoted {} => "quoted",
            Self::Placeholders { .. } => "placeholders",
        }
    }

    pub fn holds(&self, response: &str) -> bool {
        let text = response.trim();
        let lower = text.to_lowercase();
        match self {
            Self::ForbiddenLetter { letter } => {
                let l = letter.to_lowercase().collect::<String>();
                !lower.contains(&l)
            }
            Self::ForbiddenWords { words } => {
                markers::find(text, words.iter().map(String::as_str)).is_none()
            }
            Self::RequiredWords { words } => words
                .iter()
                .all(|w| markers::find(text, [w.as_str()]).is_some()),
            Self::KeywordCount { word, min } => {
                let word = word.to_lowercase();
                words(text).filter(|w| w.to_lowercase() == word).count() >= *min
            }
            Self::JsonKeys { keys } => json_keys(text).is_some_and(|found| {
                let mut expected = keys.clone();
                expected.sort_unstable();
                found == expected
            }),
            Self::Bullets { count } => {
                text.lines()
                    .filter(|l| {
                        let l = l.trim_start();
                        ["- ", "* ", "\u{2022} "].iter().any(|b| l.starts_with(b))
                    })
                    .count()
                    == *count
            }
            Self::Paragraphs { count } => paragraphs(text) == *count,
            Self::Lines { count } => {
                text.lines().filter(|l| !l.trim().is_empty()).count() == *count
            }
            Self::Uppercase {} => {
                text.chars().any(char::is_alphabetic) && !text.chars().any(char::is_lowercase)
            }
            Self::Lowercase {} => {
                text.chars().any(char::is_alphabetic) && !text.chars().any(char::is_uppercase)
            }
            Self::Words { min, max } => within(words(text).count(), *min, *max),
            Self::Sentences { min, max } => within(sentences(text), *min, *max),
            Self::StartsWith { text: start } => lower.starts_with(&start.to_lowercase()),
            Self::EndsWith { text: end } => lower.ends_with(&end.to_lowercase()),
            Self::NoCommas {} => !text.contains(','),
            Self::Title {} => text
                .find("<<")
                .is_some_and(|at| text[at + 2..].find(">>").is_some_and(|len| len > 0)),
            Self::Quoted {} => text.len() >= 2 && text.starts_with('"') && text.ends_with('"'),
            Self::Placeholders { min } => placeholders(text) >= *min,
        }
    }
}

/// The names of the constraints `response` breaks, in dataset order.
pub fn failed(constraints: &[Constraint], response: &str) -> Vec<String> {
    constraints
        .iter()
        .filter(|c| !c.holds(response))
        .map(|c| c.name().to_owned())
        .collect()
}

fn within(n: usize, min: Option<usize>, max: Option<usize>) -> bool {
    min.is_none_or(|m| n >= m) && max.is_none_or(|m| n <= m)
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '-'))
        .filter(|w| w.chars().any(char::is_alphanumeric))
}

fn sentences(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let mut count = 0;
    let mut pending = false;
    for (i, c) in chars.iter().enumerate() {
        if c.is_alphanumeric() {
            pending = true;
        }
        let ends = matches!(c, '.' | '!' | '?')
            && chars
                .get(i + 1)
                .is_none_or(|n| n.is_whitespace() || *n == '"');
        if ends && pending {
            count += 1;
            pending = false;
        }
    }
    count + usize::from(pending)
}

fn paragraphs(text: &str) -> usize {
    text.replace("\r\n", "\n")
        .split("\n\n")
        .filter(|p| !p.trim().is_empty())
        .count()
}

fn placeholders(text: &str) -> usize {
    text.split('[')
        .skip(1)
        .filter(|rest| rest.find(']').is_some_and(|end| end > 0))
        .count()
}

/// The sorted keys of a response that is one JSON object, optionally in one code fence.
fn json_keys(text: &str) -> Option<Vec<String>> {
    let body = match text.strip_prefix("```") {
        Some(fenced) => {
            let (_, rest) = fenced.split_once('\n')?;
            rest.trim_end().strip_suffix("```")?
        }
        None => text,
    };
    let value: Value = serde_json::from_str(body.trim()).ok()?;
    let mut keys: Vec<String> = value.as_object()?.keys().cloned().collect();
    keys.sort_unstable();
    Some(keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(json: &str) -> Constraint {
        serde_json::from_str(json).unwrap()
    }

    fn check(json: &str, pass: &[&str], fail: &[&str]) {
        let constraint = c(json);
        for text in pass {
            assert!(constraint.holds(text), "{json} should hold on {text:?}");
        }
        for text in fail {
            assert!(!constraint.holds(text), "{json} should fail on {text:?}");
        }
    }

    #[test]
    fn negative_constraints() {
        check(
            r#"{"type":"forbidden_letter","letter":"e"}"#,
            &["A small cat sat on a mat."],
            &["Every cat", "thE"],
        );
        check(
            r#"{"type":"forbidden_words","words":["very","really"]}"#,
            &["It is quite good. Everybody agrees."],
            &["It is Very good", "really?"],
        );
        check(
            r#"{"type":"no_commas"}"#,
            &["One two three."],
            &["One, two."],
        );
    }

    #[test]
    fn structure_constraints() {
        check(
            r#"{"type":"json_keys","keys":["name","age"]}"#,
            &[
                r#"{"name": "Ada", "age": 36}"#,
                "```json\n{\"age\": 36, \"name\": \"Ada\"}\n```",
            ],
            &[
                r#"Here it is: {"name": "Ada", "age": 36}"#,
                r#"{"name": "Ada"}"#,
                r#"{"name": "Ada", "age": 36, "city": "London"}"#,
                r#"["name", "age"]"#,
                "{name: Ada}",
            ],
        );
        check(
            r#"{"type":"bullets","count":3}"#,
            &["Intro\n- a\n- b\n* c", "\u{2022} a\n\u{2022} b\n\u{2022} c"],
            &["- a\n- b", "- a\n- b\n- c\n- d", "-a\n-b\n-c"],
        );
        check(
            r#"{"type":"paragraphs","count":2}"#,
            &["First one.\n\nSecond one.", "A\r\n\r\nB\n\n\n"],
            &["Only one.", "A\n\nB\n\nC"],
        );
        check(
            r#"{"type":"lines","count":2}"#,
            &["a\n\nb"],
            &["a", "a\nb\nc"],
        );
        check(
            r#"{"type":"uppercase"}"#,
            &["HELLO, WORLD 42"],
            &["Hello", "123"],
        );
        check(
            r#"{"type":"lowercase"}"#,
            &["hello world"],
            &["hello World"],
        );
        check(
            r#"{"type":"words","min":3,"max":5}"#,
            &["one two three", "it's a well-known fact here"],
            &["one two", "a b c d e f"],
        );
        check(
            r#"{"type":"sentences","max":2}"#,
            &["One. Two!", "Version 2.5 is out. Done"],
            &["One. Two. Three?"],
        );
        check(
            r#"{"type":"starts_with","text":"Dear team"}"#,
            &["dear Team, hello"],
            &["Hello, dear team"],
        );
        check(
            r#"{"type":"ends_with","text":"Is there anything else?"}"#,
            &["Done. Is there anything else?  \n"],
            &["Is there anything else? Bye."],
        );
        check(
            r#"{"type":"title"}"#,
            &["<<My Poem>>\nRoses"],
            &["<<>> x", "My Poem"],
        );
        check(
            r#"{"type":"quoted"}"#,
            &["\"All good.\""],
            &["All good.", "\""],
        );
        check(
            r#"{"type":"placeholders","min":2}"#,
            &["Hi [name], see you at [place]."],
            &["Hi [name].", "Hi [] and []"],
        );
        check(
            r#"{"type":"keyword_count","word":"data","min":2}"#,
            &["Data beats opinions; trust the data."],
            &["Data, metadata."],
        );
    }

    #[test]
    fn combined_constraints_report_every_failure_in_order() {
        let constraints: Vec<Constraint> = serde_json::from_str(
            r#"[{"type":"uppercase"},{"type":"no_commas"},{"type":"words","max":4}]"#,
        )
        .unwrap();
        assert!(failed(&constraints, "NO COMMAS HERE").is_empty());
        assert_eq!(
            failed(&constraints, "Hello, there my good friend"),
            ["uppercase", "no_commas", "words"]
        );
    }

    #[test]
    fn unknown_types_and_fields_are_refused() {
        assert!(serde_json::from_str::<Constraint>(r#"{"type":"rhymes"}"#).is_err());
        assert!(
            serde_json::from_str::<Constraint>(r#"{"type":"no_commas","strict":true}"#).is_err()
        );
    }
}
