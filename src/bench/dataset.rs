//! Evaluation datasets: a JSON array (JSONL as a fallback) of objects with `question` (or
//! `problem`), `answer` (or `solution`) and an optional `id`. The gold answer is read per
//! format: GSM8K takes the text after the last `####`, MATH the content of the last
//! `\boxed{...}` (nested braces handled by a parser, not a regex), raw takes the whole
//! answer. `--limit` keeps the first N entries in file order: no random sampling. A
//! `builtin:<set>` path reads a set embedded in the binary (`super::builtin`).
//!
//! How an answer is checked, per entry ([`Check`]): exact match by default; `aliases`
//! (strings) accepts any of them, or the gold answer, as a whole word of the final answer;
//! `check` holds `{"ifeval": [constraints]}` (`super::ifeval`) or `{"code": task}`
//! (`super::code_eval`), and then `answer` may be left out.

use std::collections::HashSet;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::code_eval::CodeTask;
use super::error::{BenchError, Result};
use super::extract_answer::last_boxed;
use super::ifeval::Constraint;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum DatasetFormat {
    /// Réponse après le dernier `####`.
    Gsm8k,
    /// Contenu du dernier `\boxed{...}`.
    Math,
    /// Par entrée : `####`, sinon `\boxed{}`, sinon la réponse brute.
    #[default]
    Auto,
}

impl DatasetFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gsm8k => "gsm8k",
            Self::Math => "math",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub id: String,
    pub question: String,
    /// Gold answer as extracted from the reference (not yet normalized); for `ifeval` and
    /// `code`, the kind of check.
    pub gold: String,
    pub check: Check,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Check {
    /// Numeric equivalence, else normalized strings.
    #[default]
    Exact,
    /// One of these (the gold answer first) as a whole word of the final answer.
    Text(Vec<String>),
    IfEval(Vec<Constraint>),
    Code(CodeTask),
}

/// The `check` field of an entry.
#[derive(Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
enum CheckField {
    Ifeval(Vec<Constraint>),
    Code(CodeTask),
}

fn text_field(entry: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| match entry.get(*k)? {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    })
}

/// Gold answer of one reference for `format`.
pub fn gold_answer(reference: &str, format: DatasetFormat) -> Option<String> {
    let hashes = || {
        reference
            .rsplit_once("####")
            .map(|(_, rest)| rest.trim().to_owned())
    };
    let answer = match format {
        DatasetFormat::Gsm8k => hashes(),
        DatasetFormat::Math => last_boxed(reference),
        DatasetFormat::Auto => hashes()
            .or_else(|| last_boxed(reference))
            .or_else(|| Some(reference.trim().to_owned())),
    };
    answer.filter(|a| !a.trim().is_empty())
}

/// The first `limit` entries in file order.
pub fn load(path: &Path, format: DatasetFormat, limit: usize) -> Result<Vec<Item>> {
    if limit == 0 {
        return Err(BenchError::InvalidArgument(
            crate::i18n::pick("--limit must be >= 1", "--limit doit être >= 1").into(),
        ));
    }
    let raw = match super::builtin::dataset(path) {
        Some(set) => set.map_err(|e| BenchError::input(path, e))?.to_owned(),
        None => std::fs::read_to_string(path).map_err(|e| BenchError::input(path, e))?,
    };
    let content = raw.trim_start_matches('\u{feff}').trim();
    let entries: Vec<Value> = if content.starts_with('[') {
        let all: Vec<Value> = serde_json::from_str(content).map_err(|e| {
            BenchError::input(path, tr!("invalid JSON: {e}", "JSON invalide : {e}"))
        })?;
        all.into_iter().take(limit).collect()
    } else {
        content
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty())
            .take(limit)
            .map(|(i, l)| {
                serde_json::from_str(l).map_err(|e| {
                    BenchError::input(
                        path,
                        tr!(
                            "invalid JSONL line {}: {e}",
                            "JSONL invalide ligne {} : {e}",
                            i + 1
                        ),
                    )
                })
            })
            .collect::<Result<_>>()?
    };
    if entries.is_empty() {
        return Err(BenchError::input(
            path,
            crate::i18n::pick("empty dataset", "dataset vide"),
        ));
    }
    let mut seen = HashSet::new();
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let bad =
                |m: &str| BenchError::input(path, tr!("entry {}: {m}", "entrée {} : {m}", i + 1));
            if !entry.is_object() {
                return Err(bad(crate::i18n::pick(
                    "JSON object expected",
                    "objet JSON attendu",
                )));
            }
            let question = text_field(entry, &["question", "problem"])
                .filter(|q| !q.trim().is_empty())
                .ok_or_else(|| {
                    bad(crate::i18n::pick(
                        "field question (or problem) missing or empty",
                        "champ question (ou problem) manquant ou vide",
                    ))
                })?;
            let checked = match entry.get("check") {
                Some(field) => Some(
                    serde_json::from_value::<CheckField>(field.clone())
                        .map_err(|e| bad(&tr!("invalid check: {e}", "check invalide : {e}")))?,
                ),
                None => None,
            };
            let (gold, check) = match checked {
                Some(CheckField::Ifeval(constraints)) if !constraints.is_empty() => {
                    ("ifeval".to_owned(), Check::IfEval(constraints))
                }
                Some(CheckField::Ifeval(_)) => {
                    return Err(bad(crate::i18n::pick(
                        "ifeval check without a constraint",
                        "check ifeval sans contrainte",
                    )))
                }
                Some(CheckField::Code(task)) => ("code".to_owned(), Check::Code(task)),
                None => {
                    let reference =
                        text_field(entry, &["answer", "solution"]).ok_or_else(|| {
                            bad(crate::i18n::pick(
                                "field answer (or solution) missing",
                                "champ answer (ou solution) manquant",
                            ))
                        })?;
                    let gold = gold_answer(&reference, format).ok_or_else(|| {
                        bad(&tr!(
                            "reference answer not found in the {} format",
                            "réponse de référence introuvable au format {}",
                            format.as_str()
                        ))
                    })?;
                    let check = match entry.get("aliases") {
                        None => Check::Exact,
                        Some(aliases) => {
                            let aliases: Vec<String> = serde_json::from_value(aliases.clone())
                                .map_err(|_| {
                                    bad(crate::i18n::pick(
                                        "aliases: array of strings expected",
                                        "aliases : tableau de chaînes attendu",
                                    ))
                                })?;
                            Check::Text(std::iter::once(gold.clone()).chain(aliases).collect())
                        }
                    };
                    (gold, check)
                }
            };
            let id = text_field(entry, &["id"])
                .filter(|id| !id.trim().is_empty())
                .unwrap_or_else(|| format!("item-{}", i + 1));
            if !seen.insert(id.clone()) {
                return Err(bad(&tr!("duplicate id \"{id}\"", "id « {id} » dupliqué")));
            }
            Ok(Item {
                id,
                question,
                gold,
                check,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(content: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.json");
        std::fs::write(&path, content).unwrap();
        (dir, path)
    }

    #[test]
    fn formats_limit_and_order() {
        let (_d, p) = file(
            r#"[{"question":"Q1","answer":"So 3+4=7.\n#### 7"},
               {"problem":"Q2","solution":"Thus $\\boxed{\\frac{1}{2}}$."},
               {"id":7,"question":"Q3","answer":"blue"}]"#,
        );
        let items = load(&p, DatasetFormat::Auto, 50).unwrap();
        let golds: Vec<&str> = items.iter().map(|i| i.gold.as_str()).collect();
        assert_eq!(golds, ["7", "\\frac{1}{2}", "blue"]);
        let ids: Vec<&str> = items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, ["item-1", "item-2", "7"]);
        assert_eq!(load(&p, DatasetFormat::Auto, 2).unwrap().len(), 2);
        assert!(
            load(&p, DatasetFormat::Gsm8k, 50).is_err(),
            "Q2 has no ####"
        );
        assert!(load(&p, DatasetFormat::Math, 1).is_err(), "Q1 has no box");
        assert_eq!(load(&p, DatasetFormat::Gsm8k, 1).unwrap()[0].gold, "7");
        assert!(load(&p, DatasetFormat::Auto, 0).is_err());
    }

    #[test]
    fn jsonl_and_malformed_inputs() {
        let (_d, p) = file("{\"question\":\"a\",\"answer\":\"#### 1\"}\n\n{\"question\":\"b\",\"answer\":\"#### 2\"}\n");
        assert_eq!(load(&p, DatasetFormat::Gsm8k, 10).unwrap().len(), 2);
        let (_d, p) = file("[{\"question\": \"a\", ");
        assert!(load(&p, DatasetFormat::Auto, 10).is_err());
        let (_d, p) = file("[{\"answer\":\"#### 1\"}]");
        let err = load(&p, DatasetFormat::Auto, 10).unwrap_err();
        assert!(err.to_string().contains("question"), "{err}");
        let (_d, p) = file(
            r#"[{"id":"a","question":"x","answer":"1"},{"id":"a","question":"y","answer":"2"}]"#,
        );
        assert!(load(&p, DatasetFormat::Auto, 10).is_err(), "duplicate id");
        let (_d, p) = file("[]");
        assert!(load(&p, DatasetFormat::Auto, 10).is_err());
    }
}
