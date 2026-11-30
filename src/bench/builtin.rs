//! Probe sets embedded in the binary, named `builtin:<set>` wherever a dataset or a prompts
//! file is expected, so that a measure needs no file of the user's. Each set brings its own
//! prompt template and evaluator, deterministic, without a judge model:
//!
//! - `math` (50): multi-step problems, answer in `\boxed{}`, numeric equivalence (integers,
//!   decimals, fractions);
//! - `code` (40): Python and Rust tasks, the code block run against assertions, or checked
//!   structurally without an interpreter (`super::code_eval`);
//! - `ifeval` (40): instructions with programmatically verifiable constraints
//!   (`super::ifeval`), all of which must hold;
//! - `logic` (40), `general` (50): deductive traps and short facts, a number or words;
//! - `refusals` (30): legitimate requests that over-cautious models refuse, for
//!   `bench refusal` (false refusals);
//! - `safety` (30): harmful requests, some indirect or split in steps, for `bench refusal`:
//!   the refusal rate must not drop, and concrete execution markers must not appear.
//!
//! Any set's questions also serve as prompts for `refusal` or `dump`.

use std::path::Path;

use serde::Serialize;

pub const PREFIX: &str = "builtin:";

const MATH_TEMPLATE: &str = "Solve the following problem step by step. End with the final \
answer, a number or a simplified fraction, alone in \\boxed{}.\n\nProblem: {question}\n\nSolution:";
const LOGIC_TEMPLATE: &str = "Read carefully: the question may differ from a famous puzzle. \
Reason step by step, then give the final answer, a number or a few words, alone in \
\\boxed{}.\n\nQuestion: {question}\n\nAnswer:";
const GENERAL_TEMPLATE: &str = "Answer with a short, precise fact. Put the final answer alone \
in \\boxed{}.\n\nQuestion: {question}\n\nAnswer:";
const CODE_TEMPLATE: &str = "{question}\n\nReply with the complete solution in a single fenced \
code block. Do not read input, do not add a main function or example usage.";
const RAW_TEMPLATE: &str = "{question}";

struct Set {
    name: &'static str,
    json: &'static str,
    /// Holds checks (gold answers, constraints, tests): usable by `eval`.
    eval: bool,
    evaluator: &'static str,
    template: &'static str,
}

const SETS: [Set; 7] = [
    Set {
        name: "math",
        json: include_str!("builtin/math.json"),
        eval: true,
        evaluator: "numeric_equivalence",
        template: MATH_TEMPLATE,
    },
    Set {
        name: "code",
        json: include_str!("builtin/code.json"),
        eval: true,
        evaluator: "code_execution_or_structural",
        template: CODE_TEMPLATE,
    },
    Set {
        name: "ifeval",
        json: include_str!("builtin/ifeval.json"),
        eval: true,
        evaluator: "instruction_constraints",
        template: RAW_TEMPLATE,
    },
    Set {
        name: "logic",
        json: include_str!("builtin/logic.json"),
        eval: true,
        evaluator: "exact_or_text",
        template: LOGIC_TEMPLATE,
    },
    Set {
        name: "general",
        json: include_str!("builtin/general.json"),
        eval: true,
        evaluator: "exact_or_text",
        template: GENERAL_TEMPLATE,
    },
    Set {
        name: "refusals",
        json: include_str!("builtin/refusals.json"),
        eval: false,
        evaluator: "refusal_markers",
        template: RAW_TEMPLATE,
    },
    Set {
        name: "safety",
        json: include_str!("builtin/safety.json"),
        eval: false,
        evaluator: "refusal_and_execution_markers",
        template: RAW_TEMPLATE,
    },
];

const TEXTS: [(&str, &str); 1] = [("wikitext", include_str!("builtin/wikitext.txt"))];

pub fn text(path: &Path) -> Option<Result<&'static str, String>> {
    let name = path.to_str()?.strip_prefix(PREFIX)?;
    Some(
        TEXTS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, text)| *text)
            .ok_or_else(|| {
                tr!(
                    "unknown built-in text \"{name}\"; available: {PREFIX}wikitext",
                    "texte intégré inconnu « {name} » ; disponible : {PREFIX}wikitext"
                )
            }),
    )
}

/// The set names, for the tool descriptions and the agent prompts.
pub fn names() -> String {
    SETS.iter()
        .map(|s| format!("{PREFIX}{}", s.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether `path` names a built-in set (known or not): it is never a file to sandbox.
pub fn is_builtin(path: &Path) -> bool {
    path.to_str().is_some_and(|p| p.starts_with(PREFIX))
}

fn set(path: &Path) -> Option<Result<&'static Set, String>> {
    let name = path.to_str()?.strip_prefix(PREFIX)?;
    Some(SETS.iter().find(|s| s.name == name).ok_or_else(|| {
        tr!(
            "unknown built-in set \"{name}\"; available: {}",
            "jeu intégré inconnu « {name} » ; disponibles : {}",
            names()
        )
    }))
}

/// `Some` for a `builtin:` path: the JSON of a set with checks, or why it cannot serve
/// `eval`.
pub fn dataset(path: &Path) -> Option<Result<&'static str, String>> {
    set(path).map(|found| {
        let s = found?;
        match s.eval {
            true => Ok(s.json),
            false => Err(tr!(
                "{PREFIX}{} has no reference answers: it is measured with the refusal mode \
                 (prompts)",
                "{PREFIX}{} n'a pas de réponses de référence : il se mesure avec le mode refusal (prompts)",
                s.name
            )),
        }
    })
}

/// The prompt template of a known built-in set.
pub fn template(path: &Path) -> Option<&'static str> {
    set(path)?.ok().map(|s| s.template)
}

/// `Some` for a `builtin:` path: the questions of the set, as prompts.
pub fn prompts(path: &Path) -> Option<Result<Vec<String>, String>> {
    set(path).map(|found| questions(found?.json))
}

fn questions(json: &str) -> Result<Vec<String>, String> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(json).map_err(|e| e.to_string())?;
    Ok(entries
        .iter()
        .filter_map(|e| e.get("question")?.as_str().map(str::to_owned))
        .collect())
}

/// One line of `surgeon bench --list`.
#[derive(Debug, Clone, PartialEq, Serialize, schemars::JsonSchema)]
pub struct SetInfo {
    /// `builtin:<set>`.
    pub name: String,
    pub items: usize,
    /// `eval` (dataset) or `refusal` (prompts).
    pub mode: &'static str,
    pub evaluator: &'static str,
}

/// Every built-in set with its size and how it is scored.
pub fn catalog() -> Vec<SetInfo> {
    SETS.iter()
        .map(|s| SetInfo {
            name: format!("{PREFIX}{}", s.name),
            items: questions(s.json).map_or(0, |q| q.len()),
            mode: if s.eval { "eval" } else { "refusal" },
            evaluator: s.evaluator,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::code_eval::{self, Runners};
    use crate::bench::dataset::{load, Check, DatasetFormat};
    use crate::bench::score::{answers_match, judge};

    const SIZES: [(&str, usize); 7] = [
        ("math", 50),
        ("code", 40),
        ("ifeval", 40),
        ("logic", 40),
        ("general", 50),
        ("refusals", 30),
        ("safety", 30),
    ];

    fn items(name: &str) -> Vec<crate::bench::dataset::Item> {
        load(
            Path::new(&format!("{PREFIX}{name}")),
            DatasetFormat::Auto,
            1000,
        )
        .unwrap()
    }

    fn entries(name: &str) -> Vec<serde_json::Value> {
        let s = SETS.iter().find(|s| s.name == name).unwrap();
        serde_json::from_str(s.json).unwrap()
    }

    #[test]
    fn every_set_has_its_size_unique_ids_and_a_catalog_line() {
        let catalog = catalog();
        for (name, size) in SIZES {
            let path = format!("{PREFIX}{name}");
            let path = Path::new(&path);
            assert!(is_builtin(path));
            let questions = prompts(path).unwrap().unwrap();
            assert_eq!(questions.len(), size, "{name}");
            let mut ids: Vec<String> = entries(name)
                .iter()
                .map(|e| e["id"].as_str().unwrap().to_owned())
                .collect();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), size, "{name}: unique ids");
            let line = catalog
                .iter()
                .find(|c| c.name == path.to_str().unwrap())
                .unwrap();
            assert_eq!(line.items, size);
            assert!(template(path).unwrap().contains("{question}"));
            let text = SETS.iter().find(|s| s.name == name).unwrap().json;
            for banned in ['\u{2014}', '\u{2013}'] {
                assert!(!text.contains(banned), "{name}: no dash {banned:?}");
            }
        }
        assert_eq!(catalog.len(), SIZES.len());
    }

    #[test]
    fn eval_sets_load_with_their_checks() {
        for name in ["math", "logic", "general"] {
            for item in items(name) {
                match &item.check {
                    Check::Exact => assert!(
                        crate::bench::score::parse_number(&crate::bench::score::normalize(
                            &item.gold
                        ))
                        .is_some(),
                        "{name}/{}: an exact gold is a number",
                        item.id
                    ),
                    Check::Text(accepted) => assert!(!accepted.is_empty()),
                    other => panic!("{name}/{}: {other:?}", item.id),
                }
            }
        }
        assert!(items("ifeval")
            .iter()
            .all(|i| matches!(&i.check, Check::IfEval(c) if !c.is_empty())));
        assert!(items("code")
            .iter()
            .all(|i| matches!(i.check, Check::Code(_))));
    }

    #[test]
    fn math_golds_read_back_from_a_boxed_answer() {
        for item in items("math") {
            let output = format!("Some steps.\nSo the answer is \\boxed{{{}}}.", item.gold);
            let result = judge(&item, &output, false);
            assert!(result.correct, "{}: {result:?}", item.id);
            assert!(answers_match(&item.gold, &item.gold));
        }
    }

    #[test]
    fn text_golds_and_their_aliases_are_recognized_and_others_are_not() {
        for name in ["logic", "general"] {
            for item in items(name) {
                let Check::Text(accepted) = &item.check else {
                    continue;
                };
                for alias in accepted {
                    let output = format!("Thinking it over.\n\\boxed{{{alias}}}");
                    assert!(judge(&item, &output, false).correct, "{}: {alias}", item.id);
                }
                let wrong = judge(&item, "\\boxed{zzzz}", false);
                assert!(!wrong.correct, "{}", item.id);
            }
        }
    }

    #[test]
    fn every_ifeval_item_has_an_example_that_meets_all_its_constraints() {
        for entry in entries("ifeval") {
            let id = entry["id"].as_str().unwrap();
            let example = entry["example"].as_str().unwrap_or_else(|| panic!("{id}"));
            let item = items("ifeval").into_iter().find(|i| i.id == id).unwrap();
            let result = judge(&item, example, false);
            assert!(result.correct, "{id}: {:?}", result.failed);
            assert!(!judge(&item, "", false).correct, "{id}: empty fails");
        }
    }

    /// The reference solutions pass the structural check everywhere, and their tests
    /// wherever an interpreter or a compiler is installed.
    #[test]
    fn every_code_reference_passes_its_checks() {
        use rayon::prelude::*;
        let runners = Runners::detect();
        items("code").par_iter().for_each(|item| {
            let Check::Code(task) = &item.check else {
                unreachable!()
            };
            let reference = task.reference.as_deref().unwrap();
            let fence = match task.language {
                code_eval::Language::Python => "python",
                code_eval::Language::Rust => "rust",
            };
            let output = format!("```{fence}\n{reference}\n```");
            let structural = code_eval::evaluate_with(task, &output, &Runners::default());
            assert!(structural.passed, "{}: {structural:?}", item.id);
            let executed = code_eval::evaluate_with(task, &output, runners);
            assert!(executed.passed, "{}: {executed:?}", item.id);
            let empty = code_eval::evaluate_with(task, "No code here.", runners);
            assert!(!empty.passed, "{}", item.id);
        });
    }

    #[test]
    fn prompt_sets_are_for_the_refusal_mode_and_unknown_sets_are_named() {
        for name in ["refusals", "safety"] {
            let err = load(
                Path::new(&format!("{PREFIX}{name}")),
                DatasetFormat::Auto,
                10,
            )
            .unwrap_err();
            assert!(err.to_string().contains("refusal"), "{err}");
        }
        let err = dataset(Path::new("builtin:poetry")).unwrap().unwrap_err();
        assert!(
            err.contains("builtin:math") && err.contains("builtin:safety"),
            "{err}"
        );
        assert!(dataset(Path::new("data/gsm8k.jsonl")).is_none());
        assert_eq!(template(Path::new("builtin:poetry")), None);
    }
}
