//! The message language, end to end on the real binary: English by default, French with
//! `--lang fr` or `SURGEON_LANG=fr`. JSON keys and error kinds never change with it.

use std::process::Command;

use serde_json::Value;

/// Letters and words only French text has; an English output holds none of them.
fn french_markers(text: &str) -> Vec<String> {
    const ACCENTS: &[char] = &[
        'é', 'è', 'ê', 'à', 'â', 'ù', 'û', 'ç', 'ô', 'î', 'ë', 'ï', 'œ', '«', '»',
    ];
    const WORDS: &[&str] = &[
        "le", "la", "les", "des", "du", "une", "est", "sont", "pas", "aucun", "aucune", "avec",
        "sans", "pour", "dans", "ou", "fichier", "dossier", "erreur", "couche", "couches", "seuil",
        "attendu", "chemin", "lecture", "sortie", "ligne", "oui",
    ];
    let mut found: Vec<String> = text
        .chars()
        .filter(|c| ACCENTS.contains(c))
        .map(String::from)
        .collect();
    found.extend(
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| WORDS.contains(&w.to_lowercase().as_str()))
            .map(str::to_owned),
    );
    found.sort();
    found.dedup();
    found
}

/// `text` without the system's own error texts (`...: <message> (os error 2)`): the OS writes
/// them in its language, which is not the tool's to choose.
fn without_os_errors(text: &str) -> String {
    text.lines()
        .map(|line| match line.find("(os error") {
            Some(at) => line[..line[..at].rfind(": ").unwrap_or(at)].to_owned(),
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// stdout and stderr of `surgeon args`, with `lang` as `SURGEON_LANG` (`None`: unset).
fn surgeon(args: &[&str], lang: Option<&str>) -> (Option<i32>, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_surgeon"));
    cmd.args(args).env_remove("SURGEON_LANG");
    if let Some(lang) = lang {
        cmd.env("SURGEON_LANG", lang);
    }
    let out = cmd.output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    (out.status.code(), text)
}

fn missing() -> String {
    std::env::temp_dir()
        .join("surgeon-i18n-test-no-such-model")
        .display()
        .to_string()
}

#[test]
fn the_detector_sees_french_and_not_english() {
    assert!(french_markers("error: path not found: model").is_empty());
    assert_eq!(
        french_markers("erreur : chemin introuvable"),
        ["chemin", "erreur"]
    );
    assert_eq!(french_markers("modèle"), ["è"]);
    let os = "error: unreadable patch p: Le fichier spécifié est introuvable. (os error 2)";
    assert_eq!(without_os_errors(os), "error: unreadable patch p");
}

#[test]
fn default_outputs_are_english() {
    let missing = missing();
    let cases: Vec<Vec<&str>> = vec![
        vec!["--help"],
        vec!["bench", "--help"],
        vec!["doctor"],
        vec!["bench", "--list"],
        vec!["arch", "list"],
        vec!["check", "--model", &missing],
        vec!["inspect", "--model", &missing],
        vec!["apply", "--model", &missing, "--patch", &missing],
        vec!["restore", "--model", &missing],
        vec!["--json", "check", "--model", &missing],
        vec!["--json", "bench", "--list"],
        vec!["schema", "--kind", "tools"],
        vec!["schema", "--kind", "pipeline"],
    ];
    for args in cases {
        let (code, text) = surgeon(&args, None);
        assert!(code.is_some(), "{args:?}: killed");
        let markers = french_markers(&without_os_errors(&text));
        assert!(
            markers.is_empty(),
            "{args:?}: French {markers:?} in\n{text}"
        );
    }
}

#[test]
fn lang_fr_and_the_environment_switch_messages_to_french() {
    let missing = missing();
    let args = ["check", "--model", &missing];
    let (code_en, english) = surgeon(&args, None);
    assert!(english.contains("error: path not found"), "{english}");

    let flag: Vec<&str> = ["--lang", "fr"].iter().copied().chain(args).collect();
    let (code_flag, flag_text) = surgeon(&flag, None);
    assert!(
        flag_text.contains("erreur : chemin introuvable"),
        "{flag_text}"
    );

    let (code_env, env_text) = surgeon(&args, Some("fr"));
    assert_eq!(env_text, flag_text);
    // Only the words change: the exit code is the same in both languages.
    assert_eq!((code_flag, code_env), (code_en, code_en));

    // The flag beats the environment, as `--lang en` does for a French shell.
    let (_, forced) = surgeon(&["--lang", "en", "check", "--model", &missing], Some("fr"));
    assert_eq!(forced, english);
}

#[test]
fn the_json_envelope_keeps_its_keys_and_kinds_in_french() {
    let missing = missing();
    let envelope = |lang: Option<&str>| -> Value {
        let (_, text) = surgeon(&["--json", "check", "--model", &missing], lang);
        serde_json::from_str(&text).unwrap()
    };
    let (en, fr) = (envelope(None), envelope(Some("fr")));
    assert_eq!(en["error"]["kind"], fr["error"]["kind"]);
    assert_eq!(en["exit_code"], fr["exit_code"]);
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&en), keys(&fr));
    let message = fr["error"]["message"].as_str().unwrap();
    assert!(!french_markers(message).is_empty(), "{message}");
    assert!(french_markers(en["error"]["message"].as_str().unwrap()).is_empty());
}

#[test]
fn french_reaches_the_human_reports_too() {
    let (code, text) = surgeon(&["--lang", "fr", "doctor"], None);
    assert!(code.is_some());
    assert!(!french_markers(&text).is_empty(), "{text}");
}
