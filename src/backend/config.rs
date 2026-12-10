//! The backend settings, in layers, and the persistent user file they can come from.
//!
//! ```text
//! command line flag  >  pipeline.json "backend"  >  user config.toml  >  built-in default
//! ```
//!
//! The user file is a flat TOML subset (`key = "string"` or `key = 123`, `#` comments),
//! read and written here without a TOML crate. It lives in `%APPDATA%\weight-surgeon` on
//! Windows and `$XDG_CONFIG_HOME` (else `~/.config`) elsewhere. A GUI reads and writes the
//! same file, or the same struct as JSON.

use std::path::{Path, PathBuf};

use clap::ValueEnum;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::bench::score::Backend;

/// When set (and not `0`), the default location of the user file is ignored: the test
/// harness sets it so that no test depends on the machine's own configuration.
pub const NO_USER_CONFIG_ENV: &str = "WEIGHT_SURGEON_NO_USER_CONFIG";
/// A user file at this exact path, whatever the platform (GUI, scripts, tests).
pub const CONFIG_PATH_ENV: &str = "WEIGHT_SURGEON_CONFIG";

/// Which engine generates, and how. Every field is optional: a layer only says what it
/// knows, [`resolve`] stacks the layers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BackendConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "auto (the machine's GPU engine, native only without a GPU), native \
         (CPU, pure Rust), mistralrs (mistral.rs: SafeTensors directly, GPU depending on the \
         build), hipfire (AMD HIP) or openai (a remote OpenAI-compatible server)."
    )]
    pub backend: Option<Backend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(description = "GPU servers: concurrent requests (slots, --max-seqs).")]
    pub batch_size: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(description = "mistral.rs folder (mistralrs-server or mistralrs).")]
    pub mistralrs_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "mistral.rs binary (takes precedence over mistralrs_dir and the \
     PATH)."
    )]
    pub mistralrs_bin: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "mistral.rs built into surgeon (ROCm build): in-situ quantization at \
         load, a mistral.rs --isq value such as q4k or q8_0; absent, the checkpoint's own \
         dtype. Refused when mistral.rs runs as a separate binary."
    )]
    pub mistralrs_isq: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(description = "Binaire hipfire.")]
    pub hipfire_bin: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "hipfire daemon already running, on loopback: http://127.0.0.1:<port>."
    )]
    pub hipfire_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(description = "Models folder: surgeon-gui gives it read-only to its agents.")]
    pub models_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "hipfire: auto (default) requantizes, before a bench or a pipeline, a \
         SafeTensors folder without a ws-<folder>-<sha8> alias for its current weights; off \
         refuses a working copy."
    )]
    pub hipfire_requantize: Option<Requantize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "openai: base URL of the OpenAI-compatible server (vLLM, TGI, SGLang), \
         http(s)://host:port[/prefix][/v1]. Operator setting: refused in pipeline.json."
    )]
    pub openai_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "openai: name of the environment variable that holds the API key (the \
         key itself is never written anywhere). Operator setting: refused in pipeline.json."
    )]
    pub openai_api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "openai: program in the hooks folder of the user configuration, run with \
         the model path before each model is measured so that the server serves it. Operator \
         setting: refused in pipeline.json."
    )]
    pub openai_reload_hook: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "openai: PEM file of extra root certificates (private CA), trusted on top \
         of the system's. Operator setting: refused in pipeline.json."
    )]
    pub openai_ca_cert: Option<PathBuf>,
}

/// What a hipfire bench does with a SafeTensors folder that has no alias for its current
/// weights. Absent means `Auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Requantize {
    /// Refused, unless `--allow-stale-hipfire`.
    Off,
    /// Requantized and registered under its alias, then measured.
    Auto,
}

impl BackendConfig {
    /// `self` where it says something, `base` elsewhere.
    pub fn over(self, base: Self) -> Self {
        Self {
            backend: self.backend.or(base.backend),
            batch_size: self.batch_size.or(base.batch_size),
            mistralrs_dir: self.mistralrs_dir.or(base.mistralrs_dir),
            mistralrs_bin: self.mistralrs_bin.or(base.mistralrs_bin),
            mistralrs_isq: self.mistralrs_isq.or(base.mistralrs_isq),
            hipfire_bin: self.hipfire_bin.or(base.hipfire_bin),
            hipfire_url: self.hipfire_url.or(base.hipfire_url),
            models_dir: self.models_dir.or(base.models_dir),
            hipfire_requantize: self.hipfire_requantize.or(base.hipfire_requantize),
            openai_url: self.openai_url.or(base.openai_url),
            openai_api_key_env: self.openai_api_key_env.or(base.openai_api_key_env),
            openai_reload_hook: self.openai_reload_hook.or(base.openai_reload_hook),
            openai_ca_cert: self.openai_ca_cert.or(base.openai_ca_cert),
        }
    }

    /// What a pipeline job records: `None` for the CPU backend, so that a job written before
    /// backends existed still binds to the same configuration.
    pub fn for_job(self) -> Option<Self> {
        (self.backend.unwrap_or(Backend::Native) != Backend::Native).then_some(self)
    }

    /// The reverse of [`Self::for_job`]: what a job's `backend` stands for, `None` being the
    /// native engine (never `auto`, which a job never records).
    pub fn of_job(job: Option<&Self>) -> Self {
        job.cloned().unwrap_or(Self {
            backend: Some(Backend::Native),
            ..Default::default()
        })
    }
}

/// `top` (flags, pipeline.json) over the user file `user`. The GPU knob of the user file
/// (`batch_size`) only applies when the resulting backend is a GPU one: it must not change
/// how the native engine batches.
pub fn resolve(top: BackendConfig, user: &BackendConfig) -> BackendConfig {
    let backend = top.backend.or(user.backend);
    let gpu = matches!(
        backend,
        Some(Backend::Hipfire | Backend::MistralRs | Backend::OpenAi)
    );
    let user = BackendConfig {
        batch_size: user.batch_size.filter(|_| gpu),
        ..user.clone()
    };
    top.over(user)
}

// ------------------------------------------------------------------ user file

/// Clears the machine's engine folders from the unit-test process, once: clap reads them as
/// flag defaults (`env = "MISTRALRS_DIR"`), and no test may depend on the developer's own.
/// No test sets them, so the removal races with nothing.
#[cfg(test)]
pub(crate) fn clear_machine_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        std::env::remove_var(super::mistralrs::DIR_ENV);
    });
}

/// Where the user file is: `$WEIGHT_SURGEON_CONFIG`, else the platform's config folder
/// (`None` when disabled by [`NO_USER_CONFIG_ENV`] or when no home folder is known).
pub fn user_config_path() -> Option<PathBuf> {
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(path) = env(CONFIG_PATH_ENV) {
        return Some(PathBuf::from(path));
    }
    if env(NO_USER_CONFIG_ENV).is_some_and(|v| v != "0") {
        return None;
    }
    let base = match cfg!(windows) {
        true => env("APPDATA").map(PathBuf::from),
        false => env("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".config"))),
    };
    base.map(|b| b.join("weight-surgeon").join("config.toml"))
}

/// The user's configuration: empty when there is none (or it is disabled).
pub fn load_user_config() -> Result<BackendConfig, String> {
    match user_config_path() {
        Some(path) => load_from(&path),
        None => Ok(BackendConfig::default()),
    }
}

/// The configured models folder, when it exists: a missing read root would stop the server.
pub fn models_dir() -> Option<PathBuf> {
    load_user_config()
        .ok()?
        .models_dir
        .filter(|dir| dir.is_dir())
}

/// A user file; absent, it is the empty configuration.
pub fn load_from(path: &Path) -> Result<BackendConfig, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_toml(&text).map_err(|e| tr!("{}: {e}", "{} : {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BackendConfig::default()),
        Err(e) => Err(tr!("{}: {e}", "{} : {e}", path.display())),
    }
}

/// Writes the user file, creating its folder.
pub fn save_to(path: &Path, config: &BackendConfig) -> Result<(), String> {
    let fail = |e: std::io::Error| tr!("{}: {e}", "{} : {e}", path.display());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(fail)?;
    }
    std::fs::write(path, to_toml(config)).map_err(fail)
}

enum Value {
    Text(String),
    Number(u64),
}

/// `"..."` (escapes \\ \" \n \t) or `'...'` (verbatim), then an optional `# comment`; else a
/// bare unsigned integer.
fn parse_value(raw: &str) -> Result<Value, String> {
    let raw = raw.trim();
    let Some(quote) = raw.chars().next().filter(|c| matches!(c, '"' | '\'')) else {
        let digits = raw.split('#').next().unwrap_or_default().trim();
        return digits.parse().map(Value::Number).map_err(|_| {
            tr!(
                "value \"{raw}\": quoted text or integer expected",
                "valeur « {raw} » : texte entre guillemets ou entier attendu"
            )
        });
    };
    let mut text = String::new();
    let mut chars = raw[1..].chars();
    while let Some(c) = chars.next() {
        match (c, quote) {
            (c, q) if c == q => {
                let rest = chars.as_str().trim();
                return match rest.is_empty() || rest.starts_with('#') {
                    true => Ok(Value::Text(text)),
                    false => Err(tr!(
                        "text after the value: \"{rest}\"",
                        "texte après la valeur : « {rest} »"
                    )),
                };
            }
            ('\\', '"') => text.push(match chars.next() {
                Some('n') => '\n',
                Some('t') => '\t',
                Some(e @ ('\\' | '"')) => e,
                other => {
                    return Err(tr!(
                        "unknown escape \\{}",
                        "échappement \\{} inconnu",
                        other.unwrap_or(' ')
                    ))
                }
            }),
            (c, _) => text.push(c),
        }
    }
    Err(crate::i18n::pick("closing quote missing", "guillemet fermant absent").into())
}

pub fn parse_toml(text: &str) -> Result<BackendConfig, String> {
    let mut config = BackendConfig::default();
    for (index, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |e: String| tr!("line {}: {e}", "ligne {} : {e}", index + 1);
        let (key, value) = line.split_once('=').ok_or_else(|| {
            at(crate::i18n::pick("\"key = value\" expected", "« clé = valeur » attendu").into())
        })?;
        let value = parse_value(value).map_err(at)?;
        let text = |v: Value| match v {
            Value::Text(t) => Ok(t),
            Value::Number(_) => Err(at(tr!(
                "{} expects a text",
                "{} attend un texte",
                key.trim()
            ))),
        };
        let number = |v: Value| match v {
            Value::Number(n) => Ok(n),
            Value::Text(_) => Err(at(tr!(
                "{} expects an integer",
                "{} attend un entier",
                key.trim()
            ))),
        };
        match key.trim() {
            "default_backend" | "backend" => {
                let name = text(value)?;
                config.backend = Some(Backend::from_str(&name, true).map_err(|_| {
                    at(tr!(
                        "unknown backend \"{name}\" (auto, native, mistralrs, hipfire or \
                         openai; the llama.cpp backends were removed)",
                        "backend « {name} » inconnu (auto, native, mistralrs, hipfire ou \
                         openai ; les backends llama.cpp ont été retirés)"
                    ))
                })?);
            }
            removed @ ("llama_cpp_dir" | "gpu_layers" | "gguf_dtype") => {
                return Err(at(tr!(
                    "{removed}: llama.cpp support was removed, delete this line",
                    "{removed} : la prise en charge de llama.cpp a été retirée, supprimez \
                     cette ligne"
                )))
            }
            "hipfire_requantize" => {
                let name = text(value)?;
                config.hipfire_requantize =
                    Some(Requantize::from_str(&name, true).map_err(|_| {
                        at(tr!(
                            "hipfire_requantize \"{name}\": auto or off",
                            "hipfire_requantize « {name} » : auto ou off"
                        ))
                    })?);
            }
            "mistralrs_dir" => config.mistralrs_dir = Some(text(value)?.into()),
            "mistralrs_bin" => config.mistralrs_bin = Some(text(value)?.into()),
            "mistralrs_isq" => config.mistralrs_isq = Some(text(value)?),
            "hipfire_bin" => config.hipfire_bin = Some(text(value)?.into()),
            "models_dir" => config.models_dir = Some(text(value)?.into()),
            "hipfire_url" => config.hipfire_url = Some(text(value)?),
            "openai_url" => config.openai_url = Some(text(value)?),
            "openai_api_key_env" => config.openai_api_key_env = Some(text(value)?),
            "openai_reload_hook" => config.openai_reload_hook = Some(text(value)?.into()),
            "openai_ca_cert" => config.openai_ca_cert = Some(text(value)?.into()),
            "batch_size" => {
                config.batch_size = Some(usize::try_from(number(value)?).map_err(|_| {
                    at(crate::i18n::pick("batch_size too large", "batch_size trop grand").into())
                })?)
            }
            other => {
                return Err(at(tr!(
                    "unknown key \"{other}\"",
                    "clé inconnue « {other} »"
                )))
            }
        }
    }
    Ok(config)
}

fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

pub fn to_toml(config: &BackendConfig) -> String {
    let mut out =
        String::from("# weight-surgeon: inference backend (see `surgeon backend show`)\n");
    let mut put = |key: &str, value: String| out.push_str(&format!("{key} = {value}\n"));
    if let Some(b) = config.backend {
        put("default_backend", quoted(b.label()));
    }
    for (key, path) in [
        ("mistralrs_dir", &config.mistralrs_dir),
        ("mistralrs_bin", &config.mistralrs_bin),
        ("hipfire_bin", &config.hipfire_bin),
        ("models_dir", &config.models_dir),
        ("openai_reload_hook", &config.openai_reload_hook),
        ("openai_ca_cert", &config.openai_ca_cert),
    ] {
        if let Some(path) = path {
            put(key, quoted(&path.to_string_lossy()));
        }
    }
    for (key, text) in [
        ("mistralrs_isq", &config.mistralrs_isq),
        ("hipfire_url", &config.hipfire_url),
        ("openai_url", &config.openai_url),
        ("openai_api_key_env", &config.openai_api_key_env),
    ] {
        if let Some(text) = text {
            put(key, quoted(text));
        }
    }
    if let Some(n) = config.batch_size {
        put("batch_size", n.to_string());
    }
    if let Some(r) = config.hipfire_requantize {
        put(
            "hipfire_requantize",
            quoted(&format!("{r:?}").to_lowercase()),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> BackendConfig {
        BackendConfig {
            backend: Some(Backend::MistralRs),
            batch_size: Some(6),
            mistralrs_dir: Some(r"C:\tools\mistral.rs".into()),
            mistralrs_bin: Some(r"C:\tools\mistral.rs\mistralrs-server.exe".into()),
            mistralrs_isq: Some("q4k".into()),
            hipfire_bin: Some("/opt/hipfire/hipfire".into()),
            hipfire_url: Some("http://127.0.0.1:11435".into()),
            models_dir: Some(r"C:\models".into()),
            hipfire_requantize: Some(Requantize::Auto),
            openai_url: Some("https://vllm.corp.example/v1".into()),
            openai_api_key_env: Some("VLLM_API_KEY".into()),
            openai_reload_hook: Some("reload-vllm.sh".into()),
            openai_ca_cert: Some(r"C:\certs\corp-root.pem".into()),
        }
    }

    #[test]
    fn toml_round_trip_keeps_windows_paths() {
        let text = to_toml(&full());
        assert!(text.contains(r#"mistralrs_dir = "C:\\tools\\mistral.rs""#));
        assert_eq!(parse_toml(&text).unwrap(), full());
    }

    #[test]
    fn json_round_trip_for_a_gui() {
        let json = serde_json::to_string(&full()).unwrap();
        assert!(json.contains(r#""backend":"mistralrs""#), "{json}");
        assert_eq!(
            serde_json::from_str::<BackendConfig>(&json).unwrap(),
            full()
        );
        // Unset fields are absent, and an unknown one is an error.
        assert_eq!(
            serde_json::to_string(&BackendConfig::default()).unwrap(),
            "{}"
        );
        assert!(serde_json::from_str::<BackendConfig>(r#"{"backnd":"native"}"#).is_err());
    }

    #[test]
    fn the_backends_parse_from_a_file_and_json() {
        for (name, backend) in [
            ("auto", Backend::Auto),
            ("native", Backend::Native),
            ("mistralrs", Backend::MistralRs),
            ("hipfire", Backend::Hipfire),
            ("openai", Backend::OpenAi),
        ] {
            let cfg = parse_toml(&format!("default_backend = \"{name}\"")).unwrap();
            assert_eq!(cfg.backend, Some(backend));
            assert_eq!(backend.label(), name);
            assert_eq!(serde_json::to_value(backend).unwrap(), name);
        }
    }

    #[test]
    fn the_gpu_knobs_of_the_file_apply_to_mistralrs() {
        let top = BackendConfig {
            backend: Some(Backend::MistralRs),
            ..Default::default()
        };
        let eff = resolve(top, &full());
        assert_eq!(eff.batch_size, Some(6));
        assert_eq!(eff.mistralrs_bin, full().mistralrs_bin);
    }

    #[test]
    fn toml_subset_comments_literals_and_errors() {
        let cfg = parse_toml(
            "\u{feff}# comment\n\nmistralrs_dir = 'C:\\mistral'   # verbatim\nbatch_size = 6 # slots\n",
        )
        .unwrap();
        assert_eq!(cfg.mistralrs_dir, Some(PathBuf::from(r"C:\mistral")));
        assert_eq!(cfg.batch_size, Some(6));
        for (bad, why) in [
            ("default_backend = \"cuda\"", "unknown backend \"cuda\""),
            (
                "default_backend = \"llama-server\"",
                "llama.cpp backends were removed",
            ),
            (
                "llama_cpp_dir = 'C:\\llama'",
                "llama.cpp support was removed",
            ),
            ("gpu_layers = 99", "delete this line"),
            ("gguf_dtype = \"f32\"", "delete this line"),
            ("batch_size = \"many\"", "expects an integer"),
            ("mistralrs_dir = 3", "expects a text"),
            ("nope = 1", "unknown key"),
            ("hipfire_requantize = \"always\"", "auto or off"),
            ("[section]", "\"key = value\""),
            ("mistralrs_dir = \"open", "closing quote"),
        ] {
            let err = parse_toml(bad).unwrap_err();
            assert!(
                err.starts_with("line 1") && err.contains(why),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn layers_stack_and_gpu_knobs_do_not_leak_into_the_cpu_backend() {
        let user = full();
        let flag = BackendConfig {
            batch_size: Some(10),
            ..Default::default()
        };
        // A flag beats the file; the rest comes from the file.
        let eff = resolve(flag.clone(), &user);
        assert_eq!(
            (eff.backend, eff.batch_size),
            (Some(Backend::MistralRs), Some(10))
        );
        // The user's GPU knob vanishes under an explicit native backend, a flag's stays.
        let native = BackendConfig {
            backend: Some(Backend::Native),
            ..Default::default()
        };
        assert_eq!(resolve(native.clone(), &user).batch_size, None);
        let eff = resolve(
            BackendConfig {
                batch_size: Some(10),
                ..native
            },
            &user,
        );
        assert_eq!(eff.batch_size, Some(10));
        assert_eq!(eff.mistralrs_dir, user.mistralrs_dir);
    }

    #[test]
    fn a_job_records_only_a_gpu_backend() {
        assert_eq!(BackendConfig::default().for_job(), None);
        let native = BackendConfig {
            backend: Some(Backend::Native),
            ..Default::default()
        };
        assert_eq!(native.for_job(), None);
        assert!(full().for_job().is_some());
    }

    #[test]
    fn save_and_load_through_the_file_system() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("config.toml");
        assert_eq!(load_from(&path).unwrap(), BackendConfig::default());
        save_to(&path, &full()).unwrap();
        assert_eq!(load_from(&path).unwrap(), full());
        std::fs::write(&path, "batch_size = x").unwrap();
        assert!(load_from(&path).unwrap_err().contains("config.toml"));
    }
}
