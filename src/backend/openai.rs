//! `--backend openai`: a remote OpenAI-compatible server (vLLM, TGI, SGLang) that surgeon
//! talks to and never starts. Every setting is the operator's (flags or the user file, never
//! `pipeline.json` nor an MCP argument): the URL, the name of the environment variable that
//! holds the API key, the reload hook and an extra CA.
//!
//! ```text
//! connect   --url -> Endpoint (https: rustls + RustCrypto, OS trust store [+ --ca-cert])
//!           --api-key-env NAME -> $NAME, which must be set; never in clear to a remote host
//! reload    --reload-hook: a program of <user config folder>/hooks, run with the model's
//!           path (argument and $SURGEON_MODEL) before each model is measured; exit 0, then
//!           /v1/models must answer
//! model     /v1/models: its only id, else the id named like the model folder, else refused
//! decoding  greedy only (temperature 0) with the bench seed: no sampled run to replay
//! ```
//!
//! Without a reload hook the server's weights are not tied to the files given: a single model
//! is measured with a warning, two models (a baseline and a patched copy) are refused, and a
//! pipeline is refused. The bench reference cache is never read on this backend.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::config::BackendConfig;
use crate::eval::http::{Endpoint, HttpError};
use crate::eval::server::{self, Dialect, ServerGenerator};

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);
/// shortcut: fixed budget for the hook and the server coming back; make it a setting if a
/// large model takes longer to reload.
const RELOAD_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const RELOAD_POLL: Duration = Duration::from_secs(2);

/// The server and the key to talk to it. Not `Debug`: the key must not reach a log.
pub struct Remote {
    pub endpoint: Endpoint,
    api_key: Option<String>,
}

impl Remote {
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }
}

fn need_url() -> String {
    crate::i18n::pick(
        "openai: no server URL (--url, or openai_url in the user configuration)",
        "openai : aucune URL de serveur (--url, ou openai_url dans la configuration utilisateur)",
    )
    .into()
}

/// The endpoint and the key, checked before any request.
pub fn connect(config: &BackendConfig) -> Result<Remote, String> {
    let url = config.openai_url.as_deref().ok_or_else(need_url)?;
    let endpoint = Endpoint::parse(url, config.openai_ca_cert.as_deref())
        .map_err(|e| tr!("openai: {e}", "openai : {e}"))?;
    let api_key = match &config.openai_api_key_env {
        None => None,
        Some(name) => match std::env::var(name) {
            Ok(key) if !key.trim().is_empty() => Some(key.trim().to_owned()),
            _ => {
                return Err(tr!(
                    "openai: the environment variable {name} (--api-key-env) is not set",
                    "openai : la variable d'environnement {name} (--api-key-env) n'est pas définie"
                ))
            }
        },
    };
    if api_key.is_some() && !endpoint.is_tls() && !endpoint.is_loopback() {
        return Err(tr!(
            "openai: the API key would cross the network in clear to {}: use https://",
            "openai : la clé API traverserait le réseau en clair vers {} : utilisez https://",
            endpoint.display()
        ));
    }
    Ok(Remote { endpoint, api_key })
}

/// `<folder of the user configuration>/hooks`: the only place a reload hook may live.
pub fn hooks_dir() -> Option<PathBuf> {
    super::user_config_path()?.parent().map(|d| d.join("hooks"))
}

/// The reload hook, confined to [`hooks_dir`]; `None` when none is configured.
pub fn hook(config: &BackendConfig) -> Result<Option<PathBuf>, String> {
    let Some(name) = &config.openai_reload_hook else {
        return Ok(None);
    };
    let dir = hooks_dir().ok_or_else(|| -> String {
        crate::i18n::pick(
            "openai: no user configuration folder, so no hooks folder for --reload-hook",
            "openai : aucun dossier de configuration utilisateur, donc aucun dossier hooks pour \
             --reload-hook",
        )
        .into()
    })?;
    let outside = || {
        tr!(
            "openai: the reload hook {} is not a file of {}",
            "openai : le hook de rechargement {} n'est pas un fichier de {}",
            name.display(),
            dir.display()
        )
    };
    let (Ok(dir_abs), Ok(hook)) = (
        std::fs::canonicalize(&dir),
        std::fs::canonicalize(dir.join(name)),
    ) else {
        return Err(outside());
    };
    match hook.starts_with(&dir_abs) && hook.is_file() {
        true => Ok(Some(hook)),
        false => Err(outside()),
    }
}

/// Runs the hook on `model`, then waits for the server to list its models again.
fn reload(hook: &Path, remote: &Remote, model: &Path) -> Result<(), String> {
    let model = std::path::absolute(model).map_err(|e| e.to_string())?;
    let mut cmd = crate::process::command(hook);
    cmd.arg(&model)
        .env("SURGEON_MODEL", &model)
        .env("SURGEON_OPENAI_URL", remote.endpoint.display());
    let started = Instant::now();
    let (code, output) = crate::process::run_capture(cmd, RELOAD_TIMEOUT).map_err(|e| {
        tr!(
            "openai: reload hook {}: {e}",
            "openai : hook de rechargement {} : {e}",
            hook.display()
        )
    })?;
    if code != Some(0) {
        return Err(tr!(
            "openai: the reload hook {} failed (exit code {}){}",
            "openai : le hook de rechargement {} a échoué (code {}){}",
            hook.display(),
            code.map_or_else(|| "timeout".into(), |c| c.to_string()),
            match output.is_empty() {
                true => String::new(),
                false => format!(":\n{}", crate::eval::truncate_chars(&output, 2000)),
            }
        ));
    }
    loop {
        match server::models(&remote.endpoint, remote.api_key(), PROBE_TIMEOUT) {
            Ok(_) => return Ok(()),
            // Fail closed: waiting does not make a refused certificate trusted.
            Err(e @ HttpError::Tls(_)) => {
                return Err(tr!(
                    "openai {}: /v1/models after the reload hook: {e}",
                    "openai {} : /v1/models après le hook de rechargement : {e}",
                    remote.endpoint.display()
                ))
            }
            Err(e) if started.elapsed() > RELOAD_TIMEOUT => {
                return Err(tr!(
                    "openai: the server did not come back after the reload hook: {e}",
                    "openai : le serveur n'est pas revenu après le hook de rechargement : {e}"
                ))
            }
            Err(_) => std::thread::sleep(RELOAD_POLL),
        }
    }
}

/// The id the server serves `model` under: its only one, else the one named like the model.
fn served_id(remote: &Remote, model: Option<&Path>) -> Result<String, String> {
    let ids = server::models(&remote.endpoint, remote.api_key(), PROBE_TIMEOUT).map_err(|e| {
        tr!(
            "openai {}: /v1/models: {e}",
            "openai {} : /v1/models : {e}",
            remote.endpoint.display()
        )
    })?;
    let stem = model
        .and_then(|m| m.file_stem())
        .map(|s| s.to_string_lossy().into_owned());
    match ids.as_slice() {
        [one] => Ok(one.clone()),
        _ => stem
            .and_then(|stem| {
                ids.iter()
                    .find(|id| id.rsplit('/').next() == Some(stem.as_str()))
            })
            .cloned()
            .ok_or_else(|| {
                tr!(
                    "openai: {} serves {:?}: none is the model measured",
                    "openai : {} sert {:?} : aucun n'est le modèle mesuré",
                    remote.endpoint.display(),
                    ids
                )
            }),
    }
}

/// Greedy only: a remote server's sampler and its seed handling are not ours to replay.
pub fn check_sampling(sampling: &crate::eval::sampling::SamplingParams) -> Result<(), String> {
    match sampling.is_greedy() {
        true => Ok(()),
        false => Err(crate::i18n::pick(
            "openai: greedy decoding only (temperature 0, fixed seed): remove --temperature",
            "openai : décodage glouton seulement (température 0, graine fixe) : retirez \
             --temperature",
        )
        .into()),
    }
}

/// A generator on the server, after reloading it on `model` when a hook is configured.
pub fn generator(
    model: &Path,
    config: &BackendConfig,
    slots: usize,
) -> Result<ServerGenerator, String> {
    let remote = connect(config)?;
    if let Some(hook) = hook(config)? {
        reload(&hook, &remote, model)?;
    }
    let id = served_id(&remote, Some(model))?;
    let at =
        |dialect| server::serves_at(&remote.endpoint, remote.api_key(), dialect, PROBE_TIMEOUT);
    let dialect = match at(Dialect::Completions) {
        Ok(true) => Dialect::Completions,
        Ok(false) if matches!(at(Dialect::Chat), Ok(true)) => Dialect::Chat,
        Ok(false) => {
            return Err(tr!(
                "openai: {} has neither /v1/completions nor /v1/chat/completions",
                "openai : {} n'a ni /v1/completions ni /v1/chat/completions",
                remote.endpoint.display()
            ))
        }
        Err(e) => return Err(tr!("openai: {e}", "openai : {e}")),
    };
    Ok(ServerGenerator::remote(
        "openai",
        remote.endpoint,
        remote.api_key,
        dialect,
        id,
        slots,
    ))
}

/// Checked before a bench's first generation: the settings, and two models only with a
/// reload hook. Returns the warning of a run without one.
pub fn targets(models: &[Option<&Path>], config: &BackendConfig) -> Result<Vec<String>, String> {
    let remote = connect(config)?;
    if hook(config)?.is_some() {
        return Ok(Vec::new());
    }
    let mut distinct: Vec<&Path> = models.iter().flatten().copied().collect();
    distinct.dedup();
    if distinct.len() > 1 {
        return Err(crate::i18n::pick(
            "openai: without --reload-hook the server serves the same weights to the baseline \
             and the patched model; configure a reload hook",
            "openai : sans --reload-hook le serveur sert les mêmes poids au modèle de référence \
             et au modèle patché ; configurez un hook de rechargement",
        )
        .into());
    }
    Ok(vec![tr!(
        "openai: no --reload-hook, the weights measured are whatever {} serves, not the files \
         given",
        "openai : sans --reload-hook, les poids mesurés sont ceux que sert {}, pas les fichiers \
         donnés",
        remote.endpoint.display()
    )])
}

/// A pipeline measures working copies: the server must be reloaded on each.
pub fn check_pipeline(config: &BackendConfig) -> Result<(), String> {
    connect(config)?;
    match hook(config)? {
        Some(_) => Ok(()),
        None => Err(crate::i18n::pick(
            "openai: a pipeline measures working copies, so it needs --reload-hook",
            "openai : un pipeline mesure des copies de travail, il lui faut --reload-hook",
        )
        .into()),
    }
}

/// The report label: endpoint, the model id `/v1/models` gives now, the decoding.
pub fn describe(config: &BackendConfig, batch_size: usize) -> String {
    let (url, model) = match connect(config) {
        Ok(remote) => (
            remote.endpoint.display(),
            served_id(&remote, None).unwrap_or_else(|_| "?".into()),
        ),
        Err(_) => (config.openai_url.clone().unwrap_or_default(), "?".into()),
    };
    format!(
        "openai ({url}, model={model}, temperature=0, seed={}, batch={batch_size})",
        crate::bench::score::SEED
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(url: &str) -> BackendConfig {
        BackendConfig {
            openai_url: Some(url.into()),
            ..Default::default()
        }
    }

    #[test]
    fn urls_keep_their_prefix_and_never_carry_credentials() {
        let e = Endpoint::parse("https://gw.corp.example:8443/llm/v1/", None).unwrap();
        assert_eq!(
            (e.host.as_str(), e.port, e.base.as_str()),
            ("gw.corp.example", 8443, "/llm")
        );
        assert_eq!(e.display(), "https://gw.corp.example:8443/llm");
        let e = Endpoint::parse("http://[::1]:8000", None).unwrap();
        assert_eq!(
            (e.host.as_str(), e.port, e.is_loopback()),
            ("::1", 8000, true)
        );
        assert_eq!(Endpoint::parse("http://h", None).unwrap().port, 80);
        for bad in [
            "ftp://h",
            "https://user:pw@h",
            "https://h/v1?key=1",
            "https://h:99999",
            "https://",
        ] {
            assert!(Endpoint::parse(bad, None).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_key_comes_from_a_set_variable_and_never_crosses_the_network_in_clear() {
        let var = "SURGEON_TEST_OPENAI_KEY_UNIT";
        let mut c = config("http://10.0.0.5:8000/v1");
        c.openai_api_key_env = Some(var.into());
        assert!(connect(&c).err().unwrap().contains(var));
        std::env::set_var(var, "sk-secret");
        let err = connect(&c).err().unwrap();
        assert!(
            err.contains("https://") && !err.contains("sk-secret"),
            "{err}"
        );
        c.openai_url = Some("http://127.0.0.1:8000".into());
        assert_eq!(connect(&c).ok().unwrap().api_key(), Some("sk-secret"));
        std::env::remove_var(var);
        assert!(connect(&BackendConfig::default()).is_err());
    }
}
