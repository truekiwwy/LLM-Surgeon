//! hipfire (<https://github.com/warpfront/hipfire>): a Rust inference engine for AMD GPUs on
//! HIP / ROCm, run as a daemon (`hipfire serve`) that the engine talks to and never starts
//! (the desktop app starts its own, for as long as its window is open).
//!
//! What its README documents (read 2026-11-13): binary `hipfire` (`pull`, `run`, `chat`,
//! `serve`, `bench`, `quantize`...); a daemon on `127.0.0.1:11435` with the OpenAI-style
//! `/v1/chat/completions` and `/v1/models`; models named by tag (`qwen3:8b`...) or made with
//! `hipfire quantize`; Linux with ROCm 6, native Windows and WSL2 "untested on GPU
//! hardware". surgeon allows it on every OS and checks what the daemon answers:
//!
//! ```text
//! hipfire_url (loopback only) | hipfire binary found: 127.0.0.1:11435 | neither: error
//! POST /v1/completions {} -> 404/405 -> POST /v1/chat/completions {} -> 404/405 -> error
//! ```
//!
//! `/v1/completions` keeps the bench's raw prompt. With the chat endpoint only, the turns of
//! the rendered prompt go as messages (`extract::chat_messages`), so hipfire's own template is
//! the only one, and decoding is greedy since no seed is documented: the run goes with a
//! warning (`surgeon backend show`, bench warnings), and sampling is refused
//! ([`check_sampling`]). The `model` field of a request is
//! the name of the model given to the bench (its folder, or its file without extension): the
//! daemon must know a model by that name.
//!
//! The daemon answers from the quantized file it registered under that name and never reads
//! the files it is given, GGUF included: a name it already knows could stand for other
//! weights. [`prepare_target`] is the one rule every front-end applies (bench, pipeline,
//! MCP): under `hipfire_requantize = auto` (the default) any SafeTensors folder is served as
//! `ws-<folder>-<sha8>`, the digest of its files on disk, [`requantize`]d first when needed,
//! so a patched copy and its original are two names for two sets of weights.
//!
//! ```text
//! auto, SafeTensors folder         -> ws-<folder>-<sha8> (alias file of a copy, user cache
//!                                     entry of an original, else requantize)
//! off, original                    -> its own name
//! off, copy with a valid alias     -> ws-<copy>-<sha8>
//! off, copy without                -> --allow-stale-hipfire: its own name, with a warning
//!                                     else: refused
//! a GGUF                           -> as off (hipfire requantizes SafeTensors only)
//! ```

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::config::{BackendConfig, Requantize};
use super::detect::HipfireDetection;
use crate::bench::ref_cache::RefCache;
use crate::eval::server::{serves, Dialect};
use crate::eval::{find_binary, EvalError};

/// The daemon's documented port.
pub const DEFAULT_PORT: u16 = 11435;
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
pub fn chat_only() -> &'static str {
    crate::i18n::pick(
        "hipfire only exposes /v1/chat/completions: the bench template turns are sent to it as \
         messages and its own template writes them, with greedy decoding (no documented seed); \
         the scores are only comparable on this backend",
        "hipfire n'expose que /v1/chat/completions : les tours du gabarit du bench lui sont \
         envoyés comme messages et c'est son propre gabarit qui les écrit, en décodage glouton \
         (aucune graine documentée) ; les scores restent à comparer sur ce seul backend",
    )
}

/// hipfire generates greedily only: with no documented seed, a sampled run could not be
/// replayed, and its samples per prompt would all be the same greedy answer.
pub fn check_sampling(sampling: &crate::eval::sampling::SamplingParams) -> Result<(), String> {
    match sampling.is_greedy() {
        true => Ok(()),
        false => Err(crate::i18n::pick(
            "hipfire: greedy decoding only (no documented seed), remove --temperature or measure \
             on --backend native or mistralrs",
            "hipfire : décodage glouton seulement (aucune graine documentée), \
                      retirez --temperature ou mesurez sur --backend native ou mistralrs",
        )
        .into()),
    }
}

/// `given` (the binary, or a folder holding it), then `exe_dir`, then the folders of `path`.
fn find(given: Option<&Path>, exe_dir: Option<&Path>, path: Option<OsString>) -> Option<PathBuf> {
    if let Some(file) = given.filter(|p| p.is_file()) {
        return Some(file.to_path_buf());
    }
    let dirs: Vec<PathBuf> = given
        .into_iter()
        .chain(exe_dir)
        .map(Path::to_path_buf)
        .collect();
    find_binary(&["hipfire"], &dirs, path)
}

/// The hipfire binary: `hipfire_bin`, the folder of this executable, then the `PATH`.
fn binary(config: &BackendConfig) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    find(
        config.hipfire_bin.as_deref(),
        exe.as_deref().and_then(Path::parent),
        std::env::var_os("PATH"),
    )
}

/// `http://127.0.0.1:<port>` or `http://localhost:<port>`, a trailing `/` allowed: the
/// client only talks to loopback.
pub fn loopback_port(url: &str) -> Result<u16, String> {
    let bad = || {
        tr!(
            "hipfire_url \"{url}\": http://127.0.0.1:<port> expected (loopback only)",
            "hipfire_url « {url} » : http://127.0.0.1:<port> attendu (boucle locale seulement)"
        )
    };
    let rest = url.trim().strip_prefix("http://").ok_or_else(bad)?;
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    let (host, port) = rest.rsplit_once(':').ok_or_else(bad)?;
    if !matches!(host, "127.0.0.1" | "localhost") {
        return Err(bad());
    }
    port.parse().ok().filter(|p| *p != 0).ok_or_else(bad)
}

/// The daemon's port: `hipfire_url`, else the documented one when hipfire is installed.
pub fn port(config: &BackendConfig) -> Result<u16, String> {
    match &config.hipfire_url {
        Some(url) => loopback_port(url),
        None if binary(config).is_some() => Ok(DEFAULT_PORT),
        None => Err(tr!(
            "hipfire not found: give --hipfire-bin or --hipfire-url (hipfire_bin / hipfire_url \
             in the configuration) or put it in the PATH. Otherwise: --backend mistralrs or \
             native.",
            "hipfire introuvable : donnez --hipfire-bin ou --hipfire-url (hipfire_bin / \
             hipfire_url dans la configuration) ou mettez-le dans le PATH. Sinon : \
             --backend mistralrs ou native."
        )),
    }
}

/// A daemon that answers, and how to ask it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Endpoint {
    pub port: u16,
    pub dialect: Dialect,
}

impl Endpoint {
    pub fn warning(&self) -> Option<&'static str> {
        (self.dialect == Dialect::Chat).then(chat_only)
    }
}

/// The endpoint the daemon serves, the raw completions first.
pub fn probe(config: &BackendConfig) -> Result<Endpoint, String> {
    let port = port(config)?;
    for dialect in [Dialect::Completions, Dialect::Chat] {
        match serves(port, dialect, PROBE_TIMEOUT) {
            Ok(true) => return Ok(Endpoint { port, dialect }),
            Ok(false) => {}
            Err(EvalError::Timeout { .. }) => {
                return Err(tr!(
                    "hipfire (127.0.0.1:{port}) does not answer",
                    "hipfire (127.0.0.1:{port}) ne répond pas"
                ))
            }
            Err(_) => {
                return Err(tr!(
                    "hipfire unreachable on 127.0.0.1:{port}: run `hipfire serve` (or fix \
                     hipfire_url). Otherwise: --backend mistralrs or native.",
                    "hipfire injoignable sur 127.0.0.1:{port} : lancez `hipfire serve` (ou \
                     corrigez hipfire_url). Sinon : --backend mistralrs ou native."
                ))
            }
        }
    }
    Err(tr!(
        "hipfire (127.0.0.1:{port}) exposes neither /v1/completions nor /v1/chat/completions. \
         Otherwise: --backend mistralrs or native.",
        "hipfire (127.0.0.1:{port}) n'expose ni /v1/completions ni /v1/chat/completions. \
         Sinon : --backend mistralrs ou native."
    ))
}

/// The `model` field of the requests: the model's folder name, or its file name without
/// the extension.
pub fn model_name(model: &Path) -> String {
    let name = match model.is_file() {
        true => model.file_stem(),
        false => model.file_name(),
    };
    name.unwrap_or_default().to_string_lossy().into_owned()
}

/// The manifest at the root of a surgeon-gui project (its `copies/`, `runs/`, `artifacts/`).
const PROJECT_FILE: &str = "project.surgeon.json";
/// The binding of a pipeline job directory (its `work/` holds the patched candidate).
const JOB_FILE: &str = "job.json";

/// What [`validate_hipfire_target`] lets through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HipfireGuardDecision {
    /// The `model` field of the requests: the model's name, or the alias its requantized
    /// working copy is registered under.
    pub model: String,
    /// A working copy let through by `--allow-stale-hipfire`: for the report and the logs.
    pub warning: Option<String>,
}

/// Whether hipfire may measure `model`, and under which name. The original is served from
/// the daemon's own quantized copy of it. A working copy (`is_working_copy`) is served under
/// the alias of its [`ALIAS_FILE`] when its SafeTensors still hash to the recorded digest
/// ([`registered_alias`]); else it is refused, since the daemon would answer with other
/// weights, unless `allow_stale`: it then passes under its own name, with a warning.
pub fn validate_hipfire_target(
    model: &Path,
    is_working_copy: bool,
    allow_stale: bool,
) -> Result<HipfireGuardDecision, String> {
    let served = |model: String, warning| Ok(HipfireGuardDecision { model, warning });
    if !is_working_copy {
        return served(model_name(model), None);
    }
    let stale = match registered_alias(model) {
        Ok(record) => return served(record.alias, None),
        Err(why) => why,
    };
    let reason = tr!(
        "{} is a working copy ({stale}): hipfire serves the quantized cache registered as \
         \"{}\", not these weights",
        "{} est une copie de travail ({stale}) : hipfire sert le cache quantifié enregistré \
         sous « {} », pas ces poids",
        model.display(),
        model_name(model)
    );
    match allow_stale {
        true => served(
            model_name(model),
            Some(tr!(
                "--allow-stale-hipfire: {reason}; the measure only counts if this copy was \
                 requantized and registered under that name",
                "--allow-stale-hipfire : {reason} ; la mesure ne vaut que si cette copie a été \
                 requantifiée et enregistrée sous ce nom"
            )),
        ),
        false => Err(tr!(
            "{reason}. Requantize it before the measure (--hipfire-requantize, or \
             hipfire_requantize = \"auto\" in config.toml), measure it with --backend native \
             or mistralrs, or pass --allow-stale-hipfire",
            "{reason}. Requantifiez-la avant la mesure (--hipfire-requantize, ou \
             hipfire_requantize = \"auto\" dans config.toml), mesurez-la avec --backend native \
             ou mistralrs, ou passez --allow-stale-hipfire"
        )),
    }
}

/// What a bench or a pipeline about to measure `model` asks hipfire for. With
/// `hipfire_requantize` `auto` (the default), any SafeTensors folder, the original included,
/// is served under the alias of its own content ([`alias_for`] its [`weights_sha256`]), [`requantize`]d first
/// when needed: the patched copy and the baseline of a paired bench are two names for two
/// sets of weights, never a name the daemon could map to other ones. A valid [`ALIAS_FILE`]
/// (a copy) or [`alias_cache`] entry (an original) spares the hashing, not the catalog
/// check: the alias may have left `models.toml` since. Otherwise [`validate_hipfire_target`].
pub fn prepare_target(
    model: &Path,
    config: &BackendConfig,
    allow_stale: bool,
) -> Result<HipfireGuardDecision, String> {
    let cache = alias_cache();
    prepare_with(model, config, allow_stale, &run_script, cache.as_ref())
}

/// Where the aliases of originals are kept: `hipfire_aliases` in the user cache, none under
/// the test harness (`WEIGHT_SURGEON_NO_USER_CONFIG`).
fn alias_cache() -> Option<RefCache> {
    crate::bench::ref_cache::user_cache_dir().map(|d| RefCache::new(d.join("hipfire_aliases")))
}

fn prepare_with(
    model: &Path,
    config: &BackendConfig,
    allow_stale: bool,
    run: Runner,
    cache: Option<&RefCache>,
) -> Result<HipfireGuardDecision, String> {
    let copy = is_working_copy(model);
    if config.hipfire_requantize != Some(Requantize::Off) {
        if let Ok(dir) = weights_dir(model) {
            // An original is never written to: its record lives in the user cache.
            let cached = match (copy, cache) {
                (false, Some(cache)) => Some((cache, alias_cache_key(&dir)?)),
                _ => None,
            };
            let started = std::time::Instant::now();
            let known = match &cached {
                Some((cache, key)) => cache
                    .get::<AliasRecord>(key, &mut Vec::new())
                    .ok_or_else(|| tr!("no cached hipfire alias", "aucun alias hipfire en cache")),
                None => registered_alias(model),
            };
            let record = match known {
                Ok(record) => {
                    if cached.is_some() {
                        log(&tr!(
                            "{}: alias {} from the cache in {} ms, weights not hashed",
                            "{} : alias {} lu dans le cache en {} ms, poids non hachés",
                            dir.display(),
                            record.alias,
                            started.elapsed().as_millis()
                        ));
                    }
                    register(&dir, &record.alias, config, run)?;
                    record
                }
                Err(why) => {
                    // A daemon that is not there first: no requantization for nothing.
                    probe(config)?;
                    log(&tr!(
                        "{}: {why}; requantizing",
                        "{} : {why} ; requantification",
                        model.display()
                    ));
                    let record = requantize(model, config, copy, run)?;
                    if let Some((cache, key)) = &cached {
                        // A cache that cannot be written only costs the hashing next time.
                        let ms = started.elapsed().as_millis() as u64;
                        match cache.put(key, "hipfire_alias", &dir, ms, &record) {
                            Ok(()) => log(&tr!(
                                "alias {} cached after {ms} ms of hashing and registration",
                                "alias {} mis en cache après {ms} ms de hachage et d'enregistrement",
                                record.alias
                            )),
                            Err(e) => log(&e.to_string()),
                        }
                    }
                    record
                }
            };
            return Ok(HipfireGuardDecision {
                model: record.alias,
                warning: None,
            });
        }
    }
    validate_hipfire_target(model, copy, allow_stale)
}

// ------------------------------------------------------------------ requantized copies

/// What [`requantize`] leaves in the folder of a working copy.
pub const ALIAS_FILE: &str = ".hipfire-alias.json";
/// The format copies are quantized to: MQ4 changed answers of Qwen2.5-0.5B on this setup
/// (17 + 25 gave 32), which would hide what the patch did.
const QUANT_FORMAT: &str = "q8f16";
/// Where installers put hipfire: `wsl.exe -e bash -lc` reads `.profile` but not `.bashrc`,
/// which is often the only file that adds these to the `PATH`.
const QUANTIZE_PATH: &str = r#"export PATH="$HOME/.hipfire/bin:$HOME/.cargo/bin:$HOME/.local/bin:/opt/rocm/bin:/usr/local/bin:$PATH""#;
/// The distribution hipfire runs in on Windows (the one surgeon-gui installs).
pub const WSL_DISTRO: &str = "Ubuntu-24.04";

pub fn wsl_vm_error(output: &str) -> Option<&'static str> {
    [
        "HCS_E_SERVICE_NOT_AVAILABLE",
        "WSL_E_WSL2_NEEDED",
        "CreateVm",
    ]
    .into_iter()
    .find(|code| output.contains(code))
}

/// The content of [`ALIAS_FILE`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AliasRecord {
    /// [`alias_for`] the weights below.
    pub alias: String,
    /// [`weights_sha256`] of the copy when it was quantized.
    pub weights_sha256: String,
    /// RFC 3339, UTC.
    pub created_at: String,
}

/// `ws-<copy>-<sha8>`: the copy's folder name (anything but ASCII letters, digits, `_` and
/// `-` as `-`, so the alias is a bare TOML key and a literal shell word) and the first 8 hex
/// digits of its weights' digest. The same weights give the same alias.
pub fn alias_for(copy: &str, weights_sha256: &str) -> String {
    let name: String = copy
        .chars()
        .map(
            |c| match c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                true => c,
                false => '-',
            },
        )
        .collect();
    let sha8 = weights_sha256.get(..8).unwrap_or(weights_sha256);
    format!("ws-{name}-{sha8}")
}

/// The SafeTensors folder of `model` (the folder, or the folder of one of its files),
/// absolute. `hipfire quantize` no longer takes a GGUF.
fn weights_dir(model: &Path) -> Result<PathBuf, String> {
    let model =
        std::path::absolute(model).map_err(|e| tr!("{}: {e}", "{} : {e}", model.display()))?;
    if model.is_dir() {
        return Ok(model);
    }
    let safetensors = model
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    match (safetensors, model.parent()) {
        (true, Some(dir)) => Ok(dir.to_path_buf()),
        _ => Err(tr!(
            "{} is not a SafeTensors folder, the only format hipfire requantizes",
            "{} n'est pas un dossier SafeTensors, seul format que hipfire requantifie",
            model.display()
        )),
    }
}

/// SHA-256 of the `*.safetensors` files of `dir` (names and digests, in name order): the
/// weights a requantization reads. The backups `apply` leaves beside them do not count.
pub fn weights_sha256(dir: &Path) -> Result<String, String> {
    let mut manifest = String::new();
    for file in safetensors_files(dir)? {
        let digest = crate::bench::sha256_file(&file).map_err(|e| e.to_string())?;
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        manifest.push_str(&format!("{name}\0{digest}\n"));
    }
    Ok(crate::bench::sha256_hex(manifest.as_bytes()))
}

/// The [`RefCache`] key of the alias of the original `dir`: its absolute path, the
/// quantization format and the name, size and modification time of each shard, read in
/// microseconds where [`weights_sha256`] reads gigabytes.
// shortcut: size and mtime stand for the content, so a shard rewritten in place keeping both
// keeps its old alias; hash the shards here if originals ever get edited in place.
fn alias_cache_key(dir: &Path) -> Result<String, String> {
    let mut manifest = String::new();
    for file in safetensors_files(dir)? {
        let meta =
            std::fs::metadata(&file).map_err(|e| tr!("{}: {e}", "{} : {e}", file.display()))?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        manifest.push_str(&format!("{name}\0{}\0{mtime}\n", meta.len()));
    }
    let inputs = serde_json::json!({"dir": dir, "format": QUANT_FORMAT});
    Ok(crate::bench::ref_cache::key(
        "hipfire_alias",
        &crate::bench::sha256_hex(manifest.as_bytes()),
        inputs,
    ))
}

/// The `*.safetensors` files of `dir`, in name order; an error when there is none.
fn safetensors_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| tr!("{}: {e}", "{} : {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    if files.is_empty() {
        return Err(tr!(
            "{}: no .safetensors file",
            "{} : aucun fichier .safetensors",
            dir.display()
        ));
    }
    files.sort();
    Ok(files)
}

/// The record of a working copy whose SafeTensors still hash to the digest it recorded, else
/// why it cannot be served by alias (none, unreadable, weights changed since, a GGUF).
pub fn registered_alias(model: &Path) -> Result<AliasRecord, String> {
    let dir = weights_dir(model)?;
    let path = dir.join(ALIAS_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(tr!(
                "no hipfire alias: {ALIAS_FILE} missing",
                "aucun alias hipfire : {ALIAS_FILE} absent"
            ))
        }
        Err(e) => return Err(tr!("{}: {e}", "{} : {e}", path.display())),
    };
    let record: AliasRecord = serde_json::from_str(&text)
        .map_err(|e| tr!("{} unreadable: {e}", "{} illisible : {e}", path.display()))?;
    let current = weights_sha256(&dir)?;
    match current == record.weights_sha256 {
        true => Ok(record),
        false => Err(tr!(
            "weights changed since the alias {}: SHA-256 {} registered, {} now",
            "poids modifiés depuis l'alias {} : SHA-256 {} enregistré, {} actuel",
            record.alias,
            record.weights_sha256,
            current
        )),
    }
}

/// Runs a [`quantize_script`] for an alias: [`run_script`], or a fake in the tests.
type Runner<'a> = &'a dyn Fn(&str, &str) -> Result<(), String>;

/// The [`Runner`] of a real run: the script in [`shell`], its failure with its output.
fn run_script(alias: &str, script: &str) -> Result<(), String> {
    let (status, stdout, stderr) = run_echoed(shell(script)).map_err(|e| {
        tr!(
            "hipfire quantize: cannot start: {e}",
            "hipfire quantize : lancement impossible : {e}"
        )
    })?;
    match status.success() {
        true => Ok(()),
        false => Err(quantize_failure(
            alias,
            &status.to_string(),
            &stdout,
            &stderr,
        )),
    }
}

/// Makes sure hipfire's catalog holds `alias` for the SafeTensors folder `dir`: nothing when
/// it does, else `hipfire quantize` ([`quantize_script`]).
fn register(dir: &Path, alias: &str, config: &BackendConfig, run: Runner) -> Result<(), String> {
    let hipfire = match (cfg!(windows), binary(config)) {
        (false, Some(bin)) => shell_quote(&bin.to_string_lossy()),
        _ => "hipfire".into(),
    };
    run(
        alias,
        &quantize_script(alias, &source_word(dir, cfg!(windows)), &hipfire),
    )
}

/// Registers the SafeTensors folder `model` in hipfire under [`alias_for`] its weights, then
/// writes its [`ALIAS_FILE`] when `write_record` (a working copy; the next run then skips
/// hashing its weights twice). hipfire's output goes to stderr. On Windows hipfire runs in WSL
/// ([`WSL_DISTRO`]) as the distribution's default user: its catalog must be the one the
/// daemon reads (`start-hipfire.ps1` starts it as that user).
fn requantize(
    model: &Path,
    config: &BackendConfig,
    write_record: bool,
    run: Runner,
) -> Result<AliasRecord, String> {
    let dir = weights_dir(model)?;
    let sha = weights_sha256(&dir)?;
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let alias = alias_for(&name, &sha);
    log(&tr!(
        "{}: SHA-256 {sha}, alias {alias}",
        "{} : SHA-256 {sha}, alias {alias}",
        dir.display()
    ));
    register(&dir, &alias, config, run)?;
    if weights_sha256(&dir)? != sha {
        return Err(tr!(
            "{}: weights changed during the quantization, alias {alias} dropped",
            "{} : poids modifiés pendant la quantification, alias {alias} écarté",
            dir.display()
        ));
    }
    let record = AliasRecord {
        alias,
        weights_sha256: sha,
        created_at: crate::pipeline::job::now_rfc3339(),
    };
    if !write_record {
        return Ok(record);
    }
    let path = dir.join(ALIAS_FILE);
    let json = serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?;
    std::fs::write(&path, json + "\n").map_err(|e| tr!("{}: {e}", "{} : {e}", path.display()))?;
    log(&tr!(
        "{} written: served as {}",
        "{} écrit : servie sous {}",
        path.display(),
        record.alias
    ));
    Ok(record)
}

/// The steps of a requantization, on stderr: stdout may be a `--json` envelope.
fn log(line: &str) {
    eprintln!(
        "{}{line}",
        crate::i18n::pick("surgeon hipfire: ", "surgeon hipfire : ")
    );
}

/// Runs `cmd` with both its outputs echoed live on our stderr (stdout may be a `--json`
/// envelope) and kept, for the error message.
fn run_echoed(
    mut cmd: std::process::Command,
) -> std::io::Result<(std::process::ExitStatus, String, String)> {
    use std::io::{BufRead, BufReader, Read};
    use std::process::Stdio;
    fn echo(pipe: impl Read) -> String {
        let mut kept = String::new();
        for line in BufReader::new(pipe).lines().map_while(Result::ok) {
            eprintln!("{line}");
            kept.push_str(&line);
            kept.push('\n');
        }
        kept
    }
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stderr = child
        .stderr
        .take()
        .map(|e| std::thread::spawn(move || echo(e)));
    let stdout = child.stdout.take().map(echo).unwrap_or_default();
    let stderr = stderr.and_then(|t| t.join().ok()).unwrap_or_default();
    Ok((child.wait()?, stdout, stderr))
}

/// The error of a failed `hipfire quantize`: the end of its stderr, else of its stdout, so
/// "command not found" or a WSL error reaches the user and not only the exit code.
fn quantize_failure(alias: &str, status: &str, stdout: &str, stderr: &str) -> String {
    const LINES: usize = 15;
    let output = match stderr.trim().is_empty() {
        true => stdout,
        false => stderr,
    };
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty())
        .collect();
    let tail = lines[lines.len().saturating_sub(LINES)..].join("\n");
    let mut message = tr!(
        "hipfire quantize failed ({status}): alias {alias} not registered",
        "hipfire quantize a échoué ({status}) : alias {alias} non enregistré"
    );
    match tail.is_empty() {
        true => message.push_str(crate::i18n::pick(" (no output)", " (aucune sortie)")),
        false => message.push_str(&format!("\n{tail}")),
    }
    message
}

/// What registers `alias` for the SafeTensors folder `source` (a shell word) in the hipfire
/// home of the user it runs as (`$HIPFIRE_HOME`, else `~/.hipfire`, as hipfire 0.4.6 resolves
/// it): nothing when the catalog `models.toml` already holds the alias (same weights), else
/// `hipfire quantize` straight into the models folder, so `--install` copies nothing and
/// `--register` writes the catalog. The catalog layout and the models folder are those of
/// hipfire 0.4.6, to check after an upgrade. No `exit`: in the login shell `bash -lc`
/// under `set -e`, `exit 0` came back as 1 (WSL Ubuntu 24.04), the logout scripts running after it.
fn quantize_script(alias: &str, source: &str, hipfire: &str) -> String {
    // Picked here: the script only echoes it, `$home` expanded by bash in the double quotes.
    let registered = tr!(
        "alias {alias} already in $home/models.toml: no requantization",
        "alias {alias} déjà dans $home/models.toml : pas de requantification"
    );
    format!(
        r#"set -euo pipefail
{QUANTIZE_PATH}
home="${{HIPFIRE_HOME:-$HOME/.hipfire}}"
if [ -f "$home/models.toml" ] && grep -Eq '^"?{alias}"? *=' "$home/models.toml"; then
  echo "{registered}"
else
  src={source}
  echo "hipfire quantize $src ({QUANT_FORMAT}) -> $home/models, alias {alias}"
  {hipfire} quantize "$src" --format {QUANT_FORMAT} --stem {alias} --output-dir "$home/models" --install --register {alias}
fi
"#
    )
}

/// `dir` as a shell word: through `wslpath` when the script runs in WSL.
fn source_word(dir: &Path, wsl: bool) -> String {
    let quoted = shell_quote(&dir.to_string_lossy());
    match wsl {
        true => format!("\"$(wslpath -a {quoted})\""),
        false => quoted,
    }
}

fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// `bash -lc <script>`, in WSL on Windows. `-e` hands the script to bash as is: `--` would
/// run it through another shell first, which strips its quotes.
fn shell(script: &str) -> std::process::Command {
    let (program, prefix): (&str, &[&str]) = match cfg!(windows) {
        true => ("wsl.exe", &["-d", WSL_DISTRO, "-e", "bash"]),
        false => ("bash", &[]),
    };
    let mut cmd = crate::process::command(program);
    cmd.args(prefix).args(["-lc", script]).env("WSL_UTF8", "1");
    cmd
}

/// Whether `model` holds weights surgery wrote, which hipfire's cache does not have: a path
/// inside a surgeon-gui project that is not the source its manifest records (`copies/`, run
/// outputs), the `work/` of a pipeline job, or a folder beside the backups `surgeon apply`
/// leaves (`<file>.bak-<secs>-<n>`).
pub fn is_working_copy(model: &Path) -> bool {
    let Ok(model) = std::path::absolute(model) else {
        return false;
    };
    let folder = match model.is_dir() {
        true => model.as_path(),
        false => model.parent().unwrap_or(&model),
    };
    let patched = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| crate::patch::is_backup_name(&e.file_name().to_string_lossy()));
    patched
        || model.ancestors().skip(1).any(|dir| {
            (dir.join(JOB_FILE).is_file() && model.starts_with(dir.join("work")))
                || (dir.join(PROJECT_FILE).is_file() && !is_project_source(dir, &model))
        })
}

/// Whether `model` is the source the manifest of `project` records. An unreadable manifest
/// says no: inside a project, what cannot be told from a copy is treated as one.
fn is_project_source(project: &Path, model: &Path) -> bool {
    let source = std::fs::read_to_string(project.join(PROJECT_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|m| m["source"]["path"].as_str().map(PathBuf::from));
    let canonical = |p: &Path| std::fs::canonicalize(p).ok();
    source.is_some_and(|s| canonical(&s).is_some() && canonical(&s) == canonical(model))
}

pub fn detect(config: &BackendConfig) -> HipfireDetection {
    let binary = binary(config);
    let probed = probe(config);
    let up = probed.is_ok();
    let note = match probed {
        Ok(e) => match e.warning() {
            Some(w) => tr!(
                "daemon on 127.0.0.1:{}; {w}",
                "démon sur 127.0.0.1:{} ; {w}",
                e.port
            ),
            None => tr!(
                "daemon on 127.0.0.1:{} (/v1/completions)",
                "démon sur 127.0.0.1:{} (/v1/completions)",
                e.port
            ),
        },
        Err(e) => e,
    };
    HipfireDetection { binary, up, note }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wsl_vm_that_cannot_start_is_recognised() {
        let hcs = "Le service de calcul hôte n'est pas disponible.\n\
                   Code d'erreur : Wsl/Service/CreateInstance/CreateVm/HCS/HCS_E_SERVICE_NOT_AVAILABLE";
        assert_eq!(wsl_vm_error(hcs), Some("HCS_E_SERVICE_NOT_AVAILABLE"));
        assert_eq!(
            wsl_vm_error("Error code: Wsl/WSL_E_WSL2_NEEDED"),
            Some("WSL_E_WSL2_NEEDED")
        );
        assert_eq!(
            wsl_vm_error("Wsl/Service/CreateInstance/CreateVm/E_FAIL"),
            Some("CreateVm")
        );
        assert_eq!(wsl_vm_error("Wsl/Service/WSL_E_DISTRO_NOT_FOUND"), None);
    }

    #[test]
    fn only_a_loopback_url_is_accepted() {
        for (url, port) in [
            ("http://127.0.0.1:11435", 11435),
            ("http://localhost:8080/", 8080),
            (" http://127.0.0.1:1 ", 1),
        ] {
            assert_eq!(loopback_port(url), Ok(port), "{url}");
        }
        for url in [
            "https://127.0.0.1:11435",
            "http://10.0.0.2:11435",
            "http://127.0.0.1",
            "http://127.0.0.1:0",
            "http://127.0.0.1:x",
            "http://evil.example:80",
        ] {
            assert!(
                loopback_port(url).unwrap_err().contains("loopback"),
                "{url}"
            );
        }
    }

    #[test]
    fn the_url_wins_and_nothing_is_an_actionable_error() {
        let config = BackendConfig {
            hipfire_url: Some("http://127.0.0.1:4321".into()),
            ..Default::default()
        };
        assert_eq!(port(&config), Ok(4321));
        let none = BackendConfig {
            hipfire_bin: Some("/nowhere/hipfire".into()),
            ..Default::default()
        };
        // Unless hipfire is in this machine's PATH.
        if binary(&none).is_none() {
            let err = port(&none).unwrap_err();
            assert!(
                err.contains("not found") && err.contains("--backend mistralrs"),
                "{err}"
            );
        }
    }

    #[test]
    fn an_installed_binary_means_the_default_port() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("hipfire");
        std::fs::write(&bin, b"").unwrap();
        let config = BackendConfig {
            hipfire_bin: Some(bin.clone()),
            ..Default::default()
        };
        assert_eq!(binary(&config), Some(bin));
        assert_eq!(port(&config), Ok(DEFAULT_PORT));
    }

    #[test]
    fn the_binary_is_searched_in_the_config_then_beside_the_app_then_on_the_path() {
        let root = tempfile::tempdir().unwrap();
        let name = format!("hipfire{}", std::env::consts::EXE_SUFFIX);
        let [given, exe_dir, on_path, empty] = ["given", "exe", "path", "empty"].map(|d| {
            let dir = root.path().join(d);
            std::fs::create_dir(&dir).unwrap();
            dir
        });
        for dir in [&given, &exe_dir, &on_path] {
            std::fs::write(dir.join(&name), b"").unwrap();
        }
        let path = || Some(on_path.clone().into_os_string());
        let file = given.join(&name);
        assert_eq!(
            find(Some(&file), Some(&exe_dir), path()),
            Some(file.clone())
        );
        assert_eq!(find(Some(&given), Some(&exe_dir), path()), Some(file));
        assert_eq!(
            find(Some(&empty), Some(&exe_dir), path()),
            Some(exe_dir.join(&name)),
            "a hipfire_bin that holds nothing falls through"
        );
        assert_eq!(find(None, Some(&empty), path()), Some(on_path.join(&name)));
        assert_eq!(
            find(None, Some(&empty), None),
            None,
            "absent is not an error"
        );
    }

    #[test]
    fn a_daemon_that_is_not_there_says_how_to_start_it() {
        let closed = std::net::TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let config = BackendConfig {
            hipfire_url: Some(format!("http://127.0.0.1:{closed}")),
            ..Default::default()
        };
        let err = probe(&config).unwrap_err();
        assert!(err.contains("hipfire serve"), "{err}");
        assert!(detect(&config).note.contains("hipfire serve"));
    }

    /// `<root>/source/` (a SafeTensors model) and a surgeon-gui project naming it, with a
    /// SafeTensors working copy and a GGUF one.
    fn studio(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let source = root.join("source");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::write(source.join("model.safetensors"), b"weights").unwrap();
        let project = root.join("projects").join("p");
        std::fs::create_dir_all(project.join("copies").join("c1")).unwrap();
        let manifest = serde_json::json!({"schema_version": 1, "source": {"path": source}});
        std::fs::write(project.join(PROJECT_FILE), manifest.to_string()).unwrap();
        let copy = project.join("copies").join("c1");
        std::fs::write(copy.join("model.safetensors"), b"patched").unwrap();
        let gguf = project.join("copies").join("c2").join("m.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        std::fs::write(&gguf, b"GGUF").unwrap();
        (source, copy, gguf)
    }

    #[test]
    fn the_original_model_is_served_and_a_working_copy_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (source, copy, gguf) = studio(dir.path());
        let original = validate_hipfire_target(&source, is_working_copy(&source), false);
        assert_eq!(original, Ok(served("source")));
        assert!(!is_working_copy(&source.join("model.safetensors")));

        assert!(is_working_copy(&copy));
        let err = validate_hipfire_target(&copy, is_working_copy(&copy), false).unwrap_err();
        assert!(
            err.contains("working copy") && err.contains("\"c1\""),
            "{err}"
        );
        assert!(
            err.contains("--allow-stale-hipfire"),
            "the way out is named: {err}"
        );
        // A GGUF is served by name too: a GGUF copy is refused the same way.
        assert!(is_working_copy(&gguf));
        let err = validate_hipfire_target(&gguf, is_working_copy(&gguf), false).unwrap_err();
        assert!(err.contains("\"m\""), "{err}");
    }

    #[test]
    fn an_explicit_override_lets_a_working_copy_through_with_a_warning() {
        let dir = tempfile::tempdir().unwrap();
        let (_, copy, gguf) = studio(dir.path());
        for model in [&copy, &gguf] {
            let decision = validate_hipfire_target(model, true, true).unwrap();
            let warning = decision.warning.unwrap();
            assert!(warning.starts_with("--allow-stale-hipfire"), "{warning}");
        }
        assert_eq!(
            validate_hipfire_target(&copy, false, true),
            Ok(served("c1")),
            "nothing to warn about on the original"
        );
    }

    fn served(model: &str) -> HipfireGuardDecision {
        HipfireGuardDecision {
            model: model.into(),
            warning: None,
        }
    }

    /// Records the folder `copy` as requantized under its alias, as [`requantize`] does.
    fn record(copy: &Path) -> AliasRecord {
        let sha = weights_sha256(copy).unwrap();
        let name = copy.file_name().unwrap().to_string_lossy();
        let record = AliasRecord {
            alias: alias_for(&name, &sha),
            weights_sha256: sha,
            created_at: "2026-11-20T10:00:00Z".into(),
        };
        let json = serde_json::to_string(&record).unwrap();
        std::fs::write(copy.join(ALIAS_FILE), json).unwrap();
        record
    }

    /// A hipfire catalog in memory: the [`Runner`] registers an alias the first time, as
    /// [`quantize_script`] does, and says which ones it quantized.
    #[derive(Default)]
    struct Catalog {
        aliases: std::cell::RefCell<Vec<String>>,
        quantized: std::cell::RefCell<Vec<String>>,
    }

    impl Catalog {
        fn with(aliases: &[&str]) -> Self {
            let catalog = Self::default();
            catalog
                .aliases
                .borrow_mut()
                .extend(aliases.iter().map(|a| a.to_string()));
            catalog
        }

        fn run(&self, alias: &str, script: &str) -> Result<(), String> {
            assert!(script.contains(&format!("--register {alias}")), "{script}");
            if !self.aliases.borrow().iter().any(|a| a == alias) {
                self.aliases.borrow_mut().push(alias.into());
                self.quantized.borrow_mut().push(alias.into());
            }
            Ok(())
        }

        fn prepare(
            &self,
            model: &Path,
            config: &BackendConfig,
        ) -> Result<HipfireGuardDecision, String> {
            prepare_with(
                model,
                config,
                false,
                &|alias, script| self.run(alias, script),
                None,
            )
        }
    }

    #[test]
    fn the_alias_is_the_copy_name_and_the_first_digits_of_its_weights() {
        let sha = "0a1b2c3d4e5f".repeat(5) + "6789";
        assert_eq!(alias_for("c1", &sha), "ws-c1-0a1b2c3d");
        assert_eq!(
            alias_for("Qwen2.5 copie é", &sha),
            "ws-Qwen2-5-copie---0a1b2c3d",
            "a bare TOML key and a literal shell word"
        );

        let dir = tempfile::tempdir().unwrap();
        let copy = dir.path();
        std::fs::write(copy.join("model-00001.safetensors"), b"a").unwrap();
        std::fs::write(copy.join("model-00002.safetensors"), b"b").unwrap();
        let first = weights_sha256(copy).unwrap();
        assert_eq!(first.len(), 64);
        // Backups, the alias file and the other files are not the weights.
        std::fs::write(copy.join("model-00001.safetensors.bak-1700000000-1"), b"x").unwrap();
        std::fs::write(copy.join(ALIAS_FILE), b"{}").unwrap();
        std::fs::write(copy.join("config.json"), b"{}").unwrap();
        assert_eq!(
            weights_sha256(copy).unwrap(),
            first,
            "same weights, same digest"
        );
        // The content, and which shard holds it, both count.
        std::fs::write(copy.join("model-00002.safetensors"), b"c").unwrap();
        assert_ne!(weights_sha256(copy).unwrap(), first);
        std::fs::write(copy.join("model-00001.safetensors"), b"b").unwrap();
        std::fs::write(copy.join("model-00002.safetensors"), b"a").unwrap();
        assert_ne!(weights_sha256(copy).unwrap(), first);

        let empty = tempfile::tempdir().unwrap();
        assert!(weights_sha256(empty.path())
            .unwrap_err()
            .contains("no .safetensors file"));
    }

    #[test]
    fn a_requantized_copy_is_served_by_its_alias_until_a_shard_changes() {
        let dir = tempfile::tempdir().unwrap();
        let (_, copy, gguf) = studio(dir.path());
        let alias = record(&copy).alias;
        assert!(alias.starts_with("ws-c1-") && alias.len() == "ws-c1-".len() + 8);
        assert_eq!(
            validate_hipfire_target(&copy, true, false),
            Ok(served(&alias))
        );
        // Given by one of its files, the same folder.
        let weights = copy.join("model.safetensors");
        assert_eq!(
            validate_hipfire_target(&weights, true, false),
            Ok(served(&alias))
        );

        // One shard rewritten after the quantization: refused at once, the digests shown.
        std::fs::write(&weights, b"patched again").unwrap();
        let err = validate_hipfire_target(&copy, true, false).unwrap_err();
        assert!(
            err.contains(&format!("weights changed since the alias {alias}")),
            "{err}"
        );
        assert!(err.contains("--hipfire-requantize"), "the way out: {err}");
        // --allow-stale-hipfire still lets it through, under its own name.
        let stale = validate_hipfire_target(&copy, true, true).unwrap();
        assert_eq!(stale.model, "c1");
        assert!(stale.warning.unwrap().contains("weights changed"));

        // No alias file, or an unreadable one.
        std::fs::remove_file(copy.join(ALIAS_FILE)).unwrap();
        let err = validate_hipfire_target(&copy, true, false).unwrap_err();
        assert!(err.contains("no hipfire alias"), "{err}");
        std::fs::write(copy.join(ALIAS_FILE), b"{").unwrap();
        let err = validate_hipfire_target(&copy, true, false).unwrap_err();
        assert!(err.contains("unreadable"), "{err}");
        // A GGUF copy is never requantized: refused, whatever lies beside it.
        std::fs::write(gguf.with_file_name(ALIAS_FILE), b"{}").unwrap();
        let err = validate_hipfire_target(&gguf, true, false).unwrap_err();
        assert!(err.contains("SafeTensors folder"), "{err}");
    }

    #[test]
    fn requantization_is_the_default_and_skipped_for_a_valid_alias() {
        let dir = tempfile::tempdir().unwrap();
        let (source, copy, _) = studio(dir.path());
        // `off`: the guard as is, nothing runs.
        let off = BackendConfig {
            hipfire_requantize: Some(Requantize::Off),
            ..Default::default()
        };
        let err = prepare_target(&copy, &off, false).unwrap_err();
        assert!(err.contains("no hipfire alias"), "{err}");
        assert_eq!(prepare_target(&source, &off, false), Ok(served("source")));
        // Unset is `auto`: with an alias for these weights already in the catalog, served
        // without quantizing (nor asking the daemon, which is not there). The original too goes
        // by its content.
        let (copy_alias, source_alias) = (record(&copy).alias, record(&source).alias);
        for mode in [None, Some(Requantize::Auto)] {
            let auto = BackendConfig {
                hipfire_requantize: mode,
                hipfire_bin: Some(dir.path().join("no-hipfire")),
                ..Default::default()
            };
            let catalog = Catalog::with(&[&copy_alias, &source_alias]);
            assert_eq!(catalog.prepare(&copy, &auto), Ok(served(&copy_alias)));
            assert_eq!(catalog.prepare(&source, &auto), Ok(served(&source_alias)));
            assert!(catalog.quantized.borrow().is_empty());
        }
    }

    #[test]
    fn a_valid_alias_file_missing_from_the_catalog_is_quantized_again() {
        let dir = tempfile::tempdir().unwrap();
        let (_, copy, _) = studio(dir.path());
        let alias = record(&copy).alias;
        // `models.toml` emptied (or another hipfire home) since the alias file was written.
        let catalog = Catalog::default();
        let auto = BackendConfig::default();
        assert_eq!(catalog.prepare(&copy, &auto), Ok(served(&alias)));
        assert_eq!(*catalog.quantized.borrow(), std::slice::from_ref(&alias));
        // Registered again: the next run only checks.
        assert_eq!(catalog.prepare(&copy, &auto), Ok(served(&alias)));
        assert_eq!(catalog.quantized.borrow().len(), 1);
        // A failed registration stops the run, its message kept.
        let failing =
            |_: &str, _: &str| Err("hipfire quantize failed (exit code: 127)".to_string());
        let err = prepare_with(&copy, &auto, false, &failing, None).unwrap_err();
        assert!(err.contains("exit code: 127"), "{err}");
    }

    /// A daemon that answers 200 to anything: [`probe`] finds it.
    fn fake_daemon() -> u16 {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let _ = stream.read(&mut [0u8; 1024]);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                // Drained until the client closes: unread request bytes would reset the
                // connection before it reads the answer.
                let _ = stream.shutdown(std::net::Shutdown::Write);
                let _ = std::io::copy(&mut stream, &mut std::io::sink());
            }
        });
        port
    }

    fn files_of(dir: &Path) -> Vec<(OsString, u64)> {
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| (e.file_name(), e.metadata().unwrap().len()))
            .collect();
        files.sort();
        files
    }

    #[test]
    fn an_original_is_quantized_once_then_served_from_the_user_cache_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let (source, copy, _) = studio(dir.path());
        let cache_dir = dir.path().join("cache").join("hipfire_aliases");
        let cache = RefCache::new(&cache_dir);
        let entries = || crate::bench::ref_cache::scan(&cache_dir).entries;
        let with_daemon = |port: u16| BackendConfig {
            hipfire_url: Some(format!("http://127.0.0.1:{port}")),
            ..Default::default()
        };
        let live = with_daemon(fake_daemon());
        let catalog = Catalog::default();
        let prepare = |model: &Path, config: &BackendConfig| {
            prepare_with(
                model,
                config,
                false,
                &|alias, script| catalog.run(alias, script),
                Some(&cache),
            )
            .map(|d| d.model)
        };
        let untouched = files_of(&source);

        // Miss: hashed and quantized once, the record kept in the cache, not beside the weights.
        let alias = prepare(&source, &live).unwrap();
        assert_eq!(
            alias,
            alias_for("source", &weights_sha256(&source).unwrap())
        );
        assert_eq!(*catalog.quantized.borrow(), std::slice::from_ref(&alias));
        assert_eq!(entries(), 1);
        assert_eq!(
            files_of(&source),
            untouched,
            "the original is never written to"
        );

        // Hit: no daemon probed (the port is closed), nothing quantized again.
        let closed = std::net::TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert_eq!(prepare(&source, &with_daemon(closed)), Ok(alias.clone()));
        assert_eq!(catalog.quantized.borrow().len(), 1);
        assert_eq!(files_of(&source), untouched);

        // Another shard size: another key, so a miss and the alias of the new weights.
        std::fs::write(source.join("model.safetensors"), b"other weights").unwrap();
        let other = prepare(&source, &live).unwrap();
        assert_ne!(other, alias);
        assert_eq!((catalog.quantized.borrow().len(), entries()), (2, 2));

        // A working copy keeps its alias file and stays out of the cache.
        let copy_alias = prepare(&copy, &live).unwrap();
        assert_eq!(registered_alias(&copy).map(|r| r.alias), Ok(copy_alias));
        assert_eq!(entries(), 2);
    }

    /// A paired bench (`--model` a patched copy, `--baseline-model` its original) asks hipfire
    /// for two names that each stand for the weights on disk: the copy's name follows its
    /// SafeTensors, so a patch written into it never reaches the daemon under an old name.
    #[test]
    fn a_patched_copy_and_its_original_are_served_as_two_sets_of_weights() {
        let dir = tempfile::tempdir().unwrap();
        let (source, copy, _) = studio(dir.path());
        let sha8 = |alias: &str| alias.rsplit('-').next().unwrap().to_owned();
        // The copy as made: the same bytes as the original, the same digest.
        std::fs::copy(
            source.join("model.safetensors"),
            copy.join("model.safetensors"),
        )
        .unwrap();
        let (original, unpatched) = (record(&source).alias, record(&copy).alias);
        assert_eq!(sha8(&original), sha8(&unpatched));

        // Surgery writes into the copy: its old alias no longer stands for it.
        std::fs::write(copy.join("model.safetensors"), b"patched weights").unwrap();
        let off = BackendConfig {
            hipfire_requantize: Some(Requantize::Off),
            ..Default::default()
        };
        let err = prepare_target(&copy, &off, false).unwrap_err();
        assert!(
            err.contains(&format!("weights changed since the alias {unpatched}")),
            "{err}"
        );

        // Requantized (what `auto` runs), it is served under the digest of the patched bytes.
        let patched = record(&copy).alias;
        let auto = BackendConfig::default();
        let catalog = Catalog::with(&[&patched, &original]);
        assert_eq!(catalog.prepare(&copy, &auto), Ok(served(&patched)));
        assert_eq!(catalog.prepare(&source, &auto), Ok(served(&original)));
        assert_ne!(
            sha8(&patched),
            sha8(&original),
            "two sets of weights, two names"
        );
        assert_ne!(patched, unpatched);
    }

    #[test]
    fn the_quantize_script_registers_the_alias_once_and_reaches_the_copy() {
        let script = quantize_script("ws-c1-0a1b2c3d", "'/m/c1'", "hipfire");
        assert!(script.starts_with("set -euo pipefail"), "{script}");
        assert!(
            script.contains(r#"grep -Eq '^"?ws-c1-0a1b2c3d"? *=' "$home/models.toml""#),
            "an alias already in the catalog is not quantized again: {script}"
        );
        assert!(script.contains(
            "hipfire quantize \"$src\" --format q8f16 --stem ws-c1-0a1b2c3d \
             --output-dir \"$home/models\" --install --register ws-c1-0a1b2c3d"
        ));
        assert!(script.contains("home=\"${HIPFIRE_HOME:-$HOME/.hipfire}\""));
        // The user install folders come first, whatever the non interactive PATH holds.
        assert!(script.contains(
            r#"export PATH="$HOME/.hipfire/bin:$HOME/.cargo/bin:$HOME/.local/bin:/opt/rocm/bin:/usr/local/bin:$PATH""#
        ), "{script}");
        assert!(script.find("export PATH") < script.find("hipfire quantize"));
        // An `exit` in `bash -lc` loses its status: the script ends on its last command.
        assert!(!script.contains("exit"), "{script}");
        // Messages are picked in Rust: a call left in the text is a bash syntax error.
        assert!(!script.contains("i18n::"), "{script}");
        assert!(script.contains(
            r#"echo "alias ws-c1-0a1b2c3d already in $home/models.toml: no requantization""#
        ));
        // Windows paths go through wslpath, quotes kept literal.
        let windows = Path::new(r"C:\models\it's a copy");
        assert_eq!(
            source_word(windows, true),
            r#""$(wslpath -a 'C:\models\it'\''s a copy')""#
        );
        assert_eq!(source_word(Path::new("/m/c1"), false), "'/m/c1'");
    }

    #[test]
    fn a_failed_quantize_reports_the_end_of_its_output() {
        let head = "hipfire quantize failed (exit code: 127): alias ws-c1-0a1b2c3d not registered";
        // stderr wins, only its last 15 non empty lines.
        let stderr: String = (1..=20).map(|i| format!("err {i}\n\n")).collect();
        let err = quantize_failure("ws-c1-0a1b2c3d", "exit code: 127", "out", &stderr);
        assert!(err.starts_with(head), "{err}");
        assert!(err.ends_with("\nerr 6\nerr 7\nerr 8\nerr 9\nerr 10\nerr 11\nerr 12\nerr 13\nerr 14\nerr 15\nerr 16\nerr 17\nerr 18\nerr 19\nerr 20"), "{err}");
        assert!(!err.contains("out"), "{err}");
        // An empty stderr falls back to stdout.
        let err = quantize_failure(
            "ws-c1-0a1b2c3d",
            "exit code: 127",
            "bash: line 9: hipfire: command not found\n",
            " \n",
        );
        assert_eq!(
            err,
            format!("{head}\nbash: line 9: hipfire: command not found")
        );
        assert_eq!(
            quantize_failure("ws-c1-0a1b2c3d", "exit code: 127", "", ""),
            format!("{head} (no output)")
        );
    }

    #[test]
    fn working_copies_are_told_by_layout_manifest_and_backups() {
        let dir = tempfile::tempdir().unwrap();
        // A plain folder: the original.
        let plain = dir.path().join("plain");
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::write(plain.join("model.safetensors"), b"w").unwrap();
        assert!(!is_working_copy(&plain));
        // Patched in place by `surgeon apply`: its backups sit beside the weights.
        std::fs::write(plain.join("model.safetensors.bak-1700000000-1"), b"w").unwrap();
        assert!(is_working_copy(&plain));
        assert!(is_working_copy(&plain.join("model.safetensors")));
        // The candidate of a pipeline job, not the job's other files.
        let job = dir.path().join("job");
        std::fs::create_dir_all(job.join("work").join("model")).unwrap();
        std::fs::write(job.join(JOB_FILE), b"{}").unwrap();
        assert!(is_working_copy(&job.join("work").join("model")));
        assert!(!is_working_copy(&job.join("checkpoints")));
        // Inside a project whose manifest cannot be read: treated as a copy.
        let broken = dir.path().join("broken");
        std::fs::create_dir_all(broken.join("runs")).unwrap();
        std::fs::write(broken.join(PROJECT_FILE), b"{").unwrap();
        assert!(is_working_copy(&broken.join("runs")));
    }

    #[test]
    fn only_greedy_decoding_runs_on_hipfire() {
        use crate::eval::sampling::SamplingParams;
        assert_eq!(check_sampling(&SamplingParams::default()), Ok(()));
        let drawn = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert!(check_sampling(&drawn).unwrap_err().contains("greedy"));
    }

    #[test]
    fn the_model_field_is_the_model_name() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("qwen2.5-7b");
        std::fs::create_dir(&folder).unwrap();
        assert_eq!(model_name(&folder), "qwen2.5-7b");
        let file = dir.path().join("q.gguf");
        std::fs::write(&file, b"").unwrap();
        assert_eq!(model_name(&file), "q");
    }
}
