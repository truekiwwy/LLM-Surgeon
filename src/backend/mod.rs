//! Which engine generates the answers of `bench`, `pipeline` and the MCP tools, and the
//! persistent user configuration that remembers the choice (docs/BACKENDS.md).
//!
//! The engines already share one interface, [`TextGenerator`](crate::eval::TextGenerator):
//! `native` (CPU, pure Rust), `mistralrs` (mistral.rs: the SafeTensors folder as is, GPU by
//! its build), `hipfire` (an AMD HIP daemon, optional) and `openai` (a remote
//! OpenAI-compatible server). This module adds the common settings ([`BackendConfig`]),
//! their layering, the machine probe and the report labels.
//!
//! ```text
//! flags > pipeline.json > user config.toml > default        (config::resolve)
//! apply_user_config: fills the optional flags of the bench commands from the user file
//! detect_hardware_and_backends: accelerator family -> its engine: hipfire (AMD), mistral.rs
//!                               (NVIDIA, Apple) | native (no accelerator) | none (TPU,
//!                               Trainium / Inferentia, Gaudi, Intel GPU: --backend openai)
//! resolve_auto: `auto` (the default) -> the same engine, at the start of each run, or the
//!               reason it cannot run (fail-closed, never the CPU instead)
//! ```

pub mod config;
pub mod detect;
pub mod hipfire;
pub mod mistralrs;
pub mod openai;

pub use config::{
    load_from, load_user_config, models_dir, resolve, save_to, user_config_path, BackendConfig,
    CONFIG_PATH_ENV, NO_USER_CONFIG_ENV,
};
pub use detect::{detect_hardware_and_backends, BackendReport};

use crate::bench::score::Backend;
use crate::cli::{
    BackendArgs, BenchCommand, Commands, EngineArgs, GenerationArgs, PipelineCommand,
};

/// The engine `backend` stands for: `auto` is [`detect::auto_engine`] on this machine, with
/// the engines `engines` points to; any other backend is itself. `gguf`: the model is a GGUF
/// file, which the native engine cannot read: mistral.rs reads it. `Err`: the accelerator has
/// no engine ready here, and what to do ([`detect::diagnostic`]).
pub fn resolve_auto(
    backend: Backend,
    gguf: bool,
    engines: &BackendConfig,
) -> Result<Backend, String> {
    if backend != Backend::Auto {
        return Ok(backend);
    }
    let vendor = detect::machine_vendor();
    // Probed only for AMD, NVIDIA and Apple: elsewhere no process runs and no socket opens.
    match detect::auto_engine(vendor, detect::rust_ready(vendor, engines))? {
        Backend::Native if gguf => Ok(Backend::MistralRs),
        engine => Ok(engine),
    }
}

/// The backend as a report shows it: `native-cpu`, `mistralrs (batch=6)`, `hipfire`...
pub fn describe(label: &str, batch_size: usize) -> String {
    match label {
        "native" => "native-cpu".into(),
        "mistralrs" => format!("mistralrs (batch={batch_size})"),
        other => other.into(),
    }
}

/// [`describe`] of a configuration, `auto` (the default) resolved on this machine.
pub fn describe_config(config: &BackendConfig) -> String {
    match resolve_auto(config.backend.unwrap_or(Backend::Auto), false, config) {
        Ok(Backend::OpenAi) => openai::describe(config, config.batch_size.unwrap_or(1)),
        Ok(backend) => describe(backend.label(), config.batch_size.unwrap_or(1)),
        Err(_) => crate::i18n::pick(
            "auto: no engine ready for this accelerator (surgeon doctor)",
            "auto : aucun moteur prêt pour cet accélérateur (surgeon doctor)",
        )
        .into(),
    }
}

// ------------------------------------------------------------ command line layer

/// One generating command: its flags over the user file, written back into the flags so
/// that nothing downstream reads the file. Neither naming a backend gives `auto`.
fn generation(backend: &mut Option<Backend>, g: &mut GenerationArgs, user: &BackendConfig) {
    let top = BackendConfig {
        backend: *backend,
        batch_size: g.batch_size,
        ..g.engines.config()
    };
    let effective = resolve(top, user);
    *backend = Some(effective.backend.unwrap_or(Backend::Auto));
    g.batch_size = effective.batch_size;
    g.engines.set(&effective);
}

/// `surgeon eval`: the same layering, on its backend flags.
fn backend_args(a: &mut BackendArgs, user: &BackendConfig) {
    let effective = resolve(a.config(), user);
    a.backend = Some(effective.backend.unwrap_or(Backend::Auto));
    a.batch_size = effective.batch_size;
    a.engines.set(&effective);
}

/// Only the engine locations: `bench judge-eval` names its judge's engine itself.
fn engines(e: &mut EngineArgs, user: &BackendConfig) {
    let effective = e.config().over(user.clone());
    e.set(&effective);
}

/// Whether the command reads the backend settings (the others never fail on a broken file).
fn uses_backend(command: &Commands) -> bool {
    match command {
        Commands::Eval(_) => true,
        Commands::Bench(b) => matches!(
            b.command,
            Some(BenchCommand::Eval(_))
                | Some(BenchCommand::Refusal(_))
                | Some(BenchCommand::JudgeEval(_))
        ),
        Commands::Pipeline(p) => matches!(
            p.command,
            PipelineCommand::Plan(_) | PipelineCommand::Run(_)
        ),
        _ => false,
    }
}

/// Fills what the command line left out from the user configuration: the backend, the
/// engine locations, `--batch-size`. The pipeline resolves its own settings later (its
/// `pipeline.json` sits between the flags and the file).
pub fn apply_user_config(command: &mut Commands) -> Result<(), String> {
    if !uses_backend(command) {
        return Ok(());
    }
    apply_with(command, &load_user_config()?)
}

pub fn apply_with(command: &mut Commands, user: &BackendConfig) -> Result<(), String> {
    match command {
        Commands::Eval(a) => backend_args(&mut a.backend, user),
        Commands::Bench(b) => match &mut b.command {
            Some(BenchCommand::JudgeEval(a)) => engines(&mut a.engines, user),
            Some(BenchCommand::Eval(a)) => generation(&mut a.backend, &mut a.generation, user),
            Some(BenchCommand::Refusal(a)) => generation(&mut a.backend, &mut a.generation, user),
            _ => {}
        },
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::Parser;

    fn parse(args: &[&str]) -> Commands {
        config::clear_machine_env();
        Cli::try_parse_from(std::iter::once("surgeon").chain(args.iter().copied()))
            .unwrap()
            .command
    }

    fn gpu_user() -> BackendConfig {
        BackendConfig {
            backend: Some(Backend::Hipfire),
            batch_size: Some(6),
            hipfire_url: Some("http://127.0.0.1:11435".into()),
            ..Default::default()
        }
    }

    const EVAL: [&str; 7] = [
        "bench",
        "eval",
        "--model",
        "m",
        "--dataset",
        "d.jsonl",
        "--limit",
    ];

    #[test]
    fn the_user_file_fills_what_the_flags_left_out() {
        let mut cmd = parse(&[EVAL.as_slice(), &["30"]].concat());
        apply_with(&mut cmd, &gpu_user()).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::Eval(a)) = b.command else {
            panic!()
        };
        assert_eq!(a.backend, Some(Backend::Hipfire));
        assert_eq!(a.generation.batch_size, Some(6));
        assert_eq!(
            a.generation.engines.hipfire_url.as_deref(),
            Some("http://127.0.0.1:11435")
        );
        assert_eq!(a.generation.options().batch_size, 6);

        // `surgeon eval` and the judge's engine locations come from the same file.
        let mut cmd = parse(&["eval", "--model", "m", "--prompts", "p"]);
        apply_with(&mut cmd, &gpu_user()).unwrap();
        let Commands::Eval(e) = cmd else { panic!() };
        assert_eq!(
            (e.backend.backend, e.backend.batch_size),
            (Some(Backend::Hipfire), Some(6))
        );
        let mut cmd = parse(&["bench", "judge-eval", "--labels", "l.json"]);
        apply_with(&mut cmd, &gpu_user()).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::JudgeEval(j)) = b.command else {
            panic!()
        };
        assert_eq!(j.engines.hipfire_url, gpu_user().hipfire_url);
    }

    #[test]
    fn flags_win_and_the_default_is_auto_without_a_file() {
        let mut cmd = parse(
            &[
                EVAL.as_slice(),
                &["30", "--backend", "native", "--batch-size", "2"],
            ]
            .concat(),
        );
        apply_with(&mut cmd, &gpu_user()).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::Eval(a)) = b.command else {
            panic!()
        };
        // Native: the flag's batch applies.
        assert_eq!(a.backend, Some(Backend::Native));
        assert_eq!(a.generation.batch_size, Some(2));

        let mut cmd = parse(&[EVAL.as_slice(), &["30"]].concat());
        apply_with(&mut cmd, &BackendConfig::default()).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::Eval(a)) = b.command else {
            panic!()
        };
        assert_eq!(
            a.backend,
            Some(Backend::Auto),
            "the GPU's engine by default"
        );
        assert_eq!(
            a.generation.options(),
            crate::bench::generation::GenOptions::default()
        );

        let mut cmd = parse(&["bench", "refusal", "--model", "m", "--prompts", "p"]);
        apply_with(&mut cmd, &BackendConfig::default()).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::Refusal(a)) = b.command else {
            panic!()
        };
        assert_eq!(a.backend, Some(Backend::Auto), "never the CPU by default");
    }

    #[test]
    fn the_engine_locations_reach_the_flags_on_every_os() {
        let user = BackendConfig {
            backend: Some(Backend::MistralRs),
            batch_size: Some(4),
            mistralrs_bin: Some("mistralrs-server".into()),
            hipfire_url: Some("http://127.0.0.1:11435".into()),
            ..Default::default()
        };
        let mut cmd = parse(&[EVAL.as_slice(), &["30"]].concat());
        apply_with(&mut cmd, &user).unwrap();
        let Commands::Bench(b) = cmd else { panic!() };
        let Some(BenchCommand::Eval(a)) = b.command else {
            panic!()
        };
        assert_eq!(a.backend, Some(Backend::MistralRs));
        assert_eq!(a.generation.batch_size, Some(4), "a GPU server's knob");
        assert_eq!(a.generation.engines.mistralrs_bin, user.mistralrs_bin);
        assert_eq!(a.generation.engines.hipfire_url, user.hipfire_url);
        // hipfire is no longer refused up front, Windows included: the daemon decides.
        let mut cmd = parse(&[EVAL.as_slice(), &["30", "--backend", "hipfire"]].concat());
        apply_with(&mut cmd, &BackendConfig::default()).unwrap();
    }

    #[test]
    fn labels_show_the_real_backend() {
        assert_eq!(describe("native", 1), "native-cpu");
        assert_eq!(describe("hipfire", 1), "hipfire");
        assert_eq!(describe("mistralrs", 6), "mistralrs (batch=6)");
    }
}
