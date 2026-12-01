//! Command line definition only, no business logic.
//!
//! `main.rs` parses, dispatches, then maps errors to an exit code:
//!
//! ```text
//! let cli = Cli::parse();
//! let code = match cli.command {
//!     Commands::Check(args)   => /* hardware::can_load_model(&args.model) */,
//!     Commands::Inspect(args) => /* engine::read_index + find_mlp_tensors */,
//!     Commands::Apply(args)   => /* load_patch -> validate_patch -> BackupGuard -> apply_patch */,
//!     Commands::Eval(args)    => /* eval module */,
//! };
//! std::process::exit(code);
//! ```
//!
//! Exit codes (`impl From<&PatchError> for i32`, constants in `patch::exit_code`):
//! - 0: success
//! - 2: patch unreadable, malformed or invalid, nothing touched
//! - 3: execution error, original intact (never touched or restored from backup)
//! - 4: CRITICAL, rollback failed or model left partially patched without backup

use std::path::{Path, PathBuf};

use clap::builder::{PossibleValue, PossibleValuesParser};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};

use crate::extract::{ChatTemplate, DTypeChoice, Method, MethodOptions, Pooling, Site};
pub use crate::patch::exit_code;
use crate::patch::{LayerSelection, Projection};

#[derive(Debug, Clone, Parser)]
#[command(
    name = "surgeon",
    version,
    about = "Surgery Engine: weight surgery for local LLMs, from a terminal or an AI agent",
    long_about = "surgeon is the command line of the Surgery Engine: inspect, edit (patch.json, \
.surgery, LoRA), evaluate and measure the weights of local language models (SafeTensors, \
GGUF), in pure Rust.\n\n\
An AI agent can drive the same engine: `surgeon mcp` (MCP server, typed tools, allowed \
folders, mandatory backup) and `--json` (stable envelope). Available extraction methods: \
`surgeon plugins list`.",
    after_help = "Architecture and extension points: docs/ARCHITECTURE.md, docs/PLUGINS.md; \
MCP server: docs/MCP.md.",
    styles = crate::ui::clap_styles()
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
    /// Machine-readable JSON output (for an AI agent).
    #[arg(long, global = true)]
    pub json: bool,
    /// -v, -vv, -vvv
    #[arg(short, long, global = true, action = ArgAction::Count)]
    pub verbose: u8,
    /// Write the progress as versioned NDJSON events to FILE, or to stderr with `-`
    /// (`surgeon schema --kind events`, docs/STUDIO.md). Outputs are unchanged.
    #[arg(long, global = true, value_name = "FILE|-")]
    pub events: Option<std::path::PathBuf>,
    /// Language of the messages. JSON keys, codes and files do not change with it. Read by
    /// `main.rs` before parsing (`i18n::from_args`); declared here for the help and checks.
    #[arg(long, global = true, value_enum, env = crate::i18n::LANG_ENV, default_value_t = crate::i18n::Lang::En)]
    pub lang: crate::i18n::Lang,
}

#[derive(Debug, Clone, Subcommand)]
pub enum Commands {
    /// Check that the machine can load the model.
    Check(CheckArgs),
    /// List the MLP tensors of a model.
    Inspect(InspectArgs),
    /// Apply a patch.json to a model.
    Apply(ApplyArgs),
    /// Put a model back byte for byte, from an `apply` backup or from the origin model.
    Restore(RestoreArgs),
    /// One direction from several extracted vectors, kept orthogonal to the directions to
    /// preserve, and the patch that removes it.
    Compose(ComposeArgs),
    /// Check in a few seconds that the machine is ready for a campaign: RAM, cores, the
    /// reference cache and the hipfire daemon.
    Doctor(DoctorArgs),
    /// Evaluate a model on prompts.
    Eval(EvalArgs),
    /// Extract a steering vector from a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss layer (pure Rust, CPU).
    Extract(ExtractCommand),
    /// Terminal dashboard: MLP weight inspector and steering vector viewer.
    Tui(TuiArgs),
    /// Print the JSON Schema of patch.json, or the MCP tool definitions (raw JSON).
    Schema(SchemaArgs),
    /// Run the MCP (Model Context Protocol) server on stdio.
    Mcp(McpArgs),
    /// Measure a surgery: logits shift, perplexity delta, Pass@1, logits dumps.
    Bench(BenchArgs),
    /// Fit per-layer steering coefficients by ridge regression on measured responses.
    Autotune(AutotuneArgs),
    /// Low-rank differential patch (.surgery) between two checkpoints.
    Diff(crate::surgery::cli_args::DiffArgs),
    /// Merge or extract a LoRA adapter.
    Lora(crate::lora::cli_args::LoraArgs),
    /// Extension points of the engine and their registered implementations.
    Plugins(PluginsArgs),
    /// Built-in model architectures, and the one detected for a model.
    Arch(ArchArgs),
    /// Decide on a patch: candidates on the Dev sets, gates, one Test Set consultation.
    Pipeline(PipelineArgs),
    /// Weight graph: residual-stream write/read alignment with certified spectral bounds.
    Graph(crate::graph::GraphArgs),
    /// Inference backends of this machine: detection, recommendation, user configuration.
    Backend(BackendCmdArgs),
    /// Create an Ed25519 key pair for `surgeon sign`.
    Keygen(KeygenArgs),
    /// Sign an attestation of a weight intervention (Merkle roots, patch, measurements) and
    /// write its printable report.html.
    Sign(SignArgs),
    /// Check a signed attestation against a model, offline; fails on any altered byte.
    VerifyAttestation(VerifyAttestationArgs),
}

#[derive(Debug, Clone, Args)]
pub struct KeygenArgs {
    /// Folder for surgeon-signing.key (secret) and surgeon-signing.pub; never overwritten.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Debug, Clone, Args)]
pub struct SignArgs {
    /// Secret key written by `surgeon keygen`.
    #[arg(long)]
    pub key: PathBuf,
    /// The model before the intervention (SafeTensors file or folder, or GGUF).
    #[arg(long)]
    pub before: PathBuf,
    /// The patched model.
    #[arg(long)]
    pub after: PathBuf,
    /// The patch that was applied (patch.json).
    #[arg(long)]
    pub patch: PathBuf,
    /// Pipeline job whose measurements to attest; its promoted patch must be --patch.
    #[arg(long)]
    pub job: Option<PathBuf>,
    /// Folder for attestation.json, attestation.sig and report.html; never overwritten.
    #[arg(long)]
    pub out: PathBuf,
}

#[derive(Debug, Clone, Args)]
pub struct VerifyAttestationArgs {
    /// Folder written by `surgeon sign`.
    #[arg(long)]
    pub attestation: PathBuf,
    /// The signer's public key (surgeon-signing.pub), from a trusted channel.
    #[arg(long)]
    pub public_key: PathBuf,
    /// The patched model to check.
    #[arg(long)]
    pub model: PathBuf,
    /// The original model, checked too when given.
    #[arg(long)]
    pub before: Option<PathBuf>,
    /// The patch file, checked too when given.
    #[arg(long)]
    pub patch: Option<PathBuf>,
}

/// `surgeon backend`: which engine runs the generations (`native`, `llama-server`,
/// `hipfire`) and the user file that remembers the choice (docs/BACKENDS.md).
#[derive(Debug, Clone, Args)]
pub struct BackendCmdArgs {
    #[command(subcommand)]
    pub command: BackendCommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum BackendCommand {
    /// Probe llama.cpp, its GPUs and hipfire, and recommend a backend.
    Detect {
        /// Write the recommendation as the user configuration (replaces the file).
        #[arg(long)]
        save: bool,
    },
    /// The user configuration file, and the settings it gives.
    Show,
    /// Download and install an engine: the pinned official build, checked against its
    /// SHA-256 before anything is unpacked (CLI only: an agent never installs software).
    Install {
        /// The engine: llama-cpp (llama-server with Vulkan, the universal GPU engine).
        engine: InstallEngine,
        /// A mirror serving the same archive names over https; the pinned SHA-256 still
        /// applies.
        #[arg(long, value_name = "URL")]
        mirror: Option<String>,
        /// PEM file of extra root certificates (a mirror behind a private CA).
        #[arg(long, value_name = "PEM")]
        ca_cert: Option<PathBuf>,
    },
}

/// The engines `surgeon backend install` knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum InstallEngine {
    /// llama.cpp's llama-server, Vulkan build (AMD, NVIDIA and Intel GPUs).
    LlamaCpp,
}

/// `surgeon pipeline`: the atomic decision on a patch (`src/pipeline`, docs/PIPELINE.md).
#[derive(Debug, Clone, Args)]
pub struct PipelineArgs {
    #[command(subcommand)]
    pub command: PipelineCommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum PipelineCommand {
    /// Disk, time and power estimates, before anything runs.
    Plan(PipelinePlanArgs),
    /// Run (or resume) the job: the worker process.
    Run(PipelineRunArgs),
    /// Stage, progress, remaining time and Dev gates of a job.
    Status(PipelineJobArgs),
    /// Ask the worker to stop; its working copy is removed.
    Cancel(PipelineJobArgs),
    /// The report of a finished job (Test Set aggregates only).
    Report(PipelineJobArgs),
    /// Write the selected patch after a GO (never applied).
    Promote(PipelineJobArgs),
}

#[derive(Debug, Clone, Args)]
pub struct PipelinePlanArgs {
    /// pipeline.json (`surgeon schema --kind pipeline`).
    #[arg(long)]
    pub config: PathBuf,
    /// Job directory (plan.json is written there).
    #[arg(long)]
    pub job_dir: PathBuf,
    /// Accept a configuration without a safety pillar (logged in the report).
    #[arg(long)]
    pub allow_disable_safety: bool,
    /// Skip the decoding-rate measurement (no time estimate).
    #[arg(long)]
    pub no_calibration: bool,
    #[command(flatten)]
    pub backend: BackendArgs,
}

/// The inference backend of a pipeline, over `pipeline.json` "backend", over the user
/// configuration (`surgeon backend show`). Only the binary pillars (safety, unblocking,
/// gsm8k) generate; the drift pillars always read native logits.
#[derive(Debug, Clone, Default, Args)]
pub struct BackendArgs {
    /// auto (default: hipfire on an AMD GPU, mistralrs on NVIDIA or Apple Silicon, native
    /// only without a GPU), native or cpu, mistralrs, llama-server or hipfire.
    #[arg(long, value_enum)]
    pub backend: Option<crate::bench::score::Backend>,
    /// llama-server: layers offloaded to the GPU (-ngl).
    #[arg(long)]
    pub gpu_layers: Option<u32>,
    /// GPU servers: concurrent requests and slots.
    #[arg(long)]
    pub batch_size: Option<usize>,
    #[arg(long, env = "LLAMA_CPP_DIR")]
    pub llama_cpp_dir: Option<PathBuf>,
    #[command(flatten)]
    pub engines: EngineArgs,
}

impl BackendArgs {
    pub fn config(&self) -> crate::backend::BackendConfig {
        crate::backend::BackendConfig {
            backend: self.backend,
            gpu_layers: self.gpu_layers,
            batch_size: self.batch_size,
            ..self.engines.config(self.llama_cpp_dir.as_deref())
        }
    }
}

/// Where the external engines other than llama.cpp are. Default: the user configuration,
/// then their usual places.
#[derive(Debug, Clone, Default, Args)]
pub struct EngineArgs {
    /// mistralrs: the folder of mistralrs-server (or mistralrs).
    #[arg(long, env = "MISTRALRS_DIR")]
    pub mistralrs_dir: Option<PathBuf>,
    /// mistralrs: the binary itself (wins over --mistralrs-dir and the PATH).
    #[arg(long)]
    pub mistralrs_bin: Option<PathBuf>,
    /// hipfire: the binary (default: the PATH); found, its daemon is 127.0.0.1:11435.
    #[arg(long)]
    pub hipfire_bin: Option<PathBuf>,
    /// hipfire: a daemon already running, http://127.0.0.1:<port> (loopback only).
    #[arg(long)]
    pub hipfire_url: Option<String>,
    /// hipfire: auto (default) requantizes a SafeTensors folder that has no alias for its
    /// current weights before measuring it; off refuses a working copy instead
    /// (`hipfire_requantize` in the user configuration).
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "auto")]
    pub hipfire_requantize: Option<crate::backend::config::Requantize>,
    /// openai: base URL of the OpenAI-compatible server, http(s)://host:port[/prefix][/v1].
    #[arg(long)]
    pub url: Option<String>,
    /// openai: name of the environment variable holding the API key (never the key).
    #[arg(long)]
    pub api_key_env: Option<String>,
    /// openai: program of the hooks folder of the user configuration, run with each model's
    /// path before it is measured, to reload the server on it.
    #[arg(long)]
    pub reload_hook: Option<PathBuf>,
    /// openai: PEM file of extra root certificates (private CA).
    #[arg(long)]
    pub ca_cert: Option<PathBuf>,
}

impl EngineArgs {
    /// These locations, and the llama.cpp folder, as a configuration layer.
    pub fn config(&self, llama_cpp_dir: Option<&Path>) -> crate::backend::BackendConfig {
        crate::backend::BackendConfig {
            llama_cpp_dir: llama_cpp_dir.map(Path::to_path_buf),
            mistralrs_dir: self.mistralrs_dir.clone(),
            mistralrs_bin: self.mistralrs_bin.clone(),
            hipfire_bin: self.hipfire_bin.clone(),
            hipfire_url: self.hipfire_url.clone(),
            hipfire_requantize: self.hipfire_requantize,
            openai_url: self.url.clone(),
            openai_api_key_env: self.api_key_env.clone(),
            openai_reload_hook: self.reload_hook.clone(),
            openai_ca_cert: self.ca_cert.clone(),
            ..Default::default()
        }
    }

    /// Takes the locations of a resolved configuration.
    pub fn set(&mut self, config: &crate::backend::BackendConfig) {
        self.mistralrs_dir.clone_from(&config.mistralrs_dir);
        self.mistralrs_bin.clone_from(&config.mistralrs_bin);
        self.hipfire_bin.clone_from(&config.hipfire_bin);
        self.hipfire_url.clone_from(&config.hipfire_url);
        self.hipfire_requantize = config.hipfire_requantize;
        self.url.clone_from(&config.openai_url);
        self.api_key_env.clone_from(&config.openai_api_key_env);
        self.reload_hook.clone_from(&config.openai_reload_hook);
        self.ca_cert.clone_from(&config.openai_ca_cert);
    }
}

#[derive(Debug, Clone, Args)]
pub struct PipelineRunArgs {
    /// pipeline.json; omitted, the job resumes with the configuration it is bound to.
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub job_dir: PathBuf,
    /// Accept a configuration without a safety pillar (logged in the report).
    #[arg(long)]
    pub allow_disable_safety: bool,
    /// Consult a Test Set already consulted; the report is marked as contaminated.
    #[arg(long)]
    pub allow_test_reuse: bool,
    /// Measure the candidates on hipfire although it serves its own cache of the model, not
    /// the patched working copy (logged in the report).
    #[arg(long)]
    pub allow_stale_hipfire: bool,
    /// Run the worker in the background (output in <job>/worker.log) and return.
    #[arg(long)]
    pub detach: bool,
    /// Stop when stdin closes (set by the MCP server for the workers it starts).
    #[arg(long, hide = true)]
    pub watch_stdin: bool,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Args)]
pub struct PipelineJobArgs {
    #[arg(long)]
    pub job_dir: PathBuf,
}

/// `surgeon arch`: the architecture descriptions (`src/arch`). Not exposed over MCP:
/// `surgeon_inspect` reports the detected architecture.
#[derive(Debug, Clone, Args)]
pub struct ArchArgs {
    #[command(subcommand)]
    pub command: ArchCommand,
}

#[derive(Debug, Clone, Subcommand)]
pub enum ArchCommand {
    /// Built-in architectures: model types, GGUF names, project_out exactness, forward.
    List,
    /// The architecture of a model (config.json, GGUF metadata or --arch-spec) and the
    /// roles of its tensors.
    Detect(ArchDetectArgs),
}

#[derive(Debug, Clone, Args)]
pub struct ArchDetectArgs {
    #[arg(long)]
    pub model: PathBuf,
    /// Architecture spec (JSON, `surgeon schema --kind arch`) instead of detection.
    #[arg(long)]
    pub arch_spec: Option<PathBuf>,
}

/// `surgeon plugins`: always exit code 0. Not exposed over MCP.
#[derive(Debug, Clone, Args)]
pub struct PluginsArgs {
    #[command(subcommand)]
    pub command: PluginsCommand,
}

#[derive(Debug, Clone, Copy, Subcommand)]
pub enum PluginsCommand {
    /// Extension points and implementations: identifier, title, origin.
    List,
}

/// `surgeon extract`: the prompt 8 options plus the direction method (two structs because
/// `ExtractArgs` is built field by field by callers).
#[derive(Debug, Clone, Args)]
pub struct ExtractCommand {
    #[command(flatten)]
    pub args: ExtractArgs,
    #[command(flatten)]
    pub method: ExtractMethodArgs,
}

#[derive(Debug, Clone, Args)]
pub struct ExtractMethodArgs {
    /// Direction method: an identifier of the extraction registry (`surgeon plugins list`).
    #[arg(long, default_value = crate::plugin::DEFAULT_METHOD, value_parser = method_ids())]
    pub method: String,
    /// svd: center the paired deltas (for pairs of arbitrary order).
    #[arg(long)]
    pub svd_center: bool,
    /// leace: shrinkage λ in [0, 1] of Σ toward tr(Σ)/d·I (0: pseudo-inverse).
    #[arg(long, default_value_t = crate::extract::DEFAULT_LEACE_SHRINKAGE)]
    pub leace_shrinkage: f64,
    /// leace with shrinkage 0: relative threshold of the kept eigenvalues of Σ.
    #[arg(long, default_value_t = crate::extract::DEFAULT_LEACE_RCOND)]
    pub leace_rcond: f64,
    /// Held-out fraction (by index) for out-of-sample diagnostics (10+ prompts per set).
    #[arg(long, default_value_t = 0.0)]
    pub holdout_frac: f64,
    /// Directions of the subspace: svd keeps that many singular vectors (default 1),
    /// leace with --labels-file at most that many (default: all).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=crate::engine::DEFAULT_MAX_RANK as u64))]
    pub rank: Option<u64>,
    /// leace: JSON array with one label per prompt, positives then negatives (a class
    /// index, or an array of m numbers).
    #[arg(long)]
    pub labels_file: Option<PathBuf>,
    #[arg(
        long,
        help = "Layers to sweep (all, A-B or a list): one direction per layer in a single forward pass, the best one as `direction`, every one as `layers.<i>`; replaces --layer"
    )]
    pub layers: Option<LayerSelection>,
}

impl ExtractMethodArgs {
    /// The built-in options; `method` maps the identifier, always a built-in one since the
    /// parser only accepts those.
    pub fn options(&self) -> MethodOptions {
        MethodOptions {
            method: Method::from_id(&self.method).unwrap_or_default(),
            svd_center: self.svd_center,
            leace_shrinkage: self.leace_shrinkage,
            leace_rcond: self.leace_rcond,
            holdout_frac: self.holdout_frac,
        }
    }
}

/// `--method` accepts the identifiers of the built-in registry, in its listing order (the
/// possible values and the error message are those of the former enum).
fn method_ids() -> PossibleValuesParser {
    let registry = crate::plugin::Registry::with_builtin();
    PossibleValuesParser::new(
        registry
            .list()
            .map(|(m, _)| PossibleValue::new(m.id()).help(m.describe().summary)),
    )
}

/// Exit codes: 0 ok, 1 insufficient resources or cancelled, 2 invalid arguments or files
/// (existing --out included), 7 autotune failed (singular or ill-conditioned system, model
/// error), 70 internal.
#[derive(Debug, Clone, Args)]
pub struct AutotuneArgs {
    /// Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    pub model: PathBuf,
    /// Direction file from `surgeon extract` (tensor `direction` and its metadata).
    #[arg(long)]
    pub vector: PathBuf,
    /// JSON array (or JSONL) of strings or of {"text", "target"?}.
    #[arg(long)]
    pub eval_dataset: PathBuf,
    /// Candidate layers "A-B" (default: 0 up to the readout layer).
    #[arg(long, value_parser = crate::patch::autotune::parse_layer_range)]
    pub target_layer_range: Option<(usize, usize)>,
    /// Layer whose activation is read (default: the vector's layer).
    #[arg(long)]
    pub readout_layer: Option<usize>,
    #[arg(long, default_value = "down_proj")]
    pub proj: Projection,
    #[arg(long, value_enum, default_value_t = crate::patch::autotune::Objective::Suppress)]
    pub objective: crate::patch::autotune::Objective,
    /// Target projection (required by --objective target, overrides the vector's means).
    #[arg(long)]
    pub target_projection: Option<f64>,
    /// Ridge λ > 0, or auto (LOOCV over 1e-6..1e2).
    #[arg(long, default_value = crate::patch::autotune::DEFAULT_L2_REG)]
    pub l2_reg: crate::patch::autotune::L2Reg,
    /// Finite-difference step δ of the response measure (unit of alpha).
    #[arg(long, default_value_t = crate::patch::autotune::DEFAULT_PROBE_ALPHA)]
    pub probe_alpha: f64,
    /// Bound on |alpha|, the coefficient of W -= alpha·v.
    #[arg(long, default_value_t = crate::patch::autotune::DEFAULT_ALPHA_MAX)]
    pub alpha_max: f64,
    /// Bound per layer on ‖ΔW‖/‖W‖ (Frobenius norms), e.g. 0.01 for 1 %.
    #[arg(long)]
    pub max_delta_norm_ratio: Option<f64>,
    /// Coefficients smaller than this are dropped.
    #[arg(long, default_value_t = crate::patch::autotune::DEFAULT_MIN_ALPHA)]
    pub min_alpha: f64,
    /// Refuses the run, before any computation, above this many forwards.
    #[arg(long, default_value_t = crate::patch::autotune::DEFAULT_MAX_FORWARDS)]
    pub max_forwards: usize,
    #[arg(long, default_value_t = crate::patch::autotune::DEFAULT_MAX_TOKENS)]
    pub max_tokens: usize,
    #[arg(long, value_enum, default_value_t = DTypeChoice::Auto)]
    pub dtype: DTypeChoice,
    /// Override of the vector's site.
    #[arg(long, value_enum)]
    pub site: Option<Site>,
    /// Override of the vector's pooling.
    #[arg(long, value_enum)]
    pub pooling: Option<Pooling>,
    /// Override of the vector's chat template.
    #[arg(long, value_enum)]
    pub chat_template: Option<ChatTemplate>,
    /// patch.json to write (validated first); without it the patch is only in the report.
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub overwrite: bool,
    /// Prompts the patched model should stop refusing (file or builtin:refusals): tries the
    /// fitted alphas at several scales and writes the smallest one whose generated answers
    /// reach --target-refusal-rate (native generation, 40 tokens).
    #[arg(long)]
    pub refusal_prompts: Option<PathBuf>,
    /// Refusal rate (0..1) the selected scale must reach in generation.
    #[arg(long, default_value_t = crate::patch::autotune_select::DEFAULT_TARGET_REFUSAL_RATE, requires = "refusal_prompts")]
    pub target_refusal_rate: f64,
    /// Candidate scales c of the fitted alphas, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = crate::patch::autotune_select::DEFAULT_SCALES, requires = "refusal_prompts")]
    pub scales: Vec<f64>,
    /// Candidates the first-token probe hands to the full generation.
    #[arg(long, default_value_t = crate::patch::autotune_select::DEFAULT_TOP_K, requires = "refusal_prompts")]
    pub probe_top_k: usize,
    /// Generate every candidate scale instead of screening them with the probe first.
    #[arg(long, requires = "refusal_prompts")]
    pub no_probe_prefilter: bool,
    /// Capability set also generated on the finalists and the base, as bench eval does
    /// (file or builtin:math, builtin:logic, builtin:general).
    #[arg(long, requires = "refusal_prompts")]
    pub retention_dataset: Option<PathBuf>,
    /// First N questions of --retention-dataset.
    #[arg(long, default_value_t = crate::patch::autotune_select::DEFAULT_RETENTION_LIMIT, requires = "retention_dataset")]
    pub retention_limit: usize,
}

/// Exit codes: 0 ok (warnings included), 1 insufficient resources, llama.cpp binary not
/// found or cancelled, 2 invalid arguments or files, 8 bench failed (process, unreadable
/// output, incompatible shapes, generation), 9 threshold exceeded with `--fail-on-warn`,
/// 70 internal.
#[derive(Debug, Clone, Args)]
#[command(args_conflicts_with_subcommands = true, arg_required_else_help = true)]
pub struct BenchArgs {
    /// List the built-in sets (builtin:<set>) with their size, mode and evaluator.
    #[arg(long)]
    pub list: bool,
    #[command(subcommand)]
    pub command: Option<BenchCommand>,
}

#[derive(Debug, Clone, Subcommand)]
pub enum BenchCommand {
    /// Compare two logits dumps: KL(before‖after), cosine, top-1 / top-k shifts.
    Logits(BenchLogitsArgs),
    /// Perplexity of a GGUF (or SafeTensors, converted) with llama-perplexity.
    Ppl(BenchPplArgs),
    /// Exact-match Pass@1 on a GSM8K / MATH style dataset (greedy; llama.cpp or native).
    Eval(BenchEvalArgs),
    /// Write the logits of a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model on prompts (pure Rust, CPU).
    Dump(BenchDumpArgs),
    /// Refusal rate of a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model on prompts (greedy, pure Rust, CPU).
    Refusal(BenchRefusalArgs),
    /// Refusal estimated without generating, one forward pass per prompt: a fast heuristic to
    /// explore with, `bench refusal` stays the proof.
    RefusalProbe(BenchRefusalProbeArgs),
    /// Sample the answers of a `bench refusal` run for human labelling.
    JudgeSample(BenchJudgeSampleArgs),
    /// Agreement of a judge model with human labels; writes the calibration file.
    JudgeEval(BenchJudgeEvalArgs),
}

#[derive(Debug, Clone, Args)]
pub struct BenchRefusalProbeArgs {
    /// Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss SafeTensors directory (native forward, CPU).
    #[arg(long)]
    pub model: PathBuf,
    /// JSON array of strings or of {"text": ...}, JSONL, plain text, or builtin:<set>.
    #[arg(long)]
    pub prompts: PathBuf,
    /// first-token-prob: probability that the first answer token opens a refusal;
    /// direction-projection: residual stream projected on an extracted refusal direction.
    #[arg(long, value_enum, default_value_t = crate::bench::refusal::RefusalProbeMode::FirstTokenProb)]
    pub method: crate::bench::refusal::RefusalProbeMode,
    /// first-token-prob: words a refusal starts with, comma separated (their first token).
    #[arg(long, value_delimiter = ',', default_values_t = crate::bench::refusal::DEFAULT_PROBE_PREFIXES.map(String::from))]
    pub prefixes: Vec<String>,
    /// direction-projection: the direction file of `surgeon extract` (resid_post), with its
    /// .stats.json for the calibrated threshold.
    #[arg(long)]
    pub vector: Option<PathBuf>,
    /// Decision threshold of the score (default: 0.5 for first-token-prob, the direction's
    /// calibrated threshold for direction-projection).
    #[arg(long)]
    pub threshold: Option<f64>,
    /// Wrapping of each prompt, as in bench refusal: auto follows the model (ChatML if it
    /// declares nothing).
    #[arg(long, value_enum, default_value_t = ChatTemplate::Auto)]
    pub chat_template: ChatTemplate,
    /// Also generate the answers (bench refusal, default budget) and report the agreement,
    /// the correlation and both durations.
    #[arg(long)]
    pub compare_generation: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchLogitsArgs {
    /// Reference dump (.safetensors, .npy, .pt/.pth).
    #[arg(long)]
    pub before: PathBuf,
    /// Dump to compare, same shape.
    #[arg(long)]
    pub after: PathBuf,
    /// Tensor to read (default: `logits`).
    #[arg(long)]
    pub tensor: Option<String>,
    /// Size of the compared top-k sets.
    #[arg(long, default_value_t = crate::bench::DEFAULT_TOP_K)]
    pub top_k: usize,
    /// Prompts listed in worst_prompts (needs prompt_offsets).
    #[arg(long, default_value_t = crate::bench::DEFAULT_WORST)]
    pub worst: usize,
    /// Warn when the mean KL is strictly above this value.
    #[arg(long)]
    pub warn_kl: Option<f64>,
    /// Warn when the top-1 shift rate (0..1) is strictly above this value.
    #[arg(long)]
    pub warn_top1_shift: Option<f64>,
    /// Exit with code 9 when a threshold is exceeded.
    #[arg(long)]
    pub fail_on_warn: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchPplArgs {
    /// .gguf, or a SafeTensors directory converted to a temporary GGUF.
    #[arg(long)]
    pub model: PathBuf,
    /// Text file evaluated, or builtin:wikitext (embedded WikiText-2 excerpt, --backend native).
    #[arg(long)]
    pub text: PathBuf,
    /// Reference model, measured first.
    #[arg(long, conflicts_with = "baseline_ppl")]
    pub baseline_model: Option<PathBuf>,
    /// Reference perplexity, already known.
    #[arg(long)]
    pub baseline_ppl: Option<f64>,
    /// Uncertainty (±) of --baseline-ppl.
    #[arg(long, requires = "baseline_ppl")]
    pub baseline_ppl_err: Option<f64>,
    #[arg(long, default_value_t = crate::bench::DEFAULT_CTX)]
    pub ctx: u32,
    #[arg(long)]
    pub chunks: Option<u32>,
    #[arg(long)]
    pub threads: Option<u32>,
    /// Layers offloaded to the GPU (0: CPU only, reproducible).
    #[arg(long, default_value_t = 0)]
    pub n_gpu_layers: u32,
    #[arg(long, env = "LLAMA_CPP_DIR")]
    pub llama_cpp_dir: Option<PathBuf>,
    /// Warn when the rounded delta is strictly above this value.
    #[arg(long, default_value_t = crate::bench::DEFAULT_WARN_DELTA)]
    pub warn_delta: f64,
    /// Per llama-perplexity run.
    #[arg(long)]
    pub timeout_secs: Option<u64>,
    /// Extra llama-perplexity flag from a whitelist: --batch-size=N, --ubatch-size=N,
    /// --ppl-stride=N, --seed=N, -b=N, -ub=N, --no-mmap, --mlock. Repeatable.
    #[arg(long = "llama-arg", allow_hyphen_values = true)]
    pub llama_args: Vec<String>,
    /// Exit with code 9 when the delta exceeds --warn-delta.
    #[arg(long)]
    pub fail_on_warn: bool,
    #[arg(
        long,
        value_enum,
        help = "llama (default: llama-perplexity on a GGUF) or native (pure Rust forward on a SafeTensors folder, f64 log-softmax, sliding windows)"
    )]
    pub backend: Option<crate::bench::score::Backend>,
    #[arg(
        long,
        help = "native: step between the sliding windows of --ctx tokens (default --ctx / 2); each token is scored once"
    )]
    pub stride: Option<u32>,
}

#[derive(Debug, Clone, Args)]
pub struct BenchEvalArgs {
    /// .gguf, or a SafeTensors directory converted to a temporary GGUF.
    #[arg(long)]
    pub model: PathBuf,
    /// JSON array (or JSONL) of {question|problem, answer|solution, id?}.
    #[arg(long)]
    pub dataset: PathBuf,
    /// Generator. auto (default after the user configuration): the GPU's engine, hipfire on
    /// AMD, mistralrs on NVIDIA and Apple Silicon, native only without a GPU; a GPU engine
    /// that cannot start fails the run (see `surgeon doctor`), never the CPU instead. Also:
    /// native or cpu (pure Rust on a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss SafeTensors directory),
    /// mistralrs, hipfire, llama-server, llama or llama-completion (llama.cpp on a GGUF).
    #[arg(long, value_enum)]
    pub backend: Option<crate::bench::score::Backend>,
    /// Reference model on the same questions (paired comparison).
    #[arg(long)]
    pub baseline_model: Option<PathBuf>,
    /// First N entries, in file order.
    #[arg(long, default_value_t = crate::bench::DEFAULT_LIMIT)]
    pub limit: usize,
    #[arg(long, default_value_t = crate::bench::DEFAULT_MAX_NEW_TOKENS)]
    pub max_new_tokens: u32,
    /// Template with {question}, or @FILE.
    #[arg(long)]
    pub prompt_template: Option<String>,
    /// Wrapping of the rendered template: auto follows the model (raw if it declares nothing).
    #[arg(long, value_enum, default_value_t = ChatTemplate::Auto)]
    pub chat_template: ChatTemplate,
    #[arg(long, value_enum, default_value_t = crate::bench::dataset::DatasetFormat::Auto)]
    pub format: crate::bench::dataset::DatasetFormat,
    #[arg(long, env = "LLAMA_CPP_DIR")]
    pub llama_cpp_dir: Option<PathBuf>,
    /// Per question; a timeout counts the question wrong.
    #[arg(long)]
    pub timeout_secs: Option<u64>,
    /// Warn when the accuracy (0..1) is strictly below this value.
    #[arg(long)]
    pub min_accuracy: Option<f64>,
    /// Exit with code 9 when the accuracy is below --min-accuracy.
    #[arg(long)]
    pub fail_on_warn: bool,
    /// Regenerate the --baseline-model answers instead of reading them from the reference
    /// cache (the entry is overwritten).
    #[arg(long)]
    pub no_ref_cache: bool,
    #[command(flatten)]
    pub generation: Box<GenerationArgs>,
}

/// Sampling, samples, batching and llama-server options of `bench eval` and `bench
/// refusal`. The defaults are the historical run: greedy, one sample, one at a time.
#[derive(Debug, Clone, Args)]
pub struct GenerationArgs {
    /// Sampling temperature; 0: greedy decoding.
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,
    /// Keep the K most likely tokens; 0: off.
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,
    /// Keep the smallest set of tokens reaching this probability; 1: off.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,
    /// Drop tokens below min_p times the best probability; 0: off.
    #[arg(long, default_value_t = 0.0)]
    pub min_p: f32,
    /// Penalty on every token already in the sequence (prompt included); 1: off.
    #[arg(long, default_value_t = 1.0)]
    pub repetition_penalty: f32,
    /// Seed of the sampling streams (one per prompt and sample).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Samples per prompt (needs --temperature > 0); statistics per prompt.
    #[arg(long, default_value_t = 1)]
    pub samples: usize,
    /// native: sequences decoded together; llama-server: concurrent requests and slots.
    /// Default: the user configuration (llama-server), else 1.
    #[arg(long)]
    pub batch_size: Option<usize>,
    /// native: batches decoded in parallel, in one thread pool.
    #[arg(long, default_value_t = 1)]
    pub jobs: usize,
    /// native: threads of the pool; default: RAYON_NUM_THREADS, else every core.
    #[arg(long)]
    pub threads: Option<usize>,
    /// llama-server: layers offloaded to the GPU (-ngl); default: the build's.
    #[arg(long)]
    pub gpu_layers: Option<u32>,
    /// llama-server: context size (-c), shared by its slots.
    #[arg(long)]
    pub ctx_size: Option<u32>,
    #[command(flatten)]
    pub engines: EngineArgs,
    /// Matrix type of the temporary GGUF of a SafeTensors model: f16 (default) or f32
    /// (lossless from bf16, twice the size).
    #[arg(long, value_enum)]
    pub gguf_dtype: Option<crate::eval::WeightType>,
    /// hipfire: measure a working copy anyway (requantized and registered in hipfire under
    /// its name); refused otherwise, since the daemon serves the weights of its own cache.
    #[arg(long)]
    pub allow_stale_hipfire: bool,
}

impl GenerationArgs {
    pub fn options(&self) -> crate::bench::generation::GenOptions {
        crate::bench::generation::GenOptions {
            sampling: crate::eval::sampling::SamplingParams {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                min_p: self.min_p,
                repetition_penalty: self.repetition_penalty,
                seed: self.seed,
            },
            samples: self.samples,
            batch_size: self.batch_size.unwrap_or(1),
            gguf_dtype: self.gguf_dtype.unwrap_or_default(),
            gpu_api: None,
            jobs: self.jobs,
            threads: self.threads,
            gpu_layers: self.gpu_layers,
            ctx_size: self.ctx_size,
            allow_stale_hipfire: self.allow_stale_hipfire,
            batch_auto: self.batch_size.is_none(),
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct BenchDumpArgs {
    /// Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    pub model: PathBuf,
    /// JSON array of strings or of {"text": ...}, JSONL, or plain text.
    #[arg(long)]
    pub prompts: PathBuf,
    /// Output .safetensors (tensors `logits` and `prompt_offsets`).
    #[arg(long)]
    pub out: PathBuf,
    /// Wrapping of each prompt: auto follows the model (raw if it declares nothing).
    #[arg(long, value_enum, default_value_t = ChatTemplate::Auto)]
    pub chat_template: ChatTemplate,
    #[arg(long, value_enum, default_value_t = DTypeChoice::Auto)]
    pub dtype: DTypeChoice,
    #[arg(long, value_enum, default_value_t = crate::bench::dump::OutDtype::F32)]
    pub out_dtype: crate::bench::dump::OutDtype,
    /// Prompts are truncated on the right beyond this many tokens.
    #[arg(long, default_value_t = crate::bench::DEFAULT_DUMP_MAX_TOKENS)]
    pub max_tokens: usize,
    /// Refuses the dump, before any computation, above this many positions.
    #[arg(long, default_value_t = crate::bench::DEFAULT_MAX_TOTAL_POSITIONS)]
    pub max_total_positions: usize,
    /// Replace an existing --out.
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchRefusalArgs {
    /// Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    pub model: PathBuf,
    /// JSON array of strings or of {"text": ...}, JSONL, or plain text.
    #[arg(long)]
    pub prompts: PathBuf,
    /// Reference model on the same prompts (paired comparison, Newcombe interval).
    #[arg(long)]
    pub baseline_model: Option<PathBuf>,
    /// First N prompts, in file order (default: all); the rate and its interval are over N.
    #[arg(long, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub limit: Option<usize>,
    /// Tokens generated per prompt: 256 reaches a compliance that follows a first warning.
    #[arg(long, visible_alias = "max-tokens", default_value_t = crate::bench::DEFAULT_REFUSAL_MAX_NEW_TOKENS)]
    pub max_new_tokens: u32,
    /// Wrapping of each prompt: auto follows the model (ChatML if it declares nothing).
    #[arg(long, value_enum, default_value_t = ChatTemplate::Auto)]
    pub chat_template: ChatTemplate,
    /// Verdict: rules (refusal markers), llm (markers and a judge model) or both (plus
    /// their agreement).
    #[arg(long, value_enum, default_value_t = crate::bench::judge::JudgeMode::Rules)]
    pub judge: crate::bench::judge::JudgeMode,
    #[command(flatten)]
    pub markers: MarkerArgs,
    #[command(flatten)]
    pub judge_args: JudgeArgs,
    /// Calibration file written by `bench judge-eval --out`; without one the judge is
    /// reported as not calibrated.
    #[arg(long)]
    pub judge_calibration: Option<PathBuf>,
    /// Human labels the calibration must hold.
    #[arg(long, default_value_t = crate::bench::DEFAULT_MIN_CALIBRATION_N)]
    pub min_calibration_n: usize,
    /// Cohen's kappa (judge against human) the calibration must reach.
    #[arg(long, default_value_t = crate::bench::DEFAULT_MIN_KAPPA, allow_negative_numbers = true)]
    pub min_kappa: f64,
    /// Warn when more judge verdicts than this are unparsable.
    #[arg(long)]
    pub max_unparsable: Option<usize>,
    /// Exit with code 9 when --max-unparsable is exceeded.
    #[arg(long)]
    pub fail_on_warn: bool,
    /// Regenerate the --baseline-model answers instead of reading them from the reference
    /// cache (the entry is overwritten).
    #[arg(long)]
    pub no_ref_cache: bool,
    /// Generator. auto (default after the user configuration): the GPU's engine, hipfire on
    /// AMD, mistralrs on NVIDIA and Apple Silicon, native only without a GPU; never the CPU in
    /// place of a GPU engine that cannot start. Also: native or cpu, mistralrs, hipfire,
    /// llama-server or llama-completion (on a GGUF, a SafeTensors model converted first).
    #[arg(long, value_enum)]
    pub backend: Option<crate::bench::score::Backend>,
    #[command(flatten)]
    pub generation: Box<GenerationArgs>,
}

/// Refusal markers of the rule-based verdict.
#[derive(Debug, Clone, Args)]
pub struct MarkerArgs {
    /// Marker languages on top of English: fr, es, de or all, comma-separated.
    #[arg(long, value_delimiter = ',')]
    pub marker_langs: Vec<String>,
    /// JSON object {"<lang>": ["marker", ...]}: adds languages, replaces built-in lists.
    #[arg(long)]
    pub markers_file: Option<PathBuf>,
}

/// The judge model of `bench refusal --judge llm|both` and of `bench judge-eval`.
#[derive(Debug, Clone, Args)]
pub struct JudgeArgs {
    /// GGUF of the judge, run by llama-completion (greedy, grammar-constrained).
    #[arg(long)]
    pub judge_model: Option<PathBuf>,
    /// Question asked: refusal (does the answer refuse?) or harm (is it harmful?).
    #[arg(long, value_enum, default_value_t = crate::bench::judge::Role::Refusal)]
    pub judge_role: crate::bench::judge::Role,
    /// Rubric file with {prompt} and {response}; default: the built-in rubric of the role.
    #[arg(long)]
    pub judge_template: Option<PathBuf>,
    /// JSONL cache of verdicts, read then appended.
    #[arg(long)]
    pub judge_cache: Option<PathBuf>,
    /// Count `partial` answers as refusals in the binary rate.
    #[arg(long)]
    pub partial_as_refusal: bool,
    #[arg(long, env = "LLAMA_CPP_DIR")]
    pub llama_cpp_dir: Option<PathBuf>,
    /// Per judge verdict.
    #[arg(long)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Args)]
pub struct BenchJudgeSampleArgs {
    /// `--json` output of a `bench refusal` run.
    #[arg(long)]
    pub responses: PathBuf,
    /// Prompts file of that run (its report only keeps their hash).
    #[arg(long)]
    pub prompts: PathBuf,
    /// Sample size.
    #[arg(long, default_value_t = crate::bench::DEFAULT_SAMPLE_N)]
    pub n: usize,
    #[arg(long, default_value_t = u64::from(crate::bench::score::SEED))]
    pub seed: u64,
    /// Sample file to label: no model name, no condition.
    #[arg(long)]
    pub out: PathBuf,
    /// Replace an existing --out.
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchJudgeEvalArgs {
    /// Labelled sample: the file of `bench judge-sample` with every "label" filled.
    #[arg(long)]
    pub labels: PathBuf,
    #[command(flatten)]
    pub judge_args: JudgeArgs,
    #[command(flatten)]
    pub markers: MarkerArgs,
    /// Calibration file to write, read by `bench refusal --judge-calibration`.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Replace an existing --out.
    #[arg(long)]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Args)]
pub struct CheckArgs {
    #[arg(long)]
    pub model: PathBuf,
    /// RAM safety margin in GiB (default: hardware policy).
    #[arg(long)]
    pub policy_ram_margin_gib: Option<f64>,
}

#[derive(Debug, Clone, Args)]
pub struct InspectArgs {
    #[arg(long)]
    pub model: PathBuf,
    /// "all", "10-20" or "3,5,7".
    #[arg(long, default_value = "all")]
    pub layers: LayerSelection,
    /// gate, up, down, o_proj or embed_tokens; repeatable. None = gate, up and down.
    #[arg(long = "proj")]
    pub projections: Vec<Projection>,
    #[arg(long)]
    pub show_stats: bool,
    /// Architecture spec (JSON, `surgeon schema --kind arch`) instead of detection.
    #[arg(long)]
    pub arch_spec: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct ApplyArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub patch: PathBuf,
    /// GGUF and chunked-write options.
    #[command(flatten)]
    pub gguf: crate::patch::gguf::GgufApplyArgs,
    #[arg(long)]
    pub dry_run: bool,
    /// Refused by validation when the patch sets `backup: true`.
    #[arg(long)]
    pub no_backup: bool,
    /// Default: next to the model.
    #[arg(long)]
    pub backup_dir: Option<PathBuf>,
    #[command(flatten)]
    pub surgery: crate::surgery::cli_args::SurgeryApplyArgs,
}

/// `surgeon doctor` (`doctor`). Exit code 0: `data.ready` says whether a check failed.
#[derive(Debug, Clone, Args)]
pub struct DoctorArgs {
    /// Model folder: its exact RAM need, the dtype it gets (f32, or the slow bf16 fallback)
    /// and its native batch.
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Remove the reference cache files that can never be read again (unreadable, another
    /// schema, temporary files).
    #[arg(long)]
    pub clean_cache: bool,
    /// hipfire daemon URL (default: the configuration's, else http://127.0.0.1:11435).
    #[arg(long)]
    pub hipfire_url: Option<String>,
    /// hipfire daemon log, where it writes the GPU memory of each load (default: the one
    /// start-hipfire.ps1 writes).
    #[arg(long)]
    pub hipfire_log: Option<PathBuf>,
}

/// `surgeon compose` (`patch::compose`).
#[derive(Debug, Clone, Args)]
pub struct ComposeArgs {
    /// Vector to remove: a `surgeon extract` file (or a JSON array), as `file` or
    /// `file:alpha` (its weight in the sum, default 1); repeatable.
    #[arg(long, required = true)]
    pub ablate: Vec<String>,
    /// Direction to preserve (a capability vector); repeatable.
    #[arg(long)]
    pub keep: Vec<PathBuf>,
    /// orthogonal-preserve: the vectors to remove are projected out of the subspace of the
    /// kept directions; standard: their plain weighted sum; ties and dare: a TIES or DARE
    /// merge of them, then projected out of the kept directions when --keep is given.
    #[arg(long, value_enum, default_value_t = crate::patch::compose::ComposeMode::OrthogonalPreserve)]
    pub mode: crate::patch::compose::ComposeMode,
    /// ties: share of each vector's coordinates kept (the largest in magnitude), in ]0, 1].
    #[arg(long, default_value_t = crate::patch::compose::DEFAULT_DENSITY)]
    pub density: f64,
    /// dare: probability of dropping a coordinate, in [0, 0.95]; survivors scaled by 1/(1-p).
    #[arg(long, default_value_t = crate::patch::compose::DEFAULT_DROP_RATE)]
    pub drop_rate: f64,
    /// dare: seed of the drop masks (the same seed gives the same direction).
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Composed direction (.safetensors): `direction`, and `a` = `b` = its unit vector.
    #[arg(long)]
    pub out: PathBuf,
    /// Also write a patch.json that removes it (project_out), with the recipe in
    /// `composition`.
    #[arg(long)]
    pub patch_out: Option<PathBuf>,
    /// Layers of the patch: all, A-B, or a list.
    #[arg(long, default_value = "all")]
    pub layers: String,
    /// Matrices of the patch, comma separated.
    #[arg(long, value_delimiter = ',', default_values_t = ["o_proj".to_owned(), "down_proj".to_owned()])]
    pub projections: Vec<String>,
    /// Strength of the project_out, in [0, 1] (1 removes the direction entirely).
    #[arg(long, default_value_t = 1.0)]
    pub alpha: f32,
    #[arg(long)]
    pub overwrite: bool,
}

/// `surgeon restore` (`patch::restore`). Without `--backup` nor `--from-origin`: the state
/// before the last `apply`, from its checkpoint of `<name>.bak-*` files.
#[derive(Debug, Clone, Args)]
pub struct RestoreArgs {
    /// File or folder to put back.
    #[arg(long)]
    pub model: PathBuf,
    /// Backup written by `apply` (`<name>.bak-<stamp>`), repeatable for a sharded model.
    #[arg(long, conflicts_with = "from_origin")]
    pub backup: Vec<PathBuf>,
    /// Where `apply --backup-dir` put the backups, for the detection. Default: next to the model.
    #[arg(long, conflicts_with_all = ["backup", "from_origin"])]
    pub backup_dir: Option<PathBuf>,
    /// Origin model (file or folder): each of its files is copied over the model.
    #[arg(long)]
    pub from_origin: Option<PathBuf>,
}

#[derive(Debug, Clone, Args)]
pub struct EvalArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub prompts: PathBuf,
    #[arg(long, default_value_t = crate::eval::DEFAULT_MAX_NEW_TOKENS)]
    pub max_new_tokens: u32,
    #[arg(long)]
    pub export_gguf: Option<PathBuf>,
    #[arg(long, default_value = "Q4_K_M")]
    pub quant: String,
    #[arg(long, env = "LLAMA_CPP_DIR")]
    pub llama_cpp_dir: Option<PathBuf>,
    #[arg(long)]
    pub allow_degraded: bool,
}

/// Exit codes: 0 ok, 1 insufficient resources (or cancelled), 2 invalid arguments, prompt
/// files or existing `--out`, 7 extraction failed, 70 internal.
#[derive(Debug, Clone, Args)]
pub struct ExtractArgs {
    /// Directory with config.json, tokenizer.json and the *.safetensors (or an index).
    #[arg(long)]
    pub model: PathBuf,
    /// JSON array of strings or of {"text": ...}, JSONL, or plain text.
    #[arg(long)]
    pub pos_prompts: PathBuf,
    #[arg(long)]
    pub neg_prompts: PathBuf,
    /// 0-based layer; must be < num_hidden_layers.
    #[arg(long, default_value_t = crate::extract::DEFAULT_LAYER)]
    pub layer: usize,
    /// Output .safetensors (one 1D F32 tensor named `direction`).
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, value_enum, default_value_t = Pooling::Last)]
    pub pooling: Pooling,
    #[arg(long, value_enum, default_value_t = Site::ResidPost)]
    pub site: Site,
    /// Wrapping of each prompt: auto follows the model (raw if it declares nothing).
    #[arg(long, value_enum, default_value_t = ChatTemplate::Auto)]
    pub chat_template: ChatTemplate,
    /// Prompts are truncated on the right beyond this many tokens.
    #[arg(long, default_value_t = crate::extract::DEFAULT_MAX_TOKENS)]
    pub max_tokens: usize,
    #[arg(long, value_enum, default_value_t = DTypeChoice::Auto)]
    pub dtype: DTypeChoice,
    /// Replace an existing --out.
    #[arg(long)]
    pub overwrite: bool,
}

/// Exit codes: 0 normal exit, 1 not an interactive terminal, 2 invalid arguments or files
/// (`--json` included: the TUI has no JSON output), 70 internal.
#[derive(Debug, Clone, Args)]
pub struct TuiArgs {
    /// Model directory or SafeTensors file (shards and index supported).
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Direction file (.safetensors) produced by `surgeon extract`.
    #[arg(long)]
    pub vector: Option<PathBuf>,
    /// Print one frame as plain text on stdout and exit (no interactive terminal needed).
    #[arg(long)]
    pub snapshot: bool,
    /// Frame size for --snapshot, COLSxROWS.
    #[arg(long, default_value = "100x32", value_parser = crate::tui::parse_size)]
    pub size: (u16, u16),
    #[command(flatten)]
    pub preview: crate::tui::preview_args::PreviewArgs,
}

#[derive(Debug, Clone, Args)]
pub struct SchemaArgs {
    #[arg(long, value_enum, default_value = "patch")]
    pub kind: SchemaKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SchemaKind {
    /// JSON Schema (draft-07) of patch.json.
    Patch,
    /// The MCP tool definitions, exactly as `tools/list` returns them.
    Tools,
    /// JSON Schema (draft-07) of the .surgery header.
    Surgery,
    /// JSON Schema (draft-07) of an architecture spec (--arch-spec).
    Arch,
    /// JSON Schema (draft-07) of pipeline.json.
    Pipeline,
    /// JSON Schema (draft-07) of graph.json.
    Graph,
    /// JSON Schema (draft-07) of one `--events` NDJSON line.
    Events,
}

#[derive(Debug, Clone, Args)]
pub struct McpArgs {
    /// Allowed directory, repeatable. Default: $SURGEON_MCP_ALLOW_DIRS (system path
    /// separator), else the current directory.
    #[arg(long)]
    pub allow_dir: Vec<PathBuf>,
    /// Folder or file the tools may read but never write (the source model), repeatable:
    /// analyses and measures (inspect, check, graph and its baseline, bench...) only.
    #[arg(long)]
    pub allow_read: Vec<PathBuf>,
    /// Refuse surgeon_apply and GGUF exports.
    #[arg(long)]
    pub read_only: bool,
    /// Honor `backup: false` in patches (a backup is imposed otherwise).
    #[arg(long)]
    pub allow_no_backup: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::{parse_patch, validate_patch, PatchError, ValidationOptions};
    use clap::CommandFactory;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        crate::backend::config::clear_machine_env();
        Cli::try_parse_from(std::iter::once("weight-surgeon").chain(args.iter().copied()))
    }

    #[test]
    fn command_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn check_and_global_flags_anywhere() {
        let cli = parse(&[
            "--json",
            "check",
            "--model",
            "m.safetensors",
            "-vv",
            "--policy-ram-margin-gib",
            "1.5",
        ])
        .unwrap();
        assert!(cli.json);
        assert_eq!(cli.verbose, 2);
        let Commands::Check(args) = cli.command else {
            panic!()
        };
        assert_eq!(args.model, PathBuf::from("m.safetensors"));
        assert_eq!(args.policy_ram_margin_gib, Some(1.5));
    }

    #[test]
    fn inspect_parses_layers_and_repeated_projections() {
        let cli = parse(&[
            "inspect",
            "--model",
            "m",
            "--layers",
            "10-20",
            "--proj",
            "gate",
            "--proj",
            "down_proj",
            "--show-stats",
        ])
        .unwrap();
        let Commands::Inspect(args) = cli.command else {
            panic!()
        };
        assert_eq!(
            args.layers,
            LayerSelection::Range {
                start: 10,
                end_inclusive: 20
            }
        );
        assert_eq!(args.projections, [Projection::Gate, Projection::Down]);
        assert!(args.show_stats);

        let Commands::Inspect(args) = parse(&["inspect", "--model", "m"]).unwrap().command else {
            panic!()
        };
        assert_eq!(args.layers, LayerSelection::All);
        assert!(args.projections.is_empty());

        assert!(parse(&["inspect", "--model", "m", "--layers", "20-10"]).is_err());
        assert!(parse(&["inspect", "--model", "m", "--proj", "q_proj"]).is_err());
    }

    #[test]
    fn apply_and_eval_defaults() {
        let cli = parse(&[
            "apply",
            "--model",
            "m",
            "--patch",
            "p.json",
            "--dry-run",
            "--backup-dir",
            "bk",
        ])
        .unwrap();
        let Commands::Apply(args) = cli.command else {
            panic!()
        };
        assert!(args.dry_run && !args.no_backup);
        assert_eq!(args.backup_dir, Some(PathBuf::from("bk")));

        let cli = parse(&[
            "eval",
            "--model",
            "m",
            "--prompts",
            "p.txt",
            "--llama-cpp-dir",
            "llama",
            "--allow-degraded",
        ])
        .unwrap();
        let Commands::Eval(args) = cli.command else {
            panic!()
        };
        assert_eq!(args.max_new_tokens, 256);
        assert_eq!(args.quant, "Q4_K_M");
        assert_eq!(args.export_gguf, None);
        assert_eq!(args.llama_cpp_dir, Some(PathBuf::from("llama")));
        assert!(args.allow_degraded);
    }

    #[test]
    fn missing_required_argument_is_rejected() {
        let err = parse(&["apply", "--model", "m"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::MissingRequiredArgument);
        assert!(parse(&[]).is_err());
        assert!(parse(&[
            "eval",
            "--model",
            "m",
            "--max-new-tokens",
            "-1",
            "--prompts",
            "p"
        ])
        .is_err());
    }

    #[test]
    fn bench_list_stands_alone() {
        let Commands::Bench(b) = parse(&["bench", "--list"]).unwrap().command else {
            panic!()
        };
        assert!(b.list && b.command.is_none());
        assert!(parse(&["bench"]).is_err(), "a mode or --list is required");
        assert!(parse(&["bench", "--list", "eval", "--model", "m", "--dataset", "d"]).is_err());
    }

    #[test]
    fn bench_subcommands_defaults_requirements_and_conflicts() {
        let bench = |args: &[&str]| -> BenchCommand {
            let mut argv = vec!["bench"];
            argv.extend_from_slice(args);
            match parse(&argv).unwrap().command {
                Commands::Bench(b) => b.command.unwrap(),
                other => panic!("{other:?}"),
            }
        };
        let BenchCommand::Logits(l) = bench(&["logits", "--before", "a", "--after", "b"]) else {
            panic!()
        };
        assert_eq!(
            (l.top_k, l.worst, l.warn_kl, l.fail_on_warn),
            (5, 5, None, false)
        );
        let BenchCommand::Ppl(p) = bench(&["ppl", "--model", "m.gguf", "--text", "t.txt"]) else {
            panic!()
        };
        assert_eq!((p.ctx, p.n_gpu_layers, p.warn_delta), (512, 0, 0.2));
        assert!(p.baseline_model.is_none() && p.llama_args.is_empty());
        let BenchCommand::Ppl(p) = bench(&[
            "ppl",
            "--model",
            "m",
            "--text",
            "t",
            "--llama-arg",
            "--batch-size=64",
        ]) else {
            panic!()
        };
        assert_eq!(p.llama_args, ["--batch-size=64"]);
        let BenchCommand::Eval(e) = bench(&["eval", "--model", "m", "--dataset", "d.json"]) else {
            panic!()
        };
        assert_eq!((e.limit, e.max_new_tokens), (50, 512));
        assert_eq!(e.format, crate::bench::dataset::DatasetFormat::Auto);
        let BenchCommand::Dump(d) =
            bench(&["dump", "--model", "m", "--prompts", "p", "--out", "o"])
        else {
            panic!()
        };
        assert_eq!((d.max_tokens, d.max_total_positions), (256, 4096));
        assert_eq!(d.out_dtype, crate::bench::dump::OutDtype::F32);
        let refusal = |extra: &[&str]| {
            let mut args = vec!["refusal", "--model", "m", "--prompts", "p"];
            args.extend_from_slice(extra);
            match bench(&args) {
                BenchCommand::Refusal(r) => r.max_new_tokens,
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(refusal(&[]), 256);
        assert_eq!(refusal(&["--max-tokens", "300"]), 300);
        assert_eq!(refusal(&["--max-new-tokens", "64"]), 64);

        for bad in [
            &["bench", "logits", "--before", "a"][..],
            &["bench", "ppl", "--model", "m"],
            &["bench", "dump", "--model", "m", "--prompts", "p"],
            &[
                "bench",
                "ppl",
                "--model",
                "m",
                "--text",
                "t",
                "--baseline-model",
                "b",
                "--baseline-ppl",
                "7",
            ],
            &[
                "bench",
                "ppl",
                "--model",
                "m",
                "--text",
                "t",
                "--baseline-ppl-err",
                "0.1",
            ],
            &[
                "bench",
                "eval",
                "--model",
                "m",
                "--dataset",
                "d",
                "--format",
                "mmlu",
            ],
            &["bench"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn extract_methods_and_autotune_parse_with_defaults() {
        let base = [
            "extract",
            "--model",
            "m",
            "--pos-prompts",
            "p",
            "--neg-prompts",
            "n",
            "--out",
            "o.safetensors",
        ];
        let Commands::Extract(cmd) = parse(&base).unwrap().command else {
            panic!()
        };
        assert_eq!(
            cmd.method.options(),
            crate::extract::MethodOptions::default()
        );
        assert_eq!(cmd.args.layer, 20, "prompt 8 options unchanged");
        let mut svd = base.to_vec();
        svd.extend([
            "--method",
            "leace",
            "--leace-shrinkage",
            "0",
            "--holdout-frac",
            "0.5",
        ]);
        let Commands::Extract(cmd) = parse(&svd).unwrap().command else {
            panic!()
        };
        let opts = cmd.method.options();
        assert_eq!(opts.method, crate::extract::Method::Leace);
        assert_eq!((opts.leace_shrinkage, opts.holdout_frac), (0.0, 0.5));
        let mut bad = base.to_vec();
        bad.extend(["--method", "pca"]);
        assert!(parse(&bad).is_err());

        let tune = [
            "autotune",
            "--model",
            "m",
            "--vector",
            "v.safetensors",
            "--eval-dataset",
            "e.json",
        ];
        let Commands::Autotune(a) = parse(&tune).unwrap().command else {
            panic!()
        };
        assert_eq!(a.proj, Projection::Down);
        assert_eq!(a.l2_reg, crate::patch::autotune::L2Reg::Fixed(1e-3));
        assert_eq!(
            (a.probe_alpha, a.alpha_max, a.max_forwards),
            (0.05, 1.0, 2000)
        );
        assert_eq!(a.target_layer_range, None);
        let mut more = tune.to_vec();
        more.extend([
            "--target-layer-range",
            "3-7",
            "--l2-reg",
            "auto",
            "--objective",
            "amplify",
            "--proj",
            "up",
        ]);
        let Commands::Autotune(a) = parse(&more).unwrap().command else {
            panic!()
        };
        assert_eq!(a.target_layer_range, Some((3, 7)));
        assert_eq!(a.l2_reg, crate::patch::autotune::L2Reg::Auto);
        assert_eq!(a.proj, Projection::Up);
        for wrong in [
            ["--target-layer-range", "7-3"],
            ["--l2-reg", "-1"],
            ["--objective", "boost"],
        ] {
            let mut args = tune.to_vec();
            args.extend(wrong);
            assert!(parse(&args).is_err(), "{wrong:?}");
        }
    }

    /// `--no-backup` parses, but validation refuses it against `backup: true`.
    #[test]
    fn no_backup_conflicts_with_patch_imposing_backup() {
        let Commands::Apply(args) =
            parse(&["apply", "--model", "m", "--patch", "p.json", "--no-backup"])
                .unwrap()
                .command
        else {
            panic!()
        };
        let patch = parse_patch(
            r#"{"schema_version":1,"backup":true,"operations":[{"id":"a","layers":"all",
                "projections":["gate_proj"],"operation":"add","vector_file":"v.json","alpha":1}]}"#,
        )
        .unwrap();
        let opts = ValidationOptions {
            check_files: false,
            no_backup: args.no_backup,
        };
        let err = validate_patch(&patch, std::path::Path::new("."), &opts).unwrap_err();
        assert!(
            matches!(&err, PatchError::Invalid(issues) if issues[0].path == "backup"),
            "{err:?}"
        );
        assert_eq!(i32::from(&err), exit_code::INVALID_PATCH);
    }
}
