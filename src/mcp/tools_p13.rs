//! MCP tools `surgeon_diff` and `surgeon_lora`: argument types (their schemas are the
//! `inputSchema`s), definitions, and execution through `core_diff` / `core_lora`, the same
//! cores as the CLI. The tools.rs helpers are private, so the few lines needed are repeated.

use std::path::{Path, PathBuf};

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::ToolContext;
use crate::app::{exit, CoreResult, Outcome};
use crate::lora::cli_args::{LoraArgs, LoraCommand, LoraExtractArgs, LoraMergeArgs};
use crate::lora::core_lora;
use crate::patch::ValidationIssue;
use crate::surgery::cli_args::{DiffArgs, OnHighError};
use crate::surgery::core_diff;
use crate::surgery::format::FactorDtype;

pub const TOOL_DIFF: &str = "surgeon_diff";
pub const TOOL_LORA: &str = "surgeon_lora";
pub(super) const NAMES: [&str; 2] = [TOOL_DIFF, TOOL_LORA];

const DEFAULT_RANK: u32 = 16;

/// Mirror of `OnHighError` (a clap enum) with serde and schemars.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OnHighErrorArg {
    Warn,
    Skip,
    Full,
}

impl From<OnHighErrorArg> for OnHighError {
    fn from(value: OnHighErrorArg) -> Self {
        match value {
            OnHighErrorArg::Warn => Self::Warn,
            OnHighErrorArg::Skip => Self::Skip,
            OnHighErrorArg::Full => Self::Full,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_diff: a rank-r approximation of the difference between \
     two checkpoints, written to a .surgery file."
)]
pub struct DiffToolArgs {
    #[schemars(
        description = "Base checkpoint: a .safetensors or a sharded folder, in an allowed \
         folder."
    )]
    pub base: PathBuf,
    #[schemars(
        description = "Fine-tuned checkpoint: same tensor names, shapes and dtypes as base."
    )]
    pub tuned: PathBuf,
    #[schemars(description = "Output .surgery file, in an allowed folder.")]
    pub out: PathBuf,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Rank of the approximation (default 16)."
    )]
    pub rank: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Storage dtype of the factors: f16 (default), bf16 or f32.")]
    pub factor_dtype: Option<FactorDtype>,
    #[serde(default)]
    #[schemars(description = "Regex: only the tensors whose name matches are processed.")]
    pub include: Option<String>,
    #[serde(default)]
    #[schemars(description = "Regex: the tensors whose name matches are skipped.")]
    pub exclude: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Also includes embed_tokens and lm_head (excluded by default: huge)."
    )]
    pub include_embeddings: bool,
    #[serde(default)]
    #[schemars(description = "Relative reconstruction error beyond which on_high_error applies.")]
    pub max_rel_error: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "warn (default): warns; skip: leaves the tensor out; full: stores the \
         exact delta."
    )]
    pub on_high_error: Option<OnHighErrorArg>,
    #[serde(default)]
    #[schemars(description = "Seed of the randomized SVD (default 0); same seed, same bytes.")]
    pub seed: Option<u64>,
    #[serde(default)]
    #[schemars(description = "Replaces out if it exists (otherwise an error).")]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum LoraMode {
    Merge,
    Extract,
}

impl LoraMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Merge => "merge",
            Self::Extract => "extract",
        }
    }
}

/// Flat on purpose (no `oneOf` at the top): which fields a mode takes is checked at
/// runtime, with one issue per offending field.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_lora: mode, then the fields of that mode (merge: model, \
     lora, alpha, adapter_config, scale, dry_run, backup_dir; extract: base, patched or delta, \
     out, rank, dtype, target_modules, seed, overwrite)."
)]
pub struct LoraToolArgs {
    #[schemars(
        description = "merge: merges a PEFT adapter into the weights, in place; extract: \
         extracts an adapter from the difference of two checkpoints."
    )]
    pub mode: LoraMode,
    #[serde(default)]
    #[schemars(description = "merge: model modified in place (.safetensors or a sharded folder).")]
    pub model: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "merge: adapter_model.safetensors (PEFT keys).")]
    pub lora: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "merge: lora_alpha; replaces adapter_config.json. One of the two is \
         required."
    )]
    pub alpha: Option<f64>,
    #[serde(default)]
    #[schemars(description = "merge: adapter_config.json (default: the one next to lora).")]
    pub adapter_config: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "merge: extra multiplier of the delta (default 1).")]
    pub scale: Option<f64>,
    #[serde(default)]
    #[schemars(description = "merge: validates without writing (default false).")]
    pub dry_run: Option<bool>,
    #[serde(default)]
    #[schemars(description = "merge: folder of the backups; default: next to the model.")]
    pub backup_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "extract: base checkpoint.")]
    pub base: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "extract: modified checkpoint, same names, shapes and dtypes (or delta, \
         not both)."
    )]
    pub patched: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "extract: instead of patched, a .safetensors of the difference (copy − \
         base) per 2D tensor, shapes checked against base."
    )]
    pub delta: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "extract: adapter_model.safetensors written, or an existing folder to \
         write it in (adapter_config.json next to it)."
    )]
    pub out: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "extract: rank of the adapter (default 16)."
    )]
    pub rank: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "extract: dtype of the A and B matrices: f32 (default), f16 or \
     bf16."
    )]
    pub dtype: Option<FactorDtype>,
    #[serde(default)]
    #[schemars(
        description = "extract: regex of the 2D tensors kept (default: attention and MLP \
         projections)."
    )]
    pub target_modules: Option<String>,
    #[serde(default)]
    #[schemars(description = "extract: seed of the randomized SVD (default 0).")]
    pub seed: Option<u64>,
    #[serde(default)]
    #[schemars(description = "extract: replaces out if it exists.")]
    pub overwrite: Option<bool>,
}

/// Draft-07 with every subschema inlined, like `schema_value` in tools.rs. `tool_definitions`
/// sorts the keys of the whole array afterwards.
fn schema_value<T: JsonSchema>() -> Value {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    let schema = settings.into_generator().into_root_schema_for::<T>();
    serde_json::to_value(schema).unwrap_or(Value::Null)
}

fn tool(name: &str, title: &str, description: &str, input: Value, annotations: Value) -> Value {
    let mut annotations = annotations;
    annotations["title"] = json!(title);
    annotations["openWorldHint"] = json!(false);
    json!({ "name": name, "description": description, "inputSchema": input, "annotations": annotations })
}

pub(super) fn definitions() -> Vec<Value> {
    vec![
        tool(
            TOOL_DIFF,
            crate::i18n::pick("Checkpoint difference", "Différence de checkpoints"),
            crate::i18n::pick(
                "Computes the difference between a base checkpoint and its fine-tuned version, \
             approximated per tensor at rank r (randomized SVD), and writes it to a new \
             .surgery file (never in place). It is an APPROXIMATION of the full fine-tuning, \
             with the relative error reported per tensor; size about sum r(m+n) times the \
             dtype bytes (hundreds of MB for a 7B at rank 16). A .surgery is not applied \
             through surgeon_apply: use the CLI.",
                "Calcule la différence entre un checkpoint de base et sa version affinée, approximée par tenseur à rang r (SVD randomisé), et l'écrit dans un fichier .surgery neuf (jamais en place). C'est une APPROXIMATION du fine-tuning complet, erreur relative reportée par tenseur ; taille environ somme r(m+n) fois les octets du dtype (des centaines de Mo pour un 7B à rang 16). Un .surgery ne s'applique pas via surgeon_apply : utiliser la CLI.",
            ),
            schema_value::<DiffToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true }),
        ),
        tool(
            TOOL_LORA,
            crate::i18n::pick("LoRA merge and extraction", "Fusion et extraction LoRA"),
            crate::i18n::pick(
                "merge mode: merges a PEFT LoRA adapter into the weights IN PLACE (W += \
             scale·alpha/r·B·A), with a verified backup enforced before writing and automatic \
             rollback on error or cancellation; run dry_run: true first. extract mode: writes \
             a rank-r LoRA adapter (PEFT format, adapter_config.json next to it, out may be a \
             folder) from the difference of two checkpoints or a delta file, with the relative \
             error of each tensor, without touching the models; base and patched may be read \
             only. PEFT format not tested against HuggingFace in CI; merging into a GGUF is \
             not supported.",
                "mode merge : fusionne un adaptateur LoRA PEFT dans les poids EN PLACE (W += scale·alpha/r·B·A), sauvegarde vérifiée imposée avant écriture, rollback automatique en cas d'erreur ou d'annulation ; faire d'abord dry_run: true. mode extract : écrit un adaptateur LoRA de rang r (format PEFT, adapter_config.json à côté, out peut être un dossier) depuis la différence de deux checkpoints ou d'un fichier delta, avec l'erreur relative de chaque tenseur, sans toucher aux modèles ; base et patched peuvent être en lecture seule. Format PEFT non testé contre HuggingFace en CI ; fusion dans un GGUF non supportée.",
            ),
            schema_value::<LoraToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": true, "idempotentHint": false }),
        ),
    ]
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}

fn parse<T: serde::de::DeserializeOwned>(arguments: Value) -> Result<T, Outcome> {
    serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })
}

/// Whether the tool writes the path (`--allow-dir` only) or only reads it (an
/// `--allow-read` root as well: the source model is read there, never written).
#[derive(Clone, Copy)]
enum Access {
    Write,
    Read,
}

fn sandboxed(
    ctx: &ToolContext,
    argument: &str,
    path: &Path,
    access: Access,
) -> Result<PathBuf, Outcome> {
    let (sandbox, base) = (&ctx.cfg.sandbox, ctx.cfg.sandbox.base());
    match access {
        Access::Write => sandbox.resolve(argument, path, base),
        Access::Read => sandbox.resolve_read(argument, path, base),
    }
    .map_err(|e| invalid("path_not_allowed", e))
}

fn required_path(
    ctx: &ToolContext,
    argument: &str,
    path: &Option<PathBuf>,
    access: Access,
) -> Result<PathBuf, Outcome> {
    match path {
        Some(path) => sandboxed(ctx, argument, path, access),
        None => Err(invalid(
            "invalid_arguments",
            tr!("{argument} required", "{argument} requis"),
        )),
    }
}

fn optional_path(
    ctx: &ToolContext,
    argument: &str,
    path: &Option<PathBuf>,
    access: Access,
) -> Result<Option<PathBuf>, Outcome> {
    path.as_ref()
        .map(|p| sandboxed(ctx, argument, p, access))
        .transpose()
}

/// Envelope `command` of the call, known before parsing so that argument errors carry it.
fn command_name(name: &str, arguments: &Value) -> &'static str {
    match (name, arguments.get("mode").and_then(Value::as_str)) {
        (TOOL_DIFF, _) => "diff",
        (_, Some("merge")) => "lora merge",
        (_, Some("extract")) => "lora extract",
        _ => "lora",
    }
}

pub(super) fn call(
    name: &str,
    arguments: Value,
    ctx: &mut ToolContext,
) -> (&'static str, CoreResult) {
    let command = command_name(name, &arguments);
    let result = match name {
        TOOL_DIFF => diff(arguments, ctx),
        _ => lora(arguments, ctx),
    };
    (command, result)
}

fn refuse_read_only(ctx: &ToolContext, tool: &str) -> Result<(), Outcome> {
    match ctx.cfg.read_only {
        true => Err(invalid(
            "read_only",
            tr!(
                "server started with --read-only: {tool} writes files, it is disabled",
                "serveur lancé avec --read-only : {tool} écrit des fichiers, il est désactivé"
            ),
        )),
        false => Ok(()),
    }
}

fn diff(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    refuse_read_only(ctx, TOOL_DIFF)?;
    let args: DiffToolArgs = parse(arguments)?;
    let core_args = DiffArgs {
        base: sandboxed(ctx, "base", &args.base, Access::Read)?,
        tuned: sandboxed(ctx, "tuned", &args.tuned, Access::Read)?,
        out: sandboxed(ctx, "out", &args.out, Access::Write)?,
        rank: args.rank.unwrap_or(DEFAULT_RANK) as usize,
        factor_dtype: args.factor_dtype.unwrap_or(FactorDtype::F16),
        include: args.include,
        exclude: args.exclude,
        include_embeddings: args.include_embeddings,
        max_rel_error: args.max_rel_error,
        on_high_error: args.on_high_error.map_or(OnHighError::Warn, Into::into),
        oversample: 8,
        power_iters: 3,
        seed: args.seed.unwrap_or(0),
        // The header stays reproducible: no wall-clock time over MCP.
        timestamp: false,
        overwrite: args.overwrite,
    };
    core_diff(&core_args, ctx.deps, ctx.sink)
}

/// One issue per missing required field and per field the mode does not take.
fn lora_issues(a: &LoraToolArgs) -> Vec<ValidationIssue> {
    // (field, present, required in merge, required in extract); None: the mode ignores it.
    let fields: [(&str, bool, Option<bool>, Option<bool>); 16] = [
        ("model", a.model.is_some(), Some(true), None),
        ("lora", a.lora.is_some(), Some(true), None),
        ("alpha", a.alpha.is_some(), Some(false), None),
        (
            "adapter_config",
            a.adapter_config.is_some(),
            Some(false),
            None,
        ),
        ("scale", a.scale.is_some(), Some(false), None),
        ("dry_run", a.dry_run.is_some(), Some(false), None),
        ("backup_dir", a.backup_dir.is_some(), Some(false), None),
        ("base", a.base.is_some(), None, Some(true)),
        ("patched", a.patched.is_some(), None, Some(false)),
        ("delta", a.delta.is_some(), None, Some(false)),
        ("out", a.out.is_some(), None, Some(true)),
        ("rank", a.rank.is_some(), None, Some(false)),
        ("dtype", a.dtype.is_some(), None, Some(false)),
        (
            "target_modules",
            a.target_modules.is_some(),
            None,
            Some(false),
        ),
        ("seed", a.seed.is_some(), None, Some(false)),
        ("overwrite", a.overwrite.is_some(), None, Some(false)),
    ];
    let mode = a.mode.as_str();
    let mut issues: Vec<ValidationIssue> = fields
        .iter()
        .filter_map(|&(path, present, merge, extract)| {
            let role = match a.mode {
                LoraMode::Merge => merge,
                LoraMode::Extract => extract,
            };
            let message = match (role, present) {
                (Some(true), false) => tr!("required in mode {mode}", "requis en mode {mode}"),
                (None, true) => tr!("not used in mode {mode}", "non utilisé en mode {mode}"),
                _ => return None,
            };
            Some(ValidationIssue {
                path: path.to_owned(),
                message,
            })
        })
        .collect();
    if matches!(a.mode, LoraMode::Extract) && a.patched.is_some() == a.delta.is_some() {
        issues.push(ValidationIssue {
            path: "patched".into(),
            message: crate::i18n::pick(
                "patched or delta, exactly one of them, is required in extract mode",
                "patched ou delta, un seul des deux, est requis en mode extract",
            )
            .into(),
        });
    }
    issues
}

fn lora(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    refuse_read_only(ctx, TOOL_LORA)?;
    let args: LoraToolArgs = parse(arguments)?;
    let issues = lora_issues(&args);
    if !issues.is_empty() {
        let mut failure = invalid(
            "invalid_arguments",
            tr!(
                "fields inconsistent with mode {}",
                "champs incohérents avec le mode {}",
                args.mode.as_str()
            ),
        );
        if let Some(body) = failure.error.as_mut() {
            body.issues = issues;
        }
        return Err(failure);
    }
    let command = match args.mode {
        LoraMode::Merge => LoraCommand::Merge(LoraMergeArgs {
            model: required_path(ctx, "model", &args.model, Access::Write)?,
            lora: required_path(ctx, "lora", &args.lora, Access::Read)?,
            alpha: args.alpha,
            adapter_config: optional_path(
                ctx,
                "adapter_config",
                &args.adapter_config,
                Access::Read,
            )?,
            scale: args.scale.unwrap_or(1.0),
            dry_run: args.dry_run.unwrap_or(false),
            // An agent never decides to skip the backup: there is no argument for it.
            no_backup: false,
            backup_dir: optional_path(ctx, "backup_dir", &args.backup_dir, Access::Write)?,
        }),
        LoraMode::Extract => LoraCommand::Extract(LoraExtractArgs {
            base: required_path(ctx, "base", &args.base, Access::Read)?,
            patched: optional_path(ctx, "patched", &args.patched, Access::Read)?,
            delta: optional_path(ctx, "delta", &args.delta, Access::Read)?,
            out: required_path(ctx, "out", &args.out, Access::Write)?,
            rank: args.rank.unwrap_or(DEFAULT_RANK) as usize,
            dtype: args.dtype.unwrap_or(FactorDtype::F32),
            target_modules: args.target_modules,
            seed: args.seed.unwrap_or(0),
            overwrite: args.overwrite.unwrap_or(false),
        }),
    };
    core_lora(&LoraArgs { command }, ctx.deps, ctx.sink)
}
