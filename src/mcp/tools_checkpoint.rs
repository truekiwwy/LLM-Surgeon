use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::{readable, readable_or_builtin, ToolContext};
use crate::app::{exit, CoreResult, Outcome};
use crate::checkpoint::sweep::{self, Drift, EngineLab, Target};
use crate::checkpoint::{CheckpointError, Store};
use crate::patch::{OperationKind, Projection};
use crate::pipeline::config::PillarKind;

pub const TOOL_CHECKPOINT: &str = "surgeon_checkpoint";
pub const TOOL_SWEEP: &str = "surgeon_sweep";
pub(super) const NAMES: [&str; 2] = [TOOL_CHECKPOINT, TOOL_SWEEP];
const MAX_POINTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointAction {
    #[schemars(
        description = "Snapshot of the working copy model under work/checkpoints/<id>/model/: \
         hard links (a copy on another volume), SHA-256 manifest, label, metrics, parent."
    )]
    Create,
    #[schemars(
        description = "Tree of the checkpoints (parent, children, metrics) and the real disk \
         footprint: a file shared by hard links is counted once."
    )]
    List,
    #[schemars(
        description = "Puts the working copy model back in the state of checkpoint id: the \
         checkpoint's SHA-256 is checked, then the folder is swapped atomically. The .bak-* \
         backups and subfolders of the copy are kept."
    )]
    Restore,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_checkpoint: action, the working copy model (create, \
     restore), id (restore), label and metrics (create)."
)]
pub struct CheckpointToolArgs {
    pub action: CheckpointAction,
    #[serde(default)]
    #[schemars(
        description = "Working copy (a folder or a weight file) in a folder allowed for writing \
         (--allow-dir), never the original model. Mandatory for create and restore."
    )]
    pub model: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "restore: id of the checkpoint (data.id of create, or of list).")]
    pub id: Option<String>,
    #[serde(default)]
    #[schemars(description = "create: free label (128 characters at most).")]
    pub label: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "create: metrics measured on this state, for example {\"gain\": 0.3, \
         \"drift\": 0.02}."
    )]
    pub metrics: Option<BTreeMap<String, f64>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepTarget {
    #[schemars(
        description = "Target metric, a success rate like a pipeline pillar: unblocking (answers \
         without refusal), safety (refusals) or gsm8k (accuracy)."
    )]
    pub kind: PillarKind,
    #[schemars(
        description = "Prompts (unblocking, safety) or a GSM8K dataset, a file or \
         builtin:refusals, builtin:math..."
    )]
    pub dataset: PathBuf,
    #[serde(default)]
    #[schemars(range(min = 1), description = "Maximum tokens generated per answer.")]
    pub max_new_tokens: Option<u32>,
    #[serde(default)]
    #[schemars(range(min = 1), description = "gsm8k: first questions kept.")]
    pub limit: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SweepDrift {
    #[serde(default)]
    #[schemars(
        description = "kl (default): mean KL(base‖candidate) per prompt; logits: share of the \
         positions whose most probable token changes."
    )]
    pub kind: Option<PillarKind>,
    #[schemars(description = "Neutral prompts of the drift, a file or builtin:general...")]
    pub dataset: PathBuf,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Maximum tokens read per prompt of the dump."
    )]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_sweep: the working copy, the vectors, the operation, the \
     grid alphas × layer windows, the max_drift budget, the target metric and the drift."
)]
pub struct SweepToolArgs {
    #[schemars(
        description = "Working copy rewritten at each point then put back; in a folder allowed \
         for writing (--allow-dir)."
    )]
    pub model: PathBuf,
    #[schemars(
        length(min = 1),
        description = "Direction vectors (surgeon_extract, surgeon_compose: direction tensor; or \
         JSON arrays)."
    )]
    pub vectors: Vec<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Tensor to read in each .safetensors (default direction).")]
    pub vector_tensor: Option<String>,
    pub operation: OperationKind,
    #[serde(default)]
    #[schemars(description = "Targeted matrices; default o_proj and down_proj.")]
    pub projections: Option<Vec<Projection>>,
    #[schemars(
        length(min = 1),
        description = "Grid of the coefficients, for example [0.5, 0.8, 1.0, 1.2] (project_out: \
         in [0, 1]; add_direction: amplification ≥ 0)."
    )]
    pub alphas: Vec<f32>,
    #[schemars(
        length(min = 1),
        description = "Candidate layer windows, each in the layers format: \"all\", \"10-20\" or \
         \"3,5,7\" (the causal window of surgeon_causal_trace)."
    )]
    pub layers: Vec<String>,
    #[schemars(
        range(min = 0.0),
        description = "Maximum drift allowed: a point beyond it is cancelled without a \
         checkpoint."
    )]
    pub max_drift: f64,
    pub target: SweepTarget,
    pub drift: SweepDrift,
}

fn schema<T: JsonSchema>() -> Value {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    serde_json::to_value(settings.into_generator().into_root_schema_for::<T>())
        .unwrap_or(Value::Null)
}

pub(super) fn definitions() -> Vec<Value> {
    vec![
        json!({
            "name": TOOL_CHECKPOINT,
            "description": crate::i18n::pick(
                "Instant checkpoints of a working copy, under work/checkpoints/ of \
             the work folder. create: hard links of the model files (a copy on another volume) \
             and a SHA-256 manifest, with a label, metrics and a parent (the last checkpoint \
             created or restored for this copy); list: the tree and the real disk footprint \
             (disk_bytes, exclusive_bytes); restore: checks the checkpoint's SHA-256 then puts \
             the copy back in that state by an atomic folder swap, never touching the original \
             model. A file shared with a checkpoint is copied again before any in-place write \
             (surgeon_apply, surgeon_lora merge): the checkpoint never changes. The tools \
             cannot write under work/checkpoints/.",
                "Checkpoints instantanés d'une copie de travail, sous work/checkpoints/ du dossier de travail. create : liens physiques des fichiers du modèle (repli sur copie si autre volume) et manifeste SHA-256, avec étiquette, métriques et parent (le dernier checkpoint créé ou restauré de cette copie) ; list : l'arbre et l'empreinte disque réelle (disk_bytes, exclusive_bytes) ; restore : vérifie le SHA-256 du checkpoint puis remet la copie dans cet état par échange atomique de dossier, sans jamais toucher au modèle d'origine. Un fichier partagé avec un checkpoint est recopié avant toute écriture en place (surgeon_apply, surgeon_lora merge) : le checkpoint ne change jamais. Les outils ne peuvent pas écrire sous work/checkpoints/.",
            ),
            "inputSchema": schema::<CheckpointToolArgs>(),
            "annotations": {
                "title": crate::i18n::pick("Checkpoints of a working copy", "Checkpoints d'une copie de travail"),
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": false,
            },
        }),
        json!({
            "name": TOOL_SWEEP,
            "description": crate::i18n::pick(
                "Automatic Pareto sweep on a working copy: for each point of the grid \
             vectors × layer windows × alphas (64 at most, all validated by a dry run before \
             the first write), applies the patch, measures the target metric (target, native \
             greedy generation) and the drift (drift, native logits against the starting \
             state). A point beyond max_drift or dominated by the front is cancelled (rollback \
             to the base checkpoint); a point that improves the Pareto front (higher gain or \
             lower drift) becomes a checkpoint, then the copy goes back to the base. At the \
             end: data.front (indices of the non-dominated data.points, by increasing drift), \
             data.best (the highest gain under max_drift, ties broken by the lowest drift) and \
             the copy restored on that best trade-off (data.restored; the base if no point has \
             a gain). On error or cancellation: the copy goes back to the base.",
                "Balayage Pareto automatique sur une copie de travail : pour chaque point de la grille vecteurs × fenêtres layers × alphas (64 au plus, tous validés par dry-run avant la première écriture), applique le patch, mesure la métrique cible (target, génération gloutonne native) et la dérive (drift, logits natifs contre l'état de départ). Un point qui dépasse max_drift ou que le front domine est annulé (rollback vers le checkpoint de base) ; un point qui améliore le front de Pareto (gain plus haut ou dérive plus basse) devient un checkpoint, puis la copie revient à la base. À la fin : data.front (indices de data.points non dominés, par dérive croissante), data.best (le gain le plus haut sous max_drift, à égalité la dérive la plus basse) et la copie restaurée sur ce meilleur compromis (data.restored ; la base si aucun point n'a de gain). Erreur ou annulation : la copie revient à la base.",
            ),
            "inputSchema": schema::<SweepToolArgs>(),
            "annotations": {
                "title": crate::i18n::pick("Pareto sweep", "Balayage Pareto"),
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": false,
                "openWorldHint": false,
            },
        }),
    ]
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}

fn failure(e: CheckpointError) -> Outcome {
    let code = match e {
        CheckpointError::Invalid(_) => exit::INVALID_INPUT,
        CheckpointError::Failed(_) => exit::EXECUTION_FAILED,
        _ => exit::GENERAL,
    };
    let kind = e.kind();
    Outcome::fail(code, e).with_kind(kind)
}

pub(super) fn call(
    name: &str,
    arguments: Value,
    ctx: &mut ToolContext,
) -> (&'static str, CoreResult) {
    match name {
        TOOL_SWEEP => ("sweep", sweep_tool(arguments, ctx)),
        _ => ("checkpoint", checkpoint(arguments, ctx)),
    }
}

fn parse<T: serde::de::DeserializeOwned>(arguments: Value) -> Result<T, Outcome> {
    serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })
}

fn working_copy(ctx: &ToolContext, model: Option<&Path>) -> Result<PathBuf, Outcome> {
    let model = model.ok_or_else(|| {
        invalid(
            "invalid_arguments",
            crate::i18n::pick("model required", "model requis"),
        )
    })?;
    let sandbox = &ctx.cfg.sandbox;
    let path = sandbox
        .resolve("model", model, sandbox.base())
        .map_err(|e| invalid("path_not_allowed", e))?;
    if sandbox.is_read_only(&path) {
        return Err(invalid(
            "path_not_allowed",
            tr!(
                "model: {} is in a read-only folder",
                "model : {} est dans un dossier en lecture seule",
                path.display()
            ),
        ));
    }
    if !path.exists() {
        return Err(invalid(
            "invalid_input",
            tr!("{} not found", "{} introuvable", path.display()),
        ));
    }
    Ok(path)
}

fn refuse_read_only(ctx: &ToolContext, tool: &str) -> Result<(), Outcome> {
    match ctx.cfg.read_only {
        true => Err(invalid(
            "read_only",
            tr!(
                "server started with --read-only: {tool} writes the working copy",
                "serveur lancé avec --read-only : {tool} écrit la copie de travail"
            ),
        )),
        false => Ok(()),
    }
}

fn checkpoint(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: CheckpointToolArgs = parse(arguments)?;
    let store = Store::in_work(&ctx.cfg.sandbox.work_dir());
    match args.action {
        CheckpointAction::List => {
            let listing = store.list().map_err(failure)?;
            let human = listing
                .checkpoints
                .iter()
                .map(|c| {
                    let m = &c.manifest;
                    tr!(
                        "{} {:<24} parent {:<4} {} MiB exclusive\n",
                        "{} {:<24} parent {:<4} {} Mio exclusifs\n",
                        m.id,
                        m.label,
                        m.parent.as_deref().unwrap_or("-"),
                        c.exclusive_bytes >> 20
                    )
                })
                .chain([tr!(
                    "{} checkpoint(s), {} MiB on disk for {} MiB logical\n",
                    "{} checkpoint(s), {} Mio sur disque pour {} Mio logiques\n",
                    listing.checkpoints.len(),
                    listing.disk_bytes >> 20,
                    listing.logical_bytes >> 20
                )])
                .collect();
            Ok(Outcome::ok(json!(listing), human))
        }
        CheckpointAction::Create => {
            refuse_read_only(ctx, TOOL_CHECKPOINT)?;
            let model = working_copy(ctx, args.model.as_deref())?;
            let label = args.label.unwrap_or_default();
            if label.chars().count() > 128 {
                return Err(invalid(
                    "invalid_arguments",
                    crate::i18n::pick(
                        "label: 128 characters at most",
                        "label : 128 caractères au plus",
                    ),
                ));
            }
            let manifest = store
                .create(&model, &label, args.metrics.unwrap_or_default())
                .map_err(failure)?;
            let human = tr!(
                "checkpoint {} of {} ({} file(s), sha256 {})\n",
                "checkpoint {} de {} ({} fichier(s), sha256 {})\n",
                manifest.id,
                model.display(),
                manifest.files.len(),
                manifest.sha256
            );
            Ok(Outcome::ok(json!(manifest), human))
        }
        CheckpointAction::Restore => {
            refuse_read_only(ctx, TOOL_CHECKPOINT)?;
            let model = working_copy(ctx, args.model.as_deref())?;
            let id = args.id.ok_or_else(|| {
                invalid(
                    "invalid_arguments",
                    crate::i18n::pick("id required for restore", "id requis pour restore"),
                )
            })?;
            let restored = store.restore(&id, &model).map_err(failure)?;
            let human = tr!(
                "{} put back in the state of checkpoint {} (sha256 {})\n",
                "{} remis dans l'état du checkpoint {} (sha256 {})\n",
                model.display(),
                restored.id,
                restored.sha256
            );
            Ok(Outcome::ok(json!(restored), human))
        }
    }
}

fn sweep_tool(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    refuse_read_only(ctx, TOOL_SWEEP)?;
    let args: SweepToolArgs = parse(arguments)?;
    let model = working_copy(ctx, Some(&args.model))?;
    let base = ctx.cfg.sandbox.base().to_path_buf();
    let vectors = args
        .vectors
        .iter()
        .enumerate()
        .map(|(i, v)| readable(ctx, &format!("vectors[{i}]"), v, &base))
        .collect::<Result<Vec<_>, _>>()?;
    let grid = sweep::grid(&vectors, &args.layers, &args.alphas);
    if grid.is_empty() || grid.len() > MAX_POINTS {
        return Err(invalid(
            "invalid_arguments",
            tr!(
                "grid of {} point(s): between 1 and {MAX_POINTS} (vectors × layers × alphas)",
                "grille de {} point(s) : entre 1 et {MAX_POINTS} (vectors × layers × alphas)",
                grid.len()
            ),
        ));
    }
    let target = Target {
        kind: args.target.kind,
        dataset: readable_or_builtin(ctx, "target.dataset", &args.target.dataset, &base)?,
        max_new_tokens: args.target.max_new_tokens,
        limit: args.target.limit,
    };
    let drift = Drift {
        kind: args.drift.kind.unwrap_or(PillarKind::Kl),
        dataset: readable_or_builtin(ctx, "drift.dataset", &args.drift.dataset, &base)?,
        max_tokens: args.drift.max_tokens,
    };
    let work = ctx.cfg.sandbox.work_dir();
    let scratch = work.join(format!(".sweep-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).map_err(|e| {
        invalid(
            "invalid_input",
            tr!("{}: {e}", "{} : {e}", scratch.display()),
        )
    })?;
    let store = Store::in_work(&work);
    let deps = ctx.deps;
    let mut lab = EngineLab {
        deps,
        sink: &mut *ctx.sink,
        operation: args.operation,
        projections: args
            .projections
            .unwrap_or_else(|| vec![Projection::AttnOut, Projection::Down]),
        vector_tensor: args.vector_tensor,
        target,
        drift,
        scratch: scratch.clone(),
    };
    let report = lab.validate().and_then(|()| {
        sweep::run(
            &store,
            &model,
            &grid,
            args.max_drift,
            &mut lab,
            &deps.interrupted,
        )
    });
    let _ = std::fs::remove_dir_all(&scratch);
    let report = report.map_err(failure)?;
    let human = match report.best {
        Some(i) => {
            let best = &report.points[i];
            tr!(
                "{} point(s), front of {}; best trade-off {}: gain {:+.4}, drift {:.4}, copy on \
                 checkpoint {}\n",
                "{} point(s), front de {} ; meilleur compromis {} : gain {:+.4}, dérive {:.4}, copie sur le checkpoint {}\n",
                report.points.len(),
                report.front.len(),
                best.candidate.label(),
                best.gain,
                best.drift,
                report.restored
            )
        }
        None => tr!(
            "{} point(s), no gain under max_drift {}: copy put back on the base (checkpoint \
             {})\n",
            "{} point(s), aucun gain sous max_drift {} : copie remise sur la base (checkpoint {})\n",
            report.points.len(),
            report.max_drift,
            report.restored
        ),
    };
    Ok(Outcome::ok(json!(report), human))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_schemas_ask_for_what_each_action_needs() {
        let defs = definitions();
        let names: Vec<_> = defs.iter().map(|d| d["name"].as_str().unwrap()).collect();
        assert_eq!(names, NAMES);
        let sweep = &defs[1]["inputSchema"];
        let required: Vec<_> = sweep["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for key in [
            "model",
            "vectors",
            "operation",
            "alphas",
            "layers",
            "max_drift",
            "target",
            "drift",
        ] {
            assert!(required.contains(&key), "{key}");
        }
        let actions = &defs[0]["inputSchema"]["properties"]["action"];
        assert_eq!(
            actions.to_string().matches("description").count(),
            3,
            "{actions}"
        );
    }
}
