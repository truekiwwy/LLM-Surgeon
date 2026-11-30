//! MCP tool `surgeon_compose`: `surgeon compose` through `patch::compose::core_compose`, the
//! same core as the CLI. The vectors are only read (an `--allow-read` root is fine); the
//! composed direction and the patch are written in an `--allow-dir` folder.

use std::path::{Path, PathBuf};

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::ToolContext;
use crate::app::{exit, CoreResult, Outcome};
use crate::cli::ComposeArgs;
use crate::patch::compose::ComposeMode;

pub const TOOL_COMPOSE: &str = "surgeon_compose";
pub(super) const NAMES: [&str; 1] = [TOOL_COMPOSE];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_compose: the vectors to remove (ablate), the directions \
     to preserve (keep), the output file (out), and optionally the patch that removes the \
     composed direction (patch_out)."
)]
pub struct ComposeToolArgs {
    #[schemars(
        length(min = 1),
        description = "Vectors to remove: files of surgeon_extract (or JSON arrays), each \
         \"path\" or \"path:alpha\" (weight in the sum, default 1)."
    )]
    pub ablate: Vec<String>,
    #[serde(default)]
    #[schemars(
        description = "Directions to preserve (capability vectors): the composed direction is \
         made orthogonal to them in mode orthogonal_preserve."
    )]
    pub keep: Option<Vec<PathBuf>>,
    #[serde(default)]
    #[schemars(
        description = "orthogonal_preserve (default): removed vectors projected out of the \
         subspace of the preserved directions (modified Gram-Schmidt, f64), explicit refusal \
         of a nearly collinear vector; standard: direct weighted sum; ties: TIES-Merging (top \
         density of the magnitudes, elected sign, mean of the aligned contributions); dare: \
         DARE (random drop at drop_rate, rescaling 1/(1-p), seed seed). With ties and dare, \
         the merged direction is projected out of the preserved directions if keep is given."
    )]
    pub mode: Option<ComposeMode>,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 1.0),
        description = "ties: share of the coordinates kept per vector, the largest in magnitude, \
         in ]0, 1] (default 0.2)."
    )]
    pub density: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 0.95),
        description = "dare: drop probability of a coordinate, in [0, 0.95] (default 0.5)."
    )]
    pub drop_rate: Option<f64>,
    #[serde(default)]
    #[schemars(description = "dare: seed of the masks (default 0); same seed, same direction.")]
    pub seed: Option<u64>,
    #[schemars(
        description = "Composed direction (.safetensors): tensors direction, a and b (= unit \
         direction), in a folder allowed for writing."
    )]
    pub out: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "patch.json to write: project_out of the composed direction, with the \
         recipe (sources, sha256, alpha, cosine before/after, norm ratio) in composition."
    )]
    pub patch_out: Option<PathBuf>,
    #[serde(default)]
    pub layers: Option<crate::patch::LayersField>,
    #[serde(default)]
    #[schemars(description = "Matrices of the patch; default o_proj and down_proj.")]
    pub projections: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 1.0),
        description = "Strength of the project_out, in [0, 1] (default 1: full erasure)."
    )]
    pub alpha: Option<f32>,
    #[serde(default)]
    #[schemars(description = "Replaces out and patch_out if they exist.")]
    pub overwrite: Option<bool>,
}

pub(super) fn definitions() -> Vec<Value> {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    let schema = settings
        .into_generator()
        .into_root_schema_for::<ComposeToolArgs>();
    vec![json!({
        "name": TOOL_COMPOSE,
        "description": crate::i18n::pick(
            "Composes a direction from several extracted vectors: remove the refusal \
         while preserving capability directions (math, logic). In mode orthogonal_preserve, \
         the preserved directions are orthonormalized (modified Gram-Schmidt in f64) and each \
         removed vector is projected out of their subspace; a zero, non-finite, \
         different-dimension or nearly collinear vector is refused with its name. The modes \
         ties (TIES-Merging, density) and dare (DARE, reproducible drop_rate and seed) merge \
         the removed vectors in f64 while reducing their interference, then project the result \
         out of the preserved directions. Writes the composed direction and, with patch_out, a \
         project_out patch that carries the recipe. Orthogonality is linear: measure \
         afterwards with surgeon_bench (refusal and eval). Modifies no model.",
            "Compose une direction à partir de plusieurs vecteurs extraits : retirer le refus en préservant des directions de capacité (maths, logique). En mode orthogonal_preserve, les directions préservées sont orthonormées (Gram-Schmidt modifié en f64) et chaque vecteur retiré est projeté hors de leur sous-espace ; un vecteur nul, non fini, de dimension différente ou quasi colinéaire est refusé avec son nom. Les modes ties (TIES-Merging, density) et dare (DARE, drop_rate et seed reproductibles) fusionnent les vecteurs retirés en f64 en réduisant leurs interférences, puis projettent le résultat hors des directions préservées. Écrit la direction composée et, avec patch_out, un patch project_out qui porte la recette. L'orthogonalité est linéaire : mesurer ensuite avec surgeon_bench (refusal et eval). Ne modifie aucun modèle.",
        ),
        "inputSchema": serde_json::to_value(schema).unwrap_or(Value::Null),
        "annotations": {
            "title": crate::i18n::pick("Direction composition", "Composition de directions"),
            "readOnlyHint": false,
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": false,
        },
    })]
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}

pub(super) fn call(arguments: Value, ctx: &mut ToolContext) -> (&'static str, CoreResult) {
    ("compose", compose(arguments, ctx))
}

fn compose(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    if ctx.cfg.read_only {
        return Err(invalid(
            "read_only",
            crate::i18n::pick("server started with --read-only: surgeon_compose writes files, it is disabled", "serveur lancé avec --read-only : surgeon_compose écrit des fichiers, il est désactivé"),
        ));
    }
    let args: ComposeToolArgs = serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })?;
    let sandbox = &ctx.cfg.sandbox;
    let base = sandbox.base();
    let read = |argument: &str, path: &Path| {
        sandbox
            .resolve_read(argument, path, base)
            .map_err(|e| invalid("path_not_allowed", e))
    };
    let write = |argument: &str, path: &Path| {
        let resolved = sandbox
            .resolve(argument, path, base)
            .map_err(|e| invalid("path_not_allowed", e))?;
        match sandbox.is_read_only(&resolved) {
            true => Err(invalid(
                "path_not_allowed",
                tr!(
                    "{argument}: {} is read only",
                    "{argument} : {} est en lecture seule",
                    resolved.display()
                ),
            )),
            false => Ok(resolved),
        }
    };
    let ablate = args
        .ablate
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let (path, alpha) = crate::patch::compose::parse_weighted(spec).map_err(|e| {
                invalid(
                    "invalid_arguments",
                    tr!("ablate[{i}]: {e}", "ablate[{i}] : {e}"),
                )
            })?;
            let path = read(&format!("ablate[{i}]"), &path)?;
            Ok(format!("{}:{alpha}", path.display()))
        })
        .collect::<Result<Vec<_>, Outcome>>()?;
    let keep = args
        .keep
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(i, path)| read(&format!("keep[{i}]"), path))
        .collect::<Result<Vec<_>, _>>()?;
    let defaults = ComposeArgs {
        ablate,
        keep,
        mode: args.mode.unwrap_or_default(),
        density: args
            .density
            .unwrap_or(crate::patch::compose::DEFAULT_DENSITY),
        drop_rate: args
            .drop_rate
            .unwrap_or(crate::patch::compose::DEFAULT_DROP_RATE),
        seed: args.seed.unwrap_or(0),
        out: write("out", &args.out)?,
        patch_out: args.patch_out.map(|p| write("patch_out", &p)).transpose()?,
        layers: match args.layers {
            Some(layers) => layers
                .to_spec()
                .map_err(|e| invalid("invalid_arguments", tr!("layers: {e}", "layers : {e}")))?,
            None => "all".into(),
        },
        projections: args
            .projections
            .unwrap_or_else(|| vec!["o_proj".into(), "down_proj".into()]),
        alpha: args.alpha.unwrap_or(1.0),
        overwrite: args.overwrite.unwrap_or(false),
    };
    crate::patch::compose::core_compose(&defaults)
}
