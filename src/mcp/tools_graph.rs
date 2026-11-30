//! MCP tool `surgeon_graph`: argument type (its schema is the `inputSchema`), definition,
//! and execution through `core_graph_with`, the same core as the CLI.
//!
//! Without `out_dir` the call is read-only and returns the bounded summary of
//! [`crate::graph::output::summary`]; with `out_dir` it writes the selected files. A server
//! started with `--read-only` therefore accepts the former and refuses the latter (and a
//! cache directory, which also writes).

use std::path::{Path, PathBuf};
use std::str::FromStr;

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::ToolContext;
use crate::app::{exit, CoreResult, Outcome};
use crate::graph::{
    ColorScaleArg, EdgeMode, EdgeWeight, GraphArgs, MatrixArg, OutputFormat, PaletteArg,
    DEFAULT_OVERSAMPLE, DEFAULT_POWER_ITERS, DEFAULT_RANK,
};

pub const TOOL_GRAPH: &str = "surgeon_graph";
pub(super) const NAMES: [&str; 1] = [TOOL_GRAPH];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_graph: directed graph of the residual-stream \
     writes/reads, with certified spectral bounds. Without out_dir, returns a bounded summary \
     and writes nothing."
)]
pub struct GraphToolArgs {
    #[schemars(
        description = "Model: a .safetensors, a sharded folder or a .gguf, in an allowed folder."
    )]
    pub model: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "Output folder (graph.json, graph.dot, graph.mmd, matrices.csv, edges.csv, \
         graph.ndjson). Absent: bounded summary only, no file written."
    )]
    pub out_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Formats written with out_dir: json, dot, mmd, csv, ndjson (graph.ndjson: \
         a GraphPatch snapshot, opened and followed by surgeon-gui)."
    )]
    pub format: Option<Vec<OutputFormat>>,
    #[serde(default)]
    #[schemars(description = "Layers kept: 0, 1-3, 0,2,4 or all.")]
    pub layers: Option<String>,
    #[serde(default)]
    #[schemars(description = "Matrices kept: q,k,v,o,gate,up,down,embed,lm_head.")]
    pub matrices: Option<Vec<MatrixArg>>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Target rank of the randomized SVD (default 32)."
    )]
    pub rank: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 0),
        description = "Extra columns of the random subspace (default 8)."
    )]
    pub oversample: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 0, max = 64),
        description = "Power iterations of the SVD (default 2)."
    )]
    pub power_iters: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Seed of the SVD; same seed, same numbers (default 0).")]
    pub seed: Option<u64>,
    #[serde(default)]
    #[schemars(
        range(min = 0),
        description = "Obsolete, no effect: the exact spectrum is computed only if min(m, n) <= \
         rank + oversample + 4."
    )]
    pub full_spectrum_max_dim: Option<usize>,
    #[serde(default)]
    #[schemars(description = "Edges: adjacent (default), all, or topk:N.")]
    pub edges: Option<String>,
    #[serde(default)]
    #[schemars(description = "Minimum raw alignment (0 keeps everything).")]
    pub min_alignment: Option<f64>,
    #[serde(default)]
    #[schemars(description = "Edge weight: alignment (default) or coupling.")]
    pub edge_weight: Option<EdgeWeight>,
    #[serde(default)]
    #[schemars(description = "Residual vector as JSON ([f32]) or an f32 .bin for E_write/E_read.")]
    pub vector: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Per-channel kurtosis beyond which a channel is an outlier (default 10)."
    )]
    pub kurtosis_threshold: Option<f64>,
    #[serde(default)]
    #[schemars(description = "Color scale of the edges: quantile, log, linear.")]
    pub color_scale: Option<ColorScaleArg>,
    #[serde(default)]
    #[schemars(description = "Palette: diverging (default) or cb-safe.")]
    pub palette: Option<PaletteArg>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Maximum number of matrices processed (the largest first)."
    )]
    pub max_nodes: Option<usize>,
    #[serde(default)]
    #[schemars(description = "Folder of the JSONL cache (no cache if absent).")]
    pub cache_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Neither writes nor reads the cache.")]
    pub no_cache: bool,
    #[serde(default)]
    #[schemars(description = "Reuses a partial cache (needs cache_dir).")]
    pub resume: bool,
    #[serde(default)]
    #[schemars(description = "Estimates the passes, bytes and duration without running the SVDs.")]
    pub estimate: bool,
    #[serde(default)]
    #[schemars(
        range(min = 0, max = 1024),
        description = "Rayon threads (0: the system default)."
    )]
    pub jobs: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Replaces the existing outputs.")]
    pub overwrite: bool,
    #[serde(default)]
    #[schemars(
        description = "Wall-clock cap in seconds; the task is cancelled (kind cancelled) beyond \
         it."
    )]
    pub max_seconds: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "Reference compared with the model, in an allowed folder: a model \
         (analyzed with the same parameters) or a graph.json already exported. Adds \
         baseline_diff (deltas of effective rank, norm and alignment)."
    )]
    pub baseline: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Fast fingerprint (size, date, three 1 MiB windows per file) instead of \
         the full SHA-256; model.hash_mode is then fast."
    )]
    pub fast_hash: bool,
}

pub(super) fn definitions() -> Vec<Value> {
    vec![tool(
        TOOL_GRAPH,
        crate::i18n::pick("Weight graph", "Graphe de poids"),
        crate::i18n::pick(
            "Turns the residual-stream matrices into a directed graph: writes (embed, o_proj, \
         down_proj) to later reads (q/k/v, gate/up, lm_head), with subspace alignment, energy \
         coupling, principal angle, bounded energy erank, certified stable rank, kurtosis and \
         outlier channels. Without out_dir: bounded summary only, no file. With out_dir: \
         graph.json (schema surgeon schema --kind graph), graph.dot, graph.mmd, matrices.csv, \
         edges.csv, graph.ndjson (GraphPatch stream for surgeon-gui). baseline compares with a \
         reference (a model or a graph.json). The full graph is never returned inline.",
            "Transforme les matrices du flux résiduel en graphe orienté : écritures (embed, o_proj, down_proj) vers lectures postérieures (q/k/v, gate/up, lm_head), avec alignement de sous-espaces, couplage énergétique, angle principal, erank énergétique borné, rang stable certifié, kurtosis et canaux outliers. Sans out_dir : synthèse bornée seulement, aucun fichier. Avec out_dir : graph.json (schéma surgeon schema --kind graph), graph.dot, graph.mmd, matrices.csv, edges.csv, graph.ndjson (flux GraphPatch pour surgeon-gui). baseline compare à une référence (modèle ou graph.json). Le graphe complet n'est jamais renvoyé en ligne.",
        ),
        schema_value::<GraphToolArgs>(),
        json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true }),
    )]
}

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

pub(super) fn call(arguments: Value, ctx: &mut ToolContext) -> (&'static str, CoreResult) {
    ("graph", graph(arguments, ctx))
}

fn graph(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: GraphToolArgs = parse(arguments)?;
    if ctx.cfg.read_only && (args.out_dir.is_some() || args.cache_dir.is_some()) {
        return Err(invalid(
            "read_only",
            crate::i18n::pick("server started with --read-only: surgeon_graph writes neither out_dir nor cache_dir", "serveur lancé avec --read-only : surgeon_graph n'écrit ni out_dir ni cache_dir"),
        ));
    }
    let edges = match &args.edges {
        Some(text) => EdgeMode::from_str(text).map_err(|e| invalid("invalid_arguments", e))?,
        None => EdgeMode::Adjacent,
    };
    let format = args.format.unwrap_or_else(|| vec![OutputFormat::Json]);
    let core = GraphArgs {
        model: readable(ctx, "model", &args.model)?,
        out_dir: optional_path(ctx, "out_dir", &args.out_dir)?,
        format,
        layers: args.layers,
        matrices: args.matrices.unwrap_or_default(),
        rank: args.rank.map_or(DEFAULT_RANK, |r| r as usize),
        oversample: args.oversample.map_or(DEFAULT_OVERSAMPLE, |o| o as usize),
        power_iters: args.power_iters.map_or(DEFAULT_POWER_ITERS, |p| p as usize),
        seed: args.seed.unwrap_or(0),
        full_spectrum_max_dim: args.full_spectrum_max_dim.unwrap_or(2048),
        edges,
        min_alignment: args.min_alignment.unwrap_or(0.0),
        edge_weight: args.edge_weight.unwrap_or(EdgeWeight::Alignment),
        vector: optional_read(ctx, "vector", &args.vector)?,
        kurtosis_threshold: args.kurtosis_threshold.unwrap_or(10.0),
        color_scale: args.color_scale.unwrap_or(ColorScaleArg::Quantile),
        palette: args.palette.unwrap_or(PaletteArg::Diverging),
        max_nodes: args.max_nodes,
        cache_dir: optional_path(ctx, "cache_dir", &args.cache_dir)?,
        no_cache: args.no_cache,
        resume: args.resume,
        estimate: args.estimate,
        jobs: args.jobs.unwrap_or(0) as usize,
        overwrite: args.overwrite,
        baseline: optional_read(ctx, "baseline", &args.baseline)?,
        fast_hash: args.fast_hash,
    };
    crate::graph::core_graph_with(&core, ctx.deps, ctx.sink, args.max_seconds)
}

fn parse<T: serde::de::DeserializeOwned>(arguments: Value) -> Result<T, Outcome> {
    serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })
}

/// A path the tool may write (`out_dir`, `cache_dir`): `--allow-dir` roots only.
fn sandboxed(ctx: &ToolContext, argument: &str, path: &Path) -> Result<PathBuf, Outcome> {
    ctx.cfg
        .sandbox
        .resolve(argument, path, ctx.cfg.sandbox.base())
        .map_err(|e| invalid("path_not_allowed", e))
}

/// A path the tool only reads (the model, its baseline): `--allow-read` roots count too.
fn readable(ctx: &ToolContext, argument: &str, path: &Path) -> Result<PathBuf, Outcome> {
    ctx.cfg
        .sandbox
        .resolve_read(argument, path, ctx.cfg.sandbox.base())
        .map_err(|e| invalid("path_not_allowed", e))
}

fn optional_read(
    ctx: &ToolContext,
    argument: &str,
    path: &Option<PathBuf>,
) -> Result<Option<PathBuf>, Outcome> {
    path.as_ref()
        .map(|p| readable(ctx, argument, p))
        .transpose()
}

fn optional_path(
    ctx: &ToolContext,
    argument: &str,
    path: &Option<PathBuf>,
) -> Result<Option<PathBuf>, Outcome> {
    path.as_ref()
        .map(|p| sandboxed(ctx, argument, p))
        .transpose()
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}
