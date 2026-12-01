use std::path::PathBuf;

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::tools::{trace_prompts, ToolContext};
use crate::app::{core_causal_trace, exit, CoreResult, Outcome};
use crate::extract::{self, ChatTemplate, Component, DTypeChoice, TraceRequest};
use crate::patch::{LayerSelection, LayersField};
use crate::ui::Ui;

pub const TOOL_CAUSAL_TRACE: &str = "surgeon_causal_trace";
pub(super) const NAMES: [&str; 1] = [TOOL_CAUSAL_TRACE];

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_causal_trace: pairs (clean prompt, corrupted prompt) \
     matched by index, for each set exactly one of *_prompts or *_prompts_file."
)]
pub struct CausalTraceToolArgs {
    #[schemars(
        description = "Folder of the Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model (config.json, \
         tokenizer.json, *.safetensors), in an allowed folder (read only is enough)."
    )]
    pub model: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "Clean prompts: the ones that produce the behavior to locate (a refused \
         request, the target style)."
    )]
    pub clean_prompts: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        description = "Clean prompt file (JSON array, JSONL or text), or a built-in set \
         builtin:<set>."
    )]
    pub clean_prompts_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Corrupted or neutral prompts, as many as clean ones, matched by index."
    )]
    pub corrupted_prompts: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        description = "Corrupted prompt file (JSON array, JSONL or text), or a built-in set \
         builtin:<set>."
    )]
    pub corrupted_prompts_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Component restored at the last token: resid (residual stream after the \
         layer, default), attn (attention output, after o_proj) or mlp (MLP output, after \
         down_proj)."
    )]
    pub component: Option<Component>,
    #[serde(default)]
    #[schemars(
        description = "Traced layers: \"all\" (default), \"A-B\", \"3,5,7\", an array or {start, \
         end}."
    )]
    pub layers: Option<LayersField>,
    #[serde(default)]
    #[schemars(
        description = "Measured target: a text whose first token (encoded without special \
         tokens, a leading space counts) is followed in log-probability. Absent: the most \
         probable token of the clean prompt."
    )]
    pub target: Option<String>,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 1.0),
        description = "Causal window: contiguous layers around the peak whose score stays at \
         least this share of the peak, in ]0, 1] (default 0.5)."
    )]
    pub window_threshold: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "Prompt wrapping: auto (default, the format the model declares), none, \
         chatml, llama3, inst or gemma."
    )]
    pub chat_template: ChatTemplate,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Tokens kept per prompt (right truncation), default 512."
    )]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub dtype: DTypeChoice,
}

pub(super) fn definitions() -> Vec<Value> {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    let schema = settings
        .into_generator()
        .into_root_schema_for::<CausalTraceToolArgs>();
    vec![json!({
        "name": TOOL_CAUSAL_TRACE,
        "description": crate::i18n::pick(
            "Locates the layers responsible for a behavior by activation patching \
         (causal tracing), in pure Rust on the CPU. For each pair (clean prompt, corrupted \
         prompt), the clean output of the chosen component (resid, attn or mlp) at the last \
         token is injected back layer by layer into the corrupted pass; layer score = (log \
         p_restored − log p_corrupted) / (log p_clean − log p_corrupted) on the target token, \
         averaged over the pairs (1: the layer alone restores the clean output). Returns the \
         per-layer profile (data.layers), the ranking (data.ranking) and the contiguous causal \
         window around the peak (data.window.layers, in the layers format of surgeon_compose \
         and surgeon_graph). Cost: 2 + number of layers forward passes per pair. Writes no \
         file.",
            "Localise les couches responsables d'un comportement par restauration d'activation (causal tracing), en Rust pur sur CPU. Pour chaque paire (prompt propre, prompt corrompu), la sortie propre du composant choisi (resid, attn ou mlp) au dernier token est réinjectée couche par couche dans la passe corrompue ; score de la couche = (log p_restauré − log p_corrompu) / (log p_propre − log p_corrompu) sur le token cible, moyenné sur les paires (1 : la couche suffit à rétablir la sortie propre). Renvoie le profil par couche (data.layers), le classement (data.ranking) et la fenêtre causale contiguë autour du pic (data.window.layers, au format layers de surgeon_compose et de surgeon_graph). Coût : 2 + nombre de couches passes avant par paire. N'écrit aucun fichier.",
        ),
        "inputSchema": serde_json::to_value(schema).unwrap_or(Value::Null),
        "annotations": {
            "title": crate::i18n::pick("Causal tracing per layer", "Traçage causal par couche"),
            "readOnlyHint": true,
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
    ("causal_trace", causal_trace(arguments, ctx))
}

fn causal_trace(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: CausalTraceToolArgs = serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })?;
    let sandbox = &ctx.cfg.sandbox;
    let model = sandbox
        .resolve_read("model", &args.model, sandbox.base())
        .map_err(|e| invalid("path_not_allowed", e))?;
    let clean_prompts = trace_prompts(
        ctx,
        "clean",
        args.clean_prompts,
        args.clean_prompts_file.as_deref(),
    )?;
    let corrupted_prompts = trace_prompts(
        ctx,
        "corrupted",
        args.corrupted_prompts,
        args.corrupted_prompts_file.as_deref(),
    )?;
    let layers = match &args.layers {
        Some(layers) => layers
            .to_selection()
            .map_err(|e| invalid("invalid_arguments", tr!("layers: {e}", "layers : {e}")))?,
        None => LayerSelection::All,
    };
    let request = TraceRequest {
        model_dir: extract::model_folder(&model).to_path_buf(),
        clean_prompts,
        corrupted_prompts,
        component: args.component.unwrap_or_default(),
        layers,
        target: args.target,
        window_threshold: args
            .window_threshold
            .unwrap_or(extract::DEFAULT_WINDOW_THRESHOLD),
        chat_template: args.chat_template,
        max_tokens: args
            .max_tokens
            .map_or(extract::DEFAULT_MAX_TOKENS, |m| m as usize),
        dtype: args.dtype,
    };
    core_causal_trace(&request, ctx.deps, &Ui::off(), ctx.sink)
}
