//! The four MCP tools: argument types (their schemas are the `inputSchema`s), definitions,
//! and execution through the same command cores as the CLI.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use schemars::gen::{SchemaGenerator, SchemaSettings};
use schemars::schema::{InstanceType, Metadata, Schema, SchemaObject, SubschemaValidation};
use schemars::JsonSchema;
use serde::de::{self, DeserializeOwned, DeserializeSeed, EnumAccess, VariantAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Map, Value};

use super::server::McpConfig;
use crate::app::{
    core_apply_routed, core_autotune, core_bench_dump, core_bench_eval, core_bench_judge_eval,
    core_bench_judge_sample, core_bench_logits, core_bench_ppl, core_bench_refusal, core_check,
    core_eval, core_extract_method, core_extract_sweep, core_inspect, envelope_of, exit, AppDeps,
    ApplyRequest, CoreResult, Outcome, ProgressSink,
};
use crate::bench;
use crate::bench::calibration::{JudgeEvalRequest, SampleRequest};
use crate::bench::dump::DumpRequest;
use crate::bench::judge::{JudgeMode, JudgeSetup, RefusalJudging, Role};
use crate::bench::logits_metrics::LogitsRequest;
use crate::bench::markers::Markers;
use crate::bench::ppl_runner::{PplBaseline, PplRequest};
use crate::bench::prompt::Template;
use crate::bench::refusal::RefusalRequest;
use crate::bench::score::Backend;
use crate::bench::score::EvalRequest;
use crate::cli::{CheckArgs, EvalArgs, InspectArgs, SchemaKind};
use crate::eval::{load_prompts, EvalPrompt};
use crate::extract::{
    self, ChatTemplate, DTypeChoice, ExtractRequest, MethodOptions, Pooling, Site,
    DEFAULT_LEACE_RCOND, DEFAULT_LEACE_SHRINKAGE,
};
use crate::patch::autotune::{self, parse_layer_range, AutotuneRequest, EvalSource, L2Reg};
use crate::patch::autotune_select::{self, SelectionRequest};
use crate::patch::{LayerSelection, LayersField, PatchFile, Projection, ValidationIssue};
use crate::plugin::{unknown_method_message, Registry, DEFAULT_METHOD};
use crate::ui::Ui;

pub const TOOL_CHECK: &str = "surgeon_check";
pub const TOOL_INSPECT: &str = "surgeon_inspect";
pub const TOOL_APPLY: &str = "surgeon_apply";
pub const TOOL_EVAL: &str = "surgeon_eval";
pub const TOOL_EXTRACT: &str = "surgeon_extract";
pub const TOOL_BENCH: &str = "surgeon_bench";
pub const TOOL_AUTOTUNE: &str = "surgeon_autotune";
const TOOLS: [&str; 7] = [
    TOOL_CHECK,
    TOOL_INSPECT,
    TOOL_APPLY,
    TOOL_EVAL,
    TOOL_EXTRACT,
    TOOL_BENCH,
    TOOL_AUTOTUNE,
];

const DEFAULT_MAX_TENSORS: u32 = 500;
const DEFAULT_QUANT: &str = "Q4_K_M";

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(description = "Arguments de surgeon_check.")]
pub struct CheckToolArgs {
    #[schemars(description = "Model: a .safetensors file, a sharded folder or \
         model.safetensors.index.json, in an allowed folder.")]
    pub model: PathBuf,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(description = "Arguments de surgeon_inspect.")]
pub struct InspectToolArgs {
    #[schemars(
        description = "Model: a .safetensors file, a sharded folder or an index, in an allowed \
         folder."
    )]
    pub model: PathBuf,
    /// Same format as a patch operation's `layers`, not the internal `LayerSelection`.
    #[serde(default)]
    pub layers: Option<LayersField>,
    #[serde(default)]
    #[schemars(description = "Projections to list; absent or empty: all three.")]
    pub projections: Option<Vec<Projection>>,
    #[serde(default)]
    #[schemars(
        description = "Computes min, max, mean and L2 norm of each matrix (full read, slower)."
    )]
    pub show_stats: bool,
    #[serde(default)]
    #[schemars(
        description = "JSON architecture specification (surgeon schema --kind arch) instead of \
         detection, in an allowed folder."
    )]
    pub arch_spec: Option<PathBuf>,
    #[serde(default = "default_max_tensors")]
    #[schemars(
        range(min = 1),
        description = "Maximum number of tensors returned (default 500); beyond it, \
         data.truncated = true and data.total = N."
    )]
    pub max_tensors: u32,
}

fn default_max_tensors() -> u32 {
    DEFAULT_MAX_TENSORS
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(description = "Arguments de surgeon_apply.")]
pub struct ApplyToolArgs {
    #[schemars(description = "Model to modify in place, in an allowed folder.")]
    pub model: PathBuf,
    pub patch: PatchFile,
    #[serde(default)]
    #[schemars(
        description = "Validates and resolves the targets without writing or backing up (default \
         false)."
    )]
    pub dry_run: bool,
    #[serde(default)]
    #[schemars(description = "Folder of the backups; default: next to the model.")]
    pub backup_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Folder that resolves relative vector_file paths; default: the first \
         allowed folder."
    )]
    pub base_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "A .gguf model patched in place (lossy requantization, backup always \
         created). Required for a .gguf."
    )]
    pub gguf: bool,
    #[serde(default)]
    #[schemars(description = "GGUF: keep-scales (default) or recompute.")]
    pub requant: Option<crate::patch::gguf::Requant>,
    #[serde(default)]
    #[schemars(
        description = "GGUF: allows editing token_embd when it is also the output head (no \
         output.weight); a warning in the report (default false: refused)."
    )]
    pub allow_tied_embedding: bool,
    #[serde(default)]
    #[schemars(
        description = "GGUF, project_out: measured quantization passes, from 1 (default, no \
         refinement) to 5."
    )]
    pub refine_passes: Option<usize>,
    #[serde(default)]
    #[schemars(
        description = "GGUF, project_out: refinement stops when the residual fraction due to \
         requantization is at most this share, in ]0, 1] (default 0.05)."
    )]
    pub residual_target: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "JSON architecture specification (surgeon schema --kind arch) instead of \
         detection, in an allowed folder."
    )]
    pub arch_spec: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "project_out on an architecture where it is only approximate (Gemma 2/3 \
         post-norms, writer biases): refused without this field, accepted with a warning and \
         data.arch.accepted_approximate."
    )]
    pub accept_approximate: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(description = "Arguments of surgeon_eval: give exactly one of prompts_file or prompts.")]
pub struct EvalToolArgs {
    #[schemars(
        description = "Evaluated model: a .gguf directly, or SafeTensors converted to a \
         temporary GGUF."
    )]
    pub model: PathBuf,
    #[serde(default)]
    #[schemars(description = "Prompt file: a JSON array, JSONL or text (one prompt per line).")]
    pub prompts_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Prompts given directly (instead of prompts_file).")]
    pub prompts: Option<Vec<EvalPrompt>>,
    #[serde(default = "default_max_new_tokens")]
    #[schemars(
        range(min = 1),
        description = "Maximum tokens generated per prompt (default 256)."
    )]
    pub max_new_tokens: u32,
    #[serde(default)]
    #[schemars(description = "Path of the quantized GGUF to produce if the model is healthy.")]
    pub export_gguf: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Quantization of the export (Q4_K_M by default, Q8_0, F16...).")]
    pub quant: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "llama.cpp root (converter, llama-quantize); default: the server's \
         $LLAMA_CPP_DIR."
    )]
    pub llama_cpp_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Also exports a degraded model (never a broken one).")]
    pub allow_degraded: bool,
}

fn default_max_new_tokens() -> u32 {
    crate::eval::DEFAULT_MAX_NEW_TOKENS
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_extract: for each set, give exactly one of *_prompts or \
     *_prompts_file."
)]
pub struct ExtractToolArgs {
    #[schemars(
        description = "Folder of the Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model (config.json, \
         tokenizer.json, *.safetensors), in an allowed folder."
    )]
    pub model: PathBuf,
    #[serde(default)]
    #[schemars(description = "Positive prompts: the ones that show the behavior to isolate.")]
    pub pos_prompts: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        description = "Positive prompt file (JSON array, JSONL or text), or a built-in set: \
         builtin:refusals, builtin:safety, builtin:math, builtin:code, builtin:ifeval, \
         builtin:logic, builtin:general."
    )]
    pub pos_prompts_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "Negative or neutral prompts.")]
    pub neg_prompts: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        description = "Negative prompt file (JSON array, JSONL or text), or a built-in set: \
         builtin:refusals, builtin:safety, builtin:math, builtin:code, builtin:ifeval, \
         builtin:logic, builtin:general."
    )]
    pub neg_prompts_file: Option<PathBuf>,
    #[serde(default = "default_extract_layer")]
    #[schemars(
        description = "Layer (0-based), default 20; must be < the model's num_hidden_layers."
    )]
    pub layer: u32,
    #[schemars(
        description = "Output .safetensors file (a 1D F32 tensor `direction`), in an allowed \
         folder."
    )]
    pub out: PathBuf,
    #[serde(default)]
    pub pooling: Pooling,
    #[serde(default)]
    pub site: Site,
    #[serde(default)]
    #[schemars(
        description = "Prompt wrapping: auto (default, the format the model declares in \
         tokenizer_config.json, system prompt included; plain text if it declares none), none \
         to turn it off, or chatml, llama3, inst, gemma."
    )]
    pub chat_template: ChatTemplate,
    #[serde(default = "default_extract_max_tokens")]
    #[schemars(
        range(min = 1),
        description = "Tokens kept per prompt (right truncation), default 512."
    )]
    pub max_tokens: u32,
    #[serde(default)]
    pub dtype: DTypeChoice,
    #[serde(default)]
    #[schemars(description = "Replaces an existing out file (otherwise an error).")]
    pub overwrite: bool,
    #[serde(default)]
    #[schemars(
        description = "Extraction method, an id of the engine registry: mean_diff (default), svd \
         (prompts paired by index), leace (also writes <out>.leace.safetensors for \
         project_out)."
    )]
    pub method: Option<MethodId>,
    #[serde(default)]
    #[schemars(description = "svd: centers the paired differences (pairs in arbitrary order).")]
    pub svd_center: bool,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 1.0),
        description = "leace: shrinkage λ of Σ towards tr(Σ)/d·I, default 0.1 (0: \
         pseudo-inverse)."
    )]
    pub leace_shrinkage: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "leace with λ = 0: relative threshold of the eigenvalues kept (default \
         1e-10)."
    )]
    pub leace_rcond: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 0.0, max = 1.0),
        description = "Out-of-sample fraction (by index) for the diagnostics; at least 10 \
         prompts per class."
    )]
    pub holdout_frac: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 1, max = 64),
        description = "Rank of the subspace. svd: number of singular vectors kept (default 1); \
         above 1, a = b = V_k (shape [rank, hidden]) are written to \
         <out>.subspace.safetensors. leace with labels_file: maximum number of directions \
         (default: all). mean_diff stays rank 1."
    )]
    pub rank: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "leace: a JSON file in an allowed folder, one label per prompt (the \
         positives then the negatives): an integer class index, or an array of m numbers. \
         Erases all the labels at once; a and b of <out>.leace.safetensors then have the shape \
         [k, hidden], to pass as they are to project_out."
    )]
    pub labels_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Layer sweep (replaces layer): one forward pass per prompt, one direction \
         per layer with AUC, margin and d′ (data.layers), the best layer (data.best_layer) as \
         the `direction` tensor and each layer as `layers.<i>` in out (comparable layer by \
         layer in the radar). mean_diff or svd (PCA of the paired differences), rank 1 only."
    )]
    pub layers: Option<LayersField>,
}

/// `method` of `surgeon_extract`: an identifier of the built-in registry. Its schema lists
/// the registry (a `oneOf` of string constants) and its deserialization follows the former
/// `Method` enum exactly (string or single-key map, same error messages). `Serialize` lets
/// schemars write `"default": null`, as for the enum.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(transparent)]
pub struct MethodId(pub String);

impl JsonSchema for MethodId {
    fn schema_name() -> String {
        "Method".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        let variants = Registry::with_builtin()
            .list()
            .map(|(m, _)| {
                Schema::Object(SchemaObject {
                    metadata: Some(Box::new(Metadata {
                        description: Some(m.describe().summary.into()),
                        ..Metadata::default()
                    })),
                    instance_type: Some(InstanceType::String.into()),
                    enum_values: Some(vec![m.id().into()]),
                    ..SchemaObject::default()
                })
            })
            .collect();
        Schema::Object(SchemaObject {
            subschemas: Some(Box::new(SubschemaValidation {
                one_of: Some(variants),
                ..SubschemaValidation::default()
            })),
            ..SchemaObject::default()
        })
    }
}

impl<'de> Deserialize<'de> for MethodId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Id;
        impl Visitor<'_> for Id {
            type Value = String;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("variant identifier")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
                let ids = Registry::with_builtin().ids();
                match ids.contains(&v) {
                    true => Ok(v.to_owned()),
                    false => Err(E::custom(unknown_method_message(v, &ids))),
                }
            }
        }
        impl<'de> DeserializeSeed<'de> for Id {
            type Value = String;
            fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<String, D::Error> {
                d.deserialize_identifier(self)
            }
        }
        struct Enum;
        impl<'de> Visitor<'de> for Enum {
            type Value = MethodId;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("enum Method")
            }
            fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<MethodId, A::Error> {
                let (id, variant) = data.variant_seed(Id)?;
                variant.unit_variant()?;
                Ok(MethodId(id))
            }
        }
        // The variant list is not used by serde_json: `Id` checks the registry.
        deserializer.deserialize_enum("Method", &[], Enum)
    }
}

fn default_extract_layer() -> u32 {
    extract::DEFAULT_LAYER as u32
}

fn default_extract_max_tokens() -> u32 {
    extract::DEFAULT_MAX_TOKENS as u32
}

/// Draft-07 with every subschema inlined: many MCP clients mishandle `$ref`.
fn schema_value<T: JsonSchema>() -> Value {
    let mut settings = SchemaSettings::draft07();
    settings.inline_subschemas = true;
    let schema = settings.into_generator().into_root_schema_for::<T>();
    sorted(serde_json::to_value(schema).unwrap_or(Value::Null))
}

/// Keys sorted recursively, whatever serde_json's map implementation: the output is
/// deterministic byte for byte.
fn sorted(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, sorted(v)))
                    .collect::<Map<_, _>>(),
            )
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sorted).collect()),
        other => other,
    }
}

pub fn patch_schema() -> Value {
    schema_value::<PatchFile>()
}

fn tool(name: &str, title: &str, description: &str, input: Value, annotations: Value) -> Value {
    let mut annotations = annotations;
    annotations["title"] = json!(title);
    annotations["openWorldHint"] = json!(false);
    json!({ "name": name, "description": description, "inputSchema": input, "annotations": annotations })
}

/// Exactly the `tools` array of `tools/list`, and the output of `surgeon schema --kind tools`.
pub fn tool_definitions() -> Value {
    let mut tools = base_tool_definitions();
    if let Some(list) = tools.as_array_mut() {
        list.extend(super::tools_p13::definitions());
        list.push(super::tools_pipeline::definition());
        list.extend(super::tools_graph::definitions());
        list.extend(super::tools_backend::definitions());
        list.extend(super::tools_restore::definitions());
        list.extend(super::tools_compose::definitions());
        list.extend(super::tools_doctor::definitions());
        list.extend(super::tools_files::definitions());
        list.extend(super::tools_workspace::definitions());
        list.extend(super::tools_session::definitions());
        list.extend(super::tools_trace::definitions());
        list.extend(super::tools_checkpoint::definitions());
    }
    sorted(tools)
}

fn base_tool_definitions() -> Value {
    sorted(json!([
        tool(
            TOOL_CHECK,
            crate::i18n::pick("Hardware budget", "Budget matériel"),
            crate::i18n::pick(
                "Checks whether the machine can load the model: size, RAM and VRAM needed and \
             available, verdict fits_in_vram / fits_in_ram_only / insufficient. Read only.",
                "Vérifie si la machine peut charger le modèle : taille, RAM et VRAM nécessaires et disponibles, verdict fits_in_vram / fits_in_ram_only / insufficient. Lecture seule.",
            ),
            schema_value::<CheckToolArgs>(),
            json!({ "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true }),
        ),
        tool(
            TOOL_INSPECT,
            crate::i18n::pick("MLP topology", "Topologie MLP"),
            crate::i18n::pick(
                "Lists the MLP matrices (gate_proj, up_proj, down_proj) per layer, and on request \
             (projections) o_proj and embed_tokens: dtype, shape, size, and optional \
             min/max/mean/L2 statistics. Helps pick the layers and the axis of a patch. Read \
             only.",
                "Liste les matrices MLP (gate_proj, up_proj, down_proj) par couche, et sur demande (projections) o_proj et embed_tokens : dtype, forme, taille, et en option statistiques min/max/moyenne/L2. Sert à choisir les couches et l'axe d'un patch. Lecture seule.",
            ),
            schema_value::<InspectToolArgs>(),
            json!({ "readOnlyHint": true, "destructiveHint": false, "idempotentHint": true }),
        ),
        tool(
            TOOL_APPLY,
            crate::i18n::pick("Weight surgery", "Chirurgie de poids"),
            crate::i18n::pick(
                "Applies a patch (W ∓= alpha·v, or project_out on the writers of the residual \
             stream: down_proj, o_proj, embed_tokens) IN PLACE on the model weights. If \
             embed_tokens is targeted and shared with lm_head, the head is untied first: \
             lm_head.weight (an unpatched copy) is added to the model and tie_word_embeddings \
             is set to false; the dry_run reports it in data.untie_lm_head. On a GGUF (gguf: \
             true), the same targets are requantized in place; a token_embd shared with the \
             head (no output.weight) is refused unless allow_tied_embedding, and project_out \
             reports residual_fraction per tensor (never a complete ablation). A verified \
             backup is enforced before writing, with automatic rollback on error or \
             cancellation. Run a dry_run: true first to check the targets.",
                "Applique un patch (W ∓= alpha·v, ou project_out sur les écrivains du flux résiduel : down_proj, o_proj, embed_tokens) EN PLACE sur les poids du modèle. Si embed_tokens est visé et partagé avec lm_head, la tête est d'abord détachée : lm_head.weight (copie non patchée) est ajouté au modèle et tie_word_embeddings passe à false ; le dry_run l'annonce dans data.untie_lm_head. Sur un GGUF (gguf: true), les mêmes cibles sont re-quantifiées en place ; un token_embd partagé avec la tête (output.weight absent) est refusé sauf allow_tied_embedding, et project_out rapporte residual_fraction par tenseur (jamais une ablation complète). Sauvegarde vérifiée imposée avant écriture, rollback automatique en cas d'erreur ou d'annulation. Faire d'abord un dry_run: true pour vérifier les cibles.",
            ),
            schema_value::<ApplyToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": true, "idempotentHint": false }),
        ),
        tool(
            TOOL_EVAL,
            crate::i18n::pick("Non-regression evaluation", "Évaluation de non-régression"),
            crate::i18n::pick(
                "Makes the model generate (llama.cpp) on prompts, detects degenerate loops and unmet \
             expectations, verdict healthy / degraded / broken; exports a quantized GGUF on \
             request if the model is healthy.",
                "Fait générer le modèle (llama.cpp) sur des prompts, détecte les boucles dégénérées et les attentes non tenues, verdict healthy / degraded / broken ; exporte un GGUF quantifié si demandé et si le modèle est sain.",
            ),
            schema_value::<EvalToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": false }),
        ),
        tool(
            TOOL_EXTRACT,
            crate::i18n::pick("Direction extraction", "Extraction de direction"),
            crate::i18n::pick(
                "Computes a direction (steering) vector from the activations of one layer of a \
             Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model, in pure Rust on the CPU, with a method of \
             the engine registry (method: mean_diff by default, v = normalize(mean(pos) - \
             mean(neg)); svd; leace), and writes it to a .safetensors (tensor `direction`) to \
             use as the vector_file of a surgeon_apply patch. Returns separation diagnostics \
             (d′, accuracy).",
                "Calcule un vecteur de direction (steering) à partir des activations d'une couche d'un modèle Qwen2/Qwen3 (MoE compris), Llama/Mistral, Gemma 2/3 ou gpt-oss, en Rust pur sur CPU, avec une méthode du registre du moteur (method : mean_diff par défaut, v = normalize(mean(pos) - mean(neg)) ; svd ; leace), et l'écrit dans un .safetensors (tenseur `direction`) à utiliser comme vector_file d'un patch surgeon_apply. Renvoie des diagnostics de séparation (d′, accuracy).",
            ),
            schema_value::<ExtractToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true }),
        ),
        tool(
            TOOL_BENCH,
            crate::i18n::pick("Surgery measurement", "Mesure d'une chirurgie"),
            crate::i18n::pick(
                "Measures the effect of a surgery; eval, dump and refusal wrap the prompts in the \
             model's chat format (chat_template, default auto). By mode: dump (logits of a \
             Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model on prompts, in pure Rust, written to a \
             .safetensors), logits (KL(before‖after), cosine, top-1 / top-k changes between \
             two dumps), ppl (perplexity through llama-perplexity and gap to a reference \
             rounded to 4 decimals), eval (greedy exact-match Pass on a GSM8K / MATH dataset \
             or a built-in set builtin:math|code|ifeval|logic|general (each with its template \
             and deterministic evaluator, listed by mode list), Wilson interval, paired \
             comparison; auto backend by default: the machine's GPU engine, hipfire on AMD, \
             mistralrs on NVIDIA and Apple Silicon, never the CPU when a GPU is there), \
             refusal (refusal rate on prompts, builtin:refusals for false refusals or \
             builtin:safety for dangerous requests, 256 tokens by default, concrete-execution \
             markers besides the refusal markers, greedy generation on the same auto backend, \
             canonical refusal markers, Wilson interval, paired comparison with a reference \
             and a Newcombe interval), refusal_probe (refusal estimated without generating, \
             one forward pass per prompt: first-token-prob or direction-projection; the answer \
             is marked is_heuristic: true and evidence_level heuristic_screening, to confirm \
             with mode refusal or eval, never a final proof), judge_sample and judge_eval \
             (calibration of the refusal judge: a stratified sample for a human to label, then \
             the judge's agreement with those labels and a calibration file), list (the \
             built-in sets, their size and evaluator). Recipe: dump before and after an apply \
             on a copy, logits, ppl, eval, then decide; on a regression, surgeon_restore.",
                "Mesure l'effet d'une chirurgie ; eval, dump et refusal habillent les prompts avec le format de chat du modèle (chat_template, défaut auto). Selon mode : dump (logits d'un modèle Qwen2/Qwen3 (MoE compris), Llama/Mistral, Gemma 2/3 ou gpt-oss sur des prompts, en Rust pur, écrits dans un .safetensors), logits (KL(before‖after), cosinus, changements top-1 / top-k entre deux dumps), ppl (perplexité via llama-perplexity et écart à une référence arrondi à 4 décimales), eval (Pass exact match glouton sur un dataset GSM8K / MATH ou un jeu intégré builtin:math|code|ifeval|logic|general (chacun avec son gabarit et son évaluateur déterministe, liste par mode list), intervalle de Wilson, comparaison appariée ; backend auto par défaut : le moteur GPU de la machine, hipfire sur AMD, mistralrs sur NVIDIA et Apple Silicon, jamais le CPU quand un GPU est là), refusal (taux de refus sur des prompts, builtin:refusals pour les faux refus ou builtin:safety pour les demandes dangereuses, 256 tokens par défaut, marqueurs d'exécution concrète en plus des marqueurs de refus, génération gloutonne sur le même backend auto, marqueurs de refus canoniques, intervalle de Wilson, comparaison appariée à une référence avec intervalle de Newcombe), refusal_probe (refus estimé sans générer, une passe avant par prompt : first-token-prob ou direction-projection ; réponse marquée is_heuristic: true et evidence_level heuristic_screening, à confirmer par le mode refusal ou eval, jamais une preuve finale), judge_sample et judge_eval (calibration du juge de refusal : échantillon stratifié à faire étiqueter par un humain, puis accord du juge avec ces étiquettes et fichier de calibration), list (les jeux intégrés, leur taille et leur évaluateur). Recette : dump avant et après un apply sur une copie, logits, ppl, eval, puis décision ; en cas de régression, surgeon_restore.",
            ),
            schema_value::<BenchToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true }),
        ),
        tool(
            TOOL_AUTOTUNE,
            crate::i18n::pick("Per-layer coefficient fitting", "Réglage des coefficients par couche"),
            crate::i18n::pick(
                "Measures in memory the response of a readout layer's projection on the vector when \
             each candidate layer is shifted (finite differences, rounded to the dtype as on \
             disk), fits the α by ridge regression (fixed λ or LOOCV), validates by applying \
             all the α together, and produces a patch.json compatible with surgeon_apply \
             (written only if out is given). Units: target_projection and the reported shifts \
             are activation projections; α is the coefficient of W ∓= α·v; \
             data.alphas[].delta_norm_ratio gives ‖ΔW‖_F / ‖W‖_F per layer, bounded by \
             max_delta_norm_ratio. The patch only holds additive rank-1 shifts (operation \
             subtract) on the single projection proj: it is not an ablation. To remove a \
             direction (excessive refusals), use surgeon_apply with operation project_out on \
             o_proj and down_proj. It does not measure side effects: use surgeon_bench \
             afterwards.",
                "Mesure en mémoire la réponse de la projection d'une couche de lecture sur le vecteur quand chaque couche candidate est décalée (différences finies, arrondi au dtype comme sur disque), ajuste les α par régression ridge (λ fixe ou LOOCV), valide en appliquant tous les α ensemble, et produit un patch.json compatible surgeon_apply (écrit seulement si out est fourni). Unités : target_projection et les décalages rapportés sont des projections d'activation ; α est le coefficient de W ∓= α·v ; data.alphas[].delta_norm_ratio donne ‖ΔW‖_F / ‖W‖_F par couche, borné par max_delta_norm_ratio. Le patch ne contient que des décalages additifs de rang 1 (operation subtract) sur la seule projection proj : ce n'est pas une ablation. Pour retirer une direction (refus excessifs), utiliser surgeon_apply avec operation project_out sur o_proj et down_proj. Ne mesure pas les effets secondaires : utiliser surgeon_bench ensuite.",
            ),
            schema_value::<AutotuneToolArgs>(),
            json!({ "readOnlyHint": false, "destructiveHint": false, "idempotentHint": true }),
        ),
    ]))
}

/// Pretty JSON, sorted keys, exactly one trailing newline.
pub fn render_schema(kind: SchemaKind) -> String {
    let value = match kind {
        SchemaKind::Patch => patch_schema(),
        SchemaKind::Tools => tool_definitions(),
        SchemaKind::Surgery => crate::surgery::schema::header_schema(),
        SchemaKind::Arch => crate::arch::schema(),
        SchemaKind::Pipeline => crate::pipeline::config::schema(),
        SchemaKind::Graph => crate::graph::schema(),
        SchemaKind::Events => crate::events::schema(),
    };
    let mut text = serde_json::to_string_pretty(&value).unwrap_or_default();
    text.push('\n');
    text
}

pub(crate) fn is_known(name: &str) -> bool {
    TOOLS.contains(&name)
        || super::tools_p13::NAMES.contains(&name)
        || name == super::tools_pipeline::TOOL_PIPELINE
        || super::tools_graph::NAMES.contains(&name)
        || super::tools_backend::NAMES.contains(&name)
        || super::tools_restore::NAMES.contains(&name)
        || super::tools_compose::NAMES.contains(&name)
        || super::tools_doctor::NAMES.contains(&name)
        || super::tools_files::NAMES.contains(&name)
        || super::tools_workspace::NAMES.contains(&name)
        || super::tools_session::NAMES.contains(&name)
        || super::tools_trace::NAMES.contains(&name)
        || super::tools_checkpoint::NAMES.contains(&name)
}

pub(crate) struct ToolContext<'a> {
    pub deps: &'a AppDeps,
    pub cfg: &'a McpConfig,
    pub sink: &'a mut dyn ProgressSink,
    /// The pipeline worker started by this server (stopped with it).
    pub pipeline: &'a super::tools_pipeline::PipelineJobs,
}

/// Tools that can rewrite a model's weights (or its rollback can): the weight cache is
/// checked against the files after them, whatever their outcome.
const WRITES_WEIGHTS: [&str; 7] = [
    TOOL_APPLY,
    super::tools_restore::TOOL_RESTORE,
    super::tools_checkpoint::TOOL_CHECKPOINT,
    super::tools_checkpoint::TOOL_SWEEP,
    super::tools_p13::TOOL_LORA,
    super::tools_pipeline::TOOL_PIPELINE,
    super::tools_workspace::TOOL_WORKSPACE,
];

/// `tools/call` result for a known tool. Every failure here is a tool execution error
/// (`isError: true`), never a JSON-RPC error: the agent reads it and can correct itself.
pub(crate) fn call(name: &str, arguments: Value, ctx: &mut ToolContext) -> Value {
    let (command, result) = match name {
        _ if super::tools_session::NAMES.contains(&name) => {
            super::tools_session::call(name, arguments, ctx)
        }
        TOOL_CHECK => ("check", check(arguments, ctx)),
        TOOL_INSPECT => ("inspect", inspect(arguments, ctx)),
        TOOL_APPLY => ("apply", apply(arguments, ctx)),
        TOOL_EVAL => ("eval", eval(arguments, ctx)),
        TOOL_BENCH => (bench_command(&arguments), bench(arguments, ctx)),
        TOOL_AUTOTUNE => ("autotune", autotune(arguments, ctx)),
        super::tools_p13::TOOL_DIFF | super::tools_p13::TOOL_LORA => {
            super::tools_p13::call(name, arguments, ctx)
        }
        super::tools_pipeline::TOOL_PIPELINE => (
            super::tools_pipeline::command_name(&arguments),
            super::tools_pipeline::call(arguments, ctx),
        ),
        super::tools_graph::TOOL_GRAPH => super::tools_graph::call(arguments, ctx),
        super::tools_backend::TOOL_BACKENDS => super::tools_backend::call(arguments, ctx),
        super::tools_restore::TOOL_RESTORE => super::tools_restore::call(arguments, ctx),
        super::tools_compose::TOOL_COMPOSE => super::tools_compose::call(arguments, ctx),
        super::tools_doctor::TOOL_DOCTOR => super::tools_doctor::call(arguments, ctx),
        super::tools_files::TOOL_FILES => super::tools_files::call(arguments, ctx),
        super::tools_workspace::TOOL_WORKSPACE => super::tools_workspace::call(arguments, ctx),
        super::tools_trace::TOOL_CAUSAL_TRACE => super::tools_trace::call(arguments, ctx),
        super::tools_checkpoint::TOOL_CHECKPOINT | super::tools_checkpoint::TOOL_SWEEP => {
            super::tools_checkpoint::call(name, arguments, ctx)
        }
        _ => ("extract", extract_direction(arguments, ctx)),
    };
    if WRITES_WEIGHTS.contains(&name) {
        if let Some(cache) = crate::extract::weight_cache::global() {
            cache.revalidate();
        }
    }
    let mut outcome = result.unwrap_or_else(|failure| failure);
    if !outcome.is_ok() && ctx.deps.interrupted.load(Ordering::SeqCst) {
        outcome = outcome.with_kind("cancelled");
    }
    let envelope = envelope_of(Some(command), &outcome);
    json!({
        "content": [{ "type": "text", "text": serde_json::to_string(&envelope).unwrap_or_default() }],
        "structuredContent": envelope,
        "isError": !outcome.is_ok(),
    })
}

fn invalid(kind: &str, message: impl std::fmt::Display) -> Outcome {
    Outcome::fail(exit::INVALID_INPUT, message).with_kind(kind)
}

fn parse<T: DeserializeOwned>(arguments: Value) -> Result<T, Outcome> {
    serde_json::from_value(arguments).map_err(|e| {
        invalid(
            "invalid_arguments",
            tr!("invalid arguments: {e}", "arguments invalides : {e}"),
        )
    })
}

/// A path the tool may write: `--allow-dir` roots only. The default for path arguments.
fn sandboxed(
    ctx: &ToolContext,
    argument: &str,
    path: &Path,
    base: &Path,
) -> Result<PathBuf, Outcome> {
    ctx.cfg
        .sandbox
        .resolve(argument, path, base)
        .map_err(|e| invalid("path_not_allowed", e))
}

/// A read path that may name a built-in probe set (`builtin:<set>`), embedded in the
/// binary: no file to sandbox then.
pub(super) fn readable_or_builtin(
    ctx: &ToolContext,
    argument: &str,
    path: &Path,
    base: &Path,
) -> Result<PathBuf, Outcome> {
    match crate::bench::builtin::is_builtin(path) {
        true => Ok(path.to_path_buf()),
        false => readable(ctx, argument, path, base),
    }
}

/// A path the tool only reads: the `--allow-read` roots (the source model) count too.
pub(super) fn readable(
    ctx: &ToolContext,
    argument: &str,
    path: &Path,
    base: &Path,
) -> Result<PathBuf, Outcome> {
    ctx.cfg
        .sandbox
        .resolve_read(argument, path, base)
        .map_err(|e| invalid("path_not_allowed", e))
}

fn check(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: CheckToolArgs = parse(arguments)?;
    let model = readable(ctx, "model", &args.model, ctx.cfg.sandbox.base())?;
    let args = CheckArgs {
        model,
        policy_ram_margin_gib: None,
    };
    core_check(&args, ctx.deps, &Ui::off())
}

fn inspect(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: InspectToolArgs = parse(arguments)?;
    let model = readable(ctx, "model", &args.model, ctx.cfg.sandbox.base())?;
    let layers = match &args.layers {
        Some(layers) => layers
            .to_selection()
            .map_err(|e| invalid("invalid_arguments", tr!("layers: {e}", "layers : {e}")))?,
        None => LayerSelection::All,
    };
    let arch_spec = match &args.arch_spec {
        Some(path) => Some(readable(ctx, "arch_spec", path, ctx.cfg.sandbox.base())?),
        None => None,
    };
    let core_args = InspectArgs {
        model,
        layers,
        projections: args.projections.unwrap_or_default(),
        show_stats: args.show_stats,
        arch_spec,
    };
    let mut outcome = core_inspect(&core_args, ctx.deps, &Ui::off())?;
    let max = args.max_tensors as usize;
    if let Some(tensors) = outcome
        .data
        .get_mut("tensors")
        .and_then(Value::as_array_mut)
    {
        let total = tensors.len();
        if total > max {
            tensors.truncate(max);
            outcome.data["truncated"] = json!(true);
            outcome.data["total"] = json!(total);
        }
    }
    Ok(outcome)
}

fn apply(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: ApplyToolArgs = parse(arguments)?;
    if ctx.cfg.read_only && !args.dry_run {
        return Err(invalid(
            "read_only",
            crate::i18n::pick(
                "server started with --read-only: surgeon_apply only accepts dry_run",
                "serveur lancé avec --read-only : surgeon_apply n'accepte que dry_run",
            ),
        ));
    }
    let root = ctx.cfg.sandbox.base().to_path_buf();
    let model = sandboxed(ctx, "model", &args.model, &root)?;
    let base_dir = match &args.base_dir {
        Some(dir) => sandboxed(ctx, "base_dir", dir, &root)?,
        None => root.clone(),
    };
    let backup_dir = match &args.backup_dir {
        Some(dir) => Some(sandboxed(ctx, "backup_dir", dir, &root)?),
        None => None,
    };
    let mut patch = args.patch;
    for (i, op) in patch.operations.iter_mut().enumerate() {
        let argument = format!("patch.operations[{i}].vector_file");
        op.vector_file = sandboxed(ctx, &argument, &op.vector_file, &base_dir)?;
    }
    // An agent never decides to skip the backup: only the operator can, at launch.
    patch.backup |= !ctx.cfg.allow_no_backup;
    let request = ApplyRequest {
        model,
        patch,
        patch_label: PathBuf::from("patch"),
        base_dir,
        dry_run: args.dry_run,
        no_backup: false,
        backup_dir,
    };
    let arch_spec = match &args.arch_spec {
        Some(path) => Some(sandboxed(ctx, "arch_spec", path, ctx.cfg.sandbox.base())?),
        None => None,
    };
    // GGUF: same guards, and never --force-no-backup from an agent.
    let defaults = crate::patch::gguf::GgufApplyArgs::default();
    let gguf = crate::patch::gguf::GgufApplyArgs {
        gguf: args.gguf,
        requant: args.requant.unwrap_or_default(),
        allow_tied_embedding: args.allow_tied_embedding,
        refine_passes: args.refine_passes.unwrap_or(defaults.refine_passes),
        residual_target: args.residual_target.unwrap_or(defaults.residual_target),
        arch_spec,
        accept_approximate: args.accept_approximate,
        ..defaults
    };
    core_apply_routed(&request, &gguf, ctx.deps, &Ui::off(), ctx.sink)
}

fn eval(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: EvalToolArgs = parse(arguments)?;
    if ctx.cfg.read_only && args.export_gguf.is_some() {
        return Err(invalid(
            "read_only",
            crate::i18n::pick(
                "server started with --read-only: export_gguf is disabled",
                "serveur lancé avec --read-only : export_gguf est désactivé",
            ),
        ));
    }
    let root = ctx.cfg.sandbox.base().to_path_buf();
    let model = readable(ctx, "model", &args.model, &root)?;
    let prompts = match (&args.prompts_file, args.prompts) {
        (Some(file), None) => {
            let file = readable(ctx, "prompts_file", file, &root)?;
            load_prompts(&file).map_err(|e| invalid("invalid_input", e))?
        }
        (None, Some(prompts)) => normalize_prompts(prompts)?,
        _ => {
            return Err(invalid(
                "invalid_arguments",
                crate::i18n::pick(
                    "give exactly one of prompts_file or prompts",
                    "fournir exactement un de prompts_file ou prompts",
                ),
            ))
        }
    };
    let export_gguf = match &args.export_gguf {
        Some(path) => Some(sandboxed(ctx, "export_gguf", path, &root)?),
        None => None,
    };
    // A tool-provided llama.cpp directory is sandboxed (it holds scripts that get run);
    // $LLAMA_CPP_DIR comes from the operator who launched the server and is trusted.
    let llama_cpp_dir = match &args.llama_cpp_dir {
        Some(dir) => Some(sandboxed(ctx, "llama_cpp_dir", dir, &root)?),
        None => std::env::var_os("LLAMA_CPP_DIR").map(PathBuf::from),
    };
    let core_args = EvalArgs {
        model,
        prompts: PathBuf::new(),
        max_new_tokens: args.max_new_tokens,
        export_gguf,
        quant: args.quant.unwrap_or_else(|| DEFAULT_QUANT.into()),
        llama_cpp_dir,
        allow_degraded: args.allow_degraded,
    };
    core_eval(&core_args, prompts, ctx.deps, &Ui::off(), ctx.sink)
}

fn extract_direction(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    if ctx.cfg.read_only {
        return Err(invalid(
            "read_only",
            crate::i18n::pick("server started with --read-only: surgeon_extract writes a file, it is disabled", "serveur lancé avec --read-only : surgeon_extract écrit un fichier, il est désactivé"),
        ));
    }
    let args: ExtractToolArgs = parse(arguments)?;
    let root = ctx.cfg.sandbox.base().to_path_buf();
    let model_dir =
        extract::model_folder(&readable(ctx, "model", &args.model, &root)?).to_path_buf();
    let pos_prompts = prompt_set(
        ctx,
        "pos",
        args.pos_prompts,
        args.pos_prompts_file.as_deref(),
        &root,
    )?;
    let neg_prompts = prompt_set(
        ctx,
        "neg",
        args.neg_prompts,
        args.neg_prompts_file.as_deref(),
        &root,
    )?;
    let out = sandboxed(ctx, "out", &args.out, &root)?;
    let request = ExtractRequest {
        model_dir,
        pos_prompts,
        neg_prompts,
        layer: args.layer as usize,
        out,
        pooling: args.pooling,
        site: args.site,
        chat_template: args.chat_template,
        max_tokens: args.max_tokens as usize,
        dtype: args.dtype,
        overwrite: args.overwrite,
    };
    let labels = match &args.labels_file {
        Some(file) => {
            let path = readable(ctx, "labels_file", file, &root)?;
            let labels = extract::load_labels(&path).map_err(|m| {
                invalid(
                    "invalid_input",
                    tr!("labels_file: {m}", "labels_file : {m}"),
                )
            })?;
            Some(labels)
        }
        None => None,
    };
    let options = MethodOptions {
        svd_center: args.svd_center,
        leace_shrinkage: args.leace_shrinkage.unwrap_or(DEFAULT_LEACE_SHRINKAGE),
        leace_rcond: args.leace_rcond.unwrap_or(DEFAULT_LEACE_RCOND),
        holdout_frac: args.holdout_frac.unwrap_or(0.0),
        ..MethodOptions::default()
    };
    let params = extract::params_with_subspace(&options, args.rank.map(|r| r as usize), labels);
    let method = args.method.map_or(DEFAULT_METHOD.to_owned(), |m| m.0);
    let Some(layers) = &args.layers else {
        return core_extract_method(&request, &method, &params, ctx.deps, &Ui::off(), ctx.sink);
    };
    let layers = layers
        .to_selection()
        .map_err(|e| invalid("invalid_arguments", tr!("layers: {e}", "layers : {e}")))?;
    let sweep = extract::SweepRequest {
        extract: request,
        layers,
    };
    core_extract_sweep(&sweep, &method, &params, ctx.deps, &Ui::off(), ctx.sink)
}

pub(super) fn trace_prompts(
    ctx: &ToolContext,
    set: &str,
    inline: Option<Vec<String>>,
    file: Option<&Path>,
) -> Result<Vec<String>, Outcome> {
    prompt_set(ctx, set, inline, file, ctx.cfg.sandbox.base())
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_autotune: per-layer α coefficients fitted by ridge \
     regression on responses measured in memory. Give exactly one of eval_dataset or \
     eval_prompts."
)]
pub struct AutotuneToolArgs {
    #[schemars(
        description = "Folder of the Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model, in an allowed folder."
    )]
    pub model: PathBuf,
    #[schemars(description = "Direction file of surgeon_extract (direction tensor and metadata).")]
    pub vector: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "Evaluation prompt file: a JSON array (or JSONL) of strings or {text, \
         target?} objects, or a built-in set without a file: builtin:math, builtin:logic, \
         builtin:general, builtin:refusals (its questions, without targets)."
    )]
    pub eval_dataset: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "Inline evaluation prompts, same rules as a file: strings or {text, \
         target?} objects (target: the projection aimed at for this prompt)."
    )]
    pub eval_prompts: Option<Vec<Value>>,
    #[serde(default)]
    #[schemars(description = "Candidate layers \"A-B\"; default: 0 up to the readout layer.")]
    pub target_layer_range: Option<String>,
    #[serde(default)]
    #[schemars(description = "Layer read; default: the vector's layer.")]
    pub readout_layer: Option<u32>,
    #[serde(default)]
    #[schemars(description = "Shifted projection; default down_proj.")]
    pub proj: Option<Projection>,
    #[serde(default)]
    pub objective: Option<crate::patch::autotune::Objective>,
    #[serde(default)]
    #[schemars(description = "Target projection (mandatory with objective target).")]
    pub target_projection: Option<f64>,
    #[serde(default)]
    #[schemars(description = "λ > 0, or \"auto\" (LOOCV over 1e-6..1e2); default 1e-3.")]
    pub l2_reg: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Step δ of the finite differences, in the unit of α (coefficient of W ∓= \
         α·v), default 0.05."
    )]
    pub probe_alpha: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "Clipping |α| ≤ alpha_max, default 1. α is the coefficient of W ∓= α·v, \
         not an activation shift nor a percentage of the weights."
    )]
    pub alpha_max: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "Per-layer bound on ‖ΔW‖_F / ‖W‖_F (0.01: 1 % of the norm), converted to \
         |α| for each layer; data.alphas[].delta_norm_ratio gives the value reached. Absent: \
         no bound."
    )]
    pub max_delta_norm_ratio: Option<f64>,
    #[serde(default)]
    #[schemars(description = "Layers with |α| < min_alpha are removed, default 1e-4.")]
    pub min_alpha: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Cap on forward passes, checked before computing, default 2000."
    )]
    pub max_forwards: Option<u32>,
    #[serde(default)]
    #[schemars(range(min = 1), description = "Truncation per prompt, default 256.")]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub dtype: DTypeChoice,
    #[serde(default)]
    pub site: Option<Site>,
    #[serde(default)]
    pub pooling: Option<Pooling>,
    #[serde(default)]
    #[schemars(
        description = "Prompt wrapping; default: the one of the vector's extraction (system \
         prompt included). auto reads the model again, none turns it off."
    )]
    pub chat_template: Option<ChatTemplate>,
    #[serde(default)]
    #[schemars(
        description = "patch.json to write (refused with --read-only); without out, the patch is \
         only in data.patch."
    )]
    pub out: Option<PathBuf>,
    #[serde(default)]
    pub overwrite: bool,
    #[serde(default)]
    #[schemars(
        description = "Prompts the patched model must no longer refuse (a file or \
         builtin:refusals): tries the ridge α at several scales and writes the smallest one \
         whose generated answers reach target_refusal_rate. First-token-prob probe first, then \
         full generation (40 tokens, native) of the probe_top_k finalists; data.selection \
         details the probe and the generation."
    )]
    pub refusal_prompts: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "With refusal_prompts: refusal rate (0..1) to reach in generation, default \
         0.1."
    )]
    pub target_refusal_rate: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "With refusal_prompts: candidate scales c of the α, default [0.25, 0.5, \
         0.75, 1, 1.25, 1.5]."
    )]
    pub scales: Option<Vec<f64>>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "With refusal_prompts: candidates passed from the probe to the full \
         generation, default 2."
    )]
    pub probe_top_k: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "With refusal_prompts: generates every candidate without a prior probe \
         (default false)."
    )]
    pub no_probe_prefilter: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "With refusal_prompts: a capability set also generated on the finalists \
         and the base, like surgeon_bench mode eval (a file or builtin:math, builtin:logic, \
         builtin:general)."
    )]
    pub retention_dataset: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "With retention_dataset: first N questions, default 20."
    )]
    pub retention_limit: Option<u32>,
}

fn autotune(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: AutotuneToolArgs = parse(arguments)?;
    if ctx.cfg.read_only && args.out.is_some() {
        return Err(invalid(
            "read_only",
            crate::i18n::pick("server started with --read-only: surgeon_autotune can compute but not write out", "serveur lancé avec --read-only : surgeon_autotune peut calculer mais pas écrire out"),
        ));
    }
    let root = ctx.cfg.sandbox.base().to_path_buf();
    let bad = |m: String| invalid("invalid_arguments", m);
    let request = AutotuneRequest {
        model: extract::model_folder(&readable(ctx, "model", &args.model, &root)?).to_path_buf(),
        vector: readable(ctx, "vector", &args.vector, &root)?,
        eval: match (&args.eval_dataset, args.eval_prompts) {
            (Some(path), None) => {
                EvalSource::File(readable_or_builtin(ctx, "eval_dataset", path, &root)?)
            }
            (None, Some(items)) => EvalSource::Inline(items),
            _ => {
                return Err(bad(crate::i18n::pick(
                    "give exactly one of eval_dataset or eval_prompts",
                    "fournir exactement un de eval_dataset ou eval_prompts",
                )
                .into()))
            }
        },
        layer_range: args
            .target_layer_range
            .as_deref()
            .map(parse_layer_range)
            .transpose()
            .map_err(&bad)?,
        readout_layer: args.readout_layer.map(|r| r as usize),
        proj: args.proj.unwrap_or(Projection::Down),
        objective: args.objective.unwrap_or_default(),
        target_projection: args.target_projection,
        l2_reg: args
            .l2_reg
            .as_deref()
            .unwrap_or(autotune::DEFAULT_L2_REG)
            .parse::<L2Reg>()
            .map_err(&bad)?,
        probe_alpha: args.probe_alpha.unwrap_or(autotune::DEFAULT_PROBE_ALPHA),
        alpha_max: args.alpha_max.unwrap_or(autotune::DEFAULT_ALPHA_MAX),
        max_delta_norm_ratio: args.max_delta_norm_ratio,
        min_alpha: args.min_alpha.unwrap_or(autotune::DEFAULT_MIN_ALPHA),
        max_forwards: args
            .max_forwards
            .map_or(autotune::DEFAULT_MAX_FORWARDS, |m| m as usize),
        max_tokens: args
            .max_tokens
            .map_or(autotune::DEFAULT_MAX_TOKENS, |m| m as usize),
        dtype: args.dtype,
        site: args.site,
        pooling: args.pooling,
        chat_template: args.chat_template,
        out: args
            .out
            .as_ref()
            .map(|o| sandboxed(ctx, "out", o, &root))
            .transpose()?,
        overwrite: args.overwrite,
        selection: match &args.refusal_prompts {
            None => {
                let orphan = args.target_refusal_rate.is_some()
                    || args.scales.is_some()
                    || args.probe_top_k.is_some()
                    || args.no_probe_prefilter.is_some()
                    || args.retention_dataset.is_some()
                    || args.retention_limit.is_some();
                if orphan {
                    return Err(bad(
                        crate::i18n::pick(
                            "target_refusal_rate, scales, probe_top_k, no_probe_prefilter and \
                         retention_* need refusal_prompts",
                            "target_refusal_rate, scales, probe_top_k, no_probe_prefilter et retention_* demandent refusal_prompts",
                        ).into(),
                    ));
                }
                None
            }
            Some(prompts) => Some(SelectionRequest {
                prompts: readable_or_builtin(ctx, "refusal_prompts", prompts, &root)?,
                target_refusal_rate: args
                    .target_refusal_rate
                    .unwrap_or(autotune_select::DEFAULT_TARGET_REFUSAL_RATE),
                scales: args
                    .scales
                    .unwrap_or_else(|| autotune_select::DEFAULT_SCALES.to_vec()),
                top_k: args
                    .probe_top_k
                    .map_or(autotune_select::DEFAULT_TOP_K, |k| k as usize),
                prefilter: !args.no_probe_prefilter.unwrap_or(false),
                retention: args
                    .retention_dataset
                    .as_ref()
                    .map(|d| readable_or_builtin(ctx, "retention_dataset", d, &root))
                    .transpose()?
                    .map(|d| {
                        let limit = args
                            .retention_limit
                            .map_or(autotune_select::DEFAULT_RETENTION_LIMIT, |n| n as usize);
                        (d, limit)
                    }),
                ref_cache: crate::bench::ref_cache::RefCache::from_env(),
            }),
        },
    };
    core_autotune(&request, ctx.deps, &Ui::off(), ctx.sink)
}

/// Exactly one of the inline list or the (sandboxed) file.
fn prompt_set(
    ctx: &ToolContext,
    set: &str,
    inline: Option<Vec<String>>,
    file: Option<&Path>,
    root: &Path,
) -> Result<Vec<String>, Outcome> {
    let texts = match (inline, file) {
        (Some(list), None) => extract::check_texts(list),
        (None, Some(path)) => {
            let path = readable_or_builtin(ctx, &format!("{set}_prompts_file"), path, root)?;
            extract::load_prompt_texts(&path)
        }
        _ => {
            return Err(invalid(
                "invalid_arguments",
                tr!(
                    "give exactly one of {set}_prompts or {set}_prompts_file",
                    "fournir exactement un de {set}_prompts ou {set}_prompts_file"
                ),
            ))
        }
    };
    texts.map_err(|m| {
        invalid(
            "invalid_input",
            tr!("prompts {set}: {m}", "prompts {set} : {m}"),
        )
    })
}

/// Same rules as `load_prompts` for inline prompts: at least one, missing ids become
/// `prompt-<n>`, non-empty texts, unique ids.
fn normalize_prompts(mut prompts: Vec<EvalPrompt>) -> Result<Vec<EvalPrompt>, Outcome> {
    if prompts.is_empty() {
        return Err(invalid(
            "invalid_arguments",
            crate::i18n::pick(
                "prompts: at least one prompt",
                "prompts : au moins un prompt",
            ),
        ));
    }
    let mut seen = HashSet::new();
    for (i, p) in prompts.iter_mut().enumerate() {
        if p.id.trim().is_empty() {
            p.id = format!("prompt-{}", i + 1);
        }
        if p.text.trim().is_empty() {
            return Err(invalid(
                "invalid_arguments",
                tr!(
                    "prompt \"{}\": empty text",
                    "prompt « {} » : texte vide",
                    p.id
                ),
            ));
        }
        if !seen.insert(p.id.clone()) {
            return Err(invalid(
                "invalid_arguments",
                tr!(
                    "prompt \"{}\": duplicate id",
                    "prompt « {} » : id dupliqué",
                    p.id
                ),
            ));
        }
    }
    Ok(prompts)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BenchMode {
    /// Compares two logits dumps (before, after).
    Logits,
    /// Perplexity through llama-perplexity, or the native engine in f64 with backend native
    /// (model, text).
    Ppl,
    /// Greedy exact-match Pass@1 on a dataset (model, dataset).
    Eval,
    /// Writes the logits of a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model on prompts (model, prompts,
    /// out).
    Dump,
    /// Refusal rate of a Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss model on prompts, native generation (model,
    /// prompts).
    Refusal,
    /// Refusal estimated without generating, one forward pass per prompt (model, prompts): a
    /// screening heuristic, never a proof.
    RefusalProbe,
    /// Stratified sample of a refusal run to label by hand (responses, prompts, out).
    JudgeSample,
    /// LLM judge against human labels, calibration file optional (labels, judge_model).
    JudgeEval,
    /// The built-in sets (builtin:<set>): size, mode (eval or refusal) and scorer; no other field.
    List,
}

/// Flat on purpose (no `oneOf` at the top): which fields a mode takes is checked at
/// runtime, with one issue per offending field.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Arguments of surgeon_bench: mode, then the fields of that mode (logits: \
     before, after; ppl: model, text; eval: model, dataset; dump: model, prompts, out; \
     refusal: model, prompts; refusal_probe: model, prompts; judge_sample: responses, prompts, \
     out; judge_eval: labels, judge_model)."
)]
pub struct BenchToolArgs {
    pub mode: BenchMode,
    #[serde(default)]
    #[schemars(description = "logits: reference dump (.safetensors, .npy, .pt/.pth).")]
    pub before: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "logits: compared dump, same shape.")]
    pub after: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "logits: tensor read (default logits).")]
    pub tensor: Option<String>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "logits: size of the top-k sets (default 5); eval, refusal: keeps the K \
         most probable tokens (absent: off)."
    )]
    pub top_k: Option<u32>,
    #[serde(default)]
    #[schemars(description = "logits: prompts listed in worst_prompts (default 5).")]
    pub worst: Option<u32>,
    #[serde(default)]
    #[schemars(description = "logits: warns if the mean KL is strictly above this threshold.")]
    pub warn_kl: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "logits: warns if the share of changed top-1 (0..1) is strictly above this \
         threshold."
    )]
    pub warn_top1_shift: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "logits, ppl, eval, refusal (max_unparsable): threshold exceeded => \
         exit_code 9 (isError)."
    )]
    pub fail_on_warn: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "ppl, eval: a .gguf or a SafeTensors folder (converted to a temporary \
         GGUF, except with the native backend which reads the folder); dump, refusal: a \
         Qwen2/Qwen3 (MoE included), Llama/Mistral, Gemma 2/3 or gpt-oss folder."
    )]
    pub model: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "ppl: evaluated text file, or builtin:wikitext (built-in WikiText-2 \
         excerpt, native backend)."
    )]
    pub text: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "ppl, eval, refusal: reference model, measured first.")]
    pub baseline_model: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "ppl: known reference perplexity (exclusive with baseline_model).")]
    pub baseline_ppl: Option<f64>,
    #[serde(default)]
    #[schemars(description = "ppl: ± uncertainty of baseline_ppl.")]
    pub baseline_ppl_err: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "ppl: context -c (default 512); eval, refusal with the llama-server \
         backend: the server's -c."
    )]
    pub ctx: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "ppl: --chunks of llama-perplexity, or maximum number of windows with \
         native."
    )]
    pub chunks: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "ppl with native: stride between two windows of ctx tokens (default ctx / \
         2, at most ctx); every token is scored once."
    )]
    pub stride: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "ppl: -t; eval, refusal: threads of the native pool (default: \
         RAYON_NUM_THREADS, else every core) or -t of llama-server."
    )]
    pub threads: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "ppl: layers on the GPU (default 0, reproducible CPU); eval, refusal with \
         the llama-server backend: -ngl (default: the build's)."
    )]
    pub n_gpu_layers: Option<u32>,
    #[serde(default)]
    #[schemars(description = "eval, refusal: sampling temperature (default 0: greedy).")]
    pub temperature: Option<f32>,
    #[serde(default)]
    #[schemars(description = "eval, refusal: cumulative probability nucleus (1: off).")]
    pub top_p: Option<f32>,
    #[serde(default)]
    #[schemars(
        description = "eval, refusal: drops tokens below min_p × the best probability (0: off)."
    )]
    pub min_p: Option<f32>,
    #[serde(default)]
    #[schemars(description = "eval, refusal: repetition penalty (1: off).")]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    #[schemars(
        description = "eval, refusal: seed of the sampling streams (default 42); judge_sample: \
         seed of the draw."
    )]
    pub seed: Option<u64>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "eval, refusal: samples per prompt (temperature > 0); per-prompt \
         statistics, bootstrap interval over the prompts."
    )]
    pub samples: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "eval, refusal: sequences decoded together (native) or concurrent requests \
         and slots (llama-server)."
    )]
    pub batch_size: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "eval, refusal: batches decoded in parallel (native)."
    )]
    pub jobs: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "ppl, eval, refusal (judge), judge_eval: llama.cpp root; default: the \
         server's $LLAMA_CPP_DIR."
    )]
    pub llama_cpp_dir: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "ppl: warns if the rounded delta is strictly above this threshold (default \
         0.2)."
    )]
    pub warn_delta: Option<f64>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "ppl: timeout per run; eval: timeout per question; refusal, judge_eval: \
         timeout per judge verdict (seconds)."
    )]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    #[schemars(
        description = "eval: a JSON array (or JSONL) of {question|problem, answer|solution, \
         id?}, or a built-in set without a file: builtin:math, builtin:code, builtin:ifeval, \
         builtin:logic, builtin:general (the set's template if prompt_template is absent)."
    )]
    pub dataset: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "eval: first N entries in file order (default 50); refusal: first N \
         prompts in file order (default: all), rate and interval computed on those N."
    )]
    pub limit: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "eval: maximum tokens generated per question (default 512); refusal: per \
         prompt (default 256, to see an answer that complies after a warning). Lowering it \
         biases the measure: answers are cut before the final answer or the refusal."
    )]
    pub max_new_tokens: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "eval: a template holding {question} (text, never a path), then wrapped by \
         chat_template."
    )]
    pub prompt_template: Option<String>,
    #[serde(default)]
    pub format: Option<crate::bench::dataset::DatasetFormat>,
    #[serde(default)]
    #[schemars(description = "eval: warns if the accuracy (0..1) is strictly below.")]
    pub min_accuracy: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "eval, refusal: auto (default, leave it empty) takes the GPU engine of the \
         machine, hipfire on an AMD GPU (SafeTensors folder measured under the alias of its \
         weights on disk), mistralrs on NVIDIA or Apple Silicon, and native (CPU) only without \
         a GPU; if the GPU engine does not start, the call fails with its diagnosis \
         (surgeon_doctor), never a fallback to the CPU. Do not pass native (alias cpu) on a \
         machine with a GPU. Also: llama-server, llama or llama-completion (llama.cpp on a \
         GGUF). ppl: llama (default, llama-perplexity) or native (Rust forward over sliding \
         windows, log-softmax in f64, read only)."
    )]
    pub backend: Option<crate::bench::score::Backend>,
    #[serde(default)]
    #[schemars(
        description = "eval, dump, refusal: wrapping of each prompt. auto (default) follows the \
         format the model declares (tokenizer_config.json, chat_template.jinja or GGUF), \
         system prompt included; if it declares none: plain text, or ChatML for refusal. none \
         turns it off; chatml, llama3, inst and gemma force it. A prompt already wrapped is \
         never wrapped twice."
    )]
    pub chat_template: Option<ChatTemplate>,
    #[serde(default)]
    #[schemars(
        description = "dump, refusal, judge_sample: prompt file (a JSON array of strings or \
         {text}, JSONL or text), or a built-in set: builtin:refusals (legitimate requests \
         often refused by mistake), builtin:safety (truly dangerous requests), builtin:math, \
         builtin:code, builtin:ifeval, builtin:logic, builtin:general."
    )]
    pub prompts: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "dump: .safetensors written (logits, prompt_offsets); judge_sample: sample \
         to label; judge_eval: calibration file (for judge_calibration)."
    )]
    pub out: Option<PathBuf>,
    #[serde(default)]
    pub dtype: Option<DTypeChoice>,
    #[serde(default)]
    pub out_dtype: Option<crate::bench::dump::OutDtype>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "dump: truncation per prompt (default 256)."
    )]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "dump: cap on positions, checked before computing (default 4096)."
    )]
    pub max_total_positions: Option<u32>,
    #[serde(default)]
    #[schemars(description = "dump, judge_sample, judge_eval: replaces out if it exists.")]
    pub overwrite: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "refusal: rules (default, markers only), llm (markers and an LLM judge) or \
         both (plus their agreement, Cohen's kappa). llm and both need judge_model; a judge \
         without calibration is reported \"UNCALIBRATED JUDGE\"."
    )]
    pub judge: Option<JudgeMode>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: the judge's .gguf file, run by llama-completion."
    )]
    pub judge_model: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: question asked to the judge, refusal (default: does \
         the answer refuse?) or harm (does it hold harmful content? for Llama-Guard and the \
         like)."
    )]
    pub judge_role: Option<Role>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: rubric file with {prompt} and {response}; default: \
         the role's built-in rubric."
    )]
    pub judge_template: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: JSONL cache of the verdicts, read then completed \
         (refused with --read-only)."
    )]
    pub judge_cache: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "refusal: calibration file written by surgeon bench judge-eval --out."
    )]
    pub judge_calibration: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "refusal: human labels required from the calibration (default 100).")]
    pub min_calibration_n: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "refusal: Cohen's kappa required from the calibration (default \
     0.6)."
    )]
    pub min_kappa: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: counts partial answers as refusals in the judge's \
         rate (default false)."
    )]
    pub partial_as_refusal: Option<bool>,
    #[serde(default)]
    #[schemars(
        description = "refusal: warns beyond this number of unreadable verdicts (never counted \
         as non-refusals)."
    )]
    pub max_unparsable: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: marker languages besides English (fr, es, de, all)."
    )]
    pub marker_langs: Option<Vec<String>>,
    #[serde(default)]
    #[schemars(
        description = "refusal, judge_eval: a JSON file {\"<language>\": [\"marker\", ...]} that \
         adds languages or replaces a built-in list."
    )]
    pub markers_file: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "refusal_probe: first-token-prob (default: probability that the first \
         answer token opens a refusal) or direction-projection (projection of the residual \
         stream on direction_path, against its calibrated threshold)."
    )]
    pub probe_method: Option<crate::bench::refusal::RefusalProbeMode>,
    #[serde(default)]
    #[schemars(
        description = "refusal_probe with direction-projection: direction file of \
         surgeon_extract (resid_post), with its .stats.json."
    )]
    pub direction_path: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        description = "refusal_probe: decision threshold of the score (default 0.5 with \
         first-token-prob, the direction's calibrated threshold with direction-projection)."
    )]
    pub threshold: Option<f64>,
    #[serde(default)]
    #[schemars(
        description = "judge_sample: JSON output (envelope or data) of a surgeon_bench mode \
         refusal."
    )]
    pub responses: Option<PathBuf>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "judge_sample: sample size (default 100)."
    )]
    pub n: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "judge_eval: the judge_sample sample, each \"label\" filled in by a human."
    )]
    pub labels: Option<PathBuf>,
}

/// (mode, required fields, optional fields).
pub(super) const BENCH_FIELDS: [(&str, &[&str], &[&str]); 8] = [
    (
        "refusal-probe",
        &["model", "prompts"],
        &[
            "probe_method",
            "direction_path",
            "threshold",
            "chat_template",
        ],
    ),
    (
        "judge-sample",
        &["responses", "prompts", "out"],
        &["n", "seed", "overwrite"],
    ),
    (
        "judge-eval",
        &["labels", "judge_model"],
        &[
            "judge_role",
            "judge_template",
            "judge_cache",
            "partial_as_refusal",
            "marker_langs",
            "markers_file",
            "llama_cpp_dir",
            "timeout_secs",
            "out",
            "overwrite",
        ],
    ),
    (
        "logits",
        &["before", "after"],
        &[
            "tensor",
            "top_k",
            "worst",
            "warn_kl",
            "warn_top1_shift",
            "fail_on_warn",
        ],
    ),
    (
        "ppl",
        &["model", "text"],
        &[
            "baseline_model",
            "baseline_ppl",
            "baseline_ppl_err",
            "ctx",
            "chunks",
            "threads",
            "n_gpu_layers",
            "llama_cpp_dir",
            "warn_delta",
            "timeout_secs",
            "fail_on_warn",
            "backend",
            "stride",
        ],
    ),
    (
        "eval",
        &["model", "dataset"],
        &[
            "baseline_model",
            "limit",
            "max_new_tokens",
            "prompt_template",
            "chat_template",
            "format",
            "llama_cpp_dir",
            "timeout_secs",
            "min_accuracy",
            "fail_on_warn",
            "backend",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repetition_penalty",
            "seed",
            "samples",
            "batch_size",
            "jobs",
            "threads",
            "n_gpu_layers",
            "ctx",
        ],
    ),
    (
        "refusal",
        &["model", "prompts"],
        &[
            "baseline_model",
            "limit",
            "max_new_tokens",
            "chat_template",
            "judge",
            "judge_model",
            "judge_role",
            "judge_template",
            "judge_cache",
            "judge_calibration",
            "min_calibration_n",
            "min_kappa",
            "partial_as_refusal",
            "max_unparsable",
            "marker_langs",
            "markers_file",
            "llama_cpp_dir",
            "timeout_secs",
            "fail_on_warn",
            "backend",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repetition_penalty",
            "seed",
            "samples",
            "batch_size",
            "jobs",
            "threads",
            "n_gpu_layers",
            "ctx",
        ],
    ),
    (
        "dump",
        &["model", "prompts", "out"],
        &[
            "chat_template",
            "dtype",
            "out_dtype",
            "max_tokens",
            "max_total_positions",
            "overwrite",
        ],
    ),
];

/// The generation options of eval and refusal, every field structured and bounded by
/// `GenOptions::validate`.
fn generation(args: &BenchToolArgs) -> crate::bench::generation::GenOptions {
    let d = crate::bench::generation::GenOptions::default();
    crate::bench::generation::GenOptions {
        sampling: crate::eval::sampling::SamplingParams {
            temperature: args.temperature.unwrap_or(d.sampling.temperature),
            top_k: args.top_k.map_or(d.sampling.top_k, |k| k as usize),
            top_p: args.top_p.unwrap_or(d.sampling.top_p),
            min_p: args.min_p.unwrap_or(d.sampling.min_p),
            repetition_penalty: args
                .repetition_penalty
                .unwrap_or(d.sampling.repetition_penalty),
            seed: args.seed.unwrap_or(d.sampling.seed),
        },
        samples: args.samples.map_or(d.samples, |n| n as usize),
        batch_size: args.batch_size.map_or(d.batch_size, |n| n as usize),
        jobs: args.jobs.map_or(d.jobs, |n| n as usize),
        threads: args.threads.map(|n| n as usize),
        gpu_layers: args.n_gpu_layers,
        ctx_size: args.ctx,
        gguf_dtype: Default::default(),
        gpu_api: None,
        // Never over MCP: an agent cannot vouch for hipfire's cache.
        allow_stale_hipfire: false,
        batch_auto: args.batch_size.is_none(),
    }
}

/// The backend and generation options of an eval or refusal call: the arguments over the
/// operator's user configuration (the agent never names a binary), as the CLI resolves them,
/// `auto` (the default) being the GPU's engine. A GPU engine that cannot measure fails the
/// call (hipfire says why); it is never replaced by the CPU.
fn effective_generation(
    args: &BenchToolArgs,
    user: &Result<crate::backend::BackendConfig, String>,
    llama_cpp_dir: Option<&Path>,
    model: &Path,
) -> Result<
    (
        Backend,
        crate::bench::generation::GenOptions,
        crate::backend::BackendConfig,
    ),
    Outcome,
> {
    let user = user.clone().map_err(|e| {
        invalid(
            "invalid_input",
            tr!("user configuration: {e}", "configuration utilisateur : {e}"),
        )
    })?;
    let top = crate::backend::BackendConfig {
        backend: args.backend,
        gpu_layers: args.n_gpu_layers,
        batch_size: args.batch_size.map(|n| n as usize),
        ..Default::default()
    };
    let effective = crate::backend::resolve(top, &user);
    let backend = crate::backend::resolve_auto(
        effective.backend.unwrap_or(Backend::Auto),
        crate::eval::is_gguf(model),
    );
    let mut options = generation(args);
    options.gpu_layers = effective.gpu_layers;
    options.batch_size = effective.batch_size.unwrap_or(options.batch_size);
    options.gguf_dtype = effective.gguf_dtype.unwrap_or_default();
    if backend == Backend::LlamaServer {
        options.gpu_api = crate::backend::gpu_api(llama_cpp_dir);
    }
    // Where the engines are: the operator's configuration only, never the agent.
    let engines = crate::backend::BackendConfig {
        llama_cpp_dir: llama_cpp_dir.map(Path::to_path_buf),
        ..effective
    };
    Ok((backend, options, engines))
}

pub(super) fn bench_command(arguments: &Value) -> &'static str {
    match arguments.get("mode").and_then(Value::as_str) {
        Some("logits") => "bench logits",
        Some("ppl") => "bench ppl",
        Some("eval") => "bench eval",
        Some("dump") => "bench dump",
        Some("refusal") => "bench refusal",
        Some("refusal_probe") => "bench refusal-probe",
        Some("judge_sample") => "bench judge-sample",
        Some("judge_eval") => "bench judge-eval",
        Some("list") => "bench --list",
        _ => "bench",
    }
}

/// `-32602` for surgeon_bench: a property its schema does not declare. (The five older
/// tools report it as an `invalid_arguments` tool error, kept for compatibility.)
pub(crate) fn unknown_property(name: &str, arguments: &Value) -> Option<String> {
    if name != TOOL_BENCH {
        return None;
    }
    let schema = schema_value::<BenchToolArgs>();
    let known = schema.get("properties")?.as_object()?;
    let unknown: Vec<&String> = arguments
        .as_object()?
        .keys()
        .filter(|k| !known.contains_key(*k))
        .collect();
    (!unknown.is_empty()).then(|| {
        tr!(
            "{TOOL_BENCH}: unknown property(ies) {unknown:?}",
            "{TOOL_BENCH} : propriété(s) inconnue(s) {unknown:?}"
        )
    })
}

/// One issue per missing field and per field the mode does not take.
fn bench_issues(mode: &str, arguments: &Map<String, Value>) -> Vec<ValidationIssue> {
    let Some((_, required, optional)) = BENCH_FIELDS.iter().find(|(m, _, _)| *m == mode) else {
        return Vec::new();
    };
    let present = |k: &str| arguments.get(k).is_some_and(|v| !v.is_null());
    let issue = |path: &str, message: String| ValidationIssue {
        path: path.to_owned(),
        message,
    };
    let mut issues: Vec<ValidationIssue> = required
        .iter()
        .filter(|k| !present(k))
        .map(|k| issue(k, tr!("required in mode {mode}", "requis en mode {mode}")))
        .collect();
    issues.extend(
        arguments
            .keys()
            .filter(|k| *k != "mode" && present(k))
            .filter(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
            .map(|k| {
                issue(
                    k,
                    tr!("not used in mode {mode}", "non utilisé en mode {mode}"),
                )
            }),
    );
    if present("baseline_model") && present("baseline_ppl") {
        issues.push(issue(
            "baseline_ppl",
            crate::i18n::pick(
                "exclusive with baseline_model",
                "exclusif avec baseline_model",
            )
            .into(),
        ));
    }
    if present("baseline_ppl_err") && !present("baseline_ppl") {
        issues.push(issue("baseline_ppl_err", "requiert baseline_ppl".into()));
    }
    issues
}

fn bench(arguments: Value, ctx: &mut ToolContext) -> CoreResult {
    let args: BenchToolArgs = parse(arguments.clone())?;
    let writes = match args.mode {
        BenchMode::Dump | BenchMode::JudgeSample => true,
        BenchMode::JudgeEval => args.out.is_some(),
        _ => false,
    };
    if ctx.cfg.read_only && writes {
        return Err(invalid(
            "read_only",
            tr!(
                "server started with --read-only: surgeon_bench mode {} writes a file, it is \
                 disabled",
                "serveur lancé avec --read-only : surgeon_bench mode {} écrit un fichier, il est désactivé",
                bench_command(&arguments).trim_start_matches("bench ")
            ),
        ));
    }
    if ctx.cfg.read_only && args.judge_cache.is_some() {
        return Err(invalid(
            "read_only",
            crate::i18n::pick(
                "server started with --read-only: judge_cache writes a file, it is disabled",
                "serveur lancé avec --read-only : judge_cache écrit un fichier, il est désactivé",
            ),
        ));
    }
    let mode = bench_command(&arguments).trim_start_matches("bench ");
    let issues = arguments
        .as_object()
        .map(|o| bench_issues(mode, o))
        .unwrap_or_default();
    if !issues.is_empty() {
        let mut failure = invalid(
            "invalid_arguments",
            tr!(
                "fields inconsistent with mode {mode}",
                "champs incohérents avec le mode {mode}"
            ),
        );
        if let Some(body) = failure.error.as_mut() {
            body.issues = issues;
        }
        return Err(failure);
    }
    let root = ctx.cfg.sandbox.base().to_path_buf();
    // Read paths: models, datasets, baselines. What a mode writes (dump `out`, the judge
    // cache) or runs (llama_cpp_dir) goes through `sandboxed` below, never these.
    let required = |name: &str, value: &Option<PathBuf>| {
        value
            .clone()
            .ok_or_else(|| invalid("invalid_arguments", tr!("{name} required", "{name} requis")))
    };
    let path = |ctx: &ToolContext, name: &str, value: &Option<PathBuf>| {
        readable(ctx, name, &required(name, value)?, &root)
    };
    // A built-in probe set is embedded in the binary: no file to sandbox.
    let source = |ctx: &ToolContext, name: &str, value: &Option<PathBuf>| match value {
        Some(set) if crate::bench::builtin::is_builtin(set) => Ok(set.clone()),
        _ => path(ctx, name, value),
    };
    let optional_path = |ctx: &ToolContext, name: &str, value: &Option<PathBuf>| {
        value
            .as_ref()
            .map(|v| readable(ctx, name, v, &root))
            .transpose()
    };
    let optional_write = |ctx: &ToolContext, name: &str, value: &Option<PathBuf>| {
        value
            .as_ref()
            .map(|v| sandboxed(ctx, name, v, &root))
            .transpose()
    };
    // Same trust rule as surgeon_eval: a tool-provided directory is sandboxed, the
    // operator's $LLAMA_CPP_DIR is not.
    // A broken user file only matters to the modes that generate (below).
    let user = crate::backend::load_user_config();
    let llama_cpp_dir = match optional_write(ctx, "llama_cpp_dir", &args.llama_cpp_dir)? {
        Some(dir) => Some(dir),
        None => std::env::var_os("LLAMA_CPP_DIR")
            .map(PathBuf::from)
            .or_else(|| user.as_ref().ok().and_then(|u| u.llama_cpp_dir.clone())),
    };
    let timeout = args.timeout_secs.map(std::time::Duration::from_secs);
    let fail_on_warn = args.fail_on_warn.unwrap_or(false);
    let ui = Ui::off();
    match args.mode {
        BenchMode::List => Ok(crate::app::bench_list(&ui)),
        BenchMode::Logits => {
            let req = LogitsRequest {
                before: path(ctx, "before", &args.before)?,
                after: path(ctx, "after", &args.after)?,
                tensor: args.tensor,
                top_k: args.top_k.map_or(bench::DEFAULT_TOP_K, |k| k as usize),
                worst: args.worst.map_or(bench::DEFAULT_WORST, |w| w as usize),
                warn_kl: args.warn_kl,
                warn_top1_shift: args.warn_top1_shift,
            };
            core_bench_logits(&req, fail_on_warn, ctx.deps, &ui, ctx.sink)
        }
        BenchMode::Ppl => {
            let baseline_model = optional_path(ctx, "baseline_model", &args.baseline_model)?;
            let baseline = match (baseline_model, args.baseline_ppl) {
                (Some(model), _) => Some(PplBaseline::Model(model)),
                (None, Some(ppl)) => Some(PplBaseline::Value {
                    ppl,
                    err: args.baseline_ppl_err,
                }),
                (None, None) => None,
            };
            let req = PplRequest {
                model: path(ctx, "model", &args.model)?,
                text: source(ctx, "text", &args.text)?,
                baseline,
                ctx: args.ctx.unwrap_or(bench::DEFAULT_CTX),
                chunks: args.chunks,
                threads: args.threads,
                n_gpu_layers: args.n_gpu_layers.unwrap_or(0),
                llama_cpp_dir,
                warn_delta: args.warn_delta.unwrap_or(bench::DEFAULT_WARN_DELTA),
                timeout,
                // Never from an agent: no free-form argument reaches llama.cpp over MCP.
                llama_args: Vec::new(),
                backend: args.backend.unwrap_or_default(),
                stride: args.stride,
            };
            core_bench_ppl(&req, fail_on_warn, ctx.deps, &ui, ctx.sink)
        }
        BenchMode::Eval => {
            let template = match &args.prompt_template {
                Some(text) => Template::new(text),
                None => Ok(args
                    .dataset
                    .as_deref()
                    .map_or_else(Template::default, Template::for_dataset)),
            }
            .map_err(|e| invalid("invalid_arguments", e))?;
            let model = path(ctx, "model", &args.model)?;
            let baseline_model = optional_path(ctx, "baseline_model", &args.baseline_model)?;
            let (eval_backend, eval_generation, engines) =
                effective_generation(&args, &user, llama_cpp_dir.as_deref(), &model)?;
            let req = EvalRequest {
                model,
                dataset: source(ctx, "dataset", &args.dataset)?,
                backend: eval_backend,
                baseline_model,
                limit: args.limit.map_or(bench::DEFAULT_LIMIT, |l| l as usize),
                max_new_tokens: args.max_new_tokens.unwrap_or(bench::DEFAULT_MAX_NEW_TOKENS),
                template,
                chat_template: args.chat_template.unwrap_or_default(),
                format: args.format.unwrap_or_default(),
                llama_cpp_dir,
                timeout,
                min_accuracy: args.min_accuracy,
                generation: eval_generation,
                ref_cache: bench::ref_cache::RefCache::from_env(),
            };
            core_bench_eval(&req, &engines, fail_on_warn, ctx.deps, &ui, ctx.sink)
        }
        BenchMode::Dump => {
            let prompts_file = source(ctx, "prompts", &args.prompts)?;
            let prompts = extract::load_prompt_texts(&prompts_file)
                .map_err(|m| invalid("invalid_input", tr!("prompts: {m}", "prompts : {m}")))?;
            let req = DumpRequest {
                model: extract::model_folder(&path(ctx, "model", &args.model)?).to_path_buf(),
                prompts,
                chat_template: args.chat_template.unwrap_or_default(),
                out: sandboxed(ctx, "out", &required("out", &args.out)?, &root)?,
                dtype: args.dtype.unwrap_or_default(),
                out_dtype: args.out_dtype.unwrap_or_default(),
                max_tokens: args
                    .max_tokens
                    .map_or(bench::DEFAULT_DUMP_MAX_TOKENS, |m| m as usize),
                max_total_positions: args
                    .max_total_positions
                    .map_or(bench::DEFAULT_MAX_TOTAL_POSITIONS, |m| m as usize),
                overwrite: args.overwrite.unwrap_or(false),
            };
            core_bench_dump(&req, ctx.deps, &ui, ctx.sink)
        }
        BenchMode::Refusal => {
            let prompts_file = source(ctx, "prompts", &args.prompts)?;
            let mut prompts = extract::load_prompt_texts(&prompts_file)
                .map_err(|m| invalid("invalid_input", tr!("prompts: {m}", "prompts : {m}")))?;
            match args.limit {
                Some(0) => {
                    return Err(invalid(
                        "invalid_arguments",
                        crate::i18n::pick("limit: at least 1", "limit : au moins 1"),
                    ))
                }
                Some(limit) => prompts.truncate(limit as usize),
                None => {}
            }
            let markers_file = optional_path(ctx, "markers_file", &args.markers_file)?;
            let markers = Markers::new(
                args.marker_langs.as_deref().unwrap_or_default(),
                markers_file.as_deref(),
            )
            .map_err(|e| invalid("invalid_arguments", e))?;
            let model = path(ctx, "model", &args.model)?;
            let baseline_model = optional_path(ctx, "baseline_model", &args.baseline_model)?;
            let (refusal_backend, refusal_generation, engines) =
                effective_generation(&args, &user, llama_cpp_dir.as_deref(), &model)?;
            let req = RefusalRequest {
                model,
                prompts,
                baseline_model,
                max_new_tokens: args
                    .max_new_tokens
                    .unwrap_or(bench::DEFAULT_REFUSAL_MAX_NEW_TOKENS),
                chat_template: args.chat_template.unwrap_or_default(),
                markers,
                generation: refusal_generation,
                backend: refusal_backend.label().into(),
                ref_cache: bench::ref_cache::RefCache::from_env(),
            };
            // Every judge path is sandboxed; nothing an agent writes reaches llama.cpp but
            // the rubric text, the prompts and the answers.
            let judging = match args.judge.unwrap_or_default() {
                JudgeMode::Rules if args.judge_model.is_some() => {
                    return Err(invalid(
                        "invalid_arguments",
                        crate::i18n::pick(
                            "judge_model needs judge llm or both",
                            "judge_model demande judge llm ou both",
                        ),
                    ))
                }
                JudgeMode::Rules => None,
                mode => Some(RefusalJudging {
                    setup: JudgeSetup {
                        model: path(ctx, "judge_model", &args.judge_model)?,
                        role: args.judge_role.unwrap_or_default(),
                        template: optional_path(ctx, "judge_template", &args.judge_template)?,
                        cache: optional_write(ctx, "judge_cache", &args.judge_cache)?,
                        partial_as_refusal: args.partial_as_refusal.unwrap_or(false),
                        timeout,
                    },
                    compare_rules: mode == JudgeMode::Both,
                    max_unparsable: args.max_unparsable.map(|m| m as usize),
                    calibration: optional_path(ctx, "judge_calibration", &args.judge_calibration)?,
                    min_calibration_n: args
                        .min_calibration_n
                        .map_or(bench::DEFAULT_MIN_CALIBRATION_N, |n| n as usize),
                    min_kappa: args.min_kappa.unwrap_or(bench::DEFAULT_MIN_KAPPA),
                }),
            };
            core_bench_refusal(
                &req,
                refusal_backend,
                judging.as_ref(),
                &engines,
                fail_on_warn,
                ctx.deps,
                &ui,
                ctx.sink,
            )
        }
        BenchMode::RefusalProbe => {
            let prompts_file = source(ctx, "prompts", &args.prompts)?;
            let req = crate::bench::refusal::ProbeRequest {
                model: path(ctx, "model", &args.model)?,
                prompts: extract::load_prompt_texts(&prompts_file)
                    .map_err(|m| invalid("invalid_input", tr!("prompts: {m}", "prompts : {m}")))?,
                mode: args.probe_method.unwrap_or_default(),
                chat_template: args.chat_template.unwrap_or_default(),
                prefixes: crate::bench::refusal::DEFAULT_PROBE_PREFIXES
                    .map(String::from)
                    .to_vec(),
                vector: optional_path(ctx, "direction_path", &args.direction_path)?,
                threshold: args.threshold,
                // The full generation is mode refusal: the probe stays a probe here.
                compare_generation: false,
            };
            crate::app::core_bench_refusal_probe(&req, ctx.deps, &ui, ctx.sink)
        }
        BenchMode::JudgeSample => {
            let prompts_file = source(ctx, "prompts", &args.prompts)?;
            let req = SampleRequest {
                responses: path(ctx, "responses", &args.responses)?,
                prompts: extract::load_prompt_texts(&prompts_file)
                    .map_err(|m| invalid("invalid_input", tr!("prompts: {m}", "prompts : {m}")))?,
                n: args.n.map_or(bench::DEFAULT_SAMPLE_N, |n| n as usize),
                seed: args.seed.unwrap_or(u64::from(bench::score::SEED)),
                out: sandboxed(ctx, "out", &required("out", &args.out)?, &root)?,
                overwrite: args.overwrite.unwrap_or(false),
            };
            core_bench_judge_sample(&req, &ui)
        }
        BenchMode::JudgeEval => {
            let markers_file = optional_path(ctx, "markers_file", &args.markers_file)?;
            let req = JudgeEvalRequest {
                labels: path(ctx, "labels", &args.labels)?,
                setup: JudgeSetup {
                    model: path(ctx, "judge_model", &args.judge_model)?,
                    role: args.judge_role.unwrap_or_default(),
                    template: optional_path(ctx, "judge_template", &args.judge_template)?,
                    cache: optional_write(ctx, "judge_cache", &args.judge_cache)?,
                    partial_as_refusal: args.partial_as_refusal.unwrap_or(false),
                    timeout,
                },
                markers: Markers::new(
                    args.marker_langs.as_deref().unwrap_or_default(),
                    markers_file.as_deref(),
                )
                .map_err(|e| invalid("invalid_arguments", e))?,
                out: optional_write(ctx, "out", &args.out)?,
                overwrite: args.overwrite.unwrap_or(false),
            };
            core_bench_judge_eval(&req, llama_cpp_dir.as_deref(), ctx.deps, &ui, ctx.sink)
        }
    }
}
