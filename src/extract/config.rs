//! `config.json` of a decoder with a native forward (the model types of
//! [`SUPPORTED_MODEL_TYPES`], the ids of `arch::FORWARD_IDS`). They share the HF layout
//! (`model.layers.{i}`, pre-norm RMSNorm, rotate-half RoPE, GQA, gated MLP) and differ by:
//!
//! ```text
//!              q/k/v, o bias    q/k norm   norms                 attention               FFN
//! qwen2        q/k/v always     no         RMSNorm               causal                  SwiGLU
//! llama        attention_bias   no         RMSNorm               causal                  SwiGLU (mlp_bias)
//! mistral      never            no         RMSNorm               causal                  SwiGLU
//! qwen3        attention_bias   yes        RMSNorm               causal                  SwiGLU
//! ministral3   never            no         RMSNorm               YaRN, Llama 4 q scale   SwiGLU
//! gemma2       attention_bias   no         (1 + w), sandwich     softcap, local/global   GeGLU, logit softcap
//! gemma3_text  attention_bias   (1 + w)    (1 + w), sandwich     local/global RoPE       GeGLU
//! qwen3_moe    attention_bias   yes        RMSNorm               causal                  top-k experts (softmax)
//! gpt_oss      attention_bias   no         RMSNorm               sinks, local/global     top-k experts (clamped GLU)
//! ```
//!
//! (transformers 5.24 `modeling_*.py`, read on 2026-12-01.) Multimodal configs (`gemma3`,
//! `mistral3`) are read through their `text_config`; the class defaults of transformers fill
//! the keys a config omits for the types added with them. The v5 `rope_parameters` form is
//! read as `rope_theta` / `rope_scaling`. RoPE scaling: none, `llama3`, `linear` or `yarn`;
//! any other type is refused rather than run wrong. Other architectures are
//! `unsupported_architecture`: their weights can still be patched (`arch`), not run here.

use std::path::Path;

use candle_nn::Activation;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::error::{ExtractError, Result};

/// `model_type` values with a forward (`gemma3` and `mistral3` through their text model).
pub const SUPPORTED_MODEL_TYPES: [&str; 11] = [
    "qwen2",
    "llama",
    "mistral",
    "qwen3",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "mistral3",
    "ministral3",
    "qwen3_moe",
    "gpt_oss",
];

/// Multimodal wrappers and the text decoders their `text_config` may hold.
const NESTED: [(&str, &[&str]); 2] = [
    ("gemma3", &["gemma3_text"]),
    ("mistral3", &["mistral", "ministral3"]),
];

/// Llama 3 frequency scaling (`rope_scaling` with `rope_type: "llama3"`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Llama3Scaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: usize,
}

/// YaRN (`rope_type: "yarn"`), as `_compute_yarn_parameters` of transformers.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct YarnScaling {
    /// `None`: `max_position_embeddings / original_max_position_embeddings`.
    #[serde(default)]
    pub factor: Option<f64>,
    pub original_max_position_embeddings: usize,
    #[serde(default)]
    pub attention_factor: Option<f64>,
    #[serde(default)]
    pub mscale: Option<f64>,
    #[serde(default)]
    pub mscale_all_dim: Option<f64>,
    #[serde(default)]
    pub beta_fast: Option<f64>,
    #[serde(default)]
    pub beta_slow: Option<f64>,
    #[serde(default = "yes")]
    pub truncate: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    Llama3(Llama3Scaling),
    /// Frequencies divided by the factor (Gemma 3's global layers).
    Linear(f32),
    Yarn(YarnScaling),
}

/// The FFN of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    /// `down(act(gate(x)) * up(x))`.
    Dense,
    /// Qwen3-MoE: softmax over the router, top-k, optionally renormalized, per-expert SwiGLU.
    Qwen3Moe,
    /// gpt-oss: top-k router logits then softmax, fused experts with biases and a clamped GLU.
    GptOss,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DecoderConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Missing in some exports: no window then, as if it spanned every position.
    #[serde(default)]
    pub sliding_window: Option<usize>,
    /// candle defaults to GELU; these checkpoints use SiLU.
    #[serde(default = "default_act")]
    pub hidden_act: Activation,
    /// Gemma 2/3's name for the activation; it wins over `hidden_act` (merged by
    /// [`parse_config`]).
    #[serde(default)]
    pub hidden_activation: Option<Activation>,
    /// Llama, Mistral, Qwen3: set when it differs from `hidden_size / num_attention_heads`.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Llama, Qwen3: biases on q/k/v and o_proj.
    #[serde(default)]
    pub attention_bias: bool,
    /// Llama: biases on the three MLP projections.
    #[serde(default)]
    pub mlp_bias: bool,
    /// Gemma: the attention scale is `query_pre_attn_scalar^-0.5`.
    #[serde(default)]
    pub query_pre_attn_scalar: Option<f64>,
    /// Gemma 2: `tanh` soft cap of the attention scores and of the output logits.
    #[serde(default)]
    pub attn_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    /// `sliding_attention` / `full_attention` per layer (Gemma, gpt-oss); derived from the
    /// architecture when absent.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    /// Gemma 3 without `layer_types`: every n-th layer is global.
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    /// Qwen3-MoE: the window applies only when this is true.
    #[serde(default)]
    pub use_sliding_window: Option<bool>,
    /// Gemma 3: RoPE base of the local (sliding) layers.
    #[serde(default)]
    pub rope_local_base_freq: Option<f64>,
    /// Qwen3-MoE spells it `num_experts`, gpt-oss `num_local_experts`.
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_local_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub decoder_sparse_step: Option<usize>,
    #[serde(default)]
    pub mlp_only_layers: Option<Vec<usize>>,
    /// gpt-oss GLU: `gate * sigmoid(alpha * gate)`, gate and up clamped to the limit.
    #[serde(default)]
    pub swiglu_alpha: Option<f64>,
    #[serde(default)]
    pub swiglu_limit: Option<f64>,
    /// Parsed from `rope_scaling` by [`parse_config`].
    #[serde(skip)]
    pub rope_scaling: Option<RopeScaling>,
    /// Ministral 3: queries scaled by `1 + beta ln(1 + floor(pos / original))`; `(beta,
    /// original_max_position_embeddings)`.
    #[serde(skip)]
    pub llama4_attn_scale: Option<(f64, usize)>,
}

/// The historical name, kept for the library API: every decoder of [`SUPPORTED_MODEL_TYPES`].
pub type Qwen2Config = DecoderConfig;

/// What a forward builds, from the model type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Variant {
    pub qkv_bias: bool,
    pub o_bias: bool,
    pub mlp_bias: bool,
    pub qk_norm: bool,
    /// Gemma: `(1 + w)` RMSNorm in f32, embeddings scaled by `sqrt(hidden)`, a learned norm
    /// on each sublayer output.
    pub gemma: bool,
    /// gpt-oss: one learned sink logit per head in the attention softmax.
    pub sinks: bool,
    /// The FFN of the sparse layers (every layer when not MoE).
    pub ffn: Ffn,
    /// transformers conventions instead of candle's: RoPE tables in f32, a sliding window of
    /// `sliding_window` positions (key > query - window) on the layers that have one.
    pub hf: bool,
}

fn default_act() -> Activation {
    Activation::Silu
}

fn yes() -> bool {
    true
}

impl DecoderConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// candle's reference applies the window whatever `use_sliding_window` says; with
    /// prompts capped by `--max-tokens` it never bites on real Qwen2 configs.
    pub fn sliding_window(&self) -> usize {
        self.sliding_window.unwrap_or(self.max_position_embeddings)
    }

    pub fn variant(&self) -> Variant {
        let bias = self.attention_bias;
        let base = Variant {
            qkv_bias: bias,
            o_bias: bias,
            mlp_bias: false,
            qk_norm: false,
            gemma: false,
            sinks: false,
            ffn: Ffn::Dense,
            hf: true,
        };
        match self.model_type.as_str() {
            "qwen2" => Variant {
                qkv_bias: true,
                o_bias: false,
                hf: false,
                ..base
            },
            "qwen3" => Variant {
                qk_norm: true,
                hf: false,
                ..base
            },
            "mistral" => Variant {
                qkv_bias: false,
                o_bias: false,
                hf: false,
                ..base
            },
            "ministral3" => Variant {
                qkv_bias: false,
                o_bias: false,
                ..base
            },
            "gemma2" => Variant {
                gemma: true,
                ..base
            },
            "gemma3_text" => Variant {
                gemma: true,
                qk_norm: true,
                ..base
            },
            "qwen3_moe" => Variant {
                qk_norm: true,
                ffn: Ffn::Qwen3Moe,
                ..base
            },
            "gpt_oss" => Variant {
                sinks: true,
                ffn: Ffn::GptOss,
                ..base
            },
            // llama
            _ => Variant {
                mlp_bias: self.mlp_bias,
                hf: false,
                ..base
            },
        }
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts.or(self.num_local_experts).unwrap_or(0)
    }

    /// The FFN of `layer`: Qwen3-MoE keeps a dense MLP on `mlp_only_layers` and between the
    /// sparse steps.
    pub fn ffn(&self, layer: usize) -> Ffn {
        let ffn = self.variant().ffn;
        let dense = ffn == Ffn::Qwen3Moe
            && (self
                .mlp_only_layers
                .as_ref()
                .is_some_and(|l| l.contains(&layer))
                || !(layer + 1).is_multiple_of(self.decoder_sparse_step.unwrap_or(1)));
        match dense {
            true => Ffn::Dense,
            false => ffn,
        }
    }

    /// Whether `layer` uses the sliding window (and, in Gemma 3, the local RoPE).
    pub fn is_sliding(&self, layer: usize) -> bool {
        if let Some(types) = &self.layer_types {
            return types.get(layer).is_some_and(|t| t == "sliding_attention");
        }
        match self.model_type.as_str() {
            "gemma2" | "gpt_oss" => layer.is_multiple_of(2),
            "gemma3_text" => !(layer + 1).is_multiple_of(self.sliding_window_pattern.unwrap_or(6)),
            "qwen3_moe" => self.use_sliding_window == Some(true),
            _ => true,
        }
    }

    /// Largest query - key distance `layer` attends to (`None`: every earlier position).
    pub fn layer_window(&self, layer: usize) -> Option<usize> {
        if !self.variant().hf {
            return Some(self.sliding_window());
        }
        match self.is_sliding(layer) {
            true => self.sliding_window.map(|w| w - 1),
            false => None,
        }
    }

    /// Gemma 3's sliding layers rotate with their own base and no scaling.
    pub fn local_rope(&self, layer: usize) -> bool {
        self.model_type == "gemma3_text" && self.is_sliding(layer)
    }

    pub fn attn_scale(&self) -> f64 {
        match self.query_pre_attn_scalar {
            Some(s) => s.powf(-0.5),
            None => 1f64 / f64::sqrt(self.head_dim() as f64),
        }
    }
}

pub fn load_config(model_dir: &Path) -> Result<DecoderConfig> {
    let path = model_dir.join("config.json");
    let json = std::fs::read_to_string(&path)
        .map_err(|e| ExtractError::Config(tr!("{}: {e}", "{} : {e}", path.display())))?;
    parse_config(&json)
}

/// `rope_scaling`: absent, null, `default`, `llama3`, `linear` or `yarn`.
fn parse_rope_scaling(value: Option<&Value>) -> Result<Option<RopeScaling>> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let kind = value
        .get("rope_type")
        .or_else(|| value.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("default");
    let parse = |kind: &'static str| {
        move |e: serde_json::Error| {
            ExtractError::Config(tr!("rope_scaling {kind}: {e}", "rope_scaling {kind} : {e}"))
        }
    };
    match kind {
        "default" => Ok(None),
        "llama3" => serde_json::from_value(value.clone())
            .map(|s| Some(RopeScaling::Llama3(s)))
            .map_err(parse("llama3")),
        "linear" => match value.get("factor").and_then(Value::as_f64) {
            Some(f) => Ok(Some(RopeScaling::Linear(f as f32))),
            None => Err(ExtractError::Config(
                crate::i18n::pick(
                    "rope_scaling linear: factor missing",
                    "rope_scaling linear : factor manquant",
                )
                .into(),
            )),
        },
        "yarn" => serde_json::from_value(value.clone())
            .map(|s| Some(RopeScaling::Yarn(s)))
            .map_err(parse("yarn")),
        other => Err(ExtractError::Config(tr!(
            "unsupported rope_scaling \"{other}\" (only default, llama3, linear and yarn)",
            "rope_scaling « {other} » non supporté (seuls default, llama3, linear et yarn)"
        ))),
    }
}

/// The text decoder of a multimodal config: its `text_config`, with the wrapper's
/// `tie_word_embeddings` when it sets one.
fn unnest(value: Value) -> Result<Value> {
    let outer = value
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("");
    let Some((_, inner_types)) = NESTED.iter().find(|(t, _)| *t == outer) else {
        return Ok(value);
    };
    let mut text = match value.get("text_config") {
        Some(Value::Object(text)) => text.clone(),
        _ => Map::new(),
    };
    let inner = text
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or(inner_types[0])
        .to_owned();
    if !inner_types.contains(&inner.as_str()) {
        return Err(ExtractError::UnsupportedArchitecture {
            model_type: format!("{outer}/{inner}"),
        });
    }
    text.insert("model_type".into(), Value::String(inner));
    if let Some(tie) = value.get("tie_word_embeddings") {
        text.insert("tie_word_embeddings".into(), tie.clone());
    }
    Ok(Value::Object(text))
}

/// transformers v5 writes `rope_parameters` (per layer type in Gemma 3) instead of
/// `rope_theta` / `rope_scaling`: read as the older keys, which win when both exist.
fn normalize_rope_parameters(obj: &mut Map<String, Value>) -> Result<()> {
    let Some(params) = obj
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .cloned()
    else {
        return Ok(());
    };
    let (global, local) = match params.get("full_attention") {
        Some(full) => (full.clone(), params.get("sliding_attention").cloned()),
        None => (params, None),
    };
    if let Some(theta) = global.get("rope_theta") {
        obj.entry("rope_theta").or_insert_with(|| theta.clone());
    }
    if obj.get("rope_scaling").is_none_or(Value::is_null) {
        obj.insert("rope_scaling".into(), global);
    }
    if let Some(local) = local {
        if parse_rope_scaling(Some(&local))?.is_some() {
            return Err(ExtractError::Config(
                crate::i18n::pick(
                    "rope_parameters.sliding_attention: only the default RoPE is supported",
                    "rope_parameters.sliding_attention : seul le RoPE par défaut est supporté",
                )
                .into(),
            ));
        }
        if let Some(theta) = local.get("rope_theta") {
            obj.entry("rope_local_base_freq")
                .or_insert_with(|| theta.clone());
        }
    }
    Ok(())
}

/// The class defaults of transformers 5.24 for the keys the forward reads, for the types
/// whose published configs rely on them (Gemma 3's `text_config` lists a few keys only).
fn defaults(model_type: &str) -> Option<Value> {
    Some(match model_type {
        "gemma2" => json!({
            "vocab_size": 256000, "hidden_size": 2304, "intermediate_size": 9216,
            "num_hidden_layers": 26, "num_attention_heads": 8, "num_key_value_heads": 4,
            "head_dim": 256, "max_position_embeddings": 8192, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true, "sliding_window": 4096,
            "hidden_activation": "gelu_pytorch_tanh", "query_pre_attn_scalar": 256,
            "final_logit_softcapping": 30.0, "attn_logit_softcapping": 50.0,
            "rope_theta": 10000.0
        }),
        "gemma3_text" => json!({
            "vocab_size": 262208, "hidden_size": 2304, "intermediate_size": 9216,
            "num_hidden_layers": 26, "num_attention_heads": 8, "num_key_value_heads": 4,
            "head_dim": 256, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true, "sliding_window": 4096,
            "hidden_activation": "gelu_pytorch_tanh", "query_pre_attn_scalar": 256,
            "rope_theta": 1000000.0, "rope_local_base_freq": 10000.0
        }),
        "qwen3_moe" => json!({
            "vocab_size": 151936, "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 24, "num_attention_heads": 32, "num_key_value_heads": 4,
            "max_position_embeddings": 32768, "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false, "sliding_window": 4096, "use_sliding_window": false,
            "hidden_act": "silu", "decoder_sparse_step": 1, "moe_intermediate_size": 768,
            "num_experts_per_tok": 8, "norm_topk_prob": false, "rope_theta": 10000.0
        }),
        "gpt_oss" => json!({
            "vocab_size": 201088, "hidden_size": 2880, "intermediate_size": 2880,
            "num_hidden_layers": 36, "num_attention_heads": 64, "num_key_value_heads": 8,
            "head_dim": 64, "max_position_embeddings": 131072, "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false, "sliding_window": 128, "attention_bias": true,
            "num_local_experts": 128, "num_experts_per_tok": 4, "swiglu_alpha": 1.702,
            "swiglu_limit": 7.0, "rope_theta": 150000.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0,
                "beta_slow": 1.0, "truncate": false, "original_max_position_embeddings": 4096}
        }),
        "ministral3" => json!({
            "vocab_size": 131072, "hidden_size": 4096, "intermediate_size": 14336,
            "num_hidden_layers": 34, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "max_position_embeddings": 262144, "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false, "hidden_act": "silu", "rope_theta": 1000000.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 16.0,
                "original_max_position_embeddings": 16384, "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale_all_dim": 1.0, "mscale": 1.0, "llama_4_scaling_beta": 0.1}
        }),
        _ => return None,
    })
}

fn config_error(message: &str) -> ExtractError {
    ExtractError::Config(message.to_owned())
}

/// The architecture is checked first, so an unsupported config reports its type rather
/// than a missing field.
pub fn parse_config(json: &str) -> Result<DecoderConfig> {
    let value: Value =
        serde_json::from_str(json).map_err(|e| ExtractError::Config(e.to_string()))?;
    match value.get("model_type").and_then(|v| v.as_str()) {
        Some(t) if SUPPORTED_MODEL_TYPES.contains(&t) => {}
        Some(other) => {
            return Err(ExtractError::UnsupportedArchitecture {
                model_type: other.to_owned(),
            })
        }
        None => {
            return Err(ExtractError::Config(
                crate::i18n::pick("model_type field missing", "champ model_type manquant").into(),
            ))
        }
    }
    let Value::Object(mut obj) = unnest(value)? else {
        return Err(config_error(crate::i18n::pick(
            "a JSON object expected",
            "un objet JSON attendu",
        )));
    };
    normalize_rope_parameters(&mut obj)?;
    let model_type = obj
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if let Some(Value::Object(defaults)) = defaults(&model_type) {
        for (key, default) in defaults {
            obj.entry(key).or_insert(default);
        }
    }
    let value = Value::Object(obj);
    let mut cfg: DecoderConfig =
        serde_json::from_value(value.clone()).map_err(|e| ExtractError::Config(e.to_string()))?;
    if let Some(act) = cfg.hidden_activation {
        cfg.hidden_act = act;
    }
    cfg.rope_scaling = parse_rope_scaling(value.get("rope_scaling"))?;
    let llama4_beta = value
        .get("rope_scaling")
        .and_then(|s| s.get("llama_4_scaling_beta"))
        .and_then(Value::as_f64);
    if let (Some(beta), "ministral3") = (llama4_beta, model_type.as_str()) {
        let original = value
            .get("rope_scaling")
            .and_then(|s| s.get("original_max_position_embeddings"))
            .and_then(Value::as_u64)
            .filter(|&o| o > 0)
            .ok_or_else(|| {
                config_error(crate::i18n::pick(
                    "llama_4_scaling_beta needs original_max_position_embeddings > 0",
                    "llama_4_scaling_beta demande original_max_position_embeddings > 0",
                ))
            })?;
        cfg.llama4_attn_scale = Some((beta, original as usize));
    }
    validate(&cfg)?;
    Ok(cfg)
}

fn validate(cfg: &DecoderConfig) -> Result<()> {
    let invalid = |message: &str| Err(config_error(message));
    if cfg.num_hidden_layers == 0 || cfg.hidden_size == 0 || cfg.vocab_size == 0 {
        return invalid(crate::i18n::pick(
            "num_hidden_layers, hidden_size and vocab_size must be > 0",
            "num_hidden_layers, hidden_size et vocab_size doivent être > 0",
        ));
    }
    if cfg.num_attention_heads == 0
        || (cfg.head_dim.is_none() && !cfg.hidden_size.is_multiple_of(cfg.num_attention_heads))
    {
        return invalid(crate::i18n::pick(
            "hidden_size must be a multiple of num_attention_heads",
            "hidden_size doit être un multiple de num_attention_heads",
        ));
    }
    if cfg.num_key_value_heads == 0
        || !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
    {
        return invalid(crate::i18n::pick(
            "num_attention_heads must be a multiple of num_key_value_heads",
            "num_attention_heads doit être un multiple de num_key_value_heads",
        ));
    }
    if cfg.head_dim() == 0 || !cfg.head_dim().is_multiple_of(2) {
        return invalid(crate::i18n::pick(
            "the head dimension must be even (RoPE)",
            "la dimension de tête doit être paire (RoPE)",
        ));
    }
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !positive(cfg.rms_norm_eps) || !positive(cfg.rope_theta) {
        return invalid(crate::i18n::pick(
            "rms_norm_eps and rope_theta must be finite and positive",
            "rms_norm_eps et rope_theta doivent être finis et positifs",
        ));
    }
    let optional = [
        cfg.query_pre_attn_scalar,
        cfg.attn_logit_softcapping,
        cfg.final_logit_softcapping,
        cfg.rope_local_base_freq,
        cfg.swiglu_alpha,
        cfg.swiglu_limit,
    ];
    if optional.iter().flatten().any(|&x| !positive(x)) {
        return invalid(crate::i18n::pick(
            "query_pre_attn_scalar, soft caps, rope_local_base_freq and swiglu values must be \
             finite and positive",
            "query_pre_attn_scalar, plafonds doux, rope_local_base_freq et valeurs swiglu \
             doivent être finis et positifs",
        ));
    }
    if cfg.variant().hf && cfg.sliding_window == Some(0) {
        return invalid(crate::i18n::pick(
            "sliding_window must be > 0",
            "sliding_window doit être > 0",
        ));
    }
    if let Some(types) = &cfg.layer_types {
        let known = |t: &String| matches!(t.as_str(), "sliding_attention" | "full_attention");
        if types.len() < cfg.num_hidden_layers || !types.iter().all(known) {
            return invalid(crate::i18n::pick(
                "layer_types: one sliding_attention or full_attention per layer",
                "layer_types : un sliding_attention ou full_attention par couche",
            ));
        }
    }
    if cfg.variant().ffn != Ffn::Dense {
        let experts = cfg.num_experts();
        let top_k = cfg.num_experts_per_tok.unwrap_or(0);
        let inter = match cfg.variant().ffn {
            Ffn::Qwen3Moe => cfg.moe_intermediate_size.unwrap_or(0),
            _ => cfg.intermediate_size,
        };
        if experts == 0 || top_k == 0 || top_k > experts || inter == 0 {
            return invalid(crate::i18n::pick(
                "MoE: 0 < num_experts_per_tok <= experts and an expert size > 0",
                "MoE : 0 < num_experts_per_tok <= experts et une taille d'expert > 0",
            ));
        }
        if cfg.decoder_sparse_step == Some(0) {
            return invalid(crate::i18n::pick(
                "decoder_sparse_step must be > 0",
                "decoder_sparse_step doit être > 0",
            ));
        }
    }
    match cfg.rope_scaling {
        Some(RopeScaling::Llama3(s)) => {
            let finite = [s.factor, s.low_freq_factor, s.high_freq_factor]
                .iter()
                .all(|x| x.is_finite() && *x > 0.0);
            if !finite
                || s.high_freq_factor <= s.low_freq_factor
                || s.original_max_position_embeddings == 0
            {
                return invalid(crate::i18n::pick(
                    "rope_scaling llama3: positive factors, high_freq_factor > low_freq_factor",
                    "rope_scaling llama3 : facteurs positifs, high_freq_factor > low_freq_factor",
                ));
            }
        }
        Some(RopeScaling::Linear(f)) if !(f.is_finite() && f > 0.0) => {
            return invalid(crate::i18n::pick(
                "rope_scaling linear: positive factor",
                "rope_scaling linear : facteur positif",
            ));
        }
        Some(RopeScaling::Yarn(y)) => {
            let values = [
                y.factor,
                y.attention_factor,
                y.mscale,
                y.mscale_all_dim,
                y.beta_fast,
                y.beta_slow,
            ];
            if y.original_max_position_embeddings == 0
                || values.iter().flatten().any(|&x| !positive(x))
            {
                return invalid(crate::i18n::pick(
                    "rope_scaling yarn: positive values and original_max_position_embeddings > 0",
                    "rope_scaling yarn : valeurs positives et original_max_position_embeddings > 0",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN2: &str = r#"{"model_type":"qwen2","vocab_size":64,"hidden_size":16,
        "intermediate_size":32,"num_hidden_layers":4,"num_attention_heads":2,
        "num_key_value_heads":2,"max_position_embeddings":128,"rms_norm_eps":1e-6,
        "rope_theta":10000.0,"tie_word_embeddings":false,"hidden_act":"silu"}"#;

    #[test]
    fn qwen2_parses_with_defaults() {
        let cfg = parse_config(QWEN2).unwrap();
        assert_eq!(
            (cfg.hidden_size, cfg.head_dim(), cfg.sliding_window()),
            (16, 8, 128)
        );
        assert_eq!(cfg.hidden_act, Activation::Silu);
        assert!(cfg.variant().qkv_bias && !cfg.variant().o_bias);
        assert_eq!(cfg.layer_window(3), Some(128));
        let no_act = parse_config(&QWEN2.replace(r#","hidden_act":"silu""#, "")).unwrap();
        assert_eq!(no_act.hidden_act, Activation::Silu);
    }

    #[test]
    fn llama_mistral_and_qwen3_variants() {
        let llama = parse_config(&QWEN2.replace("qwen2", "llama")).unwrap();
        let v = llama.variant();
        assert!(!v.qkv_bias && !v.o_bias && !v.mlp_bias && !v.qk_norm && !v.gemma && !v.hf);
        assert_eq!(v.ffn, Ffn::Dense);
        let qwen3 = parse_config(
            &QWEN2
                .replace("qwen2", "qwen3")
                .replace(r#""rms_norm_eps""#, r#""head_dim":12,"rms_norm_eps""#),
        )
        .unwrap();
        assert_eq!(qwen3.head_dim(), 12);
        assert!(qwen3.variant().qk_norm && !qwen3.variant().qkv_bias);
        let scaled = QWEN2.replace("qwen2", "llama").replace(
            r#""rope_theta":10000.0"#,
            r#""rope_theta":10000.0,"rope_scaling":{"rope_type":"llama3","factor":8.0,
               "low_freq_factor":1.0,"high_freq_factor":4.0,
               "original_max_position_embeddings":64}"#,
        );
        assert!(matches!(
            parse_config(&scaled).unwrap().rope_scaling,
            Some(RopeScaling::Llama3(s)) if s.factor == 8.0
        ));
        let dynamic = scaled.replace("llama3", "dynamic");
        assert!(parse_config(&dynamic)
            .unwrap_err()
            .to_string()
            .contains("dynamic"));
    }

    #[test]
    fn gemma_configs_take_the_class_defaults_and_their_layer_pattern() {
        let gemma2 = parse_config(&QWEN2.replace("qwen2", "gemma2")).unwrap();
        assert_eq!(gemma2.hidden_act, Activation::GeluPytorchTanh);
        assert_eq!(
            (
                gemma2.attn_logit_softcapping,
                gemma2.final_logit_softcapping
            ),
            (Some(50.0), Some(30.0))
        );
        assert_eq!((gemma2.attn_scale(), gemma2.head_dim()), (1.0 / 16.0, 256));
        assert_eq!(
            (0..4).map(|l| gemma2.layer_window(l)).collect::<Vec<_>>(),
            [Some(4095), None, Some(4095), None]
        );
        // The text_config of a multimodal Gemma 3 lists a few keys; the rest are defaults.
        let gemma3 = parse_config(
            r#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text",
            "hidden_size":2560,"num_hidden_layers":34,"intermediate_size":10240,
            "sliding_window":1024,"rope_scaling":{"rope_type":"linear","factor":8.0}}}"#,
        )
        .unwrap();
        assert_eq!(gemma3.model_type, "gemma3_text");
        assert!(gemma3.tie_word_embeddings && gemma3.variant().qk_norm);
        assert_eq!((gemma3.head_dim(), gemma3.vocab_size), (256, 262208));
        assert_eq!(gemma3.rope_scaling, Some(RopeScaling::Linear(8.0)));
        assert_eq!(gemma3.rope_local_base_freq, Some(10000.0));
        let global: Vec<usize> = (0..12).filter(|&l| !gemma3.is_sliding(l)).collect();
        assert_eq!(global, [5, 11]);
        assert!(gemma3.local_rope(0) && !gemma3.local_rope(5));
    }

    #[test]
    fn v5_rope_parameters_and_nested_mistral() {
        let v5 = parse_config(
            r#"{"model_type":"gemma3_text","rope_parameters":{
            "full_attention":{"rope_type":"linear","factor":4.0,"rope_theta":500000.0},
            "sliding_attention":{"rope_type":"default","rope_theta":20000.0}}}"#,
        )
        .unwrap();
        assert_eq!(v5.rope_theta, 500000.0);
        assert_eq!(v5.rope_local_base_freq, Some(20000.0));
        assert_eq!(v5.rope_scaling, Some(RopeScaling::Linear(4.0)));
        let ministral = parse_config(
            r#"{"model_type":"mistral3","tie_word_embeddings":false,"text_config":{
            "model_type":"ministral3","rope_parameters":{"rope_type":"yarn","factor":16.0,
            "original_max_position_embeddings":16384,"llama_4_scaling_beta":0.1,
            "rope_theta":1000000.0}}}"#,
        )
        .unwrap();
        assert_eq!(ministral.model_type, "ministral3");
        assert_eq!(ministral.llama4_attn_scale, Some((0.1, 16384)));
        assert!(matches!(ministral.rope_scaling, Some(RopeScaling::Yarn(_))));
        let pixtral_text =
            parse_config(r#"{"model_type":"mistral3","text_config":{"model_type":"pixtral"}}"#)
                .unwrap_err();
        assert!(
            matches!(&pixtral_text, ExtractError::UnsupportedArchitecture { model_type } if model_type == "mistral3/pixtral")
        );
    }

    #[test]
    fn moe_configs() {
        let moe = parse_config(&QWEN2.replace("qwen2", "qwen3_moe").replace(
            r#""hidden_act""#,
            r#""num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,
                   "decoder_sparse_step":2,"mlp_only_layers":[3],"hidden_act""#,
        ))
        .unwrap();
        assert_eq!(
            (0..4).map(|l| moe.ffn(l)).collect::<Vec<_>>(),
            [Ffn::Dense, Ffn::Qwen3Moe, Ffn::Dense, Ffn::Dense]
        );
        assert_eq!(
            moe.layer_window(0),
            None,
            "use_sliding_window defaults to false"
        );
        let oss = parse_config(&QWEN2.replace("qwen2", "gpt_oss")).unwrap();
        assert_eq!((oss.num_experts(), oss.ffn(0)), (128, Ffn::GptOss));
        assert!(oss.variant().sinks && oss.variant().o_bias);
        assert!(matches!(oss.rope_scaling, Some(RopeScaling::Yarn(y)) if !y.truncate));
        let too_many = QWEN2
            .replace("qwen2", "gpt_oss")
            .replace(r#""hidden_act""#, r#""num_local_experts":2,"hidden_act""#);
        assert!(parse_config(&too_many)
            .unwrap_err()
            .to_string()
            .contains("MoE"));
    }

    #[test]
    fn other_architectures_and_broken_configs_are_refused() {
        let phi = parse_config(&QWEN2.replace("qwen2", "phi3")).unwrap_err();
        assert!(
            matches!(&phi, ExtractError::UnsupportedArchitecture { model_type } if model_type == "phi3")
        );
        assert!(phi.to_string().contains("phi3") && phi.to_string().contains("Qwen2"));
        let moe = parse_config(&QWEN2.replace("qwen2", "qwen2_moe")).unwrap_err();
        assert!(matches!(moe, ExtractError::UnsupportedArchitecture { .. }));
        let missing = parse_config(&QWEN2.replace(r#""hidden_size":16,"#, "")).unwrap_err();
        assert!(missing.to_string().contains("hidden_size"), "{missing}");
        assert!(matches!(
            parse_config(r#"{"vocab_size":1}"#),
            Err(ExtractError::Config(_))
        ));
        assert!(parse_config(
            &QWEN2.replace(r#""num_key_value_heads":2"#, r#""num_key_value_heads":3"#)
        )
        .is_err());
        let chunked = QWEN2.replace("qwen2", "gemma2").replace(
            r#""hidden_act""#,
            r#""layer_types":["chunked_attention"],"hidden_act""#,
        );
        assert!(parse_config(&chunked)
            .unwrap_err()
            .to_string()
            .contains("layer_types"));
        assert!(parse_config("{oops").is_err());
    }
}
