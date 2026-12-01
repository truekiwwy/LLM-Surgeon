use std::path::PathBuf;

#[derive(Debug, Clone, thiserror::Error)]
pub enum ExtractError {
    #[error("{}", tr!("invalid argument: {0}", "argument invalide : {0}", .0))]
    InvalidArgument(String),

    #[error("{}", tr!("prompts {set}: {message}", "prompts {set} : {message}"))]
    Prompts { set: String, message: String },

    #[error("{}", tr!("{} already exists (--overwrite to replace it)", "{} existe déjà (--overwrite pour le remplacer)", .0.display()))]
    OutputExists(PathBuf),

    #[error("{}", tr!("insufficient resources: {0}", "ressources insuffisantes : {0}", .0))]
    InsufficientResources(String),

    #[error("{}", tr!("invalid config.json: {0}", "config.json invalide : {0}", .0))]
    Config(String),

    #[error("{}", tr!("architecture \"{model_type}\" is not supported by the native forward (extraction, \
         generation, bench dump): Qwen2/Qwen2.5, Llama 2/3, Mistral, Mistral 3, Qwen3, Qwen3-MoE, \
         Gemma 2/3 and gpt-oss only; its \
         weights can still be patched (surgeon arch list)", "architecture « {model_type} » non supportée par le forward natif (extraction, \
         génération, bench dump) : Qwen2/Qwen2.5, Llama 2/3, Mistral, Mistral 3, Qwen3, Qwen3-MoE, \
         Gemma 2/3 et gpt-oss seulement ; ses \
         poids restent patchables (surgeon arch list)"))]
    UnsupportedArchitecture { model_type: String },

    #[error("{}", tr!("tokenizer: {0}", "tokenizer : {0}", .0))]
    Tokenizer(String),

    #[error("{}", tr!("missing tensor: {0}", "tenseur manquant : {0}", .0))]
    MissingTensor(String),

    #[error("{}", tr!("tensor {name}: shape {found:?}, expected {expected:?}", "tenseur {name} : forme {found:?}, attendu {expected:?}"))]
    TensorShape {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },

    #[error("{}", tr!("tensor {name}: unsupported dtype {dtype} (bf16, f16 or f32)", "tenseur {name} : dtype {dtype} non supporté (bf16, f16 ou f32)"))]
    UnsupportedDtype { name: String, dtype: String },

    #[error("{}", tr!("weights: {0}", "poids : {0}", .0))]
    Weights(String),

    #[error("{}", tr!("computation: {0}", "calcul : {0}", .0))]
    Compute(String),

    #[error("{}", tr!("non-finite activation (NaN/Inf) for prompt {prompt}", "activation non finie (NaN/Inf) pour le prompt {prompt}"))]
    NonFiniteActivation { prompt: String },

    #[error("{}", tr!("degenerate direction: ‖Δ‖ = {norm:e} (positive and negative prompts are \
     indistinguishable)", "direction dégénérée : ‖Δ‖ = {norm:e} (prompts positifs et négatifs indiscernables)"))]
    DegenerateDirection { norm: f64 },

    #[error("{}", tr!("writing {}: {message}", "écriture de {} : {message}", .path.display()))]
    Io { path: PathBuf, message: String },

    #[error("{}", tr!("extraction cancelled, no file written", "extraction annulée, aucun fichier écrit"))]
    Cancelled,

    #[error("{}", tr!("svd method: unpaired prompts ({pos} positive, {neg} negative); it needs as many of \
         each, paired by index", "méthode svd : prompts non appariés ({pos} positifs, {neg} négatifs) ; il en faut autant, appariés par index"))]
    UnpairedPrompts { pos: usize, neg: usize },
}

impl ExtractError {
    /// Stable `error.kind` of the JSON envelope.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) | Self::Prompts { .. } => "invalid_input",
            Self::UnpairedPrompts { .. } => "unpaired_prompts",
            Self::OutputExists(_) => "output_exists",
            Self::InsufficientResources(_) => "insufficient_resources",
            Self::UnsupportedArchitecture { .. } => "unsupported_architecture",
            Self::Config(_)
            | Self::Tokenizer(_)
            | Self::MissingTensor(_)
            | Self::TensorShape { .. }
            | Self::UnsupportedDtype { .. }
            | Self::Weights(_) => "model_error",
            Self::NonFiniteActivation { .. } => "non_finite_activation",
            Self::DegenerateDirection { .. } => "degenerate_direction",
            Self::Compute(_) | Self::Io { .. } => "extract_failed",
            Self::Cancelled => "cancelled",
        }
    }
}

impl From<candle_core::Error> for ExtractError {
    fn from(e: candle_core::Error) -> Self {
        Self::Compute(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, ExtractError>;
