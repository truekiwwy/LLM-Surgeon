use std::path::PathBuf;

#[derive(Debug, Clone, thiserror::Error)]
pub enum EvalError {
    #[error("{}", tr!("binary \"{name}\" not found: {hint}", "binaire « {name} » introuvable : {hint}"))]
    BinaryNotFound { name: String, hint: String },

    #[error("{}", tr!("cannot start {}: {message}", "impossible de lancer {} : {message}", .program.display()))]
    Spawn { program: PathBuf, message: String },

    #[error("{}", tr!("I/O error on {}: {message}", "erreur d'E/S sur {} : {message}", .path.display()))]
    Io { path: PathBuf, message: String },

    /// The child was killed and reaped before this error was returned.
    #[error("{}", tr!("timed out after {after_ms} ms, process stopped", "délai dépassé après {after_ms} ms, processus arrêté"))]
    Timeout { after_ms: u128 },

    #[error("{}", tr!("step \"{step}\" failed (code {code}):\n{stderr_tail}", "l'étape « {step} » a échoué (code {code}) :\n{stderr_tail}"))]
    CommandFailed {
        step: String,
        code: i32,
        stderr_tail: String,
    },

    #[error("{}", tr!("quantization \"{0}\" refused (expected: {list})", "quantification « {0} » refusée (attendu : {list})", .0, list = super::gguf::ALLOWED_QUANTS.join(", ")))]
    InvalidQuant(String),

    #[error("{}", tr!("invalid configuration: {0}", "configuration invalide : {0}", .0))]
    InvalidConfig(String),

    #[error("{}", tr!("invalid final GGUF {}: {reason}", "GGUF final invalide {} : {reason}", .path.display()))]
    InvalidGguf { path: PathBuf, reason: String },

    #[error("{}", tr!("prompt file {}: {message}", "fichier de prompts {} : {message}", .path.display()))]
    Prompts { path: PathBuf, message: String },

    /// Generic failure reported by a `TextGenerator` implementation.
    #[error("{}", tr!("generation: {0}", "génération : {0}", .0))]
    Generator(String),
}

pub type Result<T> = std::result::Result<T, EvalError>;
