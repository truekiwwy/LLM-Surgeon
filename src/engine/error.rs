use std::path::PathBuf;

/// Errors of the engine module. Sources are kept as strings so the type stays `Clone`.
#[derive(Debug, Clone, thiserror::Error)]
pub enum EngineError {
    #[error("{}", tr!("I/O error on {}: {message}", "erreur d'E/S sur {} : {message}", .path.display()))]
    Io { path: PathBuf, message: String },

    #[error("{}", tr!("file too small ({len} bytes, minimum 8): {}", "fichier trop petit ({len} octets, minimum 8) : {}", .path.display()))]
    FileTooSmall { path: PathBuf, len: u64 },

    #[error("{}", tr!("implausible header length (beyond the file or 100 MB): {}", "longueur de header aberrante (dépasse le fichier ou 100 Mo) : {}", .path.display()))]
    InvalidHeaderLength { path: PathBuf },

    #[error("{}", tr!("invalid JSON header in {}: {message}", "header JSON invalide dans {} : {message}", .path.display()))]
    InvalidHeaderJson { path: PathBuf, message: String },

    #[error("{}", tr!("invalid offsets (overlap, gap or inversion) for {tensor} in {}", "offsets invalides (chevauchement, trou ou inversion) pour {tensor} dans {}", .path.display()))]
    InvalidOffsets { path: PathBuf, tensor: String },

    #[error("{}", tr!("a tensor size differs from product(shape) x dtype size in {}", "taille d'un tenseur différente de produit(shape) x taille du dtype dans {}", .path.display()))]
    TensorSizeMismatch { path: PathBuf },

    #[error("{}", tr!("data area inconsistent with the file size (truncated or out-of-bounds offsets): {}", "zone de données incohérente avec la taille du fichier (tronqué ou offsets hors bornes) : {}", .path.display()))]
    DataSizeMismatch { path: PathBuf },

    #[error("{}", tr!("tensor not found: {0}", "tenseur introuvable : {0}", .0))]
    TensorNotFound(String),

    #[error("{}", tr!("unsupported dtype: {0} (expected BF16, F16 or F32)", "dtype non supporté : {0} (attendu BF16, F16 ou F32)", .0))]
    UnsupportedDtype(String),

    #[error("{}", tr!("invalid shape {shape:?}: {reason}", "shape invalide {shape:?} : {reason}"))]
    InvalidShape { shape: Vec<usize>, reason: String },

    #[error("{}", tr!("inconsistent byte size: expected {expected}, got {got}", "taille des octets incohérente : attendu {expected}, reçu {got}"))]
    ByteLengthMismatch { expected: usize, got: usize },

    #[error("{}", tr!("inconsistent direction vector length: expected {expected}, got {got}", "longueur du vecteur direction incohérente : attendu {expected}, reçu {got}"))]
    DirectionLengthMismatch { expected: usize, got: usize },

    #[error("{}", tr!("alpha must be finite, got {0}", "alpha doit être fini, reçu {0}", .0))]
    InvalidAlpha(f32),

    #[error("{}", tr!("the direction vector holds a non-finite value at index {index}", "le vecteur direction contient une valeur non finie à l'index {index}"))]
    NonFiniteDirection { index: usize },

    #[error("{}", tr!("unreadable direction vector from {}: {message}", "vecteur direction illisible depuis {} : {message}", .path.display()))]
    InvalidDirectionSource { path: PathBuf, message: String },
}

pub type Result<T> = std::result::Result<T, EngineError>;

impl EngineError {
    pub(crate) fn io(path: impl Into<PathBuf>, err: &std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            message: err.to_string(),
        }
    }
}
