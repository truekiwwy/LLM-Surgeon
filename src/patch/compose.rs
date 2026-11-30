//! `surgeon compose`: one direction made of several extracted vectors, ready for a patch.
//!
//! ```text
//! inputs   ablate v_1..v_n (weights α_i), keep k_1..k_m (protected directions)
//! checks   same hidden size, finite values, ‖v‖ > 1e-12, for every vector
//! standard d = Σ α_i v_i
//! orthogonal_preserve
//!          Q = modified Gram-Schmidt of k_1..k_m (twice, f64): an orthonormal basis
//!          v_i⊥ = v_i − Σ_j ⟨v_i, u_j⟩ u_j (twice), refused when ‖v_i⊥‖ / ‖v_i‖ < 1e-6
//!          d = Σ α_i v_i⊥, so ⟨d, k_j⟩ = 0: removing d leaves the kept directions alone
//! ties     TIES-Merging (Yadav et al., 2023) of the task vectors τ_i = v_i:
//!          trim   τ̂_i = the ⌈density·n⌉ coordinates of τ_i largest in magnitude, others 0
//!          elect  γ_e = sgn(Σ_i α_i τ̂_i,e) per coordinate
//!          merge  d_e = mean of the α_i τ̂_i,e whose sign is γ_e (0 when none is)
//!          then d is projected out of the kept subspace, as above, when keep is given
//! dare     DARE (Yu et al., 2024): each coordinate of τ_i dropped with probability p
//!          (xoshiro256++, stream i of the seed), the others scaled by 1 / (1 − p), then
//!          d = Σ α_i τ̃_i, projected out of the kept subspace when keep is given
//! output   direction = d, a = b = d / ‖d‖ (f32, for subtract or project_out), and the
//!          recipe: sources with their SHA-256 and α, mode, cosines before and after
//! ```
//!
//! Everything is computed in f64 and converted to f32 only when written. A kept direction
//! (nearly) collinear with the previous ones, or a vector to ablate (nearly) inside the kept
//! subspace, is an error that names it: normalizing what is left would turn rounding noise
//! into a direction. Orthogonality in the residual stream is linear: it does not rule out
//! a nonlinear interference, which only a bench of both abilities measures.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Below this L2 norm a vector is zero.
pub const ZERO_NORM: f64 = 1e-12;
/// Below this ratio of its norm, what is left of a vector after projection is noise.
pub const COLLINEAR_RATIO: f64 = 1e-6;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ComposeError {
    #[error("{}", tr!("invalid argument: {0}", "argument invalide : {0}", .0))]
    InvalidArgument(String),
    #[error("{}", tr!("{}: {message}", "{} : {message}", .path.display()))]
    Input { path: PathBuf, message: String },
    #[error("{}", tr!("{} (layer {}): nearly collinear {what} (‖v⊥‖/‖v‖ = {ratio:.3e} < {COLLINEAR_RATIO:e}): what is left after the projection is only numerical noise", "{} (couche {}) : quasi colinéaire {what} (‖v⊥‖/‖v‖ = {ratio:.3e} < {COLLINEAR_RATIO:e}) : \
         ce qui reste après projection n'est que du bruit numérique",
        .path.display(),
        .layer.map_or(crate::i18n::pick("unknown", "inconnue").to_owned(), |l| l.to_string())))]
    Collinear {
        path: PathBuf,
        layer: Option<usize>,
        what: &'static str,
        ratio: f64,
    },
    #[error("{}", tr!("writing {}: {message}", "écriture de {} : {message}", .path.display()))]
    Io { path: PathBuf, message: String },
}

impl ComposeError {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) | Self::Input { .. } => "invalid_input",
            Self::Collinear { .. } => "collinear_vectors",
            Self::Io { .. } => "compose_failed",
        }
    }
}

pub type Result<T> = std::result::Result<T, ComposeError>;

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema, clap::ValueEnum,
)]
#[serde(rename_all = "snake_case")]
pub enum ComposeMode {
    /// Direct weighted sum of the vectors, without orthogonalization.
    Standard,
    /// Vectors to remove, projected out of the subspace of the preserved directions.
    #[default]
    #[value(name = "orthogonal-preserve", alias = "orthogonal_preserve")]
    OrthogonalPreserve,
    /// TIES-Merging: top density of the magnitudes, elected sign, mean of the aligned
    /// contributions.
    Ties,
    /// DARE: coordinates dropped with probability drop_rate (seeded), the others rescaled by 1 /
    /// (1 − drop_rate), then weighted sum.
    Dare,
}

/// TIES keeps 20 % of each vector by default (the paper's k).
pub const DEFAULT_DENSITY: f64 = 0.2;
pub const DEFAULT_DROP_RATE: f64 = 0.5;
/// Past this, the 1 / (1 − p) rescale turns the few survivors into noise.
pub const MAX_DROP_RATE: f64 = 0.95;

/// The settings of the TIES and DARE modes (the other modes ignore them).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeParams {
    /// TIES: share of each vector's coordinates kept, the largest in magnitude, in (0, 1].
    pub density: f64,
    /// DARE: probability of dropping a coordinate, in [0, MAX_DROP_RATE].
    pub drop_rate: f64,
    /// DARE: seed of the masks; vector i draws from its own stream.
    pub seed: u64,
}

impl Default for MergeParams {
    fn default() -> Self {
        Self {
            density: DEFAULT_DENSITY,
            drop_rate: DEFAULT_DROP_RATE,
            seed: 0,
        }
    }
}

impl MergeParams {
    pub fn check(&self) -> Result<()> {
        if !(self.density > 0.0 && self.density <= 1.0) {
            return Err(ComposeError::InvalidArgument(tr!(
                "--density {}: in ]0, 1]",
                "--density {} : dans ]0, 1]",
                self.density
            )));
        }
        if !(0.0..=MAX_DROP_RATE).contains(&self.drop_rate) {
            return Err(ComposeError::InvalidArgument(tr!(
                "--drop-rate {}: in [0, {MAX_DROP_RATE}]",
                "--drop-rate {} : dans [0, {MAX_DROP_RATE}]",
                self.drop_rate
            )));
        }
        Ok(())
    }
}

/// TIES trim: the `⌈density · n⌉` coordinates of `v` largest in magnitude (ties broken by
/// index, so the result never depends on the sort), the others zero.
pub fn trim(v: &[f64], density: f64) -> Vec<f64> {
    let keep = ((density * v.len() as f64).ceil() as usize).clamp(1, v.len().max(1));
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()).then(a.cmp(&b)));
    let mut out = vec![0.0; v.len()];
    for &i in order.iter().take(keep) {
        out[i] = v[i];
    }
    out
}

/// TIES elect and disjoint merge of the weighted, trimmed vectors `c_i = α_i τ̂_i`: per
/// coordinate, the sign of `Σ c_i`, then the mean of the `c_i` that carry it. Every non-zero
/// coordinate of the result has the elected sign.
pub fn ties_merge(contributions: &[Vec<f64>]) -> Vec<f64> {
    let width = contributions.first().map_or(0, Vec::len);
    (0..width)
        .map(|e| {
            let total: f64 = contributions.iter().map(|c| c[e]).sum();
            if total == 0.0 {
                return 0.0;
            }
            let agreeing = contributions
                .iter()
                .map(|c| c[e])
                .filter(|x| *x != 0.0 && x.signum() == total.signum());
            let (sum, count) = agreeing.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
            match count {
                0 => 0.0,
                n => sum / n as f64,
            }
        })
        .collect()
}

/// DARE: each coordinate of `v` dropped with probability `p`, the others scaled by
/// `1 / (1 − p)`, so that the expectation is `v`. The mask is stream `index` of `seed`:
/// one draw per coordinate, the same seed always gives the same mask.
pub fn dare(v: &[f64], p: f64, seed: u64, index: u64) -> Vec<f64> {
    let mut rng = crate::eval::sampling::Xoshiro256pp::for_sequence(seed, index);
    let scale = 1.0 / (1.0 - p);
    v.iter()
        .map(|x| match rng.next_f64() < p {
            true => 0.0,
            false => x * scale,
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceRole {
    /// Composed direction, then removed.
    Ablate,
    /// Preserved direction.
    Keep,
}

/// A vector read for composition.
#[derive(Debug, Clone, PartialEq)]
pub struct ComposeVector {
    pub path: PathBuf,
    pub layer: Option<usize>,
    pub sha256: String,
    /// Weight in the sum (vectors to ablate); unused for a kept direction.
    pub alpha: f64,
    pub values: Vec<f64>,
    /// The header of a `surgeon extract` file (empty for a JSON array).
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SourceVector {
    pub role: SourceRole,
    pub path: PathBuf,
    /// sha256 of the file.
    pub sha256: String,
    /// Weight in the sum (removed vectors); 0 for a preserved direction.
    pub alpha: f64,
    /// Extraction layer (layer metadata), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<usize>,
    /// ‖v‖₂.
    pub norm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AblateDiagnostics {
    pub path: PathBuf,
    /// cos(v, k_j) before projection, in the order of the preserved directions.
    pub cos_before: Vec<f64>,
    /// cos(v', k_j), v' the vector as it enters the sum: projected (orthogonal_preserve, ≈ 0),
    /// trimmed (ties), masked (dare), as is (standard).
    pub cos_after: Vec<f64>,
    /// ‖v'‖ / ‖v‖: share of the norm kept (1 in standard mode).
    pub norm_ratio: f64,
}

/// What a composed patch was made of: written into the recipe (`composition` of the
/// patch file).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Composition {
    pub mode: ComposeMode,
    /// ties mode: share of the coordinates kept per vector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density: Option<f64>,
    /// dare mode: drop probability of a coordinate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_rate: Option<f64>,
    /// dare mode: seed of the masks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub sources: Vec<SourceVector>,
    /// One block per removed vector.
    pub diagnostics: Vec<AblateDiagnostics>,
    /// cos(composed direction, k_j).
    pub result_cos_keep: Vec<f64>,
    /// ‖composed direction‖₂, before normalization.
    pub result_norm: f64,
    /// File of the composed direction and its sha256.
    pub output: PathBuf,
    pub output_sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Composed {
    /// d / ‖d‖₂ in f64: unit within 1e-12, so `I − α·d·dᵀ` is a projector at α = 1
    /// (‖d‖₂ is `composition.result_norm`).
    pub direction: Vec<f64>,
    pub composition: Composition,
    pub warnings: Vec<String>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let n = norm(a) * norm(b);
    match n > 0.0 {
        true => (dot(a, b) / n).clamp(-1.0, 1.0),
        false => 0.0,
    }
}

/// `v` minus its components on the orthonormal `basis`, done twice ("twice is enough",
/// Giraud et al.): one pass leaves rounding errors of order ε·κ along the basis.
fn project_out(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for _ in 0..2 {
        for u in basis {
            let c = dot(&out, u);
            out.iter_mut().zip(u).for_each(|(x, ui)| *x -= c * ui);
        }
    }
    out
}

/// Same size as the first vector, finite, not zero.
fn check(v: &ComposeVector, width: usize) -> Result<()> {
    let bad = |message: String| {
        Err(ComposeError::Input {
            path: v.path.clone(),
            message,
        })
    };
    if v.values.len() != width {
        return bad(tr!(
            "dimension {} instead of {width} (hidden_size of the other vectors)",
            "dimension {} au lieu de {width} (hidden_size des autres vecteurs)",
            v.values.len()
        ));
    }
    if let Some(i) = v.values.iter().position(|x| !x.is_finite()) {
        return bad(tr!(
            "non-finite value at index {i} ({})",
            "valeur non finie à l'indice {i} ({})",
            v.values[i]
        ));
    }
    if norm(&v.values) <= ZERO_NORM {
        return bad(tr!(
            "zero vector (‖v‖ ≤ {ZERO_NORM:e})",
            "vecteur nul (‖v‖ ≤ {ZERO_NORM:e})"
        ));
    }
    if !v.alpha.is_finite() {
        return bad(tr!("non-finite weight {}", "poids {} non fini", v.alpha));
    }
    Ok(())
}

/// The orthonormal basis of the kept directions, in their order.
pub fn orthonormal_basis(keep: &[ComposeVector]) -> Result<Vec<Vec<f64>>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(keep.len());
    for k in keep {
        let before = norm(&k.values);
        let rest = project_out(&k.values, &basis);
        let ratio = norm(&rest) / before;
        if ratio < COLLINEAR_RATIO {
            return Err(ComposeError::Collinear {
                path: k.path.clone(),
                layer: k.layer,
                what: crate::i18n::pick(
                    "to the previous preserved directions",
                    "aux directions préservées précédentes",
                ),
                ratio,
            });
        }
        let n = norm(&rest);
        basis.push(rest.iter().map(|x| x / n).collect());
    }
    Ok(basis)
}

/// [`compose_with`] with the default TIES and DARE settings.
pub fn compose(
    ablate: &[ComposeVector],
    keep: &[ComposeVector],
    mode: ComposeMode,
) -> Result<Composed> {
    compose_with(ablate, keep, mode, &MergeParams::default())
}

/// The composed direction of `ablate` (weighted by their α): their sum, projected out of
/// `keep` vector by vector (`OrthogonalPreserve`), or merged by TIES or DARE and then
/// projected out of `keep` (when given), with the diagnostics of the recipe (`output` and
/// its sha256 are the caller's to fill once written).
pub fn compose_with(
    ablate: &[ComposeVector],
    keep: &[ComposeVector],
    mode: ComposeMode,
    merge: &MergeParams,
) -> Result<Composed> {
    let first = ablate.first().ok_or_else(|| {
        ComposeError::InvalidArgument(
            crate::i18n::pick(
                "at least one vector to remove (--ablate)",
                "au moins un vecteur à retirer (--ablate)",
            )
            .into(),
        )
    })?;
    let width = first.values.len();
    for v in ablate.iter().chain(keep) {
        check(v, width)?;
    }
    merge.check()?;
    let basis = match mode {
        ComposeMode::Standard => Vec::new(),
        _ => orthonormal_basis(keep)?,
    };
    // Each vector as it enters the sum.
    let entering: Vec<Vec<f64>> = ablate
        .iter()
        .enumerate()
        .map(|(i, v)| match mode {
            ComposeMode::Standard => v.values.clone(),
            ComposeMode::OrthogonalPreserve => project_out(&v.values, &basis),
            ComposeMode::Ties => trim(&v.values, merge.density),
            ComposeMode::Dare => dare(&v.values, merge.drop_rate, merge.seed, i as u64),
        })
        .collect();
    let mut diagnostics = Vec::with_capacity(ablate.len());
    for (v, e) in ablate.iter().zip(&entering) {
        let ratio = norm(e) / norm(&v.values);
        if mode == ComposeMode::OrthogonalPreserve && ratio < COLLINEAR_RATIO {
            return Err(ComposeError::Collinear {
                path: v.path.clone(),
                layer: v.layer,
                what: crate::i18n::pick(
                    "to the subspace of the preserved directions",
                    "au sous-espace des directions préservées",
                ),
                ratio,
            });
        }
        diagnostics.push(AblateDiagnostics {
            path: v.path.clone(),
            cos_before: keep.iter().map(|k| cosine(&v.values, &k.values)).collect(),
            cos_after: keep.iter().map(|k| cosine(e, &k.values)).collect(),
            norm_ratio: ratio,
        });
    }
    let weighted = ablate
        .iter()
        .zip(&entering)
        .map(|(v, e)| e.iter().map(|x| v.alpha * x).collect::<Vec<f64>>());
    let mut direction = match mode {
        ComposeMode::Ties => ties_merge(&weighted.collect::<Vec<_>>()),
        _ => weighted.fold(vec![0.0; width], |mut d, c| {
            d.iter_mut().zip(&c).for_each(|(d, c)| *d += c);
            d
        }),
    };
    // A merge is projected once, after it: trimming or masking a projected vector would
    // undo its orthogonality.
    if matches!(mode, ComposeMode::Ties | ComposeMode::Dare) && !basis.is_empty() {
        let before = norm(&direction);
        let projected = project_out(&direction, &basis);
        let ratio = norm(&projected) / before;
        if before > ZERO_NORM && ratio < COLLINEAR_RATIO {
            return Err(ComposeError::Collinear {
                path: first.path.clone(),
                layer: first.layer,
                what: crate::i18n::pick(
                    "(merged direction) to the subspace of the preserved directions",
                    "(direction fusionnée) au sous-espace des directions préservées",
                ),
                ratio,
            });
        }
        direction = projected;
    }
    let result_norm = norm(&direction);
    if result_norm <= ZERO_NORM {
        return Err(ComposeError::InvalidArgument(tr!(
            "zero composed direction (‖d‖ ≤ {ZERO_NORM:e}): the weights cancel out",
            "direction composée nulle (‖d‖ ≤ {ZERO_NORM:e}) : les poids s'annulent"
        )));
    }
    direction.iter_mut().for_each(|x| *x /= result_norm);
    let mut warnings = Vec::new();
    let layers: std::collections::BTreeSet<usize> =
        ablate.iter().chain(keep).filter_map(|v| v.layer).collect();
    if layers.len() > 1 {
        warnings.push(tr!(
            "vectors extracted at different layers {layers:?}: their residual bases do not match \
             exactly",
            "vecteurs extraits à des couches différentes {layers:?} : leurs bases résiduelles \
             ne coïncident pas exactement"
        ));
    }
    if mode == ComposeMode::Standard && !keep.is_empty() {
        warnings.push(
            crate::i18n::pick("standard mode: the preserved directions only serve the diagnostics (cos_before)", "mode standard : les directions préservées ne servent qu'aux diagnostics (cos_before)")
                .into(),
        );
    }
    // A trim or a mask drops most of a vector by design: only a projection's loss warns.
    let projected = mode == ComposeMode::OrthogonalPreserve;
    for d in diagnostics.iter().filter(|_| projected) {
        if d.norm_ratio < 0.5 {
            warnings.push(tr!(
                "{}: the projection keeps only {:.0} % of it (‖v⊥‖/‖v‖ = {:.3})",
                "{} : la projection n'en garde que {:.0} % (‖v⊥‖/‖v‖ = {:.3})",
                d.path.display(),
                d.norm_ratio * 100.0,
                d.norm_ratio
            ));
        }
    }
    warnings.push(
        crate::i18n::pick(
            "linear orthogonality only: measure the preserved capabilities (bench eval) and the \
         refusal (bench refusal) after applying",
            "orthogonalité linéaire seulement : mesurer les capacités préservées (bench eval) et \
         le refus (bench refusal) après application",
        )
        .into(),
    );
    let source = |v: &ComposeVector, role: SourceRole| SourceVector {
        role,
        path: v.path.clone(),
        sha256: v.sha256.clone(),
        alpha: match role {
            SourceRole::Ablate => v.alpha,
            SourceRole::Keep => 0.0,
        },
        layer: v.layer,
        norm: norm(&v.values),
    };
    let sources = ablate
        .iter()
        .map(|v| source(v, SourceRole::Ablate))
        .chain(keep.iter().map(|v| source(v, SourceRole::Keep)))
        .collect();
    let (ties, dare) = (mode == ComposeMode::Ties, mode == ComposeMode::Dare);
    Ok(Composed {
        composition: Composition {
            mode,
            density: ties.then_some(merge.density),
            drop_rate: dare.then_some(merge.drop_rate),
            seed: dare.then_some(merge.seed),
            sources,
            diagnostics,
            result_cos_keep: keep.iter().map(|k| cosine(&direction, &k.values)).collect(),
            result_norm,
            output: PathBuf::new(),
            output_sha256: String::new(),
        },
        direction,
        warnings,
    })
}

/// A vector file: the `direction` tensor of a `.safetensors` (with its `layer` metadata) or
/// a `.json` array, and the file's sha256.
pub fn read_vector(path: &Path, alpha: f64) -> Result<ComposeVector> {
    let bad = |message: String| ComposeError::Input {
        path: path.to_path_buf(),
        message,
    };
    let safetensors = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    let tensor = safetensors.then_some(crate::extract::TENSOR_NAME);
    let values =
        crate::engine::load_direction_vector(path, tensor).map_err(|e| bad(e.to_string()))?;
    let metadata = match safetensors {
        true => crate::engine::ReadOnlyModel::open(path)
            .map_err(|e| bad(e.to_string()))?
            .metadata(),
        false => BTreeMap::new(),
    };
    Ok(ComposeVector {
        path: path.to_path_buf(),
        layer: metadata.get("layer").and_then(|l| l.parse().ok()),
        sha256: crate::bench::sha256_file(path).map_err(|e| bad(e.to_string()))?,
        alpha,
        values: values.iter().map(|&x| f64::from(x)).collect(),
        metadata,
    })
}

/// `path` or `path:alpha` (the last `:` followed by a number; a Windows drive letter is
/// not one).
pub fn parse_weighted(spec: &str) -> std::result::Result<(PathBuf, f64), String> {
    match spec.rsplit_once(':') {
        Some((path, alpha)) if !path.is_empty() && alpha.parse::<f64>().is_ok() => {
            let alpha: f64 = alpha.parse().map_err(|_| tr!("\"{spec}\"", "« {spec} »"))?;
            match alpha.is_finite() {
                true => Ok((PathBuf::from(path), alpha)),
                false => Err(tr!(
                    "\"{spec}\": non-finite weight",
                    "« {spec} » : poids non fini"
                )),
            }
        }
        _ => Ok((PathBuf::from(spec), 1.0)),
    }
}

/// The bytes of the composed file: `direction`, `a` and `b` all d / ‖d‖ (a projector for
/// `project_out`, so that `alpha` means the same whichever tensor a patch names), ‖d‖ as
/// `raw_norm`, and the extraction metadata of the first vector to ablate, so that a probe
/// or autotune reads the same layer, site, pooling and wrapping.
pub fn encode_composed(composed: &Composed, first: &ComposeVector) -> Result<Vec<u8>> {
    let unit: Vec<f32> = composed.direction.iter().map(|&x| x as f32).collect();
    let mut metadata: BTreeMap<String, String> = first
        .metadata
        .iter()
        .filter(|(k, _)| {
            matches!(
                k.as_str(),
                "layer"
                    | "site"
                    | "pooling"
                    | "chat_template"
                    | "chat_system"
                    | "model"
                    | "model_type"
            )
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    metadata.insert(
        "compose_mode".into(),
        serde_json::to_value(composed.composition.mode)
            .ok()
            .and_then(|v| v.as_str().map(str::to_owned))
            .unwrap_or_default(),
    );
    metadata.insert(
        "compose_sources".into(),
        composed.composition.sources.len().to_string(),
    );
    let c = &composed.composition;
    let settings = [
        ("compose_density", c.density.map(|x| x.to_string())),
        ("compose_drop_rate", c.drop_rate.map(|x| x.to_string())),
        ("compose_seed", c.seed.map(|x| x.to_string())),
    ];
    for (key, value) in settings {
        if let Some(value) = value {
            metadata.insert(key.into(), value);
        }
    }
    metadata.insert(
        "raw_norm".into(),
        composed.composition.result_norm.to_string(),
    );
    metadata.insert("surgeon_version".into(), env!("CARGO_PKG_VERSION").into());
    crate::extract::encode_tensors(
        &[("direction", &unit), ("a", &unit), ("b", &unit)],
        &metadata,
    )
    .map_err(|e| ComposeError::InvalidArgument(e.to_string()))
}

fn outcome_error(e: ComposeError) -> crate::app::Outcome {
    let code = match e {
        ComposeError::Io { .. } => crate::app::exit::GENERAL,
        _ => crate::app::exit::INVALID_INPUT,
    };
    crate::app::Outcome::fail(code, e.to_string()).with_kind(e.kind())
}

/// `surgeon compose` and the MCP tool `surgeon_compose`: read, compose, write the composed
/// direction (and, with `patch_out`, a `project_out` patch carrying the recipe), each file
/// atomically; nothing is written when a check fails.
pub fn core_compose(args: &crate::cli::ComposeArgs) -> crate::app::CoreResult {
    let file = |path: &Path, ext: &str| -> Result<()> {
        let bad = |message: String| ComposeError::Input {
            path: path.to_path_buf(),
            message,
        };
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        {
            return Err(bad(tr!(
                "the .{ext} extension is required",
                "l'extension .{ext} est requise"
            )));
        }
        if path.exists() && !args.overwrite {
            return Err(bad(crate::i18n::pick(
                "already exists (--overwrite to replace it)",
                "existe déjà (--overwrite pour le remplacer)",
            )
            .into()));
        }
        crate::extract::ensure_parent(path).map_err(|e| bad(e.to_string()))
    };
    let prepare = || -> Result<(Composed, Vec<ComposeVector>)> {
        file(&args.out, "safetensors")?;
        if let Some(patch) = &args.patch_out {
            file(patch, "json")?;
        }
        if !(0.0..=1.0).contains(&args.alpha) {
            return Err(ComposeError::InvalidArgument(
                crate::i18n::pick(
                    "--alpha of a project_out: in [0, 1] (1 = full erasure)",
                    "--alpha d'un project_out : dans [0, 1] (1 = effacement complet)",
                )
                .into(),
            ));
        }
        let ablate = args
            .ablate
            .iter()
            .map(|spec| {
                let (path, alpha) = parse_weighted(spec).map_err(ComposeError::InvalidArgument)?;
                read_vector(&path, alpha)
            })
            .collect::<Result<Vec<_>>>()?;
        let keep = args
            .keep
            .iter()
            .map(|path| read_vector(path, 0.0))
            .collect::<Result<Vec<_>>>()?;
        let merge = MergeParams {
            density: args.density,
            drop_rate: args.drop_rate,
            seed: args.seed,
        };
        Ok((compose_with(&ablate, &keep, args.mode, &merge)?, ablate))
    };
    let (mut composed, ablate) = prepare().map_err(outcome_error)?;
    let bytes = encode_composed(&composed, &ablate[0]).map_err(outcome_error)?;
    let out = std::path::absolute(&args.out).unwrap_or_else(|_| args.out.clone());
    composed.composition.output = out.clone();
    composed.composition.output_sha256 = crate::bench::sha256_hex(&bytes);
    let patch = match &args.patch_out {
        None => None,
        Some(_) => {
            let layers = crate::patch::LayersField::Spec(args.layers.clone());
            let projections = args
                .projections
                .iter()
                .map(|p| serde_json::from_value(serde_json::Value::String(p.clone())))
                .collect::<std::result::Result<Vec<crate::patch::Projection>, _>>()
                .map_err(|e| {
                    outcome_error(ComposeError::InvalidArgument(tr!(
                        "--projections: {e}",
                        "--projections : {e}"
                    )))
                })?;
            Some(crate::patch::PatchFile {
                schema_version: 1,
                description: Some(tr!(
                    "surgeon compose ({:?}): {} vector(s) removed, {} direction(s) preserved",
                    "surgeon compose ({:?}) : {} vecteur(s) retiré(s), {} direction(s) préservée(s)",
                    composed.composition.mode,
                    ablate.len(),
                    args.keep.len()
                )),
                backup: true,
                operations: vec![crate::patch::Operation {
                    id: "compose".into(),
                    layers,
                    projections,
                    operation: crate::patch::OperationKind::ProjectOut,
                    vector_file: out.clone(),
                    vector_tensor: Some("a".into()),
                    vector_tensor_b: Some("b".into()),
                    rank: None,
                    allow_non_projector: false,
                    alpha: args.alpha,
                    axis: crate::patch::Axis::default(),
                }],
                composition: Some(composed.composition.clone()),
            })
        }
    };
    let io = |path: &Path, e: crate::extract::ExtractError| {
        outcome_error(ComposeError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    };
    crate::extract::write_atomic(&args.out, &bytes, args.overwrite)
        .map_err(|e| io(&args.out, e))?;
    if let (Some(path), Some(patch)) = (&args.patch_out, &patch) {
        // Checked like any patch, against the file just written.
        let base = path.parent().map(Path::to_path_buf).unwrap_or_default();
        crate::patch::validate_patch(patch, &base, &crate::patch::ValidationOptions::default())
            .map_err(|e| {
                outcome_error(ComposeError::InvalidArgument(tr!(
                    "invalid patch produced: {e}",
                    "patch produit invalide : {e}"
                )))
            })?;
        let mut json = serde_json::to_vec_pretty(patch)
            .map_err(|e| outcome_error(ComposeError::InvalidArgument(e.to_string())))?;
        json.push(b'\n');
        crate::extract::write_atomic(path, &json, args.overwrite).map_err(|e| io(path, e))?;
    }
    let c = &composed.composition;
    let mut human = vec![tr!(
        "[COMPOSE] {:?} · {} vector(s) removed · {} direction(s) preserved · ‖d‖ {:.4}",
        "[COMPOSE] {:?} · {} vecteur(s) retiré(s) · {} direction(s) préservée(s) · ‖d‖ {:.4}",
        c.mode,
        ablate.len(),
        args.keep.len(),
        c.result_norm
    )];
    for d in &c.diagnostics {
        let worst = d.cos_after.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        human.push(tr!(
            "  {}: norm kept {:.1} %, max |cos| after {:.2e}",
            "  {} : norme gardée {:.1} %, |cos| max après {:.2e}",
            d.path.display(),
            d.norm_ratio * 100.0,
            worst
        ));
    }
    human.push(format!("[WRITE]   {}", out.display()));
    if let Some(path) = &args.patch_out {
        human.push(format!("[WRITE]   {}", path.display()));
    }
    let data = serde_json::json!({
        "out": out,
        "out_sha256": c.output_sha256,
        "patch_out": args.patch_out,
        "composition": c,
    });
    let mut outcome = crate::app::Outcome::ok(data, human.join("\n"));
    outcome.warnings = composed.warnings;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::PatchFile;

    fn vector(name: &str, values: &[f64], alpha: f64) -> ComposeVector {
        ComposeVector {
            path: PathBuf::from(name),
            layer: Some(13),
            sha256: format!("sha-{name}"),
            alpha,
            values: values.to_vec(),
            metadata: BTreeMap::new(),
        }
    }

    /// Deterministic pseudo-random values in [-1, 1].
    fn noise(d: usize, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..d)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn two_and_three_dimensions_by_hand() {
        // 2D: v = (1, 1) without its component on k = (1, 0) is (0, 1).
        let out = compose(
            &[vector("v", &[1.0, 1.0], 2.0)],
            &[vector("k", &[3.0, 0.0], 0.0)],
            ComposeMode::OrthogonalPreserve,
        )
        .unwrap();
        assert!(out.direction[0].abs() < 1e-15 && (out.direction[1] - 1.0).abs() < 1e-15);
        assert_eq!(out.composition.result_norm, 2.0);
        let diag = &out.composition.diagnostics[0];
        assert!((diag.cos_before[0] - 0.5f64.sqrt()).abs() < 1e-12);
        assert!(diag.cos_after[0].abs() < 1e-15);
        assert!((diag.norm_ratio - 0.5f64.sqrt()).abs() < 1e-12);
        // Standard: the plain weighted sum, the kept direction untouched.
        let plain = compose(
            &[
                vector("v", &[1.0, 1.0], 2.0),
                vector("w", &[0.0, 1.0], -1.0),
            ],
            &[vector("k", &[3.0, 0.0], 0.0)],
            ComposeMode::Standard,
        )
        .unwrap();
        let n = 5f64.sqrt();
        assert_eq!(plain.composition.result_norm, n);
        assert!((plain.direction[0] - 2.0 / n).abs() < 1e-15);
        assert!((plain.direction[1] - 1.0 / n).abs() < 1e-15);
        assert_eq!(plain.composition.diagnostics[0].norm_ratio, 1.0);

        // 3D: keep two non-orthogonal directions; what is removed is along their normal.
        let keep = [
            vector("k1", &[1.0, 0.0, 0.0], 0.0),
            vector("k2", &[1.0, 1.0, 0.0], 0.0),
        ];
        let basis = orthonormal_basis(&keep).unwrap();
        assert!(dot(&basis[0], &basis[1]).abs() < 1e-15);
        let out = compose(
            &[vector("v", &[0.3, -2.0, 4.0], 1.0)],
            &keep,
            ComposeMode::OrthogonalPreserve,
        )
        .unwrap();
        assert!(out.direction[0].abs() < 1e-15 && out.direction[1].abs() < 1e-15);
        assert!((out.direction[2] - 1.0).abs() < 1e-15);
        assert!((out.composition.result_norm - 4.0).abs() < 1e-15);
        assert!(out
            .composition
            .result_cos_keep
            .iter()
            .all(|c| c.abs() < 1e-15));
    }

    #[test]
    fn exact_orthogonality_in_4096_dimensions() {
        let d = 4096;
        let keep: Vec<ComposeVector> = (0..5)
            .map(|i| vector(&format!("k{i}"), &noise(d, 10 + i), 0.0))
            .collect();
        let ablate: Vec<ComposeVector> = (0..3)
            .map(|i| vector(&format!("v{i}"), &noise(d, 100 + i), 0.5 + i as f64))
            .collect();
        let basis = orthonormal_basis(&keep).unwrap();
        for (i, u) in basis.iter().enumerate() {
            assert!((norm(u) - 1.0).abs() < 1e-12);
            for w in &basis[i + 1..] {
                assert!(dot(u, w).abs() < 1e-6, "{}", dot(u, w));
            }
        }
        let out = compose(&ablate, &keep, ComposeMode::OrthogonalPreserve).unwrap();
        for k in &keep {
            assert!(cosine(&out.direction, &k.values).abs() < 1e-6);
        }
        for diag in &out.composition.diagnostics {
            assert!(diag.cos_after.iter().all(|c| c.abs() < 1e-6), "{diag:?}");
            // Random vectors in 4096 dimensions: almost all of the norm survives.
            assert!(diag.norm_ratio > 0.99 && diag.norm_ratio <= 1.0, "{diag:?}");
        }
        // The sum of projections equals the projection of the sum.
        let sum: Vec<f64> = (0..d)
            .map(|j| ablate.iter().map(|v| v.alpha * v.values[j]).sum())
            .collect();
        let projected = project_out(&sum, &basis);
        let gap: f64 = projected
            .iter()
            .zip(&out.direction)
            .map(|(a, b)| (a - b * out.composition.result_norm).abs())
            .fold(0.0, f64::max);
        assert!(gap < 1e-9, "{gap}");
        assert!((norm(&out.direction) - 1.0).abs() < 1e-12);
        // The ablated vectors are 3 sources, the kept ones 5.
        let roles: Vec<SourceRole> = out.composition.sources.iter().map(|s| s.role).collect();
        assert_eq!(roles.iter().filter(|r| **r == SourceRole::Keep).count(), 5);
    }

    #[test]
    fn bad_inputs_are_refused_with_their_name() {
        let k = vector("keep.safetensors", &[1.0, 0.0, 0.0], 0.0);
        let refuse = |ablate: ComposeVector, keep: &[ComposeVector]| {
            compose(&[ablate], keep, ComposeMode::OrthogonalPreserve)
                .unwrap_err()
                .to_string()
        };
        let err = refuse(vector("zero.safetensors", &[0.0, 0.0, 0.0], 1.0), &[]);
        assert!(
            err.contains("zero.safetensors") && err.contains("zero vector"),
            "{err}"
        );
        let err = refuse(vector("nan.safetensors", &[1.0, f64::NAN, 0.0], 1.0), &[]);
        assert!(err.contains("non-finite value at index 1"), "{err}");
        let err = refuse(vector("inf.json", &[f64::INFINITY, 0.0, 0.0], 1.0), &[]);
        assert!(err.contains("inf.json"), "{err}");
        let err = refuse(
            vector("short.safetensors", &[1.0, 0.0], 1.0),
            std::slice::from_ref(&k),
        );
        assert!(
            err.contains("short.safetensors") || err.contains("keep.safetensors"),
            "{err}"
        );
        assert!(err.contains("dimension"), "{err}");

        // Collinear with a kept direction: an error naming the vector, its layer and ratio.
        let e = compose(
            &[vector("refusal_L14.safetensors", &[2.0, 1e-9, 0.0], 1.0)],
            std::slice::from_ref(&k),
            ComposeMode::OrthogonalPreserve,
        )
        .unwrap_err();
        assert!(matches!(e, ComposeError::Collinear { ratio, .. } if ratio < COLLINEAR_RATIO));
        let text = e.to_string();
        assert!(
            text.contains("refusal_L14.safetensors") && text.contains("layer 13"),
            "{text}"
        );
        assert_eq!(e.kind(), "collinear_vectors");
        // Two kept directions that are the same one.
        let twin = vector("twin.safetensors", &[-3.0, 0.0, 0.0], 0.0);
        let e = orthonormal_basis(&[k.clone(), twin]).unwrap_err();
        assert!(e.to_string().contains("twin.safetensors"), "{e}");
        // Weights that cancel out.
        let v = vector("v", &[0.0, 1.0, 0.0], 1.0);
        let w = vector("w", &[0.0, 1.0, 0.0], -1.0);
        let e = compose(&[v, w], &[], ComposeMode::Standard).unwrap_err();
        assert!(e.to_string().contains("cancel out"), "{e}");
        assert!(compose(&[], &[k], ComposeMode::Standard).is_err());
    }

    #[test]
    fn the_recipe_round_trips_and_older_patches_still_read() {
        let older = r#"{"schema_version":1,"operations":[{"id":"a","layers":"all",
            "projections":["down_proj"],"operation":"subtract","vector_file":"v.json",
            "alpha":0.5}]}"#;
        let patch = crate::patch::parse_patch(older).unwrap();
        assert_eq!(patch.composition, None, "no field: no recipe");
        let plain = serde_json::to_string(&patch).unwrap();
        assert!(
            !plain.contains("composition"),
            "nothing added to a plain patch"
        );

        let mut out = compose(
            &[vector("refusal_L14.safetensors", &[1.0, 1.0, 0.5], 0.8)],
            &[vector("dir_math_L13.safetensors", &[1.0, 0.0, 0.0], 0.0)],
            ComposeMode::OrthogonalPreserve,
        )
        .unwrap();
        out.composition.output = PathBuf::from("composed.safetensors");
        out.composition.output_sha256 = "0".repeat(64);
        let recipe = PatchFile {
            composition: Some(out.composition),
            ..patch
        };
        let json = serde_json::to_string_pretty(&recipe).unwrap();
        for key in [
            "\"mode\": \"orthogonal_preserve\"",
            "\"sha256\": \"sha-refusal_L14.safetensors\"",
            "\"alpha\": 0.8",
            "\"cos_after\"",
            "\"norm_ratio\"",
        ] {
            assert!(json.contains(key), "{key} in {json}");
        }
        assert_eq!(crate::patch::parse_patch(&json).unwrap(), recipe);
    }

    #[test]
    fn weighted_paths_and_the_composed_file() {
        assert_eq!(
            parse_weighted("refusal.safetensors:0.5"),
            Ok(("refusal.safetensors".into(), 0.5))
        );
        assert_eq!(
            parse_weighted("C:/v/r.safetensors"),
            Ok(("C:/v/r.safetensors".into(), 1.0))
        );
        assert_eq!(
            parse_weighted("C:/v/r.json:-2"),
            Ok(("C:/v/r.json".into(), -2.0))
        );
        assert!(parse_weighted("r.json:inf").is_err());

        let mut v = vector("v", &[3.0, 4.0], 1.0);
        v.metadata.insert("layer".into(), "14".into());
        v.metadata.insert("site".into(), "resid_post".into());
        v.metadata.insert("d_prime".into(), "4.2".into());
        let out = compose(&[v.clone()], &[], ComposeMode::OrthogonalPreserve).unwrap();
        let bytes = encode_composed(&out, &v).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c.safetensors");
        std::fs::write(&path, bytes).unwrap();
        let back = read_vector(&path, 1.0).unwrap();
        // Unit like a, b and an extracted direction: alpha means the same on all three.
        assert!((back.values[0] - 0.6).abs() < 1e-7 && (back.values[1] - 0.8).abs() < 1e-7);
        assert_eq!(back.metadata["raw_norm"], "5");
        assert_eq!(back.layer, Some(14));
        assert_eq!(back.metadata["compose_mode"], "orthogonal_preserve");
        assert!(
            !back.metadata.contains_key("d_prime"),
            "the source's stats do not carry over"
        );
        let unit = crate::engine::load_direction_vector(&path, Some("a")).unwrap();
        assert!((unit[0] - 0.6).abs() < 1e-7 && (unit[1] - 0.8).abs() < 1e-7);
    }

    #[test]
    fn ties_trim_keeps_the_largest_magnitudes_ties_broken_by_index() {
        assert_eq!(trim(&[0.1, -3.0, 2.0, -0.5], 0.5), [0.0, -3.0, 2.0, 0.0]);
        assert_eq!(trim(&[0.1, -3.0, 2.0], 1.0), [0.1, -3.0, 2.0]);
        assert_eq!(trim(&[1.0, -1.0, 1.0, -1.0], 0.5), [1.0, -1.0, 0.0, 0.0]);
        // ⌈0.2 · 3⌉ = 1: never an empty vector.
        assert_eq!(trim(&[0.5, -0.7, 0.1], 0.2), [0.0, -0.7, 0.0]);
    }

    #[test]
    fn ties_merge_by_hand_and_every_merged_sign_is_the_elected_one() {
        let c = [
            vec![1.0, -2.0, 0.5, 0.0],
            vec![-3.0, -1.0, 0.5, 0.0],
            vec![1.0, 0.0, -2.0, 0.0],
        ];
        // Sums -1, -3, -1, 0: the elected signs keep -3; -2 and -1; -2; nothing.
        assert_eq!(ties_merge(&c), [-3.0, -1.5, -2.0, 0.0]);

        // Five weighted, trimmed task vectors: each merged coordinate is exactly the mean of
        // the contributions carrying the sign of their sum, and has that sign.
        let alphas = [1.0, -0.5, 2.0, 0.75, -1.25];
        let c: Vec<Vec<f64>> = alphas
            .iter()
            .enumerate()
            .map(|(i, a)| {
                trim(&noise(64, i as u64 + 3), 0.4)
                    .iter()
                    .map(|x| a * x)
                    .collect()
            })
            .collect();
        let merged = ties_merge(&c);
        for (e, m) in merged.iter().enumerate() {
            let total: f64 = c.iter().map(|v| v[e]).sum();
            let agreeing: Vec<f64> = c
                .iter()
                .map(|v| v[e])
                .filter(|x| *x != 0.0 && x.signum() == total.signum())
                .collect();
            match agreeing.is_empty() || total == 0.0 {
                true => assert_eq!(*m, 0.0, "coordinate {e}"),
                false => {
                    assert_eq!(m.signum(), total.signum(), "coordinate {e}");
                    let mean = agreeing.iter().sum::<f64>() / agreeing.len() as f64;
                    assert_eq!(*m, mean, "coordinate {e}");
                }
            }
        }
    }

    #[test]
    fn ties_mode_records_its_density_and_stays_orthogonal_to_the_kept_directions() {
        let ablate = [
            vector("a", &noise(32, 1), 1.0),
            vector("b", &noise(32, 2), 0.5),
        ];
        let keep = [vector("k", &noise(32, 9), 0.0)];
        let merge = MergeParams {
            density: 0.3,
            ..MergeParams::default()
        };
        let out = compose_with(&ablate, &keep, ComposeMode::Ties, &merge).unwrap();
        let c = &out.composition;
        assert_eq!((c.density, c.drop_rate, c.seed), (Some(0.3), None, None));
        assert!(
            c.result_cos_keep[0].abs() < 1e-12,
            "{:?}",
            c.result_cos_keep
        );
        // ⌈0.3 · 32⌉ = 10 coordinates of each vector enter the merge.
        for d in &c.diagnostics {
            assert!(d.norm_ratio < 1.0 && d.norm_ratio > 0.3, "{}", d.norm_ratio);
        }
        // Without keep, the merge is the direction as is.
        let free = compose_with(&ablate, &[], ComposeMode::Ties, &merge).unwrap();
        let by_hand: Vec<Vec<f64>> = ablate
            .iter()
            .map(|v| trim(&v.values, 0.3).iter().map(|x| v.alpha * x).collect())
            .collect();
        let merged = ties_merge(&by_hand);
        let n = norm(&merged);
        assert_eq!(free.composition.result_norm, n);
        assert_eq!(
            free.direction,
            merged.iter().map(|m| m / n).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_composed_direction_is_unit_in_every_mode_after_orthogonalisation() {
        let ablate = [
            vector("a", &noise(4096, 1), 3.0),
            vector("b", &noise(4096, 2), -0.25),
        ];
        let keep = [
            vector("math", &noise(4096, 7), 0.0),
            vector("logic", &noise(4096, 8), 0.0),
        ];
        for mode in [
            ComposeMode::OrthogonalPreserve,
            ComposeMode::Ties,
            ComposeMode::Dare,
            ComposeMode::Standard,
        ] {
            let out = compose(&ablate, &keep, mode).unwrap();
            let unit = norm(&out.direction);
            assert!((unit - 1.0).abs() < 1e-12, "{mode:?}: ‖d‖ = {unit}");
            assert!(out.composition.result_norm > 1.0, "{mode:?}");
            if mode != ComposeMode::Standard {
                let worst = out
                    .composition
                    .result_cos_keep
                    .iter()
                    .fold(0.0f64, |m, c| m.max(c.abs()));
                assert!(worst < 1e-12, "{mode:?}: {worst}");
            }
        }
        let cancelling = [
            vector("a", &[1.0, 2.0], 1.0),
            vector("b", &[1.0, 2.0], -1.0),
        ];
        let e = compose(&cancelling, &[], ComposeMode::Standard).unwrap_err();
        assert!(e.to_string().contains("zero composed direction"), "{e}");
    }

    #[test]
    fn dare_is_unbiased_reproducible_by_seed_and_drops_its_share() {
        let v = noise(16, 5);
        assert_eq!(dare(&v, 0.0, 7, 0), v, "p = 0 is the identity");
        assert_eq!(
            dare(&v, 0.5, 7, 0),
            dare(&v, 0.5, 7, 0),
            "same seed, same mask"
        );
        assert_ne!(dare(&v, 0.5, 7, 0), dare(&v, 0.5, 8, 0), "another seed");
        assert_ne!(
            dare(&v, 0.5, 7, 0),
            dare(&v, 0.5, 7, 1),
            "another vector's stream"
        );
        // The survivors are rescaled exactly by 1 / (1 − p).
        for (x, y) in v.iter().zip(dare(&v, 0.75, 3, 0)) {
            assert!(y == 0.0 || y == x * 4.0, "{x} -> {y}");
        }
        // Its share is dropped.
        let wide = vec![1.0; 100_000];
        let dropped = dare(&wide, 0.9, 11, 0)
            .iter()
            .filter(|x| **x == 0.0)
            .count();
        assert!((dropped as f64 / 1e5 - 0.9).abs() < 0.01, "{dropped}");
        // Unbiased: the mean over 2000 seeds is v (sd |x| / √2000 ≈ 0.022 |x| at p = 0.5).
        let runs = 2000;
        let mut mean = vec![0.0; v.len()];
        for seed in 0..runs {
            for (m, x) in mean.iter_mut().zip(dare(&v, 0.5, seed, 0)) {
                *m += x / runs as f64;
            }
        }
        for (m, x) in mean.iter().zip(&v) {
            assert!((m - x).abs() <= 0.1 * x.abs() + 1e-9, "{m} vs {x}");
        }
    }

    #[test]
    fn dare_mode_is_a_seeded_weighted_sum_and_bad_settings_are_refused() {
        let ablate = [
            vector("a", &noise(24, 1), 1.0),
            vector("b", &noise(24, 2), -0.5),
        ];
        let merge = MergeParams {
            drop_rate: 0.3,
            seed: 42,
            ..MergeParams::default()
        };
        let out = compose_with(&ablate, &[], ComposeMode::Dare, &merge).unwrap();
        let again = compose_with(&ablate, &[], ComposeMode::Dare, &merge).unwrap();
        assert_eq!(out.direction, again.direction);
        let by_hand: Vec<f64> = (0..24)
            .map(|e| {
                let a = dare(&ablate[0].values, 0.3, 42, 0)[e];
                let b = dare(&ablate[1].values, 0.3, 42, 1)[e];
                a - 0.5 * b
            })
            .collect();
        let c = &out.composition;
        for (d, h) in out.direction.iter().zip(&by_hand) {
            assert!((d - h / c.result_norm).abs() < 1e-15);
        }
        assert_eq!(
            (c.density, c.drop_rate, c.seed),
            (None, Some(0.3), Some(42))
        );
        for bad in [
            MergeParams {
                density: 0.0,
                ..merge
            },
            MergeParams {
                density: 1.5,
                ..merge
            },
            MergeParams {
                drop_rate: 0.96,
                ..merge
            },
            MergeParams {
                drop_rate: -0.1,
                ..merge
            },
        ] {
            let e = compose_with(&ablate, &[], ComposeMode::Dare, &bad).unwrap_err();
            assert_eq!(e.kind(), "invalid_input", "{e}");
        }
    }
}
