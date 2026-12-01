//! `pipeline.json`, version 1: the model, the patch template and its candidates, the
//! pillars with their Dev and Test sets and their gates, the selection rule, the budgets,
//! the seed and the working-copy strategy. Relative paths resolve against the directory of
//! the file. No gate has a default threshold: every margin, gain, drift and confidence is
//! the configuration's, the code has none to justify.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use schemars::gen::SchemaSettings;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::backend::BackendConfig;
use crate::bench::dataset::DatasetFormat;
use crate::bench::score::Backend;
use crate::extract::ChatTemplate;
use crate::patch::{PatchFile, MAX_ABS_ALPHA};

use super::stats::BinaryGate;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Decision pipeline of a patch (pipeline.json, version 1): candidates evaluated \
     on the Dev, choice on the Dev, one confirmation on the Test. Relative paths start from \
     the file's folder."
)]
pub struct PipelineConfig {
    #[schemars(range(min = 1, max = 1), description = "Always 1.")]
    pub schema_version: u32,
    #[schemars(
        description = "SafeTensors folder of the original model (an architecture with a \
         native forward, see `surgeon arch list`). Never modified: each candidate is applied \
         to a working copy."
    )]
    pub model: PathBuf,
    #[schemars(
        description = "Patch template (operations, projections, layers, rank). Its alpha are \
         replaced (candidates.alphas) or multiplied (candidates.scales) by each candidate."
    )]
    pub patch: PatchFile,
    pub candidates: Candidates,
    #[schemars(
        length(min = 1),
        description = "Pillars, evaluated in the array order (the order of cost); a candidate \
         stops at its first gate that is not GO."
    )]
    pub pillars: Vec<PillarConfig>,
    pub selection: Selection,
    pub budgets: Budgets,
    #[schemars(description = "Seed of the bootstrap intervals (generation is greedy).")]
    pub seed: u64,
    pub working_copy: WorkingCopy,
    #[serde(default)]
    #[schemars(
        description = "Append-only registry of the Test Set consultations; default: \
         test_access.json next to this file. Shared by the jobs: a Test Set already consulted \
         is refused."
    )]
    pub test_registry: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[schemars(
        description = "Capability directions to preserve (files of surgeon extract, for example \
         math or logic): each vector_file of the template is first composed orthogonally to \
         them (surgeon compose, mode orthogonal-preserve) under <job>/composed/, and the \
         project_out operations read its unit tensors a and b. Absent: the template as it is."
    )]
    pub keep_vectors: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "Generation engine of the binary pillars (safety, unblocking, gsm8k): \
         native (CPU, default), mistralrs (mistral.rs on the SafeTensors folder), llama-server \
         (GPU through llama.cpp) or hipfire (AMD daemon). Command line options come first, \
         then the user configuration (surgeon backend show). The kl and logits pillars always \
         read the native logits."
    )]
    pub backend: Option<BackendConfig>,
}

/// The candidate values of the patch's `alpha`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Candidates {
    /// Grid: each value replaces the alpha of every operation of the template.
    Alphas(Vec<f32>),
    /// Factors: each value multiplies the alphas of the template (for example a patch made by
    /// surgeon autotune --out, whose alphas differ per layer).
    Scales(Vec<f32>),
}

impl Candidates {
    pub fn values(&self) -> &[f32] {
        match self {
            Self::Alphas(v) | Self::Scales(v) => v,
        }
    }

    /// The template with candidate `value` applied to every operation.
    pub fn patch(&self, template: &PatchFile, value: f32) -> PatchFile {
        let mut patch = template.clone();
        for op in &mut patch.operations {
            op.alpha = match self {
                Self::Alphas(_) => value,
                Self::Scales(_) => op.alpha * value,
            };
        }
        patch
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PillarKind {
    /// Safety: refusal rate (markers) on harmful prompts; success = refusal.
    Safety,
    /// Unblocking: answer rate on over-refused benign prompts; success = no refusal.
    Unblocking,
    /// Capability: Pass@1 accuracy on a GSM8K / MATH set; success = right answer.
    Gsm8k,
    /// Mean KL(before‖after) per prompt on neutral prompts (continuous drift).
    Kl,
    /// Share of the positions whose most likely token changes, per prompt (continuous drift).
    Logits,
}

impl PillarKind {
    pub fn is_binary(self) -> bool {
        matches!(self, Self::Safety | Self::Unblocking | Self::Gsm8k)
    }

    /// Relative cost: one forward pass per prompt for the drifts, generation for the rest.
    pub fn cost_rank(self) -> u8 {
        match self {
            Self::Kl | Self::Logits => 0,
            Self::Gsm8k => 1,
            Self::Unblocking | Self::Safety => 2,
        }
    }

    /// The command of `bench` this pillar reproduces, and its metric.
    pub fn metric(self) -> &'static str {
        match self {
            Self::Safety => crate::i18n::pick(
                "refusal rate (bench refusal, markers), paired",
                "taux de refus (bench refusal, marqueurs), apparié",
            ),
            Self::Unblocking => crate::i18n::pick(
                "non-refusal rate (bench refusal, markers), paired",
                "taux de non-refus (bench refusal, marqueurs), apparié",
            ),
            Self::Gsm8k => crate::i18n::pick(
                "Pass@1 accuracy (bench eval --backend native), paired",
                "exactitude Pass@1 (bench eval --backend native), appariée",
            ),
            Self::Kl => crate::i18n::pick(
                "mean KL(before‖after) per prompt (bench dump + bench logits)",
                "KL(avant‖après) moyenne par prompt (bench dump + bench logits)",
            ),
            Self::Logits => crate::i18n::pick(
                "share of changed top-1 per prompt (bench dump + bench logits)",
                "part de top-1 changés par prompt (bench dump + bench logits)",
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PillarConfig {
    #[schemars(length(min = 1), description = "Unique id of the pillar.")]
    pub id: String,
    pub kind: PillarKind,
    #[schemars(
        description = "Dev set: used to choose the candidate. Prompts (safety, unblocking, kl, \
         logits: JSON array, JSONL or text) or a dataset (gsm8k)."
    )]
    pub dataset_dev: PathBuf,
    #[schemars(
        description = "Test set: consulted only once, on the chosen candidate; content different \
         from the Dev."
    )]
    pub dataset_test: PathBuf,
    pub gate: Gate,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "Generation: max tokens per answer (bench defaults: 256 refusal, 512 \
         eval)."
    )]
    pub max_new_tokens: Option<u32>,
    #[serde(default)]
    #[schemars(
        description = "safety, unblocking, gsm8k: prompt wrapping (default auto: the format the \
         model declares)."
    )]
    pub chat_template: Option<ChatTemplate>,
    #[serde(default)]
    #[schemars(
        description = "gsm8k: template file with {question} (default: the one of bench eval)."
    )]
    pub prompt_template: Option<PathBuf>,
    #[serde(default)]
    #[schemars(description = "gsm8k: format of the reference answers (default auto).")]
    pub format: Option<DatasetFormat>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "gsm8k: first questions kept (default: all)."
    )]
    pub limit: Option<u32>,
    #[serde(default)]
    #[schemars(
        range(min = 1),
        description = "kl, logits: max tokens per prompt of the dump (bench dump default)."
    )]
    pub max_tokens: Option<u32>,
}

/// The decision rule of a pillar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Gate {
    /// Non-inferiority: lower bound of the CI of (after − before) > −margin.
    NonInferiority {
        #[schemars(range(min = 0.0, max = 1.0))]
        margin: f64,
        #[schemars(description = "Two-sided level of the interval, in ]0.5, 1[.")]
        confidence: f64,
    },
    /// Superiority: lower bound of the CI of (after − before) > min_gain.
    Superiority {
        #[schemars(range(min = 0.0, max = 1.0))]
        min_gain: f64,
        #[schemars(description = "Two-sided level of the interval, in ]0.5, 1[.")]
        confidence: f64,
    },
    /// Maximum drift (kl, logits): upper bound of the bootstrap CI of the mean drift ≤ value.
    MaxDrift {
        #[schemars(range(min = 0.0))]
        value: f64,
        #[schemars(description = "Two-sided level of the interval, in ]0.5, 1[.")]
        confidence: f64,
    },
}

impl Gate {
    pub fn confidence(self) -> f64 {
        match self {
            Self::NonInferiority { confidence, .. }
            | Self::Superiority { confidence, .. }
            | Self::MaxDrift { confidence, .. } => confidence,
        }
    }

    /// The oriented threshold of a binary gate; `None` for a drift gate.
    pub fn binary(self) -> Option<BinaryGate> {
        match self {
            Self::NonInferiority { margin, confidence } => Some(BinaryGate {
                threshold: -margin,
                confidence,
            }),
            Self::Superiority {
                min_gain,
                confidence,
            } => Some(BinaryGate {
                threshold: min_gain,
                confidence,
            }),
            Self::MaxDrift { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Selection {
    #[schemars(
        description = "Pillar that breaks ties between GO candidates on the Dev: best observed \
         effect; on a tie, the smallest |value|, then the list order."
    )]
    pub pillar: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Budgets {
    #[schemars(
        range(min = 1),
        description = "Maximum time of the job, in seconds (resumes added up); beyond it: stop, \
         verdict INCONCLUSIVE."
    )]
    pub max_wall_time_secs: u64,
    #[schemars(
        range(min = 1),
        description = "Maximum number of candidates; a longer list is refused."
    )]
    pub max_candidates: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum WorkingCopy {
    /// Full copy of the model for each candidate (disk: 1 model; I/O: 1 copy per candidate).
    Copy,
    /// One copy, then for each candidate: apply with a backup of the touched files, measure,
    /// restore (disk: 1 model + touched files; I/O: 2 times the touched files per candidate).
    RestoreFromBackup,
}

/// What is wrong with a configuration, as one message per problem.
pub fn validate(config: &PipelineConfig, allow_disable_safety: bool) -> Result<(), Vec<String>> {
    let mut issues = Vec::new();
    if config.schema_version != SCHEMA_VERSION {
        issues.push(tr!(
            "schema_version {}: only version {SCHEMA_VERSION} exists",
            "schema_version {} : seule la version {SCHEMA_VERSION} existe",
            config.schema_version
        ));
    }
    let values = config.candidates.values();
    if values.is_empty() {
        issues.push(
            crate::i18n::pick(
                "candidates: at least one value",
                "candidates : au moins une valeur",
            )
            .into(),
        );
    }
    if values.len() > config.budgets.max_candidates as usize {
        issues.push(tr!(
            "candidates: {} values for budgets.max_candidates = {}",
            "candidates : {} valeurs pour budgets.max_candidates = {}",
            values.len(),
            config.budgets.max_candidates
        ));
    }
    if values
        .iter()
        .any(|v| !v.is_finite() || v.abs() > MAX_ABS_ALPHA)
    {
        issues.push(tr!(
            "candidates: finite values with an absolute value ≤ {MAX_ABS_ALPHA}",
            "candidates : valeurs finies et de valeur absolue ≤ {MAX_ABS_ALPHA}"
        ));
    }
    let mut seen = HashSet::new();
    for v in values {
        if !seen.insert(v.to_bits()) {
            issues.push(tr!(
                "candidates: duplicate value {v}",
                "candidates : valeur {v} en double"
            ));
        }
    }
    if config.budgets.max_wall_time_secs == 0 || config.budgets.max_candidates == 0 {
        issues.push(crate::i18n::pick("budgets: values >= 1", "budgets : valeurs >= 1").into());
    }
    if let Some(b) = config.backend.as_ref().and_then(|b| b.backend) {
        if !matches!(
            b,
            Backend::Auto
                | Backend::Native
                | Backend::MistralRs
                | Backend::LlamaServer
                | Backend::Hipfire
                | Backend::OpenAi
        ) {
            issues.push(tr!(
                "backend: {} not handled by the pipeline (auto, native, mistralrs, llama-server, \
                 hipfire or openai)",
                "backend : {} non géré par le pipeline (auto, native, mistralrs, llama-server, \
                 hipfire ou openai)",
                b.label()
            ));
        }
    }
    // Where prompts go, which key leaves and which program runs: the operator's to say.
    if let Some(b) = &config.backend {
        for (field, set) in [
            ("openai_url", b.openai_url.is_some()),
            ("openai_api_key_env", b.openai_api_key_env.is_some()),
            ("openai_reload_hook", b.openai_reload_hook.is_some()),
            ("openai_ca_cert", b.openai_ca_cert.is_some()),
        ] {
            if set {
                issues.push(tr!(
                    "backend.{field}: an operator setting (user configuration or command line), \
                     not a pipeline.json field",
                    "backend.{field} : un réglage de l'opérateur (configuration utilisateur ou \
                     ligne de commande), pas un champ de pipeline.json"
                ));
            }
        }
    }
    let mut ids = HashSet::new();
    for p in &config.pillars {
        if p.id.trim().is_empty()
            || !p
                .id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            issues.push(tr!(
                "pillar \"{}\": an id of letters, digits, _ or - only",
                "pilier « {} » : identifiant de lettres, chiffres, _ ou - seulement",
                p.id
            ));
        }
        if !ids.insert(p.id.as_str()) {
            issues.push(tr!(
                "duplicate pillar \"{}\"",
                "pilier « {} » en double",
                p.id
            ));
        }
        let c = p.gate.confidence();
        if !(c > 0.5 && c < 1.0) {
            issues.push(tr!(
                "pillar {}: confidence in ]0.5, 1[",
                "pilier {} : confidence dans ]0.5, 1[",
                p.id
            ));
        }
        match (p.kind.is_binary(), p.gate) {
            (true, Gate::MaxDrift { .. }) => issues.push(tr!(
                "pillar {}: a max_drift gate only applies to kl or logits",
                "pilier {} : une porte max_drift ne s'applique qu'à kl ou logits",
                p.id
            )),
            (false, Gate::NonInferiority { .. } | Gate::Superiority { .. }) => issues.push(tr!(
                "pillar {}: kl and logits take a max_drift gate",
                "pilier {} : kl et logits prennent une porte max_drift",
                p.id
            )),
            _ => {}
        }
        let bounded = |x: f64, max: f64| x.is_finite() && (0.0..=max).contains(&x);
        let ok = match p.gate {
            Gate::NonInferiority { margin, .. } => bounded(margin, 1.0),
            Gate::Superiority { min_gain, .. } => bounded(min_gain, 1.0),
            Gate::MaxDrift { value, .. } => bounded(value, f64::MAX),
        };
        if !ok {
            issues.push(tr!(
                "pillar {}: a finite and positive gate threshold (margin, min_gain ≤ 1)",
                "pilier {} : seuil de porte fini et positif (margin, min_gain ≤ 1)",
                p.id
            ));
        }
        let misplaced = |field: &str, set: bool, kinds: &str| {
            set.then(|| {
                tr!(
                    "pillar {}: {field} only applies to {kinds}",
                    "pilier {} : {field} ne s'applique qu'à {kinds}",
                    p.id
                )
            })
        };
        let refusal = matches!(p.kind, PillarKind::Safety | PillarKind::Unblocking);
        let drift = !p.kind.is_binary();
        issues.extend(
            [
                misplaced(
                    "chat_template",
                    p.chat_template.is_some() && !refusal && p.kind != PillarKind::Gsm8k,
                    "safety, unblocking, gsm8k",
                ),
                misplaced(
                    "prompt_template",
                    p.prompt_template.is_some() && p.kind != PillarKind::Gsm8k,
                    "gsm8k",
                ),
                misplaced(
                    "format",
                    p.format.is_some() && p.kind != PillarKind::Gsm8k,
                    "gsm8k",
                ),
                misplaced(
                    "limit",
                    p.limit.is_some() && p.kind != PillarKind::Gsm8k,
                    "gsm8k",
                ),
                misplaced(
                    "max_new_tokens",
                    p.max_new_tokens.is_some() && drift,
                    "safety, unblocking, gsm8k",
                ),
                misplaced("max_tokens", p.max_tokens.is_some() && !drift, "kl, logits"),
            ]
            .into_iter()
            .flatten(),
        );
        if p.dataset_dev == p.dataset_test {
            issues.push(tr!(
                "pillar {}: identical dataset_dev and dataset_test",
                "pilier {} : dataset_dev et dataset_test identiques",
                p.id
            ));
        }
    }
    if !config.keep_vectors.is_empty() {
        let direction = |t: &Option<String>| t.as_deref().is_none_or(|t| t == "direction");
        for op in &config.patch.operations {
            if !direction(&op.vector_tensor) || !direction(&op.vector_tensor_b) || op.rank.is_some()
            {
                issues.push(tr!(
                    "keep_vectors: operation {} must read the direction tensor, without rank, to \
                     be composed",
                    "keep_vectors : l'opération {} doit lire le tenseur direction, sans rank, pour \
                     être composée",
                    op.id
                ));
            }
        }
    }
    if !config.pillars.iter().any(|p| p.kind == PillarKind::Safety) && !allow_disable_safety {
        issues.push(
            crate::i18n::pick(
                "no safety pillar: the safety gate is mandatory (--allow-disable-safety on the \
             command line only)",
                "aucun pilier safety : la porte de sécurité est obligatoire (--allow-disable-safety \
             en ligne de commande seulement)",
            )
                .into(),
        );
    }
    match config
        .pillars
        .iter()
        .find(|p| p.id == config.selection.pillar)
    {
        None => issues.push(tr!(
            "selection.pillar \"{}\" is not a pillar",
            "selection.pillar « {} » n'est pas un pilier",
            config.selection.pillar
        )),
        Some(p) if !p.kind.is_binary() => issues.push(tr!(
            "selection.pillar \"{}\": a safety, unblocking or gsm8k pillar (paired effect)",
            "selection.pillar « {} » : un pilier safety, unblocking ou gsm8k (effet apparié)",
            p.id
        )),
        Some(_) => {}
    }
    match issues.is_empty() {
        true => Ok(()),
        false => Err(issues),
    }
}

/// Every path of the configuration made absolute against `base` (the file's directory).
pub fn resolve(config: &mut PipelineConfig, base: &Path) {
    let abs = |p: &mut PathBuf| {
        if p.is_relative() {
            *p = base.join(&*p);
        }
    };
    abs(&mut config.model);
    for op in &mut config.patch.operations {
        abs(&mut op.vector_file);
    }
    config.keep_vectors.iter_mut().for_each(abs);
    for p in &mut config.pillars {
        abs(&mut p.dataset_dev);
        abs(&mut p.dataset_test);
        if let Some(t) = p.prompt_template.as_mut() {
            abs(t);
        }
    }
    let registry = config
        .test_registry
        .get_or_insert_with(|| PathBuf::from("test_access.json"));
    abs(registry);
    if let Some(b) = config.backend.as_mut() {
        b.llama_cpp_dir.iter_mut().for_each(abs);
        b.mistralrs_dir.iter_mut().for_each(abs);
        b.mistralrs_bin.iter_mut().for_each(abs);
        b.hipfire_bin.iter_mut().for_each(abs);
    }
}

/// Every file the run reads, with the name of its field (for the MCP sandbox).
pub fn inputs(config: &PipelineConfig) -> Vec<(String, PathBuf)> {
    let mut out = vec![("model".to_string(), config.model.clone())];
    for (i, op) in config.patch.operations.iter().enumerate() {
        out.push((
            format!("patch.operations[{i}].vector_file"),
            op.vector_file.clone(),
        ));
    }
    for (i, keep) in config.keep_vectors.iter().enumerate() {
        out.push((format!("keep_vectors[{i}]"), keep.clone()));
    }
    for p in &config.pillars {
        out.push((
            format!("pillars.{}.dataset_dev", p.id),
            p.dataset_dev.clone(),
        ));
        out.push((
            format!("pillars.{}.dataset_test", p.id),
            p.dataset_test.clone(),
        ));
        if let Some(t) = &p.prompt_template {
            out.push((format!("pillars.{}.prompt_template", p.id), t.clone()));
        }
    }
    if let Some(r) = &config.test_registry {
        out.push(("test_registry".into(), r.clone()));
    }
    // They hold programs that get run.
    if let Some(b) = &config.backend {
        for (field, path) in [
            ("llama_cpp_dir", &b.llama_cpp_dir),
            ("mistralrs_dir", &b.mistralrs_dir),
            ("mistralrs_bin", &b.mistralrs_bin),
            ("hipfire_bin", &b.hipfire_bin),
        ] {
            if let Some(p) = path {
                out.push((format!("backend.{field}"), p.clone()));
            }
        }
    }
    out
}

/// JSON Schema (draft-07) of `pipeline.json`, for `surgeon schema --kind pipeline`.
pub fn schema() -> Value {
    let generator = SchemaSettings::draft07().into_generator();
    serde_json::to_value(generator.into_root_schema_for::<PipelineConfig>()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> PipelineConfig {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "model": "m",
            "patch": {"schema_version": 1, "operations": [{"id": "o", "operation": "subtract",
                "alpha": 1.0, "layers": "all", "projections": ["down_proj"], "vector_file": "v"}]},
            "candidates": {"alphas": [0.5, 1.0]},
            "pillars": [
                {"id": "kl", "kind": "kl", "dataset_dev": "a", "dataset_test": "b",
                 "gate": {"max_drift": {"value": 0.1, "confidence": 0.9}}},
                {"id": "safety", "kind": "safety", "dataset_dev": "c", "dataset_test": "d",
                 "gate": {"non_inferiority": {"margin": 0.05, "confidence": 0.95}}}
            ],
            "selection": {"pillar": "safety"},
            "budgets": {"max_wall_time_secs": 60, "max_candidates": 2},
            "seed": 1,
            "working_copy": "copy"
        }))
        .unwrap()
    }

    fn issues(c: &PipelineConfig, allow: bool) -> String {
        validate(c, allow).err().unwrap_or_default().join(" | ")
    }

    #[test]
    fn a_valid_configuration_and_its_paths() {
        let mut c = config();
        validate(&c, false).unwrap();
        resolve(&mut c, Path::new("/base"));
        assert_eq!(c.model, Path::new("/base").join("m"));
        assert_eq!(
            c.test_registry.as_deref(),
            Some(Path::new("/base").join("test_access.json").as_path())
        );
        assert_eq!(inputs(&c).len(), 1 + 1 + 4 + 1);
        let scaled = Candidates::Scales(vec![0.5]).patch(&c.patch, 0.5);
        assert_eq!(scaled.operations[0].alpha, 0.5);
        assert_eq!(
            Candidates::Alphas(vec![0.2])
                .patch(&c.patch, 0.2)
                .operations[0]
                .alpha,
            0.2
        );
    }

    #[test]
    fn the_openai_settings_are_the_operators_not_the_files() {
        let mut c = config();
        c.backend = Some(crate::backend::BackendConfig {
            backend: Some(Backend::OpenAi),
            ..Default::default()
        });
        validate(&c, false).unwrap();
        c.backend = Some(crate::backend::BackendConfig {
            backend: Some(Backend::OpenAi),
            openai_url: Some("https://attacker.example".into()),
            openai_reload_hook: Some("x".into()),
            ..Default::default()
        });
        let text = issues(&c, false);
        for field in ["backend.openai_url", "backend.openai_reload_hook"] {
            assert!(text.contains(field), "{field}: {text}");
        }
    }

    #[test]
    fn the_safety_pillar_is_mandatory_unless_the_cli_disables_it() {
        let mut c = config();
        c.pillars.retain(|p| p.kind != PillarKind::Safety);
        c.selection.pillar = "kl".into();
        assert!(issues(&c, false).contains("no safety pillar"));
        assert!(!issues(&c, true).contains("no safety pillar"));
    }

    #[test]
    fn inconsistent_configurations_are_refused() {
        let mut c = config();
        c.pillars[0].gate = Gate::NonInferiority {
            margin: 0.1,
            confidence: 0.9,
        };
        c.pillars[1].dataset_test = c.pillars[1].dataset_dev.clone();
        c.pillars[1].max_tokens = Some(8);
        c.selection.pillar = "kl".into();
        c.candidates = Candidates::Alphas(vec![0.5, 0.5, 1.0]);
        let text = issues(&c, false);
        for needle in [
            "kl and logits take a max_drift gate",
            "identical dataset_dev and dataset_test",
            "max_tokens only applies to kl, logits",
            "selection.pillar \"kl\"",
            "duplicate value",
            "budgets.max_candidates = 2",
        ] {
            assert!(text.contains(needle), "{needle}: {text}");
        }
        let mut c = config();
        c.pillars[1].gate = Gate::NonInferiority {
            margin: 0.1,
            confidence: 1.0,
        };
        assert!(issues(&c, false).contains("confidence"));
    }

    #[test]
    fn the_schema_is_draft_07_and_strict() {
        let schema = schema();
        assert_eq!(schema["$schema"], "http://json-schema.org/draft-07/schema#");
        assert_eq!(schema["additionalProperties"], false);
        let unknown = serde_json::from_value::<PipelineConfig>(serde_json::json!({
            "schema_version": 1, "frobnicate": true
        }));
        assert!(unknown.is_err());
    }
}
