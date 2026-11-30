use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::error::{PatchError, Result, ValidationIssue};
use super::schema::{Axis, LayerSelection, Operation, OperationKind, PatchFile, Projection};

pub const SUPPORTED_SCHEMA_VERSION: u32 = 1;
pub const MAX_ABS_ALPHA: f32 = 100.0;
/// Above this |alpha| the patch is accepted with a warning.
pub const WARN_ABS_ALPHA: f32 = 5.0;
/// Largest rank of a `project_out` subspace unless `--max-rank` says otherwise (checked
/// by the executor, on the tensors).
pub const DEFAULT_MAX_RANK: usize = crate::engine::DEFAULT_MAX_RANK;

/// Build with `ValidationOptions { no_backup: true, ..Default::default() }`.
#[derive(Debug, Clone)]
pub struct ValidationOptions {
    /// Check that every `vector_file` exists (disable for pure schema checks).
    pub check_files: bool,
    /// `--no-backup` was requested: refused when the patch imposes `backup: true`.
    pub no_backup: bool,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            check_files: true,
            no_backup: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidatedPatch {
    pub description: Option<String>,
    /// Effective backup decision (patch field combined with `--no-backup`).
    pub backup: bool,
    pub operations: Vec<ValidatedOperation>,
    pub warnings: Vec<ValidationIssue>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidatedOperation {
    pub id: String,
    pub layers: LayerSelection,
    pub projections: Vec<Projection>,
    pub kind: OperationKind,
    /// Resolved against the patch directory.
    pub vector_file: PathBuf,
    /// Tensor(s) read in `vector_file`; `None`: its only tensor.
    pub vector_tensor: Option<VectorTensor>,
    pub alpha: f32,
    pub axis: Axis,
}

/// Which tensors of `vector_file` an operation reads. (Carried in `vector_tensor` rather
/// than a new field: `ValidatedOperation` is built field by field by the prompt 2 tests.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum VectorTensor {
    /// `vector_tensor` of add / subtract.
    Named(String),
    /// `vector_tensor` (a) and `vector_tensor_b` (b) of project_out.
    Pair { a: String, b: String },
    /// project_out with `rank` or `allow_non_projector` (a patch without them stays a
    /// `Pair`, as it always was).
    Subspace {
        a: String,
        b: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        rank: Option<usize>,
        allow_non_projector: bool,
    },
}

impl VectorTensor {
    /// The direction of add / subtract, or `a` of project_out.
    pub fn direction(&self) -> &str {
        match self {
            Self::Named(name) => name,
            Self::Pair { a, .. } | Self::Subspace { a, .. } => a,
        }
    }

    /// `b` of project_out.
    pub fn read(&self) -> Option<&str> {
        match self {
            Self::Named(_) => None,
            Self::Pair { b, .. } | Self::Subspace { b, .. } => Some(b),
        }
    }
}

/// Checks everything and reports every problem at once, so an agent fixes its patch in one
/// round trip.
pub fn validate_patch(
    patch: &PatchFile,
    base_dir: &Path,
    opts: &ValidationOptions,
) -> Result<ValidatedPatch> {
    let mut issues = Vec::new();
    let mut warnings = Vec::new();
    let mut issue = |path: String, message: String| issues.push(ValidationIssue { path, message });

    if patch.schema_version != SUPPORTED_SCHEMA_VERSION {
        issue(
            "schema_version".into(),
            tr!(
                "unsupported version {} (expected {SUPPORTED_SCHEMA_VERSION})",
                "version {} non supportée (attendu {SUPPORTED_SCHEMA_VERSION})",
                patch.schema_version
            ),
        );
    }
    if patch.operations.is_empty() {
        issue(
            "operations".into(),
            crate::i18n::pick(
                "at least one operation is required",
                "au moins une opération est requise",
            )
            .into(),
        );
    }
    if patch.backup && opts.no_backup {
        issue(
            "backup".into(),
            crate::i18n::pick(
                "the patch requires backup=true: --no-backup refused",
                "le patch impose backup=true : --no-backup refusé",
            )
            .into(),
        );
    }

    let mut seen_ids: HashMap<&str, usize> = HashMap::new();
    let mut operations = Vec::with_capacity(patch.operations.len());
    for (i, op) in patch.operations.iter().enumerate() {
        let at = |field: &str| format!("operations[{i}].{field}");

        if op.id.trim().is_empty() {
            issue(at("id"), crate::i18n::pick("empty id", "id vide").into());
        } else if let Some(first) = seen_ids.get(op.id.as_str()) {
            issue(
                at("id"),
                tr!(
                    "id \"{}\" already used by operations[{first}]",
                    "id « {} » déjà utilisé par operations[{first}]",
                    op.id
                ),
            );
        } else {
            seen_ids.insert(&op.id, i);
        }

        let project_out = op.operation == OperationKind::ProjectOut;
        if project_out {
            check_project_out(op, &mut |field, message| issue(at(field), message));
        } else {
            for (field, set) in [
                ("vector_tensor_b", op.vector_tensor_b.is_some()),
                ("rank", op.rank.is_some()),
                ("allow_non_projector", op.allow_non_projector),
            ] {
                if set {
                    issue(
                        at(field),
                        tr!(
                            "{field} only applies to operation = project_out",
                            "{field} ne s'applique qu'à operation = project_out"
                        ),
                    );
                }
            }
            if op.operation == OperationKind::AddDirection {
                check_add_direction(op, &mut |field, message| issue(at(field), message));
            }
        }
        if !(op.alpha.is_finite() && op.alpha.abs() <= MAX_ABS_ALPHA) {
            issue(
                at("alpha"),
                tr!(
                    "alpha must be finite and within [-{MAX_ABS_ALPHA}, {MAX_ABS_ALPHA}], got {}",
                    "alpha doit être fini et dans [-{MAX_ABS_ALPHA}, {MAX_ABS_ALPHA}], reçu {}",
                    op.alpha
                ),
            );
        } else if op.alpha.abs() > WARN_ABS_ALPHA {
            warnings.push(ValidationIssue {
                path: at("alpha"),
                message: tr!(
                    "|alpha| = {} > {WARN_ABS_ALPHA}: very strong edit",
                    "|alpha| = {} > {WARN_ABS_ALPHA} : modification très forte",
                    op.alpha.abs()
                ),
            });
        }

        // A duplicate would shift the same tensor twice.
        if op.projections.is_empty() {
            issue(
                at("projections"),
                crate::i18n::pick(
                    "at least one projection is required",
                    "au moins une projection est requise",
                )
                .into(),
            );
        } else if op.projections.iter().collect::<HashSet<_>>().len() != op.projections.len() {
            issue(
                at("projections"),
                crate::i18n::pick("duplicate projection", "projection dupliquée").into(),
            );
        }

        let layers = match op.layers.to_selection() {
            Ok(LayerSelection::List(list)) if list.is_empty() => {
                issue(
                    at("layers"),
                    crate::i18n::pick("empty layer list", "liste de couches vide").into(),
                );
                None
            }
            Ok(LayerSelection::List(list))
                if list.iter().collect::<HashSet<_>>().len() != list.len() =>
            {
                issue(
                    at("layers"),
                    crate::i18n::pick("duplicate layer", "couche dupliquée").into(),
                );
                None
            }
            Ok(selection) => Some(selection),
            Err(message) => {
                issue(at("layers"), message);
                None
            }
        };

        let ext = op
            .vector_file
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        let vector_file = base_dir.join(&op.vector_file);
        match ext.as_deref() {
            Some("safetensors") => {}
            Some("json") if op.vector_tensor.is_some() => issue(
                at("vector_tensor"),
                crate::i18n::pick(
                    "vector_tensor only applies to a .safetensors file",
                    "vector_tensor ne s'applique qu'à un fichier .safetensors",
                )
                .into(),
            ),
            Some("json") => {}
            _ => issue(
                at("vector_file"),
                crate::i18n::pick(
                    "unsupported extension (expected .safetensors or .json)",
                    "extension non supportée (attendu .safetensors ou .json)",
                )
                .into(),
            ),
        }
        if opts.check_files && !vector_file.is_file() {
            issue(
                at("vector_file"),
                tr!(
                    "file not found: {}",
                    "fichier introuvable : {}",
                    vector_file.display()
                ),
            );
        }

        if let Some(layers) = layers {
            operations.push(ValidatedOperation {
                id: op.id.clone(),
                layers,
                projections: op.projections.clone(),
                kind: op.operation,
                vector_file,
                vector_tensor: match (&op.vector_tensor, &op.vector_tensor_b) {
                    (Some(a), Some(b))
                        if project_out && (op.rank.is_some() || op.allow_non_projector) =>
                    {
                        Some(VectorTensor::Subspace {
                            a: a.clone(),
                            b: b.clone(),
                            rank: op.rank,
                            allow_non_projector: op.allow_non_projector,
                        })
                    }
                    (Some(a), Some(b)) if project_out => Some(VectorTensor::Pair {
                        a: a.clone(),
                        b: b.clone(),
                    }),
                    (Some(name), _) => Some(VectorTensor::Named(name.clone())),
                    (None, _) => None,
                },
                alpha: op.alpha,
                axis: op.axis,
            });
        }
    }

    if !issues.is_empty() {
        return Err(PatchError::Invalid(issues));
    }
    Ok(ValidatedPatch {
        description: patch.description.clone(),
        backup: patch.backup && !opts.no_backup,
        operations,
        warnings,
    })
}

/// project_out: strength in [0, 1], only the matrices that write into the residual stream,
/// the space of a and b (down_proj, o_proj, embed_tokens; gate_proj and up_proj read from
/// it), both tensors named in a .safetensors, and no axis other than the default `cols`
/// (serde cannot tell an explicit `"cols"` from an absent axis; the orientation follows
/// the matrix: a and b index the rows of down_proj / o_proj, the columns of embed_tokens).
fn check_project_out(op: &Operation, issue: &mut dyn FnMut(&str, String)) {
    // The limit (`--max-rank`) is checked against the tensors themselves, at load time.
    if op.rank == Some(0) {
        issue(
            "rank",
            crate::i18n::pick("rank must be ≥ 1", "rank doit être ≥ 1").into(),
        );
    }
    if !(op.alpha.is_finite() && (0.0..=1.0).contains(&op.alpha)) {
        issue(
            "alpha",
            tr!(
                "project_out: alpha is a strength in [0, 1], got {}",
                "project_out : alpha est une force dans [0, 1], reçu {}",
                op.alpha
            ),
        );
    }
    if op
        .projections
        .iter()
        .any(|p| matches!(p, Projection::Gate | Projection::Up))
    {
        issue(
            "projections",
            crate::i18n::pick(
                "project_out only applies to the matrices that write to the residual stream where a \
             and b live: down_proj, o_proj and embed_tokens (gate_proj and up_proj read it)",
                "project_out ne s'applique qu'aux matrices qui écrivent dans le flux résiduel où vivent a et b : down_proj, o_proj et embed_tokens (gate_proj et up_proj le lisent)",
            ).into(),
        );
    }
    if op.axis != Axis::Cols {
        issue(
            "axis",
            crate::i18n::pick(
                "axis has no meaning for project_out (the orientation follows the matrix): remove \
             the field",
                "axis n'a pas de sens pour project_out (l'orientation suit la matrice) : retirer le champ",
            ).into(),
        );
    }
    if op.vector_tensor.is_none() || op.vector_tensor_b.is_none() {
        issue(
            "vector_tensor_b",
            crate::i18n::pick(
                "project_out requires vector_tensor (a) and vector_tensor_b (b), for example \"a\" \
             and \"b\" of a .leace.safetensors",
                "project_out exige vector_tensor (a) et vector_tensor_b (b), par exemple \"a\" et \"b\" d'un .leace.safetensors",
            ).into(),
        );
    }
}

/// add_direction: the additive dual of project_out with `a = b = v / ‖v‖`, so the same
/// writers and orientation; a negative alpha would be a partial project_out.
fn check_add_direction(op: &Operation, issue: &mut dyn FnMut(&str, String)) {
    if op.alpha < 0.0 {
        issue(
            "alpha",
            tr!(
                "add_direction: alpha is an amplification ≥ 0 (project_out to remove), got {}",
                "add_direction : alpha est une amplification ≥ 0 (project_out pour retirer), reçu {}",
                op.alpha
            ),
        );
    }
    if op
        .projections
        .iter()
        .any(|p| matches!(p, Projection::Gate | Projection::Up))
    {
        issue(
            "projections",
            crate::i18n::pick(
                "add_direction only applies to the matrices that write to the residual stream where \
             v lives: down_proj, o_proj and embed_tokens (gate_proj and up_proj read it)",
                "add_direction ne s'applique qu'aux matrices qui écrivent dans le flux résiduel où vit v : down_proj, o_proj et embed_tokens (gate_proj et up_proj le lisent)",
            ).into(),
        );
    }
    if op.axis != Axis::Cols {
        issue(
            "axis",
            crate::i18n::pick(
                "axis has no meaning for add_direction (the orientation follows the matrix): remove \
             the field",
                "axis n'a pas de sens pour add_direction (l'orientation suit la matrice) : retirer le champ",
            ).into(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::schema::parse_patch;

    fn op(id: &str, extra: &str) -> String {
        format!(
            r#"{{"id":"{id}","layers":"all","projections":["gate_proj"],"operation":"subtract",
                "vector_file":"v.json","alpha":0.5{extra}}}"#
        )
    }

    fn patch(ops: &[String]) -> PatchFile {
        parse_patch(&format!(
            r#"{{"schema_version":1,"operations":[{}]}}"#,
            ops.join(",")
        ))
        .unwrap()
    }

    fn no_files() -> ValidationOptions {
        ValidationOptions {
            check_files: false,
            ..Default::default()
        }
    }

    fn issues(result: Result<ValidatedPatch>) -> Vec<(String, String)> {
        match result {
            Err(PatchError::Invalid(issues)) => {
                issues.into_iter().map(|i| (i.path, i.message)).collect()
            }
            other => panic!("expected Invalid, got {other:?}"),
        }
    }

    #[test]
    fn valid_patch_resolves_paths_and_warns_on_large_alpha() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("v.json"), "[1]").unwrap();
        let p = patch(&[
            op("a", ""),
            op("b", "").replace(r#""alpha":0.5"#, r#""alpha":-7"#),
        ]);
        let v = validate_patch(&p, dir.path(), &ValidationOptions::default()).unwrap();
        assert_eq!(v.operations.len(), 2);
        assert_eq!(v.operations[0].vector_file, dir.path().join("v.json"));
        assert_eq!(v.operations[0].layers, LayerSelection::All);
        assert!(v.backup);
        assert_eq!(v.warnings.len(), 1);
        assert_eq!(v.warnings[0].path, "operations[1].alpha");
    }

    #[test]
    fn reports_every_issue_with_its_json_path() {
        let p = patch(&[
            op("a", ""),
            op("a", "").replace(r#""alpha":0.5"#, r#""alpha":250"#),
            op("c", r#","layers":{"start":9,"end":3}"#).replace(r#""layers":"all","#, ""),
        ]);
        let got = issues(validate_patch(&p, Path::new("."), &no_files()));
        let paths: Vec<&str> = got.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(
            paths,
            [
                "operations[1].id",
                "operations[1].alpha",
                "operations[2].layers"
            ],
            "{got:?}"
        );
        assert!(got[0].1.contains("operations[0]"));
    }

    #[test]
    fn structural_issues() {
        let mut p = patch(&[
            op("a", "").replace(r#"["gate_proj"]"#, "[]"),
            op("b", "").replace(r#""all""#, "[]"),
            op("c", "")
                .replace(r#""all""#, "[1,1]")
                .replace("v.json", "v.bin"),
            op("d", r#","vector_tensor":"x""#),
            op("e", "").replace(r#"["gate_proj"]"#, r#"["up_proj","up_proj"]"#),
        ]);
        p.schema_version = 2;
        let got = issues(validate_patch(&p, Path::new("."), &no_files()));
        let paths: Vec<&str> = got.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(
            paths,
            [
                "schema_version",
                "operations[0].projections",
                "operations[1].layers",
                "operations[2].layers",
                "operations[2].vector_file",
                "operations[3].vector_tensor",
                "operations[4].projections",
            ]
        );
    }

    #[test]
    fn project_out_takes_every_residual_writer_and_refuses_the_readers() {
        let project = |projections: &str| {
            patch(&[op("p", r#","vector_tensor":"a","vector_tensor_b":"b""#)
                .replace(r#"["gate_proj"]"#, projections)
                .replace("subtract", "project_out")
                .replace("v.json", "v.safetensors")])
        };
        let writers = project(r#"["down_proj","o_proj","embed_tokens"]"#);
        let v = validate_patch(&writers, Path::new("."), &no_files()).unwrap();
        assert_eq!(
            v.operations[0].projections,
            [
                Projection::Down,
                Projection::AttnOut,
                Projection::EmbedTokens
            ]
        );
        for readers in [r#"["gate_proj"]"#, r#"["o_proj","up_proj"]"#] {
            let got = issues(validate_patch(
                &project(readers),
                Path::new("."),
                &no_files(),
            ));
            assert_eq!(got.len(), 1, "{got:?}");
            assert_eq!(got[0].0, "operations[0].projections");
        }
    }

    #[test]
    fn add_direction_takes_one_vector_on_the_writers_and_a_non_negative_alpha() {
        let add = |projections: &str, alpha: &str, extra: &str| {
            patch(&[op("d", extra)
                .replace(r#"["gate_proj"]"#, projections)
                .replace("subtract", "add_direction")
                .replace(r#""alpha":0.5"#, &format!(r#""alpha":{alpha}"#))])
        };
        let writers = r#"["down_proj","o_proj","embed_tokens"]"#;
        let v = validate_patch(&add(writers, "7", ""), Path::new("."), &no_files()).unwrap();
        let op = &v.operations[0];
        assert_eq!(op.kind, OperationKind::AddDirection);
        assert!(op.kind.is_projection());
        assert_eq!(op.vector_tensor, None);
        assert_eq!(v.warnings.len(), 1, "|alpha| > 5 warns");

        for (projections, alpha, extra, path) in [
            (writers, "-0.5", "", "alpha"),
            (writers, "1", r#","axis":"rows""#, "axis"),
            (writers, "1", r#","vector_tensor_b":"b""#, "vector_tensor_b"),
            (writers, "1", r#","rank":1"#, "rank"),
            (r#"["down_proj","up_proj"]"#, "1", "", "projections"),
        ] {
            let p = add(projections, alpha, extra);
            let got = issues(validate_patch(&p, Path::new("."), &no_files()));
            assert_eq!(got.len(), 1, "{extra}: {got:?}");
            assert_eq!(got[0].0, format!("operations[0].{path}"));
        }
    }

    #[test]
    fn empty_operations_missing_file_and_refused_no_backup() {
        let empty = parse_patch(r#"{"schema_version":1,"operations":[]}"#).unwrap();
        assert_eq!(
            issues(validate_patch(&empty, Path::new("."), &no_files()))[0].0,
            "operations"
        );

        let dir = tempfile::tempdir().unwrap();
        let p = patch(&[op("a", "")]);
        let opts = ValidationOptions {
            no_backup: true,
            ..Default::default()
        };
        let paths: Vec<String> = issues(validate_patch(&p, dir.path(), &opts))
            .into_iter()
            .map(|i| i.0)
            .collect();
        assert_eq!(paths, ["backup", "operations[0].vector_file"]);

        let mut optional = patch(&[op("a", "")]);
        optional.backup = false;
        let v = validate_patch(&optional, dir.path(), &no_files()).unwrap();
        assert!(!v.backup);
    }

    #[test]
    fn rank_and_allow_non_projector_belong_to_project_out() {
        let project = |extra: &str| {
            let tensors = format!(r#","vector_tensor":"a","vector_tensor_b":"b"{extra}"#);
            patch(&[op("p", &tensors)
                .replace(r#"["gate_proj"]"#, r#"["down_proj"]"#)
                .replace("subtract", "project_out")
                .replace("v.json", "v.safetensors")])
        };
        let tensors_of = |p: &PatchFile| {
            let validated = validate_patch(p, Path::new("."), &no_files()).unwrap();
            validated.operations[0].vector_tensor.clone().unwrap()
        };
        // Without the new fields: the pair it always was, serialized as it always was.
        let plain = tensors_of(&project(""));
        assert_eq!(
            plain,
            VectorTensor::Pair {
                a: "a".into(),
                b: "b".into()
            }
        );
        assert_eq!(
            serde_json::to_string(&plain).unwrap(),
            r#"{"a":"a","b":"b"}"#
        );
        // Absent fields are not written back: a patch round-trips to what it was.
        let written = serde_json::to_string(&project("")).unwrap();
        assert!(!written.contains("rank") && !written.contains("allow_non_projector"));
        // With them: carried to the executor.
        let ranked = tensors_of(&project(r#","rank":4,"allow_non_projector":true"#));
        assert_eq!(
            ranked,
            VectorTensor::Subspace {
                a: "a".into(),
                b: "b".into(),
                rank: Some(4),
                allow_non_projector: true
            }
        );
        assert_eq!((ranked.direction(), ranked.read()), ("a", Some("b")));
        assert_eq!(VectorTensor::Named("v".into()).read(), None);
        // The limit is the executor's, on the tensors: a large declared rank is not an
        // issue of the patch itself.
        assert!(validate_patch(&project(r#","rank":4096"#), Path::new("."), &no_files()).is_ok());
        let zero = issues(validate_patch(
            &project(r#","rank":0"#),
            Path::new("."),
            &no_files(),
        ));
        assert_eq!(zero[0].0, "operations[0].rank");

        // On a shift they mean nothing: refused, field by field.
        for (extra, field) in [
            (r#","rank":1"#, "operations[0].rank"),
            (
                r#","allow_non_projector":true"#,
                "operations[0].allow_non_projector",
            ),
        ] {
            let got = issues(validate_patch(
                &patch(&[op("a", extra)]),
                Path::new("."),
                &no_files(),
            ));
            assert_eq!(got.len(), 1, "{got:?}");
            assert_eq!(got[0].0, field);
        }
        // `allow_non_projector: false` is the default, not a use of the field.
        let explicit = patch(&[op("a", r#","allow_non_projector":false"#)]);
        assert!(validate_patch(&explicit, Path::new("."), &no_files()).is_ok());
    }
}
