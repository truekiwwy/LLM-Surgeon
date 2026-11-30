use std::path::{Path, PathBuf};
use std::str::FromStr;

use schemars::gen::SchemaGenerator;
use schemars::schema::{InstanceType, Schema, SchemaObject};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::error::{PatchError, Result};

// The JSON Schema derived here mirrors serde exactly (deny_unknown_fields, defaults, enum
// spellings) and adds the structural checks of `validate_patch` that a schema can express
// (non-empty lists, unique items, alpha bounds, layer spec syntax), so an agent fails
// before calling the tool. Descriptions are in French: an AI agent reads them.

/// `patch.json`, version 1. Unknown fields are rejected so a typo never goes unnoticed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "Weight surgery patch (patch.json, version 1): a list of operations that edit \
     matrices of a SafeTensors model (MLP, o_proj, embed_tokens; W ∓= alpha·v, project_out or \
     add_direction)."
)]
pub struct PatchFile {
    #[schemars(schema_with = "schema_version_schema")]
    pub schema_version: u32,
    #[serde(default)]
    #[schemars(description = "Free description of the patch, for the person who reads it.")]
    pub description: Option<String>,
    /// Defaults to `true`: backing up is the safe choice when the agent forgets the field.
    #[serde(default = "default_true")]
    #[schemars(
        description = "Verified backup (SHA-256) of the touched files before writing. Default \
         true; the MCP server enforces it unless --allow-no-backup."
    )]
    pub backup: bool,
    #[schemars(
        length(min = 1),
        description = "Operations applied in order; at least one. Any error cancels them all \
         (rollback)."
    )]
    pub operations: Vec<Operation>,
    /// `surgeon compose`: what the vector of this patch was made of. Absent from older
    /// patches and from any other patch: reading one gives `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "Recipe of surgeon compose (source vectors, sha256, alpha, mode, cosines \
         before/after, kept norm ratio); informative, no effect on the application."
    )]
    pub composition: Option<super::compose::Composition>,
}

fn default_true() -> bool {
    true
}

fn schema_version_schema(_: &mut SchemaGenerator) -> Schema {
    let mut schema = SchemaObject {
        instance_type: Some(InstanceType::Integer.into()),
        const_value: Some(1.into()),
        ..Default::default()
    };
    schema.metadata().description = Some("Patch format version: always 1.".into());
    schema.into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[schemars(
    description = "One operation: a direction vector applied to matrices of the model (MLP \
     projections, o_proj, embed_tokens)."
)]
pub struct Operation {
    #[schemars(
        length(min = 1),
        description = "Unique identifier of the operation, repeated in the report."
    )]
    pub id: String,
    pub layers: LayersField,
    #[schemars(schema_with = "projections_schema")]
    pub projections: Vec<Projection>,
    pub operation: OperationKind,
    /// Relative paths are resolved against the directory of the patch file.
    #[schemars(
        description = "File of the direction vector (.safetensors or .json). Path relative to \
         the patch folder (CLI) or to base_dir (MCP)."
    )]
    pub vector_file: PathBuf,
    #[serde(default)]
    #[schemars(
        description = "Name of the tensor to read in a .safetensors that holds several; not \
         allowed with a .json."
    )]
    pub vector_tensor: Option<String>,
    /// `project_out` only: the read direction `b` (`vector_tensor` is then `a`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        description = "project_out only (required): tensor b of the .leace.safetensors file \
         (vector_tensor then names a)."
    )]
    pub vector_tensor_b: Option<String>,
    /// `project_out` only: the rank the tensors must have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(
        range(min = 1),
        description = "project_out only: expected rank of the subspace, i.e. the number of rows \
         of the tensors a and b of shape [rank, hidden] (1 for the 1D shape [hidden]). The \
         operation is refused if the tensors have another rank. Absent: the rank of the \
         tensors."
    )]
    pub rank: Option<usize>,
    /// `project_out` only: accept `alpha = 1` when `a` and `b` are not a projector.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    #[schemars(
        description = "project_out only: accepts alpha = 1 when ‖BᵀA − I‖ > 1e-3 (a and b do not \
         form a projector), with a warning. Default false: the operation is refused."
    )]
    pub allow_non_projector: bool,
    #[schemars(
        range(min = -100.0, max = 100.0),
        description = "Strength of the shift W ∓= alpha·v, in [-100, 100]; |alpha| > 5 triggers \
         a warning. project_out: strength in [0, 1] (1 = full erasure). add_direction: \
         amplification in [0, 100]."
    )]
    pub alpha: f32,
    #[serde(default)]
    #[schemars(
        description = "Broadcast axis of the vector. For [out, in] weights (Llama) and a \
         residual-stream direction: rows for gate_proj/up_proj/embed_tokens, cols for \
         down_proj/o_proj. Default cols."
    )]
    pub axis: Axis,
}

fn projections_schema(gen: &mut SchemaGenerator) -> Schema {
    let mut schema = SchemaObject {
        instance_type: Some(InstanceType::Array.into()),
        ..Default::default()
    };
    let array = schema.array();
    array.items = Some(gen.subschema_for::<Projection>().into());
    array.min_items = Some(1);
    array.unique_items = Some(true);
    schema.metadata().description =
        Some("Target matrices, no duplicates (a duplicate would shift twice).".into());
    schema.into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[schemars(
    description = "subtract removes alpha·v from the weights, add adds it; project_out removes \
     the direction read by b from the residual-stream writers: W ← W − alpha·a(bᵀW) for \
     down_proj and o_proj, W ← W − alpha·(W b)aᵀ for embed_tokens (a = b = unit v: directional \
     ablation; a and b of a .leace.safetensors: LEACE eraser); add_direction amplifies the \
     unit direction u = v/‖v‖ on the same writers: W ← W + alpha·u(uᵀW) for down_proj and \
     o_proj, W ← W + alpha·(W u)uᵀ for embed_tokens."
)]
pub enum OperationKind {
    Subtract,
    Add,
    // A plain comment: a doc comment on a variant would turn the schema enum into a oneOf.
    #[serde(rename = "project_out")]
    ProjectOut,
    #[serde(rename = "add_direction")]
    AddDirection,
}

impl OperationKind {
    /// Runs through the projection kernel rather than a rank-1 shift.
    pub fn is_projection(self) -> bool {
        matches!(self, Self::ProjectOut | Self::AddDirection)
    }
}

/// Declaration order is the canonical order (gate, up, down, then the residual writers
/// outside the MLP).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[schemars(
    description = "Target matrix: gate_proj, up_proj, down_proj (MLP of each layer), o_proj \
     (attention output of each layer) or embed_tokens (input embeddings, outside the layers: \
     selected whatever layers says)."
)]
pub enum Projection {
    #[serde(rename = "gate_proj")]
    Gate,
    #[serde(rename = "up_proj")]
    Up,
    #[serde(rename = "down_proj")]
    Down,
    #[serde(rename = "o_proj")]
    AttnOut,
    #[serde(rename = "embed_tokens")]
    EmbedTokens,
}

impl Projection {
    /// The architecture role this projection selects (`down_proj`: every MLP writer, dense,
    /// per expert, fused or shared).
    pub fn role(self) -> crate::arch::Role {
        match self {
            Self::Gate => crate::arch::Role::MlpGate,
            Self::Up => crate::arch::Role::MlpUp,
            Self::Down => crate::arch::Role::MlpOut,
            Self::AttnOut => crate::arch::Role::AttnOut,
            Self::EmbedTokens => crate::arch::Role::Embed,
        }
    }

    /// The matrices of the MLP, the only ones `autotune` can target.
    pub fn is_mlp(self) -> bool {
        matches!(self, Self::Gate | Self::Up | Self::Down)
    }
}

impl FromStr for Projection {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gate" | "gate_proj" => Ok(Self::Gate),
            "up" | "up_proj" => Ok(Self::Up),
            "down" | "down_proj" => Ok(Self::Down),
            "o" | "o_proj" => Ok(Self::AttnOut),
            "embed" | "embed_tokens" => Ok(Self::EmbedTokens),
            other => Err(tr!(
                "unknown projection \"{other}\" (gate, up, down, o_proj or embed_tokens)",
                "projection inconnue « {other} » (gate, up, down, o_proj ou embed_tokens)"
            )),
        }
    }
}

// Cols is the default per the patch contract. For a residual-stream direction on
// Llama-style `[out, in]` weights, gate/up and the embeddings (`[vocab, hidden]`) expect
// `rows`, down and o_proj expect `cols`. (A plain
// comment: a variant doc comment would turn the schema enum into a oneOf.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
#[schemars(description = "rows: v of length = columns; cols: v of length = rows.")]
pub enum Axis {
    Rows,
    #[default]
    Cols,
}

/// `"all"` or a CLI-style spec (`"10-20"`, `"3,5,7"`, `"0,1,18-35"`), an explicit list,
/// a list mixing indices and specs (`["0", "1", "18-35"]`, what agents often send), or
/// `{start, end}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayersField {
    Spec(String),
    List(Vec<usize>),
    Range(LayerRange),
    Items(Vec<LayerItem>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LayerItem {
    Index(usize),
    Spec(String),
}

/// ECMA-262 (no inline flags): "all" in any case, or indices and "A-B" ranges separated by
/// commas, spaces tolerated. `LayerSelection::from_str` accepts these and more (quotes and
/// brackets of a JSON array sent as a string).
pub const LAYER_SPEC_PATTERN: &str =
    r"^\s*([Aa][Ll][Ll]|\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*)\s*$";
const LAYER_ITEM_PATTERN: &str = r"^\s*\d+(\s*-\s*\d+)?\s*$";
/// Layers a list may expand to: far above any model, far below an allocation to fear.
const MAX_LISTED_LAYERS: usize = 65_536;

/// Written by hand: the untagged enum needs the spec-string pattern and the non-empty,
/// duplicate-free list that `validate_patch` enforces.
impl JsonSchema for LayersField {
    fn schema_name() -> String {
        "LayersField".into()
    }

    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        let index = serde_json::json!({ "type": "integer", "minimum": 0 });
        serde_json::from_value(serde_json::json!({
            "description": "Target layers: \"all\", a range \"10-20\", a list \"3,5,7\" or a mix \
             \"0,1,18-35\" (string), an array of indices [10, 11, 12] or of strings [\"0\", \
             \"18-35\"], or an object {\"start\": 10, \"end\": 20} (bounds included).",
            "anyOf": [
                {
                    "type": "string",
                    "pattern": LAYER_SPEC_PATTERN,
                    "description": "\"all\", \"10-20\", \"3,5,7\" or \"0,1,18-35\"."
                },
                {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            index,
                            { "type": "string", "pattern": LAYER_ITEM_PATTERN }
                        ]
                    },
                    "minItems": 1,
                    "uniqueItems": true,
                    "description": "Layer indices or \"A-B\" ranges, no duplicates."
                },
                {
                    "type": "object",
                    "properties": { "start": index, "end": index },
                    "required": ["start", "end"],
                    "additionalProperties": false,
                    "description": "Plage inclusive, start <= end."
                }
            ]
        }))
        // The literal above always deserializes; a permissive schema is the safe fallback.
        .unwrap_or(Schema::Bool(true))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LayerRange {
    pub start: usize,
    /// Inclusive.
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum LayerSelection {
    All,
    List(Vec<usize>),
    Range { start: usize, end_inclusive: usize },
}

impl FromStr for LayerSelection {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        // A JSON array sent as a string (`["0", "18-35"]`) reads like its CSV.
        let unquoted: String = s
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .chars()
            .filter(|c| !matches!(c, '"' | '\''))
            .collect();
        let s = unquoted.trim();
        let num = |part: &str| {
            let part = part.trim();
            part.parse::<usize>().map_err(|_| {
                tr!(
                    "invalid layer number \"{part}\"",
                    "numéro de couche invalide « {part} »"
                )
            })
        };
        let range = |start: &str, end: &str| {
            let (start, end) = (num(start)?, num(end)?);
            match start <= end {
                true => Ok((start, end)),
                false => Err(tr!(
                    "reversed range {start}-{end}",
                    "plage inversée {start}-{end}"
                )),
            }
        };
        if s.is_empty() {
            return Err(
                crate::i18n::pick("empty layer selection", "sélection de couches vide").to_owned(),
            );
        }
        if s.eq_ignore_ascii_case("all") {
            return Ok(Self::All);
        }
        let parts: Vec<&str> = s.split(',').collect();
        if let [single] = parts[..] {
            if let Some((start, end)) = single.split_once('-') {
                let (start, end_inclusive) = range(start, end)?;
                return Ok(Self::Range {
                    start,
                    end_inclusive,
                });
            }
        }
        let mut list = Vec::new();
        for part in parts {
            match part.split_once('-') {
                Some((start, end)) => {
                    let (start, end) = range(start, end)?;
                    if end - start >= MAX_LISTED_LAYERS {
                        return Err(tr!(
                            "range {start}-{end} too large",
                            "plage {start}-{end} trop grande"
                        ));
                    }
                    list.extend(start..=end);
                }
                None => list.push(num(part)?),
            }
            if list.len() > MAX_LISTED_LAYERS {
                return Err(tr!(
                    "more than {MAX_LISTED_LAYERS} layers listed",
                    "plus de {MAX_LISTED_LAYERS} couches listées"
                ));
            }
        }
        Ok(Self::List(list))
    }
}

impl LayersField {
    /// Structural conversion; emptiness and duplicates are checked by validation.
    pub fn to_selection(&self) -> std::result::Result<LayerSelection, String> {
        match self {
            LayersField::Spec(spec) => spec.parse(),
            LayersField::List(list) => Ok(LayerSelection::List(list.clone())),
            LayersField::Range(LayerRange { start, end }) if start > end => Err(tr!(
                "reversed range {start}-{end}",
                "plage inversée {start}-{end}"
            )),
            LayersField::Range(LayerRange { start, end }) => Ok(LayerSelection::Range {
                start: *start,
                end_inclusive: *end,
            }),
            LayersField::Items(items) => {
                let parts: Vec<String> = items
                    .iter()
                    .map(|item| match item {
                        LayerItem::Index(i) => i.to_string(),
                        LayerItem::Spec(s) => s.trim().to_owned(),
                    })
                    .collect();
                match parts.iter().any(|p| p.contains(',') || p.is_empty()) {
                    true => Err(tr!(
                        "invalid layer item in {parts:?}",
                        "élément de couches invalide dans {parts:?}"
                    )),
                    false => parts.join(",").parse(),
                }
            }
        }
    }

    /// The canonical spec string (`all`, `10-20`, `3,5,7`), for the cores that take one.
    pub fn to_spec(&self) -> std::result::Result<String, String> {
        Ok(match self.to_selection()? {
            LayerSelection::All => "all".to_owned(),
            LayerSelection::Range {
                start,
                end_inclusive,
            } => format!("{start}-{end_inclusive}"),
            LayerSelection::List(list) => list
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
        })
    }
}

pub fn parse_patch(json: &str) -> Result<PatchFile> {
    serde_json::from_str(json).map_err(|e| PatchError::InvalidJson {
        message: e.to_string(),
        line: e.line(),
        column: e.column(),
    })
}

pub fn load_patch(path: &Path) -> Result<PatchFile> {
    let json = std::fs::read_to_string(path).map_err(|e| PatchError::PatchUnreadable {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    parse_patch(&json)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str = r#"{
        "schema_version": 1,
        "description": "remove refusal",
        "backup": true,
        "operations": [
            {"id": "op-1", "layers": "all", "projections": ["down_proj", "gate_proj"],
             "operation": "subtract", "vector_file": "directions/refusal.safetensors",
             "vector_tensor": "layer_14", "alpha": 0.35, "axis": "rows"},
            {"id": "op-2", "layers": [10, 11, 12], "projections": ["up_proj"],
             "operation": "add", "vector_file": "v.json", "alpha": -1},
            {"id": "op-3", "layers": {"start": 10, "end": 20}, "projections": ["down_proj"],
             "operation": "subtract", "vector_file": "v.json", "alpha": 2.5}
        ]
    }"#;

    #[test]
    fn full_patch_deserializes_with_defaults() {
        let p = parse_patch(FULL).unwrap();
        assert_eq!(p.schema_version, 1);
        assert_eq!(p.operations.len(), 3);
        let [a, b, c] = &p.operations[..] else {
            panic!()
        };
        assert_eq!(a.layers, LayersField::Spec("all".into()));
        assert_eq!(a.projections, [Projection::Down, Projection::Gate]);
        assert_eq!(a.axis, Axis::Rows);
        assert_eq!(a.vector_tensor.as_deref(), Some("layer_14"));
        assert_eq!(b.layers, LayersField::List(vec![10, 11, 12]));
        assert_eq!(b.operation, OperationKind::Add);
        assert_eq!(b.axis, Axis::Cols, "axis defaults to cols");
        assert_eq!(
            c.layers,
            LayersField::Range(LayerRange { start: 10, end: 20 })
        );

        let minimal = parse_patch(r#"{"schema_version":1,"operations":[]}"#).unwrap();
        assert!(minimal.backup, "backup defaults to true");
    }

    #[test]
    fn schema_violations_are_json_errors() {
        let unknown_top = r#"{"schema_version":1,"operations":[],"bakup":false}"#;
        let unknown_op = FULL.replace(r#""alpha": 0.35"#, r#""alpha": 0.35, "alhpa": 1"#);
        let bad_alpha = FULL.replace("0.35", r#""0.35""#);
        let bad_range = FULL.replace(r#""end": 20"#, r#""end": 20, "step": 2"#);
        for json in [
            unknown_top,
            &unknown_op,
            &bad_alpha,
            &bad_range,
            "{\"schema_version\": 1,",
            "",
        ] {
            assert!(
                matches!(parse_patch(json), Err(PatchError::InvalidJson { .. })),
                "{json}"
            );
        }
    }

    #[test]
    fn layer_selection_from_str() {
        use LayerSelection::*;
        assert_eq!("all".parse(), Ok(All));
        assert_eq!(" ALL ".parse(), Ok(All));
        assert_eq!("3,5,7".parse(), Ok(List(vec![3, 5, 7])));
        assert_eq!(
            "10-20".parse(),
            Ok(Range {
                start: 10,
                end_inclusive: 20
            })
        );
        assert_eq!(
            " 4 - 6 ".parse(),
            Ok(Range {
                start: 4,
                end_inclusive: 6
            })
        );
        assert_eq!("7".parse(), Ok(List(vec![7])));
        assert_eq!("1-3,5".parse(), Ok(List(vec![1, 2, 3, 5])));
        assert_eq!("0, 1, 18-20".parse(), Ok(List(vec![0, 1, 18, 19, 20])));
        // A JSON array an agent sent as one string.
        assert_eq!("[\"0\", \"1\"]".parse(), Ok(List(vec![0, 1])));
        assert_eq!("\"2-4\"".parse(), "2-4".parse::<LayerSelection>());
        for bad in [
            "20-10",
            "a",
            "",
            "  ",
            "1,,2",
            "1-",
            "-3",
            "1,5-2",
            "[]",
            "0,0-999999",
        ] {
            assert!(bad.parse::<LayerSelection>().is_err(), "{bad:?}");
        }
        assert!("20-10"
            .parse::<LayerSelection>()
            .unwrap_err()
            .contains("reversed"));
    }

    #[test]
    fn layers_field_takes_integers_strings_and_ranges() {
        use LayerSelection::*;
        let field = |json: &str| serde_json::from_str::<LayersField>(json).unwrap();
        let cases = [
            (r#"[0, 1, 2, 18]"#, List(vec![0, 1, 2, 18])),
            (r#"["0", "1", "18-20"]"#, List(vec![0, 1, 18, 19, 20])),
            (r#"[0, "2-3"]"#, List(vec![0, 2, 3])),
            (r#""0,1,2""#, List(vec![0, 1, 2])),
            (
                r#""18-35""#,
                Range {
                    start: 18,
                    end_inclusive: 35,
                },
            ),
            (r#"["all"]"#, All),
        ];
        for (json, expected) in cases {
            assert_eq!(field(json).to_selection(), Ok(expected), "{json}");
        }
        assert_eq!(
            field(r#"[0, 1, 2, 18]"#),
            LayersField::List(vec![0, 1, 2, 18])
        );
        for bad in [r#"["0", "x"]"#, r#"["0,1"]"#, r#"[""]"#, r#"["3-1"]"#] {
            assert!(field(bad).to_selection().is_err(), "{bad}");
        }
        assert_eq!(field(r#"["0", "2-3"]"#).to_spec().unwrap(), "0,2,3");
        assert_eq!(field(r#""10-12""#).to_spec().unwrap(), "10-12");
        assert_eq!(field(r#""ALL""#).to_spec().unwrap(), "all");
    }

    #[test]
    fn projection_from_str() {
        assert_eq!("gate".parse(), Ok(Projection::Gate));
        assert_eq!("Down_Proj".parse(), Ok(Projection::Down));
        assert_eq!("o_proj".parse(), Ok(Projection::AttnOut));
        assert_eq!("embed_tokens".parse(), Ok(Projection::EmbedTokens));
        assert!("q_proj".parse::<Projection>().is_err());
        assert!(Projection::Down.is_mlp() && !Projection::AttnOut.is_mlp());
        let patch = parse_patch(
            r#"{"schema_version":1,"operations":[{"id":"w","layers":"all",
                "projections":["down_proj","o_proj","embed_tokens"],"operation":"project_out",
                "vector_file":"v.safetensors","vector_tensor":"direction",
                "vector_tensor_b":"direction","alpha":0.6}]}"#,
        )
        .unwrap();
        assert_eq!(
            patch.operations[0].projections,
            [
                Projection::Down,
                Projection::AttnOut,
                Projection::EmbedTokens
            ]
        );
    }
}
