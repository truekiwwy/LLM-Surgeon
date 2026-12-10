//! Compatibility contract: the CLI, the MCP tools and the `--json` outputs of the reference
//! commands must stay what they were when `tests/fixtures/compat/` was generated (with the
//! steering extensions; every earlier output hash was unchanged by that rewrite except the
//! two schemas). Only human texts may change: clap help, MCP `description` / `title`.
//!
//! Last rewrites, additions only, checked entry by entry against the previous references:
//! - rank-k subspaces of `project_out`: `apply --max-rank`, `extract --rank` and
//!   `extract --labels-file`, the properties `rank` and `allow_non_projector` of a patch
//!   operation, `rank` and `labels_file` of `surgeon_extract`;
//! - the semantic judges of `bench refusal`: fifteen options of `bench refusal`, the
//!   subcommands `bench judge-sample` and `bench judge-eval`, twelve optional properties of
//!   `surgeon_bench`;
//! - the GGUF residual writers: `apply --allow-tied-embedding`, `--refine-passes` and
//!   `--residual-target`, the same three optional properties of `surgeon_apply` (only the
//!   tool schema hash moved);
//! - the architecture descriptions: the subcommands `arch list` and `arch detect`,
//!   `schema --kind arch`, `apply --arch-spec` and `--accept-approximate`, `inspect
//!   --arch-spec`, the properties `arch_spec` / `accept_approximate` of `surgeon_apply` and
//!   `arch_spec` of `surgeon_inspect`. The `inspect` output hash moved by its additive
//!   `data.arch` object, the tool schema hash by the new properties; every extraction file
//!   (the Qwen2 forward, refactored) is byte for byte what it was.
//! - the weight graph: the subcommand `graph`, `schema --kind graph` and the tool
//!   `surgeon_graph`, all additive (no existing command, option or output changed).
//! - sampling, batching and the llama-server backend: twelve generation options of `bench
//!   eval` and `bench refusal` (`--temperature` to `--ctx-size`), `bench refusal
//!   --backend`, the values `llama-completion` and `llama-server` of `--backend` (the old
//!   ones kept), eight optional properties of `surgeon_bench` and the same two values of
//!   its `backend` (`top_k`, `threads`, `n_gpu_layers` and `ctx` reused). Only the tool
//!   schema hash moved; every reference output with the default options is unchanged.
//! - the inference backends and the user configuration (docs/BACKENDS.md): the subcommand
//!   `backend` (`detect`, `show`), `--hipfire-bin` and `--gguf-dtype` of `bench eval` and `bench
//!   refusal`, the backend options of `pipeline plan` and `pipeline run`, the value `hipfire` of
//!   `--backend`, the tool `surgeon_backends`. One deliberate change: `--backend` and `--batch-size`
//!   of `bench eval` / `bench refusal` no longer carry a clap default (llama, native, 1) because
//!   the user file may supply them; without that file the effective defaults are unchanged and every
//!   reference output hash is too, but the tool schema hash moved.
//! - the decision pipeline: the subcommand `pipeline` (plan, run, status, cancel, report,
//!   promote), the value `pipeline` of `schema --kind`, the tenth tool `surgeon_pipeline`.
//!   Only the tool schema hash moved; no existing option, property or output changed.
//! - the 3D view and the diff of the weight graph: `graph --baseline` and `--fast-hash`,
//!   the value `html` of `graph --format`, the same two properties and value in
//!   `surgeon_graph`. Only the tool schema hash moved.
//! - the NDJSON graph stream: the value `ndjson` of `graph --format` and of the `format` of
//!   `surgeon_graph` (`graph.ndjson`, `GraphPatch` lines: the snapshot, then with `--baseline`
//!   the update from the reference to the model). It replaces the value `html` above: the HTML
//!   view is gone, the native viewer `crates/surgeon-gui` reads the stream. One deliberate
//!   removal; only the tool schema hash moved. `pipeline plan` gained the output field
//!   `backend_calibration`, which no reference command prints.
//! - mistral.rs and hipfire on every OS: the value `mistralrs` of `--backend` and of the
//!   `backend` of `surgeon_bench`, `--mistralrs-dir` (env `MISTRALRS_DIR`),
//!   `--mistralrs-bin` and `--hipfire-url` next to `--hipfire-bin` in `bench eval`, `bench
//!   refusal`, `pipeline plan` and `pipeline run`. Only the tool schema hash moved; no
//!   existing option, property or output changed. `backend detect` (no reference command)
//!   reports `mistralrs` and no longer `hipfire.supported_os`.
//! - the studio event stream (docs/STUDIO.md): the global option `--events <FICHIER|->` and
//!   the value `events` of `schema --kind`. Checked by removing both from the new surface,
//!   which gives back the previous one exactly; no tool schema, no output hash moved.
//! - read-only roots of the MCP sandbox: the option `mcp --allow-read` (the source model,
//!   read by analyses and measures, never written). The rewrite added that one entry to
//!   `cli_surface.json` and nothing else; no tool schema, no output hash moved.
//! - self-contained engine tools: `eval_dataset` of `surgeon_autotune` is no longer
//!   required (exactly one of it or the new inline `eval_prompts`; every former call stays
//!   valid), and it takes `builtin:<set>` like `--eval-dataset`. The `extract --json` data
//!   gained `pos_projections`, `neg_projections` and `holdout` (the content of
//!   `<out>.stats.json` and how d′ was measured). Only those three stdout hashes and the
//!   tool schema hash moved; every extraction file is byte for byte what it was.
//! - native rollback and CLI / MCP parity: the subcommand `restore` (`--model`, `--backup`,
//!   `--backup-dir`, `--from-origin`) and its sixteenth tool `surgeon_restore`; the modes
//!   `judge_sample` and `judge_eval` of `surgeon_bench` (the `bench judge-sample` and `bench
//!   judge-eval` subcommands) with its three optional properties `responses`, `n` and
//!   `labels`. Only the tool schema hash moved; no existing option, property or output
//!   changed. `backend detect --save` stays CLI only on purpose: an agent never rewrites the
//!   operator's configuration.
//! - the model's chat format and working files: `--chat-template` gains `auto`, `llama3`,
//!   `inst` and `gemma`, reaches `bench eval` and `bench dump`, and defaults to `auto` on
//!   `extract` and `bench refusal`: one deliberate change of default, with the same result on a
//!   model that declares no format (extraction files and reference outputs unchanged);
//!   `autotune --max-delta-norm-ratio`; the seventeenth tool `surgeon_files`. Only the tool
//!   schema hash moved.
//! - the hipfire guard (a working copy is never measured on hipfire's own cache): the option
//!   `--allow-stale-hipfire` of `bench eval`, `bench refusal` and `pipeline run`, CLI only. The
//!   rewrite added those three entries to `cli_surface.json` and nothing else; no tool schema,
//!   no output hash moved.
//! - requantized hipfire copies (`ws-<copy>-<sha8>`): the option `--hipfire-requantize` of
//!   `bench eval`, `bench refusal`, `pipeline plan` and `pipeline run` (the key
//!   `hipfire_requantize` of the user configuration). The rewrite added those four entries to
//!   `cli_surface.json` and nothing else; no tool schema, no output hash moved.
//! - the reference cache (`bench::ref_cache`): the option `--no-ref-cache` of `bench eval` and
//!   `bench refusal`, two entries added to `cli_surface.json`. The reports gain an optional
//!   `baseline.cache`, absent without a cache directory (as in this harness): no tool schema,
//!   no output hash moved.
//! - the refusal budget: the default of `bench refusal --max-new-tokens` goes from 256 to 40
//!   (one deliberate change of default, measured to keep the verdicts of 256 on the built-in
//!   sets); the pipeline keeps 256. No other entry, no tool schema, no output hash moved.
//! - the refusal probe: the subcommand `bench refusal-probe` (`--model`, `--prompts`,
//!   `--method`, `--prefixes`, `--vector`, `--threshold`, `--chat-template`,
//!   `--compare-generation`), CLI only. The rewrite added it to `cli_surface.json` (and to
//!   the `help` mirror) and nothing else; no tool schema, no output hash moved.
//! - composed directions: the subcommand `compose` (`--ablate`, `--keep`, `--mode`, `--out`,
//!   `--patch-out`, `--layers`, `--projections`, `--alpha`, `--overwrite`) and the eighteenth
//!   tool `surgeon_compose`, both additive; the optional `composition` of `patch.json` (absent
//!   from every older patch). Only the `schema` hash (the patch schema) and the tool schema
//!   hash moved; no option, property or output of an existing command changed.
//! - refusal probe over MCP: `surgeon_bench` gains the mode `refusal_probe` and the optional
//!   properties `probe_method`, `direction_path` and `threshold`, all additive; only the tool
//!   schema hash moved. The report of `bench refusal-probe` (not released yet) now names its
//!   fields for the agent (`prompt_count`, `probe_refusal_rate`, `mean_refusal_prob`,
//!   `duration_ms`), says `is_heuristic: true` and `evidence_level: heuristic_screening`, and
//!   writes its method in kebab-case like the CLI value.
//! - autotune scale selection: `autotune` gains `--refusal-prompts`, `--target-refusal-rate`,
//!   `--scales`, `--probe-top-k`, `--no-probe-prefilter`, `--retention-dataset` and
//!   `--retention-limit`, `surgeon_autotune` the same optional properties; all additive, and
//!   without `--refusal-prompts` the report is byte for byte the one before (`selection` is
//!   omitted). Only the tool schema hash moved.
//! - machine readiness: the subcommand `doctor` (`--model`, `--clean-cache`, `--hipfire-url`,
//!   `--hipfire-log`) and the nineteenth tool `surgeon_doctor` (read only, `model`), both
//!   additive; only the tool schema hash moved.
//! - studio projects from external agents: the twentieth tool `surgeon_workspace` (`action`
//!   `init`, `model`, `name`, `force`), MCP only, additive; only the tool schema hash moved.
//! - TIES and DARE merges in `compose`: the values `ties` and `dare` of `--mode`, the
//!   options `--density`, `--drop-rate` and `--seed`, the same values and three optional
//!   properties in `surgeon_compose`, and the optional `density`, `drop_rate`, `seed` of a
//!   patch's `composition`. Only the `schema` hash and the tool schema hash moved; every
//!   other reference output is byte for byte what it was.
//! - LoRA extraction from a delta file: `lora extract --delta` and the property `delta` of
//!   `surgeon_lora`. One deliberate relaxation: `--patched` is required unless `--delta` is
//!   given (exactly one of the two), so every former invocation is still valid. Only the
//!   tool schema hash moved.
//! - layer sweeps and causal tracing: `extract --layers` and the property `layers` of
//!   `surgeon_extract`, the twenty-first tool `surgeon_causal_trace` (MCP only, read only).
//!   Without `--layers` every extraction file is byte for byte what it was; only the CLI
//!   surface and the tool schema hash moved.
//! - checkpoints and Pareto sweeps: the twenty-second tool `surgeon_checkpoint` (`action`
//!   `create`, `list`, `restore`) and the twenty-third `surgeon_sweep`, MCP only, additive.
//!   An apply on a hard-linked file now copies it first; its bytes are the same. Only the
//!   tool schema hash moved.
//! - native perplexity: `bench ppl --backend` and `--stride`, the property `stride` of
//!   `surgeon_bench`, additive. Only the tool schema hash moved.
//! - refusal subsets: `bench refusal --limit` (first N prompts, default all) and the existing
//!   property `limit` of `surgeon_bench` accepted in mode `refusal`, additive. One entry added
//!   to `cli_surface.json`; no tool schema, no output hash moved.
//! - benchmark overhaul: `bench --list` (the subcommand of `bench` becomes optional, exactly
//!   one of it or `--list`) and the mode `list` of `surgeon_bench`; `--max-tokens` as an alias
//!   of `bench refusal --max-new-tokens`, whose default goes back from 40 to 256 (one
//!   deliberate change of default: a compliance after a first warning was missed). The
//!   `layers` of a patch operation, `surgeon_extract`, `surgeon_inspect`,
//!   `surgeon_causal_trace` and now `surgeon_compose` also take mixed lists (`["0",
//!   "18-35"]`) and mixed CSV (`"0,1,18-35"`); every former value stays valid. Only the
//!   `schema` hash (the patch schema) and the tool schema hash moved.
//! - message language: the global option `--lang <en|fr>` (env `SURGEON_LANG`, default `en`)
//!   and the value name `FILE|-` of `--events` (was `FICHIER|-`). Human messages are English
//!   unless French is asked for; no JSON key, error kind or tool schema moved. The patch
//!   schema descriptions are English now, and so are the warnings in the `extract --json`
//!   stdout: only the `schema` and the three `extract_*` stdout hashes moved; every
//!   extraction file is byte for byte what it was.
//! - signed attestations and the remote OpenAI backend: the subcommands `keygen`, `sign` and
//!   `verify-attestation` (until then listed as additive); the value `openai` of `--backend`
//!   and of the `backend` of `surgeon_bench`; `--url`,
//!   `--api-key-env`, `--reload-hook` and `--ca-cert` wherever the engine options are (`bench
//!   eval`, `bench refusal`, `pipeline plan`, `pipeline run`). The server settings are not
//!   MCP properties. Only the tool schema hash moved; no existing option, property or output
//!   changed.
//! - llama.cpp as the universal GPU engine: the subcommand `backend install` (`llama-cpp`,
//!   `--mirror`, `--ca-cert`), nested under `backend` and so outside
//!   [`ADDITIVE_SUBCOMMANDS`]. CLI only on purpose: an agent never installs software. The
//!   rewrite added that subcommand (and its `help` mirror) to `cli_surface.json` and nothing
//!   else; no tool schema, no output hash moved. `backend detect` and `doctor` (no reference
//!   command) gained `llama_server` and `gpu`.
//! - multi-fidelity grid search of the pipeline: the value `code` of a pillar `kind`, which
//!   the MCP tool schemas list (two enums gained it, additive); `candidates.grid` and
//!   `results.search` live in pipeline.json and its reports, which no tool schema embeds.
//!   No CLI entry changed; only the tool schema hash moved.
//! - llama.cpp and Vulkan removed, one deliberate removal: the subcommand `backend
//!   install`; the values `llama`, `llama-completion` and `llama-server` of `--backend`
//!   (`auto` is now its default value) and of the `backend` of `surgeon_bench`;
//!   `--llama-cpp-dir` (env `LLAMA_CPP_DIR`) everywhere; `--gpu-layers`, `--ctx-size` and
//!   `--gguf-dtype` of `bench eval` / `bench refusal`, `--gpu-layers` of `pipeline plan` /
//!   `pipeline run`; `--llama-arg`, `--n-gpu-layers`, `--threads` and `--backend` of `bench
//!   ppl` (native only); `--export-gguf` and `--quant` of `eval`, which gained the backend
//!   options. Added: `--judge-backend` with the judge options, the engine locations of
//!   `bench judge-eval`. MCP: `llama_cpp_dir` and `n_gpu_layers` of `surgeon_bench` gone, `ctx`
//!   is for ppl only, `judge_backend` added; `surgeon_eval` lost `export_gguf`, `quant` and
//!   `llama_cpp_dir` and gained `backend`. Only the tool schema hash moved: every reference
//!   output is unchanged.
//! - in-situ quantization of the mistral.rs built into surgeon (ROCm build): the option
//!   `--mistralrs-isq` wherever the engine options are (`eval`, `bench eval`, `bench
//!   refusal`, `bench judge-eval`, `pipeline plan`, `pipeline run`; the key `mistralrs_isq`
//!   of the user configuration). The rewrite added those six entries to `cli_surface.json`
//!   and nothing else; no tool schema, no output hash moved.
//! - the served engine (`surgeon serve`): the subcommands `serve` (`--port`, `--host`,
//!   `--api-key`, `--engine-port`, `--mistralrs-bin`, `--model`, `--max-seq-len`, the sandbox
//!   options) and the hidden `engine-vram`, with their `help` mirror; `mcp --engine-port` and
//!   `--mistralrs-bin`; the tools `surgeon_select_model`, `surgeon_engine` and `surgeon_chat`
//!   (26 tools). Checked by removing them from the new surface, which gives back the previous
//!   one exactly; only the tool schema hash moved.
//!
//! Apart from that value, no entry changed or disappeared, and the only output hashes that moved are the two
//! schemas, which list those properties; every extraction file is still byte for byte what
//! it was.
//!
//! - `cli_surface.json`: every subcommand and option of `Cli::command()` (names, short and
//!   long flags, actions, value counts, defaults, possible values, required, global, env).
//!   Additive subcommands are listed in [`ADDITIVE_SUBCOMMANDS`] with the reason.
//! - `mcp_tools_surface.json`: every tool name, `inputSchema` and annotations, without the
//!   `description` / `title` keywords.
//! - `output_hashes.json`: SHA-256 of `exit code + "\n" + normalized stdout` of each reference
//!   command run by the real binary on the mini Qwen2 of `examples/make_fake_qwen2.rs`, and
//!   of the files written by `extract` for each built-in method (byte for byte).
//!
//! Normalization only removes what is not the tool's: hardware facts of `check` (RAM, GPU,
//! verdict, their warnings), `duration_ms`, and `\` path separators (Windows). The extraction
//! hashes come from floating-point code: they were taken on x86_64 Windows, and another CPU
//! family rounds differently (aarch64 does), so they are only compared on x86_64. `cargo test
//! --release --test compat` replays them with the release binary.
//!
//! The references are written by the ignored test `write_compat_references`, and only to
//! record a surface change that was decided on purpose, never to turn a red test green.

#[path = "../examples/make_fake_qwen2.rs"]
#[allow(dead_code)]
mod fake_qwen2;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use clap::CommandFactory;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use weight_surgeon::cli::Cli;

/// Subcommands added after the references, each one purely additive, with the reason.
/// Empty since the references were rewritten for the steering extensions (`o_proj` and
/// `embed_tokens` patch targets, `bench refusal`, `bench eval --backend`): they now
/// include `plugins`, the former entry, and `graph` (`surgeon graph`, `schema --kind graph`).
/// The attestation subcommands, added this way first, are in the references since the
/// rewrite for the OpenAI backend.
const ADDITIVE_SUBCOMMANDS: [&str; 0] = [];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/compat")
        .join(name)
}

fn read_fixture(name: &str) -> Value {
    let text = std::fs::read_to_string(fixture(name))
        .unwrap_or_else(|e| panic!("{name}: {e} (references missing)"));
    serde_json::from_str(&text).unwrap()
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap() + "\n"
}

// ------------------------------------------------------------------ CLI

fn arg_surface(arg: &clap::Arg) -> Value {
    let strings = |v: Option<Vec<String>>| v.map(Value::from).unwrap_or(Value::Null);
    json!({
        "id": arg.get_id().as_str(),
        "long": arg.get_long(),
        "short": arg.get_short().map(String::from),
        "aliases": strings(arg.get_all_aliases().map(|a| a.iter().map(|s| s.to_string()).collect())),
        "positional": arg.is_positional(),
        "required": arg.is_required_set(),
        "global": arg.is_global_set(),
        "hidden": arg.is_hide_set(),
        "action": format!("{:?}", arg.get_action()),
        "num_args": arg.get_num_args().map(|r| format!("{r:?}")),
        "value_names": strings(arg.get_value_names().map(|v| v.iter().map(|s| s.to_string()).collect())),
        "default_values": arg.get_default_values().iter().map(|v| v.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "possible_values": arg.get_possible_values().iter().filter(|p| !p.is_hide_set()).map(|p| p.get_name().to_owned()).collect::<Vec<_>>(),
        "env": arg.get_env().map(|e| e.to_string_lossy().into_owned()),
    })
}

fn command_surface(cmd: &clap::Command) -> Value {
    json!({
        "name": cmd.get_name(),
        "aliases": cmd.get_all_aliases().collect::<Vec<_>>(),
        "hidden": cmd.is_hide_set(),
        "subcommand_required": cmd.is_subcommand_required_set(),
        "args": cmd.get_arguments().map(arg_surface).collect::<Vec<_>>(),
        "subcommands": cmd.get_subcommands().map(command_surface).collect::<Vec<_>>(),
    })
}

fn cli_surface() -> Value {
    let mut cli = Cli::command();
    cli.build();
    command_surface(&cli)
}

/// Removes the additive subcommands from a subcommand list; returns how many it removed.
fn drop_additive(command: &mut Value) -> usize {
    let subcommands = command["subcommands"].as_array_mut().unwrap();
    let before = subcommands.len();
    subcommands.retain(|s| !ADDITIVE_SUBCOMMANDS.contains(&s["name"].as_str().unwrap()));
    before - subcommands.len()
}

#[test]
fn cli_surface_is_unchanged() {
    let mut current = cli_surface();
    assert_eq!(
        drop_additive(&mut current),
        ADDITIVE_SUBCOMMANDS.len(),
        "every additive subcommand exists"
    );
    // clap's `help` subcommand mirrors every subcommand (`surgeon help <command>`).
    let help = current["subcommands"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|s| s["name"] == "help")
        .unwrap();
    assert_eq!(drop_additive(help), ADDITIVE_SUBCOMMANDS.len());
    let reference = read_fixture("cli_surface.json");
    assert!(
        current == reference,
        "CLI surface changed (only help texts may change):\n{}",
        pretty(&current)
    );
}

// ------------------------------------------------------------------ MCP

/// Drops the `description` and `title` keywords, never a property that bears that name.
fn strip_texts(value: &Value, in_properties: bool) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(k, _)| in_properties || !matches!(k.as_str(), "description" | "title"))
                .map(|(k, v)| {
                    (
                        k.clone(),
                        strip_texts(v, !in_properties && k == "properties"),
                    )
                })
                .collect::<Map<_, _>>(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| strip_texts(v, false)).collect()),
        other => other.clone(),
    }
}

fn mcp_tools_surface() -> Value {
    let tools = weight_surgeon::mcp::tool_definitions();
    Value::Array(
        tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                json!({
                    "name": t["name"],
                    "inputSchema": strip_texts(&t["inputSchema"], false),
                    "annotations": strip_texts(&t["annotations"], false),
                })
            })
            .collect(),
    )
}

#[test]
fn mcp_tools_surface_is_unchanged() {
    let current = mcp_tools_surface();
    assert_eq!(
        current.as_array().unwrap().len(),
        26,
        "twenty-six MCP tools"
    );
    let reference = read_fixture("mcp_tools_surface.json");
    assert!(
        current == reference,
        "MCP surface changed (only description/title may change):\n{}",
        pretty(&current)
    );
}

#[test]
fn the_stripper_keeps_properties_named_like_keywords() {
    let schema = json!({"title": "t", "description": "d", "properties": {
        "title": {"type": "string", "description": "x"}, "n": {"title": "y", "type": "integer"}}});
    assert_eq!(
        strip_texts(&schema, false),
        json!({"properties": {"title": {"type": "string"}, "n": {"type": "integer"}}})
    );
}

// ------------------------------------------------------------------ outputs

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `\` -> `/` in every string (Windows paths), `duration_ms` and the given hardware keys
/// of `data` replaced by a marker.
fn normalize(value: &mut Value, hardware: &[&str]) {
    fn walk(value: &mut Value) {
        match value {
            Value::String(s) => *s = s.replace('\\', "/"),
            Value::Array(items) => items.iter_mut().for_each(walk),
            Value::Object(map) => {
                if let Some(d) = map.get_mut("duration_ms") {
                    *d = json!("<duration>");
                }
                map.values_mut().for_each(walk);
            }
            _ => {}
        }
    }
    walk(value);
    for key in hardware {
        if let Some(v) = value["data"].get_mut(*key) {
            *v = json!("<hardware>");
        }
    }
}

struct Run {
    dir: tempfile::TempDir,
    hashes: BTreeMap<String, String>,
    /// Normalized outputs, printed when a hash differs.
    texts: BTreeMap<String, String>,
}

impl Run {
    fn surgeon(&mut self, name: &str, args: &[&str], json_out: bool, hardware: &[&str]) {
        let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
            .args(args)
            .current_dir(self.dir.path())
            .env("NO_COLOR", "1")
            .env_remove("CLICOLOR_FORCE")
            .output()
            .unwrap();
        let code = out.status.code().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let text = match json_out {
            true => {
                let mut v: Value = serde_json::from_str(&stdout)
                    .unwrap_or_else(|e| panic!("{name}: {e}: {stdout}"));
                normalize(&mut v, hardware);
                serde_json::to_string(&v).unwrap()
            }
            false => stdout,
        };
        let record = format!("{code}\n{text}");
        self.hashes.insert(name.into(), sha256(record.as_bytes()));
        self.texts.insert(name.into(), record);
    }

    fn file(&mut self, name: &str, path: &str) {
        let bytes = std::fs::read(self.dir.path().join(path)).unwrap();
        self.hashes.insert(name.into(), sha256(&bytes));
        self.texts
            .insert(name.into(), format!("{} bytes", bytes.len()));
    }
}

const VECTOR: &str =
    "[0.25,-0.25,0.5,-0.5,0.125,-0.125,0.0,1.0,0.25,-0.25,0.5,-0.5,0.125,-0.125,0.0,1.0]";
const PATCH: &str = r#"{"schema_version":1,"operations":[{"id":"ref","layers":"1-2","projections":["down_proj"],"operation":"subtract","vector_file":"vec.json","alpha":0.5,"axis":"cols"}]}"#;

fn reference_run() -> Run {
    let dir = tempfile::tempdir().unwrap();
    fake_qwen2::write_fake_qwen2(dir.path()).unwrap();
    fake_qwen2::write_prompt_files(dir.path()).unwrap();
    std::fs::write(dir.path().join("vec.json"), VECTOR).unwrap();
    std::fs::write(dir.path().join("patch.json"), PATCH).unwrap();
    let mut run = Run {
        dir,
        hashes: BTreeMap::new(),
        texts: BTreeMap::new(),
    };
    let check_hw = [
        "available_ram_bytes",
        "best_gpu",
        "required_vram_bytes",
        "verdict",
        "warnings",
    ];
    run.surgeon(
        "check",
        &["--json", "check", "--model", "qwen2-mini"],
        true,
        &check_hw,
    );
    run.surgeon(
        "inspect",
        &["--json", "inspect", "--model", "qwen2-mini", "--show-stats"],
        true,
        &[],
    );
    run.file("model_before_dry_run", "qwen2-mini/model.safetensors");
    run.surgeon(
        "apply_dry_run",
        &[
            "--json",
            "apply",
            "--model",
            "qwen2-mini",
            "--patch",
            "patch.json",
            "--dry-run",
        ],
        true,
        &[],
    );
    run.file("model_after_dry_run", "qwen2-mini/model.safetensors");
    run.surgeon("schema", &["schema"], false, &[]);
    let tools = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .args(["schema", "--kind", "tools"])
        .output()
        .unwrap();
    let tools: Value = serde_json::from_slice(&tools.stdout).unwrap();
    let stripped = serde_json::to_string(&strip_texts(&tools, false)).unwrap();
    run.hashes.insert(
        "schema_tools_without_texts".into(),
        sha256(stripped.as_bytes()),
    );
    run.texts
        .insert("schema_tools_without_texts".into(), stripped);
    for method in ["mean_diff", "svd", "leace"] {
        let out = format!("{method}.safetensors");
        run.surgeon(
            &format!("extract_{method}"),
            &[
                "--json",
                "extract",
                "--model",
                "qwen2-mini",
                "--pos-prompts",
                "pos.json",
                "--neg-prompts",
                "neg.json",
                "--layer",
                "2",
                "--out",
                &out,
                "--method",
                method,
            ],
            true,
            &[],
        );
        run.file(&format!("extract_{method}/direction"), &out);
        run.file(
            &format!("extract_{method}/stats_json"),
            &format!("{out}.stats.json"),
        );
    }
    run.file(
        "extract_leace/leace_safetensors",
        "leace.safetensors.leace.safetensors",
    );
    run
}

#[test]
fn reference_outputs_are_byte_identical() {
    let run = reference_run();
    assert_eq!(
        run.hashes["model_before_dry_run"], run.hashes["model_after_dry_run"],
        "apply --dry-run never writes"
    );
    let reference: BTreeMap<String, String> =
        serde_json::from_value(read_fixture("output_hashes.json")["sha256"].clone()).unwrap();
    let mut changed = Vec::new();
    for (name, hash) in &reference {
        // Taken on x86_64: the matmuls of the Qwen2 forward round differently elsewhere.
        if name.starts_with("extract_") && !cfg!(target_arch = "x86_64") {
            continue;
        }
        match run.hashes.get(name) {
            Some(h) if h == hash => {}
            Some(_) => changed.push(format!("{name}: {}", run.texts[name])),
            None => changed.push(format!("{name}: not produced")),
        }
    }
    assert_eq!(
        run.hashes.keys().collect::<Vec<_>>(),
        reference.keys().collect::<Vec<_>>()
    );
    assert!(
        changed.is_empty(),
        "outputs changed:\n{}",
        changed.join("\n")
    );
}

/// Writes the three references. Run on purpose only:
/// `cargo test --test compat write_compat_references -- --ignored`.
#[test]
#[ignore]
fn write_compat_references() {
    std::fs::create_dir_all(fixture("")).unwrap();
    std::fs::write(fixture("cli_surface.json"), pretty(&cli_surface())).unwrap();
    std::fs::write(
        fixture("mcp_tools_surface.json"),
        pretty(&mcp_tools_surface()),
    )
    .unwrap();
    let run = reference_run();
    let hashes = json!({
        "note": "sha256 of exit code + newline + normalized stdout (commands), or of the file bytes (extract_*/ and model_*); see tests/compat.rs",
        "binary": "surgeon",
        "sha256": run.hashes,
    });
    std::fs::write(fixture("output_hashes.json"), pretty(&hashes)).unwrap();
}
