# Plugins: extending the Surgery Engine

The word "plugin" has two meanings here, and only two:

1. **An engine plugin**: an implementation of an extension point, written in Rust and
   compiled with the `weight_surgeon` library. Only one extension point exists
   today: `ExtractionMethod`, the methods that compute a direction for `extract`.
2. **The Claude Code plugin**: the [`plugin/`](../plugin) folder, which wires the
   `surgeon mcp` server and a safe-workflow skill into Claude Code.

The rest of the engine (kernels, patch, formats, LoRA, measurement) is internal: see the table in
[docs/ARCHITECTURE.md](ARCHITECTURE.md#components-role-and-extensibility).

## Model: static compilation

An engine plugin is Rust code in your own crate, which depends on
`weight-surgeon`. There is no dynamic library loading, no code read from a
file, no automatic discovery: your program builds a `Registry`, registers
its method in it, and calls the extraction.

```toml
[dependencies]
weight-surgeon = { git = "https://github.com/truekiwwy/LLM-Surgeon", rev = "<commit>" }
serde_json = "1"
```

The `surgeon` binary itself never runs third-party code: its CLI (`--method`) and its
MCP server (`method`) only accept the built-in methods `mean_diff`, `svd` and `leace`.

## Versioning

- `weight_surgeon::plugin::API_VERSION` is `"v0"` and `surgeon plugins list` prints it.
- `v0` is **unstable**: an engine version may change the trait, `MethodInfo`,
  `ExtractionOutput` or the engine rules without a deprecation period. Pin a
  commit (`rev`) and reread this document at each update.
- A stable `v1` API will require at least a registry injectable in the front-end (see the
  architecture roadmap).

## Step by step: `median_diff`

The full example is [`examples/plugin_extraction_example.rs`](../examples/plugin_extraction_example.rs).
It computes `normalize(median(pos) − median(neg))` coordinate by coordinate, registers it
and runs a real extraction on the Qwen2 mini-model of
[`examples/make_fake_qwen2.rs`](../examples/make_fake_qwen2.rs). `tests/plugin_api.rs`
runs it end to end.

```bash
cargo run --example plugin_extraction_example -- ./median-demo
```

### 1. Implement the trait

The strings of `describe` and the error message below are copied from the example file,
which is written in French.

```rust
use std::sync::atomic::AtomicBool;
use weight_surgeon::plugin::{
    ActivationSet, ExtractContext, ExtractionMethod, ExtractionOutput, MethodInfo, PluginError,
};

pub struct MedianDiff;

impl ExtractionMethod for MedianDiff {
    fn id(&self) -> &'static str {
        "median_diff"
    }

    fn describe(&self) -> MethodInfo {
        MethodInfo {
            title: "Différence des médianes",
            summary: "normalize(médiane(pos) − médiane(neg)), coordonnée par coordonnée.",
            params: vec![],
            requires_paired: false,
            sidecars: vec![],
        }
    }

    fn extract(
        &self,
        ctx: &ExtractContext,
        acts: &ActivationSet,
        _cancel: &AtomicBool,
    ) -> Result<ExtractionOutput, PluginError> {
        let diff: Vec<f64> = (0..ctx.hidden_size)
            .map(|j| median(acts.pos, j) - median(acts.neg, j))
            .collect();
        let norm = diff.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 1e-12) {
            return Err(PluginError::Failed("médianes confondues".into()));
        }
        Ok(ExtractionOutput::new(diff.iter().map(|x| x / norm).collect()))
    }
}
```

`validate(&self, params)` has a default implementation that accepts everything; override it
as soon as the method reads `ctx.params`, to refuse a value before the forward pass.

### 2. Register and run

```rust
let mut registry = Registry::with_builtin();
registry.register(Box::new(MedianDiff))?;
let method = registry.get("median_diff").ok_or("absent")?;
let report = run_extraction_plugin(
    &request,             // ExtractRequest: model, prompts, layer, output...
    method,
    &serde_json::Value::Null, // method params (null: its default values)
    &SystemProbe::detect(),   // RAM budget
    &mut observer,            // progress; ControlFlow::Break stops between two steps
    &cancel,                  // AtomicBool passed to the method
)?;
```

`report` is the `ExtractReport` of `surgeon extract`: `method` is `"median_diff"`, and the
files `<out>` and `<out>.stats.json` carry `method = median_diff` and the diagnostics.

## Contract

What the engine does for the method:

- it validates the request, then calls `validate(params)`, checks `requires_paired` and
  refuses a declared sidecar file that already exists without `overwrite`, **before** any
  forward pass;
- it computes the activations and passes them as an `ActivationSet` (rows of `hidden_size`
  f64 values, positives then negatives);
- it checks the returned direction (size, finite values, norm 1 within 1e-6), computes
  the separation statistics and writes all the files together, atomically; an
  error writes nothing.

What the method must do:

- return a **unit** direction in f64 (the file stores it as f32);
- be deterministic: same input, same output byte for byte;
- return `PluginError::Cancelled` shortly after `cancel` becomes `true` if its computation is
  long;
- declare only the sidecar files it writes (`MethodInfo::sidecars`);
- for a sidecar tensor holding several directions (a rank k subspace to pass to
  `project_out`), list it in `ExtractionOutput::sidecar_rows` under the key
  `(suffix, tensor name)` with its number of rows: its `k × hidden_size` values
  are then written with shape `[k, hidden_size]`, one direction per row. Tensors
  absent from `sidecar_rows` stay 1D. This is what `svd` (`rank`, sidecar
  `subspace`) and `leace` (`labels`, sidecar `leace`) do. Build `ExtractionOutput` with
  `ExtractionOutput::new` or `..Default::default()`: a full literal breaks with each
  added field (the `sidecar_rows` field is an example).

| `PluginError` | Exit code | `error.kind` |
| --- | --- | --- |
| `InvalidParams` | 2 | `invalid_input` |
| `Cancelled` | 1 | `cancelled` |
| `Failed`, `InvalidOutput` | 7 | `extract_failed` |
| `Extract(e)` | that of `e` | that of `e` |

## Identifier conventions

- Method identifier: `[a-z][a-z0-9_]{1,31}`. `Registry::register` refuses an invalid
  identifier (`InvalidId`), that of a built-in method (`ReservedId`:
  `mean_diff`, `svd`, `leace`) or a duplicate (`DuplicateId`); the registry stays unchanged.
  Prefix your identifiers with your project (`acme_median`) to avoid collisions.
- Sidecar file suffix: same rule; the file is `<out>.<suffix>.safetensors`.
- Metadata (`ExtractionOutput::metadata`): strings added to the header of `<out>`.
  A key the engine already writes (`model`, `model_type`, `layer`, `site`, `pooling`,
  `chat_template`, `n_pos`, `n_neg`, `raw_diff_norm`, `d_prime`, `threshold_accuracy`,
  `pos_mean_proj`, `neg_mean_proj`, `cos_mean_pos_neg`, `dtype_used`, `surgeon_version`) or
  the key `method` is refused (code 7).
- Diagnostics: a JSON object (`Diagnostics::Json`); the engine sets `method` in it.
- Order of `Registry::list`: built-in methods, then methods registered by identifier.

## Security of a static plugin

- A compiled plugin is code of your program: it has all its rights. The engine passes it no
  path and no file descriptor, but **does not confine it**: nothing
  prevents its code from opening a file or a connection. Review it and pin it like
  any dependency.
- What the engine guarantees whatever it returns: nothing is written outside `<out>`, its
  companion and the declared sidecar files; nothing is overwritten without `overwrite`; an invalid
  output (size, norm, non-finite value, empty or duplicate tensor name,
  undeclared sidecar file, engine metadata key) is refused without writing anything.
- The `surgeon` binary and its MCP server run no plugin: an agent cannot load
  one through a tool argument.

## Claude Code plugin (`plugin/`)

Format followed: the Claude Code plugins reference (code.claude.com, consulted on
2026-11-09). `claude plugin validate ./plugin` answers "Validation passed" with Claude Code
2.1.321.

```text
plugin/
├── .claude-plugin/plugin.json               name llm-surgeon, crate version, userConfig allow_dir
├── .mcp.json                                server "surgeon": surgeon mcp --allow-dir ${user_config.allow_dir}
└── skills/safe-surgery-workflow/SKILL.md    safe workflow imposed on the agent
```

- **Prerequisite**: the `surgeon` binary in the `PATH` (for example `cargo install --path .`
  from the repository root). The plugin does not provide it.
- **Allowed folder**: Claude Code asks for `allow_dir` (type `directory`, required) when
  the plugin is enabled; no path is written in the repository. The server only reads and
  writes in that folder, and the backup stays mandatory (`--allow-no-backup` is not
  passed).
- **Local trial**: `claude --plugin-dir ./plugin`.
- **Skill `safe-surgery-workflow`**: `surgeon_check` first, work on a copy, reference dump
  before the patch, `dry_run` before any `surgeon_apply` or `surgeon_lora`
  `merge`, backup never disabled, `surgeon_bench` measurement after the patch, no
  result announced without a measured figure.
- **Publication in the Anthropic directory**: the validator asks for a license (`LICENSE`
  file or `license` field) that the repository does not have yet, and advises an icon.
- `tests/claude_plugin.rs` checks the JSON files, the required fields, the strict options of
  `userConfig`, that `command` is the crate's binary and that its arguments are real
  options of `surgeon mcp`, that the tools cited by the skill exist, and the absence of
  secrets and personal paths.

## Proposal: out-of-process plugins (not implemented)

> Status: **design proposal**. Not a single line of this protocol exists in the code.

Goal: use a third-party method from the `surgeon` binary itself (CLI and MCP),
without recompiling, written in any language.

### Executable and activation

- A plugin is an executable named `surgeon-plugin-<name>`, `<name>` following the rule of
  identifiers.
- **Refused by default.** No discovery in the `PATH`, no loading from a
  model configuration file or from an MCP argument. The operator allows it
  explicitly, with an absolute path and the expected fingerprint:
  `--allow-plugin /opt/surgeon/surgeon-plugin-median#sha256=<hex>` (option of `surgeon
  extract` and of `surgeon mcp`). Without this option, `--method median` stays an
  unknown method (code 2).
- The engine checks the fingerprint before each launch and refuses a modified executable.
- Methods loaded this way appear in `surgeon plugins list` with
  `origin: "external"`.

### Transport and handshake

- JSON-RPC 2.0 over stdio, one message per line, lines limited to 16 MiB like the MCP
  server; plugin stderr copied to the log, never to stdout.
- First request `initialize`:
  `{"protocol_versions": ["surgeon-plugin/0"], "engine_version": "0.1.0", "api_version": "v0"}`.
  Answer: `{"protocol_version": "surgeon-plugin/0", "plugin": {"name", "version"},
  "capabilities": {"extraction_methods": [<MethodInfo + id>]}}`. The engine picks the
  highest common version; with no common version, it stops the process and returns an error.
- A capability that was not announced is never called.

### Calls

| Method | Parameters | Result |
| --- | --- | --- |
| `extraction/validate` | `id`, `params` | `{}` or `invalid_params` error |
| `extraction/extract` | `id`, `ctx` (`hidden_size`, `layer`, `site`, `pooling`, `params`), `acts` (`pos`, `neg`: little-endian f64 in base64, with their shape) | `direction` (f64 base64), `diagnostics`, `metadata`, `sidecars` (f32 tensors in base64), `warnings` |
| `$/cancel` (notification) | none | the plugin must answer `cancelled` quickly |
| `shutdown` | none | clean exit, then stdin is closed |

The answer goes through the same checks as for a static plugin (size, norm,
declared sidecar files, reserved keys) before any write.

### Confinement

- The plugin receives no path: the activations arrive on stdin, the direction
  leaves on stdout, and the engine alone writes the files, in the folders already allowed
  (path sandbox of the MCP server).
- Process started in an empty temporary folder, with an emptied environment (only the
  essential system variables), bounded timeouts (handshake, each call), forced
  stop on overrun, bounded message size.

### Risks

| Risk | What the proposal does | What remains |
| --- | --- | --- |
| Arbitrary code execution | Operator opt-in, absolute path, SHA-256 fingerprint, never enabled by an agent through MCP | The process has the user's rights: it is not a sandbox. For unreviewed code, run `surgeon` under a restricted account or in a container. |
| Data leak | No path passed | The activations reflect the prompts: a malicious plugin can send them over the network. |
| Denial of service | Timeouts, message size, forced stop | The process memory is not bounded in a portable way. |
| Corrupted output | Engine checks before writing, atomic write | none |
| Supply chain | Pinned fingerprint | Updating a plugin needs a new fingerprint, hence an operator action. |

What would have to be coded: an `ExternalMethod` adapter that implements `ExtractionMethod`
by talking to the executable, an `Origin::External`, the `--allow-plugin` option on `extract`
and `mcp`, and a registry injectable in the front-end (see the architecture).
