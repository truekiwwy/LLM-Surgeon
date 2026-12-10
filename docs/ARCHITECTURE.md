# Architecture: Surgery Engine, front-ends and extension points

This document describes what the code contains today. What does not exist yet is
kept in the [roadmap](#roadmap-not-implemented), separate from the rest.

## Vocabulary

These terms have the same meaning across the repository (CLI help, MCP server, documentation).

| Term | What it is | Where |
| --- | --- | --- |
| **Surgery Engine** | The Rust library `weight_surgeon` (package `weight-surgeon`): mmap engine, kernels, formats, extraction, patch, LoRA, low-rank diff, measurement, evaluation. | `src/lib.rs` and the modules below |
| **CLI front-end** | The `surgeon` binary: argument parsing, terminal rendering, dashboard. | `src/main.rs`, `src/cli.rs`, `src/app.rs`, `src/ui.rs`, `src/tui/` |
| **Native viewer** | The `surgeon-gui` binary (egui): 3D weight graph, diff, `GraphPatch` stream, studio (projects, jobs, journal), agents, backend settings. It uses `weight_surgeon` as a library. Member of the root Cargo workspace with `crates/surgeon-tui`: a single `Cargo.lock`, and `tests/deps_purity.rs` checks the engine's own tree (`cargo tree -p weight-surgeon`), which the GUI stack does not enter. | `crates/surgeon-gui/`, [docs/GRAPH.md](GRAPH.md) section 7.3 |
| **Agent extension (MCP)** | The `surgeon mcp` server: twenty-six typed tools over JSON-RPC on stdio (twenty-three from the engine, three session tools, see [MCP tools](#mcp-tools)), allowed folders, mandatory backup. | `src/mcp/`, [docs/MCP.md](MCP.md) |
| **Extension point** | A public, versioned Rust trait that a third party implements and registers. Only one today: `ExtractionMethod`. | `src/plugin/` |
| **Plugin** | Either an implementation of an extension point compiled with the library, or the `plugin/` package for Claude Code. Nothing else. | [docs/PLUGINS.md](PLUGINS.md) |

The CLI and the MCP server are two front-ends of the same engine: both call the
`app::core_*` functions, which return an `Outcome` rendered as text (terminal) or as a
JSON envelope (`--json`, MCP results).

## Overview

```text
   surgeon (CLI front-end)                       surgeon mcp (Agent extension, 26 tools)
   cli.rs -> app::dispatch, ui.rs, tui/          mcp/ : sandbox, protocol, tools.rs
                 \                                  /
                  app::core_* -> Outcome -> envelope_of (shared JSON)
                                    |
 ----------------------------- Surgery Engine (library) -----------------------------------
  arch     ArchSpec: tensor roles per architecture (SafeTensors, GGUF), detection,
           project_out exactness; read by engine::selector, patch, patch::gguf, app
  extract  forward::ResidualForward (Qwen2 / Llama / Mistral / Qwen3 decoder, candle, CPU)
           -> plugin::ExtractionMethod <- plugin::Registry
           (mean_diff, svd, leace built in; third-party methods registered)
  patch    patch.json, validation, backup, rollback, autotune; patch::gguf (GGUF in place)
  engine   SafeTensors mmap, row offsets; kernel: SIMD kernels, prefetch, I/O
  surgery  .surgery v1, randomized SVD; lora: PEFT merge / extraction
  bench    KL and top-k between dumps, perplexity (native, sliding windows), Pass@1 and refusal rate
           (native batched generator, mistralrs, hipfire or a remote OpenAI-compatible server), per-prompt
           statistics, optional LLM judge and its calibration; ref_cache: reference answers
           kept on disk, keyed by the SHA-256 of the model and of the inputs;
           refusal-probe: refusal estimated without generation (first token, direction);
           eval: generation through the backends, sampling, local HTTP client
  pipeline atomic decision on a patch: candidates on the Dev sets, paired gates,
           one Test Set consultation; resumable worker (docs/PIPELINE.md)
  backend  inference engines (native, mistralrs, hipfire, openai), user
           configuration; hipfire::validate_hipfire_target, the single rule that refuses a
           working copy to hipfire except under the alias ws-<copy>-<sha8> of its current
           weights (CLI, pipeline, MCP), hipfire::requantize which registers it
  hardware RAM/VRAM budget; linalg: QR, Cholesky, Jacobi, Gram
  process  kill_tree: a child process and what it started (taskkill /T, Unix group),
           for surgeon and surgeon-gui
  i18n     process-wide message language (en by default, fr with --lang or SURGEON_LANG):
           tr!, trwln!, pick; JSON keys, codes and files do not change with it
```

Module dependencies measured by graphify (AST graph of `src/`, 3147 nodes, edges counted
between files of different modules): `app -> patch` 64, `mcp -> app` 62,
`mcp -> bench` 54, `patch -> extract` 45, `bench -> extract` 34, `extract -> engine` 24,
`cli -> extract` 15, `extract -> hardware` 10, `extract -> linalg` 4. The CLI goes through
`app`; the MCP server calls `app` and, to build its requests, the types of `bench`,
`patch` and `extract`. `extract` is the most shared module of the engine.

## Components: role and extensibility

| Component | Module | Role | Extensible today? | How |
| --- | --- | --- | --- | --- |
| Extraction methods | `plugin`, `extract` | Direction (unit vector) from the pooled activations of two prompt sets | **Yes** (API `v0`, unstable) | `impl ExtractionMethod`, `Registry::register`, `extract::run_extraction_plugin`; see [docs/PLUGINS.md](PLUGINS.md) |
| CLI front-end | `cli`, `app`, `ui`, `tui` | Commands, rendering, exit codes | No | `--method` accepts the identifiers of the built-in registry |
| Agent extension (MCP) | `mcp` | 23 typed tools ([table](#mcp-tools)), path sandbox, stop on stdin close | No | Frozen schemas, checked by `tests/compat.rs`; `method` accepts the identifiers of the built-in registry |
| Architectures | `arch` | Tensor roles (writers, readers, router), orientation, GGUF names, detection, `project_out` exactness | **Yes**, by data: a JSON `ArchSpec` (`--arch-spec`, `surgeon schema --kind arch`) | JSON file validated by schema; the built-in ones are in `src/arch/builtin.rs` |
| Forward and capture | `extract` | Activations of a layer (site, pooling), logits, generation with KV cache and injection, behind the `ResidualForward` trait (Qwen2, Llama/Mistral, Qwen3, Qwen3-MoE, Gemma 2/3, Mistral 3, gpt-oss) | No: internal, a new architecture is an implementation of the trait checked against candle | none |
| mmap engine and offsets | `engine` | In-place reading and writing of SafeTensors | No: internal, not replaceable by a third party so far | none |
| SIMD kernels and prefetch | `kernel` | AVX-512, AVX2, NEON or scalar, chosen at run time by CPU detection (`SURGEON_KERNEL` to force); compiled into the binary | No: internal, not replaceable by a third party so far | none |
| SafeTensors patch | `patch` | `patch.json` (`add`, `subtract`, `project_out`, `add_direction`; MLP projections, `o_proj`, `embed_tokens`), validation, backup, rollback, `lm_head` untying (`patch::untie`) | No: internal, not replaceable by a third party so far | Roadmap |
| In-place GGUF patch | `patch::gguf` | Dequantization, shift, `project_out` or `add_direction` (MLP, `attn_output`, `token_embd`), requantization with measured residual | No: internal, not replaceable by a third party so far | none |
| Adaptation formats | `engine`, `patch::gguf`, `surgery`, `lora` | SafeTensors, GGUF, `.surgery` v1, PEFT adapters | No: internal, not replaceable by a third party so far | Roadmap |
| LoRA merge and extraction | `lora` | `W += scale · (alpha / r) · B A`, rank `r` extraction | No: internal, not replaceable by a third party so far | none |
| Low-rank diff | `surgery` | `.surgery` patch between two checkpoints | No: internal, not replaceable by a third party so far | none |
| Measurement | `bench` | KL, top-k, perplexity, Pass@1, logits dumps; best-effort reading of `.npy` and `.pt`/`.pth` for logits dumps only | No: internal, not replaceable by a third party so far | Roadmap |
| Evaluation | `eval` | Generation through the backends (native, mistralrs, hipfire, openai; local HTTP/1.1 client in std), reproducible sampling (`eval::sampling`), loop detection | No: internal, not replaceable by a third party so far | none |
| Decision pipeline | `pipeline` | Configuration (schema), plan, resumable worker, gates (paired Newcombe, bootstrap), Test Set registry, promotion without applying | No: internal | none |
| Hardware budget | `hardware` | RAM, VRAM (NVML), verdict | No: internal, not replaceable by a third party so far | none |
| Linear algebra | `linalg` | QR, Cholesky, Jacobi, Gram, in pure Rust | No: internal, not replaceable by a third party so far | none |

**Public injection traits.** The library exposes other public traits
(`HardwareProbe`, `TensorSource`, `ExtractObserver`, `PatchBackend`, `RollbackHandle`,
`TextGenerator`, `CommandRunner`, `ProgressSink`, `PageHints`, those of `tui`...). They are
used to inject test doubles and to plug in the front-ends. They are not
extension points: no registry, no versioning, no stability promise.

## The `ExtractionMethod` extension point (API `v0`)

Split of responsibilities during an extraction:

| Step | Who | Detail |
| --- | --- | --- |
| Parameters | method | `validate(params)` before any forward pass: an error costs nothing |
| Requirements | engine | `requires_paired` (as many prompts on each side), declared sidecar files absent or `overwrite` |
| Activations | engine | Residual forward pass, capture at the chosen site, pooling: `ActivationSet { pos, neg }` |
| Direction | method | `extract(ctx, acts, cancel)`: unit vector, diagnostics, metadata, sidecar files |
| Check | engine | Size `hidden_size`, finite values, norm 1 within 1e-6; otherwise code 7, nothing written |
| Statistics | engine | d′, threshold, projection of each prompt, along the returned direction |
| Writing | engine | `<out>`, `<out>.stats.json` and each `<out>.<suffix>.safetensors`, together and atomically |

Decisions taken to keep the outputs of the built-in methods byte-identical
(checked by `tests/compat.rs` on the files of `mean_diff`, `svd` and `leace`):

- **Direction in f64.** The engine computes the statistics along the returned direction,
  then writes it as f32. A direction already rounded to f32 would have changed the
  projections of `.stats.json`. The initial specification talked about an f32 vector; it was
  adapted.
- **Typed diagnostics for the built-in methods.** `serde_json` sorts the keys of a generic
  JSON object; the diagnostics of `svd` and `leace` therefore keep their type
  (`Diagnostics::Builtin`) and their field order. A third-party method returns a JSON object
  (`Diagnostics::Json`), whose `method` key the engine sets.
- **`mean_diff` without a `method` key.** Its files stay those of prompt 8 (missing key =
  `mean_diff`). Any other method gets `method = <identifier>` in the header.
- **Shared options.** The three built-in methods read the same four options
  (`svd_center`, `leace_shrinkage`, `leace_rcond`, `holdout_frac`), all validated whatever
  the method, as the CLI has always done.
- **List order.** Built-in methods in the historical order, then methods registered by
  identifier. This is the order of the possible values of `--method`, of the `oneOf` of the
  MCP schema and of the error message, unchanged.
- **Registry built into the binary.** The `surgeon` binary (CLI and MCP) only uses
  `Registry::with_builtin()`. A third-party method runs through the library, in a program
  that registers it. Reason: `AppDeps` is built field by field in six test files; adding the
  registry to it would have changed existing tests.

Exit codes: a `PluginError` becomes an `ExtractError` and takes the codes of
`surgeon extract` (2 invalid parameters, 1 cancellation, 7 computation failure or refused
output).

## MCP tools

List kept by `mcp::tool_definitions()` (`src/mcp/tools.rs` and its neighbours `tools_*.rs`),
published as is by `tools/list` and `surgeon schema --kind tools`. Twenty-six tools:
twenty-three engine tools and three session tools. The schemas are frozen by
`tests/compat.rs`; [docs/MCP.md](MCP.md) details each parameter.

| Tool | Role | Key parameters |
| --- | --- | --- |
| `surgeon_check` | Hardware budget: size, RAM and VRAM needed and available, verdict. Read only. | `model` |
| `surgeon_inspect` | MLP matrices per layer, and on request `o_proj` and `embed_tokens`: dtype, shape, statistics. Read only. | `model`, `layers`, `projections`, `show_stats`, `arch_spec` |
| `surgeon_apply` | Applies a patch (shift, `project_out`, `add_direction`) in place on SafeTensors or GGUF; verified backup, rollback. | `model`, `patch`, `dry_run`, `gguf`, `backup_dir`, `arch_spec` |
| `surgeon_restore` | Puts a model back byte for byte from the backups of `apply` or from the origin, SHA-256 verified. | `model`, `backup`, `backup_dir`, `from_origin` |
| `surgeon_eval` | Non-regression by generation (loops, unmet expectations); writes nothing. | `model`, `prompts` or `prompts_file`, `max_new_tokens`, `backend` |
| `surgeon_extract` | Direction vector from the activations of a layer, with a method of the registry. | `model`, `out`, `layer`, `method`, `pos_prompts` / `neg_prompts` (or `*_file`), `rank`, `site`, `pooling` |
| `surgeon_bench` | Measures a surgery according to `mode`: `dump`, `logits`, `ppl`, `eval`, `refusal`, `judge_sample`, `judge_eval`. hipfire never measures a working copy there. | `mode`, `model`, `baseline_model`, `dataset` or `prompts`, `backend`, `max_new_tokens`, `temperature`, `samples`, `judge` |
| `surgeon_autotune` | Per-layer coefficients fitted by ridge on the response of a readout layer; `patch.json` as output. | `model`, `vector`, `target_layer_range`, `readout_layer`, `objective`, `out` |
| `surgeon_diff` | Low-rank `.surgery` patch (randomized SVD) between a checkpoint and its fine-tuned version. | `base`, `tuned`, `out`, `rank`, `include` / `exclude` |
| `surgeon_lora` | `merge`: merges a PEFT LoRA adapter in place; `extract`: rank r adapter from two checkpoints. | `mode`, `model` or `base` / `patched`, `lora`, `rank`, `out`, `dry_run` |
| `surgeon_graph` | Directed graph of the residual stream (writes to reads), `graph.json` / `graph.ndjson`, diff against a baseline. | `model`, `out_dir`, `rank`, `layers`, `baseline`, `format`, `max_seconds` |
| `surgeon_pipeline` | Atomic decision on a patch: candidates on a copy, Dev gates, a single Test Set consultation, background worker. | `action` (`plan`, `start`, `status`, `cancel`, `report`, `promote_patch`), `job_dir`, `config` |
| `surgeon_backends` | GPUs and inference engines of the machine, user configuration, recommended backend. Read only. | none |
| `surgeon_compose` | One direction composed from several extracted vectors, kept orthogonal to the directions to preserve (`orthogonal_preserve`, `ties`, `dare` modes), and the patch that removes it. | `mode`, `ablate`, `keep`, `layers`, `alpha`, `out`, `patch_out` |
| `surgeon_doctor` | Machine readiness check without loading a model: RAM, cores, `ref_bench` reference cache, hipfire daemon. Read only. | `model` |
| `surgeon_files` | Work files of the agent in the allowed folders: `list`, `read`, `write` (under `work/` only). | `action`, `path`, `content`, `append`, `overwrite` |
| `surgeon_workspace` | `init`: writes `project.surgeon.json` in the work folder so that an agent outside the studio gets a surgeon-gui project. | `action`, `model`, `name`, `force` |
| `surgeon_causal_trace` | Locates the layers responsible for a behavior by activation patching, in pure Rust on the CPU. | `model`, `clean_prompts`, `corrupted_prompts`, `target`, `component`, `layers`, `window_threshold` |
| `surgeon_checkpoint` | Instant checkpoints of a working copy under `work/checkpoints/`: `create`, `list`, `restore`. | `action`, `model`, `id`, `label`, `metrics` |
| `surgeon_sweep` | Automatic Pareto sweep on a working copy: vectors x layer windows x alphas, target metric and drift measured per point. | `model`, `vectors`, `layers`, `alphas`, `target`, `drift`, `max_drift` |
| `surgeon_select_model` | Starts or restarts the supervised mistral.rs on a model, with a GPU/RAM/CPU layer placement; `plan_only` computes it without starting. | `model`, `max_seq_len`, `isq`, `plan_only` |
| `surgeon_engine` | Status, reload or stop of that engine. | `action` |
| `surgeon_chat` | One chat completion from the served model. | `prompt` or `messages`, `max_tokens`, `temperature` |

Session tools (`src/mcp/tools_session.rs`), always listed, active when the first allowed
folder is a surgeon-gui project (`project.surgeon.json`):

| Tool | Role | Key parameters |
| --- | --- | --- |
| `record_finding` | Records a finding in the project's evidence log; each figure cites the `run_id` that measured it. | `text`, `evidence`, `reasoning` |
| `show_in_3d` | Selects a node of the 3D view: tensor name or graph node identifier. | `target` |
| `update_plan` | Replaces the plan shown to the user. | `steps` |

On stdio, closing stdin is the client stopping: the call in progress is cancelled by the
shared flag `AppDeps::interrupted`, nothing more is executed, and `surgeon mcp` exits at
most 3 s later (`mcp::server::EXIT_GRACE`).

## Compatibility

`tests/compat.rs` compares the current state to three references (`tests/fixtures/compat/`):
the full tree of CLI subcommands and options, the input schemas of the MCP tools
without their texts (`description`, `title`), and the SHA-256 of the normalized `--json`
outputs of `check`, `inspect`, `apply --dry-run`, `schema`, `schema --kind tools` and
`extract` (envelope and files) for each built-in method. Each rewrite of the
references, always a decided addition, is recorded at the top of `tests/compat.rs`.

## Roadmap (not implemented)

These extension points do not exist. They are listed with what blocks them today.

| Envisaged extension point | Why it does not exist yet |
| --- | --- |
| Patch operations | `operation` is the `OperationKind` enum: it fixes the schema of `patch.json` (`surgeon schema`), the `inputSchema` of `surgeon_apply`, `validate_patch`, the engine's shift (`ShiftOp`) and GGUF requantization. An open operation needs a `schema_version` 2 of `patch.json` and a change of the MCP surface. |
| Format adapters | The write paths (in-place mmap, backup, rollback, atomic write, requantization) are specific to each format. Only the extraction read already goes through a trait (`TensorSource`), without a registry. |
| Bench metrics | The modes are the `BenchMode` / `BenchCommand` enum: they fix the `inputSchema` of `surgeon_bench` and the `surgeon bench` subcommands, and each report has a frozen type. |
| Injectable registry in the front-end | Would let a third-party binary reuse the whole CLI and the MCP server with its methods. Needs an `AppDeps` constructor (see above). |
| Out-of-process plugins | Proposed specification, not implemented: [docs/PLUGINS.md](PLUGINS.md#proposal-out-of-process-plugins-not-implemented). |

Out of scope, and absent from the code: PyTorch adapter (only the best-effort reading
of `.pt`/`.npy` logits dumps exists, in `bench`), dynamically loadable SIMD kernels (the
kernels are compiled into the binary), Ollama integration.
