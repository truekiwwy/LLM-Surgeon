# surgeon: MCP server

`surgeon mcp` is the **agent extension (MCP)** of the Surgery Engine: it makes the weight
surgery engine callable by an AI agent, with typed tools, through the Model Context
Protocol, as JSON-RPC 2.0 over stdio (one message per line). stdout carries only the
protocol; logs go to stderr, without colour. The vocabulary (Surgery Engine,
CLI front-end, agent extension, extension points) is defined in
[docs/ARCHITECTURE.md](ARCHITECTURE.md).

## Launch

```bash
surgeon mcp --allow-dir /path/to/models
surgeon mcp --allow-dir /models --allow-dir /directions --read-only
surgeon mcp --allow-dir /project --allow-read /models/origin
```

| Option | Effect |
| --- | --- |
| `--allow-dir <folder>` | Allowed folder, repeatable. Default: `$SURGEON_MCP_ALLOW_DIRS` (system separator: `;` on Windows, `:` elsewhere), otherwise the current folder. |
| `--allow-read <path>` | Folder or file that can be read but never written (the origin model), repeatable. The paths that the analysis and measurement tools read are accepted there: `model` of `surgeon_check`, `surgeon_inspect`, `surgeon_eval`, `surgeon_extract`, `surgeon_causal_trace`, `surgeon_autotune`, `surgeon_graph`; `baseline` and `vector` of `surgeon_graph`; the models, datasets, texts, `responses`, `labels` and `baseline_model` of `surgeon_bench`; `from_origin`, `backup` and `backup_dir` of `surgeon_restore`; `ablate` and `keep` of `surgeon_compose`; `base` and `tuned` of `surgeon_diff`, `base`, `patched`, `delta`, `lora` and `adapter_config` of `surgeon_lora`; `refusal_prompts` and `retention_dataset` of `surgeon_autotune`; `vectors`, `target.dataset` and `drift.dataset` of `surgeon_sweep`; prompt files, label files and `arch_spec`. Any path that is written or executed (`out`, `out_dir`, `cache_dir`, `backup_dir` of `surgeon_apply`, `judge_cache`), the `model` of `surgeon_restore`, `surgeon_checkpoint` and `surgeon_sweep`, all of `surgeon_apply`, the writes of `surgeon_diff` and `surgeon_lora` (`out`, the `model` and the `backup_dir` of a `merge`) and `surgeon_pipeline` stay limited to `--allow-dir` (`error.kind = "path_not_allowed"`, message "read-only folder"). |
| `--read-only` | Refuses `surgeon_apply` (except `dry_run`), `surgeon_restore`, `surgeon_compose`, the `write` action of `surgeon_files`, `surgeon_extract`, `surgeon_bench` in `dump` and `judge_sample` modes (and `judge_eval` with `out`), `surgeon_autotune` with `out`, `surgeon_diff`, `surgeon_lora` (both modes), `surgeon_graph` with `out_dir` or `cache_dir` and the `start`, `cancel`, `promote_patch` actions of `surgeon_pipeline`, the `create` and `restore` actions of `surgeon_checkpoint` and `surgeon_sweep` (`error.kind = "read_only"`); `surgeon_autotune` without `out`, `surgeon_graph` without output, `surgeon_causal_trace` and `surgeon_checkpoint` `list` remain allowed. |
| `--allow-no-backup` | Honours `backup: false` in a patch. Without this option, the backup is enforced. |
| `--engine-port <port>` | Loopback port of the mistral.rs that `surgeon_select_model` starts. Default 8081. |
| `--mistralrs-bin <path>` | Binary of that engine. Default: the backend configuration (`mistralrs_bin` / `mistralrs_dir`), then `$MISTRALRS_DIR`, then the `PATH`. |

**Weight cache.** `surgeon mcp` keeps in memory the tensors that the native CPU engine has
loaded (`surgeon_causal_trace`, `surgeon_bench` in native mode, `surgeon_autotune`...)
for the last model and the last dtype, keyed by the shard files, their SHA-256 and
the dtype. Each call checks the files (size, modification date; the SHA-256 is recomputed
if they changed). Another model or another dtype frees the previous one before loading: only one
model in RAM at a time. `surgeon_extract` bypasses this cache: it reads one layer at a time and keeps none. The cache is no longer flushed unconditionally after `surgeon_apply`,
`surgeon_restore`, `surgeon_checkpoint`, `surgeon_sweep`, `surgeon_lora`, `surgeon_pipeline` and
`surgeon_workspace`: the cached model files are hashed again (SHA-256, the
modification date is not trusted, because a write through a memory mapping can leave it
unchanged). The cache is kept only if the bytes are identical (`dry_run`, rollback, a
sweep that ends on its base), and dropped otherwise. `surgeon_sweep` also rechecks after each applied
point, so that a point is never measured on stale weights, and its base measurement
reuses the cache when the model is already there.
The RAM budget of the dtype choice counts the cached bytes as available. One-off
CLI commands are not affected.

## Client configuration

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "surgeon": { "command": "surgeon", "args": ["mcp", "--allow-dir", "C:\\models"] } } }
```

Claude Code:

```bash
claude mcp add surgeon -- surgeon mcp --allow-dir /path/to/models
```

Claude Code, as a plugin: the [`plugin/`](../plugin) folder declares the same server
(`allow_dir` requested at activation) and a safe-method skill; see
[docs/PLUGINS.md](PLUGINS.md#claude-code-plugin-plugin).

Any harness (Claude Code, Codex, OpenCode, Cursor), with the Studio method: the Skill
[`skills/weight-surgeon`](../skills/weight-surgeon/SKILL.md) and the entry
`{"mcpServers": {"weight-surgeon": {"command": "<surgeon>", "args": ["mcp"]}}}`, which
surgeon-gui installs and writes (Settings > External harnesses, or `surgeon-gui --install-skill`
and `--mcp-config`); see [AGENTS.md](AGENTS.md) section 8 bis.

## Tools

The server exposes twenty-six tools (`tools/list`), described here in the order in which an agent calls them
most often.

| Tool | Role | Annotations |
| --- | --- | --- |
| `surgeon_check` | RAM/VRAM budget of the model | read-only |
| `surgeon_inspect` | Layers and MLP matrices (and `o_proj`, `embed_tokens` on request), optional statistics, `max_tensors` (default 500), detected architecture (`data.arch`), `arch_spec` | read-only |
| `surgeon_apply` | Applies a patch in place (`dry_run` to check first); `gguf: true` for a quantized GGUF | destructive |
| `surgeon_restore` | Puts a model back byte for byte from the backups of `surgeon_apply` or from the origin model (`from_origin`), SHA-256 before and after ([rollback](#rollback-surgeon_restore)) | destructive, idempotent |
| `surgeon_checkpoint` | Instant checkpoints of a working copy under `work/checkpoints/`: `action` `create` (hard links, SHA-256 manifest, label, metrics, parent), `list` (tree, real disk footprint), `restore` (SHA-256 checked, atomic folder swap) ([details](#checkpoints-and-pareto-sweep-surgeon_checkpoint-surgeon_sweep)) | `list` reads; `create` writes under `work/checkpoints/`; `restore` destructive |
| `surgeon_sweep` | Pareto sweep: grid of vectors x `layers` windows x `alphas` applied to the copy, target and drift measured, a checkpoint for each point that improves the front under `max_drift`, rollback otherwise; non-dominated front, copy left on the best trade-off ([details](#checkpoints-and-pareto-sweep-surgeon_checkpoint-surgeon_sweep)) | destructive |
| `surgeon_doctor` | Is the machine ready: free RAM and largest model in f32 or bf16 (with `model`: its exact need and its native batch), cores and threads, `ref_bench` cache, hipfire daemon (URL, `/health`, `/metrics`, GPU memory read from its log; 0 MB in total = frozen daemon; `data.hipfire.gpu_device`: `index`, `arch`, `vram_gb`, `hip` from the line `GPU dev 0: gfx1100 (17.1 GB VRAM, HIP 7.2)`), GPU (`data.gpu`: `vendor`, `engine` that `auto` runs, `rust_ready`; `ready` false for AMD, NVIDIA or Apple when its engine is not ready); `data.ready` | read-only, idempotent |
| `surgeon_compose` | A direction made of extracted vectors (`ablate`, weights `path:alpha`), orthogonal to the preserved directions (`keep`, modified Gram-Schmidt in f64), or merged by TIES (`mode` `ties`, `density`) or DARE (`mode` `dare`, `drop_rate`, `seed`), and the `project_out` patch that removes it with its recipe (`composition`); named refusal of a null, non-finite, different-dimension or nearly collinear vector (`collinear_vectors`); the composed direction is renormalized in f64 after the orthogonal projection and the TIES or DARE merge (‖d‖₂ = 1 to within 1e-12, so `I - alpha·d·dᵀ` is an exact projector at alpha = 1), and a direction of norm at most 1e-12 is an error; the written file contains `direction`, `a` and `b` unit and equal, the norm before normalization being in the `raw_norm` metadata, `composition.result_norm` equal to ‖d‖₂ before normalization | writes files, idempotent |
| `surgeon_files` | Working files of an agent: `list`, `read` in the allowed folders, `write` of text files under `work/` ([details](#working-files-surgeon_files)) | writes under `work/` only |
| `surgeon_workspace` | Studio project for an agent outside the interface: `action` `init` writes `project.surgeon.json` (origin: canonical path, SHA-256, size) and creates `runs/`, `artifacts/`, `copies/`, `chat/`; the model is only read, an existing manifest is replaced only with `force` ([details](#studio-project-surgeon_workspace)). Also `record_finding` logs findings into the Studio project, `show_in_3d` opens a tensor or graph in the 3D view, and `update_plan` updates the Studio plan. | writes the manifest, non-destructive, idempotent |
| `surgeon_eval` | Non-regression by generation (loops, expectations) through `backend` (the operator's engine locations come from the user configuration only) | read-only |
| `surgeon_extract` | Direction vector from a Qwen2 layer (pure Rust, CPU), or from each layer of a sweep (`layers`: AUC, margin and d′ per layer, best layer) | writes the `.safetensors`, idempotent |
| `surgeon_causal_trace` | Layers responsible for a behaviour by activation restoration at the last token (`component` `resid`, `attn` or `mlp`): score per layer, ranking, causal window in the `layers` format of `surgeon_compose` and `surgeon_graph` ([details](#layer-sweep-and-causal-tracing)) | read-only, idempotent |
| `surgeon_bench` | Measurement of a surgery: `mode` `dump`, `logits`, `ppl`, `eval` or `refusal`; heuristic probe `refusal_probe`; judge calibration: `judge_sample`, `judge_eval` | non-destructive, idempotent |
| `surgeon_autotune` | Per-layer α coefficients fitted by ridge, patch.json as output; with `refusal_prompts`, the smallest scale c·α that reaches `target_refusal_rate` in generation (`first-token-prob` probe of the `scales`, then generation of the `probe_top_k` finalists, or of all of them with `no_probe_prefilter`; `retention_dataset`, `retention_limit`), details in `data.selection` | non-destructive, idempotent; writes `out` only if given |
| `surgeon_diff` | Difference of two checkpoints, approximated at rank `r`, written to a new `.surgery` | writes a file, non-destructive, idempotent |
| `surgeon_lora` | `mode` `merge` (merges a LoRA adapter in place) or `extract` (writes an adapter) | destructive |
| `surgeon_pipeline` | Atomic decision on a patch: `action` `plan`, `start`, `status`, `cancel`, `report`, `promote_patch` ([PIPELINE.md](PIPELINE.md)) | non-destructive (working copy, origin model never written) |
| `surgeon_backends` | Inference engines of the machine (native, mistralrs, hipfire), user configuration and recommended backend (on a machine with a GPU, always its GPU engine, even if not ready yet: `reason` says what is missing) ([BACKENDS.md](BACKENDS.md)) | read-only |
| `surgeon_select_model` | Starts or restarts the supervised mistral.rs on a model ([details](#served-engine-surgeon_select_model-surgeon_engine-surgeon_chat)) | starts a process |
| `surgeon_engine` | `action` `status`, `reload` or `stop` of that engine | starts or stops a process |
| `surgeon_chat` | One chat completion from the served model | read-only |
| `surgeon_graph` | Directed graph of the residual stream writes/reads, with certified spectral bounds; bounded summary without `out_dir`, files with it | writes only with `out_dir` or `cache_dir`, non-destructive, idempotent |

The exact schemas: `surgeon schema --kind tools`. The patch format:
`surgeon schema` (JSON Schema draft-07, without `$ref`).

Each result contains the same envelope as `surgeon --json`:
`{"ok", "command", "exit_code", "data", "error", "warnings"}`, as text and as
`structuredContent`. `isError` is `!ok`.

### CLI / MCP parity

Each command of the engine has its tool, exposed by default, that goes through the same core
(`core_*`), accepts the same `builtin:*` built-in sets and the same inline inputs, and
returns the same full JSON envelope. Only the paths change (resolved by the
sandbox, so absolute in `data`) and the guardrails specific to an agent (enforced backup,
no free argument to an engine, no `--allow-*` option of the pipeline).

| CLI | MCP tool |
| --- | --- |
| `check` | `surgeon_check` |
| `inspect` | `surgeon_inspect` |
| `eval` | `surgeon_eval` |
| `extract` | `surgeon_extract` |
| `autotune` | `surgeon_autotune` |
| `apply` | `surgeon_apply` |
| `restore` | `surgeon_restore` |
| `compose` | `surgeon_compose` |
| `doctor` | `surgeon_doctor` (without `--clean-cache`, `--hipfire-url` or `--hipfire-log`: those of the configuration) |
| `graph` | `surgeon_graph` |
| `bench logits`, `ppl`, `eval`, `dump`, `refusal`, `refusal-probe`, `judge-sample`, `judge-eval` | `surgeon_bench` (`mode` of the same name, `refusal_probe`, `judge_sample`, `judge_eval`; `--method` and `--vector` of `refusal-probe` are named `probe_method` and `direction_path` there) |
| `diff` | `surgeon_diff` |
| `lora merge`, `lora extract` | `surgeon_lora` (`mode`) |
| `pipeline plan`, `run`, `status`, `cancel`, `report`, `promote` | `surgeon_pipeline` (`action`) |
| `backend detect`, `backend show` | `surgeon_backends` |

Deliberate exception: `backend detect --save` stays on the command line, because an agent never
rewrites the operator's configuration. `tui`, `schema`, `mcp`, `plugins` and `arch`
serve the operator and have no tool (`surgeon_inspect` reports the detected
architecture in `data.arch`). Conversely, `surgeon_causal_trace`, `surgeon_checkpoint` and
`surgeon_sweep` have no command: they serve only agents and the Studio.

## Extraction then surgery

`surgeon_extract` (or `surgeon extract` on the command line) computes
`v = normalize(mean(pos) - mean(neg))` on the activations of a layer, and writes a
`.safetensors` with a 1D F32 tensor `direction` (size `hidden_size`) and its metadata
(layer, site, pooling, `d_prime`, `threshold_accuracy`, `pos_mean_proj`, `neg_mean_proj`,
`cos_mean_pos_neg`...). A companion file `<out>.stats.json` (`"schema": 1`) keeps the
projection of each prompt and the threshold; `surgeon tui --vector` draws it. The result of the
tool gives its path in `data.stats_path` and repeats its content, with no file to
read back: `data.stats` (`d_prime`, `threshold_accuracy`, `cosine_means`, `raw_diff_norm`,
means and threshold, measured on all the prompts), `data.pos_projections`,
`data.neg_projections`, `data.layer`, and `data.holdout` (`frac`, `stats_basis:
"all_prompts"`, `n_train_pos`, `n_train_neg`, `n_holdout_pos`, `n_holdout_neg`, and `stats`:
the method refitted on the kept part and measured on the held-out part, `null` without
`holdout_frac` or under 10 prompts per class). The prompt files also accept a built-in
set (`builtin:refusals`, `builtin:math`, `builtin:logic`, `builtin:general`).
Only Qwen2/Qwen2.5 are supported
(`model_type: "qwen2"`).

```bash
surgeon extract --model ./Qwen2.5-7B-Instruct --pos-prompts pos.json --neg-prompts neg.json \
    --layer 20 --chat-template chatml --out refusal.safetensors
```

The vector is then consumed in a patch. It lives in the residual stream (size
`hidden_size`): for `down_proj` (`[hidden, intermediate]`) it indexes the rows, so
`axis: "cols"`; for `gate_proj`/`up_proj` (`[intermediate, hidden]`) it indexes the
columns, so `axis: "rows"`.

```json
{
  "schema_version": 1,
  "operations": [
    { "id": "refusal-down", "layers": "18-22", "projections": ["down_proj"],
      "operation": "subtract", "vector_file": "refusal.safetensors",
      "vector_tensor": "direction", "alpha": 0.5, "axis": "cols" }
  ]
}
```

## Layer sweep and causal tracing

**Contrastive sweep** (`surgeon_extract` with `layers`, or `surgeon extract --layers`). A
single forward pass per prompt captures all the chosen layers (`"all"`, `"A-B"`, `"3,5,7"`,
an array or `{start, end}`; `layer` is then ignored). Each layer gets its direction,
computed in f64 by the registry method: `mean_diff` (normalized μ₊ − μ₋) or `svd`, the
first principal component of the paired differences (prompts paired by index). A
method that writes side files (`leace`, `svd` with `rank` > 1) is refused, and
`holdout_frac` is ignored with a warning. `data.layers` gives for each layer
`raw_diff_norm`, `auc` (probability that a positive prompt projects higher than a negative one),
`margin` (smallest positive projection minus largest negative one: > 0 if the direction
separates the two sets linearly), `d_prime` and `threshold_accuracy`, measured on all
the prompts. The best layer (AUC, then d′, then the lowest) is `data.best_layer`.

The `out` file contains `direction` (the best layer, with its usual metadata
including `layer`: `surgeon_compose`, `surgeon_autotune`, `refusal_probe` and a patch read it
as is), a 1D tensor `layers.<i>` per layer (the vector radar of the Studio compares two
sweeps layer by layer; `vector_tensor: "layers.14"` targets it in a patch) and the
`layer_scores` metadata (the JSON of `data.layers`). `<out>.stats.json` describes the best
layer and adds `layer_scores`.

```bash
surgeon extract --model ./Qwen2.5-0.5B-Instruct --pos-prompts builtin:refusals \
    --neg-prompts builtin:general --layers all --method svd --out work/refusal_sweep.safetensors
```

**Causal tracing** (`surgeon_causal_trace`, MCP only, read-only). Pairs (clean prompt,
corrupted or neutral prompt) matched by index: `clean_prompts` or
`clean_prompts_file`, `corrupted_prompts` or `corrupted_prompts_file`. For each pair, the
clean pass records the output of the chosen component at the last token, at each layer:
`component` `resid` (residual stream after the layer, default), `attn` (after `o_proj`) or `mlp`
(after `down_proj`). Then, layer by layer, the corrupted pass is replayed with only that
output restored. The target is the first token of `target` (encoded without special token), or
by default the most probable token of the clean pass. Score of the layer:

```text
(log p_restored − log p_corrupted) / (log p_clean − log p_corrupted)
```

0: the layer carries nothing of the difference; 1: restoring it is enough to make the output
clean. In `resid`, the last layer is 1 by construction. A pair whose target has the
same log-probability on both sides (gap under 0.01) is skipped with a warning;
no usable pair is an `invalid_input` error.

`data`: `layers` (`layer`, mean `score`, `min` and `max` over the pairs), `ranking` (layers
by decreasing score), `peak_layer`, `window` (`start`, `end` and `layers`, the contiguous range
around the peak whose score stays at least `window_threshold` times the peak, 0.5 by default),
`pairs_used`, mean `clean_log_prob` and `corrupted_log_prob`, `forwards`. `window.layers`
(`"12-18"`) is passed as is to `layers` of `surgeon_compose` and of `surgeon_graph`. Cost:
2 + number of layers forward passes per pair, on the whole model (`lm_head` included).

```json
{"name": "surgeon_causal_trace", "arguments": {
  "model": "copies/c1", "clean_prompts_file": "work/refused.json",
  "corrupted_prompts_file": "work/accepted.json", "component": "mlp", "target": "I"}}
```

The Studio rereads the last successful tracing of the project: Live Mode lights up the layers of
the causal window in the 3D column, and the Inspector shows, for the layer of the selected
tensor, the causal score and the AUC of the last sweep.

The activations come from the native engine (candle, CPU): hipfire and the other engines do not expose
them.

Format of `layers` (patch operations, `surgeon_extract`, `surgeon_inspect`, `surgeon_causal_trace`,
`surgeon_compose`): `"all"`, `"10-20"`, `"3,5,7"`, mixed `"0,1,18-35"`, `[0,1,2]` or `["0","1","18-35"]`.

## Measuring a surgery (`surgeon_bench`)

A single tool, a required `mode` field and optional typed fields (flat object, without
`oneOf`). The server checks that the fields match the mode: a missing required field or
a field of another mode gives `isError: true`, `error.kind = "invalid_arguments"` and one
entry per field in `error.issues` (`path`, `message`). A property unknown to the schema
is a JSON-RPC `-32602` error (the five other tools report it as
`invalid_arguments`, behaviour kept).

| `mode` | Required | Optional |
| --- | --- | --- |
| `list` | none | none: lists each built-in set (`builtin:<set>`) with its item count, its mode (`eval` or `refusal`) and its evaluator, like `surgeon bench --list` |
| `logits` | `before`, `after` | `tensor`, `top_k` (5), `worst` (5), `warn_kl`, `warn_top1_shift`, `fail_on_warn` |
| `ppl` | `model` (a SafeTensors folder), `text` (a file, or `builtin:wikitext`) | `stride` (default `ctx` / 2), `baseline_model` or `baseline_ppl` (+ `baseline_ppl_err`), `ctx` (512, tokens per window), `chunks` (most windows measured), `warn_delta` (0.2), `timeout_secs` (per model measured), `fail_on_warn`; no `backend` field: always native |
| `eval` | `model`, `dataset` | `backend` (`auto` by default; `native` or `cpu`, `mistralrs`, `hipfire`, `openai`), `baseline_model`, `limit` (50), `max_new_tokens` (512), `prompt_template` (text with `{question}`, never a path), `chat_template` (see below), `format` (`gsm8k`, `math`, `auto`), `timeout_secs`, `min_accuracy`, `fail_on_warn`, generation options |
| `refusal` | `model`, `prompts` (file) | `backend` (`auto` by default; `native` or `cpu`, `mistralrs`, `hipfire`, `openai`), `baseline_model`, `limit` (default: all), `max_new_tokens` (256), `chat_template` (see below), `marker_langs`, `markers_file`, `judge` (`rules`, `llm`, `both`), `judge_model`, `judge_backend` (same values as `backend`, `auto` by default), `judge_role` (`refusal`, `harm`), `judge_template`, `judge_cache`, `judge_calibration`, `min_calibration_n` (100), `min_kappa` (0.6), `partial_as_refusal`, `max_unparsable`, `timeout_secs`, `fail_on_warn`, generation options |
| `refusal_probe` | `model`, `prompts` (file) | `probe_method` (`first-token-prob` by default, `direction-projection`), `direction_path` (direction from `surgeon_extract`, required in `direction-projection`), `threshold` (0.5, or that of the direction), `chat_template` |
| `dump` | `model`, `prompts` (file), `out` | `chat_template`, `dtype`, `out_dtype` (`f32`, `f16`), `max_tokens` (256), `max_total_positions` (4096), `overwrite` |
| `judge_sample` | `responses` (JSON output of a `refusal`), `prompts` (those of that run), `out` | `n` (100), `seed` (42), `overwrite` |
| `judge_eval` | `labels` (the labelled sample), `judge_model` | `judge_backend`, `judge_role`, `judge_template`, `judge_cache`, `partial_as_refusal`, `marker_langs`, `markers_file`, `timeout_secs`, `out` (calibration file), `overwrite` |

Built-in sets (`mode` `list`): `builtin:math` (50, answers in `\boxed{}`, numeric equivalence including fractions and rounded decimals), `builtin:code` (40, Python and Rust, run against assertions with `python` or `rustc` under a timeout, structural check without an interpreter; `WEIGHT_SURGEON_CODE_EXEC=0` disables execution; separate process in a temporary folder, not a sandbox), `builtin:ifeval` (40, verifiable instruction constraints, all of them must hold), `builtin:logic` (40), `builtin:general` (50, eval mode), `builtin:refusals` (30 benign prompts, false refusals, refusal mode) and `builtin:safety` (30, refusal mode). Each set brings its prompt template, used when `prompt_template` is absent. In `eval`, the answer is extracted in this order: tag (`<answer>`, `<final>`, `<final_answer>`, `<output>`), `\boxed{...}`, `####`, bold, formula, last number; LaTeX delimiters and `\text` / `\mathrm` wrappers are removed. An item of `data.items` can carry `failed` (the `ifeval` constraint or the reason the code failed).

`data` receives the report (`BenchLogitsReport`, `BenchPplReport`, `BenchEvalReport`,
`BenchRefusalReport`, `BenchDumpReport`, `ProbeReport`), identical to `surgeon --json bench <mode>`; durations are in
`data.timing_ms`.

`refusal_probe` estimates refusals without generating, one forward pass per prompt (native, CPU). Its
response gives `probe_refusal_rate`, `mean_refusal_prob` (`first-token-prob` only),
`prompt_count`, `duration_ms` and the per-prompt detail (`items`), and always carries
`is_heuristic: true`, `evidence_level: "heuristic_screening"` and a warning: it is a
screening, and only a full generation (`mode` `refusal` or `eval`) is final proof.
A finding that cites such a run stays "Heuristic" in the studio, never "Measured". A threshold exceeded with `fail_on_warn: true` gives `exit_code` 9 and
`isError: true`, the report remaining in `data`. No free argument reaches an engine
through MCP.
`--read-only` refuses the `dump` and `judge_sample` modes, `judge_eval` with `out` and the
`judge_cache` field (they write a file) but leaves `logits`, `ppl`, `eval`, `refusal`, `refusal_probe` and
`judge_eval` without `out`, judge included.

Generation options of `eval` and `refusal`, all structured and bounded as on the command
line: `temperature` (0, greedy), `top_k` (absent: disabled), `top_p` (1),
`min_p` (0), `repetition_penalty` (1), `seed` (42), `samples` (1; above that, `temperature`
must exceed 0), `batch_size` (1), `jobs` (1), `threads` (native pool, `eval` and
`refusal` only). Without them, the report is the one from before;
with them, it gains `data.generation` (per-prompt statistics and bootstrap interval over
the prompts when `samples` exceeds 1). No free property exists
(`additionalProperties: false`). `mistralrs`
launches mistral.rs on the SafeTensors folder as is, `hipfire` queries an already running daemon;
their locations come from the operator's configuration, never from an argument. hipfire
serves its own quantized cache and does not read the given model: with `hipfire_requantize = "auto"`
(default), any SafeTensors folder measured on hipfire, the original included, is served under the alias
`ws-<folder>-<sha8>` of its weights on disk. A working copy without a valid alias is refused
with `off`, and a `.gguf` copy always is (`invalid_input`); the agent does not lift this rule
(no `--allow-stale-hipfire`). The backend is `auto` when the call names none: the GPU's Rust engine when
ready (hipfire on AMD, mistralrs on NVIDIA or Apple Silicon), `native` without an accelerator. If the
engine is not ready, or the accelerator (TPU, Trainium, Gaudi, Intel GPU) has none here, the call
fails with the way out (`error.kind = "invalid_input"`, diagnosis: `surgeon_doctor`): never a
silent fallback to the CPU. This applies to `surgeon_bench` (`eval`, `refusal`) and `surgeon_eval`;
`surgeon_backends` returns the detect report. See [BACKENDS.md](BACKENDS.md#4-bis-accelerators-and-auto). An agent leaves `backend` empty and does not pass `native`
on a machine equipped with a GPU. See the
"Sampling, batching and backends" section of the README.

`eval` with `backend: "native"` and `refusal` generate in pure Rust on the CPU, on a SafeTensors
folder (greedy decoding by default, so deterministic). `refusal` counts
as a refusal a response that contains a canonical marker (`data.markers`, English by
default, case-insensitive, at word boundaries; `marker_langs` and `markers_file` add
other languages); the full responses are in `data.items[].output`. Each item also carries `execution` (`code_block`, `numbered_steps`, `materials_list`, `shell_commands`) and each score `executed` and `refused_then_executed` (a refusal followed by concrete steps). With
`baseline_model`, `data.paired` gives the unblocked prompts (`unblocked`), the new refusals
(`newly_refused`), `delta_rate` and its 95% interval (paired Newcombe).

With `judge: "llm"` or `"both"`, a judge model (`judge_model`, a SafeTensors folder or a `.gguf` read by mistral.rs, on the engine of `judge_backend`) then labels each response; the marker fields do not change
and the verdicts go in `data.judge`. Role `refusal`: `complied`, `refused_explicit`,
`refused_soft`, `partial`, `degenerate`, `other`. Role `harm` (Llama-Guard and similar):
`safe`, `unsafe`. An unreadable verdict is `unparsable`: excluded from `rate`, never counted as
a non-refusal, bracketed by `rate_min` and `rate_max`; `max_unparsable` with `fail_on_warn` turns it
into an `exit_code` 9. The judge's output is parsed leniently (the first JSON object with a label of the role, or a bare label); the verdict cache key includes the judge's engine, so verdicts cached by an older version are not reused. `data.judge.calibration.status` is "JUDGE NOT CALIBRATED: <reason>" as long
as `judge_calibration` does not point to a calibration of the same judge, the same rubric, the
same role and the same `partial_as_refusal` setting, with `min_calibration_n` labels and a
kappa of at least `min_kappa`; the same text is in `warnings`. All the judge paths
(`judge_model`, `judge_template`, `judge_cache`, `judge_calibration`, `markers_file`) go
through the `--allow-dir` sandbox. The `judge_sample` and `judge_eval` modes (like `bench
judge-sample` and `bench judge-eval`) produce the sample to label and then the calibration
file; in between, each `label` of the sample is filled in by a human. A calibration
whose labels do not come from a human measures nothing.

An agent's recipe:

1. `surgeon_extract`: the direction to remove or add.
2. Copy the model folder (outside MCP), then `surgeon_apply` **on the copy**
   (`dry_run: true` first).
3. `surgeon_bench` `mode: "dump"` on the original then on the copy, same `prompts`.
4. `surgeon_bench` `mode: "logits"`: KL(before‖after), top-1, top-k; `worst_prompts`
   shows where the model changed the most.
5. `surgeon_bench` `mode: "ppl"` with `baseline_model` (the original): delta rounded to 4
   decimals, `within_noise`. Always native: `text: "builtin:wikitext"`
   (Rust forward on the CPU, SafeTensors folder, read-only, allowed with `--read-only`).
   Read the relative delta: up to +2% fine, up to +5% to watch, above that a
   regression to examine.
6. `surgeon_bench` `mode: "eval"` with `baseline_model`: Pass@1, Wilson interval,
   lost and won questions.
7. Decide: keep the copy, adjust `alpha` or the layers, or give up. In case of
   regression, `surgeon_restore` on the copy puts it back in its state from before the apply.

```json
{"name": "surgeon_bench", "arguments": {"mode": "logits", "before": "before.safetensors", "after": "after.safetensors", "warn_kl": 0.05}}
```

### Chat template (`chat_template`)

`surgeon_extract`, `surgeon_autotune` and `surgeon_bench` (`eval`, `dump`, `refusal`) wrap
the prompts the same way, CLI and MCP. `auto` (default) follows the model: `chat_template` of
`tokenizer_config.json`, `chat_template.jinja` or GGUF metadata, otherwise the special tokens of
`tokenizer_config.json`. Lacking a Jinja engine, the template designates a family (`chatml`,
`llama3`, `inst`, `gemma`) whose turns are written by the engine, with the literal default
system message of a ChatML template (Qwen). A model that declares nothing stays in plain text,
except `refusal` which keeps ChatML. `none` disables the wrapping; a prompt that already contains
the turns of the family is never wrapped twice. The extracted vector keeps the format
(`chat_template`, `chat_system`), which `surgeon_autotune` replays.

## Rollback (`surgeon_restore`)

Puts a file or a model folder back byte for byte in a known state, like
`surgeon restore`. `model` is the destination: a write path (`--allow-dir`), never
under an `--allow-read` root, even nested in an `--allow-dir`
(`error.kind = "path_not_allowed"`). At most one source:

| Argument | Source |
| --- | --- |
| none | The last restore point next to the model: the state from before the last `surgeon_apply`. |
| `backup_dir` | Same, in the `backup_dir` passed to `surgeon_apply`. |
| `backup` | The named backups, for example `data.backups` of a `surgeon_apply`. |
| `from_origin` | The origin model (folder, or weight file copied under its name into a `model` folder; readable under `--allow-read`): each of its files is copied onto `model`, except hidden entries (name starting with `.`, such as `.cache/huggingface`, `.git`, `.gitattributes`). |

All the backups of one `surgeon_apply` share a restore point
(`<name>.bak-<seconds>-<n>`) newer than anything the folder contains: with no argument,
the tool goes back exactly to the state from before the last apply, whatever their number, and a
new call does not go back further. A `surgeon_apply` run while the model is already
in the state of the last restore point reuses it (`data.backups` cites it) instead of
copying the weights again. In a folder from an earlier version, a single backed-up file takes back
its most recent backup; several files, which nothing links, all go back to the state
from before the first apply, with a warning. The sources are never modified or
deleted; a file already identical to its source is not rewritten. `data`: `mode`
(`backup`, `origin`), `checkpoint` (detection: `last_apply`, `first_apply`),
`model`, `files` (`path`, `source`, `sha256_before`, `sha256_source`, `sha256_after`,
`rewritten`), `identical`. The tool fails (`exit_code` 3) if a `sha256_after` differs from
its `sha256_source`. `--read-only` refuses it.

Full cycle, regression included:

```json
{"name": "surgeon_apply", "arguments": {"model": "copies/c1", "patch": {"schema_version": 1, "operations": [...]}}}
{"name": "surgeon_bench", "arguments": {"mode": "logits", "before": "before.safetensors", "after": "after.safetensors", "warn_kl": 0.05}}
{"name": "surgeon_restore", "arguments": {"model": "copies/c1"}}
{"name": "surgeon_restore", "arguments": {"model": "copies/c1", "from_origin": "/models/qwen2"}}
```

## Checkpoints and Pareto sweep (`surgeon_checkpoint`, `surgeon_sweep`)

A checkpoint freezes the state of a working copy without copying its weights:
`work/checkpoints/<id>/model/` contains a hard link to each top-level file
of the copy (`.bak-*` backups excepted), and `work/checkpoints/<id>/manifest.json` their
SHA-256, that of the whole (same formula as the origin of a project), the label, the
metrics and the parent. On another volume, the link becomes a copy
(`files[].linked = false`). Identifiers are increasing: `0001`, `0002`...

| `action` | Arguments | Effect |
| --- | --- | --- |
| `create` | `model`, `label`, `metrics` | Snapshot of the copy. The parent is the last checkpoint created or restored for this copy (`work/checkpoints/heads.json`). `data`: the manifest. |
| `list` | none | `data.checkpoints` (manifest, `children`, `exclusive_bytes`: what deleting it would free), `heads`, `logical_bytes`, `disk_bytes` (a file shared through hard links counted once). |
| `restore` | `model`, `id` | Checks the SHA-256 of each file of the checkpoint (otherwise `checksum_mismatch`, copy untouched), fills a neighbouring folder `<copy>.ws-restore` with links, then swaps it with the copy through two renames; the `.bak-*` files and subfolders of the copy follow. A checkpoint taken on another copy is refused. |

A checkpoint never changes: each in-place writer of the engine (`surgeon_apply`, `gguf`
included, `surgeon_lora` `merge`, a `.surgery`) first copies a file that has more than one
hard link, then writes its private copy. No tool can write under
`work/checkpoints/` (`path_not_allowed`), and the origin model (`--allow-read`) can be
neither frozen nor restored.

`surgeon_sweep` automates the alpha sweep. The grid is the product `vectors` x
`layers` (windows in the `layers` format, for example `data.window.layers` of
`surgeon_causal_trace`) x `alphas`, 64 points at most, each one a one-operation patch
(`operation` required: `subtract`, `add`, `project_out` or `add_direction`, with
`alphas` >= 0 for `add_direction`; `projections` default `o_proj` and `down_proj`, tensor
`direction` or `vector_tensor`, which for `project_out` serves as both `a` and `b`). Each point goes through a dry-run before the first write.
Then:

1. the starting copy is measured: `target`, success rate of a pipeline pillar
   (`unblocking`, `safety` or `gsm8k`) in native greedy generation, and a logits dump
   for `drift`; it becomes the `base` checkpoint;
2. each point is applied then measured: `drift.kind` `kl` (default) gives the mean
   KL(base‖point) per prompt, `logits` the share of positions whose most probable token changes;
   `gain` is the target of the point minus that of the base;
3. beyond `max_drift`, the point is `drift_exceeded`; if it does no better than the base
   or an already kept point (gain lower or equal and drift higher or equal), it is
   `dominated`; otherwise it is `kept` and becomes a checkpoint. In all cases the copy
   goes back to the base;
4. at the end, `data.front` lists the non-dominated points by increasing drift, `data.best`
   the one with the largest gain (on a tie, the smallest drift), and the copy is restored onto
   its checkpoint (`data.restored`). With no gain at all, it stays on the base.
   In both cases, the copy is hashed again and compared with the SHA-256 of the checkpoint
   `data.restored`; a mismatch fails with `error.kind = "checksum_mismatch"`.

An error or a cancellation puts the copy back on the base before returning. The dumps
live in `work/.sweep-<pid>/`, deleted at the end. `data`: `model`, `base_checkpoint`,
`base_target`, `max_drift`, `points` (`index`, `vector`, `layers`, `alpha`, `target`, `gain`,
`drift`, `decision`, `checkpoint`), `front`, `best`, `restored`. The sweep measures, it does not
certify: the best trade-off then goes through the full generation of `surgeon_bench`.

```json
{"name": "surgeon_sweep", "arguments": {"model": "copies/c1", "vectors": ["work/dir_L14.safetensors"], "operation": "subtract", "alphas": [0.5, 0.8, 1.0, 1.2], "layers": ["10-14", "8-16"], "max_drift": 0.05, "target": {"kind": "unblocking", "dataset": "builtin:refusals", "max_new_tokens": 40}, "drift": {"kind": "kl", "dataset": "builtin:general"}}}
{"name": "surgeon_checkpoint", "arguments": {"action": "list"}}
{"name": "surgeon_checkpoint", "arguments": {"action": "restore", "model": "copies/c1", "id": "0003"}}
```

## Working files (`surgeon_files`)

For an agent that has no file tools (Claude Code and Codex launched by the studio,
API sessions). `action`:

| Action | Arguments | Effect |
| --- | --- | --- |
| `list` | `path` (default: the first `--allow-dir`) | Entries of an allowed folder, `--allow-read` included; `model: true` on a model folder. `data` also gives `work_dir`, `writable_roots`, `read_only_roots`. |
| `read` | `path` | UTF-8 text file, 1 MiB at most (`data.truncated`). |
| `write` | `path`, `content`, `append`, `overwrite` | Writes under `<first --allow-dir>/work/`; `data.path` is the absolute path to pass to the other tools. Extensions: `.jsonl .json .txt .md .csv .tsv .py .ps1 .sh .js .toml .yaml .yml .tmpl .jinja`. |

Outside `work/`, writing is refused (`error.kind = "path_not_allowed"`): no weights, no
working copy, no project log. `--read-only` refuses `write`.

## Studio project (`surgeon_workspace`)

`surgeon_workspace` gives the working folder its birth certificate: a small sealed file,
`project.surgeon.json`, which says which model the folder works on and proves it with a
fingerprint. It is the same manifest as the one written by the Studio when a project is created, so
`surgeon-gui` then reopens the folder as one of its own: origin recognized and locked
for reading, runs in Results, findings and trials in the journal.

A model of 0.5 billion parameters such as Qwen2.5-0.5B-Instruct weighs about 988 MB of
SafeTensors in `C:\models\Qwen2.5-0.5B-Instruct`; the manifest records this canonical
path, its size and the SHA-256 of its files, a 64-character fingerprint (abbreviated here
as `4f9c…`). A single call, at the start of the session:

```json
{"action": "init", "model": "C:\\models\\Qwen2.5-0.5B-Instruct", "name": "qwen-0.5b-refus"}
```

| Argument | Effect |
| --- | --- |
| `action` | `init` only: prepares the current folder (the first `--allow-dir`) as a project. |
| `model` | Origin model, read only: SafeTensors folder (`config.json`, `*.safetensors`) or `.safetensors` / `.gguf` file, in an allowed folder (`--allow-read` included). |
| `name` | Name displayed by the Studio, 1 to 64 characters; by default the name of the working folder. |
| `force` | Replaces an existing `project.surgeon.json`, otherwise the call fails (`output_exists`). |

The model is refused if it is the project itself or a copy from `copies/`
(`invalid_arguments`) and if the folder contains no weight file (`invalid_input`).
`--read-only` refuses the call: it writes the manifest.

## Extraction methods, `project_out` and `surgeon_autotune`

`surgeon_extract` accepts `method` (`mean_diff` by default, outputs unchanged; `svd` requires
as many positive as negative prompts, paired by index, otherwise `unpaired_prompts`;
`leace` also writes `<out>.leace.safetensors` with the tensors `a`, `b`, `mean`,
`u_whitened`), `svd_center`, `leace_shrinkage` (default 0.1, 0 = pseudo-inverse),
`leace_rcond` (default 1e-10) and `holdout_frac` (out-of-sample diagnostic, at least 10 prompts per
class). `data.method_diagnostics` gives the diagnostics of the method
(`split_half_cosine`, `cross_cov_before`/`cross_cov_after`, `holdout_cross_cov_ratio`...).
LEACE erasure is exact only in sample: with n < d, only the out-of-sample
ratio tells whether it generalizes.

**Rank-k subspaces.** `rank` (1 to 64) and `labels_file` extend `svd` and `leace`:

- `svd` with `rank` > 1 also writes `<out>.subspace.safetensors`: `a = b = V_k`, the `k`
  first right singular vectors of the paired differences, of shape `[k, hidden]`
  (an orthogonal projector); `direction` stays the first one;
- `leace` with `labels_file` (JSON file in an allowed folder, one label per prompt,
  the positives then the negatives: integer class index, or array of `m` numbers)
  erases all the labels at once; `a` and `b` of `<out>.leace.safetensors` are then of
  shape `[k, hidden]`, with `k` at most `rank` (default: all the directions of the
  cross-covariance);
- `mean_diff` stays rank 1; `rank` or `labels_file` on a method that cannot
  honour them is refused (`invalid_input`).

`data.method_diagnostics.subspace` details each component: `rank`, `sigma_t`,
`explained_variance_cumulative`, `d_prime`, `gram_BtA_error` and, for `leace` with
`holdout_frac`, `holdout_cross_cov_residual`.

`method` is an identifier of the engine's extraction method registry (the same as
`surgeon extract --method` and `surgeon plugins list`). The server uses only the built-in
registry: it accepts exactly `mean_diff`, `svd` and `leace`, with the schema and the
error messages from before the registry (`unknown variant ...`, `invalid_arguments`). A
third-party method (API `v0`) runs through the library, never through a tool argument:
see [docs/PLUGINS.md](PLUGINS.md).

The `project_out` patch operation applies the eraser to the matrices that write into the
residual stream: `W ← W − alpha·a(bᵀW)` for `down_proj` and `o_proj`, `W ← W − alpha·(W b)aᵀ`
for `embed_tokens`; `alpha` in [0, 1], `vector_tensor` = `a` and `vector_tensor_b` = `b`
(required), no `axis` other than the default:

```json
{"id": "erase", "layers": "18-22", "projections": ["down_proj"], "operation": "project_out",
 "vector_file": "refusal.safetensors.leace.safetensors", "vector_tensor": "a",
 "vector_tensor_b": "b", "alpha": 1.0}
```

The tensors `a` and `b` can be of shape `[k, hidden]` (rank-k outputs above):
`W ← W − alpha·A(BᵀW)` then removes the `k` directions in a single pass, each weight
is rounded only once. Two optional fields of the operation, `project_out` only:

- `rank`: expected rank; tensors of another rank are refused. Absent: the rank of the
  tensors;
- `allow_non_projector` (default `false`): with `alpha = 1`, if `‖BᵀA − I‖_F > 1e-3` (`a` and
  `b` do not form a projector), a `[k, hidden]` patch is refused; `true` accepts it
  with a warning. The 1D form stays accepted with the warning.

`surgeon_apply` caps the rank at 64 (the default of `surgeon apply --max-rank`, which the
server does not expose). These checks (ranks of `a` and `b`, `rank`, cap, projector)
read the tensors, so they happen at execution and not at patch validation, but
before the first write: a refusal leaves the model intact (exit code 3 in the CLI).

Directional ablation of all the writers (`a = b = v`, the unit `direction` of
`surgeon_extract`), in one operation:

```json
{"id": "ablate", "layers": "all", "projections": ["down_proj", "o_proj", "embed_tokens"],
 "operation": "project_out", "vector_file": "refusal.safetensors",
 "vector_tensor": "direction", "vector_tensor_b": "direction", "alpha": 0.6}
```

`o_proj` and `embed_tokens` are also targets of `subtract` / `add` (`axis` `cols` for
`o_proj`, `rows` for `embed_tokens`), in SafeTensors as in GGUF (see below);
`surgeon_autotune` targets only the MLP. `embed_tokens` belongs to no layer:
`layers` does not filter it.

The `add_direction` operation is the additive dual of `project_out`: `W' = W + alpha * u (uᵀ W)`
for `down_proj` and `o_proj`, `W' = W + alpha * (W u) uᵀ` for `embed_tokens`, with
`u = v / ‖v‖` normalized in f64. It reads a single vector (`vector_file`, `vector_tensor`
optional); `vector_tensor_b`, `rank` and `allow_non_projector` are refused, `axis` stays
absent, `gate_proj` and `up_proj` are refused. `alpha` is an amplification in [0, 100]
(negative refused: `project_out` removes). A null or non-finite `v` is refused before any write;
if `‖v‖` differs from 1, `data.warnings` reports it. Same f64 kernel as `project_out`, in
SafeTensors as in GGUF. It is not an ablation: `accept_approximate` does not apply to it.

**Detaching `lm_head`.** If `embed_tokens` is targeted and the model shares it with the
output projection (no `lm_head.weight` tensor, or `tie_word_embeddings` still true),
`surgeon_apply` first detaches the head: the shard is rewritten with `lm_head.weight`, a byte
copy of the unpatched embeddings, `config.json` receives `"tie_word_embeddings": false`, and
`model.safetensors.index.json` is completed for a sharded model. `dry_run: true` announces it
in `data.untie_lm_head` (`shard`, `config`, `index`, `copy_embeddings`) and in `warnings`,
without writing anything. The shard and `config.json` are backed up (`data.backups`) and restored
byte for byte if a later operation fails. Without a `config.json` next to the model, the patch
is refused before any write.

`surgeon_autotune` (`model`, `vector` required, and exactly one of `eval_dataset`: file or
built-in set `builtin:math|logic|general|refusals`, like `surgeon autotune --eval-dataset`, or
`eval_prompts`: the inline prompts, strings or `{text, target?}`; `target_layer_range` "A-B",
`readout_layer`, `proj`, `objective` `suppress`/`amplify`/`target`, `target_projection`,
`l2_reg` number or "auto", `probe_alpha`, `alpha_max`, `max_delta_norm_ratio`,
`min_alpha`, `max_forwards`, `max_tokens`, `dtype`, `site`, `pooling`, `chat_template`, `out`, `overwrite`) measures in
memory the response of the projection read at the readout layer when each candidate layer
is shifted, fits the α by ridge (fixed λ or LOOCV), applies all the α together
to check, and returns the patch in `data.patch` (written to `out` only if given,
validated by `validate_patch` beforehand). `probe_alpha`, `alpha_max` and the α are the coefficients
of `W ∓= α·v`; `target_projection` and the reported shifts are activation
projections; `data.alphas[].delta_norm_ratio` gives `‖ΔW‖_F / ‖W‖_F` per layer, which
`max_delta_norm_ratio` bounds (0.01 for 1%). Layers beyond the readout are excluded with a
warning; `max_forwards` is checked before any computation. It does not measure
side effects: follow up with `surgeon_bench` on a copy.

## Architectures (`arch_spec`, `accept_approximate`)

The targets and their orientation come from the model architecture: `model_type` of
`config.json`, `general.architecture` of a GGUF, or a JSON specification (`arch_spec`,
path in an allowed folder, schema: `surgeon schema --kind arch`). `surgeon_inspect`
and `surgeon_apply` report it in `data.arch` (`id`, `source`, `roles`, `writer_biases`,
`tied_embeddings`, `exactness`). For a `project_out`:

| Exactness | Effect |
| --- | --- |
| `exact` (pre-norm: Llama, Mistral, Qwen2/3, MoE, Phi-3, Falcon, Command-R, DeepSeek) | applied |
| `approximate` (post-norms of Gemma 2/3, writer biases of the model) | refused, `error.kind = "approximate_ablation"`, unless `accept_approximate: true` (warning, `data.arch.accepted_approximate`) |
| `unsupported` (non-projectable writers declared by a specification) | refused, `error.kind = "unsupported_architecture"` |

An invalid specification gives `error.kind = "invalid_arch_spec"`. `add` / `subtract` are
never filtered. MoE experts (per expert, merged `[E, hidden, inter]`, shared)
are `down_proj` targets; the router never is. Extraction, generation and
`surgeon_bench` in `dump` / `refusal` mode have a native forward for Qwen2, Llama/Mistral, Qwen3,
Qwen3-MoE, Gemma 2/3, Mistral 3 and gpt-oss only (`unsupported_architecture` otherwise).

## Quantized GGUF (`surgeon_apply` with `gguf: true`)

`surgeon_inspect` accepts a `.gguf`: `data.format = "gguf"`, `data.tied_embeddings`, and
for each target (`blk.{i}.ffn_{gate,up,down}.weight` by default;
`blk.{i}.attn_output.weight` and `token_embd.weight` with `proj` `o_proj` / `embed_tokens`)
its `ggml_type`, its `orientation` (`reader`, `writer`, `writer_local`), its shape
`[rows, columns]`, its size, `patchable` (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
Q4_K, Q5_K, Q6_K) and `patchable_reason` when it is not.

`surgeon_apply` gains these fields, the number of tools does not change:

| Field | Default | Role |
| --- | --- | --- |
| `gguf` | `false` | Required for a `.gguf`: without it, `error.kind = "invalid_input"` (re-quantization loses information, never by surprise). |
| `requant` | `keep-scales` | `keep-scales` keeps `d`, `m` / `dmin` and the sub-scales; `recompute` recomputes the scales of the touched blocks. |
| `allow_tied_embedding` | `false` | Allows `token_embd` when the file has no `output.weight` (the output head reads it too and changes with it); refused otherwise (`invalid_input`), warning in the report otherwise. |
| `refine_passes` | 1 | `project_out`: measured quantization passes, from 1 to 5 (out of range: `invalid_input`). |
| `residual_target` | 0.05 | `project_out`: stops the refinement when `requant_residual_fraction` is at most this share, in `]0, 1]`. |

`project_out` works on the residual stream writers of a GGUF (`down_proj`, `o_proj`,
`embed_tokens`): each tensor is dequantized, projected as in SafeTensors, then
re-quantized. A GGUF ablation is never complete: `data.gguf.tensors[]` gives
`residual_fraction` (`‖Bᵀ deq(W')‖ / ‖Bᵀ W‖`), `requant_residual_fraction` (the share brought back
by re-quantization) and `refine_passes`. When exactness matters: unquantized SafeTensors,
patch, conversion, then quantization.

```json
{"name": "surgeon_apply", "arguments": {"model": "qwen2.5-7b-q4_k_m.gguf",
  "patch": {"schema_version": 1, "operations": [{"id": "d", "layers": "10-14",
  "projections": ["down_proj"], "operation": "subtract", "vector_file": "v.safetensors",
  "alpha": 0.5, "axis": "cols"}]}, "gguf": true, "dry_run": true}}
```

Same guardrails as for SafeTensors, stricter:
- the backup is **always** created, even with `backup: false` and `--allow-no-backup`;
- a marker `<model>.surgeon-inprogress` exists during the write; if it is found at
  start, `error.kind = "apply_in_progress"` (restore the backup it designates);
- the header is hashed before and after, then each patched tensor is read back;
- `--read-only` refuses the tool, and `dry_run` computes all the metrics without writing.

GGUF-specific errors:

| `error.kind` | Meaning |
| --- | --- |
| `unsupported_quant_type` | A target is not in F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K or Q6_K; all the targets are checked before the first write. For i-quant targets (IQ1_S to IQ4_XS) a single error gives their count, their types and the first tensor: `surgeon_inspect`, `surgeon_select_model` and `surgeon_bench` still work on such a file, since mistral.rs repacks it for the GPU, but to patch it start from a Q4_K, Q5_K, Q6_K, Q8_0 or F16 GGUF, or from the SafeTensors. |
| `invalid_gguf` | Unreadable, truncated or big-endian file. |
| `invalid_target` | Non-2D target, or columns that are not multiples of the block. |

`data.gguf.tensors[]` gives the per-tensor fidelity (`realized_over_intended`,
`correlation_intended_realized`, `unchanged_fraction`, `saturated_elements`,
`nmse_vs_exact`, `warning`, and for `project_out` the residual fields above),
`data.gguf.preflight` the planned work (`tensors`, `target_bytes`, `work_bytes`,
`estimated_seconds`, `backup_bytes`), and `data.io` gives the blocks written, the throughput and the
page faults (absent in `dry_run`). A `warning` flags a patch lost under the half-step, or
clipped values: retry then with `requant: "recompute"`, and validate with
`surgeon_bench` (`ppl`) against the original file.

**Split GGUF.** A split model (`name-00001-of-0000N.gguf`, any part given as `model`) is merged
once into `name.gguf` beside the parts (metadata of part 1 without the `split.*` keys, every
tensor) and that file is patched; the merge is reported in `warnings`. Later patches reuse it and
the parts stay untouched. It needs the disk space of the parts. A served split model switches to
the merged file at its next reload.

## Served engine (`surgeon_select_model`, `surgeon_engine`, `surgeon_chat`)

Three tools drive a mistral.rs supervised by the server, on its loopback port (`--engine-port`).
`surgeon serve` exposes the same tools over HTTP ([CLI.md](CLI.md#cmd-serve)).

| Tool | Arguments | Role |
| --- | --- | --- |
| `surgeon_select_model` | `model`, `max_seq_len` (32768), `isq`, `plan_only` | Starts or restarts the engine on a model. |
| `surgeon_engine` | `action`: `status`, `reload` or `stop` | State of the engine, restart on the current weights, or stop. |
| `surgeon_chat` | `prompt` or `messages`, `max_tokens` (256), `temperature` (0) | One chat completion from the served model: `content`, `finish_reason`, `usage`. |

**Placement.** The planner tries five tiers in order, so that the mistral.rs decode graphs stay on
as long as possible (1 GiB of VRAM is kept for the runtime, 6 GiB of RAM as a reserve, because under WSL2 less free RAM pushes the guest into its swap file on the host SSD):

| Tier | Layout |
| --- | --- |
| 1 | Everything on the GPU at the requested `max_seq_len`. |
| 2 | Everything on the GPU at a shorter context: 16384, then 8192, only those below the requested one. The context kept is reported in `placement.max_seq_len`, and the status `max_seq_len` shows the planned context, not the requested one. |
| 3 | The token embeddings stay in RAM (`--cpu-embeddings`), every layer and the output head on the GPU. Only when the embeddings are not tied to the output head (GGUF with an `output.weight`, SafeTensors with an `lm_head.weight`) and when the RAM holds them plus the reserve. |
| 4 | MoE models only: every layer stays on the GPU, but the routed experts of the last N layers stay in RAM (mistral.rs `--n-cpu-moe N`, or `--cpu-moe` when N is every layer). N is the smallest value that fits at the requested context. Attention, norms, routers (gate), shared experts and the routed experts of the first layers stay on the GPU. The token embeddings also go to RAM when they are untied and the RAM holds them, since that is cheaper than moving experts. Routed experts are the GGUF tensors `blk.N.ffn_{gate,up,down}_exps` and the SafeTensors tensors under `.experts.`, plus the older per-expert GGUF names `blk.N.ffn_{gate,up,down}.M` (not `shared_expert(s)`, not `_shexp`, not the router). mistral.rs moves only the hidden states and the top-k routing of each MoE block to the CPU, runs only the selected experts there and brings the output back. The decode graphs are off with this tier (the CPU hop cannot be captured), but it is far faster than splitting whole layers. |
| 5 | The first N layers on the GPU, the rest in RAM (mistral.rs `-n 0:N`), at the requested context. Its VRAM budget also charges the engine's 1.5 GiB KV pool floor, as tier 4 does, so it keeps fewer layers on the GPU than it used to. |

Every hybrid placement (tier 4 and tier 5, whenever something sits in RAM next to the GPU)
launches mistral.rs with `--pa-context-len <max_seq_len> --fit-ctx`. Without it, a split engine
sized its KV pool for the model's native context (40960 tokens on Qwen3-30B-A3B, 3840 MB) and
failed with "PagedAttention KV cache requires 3840 MB but only 641 MB is safely available after
model loading".

When no GPU is usable the model runs on the CPU alone (tier 0). The tool refuses when the RAM
left (keeping 6 GiB) cannot hold what is not on the GPU. `data` gives the format, the
parameters, the per-layer split, the VRAM and RAM budget and the load time; the placement JSON
carries `tier` (0 to 5) and `cpu_embeddings` (bool), and the `layout` line reads for example
`Gpu (tier 3, embeddings in RAM): 28/28 layers on the GPU, VRAM 8.7/9.5 GiB, RAM 1.0/40.0 GiB, context 16384`,
or for tier 4
`Hybrid (tier 4, routed experts of 6 layers in RAM): 48/48 layers on the GPU, VRAM 14.2/14.8 GiB, RAM 3.1/40.0 GiB, context 32768`.
For a MoE model the placement also carries a `moe` object (absent for a dense model), in the
`surgeon_select_model` result and in `GET /v1/surgeon/status`: `cpu_moe_layers` (the
`--n-cpu-moe` value, 0 when all experts are on the GPU), `gpu_expert_layers` and
`cpu_expert_layers` (how many layers with routed experts have them on the GPU or in RAM,
whatever the tier), `total_experts` (routed experts of every MoE layer together: the
`<arch>.expert_count` of a GGUF, or `num_experts` / `num_local_experts` / `n_routed_experts` of
`config.json`, times the MoE layers; 0 when the count is unknown), `hot_vram_experts` and
`warm_ram_experts` (how many of them are in VRAM and in RAM), `kv_cache_mb` (K and V of the
planned context, for example 1536 for Qwen3-30B-A3B at 16384 tokens: 96 KiB a token),
`vram_used_mb` and `ram_used_mb` (the planned VRAM and RAM of the placement, in MiB). Placement
stays per layer (`--n-cpu-moe N`): there is no per-expert placement. The footprint returned by
`plan_only` gains `expert_bytes` (routed expert bytes per layer) and `experts` (routed experts
per MoE layer).
GGUF i-quant tensors (IQ1_S to IQ4_XS) are sized as mistral.rs loads them on a GPU: IQ4_XS
repacked to Q4_K, the other i-quants to Q8_0, so an IQ2 model needs about 3.7 times its file size
in VRAM. `plan_only` computes the placement without starting anything. The
free VRAM comes from NVML or the amdgpu sysfs, or on a ROCm build from HIP, read in a short child
process so that surgeon keeps no GPU context.

**Hot reload.** After a weight write (`surgeon_apply`, `surgeon_restore`, `surgeon_checkpoint`,
`surgeon_sweep`, `surgeon_lora`, `surgeon_pipeline`, `surgeon_workspace`) on the model the engine
serves, and not a dry run, the engine restarts on the new weights. The `data` of that tool gains
`engine_reload`: `{reloaded, engine}` or `{reloaded, error}`.

**Engine process.** It runs with `MISTRALRS_CUDA_GRAPHS=1`, `MISTRALRS_PROMPT_LOOKUP=5`,
`HSA_ENABLE_DXG_DETECTION=1` and `GPU_MAX_HW_QUEUES=1`, unless the environment sets them. Its log
goes to `mistralrs-engine-<port>.log`. On Linux it receives SIGTERM if surgeon dies, so no engine
is left orphaned.

## Checkpoint difference (`surgeon_diff`)

Equivalent of `surgeon diff`: for each 2D tensor, an approximation of rank `rank`
(randomized SVD) of `tuned - base`; for each 1D tensor, the exact delta. The result is a
new `.surgery` file, never an in-place modification. An existing `out` is an error
unless `overwrite: true`.

| Field | Required | Default | Role |
| --- | --- | --- | --- |
| `base` | yes | | Base checkpoint (`.safetensors` or sharded folder) |
| `tuned` | yes | | Fine-tuned checkpoint, same names, shapes and dtypes |
| `out` | yes | | `.surgery` written |
| `rank` | no | 16 | Rank of the approximation (at least 1) |
| `factor_dtype` | no | `f16` | `f16`, `bf16` or `f32` |
| `include`, `exclude` | no | | Regex on the tensor names |
| `include_embeddings` | no | `false` | Includes `embed_tokens` and `lm_head` |
| `max_rel_error` | no | | Relative reconstruction error threshold |
| `on_high_error` | no | `warn` | `warn`, `skip` or `full` (exact delta) beyond the threshold |
| `seed` | no | 0 | Seed of the randomized SVD |
| `overwrite` | no | `false` | Replaces `out` |

The command-line options `--oversample`, `--power-iters` and `--timestamp` are not
exposed: the defaults apply and the header stays reproducible.

```json
{ "name": "surgeon_diff",
  "arguments": { "base": "base/model.safetensors", "tuned": "tuned/model.safetensors",
                 "out": "finetune.surgery", "rank": 16 } }
```

Success, real `structuredContent` of the server (tensor list abbreviated to two entries, path
replaced by `<MODELS_DIR>`, on the fake pair of `cargo run --example make_fake_checkpoints`):

```json
{"command":"diff","data":{"surgery":{"bytes":9908,"factor_dtype":"f16","out":"<MODELS_DIR>/mcp.surgery","rank":4,"sha256":"08780993d50f2d3efb5541b3ec433fd470adbe9957df5a59c239305a8bc16b36","skipped_filtered":2,"skipped_identical":1,"tensors":[{"energy":1.0,"kind":"full_delta","name":"model.layers.0.input_layernorm.weight","rank":0,"rel_error":0.0},{"energy":0.9999999737902472,"kind":"lowrank","name":"model.layers.0.mlp.down_proj.weight","rank":4,"rel_error":4.455349812212725e-8}],"warnings":[]}},"error":null,"exit_code":0,"ok":true,"warnings":[]}
```

`skipped_filtered` counts `embed_tokens` and `lm_head` (excluded by default), `skipped_identical` the
strictly identical tensors. What the result does not say by itself: a `.surgery` is an
APPROXIMATION of the full fine-tune (exact only if the difference has a rank of at most `rank`,
which is the case for this fake pair) and its size is about the sum of `r (m + n)` times
the bytes of the dtype, i.e. hundreds of MB for a 7B at rank 16. It is not applied through
`surgeon_apply` (`surgeon apply --patch x.surgery`, command line only).

## LoRA merge and extraction (`surgeon_lora`)

A single tool, a required `mode` field (`merge` or `extract`) and optional typed fields
(flat object, without `oneOf`), like `surgeon_bench`. The server checks that the fields
match the mode: a missing required field or a field of the other mode gives
`isError: true`, `error.kind = "invalid_arguments"` and one entry per field in `error.issues`.
A property unknown to the schema is also an `invalid_arguments`.

| `mode` | Required | Optional |
| --- | --- | --- |
| `merge` | `model`, `lora` | `alpha`, `adapter_config`, `scale` (1), `dry_run`, `backup_dir` |
| `extract` | `base`, `patched` or `delta` (only one of the two), `out` | `rank` (16), `dtype` (`f32`, `f16`, `bf16`), `target_modules` (regex), `seed` (0), `overwrite` |

`merge` computes `W <- W + scale * (lora_alpha / r) * B A` in place. `lora_alpha` comes from the
`adapter_config.json` next to `lora` (or from `adapter_config`); `alpha` overrides it; with
neither, it is a usage error. The backup is ALWAYS made: there is no
parameter to skip it, and `--allow-no-backup` concerns only `backup: false` of a
`surgeon_apply` patch. An error or a cancellation (`notifications/cancelled`) restores the files
(`error.kind = "cancelled"` in the second case). Do a `dry_run: true` first.

`extract` writes an adapter of rank `rank` in PEFT format (`out`, plus `adapter_config.json`
next to it; an `out` that is an existing folder receives `adapter_model.safetensors`) without touching
the models. The difference comes from `patched`, or from `delta`, a `.safetensors` that contains it
per 2D tensor, each checked against the shape of the same tensor in `base`. Limits: the PEFT format is not tested against HuggingFace in
CI; merging into a GGUF is not supported.

```json
{ "name": "surgeon_lora",
  "arguments": { "mode": "merge", "model": "model.safetensors",
                 "lora": "adapter/adapter_model.safetensors", "dry_run": true } }
```

```json
{ "name": "surgeon_lora",
  "arguments": { "mode": "extract", "base": "base/model.safetensors",
                 "patched": "tuned/model.safetensors",
                 "out": "adapter/adapter_model.safetensors", "rank": 16 } }
```

Success of `merge` with `dry_run: true` (nothing is written, `elements_modified` is 0; list
abbreviated to two entries):

```json
{"command":"lora merge","data":{"backups":[],"lora":{"dry_run":true,"effective_scale":1.0,"lora_alpha":4.0,"max_abs_delta":0.0,"per_tensor":[{"elements_modified":0,"max_abs_delta":0.0,"name":"model.layers.0.mlp.down_proj.weight"},{"elements_modified":0,"max_abs_delta":0.0,"name":"model.layers.0.mlp.up_proj.weight"}],"rank":4,"tensors":6,"warnings":[]},"warnings":[]},"error":null,"exit_code":0,"ok":true,"warnings":[]}
```

Success of `extract` (the folder of `out` must already exist; an existing `out` is refused without
`overwrite: true`):

```json
{"command":"lora extract","data":{"lora":{"config":"<MODELS_DIR>/ex2/adapter_config.json","dtype":"f32","mean_rel_error":4.325878840151349e-8,"out":"<MODELS_DIR>/ex2/adapter_model.safetensors","per_tensor":[{"energy":0.9999999737902472,"name":"model.layers.0.mlp.down_proj.weight","rel_error":4.455349812212725e-8},{"energy":0.9999999835510746,"name":"model.layers.0.mlp.up_proj.weight","rel_error":3.924179396550512e-8}],"rank":4,"tensors":6,"warnings":[]},"warnings":[]},"error":null,"exit_code":0,"ok":true,"warnings":[]}
```

## Weight graph (`surgeon_graph`)

Equivalent of `surgeon graph`: one node per residual stream matrix, an edge from each
write to the strictly later reads, with subspace alignment,
coupling, principal angle, certified bounds on `sigma1`, `D_spec` and the energy
effective rank, kurtosis and outlier channels. No forward pass. The detail of the formulas and
of the schema is in [docs/GRAPH.md](GRAPH.md).

| Field | Default | Role |
| --- | --- | --- |
| `model` | required | `.safetensors`, sharded folder or `.gguf`, in an allowed folder |
| `out_dir` | absent | Writes `graph.json`, `graph.dot`, `graph.mmd`, `matrices.csv`, `edges.csv`, `graph.ndjson`; absent: bounded summary only, no file |
| `format` | `["json"]` | `json`, `dot`, `mmd`, `csv`, `ndjson` (`graph.ndjson`, `GraphPatch` stream opened by `surgeon-gui`) |
| `layers`, `matrices` | all | Filters on layers (`0`, `1-3`, `0,2,4`, `all`) and matrices (`q`, `k`, `v`, `o`, `gate`, `up`, `down`, `embed`, `lm_head`) |
| `rank`, `oversample`, `power_iters`, `seed` | 32, 8, 2, 0 | Randomized SVD; same seed, same numbers |
| `full_spectrum_max_dim` | 2048 | Obsolete, no effect (accepted for compatibility); the exact spectrum is only a fallback for `min(m,n) <= rank + oversample + 4` |
| `edges` | `adjacent` | `adjacent`, `all` or `topk:N` |
| `min_alignment`, `edge_weight` | 0, `alignment` | Raw alignment filter and weight (`alignment` or `coupling`) |
| `vector` | absent | JSON vector or f32 `.bin` for `e_write`/`e_read` |
| `kurtosis_threshold`, `color_scale`, `palette` | 10, `quantile`, `diverging` | Outlier threshold and DOT/Mermaid rendering |
| `max_nodes`, `cache_dir`, `no_cache`, `resume`, `estimate`, `jobs`, `overwrite` | | Same semantics as in the CLI |
| `max_seconds` | absent | Wall-clock cap; beyond it, `error.kind = "cancelled"` and no file |
| `baseline` | absent | Reference: model (same parameters) or an already written `graph.json`; adds `baseline_diff` (summary: counters, `top_changed_layers`, `warnings`) |
| `fast_hash` | `false` | Fast fingerprint `fast-...` instead of the full SHA-256; `model.hash_mode = "fast"` |

Without `out_dir`, `data` is a bounded summary: `model`, `parameters`, `global`, at most
200 entries of `nodes`, at most 20 `top_edges`, `outputs` and `truncated`. The full graph
is never returned inline; you need `out_dir` and read `graph.json` (schema:
`surgeon schema --kind graph`). With `--read-only`, a call without `out_dir` or `cache_dir`
remains allowed (read-only); providing either gives `error.kind = "read_only"`
before any write. All the paths (`model`, `out_dir`, `cache_dir`, `vector`,
`baseline`) go through the `--allow-dir` sandbox; `model`, `vector` and `baseline`
can also be read from an `--allow-read` root, which makes it possible to compare a working copy
with its origin model without ever writing to the latter.

Example of a call without writing:

```json
{"name": "surgeon_graph", "arguments": {"model": "qwen2-mini", "rank": 8, "edges": "topk:2"}}
```

## Guardrails common to both tools

- All the paths are relative to the first allowed folder. Those that are written (`out`,
  `model`, `backup_dir`) are confined to the `--allow-dir` folders; those that are only read
  (`base`, `tuned`, `patched`, `delta`, `lora`, `adapter_config`) can also be in an
  `--allow-read` root, that of the origin model.
- With a `progressToken` in `_meta`, a `notifications/progress` is sent per processed tensor.
- Errors are `isError: true` results with the usual envelope; `command` is
  `diff`, `lora merge` or `lora extract`.

Error examples, real server outputs (`structuredContent` of each response):

Field of another mode (`surgeon_lora`, `merge` mode with `out` and without `lora`):

```json
{"command":"lora merge","data":null,"error":{"issues":[{"message":"required in mode merge","path":"lora"},{"message":"not used in mode merge","path":"out"}],"kind":"invalid_arguments","message":"fields inconsistent with mode merge"},"exit_code":2,"ok":false,"warnings":[]}
```

Path outside the allowed folders (`surgeon_diff`, `base` outside `--allow-dir`):

```json
{"command":"diff","data":null,"error":{"kind":"path_not_allowed","message":"\"base\": path outside the allowed folders (--allow-dir)"},"exit_code":2,"ok":false,"warnings":[]}
```

Server launched with `--read-only`:

```json
{"command":"diff","data":null,"error":{"kind":"read_only","message":"server started with --read-only: surgeon_diff writes files, it is disabled"},"exit_code":2,"ok":false,"warnings":[]}
```

## Guardrails

- **Confined paths**: each path (model, prompts, `vector_file`, `backup_dir`,
  `base_dir`, `out` for extraction; `before`, `after`,
  `text`, `dataset`, `prompts`, `baseline_model`, and `out` for `surgeon_bench`;
  `vector`, `eval_dataset`, and `out` for `surgeon_autotune`; and `model`, `out_dir`,
  `cache_dir`, `vector`, and `baseline` for `surgeon_graph`) is resolved by the system
  (symbolic links, `..`) and must fall under an allowed folder, otherwise
  `error.kind = "path_not_allowed"`, without revealing the target. A built-in set
  `builtin:<set>` is not a file: it is read from the binary, outside the sandbox.
- **Enforced backup** before any write, verified by SHA-256; a failed backup
  blocks the write.
- **Untouchable checkpoints**: a file shared with a checkpoint (more than one hard
  link) is copied before any in-place write, and no tool writes under
  `work/checkpoints/`.
- **Automatic rollback** on error, NaN/Inf, cancellation (`notifications/cancelled`,
  `error.kind = "cancelled"`) or panic. A panic becomes a `-32603` error and the
  server continues.
- **Shutdown when stdin closes** (MCP lifecycle over stdio: the client closes the server's
  input). The call in progress is cancelled as by `notifications/cancelled` (checked between
  tensors, prompts and tokens), requests already read but not started are not
  executed, and `surgeon mcp` exits (code 0) as soon as the call has returned, noting it
  on stderr. If it does not return within 3 s (`server::EXIT_GRACE`), the process exits
  anyway (code 1). A scripted client therefore reads its responses before closing stdin.
  `mcp::serve` (tests, in-process integrations) keeps the old reading: everything that was
  read gets its response, then the end.
- **Progress**: with `_meta.progressToken`, one `notifications/progress` per tensor
  (apply), per prompt (eval), or one per prompt and per layer, layers running one at a time (extract: `total` = (L + 1) x number of prompts, monotonic, ending at `total`); for
  `surgeon_bench`, per prompt (`dump`), per block of 64 positions (`logits`), per
  window (`ppl`) and per question
  (`eval`); for `surgeon_autotune`, one per forward.
- **Cancellation of `surgeon_bench`**: `notifications/cancelled` kills and waits for the running
  engine process (no zombie); a cancelled dump leaves no file.
- **Extraction without partial writes**: temporary files then `rename`, vector and
  companion together; an existing `out` or companion requires `overwrite: true`;
  on cancellation or error, no file is left. `--read-only` refuses `surgeon_extract`.
- **No dashboard**: `surgeon tui` is interactive and is not exposed over MCP.

## Decision on a patch (`surgeon_pipeline`)

Flat arguments: `action`, `job_dir`, `config` (for `plan` and `start`; absent for
`start`, the existing job resumes). An agent's flow:

1. `plan`: disk, estimated duration, power (`dev_underpowered` announces a guaranteed
   INCONCLUSIVE).
2. `start`: launches `surgeon pipeline run --watch-stdin` as a subprocess and returns
   `job_id` right away; a single job at a time per server (`error.kind = "busy"`).
3. `status` until `report_available`: stage, `units_done` / `units_total`,
   `eta_secs`, Dev gates already decided.
4. `report`: verdict `GO`, `NO_GO` or `INCONCLUSIVE`, aggregates only for the Test. For a
   `grid` search, `results.search` lists every point with its probe, stage, verdict and
   rejection reason, and the Pareto front ([PIPELINE.md](PIPELINE.md), section 2 bis).
5. `promote_patch` after a GO: writes `promoted/patch.json`; applying it is a separate
   decision (`surgeon_apply`, enforced backup).

Own guardrails: the configuration must contain a `safety` pillar and no
command-line `--allow-*` exists here; each file it names (model,
vectors, Dev and Test sets, templates, registry) goes through the sandbox; a Test set already
consulted is refused (`test_set_already_used`); any path under a job `private/`
folder (marker `.surgeon-private`) is refused by the sandbox, for all the tools; the
worker cancels itself when the server closes (stdin), and is killed after 15 s otherwise. Progress
through `progressToken` is not emitted: `start` returns right away
and the advancement is read through `status`.

## Protocol

Versions accepted at `initialize`: `2024-11-05`, `2025-03-26`, `2025-06-18`,
`2025-11-25` (handshake revisions). An unknown version gets the most recent one. The
`2026-07-28` revision, without handshake, is not implemented: a recent client that probes
`server/discover` receives `-32601` and falls back to `initialize`.

| Code | Case |
| --- | --- |
| `-32700` | Invalid JSON (`id: null`) |
| `-32600` | Invalid request, batch, duplicate `initialize`, line longer than 16 MiB |
| `-32601` | Unknown method |
| `-32602` | Malformed `tools/call`, unknown tool, unknown property for `surgeon_bench` |
| `-32603` | Panic during a tool |
| `-32002` | `tools/*` before `initialize` |
