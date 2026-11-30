# Studio: projects, jobs and event stream

The foundation of the `Projects` space of `crates/surgeon-gui`: persistent projects, a job
manager that calls the engine as a library, and a single event stream (versioned NDJSON)
that the 3D view, the log and an agent all read the same way.

Code: `crates/surgeon-gui/src/studio/` (`project`, `copy`, `jobs`, `exec`, `bus`, `ledger`,
`forms`, `view`, `selftest`) and, on the engine side, `src/events.rs` and
`weight_surgeon::mcp::call_tool`.

## 1. Project

A project is a folder `<workspace>/<name>/` (default workspace: `~/surgeon-studio`, option
`surgeon-gui --workspace <FOLDER>`):

| Path | Content |
| --- | --- |
| `project.surgeon.json` | Versioned manifest (schema: [schemas/project.surgeon.schema.json](schemas/project.surgeon.schema.json)) |
| `runs/<id>/` | `params.json` (tool, arguments, priority, budgets), `status.json`, `events.ndjson`, `out/` |
| `artifacts/` | Vectors, graphs, patches and dumps that the user keeps |
| `copies/<id>/` | Working copies, the only models the studio writes |
| `chat/` | Conversations, actions and evidence log of the agent ([AGENTS.md](AGENTS.md)) |
| `ledger.jsonl` | Experiment log, append only |
| `project.lock` | PID of the studio that opened the project; also held by each running job, until the end of its thread |

A project name accepts 1 to 64 letters, digits, `-`, `_` and `.`, with no leading dot.

### Manifest

```json
{
  "schema_version": 1,
  "name": "qwen-refus",
  "created_unix": 1794567672,
  "source": { "path": "C:\\models\\qwen2.5-0.5b", "sha256": "…", "bytes": 988097824 },
  "state": "ready"
}
```

- `source` references the original model: canonical path, SHA-256 (of a file, or of the
  top-level files of a folder, names and contents, as in `surgeon pipeline`) and size. The
  hash is computed at creation (a few seconds per GB).
- Atomic write (temporary file then rename): a hard stop leaves the old manifest or the new
  one, never a mix.
- Strict read: unreadable JSON, a missing `schema_version`, an unknown field or an unknown
  version are rejected with the reason, and the file is not touched. The project then
  appears as "unreadable" in the list.
- Version 1: it is the first. A newer manifest is rejected ("update it") rather than
  rewritten. v2 will add its migration from v1 in `load_manifest`.

### States

| State | Meaning |
| --- | --- |
| `Ready` (`ready`) | No job is running, nothing to report |
| `Running` (`running`) | At least one job is running |
| `Interrupted` (`interrupted`) | The studio stopped during a run |
| `Attention needed` (`needs_attention`) | A run failed or exceeded its budget |

Allowed transitions (any other is rejected):

| From | Event | To |
| --- | --- | --- |
| any state | a job starts | `Running` |
| `Running` | the last job ends well, or is cancelled | `Ready` |
| `Running` | a job fails or exceeds its budget | `Attention needed` |
| `Running` | opening after a hard stop | `Interrupted` |
| `Interrupted`, `Attention needed` | the user acknowledges (`Ignore`, `Seen`) | `Ready` |

When several jobs end while the project is `Running`, the worst ending counts (failure, then
cancellation, then success).

While a job runs or waits, the studio does not leave the project: opening another project,
changing the projects folder (wizard, settings, dropped folder or folder passed as an
argument) and opening a project that has just been created are rejected with "a job is
running: wait or cancel it before changing project" (`Studio::can_switch`), in the banner or
the notification. While a project is being created, this rejection applies too. The thread
of a job, detached, keeps `project.lock` until it has finished writing, even if the window
closes meanwhile.

## 2. Working copies: guarantees

The studio never writes the original model.

1. It is never passed to a tool that writes a model in place. `surgeon_apply` (outside
   `dry_run: true`), `surgeon_lora` in `mode: merge`, `surgeon_restore`,
   `surgeon_checkpoint` (outside `list`) and `surgeon_sweep` require a `model` located under
   `copies/` of the project; otherwise the job is rejected before being queued.
2. No output argument (`out`, `out_dir`, `backup_dir`, `export_gguf`, `judge_cache`,
   `cache_dir`, `job_dir`) can target the original model or its folder.
3. The copy (`Working copy`, internal tool `studio_copy`) first checks the free space of the
   volume of `copies/`: model size plus a 256 MiB margin, otherwise it is rejected before
   any write. It fills `copies/<id>.partial/`, then renames to `copies/<id>/`; an error or a
   cancellation deletes the partial folder.
4. `std::fs::copy` lets the system clone the file when it knows how (clonefile on APFS,
   copy_file_range on btrfs and XFS, CopyFileEx on ReFS or Dev Drive) and copies the bytes
   otherwise. The studio does not check which one happened.
5. The engine receives as allowed folders (MCP sandbox) the project folder and that of the
   original model, and keeps its own guarantees: a verified backup enforced before `apply`,
   rollback on error or cancellation.

A copy is a flat folder: only the top-level files of a model are copied (config, tokenizer,
weights), as for the SHA-256 of the source. Promoting a result remains an explicit action,
outside this foundation.

## 3. Job manager

- **Job**: an MCP tool call of the engine (`surgeon_check`, `surgeon_inspect`,
  `surgeon_apply`, `surgeon_extract`, `surgeon_bench` (logits, ppl, eval, refusal, dump,
  judge-sample, judge-eval), `surgeon_eval` (generation), `surgeon_graph`,
  `surgeon_autotune`, `surgeon_diff`, `surgeon_lora`, `surgeon_pipeline`,
  `surgeon_backends`) or a working copy. The call goes through
  `weight_surgeon::mcp::call_tool`, the exact path of `surgeon mcp`: same argument schema,
  same sandbox, same `core_*` cores as the CLI.
- **Estimate**: `Estimate` first runs the preview mode of the tool (`surgeon_graph`
  `estimate`, `surgeon_apply` and `surgeon_lora` `dry_run`, `surgeon_pipeline` `plan`) like
  an ordinary run; with a `max duration`, queueing requires the estimate of these exact
  parameters and rejects them if it exceeds the budget ([GUI_3D.md](GUI_3D.md)).
- **Forms**: one per tool, generated from `surgeon schema --kind tools` (the `inputSchema`
  of `tools/list`): same names, same required fields, same choices. A test checks equality
  for every tool.
- **Queue**: decreasing priority, then arrival order. One heavy job at a time;
  `surgeon_check`, `surgeon_inspect`, `surgeon_backends` and the previews that write no model
  (`estimate`, `dry_run`) are light and run alongside; a pipeline `plan` stays heavy (it may
  calibrate by running the model).
- **`{out}`**: in the arguments, replaced by `runs/<id>/out.partial/`. The folder becomes
  `runs/<id>/out/` only if the run succeeds (the paths of the envelope are rewritten);
  otherwise it is deleted. `params.json` keeps `{out}` as is.
- **Cancellation**: a queued job is removed; a running job receives the flag that the engine
  checks between tensors, prompts and blocks (`AppDeps::interrupted`), and the apply rolls
  back.
- **Budgets**: `max_wall_time_secs` cancels the run beyond the duration and puts the project
  in `Attention needed`. `max_candidates` applies only to `surgeon_pipeline`: a
  `pipeline.json` whose `budgets.max_candidates` is higher is rejected at submission.
- **Hard stop**: on opening, the runs left `queued` or `running` become `interrupted` (with
  a log entry), their `out.partial` is deleted and the project becomes `Interrupted`.
  `Resume` submits the same `params.json` again as a new run (`resumed_from`), only once per
  interrupted run.
- **Lock**: `project.lock` contains the PID of the studio. Another live process blocks the
  opening; a dead PID (or the one of the current process) is taken over.

## 4. `SurgeonEvent` event protocol (v1)

One JSON line per event:

```json
{"v":1,"seq":0,"t_ms":0,"event":"job_started","command":"apply"}
{"v":1,"seq":1,"t_ms":12,"event":"node_state","node_id":"model.layers.1.mlp.down_proj.weight","state":"done"}
{"v":1,"seq":2,"t_ms":12,"event":"progress","done":1,"total":2,"unit":"tensor"}
{"v":1,"seq":5,"t_ms":30,"event":"finished","exit_code":0}
```

| `event` | Fields |
| --- | --- |
| `job_started` | `command` |
| `progress` | `done`, `total` (absent if unknown), `unit` (`tensor`, `matrix`, `prompt`, `question`, `chunk`, `block`, `verdict`, `forward`, `weight_file`, `file`…) |
| `node_state` | `node_id` (tensor name or graph node id), `state`: `pending`, `running`, `done`, `failed` |
| `metric` | `node_id` (optional), `name`, `value` (finite) |
| `log` | `level`: `info`, `warn`, `error`; `message` |
| `artifact` | `kind`, `path`, `sha256` (absent if not hashed) |
| `warning` | `message` |
| `finished` | `exit_code` |
| `failed` | `kind` (the `error.kind` of the envelope), `message`, `exit_code` |
| `cancelled` | none |

- `v`: format version. A reader rejects a newer version; fields added within the same
  version are optional and ignored by an older reader.
- `seq` starts at 0 with no gap: a gap signals a lost line. `t_ms` counts from the start of
  the stream. The first line is `job_started`, the last is `finished`, `failed` or
  `cancelled`.
- JSON Schema of a line: `surgeon schema --kind events`. Example of each event:
  `tests/fixtures/events/v1.ndjson` (compatibility test in both directions).
- The engine currently emits `node_state` as `done` only (tensor shifted, graph matrix
  analyzed, prompt evaluated); `pending`, `running` and `failed` are part of the format. A
  tensor shifted by `apply` also carries the `metric` `max_abs_delta` (the largest |ΔW| of
  that tensor), which the 3D view colors.

### Engine side: `--events`

```bash
surgeon --json --events run.ndjson apply --model copie/ --patch patch.json
surgeon --json --events - bench refusal ...   # events on stderr
```

Global option, additive: without it nothing changes, and with it the JSON envelope on stdout
stays identical (test `tests/events.rs`). The lines come from the `ProgressEvent`s that the
cores already send to the CLI and the MCP server (`events::from_progress`); a file that
cannot be created stops the command before any work (`invalid_input`). A write error along
the way adds a warning to the envelope. Commands that publish no progress (`check`,
`inspect`, `pipeline`…) write only the first and the last line. `schema`, `mcp` and `tui`
ignore it.

### Studio side: channel, coalescing, replay

- The job thread writes each line to `runs/<id>/events.ndjson` (one write and one flush per
  line) then passes it to the window through a bounded channel (1024 lines).
- Backpressure: a `progress` line that finds no room is skipped for the screen only (the
  file has it, the number of skipped lines is displayed); any other line waits for room,
  which slows the job down instead of losing the line.
- The window folds the channel at most 60 times per second (`RunView`).
- Replay: `RunView::replay` rebuilds a run from its file; at the end of a run, the displayed
  view is the one from the file. A truncated last line (hard stop during the write) is
  ignored; an unreadable line elsewhere is an error.
- The 3D view draws the state of each node that a run has reached (node id or tensor name),
  live or in replay with a playback bar: [GUI_3D.md](GUI_3D.md).

## 5. Experiment log

`ledger.jsonl`: one line per finished, cancelled or interrupted run, never rewritten (append
with a single write then `sync`). Each entry contains:

- `run_id`, `tool`, `label`, `params` (with `{out}`), `resumed_from`;
- `started_unix`, `finished_unix`, `verdict` (`ok`, `failed`, `cancelled`, `interrupted`),
  `exit_code`, `result` (the `data` of the envelope), `error`;
- `hashes`: `model` (the recorded SHA-256 of the source if the run reads it, otherwise the
  engine's quick fingerprint `fast-…` on the copy, taken before the run), `inputs` (SHA-256
  of the input files of at most 512 MiB, by argument name), `binary` (SHA-256 of the studio
  executable, which contains the engine), `seed`;
- `versions`: version of the studio, of the event protocol and of the manifest.

`Export JSON` and `Export Markdown` write `ledger.json` and `ledger.md` at the root of the
project.

### Extract a vector, causal layers

The `Extract a vector` button of the Project panel (and the palette, `Ctrl+K`) opens a
dialog that runs, on the original model of the project (read, never written), one of two job
kinds of the manager (`studio/vectors.rs`):

- **Contrastive sweep**: `surgeon_extract` with `layers`, method `mean_diff` or `svd` (PCA
  of the pairs), writes `work/<name>.safetensors`: `direction` (best layer) and
  `layers.<i>` per layer, immediately readable by `surgeon_compose` and the interference
  radar;
- **Causal tracing**: `surgeon_causal_trace` (`resid`, `attn` or `mlp`), no file.

Prompts are written one per line; the dialog rejects before the job empty sets, unequal
pairs (tracing, `svd`), a name outside `[A-Za-z0-9._-]` and an unreadable layer selection.
The last successful tracing and the last successful sweep of the project (ledger and
`chat/mcp_runs.jsonl`, so also those of an agent) give the per-layer scores: Live mode keeps
the layers of the causal window lit, and the Inspector shows, for the layer of the selected
tensor, the causal score, its place in the window, the AUC and the margin.

### Checkpoints and Pareto front

The `Pareto` pane of the right-hand panel of the agent (next to `Results` and `Evidence`)
reads `work/checkpoints/` of the project (`studio/checkpoints.rs`), reread only when
`heads.json` changes:

- the checkpoint tree, the current state of the copy marked `current`, and the real disk
  footprint (a file shared by hard links counted once);
- the measured checkpoints (gain on the vertical axis, drift on the horizontal axis) and
  their non-dominated front;
- for the selected checkpoint: parent, SHA-256, own size, target before and after, gain and
  drift.

`Restore this checkpoint` runs the `surgeon_checkpoint` `restore` job. Once this run has
succeeded, the studio reruns the last successful `surgeon_graph` and the last successful
`surgeon_bench` of that copy with their own arguments: the 3D view, which follows the most
recent graph, and the Before/After bench of the `Results` pane then describe the restored
weights.

### Perplexity and Ollama export (Results pane)

A `surgeon_bench` `ppl` run shows in its title "Perplexity <before> → <after> · <Δ %>" (2
decimals, signed delta). The status dot is green when Δ <= +2 %, amber up to +5 %, red
above. Without a reference (`baseline_model`), only the value is shown.

A format selector sits next to the "Export to Ollama" button:

| Format | What the export does |
| --- | --- |
| `SafeTensors` (default) | The Modelfile points to the working copy folder (`ollama create` converts it). For a GGUF project, with no SafeTensors copy, it points as before to the most recent `.gguf` of the project. |
| `GGUF Q8_0`, `GGUF Q4_K_M` | The `studio_export` job quantizes the SafeTensors copy to `runs/<id>/out/<copy>-Q8_0.gguf` or `<copy>-Q4_K_M.gguf`. |

`studio_export` is an internal studio job, not an MCP tool (the number of tools stays 23).
It takes the place of the heavy job, shows its progress per tensor and can be cancelled. It
quantizes in Rust (no llama.cpp or python), tensor by tensor from the memory-mapped shards;
the copy and the original are only read. The file is written to `out.partial/` and renamed
only on success: a failure or a cancellation leaves no partial file. At the end,
`<project>/Modelfile` is written with this new `.gguf` (sampling parameters, context and
stops read from the copy, as before) and the command
`ollama create <name> -f "<project>/Modelfile"` is displayed with its copy button.

It needs a SafeTensors copy (a folder with `config.json`) of a natively converted family:
Qwen2, Llama 2/3/3.1/3.2, Mistral, Gemma, Gemma 2, Phi-3. Otherwise the panel says so.

Quantization (`weight_surgeon::eval::quantize_safetensors`, the converter of the native
SafeTensors to GGUF conversion):

- `Q8_0`: all matrices in Q8_0 (`quantize_row_q8_0_ref`); `general.file_type` 7.
- `Q4_K_M`: the type mix of llama-quantize; Q6_K for `output.weight` (or `token_embd.weight`
  when the head is tied), Q6_K for `attn_v` and `ffn_down` on the first and last eighth of
  the layers then one layer in three between them, Q5_K for the fused `attn_qkv` of Phi-3,
  Q4_K elsewhere; `general.file_type` 15.
- Fallback when the length of a row is not a multiple of 256: Q4_K becomes Q5_0, Q5_K
  becomes Q5_1, Q6_K becomes Q8_0; not a multiple of 32: F16. One-dimensional tensors
  (norms, biases) stay in F32.

Limit: the K-quants use a min/max quantizer (scales rounded up), not the iterative scale
search of llama-quantize, and no importance matrix.

Measured on Qwen2.5-0.5B-Instruct (wikitext excerpt, ctx 512, 12 blocks, `llama-perplexity`
on CPU): F16 17.07, Q8_0 17.18, Q4_K_M 17.50, against 17.44 for the Q4_K_M of
llama-quantize from the same F16. The Q4_K_M file has exactly the size of the llama-quantize
one (397 807 232 bytes), so the same type mix. Quantization took about 2 s for this model,
in a release build.

## 6. Ephemeral graph

`surgeon-gui graph.json`, `surgeon-gui graph.ndjson` or the `Ephemeral graph` field of the
`Projects` space open a graph in the 3D view without creating a project.

## 7. Verification

```bash
cargo test --test events --test compat --test deps_purity     # engine
cd crates/surgeon-gui && cargo test                           # studio, no GPU
cargo run -- --self-test                                       # end to end, no window
```

`--self-test` creates a temporary workspace, a project on a small SafeTensors model, a
working copy, runs `surgeon_check` through the engine, checks that an apply on the original
is rejected and that its fingerprint is unchanged, the replay of each run, the log and the
forms, then deletes everything.

## Known limits

- No telemetry, no data leaves the machine; no secret is written by this foundation (job
  arguments are logged as is: do not put a secret in them).
- A job launched by the agent in "Ask" mode carries `"read_only": true` in its
  `params.json`: the engine receives it as `surgeon mcp --read-only`.
- A `surgeon_pipeline start` job launches a detached worker: the studio run ends when the
  worker is launched, and its progress is followed with `action: status`.
