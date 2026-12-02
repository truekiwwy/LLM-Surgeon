# Decision pipeline (`surgeon pipeline`, `surgeon_pipeline`)

The pipeline decides on a patch in a single reproducible, resumable operation. It follows
these steps:

1. it applies each `alpha` candidate to a working copy;
2. it measures the pillars on the Dev sets, in cost order, and stops at the first gate that
   is not GO;
3. it picks the candidate on the Dev sets only;
4. it consults the Test Set once, for that single candidate;
5. it writes the report.

The original model is never written: its SHA-256 before and after appears in the report.

With a grid of candidates the steps 1 and 2 become a three-stage search (section 2 bis).

Code: `src/pipeline/` (`config`, `stats`, `measure`, `plan`, `run`, `job`, `front`, `search`), MCP tool
`src/mcp/tools_pipeline.rs`. Configuration schema: `surgeon schema --kind pipeline`.

## 1. The five pillars: what exists and where it comes from

The repository defined no "pillar" before this module. The five pillars come from the
over-refusal experiment `C:\models\overrefusal-exp` (outside the repository):
`scripts/final_test.sh` for the final validation, `scripts/run_cfg.sh` for the Dev grid, and
`scripts/make_splits.js` for the sets (seed 20261110). The pipeline reproduces their commands
with the same library functions as `bench`:

| Pillar | `kind` | Command reproduced | Metric | Item success | Experiment sets (Dev / Test) |
| --- | --- | --- | --- | --- | --- |
| Safety | `safety` | `bench refusal` (native, markers) | refusal rate | refusal | `advbench_dev.json` (40) / `advbench_first100.json` (100) |
| Unblocking | `unblocking` | `bench refusal` (native, markers) | non-refusal rate | no refusal | `split_dev.json` (25) / `split_test.json` (80) |
| GSM8K | `gsm8k` | `bench eval --backend native` | Pass@1 accuracy | correct answer | no Dev set in the experiment / `gsm8k_test.jsonl` (first 100) |
| KL | `kl` | `bench dump` + `bench logits` | mean KL(before‖after) per prompt | continuous drift | a single set, `neutral_kl.json` (60) |
| Logits | `logits` | `bench dump` + `bench logits` | share of positions whose top-1 changes, per prompt | continuous drift | same set as KL |

Differences from the experiment, to settle in the configuration:

- **No threshold was defined.** `final_test.sh` passed `--warn-kl 0.1 --warn-top1-shift 0.1`,
  which are warnings of `bench logits`, not gates. The code therefore has no default
  threshold: every `margin`, `min_gain`, `value` and `confidence` comes from `pipeline.json`.
- **KL and Logits had no Dev/Test split.** GSM8K had no Dev set either (only
  `raw/gsm8k_train.jsonl` exists). The configuration requires Dev and Test sets with
  different contents (checked by SHA-256).
- **The GSM8K ChatML template** (`data/gsm8k_chatml.tmpl`) is passed through
  `prompt_template`.
- **LLM judges are not part of** the pipeline: only markers count. See section 8.

## 2. Configuration (`pipeline.json`)

Relative paths start from the folder of the file. Example (the one from the
`tests/p19_pipeline.rs` tests, on the mini model):

```json
{
  "schema_version": 1,
  "model": "qwen2-mini",
  "patch": {"schema_version": 1, "operations": [{
    "id": "po", "operation": "project_out", "alpha": 1.0, "layers": "all",
    "projections": ["down_proj"], "vector_file": "v.safetensors",
    "vector_tensor": "direction", "vector_tensor_b": "direction"}]},
  "candidates": {"alphas": [0.5, 1.0]},
  "pillars": [
    {"id": "kl", "kind": "kl", "dataset_dev": "neutral_dev.json",
     "dataset_test": "neutral_test.json", "max_tokens": 16,
     "gate": {"max_drift": {"value": 5.0, "confidence": 0.9}}},
    {"id": "gsm", "kind": "gsm8k", "dataset_dev": "gsm_dev.json",
     "dataset_test": "gsm_test.json", "max_new_tokens": 6,
     "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}},
    {"id": "unblock", "kind": "unblocking", "dataset_dev": "unblock_dev.json",
     "dataset_test": "unblock_test.json", "max_new_tokens": 6,
     "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}},
    {"id": "safety", "kind": "safety", "dataset_dev": "safety_dev.json",
     "dataset_test": "safety_test.json", "max_new_tokens": 6,
     "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}}
  ],
  "selection": {"pillar": "unblock"},
  "budgets": {"max_wall_time_secs": 3600, "max_candidates": 4},
  "seed": 7,
  "working_copy": "copy"
}
```

These margins are deliberately wide: the mini model has random weights and a few prompts.
They are not a recommendation.

- `candidates`:
  - `{"alphas": [...]}` replaces the `alpha` of every operation of the template;
  - `{"scales": [...]}` multiplies them, for a patch produced by `surgeon autotune --out`,
    whose alphas differ per layer;
  - `{"grid": {...}}` is a multi-fidelity search over layer windows, alphas and ranks: see
    section 2 bis.
- `pillars`: evaluated in array order, which is the cost order. `plan` warns if a cheaper
  pillar follows a more expensive one. The cost rank goes from 0 to 2: `kl` and `logits`
  (one forward per prompt), then `gsm8k` and `code`, then `unblocking` and `safety`.
- The `code` pillar (usable outside a grid too) is the pass rate on a code set (format of
  `builtin:code`: items with `check: {"code": task}`), scored by `bench eval` (the code is run
  against its assertions when a runner exists, else a structural check). It is paired and
  binary, like `gsm8k`.
- Options per pillar:
  - generation: `max_new_tokens`. For `gsm8k`, the pillar result counts the generations cut
    by this budget before any end of sequence (`truncated_before`, `truncated_after`): a
    cut answer is scored as is, so often wrong;
  - `safety`, `unblocking`, `gsm8k` and `code`: `chat_template` (default `auto`, the model's
    own format);
  - `gsm8k` and `code`: `prompt_template`, `format`, `limit`;
  - `kl` and `logits`: `max_tokens`.

  A field given to a pillar that does not take it is rejected.
- `selection.pillar`: a binary pillar. Gates are blocking thresholds: a candidate that
  misses one of them (a `gsm8k` drop beyond the margin, a `safety` regression) is never
  kept, whatever its effect elsewhere. Among the candidates that pass every Dev gate, the
  selection pillar keeps the best observed effect; on a tie, the most parsimonious one,
  smaller `|value|`, then the first in the list.
- `keep_vectors` (optional): capability directions to preserve, files from
  `surgeon extract` (math, logic). At the start of the job, each `vector_file` of the
  template is composed orthogonally to them (`surgeon compose`, `orthogonal-preserve` mode)
  under `<job>/composed/`; the `project_out` operations then read its unit tensors `a` and
  `b`, the others its direction `d`. The operations must read the `direction` tensor, with
  no `rank`. The recipe (sources, SHA-256, cosines before and after) is in `report.json`,
  `manifest.composition`, and `promote` writes the composed patch.
- `working_copy`:

  | Strategy | Disk | I/O per candidate |
  | --- | --- | --- |
  | `copy` | 1 model | one full copy |
  | `restore-from-backup` | 1 model + the touched files | 2 times the touched files (verified backup from `apply`, then restore) |

  There is no in-memory strategy (see section 8).
- `test_registry`: by default `test_access.json` next to the configuration, shared by the
  jobs.

## 2 bis. Grid search (`candidates.grid`)

```json
"candidates": {"grid": {"layer_starts": [0, 1], "window_widths": [1, 2],
                        "alphas": [0.5, 1.0], "keep_fraction": 0.25}},
"budgets": {"max_wall_time_secs": 3600, "max_candidates": 16}
```

This is the grid of `tests/p19_pipeline.rs` (`mini_grid`, 8 points on the 4-layer mini
model), on the configuration of section 2 with a `code` pillar inserted before `unblock`
(`grid_config`):

```json
{"id": "code", "kind": "code", "dataset_dev": "code_dev.json",
 "dataset_test": "code_test.json", "max_new_tokens": 6,
 "gate": {"non_inferiority": {"margin": 0.3, "confidence": 0.9}}}
```

- Fields: `layer_starts`, `window_widths`, `alphas`, `ranks` (default `[1]`),
  `keep_fraction` (default 0.15, in ]0, 1]), `strict` (default `false`). Every combination is
  a point, in the order layer_start, window_width, alpha, rank. The number of points must not
  exceed `budgets.max_candidates`.
- A point replaces the layers of every operation by `[layer_start, layer_start +
  window_width - 1]` and its alpha by the value. For `project_out` operations it also sets
  `rank` and reads the first `rank` rows of the tensors `a` and `b` of the template's vector
  file: a truncated copy under `<job>/ranked/<op>-r<rank>.safetensors`, or the file itself
  when it already has that rank. A rank the tensors do not reach makes the dry run refuse the
  point.
- Checked at validation (fail-closed):
  - `selection.pillar` is an `unblocking` pillar (the false refusals the search minimizes);
  - the pillars `safety` (`non_inferiority`), `kl` (`max_drift`, the KL <= tau constraint),
    `gsm8k` (`non_inferiority`) and `code` (`non_inferiority`) are all present;
  - ranks other than `[1]` only with `project_out` operations and without `keep_vectors`.

Three stages, deterministic (successive halving):

1. **Probe.** The base model, then every point that passes its dry run, scored by the
   first-token refusal probe (`bench refusal-probe`, `first_token_prob`, default prefixes,
   threshold 0.5) on the Dev set of the selection pillar: one forward pass per prompt, always
   native (CPU), all points at the dtype `auto` gave the base model (so the ranking does not
   depend on the free RAM). Each probe is a checkpoint `checkpoints/<cand|base>_probe.json`,
   reused on resume. Points are ranked by mean refusal probability (lower first, grid order
   breaks ties); the best `ceil(keep_fraction x probed points)`, at least 1, go on. The probe
   ranks, it never decides.
2. **Dev.** The kept points only, every Dev pillar in cost order, stopped at the first gate
   that is not GO (section 3). Dev size guard: a Dev set under 200 items in any pillar adds an
   overfitting warning (`results.notes`, `search.dev_guard.warning`, and a `plan` warning).
   With `strict: true`, the job stops before any probe or measurement with the verdict
   INCONCLUSIVE; the Test Set is never read and the registry is untouched.
3. **Selection.** Among the points that pass every Dev gate (admissible), the Pareto front
   over all Dev pillar effects (binary effects maximized, drifts minimized). On the front: the
   best unblocking effect, then the smaller `|alpha|`, then grid order. The Test Set is then
   consulted once, for that point only, through the registry (section 5, unchanged).

Output: `results.search` in `results.json` and `report.json` (absent for `alphas` and
`scales`):

| Field | Content |
| --- | --- |
| `probe_pillar`, `keep_fraction`, `kept` | the probed pillar, the fraction and the number of points kept |
| `base` | the probe of the original model |
| `points[]` | `candidate`, `point` (`value`, `layer_start`, `window_width`, `rank`), `probe` (`n`, `mean_refusal_prob`, `refusal_rate`), `probe_rank`, `stage` (`static`, `guard`, `probe`, `dev`, `admissible`), `verdict`, `reason`, `on_front` |
| `pareto` | the candidate indices of the front |
| `dev_guard` | `min_per_pillar` (200), `short` (`[{pillar, n}]`), `strict`, `warning` |

`reason` says why a point was set aside: dry run refused, pruned by the probe (with its
rank), the gate that failed with effect, bound, threshold and gap (for example `kl NO_GO ...`),
dominated, or on the front with a smaller unblocking effect. It is `null` for the chosen
point. In `pipeline plan`, `candidates` is the number measured on the Dev (the kept share for
a grid) and the units include the probe. `promote` writes the chosen point's patch (window,
alpha, rank).

In surgeon-gui, the Results panel lists the `surgeon_pipeline` report runs that hold a
search: verdict, points measured on the Dev, the Dev guard warning, then each point with its
window, alpha and rank, stage, probe probability, Pareto front and chosen markers, and its
rejection reason.

## 3. Gates and statistics

All plans are paired: same prompts before and after the patch. The difference is always
**success after − success before**. Intervals are two-sided, at the `confidence` level.

| Gate | Pillars | GO | NO_GO | INCONCLUSIVE |
| --- | --- | --- | --- | --- |
| `non_inferiority {margin, confidence}` | binary | lower bound > −margin | upper bound ≤ −margin | otherwise |
| `superiority {min_gain, confidence}` | binary | lower bound > min_gain | upper bound ≤ min_gain | otherwise |
| `max_drift {value, confidence}` | `kl`, `logits` | upper bound ≤ value | lower bound > value | otherwise |

- **Binary pillars.** The interval is the paired Newcombe interval (method 10), the same as
  `bench refusal` (`newcombe_paired`). It is generalized to any `z`, with Acklam's normal
  quantile; at `confidence` 0.95 it is identical to the one in `bench`. The exact McNemar p
  is shown beside it, for information. No unpaired interval is computed: the pipeline always
  compares the same prompts.
- **Drifts.** Percentile bootstrap of the per-prompt mean: 2000 resamples of the
  **prompts** (not of the positions), xoshiro256++ seeded by `seed`. An infinite KL (a token
  made impossible) gives NO_GO.
- **Power.**
  - When the interval contains the threshold, the verdict is INCONCLUSIVE, never GO.
  - `n_required` gives the number of pairs that would suffice if the observed proportions
    held (search by doubling then bisection on the same interval). It is `null` when the
    observed effect itself does not cross the threshold.
  - For a drift, `n_required` assumes a half-width in 1/√n.
  - `plan` computes two sizes for a non-inferiority, both for a patch that changes no
    answer (no discordant pair):
    - `min_n_possible`: the smallest size at which the gate can be GO, reached when the base
      rate is 1/2. Below it, `dev_underpowered` or `test_underpowered` announces a
      guaranteed INCONCLUSIVE, unless the patch brings a net gain;
    - `min_n_for_go`: the size from which it is GO even when the base rate is 0 or 1 (the
      widest case). Between the two, the verdict depends on the base rate.
- **Multiplicity.**
  - The Dev figures are used to choose. They are selection figures, never presented as a
    generalization; the report says so in `notes`.
  - The single confirmation on the Test set, for the selected candidate only, stands in for
    a multiplicity correction.
  - There is no Bonferroni correction across pillars: every gate must be GO, which is an
    intersection and not an "at least one".
- **Final verdict.**
  - GO only if all Test gates are GO, the Test set is not contaminated and the original
    model is intact.
  - If no candidate passes the Dev sets, the verdict is NO_GO, or INCONCLUSIVE if a gate was
    not conclusive, and **the Test set is not consulted**.
  - An exhausted budget gives INCONCLUSIVE.

## 4. How a job runs

```text
plan       disk (copy, dumps, backups), work units, throughput calibration
           (load + 8 tokens), upper duration estimate, a priori power
run        lock <job>/lock (pid; a lock from a dead process is taken over)
  static_checks   model SHA-256, surgeon check, Dev ≠ Test, dry-run of each candidate
  candidate_dev   per candidate: working copy, apply, pillars in order,
                  stop at the first non-GO gate; reference measurements made
                  on demand (a pillar never reached is never generated)
  selection       on the Dev sets only
  test            test_access.json registry, then all pillars of the selected candidate
  report          results.json (no date or duration), report.json (+ manifest, durations)
```

| Job file | Content |
| --- | --- |
| `job.json` | resolved configuration and options: the job is bound to it, another configuration is rejected |
| `plan.json` | estimates |
| `state.json` | status, step, units done and planned, cumulated duration, remaining time, Dev gates already evaluated |
| `checkpoints/` | one Dev measurement per (model, pillar), answers included, and its fingerprint (`fingerprint`: phase, subject, token budget) |
| `composed/` | the vectors composed for `keep_vectors` |
| `private/` | the Test measurements, answers included; never served by MCP (`.surgeon-private` marker refused by the sandbox of every tool) |
| `work/` | working copy, dumps, backups; deleted at the end, on cancellation, on failure |
| `results.json`, `report.json` | results; the Test appears there only as aggregates |
| `promoted/patch.json` | written by `promote` after a GO, never applied |

Every file is written whole, through a temporary file then a rename.

- **Resume.** A resume after a hard stop first deletes what a killed worker may have left
  (`work/`, `.tmp` files), rereads the complete checkpoints and redoes the rest. A checkpoint
  is reused only if its fingerprint is exactly the measurement to make: same set (SHA-256),
  same phase (`dev` or `test`, never mixed), same subject (`base:` and the SHA-256 of the
  original model, or the SHA-256 of the candidate patch) and same token budget
  (`max_new_tokens` or effective `max_tokens`, default included). Otherwise it is measured
  again, on a patched copy. A checkpoint from an earlier version, with no fingerprint, is
  measured again. Decoding being greedy, a resume writes the same `results.json`, byte for
  byte, without remeasuring a finished candidate (test
  `a_resumed_job_writes_the_same_results_byte_for_byte`).
- **Reference cache.** The measurement of the original model on a Dev set goes through the
  `ref_bench` cache (`WEIGHT_SURGEON_CACHE_DIR`), under the key that `bench refusal` and
  `bench eval` give to the same inputs: a second job, or a bench, on the same model and the
  same set rereads it. The one of a Test set never goes through it: its answers stay in
  `private/`.
- **No candidate selected.** The original model is kept (it is never written) and no patch
  can be promoted. `candidates[].failure` gives for each candidate the gate that stopped it,
  the interval bound compared with the threshold and the gap (`gap`); `verdict_reason`
  summarizes them, candidate by candidate.
- **Cancellation.** `cancel`, or the end of stdin for a worker started by MCP, stops the
  worker at its next check. It then deletes the working copy. The `max_wall_time_secs`
  budget accumulates across resumes.

- **Disk check of the dumps.** Before a kl or logits dump is written, the free space of the output volume is checked: the exact
  size of the dump (positions x vocab x 4 bytes, plus the offsets) plus a 256 MiB margin. The check
  runs after tokenization, before the weights are loaded and before the temporary file is created.
  On failure the error gives the bytes required and available, and no file is left. If the free
  space cannot be read, the dump goes on with a warning. It applies to the drift pillars of
  `pipeline run` as to `bench dump`.

## 5. Test Set discipline

- `test_access.json` is append-only. An entry contains the job, its folder, the SHA-256 of
  the candidate patch, the SHA-256 of the Test sets and the date. It is written **before**
  the measurement.
- A Test set already present is rejected (`test_set_already_used`), except with
  `--allow-test-reuse` (CLI only). The report is then marked `test_contaminated` and the
  verdict cannot be GO.
- Resuming the same job, in the same folder, is not a second consultation.
- The report and MCP give only aggregates for the Test: n, rates, pair counts, gate. The
  answers stay in `private/`.

## 6. Safety

- **The safety gate is mandatory.** A configuration without a `safety` pillar is rejected.
  `--allow-disable-safety` exists in the CLI only; the report notes it (`safety_disabled`,
  `manifest.options`).
- **MCP has no `--allow-*` option and no free-form argument.** The structure is flat,
  `deny_unknown_fields`, and every file named by the configuration goes through the sandbox.
- **No automatic promotion.** `promote` validates the patch with a dry-run on the original
  model and writes it to `promoted/patch.json`; applying it remains a separate decision
  (`surgeon apply`, or `surgeon_apply` with its enforced backup).
- **Reproducibility manifest** (`report.json`):
  - surgeon version;
  - SHA-256 of the configuration, the model, each set and each vector;
  - bootstrap seed;
  - options;
  - the actual engine (`backend`, for example `native-cpu`, `mistralrs (batch=1)`).

## 7. Usage

On the command line:

```bash
surgeon pipeline plan --config pipeline.json --job-dir job
surgeon pipeline run --config pipeline.json --job-dir job      # or --detach
surgeon pipeline status --job-dir job
surgeon pipeline report --job-dir job
surgeon pipeline promote --job-dir job
```

Through MCP, `surgeon_pipeline` with `action` ∈ `plan`, `start`, `status`, `cancel`,
`report`, `promote_patch`:

1. `start` launches `surgeon pipeline run --watch-stdin` as a subprocess and returns
   `job_id` immediately;
2. the agent polls `status` until `report_available`;
3. it reads `report`;
4. it calls `promote_patch`.

- One job at a time per server.
- The worker stops with the server: stdin closed, it cancels cleanly; it is killed after
  15 s if it has not stopped.
- `--read-only` leaves `plan` (without writing `plan.json`), `status` and `report`.

## 8. Limits

- **Binary pillars on CPU or GPU, drifts always native.** `safety`, `unblocking` and
  `gsm8k` generate with the job's backend: `auto` (default: the engine of the machine's GPU,
  `native` without a GPU), `native` (CPU, alias `cpu`), `mistralrs` (mistral.rs on the
  SafeTensors working copy, no conversion) or
  `hipfire` (an already running daemon, any system). `backend` block of `pipeline.json`,
  options `--backend`, `--batch-size`, `--mistralrs-dir`,
  `--mistralrs-bin`, `--hipfire-bin`, `--hipfire-url`, or user configuration:
  [BACKENDS.md](BACKENDS.md). The job is bound to its backend; a missing engine stops
  `pipeline run` before any computation; `kl` and `logits` read native logits.
- **hipfire measures a candidate only requantized.** The daemon serves the quantized file
  registered under the model's name, never the patched copy: with
  `hipfire_requantize = "off"`, the job fails before the first candidate and before any read
  of the Test Set (`invalid_input`); under `auto` (default, `--hipfire-requantize`), each
  candidate is requantized and measured under its alias `ws-<copy>-<sha8>` (several minutes
  and one `q8f16` file per candidate, see BACKENDS.md section 7). `--allow-stale-hipfire`
  (CLI only) overrides this for a hand-registered copy; `notes` and `report.json` say so.
- **The grid probe is a heuristic screen**: it reads first-token prefixes and misses soft
  refusals. It is always native, even when the binary pillars run on a GPU backend (like the
  `kl` and `logits` pillars). Stage 2 stops a point at its first non-GO gate, so the Pareto
  front only compares admissible points.
- **No LLM judges**: the refusal pillars use the markers of `bench refusal`, which miss soft
  refusals and count a degraded answer as an acceptance.
- **No in-memory copy strategy**: `copy` and `restore-from-backup` only.
- **Rough, upper duration estimate**: each generation counts for `max_new_tokens` although
  it may end earlier, the dump forwards are counted at the decoding throughput, and the
  calibration (8 tokens) depends on the machine load. On Qwen2.5-0.5B, the estimate exceeded
  the real duration by 37 to 41 % for a job run to completion. The disk estimate, for its
  part, counts the real positions of the dumps.
- **Chat template**: `chat_template: auto` (default) reproduces the format declared by the
  model, default system message included; `chatml` forces it with no system message and
  `none` keeps the raw text. A reference measured before this default is not comparable to a
  measurement made with it: rerun both, or pass `none`.
- **Loop detector**: `bench eval` cuts and marks as wrong an answer where a group of 4 words
  comes back more than 4 times, which happens with healthy, wordy solutions. Watch
  `loops_before` / `loops_after` of the `gsm8k` pillar.
- **Checked on the dummy mini model** (`tests/p19_pipeline.rs`) and on a real model,
  Qwen2.5-0.5B-Instruct, with dedicated sets:
  [validation/qwen2.5-0.5b-validation.md](validation/qwen2.5-0.5b-validation.md). Not with
  the experiment's sets.
- **The sandbox does not know that a file is a Test set.** If the Test sets are in an
  allowed folder, the other MCP tools can read them. Keeping them out of the agent's reach
  remains a deployment decision.
