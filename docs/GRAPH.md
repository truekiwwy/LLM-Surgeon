# `surgeon graph`: spectral graph of the writes and reads of the residual stream

This document describes what `surgeon graph` does, the exact formulas it implements, the
`graph.json` schema, the output formats, the cache and the known limits. The reference code
is `src/graph/`; the building blocks it reuses are cited along the way.

## 1. Principle

A transformer model adds directions to the residual stream (the *writes*) and later reads
other directions from it (the *reads*). `surgeon graph` approximates each matrix involved by
a subspace of rank `r`, then measures the alignment between each write and each **later**
read in the causal order of the model. The result is a weighted directed graph, exportable
as JSON, DOT, Mermaid and CSV.

The graph is structural: it does no forward pass, uses no activation or prompt, and depends
only on the weights, the requested rank and the seed. Two runs with the same arguments
produce identical bytes, whatever the number of threads.

### 1.1 Nodes

| Role | Direction | Tensor(s) | Basis |
| --- | --- | --- | --- |
| `embed` | writer | `embed_tokens.weight` / `token_embd.weight` | right singular vectors `V` (rows are stream directions) |
| `attn_out` | writer | `o_proj.weight` / `attn_output.weight` | left singular vectors `U`, transposed (columns are stream directions) |
| `mlp_out` | writer | `down_proj.weight` / `ffn_down.weight` | same as `attn_out` |
| `q`, `k`, `v` | reader | `q_proj`, `k_proj`, `v_proj` / `attn_q`, `attn_k`, `attn_v` | right singular vectors `V` (rows read the stream) |
| `gate`, `up` | reader | `gate_proj`, `up_proj` / `ffn_gate`, `ffn_up` | same |
| `lm_head` | reader | `lm_head.weight` / `output.weight` | same |

Names are resolved by `arch::resolve` (roles of `ArchSpec`) completed by local suffix
patterns, because `ArchSpec` does not yet describe `q/k/v/lm_head`. A missing `lm_head`
when the embeddings are tied is synthesized from `embed_tokens`/`token_embd` and reported in
`model.tied_lm_head`.

A fused MoE tensor `[experts, out, in]` is split into one node per expert
(`L3.gate.e0`, `L3.mlp_out.e1`, ...). The router (`gate_inp`, `router`) is excluded: it does
not read a residual direction, and it is listed in `model.skipped`.

### 1.2 Causal order

`seq` is the structural time of the node:

| Node | `seq` |
| --- | --- |
| `embed` | `0` |
| `q`, `k`, `v` of layer `L` | `4L + 1` |
| `attn_out` of layer `L` | `4L + 2` |
| `gate`, `up` of layer `L` | `4L + 3` |
| `mlp_out` of layer `L` | `4L + 4` |
| `lm_head` | `4 * layers + 1` |

For an architecture with parallel blocks (`spec.parallel_block`, for example GPT-J), the
`gate`/`up` reads share the time of `q/k/v` (`4L + 1`) and `mlp_out` shares that of
`attn_out` (`4L + 2`). A normal edge exists only if `source_seq < target_seq`: a write cannot
influence a read that has already run.

MoE structural edges go from `gate`/`up` of expert `e` to `mlp_out` of the same expert `e`.
They have no alignment and no spectral weight (`structural: true`) and are always emitted,
regardless of `--edges` and `--min-alignment`.

## 2. Spectral metrics and certified bounds

Each matrix `A` (of size `m x n`) is streamed by `NodeSource` then decomposed by the shared
randomized SVD (`surgery::rsvd`, Halko-Martinsson-Tropp): `k = r + oversample` columns (by
default `32 + 8 = 40`), `p = --power-iters` power iterations (2 by default), explicit seed.
The factors are sign-normalized; sums are done in index order, which makes the result
independent of the number of threads.

One linear pass per matrix (row blocks in parallel, pairwise merge of the moments in the
Pébay way, deterministic whatever the number of threads) computes `||A||_F`, the kurtosis,
the per-channel statistics, the number of non-finite values and `zeros` (exact zeros among
the finite entries). The SVD also provides two **exact** quantities computed during the
sweep:

- `||A||_F^2`, the sum of the squares of all entries;
- `rho = ||Q^T A||_F^2 / ||A||_F^2`, the energy captured by the randomized range `Q`.

We write `tau = 1 - rho` for the uncaptured tail energy and `||A||_F sqrt(tau)` for its norm.
All the bounds below follow from it, without assuming that the randomized singular values
are exact.

### 2.1 Energy and error

- `energy = sum_{i<=r} sigma_i^2 / ||A||_F^2`
- `residual_energy = 1 - energy`
- `range_energy = rho`
- `rel_error = ||A - U_r S_r V_r^T||_F / ||A||_F`
- `singular_values`: the `r` estimated singular values, sorted.

### 2.2 Certified `sigma1`

The largest estimated singular value `s1` is a lower bound (the Ritz values of an
orthonormal range do not exceed `sigma1(A)`), and the tail bounds the rest from above:

- `sigma1 = s1`, `sigma1_lower = s1`
- `sigma1_upper = s1 + ||A||_F sqrt(tau)`

With the exact fallback (section 2.4), the three fields are equal to the exact value.

### 2.3 Stable rank `D_spec`

`D_spec = ||A||_F^2 / sigma1^2` (stable rank). The certified interval is:

- `d_spec_lower = ||A||_F^2 / sigma1_upper^2`
- `d_spec = d_spec_upper = ||A||_F^2 / s1^2`

### 2.4 Effective rank by energy entropy

Let `p_i = sigma_i^2 / sum_{j<=r} sigma_j^2` over the captured spectrum, `H = -sum p_i ln p_i`,
`e = energy`, `t = 1 - e`, `d = min(m,n) - r`. The renormalized contribution of the captured
spectrum is `H_c = e H - e ln e`. The two requested extremes are:

- tail **packed** into a single mass: `H_lower = H_c - t ln t`
- tail **spread** uniformly over `d` directions: `H_upper = H_lower + t ln d`

then `erank_energy_lower = exp(H_lower)`, `erank_energy_upper = exp(H_upper)`, clamped to
`[0, min(m,n)]`. If `d = 0` or `t = 0`, the two bounds coincide. With an exact spectrum
(`full_spectrum: true`), the bound is `exp(H)` of the whole spectrum.

The L1 effective rank, `erank_l1 = exp(H(sigma / ||sigma||_1))`, is computed only with the
exact spectrum: it has no certified bound from a truncated spectrum, so it is `null`
otherwise. The exact spectrum is only a **fallback**: it is computed only when
`min(m,n) <= rank + oversample + 4` (and `min(m,n) <= 1024`), by a full-rank randomized SVD
of the smaller side, without an f64 copy of the matrix. The old dense spectrum (Gram and
Jacobi) is gone: it cost about 80 s per 896x896 matrix. `--full-spectrum-max-dim` is still
accepted for compatibility but has no effect.

## 3. Write -> read alignment

Let `B_w` (`r_w x hidden`) and `B_r` (`r_r x hidden`) be the orthonormal bases of the writer
node and the reader node, and `r = min(r_w, r_r)`. We form `C = B_w[:r] B_r[:r]^T`
(`r x r`).

| Field | Formula | Reading |
| --- | --- | --- |
| `alignment` | `||C||_F^2 / r` | mean overlap of the two subspaces, in `[0, 1]` |
| `chance` | `r / hidden` | expected alignment of two independent subspaces |
| `alignment_norm` | `(alignment - chance) / (1 - chance)` | above 0: more aligned than chance; below 0: less |
| `coupling` | `hidden * sum_{i,j} e_i^w e_j^r C_ij^2` | energy-weighted overlap; 1 = chance level |
| `cos_theta` | `sigma_max(C)` | cosine of the smallest principal angle, in `[0, 1]` |

The energy weights are `e_i = sigma_i^2 / sum_j sigma_j^2` of the node. `coupling` is capped
at `hidden`. `sigma_max(C)` is estimated by 16 deterministic power iterations on `C^T C`
(uniform starting vector), which avoids a full SVD of the small matrix `C` and stays
reproducible.

`--edge-weight alignment` (default) uses `alignment` as `weight`; `coupling` uses
`coupling`. The other fields stay present in `graph.json` and `edges.csv`.

## 4. Per-channel statistics

The moments (mean, `M2`, `M3`, `M4`) are computed in **one pass** by the Pébay update, in
row-major order. The reported kurtosis is the population kurtosis `n M4 / M2^2` (normal
distribution: 3); `kurtosis_excess = kurtosis - 3`. The computation does not depend on the
number of threads.

The channel axis is always the residual axis: columns for `embed` and the readers, rows for
`attn_out` and `mlp_out`. For each channel:

- L2 norm, median and maximum (`channels.norm_median`, `norm_max`, `norm_argmax`);
- kurtosis over the channel values (`channels.kurtosis_max`);
- `channels.outliers`: channels whose kurtosis exceeds `--kurtosis-threshold`
  (default 10).

`global.outlier_channels` is the sorted union of these indices over all nodes. A node is
marked as an outlier (octagon in DOT, class `outlier` in Mermaid) if its global kurtosis
exceeds the threshold or if one of its channels is an outlier. Non-finite values (NaN,
infinity) are counted in `non_finite` then replaced by zero before the SVD and the
statistics.

## 5. `--vector`: written and read energy

`--vector` reads a vector of size `hidden` (JSON `[f32]` or a raw `.bin` file of
`4 * hidden` bytes, little-endian). For a writer, `e_write = ||B_w v||^2 / ||v||^2`; for a
reader, `e_read = ||B_r v||^2 / ||v||^2`. This is the fraction of the vector's energy
captured by the node's subspace, in `[0, 1]`. The fields are `null` without `--vector`, and
`e_write`/`e_read` are mutually exclusive depending on the node type.

## 6. Edge selection

For each strictly causal writer -> reader pair, the similarity is computed. The following
are then kept:

- `--edges adjacent` (default): from `embed`, all the reads of layer 0; from a writer of
  layer `L`, the later readers of the same layer and all the readers of layer `L+1`; from a
  writer of the last layer, `lm_head`.
- `--edges all`: all causal pairs.
- `--edges topk:N`: all adjacent edges, plus the `N` strongest non-adjacent pairs of each
  writer (sorted by `weight`, then by names to break ties).
- `--min-alignment X`: drops the edges whose `alignment < X` (no edge if `X > 1`). The
  filter applies before `topk` and does not touch structural edges.

Edges are sorted by `(source_seq, target_seq, source, target)`, so the order is stable and
reproducible.

## 7. Outputs

`--format` accepts a comma-separated list among `json`, `dot`, `mmd`, `csv`, `ndjson`
(default `json`; a repeated format is written only once). Without `--out-dir`, nothing is
written: the envelope contains only a bounded summary (200 nodes, the 20 strongest edges).
With `--out-dir`, the files are created in that folder:

| File | Content |
| --- | --- |
| `graph.json` | full report, schema `surgeon schema --kind graph` |
| `graph.dot` | Graphviz: one cluster per layer, legend, logarithmic node size, outlier octagons, colored RGBA edges |
| `graph.mmd` | Mermaid `flowchart LR`: hexagonal nodes, `classDef`, one `linkStyle` per edge |
| `matrices.csv` | one row per node, all the metrics |
| `edges.csv` | one row per edge, all the alignment fields |
| `graph.ndjson` | `GraphPatch` stream: `snapshot`, then the `update` to the model with `--baseline`; opened and followed by `surgeon-gui` (sections 7.3 and 7.7) |

Writes are safe: the target folder is created, each file is written to an exclusive
temporary file then renamed; a symbolic link or an existing file is refused without
`--overwrite`.

### 7.1 `graph.json`

The schema is generated from `GraphReport` (`src/graph/output.rs`) and printed by
`surgeon schema --kind graph`. Top-level fields:

- `schema_version` (1), `tool` (`name`, `version`);
- `model`: `path`, `sha256` (SHA-256 of the whole model, or `fast-...` with
  `--fast-hash`), `hash_mode` (`sha256` or `fast`), `format`, `architecture`,
  `arch_source`, `hidden`, `layers`, `tied_lm_head`, `tensor_count` (number of kept nodes),
  `total_weight_bytes` (sum of the unique tensors of the graph), `skipped`, `warnings`;
- `parameters`: `rank`, `oversample`, `power_iters`, `seed`, `full_spectrum_max_dim`
  (obsolete, no effect, repeated for compatibility), `edge_mode`, `min_alignment`,
  `edge_weight`, `vector`, `kurtosis_threshold`, `color_scale`, `palette`, `max_nodes`,
  `formats`;
- `global`: `nodes`, `edges`, `structural_edges`, `layers`, `hidden`,
  `outlier_channels`, `kurtosis_median`, `kurtosis_max`, `mean_erank_energy_lower`,
  `mean_erank_energy_upper`, `full_spectrum_nodes`, `non_finite_values`, `warnings`;
- `nodes[]`: `id`, `role`, `kind` (`writer`/`reader`), `layer`, `expert`, `tensor`,
  `dtype`, `weight_bytes`, `rows`, `cols`, `seq`, `metrics`, `pos_column`,
  `pos_constellation` (precomputed 3D positions, section 7.6);
- `edges[]`: `source`, `target`, `writer_role`, `reader_role`, `source_seq`,
  `target_seq`, `layer_gap`, `rank_used`, `alignment`, `chance`, `alignment_norm`,
  `coupling`, `cos_theta`, `weight`, `structural`;
- `baseline_diff` (with `--baseline` only, section 7.4).

`metrics` contains `rows`, `cols`, `rank`, `frobenius_norm`, `energy`,
`residual_energy`, `range_energy`, `rel_error`, `sigma1`, `sigma1_lower`,
`sigma1_upper`, `d_spec`, `d_spec_lower`, `d_spec_upper`, `erank_energy_lower`,
`erank_energy_upper`, `erank_l1`, `full_spectrum`, `kurtosis`, `kurtosis_excess`,
`channels` (`count`, `norm_median`, `norm_max`, `norm_argmax`, `kurtosis_max`,
`outliers`), `e_write`, `e_read`, `non_finite`, `zeros`, `singular_values`.

There is no timestamp and no duration in `graph.json`: the report is reproducible from the
SHA-256, the parameters and the version. The only non-deterministic field of the human
envelope is the time shown by `[GRAPH]`.

### 7.2 Real example (dummy mini-model)

Model `qwen2-mini` (4 layers, `hidden = 16`, 30 nodes), rank 8, full spectrum:

```json
{
  "global": {"nodes": 30, "edges": 45, "structural_edges": 0, "layers": 4, "hidden": 16,
             "outlier_channels": [], "kurtosis_median": 1.8017, "kurtosis_max": 1.9933,
             "mean_erank_energy_lower": 11.1480, "mean_erank_energy_upper": 11.1480,
             "full_spectrum_nodes": 30, "non_finite_values": 0, "warnings": []},
  "nodes": [{"id": "L0.q", "role": "q", "kind": "reader", "layer": 0, "expert": null,
             "seq": 1, "metrics": {"rank": 8, "range_energy": 0.992031, "sigma1": 1.568934,
             "sigma1_upper": 1.568934, "d_spec": 5.544339, "erank_energy_lower": 9.979089,
             "erank_energy_upper": 9.979089, "erank_l1": 12.669927, "full_spectrum": true,
             "kurtosis": 1.833897, "channels": {"count": 16, "outliers": []}}}],
  "edges": [{"source": "L0.attn_out", "target": "L1.q", "source_seq": 2, "target_seq": 5,
             "layer_gap": 1, "rank_used": 8, "alignment": 0.514508, "chance": 0.5,
             "alignment_norm": 0.029016, "coupling": 0.864564, "cos_theta": 0.995427,
             "weight": 0.514508, "structural": false}]
}
```

`graph.dot` (excerpt):

```dot
"L0_attn_out" [label="L0.attn_out\nmodel.layers.0.self_attn.o_proj.weight\nerank 10.0-10.0\nkurt 1.8", shape=box, style="filled", fillcolor="#f5851846", color="#555555", width=0.69, height=0.69];
"L0_attn_out" -> "L1_q" [color="#fce1d1d7", penwidth=2.28, label="0.515"];
```

`graph.mmd` (excerpt):

```mermaid
flowchart LR
    embed{{"embed<br/>writer<br/>erank 14.0-14.0"}}
  subgraph layer_0["layer 0"]
    L0_k{{"L0.k<br/>reader<br/>erank 10.1-10.1"}}
    L0_q{{"L0.q<br/>reader<br/>erank 10.0-10.0"}}
  end
  embed -->|"0.546"| L0_k
  embed -->|"0.522"| L0_q
  classDef writer fill:#4c78a8,stroke:#26445f,color:#ffffff
  classDef reader fill:#f2f2f2,stroke:#666666,color:#111111,stroke-dasharray:4 3
  classDef outlier fill:#fde0dd,stroke:#d62728,stroke-width:3px,color:#111111
  class embed writer
  class L0_k reader
  class L0_q reader
  linkStyle 0 stroke:#dd715a,stroke-width:3.33px
  linkStyle 1 stroke:#f8bfa4,stroke-width:2.87px
```

### 7.3 Native viewer (`crates/surgeon-gui`)

`surgeon-gui` is a native Rust application (egui, OpenGL rendering), with no HTML and no
browser. It is a member of the root Cargo workspace, like `surgeon-tui` (a single
`Cargo.lock`): its graphics stack does not enter the clean engine tree that
`tests/deps_purity.rs` checks (`cargo tree -p weight-surgeon`).

```bash
cargo run --release --manifest-path crates/surgeon-gui/Cargo.toml -- graph-out/graph.json
cargo run --release --manifest-path crates/surgeon-gui/Cargo.toml -- graph-out/graph.ndjson
mon-orchestrateur | surgeon-gui -      # NDJSON stream on standard input
```

- Input: a `graph.json` (one state), an `.ndjson` (`GraphPatch` stream, section 7.7,
  followed live: lines appended to the file show up) or `-` (NDJSON on standard input). An
  invalid line is reported without stopping the stream.
- Navigation: left-drag to orbit, right-drag to pan, wheel to zoom, `R` to return to the
  initial view; hovering a node shows a compact card (shape, dtype, `sigma1`, effective
  rank); click selects, click on empty space deselects.
- Layout (top bar): `Column` or `Constellation`. Positions are read from `pos_column` and
  `pos_constellation` (section 7.6); the view computes nothing, it interpolates from one
  layout to the other.
- Left panel: text filter (id or tensor), role filters `attn`, `mlp`, `embed` (the graph
  has no normalization node), list of nodes by layer.
- Right inspector: shape, dtype, bytes, `sigma1` and stable rank with their certified
  bounds, effective rank interval, captured energy, kurtosis, `σ1/σmin` when the spectrum
  is complete (otherwise `σ1/σr` over the kept singular values), node warnings, and a
  `Baseline against current` table (`--baseline`) or `Previous state against current`
  (patch of a stream), with the deltas (Δ).
- `Diff Δ`: nodes green when the effective rank increases, red when it drops, plain when
  only the norm changed, dimmed otherwise; intensity follows `|relative_change|` (full at
  10 %). Modified edges are green or red according to the sign of the alignment delta.
- Timeline (stream only): step by step and a slider over the patch history; at the final
  position, the view follows new patches. Nodes touched by the displayed patch are ringed
  in magenta (the color of layers flagged by an agent in `surgeon-tui`).
- `Backend…`: window to set the inference backend (`llama-server`, `hipfire`, `native`,
  `llama_cpp_dir`, `gpu_layers`, `batch_size`), prefilled by
  `detect_hardware_and_backends` and saved in the user `config.toml` that the CLI reads
  (docs/BACKENDS.md). It opens by itself on first start, when that file does not exist yet.
  `hipfire` stays disabled outside Linux, with the reason displayed.

### 7.4 `--baseline`: before/after diff

`--baseline` accepts a model (folder, `.safetensors` or `.gguf`), analyzed in the same run
with the same parameters and the same cache, or an already written `graph.json` (any
`.json` that is not a `*.index.json`), which avoids redoing the SVDs of the reference.
Nodes are matched by `id`, non-structural edges by `(source, target)`. Each delta is
`model - reference`:

| Field | Definition |
| --- | --- |
| `effective_rank_delta` | delta of the midpoint of the interval `[erank_energy_lower, erank_energy_upper]` |
| `norm_delta` | delta of the Frobenius norm |
| `relative_change` | `norm_delta / ‖W_ref‖_F`; ±1 if the reference is zero |
| `sigma1_delta` | delta of `sigma1` when both reports have it |
| `alignment_delta`, `coupling_delta` | deltas of the alignment and the coupling of an edge |
| `relative_change` (edge) | `alignment_delta / alignment_ref` |

A node is `changed` when `|relative_change|` or `|effective_rank_delta| / max(erank_ref, 1)`
reaches `threshold` (1e-3); an edge, when its `|relative_change|` reaches it.
`top_changed_layers` ranks at most 10 layers by the largest `|relative_change|` of a
modified node (`layer` is `null` for the embedding and the head). `only_in_model` and
`only_in_baseline` list the nodes without a counterpart; `warnings` lists the parameters
that differ between the two reports (`rank`, `seed`, etc.), whose effect then mixes with
that of the patch. Two identical models analyzed with the same parameters give exactly zero
deltas.

DOT and Mermaid outline the modified nodes and edges in orange (`#e6550d`), and the DOT
label of a modified node carries `Δ norm` and `Δ erank`.

When `--baseline` is a model, each node is matched to the same tensor of the reference. If
the shape, the dtype, the Gemma norm factor and the stored bytes are identical,
`weight_diff` is 0 without reading the rows and the analysis of the model is reused for the
reference (a copy after a small patch costs about one analysis, not two). Otherwise
`||W - W_ref||_F` is computed in the same linear pass. `baseline_diff.nodes[].weight_diff`
is `null` with a `graph.json` as reference or when the shapes differ. A node is also
`changed` when `weight_diff / ‖W_ref‖_F >= 1e-3`: a rotation that keeps the norm and the
spectrum is therefore seen.

Limit: with a `graph.json` as reference, the deltas come from the reports, not from the
weights, and a rotation that keeps the norm and the spectrum does not show up.

### 7.5 `--fast-hash`

By default, `model.sha256` is the SHA-256 of all the model files, read in full.
`--fast-hash` replaces it with `fast-` followed by the SHA-256 of, for each file: its name,
its exact size, its modification date and three 1 MiB windows (start, which contains the
SafeTensors header, middle, end). `model.hash_mode` is then `fast`. A resize, a rewrite that
changes the date or a change inside a window changes the fingerprint; a same-size change
outside the windows, with the date restored to the same value, does not. The prefix prevents
any confusion with a SHA-256 in the report and in the cache keys, and a copy of the model
has another date, hence another fingerprint.

### 7.6 3D layout engine (`src/graph/layout.rs`)

Each node carries two positions `[x, y, z]` as `f32`, centered on the origin and scaled to
the unit ball (the farthest point is at distance 1):

- `pos_column`: vertical axis following the causal order (`seq`), one angle per role on the
  layer ring, experts spread over wider rings; `embed` and `lm_head` on the axis.
- `pos_constellation`: equilibrium of a 3D Fruchterman-Reingold force model. Start on a
  Fibonacci sphere (distinct points, no randomness), repulsion `K²/d` between all pairs,
  attraction `s·d²/K` along the edges with `s = 0.2 + 0.8 · coupling / max coupling` (0.5
  for a structural edge), weak pull toward the center. The step is adaptive (Hu, 2005): it
  is damped (×0.9) as soon as the force energy rises and recovers ground after 5 decreases
  in a row. It stops when the kinetic energy (mean squared displacement) falls below
  `(10⁻³·K)²`, or at the end of the budget `2·10⁹ / N²` iterations, clamped between 50 and
  1000.

Determinism: the computation uses only `+ - * /` and `sqrt`, correctly rounded in IEEE-754
on all platforms. `sin`, `cos` and the cube root are rewritten (Taylor series, Newton's
method) because the libm of each system can differ on the last bit. Repulsion is
distributed per node across threads, each node summing in a fixed order: the same report
gives the same bits on Windows, Linux and macOS, whatever the number of threads. A test
compares the SHA-256 fingerprint of the bits of a synthetic constellation to a reference
value.

The result of `layout::constellation(n, links)` also reports `iterations`, `energy` and
`converged`. On graphs of 2 to 2000 nodes, the solver converges in 50 to 950 iterations
(from under a millisecond to 0.5 s in release); a chain of 2000 nodes reaches the budget
before the tolerance (`converged: false`). Repulsion stays exact in `O(N²)`, with no
Barnes-Hut approximation.

Reports written before these fields can be read back (`--baseline`) with null positions.

### 7.7 Incremental stream for a GUI (`src/graph/stream.rs`)

To follow a surgery in real time or replay a history, `GraphPatch` describes the graph
state as NDJSON, one JSON object per line (`GraphPatch::to_ndjson`):

```json
{"type":"snapshot","report":{ ...full graph.json... }}
{"type":"update","nodes":[{"node":{ ...NodeReport... },"diff":{"id":"L1.attn_out","relative_change":-0.5, ...}}],"model":{ ... }}
{"type":"update","moves":[{"id":"L2.q","pos_column":[0.1,0.4,-0.2],"pos_constellation":[0.3,-0.1,0.7]}]}
```

- `snapshot`: the full state, at the start of a stream or when the shape changes.
- `update` (`GraphPatch::between(prev, next)`) carries only what changed; each field is
  omitted when empty:
  - `nodes`: the nodes whose analysis changed, with `diff`, the `NodeDiff` against the
    previous state (same fields and same threshold as `--baseline`);
  - `moves`: the nodes whose positions alone moved (`NodeMove`);
  - `edges`: the modified edges;
  - `model` and `global` when they differ (fingerprint, aggregates and warnings).
- A different set of nodes or edges, other parameters or another `baseline_diff` give a
  `snapshot`.
- `GraphPatch::apply(&mut report)` replays a patch. An `update` that names an unknown node
  or edge is refused without changing anything: the receiver must ask for a `snapshot`
  again. Replaying the patches in order rebuilds each state exactly.

**On the command line.** `surgeon graph --format ndjson --out-dir <folder>` writes
`graph.ndjson` (`stream::history`):

- without `--baseline`, one line: the `snapshot` of the model;
- with `--baseline`, two lines: the `snapshot` of the reference, then the `update` to the
  model. Neither state carries `baseline_diff`: the per-node `diff` entries of the update
  are that comparison. The reference takes the `formats` of the run (they describe the
  export, not the analysis), so a `graph.json` exported with other formats still gives an
  `update` and not a second `snapshot`.

Replaying `graph.ndjson` gives the `graph.json` of the same run, minus `baseline_diff`.

```bash
surgeon graph --model patched --baseline before/graph.json --format json,ndjson --out-dir after
```

**IPC bridge (`surgeon-tui`, `surgeon-gui`).** Two commands relay these lines from a
producer (an orchestrator) to consumers, with no HTML and no link to the library:

```text
{"cmd":"graph_patch","patch":{"type":"snapshot","report":{...}}}  -> {"ok":true,"patches":1}
{"cmd":"graph_patch","patch":{"type":"update",...}}               -> {"ok":true,"patches":2}
{"cmd":"graph_stream"}                                            -> {"ok":true,"patches":[...]}
```

A `snapshot` resets the relay; an `update` received before any `snapshot` is refused
(`ok: false`). `graph_stream` returns the last `snapshot` and the `update` entries received
since, to be applied in order. The TUI checks only the `type` of each patch: full
validation is that of `GraphPatch::apply` on the consumer side.

`surgeon-gui` opens `graph.ndjson`, replays the patches there and follows the lines that an
orchestrator appends as it goes (section 7.3).

## 8. Cache, resume, estimate, cancellation

The cache is a JSONL file in `--cache-dir`. The key contains the full SHA-256 of the model,
the tensor identity (name, role, layer, expert, shape, dtype, bytes), `rank`, `oversample`,
`power_iters`, `seed`, `kurtosis_threshold` and the digest of the optional vector. An entry
is appended as soon as a matrix is done: an interruption therefore leaves a usable partial
cache.

- `--resume` requires `--cache-dir` and reuses the entries present, **without rechecking
  them**.
- Without `--resume`, an existing cache is invalidated and rewritten.
- `--no-cache` neither writes nor reads the cache; it is incompatible with `--cache-dir`.
- `--estimate` opens and hashes the model, counts the matrices, the passes
  (`4 + 2 * power_iters` per matrix: 1 linear pass and `3 + 2 * power_iters` SVD passes; the
  exact fallback adds another `3 + 2 * power_iters` passes) and the bytes, runs a
  micro-benchmark, then stops without any SVD or write.

`--jobs N` creates a local Rayon pool for `metrics::analyze`; `0` uses the global pool.
Matrices are analyzed in parallel in this pool; progress (done/total) is emitted at the end
of each matrix, in completion order. The result does not depend on `N`: reductions are
ordered and each node is independent. Ctrl-C, the interrupt flag of the MCP server and the
`max_seconds` deadline set a flag checked before each node and inside the SVD;
cancellation returns code 1 (`error.kind = "cancelled"`) and leaves no file. Hashing the
model, however, cannot be interrupted (`--fast-hash` makes it almost instantaneous).

## 9. Exit codes

| Code | Case |
| --- | --- |
| 0 | success |
| 1 | cancellation (Ctrl-C, `max_seconds`, MCP flag) |
| 2 | invalid argument, unreadable model, existing output without `--overwrite`, symbolic link |
| 7 | computation failure (SVD, exact spectrum, internal write) |
| 70 | unexpected internal error |

## 10. Known limits and unverified items

- The graph is an analysis **of the weights**, not of the activations: it does not prove
  that a read actually uses a write during a forward pass. Subspace alignment is a rank-`r`
  approximation.
- The bounds on `sigma1`, `D_spec` and `erank_energy` assume that `Q` is an orthonormal
  basis of the randomized range and that `||A||_F` is exact; this holds in `rsvd`, but the
  quality of the `sigma1` estimate depends on `--rank`, `--oversample` and `--power-iters`.
- `cos_theta` is an estimate by 16 power iterations, not an exact SVD of `C`; the error is
  negligible for small matrices, but it is not certified.
- The exact spectrum (fallback, section 2.4) exists only for
  `min(m,n) <= rank + oversample + 4` and `min(m,n) <= 1024`: elsewhere `erank_l1` is `null`
  and the other fields keep their randomized bounds.
- On a plateau spectrum under a few peaks (trained weights), the energy captured at rank
  `r` is underestimated by about 4.5 % relative (0.002 absolute) with the defaults; on a
  `1/i` spectrum it is 99.98 % of the exact value. `sigma1` is within 1e-5 relative of the
  exact value.
- GGUF files are read through `patch::gguf::quant::dequantize_row`, so on the dequantized
  values, not on the quantized bytes; this is exactly what the patch engine sees, but it is
  not the original f32 weight.
- The MoE router is excluded; experts share the same `seq` and are told apart by `expert`.
  Structural edges carry no spectral information.
- Gemma learned norms are folded into `1 + gamma` on the readers (`q/k/v` with the
  attention norm, `gate/up` with the FFN norm); other architectures are not folded.
- `model.tensor_count` and `model.total_weight_bytes` describe the nodes of the graph, not
  all the tensors of the file; `model.skipped` lists the tensors set aside.
- No test has been run on a real large model: the measurements in the next section cover
  the dummy mini-model and test GGUF files.

## 11. Measured performance

Recent measurement (test `spectral_block_benchmark_2048x5632`, release build, 12 threads):
about 255 ms for a 2048x5632 matrix at rank 32 (`k = 40`, `q = 2`). The following table
predates the removal of the dense spectrum (old defaults, full spectrum on 16×16).

On the `qwen2-mini` mini-model (30 matrices 16×16, rank 8, `--oversample 4`,
`--power-iters 2`, full spectrum), in a `--release` build on Windows:

| Measure | Value |
| --- | --- |
| total process time | 0.57 s |
| nodes / edges | 30 / 45 |
| sizes | `graph.json` 70 KB, `graph.dot` 10 KB, `graph.mmd` 6 KB, CSV 16 KB |
| `--estimate` | 442,368 bytes read, 1,843,200 flops, about 0.0007 s estimated (micro-benchmark) |

These figures say nothing about the cost on a 7B: the randomized SVD reads each matrix
`4 + 2p` times (plus the exact fallback), and hashing reads the whole model once.
`--estimate` gives the order of magnitude before starting the computation.

## 12. Reuse

| Building block | Origin |
| --- | --- |
| Randomized SVD, row source, range certificate | `src/surgery/rsvd.rs` (extended with `frob_norm` and `range_energy`) |
| Exact Gram SVD | `src/linalg/gram.rs` |
| Architecture detection and roles | `src/arch/` |
| SafeTensors/GGUF reading, dequantization | `src/engine/`, `src/patch/gguf/` |
| Sample statistics | `src/engine/stats` (Pébay update taken over locally for row-major order) |
| Safe writing | semantics of `src/extract/output.rs` (exclusive creation, link refusal, rename) |
| Progress, cancellation, envelope | `src/app.rs`, `src/mcp/` |
