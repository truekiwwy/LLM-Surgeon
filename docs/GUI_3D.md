# Live 3D view, replay and analysis launcher

What the `3D Graph` view of `crates/surgeon-gui` shows of a run, how it is replayed, and
how the `Projects` space launches an analysis after estimating its cost. The base (projects,
jobs, `SurgeonEvent` event protocol) is described in [STUDIO.md](STUDIO.md).

Code: `crates/surgeon-gui/src/studio/live.rs` (run layer, replay),
`studio/estimate.rs` (estimate, budget check), `viewport.rs` (rendering), `app.rs`
(replay bar, inspector, keyboard navigation), `studio/view.rs` (launcher).

![Replay of an apply on the qwen2-mini graph](images/gui-3d-replay.png)

## 1. A run on the graph

A run is a stream of `SurgeonEvent` lines: live from a studio job, or read back
from its `runs/<id>/events.ndjson`. Both go through the same fold (`RunView`), so
a replay that reaches the end shows exactly what was on screen live.

- **Matching**: a `node_id` is a graph node id (`L3.attn_out`) or a tensor
  name (`model.layers.3.self_attn.o_proj.weight`). `Step.index` resolves both; a
  graph id wins over an equal tensor name. Ids absent from the graph (prompts,
  operations, another model) are counted and shown ("n run id(s) outside this graph").
- **Deterministic reduction**: each line is applied in `seq` order. A line
  already seen (duplicate) or older than the last one (out of order) is ignored and counted
  (`stale`): a node never goes back to an earlier state. A lost line is counted
  (`gaps`). The last state received per node is authoritative.
- **Source**: the open replay if there is one, otherwise the followed run if it is running, otherwise the
  first running job of the project.

### Rendering

- **Layout** (`scene.rs`, computed in `Step` from role, layer and expert): in
  Column, one row per layer, attention on the left, MLP on the right a third of a row
  higher, the writers close to the residual stream in the center, embeddings and head on the stream; the
  experts recede in depth. In Constellation, the same heights in rings rotated
  from one layer to the next (helix). The vertical gap is at least two node diameters.
- **Nodes**: halo, shaded body, lit face and highlight, color by role (cyan, indigo,
  amber) and shape by role (diamond, circle, square); in Diff Δ, from coral to magenta according to
  the relative gap (full at 10%). Depth of field: distant nodes recede toward the
  background, more so in the helix.
- **Edges**: a single mesh, each one a gradient from the color of its source to that of its
  target, edge softened by one pixel; those of the selection thicker, the others dimmed.
- **Agent**: the selection (`show_in_3d` or click) pulses and carries a card (id, σ1, erank,
  κ); its edges and those of the layers of the tool in progress make beads flow from the
  source to the target. The conversation's tool call without a result
  (`agent::activity`) makes its layers ripple and is shown at the top of the canvas
  (`Autotune down_proj L11–L14…`). Without motion (`--no-motion`) the image is still.

### States: never color alone

| State | Glyph around the node | Color | Word (list, tooltip, legend) |
| --- | --- | --- | --- |
| `pending` | dotted ring (6 dots) | gray | pending |
| `running` | square | cyan | running |
| `done` | ring and check mark | green | done |
| `failed` | thick ring and cross | red | failed |

The legend (bottom right) repeats glyph, word and count of each state. The layer list
writes the state in words next to the node, and so do the tooltip (`done · max_abs_delta 1.250e-2`) and the
inspector. Nodes that a run has not reached ("outside the run") are dimmed.

### Overlays by job type

The type comes from the `job_started` command (`surgeon_apply` in the studio, `apply` or
`bench eval` with `surgeon --events`).

| Type | What the nodes show | Fill color |
| --- | --- | --- |
| `graph` | analyzed matrices (`done` per matrix) | role |
| `apply` (on a copy) | shifted tensors | `max_abs_delta` (the largest \|ΔW\| of the tensor), scale and palette of the report (`color_scale`, `palette`, those of the exported edges) |
| `extract` | nothing per node (progress per prompt set in `Projects`) | role |
| `bench`, `eval`, `pipeline` | outside the graph: prompts, questions, steps (counted "outside this graph") | role |

`max_abs_delta` per tensor is emitted by the engine since this version (`ProgressEvent::Shift`
carries `max_abs_delta`, `events::from_progress` turns it into a `metric`). The min – max range is
shown at the top left.

## 2. Replay

- From `Projects`, followed run: `3D` (the reached nodes), `Diff Δ` (the same view in Δ mode),
  `Inspector` (the last reached node, inspector open). A finished run is replayed
  from its file, a running run is followed live. The graph written by the run
  (`out/graph.json`, otherwise `out/graph.ndjson`) is opened if it exists; otherwise the run
  is drawn on the graph that is already open.
- On the command line: `surgeon-gui graph.json --replay runs/<id>/events.ndjson`.
- The bottom bar: `|<` start, `<` previous line, `play` / `pause`, `>` next
  line, `>|` end, slider over the lines, speed (×0.25 to ×64, in run time per
  real second), position `line k/N · t/T s`, `×` closes the replay.
- The replay opens at the end (the result first). `play` from the end restarts from the beginning.
  Playback follows `t_ms` of the lines: a line is applied when the replay clock reaches it.
- The position `k` shows the fold of the first `k` lines, in either direction.

## 3. Inspector and keyboard

- The inspector gives the full identity of the tensor: name, shape, dtype, role, layer,
  expert (MoE), bytes, id. With a run on the view, a `RUN` section adds the command,
  the node state and each metric the run sent for it (by id or by tensor
  name).
- Layer list: `↓` / `↑` go to the next / previous node in the displayed order
  (filters included), opening its layer and scrolling it into view; `Esc`
  deselects. Inactive while typing in a field. `R` recenters the camera.
- The buttons of the bars are reachable with `Tab` (egui).

## 4. Analysis launcher

- **Forms**: one per engine MCP tool, generated from its `inputSchema` (test
  `every_form_is_its_engine_schema`: same fields, same required ones, same choices).
- **Estimate**: runs the tool's preview mode as an ordinary run (history, journal,
  cancellation):

  | Tool | Preview | Read in the envelope |
  | --- | --- | --- |
  | `surgeon_graph` | `estimate: true` | `estimated_seconds`, `bytes_read` |
  | `surgeon_apply` | `dry_run: true` | GGUF: `preflight.estimated_seconds`, `work_bytes` |
  | `surgeon_lora` | `dry_run: true` | (validation only, no duration) |
  | `surgeon_pipeline` | `action: plan` | `estimated_secs`, `disk.total_bytes`, warnings |

  The graph, apply and LoRA previews write no model and go through the light lane
  (next to a heavy job); the pipeline `plan` stays heavy, it may calibrate.
- **Budget check before launch**: without a max duration (`max_wall_time_secs`), nothing is required. With a
  max duration and a tool that has a preview, queuing the job requires the estimate of these exact
  parameters (changing a field makes it stale) and refuses a run whose estimate exceeds
  the budget. An estimate without a duration (not calibrated) does not block: the budget
  always stops the run when it is reached ([STUDIO.md](STUDIO.md), "Budgets").
- **Jobs**: cancel (queued or running), resume after a hard stop, and the
  followed run opens in 3D, Diff Δ or Inspector (section 2).

## 5. Performance

Rendering with `egui` + `glow` (OpenGL), without changing the rendering engine. The cost of a frame
stays flat on large graphs:

- **Edge pruning**: `Step` sorts its edges once (structural first, then
  decreasing |weight|, stable sort). The view draws a prefix of them: 4,000 edges, 1,200 beyond
  400 nodes; the structural edges and those of the selected node are always there.
  An edge under half a pixel is not drawn.
- **Levels of detail**: the edge budget decreases with the number of nodes; radii
  follow depth (2.5 to 11 px); halo and highlight only above 3.5 px; overlapping
  layer markers are skipped; node labels are drawn
  only for the selection and the hover.
- **Reused buffers**: projections, depth order, picking targets and shapes
  live in `viewport::Buffers` from one frame to the next; the run layer (`live::Layer`)
  is filled in place.
- **Measurement**: `cargo test --release -- --ignored frame_cost` (in `crates/surgeon-gui`)
  measures the CPU side of a frame (egui layout and tessellation, without the GPU submission) on
  600 nodes and 2,390 edges with a run layer: 1.9 ms per frame (release) on the
  development machine, under the 16.7 ms of 60 fps.
- **Bounded memory live**: the channel holds 1,024 lines, the view keeps one entry per
  node and per (node, metric) and 500 journal lines (test on 200,000 events).

## 6. Tests (no GPU)

| Subject | Test |
| --- | --- |
| Reduction: order, duplicates, loss | `live::duplicates_reordering_and_losses_never_move_a_node_back` |
| Replay: cursor in both directions, playback at run time | `live::the_cursor_shows_the_fold_of_the_lines_before_it_both_ways`, `live::playback_follows_stream_time_and_stops_at_the_end` |
| 60 Hz coalescing, back pressure | `bus::the_window_folds_at_most_once_per_frame`, `bus::the_file_keeps_every_line_while_a_lagging_window_samples_progress` |
| High-rate load, bounded memory | `live::a_high_rate_run_keeps_bounded_memory` |
| Id / tensor matching, apply overlay, color scale | `live::the_layer_maps_states_and_deltas_onto_graph_nodes` |
| Deterministic layout and picking | `viewport::layouts_and_picking_are_deterministic` |
| Distinct glyphs (not only color) | `viewport::every_state_has_its_own_glyph_and_label` |
| Offscreen rendering: empty, 600 nodes (edge budget), failure | `viewport::an_empty_graph_renders_its_frame_and_help`, `viewport::five_hundred_nodes_render_within_the_edge_budget`, `viewport::a_failed_run_reads_in_the_legend_and_the_glyphs` |
| Keyboard navigation | `app::arrow_keys_walk_the_shown_list_and_stop_at_its_ends` |
| Forms == schemas | `forms::every_form_is_its_engine_schema` |
| Estimate before launch, budget | `estimate::*`, `jobs::an_estimate_runs_beside_a_heavy_run_but_a_pipeline_plan_waits` |
| Compatibility `graph.json` / NDJSON / `events.ndjson` v1 | `source::*`, `live::the_v1_fixture_replays`, `tests/desktop.rs` (`--screen graph --replay`) |

## 7. Screenshots

Offscreen rendering (CPU, no window or GPU), from `crates/surgeon-gui`:

```bash
cargo run --release -- --screenshot ../../docs/images/gui-3d-graph.png --screen graph \
  tests/fixtures/qwen2-mini.ndjson
cargo run --release -- --screenshot ../../docs/images/gui-3d-replay.png --screen graph \
  --replay ../../docs/images/gui-3d-replay.ndjson tests/fixtures/qwen2-mini.ndjson
```

`gui-3d-replay.ndjson` is a simulated apply on this graph, written by hand in v1 format (six
finished tensors with their |ΔW|, one running, one failed).

![qwen2-mini graph](images/gui-3d-graph.png)

## 8. Gaps and limits

- **Generation token stream**: out of scope. `surgeon_eval` and `surgeon_bench`
  publish progress per prompt, not the generated tokens.
- **Energy removed** (`project_out`) and Frobenius ‖ΔW‖: not computed by the engine. The
  apply overlay shows the largest element-wise |ΔW| per tensor.
- **States emitted**: the engine only emits `done` (and `max_abs_delta`); `pending`, `running`
  and `failed` are drawn when a producer sends them (protocol v1), which the tests
  cover, but no engine tool sends them yet.
- **Replay**: all lines are kept in memory and going backward replays from
  the start; designed for a few hundred thousand lines.
- **60 fps measurement**: the CPU side is measured; the GPU submission and the OpenGL driver are not
  (the real frame depends on the card).
