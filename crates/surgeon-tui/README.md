# surgeon-tui

Interactive terminal inspector of the **spectral topology of LLM weights** (Safetensors / GGUF),
and **dashboard connected to AI agent CLIs** (Claude Code, OpenAI Codex, Aider).

Standalone crate of [LLM-Surgeon](https://github.com/truekiwwy/LLM-Surgeon): 100% pure Rust,
zero-copy mmap, no dependency on an ML framework.

```text
┌───────────────────────────┬──────────────────────────────────────┬─────────────────────────┐
│ Layers (812)              │ model.layers.14.mlp.down_proj.weight │ Agent bridge            │
│  L14 · dwn blk.14.ffn…    │ role          down (dense)           │ [12:01:33] agent: ping  │
│  L14 ◉ att blk.14.attn…   │ shape         [1024, 4096]           │ [12:01:35] agent: sel…  │
│  L15 · gat …              │ dtype         Q6_K (6.56 bits/weight)│                         │
│                           │ ablation      Exact                  │ diff … α=0.5000         │
│  / search      r role     │ L2 norm       31.42 (sample …)       │                         │
│                           │ r_eff         6.83 / 16              │ Ctrl+E · Ctrl+P         │
└───────────────────────────┴──────────────────────────────────────┴─────────────────────────┘
 ● blk.14.ffn_down.weight  down  Exact  L2 31.418 · kurt 0.31 · r_eff 6.83/16
```

## Installation and launch

```bash
cargo install --path crates/surgeon-tui        # binaire surgeon-tui
surgeon-tui --model ~/models/qwen3-8b          # checkpoint directory (.safetensors)
surgeon-tui --model ~/models/qwen3-8b.gguf     # quantized GGUF file
surgeon-tui --model model.safetensors          # single file
```

Options:

| Option | Role |
|---|---|
| `--model <PATH>` | `.safetensors`, checkpoint directory (shards + `config.json`) or `.gguf` |
| `--ipc-socket <ENDPOINT>` | Unix socket path or Windows pipe name (default: `/tmp/surgeon-tui.sock` / `\\.\pipe\surgeon-tui`) |
| `--agent-command <TEMPLATE>` | agent command started by `Ctrl+P`; `{context}` is replaced by the context file (default: `claude {context}`) |
| `--lang <LANG>` | language of the messages and of the interface, `en` or `fr` (default: `en`; env: `SURGEON_LANG`), as for `surgeon` |

## Interface

### Left panel: tree
- Layers `L0..LN`, role tag per tensor (`emb`, `att`, `gat`, `up`, `dwn`, `rtr`),
  MoE markers (`f` = fused experts, `s` = shared expert, `e` = individual expert).
- `/`: incremental text filter (the filter follows the typing). `Enter` confirms, `Esc` clears.
- `r`: cycles the role filter (`embed`, `o_proj`, `gate`, `up`, `down`, `router`).

### Center panel: inspector
- Tensor card: role (embed, attn_out, mlp_gate, mlp_up, mlp_out, router), layer,
  expert, shape, dtype + bits/weight, bytes and file.
- **Ablation exactness** (`project_out`): `Exact` (dense or MoE pre-norm architectures),
  `Approximate` (learned post-norm, Gemma type), `Unsupported` (unknown family). Non-writers
  (gate, up, router) show no badge.
- Static metrics: L2 norm (rescaled), min/max, mean/|mean|,
  **kurtosis** (excess, weight of the outliers), **approximate effective rank** `r_eff`
  (participation ratio of the squared singular values, estimated by a deterministic
  Rademacher projection on a subsample, basis 16) and **row magnitude profile**
  (sparkline). Figures are computed off the UI thread on a deterministic sample
  (`sample n/m` badge when it does not cover the whole tensor).
- Decoded dtypes: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`. The others
  (IQ*, Q2_K, Q3_K…) are listed with their metadata, without metrics.

### Right panel: agent bridge
- Timestamped event log of all received IPC requests.
- Preview of a patch proposed by an agent (`preview_patch`): tensor, α, rank 1.
- `Ctrl+E`: **context export**. A Markdown snippet describing the selected tensor
  (identity, role, metrics, exactness) written to the temporary directory, ready to be
  pasted into Claude Code / Codex / Aider.
- `Ctrl+P`: **agent launch**. Runs the configured command (`--agent-command`)
  with the context file, handing the screen to the process then restoring the TUI.

### Global shortcuts
`↑/↓ j/k` navigate · `PgUp/PgDn` ±10 · `g/G` start/end · `Tab` switch panel ·
`/` search · `r` role filter · `Esc` clear the filters / the preview · `Ctrl+E` export ·
`Ctrl+P` agent · `q` / `Ctrl+C` quit.

## Bridge protocol (AI agents)

Local Unix socket or named pipe, **one JSON command per line**, one answer per command:

```text
{"cmd":"ping"}                                                -> {"ok":true,"pong":true}
{"cmd":"highlight_layer","layer":14}
{"cmd":"select_tensor","name":"model.layers.14.mlp.down_proj.weight"}
{"cmd":"preview_patch","tensor":"…","alpha":0.5}
{"cmd":"clear_preview"}
{"cmd":"set_filter","role":"gate"}          // "role" omitted or null: disables the filter
{"cmd":"snapshot"}                          // -> {"ok":true,"snapshot":{"tensor":"…", …}}
```

Unknown or malformed commands get `{"ok":false,"error":"…"}`, never a crash.

### From a shell

```bash
# Linux / macOS
printf '{"cmd":"highlight_layer","layer":14}\n' | nc -U /tmp/surgeon-tui.sock
# Windows (PowerShell): named pipe
[System.IO.Pipes.NamedPipeClientStream] or the provided example:
cargo run -p surgeon-tui --example agent_ping -- highlight 14
cargo run -p surgeon-tui --example agent_ping -- preview blk.14.ffn_down.weight 0.5
cargo run -p surgeon-tui --example agent_ping -- snapshot
```

### Claude Code / Codex / Aider integration

1. `Ctrl+E` in the TUI writes `surgeon-context-….md`.
2. Start the agent with this context:
   - Claude Code: `--agent-command "claude {context}"` (default); `claude` receives the
     snippet path as its last argument;
   - Codex: `--agent-command "codex {context}"`;
   - Aider: `--agent-command "aider --message-file {context}"`.
3. An agent can then drive the display by writing to the socket, for example with
   `curl --unix-socket` or the `agent_ping` example.

The snippet holds the measured facts (shape, dtype, metrics, ablation exactness):
no tool mention, no decorative text. It can be pasted as is into a conversation.

## Crate architecture

```text
src/model/   dtype.rs     dtypes + exact decoders (Q8_0, Q4_K, Q5_K, Q6_K, half floats)
             gguf.rs      standalone GGUF v2/v3 parser (KV, alignment, aligned offsets)
             safetensors.rs  single file, shard directory, index.json
             metrics.rs   L2, min/max, mean, kurtosis, r_eff, row profile
             roles.rs     role taxonomy (embed…router), {layer}/{expert}, exactness
src/ipc.rs   JSON-lines bridge: Unix socket / Windows named pipe, server + client
src/context.rs  export Markdown snippet + agent CLI launch
src/i18n.rs  message language (tr!, pick), set by --lang / SURGEON_LANG
src/app.rs   state, async loop (tokio + crossterm, 60 Hz), metrics off the UI thread
src/ui/      theme (ANSI 256), layers, inspector, bridge
```

## Quality

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Determinism: the metric sampling and the `r_eff` projection use fixed seeds, so two runs
on the same file show exactly the same figures.
No `unsafe` (`#![forbid(unsafe_code)]`), mmap through `memmap2`.

License: same as the LLM-Surgeon repository.
