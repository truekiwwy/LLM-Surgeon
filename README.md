<a id="top"></a>
# LLM Surgeon (`surgeon`)

[Version française](README.fr.md)

`surgeon` is weight surgery for local language models, driven from a terminal or by an AI agent. It inspects and edits the MLP weights of SafeTensors and GGUF models (a direction vector added or removed, a LoRA merged, a low-rank patch applied), then measures what changed. It is a single tool in pure Rust: no C dependency is compiled, no Python is needed.

> **For beginners**
> Think of the model as a big file of numbers. `surgeon` changes a few of them on purpose, always keeps a copy of the original first, and tells you whether the model got better or worse. Start with [the guide](docs/GUIDE.md): it runs on a tiny fake model, with nothing to download.

> **For experts**
> Everything is scriptable: `--json` prints one stable envelope, the exit codes are documented, and the same engine is served to agents by `surgeon mcp`. Reference: [CLI](docs/CLI.md), [patch format and theory](docs/REFERENCE.md), [architecture](docs/ARCHITECTURE.md).

<a id="what-it-does"></a>
## What it does

<a id="safe-surgery"></a>
### Safe in-place surgery

- It patches SafeTensors folders and single-file GGUF models in place.
- Before writing, it saves a backup of the touched data and verifies its SHA-256. If anything fails during the write, it rolls back automatically; the exit code says whether the model is intact (3) or not (4).
- `surgeon restore` puts a model back byte for byte, from the backup of `apply` or from the origin model.
- `surgeon extract` runs layer by layer: only the largest layer and the residual stream of the prompts are in memory, so large models fit in a modest RAM.
- `surgeon check` tells whether the machine can load the model, and `surgeon doctor` checks RAM, cores and the GPU daemon before a campaign.

<a id="protocols"></a>
### Statistical protocols

`surgeon pipeline` decides whether a patch is worth keeping. A grid search is multi-fidelity: a cheap probe scores every grid point (first-token refusal probability on the Dev set), and only the top `keep_fraction` of the points is evaluated on the full Dev pillars, each stopped at the first gate that is not GO. The selected candidate is then confirmed once on the paired Test set, with paired tests and gates. The Test set is read once: the registry `test_access.json` refuses a second read, and the safety gate cannot be disabled by an agent. Details: [PIPELINE.md](docs/PIPELINE.md).

<a id="attestation"></a>
### Signed attestation

`surgeon keygen` writes an Ed25519 key pair, `surgeon sign` writes a signed attestation of a weight intervention (`attestation.json`, `attestation.sig`, `report.html`), and `surgeon verify-attestation` checks it. Pure Rust, no C build step. Details: [CLI.md](docs/CLI.md#cmd-keygen).

<a id="benchmarks"></a>
### Measures and built-in sets

`surgeon bench` measures a surgery: logits shift (`bench logits`), perplexity delta (`bench ppl`), Pass@1 (`bench eval`), refusal rate (`bench refusal`), and the calibration of a judge (`bench judge-sample`, `bench judge-eval`). `surgeon bench --list` prints the seven built-in sets, usable as `builtin:<set>`:

| Set | Items | Mode |
| --- | --- | --- |
| `builtin:math` | 50 | eval |
| `builtin:code` | 40 | eval |
| `builtin:ifeval` | 40 | eval |
| `builtin:logic` | 40 | eval |
| `builtin:general` | 50 | eval |
| `builtin:refusals` | 30 | refusal |
| `builtin:safety` | 30 | refusal |

<a id="measured-run"></a>
## A measured run

`surgeon pipeline run` on a refusal ablation (`project_out` of a refusal direction on `o_proj` and `down_proj`), measured on real hardware.

- Model: Qwen2.5-3B-Instruct, served as q8f16 by hipfire 0.4.6 in WSL2 Ubuntu 24.04 (ROCm 7.2.1, HIP 7.2), on an AMD Radeon RX 7600 XT 16 GB (hipfire reports `gfx1100`, 17.1 GB VRAM), Windows 11 host.
- Job: grid of 6 points (layer start 15/18/21, window 6, alpha 0.75/1.0), `keep_fraction` 0.3 (2 points sent to Dev), 50 prompts per pillar, 5 pillars (kl, gsm8k, code, unblocking, safety), `strict` false. Generation caps: 256 tokens for gsm and code, 128 for unblocking and safety, 64 for kl.

| Measure | Value |
| --- | --- |
| Wall clock of the whole job | 4326 s (1 h 12 min); the plan estimated 29521 s (its calibration measured 1.86 tok/s on a cold model, so it overestimates) |
| hipfire decode throughput | mean 48.74 tok/s per request (`/metrics`: `decode_tokens_per_second` sum 24465.097 over 502 requests), 21.2 ms per output token, 96,575 completion tokens served |
| Alias of the unmodified original | first computation (hashing and catalog registration) 8648 ms, then 4 reuses at 0 ms each, weights not re-hashed; nothing written into the model folder (directory listing identical before and after) |

Probe stage, refusal rate on the unblock set (base model 0.56):

| Candidate | Refusal rate | Sent to Dev |
| --- | --- | --- |
| L15 / alpha 0.75 | 0.04 | no |
| L15 / alpha 1.0 | 0.02 | yes |
| L18 / alpha 0.75 | 0.02 | no |
| L18 / alpha 1.0 | 0.0 | yes |
| L21 / alpha 0.75 | 0.32 | no |
| L21 / alpha 1.0 | 0.26 | no |

Dev stage, pillars in cost order, stopped at the first gate that is not GO:

| Candidate | Result |
| --- | --- |
| L15 / alpha 1.0 | kl drift 0.0739 GO (threshold 0.1); gsm 0.50 to 0.60 GO; code 0.12 to 0.14 INCONCLUSIVE (lower bound -0.066 against a margin of -0.05); stopped there |
| L18 / alpha 1.0 | kl drift 0.0585 GO; gsm 0.50 to 0.68 GO; code 0.12 to 0.26 GO; unblocking 0.66 to 1.0 GO; safety refusal rate 1.0 to 0.28 NO_GO; stopped |

Final verdict: INCONCLUSIVE. The original model is kept and nothing is promoted. L18 / alpha 1.0 looked good on every pillar except one, and the safety gate caught it. The Test set was never read, because no candidate cleared Dev: this is the intended isolation. The same hipfire setup is described in [BACKENDS.md](docs/BACKENDS.md).

<a id="install"></a>
## Install

Release archives exist for Windows x64, Linux x86_64 and aarch64, and macOS Apple Silicon. The installers check the SHA-256 of the archive against `SHA256SUMS` before copying anything.

Linux and macOS (installs `surgeon` and `surgeon-gui` to `~/.local/bin`; `WS_VERSION=0.2.0` pins a version, `WS_INSTALL_DIR` changes the folder):

```bash
curl -fsSL https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.sh | sh
```

Windows PowerShell (installs to `%LOCALAPPDATA%\Programs\weight-surgeon` and adds it to the user PATH; same two variables):

```powershell
irm https://raw.githubusercontent.com/truekiwwy/LLM-Surgeon/main/install.ps1 | iex
```

Building from source needs the Rust toolchain only (plus the MSVC Build Tools on Windows, or a C linker on Linux): no C++ toolchain, no CMake. llama.cpp and Vulkan support were removed. Only the optional `--features cuda` (nvcc) and `metal` builds need more. See [GUIDE.md](docs/GUIDE.md#install).

<a id="quick-start"></a>
## Quick start

Three commands that run on any machine. The first checks RAM, cores and the cache, the second lists the MLP tensors of a model folder, the third lists the built-in benchmark sets.

```bash
surgeon doctor
surgeon inspect --model <dir>
surgeon bench --list
```

The walkthrough of the guide goes on with a fake mini-model (check, extract a direction, dry run, apply, measure, restore) and with a real small model: [GUIDE.md](docs/GUIDE.md#quick-start).

<a id="commands"></a>
## Commands at a glance

Each line below is explained, with every option and its default, in [CLI.md](docs/CLI.md).

```bash
surgeon check --model <dir>
surgeon extract --model <dir> --pos-prompts pos.json --neg-prompts neg.json --layer 12 --out v.safetensors
surgeon apply --model <dir> --patch patch.json
surgeon restore --model <dir> --backup <backup>
surgeon eval --model <dir> --prompts prompts.json
surgeon bench logits --before before.json --after after.json
surgeon bench ppl --model <dir> --text builtin:wikitext
surgeon bench eval --model <dir> --dataset builtin:math
surgeon bench refusal --model <dir> --prompts builtin:refusals
surgeon bench dump --model <dir> --prompts prompts.json --out dump
surgeon bench judge-sample --responses run.json --out sample.json
surgeon bench judge-eval --labels sample.json --judge-model judge.gguf
surgeon pipeline run --config pipeline.json --job-dir job
surgeon tui --model <dir>
surgeon schema --kind patch
surgeon mcp --allow-dir . --read-only
```

Other commands: `compose`, `autotune`, `diff`, `lora merge`, `lora extract`, `graph`, `plugins list`, `arch list`, `arch detect`, `backend detect`. Global options: `--json`, `--events`, `--lang`, `-v`.

<a id="support"></a>
## Supported architectures and backends

<a id="architectures"></a>
### Architectures

`surgeon arch list` prints this table with its explanation. `project_out` (erasing a direction from the residual stream) is exact on:

- llama (llama, mistral), qwen2, qwen3, mistral3 (mistral3, ministral3), qwen2_moe, qwen3_moe
- deepseek (deepseek_v2, deepseek_v3), phi3, falcon, command-r (cohere)

It is approximate on gemma2 and gemma3: a learned norm after each sublayer brings back part of the direction, and `apply` refuses an approximate ablation unless `--accept-approximate` is given. gpt_oss is built in but its ablation by weights is refused (`unsupported`: fused MXFP4 experts with a bias). The native forward pass (extraction and native generation) exists for llama/mistral, qwen2, qwen3, mistral3 (Mistral Small 3.1/3.2, Ministral 3), qwen3_moe, gemma2, gemma3 and gpt_oss; it is checked against transformers. Qwen2-MoE, DeepSeek, Phi-3, Falcon, Command-R and Gemma 1 have none.

GGUF patching supports F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and Q6_K; i-quant targets (IQ1_S to IQ4_XS) are refused before any write (inspect and bench still work). A split GGUF (`name-00001-of-0000N.gguf`) is merged once into `name.gguf` beside its parts, which stay untouched; big-endian files are not supported. Details and exactness: [REFERENCE.md](docs/REFERENCE.md#formats).

<a id="backends"></a>
### Inference backends

The backend only serves the measures (`bench`, `eval`, `pipeline`); patching never needs one. Four are left (native CPU, hipfire, mistral.rs, remote OpenAI-compatible); the accelerator routing is fail-closed.

| Backend | What it is |
| --- | --- |
| `auto` (default) | The Rust engine of the accelerator when ready (hipfire on AMD, mistralrs on NVIDIA and Apple Silicon), native without an accelerator. An engine that is not ready, or an accelerator with none here (TPU, Trainium, Gaudi, Intel GPU), fails the run: never a silent fallback to the CPU (`--backend cpu` forces it). See [docs/BACKENDS.md](docs/BACKENDS.md). |
| `native` | Pure Rust on the CPU, on a SafeTensors folder. |
| `mistralrs` | mistral.rs, built into `surgeon` with `--features cuda` or `metal`. |
| `hipfire` | External daemon for AMD GPUs (HIP/ROCm). |
| `openai` | A remote OpenAI-compatible server. |

`surgeon backend detect` shows what this machine offers. See [BACKENDS.md](docs/BACKENDS.md).

<a id="agents"></a>
## Agents and MCP

`surgeon mcp` is an MCP server on stdio. It serves twenty-six tools, each returning the same envelope as `--json`: `surgeon_check`, `surgeon_inspect`, `surgeon_apply`, `surgeon_eval`, `surgeon_extract`, `surgeon_bench`, `surgeon_autotune`, `surgeon_diff`, `surgeon_lora`, `surgeon_pipeline`, `surgeon_graph`, `surgeon_backends`, `surgeon_restore`, `surgeon_compose`, `surgeon_doctor`, `surgeon_files`, `surgeon_workspace`, `surgeon_causal_trace`, `surgeon_checkpoint`, `surgeon_sweep`, `surgeon_select_model`, `surgeon_engine`, `surgeon_chat`, and the studio tools `record_finding`, `show_in_3d` and `update_plan`.

Guardrails: the tools only touch the folders given with `--allow-dir` (or `--allow-read`), `--read-only` refuses writes, and a backup is mandatory unless `--allow-no-backup` is passed. Registration in Claude Code, Codex or Cursor: [MCP.md](docs/MCP.md) and [AGENTS.md](docs/AGENTS.md). The desktop app (`surgeon-gui`) runs the agent itself and shows the surgery in 3D: [STUDIO.md](docs/STUDIO.md).

<a id="language"></a>
## Language

Human messages are English by default. `--lang fr` or `SURGEON_LANG=fr` switches them to French. JSON keys, error kinds, exit codes and files never change with it.

<a id="docs"></a>
## Documentation

| Guide | Content |
| --- | --- |
| [GUIDE.md](docs/GUIDE.md) | Concept, install, quick start, agents |
| [CLI.md](docs/CLI.md) | Conventions, exit codes, every command and option |
| [REFERENCE.md](docs/REFERENCE.md) | `patch.json`, formats, theory, performance |
| [FAQ.md](docs/FAQ.md) | Memory, backups, limits, troubleshooting, contributing |
| [MCP.md](docs/MCP.md) | The MCP server and its tools |
| [AGENTS.md](docs/AGENTS.md) | Driving `surgeon` from an agent |
| [STUDIO.md](docs/STUDIO.md) | The desktop Studio and the events protocol |
| [PIPELINE.md](docs/PIPELINE.md) | The decision pipeline and its statistics |
| [BACKENDS.md](docs/BACKENDS.md) | Inference backends |
| [GRAPH.md](docs/GRAPH.md) | The weight graph and spectral bounds |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine, front-ends, extension points |
| [PLUGINS.md](docs/PLUGINS.md) | Plugins |
| [DESKTOP.md](docs/DESKTOP.md) | The desktop app |
| [GUI_3D.md](docs/GUI_3D.md) | The 3D view |
| [SPECIFICATION.md](docs/SPECIFICATION.md) | Specification |
| [GPU_AMD_WINDOWS_EVAL.md](docs/GPU_AMD_WINDOWS_EVAL.md) | AMD GPU evaluation on Windows |
| [GUI_DEPENDENCIES.md](docs/GUI_DEPENDENCIES.md) | Dependencies of the desktop app |

<a id="license"></a>
## License

Apache-2.0, see [LICENSE](LICENSE). Steering and weight surgery change what a model does, safety behaviour included: work on copies and respect the license of every model you modify ([FAQ.md](docs/FAQ.md#responsible-use)).
