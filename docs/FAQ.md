<a id="top"></a>
# FAQ, safety and troubleshooting

<a id="hardware-budget"></a>
## 5.1 Memory budget and `check` verdicts

`surgeon check` estimates, without loading anything: needed RAM = model size x 1.15 + 2 GiB margin (`--policy-ram-margin-gib` changes the margin), needed VRAM = model size x 1.20. Verdicts: `FITS IN VRAM` (a GPU has enough free memory; on unified memory the stricter of the two needs is checked once), `FITS IN RAM ONLY` (CPU fallback, slower), `INSUFFICIENT` (exit code 1, with the reason). The NVML warning means the NVIDIA library was not usable, so GPUs are ignored. Most commands, including `apply`, work by memory-mapping and need little RAM; `bench dump` loads the weights (`--dtype bf16` halves the memory; `auto` falls back to bf16 by itself, with a warning). `extract` runs layer by layer and only needs the largest layer plus the residual stream of all prompts in f32 (about 2.3 GB for Llama 3 70B in bf16, 256 prompts of 64 tokens).

<a id="backups"></a>
## 5.2 Backups and automatic rollback

- `apply`, `lora merge` and the MCP tools copy each touched shard to the backup folder and verify its SHA-256 before writing. The backup folder must exist.
- On error, on a NaN or Inf in a result, or on cancellation (Ctrl-C, or `notifications/cancelled` in MCP), the original bytes are restored and the exit code is 3 (4 if the rollback itself failed, or if there was no backup and the model is partly patched).
- GGUF: a crash marker `<model>.surgeon-inprogress` is written before the first byte and removed after commit or rollback. If it is still there (crash, power loss), `apply` refuses to run: copy the backup named in the marker over the model, compare its SHA-256 with `original_sha256`, then delete the marker.
- Undo with [`surgeon restore`](CLI.md#cmd-restore) (MCP: `surgeon_restore`), from the backup or the origin model, as in [path A](GUIDE.md#path-a). Applying the opposite `alpha` is not an exact undo, because of rounding.

<a id="windows-lock"></a>
## 5.3 Windows: `surgeon.exe` is locked by an MCP client

An MCP client keeps `surgeon.exe` running, so `cargo install --path .` fails with "Access denied". Close the client, or rename the running binary (Windows allows it) and install again:

```powershell
# Windows: rename the running binary
Rename-Item "$env:USERPROFILE\.cargo\bin\surgeon.exe" surgeon.old.exe
```

<a id="limits"></a>
## 5.4 Known limits

- `extract`, `autotune`, `bench dump`, `bench refusal` on `native` and the preview tab run a native forward for Qwen2/Qwen2.5, Llama 2/3, Mistral, Qwen3, Qwen3-MoE, Gemma 2/3, Mistral 3 (Mistral Small 3.1/3.2, Ministral 3) and gpt-oss only, on the CPU; large models need a lot of RAM, except for `extract`, which reads one layer at a time. Qwen2-MoE, DeepSeek, Phi-3, Falcon, Command-R and Gemma 1 have no native forward (`unsupported_architecture`): their weights can be patched, but the direction must come from a dense model with the same hidden size.
- Direction quality depends on your prompts: with few pairs a direction mixes concepts (the tool warns below 8 prompts per set). A good `d′` on the extraction prompts does not prove the direction generalizes.
- Patches smaller than a quantization step are lost in quantized GGUF files; shifts past the block range are clipped (`keep-scales`). Check `realized_over_intended`.
- `project_out` covers the residual writers of a SafeTensors model (`down_proj`, `o_proj`, `embed_tokens`); in a GGUF only the MLP projections are patchable. `bench refusal` counts refusal markers (English by default), and its optional judge model is reported as not calibrated until you measure it against your own human labels: read the answers. LEACE erasure is exact in the sample only; with fewer prompts than dimensions, check `holdout_cross_cov_ratio`. `autotune` fits and measures on the same prompts and does not measure side effects.
- `svd` and `leace` rely on Jacobi, limited to 1024 on the smaller side (prompts or hidden size).
- Benchmark samples are small by default (`bench eval --limit 50`): read the confidence interval.
- Logits dumps in f16 add rounding noise; prefer the f32 default.
- `bench ppl` is native only (CPU, pure Rust forward on a SafeTensors folder); a `.gguf` model is refused.
- `apply --gguf`: single-file little-endian GGUF only; no importance matrix; the requantization is scalar (rows in parallel). It was not validated against a real GGUF runtime by the test suite.
- The dashboard needs an interactive terminal of at least 80x24; otherwise use `--snapshot`.
- Terminal messages are English by default; `--lang fr` or `SURGEON_LANG=fr` switches them to French (JSON keys, error kinds and exit codes do not change).
- The project is licensed under Apache-2.0 (see the `LICENSE` file).

<a id="responsible-use"></a>
## 5.5 Responsible use

Steering and weight surgery change what a model does, including its safety behaviour: a direction can remove refusals as easily as it adds them. Work on copies, evaluate after every patch, respect the license of every model you modify, keep the backups, and do not distribute a model whose safeguards you removed. A modified model can degrade or change in ways your tests did not cover.

<a id="troubleshooting"></a>
## 5.6 Troubleshooting

| Symptom | Likely cause | Action |
| --- | --- | --- |
| `erreur : backup : dossier de backup inexistant` (exit 3) | `--backup-dir` does not exist | Create the folder first. |
| `est un fichier GGUF : relancez avec --gguf` (exit 2) | A `.gguf` was given without `--gguf` | Add `--gguf`; re-rounding is lossy and never silent. |
| `--no-backup est refusé avec --gguf` (exit 2) | The backup copy is mandatory for GGUF | Remove it, or use `--force-no-backup` knowing a failure leaves the file modified. |
| `une application précédente a été interrompue` | A crash marker is left next to the GGUF | Restore the backup named in the marker, compare SHA-256, delete the marker. |
| `` `surgeon tui` nécessite un terminal interactif `` (exit 1) | stdin, stdout or stderr is not a terminal | Run in a real terminal, or use `--snapshot`. |
| `Terminal trop petit (80×24 minimum)` | Terminal or `--size` below 80x24 | Enlarge it. |
| `erreur : fichier de prompts ... JSON invalide` (exit 2) | `eval` prompts must be objects with `text` | Use `[{"id": "a", "text": "..."}]`; the extraction prompt files are plain strings. |
| `ressources insuffisantes` (exit 1) | The budget check failed | `--dtype bf16`, a smaller model, or close other programs. |
| `NVML indisponible` warning | NVIDIA library not usable | Harmless: GPUs are ignored and the model is planned for RAM. |
| My TPU / Trainium / Gaudi / Intel GPU machine refuses to run a bench | `--backend auto` (the default) is fail-closed: these accelerators have no engine in this binary, and it never falls back to the CPU silently. The error and `surgeon doctor` give the way out | Serve the model with an OpenAI-compatible server for that hardware (vLLM TPU, vLLM Neuron, vLLM Gaudi, OpenVINO Model Server, IPEX-LLM...) and run `--backend openai --url <server>`, or pass `--backend cpu` (or `default_backend = "native"`) to measure on the CPU. See [BACKENDS.md](BACKENDS.md#4-bis-accelerators-and-auto). |
| `f32 ne tient pas en RAM : calcul en bf16` | Little free RAM | Expected; free memory for a full-precision dump. |
| `Access denied` on `cargo install` (Windows) | `surgeon.exe` still running | See [5.3](#windows-lock). |
| Boxes or blocks look broken | Font or encoding | Use a UTF-8 terminal with box-drawing characters (Windows Terminal). |
| A threshold fails the run (exit 9) | `--fail-on-warn` and a threshold exceeded | Read the report in `data`; relax or fix the patch. |

<a id="exit-codes-faq"></a>
## 5.7 Exit codes

See the [table in section 3.1](CLI.md#envelope).

<a id="contributing"></a>
## 5.8 Contributing

```bash
# all four must pass before a change is submitted
cargo check --all-targets
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

`tests/deps_purity.rs` rejects known C-building crates in `Cargo.lock`. `tests/readme_check.rs` keeps both READMEs honest: the two files have the same structure and the same commands, every `surgeon` command, option and MCP tool they quote exists, every command and tool is documented, and links and fences are valid. Commits follow `type: description` (`feat`, `fix`, `refactor`, `docs`, `chore`).

<a id="roadmap"></a>
## 5.9 Not implemented

These are not available today and are not documented as features: out-of-process plugins, open patch operations and bench metrics, format adapters other than the built-in ones, a PyTorch adapter, loadable SIMD kernels, and merging a LoRA into a GGUF file. See the roadmap table of [ARCHITECTURE.md](ARCHITECTURE.md).
