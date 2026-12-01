# Inference backends and user configuration

Who generates the answers of `surgeon bench eval`, `bench refusal`, `surgeon pipeline` and the MCP
tools `surgeon_bench` / `surgeon_pipeline`, how that choice is remembered, and how a graphical
interface uses it at first start. Code: `src/backend/`.

## 1. The backends

`auto` is not an engine: it is the default of `bench eval`, `bench refusal`, `pipeline`, of
`surgeon_bench` (modes `eval` and `refusal`) and of the graphical interface. It chooses at the
start of each run from the machine's GPU (section 4): the GPU's Rust engine when it is ready
(AMD GPU, `hipfire`; NVIDIA GPU or Apple Silicon, `mistralrs`), else `llama-server` when one is
found (the universal GPU engine, Vulkan), else the Rust engine anyway, which fails with its
diagnosis. An Intel GPU runs `llama-server` when found, otherwise `native`; no GPU, `native`
(CPU). `native` also has the alias `cpu`.

| Backend | Hardware | What it is | Status |
| --- | --- | --- | --- |
| `mistralrs` | GPU depending on the build (CUDA, Metal...) or CPU | A local [mistral.rs](https://github.com/EricLBuehler/mistral.rs) server (`mistralrs-server`, or `mistralrs serve`) that loads the SafeTensors folder as is, without conversion (a `.gguf` is also accepted). | Engine of `auto` for NVIDIA and Apple Silicon when ready; with no GPU, recommended by `backend detect` when installed (section 4). Can be built into surgeon with `--features cuda` or `metal` (section 6). |
| `llama-server` | GPU (Vulkan, CUDA, Metal...) or CPU | A local `llama.cpp` server for the whole run. A Qwen2, Llama, Mistral, Gemma, Gemma 2 or Phi-3 SafeTensors folder is converted to GGUF by `surgeon` itself (pure Rust, no Python). | Engine of `auto` when the GPU's Rust engine is not ready and a `llama-server` is found, and for an Intel GPU (section 4). Installed by `surgeon backend install llama-cpp` (section 5). Otherwise only with `--backend llama-server` or a file that names it. |
| `hipfire` | AMD GPU, HIP/ROCm | External daemon [`warpfront/hipfire`](https://github.com/warpfront/hipfire), already running or started by `surgeon-gui`. | Engine of `auto` for an AMD GPU when the daemon answers; any system, Windows included through WSL2 (section 7). |
| `native` | CPU | `surgeon`'s own pure Rust generator (Qwen2, Llama/Mistral, Qwen3, Qwen3-MoE, Gemma 2/3, Mistral 3, gpt-oss in SafeTensors). No external program. | Engine of `auto` with no GPU or with an Intel GPU and no `llama-server`, or forced by `--backend native` (alias `cpu`). Never a fallback on an AMD, NVIDIA or Apple GPU: see section 2. |
| `openai` | the remote server's | A remote OpenAI-compatible server (vLLM, TGI, SGLang) run by someone else; `surgeon` connects to it and never starts it (section 10). | Never recommended by `backend detect`: only with `--backend openai` (or `default_backend = "openai"`). |

All of them share the `TextGenerator` interface (`src/eval/generator.rs`): a bench does not know
which one it uses. The three servers go through the same client (`src/eval/server.rs`), which
speaks the dialect of each: llama.cpp's `/completion`, OpenAI's `/v1/completions` or
`/v1/chat/completions`. `src/backend/` adds the common settings, their order of priority, the
machine probe and the labels of the reports. The GGUF converter is `src/eval/safetensors_gguf.rs`.

## 2. Settings and priority

`BackendConfig` (`src/backend/config.rs`): `backend`, `gpu_layers`, `batch_size`, `llama_cpp_dir`,
`mistralrs_dir`, `mistralrs_bin`, `hipfire_bin`, `hipfire_url`, `gguf_dtype`, `models_dir`
(model folder that surgeon-gui opens read-only to its agents), `hipfire_requantize`
(`auto` or `off`, section 7), `openai_url`, `openai_api_key_env`, `openai_reload_hook`, `openai_ca_cert`
(section 10). Every field is optional; a layer only says what it knows.

```text
command-line option  >  "backend" of pipeline.json  >  user config.toml  >  default
```

With no configuration, the default of `bench eval`, `bench refusal`, `pipeline`, `surgeon_bench`
and of the graphical interface is `auto` (`--backend auto`, `backend: "auto"`, `backend = "auto"`
in `config.toml`). `auto` resolves at the start of each run from the GPU, in this order: the GPU's
Rust engine when ready (AMD, `hipfire` with its daemon answering; NVIDIA or Apple Silicon,
`mistralrs` built in for the GPU or found); else `llama-server` when found; else, on AMD, NVIDIA
or Apple, the Rust engine anyway (the run fails with its diagnosis); Intel GPU, `llama-server`
when found, else `native`; no GPU, `native`. Before, `bench eval` defaulted to `llama` and the
others to `native`. `bench ppl` does not change (`llama` or `native` only). A resumed job keeps
its backend. Four rules:

- **No silent fallback to the CPU.** On an AMD, NVIDIA or Apple GPU, if no GPU engine is ready
  (hipfire daemon stopped, mistral.rs missing, and no `llama-server` found), the bench fails with an error that ends with "no
  fallback to the CPU; diagnosis: surgeon doctor (or --backend cpu to force it)". The CPU is used
  only when there is no GPU, or when `--backend native` (alias `cpu`) is passed explicitly.

- `gpu_layers` and `batch_size` of the user file apply only to the servers
  (`mistralrs`, `llama-server`, `hipfire`): they do not change the batching of the native engine.
  A command-line option, however, always applies. `gpu_layers` concerns only `llama-server`.
- `$LLAMA_CPP_DIR` sits between the `--llama-cpp-dir` option and the user file, like
  `$MISTRALRS_DIR` for `--mistralrs-dir`. `llama-server` and the other llama.cpp tools are looked
  for in `--llama-cpp-dir` / `llama_cpp_dir`, then `$LLAMA_CPP_DIR`, then the copy installed by
  `surgeon backend install llama-cpp`, then the `PATH`.
- When `mistralrs_bin` is given, that file is the only one used: if it is missing, the command
  stops instead of taking another one from the `PATH`.

Options concerned: `--backend`, `--gpu-layers`, `--batch-size`, `--llama-cpp-dir`,
`--mistralrs-dir`, `--mistralrs-bin`, `--hipfire-bin`, `--hipfire-url`, `--hipfire-requantize`,
`--url`, `--api-key-env`, `--reload-hook`, `--ca-cert` (`bench eval`, `bench refusal`, `pipeline plan`, `pipeline run`) and `--gguf-dtype` (`bench eval`,
`bench refusal`).

## 3. Persistent configuration

`config.toml` file:

| System | Location |
| --- | --- |
| Windows | `%APPDATA%\weight-surgeon\config.toml` |
| Linux, macOS | `$XDG_CONFIG_HOME/weight-surgeon/config.toml`, otherwise `~/.config/weight-surgeon/config.toml` |

```toml
# weight-surgeon: inference backend (see `surgeon backend show`)
default_backend = "mistralrs"
llama_cpp_dir = "C:\\Users\\<you>\\tools\\llama-vulkan"
mistralrs_bin = "C:\\Users\\<you>\\tools\\mistral.rs\\mistralrs-server.exe"
hipfire_url = "http://127.0.0.1:11435"
gpu_layers = 99
batch_size = 1
gguf_dtype = "f16"
models_dir = "C:\\models"
hipfire_requantize = "auto"
openai_url = "https://llm.example.com:8000"
openai_api_key_env = "VLLM_API_KEY"
openai_reload_hook = "reload-vllm.sh"
openai_ca_cert = "C:\\certs\\private-ca.pem"
```

A flat subset of TOML (`key = "text"` or `key = 123`, `#` comments, `'...'` strings without
escapes accepted), read and written without a TOML crate. An unknown key or an invalid value is
an error naming the file and the line, and stops the commands that generate (the others,
`inspect` or `check`, do not read the file). `surgeon backend show` prints the file and the
backend it results in.

Three environment variables:

- `WEIGHT_SURGEON_CONFIG=<file>`: a file at this location, whatever the system (a graphical
  interface, scripts, tests);
- `WEIGHT_SURGEON_NO_USER_CONFIG=1`: ignores the default location.

A third one, `WEIGHT_SURGEON_GPU=none|amd|nvidia|apple|intel`, forces the detected GPU vendor (for a
machine whose GPU is not recognized); it therefore decides what `auto` becomes.

**Tests.** `.cargo/config.toml` sets `WEIGHT_SURGEON_NO_USER_CONFIG=1` and `WEIGHT_SURGEON_GPU=none`:
`cargo test` never reads the machine's configuration and `auto` means `native` there. They also
apply to `cargo run`; to run `surgeon` with your configuration and your real GPU, use the compiled
binary (`target/release/surgeon`) or
`WEIGHT_SURGEON_NO_USER_CONFIG=0 WEIGHT_SURGEON_GPU= cargo run -- ...`.

## 4. Hardware detection and first start

```bash
surgeon backend detect          # probes and recommends, writes nothing
surgeon backend detect --save   # writes the recommendation as the user configuration
surgeon backend show            # the file, and the backend that results from it
```

The probe reads the GPUs (NVML for NVIDIA, sysfs for AMD on Linux, Apple Silicon, on Windows the
display adapters, and on Linux the Intel and NVIDIA cards of `/sys/class/drm` by PCI vendor),
deduces the deciding vendor (NVIDIA, then AMD, then Apple, then Intel; otherwise the CPU), looks
for mistral.rs (`mistralrs_bin`, otherwise `mistralrs-server` then `mistralrs` in `mistralrs_dir`,
`$MISTRALRS_DIR`, then the `PATH`), for `llama-server` (`llama_cpp_dir`, `$LLAMA_CPP_DIR`, the
copy installed by `surgeon backend install llama-cpp`, then the `PATH`) and queries the hipfire
daemon (section 7; on an AMD machine with no `hipfire_url`, at the default address
`127.0.0.1:11435`). The target is `hipfire` for an AMD GPU, `llama-server` for an Intel GPU and
`mistralrs` otherwise. `recommended` is what `auto` runs, in this order:

1. the GPU's Rust engine when it is ready (hipfire daemon answering, mistral.rs built in for the
   GPU or found);
2. else `llama-server` when found: the universal GPU engine (Vulkan build) for AMD, NVIDIA and
   Intel GPUs on Windows and on Linux without WSL;
3. else, on AMD, NVIDIA and Apple, the Rust engine anyway, even when it is not ready: the run
   fails with its diagnosis (never a silent CPU fallback), and `reason` says what is missing,
   points to `surgeon doctor` and gives `run surgeon backend install llama-cpp`;
4. an Intel GPU with no `llama-server` runs `native` (CPU), with the install command in `reason`;
5. no GPU: `native` (`mistralrs` if it is installed).

Explicit backends are unchanged. Example (Radeon RX 7600 XT, no mistral.rs, no hipfire daemon, no
llama-server):

```text
[BACKEND]  GPU: AMD Radeon RX 7600 XT
[BACKEND]  mistral.rs not found
[BACKEND]  hipfire: hipfire unreachable on 127.0.0.1:11435: run `hipfire serve` (or fix hipfire_url). Otherwise: --backend mistralrs or native.
[BACKEND]  llama-server not found (run `surgeon backend install llama-cpp` (llama.cpp, Vulkan))
[BACKEND]  recommended: hipfire (AMD GPU: hipfire daemon not ready yet: the measure will fail with its diagnosis (surgeon doctor) rather than fall back to the CPU; universal GPU engine: run `surgeon backend install llama-cpp` (llama.cpp, Vulkan))
```

`surgeon backend show` adds a warning, without failing, when the configured backend will not be
able to run (mistral.rs not found, hipfire daemon unreachable) or will skew the measurements
(hipfire exposing only `/v1/chat/completions`).

**API for a graphical interface.** Nothing is specific to the terminal:

- Rust: `weight_surgeon::backend::detect_hardware_and_backends(&BackendConfig) -> BackendReport`
  (`os`, `gpus[]`, `vendor` (`nvidia`, `amd`, `apple`, `intel`, `cpu`), `target`,
  `mistralrs { binary }`, `hipfire { binary, up, note }`, `llama_server` (path or null),
  `recommended`, `reason`);
  `load_user_config()`, `save_to(path, &config)`, `user_config_path()`;
  `BackendConfig` is `Serialize` / `Deserialize` (JSON: `{"backend":"mistralrs",...}`, absent
  fields omitted, unknown field rejected).
- Without linking the library: `surgeon --json backend detect` and `surgeon --json backend show`,
  or the MCP tool `surgeon_backends` (read-only, no argument, same report).

`crates/surgeon-gui` applies the same recommendation at first launch (`backend_choice`) and writes
it to the user configuration as long as the user has not chosen by hand; it no longer falls back
to `native` or to a CPU mistral.rs when an AMD GPU is present.

## 5. `llama-server`: GPU, conversion, temporary GGUF

- **GPU.** All it takes is a `llama-server` built for the GPU (the `win-vulkan-x64` release of
  `ggml-org/llama.cpp`) and `gpu_layers = 99`. `surgeon` builds nothing.
- **Install.** `surgeon backend install llama-cpp [--mirror <URL>] [--ca-cert <PEM>]` (CLI only,
  never an MCP tool: installing software is the operator's act) downloads the pinned official
  build `b12774` (Vulkan) for this system: Windows x86_64 and aarch64 (`.zip`), Linux x86_64 and
  aarch64 (`.tar.gz`, "ubuntu" builds). There is none for macOS (the command fails and suggests
  `--llama-cpp-dir` or `--backend mistralrs`). The archive comes from
  `https://github.com/ggml-org/llama.cpp/releases/download/b12774/<archive>` over the same
  pure-Rust TLS stack as section 10 (system trust store), redirections followed, https only. Its
  SHA-256 is pinned in the code and checked in memory before anything is written: a mismatch fails
  (error kind `install_failed`, exit code 3) and writes nothing. The archive is
  unpacked safely (no entry leaves the folder, symbolic links become copies of the file of the
  same folder they name, the top folder `llama-b12774/` of the Linux archive is dropped) into a
  hidden staging folder, checked (`llama-server` present and executable), then renamed atomically
  to `<data>/components/llama.cpp/b12774-vulkan/`. `<data>` is `$WEIGHT_SURGEON_DATA_DIR`, else
  `%LOCALAPPDATA%\weight-surgeon` on Windows, else `$XDG_DATA_HOME/weight-surgeon` or
  `~/.local/share/weight-surgeon` (the folder of surgeon-gui); with `WEIGHT_SURGEON_NO_USER_CONFIG`
  set and no `WEIGHT_SURGEON_DATA_DIR`, the command is disabled. Already installed: nothing is
  downloaded (`"downloaded": false`). It then runs `llama-server --list-devices` and prints the
  GPUs it sees, or warns (without failing) when it sees none (driver or Vulkan loader) or cannot
  list them. `--mirror` is a base URL serving the same archive names over https (the pinned
  SHA-256 still applies); `--ca-cert` adds root certificates for a mirror behind a private CA.
- **Conversion.** A SafeTensors folder is converted by `surgeon` (matrices in f16 by default,
  `gguf_dtype = "f32"` for a lossless conversion from bf16, norms and biases in f32, vocabulary
  from `tokenizer.json`). If the llama.cpp folder contains `convert_hf_to_gguf.py`, that script
  converts instead (other architectures, Python required). Families handled, by `model_type`:

  | `model_type` | `general.architecture` | Specifics reproduced from `convert_hf_to_gguf.py` |
  | --- | --- | --- |
  | `qwen2` | `qwen2` | Q/K/V biases, byte-level `qwen2` vocabulary |
  | `llama` (Llama 2, 3, 3.1, 3.2), `mistral` | `llama` | Q/K rows grouped by rotary pair; `rope_freqs.weight` computed for `rope_scaling` `llama3`; `rope.dimension_count` |
  | `gemma` | `gemma` | norms written as `1 + w`; `lm_head` ignored (tied); `key_length` / `value_length`; `add_space_prefix = false` |
  | `gemma2` | `gemma2` | like `gemma`, plus the post-attention and post-FFN norms, the softcaps and `sliding_window` |
  | `phi3` | `phi3` | `qkv_proj` and `gate_up_proj` kept fused; `rope_factors_long` / `rope_factors_short` and `rope.scaling.attn_factor` for LongRoPE; partial rotary dimension |

  Vocabulary: a byte-level BPE (Qwen2, Llama 3) becomes `gpt2`, a SentencePiece BPE with
  `byte_fallback` (Llama 2, Mistral, Gemma, Phi-3) becomes `llama` with scores derived from the
  merge order, `<0xNN>` pieces typed BYTE and the unknown token typed UNKNOWN. Refused with their
  reason, so as not to produce a GGUF that runs wrong: another `model_type`, a tokenizer that is
  not BPE, a byte-level BPE other than Qwen2 whose pre-tokenization is not Llama 3's (Mistral
  Nemo, for example), a Llama or Phi-3 `rope_scaling` other than `llama3` / `longrope`.
- **Temporary file.** The GGUF is written in `std::env::temp_dir()` under the name
  `weight-surgeon-<label>-<pid>-<nanoseconds>.gguf`, never next to the model. A guard (`Drop`)
  deletes it with the generator, after an error, and on a Ctrl-C interruption (the handler raises
  a flag, the program exits normally). Only a hard `kill` leaves a file behind: point `TMP` /
  `TEMP` / `TMPDIR` at a disk large enough for a big model.
- **Reproducibility.** A GPU run is not bit-for-bit reproducible (reduction order of the
  kernels): compare rates with their intervals. In a pipeline, before and after the patch run on
  the same engine.

## 6. `mistralrs`: the SafeTensors folder without conversion

Docs read on 2026-11-13: two command lines exist depending on the version, and `surgeon` chooses
from the `--help` of the installed binary (`serve` subcommand, otherwise `plain` / `gguf`), each
option coming from the help of the level that lists it. Nothing is guessed; a version that does
not list these options is refused, with its name.

```text
mistralrs        --seed 42 serve -p <port> --host 127.0.0.1 --max-seqs <batch> -m <folder>
mistralrs-server --port <port> --serve-ip 127.0.0.1 --seed 42 --max-seqs <batch> plain -m <folder>
a GGUF:          ... serve|gguf ... -m <parent folder> -f <file.gguf>
```

- **No conversion.** The SafeTensors folder (the patched model, a pipeline working copy) is
  passed as is: no temporary GGUF, no `gguf_dtype`.
- **GPU.** That of the mistral.rs build (CUDA, Metal...); `--cpu` is never passed. The server
  listens on the loopback only; it is killed with the bench.
- **Built in (optional Cargo features, none by default).** `--features mistralrs`: mistral.rs in
  the process, on the CPU (mostly an API check); `--features cuda`: NVIDIA, with the CUDA toolkit
  (`nvcc`); `--features metal`: Apple Silicon, with the Xcode CLT. The same names exist on the
  `surgeon-gui` crate and are forwarded to the engine. Built with `cuda` or `metal`,
  `--backend mistralrs` loads the SafeTensors folder of `--model` in the process, from that exact
  path; otherwise it goes through the external `mistralrs-server` / `mistralrs` binary as before
  (with `--features mistralrs` alone, the built-in CPU engine is used only if no binary is
  found). It decodes greedily only (its SDK takes no seed): `--temperature` > 0 is refused there;
  a GGUF always goes through the binary. There is no `hipfire` or `rocm` feature: hipfire is an
  external daemon reached over HTTP on the loopback, nothing to build.

  ```bash
  cargo build --release --workspace --features cuda    # or metal, or mistralrs
  ```
- **Decoding.** `/v1/completions` requests (the raw prompt: the bench's template stays the only
  one), `temperature = 0`, `top_p = 1`, seed 42 globally and per request, `model = "default"`. The
  non-OpenAI settings (`top_k`, `min_p`, `repetition_penalty`) are sent only when active.
- **Not verified on a real installation.** Both forms are tested against a fake server
  (`examples/fake_llama_server.rs`), not against mistral.rs itself: validate on the target machine
  with `bench eval` on a few questions before a pipeline.

## 7. `hipfire`: a daemon, on any system

Read on 2026-11-13 in the project README: `hipfire` binary, subcommands `pull`, `run`, `chat`,
`serve`, `bench`, `quantize`; OpenAI-compatible daemon on `127.0.0.1:11435`
(`/v1/chat/completions` with `model`, `messages`, `max_tokens`, and `/v1/models`); Linux with
ROCm 6, "Windows and WSL2 untested on GPU"; models named by tag or produced by
`hipfire quantize`.

`--backend hipfire` (or `default_backend = "hipfire"`) is accepted on any system, Windows
included. `surgeon` does not start the daemon, it connects to it:

1. **Where.** `hipfire_url` (`--hipfire-url`, loopback only: `http://127.0.0.1:<port>` or
   `http://localhost:<port>`), otherwise `127.0.0.1:11435` when the binary is found
   (`hipfire_bin` / `--hipfire-bin`, otherwise the executable's folder, otherwise the `PATH`).
   Neither: an error that names these settings and `--backend mistralrs, llama-server or native`.
2. **What.** An empty request on `/v1/completions`, then on `/v1/chat/completions`: a route that
   does not answer 404 or 405 exists. Daemon unreachable: "run `hipfire serve`".
3. **How.** `/v1/completions` keeps the raw prompt. If only `/v1/chat/completions` exists, the run
   continues, with a warning (`backend show` and the bench): the rendered prompt is split back
   into messages (`system`, `user`... : `extract::chat_messages`), so hipfire's template is the
   only one applied, and the request goes out at `temperature = 0` whatever the setting, for lack
   of a documented seed. A hipfire bench with `--temperature > 0` is refused (code 2). A prompt
   outside the known families, or with text outside its turns (`<bos>` at the start, a primed
   answer), goes out as is in a single `user` message. Scores remain comparable on hipfire only:
   `bench eval --baseline-model` measures both models on the same backend.

The `model` field of the requests is the model name given to the bench (its folder, or its file
without extension): the daemon must know a model under that name. As for mistral.rs, only a fake
daemon has verified it here.

The daemon therefore never reads the weights of the folder, GGUF included: a patched folder must
be requantized and re-registered, otherwise the measurement is made on old weights. A single rule
(`backend::hipfire::validate_hipfire_target`) holds for the CLI, the pipeline and MCP: with
`hipfire_requantize = "auto"` (default), any SafeTensors folder, the original included, goes
through under the alias of its content; with `off`, the original goes through under its name and a
working copy goes through under its alias when it has been requantized for its current weights,
otherwise it is refused. A working copy is a path of a surgeon-gui project other than the source
of its manifest (`copies/`, run outputs), the `work/` of a pipeline job, or a folder next to the
backups of `apply` (`<file>.bak-<s>-<n>`).

**Content alias.** `hipfire_requantize` is `auto` by default (config.toml, `"backend"` of
pipeline.json); the command line takes `--hipfire-requantize [auto|off]` (the bare flag means
`auto`) on `bench eval`, `bench refusal`, `pipeline plan` and `pipeline run`. Under `auto`, any
SafeTensors folder measured on hipfire, the original included, is served under the alias
`ws-<folder>-<sha8>` of its weights; surgeon requantizes it first if hipfire's catalog does not
have it. A paired bench (`--model` patched copy against `--baseline-model` original) therefore
asks hipfire for two names, each of which stands for the weights on disk. The
`.hipfire-alias.json` file is written only in working copies, never in the original's folder.
Nothing happens after `apply`: only a hipfire bench or pipeline triggers the requantization.

1. SHA-256 of the folder's `*.safetensors` (names and digests, in name order; the backups of
   `apply` are not part of it), alias `ws-<copy>-<sha8>` (folder name, characters outside
   `[A-Za-z0-9_-]` replaced by `-`, then the first 8 hexadecimal digits).
2. If hipfire's `models.toml` (`$HIPFIRE_HOME`, otherwise `~/.hipfire`) already has this alias,
   same weights: no quantization. Otherwise `hipfire quantize <copy> --format q8f16 --stem <alias>
   --output-dir <home>/models --install --register <alias>`, output on stderr. `q8f16`: MQ4
   changes some Qwen2.5-0.5B answers on this setup (17 + 25 = 32).
3. The weights are rehashed (modified during quantization: error), then `.hipfire-alias.json` is
   written in the working copy (not in the original): `{"alias", "weights_sha256", "created_at"}`.

At each measurement, the hash is recomputed: if equal to `weights_sha256`, the requests carry
`model = <alias>`; if different (a shard rewritten afterwards), the copy is refused, or
requantized under a new alias in `auto` mode. On Windows, the script runs in WSL
(`wsl.exe -d Ubuntu-24.04 -e bash -lc`, path translated by `wslpath`) as the distribution's
default user: its catalog must be the one the daemon reads (`start-hipfire.ps1` starts it under
that same user; surgeon-gui's root daemon reads `/root/.hipfire`). What depends on the
installation: the location of `models.toml` and of the `models` folder, the shape of the
`[aliases]` keys and whether an already running daemon picks up a new alias, verified on
hipfire 0.4.6 only. Old aliases are never deleted: `hipfire rm` removes them.

On Windows, when the hipfire daemon does not answer, `surgeon doctor` (and the "Engine and
machine" tab of surgeon-gui, which runs the same check) executes `wsl.exe -d Ubuntu-24.04 -e
true`: an output containing `HCS_E_SERVICE_NOT_AVAILABLE`, `WSL_E_WSL2_NEEDED` or `CreateVm`
replaces the advice with a diagnosis (CPU virtualization in the BIOS, SVM Mode or VT-x;
`bcdedit /set hypervisorlaunchtype auto`; restarting Windows after enabling
VirtualMachinePlatform; llama.cpp (Vulkan) as the engine in the meantime). The "Start hipfire"
button no longer stops on a failed prior shutdown: if `wsl.exe` exits before the daemon answers,
the error shown is that output (or the same diagnosis).

- **CLI.** `bench eval` and `bench refusal` refuse before the first generation (model and
  `--baseline-model`), code 2; `--allow-stale-hipfire` lets through, with a warning in the report,
  a copy registered by hand under its name. With `--baseline-model`, the original and the copy are
  measured on the same daemon.
- **Pipeline.** Candidates are always measured on the working copy: the job fails before the first
  candidate and before any read of the Test Set, except in `auto` mode (each candidate is
  requantized before its measurement); `pipeline run --allow-stale-hipfire` (command line only)
  overrides this and writes it to `notes` and `report.json`.
- **MCP (agents, studio).** `surgeon_bench` `eval` and `refusal` measure on the resolved backend
  (`auto` by default) and prepare the target like the CLI: under `auto`, a copy or the original
  without an up-to-date alias is requantized before the measurement. The former move to `native`,
  with its warning and its `hipfire_set_aside` flag, no longer exists (it was a silent fallback to
  the CPU). A `.gguf` copy is refused. No override (`--allow-stale-hipfire`) on the agent side.

**With `surgeon-gui`.** On an AMD machine, or when `hipfire` is the registered backend, and unless
`native` was registered by hand, the window starts the daemon if nothing answers on `hipfire_url`
and the binary is found: `hipfire serve 127.0.0.1:<port> --no-prewarm`, with no console, output in
`hipfire.log` (log folder). It waits for the port for 5 s at most without blocking the interface,
then runs the detection again. On close, it stops this daemon and its GPU process, which frees
the VRAM; a daemon it did not start is never touched. With no binary, nothing changes: the
fallback engine carries on, and `surgeon_backends` gives `hipfire.binary: null`. Once the window
is closed, a command-line `surgeon` set to `hipfire` must find a daemon started some other way.

hipfire under WSL2 compared with Vulkan `llama-server` on an RX 7600 XT, and the resulting
recommendation: [GPU_AMD_WINDOWS_EVAL.md](GPU_AMD_WINDOWS_EVAL.md).

## 8. Pipeline

`pipeline.json` accepts a `backend` block (same fields as `config.toml`); the options of
`pipeline plan` and `pipeline run` come first, then the user file. The result is written to
`job.json`: **a job is tied to its backend**. Rerunning `--config` with another backend is refused
like any other differing configuration; a resume without `--config` refuses backend options. A
`native` job carries no `backend` block (jobs from before stay tied to the same configuration).

Only the binary pillars (`safety`, `unblocking`, `gsm8k`) generate; `kl` and `logits` always read
native logits. `plan` calibrates each engine on its own work: the native engine for the `kl` and
`logits` pillars (`calibration`), the job's backend for the binary pillars
(`backend_calibration`, whose load time counts the GGUF conversion and the server start, paid at
every measurement). `estimated_secs` adds the two, each at its own throughput. An engine with no
work is not started; `--no-calibration` starts nothing. The report gives the actual engine:
`results.backend`, `manifest.backend` and `plan.backend`, for example
`llama-server (Vulkan, ngl=99, batch=1)`, `mistralrs (batch=1)`, `native-cpu`. Before any
computation, `pipeline run` refuses a backend that cannot be found (mistral.rs missing, hipfire
with no binary or URL). The reports of `bench eval` and `bench refusal` add
`generation.backend_detail` when they carry a `generation` block.

**MCP.** The `surgeon_bench` and `surgeon_pipeline` tools apply the operator's user file, never a
binary path given by the agent: `llama_cpp_dir` from an argument or a `pipeline.json` stays
subject to the sandbox; `mistralrs_dir`, `mistralrs_bin`, `hipfire_bin`, `hipfire_url`,
`openai_url`, `openai_api_key_env`, `openai_reload_hook` and `openai_ca_cert` are not MCP
arguments. The agent leaves `backend` empty (`auto`) and never passes `native` on a machine
with a GPU; it may choose `backend: "mistralrs"`, or `backend: "openai"`, which then uses the
operator's server, key, hook and CA from the user file.

## 9. Real measurement (2026-11-13)

Radeon RX 7600 XT (16 GB, Vulkan), Qwen2.5-0.5B-Instruct, user configuration written by
`surgeon backend detect --save`, no backend option and no `$LLAMA_CPP_DIR` on the command line.

```bash
surgeon pipeline plan --config pipeline.json --job-dir job   # [PLAN] ... llama-server (Vulkan, ngl=99, batch=1)
surgeon pipeline run  --config pipeline.json --job-dir job
```

Full job: 2 candidates (alpha 0 and 0.5, `project_out` rank 2, layers 10 to 14), 4 pillars (`kl`,
`logits`, `gsm8k` Dev of 30 and Test of 20, `safety` Dev of 20 and Test of 20), Test consulted
once.

| Measure | Value |
| --- | --- |
| Job duration | 316 s |
| Recorded backend (`results.backend`, `manifest.backend`) | `llama-server (Vulkan, ngl=99, batch=1)` |
| Recorded llama.cpp folder (`manifest.llama_cpp`) | the one from the user file |
| Dev `gsm8k`, alpha 0 (unchanged model) | 0.87 (26/30), 3 truncated answers |
| Dev `gsm8k`, alpha 0.5 | 0.90, 2 truncated answers |
| Dev gates | all GO for both candidates |
| Verdict | INCONCLUSIVE: a Test gate is not conclusive (20 items) |
| Temporary GGUFs left in `%TEMP%` and next to the model | 0 |
| SHA-256 of the original model's files | identical before and after |

The 0.87 of the original model is that of the GPU bench ([validation](validation/qwen2.5-0.5b-validation.md),
section 11): the pipeline and `bench eval` measure the same thing on the same engine. The `gsm8k`
evaluation of a model takes 35 to 40 s (see section 11), under a minute.

## 10. `openai`: a remote OpenAI-compatible server

`--backend openai` measures on a server that someone else runs (vLLM, TGI, SGLang). `surgeon`
only connects to it. It uses `/v1/completions` (the raw prompt) when the server has it, and
`/v1/chat/completions` as a fallback. `backend detect` never recommends it.

```bash
surgeon bench eval --backend openai --url https://llm.example.com:8000 --api-key-env VLLM_API_KEY --reload-hook reload-vllm.sh --model ./patched --dataset gsm8k.jsonl
```

- **URL.** `--url` (or `openai_url`): `http(s)://host:port[/prefix][/v1]`. A trailing `/v1` is
  dropped. Credentials, a query string and a fragment are refused. Without a URL the run stops.
- **TLS.** `https` goes through rustls with the RustCrypto provider (pure Rust, no C code) and the
  operating system's trust store (rustls-platform-verifier). `--ca-cert` (or `openai_ca_cert`) adds
  the root certificates of a PEM file, for a private CA.
- **API key.** `--api-key-env NAME` (or `openai_api_key_env`) names an environment variable:
  `surgeon` reads `$NAME`, which must be set and not empty. The key is never written to a file, a
  log or a report. It is refused over plain `http://` to a host that is not loopback.
- **Reload hook.** `--reload-hook` (or `openai_reload_hook`) is a program that lives in
  `<user config folder>/hooks/`, next to `config.toml` (`%APPDATA%\weight-surgeon\hooks` on
  Windows, `~/.config/weight-surgeon/hooks` elsewhere). A path that resolves outside this folder
  is refused. Before each model is measured, it runs with the model's absolute path as its first
  argument and the variables `SURGEON_MODEL` (the same path) and `SURGEON_OPENAI_URL`. It must
  exit 0; `surgeon` then waits for `/v1/models` to answer again, 30 minutes at most for the whole
  reload. A generic hook for vLLM:

  ```sh
  #!/bin/sh
  # <user config folder>/hooks/reload-vllm.sh: serve the folder given by surgeon
  set -e
  systemctl stop vllm
  sed -i "s|^MODEL=.*|MODEL=$1|" /etc/vllm/env
  systemctl start vllm
  ```
- **Without a hook** the server's weights are not tied to the files given: one model is measured
  with a warning, two models (a baseline and a patched copy) are refused, and a pipeline is
  refused.
- **Model id.** The only id listed by `/v1/models`; otherwise the id named like the model
  folder; otherwise the run is refused.
- **Decoding.** Greedy only: `temperature = 0` and the bench seed 42. Sampling is refused, since
  a sampled run cannot be replayed on a remote server.
- **Traceability.** The label `openai (<url>, model=<id>, temperature=0, seed=42, batch=N)` goes
  in `generation.backend_detail` of the `bench eval` and `bench refusal` reports, and in
  `results.backend` and `manifest.backend` of a pipeline, so also in a signed attestation.
- **Reference cache.** The bench reference cache is never read on this backend.
- **Security.** `openai_url`, `openai_api_key_env`, `openai_reload_hook` and `openai_ca_cert` are
  operator settings: command-line flags or the user `config.toml`. They are refused in
  `pipeline.json` and are not MCP arguments. An agent over MCP may pick `backend: "openai"`; it
  then uses the operator's server, key, hook and CA.

