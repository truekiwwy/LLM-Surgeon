# Inference backends and user configuration

Who generates the answers of `surgeon bench eval`, `bench refusal`, `surgeon pipeline` and the MCP
tools `surgeon_bench` / `surgeon_pipeline`, how that choice is remembered, and how a graphical
interface uses it at first start. Code: `src/backend/`.

## 1. The backends

`auto` is not an engine: it is the default of `bench eval`, `bench refusal`, `eval`, `pipeline`, of
`surgeon_bench` (modes `eval` and `refusal`) and of the graphical interface. It chooses at the
start of each run from the machine's accelerator (sections 4 and 4 bis): the Rust engine of the
accelerator (AMD GPU, `hipfire`; NVIDIA GPU or Apple Silicon, `mistralrs`); with no accelerator,
`native` (CPU). When that engine is not ready, or the accelerator has none here (TPU, Trainium,
Gaudi, Intel GPU), the run fails with its way out, it never falls back to the CPU. `native` also
has the alias `cpu`.

| Backend | Hardware | What it is | Status |
| --- | --- | --- | --- |
| `mistralrs` | GPU depending on the build (CUDA, Metal...) or CPU | A local [mistral.rs](https://github.com/EricLBuehler/mistral.rs) server (`mistralrs-server`, or `mistralrs serve`) that loads the SafeTensors folder as is, without conversion (a `.gguf` is also accepted). | Engine of `auto` for NVIDIA and Apple Silicon when ready; with no GPU, recommended by `backend detect` when installed (section 4). Can be built into surgeon with `--features cuda` or `metal` (section 6). |
| `hipfire` | AMD GPU, HIP/ROCm | External daemon [`warpfront/hipfire`](https://github.com/warpfront/hipfire), already running or started by `surgeon-gui`. | Engine of `auto` for an AMD GPU when the daemon answers; any system, Windows included through WSL2 (section 7). |
| `native` | CPU | `surgeon`'s own pure Rust generator (Qwen2, Llama/Mistral, Qwen3, Qwen3-MoE, Gemma 2/3, Mistral 3, gpt-oss in SafeTensors). No external program. | Engine of `auto` with no GPU, or forced by `--backend native` (alias `cpu`). Never a fallback on an AMD, NVIDIA or Apple GPU: see section 2. |
| `openai` | the remote server's | A remote OpenAI-compatible server (vLLM, TGI, SGLang) run by someone else; `surgeon` connects to it and never starts it (section 9). | Never recommended by `backend detect`: only with `--backend openai` (or `default_backend = "openai"`). |

All of them share the `TextGenerator` interface (`src/eval/generator.rs`): a bench does not know
which one it uses. The servers go through the same client (`src/eval/server.rs`), which speaks
OpenAI's `/v1/completions` or `/v1/chat/completions`. `src/backend/` adds the common settings,
their order of priority, the machine probe and the labels of the reports.

llama.cpp and Vulkan support was removed: the `llama`, `llama-completion` and `llama-server`
backends, `surgeon backend install`, `--llama-cpp-dir` and `$LLAMA_CPP_DIR` no longer exist. The
same engines also generate for `surgeon eval` and for the LLM judges (`--judge-backend`).

## 2. Settings and priority

`BackendConfig` (`src/backend/config.rs`): `backend`, `batch_size`,
`mistralrs_dir`, `mistralrs_bin`, `hipfire_bin`, `hipfire_url`, `models_dir`
(model folder that surgeon-gui opens read-only to its agents), `hipfire_requantize`
(`auto` or `off`, section 7), `openai_url`, `openai_api_key_env`, `openai_reload_hook`, `openai_ca_cert`
(section 9). Every field is optional; a layer only says what it knows.

```text
command-line option  >  "backend" of pipeline.json  >  user config.toml  >  default
```

With no configuration, the default of `bench eval`, `bench refusal`, `eval`, `pipeline`,
`surgeon_bench` and of the graphical interface is `auto` (`--backend auto`, `backend: "auto"`,
`backend = "auto"` in `config.toml`). `auto` resolves at the start of each run from the GPU:
AMD, `hipfire` with its daemon answering; NVIDIA or Apple Silicon, `mistralrs` built in for the
GPU or found; no accelerator, `native`; any other accelerator, a failure (section 4 bis). `bench ppl` is native only and takes no backend. A resumed job
keeps its backend. Three rules:

- **No silent fallback to the CPU.** On any accelerator, if its engine is not ready (hipfire
  daemon stopped, mistral.rs missing) or does not exist here, the run fails with the way out
  (section 4 bis). The CPU is used only when there is no accelerator, or when `--backend native`
  (alias `cpu`) is passed explicitly.
- `batch_size` of the user file applies only to the servers (`mistralrs`, `hipfire`): it does
  not change the batching of the native engine. A command-line option, however, always applies.
  `$MISTRALRS_DIR` sits between the `--mistralrs-dir` option and the user file.
- When `mistralrs_bin` is given, that file is the only one used: if it is missing, the command
  stops instead of taking another one from the `PATH`.

Options concerned: `--backend`, `--batch-size`, `--mistralrs-dir`, `--mistralrs-bin`,
`--hipfire-bin`, `--hipfire-url`, `--hipfire-requantize`, `--url`, `--api-key-env`,
`--reload-hook`, `--ca-cert` (`bench eval`, `bench refusal`, `eval`, `pipeline plan`,
`pipeline run`). The LLM judges (`bench refusal --judge llm|both`, `bench judge-eval`) take
`--judge-backend` (same values, default `auto`) and the same engine location options.

## 3. Persistent configuration

`config.toml` file:

| System | Location |
| --- | --- |
| Windows | `%APPDATA%\weight-surgeon\config.toml` |
| Linux, macOS | `$XDG_CONFIG_HOME/weight-surgeon/config.toml`, otherwise `~/.config/weight-surgeon/config.toml` |

```toml
# weight-surgeon: inference backend (see `surgeon backend show`)
default_backend = "mistralrs"
mistralrs_bin = "C:\\Users\\<you>\\tools\\mistral.rs\\mistralrs-server.exe"
hipfire_url = "http://127.0.0.1:11435"
batch_size = 1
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
backend it results in. A file that still has `llama_cpp_dir`, `gpu_layers` or `gguf_dtype` fails
to load with "<key>: llama.cpp support was removed, delete this line", and
`default_backend = "llama-server"` (or `llama`, `llama-completion`) fails with "unknown backend
... the llama.cpp backends were removed".

Two environment variables:

- `WEIGHT_SURGEON_CONFIG=<file>`: a file at this location, whatever the system (a graphical
  interface, scripts, tests);
- `WEIGHT_SURGEON_NO_USER_CONFIG=1`: ignores the default location.

A third setting, `WEIGHT_SURGEON_GPU=none|cpu|nvidia|amd|apple|gaudi|tpu|trainium|intel`, forces the
detected accelerator family (for a machine whose accelerator is not recognized); it therefore
decides what `auto` becomes (section 4 bis).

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
display adapters, and on Linux the cards of `/sys/class/drm` by PCI vendor), deduces the deciding
vendor, looks for mistral.rs (`mistralrs_bin`, otherwise `mistralrs-server` then `mistralrs` in
`mistralrs_dir`, `$MISTRALRS_DIR`, then the `PATH`) and queries the hipfire daemon (section 6; on
an AMD machine with no `hipfire_url`, at the default address `127.0.0.1:11435`). `recommended` is
what `auto` runs:

1. the accelerator's Rust engine when it is ready (hipfire daemon answering, mistral.rs built in
   for the GPU or found);
2. else `auto` itself: each run then fails with the way out, which `reason` carries (never a
   silent CPU fallback);
3. no accelerator: `native` (`mistralrs` if it is installed).

The families, the detection and the way out per family are in section 4 bis.

Explicit backends are unchanged. Example (Radeon RX 7600 XT, no mistral.rs, no hipfire daemon):

```text
[BACKEND]  GPU: AMD Radeon RX 7600 XT
[BACKEND]  mistral.rs not found
[BACKEND]  hipfire: hipfire unreachable on 127.0.0.1:11435: run `hipfire serve` (or fix hipfire_url). Otherwise: --backend mistralrs or native.
[BACKEND]  recommended: auto: no engine ready for this accelerator (surgeon doctor) (AMD GPU detected but the hipfire daemon (ROCm/HIP) does not answer: start it (see surgeon doctor) or give --hipfire-url; or serve the model with vLLM ROCm, SGLang ROCm or Lemonade Server and measure it with --backend openai --url <server>; never the CPU instead; --backend cpu forces it)
```

The text in parentheses is the `reason` of the report: the way out of section 4 bis.

`surgeon backend show` adds a warning, without failing, when the configured backend will not be
able to run (mistral.rs not found, hipfire daemon unreachable) or will skew the measurements
(hipfire exposing only `/v1/chat/completions`).

**API for a graphical interface.** Nothing is specific to the terminal:

- Rust: `weight_surgeon::backend::detect_hardware_and_backends(&BackendConfig) -> BackendReport`
  (`os`, `gpus[]`, `vendor` (`nvidia`, `amd`, `apple`, `gaudi`, `tpu`, `trainium`, `intel`, `cpu`), `target`,
  `mistralrs { binary }`, `hipfire { binary, up, note }`,
  `recommended`, `reason`);
  `load_user_config()`, `save_to(path, &config)`, `user_config_path()`;
  `BackendConfig` is `Serialize` / `Deserialize` (JSON: `{"backend":"mistralrs",...}`, absent
  fields omitted, unknown field rejected).
- Without linking the library: `surgeon --json backend detect` and `surgeon --json backend show`,
  or the MCP tool `surgeon_backends` (read-only, no argument, same report).

`crates/surgeon-gui` applies the same recommendation at first launch (`backend_choice`) and writes
it to the user configuration as long as the user has not chosen by hand; it no longer falls back
to `native` or to a CPU mistral.rs when an AMD GPU is present.

## 4 bis. Accelerators and `auto`

**Families.** The `vendor` of the `backend detect` report and of the `gpu` report of
`surgeon doctor`:

| Family | Hardware |
| --- | --- |
| `nvidia` | GeForce / RTX workstation GPUs, RTX PRO 6000, L40S, Hopper (H100, H200), Blackwell (B200, GB200, B300) |
| `amd` | Radeon RX and Instinct (MI250, MI300X, MI325X, MI355X), seen through the ROCm sysfs detection |
| `apple` | Apple Silicon (M1 to M4) |
| `gaudi` | Intel Gaudi 2 / Gaudi 3 (Habana) |
| `tpu` | Google Cloud TPU (v5p, v6e Trillium, v7 Ironwood) |
| `trainium` | AWS Trainium (Trainium2, Trainium3) and Inferentia (Inferentia2), the Neuron devices |
| `intel` | Intel Arc / Xe GPUs and Intel Data Center GPU Max (an integrated Intel GPU next to another accelerator does not decide) |
| `cpu` | no accelerator |

When several are present, the first of NVIDIA, AMD, Apple, Gaudi, TPU, Trainium, Intel decides.

**Detection**, without any external C/C++ SDK:

- the hardware probe: NVML for NVIDIA, ROCm sysfs for AMD, Apple Silicon on macOS;
- Windows: the display adapters (WMI `Win32_VideoController`);
- Linux: the PCI functions of `/sys/bus/pci/devices` by vendor and class: `0x10de` NVIDIA and
  `0x8086` Intel display functions, `0x1ae0` Google (TPU), `0x1d0f` Amazon (Neuron devices),
  `0x1da3` Habana (Gaudi). The network, storage and bridge functions of those vendors (gVNIC,
  ENA, NVMe) are ignored;
- Linux, for a kind the PCI scan did not see: the device nodes `/dev/accelN` (Cloud TPU; the
  `/dev/accel/` folder of an Intel NPU is not a TPU), `/dev/neuronN`, `/dev/hlN`;
- the Cloud TPU variables `TPU_ACCELERATOR_TYPE` (names it, for example "Google Cloud TPU
  v5p-8") and `TPU_NAME`;
- on EC2, the instance type in `/sys/devices/virtual/dmi/id/product_name` names the Neuron chip
  (`trn2.48xlarge` gives "AWS Trainium2 on trn2.48xlarge").

Repeated devices are listed once with a count, "(x8)". `WEIGHT_SURGEON_GPU` forces the family
(section 3).

**Routing of `--backend auto`** (the default), at the start of each run. It is fail-closed: never
a silent CPU fallback, `--backend cpu` forces the CPU explicitly. When the engine is not ready,
the run fails (exit code 2 on the CLI, error kind `invalid_input`); the same text is the `reason`
of `backend detect` and the failed `gpu` check of `surgeon doctor`.

| Family | Engine when ready | Otherwise (the way out) |
| --- | --- | --- |
| `nvidia` | `mistralrs` (a CUDA build of mistral.rs) | A mistral.rs built with CUDA (`--mistralrs-bin` or `mistralrs_bin`) for single-GPU runs. For multi-GPU or tensor-parallel clusters (H100, H200, B200), serve with vLLM, SGLang, TGI or TensorRT-LLM and measure with `--backend openai --url <server>`. |
| `amd` | `hipfire` (the ROCm/HIP daemon answers) | Start the hipfire daemon (see `surgeon doctor`) or give `--hipfire-url`; or serve with vLLM ROCm, SGLang ROCm or Lemonade Server and use `--backend openai`. |
| `apple` | `mistralrs` (a Metal build) | A mistral.rs built with Metal, or serve with mlx-lm.server or vllm-mlx and use `--backend openai`. |
| `tpu` | none in this binary | TPU ASICs need XLA toolchains outside the pure Rust binary: serve with vLLM TPU, JetStream or a MaxText OpenAI-compatible server and use `--backend openai`, or `--backend cpu`. |
| `trainium` | none | The Neuron SDK stays outside: vLLM Neuron or AWS NeuronX Distributed Inference and `--backend openai`, or `--backend cpu`. |
| `gaudi`, `intel` | none | OpenVINO Model Server, IPEX-LLM, vLLM Intel XPU or vLLM Gaudi and `--backend openai`, or `--backend cpu`. |
| `cpu` | `native` (or mistral.rs when one is found or built in) | - |

A `.gguf` model on a machine without an accelerator goes to mistral.rs (the native engine reads
SafeTensors only).

**Intel consequence.** A machine whose only accelerator is an Intel GPU, integrated Intel
graphics included, no longer measures on the CPU by default. `--backend cpu` (or
`default_backend = "native"` in the user configuration) chooses the CPU explicitly.

**Reports.**

- `surgeon backend detect`: `vendor` (the family), `target` (the engine the family calls for,
  null for `tpu`, `trainium`, `gaudi` and `intel`), `gpus` (the names), `recommended` and
  `reason`. When the engine is not ready, or the family has none here, `recommended.backend` is
  `auto` and `reason` is the way out. `--save` writes it, and `backend show` then describes the
  configuration as "auto: no engine ready for this accelerator (surgeon doctor)".
- `surgeon doctor`, `gpu` check: ok with "<family label>: <engine> ready" (labels: NVIDIA GPU,
  AMD GPU, Apple Silicon GPU, Intel Gaudi, Google Cloud TPU, AWS Trainium / Inferentia, Intel
  GPU); ok with "no accelerator: the native engine (CPU, Rust) runs" without one; a failure with
  the way out otherwise. Its JSON `gpu` object has `vendor`, `engine` (null when `auto` fails)
  and `rust_ready`.
- MCP: `surgeon_bench` (`eval`, `refusal`) and `surgeon_eval` with backend `auto` fail the call
  with the same text (kind `invalid_input`); `surgeon_backends` returns the detect report.
- Pipelines: `pipeline plan` and `pipeline run` stop before any work with that text.

## 5. Removed: llama.cpp

`llama-server`, `llama` and `llama-completion` were removed with the temporary GGUF conversion
they needed, `surgeon backend install` and the Vulkan build it downloaded. `surgeon backend` has
only `detect` and `show`. The pure Rust SafeTensors to GGUF writer stays for the desktop app's
Export to Ollama, and `apply --gguf` still patches GGUF files in place. A `.gguf` model can be
run by mistral.rs.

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
  passed as is: no temporary GGUF.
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
  (`examples/fake_server.rs`), not against mistral.rs itself: validate on the target machine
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
   Neither: an error that names these settings and `--backend mistralrs or native`.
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
`.hipfire-alias.json` file is written only in working copies, never in the original's folder; the
alias of an original is kept in the user cache instead (see below).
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

For an original model folder, the alias record is not recomputed at each measurement. It is kept
in the user cache, `%LOCALAPPDATA%\weight-surgeon\cache\hipfire_aliases\` on Windows and
`$XDG_CACHE_HOME/weight-surgeon/hipfire_aliases` elsewhere (no cache under
`WEIGHT_SURGEON_NO_USER_CONFIG=1`). The key is the absolute path of the folder, the quantization
format (`q8f16`), the surgeon version, and the name, size and modification time of each
`*.safetensors`. A hit skips the hashing and the daemon probe; the catalog check (`models.toml`)
still runs. Known limit: a shard rewritten in place with the same size and modification time keeps
its old alias. stderr says which case happened: `alias <a> from the cache in N ms, weights not
hashed`, or `alias <a> cached after N ms of hashing and registration`.

For a working copy nothing changes: `.hipfire-alias.json` stays in the copy and, at each
measurement, the hash is recomputed: if equal to `weights_sha256`, the requests carry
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
VirtualMachinePlatform; measuring through `--backend openai` (vLLM ROCm, SGLang ROCm or
Lemonade Server) in the meantime). The "Start hipfire"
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

hipfire under WSL2 on an RX 7600 XT, and the (historical) comparison with the removed Vulkan route:
[GPU_AMD_WINDOWS_EVAL.md](GPU_AMD_WINDOWS_EVAL.md).

## 8. Pipeline

`pipeline.json` accepts a `backend` block (same fields as `config.toml`); the options of
`pipeline plan` and `pipeline run` come first, then the user file. The result is written to
`job.json`: **a job is tied to its backend**. Rerunning `--config` with another backend is refused
like any other differing configuration; a resume without `--config` refuses backend options. A
`native` job carries no `backend` block (jobs from before stay tied to the same configuration).

Only the binary pillars (`safety`, `unblocking`, `gsm8k`) generate; `kl` and `logits` always read
native logits. `plan` calibrates each engine on its own work: the native engine for the `kl` and
`logits` pillars (`calibration`), the job's backend for the binary pillars
(`backend_calibration`, whose load time counts the server start, paid at
every measurement). `estimated_secs` adds the two, each at its own throughput. An engine with no
work is not started; `--no-calibration` starts nothing. The report gives the actual engine:
`results.backend`, `manifest.backend` and `plan.backend`, for example
`mistralrs (batch=1)`, `native-cpu`. The llama backends are refused in a pipeline. Before any
computation, `pipeline run` refuses a backend that cannot be found (mistral.rs missing, hipfire
with no binary or URL). The reports of `bench eval` and `bench refusal` add
`generation.backend_detail` when they carry a `generation` block.

**MCP.** The `surgeon_bench` and `surgeon_pipeline` tools apply the operator's user file, never a
binary path given by the agent: `mistralrs_dir`, `mistralrs_bin`, `hipfire_bin`, `hipfire_url`,
`openai_url`, `openai_api_key_env`, `openai_reload_hook` and `openai_ca_cert` are not MCP
arguments. The agent leaves `backend` empty (`auto`) and never passes `native` on a machine
with a GPU; it may choose `backend: "mistralrs"`, or `backend: "openai"`, which then uses the
operator's server, key, hook and CA from the user file.

## 9. `openai`: a remote OpenAI-compatible server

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

