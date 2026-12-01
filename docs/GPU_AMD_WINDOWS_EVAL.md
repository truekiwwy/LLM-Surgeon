# AMD GPU on Windows: hipfire (WSL2) or llama-server Vulkan

> Note of 2026-12-01: llama.cpp support was removed. The llama.cpp commands quoted here no longer exist.


Evaluation of 2026-11-20, branch `feat/amd-rx7600xt-pipeline`. Goal: measure a patched working
copy on the GPU of a Windows machine. Reference machine: Intel Core i5-12400F, AMD Radeon
RX 7600 XT (16 GB, RDNA 3, gfx1102), Windows 11, Adrenalin driver. This document compares two
routes and makes a recommendation; route B is not implemented here.

## The two routes

**Route A: hipfire under WSL2, requantized copy.** Ubuntu 24.04 in WSL2, ROCm 7.2.1,
librocdxg 1.2.2, hipfire 0.4.6 as a daemon. The daemon never reads the SafeTensors folder: it
serves the quantized file registered under a name. This branch adds requantization
(`hipfire_requantize = "auto"`, the default, or `--hipfire-requantize`): SHA-256 of the
`*.safetensors`, `hipfire quantize --format q8f16 --register ws-<copy>-<sha8>`,
`.hipfire-alias.json` in the copy, then measurement under that alias as long as the hash does not
change ([BACKENDS.md](BACKENDS.md), section 7).

**Route B: native llama-server Vulkan, GGUF converted in Rust.** `--backend llama-server` already
exists: `surgeon` converts the SafeTensors folder to a temporary f16 (or f32) GGUF with its own
converter (`src/eval/safetensors_gguf.rs`, no Python), starts `llama-server -ngl 99` (the
`win-vulkan-x64` build of llama.cpp) for the duration of the bench, then stops it and deletes the
GGUF.

## Why `detect.rs` recommends only one

`recommend()` (`src/backend/detect.rs:193`) has only three outcomes: `hipfire` (AMD GPU whose
daemon answers), `mistralrs` (installed), `native`. llama.cpp is neither searched for nor
recommended; `--backend llama-server` stays usable by hand ([BACKENDS.md](BACKENDS.md),
section 4). This is a product rule set by commit `9c463e5` ("Rust engines only", at the top of
the module), not a defect found in the Vulkan route: section 11 of the validation measures it
26 times faster than the CPU, with the same accuracy. What keeps it aside in practice:

- `llama-server` is an external C++ binary that the probe does not search for and that
  `surgeon-gui` does not install (the folder must be given by `LLAMA_CPP_DIR` or `llama_cpp_dir`);
- the Rust converter covers Qwen2, Llama 2 and 3, Mistral, Gemma, Gemma 2 and Phi-3, not Qwen3
  (which the native engine reads);
- it writes only f16 or f32: there is no quantization in pure Rust.

## Comparison

| Criterion | Route A: hipfire (WSL2) | Route B: llama-server Vulkan |
| --- | --- | --- |
| Preparing a patched copy | SHA-256 (about 1 to 2 s per GB here) then `hipfire quantize` q8f16. For Qwen2.5-0.5B (630 M parameters, 1.26 GB read from `/mnt/c`, 678 MB written), the whole command (two hashes, quantization, first request) took 29 s. Once per state of the weights: the alias is reused as long as the hash does not change. | f16 conversion in Rust: about 1 s for Qwen2.5-0.5B (section 11). Redone at every bench and at every measurement of a pipeline (temporary file), plus the server start. |
| Between the patch and the measurement | 8-bit weights (q8f16). MQ4 already changed some answers (17 + 25 gave 32): a quantization step separates what is measured from what was patched. | f16 from bf16: 29 extracts out of 30 identical to the CPU, the remaining item reaches the same answer (section 11). |
| Measured throughput | 110 to 200 tok/s decoding in the daemon log (requests of 2 to 119 tokens, `--spec ngram`, original model). No complete bench of 30 questions: the daemon had lost the GPU (next row). | 30 GSM8K questions, 256 tokens: 38.9 s with `--batch-size 1`, 16.9 s with `--batch-size 6` (section 11); pipeline job of 2 candidates in 316 s (section 12). |
| Driver stability | gfx1102 is outside the librocdxg 1.2 matrix: line `0x7480,11,0,2` in `dids.conf`, `LD_PRELOAD` against a SIGSEGV at exit, `--spec ngram` against a Qwen2 route that answers 500. hipfire describes itself as "untested on GPU" under Windows and WSL2. Observed on 2026-11-20: after 1 d 16 h of uptime, the daemon sees `0 MB free / 0 MB total`, and every load fails (`hipMalloc: out of memory`, `[CpuWait] fail 1`) until it is restarted. | Adrenalin's Vulkan, no workaround: 4 identical runs, 80 to 88% GPU compute, never a CPU fallback (section 11). One server per bench, stopped at the end: nothing lives long enough to degrade. |
| VRAM (16 GB) | q8f16: about 1.07 bytes per parameter, so models up to about 12 or 13 billion parameters with context (estimate, not measured). One model loaded at a time (the previous one is unloaded first). Under WSL, KV in `legacy` mode (VMM is not certified by hipfire under ROCDXG). | f16: 2 bytes per parameter, so about 6 billion at most with context: Qwen2.5-7B (15.2 GB in f16) does not fit. f32 halves that again. VRAM is returned when the server stops. |
| Disk | Each alias is a complete q8f16 file in the WSL virtual disk, which does not shrink by itself; nothing is deleted automatically (`hipfire rm`). | Temporary GGUF deleted at the end (0 left after a pipeline, section 12). |
| Installation | WSL2, Ubuntu, ROCm (several GB), librocdxg, Rust, building hipfire; the alias catalog must be the one of the user who runs the daemon. | An unpacked `win-vulkan-x64` llama.cpp archive, `LLAMA_CPP_DIR`. |
| Request | `/v1/chat/completions` only: the turns of the template are sent back as messages, hipfire's template, greedy forced, no documented seed. | `/completion` with the bench's raw prompt, its seed and its sampling settings. |

## Recommendation

**Route B by default to measure working copies on this machine, route A as a complement.**

1. **Compare a copy with its original: llama-server Vulkan.** Nothing sits between the patch and
   the measurement: f16, no 8-bit quantization. Preparation costs about one second per
   measurement, against one requantization per state of the weights. The driver stack is the one
   Windows supports. The reference measurements (sections 11 and 12) were made with it. The
   hipfire daemon, on the other hand, degraded during the session, which one server per bench
   avoids.
2. **Lift the "Rust engines only" rule for one specific case** of `recommend()`: AMD machine
   under Windows, hipfire daemon unreachable, `llama-server --list-devices` reporting a `Vulkan`
   device. Then recommend `llama-server` rather than `native`. `list_devices` and `parse_devices`
   already exist in `detect.rs`. To be done in a dedicated branch.
3. **Keep hipfire for what Vulkan f16 cannot do**: a model of more than about 6 billion
   parameters, which fits in VRAM only when quantized. The alias requantization of this branch
   is its prerequisite. Before a long bench, restart the daemon (`start-hipfire.ps1`) and check
   `/health`, then compare its throughput with Vulkan's on the same 30 questions, a measurement
   this evaluation could not make.

Review if: gfx1102 enters the librocdxg matrix, ROCm 7.13 or newer replaces the DXG settings,
hipfire fixes its Qwen2 route over HTTP, or a Q8_0 quantization lands in the Rust converter
(route B would then open the 7 to 13 billion models).
