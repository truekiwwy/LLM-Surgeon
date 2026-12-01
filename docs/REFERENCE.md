<a id="top"></a>
# Reference: patches, formats, theory, performance

<a id="patch-format"></a>
## 3.3 `patch.json` and the `rows` / `cols` axes

`surgeon schema` prints the full JSON Schema (draft-07) of `patch.json`, and that schema is the reference. In short: a patch has `schema_version` (1), an optional `description`, `backup` (default `true`) and a non-empty `operations` array applied in order; any error cancels the whole patch. An operation has:

| Field | Role |
| --- | --- |
| `id` | Unique identifier, repeated in the report. |
| `layers` | `"all"`, `"10-20"`, `"3,5,7"`, an array `[10, 11]`, or `{"start": 10, "end": 20}` (inclusive). |
| `projections` | Non-empty, no duplicates: `gate_proj`, `up_proj`, `down_proj`, and for a SafeTensors model `o_proj` (attention output of each layer) and `embed_tokens` (input embeddings; they belong to no layer, so `layers` does not filter them). |
| `operation` | `subtract`, `add`, `project_out` or `add_direction`. |
| `vector_file` | `.safetensors` or `.json` vector; relative to the folder of the patch. |
| `vector_tensor` | Tensor name when the SafeTensors file holds several; forbidden with `.json`. |
| `vector_tensor_b` | `project_out` only (refused for `add_direction`): the read direction `b` (`vector_tensor` is then `a`). |
| `alpha` | Strength in [-100, 100]; `|alpha| > 5` raises a warning. For `project_out`, in [0, 1]. For `add_direction`, an amplification in [0, 100] (negative refused: use `project_out` to remove). |
| `axis` | `rows` or `cols` (default `cols`). |
| `rank` | `project_out` only (refused for `add_direction`): the expected rank, i.e. the rows of `a` and `b` (`[rank, hidden]`, 1 for the 1D form). Tensors of another rank are refused. Absent: the rank of the tensors. |
| `allow_non_projector` | `project_out` only (refused for `add_direction`): accept `alpha = 1` when `‖B^T A - I‖ > 1e-3` (not a projector), with a warning. Default `false`: refused. |

The formula for `subtract` and `add`, on a row-major `[rows, cols]` tensor: `W[r][c] <- round(W[r][c] ∓ alpha * v[i])`. The product `alpha * v[i]` is computed once per vector element in f32, then each weight takes one f32 addition and is rounded to nearest even into the stored dtype (bf16, f16 or f32). `alpha = 0` is a strict no-op. Weights are `[out, in]` (Llama and Qwen layout):

```text
gate_proj / up_proj : [intermediate, hidden]      down_proj : [hidden, intermediate]

axis "rows"  (len(v) = cols)                      axis "cols"  (len(v) = rows)
W[r][c] -= alpha * v[c]                           W[r][c] -= alpha * v[r]

   c0  c1  c2  c3                                    c0   c1   c2   c3
r0 -v0 -v1 -v2 -v3                                r0 -v0  -v0  -v0  -v0
r1 -v0 -v1 -v2 -v3                                r1 -v1  -v1  -v1  -v1
r2 -v0 -v1 -v2 -v3                                r2 -v2  -v2  -v2  -v2
```

With `rows`, every row receives the same vector (one value per column); with `cols`, every row gets a single value `v[r]` repeated along the row. A steering vector lives in the residual stream, whose size is `hidden`. For `gate_proj` and `up_proj` that size is the number of columns, so use `rows`; for `down_proj` it is the number of rows, so use `cols`. `o_proj` (`[hidden, hidden]`) writes like `down_proj`: `cols`. `embed_tokens` (`[vocab, hidden]`) holds one residual vector per row: `rows`. A wrong choice fails validation with a length mismatch before any byte is written.

> **For experts**
> `project_out` removes what `b` reads from the matrices that write into the residual stream: `W' = W - alpha * a (b^T W)` for `down_proj` and `o_proj`, `W' = W - alpha * (W b) a^T` for `embed_tokens` (its rows are the residual vectors). With `a` and `b` from a `.leace.safetensors` it is the LEACE eraser; with `a = b = v`, a unit direction (`"vector_tensor": "direction", "vector_tensor_b": "direction"`), it is a directional ablation. One operation with `"layers": "all"` and `"projections": ["down_proj", "o_proj", "embed_tokens"]` covers every writer; `gate_proj` and `up_proj` read from the stream and are refused. In bf16 a small delta can round away: measure the result.
>
> `a` and `b` can also be `[k, hidden]` tensors, one direction per row (`<out>.subspace.safetensors` of `svd --rank`, or the `.leace.safetensors` of `leace --labels-file`): `W' = W - alpha * A (B^T W)` then removes the `k` directions in one pass over the weights, so each weight is rounded once whatever `k`, while `k` successive rank-1 operations would round `k` times in an order that changes the result. The 1D form gives the same bytes as before. Before any write, `apply` checks that `a` and `b` have the same rank, that it matches `rank` when the operation sets it and does not exceed `--max-rank` (64; the MCP server keeps this default), and that `‖B^T A - I‖_F <= 1e-3` when `alpha = 1`: otherwise `alpha = 1` removes something else than the subspace read by `b`, and a `[k, hidden]` patch is refused unless `allow_non_projector` is `true` (the 1D form stays accepted, with a warning). These checks read the tensors, so a refusal is exit code 3 with the model intact, not an invalid patch. A quantized GGUF takes the same recipe, with a measured residual: see [GGUF residual writers](#gguf-writers).
>
> `add_direction` is the additive dual of `project_out`: `W' = W + alpha * u (u^T W)` for `down_proj` and `o_proj`, `W' = W + alpha * (W u) u^T` for `embed_tokens`, with `u = v / ‖v‖` normalized in f64. It reads one vector (`vector_file`, optional `vector_tensor`) and leaves `axis` absent, since the orientation follows the matrix. Only the residual writers `down_proj`, `o_proj` and `embed_tokens` are accepted; `gate_proj` and `up_proj` are refused, as are `vector_tensor_b`, `rank` and `allow_non_projector`. A zero or non-finite `v` is refused before any write; when `‖v‖` differs from 1, `data.warnings` carries "add_direction renormalise v". It runs through the same f64 kernel as `project_out`, so `u^T W` is accumulated in f64 and each weight is rounded once; a GGUF is requantized the same way (`residual_fraction` is then about 1 + alpha).
>
> When `embed_tokens` is a target and the model ties it to the output projection (no `lm_head.weight`, as Qwen2.5-0.5B), `apply` first detaches the head so the logits are not deformed: it rewrites the shard with `lm_head.weight`, a byte copy of the unpatched embeddings, and sets `"tie_word_embeddings": false` in `config.json` (and completes `model.safetensors.index.json` for a sharded model). The shard grows by the size of the embeddings. `--dry-run` announces it in `data.untie_lm_head` and writes nothing; the shard and `config.json` are both backed up and restored on failure. Without `config.json` next to the model the patch is refused.

<a id="formats"></a>
## 3.4 Formats

| Format | Where it is used |
| --- | --- |
| SafeTensors (file, shards, index) | Read and patched in place by `inspect`, `apply`, `diff`, `lora`, `eval`; memory-mapped. Dtypes of the shift kernels: bf16, f16, f32. |
| GGUF v3, single file, little endian | `inspect`, `apply --gguf`; target types F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K. Written by `eval --export-gguf` through llama.cpp. |
| `.surgery` | Low-rank patch written by `diff`, applied by `apply`; magic `SURG`, specified in [SPECIFICATION.md](SPECIFICATION.md); header schema: `surgeon schema --kind surgery`. |
| PEFT LoRA adapter | `adapter_model.safetensors` (keys `base_model.model.<path>.lora_A.weight` and `lora_B.weight`) plus `adapter_config.json`; read by `lora merge`, written by `lora extract`. |
| Logits dumps | `.safetensors` written by `bench dump`; `bench logits` also reads `.npy` and `.pt`. |

For a GGUF file, `gate_proj`, `up_proj` and `down_proj` of layer `i` are `blk.{i}.ffn_{gate,up,down}.weight`, `o_proj` is `blk.{i}.attn_output.weight` and `embed_tokens` is `token_embd.weight`; `ne[0]` is the column dimension, so `rows` and `cols` keep their SafeTensors meaning. A "Q4_K_M" file mixes types per tensor (`ffn_down` is often Q6_K, and a hidden size that is not a multiple of 256, such as 896, makes llama.cpp fall back to 32-element types like Q5_0 or Q4_1); every target of the patch is typed before the first write, and a target of another type (IQ*, Q2_K, Q3_K, MXFP4...) is refused with `unsupported_quant_type`, naming the tensor and its type. A tiny GGUF to try this is generated by `examples/make_fake_gguf.rs` (two layers, hidden size 32, Q8_0). Save a vector of 32 ones as `v32.json`, then the patch below as `gguf-patch.json`:

```json
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

```json
{
  "schema_version": 1,
  "operations": [
    { "id": "g-down", "layers": "0-1", "projections": ["down_proj"],
      "operation": "subtract", "vector_file": "v32.json", "alpha": 0.05, "axis": "cols" }
  ]
}
```

```bash
# fake GGUF, an untouched copy, then inspect, dry run and real run
cargo run --release --manifest-path ../Cargo.toml --example make_fake_gguf -- tiny-q8.gguf
cp tiny-q8.gguf tiny-q8.orig.gguf
surgeon inspect --model tiny-q8.gguf
surgeon apply --gguf --model tiny-q8.gguf --patch gguf-patch.json --dry-run
surgeon apply --gguf --model tiny-q8.gguf --patch gguf-patch.json --backup-dir backups
```

```text
tiny-q8.gguf
█▀█ █ █ ▀█▀  W E I G H T
█ █ ▀▄▀  █   S U R G E O N
[INSPECT]  6 tenseurs sélectionnés · GGUF v3 · qwen2
[ARCH]     qwen2 (general.architecture) · project_out exact · mlp_gate 2, mlp_up 2, mlp_out 2
couche   proj   type   orientation   shape      taille    patchable
0        gate   Q8_0   reader        [64, 32]   2.1 KiB   oui
0        up     Q8_0   reader        [64, 32]   2.1 KiB   oui
0        down   Q8_0   writer        [32, 64]   2.1 KiB   oui
1        gate   Q8_0   reader        [64, 32]   2.1 KiB   oui
1        up     Q8_0   reader        [64, 32]   2.1 KiB   oui
1        down   Q8_0   writer        [32, 64]   2.1 KiB   oui      
```

```text
[APPLY]    gguf-patch.json · 1 opérations
  ! blk.0.ffn_down.weight : 1195 valeurs écrêtées aux bornes de la grille d'origine (keep-scales ne change aucune échelle) : --requant recompute recalcule les échelles des blocs touchés
  ! blk.1.ffn_down.weight : 1152 valeurs écrêtées aux bornes de la grille d'origine (keep-scales ne change aucune échelle) : --requant recompute recalcule les échelles des blocs touchés
[DRY-RUN]  g-down · 2 tenseurs · vecteur de 32
           blk.0.ffn_down.weight
           blk.1.ffn_down.weight
[GGUF]     <WORKDIR>\tiny-q8.gguf · GGUF v3 · qwen2 · requant keep-scales · 2 tenseurs
tenseur                 type   réalisé/voulu   corr    inchangés   saturés   nmse      résiduel   passes
blk.0.ffn_down.weight   Q8_0   0.833           0.949   1.4%        1195      9.98e-2   —          —
blk.1.ffn_down.weight   Q8_0   0.840           0.948   1.5%        1152      9.64e-2   —          —
[PRÉ-VOL]  2 tenseurs, 4.2 KiB ciblés, 4.2 KiB à traiter, ~0.0 s estimées, backup 13.2 KiB
[VERIFY]   dry-run : rien n'a été écrit
```

(`<WORKDIR>` replaces the absolute path that the tool prints on this line.) A `0.05` shift is large for Q8_0, hence the clipping warning. The same patch with `--requant recompute` on a fresh copy:

```bash
# same patch with recomputed block scales (run on a fresh copy)
cp tiny-q8.orig.gguf tiny-q8.gguf
surgeon apply --gguf --requant recompute --model tiny-q8.gguf --patch gguf-patch.json --backup-dir backups
```

```text
[APPLY]    gguf-patch.json · 1 opérations
[BACKUP]   backups\tiny-q8.gguf.bak-1794263434  ✓ sha256 vérifié
[SHIFT]    g-down terminée · Δmax 0.0505 · 2 tenseurs
[COMMIT]   modèle patché · 0.0 s
[GGUF]     <WORKDIR>\tiny-q8.gguf · GGUF v3 · qwen2 · requant recompute · 2 tenseurs
tenseur                 type   réalisé/voulu   corr    inchangés   saturés   nmse      résiduel   passes
blk.0.ffn_down.weight   Q8_0   1.000           1.000   0.0%        0         1.47e-5   —          —
blk.1.ffn_down.weight   Q8_0   1.000           1.000   0.0%        0         1.48e-5   —          —
[PRÉ-VOL]  2 tenseurs, 4.2 KiB ciblés, 4.2 KiB à traiter, ~0.0 s estimées, backup 13.2 KiB
[VERIFY]   relecture OK : octets, échelles et valeurs finies ; en-tête inchangé (sha256 a08facefb718…)
```

| `--requant` | What changes in a block | Use it when |
| --- | --- | --- |
| `keep-scales` (default) | Only the integers of the elements whose patched value differs; the scales are kept byte for byte; values past the grid are clipped and counted | small shifts, about one quantization step |
| `recompute` | New scales for every touched block (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1: their `quantize_row_*_ref`; Q4_K, Q5_K and Q6_K: min/max with scales rounded up, no clipping) | strong shifts; it is not the iterative `llama-quantize`, and there is no importance matrix |

Each patched tensor gets a fidelity report: `intended_shift_norm`, `realized_shift_norm`, `realized_over_intended`, `correlation_intended_realized`, `unchanged_fraction`, `saturated_elements`, `nmse_vs_exact`. A ratio under 0.5 or a correlation under 0.8 means the shift is smaller than half a quantization step and was lost or turned into noise.

> **For experts**
> An in-place write on a file of tens of GB is guarded in six steps: everything is checked before writing (targets, types, whole blocks, vector lengths, free disk space for the copy); a full backup is made and its SHA-256 verified; a crash marker `<model>.surgeon-inprogress` (backup path, original SHA-256, time) is written before the first byte; tensors are written chunk by chunk, each chunk computed and checked (finite scales and values) in a copy first, and the header, metadata and tensor table are never rewritten (their SHA-256 is compared before and after); after the flush a second mapping re-reads every patched tensor and compares it to the SHA-256 computed while writing (`--no-verify` skips this); any error restores the backup, and the marker is removed after the commit or the rollback. The test suite cannot validate a patched file against a real llama.cpp: check that it loads and run `surgeon bench ppl` before use.

<a id="gguf-writers"></a>
### GGUF residual writers: `project_out` on a quantized file

The full ablation recipe of the SafeTensors path works on a GGUF as is: one `project_out` on `embed_tokens`, `o_proj` and `down_proj`, every layer. Each tensor is dequantized, projected exactly as the SafeTensors engine does (`W' = W - alpha A (B^T W)` on `ffn_down` and `attn_output`, whose rows are the residual stream, in two passes; each row of `token_embd` on its own), then requantized with `--requant`. With `keep-scales` the written bytes are those of `requant(project(dequant(W)))`, byte for byte (the tests check it against an independent decoder, for every patchable type).

Requantization adds noise, and the part of that noise read by `B` brings back some of the erased direction. So a GGUF ablation is never complete; it is measured, per tensor, in `data.gguf.tensors[]`:

| Field | Meaning |
| --- | --- |
| `residual_fraction` | `‖B^T deq(W')‖ / ‖B^T W‖` (`‖deq(W') B‖ / ‖W B‖` for the embeddings): the share of the read component still there, `1 - alpha` at best for a projector. |
| `requant_residual_fraction` | `‖B^T (deq(W') - W_exact)‖ / ‖B^T W‖`: the part brought back by the requantization, what `--residual-target` bounds. |
| `refine_passes` | Quantization passes measured. |

`--refine-passes N` (1 to 5) measures up to `N` quantizations of each tensor: pass `n + 1` requantizes `W_exact - A C` with `C` the sum of the residuals read so far, starting again from the original bytes; it stops once `requant_residual_fraction <= --residual-target` (default 0.05) and writes the pass with the smallest residual. The correction is far below a quantization step, so it lowers the residual statistically, never to zero; a target not reached, or a pass that did not lower the residual, is a warning. Nothing is written while measuring: every pass is a read-only sweep, then one write pass replays the chosen bytes, under the same guards (pre-flight, backup, crash marker, read-back, rollback). The pre-flight types every target before the first write and reports the work, an order of magnitude of the time and the backup size in `data.gguf.preflight`.

When the file has no `output.weight` (tied embeddings, as Qwen2.5-0.5B), llama.cpp reads `token_embd` as the output head too: editing it changes the logits as well, so `apply` refuses it unless `--allow-tied-embedding`, and then says so in the report. With an `output.weight`, only `token_embd` (the writer) is changed, never the head (a reader).

The runs below use two fake files written by an ignored test of the suite: `writers.gguf` (hidden size 256, Q5_K embeddings, Q4_K `attn_output`, Q6_K `ffn_down`, its own head) and `tied.gguf` (hidden size 96, Q8_0 / Q4_1 / Q5_0, no `output.weight`), one unit direction each (`a = b`, `dirs.safetensors`, `dirs96.safetensors`) and the full recipe (`ablate.json`, `ablate96.json`: one `project_out` on `embed_tokens`, `o_proj` and `down_proj`, `"layers": "all"`, `alpha` 1).

```bash
# fake writers GGUF, then inspect, a refused tied file and a real run with refinement
SURGEON_FAKE_GGUF_DIR=$PWD cargo test --manifest-path ../Cargo.toml --test p15_gguf_writers -- --ignored make_writers_gguf_on_disk
surgeon inspect --model writers.gguf --proj o_proj --proj embed_tokens
surgeon apply --gguf --model tied.gguf --patch ablate96.json
surgeon apply --gguf --model writers.gguf --patch ablate.json --refine-passes 3 --backup-dir backups
```

```text
[INSPECT]  3 tenseurs sélectionnés · GGUF v3 · qwen2
[ARCH]     qwen2 (general.architecture) · project_out exact · embed 1, attn_out 2, mlp_gate 2, mlp_out 2
couche   proj           type   orientation    shape        taille     patchable
—        embed_tokens   Q5_K   writer_local   [48, 256]    8.2 KiB    oui
0        o_proj         Q4_K   writer         [256, 256]   36.0 KiB   oui
1        o_proj         Q4_K   writer         [256, 256]   36.0 KiB   oui
```

```text
[APPLY]    ablate96.json · 1 opérations
erreur : opération ablate : token_embd.weight est aussi la tête de sortie de ce GGUF (output.weight absent, embeddings liés comme dans Qwen2.5-0.5B) : le modifier change aussi les logits de sortie. Refusé par défaut ; --allow-tied-embedding pour l'accepter (avertissement dans le rapport), ou patchez le SafeTensors, où surgeon détache d'abord lm_head
```

```text
[GGUF]     <WORKDIR>\writers.gguf · GGUF v3 · qwen2 · requant keep-scales · 5 tenseurs
tenseur                    type   réalisé/voulu   corr    inchangés   saturés   nmse      résiduel   passes
token_embd.weight          Q5_K   1.111           0.883   78.7%       60        1.09e-3   0.107      3
blk.0.ffn_down.weight      Q6_K   1.056           0.951   58.1%       991       3.96e-4   0.047      2
blk.0.attn_output.weight   Q4_K   1.233           0.667   91.8%       158       3.29e-3   0.310      3
blk.1.ffn_down.weight      Q6_K   1.059           0.950   57.9%       965       3.98e-4   0.043      2
blk.1.attn_output.weight   Q4_K   1.231           0.707   91.1%       190       3.23e-3   0.243      3
[PRÉ-VOL]  5 tenseurs, 290.2 KiB ciblés, 1.4 MiB à traiter, ~0.0 s estimées, backup 576.5 KiB
[VERIFY]   relecture OK : octets, échelles et valeurs finies ; en-tête inchangé (sha256 5417e7ed81c2…)
```

The Q6_K `ffn_down` reach the 5 % target in two passes; the Q4_K `attn_output` keep a quarter to a third of the erased component after three (one pass left about half), and the warnings say so. **Recommended recipe when exactness matters: unquantized SafeTensors -> patch -> conversion -> quantization.** Patching the GGUF is the shortcut when only the quantized file exists.

> **For experts**
> What the tests cannot check, and how to check it by hand with a real llama.cpp: apply the same recipe to the SafeTensors model, convert it (`convert_hf_to_gguf.py`) and quantize it (`llama-quantize`) to the type of the original GGUF; apply the recipe to the original GGUF with `apply --gguf`; then compare both files with `surgeon bench ppl --model <file> --text <text> --baseline-model <original.gguf> --llama-cpp-dir <llama.cpp>` and, for the logits, with the KL-divergence mode of llama.cpp's own `llama-perplexity` against the converted model. `surgeon bench logits` compares the SafeTensors patched model with its original (`bench dump` reads SafeTensors only). The codecs follow `ggml-quants.c` as read through candle's Rust port; they were not run against llama.cpp itself, and `q * d + m` (Q4_1, Q5_1) is two roundings here where a C build that contracts it into an FMA rounds once.

<a id="architectures"></a>
### Architectures and the exactness of an ablation

`surgeon` describes each architecture as data (`src/arch`, `surgeon schema --kind arch`): the name patterns of each role, for SafeTensors and for GGUF, and the facts of its topology. The roles are `embed` (one residual vector per row, `[vocab, hidden]`), `attn_out` and `mlp_out` (the writers of the residual stream, `[hidden, *]`: dense, per expert, fused experts `[E, hidden, inter]`, shared experts), `mlp_gate` and `mlp_up` (readers, for `add` / `subtract`) and `router` (listed, never modified). A pattern matches the end of a name, any prefix allowed (`model.`, `model.language_model.`...), `{layer}` and `{expert}` standing for numbers: `layers.{layer}.mlp.experts.{expert}.down_proj.weight`. The patch projections map onto the roles: `embed_tokens`, `o_proj`, `down_proj` (every MLP writer), `gate_proj`, `up_proj`. The architecture comes from `config.json` (`model_type`, then `architectures`), from `general.architecture` in a GGUF, or from `--arch-spec`; when nothing is recognized, the historical Llama/Qwen naming applies, exactly as before.

| id | `model_type` | GGUF | `project_out` | Native forward | Checked on |
| --- | --- | --- | --- | --- | --- |
| `llama` | `llama`, `mistral` | `llama` | exact | yes | forward |
| `qwen2` | `qwen2` | `qwen2` | exact | yes | forward |
| `qwen3` | `qwen3` | `qwen3` | exact | yes | forward |
| `qwen2_moe` | `qwen2_moe` | `qwen2moe` | exact | no | topology |
| `qwen3_moe` | `qwen3_moe` | `qwen3moe` | exact | yes | forward |
| `deepseek` | `deepseek_v2`, `deepseek_v3` | `deepseek2` | exact | no | topology |
| `gemma2` | `gemma2` | `gemma2` | approximate | yes | forward |
| `gemma3` | `gemma3`, `gemma3_text` | `gemma3` | approximate | yes | forward |
| `mistral3` | `mistral3`, `ministral3` | none | exact | yes | forward |
| `gpt_oss` | `gpt_oss` | `gpt-oss` | unsupported | yes | forward |
| `phi3` | `phi3` | `phi3` | exact | no | topology |
| `falcon` | `falcon` | `falcon` | exact | no | topology |
| `command-r` | `cohere` | `command-r` | exact | no | topology |

An ablation by weights (`project_out` on every writer) is **exact** when the residual stream is the sum of the embeddings and of every sublayer output and each norm only feeds a sublayer: pre-norm, sequential or parallel (Falcon, Command-R), RMSNorm or LayerNorm alike. It is **approximate** when a learned norm is applied to a sublayer output before the addition (Gemma 2/3: `post_attention_layernorm` and `post_feedforward_layernorm`), whose per-coordinate scale does not commute with the projection, or when the model has writer biases (`attention_bias`, `mlp_bias`, Falcon's `bias`: detected from the `.bias` tensors of the checkpoint itself), which are not projected. It is **unsupported** when a spec declares writers it cannot patch (`unprojected_writers`, learned position embeddings for instance) or has no pattern for a writer role. The test suite measures it: on the real forward of `llama`, `qwen2`, `qwen3`, `mistral3`, `qwen3_moe`, `gemma2`, `gemma3` and `gpt_oss` the direction erased from every writer leaves less than 1e-5 of the residual stream after every layer when the classification is exact (about 0.1 before) and more than 1e-3 when it is approximate (Gemma's sandwich norms) or unsupported (gpt-oss keeps its unpatchable experts); for the others, a residual stack with each built-in's topology (norm kind, post-sublayer norm, parallel block) leaves under 1e-12 when exact and over 1e-3 when approximate. "topology" means just that: their real forward was not run.

MoE: every expert's `down_proj` is a writer; a fused `[E, hidden, inter]` tensor (transformers v5) or `ffn_down_exps` (GGUF, `ne = [inter, hidden, E]`) is erased expert by expert, shared experts like any writer, the router never. `add` / `subtract` have no axis on a fused 3D tensor and are refused there. Qwen3-MoE and gpt-oss have a native forward; Qwen2-MoE and DeepSeek have none, so the direction comes from a dense model with the same hidden size, which is a limit (the MoE residual stream may not hold the concept on the same direction).

`apply` decides before reading anything for writing: an `exact` ablation runs, an `approximate` one is refused (`error.kind = "approximate_ablation"`, exit code 2) unless `--accept-approximate`, then warned and reported in `data.arch.accepted_approximate`; an `unsupported` one is refused (`unsupported_architecture`). `add` / `subtract` (steering) and `add_direction` are not ablations and are never gated. Real run on a copy of the fake model declared as Gemma 2 (same tensor names), with `ablate-all.json` the recipe of [the expert note](#patch-format) on `erase.safetensors.leace.safetensors`:

```json
{"schema_version": 1, "backup": false, "operations": [{"id": "erase-all", "layers": "all", "projections": ["embed_tokens", "o_proj", "down_proj"], "operation": "project_out", "vector_file": "erase.safetensors.leace.safetensors", "vector_tensor": "a", "vector_tensor_b": "b", "alpha": 1.0}]}
```

```bash
# the fake Qwen2 declared as Gemma 2: an ablation there is only approximate
cp -r qwen2-mini gemma-mini
sed -i 's/"qwen2"/"gemma2"/' gemma-mini/config.json
surgeon arch detect --model gemma-mini
surgeon apply --model gemma-mini --patch ablate-all.json --dry-run
surgeon apply --model gemma-mini --patch ablate-all.json --dry-run --accept-approximate
```

```text
[ARCH]     gemma2 (config.json model_type) · project_out approximate · embed 1, attn_out 4, mlp_gate 4, mlp_up 4, mlp_out 4 · une norme apprise est appliquée à la sortie de chaque sous-couche avant l'ajout au flux : son échelle élément par élément ne commute pas avec la projection et réintroduit une partie de la direction
```

```text
[APPLY]    ablate-all.json · 1 opérations
erreur : project_out sur l'architecture gemma2 n'est qu'approximatif : une norme apprise est appliquée à la sortie de chaque sous-couche avant l'ajout au flux : son échelle élément par élément ne commute pas avec la projection et réintroduit une partie de la direction. Relancez avec --accept-approximate (accept_approximate en MCP) pour l'accepter, puis mesurez le résultat
```

```text
[APPLY]    ablate-all.json · 1 opérations
  ! ablation approximative acceptée (--accept-approximate) sur gemma2 : une norme apprise est appliquée à la sortie de chaque sous-couche avant l'ajout au flux : son échelle élément par élément ne commute pas avec la projection et réintroduit une partie de la direction
[DRY-RUN]  erase-all · 9 tenseurs · vecteur de 16
```

A third-party architecture is a JSON file validated by `surgeon schema --kind arch` (unknown fields refused; placeholders and layouts checked: `invalid_arch_spec`), given to `inspect`, `apply` and `arch detect` with `--arch-spec`, to `surgeon_inspect` and `surgeon_apply` with `arch_spec` (inside the MCP sandbox):

```json
{
  "id": "toy",
  "safetensors": {
    "embed": ["tok.weight"],
    "attn_out": ["blocks.{layer}.mixer.out.weight"],
    "mlp_out": ["blocks.{layer}.ff.w2.weight", {"name": "blocks.{layer}.ff.experts.w2", "layout": "experts_out_in"}]
  },
  "norm_kind": "rms_norm",
  "post_sublayer_norm": false,
  "tied_embeddings": {"config_key": "tie_word_embeddings", "default": false}
}
```

> **For experts**
> Sources, read on 2026-11-11 (and, for the `mistral3`, `gpt_oss`, `qwen3_moe` and Gemma forward specs, the transformers 5.24 sources on 2026-12-01): the `modeling_*.py` files of transformers `main` (layer order, norms, biases, attribute names, the fused expert parameters applied by `F.linear`), `gguf-py/gguf/constants.py` of llama.cpp `master` (architecture names and the tensors each one lists), and the `model.safetensors.index.json` of `Qwen/Qwen3-30B-A3B` and `deepseek-ai/DeepSeek-V2-Lite` for the per-expert names; each spec lists its own in `sources`. Not read in a checkpoint: Falcon's tied default (`PretrainedConfig`'s). The native forward is one decoder parametrized by the model type (q/k/v and o_proj biases, `mlp_bias`, Qwen3's per-head `q_norm` / `k_norm` before RoPE, `head_dim` from the config, Llama 3's RoPE scaling) behind the `ResidualForward` trait; with Qwen2's parameters every operation is the historical one, in the same order (the extraction files of the compatibility suite are byte for byte unchanged), and the Llama (with and without Llama 3 scaling), Mistral and Qwen3 logits match candle's models within 1e-4. Since then the forward also covers Gemma 2/3 (`(1 + w)` norms in f32, embeddings scaled by sqrt(hidden), sandwich norms, `query_pre_attn_scalar`, attention and final logit soft caps for Gemma 2, alternating sliding/global layers with their own window from `layer_types` or `sliding_window_pattern`, Gemma 3's per-head q/k norms and local RoPE base `rope_local_base_freq` next to a linear-scaled global RoPE), Qwen3-MoE (softmax router, top-k, optional `norm_topk_prob`, per-expert SwiGLU, `mlp_only_layers` and `decoder_sparse_step` kept dense; the residual stream is captured after the MoE block like any layer), gpt-oss (attention sinks, alternating sliding/full attention, YaRN RoPE, biases, top-k router with softmax over the selected logits, fused experts with the clamped GLU `swiglu_limit` / `swiglu_alpha`; the MXFP4 experts of the release, `*_blocks` / `*_scales`, are dequantized to bf16 when read, as transformers does) and Mistral 3 (Mistral Small 3.1/3.2 with a `mistral` text model, Ministral 3 with a `ministral3` text model, or a standalone `ministral3`; YaRN and the Llama 4 per-position query scale). Config reading: a multimodal checkpoint (`gemma3`, `mistral3`) is read through `text_config` and its text tensors are found under `language_model.model.*`, `model.language_model.*` and `language_model.lm_head.*`; the transformers class defaults fill the keys a config omits for the new types; the transformers v5 `rope_parameters` form is read as `rope_theta` / `rope_scaling`; RoPE scaling `linear` and `yarn` are accepted next to `llama3`, others are refused. Verification: `tests/parity.rs` compares each new architecture with transformers 5.24.1 (torch 2.15.0, CPU) on tiny random checkpoints stored in `tests/fixtures/parity` (regenerated by `tests/fixtures/parity/generate.py` in a throwaway venv): logits and the residual stream after every layer, the early exit at a layer, the KV cache path and the batched decode step, max |delta| <= 1e-3 (about 1e-6 measured). Still without a native forward: Qwen2-MoE, DeepSeek, Phi-3, Falcon, Command-R and Gemma 1 (`unsupported_architecture`). `gemma2` and `gemma3` stay approximate (`--accept-approximate`), now verified on their real forward. `gpt_oss`: an ablation by weights is refused (`unsupported`, its experts writer is a fused `down_proj` `[experts, in, out]`, MXFP4 in the release, with a bias); extraction and generation work, `apply` does not.

<a id="theory"></a>
## 3.5 Theory as implemented

All linear algebra is pure Rust in f64 (`src/linalg`: cyclic Jacobi, thin SVD through the smaller Gram matrix, Cholesky) and independent of the thread count.

- **`mean_diff`** (default): `v = normalize(mu+ - mu-)` over the pooled activations.
- **`svd`** (contrastive): prompts are paired by index (otherwise exit code 2, `unpaired_prompts`); with `dX_i = x+_i - x-_i`, `v` is the first right singular vector of `dX`, i.e. the dominant eigenvector of `(1/N) dX^T dX`, oriented so that `<v, mu+ - mu-> >= 0`. `dX` is not centered by default, because centering removes the mean difference, which is the concept axis itself; `--svd-center` is for pairs in arbitrary order. Diagnostics: the first five singular values, `sigma1^2 / sum(sigma^2)`, the cosine with `mu+ - mu-`, and a split-half cosine (even against odd pairs). A warning appears when `sigma2 / sigma1 > 0.9` or with fewer than 8 pairs. With `--rank k`, the first `k` right singular vectors `V_k` (orthonormal, each oriented along `mu+ - mu-`; fewer when `dX` has a lower rank) go to `<out>.subspace.safetensors` as `a = b = V_k`, an orthogonal projector; `direction` is still the first one.
- **`leace`**: `r(x) = x - a b^T (x - mu)` with `S_l = (1 - l) S + l tr(S)/d I`, `w = S_l^(-1/2) (mu+ - mu-)`, `u = w / |w|`, `a = S_l^(1/2) u` (parallel to `mu+ - mu-`) and `b = S_l^(-1/2) u`, so that `b^T a = 1`. `a` says where to write and `b` what to read. The written `direction` is `a / |a|`, hence the same direction as `mean_diff`; `a`, `b`, `mean` and `u_whitened` go to `<out>.leace.safetensors`. `--leace-shrinkage 0` is the pseudo-inverse on the data subspace (`--leace-rcond`).
- **`leace` with `--labels-file`** (labels `z` in R^m; class indices become one-hot rows over the classes present): `S_XZ = (1/n) sum (x_i - mu)(z_i - z_mean)^T` (`d x m`), `M = S_l^(-1/2) S_XZ = U S V^T`, `r` the number of singular values above `rcond * s_1` (at most `--rank`), then `A = S_l^(1/2) U_r` and `B = S_l^(-1/2) U_r`, so that `B^T A = I_r` and `r(x) = x - A B^T (x - mu)`. When no singular value is cut, the cross-covariance with every label vanishes in sample. `U` comes from the `m x m` Gram matrix of the columns of `M`: no `d x d` matrix is formed. The diagnostics per component are `sigma_t`, `explained_variance_cumulative`, `d_prime` and, with `--holdout-frac`, `holdout_cross_cov_residual`.
- **Honest limits of LEACE**: the cross-covariance between `r(x)` and the label is zero in the sample for any positive definite `S_l`. "No linear predictor beats a constant" is a population guarantee, not a sample one: with fewer prompts than dimensions a classifier can still separate the erased sample. Only `--holdout-frac` (fit on the rest, measure on held-out prompts, reported as `holdout_cross_cov_ratio`) says whether the erasure generalizes.
- **`autotune`**: the readout is `s_i = <pool(h_i^R), v>` at layer R (site, pooling and template of the vector); the target is `y_i = t_i - s_i^0` (`neg_mean_proj` for `suppress`, `pos_mean_proj` for `amplify`, `--target-projection`, or a per-prompt `target`); the response `F_il = (s_i(delta_l) - s_i^0) / delta` is measured in memory with the engine's own shift on the stored bytes (bf16 rounding included); then `alpha = (F^T F + l I)^(-1) F^T y` by Cholesky, with `l` fixed or chosen by closed-form leave-one-out (`e_i / (1 - h_ii)`, 17 points from 1e-6 to 1e2). R² is uncentered (there is no intercept). The fitted `alpha` are applied together and measured again. Side effects are not measured: run `surgeon bench` afterwards.

Definitions used by the `bench` reports:

- **KL**: `KL(before||after) = sum p_i (log p_i - log q_i)` with `p = softmax(before)` and `q = softmax(after)`, in f64 through log-sum-exp; the "before" distribution is the reference. Terms with `p_i = 0` are skipped. A token finite before and `-inf` after makes the position infinite: it is counted in `kl_infinite_positions` and kept out of `kl_mean`, `kl_max` and `kl_p95` (nearest rank).
- **Cosine**: `cosine_probs_mean` compares probability vectors; `cosine_logits_mean`, labelled apart, compares raw logits.
- **Top-k**: `top1_shift_rate` is the share of positions whose argmax changes (ties go to the lowest index); `topk_set_change_rate` the share whose set of `k` best tokens differs; `topk_overlap_mean` the mean `|A ∩ B| / k`.
- **Delta perplexity**: `ppl - ppl_baseline`, rounded to 4 decimals (what llama.cpp prints) before the strict comparison with `--warn-delta`: `7.4 - 7.2` is `0.20000000000000018` in floating point and must not exceed 0.2. The delta is `within_noise` when `|delta| <= sqrt(err^2 + err_baseline^2)`; a negative delta is an improvement, never a warning.
- **Pass@1**: exact match of one greedy sample (`--temp 0 --top-k 1 --seed 42`). The 95 % interval is Wilson's. With `--baseline-model` the comparison is paired (`lost` and `gained` question ids). With the default 50 questions the interval is wide (40 correct out of 50 gives [67.0 %, 88.8 %]), so only large regressions are conclusive; the report warns when fewer than 100 questions were scored.

Representation-engineering example on the fake mini-model (real runs; six pairs is too few, the warnings say so):

```bash
# the two other extraction methods
surgeon extract --model qwen2-mini --pos-prompts pos.json --neg-prompts neg.json --layer 2 --method svd --out svd.safetensors
surgeon extract --model qwen2-mini --pos-prompts pos.json --neg-prompts neg.json --layer 2 --method leace --out erase.safetensors
```

```text
[VERDICT]  d′ 1.21 · accuracy 83% · ‖Δ‖ 3.378
[WRITE]    svd.safetensors
[METHOD]   svd · 6 paires · σ₁²/Σσ² 0.393 · cos(μ₊−μ₋) 0.812 · split-half 0.412
  ! seulement 6 paires (au moins 8 recommandées) : direction SVD peu fiable
```

```text
[VERDICT]  d′ 2.23 · accuracy 92% · ‖Δ‖ 3.378
[WRITE]    erase.safetensors
[METHOD]   leace · rang 11 · λ 0.1 · κ 5.033e1 · cov(x,z) 8.444e-1 → 9.449e-16 · hors-échantillon —
[WRITE]    erase.safetensors.leace.safetensors
  ! n = 12 ≤ d = 16 : la covariance croisée s'annule en échantillon, mais un classifieur linéaire peut encore séparer ; seul holdout_cross_cov_ratio dit si l'effacement généralise
```

The `leace` d′ equals the `mean_diff` one: same direction, as the theory says. The covariance `cov(x,z)` falls from 0.84 to about 1e-15 in sample, while `hors-échantillon —` says no held-out set was requested. Applying the eraser on a copy (`project.json` names the `a` and `b` tensors):

```json
{"schema_version": 1, "backup": false, "operations": [{"id": "erase-L1", "layers": "1", "projections": ["down_proj"], "operation": "project_out", "vector_file": "erase.safetensors.leace.safetensors", "vector_tensor": "a", "vector_tensor_b": "b", "alpha": 1.0}]}
```

```bash
# erase the direction in a copy, then fit per-layer coefficients
cp -r qwen2-orig qwen2-erased
surgeon apply --model qwen2-erased --patch project.json --no-backup
surgeon autotune --model qwen2-mini --vector direction.safetensors --eval-dataset pos.json --target-layer-range 0-3 --l2-reg auto --out tuned.json
```

```text
[APPLY]    project.json · 1 opérations
[PROJECT]  erase-L1 terminée · effacement a(bᵀW) · Δmax 0.3463 · 1 tenseurs
[COMMIT]   modèle patché · 0.0 s
```

```text
[AUTOTUNE] lecture L2 · resid_post · last · 6 prompts · 3 couches · 48 forwards
[RESPONSE] δ 0.05 · s⁰ moyen 1.2984 → cible -2.0793 · linéarité (écart max) 1.8 %
[RIDGE]    λ 1.0e2 · R² 0.0120 · RMSE 3.6374 · LOO 4.1374 · κ 1.32e0 · ‖α‖ 0.0658
  α : L0 +0.0183 · L1 -0.0596 · L2 -0.0210
[VERDICT]  décalage prévu -0.0371 · mesuré -0.0354 · écart à la cible 3.6594 → 3.6390
[WRITE]    tuned.json
  ! couches [3] au-delà de la lecture (couche 2) : sans effet sur elle, exclues
  effets secondaires non mesurés ici : appliquer sur une copie puis surgeon bench (dump, logits, ppl)
```

On this random mini-model the responses do not generalize across prompts, so the leave-one-out search picks the strongest `l` and the fit explains about 1 % of the shift (R² 0.012). That is an honest answer, not a bug: the measured shift (-0.0354) still matches the prediction (-0.0371). `tuned.json` is an ordinary patch (`backup: true`, one `subtract` per layer).

<a id="performance"></a>
## 3.6 Performance

`apply` shifts with SIMD kernels chosen at run time: AVX-512F, AVX2 with F16C (x86_64), NEON (aarch64), else scalar. `SURGEON_KERNEL=scalar|avx2|avx512|neon` overrides the choice; an unavailable level falls back to the best one with a warning, so an illegal instruction cannot be reached. Every level is designed to write the same bytes as the scalar path: each element costs one f32 addition `old + delta` followed by the same round-to-nearest-even into bf16 or f16, with `half`'s NaN rule.

> **For experts**
> There is no fused multiply-add anywhere. The product `alpha * v[i]` is computed once per vector element, the kernel only adds. A fused multiply-add rounds once instead of twice and would drift from the scalar reference by a last bit; and the operation is memory bound anyway, so fusing would buy nothing. Tensors are written by chunks (`--prefetch-chunk-mib`, default 64) with OS hints (`madvise` on Unix, `PrefetchVirtualMemory` on Windows) and an asynchronous flush of the previous chunk; `--no-prefetch` turns both off. `data.io` of `apply` reports bytes, chunks, failed hints, time, throughput and page faults.

The kernel and I/O numbers below come from one run of `examples/bench_kernels.rs` made for this documentation on 2026-11-09, with this command (it writes a 2 GiB scratch file and takes about 90 seconds):

```bash
# kernel and I/O benchmark, prints Markdown tables
cargo run --release --example bench_kernels
```

Machine: Intel Core i5-12400F (6 cores, 12 threads, AVX2 and F16C, no AVX-512), 15.9 GB RAM, Windows 11 Pro, 12 rayon threads. In memory, 1 GiB buffer, 4096 columns; parallel `memcpy` of the same buffer measured 17 463 MiB/s (13 676 MiB/s on one thread):

| level | dtype | axis `rows` MiB/s | axis `cols` MiB/s | vs parallel memcpy (rows) |
| --- | --- | ---: | ---: | ---: |
| scalar | bf16 | 3 944 | 3 975 | 0.23 |
| scalar | f16 | 2 701 | 2 592 | 0.15 |
| scalar | f32 | 13 027 | 13 241 | 0.75 |
| avx2 | bf16 | 17 970 | 17 715 | 1.03 |
| avx2 | f16 | 17 601 | 18 077 | 1.01 |
| avx2 | f32 | 17 070 | 16 977 | 0.98 |

AVX-512 and NEON were not run: this CPU has neither. End to end (`shift_tensor` plus flush on a 2 GiB bf16 file already in the page cache) the same run gave 99 to 119 MiB/s with prefetch and 110 to 112 MiB/s without, with about 525 000 page faults either way: on this machine the write-back of dirty pages of the mapped file dominates, not the kernels, and prefetch does not remove page faults on Windows. A previous run of the same example on the same machine gave about 180 to 240 MiB/s, so treat end-to-end figures as dependent on the disk, the page cache and the OS; rerun the example on your machine. Direct I/O (`O_DIRECT`) is not implemented.

The rank-k `project_out` was measured in memory on the same machine on 2026-11-11, with this command (about 20 seconds once built):

```bash
# atomic rank-k pass against k successive rank-1 passes, best of 3 per cell
cargo test --release --lib rank_k_throughput -- --ignored --nocapture
```

Each cell is the atomic pass, then `k` successive rank-1 passes, in ms. `[896, 4864]` is the shape of a `down_proj` of Qwen2.5-0.5B, `[32768, 896]` a slice of its embeddings (the `embed_tokens` form); `a = b` are `k` orthonormal directions:

| tensor | dtype | k = 1 | k = 4 | k = 16 | k = 64 |
| --- | --- | ---: | ---: | ---: | ---: |
| `[896, 4864]` | bf16 | 3.6 / 3.4 | 5.9 / 15.4 | 9.6 / 53.2 | 48.8 / 219.5 |
| `[896, 4864]` | f32 | 3.4 / 3.4 | 4.0 / 10.9 | 9.4 / 40.0 | 49.1 / 157.7 |
| `[32768, 896]` | bf16 | 24.3 / 25.1 | 36.2 / 79.5 | 78.7 / 309.0 | 248.1 / 1306.8 |
| `[32768, 896]` | f32 | 22.1 / 23.6 | 35.3 / 68.8 | 75.1 / 249.2 | 254.4 / 986.3 |

At rank 1 both paths are the same code. From k = 4 the single pass is about 2 to 5 times faster, because the weights are read and written once instead of `k` times; it also rounds each weight once, which is the real reason for it. The cost grows with `k` once the `k x in` products dominate the memory traffic (about 170 MiB/s of bf16 weights at k = 64 against 2 300 MiB/s at k = 1). A second run of the same command was 5 to 40 % slower per cell, and up to twice as slow on the cells of a few milliseconds: treat these as orders of magnitude.

The reports of `bench logits` and `bench eval` were not benchmarked for this documentation, so no throughput is claimed for them.
