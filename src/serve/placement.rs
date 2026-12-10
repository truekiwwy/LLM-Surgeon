//! Where the supervised mistral.rs puts a model, tried in this order so the decode graphs stay
//! on as long as possible:
//! 1. everything on the GPU at the requested context;
//! 2. everything on the GPU at a shorter context (16384, then 8192);
//! 3. the token embeddings in RAM (`--cpu-embeddings`), every layer and the head on the GPU;
//! 4. MoE models: the routed experts of the last N layers in RAM (`--n-cpu-moe N`, `--cpu-moe`
//!    when N is every layer), the fewest that fit; attention, routers, shared experts and the
//!    other experts stay on the GPU, with the embeddings in RAM when they can leave;
//! 5. the first N layers on the GPU and the rest in RAM (`-n 0:N`), or the CPU alone.
//!
//! Sizes come from the weight files (bytes per layer as loaded: scaled for ISQ, i-quants at
//! the size mistral.rs repacks them to), the KV cache from the attention shape, the budget
//! from the VRAM and RAM free when the model is selected.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::patch::gguf::mapping::{OUTPUT, TOKEN_EMBD};
use crate::patch::gguf::{merge, GgmlType};

/// The n-gram embedding table of a Qwen4 GGUF (`qwen4exp`).
const PLE_TABLE: &str = "per_layer_token_embd.weight";

/// VRAM kept free for the runtime context, activations, decode graphs and the sampler.
pub const VRAM_RESERVE: u64 = 1 << 30;
/// What mistral.rs keeps free when it sizes a `--pa-context-len` pool after loading (1.5 GiB under
/// WSL, 512 MiB elsewhere): tier 4 pins the pool, so it charges this too.
// shortcut: the WSL value everywhere, which costs native Linux one more expert layer in RAM; read
// '/dev/dxg' like mistral.rs if that ever matters.
const ENGINE_POOL_FLOOR: u64 = 3 << 29;
/// RAM kept free for the system and surgeon itself: under WSL2 less than this pushes the guest
/// into its swap file on the host SSD.
pub const RAM_RESERVE: u64 = 6 << 30;
/// mistral.rs keeps K and V in BF16 unless told otherwise.
const KV_BYTES: u64 = 2;

#[derive(Debug, Clone, Serialize)]
pub struct Footprint {
    /// `GGUF Q4_K`, `SafeTensors BF16`...
    pub format: String,
    pub parameters: u64,
    /// Bytes of each decoder layer as stored.
    pub layer_bytes: Vec<u64>,
    /// Embeddings, output head, final norm, MTP or vision towers: kept with layer 0.
    pub other_bytes: u64,
    /// Tensors the engine reads row by row from the mapped file, in neither VRAM nor RAM: the
    /// n-gram (PLE) table of Qwen4. Not in `other_bytes`.
    pub mmap_bytes: u64,
    /// The input embeddings inside `other_bytes` that `--cpu-embeddings` keeps in RAM; 0 when
    /// they are tied to the output head (the head needs them on the GPU).
    pub embed_bytes: u64,
    /// Routed MoE experts inside each entry of `layer_bytes` (`ffn_*_exps`, `.experts.`), what
    /// `--n-cpu-moe` keeps in RAM; all 0 for a dense model.
    pub expert_bytes: Vec<u64>,
    /// Routed experts of each MoE layer (`<arch>.expert_count`, `num_experts`); 0 when unknown.
    pub experts: u64,
    /// Bits per weight of the stored layers (ISQ scales from it); 0 for GGUF.
    pub source_bits: u32,
    /// K and V of one token, all layers together.
    pub kv_bytes_per_token: u64,
    pub split_parts: usize,
    /// Whether mistral.rs runs this model with PagedAttention on ROCm: not Qwen4, whose sparse
    /// attention has a CUDA-only paged kernel and runs on an eager cache there.
    pub paged_on_hip: bool,
}

impl Footprint {
    pub fn layers(&self) -> usize {
        self.layer_bytes.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Gpu,
    Hybrid,
    Cpu,
}

/// Where the routed experts of a MoE model are.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MoeSplit {
    /// The trailing layers whose routed experts are in RAM: the `--n-cpu-moe` value.
    pub cpu_moe_layers: usize,
    pub gpu_expert_layers: usize,
    pub cpu_expert_layers: usize,
    /// Routed experts of every MoE layer together, and how many sit in VRAM and in RAM.
    pub total_experts: u64,
    pub hot_vram_experts: u64,
    pub warm_ram_experts: u64,
    pub vram_used_mb: u64,
    pub ram_used_mb: u64,
    /// K and V of the planned context, in VRAM with the attention.
    pub kv_cache_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Placement {
    pub mode: Mode,
    /// 1 to 5 as in the module docs; 0 for the CPU alone.
    pub tier: u8,
    pub cpu_embeddings: bool,
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub max_seq_len: usize,
    pub isq: Option<String>,
    pub vram_free: Option<u64>,
    pub vram_needed: u64,
    pub ram_available: u64,
    pub ram_needed: u64,
    pub paged_on_hip: bool,
    /// MoE models only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe: Option<MoeSplit>,
}

impl Placement {
    /// The engine flags of this placement (the device comes from `gpu_device`, `hip:0` or
    /// `cuda:0`).
    pub fn engine_args(&self, gpu_device: &str) -> Vec<String> {
        let mut args = match self.mode {
            Mode::Cpu => vec!["--cpu".to_string()],
            Mode::Gpu => vec!["--device".into(), gpu_device.into()],
            Mode::Hybrid => {
                let mut args = vec!["--device".to_string(), gpu_device.into()];
                if self.gpu_layers < self.total_layers {
                    args.extend(["-n".into(), format!("0:{}", self.gpu_layers)]);
                }
                args
            }
        };
        args.extend(["--max-seq-len".into(), self.max_seq_len.to_string()]);
        let eager = self.mode != Mode::Cpu && gpu_device.starts_with("hip") && !self.paged_on_hip;
        if eager {
            args.extend(["--paged-attn".into(), "off".into()]);
        }
        if self.cpu_embeddings {
            args.push("--cpu-embeddings".into());
        }
        match self.moe.as_ref().map_or(0, |m| m.cpu_moe_layers) {
            0 => {}
            n if n >= self.total_layers => args.push("--cpu-moe".into()),
            n => args.extend(["--n-cpu-moe".into(), n.to_string()]),
        }
        if self.mode == Mode::Hybrid && !eager {
            // The plan holds a KV cache of this context. Left alone, a split engine sizes its
            // pool for the model's native context (40960 tokens on Qwen3-30B-A3B, 3840 MB) and
            // a share-of-VRAM pool can be smaller. --fit-ctx shrinks it, loudly, if the desktop
            // took VRAM since the plan.
            args.extend([
                "--pa-context-len".into(),
                self.max_seq_len.to_string(),
                "--fit-ctx".into(),
            ]);
        }
        if let Some(isq) = &self.isq {
            args.extend(["--isq".into(), isq.clone()]);
        }
        args
    }

    pub fn describe(&self) -> String {
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        let vram = match self.vram_free {
            Some(free) => format!("VRAM {:.1}/{:.1} GiB", gib(self.vram_needed), gib(free)),
            None => "no GPU".into(),
        };
        let tier = match self.tier {
            1 => "tier 1, all on the GPU".to_string(),
            2 => "tier 2, all on the GPU with a shorter context".into(),
            3 => "tier 3, embeddings in RAM".into(),
            4 => format!(
                "tier 4, routed experts of {} layers in RAM",
                self.moe.as_ref().map_or(0, |m| m.cpu_moe_layers)
            ),
            5 => "tier 5, layers split".into(),
            _ => "CPU".into(),
        };
        format!(
            "{:?} ({tier}): {}/{} layers on the GPU, {vram}, RAM {:.1}/{:.1} GiB, context {}",
            self.mode,
            self.gpu_layers,
            self.total_layers,
            gib(self.ram_needed),
            gib(self.ram_available),
            self.max_seq_len
        )
    }
}

/// Bits per weight of the ISQ types mistral.rs accepts (`--isq`).
fn isq_bits(isq: &str) -> Option<f64> {
    Some(match isq.to_ascii_uppercase().as_str() {
        "Q2K" => 2.625,
        "Q3K" => 3.4375,
        "Q4_0" | "Q4K" | "HQQ4" | "AFQ4" => 4.5,
        "Q4_1" => 5.0,
        "Q5_0" | "Q5K" => 5.5,
        "Q5_1" => 6.0,
        "Q6K" | "AFQ6" => 6.5625,
        "Q8_0" | "HQQ8" | "AFQ8" => 8.5,
        "Q8_1" | "Q8K" => 9.0,
        "FP8" => 8.0,
        _ => return None,
    })
}

/// Contexts tried for a GPU-only placement: the requested one, then 16384 and 8192 when shorter.
fn context_ladder(max_seq_len: usize) -> Vec<usize> {
    let mut ladder = vec![max_seq_len];
    ladder.extend([16384, 8192].into_iter().filter(|&c| c < max_seq_len));
    ladder
}

/// The placement of `fp` in `vram_free` (none: no usable GPU) and `ram_available`.
pub fn plan(
    fp: &Footprint,
    vram_free: Option<u64>,
    ram_available: u64,
    max_seq_len: usize,
    isq: Option<&str>,
) -> Result<Placement, String> {
    let ratio = match isq {
        None => 1.0,
        Some(_) if fp.source_bits == 0 => {
            return Err("ISQ re-quantizes SafeTensors weights; this model is a GGUF".into())
        }
        Some(t) => {
            let bits = isq_bits(t).ok_or_else(|| format!("unknown ISQ type {t}"))?;
            (bits / f64::from(fp.source_bits)).min(1.0)
        }
    };
    let scale = |bytes: &[u64]| -> Vec<u64> {
        bytes
            .iter()
            .map(|&b| (b as f64 * ratio).ceil() as u64)
            .collect()
    };
    let weights = scale(&fp.layer_bytes);
    let experts = scale(&fp.expert_bytes);
    let total_layers = weights.len();
    let placement = |tier, mode, gpu_layers, max_seq_len, vram_needed, ram_needed| Placement {
        mode,
        tier,
        cpu_embeddings: tier == 3,
        gpu_layers,
        total_layers,
        max_seq_len,
        isq: isq.map(str::to_owned),
        vram_free,
        vram_needed,
        ram_available,
        ram_needed,
        paged_on_hip: fp.paged_on_hip,
        moe: moe_split(
            fp,
            &experts,
            gpu_layers,
            0,
            (vram_needed, ram_needed),
            fp.kv_bytes_per_token * max_seq_len as u64,
        ),
    };

    if let Some(free) = vram_free {
        let ladder = context_ladder(max_seq_len);
        let on_gpu = |ctx: usize, embed_in_ram: u64| {
            weights.iter().sum::<u64>() + fp.other_bytes - embed_in_ram
                + VRAM_RESERVE
                + fp.kv_bytes_per_token * ctx as u64
        };
        for (i, &ctx) in ladder.iter().enumerate() {
            let need = on_gpu(ctx, 0);
            if need <= free {
                let tier = if i == 0 { 1 } else { 2 };
                return Ok(placement(tier, Mode::Gpu, total_layers, ctx, need, 0));
            }
        }
        if fp.embed_bytes > 0 && fp.embed_bytes + RAM_RESERVE <= ram_available {
            for &ctx in &ladder {
                let need = on_gpu(ctx, fp.embed_bytes);
                if need <= free {
                    return Ok(placement(
                        3,
                        Mode::Gpu,
                        total_layers,
                        ctx,
                        need,
                        fp.embed_bytes,
                    ));
                }
            }
        }
        // Tier 4: every layer on the GPU but the routed experts of the last N layers, the
        // fewest that fit at the requested context. Moving the embeddings first is cheaper.
        if experts.iter().any(|&b| b > 0) {
            let embed = match fp.embed_bytes + RAM_RESERVE <= ram_available {
                true => fp.embed_bytes,
                false => 0,
            };
            let whole = on_gpu(max_seq_len, embed) + ENGINE_POOL_FLOOR;
            let mut offloaded = 0;
            for n in 1..=total_layers {
                offloaded += experts[total_layers - n];
                let ram_needed = embed + offloaded;
                if ram_needed + RAM_RESERVE > ram_available {
                    break;
                }
                let need = whole - offloaded;
                if need <= free {
                    return Ok(Placement {
                        mode: Mode::Hybrid,
                        cpu_embeddings: embed > 0,
                        moe: moe_split(
                            fp,
                            &experts,
                            total_layers,
                            n,
                            (need, ram_needed),
                            fp.kv_bytes_per_token * max_seq_len as u64,
                        ),
                        ..placement(4, Mode::Hybrid, total_layers, max_seq_len, need, ram_needed)
                    });
                }
            }
        }
    }

    // Tier 5: as many layers as fit on the GPU at the requested context, the rest in RAM. The
    // split pins the KV pool (`--pa-context-len`), so the engine's pool floor is charged too.
    let layers = total_layers.max(1) as u64;
    let kv_layer = fp.kv_bytes_per_token * max_seq_len as u64 / layers;
    let cost: Vec<u64> = weights.iter().map(|&b| b + kv_layer).collect();
    let fixed = fp.other_bytes + VRAM_RESERVE + ENGINE_POOL_FLOOR;
    let mut gpu_layers = 0;
    let mut vram_needed = 0;
    if let Some(free) = vram_free {
        let mut used = fixed;
        for c in &cost {
            if used + c > free {
                break;
            }
            used += c;
            gpu_layers += 1;
        }
        if gpu_layers > 0 {
            vram_needed = used;
        }
    }
    let mode = match gpu_layers {
        0 => Mode::Cpu,
        n if n == cost.len() => Mode::Gpu,
        _ => Mode::Hybrid,
    };
    let mut ram_needed: u64 = cost[gpu_layers..].iter().sum();
    if mode == Mode::Cpu {
        ram_needed += fp.other_bytes;
    }
    if mode != Mode::Gpu && ram_needed + RAM_RESERVE > ram_available {
        return Err(format!(
            "the model does not fit: {} layers left for the RAM need {:.1} GiB, {:.1} GiB \
             available (keeping {} GiB free)",
            cost.len() - gpu_layers,
            ram_needed as f64 / f64::from(1u32 << 30),
            ram_available as f64 / f64::from(1u32 << 30),
            RAM_RESERVE >> 30
        ));
    }
    let tier = if mode == Mode::Cpu { 0 } else { 5 };
    Ok(placement(
        tier,
        mode,
        gpu_layers,
        max_seq_len,
        vram_needed,
        ram_needed,
    ))
}

/// The decoder layer a tensor belongs to (`model.layers.N.`, `blk.N.`); `None` for the
/// embeddings, the head, MTP and vision towers.
fn layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    let tower = |p: &&str| {
        matches!(
            *p,
            "mtp" | "visual" | "vision_tower" | "vision_model" | "multi_modal_projector"
        )
    };
    if parts.iter().any(tower) {
        return None;
    }
    parts
        .windows(2)
        .find(|w| w[0] == "layers" || w[0] == "blk")
        .and_then(|w| w[1].parse().ok())
}

/// A routed MoE expert (`blk.N.ffn_up_exps`, the older per-expert GGUF `blk.N.ffn_up.M`,
/// `layers.N.mlp.experts.M.up_proj`), what `--n-cpu-moe` moves to RAM. Routers and shared
/// experts (`_shexp`, `shared_expert`) are not.
fn is_routed_expert(name: &str) -> bool {
    let per_expert_gguf = |w: &[&str]| {
        matches!(w[0], "ffn_gate" | "ffn_up" | "ffn_down") && w[1].parse::<u32>().is_ok()
    };
    name.contains("_exps.")
        || name.contains(".experts.")
        || name
            .split('.')
            .collect::<Vec<_>>()
            .windows(2)
            .any(per_expert_gguf)
}

/// How the routed experts of a MoE model sit when the first `gpu_layers` layers are on the GPU
/// and the last `cpu_moe_layers` keep theirs in RAM; None for a dense model.
fn moe_split(
    fp: &Footprint,
    experts: &[u64],
    gpu_layers: usize,
    cpu_moe_layers: usize,
    (vram_needed, ram_needed): (u64, u64),
    kv_bytes: u64,
) -> Option<MoeSplit> {
    if !experts.iter().any(|&b| b > 0) {
        return None;
    }
    let gpu_end = gpu_layers.min(experts.len().saturating_sub(cpu_moe_layers));
    let count = |layers: &[u64]| layers.iter().filter(|&&b| b > 0).count();
    let (gpu_expert_layers, cpu_expert_layers) =
        (count(&experts[..gpu_end]), count(&experts[gpu_end..]));
    Some(MoeSplit {
        cpu_moe_layers,
        gpu_expert_layers,
        cpu_expert_layers,
        total_experts: fp.experts * (gpu_expert_layers + cpu_expert_layers) as u64,
        hot_vram_experts: fp.experts * gpu_expert_layers as u64,
        warm_ram_experts: fp.experts * cpu_expert_layers as u64,
        vram_used_mb: vram_needed >> 20,
        ram_used_mb: ram_needed >> 20,
        kv_cache_mb: kv_bytes >> 20,
    })
}

/// Sums the tensors of a model into per-layer bytes, the routed experts among them, and other
/// bytes, with the dominant type of the layers by bytes.
fn bucket(
    tensors: impl Iterator<Item = (String, u64, String)>,
    layers: usize,
) -> (Vec<u64>, Vec<u64>, u64, String) {
    let mut layer_bytes = vec![0u64; layers];
    let mut expert_bytes = vec![0u64; layers];
    let mut other = 0;
    let mut by_type: Vec<(String, u64)> = Vec::new();
    for (name, bytes, ty) in tensors {
        match layer_index(&name).filter(|&i| i < layers) {
            Some(i) => {
                layer_bytes[i] += bytes;
                if is_routed_expert(&name) {
                    expert_bytes[i] += bytes;
                }
                match by_type.iter_mut().find(|(t, _)| *t == ty) {
                    Some((_, b)) => *b += bytes,
                    None => by_type.push((ty, bytes)),
                }
            }
            None => other += bytes,
        }
    }
    let dominant = by_type
        .into_iter()
        .max_by_key(|(_, b)| *b)
        .map(|(t, _)| t)
        .unwrap_or_default();
    (layer_bytes, expert_bytes, other, dominant)
}

/// K+V bytes of one token over all attention layers: `2 * kv_heads * head_dim` per layer.
fn kv_per_token(kv_heads: u64, head_dim: u64, attention_layers: u64) -> u64 {
    2 * kv_heads * head_dim * KV_BYTES * attention_layers
}

pub fn footprint(model: &Path) -> Result<Footprint, String> {
    let gguf = model
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    match gguf {
        true => gguf_footprint(model),
        false => safetensors_footprint(model),
    }
}

fn gguf_footprint(model: &Path) -> Result<Footprint, String> {
    let s = merge::summary(model).map_err(|e| format!("{}: {e}", model.display()))?;
    let arch = s
        .architecture
        .clone()
        .ok_or_else(|| format!("{}: no general.architecture", model.display()))?;
    let key = |k: &str| s.scalar(&format!("{arch}.{k}"));
    // block_count also counts the MTP blocks stored after the decoder layers.
    let layers = key("block_count")
        .ok_or_else(|| format!("{arch}.block_count missing"))?
        .saturating_sub(key("nextn_predict_layers").unwrap_or(0));
    let heads = key("attention.head_count").unwrap_or(1).max(1);
    let kv_heads = key("attention.head_count_kv").unwrap_or(heads);
    let head_dim = key("attention.key_length")
        .or_else(|| key("embedding_length").map(|e| e / heads))
        .unwrap_or(0);
    // Qwen4 gathers the few rows of its n-gram table it needs per token on the host, from the
    // mapped file (Gemma 3n has a table of the same name that it loads: hence the n-gram key).
    let on_host = |name: &str| name == PLE_TABLE && key("ple.ngram_size").is_some();
    // mistral.rs leaves the MTP block of a Qwen4 GGUF unloaded.
    let unloaded =
        |name: &str| arch == "qwen4exp" && layer_index(name).is_some_and(|i| i >= layers as usize);
    let mmap_bytes = s
        .tensors
        .iter()
        .filter(|t| on_host(&t.0))
        .map(|t| t.1)
        .sum();
    let tensors = s
        .tensors
        .iter()
        .filter(|t| !on_host(&t.0) && !unloaded(&t.0))
        .map(|(n, b, t, e)| {
            (
                n.clone(),
                loaded_bytes(*b, GgmlType(*t), *e),
                GgmlType(*t).name(),
            )
        });
    let (layer_bytes, expert_bytes, other_bytes, dominant) = bucket(tensors, layers as usize);
    // Hybrid models (linear attention every layer but one in N) cache K and V in their
    // full-attention layers only; a Qwen4 sparse-attention layer also caches, per token, its
    // indexer key and the rotary row (`[key | cos | sin]`).
    let attention_layers = key("full_attention_interval")
        .filter(|&n| n > 0)
        .map_or(layers, |n| layers / n);
    let indexer_row = key("attention.indexer.key_length")
        .map_or(0, |k| k + key("rope.dimension_count").unwrap_or(0));
    let has = |name: &str| s.tensors.iter().any(|t| t.0 == name);
    let embed_bytes = match has(OUTPUT) {
        true => s
            .tensors
            .iter()
            .find(|t| t.0 == TOKEN_EMBD)
            .map_or(0, |(_, b, t, e)| loaded_bytes(*b, GgmlType(*t), *e)),
        false => 0,
    };
    Ok(Footprint {
        format: format!("GGUF {dominant}"),
        parameters: s.tensors.iter().map(|t| t.3).sum(),
        layer_bytes,
        expert_bytes,
        experts: key("expert_count").unwrap_or(0),
        other_bytes,
        mmap_bytes,
        embed_bytes,
        source_bits: 0,
        kv_bytes_per_token: kv_per_token(kv_heads, head_dim, attention_layers)
            + indexer_row * KV_BYTES * attention_layers,
        split_parts: s.parts,
        paged_on_hip: arch != "qwen4exp",
    })
}

/// Bytes of a GGUF tensor once loaded by mistral.rs: the i-quants have no GPU kernels and are
/// repacked, IQ4_XS to Q4_K, the others to Q8_0.
// shortcut: IQ4_NL is counted as Q8_0 though rows that fill whole Q4_K blocks go to Q4_K
// (llama.cpp writes IQ4_NL where they do not), refine if an IQ4_NL model gets planned short.
fn loaded_bytes(bytes: u64, ty: GgmlType, elements: u64) -> u64 {
    match ty.0 {
        23 => elements / 256 * 144,
        _ if ty.is_iq() => elements / 32 * 34,
        _ => bytes,
    }
}

fn dtype_bits(dtype: &str) -> u32 {
    match dtype {
        "F64" | "I64" | "U64" => 64,
        "F32" | "I32" | "U32" => 32,
        "F16" | "BF16" | "I16" | "U16" => 16,
        _ => 8,
    }
}

/// The JSON header of a `.safetensors` file.
fn safetensors_header(path: &Path) -> Result<serde_json::Map<String, Value>, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let mut file = File::open(path).map_err(|e| fail(&e))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).map_err(|e| fail(&e))?;
    let len = u64::from_le_bytes(len);
    if len > 100 << 20 {
        return Err(fail(&"implausible safetensors header"));
    }
    let mut header = vec![0u8; len as usize];
    file.read_exact(&mut header).map_err(|e| fail(&e))?;
    serde_json::from_slice(&header).map_err(|e| fail(&e))
}

fn safetensors_footprint(model: &Path) -> Result<Footprint, String> {
    let dir = match model.is_dir() {
        true => model,
        false => model.parent().unwrap_or(Path::new(".")),
    };
    let config: Value = std::fs::read(dir.join("config.json"))
        .map_err(|e| e.to_string())
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
        .map_err(|e| format!("{}: {e}", dir.join("config.json").display()))?;
    let text = config.get("text_config").unwrap_or(&config);
    let get = |k: &str| text.get(k).and_then(Value::as_u64);
    let layers = get("num_hidden_layers").ok_or("config.json: num_hidden_layers missing")?;
    let heads = get("num_attention_heads").unwrap_or(1).max(1);
    let kv_heads = get("num_key_value_heads").unwrap_or(heads);
    let head_dim = get("head_dim")
        .or_else(|| get("hidden_size").map(|h| h / heads))
        .unwrap_or(0);
    // Hybrid models (linear attention) keep a KV cache in their full-attention layers only.
    let attention_layers = text
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|types| {
            types
                .iter()
                .filter(|t| t.as_str() == Some("full_attention"))
                .count() as u64
        })
        .filter(|&n| n > 0)
        .unwrap_or(layers);

    let shards = crate::hardware::compute_model_size(model)
        .map_err(|e| e.to_string())?
        .shard_files;
    let mut tensors = Vec::new();
    let mut parameters = 0u64;
    for shard in &shards {
        for (name, info) in safetensors_header(shard)? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = info["dtype"].as_str().unwrap_or("").to_owned();
            let offsets = &info["data_offsets"];
            let bytes = offsets[1]
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(offsets[0].as_u64().unwrap_or(0));
            let elements: u64 = info["shape"]
                .as_array()
                .map(|s| s.iter().filter_map(Value::as_u64).product())
                .unwrap_or(0);
            parameters += elements;
            tensors.push((name, bytes, dtype));
        }
    }
    let untied = tensors
        .iter()
        .any(|(n, _, _)| n.ends_with("lm_head.weight"));
    let embed_bytes = match untied {
        true => tensors
            .iter()
            .filter(|(n, _, _)| n.ends_with("embed_tokens.weight") && layer_index(n).is_none())
            .map(|(_, b, _)| *b)
            .sum(),
        false => 0,
    };
    let (layer_bytes, expert_bytes, other_bytes, dominant) =
        bucket(tensors.into_iter(), layers as usize);
    let experts = ["num_experts", "num_local_experts", "n_routed_experts"]
        .into_iter()
        .find_map(get)
        .unwrap_or(0);
    Ok(Footprint {
        experts,
        mmap_bytes: 0,
        embed_bytes,
        source_bits: dtype_bits(&dominant),
        format: format!("SafeTensors {dominant}"),
        parameters,
        layer_bytes,
        expert_bytes,
        other_bytes,
        kv_bytes_per_token: kv_per_token(kv_heads, head_dim, attention_layers),
        split_parts: shards.len(),
        paged_on_hip: !matches!(
            config.get("model_type").and_then(Value::as_str),
            Some("qwen4_moe" | "qwen4_exp")
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn model(layers: usize, layer: u64, other: u64, kv_per_token: u64) -> Footprint {
        Footprint {
            format: "SafeTensors BF16".into(),
            parameters: 0,
            layer_bytes: vec![layer; layers],
            expert_bytes: vec![0; layers],
            experts: 0,
            other_bytes: other,
            mmap_bytes: 0,
            embed_bytes: 0,
            source_bits: 16,
            kv_bytes_per_token: kv_per_token,
            split_parts: 1,
            paged_on_hip: true,
        }
    }

    #[test]
    fn tensor_names_map_to_their_decoder_layer() {
        assert_eq!(
            layer_index("model.layers.12.mlp.down_proj.weight"),
            Some(12)
        );
        assert_eq!(
            layer_index("model.language_model.layers.3.self_attn.q_proj.weight"),
            Some(3)
        );
        assert_eq!(layer_index("blk.27.ffn_down.weight"), Some(27));
        assert_eq!(layer_index("mtp.layers.0.mlp.up_proj.weight"), None);
        assert_eq!(layer_index("model.visual.blocks.0.attn.qkv.weight"), None);
        assert_eq!(layer_index("model.embed_tokens.weight"), None);
        assert_eq!(layer_index("output.weight"), None);
    }

    #[test]
    fn a_model_that_fits_goes_entirely_on_the_gpu() {
        let fp = model(28, GIB / 8, GIB, 56 * 1024);
        let p = plan(&fp, Some(15 * GIB), 40 * GIB, 16384, None).unwrap();
        assert_eq!((p.mode, p.gpu_layers, p.total_layers), (Mode::Gpu, 28, 28));
        assert_eq!(p.ram_needed, 0);
        assert_eq!(
            p.engine_args("hip:0"),
            ["--device", "hip:0", "--max-seq-len", "16384"]
        );
    }

    #[test]
    fn a_model_too_large_for_the_vram_splits_its_layers() {
        // 1 GiB per layer, 2 GiB of embeddings, 1 GiB reserve, 1.5 GiB engine pool floor: 5
        // layers fit in 10 GiB. The split pins the KV pool to the planned context.
        let fp = model(20, GIB, 2 * GIB, 0);
        let p = plan(&fp, Some(10 * GIB - 1), 40 * GIB, 4096, None).unwrap();
        assert_eq!((p.mode, p.gpu_layers), (Mode::Hybrid, 5));
        assert_eq!(p.ram_needed, 15 * GIB);
        assert_eq!(
            p.engine_args("hip:0"),
            [
                "--device",
                "hip:0",
                "-n",
                "0:5",
                "--max-seq-len",
                "4096",
                "--pa-context-len",
                "4096",
                "--fit-ctx"
            ]
        );
    }

    #[test]
    fn a_long_context_is_trimmed_before_layers_leave_the_gpu() {
        // 8 GiB of layers, 1 GiB of other weights, 4 GiB of KV at 32768 (2 at 16384).
        let fp = model(32, GIB / 4, GIB, 128 * 1024);
        let short = plan(&fp, Some(12 * GIB), 40 * GIB, 4096, None).unwrap();
        assert_eq!(
            (short.tier, short.mode, short.max_seq_len),
            (1, Mode::Gpu, 4096)
        );
        let long = plan(&fp, Some(12 * GIB), 40 * GIB, 32768, None).unwrap();
        assert_eq!(
            (long.tier, long.mode, long.max_seq_len),
            (2, Mode::Gpu, 16384)
        );
        assert_eq!(long.engine_args("hip:0")[3], "16384");
        let split = plan(&fp, Some(10 * GIB), 40 * GIB, 32768, None).unwrap();
        assert_eq!(
            (split.tier, split.mode, split.max_seq_len),
            (5, Mode::Hybrid, 32768)
        );
    }

    #[test]
    fn the_placement_climbs_the_tiers_as_the_vram_shrinks() {
        // 7 GiB of layers, 1.5 GiB of other weights with 1 GiB of untied embeddings, KV of
        // 1.75 GiB at 32768, 0.875 at 16384, 0.4375 at 8192, 1 GiB of reserve.
        let fp = Footprint {
            embed_bytes: GIB,
            ..model(28, GIB / 4, 3 * GIB / 2, 56 * 1024)
        };
        let at = |free: u64| plan(&fp, Some(free), 40 * GIB, 32768, None).unwrap();

        let t1 = at(12 * GIB);
        assert_eq!(
            (t1.tier, t1.max_seq_len, t1.cpu_embeddings),
            (1, 32768, false)
        );
        let t2 = at(21 * GIB / 2);
        assert_eq!((t2.tier, t2.mode, t2.max_seq_len), (2, Mode::Gpu, 16384));
        let t3 = at(19 * GIB / 2);
        assert_eq!(
            (t3.tier, t3.mode, t3.gpu_layers, t3.max_seq_len),
            (3, Mode::Gpu, 28, 16384)
        );
        assert_eq!(t3.ram_needed, GIB);
        assert_eq!(
            t3.engine_args("hip:0"),
            [
                "--device",
                "hip:0",
                "--max-seq-len",
                "16384",
                "--cpu-embeddings"
            ]
        );
        let t4 = at(8 * GIB);
        assert_eq!(
            (t4.tier, t4.mode, t4.gpu_layers, t4.cpu_embeddings),
            (5, Mode::Hybrid, 12, false)
        );
        assert!(t4.moe.is_none(), "a dense model");
        assert!(t4
            .describe()
            .starts_with("Hybrid (tier 5, layers split): 12/28 layers"));
    }

    #[test]
    fn routed_experts_are_told_from_routers_and_shared_experts() {
        for routed in [
            "blk.3.ffn_gate_exps.weight",
            "blk.3.ffn_down_exps.weight",
            "model.layers.3.mlp.experts.7.up_proj.weight",
            "model.layers.3.mlp.experts.gate_up_proj",
            "model.layers.3.block_sparse_moe.experts.0.w1.weight",
            "blk.3.ffn_gate.7.weight",
        ] {
            assert!(is_routed_expert(routed), "{routed}");
        }
        for kept in [
            "blk.3.ffn_gate_inp.weight",
            "blk.3.ffn_up_shexp.weight",
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.mlp.shared_expert.up_proj.weight",
            "model.layers.3.mlp.shared_experts.down_proj.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "blk.3.ffn_gate.weight",
            "blk.3.ffn_down.bias",
        ] {
            assert!(!is_routed_expert(kept), "{kept}");
        }
    }

    #[test]
    fn a_moe_model_moves_the_fewest_routed_experts_before_any_layer() {
        // 4 layers of 2 GiB holding 3/2 GiB of routed experts each, 1 GiB of other weights with
        // 1/2 GiB of untied embeddings, no KV, 1 GiB of reserve: 10 GiB whole, 9.5 GiB without
        // the embeddings; tier 4 adds the 1.5 GiB engine pool floor, then saves 3/2 GiB per layer
        // whose experts leave: 9.5, 8, 6.5, 5 GiB.
        let fp = Footprint {
            embed_bytes: GIB / 2,
            expert_bytes: vec![3 * GIB / 2; 4],
            experts: 8,
            ..model(4, 2 * GIB, GIB, 0)
        };
        let at = |free: u64| plan(&fp, Some(free), 40 * GIB, 4096, None).unwrap();

        let whole = at(10 * GIB);
        assert_eq!((whole.tier, whole.mode), (1, Mode::Gpu));
        assert_eq!(
            whole
                .moe
                .as_ref()
                .map(|m| (m.gpu_expert_layers, m.cpu_expert_layers)),
            Some((4, 0))
        );
        assert_eq!(at(19 * GIB / 2).tier, 3);

        let two = at(8 * GIB);
        assert_eq!(
            (two.tier, two.mode, two.gpu_layers, two.cpu_embeddings),
            (4, Mode::Hybrid, 4, true)
        );
        assert_eq!(
            two.moe,
            Some(MoeSplit {
                cpu_moe_layers: 2,
                gpu_expert_layers: 2,
                cpu_expert_layers: 2,
                total_experts: 32,
                hot_vram_experts: 16,
                warm_ram_experts: 16,
                vram_used_mb: 8 * 1024,
                ram_used_mb: 7 * 512,
                kv_cache_mb: 0,
            })
        );
        assert_eq!(
            two.engine_args("hip:0"),
            [
                "--device",
                "hip:0",
                "--max-seq-len",
                "4096",
                "--cpu-embeddings",
                "--n-cpu-moe",
                "2",
                "--pa-context-len",
                "4096",
                "--fit-ctx"
            ]
        );
        assert!(two
            .describe()
            .starts_with("Hybrid (tier 4, routed experts of 2 layers in RAM): 4/4 layers"));

        let all = at(5 * GIB);
        assert_eq!(all.moe.as_ref().map(|m| m.cpu_moe_layers), Some(4));
        assert!(all
            .engine_args("hip:0")
            .ends_with(&["--cpu-moe", "--pa-context-len", "4096", "--fit-ctx"].map(String::from)));

        let none = at(2 * GIB);
        assert_eq!((none.tier, none.mode), (0, Mode::Cpu));
        assert_eq!(
            none.moe
                .as_ref()
                .map(|m| (m.gpu_expert_layers, m.cpu_expert_layers)),
            Some((0, 4))
        );
    }

    #[test]
    fn qwen3_30b_a3b_keeps_every_layer_on_the_gpu_and_its_kv_at_the_planned_context() {
        // Qwen3-30B-A3B Q4_K_M as its GGUF reads (qwen3moe: 48 layers, 128 experts, 4 KV heads
        // of 128, 18.6 GiB) on an RX 7600 XT with 14.2 GiB free and 42 GiB of RAM. It once
        // went to tier 5 with no --pa-context-len, and the split engine asked for a 40960-token
        // pool (3840 MB) it had no room for.
        const MIB: u64 = 1 << 20;
        let other = 450 * MIB;
        let layer = (18 * GIB + 6 * GIB / 10 - other) / 48;
        let fp = Footprint {
            format: "GGUF Q4_K".into(),
            embed_bytes: 170 * MIB,
            expert_bytes: vec![layer - 18 * MIB; 48],
            experts: 128,
            kv_bytes_per_token: kv_per_token(4, 128, 48),
            source_bits: 0,
            ..model(48, layer, other, 0)
        };
        let p = plan(&fp, Some(142 * GIB / 10), 42 * GIB, 16384, None).unwrap();
        assert_eq!((p.tier, p.mode, p.gpu_layers), (4, Mode::Hybrid, 48));
        let moe = p.moe.as_ref().unwrap();
        assert_eq!(moe.kv_cache_mb, 1536, "96 KiB a token at 16384 tokens");
        assert_eq!(moe.total_experts, 48 * 128);
        assert_eq!(moe.hot_vram_experts + moe.warm_ram_experts, 48 * 128);
        assert!(moe.warm_ram_experts > 0 && moe.hot_vram_experts > 0);
        assert!(moe.ram_used_mb <= 36000, "{} MB in RAM", moe.ram_used_mb);
        assert!(p.vram_needed <= 142 * GIB / 10);
        let args = p.engine_args("hip:0");
        let after = |flag: &str| {
            let at = args.iter().position(|a| a == flag).unwrap();
            args[at + 1].clone()
        };
        assert_eq!(after("--pa-context-len"), "16384");
        assert_eq!(after("--n-cpu-moe"), moe.cpu_moe_layers.to_string());
        assert!(args.contains(&"--fit-ctx".to_string()));
        assert!(!args.contains(&"-n".to_string()), "no layer leaves the GPU");
    }

    #[test]
    fn tied_embeddings_never_leave_the_gpu() {
        let fp = model(28, GIB / 4, 3 * GIB / 2, 56 * 1024);
        let p = plan(&fp, Some(19 * GIB / 2), 40 * GIB, 32768, None).unwrap();
        assert_eq!((p.tier, p.cpu_embeddings), (5, false));
    }

    #[test]
    fn i_quants_are_counted_at_their_repacked_size() {
        assert_eq!(loaded_bytes(136, GgmlType(23), 256), 144);
        assert_eq!(loaded_bytes(74, GgmlType(17), 256), 272);
        assert_eq!(loaded_bytes(18, GgmlType(20), 32), 34);
        assert_eq!(loaded_bytes(144, GgmlType(12), 256), 144);
    }

    #[test]
    fn isq_shrinks_the_layers_and_is_refused_on_a_gguf() {
        let fp = model(20, GIB, GIB, 0);
        let bf16 = plan(&fp, Some(8 * GIB), 40 * GIB, 4096, None).unwrap();
        let q4 = plan(&fp, Some(8 * GIB), 40 * GIB, 4096, Some("Q4K")).unwrap();
        assert_eq!(bf16.mode, Mode::Hybrid);
        assert_eq!(q4.mode, Mode::Gpu);
        assert!(plan(&fp, Some(8 * GIB), 40 * GIB, 4096, Some("Q9X")).is_err());
        let gguf = Footprint {
            source_bits: 0,
            ..fp
        };
        assert!(plan(&gguf, Some(8 * GIB), 40 * GIB, 4096, Some("Q4K")).is_err());
    }

    #[test]
    fn no_gpu_means_the_cpu_and_too_little_ram_is_an_error() {
        let fp = model(10, GIB, GIB, 0);
        let p = plan(&fp, None, 40 * GIB, 4096, None).unwrap();
        assert_eq!((p.mode, p.ram_needed), (Mode::Cpu, 11 * GIB));
        assert_eq!(p.engine_args("hip:0")[0], "--cpu");
        assert!(plan(&fp, None, 12 * GIB, 4096, None).is_err());
    }
}
