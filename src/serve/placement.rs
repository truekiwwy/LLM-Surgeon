//! Where the supervised mistral.rs puts a model's layers: all on the GPU, the first N on the
//! GPU and the rest in RAM (`-n 0:N`), or the CPU. Sizes come from the weight files (bytes
//! per layer as stored, scaled for ISQ), the KV cache from the attention shape at
//! `max_seq_len`, the budget from the VRAM and RAM free when the model is selected.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::patch::gguf::{merge, GgmlType};

/// VRAM kept free for the runtime context, activations, decode graphs and the sampler.
pub const VRAM_RESERVE: u64 = 1 << 30;
/// RAM kept free for the system and surgeon itself.
pub const RAM_RESERVE: u64 = 2 << 30;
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
    /// Bits per weight of the stored layers (ISQ scales from it); 0 for GGUF.
    pub source_bits: u32,
    /// K and V of one token, all layers together.
    pub kv_bytes_per_token: u64,
    pub split_parts: usize,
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

#[derive(Debug, Clone, Serialize)]
pub struct Placement {
    pub mode: Mode,
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub max_seq_len: usize,
    pub isq: Option<String>,
    pub vram_free: Option<u64>,
    pub vram_needed: u64,
    pub ram_available: u64,
    pub ram_needed: u64,
}

impl Placement {
    /// The engine flags of this placement (the device comes from `gpu_device`, `hip:0` or
    /// `cuda:0`).
    pub fn engine_args(&self, gpu_device: &str) -> Vec<String> {
        let mut args = match self.mode {
            Mode::Cpu => vec!["--cpu".to_string()],
            Mode::Gpu => vec!["--device".into(), gpu_device.into()],
            Mode::Hybrid => vec![
                "--device".into(),
                gpu_device.into(),
                "-n".into(),
                format!("0:{}", self.gpu_layers),
            ],
        };
        args.extend(["--max-seq-len".into(), self.max_seq_len.to_string()]);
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
        format!(
            "{:?}: {}/{} layers on the GPU, {vram}, RAM {:.1}/{:.1} GiB, context {}",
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
    let layers = fp.layers().max(1) as u64;
    let kv_layer = fp.kv_bytes_per_token * max_seq_len as u64 / layers;
    let cost: Vec<u64> = fp
        .layer_bytes
        .iter()
        .map(|&b| (b as f64 * ratio).ceil() as u64 + kv_layer)
        .collect();
    let fixed = fp.other_bytes + VRAM_RESERVE;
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
    Ok(Placement {
        mode,
        gpu_layers,
        total_layers: cost.len(),
        max_seq_len,
        isq: isq.map(str::to_owned),
        vram_free,
        vram_needed,
        ram_available,
        ram_needed,
    })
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

/// Sums the tensors of a model into per-layer and other bytes, with the dominant type of the
/// layers by bytes.
fn bucket(
    tensors: impl Iterator<Item = (String, u64, String)>,
    layers: usize,
) -> (Vec<u64>, u64, String) {
    let mut layer_bytes = vec![0u64; layers];
    let mut other = 0;
    let mut by_type: Vec<(String, u64)> = Vec::new();
    for (name, bytes, ty) in tensors {
        match layer_index(&name).filter(|&i| i < layers) {
            Some(i) => {
                layer_bytes[i] += bytes;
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
    (layer_bytes, other, dominant)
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
    let layers = key("block_count").ok_or_else(|| format!("{arch}.block_count missing"))?;
    let heads = key("attention.head_count").unwrap_or(1).max(1);
    let kv_heads = key("attention.head_count_kv").unwrap_or(heads);
    let head_dim = key("attention.key_length")
        .or_else(|| key("embedding_length").map(|e| e / heads))
        .unwrap_or(0);
    let tensors = s
        .tensors
        .iter()
        .map(|(n, b, t, _)| (n.clone(), *b, GgmlType(*t).name()));
    let (layer_bytes, other_bytes, dominant) = bucket(tensors, layers as usize);
    Ok(Footprint {
        format: format!("GGUF {dominant}"),
        parameters: s.tensors.iter().map(|t| t.3).sum(),
        layer_bytes,
        other_bytes,
        source_bits: 0,
        kv_bytes_per_token: kv_per_token(kv_heads, head_dim, layers),
        split_parts: s.parts,
    })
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
    let (layer_bytes, other_bytes, dominant) = bucket(tensors.into_iter(), layers as usize);
    Ok(Footprint {
        source_bits: dtype_bits(&dominant),
        format: format!("SafeTensors {dominant}"),
        parameters,
        layer_bytes,
        other_bytes,
        kv_bytes_per_token: kv_per_token(kv_heads, head_dim, attention_layers),
        split_parts: shards.len(),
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
            other_bytes: other,
            source_bits: 16,
            kv_bytes_per_token: kv_per_token,
            split_parts: 1,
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
        // 1 GiB per layer, 2 GiB of embeddings, 1 GiB reserve: 6 layers fit in 10 GiB.
        let fp = model(20, GIB, 2 * GIB, 0);
        let p = plan(&fp, Some(10 * GIB - 1), 40 * GIB, 4096, None).unwrap();
        assert_eq!((p.mode, p.gpu_layers), (Mode::Hybrid, 6));
        assert_eq!(p.ram_needed, 14 * GIB);
        assert_eq!(
            p.engine_args("hip:0"),
            ["--device", "hip:0", "-n", "0:6", "--max-seq-len", "4096"]
        );
    }

    #[test]
    fn the_kv_cache_of_a_long_context_takes_layers_off_the_gpu() {
        let fp = model(32, GIB / 4, GIB, 128 * 1024);
        let short = plan(&fp, Some(12 * GIB), 40 * GIB, 4096, None).unwrap();
        let long = plan(&fp, Some(12 * GIB), 40 * GIB, 32768, None).unwrap();
        assert_eq!(short.mode, Mode::Gpu);
        assert!(long.gpu_layers < short.gpu_layers);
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
