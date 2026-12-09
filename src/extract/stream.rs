//! Layer-by-layer capture for extraction: models larger than the RAM (70B and up on 16 GiB).
//!
//! ```text
//! H_0   embedding rows of every prompt, read from the memory map row by row (the table is
//!       never converted nor kept), in f32: N prompts x T tokens x hidden
//! l     read layer l alone (no cache), run every prompt through it, H_l -> H_{l+1},
//!       pool the activations of the target layers, drop the layer, then l + 1
//! peak  the largest layer in the compute dtype + H in f32 + one prompt's activations
//! ```
//!
//! Each step is the code of [`HookedDecoder`](super::HookedDecoder) (`StreamedLayer`), and
//! the residual stream goes back to the compute dtype losslessly at each layer (bf16 and f32
//! fit in f32): the pooled activations are those of the full-model forward, bit for bit.

use candle_core::{DType, Device, Tensor};

use super::capture::pool;
use super::config::Qwen2Config;
use super::decoder::{scale_embeddings, StreamedLayer};
use super::error::{ExtractError, Result};
use super::weights::{
    candle_dtype, check_tensors, layer_tensors, read_tensors, TensorSource, TensorTotals,
    EMBEDDINGS,
};
use super::{ExtractEvent, ExtractObserver, ExtractRequest, MemoryPlan, PromptSet};

/// Where the layers run: HIP device 0 on a ROCm build (one layer and the residual stream at a
/// time, so any model the disk holds fits), the CPU otherwise or with `WEIGHT_SURGEON_GPU=none`.
/// GPU sums are not in the CPU order: the pooled values match to rounding, not bit for bit.
pub(super) fn compute_device() -> Device {
    #[cfg(feature = "rocm")]
    {
        if std::env::var("WEIGHT_SURGEON_GPU").map_or(true, |v| v != "none") {
            if let Ok(device) = Device::new_hip(0) {
                return device;
            }
        }
    }
    Device::Cpu
}

/// The heaviest layer of `0..=deepest`: its elements, and its largest tensor as stored.
/// Checks every tensor of those layers (names, shapes, dtypes) before anything is read.
pub(super) fn largest_layer(
    source: &dyn TensorSource,
    cfg: &Qwen2Config,
    deepest: usize,
) -> Result<TensorTotals> {
    let mut largest = TensorTotals::default();
    for l in 0..=deepest {
        let layer = check_tensors(source, &layer_tensors(cfg, l))?;
        largest.elements = largest.elements.max(layer.elements);
        largest.largest_source_bytes = largest.largest_source_bytes.max(layer.largest_source_bytes);
    }
    Ok(largest)
}

/// The dtype the weights are stored in (the embeddings'), as candle names it.
pub(super) fn stored_dtype(source: &dyn TensorSource) -> Result<DType> {
    let (dtype, _) = source
        .meta(EMBEDDINGS)
        .ok_or_else(|| ExtractError::MissingTensor(EMBEDDINGS.into()))?;
    candle_dtype(EMBEDDINGS, &dtype)
}

/// RAM of the layer-by-layer capture per compute dtype: the largest layer in that dtype
/// (and its largest tensor once more as stored, when it must be converted), the residual
/// stream of `prompts` prompts of up to `max_tokens` tokens in f32, and the activations of
/// one prompt (as [`plan_memory`](super::plan_memory) counts them).
pub fn plan(
    cfg: &Qwen2Config,
    layer: TensorTotals,
    stored: DType,
    prompts: usize,
    max_tokens: usize,
) -> MemoryPlan {
    let seq = max_tokens as u64;
    let residual = prompts as u64 * seq * cfg.hidden_size as u64 * 4;
    let per_token = 8 * cfg.hidden_size as u64 + 3 * cfg.intermediate_size as u64;
    let activations = seq * per_token + cfg.num_attention_heads as u64 * seq * seq;
    let bytes = |dtype: DType| {
        let convert = match stored == dtype {
            true => 0,
            false => layer.largest_source_bytes,
        };
        (layer.elements + activations) * dtype.size_in_bytes() as u64 + convert + residual
    };
    MemoryPlan {
        f32_bytes: bytes(DType::F32),
        bf16_bytes: bytes(DType::BF16),
    }
}

/// `[1, seq, hidden]` f32 inputs of layer 0, one per prompt: the embedding rows of its
/// tokens converted to `dtype` (as the full model converts the whole table), Gemma's scale
/// applied.
fn embed(
    cfg: &Qwen2Config,
    source: &dyn TensorSource,
    prompts: &[&[u32]],
    dtype: DType,
    device: &Device,
) -> Result<Vec<Tensor>> {
    let table = source.read(EMBEDDINGS)?;
    let expected = vec![cfg.vocab_size, cfg.hidden_size];
    if table.shape != expected {
        return Err(ExtractError::TensorShape {
            name: EMBEDDINGS.into(),
            expected,
            found: table.shape,
        });
    }
    let stored = candle_dtype(EMBEDDINGS, &table.dtype)?;
    let row = cfg.hidden_size * stored.size_in_bytes();
    prompts
        .iter()
        .map(|ids| {
            let mut bytes = Vec::with_capacity(ids.len() * row);
            for &id in *ids {
                let at = id as usize * row;
                let Some(values) = table.bytes.get(at..at + row) else {
                    return Err(ExtractError::Compute(tr!(
                        "token {id} outside the vocabulary ({} tokens)",
                        "token {id} hors du vocabulaire ({} tokens)",
                        cfg.vocab_size
                    )));
                };
                bytes.extend_from_slice(values);
            }
            let shape = [1, ids.len(), cfg.hidden_size];
            let rows = Tensor::from_raw_buffer(&bytes, stored, &shape, device)?.to_dtype(dtype)?;
            Ok(scale_embeddings(cfg, rows)?.to_dtype(DType::F32)?)
        })
        .collect()
}

/// Pooled activations of the `pos` and `neg` prompts at each layer of `layers` (at the site
/// of `req`): `[layer][prompt][hidden]` per set, as a full-model forward gives them.
/// `observer` sees the weights load layer after layer, a `Forward` event per prompt and
/// layer, and the `Prompt` events of the deepest layer; it can stop the run at each.
pub(super) fn capture(
    req: &ExtractRequest,
    cfg: &Qwen2Config,
    source: &dyn TensorSource,
    dtype: DType,
    ids: [&[Vec<u32>]; 2],
    layers: &[usize],
    observer: &mut dyn ExtractObserver,
) -> Result<[Vec<Vec<Vec<f64>>>; 2]> {
    let device = compute_device();
    let deepest = layers.iter().copied().max().unwrap_or(req.layer);
    let point = req.site.hook_point();
    let sets = [PromptSet::Pos, PromptSet::Neg];
    // (set index, prompt index in its set, token ids), pos then neg.
    let prompts: Vec<(usize, usize, &[u32])> = ids
        .iter()
        .enumerate()
        .flat_map(|(s, set)| {
            set.iter()
                .enumerate()
                .map(move |(i, p)| (s, i, p.as_slice()))
        })
        .collect();
    let token_ids: Vec<&[u32]> = prompts.iter().map(|p| p.2).collect();
    let mut residual = embed(cfg, source, &token_ids, dtype, &device)?;
    let mut pooled = ids.map(|set| vec![Vec::with_capacity(set.len()); layers.len()]);
    // The embeddings count as the first tensor loaded, as in the full-model load.
    let total_tensors = 1
        + (0..=deepest)
            .map(|l| layer_tensors(cfg, l).len())
            .sum::<usize>();
    let (mut loaded, work) = (1, (deepest + 1) * prompts.len());
    let stop = |flow: std::ops::ControlFlow<()>| match flow.is_break() {
        true => Err(ExtractError::Cancelled),
        false => Ok(()),
    };
    stop(observer.on_event(ExtractEvent::LoadingWeights {
        done_tensors: loaded,
        total_tensors,
    }))?;
    for l in 0..=deepest {
        let required = layer_tensors(cfg, l);
        // Straight from the files: the process-wide cache would keep every layer.
        let tensors = read_tensors(source, &required, dtype, &device, &mut |done, _| {
            observer.on_event(ExtractEvent::LoadingWeights {
                done_tensors: loaded + done,
                total_tensors,
            })
        })?;
        loaded += required.len();
        let layer = StreamedLayer::new(cfg, l, tensors, dtype, &device)?;
        let targets: Vec<usize> = (0..layers.len()).filter(|&k| layers[k] == l).collect();
        for (k, &(s, i, _)) in prompts.iter().enumerate() {
            let mut caught = None;
            let xs = residual[k].to_dtype(dtype)?;
            let out = layer.forward(&xs, &mut |_, at, t| {
                if at == point && !targets.is_empty() {
                    caught = Some(t.clone());
                }
                Ok(t)
            })?;
            if let Some(activation) = caught {
                let name = format!("{}[{i}]", sets[s].as_str());
                let row = pool(&activation, req.pooling, &name)?;
                for &target in &targets {
                    pooled[s][target].push(row.clone());
                }
            }
            residual[k] = out.to_dtype(DType::F32)?;
            let done = l * prompts.len() + k + 1;
            stop(observer.on_event(ExtractEvent::Forward { done, total: work }))?;
            if l == deepest {
                let event = ExtractEvent::Prompt {
                    set: sets[s],
                    done: i + 1,
                    total: ids[s].len(),
                };
                stop(observer.on_event(event))?;
            }
        }
        // `layer` and its tensors are dropped here, before the next layer is read.
    }
    Ok(pooled)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::ops::ControlFlow;
    use std::path::Path;

    use super::*;
    use crate::engine;
    use crate::extract::config::{load_config, parse_config};
    use crate::extract::stats::mean_diff_direction;
    use crate::extract::weights::{RawTensor, SafetensorsDir};
    use crate::extract::{ChatTemplate, DTypeChoice, HookedDecoder, Pooling, Site};

    struct Quiet;

    impl ExtractObserver for Quiet {
        fn on_event(&mut self, _: ExtractEvent) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }

    /// Records the order the tensors are read in.
    struct Recorded<'a> {
        inner: &'a dyn TensorSource,
        reads: RefCell<Vec<String>>,
    }

    impl TensorSource for Recorded<'_> {
        fn meta(&self, name: &str) -> Option<(engine::DType, Vec<usize>)> {
            self.inner.meta(name)
        }
        fn read(&self, name: &str) -> Result<RawTensor<'_>> {
            self.reads.borrow_mut().push(name.to_owned());
            self.inner.read(name)
        }
    }

    fn request(site: Site, pooling: Pooling) -> ExtractRequest {
        ExtractRequest {
            model_dir: "unused".into(),
            pos_prompts: Vec::new(),
            neg_prompts: Vec::new(),
            layer: 0,
            out: "unused".into(),
            pooling,
            site,
            chat_template: ChatTemplate::NoTemplate,
            max_tokens: 64,
            dtype: DTypeChoice::Auto,
            overwrite: false,
        }
    }

    /// The extraction before streaming: the model loaded up to the deepest layer, each
    /// prompt run through all of it, the target layers caught on the way.
    fn full_model(
        req: &ExtractRequest,
        cfg: &Qwen2Config,
        source: &dyn TensorSource,
        dtype: DType,
        ids: [&[Vec<u32>]; 2],
        layers: &[usize],
    ) -> [Vec<Vec<Vec<f64>>>; 2] {
        let deepest = layers.iter().copied().max().unwrap();
        let model = HookedDecoder::load(source, cfg, deepest, dtype, &Device::Cpu).unwrap();
        let point = req.site.hook_point();
        ids.map(|set| {
            let mut pooled = vec![Vec::new(); layers.len()];
            for prompt in set {
                let input = Tensor::new(prompt.as_slice(), &Device::Cpu).unwrap();
                let input = input.unsqueeze(0).unwrap();
                let mut hook = |layer: usize, at, t: Tensor| {
                    for k in (0..layers.len()).filter(|&k| layers[k] == layer && at == point) {
                        pooled[k].push(pool(&t, req.pooling, "prompt")?);
                    }
                    Ok(t)
                };
                model.forward_hooked(&input, &mut hook).unwrap();
            }
            pooled
        })
    }

    #[test]
    fn layer_by_layer_is_the_full_forward_on_every_architecture() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity");
        let mut dirs: Vec<_> = std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        // Gemma 2/3, gpt-oss, Ministral 3, Mistral 3, Qwen3-MoE.
        assert_eq!(dirs.len(), 6, "{dirs:?}");
        for dir in dirs {
            let cfg = load_config(&dir).unwrap();
            let source = SafetensorsDir::open(&dir).unwrap();
            let vocab = cfg.vocab_size as u32;
            let prompt = |seed: u32, len: u32| -> Vec<u32> {
                (0..len).map(|t| (seed * 31 + t * 7) % vocab).collect()
            };
            // Longer than the sliding windows (3 and 4 tokens), and a single token.
            let pos = [prompt(1, 5), prompt(2, 9), prompt(5, 6)];
            let neg = [prompt(3, 1), prompt(4, 7), prompt(6, 8)];
            let all: Vec<usize> = (0..cfg.num_hidden_layers).collect();
            let deepest_only = [cfg.num_hidden_layers - 1];
            for (dtype, site, pooling, layers) in [
                (DType::F32, Site::ResidPost, Pooling::Mean, &all[..]),
                (DType::F32, Site::MlpOut, Pooling::Last, &all[..]),
                (
                    DType::BF16,
                    Site::ResidPost,
                    Pooling::Last,
                    &deepest_only[..],
                ),
            ] {
                let req = request(site, pooling);
                let ids = [&pos[..], &neg[..]];
                let streamed = capture(&req, &cfg, &source, dtype, ids, layers, &mut Quiet);
                let streamed = streamed.unwrap();
                let reference = full_model(&req, &cfg, &source, dtype, ids, layers);
                let case = format!("{} {dtype:?} {site:?}", dir.display());
                // Bit for bit, so the directions are too.
                assert_eq!(streamed, reference, "{case}");
                for k in 0..layers.len() {
                    let ours = mean_diff_direction(&streamed[0][k], &streamed[1][k]).unwrap();
                    let theirs = mean_diff_direction(&reference[0][k], &reference[1][k]);
                    assert_eq!(ours, theirs.unwrap(), "{case} layer {k}");
                }
            }
        }
    }

    #[test]
    fn one_layer_is_read_at_a_time_and_the_embeddings_once() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/gemma3");
        let cfg = load_config(&dir).unwrap();
        let inner = SafetensorsDir::open(&dir).unwrap();
        let source = Recorded {
            inner: &inner,
            reads: RefCell::new(Vec::new()),
        };
        let req = request(Site::ResidPost, Pooling::Last);
        let ids: [&[Vec<u32>]; 2] = [&[vec![1, 2, 3]], &[vec![4, 5]]];
        capture(&req, &cfg, &source, DType::F32, ids, &[2], &mut Quiet).unwrap();
        let mut expected = vec![EMBEDDINGS.to_owned()];
        for l in 0..=2 {
            expected.extend(layer_tensors(&cfg, l).into_iter().map(|(name, _)| name));
        }
        // Layer 3 (after the target) is never read; each tensor once, layer by layer.
        assert_eq!(*source.reads.borrow(), expected);
    }

    #[test]
    fn a_cancelled_or_out_of_vocabulary_run_stops() {
        struct StopAt(usize);
        impl ExtractObserver for StopAt {
            fn on_event(&mut self, event: ExtractEvent) -> ControlFlow<()> {
                match event {
                    ExtractEvent::Forward { done, .. } if done == self.0 => ControlFlow::Break(()),
                    _ => ControlFlow::Continue(()),
                }
            }
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/qwen3_moe");
        let cfg = load_config(&dir).unwrap();
        let source = SafetensorsDir::open(&dir).unwrap();
        let req = request(Site::ResidPost, Pooling::Last);
        let ids: [&[Vec<u32>]; 2] = [&[vec![1, 2]], &[vec![3]]];
        let run = capture(&req, &cfg, &source, DType::F32, ids, &[2], &mut StopAt(3));
        assert!(matches!(run, Err(ExtractError::Cancelled)));
        let outside: [&[Vec<u32>]; 2] = [&[vec![1, cfg.vocab_size as u32]], &[vec![3]]];
        let run = capture(&req, &cfg, &source, DType::F32, outside, &[0], &mut Quiet);
        assert!(matches!(run, Err(ExtractError::Compute(_))));
    }

    #[test]
    fn a_70b_model_streams_in_under_2_5_gb() {
        // Llama 3 70B: 80 layers, 8192 hidden, GQA 64/8 heads, 28672 MLP, 128256 tokens.
        let cfg = parse_config(
            r#"{"model_type":"llama","vocab_size":128256,"hidden_size":8192,
            "intermediate_size":28672,"num_hidden_layers":80,"num_attention_heads":64,
            "num_key_value_heads":8,"max_position_embeddings":8192,"rms_norm_eps":1e-5,
            "rope_theta":500000.0}"#,
        )
        .unwrap();
        // What `largest_layer` reads from the index, without the 140 GB of weights.
        let tensors = layer_tensors(&cfg, 0);
        let elements: u64 = tensors
            .iter()
            .map(|(_, shape)| shape.iter().map(|&d| d as u64).product::<u64>())
            .sum();
        let largest = tensors
            .iter()
            .map(|(_, shape)| shape.iter().map(|&d| d as u64).product::<u64>())
            .max()
            .unwrap();
        let layer = TensorTotals {
            elements,
            largest_source_bytes: largest * 2,
        };
        let plan = plan(&cfg, layer, DType::BF16, 256, 64);
        // One bf16 layer (856 M weights, 1.71 GB) and H in f32 (256 x 64 x 8192, 537 MB).
        assert_eq!(elements, 855_654_400);
        assert!(plan.bf16_bytes < 2_500_000_000, "{}", plan.bf16_bytes);
        // In f32 the layer doubles and its largest matrix is converted once more.
        assert!(plan.f32_bytes < 4_600_000_000, "{}", plan.f32_bytes);
        // The model loaded whole, as before, needed 140 GB in bf16.
        let whole = layer.elements * 80 * 2;
        assert!(plan.bf16_bytes * 50 < whole);
    }
}
