//! Numerical parity of the native forward with transformers, on the fixtures of
//! `tests/fixtures/parity` (tiny random decoders written as published checkpoints, their
//! logits and residual stream computed by the official Python implementations; regenerate
//! them with `generate.py` there). Every path a command takes is checked against the same
//! reference: the full pass (extraction, `bench dump`), the early exit at a layer
//! (extraction up to L), the KV cache and the batched decode step (generation, steering).

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use weight_surgeon::extract::{
    check_tensors, load_config, load_tensors, required_tensors_full, HookPoint, HookedDecoder,
    KvCache, SafetensorsDir, Site, SUPPORTED_MODEL_TYPES,
};

const TOLERANCE: f32 = 1e-3;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity")
}

struct Reference {
    ids: Vec<u32>,
    /// `[T, vocab]`
    logits: Vec<Vec<f32>>,
    /// `[layers, T, hidden]`
    resid_post: Tensor,
}

fn reference(name: &str) -> Reference {
    let mut tensors = candle_core::safetensors::load(
        fixtures().join(format!("{name}.safetensors")),
        &Device::Cpu,
    )
    .unwrap();
    let mut take = |key: &str| tensors.remove(key).unwrap();
    Reference {
        ids: take("input_ids")
            .to_vec1::<i64>()
            .unwrap()
            .into_iter()
            .map(|id| id as u32)
            .collect(),
        logits: take("logits").to_vec2().unwrap(),
        resid_post: take("resid_post"),
    }
}

/// The model through the same calls as the commands: config, shard maps, required tensors.
fn model(name: &str) -> (HookedDecoder, HashMap<String, Tensor>, usize) {
    let dir = fixtures().join(name);
    let cfg = load_config(&dir).unwrap();
    let source = SafetensorsDir::open(&dir).unwrap();
    let required = required_tensors_full(&cfg);
    check_tensors(&source, &required).unwrap();
    let tensors = load_tensors(&source, &required, DType::F32, &Device::Cpu, &mut |_, _| {
        ControlFlow::Continue(())
    })
    .unwrap();
    let full =
        HookedDecoder::from_tensors_full(tensors.clone(), &cfg, DType::F32, &Device::Cpu).unwrap();
    (full, tensors, cfg.num_hidden_layers)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

fn ids(values: &[u32]) -> Tensor {
    Tensor::new(values, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
}

fn check(name: &str) {
    let r = reference(name);
    let (model, tensors, layers) = model(name);
    let t = r.ids.len();

    // Full pass: logits and the residual stream after every layer.
    let logits: Vec<Vec<f32>> = model
        .forward_logits(&ids(&r.ids))
        .unwrap()
        .to_vec2()
        .unwrap();
    for (pos, (ours, theirs)) in logits.iter().zip(&r.logits).enumerate() {
        let d = max_diff(ours, theirs);
        assert!(d <= TOLERANCE, "{name}: logits at {pos}, max |delta| = {d}");
    }
    let mut resid = Vec::new();
    model
        .forward_hooked(&ids(&r.ids), &mut |_, point, x| {
            if point == HookPoint::ResidPost {
                resid.push(x.clone());
            }
            Ok(x)
        })
        .unwrap();
    assert_eq!(resid.len(), layers);
    for (layer, ours) in resid.iter().enumerate() {
        let theirs = r.resid_post.get(layer).unwrap();
        let d = max_diff(&flat(ours), &flat(&theirs));
        assert!(
            d <= TOLERANCE,
            "{name}: resid_post {layer}, max |delta| = {d}"
        );
    }

    // Extraction up to a middle layer reads the same stream.
    let cfg = load_config(&fixtures().join(name)).unwrap();
    let mid = layers / 2;
    let early = HookedDecoder::from_tensors(tensors, &cfg, mid, DType::F32, &Device::Cpu).unwrap();
    let captured = early
        .forward_capture(&ids(&r.ids), Site::ResidPost)
        .unwrap();
    let d = max_diff(&flat(&captured), &flat(&r.resid_post.get(mid).unwrap()));
    assert!(
        d <= TOLERANCE,
        "{name}: capture at {mid}, max |delta| = {d}"
    );

    // Generation: a prompt through the cache, then one token per batched step, against
    // the logits of the full pass at the same positions.
    let prompt = 6;
    let mut cache = KvCache::new(layers);
    let hidden = model
        .forward_cached(&ids(&r.ids[..prompt]), &mut cache, layers, &mut |_, x| {
            Ok(x)
        })
        .unwrap();
    let d = max_diff(&model.logits_last(&hidden).unwrap(), &r.logits[prompt - 1]);
    assert!(d <= TOLERANCE, "{name}: cached prompt, max |delta| = {d}");
    let mut fresh = KvCache::new(layers);
    for pos in prompt..t {
        // Two sequences in one step: the cached one and a fresh one at position 0.
        let step = model
            .forward_batch_step(
                &[r.ids[pos], r.ids[pos - prompt]],
                &mut [&mut cache, &mut fresh],
            )
            .unwrap();
        let d = max_diff(&step[0], &r.logits[pos]);
        assert!(
            d <= TOLERANCE,
            "{name}: decode step at {pos}, max |delta| = {d}"
        );
        let d = max_diff(&step[1], &r.logits[pos - prompt]);
        assert!(
            d <= TOLERANCE,
            "{name}: batched fresh sequence at {}, max |delta| = {d}",
            pos - prompt
        );
    }
}

#[test]
fn gemma2_matches_transformers() {
    check("gemma2");
}

#[test]
fn gemma3_multimodal_checkpoint_matches_transformers() {
    check("gemma3");
}

#[test]
fn mistral3_multimodal_checkpoint_matches_transformers() {
    check("mistral3");
}

#[test]
fn ministral3_with_yarn_and_query_scale_matches_transformers() {
    check("ministral3");
}

#[test]
fn qwen3_moe_matches_transformers() {
    check("qwen3_moe");
}

#[test]
fn gpt_oss_with_mxfp4_experts_matches_transformers() {
    check("gpt_oss");
}

#[test]
fn every_fixture_is_a_supported_type() {
    for name in [
        "gemma2",
        "gemma3",
        "mistral3",
        "ministral3",
        "qwen3_moe",
        "gpt_oss",
    ] {
        let config: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures().join(name).join("config.json")).unwrap(),
        )
        .unwrap();
        let model_type = config["model_type"].as_str().unwrap();
        assert!(SUPPORTED_MODEL_TYPES.contains(&model_type), "{name}");
    }
}
