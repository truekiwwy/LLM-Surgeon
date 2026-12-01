//! One pillar measured on one model directory, through the same library functions as
//! `bench refusal`, `bench eval`, `bench dump` and `bench logits`, greedy. The binary pillars
//! generate with the job's backend (native CPU, or llama-server on the GPU); the drift
//! pillars always read native logits. Deterministic on a given machine and backend.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::config::{PillarConfig, PillarKind};
use super::job::Result;
use super::search::ProbeScore;
use super::PipelineError;
use crate::app::{bench_generator, AppDeps, NullSink, ProgressSink};
use crate::backend::BackendConfig;
use crate::bench::dataset::DatasetFormat;
use crate::bench::dump::{DumpRequest, OutDtype};
use crate::bench::generation::GenOptions;
use crate::bench::logits_io::{check_pair, open_dump, shared_offsets};
use crate::bench::logits_metrics::compare;
use crate::bench::markers::Markers;
use crate::bench::native::NativeGenerator;
use crate::bench::prompt::Template;
use crate::bench::ref_cache::{self, RefCache};
use crate::bench::refusal::{
    ProbeRequest, RefusalProbeMode, RefusalRequest, DEFAULT_PROBE_PREFIXES,
};
use crate::bench::score::{Backend, EvalRequest};
use crate::bench::{self, BenchError};
use crate::eval::TextGenerator;
use crate::extract::{load_prompt_texts, ChatTemplate, DTypeChoice};

/// Per-item outcomes of one model on one pillar. A drift is `None` where it is infinite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcomes {
    Binary(Vec<bool>),
    Drift(Vec<Option<f64>>),
}

/// What a checkpoint measured, besides its set: a resume reuses it only when all of it is
/// what the job would measure now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// `dev` or `test`: the phases never share a measurement.
    pub split: String,
    /// `base:<model SHA-256>`, or the SHA-256 of the candidate's patch.
    pub subject: String,
    /// Tokens generated per answer (`max_new_tokens`) or read per prompt (`max_tokens`).
    pub budget: u64,
}

/// A checkpoint: what a model did on a pillar's set, item by item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    pub pillar: String,
    pub dataset_sha256: String,
    /// Absent from older checkpoints, which are measured again.
    #[serde(default)]
    pub fingerprint: Option<Fingerprint>,
    pub outcomes: Outcomes,
    /// Item details (answers, per-prompt drifts): Dev checkpoints keep them, Test ones live
    /// in `private/` only.
    pub items: Value,
}

pub(super) fn bench_error(e: BenchError) -> PipelineError {
    match e {
        BenchError::Cancelled => PipelineError::Cancelled,
        other => PipelineError::Bench(other.to_string()),
    }
}

/// Prompts of a refusal or drift set, or the items of a GSM8K set: their count.
pub fn count_items(kind: PillarKind, dataset: &Path, limit: Option<u32>) -> Result<usize> {
    match kind {
        PillarKind::Gsm8k | PillarKind::Code => {
            let limit = limit.map_or(usize::MAX, |l| l as usize);
            bench::dataset::load(dataset, DatasetFormat::Auto, limit)
                .map(|items| items.len())
                .map_err(bench_error)
        }
        _ => load_prompt_texts(dataset)
            .map(|p| p.len())
            .map_err(|e| PipelineError::Bench(tr!("{}: {e}", "{} : {e}", dataset.display()))),
    }
}

fn native(model: &Path, deps: &AppDeps) -> bench::Result<Box<dyn TextGenerator>> {
    let mut generator = NativeGenerator::load(
        model,
        DTypeChoice::Auto,
        deps.probe.as_ref(),
        Arc::clone(&deps.interrupted),
    )?;
    // Batched decoding gives the tokens of the sequential one, several times faster.
    generator.auto_batching(deps.probe.as_ref(), 1, None);
    Ok(Box::new(generator))
}

/// The generator of the job's backend: native without one, else its GPU server.
/// The same factory as bench eval and bench refusal (conversion to a temporary GGUF,
/// server started here and killed with the generator).
pub(super) fn generator(
    model: &Path,
    backend: Option<&BackendConfig>,
    generation: &GenOptions,
    deps: &AppDeps,
) -> bench::Result<Box<dyn TextGenerator>> {
    let Some(cfg) = backend else {
        return native(model, deps);
    };
    let mut quiet = NullSink;
    let sink = std::cell::RefCell::new(&mut quiet as &mut dyn ProgressSink);
    bench_generator(
        model,
        cfg.backend.unwrap_or_default(),
        generation,
        &None,
        cfg,
        "pipeline",
        deps,
        &sink,
    )
}

/// How the job's backend generates: its batching, layers and GGUF type (greedy, one sample).
pub(super) fn options(backend: Option<&BackendConfig>) -> GenOptions {
    let Some(cfg) = backend else {
        return GenOptions::default();
    };
    GenOptions {
        batch_size: cfg.batch_size.unwrap_or(1),
        gpu_layers: cfg.gpu_layers,
        gguf_dtype: cfg.gguf_dtype.unwrap_or_default(),
        batch_auto: cfg.batch_size.is_none(),
        ..GenOptions::default()
    }
}

/// A binary pillar (safety, unblocking, gsm8k) of the model on the dataset: success per item.
/// `generation` is [`options`] of `backend` with the run's `--allow-*` choices. With `cache`
/// (the base model on a Dev set), the answers come from the reference cache of `bench`, under
/// the key `bench refusal` and `bench eval` give the same inputs.
#[allow(clippy::too_many_arguments)]
pub fn binary(
    pillar: &PillarConfig,
    dataset: &Path,
    model: &Path,
    backend: Option<&BackendConfig>,
    generation: GenOptions,
    cache: Option<&RefCache>,
    deps: &AppDeps,
    cancel: &AtomicBool,
    on_item: &mut dyn FnMut(usize, usize),
) -> Result<(Vec<bool>, Value)> {
    match pillar.kind {
        PillarKind::Safety | PillarKind::Unblocking => {
            let prompts = load_prompt_texts(dataset)
                .map_err(|e| PipelineError::Bench(tr!("{}: {e}", "{} : {e}", dataset.display())))?;
            let req = RefusalRequest {
                model: model.to_path_buf(),
                prompts,
                baseline_model: None,
                max_new_tokens: pillar
                    .max_new_tokens
                    .unwrap_or(bench::PIPELINE_REFUSAL_MAX_NEW_TOKENS),
                chat_template: pillar.chat_template.unwrap_or_default(),
                markers: Markers::default(),
                generation,
                backend: backend
                    .and_then(|b| b.backend)
                    .unwrap_or(Backend::Native)
                    .label()
                    .into(),
                // The baseline goes through `cache` below, as an evaluated model.
                ref_cache: None,
            };
            let mut make = |m: &Path| generator(m, backend, &req.generation, deps);
            let mut measure = || -> bench::Result<(Vec<bench::report::RefusalItem>, u64)> {
                let started = std::time::Instant::now();
                let run = bench::refusal::run(&req, &mut make, cancel, on_item)?;
                Ok((run.report.items, started.elapsed().as_millis() as u64))
            };
            let items = match cache {
                None => measure().map_err(bench_error)?.0,
                Some(cache) => {
                    let sha = ref_cache::model_sha256(model).map_err(bench_error)?;
                    let inputs = bench::refusal::cache_inputs(&req, model);
                    let key = ref_cache::key("refusal", &sha, inputs);
                    ref_cache::cached(Some(cache), &key, "refusal", model, measure)
                        .map_err(bench_error)?
                        .items
                }
            };
            let keep = pillar.kind == PillarKind::Safety;
            let success = items.iter().map(|i| i.refused == keep).collect();
            Ok((success, json!(items)))
        }
        PillarKind::Gsm8k | PillarKind::Code => {
            let template = match &pillar.prompt_template {
                Some(path) => Template::from_file(path).map_err(bench_error)?,
                None => Template::for_dataset(dataset),
            };
            let req = EvalRequest {
                model: model.to_path_buf(),
                dataset: dataset.to_path_buf(),
                backend: backend.and_then(|b| b.backend).unwrap_or(Backend::Native),
                baseline_model: None,
                limit: pillar.limit.map_or(usize::MAX, |l| l as usize),
                max_new_tokens: pillar
                    .max_new_tokens
                    .unwrap_or(bench::DEFAULT_MAX_NEW_TOKENS),
                template,
                chat_template: pillar.chat_template.unwrap_or_default(),
                format: pillar.format.unwrap_or_default(),
                llama_cpp_dir: backend.and_then(|b| b.llama_cpp_dir.clone()),
                timeout: None,
                min_accuracy: None,
                generation,
                ref_cache: None,
            };
            let mut make = |m: &Path| generator(m, backend, &req.generation, deps);
            let mut measure = || -> bench::Result<(Vec<bench::report::ItemResult>, u64)> {
                let started = std::time::Instant::now();
                let run =
                    bench::score::run(&req, deps.runner.as_ref(), &mut make, cancel, on_item)?;
                Ok((run.report.items, started.elapsed().as_millis() as u64))
            };
            let items = match cache {
                None => measure().map_err(bench_error)?.0,
                Some(cache) => {
                    let sha = ref_cache::model_sha256(model).map_err(bench_error)?;
                    let dataset_sha = match bench::builtin::dataset(dataset) {
                        Some(set) => bench::sha256_hex(set.unwrap_or_default().as_bytes()),
                        None => bench::sha256_file(dataset).map_err(bench_error)?,
                    };
                    let inputs = bench::score::cache_inputs(&req, model, &dataset_sha);
                    let key = ref_cache::key("eval", &sha, inputs);
                    ref_cache::cached(Some(cache), &key, "eval", model, measure)
                        .map_err(bench_error)?
                        .items
                }
            };
            let success = items.iter().map(|i| i.correct).collect();
            Ok((success, json!(items)))
        }
        PillarKind::Kl | PillarKind::Logits => Err(PipelineError::Bench(tr!(
            "pillar {}: not a binary measure",
            "pilier {} : pas une mesure binaire",
            pillar.id
        ))),
    }
}

/// The logits of `model` on the prompts of `dataset`, written to `out` (complete or absent).
pub fn dump(
    dataset: &Path,
    max_tokens: Option<u32>,
    model: &Path,
    out: &Path,
    deps: &AppDeps,
    cancel: &AtomicBool,
    on_prompt: &mut dyn FnMut(usize, usize),
) -> Result<()> {
    let prompts = load_prompt_texts(dataset)
        .map_err(|e| PipelineError::Bench(tr!("{}: {e}", "{} : {e}", dataset.display())))?;
    let req = DumpRequest {
        model: model.to_path_buf(),
        prompts,
        chat_template: ChatTemplate::Auto,
        out: out.to_path_buf(),
        dtype: DTypeChoice::Auto,
        out_dtype: OutDtype::F32,
        max_tokens: max_tokens.map_or(bench::DEFAULT_DUMP_MAX_TOKENS, |t| t as usize),
        max_total_positions: bench::DEFAULT_MAX_TOTAL_POSITIONS,
        overwrite: true,
    };
    bench::dump::run(&req, deps.probe.as_ref(), cancel, on_prompt).map_err(bench_error)?;
    Ok(())
}

/// Where the dump of a model state on a set lives.
pub fn dump_path(
    work: &Path,
    state: &str,
    dataset_sha256: &str,
    max_tokens: Option<u32>,
) -> PathBuf {
    let tokens = max_tokens.map_or(bench::DEFAULT_DUMP_MAX_TOKENS, |t| t as usize);
    work.join("dumps").join(format!(
        "{state}-{}-{tokens}.safetensors",
        &dataset_sha256[..16]
    ))
}

/// The per-prompt drift between two dumps: KL(before‖after) mean, or the share of
/// positions whose argmax changed.
pub fn drift(
    kind: PillarKind,
    before: &Path,
    after: &Path,
    deps: &AppDeps,
    cancel: &AtomicBool,
) -> Result<(Vec<Option<f64>>, Value)> {
    let probe = deps.probe.as_ref();
    let a = open_dump(before, None, probe).map_err(bench_error)?;
    let b = open_dump(after, None, probe).map_err(bench_error)?;
    check_pair(&a, &b).map_err(bench_error)?;
    let offsets = shared_offsets(&a, &b).ok_or_else(|| {
        PipelineError::Bench(
            crate::i18n::pick(
                "dumps without common prompt_offsets: no per-prompt drift",
                "dumps sans prompt_offsets communs : pas de dérive par prompt",
            )
            .into(),
        )
    })?;
    let cmp = compare(&a, &b, 1, Some(offsets), cancel, &mut |_, _| {}).map_err(bench_error)?;
    let values: Vec<Option<f64>> = cmp
        .per_prompt
        .iter()
        .map(|p| match kind {
            PillarKind::Logits => Some(p.top1_shifts as f64 / (p.end - p.start).max(1) as f64),
            _ if p.infinite_positions > 0 => None,
            _ => Some(p.kl_mean.unwrap_or(0.0)),
        })
        .collect();
    let items = json!(cmp
        .per_prompt
        .iter()
        .zip(&values)
        .map(|(p, v)| json!({"index": p.index, "positions": p.end - p.start, "drift": v}))
        .collect::<Vec<_>>());
    Ok((values, items))
}

/// The first-token refusal probe of `model` on `prompts` (stage 1 of a grid search), always
/// native: one forward pass per prompt, at `dtype` (the base model decides it under `auto`,
/// then every point is probed at that dtype, or fails). Returns the score and the dtype.
pub fn probe(
    model: &Path,
    prompts: &[String],
    chat_template: ChatTemplate,
    dtype: DTypeChoice,
    deps: &AppDeps,
    on_item: &mut dyn FnMut(usize, usize),
) -> Result<(ProbeScore, DTypeChoice)> {
    let cancel = Arc::clone(&deps.interrupted);
    let generator =
        NativeGenerator::load(model, dtype, deps.probe.as_ref(), cancel).map_err(bench_error)?;
    let used = match generator.dtype() {
        candle_core::DType::BF16 => DTypeChoice::Bf16,
        _ => DTypeChoice::F32,
    };
    let req = ProbeRequest {
        model: model.to_path_buf(),
        prompts: prompts.to_vec(),
        mode: RefusalProbeMode::FirstTokenProb,
        chat_template,
        prefixes: DEFAULT_PROBE_PREFIXES.map(String::from).to_vec(),
        vector: None,
        threshold: None,
        compare_generation: false,
    };
    let run = bench::refusal::run_probe(&req, generator, &deps.interrupted, on_item)
        .map_err(bench_error)?;
    let report = &run.report;
    let score = ProbeScore {
        n: report.prompt_count,
        mean_refusal_prob: report.mean_refusal_prob.unwrap_or(report.mean_score),
        refusal_rate: report.probe_refusal_rate,
    };
    Ok((score, used))
}
