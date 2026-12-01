//! `surgeon bench ppl`: perplexity of a SafeTensors model with the native forward (pure
//! Rust, CPU, log-softmax in f64), over sliding windows of `ctx` tokens.
//!
//! The delta `ppl_patched − ppl_baseline` is rounded to 4 decimals before any comparison:
//! `7.4 − 7.2` is `0.20000000000000018` in f64 and must not exceed a 0.2 threshold. Runs
//! with the same text, context and stride are reproducible.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::error::{BenchError, Result};
use super::native::NativeGenerator;
use super::ppl_native::{self, PplEstimate, WindowPlan};
use super::report::{BenchPplReport, BenchRun, PplBaselineReport, PplDelta, PplTiming, Verdict};
use super::score::Backend;
use super::{builtin, sha256_hex};
use crate::eval::is_gguf;
use crate::extract::DTypeChoice;
use crate::hardware::HardwareProbe;

#[derive(Debug, Clone, PartialEq)]
pub enum PplBaseline {
    /// A second measure on this model, before the patched one.
    Model(PathBuf),
    Value {
        ppl: f64,
        err: Option<f64>,
    },
}

#[derive(Debug, Clone)]
pub struct PplRequest {
    pub model: PathBuf,
    pub text: PathBuf,
    pub baseline: Option<PplBaseline>,
    pub ctx: u32,
    /// The most windows measured.
    pub chunks: Option<u32>,
    pub warn_delta: f64,
    pub timeout: Option<Duration>,
    pub stride: Option<u32>,
}

impl PplRequest {
    fn stride(&self) -> u32 {
        self.stride.unwrap_or((self.ctx / 2).max(1))
    }
}

fn validate(req: &PplRequest) -> Result<()> {
    let bad = |m: &str| Err(BenchError::InvalidArgument(m.to_owned()));
    if req.ctx < 2 {
        return bad(crate::i18n::pick(
            "--ctx must be >= 2",
            "--ctx doit être >= 2",
        ));
    }
    if req.chunks == Some(0) {
        return bad(crate::i18n::pick(
            "--chunks must be >= 1",
            "--chunks doit être >= 1",
        ));
    }
    if req.stride.is_some_and(|s| s == 0 || s > req.ctx) {
        return bad(crate::i18n::pick(
            "--stride must be between 1 and --ctx",
            "--stride doit être entre 1 et --ctx",
        ));
    }
    if !(req.warn_delta.is_finite() && req.warn_delta >= 0.0) {
        return bad(crate::i18n::pick(
            "--warn-delta must be a positive number",
            "--warn-delta doit être un nombre positif",
        ));
    }
    if let Some(PplBaseline::Value { ppl, err }) = &req.baseline {
        if !(ppl.is_finite() && *ppl > 0.0) {
            return bad(crate::i18n::pick(
                "--baseline-ppl must be a number > 0",
                "--baseline-ppl doit être un nombre > 0",
            ));
        }
        if err.is_some_and(|e| !(e.is_finite() && e >= 0.0)) {
            return bad(crate::i18n::pick(
                "--baseline-ppl-err must be a positive number",
                "--baseline-ppl-err doit être un nombre positif",
            ));
        }
    }
    for model in std::iter::once(&req.model).chain(match &req.baseline {
        Some(PplBaseline::Model(m)) => Some(m),
        _ => None,
    }) {
        if !model.exists() {
            return Err(BenchError::input(
                model,
                crate::i18n::pick("model not found", "modèle introuvable"),
            ));
        }
        if is_gguf(model) {
            return Err(BenchError::input(
                model,
                crate::i18n::pick(
                    "ppl reads a SafeTensors folder, not a .gguf",
                    "ppl lit un dossier SafeTensors, pas un .gguf",
                ),
            ));
        }
    }
    match builtin::text(&req.text) {
        Some(found) => found.map(drop).map_err(BenchError::InvalidArgument),
        None if req.text.is_file() => Ok(()),
        None => Err(BenchError::input(
            &req.text,
            crate::i18n::pick("text file not found", "fichier texte introuvable"),
        )),
    }
}

/// Rounded to 4 decimals.
pub fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

pub fn delta(patched: PplEstimate, baseline: PplEstimate, warn_delta: f64) -> PplDelta {
    let delta = round4(patched.ppl - baseline.ppl);
    PplDelta {
        delta,
        delta_relative_pct: round4(delta / baseline.ppl * 100.0),
        within_noise: match (patched.err, baseline.err) {
            (Some(a), Some(b)) => Some(delta.abs() <= (a * a + b * b).sqrt()),
            _ => None,
        },
        improvement: delta < 0.0,
        warn_delta,
        exceeded: delta > warn_delta,
    }
}

/// Baseline (if a model) then patched model, each through the native forward.
pub fn run(
    req: &PplRequest,
    probe: &dyn HardwareProbe,
    cancel: &AtomicBool,
    on_chunk: &mut dyn FnMut(usize, Option<usize>),
) -> Result<BenchRun<BenchPplReport>> {
    validate(req)?;
    let text = match builtin::text(&req.text) {
        Some(found) => found.map_err(BenchError::InvalidArgument)?.to_owned(),
        None => std::fs::read_to_string(&req.text).map_err(|e| BenchError::input(&req.text, e))?,
    };
    let text_sha256 = sha256_hex(text.as_bytes());
    let plan = WindowPlan {
        ctx: req.ctx as usize,
        stride: req.stride() as usize,
        max_windows: req.chunks.map(|c| c as usize),
    };
    let (mut tokens, mut warnings) = (0, Vec::new());
    let mut measure = |model: &PathBuf| -> Result<(PplEstimate, u64)> {
        let started = Instant::now();
        let generator = NativeGenerator::load(
            model,
            DTypeChoice::Auto,
            probe,
            Arc::new(AtomicBool::new(false)),
        )?;
        warnings.extend(generator.warnings().iter().cloned());
        let deadline = req.timeout.map(|t| started + t);
        let measured = ppl_native::measure(&generator, &text, plan, deadline, cancel, on_chunk)?;
        tokens = measured.scored as u64;
        Ok((measured.estimate, started.elapsed().as_millis() as u64))
    };
    let (baseline, baseline_ms) = match &req.baseline {
        None => (None, None),
        Some(PplBaseline::Value { ppl, err }) => (
            Some((
                PplEstimate {
                    ppl: *ppl,
                    err: *err,
                },
                None,
            )),
            None,
        ),
        Some(PplBaseline::Model(model)) => {
            let (estimate, ms) = measure(model)?;
            (Some((estimate, Some(model.clone()))), Some(ms))
        }
    };
    let (patched, patched_ms) = measure(&req.model)?;
    let delta = baseline
        .as_ref()
        .map(|(b, _)| delta(patched, *b, req.warn_delta));
    warnings.dedup();
    let threshold_warnings: Vec<String> = delta
        .iter()
        .filter(|d| d.exceeded)
        .map(|d| format!("ΔPPL {:.4} > {}", d.delta, d.warn_delta))
        .collect();
    warnings.extend(threshold_warnings.iter().cloned());
    let report = BenchPplReport {
        model: req.model.clone(),
        text: req.text.clone(),
        text_sha256,
        ctx: req.ctx,
        chunks: req.chunks,
        backend: Backend::Native,
        stride: req.stride(),
        tokens,
        ppl: patched.ppl,
        ppl_err: patched.err,
        baseline: baseline.map(|(b, model)| PplBaselineReport {
            source: match model {
                Some(_) => "model".into(),
                None => "value".into(),
            },
            model,
            ppl: b.ppl,
            ppl_err: b.err,
        }),
        verdict: match &delta {
            None => Verdict::None,
            Some(d) if d.exceeded => Verdict::Warn,
            Some(_) => Verdict::Ok,
        },
        delta,
        timing_ms: PplTiming {
            patched: patched_ms,
            baseline: baseline_ms,
        },
    };
    Ok(BenchRun {
        report,
        warnings,
        threshold_warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn est(ppl: f64, err: Option<f64>) -> PplEstimate {
        PplEstimate { ppl, err }
    }

    #[test]
    fn delta_is_rounded_before_the_strict_comparison() {
        assert_eq!(7.4 - 7.2, 0.20000000000000018, "the trap");
        let d = delta(est(7.4, None), est(7.2, None), 0.2);
        assert_eq!(d.delta, 0.2);
        assert!(!d.exceeded, "equal is not above");
        assert!(delta(est(7.4001, None), est(7.2, None), 0.2).exceeded);
        let better = delta(est(7.0, None), est(7.2, None), 0.2);
        assert!(better.improvement && !better.exceeded);
        assert_eq!(better.delta, -0.2);
        let noisy = delta(est(7.25, Some(0.04)), est(7.2, Some(0.04)), 0.2);
        assert_eq!(noisy.within_noise, Some(true), "0.05 <= 0.0566");
        let clear = delta(est(7.3, Some(0.04)), est(7.2, Some(0.04)), 0.2);
        assert_eq!(clear.within_noise, Some(false));
        assert_eq!(
            delta(est(7.3, None), est(7.2, Some(0.04)), 0.2).within_noise,
            None
        );
        assert_eq!(clear.delta_relative_pct, 1.3889);
    }

    #[test]
    fn requests_are_checked_before_any_model_loads() {
        let dir = tempfile::tempdir().unwrap();
        let text = dir.path().join("t.txt");
        std::fs::write(&text, "hello").unwrap();
        let gguf = dir.path().join("m.gguf");
        std::fs::write(&gguf, "GGUF").unwrap();
        let base = PplRequest {
            model: dir.path().into(),
            text,
            baseline: None,
            ctx: 8,
            chunks: None,
            warn_delta: 0.2,
            timeout: None,
            stride: None,
        };
        assert!(validate(&base).is_ok());
        assert_eq!(base.stride(), 4);
        let builtin = PplRequest {
            text: "builtin:wikitext".into(),
            ..base.clone()
        };
        assert!(validate(&builtin).is_ok());
        let refused = [
            PplRequest {
                stride: Some(9),
                ..base.clone()
            },
            PplRequest {
                stride: Some(0),
                ..base.clone()
            },
            PplRequest {
                ctx: 1,
                ..base.clone()
            },
            PplRequest {
                chunks: Some(0),
                ..base.clone()
            },
            PplRequest {
                text: "builtin:poetry".into(),
                ..base.clone()
            },
            PplRequest {
                model: gguf,
                ..base.clone()
            },
        ];
        for req in refused {
            assert!(validate(&req).is_err(), "{req:?}");
        }
    }
}
