//! `surgeon bench ppl`: perplexity of a GGUF through `llama-perplexity`, never through a
//! shell. Arguments: `-m <model> -f <text> -c <ctx> [--chunks N] [-t N] [-ngl N]`, paths
//! made absolute (so a path starting with `-` can never be read as an option), numbers
//! rendered by Rust. These flags are stable in llama.cpp since 2023 (`--chunks`, `-ngl`);
//! version-specific tuning goes through the CLI-only `--llama-arg` whitelist below.
//!
//! The delta `ppl_patched − ppl_baseline` is rounded to 4 decimals (what llama.cpp
//! prints) before any comparison: `7.4 − 7.2` is `0.20000000000000018` in f64 and must
//! not exceed a 0.2 threshold. CPU runs with the same text, context and threads are
//! reproducible; GPU offload (`-ngl`) can change the last digits between runs.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::error::{BenchError, Result};
use super::native::NativeGenerator;
use super::ppl_native::{self, WindowPlan};
use super::ppl_parse::{self, PplEstimate};
use super::report::{BenchPplReport, BenchRun, PplBaselineReport, PplDelta, PplTiming, Verdict};
use super::score::Backend;
use super::{builtin, sha256_file, sha256_hex};
use crate::eval::{
    ensure_gguf, is_gguf, last_lines, llama_dir_required, locate_binary, CommandRunner, EvalError,
    StreamControl,
};
use crate::extract::DTypeChoice;
use crate::hardware::HardwareProbe;

const STDERR_TAIL_LINES: usize = 20;

/// `--llama-arg` flags taking a number.
pub const NUMERIC_FLAGS: [&str; 6] = [
    "-b",
    "--batch-size",
    "-ub",
    "--ubatch-size",
    "--ppl-stride",
    "--seed",
];
/// `--llama-arg` flags without a value. Nothing that changes an output or log path.
pub const SWITCH_FLAGS: [&str; 2] = ["--no-mmap", "--mlock"];

#[derive(Debug, Clone, PartialEq)]
pub enum PplBaseline {
    /// Second `llama-perplexity` run on this model, before the patched one.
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
    pub chunks: Option<u32>,
    pub threads: Option<u32>,
    pub n_gpu_layers: u32,
    pub llama_cpp_dir: Option<PathBuf>,
    pub warn_delta: f64,
    pub timeout: Option<Duration>,
    /// Validated by [`validate_llama_args`]; always empty from MCP.
    pub llama_args: Vec<String>,
    pub backend: Backend,
    pub stride: Option<u32>,
}

impl PplRequest {
    fn stride(&self) -> u32 {
        self.stride.unwrap_or((self.ctx / 2).max(1))
    }
}

/// `FLAG=VALUE` or `FLAG` from the whitelists, re-rendered as separate arguments with the
/// number parsed and printed by Rust.
pub fn validate_llama_args(raw: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for arg in raw {
        let (flag, value) = match arg.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (arg.as_str(), None),
        };
        match (
            NUMERIC_FLAGS.contains(&flag),
            SWITCH_FLAGS.contains(&flag),
            value,
        ) {
            (true, _, Some(v)) => {
                let n: u32 = v.trim().parse().map_err(|_| {
                    BenchError::InvalidArgument(tr!(
                        "--llama-arg {arg}: integer expected",
                        "--llama-arg {arg} : entier attendu"
                    ))
                })?;
                out.extend([flag.to_owned(), n.to_string()]);
            }
            (false, true, None) => out.push(flag.to_owned()),
            _ => {
                return Err(BenchError::InvalidArgument(tr!(
                    "--llama-arg {arg} refused: allowed {}=N, {}",
                    "--llama-arg {arg} refusé : autorisés {}=N, {}",
                    NUMERIC_FLAGS.join("=N, "),
                    SWITCH_FLAGS.join(", ")
                )))
            }
        }
    }
    Ok(out)
}

fn absolute_utf8(path: &Path) -> Result<String> {
    let abs = std::path::absolute(path).map_err(|e| BenchError::input(path, e))?;
    abs.to_str().map(str::to_owned).ok_or_else(|| {
        BenchError::input(
            path,
            crate::i18n::pick("non UTF-8 path", "chemin non UTF-8"),
        )
    })
}

/// The exact argument vector of one run.
pub fn build_args(model: &Path, req: &PplRequest) -> Result<Vec<String>> {
    let mut args = vec![
        "-m".to_owned(),
        absolute_utf8(model)?,
        "-f".to_owned(),
        absolute_utf8(&req.text)?,
        "-c".to_owned(),
        req.ctx.to_string(),
    ];
    if let Some(chunks) = req.chunks {
        args.extend(["--chunks".to_owned(), chunks.to_string()]);
    }
    if let Some(threads) = req.threads {
        args.extend(["-t".to_owned(), threads.to_string()]);
    }
    if req.n_gpu_layers > 0 {
        args.extend(["-ngl".to_owned(), req.n_gpu_layers.to_string()]);
    }
    args.extend(req.llama_args.iter().cloned());
    Ok(args)
}

fn validate(req: &PplRequest) -> Result<()> {
    let bad = |m: &str| Err(BenchError::InvalidArgument(m.to_owned()));
    if req.ctx == 0 {
        return bad(crate::i18n::pick(
            "--ctx must be >= 1",
            "--ctx doit être >= 1",
        ));
    }
    if req.chunks == Some(0) || req.threads == Some(0) {
        return bad(crate::i18n::pick(
            "--chunks and --threads must be >= 1",
            "--chunks et --threads doivent être >= 1",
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
    let native = match req.backend {
        Backend::Llama => false,
        Backend::Native => true,
        other => {
            return Err(BenchError::InvalidArgument(tr!(
                "--backend {}: ppl measures with llama or native",
                "--backend {} : ppl mesure avec llama ou native",
                other.label()
            )))
        }
    };
    if native {
        if req.ctx < 2 {
            return bad(crate::i18n::pick(
                "--ctx must be >= 2 with native",
                "--ctx doit être >= 2 en native",
            ));
        }
        if req.stride.is_some_and(|s| s == 0 || s > req.ctx) {
            return bad(crate::i18n::pick(
                "--stride must be between 1 and --ctx",
                "--stride doit être entre 1 et --ctx",
            ));
        }
        if req.n_gpu_layers > 0 || req.threads.is_some() || !req.llama_args.is_empty() {
            return bad(crate::i18n::pick(
                "--n-gpu-layers, --threads and --llama-arg drive llama-perplexity: unused with \
                 native (RAYON_NUM_THREADS sets the threads)",
                "--n-gpu-layers, --threads et --llama-arg pilotent llama-perplexity : \
                 inutilisés en native (RAYON_NUM_THREADS fixe les threads)",
            ));
        }
    } else {
        if req.stride.is_some() {
            return bad(crate::i18n::pick(
                "--stride: native backend only (llama: --llama-arg --ppl-stride=N)",
                "--stride : backend native seulement (llama : --llama-arg --ppl-stride=N)",
            ));
        }
        if builtin::is_builtin(&req.text) {
            return bad(crate::i18n::pick(
                "built-in text (builtin:): native backend only",
                "texte intégré (builtin:) : backend native seulement",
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
        if native && is_gguf(model) {
            return Err(BenchError::input(
                model,
                crate::i18n::pick(
                    "the native backend reads a SafeTensors folder, not a .gguf",
                    "le backend native lit un dossier SafeTensors, pas un .gguf",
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

/// Rounded to the 4 decimals llama.cpp prints.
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

/// One run: progress through `on_chunk(done, total)`; exit code, cancellation and
/// parsing checked in that order.
pub fn run_one(
    runner: &dyn CommandRunner,
    binary: &Path,
    args: &[String],
    control: StreamControl<'_>,
    on_chunk: &mut dyn FnMut(usize, Option<usize>),
) -> Result<PplEstimate> {
    let (mut total, mut done) = (None, 0);
    let output = runner.run_streaming(binary, args, None, control, &mut |line| {
        if let Some(t) = ppl_parse::total_chunks(line) {
            total = Some(t);
        }
        if let Some(d) = ppl_parse::progress(line).filter(|d| *d > done) {
            done = d;
            on_chunk(d, total);
        }
        ControlFlow::Continue(())
    })?;
    if control.cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
        return Err(BenchError::Cancelled);
    }
    let tail = last_lines(&output.stderr, STDERR_TAIL_LINES);
    if output.status_code != 0 {
        return Err(BenchError::ProcessFailed {
            step: "llama-perplexity".into(),
            code: output.status_code,
            stderr_tail: tail,
        });
    }
    ppl_parse::parse_final(&format!("{}\n{}", output.stdout, output.stderr)).map_err(|reason| {
        BenchError::PplParse {
            reason,
            stderr_tail: tail,
        }
    })
}

fn locate_perplexity(dir: Option<&Path>) -> Result<PathBuf> {
    // Renamed from `perplexity` to `llama-perplexity` in mid-2024.
    locate_binary("llama-perplexity", dir)
        .or_else(|_| locate_binary("perplexity", dir))
        .map_err(BenchError::from)
}

fn gguf_error(e: EvalError) -> BenchError {
    match e {
        EvalError::InvalidConfig(m) if m == llama_dir_required() => BenchError::InvalidArgument(m),
        other => BenchError::Conversion(other.to_string()),
    }
}

/// Baseline (if a model) then patched model. llama: a SafeTensors model is converted to a
/// temporary GGUF first and that file is removed on every path. native: each model is loaded
/// in turn, never both at once.
pub fn run(
    req: &PplRequest,
    runner: &dyn CommandRunner,
    probe: &dyn HardwareProbe,
    cancel: &AtomicBool,
    on_chunk: &mut dyn FnMut(usize, Option<usize>),
) -> Result<BenchRun<BenchPplReport>> {
    validate(req)?;
    let builtin_text = builtin::text(&req.text)
        .transpose()
        .map_err(BenchError::InvalidArgument)?;
    let binary = match req.backend {
        Backend::Native => None,
        _ => Some(locate_perplexity(req.llama_cpp_dir.as_deref())?),
    };
    let (text_sha256, native_text) = match (builtin_text, &binary) {
        (Some(text), _) => (sha256_hex(text.as_bytes()), Some(text.to_owned())),
        (None, Some(_)) => (sha256_file(&req.text)?, None),
        (None, None) => {
            let text =
                std::fs::read_to_string(&req.text).map_err(|e| BenchError::input(&req.text, e))?;
            (sha256_hex(text.as_bytes()), Some(text))
        }
    };
    let control = StreamControl {
        timeout: req.timeout,
        cancel: Some(cancel),
    };
    let plan = WindowPlan {
        ctx: req.ctx as usize,
        stride: req.stride() as usize,
        max_windows: req.chunks.map(|c| c as usize),
    };
    let (mut args, mut tokens, mut load_warnings) = (Vec::new(), None, Vec::new());
    let mut measure = |model: &Path, tag: &str| -> Result<(PplEstimate, u64)> {
        let started = Instant::now();
        let estimate = match (&binary, &native_text) {
            (Some(binary), _) => {
                let gguf = ensure_gguf(model, req.llama_cpp_dir.as_deref(), tag, runner)
                    .map_err(gguf_error)?;
                args = build_args(gguf.path(), req)?;
                run_one(runner, binary, &args, control, on_chunk)?
            }
            (None, text) => {
                let generator = NativeGenerator::load(
                    model,
                    DTypeChoice::Auto,
                    probe,
                    Arc::new(AtomicBool::new(false)),
                )?;
                load_warnings.extend(generator.warnings().iter().cloned());
                let deadline = req.timeout.map(|t| started + t);
                let text = text.as_deref().unwrap_or_default();
                let measured =
                    ppl_native::measure(&generator, text, plan, deadline, cancel, on_chunk)?;
                tokens = Some(measured.scored as u64);
                measured.estimate
            }
        };
        Ok((estimate, started.elapsed().as_millis() as u64))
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
            let (estimate, ms) = measure(model, "bench-ppl-base")?;
            (Some((estimate, Some(model.clone()))), Some(ms))
        }
    };
    let (patched, patched_ms) = measure(&req.model, "bench-ppl")?;
    let delta = baseline
        .as_ref()
        .map(|(b, _)| delta(patched, *b, req.warn_delta));
    let mut warnings = load_warnings;
    warnings.dedup();
    if req.n_gpu_layers > 0 {
        warnings.push(
            crate::i18n::pick("-ngl > 0: GPU computation can change the last digits from one run to the next", "-ngl > 0 : le calcul GPU peut faire varier les derniers chiffres d'un run à l'autre")
                .into(),
        );
    }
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
        threads: req.threads,
        n_gpu_layers: req.n_gpu_layers,
        backend: req.backend,
        stride: (req.backend == Backend::Native).then(|| req.stride()),
        tokens,
        binary,
        args,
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
    fn native_and_llama_options_do_not_mix() {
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
            threads: None,
            n_gpu_layers: 0,
            llama_cpp_dir: None,
            warn_delta: 0.2,
            timeout: None,
            llama_args: vec![],
            backend: Backend::Native,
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
                n_gpu_layers: 1,
                ..base.clone()
            },
            PplRequest {
                threads: Some(2),
                ..base.clone()
            },
            PplRequest {
                llama_args: vec!["--no-mmap".into()],
                ..base.clone()
            },
            PplRequest {
                backend: Backend::LlamaServer,
                ..base.clone()
            },
            PplRequest {
                backend: Backend::Llama,
                stride: Some(4),
                ..base.clone()
            },
            PplRequest {
                backend: Backend::Llama,
                ..builtin.clone()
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

    #[test]
    fn llama_args_whitelist() {
        let ok = validate_llama_args(&["--batch-size=512".into(), "--no-mmap".into()]).unwrap();
        assert_eq!(ok, ["--batch-size", "512", "--no-mmap"]);
        for bad in [
            "--log-file=x.txt",
            "-o=out",
            "--batch-size=12abc",
            "--batch-size",
            "--no-mmap=1",
            "--kl-divergence-base=f",
            "-m=other.gguf",
        ] {
            assert!(validate_llama_args(&[bad.into()]).is_err(), "{bad}");
        }
    }

    #[test]
    fn arguments_are_structured_and_absolute() {
        let req = PplRequest {
            model: "-evil.gguf".into(),
            text: "-text.txt".into(),
            baseline: None,
            ctx: 256,
            chunks: Some(4),
            threads: Some(2),
            n_gpu_layers: 0,
            llama_cpp_dir: None,
            warn_delta: 0.2,
            timeout: None,
            llama_args: vec!["--seed".into(), "7".into()],
            backend: Backend::Llama,
            stride: None,
        };
        let args = build_args(Path::new("-evil.gguf"), &req).unwrap();
        assert_eq!(args[0], "-m");
        assert!(Path::new(&args[1]).is_absolute() && !args[1].starts_with('-'));
        assert!(Path::new(&args[3]).is_absolute() && !args[3].starts_with('-'));
        assert_eq!(
            &args[4..],
            ["-c", "256", "--chunks", "4", "-t", "2", "--seed", "7"]
        );
        let gpu = PplRequest {
            n_gpu_layers: 99,
            chunks: None,
            threads: None,
            llama_args: vec![],
            ..req
        };
        assert_eq!(
            &build_args(Path::new("m.gguf"), &gpu).unwrap()[4..],
            ["-c", "256", "-ngl", "99"]
        );
    }
}
