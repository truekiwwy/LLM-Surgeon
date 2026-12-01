use std::ffi::OsString;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Serialize;

use super::error::{EvalError, Result};
use super::sampling::SamplingParams;

pub trait TextGenerator {
    /// Streams the output through `on_chunk`; returning `Break` stops the generation.
    fn generate(
        &mut self,
        prompt: &str,
        max_new_tokens: u32,
        on_chunk: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenerationOutcome>;

    /// Sets the decoding (greedy and seeded by default; call once, before the first
    /// `generate`). Returns false when the generator has no sampling to configure (mocks,
    /// scripts).
    fn configure(&mut self, _decoding: &Decoding) -> bool {
        false
    }

    /// One job: [`Self::generate`] by default. A generator that samples overrides it to
    /// draw from the job's own stream (`sequence_id`).
    fn generate_job(
        &mut self,
        job: &GenJob,
        max_new_tokens: u32,
        on_chunk: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<GenerationOutcome> {
        self.generate(&job.prompt, max_new_tokens, on_chunk)
    }

    /// Several jobs, one result each in their order; the default runs them one by one
    /// through [`Self::generate_job`]. `on_chunk(i, text)` streams job `i` (`Break` stops
    /// that job); `on_done(i)` follows its end. A raised `cancel` stops at the next job:
    /// the results so far are returned, fewer than the jobs. A job's error other than a
    /// timeout ends the run after it (the outer error is for what fails the whole run).
    fn generate_many(
        &mut self,
        jobs: &[GenJob],
        max_new_tokens: u32,
        cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(usize, &str) -> ControlFlow<()>,
        on_done: &mut dyn FnMut(usize),
    ) -> Result<Vec<Result<GenerationOutcome>>> {
        generate_one_by_one(self, jobs, max_new_tokens, cancel, on_chunk, on_done)
    }

    /// Restricts the output to a GBNF grammar (call once, before the first `generate`).
    /// Returns false when the generator cannot constrain its output: the caller must then
    /// parse free text.
    fn constrain(&mut self, _gbnf: &str) -> bool {
        false
    }
}

/// The default [`TextGenerator::generate_many`]: each job through `generate_job`, in order.
pub fn generate_one_by_one<G: TextGenerator + ?Sized>(
    generator: &mut G,
    jobs: &[GenJob],
    max_new_tokens: u32,
    cancel: &AtomicBool,
    on_chunk: &mut dyn FnMut(usize, &str) -> ControlFlow<()>,
    on_done: &mut dyn FnMut(usize),
) -> Result<Vec<Result<GenerationOutcome>>> {
    let mut outcomes = Vec::with_capacity(jobs.len());
    for (i, job) in jobs.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let outcome = generator.generate_job(job, max_new_tokens, &mut |chunk| match cancel
            .load(Ordering::SeqCst)
        {
            true => ControlFlow::Break(()),
            false => on_chunk(i, chunk),
        });
        let fatal = matches!(outcome, Err(ref e) if !matches!(e, EvalError::Timeout { .. }));
        outcomes.push(outcome);
        // A failed job is not done: progress stops at the last one that ended.
        if fatal {
            break;
        }
        on_done(i);
    }
    Ok(outcomes)
}

/// One generation of [`TextGenerator::generate_many`]: the prompt and the id of its random
/// stream, `(prompt index << 32) | sample index` in the benches, so that a sample keeps its
/// stream whatever the batch, the order or the number of samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenJob {
    pub prompt: String,
    pub sequence_id: u64,
}

impl GenJob {
    pub fn id(prompt: usize, sample: usize) -> u64 {
        ((prompt as u64) << 32) | sample as u64
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GenerationOutcome {
    pub text: String,
    pub stopped_early: bool,
    /// The token budget ran out before an end of sequence.
    pub truncated: bool,
    pub duration_ms: u128,
}

/// Decoding requested by the benches, passed as structured flags. `sampling` at its
/// default (temperature 0) is the historical greedy, seeded decoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decoding {
    pub seed: u32,
    /// Per generation; `None` keeps the generator's own timeout.
    pub timeout: Option<Duration>,
    pub sampling: SamplingParams,
}

impl Decoding {
    /// Greedy and seeded, as the benches always ran.
    pub fn greedy(seed: u32, timeout: Option<Duration>) -> Self {
        Self {
            seed,
            timeout,
            sampling: SamplingParams::default(),
        }
    }
}

/// Tries every name in every folder of `dirs`, then on `path_var`, in order.
pub(crate) fn find_binary(
    names: &[&str],
    dirs: &[PathBuf],
    path_var: Option<OsString>,
) -> Option<PathBuf> {
    let path_dirs: Vec<PathBuf> = path_var
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    names.iter().find_map(|name| {
        let file_names = executable_names(name);
        dirs.iter()
            .chain(&path_dirs)
            .flat_map(|dir| file_names.iter().map(move |f| dir.join(f)))
            .find(|candidate| candidate.is_file())
    })
}

fn executable_names(name: &str) -> Vec<String> {
    let suffix = std::env::consts::EXE_SUFFIX;
    if suffix.is_empty() || name.ends_with(suffix) {
        vec![name.to_owned()]
    } else {
        vec![name.to_owned(), format!("{name}{suffix}")]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_binary_order_and_absence() {
        let dir = tempfile::tempdir().unwrap();
        let exe = format!("engine{}", std::env::consts::EXE_SUFFIX);
        std::fs::write(dir.path().join(&exe), "").unwrap();
        let dirs = [dir.path().to_path_buf()];
        assert_eq!(
            find_binary(&["engine"], &dirs, None),
            Some(dir.path().join(&exe))
        );

        let on_path = tempfile::tempdir().unwrap();
        std::fs::write(on_path.path().join(&exe), "").unwrap();
        let path_var = Some(on_path.path().as_os_str().to_owned());
        assert_eq!(
            find_binary(&["engine"], &[], path_var.clone()),
            Some(on_path.path().join(&exe))
        );
        assert_eq!(
            find_binary(&["engine"], &dirs, path_var),
            Some(dir.path().join(&exe)),
            "a given folder wins over PATH"
        );
        assert_eq!(find_binary(&["absent"], &dirs, None), None);
    }
}
