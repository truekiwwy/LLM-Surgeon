//! Fast non-regression check of a patched model (`surgeon eval`), the generation interface
//! the benches share, the local and remote inference servers, and the pure Rust SafeTensors
//! to GGUF writer.
//!
//! Graph (graphify):
//!
//! ```text
//! modules:  error <- every module
//!           loop_detector -> mod (truncate_chars)
//!           command (ChildGuard, spawn_error, last_lines) <- server
//!           generator (TextGenerator, find_binary) <- runner, server, backend
//!           prompts -> error
//!           runner -> generator (TextGenerator), loop_detector, prompts, error
//!           server -> http, sampling (mistral.rs, hipfire, OpenAI-compatible servers)
//!           safetensors_gguf (pure Rust conversion and quantization, no python)
//! run_eval -> LoopDetector::reset -> TextGenerator::generate -> on_chunk
//!          -> LoopDetector::push -> step -> check_marker | check_period | feed_word | feed_line
//!          -> ControlFlow::Break on Loop -> check_expectations -> verdict
//! ```

pub(crate) mod command;
mod error;
mod generator;
pub(crate) mod http;
mod loop_detector;
mod prompts;
mod runner;
mod safetensors_gguf;
pub mod sampling;
pub mod server;

/// Tokens generated per prompt by `surgeon eval`, on the CLI and over MCP.
pub const DEFAULT_MAX_NEW_TOKENS: u32 = 256;

pub use error::{EvalError, Result};
pub(crate) use generator::find_binary;
pub use generator::{generate_one_by_one, Decoding, GenJob, GenerationOutcome, TextGenerator};
pub use loop_detector::{LoopDetector, LoopDetectorConfig, LoopReason, LoopVerdict};
pub use prompts::{load_prompts, EvalPrompt};
pub use runner::{run_eval, EvalConfig, EvalReport, EvalVerdict, PromptResult, PromptStatus};
pub use safetensors_gguf::{quantize_safetensors, GgufQuant};

/// Longest prefix of at most `max_chars` characters; never splits a multi-byte character.
pub(crate) fn truncate_chars(s: &str, max_chars: usize) -> &str {
    s.char_indices().nth(max_chars).map_or(s, |(i, _)| &s[..i])
}

pub fn is_gguf(path: &std::path::Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// The SafeTensors directory of a model: itself, or the parent of a single file.
pub fn model_dir(model: &std::path::Path) -> std::path::PathBuf {
    match model.is_dir() {
        true => model.to_path_buf(),
        false => model.parent().map_or_else(
            || std::path::PathBuf::from("."),
            std::path::Path::to_path_buf,
        ),
    }
}
