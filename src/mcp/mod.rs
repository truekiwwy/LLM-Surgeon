//! Native MCP (Model Context Protocol) server over stdio, and the JSON Schema exporter.
//! Hand-written on serde_json: the surface is small and no SDK version can drift.
//!
//! (b) Message flow (graphify, checked by hand):
//!
//! ```text
//! stdin -> read_loop thread: read_line_capped (16 MiB, resync on \n), BOM/CRLF/blank lines
//!          -> serde_json -> note_cancellation (requestId == running ? interrupted = true
//!                                              : queued for later)
//!          -> mpsc channel -> serve loop -> Session::handle -> classify
//!             -> initialize | ping | tools/list | tools/call | -32601 / -32600 / -32002
//!             tools/call -> Session::start (reset flag, queued cancel) -> catch_unwind
//!                -> tools::unknown_property (surgeon_bench: -32602)
//!                -> tools::call -> sandbox -> core_check | core_inspect | core_apply | core_eval
//!                   | core_extract_method (MethodId: built-in registry)
//!                   | core_bench_{logits,ppl,eval,dump} (mode checked first)
//!                   (McpProgress sink -> notifications/progress) -> envelope_of
//!          -> ProtocolWriter (Mutex, one line + flush) -> stdout
//! ```
//!
//! (c) Call graph shared by the CLI and the server: the command cores never receive a
//! writer, they return an `Outcome`; `envelope_of` is the single JSON rendering.
//!
//! ```text
//! CLI: main -> run_with -> dispatch -> core_check / core_inspect (Ui of the terminal)
//!                                   -> apply -> core_apply(CliSink: terminal UI)
//!                                   -> eval  -> core_eval(NullSink)
//!                       -> emit -> envelope_of (--json) | Outcome.human
//! MCP: main -> run_with -> run_stdio -> serve -> tools::call
//!                       -> core_check / core_inspect (Ui::off)
//!                       -> core_apply / core_eval / core_extract_method / core_bench_* (McpProgress)
//!                       -> envelope_of
//! ```
//!
//! stdout audit: in `mcp` mode `run_with` hands `out` to `serve`, which moves it into the
//! `ProtocolWriter` before anything else runs; cores get `Ui::off()` and a sink, never a
//! writer. Diagnostics go to the injected `err` (stderr). `run_with` routes `mcp` before
//! its panic catcher, so the panic hook prints on stderr, never on stdout. Remaining
//! direct writes in the crate are all on stderr (see `ui.rs`).

mod cli_line;
mod protocol;
mod sandbox;
mod server;
mod tools;
mod tools_backend;
mod tools_checkpoint;
mod tools_compose;
mod tools_doctor;
mod tools_engine;
mod tools_files;
mod tools_graph;
mod tools_p13;
mod tools_pipeline;
mod tools_restore;
mod tools_session;
mod tools_trace;
mod tools_workspace;

use std::io::Write;

pub use cli_line::{cli_line, CliLine};
pub use protocol::{
    negotiate, INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR,
    SERVER_NOT_INITIALIZED, SUPPORTED_PROTOCOL_VERSIONS,
};
pub use sandbox::{Sandbox, SandboxError};
pub use server::{serve, McpConfig, MAX_LINE_BYTES};
pub use tools::{
    patch_schema, render_schema, tool_definitions, ApplyToolArgs, AutotuneToolArgs, BenchMode,
    BenchToolArgs, CheckToolArgs, EvalToolArgs, ExtractToolArgs, InspectToolArgs, MethodId,
    TOOL_APPLY, TOOL_AUTOTUNE, TOOL_BENCH, TOOL_CHECK, TOOL_EVAL, TOOL_EXTRACT, TOOL_INSPECT,
};
pub use tools_checkpoint::{TOOL_CHECKPOINT, TOOL_SWEEP};
pub use tools_files::TOOL_FILES;
pub use tools_pipeline::PipelineJobs;
pub use tools_trace::TOOL_CAUSAL_TRACE;
pub use tools_workspace::TOOL_WORKSPACE;

use crate::app::{exit, AppDeps, ProgressSink};
use crate::cli::{McpArgs, SchemaKind};

/// One `tools/call` in process, exactly as `surgeon mcp` runs it: the argument schema of
/// [`tool_definitions`], the sandbox of `cfg`, the same cores; the progress goes to `sink`.
/// The result is the `tools/call` result (`structuredContent` holds the JSON envelope).
/// For embedders such as surgeon-gui; `pipeline` keeps the detached pipeline worker alive.
pub fn call_tool(
    name: &str,
    arguments: serde_json::Value,
    deps: &AppDeps,
    cfg: &McpConfig,
    sink: &mut dyn ProgressSink,
    pipeline: &PipelineJobs,
) -> Result<serde_json::Value, String> {
    if !tools::is_known(name) {
        return Err(tr!("unknown tool: {name}", "outil inconnu : {name}"));
    }
    let mut ctx = tools::ToolContext {
        deps,
        cfg,
        sink,
        pipeline,
    };
    Ok(tools::call(name, arguments, &mut ctx))
}

/// `surgeon schema`: raw JSON even under `--json` or `CLICOLOR_FORCE`, since nothing here
/// goes through `ui`. A closed pipe is ignored.
pub fn write_schema(kind: SchemaKind, out: &mut dyn Write) -> i32 {
    let _ = out.write_all(render_schema(kind).as_bytes());
    let _ = out.flush();
    exit::OK
}

/// `surgeon mcp`: the real stdin, the injected stdout and stderr.
pub fn run_stdio(args: &McpArgs, deps: &AppDeps, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let cfg = match McpConfig::from_args(args) {
        Ok(cfg) => cfg,
        Err(e) => {
            let _ = trwln!(err, "error: surgeon mcp: {e}", "erreur : surgeon mcp : {e}");
            return exit::INVALID_INPUT;
        }
    };
    let _ = trwln!(
        err,
        "surgeon mcp {}: ready on stdio, {} allowed folder(s), {} read only{}",
        "surgeon mcp {} : prêt sur stdio, {} dossier(s) autorisé(s), {} en lecture seule{}",
        env!("CARGO_PKG_VERSION"),
        cfg.sandbox.roots().len(),
        cfg.sandbox.read_roots().len(),
        if cfg.read_only {
            crate::i18n::pick(", read only", ", lecture seule")
        } else {
            ""
        }
    );
    crate::extract::weight_cache::enable();
    if args.engine_port != crate::serve::engine::DEFAULT_PORT || args.mistralrs_bin.is_some() {
        match crate::serve::engine::options(args.mistralrs_bin.clone(), args.engine_port) {
            Ok(opts) => crate::serve::engine::configure(opts),
            Err(e) => {
                let _ = trwln!(err, "error: surgeon mcp: {e}", "erreur : surgeon mcp : {e}");
                return exit::INVALID_INPUT;
            }
        }
    }
    let code = server::serve_stdio(out, err, deps, &cfg);
    crate::serve::engine::shutdown();
    code
}
