// First: `tr!` and `trw!` must be defined before the modules that use them.
#[macro_use]
pub mod i18n;

// p12 modules first (merge with p13 stays a pure addition).
pub mod kernel;

pub mod app;
pub mod arch;
pub mod audit;
pub mod backend;
pub mod bench;
pub mod checkpoint;
pub mod cli;
pub mod doctor;
pub mod engine;
pub mod eval;
pub mod events;
pub mod extract;
pub mod graph;
pub mod hardware;
pub mod linalg;
pub mod mcp;
pub mod patch;
pub mod pipeline;
pub mod plugin;
pub mod process;
pub mod serve;
pub mod tui;
pub mod ui;

// --- P13 ---
pub mod lora;
pub mod surgery;
