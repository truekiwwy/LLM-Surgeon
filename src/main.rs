//! Thin entry point: every behavior lives in `weight_surgeon::app` and is tested there.

use std::io::{IsTerminal, Write};

use weight_surgeon::ui::Ui;
use weight_surgeon::{app, i18n};

fn main() {
    // ROCm build: the HIP decode graphs of mistral.rs on by default. Its embedded engine
    // decodes one sequence at a time, where replay is exact; MISTRALRS_CUDA_GRAPHS=0 turns them
    // off. Set before any thread starts, since mistral.rs reads it once.
    #[cfg(feature = "rocm")]
    if std::env::var_os("MISTRALRS_CUDA_GRAPHS").is_none() {
        std::env::set_var("MISTRALRS_CUDA_GRAPHS", "1");
    }
    // Before parsing, so that every message, parse errors included, is in that language.
    i18n::set(i18n::from_args(
        std::env::args_os(),
        std::env::var_os(i18n::LANG_ENV),
    ));
    // always_ansi passes every byte through untouched and turns on VT processing on
    // Windows consoles; whether colors are emitted at all is decided by Ui::detect.
    // Unlocked handles: a panic on a rayon thread must still reach stderr.
    let mut out = anstream::AutoStream::always_ansi(std::io::stdout());
    let mut err = anstream::AutoStream::always_ansi(std::io::stderr());
    app::install_panic_hook();
    let json = std::env::args_os().skip(1).any(|a| a == "--json");
    let banner = !json && std::io::stdout().is_terminal();
    let code = match app::parse_cli_with(
        std::env::args_os(),
        &Ui::detect(json),
        banner,
        &mut out,
        &mut err,
    ) {
        Ok(cli) => app::run_with(cli, &app::real_deps(), &mut out, &mut err),
        Err(code) => code,
    };
    let _ = out.flush();
    std::process::exit(code);
}
