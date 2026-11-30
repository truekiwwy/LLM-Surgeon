//! The command line and what a path handed to the app means (arguments, a second launch,
//! a drop on the window).

use std::path::{Path, PathBuf};

use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "surgeon-gui",
    version,
    about = "Weight Surgeon: workshop for weight surgery on local LLMs (3D graph, analyses, \
     agents, system)"
)]
pub struct Cli {
    /// graph.json, graph.ndjson (followed live), `-` (NDJSON on standard input), a
    /// *.surgeon-studio.json workspace or a folder. With no argument: the Workshop.
    #[arg(value_name = "PATH")]
    pub inputs: Vec<PathBuf>,
    /// Folder of the Studio projects (default: the one of the settings, else
    /// ~/Documents/weight-surgeon).
    #[arg(long, value_name = "FOLDER")]
    pub workspace: Option<PathBuf>,
    /// Checks the engine, the graphics setup, the workspace writing and the studio (projects,
    /// copies, jobs, replay, log), then exits (code 0 when all is well, 1 otherwise).
    #[arg(long)]
    pub self_test: bool,
    /// Renders the current screen off screen to this PNG, then exits.
    #[arg(long, value_name = "PNG")]
    pub screenshot: Option<PathBuf>,
    /// The open view: agent (default; agent:advance or agent:scalping for the form), graph,
    /// settings (settings:providers for one section of the settings), or wizard:1 to wizard:4 (one
    /// step of the wizard).
    #[arg(long, value_name = "SCREEN", default_value = "agent")]
    pub screen: String,
    /// Size of the capture in pixels, `WIDTHxHEIGHT` (and size of the window at launch).
    #[arg(long, value_name = "LxH", default_value = "1440x900", value_parser = parse_size)]
    pub size: [u32; 2],
    /// Pixels per point: 1.0, 1.25, 1.5, 2.0 (capture and window).
    #[arg(long, value_name = "FACTOR", default_value_t = 1.0)]
    pub scale: f32,
    /// No transitions (accessibility, stable captures).
    #[arg(long)]
    pub no_motion: bool,
    /// A throwaway, filled demo space: a small model analyzed by the engine, a test graph with its
    /// reference, a scripted agent waiting for approval. Offline.
    #[arg(long)]
    pub demo_data: bool,
    /// Replays the events.ndjson of a run on the 3D view of the open graph (playback bar).
    #[arg(long, value_name = "EVENTS")]
    pub replay: Option<PathBuf>,
    /// Clears the desktop settings (settings.json): the wizard runs again at the next start. The
    /// installed components and the engine's config.toml are kept.
    #[arg(long)]
    pub reset_settings: bool,
    /// Removes from the WSL distribution what the hipfire installation wrote for a card outside
    /// the ROCm matrix (the gfx1102 line of dids.conf), then exits.
    #[arg(long)]
    pub hipfire_cleanup: bool,
    /// Installs or updates the weight-surgeon Skill in the skills folder of this harness (claude:
    /// ~/.claude/skills, codex: ~/.codex/skills, agents: ~/.agents/skills), then exits.
    #[arg(long, value_name = "HARNESS", value_enum)]
    pub install_skill: Option<crate::integration::Harness>,
    /// Prints the MCP configuration that starts `surgeon mcp` (absolute path), then exits.
    #[arg(long)]
    pub mcp_config: bool,
}

/// `1440x900` as `[1440, 900]`.
pub fn parse_size(text: &str) -> Result<[u32; 2], String> {
    let (w, h) = text.split_once(['x', 'X']).ok_or_else(|| {
        weight_surgeon::tr!(
            "{text}: WIDTHxHEIGHT expected",
            "{text} : LARGEURxHAUTEUR attendu"
        )
    })?;
    let parse = |v: &str| {
        v.trim()
            .parse::<u32>()
            .map_err(|_| weight_surgeon::tr!("{text}: integer expected", "{text} : entier attendu"))
    };
    let size = [parse(w)?, parse(h)?];
    match size.iter().all(|v| (320..=7680).contains(v)) {
        true => Ok(size),
        false => Err(weight_surgeon::tr!(
            "{text}: between 320 and 7680 pixels",
            "{text} : entre 320 et 7680 pixels"
        )),
    }
}

/// What one path means to the app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    /// `graph.json`, `graph.ndjson` or `-`: handled by [`crate::source::open`].
    Graph(PathBuf),
    /// A folder: becomes the workspace folder.
    Folder(PathBuf),
    Unknown(PathBuf),
}

pub fn classify(path: &Path) -> Item {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    match (path.as_os_str() == "-", &ext) {
        (true, _) => Item::Graph(path.to_path_buf()),
        _ if path.is_dir() => Item::Folder(path.to_path_buf()),
        (_, Some(e)) if e == "json" || e == "ndjson" => Item::Graph(path.to_path_buf()),
        _ => Item::Unknown(path.to_path_buf()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_classified_by_what_they_are() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(classify(Path::new("-")), Item::Graph("-".into()));
        assert!(matches!(
            classify(Path::new("a/graph.json")),
            Item::Graph(_)
        ));
        assert!(matches!(classify(Path::new("a/B.NDJSON")), Item::Graph(_)));
        assert!(matches!(classify(dir.path()), Item::Folder(_)));
        assert!(matches!(classify(Path::new("notes.txt")), Item::Unknown(_)));
    }

    #[test]
    fn the_legacy_arguments_still_parse() {
        for args in [["surgeon-gui", "graph.json"], ["surgeon-gui", "-"]] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert_eq!(cli.inputs.len(), 1);
        }
        assert!(Cli::try_parse_from(["surgeon-gui"])
            .unwrap()
            .inputs
            .is_empty());
        let cli =
            Cli::try_parse_from(["surgeon-gui", "--screenshot", "a.png", "--self-test"]).unwrap();
        assert!(cli.self_test && cli.screenshot.is_some());
        let cli = Cli::try_parse_from(["surgeon-gui", "--workspace", "projets"]).unwrap();
        assert_eq!(cli.workspace, Some("projets".into()));
        let cli = Cli::try_parse_from([
            "surgeon-gui",
            "--demo-data",
            "--scale",
            "1.5",
            "--no-motion",
            "--size",
            "1920x1080",
        ])
        .unwrap();
        assert!(cli.demo_data && cli.no_motion);
        assert_eq!((cli.size, cli.scale), ([1920, 1080], 1.5));
        let cli = Cli::try_parse_from(["surgeon-gui", "--install-skill", "codex"]).unwrap();
        assert_eq!(cli.install_skill, Some(crate::integration::Harness::Codex));
        assert!(Cli::try_parse_from(["surgeon-gui", "--install-skill", "vim"]).is_err());
        assert!(
            Cli::try_parse_from(["surgeon-gui", "--mcp-config"])
                .unwrap()
                .mcp_config
        );
        assert!(Cli::try_parse_from(["surgeon-gui", "--size", "big"]).is_err());
        assert!(Cli::try_parse_from(["surgeon-gui", "--size", "10x10"]).is_err());
    }
}
