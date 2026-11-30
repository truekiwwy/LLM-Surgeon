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
    /// graph.json, graph.ndjson (suivi en direct), `-` (NDJSON sur l'entrée standard), un
    /// workspace *.surgeon-studio.json ou un dossier. Sans argument : l'Atelier.
    #[arg(value_name = "PATH")]
    pub inputs: Vec<PathBuf>,
    /// Dossier des projets du Studio (défaut : celui des réglages, sinon ~/Documents/weight-surgeon).
    #[arg(long, value_name = "FOLDER")]
    pub workspace: Option<PathBuf>,
    /// Vérifie le moteur, l'initialisation graphique, l'écriture du workspace et le studio
    /// (projets, copies, jobs, rejeu, journal), puis quitte (code 0 si tout va bien, 1 sinon).
    #[arg(long)]
    pub self_test: bool,
    /// Rend l'écran courant hors écran dans ce PNG, puis quitte.
    #[arg(long, value_name = "PNG")]
    pub screenshot: Option<PathBuf>,
    /// La vue ouverte : agent (défaut ; agent:advance ou agent:scalping pour le formulaire),
    /// graph, settings (settings:providers pour une section des réglages), ou wizard:1 à
    /// wizard:4 (une étape de l'assistant).
    #[arg(long, value_name = "SCREEN", default_value = "agent")]
    pub screen: String,
    /// Taille de la capture en pixels, `LARGEURxHAUTEUR` (et taille de la fenêtre au lancement).
    #[arg(long, value_name = "LxH", default_value = "1440x900", value_parser = parse_size)]
    pub size: [u32; 2],
    /// Pixels par point : 1.0, 1.25, 1.5, 2.0 (capture et fenêtre).
    #[arg(long, value_name = "FACTEUR", default_value_t = 1.0)]
    pub scale: f32,
    /// Aucune transition (accessibilité, captures stables).
    #[arg(long)]
    pub no_motion: bool,
    /// Un espace de démonstration jetable et rempli : petit modèle analysé par le moteur,
    /// graphe de test avec sa référence, agent scripté en attente d'approbation. Hors réseau.
    #[arg(long)]
    pub demo_data: bool,
    /// Rejoue le events.ndjson d'un run sur la vue 3D du graphe ouvert (barre de lecture).
    #[arg(long, value_name = "EVENTS")]
    pub replay: Option<PathBuf>,
    /// Efface les réglages du bureau (settings.json) : l'assistant se relance au prochain
    /// démarrage. Les composants installés et le config.toml du moteur sont conservés.
    #[arg(long)]
    pub reset_settings: bool,
    /// Retire de la distribution WSL ce que l'installation de hipfire a écrit pour une carte
    /// hors de la matrice ROCm (la ligne gfx1102 de dids.conf), puis quitte.
    #[arg(long)]
    pub hipfire_cleanup: bool,
    /// Installe ou met à jour le Skill weight-surgeon dans le dossier de skills de ce harnais
    /// (claude : ~/.claude/skills, codex : ~/.codex/skills, agents : ~/.agents/skills), puis
    /// quitte.
    #[arg(long, value_name = "HARNAIS", value_enum)]
    pub install_skill: Option<crate::integration::Harness>,
    /// Affiche la configuration MCP qui lance `surgeon mcp` (chemin absolu), puis quitte.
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
