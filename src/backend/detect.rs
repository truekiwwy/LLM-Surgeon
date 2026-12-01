//! What this machine can run, and the backend to recommend: the first-start probe of the CLI
//! (`surgeon backend detect`), of the MCP tool `surgeon_backends` and of the GUI.
//!
//! The GPU's Rust engine: hipfire for an AMD GPU, mistral.rs for NVIDIA and Apple Silicon.
//! The native CPU engine only runs where no GPU engine can (no GPU, an Intel GPU); a GPU
//! machine with nothing ready keeps its Rust engine, which fails with its diagnosis instead
//! of falling back to the CPU.

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::config::BackendConfig;
use super::hipfire;
use crate::bench::score::Backend;
use crate::hardware::{HardwareProbe, SystemProbe};

/// Who made the GPU that decides the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    Nvidia,
    Amd,
    Apple,
    /// No engine of its own here.
    Intel,
    /// No GPU: the CPU.
    Cpu,
}

#[derive(Debug, Clone, Serialize)]
pub struct HipfireDetection {
    pub binary: Option<PathBuf>,
    /// The daemon answers.
    pub up: bool,
    /// The daemon's endpoint, or why it cannot be used.
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MistralRsDetection {
    /// `mistralrs-server` or `mistralrs`.
    pub binary: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendReport {
    pub os: &'static str,
    /// The GPUs seen, by name.
    pub gpus: Vec<String>,
    pub vendor: Vendor,
    /// The engine the hardware calls for ([`gpu_engine`]).
    pub target: Backend,
    pub mistralrs: Option<MistralRsDetection>,
    pub hipfire: HipfireDetection,
    pub recommended: BackendConfig,
    pub reason: String,
}

/// The vendor that decides: an NVIDIA GPU first, then an AMD one, then Apple Silicon, then
/// Intel (an integrated Intel GPU next to another one does not count).
pub fn vendor<'a>(gpus: impl IntoIterator<Item = &'a str>) -> Vendor {
    let found: Vec<Vendor> = gpus
        .into_iter()
        .map(|gpu| {
            let name = gpu.to_ascii_lowercase();
            let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
            match () {
                _ if has(&["nvidia", "geforce", "quadro", "tesla", "rtx "]) => Vendor::Nvidia,
                _ if has(&["amd", "radeon", "instinct"]) => Vendor::Amd,
                _ if has(&["apple"]) => Vendor::Apple,
                _ if has(&["intel"]) => Vendor::Intel,
                _ => Vendor::Cpu,
            }
        })
        .collect();
    [Vendor::Nvidia, Vendor::Amd, Vendor::Apple, Vendor::Intel]
        .into_iter()
        .find(|v| found.contains(v))
        .unwrap_or(Vendor::Cpu)
}

/// The GPU names: NVML, sysfs and Apple Silicon through the hardware probe; on Windows the
/// display adapters, since the probe sees no AMD GPU there; on Linux the Intel and NVIDIA
/// cards of sysfs, which the probe skips (no NVML for an Intel GPU or a Mesa driver).
fn gpu_names() -> Vec<String> {
    let mut names: Vec<String> = SystemProbe::detect()
        .gpus()
        .unwrap_or_default()
        .into_iter()
        .map(|g| g.name)
        .collect();
    #[cfg(windows)]
    names.extend(windows_adapters());
    #[cfg(target_os = "linux")]
    names.extend(drm_cards(Path::new("/sys/class/drm")));
    names.dedup();
    names
}

/// `Intel GPU (card0)`, `NVIDIA GPU (card1)`: the cards of a sysfs DRM root by PCI vendor.
#[cfg(any(target_os = "linux", test))]
fn drm_cards(root: &Path) -> Vec<String> {
    let Ok(cards) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut names: Vec<String> = cards
        .flatten()
        .filter_map(|card| {
            let name = card.file_name().into_string().ok()?;
            // `card0-DP-1` is a connector of card0.
            let card_name = name.strip_prefix("card").filter(|n| !n.contains('-'))?;
            let vendor = std::fs::read_to_string(card.path().join("device/vendor")).ok()?;
            let maker = match vendor.trim() {
                "0x8086" => "Intel",
                "0x10de" => "NVIDIA",
                _ => return None,
            };
            Some(format!("{maker} GPU (card{card_name})"))
        })
        .collect();
    names.sort();
    names
}

#[cfg(windows)]
fn windows_adapters() -> Vec<String> {
    let output = crate::process::command("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "(Get-CimInstance Win32_VideoController).Name",
        ])
        .stdin(std::process::Stdio::null())
        .output();
    output
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// The engine a GPU calls for: hipfire on AMD, mistral.rs on NVIDIA and Apple Silicon, the
/// native CPU engine on an Intel GPU or when there is no GPU.
pub fn gpu_engine(vendor: Vendor) -> Backend {
    match vendor {
        Vendor::Amd => Backend::Hipfire,
        Vendor::Nvidia | Vendor::Apple => Backend::MistralRs,
        Vendor::Intel | Vendor::Cpu => Backend::Native,
    }
}

/// What `--backend auto` (the default) runs: the GPU's Rust engine, ready or not (it fails
/// with its diagnosis rather than fall back to the CPU).
pub fn auto_engine(vendor: Vendor, _rust_ready: bool) -> Backend {
    gpu_engine(vendor)
}

/// `config` with hipfire's default address when it names none: where an AMD machine's
/// daemon listens.
fn with_hipfire_default(config: &BackendConfig) -> BackendConfig {
    let mut probed = config.clone();
    probed
        .hipfire_url
        .get_or_insert_with(|| format!("http://127.0.0.1:{}", hipfire::DEFAULT_PORT));
    probed
}

/// Whether the GPU's Rust engine can run now: hipfire's daemon answers (AMD), mistral.rs is
/// built in for the GPU or found (NVIDIA, Apple Silicon).
pub fn rust_ready(vendor: Vendor, config: &BackendConfig) -> bool {
    match vendor {
        Vendor::Amd => hipfire::probe(&with_hipfire_default(config)).is_ok(),
        Vendor::Nvidia | Vendor::Apple => {
            super::mistralrs::EMBEDDED_GPU || super::mistralrs::locate(config).is_some()
        }
        Vendor::Intel | Vendor::Cpu => false,
    }
}

/// Sets the GPU [`machine_vendor`] reports: `none`, `amd`, `nvidia`, `apple` or `intel`. For a machine
/// whose GPU is not detected, and for the tests (`.cargo/config.toml`).
pub const GPU_ENV: &str = "WEIGHT_SURGEON_GPU";

fn forced_vendor() -> Option<Vendor> {
    let forced = std::env::var(GPU_ENV).unwrap_or_default();
    match forced.trim().to_ascii_lowercase().as_str() {
        "none" | "cpu" => Some(Vendor::Cpu),
        "amd" => Some(Vendor::Amd),
        "nvidia" => Some(Vendor::Nvidia),
        "apple" => Some(Vendor::Apple),
        "intel" => Some(Vendor::Intel),
        _ => None,
    }
}

/// The vendor of this machine's GPU (see [`vendor`]), or the one [`GPU_ENV`] names.
pub fn machine_vendor() -> Vendor {
    forced_vendor().unwrap_or_else(|| vendor(gpu_names().iter().map(String::as_str)))
}

/// The configuration to run with, and why: [`auto_engine`] (a GPU machine with nothing ready
/// keeps its Rust engine: the bench fails and says what is missing), and on a machine
/// without a GPU mistral.rs when available, else the native engine.
pub fn recommend(
    vendor: Vendor,
    mistralrs: Option<&Path>,
    hipfire_up: bool,
    found: BackendConfig,
) -> (BackendConfig, String) {
    let missing = crate::i18n::pick(
        "not ready yet: the measure will fail with its diagnosis (surgeon doctor) \
     rather than fall back to the CPU",
        "pas encore prêt : la mesure échouera avec son diagnostic (surgeon doctor) \
                   plutôt que de passer sur le CPU",
    );
    use super::mistralrs::{EMBEDDED, EMBEDDED_GPU};
    let mistral = match mistralrs {
        _ if EMBEDDED_GPU => crate::i18n::pick(
            "mistral.rs built into surgeon (GPU)",
            "mistral.rs intégré à surgeon (GPU)",
        )
        .to_owned(),
        Some(bin) => format!("mistral.rs ({})", bin.display()),
        None if EMBEDDED => crate::i18n::pick(
            "mistral.rs built into surgeon (CPU)",
            "mistral.rs intégré à surgeon (CPU)",
        )
        .to_owned(),
        None => tr!(
            "mistral.rs not found, {missing}",
            "mistral.rs introuvable, {missing}"
        ),
    };
    let rust_ready = match vendor {
        Vendor::Amd => hipfire_up,
        Vendor::Nvidia | Vendor::Apple => EMBEDDED_GPU || mistralrs.is_some(),
        Vendor::Intel | Vendor::Cpu => false,
    };
    let engine = auto_engine(vendor, rust_ready);
    let reason = match engine {
        Backend::Hipfire if hipfire_up => crate::i18n::pick(
            "AMD GPU: hipfire daemon listening",
            "GPU AMD : démon hipfire en écoute",
        )
        .into(),
        Backend::Hipfire => tr!(
            "AMD GPU: hipfire daemon {missing}",
            "GPU AMD : démon hipfire {missing}"
        ),
        Backend::MistralRs => tr!("GPU {vendor:?}: {mistral}", "GPU {vendor:?} : {mistral}"),
        _ if vendor == Vendor::Intel => crate::i18n::pick(
            "Intel GPU without a GPU engine: native engine (CPU, Rust)",
            "GPU Intel sans moteur GPU : moteur natif (CPU, Rust)",
        )
        .into(),
        _ if mistralrs.is_some() || EMBEDDED => {
            tr!("no GPU: {mistral}", "aucun GPU : {mistral}")
        }
        _ => crate::i18n::pick(
            "no GPU: native engine (CPU, Rust)",
            "aucun GPU : moteur natif (CPU, Rust)",
        )
        .into(),
    };
    let backend = match engine {
        Backend::Native if vendor == Vendor::Cpu && (mistralrs.is_some() || EMBEDDED) => {
            Backend::MistralRs
        }
        engine => engine,
    };
    let config = BackendConfig {
        backend: Some(backend),
        batch_size: Some(1),
        ..found
    };
    (config, reason)
}

/// Probes the machine (GPUs, mistral.rs, the hipfire daemon) and recommends an engine. The
/// engines found are recorded either way, so that an explicit `--backend` finds them.
pub fn detect_hardware_and_backends(user: &BackendConfig) -> BackendReport {
    let gpus = gpu_names();
    let vendor = forced_vendor().unwrap_or_else(|| vendor(gpus.iter().map(String::as_str)));
    let probed = match vendor {
        Vendor::Amd => with_hipfire_default(user),
        _ => user.clone(),
    };
    let mistralrs = super::mistralrs::locate(user).map(|binary| MistralRsDetection { binary });
    let hipfire = hipfire::detect(&probed);
    let found = BackendConfig {
        mistralrs_bin: mistralrs.as_ref().map(|m| m.binary.clone()),
        hipfire_bin: hipfire.binary.clone(),
        hipfire_url: probed.hipfire_url.clone(),
        ..Default::default()
    };
    let (recommended, reason) = recommend(
        vendor,
        mistralrs.as_ref().map(|m| m.binary.as_path()),
        hipfire.up,
        found,
    );
    BackendReport {
        os: std::env::consts::OS,
        gpus,
        vendor,
        target: gpu_engine(vendor),
        mistralrs,
        hipfire,
        recommended,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vendor_comes_from_the_gpu_names() {
        assert_eq!(vendor(["AMD Radeon RX 7600 XT"]), Vendor::Amd);
        assert_eq!(
            vendor(["Intel(R) UHD Graphics", "NVIDIA GeForce RTX 4070"]),
            Vendor::Nvidia
        );
        assert_eq!(vendor(["Apple Silicon (unified memory)"]), Vendor::Apple);
        assert_eq!(vendor(["Intel(R) UHD Graphics"]), Vendor::Intel);
        assert_eq!(
            vendor(["Intel(R) Iris(R) Xe Graphics", "AMD Radeon RX 7600 XT"]),
            Vendor::Amd,
            "the iGPU does not decide"
        );
        assert_eq!(vendor(["Microsoft Basic Display Adapter"]), Vendor::Cpu);
        assert_eq!(vendor([]), Vendor::Cpu);
    }

    #[test]
    fn linux_cards_are_named_by_their_pci_vendor() {
        let root = tempfile::tempdir().unwrap();
        for (card, vendor) in [
            ("card0", "0x8086\n"),
            ("card1", "0x10de\n"),
            ("card2", "0x1002\n"),
            ("card0-DP-1", "0x8086\n"),
        ] {
            let device = root.path().join(card).join("device");
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("vendor"), vendor).unwrap();
        }
        // AMD comes from the hardware probe, connectors are not cards.
        assert_eq!(
            drm_cards(root.path()),
            ["Intel GPU (card0)", "NVIDIA GPU (card1)"]
        );
        assert_eq!(vendor(["Intel GPU (card0)"]), Vendor::Intel);
        assert!(drm_cards(&root.path().join("absent")).is_empty());
    }

    #[test]
    fn auto_is_the_gpu_engine_and_the_cpu_only_without_a_gpu() {
        assert_eq!(gpu_engine(Vendor::Amd), Backend::Hipfire);
        assert_eq!(gpu_engine(Vendor::Nvidia), Backend::MistralRs);
        assert_eq!(gpu_engine(Vendor::Apple), Backend::MistralRs);
        assert_eq!(gpu_engine(Vendor::Intel), Backend::Native);
        assert_eq!(gpu_engine(Vendor::Cpu), Backend::Native);
        // The tests run under WEIGHT_SURGEON_GPU=none (.cargo/config.toml).
        assert_eq!(machine_vendor(), Vendor::Cpu);
        use super::super::resolve_auto;
        let none = BackendConfig::default();
        assert_eq!(resolve_auto(Backend::Auto, false, &none), Backend::Native);
        assert_eq!(
            resolve_auto(Backend::Auto, true, &none),
            Backend::MistralRs,
            "a GGUF on the CPU: mistral.rs reads it"
        );
        assert_eq!(
            resolve_auto(Backend::Hipfire, true, &none),
            Backend::Hipfire
        );
    }

    #[test]
    fn auto_is_the_rust_engine_ready_or_not() {
        use Backend::*;
        for (vendor, engine) in [
            (Vendor::Amd, Hipfire),
            (Vendor::Nvidia, MistralRs),
            (Vendor::Apple, MistralRs),
            (Vendor::Intel, Native),
            (Vendor::Cpu, Native),
        ] {
            for ready in [true, false] {
                assert_eq!(auto_engine(vendor, ready), engine, "{vendor:?} {ready}");
            }
        }
    }

    #[test]
    fn a_gpu_is_never_recommended_the_cpu() {
        let bin = Path::new("mistralrs.exe");
        let pick = |vendor, mistral, up| recommend(vendor, mistral, up, Default::default());
        assert_eq!(
            pick(Vendor::Amd, None, true).0.backend,
            Some(Backend::Hipfire)
        );
        // A daemon that is not up yet: still hipfire, the reason says what is missing.
        let (waiting, why) = pick(Vendor::Amd, Some(bin), false);
        assert_eq!(waiting.backend, Some(Backend::Hipfire));
        assert!(why.contains("surgeon doctor"), "{why}");
        assert_eq!(
            pick(Vendor::Nvidia, Some(bin), true).0.backend,
            Some(Backend::MistralRs),
            "hipfire is for AMD GPUs only"
        );
        for vendor in [Vendor::Nvidia, Vendor::Apple, Vendor::Amd] {
            let (config, _) = pick(vendor, None, false);
            assert_ne!(config.backend, Some(Backend::Native), "{vendor:?}");
            assert_eq!(config.batch_size, Some(1));
        }
        let cpu = |mistral| pick(Vendor::Cpu, mistral, false).0.backend;
        assert_eq!(cpu(Some(bin)), Some(Backend::MistralRs));
        if !crate::backend::mistralrs::EMBEDDED {
            assert_eq!(cpu(None), Some(Backend::Native), "no GPU: the CPU");
        }
    }

    #[test]
    fn mistralrs_found_is_recorded_and_recommended_off_amd() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("mistralrs-server");
        std::fs::write(&bin, b"").unwrap();
        let user = BackendConfig {
            mistralrs_bin: Some(bin.clone()),
            ..Default::default()
        };
        let report = detect_hardware_and_backends(&user);
        assert_eq!(report.recommended.mistralrs_bin, Some(bin));
        let backend = report.recommended.backend.unwrap();
        match report.hipfire.up && report.vendor == Vendor::Amd {
            true => assert_eq!(backend, Backend::Hipfire),
            false => assert_eq!(backend, Backend::MistralRs),
        }
    }
}
