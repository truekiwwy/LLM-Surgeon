//! What this machine can run, and the backend to recommend: the first-start probe of the CLI
//! (`surgeon backend detect`), of `surgeon doctor`, of the MCP tool `surgeon_backends` and of
//! the GUI.
//!
//! The accelerator decides, through its family ([`Vendor`]): hipfire for an AMD GPU (Radeon
//! or Instinct), mistral.rs for an NVIDIA GPU (GeForce, RTX PRO, L40S, Hopper, Blackwell) and
//! for Apple Silicon, the native CPU engine only without an accelerator. The other
//! accelerators (Google Cloud TPU, AWS Trainium / Inferentia, Intel Gaudi, Intel GPUs) have no
//! engine in this pure-Rust binary: `auto` fails there with the way out ([`diagnostic`]), and
//! so does an accelerator whose engine is not ready. Never a silent fallback to the CPU:
//! `--backend cpu` forces it.
//!
//! ```text
//! names:  hardware probe (NVML, ROCm sysfs, Apple Silicon) + Windows display adapters (WMI)
//!         + Linux: PCI functions (/sys/bus/pci/devices: vendor, class), device nodes
//!           (/dev/accelN, /dev/neuronN, /dev/hlN), Cloud TPU variables, the EC2 instance type
//! vendor: names -> families -> the first of NVIDIA, AMD, Apple, Gaudi, TPU, Trainium, Intel
//! auto:   family + engine ready -> Ok(engine) | Err(diagnostic)
//! ```

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::config::BackendConfig;
use super::hipfire;
use crate::bench::score::Backend;
use crate::hardware::{HardwareProbe, SystemProbe};

/// The accelerator family that decides the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Vendor {
    /// GeForce and RTX workstation GPUs, L40S, Hopper (H100, H200), Blackwell (B200, GB200,
    /// B300).
    Nvidia,
    /// Radeon RX and Instinct (MI250, MI300X, MI325X, MI355X).
    Amd,
    /// Apple Silicon (M1 to M4), the GPU on the unified memory.
    Apple,
    /// Intel Gaudi 2 and Gaudi 3 (Habana).
    Gaudi,
    /// Google Cloud TPU (v5p, v6e Trillium, v7 Ironwood).
    Tpu,
    /// AWS Trainium (Trainium2, Trainium3) and Inferentia (Inferentia2): the Neuron devices.
    Trainium,
    /// Intel Arc and Xe GPUs, Intel Data Center GPU Max.
    Intel,
    /// No accelerator: the CPU.
    Cpu,
}

impl Vendor {
    pub fn label(self) -> &'static str {
        match self {
            Vendor::Nvidia => "NVIDIA GPU",
            Vendor::Amd => "AMD GPU",
            Vendor::Apple => "Apple Silicon GPU",
            Vendor::Gaudi => "Intel Gaudi",
            Vendor::Tpu => "Google Cloud TPU",
            Vendor::Trainium => "AWS Trainium / Inferentia",
            Vendor::Intel => "Intel GPU",
            Vendor::Cpu => "CPU",
        }
    }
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
    /// The accelerators seen, by name.
    pub gpus: Vec<String>,
    pub vendor: Vendor,
    /// The engine the hardware calls for ([`gpu_engine`]); `None` for an accelerator no
    /// engine of this binary runs on.
    pub target: Option<Backend>,
    pub mistralrs: Option<MistralRsDetection>,
    pub hipfire: HipfireDetection,
    pub recommended: BackendConfig,
    pub reason: String,
}

/// The family one name stands for; `None` for no accelerator (a basic display adapter).
fn family(name: &str) -> Option<Vendor> {
    let name = name.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    // Short model names count as whole words only: `tpu` is not inside `output`.
    let words: Vec<&str> = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let word = |prefixes: &[&str]| {
        words
            .iter()
            .any(|w| prefixes.iter().any(|p| w.starts_with(p)))
    };
    // Gaudi before Intel ("Intel Gaudi 3"), the ASICs before the GPU makers.
    Some(match () {
        _ if has(&["gaudi", "habana"]) => Vendor::Gaudi,
        _ if has(&["trillium", "ironwood"]) || word(&["tpu"]) => Vendor::Tpu,
        _ if has(&["trainium", "inferentia", "neuron"]) => Vendor::Trainium,
        _ if has(&["nvidia", "geforce", "quadro", "tesla"])
            || word(&[
                "rtx", "h100", "h200", "h800", "b200", "gb200", "b300", "gb300", "l40",
            ]) =>
        {
            Vendor::Nvidia
        }
        _ if has(&["radeon", "instinct"]) || word(&["amd", "mi250", "mi300", "mi325", "mi355"]) => {
            Vendor::Amd
        }
        _ if has(&["apple"]) => Vendor::Apple,
        _ if has(&["intel", "data center gpu max"]) => Vendor::Intel,
        _ => return None,
    })
}

/// The family that decides: NVIDIA, then AMD, then Apple Silicon, then Gaudi, TPU,
/// Trainium, and Intel last (an integrated Intel GPU next to another accelerator does not
/// count).
pub fn vendor<'a>(names: impl IntoIterator<Item = &'a str>) -> Vendor {
    let found: Vec<Vendor> = names.into_iter().filter_map(family).collect();
    [
        Vendor::Nvidia,
        Vendor::Amd,
        Vendor::Apple,
        Vendor::Gaudi,
        Vendor::Tpu,
        Vendor::Trainium,
        Vendor::Intel,
    ]
    .into_iter()
    .find(|v| found.contains(v))
    .unwrap_or(Vendor::Cpu)
}

/// The accelerator names: NVML, ROCm sysfs and Apple Silicon through the hardware probe; on
/// Windows the display adapters (WMI), since the probe sees no AMD GPU there; on Linux the
/// accelerators the probe skips ([`linux_accelerators`]).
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
    names.extend(linux_accelerators(&LinuxSources::machine()));
    #[cfg(feature = "rocm")]
    if !names.iter().any(|n| family(n) == Some(Vendor::Amd)) {
        names.extend(hip_gpu_names());
    }
    names.dedup();
    names
}

/// The GPUs the HIP runtime of a ROCm build sees: under WSL2 an AMD GPU shows through
/// `/dev/dxg`, not through the DRM sysfs the hardware probe reads. `Device::new_hip` checks
/// first that a HIP runtime loads, so a machine without ROCm just has none.
#[cfg(feature = "rocm")]
fn hip_gpu_names() -> Vec<String> {
    (0..16)
        .map_while(|ordinal| candle_core::Device::new_hip(ordinal).ok())
        .filter_map(|device| match device {
            candle_core::Device::Hip(hip) => hip.cuda_stream().context().name().ok(),
            _ => None,
        })
        .collect()
}

/// Where Linux tells about its accelerators, so that a test can stand in for the machine.
#[cfg(any(target_os = "linux", test))]
struct LinuxSources {
    /// `/sys/bus/pci/devices`.
    pci: PathBuf,
    /// `/dev`.
    dev: PathBuf,
    /// `TPU_ACCELERATOR_TYPE` (`v5p-8`, `v6e-8`...), set on a Cloud TPU VM.
    tpu_type: Option<String>,
    /// `TPU_NAME`, set on a Cloud TPU VM.
    tpu_name: Option<String>,
    /// The DMI product name: the instance type on EC2 (`trn2.48xlarge`).
    instance: Option<String>,
}

#[cfg(target_os = "linux")]
impl LinuxSources {
    fn machine() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        Self {
            pci: PathBuf::from("/sys/bus/pci/devices"),
            dev: PathBuf::from("/dev"),
            tpu_type: var("TPU_ACCELERATOR_TYPE"),
            tpu_name: var("TPU_NAME"),
            instance: std::fs::read_to_string("/sys/devices/virtual/dmi/id/product_name")
                .ok()
                .map(|p| p.trim().to_owned()),
        }
    }
}

/// `AWS Trainium2 on trn2.48xlarge` from the EC2 instance type, else a Neuron device.
#[cfg(any(target_os = "linux", test))]
fn neuron_name(instance: Option<&str>) -> String {
    let chip = instance
        .and_then(|i| i.split('.').next())
        .and_then(|family| match family {
            "trn1" | "trn1n" => Some("Trainium"),
            "trn2" | "trn2u" => Some("Trainium2"),
            "trn3" => Some("Trainium3"),
            "inf1" => Some("Inferentia"),
            "inf2" => Some("Inferentia2"),
            _ => None,
        });
    match (chip, instance) {
        (Some(chip), Some(instance)) => format!("AWS {chip} on {instance}"),
        _ => "AWS Neuron device".into(),
    }
}

/// The accelerators the hardware probe does not name, each kind once with its count:
/// - PCI functions by vendor and class: Intel and NVIDIA display functions (no NVML for an
///   Intel GPU or a Mesa driver), Google TPU chips (0x1ae0), AWS Neuron devices (0x1d0f),
///   Gaudi cards (0x1da3). The network, storage and bridge functions of the same vendors
///   (gVNIC, ENA, NVMe) are not accelerators. AMD comes from the probe (ROCm sysfs).
/// - device nodes, for a kind the PCI scan did not see: `/dev/accelN` (Cloud TPU; the
///   folder `/dev/accel/` of an Intel NPU or a newer Gaudi driver is not one),
///   `/dev/neuronN`, `/dev/hlN`;
/// - the Cloud TPU variables, when nothing else named the TPU.
#[cfg(any(target_os = "linux", test))]
fn linux_accelerators(src: &LinuxSources) -> Vec<String> {
    let tpu = match &src.tpu_type {
        Some(kind) => format!("Google Cloud TPU {kind}"),
        None => "Google Cloud TPU".into(),
    };
    let neuron = neuron_name(src.instance.as_deref());
    let mut found: Vec<String> = std::fs::read_dir(&src.pci)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|device| {
            let read = |file: &str| std::fs::read_to_string(device.path().join(file)).ok();
            let vendor = read("vendor")?;
            let class = read("class")?;
            let class = u32::from_str_radix(class.trim().trim_start_matches("0x"), 16).ok()?;
            let base = class >> 16;
            let display = base == 0x03;
            let not_io = !matches!(base, 0x01 | 0x02 | 0x06);
            Some(match vendor.trim() {
                "0x10de" if display => "NVIDIA GPU".to_owned(),
                "0x8086" if display => "Intel GPU".to_owned(),
                "0x1ae0" if not_io => tpu.clone(),
                "0x1d0f" if not_io => neuron.clone(),
                "0x1da3" if not_io => "Intel Gaudi".to_owned(),
                _ => return None,
            })
        })
        .collect();
    let nodes: Vec<String> = std::fs::read_dir(&src.dev)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| !entry.path().is_dir())
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let numbered = |prefix: &str| {
                name.strip_prefix(prefix)
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            };
            match () {
                _ if numbered("accel") => Some(tpu.clone()),
                _ if numbered("neuron") => Some(neuron.clone()),
                _ if numbered("hl") => Some("Intel Gaudi".to_owned()),
                _ => None,
            }
        })
        .collect();
    let from_pci: Vec<Option<Vendor>> = found.iter().map(|name| family(name)).collect();
    found.extend(
        nodes
            .into_iter()
            .filter(|node| !from_pci.contains(&family(node))),
    );
    let named = found.iter().any(|name| family(name) == Some(Vendor::Tpu));
    if (src.tpu_type.is_some() || src.tpu_name.is_some()) && !named {
        found.push(tpu);
    }
    counted(found)
}

/// Each name once, `name (xN)` when it came N times.
#[cfg(any(target_os = "linux", test))]
fn counted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
        .chunk_by(|a, b| a == b)
        .map(|same| match same.len() {
            1 => same[0].clone(),
            n => format!("{} (x{n})", same[0]),
        })
        .collect()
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

/// The engine an accelerator calls for: hipfire on AMD (mistral.rs when this build embeds it
/// for ROCm), mistral.rs on NVIDIA and Apple Silicon, the native CPU engine without an
/// accelerator; `None` for the accelerators no engine of this binary runs on (TPU, Trainium /
/// Inferentia, Gaudi, Intel GPUs).
pub fn gpu_engine(vendor: Vendor) -> Option<Backend> {
    match vendor {
        Vendor::Amd if super::mistralrs::embedded_gpu_for(Vendor::Amd) => Some(Backend::MistralRs),
        Vendor::Amd => Some(Backend::Hipfire),
        Vendor::Nvidia | Vendor::Apple => Some(Backend::MistralRs),
        Vendor::Cpu => Some(Backend::Native),
        Vendor::Gaudi | Vendor::Tpu | Vendor::Trainium | Vendor::Intel => None,
    }
}

/// What `--backend auto` (the default) runs: the accelerator's engine when it is ready, the
/// CPU only without an accelerator. Anything else fails with the way out, never the CPU.
pub fn auto_engine(vendor: Vendor, ready: bool) -> Result<Backend, String> {
    match gpu_engine(vendor) {
        Some(Backend::Native) => Ok(Backend::Native),
        Some(engine) if ready => Ok(engine),
        _ => Err(diagnostic(vendor)),
    }
}

/// Why `auto` cannot run on `vendor`'s accelerator, and what to do instead.
pub fn diagnostic(vendor: Vendor) -> String {
    let cpu = crate::i18n::pick(
        "never the CPU instead; --backend cpu forces it",
        "jamais le CPU à la place ; --backend cpu le force",
    );
    match vendor {
        Vendor::Nvidia => tr!(
            "NVIDIA GPU detected but mistral.rs is not ready: for single-GPU runs, use a \
             mistral.rs built with CUDA (--mistralrs-bin, or mistralrs_bin in the user \
             configuration); for multi-GPU or tensor-parallel clusters (H100, H200, B200), \
             serve the model with vLLM, SGLang, TGI or TensorRT-LLM and measure it with \
             --backend openai --url <server>; {cpu}",
            "GPU NVIDIA détecté mais mistral.rs n'est pas prêt : sur un seul GPU, utilisez un \
             mistral.rs compilé avec CUDA (--mistralrs-bin, ou mistralrs_bin dans la \
             configuration utilisateur) ; sur plusieurs GPU ou en parallélisme tensoriel \
             (H100, H200, B200), servez le modèle avec vLLM, SGLang, TGI ou TensorRT-LLM et \
             mesurez-le avec --backend openai --url <serveur> ; {cpu}"
        ),
        Vendor::Amd => tr!(
            "AMD GPU detected but the hipfire daemon (ROCm/HIP) does not answer: start it \
             (see surgeon doctor) or give --hipfire-url; or serve the model with vLLM ROCm, \
             SGLang ROCm or Lemonade Server and measure it with --backend openai --url \
             <server>; {cpu}",
            "GPU AMD détecté mais le démon hipfire (ROCm/HIP) ne répond pas : lancez-le (voir \
             surgeon doctor) ou donnez --hipfire-url ; ou servez le modèle avec vLLM ROCm, \
             SGLang ROCm ou Lemonade Server et mesurez-le avec --backend openai --url \
             <serveur> ; {cpu}"
        ),
        Vendor::Apple => tr!(
            "Apple Silicon detected but mistral.rs is not ready: use a mistral.rs built with \
             Metal (--mistralrs-bin, or mistralrs_bin in the user configuration), or serve \
             the model with mlx-lm.server or vllm-mlx and measure it with --backend openai \
             --url <server>; {cpu}",
            "Apple Silicon détecté mais mistral.rs n'est pas prêt : utilisez un mistral.rs \
             compilé avec Metal (--mistralrs-bin, ou mistralrs_bin dans la configuration \
             utilisateur), ou servez le modèle avec mlx-lm.server ou vllm-mlx et mesurez-le \
             avec --backend openai --url <serveur> ; {cpu}"
        ),
        Vendor::Tpu => crate::i18n::pick(
            "Google Cloud TPU detected: a TPU ASIC needs XLA toolchains that stay outside this \
             pure-Rust binary; serve the model with vLLM TPU, JetStream or a MaxText \
             OpenAI-compatible server and measure it with --backend openai --url <server>, or \
             force the CPU with --backend cpu",
            "Google Cloud TPU détecté : un ASIC TPU demande des chaînes XLA qui restent hors de \
             ce binaire en Rust pur ; servez le modèle avec vLLM TPU, JetStream ou un serveur \
             MaxText compatible OpenAI et mesurez-le avec --backend openai --url <serveur>, ou \
             forcez le CPU avec --backend cpu",
        )
        .into(),
        Vendor::Trainium => crate::i18n::pick(
            "AWS Trainium / Inferentia detected: the Neuron SDK stays outside this pure-Rust \
             binary; serve the model with vLLM Neuron or AWS NeuronX Distributed Inference and \
             measure it with --backend openai --url <server>, or force the CPU with --backend \
             cpu",
            "AWS Trainium / Inferentia détecté : le SDK Neuron reste hors de ce binaire en Rust \
             pur ; servez le modèle avec vLLM Neuron ou AWS NeuronX Distributed Inference et \
             mesurez-le avec --backend openai --url <serveur>, ou forcez le CPU avec --backend \
             cpu",
        )
        .into(),
        Vendor::Gaudi | Vendor::Intel => tr!(
            "{} detected: no engine of this pure-Rust binary runs on it; serve the model with \
             OpenVINO Model Server, IPEX-LLM, vLLM Intel XPU or vLLM Gaudi and measure it with \
             --backend openai --url <server>, or force the CPU with --backend cpu",
            "{} détecté : aucun moteur de ce binaire en Rust pur ne tourne dessus ; servez le \
             modèle avec OpenVINO Model Server, IPEX-LLM, vLLM Intel XPU ou vLLM Gaudi et \
             mesurez-le avec --backend openai --url <serveur>, ou forcez le CPU avec \
             --backend cpu",
            vendor.label()
        ),
        Vendor::Cpu => crate::i18n::pick(
            "no accelerator: the native engine (CPU, Rust) runs",
            "aucun accélérateur : le moteur natif (CPU, Rust) tourne",
        )
        .into(),
    }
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

/// Whether the accelerator's engine can run now: mistral.rs is built in for that GPU (CUDA,
/// Metal, ROCm), or else hipfire's daemon answers (AMD) or a mistral.rs binary is found
/// (NVIDIA, Apple Silicon). Nothing is probed for the other families, which have no engine
/// here.
pub fn rust_ready(vendor: Vendor, config: &BackendConfig) -> bool {
    let embedded = super::mistralrs::embedded_gpu_for(vendor);
    match vendor {
        Vendor::Amd => embedded || hipfire::probe(&with_hipfire_default(config)).is_ok(),
        Vendor::Nvidia | Vendor::Apple => embedded || super::mistralrs::locate(config).is_some(),
        Vendor::Gaudi | Vendor::Tpu | Vendor::Trainium | Vendor::Intel | Vendor::Cpu => false,
    }
}

/// Sets the family [`machine_vendor`] reports: `none` (or `cpu`), `nvidia`, `amd`, `apple`,
/// `gaudi`, `tpu`, `trainium` or `intel`. For a machine whose accelerator is not detected,
/// and for the tests (`.cargo/config.toml`).
pub const GPU_ENV: &str = "WEIGHT_SURGEON_GPU";

fn forced_vendor() -> Option<Vendor> {
    let forced = std::env::var(GPU_ENV).unwrap_or_default();
    match forced.trim().to_ascii_lowercase().as_str() {
        "none" | "cpu" => Some(Vendor::Cpu),
        "nvidia" => Some(Vendor::Nvidia),
        "amd" => Some(Vendor::Amd),
        "apple" => Some(Vendor::Apple),
        "gaudi" => Some(Vendor::Gaudi),
        "tpu" => Some(Vendor::Tpu),
        "trainium" => Some(Vendor::Trainium),
        "intel" => Some(Vendor::Intel),
        _ => None,
    }
}

/// The family of this machine's accelerator (see [`vendor`]), or the one [`GPU_ENV`] names.
pub fn machine_vendor() -> Vendor {
    forced_vendor().unwrap_or_else(|| vendor(gpu_names().iter().map(String::as_str)))
}

/// The configuration to run with, and why: [`auto_engine`]. An accelerator without a ready
/// engine is recommended `auto`, which fails every run with [`diagnostic`] until the engine
/// is there; a machine without an accelerator gets mistral.rs when available, else the
/// native engine.
pub fn recommend(
    vendor: Vendor,
    mistralrs: Option<&Path>,
    hipfire_up: bool,
    found: BackendConfig,
) -> (BackendConfig, String) {
    use super::mistralrs::{embedded_gpu_for, EMBEDDED};
    let mistral = |gpu: bool| match mistralrs {
        _ if gpu && embedded_gpu_for(vendor) => crate::i18n::pick(
            "mistral.rs built into surgeon (GPU)",
            "mistral.rs intégré à surgeon (GPU)",
        )
        .to_owned(),
        Some(bin) => format!("mistral.rs ({})", bin.display()),
        None => crate::i18n::pick(
            "mistral.rs built into surgeon (CPU)",
            "mistral.rs intégré à surgeon (CPU)",
        )
        .to_owned(),
    };
    let ready = match vendor {
        Vendor::Amd => embedded_gpu_for(vendor) || hipfire_up,
        Vendor::Nvidia | Vendor::Apple => embedded_gpu_for(vendor) || mistralrs.is_some(),
        _ => false,
    };
    let label = vendor.label();
    let (backend, reason) = match auto_engine(vendor, ready) {
        Ok(Backend::Native) if mistralrs.is_some() || EMBEDDED => (
            Backend::MistralRs,
            tr!(
                "no accelerator: {}",
                "aucun accélérateur : {}",
                mistral(false)
            ),
        ),
        Ok(Backend::Native) => (
            Backend::Native,
            crate::i18n::pick(
                "no accelerator: native engine (CPU, Rust)",
                "aucun accélérateur : moteur natif (CPU, Rust)",
            )
            .into(),
        ),
        Ok(Backend::Hipfire) => (
            Backend::Hipfire,
            crate::i18n::pick(
                "AMD GPU: hipfire daemon listening",
                "GPU AMD : démon hipfire en écoute",
            )
            .into(),
        ),
        Ok(engine) => (engine, format!("{label}: {}", mistral(true))),
        Err(why) => (Backend::Auto, why),
    };
    let config = BackendConfig {
        backend: Some(backend),
        batch_size: Some(1),
        ..found
    };
    (config, reason)
}

/// Probes the machine (accelerators, mistral.rs, the hipfire daemon) and recommends an
/// engine. The engines found are recorded either way, so that an explicit `--backend` finds
/// them.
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

    const EVERY: [Vendor; 8] = [
        Vendor::Nvidia,
        Vendor::Amd,
        Vendor::Apple,
        Vendor::Gaudi,
        Vendor::Tpu,
        Vendor::Trainium,
        Vendor::Intel,
        Vendor::Cpu,
    ];

    #[test]
    fn workstation_and_datacenter_names_find_their_family() {
        for (name, family_of) in [
            ("NVIDIA GeForce RTX 4090", Vendor::Nvidia),
            (
                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                Vendor::Nvidia,
            ),
            ("NVIDIA L40S", Vendor::Nvidia),
            ("NVIDIA H100 80GB HBM3", Vendor::Nvidia),
            ("NVIDIA H200", Vendor::Nvidia),
            ("NVIDIA B200", Vendor::Nvidia),
            ("NVIDIA GB200", Vendor::Nvidia),
            ("NVIDIA B300 SXM6 AC", Vendor::Nvidia),
            ("NVIDIA GPU (x8)", Vendor::Nvidia),
            ("AMD Radeon RX 7600 XT", Vendor::Amd),
            ("AMD Instinct MI250X", Vendor::Amd),
            ("AMD Instinct MI300X", Vendor::Amd),
            ("MI325X", Vendor::Amd),
            ("AMD Instinct MI355X", Vendor::Amd),
            ("Apple Silicon (unified memory)", Vendor::Apple),
            ("Apple M1", Vendor::Apple),
            ("Apple M4 Max", Vendor::Apple),
            ("Intel Gaudi 3", Vendor::Gaudi),
            ("HL-225 Gaudi 2 (Habana)", Vendor::Gaudi),
            ("Google Cloud TPU v5p-8", Vendor::Tpu),
            ("Google Cloud TPU v6e-8 (x8)", Vendor::Tpu),
            ("TPU v7 Ironwood", Vendor::Tpu),
            ("Trillium", Vendor::Tpu),
            ("AWS Trainium2 on trn2.48xlarge (x16)", Vendor::Trainium),
            ("AWS Trainium3 on trn3.48xlarge", Vendor::Trainium),
            ("AWS Inferentia2 on inf2.xlarge", Vendor::Trainium),
            ("AWS Neuron device", Vendor::Trainium),
            ("Intel(R) Arc(TM) A770 Graphics", Vendor::Intel),
            ("Intel(R) Data Center GPU Max 1550", Vendor::Intel),
            ("Intel(R) Iris(R) Xe Graphics", Vendor::Intel),
        ] {
            assert_eq!(family(name), Some(family_of), "{name}");
            assert_eq!(vendor([name]), family_of, "{name}");
        }
        for name in [
            "Microsoft Basic Display Adapter",
            "Throughput output adapter",
            "",
        ] {
            assert_eq!(family(name), None, "{name}");
        }
        assert_eq!(vendor([]), Vendor::Cpu);
    }

    #[test]
    fn the_accelerator_outranks_an_integrated_intel_gpu() {
        let igpu = "Intel(R) UHD Graphics";
        for (other, family_of) in [
            ("NVIDIA GeForce RTX 4070", Vendor::Nvidia),
            ("AMD Radeon RX 7600 XT", Vendor::Amd),
            ("Intel Gaudi 3", Vendor::Gaudi),
            ("Google Cloud TPU v5p-8", Vendor::Tpu),
            ("AWS Trainium2 on trn2.48xlarge", Vendor::Trainium),
        ] {
            assert_eq!(vendor([igpu, other]), family_of, "{other}");
        }
        assert_eq!(vendor([igpu]), Vendor::Intel);
        assert_eq!(
            vendor(["AMD Instinct MI300X", "NVIDIA H100 80GB HBM3"]),
            Vendor::Nvidia
        );
    }

    /// A fake `/sys/bus/pci/devices` and `/dev`.
    fn linux(pci: &[(&str, &str, &str)], dev: &[&str]) -> (tempfile::TempDir, LinuxSources) {
        let root = tempfile::tempdir().unwrap();
        for (address, vendor, class) in pci {
            // Windows refuses `:` in a file name; the address itself is never read.
            let device = root.path().join("pci").join(address.replace(':', "_"));
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(device.join("class"), format!("{class}\n")).unwrap();
        }
        let dev_dir = root.path().join("dev");
        std::fs::create_dir_all(&dev_dir).unwrap();
        for node in dev {
            match node.strip_suffix('/') {
                Some(folder) => std::fs::create_dir_all(dev_dir.join(folder)).unwrap(),
                None => std::fs::write(dev_dir.join(node), b"").unwrap(),
            }
        }
        let sources = LinuxSources {
            pci: root.path().join("pci"),
            dev: dev_dir,
            tpu_type: None,
            tpu_name: None,
            instance: None,
        };
        (root, sources)
    }

    #[test]
    fn linux_pci_functions_are_named_by_vendor_and_class() {
        let (_root, sources) = linux(
            &[
                ("0000:00:02.0", "0x8086", "0x030000"),
                ("0000:00:1f.0", "0x8086", "0x060100"),
                ("0000:01:00.0", "0x10de", "0x030200"),
                ("0000:02:00.0", "0x10de", "0x030200"),
                ("0000:03:00.0", "0x1002", "0x030000"),
                ("0000:04:00.0", "0x1ae0", "0x020000"),
                ("0000:05:00.0", "0x1ae0", "0x120000"),
                ("0000:06:00.0", "0x1d0f", "0x020000"),
                ("0000:07:00.0", "0x1d0f", "0x010802"),
                ("0000:08:00.0", "0x1d0f", "0x088000"),
                ("0000:09:00.0", "0x1da3", "0x120000"),
            ],
            &[],
        );
        // AMD comes from the hardware probe; gVNIC, ENA, NVMe and bridges are no accelerator.
        assert_eq!(
            linux_accelerators(&sources),
            [
                "AWS Neuron device",
                "Google Cloud TPU",
                "Intel GPU",
                "Intel Gaudi",
                "NVIDIA GPU (x2)"
            ]
        );
        let missing = LinuxSources {
            pci: sources.pci.join("absent"),
            dev: sources.dev.join("absent"),
            ..sources
        };
        assert!(linux_accelerators(&missing).is_empty());
    }

    #[test]
    fn cloud_accelerators_are_named_by_their_device_nodes_and_variables() {
        // Cloud TPU v5p VM: four chips as /dev/accelN, the type in TPU_ACCELERATOR_TYPE.
        let (_tpu, mut sources) = linux(&[], &["accel0", "accel1", "accel2", "accel3", "null"]);
        sources.tpu_type = Some("v5p-8".into());
        assert_eq!(
            linux_accelerators(&sources),
            ["Google Cloud TPU v5p-8 (x4)"]
        );
        sources.dev = sources.dev.join("absent");
        sources.tpu_type = None;
        sources.tpu_name = Some("my-tpu".into());
        assert_eq!(linux_accelerators(&sources), ["Google Cloud TPU"]);
        // trn2: the Neuron devices, named by the EC2 instance type.
        let (_trn, mut sources) = linux(&[], &["neuron0", "neuron1"]);
        sources.instance = Some("trn2.48xlarge".into());
        assert_eq!(
            linux_accelerators(&sources),
            ["AWS Trainium2 on trn2.48xlarge (x2)"]
        );
        assert_eq!(
            neuron_name(Some("inf2.xlarge")),
            "AWS Inferentia2 on inf2.xlarge"
        );
        assert_eq!(
            neuron_name(Some("trn3.48xlarge")),
            "AWS Trainium3 on trn3.48xlarge"
        );
        assert_eq!(neuron_name(Some("m7i.large")), "AWS Neuron device");
        // Gaudi by its hl nodes; the /dev/accel/ folder of an Intel NPU is not a TPU.
        let (_hl, sources) = linux(&[], &["hl0", "hl_controlD0", "accel/"]);
        assert_eq!(linux_accelerators(&sources), ["Intel Gaudi"]);
        // A kind the PCI scan saw is not counted again from its nodes.
        let (_both, sources) = linux(&[("0000:09:00.0", "0x1da3", "0x120000")], &["hl0"]);
        assert_eq!(linux_accelerators(&sources), ["Intel Gaudi"]);
    }

    #[test]
    fn auto_routes_every_family_or_fails_closed_with_its_way_out() {
        use Backend::*;
        for vendor in EVERY {
            for ready in [true, false] {
                let routed = auto_engine(vendor, ready);
                match (vendor, ready) {
                    (Vendor::Cpu, _) => assert_eq!(routed, Ok(Native)),
                    (Vendor::Nvidia | Vendor::Apple, true) => assert_eq!(routed, Ok(MistralRs)),
                    (Vendor::Amd, true) if cfg!(feature = "rocm") => {
                        assert_eq!(routed, Ok(MistralRs))
                    }
                    (Vendor::Amd, true) => assert_eq!(routed, Ok(Hipfire)),
                    _ => assert_eq!(routed, Err(diagnostic(vendor)), "{vendor:?} {ready}"),
                }
            }
        }
        let says = |vendor: Vendor, words: &[&str]| {
            let why = diagnostic(vendor);
            for word in words {
                assert!(why.contains(word), "{vendor:?} lacks {word}: {why}");
            }
            for removed in ["llama", "Vulkan"] {
                assert!(!why.contains(removed), "{vendor:?}: {why}");
            }
        };
        let remote = ["--backend openai", "--url"];
        says(
            Vendor::Nvidia,
            &["CUDA", "vLLM", "SGLang", "TGI", "TensorRT-LLM"],
        );
        says(Vendor::Nvidia, &remote);
        says(
            Vendor::Amd,
            &["hipfire", "vLLM ROCm", "SGLang ROCm", "Lemonade Server"],
        );
        says(Vendor::Amd, &remote);
        says(Vendor::Apple, &["Metal", "mlx-lm.server", "vllm-mlx"]);
        says(Vendor::Apple, &remote);
        says(
            Vendor::Tpu,
            &["XLA", "vLLM TPU", "JetStream", "MaxText", "--backend cpu"],
        );
        says(Vendor::Tpu, &remote);
        says(
            Vendor::Trainium,
            &[
                "vLLM Neuron",
                "NeuronX Distributed Inference",
                "--backend cpu",
            ],
        );
        says(Vendor::Trainium, &remote);
        for intel in [Vendor::Intel, Vendor::Gaudi] {
            says(
                intel,
                &[
                    "OpenVINO Model Server",
                    "IPEX-LLM",
                    "vLLM Intel XPU",
                    "vLLM Gaudi",
                ],
            );
            says(intel, &["--backend cpu"]);
            says(intel, &remote);
        }
        assert!(diagnostic(Vendor::Gaudi).starts_with("Intel Gaudi detected"));
    }

    #[test]
    fn auto_resolves_on_this_machine() {
        // The tests run under WEIGHT_SURGEON_GPU=none (.cargo/config.toml).
        assert_eq!(machine_vendor(), Vendor::Cpu);
        use super::super::resolve_auto;
        let none = BackendConfig::default();
        assert_eq!(
            resolve_auto(Backend::Auto, false, &none),
            Ok(Backend::Native)
        );
        assert_eq!(
            resolve_auto(Backend::Auto, true, &none),
            Ok(Backend::MistralRs),
            "a GGUF on the CPU: mistral.rs reads it"
        );
        assert_eq!(
            resolve_auto(Backend::Hipfire, true, &none),
            Ok(Backend::Hipfire)
        );
        for vendor in EVERY {
            if gpu_engine(vendor).is_none() {
                assert!(!rust_ready(vendor, &none), "{vendor:?}");
            }
        }
    }

    #[test]
    fn an_accelerator_is_never_recommended_the_cpu() {
        let bin = Path::new("mistralrs.exe");
        let pick = |vendor, mistral, up| recommend(vendor, mistral, up, Default::default());
        let amd = match crate::backend::mistralrs::embedded_gpu_for(Vendor::Amd) {
            true => Backend::MistralRs,
            false => Backend::Hipfire,
        };
        assert_eq!(pick(Vendor::Amd, None, true).0.backend, Some(amd));
        assert_eq!(
            pick(Vendor::Nvidia, Some(bin), true).0.backend,
            Some(Backend::MistralRs),
            "hipfire is for AMD GPUs only"
        );
        // Not ready, or no engine here: auto, which fails each run with the way out.
        for vendor in EVERY.into_iter().filter(|v| *v != Vendor::Cpu) {
            if crate::backend::mistralrs::embedded_gpu_for(vendor) {
                continue;
            }
            let (config, why) = pick(vendor, None, false);
            assert_eq!(config.backend, Some(Backend::Auto), "{vendor:?}");
            assert_eq!(config.batch_size, Some(1));
            assert_eq!(why, diagnostic(vendor));
        }
        let cpu = |mistral| pick(Vendor::Cpu, mistral, false).0.backend;
        assert_eq!(cpu(Some(bin)), Some(Backend::MistralRs));
        if !crate::backend::mistralrs::EMBEDDED {
            assert_eq!(cpu(None), Some(Backend::Native), "no accelerator: the CPU");
        }
    }

    #[test]
    fn an_embedded_gpu_serves_its_own_family_only() {
        let built = [
            (Vendor::Nvidia, cfg!(feature = "cuda")),
            (Vendor::Apple, cfg!(feature = "metal")),
            (Vendor::Amd, cfg!(feature = "rocm")),
        ];
        for vendor in EVERY {
            let expected = built.iter().any(|(v, on)| *v == vendor && *on);
            assert_eq!(
                crate::backend::mistralrs::embedded_gpu_for(vendor),
                expected,
                "{vendor:?}"
            );
        }
        // A ROCm build runs an AMD GPU in process: no hipfire daemon needed.
        let amd = recommend(Vendor::Amd, None, false, Default::default())
            .0
            .backend;
        let expected = match cfg!(feature = "rocm") {
            true => Backend::MistralRs,
            false => Backend::Auto,
        };
        assert_eq!(amd, Some(expected));
    }

    #[test]
    fn mistralrs_found_is_recorded_and_recommended_without_an_accelerator() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("mistralrs-server");
        std::fs::write(&bin, b"").unwrap();
        let user = BackendConfig {
            mistralrs_bin: Some(bin.clone()),
            ..Default::default()
        };
        let report = detect_hardware_and_backends(&user);
        assert_eq!(report.recommended.mistralrs_bin, Some(bin));
        // WEIGHT_SURGEON_GPU=none: no accelerator, mistral.rs found.
        assert_eq!(report.vendor, Vendor::Cpu);
        assert_eq!(report.target, Some(Backend::Native));
        assert_eq!(report.recommended.backend, Some(Backend::MistralRs));
    }
}
