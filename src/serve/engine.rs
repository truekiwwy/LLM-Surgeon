//! The mistral.rs server surgeon runs for agents (`surgeon serve`, `surgeon mcp`): started on
//! a fixed loopback port with a placement computed for the selected model, restarted on the
//! same model after each weight write (an engine reads its weights once, at load), stopped
//! with surgeon.
//!
//! ```text
//! select(model) -> footprint (weight files) + free VRAM (probe) + available RAM -> plan
//!               -> stop the running engine -> spawn `mistralrs serve` (placement flags,
//!                  ROCm defaults in the environment, log file, dies with its thread)
//!               -> GET /v1/models until 200 (child alive, timeout)
//! reload()      -> the same command again (a write changed the weights on disk)
//! Drop          -> ChildGuard kills and reaps the engine
//! ```

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use super::placement::{self, Footprint, Mode, Placement};
use crate::eval::command::ChildGuard;
use crate::eval::http;
use crate::hardware::HardwareProbe;

/// Runtime defaults for the ROCm build of mistral.rs (an explicit value in the environment
/// wins): decode graphs and prompt lookup on, WSL2's /dev/dxg detected, one hardware queue
/// (graph replay is corrupted when HIP reuses queues).
const ENGINE_ENV: [(&str, &str); 4] = [
    ("MISTRALRS_CUDA_GRAPHS", "1"),
    ("MISTRALRS_PROMPT_LOOKUP", "5"),
    ("HSA_ENABLE_DXG_DETECTION", "1"),
    ("GPU_MAX_HW_QUEUES", "1"),
];
const LOG_TAIL_BYTES: u64 = 8 * 1024;

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub binary: PathBuf,
    pub port: u16,
    /// mistral.rs device of the GPU layers: `hip:0` (ROCm build) or `cuda:0`.
    pub gpu_device: String,
    pub log: PathBuf,
    pub startup_timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct SelectOptions {
    pub max_seq_len: usize,
    pub isq: Option<String>,
}

struct Running {
    child: ChildGuard,
    model: PathBuf,
    footprint: Footprint,
    placement: Placement,
    select: SelectOptions,
    load_seconds: f64,
}

pub struct Supervisor {
    opts: EngineOptions,
    running: Option<Running>,
    /// Weight writes and reloads, oldest first.
    history: Vec<Value>,
}

/// The merged file of a split GGUF once `apply` made it, else `path` itself.
fn merged_if_any(path: &Path) -> PathBuf {
    crate::patch::gguf::merge::merged_path(path)
        .filter(|m| m.is_file())
        .unwrap_or_else(|| path.to_path_buf())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Free and total VRAM of the first GPU: the hardware probe (NVML, amdgpu sysfs), else on a
/// ROCm build a child `surgeon engine-vram` (WSL2 has no sysfs for the card, and a HIP context
/// kept in this process would hold VRAM the engine needs).
pub fn free_vram(probe: &dyn HardwareProbe) -> Option<(u64, u64)> {
    if let Some(gpu) = probe
        .gpus()
        .ok()
        .and_then(|g| g.into_iter().max_by_key(|g| g.free_vram_bytes))
    {
        return Some((gpu.free_vram_bytes, gpu.total_vram_bytes));
    }
    if !cfg!(feature = "rocm") {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    let out = crate::process::command(exe)
        .arg("engine-vram")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    Some((v["free"].as_u64()?, v["total"].as_u64()?))
}

/// `surgeon engine-vram`: free and total bytes of HIP device 0 as JSON, for [`free_vram`].
#[cfg(feature = "rocm")]
pub fn print_hip_vram() -> Result<String, String> {
    let device = candle_core::Device::new_hip(0).map_err(|e| e.to_string())?;
    let hip = device.as_hip_device().map_err(|e| e.to_string())?;
    let (free, total) = hip
        .cuda_stream()
        .context()
        .mem_get_info()
        .map_err(|e| format!("{e:?}"))?;
    Ok(json!({ "free": free, "total": total }).to_string())
}

#[cfg(not(feature = "rocm"))]
pub fn print_hip_vram() -> Result<String, String> {
    Err("this build of surgeon has no ROCm support".into())
}

/// The one engine of this process, shared by the MCP tools and the HTTP control plane.
static ENGINE: Mutex<Option<Supervisor>> = Mutex::new(None);
static OPTIONS: Mutex<Option<EngineOptions>> = Mutex::new(None);
/// Set by [`shutdown`]: a load in progress gives up instead of holding the engine lock.
static STOPPING: AtomicBool = AtomicBool::new(false);

pub const DEFAULT_PORT: u16 = 8081;
pub const DEFAULT_MAX_SEQ_LEN: usize = 32768;

/// Sets the engine of this process (`--engine-port`, `--mistralrs-bin`); before any use.
pub fn configure(opts: EngineOptions) {
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = Some(opts);
}

/// `--mistralrs-bin`, else the user's backend configuration, `$MISTRALRS_DIR` or the PATH.
pub fn options(binary: Option<PathBuf>, port: u16) -> Result<EngineOptions, String> {
    let binary = match binary {
        Some(bin) => bin,
        None => {
            let config = crate::backend::config::load_user_config().unwrap_or_default();
            crate::backend::mistralrs::locate(&config)
                .ok_or_else(|| crate::backend::mistralrs::not_found(&config))?
        }
    };
    let log = crate::backend::config::models_dir()
        .and_then(|d| d.parent().map(Path::to_path_buf))
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("mistralrs-engine-{port}.log"));
    Ok(EngineOptions {
        binary,
        port,
        gpu_device: if cfg!(feature = "cuda") {
            "cuda:0"
        } else {
            "hip:0"
        }
        .into(),
        log,
        startup_timeout: Duration::from_secs(900),
    })
}

/// Runs `f` on the engine of this process, created on first use.
pub fn with<R>(f: impl FnOnce(&mut Supervisor) -> R) -> Result<R, String> {
    let mut engine = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    if engine.is_none() {
        let configured = OPTIONS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let opts = match configured {
            Some(opts) => opts,
            None => options(None, DEFAULT_PORT)?,
        };
        *engine = Some(Supervisor::new(opts));
    }
    match engine.as_mut() {
        Some(supervisor) => Ok(f(supervisor)),
        None => Err("no engine".into()),
    }
}

/// The engine's port for the proxy, without waiting for a load in progress.
pub fn proxy_port() -> u16 {
    OPTIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(DEFAULT_PORT, |o| o.port)
}

/// Stops the engine (end of `surgeon serve` or `surgeon mcp`).
pub fn shutdown() {
    STOPPING.store(true, Ordering::SeqCst);
    let engine = ENGINE.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(engine);
}

/// After a tool wrote the weights of `model`: the history records it, and an engine serving
/// that model restarts on the new weights. Returns the reload report, if any.
pub fn after_write(tool: &str, model: Option<&Path>, ok: bool) -> Option<Value> {
    let mut engine = ENGINE.lock().unwrap_or_else(|e| e.into_inner());
    let supervisor = engine.as_mut()?;
    supervisor.record(json!({
        "at": unix_now(),
        "event": tool,
        "model": model,
        "ok": ok,
    }));
    if !ok || !model.is_some_and(|m| supervisor.serves(m)) {
        return None;
    }
    Some(match supervisor.reload(tool) {
        Ok(status) => json!({ "reloaded": true, "engine": status["engine"] }),
        Err(e) => json!({ "reloaded": false, "error": e }),
    })
}

impl Supervisor {
    pub fn new(opts: EngineOptions) -> Self {
        Self {
            opts,
            running: None,
            history: Vec::new(),
        }
    }

    pub fn port(&self) -> u16 {
        self.opts.port
    }

    pub fn is_running(&self) -> bool {
        self.running.is_some()
    }

    /// Whether the engine serves `path` (the file or folder selected, a file inside it, or a
    /// split GGUF whose merged file it serves).
    pub fn serves(&self, path: &Path) -> bool {
        let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let path = merged_if_any(path);
        self.running.as_ref().is_some_and(|r| {
            let (served, path) = (canon(&r.model), canon(&path));
            path == served || path.starts_with(&served) || served.starts_with(&path)
        })
    }

    /// Plans the placement of `model` from the memory free now and (re)starts the engine on it.
    pub fn select(
        &mut self,
        model: &Path,
        select: SelectOptions,
        probe: &dyn HardwareProbe,
    ) -> Result<Value, String> {
        let model = std::path::absolute(model).map_err(|e| e.to_string())?;
        // The engine's own VRAM is free again once it is stopped.
        self.stop();
        let footprint = placement::footprint(&model)?;
        let vram = free_vram(probe);
        let ram = probe
            .system_ram()
            .map_err(|e| e.to_string())?
            .available_bytes;
        let placement = placement::plan(
            &footprint,
            vram.map(|(free, _)| free),
            ram,
            select.max_seq_len,
            select.isq.as_deref(),
        )?;
        self.start(model, footprint, placement, select)?;
        Ok(self.status())
    }

    /// Restarts the engine on the model it serves, after its weights changed on disk.
    pub fn reload(&mut self, reason: &str) -> Result<Value, String> {
        let Some(running) = self.running.take() else {
            return Err("no engine is running: select a model first".into());
        };
        let Running {
            child,
            model,
            footprint,
            placement,
            select,
            ..
        } = running;
        drop(child);
        // A patched split GGUF lives in its merged file from then on.
        let merged = merged_if_any(&model);
        let (model, footprint) = match merged != model {
            true => (merged.clone(), placement::footprint(&merged)?),
            false => (model, footprint),
        };
        let started = Instant::now();
        self.start(model.clone(), footprint, placement, select)?;
        self.history.push(json!({
            "at": unix_now(),
            "event": "reload",
            "reason": reason,
            "model": model,
            "seconds": started.elapsed().as_secs_f64(),
        }));
        Ok(self.status())
    }

    /// Records a weight write (patch, rollback...) in the history shown by `status`.
    pub fn record(&mut self, event: Value) {
        self.history.push(event);
    }

    pub fn stop(&mut self) {
        self.running = None;
    }

    fn command(&self, model: &Path, placement: &Placement) -> std::process::Command {
        let mut cmd = crate::process::command(&self.opts.binary);
        cmd.args(["serve", "-p", &self.opts.port.to_string()]);
        cmd.args(placement.engine_args(&self.opts.gpu_device));
        match model.is_dir() {
            true => cmd.arg("-m").arg(model),
            false => cmd.arg("-f").arg(model),
        };
        for (key, value) in ENGINE_ENV {
            if std::env::var_os(key).is_none() {
                cmd.env(key, value);
            }
        }
        cmd
    }

    fn start(
        &mut self,
        model: PathBuf,
        footprint: Footprint,
        placement: Placement,
        select: SelectOptions,
    ) -> Result<(), String> {
        if http::request(
            self.opts.port,
            "GET",
            "/health",
            None,
            None,
            Duration::from_millis(300),
        )
        .is_ok()
        {
            return Err(format!(
                "port {} already answers: another engine runs there (--engine-port)",
                self.opts.port
            ));
        }
        if let Some(dir) = self.opts.log.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.opts.log)
            .map_err(|e| format!("{}: {e}", self.opts.log.display()))?;
        let mut cmd = self.command(&model, &placement);
        cmd.stdin(Stdio::null())
            .stdout(log.try_clone().map_err(|e| e.to_string())?)
            .stderr(log);
        let started = Instant::now();
        let mut child = ChildGuard(
            crate::kernel::child::spawn_owned(cmd)
                .map_err(|e| format!("{}: {e}", self.opts.binary.display()))?,
        );
        loop {
            if let Ok(Some(status)) = child.0.try_wait() {
                return Err(format!(
                    "mistral.rs exited ({status}) while loading {}:\n{}",
                    model.display(),
                    self.log_tail()
                ));
            }
            let ready = http::request(
                self.opts.port,
                "GET",
                "/v1/models",
                None,
                None,
                Duration::from_secs(2),
            );
            if matches!(ready, Ok((200, _))) {
                break;
            }
            if STOPPING.load(Ordering::SeqCst) {
                return Err("surgeon is stopping".into());
            }
            if started.elapsed() > self.opts.startup_timeout {
                return Err(format!(
                    "mistral.rs not ready after {} s:\n{}",
                    self.opts.startup_timeout.as_secs(),
                    self.log_tail()
                ));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        self.running = Some(Running {
            child,
            model,
            footprint,
            placement,
            select,
            load_seconds: started.elapsed().as_secs_f64(),
        });
        Ok(())
    }

    fn log_tail(&self) -> String {
        use std::io::{Read, Seek, SeekFrom};
        let Ok(mut file) = File::open(&self.opts.log) else {
            return String::new();
        };
        let len = file.metadata().map_or(0, |m| m.len());
        let _ = file.seek(SeekFrom::Start(len.saturating_sub(LOG_TAIL_BYTES)));
        let mut tail = String::new();
        let _ = file.read_to_string(&mut tail);
        tail
    }

    pub fn status(&self) -> Value {
        let engine = match &self.running {
            None => json!({ "state": "stopped" }),
            Some(r) => json!({
                "state": "running",
                "pid": r.child.0.id(),
                "model": r.model,
                "format": r.footprint.format,
                "parameters": r.footprint.parameters,
                "split_parts": r.footprint.split_parts,
                "placement": r.placement,
                "layout": r.placement.describe(),
                "max_seq_len": r.placement.max_seq_len,
                "load_seconds": r.load_seconds,
                "gpu_only": r.placement.mode == Mode::Gpu,
            }),
        };
        json!({
            "engine": engine,
            "binary": self.opts.binary,
            "port": self.opts.port,
            "log": self.opts.log,
            "history": self.history,
        })
    }
}
