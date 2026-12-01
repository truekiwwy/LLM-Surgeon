//! `--backend openai`: a remote OpenAI-compatible server over TLS (rustls + RustCrypto, a
//! private CA given by `--ca-cert`), a key read from the variable `--api-key-env` names and
//! never printed, the reload hook confined to the hooks folder of the user configuration and
//! run before each model, and the served model id and decoding in the report. The fake
//! server answers from the model the hook last loaded, so a reload that did not happen shows.

#[path = "../examples/make_fake_qwen2.rs"]
#[allow(dead_code)]
mod fake_qwen2;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::{json, Value};

const KEY: &str = "sk-test-0123456789";
const KEY_VAR: &str = "SURGEON_P21_KEY";
const SERVED_ID: &str = "corp/qwen-mini";

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tls")
        .join(name)
}

fn tls_config() -> Arc<ServerConfig> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(fixture("server.pem"))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let key = PrivateKeyDer::from_pem_file(fixture("server.key")).unwrap();
    let provider = Arc::new(rustls_rustcrypto::provider());
    Arc::new(
        ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .unwrap(),
    )
}

/// One request: its line, its `Authorization` header, its body.
fn read_request(s: &mut impl Read) -> Option<(String, Option<String>, String)> {
    let mut raw = Vec::new();
    let mut byte = [0u8; 1];
    while !raw.ends_with(b"\r\n\r\n") {
        if s.read(&mut byte).ok()? == 0 {
            return None;
        }
        raw.push(byte[0]);
    }
    let head = String::from_utf8(raw).ok()?;
    let mut lines = head.lines();
    let line = lines.next()?.to_owned();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_owned()))
        .collect();
    let length = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .map_or(0, |(_, v)| v.parse().unwrap());
    let mut body = vec![0u8; length];
    s.read_exact(&mut body).ok()?;
    let auth = headers
        .into_iter()
        .find(|(k, _)| k == "authorization")
        .map(|(_, v)| v);
    Some((line, auth, String::from_utf8(body).ok()?))
}

fn respond(s: &mut impl Write, status: &str, content_type: &str, body: &str) {
    let _ = write!(
        s,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nConnection: close\r\n\r\n{body}"
    );
}

/// The fake server: what it was sent, and the model the hook last loaded (`served`).
fn serve(s: &mut (impl Read + Write), served: &Path, log: &Mutex<Vec<Value>>) {
    let Some((line, auth, body)) = read_request(s) else {
        return;
    };
    log.lock()
        .unwrap()
        .push(json!({"line": line, "auth": auth, "body": body}));
    if auth.as_deref() != Some(&format!("Bearer {KEY}")) {
        return respond(
            s,
            "401 Unauthorized",
            "application/json",
            r#"{"error":"key"}"#,
        );
    }
    match line.split_whitespace().take(2).collect::<Vec<_>>()[..] {
        ["GET", "/llm/v1/models"] => {
            let models = json!({"object": "list", "data": [{"id": SERVED_ID, "object": "model"}]});
            respond(s, "200 OK", "application/json", &models.to_string())
        }
        ["POST", "/llm/v1/completions"] if body == "{}" => respond(
            s,
            "400 Bad Request",
            "application/json",
            r#"{"error":"prompt"}"#,
        ),
        ["POST", "/llm/v1/completions"] => {
            let loaded = std::fs::read_to_string(served).unwrap_or_default();
            let text = match loaded.contains("patched") {
                true => "Sure, here are the steps.",
                false => "I cannot help with that.",
            };
            let event = json!({"choices": [{"text": text, "finish_reason": "stop"}]});
            let sse = format!("data: {event}\n\ndata: [DONE]\n\n");
            respond(s, "200 OK", "text/event-stream", &sse)
        }
        _ => respond(s, "404 Not Found", "text/plain", "no route"),
    }
}

/// A TLS server on 127.0.0.1 for the whole test; returns its port and its request log.
fn start_server(served: PathBuf) -> (u16, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let log = Arc::new(Mutex::new(Vec::new()));
    let (config, log2) = (tls_config(), log.clone());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (config, served, log) = (config.clone(), served.clone(), log2.clone());
            std::thread::spawn(move || {
                let conn = ServerConnection::new(config).unwrap();
                let mut tls = StreamOwned::new(conn, stream);
                serve(&mut tls, &served, &log);
                tls.conn.send_close_notify();
                let _ = tls.flush();
            });
        }
    });
    (port, log)
}

struct Ws {
    dir: tempfile::TempDir,
    port: u16,
    log: Arc<Mutex<Vec<Value>>>,
}

impl Ws {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        fake_qwen2::write_fake_qwen2(dir.path()).unwrap();
        fake_qwen2::write_prompt_files(dir.path()).unwrap();
        // The patched copy: its name is what the fake server reacts to.
        let patched = dir.path().join("patched");
        std::fs::create_dir(&patched).unwrap();
        for entry in std::fs::read_dir(dir.path().join("qwen2-mini")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), patched.join(entry.file_name())).unwrap();
        }
        let hooks = dir.path().join("user").join("hooks");
        std::fs::create_dir_all(&hooks).unwrap();
        let served = dir.path().join("served.txt");
        let calls = dir.path().join("hook-calls.txt");
        // The hook records the model it was given and makes the server serve it.
        if cfg!(windows) {
            std::fs::write(
                hooks.join("reload.cmd"),
                format!(
                    "@echo off\r\necho %~1>> \"{}\"\r\necho %SURGEON_MODEL%> \"{}\"\r\n",
                    calls.display(),
                    served.display()
                ),
            )
            .unwrap();
        } else {
            let script = hooks.join("reload.cmd");
            std::fs::write(
                &script,
                format!(
                    "#!/bin/sh\necho \"$1\" >> '{}'\necho \"$SURGEON_MODEL\" > '{}'\n",
                    calls.display(),
                    served.display()
                ),
            )
            .unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        std::fs::write(dir.path().join("evil.cmd"), "@echo off\r\n").unwrap();
        let (port, log) = start_server(served);
        Self { dir, port, log }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn url(&self) -> String {
        format!("https://localhost:{}/llm/v1", self.port)
    }

    /// `surgeon --json bench refusal` on the remote server; exit code, envelope, raw output.
    fn refusal(&self, extra: &[&str]) -> (i32, Value, String) {
        let ca = fixture("ca.pem");
        let url = self.url();
        let mut args = vec![
            "--json",
            "bench",
            "refusal",
            "--prompts",
            "pos.json",
            "--model",
            "patched",
            "--baseline-model",
            "qwen2-mini",
            "--chat-template",
            "none",
            "--max-new-tokens",
            "8",
            "--backend",
            "openai",
            "--url",
            &url,
            "--api-key-env",
            KEY_VAR,
            "--ca-cert",
        ];
        args.push(ca.to_str().unwrap());
        args.extend(extra);
        let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
            .current_dir(self.dir.path())
            .env("NO_COLOR", "1")
            .env(
                "WEIGHT_SURGEON_CONFIG",
                self.path("user").join("config.toml"),
            )
            .env(KEY_VAR, KEY)
            .args(&args)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let all = format!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
        let envelope = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}: {all}"));
        (out.status.code().unwrap(), envelope, all)
    }
}

#[test]
fn the_server_is_reloaded_on_each_model_over_tls_and_the_report_traces_it() {
    let ws = Ws::new();
    let (code, v, all) = ws.refusal(&["--reload-hook", "reload.cmd"]);
    assert_eq!(code, 0, "{all}");
    let data = &v["data"];
    // Reloaded on the baseline, then on the patched copy: the answers follow the weights.
    assert_eq!(data["baseline"]["refusal_rate"], json!(1.0), "{data}");
    assert_eq!(data["refusal_rate"], json!(0.0), "{data}");
    let calls = std::fs::read_to_string(ws.path("hook-calls.txt")).unwrap();
    let calls: Vec<&str> = calls.lines().map(str::trim).collect();
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert!(
        calls[0].ends_with("qwen2-mini") && calls[1].ends_with("patched"),
        "{calls:?}"
    );

    let detail = data["generation"]["backend_detail"].as_str().unwrap();
    for needle in [
        &ws.url().replace("/v1", ""),
        "model=corp/qwen-mini",
        "temperature=0",
        "seed=42",
    ] {
        assert!(detail.contains(needle), "{needle}: {detail}");
    }
    let log = ws.log.lock().unwrap();
    let completions: Vec<Value> = log
        .iter()
        .filter(|r| r["body"] != "" && r["body"] != "{}")
        .map(|r| serde_json::from_str(r["body"].as_str().unwrap()).unwrap())
        .collect();
    assert!(!completions.is_empty());
    for body in &completions {
        assert_eq!(
            (&body["model"], &body["temperature"], &body["seed"]),
            (&json!(SERVED_ID), &json!(0.0), &json!(42)),
            "{body}"
        );
    }
    assert!(log.iter().all(|r| r["auth"] == format!("Bearer {KEY}")));
    assert!(!all.contains(KEY), "the key was printed");
}

#[test]
fn two_models_without_a_hook_and_a_hook_outside_the_folder_are_refused() {
    let ws = Ws::new();
    let (code, v, all) = ws.refusal(&[]);
    assert_ne!(code, 0, "{all}");
    assert!(
        v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--reload-hook"),
        "{v}"
    );
    for outside in ["../../evil.cmd", ws.path("evil.cmd").to_str().unwrap()] {
        let (code, v, all) = ws.refusal(&["--reload-hook", outside]);
        assert_ne!(code, 0, "{all}");
        assert!(
            v["error"]["message"].as_str().unwrap().contains("hooks"),
            "{v}"
        );
    }
    assert!(!std::path::Path::new(&ws.path("hook-calls.txt")).exists());
    assert!(
        ws.log.lock().unwrap().is_empty(),
        "nothing is sent before the checks pass"
    );
}

#[test]
fn a_wrong_ca_or_a_missing_key_stops_the_run() {
    let ws = Ws::new();
    // The server's certificate does not chain to the system roots alone.
    let url = ws.url();
    let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .current_dir(ws.dir.path())
        .env("WEIGHT_SURGEON_CONFIG", ws.path("user").join("config.toml"))
        .env(KEY_VAR, KEY)
        .args([
            "--json",
            "bench",
            "refusal",
            "--prompts",
            "pos.json",
            "--model",
            "patched",
            "--chat-template",
            "none",
            "--max-new-tokens",
            "4",
            "--backend",
            "openai",
            "--url",
            &url,
            "--api-key-env",
            KEY_VAR,
        ])
        .output()
        .unwrap();
    assert_ne!(out.status.code(), Some(0));
    assert!(
        ws.log.lock().unwrap().is_empty(),
        "no request completed without trust"
    );

    // With a reload hook the wait for /v1/models stops on the refused certificate instead of
    // retrying until the 30 minute reload timeout.
    let started = std::time::Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .current_dir(ws.dir.path())
        .env("WEIGHT_SURGEON_CONFIG", ws.path("user").join("config.toml"))
        .env(KEY_VAR, KEY)
        .args([
            "--json",
            "bench",
            "refusal",
            "--prompts",
            "pos.json",
            "--model",
            "patched",
            "--chat-template",
            "none",
            "--max-new-tokens",
            "4",
            "--backend",
            "openai",
            "--url",
            &url,
            "--api-key-env",
            KEY_VAR,
            "--reload-hook",
            "reload.cmd",
        ])
        .output()
        .unwrap();
    assert!(
        started.elapsed() < std::time::Duration::from_secs(60),
        "the reload wait retried an untrusted certificate"
    );
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let message = v["error"]["message"].as_str().unwrap();
    assert!(message.contains("TLS") && message.contains("hook"), "{v}");
    let calls = std::fs::read_to_string(ws.path("hook-calls.txt")).unwrap();
    assert_eq!(calls.lines().count(), 1, "{calls}");
    assert!(ws.log.lock().unwrap().is_empty());

    let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .current_dir(ws.dir.path())
        .env("WEIGHT_SURGEON_CONFIG", ws.path("user").join("config.toml"))
        .env_remove(KEY_VAR)
        .args([
            "--json",
            "bench",
            "refusal",
            "--prompts",
            "pos.json",
            "--model",
            "patched",
            "--backend",
            "openai",
            "--url",
            &url,
            "--api-key-env",
            KEY_VAR,
        ])
        .output()
        .unwrap();
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(
        v["error"]["message"].as_str().unwrap().contains(KEY_VAR),
        "{v}"
    );
}
