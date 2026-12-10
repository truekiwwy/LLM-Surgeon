//! `surgeon serve`: the MCP tools over HTTP and the relay to the supervised engine. The
//! default tests need no GPU nor engine; `serve_drives_a_real_engine_end_to_end` (ignored)
//! runs mistral.rs on a real model:
//!
//! ```text
//! SURGEON_E2E_MODEL=~/models/Qwen2.5-3B-Instruct MISTRALRS_BIN=.../mistralrs \
//!   cargo test --test p30_serve -- --ignored
//! ```

#[path = "../examples/make_fake_qwen2.rs"]
#[allow(dead_code)]
mod fake_qwen2;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn http(
    port: u16,
    method: &str,
    path: &str,
    key: Option<&str>,
    body: Option<&Value>,
) -> (u16, Value) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(900)))
        .unwrap();
    let body = body.map(Value::to_string).unwrap_or_default();
    let auth = key
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n{auth}Connection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut text = String::new();
    stream.read_to_string(&mut text).unwrap();
    let status = text[9..12].parse().unwrap();
    let json = text.split_once("\r\n\r\n").map_or(Value::Null, |(_, b)| {
        serde_json::from_str(b).unwrap_or(Value::Null)
    });
    (status, json)
}

fn start(dir: &Path, engine_port: u16, mistralrs: &str, extra: &[&str]) -> Server {
    let port = free_port();
    let child = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .args(["serve", "--port", &port.to_string()])
        .args(["--engine-port", &engine_port.to_string()])
        .args(["--mistralrs-bin", mistralrs])
        .args(["--allow-dir", dir.to_str().unwrap()])
        .args(extra)
        .current_dir(dir)
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let server = Server { child, port };
    let deadline = Instant::now() + Duration::from_secs(30);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(Instant::now() < deadline, "surgeon serve did not listen");
        std::thread::sleep(Duration::from_millis(50));
    }
    server
}

#[test]
fn the_control_plane_answers_without_an_engine() {
    let dir = tempfile::tempdir().unwrap();
    fake_qwen2::write_fake_qwen2(dir.path()).unwrap();
    let server = start(dir.path(), free_port(), "/nonexistent/mistralrs", &[]);
    let port = server.port;

    let (status, health) = http(port, "GET", "/health", None, None);
    assert_eq!((status, health["status"].as_str()), (200, Some("ok")));
    let (status, state) = http(port, "GET", "/v1/surgeon/status", None, None);
    assert_eq!(
        (status, state["engine"]["state"].as_str()),
        (200, Some("stopped"))
    );

    // Any MCP tool, by name, and the named routes.
    let (status, doctor) = http(
        port,
        "POST",
        "/v1/surgeon/tools/surgeon_doctor",
        None,
        Some(&json!({})),
    );
    assert_eq!(
        (status, doctor["command"].as_str()),
        (200, Some("doctor")),
        "{doctor}"
    );
    let (status, inspect) = http(
        port,
        "POST",
        "/v1/surgeon/inspect",
        None,
        Some(&json!({"model": "qwen2-mini", "max_seq_len": 512})),
    );
    assert_eq!(status, 200, "{inspect}");
    assert_eq!(inspect["inspect"]["command"], "inspect");
    let placement = &inspect["placement"]["data"]["placement"];
    assert_eq!(placement["total_layers"], 4, "{inspect}");
    assert!(["gpu", "hybrid", "cpu"].contains(&placement["mode"].as_str().unwrap()));

    // A tool error is a 422 with the envelope; the sandbox holds over HTTP too.
    let (status, outside) = http(
        port,
        "POST",
        "/v1/surgeon/select",
        None,
        Some(&json!({"model": "/elsewhere/model", "plan_only": true})),
    );
    assert_eq!(
        (status, outside["error"]["kind"].as_str()),
        (422, Some("path_not_allowed"))
    );

    // No engine yet: the OpenAI routes say so instead of hanging.
    let chat = json!({"model": "default", "messages": [{"role": "user", "content": "hi"}]});
    assert_eq!(
        http(port, "POST", "/v1/chat/completions", None, Some(&chat)).0,
        503
    );
    assert_eq!(http(port, "POST", "/v1/surgeon/nothing", None, None).0, 404);
    assert_eq!(http(port, "GET", "/v1/surgeon/select", None, None).0, 404);
    let mut raw = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        raw,
        "POST /v1/surgeon/select HTTP/1.1\r\nContent-Length: 3\r\n\r\n[1]"
    )
    .unwrap();
    let mut answer = String::new();
    raw.read_to_string(&mut answer).unwrap();
    assert!(answer.starts_with("HTTP/1.1 400"), "{answer}");
}

#[test]
fn a_key_guards_every_route_and_the_network_needs_one() {
    let dir = tempfile::tempdir().unwrap();
    let server = start(
        dir.path(),
        free_port(),
        "/nonexistent/mistralrs",
        &["--api-key", "s3cret"],
    );
    assert_eq!(http(server.port, "GET", "/health", None, None).0, 401);
    assert_eq!(
        http(server.port, "GET", "/health", Some("wrong"), None).0,
        401
    );
    assert_eq!(
        http(server.port, "GET", "/health", Some("s3cret"), None).0,
        200
    );

    let refused = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .args([
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            &free_port().to_string(),
        ])
        .args(["--mistralrs-bin", "/nonexistent/mistralrs"])
        .env_remove("SURGEON_SERVE_API_KEY")
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--api-key"));
}

#[cfg(unix)]
#[test]
fn ctrl_c_stops_the_server() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = start(dir.path(), free_port(), "/nonexistent/mistralrs", &[]);
    let pid = server.child.id().to_string();
    assert!(Command::new("kill")
        .args(["-INT", &pid])
        .status()
        .unwrap()
        .success());
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            assert!(status.success(), "{status}");
            break;
        }
        assert!(Instant::now() < deadline, "still running 10 s after SIGINT");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Processes whose command line holds `needle` (Linux /proc).
#[cfg(target_os = "linux")]
fn processes_with(needle: &str) -> Vec<u32> {
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| {
            std::fs::read(format!("/proc/{pid}/cmdline"))
                .map(|c| {
                    String::from_utf8_lossy(&c)
                        .replace('\0', " ")
                        .contains(needle)
                })
                .unwrap_or(false)
        })
        .collect()
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a GPU, mistral.rs and a model: SURGEON_E2E_MODEL and MISTRALRS_BIN"]
fn serve_drives_a_real_engine_end_to_end() {
    let model = std::env::var("SURGEON_E2E_MODEL").expect("SURGEON_E2E_MODEL");
    let mistralrs = std::env::var("MISTRALRS_BIN").expect("MISTRALRS_BIN");
    let model = Path::new(&model);
    let root = model.parent().unwrap();
    let engine_port = free_port();
    let started = Instant::now();
    let mut server = start(root, engine_port, &mistralrs, &[]);
    let port = server.port;

    let (status, selected) = http(
        port,
        "POST",
        "/v1/surgeon/select",
        None,
        Some(&json!({"model": model, "max_seq_len": 8192})),
    );
    assert_eq!(status, 200, "{selected}");
    let engine = &selected["data"]["engine"];
    assert_eq!(engine["state"], "running", "{selected}");
    assert_eq!(engine["placement"]["mode"], "gpu", "{selected}");
    let pid = engine["pid"].as_u64().unwrap();
    assert!(Path::new(&format!("/proc/{pid}")).exists());
    eprintln!(
        "select: {} in {:.1} s",
        engine["layout"],
        started.elapsed().as_secs_f64()
    );

    let (status, inspect) = http(
        port,
        "POST",
        "/v1/surgeon/inspect",
        None,
        Some(&json!({"model": model})),
    );
    assert_eq!(status, 200, "{inspect}");
    assert_eq!(
        inspect["placement"]["data"]["footprint"]["layer_bytes"]
            .as_array()
            .unwrap()
            .len(),
        36
    );

    let chat = json!({"model": "default", "temperature": 0, "max_tokens": 16,
        "messages": [{"role": "user", "content": "Repeat exactly: The sum of three consecutive even integers is 162."}]});
    let (status, reply) = http(port, "POST", "/v1/chat/completions", None, Some(&chat));
    assert_eq!(status, 200, "{reply}");
    let content = reply["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content.contains("162"), "{content}");

    // bench logits on two dumps of the same model: identical, KL 0.
    std::fs::write(
        root.join("e2e-prompts.json"),
        json!(["Hello", "2 + 2 ="]).to_string(),
    )
    .unwrap();
    for out in ["e2e-a.safetensors", "e2e-b.safetensors"] {
        let (status, dump) = http(
            port,
            "POST",
            "/v1/surgeon/bench",
            None,
            Some(
                &json!({"mode": "dump", "model": model, "prompts": "e2e-prompts.json", "out": out, "overwrite": true}),
            ),
        );
        assert_eq!(status, 200, "{dump}");
    }
    let (status, logits) = http(
        port,
        "POST",
        "/v1/surgeon/bench",
        None,
        Some(
            &json!({"mode": "logits", "before": "e2e-a.safetensors", "after": "e2e-b.safetensors"}),
        ),
    );
    assert_eq!(status, 200, "{logits}");

    let (status, reload) = http(
        port,
        "POST",
        "/v1/surgeon/engine",
        None,
        Some(&json!({"action": "reload"})),
    );
    assert_eq!(status, 200, "{reload}");
    let new_pid = reload["data"]["engine"]["pid"].as_u64().unwrap();
    assert_ne!(new_pid, pid);
    assert!(
        !Path::new(&format!("/proc/{pid}")).exists(),
        "the old engine survived its reload"
    );

    assert!(Command::new("kill")
        .args(["-INT", &server.child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let deadline = Instant::now() + Duration::from_secs(30);
    while server.child.try_wait().unwrap().is_none() {
        assert!(Instant::now() < deadline, "surgeon serve did not stop");
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        !Path::new(&format!("/proc/{new_pid}")).exists(),
        "orphan engine {new_pid}"
    );
    assert!(
        processes_with(&format!("-p {engine_port}")).is_empty(),
        "orphan engine on {engine_port}"
    );
    for f in ["e2e-prompts.json", "e2e-a.safetensors", "e2e-b.safetensors"] {
        let _ = std::fs::remove_file(root.join(f));
    }
}
