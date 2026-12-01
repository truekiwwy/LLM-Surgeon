//! llama.cpp's `llama-server` (Vulkan) as the universal GPU engine: `surgeon backend install
//! llama-cpp` against a local HTTPS server (a redirection followed, the SHA-256 checked before
//! anything is written, a tampered archive refused with nothing left behind), then the
//! order `backend detect` and `doctor` resolve on each GPU vendor: the Rust engine when
//! ready, else llama-server, else the CPU only where no GPU engine can run.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::Value;
use sha2::{Digest, Sha256};
use weight_surgeon::backend::llama_cpp;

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

/// An HTTPS server on localhost: `GET /files/<name>` serves `files[name]`, `GET
/// /redirect/<name>` answers 302 to it, as GitHub sends a release asset to its CDN.
fn start_server(files: HashMap<String, Vec<u8>>) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let (config, files) = (tls_config(), Arc::new(files));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (config, files) = (config.clone(), files.clone());
            std::thread::spawn(move || {
                let mut tls = StreamOwned::new(ServerConnection::new(config).unwrap(), stream);
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") {
                    if tls.read(&mut byte).unwrap_or(0) == 0 {
                        return;
                    }
                    head.push(byte[0]);
                }
                let head = String::from_utf8_lossy(&head).into_owned();
                let path = head.split_whitespace().nth(1).unwrap_or_default();
                let (status, location, body) = match path.split_once('/').map(|p| p.1) {
                    Some(p) if p.starts_with("redirect/") => {
                        let to = format!("https://localhost:{port}/files/{}", &p[9..]);
                        ("302 Found", Some(to), Vec::new())
                    }
                    Some(p) if files.contains_key(p.trim_start_matches("files/")) => {
                        let body = files[p.trim_start_matches("files/")].clone();
                        ("200 OK", None, body)
                    }
                    _ => ("404 Not Found", None, b"no such file".to_vec()),
                };
                let location = location.map_or(String::new(), |l| format!("Location: {l}\r\n"));
                let _ = write!(
                    tls,
                    "HTTP/1.1 {status}\r\n{location}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = tls.write_all(&body);
                tls.conn.send_close_notify();
                let _ = tls.flush();
            });
        }
    });
    port
}

/// One GNU tar header and its data, as GitHub's runners write them (the reader checks no
/// header checksum: the archive's SHA-256 covers it).
fn tar_entry(out: &mut Vec<u8>, name: &str, kind: u8, link: &str, mode: u32, data: &[u8]) {
    let mut h = [0u8; 512];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h[100..107].copy_from_slice(format!("{mode:07o}").as_bytes());
    h[124..135].copy_from_slice(format!("{:011o}", data.len()).as_bytes());
    h[156] = kind;
    h[157..157 + link.len()].copy_from_slice(link.as_bytes());
    h[257..265].copy_from_slice(b"ustar  \0");
    out.extend(h);
    out.extend(data);
    out.resize(out.len().next_multiple_of(512), 0);
}

/// The fake server binary: a PE header on Windows, a script elsewhere. It lists no GPU.
fn server_bytes() -> &'static [u8] {
    match cfg!(windows) {
        true => b"MZ not a real program",
        false => b"#!/bin/sh\nexit 1\n",
    }
}

/// A release-shaped `.tar.gz`: everything in one top folder, a library and its link.
fn release_archive() -> Vec<u8> {
    let mut tar = Vec::new();
    tar_entry(&mut tar, "llama-b0/", b'5', "", 0o755, b"");
    let server = format!("llama-b0/{}", llama_cpp::server_file());
    tar_entry(&mut tar, &server, b'0', "", 0o755, server_bytes());
    tar_entry(
        &mut tar,
        "llama-b0/libggml.so.1.1.1",
        b'0',
        "",
        0o755,
        b"ELF lib",
    );
    tar_entry(
        &mut tar,
        "llama-b0/libggml.so.1",
        b'2',
        "libggml.so.1.1.1",
        0o777,
        b"",
    );
    tar.extend([0u8; 1024]);
    let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    gz.extend(miniz_oxide::deflate::compress_to_vec(&tar, 6));
    gz.extend([0u8; 8]);
    gz
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Where `backend install` puts the pinned build under the data folder `data`.
fn installed_server(data: &Path) -> PathBuf {
    data.join("components")
        .join("llama.cpp")
        .join(format!("{}-vulkan", llama_cpp::TAG))
        .join(llama_cpp::server_file())
}

/// `surgeon <args> --json` on a machine reduced to: the GPU `gpu`, the data folder `data`,
/// the user file `config`, no llama.cpp or mistral.rs folder and an empty PATH.
fn surgeon(args: &[&str], gpu: &str, data: &Path, config: &Path) -> (i32, Value) {
    let empty = data.parent().unwrap().join("empty-path");
    std::fs::create_dir_all(&empty).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_surgeon"))
        .args(args)
        .arg("--json")
        .env("NO_COLOR", "1")
        .env("WEIGHT_SURGEON_GPU", gpu)
        .env(llama_cpp::DATA_DIR_ENV, data)
        .env("WEIGHT_SURGEON_CONFIG", config)
        .env("PATH", &empty)
        .env_remove("LLAMA_CPP_DIR")
        .env_remove("MISTRALRS_DIR")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let json = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{e}: {stdout}\n{}", String::from_utf8_lossy(&out.stderr)));
    (out.status.code().unwrap(), json)
}

#[test]
fn the_archive_is_checked_then_installed_where_detect_finds_it() {
    let archive = release_archive();
    let port = start_server(HashMap::from([("llama-b0.tar.gz".into(), archive.clone())]));
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let target = installed_server(&data).parent().unwrap().to_path_buf();
    let url = format!("https://localhost:{port}/redirect/llama-b0.tar.gz");
    let ca = fixture("ca.pem");

    let server = llama_cpp::install(&url, &sha256(&archive), Some(&ca), &target).unwrap();
    assert_eq!(server, installed_server(&data));
    assert_eq!(std::fs::read(&server).unwrap(), server_bytes());
    // The top folder is dropped and the link is a copy of the file it names.
    for lib in ["libggml.so.1.1.1", "libggml.so.1"] {
        assert_eq!(
            std::fs::read(target.join(lib)).unwrap(),
            b"ELF lib",
            "{lib}"
        );
    }
    let left: Vec<_> = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(
        left,
        [target.file_name().unwrap()],
        "no staging folder left"
    );

    // `backend detect` and every run find that copy: an Intel GPU now runs on it.
    let config = dir.path().join("config.toml");
    let (code, out) = surgeon(&["backend", "detect"], "intel", &data, &config);
    assert_eq!(code, 0, "{out}");
    let report = &out["data"]["report"];
    assert_eq!(report["llama_server"], server.to_str().unwrap());
    assert_eq!(report["recommended"]["backend"], "llama-server");
    // Installing again downloads nothing.
    let (code, out) = surgeon(
        &["backend", "install", "llama-cpp"],
        "intel",
        &data,
        &config,
    );
    if llama_cpp::pinned().is_some() {
        assert_eq!(code, 0, "{out}");
        assert_eq!(out["data"]["downloaded"], false);
        assert_eq!(out["data"]["server"], server.to_str().unwrap());
    }
}

#[test]
fn a_tampered_archive_is_refused_and_nothing_is_written() {
    let archive = release_archive();
    let mut files = HashMap::from([("llama-b0.tar.gz".to_string(), archive.clone())]);
    if let Some((name, _)) = llama_cpp::pinned() {
        // A mirror that serves something else under the pinned name.
        files.insert(name.into(), archive.clone());
    }
    let port = start_server(files);
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    let target = installed_server(&data).parent().unwrap().to_path_buf();
    let ca = fixture("ca.pem");

    let mut digest = sha256(&archive);
    digest.replace_range(..1, if digest.starts_with('0') { "1" } else { "0" });
    let url = format!("https://localhost:{port}/files/llama-b0.tar.gz");
    let err = llama_cpp::install(&url, &digest, Some(&ca), &target).unwrap_err();
    assert!(err.contains("SHA-256") && err.contains("refused"), "{err}");
    assert!(!data.exists(), "nothing written before the digest matched");

    // Plain http is refused before any byte is read, a redirection to it as well.
    let err = llama_cpp::install(&url.replacen("https", "http", 1), &digest, None, &target);
    assert!(err.unwrap_err().contains("https://"));

    // The command: the pinned digest, whatever the mirror says.
    let config = dir.path().join("config.toml");
    let mirror = format!("https://localhost:{port}/files");
    let ca = ca.to_str().unwrap();
    let args = [
        "backend",
        "install",
        "llama-cpp",
        "--mirror",
        &mirror,
        "--ca-cert",
        ca,
    ];
    let (code, out) = surgeon(&args, "amd", &data, &config);
    assert_ne!(code, 0, "{out}");
    assert_eq!(out["ok"], false);
    match llama_cpp::pinned() {
        Some((_, pinned)) => {
            let message = out["error"]["message"].as_str().unwrap();
            assert!(message.contains(pinned), "{message}");
            assert_eq!(out["error"]["kind"], "install_failed");
        }
        None => assert_eq!(out["error"]["kind"], "invalid_input"),
    }
    assert!(!data.exists(), "a refused install leaves nothing");
}

#[test]
fn auto_runs_the_rust_engine_then_llama_server_then_the_cpu() {
    let dir = tempfile::tempdir().unwrap();
    let (bare, equipped) = (dir.path().join("bare"), dir.path().join("equipped"));
    let server = installed_server(&equipped);
    std::fs::create_dir_all(server.parent().unwrap()).unwrap();
    std::fs::write(&server, server_bytes()).unwrap();
    // No hipfire daemon (a closed port), and a mistral.rs binary for the NVIDIA case.
    let mistral = dir
        .path()
        .join(format!("mistralrs-server{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&mistral, b"").unwrap();
    let no_daemon = dir.path().join("no-daemon.toml");
    std::fs::write(&no_daemon, "hipfire_url = \"http://127.0.0.1:1\"\n").unwrap();
    let with_mistral = dir.path().join("mistral.toml");
    let line = format!("mistralrs_bin = '{}'\n", mistral.display());
    std::fs::write(&with_mistral, line).unwrap();

    let recommended = |gpu: &str, data: &Path, config: &Path| {
        let (code, out) = surgeon(&["backend", "detect"], gpu, data, config);
        assert_eq!(code, 0, "{out}");
        let report = out["data"]["report"].clone();
        (
            report["recommended"]["backend"].clone(),
            report["reason"].clone(),
        )
    };
    let install = llama_cpp::install_hint();
    for (gpu, data, config, engine) in [
        ("amd", &equipped, &no_daemon, "llama-server"),
        ("amd", &bare, &no_daemon, "hipfire"),
        ("nvidia", &equipped, &with_mistral, "mistralrs"),
        ("nvidia", &equipped, &no_daemon, "llama-server"),
        ("intel", &equipped, &no_daemon, "llama-server"),
        ("intel", &bare, &no_daemon, "native"),
        ("none", &equipped, &no_daemon, "native"),
    ] {
        let (backend, reason) = recommended(gpu, data, config);
        assert_eq!(backend, engine, "{gpu} {}: {reason}", data.display());
        // A GPU left without its engine is told how to get the universal one.
        let bare_gpu = gpu != "none" && data == &bare;
        assert_eq!(
            reason.as_str().unwrap().contains(&install),
            bare_gpu,
            "{gpu}: {reason}"
        );
    }

    // doctor: the same verdict, with the command when a GPU has nothing to run on. No
    // hipfire_url there: a configured daemon that is down sends doctor to WSL for advice.
    let no_config = dir.path().join("absent.toml");
    let gpu_check = |gpu: &str, data: &Path| {
        let (code, out) = surgeon(&["doctor"], gpu, data, &no_config);
        assert_eq!(code, 0, "{out}");
        let report = out["data"].clone();
        let check = report["checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "gpu")
            .cloned()
            .unwrap();
        (report, check)
    };
    let (report, check) = gpu_check("nvidia", &bare);
    assert_eq!(check["level"], "fail", "{check}");
    assert!(check["message"].as_str().unwrap().contains(&install));
    assert_eq!(report["ready"], false);
    let (report, check) = gpu_check("intel", &bare);
    assert_eq!(check["level"], "warn", "{check}");
    assert!(check["message"].as_str().unwrap().contains(&install));
    assert_eq!(report["gpu"]["engine"], "native");
    let (report, check) = gpu_check("intel", &equipped);
    assert_eq!(report["gpu"]["engine"], "llama-server");
    assert_eq!(report["gpu"]["llama_server"], server.to_str().unwrap());
    let message = check["message"].as_str().unwrap();
    // The fake binary lists no GPU: a warning that names it, not the install command.
    assert_eq!(check["level"], "warn", "{check}");
    assert!(message.contains(server.to_str().unwrap()) && !message.contains(&install));
    let (_, check) = gpu_check("none", &bare);
    assert_eq!(check["level"], "ok", "{check}");
}
