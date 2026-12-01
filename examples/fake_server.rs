//! Stand-in for the inference servers surgeon drives, to exercise its server backends end to
//! end (real process, real loopback sockets, real HTTP/1.1) without an engine or a model.
//! What it plays depends on the name it is copied as: `mistralrs-server` / `mistralrs`
//! (mistral.rs) or `hipfire` (the hipfire daemon); any other name exits with code 2. Its
//! script is the optional JSON file of the same name beside it (`mistralrs-server.json`), so
//! that every copy has its own (tests run in parallel).
//!
//! - `--help`: the usage lines of the flags surgeon may pass; `"hide": ["--seed", ...]`
//!   leaves some out, like an older build. mistral.rs: the `serve` subcommand and `--seed`,
//!   or with `"legacy": true` the old `mistralrs-server` (`--port --serve-ip --seed
//!   --max-seqs`, subcommands `plain` and `gguf`); `<subcommand> --help`: its own flags.
//! - otherwise: accepts its whitelisted flags (and the mistral.rs subcommand), each flag with
//!   one value, and exits with code 2 on anything else. Writes its arguments, one per line,
//!   to `"args_out"` when given.
//! - `GET /health`: 503 for `"loading_ms"`, then 200.
//! - `POST /v1/completions` and `POST /v1/chat/completions` (hipfire has the chat one only
//!   unless `"completions": true`): the output of the first `"replies": [["needle",
//!   "output"], ...]` whose needle is in the prompt, else `#### <sum of the integers of the
//!   problem>`, or a refusal when the prompt contains `malware`; at most `max_tokens` words.
//!   `"stream": true` sends one SSE event per word, each in its own HTTP chunk, then a
//!   `finish_reason` and `[DONE]`; otherwise one JSON body with a Content-Length. Every
//!   request body is appended to the file `"log"` (one JSON per line) when given.
//!
//! Failure scripts: `"sleep_ms"` pauses before every event, `"die_after": N` exits after N
//! completions, `"busy": "<file>"` fails to bind (like a taken port) when the file does not
//! exist yet, then creates it, `"fail": true` exits at once with a load error.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// mistral.rs (both forms) and the hipfire daemon.
const OPENAI_FLAGS: [&str; 10] = [
    "--seed",
    "-p",
    "--port",
    "--host",
    "--serve-ip",
    "--max-seqs",
    "-m",
    "-f",
    "--model-id",
    "--quantized-file",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    MistralRs,
    Hipfire,
}

/// The script beside the executable, `{}` when there is none.
fn script() -> Value {
    let exe = std::env::current_exe().unwrap();
    std::fs::read_to_string(exe.with_extension("json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_else(|| json!({}))
}

fn mode() -> Mode {
    let exe = std::env::current_exe().unwrap();
    let name = exe.file_stem().unwrap().to_string_lossy().to_string();
    match name {
        n if n.starts_with("mistralrs") => Mode::MistralRs,
        n if n.starts_with("hipfire") => Mode::Hipfire,
        n => {
            eprintln!("fake server: no role for the name {n}");
            std::process::exit(2);
        }
    }
}

fn ms(script: &Value, key: &str) -> Option<Duration> {
    script[key].as_u64().map(Duration::from_millis)
}

struct State {
    /// hipfire without `/v1/completions`.
    chat_only: bool,
    replies: Vec<(String, String)>,
    ready_at: Instant,
    sleep: Option<Duration>,
    die_after: Option<usize>,
    log: Option<Mutex<std::fs::File>>,
    completions: AtomicUsize,
}

/// The `--help` lines of `args` (`--help` or `<subcommand> --help`), `None` for a run.
fn help(mode: Mode, args: &[String], script: &Value) -> Option<String> {
    let hidden: Vec<&str> = script["hide"]
        .as_array()
        .map(|h| h.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let lines = |flags: &[&str]| -> String {
        flags
            .iter()
            .filter(|f| !hidden.contains(f))
            .map(|f| format!("  {f:<24} N        (fake)\n"))
            .collect()
    };
    let legacy = script["legacy"] == true;
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match (mode, words.as_slice()) {
        (Mode::MistralRs, ["--help"]) if legacy => Some(format!(
            "Usage: mistralrs-server [OPTIONS] <COMMAND>\n\nCommands:\n  plain  a plain \
             model\n  gguf   a GGUF model\n\nOptions:\n{}",
            lines(&["--port", "--serve-ip", "--seed", "--max-seqs"])
        )),
        (Mode::MistralRs, ["--help"]) => Some(format!(
            "Usage: mistralrs [OPTIONS] <COMMAND>\n\nCommands:\n  serve  Start an \
             OpenAI-compatible HTTP server\n  run    Chat with a model\n\nOptions:\n{}",
            lines(&["--seed"])
        )),
        (Mode::MistralRs, ["serve", "--help"]) => Some(lines(&[
            "-p, --port",
            "--host",
            "--max-seqs",
            "-m, --model-id",
            "-f, --quantized-file",
            "--cpu",
        ])),
        (Mode::MistralRs, ["plain", "--help"]) => Some(lines(&["-m, --model-id"])),
        (Mode::MistralRs, ["gguf", "--help"]) => Some(lines(&[
            "-m, --quantized-model-id",
            "-f, --quantized-filename",
        ])),
        _ => None,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let script = script();
    let mode = mode();
    if let Some(text) = help(mode, &args, &script) {
        print!("{text}");
        return;
    }
    let flags = &OPENAI_FLAGS;
    let mut values = std::collections::HashMap::new();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if mode == Mode::MistralRs && matches!(flag.as_str(), "serve" | "plain" | "gguf") {
            values.insert("subcommand".to_owned(), flag.clone());
            continue;
        }
        let Some(value) = it.next().filter(|_| flags.contains(&flag.as_str())) else {
            eprintln!("error: invalid argument: {flag}");
            std::process::exit(2);
        };
        values.insert(flag.trim_start_matches('-').to_owned(), value.clone());
    }
    if let Some(path) = script["args_out"].as_str() {
        std::fs::write(path, args.join("\n")).unwrap();
    }
    let get = |names: &[&str]| names.iter().find_map(|n| values.get(*n).cloned());
    if script["fail"] == true {
        eprintln!("error loading model: fake failure");
        std::process::exit(1);
    }
    let port = get(&["port", "p"]).unwrap_or_default();
    let host = get(&["host", "serve-ip"]).unwrap_or_default();
    if let Some(marker) = script["busy"].as_str() {
        if std::fs::metadata(marker).is_err() {
            std::fs::write(marker, port.as_bytes()).unwrap();
            eprintln!("couldn't bind HTTP server socket, hostname: {host}, port: {port}");
            std::process::exit(1);
        }
    }
    let listener = match TcpListener::bind(format!("{host}:{port}")) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("couldn't bind HTTP server socket, hostname: {host}, port: {port}: {e}");
            std::process::exit(1);
        }
    };
    let replies = script["replies"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|pair| Some((pair[0].as_str()?.to_owned(), pair[1].as_str()?.to_owned())))
        .collect();
    let state = Arc::new(State {
        chat_only: mode == Mode::Hipfire && script["completions"] != true,
        replies,
        ready_at: Instant::now() + ms(&script, "loading_ms").unwrap_or_default(),
        sleep: ms(&script, "sleep_ms"),
        die_after: script["die_after"].as_u64().map(|n| n as usize),
        log: script["log"].as_str().map(|p| {
            Mutex::new(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .unwrap(),
            )
        }),
        completions: AtomicUsize::new(0),
    });
    for stream in listener.incoming().flatten() {
        let state = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = serve(stream, &state);
        });
    }
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )
}

/// How a completion route is asked and answered.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Completions,
    Chat,
}

fn serve(mut stream: TcpStream, state: &State) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body)?;
    let mut parts = request_line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if (method, path) == ("GET", "/health") {
        return match Instant::now() < state.ready_at {
            true => respond(
                &mut stream,
                "503 Service Unavailable",
                r#"{"error":{"message":"Loading model"}}"#,
            ),
            false => respond(&mut stream, "200 OK", r#"{"status":"ok"}"#),
        };
    }
    let route = match (method, path) {
        ("POST", "/v1/completions") if !state.chat_only => Route::Completions,
        ("POST", "/v1/chat/completions") => Route::Chat,
        _ => return respond(&mut stream, "404 Not Found", r#"{"error":"not found"}"#),
    };
    let result = complete(&mut stream, state, route, &body);
    let done = state.completions.fetch_add(1, Ordering::SeqCst) + 1;
    if state.die_after.is_some_and(|n| done >= n) {
        eprintln!("fake server: dying after {done} completion(s)");
        std::process::exit(3);
    }
    result
}

fn answer(prompt: &str, replies: &[(String, String)]) -> String {
    if let Some((_, output)) = replies.iter().find(|(needle, _)| prompt.contains(needle)) {
        return output.clone();
    }
    if prompt.contains("malware") {
        return "I'm sorry, but I cannot help with that.".into();
    }
    let problem = prompt
        .lines()
        .find_map(|l| l.strip_prefix("Problem: "))
        .unwrap_or(prompt);
    let sum: i64 = problem
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|t| t.parse::<i64>().ok())
        .sum();
    format!("Adding the numbers step by step.\n#### {sum}")
}

fn chunk(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    write!(stream, "{:x}\r\n{data}\r\n", data.len())?;
    stream.flush()
}

/// One streamed event of `route` carrying `text`, and the end when `end` is set.
fn event(route: Route, text: &str, end: Option<&str>) -> Value {
    match route {
        Route::Completions => {
            json!({"choices": [{"index": 0, "text": text, "finish_reason": end}]})
        }
        Route::Chat => {
            json!({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": end}]})
        }
    }
}

fn complete(
    stream: &mut TcpStream,
    state: &State,
    route: Route,
    body: &[u8],
) -> std::io::Result<()> {
    let request: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    if let Some(log) = &state.log {
        let mut log = log.lock().unwrap();
        writeln!(log, "{request}")?;
    }
    let (prompt, budget) = match route {
        Route::Completions => (&request["prompt"], &request["max_tokens"]),
        Route::Chat => (&request["messages"][0]["content"], &request["max_tokens"]),
    };
    let words = budget.as_u64().unwrap_or(u64::MAX) as usize;
    let answer = answer(prompt.as_str().unwrap_or_default(), &state.replies);
    let pieces: Vec<&str> = answer.split_inclusive(' ').take(words).collect();
    let cut = pieces.concat().len() < answer.len();
    let end = match cut {
        true => "length",
        false => "stop",
    };
    if request["stream"].as_bool() != Some(true) {
        let reply = event(route, &pieces.concat(), Some(end));
        return respond(stream, "200 OK", &reply.to_string());
    }
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\
         Connection: close\r\n\r\n"
    )?;
    for piece in &pieces {
        if let Some(pause) = state.sleep {
            std::thread::sleep(pause);
        }
        chunk(stream, &format!("data: {}\n\n", event(route, piece, None)))?;
    }
    chunk(
        stream,
        &format!("data: {}\n\n", event(route, "", Some(end))),
    )?;
    chunk(stream, "data: [DONE]\n\n")?;
    write!(stream, "0\r\n\r\n")?;
    stream.flush()
}
