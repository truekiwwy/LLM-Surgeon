//! `surgeon serve`: the MCP tools over HTTP for agents that speak HTTP, beside the supervised
//! mistral.rs (`engine`) whose OpenAI routes it relays, so an agent tests the model it just
//! patched on the same address.
//!
//! ```text
//! accept loop (main thread, polls Ctrl-C)
//!   -> one thread per connection: request line, headers, Content-Length body (16 MiB max)
//!      -> bearer check (--api-key) -> route
//!         GET  /health, /v1/surgeon/status           answered at once
//!         POST /v1/chat/completions, /v1/completions relayed byte for byte (SSE included)
//!         GET  /v1/models                            relayed
//!         POST /v1/surgeon/{select,inspect,extract,patch,rollback,bench,engine}
//!         POST /v1/surgeon/tools/<tool name>         any MCP tool
//!           -> control thread (one tool at a time) -> mcp::call_tool -> envelope JSON
//! Ctrl-C -> engine::shutdown (stops a load, kills the engine) -> threads end -> exit
//! ```

pub mod engine;
pub mod placement;

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{json, Value};

use crate::app::{exit, AppDeps, NullSink};
use crate::cli::ServeArgs;
use crate::mcp::{McpConfig, PipelineJobs};

const MAX_BODY: usize = 16 << 20;
const MAX_HEADERS: usize = 64 << 10;
/// Routes of the control plane and the MCP tool each one calls.
const ROUTES: [(&str, &str); 7] = [
    ("select", "surgeon_select_model"),
    ("inspect", "surgeon_inspect"),
    ("extract", "surgeon_extract"),
    ("patch", "surgeon_apply"),
    ("rollback", "surgeon_restore"),
    ("bench", "surgeon_bench"),
    ("engine", "surgeon_engine"),
];
/// Keys of `/v1/surgeon/inspect` that go to the placement plan, not to `surgeon_inspect`.
const PLAN_KEYS: [&str; 2] = ["max_seq_len", "isq"];

struct Request {
    method: String,
    path: String,
    authorization: Option<String>,
    body: Vec<u8>,
}

type Job = (String, Value, Sender<Value>);

fn read_request(stream: &mut BufReader<TcpStream>) -> io::Result<Request> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_owned());
    let mut line = String::new();
    stream.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (Some(method), Some(path)) = (parts.next(), parts.next()) else {
        return Err(bad("bad request line"));
    };
    let (method, path) = (method.to_owned(), path.to_owned());
    let (mut length, mut authorization, mut read) = (0usize, None, line.len());
    loop {
        line.clear();
        read += stream.read_line(&mut line)?;
        if read > MAX_HEADERS {
            return Err(bad("headers too long"));
        }
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => length = value.trim().parse().map_err(|_| bad("content-length"))?,
            "authorization" => authorization = Some(value.trim().to_owned()),
            "transfer-encoding" => return Err(bad("chunked bodies are not accepted")),
            _ => {}
        }
    }
    if length > MAX_BODY {
        return Err(bad("body too large"));
    }
    let mut body = vec![0u8; length];
    stream.read_exact(&mut body)?;
    Ok(Request {
        method,
        path,
        authorization,
        body,
    })
}

fn respond(stream: &mut TcpStream, status: u16, body: &Value) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        422 => "Unprocessable Entity",
        _ => "Service Unavailable",
    };
    let text = body.to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{text}",
        text.len()
    );
}

/// The request as is to the engine, its answer as is to the client (a stream stays one).
fn relay(client: &mut TcpStream, request: &Request) {
    let port = engine::proxy_port();
    let Ok(mut upstream) = TcpStream::connect(("127.0.0.1", port)) else {
        let message = format!("no engine on port {port}: select a model first");
        return respond(client, 503, &json!({ "error": message }));
    };
    let head = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        request.method,
        request.path,
        request.body.len()
    );
    if upstream.write_all(head.as_bytes()).is_ok() && upstream.write_all(&request.body).is_ok() {
        let _ = io::copy(&mut upstream, client);
    }
}

fn handle(mut stream: TcpStream, api_key: Option<&str>, control: &Mutex<Sender<Job>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let Ok(clone) = stream.try_clone() else {
        return;
    };
    let request = match read_request(&mut BufReader::new(clone)) {
        Ok(r) => r,
        Err(e) => return respond(&mut stream, 400, &json!({ "error": e.to_string() })),
    };
    if let Some(key) = api_key {
        if request.authorization.as_deref() != Some(&format!("Bearer {key}")) {
            return respond(
                &mut stream,
                401,
                &json!({ "error": "missing or wrong bearer key" }),
            );
        }
    }
    let path = request.path.split('?').next().unwrap_or_default();
    match (request.method.as_str(), path) {
        ("GET", "/health") => respond(
            &mut stream,
            200,
            &json!({ "status": "ok", "version": env!("CARGO_PKG_VERSION") }),
        ),
        ("GET", "/v1/surgeon/status") => match engine::with(|s| s.status()) {
            Ok(status) => respond(&mut stream, 200, &status),
            Err(e) => respond(&mut stream, 503, &json!({ "error": e })),
        },
        ("POST", "/v1/chat/completions" | "/v1/completions") | ("GET", "/v1/models") => {
            relay(&mut stream, &request)
        }
        ("POST", route) if route.starts_with("/v1/surgeon/") => {
            let name = &route["/v1/surgeon/".len()..];
            let tool = match name.strip_prefix("tools/") {
                Some(tool) => tool.to_owned(),
                None => match ROUTES.iter().find(|(r, _)| *r == name) {
                    Some((_, tool)) => (*tool).to_owned(),
                    None => return respond(&mut stream, 404, &json!({ "error": "no such route" })),
                },
            };
            let arguments: Value = match request.body.is_empty() {
                true => json!({}),
                false => match serde_json::from_slice(&request.body) {
                    Ok(v @ Value::Object(_)) => v,
                    _ => {
                        return respond(
                            &mut stream,
                            400,
                            &json!({ "error": "the body must be a JSON object" }),
                        )
                    }
                },
            };
            let (reply, answer) = mpsc::channel();
            let sent = control
                .lock()
                .map(|tx| tx.send((tool, arguments, reply)).is_ok())
                .unwrap_or(false);
            match answer.recv() {
                Ok(result) if sent => {
                    let status = match result["isError"].as_bool() {
                        Some(true) => 422,
                        _ => 200,
                    };
                    respond(&mut stream, status, &result["structuredContent"]);
                }
                _ => respond(&mut stream, 503, &json!({ "error": "server stopping" })),
            }
        }
        _ => respond(&mut stream, 404, &json!({ "error": "no such route" })),
    }
}

/// One tool call as `surgeon mcp` runs it; `/v1/surgeon/inspect` adds the placement plan.
fn call(
    tool: &str,
    mut arguments: Value,
    deps: &AppDeps,
    cfg: &McpConfig,
    jobs: &PipelineJobs,
) -> Value {
    let run = |name: &str, args: Value| {
        crate::mcp::call_tool(name, args, deps, cfg, &mut NullSink, jobs).unwrap_or_else(|e| {
            json!({ "isError": true, "structuredContent": { "ok": false, "error": { "message": e } } })
        })
    };
    if tool != "surgeon_inspect" {
        return run(tool, arguments);
    }
    let mut plan = json!({ "plan_only": true, "model": arguments["model"] });
    if let Value::Object(args) = &mut arguments {
        for key in PLAN_KEYS {
            if let Some(v) = args.remove(key) {
                plan[key] = v;
            }
        }
    }
    let inspect = run(tool, arguments);
    let placement = run("surgeon_select_model", plan);
    let is_error = inspect["isError"].as_bool().unwrap_or(true);
    json!({
        "isError": is_error,
        "structuredContent": {
            "ok": !is_error,
            "inspect": inspect["structuredContent"],
            "placement": placement["structuredContent"],
        },
    })
}

pub fn run(args: &ServeArgs, deps: &AppDeps, err: &mut dyn Write) -> i32 {
    let loopback = args.host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
    let api_key = args
        .api_key
        .clone()
        .or_else(|| std::env::var("SURGEON_SERVE_API_KEY").ok())
        .filter(|k| !k.is_empty());
    if !loopback && api_key.is_none() {
        let _ = trwln!(
            err,
            "error: surgeon serve: --host {} exposes weight writes to the network: give --api-key",
            "erreur : surgeon serve : --host {} expose l'écriture des poids au réseau : donnez --api-key",
            args.host
        );
        return exit::INVALID_INPUT;
    }
    let cfg = match McpConfig::new(&args.allow_dir, args.read_only, false)
        .and_then(|c| c.with_read_roots(&args.allow_read))
    {
        Ok(cfg) => cfg,
        Err(e) => {
            let _ = trwln!(
                err,
                "error: surgeon serve: {e}",
                "erreur : surgeon serve : {e}"
            );
            return exit::INVALID_INPUT;
        }
    };
    match engine::options(args.mistralrs_bin.clone(), args.engine_port) {
        Ok(opts) => engine::configure(opts),
        Err(e) => {
            let _ = trwln!(
                err,
                "error: surgeon serve: {e}",
                "erreur : surgeon serve : {e}"
            );
            return exit::INVALID_INPUT;
        }
    }
    let listener = match TcpListener::bind((args.host.as_str(), args.port)) {
        Ok(l) => l,
        Err(e) => {
            let _ = trwln!(
                err,
                "error: surgeon serve: {}:{}: {e}",
                "erreur : surgeon serve : {}:{} : {e}",
                args.host,
                args.port
            );
            return exit::GENERAL;
        }
    };
    if let Some(model) = &args.model {
        let options = engine::SelectOptions {
            max_seq_len: args.max_seq_len,
            isq: None,
        };
        match engine::with(|s| s.select(model, options, deps.probe.as_ref())).and_then(|r| r) {
            Ok(status) => {
                let layout = status["engine"]["layout"].as_str().unwrap_or_default();
                let _ = writeln!(err, "surgeon serve: {layout}");
            }
            Err(e) => {
                let _ = trwln!(
                    err,
                    "error: surgeon serve: {e}",
                    "erreur : surgeon serve : {e}"
                );
                return exit::GENERAL;
            }
        }
    }
    let _ = trwln!(
        err,
        "surgeon serve {}: http://{}:{} (engine port {})",
        "surgeon serve {} : http://{}:{} (port du moteur {})",
        env!("CARGO_PKG_VERSION"),
        args.host,
        args.port,
        args.engine_port
    );
    let _ = listener.set_nonblocking(true);
    let jobs = PipelineJobs::default();
    let (tx, rx) = mpsc::channel::<Job>();
    let control = Mutex::new(tx);
    let stop = &deps.interrupted;
    std::thread::scope(|scope| {
        let (api_key, control) = (api_key.as_deref(), &control);
        scope.spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        scope.spawn(move || handle(stream, api_key, control));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(50)),
                }
            }
        });
        // The tools run here: AppDeps stays on this thread.
        while !stop.load(Ordering::SeqCst) {
            if let Ok((tool, arguments, reply)) = rx.recv_timeout(Duration::from_millis(200)) {
                let _ = reply.send(call(&tool, arguments, deps, &cfg, &jobs));
            }
        }
        // Queued jobs drop their reply (503); the engine dies, which ends the relayed streams.
        drop(rx);
        engine::shutdown();
    });
    let _ = trwln!(err, "surgeon serve: stopped", "surgeon serve : arrêté");
    exit::OK
}
