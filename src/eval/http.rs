//! Minimal HTTP/1.1 client for an inference server: a local one (`llama-server`, mistral.rs,
//! a hipfire daemon) on loopback, or a remote OpenAI-compatible one (vLLM, TGI, SGLang),
//! over TLS or not. No proxy. One request per connection (`Connection: close`); responses
//! with `Content-Length`, `Transfer-Encoding: chunked` or read until close; server-sent
//! events read line by line. Every read has a timeout; dropping the stream (closing the
//! connection) is how a generation is cancelled, llama-server stopping the slot.
//!
//! TLS is rustls with the RustCrypto provider (pure Rust, no C build step) and the
//! operating system's trust store (`rustls-platform-verifier`), plus an optional PEM file of
//! extra roots for a private CA.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use rustls::{ClientConfig, ClientConnection, StreamOwned};

/// What can go wrong talking to the server.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HttpError {
    #[error("{}", tr!("cannot connect to {addr}: {message}", "connexion à {addr} impossible : {message}"))]
    Connect { addr: String, message: String },
    #[error("{}", tr!("timed out waiting for the server", "délai dépassé en attendant le serveur"))]
    Timeout,
    #[error("{}", tr!("invalid HTTP response: {0}", "réponse HTTP invalide : {0}", .0))]
    Protocol(String),
    #[error("{}", tr!("the server answered {status}: {body}", "le serveur a répondu {status} : {body}"))]
    Status { status: u16, body: String },
    /// The peer closed or reset the connection: a server still starting, or dying.
    #[error("{}", tr!("connection reset by the server: {0}", "connexion coupée par le serveur : {0}", .0))]
    Reset(String),
    /// The TLS session was refused (an untrusted certificate, a wrong name, an alert): a retry
    /// gets the same answer.
    #[error("TLS: {0}")]
    Tls(String),
    #[error("{}", tr!("I/O: {0}", "E/S : {0}", .0))]
    Io(String),
}

pub type Result<T> = std::result::Result<T, HttpError>;

fn io(e: std::io::Error) -> HttpError {
    use std::io::ErrorKind::*;
    // rustls reports its errors through `std::io::Error`, the `rustls::Error` inside.
    if let Some(tls) = e.get_ref().and_then(|i| i.downcast_ref::<rustls::Error>()) {
        return HttpError::Tls(tls.to_string());
    }
    match e.kind() {
        WouldBlock | TimedOut => HttpError::Timeout,
        ConnectionReset | ConnectionAborted | BrokenPipe | UnexpectedEof => {
            HttpError::Reset(e.to_string())
        }
        _ => HttpError::Io(e.to_string()),
    }
}

/// Where requests go: `http(s)://host:port` and a path prefix.
#[derive(Clone)]
pub struct Endpoint {
    pub host: String,
    pub port: u16,
    /// Prepended to every request path, without a trailing `/` (often empty).
    pub base: String,
    /// `Some` for `https`.
    tls: Option<Arc<ClientConfig>>,
}

impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display())
    }
}

impl Endpoint {
    pub fn loopback(port: u16) -> Self {
        Self {
            host: "127.0.0.1".into(),
            port,
            base: String::new(),
            tls: None,
        }
    }

    /// `http(s)://host[:port][/prefix]`, a trailing `/v1` dropped (the request paths carry
    /// it). Credentials, queries and fragments are refused: a key never sits in a URL.
    /// `ca_cert`: PEM roots trusted on top of the system's.
    pub fn parse(url: &str, ca_cert: Option<&Path>) -> std::result::Result<Self, String> {
        let bad = |why: &str| tr!("URL \"{url}\": {why}", "URL « {url} » : {why}");
        let (tls, rest) = match url.split_once("://") {
            Some(("https", rest)) => (true, rest),
            Some(("http", rest)) => (false, rest),
            _ => {
                return Err(bad(crate::i18n::pick(
                    "http:// or https:// expected",
                    "http:// ou https:// attendu",
                )))
            }
        };
        if rest.contains(['@', '?', '#']) || rest.chars().any(char::is_whitespace) {
            return Err(bad(crate::i18n::pick(
                "no credentials, query or fragment (the key comes from --api-key-env)",
                "ni identifiants, ni requête, ni fragment (la clé vient de --api-key-env)",
            )));
        }
        let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
        let (host, port) = match authority.rsplit_once(':') {
            Some((h, p)) if !h.is_empty() && !p.contains(']') => (
                h,
                p.parse::<u16>()
                    .map_err(|_| bad(crate::i18n::pick("invalid port", "port invalide")))?,
            ),
            _ => (authority, if tls { 443 } else { 80 }),
        };
        let host = host.trim_start_matches('[').trim_end_matches(']');
        if host.is_empty() {
            return Err(bad(crate::i18n::pick("no host", "aucun hôte")));
        }
        let path = path.trim_end_matches('/');
        let base = path.strip_suffix("/v1").unwrap_or(path).to_owned();
        let tls = match tls {
            true => Some(Arc::new(tls_config(ca_cert)?)),
            false => None,
        };
        Ok(Self {
            host: host.to_owned(),
            port,
            base,
            tls,
        })
    }

    pub fn is_tls(&self) -> bool {
        self.tls.is_some()
    }

    /// A loopback host: plain HTTP to it never leaves the machine.
    pub fn is_loopback(&self) -> bool {
        self.host == "localhost"
            || self
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    }

    /// `scheme://host:port/prefix`, for messages and reports.
    pub fn display(&self) -> String {
        let scheme = if self.is_tls() { "https" } else { "http" };
        format!("{scheme}://{}{}", self.authority(), self.base)
    }

    fn authority(&self) -> String {
        match self.host.contains(':') {
            true => format!("[{}]:{}", self.host, self.port),
            false => format!("{}:{}", self.host, self.port),
        }
    }
}

fn tls_config(ca_cert: Option<&Path>) -> std::result::Result<ClientConfig, String> {
    let provider = Arc::new(rustls_rustcrypto::provider());
    let verifier = match ca_cert {
        None => rustls_platform_verifier::Verifier::new(provider.clone()),
        Some(path) => {
            let roots = CertificateDer::pem_file_iter(path)
                .and_then(|certs| certs.collect::<std::result::Result<Vec<_>, _>>())
                .map_err(|e| tr!("{}: {e}", "{} : {e}", path.display()))?;
            if roots.is_empty() {
                return Err(tr!(
                    "{}: no PEM certificate",
                    "{} : aucun certificat PEM",
                    path.display()
                ));
            }
            rustls_platform_verifier::Verifier::new_with_extra_roots(roots, provider.clone())
        }
    }
    .map_err(|e| tr!("TLS: {e}", "TLS : {e}"))?;
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| tr!("TLS: {e}", "TLS : {e}"))?;
    Ok(builder
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth())
}

/// A plain or TLS connection.
enum Conn {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(s) => s.read(buf),
            Conn::Tls(s) => s.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Plain(s) => s.write(buf),
            Conn::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Conn::Plain(s) => s.flush(),
            Conn::Tls(s) => s.flush(),
        }
    }
}

/// The body of a response, read as it comes.
pub struct Body {
    reader: BufReader<Conn>,
    /// `Some(n)`: bytes left of the current chunk (chunked) or of the body (length).
    left: Option<usize>,
    chunked: bool,
    done: bool,
    /// The `Location` header of a redirection.
    pub location: Option<String>,
}

impl Body {
    /// The next bytes of the body, `None` at its end.
    pub fn next_bytes(&mut self) -> Result<Option<Vec<u8>>> {
        if self.done {
            return Ok(None);
        }
        if self.chunked && self.left == Some(0) {
            let mut size = String::new();
            self.reader.read_line(&mut size).map_err(io)?;
            let size = size.trim();
            let size = size.split(';').next().unwrap_or_default();
            let n = usize::from_str_radix(size, 16).map_err(|_| {
                HttpError::Protocol(tr!("chunk size \"{size}\"", "taille de bloc « {size} »"))
            })?;
            if n == 0 {
                self.done = true;
                return Ok(None);
            }
            self.left = Some(n);
        }
        let want = self.left.map_or(8192, |n| n.min(8192));
        let mut buf = vec![0u8; want];
        let got = self.reader.read(&mut buf).map_err(io)?;
        if got == 0 {
            self.done = true;
            return match self.left {
                Some(n) if n > 0 => Err(HttpError::Protocol(
                    crate::i18n::pick(
                        "connection closed in the middle of the body",
                        "connexion fermée en cours de corps",
                    )
                    .into(),
                )),
                _ => Ok(None),
            };
        }
        buf.truncate(got);
        if let Some(n) = self.left.as_mut() {
            *n -= got;
            if *n == 0 {
                match self.chunked {
                    true => {
                        // The CRLF that ends a chunk.
                        let mut crlf = [0u8; 2];
                        self.reader.read_exact(&mut crlf).map_err(io)?;
                    }
                    false => self.done = true,
                }
            }
        }
        Ok(Some(buf))
    }

    /// The whole body as text.
    pub fn text(mut self) -> Result<String> {
        let mut all = Vec::new();
        while let Some(bytes) = self.next_bytes()? {
            all.extend(bytes);
        }
        String::from_utf8(all).map_err(|e| HttpError::Protocol(e.to_string()))
    }

    /// Server-sent events: the payload of each `data:` line, in order, until the body ends
    /// or `on_event` returns false (the connection is then dropped by the caller).
    pub fn events(mut self, on_event: &mut dyn FnMut(&str) -> Result<bool>) -> Result<()> {
        let mut pending = Vec::new();
        while let Some(bytes) = self.next_bytes()? {
            pending.extend(bytes);
            while let Some(at) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = pending.drain(..=at).collect();
                let line = String::from_utf8_lossy(&line);
                let line = line.trim_end_matches(['\r', '\n']);
                if let Some(data) = line.strip_prefix("data:") {
                    if !on_event(data.trim_start())? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }
}

/// One request to `127.0.0.1:port`: [`send`] to a loopback [`Endpoint`].
pub fn request(
    port: u16,
    method: &str,
    path: &str,
    api_key: Option<&str>,
    json: Option<&str>,
    timeout: Duration,
) -> Result<(u16, Body)> {
    send(
        &Endpoint::loopback(port),
        method,
        path,
        api_key,
        json,
        timeout,
    )
}

fn connect(endpoint: &Endpoint, timeout: Duration) -> Result<TcpStream> {
    let failed = |message: String| HttpError::Connect {
        addr: endpoint.authority(),
        message,
    };
    let mut addrs: Vec<_> = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .map_err(|e| failed(e.to_string()))?
        .collect();
    // IPv4 first: `localhost` lists ::1 first, and on Windows a refused connection takes about
    // two seconds to fail, paid on every request to a server bound to 0.0.0.0 (vLLM's default).
    addrs.sort_by_key(|a| a.is_ipv6());
    let mut last = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(e) => last = Some(e.to_string()),
        }
    }
    Err(failed(last.unwrap_or_else(|| {
        crate::i18n::pick("no address", "aucune adresse").into()
    })))
}

/// One request: status and the body to read. The status line and headers are read here; a
/// status of 400 or more is an error with the body.
pub fn send(
    endpoint: &Endpoint,
    method: &str,
    path: &str,
    api_key: Option<&str>,
    json: Option<&str>,
    timeout: Duration,
) -> Result<(u16, Body)> {
    let stream = connect(endpoint, timeout)?;
    stream.set_read_timeout(Some(timeout)).map_err(io)?;
    stream.set_write_timeout(Some(timeout)).map_err(io)?;
    let mut conn = match &endpoint.tls {
        None => Conn::Plain(stream),
        Some(config) => {
            let name = ServerName::try_from(endpoint.host.clone())
                .map_err(|e| HttpError::Protocol(e.to_string()))?;
            let client = ClientConnection::new(config.clone(), name)
                .map_err(|e| HttpError::Protocol(e.to_string()))?;
            Conn::Tls(Box::new(StreamOwned::new(client, stream)))
        }
    };
    let mut head = format!(
        "{method} {}{path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: weight-surgeon\r\nConnection: \
         close\r\n",
        endpoint.base,
        endpoint.authority()
    );
    if let Some(key) = api_key {
        head.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    let body = json.unwrap_or("");
    if json.is_some() {
        head.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    head.push_str("\r\n");
    conn.write_all(head.as_bytes()).map_err(io)?;
    conn.write_all(body.as_bytes()).map_err(io)?;
    conn.flush().map_err(io)?;

    let mut reader = BufReader::new(conn);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).map_err(io)? == 0 {
        return Err(HttpError::Reset(
            crate::i18n::pick("closed before the response", "fermée avant la réponse").into(),
        ));
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            HttpError::Protocol(tr!(
                "status line \"{}\"",
                "ligne d'état « {} »",
                status_line.trim()
            ))
        })?;
    let (mut length, mut chunked, mut location) = (None, false, None);
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(io)? == 0 {
            return Err(HttpError::Protocol(
                crate::i18n::pick("truncated headers", "en-têtes tronqués").into(),
            ));
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::Protocol(tr!(
                "header \"{line}\"",
                "en-tête « {line} »"
            )));
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => {
                length = Some(value.trim().parse().map_err(|_| {
                    HttpError::Protocol(tr!(
                        "Content-Length \"{}\"",
                        "Content-Length « {} »",
                        value.trim()
                    ))
                })?)
            }
            "transfer-encoding" => chunked = value.to_ascii_lowercase().contains("chunked"),
            "location" => location = Some(value.trim().to_owned()),
            _ => {}
        }
    }
    let body = Body {
        reader,
        left: match chunked {
            true => Some(0),
            false => length,
        },
        chunked,
        done: !chunked && length == Some(0),
        location,
    };
    if status >= 400 {
        let text = body.text().unwrap_or_default();
        return Err(HttpError::Status {
            status,
            body: crate::eval::truncate_chars(&text, 500).to_owned(),
        });
    }
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    /// A one-connection server: reads the request head and body, then writes `pieces`
    /// with a pause between them, then closes. Returns the port and the request it got.
    fn serve(pieces: Vec<&'static str>, pause: Duration) -> (u16, thread::JoinHandle<String>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut head = String::new();
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(v) = line.strip_prefix("Content-Length: ") {
                    length = v.trim().parse().unwrap();
                }
                head.push_str(&line);
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0u8; length];
            reader.read_exact(&mut body).unwrap();
            let mut writer = stream;
            for piece in pieces {
                if writer.write_all(piece.as_bytes()).is_err() {
                    break;
                }
                let _ = writer.flush();
                thread::sleep(pause);
            }
            // A graceful end (FIN, then wait for the client to close): dropping the socket
            // at once may reach the client as a reset on Windows under load.
            let _ = writer.shutdown(std::net::Shutdown::Write);
            let _ = std::io::copy(&mut reader, &mut std::io::sink());
            head + &String::from_utf8(body).unwrap()
        });
        (port, handle)
    }

    const SECOND: Duration = Duration::from_secs(1);

    #[test]
    fn content_length_body_and_the_request_sent() {
        let (port, server) = serve(
            vec![
                "HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\nhello",
                " world",
            ],
            Duration::from_millis(20),
        );
        let (status, body) =
            request(port, "POST", "/completion", Some("k3y"), Some("{}"), SECOND).unwrap();
        assert_eq!(
            (status, body.text().unwrap().as_str()),
            (200, "hello world")
        );
        let sent = server.join().unwrap();
        assert!(sent.starts_with("POST /completion HTTP/1.1\r\n"), "{sent}");
        for header in [
            format!("Host: 127.0.0.1:{port}\r\n"),
            "Connection: close\r\n".into(),
            "Authorization: Bearer k3y\r\n".into(),
            "Content-Length: 2\r\n".into(),
        ] {
            assert!(sent.contains(&header), "{header} in {sent}");
        }
        assert!(sent.ends_with("\r\n\r\n{}"));
    }

    #[test]
    fn chunked_sse_split_anywhere() {
        // Chunk sizes in hex with an extension; an event and even a line cut across chunks.
        let (port, _server) = serve(
            vec![
                "HTTP/1.1 200 OK\r\ntransfer-encoding: Chunked\r\n\r\n",
                "c;ext=1\r\ndata: {\"a\":1\r\n",
                "6\r\n}\n\ndat\r\n",
                "16\r\na: {\"b\":2}\n\n: comment\n\r\n",
                "f\r\ndata: {\"c\":3}\n\n\r\n",
                // An unfinished last line is not an event (SSE), and is dropped.
                "8\r\ndata: 4\r\r\n",
                "0\r\n\r\n",
            ],
            Duration::from_millis(5),
        );
        let (_, body) = request(port, "GET", "/", None, None, SECOND).unwrap();
        let mut events = Vec::new();
        body.events(&mut |data| {
            events.push(data.to_owned());
            Ok(true)
        })
        .unwrap();
        assert_eq!(events, [r#"{"a":1}"#, r#"{"b":2}"#, r#"{"c":3}"#]);
    }

    #[test]
    fn events_stop_when_asked_and_bodies_end_on_close() {
        let (port, _server) = serve(
            vec!["HTTP/1.1 200 OK\r\n\r\ndata: 1\n\ndata: 2\n\ndata: 3\n\n"],
            Duration::ZERO,
        );
        let (_, body) = request(port, "GET", "/", None, None, SECOND).unwrap();
        let mut seen = Vec::new();
        body.events(&mut |data| {
            seen.push(data.to_owned());
            Ok(seen.len() < 2)
        })
        .unwrap();
        assert_eq!(seen, ["1", "2"]);
        // No length, no chunks: the body is what comes until the server closes.
        let (port, _server) = serve(vec!["HTTP/1.1 200 OK\r\n\r\nuntil close"], Duration::ZERO);
        let (_, body) = request(port, "GET", "/", None, None, SECOND).unwrap();
        assert_eq!(body.text().unwrap(), "until close");
    }

    #[test]
    fn errors_are_typed() {
        let (port, _server) = serve(
            vec!["HTTP/1.1 401 Unauthorized\r\nContent-Length: 15\r\n\r\nInvalid API Key"],
            Duration::ZERO,
        );
        assert_eq!(
            request(port, "GET", "/props", Some("wrong"), None, SECOND).err(),
            Some(HttpError::Status {
                status: 401,
                body: "Invalid API Key".into()
            })
        );
        let (port, _server) = serve(vec!["SSH-2.0-OpenSSH\r\n\r\n"], Duration::ZERO);
        assert!(matches!(
            request(port, "GET", "/", None, None, SECOND),
            Err(HttpError::Protocol(_))
        ));
        // A chunk cut by the server dying: a clean close, or a reset (Windows under load).
        let (port, _server) = serve(
            vec!["HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nonly six"],
            Duration::ZERO,
        );
        let (_, body) = request(port, "GET", "/", None, None, SECOND).unwrap();
        assert!(matches!(
            body.text(),
            Err(HttpError::Protocol(_) | HttpError::Reset(_))
        ));
        // Accepted, then closed without a word (a server still binding its routes).
        let (port, _server) = serve(vec![], Duration::ZERO);
        assert!(matches!(
            request(port, "GET", "/health", None, None, SECOND),
            Err(HttpError::Reset(_))
        ));
        // Nothing listens there any more.
        let closed = TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        assert!(matches!(
            request(closed, "GET", "/", None, None, SECOND),
            Err(HttpError::Connect { .. })
        ));
    }

    #[test]
    fn a_silent_server_times_out() {
        let (port, _server) = serve(
            vec!["HTTP/1.1 200 OK\r\n\r\n", "late"],
            Duration::from_millis(1500),
        );
        let (_, body) = request(port, "GET", "/", None, None, Duration::from_millis(200)).unwrap();
        assert_eq!(body.text(), Err(HttpError::Timeout));
    }
}
