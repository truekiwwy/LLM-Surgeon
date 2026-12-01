//! `surgeon backend install llama-cpp`: llama.cpp's `llama-server` built for Vulkan, the
//! universal GPU engine (AMD, NVIDIA and Intel GPUs on Windows and Linux, no WSL) that
//! `--backend auto` runs when the GPU's Rust engine (hipfire, mistral.rs) is not ready.
//!
//! One official build is pinned, with the SHA-256 of each archive. The archive is downloaded
//! into memory over rustls (src/eval/http.rs) and refused unless its digest is the pinned
//! one, before anything is written. It is then unpacked into a hidden staging folder next to
//! the target (no entry leaves it, links become copies of the files they name) and renamed
//! into place: a refused or failed install leaves no target folder behind.
//!
//! ```text
//! <data>/components/llama.cpp/b12774-vulkan/llama-server[.exe] and its ggml/llama libraries
//! <data>: $WEIGHT_SURGEON_DATA_DIR, else %LOCALAPPDATA%\weight-surgeon (Windows), else
//!         $XDG_DATA_HOME/weight-surgeon or ~/.local/share/weight-surgeon (surgeon-gui's)
//! ```
//!
//! Installing software is the operator's act: the command is CLI only, the MCP server never
//! downloads an engine. Every lookup of a llama.cpp tool finds this copy
//! (`eval::generator::locate_binary`).

use std::borrow::Cow;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use crate::eval::http;

/// The pinned llama.cpp build: the one of the stable release v1.1.0.
pub const TAG: &str = "b12774";
/// Where the official archives of [`TAG`] are published.
pub const RELEASES_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b12774";
/// The data folder, instead of the platform's (tests, portable installs).
pub const DATA_DIR_ENV: &str = "WEIGHT_SURGEON_DATA_DIR";

/// The Vulkan archives of [`TAG`]: OS, architecture, file name, SHA-256 (the digests GitHub
/// publishes for the release assets, checked against a download).
const ASSETS: [(&str, &str, &str, &str); 4] = [
    (
        "windows",
        "x86_64",
        "llama-b12774-bin-win-vulkan-x64.zip",
        "d29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22",
    ),
    (
        "windows",
        "aarch64",
        "llama-b12774-bin-win-vulkan-arm64.zip",
        "f361ee4fe49562933b2b795519bc39174eebcb2b4cf61f4ad0cc5fb42abe9e53",
    ),
    (
        "linux",
        "x86_64",
        "llama-b12774-bin-ubuntu-vulkan-x64.tar.gz",
        "75b7044df1232bd5bc78ffc753f14a5a44d9f3b5c67228b6103705c57084d02d",
    ),
    (
        "linux",
        "aarch64",
        "llama-b12774-bin-ubuntu-vulkan-arm64.tar.gz",
        "e5023727501802ee7692396cf2a018790bb2f0acf989d8c8964bb44ea2b25c7b",
    ),
];

/// A release archive is about 40 MiB and unpacks to about 150 MiB: these only stop a
/// server or an archive that would fill the memory.
const MAX_ARCHIVE: usize = 512 << 20;
const MAX_UNPACKED: usize = 2 << 30;
const MAX_REDIRECTS: usize = 5;
/// Per read: a stalled download fails instead of hanging.
const TIMEOUT: Duration = Duration::from_secs(60);

/// The archive and its SHA-256 for this OS and architecture; `None` where llama.cpp
/// publishes no Vulkan build (macOS runs Metal, through mistral.rs).
pub fn pinned() -> Option<(&'static str, &'static str)> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    ASSETS
        .iter()
        .find(|asset| asset.0 == os && asset.1 == arch)
        .map(|asset| (asset.2, asset.3))
}

/// What to do when no GPU engine is ready, for the messages of `backend detect`, `doctor`
/// and a llama.cpp tool not found.
pub fn install_hint() -> String {
    match pinned() {
        Some(_) => crate::i18n::pick(
            "run `surgeon backend install llama-cpp` (llama.cpp, Vulkan)",
            "lancez `surgeon backend install llama-cpp` (llama.cpp, Vulkan)",
        )
        .into(),
        None => tr!(
            "install llama.cpp (no pinned Vulkan build for {}/{})",
            "installez llama.cpp (aucune version Vulkan épinglée pour {}/{})",
            std::env::consts::OS,
            std::env::consts::ARCH
        ),
    }
}

/// `$WEIGHT_SURGEON_DATA_DIR`, else the platform's data folder; `None` when the user
/// configuration is disabled (the tests: no test sees the machine's own install).
pub fn data_dir() -> Option<PathBuf> {
    let env = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = env(DATA_DIR_ENV) {
        return Some(PathBuf::from(dir));
    }
    if env(super::NO_USER_CONFIG_ENV).is_some_and(|v| v != "0") {
        return None;
    }
    let base = match cfg!(windows) {
        true => env("LOCALAPPDATA").map(PathBuf::from),
        false => env("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))),
    };
    base.map(|b| b.join("weight-surgeon"))
}

/// The folder of the pinned build, installed or not.
pub fn install_dir() -> Option<PathBuf> {
    let name = format!("{TAG}-vulkan");
    data_dir().map(|d| d.join("components").join("llama.cpp").join(name))
}

/// `llama-server`, `llama-server.exe` on Windows.
pub fn server_file() -> String {
    format!("llama-server{}", std::env::consts::EXE_SUFFIX)
}

/// Downloads `url` (https only, redirections followed), checks its SHA-256 against `sha256`
/// before anything is written, unpacks it (`.zip` or `.tar.gz`) and moves it to `target`,
/// whose parent is created. Returns the `llama-server` installed. Whatever fails, nothing
/// is left at `target`.
pub fn install(
    url: &str,
    sha256: &str,
    ca_cert: Option<&Path>,
    target: &Path,
) -> Result<PathBuf, String> {
    let archive = download(url, ca_cert)?;
    let actual = crate::bench::sha256_hex(&archive);
    if !actual.eq_ignore_ascii_case(sha256) {
        return Err(tr!(
            "{url}: SHA-256 {actual}, pinned {sha256}: archive refused, nothing installed",
            "{url} : SHA-256 {actual}, épinglé {sha256} : archive refusée, rien n'est installé"
        ));
    }
    let tar;
    let entries = if url.ends_with(".zip") {
        read_zip(&archive)?
    } else if url.ends_with(".tar.gz") {
        tar = gunzip(&archive)?;
        read_tar(&tar)?
    } else {
        return Err(tr!(
            "{url}: .zip or .tar.gz expected",
            "{url} : .zip ou .tar.gz attendu"
        ));
    };
    let (Some(parent), Some(name)) = (target.parent(), target.file_name()) else {
        return Err(tr!(
            "{}: not an install folder",
            "{} : pas un dossier d'installation",
            target.display()
        ));
    };
    let staging = Staging(parent.join(format!(
        ".{}.partial-{}",
        name.to_string_lossy(),
        std::process::id()
    )));
    let io = |path: &Path, e: std::io::Error| tr!("{}: {e}", "{} : {e}", path.display());
    unpack(&entries, &staging.0)?;
    let server = staging.0.join(server_file());
    if !is_executable(&server) {
        return Err(tr!(
            "the archive has no executable {}: nothing installed",
            "l'archive n'a pas de {} exécutable : rien n'est installé",
            server_file()
        ));
    }
    fs::rename(&staging.0, target).map_err(|e| io(target, e))?;
    Ok(target.join(server_file()))
}

/// A staging folder, removed with what it holds unless it was renamed into place.
struct Staging(PathBuf);

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

/// A Windows program starts with the `MZ` of its PE header.
#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 2];
    let read = fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic));
    read.is_ok() && magic == *b"MZ"
}

// ------------------------------------------------------------------ download

enum Got {
    Body(Vec<u8>),
    Moved(String),
}

fn download(url: &str, ca_cert: Option<&Path>) -> Result<Vec<u8>, String> {
    let mut url = url.to_owned();
    for _ in 0..=MAX_REDIRECTS {
        match get(&url, ca_cert)? {
            Got::Body(bytes) => return Ok(bytes),
            Got::Moved(to) => url = to,
        }
    }
    Err(tr!(
        "{url}: too many redirections",
        "{url} : trop de redirections"
    ))
}

/// One GET. TLS only: the digest proves the bytes, TLS keeps a redirection from being
/// forged; a redirection to `http://` is refused like any other URL.
fn get(url: &str, ca_cert: Option<&Path>) -> Result<Got, String> {
    let fail = |e: String| tr!("{url}: {e}", "{url} : {e}");
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| fail(crate::i18n::pick("https:// expected", "https:// attendu").into()))?;
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let endpoint = http::Endpoint::parse(&format!("https://{authority}"), ca_cert)?;
    let path = if path.is_empty() { "/" } else { path };
    let (status, mut body) =
        http::send(&endpoint, "GET", path, None, None, TIMEOUT).map_err(|e| fail(e.to_string()))?;
    if (300..400).contains(&status) {
        return body.location.take().map(Got::Moved).ok_or_else(|| {
            fail(tr!(
                "redirection {status} without a Location",
                "redirection {status} sans Location"
            ))
        });
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = body.next_bytes().map_err(|e| fail(e.to_string()))? {
        bytes.extend_from_slice(&chunk);
        if bytes.len() > MAX_ARCHIVE {
            return Err(fail(tr!(
                "more than {} MiB",
                "plus de {} Mio",
                MAX_ARCHIVE >> 20
            )));
        }
    }
    Ok(Got::Body(bytes))
}

// ------------------------------------------------------------------ archives

#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Dir,
    /// Unix permission bits, 0 when the archive gives none.
    File(u32),
    /// The file a symbolic link names.
    Link(String),
}

struct Entry<'a> {
    name: String,
    kind: Kind,
    data: Cow<'a, [u8]>,
}

fn corrupt() -> String {
    crate::i18n::pick(
        "corrupt or unsupported archive",
        "archive corrompue ou non prise en charge",
    )
    .into()
}

/// A little-endian integer of 2 or 4 bytes.
fn le(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rev()
        .fold(0, |n, &b| (n << 8) | usize::from(b))
}

/// The entries of a zip: stored or deflated, no encryption, no ZIP64 (a release archive
/// needs neither).
fn read_zip(zip: &[u8]) -> Result<Vec<Entry<'_>>, String> {
    // The end of central directory record: the last signature in the final 64 KiB + 22.
    let first = zip.len().saturating_sub(22 + 0xFFFF);
    let last = zip.len().checked_sub(22).ok_or_else(corrupt)?;
    let eocd = (first..=last)
        .rev()
        .find(|&i| zip[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(corrupt)?;
    let count = le(&zip[eocd + 10..eocd + 12]);
    let mut at = le(&zip[eocd + 16..eocd + 20]);
    let (mut entries, mut total) = (Vec::with_capacity(count), 0usize);
    for _ in 0..count {
        let h = zip.get(at..at + 46).ok_or_else(corrupt)?;
        let name_len = le(&h[28..30]);
        let name = zip.get(at + 46..at + 46 + name_len).ok_or_else(corrupt)?;
        let name = String::from_utf8_lossy(name).into_owned();
        let (flags, method) = (le(&h[8..10]), le(&h[10..12]));
        let (packed, size, local) = (le(&h[20..24]), le(&h[24..28]), le(&h[42..46]));
        let mode = (le(&h[38..42]) >> 16) as u32;
        let zip64 = [packed, size, local].contains(&0xFFFF_FFFF);
        if h[..4] != [0x50, 0x4b, 0x01, 0x02] || flags & 1 != 0 || zip64 {
            return Err(corrupt());
        }
        at += 46 + name_len + le(&h[30..32]) + le(&h[32..34]);
        total += size;
        if total > MAX_UNPACKED {
            return Err(corrupt());
        }
        let l = zip.get(local..local + 30).ok_or_else(corrupt)?;
        if l[..4] != [0x50, 0x4b, 0x03, 0x04] {
            return Err(corrupt());
        }
        let start = local + 30 + le(&l[26..28]) + le(&l[28..30]);
        let raw = zip.get(start..start + packed).ok_or_else(corrupt)?;
        let data = match method {
            0 => Cow::Borrowed(raw),
            8 => Cow::Owned(
                miniz_oxide::inflate::decompress_to_vec_with_limit(raw, size)
                    .map_err(|_| corrupt())?,
            ),
            _ => return Err(corrupt()),
        };
        if data.len() != size {
            return Err(corrupt());
        }
        let kind = match () {
            _ if name.ends_with('/') => Kind::Dir,
            _ if mode & 0o170_000 == 0o120_000 => {
                Kind::Link(String::from_utf8_lossy(&data).into_owned())
            }
            _ => Kind::File(mode & 0o777),
        };
        entries.push(Entry { name, kind, data });
    }
    Ok(entries)
}

/// The content of a gzip file (one member). Its CRC is not checked: the SHA-256 was.
fn gunzip(gz: &[u8]) -> Result<Vec<u8>, String> {
    let head = gz.get(..10).filter(|h| h[..3] == [0x1f, 0x8b, 8]);
    let flags = head.ok_or_else(corrupt)?[3];
    let mut at = 10;
    if flags & 4 != 0 {
        at += 2 + le(gz.get(at..at + 2).ok_or_else(corrupt)?);
    }
    // FNAME then FCOMMENT: zero-terminated.
    for bit in [8, 16] {
        if flags & bit != 0 {
            let rest = gz.get(at..).ok_or_else(corrupt)?;
            at += rest.iter().position(|&b| b == 0).ok_or_else(corrupt)? + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    let deflated = gz.get(at..gz.len().saturating_sub(8)).ok_or_else(corrupt)?;
    miniz_oxide::inflate::decompress_to_vec_with_limit(deflated, MAX_UNPACKED)
        .map_err(|_| corrupt())
}

/// The entries of a ustar or GNU tar: files, folders and symbolic links. Any other type
/// (hard links, devices, long-name extensions) is refused.
fn read_tar(tar: &[u8]) -> Result<Vec<Entry<'_>>, String> {
    let text = |b: &[u8]| {
        let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
        String::from_utf8_lossy(&b[..end]).into_owned()
    };
    let octal = |b: &[u8]| match text(b).trim() {
        "" => Some(0),
        digits => usize::from_str_radix(digits, 8).ok(),
    };
    let (mut entries, mut at) = (Vec::new(), 0);
    while let Some(h) = tar.get(at..at + 512) {
        if h.iter().all(|&b| b == 0) {
            break;
        }
        let size = octal(&h[124..136]).ok_or_else(corrupt)?;
        let data = tar.get(at + 512..at + 512 + size).ok_or_else(corrupt)?;
        at += 512 + size.div_ceil(512) * 512;
        let mut name = text(&h[..100]);
        let prefix = text(&h[345..500]);
        // POSIX ustar splits long names; the GNU header has no prefix field there.
        if h[257..263] == *b"ustar\0" && !prefix.is_empty() {
            name = format!("{prefix}/{name}");
        }
        let kind = match h[156] {
            b'0' | 0 | b'7' => Kind::File(octal(&h[100..108]).ok_or_else(corrupt)? as u32),
            b'5' => Kind::Dir,
            b'2' => Kind::Link(text(&h[157..257])),
            other => {
                return Err(tr!(
                    "tar entry \"{name}\" of type '{}' refused",
                    "entrée tar « {name} » de type '{}' refusée",
                    other as char
                ))
            }
        };
        entries.push(Entry {
            name,
            kind,
            data: Cow::Borrowed(data),
        });
    }
    Ok(entries)
}

/// The relative path of an entry, `None` when it could leave the folder: absolute, a
/// drive letter, `..`, an NTFS stream (`name:stream`), NUL. `\` separates too.
fn safe_relative(name: &str) -> Option<PathBuf> {
    let name = name.replace('\\', "/");
    if name.starts_with('/') || name.contains('\0') {
        return None;
    }
    let mut out = PathBuf::new();
    for part in name.split('/') {
        match part {
            "" | "." => {}
            ".." => return None,
            p if p.contains(':') => return None,
            p => out.push(p),
        }
    }
    let clean = out.components().all(|c| matches!(c, Component::Normal(_)));
    (clean && out.components().next().is_some()).then_some(out)
}

/// Writes `entries` under `dest` (created). A single top folder wrapping everything
/// (`llama-b12774/`) is dropped. Links become copies of the file of the same folder they
/// name, resolved in chains (`libllama.so -> libllama.so.1 -> libllama.so.1.1.0`); a link
/// to anything else is refused, so no file outside the archive is ever read.
fn unpack(entries: &[Entry], dest: &Path) -> Result<(), String> {
    let io = |path: &Path, e: std::io::Error| tr!("{}: {e}", "{} : {e}", path.display());
    let paths = entries
        .iter()
        .map(|e| {
            safe_relative(&e.name).ok_or_else(|| {
                tr!(
                    "archive entry \"{}\" refused: it would leave the install folder",
                    "entrée d'archive « {} » refusée : elle sortirait du dossier d'installation",
                    e.name
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let root = paths.first().and_then(|p| p.components().next());
    let root = root.map(|c| PathBuf::from(c.as_os_str()));
    let wrapped = root.as_ref().is_some_and(|root| {
        entries
            .iter()
            .zip(&paths)
            .all(|(e, p)| p.starts_with(root) && (p != root || e.kind == Kind::Dir))
    });
    fs::create_dir_all(dest).map_err(|e| io(dest, e))?;
    let mut links = Vec::new();
    for (entry, path) in entries.iter().zip(&paths) {
        let relative = match (&root, wrapped) {
            (Some(root), true) => path.strip_prefix(root).unwrap_or(path),
            _ => path,
        };
        if relative.as_os_str().is_empty() {
            continue;
        }
        let at = dest.join(relative);
        match &entry.kind {
            Kind::Dir => fs::create_dir_all(&at).map_err(|e| io(&at, e))?,
            Kind::File(mode) => {
                if let Some(dir) = at.parent() {
                    fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
                }
                fs::write(&at, &entry.data).map_err(|e| io(&at, e))?;
                set_mode(&at, *mode).map_err(|e| io(&at, e))?;
            }
            Kind::Link(target) => {
                let sibling = !target.is_empty()
                    && !matches!(target.as_str(), "." | "..")
                    && !target.contains(['/', '\\', ':', '\0']);
                if !sibling {
                    return Err(tr!(
                        "link \"{}\" -> \"{target}\" refused: only a file of the same folder",
                        "lien « {} » -> « {target} » refusé : seulement un fichier du même dossier",
                        entry.name
                    ));
                }
                links.push((at, target.as_str()));
            }
        }
    }
    while !links.is_empty() {
        let (ready, waiting): (Vec<_>, Vec<_>) = links
            .into_iter()
            .partition(|(at, target)| at.with_file_name(target).is_file());
        if ready.is_empty() {
            let (at, target) = &waiting[0];
            return Err(tr!(
                "link {} -> {target}: no such file in the archive",
                "lien {} -> {target} : aucun fichier de ce nom dans l'archive",
                at.display()
            ));
        }
        for (at, target) in &ready {
            fs::copy(at.with_file_name(target), at).map_err(|e| io(at, e))?;
        }
        links = waiting;
    }
    Ok(())
}

/// The archive's permissions without write for others or set-id bits (0o644 when none).
#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let mode = if mode == 0 { 0o644 } else { mode & 0o755 };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_mode(_: &Path, _: u32) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zip of `(name, data, deflated)` entries, as `zip` or 7-Zip write them.
    fn zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let (mut out, mut central) = (Vec::new(), Vec::new());
        let u16le = |v: usize| (v as u16).to_le_bytes();
        let u32le = |v: usize| (v as u32).to_le_bytes();
        for (name, data, deflated) in entries {
            let packed = match deflated {
                true => miniz_oxide::deflate::compress_to_vec(data, 6),
                false => data.to_vec(),
            };
            let method = if *deflated { 8 } else { 0 };
            let offset = out.len();
            out.extend([0x50, 0x4b, 0x03, 0x04, 20, 0, 0, 0]);
            out.extend(u16le(method));
            out.extend([0; 8]); // time, date, CRC (not checked)
            out.extend(u32le(packed.len()));
            out.extend(u32le(data.len()));
            out.extend(u16le(name.len()));
            out.extend(u16le(0));
            out.extend(name.as_bytes());
            out.extend(&packed);
            central.extend([0x50, 0x4b, 0x01, 0x02, 20, 0, 20, 0, 0, 0]);
            central.extend(u16le(method));
            central.extend([0; 8]);
            central.extend(u32le(packed.len()));
            central.extend(u32le(data.len()));
            central.extend(u16le(name.len()));
            central.extend([0; 12]); // extra, comment, disk, internal and external attributes
            central.extend(u32le(offset));
            central.extend(name.as_bytes());
        }
        let at = out.len();
        out.extend(&central);
        out.extend([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend(u16le(entries.len()));
        out.extend(u16le(entries.len()));
        out.extend(u32le(central.len()));
        out.extend(u32le(at));
        out.extend([0, 0]);
        out
    }

    fn entry(name: &str, kind: Kind, data: &'static [u8]) -> Entry<'static> {
        Entry {
            name: name.into(),
            kind,
            data: Cow::Borrowed(data),
        }
    }

    #[test]
    fn a_zip_unpacks_its_stored_and_deflated_entries() {
        let dll = vec![7u8; 10_000];
        let archive = zip(&[
            ("llama-server.exe", b"MZ server", false),
            ("ggml-vulkan.dll", &dll, true),
            ("sub/", b"", false),
            ("sub/LICENSE", b"MIT", true),
        ]);
        let entries = read_zip(&archive).unwrap();
        let dir = tempfile::tempdir().unwrap();
        unpack(&entries, dir.path()).unwrap();
        let read = |name: &str| fs::read(dir.path().join(name)).unwrap();
        assert_eq!(read("llama-server.exe"), b"MZ server");
        assert_eq!(read("ggml-vulkan.dll"), dll);
        assert_eq!(read("sub/LICENSE"), b"MIT");
        // A cut archive is an error, never a panic.
        for cut in [0, 10, archive.len() / 2, archive.len() - 1] {
            assert!(read_zip(&archive[..cut]).is_err(), "cut at {cut}");
        }
    }

    #[test]
    fn a_gzip_member_is_inflated_past_its_optional_fields() {
        let tar = b"tar bytes".repeat(100);
        let mut gz = vec![0x1f, 0x8b, 8, 8 | 16, 0, 0, 0, 0, 0, 3];
        gz.extend(b"name.tar\0comment\0");
        gz.extend(miniz_oxide::deflate::compress_to_vec(&tar, 6));
        gz.extend([0; 8]);
        assert_eq!(gunzip(&gz).unwrap(), tar);
        assert!(gunzip(b"PK\x03\x04 not a gzip").is_err());
    }

    #[test]
    fn no_entry_leaves_the_install_folder() {
        for name in [
            "../evil",
            "a/../../evil",
            "/etc/passwd",
            "\\\\server\\share\\x",
            "C:/Windows/evil.dll",
            "llama-server.exe:stream",
            "",
        ] {
            assert_eq!(safe_relative(name), None, "{name:?}");
            let dir = tempfile::tempdir().unwrap();
            let entries = [entry(name, Kind::File(0), b"x")];
            assert!(unpack(&entries, dir.path()).is_err(), "{name:?}");
        }
        assert_eq!(
            safe_relative("bin\\llama-server.exe"),
            Some(PathBuf::from("bin/llama-server.exe"))
        );
    }

    #[test]
    fn links_become_copies_of_a_file_of_their_folder_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        let entries = [
            entry("llama-b1/", Kind::Dir, b""),
            entry(
                "llama-b1/libllama.so",
                Kind::Link("libllama.so.1".into()),
                b"",
            ),
            entry(
                "llama-b1/libllama.so.1",
                Kind::Link("libllama.so.1.1.0".into()),
                b"",
            ),
            entry("llama-b1/libllama.so.1.1.0", Kind::File(0o755), b"ELF"),
        ];
        unpack(&entries, &out).unwrap();
        // The wrapping folder is dropped, the chain resolved, no link created.
        for name in ["libllama.so", "libllama.so.1", "libllama.so.1.1.0"] {
            let path = out.join(name);
            assert_eq!(fs::read(&path).unwrap(), b"ELF", "{name}");
            assert!(!fs::symlink_metadata(&path).unwrap().is_symlink());
        }
        let secret = dir.path().join("secret");
        fs::write(&secret, b"outside").unwrap();
        for target in ["../secret", "/etc/passwd", "..", "missing.so"] {
            let out = dir.path().join(format!("o{}", target.len()));
            let entries = [
                entry("lib.so", Kind::Link(target.into()), b""),
                entry("llama-server", Kind::File(0o755), b"ELF"),
            ];
            assert!(unpack(&entries, &out).is_err(), "{target}");
        }
    }

    #[test]
    fn every_vulkan_build_is_pinned_with_its_digest() {
        assert!(RELEASES_URL.ends_with(TAG));
        for (os, _, name, sha) in ASSETS {
            assert!(name.starts_with(&format!("llama-{TAG}-bin-")), "{name}");
            assert!(name.contains("vulkan"), "{name}");
            assert_eq!(name.ends_with(".zip"), os == "windows", "{name}");
            assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        let desktop = matches!(std::env::consts::OS, "windows" | "linux")
            && matches!(std::env::consts::ARCH, "x86_64" | "aarch64");
        assert_eq!(pinned().is_some(), desktop);
    }
}
