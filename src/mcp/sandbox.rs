//! Path confinement: every path an agent sends is resolved by the OS (symlinks, `..`) and
//! must land under one of the directories the operator allowed. `--allow-dir` roots are
//! read and written; `--allow-read` roots (the source model) are only read: a path a tool
//! writes to is resolved with [`Sandbox::resolve`], which never accepts them.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Sandbox {
    roots: Vec<PathBuf>,
    read_roots: Vec<PathBuf>,
}

/// Names the offending argument only: echoing the resolved path would leak where a
/// symlink points, or whether something exists outside the sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxError {
    pub argument: String,
    /// The path is in an `--allow-read` root, which this argument may not use (the tool
    /// writes it, or never reads outside `--allow-dir`). Saying so leaks nothing: the
    /// agent may already read there.
    pub read_only_root: bool,
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.read_only_root {
            true => trw!(
                f,
                "\"{}\": read-only folder (--allow-read), only --allow-dir folders accept this \
                 path",
                "« {} » : dossier en lecture seule (--allow-read), seuls les dossiers \
                 --allow-dir acceptent ce chemin",
                self.argument
            ),
            false => trw!(
                f,
                "\"{}\": path outside the allowed folders (--allow-dir)",
                "« {} » : chemin hors des dossiers autorisés (--allow-dir)",
                self.argument
            ),
        }
    }
}

impl Sandbox {
    /// Every root must be an existing directory; it is canonicalized once here.
    pub fn new(dirs: &[PathBuf]) -> io::Result<Self> {
        if dirs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                crate::i18n::pick("no allowed folder", "aucun dossier autorisé"),
            ));
        }
        let roots = dirs
            .iter()
            .map(|dir| {
                let root = std::fs::canonicalize(dir).map_err(|e| {
                    io::Error::new(e.kind(), tr!("{}: {e}", "{} : {e}", dir.display()))
                })?;
                match root.is_dir() {
                    true => Ok(root),
                    false => Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        tr!(
                            "{} is not a folder",
                            "{} n'est pas un dossier",
                            dir.display()
                        ),
                    )),
                }
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            roots,
            read_roots: Vec::new(),
        })
    }

    /// Adds roots that tools may read but never write: each an existing folder or file (a
    /// single weights file), canonicalized once here.
    pub fn with_read_roots(mut self, paths: &[PathBuf]) -> io::Result<Self> {
        for path in paths {
            let root = std::fs::canonicalize(path).map_err(|e| {
                io::Error::new(e.kind(), tr!("{}: {e}", "{} : {e}", path.display()))
            })?;
            self.read_roots.push(root);
        }
        Ok(self)
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    pub fn read_roots(&self) -> &[PathBuf] {
        &self.read_roots
    }

    /// Base of relative paths when the caller gives none: the first allowed directory.
    pub fn base(&self) -> &Path {
        &self.roots[0]
    }

    /// A path a tool may write: absolute, resolved, inside an `--allow-dir` root. A path
    /// that does not exist yet (an export target, a backup directory) is accepted when its
    /// existing ancestor is inside. The default for any path argument.
    pub fn resolve(
        &self,
        argument: &str,
        path: &Path,
        base: &Path,
    ) -> Result<PathBuf, SandboxError> {
        self.resolve_in(argument, path, base, true)
    }

    /// The agent's working folder: `work/` of the first allowed directory.
    pub fn work_dir(&self) -> PathBuf {
        self.base().join("work")
    }

    /// A working file: relative paths start at [`Self::work_dir`], and the result stays
    /// under it, links and `..` resolved.
    pub fn resolve_work(&self, argument: &str, path: &Path) -> Result<PathBuf, SandboxError> {
        let work = self.work_dir();
        let resolved = self.resolve(argument, path, &work)?;
        match resolve_lenient(&work).is_some_and(|root| {
            resolve_lenient(&resolved).is_some_and(|file| file != root && within(&file, &root))
        }) {
            true => Ok(resolved),
            false => Err(SandboxError {
                argument: argument.to_owned(),
                read_only_root: false,
            }),
        }
    }

    /// Under an `--allow-read` root, even one nested in an `--allow-dir` (which `resolve`
    /// accepts): for the tools that must never write the source model.
    pub fn is_read_only(&self, path: &Path) -> bool {
        resolve_lenient(path).is_some_and(|p| self.read_roots.iter().any(|root| within(&p, root)))
    }

    /// A path a tool only reads: inside an `--allow-dir` or an `--allow-read` root.
    pub fn resolve_read(
        &self,
        argument: &str,
        path: &Path,
        base: &Path,
    ) -> Result<PathBuf, SandboxError> {
        self.resolve_in(argument, path, base, false)
    }

    fn resolve_in(
        &self,
        argument: &str,
        path: &Path,
        base: &Path,
        write: bool,
    ) -> Result<PathBuf, SandboxError> {
        let refused = || SandboxError {
            argument: argument.to_owned(),
            read_only_root: false,
        };
        let joined = match path.is_absolute() {
            true => path.to_path_buf(),
            false => base.join(path),
        };
        let resolved = resolve_lenient(&joined).ok_or_else(refused)?;
        // The Test items of a pipeline job (`<job>/private/`) are never served.
        let private = resolved
            .ancestors()
            .any(|dir| dir.join(crate::pipeline::job::PRIVATE_MARKER).is_file());
        if private {
            return Err(refused());
        }
        let checkpoints = write
            && resolved
                .ancestors()
                .any(|dir| dir.join(crate::checkpoint::MARKER).is_file());
        if checkpoints {
            return Err(refused());
        }
        let in_read_root = self.read_roots.iter().any(|root| within(&resolved, root));
        match self.roots.iter().any(|root| within(&resolved, root)) || (!write && in_read_root) {
            true => Ok(simplify(resolved)),
            false => Err(SandboxError {
                read_only_root: in_read_root,
                ..refused()
            }),
        }
    }
}

/// Canonicalizes the longest existing ancestor and appends the missing names. A missing
/// tail ending in `..` is refused, and so is a dangling symlink: following it on write
/// would create a file wherever it points.
fn resolve_lenient(path: &Path) -> Option<PathBuf> {
    let mut missing = Vec::new();
    let mut current = path;
    loop {
        if let Ok(found) = std::fs::canonicalize(current) {
            let mut resolved = found;
            resolved.extend(missing.iter().rev());
            return Some(resolved);
        }
        if std::fs::symlink_metadata(current).is_ok() {
            return None;
        }
        missing.push(current.file_name()?.to_os_string());
        current = current.parent().filter(|p| !p.as_os_str().is_empty())?;
    }
}

fn within(path: &Path, root: &Path) -> bool {
    let mut components = path.components();
    root.components().all(|r| {
        components
            .next()
            .is_some_and(|c| same_component(c.as_os_str(), r.as_os_str()))
    })
}

/// NTFS is case-insensitive (ASCII folding here, enough for drive letters and names).
#[cfg(windows)]
fn same_component(a: &std::ffi::OsStr, b: &std::ffi::OsStr) -> bool {
    a.to_string_lossy()
        .eq_ignore_ascii_case(&b.to_string_lossy())
}

#[cfg(not(windows))]
fn same_component(a: &std::ffi::OsStr, b: &std::ffi::OsStr) -> bool {
    a == b
}

/// `canonicalize` returns verbatim `\\?\C:\...` paths on Windows; external tools (Python,
/// inference engines) handle plain `C:\...` better. Only short drive paths are simplified.
#[cfg(windows)]
fn simplify(path: PathBuf) -> PathBuf {
    let plain = path
        .to_str()
        .and_then(|s| s.strip_prefix(r"\\?\"))
        .filter(|rest| {
            let b = rest.as_bytes();
            b.len() >= 3
                && b[0].is_ascii_alphabetic()
                && b[1] == b':'
                && b[2] == b'\\'
                && b.len() < 260
        });
    plain.map_or(path.clone(), PathBuf::from)
}

#[cfg(not(windows))]
fn simplify(path: PathBuf) -> PathBuf {
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sandbox() -> (tempfile::TempDir, tempfile::TempDir, Sandbox) {
        let allowed = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(allowed.path().join("m.safetensors"), "x").unwrap();
        std::fs::write(outside.path().join("secret.safetensors"), "x").unwrap();
        let sb = Sandbox::new(&[allowed.path().to_path_buf()]).unwrap();
        (allowed, outside, sb)
    }

    #[test]
    fn inside_paths_resolve_and_outside_paths_are_refused() {
        let (allowed, outside, sb) = sandbox();
        let base = sb.base().to_path_buf();
        let ok = sb
            .resolve("model", Path::new("m.safetensors"), &base)
            .unwrap();
        assert!(ok.is_absolute() && ok.ends_with("m.safetensors"));
        let nested = sb
            .resolve("backup_dir", Path::new("out/sub"), &base)
            .unwrap();
        assert!(
            nested.ends_with("out/sub"),
            "missing dirs anchored inside are allowed"
        );
        let new_file = sb
            .resolve("export_gguf", Path::new("new.gguf"), &base)
            .unwrap();
        assert!(new_file.ends_with("new.gguf"));

        let escape = format!(
            "../{}/secret.safetensors",
            outside.path().file_name().unwrap().to_string_lossy()
        );
        for path in [
            PathBuf::from(&escape),
            outside.path().join("secret.safetensors"),
            outside.path().join("absent.gguf"),
            PathBuf::from("m.safetensors/../../x"),
        ] {
            let err = sb.resolve("model", &path, &base).unwrap_err();
            assert_eq!(err.argument, "model");
            assert!(!err
                .to_string()
                .contains(&outside.path().display().to_string()));
        }
        let _ = allowed;
    }

    #[test]
    fn read_roots_are_read_but_never_written() {
        let (allowed, origin, sb) = sandbox();
        let weights = origin.path().join("secret.safetensors");
        let sb = sb.with_read_roots(&[origin.path().to_path_buf()]).unwrap();
        let base = sb.base().to_path_buf();
        assert!(sb.resolve_read("baseline", &weights, &base).is_ok());
        let err = sb.resolve("out", &weights, &base).unwrap_err();
        assert!(
            err.read_only_root && err.to_string().contains("read-only"),
            "{err}"
        );
        let new_file = origin.path().join("new.gguf");
        assert!(sb.resolve("export_gguf", &new_file, &base).is_err());
        // Outside every root, the message stays the usual one and says nothing more.
        let other = tempfile::tempdir().unwrap();
        let err = sb.resolve_read("model", other.path(), &base).unwrap_err();
        assert!(!err.read_only_root);
        assert!(err.to_string().ends_with("(--allow-dir)"), "{err}");
        // A single weights file as read root: its folder stays closed.
        let one = Sandbox::new(&[allowed.path().to_path_buf()])
            .unwrap()
            .with_read_roots(std::slice::from_ref(&weights))
            .unwrap();
        assert!(one.resolve_read("model", &weights, &base).is_ok());
        let sibling = origin.path().join("other.json");
        std::fs::write(&sibling, "{}").unwrap();
        assert!(one.resolve_read("model", &sibling, &base).is_err());
    }

    #[test]
    fn working_files_stay_under_work() {
        let (allowed, outside, sb) = sandbox();
        let work = sb.work_dir();
        let file = sb
            .resolve_work("path", Path::new("sets/pos.jsonl"))
            .unwrap();
        assert!(file.ends_with("work/sets/pos.jsonl") || file.ends_with(r"work\sets\pos.jsonl"));
        assert!(sb.resolve_work("path", &work.join("a.json")).is_ok());
        for path in [
            PathBuf::from("../m.safetensors"),
            PathBuf::from("."),
            allowed.path().join("m.safetensors"),
            outside.path().join("x.json"),
        ] {
            assert!(sb.resolve_work("path", &path).is_err(), "{path:?}");
        }
    }

    #[test]
    fn the_checkpoint_store_is_read_but_never_written_through_a_tool() {
        let (_allowed, _outside, sb) = sandbox();
        let store = sb.work_dir().join(crate::checkpoint::STORE_DIR);
        let snapshot = store.join("0001").join("model");
        std::fs::create_dir_all(&snapshot).unwrap();
        let base = sb.base().to_path_buf();
        assert!(sb.resolve_work("path", &store.join("notes.json")).is_ok());
        std::fs::write(store.join(crate::checkpoint::MARKER), b"").unwrap();
        assert!(sb.resolve_read("model", &snapshot, &base).is_ok());
        for path in [snapshot.join("config.json"), store.join("notes.json")] {
            assert!(sb.resolve("out", &path, &base).is_err(), "{path:?}");
            assert!(sb.resolve_work("path", &path).is_err(), "{path:?}");
        }
        assert!(sb.resolve_work("path", Path::new("sets/pos.jsonl")).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_pointing_outside_are_refused() {
        let (allowed, outside, sb) = sandbox();
        std::os::unix::fs::symlink(outside.path(), allowed.path().join("link")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("nope"), allowed.path().join("dangling"))
            .unwrap();
        let base = sb.base().to_path_buf();
        assert!(sb
            .resolve("model", Path::new("link/secret.safetensors"), &base)
            .is_err());
        assert!(sb
            .resolve("export_gguf", Path::new("dangling"), &base)
            .is_err());
    }

    #[cfg(windows)]
    #[test]
    fn verbatim_prefix_and_case_are_handled() {
        let (allowed, outside, sb) = sandbox();
        let base = sb.base().to_path_buf();
        let verbatim = PathBuf::from(format!(
            r"\\?\{}",
            allowed.path().join("m.safetensors").display()
        ));
        let ok = sb.resolve("model", &verbatim, &base).unwrap();
        assert!(
            !ok.to_string_lossy().starts_with(r"\\?\"),
            "simplified for external tools"
        );
        let upper = PathBuf::from(
            allowed
                .path()
                .join("M.SAFETENSORS")
                .to_string_lossy()
                .to_uppercase(),
        );
        assert!(
            sb.resolve("model", &upper, &base).is_ok(),
            "NTFS ignores case"
        );
        let outside_verbatim = PathBuf::from(format!(
            r"\\?\{}",
            outside.path().join("secret.safetensors").display()
        ));
        assert!(sb.resolve("model", &outside_verbatim, &base).is_err());
    }
}
