//! The direction file: one 1D F32 tensor `direction` plus `__metadata__`, written
//! atomically (sibling temporary file, then rename).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::error::{ExtractError, Result};

pub const TENSOR_NAME: &str = "direction";

/// `<out>.stats.json`, next to the direction file.
pub fn companion_path(out: &Path) -> PathBuf {
    let mut name = out
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".stats.json");
    out.with_file_name(name)
}

/// Creates the folder of an output file, so that a new `vectors/x.safetensors` just works.
pub fn ensure_parent(out: &Path) -> std::io::Result<()> {
    match out.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => std::fs::create_dir_all(dir),
        _ => Ok(()),
    }
}

/// Checked before any computation: an existing `--out` needs `--overwrite`, its folder is
/// created, and the engine only reads `.safetensors` directions.
pub fn check_output(out: &Path, overwrite: bool) -> Result<()> {
    let is_safetensors = out
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    if !is_safetensors {
        return Err(ExtractError::InvalidArgument(tr!(
            "{}: the .safetensors extension is required",
            "{} : l'extension .safetensors est requise",
            out.display()
        )));
    }
    ensure_parent(out).map_err(|e| {
        ExtractError::InvalidArgument(tr!(
            "output folder of {}: {e}",
            "dossier de sortie de {} : {e}",
            out.display()
        ))
    })?;
    if out.exists() && !overwrite {
        return Err(ExtractError::OutputExists(out.to_path_buf()));
    }
    let companion = companion_path(out);
    if companion.exists() && !overwrite {
        return Err(ExtractError::OutputExists(companion));
    }
    Ok(())
}

/// SafeTensors bytes with a sorted header: the same direction and metadata always give
/// the same file. (The `safetensors` serializer keeps metadata in a `HashMap`, whose order
/// changes from one run to the next.) The result is re-read by the `safetensors` crate.
pub fn encode(direction: &[f32], metadata: &BTreeMap<String, String>) -> Result<Vec<u8>> {
    encode_tensors(&[(TENSOR_NAME, direction)], metadata)
}

/// Several 1D F32 tensors with a sorted header, laid out in the given order; re-read by
/// the `safetensors` crate before being returned. One tensor gives the bytes `encode`
/// always produced.
pub fn encode_tensors(
    tensors: &[(&str, &[f32])],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let shaped: Vec<(&str, &[f32], usize)> = tensors.iter().map(|(n, v)| (*n, *v, 0)).collect();
    encode_shaped(&shaped, metadata)
}

/// [`encode_tensors`] with 2D tensors: `(name, values, rows)` is written with the shape
/// `[rows, values.len() / rows]`, one direction per row; `rows = 0` keeps the 1D shape.
pub fn encode_shaped(
    tensors: &[(&str, &[f32], usize)],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let shape_of = |values: &[f32], rows: usize| match rows {
        0 => vec![values.len()],
        _ => vec![rows, values.len() / rows],
    };
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), serde_json::json!(metadata));
    let mut data: Vec<u8> = Vec::new();
    for (name, values, rows) in tensors {
        if *rows > 0 && !values.len().is_multiple_of(*rows) {
            return Err(ExtractError::Compute(tr!(
                "tensor {name}: {} values do not make {rows} rows",
                "tenseur {name} : {} valeurs ne font pas {rows} lignes",
                values.len()
            )));
        }
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            (*name).to_owned(),
            serde_json::json!({ "dtype": "F32", "shape": shape_of(values, *rows), "data_offsets": [start, data.len()] }),
        );
    }
    let mut header = serde_json::Value::Object(header).to_string();
    // Data starts on an 8-byte boundary, as the safetensors writer does.
    while !(8 + header.len()).is_multiple_of(8) {
        header.push(' ');
    }
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);

    let parsed = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| {
        ExtractError::Compute(tr!(
            "unreadable output file: {e}",
            "fichier produit illisible : {e}"
        ))
    })?;
    for (name, values, rows) in tensors {
        let view = parsed
            .tensor(name)
            .map_err(|e| ExtractError::Compute(e.to_string()))?;
        if view.shape() != shape_of(values, *rows) || view.dtype() != safetensors::Dtype::F32 {
            return Err(ExtractError::Compute(tr!(
                "inconsistent tensor {name}",
                "tenseur {name} incohérent"
            )));
        }
    }
    Ok(bytes)
}

/// `<out>.leace.safetensors`, next to the direction file (same convention as the
/// companion `<out>.stats.json`).
pub fn leace_path(out: &Path) -> PathBuf {
    sidecar_path(out, "leace")
}

/// `<out>.<suffix>.safetensors`: an extra file of an extraction method.
pub fn sidecar_path(out: &Path, suffix: &str) -> PathBuf {
    let mut name = out
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(format!(".{suffix}.safetensors"));
    out.with_file_name(name)
}

fn io_error(path: &Path, e: std::io::Error) -> ExtractError {
    ExtractError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

/// Synced temporary sibling of `target` holding `bytes`.
fn write_temp(target: &Path, bytes: &[u8]) -> Result<PathBuf> {
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "direction.safetensors".into());
    let temp = target.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    let written = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| io_error(&temp, e))?;
        file.write_all(bytes).map_err(|e| io_error(&temp, e))?;
        file.sync_all().map_err(|e| io_error(&temp, e))
    })();
    match written {
        Ok(()) => Ok(temp),
        Err(e) => {
            let _ = std::fs::remove_file(&temp);
            Err(e)
        }
    }
}

/// The direction and its companion, both or neither: the two temporaries are written
/// first, the companion is renamed, then the direction; if that last rename fails the
/// companion is removed again. A failure never leaves a temporary behind.
pub fn write_pair_atomic(
    out: &Path,
    bytes: &[u8],
    companion: &[u8],
    overwrite: bool,
) -> Result<()> {
    let companion_out = companion_path(out);
    write_files_atomic(&[(out, bytes), (&companion_out, companion)], overwrite)
}

/// Every file or none: all temporaries are written first, existing targets refused unless
/// `overwrite`, then renamed from the last to the first (the main file lands last); if a
/// rename fails, the files already renamed are removed again. A failure never leaves a
/// temporary behind.
pub fn write_files_atomic(files: &[(&Path, &[u8])], overwrite: bool) -> Result<()> {
    let mut temps: Vec<PathBuf> = Vec::with_capacity(files.len());
    let cleanup = |temps: &[PathBuf]| {
        for t in temps {
            let _ = std::fs::remove_file(t);
        }
    };
    for (target, bytes) in files {
        match write_temp(target, bytes) {
            Ok(t) => temps.push(t),
            Err(e) => {
                cleanup(&temps);
                return Err(e);
            }
        }
    }
    for (target, _) in files {
        if target.exists() && !overwrite {
            cleanup(&temps);
            return Err(ExtractError::OutputExists(target.to_path_buf()));
        }
    }
    let mut renamed: Vec<&Path> = Vec::with_capacity(files.len());
    for ((target, _), temp) in files.iter().zip(&temps).rev() {
        if let Err(e) = std::fs::rename(temp, target) {
            cleanup(&temps);
            for done in &renamed {
                let _ = std::fs::remove_file(done);
            }
            return Err(io_error(target, e));
        }
        renamed.push(target);
    }
    Ok(())
}

/// Temporary sibling (same volume, so `rename` is atomic), synced, then renamed over
/// `out`. Any failure removes the temporary: no partial file is ever left behind.
pub fn write_atomic(out: &Path, bytes: &[u8], overwrite: bool) -> Result<()> {
    let io = |path: &Path, e: std::io::Error| ExtractError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    };
    let name = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "direction.safetensors".into());
    let temp: PathBuf = out.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    let result = (|| {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| io(&temp, e))?;
        file.write_all(bytes).map_err(|e| io(&temp, e))?;
        file.sync_all().map_err(|e| io(&temp, e))?;
        drop(file);
        // Re-checked at the last moment: the file may have appeared during the run.
        if out.exists() && !overwrite {
            return Err(ExtractError::OutputExists(out.to_path_buf()));
        }
        std::fs::rename(&temp, out).map_err(|e| io(out, e))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> BTreeMap<String, String> {
        [("layer", "2"), ("site", "resid_post"), ("model", "m")]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    #[test]
    fn encoded_file_is_deterministic_and_readable_by_the_engine() {
        let v = [0.6f32, -0.8, 0.0];
        let a = encode(&v, &meta()).unwrap();
        assert_eq!(a, encode(&v, &meta()).unwrap());
        assert_eq!((8 + u64::from_le_bytes(a[..8].try_into().unwrap())) % 8, 0);
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("d.safetensors");
        write_atomic(&out, &a, false).unwrap();
        assert_eq!(
            crate::engine::load_direction_vector(&out, Some(TENSOR_NAME)).unwrap(),
            v
        );
        assert_eq!(crate::engine::load_direction_vector(&out, None).unwrap(), v);
        let (_, metadata) = safetensors::SafeTensors::read_metadata(&a).unwrap();
        assert_eq!(metadata.metadata().as_ref().unwrap()["layer"], "2");
    }

    #[test]
    fn existing_output_and_bad_targets_are_refused_without_residue() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("d.safetensors");
        std::fs::write(&out, "keep").unwrap();
        assert!(matches!(
            check_output(&out, false),
            Err(ExtractError::OutputExists(_))
        ));
        assert!(check_output(&out, true).is_ok());
        assert!(matches!(
            write_atomic(&out, b"new", false),
            Err(ExtractError::OutputExists(_))
        ));
        assert_eq!(std::fs::read(&out).unwrap(), b"keep");
        write_atomic(&out, b"new", true).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), b"new");
        let leftovers = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(leftovers, 1, "no temporary file left");
        let nested = dir.path().join("absent/d.safetensors");
        assert!(check_output(&nested, false).is_ok());
        assert!(nested.parent().unwrap().is_dir(), "its folder is created");
        assert!(check_output(&out.join("d.safetensors"), false).is_err());
        assert!(check_output(&dir.path().join("d.json"), false).is_err());
    }
}
