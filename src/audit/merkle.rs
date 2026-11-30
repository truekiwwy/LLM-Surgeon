//! Merkle root of a model: every byte of its weight files and of the files beside them is
//! under exactly one leaf, so changing any of them changes the root.
//!
//! ```text
//! leaf     SHA-256(0x00 || JSON {kind, name, dtype, shape, sha256})
//!          tensor  one per tensor: name, dtype, shape, SHA-256 of its stored bytes
//!                  (GGUF: up to the next tensor, alignment padding included)
//!          header  one per weight file: the bytes before its first tensor
//!          file    one per other top-level file (config.json, tokenizer...)
//! order    leaves sorted by (kind, name); duplicate tensor names are refused
//! node     SHA-256(0x01 || left || right); an odd node is carried up unchanged
//! ```
//!
//! Left out: hidden files and `apply` backups (`<name>.bak-<secs>-<n>`), which come and go
//! beside a model without being part of it, and subdirectories.

use std::collections::BTreeSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::hex;

/// What an attestation records of one model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDigest {
    /// `safetensors` or `gguf`.
    pub format: String,
    pub merkle_root: String,
    pub tensors: usize,
    pub files: usize,
}

#[derive(Serialize)]
struct Leaf {
    kind: &'static str,
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    dtype: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    shape: Option<Vec<u64>>,
    sha256: String,
}

impl Leaf {
    fn hash(&self) -> [u8; 32] {
        let json = serde_json::to_vec(self).expect("a leaf always serializes");
        let mut h = Sha256::new();
        h.update([0u8]);
        h.update(json);
        h.finalize().into()
    }
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// The root of leaves already in their final order.
fn root(leaves: Vec<[u8; 32]>) -> [u8; 32] {
    let mut level = leaves;
    if level.is_empty() {
        return Sha256::digest([]).into();
    }
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| match pair {
                [l, r] => {
                    let mut h = Sha256::new();
                    h.update([1u8]);
                    h.update(l);
                    h.update(r);
                    h.finalize().into()
                }
                [one] => *one,
                _ => unreachable!("chunks(2)"),
            })
            .collect();
    }
    level[0]
}

fn io(path: &Path, e: impl std::fmt::Display) -> String {
    tr!("{}: {e}", "{} : {e}", path.display())
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn is_backup_or_hidden(name: &str) -> bool {
    name.starts_with('.') || name.contains(".bak-")
}

fn safetensors_leaves(path: &Path) -> Result<Vec<Leaf>, String> {
    let model = crate::engine::ReadOnlyModel::open(path).map_err(|e| io(path, e))?;
    let index = model.index();
    // The tensors cover every byte after the header (checked by the safetensors parser).
    let mut head = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(8 + index.header_len as u64).read_to_end(&mut head))
        .map_err(|e| io(path, e))?;
    let header = Leaf {
        kind: "header",
        name: file_name(path),
        dtype: None,
        shape: None,
        sha256: sha(&head),
    };
    let mut leaves = index
        .tensors
        .par_iter()
        .map(|t| {
            let view = model.tensor(&t.name).map_err(|e| io(path, e))?;
            Ok(Leaf {
                kind: "tensor",
                name: t.name.clone(),
                dtype: Some(t.dtype.to_string()),
                shape: Some(t.shape.iter().map(|&d| d as u64).collect()),
                sha256: sha(view.bytes),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    leaves.push(header);
    Ok(leaves)
}

fn gguf_leaves(path: &Path) -> Result<Vec<Leaf>, String> {
    let file = fs::File::open(path).map_err(|e| io(path, e))?;
    let map = crate::kernel::map_read(&file).map_err(|e| io(path, e))?;
    let parsed = crate::patch::gguf::parse(&map).map_err(|e| io(path, e))?;
    let mut tensors: Vec<_> = parsed.tensors.iter().collect();
    tensors.sort_by_key(|t| t.start);
    let len = map.len() as u64;
    let first = tensors.first().map_or(len, |t| t.start) as usize;
    let mut leaves = vec![Leaf {
        kind: "header",
        name: file_name(path),
        dtype: None,
        shape: None,
        sha256: sha(&map[..first]),
    }];
    let ends: Vec<u64> = tensors
        .iter()
        .skip(1)
        .map(|t| t.start)
        .chain([len])
        .collect();
    leaves.par_extend(tensors.par_iter().zip(ends).map(|(t, end)| Leaf {
        kind: "tensor",
        name: t.name.clone(),
        dtype: Some(t.ggml_type.name()),
        shape: Some(t.ne.clone()),
        sha256: sha(&map[t.start as usize..end as usize]),
    }));
    Ok(leaves)
}

/// The weight files of `path` and the other files that make up the model.
fn model_files(path: &Path) -> Result<(String, Vec<PathBuf>, Vec<PathBuf>), String> {
    if path.is_file() {
        let format = if crate::patch::gguf::is_gguf(path) {
            "gguf"
        } else {
            "safetensors"
        };
        return Ok((format.into(), vec![path.to_path_buf()], Vec::new()));
    }
    let shards = crate::hardware::compute_model_size(path)
        .map_err(|e| io(path, e))?
        .shard_files;
    let canonical = |p: &Path| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let shard_set: BTreeSet<PathBuf> = shards.iter().map(|p| canonical(p)).collect();
    let mut others = Vec::new();
    for entry in fs::read_dir(path).map_err(|e| io(path, e))? {
        let entry = entry.map_err(|e| io(path, e))?;
        let p = entry.path();
        if !entry.file_type().map_err(|e| io(&p, e))?.is_file()
            || is_backup_or_hidden(&file_name(&p))
            || shard_set.contains(&canonical(&p))
        {
            continue;
        }
        others.push(p);
    }
    Ok(("safetensors".into(), shards, others))
}

/// The [`ModelDigest`] of a SafeTensors file or folder, or of a GGUF file.
pub fn model_digest(path: &Path) -> Result<ModelDigest, String> {
    let (format, weights, others) = model_files(path)?;
    let mut leaves = Vec::new();
    for file in &weights {
        leaves.extend(match format.as_str() {
            "gguf" => gguf_leaves(file)?,
            _ => safetensors_leaves(file)?,
        });
    }
    for file in &others {
        leaves.push(Leaf {
            kind: "file",
            name: file_name(file),
            dtype: None,
            shape: None,
            sha256: crate::bench::sha256_file(file).map_err(|e| e.to_string())?,
        });
    }
    leaves.sort_by(|a, b| (a.kind, &a.name).cmp(&(b.kind, &b.name)));
    if let Some(pair) = leaves
        .windows(2)
        .find(|w| (w[0].kind, &w[0].name) == (w[1].kind, &w[1].name))
    {
        return Err(tr!(
            "{}: {} `{}` appears twice",
            "{} : {} `{}` présent deux fois",
            path.display(),
            pair[0].kind,
            pair[0].name
        ));
    }
    let tensors = leaves.iter().filter(|l| l.kind == "tensor").count();
    let hashes = leaves.par_iter().map(Leaf::hash).collect();
    Ok(ModelDigest {
        format,
        merkle_root: hex(&root(hashes)),
        tensors,
        files: weights.len() + others.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(b: u8) -> [u8; 32] {
        [b; 32]
    }

    #[test]
    fn root_carries_an_odd_node_and_separates_leaves_from_nodes() {
        assert_eq!(root(vec![h(7)]), h(7));
        let mut two = Sha256::new();
        two.update([1u8]);
        two.update(h(1));
        two.update(h(2));
        let two: [u8; 32] = two.finalize().into();
        assert_eq!(root(vec![h(1), h(2)]), two);
        let mut three = Sha256::new();
        three.update([1u8]);
        three.update(two);
        three.update(h(3));
        assert_eq!(
            root(vec![h(1), h(2), h(3)]),
            <[u8; 32]>::from(three.finalize())
        );
        assert_ne!(root(vec![h(1), h(2)]), root(vec![h(2), h(1)]));
    }

    #[test]
    fn backups_and_hidden_files_are_not_part_of_the_model() {
        assert!(is_backup_or_hidden("model.safetensors.bak-1732000000-0"));
        assert!(is_backup_or_hidden(".surgeon-private"));
        assert!(!is_backup_or_hidden("config.json"));
    }
}
